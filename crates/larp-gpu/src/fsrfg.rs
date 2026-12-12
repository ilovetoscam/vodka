//! AMD FSR frame generation: the second of [`crate::dlssfg`]'s two
//! generators, through AMD's runtime ([`crate::ffx`]), which runs the newest
//! version the card has (FSR 4's frame generation on the cards that have
//! it, else FSR 3.1's frame interpolation). It generates one frame to each
//! of the title's.
//!
//! By default it is driven by hand (`frame-interpolation-api.md`, "Dispatch frame
//! generation"): AMD's replacement swap chain is not made, since
//! [`crate::dlssfg`] shows and paces the pictures itself. The configuration
//! and the preparation name `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY`
//! (the generation has no flags), which keeps the
//! context off the swap chain, as AMD's sample does where it has no
//! replacement swap chain (`fsrapirendermodule.cpp`).
//!
//! With LARP_FSR_PROXY=1 on native Radeon SDR, the swap chain calls
//! generation during Present. Separate interface planes can be composed after interpolation.
//!
//! On the default path a frame of the title's is given to it by three calls, in the order FSR 4
//! requires (`frame-interpolation-ml.md`, "Call order"), all recorded at the
//! title's present on [`crate::dlssfg`]'s list, on the graphics queue
//! (no asynchronous work): the configuration; the preparation, with the
//! frame's depth, motion vectors, jitter and camera, as the title gives
//! them to its own FidelityFX upscaler; and the generation, with the
//! title's picture in and the frame before it out. The three name one
//! frame number, one more than the last frame's: any other step, or a
//! reset, starts the generation anew.
//!
//! The context is not thread-safe (`frame-interpolation-api.md`, "Thread
//! safety"): it is made, used and destroyed under [`crate::dlssfg`]'s lock
//! of its presenting side.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use std::sync::Arc;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12GraphicsCommandList, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
};
use windows::core::Interface;

use crate::ffx::{self, Header, OK, Resource};

/// `FfxApiCreateContextFramegenerationFlags`.
const MOTION_VECTORS_AT_OUTPUT: u32 = 1 << 1;
const MOTION_VECTORS_JITTERED: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;
const HIGH_DYNAMIC_RANGE: u32 = 1 << 5;

/// `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY`.
const NO_SWAP_CHAIN: u32 = 1 << 3;

/// `FFX_FRAMEGENERATION_VERSION`: the headers these descriptions are from
/// (4.0.2).
const HEADERS_VERSION: u32 = (4 << 22) | 2;

/// `FfxApiBackbufferTransferFunction`.
const TRANSFER_SRGB: u32 = 0;
const TRANSFER_PQ: u32 = 1;
const TRANSFER_SCRGB: u32 = 2;

/// `ffxCreateContextDescFrameGeneration`.
#[repr(C)]
struct CreateDesc {
    header: Header,
    flags: u32,
    display: [u32; 2],
    max_render: [u32; 2],
    format: u32,
}

/// `ffxCreateContextDescFrameGenerationVersion`.
#[repr(C)]
struct CreateVersion {
    header: Header,
    version: u32,
}

/// `ffxConfigureDescFrameGeneration`.
#[repr(C)]
struct Configure {
    header: Header,
    swap_chain: *mut c_void,
    present_callback: *const c_void,
    present_callback_context: *mut c_void,
    generation_callback: *const c_void,
    generation_callback_context: *mut c_void,
    enabled: bool,
    allow_async: bool,
    hudless: Resource,
    flags: u32,
    only_generated: bool,
    rect: [i32; 4],
    frame: u64,
}

/// `ffxConfigureDescFrameGenerationRegisterDistortionFieldResource`.
#[repr(C)]
struct RegisterDistortion {
    header: Header,
    resource: Resource,
}

const REGISTER_DISTORTION: u64 = 0x0002_0008;

/// `ffxDispatchDescFrameGenerationPrepareV2`.
#[repr(C)]
struct Prepare {
    header: Header,
    frame: u64,
    flags: u32,
    list: *mut c_void,
    render: [u32; 2],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    frame_ms: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov: f32,
    meters: f32,
    depth: Resource,
    vectors: Resource,
    position: [f32; 3],
    up: [f32; 3],
    right: [f32; 3],
    forward: [f32; 3],
}

/// `ffxDispatchDescFrameGeneration`.
#[repr(C)]
struct Generate {
    header: Header,
    list: *mut c_void,
    picture: Resource,
    outputs: [Resource; 4],
    count: u32,
    reset: bool,
    transfer: u32,
    luminance: [f32; 2],
    rect: [i32; 4],
    frame: u64,
}

/// `FfxApiEffectMemoryUsage` and `ffxQueryDescFrameGenerationGetGPUMemoryUsage`.
#[repr(C)]
#[derive(Default)]
struct MemoryUsage {
    total: u64,
    aliasable: u64,
}

#[repr(C)]
struct MemoryQuery {
    header: Header,
    usage: *mut MemoryUsage,
}

// The headers' layouts on x64.
const _: () = {
    assert!(std::mem::size_of::<Resource>() == 48);
    assert!(std::mem::size_of::<CreateDesc>() == 40);
    assert!(std::mem::size_of::<Configure>() == 144);
    assert!(std::mem::size_of::<RegisterDistortion>() == 64);
    assert!(std::mem::offset_of!(RegisterDistortion, resource) == 16);
    assert!(std::mem::size_of::<Prepare>() == 232);
    assert!(std::mem::size_of::<Generate>() == 312);
};

/// The context's creation flags for these inputs and pictures; a context
/// is made again when they change.
pub(crate) fn flags(depth_inverted: bool, vectors_jittered: bool, vectors_at_output: bool, picture: DXGI_FORMAT) -> u32 {
    let mut flags = 0;
    for (on, flag) in [
        (depth_inverted, DEPTH_INVERTED),
        (vectors_jittered, MOTION_VECTORS_JITTERED),
        (vectors_at_output, MOTION_VECTORS_AT_OUTPUT),
        (hdr(picture), HIGH_DYNAMIC_RANGE),
    ] {
        if on {
            flags |= flag;
        }
    }
    flags
}

/// The swap chain's colour space is left at DXGI's default, which for a
/// half-float picture is linear scRGB: the one picture format of ours that
/// is high dynamic range.
fn hdr(picture: DXGI_FORMAT) -> bool {
    picture == DXGI_FORMAT_R16G16B16A16_FLOAT
        || (picture == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_active())
}

fn transfer_and_luminance(picture: DXGI_FORMAT) -> (u32, [f32; 2]) {
    if picture == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_active() {
        (TRANSFER_PQ, [0.0, 10000.0])
    } else if picture == DXGI_FORMAT_R16G16B16A16_FLOAT {
        (TRANSFER_SCRGB, [0.0, 80.0])
    } else {
        (TRANSFER_SRGB, [0.0, 0.0])
    }
}

/// Why a context for pictures of `size` in the runtime's surface format
/// `format`, from inputs of `render` at most, is not asked of the runtime,
/// if it is not: a size of nothing, inputs larger than the pictures or a
/// format the runtime has no name for (0). What it would make of such a
/// description it does not always return as an error.
fn unfit_context(size: [u32; 2], render: [u32; 2], format: u32) -> Option<String> {
    let [w, h] = size;
    let [rw, rh] = render;
    if w == 0 || h == 0 || rw == 0 || rh == 0 {
        return Some(format!("a size of nothing (pictures {w}x{h}, inputs {rw}x{rh})"));
    }
    if rw > w || rh > h {
        return Some(format!("inputs of {rw}x{rh}, larger than the pictures of {w}x{h}"));
    }
    if format == 0 {
        return Some("a picture format the runtime has no name for".to_owned());
    }
    None
}

/// Why a frame is not given to a context made for pictures of `size` and
/// inputs of `max_render` at most, if it is not: its pictures and inputs
/// are not of the sizes the context was made for, or its depth or motion
/// vector texture is smaller than the part of it the frame uses (the
/// runtime would read outside it).
fn unfit_frame(
    size: [u32; 2],
    max_render: [u32; 2],
    frame: [u32; 2],
    render: [u32; 2],
    depth: [u32; 2],
    vectors: [u32; 2],
    picture: [u32; 2],
    output: [u32; 2],
) -> Option<String> {
    let fits = |inner: [u32; 2], outer: [u32; 2]| inner[0] <= outer[0] && inner[1] <= outer[1];
    let text = |s: [u32; 2]| format!("{}x{}", s[0], s[1]);
    if frame != size || picture != size || output != size {
        return Some(format!(
            "pictures of {} (ours {} and {}) given to a context made for {}",
            text(frame),
            text(picture),
            text(output),
            text(size)
        ));
    }
    if render[0] == 0 || render[1] == 0 || !fits(render, max_render) {
        return Some(format!("inputs of {} given to a context made for {} at most", text(render), text(max_render)));
    }
    if !fits(render, depth) || !fits(render, vectors) {
        return Some(format!(
            "inputs of {} in a depth texture of {} and a motion vector texture of {}",
            text(render),
            text(depth),
            text(vectors)
        ));
    }
    None
}

/// The width and height of a texture.
fn dims(texture: &ID3D12Resource) -> [u32; 2] {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    [u32::try_from(desc.Width).unwrap_or(u32::MAX), desc.Height]
}

/// A frame generation context of the runtime's.
pub(crate) struct Context {
    handle: ffx::Context,
    /// The pictures' size and the largest inputs it was made for.
    size: [u32; 2],
    max_render: [u32; 2],
    /// The number of the next frame given to it.
    next: AtomicU64,
    /// The version the runtime runs for it, as it names it.
    pub(crate) provider: String,
    /// The card memory it took, in bytes (0: not said).
    pub(crate) memory: u64,
    /// Its passes that are ours ([`crate::fgcar`]).
    pub(crate) patched: crate::fgcar::swap::Passes,
}

// SAFETY: the runtime's handle, used under [`crate::dlssfg`]'s lock.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        let Some(api) = ffx::api() else { return };
        // Every list of ours that named the context has run (as for NGX's
        // feature, `crate::dlssfg`). The SDK's shutdown configures the
        // context off first to flush its replacement swap chain's work,
        // which Proxy drains before releasing its reference.
        // SAFETY: a context the runtime made.
        let result = unsafe { (api.destroy)(&mut self.handle, std::ptr::null()) };
        if result != OK {
            tracing::warn!(result, "FSR frame generation: the context could not be destroyed");
        }
    }
}

/// What one generation is given.
pub(crate) struct Frame<'a> {
    /// The swap chain the pictures are shown on.
    pub swap_chain: *mut c_void,
    /// Our copies of the frame's depth and motion vectors, in the state of
    /// a shader's read outside the pixel stage.
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    /// The title's picture, in the same state; and the generated one's
    /// texture, in the state of unordered access. Each is left as it was.
    pub picture: &'a ID3D12Resource,
    pub output: Option<&'a ID3D12Resource>,
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    pub render: [u32; 2],
    /// As the title gives them to its upscaler: jitter in render pixels,
    /// the motion vectors' scale to pixels, the two plane distances in its
    /// order and the vertical field of view in radians.
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub planes: [f32; 2],
    pub fov: f32,
    pub frame_ms: f32,
    pub reset: bool,
    /// The camera in the world: its position and its unit axes.
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    /// The car's marks ([`crate::fgcar`]), in a non-pixel shader read state.
    pub distortion: Option<&'a ID3D12Resource>,
}

// A mask encoded by one pass must be read by the matching pass. When
// neither was replaced the context is already stock. Edge-only requests
// intentionally replace only interpolation.
fn partial_pass(wanted: crate::fgcar::swap::Wanted, got: crate::fgcar::swap::Passes) -> bool {
    (got.disocclusion || got.interpolation)
        && (got.disocclusion != wanted.car || got.interpolation != wanted.any())
}

impl Context {
    /// A context for pictures of `size` and `format`, from inputs of
    /// `render` at most, with creation `flags` ([`flags`]).
    pub(crate) fn make(size: [u32; 2], format: DXGI_FORMAT, render: [u32; 2], flags: u32) -> Result<Context, String> {
        let wanted = crate::fgcar::wanted();
        let context = Self::create_with(size, format, render, flags, wanted)?;
        context.require_pair(size, format, render, flags, wanted)
    }

    fn require_pair(
        self, size: [u32; 2], format: DXGI_FORMAT, render: [u32; 2], flags: u32, wanted: crate::fgcar::swap::Wanted,
    ) -> Result<Context, String> {
        if !partial_pass(wanted, self.patched) {
            return Ok(self);
        }
        tracing::warn!(?wanted, got = ?self.patched, "FSR frame generation: incomplete pass replacement, retrying stock");
        // No commands have used this context. Release its GPU memory before
        // allocating a new one. Bypass selection on retry, even if it fails.
        drop(self);
        Self::create_with(size, format, render, flags, Default::default())
    }

    fn create_with(
        size: [u32; 2], format: DXGI_FORMAT, render: [u32; 2], flags: u32, wanted: crate::fgcar::swap::Wanted,
    ) -> Result<Context, String> {
        let api = ffx::api().ok_or("no FidelityFX runtime")?;
        if ffx::device_removed() {
            return Err("the host device is removed".to_owned());
        }
        if let Some(why) = unfit_context(size, render, ffx::surface_format(format)) {
            return Err(format!("the context is not asked for: {why}"));
        }
        let mut backend = ffx::backend().ok_or("no host device")?;
        let mut version =
            CreateVersion { header: Header { kind: ffx::CREATE_FRAMEGENERATION_VERSION, next: &mut backend.header }, version: HEADERS_VERSION };
        let mut desc = CreateDesc {
            header: Header { kind: ffx::CREATE_FRAMEGENERATION, next: &mut version.header },
            flags,
            display: size,
            max_render: render,
            format: ffx::surface_format(format),
        };
        let mut handle: ffx::Context = std::ptr::null_mut();
        // SAFETY: a chain of descriptions that live until the call returns;
        // no allocation callbacks.
        let mut create = || unsafe { (api.create)(&mut handle, &mut desc.header, std::ptr::null()) };
        // The runtime makes its pipelines in this call.
        let host = crate::host::host().filter(|_| wanted.any());
        let (result, swapped) = match host {
            Some(host) => crate::fgcar::swap::creating(&host.device, flags & DEPTH_INVERTED != 0, wanted, create),
            None => (create(), Default::default()),
        };
        if result != OK || handle.is_null() {
            return Err(format!("the context could not be made (FidelityFX {result})"));
        }
        let provider = ffx::provider(&mut handle).unwrap_or_else(|| "?".to_owned());
        let mut usage = MemoryUsage::default();
        let mut query = MemoryQuery { header: Header::new(ffx::QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE), usage: &mut usage };
        // SAFETY: a context the runtime made; it writes the usage.
        let memory = if unsafe { (api.query)(&mut handle, &mut query.header) } == OK { usage.total } else { 0 };
        if host.is_some() {
            let shadow = crate::fgcar::shadow_on();
            if swapped.interpolation && (swapped.disocclusion || !wanted.car) {
                tracing::info!(provider, ?wanted, shadow, "FSR frame generation fixes: AMD's passes swapped for ours");
            } else if swapped == Default::default() {
                tracing::warn!(provider, ?wanted, ?swapped, "FSR frame generation fixes: AMD's passes not found; off");
            }
        }
        Ok(Context { handle, size, max_render: render, next: AtomicU64::new(0), provider, memory, patched: swapped })
    }

    /// Records the generation of the frame before `f`'s picture on `list`;
    /// Err: the call that failed and its code.
    pub(crate) fn generate(&self, list: &ID3D12GraphicsCommandList, f: &Frame, proxy: bool) -> Result<(), String> {
        let api = ffx::api().ok_or("no FidelityFX runtime")?;
        if ffx::device_removed() {
            return Err("the host device is removed".to_owned());
        }
        if proxy != f.output.is_none() {
            return Err("only manual generation takes an output texture".into());
        }
        let _event = const { crate::pix::Event::new("FSR.Generate") }.begin(list);
        let unfit = unfit_frame(
            self.size,
            self.max_render,
            f.size,
            f.render,
            dims(f.depth),
            dims(f.vectors),
            dims(f.picture),
            f.output.map_or(f.size, dims),
        );
        if let Some(why) = unfit {
            return Err(format!("the frame is not given to the context: {why}"));
        }
        let frame = self.next.fetch_add(1, Relaxed);
        let rect = [0, 0, f.size[0] as i32, f.size[1] as i32];
        let mut handle = self.handle;
        let mut distortion = f.distortion.map(|field| RegisterDistortion {
            header: Header::new(REGISTER_DISTORTION),
            resource: ffx::resource(field, ffx::STATE_COMPUTE_READ),
        });
        let mut configure = generation_config(self.handle, f.swap_chain, frame, rect, proxy);
        let flags = configure.flags;
        if let Some(d) = &mut distortion {
            configure.header.next = &mut d.header;
        }
        // SAFETY: a context the runtime made and a chain of descriptions that
        // live until the call returns.
        let result = unsafe { (api.configure)(&mut handle, &configure.header) };
        if result != OK {
            return Err(format!("configuring returned FidelityFX {result}"));
        }
        let prepare = Prepare {
            header: Header::new(ffx::DISPATCH_FRAMEGENERATION_PREPARE_V2),
            frame,
            flags,
            list: list.as_raw(),
            render: f.render,
            jitter: f.jitter,
            vectors_scale: f.vectors_scale.map(|v| if v == 0.0 { 1.0 } else { v }),
            frame_ms: f.frame_ms,
            reset: f.reset,
            near: f.planes[0],
            far: f.planes[1],
            fov: f.fov,
            // As AMD's sample: the runtime's own unit.
            meters: 0.0,
            depth: ffx::resource(f.depth, ffx::STATE_COMPUTE_READ),
            vectors: ffx::resource(f.vectors, ffx::STATE_COMPUTE_READ),
            position: f.position,
            up: f.up,
            right: f.right,
            forward: f.forward,
        };
        // SAFETY: as above; an open list of ours and live textures.
        let result = unsafe { (api.dispatch)(&mut handle, &prepare.header) };
        if result != OK {
            return Err(format!("the preparation returned FidelityFX {result}"));
        }
        if proxy {
            return Ok(());
        }
        let mut outputs = [Resource::NONE; 4];
        outputs[0] = ffx::resource(f.output.expect("manual output checked above"), ffx::STATE_UNORDERED_ACCESS);
        let (transfer, luminance) = transfer_and_luminance(f.format);
        let generate = Generate {
            header: Header::new(ffx::DISPATCH_FRAMEGENERATION),
            list: list.as_raw(),
            picture: ffx::resource(f.picture, ffx::STATE_COMPUTE_READ),
            outputs,
            count: 1,
            reset: f.reset,
            transfer,
            luminance,
            rect,
            frame,
        };
        // SAFETY: as above.
        let result = unsafe { (api.dispatch)(&mut handle, &generate.header) };
        if result != OK {
            return Err(format!("the generation returned FidelityFX {result}"));
        }
        Ok(())
    }
}

fn generation_config(handle: ffx::Context, swap_chain: *mut c_void, frame: u64, rect: [i32; 4], proxy: bool) -> Configure {
    let flags = if proxy { 0 } else { NO_SWAP_CHAIN };
    Configure {
        header: Header::new(ffx::CONFIGURE_FRAMEGENERATION),
        swap_chain,
        present_callback: std::ptr::null(),
        present_callback_context: std::ptr::null_mut(),
        generation_callback: if proxy { proxy_generate as *const c_void } else { std::ptr::null() },
        generation_callback_context: if proxy { handle } else { std::ptr::null_mut() },
        enabled: true,
        allow_async: false,
        hudless: Resource::NONE,
        flags,
        only_generated: false,
        rect,
        frame,
    }
}

/// `FFX_API_*_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_*_DX12` (`ffx_api_framegeneration_dx12.h`).
const REGISTER_UI_RESOURCE: u64 = 0x0003_0002;
const CREATE_SWAP_CHAIN: u64 = 0x0003_0006;
const WAIT_FOR_PRESENTS: u64 = 0x0003_0007;
const SWAP_CHAIN_VERSION: u64 = 0x0003_000B;
/// `FFX_FRAMEGENERATION_SWAPCHAIN_DX12_VERSION` (4.0.0): packed `u32` header
/// ABI version telling the runtime which C struct layout these descriptors
/// match (`ffxCreateContextDescFrameGenerationSwapChainVersionDX12`,
/// `SWAP_CHAIN_VERSION`).
///
/// Just like [`HEADERS_VERSION`] (4.0.2) in [`Context::make`] pairs with FSR
/// frame-generation provider 3.1.6/3.1.7 on RDNA 2/3, this constant identifies
/// our compile-time header layout — **not** the runtime provider `versionId`.
/// Provider selection uses a separate chained [`ffx::OverrideVersion`]
/// (`FFX_API_DESC_TYPE_OVERRIDE_VERSION = 5`) carrying the opaque `u64` ID
/// returned by [`ffx::versions`].
const SWAP_CHAIN_HEADERS_VERSION: u32 = 4 << 22;
/// `FfxApiUiCompositionFlags`: premultiplied alpha (`planes.rs` uses `ONE`, `INV_SRC_ALPHA`)
/// and synchronous internal copy inside `Present()` so our UI surface stays safe to reuse.
const UI_PREMUL_ALPHA: u32 = 1 << 0;
const UI_DOUBLE_BUFFER: u32 = 1 << 1;

/// `ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceDX12`.
#[repr(C)]
struct RegisterUiDesc {
    header: Header,
    ui_resource: Resource,
    flags: u32,
}

const _: () = assert!(std::mem::size_of::<RegisterUiDesc>() == 72);

/// `ffxCreateContextDescFrameGenerationSwapChainForHwndDX12`.
#[repr(C)]
struct SwapChainDesc {
    header: Header,
    output: *mut *mut c_void,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen_desc: *const c_void,
    factory: *mut c_void,
    queue: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<SwapChainDesc>() == 64);

/// Called by FidelityFX's proxy swap chain during presentation.
/// The proxy owns `desc`; `Proxy::disable` and `Proxy::drop` drain the proxy
/// before the generator context `user` is destroyed.
unsafe extern "C" fn proxy_generate(desc: *mut Header, user: *mut c_void) -> u32 {
    let mut handle = user;
    let Some(api) = ffx::api() else {
        crate::dlssfg::proxy_result(false);
        return ffx::ERROR;
    };
    // SAFETY: `user` is a live AMD FG context handle and `desc` is owned by the runtime for this call.
    let result = unsafe { (api.dispatch)(&mut handle, desc) };
    if result == OK {
        crate::dlssfg::proxy_result(true);
    } else {
        crate::dlssfg::proxy_result(false);
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| tracing::warn!(result, "FSR proxy: generation callback returned error (said once)"));
    }
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!(result, "FSR proxy: first generation callback completed"));
    result
}

/// Resolves `LARP_FSR_PROXY`: strictly gated to native Windows AMD GPUs
/// (`is_amd && !on_wine`) and **opt-in** (`default off`) until RDNA 2 and
/// RDNA 4 soak reports join the existing RDNA 3 soak. Accepts `1`/`on`/`true`/`yes`
/// on native Windows AMD; non-AMD GPUs and Wine/Proton always stay on the manual
/// pacer.
fn parse_proxy_setting(setting: Option<&str>, is_amd: bool, on_wine: bool) -> bool {
    if !is_amd || on_wine {
        return false;
    }
    matches!(
        setting.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

fn proxy_enabled(is_amd: bool, on_wine: bool) -> bool {
    static SETTING: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let setting = SETTING.get_or_init(|| std::env::var("LARP_FSR_PROXY").ok());
    parse_proxy_setting(setting.as_deref(), is_amd, on_wine)
}

/// Whether `LARP_FSR_PROXY_UI` uses AMD's separate UI composition pass when the
/// title presents separate overlay planes (on unless `0`/`off`/`false`/`no`).
pub(crate) fn proxy_ui_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FSR_PROXY_UI")
            .ok()
            .is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

fn pick_swap_chain_version(offered: &[(u64, String)]) -> Option<(u64, &str)> {
    offered
        .iter()
        .find(|(_, n)| n.starts_with("4."))
        .or_else(|| offered.first())
        .map(|(id, name)| (*id, name.as_str()))
}

/// Builds the two FidelityFX version descriptors chained onto `SwapChainDesc`:
/// - `CreateVersion` (`SWAP_CHAIN_VERSION`): always carries the compile-time
///   header ABI constant [`SWAP_CHAIN_HEADERS_VERSION`] (`4.0.0`), never the
///   opaque 64-bit provider ID.
/// - [`ffx::OverrideVersion`] (`OVERRIDE_VERSION`): passes the exact `u64`
///   provider ID selected by [`pick_swap_chain_version`] so the loader creates
///   that provider (`4.x` on RDNA 4, `3.1.7` on earlier GPUs).
fn swap_chain_version_descs(offered: &[(u64, String)]) -> Option<(CreateVersion, ffx::OverrideVersion, &str)> {
    let (picked_id, picked_name) = pick_swap_chain_version(offered)?;
    let header_version = CreateVersion { header: Header::new(SWAP_CHAIN_VERSION), version: SWAP_CHAIN_HEADERS_VERSION };
    let override_version = ffx::OverrideVersion { header: Header::new(ffx::OVERRIDE_VERSION), version: picked_id };
    Some((header_version, override_version, picked_name))
}

/// AMD FidelityFX DX12 frame-interpolation proxy swap chain wrapper.
///
/// Must be dropped BEFORE the associated [`IDXGISwapChain3`] inside `Presenter`,
/// and `handle` is drained & destroyed in [`Drop`] BEFORE `generator` drops.
pub(crate) struct Proxy {
    handle: ffx::Context,
    swap_chain: *mut c_void,
    generator: Option<Arc<Context>>,
    registered_ui: Option<ID3D12Resource>,
}

// SAFETY: accessed only under the host presenter lock; callbacks are drained
// via `WAIT_FOR_PRESENTS` before replacement or destruction.
unsafe impl Send for Proxy {}

impl Proxy {
    pub(crate) fn create(
        is_amd: bool,
        factory: &IDXGIFactory2,
        queue: &ID3D12CommandQueue,
        hwnd: HWND,
        desc: &DXGI_SWAP_CHAIN_DESC1,
    ) -> Option<(IDXGISwapChain3, Self)> {
        if !proxy_enabled(is_amd, crate::host::on_wine())
            || crate::streamline::active() || crate::xefg::on()
            || desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM
        {
            return None;
        }
        let api = ffx::api()?;
        let offered = ffx::versions(CREATE_SWAP_CHAIN);
        let (mut version, mut override_version, picked_name) = match swap_chain_version_descs(&offered) {
            Some(found) => found,
            None => {
                tracing::info!("FSR proxy: FidelityFX runtime offers no DX12 swap-chain provider; using manual pacer");
                return None;
            }
        };
        version.header.next = &mut override_version.header;
        let mut output = std::ptr::null_mut();
        let mut request = SwapChainDesc {
            header: Header { kind: CREATE_SWAP_CHAIN, next: &mut version.header },
            output: &mut output, hwnd, desc, fullscreen_desc: std::ptr::null(),
            factory: factory.as_raw(), queue: queue.as_raw(),
        };
        let mut proxy = Self { handle: std::ptr::null_mut(), swap_chain: std::ptr::null_mut(), generator: None, registered_ui: None };
        // SAFETY: `request` and its linked descriptors remain live across creation.
        let result = unsafe { (api.create)(&mut proxy.handle, &mut request.header, std::ptr::null()) };
        if result != OK || output.is_null() || proxy.handle.is_null() {
            tracing::warn!(result, picked = picked_name, "FSR proxy: could not create swap chain; falling back to manual pacer");
            return None;
        }
        // SAFETY: FidelityFX returns an owned COM reference to `IDXGISwapChain4`.
        let raw_chain = unsafe { IDXGISwapChain4::from_raw(output) };
        let Ok(chain) = raw_chain.cast::<IDXGISwapChain3>() else {
            drop(proxy);
            drop(raw_chain);
            return None;
        };
        proxy.swap_chain = chain.as_raw();
        let running = ffx::provider(&mut proxy.handle).unwrap_or_else(|| picked_name.to_owned());
        let names: Vec<&str> = offered.iter().map(|(_, n)| n.as_str()).collect();
        tracing::info!(
            provider = %running,
            picked = picked_name,
            offered = ?names,
            "FSR proxy: AMD FidelityFX swap chain enabled (opt-in via LARP_FSR_PROXY=1; unset or 0 for manual pacer)"
        );
        Some((chain, proxy))
    }

    // Hold the callback target independently of the command list's retirement fence.
    pub(crate) fn arm(&mut self, context: &Arc<Context>) -> Result<(), String> {
        if self.generator.as_ref().is_some_and(|old| !Arc::ptr_eq(old, context)) && !self.disable() {
            return Err("could not drain previous FSR callback".into());
        }
        self.generator = Some(context.clone());
        Ok(())
    }

    /// Registers (or clears) a backbuffer-sized premultiplied-alpha UI surface
    /// in `NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE`
    /// (`STATE_PIXEL_COMPUTE_READ`, `UI_PREMUL_ALPHA | UI_DOUBLE_BUFFER`).
    pub(crate) fn register_ui(&mut self, ui: Option<&ID3D12Resource>) -> bool {
        if ui.is_none() && self.registered_ui.is_none() {
            return true;
        }
        let Some(api) = ffx::api().filter(|_| !self.handle.is_null()) else {
            return false;
        };
        let (ui_resource, flags) = match ui {
            Some(tex) => (ffx::resource(tex, ffx::STATE_PIXEL_COMPUTE_READ), UI_PREMUL_ALPHA | UI_DOUBLE_BUFFER),
            None => (Resource::NONE, 0),
        };
        let desc = RegisterUiDesc { header: Header::new(REGISTER_UI_RESOURCE), ui_resource, flags };
        // SAFETY: live proxy context; `UI_DOUBLE_BUFFER` copies `ui_resource` inside `Present()`.
        let result = unsafe { (api.configure)(&mut self.handle, &desc.header) };
        if result == OK {
            self.registered_ui = ui.cloned();
            if ui.is_some() {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!("FSR proxy: separate premultiplied UI composition active (LARP_FSR_PROXY_UI=0 to blend on backbuffer)");
                });
            }
            true
        } else {
            if ui.is_some() {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(result, "FSR proxy: RegisterUiResource failed; blending UI onto backbuffer (said once)");
                });
            } else {
                static UNREG_WARNED: std::sync::Once = std::sync::Once::new();
                UNREG_WARNED.call_once(|| {
                    tracing::warn!(result, "FSR proxy: RegisterUiResource(None) failed; retaining registered state for retry (said once)");
                });
            }
            false
        }
    }


    pub(crate) fn disable(&mut self) -> bool {
        let cleared = self.register_ui(None);
        let Some(generator) = self.generator.as_ref() else { return cleared };
        let Some(api) = ffx::api() else { return false };
        let swap_chain = self.swap_chain;
        let config = Configure {
            header: Header::new(ffx::CONFIGURE_FRAMEGENERATION), swap_chain,
            present_callback: std::ptr::null(), present_callback_context: std::ptr::null_mut(),
            generation_callback: std::ptr::null(), generation_callback_context: std::ptr::null_mut(),
            enabled: false, allow_async: false, hudless: Resource::NONE, flags: 0,
            only_generated: false, rect: [0; 4], frame: generator.next.fetch_add(1, Relaxed),
        };
        let mut gen_handle = generator.handle;
        // SAFETY: the presenter owns both handles until the callback has drained.
        let detached = unsafe { (api.configure)(&mut gen_handle, &config.header) };
        let drained = unsafe { (api.dispatch)(&mut self.handle, &mut Header::new(WAIT_FOR_PRESENTS)) };
        if detached != OK || drained != OK {
            tracing::warn!(detached, drained, "FSR proxy could not detach and drain");
            return false;
        }
        self.generator = None;
        cleared
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        let detached = self.disable();
        if let Some(api) = ffx::api().filter(|_| !self.handle.is_null()) {
            // Drain and destroy the proxy swap-chain context BEFORE `self.generator` drops.
            // SAFETY: the proxy still owns the callback target and the chain is live.
            let destroyed = unsafe {
                (api.dispatch)(&mut self.handle, &mut Header::new(WAIT_FOR_PRESENTS));
                (api.destroy)(&mut self.handle, std::ptr::null())
            };
            if !detached && destroyed != OK {
                // Both shutdown paths failed. A late callback must never use a freed context.
                tracing::error!(destroyed, "FSR proxy shutdown failed, retaining callback target");
                std::mem::forget(self.generator.take());
                std::mem::forget(self.registered_ui.take());
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{unfit_context, unfit_frame};
    use super::{parse_proxy_setting, pick_swap_chain_version, swap_chain_version_descs, SWAP_CHAIN_VERSION, SWAP_CHAIN_HEADERS_VERSION, ffx};

    #[test]
    fn only_proxy_mode_registers_a_generation_callback() {
        let handle = std::ptr::dangling_mut::<u8>().cast();
        let config = |proxy| super::generation_config(handle, std::ptr::null_mut(), 17, [0, 0, 2560, 1440], proxy);
        let manual = config(false);
        assert_eq!(manual.flags, super::NO_SWAP_CHAIN);
        assert!(manual.generation_callback.is_null());
        assert!(manual.generation_callback_context.is_null());
        let proxy = config(true);
        assert_eq!(proxy.flags, 0);
        assert!(!proxy.generation_callback.is_null());
        assert_eq!(proxy.generation_callback_context, handle);
        assert_eq!(proxy.frame, manual.frame);
        assert_eq!(proxy.rect, manual.rect);
    }

    #[test]
    fn pick_swap_chain_version_prefers_4_x_and_falls_back_to_newest() {
        let both = vec![(1, "4.0.1".to_owned()), (2, "4.0.0".to_owned()), (3, "3.1.7".to_owned())];
        assert_eq!(pick_swap_chain_version(&both), Some((1, "4.0.1")));
        let future = vec![(50, "4.1.0".to_owned()), (2, "4.0.0".to_owned())];
        assert_eq!(pick_swap_chain_version(&future), Some((50, "4.1.0")));
        let rdna4_reordered = vec![(3, "3.1.7".to_owned()), (2, "4.0.0".to_owned())];
        assert_eq!(pick_swap_chain_version(&rdna4_reordered), Some((2, "4.0.0")));
        let rdna3 = vec![(9, "3.1.7".to_owned()), (10, "3.1.6".to_owned())];
        assert_eq!(pick_swap_chain_version(&rdna3), Some((9, "3.1.7")));
        assert_eq!(pick_swap_chain_version(&[]), None);
    }

    #[test]
    fn swap_chain_version_descs_requests_3_1_7_provider_id_with_header_abi_intact() {
        let rdna2_or_3 = vec![(0x0003_0001_0007, "3.1.7".to_owned()), (0x0003_0001_0006, "3.1.6".to_owned())];
        let (header_ver, override_ver, name) = swap_chain_version_descs(&rdna2_or_3).expect("3.1.7 selected");
        assert_eq!(name, "3.1.7");
        // CreateVersion carries the compile-time header struct ABI (`4.0.0`), never the truncated provider ID.
        assert_eq!(header_ver.header.kind, SWAP_CHAIN_VERSION);
        assert_eq!(header_ver.version, SWAP_CHAIN_HEADERS_VERSION);
        // ffxOverrideVersion carries the full opaque 64-bit provider versionId from QUERY_GET_VERSIONS.
        assert_eq!(override_ver.header.kind, ffx::OVERRIDE_VERSION);
        assert_eq!(override_ver.version, 0x0003_0001_0007);

        let rdna4 = vec![(0x0003_0001_0007, "3.1.7".to_owned()), (0x0004_0000_0000, "4.0.0".to_owned())];
        let (header_ver, override_ver, name) = swap_chain_version_descs(&rdna4).expect("4.0.0 selected");
        assert_eq!(name, "4.0.0");
        assert_eq!(header_ver.version, SWAP_CHAIN_HEADERS_VERSION);
        assert_eq!(override_ver.version, 0x0004_0000_0000);

        assert!(swap_chain_version_descs(&[]).is_none());
    }

    #[test]
    fn proxy_setting_is_opt_in_and_native_amd_only() {
        // Default off everywhere pending RDNA 2 / RDNA 4 soak coverage.
        assert!(!parse_proxy_setting(None, true, false));
        assert!(!parse_proxy_setting(None, false, false));
        assert!(!parse_proxy_setting(None, true, true));
        assert!(!parse_proxy_setting(None, false, true));
        for off in ["", "   ", "0", " 0 ", "off", "OFF", "false", "no", "maybe"] {
            assert!(!parse_proxy_setting(Some(off), true, false), "off={off:?}");
        }
        // Opt-in enables only on native Windows AMD (`is_amd && !on_wine`).
        for on in ["1", " 1 ", "on", "ON", "true", "yes"] {
            assert!(parse_proxy_setting(Some(on), true, false), "on={on:?}");
            assert!(!parse_proxy_setting(Some(on), false, false), "non-amd={on:?}");
            assert!(!parse_proxy_setting(Some(on), true, true), "wine-amd={on:?}");
            assert!(!parse_proxy_setting(Some(on), false, true), "wine-other={on:?}");
        }
    }


    #[test]
    fn a_context_is_asked_only_for_sizes_and_a_format_it_can_take() {
        // The run that crashed: 2560x1440 pictures (R8G8B8A8_UNORM, 10 to
        // the runtime) from FSR Quality's 1712x960.
        assert_eq!(unfit_context([2560, 1440], [1712, 960], 10), None);
        assert_eq!(unfit_context([2560, 1440], [2560, 1440], 10), None);
        assert!(unfit_context([0, 1440], [1712, 960], 10).is_some());
        assert!(unfit_context([2560, 1440], [1712, 0], 10).is_some());
        assert!(unfit_context([1712, 960], [2560, 1440], 10).is_some());
        assert!(unfit_context([2560, 1440], [1712, 960], 0).is_some());
    }

    #[test]
    fn a_frame_is_given_only_as_the_context_was_made() {
        let (size, render) = ([2560, 1440], [1712, 960]);
        // Inputs in textures of the render size or larger (the part the
        // frame uses at their top left), motion vectors at either size.
        assert_eq!(unfit_frame(size, render, size, render, render, render, size, size), None);
        assert_eq!(unfit_frame(size, render, size, render, size, size, size, size), None);
        assert_eq!(unfit_frame(size, render, size, [1280, 720], render, render, size, size), None);
        // Pictures of another size than the context's, or ours not of it.
        assert!(unfit_frame(size, render, [3840, 2160], render, render, render, size, size).is_some());
        assert!(unfit_frame(size, render, size, render, render, render, [3840, 2160], size).is_some());
        assert!(unfit_frame(size, render, size, render, render, render, size, render).is_some());
        // Inputs past the most the context was made for, or of nothing.
        assert!(unfit_frame(size, render, size, [1968, 1104], size, size, size, size).is_some());
        assert!(unfit_frame(size, render, size, [0, 960], render, render, size, size).is_some());
        // A depth or motion vector texture smaller than the part used.
        assert!(unfit_frame(size, render, size, render, [1280, 720], render, size, size).is_some());
        assert!(unfit_frame(size, render, size, render, render, [1712, 720], size, size).is_some());
    }
}

#[cfg(test)]
mod pass_tests {
    use super::*;
    use crate::fgcar::swap::{Passes, Wanted};

    #[test]
    fn partial_pass_rejects_mixed_mask_formats() {
        for car in [false, true] {
            for edge in [false, true] {
                for disocclusion in [false, true] {
                    for interpolation in [false, true] {
                        let got = Passes { disocclusion, interpolation };
                        let valid = match (disocclusion, interpolation) {
                            (false, false) => true,
                            (false, true) => edge && !car,
                            (true, false) => false,
                            (true, true) => car,
                        };
                        assert_eq!(partial_pass(Wanted { car, edge }, got), !valid);
                    }
                }
            }
        }
    }

    // Run alone. The PR installs its pass selector for this process.
    #[test]
    #[ignore = "requires a physical Radeon and signed FG 3.1.6 runtime"]
    fn radeon_provider_selects_requested_passes() {
        let host = crate::host::host().unwrap();
        assert!(host.is_amd());
        println!("{}", ffx::prepare().unwrap());
        let size = [1280, 720];
        let format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        for inverted in [false, true] {
            for car in [false, true] {
                for edge in [false, true] {
                    let wanted = Wanted { car, edge };
                    let flags = flags(inverted, false, false, format);
                    let ctx = Context::create_with(size, format, size, flags, wanted).unwrap();
                    println!("{} inverted={inverted} {wanted:?} {:?}", ctx.provider, ctx.patched);
                    assert_eq!(ctx.provider, "3.1.6");
                    assert_eq!(ctx.patched, Passes { disocclusion: car, interpolation: car || edge });
                }
            }
        }
        // SAFETY: the device outlives all eight contexts.
        unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    }

    #[test]
    #[ignore = "requires a physical Radeon and signed FSR runtime"]
    fn partial_pass_recreates_stock_context() {
        assert!(crate::host::host().unwrap().is_amd());
        println!("{}", ffx::prepare().unwrap());
        let size = [1280, 720];
        let format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        let flags = flags(false, false, false, format);
        for disocclusion in [false, true] {
            let mut first = Context::create_with(size, format, size, flags, Wanted::default()).unwrap();
            // Inject only the selection result. Both contexts use the stock SDK.
            first.patched = Passes { disocclusion, interpolation: !disocclusion };
            let next = first.require_pair(size, format, size, flags, Wanted { car: true, edge: true }).unwrap();
            assert_eq!(next.patched, Passes::default());
            assert!(!next.handle.is_null());
            println!("stock retry after disocclusion={disocclusion}, provider {}", next.provider);
        }
    }
}
