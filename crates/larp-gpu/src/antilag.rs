//! Native Windows Radeon Anti-Lag 2, opt in with LARP_ANTILAG2=1.
//! Adapted from LarpCity 5258cb8a (gabrielcorreabsb via RedHex and eikkapine/jaxe).
//! Follow GPUOpen AntiLag2-SDK 390aa4a8 ffx_antilag2_dx12.h for state changes
//! and the separate null update immediately before polling input.
//! LARP_ANTILAG2_FSR=1 additionally enables the SDK v2 frame signals
//! for FSR. XeSS and DLSS remain excluded.

// Copyright (c) 2024 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;

use windows::core::{GUID, HRESULT, Interface};

/// `IAmdExtAntiLagApi` (`44085fbe-e839-40c5-bf38-0ebc5ab4d0a6`).
const IID_ANTI_LAG: GUID = GUID::from_u128(0x44085fbe_e839_40c5_bf38_0ebc5ab4d0a6);

/// SDK `APIData_v1`: 32 bytes.
#[repr(C)]
struct ApiDataV1 {
    size: u32,
    version: u32,
    /// [`MODE_ON`] or [`MODE_OFF`].
    mode: u32,
    control: *const u8,
    control_len: u32,
    max_fps: u32,
}
const _: () = assert!(std::mem::size_of::<ApiDataV1>() == 32);

/// The SDK's modes (`ffx_antilag2_dx12.h`: 0 quiet, 1 on, 2 off).
const MODE_ON: u32 = 1;
const MODE_OFF: u32 = 2;

impl ApiDataV1 {
    fn mode(mode: u32) -> ApiDataV1 {
        ApiDataV1 { size: 32, version: 1, mode, control: std::ptr::null(), control_len: 0, max_fps: 0 }
    }
}

/// `IUnknown` + `Update`.
#[repr(C)]
struct Vtbl {
    _query: usize,
    _add_ref: usize,
    release: unsafe extern "system" fn(this: *mut c_void) -> u32,
    update: unsafe extern "system" fn(this: *mut c_void, data: *mut c_void) -> HRESULT,
}

// AMD AntiLag2-SDK ffx_antilag2_dx12.h, APIData_v2 and Context.
// Explicit padding keeps all bytes initialized across the driver boundary.
#[repr(C)]
struct FrameData {
    size: u32,
    version: u32,
    flags: u32,
    pad: u32,
    index: u64,
    reserved: [u64; 19],
}

#[derive(Clone, Copy)]
enum Signal {
    EndRendering,
    Present(bool),
}

impl Signal {
    fn packet(self) -> FrameData {
        let flags = match self {
            Self::EndRendering => 1 << 5,
            Self::Present(interpolated) => (1 << 2) | ((interpolated as u32) << 3),
        };
        FrameData { size: 176, version: 2, flags, pad: 0, index: 0, reserved: [0; 19] }
    }
}

const FFX_ANTI_LAG: GUID = GUID::from_u128(0x5083ae5b_8070_4fca_8ee5_3582dd367d13);

// FidelityFX reads this context from its presentation thread. The SDK's
// SetFrameGenFrameType reads only the first field. The pointer never moves.
#[repr(C)]
struct Api(*mut c_void, u8, [u8; 3], u32);

#[repr(C)]
struct SwapData {
    context: *const Api,
    enabled: u8,
    pad: [u8; 7],
}

const _: () = {
    assert!(std::mem::size_of::<FrameData>() == 176);
    assert!(std::mem::offset_of!(FrameData, index) == 16);
    assert!(std::mem::size_of::<Api>() == 16);
    assert!(std::mem::size_of::<SwapData>() == 16);
};
// SAFETY: the SDK permits render, input and presentation threads to share this interface.
unsafe impl Send for Api {}
// SAFETY: immutable after publication. Only the input thread changes the mode.
unsafe impl Sync for Api {}

impl Api {
    fn signal(&self, signal: Signal) -> HRESULT {
        let mut data = signal.packet();
        // SAFETY: same live SDK interface as update, with a v2 packet for this call.
        unsafe {
            let vtbl = *(self.0 as *const *const Vtbl);
            ((*vtbl).update)(self.0, std::ptr::from_mut(&mut data).cast())
        }
    }

    fn publish(&'static self, swap: &IDXGISwapChain3, enabled: bool) -> windows::core::Result<()> {
        let data = SwapData { context: self, enabled: u8::from(enabled), pad: [0; 7] };
        // SAFETY: DXGI copies the inline packet. Its context lives for the process.
        unsafe { swap.SetPrivateData(&FFX_ANTI_LAG, 16, std::ptr::from_ref(&data).cast()) }
    }

    /// Set a mode only on changes. A null payload performs the per-frame wait.
    fn update(&self, mode: Option<u32>) -> HRESULT {
        let mut data = mode.map(ApiDataV1::mode);
        // SAFETY: live interface returned by AmdExtD3DCreateInterface; first word is its vtable;
        // `data` lives through the call.
        unsafe {
            let vtbl = *(self.0 as *const *const Vtbl);
            ((*vtbl).update)(self.0, data.as_mut().map_or(std::ptr::null_mut(), |d| std::ptr::from_mut(d).cast()))
        }
    }
}

impl Drop for Api {
    fn drop(&mut self) {
        // SAFETY: `Api` owns the one reference AmdExtD3DCreateInterface handed
        // out; releasing it once here frees an interface `create()` refused.
        unsafe {
            let vtbl = *(self.0 as *const *const Vtbl);
            ((*vtbl).release)(self.0);
        }
    }
}

fn create(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Result<Api, String> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows::core::s;
    type Create = unsafe extern "C" fn(
        outer: *mut c_void,
        riid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT;
    // SAFETY: queries already-loaded AMD D3D12 user-mode driver DLL.
    let module = unsafe { GetModuleHandleA(s!("amdxc64.dll")) }
        .map_err(|_| "amdxc64.dll not loaded".to_owned())?;
    // SAFETY: resolves documented AMD extension factory export.
    let proc = unsafe { GetProcAddress(module, s!("AmdExtD3DCreateInterface")) }
        .ok_or_else(|| "driver does not export AmdExtD3DCreateInterface".to_owned())?;
    // SAFETY: matches AMD Anti-Lag 2 SDK factory signature.
    let create_fn: Create = unsafe { std::mem::transmute(proc) };
    let mut out = std::ptr::null_mut();
    // SAFETY: host D3D12 device passed as outer IUnknown; out is local stack storage.
    let hr = unsafe { create_fn(device.as_raw(), &IID_ANTI_LAG, &mut out) };
    if hr.is_err() || out.is_null() {
        return Err(format!("driver returned no IAmdExtAntiLagApi ({hr:?})"));
    }
    let api = Api(out, 1, [0; 3], 0);
    let hr = api.update(Some(MODE_OFF));
    if hr.0 != 0 {
        return Err(format!("driver refused Anti-Lag 2 initialization ({hr:?})"));
    }
    Ok(api)
}


fn advance(enabled: &mut bool, suspended: bool, mut call: impl FnMut(Option<u32>) -> HRESULT) -> Result<(), HRESULT> {
    let desired = !suspended;
    if *enabled != desired {
        let hr = call(Some(if desired { MODE_ON } else { MODE_OFF }));
        if hr.is_err() {
            return Err(hr);
        }
        *enabled = desired;
    }
    if desired {
        let hr = call(None);
        if hr.is_err() {
            return Err(hr);
        }
    }
    Ok(())
}

static API: OnceLock<Option<Api>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static REFUSED: AtomicBool = AtomicBool::new(false);

fn fsr_requested() -> bool {
    static FG: OnceLock<bool> = OnceLock::new();
    *FG.get_or_init(|| std::env::var("LARP_ANTILAG2_FSR").is_ok_and(|s| s.trim() == "1"))
}

fn suspend(other: bool, generating: bool, fsr: bool, opted_in: bool, refused: bool) -> bool {
    other || (generating && (!fsr || !opted_in || refused))
}

fn refuse(hr: HRESULT) {
    if !REFUSED.swap(true, Ordering::AcqRel) {
        tracing::warn!(?hr, "Anti-Lag 2 frame signaling refused, suspending during generation");
    }
}

// Never wait for the input mutex from Present. The driver may be pacing
// input against the very submission or presentation in progress here.
fn frame_api() -> Option<&'static Api> {
    if !ACTIVE.load(Ordering::Acquire) || !fsr_requested() || REFUSED.load(Ordering::Acquire) {
        return None;
    }
    API.get()?.as_ref()
}

/// Once per source frame after submission. A FidelityFX proxy (3.1.1+)
/// reads the context and labels each actual flip itself.
pub(crate) fn end_rendering(swap: &IDXGISwapChain3, proxy: bool) {
    if let Some(api) = frame_api() {
        let hr = api.signal(Signal::EndRendering);
        if hr.is_err() {
            refuse(hr);
        }
    }
    if proxy && fsr_requested() && let Some(Some(api)) = API.get()
        && let Err(e) = api.publish(swap, frame_api().is_some())
    {
        refuse(e.code());
    }
}

/// For manually paced flips only, including a real frame shown on fallback.
pub(crate) fn before_flip(interpolated: bool) {
    if let Some(api) = frame_api() {
        let hr = api.signal(Signal::Present(interpolated));
        if hr.is_err() {
            refuse(hr);
        }
    }
}

pub(crate) fn tick_start() {
    static ASKED: OnceLock<bool> = OnceLock::new();
    if !*ASKED.get_or_init(|| std::env::var("LARP_ANTILAG2").is_ok_and(|s| s.trim() == "1"))
        || !larp_shader::emit::host_is_amd() || crate::host::on_wine()
    {
        return;
    }
    // Serialize mode changes and input pacing, independently of presentation.
    static ENABLED: Mutex<bool> = Mutex::new(false);
    let mut enabled = ENABLED.lock().unwrap_or_else(|e| e.into_inner());
    let suspended = suspend(
        crate::xefg::presents() || crate::dlssfg::dlss_wanted(),
        crate::dlssfg::generated_each() != 0,
        crate::dlssfg::running() == Some(crate::dlssfg::Generator::Fsr),
        fsr_requested(),
        REFUSED.load(Ordering::Acquire),
    );
    if suspended && !*enabled {
        return;
    }
    let Some(api) = API.get_or_init(|| {
        let host = crate::host::host()?;
        create(&host.device).map_err(|why| tracing::warn!(%why, "Anti-Lag 2 unavailable")).ok()
    }) else { return };
    let was = *enabled;
    let result = advance(&mut enabled, suspended, |mode| api.update(mode));
    ACTIVE.store(*enabled && result.is_ok(), Ordering::Release);
    if let Err(hr) = result {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(?hr, "Anti-Lag 2 update refused"));
    } else if was != *enabled {
        tracing::info!(enabled = *enabled, "Anti-Lag 2 mode changed");
    }
}

#[cfg(test)]
pub(crate) fn assert_proxy_active(swap: &IDXGISwapChain3) {
    let api = frame_api().expect("anti-lag active for FSR");
    let mut bytes = [0u8; 16];
    let mut size = 16;
    // SAFETY: the proxy forwards the query to the underlying swap chain.
    unsafe { swap.GetPrivateData(&FFX_ANTI_LAG, &mut size, bytes.as_mut_ptr().cast()).unwrap() };
    assert_eq!(size, 16);
    assert_eq!(&bytes[..8], &(std::ptr::from_ref(api) as usize).to_ne_bytes());
    assert_eq!(bytes[8], 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_fsr_allows_generation_and_refusal_is_scoped() {
        for mask in 0u8..32 {
            let [other, generating, fsr, opted, refused] = [1, 2, 4, 8, 16].map(|b| mask & b != 0);
            let expected = !other && (!generating || (opted && fsr && !refused));
            assert_eq!(!suspend(other, generating, fsr, opted, refused), expected);
        }
    }

    #[test]
    fn generated_then_real_has_one_end_marker_and_two_frame_types() {
        let frames = [Signal::EndRendering, Signal::Present(true), Signal::Present(false)];
        assert_eq!(frames.map(|s| s.packet().flags), [32, 12, 4]);
        for s in frames {
            let p = s.packet();
            assert_eq!((p.size, p.version, p.index, p.reserved), (176, 2, 0, [0; 19]));
        }
    }

    #[test]
    fn only_transitions_send_state_and_only_real_ticks_wait() {
        let mut enabled = false;
        let mut calls = Vec::new();
        for fg in [true, false, false, true, true, false] {
            advance(&mut enabled, fg, |arg| {
                calls.push(arg);
                HRESULT(0)
            }).unwrap();
        }
        assert_eq!(calls, [Some(MODE_ON), None, None, Some(MODE_OFF), Some(MODE_ON), None]);
    }

    #[test]
    fn refused_transitions_preserve_previous_mode_and_skip_sleep() {
        for mut enabled in [false, true] {
            let previous = enabled;
            assert!(advance(&mut enabled, previous, |arg| {
                assert!(arg.is_some());
                HRESULT(-1)
            }).is_err());
            assert_eq!(enabled, previous);
        }
    }

    #[test]
    #[ignore = "requires native Windows with a supported Radeon driver"]
    fn radeon_device_anti_lag_smoke() {
        use windows::Win32::Graphics::{Dxgi::*, Direct3D::D3D_FEATURE_LEVEL_12_0, Direct3D12::*};
        // SAFETY: local DXGI enumeration and D3D12 creation, COM wrappers own the returned references.
        let device: ID3D12Device = unsafe {
            let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let adapter = (0..).map_while(|i| factory.EnumAdapters1(i).ok())
                .find(|a| a.GetDesc1().unwrap().VendorId == 0x1002).expect("AMD adapter");
            let mut device = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            device.unwrap()
        };
        static TEST_API: OnceLock<Api> = OnceLock::new();
        let api = TEST_API.get_or_init(|| create(&device).unwrap());
        let mut enabled = false;
        for fg in [false, false, true, true, false, true] {
            advance(&mut enabled, fg, |arg| api.update(arg)).unwrap();
        }
        assert!(!enabled);
        advance(&mut enabled, false, |arg| api.update(arg)).unwrap();
        use windows::Win32::Graphics::Dxgi::Common::*;
        // SAFETY: offscreen composition chain, no HWND or display changes.
        unsafe {
            let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 128,
                Height: 64,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
                Scaling: DXGI_SCALING_STRETCH,
                AlphaMode: DXGI_ALPHA_MODE_IGNORE,
                ..Default::default()
            };
            let swap: IDXGISwapChain3 = factory.CreateSwapChainForComposition(&queue, &desc, None).unwrap().cast().unwrap();
            for active in [true, false] {
                api.publish(&swap, active).unwrap();
                let mut bytes = [0u8; 16];
                let mut size = 16;
                swap.GetPrivateData(&FFX_ANTI_LAG, &mut size, bytes.as_mut_ptr().cast()).unwrap();
                assert_eq!(size, 16);
                assert_eq!(&bytes[..8], &(std::ptr::from_ref(api) as usize).to_ne_bytes());
                assert_eq!(bytes[8], u8::from(active));
                assert_eq!(&bytes[9..], &[0; 7]);
            }
            api.signal(Signal::EndRendering).ok().unwrap();
            for generated in [true, false] {
                api.signal(Signal::Present(generated)).ok().unwrap();
                let result = swap.Present(0, DXGI_PRESENT(0));
                println!("offscreen Present interpolated={generated}: {result:?}");
                result.ok().unwrap();
            }
            device.GetDeviceRemovedReason().unwrap();
        }
        advance(&mut enabled, true, |arg| api.update(arg)).unwrap();
    }
}
