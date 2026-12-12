//! Optional spatial outlier rejection between the reflection spatial filter
//! and the opaque temporal resolve. Never sample the composite or albedo.
//! See larp-shader/src/emit/by_hash/code.rs for the producer/consumer pair.
use super::convert;
use crate::{barriers, host::HostList, resource::HostTexture};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RDNA_REFLECTIONS").as_deref() == Ok("1"))
        && larp_shader::emit::host_is_amd()
        && !super::ready()
}

const COLOR: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const HIT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;

fn eligible(d: &D3D12_RESOURCE_DESC, size: [u32; 2], format: DXGI_FORMAT) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.Format == format
        && d.Width == u64::from(size[0])
        && d.Height == size[1]
        && d.SampleDesc.Count == 1
        && d.MipLevels == 1
        && d.DepthOrArraySize == 1
        && d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        && !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Spatial,
    Resolve,
}

#[derive(Clone, Copy)]
pub(crate) enum Work<'a> {
    Direct([u32; 3]),
    Indirect(Args<'a>),
}

impl<'a> Work<'a> {
    pub(crate) fn indirect(
        buffer: &'a ID3D12Resource,
        offset: u64,
        max: u32,
        count: Option<u64>,
        stride: u32,
    ) -> Option<Self> {
        (max == 1 && count.is_none() && stride >= 12 && stride.is_multiple_of(4))
            .then_some(Self::Indirect(Args(buffer, offset)))
    }

    pub(crate) fn args(self) -> Option<Args<'a>> {
        match self {
            Self::Direct(_) => None,
            Self::Indirect(args) => Some(args),
        }
    }

    pub(crate) fn role(self, hash: &str, same_list: bool) -> Option<Role> {
        if let Self::Direct(groups) = self
            && groups.contains(&0)
        {
            return None;
        }
        // The second spatial variant has no verified hit-distance binding.
        match hash {
            "63381c3250b287fa" => Some(Role::Spatial),
            "71883e40620a567a" if same_list => Some(Role::Resolve),
            _ => None,
        }
    }
}

// Single-record ExecuteIndirect. Read the bounded record the host executes,
// including the first split record (later parts can only have smaller x).
// No count-buffer or multi-record inference from a CPU-side maximum.
#[derive(Clone, Copy)]
pub(crate) struct Args<'a>(&'a ID3D12Resource, u64);

struct Gate {
    buffer: Arc<ID3D12Resource>,
    mask: u32,
}

impl Gate {
    fn new(list: &HostList) -> Option<Self> {
        static POOL: Mutex<Vec<Arc<ID3D12Resource>>> = Mutex::new(Vec::new());
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let buffer = if let Some(b) = pool.iter().find(|b| Arc::strong_count(b) == 1) {
            b.clone()
        } else {
            if pool.len() >= 8 {
                return None;
            }
            let b = Arc::new(crate::host::host()?.uav_buffer(crate::hostmem::Pool::Bind, 32)?);
            pool.push(b.clone());
            b
        };
        // Even a dropped pair may have a pending snapshot on the GPU.
        list.hold(Box::new(buffer.clone()));
        Some(Self { buffer, mask: 0 })
    }

    fn snapshot(&mut self, list: &HostList, Args(src, at): Args<'_>, second: bool) -> bool {
        // SAFETY: the source belongs to this recording and is retained below.
        let d = unsafe { src.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || at % 4 != 0
            || at.checked_add(12).is_none_or(|end| end > d.Width)
        {
            return false;
        }
        let offset = if second { 12 } else { 0 };
        self.mask |= if second { 2 } else { 1 };
        list.keep(src);
        list.note_gpu_work();
        // The title and clamp barriers order indirect fetches, not copy reads.
        barriers::buffer_wait(
            list,
            src,
            [
                barriers::SYNC_ALL,
                barriers::SYNC_COPY | barriers::SYNC_EXECUTE_INDIRECT,
            ],
            [barriers::ACCESS_COMMON, barriers::ACCESS_COMMON],
        );

        // SAFETY: disjoint 12-byte regions in our private 32-byte buffer.
        unsafe {
            list.list
                .CopyBufferRegion(self.buffer.as_ref(), offset, src, at, 12);
        }
        // The source may be reused by an argument writer after ExecuteIndirect.
        barriers::buffer_wait(
            list,
            src,
            [barriers::SYNC_COPY, barriers::SYNC_ALL],
            [barriers::ACCESS_COPY_SOURCE, barriers::ACCESS_COMMON],
        );
        true
    }

    fn begin(&self, list: &HostList, pass: &Pass) {
        let b = self.buffer.as_ref();
        barriers::buffer_wait(
            list,
            b,
            [barriers::SYNC_COPY, barriers::SYNC_COMPUTE_SHADING],
            [
                barriers::ACCESS_COPY_DEST,
                barriers::ACCESS_UNORDERED_ACCESS,
            ],
        );
        // SAFETY: the list holds this unique slot through retirement.
        unsafe {
            list.list.SetComputeRootSignature(&pass.root);
            list.list.SetPipelineState(&pass.pso);
            list.list
                .SetComputeRootUnorderedAccessView(0, b.GetGPUVirtualAddress());
            list.list.SetComputeRoot32BitConstant(1, self.mask, 0);
            list.list.Dispatch(1, 1, 1);
            // PREDICATION and INDIRECT_ARGUMENT share the same sync/access bits.
            barriers::buffer_wait(
                list,
                b,
                [
                    barriers::SYNC_COMPUTE_SHADING,
                    barriers::SYNC_EXECUTE_INDIRECT,
                ],
                [
                    barriers::ACCESS_UNORDERED_ACCESS,
                    barriers::ACCESS_INDIRECT_ARGUMENT,
                ],
            );
            list.list
                .SetPredication(b, 24, D3D12_PREDICATION_OP_EQUAL_ZERO);
        }
    }

    fn end(&self, list: &HostList) {
        // SAFETY: no other pass on the list installs predication. Restore
        // unconditional execution before the original temporal resolve.
        unsafe {
            list.list
                .SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO)
        };
    }
}

const CHECK: &str = r#"
RWByteAddressBuffer args : register(u0);
cbuffer Mode : register(b0) { uint mask; };
[RootSignature("UAV(u0), RootConstants(num32BitConstants=1,b0)")]
[numthreads(1,1,1)]
void main() {
    bool spatial = (mask & 1) == 0 || all(args.Load3(0) != 0);
    bool resolve = (mask & 2) == 0 || all(args.Load3(12) != 0);
    args.Store2(24, uint2(spatial && resolve ? 1u : 0u, 0u));
}
"#;

pub(crate) fn table_texture(table: u64, word: u32, producer: bool) -> Option<Arc<HostTexture>> {
    use crate::descriptor::View;
    if table == 0 {
        return None;
    }
    let view = crate::descriptor::view(table.checked_add(u64::from(word) * 4)?)?;
    let (resource, desc) = match (producer, view) {
        (true, View::Unordered(r, 0, d)) | (false, View::Shader(r, d)) => (r, d),
        _ => return None,
    };
    let held = crate::resource::held_texture(resource)?;
    let copy = crate::resource::host_copy_made(held.get())?;
    // A typeless reinterpretation or packed integer view is not radiance.
    if let Some(words) = desc {
        // SAFETY: the live host copy owns the D3D12 resource.
        let format = unsafe { copy.texture.GetDesc() }.Format.0 as u32;
        if crate::resource::pc_format(words[0]) != format {
            return None;
        }
    }
    Some(copy)
}

pub(crate) struct Pair {
    gate: Option<Gate>,
    color: Weak<HostTexture>,
    hit: Weak<HostTexture>,
    size: [u32; 2],
}

impl Pair {
    // Slot 1, word 56 is the existing RR hit-distance guide. Require exactly
    // one other matching full-resolution floating-point colour UAV.
    pub(crate) fn from_outputs(
        outputs: impl Iterator<Item = (u8, u32, Arc<HostTexture>)>,
    ) -> Option<Self> {
        let [w, h, ..] = crate::dlss::dispatch_sizes()?;
        Self::select([w, h], outputs)
    }

    fn select(
        size: [u32; 2],
        outputs: impl Iterator<Item = (u8, u32, Arc<HostTexture>)>,
    ) -> Option<Self> {
        let (mut color, mut hit) = (None, None);
        for (slot, word, tex) in outputs {
            // SAFETY: the Arc owns this resource.
            let d = unsafe { tex.texture.GetDesc() };
            if (slot, word) == (1, 56) {
                if !(eligible(&d, size, HIT) || eligible(&d, size, DXGI_FORMAT_R32_FLOAT)) {
                    return None;
                }
                if hit.replace(Arc::downgrade(&tex)).is_some() {
                    return None;
                }
            } else if eligible(&d, size, COLOR) && color.replace(Arc::downgrade(&tex)).is_some() {
                return None;
            }
        }
        Some(Self {
            gate: None,
            color: color?,
            hit: hit?,
            size,
        })
    }

    pub(crate) fn snapshot(
        mut self,
        list: &HostList,
        args: Option<Args<'_>>,
        second: bool,
    ) -> Option<Self> {
        if let Some(args) = args {
            if self.gate.is_none() {
                self.gate = Some(Gate::new(list)?);
            }
            if !self.gate.as_mut()?.snapshot(list, args, second) {
                return None;
            }
        }
        Some(self)
    }

    pub(crate) fn resolve(
        self,
        list: &HostList,
        inputs: impl Iterator<Item = Arc<HostTexture>>,
    ) -> bool {
        let (Some(color), Some(hit)) = (self.color.upgrade(), self.hit.upgrade()) else {
            return false;
        };
        let mut matched = [false; 2];
        for tex in inputs {
            matched[0] |= Arc::ptr_eq(&tex, &color);
            matched[1] |= Arc::ptr_eq(&tex, &hit);
        }
        if list.compute || matched != [true, true] || color.rest().is_some() || hit.rest().is_some()
        {
            return false;
        }
        let (Some(layout), Some(hit_layout)) =
            (list.layout_of_now(&color, 0), list.layout_of_now(&hit, 0))
        else {
            return false;
        };
        // Require an explicit read layout. A common layout alone is not
        // evidence of a transition from the preceding UAV writes.
        if ![layout, hit_layout].into_iter().all(|l| {
            l != barriers::LAYOUT_COMMON && barriers::holds(l, barriers::ACCESS_SHADER_RESOURCE)
        }) {
            return false;
        }
        match record(
            list,
            &color.texture,
            &hit.texture,
            self.size,
            layout,
            self.gate.as_ref(),
        ) {
            Ok(()) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(
                    || tracing::info!(size = ?self.size, "Radeon reflection filter recorded"),
                );
                true
            }
            Err(why) => {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| tracing::warn!(%why, "Radeon reflection filter skipped"));
                false
            }
        }
    }
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn build(device: &ID3D12Device, source: &str) -> Result<Pass, String> {
    let code = crate::host::compile(
        source,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .map_err(|e| e.to_string())?;
    // SAFETY: the shader carries its root signature. The descriptor borrows
    // the root and bytecode until creation returns.
    unsafe {
        let root: ID3D12RootSignature = device
            .CreateRootSignature(0, &code)
            .map_err(|e| e.to_string())?;
        let pso = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .map_err(|e| e.to_string())?;
        Ok(Pass { root, pso })
    }
}

// One scratch texture per in-flight list. Never alias across queues.
// A size change releases idle old textures and lists retain busy ones.
fn scratch(device: &ID3D12Device, size: [u32; 2]) -> Result<Arc<ID3D12Resource>, String> {
    type Pool = ([u32; 2], Vec<Arc<ID3D12Resource>>);
    static POOL: Mutex<Pool> = Mutex::new(([0, 0], Vec::new()));
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.0 != size {
        *pool = (size, Vec::new());
    }
    if let Some(t) = pool.1.iter().find(|t| Arc::strong_count(t) == 1) {
        return Ok(t.clone());
    }
    // Bound the retained scratch allocation to 96 MiB across slots.
    let bytes = u64::from(size[0]) * u64::from(size[1]) * 8;
    if pool.1.len() >= 3 || bytes * (pool.1.len() as u64 + 1) > 96 << 20 {
        return Err("all scratch textures busy".into());
    }
    let tex = Arc::new(convert::create_texture(device, size, COLOR).map_err(|e| e.to_string())?);
    pool.1.push(tex.clone());
    Ok(tex)
}

fn record(
    list: &HostList,
    color: &ID3D12Resource,
    hit: &ID3D12Resource,
    size: [u32; 2],
    layout: u32,
    gate: Option<&Gate>,
) -> Result<(), String> {
    static PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    let device = &crate::host::host().ok_or("no device")?.device;
    let pass = PASS
        .get_or_init(|| build(device, include_str!("reflection.hlsl")))
        .as_ref()
        .map_err(Clone::clone)?;
    static CHECK_PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    let check = gate
        .map(|g| {
            CHECK_PASS
                .get_or_init(|| build(device, CHECK))
                .as_ref()
                .map(|p| (g, p))
                .map_err(Clone::clone)
        })
        .transpose()?;
    let temp = scratch(device, size)?;
    let (heap, slot) = convert::views_slot(list, device).map_err(|e| e.to_string())?;
    list.keep(&heap);
    list.keep(color);
    list.keep(hit);
    list.hold(Box::new(temp.clone()));
    let [write, read] = barriers::srv_to_uav_around(&temp);
    let all = [u32::MAX, 0, 0, 0, 0, 0];
    let [to_src, from_src] =
        barriers::around(&temp, all, read.layout[1], barriers::ACCESS_COPY_SOURCE);
    let [to_dst, from_dst] = barriers::around(color, all, layout, barriers::ACCESS_COPY_DEST);
    list.note_gpu_work();
    // SAFETY: one unique ring slot pinned through completion. Same-size,
    // single-mip typed resources. All temporary layouts are restored.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let offset = convert::slot_offset(slot, step);
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr + offset;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * step,
        };
        device.CreateShaderResourceView(color, None, at(0));
        device.CreateShaderResourceView(hit, None, at(1));
        device.CreateUnorderedAccessView(temp.as_ref(), None, None, at(2));
        let table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64,
        };
        if let Some((g, p)) = check {
            g.begin(list, p);
        }
        barriers::record_textures(&list.list, &[write]);
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&pass.root);
        list.list.SetPipelineState(&pass.pso);
        list.list.SetComputeRootDescriptorTable(0, table);
        list.list
            .Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        barriers::record_textures(&list.list, &[read]);
        barriers::record_textures(&list.list, &[to_src, to_dst]);
        list.list.CopyResource(color, temp.as_ref());
        barriers::record_textures(&list.list, &[from_src, from_dst]);
        if let Some((g, _)) = check {
            g.end(list);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_nonempty_spatial_and_same_list_resolve_qualify() {
        let spatial = "63381c3250b287fa";
        let resolve = "71883e40620a567a";
        for groups in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
            assert_eq!(Work::Direct(groups).role(spatial, false), None);
            assert_eq!(Work::Direct(groups).role(resolve, true), None);
        }
        let groups = [30, 17, 1];
        assert_eq!(
            Work::Direct(groups).role(spatial, false),
            Some(Role::Spatial)
        );
        assert_eq!(
            Work::Direct(groups).role(resolve, true),
            Some(Role::Resolve)
        );
        assert_eq!(Work::Direct(groups).role(resolve, false), None);
        assert_eq!(Work::Direct(groups).role("ff6fdf23ce0b9048", true), None);
        assert_eq!(Work::Direct(groups).role("other", true), None);
    }

    #[test]
    fn rejects_wrong_size_format_and_multisampling() {
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 17,
            Height: 9,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: COLOR,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(eligible(&d, [17, 9], COLOR));
        assert!(!eligible(&d, [16, 9], COLOR));
        assert!(!eligible(&d, [17, 9], HIT));
        d.SampleDesc.Count = 2;
        assert!(!eligible(&d, [17, 9], COLOR));
    }

    #[test]
    #[ignore = "requires a physical Radeon with enhanced barriers and LARP_RDNA_REFLECTIONS=1"]
    fn radeon_reflection_outliers_and_edges() {
        for (spatial, resolve, expected) in [
            (None, None, true),
            (Some([1, 1, 1]), Some([65536, 1, 1]), true),
            (Some([1, 1, 1]), Some([4096, 4096, 1]), false),
            (Some([3, 2, 1]), Some([1, 1, 1]), true),
            (Some([0, 2, 1]), Some([1, 1, 1]), false),
            (Some([3, 2, 1]), Some([1, 0, 1]), false),
            (None, Some([1, 1, 0]), false),
            (Some([0, 2, 1]), None, false),
            (Some([1, 1, 1]), None, true),
            (None, Some([1, 1, 1]), true),
        ] {
            check_pixels(spatial, resolve, expected);
        }
    }

    fn check_pixels(spatial: Option<[u32; 3]>, resolve: Option<[u32; 3]>, filtered: bool) {
        use windows::Win32::Foundation::RECT;
        let host = crate::host::host().unwrap();
        assert!(enabled());
        let device = &host.device;
        let size = [17, 9];
        let list = host.new_list().unwrap();
        let layout = barriers::state_layout(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32);
        // SAFETY: all resources remain live through the direct queue fence.
        unsafe {
            let color_owner = crate::resource::reflection_fixture(COLOR.0 as u32, layout);
            let hit_owner = crate::resource::reflection_fixture(HIT.0 as u32, layout);
            let mut table = [0u64; 40];
            let base = table.as_mut_ptr() as u64;
            let null = std::ptr::null_mut();
            let default = std::ptr::null();
            crate::descriptor::create_uav(null, color_owner.get(), null, default, base + 48 * 4);
            crate::descriptor::create_uav(null, hit_owner.get(), null, default, base + 56 * 4);
            crate::descriptor::create_srv(null, color_owner.get(), default, base);
            crate::descriptor::create_srv(null, hit_owner.get(), default, base + 8 * 4);
            assert!(table_texture(0, 56, true).is_none());
            assert!(table_texture(u64::MAX - 3, 56, true).is_none());
            assert!(table_texture(base, 48, false).is_none());
            assert!(table_texture(base, 0, true).is_none());
            let color = crate::resource::host_side(color_owner.get()).unwrap().0;
            let hit = crate::resource::host_side(hit_owner.get()).unwrap().0;
            let mut cast = [0u32; 10];
            cast[0] = DXGI_FORMAT_R32_UINT.0 as u32;
            cast[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
            crate::descriptor::create_srv(null, color_owner.get(), &cast, base + 16 * 4);
            assert!(table_texture(base, 16, false).is_none());
            list.list.ResourceBarrier(&[&color, &hit].map(|tex| {
                crate::host::transition(
                    &tex.texture,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )
            }));
            let c = host.rtv(0, Some(&color.texture), None);
            let h = host.rtv(1, Some(&hit.texture), None);
            let rect = |x| RECT {
                left: x,
                top: 4,
                right: x + 1,
                bottom: 5,
            };
            list.list
                .ClearRenderTargetView(c, &[1.0, 0.5, 0.25, 0.5], None);
            list.list.ClearRenderTargetView(
                c,
                &[16.0, 8.0, 4.0, 0.5],
                Some(&[rect(0), rect(4), rect(8), rect(12)]),
            );
            list.list.ClearRenderTargetView(h, &[2.0; 4], None);
            list.list
                .ClearRenderTargetView(h, &[5.0; 4], Some(&[rect(9)]));
            list.list
                .ClearRenderTargetView(h, &[0.0; 4], Some(&[rect(12)]));
            for tex in [&color, &hit] {
                list.list.ResourceBarrier(&[crate::host::transition(
                    &tex.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                )]);
            }
            let pair = || {
                Pair::select(
                    size,
                    [48, 56]
                        .into_iter()
                        .map(|word| (1, word, table_texture(base, word, true).unwrap())),
                )
                .unwrap()
            };
            assert!(
                Pair::select(
                    size,
                    [
                        (1, 48, color.clone()),
                        (1, 64, color.clone()),
                        (1, 56, hit.clone())
                    ]
                    .into_iter()
                )
                .is_none()
            );
            crate::draw::State::check_dropped_reflections(&list, pair);
            assert!(!pair().resolve(&list, [color.clone()].into_iter()));
            let other = crate::resource::reflection_fixture(HIT.0 as u32, layout);
            let wrong_hit = crate::resource::host_side(other.get()).unwrap().0;
            crate::descriptor::create_srv(null, other.get(), default, base + 24 * 4);
            assert!(table_texture(base, 24, false).is_some());
            drop(other);
            assert!(table_texture(base, 24, false).is_none());
            assert!(!pair().resolve(&list, [color.clone(), wrong_hit].into_iter()));
            let a = scratch(device, size).unwrap();
            let b = scratch(device, size).unwrap();
            let c = scratch(device, size).unwrap();
            assert!(scratch(device, size).is_err());
            assert!(!Arc::ptr_eq(&a, &b) && !Arc::ptr_eq(&b, &c));
            drop((a, b, c));
            let (src, data) = host.upload_buffer(crate::hostmem::Pool::Bind, 32).unwrap();
            data.add(4)
                .cast::<[u32; 3]>()
                .write_unaligned(spatial.unwrap_or_default());
            data.add(20)
                .cast::<[u32; 3]>()
                .write_unaligned(resolve.unwrap_or_default());
            assert!(
                pair()
                    .snapshot(&list, Some(Args(&src, u64::MAX - 3)), false)
                    .is_none()
            );
            assert!(pair().snapshot(&list, Some(Args(&src, 1)), false).is_none());
            for (max, count, stride) in [
                (0, None, 12),
                (2, None, 12),
                (1, Some(0), 12),
                (1, None, 8),
                (1, None, 13),
            ] {
                assert!(Work::indirect(&src, 4, max, count, stride).is_none());
            }
            let spatial_work = spatial
                .map(|_| Work::indirect(&src, 4, 1, None, 12).unwrap())
                .unwrap_or(Work::Direct([1; 3]));
            assert_eq!(
                spatial_work.role("63381c3250b287fa", false),
                Some(Role::Spatial)
            );
            let pending = pair().snapshot(&list, spatial_work.args(), false).unwrap();
            let counter = host.uav_buffer(crate::hostmem::Pool::Bind, 8).unwrap();
            let (zero, zeros) = host.upload_buffer(crate::hostmem::Pool::Bind, 8).unwrap();
            zeros.cast::<u64>().write_unaligned(0);
            list.list.CopyBufferRegion(&counter, 0, &zero, 0, 8);
            list.list.ResourceBarrier(&[crate::host::transition(
                &counter,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            let probe = build(
                device,
                r#"
                RWByteAddressBuffer count : register(u0);
                cbuffer Index : register(b0) { uint offset; };
                [RootSignature("UAV(u0), RootConstants(num32BitConstants=1,b0)")]
                [numthreads(1,1,1)]
                void main() { uint old; count.InterlockedAdd(offset, 1, old); }
            "#,
            )
            .unwrap();
            let sig = crate::draw::host_signature_made(2, 12).unwrap();
            let run = |arg: Option<Args<'_>>, offset: u32| {
                list.list.SetComputeRootSignature(&probe.root);
                list.list.SetPipelineState(&probe.pso);
                list.list
                    .SetComputeRootUnorderedAccessView(0, counter.GetGPUVirtualAddress());
                list.list.SetComputeRoot32BitConstant(1, offset, 0);
                if let Some(Args(b, at)) = arg {
                    list.list.ExecuteIndirect(&sig, 1, b, at, None, 0);
                } else {
                    list.list.Dispatch(1, 1, 1);
                }
            };
            run(spatial.map(|_| Args(&src, 4)), 0);
            let split = resolve.map(|_| {
                crate::indirect::bound_split(&list, (&src, 20), "71883e40620a567a").unwrap()
            });
            let resolve_work = split
                .as_ref()
                .map(|(b, at)| Work::indirect(b, *at, 1, None, 12).unwrap())
                .unwrap_or(Work::Direct([1; 3]));
            assert_eq!(
                resolve_work.role("71883e40620a567a", true),
                Some(Role::Resolve)
            );
            let pending = pending.snapshot(&list, resolve_work.args(), true).unwrap();
            assert!(
                pending.resolve(
                    &list,
                    [0, 8]
                        .into_iter()
                        .map(|word| table_texture(base, word, false).unwrap())
                )
            );
            if let Some((b, at)) = &split {
                for part in 0..crate::indirect::SPLIT {
                    run(
                        Some(Args(b, *at + u64::from(part) * crate::indirect::PART_BYTES)),
                        4,
                    );
                }
            } else {
                run(None, 4);
            }
            list.list.ResourceBarrier(&[crate::host::transition(
                &counter,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let counts = host
                .read_back_buffer(crate::hostmem::Pool::ReadBack, 8)
                .unwrap();
            list.list.CopyBufferRegion(&counts, 0, &counter, 0, 8);
            list.list.ResourceBarrier(&[crate::host::transition(
                &color.texture,
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (buffer, footprint) =
                crate::capture::read_back(device, &list.list, &color.texture).unwrap();
            list.close();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.run_own(&list.list, &fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while fence.GetCompletedValue() == 0 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(fence.GetCompletedValue(), 1);
            let mut ptr = std::ptr::null_mut();
            counts.Map(0, None, Some(&mut ptr)).unwrap();
            let actual = ptr.cast::<[u32; 2]>().read_unaligned();
            counts.Unmap(0, None);
            let groups = |v: Option<[u32; 3]>| v.unwrap_or([1; 3]).iter().product::<u32>();
            let expected = [
                groups(spatial),
                if groups(resolve) > 1 << 20 {
                    0
                } else {
                    groups(resolve)
                },
            ];
            assert_eq!(actual, expected);
            eprintln!("executed {actual:?}, filter {filtered}");
            buffer.Map(0, None, Some(&mut ptr)).unwrap();
            let mut values = Vec::new();
            for y in 0..9 {
                let offset = footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize;
                let row = ptr.cast::<u8>().add(offset).cast::<[u16; 4]>();
                values.extend_from_slice(std::slice::from_raw_parts(row, 17));
            }
            buffer.Unmap(0, None);
            list.release();
            device.GetDeviceRemovedReason().unwrap();
            for (i, pixel) in values.iter().enumerate() {
                let expected = match (i % 17, i / 17) {
                    (4, 4) if filtered => [0x4000, 0x3c00, 0x3800, 0x3800],
                    (0 | 4 | 8 | 12, 4) => [0x4c00, 0x4800, 0x4400, 0x3800],
                    _ => [0x3c00, 0x3800, 0x3400, 0x3800],
                };
                assert_eq!(
                    *pixel, expected,
                    "pixel {i}, spatial={spatial:?}, resolve={resolve:?}"
                );
            }
        }
    }
}
