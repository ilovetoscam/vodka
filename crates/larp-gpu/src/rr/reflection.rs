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

// Only adjacent non-empty direct dispatches can form a pair. The other
// spatial variant has no verified hit-distance binding.
pub(crate) fn role(hash: &str, groups: [u32; 3], same_list: bool) -> Option<Role> {
    if groups.contains(&0) {
        return None;
    }
    match hash {
        "63381c3250b287fa" => Some(Role::Spatial),
        "71883e40620a567a" if same_list => Some(Role::Resolve),
        _ => None,
    }
}

pub(crate) struct Pair {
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
            color: color?,
            hit: hit?,
            size,
        })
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
        if ![layout, hit_layout]
            .into_iter()
            .all(|l| l != barriers::LAYOUT_COMMON && barriers::holds(l, barriers::ACCESS_SHADER_RESOURCE))
        {
            return false;
        }
        match record(list, &color.texture, &hit.texture, self.size, layout) {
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

fn build(device: &ID3D12Device) -> Result<Pass, String> {
    let code = crate::host::compile(
        include_str!("reflection.hlsl"),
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
) -> Result<(), String> {
    static PASS: OnceLock<Result<Pass, String>> = OnceLock::new();
    let device = &crate::host::host().ok_or("no device")?.device;
    let pass = PASS
        .get_or_init(|| build(device))
        .as_ref()
        .map_err(Clone::clone)?;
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
            assert_eq!(role(spatial, groups, false), None);
            assert_eq!(role(resolve, groups, true), None);
        }
        let groups = [30, 17, 1];
        assert_eq!(role(spatial, groups, false), Some(Role::Spatial));
        assert_eq!(role(resolve, groups, true), Some(Role::Resolve));
        assert_eq!(role(resolve, groups, false), None);
        assert_eq!(role("ff6fdf23ce0b9048", groups, true), None);
        assert_eq!(role("other", groups, true), None);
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
        use windows::Win32::Foundation::RECT;
        let host = crate::host::host().unwrap();
        assert!(enabled());
        let device = &host.device;
        let size = [17, 9];
        let list = host.new_list().unwrap();
        let layout = barriers::state_layout(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32);
        // SAFETY: all resources remain live through the direct queue fence.
        unsafe {
            let make = |fmt| {
                let mut tex = None;
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 17,
                    Height: 9,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: fmt,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                        | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut tex,
                    )
                    .unwrap();
                Arc::new(HostTexture::for_reflection_test(tex.unwrap(), layout))
            };
            let color = make(COLOR);
            let hit = make(HIT);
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
                    [(1, 48, color.clone()), (1, 56, hit.clone())].into_iter(),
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
            let wrong_hit = make(HIT);
            assert!(!pair().resolve(&list, [color.clone(), wrong_hit].into_iter()));
            let a = scratch(device, size).unwrap();
            let b = scratch(device, size).unwrap();
            let c = scratch(device, size).unwrap();
            assert!(scratch(device, size).is_err());
            assert!(!Arc::ptr_eq(&a, &b) && !Arc::ptr_eq(&b, &c));
            drop((a,b,c));
            assert!(pair().resolve(&list, [color.clone(), hit.clone()].into_iter()));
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
                    (4, 4) => [0x4000, 0x3c00, 0x3800, 0x3800],
                    (0 | 8 | 12, 4) => [0x4c00, 0x4800, 0x4400, 0x3800],
                    _ => [0x3c00, 0x3800, 0x3400, 0x3800],
                };
                assert_eq!(*pixel, expected, "pixel {i}");
            }
        }
    }
}
