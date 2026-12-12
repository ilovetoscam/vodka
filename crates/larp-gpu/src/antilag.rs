//! Native Windows Radeon Anti-Lag 2, opt in with LARP_ANTILAG2=1.
//! Adapted from LarpCity 5258cb8a (gabrielcorreabsb via RedHex and eikkapine/jaxe).
//! Follow GPUOpen AntiLag2-SDK 390aa4a8 ffx_antilag2_dx12.h for state changes
//! and the separate null update immediately before polling input.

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

struct Api(*mut c_void);
// SAFETY: driver interface is invoked serially at tick_start(), matching SDK rules.
unsafe impl Send for Api {}
// SAFETY: synchronized via OnceLock and single-frame-origin serialization.
unsafe impl Sync for Api {}

impl Api {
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
    let api = Api(out);
    let hr = api.update(Some(MODE_OFF));
    if hr.0 != 0 {
        return Err(format!("driver refused Anti-Lag 2 initialization ({hr:?})"));
    }
    Ok(api)
}


fn advance(enabled: &mut bool, generating: bool, mut call: impl FnMut(Option<u32>) -> HRESULT) -> Result<(), HRESULT> {
    let desired = !generating;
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

pub(crate) fn tick_start() {
    static ASKED: OnceLock<bool> = OnceLock::new();
    if !*ASKED.get_or_init(|| std::env::var("LARP_ANTILAG2").is_ok_and(|s| s.trim() == "1"))
        || !larp_shader::emit::host_is_amd() || crate::host::on_wine()
    {
        return;
    }
    // Serialize the entire transition and sleep. No driver lookup until a non-FG tick.
    static ENABLED: Mutex<bool> = Mutex::new(false);
    static API: OnceLock<Option<Api>> = OnceLock::new();
    let mut enabled = ENABLED.lock().unwrap_or_else(|e| e.into_inner());
    let generating = crate::dlssfg::generated_each() != 0 || crate::xefg::presents() || crate::dlssfg::dlss_wanted();
    if generating && !*enabled {
        return;
    }
    let Some(api) = API.get_or_init(|| {
        let host = crate::host::host()?;
        create(&host.device).map_err(|why| tracing::warn!(%why, "Anti-Lag 2 unavailable")).ok()
    }) else { return };
    let was = *enabled;
    if let Err(hr) = advance(&mut enabled, generating, |mode| api.update(mode)) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(?hr, "Anti-Lag 2 update refused"));
    } else if was != *enabled {
        tracing::info!(enabled = *enabled, "Anti-Lag 2 mode changed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let api = create(&device).unwrap();
        let mut enabled = false;
        for fg in [false, false, true, true, false, true] {
            advance(&mut enabled, fg, |arg| api.update(arg)).unwrap();
        }
        assert!(!enabled);
    }
}
