//! Swaps AMD's frame-interpolation passes for ours (`patches/fsr3-*.patch`,
//! compiled by `build.rs` from FidelityFX SDK v2.4.0) while a context is made
//! ([`creating`]), by hooking the device's `CreateComputePipelineState`.
//! AMD's passes are found by their DXBC checksums in the shipped
//! `amd_fidelityfx_framegeneration_dx12.dll` 4.0.2.4555 (FidelityFX SDK
//! v2.4.0). Ours keep AMD's root signatures.

use std::cell::Cell;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12Device_Vtbl,
};
use windows::core::{GUID, HRESULT, Interface};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

/// The disocclusion pass's permutations; only the depth direction matters.
const DISOCCLUSION: [u128; 8] = [
    0x65ea28952e20124c42d0b201d611f697,
    0x69066bbea278225532180a1ba949bc87,
    0x5083f9e65fa2b31cbfd747e42eac194a,
    0x965cde2b6e2c1a2c8ed242273a8d0c3e,
    0x6c946cbe30564cf4b25f560b8d1b24ff,
    0xaacc252bfd9144d0c612990c36bc794b,
    0xb6f7960897972fe0b433c3bade10d412,
    0x40500befd1463504f09f589f7c3f93de,
];

/// The interpolation pass's permutations; none changes what it does.
const INTERPOLATION: [u128; 4] = [
    0x42087d2125b40d15faf70440a3b81524,
    0xb95690a05f2a575a6b8dc591b5f24ee4,
    0x857e089c7bff8ca919a3ef6d20f5458c,
    0x28d8b64d8cde6d69353fda45537b1c44,
];

static DISOCCLUSION_STANDARD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/disocclusion.dxil"));
static DISOCCLUSION_INVERTED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/disocclusion-inverted.dxil"));
static INTERPOLATION_EDGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/interpolation.dxil"));
static INTERPOLATION_PLAIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/interpolation-no-edge.dxil"));

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wanted {
    pub(crate) car: bool,
    pub(crate) edge: bool,
}

impl Wanted {
    pub(crate) fn any(self) -> bool {
        self.car || self.edge
    }
}

/// Which of AMD's passes were swapped for ours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Passes {
    pub(crate) disocclusion: bool,
    pub(crate) interpolation: bool,
}

/// A leaked copy of the original method table, and the table's address.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TABLE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// While a context is made on this thread: depth inverted, wanted, swapped so far.
    static MAKING: Cell<Option<(bool, Wanted, Passes)>> = const { Cell::new(None) };
}

/// The checksum of a DXBC container: its bytes 4 to 20.
fn checksum(code: &[u8]) -> Option<u128> {
    let header = code.get(..20)?;
    (header[..4] == *b"DXBC").then(|| u128::from_be_bytes(header[4..20].try_into().unwrap()))
}

/// Hooks `CreateComputePipelineState` once; false if it could not be.
fn install(device: &ID3D12Device) -> bool {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: an interface pointer points at its method table's address.
    let table = unsafe { *(device.as_raw() as *const usize) };
    match TABLE.load(Relaxed) {
        0 => {}
        usize::MAX => return false,
        installed => return installed == table,
    }
    let words = size_of::<ID3D12Device_Vtbl>() / size_of::<usize>();
    let copy: &'static mut [usize] = Box::leak(vec![0usize; words].into_boxed_slice());
    // SAFETY: the table holds ID3D12Device's methods at least; it is read,
    // made writable, and one entry is replaced by a function of its type.
    unsafe {
        std::ptr::copy_nonoverlapping(table as *const usize, copy.as_mut_ptr(), words);
        ORIGINAL.store(copy.as_ptr() as usize, Relaxed);
        let mut old = 0;
        if VirtualProtect(table as *const c_void, size_of::<ID3D12Device_Vtbl>(), PAGE_READWRITE, &mut old) == 0 {
            tracing::warn!("FSR frame generation fixes: the host device's method table cannot be written; off");
            TABLE.store(usize::MAX, Relaxed);
            return false;
        }
        let vtbl = &mut *(table as *mut ID3D12Device_Vtbl);
        // One aligned pointer store: other threads see the old entry or the new.
        std::ptr::write_volatile(&mut vtbl.CreateComputePipelineState, create_compute);
        VirtualProtect(table as *const c_void, size_of::<ID3D12Device_Vtbl>(), old, &mut old);
    }
    TABLE.store(table, Relaxed);
    tracing::debug!("FSR frame generation fixes: the host device's compute pipeline creation is watched (method table {table:#x})");
    true
}

fn original() -> &'static ID3D12Device_Vtbl {
    // SAFETY: set before the entry is replaced, never freed.
    unsafe { &*(ORIGINAL.load(Relaxed) as *const ID3D12Device_Vtbl) }
}

/// Runs `f`, which makes a context on `device`, with the passes in `wanted`
/// swapped for ours; returns which were.
pub(crate) fn creating<T>(device: &ID3D12Device, inverted: bool, wanted: Wanted, f: impl FnOnce() -> T) -> (T, Passes) {
    if !wanted.any() || !install(device) {
        return (f(), Passes::default());
    }
    MAKING.with(|making| {
        making.set(Some((inverted, wanted, Passes::default())));
        let made = f();
        let swapped = making.replace(None).map_or_else(Passes::default, |(_, _, swapped)| swapped);
        (made, swapped)
    })
}

fn ours_for(hash: u128, inverted: bool, wanted: Wanted) -> Option<(&'static [u8], Passes)> {
    if wanted.car && DISOCCLUSION.contains(&hash) {
        let ours = if inverted { DISOCCLUSION_INVERTED } else { DISOCCLUSION_STANDARD };
        Some((ours, Passes { disocclusion: true, interpolation: false }))
    } else if wanted.any() && INTERPOLATION.contains(&hash) {
        let ours = if wanted.edge { INTERPOLATION_EDGE } else { INTERPOLATION_PLAIN };
        Some((ours, Passes { disocclusion: false, interpolation: true }))
    } else {
        None
    }
}

unsafe extern "system" fn create_compute(
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let create = original().CreateComputePipelineState;
    // SAFETY: the call as it was made, to the method it was made for; the
    // caller owns the description and the other pointers.
    unsafe {
        let making = MAKING.with(Cell::get);
        let code = desc.as_ref().map(|asked| asked.CS);
        let found = making.zip(code).and_then(|((inverted, wanted, _), code)| {
            if code.pShaderBytecode.is_null() || code.BytecodeLength < 20 {
                return None;
            }
            let bytes = std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), 20);
            ours_for(checksum(bytes)?, inverted, wanted)
        });
        let (Some((inverted, wanted, mut swapped)), Some((ours, pass))) = (making, found) else {
            return create(this, desc, iid, out);
        };
        // AMD's root signature, borrowed; only the bytecode changes.
        let mut patched = ManuallyDrop::new(desc.read());
        patched.CS = D3D12_SHADER_BYTECODE { pShaderBytecode: ours.as_ptr().cast(), BytecodeLength: ours.len() };
        let result = create(this, &*patched, iid, out);
        if result.is_ok() {
            swapped.disocclusion |= pass.disocclusion;
            swapped.interpolation |= pass.interpolation;
            MAKING.with(|m| m.set(Some((inverted, wanted, swapped))));
            result
        } else {
            tracing::warn!(
                hr = format_args!("{:#x}", result.0),
                disocclusion = pass.disocclusion,
                interpolation = pass.interpolation,
                "FSR frame generation fixes: our pass was refused; AMD's is used"
            );
            create(this, desc, iid, out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drivers refuse unsigned DXIL (a checksum of zeroes).
    #[test]
    fn ours_are_signed_dxbc_containers() {
        for ours in [DISOCCLUSION_STANDARD, DISOCCLUSION_INVERTED, INTERPOLATION_EDGE, INTERPOLATION_PLAIN] {
            let length = u32::from_le_bytes(ours[24..28].try_into().unwrap()) as usize;
            assert_eq!(length, ours.len());
            assert!(checksum(ours).is_some_and(|hash| hash != 0));
        }
    }

    #[test]
    fn each_pass_is_swapped_only_when_asked() {
        let car = Wanted { car: true, edge: false };
        let edge = Wanted { car: false, edge: true };
        let both = Wanted { car: true, edge: true };
        let (d, i) = (
            Passes { disocclusion: true, interpolation: false },
            Passes { disocclusion: false, interpolation: true },
        );
        let disocclusion = DISOCCLUSION[3];
        let interpolation = INTERPOLATION[2];
        let ours = |hash, inverted, wanted| ours_for(hash, inverted, wanted).map(|(o, p): (&[u8], _)| (o.as_ptr(), p));
        assert_eq!(ours(disocclusion, true, car), Some((DISOCCLUSION_INVERTED.as_ptr(), d)));
        assert_eq!(ours(disocclusion, false, both), Some((DISOCCLUSION_STANDARD.as_ptr(), d)));
        assert!(ours(disocclusion, false, edge).is_none());
        // The car fix takes the interpolation pass for its shadow, with the
        // edge fade only if that is asked for too.
        assert_eq!(ours(interpolation, false, car), Some((INTERPOLATION_PLAIN.as_ptr(), i)));
        assert_eq!(ours(interpolation, true, edge), Some((INTERPOLATION_EDGE.as_ptr(), i)));
        assert_eq!(ours(interpolation, true, both), Some((INTERPOLATION_EDGE.as_ptr(), i)));
        assert!(ours(0x1234, false, both).is_none());
    }
}
