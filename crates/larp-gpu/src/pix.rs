//! PIX on Windows (`LARP_PIX=1`): Microsoft's capture libraries loaded
//! before the host device is made.
//!
//! PIX takes a GPU capture (a frame's D3D12 calls, each timed when it is
//! replayed) or a timing capture of a program it launched, or of one that
//! loaded `WinPixGpuCapturer.dll` and `WinPixTimingCapturer.dll` itself
//! before its first D3D12 call: PIX then attaches to the running process.
//! They are loaded from the newest version folder of PIX's installation
//! (`%ProgramFiles%\Microsoft PIX\<version>`), as Microsoft's
//! `PIXLoadLatestWinPixGpuCapturerLibrary` does. Nothing is loaded without
//! the switch: the capturer hooks the device's calls.

use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the GPU capture library is in this process. The host then takes
/// only compiled pipelines that were made with it there, and without it
/// only those made without (`crate::pipeline`, the blobs' folder).
static CAPTURING: AtomicBool = AtomicBool::new(false);

/// Whether PIX's GPU capture library was loaded ([`load`]).
pub(crate) fn capturing() -> bool {
    CAPTURING.load(Ordering::Relaxed)
}

use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

/// The newest version folder of PIX's installation.
fn installed() -> Option<PathBuf> {
    let root = PathBuf::from(std::env::var_os("ProgramFiles")?).join("Microsoft PIX");
    std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("WinPixGpuCapturer.dll").is_file())
        .max()
}

/// Loads the capture libraries if the switch is set; says which, or why not.
pub(crate) fn load() {
    if std::env::var_os("LARP_PIX").is_none() {
        return;
    }
    let Some(folder) = installed() else {
        tracing::warn!("PIX (LARP_PIX): no WinPixGpuCapturer.dll under %ProgramFiles%\\Microsoft PIX; not loaded");
        return;
    };
    for name in ["WinPixGpuCapturer.dll", "WinPixTimingCapturer.dll"] {
        let path = folder.join(name);
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: a null-terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(path = %path.display(), %error, "PIX (LARP_PIX): a capture library did not load");
        } else {
            if name == "WinPixGpuCapturer.dll" {
                CAPTURING.store(true, Ordering::Relaxed);
            }
            tracing::debug!(path = %path.display(), "PIX (LARP_PIX): capture library loaded; PIX can attach to the process");
        }
    }
}

use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;

/// Independent of the PIX capturer. RGD needs paired events on one list
/// and a runtime with native PIX support. Cache the switch for hot paths.
pub(crate) fn markers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RGD_MARKERS").as_deref() == Ok("1"))
}

// Microsoft PixEvents, PIXEventsLegacy.h, EncodeBeginEventForContext.
// Only no-argument ASCII strings, packed at compile time for Windows.
pub(crate) struct Event {
    words: [u64; 8],
    bytes: u32,
}

impl Event {
    pub(crate) const fn new(label: &str) -> Self {
        let data = label.as_bytes();
        assert!(!data.is_empty() && data.len() < 40);
        let mut words = [0; 8];
        words[0] = 2 << 10; // BeginEvent_NoArgs, timestamp zero
        words[1] = 0xff2288aa;
        words[2] = (8 << 55) | (1 << 54); // eight-byte chunks, ANSI
        let mut i = 0;
        while i < data.len() {
            assert!(data[i].is_ascii_graphic() && data[i] != b'%');
            words[3 + i / 8] |= (data[i] as u64) << (8 * (i % 8));
            i += 1;
        }
        // Include a zero terminator even for an exact multiple of eight.
        Self { words, bytes: (4 + data.len() as u32 / 8) * 8 }
    }

    #[must_use]
    pub(crate) fn begin<'a>(&'static self, list: &'a ID3D12GraphicsCommandList) -> Option<Scope<'a>> {
        if !markers_on() {
            return None;
        }
        // SAFETY: the list is recording and the static PIX3 blob covers bytes.
        unsafe { list.BeginEvent(2, Some(self.words.as_ptr().cast()), self.bytes) };
        Some(Scope(list))
    }
}

pub(crate) struct Scope<'a>(&'a ID3D12GraphicsCommandList);

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        // SAFETY: each guard stays local to one recording pass, before Close.
        unsafe { self.0.EndEvent() };
    }
}

#[cfg(test)]
mod marker_tests {
    use super::*;

    #[test]
    fn legacy_packet_includes_terminator_at_word_boundary() {
        let event = Event::new("Dispatch");
        assert_eq!(event.bytes, 40);
        assert_eq!(&event.words[..3], &[0x800, 0xff2288aa, 0x0440000000000000]);
        assert_eq!(event.words[3].to_le_bytes(), *b"Dispatch");
        assert_eq!(event.words[4], 0);
        assert_eq!(Event::new("FSR").bytes, 32);
        assert_eq!(Event::new("FSR").words[3], 0x525346);
    }

    #[test]
    #[ignore = "requires D3D12 and LARP_RGD_MARKERS=1"]
    fn nested_scopes_submit_on_one_list() {
        use windows::Win32::Graphics::Direct3D12::*;
        let host = crate::host::host().unwrap();
        let device = &host.device;
        assert!(markers_on() && crate::host::names_on());
        // SAFETY: allocator and list live until completion on the direct queue.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            {
                let _outer = const { Event::new("Outer") }.begin(&list).unwrap();
                let _inner = const { Event::new("Dispatch") }.begin(&list).unwrap();
            }
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            host.run_own(&list, &fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while fence.GetCompletedValue() == 0 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(fence.GetCompletedValue(), 1);
            device.GetDeviceRemovedReason().unwrap();
        }
    }
}
