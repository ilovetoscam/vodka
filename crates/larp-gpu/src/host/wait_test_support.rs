use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use super::*;

pub(crate) struct QueueGate(ID3D12Fence, Sender<()>);

impl QueueGate {
    pub(crate) fn new(host: &Host, queue: usize, timeout: Duration) -> Self {
        Self::on_queue(host, &host.queues[queue], timeout)
    }

    fn on_queue(host: &Host, queue: &ID3D12CommandQueue, timeout: Duration) -> Self {
        let fence: ID3D12Fence =
            unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { queue.Wait(&fence, 1) }.unwrap();
        let (cancel, stopped) = channel();
        let watchdog_fence = fence.clone();
        // Keep a synchronous submission from hanging the suite if it
        // incorrectly waits for this queue before the test can resume it.
        std::thread::spawn(move || {
            if stopped.recv_timeout(timeout).is_err() {
                let _ = unsafe { watchdog_fence.Signal(1) };
            }
        });
        Self(fence, cancel)
    }

    pub(crate) fn is_closed(&self) -> bool {
        unsafe { self.0.GetCompletedValue() == 0 }
    }
}

impl Drop for QueueGate {
    fn drop(&mut self) {
        let result = unsafe { self.0.Signal(1) };
        let _ = self.1.send(());
        if !std::thread::panicking() {
            result.expect("release the host queue gate");
        }
    }
}

#[derive(Debug)]
pub(crate) struct QueueState {
    pub signalled: u64,
    pub completed: u64,
    pub waited_for_other: u64,
}

pub(crate) fn queue_state(host: &Host, queue: usize) -> QueueState {
    QueueState {
        signalled: host.signalled[queue].load(Ordering::Acquire),
        completed: unsafe { host.fences[queue].GetCompletedValue() },
        waited_for_other: host.waited.lock().unwrap_or_else(|e| e.into_inner())[queue],
    }
}

pub(crate) fn adapter_name(host: &Host) -> String {
    let adapter = host
        .adapter
        .as_ref()
        .expect("identify the test's D3D12 adapter");
    let description = unsafe { adapter.GetDesc1() }.expect("describe the test's D3D12 adapter");
    String::from_utf16_lossy(&description.Description)
        .trim_end_matches('\0')
        .to_owned()
}

#[test]
#[ignore = "requires a D3D12 adapter with graphics and copy queues"]
fn sparse_unmap_waits_for_pending_copies() {
    let host = host().expect("a D3D12 device with enhanced barriers");
    println!("D3D12 adapter: {}", adapter_name(host));
    let _submission = host.submitted.lock().unwrap();
    let gate = QueueGate::on_queue(host, &host.copy_queue, Duration::from_secs(5));
    let progress: ID3D12Fence =
        unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();

    // Publish the queued gate through the same fence as an outstanding upload.
    COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
    host.signal_copies();
    let pending = host.copy_sent.load(Ordering::Acquire);

    let ordered = host.tiles_after_copies();
    host.tiles_send(false, |graphics| {
        let waited = host.copy_waited[crate::queues::GRAPHICS].published.load(Ordering::Acquire);
        assert_eq!(waited == pending, ordered, "new mapping copy policy");
        unsafe { graphics.Signal(&progress, 1) }.unwrap()
    });
    // A repeat may reuse the enqueued wait, but must not pass the gated copy.
    let before = COPY_WAITS[0].load(Ordering::Relaxed);
    host.tiles_send(false, |_| {});
    assert_eq!(COPY_WAITS[0].load(Ordering::Relaxed), before);
    if !ordered {
        wait_for_marker(&progress, 1);
    }
    assert!(gate.is_closed(), "the copy gate timed out before the unmap");

    host.tiles_send(true, |graphics| {
        assert_eq!(
            host.copy_waited[crate::queues::GRAPHICS].published.load(Ordering::Acquire),
            pending,
            "the unmap reached the graphics queue before the copy wait"
        );
        unsafe { graphics.Signal(&progress, 2) }.unwrap();
    });
    assert!(unsafe { host.copy_fence.GetCompletedValue() } < pending);
    assert_eq!(unsafe { progress.GetCompletedValue() }, if ordered { 0 } else { 1 });

    drop(gate);
    wait_for_marker(&progress, 2);
    assert!(unsafe { host.copy_fence.GetCompletedValue() } >= pending);
}

fn wait_for_marker(fence: &ID3D12Fence, value: u64) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let completed = unsafe { fence.GetCompletedValue() };
        assert_ne!(
            completed,
            u64::MAX,
            "device removed waiting for marker {value}"
        );
        if completed >= value {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for marker {value}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[ignore = "requires a native Radeon D3D12 device with ordered tile mappings"]
fn radeon_alias_pool_maps_reserved_targets_and_signals() {
    use crate::poolheap;
    let host = host().expect("D3D12 host");
    println!("D3D12 adapter: {}", adapter_name(host));
    assert!(host.is_amd() && !on_wine() && host.tiles_after_copies());
    let _submission = host.submitted.lock().unwrap();
    let desc = poolheap::reserved_desc(&D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512, Height: 512, DepthOrArraySize: 1, MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    });
    // SAFETY: local resources and heap stay alive through the graphics fence.
    unsafe {
        let make = || {
            let mut resource: Option<ID3D12Resource> = None;
            host.device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut resource).unwrap();
            resource.unwrap()
        };
        let targets = [make(), make()];
        let mut count = 0;
        host.device.GetResourceTiling(&targets[0], Some(&mut count), None, None, None, 0, std::ptr::null_mut());
        assert!(count > 0);
        let mut heap: Option<ID3D12Heap> = None;
        let bytes = u64::from(count) * 65536;
        host.device.CreateHeap(&D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            ..Default::default()
        }, &mut heap).unwrap();
        let heap = heap.unwrap();
        let tiles: Vec<_> = (0..count).collect();
        for target in &targets {
            assert!(poolheap::map(target, &heap, &tiles));
        }
        let before = host.tiles_sent.load(Ordering::Acquire);
        poolheap::send(host);
        assert!(host.tiles_sent.load(Ordering::Acquire) > before);
        wait_for_marker(&host.tiles_fence, before + 1);
        println!("two reserved targets mapped to {count} shared tiles ({bytes} bytes)");
    }
}


#[test]
#[ignore = "requires a physical Radeon with separate D3D12 compute and graphics queues"]
fn radeon_waits_for_the_later_compute_dependency() {
    use crate::queues::{COMPUTE, GRAPHICS, WHY_SHARED, WHY_UNTOLD};
    let host = host().unwrap();
    assert!(host.is_amd());
    assert_eq!(crate::queues::for_kind(D3D12_COMMAND_LIST_TYPE_COMPUTE.0 as u32), COMPUTE);
    let mut submitted = host.submitted.lock().unwrap();
    let done: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    for step in 1..=4 {
        let start = QueueGate::new(host, COMPUTE, Duration::from_secs(5));
        let first = host.signal(&mut submitted, COMPUTE).unwrap();
        let hold = QueueGate::new(host, COMPUTE, Duration::from_secs(5));
        let last = host.signal(&mut submitted, COMPUTE).unwrap();
        let (shared, other, reason) = match step {
            1 => (first, Some((last, [1, 0])), WHY_UNTOLD),
            2 => (last, Some((first, [0, 1])), WHY_SHARED),
            3 => (last, Some((last, [1, 1])), WHY_SHARED),
            _ => (last, None, WHY_SHARED),
        };
        let (target, why) = Host::list_wait(shared, other);
        assert_eq!((target, why), (last, reason));
        assert!(host.order(GRAPHICS, target, why));
        assert!(!host.order(GRAPHICS, first, WHY_SHARED));
        // SAFETY: this marker is queued behind the production graphics wait.
        unsafe { host.queues[GRAPHICS].Signal(&done, step) }.unwrap();
        drop(start);
        wait_for_marker(&host.fences[COMPUTE], first);
        assert_eq!(queue_state(host, COMPUTE).completed, first);
        assert_eq!(unsafe { done.GetCompletedValue() }, step - 1);
        assert!(hold.is_closed());
        drop(hold);
        wait_for_marker(&done, step);
        assert_eq!(queue_state(host, COMPUTE).completed, last);
        println!("compute {first}/{last}, graphics marker {step} released after {target}");
    }
}
