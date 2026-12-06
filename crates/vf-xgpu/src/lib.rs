//! `vf-xgpu`: the cross-GPU copy mechanism, as a library.
//!
//! One GPU's video memory is exported as a dma-buf through Vulkan, imported into the other GPU's
//! CUDA context as a plain device pointer, and a copy between the cards runs as two device copies
//! through a window of that memory — no CUDA peer access involved (`cuDeviceCanAccessPeer` stays
//! 0 between these cards; this is a dma-buf alias). Every sequence here is a port of a proven one:
//! `tests/gpu/peer-dma-probe.c` is the mechanism witness, docs/pascal-peer-dma-probe.md its
//! record, and the numbers its runs measured on this machine (2026-12-05) appear in comments as
//! documentation, not as claims of this crate.
//!
//! The modules:
//! - [`nvdecls`]: the DRM ioctl declarations, own text, values asserted against the probe header's;
//! - [`cuda`]: NVIDIA's driver library, dlopen'd, the `_v2` lesson applied;
//! - [`vulkan`]: the loader, dlopen'd, the NVIDIA ICD provisioned, the export, the staging copies;
//! - [`windows`]: the window pool and the prerequisite refusal type [`MissingPrereq`];
//! - [`copy`]: the chunked writethru and readthru pipelines;
//! - [`mailbox`]: the host-to-GPU doorbell in two arming modes (the X15/X16 experiments of
//!   `/tmp/pdp-e1/`, as a library).
//!
//! The crate builds and is unit-tested on a machine with no GPU, no driver and no Vulkan: every
//! GPU path is behind `#[ignore]` tests (see `gpu_tests`, run with `VF_XGPU_GPU_TESTS=1` on the
//! machine, as the layer's own precedent of driver-less tests goes), and the refusal type is a
//! value like any other.

pub mod copy;
pub mod cuda;
pub mod gpu_tests;
pub mod mailbox;
pub mod nvdecls;
pub mod vulkan;
pub mod windows;

pub use copy::{CaptureCopy, Stats, compose_capture, copy_peer, copy_readthru};
pub use cuda::Cuda;
pub use mailbox::{Mailbox, MailboxError, MailboxMode, checked_payload_bytes, layout as mailbox_layout};
pub use windows::{
    DeviceSetup, ExporterAttributes, MissingPrereq, WindowPool, capture_pair_allowed, capture_slots, choose_exporter,
    rank_by_attributes,
};

/// The window size a pool is opened with, unless told otherwise: 64 MiB, the window the probe
/// verified byte-exact in both directions on this machine (docs/pascal-peer-dma-probe.md; the
/// 256 MiB BAR1s leave headroom, and larger windows than about 200 MiB are outside the shared
/// range of these cards).
pub const DEFAULT_WINDOW_BYTES: usize = 64 << 20;

/// Whether the whole prerequisite chain holds on this machine: the Vulkan loader loads, the ICD
/// is provisioned, CUDA opens with at least two devices, both devices' render nodes are openable,
/// and the patched module's parameter file is there (existence only: the file is root-only and is
/// not read, docs/pascal-peer-dma-probe.md step 3.8). This is the check the layer integration
/// (P1b) gates on and `vf doctor` will print. It makes no GPU allocations and keeps no context.
pub fn supported() -> Result<(), MissingPrereq> {
    // 1. the Vulkan loader (dlopen only; the instance is the mechanism's business, not this
    //    check's).
    let name = std::ffi::CString::new("libvulkan.so.1").expect("no interior nul");
    let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(MissingPrereq::NoVulkanLoader(format!(
            "the Vulkan loader does not load (dlopen libvulkan.so.1: {})",
            cuda::dl_error()
        )));
    }
    // 2. the NVIDIA ICD, when the environment names no other (writes the manifest when needed).
    vulkan::ensure_icd()?;
    // 3. CUDA opens, and at least two devices are visible.
    let cuda = Cuda::open().map_err(MissingPrereq::from)?;
    cuda.init().map_err(MissingPrereq::from)?;
    let count = cuda.device_count().map_err(MissingPrereq::from)?;
    if count < 2 {
        return Err(MissingPrereq::Io(format!(
            "two CUDA devices are visible is what the mechanism needs (found {count})"
        )));
    }
    // 4. the render nodes of the first two devices are openable (opened and closed again).
    for i in 0..2 {
        let dev = cuda.device(i).map_err(MissingPrereq::from)?;
        let bus = cuda.device_pci_bus_id(dev).map_err(MissingPrereq::from)?;
        let (fd, _path) = windows::open_render_node(&bus)?;
        unsafe { libc::close(fd) };
    }
    // 5. the patched module's parameter file (existence only).
    windows::module_gate()?;
    Ok(())
}
