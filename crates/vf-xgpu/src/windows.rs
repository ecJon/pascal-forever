//! The window pool: windows of one GPU's video memory, exported as dma-bufs and aliased into both
//! GPUs' CUDA contexts, so that a copy between the two cards runs as two device copies through a
//! window (the pipeline of docs/pascal-peer-dma-probe.md section 9.5: the destination card holds
//! the window, the source card writes across through its peer alias, the destination card copies
//! back from its own alias; measured on this machine 2026-12-05 at 6.76 GB/s for the cross leg —
//! the probe's and E7's numbers, quoted here as documentation, not as claims).
//!
//! Every window is assembled from the sequences proven by `tests/gpu/peer-dma-probe.c`:
//! - the export, through [`crate::vulkan`] (the probe's `pdp_export_window`);
//! - the peer import, the probe's `pdp_import_as_cuda` verbatim, on the peer's render node: the
//!   standard `DRM_IOCTL_PRIME_FD_TO_HANDLE` makes the GEM handle, an `/dev/nvidiactl` fd goes
//!   into the one-int NVKMS params blob, the export ioctl
//!   `DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY` (0x0d) puts the RM object behind that fd, the
//!   fd is imported as `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`, the buffer mapped at offset 0;
//! - the exporter's self-alias, the same sequence with the export ioctl wrapped as
//!   `DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY` (0x09) in the exporter's own context: the
//!   patched module refuses the 0x0d wrap of a same-device PRIME import (the GEM object keeps its
//!   NVKMS type, which only 0x09 accepts and which calls the same `nvKms->exportMemory`; the
//!   evidence is docs section 9, E1), and the self-alias is native VRAM, not a BAR1 loopback.
//!
//! Teardown follows the probe's release order (`pdp_release_alias`, `pdp_release_window`): the
//! mapped CUDA buffers are freed, then the external memory objects, then the GEM handles, then
//! the dma-buf fd is closed, then the Vulkan buffer and memory are freed and the Vulkan device is
//! destroyed.

use std::ffi::{CString, c_void};
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};

use crate::DEFAULT_WINDOW_BYTES;
use crate::cuda::{self, CUdevice, CUdeviceptr, CUevent, CUstream, Ctx, Cuda, CudaError, Uuid};
use crate::nvdecls::{self, DrmGemClose, DrmNvidiaGemExportMemoryParams, DrmPrimeHandle, NvkmsPrivExportMemoryParams};
use crate::vulkan::{ExporterDevice, VkError, Vulkan, WindowExport};

/// What is missing for the mechanism to run, one variant per prerequisite, each carrying the words
/// `vf doctor` will print. This is the refusal type of the whole crate: the mechanism refuses
/// rather than runs half-made, as the layer does.
#[derive(Debug, Clone)]
pub enum MissingPrereq {
    /// `libvulkan.so.1` does not load.
    NoVulkanLoader(String),
    /// The NVIDIA ICD is not provisionable and none is named (or no physical device matches).
    NoIcd(String),
    /// The DRM render node of the GPU with this PCI bus id was not found (the bus id, and what
    /// was looked at).
    NoRenderNode { bus: String, reason: String },
    /// The module has no `peer_vidmem_dmabuf` parameter, or the driver offers no dma-buf export:
    /// this looks like the stock module.
    NoPatchedModule(String),
    /// The render node exists but this user cannot open it (the path and the reason; the remedy
    /// is the `render` group, docs/pascal-peer-dma-probe.md section 4).
    RenderGroupDenied(String),
    /// A CUDA call or load failed.
    Cuda(CudaError),
    /// A Vulkan call failed.
    Vulkan(VkError),
    /// A file or ioctl of the mechanism failed.
    Io(String),
}

impl std::fmt::Display for MissingPrereq {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MissingPrereq::NoVulkanLoader(what) => write!(f, "{what}"),
            MissingPrereq::NoIcd(what) => write!(f, "{what}"),
            MissingPrereq::NoRenderNode { bus, reason } => {
                write!(f, "the DRM render node of {bus} was not found: {reason}")
            }
            MissingPrereq::NoPatchedModule(what) => write!(f, "{what}"),
            MissingPrereq::RenderGroupDenied(what) => write!(f, "{what}"),
            MissingPrereq::Cuda(e) => write!(f, "{e}"),
            MissingPrereq::Vulkan(e) => write!(f, "{e}"),
            MissingPrereq::Io(what) => write!(f, "{what}"),
        }
    }
}

impl std::error::Error for MissingPrereq {}

impl From<CudaError> for MissingPrereq {
    fn from(e: CudaError) -> Self {
        MissingPrereq::Cuda(e)
    }
}

impl From<VkError> for MissingPrereq {
    fn from(e: VkError) -> Self {
        MissingPrereq::Vulkan(e)
    }
}

impl From<std::io::Error> for MissingPrereq {
    fn from(e: std::io::Error) -> Self {
        MissingPrereq::Io(e.to_string())
    }
}

/// One CUDA device made ready for the mechanism: its retained primary context, a non-blocking
/// stream in that context, and its DRM render node, found by its PCI bus id and open O_RDWR. It
/// gives its resources back when dropped (stream, context reference, render node fd, in the
/// probe's order); release is counted, so a pool that releases first does not double-give.
pub struct DeviceSetup {
    cuda: &'static Cuda,
    /// The CUDA device ordinal.
    pub index: usize,
    /// The PCI bus id, as `"0000:05:00.0"` — the string the render-node lookup matched.
    pub bus: String,
    /// The device UUID, the bytes the Vulkan physical device is matched by.
    pub uuid: Uuid,
    /// The retained primary context; the pool holds one reference for its life.
    pub context: Ctx,
    /// One non-blocking stream of that context (the probe makes one per GPU).
    pub stream: CUstream,
    /// Two default events of this device's context, made at open and destroyed at release. For a
    /// cross-GPU copy the source device's pair records its window crossings and the destination
    /// device's pair records its window landings, and the other card's stream waits on them
    /// ([`Cuda::stream_wait_event`] orders a stream of one device on an event of another
    /// context) — the edges that let the two legs of consecutive chunks overlap. Two per device:
    /// the two windows of the pool double-buffer, and an event must live in the context of the
    /// stream that records it.
    pub events: [CUevent; 2],
    /// The render node fd, open O_RDWR, for the PRIME and NVIDIA ioctls.
    pub render_fd: RawFd,
    /// The render node path, as `/dev/dri/renderD129`.
    pub render_path: String,
    /// Whether [`DeviceSetup::release`] already ran.
    released: bool,
}

impl DeviceSetup {
    /// Makes one device ready: the ordinal, its bus id and UUID, its primary context, its stream,
    /// its two events, its render node.
    pub fn open(cuda: &'static Cuda, index: usize) -> Result<DeviceSetup, MissingPrereq> {
        let dev = cuda.device(index)?;
        let bus = cuda.device_pci_bus_id(dev)?;
        let uuid = cuda.device_uuid(dev)?;
        let context = cuda.primary_ctx_retain(dev)?;
        let stream = match cuda.with_context(context, || cuda.stream_create()) {
            Ok(stream) => stream,
            Err(e) => {
                let _ = cuda.primary_ctx_release(dev);
                return Err(MissingPrereq::Cuda(e));
            }
        };
        let mut events = [std::ptr::null_mut(); 2];
        for event in &mut events {
            match cuda.with_context(context, || cuda.event_create()) {
                Ok(created) => *event = created,
                Err(e) => {
                    // SAFETY: the stream is the one this function made in the lines above; the
                    // events made so far are the ones this loop destroys first.
                    let _ = unsafe { cuda.stream_destroy(stream) };
                    for made in events.iter_mut() {
                        if !made.is_null() {
                            // SAFETY: the event is one this function made in the context above.
                            let _ = unsafe { cuda.event_destroy(*made) };
                            *made = std::ptr::null_mut();
                        }
                    }
                    let _ = cuda.primary_ctx_release(dev);
                    return Err(MissingPrereq::Cuda(e));
                }
            }
        }
        let (render_fd, render_path) = match open_render_node(&bus) {
            Ok(opened) => opened,
            Err(e) => {
                // SAFETY: the stream is the one this function made in the line above.
                let _ = unsafe { cuda.stream_destroy(stream) };
                for made in events.iter_mut() {
                    if !made.is_null() {
                        // SAFETY: the event is one this function made in the context above.
                        let _ = unsafe { cuda.event_destroy(*made) };
                        *made = std::ptr::null_mut();
                    }
                }
                let _ = cuda.primary_ctx_release(dev);
                return Err(e);
            }
        };
        Ok(DeviceSetup {
            cuda,
            index,
            bus,
            uuid,
            context,
            stream,
            events,
            render_fd,
            render_path,
            released: false,
        })
    }

    /// The CUDA driver binding of this device.
    pub fn cuda(&self) -> &'static Cuda {
        self.cuda
    }

    /// Gives the device's resources back: the events, then the probe's order (the stream, the
    /// render node fd, the primary context reference). Counted: a second call does nothing.
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        for event in &mut self.events {
            if !event.is_null() {
                // SAFETY: the event is this device's own, made at open.
                let _ = unsafe { self.cuda.event_destroy(*event) };
                *event = std::ptr::null_mut();
            }
        }
        if !self.stream.is_null() {
            // SAFETY: the stream is this device's own, made at open.
            let _ = unsafe { self.cuda.stream_destroy(self.stream) };
            self.stream = std::ptr::null_mut();
        }
        if self.render_fd >= 0 {
            unsafe { libc::close(self.render_fd) };
            self.render_fd = -1;
        }
        let _ = self.cuda.primary_ctx_release(self.index as CUdevice);
    }
}

impl Drop for DeviceSetup {
    fn drop(&mut self) {
        self.release();
    }
}

/// The render node of a CUDA device, by its PCI bus id: every `renderD*` of `/sys/class/drm`
/// whose `/sys/class/drm/<name>/device` link resolves to the bus id, opened O_RDWR (the probe's
/// `pdp_render_node_open`, itself VRAMShare's vramshare.cc `vramshareRenderFd` 515-541).
pub fn open_render_node(bus: &str) -> Result<(RawFd, String), MissingPrereq> {
    let entries = std::fs::read_dir("/sys/class/drm").map_err(|e| MissingPrereq::NoRenderNode {
        bus: bus.to_string(),
        reason: format!("/sys/class/drm is not readable ({e}); with no /dev/dri at all, nvidia_drm is not loaded"),
    })?;
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.starts_with("renderD") {
            continue;
        }
        let link = format!("/sys/class/drm/{name}/device");
        let Ok(real) = std::fs::canonicalize(&link) else {
            continue;
        };
        // The probe compares the bus id case-insensitively (`strcasecmp`); so does this port.
        if !real
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(bus))
        {
            continue;
        }
        let found = format!("/dev/dri/{name}");
        let cpath = CString::new(found.clone()).expect("no interior nul");
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd >= 0 {
            return Ok((fd, found));
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::PermissionDenied {
            return Err(MissingPrereq::RenderGroupDenied(format!(
                "the render node of {bus} is {found} and this user cannot open it ({err}); add the \
                 user to the render group and log in again"
            )));
        }
        return Err(MissingPrereq::NoRenderNode {
            bus: bus.to_string(),
            reason: format!("{found} matched but does not open ({err})"),
        });
    }
    Err(MissingPrereq::NoRenderNode {
        bus: bus.to_string(),
        reason: "no /sys/class/drm/renderD* device link resolves to this bus id".to_string(),
    })
}

/// The gate the probe reads: the parameter file's existence only. The stock module has no
/// `peer_vidmem_dmabuf` parameter, so the file being there names the patched module; the file is
/// mode 0400 (root-only) and is not read — enablement was verified with root when the module was
/// loaded (docs/pascal-peer-dma-probe.md, step 3.8).
pub fn module_gate() -> Result<(), MissingPrereq> {
    let path = Path::new("/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf");
    if path.exists() {
        return Ok(());
    }
    let state = match std::fs::metadata("/sys/module/nvidia_drm") {
        Ok(_) => "the module is loaded".to_string(),
        Err(e) => format!("the module is not loaded ({e})"),
    };
    Err(MissingPrereq::NoPatchedModule(format!(
        "peer_vidmem_dmabuf is a parameter of nvidia_drm ({}, {state}): this looks like the stock \
         module; load the patched module with peer_vidmem_dmabuf=1",
        path.display()
    )))
}

/// Which NVIDIA export ioctl follows the PRIME step of an import: the exporter's self-alias wraps
/// with 0x09 (docs section 9, E1 — the same-device PRIME import keeps the NVKMS GEM type, which
/// only 0x09 accepts), the peer import with 0x0d (the probe's `pdp_import_as_cuda`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wrap {
    /// The exporter's own context (`DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY`, 0x09).
    SelfAlias,
    /// The peer's context (`DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY`, 0x0d).
    Peer,
}

impl Wrap {
    /// The two ioctl numbers of the import, in order. The first is always Linux's
    /// `DRM_IOCTL_PRIME_FD_TO_HANDLE`: the dma-buf becomes a GEM handle through the standard DRM
    /// ioctl, as the probe's `pdp_import_as_cuda` does — never through the NVIDIA wrap number of
    /// the step that follows (that pairing sent a 12-byte `drm_prime_handle` to NVIDIA command
    /// 0x49/0x4d and EINVAL'd every import on the machine, 2026-12-05). The second is this wrap's
    /// export step. Kept a function of pure data so the pairing has one home and a test.
    fn ioctls(self) -> (libc::c_ulong, libc::c_ulong) {
        (
            nvdecls::DRM_IOCTL_PRIME_FD_TO_HANDLE,
            match self {
                Wrap::SelfAlias => nvdecls::DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY,
                Wrap::Peer => nvdecls::DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY,
            },
        )
    }
}

/// One alias of a window in one GPU's CUDA context: the mapped device pointer, the external
/// memory object behind it, and the GEM handle the import made on that GPU's render node (closed
/// at release, as the probe's `struct pdp_cuda_alias` is).
pub struct Alias {
    pub ptr: CUdeviceptr,
    ext: cuda::CUexternalMemory,
    gem: u32,
}

impl Alias {
    /// The import of one window into `setup`'s context, wrapped by `wrap` (0x09 in the exporter's
    /// own context, 0x0d on the peer): the probe's `pdp_import_as_cuda`, whose only difference
    /// between the two paths is the export ioctl (see [`Wrap`]). On failure nothing is left
    /// behind except the caller's dma-buf fd. Crate-visible for the GPU tests, which drive the
    /// two import paths directly.
    pub(crate) fn import(
        cuda: &Cuda,
        setup: &DeviceSetup,
        dmabuf_fd: RawFd,
        bytes: u64,
        wrap: Wrap,
        what: &str,
    ) -> Result<Alias, MissingPrereq> {
        let (prime_ioctl, export_ioctl) = wrap.ioctls();
        // 1. + 2. the dma-buf becomes a GEM handle of this drm file (vramshare.cc 560-565).
        let mut ph = DrmPrimeHandle {
            handle: 0,
            flags: 0,
            fd: dmabuf_fd,
        };
        if let Err(err) = ioctl(setup.render_fd, prime_ioctl, &mut ph) {
            return Err(MissingPrereq::Io(format!(
                "{what} on {}: PRIME_FD_TO_HANDLE: {err} (is nvidia_drm loaded with \
                 peer_vidmem_dmabuf=1?)",
                setup.bus
            )));
        }
        // 3. + 4. the RM object goes behind an /dev/nvidiactl fd (vramshare.cc 566-576): the
        // one-int NVKMS params blob carries the fd, the ioctl hands it to nvKms->exportMemory.
        let xfd = unsafe { libc::open(c"/dev/nvidiactl".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if xfd < 0 {
            let err = std::io::Error::last_os_error();
            gem_close(setup.render_fd, ph.handle);
            return Err(MissingPrereq::Io(format!(
                "{what} on {}: open /dev/nvidiactl: {err}",
                setup.bus
            )));
        }
        let kp = NvkmsPrivExportMemoryParams { mem_fd: xfd };
        let mut ep = DrmNvidiaGemExportMemoryParams {
            handle: ph.handle,
            pad: 0,
            nvkms_params_ptr: &kp as *const _ as u64,
            nvkms_params_size: size_of::<NvkmsPrivExportMemoryParams>() as u64,
        };
        if let Err(err) = ioctl(setup.render_fd, export_ioctl, &mut ep) {
            unsafe { libc::close(xfd) };
            gem_close(setup.render_fd, ph.handle);
            return Err(MissingPrereq::Io(format!(
                "{what} on {}: the export ioctl 0x{:02x}: {err}",
                setup.bus,
                export_ioctl & 0xff
            )));
        }
        // 5. the import takes the object's exact size (vramshare.cc 577-583).
        let whole = unsafe { libc::lseek(dmabuf_fd, 0, libc::SEEK_END) };
        let _ = unsafe { libc::lseek(dmabuf_fd, 0, libc::SEEK_SET) };
        if whole < 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::close(xfd) };
            gem_close(setup.render_fd, ph.handle);
            return Err(MissingPrereq::Io(format!(
                "{what} on {}: lseek the dma-buf to its end: {err}",
                setup.bus
            )));
        }
        let import_size = (whole as u64).max(bytes);
        // 6. + 7. CUDA imports the same /dev/nvidiactl fd as an opaque fd and maps `bytes` at
        // offset 0 (vramshare.cc 579-589). CUDA owns the fd from a successful import.
        let ext = cuda
            .with_context(setup.context, || cuda.import_external_memory(xfd, import_size))
            .map_err(|e| {
                unsafe { libc::close(xfd) };
                gem_close(setup.render_fd, ph.handle);
                MissingPrereq::Io(format!("{what}: {e}"))
            })?;
        let ptr = cuda
            .with_context(setup.context, || {
                // SAFETY: `ext` was imported into this context in the line above, at full size,
                // so offset 0 and `bytes` are within its extent.
                unsafe { cuda.map_external_memory(ext, 0, bytes) }
            })
            .map_err(|e| {
                let _ = cuda.with_context(setup.context, || {
                    // SAFETY: the mapping failed, so nothing is mapped from `ext` any more.
                    unsafe { cuda.destroy_external_memory(ext) }
                });
                unsafe { libc::close(xfd) };
                gem_close(setup.render_fd, ph.handle);
                MissingPrereq::Cuda(e)
            })?;
        Ok(Alias {
            ptr,
            ext,
            gem: ph.handle,
        })
    }

    /// Gives the alias back, in the probe's order (`pdp_release_alias`): the mapped buffer, the
    /// external memory object, the GEM handle. Crate-visible for the GPU tests, which release
    /// their own aliases.
    pub(crate) fn release(&mut self, cuda: &Cuda, context: Ctx, render_fd: RawFd) {
        if self.ptr != 0 {
            let _ = cuda.with_context(context, || cuda.mem_free(self.ptr));
            self.ptr = 0;
        }
        if !self.ext.is_null() {
            let _ = cuda.with_context(context, || {
                // SAFETY: the external memory object is this context's own, and its mapped buffer
                // was given back in the line above.
                unsafe { cuda.destroy_external_memory(self.ext) }
            });
            self.ext = std::ptr::null_mut();
        }
        if self.gem != 0 {
            gem_close(render_fd, self.gem);
            self.gem = 0;
        }
    }
}

/// One ioctl call with one of the constants of [`crate::nvdecls`].
fn ioctl<T>(fd: RawFd, nr: libc::c_ulong, arg: *mut T) -> Result<(), std::io::Error> {
    let rc = unsafe { libc::ioctl(fd, nr, arg.cast::<c_void>()) };
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn gem_close(render_fd: RawFd, handle: u32) {
    let mut gc = DrmGemClose { handle, pad: 0 };
    let _ = ioctl(render_fd, nvdecls::DRM_IOCTL_GEM_CLOSE, &mut gc);
}

/// One window: the dma-buf of one GPU's video memory, aliased into both cards' contexts. The
/// exporter sees its own window through [`Window::self_alias`] (the 0x09 wrap, native VRAM), the
/// peer sees it through [`Window::peer_alias`] (the 0x0d path, over BAR1).
pub struct Window {
    /// The exporter (the window's owner).
    pub exporter: usize,
    /// The peer (the other card).
    pub peer: usize,
    /// The usable bytes (the Vulkan allocation of the window).
    pub bytes: usize,
    /// The exporter's Vulkan device, queue and command pool, kept for the window's life.
    device: Option<ExporterDevice>,
    /// The window export: the dma-buf fd and the buffer and memory behind it.
    export: Option<WindowExport>,
    /// The window in the exporter's own context (0x09 wrap).
    pub self_alias: Option<Alias>,
    /// The window in the peer's context (0x0d path).
    pub peer_alias: Option<Alias>,
}

impl Window {
    /// The dma-buf fd the window was exported through, while the export lives: the fd the
    /// mailbox's writer mmaps to reach the window's memory with host stores (E6's recipe), and
    /// the fd every import took over its /dev/nvidiactl child of. The window owns it; the
    /// mapper must unmap before [`WindowPool::release_all`] closes it.
    pub fn dmabuf_fd(&self) -> Option<RawFd> {
        self.export.as_ref().map(|export| export.fd)
    }

    /// The usable bytes of the export (the allocation the dma-buf carries; the pool's size
    /// rounded up to the allocator's granularity by the driver).
    pub fn export_bytes(&self) -> Option<usize> {
        self.export.as_ref().map(|export| export.bytes)
    }
}

/// The pool: up to two windows of [`crate::DEFAULT_WINDOW_BYTES`] (or the size given), created
/// lazily per (exporter, peer) pair and reused round-robin (chunk `k` of a copy uses window
/// `k % 2`, which readies the double-buffer overlap of P1b; the copies of P1a synchronise
/// sequentially and so use the two windows in turn), plus the capture windows of P1c
/// ([`WindowPool::capture_window_for`]).
pub struct WindowPool {
    devices: [DeviceSetup; 2],
    window_bytes: usize,
    windows: [Option<Window>; 2],
    /// The capture windows (P1c): the ones the captured and rewritten graphs name. They are not
    /// in the eager round-robin (an eager copy and a graph replay can then never meet in one
    /// window), and once built they are pinned: to the pair that first asked, for the life of the
    /// pool — a graph names its window's memory for as long as the program keeps the graph exec,
    /// and the pool has no word of when that is, so the memory cannot be handed to anyone else.
    capture: [Option<Window>; 2],
    /// The (exporter, peer) pair the capture windows were built for, once the first was.
    capture_pair: Option<(usize, usize)>,
    /// The mailbox's dedicated window (one per pool): exported by the receiver card, aliased in
    /// both contexts like every pool window, but never handed to a copy — the doorbell, payload
    /// and ack words live in it for the lifetime of the pool, and a copy overwriting them would
    /// be a corruption. Built lazily by [`WindowPool::mailbox_window`], pinned to its receiver,
    /// released by [`WindowPool::release_all`].
    mailbox: Option<Window>,
}

impl WindowPool {
    /// Opens both devices and makes the pool with the default window size.
    pub fn open(cuda: &'static Cuda, devices: [usize; 2]) -> Result<WindowPool, MissingPrereq> {
        Self::with_window_bytes(cuda, devices, DEFAULT_WINDOW_BYTES)
    }

    /// Opens both devices and makes the pool with `window_bytes` per window.
    pub fn with_window_bytes(
        cuda: &'static Cuda,
        devices: [usize; 2],
        window_bytes: usize,
    ) -> Result<WindowPool, MissingPrereq> {
        if devices[0] == devices[1] {
            return Err(MissingPrereq::Io(format!(
                "two different CUDA devices are needed (both ordinals are {})",
                devices[0]
            )));
        }
        let a = DeviceSetup::open(cuda, devices[0])?;
        let b = DeviceSetup::open(cuda, devices[1])?;
        Ok(WindowPool {
            devices: [a, b],
            window_bytes,
            windows: [None, None],
            capture: [None, None],
            capture_pair: None,
            mailbox: None,
        })
    }

    /// The window size.
    pub fn window_bytes(&self) -> usize {
        self.window_bytes
    }

    /// The prepared device of ordinal `index`, one of the two the pool was opened with.
    pub fn device(&self, index: usize) -> Result<&DeviceSetup, MissingPrereq> {
        self.devices
            .iter()
            .find(|d| d.index == index)
            .ok_or_else(|| MissingPrereq::Io(format!("device {index} is not one of this pool's two devices")))
    }

    /// The window of slot `slot` for the pair (exporter, peer): created if absent, rebuilt if it
    /// belongs to the other pair. This is the assembly point: export through Vulkan, then the two
    /// imports; on failure everything already made is released (the probe's
    /// `pdp_release_window` on its failure path).
    fn slot_window(&mut self, slot: usize, exporter: usize, peer: usize) -> Result<&mut Window, MissingPrereq> {
        if let Some(window) = &self.windows[slot] {
            if window.exporter == exporter && window.peer == peer {
                return Ok(self.windows[slot].as_mut().expect("just checked"));
            }
            self.release_slot(slot);
        }
        self.windows[slot] = Some(self.build_window(exporter, peer)?);
        Ok(self.windows[slot].as_mut().expect("just set"))
    }

    /// Assembles one window of the pool's size for the pair (exporter, peer): the Vulkan export,
    /// then the two imports. On failure everything already made is released (the probe's
    /// `pdp_release_window` on its failure path).
    fn build_window(&self, exporter: usize, peer: usize) -> Result<Window, MissingPrereq> {
        let cuda = self.device(exporter)?.cuda();
        let bytes = self.window_bytes as u64;
        // A fresh Vulkan device per window, as the probe has one per window.
        let vulkan = Vulkan::open()?;
        let exporter_device = Vulkan::exporter_for_uuid(vulkan, &self.device(exporter)?.uuid)?;
        let mut export = match exporter_device.export_window(bytes) {
            Ok(export) => export,
            Err(e) => {
                drop(exporter_device);
                return Err(e);
            }
        };
        let bytes = export.bytes;
        let mut self_alias = match Alias::import(
            cuda,
            self.device(exporter)?,
            export.fd,
            bytes as u64,
            Wrap::SelfAlias,
            "self-alias",
        ) {
            Ok(alias) => alias,
            Err(e) => {
                exporter_device.destroy_window(&mut export);
                drop(exporter_device);
                return Err(e);
            }
        };
        let peer_alias = match Alias::import(
            cuda,
            self.device(peer)?,
            export.fd,
            bytes as u64,
            Wrap::Peer,
            "peer import",
        ) {
            Ok(alias) => alias,
            Err(e) => {
                self_alias.release(cuda, self.device(exporter)?.context, self.device(exporter)?.render_fd);
                exporter_device.destroy_window(&mut export);
                drop(exporter_device);
                return Err(e);
            }
        };
        Ok(Window {
            exporter,
            peer,
            bytes,
            device: Some(exporter_device),
            export: Some(export),
            self_alias: Some(self_alias),
            peer_alias: Some(peer_alias),
        })
    }

    /// The capture window of `slot` for the pair (exporter, peer) (P1c): created if absent, and
    /// then pinned — it is the window the layer's captured and rewritten graphs name, the pool
    /// never rebuilds it, and no eager copy ever uses it (they rotate the two windows of
    /// [`WindowPool::window_for`], which the graphs do not touch). The first pair that asks fixes
    /// the pair for the life of the pool: a graph names its window's memory for as long as the
    /// program keeps its exec, and the pool has no word of when that ends. A capture or a rewrite
    /// for the other pair is refused ([`capture_pair_allowed`]) and its caller hands the copy to
    /// the driver.
    pub fn capture_window_for(
        &mut self,
        exporter: usize,
        peer: usize,
        slot: usize,
    ) -> Result<&mut Window, MissingPrereq> {
        let want = (exporter, peer);
        if !capture_pair_allowed(self.capture_pair, want) {
            let (pinned_exporter, pinned_peer) = self.capture_pair.expect("allowed says it is set");
            return Err(MissingPrereq::Io(format!(
                "the capture windows are pinned to the pair ({pinned_exporter}, {pinned_peer}), \
                 so no window is offered to the pair ({exporter}, {peer})"
            )));
        }
        if self.capture_pair.is_none() {
            self.capture_pair = Some(want);
        }
        if self.capture[slot].is_none() {
            self.capture[slot] = Some(self.build_window(exporter, peer)?);
        }
        Ok(self.capture[slot].as_mut().expect("just built or checked"))
    }

    /// The mailbox's dedicated window, exported by `receiver` (the card whose kernel or stream
    /// memops consume the doorbell — the exporter sees its own VRAM through the 0x09 wrap, which
    /// is what both mailbox modes read): created if absent, then pinned to that receiver for the
    /// life of the pool, never offered to a copy, never rebuilt. A second receiver is refused
    /// (one pool carries one mailbox window; drop the pool to start another). The caller extracts
    /// what the mailbox needs (the self-alias pointer and the dma-buf fd through
    /// [`Window::dmabuf_fd`]) and lets the borrow go; the window itself stays here.
    pub fn mailbox_window(&mut self, receiver: usize) -> Result<&mut Window, MissingPrereq> {
        if let Some(window) = &self.mailbox {
            if window.exporter == receiver {
                return Ok(self.mailbox.as_mut().expect("just checked"));
            }
            return Err(MissingPrereq::Io(format!(
                "this pool's mailbox window is pinned to the receiver {}, so it is not offered \
                 to the receiver {}",
                window.exporter, receiver
            )));
        }
        let peer = [0usize, 1].into_iter().find(|i| *i != receiver).ok_or_else(|| {
            MissingPrereq::Io(format!(
                "the mailbox receiver must be one of the pool's two devices (got {receiver})"
            ))
        })?;
        if self.device(receiver).is_err() {
            return Err(MissingPrereq::Io(format!(
                "the mailbox receiver {receiver} is not one of this pool's two devices"
            )));
        }
        self.mailbox = Some(self.build_window(receiver, peer)?);
        Ok(self.mailbox.as_mut().expect("just built"))
    }

    /// The window for one chunk of the copy of `chunk_index`, alternating the two slots
    /// (round-robin; the double-buffer pattern of P1b, harmless sequentially in P1a).
    pub fn window_for(
        &mut self,
        exporter: usize,
        peer: usize,
        chunk_index: usize,
    ) -> Result<&mut Window, MissingPrereq> {
        let slot = chunk_index % self.windows.len();
        self.slot_window(slot, exporter, peer)
    }

    /// Releases one slot: the aliases in the probe's order, then the export, then the Vulkan
    /// device.
    fn release_slot(&mut self, slot: usize) {
        if let Some(mut window) = self.windows[slot].take() {
            release_window(&mut window, &self.devices);
        }
    }

    /// Frees every window (the eager round-robin's and the capture windows'), then gives both
    /// devices' resources back. The teardown hook the layer integration (P1b) calls when a context
    /// dies; `Drop` runs the same sequence, and a second call after the first does nothing.
    /// (Releasing a capture window whose graphs are still alive frees the memory they name: the
    /// caller releases the pool only when the process's CUDA use ends.)
    pub fn release_all(&mut self) {
        for slot in 0..self.windows.len() {
            self.release_slot(slot);
        }
        for slot in 0..self.capture.len() {
            if let Some(mut window) = self.capture[slot].take() {
                release_window(&mut window, &self.devices);
            }
        }
        if let Some(mut window) = self.mailbox.take() {
            release_window(&mut window, &self.devices);
        }
        self.capture_pair = None;
        for device in &mut self.devices {
            device.release();
        }
    }
}

impl Drop for WindowPool {
    fn drop(&mut self) {
        self.release_all();
    }
}

/// Gives one window back, in the probe's release order (`pdp_release_window`): the aliases, the
/// export, the Vulkan device. The teardown of both the eager slots and the capture windows.
fn release_window(window: &mut Window, devices: &[DeviceSetup; 2]) {
    if let Some(mut alias) = window.self_alias.take() {
        let setup = devices
            .iter()
            .find(|d| d.index == window.exporter)
            .expect("a window's exporter is one of the pool's devices");
        alias.release(setup.cuda(), setup.context, setup.render_fd);
    }
    if let Some(mut alias) = window.peer_alias.take() {
        let setup = devices
            .iter()
            .find(|d| d.index == window.peer)
            .expect("a window's peer is one of the pool's devices");
        alias.release(setup.cuda(), setup.context, setup.render_fd);
    }
    if let Some(mut export) = window.export.take()
        && let Some(device) = window.device.take()
    {
        device.destroy_window(&mut export);
    }
}

/// How many capture windows a copy or node of `bytes` takes (P1c), or `None` when none can carry
/// it: one window for a copy within a window (the single fork-join of the captured copy, the
/// two-node rewrite of a graph node), none for anything larger. v1 composes one window only: a
/// chain of N windows would need N crossings queued inside the capture or the graph, and the
/// two-window graph chain was measured NOT to compose in the layer's process — the driver
/// refusing the second window's landing node (`CUDA_ERROR_INVALID_VALUE` (1) at
/// `cuGraphAddMemcpyNode`, reproducible on a fresh clone, 2026-12-06, the layer's own runs and
/// `/tmp/pdp-e1/x15/`, whose stand-alone mirror of the whole sequence accepts the very same
/// four adds and verifies them) — so until that refusal is understood, a larger node goes to
/// the driver's host staging, which is correct and measured (the over-one-window cases of
/// tests/gpu/xgpu_memcpy.c land byte-exact through it). Pure data, so the boundary is
/// unit-tested without a GPU.
pub fn capture_slots(bytes: u64, window_bytes: usize) -> Option<usize> {
    if bytes == 0 || bytes > window_bytes as u64 {
        return None;
    }
    Some(1)
}

/// Whether the capture windows may be built for the pair `want`, given `pinned`, the pair they
/// were first built for (`None`: not built yet). The windows are pinned to the first pair that
/// used them, for the life of the pool: a graph names its window's memory for as long as the
/// program keeps its exec, and the pool has no word of when that is. A capture or rewrite for
/// another pair is refused, and its caller hands that copy to the driver. Pure data, unit-tested
/// without a GPU.
pub fn capture_pair_allowed(pinned: Option<(usize, usize)>, want: (usize, usize)) -> bool {
    match pinned {
        None => want.0 != want.1,
        Some(pinned) => pinned == want,
    }
}

/// The attribute inputs of the exporter rule, as pure data, so the rule is unit-tested without a
/// GPU: whatever attributes feed it, the ordering is this module's to prove.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExporterAttributes {
    /// BAR1 size in bytes, when known. No `CUdevice_attribute` reports it (checked against the
    /// CUDA 12.9.2 and 13.5 headers of this repository, 2026-12-05: there is no BAR1-size
    /// attribute; the probe reads it with `sudo lspci`), so this is `None` today and the rule
    /// degrades to free VRAM, then direction; a future attribute feeds it here unchanged.
    pub bar1: [Option<u64>; 2],
    /// Free VRAM in bytes (`cuMemGetInfo_v2` of each device's primary context).
    pub free_vram: [u64; 2],
    /// The measured cross speed in bytes per second of copying with each device as the exporter
    /// (its write-through leg), when it has been measured. An unmeasured side cannot be compared
    /// (no guessing about an unknown card) and the chain falls through to the direction.
    pub exporter_speed: [Option<f64>; 2],
}

/// The exporter of the copy from `src` to `dst`: the destination GPU (the writethru pipeline,
/// docs section 9.5), unless an attribute strictly favours the other card in the documented
/// order — BAR1 (when known), then free VRAM, then measured exporter speed — which is the
/// tie-breaker order of docs section 9.5 (exporter selection follows the attribute rule, no
/// card names are written anywhere). When no attribute distinguishes the cards, the destination
/// exports.
pub fn choose_exporter(src: usize, dst: usize, attrs: &ExporterAttributes) -> usize {
    match attribute_rank(attrs) {
        // No attribute distinguishes the cards: the destination exports (writethru).
        None => dst,
        // An attribute strictly in favour of the source overrides the direction.
        Some(rank) if rank[0] == src => src,
        Some(_) => dst,
    }
}

/// The attribute order of docs section 9.5 as a pure ranking of the two devices, exporter first:
/// BAR1 (strictly larger, when both sides are known), then free VRAM (strictly larger), then
/// measured exporter speed (strictly higher). An attribute known on one side only cannot be
/// compared — no guessing about the unknown card — and the chain falls through to the next
/// attribute. `None` says that no attribute distinguished the cards at all. The inputs are
/// [`ExporterAttributes`], so the RULE is tested regardless of which attributes feed it.
fn attribute_rank(attrs: &ExporterAttributes) -> Option<[usize; 2]> {
    // BAR1, when both sides are known: the larger wins, equal falls through.
    strictly_by(attrs.bar1, |a, b| a > b)
        .or_else(|| strictly_by_known(attrs.free_vram))
        .or_else(|| strictly_by(attrs.exporter_speed, |a, b| a > b))
}

/// [`attribute_rank`], with the last resort when no attribute spoke: the even ordinal first. This
/// is the plain ranking of the two devices by the documented order.
pub fn rank_by_attributes(attrs: &ExporterAttributes) -> [usize; 2] {
    attribute_rank(attrs).unwrap_or([0, 1])
}

/// A ranking by strict comparison of two optional values: `[0, 1]` when the first strictly wins,
/// `[1, 0]` when the second does, `None` when they cannot be told apart (either unknown, or
/// equal).
fn strictly_by<T: Copy>(values: [Option<T>; 2], more: impl Fn(T, T) -> bool) -> Option<[usize; 2]> {
    match (values[0], values[1]) {
        (Some(a), Some(b)) if more(a, b) => Some([0, 1]),
        (Some(a), Some(b)) if more(b, a) => Some([1, 0]),
        _ => None,
    }
}

/// The same ranking over values that are always known (free VRAM).
fn strictly_by_known<T: Copy + PartialOrd>(values: [T; 2]) -> Option<[usize; 2]> {
    if values[0] > values[1] {
        Some([0, 1])
    } else if values[1] > values[0] {
        Some([1, 0])
    } else {
        None
    }
}

/// The path of the CUDA device's render node, without opening it (what `vf doctor` will name).
pub fn render_node_path(bus: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.starts_with("renderD") {
            continue;
        }
        let link = format!("/sys/class/drm/{name}/device");
        let Ok(real) = std::fs::canonicalize(&link) else {
            continue;
        };
        if real
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(bus))
        {
            return Some(PathBuf::from(format!("/dev/dri/{name}")));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The import's ioctl pairing: the PRIME step is always Linux's
    /// `DRM_IOCTL_PRIME_FD_TO_HANDLE` and only the export step carries the wrap number (0x09 for
    /// the self-alias, 0x0d for the peer). The earlier code sent the wrap number to the PRIME
    /// step too — a 12-byte `drm_prime_handle` buffer to NVIDIA command 0x49/0x4d — and every
    /// import EINVAL'd on the machine (the gated GPU tests of 2026-12-05).
    /// [`Wrap::ioctls`] is the pairing's one home.
    #[test]
    fn import_pairs_the_prime_number_with_the_wrap_number() {
        assert_eq!(
            Wrap::SelfAlias.ioctls(),
            (
                nvdecls::DRM_IOCTL_PRIME_FD_TO_HANDLE,
                nvdecls::DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY
            )
        );
        assert_eq!(
            Wrap::Peer.ioctls(),
            (
                nvdecls::DRM_IOCTL_PRIME_FD_TO_HANDLE,
                nvdecls::DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY
            )
        );
        assert_ne!(Wrap::SelfAlias.ioctls(), Wrap::Peer.ioctls());
    }

    /// The exporter rule: the destination exports when the attributes cannot distinguish the
    /// cards (today: no BAR1 attribute exists, equal free VRAM, nothing measured), and an
    /// attribute strictly in favour of the source overrides, in the docs 9.5 order. The
    /// permutations over the inputs, with device names nowhere.
    #[test]
    fn choose_exporter_prefers_the_destination_and_the_documented_order() {
        let none = ExporterAttributes::default();
        // No distinguishing attribute: the destination exports (writethru).
        assert_eq!(choose_exporter(0, 1, &none), 1);
        assert_eq!(choose_exporter(1, 0, &none), 0);
        // BAR1, when a future attribute provides it, outranks everything: the strictly larger
        // BAR1 exports, even against the direction.
        let bar1 = ExporterAttributes {
            bar1: [Some(256 << 20), Some(512 << 20)],
            ..none.clone()
        };
        assert_eq!(choose_exporter(0, 1, &bar1), 1); // device 1's BAR1 is larger, and it is dst
        assert_eq!(choose_exporter(1, 0, &bar1), 1); // the larger BAR1 overrides the direction
        // Free VRAM is the next tie-breaker, BAR1 unknown on both sides (today's case).
        let vram = ExporterAttributes {
            free_vram: [6 << 30, 2 << 30],
            ..none.clone()
        };
        assert_eq!(choose_exporter(0, 1, &vram), 0); // device 0 has more free VRAM
        assert_eq!(choose_exporter(1, 0, &vram), 0); // more free VRAM overrides the direction
        // Equal free VRAM: back to the direction.
        let equal_vram = ExporterAttributes {
            free_vram: [4 << 30, 4 << 30],
            ..none.clone()
        };
        assert_eq!(choose_exporter(0, 1, &equal_vram), 1);
        // Measured speed is the last attribute: unmeasured does not outrank a measurement, and
        // equal measurements do not outrank the direction.
        let speed = ExporterAttributes {
            exporter_speed: [None, Some(5.8e9)],
            ..none.clone()
        };
        assert_eq!(choose_exporter(0, 1, &speed), 1);
        let equal_speed = ExporterAttributes {
            exporter_speed: [Some(6.3e9), Some(6.3e9)],
            ..none.clone()
        };
        assert_eq!(choose_exporter(0, 1, &equal_speed), 1);
        // The order of the attributes themselves: BAR1 known on one side only cannot be compared
        // (no guessing about the unknown card), so free VRAM decides next in the chain.
        let both = ExporterAttributes {
            bar1: [None, Some(256 << 20)],
            free_vram: [8 << 30, 2 << 30],
            ..none.clone()
        };
        assert_eq!(choose_exporter(0, 1, &both), 0); // free VRAM decides, BAR1 fell through
    }

    /// The ranking the rule is built on, exporter first, including the last-resort order `[0, 1]`
    /// and the incomparable-known-on-one-side-only case.
    #[test]
    fn rank_by_attributes_orders_by_the_documented_chain() {
        let none = ExporterAttributes::default();
        assert_eq!(rank_by_attributes(&none), [0, 1]);
        assert_eq!(
            rank_by_attributes(&ExporterAttributes {
                bar1: [Some(1), Some(2)],
                ..none.clone()
            }),
            [1, 0]
        );
        assert_eq!(
            rank_by_attributes(&ExporterAttributes {
                bar1: [Some(1), Some(1)],
                ..none.clone()
            }),
            [0, 1]
        );
        assert_eq!(
            rank_by_attributes(&ExporterAttributes {
                bar1: [None, Some(2)],
                ..none.clone()
            }),
            // A BAR1 known on one side only is not comparable: the chain falls through, and with
            // everything else equal the last resort orders [0, 1].
            [0, 1]
        );
        assert_eq!(
            rank_by_attributes(&ExporterAttributes {
                free_vram: [5, 9],
                ..none.clone()
            }),
            [1, 0]
        );
        assert_eq!(
            rank_by_attributes(&ExporterAttributes {
                exporter_speed: [Some(6.76e9), None],
                ..none.clone()
            }),
            [0, 1]
        );
    }

    /// The Display strings, the words `vf doctor` will print for each variant.
    #[test]
    fn missing_prereq_display_says_what_is_missing() {
        let e = MissingPrereq::NoVulkanLoader("the Vulkan loader does not load (dlopen: no file)".into());
        assert_eq!(e.to_string(), "the Vulkan loader does not load (dlopen: no file)");
        let e = MissingPrereq::NoRenderNode {
            bus: "0000:05:00.0".into(),
            reason: "none found".into(),
        };
        assert_eq!(
            e.to_string(),
            "the DRM render node of 0000:05:00.0 was not found: none found"
        );
        let e = MissingPrereq::NoPatchedModule("peer_vidmem_dmabuf is a parameter of nvidia_drm".into());
        assert_eq!(e.to_string(), "peer_vidmem_dmabuf is a parameter of nvidia_drm");
        let e = MissingPrereq::RenderGroupDenied("/dev/dri/renderD129: permission denied".into());
        assert_eq!(e.to_string(), "/dev/dri/renderD129: permission denied");
        let e = MissingPrereq::Cuda(CudaError {
            code: 201,
            name: cuda::error_name(201),
            what: "cuCtxSetCurrent".into(),
        });
        assert_eq!(e.to_string(), "cuCtxSetCurrent: CUDA_ERROR_INVALID_CONTEXT (201)");
        let e = MissingPrereq::Vulkan(VkError {
            code: -9,
            what: "vkCreateInstance".into(),
        });
        assert_eq!(e.to_string(), "vkCreateInstance: VkResult -9");
        let e = MissingPrereq::Io("open /dev/nvidiactl: no such file".into());
        assert_eq!(e.to_string(), "open /dev/nvidiactl: no such file");
        let e = MissingPrereq::NoIcd("no manifest".into());
        assert_eq!(e.to_string(), "no manifest");
    }

    /// The module gate reads existence only: on a machine without the patched module (no such
    /// file, and no nvidia_drm loaded — as this GPU-less host is), it refuses with the words the
    /// probe refuses with; it must never try to read the 0400 file.
    #[test]
    fn module_gate_refuses_when_the_parameter_is_absent() {
        // This host has no nvidia_drm; if it somehow had one with the parameter, the test says so
        // instead of pretending.
        if Path::new("/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf").exists() {
            assert!(module_gate().is_ok());
            return;
        }
        let e = module_gate().expect_err("no patched module on this host");
        assert!(matches!(e, MissingPrereq::NoPatchedModule(_)));
        let text = e.to_string();
        assert!(text.contains("peer_vidmem_dmabuf"));
        assert!(text.contains("stock module"));
    }

    /// The capture-window boundary of P1c: one window carries a copy up to the window's size, two
    /// carry one up to twice it (the static four-node chain of a 64–128 MiB node), and nothing is
    /// offered to an empty copy or one larger than the two windows hold — that copy goes to the
    /// driver, which host-stages it as it does today.
    #[test]
    fn capture_slots_bound_the_copy_to_one_window() {
        const MIB: u64 = 1 << 20;
        let window = 64 * MIB as usize;
        assert_eq!(capture_slots(1, window), Some(1));
        assert_eq!(capture_slots(8 * MIB, window), Some(1));
        assert_eq!(capture_slots(64 * MIB, window), Some(1));
        assert_eq!(capture_slots(64 * MIB + 1, window), None);
        assert_eq!(capture_slots(100 * MIB, window), None);
        assert_eq!(capture_slots(160 * MIB, window), None);
        assert_eq!(capture_slots(0, window), None);
    }

    /// The pin of the capture windows: before the first build any proper pair is taken; after it,
    /// only the very same pair — a graph names its window's memory for as long as the program
    /// keeps its exec, so the windows cannot turn to another direction — and a pair whose sides
    /// are the same card was never a cross-GPU pair at all.
    #[test]
    fn capture_pair_pins_to_the_first_pair() {
        assert!(capture_pair_allowed(None, (1, 0)));
        assert!(capture_pair_allowed(None, (0, 1)));
        assert!(!capture_pair_allowed(None, (1, 1)));
        assert!(capture_pair_allowed(Some((1, 0)), (1, 0)));
        assert!(!capture_pair_allowed(Some((1, 0)), (0, 1)));
        assert!(!capture_pair_allowed(Some((1, 0)), (1, 1)));
    }
}
