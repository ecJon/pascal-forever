//! NVIDIA's CUDA driver library, dlopen'd: the handful of functions the cross-GPU copy needs,
//! bound the way `tests/gpu/peer-dma-probe.c` binds them and with the same lesson applied: the
//! memory and copy functions whose names `cuda.h` renames to `_v2` for a compiled caller are looked
//! up by their `_v2` names only. The unversioned entries that `dlsym("cuMemAlloc")` would find are
//! a previous ABI that refuses primary contexts with `CUDA_ERROR_INVALID_CONTEXT` (201) — evidenced
//! on this machine 2026-12-05, `tests/gpu/peer-dma-probe.c` `pdp_load_libs`,
//! docs/pascal-peer-dma-probe.md section 5.
//!
//! Declarations are this project's own text under NVIDIA's names only (the discipline of
//! `crates/vf-fwdgen/bf16tc/decls.h`): every name, type and value here was checked against the CUDA
//! 12.9.2 header of this repository,
//! `toolkits/cuda_cudart-linux-x86_64-12.9.79-archive/include/cuda.h`. The library is looked up
//! like the proxy looks up its own (`crates/vf-proxy/src/lib.rs`, `real_library`): `VF_REAL_LIBCUDA`,
//! else the `libcuda.so.<version>` of the loaded kernel module, else `libcuda.so.1` in the system
//! library directories. This crate does not import vf-proxy.

use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::{Mutex, OnceLock};

/// The context/stream audit: when `VF_XGPU_CTX_AUDIT=1` is set, every context-lifecycle call
/// this binding makes (retains, releases, set-currents, streams, events, module loads,
/// launches) is recorded here, and [`Cuda::audit_dump`] prints the record. The audit exists to
/// answer, from the running process, exactly how many contexts and streams exist per GPU while
/// a resident kernel is armed — the multi-context time-slicing question. Off by default: the
/// check is one atomic load per call, and nothing is recorded or printed unless asked for.
static AUDIT_ON: OnceLock<bool> = OnceLock::new();
static AUDIT: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn audit_note(what: String) {
    if *AUDIT_ON.get_or_init(|| std::env::var("VF_XGPU_CTX_AUDIT").as_deref() == Ok("1"))
        && let Ok(mut log) = AUDIT.lock()
    {
        log.push(what);
    }
}

/// A failed CUDA call or library lookup, with the `CUresult` number decoded to its name where the
/// table in [`error_name`] knows it.
#[derive(Debug, Clone)]
pub struct CudaError {
    /// The `CUresult` number; `-1` when the failure was not a CUDA call (the library could not be
    /// loaded, or a symbol is absent from it).
    pub code: i32,
    /// The decoded name of `code` (`error_name`), or the empty string when `code` is -1.
    pub name: &'static str,
    /// What was being done, in the caller's words (`cuDeviceGet`, the symbol looked up, ...); for a
    /// load failure this carries the `dlerror` text.
    pub what: String,
}

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.name.is_empty() {
            write!(f, "{}", self.what)
        } else {
            write!(f, "{}: {} ({})", self.what, self.name, self.code)
        }
    }
}

impl std::error::Error for CudaError {}

/// The common `CUresult` codes, decoded to their names (own text; the numbers are the values of
/// `cudaError_enum` in the 12.9.2 `cuda.h` of this repository). `cuGetErrorName` could say the
/// rest; this table keeps a refused call's word readable without another call.
pub fn error_name(code: i32) -> &'static str {
    match code {
        0 => "CUDA_SUCCESS",
        1 => "CUDA_ERROR_INVALID_VALUE",
        2 => "CUDA_ERROR_OUT_OF_MEMORY",
        3 => "CUDA_ERROR_NOT_INITIALIZED",
        201 => "CUDA_ERROR_INVALID_CONTEXT",
        209 => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        218 => "CUDA_ERROR_INVALID_PTX",
        400 => "CUDA_ERROR_INVALID_HANDLE",
        500 => "CUDA_ERROR_NOT_FOUND",
        600 => "CUDA_ERROR_NOT_READY",
        710 => "CUDA_ERROR_ASSERT",
        716 => "CUDA_ERROR_MISALIGNED_ADDRESS",
        719 => "CUDA_ERROR_LAUNCH_FAILED",
        801 => "CUDA_ERROR_NOT_SUPPORTED",
        999 => "CUDA_ERROR_UNKNOWN",
        _ => "unknown CUresult",
    }
}

/// `CUdevice_attribute` values used here (`cuda.h` values, 12.9.2).
pub mod attribute {
    /// Maximum shared memory available per block in bytes.
    pub const MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
    /// Number of multiprocessors on device.
    pub const MULTIPROCESSOR_COUNT: i32 = 16;
    /// PCI bus ID of the device.
    pub const PCI_BUS_ID: i32 = 33;
    /// PCI device ID of the device.
    pub const PCI_DEVICE_ID: i32 = 34;
    /// PCI domain ID of the device.
    pub const PCI_DOMAIN_ID: i32 = 50;
    /// Major compute capability version number.
    pub const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    /// Minor compute capability version number.
    pub const COMPUTE_CAPABILITY_MINOR: i32 = 76;
    /// Device supports buffer sharing with the dma_buf mechanism. 0 on this machine's cards
    /// (docs/pascal-peer-dma-probe.md section 9, E3): CUDA-side dma-buf export is not offered, so
    /// the export of the window goes through Vulkan.
    pub const DMA_BUF_SUPPORTED: i32 = 124;
}

/// `CUpointer_attribute` values used here (`cuda.h` values, 12.9.2).
pub mod pointer_attribute {
    /// The `CUcontext` on which a pointer was allocated or registered.
    pub const CONTEXT: i32 = 1;
    /// The `CUmemorytype` describing the physical location of a pointer.
    pub const MEMORY_TYPE: i32 = 2;
    /// The address at which a pointer's memory may be accessed on the device.
    pub const DEVICE_POINTER: i32 = 3;
    /// Whether the pointer points to managed memory (`cuda.h` 12.9.2: 8). Managed memory has
    /// migration semantics of its own; the layer's cross-GPU pipeline leaves it to the driver.
    pub const IS_MANAGED: i32 = 8;
    /// A device ordinal of a device on which a pointer was allocated or registered (`cuda.h`
    /// 12.9.2: 9). This is how a copy's source and destination are told apart without making
    /// either context current (`cuPointerGetAttribute` answers it for any device pointer, of any
    /// context, on the calling thread's context untouched).
    pub const DEVICE_ORDINAL: i32 = 9;
}

/// `CUstream_flags`: the stream does not synchronize with stream 0 (what the probe creates).
pub const CU_STREAM_NON_BLOCKING: u32 = 0x1;
/// `CUstreamCaptureMode` of RELAXED, the mode with no restrictions on the calling thread's calls
/// during a capture (`cuda.h` 12.9.2 line 2343): the mode the window build of the capture
/// composition is exchanged to inside a live capture, and back to the mode the exchange
/// returned.
pub const CU_STREAM_CAPTURE_MODE_RELAXED: u32 = 2;
/// `CUevent_flags`: the default event (`cuda.h` value 0x0).
pub const CU_EVENT_DEFAULT: u32 = 0x0;
/// `CUexternalMemoryHandleType`: an fd handle (`cuda.h` value 1).
pub const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: i32 = 1;

/// `CUstreamWaitValue_flags` (`cuda.h` 12.9.2 lines 478-496): `GEQ` is 0x0 and is the header's
/// DEFAULT behavior — wait until `(int32_t)(*addr - value) >= 0`, a cyclic comparison that
/// ignores wraparound. It is the flag the mailbox's doorbell waits use: sequence numbers grow
/// monotonically and the wait is satisfied by every later value.
pub const CU_STREAM_WAIT_VALUE_GEQ: u32 = 0x0;
/// `CUstreamWriteValue_flags` (`cuda.h` 12.9.2 lines 501-510): the default, which fences like
/// `__threadfence_system()` scoped to the stream before the write — what an ack word that a
/// host spin-poll reads wants. (The alternative, `NO_MEMORY_BARRIER` 0x1, is "not supported in
/// the v2 API" per the header; these are the `_v2` names, see [`Cuda::stream_write_value32`].)
pub const CU_STREAM_WRITE_VALUE_DEFAULT: u32 = 0x0;

pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
/// A loaded module (`cuda.h`: an opaque handle).
pub type CUmodule = *mut c_void;
/// A loaded kernel function of a module (`cuda.h`: an opaque handle).
pub type CUfunction = *mut c_void;

/// A context the driver gave out: the safe carrier of a raw `CUcontext` through this crate's API.
/// It is made only by a successful [`Cuda::primary_ctx_retain`] (or read back by
/// [`Cuda::pointer_context`]); [`Ctx::as_raw`] gives the driver's value back for the calls that
/// take the raw handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ctx(CUcontext);

impl Ctx {
    /// The driver's raw handle.
    pub fn as_raw(self) -> CUcontext {
        self.0
    }

    fn from_raw(raw: CUcontext) -> Option<Ctx> {
        if raw.is_null() { None } else { Some(Ctx(raw)) }
    }
}
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUexternalMemory = *mut c_void;

/// `CUuuid` (`cuda.h`: `char bytes[16]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Uuid {
    pub bytes: [u8; 16],
}

/// `CUDA_EXTERNAL_MEMORY_HANDLE_DESC` (`cuda.h`, checked 2026-12-05 against the 12.9.2 header:
/// `type` at 0, the union at 8, `size` at 24, `flags` at 32, `reserved[16]` to follow, 104 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExternalMemoryHandleDesc {
    pub kind: i32,
    pub handle: ExternalMemoryHandle,
    pub size: u64,
    pub flags: u32,
    pub reserved: [u32; 16],
}

/// The `handle` union of `CUDA_EXTERNAL_MEMORY_HANDLE_DESC`: `fd` is what the opaque-fd type reads;
/// the two-pointer array keeps the C size (the win32 member is two pointers) and alignment.
#[repr(C)]
#[derive(Clone, Copy)]
pub union ExternalMemoryHandle {
    pub fd: i32,
    pub __opaque: [*mut c_void; 2],
}

impl ExternalMemoryHandleDesc {
    /// The descriptor of an opaque-fd import of `size` bytes; CUDA owns `fd` from a successful
    /// import on (the probe's sequence, `pdp_import_as_cuda`).
    pub fn opaque_fd(fd: i32, size: u64) -> Self {
        Self {
            kind: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
            handle: ExternalMemoryHandle { fd },
            size,
            flags: 0,
            reserved: [0; 16],
        }
    }
}

/// `CUDA_EXTERNAL_MEMORY_BUFFER_DESC` (`cuda.h`: `offset` at 0, `size` at 8, `flags` at 16,
/// `reserved[16]` to follow, 88 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ExternalMemoryBufferDesc {
    pub offset: u64,
    pub size: u64,
    pub flags: u32,
    pub reserved: [u32; 16],
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> c_int;
type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> c_int;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> c_int;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> c_int;
type FnCuDeviceGetPciBusId = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> c_int;
type FnCuDeviceGetUuid = unsafe extern "C" fn(*mut Uuid, CUdevice) -> c_int;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> c_int;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CUdevice) -> c_int;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> c_int;
type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut CUcontext) -> c_int;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> c_int;
type FnCuStreamDestroy = unsafe extern "C" fn(CUstream) -> c_int;
type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> c_int;
type FnCuStreamWaitValue32 = unsafe extern "C" fn(CUstream, CUdeviceptr, c_uint, c_uint) -> c_int;
type FnCuStreamWriteValue32 = unsafe extern "C" fn(CUstream, CUdeviceptr, c_uint, c_uint) -> c_int;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CUstream, CUevent, c_uint) -> c_int;
type FnCuThreadExchangeStreamCaptureMode = unsafe extern "C" fn(*mut c_uint) -> c_int;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> c_int;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> c_int;
type FnCuEventDestroy = unsafe extern "C" fn(CUevent) -> c_int;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> c_int;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> c_int;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type FnCuMemsetD32 = unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> c_int;
type FnCuMemcpyDtoD = unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> c_int;
type FnCuMemcpyDtoDAsync = unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> c_int;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> c_int;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> c_int;
type FnCuPointerGetAttribute = unsafe extern "C" fn(*mut c_void, c_int, CUdeviceptr) -> c_int;
type FnCuImportExternalMemory = unsafe extern "C" fn(*mut CUexternalMemory, *const ExternalMemoryHandleDesc) -> c_int;
type FnCuExternalMemoryGetMappedBuffer =
    unsafe extern "C" fn(*mut c_void, CUexternalMemory, *const ExternalMemoryBufferDesc) -> c_int;
type FnCuDestroyExternalMemory = unsafe extern "C" fn(CUexternalMemory) -> c_int;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> c_int;
type FnCuModuleGetFunction = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> c_int;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> c_int;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

#[derive(Clone, Copy)]
struct Table {
    cu_init: FnCuInit,
    cu_driver_get_version: FnCuDriverGetVersion,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_device_get_pci_bus_id: FnCuDeviceGetPciBusId,
    cu_device_get_uuid: FnCuDeviceGetUuid,
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_get_current: FnCuCtxGetCurrent,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_wait_value32: FnCuStreamWaitValue32,
    cu_stream_write_value32: FnCuStreamWriteValue32,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_thread_exchange_stream_capture_mode: FnCuThreadExchangeStreamCaptureMode,
    cu_event_create: FnCuEventCreate,
    cu_event_record: FnCuEventRecord,
    cu_event_destroy: FnCuEventDestroy,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_memset_d32: FnCuMemsetD32,
    cu_memcpy_dto_d: FnCuMemcpyDtoD,
    cu_memcpy_dto_d_async: FnCuMemcpyDtoDAsync,
    cu_memcpy_dto_h: FnCuMemcpyDtoH,
    cu_memcpy_hto_d: FnCuMemcpyHtoD,
    cu_pointer_get_attribute: FnCuPointerGetAttribute,
    cu_import_external_memory: FnCuImportExternalMemory,
    cu_external_memory_get_mapped_buffer: FnCuExternalMemoryGetMappedBuffer,
    cu_destroy_external_memory: FnCuDestroyExternalMemory,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_module_unload: FnCuModuleUnload,
    cu_launch_kernel: FnCuLaunchKernel,
}

/// The loaded library, one per process: `open` is the only way in, every call takes `&self`.
pub struct Cuda {
    /// The `dlopen` handle, kept for the life of the process (closing it would drop the function
    /// pointers of the table, as the probe keeps its handle too).
    _handle: *mut c_void,
    table: Table,
}

static CUDA: OnceLock<Result<Cuda, CudaError>> = OnceLock::new();

// SAFETY: `Cuda` holds an immutable dlopen handle and immutable function pointers, both
// process-global; the driver API itself is thread-safe (contexts are per-thread through
// `cuCtxSetCurrent`, which is the caller's discipline, as in any CUDA program). Shared use of one
// `Cuda` is only reads of these fields.
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

impl Cuda {
    /// Loads the library and binds the functions, once per process; every later call answers the
    /// first attempt's result.
    pub fn open() -> Result<&'static Cuda, CudaError> {
        // `get_or_init` stores the first result, so a failed load is remembered, not retried: the
        // same discipline as `OnceLock<Config>` in the proxy.
        CUDA.get_or_init(|| {
            load().map(|table| Cuda {
                _handle: table.handle,
                table: table.table,
            })
        })
        .as_ref()
        .map_err(CudaError::clone)
    }

    fn check(&self, what: &str, rc: c_int) -> Result<(), CudaError> {
        if rc == 0 {
            return Ok(());
        }
        Err(CudaError {
            code: rc,
            name: error_name(rc),
            what: what.to_string(),
        })
    }

    /// Prints the context/stream audit record to standard error (the audit only records when
    /// `VF_XGPU_CTX_AUDIT=1` was set at the first audited call; with it unset this prints that
    /// the audit was off). The in-process answer to how many contexts and streams exist per GPU.
    pub fn audit_dump(&self) {
        let log = AUDIT.lock().map(|log| log.clone()).unwrap_or_default();
        if log.is_empty() {
            eprintln!("cuda audit: empty (set VF_XGPU_CTX_AUDIT=1 to record the context/stream lifecycle)");
            return;
        }
        eprintln!("cuda audit: {} recorded calls:", log.len());
        for line in &log {
            eprintln!("cuda audit: {line}");
        }
    }

    /// `cuInit(0)`, and the driver version it reports (CUDA 12.9's driver says 12090).
    pub fn init(&self) -> Result<i32, CudaError> {
        self.check("cuInit", unsafe { (self.table.cu_init)(0) })?;
        let mut version = 0;
        self.check("cuDriverGetVersion", unsafe {
            (self.table.cu_driver_get_version)(&mut version)
        })?;
        Ok(version)
    }

    /// How many CUDA devices are visible.
    pub fn device_count(&self) -> Result<usize, CudaError> {
        let mut count = 0;
        self.check("cuDeviceGetCount", unsafe {
            (self.table.cu_device_get_count)(&mut count)
        })?;
        Ok(count as usize)
    }

    /// The device of ordinal `index`.
    pub fn device(&self, index: usize) -> Result<CUdevice, CudaError> {
        let mut dev = 0;
        self.check("cuDeviceGet", unsafe {
            (self.table.cu_device_get)(&mut dev, index as c_int)
        })?;
        Ok(dev)
    }

    /// The marketing name of the device (`cuDeviceGetName`).
    pub fn device_name(&self, dev: CUdevice) -> Result<String, CudaError> {
        let mut name = [0 as c_char; 128]; // the probe's buffer size
        self.check("cuDeviceGetName", unsafe {
            (self.table.cu_device_get_name)(name.as_mut_ptr(), name.len() as c_int, dev)
        })?;
        let bytes = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) };
        Ok(bytes.to_string_lossy().into_owned())
    }

    /// The PCI bus id of the device, as `"0000:05:00.0"` (`cuDeviceGetPCIBusId`); this is the
    /// string the render-node lookup matches against.
    pub fn device_pci_bus_id(&self, dev: CUdevice) -> Result<String, CudaError> {
        let mut bus = [0 as c_char; 32]; // the probe's buffer size
        self.check("cuDeviceGetPCIBusId", unsafe {
            (self.table.cu_device_get_pci_bus_id)(bus.as_mut_ptr(), bus.len() as c_int, dev)
        })?;
        let bytes = unsafe { std::ffi::CStr::from_ptr(bus.as_ptr()) };
        Ok(bytes.to_string_lossy().into_owned())
    }

    /// The UUID of the device (`cuDeviceGetUuid`); this is the 16 bytes the Vulkan physical device
    /// is matched by (the probe's `pdp_vk_find_pd`).
    pub fn device_uuid(&self, dev: CUdevice) -> Result<Uuid, CudaError> {
        let mut uuid = Uuid { bytes: [0; 16] };
        self.check("cuDeviceGetUuid", unsafe {
            (self.table.cu_device_get_uuid)(&mut uuid, dev)
        })?;
        Ok(uuid)
    }

    /// One `CUdevice_attribute` of the device.
    pub fn device_attribute(&self, dev: CUdevice, attribute: i32) -> Result<i32, CudaError> {
        let mut value = 0;
        self.check("cuDeviceGetAttribute", unsafe {
            (self.table.cu_device_get_attribute)(&mut value, attribute, dev)
        })?;
        Ok(value)
    }

    /// The retained primary context of the device (the probe's `pdp_gpu_context`; each import and
    /// copy runs in the context of its own GPU). The one reference is the caller's to give back
    /// with [`Cuda::primary_ctx_release`].
    pub fn primary_ctx_retain(&self, dev: CUdevice) -> Result<Ctx, CudaError> {
        let mut ctx = std::ptr::null_mut();
        self.check("cuDevicePrimaryCtxRetain", unsafe {
            (self.table.cu_device_primary_ctx_retain)(&mut ctx, dev)
        })?;
        audit_note(format!("ctx_retain dev {dev} -> {ctx:?}"));
        Ctx::from_raw(ctx).ok_or_else(|| CudaError {
            code: -1,
            name: "",
            what: "cuDevicePrimaryCtxRetain answered a null context".to_string(),
        })
    }

    /// Gives one reference of the device's primary context back.
    pub fn primary_ctx_release(&self, dev: CUdevice) -> Result<(), CudaError> {
        audit_note(format!("ctx_release dev {dev}"));
        self.check("cuDevicePrimaryCtxRelease", unsafe {
            (self.table.cu_device_primary_ctx_release)(dev)
        })
    }

    /// Makes `ctx` the calling thread's current context.
    ///
    /// # Safety
    /// `ctx` must be a context the driver gave out (one of [`Cuda::primary_ctx_retain`]'s), and
    /// the caller must respect CUDA's rule that a context is current to one thread at a time.
    pub unsafe fn ctx_set_current(&self, ctx: CUcontext) -> Result<(), CudaError> {
        audit_note(format!("ctx_set_current {ctx:?}"));
        self.check("cuCtxSetCurrent", unsafe { (self.table.cu_ctx_set_current)(ctx) })
    }

    /// The calling thread's current context, when there is one.
    pub fn ctx_get_current(&self) -> Result<Option<Ctx>, CudaError> {
        let mut ctx = std::ptr::null_mut();
        self.check("cuCtxGetCurrent", unsafe { (self.table.cu_ctx_get_current)(&mut ctx) })?;
        Ok(Ctx::from_raw(ctx))
    }

    /// Runs `f` with `ctx` current and the previous context restored after (whether `f` succeeded
    /// or not); answers what `f` answered.
    pub fn with_context<T>(&self, ctx: Ctx, f: impl FnOnce() -> Result<T, CudaError>) -> Result<T, CudaError> {
        let before = self.ctx_get_current()?;
        // SAFETY: both contexts are the driver's own handles, taken and given back around `f`;
        // which context is current to which thread is the caller's discipline, as in any CUDA
        // program.
        unsafe {
            self.ctx_set_current(ctx.as_raw())?;
            let result = f();
            self.ctx_set_current(before.map_or(std::ptr::null_mut(), Ctx::as_raw))?;
            result
        }
    }

    /// One non-blocking stream in the current context (`cuStreamCreate` with
    /// `CU_STREAM_NON_BLOCKING`, as the probe makes one per GPU).
    pub fn stream_create(&self) -> Result<CUstream, CudaError> {
        let mut stream = std::ptr::null_mut();
        self.check("cuStreamCreate", unsafe {
            (self.table.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING)
        })?;
        audit_note(format!("stream_create {stream:?} (flags NON_BLOCKING)"));
        Ok(stream)
    }

    /// Destroys a stream made by [`Cuda::stream_create`].
    ///
    /// # Safety
    /// `stream` must be a live stream of the current context, with no work still being submitted
    /// to it from another thread.
    pub unsafe fn stream_destroy(&self, stream: CUstream) -> Result<(), CudaError> {
        self.check("cuStreamDestroy", unsafe { (self.table.cu_stream_destroy)(stream) })
    }

    /// Waits until the stream's queued work is done.
    ///
    /// # Safety
    /// `stream` must be a live stream of a context the driver gave out.
    pub unsafe fn stream_sync(&self, stream: CUstream) -> Result<(), CudaError> {
        self.check("cuStreamSynchronize", unsafe {
            (self.table.cu_stream_synchronize)(stream)
        })
    }

    /// Makes `stream` wait until `event` was last recorded (`cuStreamWaitEvent`, flags 0: the
    /// argument is reserved). The event edge of the overlapped pipeline, in place of the host's
    /// per-leg waits: the stream may belong to another device than the event's context — waiting
    /// across the devices is what the call is for — so one card's stream can be ordered on what
    /// the other card's stream has done.
    ///
    /// # Safety
    /// `stream` and `event` must be live handles the driver gave out (the stream's context need
    /// not be the event's: the cross-device wait is the point).
    pub unsafe fn stream_wait_event(&self, stream: CUstream, event: CUevent) -> Result<(), CudaError> {
        self.check("cuStreamWaitEvent", unsafe {
            (self.table.cu_stream_wait_event)(stream, event, 0)
        })
    }

    /// One default event in the current context.
    pub fn event_create(&self) -> Result<CUevent, CudaError> {
        let mut event = std::ptr::null_mut();
        self.check("cuEventCreate", unsafe {
            (self.table.cu_event_create)(&mut event, CU_EVENT_DEFAULT)
        })?;
        audit_note(format!("event_create {event:?}"));
        Ok(event)
    }

    /// Swaps the calling thread's capture mode with `*mode` (`cuThreadExchangeStreamCaptureMode`):
    /// after the call the thread's mode is what `mode` held and `mode` holds the thread's old one.
    /// Calling it again with that old value restores. This is the driver's documented way to
    /// allow one potentially-unsafe call during an ongoing capture (cuda.h 12.9.2, around line
    /// 15732: RELAXED is the mode with no restrictions on the local thread's calls); the window
    /// build of the capture composition needs it, the driver answering
    /// `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` (900) to the window's self-alias
    /// `cuImportExternalMemory` inside a live capture otherwise (measured 2026-12-06,
    /// `/tmp/pdp-e1/x13/`, whose attempt B also verified the assembled window's carries
    /// byte-exact). With no capture live the exchange touches only the thread's mode variable.
    pub fn exchange_capture_mode(&self, mode: &mut c_uint) -> Result<(), CudaError> {
        self.check("cuThreadExchangeStreamCaptureMode", unsafe {
            (self.table.cu_thread_exchange_stream_capture_mode)(mode)
        })
    }

    /// Records an event on a stream.
    ///
    /// # Safety
    /// `event` and `stream` must be live handles of the same context the driver gave out.
    pub unsafe fn event_record(&self, event: CUevent, stream: CUstream) -> Result<(), CudaError> {
        self.check("cuEventRecord", unsafe { (self.table.cu_event_record)(event, stream) })
    }

    /// Destroys an event made by [`Cuda::event_create`].
    ///
    /// # Safety
    /// `event` must be a live event the driver gave out.
    pub unsafe fn event_destroy(&self, event: CUevent) -> Result<(), CudaError> {
        self.check("cuEventDestroy", unsafe { (self.table.cu_event_destroy)(event) })
    }

    /// Allocates `bytes` of device memory in the current context (`cuMemAlloc_v2`).
    pub fn mem_alloc(&self, bytes: usize) -> Result<CUdeviceptr, CudaError> {
        let mut ptr = 0;
        self.check("cuMemAlloc_v2", unsafe { (self.table.cu_mem_alloc)(&mut ptr, bytes) })?;
        Ok(ptr)
    }

    /// Frees device memory allocated in the current context (`cuMemFree_v2`). This is also how a
    /// buffer mapped from an external memory object is given back, before the object itself is
    /// destroyed (the probe's `pdp_release_alias`).
    pub fn mem_free(&self, ptr: CUdeviceptr) -> Result<(), CudaError> {
        self.check("cuMemFree_v2", unsafe { (self.table.cu_mem_free)(ptr) })
    }

    /// Free and total memory of the current context's device (`cuMemGetInfo_v2`). This is the free
    /// VRAM figure the exporter rule's tie-breakers rank by.
    pub fn mem_get_info(&self) -> Result<(usize, usize), CudaError> {
        let mut free = 0;
        let mut total = 0;
        self.check("cuMemGetInfo_v2", unsafe {
            (self.table.cu_mem_get_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    /// Free VRAM of `dev`, measured in its primary context (retained and released again around the
    /// call).
    pub fn free_vram_of(&self, dev: CUdevice) -> Result<u64, CudaError> {
        let ctx = self.primary_ctx_retain(dev)?;
        let result = self.with_context(ctx, || self.mem_get_info().map(|(free, _)| free as u64));
        self.primary_ctx_release(dev)?;
        result
    }

    /// Fills `words` 32-bit words from `ptr` with `value` (`cuMemsetD32_v2`). This is the write the
    /// evidence trusts through a peer alias: an SM kernel's stores through the mapping were seen to
    /// land only the first 16 MiB of a larger fill, while the driver's own carries carried all of
    /// it (docs/pascal-peer-dma-probe.md section 5).
    pub fn memset_d32(&self, ptr: CUdeviceptr, value: u32, words: usize) -> Result<(), CudaError> {
        self.check("cuMemsetD32_v2", unsafe {
            (self.table.cu_memset_d32)(ptr, value, words)
        })
    }

    /// Device-to-device copy within the current context (`cuMemcpyDtoD_v2`): the driver's own
    /// carry, the copy-engine route the NCCL fork's production copies take.
    pub fn memcpy_dto_d(&self, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> Result<(), CudaError> {
        self.check("cuMemcpyDtoD_v2", unsafe {
            (self.table.cu_memcpy_dto_d)(dst, src, bytes)
        })
    }

    /// Device-to-device copy queued on `stream` of the current context (`cuMemcpyDtoDAsync_v2`):
    /// the stream-ordered form of [`Cuda::memcpy_dto_d`]. Queued this way, a
    /// `cuStreamSynchronize` of `stream` really waits for the carry — which the synchronous form
    /// never allowed, since it runs on no stream and waits for none (the no-op synchronisation
    /// the X9 matrix found at the bottom of the landing leg's zeros and prefix mismatches,
    /// `/tmp/pdp-e1/`, 2026-12-05).
    ///
    /// # Safety
    /// `dst` and `src` must be `bytes` bytes of device memory of the current context, and
    /// `stream` a live stream of that same context (the same requirement [`Cuda::stream_sync`]
    /// states; it is why this method, like every taker of a raw `CUstream` here, is `unsafe`).
    pub unsafe fn memcpy_dto_d_async(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), CudaError> {
        self.check("cuMemcpyDtoDAsync_v2", unsafe {
            (self.table.cu_memcpy_dto_d_async)(dst, src, bytes, stream)
        })
    }

    /// Device-to-host copy within the current context (`cuMemcpyDtoH_v2`).
    ///
    /// # Safety
    /// `dst` must be writable for `bytes` bytes, and `src` must be `bytes` bytes of device memory
    /// of the current context.
    pub unsafe fn memcpy_dto_h(&self, dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> Result<(), CudaError> {
        self.check("cuMemcpyDtoH_v2", unsafe {
            (self.table.cu_memcpy_dto_h)(dst, src, bytes)
        })
    }

    /// Host-to-device copy within the current context (`cuMemcpyHtoD_v2`).
    ///
    /// # Safety
    /// `src` must be readable for `bytes` bytes, and `dst` must be `bytes` bytes of device memory
    /// of the current context.
    pub unsafe fn memcpy_hto_d(&self, dst: CUdeviceptr, src: *const c_void, bytes: usize) -> Result<(), CudaError> {
        self.check("cuMemcpyHtoD_v2", unsafe {
            (self.table.cu_memcpy_hto_d)(dst, src, bytes)
        })
    }

    /// Which context a device pointer was allocated in (`cuPointerGetAttribute` with
    /// `CU_POINTER_ATTRIBUTE_CONTEXT`); the attribution hook for the layer integration (P1b), used
    /// by the GPU tests to check that each alias lives in the context that will use it.
    pub fn pointer_context(&self, ptr: CUdeviceptr) -> Result<Ctx, CudaError> {
        let mut ctx = std::ptr::null_mut();
        self.check("cuPointerGetAttribute", unsafe {
            (self.table.cu_pointer_get_attribute)(&mut ctx as *mut _ as *mut c_void, pointer_attribute::CONTEXT, ptr)
        })?;
        Ctx::from_raw(ctx).ok_or_else(|| CudaError {
            code: -1,
            name: "",
            what: "cuPointerGetAttribute(CONTEXT) answered a null context".to_string(),
        })
    }

    /// One integer attribute of a device pointer (`cuPointerGetAttribute`), the shared read of
    /// [`pointer_device_ordinal`](Self::pointer_device_ordinal) and
    /// [`pointer_is_managed`](Self::pointer_is_managed).
    fn pointer_int(&self, what: &str, attribute: i32, ptr: CUdeviceptr) -> Result<i32, CudaError> {
        let mut value: i32 = 0;
        self.check(what, unsafe {
            (self.table.cu_pointer_get_attribute)((&mut value as *mut i32).cast::<c_void>(), attribute, ptr)
        })?;
        Ok(value)
    }

    /// A device ordinal the pointer was allocated or registered on (`cuPointerGetAttribute` with
    /// `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL`). Fails for a pointer that is no device pointer (a
    /// host or NULL pointer): the caller of the layer's copy hook forwards then, as it does when
    /// the allocation is not of this process's driver at all.
    pub fn pointer_device_ordinal(&self, ptr: CUdeviceptr) -> Result<i32, CudaError> {
        self.pointer_int(
            "cuPointerGetAttribute(DEVICE_ORDINAL)",
            pointer_attribute::DEVICE_ORDINAL,
            ptr,
        )
    }

    /// Whether the pointer points to managed memory (`cuPointerGetAttribute` with
    /// `CU_POINTER_ATTRIBUTE_IS_MANAGED`, 0 or 1). Managed memory migrates between GPUs under the
    /// driver's own management; the layer's window pipeline does not take it.
    pub fn pointer_is_managed(&self, ptr: CUdeviceptr) -> Result<bool, CudaError> {
        self.pointer_int("cuPointerGetAttribute(IS_MANAGED)", pointer_attribute::IS_MANAGED, ptr)
            .map(|value| value != 0)
    }

    /// Imports an opaque fd of `size` bytes as an external memory object of the current context
    /// (`cuImportExternalMemory` with `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`). A successful
    /// import takes the fd over (the caller must not close it).
    pub fn import_external_memory(&self, fd: i32, size: u64) -> Result<CUexternalMemory, CudaError> {
        let desc = ExternalMemoryHandleDesc::opaque_fd(fd, size);
        let mut ext = std::ptr::null_mut();
        self.check("cuImportExternalMemory", unsafe {
            (self.table.cu_import_external_memory)(&mut ext, &desc)
        })?;
        Ok(ext)
    }

    /// Maps `size` bytes at `offset` of an imported external memory object, as a device pointer of
    /// the current context (`cuExternalMemoryGetMappedBuffer`).
    ///
    /// # Safety
    /// `ext` must be a live external memory object of the current context, and `offset + size`
    /// within its extent.
    pub unsafe fn map_external_memory(
        &self,
        ext: CUexternalMemory,
        offset: u64,
        size: u64,
    ) -> Result<CUdeviceptr, CudaError> {
        let desc = ExternalMemoryBufferDesc {
            offset,
            size,
            ..Default::default()
        };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        self.check("cuExternalMemoryGetMappedBuffer", unsafe {
            (self.table.cu_external_memory_get_mapped_buffer)(&mut ptr as *mut *mut c_void as *mut c_void, ext, &desc)
        })?;
        Ok(ptr as CUdeviceptr)
    }

    /// Destroys an imported external memory object (after every buffer mapped from it was given
    /// back with [`Cuda::mem_free`]).
    ///
    /// # Safety
    /// `ext` must be a live external memory object of the current context, and nothing may be
    /// mapped from it any more.
    pub unsafe fn destroy_external_memory(&self, ext: CUexternalMemory) -> Result<(), CudaError> {
        self.check("cuDestroyExternalMemory", unsafe {
            (self.table.cu_destroy_external_memory)(ext)
        })
    }

    /// Loads a module image (a fatbin or a cubin, bytes as built by `nvcc -fatbin`) into the
    /// current context (`cuModuleLoadData`). The mailbox's resident kernel arrives this way, as
    /// the probe's fatbins do (`pdp_module_load`).
    pub fn module_load_data(&self, image: &[u8]) -> Result<CUmodule, CudaError> {
        let mut module: CUmodule = std::ptr::null_mut();
        self.check("cuModuleLoadData", unsafe {
            (self.table.cu_module_load_data)(&mut module, image.as_ptr().cast())
        })?;
        audit_note(format!("module_load_data {module:?} ({} bytes)", image.len()));
        Ok(module)
    }

    /// The function of `name` in a loaded module (`cuModuleGetFunction`).
    ///
    /// # Safety
    /// `module` must be a live module of the current context and `name` a kernel it carries.
    pub unsafe fn module_get_function(&self, module: CUmodule, name: &std::ffi::CStr) -> Result<CUfunction, CudaError> {
        let mut function: CUfunction = std::ptr::null_mut();
        self.check("cuModuleGetFunction", unsafe {
            (self.table.cu_module_get_function)(&mut function, module, name.as_ptr())
        })?;
        Ok(function)
    }

    /// Unloads a module (`cuModuleUnload`).
    ///
    /// # Safety
    /// `module` must be a live module of the current context whose functions are not launched or
    /// queued anywhere any more.
    pub unsafe fn module_unload(&self, module: CUmodule) -> Result<(), CudaError> {
        self.check("cuModuleUnload", unsafe { (self.table.cu_module_unload)(module) })
    }

    /// Launches `function` on `stream` with the grid and block extents given and the arguments as
    /// the array of pointers to the argument values, in the kernel's parameter order
    /// (`cuLaunchKernel`; the driver copies each value at enqueue, as the probe's launches do).
    ///
    /// # Safety
    /// `function` must be a live function of the current context; every `params[i]` must point to
    /// the value of the kernel's i-th parameter with its exact size and alignment; the values
    /// need only outlive this call (they are copied at enqueue).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel(
        &self,
        function: CUfunction,
        grid: [c_uint; 3],
        block: [c_uint; 3],
        shared_mem_bytes: c_uint,
        stream: CUstream,
        params: *mut *mut c_void,
    ) -> Result<(), CudaError> {
        audit_note(format!(
            "launch_kernel fn {function:?} grid {grid:?} block {block:?} stream {stream:?}"
        ));
        self.check("cuLaunchKernel", unsafe {
            (self.table.cu_launch_kernel)(
                function,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                stream,
                params,
                std::ptr::null_mut(),
            )
        })
    }

    /// Queues a wait on `stream`: the stream's later work does not start until the u32 at `addr`
    /// satisfies the comparison (`cuStreamWaitValue32_v2`, the batch-memop family of CUDA 11.3+).
    /// The wait is driver/copy-engine managed — no SM is held while it is unsatisfied (measured
    /// on this machine, X16: the saturating busy kernel's wall time is unchanged while a wait on
    /// a silent doorbell is armed, `/tmp/pdp-e1/x16/`). Flags [`CU_STREAM_WAIT_VALUE_GEQ`] (0x0)
    /// is the header's default: a cyclic comparison, so monotonic sequence numbers wait
    /// correctly across a u32 wraparound.
    ///
    /// # Safety
    /// `stream` must be a live stream of the current context, and `addr` a device address that
    /// stream's context can access (the mailbox passes its own window's doorbell word).
    pub unsafe fn stream_wait_value32(
        &self,
        stream: CUstream,
        addr: CUdeviceptr,
        value: u32,
        flags: u32,
    ) -> Result<(), CudaError> {
        self.check("cuStreamWaitValue32_v2", unsafe {
            (self.table.cu_stream_wait_value32)(stream, addr, value, flags)
        })
    }

    /// Queues a write on `stream`: when the stream reaches this point, the u32 `value` is
    /// written to `addr` with a stream-scoped system fence (`cuStreamWriteValue32_v2`, flags
    /// [`CU_STREAM_WRITE_VALUE_DEFAULT`]) — the mailbox's ack, which the writing host spin-reads
    /// through its own view of the same memory.
    ///
    /// # Safety
    /// `stream` must be a live stream of the current context, and `addr` a device address that
    /// stream's context can access.
    pub unsafe fn stream_write_value32(
        &self,
        stream: CUstream,
        addr: CUdeviceptr,
        value: u32,
        flags: u32,
    ) -> Result<(), CudaError> {
        self.check("cuStreamWriteValue32_v2", unsafe {
            (self.table.cu_stream_write_value32)(stream, addr, value, flags)
        })
    }
}

/// The result of a load: the dlopen handle and the bound table together.
struct Loaded {
    handle: *mut c_void,
    table: Table,
}

fn load() -> Result<Loaded, CudaError> {
    let path = library_path().ok_or_else(|| CudaError {
        code: -1,
        name: "",
        what: "NVIDIA's libcuda.so not found (set VF_REAL_LIBCUDA)".to_string(),
    })?;
    let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(CudaError {
            code: -1,
            name: "",
            what: format!("cannot load {}: {}", path.to_string_lossy(), dl_error()),
        });
    }
    let table = unsafe {
        Table {
            cu_init: sym(handle, "cuInit")?,
            cu_driver_get_version: sym(handle, "cuDriverGetVersion")?,
            cu_device_get: sym(handle, "cuDeviceGet")?,
            cu_device_get_count: sym(handle, "cuDeviceGetCount")?,
            cu_device_get_name: sym(handle, "cuDeviceGetName")?,
            cu_device_get_attribute: sym(handle, "cuDeviceGetAttribute")?,
            cu_device_get_pci_bus_id: sym(handle, "cuDeviceGetPCIBusId")?,
            cu_device_get_uuid: sym(handle, "cuDeviceGetUuid")?,
            cu_device_primary_ctx_retain: sym(handle, "cuDevicePrimaryCtxRetain")?,
            cu_device_primary_ctx_release: sym(handle, "cuDevicePrimaryCtxRelease")?,
            cu_ctx_set_current: sym(handle, "cuCtxSetCurrent")?,
            cu_ctx_get_current: sym(handle, "cuCtxGetCurrent")?,
            cu_stream_create: sym(handle, "cuStreamCreate")?,
            cu_stream_destroy: sym(handle, "cuStreamDestroy")?,
            cu_stream_synchronize: sym(handle, "cuStreamSynchronize")?,
            // The _v2 discipline was checked and does not apply to this one: cuda.h 12.9.2
            // declares cuStreamWaitEvent unversioned (line 15546) and does not list it among the
            // renames to _v2 (the memory and copy family above is), and the loaded driver
            // exports exactly `cuStreamWaitEvent` (plus its `_ptsz` per-thread-default-stream
            // variant) — a `dlsym("cuStreamWaitEvent_v2")` would not find a symbol. `Flags` is
            // reserved (0).
            cu_stream_wait_event: sym(handle, "cuStreamWaitEvent")?,
            // Unversioned by the same check as cuStreamWaitEvent above (cuda.h 12.9.2 line
            // 15758 declares `cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode *mode)`; it
            // swaps the calling thread's capture mode with `*mode` and leaves the old mode
            // there — the driver's word for allowing one potentially-unsafe call during an
            // ongoing capture, and self-restoring whatever the mode was).
            cu_thread_exchange_stream_capture_mode: sym(handle, "cuThreadExchangeStreamCaptureMode")?,
            cu_event_create: sym(handle, "cuEventCreate")?,
            // Also unversioned by the same check (cuda.h 12.9.2 line 16354 declares
            // `cuEventRecord(CUevent, CUstream)`, the driver exports it under that name; only the
            // per-thread variant `cuEventRecord_ptsz` is added, which the explicit streams here
            // never need).
            cu_event_record: sym(handle, "cuEventRecord")?,
            cu_event_destroy: sym(handle, "cuEventDestroy")?,
            // Only the _v2 names of the six legacy-renamed functions this crate uses (plus
            // cuMemGetInfo, the same lesson): see the module comment. The header renames
            // cuMemcpyDtoDAsync to cuMemcpyDtoDAsync_v2 like the rest of the memcpy family
            // (cuda.h 12.9.2 line 116), so the async form joins them.
            cu_mem_alloc: sym(handle, "cuMemAlloc_v2")?,
            cu_mem_free: sym(handle, "cuMemFree_v2")?,
            cu_mem_get_info: sym(handle, "cuMemGetInfo_v2")?,
            cu_memset_d32: sym(handle, "cuMemsetD32_v2")?,
            cu_memcpy_dto_d: sym(handle, "cuMemcpyDtoD_v2")?,
            cu_memcpy_dto_d_async: sym(handle, "cuMemcpyDtoDAsync_v2")?,
            cu_memcpy_dto_h: sym(handle, "cuMemcpyDtoH_v2")?,
            cu_memcpy_hto_d: sym(handle, "cuMemcpyHtoD_v2")?,
            cu_pointer_get_attribute: sym(handle, "cuPointerGetAttribute")?,
            cu_import_external_memory: sym(handle, "cuImportExternalMemory")?,
            cu_external_memory_get_mapped_buffer: sym(handle, "cuExternalMemoryGetMappedBuffer")?,
            cu_destroy_external_memory: sym(handle, "cuDestroyExternalMemory")?,
            // The module and launch family, unversioned by the same check as cuStreamWaitEvent
            // above (cuda.h 12.9.2 declares cuModuleLoadData at line 7657, cuModuleGetFunction at
            // 7824, cuModuleUnload at 7768 and cuLaunchKernel at 17927 under exactly these names,
            // and the only #define touching cuLaunchKernel, line 205, is the per-thread-default-
            // stream spelling of the same name). `tests/gpu/peer-dma-probe.c`'s X15/X16
            // descendants bound and ran these unversioned names on this driver (the X15
            // mailbox's fatbin module, /tmp/pdp-e1/x15/).
            cu_module_load_data: sym(handle, "cuModuleLoadData")?,
            cu_module_get_function: sym(handle, "cuModuleGetFunction")?,
            cu_module_unload: sym(handle, "cuModuleUnload")?,
            cu_launch_kernel: sym(handle, "cuLaunchKernel")?,
            // The batch-memop family the mailbox's StreamWaitValue mode arms: cuda.h 12.9.2
            // renames both to _v2 for a compiled caller (lines 162-163: `#define
            // cuStreamWriteValue32 __CUDA_API_PTSZ(cuStreamWriteValue32_v2)` and the WaitValue
            // twin), so the _v2 names are what a compiled caller reaches — the same discipline as
            // the memory family above. Both are exported by this driver (checked 2026-12-06 with
            // `strings` on libcuda.so.1); the mailbox GPU test runs them for real.
            cu_stream_wait_value32: sym(handle, "cuStreamWaitValue32_v2")?,
            cu_stream_write_value32: sym(handle, "cuStreamWriteValue32_v2")?,
        }
    };
    Ok(Loaded { handle, table })
}

/// The address of a symbol of a loaded library, as a function pointer.
unsafe fn sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, CudaError> {
    let address = unsafe {
        let cname = CString::new(name).expect("symbol names have no interior nul");
        libc::dlsym(handle, cname.as_ptr())
    };
    if address.is_null() {
        return Err(CudaError {
            code: -1,
            name: "",
            what: format!(
                "the symbol {name} is absent from the loaded libcuda.so.1 ({})",
                dl_error()
            ),
        });
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
}

pub(crate) fn dl_error() -> String {
    let text = unsafe { libc::dlerror() };
    if text.is_null() {
        return "unknown dlopen/dlsym error".to_string();
    }
    unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy().into_owned()
}

/// NVIDIA's `libcuda.so`: `VF_REAL_LIBCUDA`, else the library of the loaded kernel module's
/// version, else any `libcuda.so.1` in the system directories (the proxy's `real_library`, without
/// the exclusion of the proxy's own file, which this crate is not).
fn library_path() -> Option<CString> {
    if let Ok(path) = std::env::var("VF_REAL_LIBCUDA") {
        return CString::new(path).ok();
    }
    if cfg!(test) {
        return None;
    }
    const DIRS: [&str; 4] = [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/usr/local/nvidia/lib64",
    ];
    // "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04  Tue Jul ..."
    let version = std::fs::read_to_string("/proc/driver/nvidia/version")
        .ok()
        .and_then(|text| {
            text.split("Kernel Module")
                .nth(1)?
                .split_whitespace()
                .next()
                .map(str::to_string)
        });
    let names = version
        .iter()
        .map(|v| format!("libcuda.so.{v}"))
        .chain(["libcuda.so.1".to_string()]);
    for name in names {
        for dir in DIRS {
            let path = format!("{dir}/{name}");
            if std::fs::metadata(&path).is_ok() {
                return CString::new(path).ok();
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decoded names: the codes the layer and the probe documents name (the layer's refusal
    /// code 218, the primary-context refusal 201 of the _v2 lesson, the fault code 710 of
    /// AGENTS.md, the unknown of last resort 999).
    #[test]
    fn error_names_decode_the_common_codes() {
        assert_eq!(error_name(0), "CUDA_SUCCESS");
        assert_eq!(error_name(1), "CUDA_ERROR_INVALID_VALUE");
        assert_eq!(error_name(201), "CUDA_ERROR_INVALID_CONTEXT");
        assert_eq!(error_name(218), "CUDA_ERROR_INVALID_PTX");
        assert_eq!(error_name(710), "CUDA_ERROR_ASSERT");
        assert_eq!(error_name(801), "CUDA_ERROR_NOT_SUPPORTED");
        assert_eq!(error_name(999), "CUDA_ERROR_UNKNOWN");
        assert_eq!(error_name(12345), "unknown CUresult");
    }

    /// A `CudaError` reads as its context and its decoded name; a load failure (code -1) says only
    /// its own text.
    #[test]
    fn error_display_carries_the_context() {
        let call = CudaError {
            code: 201,
            name: error_name(201),
            what: "cuCtxSetCurrent".into(),
        };
        assert_eq!(call.to_string(), "cuCtxSetCurrent: CUDA_ERROR_INVALID_CONTEXT (201)");
        let load = CudaError {
            code: -1,
            name: "",
            what: "NVIDIA's libcuda.so not found (set VF_REAL_LIBCUDA)".into(),
        };
        assert_eq!(load.to_string(), "NVIDIA's libcuda.so not found (set VF_REAL_LIBCUDA)");
    }

    /// The external-memory descriptor layouts equal the C sizes and offsets recorded from the
    /// 12.9.2 `cuda.h` of this repository by compiling the header once (`sizeof` and `offsetof`,
    /// 2026-12-05): the handle descriptor 104 bytes with the union at 8 and `size` at 24, the
    /// buffer descriptor 88 bytes with `size` at 8.
    #[test]
    fn external_memory_layouts_match_the_recorded_header_sizes() {
        assert_eq!(size_of::<ExternalMemoryHandleDesc>(), 104);
        assert_eq!(size_of::<ExternalMemoryBufferDesc>(), 88);
        assert_eq!(size_of::<ExternalMemoryHandle>(), 16);
        assert_eq!(std::mem::offset_of!(ExternalMemoryHandleDesc, handle), 8);
        assert_eq!(std::mem::offset_of!(ExternalMemoryHandleDesc, size), 24);
        assert_eq!(std::mem::offset_of!(ExternalMemoryHandleDesc, flags), 32);
        assert_eq!(std::mem::offset_of!(ExternalMemoryBufferDesc, size), 8);
        assert_eq!(std::mem::offset_of!(ExternalMemoryBufferDesc, flags), 16);
        assert_eq!(size_of::<Uuid>(), 16);
    }

    /// `library_path` answers `VF_REAL_LIBCUDA` when it is set, whatever it names (no existence
    /// check: the caller's word decides, as the proxy's does).
    #[test]
    fn library_path_takes_the_environment_override() {
        // SAFETY: single-threaded test process state; no other test of this crate reads the
        // variable (the GPU tests, gated off here, run in their own machine session).
        unsafe {
            std::env::set_var("VF_REAL_LIBCUDA", "/some/where/libcuda.so.1");
        }
        let path = library_path();
        // SAFETY: restoring the state this test changed.
        unsafe {
            std::env::remove_var("VF_REAL_LIBCUDA");
        }
        assert_eq!(
            path.and_then(|p| p.into_string().ok()).as_deref(),
            Some("/some/where/libcuda.so.1")
        );
    }
}
