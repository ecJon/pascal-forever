//! In-proxy per-kernel differential verifier on Pascal (`sm_61`, `VF_VERIFY_SASS`).
//!
//! When enabled (`VF_VERIFY_SASS=1` or `VF_VERIFY_SASS=fail`), every SASS-routed kernel launch
//! (`Outcome::Hybrid` or `Outcome::Translated` on `sm_61`) is checked against an on-demand lifted
//! PTX twin compiled from the same original `sm_75` image:
//! 1. Synchronise the context and snapshot every device allocation directly referenced by an
//!    8-byte-aligned pointer in the kernel's launch parameters (bare pointers or pointers inside
//!    by-value parameter structs).
//! 2. Execute the program's SASS launch on its stream, synchronise, and read back the allocations.
//! 3. Restore any allocation modified by SASS back to its pre-launch snapshot and replay the exact
//!    same launch on the lifted PTX twin, synchronise, and read back.
//! 4. Compare every snapshotted allocation byte-for-byte.
//!    - On match: GPU memory already equals the SASS result; count verified OK.
//!    - On mismatch: restore live GPU memory to the SASS output (so verification never alters live
//!      program state), report kernel name, launch ordinal, parameter index, byte offset, and SASS
//!      vs lift bytes loudly at level 1, and in `VF_VERIFY_SASS=fail` return `CUDA_ERROR_INVALID_PTX`
//!      (218).
//!
//! Honest scope limits: launches that cannot be safely snapshotted or replayed (stream graph
//! capture, unliftable kernel, direct module device-global reference, host/managed pointer,
//! missing parameter buffer, no direct device pointer, or allocations exceeding the snapshot cap)
//! are reported as skipped with the exact reason rather than claimed verified.

use std::collections::{HashMap, HashSet};
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use crate::{REALS, idx, log};

type CUresult = c_int;
const CUDA_SUCCESS: CUresult = 0;
const CUDA_ERROR_INVALID_PTX: CUresult = 218;

const CU_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: c_int = 2;
const CU_POINTER_ATTRIBUTE_IS_MANAGED: c_int = 8;
const CU_MEMORYTYPE_HOST: u32 = 1;
const CU_MEMORYTYPE_DEVICE: u32 = 2;

const CU_LAUNCH_PARAM_END: usize = 0;
const CU_LAUNCH_PARAM_BUFFER_POINTER: usize = 1;
const CU_LAUNCH_PARAM_BUFFER_SIZE: usize = 2;

const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

/// Maximum combined device-allocation bytes snapshotted for a single verified launch (128 MiB).
const MAX_SNAPSHOT_BYTES: usize = 128 * 1024 * 1024;
/// Minimum integer value considered as a potential 64-bit CUDA device pointer.
const MIN_CANDIDATE_PTR: u64 = 0x10000;
/// Cap on distinct skip-reason buckets and per-kernel mismatch sets kept for exit summary.
const MAX_SUMMARY_BUCKETS: usize = 64;

/// Active mode of `VF_VERIFY_SASS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    Off,
    /// Report every mismatch loudly at level 1, restore live SASS state, and continue.
    Report,
    /// Report mismatch loudly at level 1, restore live SASS state, and fail launch with error 218.
    Fail,
}

impl VerifyMode {
    #[inline]
    pub fn is_active(self) -> bool {
        !matches!(self, VerifyMode::Off)
    }
}

/// Parse and resolve `VF_VERIFY_SASS` against the active policy.
pub(crate) fn parse_verify_sass(
    raw: Option<&str>,
    device_sm: u32,
    translate: vf_adapt::Translate,
    safe: bool,
) -> (VerifyMode, Option<String>) {
    let Some(val) = raw else {
        return (VerifyMode::Off, None);
    };
    let mode = match val {
        "" | "0" => return (VerifyMode::Off, None),
        "1" => VerifyMode::Report,
        "fail" => VerifyMode::Fail,
        other => {
            return (
                VerifyMode::Off,
                Some(format!(
                    "warning: ignoring unrecognised VF_VERIFY_SASS={other:?} (accepted: 0, 1, fail)"
                )),
            );
        }
    };
    if device_sm != 61 {
        return (
            VerifyMode::Off,
            Some(format!(
                "VF_VERIFY_SASS={val} ignored on sm_{device_sm} (applies only to sm_61)"
            )),
        );
    }
    if safe {
        return (
            VerifyMode::Off,
            Some(format!(
                "VF_VERIFY_SASS={val} has no effect with VF_SAFE=1 (sm_61 uses pure lift; no SASS kernels run)"
            )),
        );
    }
    match translate {
        vf_adapt::Translate::Lift => (
            VerifyMode::Off,
            Some(format!(
                "VF_VERIFY_SASS={val} has no effect with VF_TRANSLATE=lift (no SASS kernels run)"
            )),
        ),
        vf_adapt::Translate::Never => (
            VerifyMode::Off,
            Some(format!(
                "VF_VERIFY_SASS={val} has no effect with VF_TRANSLATE=0 (no SASS kernels run)"
            )),
        ),
        vf_adapt::Translate::WithoutPtx
        | vf_adapt::Translate::First
        | vf_adapt::Translate::Force
        | vf_adapt::Translate::Sass => (
            mode,
            Some(format!(
                "VF_VERIFY_SASS={val} active on sm_61: comparing SASS kernel launches bit-for-bit against \
                 on-demand lifted PTX twins ({})",
                if mode == VerifyMode::Fail {
                    "fail-fast with error 218 on mismatch"
                } else {
                    "report mismatches and preserve live SASS output"
                }
            )),
        ),
    }
}

#[inline]
pub fn enabled() -> bool {
    crate::config().verify_sass.is_active()
}

// ---- state & lifetime tracking -------------------------------------------------------------------

struct OwnerSource {
    id: u64,
    from_sm: u32,
    original: Arc<Vec<u8>>,
}

#[derive(Clone)]
struct SassHandleMeta {
    owner: usize,
    owner_id: u64,
    name: String,
}

#[derive(Clone)]
enum TwinEntry {
    Ready {
        twin_module: usize,
        twin_func: usize,
        params: Vec<(u32, u32)>,
        uses_const3: bool,
    },
    Skipped(String),
}

#[derive(Default)]
struct VerifyStats {
    launch_seq: u64,
    verified_ok: u64,
    mismatches: u64,
    mismatch_kernels: HashSet<String>,
    skipped: u64,
    skip_reasons: HashMap<String, u64>,
    skip_logged: HashSet<(String, String)>,
}

type TwinKey = (u64, usize, String);

struct ResolvedTwin {
    twin_func: usize,
    params: Vec<(u32, u32)>,
    uses_const3: bool,
}

static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);
static OWNERS: LazyLock<Mutex<HashMap<usize, OwnerSource>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static DERIVED: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static SASS_HANDLES: LazyLock<Mutex<HashMap<usize, SassHandleMeta>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
/// Cached lifted twins keyed by `(owner_id, ctx_handle, kernel_name)`.
static TWINS: LazyLock<Mutex<HashMap<TwinKey, TwinEntry>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static STATS: LazyLock<Mutex<VerifyStats>> = LazyLock::new(|| Mutex::new(VerifyStats::default()));
/// Serialises snapshot -> SASS launch -> restore -> lift twin -> restore across host threads.
static EXEC_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// Register the original machine-code bytes of a loaded `CUmodule` or `CUlibrary` whose kernels
/// may run via SASS on `sm_61`.
pub fn register_owner(owner: usize, original: Arc<Vec<u8>>, from_sm: u32) {
    if !enabled() || owner == 0 {
        return;
    }
    let id = NEXT_OWNER_ID.fetch_add(1, Relaxed);
    let old = OWNERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(owner, OwnerSource { id, from_sm, original });
    if let Some(prev) = old {
        cleanup_owner_id(prev.id, false);
    }
}

/// Record that `derived_module` (from `cuLibraryGetModule`) belongs to `library`.
pub fn share_module(derived_module: usize, library: usize) {
    if !enabled() || derived_module == 0 || library == 0 || derived_module == library {
        return;
    }
    let is_tracked = OWNERS.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&library);
    if is_tracked {
        DERIVED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(derived_module, library);
    }
}

/// Record that `handle` (`CUfunction` or `CUkernel`) was resolved from `owner` on the SASS route.
pub fn register_sass_handle(handle: usize, owner: usize, name: &str) {
    if !enabled() || handle == 0 || owner == 0 {
        return;
    }
    let primary = DERIVED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&owner)
        .copied()
        .unwrap_or(owner);
    let owner_id = {
        let owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(src) = owners.get(&primary) else {
            return;
        };
        src.id
    };
    SASS_HANDLES.lock().unwrap_or_else(|e| e.into_inner()).insert(
        handle,
        SassHandleMeta {
            owner: primary,
            owner_id,
            name: name.to_string(),
        },
    );
}

/// Propagate SASS verification tracking from `kernel` (`CUkernel`) to `function` (`CUfunction`).
pub fn alias_handle(function: usize, kernel: usize) {
    if !enabled() || function == 0 || kernel == 0 || function == kernel {
        return;
    }
    let mut map = SASS_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(meta) = map.get(&kernel).cloned() {
        map.insert(function, meta);
    }
}

/// Unload cached lifted twin modules for `owner` after `cuModuleUnload` / `cuLibraryUnload` succeeds.
pub fn unload_owner(owner: usize) {
    if !enabled() || owner == 0 {
        return;
    }
    DERIVED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&m, &mut lib| m != owner && lib != owner);
    let removed = OWNERS.lock().unwrap_or_else(|e| e.into_inner()).remove(&owner);
    if let Some(src) = removed {
        cleanup_owner_id(src.id, true);
    }
}

/// Drop verification metadata for `owner` whose context was already destroyed (no driver unload).
pub fn drop_owner(owner: usize) {
    if !enabled() || owner == 0 {
        return;
    }
    DERIVED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&m, &mut lib| m != owner && lib != owner);
    let removed = OWNERS.lock().unwrap_or_else(|e| e.into_inner()).remove(&owner);
    if let Some(src) = removed {
        cleanup_owner_id(src.id, false);
    }
}

/// Drop cached twin modules belonging to a destroyed CUDA context without calling `cuModuleUnload`.
pub fn context_gone(ctx: usize) {
    if !enabled() || ctx == 0 {
        return;
    }
    TWINS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(_, c, _), _| c != ctx);
}

fn cleanup_owner_id(owner_id: u64, unload_modules: bool) {
    SASS_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|_, meta| meta.owner_id != owner_id);
    let mut to_unload: Vec<(usize, usize)> = Vec::new();
    {
        let mut twins = TWINS.lock().unwrap_or_else(|e| e.into_inner());
        twins.retain(|&(oid, ctx, _), entry| {
            if oid == owner_id {
                if unload_modules && let TwinEntry::Ready { twin_module, .. } = entry {
                    to_unload.push((ctx, *twin_module));
                }
                false
            } else {
                true
            }
        });
    }
    if unload_modules && !to_unload.is_empty() {
        let cur_ctx = crate::contexts::current_context().unwrap_or(0);
        let unload = real_mod_unload();
        for (ctx, m) in to_unload {
            if m != 0 && (ctx == 0 || ctx == cur_ctx) {
                unsafe { unload(m as *mut c_void) };
            }
        }
    }
}

// ---- real driver call helpers --------------------------------------------------------------------

fn real_stream_is_capturing() -> unsafe extern "C" fn(*mut c_void, *mut c_int) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuStreamIsCapturing].load(Relaxed)) }
}

fn real_ctx_sync() -> unsafe extern "C" fn() -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuCtxSynchronize].load(Relaxed)) }
}

fn real_stream_sync() -> unsafe extern "C" fn(*mut c_void) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuStreamSynchronize].load(Relaxed)) }
}

fn real_ptr_get_attr() -> unsafe extern "C" fn(*mut c_void, c_int, u64) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuPointerGetAttribute].load(Relaxed)) }
}

fn real_mem_get_range() -> unsafe extern "C" fn(*mut u64, *mut usize, u64) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuMemGetAddressRange_v2].load(Relaxed)) }
}

fn real_memcpy_dtoh() -> unsafe extern "C" fn(*mut c_void, u64, usize) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuMemcpyDtoH_v2].load(Relaxed)) }
}

fn real_memcpy_htod() -> unsafe extern "C" fn(u64, *const c_void, usize) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuMemcpyHtoD_v2].load(Relaxed)) }
}

fn real_mod_load_ex()
-> unsafe extern "C" fn(*mut *mut c_void, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuModuleLoadDataEx].load(Relaxed)) }
}

fn real_mod_get_fn() -> unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuModuleGetFunction].load(Relaxed)) }
}

fn real_mod_unload() -> unsafe extern "C" fn(*mut c_void) -> CUresult {
    unsafe { std::mem::transmute(REALS[idx::cuModuleUnload].load(Relaxed)) }
}

// ---- pure buffer/parameter helpers (unit-tested on host) -----------------------------------------

/// Reference from a kernel launch parameter (or a field inside a by-value struct parameter) to a
/// device allocation `[base, base + size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ParamRef {
    pub param_idx: usize,
    pub sub_offset: usize,
    pub param_size: usize,
    pub ptr_offset: usize,
}

impl ParamRef {
    pub(crate) fn label(&self) -> String {
        if self.param_size > 8 {
            format!("param #{}[+0x{:x}]", self.param_idx, self.sub_offset)
        } else {
            format!("param #{}", self.param_idx)
        }
    }
}

/// First mismatch found when comparing SASS and lifted twin snapshots of one device allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferDiff {
    pub first_offset: usize,
    pub diff_bytes: usize,
    pub sass_byte: u8,
    pub lift_byte: u8,
    pub word_offset: Option<usize>,
    pub sass_word: Option<u32>,
    pub lift_word: Option<u32>,
}

/// Compare two equally sized byte buffers bit-for-bit, returning `None` if identical or detailed
/// first-difference metadata if any byte differs.
pub(crate) fn diff_buffers(sass: &[u8], lift: &[u8]) -> Option<BufferDiff> {
    if sass == lift {
        return None;
    }
    let len = sass.len().min(lift.len());
    let mut first = None;
    let mut count = sass.len().abs_diff(lift.len());
    for i in 0..len {
        if sass[i] != lift[i] {
            if first.is_none() {
                first = Some(i);
            }
            count += 1;
        }
    }
    let first_offset = first.unwrap_or(len);
    let sass_byte = sass.get(first_offset).copied().unwrap_or(0);
    let lift_byte = lift.get(first_offset).copied().unwrap_or(0);
    let aligned = first_offset & !3;
    let (word_offset, sass_word, lift_word) = if aligned + 4 <= len {
        let sw = u32::from_le_bytes(sass[aligned..aligned + 4].try_into().unwrap());
        let lw = u32::from_le_bytes(lift[aligned..aligned + 4].try_into().unwrap());
        (Some(aligned), Some(sw), Some(lw))
    } else {
        (None, None, None)
    };
    Some(BufferDiff {
        first_offset,
        diff_bytes: count,
        sass_byte,
        lift_byte,
        word_offset,
        sass_word,
        lift_word,
    })
}

/// Select the parameter pointer referencing an allocation that best explains `diff_offset`: the
/// pointer with the largest `ptr_offset <= diff_offset` (handles sub-tensors sharing a caching
/// allocator slab), falling back to the earliest reference.
pub(crate) fn best_param_ref(refs: &[ParamRef], diff_offset: usize) -> Option<ParamRef> {
    refs.iter()
        .copied()
        .filter(|r| r.ptr_offset <= diff_offset)
        .max_by_key(|r| r.ptr_offset)
        .or_else(|| refs.first().copied())
}

/// Parse `CU_LAUNCH_PARAM_BUFFER_POINTER` and `CU_LAUNCH_PARAM_BUFFER_SIZE` from a `cuLaunchKernel`
/// `extra` tag array.
///
/// # Safety
/// `extra` must be null or a valid `CU_LAUNCH_PARAM_END`-terminated array per the CUDA Driver API.
pub(crate) unsafe fn parse_extra_buffer(extra: *mut *mut c_void) -> Option<(*const u8, usize)> {
    if extra.is_null() {
        return None;
    }
    let mut ptr: *const u8 = std::ptr::null();
    let mut size: Option<usize> = None;
    let mut i = 0usize;
    // Cap scan at 64 entries to guard against malformed inputs.
    while i < 64 {
        let tag = unsafe { *extra.add(i) } as usize;
        match tag {
            CU_LAUNCH_PARAM_END => break,
            CU_LAUNCH_PARAM_BUFFER_POINTER => {
                ptr = unsafe { *extra.add(i + 1) } as *const u8;
                i += 2;
            }
            CU_LAUNCH_PARAM_BUFFER_SIZE => {
                let sz_ptr = unsafe { *extra.add(i + 1) } as *const usize;
                if sz_ptr.is_null() {
                    return None;
                }
                size = Some(unsafe { *sz_ptr });
                i += 2;
            }
            _ => return None,
        }
    }
    let sz = size?;
    (!ptr.is_null()).then_some((ptr, sz))
}

/// Extract 8-byte-aligned 64-bit candidate values `(param_idx, sub_offset, param_size, value)` from
/// launch parameters (either `parameters` or `extra` buffer) using `.nv.info` `(offset, size)`
/// parameter descriptors.
///
/// # Safety
/// `parameters` and `extra` must follow the CUDA Driver API contract for `params`.
unsafe fn extract_candidate_ptrs(
    params: &[(u32, u32)],
    parameters: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> Result<Vec<(usize, usize, usize, u64)>, &'static str> {
    let mut out = Vec::new();
    if !parameters.is_null() {
        for (idx, &(_, size_u32)) in params.iter().enumerate() {
            let size = size_u32 as usize;
            if size < 8 {
                continue;
            }
            let p = unsafe { *parameters.add(idx) } as *const u8;
            if p.is_null() {
                return Err("null kernelParams entry");
            }
            let slice = unsafe { std::slice::from_raw_parts(p, size) };
            let mut off = 0usize;
            while off + 8 <= size {
                let val = u64::from_le_bytes(slice[off..off + 8].try_into().unwrap());
                if val >= MIN_CANDIDATE_PTR {
                    out.push((idx, off, size, val));
                }
                off += 8;
            }
        }
        return Ok(out);
    }
    if let Some((buf_ptr, buf_size)) = unsafe { parse_extra_buffer(extra) } {
        let buf = unsafe { std::slice::from_raw_parts(buf_ptr, buf_size) };
        for (idx, &(poff_u32, size_u32)) in params.iter().enumerate() {
            let poff = poff_u32 as usize;
            let size = size_u32 as usize;
            if poff + size > buf_size {
                return Err("extra parameter buffer smaller than .nv.info parameter layout");
            }
            if size < 8 {
                continue;
            }
            let slice = &buf[poff..poff + size];
            let mut off = 0usize;
            while off + 8 <= size {
                let val = u64::from_le_bytes(slice[off..off + 8].try_into().unwrap());
                if val >= MIN_CANDIDATE_PTR {
                    out.push((idx, off, size, val));
                }
                off += 8;
            }
        }
        return Ok(out);
    }
    if params.is_empty() {
        Ok(out)
    } else {
        Err("launch carries neither kernelParams nor CU_LAUNCH_PARAM_BUFFER_POINTER")
    }
}

struct AllocSnap {
    base: u64,
    size: usize,
    refs: Vec<ParamRef>,
    pre: Vec<u8>,
}

/// Pending verification state carried from `before_launch` across the real SASS launch to
/// `after_launch`.
pub struct PendingVerify {
    _guard: MutexGuard<'static, ()>,
    launch_ord: u64,
    kernel_name: String,
    twin_func: usize,
    allocs: Vec<AllocSnap>,
}

fn record_skip(kernel: &str, reason: &str) {
    let should_log = {
        let mut st = STATS.lock().unwrap_or_else(|e| e.into_inner());
        st.skipped += 1;
        if let Some(c) = st.skip_reasons.get_mut(reason) {
            *c += 1;
        } else if st.skip_reasons.len() < MAX_SUMMARY_BUCKETS {
            st.skip_reasons.insert(reason.to_string(), 1);
        }
        let key = (kernel.to_string(), reason.to_string());
        if st.skip_logged.len() < MAX_SUMMARY_BUCKETS * 4 {
            st.skip_logged.insert(key)
        } else {
            false
        }
    };
    if should_log {
        log::info(format_args!("VF_VERIFY_SASS: skipped {kernel}: {reason}"));
    }
}

/// Compile or retrieve the cached lifted PTX twin for `(owner_id, ctx, name)`.
fn get_or_build_twin(meta: &SassHandleMeta, ctx: usize) -> Result<ResolvedTwin, String> {
    let key = (meta.owner_id, ctx, meta.name.clone());
    {
        let twins = TWINS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = twins.get(&key) {
            return match entry {
                TwinEntry::Ready {
                    twin_func,
                    params,
                    uses_const3,
                    ..
                } => Ok(ResolvedTwin {
                    twin_func: *twin_func,
                    params: params.clone(),
                    uses_const3: *uses_const3,
                }),
                TwinEntry::Skipped(why) => Err(why.clone()),
            };
        }
    }

    let (orig, from_sm) = {
        let owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(src) = owners.get(&meta.owner).filter(|s| s.id == meta.owner_id) else {
            return Err("original image no longer retained".to_string());
        };
        (Arc::clone(&src.original), src.from_sm)
    };

    let lift_policy = vf_adapt::Policy {
        device_sm: 61,
        ..crate::images::policy()
    };
    let lifted = match lift_policy.lift_one_kernel(&orig, from_sm, &meta.name) {
        Ok(l) => l,
        Err(why) => {
            let msg = format!("cannot lift twin: {why}");
            TWINS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, TwinEntry::Skipped(msg.clone()));
            return Err(msg);
        }
    };
    if lifted.uses_device_global {
        let msg = "kernel directly references a module device global".to_string();
        TWINS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, TwinEntry::Skipped(msg.clone()));
        return Err(msg);
    }

    let mut err_buf = vec![0u8; 64 * 1024];
    let mut jit_opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
    let mut jit_vals = [err_buf.as_mut_ptr() as *mut c_void, err_buf.len() as *mut c_void];
    let mut twin_mod: *mut c_void = std::ptr::null_mut();
    let load_rc = unsafe {
        real_mod_load_ex()(
            &mut twin_mod,
            lifted.ptx.as_ptr() as *const c_void,
            jit_opts.len() as c_uint,
            jit_opts.as_mut_ptr(),
            jit_vals.as_mut_ptr(),
        )
    };
    if load_rc != CUDA_SUCCESS || twin_mod.is_null() {
        let end = err_buf.iter().position(|&b| b == 0).unwrap_or(0);
        let detail = String::from_utf8_lossy(&err_buf[..end]).trim().to_string();
        let msg = if detail.is_empty() {
            format!("driver refused lifted twin PTX (error {load_rc})")
        } else {
            format!("driver refused lifted twin PTX (error {load_rc}: {detail})")
        };
        TWINS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, TwinEntry::Skipped(msg.clone()));
        return Err(msg);
    }

    let cname = CString::new(meta.name.as_str()).map_err(|_| "kernel name contains NUL".to_string())?;
    let mut twin_fn: *mut c_void = std::ptr::null_mut();
    let fn_rc = unsafe { real_mod_get_fn()(&mut twin_fn, twin_mod, cname.as_ptr()) };
    if fn_rc != CUDA_SUCCESS || twin_fn.is_null() {
        unsafe { real_mod_unload()(twin_mod) };
        let msg = format!("could not resolve lifted twin function (error {fn_rc})");
        TWINS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, TwinEntry::Skipped(msg.clone()));
        return Err(msg);
    }

    let twin_func = twin_fn as usize;
    let params = lifted.params;
    let uses_const3 = lifted.uses_const3;
    let mut twins = TWINS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(TwinEntry::Ready {
        twin_func: existing_fn,
        params: existing_params,
        uses_const3: existing_c3,
        ..
    }) = twins.get(&key)
    {
        // Another thread beat us: unload our duplicate module.
        let out = ResolvedTwin {
            twin_func: *existing_fn,
            params: existing_params.clone(),
            uses_const3: *existing_c3,
        };
        drop(twins);
        unsafe { real_mod_unload()(twin_mod) };
        return Ok(out);
    }
    twins.insert(
        key,
        TwinEntry::Ready {
            twin_module: twin_mod as usize,
            twin_func,
            params: params.clone(),
            uses_const3,
        },
    );
    Ok(ResolvedTwin {
        twin_func,
        params,
        uses_const3,
    })
}

/// Inspect `function` before its SASS launch, snapshot referenced device allocations, and return
/// `Some(PendingVerify)` if the launch will be differentially verified in `after_launch`.
///
/// # Safety
/// `parameters` and `extra` must be valid launch arguments for `function`.
pub unsafe fn before_launch(
    function: usize,
    stream: *mut c_void,
    parameters: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> Option<PendingVerify> {
    if !enabled() || function == 0 {
        return None;
    }
    let meta = SASS_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&function)?
        .clone();

    let guard = EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Never sync or snapshot while stream is capturing a CUDA graph.
    let mut cap_status: c_int = CU_STREAM_CAPTURE_STATUS_NONE;
    if unsafe { real_stream_is_capturing()(stream, &mut cap_status) } == CUDA_SUCCESS
        && cap_status != CU_STREAM_CAPTURE_STATUS_NONE
    {
        record_skip(&meta.name, "stream is capturing a CUDA graph");
        return None;
    }

    let ctx = crate::contexts::current_context().unwrap_or(0);
    let ResolvedTwin {
        twin_func,
        params,
        uses_const3,
    } = match get_or_build_twin(&meta, ctx) {
        Ok(v) => v,
        Err(why) => {
            record_skip(&meta.name, &why);
            return None;
        }
    };
    if uses_const3 && crate::hybrid::global_was_named(meta.owner) {
        record_skip(&meta.name, "module global was named by host (const3 coherence)");
        return None;
    }

    let candidates = match unsafe { extract_candidate_ptrs(&params, parameters, extra) } {
        Ok(c) => c,
        Err(why) => {
            record_skip(&meta.name, why);
            return None;
        }
    };

    let ptr_attr = real_ptr_get_attr();
    let get_range = real_mem_get_range();
    let mut allocs: Vec<AllocSnap> = Vec::new();
    let mut base_to_idx: HashMap<u64, usize> = HashMap::new();
    let mut total_bytes: usize = 0;

    for (param_idx, sub_offset, param_size, val) in candidates {
        let mut mem_type: u32 = 0;
        let rc = unsafe {
            ptr_attr(
                &mut mem_type as *mut u32 as *mut c_void,
                CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                val,
            )
        };
        if rc != CUDA_SUCCESS {
            // Ordinary non-pointer 64-bit scalar value.
            continue;
        }
        if mem_type == CU_MEMORYTYPE_HOST {
            record_skip(
                &meta.name,
                "parameter references host/pinned memory outside device snapshot",
            );
            return None;
        }
        let mut is_managed: u32 = 0;
        if unsafe {
            ptr_attr(
                &mut is_managed as *mut u32 as *mut c_void,
                CU_POINTER_ATTRIBUTE_IS_MANAGED,
                val,
            )
        } == CUDA_SUCCESS
            && is_managed != 0
        {
            record_skip(
                &meta.name,
                "parameter references managed memory outside device snapshot",
            );
            return None;
        }
        if mem_type != CU_MEMORYTYPE_DEVICE {
            record_skip(
                &meta.name,
                "parameter references non-device CUDA memory outside device snapshot",
            );
            return None;
        }
        let mut base: u64 = 0;
        let mut size: usize = 0;
        if unsafe { get_range(&mut base, &mut size, val) } != CUDA_SUCCESS || size == 0 || val < base {
            record_skip(&meta.name, "could not query device allocation range for pointer");
            return None;
        }
        let pref = ParamRef {
            param_idx,
            sub_offset,
            param_size,
            ptr_offset: (val - base) as usize,
        };
        if let Some(&idx) = base_to_idx.get(&base) {
            allocs[idx].refs.push(pref);
        } else {
            total_bytes = total_bytes.saturating_add(size);
            if total_bytes > MAX_SNAPSHOT_BYTES {
                record_skip(&meta.name, "snapshotted device allocations exceed 128 MiB");
                return None;
            }
            let idx = allocs.len();
            base_to_idx.insert(base, idx);
            allocs.push(AllocSnap {
                base,
                size,
                refs: vec![pref],
                pre: Vec::new(),
            });
        }
    }

    if allocs.is_empty() {
        record_skip(&meta.name, "no direct device-memory pointer found in kernel parameters");
        return None;
    }

    // Settle all prior context work before reading pre-launch snapshots.
    let sync_rc = unsafe { real_ctx_sync()() };
    if sync_rc != CUDA_SUCCESS {
        record_skip(&meta.name, "context sync before snapshot failed");
        return None;
    }

    let dtoh = real_memcpy_dtoh();
    for a in &mut allocs {
        a.pre = vec![0u8; a.size];
        let copy_rc = unsafe { dtoh(a.pre.as_mut_ptr() as *mut c_void, a.base, a.size) };
        if copy_rc != CUDA_SUCCESS {
            record_skip(&meta.name, "pre-launch DtoH snapshot failed");
            return None;
        }
    }

    let launch_ord = {
        let mut st = STATS.lock().unwrap_or_else(|e| e.into_inner());
        st.launch_seq += 1;
        st.launch_seq
    };

    Some(PendingVerify {
        _guard: guard,
        launch_ord,
        kernel_name: meta.name,
        twin_func,
        allocs,
    })
}

/// Complete differential verification after the SASS launch returns `sass_rc`.
///
/// Replays the lifted twin with `replay(twin_func)`, compares all snapshotted device allocations
/// bit-for-bit, restores the live GPU state to the SASS output whenever a mismatch occurs, and
/// returns `sass_rc` (or `CUDA_ERROR_INVALID_PTX` in `VF_VERIFY_SASS=fail` on mismatch).
///
/// # Safety
/// `replay` must invoke the real CUDA launch API with the same arguments as the SASS launch.
pub unsafe fn after_launch(
    pending: PendingVerify,
    sass_rc: CUresult,
    stream: *mut c_void,
    replay: impl FnOnce(*mut c_void) -> CUresult,
) -> CUresult {
    if sass_rc != CUDA_SUCCESS {
        return sass_rc;
    }
    let sync = real_stream_sync();
    let sass_sync = unsafe { sync(stream) };
    if sass_sync != CUDA_SUCCESS {
        log::warn(format_args!(
            "VF_VERIFY_SASS: launch #{} of {} faulted on SASS sync (error {sass_sync}); skipping twin replay",
            pending.launch_ord, pending.kernel_name
        ));
        record_skip(&pending.kernel_name, "SASS launch faulted on sync");
        return sass_rc;
    }

    let dtoh = real_memcpy_dtoh();
    let htod = real_memcpy_htod();

    let mut sass_bufs: Vec<Vec<u8>> = Vec::with_capacity(pending.allocs.len());
    for a in &pending.allocs {
        let mut buf = vec![0u8; a.size];
        let rc = unsafe { dtoh(buf.as_mut_ptr() as *mut c_void, a.base, a.size) };
        if rc != CUDA_SUCCESS {
            record_skip(&pending.kernel_name, "post-SASS DtoH readback failed");
            return sass_rc;
        }
        sass_bufs.push(buf);
    }

    // Restore only allocations modified by SASS back to pre-launch state before replaying twin.
    for (a, sass_buf) in pending.allocs.iter().zip(&sass_bufs) {
        if *sass_buf != a.pre {
            let rc = unsafe { htod(a.base, a.pre.as_ptr() as *const c_void, a.size) };
            if rc != CUDA_SUCCESS {
                // Best-effort restore SASS output before bailing out.
                let _ = unsafe { htod(a.base, sass_buf.as_ptr() as *const c_void, a.size) };
                record_skip(&pending.kernel_name, "pre-replay HtoD restore failed");
                return sass_rc;
            }
        }
    }

    let twin_rc = replay(pending.twin_func as *mut c_void);
    let twin_sync = if twin_rc == CUDA_SUCCESS {
        unsafe { sync(stream) }
    } else {
        twin_rc
    };
    if twin_rc != CUDA_SUCCESS || twin_sync != CUDA_SUCCESS {
        // Restore SASS live outputs so verification never perturbs live state.
        for (a, sass_buf) in pending.allocs.iter().zip(&sass_bufs) {
            let _ = unsafe { htod(a.base, sass_buf.as_ptr() as *const c_void, a.size) };
        }
        log::warn(format_args!(
            "VF_VERIFY_SASS: lifted twin launch #{} of {} failed (launch={twin_rc}, sync={twin_sync}); \
             live SASS output restored",
            pending.launch_ord, pending.kernel_name
        ));
        record_skip(&pending.kernel_name, "lifted twin launch or sync failed");
        return sass_rc;
    }

    let mut lift_bufs: Vec<Vec<u8>> = Vec::with_capacity(pending.allocs.len());
    for a in &pending.allocs {
        let mut buf = vec![0u8; a.size];
        let rc = unsafe { dtoh(buf.as_mut_ptr() as *mut c_void, a.base, a.size) };
        if rc != CUDA_SUCCESS {
            for (al, sb) in pending.allocs.iter().zip(&sass_bufs) {
                let _ = unsafe { htod(al.base, sb.as_ptr() as *const c_void, al.size) };
            }
            record_skip(&pending.kernel_name, "post-twin DtoH readback failed");
            return sass_rc;
        }
        lift_bufs.push(buf);
    }

    let mut any_mismatch = false;
    for ((a, sass_buf), lift_buf) in pending.allocs.iter().zip(&sass_bufs).zip(&lift_bufs) {
        if let Some(diff) = diff_buffers(sass_buf, lift_buf) {
            any_mismatch = true;
            // Restore live GPU memory back to SASS result so verification never changes live output.
            let _ = unsafe { htod(a.base, sass_buf.as_ptr() as *const c_void, a.size) };
            let param_desc = match best_param_ref(&a.refs, diff.first_offset) {
                Some(r) if diff.first_offset >= r.ptr_offset => {
                    format!("{} +0x{:x}", r.label(), diff.first_offset - r.ptr_offset)
                }
                Some(r) => format!("{} (alloc +0x{:x})", r.label(), diff.first_offset),
                None => format!("alloc +0x{:x}", diff.first_offset),
            };
            let detail = match (diff.word_offset, diff.sass_word, diff.lift_word) {
                (Some(woff), Some(sw), Some(lw)) => format!(
                    "byte +0x{:x} sass=0x{:02x} lift=0x{:02x}; u32 at +0x{:x} sass=0x{:08x} ({}) lift=0x{:08x} ({})",
                    diff.first_offset,
                    diff.sass_byte,
                    diff.lift_byte,
                    woff,
                    sw,
                    f32::from_bits(sw),
                    lw,
                    f32::from_bits(lw)
                ),
                _ => format!(
                    "byte +0x{:x} sass=0x{:02x} lift=0x{:02x}",
                    diff.first_offset, diff.sass_byte, diff.lift_byte
                ),
            };
            log::warn(format_args!(
                "VF_VERIFY_SASS MISMATCH: launch #{} of {} ({param_desc}, alloc 0x{:x}, {} of {} bytes differ): {detail}",
                pending.launch_ord, pending.kernel_name, a.base, diff.diff_bytes, a.size
            ));
        }
    }

    let total_bytes: usize = pending.allocs.iter().map(|a| a.size).sum();
    if any_mismatch {
        let mut st = STATS.lock().unwrap_or_else(|e| e.into_inner());
        st.mismatches += 1;
        if st.mismatch_kernels.len() < MAX_SUMMARY_BUCKETS {
            st.mismatch_kernels.insert(pending.kernel_name.clone());
        }
        drop(st);
        if crate::config().verify_sass == VerifyMode::Fail {
            return CUDA_ERROR_INVALID_PTX;
        }
    } else {
        STATS.lock().unwrap_or_else(|e| e.into_inner()).verified_ok += 1;
        log::info(format_args!(
            "VF_VERIFY_SASS: launch #{} of {} PASS ({} alloc(s), {} bytes bit-exact)",
            pending.launch_ord,
            pending.kernel_name,
            pending.allocs.len(),
            total_bytes
        ));
    }
    sass_rc
}

/// Format the exit summary line when `VF_VERIFY_SASS` is active.
pub fn summary_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let st = STATS.lock().unwrap_or_else(|e| e.into_inner());
    Some(format_summary(
        st.verified_ok,
        st.mismatches,
        st.mismatch_kernels.len(),
        st.skipped,
        &st.skip_reasons,
    ))
}

fn format_summary(
    verified_ok: u64,
    mismatches: u64,
    mismatch_kernels: usize,
    skipped: u64,
    skip_reasons: &HashMap<String, u64>,
) -> String {
    let total_verified = verified_ok + mismatches;
    let mm = if mismatches == 0 {
        "0 mismatches".to_string()
    } else {
        format!("{mismatches} mismatches across {mismatch_kernels} kernel(s)")
    };
    let mut line = format!("verify_sass (sm_61): {total_verified} verified ({mm}), {skipped} skipped");
    if skipped > 0 && !skip_reasons.is_empty() {
        let mut reasons: Vec<(&String, &u64)> = skip_reasons.iter().collect();
        reasons.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let top: Vec<String> = reasons.into_iter().take(4).map(|(r, c)| format!("{r}: {c}")).collect();
        line.push_str(&format!(" ({})", top.join("; ")));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_adapt::Translate;

    #[test]
    fn parse_verify_sass_handles_modes_invalid_and_interactions() {
        // Unset / empty / 0: off, silent.
        assert_eq!(
            parse_verify_sass(None, 61, Translate::WithoutPtx, false),
            (VerifyMode::Off, None)
        );
        assert_eq!(
            parse_verify_sass(Some(""), 61, Translate::WithoutPtx, false),
            (VerifyMode::Off, None)
        );
        assert_eq!(
            parse_verify_sass(Some("0"), 61, Translate::WithoutPtx, false),
            (VerifyMode::Off, None)
        );

        // Invalid values warn and stay Off.
        for bad in ["2", "yes", "true", "abort", " 1"] {
            let (mode, msg) = parse_verify_sass(Some(bad), 61, Translate::WithoutPtx, false);
            assert_eq!(mode, VerifyMode::Off, "bad value {bad:?} must stay Off");
            assert!(
                msg.as_deref().is_some_and(|m| m.contains("ignoring unrecognised")),
                "bad value {bad:?} must warn: {msg:?}"
            );
        }

        // Valid modes on sm_61 hybrid and pure-sass routes.
        for tr in [
            Translate::WithoutPtx,
            Translate::First,
            Translate::Force,
            Translate::Sass,
        ] {
            let (m1, msg1) = parse_verify_sass(Some("1"), 61, tr, false);
            assert_eq!(m1, VerifyMode::Report);
            assert!(msg1.as_deref().is_some_and(|m| m.contains("active on sm_61")));

            let (mf, msgf) = parse_verify_sass(Some("fail"), 61, tr, false);
            assert_eq!(mf, VerifyMode::Fail);
            assert!(msgf.as_deref().is_some_and(|m| m.contains("fail-fast")));
        }

        // Ignored on Volta (sm_70).
        let (m, msg) = parse_verify_sass(Some("1"), 70, Translate::WithoutPtx, false);
        assert_eq!(m, VerifyMode::Off);
        assert!(msg.as_deref().is_some_and(|m| m.contains("ignored on sm_70")));

        // No effect under VF_SAFE=1, VF_TRANSLATE=lift, VF_TRANSLATE=0.
        let (m, msg) = parse_verify_sass(Some("1"), 61, Translate::Lift, true);
        assert_eq!(m, VerifyMode::Off);
        assert!(msg.as_deref().is_some_and(|m| m.contains("VF_SAFE=1")));

        let (m, msg) = parse_verify_sass(Some("1"), 61, Translate::Lift, false);
        assert_eq!(m, VerifyMode::Off);
        assert!(msg.as_deref().is_some_and(|m| m.contains("VF_TRANSLATE=lift")));

        let (m, msg) = parse_verify_sass(Some("1"), 61, Translate::Never, false);
        assert_eq!(m, VerifyMode::Off);
        assert!(msg.as_deref().is_some_and(|m| m.contains("VF_TRANSLATE=0")));
    }

    #[test]
    fn diff_buffers_detects_exact_single_bit_mismatch_and_word_context() {
        let mut sass = vec![0u8; 64];
        let mut lift = vec![0u8; 64];
        for i in 0..64 {
            sass[i] = (i as u8).wrapping_mul(3).wrapping_add(1);
            lift[i] = sass[i];
        }
        assert_eq!(diff_buffers(&sass, &lift), None);

        // Seed a 1-bit flip at offset 0x35 (inside 4-byte word at 0x34).
        let base_word = u32::from_le_bytes(sass[0x34..0x38].try_into().unwrap());
        sass[0x35] ^= 0x01;
        let flipped_word = u32::from_le_bytes(sass[0x34..0x38].try_into().unwrap());

        let d = diff_buffers(&sass, &lift).expect("1-bit flip must be detected");
        assert_eq!(d.first_offset, 0x35);
        assert_eq!(d.diff_bytes, 1);
        assert_eq!(d.sass_byte, lift[0x35] ^ 0x01);
        assert_eq!(d.lift_byte, lift[0x35]);
        assert_eq!(d.word_offset, Some(0x34));
        assert_eq!(d.sass_word, Some(flipped_word));
        assert_eq!(d.lift_word, Some(base_word));
    }

    #[test]
    fn best_param_ref_pinpoints_subtensor_in_shared_allocator_slab() {
        let refs = vec![
            ParamRef {
                param_idx: 0,
                sub_offset: 0,
                param_size: 24,
                ptr_offset: 0x0000,
            },
            ParamRef {
                param_idx: 0,
                sub_offset: 8,
                param_size: 24,
                ptr_offset: 0x1000,
            },
            ParamRef {
                param_idx: 0,
                sub_offset: 16,
                param_size: 24,
                ptr_offset: 0x2000,
            },
        ];
        let hit = best_param_ref(&refs, 0x1034).expect("match middle sub-tensor");
        assert_eq!(hit.sub_offset, 8);
        assert_eq!(hit.label(), "param #0[+0x8]");
        assert_eq!(0x1034 - hit.ptr_offset, 0x34);
    }

    #[test]
    fn parse_extra_buffer_reads_pointer_and_size_and_rejects_malformed() {
        let mut payload = [0u8; 32];
        let mut sz: usize = payload.len();
        let mut extra: [*mut c_void; 5] = [
            CU_LAUNCH_PARAM_BUFFER_POINTER as *mut c_void,
            payload.as_mut_ptr() as *mut c_void,
            CU_LAUNCH_PARAM_BUFFER_SIZE as *mut c_void,
            &mut sz as *mut usize as *mut c_void,
            CU_LAUNCH_PARAM_END as *mut c_void,
        ];
        let (p, s) = unsafe { parse_extra_buffer(extra.as_mut_ptr()) }.expect("valid extra buffer");
        assert_eq!(p, payload.as_ptr());
        assert_eq!(s, 32);

        // Unknown tag rejected.
        let mut bad: [*mut c_void; 2] = [99 as *mut c_void, CU_LAUNCH_PARAM_END as *mut c_void];
        assert!(unsafe { parse_extra_buffer(bad.as_mut_ptr()) }.is_none());
    }

    #[test]
    fn format_summary_lists_counts_and_top_skip_reasons() {
        let empty = HashMap::new();
        assert_eq!(
            format_summary(5, 0, 0, 0, &empty),
            "verify_sass (sm_61): 5 verified (0 mismatches), 0 skipped"
        );
        let mut skips = HashMap::new();
        skips.insert("stream is capturing a CUDA graph".to_string(), 3);
        skips.insert("cannot lift twin: bad op".to_string(), 1);
        assert_eq!(
            format_summary(4, 2, 1, 4, &skips),
            "verify_sass (sm_61): 6 verified (2 mismatches across 1 kernel(s)), 4 skipped \
             (stream is capturing a CUDA graph: 3; cannot lift twin: bad op: 1)"
        );
    }
}
