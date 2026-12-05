//! The cross-GPU copy behind the memcpy hooks ([`crate::hooks`]): a copy the program gives the
//! driver whose source and destination are device memory of two different GPUs is carried by the
//! layer's window pipeline (`vf_xgpu::copy_peer`, the dma-buf mechanism of
//! docs/pascal-peer-dma-probe.md) instead of the driver's own host-staged detour — where the
//! machine can, and the driver is left to do it where it cannot.
//!
//! The rules, in the order the hook path meets them:
//! - **Same-device copies are none of this module's business.** A candidate is only a candidate
//!   after both pointers are attributed ([`pointer_context`]) and the two contexts differ; the
//!   same-device hot path of every hooked entry is two `cuPointerGetAttribute` calls and a
//!   forward, and nothing else (its cost is measured, tests/gpu/vf_xgpu.sh). The peer entries,
//!   whose contexts are the program's own words, forward a same-context call without a single
//!   attribute read.
//! - **The gate is decided once, lazily, at the first cross-device candidate.** `VF_SAFE=1`
//!   (exactly) and `VF_XGPU_DISABLE=1` (exactly) never engage; otherwise
//!   [`vf_xgpu::supported`] decides. The decision, either way, is one line at level 1 — the only
//!   line a program that does cross-device copies sees unless it asks for more. A process that
//!   never makes a cross-device copy never reaches the gate at all, and pays for it nothing.
//! - **A copy the pipeline cannot take goes to the driver.** Every fallback forwards the whole
//!   call unchanged, which redoes the copy from the source (the pipeline never writes the
//!   source, so a forwarded retry of a half-carried copy is correct): missing prerequisites, a
//!   pointer of managed memory, a capturing stream, a device outside the pool's two, a pipeline
//!   that failed. What is said of it is said once.
//! - **The pipeline is synchronous.** Everything already queued on the program's stream is
//!   waited for before the legs run (so the copy cannot read a source a queued kernel has not
//!   written), and the copy is complete when the hook returns. An async call is thereby
//!   completed synchronously — a semantic change the caller cannot observe except in when its
//!   thread goes on, and in that a later `cuStreamSynchronize` of its stream has nothing left to
//!   wait for. The per-leg waits of the pipeline dominate its time (docs section 9.5), so the
//!   v1 that gives up the overlap of a queued copy is honest about what it costs; the queued
//!   form, with the graph nodes of a capture, is P1c's.
//!
//! Attribution reads `CU_POINTER_ATTRIBUTE_CONTEXT` for the same-device question and
//! `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL` for which card each side is on — the ordinal answers
//! without making either context current (`cuCtxSetCurrent` of the program's thread would be
//! this library reaching into state the program can observe between two of its own calls; the
//! attribute is answered for any device pointer whatever is current). Managed memory is left to
//! the driver: it migrates by rules of its own, and `CU_POINTER_ATTRIBUTE_IS_MANAGED` says which
//! pointers those are.
//!
//! NVIDIA's functions are reached through [`crate::REALS`], the addresses `init` stored, as the
//! hooks reach them — never through this library's own exports, and never through a lookup the
//! program could see. The pipeline's own driver calls run through `vf_xgpu`'s dlopen of NVIDIA's
//! library, which finds the same file this library forwards to (`VF_REAL_LIBCUDA`, else the
//! library of the loaded kernel module's version, else `libcuda.so.1` in the system
//! directories): `dlopen` of the same inode is one driver instance in the process, whatever
//! each loader called it by.

use std::ffi::{c_int, c_void};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::{COUNTS, REALS, config, idx, log};
use vf_xgpu::cuda::pointer_attribute;

pub(crate) type CUresult = c_int;
pub(crate) type CUdeviceptr = u64;
/// The stream of an async entry, or null for the synchronous ones (and for the legacy stream,
/// which cannot capture and is synchronised as it is).
pub(crate) type CUstream = *mut c_void;

pub(crate) const CUDA_SUCCESS: CUresult = 0;

/// NVIDIA's implementation of a function, as a pointer of the given type, without the count the
/// hooks' forwards make: the calls of this module are the layer's own, not the program's (and
/// `cuPointerGetAttribute`, the one it uses most, is not hooked, so the program's own calls of it
/// never pass through this library to be counted anyway).
macro_rules! nvidia {
    ($name:ident: $ty:ty) => {{
        // SAFETY: REALS holds the address of NVIDIA's function of that name, whose C prototype is
        // `$ty`, or of a stub that ignores its arguments and returns an error code.
        unsafe { std::mem::transmute::<usize, $ty>(REALS[idx::$name].load(Relaxed)) }
    }};
}

/// What the first cross-device candidate copy decided for the whole process.
enum Gate {
    /// The pipeline is engaged: cross-device copies are carried (the pool of windows is opened
    /// at the first copy that needs it).
    Engaged,
    /// Every cross-device copy goes to NVIDIA's driver; why, said once.
    Forward(String),
}

static GATE: OnceLock<Gate> = OnceLock::new();
/// The pool of windows, opened at the first carried copy and kept for the process (its devices'
/// primary contexts are retained for its life). The lock is held while a copy runs: the pipeline
/// carries one copy at a time, and the threads of a program that copies in parallel take turns
/// (`vf_xgpu::copy_peer` queues each leg on its own GPU's stream and the legs cross by event
/// edges, all inside the one lock).
static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// [`vf_xgpu::WindowPool`], carried in the [`POOL`] mutex: the raw pointers of its device
/// setups keep the pool from being `Send`/`Sync` in its own words, which is what the mutex is
/// for — the pool is only ever reached through [`pipeline`], one thread at a time, and the
/// driver calls its contexts and streams are made with are the driver's own thread-safe API.
struct Pool(vf_xgpu::WindowPool);

// SAFETY: as above: the pool is used only under POOL's lock, and the CUDA driver API is
// thread-safe about contexts and streams (`Cuda` in vf-xgpu is Send/Sync for the same reason).
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}
/// The one line about a pipeline failure (level 1; the failures after the first are said at
/// level 3 with the trace of their copy).
static PIPELINE_FAILURE_SAID: OnceLock<()> = OnceLock::new();
/// The one line about a copy that touches a device the pool's two do not cover.
static OUTSIDE_POOL_SAID: OnceLock<()> = OnceLock::new();

/// The gate's decision, made at the first cross-device candidate copy and kept. `vf doctor`
/// prints the same facts (`vf_xgpu::supported` is its check); this is where a running program
/// hears of them.
fn gate() -> &'static Gate {
    GATE.get_or_init(|| {
        if config().policy.safe {
            let gate = Gate::Forward(
                "VF_SAFE=1 hands every cross-device copy to NVIDIA's driver; the window pipeline is not used"
                    .to_string(),
            );
            say(&gate);
            return gate;
        }
        if std::env::var("VF_XGPU_DISABLE").as_deref() == Ok("1") {
            let gate = Gate::Forward("VF_XGPU_DISABLE=1 asks for the driver's copies".to_string());
            say(&gate);
            return gate;
        }
        let gate = match vf_xgpu::supported() {
            Ok(()) => Gate::Engaged,
            Err(missing) => Gate::Forward(missing.to_string()),
        };
        say(&gate);
        gate
    })
}

/// The one line in which the process hears what was decided (level 1, as the layer says the
/// things it does to the code it is given).
fn say(gate: &Gate) {
    match gate {
        Gate::Engaged => log::warn(format_args!(
            "cross-GPU copy pipeline engaged (dma-buf windows, CUDA devices 0 and 1): \
             cross-device copies of this process are carried by the layer's two-leg pipeline, \
             and complete when the call returns; same-device copies go to the driver as before"
        )),
        Gate::Forward(reason) => log::warn(format_args!(
            "cross-GPU copy pipeline not engaged ({reason}): every cross-device copy goes to \
             NVIDIA's driver"
        )),
    }
}

/// One integer attribute of a device pointer, or `None` when the driver does not answer it (the
/// pointer is not device memory of this process's driver: a host pointer, or another process's).
/// Only for the attributes whose value is an `int` (`DEVICE_ORDINAL`, `IS_MANAGED`): the driver
/// writes the value's own size, and a pointer-sized attribute would write past a four-byte slot.
fn pointer_int(attribute: i32, ptr: CUdeviceptr) -> Option<c_int> {
    type Fn = unsafe extern "C" fn(*mut c_void, c_int, CUdeviceptr) -> c_int;
    let read = nvidia!(cuPointerGetAttribute: Fn);
    let mut value: c_int = 0;
    // SAFETY: `value` is live and as wide as this attribute's value, as the C prototype requires.
    (unsafe { read((&mut value as *mut c_int).cast::<c_void>(), attribute, ptr) } == 0).then_some(value)
}

/// The context a device pointer was allocated or registered in (the raw `CUcontext` handle, an
/// eight-byte value — hence its own read, not [`pointer_int`]'s four-byte slot; compared only
/// with another such, `0` is no context).
fn pointer_context(ptr: CUdeviceptr) -> Option<usize> {
    type Fn = unsafe extern "C" fn(*mut c_void, c_int, CUdeviceptr) -> c_int;
    let read = nvidia!(cuPointerGetAttribute: Fn);
    let mut context: usize = 0;
    // SAFETY: `context` is live and CUcontext-sized (a pointer), as the value of this attribute is.
    let answered = unsafe {
        read(
            (&mut context as *mut usize).cast::<c_void>(),
            pointer_attribute::CONTEXT,
            ptr,
        )
    };
    (answered == 0 && context != 0).then_some(context)
}

/// A device ordinal of the device the pointer was allocated or registered on.
fn pointer_ordinal(ptr: CUdeviceptr) -> Option<c_int> {
    pointer_int(pointer_attribute::DEVICE_ORDINAL, ptr)
}

/// Whether the pointer is of managed memory (which migrates under the driver's own management,
/// and which the window pipeline leaves to it).
fn pointer_managed(ptr: CUdeviceptr) -> Option<bool> {
    pointer_int(pointer_attribute::IS_MANAGED, ptr).map(|value| value != 0)
}

/// Whether the stream is taking part in a capture (actively, or in a sequence that was
/// invalidated): a copy of such a stream has to become a graph node, which only the driver's own
/// path does (the pipeline has no node to offer it; composition is P1c's). The status values are
/// the `CUstreamCaptureStatus` values of the CUDA 12.9.2 header this repository carries: 0 not
/// capturing, 1 capturing, 2 part of a sequence that had an error.
fn capturing(stream: CUstream) -> bool {
    if stream.is_null() {
        return false; // the legacy stream cannot capture
    }
    type Fn = unsafe extern "C" fn(CUstream, *mut c_int, *mut u64, *mut c_void, *mut c_void, *mut usize) -> c_int;
    let ask = nvidia!(cuStreamGetCaptureInfo_v2: Fn);
    let mut status: c_int = 0;
    // SAFETY: `status` is live for the call; the outputs the answer does not need are null,
    // which the driver takes.
    let answered = unsafe {
        ask(
            stream,
            &mut status,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0;
    answered && status != 0
}

/// Waits until the stream's queued work is done (the barrier that keeps the pipeline from
/// reading a source a queued kernel has not written yet).
fn stream_sync(stream: CUstream) -> bool {
    type Fn = unsafe extern "C" fn(CUstream) -> c_int;
    let sync = nvidia!(cuStreamSynchronize: Fn);
    // SAFETY: the stream is the one the program handed the hook, and NVIDIA's function takes it.
    let answered = unsafe { sync(stream) };
    answered == 0
}

/// The pipeline: `bytes` from `src` to `dst` through the pool. An error carries its words (the
/// once-line names it).
fn pipeline(
    src: usize,
    dst: usize,
    src_ptr: CUdeviceptr,
    dst_ptr: CUdeviceptr,
    bytes: u64,
) -> Result<vf_xgpu::Stats, String> {
    let Ok(mut pool) = POOL.lock() else {
        return Err("the pool's lock did not come back (a copy failed while it was held)".to_string());
    };
    if pool.is_none() {
        let cuda = vf_xgpu::Cuda::open().map_err(|e| e.to_string())?;
        *pool = Some(Pool(
            vf_xgpu::WindowPool::open(cuda, [0, 1]).map_err(|e| e.to_string())?,
        ));
    }
    vf_xgpu::copy_peer(
        src,
        dst,
        src_ptr,
        dst_ptr,
        bytes,
        &mut pool.as_mut().expect("opened above").0,
    )
    .map_err(|e| e.to_string())
}

/// What became of a call the hook asked this module about.
enum Verdict {
    /// The pipeline carried it; the hook answers success (the copy is complete).
    Carried(vf_xgpu::Stats),
    /// The hook forwards the call to NVIDIA, which redoes the whole copy; why, for the trace.
    Forward(&'static str),
}

/// The trace of one hooked memcpy call, when `VF_TRACE_MEMCPY=1` asks for it: the entry, its
/// pointers and size, and what became of it. Off, the cost of this module's trace is one false
/// read of a `bool` in `Config`.
fn traced(entry: &str, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, verdict: &Verdict) {
    if !config().trace_memcpy {
        return;
    }
    let became = match verdict {
        Verdict::Forward(why) => format!("forwarded ({why})"),
        Verdict::Carried(stats) => format!(
            "cross-GPU pipeline carried, {} bytes in {} chunks, {:.3} ms",
            stats.bytes,
            stats.chunks,
            stats.elapsed.as_secs_f64() * 1e3,
        ),
    };
    log::line(
        0,
        format_args!("trace {entry}: dst=0x{dst:016x} src=0x{src:016x} bytes={bytes} -> {became}"),
    );
}

/// The common path of the hooked entries, reached when a call is a cross-device candidate: its
/// pointers are device memory of two different contexts. Answers [`Verdict::Carried`] where the
/// pipeline carried the copy, and [`Verdict::Forward`] with the reason everywhere else.
fn candidate(src_ptr: CUdeviceptr, dst_ptr: CUdeviceptr, bytes: usize, stream: CUstream) -> Verdict {
    let (Some(src_ordinal), Some(dst_ordinal)) = (pointer_ordinal(src_ptr), pointer_ordinal(dst_ptr)) else {
        return Verdict::Forward("a pointer has no device ordinal");
    };
    if src_ordinal == dst_ordinal {
        // One card, two contexts: the driver's own carry within the card is the right one, and
        // faster than anything through a window.
        return Verdict::Forward("same device");
    }
    let (src, dst) = (src_ordinal as usize, dst_ordinal as usize);
    if !matches!(src, 0 | 1) || !matches!(dst, 0 | 1) {
        if OUTSIDE_POOL_SAID.set(()).is_ok() {
            log::warn(format_args!(
                "the cross-GPU copy pipeline carries the copies of CUDA devices 0 and 1 only: \
                 the copy of {src_ordinal} -> {dst_ordinal} goes to NVIDIA's driver"
            ));
        }
        return Verdict::Forward("a device is outside the pool");
    }
    if let Gate::Forward(_) = gate() {
        return Verdict::Forward("the pipeline is not engaged");
    }
    if pointer_managed(src_ptr) == Some(true) || pointer_managed(dst_ptr) == Some(true) {
        return Verdict::Forward("managed memory");
    }
    if capturing(stream) {
        return Verdict::Forward("the stream is capturing");
    }
    // The pipeline is synchronous: the work already queued on the program's stream is waited for
    // before the legs run, so the copy cannot read a source a queued kernel is still writing,
    // and the program's later work on the stream cannot run before the copy is done (it is done
    // before this hook returns).
    if !stream.is_null() && !stream_sync(stream) {
        return Verdict::Forward("the stream does not synchronise");
    }
    match pipeline(src, dst, src_ptr, dst_ptr, bytes as u64) {
        Ok(stats) => Verdict::Carried(stats),
        Err(error) => {
            if PIPELINE_FAILURE_SAID.set(()).is_ok() {
                log::warn(format_args!(
                    "the cross-GPU copy pipeline failed ({error}): this copy goes to NVIDIA's \
                     driver, which redoes the whole of it (the pipeline never writes the source)"
                ));
            } else {
                log::trace(format_args!("the cross-GPU copy pipeline failed again ({error})"));
            }
            Verdict::Forward("the pipeline failed")
        }
    }
}

/// The entry the plain memcpy hooks (`cuMemcpyAsync` and its variants) come to: a candidate is a
/// call whose two pointers are device memory of two different contexts, found by attribution.
/// `Some` is the result the hook answers (the copy is done); `None` forwards. `entry` is the
/// symbol's index and `name` its symbol, for the trace of the call and for the count a carried
/// call makes (a forwarded one is counted by the hook's own `real!`, as every forward of every
/// hook is).
pub(crate) fn plain(
    entry: usize,
    name: &'static str,
    dst: CUdeviceptr,
    src: CUdeviceptr,
    bytes: usize,
    stream: CUstream,
) -> Option<CUresult> {
    let verdict = if bytes == 0 {
        Verdict::Forward("empty")
    } else {
        match (pointer_context(src), pointer_context(dst)) {
            (Some(src_context), Some(dst_context)) if src_context != dst_context => candidate(src, dst, bytes, stream),
            (Some(_), Some(_)) => Verdict::Forward("same context"),
            _ => Verdict::Forward("a pointer is not device memory of this driver"),
        }
    };
    answered(entry, name, dst, src, bytes, verdict)
}

/// The arguments of a peer-entry call, as the hook received them (`cuMemcpyPeerAsync`'s C
/// prototype; the sync entries pass a null `stream`).
pub(crate) struct PeerCall {
    pub dst: CUdeviceptr,
    pub dst_context: *mut c_void,
    pub src: CUdeviceptr,
    pub src_context: *mut c_void,
    pub bytes: usize,
    pub stream: CUstream,
}

/// The entry the peer hooks come to (`cuMemcpyPeerAsync` and its variants): the two contexts are
/// the program's own words, so a same-context call is forwarded without a single attribute read.
pub(crate) fn peer(entry: usize, name: &'static str, call: &PeerCall) -> Option<CUresult> {
    let verdict = if call.bytes == 0 {
        Verdict::Forward("empty")
    } else if call.src_context == call.dst_context {
        Verdict::Forward("same context")
    } else {
        candidate(call.src, call.dst, call.bytes, call.stream)
    };
    answered(entry, name, call.dst, call.src, call.bytes, verdict)
}

/// Says the trace of the call, counts it where the pipeline carried it (a forwarded one is
/// counted by the hook's own `real!`, as every forward of every hook is), and answers the hook:
/// `Some(0)` where the copy is done, `None` where it forwards.
fn answered(
    entry: usize,
    name: &str,
    dst: CUdeviceptr,
    src: CUdeviceptr,
    bytes: usize,
    verdict: Verdict,
) -> Option<CUresult> {
    traced(name, dst, src, bytes, &verdict);
    match verdict {
        Verdict::Forward(_) => None,
        Verdict::Carried(_) => {
            if config().stats {
                COUNTS[entry].fetch_add(1, Relaxed);
            }
            Some(CUDA_SUCCESS)
        }
    }
}
