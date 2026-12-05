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
//!   pointer of managed memory, a capturing stream whose copy cannot be composed, a device
//!   outside the pool's two, a pipeline that failed. What is said of it is said once.
//! - **The pipeline is synchronous.** Everything already queued on the program's stream is
//!   waited for before the legs run (so the copy cannot read a source a queued kernel has not
//!   written), and the copy is complete when the hook returns. An async call is thereby
//!   completed synchronously — a semantic change the caller cannot observe except in when its
//!   thread goes on, and in that a later `cuStreamSynchronize` of its stream has nothing left to
//!   wait for. The per-leg waits of the pipeline dominate its time (docs section 9.5).
//! - **A copy under capture is composed into the program's graph (P1c), not run at call time.**
//!   On a capturing stream the hook queues the pipeline's two single-sided carries as the X10
//!   EXP3 fork-join — crossing on the program's own stream, landing on the pool destination's
//!   stream, joined by the pool's events, each event record/wait pair collapsing into a
//!   dependency edge of the program's graph — so the copy runs when the program launches the
//!   graph, which is what an async call under capture means. Composed only within one window
//!   (a larger captured copy goes to the driver: a chain of N windows would need N forks, which
//!   v1 does not build). The graph's window is the pool's pinned capture window — never an
//!   eager copy's, so the two can never meet in one window — pinned for the process because the
//!   graph names its memory as long as the program keeps its exec. The composition was measured
//!   on the machine: X10 EXP3 (`/tmp/pdp-e1/x10/`, THREAD_LOCAL and RELAXED) and the X11
//!   experiment (`/tmp/pdp-e1/x11/`, GLOBAL — the runtime's default — with 8/8 replays
//!   byte-exact at 5.65 GB/s against the host-staged node's 4.08). Two known boundaries, both
//!   refusing to the driver rather than risking a wrong result where they can, and named here
//!   because they are what P1c leaves: the capture windows pin to the first direction pair that
//!   used them (a capture or rewrite for the other pair goes to the driver), and the graphs of
//!   one pair share that one window — replays of two *different* graphs of the same pair in
//!   flight together would race on it (replays of one graph are the same bytes written twice,
//!   which is idempotent; the eager copies use other windows entirely).
//! - **An instantiated graph's cross-device nodes are rewritten (P1c).** At
//!   `cuGraphInstantiate` the graph is walked; each single-row device-to-device memcpy node
//!   whose two pointers are device memory of two different pool devices is replaced on a clone
//!   by the same two-node window pipeline as a composed capture carries (one window per node up
//!   to 64 MiB, a static four-node chain over the two capture windows for 64–128 MiB), with the
//!   node's upstream dependencies carried onto the first leg and its dependents re-attached
//!   after the last. Nothing rewritable: the driver instantiates the original, as it would have.
//!   A node bigger than two windows, of a shape other than a single-row copy, of managed
//!   memory, or of a pair the capture windows are not pinned to stays as the driver built it
//!   (host-staged, as today); the rest of the graph is still rewritten.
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
/// `CUDA_ERROR_INVALID_VALUE` (`cudaError_enum` of the CUDA 12.9.2 header this repository
/// carries): what a composed copy's hook answers when the composition failed with carries
/// already inside the program's capture, where forwarding would run the copy twice — the error
/// invalidates the capture sequence, the driver's own way of refusing one.
pub(crate) const CUDA_ERROR_INVALID_VALUE: CUresult = 1;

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

/// The `CUstreamCaptureStatus` values of the CUDA 12.9.2 header this repository carries
/// (`cuda.h` 2330-2332): 0 not capturing, 1 actively capturing, 2 part of a sequence that had an
/// error. Whether the capture mode (global, thread-local, relaxed) is composed is not asked: the
/// X11 experiment (`/tmp/pdp-e1/x11/`, 2026-12-06) ran the fork-join composition under GLOBAL and
/// THREAD_LOCAL and both composed (the mode restricts *other* API calls during a capture, not
/// the record/wait pairs the composition is), and RELAXED restricts less than either.
pub(crate) mod capture_status {
    pub const NONE: i32 = 0;
    pub const ACTIVE: i32 = 1;
    pub const INVALIDATED: i32 = 2;
}

/// The stream's capture status (`cuStreamGetCaptureInfo_v2`), or `None` when the driver does not
/// answer (a null stream: the legacy stream cannot capture, which is `NONE` for the caller).
fn capture_status(stream: CUstream) -> Option<c_int> {
    if stream.is_null() {
        return Some(capture_status::NONE); // the legacy stream cannot capture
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
    answered.then_some(status)
}

/// The context a stream belongs to (`cuStreamGetCtx`, the raw `CUcontext` handle), or `None`
/// when the driver does not answer. The composition's event record is made on the program's
/// capturing stream with an event of the pool's primary context, and events are context-bound
/// (the X10 record of a wrong-context event answered `CUDA_ERROR_INVALID_HANDLE` (400)), so the
/// composition is offered only to a stream of the pool's own context.
fn stream_context(stream: CUstream) -> Option<usize> {
    if stream.is_null() {
        return None;
    }
    type Fn = unsafe extern "C" fn(CUstream, *mut *mut c_void) -> c_int;
    let ask = nvidia!(cuStreamGetCtx: Fn);
    let mut context: *mut c_void = std::ptr::null_mut();
    // SAFETY: `context` is live for the call.
    let answered = unsafe { ask(stream, &mut context) } == 0;
    (answered && !context.is_null()).then_some(context as usize)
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

/// The pool, opened at the first use, for the duration of `f` (the lock is held: the pipeline
/// carries one copy at a time, and the threads of a program that copies in parallel take turns).
/// An error carries its words (the once-line names it).
fn with_pool<T>(f: impl FnOnce(&mut vf_xgpu::WindowPool) -> Result<T, String>) -> Result<T, String> {
    let Ok(mut pool) = POOL.lock() else {
        return Err("the pool's lock did not come back (a copy failed while it was held)".to_string());
    };
    if pool.is_none() {
        let cuda = vf_xgpu::Cuda::open().map_err(|e| e.to_string())?;
        *pool = Some(Pool(
            vf_xgpu::WindowPool::open(cuda, [0, 1]).map_err(|e| e.to_string())?,
        ));
    }
    f(&mut pool.as_mut().expect("opened above").0)
}

/// The eager pipeline: `bytes` from `src` to `dst` through the pool.
fn pipeline(
    src: usize,
    dst: usize,
    src_ptr: CUdeviceptr,
    dst_ptr: CUdeviceptr,
    bytes: u64,
) -> Result<vf_xgpu::Stats, String> {
    with_pool(|pool| vf_xgpu::copy_peer(src, dst, src_ptr, dst_ptr, bytes, pool).map_err(|e| e.to_string()))
}

/// The once-lines of the capture path (P1c): the engagement line, the single-window boundary,
/// the context gate, and the composition failure that leaves a capture invalidated.
static CAPTURE_ENGAGED_SAID: OnceLock<()> = OnceLock::new();
static CAPTURE_LARGE_SAID: OnceLock<usize> = OnceLock::new();
static CAPTURE_CONTEXT_SAID: OnceLock<()> = OnceLock::new();
static CAPTURE_MIDWAY_SAID: OnceLock<()> = OnceLock::new();

/// A copy on a capturing stream (P1c): the copy cannot be run at call time — a stream under
/// capture takes no synchronisation, and the call has to become part of the program's graph — so
/// the pipeline's two carries are queued into the capture as the X10 EXP3 fork-join, and the
/// copy runs when the program launches its graph. The gates: within one window, gate engaged,
/// the stream and both pointers in the pool's own primary contexts (events are context-bound).
/// Answers [`Verdict::Composed`] where the composition is in the graph, [`Verdict::Error`] where
/// it failed with carries already queued (the call must then refuse, not forward: forwarding
/// would run the copy twice), and [`Verdict::Forward`] everywhere the driver can still take the
/// whole call as it would have.
/// What [`captured`]'s work under the pool lock decided.
enum ComposeOutcome {
    /// The composition is in the program's capture; the value is the bytes composed.
    Composed(u64),
    /// Nothing was queued: the driver can still take the whole call, why, for the once-line.
    Forward(String),
    /// Carries are already in the capture; the call must refuse (a forward would run them
    /// twice), why, for the once-line.
    Midway(String),
}

fn captured(
    src: usize,
    dst: usize,
    src_ptr: CUdeviceptr,
    dst_ptr: CUdeviceptr,
    bytes: usize,
    stream: CUstream,
) -> Verdict {
    if bytes as u64 > vf_xgpu::DEFAULT_WINDOW_BYTES as u64 {
        if CAPTURE_LARGE_SAID.set(bytes).is_ok() {
            log::warn(format_args!(
                "a captured cross-device copy of {bytes} bytes is larger than one window ({}): \
                 the capture composition is one window per graph node, so this copy goes to \
                 NVIDIA's driver, whose graph node host-stages it",
                vf_xgpu::DEFAULT_WINDOW_BYTES
            ));
        }
        return Verdict::Forward("a captured copy larger than one window");
    }
    let outcome = with_pool(|pool| {
        // Events are context-bound and each record is made on a stream of the event's own
        // context: both pointers must be the pool's primary contexts' memory, and the capturing
        // stream must belong to one of them (either side composes: the source's own is the X10
        // EXP3 shape re-proven by X11, the destination's own is X12's; `/tmp/pdp-e1/`,
        // 2026-12-06).
        let src_context = pool.device(src).map_err(|e| e.to_string())?.context.as_raw() as usize;
        let dst_context = pool.device(dst).map_err(|e| e.to_string())?.context.as_raw() as usize;
        let (src_seen, dst_seen, stream_seen) = (
            pointer_context(src_ptr),
            pointer_context(dst_ptr),
            stream_context(stream),
        );
        let stream_side = match stream_seen {
            Some(ctx) if ctx == src_context => Some(src),
            Some(ctx) if ctx == dst_context => Some(dst),
            _ => None,
        };
        if src_seen != Some(src_context) || dst_seen != Some(dst_context) || stream_side.is_none() {
            log::line(
                3,
                format_args!(
                    "the capture composition's context gate refused this copy: src 0x{src_ptr:016x} \
                     context {src_seen:?} against the pool's {src_context:#x}, dst 0x{dst_ptr:016x} \
                     context {dst_seen:?} against the pool's {dst_context:#x}, the stream's \
                     context {stream_seen:?}"
                ),
            );
            if CAPTURE_CONTEXT_SAID.set(()).is_ok() {
                log::warn(format_args!(
                    "a captured cross-device copy whose stream or pointers live outside the \
                     layer's primary contexts is not composed: this one goes to NVIDIA's driver, \
                     which carries it in the contexts that own them"
                ));
            }
            return Ok(ComposeOutcome::Forward(
                "the stream or a pointer is outside the layer's contexts".to_string(),
            ));
        }
        // SAFETY: the gates above: the stream is the program's live capturing stream of the pool
        // device `stream_side`'s own primary context, and both pointers the pool's primary
        // contexts' memory.
        let composed = unsafe {
            vf_xgpu::compose_capture(
                src,
                dst,
                vf_xgpu::CaptureCopy {
                    src_ptr,
                    dst_ptr,
                    bytes: bytes as u64,
                    app_stream: stream,
                    app_stream_side: stream_side.expect("checked above"),
                },
                pool,
            )
        };
        match composed {
            Ok(bytes) => Ok(ComposeOutcome::Composed(bytes)),
            Err(e) if e.started => Ok(ComposeOutcome::Midway(e.error)),
            Err(e) => Ok(ComposeOutcome::Forward(e.error)),
        }
    });
    match outcome {
        Ok(ComposeOutcome::Composed(bytes)) => {
            if CAPTURE_ENGAGED_SAID.set(()).is_ok() {
                log::warn(format_args!(
                    "cross-GPU copies under capture are composed into the program's graphs (the \
                     pipeline's two carries as a fork-join: crossing on the capturing stream, \
                     landing on the layer's, event edges between; the copy runs when the graph is \
                     launched, replays re-run it)"
                ));
            }
            Verdict::Composed(bytes)
        }
        Ok(ComposeOutcome::Midway(why)) => {
            if CAPTURE_MIDWAY_SAID.set(()).is_ok() {
                log::warn(format_args!(
                    "the composition of a captured cross-device copy failed midway ({why}): \
                     carries of it are already in the program's capture and cannot be taken \
                     back, so this call answers CUDA_ERROR_INVALID_VALUE and the capture \
                     sequence is invalidated (the driver's own refusal of a broken capture)"
                ));
            } else {
                log::trace(format_args!(
                    "the composition of a captured cross-device copy failed midway again ({why})"
                ));
            }
            Verdict::Error(CUDA_ERROR_INVALID_VALUE)
        }
        Ok(ComposeOutcome::Forward(why)) => {
            if PIPELINE_FAILURE_SAID.set(()).is_ok() {
                log::warn(format_args!(
                    "a captured cross-device copy was not composed ({why}): this copy goes to \
                     NVIDIA's driver, which redoes the whole of it"
                ));
            } else {
                log::trace(format_args!(
                    "a captured cross-device copy was not composed again ({why})"
                ));
            }
            Verdict::Forward("the composition did not start")
        }
        Err(why) => {
            if PIPELINE_FAILURE_SAID.set(()).is_ok() {
                log::warn(format_args!(
                    "a captured cross-device copy was not composed ({why}): this copy goes to \
                     NVIDIA's driver, which redoes the whole of it"
                ));
            } else {
                log::trace(format_args!(
                    "a captured cross-device copy was not composed again ({why})"
                ));
            }
            Verdict::Forward("the pool did not come")
        }
    }
}

/// What became of a call the hook asked this module about.
enum Verdict {
    /// The pipeline carried it; the hook answers success (the copy is complete).
    Carried(vf_xgpu::Stats),
    /// The composition queued it into the program's capture (P1c); the hook answers success and
    /// the copy runs when the graph is launched. The value is the bytes composed.
    Composed(u64),
    /// The hook answers the caller this `CUresult` (the capture sequence is invalidated by it).
    Error(CUresult),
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
        Verdict::Composed(bytes) => format!(
            "cross-GPU pipeline composed into the program's capture, {bytes} bytes in one window \
             (it runs when the graph is launched, and on every replay)"
        ),
        Verdict::Error(code) => format!("refused with CUresult {code} (a half-composed capture)"),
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
    // A copy on a capturing stream becomes part of the program's graph, which the composition
    // builds (P1c, the X10 EXP3 fork-join as X11 re-proved it under every capture mode); a
    // stream whose capture already failed takes nothing new, and the driver says so itself.
    match capture_status(stream) {
        Some(status) if status == capture_status::ACTIVE => {
            return captured(src, dst, src_ptr, dst_ptr, bytes, stream);
        }
        Some(capture_status::INVALIDATED) => {
            return Verdict::Forward("the stream's capture was invalidated");
        }
        // Not capturing (or the driver did not answer, which reads as not capturing): the eager
        // path, as it has always been.
        _ => {}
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
        Verdict::Error(code) => Some(code),
        Verdict::Carried(_) | Verdict::Composed(_) => {
            if config().stats {
                COUNTS[entry].fetch_add(1, Relaxed);
            }
            Some(CUDA_SUCCESS)
        }
    }
}

// ---- the graph rewrite at instantiation (P1c) ---------------------------------------------------------
//
// `cuGraphInstantiate` is asked of a graph that may carry cross-device memcpy nodes, which the
// driver executes host-staged (~4.08 GB/s, the X10 EXP1b measurement) where the window pipeline
// carries 5.5-6.6 (the eager runs). At instantiation the graph is walked, and every node that is
// a single-row device-to-device copy of two pool devices within two windows is replaced on a
// CLONE by the same two-node pipeline a composed capture carries: the crossing (source chunk into
// the capture window's peer alias, in the source's context) and the landing (the self alias into
// the destination chunk, in the destination's context). The node's upstream dependencies are
// carried onto the crossings and its dependents re-attached after the landings — edges read from
// the node's twin IN THE CLONE, so every handle the surgery names is a clone handle. The X10
// EXP2 evidence: such a two-node graph instantiates, replays byte-exact 8/8 with the source
// rewritten between launches, at the pipeline's rate (5.47 GB/s against the stream reference's
// 5.48); EXP4: no node-context provenance is checked at add time. The clone is what is
// instantiated; the original graph is left exactly as the caller gave it; a graph with nothing
// rewritable instantiates as the driver builds it — zero behavior change then.
//
// Everything here runs on the caller's thread through NVIDIA's functions ([`nvidia!`]), as the
// composition's calls run through vf-xgpu's: no hook of this library is re-entered, and the
// pool's lock is taken only once a rewritable node exists (a program that instantiates graphs
// but never copies across the cards pays for the walk's reads, and nothing else).

/// `CUgraph`, `CUgraphNode`, `CUgraphExec`: opaque driver handles (`cuda.h`: raw pointers).
type CUgraph = *mut c_void;
type CUgraphNode = *mut c_void;
type CUgraphExec = *mut c_void;

/// `CU_GRAPH_NODE_TYPE_MEMCPY` (`cuda.h` 1870, `CUgraphNodeType` of the 12.9.2 header).
const CU_GRAPH_NODE_TYPE_MEMCPY: c_int = 1;
/// `CU_MEMORYTYPE_DEVICE` (`cuda.h` 1089, `CUmemorytype` of the 12.9.2 header).
const CU_MEMORYTYPE_DEVICE: c_int = 0x02;

/// The `CUDA_MEMCPY3D` of the 12.9.2 header this repository carries (`cuda.h`,
/// `CUDA_MEMCPY3D_st`), own text (names, types and values only): the parameters of a memcpy
/// graph node, as `cuGraphMemcpyNodeGetParams` reads them and `cuGraphAddMemcpyNode` takes
/// them. The header's `src` side is five fields (X, Y, Z, LOD, then the memory type), then the
/// three pointer members `srcHost`, `srcDevice`, `srcArray` (NOT a union — one slot each), the
/// reserved slot and the two pitch fields, and the same again for `dst`; the layout is
/// recorded against the header by compiling it once (2026-12-06: `sizeof` 200, `srcDevice` at
/// 48, `dstDevice` at 136, `WidthInBytes` at 176, `Height` at 184, `Depth` at 192 — the test
/// below holds the record).
#[repr(C)]
#[derive(Clone, Copy)]
struct Memcpy3D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_memory_type: c_int,
    src_host: *const c_void,
    src_device: CUdeviceptr,
    src_array: *mut c_void,
    reserved0: *mut c_void,
    src_pitch: usize,
    src_height: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_z: usize,
    dst_lod: usize,
    dst_memory_type: c_int,
    dst_host: *mut c_void,
    dst_device: CUdeviceptr,
    dst_array: *mut c_void,
    reserved1: *mut c_void,
    dst_pitch: usize,
    dst_height: usize,
    width_in_bytes: usize,
    height: usize,
    depth: usize,
}

impl Memcpy3D {
    /// The zeroed parameters (the walk's buffer, and the surgery's template).
    fn new_zeroed() -> Self {
        Memcpy3D {
            src_x_in_bytes: 0,
            src_y: 0,
            src_z: 0,
            src_lod: 0,
            src_memory_type: 0,
            src_host: std::ptr::null(),
            src_device: 0,
            src_array: std::ptr::null_mut(),
            reserved0: std::ptr::null_mut(),
            src_pitch: 0,
            src_height: 0,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            dst_lod: 0,
            dst_memory_type: 0,
            dst_host: std::ptr::null_mut(),
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            reserved1: std::ptr::null_mut(),
            dst_pitch: 0,
            dst_height: 0,
            width_in_bytes: 0,
            height: 0,
            depth: 0,
        }
    }

    /// The single-row device-to-device shape a rewrite covers: both sides device memory, no
    /// offsets, no pitch, no LOD, `height` and `depth` of one. Anything else (a 2D or 3D-shaped
    /// copy, a pitched one, an array or host side) the driver keeps, as it built the node.
    fn is_plain_device_copy(&self) -> bool {
        self.src_memory_type == CU_MEMORYTYPE_DEVICE
            && self.dst_memory_type == CU_MEMORYTYPE_DEVICE
            && self.src_x_in_bytes == 0
            && self.src_y == 0
            && self.src_z == 0
            && self.src_lod == 0
            && self.src_pitch == 0
            && self.src_height == 0
            && self.dst_x_in_bytes == 0
            && self.dst_y == 0
            && self.dst_z == 0
            && self.dst_lod == 0
            && self.dst_pitch == 0
            && self.dst_height == 0
            && self.height == 1
            && self.depth == 1
            && self.width_in_bytes > 0
    }

    /// The source device pointer (the caller has `is_plain_device_copy`'s word that both sides
    /// are device memory, so the host and array members are the driver's nulls).
    fn src_device(&self) -> CUdeviceptr {
        self.src_device
    }

    /// As [`Memcpy3D::src_device`], for the destination.
    fn dst_device(&self) -> CUdeviceptr {
        self.dst_device
    }

    /// The parameters of a chunk carry from `from` into `to` (both device pointers as their
    /// contexts see them), one row of `bytes`, offset `offset` into both — the shape X10's
    /// `x10_add_memcpy_node` built and its EXP2 replays carried.
    fn carry(&mut self, from: CUdeviceptr, to: CUdeviceptr, offset: u64, bytes: u64) {
        *self = Memcpy3D {
            src_x_in_bytes: 0,
            src_y: 0,
            src_z: 0,
            src_lod: 0,
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device: from.wrapping_add(offset),
            src_array: std::ptr::null_mut(),
            reserved0: std::ptr::null_mut(),
            src_pitch: 0,
            src_height: 0,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            dst_lod: 0,
            dst_memory_type: CU_MEMORYTYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device: to.wrapping_add(offset),
            dst_array: std::ptr::null_mut(),
            reserved1: std::ptr::null_mut(),
            dst_pitch: 0,
            dst_height: 0,
            width_in_bytes: bytes as usize,
            height: 1,
            depth: 1,
        };
    }
}

/// One memcpy node of the input graph that a rewrite covers: the node's handle in the ORIGINAL
/// graph (its twin in the clone is found at surgery time), the copy's two UVA pointers, its
/// bytes, and the pool ordinals attribution gave.
struct RewriteNode {
    node: CUgraphNode,
    src_device: CUdeviceptr,
    dst_device: CUdeviceptr,
    bytes: u64,
    src: usize,
    dst: usize,
}

/// The once-lines of the rewrite: a node too large for two windows, and a surgery or
/// instantiation failure that hands a whole graph back to the driver.
static REWRITE_TOO_LARGE_SAID: OnceLock<u64> = OnceLock::new();
static REWRITE_FAILURE_SAID: OnceLock<()> = OnceLock::new();

/// The rewrite attempt of the instantiate hooks: `Some(CUDA_SUCCESS)` with `*exec` set to the
/// rewritten executor, and `None` wherever the driver's own instantiate must run (nothing
/// rewritable, the surgery or the clone's instantiation failed — there is no halfway answer: a
/// rewrite that cannot finish hands the graph back whole). `flags` are the caller's
/// (`cuGraphInstantiateWithFlags`'s; the legacy forms pass 0).
pub(crate) fn graph_instantiated(exec: *mut *mut c_void, graph: CUgraph, flags: u64) -> Option<CUresult> {
    match rewrite_graph(graph, flags) {
        Ok(Some(rewritten)) => {
            // SAFETY: `exec` is the instantiate hook's out-parameter, live for the call.
            unsafe { *exec = rewritten };
            Some(CUDA_SUCCESS)
        }
        Ok(None) => None,
        Err(why) => {
            if REWRITE_FAILURE_SAID.set(()).is_ok() {
                log::warn(format_args!(
                    "the rewrite of an instantiated graph's cross-device memcpy nodes failed \
                     ({why}): the graph is instantiated as the driver builds it, as it would \
                     have been without the layer (its cross-device carries host-staged)"
                ));
            } else {
                log::trace(format_args!(
                    "the rewrite of an instantiated graph's cross-device memcpy nodes failed \
                     again ({why})"
                ));
            }
            None
        }
    }
}

/// The walk and the surgery. `Ok(None)`: nothing rewritable (or the graph could not be read
/// before anything was known — the driver instantiates as before either way). `Ok(Some(exec))`:
/// the clone's executor. `Err(why)`: the clone was made and the surgery could not finish (the
/// clone is destroyed here; the original graph was never touched).
fn rewrite_graph(graph: CUgraph, flags: u64) -> Result<Option<CUgraphExec>, String> {
    type GetNodes = unsafe extern "C" fn(CUgraph, *mut CUgraphNode, *mut usize) -> c_int;
    type NodeType = unsafe extern "C" fn(CUgraphNode, *mut c_int) -> c_int;
    type NodeParams = unsafe extern "C" fn(CUgraphNode, *mut Memcpy3D) -> c_int;
    let mut count: usize = 0;
    {
        let ask = nvidia!(cuGraphGetNodes: GetNodes);
        // SAFETY: the count query takes a null node buffer, which the driver takes.
        if unsafe { ask(graph, std::ptr::null_mut(), &mut count) } != 0 {
            return Ok(None);
        }
    }
    if count == 0 {
        return Ok(None);
    }
    let mut nodes = vec![std::ptr::null_mut::<c_void>(); count];
    {
        let ask = nvidia!(cuGraphGetNodes: GetNodes);
        // SAFETY: `nodes` is live and as long as the count the first query answered.
        if unsafe { ask(graph, nodes.as_mut_ptr(), &mut count) } != 0 {
            return Ok(None);
        }
        nodes.truncate(count);
    }
    let kind_of = nvidia!(cuGraphNodeGetType: NodeType);
    let params_of = nvidia!(cuGraphMemcpyNodeGetParams: NodeParams);
    let mut planned = Vec::new();
    let mut memcpy_seen = 0usize;
    let mut left_shape = 0usize;
    let mut left_outside = 0usize;
    for &node in &nodes {
        let mut kind: c_int = 0;
        // SAFETY: `kind` is live for the call; `node` is the driver's own handle.
        if unsafe { kind_of(node, &mut kind) } != 0 || kind != CU_GRAPH_NODE_TYPE_MEMCPY {
            continue;
        }
        memcpy_seen += 1;
        let mut mp = Memcpy3D::new_zeroed();
        // SAFETY: `mp` is live and as wide as this call's struct, as the C prototype requires.
        if unsafe { params_of(node, &mut mp) } != 0 || !mp.is_plain_device_copy() {
            left_shape += 1;
            continue;
        }
        let bytes = mp.width_in_bytes as u64;
        let (Some(src), Some(dst)) = (pointer_ordinal(mp.src_device()), pointer_ordinal(mp.dst_device())) else {
            left_shape += 1;
            continue;
        };
        if src == dst {
            left_shape += 1;
            continue;
        }
        if !matches!(src, 0 | 1) || !matches!(dst, 0 | 1) {
            left_outside += 1;
            continue;
        }
        if pointer_managed(mp.src_device()) == Some(true) || pointer_managed(mp.dst_device()) == Some(true) {
            left_shape += 1;
            continue;
        }
        if vf_xgpu::capture_slots(bytes, vf_xgpu::DEFAULT_WINDOW_BYTES).is_none() {
            if REWRITE_TOO_LARGE_SAID.set(bytes).is_ok() {
                log::warn(format_args!(
                    "a cross-device memcpy node of {bytes} bytes is larger than one window \
                     ({}): the graph rewrite composes one window per node today (the \
                     two-window chain is not shipped; see `vf_xgpu::capture_slots`), so this \
                     node stays as the driver built it (its host-staged carry) while the \
                     graph's other cross-device nodes are still rewritten",
                    vf_xgpu::DEFAULT_WINDOW_BYTES
                ));
            }
            left_shape += 1;
            continue;
        }
        planned.push(RewriteNode {
            node,
            src_device: mp.src_device(),
            dst_device: mp.dst_device(),
            bytes,
            src: src as usize,
            dst: dst as usize,
        });
    }
    if planned.is_empty() {
        return Ok(None);
    }
    // The gate (and with it the pool) is asked only now that a cross-device node exists, so a
    // program that instantiates graphs but never copies across the cards never opens the pool.
    if let Gate::Forward(_) = gate() {
        return Ok(None);
    }
    // The capture windows pin to one direction pair (P1c): the nodes of the first planned pair
    // are the ones rewritten, the rest left as the driver built them (said in the summary line).
    let (src, dst) = (planned[0].src, planned[0].dst);
    let rewritten = planned.len();
    planned.retain(|n| n.src == src && n.dst == dst);
    let left_other_pair = rewritten - planned.len();
    let exec = with_pool(|pool| {
        // The capture window's two aliases (the pinned capture window; the pair was chosen
        // above, so the pin either holds or refuses with its own words, and the refusal hands
        // the whole graph to the driver). One window: every planned node is within it, and the
        // two-window chain is not shipped (see `vf_xgpu::capture_slots`).
        let window = pool.capture_window_for(dst, src, 0).map_err(|e| e.to_string())?;
        let cross_view = window.peer_alias.as_ref().expect("a built window has both aliases").ptr;
        let land_view = window.self_alias.as_ref().expect("a built window has both aliases").ptr;
        let src_context = pool.device(src).map_err(|e| e.to_string())?.context.as_raw();
        let dst_context = pool.device(dst).map_err(|e| e.to_string())?.context.as_raw();
        Surgery {
            graph,
            planned: &planned,
            src_context,
            dst_context,
            cross_view,
            land_view,
            flags,
        }
        .run()
    })?;
    log::warn(format_args!(
        "{rewritten} cross-device memcpy node(s) of the instantiated graph are rewritten to the \
         window pipeline ({memcpy_seen} memcpy nodes in the graph, {left_shape} left to the \
         driver for shape or size, {left_outside} for devices outside the pool's two, \
         {left_other_pair} for the other direction's pair; X10 EXP2's two-node shape over the \
         pool's capture windows)"
    ));
    Ok(Some(exec))
}

/// The surgery's inputs: the graph to clone, the planned nodes, the two pool contexts the legs
/// run in, the capture window's two aliases, and the instantiate flags.
struct Surgery<'a> {
    graph: CUgraph,
    planned: &'a [RewriteNode],
    src_context: *mut c_void,
    dst_context: *mut c_void,
    cross_view: u64,
    land_view: u64,
    flags: u64,
}

impl Surgery<'_> {
    /// The surgery on a fresh clone of `graph`: for each planned node, the crossing/landing
    /// pairs (one per window slot; a two-window node is the static chain of two crossings and
    /// two landings, each landing behind its own crossing), the node's upstream dependencies
    /// carried onto the crossings and its dependents re-attached after the landings — the edges
    /// read from the node's twin IN THE CLONE, so every handle named is a clone handle — and
    /// the twin destroyed. Answers the clone's executor.
    fn run(&self) -> Result<CUgraphExec, String> {
        type Clone = unsafe extern "C" fn(*mut CUgraph, CUgraph) -> c_int;
        type AddMemcpy = unsafe extern "C" fn(
            *mut CUgraphNode,
            CUgraph,
            *const CUgraphNode,
            usize,
            *const Memcpy3D,
            *mut c_void,
        ) -> c_int;
        type AddDeps =
            unsafe extern "C" fn(CUgraph, *const CUgraphNode, *const CUgraphNode, *const c_void, usize) -> c_int;
        type NodeRefs = unsafe extern "C" fn(CUgraphNode, *mut CUgraphNode, *mut usize) -> c_int;
        type FindInClone = unsafe extern "C" fn(*mut CUgraphNode, CUgraphNode, CUgraph) -> c_int;
        type DestroyNode = unsafe extern "C" fn(CUgraphNode) -> c_int;
        type Destroy = unsafe extern "C" fn(CUgraph) -> c_int;
        let (clone, add_node, add_deps, refs_of, dependent_of, find_in_clone, destroy_node, destroy) = {
            let make = nvidia!(cuGraphClone: Clone);
            let mut clone: CUgraph = std::ptr::null_mut();
            // SAFETY: `clone` is live for the call; `graph` is the driver's own handle.
            if unsafe { make(&mut clone, self.graph) } != 0 {
                return Err("the clone of the graph was refused".to_string());
            }
            (
                clone,
                nvidia!(cuGraphAddMemcpyNode: AddMemcpy),
                nvidia!(cuGraphAddDependencies_v2: AddDeps),
                nvidia!(cuGraphNodeGetDependencies: NodeRefs),
                nvidia!(cuGraphNodeGetDependentNodes: NodeRefs),
                nvidia!(cuGraphNodeFindInClone: FindInClone),
                nvidia!(cuGraphDestroyNode: DestroyNode),
                nvidia!(cuGraphDestroy: Destroy),
            )
        };
        let run = self.surgery_on(
            clone,
            add_node,
            add_deps,
            refs_of,
            dependent_of,
            find_in_clone,
            destroy_node,
        );
        if run.is_err() {
            // SAFETY: the clone is this function's own, made above.
            unsafe { destroy(clone) };
        }
        run
    }

    /// The per-node work on `clone`, with the driver functions bound by the caller of
    /// [`Surgery::run`] (so their lifetimes are one borrow).
    #[allow(clippy::too_many_arguments)]
    fn surgery_on(
        &self,
        clone: CUgraph,
        add_node: unsafe extern "C" fn(
            *mut CUgraphNode,
            CUgraph,
            *const CUgraphNode,
            usize,
            *const Memcpy3D,
            *mut c_void,
        ) -> c_int,
        add_deps: unsafe extern "C" fn(CUgraph, *const CUgraphNode, *const CUgraphNode, *const c_void, usize) -> c_int,
        refs_of: unsafe extern "C" fn(CUgraphNode, *mut CUgraphNode, *mut usize) -> c_int,
        dependent_of: unsafe extern "C" fn(CUgraphNode, *mut CUgraphNode, *mut usize) -> c_int,
        find_in_clone: unsafe extern "C" fn(*mut CUgraphNode, CUgraphNode, CUgraph) -> c_int,
        destroy_node: unsafe extern "C" fn(CUgraphNode) -> c_int,
    ) -> Result<CUgraphExec, String> {
        type Instantiate = unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> c_int;
        type Destroy = unsafe extern "C" fn(CUgraph) -> c_int;
        // The edges of a node, read from its clone-local handles, into `list`.
        let mut crossings = [std::ptr::null_mut::<c_void>(); 1];
        let mut landings = [std::ptr::null_mut::<c_void>(); 1];
        let read_refs = |refs: unsafe extern "C" fn(CUgraphNode, *mut CUgraphNode, *mut usize) -> c_int,
                         node: CUgraphNode,
                         list: &mut Vec<CUgraphNode>|
         -> Result<(), String> {
            let mut n: usize = 0;
            // SAFETY: the count query takes a null buffer, which the driver takes.
            if unsafe { refs(node, std::ptr::null_mut(), &mut n) } != 0 {
                return Err("the node's edges could not be read".to_string());
            }
            list.clear();
            list.resize(n, std::ptr::null_mut());
            if n > 0 {
                // SAFETY: `list` is live and as long as the count answered above.
                if unsafe { refs(node, list.as_mut_ptr(), &mut n) } != 0 {
                    return Err("the node's edges could not be read".to_string());
                }
            }
            Ok(())
        };
        for plan in self.planned {
            let mut twin: CUgraphNode = std::ptr::null_mut();
            // SAFETY: `twin` is live for the call.
            if unsafe { find_in_clone(&mut twin, plan.node, clone) } != 0 {
                return Err("the node's twin in the clone was not found".to_string());
            }
            let mut upstream: Vec<CUgraphNode> = Vec::new();
            let mut downstream: Vec<CUgraphNode> = Vec::new();
            (|| {
                read_refs(refs_of, twin, &mut upstream)?;
                read_refs(dependent_of, twin, &mut downstream)
            })()?;
            // One window: every planned node is within it ([`vf_xgpu::capture_slots`]), the
            // crossing fills it and the landing drains it, and the twin's upstream dependencies
            // hang off the crossing while its dependents are re-attached after the landing.
            let mut mp = Memcpy3D::new_zeroed();
            mp.carry(plan.src_device, self.cross_view, 0, plan.bytes);
            // SAFETY: the handles and the parameter struct are the driver's to read within the
            // call; the dependencies are the twin's upstream (the driver copies the array), the
            // node's context is the source's, whose pointers both sides are (X10 EXP2's node1).
            let crossing_rc = unsafe {
                add_node(
                    &mut crossings[0],
                    clone,
                    upstream.as_ptr(),
                    upstream.len(),
                    &mp,
                    self.src_context,
                )
            };
            if crossing_rc != 0 {
                return Err(format!("the crossing node was refused by the clone: {crossing_rc}"));
            }
            mp.carry(self.land_view, plan.dst_device, 0, plan.bytes);
            let landing_deps = [crossings[0]];
            // SAFETY: as the crossing; this node reads the window its crossing fills, in the
            // destination's context (X10 EXP2's node2, one dependency edge as its EXP2 edge).
            let landing_rc = unsafe {
                add_node(
                    &mut landings[0],
                    clone,
                    landing_deps.as_ptr(),
                    landing_deps.len(),
                    &mp,
                    self.dst_context,
                )
            };
            if landing_rc != 0 {
                return Err(format!("the landing node was refused by the clone: {landing_rc}"));
            }
            for &dependent in &downstream {
                // SAFETY: both handles are the clone's own (the landing added here, the
                // dependent read from the twin above); null edge data, the plain edge X10 used.
                if unsafe { add_deps(clone, &landings[0], &dependent, std::ptr::null(), 1) } != 0 {
                    return Err("the downstream edge was refused by the clone".to_string());
                }
            }
            // SAFETY: the twin is the clone's own node; its edges were carried above.
            if unsafe { destroy_node(twin) } != 0 {
                return Err("the node's twin in the clone was not destroyed".to_string());
            }
        }
        let instantiate = nvidia!(cuGraphInstantiateWithFlags: Instantiate);
        let destroy = nvidia!(cuGraphDestroy: Destroy);
        let mut exec: CUgraphExec = std::ptr::null_mut();
        // SAFETY: `exec` is live for the call; the flags are the caller's own word (0 for the
        // legacy forms).
        if unsafe { instantiate(&mut exec, clone, self.flags) } != 0 {
            return Err("the clone's instantiation was refused".to_string());
        }
        // The executor is independent of the graph it came from: the clone's handle goes, and
        // the caller destroys the original (untouched) as it would have.
        // SAFETY: the clone is this function's own, made above.
        unsafe { destroy(clone) };
        Ok(exec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recorded layout of `CUDA_MEMCPY3D` (compiled once against the 12.9.2 header this
    /// repository carries, 2026-12-06: `sizeof` 200, `srcMemoryType` at 32, `srcDevice` at 48,
    /// `dstDevice` at 136, `WidthInBytes` at 176, `Height` at 184, `Depth` at 192), so a field
    /// drift is a test failure and not a driver call reading the wrong slot.
    #[test]
    fn memcpy3d_layout_matches_the_recorded_header_sizes() {
        assert_eq!(size_of::<Memcpy3D>(), 200);
        assert_eq!(std::mem::offset_of!(Memcpy3D, src_memory_type), 32);
        assert_eq!(std::mem::offset_of!(Memcpy3D, src_device), 48);
        assert_eq!(std::mem::offset_of!(Memcpy3D, dst_memory_type), 120);
        assert_eq!(std::mem::offset_of!(Memcpy3D, dst_device), 136);
        assert_eq!(std::mem::offset_of!(Memcpy3D, width_in_bytes), 176);
        assert_eq!(std::mem::offset_of!(Memcpy3D, height), 184);
        assert_eq!(std::mem::offset_of!(Memcpy3D, depth), 192);
    }

    /// The shape gate: a plain single-row DtoD passes, and every other shape the driver built is
    /// left alone (a host side, a pitch, an offset, a 2D shape, a zero-width copy).
    #[test]
    fn the_shape_gate_takes_single_row_device_copies_only() {
        let mut mp = Memcpy3D::new_zeroed();
        mp.src_memory_type = CU_MEMORYTYPE_DEVICE;
        mp.dst_memory_type = CU_MEMORYTYPE_DEVICE;
        assert!(!mp.is_plain_device_copy(), "zero width is no copy");
        mp.width_in_bytes = 4096;
        assert!(!mp.is_plain_device_copy(), "height 0 is not the single-row shape");
        mp.height = 1;
        assert!(!mp.is_plain_device_copy(), "depth 0 is not the single-row shape");
        mp.depth = 1;
        assert!(mp.is_plain_device_copy());
        mp.src_pitch = 4096;
        assert!(!mp.is_plain_device_copy());
        mp.src_pitch = 0;
        mp.src_memory_type = 1; // CU_MEMORYTYPE_HOST
        assert!(!mp.is_plain_device_copy());
        mp.src_memory_type = CU_MEMORYTYPE_DEVICE;
        mp.dst_x_in_bytes = 16;
        assert!(!mp.is_plain_device_copy());
    }

    /// A chunk carry's parameters: the offsets land in the two device members, one row.
    #[test]
    fn carry_names_the_chunk_on_both_sides() {
        let mut mp = Memcpy3D::new_zeroed();
        mp.carry(0x1000_0000, 0x2000_0000, 64 << 20, 8 << 20);
        assert_eq!(mp.src_device(), 0x1000_0000 + (64 << 20));
        assert_eq!(mp.dst_device(), 0x2000_0000 + (64 << 20));
        assert_eq!(mp.width_in_bytes, 8 << 20);
        assert!(mp.is_plain_device_copy());
    }
}
