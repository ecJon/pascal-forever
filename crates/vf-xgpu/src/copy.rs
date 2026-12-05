//! The copies: `bytes` of device memory moved from one GPU to the other through a window of the
//! pool, in chunks, two BAR1 device copies per chunk, the two legs overlapped (the double-buffer
//! pipeline of docs pascal-peer-dma-probe.md section 9.5, P1b): the pool's two windows fill and
//! drain in turn, so the destination lands chunk `i` out of one window while the source crosses
//! chunk `i+1` into the other.
//!
//! Both directions move each chunk as two driver carries (`cuMemcpyDtoDAsync_v2`) through the
//! window's two aliases, each queued on its own GPU's stream, and the legs are ordered by event
//! edges instead of the host's per-leg waits:
//! - the crossing leg: with the source's context current, from the source chunk into a window
//!   alias — its peer alias over BAR1 (writethru) or its own alias (readthru) — queued on the
//!   source's own stream, and the stream records the chunk's `written` event;
//! - the landing leg: with the destination's context current, from the other alias into the
//!   destination chunk, queued after the destination's stream waited that same `written` event —
//!   an event of the source's context, waited across the cards, which is what `cuStreamWaitEvent`
//!   is for — and the destination's stream records the chunk's `landed` event.
//!
//! A window is refilled only after its previous landing completed: the source's stream waits
//! `landed` of the window's slot before every crossing from the third chunk on (the first two
//! start with clean windows). Those waits keep window reuse safe while both streams stay busy.
//! The host queues the whole copy this way and waits once, for the last landing (the drain),
//! which is what `Stats::elapsed` measures and what lets the caller read the destination when
//! the copy returns.
//!
//! The discipline is the X9 matrix's `async_stream` (evidence `/tmp/pdp-e1/`, 2026-12-05), which
//! also found why the earlier code detoured through the host: its crossing was the *synchronous*
//! `cuMemcpyDtoD_v2` — a carry that runs on no stream and waits for none — so the
//! `cuStreamSynchronize` meant to order the legs was a no-op (the timed region answered in
//! 0.03 ms against a ~11 ms crossing) and the landing leg read a window the crossing had not
//! committed (the gated E7 test's mismatch: 117 KiB of pattern, then zeros; reproducible,
//! 2026-12-05). Not a hardware wall: queued on the streams and really waited for, the BAR1
//! crossing + landing carried byte-exact 20/20 at 5.81 GB/s end to end with the legs serialised
//! per chunk (the crossing 9.9 ms per 64 MiB, the landing ~1.6 ms behind it — E7, against the
//! host-stage detour's 4.13 GB/s, the matrix's `async_stream` and `hoststage` variants). The
//! overlap above hides the landing under the next crossing, measured on the machine 2026-12-06
//! (the gated test, whose two stats lines separate the one-time window assembly from the copy on
//! the windows already built): 6.61 GB/s overlapped, byte-exact, against 6.2 GB/s the same test
//! ran with the per-leg waits restored in its place — the landing, ~8% of the round trip,
//! under the next crossing as designed. No cache-flush reads are needed either: the flushing
//! variant passed too but was 3.25× slower for nothing, L2 staleness not being a hazard once the
//! legs are ordered (`flush_full` against `none`, the same matrix).
//!
//! What stays refused is the SM route, not the driver's: an SM kernel's stores through a peer
//! mapping carried only their first 16 MiB (docs section 5) — every copy here is a driver carry,
//! and the driver's carries carried all of it. Nothing here enables CUDA peer access: this is a
//! dma-buf alias, not P2P (`cuDeviceCanAccessPeer` stays 0 between these cards).

use crate::cuda::{CUdeviceptr, Cuda, CudaError};
use crate::windows::{MissingPrereq, WindowPool};
use std::time::Instant;

/// What one copy did: the bytes that crossed, in how many chunks, and how long the host waited
/// (host clock around the whole sequence, as the probe's baseline timing does; the per-leg GPU
/// timing of the probe's performance stage is P1b's, with events). A copy on a fresh pool carries
/// the one-time window assembly in its `elapsed` — the pool builds its windows lazily inside the
/// timed region (the Vulkan export and the two CUDA imports) — so the copy the pipeline shows in
/// is a second one on the same pool.
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub bytes: u64,
    pub chunks: usize,
    pub elapsed: std::time::Duration,
}

/// How many windows of `window_bytes` a copy of `total` bytes takes: the chunks, with the last
/// one carrying the remainder (100 MiB through a 64 MiB window: 2 chunks, 64 MiB + 36 MiB).
pub fn chunk_count(total: u64, window_bytes: usize) -> usize {
    debug_assert!(window_bytes > 0, "a window of zero bytes copies nothing");
    (total.div_ceil(window_bytes as u64)) as usize
}

/// The bounds of one chunk: `(offset, bytes)` into both the source and the destination buffer.
/// The last chunk is the remainder, never past `total`.
pub fn chunk_bounds(total: u64, window_bytes: usize, chunk: usize) -> (u64, u64) {
    let window = window_bytes as u64;
    let offset = chunk as u64 * window;
    let bytes = (total - offset).min(window);
    (offset, bytes)
}

/// Copies `bytes` from `src_ptr` (of device `src`) to `dst_ptr` (of device `dst`) through the
/// pool's windows, with the destination GPU as the exporter (the writethru pipeline; the window
/// the pool builds for this pair is exported by `dst`). The chunk loop alternates the pool's two
/// windows (round-robin; with two windows, a perfect double buffer), the legs overlapped by the
/// event edges of the module comment.
pub fn copy_peer(
    src: usize,
    dst: usize,
    src_ptr: CUdeviceptr,
    dst_ptr: CUdeviceptr,
    bytes: u64,
    pool: &mut WindowPool,
) -> Result<Stats, MissingPrereq> {
    run(src, dst, src_ptr, dst_ptr, bytes, pool, Direction::Writethru)
}

/// [`copy_peer`] with the source GPU as the exporter (the readthru variant, for the direction
/// where the attribute rule of [`crate::windows::choose_exporter`] picked the source): the source
/// fills its own window, the destination reads it through its peer alias.
pub fn copy_readthru(
    src: usize,
    dst: usize,
    src_ptr: CUdeviceptr,
    dst_ptr: CUdeviceptr,
    bytes: u64,
    pool: &mut WindowPool,
) -> Result<Stats, MissingPrereq> {
    run(src, dst, src_ptr, dst_ptr, bytes, pool, Direction::Readthru)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Direction {
    /// The destination exports: the source crosses (its peer alias), the destination copies back
    /// (its own alias).
    Writethru,
    /// The source exports: the source fills (its own alias), the destination crosses (its peer
    /// alias).
    Readthru,
}

/// The roles of a direction: `(exporter, peer)`, the window's owner first. The destination
/// exports unless the direction says otherwise (the writethru pipeline of docs section 9.5).
fn roles(direction: Direction, src: usize, dst: usize) -> (usize, usize) {
    match direction {
        Direction::Writethru => (dst, src),
        Direction::Readthru => (src, dst),
    }
}

/// One leg's way of seeing the window of its chunk: as the exporter sees it
/// ([`crate::windows::Window::self_alias`], native VRAM) or as the peer sees it
/// ([`crate::windows::Window::peer_alias`], over BAR1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Leg {
    SelfAlias,
    PeerAlias,
}

/// Which alias each leg walks, `(crossing, landing)`: the crossing always runs in the source's
/// context, the landing in the destination's, whatever the direction. Writethru (the destination
/// exports) crosses out of the source's peer alias and lands from the destination's own;
/// readthru (the source exports) fills the source's own and lands out of the destination's peer.
/// Pure data, so the pairing is unit-tested without a GPU.
fn legs(direction: Direction) -> (Leg, Leg) {
    match direction {
        Direction::Writethru => (Leg::PeerAlias, Leg::SelfAlias),
        Direction::Readthru => (Leg::SelfAlias, Leg::PeerAlias),
    }
}

/// One chunk's place in the overlapped schedule, as pure data, so the choreography's invariant is
/// testable without a GPU: which pool window the chunk runs in, and whether the source's stream
/// must first wait for that window's previous landing. The first two chunks start with clean
/// windows and wait for nothing; every later chunk refills a window whose previous landing may
/// still be running, and waits for it (the destination's `landed` event of the same slot) before
/// its crossing queues. The landing of every chunk, in turn, waits its own chunk's `written`
/// event — that edge is structural in [`run`], not data here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Step {
    /// The pool window this chunk uses (the round-robin of `WindowPool::window_for`, slot
    /// `chunk % 2`).
    slot: usize,
    /// The landing the crossing waits for: `Some(slot)` when the window has been filled before,
    /// `None` for the first two chunks (nothing is in the windows yet).
    wait_landed: Option<usize>,
}

/// [`Step`] of chunk `chunk`: window slot `chunk % 2`, the landed-wait from the third chunk on.
fn step_of(chunk: usize) -> Step {
    let slot = chunk % 2;
    Step {
        slot,
        wait_landed: if chunk >= 2 { Some(slot) } else { None },
    }
}

/// The pipeline: `chunks` windows' worth, each crossed as the two BAR1 carries of the module
/// comment, in the exporter/peer roles of `direction`. Overlapped (P1b): the crossing of a chunk
/// is queued on the source's stream and its landing on the destination's, and the two streams are
/// ordered only by event edges — the landing waits its chunk's crossing (`written`), and a window
/// is refilled only after its previous landing completed (`landed`, [`step_of`]). With the pool's
/// two windows this is a perfect double buffer: the source crosses chunk `i+1` into one window
/// while the destination lands chunk `i` out of the other. The host queues the whole copy and
/// waits once, for the last landing (the drain): `Stats::elapsed` is the copy's wall time, and
/// the destination may be read when it returns.
fn run(
    src: usize,
    dst: usize,
    src_ptr: CUdeviceptr,
    dst_ptr: CUdeviceptr,
    bytes: u64,
    pool: &mut WindowPool,
    direction: Direction,
) -> Result<Stats, MissingPrereq> {
    let cuda = pool.device(src)?.cuda();
    let (exporter, peer) = roles(direction, src, dst);
    let window_bytes = pool.window_bytes();
    let chunks = chunk_count(bytes, window_bytes);
    let started = Instant::now();
    // Each leg runs in its own GPU's context, queued on that GPU's own stream (made in the
    // context at open, `DeviceSetup::stream`): queueing the carry on the stream is what makes
    // the event edges real — the synchronous form would run on no stream at all (the X9
    // matrix's no-op-sync root cause).
    let (src_ctx, src_stream, dst_ctx, dst_stream) = {
        let s = pool.device(src)?;
        let d = pool.device(dst)?;
        (s.context, s.stream, d.context, d.stream)
    };
    let (cross_leg, land_leg) = legs(direction);
    for chunk in 0..chunks {
        let (offset, chunk_bytes) = chunk_bounds(bytes, window_bytes, chunk);
        let step = step_of(chunk);
        let window = pool.window_for(exporter, peer, chunk)?;
        let view = |leg: Leg| match leg {
            Leg::SelfAlias => window.self_alias.as_ref().expect("a built window has both aliases").ptr,
            Leg::PeerAlias => window.peer_alias.as_ref().expect("a built window has both aliases").ptr,
        };
        let (cross_view, land_view) = (view(cross_leg), view(land_leg));
        // Window reuse edge: the source's stream waits until this window's previous landing has
        // finished reading it, so refilling can never overrun a landing. The first two chunks
        // start with clean windows and skip the wait.
        if let Some(slot) = step.wait_landed {
            stream_wait_event(cuda, pool, src, dst, slot)?;
        }
        // The crossing: the source's chunk goes into the window over BAR1, on the source's
        // stream, whose `written` event then names it for the destination's landing.
        cuda.with_context(src_ctx, || unsafe {
            cuda.memcpy_dto_d_async(cross_view, src_ptr + offset, chunk_bytes as usize, src_stream)
        })?;
        record_event(cuda, pool, src, step.slot)?;
        // The landing edge: the destination's stream waits for this chunk's crossing — an event
        // of the source's context, waited across the cards — then carries the chunk out of the
        // window into the destination, and its `landed` event frees the window for the crossing
        // two chunks ahead.
        stream_wait_event(cuda, pool, dst, src, step.slot)?;
        cuda.with_context(dst_ctx, || unsafe {
            cuda.memcpy_dto_d_async(dst_ptr + offset, land_view, chunk_bytes as usize, dst_stream)
        })?;
        record_event(cuda, pool, dst, step.slot)?;
    }
    // The drain: the host waits for the last landing (and the crossing it followed) before the
    // clock stops and the caller may read the destination; the source's stream is empty by then
    // (its last crossing was waited by the last landing), waited for a clean handoff to
    // teardown.
    stream_sync(cuda, pool, dst)?;
    stream_sync(cuda, pool, src)?;
    Ok(Stats {
        bytes,
        chunks,
        elapsed: started.elapsed(),
    })
}

/// Waits until one of the pool devices' own streams has finished its queued work — the drain's
/// wait after the loop. Safe, where [`Cuda::stream_sync`] is `unsafe` (it takes any raw
/// `CUstream`, and a dangling or foreign handle is the driver's to dereference): this stream
/// comes straight out of the pool's `DeviceSetup`, which made it in its own context at open and
/// destroys it only at release, so the handle is live for as long as the pool lends it.
fn stream_sync(cuda: &'static Cuda, pool: &WindowPool, device: usize) -> Result<(), MissingPrereq> {
    // SAFETY: the stream is the pool device's own live handle, as above.
    unsafe { cuda.stream_sync(pool.device(device)?.stream) }.map_err(MissingPrereq::from)
}

/// Makes pool device `waiter`'s own stream wait until pool device `owner`'s event `slot` was last
/// recorded — the event edge that lets the two streams overlap: `cuStreamWaitEvent` orders work
/// of one device's stream on an event of another device's context, exactly the cross-card edge
/// the pipeline's legs hang on. Safe like [`stream_sync`]: both handles come straight out of the
/// pool's `DeviceSetup`s (the waiter's own stream, the event made in its owner's context at
/// open, destroyed only at release), live for as long as the pool lends them, and only the pool's
/// own two devices are named here.
fn stream_wait_event(
    cuda: &'static Cuda,
    pool: &WindowPool,
    waiter: usize,
    owner: usize,
    slot: usize,
) -> Result<(), MissingPrereq> {
    let event = pool.device(owner)?.events[slot];
    // SAFETY: the stream is the waiter's own live handle and the event its owner device's, both
    // out of the pool's setups, as above.
    unsafe { cuda.stream_wait_event(pool.device(waiter)?.stream, event) }.map_err(MissingPrereq::from)
}

/// Records pool device `owner`'s event `slot` on its own stream, in its own context — the edge
/// the other device's stream waits on ([`stream_wait_event`]). Safe for the same reason: the
/// event, the stream and the context are one pool device's own, live for the pool's life.
fn record_event(cuda: &'static Cuda, pool: &WindowPool, owner: usize, slot: usize) -> Result<(), MissingPrereq> {
    let setup = pool.device(owner)?;
    let event = setup.events[slot];
    cuda.with_context(setup.context, || unsafe { cuda.event_record(event, setup.stream) })
        .map_err(MissingPrereq::from)
}

/// The host-side attribution the layer integration (P1b) needs: which pool device's context a
/// device pointer was allocated in (`cuPointerGetAttribute`, `CU_POINTER_ATTRIBUTE_CONTEXT`), or
/// `None` when it is in no pool context (a foreign pointer).
pub fn context_of_ptr(
    cuda: &crate::cuda::Cuda,
    ptr: CUdeviceptr,
    contexts: [crate::cuda::Ctx; 2],
) -> Result<Option<usize>, CudaError> {
    let found = cuda.pointer_context(ptr)?;
    Ok(contexts.iter().position(|c| *c == found))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The roles of the two directions: the window's owner (exporter) first. Writethru puts the
    /// window on the destination (the pipeline of docs section 9.5), readthru on the source.
    #[test]
    fn roles_put_the_window_on_the_directions_side() {
        assert_eq!(roles(Direction::Writethru, 0, 1), (1, 0));
        assert_eq!(roles(Direction::Writethru, 1, 0), (0, 1));
        assert_eq!(roles(Direction::Readthru, 0, 1), (0, 1));
        assert_eq!(roles(Direction::Readthru, 1, 0), (1, 0));
    }

    /// The chunking math: totals over a window, including the remainder (100 MiB through a 64 MiB
    /// window is 64 MiB + 36 MiB), exact multiples, and the sub-window copy.
    #[test]
    fn chunking_splits_totals_and_carries_the_remainder() {
        const MIB: u64 = 1 << 20;
        assert_eq!(chunk_count(100 * MIB, 64 * MIB as usize), 2);
        assert_eq!(chunk_bounds(100 * MIB, 64 * MIB as usize, 0), (0, 64 * MIB));
        assert_eq!(chunk_bounds(100 * MIB, 64 * MIB as usize, 1), (64 * MIB, 36 * MIB));
        assert_eq!(chunk_count(64 * MIB, 64 * MIB as usize), 1);
        assert_eq!(chunk_bounds(64 * MIB, 64 * MIB as usize, 0), (0, 64 * MIB));
        assert_eq!(chunk_count(4, 64 * MIB as usize), 1);
        assert_eq!(chunk_bounds(4, 64 * MIB as usize, 0), (0, 4));
        assert_eq!(chunk_count(0, 64 * MIB as usize), 0);
        // The chunks tile the whole range, whatever the split: a sum check over a few shapes.
        for (total, window) in [(1u64, 2usize), (100, 64), (128 * MIB, 64 * MIB as usize), (129, 64)] {
            let mut covered = 0u64;
            for c in 0..chunk_count(total, window) {
                let (offset, bytes) = chunk_bounds(total, window, c);
                assert_eq!(offset, covered);
                assert!(bytes > 0 && bytes <= window as u64);
                covered += bytes;
            }
            assert_eq!(covered, total);
        }
    }

    /// The round-robin picks slot `chunk % 2`, so a two-chunk copy alternates the pool's windows
    /// and a three-chunk copy reuses the first for its last chunk.
    #[test]
    fn round_robin_slots_alternate() {
        // The slot arithmetic of WindowPool::window_for, asserted here so a change to it is seen
        // in the host tests — and the schedule's slot must be the same one (`step_of` names the
        // window `window_for` will hand out).
        for (chunk, expected) in [(0usize, 0usize), (1, 1), (2, 0), (3, 1)] {
            assert_eq!(chunk % 2, expected, "chunk {chunk} belongs in slot {expected}");
            assert_eq!(
                step_of(chunk).slot,
                expected,
                "step_of({chunk}) runs in slot {expected}"
            );
        }
    }

    /// The overlapped choreography: a window is refilled only after its previous landing
    /// completed. Simulated from the pure schedule (`step_of`), for one chunk through many: the
    /// first two chunks wait for nothing (the windows start clean); every later chunk waits the
    /// `landed` event of the very slot it refills; and each chunk closes its own loop — the
    /// landing waits the `written` of its chunk, whose recording then makes the slot landable
    /// again. An edge dropped or aimed at the wrong slot breaks every assertion here.
    #[test]
    fn window_reuse_is_always_preceded_by_the_landed_wait() {
        for chunks in [1usize, 2, 3, 4, 5, 8, 17] {
            let mut filled = [false; 2]; // a crossing into the slot is queued
            let mut landed = [false; 2]; // its landing is queued (the `landed` event after it)
            for chunk in 0..chunks {
                let step = step_of(chunk);
                assert_eq!(
                    filled[step.slot],
                    chunk >= 2,
                    "chunk {chunk}: slot {} is refilled exactly when it was used before",
                    step.slot
                );
                if filled[step.slot] {
                    assert_eq!(
                        step.wait_landed,
                        Some(step.slot),
                        "chunk {chunk} refills window slot {} without waiting for its landing",
                        step.slot
                    );
                } else {
                    assert_eq!(
                        step.wait_landed, None,
                        "chunk {chunk} waits for a landing that never ran (clean window {})",
                        step.slot
                    );
                }
                // The window reuse edge of `run`, checked against the schedule's word: the wait
                // is on the destination's `landed` of this slot, which the previous landing of
                // this slot recorded.
                if let Some(slot) = step.wait_landed {
                    assert_eq!(slot, step.slot);
                    assert!(
                        landed[slot],
                        "chunk {chunk} waits on landed[{slot}] that no landing recorded"
                    );
                }
                // The chunk's own loop: crossing (`written` recorded), then the landing that
                // waits it and records `landed` after itself.
                filled[step.slot] = true;
                landed[step.slot] = true;
            }
        }
    }

    /// The leg-to-alias pairing of the BAR1 crossing: each direction walks the two different
    /// aliases exactly once (writethru crosses out of the source's peer alias and lands from the
    /// destination's own; readthru the reverse) — a leg that reads the alias it just wrote
    /// through the same mapping would not be a pipeline. This pairing is the X9-proven
    /// discipline's shape; flipping a leg is what the no-op-sync era mistook for an unordered
    /// crossing.
    #[test]
    fn legs_walk_the_two_aliases_once_each() {
        assert_eq!(legs(Direction::Writethru), (Leg::PeerAlias, Leg::SelfAlias));
        assert_eq!(legs(Direction::Readthru), (Leg::SelfAlias, Leg::PeerAlias));
        for direction in [Direction::Writethru, Direction::Readthru] {
            let (cross, land) = legs(direction);
            assert_ne!(cross, land, "{direction:?}: the two legs share one alias");
        }
    }

    /// A `Stats` records what it did (a pure construction; the timings themselves need a GPU).
    #[test]
    fn stats_records_bytes_and_chunks() {
        let stats = Stats {
            bytes: 100,
            chunks: 2,
            elapsed: std::time::Duration::from_millis(3),
        };
        assert_eq!(stats.bytes, 100);
        assert_eq!(stats.chunks, 2);
        assert_eq!(stats, stats.clone());
    }
}
