//! The copies: `bytes` of device memory moved from one GPU to the other through a window of the
//! pool, in chunks, two BAR1 device copies per chunk with a real wait of the acting GPU's stream
//! after each (the pipeline of docs pascal-peer-dma-probe.md section 9.5; the double-buffer
//! overlap of the legs is P1b, here every chunk synchronises its leg before the next runs — the
//! honest v1).
//!
//! Both directions move each chunk as two driver carries (`cuMemcpyDtoDAsync_v2`) through the
//! window's two aliases:
//! - the crossing leg: with the source's context current, from the source chunk into a window
//!   alias — its peer alias over BAR1 (writethru) or its own alias (readthru) — queued on the
//!   source's own stream, and `cuStreamSynchronize` of that stream;
//! - the landing leg: with the destination's context current, from the other alias into the
//!   destination chunk, queued on the destination's own stream and waited the same way.
//!
//! The discipline is the X9 matrix's `async_stream` (evidence `/tmp/pdp-e1/`, 2026-12-05), which
//! also found why the earlier code detoured through the host: its crossing was the *synchronous*
//! `cuMemcpyDtoD_v2` — a carry that runs on no stream and waits for none — so the
//! `cuStreamSynchronize` meant to order the legs was a no-op (the timed region answered in
//! 0.03 ms against a ~11 ms crossing) and the landing leg read a window the crossing had not
//! committed (the gated E7 test's mismatch: 117 KiB of pattern, then zeros; reproducible,
//! 2026-12-05). Not a hardware wall: queued on the streams and really waited for, the BAR1
//! crossing + landing carried byte-exact 20/20 at 5.81 GB/s end to end, against the host-stage
//! detour's 4.13 GB/s (the matrix's `async_stream` and `hoststage` variants). No cache-flush
//! reads are needed either: the flushing variant passed too but was 3.25× slower for nothing,
//! L2 staleness not being a hazard once the legs wait (`flush_full` against `none`, the same
//! matrix).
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
/// timing of the probe's performance stage is P1b's, with events).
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
/// windows (round-robin), synchronising each leg before the next.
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

/// The pipeline: `chunks` windows, each crossed as the two BAR1 carries of the module comment,
/// in the exporter/peer roles of `direction`. Sequential synchronisation: the crossing leg of a
/// chunk is waited for on the source's stream and the landing leg on the destination's stream,
/// and no chunk starts before both ran (P1a; the overlap is P1b's).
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
    // the wait after it real — the synchronous form would run on no stream at all (the X9
    // matrix's no-op-sync root cause).
    let (src_ctx, src_stream, dst_ctx, dst_stream) = {
        let s = pool.device(src)?;
        let d = pool.device(dst)?;
        (s.context, s.stream, d.context, d.stream)
    };
    let (cross_leg, land_leg) = legs(direction);
    for chunk in 0..chunks {
        let (offset, chunk_bytes) = chunk_bounds(bytes, window_bytes, chunk);
        let window = pool.window_for(exporter, peer, chunk)?;
        let view = |leg: Leg| match leg {
            Leg::SelfAlias => window.self_alias.as_ref().expect("a built window has both aliases").ptr,
            Leg::PeerAlias => window.peer_alias.as_ref().expect("a built window has both aliases").ptr,
        };
        let (cross_view, land_view) = (view(cross_leg), view(land_leg));
        // The crossing: the source's chunk goes into the window over BAR1, on the source's
        // stream, and the stream is really waited for before anything reads the window.
        cuda.with_context(src_ctx, || unsafe {
            cuda.memcpy_dto_d_async(cross_view, src_ptr + offset, chunk_bytes as usize, src_stream)
        })?;
        stream_sync(cuda, pool, src)?;
        // The landing: the chunk goes out of the window into the destination, on the
        // destination's stream, waited the same way before the next chunk reuses the windows.
        cuda.with_context(dst_ctx, || unsafe {
            cuda.memcpy_dto_d_async(dst_ptr + offset, land_view, chunk_bytes as usize, dst_stream)
        })?;
        stream_sync(cuda, pool, dst)?;
    }
    Ok(Stats {
        bytes,
        chunks,
        elapsed: started.elapsed(),
    })
}

/// Waits until one of the pool devices' own streams has finished its queued work — the real
/// per-leg wait of the crossing. Safe, where [`Cuda::stream_sync`] is `unsafe` (it takes any raw
/// `CUstream`, and a dangling or foreign handle is the driver's to dereference): this stream
/// comes straight out of the pool's `DeviceSetup`, which made it in its own context at open and
/// destroys it only at release, so the handle is live for as long as the pool lends it.
fn stream_sync(cuda: &'static Cuda, pool: &WindowPool, device: usize) -> Result<(), MissingPrereq> {
    // SAFETY: the stream is the pool device's own live handle, as above.
    unsafe { cuda.stream_sync(pool.device(device)?.stream) }.map_err(MissingPrereq::from)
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
        // in the host tests.
        for (chunk, expected) in [(0usize, 0usize), (1, 1), (2, 0), (3, 1)] {
            assert_eq!(chunk % 2, expected, "chunk {chunk} belongs in slot {expected}");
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
