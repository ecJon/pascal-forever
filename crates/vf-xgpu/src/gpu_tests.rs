//! The GPU tests: the mechanism run for real, byte-exact, on the machine. They open the driver
//! only when the environment says `VF_XGPU_GPU_TESTS=1` (run with `cargo test --ignored` on the
//! machine, as the layer's own driver-less test precedent goes); without it, or on a machine
//! without the prerequisites, they say so and return, never failing an ordinary `cargo test`.
//!
//! Two checks, the probe's own verdicts in miniature:
//! - `gpu_self_import_roundtrip`: the E1 wrap — a window exported on one card, filled natively
//!   through its Vulkan buffer with a staging copy, read back whole through the exporter's own
//!   CUDA alias (the 0x09 path) and compared word for word;
//! - `gpu_peer_copy_byte_exact`: the E7 writethru pipeline — a pattern copied onto one card,
//!   carried across by [`crate::copy_peer`] through a window exported by the destination card,
//!   read back from the destination and compared word for word.
//!
//! The pattern is the probe's (`pdp_word`): per-word, so a pattern that arrives at the wrong
//! offset cannot pass.

#[cfg(test)]
use crate::{Cuda, WindowPool};

#[cfg(test)]
mod gated {
    use super::*;
    use crate::copy_peer;

    /// Whether the caller asked for the GPU tests.
    fn enabled() -> bool {
        std::env::var("VF_XGPU_GPU_TESTS").as_deref() == Ok("1")
    }

    fn say_skipped(what: &str) {
        eprintln!(
            "skipping {what}: set VF_XGPU_GPU_TESTS=1 on the machine with the two cards and the \
             patched nvidia_drm, and run `cargo test --ignored`"
        );
    }

    /// The window the GPU tests use: 16 MiB, inside every BAR1 of the pair and quick to fill.
    const TEST_WINDOW_BYTES: usize = 16 << 20;

    /// The pattern the probe fills with (`pdp_word`): elementwise xor, multiply, add.
    fn word(i: u64, seed: u32) -> u32 {
        ((i as u32) ^ seed).wrapping_mul(2654435761).wrapping_add(seed)
    }

    fn expected_words(words: u64, seed: u32) -> Vec<u32> {
        (0..words).map(|i| word(i, seed)).collect()
    }

    /// The words as bytes, for a staging slice or a host-to-device copy.
    fn as_bytes(words: &[u32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) }
    }

    /// E1: export, native fill, self-alias read-back, word for word.
    #[test]
    #[ignore]
    fn gpu_self_import_roundtrip() {
        if !enabled() {
            say_skipped("gpu_self_import_roundtrip");
            return;
        }
        let cuda = Cuda::open().expect("the CUDA driver library opens");
        cuda.init().expect("cuInit");
        let count = cuda.device_count().expect("the device count");
        assert!(count >= 1, "the self-import roundtrip needs one device (found {count})");
        let dev = cuda.device(0).expect("device 0");
        let uuid = cuda.device_uuid(dev).expect("the device UUID");
        let vulkan = crate::vulkan::Vulkan::open().expect("the Vulkan loader and ICD");
        let exporter = crate::vulkan::Vulkan::exporter_for_uuid(vulkan, &uuid).expect("the exporter device");
        let bytes = TEST_WINDOW_BYTES;
        let mut export = exporter.export_window(bytes as u64).expect("the window export");
        // The native fill: a HOST_VISIBLE staging buffer carries the pattern into the window (the
        // probe's `pdp_window_upload`, the reference's "A fills its exported buffer").
        let seed = 0x1357_9bdf;
        let expected = expected_words((bytes / 4) as u64, seed);
        {
            let mut stage = exporter.stage_alloc(bytes as u64).expect("the staging buffer");
            let mapped = stage.mapped_slice();
            mapped[..bytes].copy_from_slice(as_bytes(&expected));
            exporter
                .copy_buffer(stage.buffer, export.buffer, bytes as u64)
                .expect("the staging copy into the window");
            exporter.stage_free(&mut stage);
        }
        // The self-alias: the 0x09 wrap in device 0's own primary context (the exporter's side
        // of `windows::Alias::import`; the export ioctl is the whole difference to the peer
        // import).
        let setup = crate::windows::DeviceSetup::open(cuda, 0).expect("device 0 readies");
        let mut alias = crate::windows::Alias::import(
            cuda,
            &setup,
            export.fd,
            bytes as u64,
            crate::windows::Wrap::SelfAlias,
            "self-alias",
        )
        .expect("the self-alias (0x09) import");
        // The attribution check the P1b hook will do: the alias is a pointer of this context.
        assert_eq!(
            cuda.pointer_context(alias.ptr).expect("the alias's context"),
            setup.context,
            "the self-alias must live in device 0's primary context"
        );
        // The read-back through the alias, whole window, word for word.
        let mut actual = vec![0u32; bytes / 4];
        cuda.with_context(setup.context, || {
            // SAFETY: the host buffer is `bytes` long and the alias maps the whole window.
            unsafe { cuda.memcpy_dto_h(actual.as_mut_ptr().cast(), alias.ptr, bytes) }
        })
        .expect("the read-back through the self-alias");
        assert_eq!(actual, expected, "the window through the self-alias differs");
        // Teardown, in the probe's order: the alias, then the export, then the device.
        alias.release(cuda, setup.context, setup.render_fd);
        exporter.destroy_window(&mut export);
        drop(exporter);
    }

    /// E7: the writethru copy between the two cards, word for word, with the remainder chunk.
    #[test]
    #[ignore]
    fn gpu_peer_copy_byte_exact() {
        if !enabled() {
            say_skipped("gpu_peer_copy_byte_exact");
            return;
        }
        let cuda = Cuda::open().expect("the CUDA driver library opens");
        cuda.init().expect("cuInit");
        let count = cuda.device_count().expect("the device count");
        assert!(count >= 2, "the peer copy needs two devices (found {count})");
        // 100 MiB through the 64 MiB window: the remainder path of the chunking runs too.
        let bytes = 100u64 * (1 << 20);
        let window = crate::DEFAULT_WINDOW_BYTES;
        let mut pool = WindowPool::with_window_bytes(cuda, [0, 1], window).expect("the pool opens");
        let (src_ctx, dst_ctx) = {
            let s = pool.device(0).expect("device 0 in the pool");
            let d = pool.device(1).expect("device 1 in the pool");
            (s.context, d.context)
        };
        let src_ptr = cuda
            .with_context(src_ctx, || cuda.mem_alloc(bytes as usize))
            .expect("the source allocation");
        let dst_ptr = cuda
            .with_context(dst_ctx, || cuda.mem_alloc(bytes as usize))
            .expect("the destination allocation");
        // The pattern onto the source card, and the same words on the host (the two sides cannot
        // drift apart, as in the probe).
        let words = bytes / 4;
        let seed = 0x2468_ace0;
        let expected = expected_words(words, seed);
        cuda.with_context(src_ctx, || {
            // SAFETY: the source allocation is `bytes` long, the host slice carries that many bytes.
            unsafe { cuda.memcpy_hto_d(src_ptr, as_bytes(&expected).as_ptr().cast(), bytes as usize) }
        })
        .expect("the source fill");
        // The copy, writethru (the destination exports) — twice, for the timing evidence: the
        // first carries the pool's one-time window assembly in its elapsed (the Vulkan export and
        // the two imports are built lazily inside the timed region, the same in every variant),
        // the second runs on the windows already built, which is the copy the overlap shows in.
        // Both land the same pattern; the read-back below checks the last one word for word.
        let stats = copy_peer(0, 1, src_ptr, dst_ptr, bytes, &mut pool).expect("the copy");
        assert_eq!(stats.bytes, bytes);
        assert_eq!(stats.chunks, crate::copy::chunk_count(bytes, window));
        // The hardware proof, said (the gated run's evidence; said, not asserted): 100 MiB through
        // the two windows, walls crossed by the event edges, the host clock around the drained
        // pipeline.
        eprintln!(
            "gpu_peer_copy_byte_exact stats (cold, window assembly included): {} bytes, {} chunks, elapsed {:?} ({:.2} GB/s)",
            stats.bytes,
            stats.chunks,
            stats.elapsed,
            stats.bytes as f64 / stats.elapsed.as_secs_f64() / 1e9
        );
        let stats_warm = copy_peer(0, 1, src_ptr, dst_ptr, bytes, &mut pool).expect("the warm copy");
        assert_eq!(stats_warm.bytes, bytes);
        assert_eq!(stats_warm.chunks, stats.chunks);
        eprintln!(
            "gpu_peer_copy_byte_exact stats (warm, windows built): {} bytes, {} chunks, elapsed {:?} ({:.2} GB/s)",
            stats_warm.bytes,
            stats_warm.chunks,
            stats_warm.elapsed,
            stats_warm.bytes as f64 / stats_warm.elapsed.as_secs_f64() / 1e9
        );
        // The read-back on the destination card, compared word for word.
        let mut actual = vec![0u32; words as usize];
        cuda.with_context(dst_ctx, || {
            // SAFETY: the host buffer is `bytes` long, the destination allocation too.
            unsafe { cuda.memcpy_dto_h(actual.as_mut_ptr().cast(), dst_ptr, bytes as usize) }
        })
        .expect("the read-back on the destination");
        assert_eq!(actual, expected, "the copy through the window differs");
        // Teardown: the pool's Drop releases the windows and both devices; the allocations go
        // back first.
        cuda.with_context(src_ctx, || cuda.mem_free(src_ptr))
            .expect("the source free");
        cuda.with_context(dst_ctx, || cuda.mem_free(dst_ptr))
            .expect("the destination free");
        drop(pool);
    }
}
