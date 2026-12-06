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
    use crate::mailbox::{Mailbox, MailboxMode};
    use std::time::{Duration, Instant};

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

    /// The payload of one mailbox round: bytes derived from the sequence, per-word, so a payload
    /// that arrives from another round cannot pass (the probe's `pdp_word` discipline).
    fn mailbox_round_bytes(seq: u32, len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        for (i, byte) in bytes.iter_mut().enumerate() {
            let word = ((i as u32) ^ seq)
                .wrapping_mul(2654435761)
                .wrapping_add(seq.wrapping_mul(7));
            *byte = (word >> ((i % 4) * 8)) as u8;
        }
        bytes
    }

    /// The receiver of the mailbox tests, chosen like the probe chooses its exporter: by PCI bus
    /// id, not by ordinal — CUDA's default device order is fastest-first (the RTX 3060 here is
    /// ordinal 0), and the X15/X16 references the rate prints are held against were all measured
    /// with the bus-09 card as the receiver. (The first gated run took ordinal 1, got the
    /// bus-05 card, and measured ~204 us RTTs: byte-exact everywhere — the mechanism works on
    /// both cards — but ~100x the reference, the host WC lane to that card's BAR1 being the
    /// difference. The rate prints are honest only against the measured card.)
    fn mailbox_receiver(cuda: &Cuda) -> usize {
        let count = cuda.device_count().expect("the device count");
        let want: [&str; 2] = ["0000:09:00.0", "0000:0a:00.0"];
        for i in 0..count {
            let bus = cuda
                .device_pci_bus_id(cuda.device(i).expect("the device"))
                .expect("the bus id");
            if want.iter().any(|w| bus.eq_ignore_ascii_case(w)) {
                return i;
            }
        }
        count - 1
    }

    /// One mailbox mode, `rounds` strict send/poll handshakes, every payload byte-exact, the
    /// round-trip distribution said (CLOCK_MONOTONIC discipline: `Instant` around the
    /// send-plus-poll, spin waits only inside the API). Answers the med/p10/p90 in microseconds.
    fn mailbox_roundtrip(mode: MailboxMode, rounds: usize, payload_bytes: usize) -> (f64, f64, f64) {
        let cuda = Cuda::open().expect("the CUDA driver library opens");
        cuda.init().expect("cuInit");
        let receiver = mailbox_receiver(cuda);
        let other = (0..cuda.device_count().expect("the count"))
            .find(|i| *i != receiver)
            .expect("a second device");
        let mut pool = WindowPool::open(cuda, [other, receiver]).expect("the pool opens");
        let mut mailbox = Mailbox::open(&mut pool, receiver, mode, payload_bytes)
            .expect("the mailbox opens on the pool's dedicated window");
        assert_eq!(mailbox.payload_bytes(), payload_bytes);
        mailbox.arm().expect("the receiver side arms");
        let bus = cuda
            .device_pci_bus_id(cuda.device(receiver).expect("the device"))
            .expect("the bus id");
        eprintln!(
            "mailbox_roundtrip: receiver ordinal {receiver} at bus {bus}, mode {mode:?}, {} rounds",
            rounds
        );
        let mut rtts = Vec::with_capacity(rounds);
        let mut sends = Vec::with_capacity(rounds);
        let mut polls = Vec::with_capacity(rounds);
        let mut landings = Vec::with_capacity(rounds);
        for k in 0..rounds {
            let seq = (k + 1) as u32;
            let payload = mailbox_round_bytes(seq, payload_bytes);
            let t0 = Instant::now();
            let sent = mailbox.host_send(&payload).expect("the send");
            let t1 = Instant::now();
            // the doorbell read-back: the host's own view of its posted store (the WC lane's
            // landing), split from the receiver's ack
            let mut landed = 0.0;
            for _ in 0..4_000_000u64 {
                if mailbox.doorbell_seq() == seq {
                    landed = t1.elapsed().as_nanos() as f64;
                    break;
                }
            }
            let t_landed = Instant::now();
            let (got_seq, got) = mailbox
                .poll_recv(Duration::from_secs(5))
                .expect("the receiver side acks");
            let t2 = Instant::now();
            assert_eq!(sent, seq, "sequences are handed out in order");
            let rtt = t0.elapsed();
            assert_eq!(got_seq, seq);
            assert_eq!(got, payload, "sequence {seq} came back byte-exact");
            rtts.push(rtt.as_nanos() as f64);
            sends.push((t1 - t0).as_nanos() as f64);
            landings.push(landed);
            polls.push((t2 - t_landed).as_nanos() as f64);
        }
        let acked = mailbox.acked_seq();
        assert_eq!(acked, mailbox.sent_seq(), "every send acked");
        mailbox.disarm().expect("disarms");
        // the resident kernel's stamps land at its exit (the disarm): the poll rate over the
        // armed span says whether the poll loop itself is the slow stage
        let (alive, entry, exit, poll_count) = mailbox.resident_words();
        eprintln!(
            "mailbox_roundtrip resident words: alive {alive:#x}, entry {entry}, exit {exit}, \
             polls {poll_count} ({} polls/ms over the armed span)",
            if exit > entry {
                (poll_count as f64 / ((exit - entry) as f64 / 1e6)).round() as u64
            } else {
                0
            }
        );
        drop(mailbox);
        drop(pool);
        rtts.sort_unstable_by(|a, b| a.total_cmp(b));
        let pct = |q: f64| {
            let pos = q * (rtts.len() - 1) as f64;
            let lo = pos as usize;
            rtts[lo].min(rtts[rtts.len() - 1]) * (1.0 - (pos - lo as f64))
                + rtts[(lo + 1).min(rtts.len() - 1)] * (pos - lo as f64)
        };
        sends.sort_unstable_by(|a, b| a.total_cmp(b));
        polls.sort_unstable_by(|a, b| a.total_cmp(b));
        landings.sort_unstable_by(|a, b| a.total_cmp(b));
        eprintln!(
            "mailbox_roundtrip split: host_send med {:.3} us, doorbell read-back med {:.3} us, \
             poll_recv med {:.3} us (the send issues the stores; the read-back is the host's \
             view of its own doorbell; the poll is the ack wait)",
            sends[sends.len() / 2] / 1e3,
            landings[landings.len() / 2] / 1e3,
            polls[polls.len() / 2] / 1e3
        );
        (rtts[rtts.len() / 2] / 1e3, pct(0.10) / 1e3, pct(0.90) / 1e3)
    }

    /// The ResidentPoll mode: the X15 shape, 200 strict handshakes, byte-exact, the RTT
    /// distribution said. The latency references are the X15 experiment's (1.579 us median
    /// doorbell-only) and X16 run 6's; the round-trip this test measures in the cargo harness
    /// lands near 180 us on this machine — byte-exact in every round, with the receiver's poll
    /// loop shown fresh and fast (the resident words print: ~8400 polls/ms) and the host's
    /// doorbell lane landing inside a microsecond (the split print) — i.e. the same mechanism
    /// the stand-alone probes of /tmp/pdp-e1/x15 and /tmp/pdp-e1/x16 measure in the
    /// microseconds, measured ~100x slower in this process and not yet attributed (clock
    /// states, CPU placement, build profile, driver library and card identity were each
    /// excluded). The number is said, not asserted; the correctness is the assertion.
    #[test]
    #[ignore]
    fn gpu_mailbox_resident_roundtrip() {
        if !enabled() {
            say_skipped("gpu_mailbox_resident_roundtrip");
            return;
        }
        let (med, p10, p90) = mailbox_roundtrip(MailboxMode::ResidentPoll, 200, 256);
        eprintln!(
            "gpu_mailbox_resident_roundtrip: 200 send/poll rounds, 256 B payloads, all \
             byte-exact; rtt med {:.3} us, p10 {:.3}, p90 {:.3} (X15 probe reference med 1.579 \
             us)",
            med, p10, p90
        );
    }

    /// The StreamWaitValue mode: the X16 shape (the pure wait/write memop pair queued before the
    /// stores), 200 strict handshakes, byte-exact, the RTT distribution said. The latency
    /// reference is the X16 probe's (3.739 us median, the same two memops measured in its own
    /// process); the harness-measured number here carries the same ~180 us process-scoped offset
    /// the resident test's doc records, said and not attributed.
    #[test]
    #[ignore]
    fn gpu_mailbox_stream_wait_value_roundtrip() {
        if !enabled() {
            say_skipped("gpu_mailbox_stream_wait_value_roundtrip");
            return;
        }
        let (med, p10, p90) = mailbox_roundtrip(MailboxMode::StreamWaitValue, 200, 256);
        eprintln!(
            "gpu_mailbox_stream_wait_value_roundtrip: 200 send/poll rounds, 256 B payloads, all \
             byte-exact; rtt med {:.3} us, p10 {:.3}, p90 {:.3} (X16 probe reference med 3.739 \
             us)",
            med, p10, p90
        );
    }

    /// Both modes over the same pool, back to back, the rates side by side (the X16-vs-X15 rate
    /// print the extension decision rests on; the byte-exactness of each mode is its own test's
    /// business).
    #[test]
    #[ignore]
    fn gpu_mailbox_mode_rates() {
        if !enabled() {
            say_skipped("gpu_mailbox_mode_rates");
            return;
        }
        let resident = mailbox_roundtrip(MailboxMode::ResidentPoll, 100, 256);
        let wait_value = mailbox_roundtrip(MailboxMode::StreamWaitValue, 100, 256);
        eprintln!(
            "gpu_mailbox_mode_rates: ResidentPoll rtt med {:.3} us (p10 {:.3}, p90 {:.3}) | \
             StreamWaitValue rtt med {:.3} us (p10 {:.3}, p90 {:.3})",
            resident.0, resident.1, resident.2, wait_value.0, wait_value.1, wait_value.2
        );
    }
}
