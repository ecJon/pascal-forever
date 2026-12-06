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
    use crate::mailbox::{Mailbox, MailboxMode, layout};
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
             view of its own doorbell; the poll is the ack wait + the payload take, whose cost \
             is the driver carry since X17)",
            sends[sends.len() / 2] / 1e3,
            landings[landings.len() / 2] / 1e3,
            polls[polls.len() / 2] / 1e3
        );
        eprintln!(
            "mailbox_roundtrip percentiles: p50 {:.3} us, p90 {:.3} us, p99 {:.3} us, max {:.3} \
             us over {} rounds",
            rtts[rtts.len() / 2] / 1e3,
            pct(0.90) / 1e3,
            pct(0.99) / 1e3,
            rtts[rtts.len() - 1] / 1e3,
            rtts.len()
        );
        (rtts[rtts.len() / 2] / 1e3, pct(0.10) / 1e3, pct(0.90) / 1e3)
    }

    /// The ResidentPoll mode: the X15 shape, a 2000-round soak in the cargo harness, every
    /// payload byte-exact, the full RTT distribution said (p50/p90/p99/max — the stability
    /// proof). The signal floor is X15's (0.845 us one-way / 1.579 us RTT doorbell-only, the
    /// standalone probe); the API round trip additionally carries `poll_recv`'s payload take,
    /// which since X17 is the driver's carry (~7 us) — the old ~180 us harness number was that
    /// take as 256 byte-wide WC reads (184.5 us measured, X17's timeline diagnostic: the kernel
    /// ring never gaps past 1.024 us, the ack is visible to the first host probe of every
    /// round). Stability here means: no persistent slow mode, a tight distribution across a
    /// 2000-round run and across separate processes.
    #[test]
    #[ignore]
    fn gpu_mailbox_resident_roundtrip() {
        if !enabled() {
            say_skipped("gpu_mailbox_resident_roundtrip");
            return;
        }
        let (med, p10, p90) = mailbox_roundtrip(MailboxMode::ResidentPoll, 2000, 256);
        eprintln!(
            "gpu_mailbox_resident_roundtrip: 2000 send/poll rounds, 256 B payloads, all \
             byte-exact; rtt med {:.3} us, p10 {:.3}, p90 {:.3} (signal floor: X15 probe med \
             1.579 us one-way payload-take incl.)",
            med, p10, p90
        );
    }

    /// The StreamWaitValue mode: the X16 shape (the pure wait/write memop pair queued before the
    /// stores), 200 strict handshakes, byte-exact, the RTT distribution said. The signal floor
    /// reference is the X16 probe's (3.739 us median, the same two memops measured in its own
    /// process); the API round trip carries the same payload take as the resident mode (the old
    /// ~180 us harness number was that take, X17).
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

    /// CLOCK_MONOTONIC as raw nanoseconds (the host probe ring's stamps; `Instant` is opaque,
    /// and the correlation against `%globaltimer` wants the same clock the other prints use).
    fn mono_ns() -> u64 {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a plain clock read into an initialized timespec; CLOCK_MONOTONIC cannot fail.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        (ts.tv_sec as u64) * 1_000_000_000 + ts.tv_nsec as u64
    }

    /// The resident kernel's own timeline (the decisive experiment for the in-process ~180 us
    /// round trip): phase A runs the PRODUCTIZED kernel 50 rounds (the phenomenon must
    /// reproduce in this very process), phase B re-arms with the instrumented twin
    /// (`arm_instr`) whose every poll iteration stamps `%globaltimer` into a ring in the
    /// window, and every first sight of a sequence into a per-sequence slot. After the disarm,
    /// the ring and the stamps are pulled through the receiver's context and printed:
    /// - the kernel-side inter-poll gap histogram (a ~180-tick gap = the kernel was
    ///   descheduled; continuous ~1-tick stamps with the host still waiting = the store or the
    ///   ack visibility is the problem);
    /// - per round, the kernel's first-sight lag against the host's store time (anchor: round
    ///   1; both clocks drift nanoseconds over the ~10 ms run) — a lag that grows with the
    ///   round's RTT says the KERNEL saw the doorbell late (host-to-device visibility); a flat
    ///   ~0 lag with a late host ack says the ack path (device-to-host visibility);
    /// - the host-side probe ring: every mmap ack read of every round is timestamped, so a
    ///   descheduled HOST shows as gaps in the probe stamps while the reads' spacing shows the
    ///   read cost itself.
    #[test]
    #[ignore]
    fn gpu_mailbox_resident_timeline_ring() {
        if !enabled() {
            say_skipped("gpu_mailbox_resident_timeline_ring");
            return;
        }
        const ROUNDS: usize = 50;
        let cuda = Cuda::open().expect("the CUDA driver library opens");
        cuda.init().expect("cuInit");
        let receiver = mailbox_receiver(cuda);
        let other = (0..cuda.device_count().expect("the count"))
            .find(|i| *i != receiver)
            .expect("a second device");
        let mut pool = WindowPool::open(cuda, [other, receiver]).expect("the pool opens");
        let mut mailbox = Mailbox::open(&mut pool, receiver, MailboxMode::ResidentPoll, 256)
            .expect("the mailbox opens on the pool's dedicated window");
        let bus = cuda
            .device_pci_bus_id(cuda.device(receiver).expect("the device"))
            .expect("the bus id");
        eprintln!("resident_timeline: receiver ordinal {receiver} at bus {bus}");

        // ---- phase A: the productized kernel, 50 strict rounds (the control) ---------------
        mailbox.arm().expect("the productized kernel arms");
        let mut a_rtts = Vec::with_capacity(ROUNDS);
        for k in 0..ROUNDS {
            let seq = (k + 1) as u32;
            let payload = mailbox_round_bytes(seq, 256);
            let t0 = Instant::now();
            mailbox.host_send(&payload).expect("the send");
            let (got_seq, got) = mailbox
                .poll_recv(Duration::from_secs(5))
                .expect("the receiver side acks");
            a_rtts.push(t0.elapsed().as_nanos() as f64);
            assert_eq!(got_seq, seq);
            assert_eq!(got, payload, "phase A sequence {seq} came back byte-exact");
        }
        mailbox.disarm().expect("phase A disarms");
        let (alive_a, entry_a, exit_a, polls_a) = mailbox.resident_words();
        a_rtts.sort_unstable_by(|a, b| a.total_cmp(b));
        eprintln!(
            "resident_timeline phase A (productized kernel): rtt min {:.3} us, med {:.3} us, \
             max {:.3} us; resident words alive {alive_a:#x}, entry {entry_a}, exit {exit_a}, \
             polls {polls_a} ({:.1} polls/ms over the armed span)",
            a_rtts[0] / 1e3,
            a_rtts[ROUNDS / 2] / 1e3,
            a_rtts[ROUNDS - 1] / 1e3,
            if exit_a > entry_a {
                polls_a as f64 / ((exit_a - entry_a) as f64 / 1e6)
            } else {
                0.0
            }
        );

        // ---- phase B: the instrumented kernel, with the host probe ring -------------------
        mailbox.arm_instr().expect("the instrumented kernel arms");
        let probe_cap = ROUNDS * 4096;
        let mut probe: Vec<u64> = Vec::with_capacity(probe_cap);
        // per round: (seq, t_store, t_sent, t_landed, t_ack, reads, probe_from)
        let mut rounds: Vec<(u32, u64, u64, u64, u64, u64, usize)> = Vec::with_capacity(ROUNDS);
        for k in 0..ROUNDS {
            let seq = (k + 1) as u32;
            let payload = mailbox_round_bytes(seq, 256);
            let t0 = mono_ns();
            mailbox.host_send(&payload).expect("the send");
            let t_sent = mono_ns();
            // the host's own view of its posted doorbell (the WC lane's landing)
            let mut landed = 0u64;
            for _ in 0..4_000_000u64 {
                if mailbox.doorbell_seq() == seq {
                    landed = mono_ns();
                    break;
                }
            }
            // the ack wait, probed: every mmap read timestamped (the host-side ring)
            let probe_from = probe.len();
            let mut reads = 0u64;
            let mut t_ack = 0u64;
            while reads < 4096 {
                probe.push(mono_ns());
                reads += 1;
                if mailbox.acked_seq() >= seq {
                    t_ack = mono_ns();
                    break;
                }
            }
            assert!(t_ack != 0, "round {seq}: the ack never became host-visible");
            let (got_seq, got) = mailbox.poll_recv(Duration::ZERO).expect("the immediate take");
            assert_eq!(got_seq, seq);
            assert_eq!(got, payload, "phase B sequence {seq} came back byte-exact");
            rounds.push((seq, t0, t_sent, landed, t_ack, reads, probe_from));
        }
        mailbox.disarm().expect("phase B disarms");
        let (alive_b, entry_b, exit_b, polls_b) = mailbox.resident_words();
        let mut b_rtts: Vec<f64> = rounds.iter().map(|r| (r.4 - r.1) as f64).collect();
        b_rtts.sort_unstable_by(|a, b| a.total_cmp(b));
        eprintln!(
            "resident_timeline phase B (instrumented kernel): rtt min {:.3} us, med {:.3} us, \
             max {:.3} us; resident words alive {alive_b:#x}, entry {entry_b}, exit {exit_b}, \
             polls {polls_b} ({:.1} polls/ms over the armed span)",
            b_rtts[0] / 1e3,
            b_rtts[ROUNDS / 2] / 1e3,
            b_rtts[ROUNDS - 1] / 1e3,
            if exit_b > entry_b {
                polls_b as f64 / ((exit_b - entry_b) as f64 / 1e6)
            } else {
                0.0
            }
        );

        // ---- pull the ring and the per-sequence stamps through the receiver's context ------
        let ring_entries = layout::INSTR_RING_ENTRIES;
        let mut ring = vec![0u64; ring_entries];
        cuda.with_context(mailbox.context(), || {
            // SAFETY: the host buffer holds the ring's bytes; the source is the window alias
            // plus the fixed ring offset, within the 64 MiB window.
            unsafe {
                cuda.memcpy_dto_h(
                    ring.as_mut_ptr().cast(),
                    mailbox.self_ptr() + layout::INSTR_RING as u64,
                    ring_entries * 8,
                )
            }
        })
        .expect("the stamp ring comes out");
        let mut ev = vec![0u64; layout::INSTR_EV_MAX];
        cuda.with_context(mailbox.context(), || {
            // SAFETY: the host buffer holds the stamp area's bytes; the source is the window
            // alias plus the fixed ev offset, within the window.
            unsafe {
                cuda.memcpy_dto_h(
                    ev.as_mut_ptr().cast(),
                    mailbox.self_ptr() + layout::INSTR_EV as u64,
                    layout::INSTR_EV_MAX * 8,
                )
            }
        })
        .expect("the per-sequence stamps come out");

        // ---- the kernel-side inter-poll gap histogram --------------------------------------
        let covered = (polls_b as usize).min(ring_entries);
        let first = polls_b as usize - covered; // chronological stamps ring[i & mask]
        let mask = ring_entries - 1;
        let mut gaps: Vec<u64> = Vec::with_capacity(covered.saturating_sub(1));
        let mut prev = None;
        for i in first..(first + covered) {
            let t = ring[i & mask];
            if let Some(p) = prev {
                gaps.push(t.saturating_sub(p));
            }
            prev = Some(t);
        }
        gaps.sort_unstable();
        assert!(gaps.len() > 100, "the ring covered {covered} polls; too few stamps");
        let buckets: [(&str, u64); 9] = [
            ("<=2us", 2048),
            ("<=4us", 4096),
            ("<=8us", 8192),
            ("<=16us", 16384),
            ("<=32us", 32768),
            ("<=64us", 65536),
            ("<=128us", 131072),
            ("<=256us", 262144),
            (">256us", u64::MAX),
        ];
        let mut counts = [0usize; 9];
        for gap in &gaps {
            for (i, (_, bound)) in buckets.iter().enumerate() {
                if *gap <= *bound {
                    counts[i] += 1;
                    break;
                }
            }
        }
        let bucket_text: String = buckets
            .iter()
            .zip(counts.iter())
            .map(|((name, _), count)| format!("{name}={count}"))
            .collect::<Vec<_>>()
            .join(" ");
        let med_gap = gaps[gaps.len() / 2];
        let n_over_10 = gaps.iter().filter(|g| **g > 10_240).count();
        let n_over_100 = gaps.iter().filter(|g| **g > 102_400).count();
        let max_gap = gaps.last().copied().unwrap_or(0);
        eprintln!(
            "resident_timeline kernel ring: {covered} stamps of {polls_b} polls covered; \
             inter-poll gap med {med_gap} ns ({} ticks), >10 us: {n_over_10}, >100 us: \
             {n_over_100}, max {max_gap} ns; histogram {bucket_text}",
            med_gap / 1024
        );

        // ---- per round: kernel first-sight lag against the host's store (anchor round 1) --
        eprintln!(
            "resident_timeline per-round: seq | host rtt us | reads | kernel-sight lag us \
             (ev[seq] minus host store, anchored at round 1) | kernel rtt us (ev[seq+1]-ev[seq])"
        );
        let anchor_store = rounds[0].1;
        let anchor_ev = ev[rounds[0].0 as usize];
        for (k, (seq, t0, _t_sent, landed, t_ack, reads, _)) in rounds.iter().enumerate() {
            let seen = ev[*seq as usize];
            let lag = if seen > 0 && anchor_ev > 0 {
                ((seen as i128 - anchor_ev as i128) - (*t0 as i128 - anchor_store as i128)) as f64 / 1e3
            } else {
                f64::NAN
            };
            let kernel_rtt = if k + 1 < rounds.len() {
                let next_seen = ev[rounds[k + 1].0 as usize];
                if next_seen > seen {
                    (next_seen - seen) as f64 / 1e3
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            eprintln!(
                "resident_timeline round {seq}: host rtt {:.3} us (store->ack; doorbell landed \
                 {} ns after the send), {reads} ack probes, kernel-sight lag {lag:.3} us, \
                 kernel rtt {kernel_rtt:.3} us",
                (*t_ack - *t0) as f64 / 1e3,
                landed.saturating_sub(*_t_sent)
            );
        }

        // ---- the host probe ring: read cost and host gaps ----------------------------------
        let mut probe_gaps: Vec<u64> = Vec::with_capacity(probe.len());
        for w in probe.windows(2) {
            probe_gaps.push(w[1].saturating_sub(w[0]));
        }
        probe_gaps.sort_unstable();
        let across_round = probe_gaps
            .iter()
            .filter(|g| **g > 100_000) // >100 us: a gap that spans a round boundary or a host stall
            .count();
        eprintln!(
            "resident_timeline host probes: {} timestamps; inter-probe min {} ns, med {} ns, \
             p90 {} ns, max {} ns; gaps >100 us: {across_round} (round boundaries + host stalls)",
            probe.len(),
            probe_gaps[0],
            probe_gaps[probe_gaps.len() / 2],
            probe_gaps[probe_gaps.len() * 9 / 10],
            probe_gaps.last().copied().unwrap_or(0)
        );
        // the biggest ten gaps with their index, so a host stall is attributable
        let mut by_gap: Vec<(usize, u64)> = probe_gaps.iter().enumerate().map(|(i, g)| (i, *g)).collect();
        by_gap.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.1));
        let top: String = by_gap
            .iter()
            .take(10)
            .map(|(i, g)| format!("#{i}={g}ns"))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("resident_timeline host probes top gaps: {top}");

        // ---- the payload read-out microbench (the mailbox is disarmed; the slot is static) --
        // The suspect: poll_recv's payload take reads the slot one BYTE per volatile read
        // through the WC lane, where every read is a PCIe transaction (~0.7 us here). The
        // candidates, timed on 256 B (this mailbox's slot): per byte, per u32, per u64, per
        // u128 (x86: one 16-byte load each), and one memcpy_dto_h through the context.
        let mut slot = vec![0u8; 256];
        cuda.with_context(mailbox.context(), || {
            // SAFETY: the host buffer is 256 bytes; the source is the window alias's payload
            // area, 256 bytes, within the window.
            unsafe { cuda.memcpy_dto_h(slot.as_mut_ptr().cast(), mailbox.self_ptr() + 64, 256) }
        })
        .expect("the slot copies out for the microbench");
        let bench_rounds = 300;
        let med_of = |mut v: Vec<f64>| {
            v.sort_unstable_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        // SAFETY (all four mmap variants): the mailbox still owns its mapping (dropped below),
        // offsets 64..320 are the payload area within the mapping.
        let t_byte = {
            let base = mailbox_payload_base(&mailbox);
            let mut v = Vec::with_capacity(bench_rounds);
            for _ in 0..bench_rounds {
                let t = mono_ns();
                let mut sink = 0u8;
                for i in 0..256 {
                    sink ^= unsafe { base.add(i).read_volatile() };
                }
                let d = mono_ns() - t;
                v.push(d as f64);
                std::hint::black_box(sink);
            }
            med_of(v)
        };
        let t_u32 = {
            let base = mailbox_payload_base(&mailbox);
            let mut v = Vec::with_capacity(bench_rounds);
            for _ in 0..bench_rounds {
                let t = mono_ns();
                let mut sink = 0u32;
                let words = base.cast::<u32>();
                for i in 0..64 {
                    sink ^= unsafe { words.add(i).read_volatile() };
                }
                let d = mono_ns() - t;
                v.push(d as f64);
                std::hint::black_box(sink);
            }
            med_of(v)
        };
        let t_u64 = {
            let base = mailbox_payload_base(&mailbox);
            let mut v = Vec::with_capacity(bench_rounds);
            for _ in 0..bench_rounds {
                let t = mono_ns();
                let mut sink = 0u64;
                let words = base.cast::<u64>();
                for i in 0..32 {
                    sink ^= unsafe { words.add(i).read_volatile() };
                }
                let d = mono_ns() - t;
                v.push(d as f64);
                std::hint::black_box(sink);
            }
            med_of(v)
        };
        let t_u128 = {
            let base = mailbox_payload_base(&mailbox);
            let mut v = Vec::with_capacity(bench_rounds);
            for _ in 0..bench_rounds {
                let t = mono_ns();
                let mut sink = 0u128;
                let words = base.cast::<u128>();
                for i in 0..16 {
                    sink ^= unsafe { words.add(i).read_volatile() };
                }
                let d = mono_ns() - t;
                v.push(d as f64);
                std::hint::black_box(sink);
            }
            med_of(v)
        };
        let t_memcpy = {
            let mut v = Vec::with_capacity(bench_rounds);
            for _ in 0..bench_rounds {
                let t = mono_ns();
                cuda.with_context(mailbox.context(), || {
                    // SAFETY: as the copy above: 256 bytes each side.
                    unsafe { cuda.memcpy_dto_h(slot.as_mut_ptr().cast(), mailbox.self_ptr() + 64, 256) }
                })
                .expect("the microbench memcpy");
                v.push((mono_ns() - t) as f64);
            }
            med_of(v)
        };
        eprintln!(
            "resident_timeline payload read-out of 256 B: byte reads {:.3} us, u32 {:.3} us, \
             u64 {:.3} us, u128 {:.3} us, memcpy_dto_h (with ctx swap) {:.3} us",
            t_byte / 1e3,
            t_u32 / 1e3,
            t_u64 / 1e3,
            t_u128 / 1e3,
            t_memcpy / 1e3
        );

        // ---- phase C: the productized kernel again, 20 rounds (the control still controls) --
        mailbox.arm().expect("the productized kernel re-arms");
        let mut c_rtts = Vec::with_capacity(20);
        for k in 0..20 {
            let seq = (k + 1) as u32;
            let payload = mailbox_round_bytes(seq, 256);
            let t0 = Instant::now();
            mailbox.host_send(&payload).expect("the send");
            let (got_seq, got) = mailbox
                .poll_recv(Duration::from_secs(5))
                .expect("the receiver side acks");
            c_rtts.push(t0.elapsed().as_nanos() as f64);
            assert_eq!(got_seq, seq);
            assert_eq!(got, payload, "phase C sequence {seq} came back byte-exact");
        }
        mailbox.disarm().expect("phase C disarms");
        c_rtts.sort_unstable_by(|a, b| a.total_cmp(b));
        eprintln!(
            "resident_timeline phase C (productized again): rtt med {:.3} us, max {:.3} us",
            c_rtts[10] / 1e3,
            c_rtts[19] / 1e3
        );

        // ---- the context/stream audit of this process (Stage 2) ----------------------------
        cuda.audit_dump();
        drop(mailbox);
        drop(pool);
    }

    /// The mailbox's host view of the payload area, for the diagnostic microbench only (the
    /// mapping is the mailbox's own; the caller must hold the mailbox and read only while the
    /// receiver side is disarmed).
    fn mailbox_payload_base(mailbox: &Mailbox) -> *mut u8 {
        mailbox.payload_view_for_bench()
    }
}
