//! The mailbox: a small-message doorbell from the host CPU of one machine to the GPU the window
//! belongs to, in two arming modes. It is the X15/X16 experiments of the peer-DMA phase as a
//! library: a window of the receiver's own video memory (the pool's dedicated mailbox window,
//! exported by the receiver through Vulkan and imported into its own primary context through the
//! 0x09 wrap), a doorbell/payload/ack word layout in it, the host writer that reaches the memory
//! through its mmap of the raw dma-buf with posted WC stores (E6's recipe), and a receiver side
//! that consumes the doorbell either with a persistent kernel that polls its own VRAM
//! ([`MailboxMode::ResidentPoll`], the X15 shape) or with a per-message
//! `cuStreamWaitValue32`/`cuStreamWriteValue32` pair queued on a stream
//! ([`MailboxMode::StreamWaitValue`], the X16 shape, the batch-memop family of CUDA 11.3+).
//!
//! The measured facts these modes carry (this machine, GTX 1070 + RTX 3060, receiver = the 3060,
//! host-writer to GPU-receiver; `/tmp/pdp-e1/x15/` and `/tmp/pdp-e1/x16/`):
//!
//! - ResidentPoll: one-way 0.845 us, RTT median 1.579 us doorbell-only (X15 P3, 100 rounds); the
//!   kernel holds one SM of the receiver while armed. The X16 run 5 confirmed the held SM with a
//!   saturating busy kernel (grid 2x SMs, 768 threads a block: the wall time of the full grid
//!   doubles while the resident kernel runs) — the contrast arm; the WaitValue arm showed no
//!   doubling.
//! - StreamWaitValue: RTT median 3.74 us (X16 run 5, variant E — the pure memop pair, 200 slow
//!   rounds, 3.017..3.76 us p10..p90), no SM held (the same busy kernel's wall time is unchanged
//!   while a wait on a silent doorbell is armed), and every one-shot wait of a paced burst fired
//!   (500/500 acks). The kernel-in-chain forms (a kernel or a DtoDAsync between the two memops)
//!   measured 4.5..5.9 us RTT and carry a real driver hazard: a chain armed on a far value and
//!   satisfied after idling wedged the stream permanently (X16 run 2, exit 4; reproduced twice in
//!   the diagnostics) — this crate arms only the pure memop pair.
//! - The device-writer direction (a kernel on the peer storing through the BAR1 alias) measured
//!   4.096 us RTT (X15 P4, 100 rounds) — worse than the host writer through every mode, and it
//!   needs the peer alias; v1 does not ship it.
//!
//! The one harness-side number this crate carried wrong for a while: the gated tests first
//! measured ~180-190 us round trips in the cargo process against the ~1.6 us standalone probe,
//! attributed by X17 (the timeline diagnostic of
//! [`gpu_tests`](crate::gpu_tests) and the kernel's stamp ring) to poll_recv's payload take —
//! 256 byte-wide volatile reads through the WC lane, each its own ~0.72 us PCIe transaction
//! (184.5 us for 256 B, measured in the same process where the signal path measured ~2 us end
//! to end). The take is now the driver's carry ([`Mailbox::poll_recv`]); neither the kernel,
//! which polls without a gap past 1.024 us while armed (73,712 stamps, X17), nor the host, nor
//! any scheduling of either was ever slow.
//!
//! v1 scope: host-writer to GPU-receiver only, one slot, sequences 1..=0xfffffffe
//! ([`layout::STOP_SEQ`] is the resident kernel's disarm word), payload at most
//! [`layout::MAX_PAYLOAD_BYTES`] (1 KiB; anything larger goes through [`crate::copy_peer`]).
//! `Mailbox::host_send` refuses while a message is un-polled (single slot: `poll_recv` takes the
//! payload bytes out through the receiver's own view before the next send may overwrite them),
//! so a round trip is one `host_send` plus one `poll_recv` — and the drain discipline that the
//! X15 burst measured as MANDATORY (fire-and-forget without it delivered 0/1000; the 16-line
//! thrash is ~305 ns a message) is built into `host_send`, where a caller cannot leave it out.
//!
//! # Safety of the window
//! The window lives in the [`WindowPool`] (the pool builds and releases it); the mailbox mmaps
//! the dma-buf fd and must be dropped before the pool is released (the fd closes under the
//! mapping otherwise). Both mailbox modes only ever touch the window's own words.

use std::ffi::CString;
use std::time::{Duration, Instant};

use crate::cuda::{
    CU_STREAM_WAIT_VALUE_GEQ, CU_STREAM_WRITE_VALUE_DEFAULT, CUdeviceptr, CUfunction, CUmodule, CUstream, Ctx, Cuda,
    CudaError,
};
use crate::windows::{MissingPrereq, WindowPool};

/// The checked-in fatbin [`mailbox_kernel.cu`](../mailbox_kernel.cu) builds into (sm_61 and
/// sm_86, the two receiver generations of this machine's pair; the resident kernel uses nothing
/// beyond `%globaltimer`, which both have). Rebuild (at the repository root, nvcc = the repo's
/// CUDA 12.9.2 wrapper, the one scripts/nvcc-host keeps off the glibc cospi clash):
/// `/home/ecjon/tmp-cuda129/wbin/nvcc -O3 -gencode arch=compute_61,code=sm_61 -gencode
/// arch=compute_86,code=sm_86 -fatbin crates/vf-xgpu/mailbox_kernel.cu -o
/// crates/vf-xgpu/mailbox.fatbin`
static RESIDENT_FATBIN: &[u8] = include_bytes!("../mailbox.fatbin");

/// The window layout, byte offsets — the one [`mailbox_kernel.cu`](../mailbox_kernel.cu)
/// documents at its top. Every accessor here is a host volatile access through the writer's
/// mmap of the raw dma-buf; the kernel and the stream memops see the same memory through the
/// receiver's own CUDA alias.
pub mod layout {
    /// The u32 doorbell: the sequence the sender posts (monotonic from [`FIRST_SEQ`]; the cyclic
    /// GEQ comparison of the wait mode and the `!= last` test of the resident kernel both treat
    /// it as a ring).
    pub const DOORBELL: usize = 0;
    /// The payload slot, right after the doorbell line.
    pub const PAYLOAD: usize = 64;
    /// The u32 ack: the last sequence the receiver side processed.
    pub const ACK: usize = 4096;
    /// The u64 alive magic the resident kernel writes once at entry (the arming handshake).
    pub const ALIVE: usize = 20480;
    /// The u64 `%globaltimer` stamp of the resident kernel's entry.
    pub const ENTRY: usize = 20488;
    /// The u64 `%globaltimer` stamp of the resident kernel's exit.
    pub const EXIT: usize = 20496;
    /// The u64 count of volatile doorbell loads the resident kernel made.
    pub const POLLS: usize = 20504;
    /// The first line of the 16-line scratch area [`DRAIN_LINES`] of WC thrash hammers after
    /// every doorbell store — the drain that posts the store buffer's fill buffers (X15's
    /// paced-burst discipline; without it nothing posts, 0/1000 deliveries).
    pub const DRAIN: usize = 25600;
    /// The thrash's line count (the measured cost is about 305 ns a message).
    pub const DRAIN_LINES: usize = 16;
    /// The thrash's line stride: 16 distinct cache lines.
    pub const DRAIN_STRIDE: usize = 64;
    /// The payload cap (1 KiB; a larger message goes through [`crate::copy_peer`]).
    pub const MAX_PAYLOAD_BYTES: usize = 1024;
    /// The sequence the resident kernel exits on (the disarm word; never sent by [`crate::mailbox`]).
    pub const STOP_SEQ: u32 = 0xffff_ffff;
    /// The last sequence a sender may post: one below [`STOP_SEQ`].
    pub const LAST_SEQ: u32 = 0xffff_fffe;
    /// The first sequence a sender posts.
    pub const FIRST_SEQ: u32 = 1;
    /// The alive magic (the kernel source's `MBX_MAGIC`).
    pub const ALIVE_MAGIC: u64 = 0x0000_5847_5042_0001;
    /// The spin bound of the receiver-side ack wait (X15's 4M reads; seconds at ~200 ns a read).
    pub const ACK_SPIN_BOUND: u64 = 4_000_000;
    /// The spin bound of the arming alive wait.
    pub const ALIVE_SPIN_BOUND: u64 = 2_000_000;
    /// The diagnostic kernel's stamp ring, byte offset in the window (1 MiB; the productized
    /// layout ends at [`DRAIN`] + 16 lines, so nothing overlaps).
    pub const INSTR_RING: usize = 1 << 20;
    /// The stamp ring's u64 entries (2^19: 4 MiB, wraparound by index mask; at the measured
    /// ~8.5 polls/us that is ~61 s of continuous polling before the oldest stamp is overwritten).
    pub const INSTR_RING_ENTRIES: usize = 1 << 19;
    /// The diagnostic kernel's per-sequence first-sight stamps, byte offset in the window (5 MiB,
    /// just above the ring).
    pub const INSTR_EV: usize = 5 << 20;
    /// The per-sequence stamp slots (sequences 1..4095, slot `MAX-1` = the STOP stamp).
    pub const INSTR_EV_MAX: usize = 4096;
}

/// Which receiver side consumes the doorbell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MailboxMode {
    /// The persistent resident kernel ([`RESIDENT_FATBIN`]) polls the doorbell in its own VRAM:
    /// the measured floor (one-way 0.845 us, RTT median 1.579 us doorbell-only), at the cost of
    /// one SM of the receiver held while armed (confirmed by the saturating busy kernel's
    /// doubled wall time, X16 run 5). The API round trip on top of the signal floor carries the
    /// payload take (see [`Mailbox::poll_recv`]); the strict send-plus-poll round of the gated
    /// tests measured ~180-190 us before X17's fix of the take, ~10 us after it.
    ResidentPoll,
    /// A `cuStreamWaitValue32` (GEQ, the cyclic default) followed by a `cuStreamWriteValue32`
    /// ack is queued on the receiver's mailbox stream per message, before the host stores: no SM
    /// is held while the wait is unsatisfied (the busy kernel's wall time is unchanged while
    /// armed, X16 run 5), at RTT median 3.74 us (X16 run 5, 200 rounds). Only the pure memop
    /// pair is used: a kernel or a DtoD between the two memops measured 4.5..5.9 us and can
    /// wedge the stream permanently when satisfied after idling (X16 run 2 and both
    /// diagnostics).
    StreamWaitValue,
}

/// A failed mailbox operation.
#[derive(Debug)]
pub enum MailboxError {
    /// A CUDA call failed (the load, the launch, the memops, the syncs).
    Cuda(CudaError),
    /// An ioctl, mmap or other OS operation failed.
    Io(String),
    /// A window prerequisite failed (the pool's assembly).
    Prereq(MissingPrereq),
    /// The configuration was refused before anything was opened.
    Config(String),
    /// The payload did not fit the configured slot ([`layout::MAX_PAYLOAD_BYTES`] at most).
    PayloadTooLong { len: usize, max: usize },
    /// [`Mailbox::arm`] (or a re-arm after [`Mailbox::disarm`]) has not happened.
    NotArmed,
    /// The previous message's payload was not [`Mailbox::poll_recv`]-taken yet: the slot is
    /// single, and sending now would overwrite unread bytes.
    UnpolledMessage { seq: u32 },
    /// Nothing is waiting to be received (`host_send` was never called, or every sent message
    /// was already taken).
    Idle,
    /// The receiver side did not reach the waited-for sequence within the bound (the ack spin
    /// hit [`layout::ACK_SPIN_BOUND`], or `timeout` expired in [`Mailbox::poll_recv`]).
    Timeout { waiting_for: u32, waited: Duration },
    /// The sender posted [`layout::LAST_SEQ`]; the doorbell has nowhere higher to go.
    SequenceExhausted,
}

impl std::fmt::Display for MailboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MailboxError::Cuda(e) => write!(f, "{e}"),
            MailboxError::Prereq(e) => write!(f, "{e}"),
            MailboxError::Io(what) => write!(f, "{what}"),
            MailboxError::Config(what) => write!(f, "{what}"),
            MailboxError::PayloadTooLong { len, max } => {
                write!(f, "payload of {len} bytes does not fit the {max}-byte slot")
            }
            MailboxError::NotArmed => write!(f, "the mailbox is not armed (arm first)"),
            MailboxError::UnpolledMessage { seq } => write!(
                f,
                "sequence {seq} is still in the slot: poll_recv takes it before the next \
                 host_send (single-slot mailbox)"
            ),
            MailboxError::Idle => write!(f, "nothing sent, or everything already taken"),
            MailboxError::Timeout { waiting_for, waited } => write!(
                f,
                "the receiver side never reached sequence {waiting_for} within {waited:?} \
                 (spin only)"
            ),
            MailboxError::SequenceExhausted => write!(
                f,
                "the doorbell reached its last sequence {}; disarm and re-arm to restart",
                layout::LAST_SEQ
            ),
        }
    }
}

impl std::error::Error for MailboxError {}

impl From<CudaError> for MailboxError {
    fn from(e: CudaError) -> Self {
        MailboxError::Cuda(e)
    }
}

impl From<MissingPrereq> for MailboxError {
    fn from(e: MissingPrereq) -> Self {
        MailboxError::Prereq(e)
    }
}

/// The payload slot's size in bytes, checked once at open.
pub fn checked_payload_bytes(payload_bytes: usize) -> Result<usize, MailboxError> {
    if payload_bytes == 0 || payload_bytes > layout::MAX_PAYLOAD_BYTES {
        return Err(MailboxError::Config(format!(
            "the payload slot is 1..={} bytes (payload_bytes = {payload_bytes})",
            layout::MAX_PAYLOAD_BYTES
        )));
    }
    Ok(payload_bytes)
}

/// One mailbox over one pool window: `open` (window from the pool, mode, payload slot), `arm`
/// (idempotent), `host_send` (the host WC write path with the built-in drain), `poll_recv` (the
/// receiver's pull through its own view), `disarm`, and teardown on `Drop`.
///
/// The mailbox is a strict per-message handshake by construction (single slot): `host_send`
/// refuses while a message is un-polled, so the byte-exactness of `poll_recv` does not depend on
/// the caller's pacing. Pipelined bulk transfer is [`crate::copy_peer`]'s business, not this
/// API's.
pub struct Mailbox {
    mode: MailboxMode,
    payload_bytes: usize,
    receiver: usize,
    cuda: &'static Cuda,
    context: Ctx,
    stream: CUstream,
    /// The window's SELF alias in the receiver's context: the address of the doorbell word, and
    /// the base of everything the kernel and the memops touch.
    self_ptr: CUdeviceptr,
    /// The host's view of the whole window (the mmap of the raw dma-buf fd, E6's recipe).
    map: *mut u8,
    map_bytes: usize,
    /// The resident kernel's module and function (ResidentPoll mode, loaded at arm).
    module: Option<CUmodule>,
    resident: Option<CUfunction>,
    /// The last sequence handed to the doorbell (0 before the first send).
    seq: u32,
    /// The last sequence whose payload `poll_recv` took.
    polled: u32,
    armed: bool,
}

// SAFETY: the mailbox's fields are driver handles, a device pointer of the receiver's context
// and a private mmap; no interior mutability beyond the volatile window words, whose ordering
// the API's discipline (arm, send, poll, disarm, one mailbox at a time per thread) covers, as
// any CUDA program's would. The driver API is thread-safe; which context is current to which
// thread is the caller's discipline, as everywhere in this crate.
unsafe impl Send for Mailbox {}

impl Mailbox {
    /// Opens the mailbox for `receiver` (one of the pool's two devices, and the window's
    /// exporter): the pool builds the dedicated mailbox window (pinned to this receiver for the
    /// life of the pool), the host mmaps the raw dma-buf, and a mailbox stream is made in the
    /// receiver's primary context. The window state is zeroed through the mmap (doorbell, ack,
    /// stamps), ending with a READ of the doorbell word — x86's TSO retires that load only after
    /// the stores before it have drained, so nothing downstream sees a stale word (the X15
    /// discipline).
    pub fn open(
        pool: &mut WindowPool,
        receiver: usize,
        mode: MailboxMode,
        payload_bytes: usize,
    ) -> Result<Mailbox, MailboxError> {
        let payload_bytes = checked_payload_bytes(payload_bytes)?;
        let cuda = pool.device(receiver)?.cuda();
        let context = pool.device(receiver)?.context;
        let (self_ptr, dmabuf_fd, window_bytes) = {
            let window = pool.mailbox_window(receiver)?;
            let alias = window
                .self_alias
                .as_ref()
                .ok_or_else(|| MailboxError::Io("the pool window has no self alias".to_string()))?;
            let fd = window
                .dmabuf_fd()
                .ok_or_else(|| MailboxError::Io("the pool window has no dma-buf fd".to_string()))?;
            (alias.ptr, fd, window.bytes)
        };
        // SAFETY: `dmabuf_fd` is the window's export fd, valid while the pool lives; `mmap` of
        // the whole export makes the host WC view the E6 recipe describes. The Mailbox munmaps
        // before anything closes the fd (its Drop runs first when the caller drops it before the
        // pool, the documented order).
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                window_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                dmabuf_fd,
                0,
            )
        };
        if map == libc::MAP_FAILED {
            return Err(MailboxError::Io(format!(
                "mmap of the window's dma-buf fd {dmabuf_fd} ({} bytes): {}",
                window_bytes,
                std::io::Error::last_os_error()
            )));
        }
        let stream = cuda.with_context(context, || cuda.stream_create())?;
        let mut mailbox = Mailbox {
            mode,
            payload_bytes,
            receiver,
            cuda,
            context,
            stream,
            self_ptr,
            map: map.cast(),
            map_bytes: window_bytes,
            module: None,
            resident: None,
            seq: 0,
            polled: 0,
            armed: false,
        };
        mailbox.reset_window_state();
        Ok(mailbox)
    }

    /// The mode.
    pub fn mode(&self) -> MailboxMode {
        self.mode
    }

    /// The payload slot's size.
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// The receiver's pool ordinal.
    pub fn receiver(&self) -> usize {
        self.receiver
    }

    /// The window's SELF-alias device pointer in the receiver's context: where the doorbell
    /// (offset [`layout::DOORBELL`]) and the ack live from the receiver side. Diagnostics and
    /// driver-side writes.
    pub fn self_ptr(&self) -> CUdeviceptr {
        self.self_ptr
    }

    /// The receiver's primary context (diagnostics; e.g. a driver-side write of the doorbell).
    pub fn context(&self) -> Ctx {
        self.context
    }

    /// The host view of the payload slot's first byte (the mmap of the raw dma-buf plus the
    /// fixed [`layout::PAYLOAD`] offset). Diagnostic apparatus: the gated GPU tests time the
    /// payload read-out shapes against it; the mailbox must outlive the returned pointer's
    /// use and the receiver side be quiescent (as the tests' discipline already is).
    #[doc(hidden)]
    pub fn payload_view_for_bench(&self) -> *mut u8 {
        // SAFETY: fixed layout offset within the mapping this mailbox owns.
        unsafe { self.map.add(layout::PAYLOAD) }
    }

    /// The last sequence sent (0 before the first).
    pub fn sent_seq(&self) -> u32 {
        self.seq
    }

    /// The last sequence whose payload was taken.
    pub fn polled_seq(&self) -> u32 {
        self.polled
    }

    /// The ack word as the host sees it right now (through the mmap; a snapshot, not a wait).
    pub fn acked_seq(&self) -> u32 {
        self.read_ack()
    }

    /// The doorbell word as the host sees it right now (through the mmap; a snapshot, not a
    /// wait). After `host_send`, a read here is the host's own view of its own posted store.
    pub fn doorbell_seq(&self) -> u32 {
        // SAFETY: the doorbell offset is a fixed layout constant.
        unsafe { self.read_u32(layout::DOORBELL) }
    }

    /// The resident kernel's health words through the mmap: `(alive, entry stamp, exit stamp,
    /// poll count)` — the poll count against the entry/exit span says how fast the kernel polls
    /// its own VRAM, and a zero alive says it has not come up (or has been stopped). Meaningful
    /// in [`MailboxMode::ResidentPoll`]; the memop mode never writes them.
    pub fn resident_words(&self) -> (u64, u64, u64, u64) {
        // SAFETY: fixed layout offsets within the mapping.
        unsafe {
            (
                self.read_u64(layout::ALIVE),
                self.read_u64(layout::ENTRY),
                self.read_u64(layout::EXIT),
                self.read_u64(layout::POLLS),
            )
        }
    }

    /// Zeroes the window's words through the mmap and ends with a doorbell READ (the TSO
    /// discipline of the X15 reset).
    fn reset_window_state(&mut self) {
        // SAFETY: the mapping is `map_bytes` long and every offset here is fixed well below
        // that; the volatile accesses are word-sized.
        unsafe {
            self.write_u32(layout::DOORBELL, 0);
            self.write_u32(layout::ACK, 0);
            self.write_u64(layout::ALIVE, 0);
            self.write_u64(layout::ENTRY, 0);
            self.write_u64(layout::EXIT, 0);
            self.write_u64(layout::POLLS, 0);
            let _ = self.read_u32(layout::DOORBELL);
        }
        self.seq = 0;
        self.polled = 0;
    }

    /// Arms the receiver side: ResidentPoll loads the fatbin module, launches the persistent
    /// kernel (one block, one thread, on the mailbox stream) and waits for the alive magic;
    /// StreamWaitValue has nothing to queue yet (the wait/ack pair goes out with every
    /// [`Mailbox::host_send`], before the stores). Idempotent: arming an armed mailbox is a
    /// no-op. A re-arm after [`Mailbox::disarm`] restarts the sequence space at
    /// [`layout::FIRST_SEQ`].
    pub fn arm(&mut self) -> Result<(), MailboxError> {
        if self.armed {
            return Ok(());
        }
        self.reset_window_state();
        match self.mode {
            MailboxMode::ResidentPoll => {
                self.arm_resident("vf_xgpu_mailbox_resident")?;
            }
            MailboxMode::StreamWaitValue => {}
        }
        self.armed = true;
        Ok(())
    }

    /// Arms the receiver side with the DIAGNOSTIC kernel
    /// (`vf_xgpu_mailbox_resident_instr`, the productized loop plus a `%globaltimer` stamp
    /// ring it writes into the window: [`layout::INSTR_RING`], [`layout::INSTR_EV`]). Same
    /// stream, same launch shape, same handshake as [`Mailbox::arm`]; the productized arm and
    /// kernel are untouched. Diagnostic apparatus for the resident timeline (the gated GPU
    /// tests pull the ring and histogram the inter-poll gaps); not for callers — the
    /// instrumented kernel does the same mailbox work ~50 ns/poll slower while armed.
    #[doc(hidden)]
    pub fn arm_instr(&mut self) -> Result<(), MailboxError> {
        if self.armed {
            return Ok(());
        }
        self.reset_window_state();
        match self.mode {
            MailboxMode::ResidentPoll => {
                self.arm_resident("vf_xgpu_mailbox_resident_instr")?;
            }
            MailboxMode::StreamWaitValue => {}
        }
        self.armed = true;
        Ok(())
    }

    /// The ResidentPoll arm shared by [`Mailbox::arm`] and [`Mailbox::arm_instr`]: load the
    /// fatbin, get `symbol`, launch it (one block, one thread, the mailbox stream), wait for
    /// the alive magic through the mmap. The caller has already reset the window state and
    /// checked `armed`.
    fn arm_resident(&mut self, symbol: &str) -> Result<(), MailboxError> {
        let cuda = self.cuda;
        let context = self.context;
        // A re-arm (diagnostic instrumented kernel after a disarm) unloads the previous
        // module first: the previous kernel has exited (disarm synced the stream), so the
        // unload is safe, and the module field holds one live module at a time.
        if let Some(old) = self.module.take() {
            let _ = cuda.with_context(context, || {
                // SAFETY: a live module of this context whose kernel exited at the disarm.
                unsafe { cuda.module_unload(old) }
            });
        }
        let module = cuda.with_context(context, || cuda.module_load_data(RESIDENT_FATBIN))?;
        let resident = cuda.with_context(context, || {
            // SAFETY: `module` was just loaded into this context, and the fatbin carries
            // both resident symbols (the checked-in source is the record).
            unsafe { cuda.module_get_function(module, &CString::new(symbol).expect("no interior nul")) }
        })?;
        cuda.with_context(context, || {
            // SAFETY: `resident` is a live function of this context; the one parameter
            // is a u32 pointer value (the window alias), copied at enqueue.
            unsafe {
                let mut win: CUdeviceptr = self.self_ptr;
                let mut params: [*mut core::ffi::c_void; 1] = [std::ptr::addr_of_mut!(win).cast()];
                cuda.launch_kernel(resident, [1, 1, 1], [1, 1, 1], 0, self.stream, params.as_mut_ptr())
            }
        })?;
        // the alive handshake through the mmap (spin only, the X15 bound)
        let mut seen = false;
        for _ in 0..layout::ALIVE_SPIN_BOUND {
            // SAFETY: fixed offset within the mapping.
            if unsafe { self.read_u64(layout::ALIVE) } == layout::ALIVE_MAGIC {
                seen = true;
                break;
            }
        }
        if !seen {
            // disarm what launched (the kernel exits on its own only at STOP; the
            // context keeps the orphan polling — drop it cleanly)
            let _ = cuda.with_context(context, || {
                // SAFETY: live module of this context, freshly loaded and unusable.
                unsafe { cuda.module_unload(module) }
            });
            self.module = None;
            return Err(MailboxError::Timeout {
                waiting_for: 0,
                waited: Duration::from_secs(1),
            });
        }
        self.module = Some(module);
        self.resident = Some(resident);
        Ok(())
    }

    /// Sends one message: the payload bytes (zero-padded to the slot's size) as WC stores
    /// through the mmap, then the doorbell sequence, then the 16-line drain thrash — the X15
    /// pacing discipline that a caller cannot get wrong, because it is in here. In
    /// [`MailboxMode::StreamWaitValue`] the wait/ack memop pair is queued on the mailbox stream
    /// BEFORE the stores, as X16 armed it. Refuses (and sends nothing) when the mailbox is not
    /// armed, the payload does not fit, the previous message is un-polled, or the sequence space
    /// is exhausted.
    pub fn host_send(&mut self, payload: &[u8]) -> Result<u32, MailboxError> {
        if !self.armed {
            return Err(MailboxError::NotArmed);
        }
        if payload.len() > self.payload_bytes {
            return Err(MailboxError::PayloadTooLong {
                len: payload.len(),
                max: self.payload_bytes,
            });
        }
        if self.seq >= layout::LAST_SEQ {
            return Err(MailboxError::SequenceExhausted);
        }
        if self.polled < self.seq {
            return Err(MailboxError::UnpolledMessage { seq: self.seq });
        }
        let next = self.seq + 1;
        if self.mode == MailboxMode::StreamWaitValue {
            let cuda = self.cuda;
            let context = self.context;
            let (stream, self_ptr) = (self.stream, self.self_ptr);
            cuda.with_context(context, || {
                // SAFETY: the stream and the alias are this context's own; the doorbell/ack
                // offsets are fixed within the mapped window.
                unsafe {
                    cuda.stream_wait_value32(
                        stream,
                        self_ptr + layout::DOORBELL as u64,
                        next,
                        CU_STREAM_WAIT_VALUE_GEQ,
                    )?;
                    cuda.stream_write_value32(
                        stream,
                        self_ptr + layout::ACK as u64,
                        next,
                        CU_STREAM_WRITE_VALUE_DEFAULT,
                    )
                }
            })?;
        }
        // SAFETY: fixed offsets within the mapping; the payload area is `payload_bytes` long.
        unsafe {
            let base = self.map.add(layout::PAYLOAD);
            for (i, byte) in payload.iter().enumerate() {
                base.add(i).write_volatile(*byte);
            }
            for i in payload.len()..self.payload_bytes {
                base.add(i).write_volatile(0);
            }
            self.write_u32(layout::DOORBELL, next);
            for line in 0..layout::DRAIN_LINES {
                self.write_u32(layout::DRAIN + line * layout::DRAIN_STRIDE, next);
            }
        }
        self.seq = next;
        Ok(next)
    }

    /// Receives the message in the slot: waits (spin only, the X15 discipline) until the ack
    /// through the receiver's own view reaches the last sent sequence, then takes the payload
    /// and answers `(sequence, bytes)` (the slot's `payload_bytes`, zero-padded when the sender
    /// wrote less). Refuses with [`MailboxError::Idle`] when nothing is pending.
    ///
    /// The payload take is the driver's own DtoH carry through the receiver's context
    /// (`cuMemcpyDtoH_v2` from the window's self alias, one call): the WC lane of the dma-buf
    /// mmap prices every read as its own PCIe transaction (~0.72 us each on this machine, X17),
    /// so the per-byte volatile read-out of a 256 B slot cost 184.5 us — the whole of the old
    /// in-harness "180 us round trip", which the timeline diagnostic attributed to exactly this
    /// (the kernel-side ring never showed a poll gap past 1.024 us, and the ack was visible to
    /// the first host probe of every round). The carry measured 6.8 us for the same 256 B. If
    /// the carry cannot run (a refused driver call), the take falls back to the widest volatile
    /// reads the lane gives (u64 words, byte tail): 23 us per 256 B — slower, never wrong.
    pub fn poll_recv(&mut self, timeout: Duration) -> Result<(u32, Vec<u8>), MailboxError> {
        if !self.armed {
            return Err(MailboxError::NotArmed);
        }
        if self.seq == 0 || self.polled >= self.seq {
            return Err(MailboxError::Idle);
        }
        let deadline = Instant::now() + timeout;
        let mut spin = 0u64;
        loop {
            if self.read_ack() >= self.seq {
                break;
            }
            spin += 1;
            if spin >= layout::ACK_SPIN_BOUND {
                return Err(MailboxError::Timeout {
                    waiting_for: self.seq,
                    waited: timeout,
                });
            }
            if spin.is_multiple_of(256) && Instant::now() >= deadline {
                return Err(MailboxError::Timeout {
                    waiting_for: self.seq,
                    waited: timeout,
                });
            }
        }
        let mut payload = vec![0u8; self.payload_bytes];
        let cuda = self.cuda;
        let context = self.context;
        let self_ptr = self.self_ptr;
        let bytes = self.payload_bytes;
        let carried = cuda.with_context(context, || {
            // SAFETY: the host buffer is `payload_bytes` long; the source is the window's self
            // alias plus the payload offset, `payload_bytes` bytes, within the mapped window.
            unsafe { cuda.memcpy_dto_h(payload.as_mut_ptr().cast(), self_ptr + layout::PAYLOAD as u64, bytes) }
        });
        if carried.is_err() {
            // SAFETY: fixed offsets within the mapping, the payload area `payload_bytes`
            // long; the u64 words are 8-aligned (PAYLOAD is 64) and the tail is byte-wide.
            unsafe {
                let base = self.map.add(layout::PAYLOAD);
                let words = base.cast::<u64>();
                let whole = payload.len() / 8;
                for i in 0..whole {
                    payload[i * 8..i * 8 + 8].copy_from_slice(words.add(i).read_volatile().to_le_bytes().as_slice());
                }
                for (i, byte) in payload.iter_mut().enumerate().skip(whole * 8) {
                    *byte = base.add(i).read_volatile();
                }
            }
        }
        self.polled = self.seq;
        Ok((self.seq, payload))
    }

    /// Takes the receiver side down: ResidentPoll posts the STOP sequence and waits for its ack
    /// (the kernel exits on it, X15's way), StreamWaitValue drains the stream; both synchronize
    /// the mailbox stream. Idempotent.
    pub fn disarm(&mut self) -> Result<(), MailboxError> {
        if !self.armed {
            return Ok(());
        }
        if self.mode == MailboxMode::ResidentPoll {
            // SAFETY: fixed offset within the mapping.
            unsafe {
                self.write_u32(layout::DOORBELL, layout::STOP_SEQ);
                let _ = self.read_u32(layout::DOORBELL); // the TSO discipline
            }
            let mut acked = false;
            for _ in 0..layout::ACK_SPIN_BOUND {
                if self.read_ack() == layout::STOP_SEQ {
                    acked = true;
                    break;
                }
            }
            if !acked {
                return Err(MailboxError::Timeout {
                    waiting_for: layout::STOP_SEQ,
                    waited: Duration::from_secs(1),
                });
            }
        }
        let cuda = self.cuda;
        let context = self.context;
        let stream = self.stream;
        cuda.with_context(context, || {
            // SAFETY: a live stream of this context, no work being submitted elsewhere.
            unsafe { cuda.stream_sync(stream) }
        })?;
        self.armed = false;
        Ok(())
    }

    // ---- the window words (private, volatile through the mmap) -----------------------------

    // SAFETY (all five): `offset` is a fixed layout constant below `map_bytes`, and the mailbox
    // owns the mapping while it exists.
    unsafe fn read_u32(&self, offset: usize) -> u32 {
        unsafe { self.map.add(offset).cast::<u32>().read_volatile() }
    }

    unsafe fn write_u32(&self, offset: usize, value: u32) {
        unsafe { self.map.add(offset).cast::<u32>().write_volatile(value) }
    }

    unsafe fn read_u64(&self, offset: usize) -> u64 {
        unsafe { self.map.add(offset).cast::<u64>().read_volatile() }
    }

    unsafe fn write_u64(&self, offset: usize, value: u64) {
        unsafe { self.map.add(offset).cast::<u64>().write_volatile(value) }
    }

    fn read_ack(&self) -> u32 {
        // SAFETY: the ack offset is a fixed layout constant.
        unsafe { self.read_u32(layout::ACK) }
    }
}

impl Drop for Mailbox {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.disarm();
        }
        if let Some(module) = self.module.take() {
            let cuda = self.cuda;
            let context = self.context;
            let _ = cuda.with_context(context, || {
                // SAFETY: the module was loaded here at arm and its kernel has exited (disarm
                // synced the stream before this).
                unsafe { cuda.module_unload(module) }
            });
        }
        self.resident = None;
        let cuda = self.cuda;
        let context = self.context;
        let stream = self.stream;
        let _ = cuda.with_context(context, || {
            // SAFETY: a live stream of this context, nothing queued (disarm synced).
            unsafe { cuda.stream_destroy(stream) }
        });
        if !self.map.is_null() {
            // SAFETY: the whole mapping this struct made at open, given back whole.
            unsafe { libc::munmap(self.map.cast(), self.map_bytes) };
            self.map = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda;

    /// The layout stays inside itself: the payload's 1 KiB worst case ends below the ack, the
    /// stamps and the drain area sit in their fixed places, and the constants are the kernel
    /// source's (`mailbox_kernel.cu` is the record of the shared layout).
    #[test]
    #[allow(clippy::assertions_on_constants)]
    fn layout_is_self_consistent() {
        assert!(layout::PAYLOAD.is_multiple_of(64), "the payload begins on a line");
        assert!(
            layout::PAYLOAD + layout::MAX_PAYLOAD_BYTES <= layout::ACK,
            "a full payload slot must end below the ack word"
        );
        assert!(layout::ACK < layout::ALIVE, "the ack word sits below the stamps");
        assert_eq!(layout::ALIVE + 8, layout::ENTRY);
        assert_eq!(layout::ENTRY + 8, layout::EXIT);
        assert_eq!(layout::EXIT + 8, layout::POLLS);
        assert!(layout::POLLS < layout::DRAIN, "the drain lines sit above the stamps");
        assert_eq!(
            layout::DRAIN + layout::DRAIN_LINES * layout::DRAIN_STRIDE,
            26624,
            "the drain is 16 lines of 64 bytes at 25600 (the probe's scratch+1024)"
        );
        assert_eq!(layout::STOP_SEQ, u32::MAX);
        assert_eq!(layout::LAST_SEQ, u32::MAX - 1);
        assert_eq!(layout::FIRST_SEQ, 1);
        assert_eq!(layout::ALIVE_MAGIC, 0x0000_5847_5042_0001);
    }

    /// The modes are distinct and name their trade (the doc's measured facts are the record).
    #[test]
    fn modes_are_distinct() {
        assert_ne!(MailboxMode::ResidentPoll, MailboxMode::StreamWaitValue);
        let mode = MailboxMode::ResidentPoll;
        let copied = mode;
        assert!(matches!(copied, MailboxMode::ResidentPoll));
        let debug = format!("{mode:?}");
        assert!(debug.contains("Resident"), "{debug}");
    }

    /// The payload slot's size check: 0 and over-cap refused, in-range passed through.
    #[test]
    fn payload_bytes_are_checked() {
        assert!(matches!(checked_payload_bytes(0), Err(MailboxError::Config(_))));
        assert!(matches!(
            checked_payload_bytes(layout::MAX_PAYLOAD_BYTES + 1),
            Err(MailboxError::Config(_))
        ));
        assert_eq!(checked_payload_bytes(1).expect("1 byte fits"), 1);
        assert_eq!(
            checked_payload_bytes(layout::MAX_PAYLOAD_BYTES).expect("the cap fits"),
            layout::MAX_PAYLOAD_BYTES
        );
    }

    /// The errors read as their own words.
    #[test]
    fn errors_read_as_words() {
        let e = MailboxError::PayloadTooLong { len: 2048, max: 1024 };
        assert_eq!(e.to_string(), "payload of 2048 bytes does not fit the 1024-byte slot");
        let e = MailboxError::UnpolledMessage { seq: 7 };
        assert!(
            e.to_string().contains("poll_recv"),
            "the single-slot word names the way out: {e}"
        );
        let e = MailboxError::Timeout {
            waiting_for: 9,
            waited: Duration::from_millis(5),
        };
        assert!(e.to_string().contains("9"), "{e}");
        assert!(matches!(MailboxError::Idle.to_string(), _));
        let cuda = MailboxError::Cuda(CudaError {
            code: 201,
            name: cuda::error_name(201),
            what: "cuCtxSetCurrent".into(),
        });
        assert!(cuda.to_string().contains("CUDA_ERROR_INVALID_CONTEXT"));
    }
}
