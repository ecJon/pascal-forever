/* vf-xgpu's mailbox resident kernel: the ResidentPoll mode of crates/vf-xgpu/src/mailbox.rs.
 * One block, one thread, persistent until the STOP sequence (0xffffffff) appears in the
 * doorbell. Everything it touches is the window's SELF alias — the receiver card's own video
 * memory as mapped into its primary context through the 0x09 NVKMS wrap — so every poll is a
 * local read with no PCIe round trip. The host CPU writes the doorbell through its mmap of the
 * raw dma-buf (posted WC stores over BAR1, the fill buffers drained by the API's 16-line
 * thrash); this kernel's volatile load sees it, and the ack store is what `poll_recv`
 * spin-reads through the same mmap.
 *
 * Single-slot semantics (v1): the kernel does NOT copy the payload anywhere. The payload lives
 * at its fixed window offset until the sender's next `host_send`, and `Mailbox::poll_recv`
 * reads it through the receiver's own view after the ack for its sequence is out — the sender
 * cannot overwrite an unread payload because `host_send` refuses while a message is
 * un-polled. The doorbell-only shape is also the measured one: the X15 experiment's P3
 * (doorbell-only persistent kernel) gave 0.845 us one-way / 1.579 us RTT medians on this
 * machine, and its P2 (with a 256 B copy into per-sequence slots) gave 3.018 us RTT — the copy
 * is measurement apparatus, not mailbox work (/tmp/pdp-e1/x15/, x15-run1.log).
 *
 * Window layout (byte offsets, shared with the host side in src/mailbox.rs):
 *      0  doorbell  u32 sequence (monotonic 1..; 0xffffffff = STOP: exit after acking it)
 *     64  payload   1..1024 B (the sender's bytes, host-written before every doorbell store)
 *   4096  ack       u32 last sequence processed (the receiver-side wait word)
 *  20480  alive     u64 magic written once at entry (the arming handshake)
 *  20488  entry     u64 %globaltimer at entry
 *  20496  exit      u64 %globaltimer at exit
 *  20504  polls     u64 volatile doorbell loads made over the whole run
 *  25600  drain     16 lines the host's WC thrash hammers (never read here)
 *
 *  1 MiB  ring      the diagnostic kernel's u64 %globaltimer stamps, one per poll iteration,
 *                    2^19 entries (4 MiB, wraparound by index mask; both arches' %globaltimer
 *                    ticks at 1.024 us, so a deschedule shows as a many-tick gap)
 *  5 MiB  ev        the diagnostic kernel's per-sequence u64 %globaltimer stamp at the FIRST
 *                    poll that observed the sequence (4096 slots; slot 4095 = STOP)
 *
 * The host must zero the window's doorbell and ack (and end with a READ of the doorbell word,
 * the TSO discipline) before launching this kernel.
 *
 * Rebuild (the command that produced the checked-in mailbox.fatbin, run at the repository root;
 * nvcc is the repo's wrapper over the CUDA 12.9.2 toolkit, the one scripts/nvcc-host exists to
 * keep off the glibc cospi clash):
 *   /home/ecjon/tmp-cuda129/wbin/nvcc -O3 -gencode arch=compute_61,code=sm_61 \
 *       -gencode arch=compute_86,code=sm_86 -fatbin crates/vf-xgpu/mailbox_kernel.cu \
 *       -o crates/vf-xgpu/mailbox.fatbin
 * Both receiver generations of the machine pair are carried (the GTX 1070 is sm_61, the RTX
 * 3060 sm_86); the kernel uses nothing beyond %globaltimer, which both have.
 */
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

#define MBX_OFF_DB    0u
#define MBX_OFF_ACK   4096u
#define MBX_OFF_ALIVE 20480u
#define MBX_OFF_ENTRY 20488u
#define MBX_OFF_EXIT  20496u
#define MBX_OFF_POLLS 20504u
#define MBX_MAGIC     0x0000584750420001ULL
#define MBX_STOP_SEQ  0xffffffffu

__device__ __forceinline__ u64 mbx_globaltimer(void) {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* The poll loop's load and the ack store are `volatile` (their SASS lowering, checked with
 * cuobjdump on the checked-in fatbin: sm_86 -> LDG.E.STRONG.SYS / STG.E.WT, sm_61 -> LDG.E.CV /
 * STG.E.STRONG.SYS). An attempt to pin `ld.global.sys.u32` by inline asm was refused by ptxas
 * for both compute_61 and compute_86 ("Modifier '.sys' requires memory order with 'ld'
 * instruction") — nvcc's own volatile lowering is the best available form per arch, and the
 * sm_86 form is the one the X15 kernel's 1.6 us RTT ran with. */
__device__ __forceinline__ u32 mbx_load_sys(const volatile u32* p) {
    return *p;
}

__device__ __forceinline__ void mbx_store_sys(volatile u32* p, u32 v) {
    *p = v;
}

extern "C" __global__ void vf_xgpu_mailbox_resident(u32* win) {
    volatile u32* db = (volatile u32*)win;
    volatile u32* ack = (volatile u32*)((u8*)win + MBX_OFF_ACK);
    volatile u64* alive = (volatile u64*)((char*)win + MBX_OFF_ALIVE);
    volatile u64* entry = (volatile u64*)((char*)win + MBX_OFF_ENTRY);
    volatile u64* exit = (volatile u64*)((char*)win + MBX_OFF_EXIT);
    volatile u64* polls = (volatile u64*)((char*)win + MBX_OFF_POLLS);

    u64 n_polls = 0;
    u32 last = 0;
    *entry = mbx_globaltimer();
    *alive = MBX_MAGIC;
    for (;;) {
        u32 seq = mbx_load_sys(db);
        n_polls++;
        if (seq != last) {
            if (seq == MBX_STOP_SEQ) {
                mbx_store_sys(ack, seq);
                break;
            }
            mbx_store_sys(ack, seq);
            last = seq;
        }
    }
    *polls = n_polls;
    *exit = mbx_globaltimer();
}

/* ---- the diagnostic twin ---------------------------------------------------------------------------
 * vf_xgpu_mailbox_resident_instr: the SAME loop as the productized kernel above, with two
 * writes per iteration that record its own timeline into the window (the ring and the ev
 * stamps of the layout block above). It exists for one question the host cannot ask from
 * outside: WHILE a round's ack wait runs, is this kernel running and polling (stamps
 * continuous), descheduled (a many-tick gap in the stamps), or polling and not seeing the
 * host's doorbell store (stamps continuous, the ev stamp of the sequence landing late)? The
 * productized kernel is byte-identical to its previous shape; the added sibling does not
 * change its code. The diagnostic launch is [`crate::mailbox`]'s arm_instr (tests only); the
 * ring is in the window's own video memory, so the stamps cost the poll loop one local store
 * (~100 ns) and nothing crosses a bus.
 */
#define MBX_INSTR_RING       0x00100000u /* byte offset of the stamp ring (1 MiB) */
#define MBX_INSTR_RING_ENT   0x00080000u /* 2^19 u64 entries (4 MiB, index-masked wrap) */
#define MBX_INSTR_EV         0x00500000u /* byte offset of the per-seq stamps (5 MiB) */
#define MBX_INSTR_EV_MAX     4096u       /* seq slots; STOP recorded at MAX-1 */

extern "C" __global__ void vf_xgpu_mailbox_resident_instr(u32* win) {
    volatile u32* db = (volatile u32*)win;
    volatile u32* ack = (volatile u32*)((u8*)win + MBX_OFF_ACK);
    volatile u64* alive = (volatile u64*)((char*)win + MBX_OFF_ALIVE);
    volatile u64* entry = (volatile u64*)((char*)win + MBX_OFF_ENTRY);
    volatile u64* exit = (volatile u64*)((char*)win + MBX_OFF_EXIT);
    volatile u64* polls = (volatile u64*)((char*)win + MBX_OFF_POLLS);
    volatile u64* ring = (volatile u64*)((u8*)win + MBX_INSTR_RING);
    volatile u64* ev = (volatile u64*)((u8*)win + MBX_INSTR_EV);

    u64 n_polls = 0;
    u32 last = 0;
    *entry = mbx_globaltimer();
    *alive = MBX_MAGIC;
    for (;;) {
        u32 seq = mbx_load_sys(db);
        u64 t = mbx_globaltimer();
        ring[n_polls & (MBX_INSTR_RING_ENT - 1u)] = t;
        n_polls++;
        if (seq != last) {
            if (seq == MBX_STOP_SEQ) {
                ev[MBX_INSTR_EV_MAX - 1u] = t;
                mbx_store_sys(ack, seq);
                break;
            }
            if (seq < MBX_INSTR_EV_MAX) {
                ev[seq] = t;
            }
            mbx_store_sys(ack, seq);
            last = seq;
        }
    }
    *polls = n_polls;
    *exit = mbx_globaltimer();
}
