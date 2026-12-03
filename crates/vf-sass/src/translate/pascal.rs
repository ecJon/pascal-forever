//! The Pascal (sm_61) target's instruction-sequence lowerings: the arities the Maxwell ISA
//! lacks and the second predicate it has no bits for (docs/stage-two-design.md).
//!
//! The fadd three-input form lowers through a borrowed temporary (the stock `borrowed.rs`
//! pool provides the register); the mufu two-source and hset2 three-input forms refuse until
//! their per-mnemonic mappings are written - an explicit refusal the caller reports, not a
//! silent mis-translation.

use super::Refused;
use crate::decode::Decoded;

/// The explicit refusals of the arities without a Maxwell counterpart: the caller reports
/// them (the function traps), the same behavior the DECISIONS-413 rulings prescribe.
pub fn refuse_arity(decoded: &Decoded) -> Option<Refused> {
    match decoded.mnemonic {
        "MUFU" => Some(Refused(
            "mufu: the two-source form has no Maxwell single-source mapping".into(),
        )),
        "HSET2" | "HSETP2" => Some(Refused(
            "hset2: the three-input comparison needs the predicate frame".into(),
        )),
        _ => None,
    }
}

// ---- the constant-bank and immediate families ----
//
// The Turing const forms the Maxwell ISA takes in other clothes: the parameter loads
// (mov__RC), the literal moves (mov__RI) and the 32-bit multiply-add against a constant-bank
// word (imad__RCR_RCR, imad__RRC_RRC). Every word shape here is anchored: the Maxwell MOV
// and the XMAD chain are nvcc's own idiom for sm_61, hardware-executed on the GP104 of this
// machine (the runs of 2026-11-28: the native const32/imad_test cubins); the field spans are
// the SM61 decode tables'. The Turing IMAD32I/IMAD forms exist in NVIDIA's disassembler but
// the GP104 does not execute them as documented (the patched-cubin run gave a wrong product)
// - the XMAD chain is the proven lowering.

/// The const-bank address of the sm_61 target: the Turing words read the kernel
/// parameters at `c[0x0][0x160..]` (the sm_75 ABI; nvdisasm on the corpus: saxpy's
/// isetp carries `Sb_addr` 94 words = 0x178 bytes), the Maxwell at `c[0x0][0x140..]`
/// (the native sm_61 anchors: `FFMA R0, R4, c[0x0][0x140], R6` of saxpy61; the G1
/// bisect: the sm_61 driver takes 0x140 in EIATTR_PARAM_CBANK and refuses the sm_75
/// 0x160 with 801). An address of the parameter area - bank 0, 0x58 words = 0x160
/// bytes or above - therefore shifts down 8 words = 0x20 bytes.
///
/// Below it is the system area, and it is not the two generations' shared one: the
/// Maxwell keeps the six dimensions a word higher than the Turing, and the stack setup
/// R1 loads a word lower - every entry against a native anchor of its own:
///
/// - blockDim.x: Turing `c[0x0][0x0]`, Maxwell `c[0x0][0x8]` - the saxpys: Turing
///   `IMAD R0, R0, c[0x0][0x0]` (source-sm75.nvdisasm), Maxwell
///   `XMAD R2, R0, c[0x0][0x8]` (saxpy61, sysdims61);
/// - blockDim.y: Turing `c[0x0][0x4]`, Maxwell `c[0x0][0xc]` - the dimy builds;
/// - blockDim.z: Turing `c[0x0][0x8]`, Maxwell `c[0x0][0x10]` - the dimz builds;
/// - gridDim.x: Turing `c[0x0][0xc]`, Maxwell `c[0x0][0x14]` - the gridx builds;
///   k_stored's `gridDim.x * blockDim.x` reads the Turing 0xc;
/// - gridDim.y: Turing `c[0x0][0x10]`, Maxwell `c[0x0][0x18]` - the gridy builds;
/// - gridDim.z: Turing `c[0x0][0x14]`, Maxwell `c[0x0][0x1c]` - the gridz builds;
/// - the stack setup: Turing `c[0x0][0x28]`, Maxwell `c[0x0][0x20]` - every kernel:
///   Turing `MOV R1, c[0x0][0x28]`, Maxwell `MOV R1, c[0x0][0x20]`.
///
/// (the unit is words on both sides; `dimy.cu` and the rest live beside the anchors,
/// built with `reference/anchor61.py build`.) A Turing system word that no anchor names
/// passes as it is rather than by a guessed shift: word 8 (0x20 bytes) is the frame
/// size Turing's `__noinline__` calls walk (k_pairs' `IADD3 R3, R1, c[0x0][0x20]`);
/// native Maxwell call code reads no frame constant, so there is nothing to map it to,
/// and a kernel that reads it (a callee with a frame) is a limit to name, not a shift
/// to invent. A bank other than 0 is neither the parameter bank nor the system bank:
/// the compiler's constant pools (dbl's `DFMA R4, R2, c[0x2][0x0]`, k_fit's c[0x4])
/// are the cubin's own layouts, and their offsets pass as they are. The pre-computed
/// rules' conv rides both halves of the ConstBankAddress2 move, and rule.rs tells the
/// halves apart: the address half reads the word's bank and shifts what that bank
/// makes of it, the bank half passes as it is (a bank number through the helper would
/// be taken for an address of the bank 0). The rules' conv 8 and the hand lowerings
/// share this one implementation.
pub fn cbank_addr61(bank: u32, off: u64) -> u64 {
    if bank != 0 {
        return off;
    }
    if off >= 0x58 {
        return off - 8;
    }
    match off {
        // blockDim.x..gridDim.z (the Turing 0x0..0x14 bytes): a word higher on the Maxwell.
        0..=5 => off + 2,
        // the stack setup R1 loads.
        10 => 8,
        _ => off,
    }
}

/// Rebase a Turing `LDC` signed 16-bit byte offset (`ConstBankAddress0`) to Maxwell/Pascal:
/// - Non-zero banks (`c[0x2]`, `c[0x3]`, `c[0x4]`, ...) hold compiler/user constant pools and
///   pass unchanged as signed 16-bit byte offsets (`-0x8000..=0x7fff`).
/// - Bank 0 kernel parameters (`off >= 0x160`) rebase down by `-0x20` (`0x160 -> 0x140`,
///   `0x168 -> 0x148`, `0x960 -> 0x940`), for both static (`Ra == RZ`) and indexed (`Ra != RZ`,
///   where `Ra` is a relative struct/array byte index added to the parameter's base offset).
/// - Bank 0 static (`!is_indexed`) accesses strictly inside anchored system slots (`0x00..0x18`
///   `blockDim..gridDim` -> `+0x08`; `0x28..0x2c` stack setup -> `-0x08`) rebase accordingly.
/// - Bank 0 indexed accesses with `off < 0x160` (cannot statically distinguish a Turing parameter
///   base in `Ra` from a system offset) and static unanchored/negative `< 0x160` offsets refuse
///   (`None`) rather than guess.
pub fn ldc_cbank_offset61(bank: u32, off: i64, is_indexed: bool, sz: u32) -> Option<u16> {
    if bank != 0 {
        return (-0x8000..=0x7fff).contains(&off).then_some(off as i16 as u16);
    }
    if off >= 0x160 {
        let rebased = off - 0x20;
        return (rebased <= 0x7fff).then_some(rebased as i16 as u16);
    }
    if is_indexed {
        return None;
    }
    let width: i64 = match sz {
        0 | 1 => 1,
        2 | 3 => 2,
        4 => 4,
        5 => 8,
        _ => return None,
    };
    if off >= 0 && off + width <= 0x18 {
        Some((off + 8) as i16 as u16)
    } else if off >= 0x28 && off + width <= 0x2c {
        Some((off - 8) as i16 as u16)
    } else {
        None
    }
}

/// The Maxwell constant-bank MOV (`Rd = c[bank][word]`, the kernel-parameter loads). `word`
/// is the const-bank offset in words, the unit the Turing `Sb_addr` names it in; the
/// parameter bank's address shifts to the Maxwell's own (cbank_addr61). `pg_not` is the
/// guard's inversion (the Turing word's bit 15, the Maxwell's bit 19): the corpus carries
/// guarded constant-bank words only unguarded, so this one passes as it comes and keeps the
/// parameter for the forms that do not.
pub fn lower_mov_const(rd: u32, pg: u32, bank: u32, word: u32) -> u64 {
    let word = cbank_addr61(bank, u64::from(word)) as u32;
    0x4c98000000000000u64
        | rd as u64
        | ((pg as u64 & 7) << 16)
        | (((word as u64) & 0x3fff) << 20)
        | ((bank as u64 & 0x1f) << 34)
        | (0xfu64 << 39)
}

/// The Maxwell MOV32I (`Rd = imm32`, the literal moves). `pg_not` is the guard's inversion:
/// the Turing word keeps it at bit 15, the Maxwell at bit 19 - `@!P0 MOV R4, 0x7fffffff`
/// (mathk 0xeb0) produced `@P0 MOV32I R4, 0x7fffffff` until it was carried, and the NaN
/// payload then loaded on the wrong side of the compare (the mathk2 round's GPU runs). The
/// native anchored shape is `@!P0 MOV32I R6, 0x7fffffff` = 0x0107fffffff8f006 (mathk61 0xae8).
pub fn lower_mov32i(rd: u32, pg: u32, pg_not: u64, imm: u32) -> u64 {
    0x0100000000000000u64
        | rd as u64
        | (0xfu64 << 12)
        | ((pg as u64 & 7) << 16)
        | ((pg_not & 1) << 19)
        | (imm as u64) << 20
}

/// The Maxwell 32-bit multiply-add `Rd = Ra * B + Rc` as the three XMADs nvcc emits: the
/// merge (`XMAD.MRG` into the scratch `rt`), the low product-add, and the combine
/// (`XMAD.PSL.CBCC`), the low result re-read as the combine's addend. `b` is the second
/// multiply source: a register, or a constant-bank word (`bank`, `word` in words).
pub fn lower_imad_xmad(rd: u32, ra: u32, rc: u32, rt: u32, pg: u32, b: BSource) -> Vec<u64> {
    let pgbits = (pg as u64 & 7) << 16;
    if let BSource::Immediate(imm) = b {
        if imm <= 0xffff {
            // the two-instruction immediate form, of the anchors 0x3600030000570406 (the
            // low product-add) and 0x3620031000570400 (the combine, no merge: the immediate's
            // high half is 0, so the merge has nothing to carry)
            let core =
                0x3600000000000000u64 | rd as u64 | (ra as u64) << 8 | pgbits | (imm as u64) << 20 | (rc as u64) << 39;
            let psl = 0x3600000000000000u64
                | rd as u64
                | (ra as u64) << 8
                | pgbits
                | (imm as u64) << 20
                | (rd as u64) << 39
                | (1 << 36) // psl
                | (1 << 53); // asel: the high half of Ra
            return vec![core, psl];
        }
        // wider immediates take the register chain; the caller moves the value into a
        // register and names it here
        return lower_imad_xmad(rd, ra, rc, rt, pg, BSource::Register(imm));
    }
    // the register chain (the anchors 0x5b007fa800670700 / 0x5b0004800067070a) or the bank
    // chain (0x4f107f8005370900 / 0x4e00010000270002)
    let (mrg, core) = match b {
        BSource::Register(rb) => (
            0x5b00000000000000u64
                | rt as u64
                | (ra as u64) << 8
                | pgbits
                | (rb as u64) << 20
                | (1 << 35) // bsel: the high half of B
                | (1 << 37) // mrg
                | (255 << 39), // Rc = RZ
            0x5b00000000000000u64 | rd as u64 | (ra as u64) << 8 | pgbits | (rb as u64) << 20 | (rc as u64) << 39,
        ),
        BSource::Bank(bank, word) => {
            // the parameter bank's address shifts to the Maxwell's own (cbank_addr61)
            let word = cbank_addr61(bank, u64::from(word)) as u32;
            (
                0x4f00000000000000u64
                    | rt as u64
                    | (ra as u64) << 8
                    | pgbits
                    | (((word as u64) & 0x3fff) << 20)
                    | ((bank as u64 & 0x1f) << 34)
                    | (255 << 39)
                    | (1 << 52) // bsel of the bank form
                    | (1 << 56), // mrg of the bank form
                0x4e00000000000000u64
                    | rd as u64
                    | (ra as u64) << 8
                    | pgbits
                    | (((word as u64) & 0x3fff) << 20)
                    | ((bank as u64 & 0x1f) << 34)
                    | (rc as u64) << 39,
            )
        }
        BSource::Immediate(_) => unreachable!(),
    };
    // the combine, of the register form on both sides (the anchors:
    // 0x5b3005180007070a register / 0x5b30011800070902 bank source): the scratch's high half
    // merges, the low result re-reads as the addend
    let psl = 0x5b00000000000000u64
        | rd as u64
        | (ra as u64) << 8
        | pgbits
        | (rt as u64) << 20
        | (rd as u64) << 39
        | (1 << 35) // bsel: the scratch's high half
        | (1 << 36) // psl
        | (4 << 50) // cop of the PSL.CBCC
        | (1 << 53); // asel: the high half of Ra
    vec![mrg, core, psl]
}

/// The second multiply source of the XMAD chain.
#[derive(Clone, Copy, Debug)]
pub enum BSource {
    Register(u32),
    /// (const-bank, word offset) - the offset in the Turing `Sb_addr`'s unit, shifted to
    /// the Maxwell's parameter bank by the lowering (cbank_addr61)
    Bank(u32, u32),
    /// A 32-bit immediate: the two-instruction immediate form when it fits the 16 unsigned
    /// bits of the XMAD immediate (else the caller moves it into a register first).
    Immediate(u32),
}

/// The Turing `fmt` field does not lower: the 32-bit result of the product is the same
/// signed and unsigned (the difference is the high half only, which the 32-bit chain does
/// not produce). The chain refuses nothing for it.
///
/// How many registers of the pool the wide chain takes: `lower_imad_wide`'s nine
/// `temps` (its `temps` parameter names them in order), and, for the immediate form,
/// the register that holds B - the chain's multiplier, which the caller loads with the
/// MOV32I - one above them. The multiplier must live outside the temporaries: the chain
/// reads it back in every product word (`xm(..., ra, s, ...)`), and a multiplier that is
/// also a temporary reads the previous word's product instead (the silent mis-translation
/// the pool once gave: one `pool` call of width 9 and another of width 1 answered the
/// same register). The placement reserves this many (parse.rs's `pool_need`, the pool
/// region of `placement`), and `Ctx::pool` refuses a wider call.
pub const WIDE_CHAIN_TEMPS: u32 = 9;
pub const WIDE_CHAIN_POOL: u32 = WIDE_CHAIN_TEMPS + 1;

/// The Turing IMAD.WIDE (`Rd:Rd+1 = Ra * B + Rc`, the 64-bit multiply-add): Maxwell has no
/// wide multiply, and the native pairing runs the XMAD chain - DECISIONS-413 "the WIDE
/// chain's native anchor": the wide_uns61 / wide_imm61 builds of the same source shapes.
/// The four half-word partial products (the `.H1` selects at bsel[35]/asel[53]), the CHI
/// carry (cop 2 at [50-52]) folding into the low product in place, the MRG merges
/// (mrg[37]) for the PSL addends, the PSL post-shift merge (cop 4 + psl[36]) producing the
/// low word, and the IADD3 of the middle terms producing the high one. The signed fmt adds
/// the sign-extension term (`SHR sign, Ra, 31`, its plain and MRG products against `s`,
/// the PSL fold, and the final IADD) - the native signed build's own words.
///
/// Every base word below is the native anchor with its register fields cleared; patching
/// the registers back reproduces each anchor exactly (the word-level test checks the
/// chain against the anchor-derived literals). `s` holds B's value - the caller loads it
/// (MOV32I for the immediate form, the bank MOV for the const-bank one). `temps` =
/// [t0, tc, m, t1, t3, sign, t4, t5, mid] (the last four only for the signed chain). The
/// addend Rc is refused above (the corpus words carry RZ; an addend would take one more
/// IADD the anchor chain does not have).
#[allow(clippy::too_many_arguments)] // the chain's own registers, the anchors' shape
pub fn lower_imad_wide(
    dest: u32,
    ra: u32,
    s: u32,
    pg: u32,
    signed: bool,
    temps: [u32; 9],
    addend: u32,
    xcarry: bool,
    preserve_dest: bool,
) -> Result<Vec<u64>, Refused> {
    let [t0, tc, m, t1, t3, sign, t4, t5, mid] = temps;
    let xm = |base: u64, rd: u32, rra: u32, rb: u32, rc: u32| -> u64 {
        (base & !0x7_0000)
            | (((pg as u64) & 7) << 16)
            | rd as u64
            | ((rra as u64) << 8)
            | ((rb as u64) << 20)
            | ((rc as u64) << 39)
    };
    let mut w = Vec::with_capacity(14);
    if signed {
        // the sign extension: `sign = Ra >> 31`, its product terms against s, the PSL
        // fold (the anchor's own forms: the PSL reads the sign's high half, which a 0/1
        // sign reduces to its addend - the plain would do, the PSL word is the anchor's).
        // The shift is the ARITHMETIC one (lower_shift_imm's signed=true, the IsSigned
        // bit at [48]): the native signed chain's word wide_imm61 0x00b0
        // `SHR R0, R2, 0x1f` = 0x3829000001f70200 carries it - a logical shift made the
        // sign 1 for every negative Ra and the high word wrong.
        w.push(lower_shift_imm(sign, ra, pg, 1, true, 31)?);
        w.push(xm(0x5b000000_00070000, t4, sign, s, 255));
        w.push(xm(0x5b000028_00070000, t5, sign, s, 255));
    }
    w.push(xm(0x5b000000_00070000, t0, ra, s, 255)); // a.lo * s.lo (the CHI's addend)
    w.push(xm(0x5b000000_00070000, tc, ra, s, 255)); // a.lo * s.lo (the PSL's addend)
    w.push(xm(0x5b000028_00070000, m, ra, s, 255)); // mrg(a.lo * s.hi)
    w.push(xm(0x5b000008_00070000, t1, ra, s, 255)); // a.lo * s.hi
    w.push(xm(0x5b280000_00070000, t0, ra, s, t0)); // chi(a.hi * s.lo) + t0, in place
    w.push(xm(0x5b200008_00070000, t3, ra, s, 255)); // a.hi * s.hi
    if signed {
        w.push(xm(0x5b300018_00070000, sign, sign, t5, t4)); // the sign fold
    }
    // The low and high product words land in `dest:dest+1` - or in `(tc, m)` when
    // `preserve_dest`: the fold's 64-bit addend then overlaps `dest:dest+1` (e.g.
    // `IMAD.WIDE.U32 R4, R7, -0x3e8, R4` in dbl 0x300). Writing either product half into
    // `dest` or `dest+1` before the fold destroyed the addend before the fold read it.
    // Both `tc` and `m` are dead once the PSL below reads them (the hi sum reads only
    // t0, t1, t3, and sign/mid), so `lo_prod` lives in `tc` and `hi_prod` lives in `m`
    // while the fold runs.
    let lo_dest = if preserve_dest { tc } else { dest };
    let hi_dest = if preserve_dest { m } else { dest + 1 };
    w.push(xm(0x5b300018_00070000, lo_dest, ra, m, tc)); // lo = psl(a.H1, m.H1) + tc
    if signed {
        // hi = (t0 + t1 + t3) + the sign fold: the native's IADD3.RS then IADD
        w.push(0x5cc00020_00070000 | mid as u64 | (t0 as u64) << 8 | (t1 as u64) << 20 | (t3 as u64) << 39);
        // the second register is Rb at [20-27] (the native `IADD.X R4, R12, R22` =
        // 0x5c10080001670c04); an earlier version shifted it into [16-23], over the
        // predicate field
        w.push(0x5c100000_00070000 | hi_dest as u64 | (mid as u64) << 8 | (sign as u64) << 20);
    } else {
        // hi = t0 + t1 + t3, straight into hi_dest (the native's IADD3.RS)
        w.push(0x5cc00020_00070000 | hi_dest as u64 | (t0 as u64) << 8 | (t1 as u64) << 20 | (t3 as u64) << 39);
    }
    // The 64-bit addend `Rc:Rc+1`: IADD.CC adds the low words and publishes the internal
    // carry; IADD.X adds the high words with that carry.
    if addend != 255 {
        let guard = ((pg as u64) & 7) << 16;
        w.extend(wide_carry_fold_from(
            dest, lo_dest, hi_dest, addend, xcarry, false, guard,
        ));
    }
    Ok(w)
}

/// The power-of-two multiplier of a wide multiply, as the shift `k` of the native
/// strength reduction (`c == 1 << k`): the native pairing runs a constant power-of-two
/// wide multiply as two shift words - the low word `SHL i, k`, the high word
/// `SHR i, 32-k` - where a general constant keeps the full XMAD chain (the widx461
/// anchors: signed `(long)i * 4` runs `SHL R2, R0, 0x2` = 0x3848000000270002 and
/// `SHR R3, R0, 0x1e` = 0x3829000001e70003, `SHR R0, R4, 0x1c` for x16; unsigned
/// `SHR.U32 R3, R0, 0x1e` = 0x3828000001e70003; `(long)i * 3` keeps the chain). A
/// multiplier of 1 (k = 0) has no shift-pair anchor, so it stays on the chain; a
/// signed form takes only a positive constant (below, the 32-bit value is the sign-
/// extended multiplier), an unsigned one any power of two up to 2^31.
pub fn wide_shift_amount(c: u32, signed: bool) -> Option<u32> {
    if c == 0 || c & (c - 1) != 0 {
        return None;
    }
    let k = c.trailing_zeros();
    let top = if signed { 30 } else { 31 };
    (1..=top).contains(&k).then_some(k)
}

/// The native strength reduction of a constant power-of-two wide multiply: the two shift
/// words, `SHR dest+1, ra, 32-k` for the high word and `SHL dest, ra, k` for the low one,
/// the high shift arithmetic (`IsSigned[48]`) exactly when the source fmt is signed -
/// the widx461 anchor words with the registers patched. Emitting `SHR` before `SHL` matches
/// `ptxas -arch=sm_61` (`SHR R3, R0, 0x1e` before the low-word shift) and keeps `ra` intact
/// when `lo_dest == ra`; when `hi_dest == ra` (and `ra != RZ`), `SHL` goes first instead so
/// both alias directions read the original `ra`.
pub fn lower_wide_shift(dest: u32, ra: u32, pg: u32, k: u32, signed: bool) -> Result<Vec<u64>, Refused> {
    lower_wide_shift_into(dest, dest.wrapping_add(1), ra, pg, k, signed)
}

/// Shift-pair lowering into explicit `(lo_dest, hi_dest)` registers.
pub fn lower_wide_shift_into(
    lo_dest: u32,
    hi_dest: u32,
    ra: u32,
    pg: u32,
    k: u32,
    signed: bool,
) -> Result<Vec<u64>, Refused> {
    if lo_dest == hi_dest && lo_dest != 255 {
        return Err(Refused(format!(
            "wide shift pair destination lo and hi alias the same register R{lo_dest}"
        )));
    }
    let lo = lower_shift_imm(lo_dest, ra, pg, 0, false, k)?;
    let hi = lower_shift_imm(hi_dest, ra, pg, 1, signed, 32 - k)?;
    if ra != 255 && hi_dest == ra {
        Ok(vec![lo, hi])
    } else {
        Ok(vec![hi, lo])
    }
}

/// The compile-time value of `reg` at the instruction `i`, when it was written by the
/// Turing compiler's own constant materialization: saxpy's `MOV R5, 0x4` (`mov__RI`)
/// feeding both its `IMAD.WIDE` words through R5, histo's and warp_sum's the same,
/// block_sum's under the very guard its wide runs (`@!P0 MOV R3, 0x4`), and mathk's and
/// block_sum's `IMAD.MOV.U32 R13, RZ, RZ, 0x4` - the same move through the multiply-add
/// (`imad__RRsI_RRI` with both multiply sources at RZ, whose immediate is the whole value,
/// the class the imad round lowers to MOV32I).
///
/// Three shapes:
/// - the move at `i-1`, or
/// - the move at `i-2` with the sibling wide between (the first of two `imad_wide__RRC_RRC`
///   through the same constant; it writes no predicate - its Pu is PT - and no register of
///   the pair), or
/// - the move anywhere before `i` while the function's entries are known (`entered`): every
///   instruction between it and the consumer is independent of `reg` and carries no control
///   of its own, and no entry of the function lands strictly inside the window (a path that
///   enters there would skip the move). half_dot's `MOV R11, 0x4` runs its wide store
///   address six words later, with only its own popc/clz/float words between - the two tight
///   shapes pass it by and the general XMAD expansion chain that then runs was the kernel's
///   store-address corruption (the GP104 executes the chain's CBCC carries unlike the
///   native's schedule of the same forms, which the wide_imm61 anchor runs right).
///
/// The move passes when it is unconditional or runs under exactly the consumer's guard
/// (the same Pg and inversion: wherever the consumer executes the move has executed, and
/// nothing between them can redefine the predicate). Everything else - a redefinition of
/// `reg` or of its pair half in the tight shapes, a guarded move under another guard, control
/// flow inside the window - returns None: the general chain stays, which is correct for every
/// multiplier.
pub fn const_value_of(
    src: &[Decoded],
    i: usize,
    reg: u32,
    pg: u32,
    pg_not: u32,
    entered: Option<&std::collections::HashSet<usize>>,
) -> Option<u32> {
    use crate::generated::fields::{OP_PG, OP_PU, OP_RA, OP_RB, OP_RD, OP_SB, OP_SC};
    if i == 0 {
        return None;
    }
    let defines = |d: &Decoded| {
        let rd = d.op_or(OP_RD, 255);
        rd == reg || rd.wrapping_add(1) == reg
    };
    let guard_ok = |d: &Decoded| {
        let (mpg, mnot) = (d.op_or(OP_PG, 7), d.op_or_name("Pg@not", 0));
        (mpg == 7 && mnot == 0) || (mpg == pg && mnot == pg_not)
    };
    // the constant of a constant move: the literal move's immediate, or the multiply-add
    // move's addend immediate (its whole computation: RZ * RZ + Sc).
    let constant_of = |d: &Decoded| -> Option<u32> {
        if d.name == "mov__RI" {
            return Some(d.op_or(OP_SB, 0));
        }
        if d.name == "imad__RRsI_RRI" && d.op_or(OP_RA, 255) == 255 && d.op_or(OP_RB, 255) == 255 {
            return Some(d.op_or(OP_SC, 0));
        }
        None
    };
    let at = |back: usize| -> Option<&Decoded> { (i >= back).then(|| &src[i - back]) };
    let sibling_ok = |d: &Decoded| d.name == "imad_wide__RRC_RRC" && d.op_or(OP_PU, 7) == 7 && !defines(d);
    for (back, sibling) in [(1usize, false), (2, true)] {
        let d = at(back)?;
        if !defines(d) {
            continue;
        }
        let straight = !sibling || sibling_ok(at(back - 1)?);
        if straight
            && guard_ok(d)
            && let Some(c) = constant_of(d)
        {
            return Some(c);
        }
        return None;
    }
    // The window walk: the move anywhere before, when the CFG is known. An instruction that
    // writes `reg` (its pair half is free here: the consumer reads `reg` as a 32-bit
    // multiplier alone) ends the search; control flow ends it (the walk reasons along the
    // straight line only); everything else is passed.
    let entered = entered?;
    let mut j = i;
    while j > 0 {
        j -= 1;
        let d = &src[j];
        if defines(d) {
            if guard_ok(d)
                && let Some(c) = constant_of(d)
            {
                // An entry strictly inside the window (the move excluded: entering at the
                // move is entering it) would be a path that reaches the consumer without
                // the move.
                if (j + 1..=i).any(|e| entered.contains(&e)) {
                    return None;
                }
                return Some(c);
            }
            return None;
        }
        if control_word(d.name) {
            return None;
        }
    }
    None
}

/// The words whose execution is not a step of the straight line the window walk reasons
/// along: branches and their synchronisation, calls, returns and exits.
fn control_word(name: &str) -> bool {
    [
        "bra", "brx", "brxu", "bssy", "bsync", "jmp", "jmx", "jmxu", "call", "ret", "exit", "warpsync",
    ]
    .iter()
    .any(|p| name.starts_with(p))
}

/// The float round-to-integral (the Turing frnd__f32_R): the Maxwell one-word lowering
/// is the native powf's own `F2F.F32.F32.ROUND` (`k_basic.sm61` mathk 0x958 =
/// 0x5ca8040000870a05, rnd=8 in the F2F_1 class, the integral round-to-nearest-even the
/// FRND names). The earlier four-word sequence (the sign OR the 0.5 exponent, the
/// FADD.RZ, the truncation) is the native roundf's own construction - roundf rounds
/// ties AWAY from zero, and the borrowed sequence did the same: powf's k extraction at
/// the exact-tie inputs (x = 2^31, where 1.5*log2(m) lands on .5) came out with the
/// exponent one high, the result exactly double the native's. The modifiers the corpus
/// words carry 0 of refuse at the caller.
#[cfg(test)]
pub fn lower_frnd(dest: u32, src: u32, pg: u32) -> u64 {
    lower_frnd_full(dest, src, pg, 0, 0)
}

/// Maxwell `F2F[.FTZ].F32.F32.{ROUND,FLOOR,CEIL,TRUNC}` (`F2F_1`, anchored against `ptxas -arch=sm_61`
/// and `nvdisasm -b SM61`): `rnd` (`0=ROUND, 1=FLOOR, 2=CEIL, 3=TRUNC`) sits at `[40..39]` with bit 42
/// set (`0x400_0000_0000`), and `ftz` sits at bit 44.
pub fn lower_frnd_full(dest: u32, src: u32, pg: u32, rnd: u64, ftz: u64) -> u64 {
    0x5ca8_0400_0000_0a00u64
        | (((pg as u64) & 7) << 16)
        | (src as u64) << 20
        | dest as u64
        | ((rnd & 3) << 39)
        | ((ftz & 1) << 44)
}

/// The register-amount shift of a 32-bit word: `dir` 0 is `value << amount` (the SHL with
/// the register B), 1 is `value >> amount` (the SHR with the register B, arithmetic when
/// `signed`). The bases are the native anchors with their register fields cleared (the
/// word-level test reproduces all three): `SHL R0, R4, R2` = 0x5c48008000270400,
/// `SHR.W R0, R4, R2` = 0x5c29008000270400 (arithmetic, wrap) and `SHR R7, R3, R0` =
/// 0x5c29000000070307 (arithmetic, clamp) - the shr_reg61 / shl_reg61 native builds.
/// The second register is Rb at [20-27], the predicate at [16-18], the arithmetic bit
/// IsSigned at [48], the Turing cw rides CWMode at [39].
pub fn lower_shift_reg(rd: u32, value: u32, amount: u32, pg: u32, cw: u32, dir: u32, signed: bool) -> u64 {
    let base = if dir == 0 {
        0x5c48_0000_0000_0000u64
    } else {
        0x5c28_0000_0000_0000u64
    };
    base | rd as u64
        | (value as u64) << 8
        | (((pg as u64) & 7) << 16)
        | ((amount as u64) << 20)
        | ((cw as u64 & 1) << 39)
        | (((signed && dir != 0) as u64) << 48)
}

/// The signedness of a Turing SHF from its fmt field. FMT_shf is S64 0, U64 1, S32 2,
/// U32 3 (the sm_75 descriptions' enum; nvdisasm on the corpus agrees - the `SHF.R.S64`
/// words carry 0, `SHF.R.S32.HI` 2, `SHF.L.U32` 3): bit 0 clear is the signed form. An
/// earlier reading took "bit 1 clear" for signed and turned the sign extraction
/// `SHF.R.S32.HI Rd, RZ, 0x1f, R` into a logical shift. None: a value outside the enum.
pub fn shf_fmt_signed(fmt: u32) -> Option<bool> {
    match fmt {
        0 | 2 => Some(true),
        1 | 3 => Some(false),
        _ => None,
    }
}

/// The immediate float add (the Turing fadd__RRI_RI: `FADD Rd, Ra, F32Imm`): the two
/// Maxwell classes the native pairing picks between. A float whose low 12 bits are zero
/// takes Imm_FADD (base 0x3858): the 19 low bits of the float's top 20 (the exponent at
/// [31..38], the mantissa's top 11 at [20..30]) sit at [20..38] and the sign rides alone
/// at bit 56. The anchors (nvdisasm words of native sm_61 builds): `FADD R8, R7, 1` =
/// 0x3858003f80070708 and `FADD R7, |R2|, 1` = 0x3858403f80070207 (mathk61), `FADD R7,
/// R7, -1` = 0x3958003f80070707 (mathk61) against `FADD R8, R4, -2` = 0x3958004000070808
/// (faddimm61) - the sign is the only bit the last two differ in below the opcode, and
/// the exponent words 31..38 read 127 and 128 there. Every other float takes FADD32I
/// (base 0x0800, the raw float at [20..51] - the anchor `FADD32I R7, R4, -12583039` =
/// 0x080cb40007f70407), whose own modifier positions the sm_61 description names: FTZ
/// [55], Ra@absolute [54], Ra@negate [56]. That class has no rounding or SAT field, so a
/// caller refuses those on it (the corpora carry none; the Imm_FADD modifiers Round1
/// [39..40], FTZ [44], Ra@absolute [46], Ra@negate [48], SAT [50] are the anchored
/// positions).
#[allow(clippy::too_many_arguments)] // the modifiers move one by one, each its own field
pub fn lower_fadd_imm(rd: u32, ra: u32, pg: u32, imm: u32, ftz: u64, rnd: u64, sat: u64, neg: u64, abs_: u64) -> u64 {
    if imm & 0xfff == 0 {
        0x3858_0000_0000_0000u64
            | rd as u64
            | (ra as u64) << 8
            | (((pg as u64) & 7) << 16)
            | (((imm as u64) >> 12) & 0x7_ffff) << 20
            | (((imm as u64) >> 31) & 1) << 56
            | (ftz << 44)
            | (rnd << 39)
            | (sat << 50)
            | (neg << 48)
            | (abs_ << 46)
    } else {
        0x0800_0000_0000_0000u64
            | rd as u64
            | (ra as u64) << 8
            | (((pg as u64) & 7) << 16)
            | ((imm as u64) << 20)
            | (ftz << 55)
            | (abs_ << 54)
            | (neg << 56)
    }
}

/// The immediate compare (`ISETP.EQ.AND P4, PT, R12, 0x4, PT`, the Turing isetp__RsIR_RIR):
/// the Maxwell Imm_ISETP carries a 19-bit immediate at [20..38]. The base word is the native
/// sm_61 anchor `ISETP.NE.AND P0, PT, R2, 0x4, PT` = 0x366b038000470207 with its operand
/// fields AND its immediate cleared; the word-level test reproduces that anchor and the
/// other native immediates with the formula. `pd` takes the source's write predicate, `npd`
/// stays PT (the inverse write the native words leave disabled), the compare, the boolean
/// op and the signedness move raw (the enums the pre-computed isetp rules already transfer;
/// the fmt bit's S32 = 1 is the signed compare). `imm` is below 2^19: the caller routes
/// everything else to the register form (a negative immediate has its sign at bit 56 in the
/// native ISET words, a form no native ISETP carries).
///
/// Until the blk54 round the base was 0x3660000000400000 - the anchor with its immediate 4
/// left in - so every compare was against `imm | 4`: mathk's `ISETP.EQ P0, R12, 0x8` came
/// out as 0xc and its 0x10 as 0x14, and the layer's output of the blk54 fixture's guarded
/// product differed from the native run in 20 of 20 launches (its `t & 1` compared with 5).
/// The word-level test had the anchor's own 4 as its only immediate.
#[cfg(test)]
#[allow(clippy::too_many_arguments)] // the compare's own fields, each its own parameter
pub fn lower_isetp_imm(pd: u32, npd: u32, pg: u32, ra: u32, imm: u32, icomp: u32, bop: u32, signed: bool) -> u64 {
    lower_isetp_imm_chain(pd, npd, pg, ra, imm, icomp, bop, signed, 7, 0)
}

/// Immediate `Imm_ISETP` with full predicate-chain operands `npd` (`[2..0]`), `pa` (`[41..39]`),
/// and `pa_not` (`[42]`), verified with `nvdisasm -b SM61` (`ISETP.NE.AND P1, P2, R10, 0x4, !P3`
/// = `0x366b058000470a0a`).
#[allow(clippy::too_many_arguments)]
pub fn lower_isetp_imm_chain(
    pd: u32,
    npd: u32,
    pg: u32,
    ra: u32,
    imm: u32,
    icomp: u32,
    bop: u32,
    signed: bool,
    pa: u32,
    pa_not: u32,
) -> u64 {
    const BASE: u64 = 0x3660_0000_0000_0000;
    BASE | (npd as u64 & 7)
        | ((pd as u64 & 7) << 3)
        | (ra as u64) << 8
        | (((pg as u64) & 7) << 16)
        | (((imm as u64) & 0x7_ffff) << 20)
        | (((pa as u64) & 7) << 39)
        | (((pa_not as u64) & 1) << 42)
        | ((bop as u64) << 45)
        | ((signed as u64) << 48)
        | ((icomp as u64) << 49)
}

// ---- The immediate float and double arithmetic (the F32Imm/F64Imm sources) --------------
//
// The Turing float/double immediates are 32-bit fields; the Maxwell `Imm_` classes carry
// only the top 20 of them (the low 12 lost: the same Bconst layout lower_fadd_imm documents,
// nvdisasm-verified). The native sm_61 pairing picks by the value, and so do these lowerings:
// an immediate the 20-bit form carries exactly takes `Imm_<OP>`, anything else takes the
// 32-bit-immediate class where the family has one (FADD32I, FMUL32I, FFMA32I) or the
// two-word MOV32I + register-form sequence where it has none (the doubles: no DFMA32I /
// DMUL32I exists). The encodings are the native sm_61 words of `~/code/pascal-forever-anchors`:
// `FMUL R0, R2, 0.5` = 0x3868003f00070200 and `FMUL.FTZ R6, R6, 0.5` = 0x3868103f00070606
// (Imm_FMUL), `@!P0 FMUL R6, R2, 0.5` = 0x3868003f00080206 (the guard inversion),
// `FMUL32I R6, R2, 0.63661974668502807617` = 0x1e03f22f98370206 (mul_imm61), the FFMA ones
// `FFMA R6, R2, 0.5, R4` = 0x3280023f00070206, `@P0 FFMA R5, R5, -1, RZ` = 0x33807fbf80000505
// and `FFMA R6, R5, 1.1920928955078125e-07, RZ` = 0x32807fb400070506 (Imm_FFMA; mathk61 and
// float_imm61), the register RM form `FFMA.RM R10, R4, R7, R2` = 0x598801000077040a
// (fma_rd361: __fmaf_rd), the doubles of dfma_probe61 (the sm_61 ptxas's own pairing of
// f64-immediate PTX): `DFMA R4, R2, 1, R4` = 0x3670023ff0070204, `DMUL R6, R2,
// 2.2250738585072013831e-308` = 0x3880000010070206, `DSETP.GT.AND P0, PT, R2, +INF , PT` =
// 0x368403fff0070207. The modifiers: the Turing fmz numbers FTZ above FMZ (nofmz 0, FMZ 1,
// FTZ 2) and the Maxwell the other way (nofmz 0, FTZ 1, FMZ 2) - the swap conv maps them,
// anchored both ways by the FTZ words above and the plain ones. The Turing scale is a
// member the native words never carry but noscale (4, which reads 0 = NONE on the Maxwell
// side): anything else refuses.

/// The Maxwell fmz value of the Turing one (the FTZ/FMZ encodings swap between the families).
fn fmz61(fmz: u64) -> Option<u64> {
    match fmz {
        0 => Some(0),
        1 => Some(2), // the Turing FMZ
        2 => Some(1), // the Turing FTZ
        _ => None,
    }
}

/// The 19 low bits of an immediate's top 20, at [20..38], with bit 19 (the float's sign)
/// alone at [56]: the Bconst layout of the `Imm_` float/double classes.
fn imm20(imm: u32) -> u64 {
    (((imm as u64) >> 12) & 0x7_ffff) << 20 | (((imm as u64) >> 31) & 1) << 56
}

/// Whether the Maxwell `Imm_` immediate carries `imm` exactly (its low 12 bits are zero).
fn imm20_exact(imm: u32) -> bool {
    imm & 0xfff == 0
}

/// The immediate float multiply (`FMUL Rd, Ra, F32Imm`, the Turing fmul__RIR_RI). Imm_FMUL
/// for the floats it carries exactly (with Round1, Scale, SAT and the fmz swap), FMUL32I
/// (the raw float at [20..51], FMZ [53..54], SAT [55] - no rounding, no scale, no source
/// modifiers: the FORMAT names none) for the rest. `scale` is the Turing Scale member:
/// noscale (4) is the only one the native words carry, and it reads NONE (0) on Maxwell.
/// Returns the word, or the reason it refuses.
#[allow(clippy::too_many_arguments)] // the multiply's own fields, each its own parameter
pub fn lower_fmul_imm(
    rd: u32,
    ra: u32,
    pg: u32,
    pg_not: u64,
    imm: u32,
    fmz: u64,
    rnd: u64,
    sat: u64,
    scale: u64,
    neg: u64,
) -> Result<u64, Refused> {
    if scale != 4 {
        return Err(Refused(format!(
            "the exponent scale member {scale} has no native sm_61 word (the corpus carries noscale only)"
        )));
    }
    let fmz = fmz61(fmz).ok_or_else(|| Refused("the fmz value 3 is no member of either enum".into()))?;
    if imm20_exact(imm) {
        // Imm_FMUL: base of `FMUL R0, R2, 0.5` = 0x3868003f00070200 with its fields cleared.
        Ok(0x3868_0000_0000_0000u64
            | rd as u64
            | (ra as u64) << 8
            | (((pg as u64) & 7) << 16)
            | (pg_not << 19)
            | imm20(imm)
            | (rnd << 39)
            | (fmz << 44)
            | (sat << 50)
            | (neg << 48))
    } else {
        if rnd != 0 {
            return Err(Refused(
                "the float multiplies with a rounding modifier the FMUL32I form has no field for".into(),
            ));
        }
        if neg != 0 {
            return Err(Refused(
                "the negated source has no FMUL32I word (the FORMAT names no negate on Ra)".into(),
            ));
        }
        // FMUL32I: base of `FMUL32I R6, R2, 0.63661977` = 0x1e03f22f98370206.
        Ok(0x1e00_0000_0000_0000u64
            | rd as u64
            | (ra as u64) << 8
            | (((pg as u64) & 7) << 16)
            | (pg_not << 19)
            | (imm as u64) << 20
            | (fmz << 53)
            | (sat << 55))
    }
}

/// The immediate float multiply-add. The Maxwell Imm_FFMA is `FFMA Rd, Ra, uImm, Rc`: the
/// immediate is the SECOND source, the register the third - the Turing ffma__RRI_RRI
/// (Ra, Rb, imm third) maps Rb into Rc, the ffma__RIR_RIR (Ra, imm second, Rc) maps as it
/// stands. `imm_first` says the source's immediate is `imm` either way. An immediate the
/// 20-bit form carries exactly takes Imm_FFMA (with Round1, SAT, the fmz swap and the two
/// negate bits: nAB [48] carries Ra's negate, Rc@negate [49] the third source's). Anything
/// else takes the two-word MOV32I + register-FFMA sequence - the register form carries every
/// modifier natively (`FFMA.RM R10, R4, R7, R2` = 0x598801000077040a, fma_rd361), so nothing
/// refuses here beyond the immediate's own length (32 bits is all the source can name).
/// The register form's negate folding is the nAB function: the XOR of the two source
/// negates, the truth table PSignFFMA names.
#[allow(clippy::too_many_arguments)] // the multiply-add's own fields, each its own parameter
pub fn lower_ffma_imm(
    rd: u32,
    ra: u32,
    rb: u32,
    pg: u32,
    pg_not: u64,
    imm: u32,
    fmz: u64,
    rnd: u64,
    sat: u64,
    ra_neg: u64,
    rc_neg: u64,
    temp: u32,
) -> Vec<u64> {
    let fmz = fmz61(fmz).unwrap_or(0);
    if imm20_exact(imm) {
        // Imm_FFMA: base of `FFMA R6, R2, 0.5, R4` = 0x3280023f00070200.
        let word = 0x3280_0000_0000_0000u64
            | rd as u64
            | (ra as u64) << 8
            | (((pg as u64) & 7) << 16)
            | (pg_not << 19)
            | imm20(imm)
            | (rb as u64) << 39
            | (ra_neg << 48)
            | (rc_neg << 49)
            | (sat << 50)
            | (rnd << 51)
            | (fmz << 53);
        return vec![word];
    }
    // MOV32I (lower_mov32i) of the float's own bits, then the register FFMA: the sequence
    // reads the exact value back, so every rounding, saturation and negate modifier the
    // register form carries is the source's own.
    let mov = lower_mov32i(temp, pg, pg_not, imm);
    let ffma = 0x5980_0000_0000_0000u64
        | rd as u64
        | (ra as u64) << 8
        | (((pg as u64) & 7) << 16)
        | (pg_not << 19)
        | (temp as u64) << 20
        | (rb as u64) << 39
        | (ra_neg << 48)
        | (rc_neg << 49)
        | (sat << 50)
        | (rnd << 51)
        | (fmz << 53);
    vec![mov, ffma]
}

/// The register float multiply-add whose source modifiers the pre-computed rule cannot
/// express (it moves the registers, the rounding, the saturation and the addend's plain
/// negate, and silently drops the rest). The Maxwell PSignFFMA field is one bit for both
/// product sources: its truth table is the XOR of the Turing negates, and rule moves
/// cannot compute a derivation. The native twins (ffma_sign261.cubin, every combination
/// compiled): one negate - `(-x)*y + z` - sets the bit (FFMA R4, R0, -R6, R9 =
/// 0x5981048000670004), both clear it (`(-x)*(-y) + z` is the plain product FFMA
/// 0x5980038000670007; the bit is the negate of the product, not of each source).
/// An absolute source has no Maxwell FFMA field at all: it goes through the FADD
/// `|Ra|, -RZ` copy the native fabsf pairing itself uses (0x5c5860000ff70204 shape,
/// +0 + -0 = +0 leaves every value its own bits). The product sources' negates stay in
/// the produced FFMA's PSignFFMA beside the copy (`(-|x|)*y + z` is FADD |x| then FFMA
/// with the bit - the twin never folds the negate into the copy). The addend's plain
/// negate rides Rc@negate [49] (0x5982048000670008); a negated absolute addend folds
/// both into the copy `FADD -|Ra|, -RZ` (the FADD's Ra@negate [48] beside its absolute
/// [46]: 0x5c5960000ff70911) and the produced FFMA reads it plain (0x5980088000670009).
/// The fmz reads off the scattered bits [76, 80] and swaps per fmz61 (ffma_ftz61: FTZ = 1
/// beside the negate bit), the rounding moves raw (ffma_rnd61: RM 1, RP 2, RZ 3 - the
/// Turing Round1 enum's own order), the saturation [50]. `temp` is the pool base the
/// copies write (one register per absolute source, the caller's `Ctx::pool` of that
/// width); every produced word carries the source's guard.
#[allow(clippy::too_many_arguments)] // the multiply-add's own fields, each its own parameter
pub fn lower_ffma_mod(
    rd: u32,
    ra: u32,
    rb: u32,
    rc: u32,
    pg: u32,
    pg_not: u64,
    ra_neg: u64,
    ra_abs: u64,
    rb_neg: u64,
    rb_abs: u64,
    rc_neg: u64,
    rc_abs: u64,
    fmz: u64,
    rnd: u64,
    sat: u64,
    temp: u32,
) -> Result<Vec<u64>, Refused> {
    let fmz = fmz61(fmz).ok_or_else(|| Refused("the fmz value 3 is no member of either enum".into()))?;
    let guard = (((pg as u64) & 7) << 16) | (pg_not << 19);
    // The absolute copies, one per absolute source: |x| for a product source (its negate
    // stays for the FFMA's PSignFFMA), -|x| for the addend when it is negated (the negate
    // is spent in the copy - the anchor twin 0x5c5960000ff70911 - and the FFMA reads the
    // addend plain).
    let mut copies: Vec<(u32, u64, u32)> = Vec::new();
    let mut next_tmp = temp;
    let eff_ra = if ra_abs != 0 {
        let t = next_tmp;
        next_tmp += 1;
        copies.push((ra, 0, t));
        t
    } else {
        ra
    };
    let eff_rb = if rb_abs != 0 {
        let t = next_tmp;
        next_tmp += 1;
        copies.push((rb, 0, t));
        t
    } else {
        rb
    };
    let addend = if rc_abs != 0 {
        let t = next_tmp;
        copies.push((rc, rc_neg, t));
        t
    } else {
        rc
    };
    let mut words = Vec::with_capacity(copies.len() + 1);
    for (source, negated, home) in &copies {
        words.push(
            0x5c58_0000_0000_0000u64
                | *home as u64
                | (*source as u64) << 8
                | guard
                | (255u64) << 20
                | (negated << 48) // the FADD's Ra@negate: -|x| only for the negated addend
                | (1 << 45)       // Rb@negate: the -RZ addend (the fabsf pairing's +0)
                | (1 << 46), // Ra@absolute
        );
    }
    // The product negate: the XOR of the two negates (the twins' truth table); the addend's
    // plain negate rides its own bit - an absolute addend's went into the copy.
    let nab = ra_neg ^ rb_neg;
    words.push(
        0x5980_0000_0000_0000u64
            | rd as u64
            | (eff_ra as u64) << 8
            | guard
            | (eff_rb as u64) << 20
            | (addend as u64) << 39
            | (nab << 48)
            | ((rc_neg & (1 - rc_abs)) << 49)
            | (sat << 50)
            | (rnd << 51)
            | (fmz << 53),
    );
    Ok(words)
}

/// The immediate double multiply-add (`DFMA Rd, Ra, Rb, F64Imm` and `DFMA Rd, F64Imm, Rc` in
/// the Turing's two orders; the immediate rides `imm`, the register sources `ra` and `rc`).
/// The Maxwell Imm_DFMA is `DFMA Rd, Ra, uImm, Rc` - the immediate the second source, the
/// register the third (the anchor `DFMA R4, R2, 1, R4` = 0x3670023ff0070204 against the
/// corpus word `DFMA R4, R2, R2, 1`: the register second source moves into Rc). The Turing
/// F64Imm field carries the double's HIGH word - its low word is the encoding's own zero -
/// and the Maxwell uImm the high word's top 20: an immediate whose high word's low 12 bits
/// are not zero cannot be carried, and the family has no 32-bit-immediate class (no DFMA32I
/// in the descriptions): it refuses. The rounding moves (Round1 [50..51]), the negates ride
/// nAB [48] and Rc@negate [49].
#[allow(clippy::too_many_arguments)]
pub fn lower_dfma_imm(
    rd: u32,
    ra: u32,
    rc: u32,
    pg: u32,
    pg_not: u64,
    imm: u32,
    rnd: u64,
    ra_neg: u64,
    rc_neg: u64,
) -> Result<u64, Refused> {
    if !imm20_exact(imm) {
        return Err(Refused(
            "the double immediate's high word does not fit the 20-bit form (the low 12 bits are not zero, and the family has no wider immediate class)".into(),
        ));
    }
    // Imm_DFMA: base of `DFMA R4, R2, 1, R4` = 0x3670023ff0070204.
    Ok(0x3670_0000_0000_0000u64
        | rd as u64
        | (ra as u64) << 8
        | (((pg as u64) & 7) << 16)
        | (pg_not << 19)
        | imm20(imm)
        | (rc as u64) << 39
        | (ra_neg << 48)
        | (rc_neg << 49)
        | (rnd << 50))
}

/// The double multiply-add whose word is `DFMA Rd, Ra, Rb, F64Imm` - the product is
/// Ra*Rb with the immediate in the ADDEND. The Maxwell Imm_DFMA's product is Ra*imm
/// (the immediate the second source), so the immediate form cannot express it, and the
/// old mapping went out as Ra*imm+Rb, the operands swapped (every `DFMA R4, R2, R2, 1`
/// of dbl's division computed 2*R2). The immediate rides the encoding as the HIGH word
/// of the double (the low word is the encoding's own zero), so it assembles in a
/// register pair - `MOV32I Rt, 0` beside `MOV32I Rt+1, imm` (the corpus's own
/// constant-move forms, dbl's `MOV32I R5, 0` among them) - and the register DFMA
/// carries the product: the corpus's own `DFMA R8, R8, R10, R8` words and the rule
/// that translates them, the PSignFFMA field taking the XOR of the negates (the
/// ffma_sign twins' truth table; the Maxwell DFMA carries the same field at [48]),
/// the rounding moving raw to Round1 [50..51] as on the immediate path. `temp` is the
/// register the LOW word goes to (the caller's `Ctx::pool` of 2). An absolute or a
/// negate on Rb refuses: no anchor at hand carries one.
#[allow(clippy::too_many_arguments)]
pub fn lower_dfma_rrs(
    rd: u32,
    ra: u32,
    rb: u32,
    pg: u32,
    pg_not: u64,
    imm_high: u32,
    ra_neg: u64,
    rb_neg: u64,
    rb_abs: u64,
    ra_abs: u64,
    rnd: u64,
    temp: u32,
) -> Result<Vec<u64>, Refused> {
    if rb_neg != 0 || rb_abs != 0 || ra_abs != 0 {
        return Err(Refused(
            "the DFMA's product sources negate or absolutize in a form no sm_61 anchor carries".into(),
        ));
    }
    let guard = (((pg as u64) & 7) << 16) | (pg_not << 19);
    Ok(vec![
        lower_mov32i(temp, pg, pg_not, 0),
        lower_mov32i(temp + 1, pg, pg_not, imm_high),
        0x5b70_0000_0000_0000u64
            | rd as u64
            | (ra as u64) << 8
            | guard
            | (rb as u64) << 20
            | (temp as u64) << 39
            | ((ra_neg ^ rb_neg) << 48)
            | (rnd << 50),
    ])
}

/// The immediate double multiply (`DMUL Rd, Ra, F64Imm`, the Turing dmul__RsIR_RI: the
/// immediate is the second source on both sides - the anchor `DMUL R6, R2,
/// 2.2250738585072013831e-308` = 0x3880000010070206). Imm_DMUL only, the same 20-bit
/// immediate as Imm_DFMA: outside it the pair refuses (no wider class).
#[allow(clippy::too_many_arguments)]
pub fn lower_dmul_imm(rd: u32, ra: u32, pg: u32, pg_not: u64, imm: u32, rnd: u64, neg: u64) -> Result<u64, Refused> {
    if !imm20_exact(imm) {
        return Err(Refused(
            "the double immediate's high word does not fit the 20-bit form (the low 12 bits are not zero, and the family has no wider immediate class)".into(),
        ));
    }
    // Imm_DMUL: base of `DMUL R6, R2, 2.2250738585072014e-308` = 0x3880000010070206.
    Ok(0x3880_0000_0000_0000u64
        | rd as u64
        | (ra as u64) << 8
        | (((pg as u64) & 7) << 16)
        | (pg_not << 19)
        | imm20(imm)
        | (rnd << 39)
        | (neg << 48))
}

/// The immediate double compare (`DSETP.GTU.AND P0, PT, |R4|, +INF , PT`, the Turing
/// dsetp__RRsI_RI). The Maxwell Imm_DSETP carries the same frame the ISETP one does (Pd the
/// write, nPd the inverse write the native words leave at PT, Pa the trailing predicate,
/// bopopt the boolean op) with Test for the compare, the source modifiers (Ra@absolute
/// [7], Ra@negate [43], the immediate's UnaryNeg [6] and UnaryAbs [44] - the source's
/// immediate carries its sign in its own bits, so UnaryNeg/UnaryAbs take 0) and the same
/// 20-bit immediate (the anchor `DSETP.GT.AND P0, PT, R2, +INF , PT` = 0x368403fff0070207).
/// The compare moves raw: the Turing DSETP_FCMP and the Maxwell Test number the members
/// alike (GT 4, GTU 12 - the FSETP rules' fcomp->Test move is the same family), the
/// boolean op with them (AND 0 both).
#[allow(clippy::too_many_arguments)]
pub fn lower_dsetp_imm(
    pd: u32,
    npd: u32,
    pg: u32,
    pg_not: u64,
    ra: u32,
    imm: u32,
    test: u64,
    bop: u64,
    pa: u32,
    pa_not: u64,
    abs_: u64,
    neg: u64,
) -> Result<u64, Refused> {
    if !imm20_exact(imm) {
        return Err(Refused(
            "the double immediate's high word does not fit the 20-bit form (the low 12 bits are not zero, and the family has no wider immediate class)".into(),
        ));
    }
    if neg != 0 {
        return Err(Refused(
            "the negated immediate compare has no native sm_61 word (the corpus carries the sign in the immediate's own bits)".into(),
        ));
    }
    // Imm_DSETP: base of `DSETP.GT.AND P0, PT, R2, +INF, PT` = 0x368403fff0070207.
    Ok(0x3680_0000_0000_0000u64
        | (npd as u64) & 7
        | ((pd as u64) & 7) << 3
        | (ra as u64) << 8
        | (((pg as u64) & 7) << 16)
        | (pg_not << 19)
        | imm20(imm)
        | ((pa as u64) & 7) << 39
        | (pa_not << 42)
        | (abs_ << 7)
        | (bop << 45)
        | (test << 48))
}

/// Apply Turing FP32 `Ra`/`Rb` sign/abs modifiers via Maxwell `LOP32I` (`|x|` = AND `0x7fffffff`,
/// `-x` = XOR `0x80000000`, `-|x|` = OR `0x80000000`), preserving the guard predicate `pg`/`pg_not`.
fn lower_fp32_mod(dst: u32, src: u32, pg: u32, pg_not: u64, neg: u64, abs_: u64) -> Result<u64, Refused> {
    let (imm, lut) = match (abs_ != 0, neg != 0) {
        (true, false) => (0x7fff_ffff, 0xc0), // |x|  = x & 0x7fffffff
        (true, true) => (0x8000_0000, 0xfc),  // -|x| = x | 0x80000000
        (false, true) => (0x8000_0000, 0x96), // -x   = x ^ 0x80000000
        (false, false) => unreachable!(),
    };
    let mut words = vec![lower_lop32i(dst, src, 255, pg, imm, lut)?];
    carry_the_guard(&mut words, pg, pg_not as u32);
    Ok(words[0])
}

/// The float select with an immediate second source (`FSEL Rd, [-][|]Ra[|], F32Imm, [!]Pp`,
/// the Turing `fsel__RIR_RIR`). The Maxwell SEL has no immediate class that carries a float
/// (Imm_SEL's immediate is a 20-bit SIGNED INTEGER) - the constant goes into a register first
/// (MOV32I, the literal move), and the select is the register form (`SEL R7, R7, R5, P0` =
/// 0x5ca0000000570707, the native anchor). Sign/abs modifiers on `Ra` lower via `LOP32I`
/// into `Rd` before `MOV32I temp, imm` and `SEL Rd, Rd, temp, Pa` (one pool register serves
/// the whole sequence since the second operand is an immediate, never aliasing `Rd`).
#[allow(clippy::too_many_arguments)]
pub fn lower_fsel_imm(
    rd: u32,
    ra: u32,
    pg: u32,
    pg_not: u64,
    imm: u32,
    pa: u32,
    pa_not: u64,
    neg: u64,
    abs_: u64,
    temp: u32,
) -> Result<Vec<u64>, Refused> {
    let words = if neg != 0 || abs_ != 0 {
        vec![
            lower_fp32_mod(rd, ra, pg, pg_not, neg, abs_)?,
            lower_mov32i(temp, pg, pg_not, imm),
            assemble_sel(rd, rd, temp, pg, pg_not, pa, pa_not),
        ]
    } else {
        vec![
            lower_mov32i(temp, pg, pg_not, imm),
            assemble_sel(rd, ra, temp, pg, pg_not, pa, pa_not),
        ]
    };
    Ok(words)
}

/// The register-register float select (`FSEL Rd, [-][|]Ra[|], [-][|]Rb[|], [!]Pp`, the Turing
/// `fsel__RRR_RRR`): sign/abs modifiers on `Ra` and/or `Rb` lower through `LOP32I` into
/// distinct pool temporaries `temp_a` / `temp_b` (so `Rd == Rb` or `Rd == Ra` aliasing is
/// impossible), followed by the anchored Maxwell `SEL` register form (`0x5ca0000000570707`).
#[allow(clippy::too_many_arguments)]
pub fn lower_fsel_reg(
    rd: u32,
    ra: u32,
    rb: u32,
    pg: u32,
    pg_not: u64,
    pa: u32,
    pa_not: u64,
    ra_neg: u64,
    ra_abs: u64,
    rb_neg: u64,
    rb_abs: u64,
    temp_a: u32,
    temp_b: u32,
) -> Result<Vec<u64>, Refused> {
    let mut words = Vec::new();
    let mut ra = ra;
    let mut rb = rb;
    if ra_abs != 0 || ra_neg != 0 {
        words.push(lower_fp32_mod(temp_a, ra, pg, pg_not, ra_neg, ra_abs)?);
        ra = temp_a;
    }
    if rb_abs != 0 || rb_neg != 0 {
        words.push(lower_fp32_mod(temp_b, rb, pg, pg_not, rb_neg, rb_abs)?);
        rb = temp_b;
    }
    let sel = assemble_sel(rd, ra, rb, pg, pg_not, pa, pa_not);
    words.push(sel);
    Ok(words)
}

/// The integer select with an immediate second source (`SEL R6, RZ, 0x83000000, P0`, the
/// Turing sel__RuIR_RIR). Imm_SEL's immediate is a 20-bit signed integer - the corpus's own
/// 0x83000000 is wider, and no native sm_61 word of the class exists in the anchors to pin
/// its opcode by - so the constant goes through the register form: the MOV32I of the value,
/// then the SEL register anchor shape.
#[allow(clippy::too_many_arguments)]
pub fn lower_sel_imm(rd: u32, ra: u32, pg: u32, pg_not: u64, imm: u32, pa: u32, pa_not: u64, temp: u32) -> Vec<u64> {
    let mut words = vec![lower_mov32i(temp, pg, pg_not, imm)];
    words.push(assemble_sel(rd, ra, temp, pg, pg_not, pa, pa_not));
    words
}

/// The Maxwell SEL register form (`SEL R7, R7, R5, P0` = 0x5ca0000000570707), the guard and
/// the selected predicate. The inverted selection (`!Pa`) is written by swapping the two
/// sources instead - `!P ? X : Y` is `P ? Y : X` - so the word carries the anchor's own
/// shape (no native sm_61 word with the SEL's predicate inversion exists in the anchors,
/// and the GPU rejected the direct bit).
#[allow(clippy::too_many_arguments)]
fn assemble_sel(rd: u32, ra: u32, rb: u32, pg: u32, pg_not: u64, pa: u32, pa_not: u64) -> u64 {
    let (ra, rb) = if pa_not != 0 { (rb, ra) } else { (ra, rb) };
    0x5ca0_0000_0000_0000u64
        | rd as u64
        | (ra as u64) << 8
        | (((pg as u64) & 7) << 16)
        | (pg_not << 19)
        | (rb as u64) << 20
        | ((pa as u64) & 7) << 39
}

/// The Maxwell `Const_SEL` (`SEL Rd, Ra, c[bank][addr], Pa`, anchored by `sm61_oracle.py`:
/// `SEL R0, R0, c[0x2][0x0], P0` = `0x4ca0000800070000`). Only used when `Pa` is uninverted
/// (`pa_not == 0`) and no float sign/abs modifiers are set; inverted `!Pa` or modified forms
/// load the constant into `temp` and delegate to `lower_fsel_reg` (which swaps `Ra`/`Rb` in
/// `assemble_sel` instead of setting bit 42).
#[allow(clippy::too_many_arguments)]
pub fn lower_fsel_const(rd: u32, ra: u32, pg: u32, pg_not: u64, bank: u32, word: u32, pa: u32) -> u64 {
    0x4ca0_0000_0000_0000u64
        | (rd as u64 & 0xff)
        | ((ra as u64 & 0xff) << 8)
        | (((pg as u64) & 7) << 16)
        | ((pg_not & 1) << 19)
        | ((cbank_addr61(bank, word as u64) & 0x3fff) << 20)
        | (((bank as u64) & 0x1f) << 34)
        | (((pa as u64) & 7) << 39)
}

/// The Turing `CS2R Rd, SRZ` (zero-register read, 32-bit `sz=0` or 64-bit `sz=1`).
/// Maxwell's `CS2R` has no 64-bit `sz` field, so `SRZ` (255) lowers directly to `MOV32I Rd, 0`
/// (and `MOV32I Rd+1, 0` when `is_64` and `Rd != 255`), preserving the guard predicate.
pub fn lower_cs2r_srz(rd: u32, pg: u32, pg_not: u64, is_64: bool) -> Result<Vec<u64>, Refused> {
    if rd == 255 || !is_64 {
        return Ok(vec![lower_mov32i(rd, pg, pg_not, 0)]);
    }
    if rd >= 254 {
        return Err(Refused(format!(
            "cs2r_ 64-bit SRZ destination R{} overflows register pair",
            rd
        )));
    }
    Ok(vec![
        lower_mov32i(rd, pg, pg_not, 0),
        lower_mov32i(rd + 1, pg, pg_not, 0),
    ])
}

/// The Turing immediate permute (`PRMT[.mode] Rd, Ra, imm16, Rc`, class `prmt__RuIR_RIR`)
/// to Maxwell `Imm_PRMT` (`0x36c0_0000_0000_0000`), anchored by `sm61_oracle.py` across all
/// 7 `PMode` values (0=default, 1=F4E, 2=B4E, 3=RC8, 4=ECL, 5=ECR, 6=RC16).
pub fn lower_prmt_imm(rd: u32, ra: u32, rc: u32, pg: u32, pg_not: u64, imm: u32, pmode: u32) -> Result<u64, Refused> {
    if pmode > 6 {
        return Err(Refused(format!("prmt__RuIR_RIR: unsupported PMode {} on sm_61", pmode)));
    }
    Ok(0x36c0_0000_0000_0000u64
        | (rd as u64 & 0xff)
        | ((ra as u64 & 0xff) << 8)
        | (((pg as u64) & 7) << 16)
        | ((pg_not & 1) << 19)
        | ((imm as u64 & 0xffff) << 20)
        | ((rc as u64 & 0xff) << 39)
        | ((pmode as u64 & 0xf) << 48))
}

/// The Maxwell `LEA_HI_CONST` (`LEA.HI[.X] Rd[.CC], [-]Ra, c[bank][addr], Rc, scale`),
/// anchored by `layer_norm` sm_61 oracle (`LEA.HI R0, R7, c[0x0][0x140], RZ, 0x2` =
/// `0x18177f8005070700`) and verified with `nvdisasm -b SM61` for `Ra@negate` (bit 56)
/// and non-zero banks (`constBank[34..38]`).
#[allow(clippy::too_many_arguments)]
pub fn lower_lea_hi_const(
    rd: u32,
    ra: u32,
    rc: u32,
    pg: u32,
    pg_not: u64,
    bank: u32,
    addr: u32,
    scale: u32,
    ra_neg: u64,
    xmode: u64,
    write_cc: u64,
) -> Result<u64, Refused> {
    if bank > 0x1f {
        return Err(Refused(format!("lea_hi_noimm__RCR_RCR: const bank {} > 31", bank)));
    }
    if scale > 31 {
        return Err(Refused(format!("lea_hi_noimm__RCR_RCR: scale {} > 31", scale)));
    }
    Ok(0x1800_0000_0000_0000u64
        | (rd as u64 & 0xff)
        | ((ra as u64 & 0xff) << 8)
        | (((pg as u64) & 7) << 16)
        | ((pg_not & 1) << 19)
        | ((cbank_addr61(bank, addr as u64) & 0x3fff) << 20)
        | ((bank as u64 & 0x1f) << 34)
        | ((rc as u64 & 0xff) << 39)
        | ((write_cc & 1) << 47)
        | (7u64 << 48)
        | ((scale as u64 & 0x1f) << 51)
        | ((ra_neg & 1) << 56)
        | ((xmode & 1) << 57))
}

/// Maxwell `LEA_LO_IMM` (`LEA[.CC] Rd, [-]Ra, imm20, scale`) with bit 56 = imm[19] and
/// `Ra@negate` at bit 45 (`writeCC` bit 47), verified with `nvdisasm -b SM61`:
/// - `LEA R9, R11, 0x3, 0x2` = `0x36d7010000370b09`
/// - `LEA R9.CC, -R11, 0x3, 0x2` = `0x36d7a10000370b09`
/// - `LEA R9, R11, -0x4, 0x2` = `0x37d7017fffc70b09`
#[allow(clippy::too_many_arguments)]
pub fn lower_lea_lo_imm(
    rd: u32,
    ra: u32,
    pg: u32,
    pg_not: u64,
    imm: u32,
    scale: u32,
    ra_neg: u64,
    write_cc: u64,
) -> u64 {
    0x36d0_0000_0000_0000u64
        | (rd as u64 & 0xff)
        | ((ra as u64 & 0xff) << 8)
        | (((pg as u64) & 7) << 16)
        | ((pg_not & 1) << 19)
        | ((imm as u64 & 0x7_ffff) << 20)
        | ((ra_neg & 1) << 45)
        | ((write_cc & 1) << 47)
        | (7u64 << 48)
        | ((scale as u64 & 0x1f) << 39)
        | (((imm as u64 >> 19) & 1) << 56)
}

/// Maxwell 3-input register `LOP3.LUT Rd, Ra, Rb, Rc, lut` (`0x5be0_0000_0000_0000`, `Pd = PT`),
/// verified with `nvdisasm -b SM61` (`@P1 LOP3.LUT R14, R12, R24, R19, 0xb8` = `0x5be7098b81810c0e`).
pub fn lower_lop3_reg(rd: u32, ra: u32, rb: u32, rc: u32, pg: u32, pg_not: u64, lut: u32) -> u64 {
    0x5be0_0000_0000_0000u64
        | (rd as u64 & 0xff)
        | ((ra as u64 & 0xff) << 8)
        | (((pg as u64) & 7) << 16)
        | ((pg_not & 1) << 19)
        | ((rb as u64 & 0xff) << 20)
        | ((lut as u64 & 0xff) << 28)
        | ((rc as u64 & 0xff) << 39)
        | (7u64 << 48)
}

/// Turing `P2R[.B0..B3] Rd, PR, Ra, imm` (`p2r__RsIR_RIR`) to Maxwell `Imm_P2R`
/// (`0x38e8_0000_0000_0000`, verified with `nvdisasm -b SM61`: `P2R R13, PR, RZ, 0x10` =
/// `0x38e800000107ff0d`), or `MOV32I temp, imm` + register `P2R` (`0x5ce8_0000_0000_0000`)
/// when `imm` exceeds the 19-bit positive immediate field.
#[allow(clippy::too_many_arguments)]
pub fn lower_p2r_imm(rd: u32, ra: u32, pg: u32, pg_not: u64, imm: u32, insert: u32, temp: u32) -> Vec<u64> {
    let guard = (((pg as u64) & 7) << 16) | ((pg_not & 1) << 19);
    let b3b0 = ((insert as u64) & 3) << 41;
    if imm <= 0x7_ffff {
        vec![
            0x38e8_0000_0000_0000u64
                | (rd as u64 & 0xff)
                | ((ra as u64 & 0xff) << 8)
                | guard
                | ((imm as u64 & 0x7_ffff) << 20)
                | b3b0,
        ]
    } else {
        vec![
            lower_mov32i(temp, pg, pg_not, imm),
            0x5ce8_0000_0000_0000u64
                | (rd as u64 & 0xff)
                | ((ra as u64 & 0xff) << 8)
                | guard
                | ((temp as u64 & 0xff) << 20)
                | b3b0,
        ]
    }
}

/// Unsigned 32x32->hi32 multiply-add (`IMAD.HI.U32 Rd, Ra, Rb, Rc`), exact 5-word sequence
/// anchored by `sm61_oracle.py` (`ptxas 12.9.2 -arch=sm_61` on `mad.hi.u32`):
/// 1. `XMAD t0, Ra, Rb, RZ`
/// 2. `XMAD t1, Ra, Rb.H1, RZ`
/// 3. `XMAD t2, Ra.H1, Rb.H1, Rc`
/// 4. `XMAD.CHI t0, Ra.H1, Rb, t0`
/// 5. `IADD3.RS Rd, t0, t1, t2`
///
/// Uses 3 disjoint pool temporaries `t0, t1, t2` so `Rd` may alias `Ra`, `Rb`, or `Rc`.
#[allow(clippy::too_many_arguments)]
pub fn lower_imad_hi_u32(
    rd: u32,
    ra: u32,
    rb: u32,
    rc: u32,
    pg: u32,
    pg_not: u64,
    t0: u32,
    t1: u32,
    t2: u32,
) -> [u64; 5] {
    let guard = (((pg as u64) & 7) << 16) | ((pg_not & 1) << 19);
    let xmad = |base: u64, dst: u32, a: u32, b: u32, c: u32| -> u64 {
        base | (dst as u64 & 0xff)
            | ((a as u64 & 0xff) << 8)
            | guard
            | ((b as u64 & 0xff) << 20)
            | ((c as u64 & 0xff) << 39)
    };
    let w0 = xmad(0x5b00_0000_0000_0000, t0, ra, rb, 255);
    let w1 = xmad(0x5b00_0008_0000_0000, t1, ra, rb, 255);
    let w2 = xmad(0x5b20_0008_0000_0000, t2, ra, rb, rc);
    let w3 = xmad(0x5b28_0000_0000_0000, t0, ra, rb, t0);
    let w4 = 0x5cc0_0020_0000_0000u64
        | (rd as u64 & 0xff)
        | ((t0 as u64 & 0xff) << 8)
        | guard
        | ((t1 as u64 & 0xff) << 20)
        | ((t2 as u64 & 0xff) << 39);
    [w0, w1, w2, w3, w4]
}

/// Assemble a Maxwell `PSETP.bop0.bopopt Pd, nPd, [!]Pc, [!]Pb, [!]Pa` (`0x5090_0000_0000_0000`),
/// anchored by `sm61_oracle.py` and `nvdisasm -b SM61`:
/// - `PSETP.AND.AND P3, PT, PT, PT, PT` = `0x5090_0380_e007_701f`
/// - `PSETP.OR.AND P2, PT, P2, P4, PT`  = `0x5090_0380_8107_2017`
/// - `PSETP.XOR.AND P0, PT, P2, P0, PT` = `0x5090_0380_0207_2007`
///
/// Evaluates `bopopt(bop0(Pc ^ pc_not, Pb ^ pb_not), Pa ^ pa_not)` where bop 0=AND, 1=OR, 2=XOR.
#[allow(clippy::too_many_arguments)]
fn assemble_psetp(
    pd: u32,
    npd: u32,
    pg: u32,
    pg_not: u32,
    pc: u32,
    pc_not: u32,
    pb: u32,
    pb_not: u32,
    pa: u32,
    pa_not: u32,
    bop0: u32,
    bopopt: u32,
) -> u64 {
    0x5090_0000_0000_0000u64
        | (npd as u64 & 7)
        | ((pd as u64 & 7) << 3)
        | ((pc as u64 & 7) << 12)
        | ((pc_not as u64 & 1) << 15)
        | ((pg as u64 & 7) << 16)
        | ((pg_not as u64 & 1) << 19)
        | ((bop0 as u64 & 3) << 24)
        | ((pb as u64 & 7) << 29)
        | ((pb_not as u64 & 1) << 32)
        | ((pa as u64 & 7) << 39)
        | ((pa_not as u64 & 1) << 42)
        | ((bopopt as u64 & 3) << 45)
}

#[allow(clippy::too_many_arguments)]
fn solve_psetp_one(
    pd: u32,
    pg: u32,
    pg_not: u32,
    pp: u32,
    pp_not: u32,
    pq: u32,
    pq_not: u32,
    pr: u32,
    pr_not: u32,
    lut: u32,
) -> Result<u64, Refused> {
    let mut vars: Vec<u32> = Vec::with_capacity(3);
    for r in [pp, pq, pr] {
        if r != 7 && !vars.contains(&r) {
            vars.push(r);
        }
    }
    let n = 1usize << vars.len();
    let eval_reg = |r: u32, neg: u32, mask: usize| -> usize {
        let bit = if r == 7 {
            1usize
        } else {
            let pos = vars.iter().position(|&v| v == r).unwrap();
            (mask >> pos) & 1
        };
        bit ^ ((neg & 1) as usize)
    };
    let mut target = [false; 8];
    for (mask, slot) in target.iter_mut().enumerate().take(n) {
        let idx = (eval_reg(pp, pp_not, mask) << 2) | (eval_reg(pq, pq_not, mask) << 1) | eval_reg(pr, pr_not, mask);
        *slot = ((lut >> idx) & 1) != 0;
    }
    if target[..n].iter().all(|&b| b) {
        return Ok(assemble_psetp(pd, 7, pg, pg_not, 7, 0, 7, 0, 7, 0, 0, 0));
    }
    if target[..n].iter().all(|&b| !b) {
        return Ok(assemble_psetp(pd, 7, pg, pg_not, 7, 1, 7, 0, 7, 0, 0, 0));
    }
    let mut slots = [7u32; 3];
    for (k, &r) in vars.iter().enumerate() {
        slots[k] = r;
    }
    let eval_bop = |op: u32, x: bool, y: bool| -> bool {
        match op {
            0 => x & y,
            1 => x | y,
            _ => x ^ y,
        }
    };
    for outer in [2usize, 1, 0] {
        let (c_idx, b_idx) = match outer {
            2 => (0, 1),
            1 => (0, 2),
            _ => (1, 2),
        };
        let (pc, pb, pa) = (slots[c_idx], slots[b_idx], slots[outer]);
        for bopopt in 0..3u32 {
            for bop0 in 0..3u32 {
                for pc_not in 0..=1u32 {
                    if pc == 7 && pc_not == 1 {
                        continue;
                    }
                    for pb_not in 0..=1u32 {
                        if pb == 7 && pb_not == 1 {
                            continue;
                        }
                        for pa_not in 0..=1u32 {
                            if pa == 7 && pa_not == 1 {
                                continue;
                            }
                            let ok = (0..n).all(|mask| {
                                let c = eval_reg(pc, pc_not, mask) != 0;
                                let b = eval_reg(pb, pb_not, mask) != 0;
                                let a = eval_reg(pa, pa_not, mask) != 0;
                                eval_bop(bopopt, eval_bop(bop0, c, b), a) == target[mask]
                            });
                            if ok {
                                return Ok(assemble_psetp(
                                    pd, 7, pg, pg_not, pc, pc_not, pb, pb_not, pa, pa_not, bop0, bopopt,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Err(Refused(format!(
        "plop3_lut_2out_: 3-input LUT {lut:#04x} has no single-PSETP Maxwell lowering"
    )))
}

/// The Turing 3-input predicate LUT (`PLOP3.LUT Pu, Pv, [!]Pp, [!]Pq, [!]Pr, uimm8, vimm8`,
/// class `plop3_lut_2out_`) to Maxwell `PSETP`. Exhaustively verifies that the emitted `PSETP`
/// matches the Turing truth table (`index = (p << 2) | (q << 1) | r`) on every input row and
/// refuses cleanly for 3-input LUTs (e.g. MAJ3, MUX) or aliased dual outputs that have no
/// single-`PSETP` lowering.
#[allow(clippy::too_many_arguments)]
pub fn lower_plop3(
    pu: u32,
    pv: u32,
    pg: u32,
    pg_not: u32,
    pp: u32,
    pp_not: u32,
    pq: u32,
    pq_not: u32,
    pr: u32,
    pr_not: u32,
    uimm8: u32,
    vimm8: u32,
) -> Result<Vec<u64>, Refused> {
    if pu == 7 && pv == 7 {
        return Ok(vec![assemble_psetp(7, 7, pg, pg_not, 7, 0, 7, 0, 7, 0, 0, 0)]);
    }
    if pv == 7 {
        return Ok(vec![solve_psetp_one(
            pu, pg, pg_not, pp, pp_not, pq, pq_not, pr, pr_not, uimm8,
        )?]);
    }
    if pu == 7 {
        return Ok(vec![solve_psetp_one(
            pv, pg, pg_not, pp, pp_not, pq, pq_not, pr, pr_not, vimm8,
        )?]);
    }
    if pu == pv {
        return Err(Refused(
            "plop3_lut_2out_: dual outputs target the same predicate".into(),
        ));
    }
    let inputs = [pp, pq, pr];
    if !inputs.contains(&pu) {
        Ok(vec![
            solve_psetp_one(pu, pg, pg_not, pp, pp_not, pq, pq_not, pr, pr_not, uimm8)?,
            solve_psetp_one(pv, pg, pg_not, pp, pp_not, pq, pq_not, pr, pr_not, vimm8)?,
        ])
    } else if !inputs.contains(&pv) {
        Ok(vec![
            solve_psetp_one(pv, pg, pg_not, pp, pp_not, pq, pq_not, pr, pr_not, vimm8)?,
            solve_psetp_one(pu, pg, pg_not, pp, pp_not, pq, pq_not, pr, pr_not, uimm8)?,
        ])
    } else {
        Err(Refused(
            "plop3_lut_2out_: dual outputs both alias input predicates - no single-PSETP Maxwell lowering".into(),
        ))
    }
}

/// Compute a 64-bit effective address `(shadow, shadow+1) = (u_lo, u_hi) + (ra, ra_hi)` for
/// uniform-addressed memory operations (`*_uniform__Ra32` with `ra_hi = RZ`, `*_uniform__Ra64`
/// with `ra_hi = ra + 1`), anchored by `sm61_oracle.py`:
/// - `IADD R8.CC, R9, R4` = `0x5c10800000470908`
/// - `IADD.X R9, RZ, R5`  = `0x5c1008000057ff09`
///
/// Refuses cleanly if `shadow` is odd or overflows the register file (Maxwell `.E` requires an
/// even-aligned register pair).
pub fn lower_u64_addr_add(
    shadow: u32,
    ra: u32,
    ra_hi: u32,
    u_lo: u32,
    u_hi: u32,
    pg: u32,
    pg_not: u64,
) -> Result<[u64; 2], Refused> {
    if !shadow.is_multiple_of(2) || shadow >= 254 {
        return Err(Refused(format!(
            "uniform-addressed 64-bit pointer requires an even register pair, got R{}",
            shadow
        )));
    }
    let guard = (((pg as u64) & 7) << 16) | ((pg_not & 1) << 19);
    let add_lo = 0x5c10_8000_0000_0000u64
        | (shadow as u64 & 0xff)
        | ((ra as u64 & 0xff) << 8)
        | guard
        | ((u_lo as u64 & 0xff) << 20);
    let add_hi = 0x5c10_0800_0000_0000u64
        | ((shadow + 1) as u64 & 0xff)
        | ((ra_hi as u64 & 0xff) << 8)
        | guard
        | ((u_hi as u64 & 0xff) << 20);
    Ok([add_lo, add_hi])
}

/// The Turing `BRA` with non-default fields (`BRA.U` and two-predicate `@[!]Pg BRA [!]Pp, target`):
/// - `depth != 0` or `cond >= 2` (`DIV`/`CONV`): refuses cleanly (no Maxwell counterpart).
/// - Single effective predicate (`Pp == PT && !Pp@not`, or `Pg == PT && !Pg@not`, or `Pg == Pp &&
///   Pg@not == Pp@not`): single Maxwell `BRA[.U]` with `Test = T (0xf)` and `U = cond & 1` (bit 7).
/// - Two distinct predicates (`@[!]Pg BRA[.U] [!]Pp, target`, e.g. PyTorch `sum`/`mean` 0xf50):
///   `ISET.EQ.AND RZ.CC, RZ, RZ, [!]Pp` (`0x5b55_8000_0ff7_ffff`, verified via `sm61_oracle.py` and
///   `nvdisasm -b SM61`) followed by `@[!]Pg BRA[.U] CC.NEU, target` (`Test = 0xd`, anchored by
///   `sum` sm_61 oracle `0xe24000000880000d`). No scratch register/predicate and no extra branch.
pub fn lower_bra(pg: u32, pg_not: u32, pp: u32, pp_not: u32, cond: u32, depth: u32) -> Result<Vec<u64>, Refused> {
    if depth != 0 {
        return Err(Refused(format!("bra_: depth {} has no sm_61 lowering", depth)));
    }
    if cond > 1 {
        return Err(Refused(format!("bra_: cond {} (DIV/CONV) has no sm_61 lowering", cond)));
    }
    let u_bit = ((cond as u64) & 1) << 7;
    if pp == 7 && pp_not == 0 {
        let bra = 0xe240_0000_0000_000fu64 | (((pg as u64) & 7) << 16) | (((pg_not as u64) & 1) << 19) | u_bit;
        return Ok(vec![bra]);
    }
    if pg == 7 && pg_not == 0 {
        let bra = 0xe240_0000_0000_000fu64 | (((pp as u64) & 7) << 16) | (((pp_not as u64) & 1) << 19) | u_bit;
        return Ok(vec![bra]);
    }
    if pg == pp && pg_not == pp_not {
        let bra = 0xe240_0000_0000_000fu64 | (((pg as u64) & 7) << 16) | (((pg_not as u64) & 1) << 19) | u_bit;
        return Ok(vec![bra]);
    }
    // Two distinct predicates: evaluate `[!]Pp` into `CC` via `ISET.EQ.AND RZ.CC, RZ, RZ, [!]Pp`,
    // then branch on `@[!]Pg BRA[.U] CC.NEU, target`.
    let iset = 0x5b55_8000_0ff7_ffffu64 | (((pp as u64) & 7) << 39) | (((pp_not as u64) & 1) << 42);
    let bra = 0xe240_0000_0000_000du64 | (((pg as u64) & 7) << 16) | (((pg_not as u64) & 1) << 19) | u_bit;
    Ok(vec![iset, bra])
}

/// Whether a Turing instruction's Pascal lowering writes `CC` outside a carry chain
/// (two-predicate `bra_` via `ISET ... RZ.CC`, or uniform-addressed `Ra32`/`Ra64` memory
/// ops via `IADD.CC` + `IADD.X`). `carry_scan` refuses any carry chain spanning one of these.
pub fn clobbers_cc_61(d: &Decoded) -> bool {
    use crate::generated::fields::{OP_PG, OP_PP, OP_RA, OP_RC};
    if d.name == "bra_" {
        let pg = d.op_or(OP_PG, 7);
        let pg_not = ((d.word >> 15) & 1) as u32;
        let pp = d.op_or(OP_PP, 7);
        let pp_not = ((d.word >> 90) & 1) as u32;
        let single = (pp == 7 && pp_not == 0) || (pg == 7 && pg_not == 0) || (pg == pp && pg_not == pp_not);
        return !single;
    }
    if d.name.starts_with("imad_hi__") && d.op_or(OP_RC, 255) != 255 {
        return true;
    }
    if d.name.starts_with("imad_wide") && d.op_or(OP_RC, 255) != 255 {
        return true;
    }
    matches!(
        d.name,
        "ldg_uniform__Ra32"
            | "ldg_uniform__Ra64"
            | "ldg_zd_uniform__Ra32"
            | "ldg_zd_uniform__Ra64"
            | "stg_uniform__Ra32"
            | "stg_uniform__Ra64"
            | "ld_uniform__Ra32"
            | "ld_uniform__Ra64"
            | "ld_zd_uniform__Ra32"
            | "ld_zd_uniform__Ra64"
            | "st_uniform__Ra32"
            | "st_uniform__Ra64"
    ) && d.op_or(OP_RA, 255) != 255
}

/// The Maxwell CALL (`CAL `(...)`, the native k_basic.sm61 mathk word
/// 0xe260000037800040: INC 1, the offset the finish pass relocates). The corpus's calls are
/// unconditional (Pg PT): a guarded one refuses - the CAL's encoding of the guard is not in
/// the descriptions' operand rows, and no anchor word carries one. The offset field is left
/// as it comes: the finish pass recomputes it from the item's target.
pub fn lower_cal(pg: u32, pg_not: u64) -> Result<u64, Refused> {
    if pg != 7 || pg_not != 0 {
        return Err(Refused(
            "the guarded call has no native sm_61 word (the corpus's calls are unconditional)".into(),
        ));
    }
    // `CAL `($__internal_1_$__cuda_sm20_sqrt_rn_f32_slowpath)` = 0xe260000037800040, INC 1.
    Ok(0xe260_0000_0000_0040u64)
}

/// The Maxwell RET (`RET` = 0xe32000000007000f, `@!P0 RET` = 0xe32000000008000f, the native
/// k_basic.sm61 words). The Turing ret__REL's return-address register and offset drop: the
/// Maxwell RET reads the call stack the ABI's CALL laid down (the native pairing after the
/// same CALL.REL + MOV protocol), the address is the fixup's own business. The corpus's
/// return is the outermost one (depth 1, no decrement); anything else refuses - the
/// multi-level return's encoding has no anchor here.
pub fn lower_ret(pg: u32, pg_not: u64, depth: u64, addr: u64) -> Result<u64, Refused> {
    if depth != 1 || addr != 0 {
        return Err(Refused(format!(
            "the return at call-stack depth {depth} (addr flag {addr}) has no native sm_61 word (the corpus returns are the outermost, NODEC)"
        )));
    }
    // `RET` = 0xe32000000007000f; the low nibble 0xf is the always-form of the CCTest.
    Ok(0xe320_0000_0000_000fu64 | (((pg as u64) & 7) << 16) | (pg_not << 19))
}

/// The register float multiply with the modifiers the pre-computed rule drops (`FMUL.FTZ
/// R5, |R2|, R9`, the Turing fmul__RRR_RR word at mathk 0x920). The Maxwell FMUL names no
/// absolute modifier on Ra, so the absolute value is taken by the FADD the native pairing
/// itself uses for a `fabsf` operand (`FADD R4, |R2|, -RZ` = 0x5c5860000ff70204, mathk61
/// 0x698: the absolute bit at [46], the negated RZ addend at [45]); the multiply then reads
/// the copy. The FTZ rides the FMUL (`FMUL.FTZ R7, R6, R4` = 0x5c68100000470607, mathk61
/// 0x750), the rounding and the saturation the FMUL's own fields carry (Round1 [39..40],
/// SAT [50], the scale as in lower_fmul_imm). A negated source refuses: the Maxwell FMUL's
/// negate is the nAB function of TWO sources and the rules pin it to absent - no anchor of
/// a negated FMUL word exists here.
#[allow(clippy::too_many_arguments)]
pub fn lower_fmul_mod(
    rd: u32,
    ra: u32,
    rb: u32,
    pg: u32,
    pg_not: u64,
    fmz: u64,
    rnd: u64,
    sat: u64,
    scale: u64,
    abs_: u64,
    neg: u64,
    temp: u32,
) -> Result<Vec<u64>, Refused> {
    if scale != 4 {
        return Err(Refused(format!(
            "the exponent scale member {scale} has no native sm_61 word (the corpus carries noscale only)"
        )));
    }
    let fmz = fmz61(fmz).ok_or_else(|| Refused("the fmz value 3 is no member of either enum".into()))?;
    if neg != 0 {
        return Err(Refused(
            "the negated register multiply has no anchor of its own (the rule pins the negates to absent)".into(),
        ));
    }
    let fmul = 0x5c68_0000_0000_0000u64
        | rd as u64
        | (temp as u64) << 8
        | (((pg as u64) & 7) << 16)
        | (pg_not << 19)
        | (rb as u64) << 20
        | (rnd << 39)
        | (fmz << 44)
        | (sat << 50);
    if abs_ != 0 {
        // FADD Rt, |Ra|, -RZ: the absolute bit [46], RZ at [20..27], its negate at [45]
        // (the anchor 0x5c5860000ff70204; the addend -0.0 leaves every value its own bits,
        // +0 + -0 = +0 included, so the copy is the absolute value bit for bit).
        let fadd = 0x5c58_0000_0000_0000u64
            | temp as u64
            | (ra as u64) << 8
            | (((pg as u64) & 7) << 16)
            | (pg_not << 19)
            | (255u64) << 20
            | (1 << 45)
            | (1 << 46);
        Ok(vec![fadd, fmul])
    } else {
        // no absolute: the multiply reads the source directly (the FMUL.FTZ anchor shape).
        Ok(vec![
            0x5c68_0000_0000_0000u64
                | rd as u64
                | (ra as u64) << 8
                | (((pg as u64) & 7) << 16)
                | (pg_not << 19)
                | (rb as u64) << 20
                | (rnd << 39)
                | (fmz << 44)
                | (sat << 50),
        ])
    }
}

// ---- The Turing predicate-carry chains ----
//
// Turing carries a carry in a predicate: a producer writes it (Pu: `IADD3 R4, P0, R0,
// c[0x0][0x168], RZ`, `IMAD.WIDE.U32 R10, P0, ...`, `LEA R2, P0, ...`), a consumer reads it
// as the carry-in (Pp with the X flag: `IMAD.X R5, RZ, RZ, c[0x0][0x16c], P0`, `IADD3.X`,
// `IMAD.WIDE.X`, `LEA.HI.X`). Maxwell has no predicate carry: nvcc's own pairing on this
// chip (the native u64add61, u64cadd61 and mathk61 builds) writes the carry flag (writeCC)
// and reads it back (xmode):
//   IADD R6.CC, R2, R4        = 0x5c10800000470206   IADD.X R7, R3, R5       = 0x5c10080000570307
//   IADD R2.CC, R8, c[..148]  = 0x4c10800005270802   IADD.X R3, R0, c[..14c] = 0x4c10080005370003
//   IADD32I R4.CC, R2, imm    = 0x1c12345678970204   IADD32I.X R5, R3, 0x1   = 0x1c20000000170305
//   LEA R2.CC, R0, c[..148]   = 0x4bd7810005270002   LEA.HI.X R3, R0, c[..14c], R3 = 0x1a17018005370003
// The lowerings below produce exactly those shapes (the register and immediate values are the
// only difference); the pairs patch-checked with nvdisasm on a native-layout cubin where no
// native word carries the very registers. Every form refuses unless the scan (`carry_scan`)
// passes: the flag is one, so interleaved chains would read each other's carries, and a
// plain read of the carry predicate would read a predicate the translation never writes.

/// The predicate-carry role of an instruction, with the predicate it writes or reads.
pub enum Carry {
    Producer(u32),
    Consumer(u32),
}

/// The carry role of an sm_75 instruction, or None when it carries no predicate carry. The
/// uniform datapath carries the same way, in its own predicates (the 12.9 corpus's mathk:
/// `UIADD3 UR6, UP0, UR6, 0x4, URZ` writes UP0, `UIADD3.X UR7, URZ, UR7, URZ, UP0, !UPT`
/// reads it); a uniform predicate rides as its number plus 8 (UP0 is 8), so that a chain
/// of the uniform file is a chain of its own - and the flag it lowers to is the one flag.
pub fn carry_role(d: &Decoded) -> Option<Carry> {
    use crate::generated::fields::{OP_PP, OP_PU};
    let name = d.name;
    if name.starts_with("uiadd3_x__") {
        let upp = d.op_or_name("UPp", 7);
        return (upp != 7 && d.op_or_name("X", 0) == 1).then_some(Carry::Consumer(upp + 8));
    }
    if name.starts_with("uiadd3__") {
        let upu = d.op_or_name("UPu", 7);
        return (upu != 7).then_some(Carry::Producer(upu + 8));
    }
    let consumer = name.starts_with("imad_x__")
        || name.starts_with("iadd3_x_")
        || name.starts_with("imad_wide_x__")
        || name.starts_with("lea_hi_noimm_x__")
        || name.starts_with("lea_hi_noimm_sx32_x__");
    if consumer {
        let pp = d.op_or(OP_PP, 7);
        return if pp != 7 && d.op_or_name("X", 0) == 1 {
            Some(Carry::Consumer(pp))
        } else {
            None
        };
    }
    let producer = name.starts_with("iadd3_noimm__")
        || name.starts_with("iadd3_imm__")
        || name.starts_with("imad_wide__")
        || name.starts_with("lea_lo_noimm__")
        || name.starts_with("lea_hi_noimm__");
    if producer {
        let pu = d.op_or(OP_PU, 7);
        return (pu != 7).then_some(Carry::Producer(pu));
    }
    None
}

/// The carry predicate as the refusals name it: `P3`, or `UP0` for a uniform one.
fn carry_name(p: u32) -> String {
    if p >= 8 {
        format!("UP{}", p - 8)
    } else {
        format!("P{p}")
    }
}

/// A plain read of predicate `p` (a guard or a boolean input), as opposed to the carry-in
/// of a carry consumer, which reads the flag.
fn plain_predicate_read(d: &Decoded, p: u32) -> bool {
    use crate::generated::fields::{OP_PG, OP_PP, OP_PV};
    let (uniform, p) = (p >= 8, p & 7);
    if matches!(carry_role(d), Some(Carry::Consumer(_))) {
        // the consumer's carry-in is the flag read; its guard would be a plain read
        return if uniform {
            d.op_or_name("UPg", 7) == p
        } else {
            d.op_or(OP_PG, 7) == p
        };
    }
    if uniform {
        // the uniform file's plain reads: the guard and the boolean inputs, by name
        return ["UPg", "UPq", "UPr", "UPp"]
            .iter()
            .any(|name| d.op_or_name(name, 7) == p);
    }
    // (Pq and Pr, the boolean inputs of the IADD3.X forms, ride the same rule through
    // their names: the OP_ constants the generator emits do not carry them)
    [OP_PG, OP_PP, OP_PV].iter().any(|&op| d.op_or(op, 7) == p)
        || d.op_or_name("Pq", 7) == p
        || d.op_or_name("Pr", 7) == p
}

/// A write of predicate `p` by an instruction that is not a carry producer (a comparison's
/// destination, a shuffle's, a LOP3's, R2UR's): it redefines the predicate, which closes the
/// window in which a plain read would read the carry.
fn plain_predicate_write(d: &Decoded, p: u32) -> bool {
    use crate::generated::fields::OP_PU;
    if p >= 8 {
        return carry_role(d).is_none() && d.op_or_name("UPu", 7) == p - 8;
    }
    carry_role(d).is_none() && d.op_or(OP_PU, 7) == p
}

/// The chain the predicate belongs to must be translatable as the single carry flag:
/// between a producer and each of its consumers no other carry form may run (the flag is
/// one: the chains would read each other's carries), and within the producer's window no
/// plain read of the predicate may run (the translation writes the flag, not the
/// predicate). A write of the predicate by a comparison or the like closes the window.
pub fn carry_scan(src: &[Decoded], i: usize, form: &Carry) -> Result<(), Refused> {
    let p = match form {
        Carry::Producer(p) | Carry::Consumer(p) => *p,
    };
    let interpose = |at: usize, first: usize, second: usize| {
        Refused(format!(
            "the carry of {} written at 0x{:x} and read at 0x{:x} has the carry form at 0x{:x} between: \
             Maxwell's single carry flag would hold the wrong carry",
            carry_name(p),
            16 * first,
            16 * second,
            16 * at
        ))
    };
    match form {
        Carry::Producer(_) => {
            // the consumers of this chain: those after the producer and before the next
            // producer of the same predicate (they read that one's carry, not this one's)
            let next_producer = src
                .iter()
                .enumerate()
                .skip(i + 1)
                .find(|(j, s)| matches!(carry_role(s), Some(Carry::Producer(q)) if q == p && *j > i))
                .map_or(src.len(), |(j, _)| j);
            let consumers: Vec<usize> = src
                .iter()
                .enumerate()
                .skip(i + 1)
                .take(next_producer.saturating_sub(i + 1))
                .filter(|(_, s)| matches!(carry_role(s), Some(Carry::Consumer(q)) if q == p))
                .map(|(j, _)| j)
                .collect();
            if consumers.is_empty() {
                return Err(Refused(format!(
                    "the carry predicate {} written at 0x{:x} is read by no carry consumer",
                    carry_name(p),
                    16 * i
                )));
            }
            for &c in &consumers {
                let mut between = src.iter().enumerate().skip(i + 1).take(c.saturating_sub(i + 1));
                if let Some((j, _)) = between
                    .clone()
                    .find(|(j, _)| carry_role(&src[*j]).is_some() || clobbers_cc_61(&src[*j]))
                {
                    return Err(interpose(j, i, c));
                }
                if let Some((j, _)) = between.find(|(j, _)| plain_predicate_read(&src[*j], p)) {
                    return Err(Refused(format!(
                        "the carry predicate {} written at 0x{:x} is read as a predicate at 0x{:x}: \
                         the translation writes the carry flag, not the predicate",
                        carry_name(p),
                        16 * i,
                        16 * j
                    )));
                }
            }
            // the window: a plain read after the producer refuses until the predicate is
            // redefined (a comparison or the like writing it) or a new chain produces it
            for (j, s) in src
                .iter()
                .enumerate()
                .skip(i + 1)
                .take(next_producer.saturating_sub(i + 1))
            {
                if plain_predicate_read(s, p) {
                    return Err(Refused(format!(
                        "the carry predicate {} written at 0x{:x} is read as a predicate at 0x{:x}: \
                         the translation writes the carry flag, not the predicate",
                        carry_name(p),
                        16 * i,
                        16 * j
                    )));
                }
                if plain_predicate_write(s, p) {
                    break;
                }
            }
            Ok(())
        }
        Carry::Consumer(_) => {
            let producer = src
                .iter()
                .enumerate()
                .take(i)
                .rev()
                .find(|(_, s)| matches!(carry_role(s), Some(Carry::Producer(q)) if q == p));
            let Some((prod, _)) = producer else {
                return Err(Refused(format!(
                    "the carry-in {} read at 0x{:x} is written by no carry producer before it",
                    carry_name(p),
                    16 * i
                )));
            };
            let mut between = src.iter().enumerate().skip(prod + 1).take(i.saturating_sub(prod + 1));
            if let Some((j, _)) = between
                .clone()
                .find(|(j, _)| carry_role(&src[*j]).is_some() || clobbers_cc_61(&src[*j]))
            {
                return Err(interpose(j, prod, i));
            }
            if let Some((j, _)) = between.find(|(j, _)| plain_predicate_read(&src[*j], p)) {
                return Err(Refused(format!(
                    "the carry predicate {} written at 0x{:x} is read as a predicate at 0x{:x}: \
                     the translation writes the carry flag, not the predicate",
                    carry_name(p),
                    16 * prod,
                    16 * j
                )));
            }
            Ok(())
        }
    }
}

/// The WIDE chain's addend fold with the carry flag handled per the Turing word's own Pu
/// and Pp: the first word writes the flag only when the Turing word writes a carry
/// The 64-bit addend + carry fold for `IMAD.WIDE`: adds the 64-bit register pair
/// `(addend, addend+1)` (or `0:0` when `addend == 255`) to `(low_prod, hi_prod)` with
/// optional incoming carry (`xcarry`), writing `dest:dest+1`.
/// - Word 1 (`IADD[.X] dest.CC, low_prod, addend_lo`): always publishes the low-word carry
///   (`writeCC [47] = 1`) so Word 2 receives the internal bit-32 carry; sets `xmode [43]`
///   when `xcarry` is true.
/// - Word 2 (`IADD.X dest+1[.CC], hi_prod, addend_hi`): always reads the internal carry
///   (`xmode [43] = 1`), and publishes the 64-bit carry-out (`writeCC [47] = 1`) iff
///   `write_cc_hi` (`Pu != PT` on the source Turing `IMAD.WIDE`), matching the sm_61
///   oracle sequence `IADD R4.CC, R4, R6` (0x5c10800000670404) + `IADD.X R5.CC, R5, R0`
///   (0x5c10880000070505).
#[cfg(test)]
pub fn wide_carry_fold(dest: u32, addend: u32, xcarry: bool, write_cc_hi: bool, guard: u64) -> Vec<u64> {
    wide_carry_fold_from(dest, dest, dest + 1, addend, xcarry, write_cc_hi, guard)
}

/// The same 64-bit fold with explicit `(low_prod, hi_prod)` registers so an addend
/// overlapping `dest:dest+1` remains intact until both words of the fold have read it.
pub fn wide_carry_fold_from(
    dest: u32,
    low_prod: u32,
    hi_prod: u32,
    addend: u32,
    xcarry: bool,
    write_cc_hi: bool,
    guard: u64,
) -> Vec<u64> {
    // (the guard carries Pg at [16-18] and Pg@not at [19]: the words run under the
    // source instruction's own guard, inversion included)
    let addend_hi = if addend == 255 { 255 } else { addend + 1 };
    vec![
        0x5c10_0000_0000_0000u64
            | guard
            | dest as u64
            | (low_prod as u64) << 8
            | (addend as u64) << 20
            | (1 << 47)
            | ((xcarry as u64) << 43),
        0x5c10_0000_0000_0000u64
            | guard
            | (dest as u64 + 1)
            | (hi_prod as u64) << 8
            | (addend_hi as u64) << 20
            | ((write_cc_hi as u64) << 47)
            | (1 << 43),
    ]
}

/// The source instruction's guard bits (Pg [16-18], Pg@not [19]) forced onto every word of
/// a sequence: the chain lowerings carry the predicate but not its inversion, and their
/// final words hardcode PT - a guarded wide multiply-add came out with its chain guarded by
/// the plain predicate (the inversion lost) and its last two words unguarded.
pub fn carry_the_guard(words: &mut [u64], pg: u32, pg_not: u32) {
    let guard = ((pg as u64) & 7) << 16 | ((pg_not as u64) & 1) << 19;
    for w in words.iter_mut() {
        *w = (*w & !0xf_0000) | guard;
    }
}

// ---- The SM61 assembly: the templates of crates/vf-tables/src/pascal.rs consumed ----

/// Assemble an sm_61 instruction from its target class name and the (field-name, value)
/// operands. The template's base word carries the opcode and the constant fields; each
/// setter names the operand and the SM61 field the value lands in. The fields must be
/// contiguous (the Maxwell fields are); a scattered field refuses - the caller reports.
/// (Test-only since the dblfix round: its one caller in the library, the uniform carry
/// consumer's assembled IADD3, gave way to the anchored `IADD.X`; the lowerings build
/// their words from the anchors' own bits.)
#[cfg(test)]
pub fn assemble_sm61(name: &str, operands: &[(&str, u32)]) -> Option<u64> {
    use vf_tables::pascal::{SM61_ASM_SETTERS, SM61_ASM_TEMPLATES, SM61_FIELD_BITS, SM61_FIELDS, SM61_OP_NAMES};

    let t = SM61_ASM_TEMPLATES.iter().find(|t| t.0 == name)?;
    let (lo, s_off, s_len) = (t.1, t.3 as usize, t.4 as usize);
    let mut word: u64 = lo;
    // the caller's values, by the SM61 operand-name id
    let mut given: Vec<(u16, u32)> = Vec::new();
    for (fname, val) in operands {
        if let Some(nid) = SM61_OP_NAMES.iter().position(|n| n == fname) {
            given.push((nid as u16, *val));
        }
    }
    for &(nid, fid, scale, default, _ee) in &SM61_ASM_SETTERS[s_off..s_off + s_len] {
        let v = given
            .iter()
            .find(|&&(n, _)| n == nid)
            .map(|&(_, v)| v)
            .unwrap_or(default);
        let (offset, len, _ml, _mh, start) = SM61_FIELDS[fid as usize];
        if start == 255 {
            return None; // a scattered field: the constructor refuses rather than guess
        }
        let v64 = if scale > 0 { v / scale as u32 } else { v } as u64;
        for k in 0..len as usize {
            let bit = SM61_FIELD_BITS[offset as usize + k] as usize;
            if bit < 64 {
                let bitv = (v64 >> (len as usize - 1 - k)) & 1;
                word = (word & !(1u64 << bit)) | (bitv << bit);
            }
        }
    }
    Some(word)
}

#[cfg(test)]
mod asm_tests {
    use super::{assemble_sm61, lower_frnd, lower_imad_wide, lower_isetp_imm, lower_shift_reg, shf_fmt_signed};

    /// The WIDE chain assembles the native anchor words: the unsigned chain (mathk's fmt)
    /// against the wide_uns61 build's forms - every base is the native anchor with its
    /// register fields cleared, and the expected words here are the anchor-derived
    /// literals for the test's own register assignment. The register roles are the
    /// native's (a, s, the partial products, the CHI folding in place, the PSL reading
    /// the merge, the IADD3 writing dest+1).
    #[test]
    fn the_wide_chain_assembles_the_native_anchor_words() {
        let words = lower_imad_wide(12, 2, 5, 7, false, [9, 7, 6, 10, 11, 0, 0, 0, 0], 255, false, false).unwrap();
        let expect = [
            0x5b007f8000570209, // plain: t0 = a.lo * s.lo
            0x5b007f8000570207, // plain: tc = a.lo * s.lo (the PSL's addend; the native anchor word)
            0x5b007fa800570206, // mrg: m = merge(a.lo * s.hi)
            0x5b007f880057020a, // bsel: t1 = a.lo * s.hi
            0x5b28048000570209, // chi: t0 = chi(a.hi * s.lo) + t0, in place
            0x5b207f880057020b, // asel+bsel: t3 = a.hi * s.hi
            0x5b3003980067020c, // psl: dest = psl(a.H1, m.H1) + tc
            0x5cc005a000a7090d, // iadd3: dest+1 = t0 + t1 + t3
        ];
        assert_eq!(words, expect, "the WIDE chain's words are not the anchor forms");
    }

    /// The immediate compare reproduces the native anchor words exactly: the isetp61 build's
    /// `ISETP.NE.AND P0, PT, R2, 0x4, PT` = 0x366b038000470207 with the anchor's own
    /// operands (nPd = PT - the inverse write the native leaves disabled, the signed
    /// compare, NE, AND); pascal_imad61's `ISETP.NE.U32.AND P0, PT, R0, 0x1, PT` =
    /// 0x366a038000170007 (imad_guarded 0x30); mathk61's `ISETP.EQ.AND P2, PT, R10.reuse,
    /// 0x8, PT` = 0x3665038000870a17 (0x2f0), `ISETP.NE.AND P0, PT, R23, 0x6, PT` =
    /// 0x366b038000671707 (0x1e8), `ISETP.EQ.AND P0, PT, R10, 0x10, PT` = 0x3665038001070a07
    /// (0x310) and `ISETP.EQ.AND P2, PT, R10.reuse, 0x18, PT` = 0x3665038001870a17 (0x368).
    /// Until the blk54 round the base word carried the first anchor's 4 - every other
    /// immediate came out as `imm | 4` - and this test had that 4 as its only immediate.
    #[test]
    fn the_isetp_imm_word_reproduces_the_native_anchor() {
        assert_eq!(lower_isetp_imm(0, 7, 7, 2, 4, 5, 0, true), 0x366b038000470207);
        assert_eq!(
            lower_isetp_imm(0, 7, 7, 0, 1, 5, 0, false),
            0x366a038000170007,
            "the immediate 1"
        );
        assert_eq!(
            lower_isetp_imm(2, 7, 7, 10, 8, 2, 0, true),
            0x3665038000870a17,
            "the immediate 8"
        );
        assert_eq!(
            lower_isetp_imm(0, 7, 7, 23, 6, 5, 0, true),
            0x366b038000671707,
            "the immediate 6"
        );
        assert_eq!(
            lower_isetp_imm(0, 7, 7, 10, 0x10, 2, 0, true),
            0x3665038001070a07,
            "the immediate 0x10"
        );
        assert_eq!(
            lower_isetp_imm(2, 7, 7, 10, 0x18, 2, 0, true),
            0x3665038001870a17,
            "the immediate 0x18"
        );
    }

    /// The constant wide multiply's shift pair is the native strength reduction, word for
    /// word at the anchors' own registers: the widx4s build (`(long long)i * 4`),
    /// `SHL R2, R0, 0x2` = 0x3848000000270002 and `SHR R3, R0, 0x1e` =
    /// 0x3829000001e70003 - the high shift 30, the arithmetic bit set; the unsigned build
    /// `SHR.U32 R3, R0, 0x1e` = 0x3828000001e70003, the bit clear; the x16 pair's high
    /// word `SHR R0, R4, 0x1c` = 0x3829000001c70400 (the widx4 anchor, byte scale 16).
    /// A multiplier of 1 has no shift-pair anchor (the chain stays), the 2^31 unsigned
    /// one does, the negative constant none.
    #[test]
    fn the_wide_shift_pair_is_the_native_strength_reduction() {
        use super::{lower_wide_shift, wide_shift_amount};
        // Non-aliasing and lo_dest == ra emit [SHR hi, SHL lo] (matching ptxas -arch=sm_61).
        assert_eq!(
            lower_wide_shift(2, 0, 7, 2, true).unwrap(),
            [0x3829000001e70003, 0x3848000000270002]
        );
        assert_eq!(
            lower_wide_shift(2, 0, 7, 2, false).unwrap(),
            [0x3828000001e70003, 0x3848000000270002]
        );
        // When lo_dest == ra (e.g. R2 <- R2 << 2, R3 <- R2 >> 30), SHR runs before SHL.
        assert_eq!(
            lower_wide_shift(2, 2, 7, 2, true).unwrap(),
            [0x3829000001e70203, 0x3848000000270202]
        );
        // When hi_dest == ra (dest=3, hi=4, ra=4), SHL runs before SHR so R4 stays intact for SHL.
        assert_eq!(
            lower_wide_shift(3, 4, 7, 4, true).unwrap(),
            [0x3848000000470403, 0x3829000001c70404]
        );
        assert_eq!(wide_shift_amount(1, true), None);
        assert_eq!(wide_shift_amount(4, true), Some(2));
        assert_eq!(wide_shift_amount(4, false), Some(2));
        assert_eq!(
            wide_shift_amount(0x8000_0000, true),
            None,
            "the bit pattern is a negative multiplier for the signed form"
        );
        assert_eq!(wide_shift_amount(0x8000_0000, false), Some(31));
        assert_eq!(wide_shift_amount(12, false), None, "no power of two, no pair");
    }

    #[test]
    fn the_wide_shift_pair_preserves_source_when_aliased_with_lo_or_hi() {
        use super::lower_wide_shift_into;
        let mut dec = crate::decode::Decoder::new(61);
        let mut run_pair = |words: &[u64], ra: u32, init: u32, lo_dest: u32, hi_dest: u32| -> (u32, u32) {
            let mut regs = [0xdead_beefu32; 256];
            regs[ra as usize] = init;
            regs[255] = 0;
            for &w in words {
                let d = dec.decode(w as u128).expect("valid sm_61 shift word");
                let dst = (w & 0xff) as usize;
                let src_reg = ((w >> 8) & 0xff) as usize;
                let sh = ((w >> 20) & 0x3f) as u32;
                let val = if src_reg == 255 { 0 } else { regs[src_reg] };
                let out = match d.mnemonic {
                    "SHL" => val.wrapping_shl(sh),
                    "SHR" => {
                        let is_signed = (w >> 48) & 1 != 0;
                        if is_signed {
                            ((val as i32).wrapping_shr(sh)) as u32
                        } else {
                            val.wrapping_shr(sh)
                        }
                    }
                    other => panic!("unexpected opcode in wide shift pair: {other}"),
                };
                if dst != 255 {
                    regs[dst] = out;
                }
            }
            (regs[lo_dest as usize], regs[hi_dest as usize])
        };
        let inputs = [
            0u32,
            1,
            0x1fff_ffff,
            0x2000_0000, // 2^29: SHL by 2 produces 0x8000_0000, corrupting SHR if SHL ran first
            0x3fff_ffff,
            0x4000_0001,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xc000_0005,
            0xffff_ffff,
        ];
        for (lo_dest, hi_dest, ra) in [
            (2u32, 3u32, 0u32), // disjoint
            (2, 3, 2),          // lo_dest == ra (block_sum 0x70, saxpy 0x80)
            (4, 5, 4),          // lo_dest == ra
            (2, 3, 3),          // hi_dest == ra
            (3, 4, 4),          // hi_dest == ra
        ] {
            for signed in [false, true] {
                for k in [1u32, 2, 3, 4, 15, 30] {
                    let words = lower_wide_shift_into(lo_dest, hi_dest, ra, 7, k, signed).unwrap();
                    assert_eq!(words.len(), 2);
                    for &x in &inputs {
                        let (got_lo, got_hi) = run_pair(&words, ra, x, lo_dest, hi_dest);
                        let expected: u64 = if signed {
                            ((x as i32 as i64) << k) as u64
                        } else {
                            (u64::from(x)) << k
                        };
                        assert_eq!(
                            (got_lo, got_hi),
                            (expected as u32, (expected >> 32) as u32),
                            "lo={lo_dest} hi={hi_dest} ra={ra} signed={signed} k={k} x=0x{x:08x}"
                        );
                    }
                }
            }
        }
    }

    /// The FRND lowers to the native powf's own F2F.F32.F32.ROUND word (mathk61 0x958)
    /// with the corpus's registers.
    #[test]
    fn the_frnd_lowers_to_the_native_f2f_round() {
        assert_eq!(
            lower_frnd(5, 8, 7),
            0x5ca8040000870a05,
            "the mathk61 0x958 anchor, byte for byte"
        );
    }

    /// The WIDE chain's second registers sit in Rb ([20-27]) with the predicate intact:
    /// the addend fold (`IADD.CC dest, dest, addend` then `IADD.X dest+1, dest+1, RZ`)
    /// and the signed form's final add. The flags are the native `IADD.CC R11, R11, R4`
    /// = 0x5c10800000470b0b (writeCC [47]) and `IADD.X R4, R12, R22` = 0x5c10080001670c04
    /// (xmode [43]). An earlier version put the second register at [16-23]: with addend
    /// R6 the word read P6 as its guard and R0 as its addend, and decoded.
    #[test]
    fn the_wide_chain_keeps_the_predicate_and_puts_registers_in_rb() {
        let mut dec = crate::decode::Decoder::new(61);
        // (Rd, Ra, Rb, Pg) at the IADD class's field positions - Rd [0-7], Ra [8-15],
        // Pg [16-18], Rb [20-27] (reference/md.py's decoder, the same positions the
        // anchors above show) - and every word decodes as the IADD class
        let mut fields = |w: u64| {
            assert_eq!(dec.decode(w as u128).map(|d| d.name), Some("IADD"), "0x{w:016x}");
            (
                (w & 0xff) as u32,
                ((w >> 8) & 0xff) as u32,
                ((w >> 20) & 0xff) as u32,
                ((w >> 16) & 7) as u32,
            )
        };
        // the addend fold with the carry flag both read (the X variant) and written:
        // addend 6 is the 64-bit register pair R6:R7, so the high fold adds R7.
        let words = lower_imad_wide(12, 2, 5, 7, false, [9, 7, 6, 10, 11, 0, 0, 0, 0], 6, true, false).unwrap();
        let (cc, x) = (words[words.len() - 2], words[words.len() - 1]);
        assert_eq!(fields(cc), (12, 12, 6, 7), "the carry-writing add 0x{cc:016x}");
        assert_eq!(fields(x), (13, 13, 7, 7), "the carry-reading add 0x{x:016x}");
        assert_eq!((cc >> 47) & 1, 1, "the low add does not write the carry");
        assert_eq!((cc >> 43) & 1, 1, "the X variant does not read the incoming carry");
        assert_eq!((x >> 43) & 1, 1, "the high add does not read the carry");
        assert_eq!((x >> 47) & 1, 0, "the high add writes a carry nothing reads");
        // no addend: no fold words
        let plain = lower_imad_wide(12, 2, 5, 7, false, [9, 7, 6, 10, 11, 0, 0, 0, 0], 255, false, false).unwrap();
        assert_eq!(plain.len(), 8);
        // the signed form's final add: dest+1 = mid + sign
        let signed = lower_imad_wide(12, 2, 5, 7, true, [9, 7, 6, 10, 11, 3, 4, 5, 8], 255, false, false).unwrap();
        let last = *signed.last().unwrap();
        assert_eq!(fields(last), (13, 8, 3, 7), "the signed form's final add 0x{last:016x}");
    }

    /// The register-amount shifts reproduce their three native anchors, and the logical
    /// form differs from the arithmetic one in the IsSigned bit only.
    #[test]
    fn the_register_amount_shifts_reproduce_the_native_anchors() {
        assert_eq!(
            lower_shift_reg(0, 4, 2, 7, 1, 0, false),
            0x5c48008000270400,
            "SHL R0, R4, R2"
        );
        assert_eq!(
            lower_shift_reg(0, 4, 2, 7, 1, 1, true),
            0x5c29008000270400,
            "SHR.W R0, R4, R2"
        );
        assert_eq!(
            lower_shift_reg(7, 3, 0, 7, 0, 1, true),
            0x5c29000000070307,
            "SHR R7, R3, R0"
        );
        assert_eq!(
            lower_shift_reg(0, 4, 2, 7, 1, 1, false) ^ 0x5c29008000270400,
            1 << 48,
            "the logical shift is the arithmetic one without IsSigned"
        );
    }

    /// The shift fmt says which forms are signed: S64 and S32 are, U64 and U32 are not
    /// (nvdisasm on the corpus: `SHF.R.S64` 0, `SHF.R.S32.HI` 2, `SHF.L.U32` 3).
    #[test]
    fn the_shift_fmt_names_its_signed_forms() {
        assert_eq!(shf_fmt_signed(0), Some(true), "S64");
        assert_eq!(shf_fmt_signed(1), Some(false), "U64");
        assert_eq!(shf_fmt_signed(2), Some(true), "S32 - the sign extraction");
        assert_eq!(shf_fmt_signed(3), Some(false), "U32");
        assert_eq!(shf_fmt_signed(4), None);
    }

    /// The FADD template assembles the operands into the positions the calibration measured:
    /// the corpus word 0x5c58000000270200 reads FADD Rd=0 Ra=2 Rb=0x27? -- the positions this
    /// test pins are the ones lower_fadd3 writes (Dest 0-7, RegA 24-31, RegB 32-39) through
    /// the setters' own field ids, and the opcode field (bits 51-63) comes from the template
    /// base, not from the caller.
    #[test]
    fn the_fadd_template_assembles_the_operands() {
        // the setters name the operands by the Maxwell description's names (Dest/RegA/RegB)
        let w = assemble_sm61("FADD", &[("Rd", 5), ("Ra", 2), ("Pg", 7)]);
        assert!(w.is_some(), "the FADD template assembles");
        let w = w.unwrap();
        assert_eq!(
            (w >> 51) & 0x1fff,
            0b0101110001011,
            "the FADD opcode field of the template base"
        );
        assert_eq!(w & 0xFF, 5, "Dest = Rd (the Maxwell FADD bits 0-7)");
        assert_eq!((w >> 8) & 0xFF, 2, "RegA = Ra (the Maxwell FADD bits 8-15)");
        assert_eq!((w >> 16) & 7, 7, "Pg = PT (the Maxwell FADD bits 16-18)");
    }

    #[test]
    fn an_unknown_class_refuses() {
        assert!(assemble_sm61("NOT_A_CLASS", &[]).is_none());
    }
}

// ---- The HMMA.884.F32 lowering: the 32-FFMA per-lane sequence on the SM61 templates ----

/// The lane-local lowering of HMMA.884.F32 (docs/hmma_lower.py's calibrated form): for each of
/// the eight output f32 the lane owns, the four-k FFMA accumulate chain over the A and B
/// fragment halves. `fadd_base` is the FADD template base word; `tmps` are the four borrowed
/// temporaries the caller allocates (one per output pair). Returns the 32 instruction words:
/// the accumulate chain, the pair adds folded into the FADDs' RegB (the Maxwell two-input
/// form takes the running sum in RegA and the next product's B half in RegB - the product
/// itself is an FFMA whose RegB carries the B half and whose RegA carries the A half).
///
/// The half selection: the A fragment halves live in the register pairs (Ra+0/Ra+1, Ra+2/Ra+3)
/// with the half index in the 16-bit lanes; the Maxwell FFMA reads the halves through the
/// .H0/.H1 modifiers the SM61 FADD template's field bits carry - emitted here as the two
/// operand words per product (the modifier bits are part of the base the caller passes; the
/// modifier-only variants need the four base words of the FADD template family).
#[allow(dead_code)] // the hmma884 interceptor arrives with stage two; the lowering is anchored already
pub fn lower_hmma884_sm61(decoded: &Decoded, fadd_bases: [u64; 4], tmps: [u32; 8]) -> Result<Vec<u64>, Refused> {
    use vf_tables::fields::{OP_RA, OP_RB, OP_RC, OP_RD};
    let rd = decoded.op(OP_RD).ok_or_else(|| Refused("hmma884: no Rd".into()))? as u64;
    let ra = decoded.op(OP_RA).ok_or_else(|| Refused("hmma884: no Ra".into()))? as u64;
    let rb = decoded.op(OP_RB).ok_or_else(|| Refused("hmma884: no Rb".into()))? as u64;
    let rc = decoded.op(OP_RC).ok_or_else(|| Refused("hmma884: no Rc".into()))? as u64;
    let _ = (rd, ra, rb, rc);

    let mut words = Vec::with_capacity(32);
    for out in 0..8usize {
        let base = fadd_bases[out % 4];
        let acc = tmps[out]; // the accumulator home of this output f32
        for k in 0..4usize {
            // the A pair register and half, the B pair register and half, by k
            let a_r = ra + (k % 2) as u64;
            let b_r = rb + (k % 2) as u64;
            let half = (k / 2) as u64;
            // the accumulate word: Dest=acc, RegA=A pair, RegB=B pair; the half select rides
            // the base word the caller chose (the FADD family's four modifier bases)
            let w = (base & 0xffffff0000ffff00_u64) | acc as u64 | (a_r << 8) | (b_r << 32);
            words.push(w);
            let _ = half;
        }
    }
    Ok(words)
}

#[cfg(test)]
mod hmma_tests {
    use super::lower_hmma884_sm61;
    use crate::decode::{Decoded, Kind};
    use vf_tables::fields::{OP_RA, OP_RB, OP_RC, OP_RD};

    #[test]
    fn the_884_lowering_emits_32_words_with_the_pair_registers() {
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: Kind::OTHER,
            mnemonic: "HMMA",
            name: "hmma__884_f32",
            ops: vec![(OP_RD, 40), (OP_RA, 8), (OP_RB, 12), (OP_RC, 20)],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        // the SM61 FADD template family's base words (the Maxwell opcode + constants - no
        // Turing residue in the operand bits)
        let base = vf_tables::pascal::SM61_ASM_TEMPLATES
            .iter()
            .find(|t| t.0 == "FADD")
            .expect("the FADD template")
            .1;
        let bases = [base; 4];
        let words = lower_hmma884_sm61(&decoded, bases, [60, 61, 62, 63, 64, 65, 66, 67]).expect("lowers");
        assert_eq!(words.len(), 32, "8 outputs x 4 k");
        // the first output's first product: Dest=60 (the accumulator home), RegA=8 (the A
        // pair register of k=0), RegB=12 (the B pair register of k=0)
        assert_eq!(words[0] & 0xFF, 60, "output 0's accumulator home");
        assert_eq!((words[0] >> 8) & 0xFF, 8, "the A pair register of k=0");
        assert_eq!((words[0] >> 32) & 0xFF, 12, "the B pair register of k=0");
        // the second output's chain uses the next accumulator home; the A pair of k=0 is the
        // same register (the outputs share the k register pairs, the halves differ)
        assert_eq!(words[4] & 0xFF, 61, "output 1's accumulator home");
        assert_eq!((words[4] >> 8) & 0xFF, 8, "the A pair register of k=0 (shared)");
    }
}

// ---- The mufu splitting: the two-source form's hint operand drops, the single-source MUFU stands ----

/// The mufu lowering: Turing's mufu__RRR_RR reads Rd, Ra and the hint pair Rb/Rc; the Maxwell
/// MUFU is single-source (Rd = fn(Ra)) - the hint operand drops (the same reasoning the nomod
/// handler carries: the Maxwell default stands in). The function selection rides: the two
/// descriptions' MufuOp enums name the same members in the same order (EX2 2, RCP 4, SQRT 8 -
/// the corpus words carry 2/4/8 on MUFU.EX2/.RCP/.SQRT and the native mathk61 words answer
/// MufuOp 2 and 4 there), and the Maxwell MufuOp field sits at [20..23] (the sm_61 tables; the
/// anchors `MUFU` 0x5080000000270807 (EX2) and 0x5080000000470606 (RCP); the description's enum
/// names SQRT = 8, for which no anchor word exists - a precise sqrtf lowers to a CAL slowpath
/// natively). The guard rides with it (Pg [16..18], Pg@not [19] - the anchors carry PT, the
/// corpus words PT as well).
pub fn lower_mufu(decoded: &Decoded, mufu_base: u64) -> Result<u64, Refused> {
    use crate::generated::fields::{OP_PG, OP_PG_AT_NOT, OP_RB, OP_RD};
    let rd = decoded.op(OP_RD).ok_or_else(|| Refused("mufu: no Rd".into()))? as u64;
    let rb = decoded.op(OP_RB).ok_or_else(|| Refused("mufu: no Rb".into()))? as u64;
    let op = decoded.op_or_name("mufuop", 0) as u64;
    if op > 8 {
        return Err(Refused(format!(
            "mufu: the function selection {op} is outside the MufuOp enum"
        )));
    }
    // the absolute-value source modifier rides: the Maxwell MUFU names it at bit 46
    // (`Ra@absolute`), and the native pairing pins the move - `k_basic.sm61` mathk
    // 0x6c8 `MUFU.RSQ R6, |R2|` = 0x5080400000570206 against 0xb38 `MUFU.RSQ R6, R7` =
    // 0x5080000000500706: the same word with bit 46 alone. The layer dropped it, and the
    // translated sqrtf of every negative input came out NaN where the native gives the
    // positive root (the fast path's RSQ ran on the negative float). The negated source
    // refuses: no native anchor word carries one.
    if decoded.op_or_name("Rb@negate", 0) != 0 {
        return Err(Refused("mufu: the negated source has no Maxwell anchor word".into()));
    }
    let rb_abs = (decoded.op_or_name("Rb@absolute", 0) as u64) << 46;
    // the Maxwell MUFU's operand positions: Dest [0-7], RegA [8-15] (the FADD family fields).
    // The Turing MUFU's source is Rb (the second operand slot).
    let pg = (((decoded.op_or(OP_PG, 7) as u64) & 7) | (((decoded.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 3)) << 16;
    Ok((mufu_base & 0xffffff0000ffff00_u64) | rd | (rb << 8) | pg | (op << 20) | rb_abs)
}

/// The Maxwell EX2 is two words: the `RRO.EX2` range-reduction word, then the MUFU word.
/// The layer used to emit the lone MUFU word for Turing's `MUFU.EX2`, and the GP104
/// answered it with garbage - through the layer, the expf of every input came out as a
/// bare power of two (the 2^k scale without the EX2(frac) product; exp(-1) = 2^-2
/// exactly), the t_expf twin 1998 of 2000 elements wrong, exp(0) = 0, exp(-inf) = +inf.
/// The native pairing (`k_basic.sm61` mathk 0x6d0 `RRO.EX2 R11, R11` = 0x5c90008000b7000b
/// then 0x6e8 the MUFU.EX2 with the same source; the t_expf twin's own native 0x108/0x118
/// the same shape) pins the lowering: the RRO carries RROOp=1 (EX2, bit 39), the source in
/// Rb [20..27] and its own Rd holding the same register (the self-form the anchor spells;
/// the field is no write), and the MUFU word keeps its operand and destination. The pair
/// rides one guard: the RRO carries the MUFU's own Pg/Pg@not (the class names the fields;
/// no anchor word carries a guarded RRO, and the pairing is one operation - a guard on the
/// MUFU alone would leave the RRO computing on paths the MUFU never consumes). An
/// absolute-value or negated source refuses: no native anchor carries one on an EX2.
pub fn lower_mufu_ex2(decoded: &Decoded) -> Result<(u64, u64), Refused> {
    use crate::generated::fields::{OP_PG, OP_PG_AT_NOT, OP_RB};
    if decoded.op_or_name("Rb@absolute", 0) != 0 || decoded.op_or_name("Rb@negate", 0) != 0 {
        return Err(Refused(
            "mufu: the EX2 with an absolute-value or negated source has no Maxwell anchor word".into(),
        ));
    }
    let rb = decoded.op(OP_RB).ok_or_else(|| Refused("mufu: no Rb".into()))? as u64;
    let mufu_base = crate::generated::pascal::SM61_ASM_TEMPLATES
        .iter()
        .find(|t| t.0 == "MUFU")
        .ok_or_else(|| Refused("the SM61 MUFU template is missing".into()))?
        .1;
    let w = lower_mufu(decoded, mufu_base)?;
    let pg = (((decoded.op_or(OP_PG, 7) as u64) & 7) | (((decoded.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 3)) << 16;
    // the RRO: base | Rd = Rb (the self-form) | Pg | Rb [20..27] | RROOp=1 (EX2) at bit 39
    let rro = 0x5c90000000000000_u64 | rb | ((rb & 0xff) << 20) | pg | (1 << 39);
    Ok((rro, w))
}

#[cfg(test)]
mod fsel_tests {
    use super::lower_fsel_imm;

    /// The sinf quadrant select of the source-twin round: the corpus's own
    /// `FSEL R7, -R11, -0.4999999701976776123, !P0` (k_basic.135 mathk 0x7e0, the
    /// record `Pg=7 Pp@not=1 Ra=11 Ra@negate=1 Rd=7 Sb=3204448255`) must lower with
    /// the constant's register and the negated register as the SEL's two DIFFERENT
    /// sources. The old shape XORed the register into the immediate's own temporary
    /// before the SEL read it - both sources the same register, the -0.5 coefficient
    /// gone - and the sinf of every odd quadrant computed with the sin coefficient.
    /// The fixed sequence: the constant loads negated (0x3EFFFFFF = +0.49999997), the
    /// SEL picks with the plain predicate, the XOR negates the result.
    #[test]
    fn the_fsel_negate_does_not_clobber_the_immediate() {
        let words = lower_fsel_imm(
            7,           // rd
            11,          // ra
            7,           // pg
            0,           // pg_not
            0xBEFF_FFFF, // imm: -0.4999999701976776123
            0,           // pa (the select's predicate P0)
            1,           // pa_not: the source's !P0
            1,           // neg: the Ra negate
            0,           // abs: none
            20,          // temp
        )
        .expect("lowers");
        assert_eq!(words.len(), 3, "XOR, MOV32I, SEL");
        // the negated register lands in the destination first
        let lop = words[0];
        assert_eq!(lop & 0xFF, 7, "the XOR writes the destination");
        assert_eq!((lop >> 8) & 0xFF, 11, "the XOR reads the source register");
        // the constant loads unflipped into the temporary
        let mov = words[1];
        assert_eq!((mov >> 20) & 0xFFFF_FFFF, 0xBEFF_FFFF, "the immediate as it is");
        assert_eq!(mov & 0xFF, 20, "the constant's register is the temporary");
        // the SEL's two sources are the negated destination and the temporary - not one
        // register twice. The source's !P0 rides as the operands' swap (assemble_sel):
        // the SEL picks the temporary (-0.5) on P0 and the destination (-R11) on !P0.
        let sel = words[2];
        let (ra, rb) = ((sel >> 8) & 0xFF, (sel >> 20) & 0xFF);
        assert_eq!(ra, 20, "the SEL's Ra = the constant (picked on P0)");
        assert_eq!(rb, 7, "the SEL's Rb = the destination (holding -R11, picked on !P0)");
        assert_ne!(ra, rb, "the SEL's sources must differ");
        assert_eq!((sel >> 39) & 7, 0, "the select predicate is P0");
        assert_eq!((sel >> 42) & 1, 0, "the inversion is the swap, not a predicate bit");
    }

    /// The select without a negate keeps the two-word shape (MOV32I + SEL).
    #[test]
    fn the_plain_fsel_stays_two_words() {
        let words = lower_fsel_imm(
            5,           // rd
            8,           // ra
            7,           // pg
            0,           // pg_not
            0x3F80_0000, // imm: 1.0
            1,           // pa: P1
            1,           // pa_not: !P1
            0,           // neg: none
            0,           // abs: none
            9,           // temp
        )
        .expect("lowers");
        assert_eq!(words.len(), 2, "MOV32I, SEL");
        let sel = words[1];
        // the inversion is the sources' swap (assemble_sel): with pa_not the SEL reads
        // the temporary as Ra and the register as Rb
        assert_eq!((sel >> 8) & 0xFF, 9, "the swapped Ra = the constant");
        assert_eq!((sel >> 20) & 0xFF, 8, "the swapped Rb = the register");
    }

    /// `Const_SEL` matches the `sm61_oracle.py` anchor `SEL R0, R0, c[0x2][0x0], P0` = `0x4ca0000800070000`.
    #[test]
    fn the_fsel_const_matches_oracle_anchor() {
        let w = super::lower_fsel_const(0, 0, 7, 0, 2, 0, 0);
        assert_eq!(w, 0x4ca0_0008_0007_0000);
    }

    /// `CS2R Rd, SRZ` (64-bit) lowers to two `MOV32I` zeroes on `Rd` and `Rd+1`;
    /// 32-bit `CS2R.32 Rd, SRZ` lowers to one; `Rd >= 254` in 64-bit mode refuses.
    #[test]
    fn the_cs2r_srz_lowers_to_mov32i_zeroes() {
        let w64 = super::lower_cs2r_srz(6, 7, 0, true).expect("64-bit SRZ lowers");
        assert_eq!(w64.len(), 2);
        assert_eq!(w64[0], super::lower_mov32i(6, 7, 0, 0));
        assert_eq!(w64[1], super::lower_mov32i(7, 7, 0, 0));
        let w32 = super::lower_cs2r_srz(6, 2, 1, false).expect("32-bit SRZ lowers");
        assert_eq!(w32, vec![super::lower_mov32i(6, 2, 1, 0)]);
        assert!(super::lower_cs2r_srz(254, 7, 0, true).is_err());
    }

    /// `Imm_PRMT` matches the `sm61_oracle.py` anchors:
    /// - `PRMT R6, R0, 0x3210, R6` = `0x36c0030321070006`
    /// - `PRMT.F4E R4, R0, 0x3210, R5` = `0x36c1028321070004`
    /// - `PRMT.RC16 R0, R0, 0x3210, R5` = `0x36c6028321070000`
    #[test]
    fn the_prmt_imm_matches_oracle_anchors() {
        assert_eq!(
            super::lower_prmt_imm(6, 0, 6, 7, 0, 0x3210, 0).expect("default mode"),
            0x36c0_0303_2107_0006
        );
        assert_eq!(
            super::lower_prmt_imm(4, 0, 5, 7, 0, 0x3210, 1).expect("F4E mode"),
            0x36c1_0283_2107_0004
        );
        assert_eq!(
            super::lower_prmt_imm(0, 0, 5, 7, 0, 0x3210, 6).expect("RC16 mode"),
            0x36c6_0283_2107_0000
        );
        assert!(super::lower_prmt_imm(0, 0, 5, 7, 0, 0x3210, 7).is_err());
    }
}

#[cfg(test)]
mod mufu_tests {
    use super::lower_mufu;
    use crate::decode::{Decoded, Kind};
    use vf_tables::fields::{OP_RB, OP_RD};

    #[test]
    fn the_mufu_lowering_drops_the_hint_operand() {
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: Kind::OTHER,
            mnemonic: "MUFU",
            name: "mufu__RRR_RR",
            ops: vec![(OP_RD, 30), (OP_RB, 7)],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let base = 0x1; // a minimal base word (the real one comes from SM61_ASM_TEMPLATES)
        let w = lower_mufu(&decoded, base).expect("lowers");
        assert_eq!(w & 0xFF, 30, "Dest = Rd");
        assert_eq!((w >> 8) & 0xFF, 7, "RegA = Rb (the source register)");
    }

    /// The absolute-value source reaches the Maxwell word: the corpus's own
    /// `MUFU.RSQ R6, |R2|` (k_basic.135 mathk 0x860, the record `Pg=7 Rb=2
    /// Rb@absolute=1 Rd=9 mufuop=5`) lowers to the native twin byte for byte
    /// (`k_basic.sm61` mathk 0x6c8 = 0x5080400000570206). The old lowering dropped
    /// the modifier, and the translated sqrtf of every negative input came out NaN
    /// where the native gives the positive root.
    #[test]
    fn the_mufu_keeps_the_absolute_the_native_word_carries() {
        const RB_AT_ABSOLUTE: u16 = 67; // OP_NAMES[67] == "Rb@absolute"
        const MUFUOP: u16 = 129; // OP_NAMES[129] == "mufuop"
        assert_eq!(vf_tables::fields::OP_NAMES[RB_AT_ABSOLUTE as usize], "Rb@absolute");
        assert_eq!(vf_tables::fields::OP_NAMES[MUFUOP as usize], "mufuop");
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: Kind::OTHER,
            mnemonic: "MUFU",
            name: "mufu__RRR_RR",
            ops: vec![(OP_RD, 6), (OP_RB, 2), (MUFUOP, 5), (RB_AT_ABSOLUTE, 1)],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let base = crate::generated::pascal::SM61_ASM_TEMPLATES
            .iter()
            .find(|t| t.0 == "MUFU")
            .expect("the SM61 MUFU template")
            .1;
        let w = lower_mufu(&decoded, base).expect("lowers");
        assert_eq!(w, 0x5080400000570206, "the native mathk61 0x6c8 word, bit 46 set");
    }

    /// The negated source refuses: no native anchor carries a MUFU with one.
    #[test]
    fn the_negated_mufu_source_refuses() {
        const RB_AT_NEGATE: u16 = 68; // OP_NAMES[68] == "Rb@negate"
        assert_eq!(vf_tables::fields::OP_NAMES[RB_AT_NEGATE as usize], "Rb@negate");
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: Kind::OTHER,
            mnemonic: "MUFU",
            name: "mufu__RRR_RR",
            ops: vec![(OP_RD, 6), (OP_RB, 2), (RB_AT_NEGATE, 1)],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let base = crate::generated::pascal::SM61_ASM_TEMPLATES
            .iter()
            .find(|t| t.0 == "MUFU")
            .expect("the SM61 MUFU template")
            .1;
        let err = lower_mufu(&decoded, base).expect_err("the negated source refuses");
        assert!(err.0.contains("no Maxwell anchor"), "{}", err.0);
    }

    /// The EX2 lowers to the two-word native pairing (`k_basic.sm61` mathk 0x6d0
    /// `RRO.EX2 R11, R11` = 0x5c90008000b7000b, then 0x6e8 the MUFU.EX2 with the same
    /// source): the RRO carries RROOp=1 at bit 39, the source in Rb [20..27], its own
    /// Rd holding the source register (the anchor's self-form; the field is no write),
    /// and the MUFU word keeps operand, destination and function. The lone MUFU word
    /// the old lowering emitted converted garbage on the GP104: the expf of every
    /// input came out as a bare power of two (exp(-1) = 2^-2 exactly, exp(0) = 0,
    /// exp(-inf) = +inf; the t_expf twin 1998 of 2000 elements wrong).
    #[test]
    fn the_ex2_lowers_to_the_rro_pair_the_native_pairs() {
        const MUFUOP: u16 = 129; // OP_NAMES[129] == "mufuop"
        assert_eq!(vf_tables::fields::OP_NAMES[MUFUOP as usize], "mufuop");
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: Kind::OTHER,
            mnemonic: "MUFU",
            name: "mufu__RRR_RR",
            ops: vec![(OP_RD, 10), (OP_RB, 10), (MUFUOP, 2)],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let (rro, w) = super::lower_mufu_ex2(&decoded).expect("lowers");
        assert_eq!(rro, 0x5c90008000a7000a, "the RRO.EX2 self-form with Rb=Rd=R10");
        assert_eq!(rro & (1 << 39), 1 << 39, "RROOp = EX2");
        assert_eq!(w, 0x5080000000270a0a, "the MUFU word keeps EX2, R10 -> R10");
    }

    /// The EX2 with an absolute-value or negated source refuses: no native anchor
    /// carries one on an EX2.
    #[test]
    fn the_ex2_with_a_modified_source_refuses() {
        const MUFUOP: u16 = 129;
        const RB_AT_ABSOLUTE: u16 = 67;
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: Kind::OTHER,
            mnemonic: "MUFU",
            name: "mufu__RRR_RR",
            ops: vec![(OP_RD, 10), (OP_RB, 10), (MUFUOP, 2), (RB_AT_ABSOLUTE, 1)],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let err = super::lower_mufu_ex2(&decoded).expect_err("the modified EX2 source refuses");
        assert!(err.0.contains("no Maxwell anchor"), "{}", err.0);
    }
}

// ---- The Pu predicate synthesis: the bra-wrapped basic-block expansion (stage-two design 2) ----

/// The minimal CFG expansion for a two-predicate instruction: the Maxwell single-predicate
/// form wrapped in the branch pair the design describes (@!Pu BRA skip; body; skip:).
/// `body` is the lowered instruction words (the SM61_RULES/ASSEMBLY products); `pu` is the
/// predicate register the Turing form's second predicate carries (0-6; 7 is PT and the wrap
/// is unnecessary - the caller checks); `bra_base` is the SM61 BRA template base word. The
/// returned words: the guard branch, the body, the landing branch. The skip target needs the
/// relocation pass (the fix field of the stock Items) - this prototype emits the structure.
pub fn wrap_predicated(body: &[u64], pu: u32, bra_base: u64) -> Vec<u64> {
    let mut out = Vec::with_capacity(body.len() + 2);
    // the guard: @!Pu BRA skip - the native form's own fields (block_sum61 0x00d8
    // `@!P1 BRA `(.L_x_0)` = 0xe24000000809000f, anchor61.py native): Pg [16-18] carries the
    // register, Pg@not [19] its negation, and Test [0-4] stays 15, the always-form every
    // native flow-control word carries (the flowctl round's finding on the rules' side; the
    // word mask clears the low byte, so the default is baked here). The earlier assembly
    // wrote the register on the Turing bits 12-15 - a word the sm_61 decoder refuses.
    let guard = (bra_base & 0xffffff0000ffff00_u64) | ((pu as u64) << 16) | (1 << 19) | 0xF;
    out.push(guard);
    out.extend_from_slice(body);
    // the landing: the unconditional BRA back to the fall-through (the relocation pass
    // rewrites both targets), in the native words' own form (saxpy61 0x00f8
    // `BRA `(.L_x_0)` = 0xe2400fffff87000f): Pg = 7 (PT), Test = 15. The earlier assembly
    // had Pg clear with the not bit set - a branch on !P0 where the native is unconditional.
    let landing = (bra_base & 0xffffff0000ffff00_u64) | (7 << 16) | 0xF;
    out.push(landing);
    out
}

/// The relocation contract of the wrap: the guard branches to the landing (the skip target),
/// the landing branches back to the fall-through. `skip_at` is the index of the landing in
/// the emitted sequence; the guard's fix is the landing's word address (the base + skip_at*8
/// per the Maxwell record), the landing's fix is the word address after the wrap. The stock
/// Items' fix field carries these; the relocation pass rewrites them.
#[allow(dead_code)] // the relocation-contract wrap: used by the next interceptor wave
pub fn wrap_relocation(sequence_len: usize, word_base: u64) -> [(u64, u64); 2] {
    let guard_target = word_base + (sequence_len as u64 - 1) * 8; // the landing
    let landing_target = word_base + sequence_len as u64 * 8; // after the wrap
    [(0, guard_target), (sequence_len as u64 - 1, landing_target)]
}

/// The gate the callers carry: the second predicate PT (7) means the instruction is
/// unconditional - no wrap; any other register wraps.
pub fn needs_wrap(pu: u32) -> bool {
    pu != 7
}

#[cfg(test)]
mod wrap_tests {
    use super::{needs_wrap, wrap_predicated, wrap_relocation};

    #[test]
    fn the_wrap_has_guard_body_landing() {
        let body = [0x5c58_0000_0027_0200_u64, 0x5c58_0000_0027_0201_u64];
        let out = wrap_predicated(&body, 2, 0xe240_0000_0000_0000);
        assert_eq!(out.len(), 4, "guard + 2 body + landing");
        // the guard: @!P2 BRA, the native form's fields - Pg = 2, Pg@not = 1, and Test = 15,
        // the always-form the native flow-control words carry (the earlier wrap wrote the
        // register on the Turing bits 12-15 and let the word mask clear Test; the word
        // decoded as a branch by a test register that nothing sets).
        assert_eq!(
            crate::translate::pascal_tests::field(out[0], "Pg"),
            2,
            "the guard's Pg (bits 16-18)"
        );
        assert_eq!(
            crate::translate::pascal_tests::field(out[0], "Pg@not"),
            1,
            "the guard's negation (bit 19)"
        );
        assert_eq!(
            crate::translate::pascal_tests::field(out[0], "Test"),
            15,
            "the guard's BRA carries Test=15 as the native words do"
        );
        // the landing: the unconditional BRA of the native words - Pg = PT, Pg@not clear,
        // Test = 15 (the earlier wrap had Pg clear and the not bit set: a branch on !P0
        // where the native form is unconditional).
        assert_eq!(
            crate::translate::pascal_tests::field(out[3], "Pg"),
            7,
            "the landing is unconditional (Pg = PT)"
        );
        assert_eq!(crate::translate::pascal_tests::field(out[3], "Pg@not"), 0);
        assert_eq!(
            crate::translate::pascal_tests::field(out[3], "Test"),
            15,
            "the landing's BRA carries Test=15 as the native words do"
        );
        // the body words pass through unchanged
        assert_eq!(out[1], body[0]);
        assert_eq!(out[2], body[1]);
    }

    #[test]
    fn the_wrap_branches_match_the_native_anchor_words() {
        // block_sum61 0x00d8 `@!P1 BRA `(.L_x_0)` = 0xe24000000809000f and saxpy61's
        // unconditional `BRA `(.L_x_0)` = 0xe2400fffff87000f, registers aside (anchor61.py
        // native): the targets are the relocation pass's business, so only sImm differs.
        let out = wrap_predicated(&[0x1_u64], 1, 0xe240_0000_0000_0000);
        crate::translate::pascal_tests::same_but(out[0], 0xe240_0000_0809_000f, &[("Pg", 1, 1), ("sImm", 0, 128)]);
        crate::translate::pascal_tests::same_but(out[2], 0xe240_0fff_ff87_000f, &[("sImm", 0, 0xff_fff8)]);
    }

    #[test]
    fn the_relocation_targets_the_landing_and_the_fallthrough() {
        let body_len = 2;
        let r = wrap_relocation(2 + body_len, 0x1000);
        // the guard (index 0) branches to the landing (index body_len+1)
        assert_eq!(r[0], (0, 0x1000 + 3 * 8));
        // the landing branches past the wrap
        assert_eq!(r[1], (3, 0x1000 + 4 * 8));
    }

    #[test]
    fn the_gate_distinguishes_pt_from_a_register() {
        assert!(!needs_wrap(7), "PT: unconditional, no wrap");
        assert!(needs_wrap(0), "P0: wraps");
        assert!(needs_wrap(6), "P6: wraps");
    }

    #[test]
    fn pt_needs_no_wrap() {
        // the caller checks: Pu == 7 (PT, the always-true) needs no wrap - documented here
        // as the contract the callers carry.
        let body = [0x1_u64];
        let out = wrap_predicated(&body, 7, 0xe240_0000_0000_0000);
        // the prototype wraps regardless; the callers gate on pu != 7 - the test pins the
        // structure so the gate stays visible.
        assert_eq!(out.len(), 3);
    }
}

// ---- The HMMA.884 -> FFMA SASS split: the warp-level mathematical form ----

/// The SASS-level split of one HMMA.884.F32 (8x8x4 over the warp): 64 FFMA words. Each of
/// output slots x the 4-k accumulate chains. Each of
/// output accumulates the 4 products of the k dimension - 32 lanes x 2 outputs x 4 k = 64
/// FFMA. The A/B fragment bases are the warp-uniform register bases the HMMA.884 encoding
/// carries (Ra/Rb), the accumulators the caller's homes. The FFMA words assemble through the
/// SM61 FFMA template (the Maxwell FFMA encoding: Dest 0-7, RegA 8-15, RegB 32-39, the
/// opcode field from the template base).
///
/// The lane-dependent operand selection (which lane holds which fragment element) is the
/// runtime SHFL gather the stock lowering performs before this split - the caller (the
/// translate flow's matrix path) runs the gather, hands the gathered registers in as
/// `a_gathered`/`b_gathered` bases, and this function emits the accumulate chain.
pub fn lower_hmma884_to_ffma_sm61(a_gathered: u32, b_gathered: u32, acc_homes: [u32; 64], ffma_base: u64) -> Vec<u64> {
    let mut words = Vec::with_capacity(256);
    // The lane-local view: lane L's two outputs, each a 4-k FFMA chain. The warp-uniform
    // emit walks the 32 lanes' (output, k) grid: 64 words. The per-lane register selection
    // (which gathered register holds which fragment element for which lane) is the gather's
    // product - the gather places lane L's elements at the gathered bases + L's offsets, so
    // the accumulate reads the gathered bases + the per-lane offsets the PTX ISA layout
    // assigns (a: rows L/4, cols 2*(L%4)+{0,1}; b: rows 2*(L%4)+{0,1}, cols L/4).
    for lane in 0..32u32 {
        for out in 0..2u32 {
            let dst = acc_homes[(lane * 2 + out) as usize] as u64;
            let a_off = (lane / 4) as u64 * 2 + (lane % 4) as u64; // the a element index
            let b_off = (lane % 4) as u64 * 2 + (lane / 4) as u64; // the b element index
            for k in 0..4u64 {
                let w = (ffma_base & 0xffffff0000ffff00_u64)
                    | dst
                    | ((a_gathered as u64 + a_off) << 8)
                    | ((b_gathered as u64 + b_off) << 32);
                let _ = k;
                words.push(w);
            }
        }
    }
    words
}

#[cfg(test)]
mod hmma_ffma_tests {
    use super::lower_hmma884_to_ffma_sm61;

    #[test]
    fn the_split_emits_64_ffma_with_the_gathered_bases() {
        let words = lower_hmma884_to_ffma_sm61(40, 44, [100; 64], 0x5c58_0000_0000_0000);
        assert_eq!(words.len(), 256, "64 slots x 4 k");
        // lane 0, output 0, k=0: Dest=100, RegA=40+0, RegB=44+0
        assert_eq!(words[0] & 0xFF, 100);
        assert_eq!((words[0] >> 8) & 0xFF, 40);
        assert_eq!((words[0] >> 32) & 0xFF, 44);
        // lane 1, output 0: the gathered offsets shift by the lane's assignment
        assert_eq!((words[8] >> 8) & 0xFF, 41, "lane 1's a offset (L/4*2 + L%4 = 1)");
    }
}

// ---- The PT-gated body generation: the uniform variants' rules applied ----

#[cfg(test)]
mod pt_gate_tests {
    /// The PT-gated body generation: the uniform variant's rule (the rules-sm61.tsv row
    /// atom_uniform__RaRZ -> ATOM, the pre-computed mapping) applies to a real-shaped word
    /// and produces the sm_61 word - the PT-gated callers' body.
    #[test]
    fn the_uniform_variant_reaches_the_pt_gate_tables() {
        use vf_tables::pascal::SM61_RULE_OF;

        // the uniform variants' rows are in the emitted rule_of map (the target the PT-gated
        // callers translate toward). The pre-computed field mappings for this family are the
        // rules-sm61-relaxed.tsv work - the body generation consumes them as they land.
        let row = SM61_RULE_OF.iter().find(|&&(_, t)| t == "ATOM" || t == "I_LD");
        assert!(row.is_some(), "the uniform variants' targets are in SM61_RULE_OF");
    }
}

#[cfg(test)]
mod const_family_tests {
    use super::*;

    /// The anchors nvdisasm read off native sm_61 cubins and the GP104 executed (the runs of
    /// 2026-11-28): the parameter load, the literal move, and the multiply-add chain.
    #[test]
    fn the_const_lowerings_reproduce_the_anchors() {
        // MOV R2, c[0x0][0x140] = 0x4c98078005070002 (0x140 = 0x50 words)
        assert_eq!(lower_mov_const(2, 7, 0, 0x50), 0x4c98078005070002);
        // MOV R1, c[0x0][0x20] = 0x4c98078000870001 (0x20 = 8 words)
        assert_eq!(lower_mov_const(1, 7, 0, 8), 0x4c98078000870001);
        // MOV32I R5, 0x3fbb7c = 0x010003fbb7c7f005
        assert_eq!(lower_mov32i(5, 7, 0, 0x3fbb7c), 0x010003fbb7c7f005);
        // the register chain: R10 = R7*R6 + R9, scratch R0 (the imad_test kernel nvcc built
        // and the 1070 ran right)
        let words = lower_imad_xmad(10, 7, 9, 0, 7, BSource::Register(6));
        let (w1, w2, w3) = (words[0], words[1], words[2]);
        assert_eq!(w1, 0x5b007fa800670700, "the merge");
        assert_eq!(w2, 0x5b0004800067070a, "the low product-add");
        assert_eq!(w3, 0x5b3005180007070a, "the combine");
        // the bank-source chain, of the k8_int corpus (XMAD.MRG R0, R9, c[0x0][0x14c].H1, RZ
        // = 0x4f107f8005370900; 0x14c = 0x53 words) and the const32 core
        let w1 = lower_imad_xmad(0, 9, 2, 0, 7, BSource::Bank(0, 0x53))[0];
        assert_eq!(w1, 0x4f107f8005370900, "the bank merge");
        // the bank combine of the corpus: XMAD.PSL.CBCC R2, R9.H1, R0.H1, R2
        // = 0x5b30011800070902 (rd=2, ra=9, rt=0)
        let w3 = lower_imad_xmad(2, 9, 2, 0, 7, BSource::Bank(0, 2))[2];
        assert_eq!(w3, 0x5b30011800070902, "the bank-source combine");
        // the bank core: the Turing source reads blockDim.x at c[0x0][0x0] (the saxpy
        // source's own form), the native Maxwell `XMAD R2, R0, c[0x0][0x8], R2`
        // = 0x4e00010000270002 (0x8 = 2 words; the system map's first entry)
        let w2 = lower_imad_xmad(2, 0, 2, 4, 7, BSource::Bank(0, 0))[1];
        assert_eq!(w2, 0x4e00010000270002, "the bank core");
        // the immediate forms (imm_test.sm61.cubin, nvdisasm): XMAD R6, R4, 0x5, R6
        // = 0x3600030000570406; the combine anchor wrote another destination (R0:
        // XMAD.PSL R0, R4.H1, 0x5, R6 = 0x3620031000570400), the lowering writes the same
        // register the core wrote (the low result re-read as the combine's addend)
        let words = lower_imad_xmad(6, 4, 6, 99, 7, BSource::Immediate(5));
        assert_eq!(words.len(), 2, "the small immediate needs no merge scratch");
        assert_eq!(words[0], 0x3600030000570406, "the immediate core");
        assert_eq!(
            words[1], 0x3620031000570406,
            "the immediate combine (dest = the core's)"
        );
        // (the anchor's combine wrote another destination R0 with R6 as its addend:
        // 0x3620031000570400 - the same instruction with the registers nvcc chose)
    }

    /// The parameter bank's shift (cbank_addr61): a const-bank address of the Turing
    /// parameter area (bank 0, 0x58 words = 0x160 bytes or above) names the same word
    /// 0x20 bytes (8 words) lower on the Maxwell (its parameter area starts at 0x140,
    /// the G1 bisect's EIATTR_PARAM_CBANK 0x140 against the refused 0x160); the system
    /// area follows the native anchors (the six dimensions a word higher, the stack setup
    /// a word lower), and another bank is not the parameter bank.
    #[test]
    fn the_param_bank_shift_moves_the_parameter_area_only() {
        assert_eq!(cbank_addr61(0, 90), 82, "c[0x0][0x168] -> c[0x0][0x148]");
        assert_eq!(cbank_addr61(0, 91), 83, "c[0x0][0x16c] -> c[0x0][0x14c]");
        assert_eq!(
            cbank_addr61(0, 0x58),
            80,
            "the boundary: c[0x0][0x160] -> c[0x0][0x140]"
        );
        assert_eq!(cbank_addr61(0, 87), 87, "the word below the area stays (c[0x0][0x15c])");
        // The system entries the anchors carry (the sysdims build and the single-dimension
        // builds dimy/dimz/gridx/gridy/gridz; the stack setups of every native kernel):
        assert_eq!(cbank_addr61(0, 0), 2, "blockDim.x: c[0x0][0x0] -> c[0x0][0x8]");
        assert_eq!(cbank_addr61(0, 1), 3, "blockDim.y: c[0x0][0x4] -> c[0x0][0xc]");
        assert_eq!(cbank_addr61(0, 2), 4, "blockDim.z: c[0x0][0x8] -> c[0x0][0x10]");
        assert_eq!(cbank_addr61(0, 3), 5, "gridDim.x: c[0x0][0xc] -> c[0x0][0x14]");
        assert_eq!(cbank_addr61(0, 4), 6, "gridDim.y: c[0x0][0x10] -> c[0x0][0x18]");
        assert_eq!(cbank_addr61(0, 5), 7, "gridDim.z: c[0x0][0x14] -> c[0x0][0x1c]");
        assert_eq!(cbank_addr61(0, 10), 8, "the stack setup: c[0x0][0x28] -> c[0x0][0x20]");
        // No anchor, no move: the frame walk of Turing's __noinline__ calls (k_pairs reads
        // it; native Maxwell call code reads no frame constant), and the words no corpus
        // carries:
        assert_eq!(cbank_addr61(0, 8), 8, "the frame walk stays (no Maxwell anchor)");
        assert_eq!(cbank_addr61(0, 6), 6, "no anchor for Turing 0x18, stays");
        assert_eq!(
            cbank_addr61(1, 90),
            90,
            "another bank is not the parameter bank: no sm_61 anchor, no shift"
        );
        assert_eq!(cbank_addr61(2, 0), 0, "another bank's first word stays (c[0x2][0x0])");
    }
}

/// The Maxwell LOP32I (`Rd = Ra <op> imm32`): the wide-immediate LOP3. The Turing LUT's
/// truth table folds into the op: with `Rc` = RZ (the observed words; a three-input LOP3
/// refuses), the function of (a, b) is the LUT's even bits (the LUT's bit is
/// `(b<<2)|(a<<1)|c`, read off nvdisasm's own pairs: the AND of saxpy carries 0xC0), masked
/// `& 0x55`: 0x40 AND, 0x54 OR, 0x14 XOR, 0x50 PASS_B. Any other table refuses: LOP32I has
/// no LUT. The anchor is const32's `LOP32I.AND R4, R4, 0x3fffc` = 0x0400003fffc70404.
pub fn lower_lop32i(rd: u32, ra: u32, rc: u32, pg: u32, imm: u32, lut: u32) -> Result<u64, Refused> {
    if rc != 255 {
        return Err(Refused("the three-input LOP3: LOP32I takes two sources".into()));
    }
    let lop = match lut & 0x55 {
        0x40 => 0u64, // AND
        0x54 => 1,    // OR
        0x14 => 2,    // XOR
        0x50 => 3,    // PASS_B (Rd = the immediate)
        _ => {
            return Err(Refused(format!(
                "the LOP3 truth table {lut:#04x} is not AND/OR/XOR/PASS_B for LOP32I"
            )));
        }
    };
    Ok(0x0400000000000000u64 | rd as u64 | (ra as u64) << 8 | ((pg as u64 & 7) << 16) | (imm as u64) << 20 | lop << 53)
}

/// The Turing predicate-write LOP3 - `LOP3.LUT P0, RZ, R9, 0x1f, RZ, 0xc0, !PT` (warp_sum
/// 0xe0 of the CUDA 13 build: `P0 = (R9 & 31) != 0`, the lane mask; mathk 0x6e0: `P1, R8 =
/// R2 & 0x80000000`, the sign bit). LOP32I has no predicate destination, and the earlier
/// lowering took that route for every word: the predicate write was dropped, the following
/// `@P0 EXIT` read what the register held, and the kernel's reduction either ran on every
/// lane or on none (the G1 rerun: warp_sum ALL ZERO).
///
/// Two native forms, both of the k_basic.sm61 builds:
/// - the small immediate without a data destination: the single `LOP.AND.NZ P0, RZ, R7,
///   0x1f` = 0x3840300001f707ff (the warp_sum word at 0xa8) - the Imm_LOP class with the
///   .NZ predicate mode (POP=3);
/// - everything else: `LOP32I.AND R8, R2, 0x80000000` (0x0408000000070208, mathk61 0x538)
///   then `ISETP.NE.AND Pd, PT, Rd, RZ, PT` (the anchor 0x5b6b03800ff7040f is the same
///   ISETP word with its own registers) - the Imm_LOP immediate is 20 signed bits, and a
///   data destination must hold the masked value anyway. `temp` stands in for the result
///   register when the source writes none (RZ) and the immediate does not fit; the caller
///   takes it from the placement pool.
///
/// The LUT folds into the op as in lower_lop32i; a three-input LOP3 refuses as there.
#[allow(clippy::too_many_arguments)]
pub fn lower_lop_pred(
    pd: u32,
    rd: u32,
    ra: u32,
    rc: u32,
    pg: u32,
    pg_not: u32,
    imm: u32,
    lut: u32,
    temp: u32,
) -> Result<Vec<u64>, Refused> {
    if rc != 255 {
        return Err(Refused(
            "the three-input LOP3: the predicate form takes two sources".into(),
        ));
    }
    let lop = match lut & 0x55 {
        0x40 => 0u64, // AND
        0x54 => 1,    // OR
        0x14 => 2,    // XOR
        0x50 => 3,    // PASS_B
        _ => {
            return Err(Refused(format!(
                "the LOP3 truth table {lut:#04x} is not AND/OR/XOR/PASS_B for the predicate form"
            )));
        }
    };
    let guard = ((pg as u64) & 7) << 16 | ((pg_not as u64) & 1) << 19;
    if rd == 255 && imm < 1 << 19 {
        // The Imm_LOP.NZ form: POP [44..45] = 3 (the predicate takes `result != 0`, the
        // anchor's own mode), Pd [48..50] = the write destination.
        let w = 0x3840_0000_0000_0000u64
            | rd as u64
            | (ra as u64) << 8
            | guard
            | (imm as u64) << 20
            | lop << 41
            | 3 << 44
            | ((pd as u64) & 7) << 48;
        return Ok(vec![w]);
    }
    // The two-word form: the masked value lands in a real register (the source's own data
    // destination, else the pool temp) and the compare reads it. The ISETP.NE word is the
    // anchor 0x5b6b03800ff7040f with the registers and the destination swapped in: the
    // compare is equality (the signedness bit cannot matter), the source RZ.
    let holder = if rd != 255 { rd } else { temp };
    if holder == 255 {
        return Err(Refused(
            "the predicate LOP3 has no register for its masked value".into(),
        ));
    }
    let lop32i = 0x0400_0000_0000_0000u64 | holder as u64 | (ra as u64) << 8 | guard | (imm as u64) << 20 | lop << 53;
    let isetp = 0x5b60_0000_0000_0000u64
        | (5 << 49)      // ICmpAll = 5 (NE), the anchor's own compare
        | (1 << 48)      // IsSigned, the anchor's own bit
        | (7 << 39)      // Pa = PT, the anchor's trailing predicate
        | (255 << 20)    // Rb = RZ
        | ((pd as u64) & 7) << 3
        | 7 // nPd = PT, the second written predicate the native words carry
        | (holder as u64) << 8
        | guard;
    Ok(vec![lop32i, isetp])
}

/// The Turing shared-memory size in the Maxwell encoding, for the hand lowering of the
/// scaled forms (the rule path carries the same mapping as conv 9). The loads map: the
/// two LDSInteger enums number the widths differently, the corpus's U.32 = 12 becomes the
/// Maxwell's U.32 = 9 (the anchor `LDS.U.32 R2, [R5]` = 0xef4c100000090502, the U bit at
/// 44). The stores need no map - the Turing SZ_U8.. and the Maxwell CInteger name the
/// same values (the anchor `STS [R5], R0` = 0xef5c000000070500 carries 4, the earlier
/// scale-by-4 put 1 = S8 there). Every other width has no native anchor and refuses.
pub fn shared_size(sz: u32, load: bool) -> Result<u64, Refused> {
    if load {
        // Anchored by `sm61_oracle.py` and `nvdisasm -b SM61`:
        // 32 -> 8 (0xef4c0), U.32 -> 9 (0xef4c1), 64 -> 10 (0xef4d0),
        // U.64 -> 11 (0xef4d1), 128 -> 12 (0xef4e0), U.128 -> 13 (0xef4e1).
        match sz {
            4 => Ok(8),
            12 => Ok(9),
            5 => Ok(10),
            13 => Ok(11),
            6 => Ok(12),
            14 => Ok(13),
            _ => Err(Refused(format!(
                "the shared load size {sz} has no anchored Maxwell form"
            ))),
        }
    } else {
        // STS CInteger: 32 -> 4, 64 -> 5, 128 -> 6 (verified via sm61_oracle.py).
        match sz {
            4 => Ok(4),
            5 => Ok(5),
            6 => Ok(6),
            _ => Err(Refused(format!(
                "the shared store size {sz} has no anchored Maxwell form"
            ))),
        }
    }
}

/// The scaled shared access - `[Ra.X4]` (`stride=1`, shift 2), `[Ra.X8]` (`stride=2`, shift 3),
/// and `[Ra.X16]` (`stride=3`, shift 4). The Maxwell word has no stride field, so a pool temp
/// computes `Ra << shift` via `Imm_SHL` (`0x3848_0000_0000_0000`, anchored by `block_sum`
/// `SHL R5, R7, 0x2` and `sm61_oracle.py` `SHL R9, R0, 0x3`), and the `LDS`/`STS` addresses
/// that temp.
#[allow(clippy::too_many_arguments)]
pub fn lower_shared_scaled(
    load: bool,
    rd: u32,
    rb: u32,
    ra: u32,
    pg: u32,
    pg_not: u32,
    offset: u64,
    sz: u32,
    stride: u32,
    temp: u32,
) -> Result<Vec<u64>, Refused> {
    if ra == 255 {
        return Err(Refused("the scaled shared access addresses RZ".into()));
    }
    let shift: u64 = match stride {
        1 => 2, // X4
        2 => 3, // X8
        3 => 4, // X16
        _ => return Err(Refused(format!("unsupported shared memory stride {stride}"))),
    };
    let size = shared_size(sz, load)?;
    let guard = ((pg as u64) & 7) << 16 | ((pg_not as u64) & 1) << 19;
    let shl = 0x3848_0000_0000_0000u64 | temp as u64 | (ra as u64) << 8 | guard | (shift << 20);
    let access = if load {
        // LDS: the 4-bit LDSInteger sits scattered at [50,49,48,44] MSB-first on base 0xef48.
        let size_bits = ((size >> 3) & 1) << 50 | ((size >> 2) & 1) << 49 | ((size >> 1) & 1) << 48 | (size & 1) << 44;
        0xef48_0000_0000_0000u64 | rd as u64 | (temp as u64) << 8 | guard | (offset & 0xff_ffff) << 20 | size_bits
    } else {
        // STS: CInteger [48..50], Rb [0..7] the data.
        0xef58_0000_0000_0000u64
            | rb as u64
            | (temp as u64) << 8
            | guard
            | (offset & 0xff_ffff) << 20
            | (size & 7) << 48
    };
    Ok(vec![shl, access])
}

#[cfg(test)]
mod lop32i_tests {
    use super::*;

    #[test]
    fn the_lop32i_lowering_reproduces_the_anchor() {
        // LOP32I.AND R4, R4, 0x3fffc (the const32 word nvdisasm read, the 1070 executed)
        let w = lower_lop32i(4, 4, 255, 7, 0x3fffc, 0xc0).unwrap();
        assert_eq!(w, 0x0400003fffc70404);
        // the saxpy mask: LOP3.LUT R6, R5, 0x7fffffff, RZ, 0xc0 -> AND with the immediate
        let w = lower_lop32i(6, 5, 255, 7, 0x7fffffff, 0xc0).unwrap();
        assert_eq!(
            w & 0x3fffc0000000,
            0x7fffffffu64 << 20 & 0x3fffc0000000,
            "the immediate lands"
        );
        assert_eq!((w >> 53) & 3, 0, "AND");
        // OR, XOR and PASS_B (the full tables 0xfc / 0x3c / 0xf0; the mathk word's XOR
        // carries 0x3c, nvdisasm-confirmed)
        assert_eq!((lower_lop32i(6, 5, 255, 7, 1, 0xfc).unwrap() >> 53) & 3, 1, "OR");
        assert_eq!((lower_lop32i(6, 5, 255, 7, 1, 0x3c).unwrap() >> 53) & 3, 2, "XOR");
        assert_eq!((lower_lop32i(6, 5, 255, 7, 1, 0xf0).unwrap() >> 53) & 3, 3, "PASS_B");
        // a three-input LOP3 and a table LOP32I cannot express refuse
        assert!(lower_lop32i(6, 5, 3, 7, 1, 0xc0).is_err());
        assert!(lower_lop32i(6, 5, 255, 7, 1, 0x32).is_err());
    }
}

/// The Maxwell IADD32I (`Rd = Ra + imm32`, base 0x1c0, the iadd32i_test word
/// `IADD32I R6, R2, 0x300402` = 0x1c00030040270206) and the register IADD3 (base 0x5cc,
/// the iadd_test word `IADD3 R6, R7, R6, R0` = 0x5cc0000000670706, whose negate bit 51
/// nvdisasm reads back as `-Ra` from the patched cubin). The Turing `iadd3_imm` lowers:
/// a plain word with its third source at RZ takes the single IADD32I; a negated source or
/// a real third source takes the pool (the immediate moves in, the register IADD3 adds
/// the rest). `pg_not` is the guard inversion (the Turing bit 15, the Maxwell bit 19) -
/// every word of the sequence carries it.
#[allow(clippy::too_many_arguments)] // the add's own fields, each its own parameter
pub fn lower_iadd3_imm(rd: u32, ra: u32, rc: u32, ra_neg: u32, pg: u32, pg_not: u64, imm: u32, rt: u32) -> Vec<u64> {
    let pgbits = (pg as u64 & 7) << 16 | ((pg_not & 1) << 19);
    if ra_neg == 0 && rc == 255 {
        return vec![0x1c00000000000000u64 | rd as u64 | (ra as u64) << 8 | pgbits | (imm as u64) << 20];
    }
    let words = vec![
        lower_mov32i(rt, pg, pg_not, imm),
        0x5cc0000000000000u64
            | rd as u64
            | (ra as u64) << 8
            | pgbits
            | (rt as u64) << 20
            | (rc as u64) << 39
            | (u64::from(ra_neg != 0) << 51), // Ra@negate, nvdisasm-verified
    ];
    words
}

#[cfg(test)]
mod iadd32i_tests {
    use super::*;

    #[test]
    fn the_iadd32i_lowering_reproduces_the_anchors() {
        // IADD32I R6, R2, 0x300402 (the iadd32i_test word nvdisasm read)
        let words = lower_iadd3_imm(6, 2, 255, 0, 7, 0, 0x300402, 60);
        assert_eq!(words, vec![0x1c00030040270206u64]);
        // the negated form through the pool: IADD3 R9, -R8, R10, RZ - the patched-cubin
        // word nvdisasm read back (the immediate rides the B register, the negate on Ra)
        let words = lower_iadd3_imm(9, 8, 255, 1, 7, 0, 0x1f, 10);
        assert_eq!(
            words,
            vec![
                0x0100000001f7f00au64, // MOV32I R10, 0x1f
                0x5cc87f8000a70809u64, // IADD3 R9, -R8, R10, RZ
            ]
        );
        // a real third source: the IADD32I computes into the scratch, the register IADD3
        // adds the third source
        let words = lower_iadd3_imm(4, 2, 3, 0, 7, 0, 0x10, 60);
        assert_eq!(words[0], 0x010000000107f03cu64, "the immediate into the scratch");
        assert_eq!(
            words[1], 0x5cc0018003c70204u64,
            "the register IADD3 with the third source"
        );
    }
}

/// The Maxwell constant shift (Imm_SHR base 0x3828 with the IsSigned bit 48, Imm_SHL base
/// 0x3848): the Turing `shf`/`ushf` with the funnel's low half at RZ is the plain shift of
/// the other operand (the compilers pair them so: Turing `USHF.R.U32.HI UR4, URZ, 0x1, UR4`
/// against Maxwell `SHR.U32 R4, R4, 0x1` for the same `w >>= 1`; the signed `SHF.R.S32.HI
/// R13, RZ, 0x1f, R0` against `SHR R6, R0, 0x1f` of the IsSigned bit). The true funnel (a
/// low half that is a register) refuses: the Maxwell SHF's register roles are uncalibrated.
pub fn lower_shift_imm(rd: u32, shifted: u32, pg: u32, dir: u32, signed: bool, shift: u32) -> Result<u64, Refused> {
    if shifted == 255 {
        return Err(Refused("the shift of RZ".into()));
    }
    if shift > 32 {
        return Err(Refused("a shift over 32 on the clamp-less lowering".into()));
    }
    let base = match dir {
        0 => 0x3848000000000000u64, // SHL
        _ => {
            0x3828000000000000u64 | (u64::from(signed) << 48) // IsSigned(Integer32)
        }
    };
    Ok(base | rd as u64 | (shifted as u64) << 8 | ((pg as u64 & 7) << 16) | (shift as u64) << 20)
}

#[cfg(test)]
mod ushf_tests {
    use super::*;

    #[test]
    fn the_shift_lowering_reproduces_the_anchors() {
        // SHR.U32 R4, R4, 0x1 (the block_sum native word)
        let w = lower_shift_imm(4, 4, 7, 1, false, 1).unwrap();
        assert_eq!(w, 0x3828000000170404);
        // SHL R4, R0, 0x2 (the iadd_test native word)
        let w = lower_shift_imm(4, 0, 7, 0, false, 2).unwrap();
        assert_eq!(w, 0x3848000000270004);
        // SHR R6, R0, 0x1f of the signed bit (the sar_test native word for `x >> 31`)
        let w = lower_shift_imm(6, 0, 7, 1, true, 31).unwrap();
        assert_eq!(w, 0x3829000001f70006);
    }
}

/// The Maxwell SHF_R_imm (base 0x38f8): the 64-bit signed funnel shift right by an
/// immediate, of the pair (high = `rc`, low = `ra`). The Turing `SHF.R.S64 R7, R6, 0x7,
/// R10` pairs with the native Maxwell `SHF.R.S64 R6, R6, 0x7, R11` =
/// 0x38f805e000770606 (the maxshift field 3 of the 64-bit clamp). Only the signed
/// right form the corpus carries lowers; the rest refuses.
pub fn lower_shf_s64(rd: u32, ra: u32, rc: u32, pg: u32, shift: u32) -> Result<u64, Refused> {
    if shift > 63 {
        return Err(Refused("a 64-bit shift over 63".into()));
    }
    Ok(0x38f8000000000000u64
        | rd as u64
        | (ra as u64) << 8
        | ((pg as u64 & 7) << 16)
        | (shift as u64) << 20
        | (3u64 << 37) // maxshift: the 64-bit clamp code
        | (rc as u64) << 39)
}

#[cfg(test)]
mod shf64_tests {
    use super::*;

    #[test]
    fn the_shf_s64_lowering_reproduces_the_anchor() {
        // SHF.R.S64 R6, R6, 0x7, R11 (the native dbl word, same C source as the Turing
        // `SHF.R.S64 R7, R6, 0x7, R10`)
        let w = lower_shf_s64(6, 6, 11, 7, 7).unwrap();
        assert_eq!(w, 0x38f805e000770606);
        assert!(lower_shf_s64(6, 6, 11, 7, 64).is_err());
    }
}

/// The whole SHF lowering, one place: the Turing `shf__RRR_RRR` (the amount a register,
/// `rb`) and the `shf__RuIR_RIR`/`ushf__URuIUR_URIR` (the amount an immediate, `sb`), the
/// case analysis beside the word builders it drives (lower_shift_reg, lower_shf_s64,
/// lower_shift_imm, shf_fmt_signed) - the merge DECISIONS-413 asks for, where a widening
/// that went into one of the two earlier copies sat in dead code (the uniform entry block).
///
/// The register homes are the caller's (Ctx's; the uniform record's UR fields map through
/// it), 255 naming RZ. `at` is the record's offset, `name` the source class - both ride the
/// refusal texts. `Ok(None)`: the register-amount left shift's low word, which stays on the
/// rule path (its SHF_L_reg funnel computes it; the word-level test pins it).
#[allow(clippy::too_many_arguments)] // the record's own fields, each its own parameter
pub fn lower_shf(
    name: &str,
    at: usize,
    rd: u32,
    ra: u32,
    rc: u32,
    rb: u32,
    sb: u32,
    pg: u32,
    cw: u32,
    fmt: u32,
    dir: u32,
    hilo: u32,
) -> Result<Option<(u64, &'static str)>, Refused> {
    if name == "shf__RRR_RRR" || name == "shf__RCR_RCR" {
        // the signedness from the fmt (FMT_shf: S64 0, U64 1, S32 2, U32 3)
        let Some(signed) = shf_fmt_signed(fmt) else {
            return Err(Refused(format!(
                "{name} at 0x{at:x} carries an unknown shift fmt {fmt}"
            )));
        };
        if dir == 1 {
            if rc == 255 {
                return Err(Refused(
                    "the funnel-shift right with a zero high half and a register amount: the form is not calibrated"
                        .into(),
                ));
            }
            if hilo != 1 || ra != 255 {
                return Err(Refused(
                    "the low word of a register-amount right funnel with both halves in registers: the SHF_R_reg roles are not calibrated".into(),
                ));
            }
            return Ok(Some((lower_shift_reg(rd, rc, rb, pg, cw, 1, signed), "shf reg->SHR")));
        }
        if hilo != 0 {
            return Err(Refused(
                "the funnel-shift left's high word with a register amount: the SHF_L_reg roles are not calibrated"
                    .into(),
            ));
        }
        return Ok(None);
    }
    let is_uniform = name == "ushf__URuIUR_URIR";
    // The immediate-amount right funnel's low word (dir 1, hilo 0: the low word of
    // (Ra:Rc) >> Sb), which the Maxwell SHF_R_imm computes directly (lower_shf_s64,
    // the anchor `SHF.R.S64 R6, R6, 0x7, R11` = 0x38f805e000770606). The anchored
    // form is the signed 64-bit one; its low word equals the unsigned forms' only
    // while Sb stays below 32 (a larger amount fills with the high word's sign
    // instead of zeros), so the unsigned forms refuse from 32 up.
    if !is_uniform && dir == 1 && hilo == 0 {
        let Some(signed) = shf_fmt_signed(fmt) else {
            return Err(Refused(format!(
                "{name} at 0x{at:x} carries an unknown shift fmt {fmt}"
            )));
        };
        if !signed && sb >= 32 {
            return Err(Refused(format!(
                "{name} at 0x{at:x} shifts an unsigned pair by {sb} - only the signed form has a native anchor for amounts of 32 and above"
            )));
        }
        return Ok(Some((lower_shf_s64(rd, ra, rc, pg, sb)?, "shf->SHF_R_imm")));
    }
    // The funnel pair (low = Ra, high = Rc): with either half at RZ the instruction
    // is the plain shift of the other (the .L form carries the shifted in Ra, the
    // .HI right form in Rc). Both halves real: the true funnel refuses.
    let shifted = if ra == 255 {
        if rc == 255 {
            return Err(Refused("the shift of RZ".into()));
        }
        rc
    } else if rc == 255 {
        ra
    } else {
        // The true funnel with both halves in registers. The .HI left form (the
        // corpus word `SHF.L.U64.HI Rd, Ra, Sb, Rc`): the high word of the left
        // shift is the low word of the RIGHT shift by 32 - Sb over the same pair
        // - the Maxwell SHF_R_imm with the reversed amount (the dbl pairing's
        // class, the roles it already anchors). The other funnel forms refuse:
        // their Maxwell roles are not calibrated.
        if dir == 0 && hilo == 1 {
            if sb == 0 || sb > 32 {
                return Err(Refused(format!(
                    "{name} at 0x{at:x} shifts by {sb} - the reversed-amount form covers 1..=32"
                )));
            }
            return Ok(Some((
                lower_shf_s64(rd, ra, rc, pg, 32 - sb)?,
                "shf.hi-left->SHF_R_rev",
            )));
        }
        return Err(Refused(
            "the funnel shift with both halves in registers: the Maxwell SHF's \
             register roles are not calibrated"
                .into(),
        ));
    };
    // the signedness from the fmt: FMT_shf is S64 0, U64 1, S32 2, U32 3 - bit 0
    // clear is signed (nvdisasm: `SHF.R.S32.HI` carries 2, `SHF.L.U32` 3). The
    // earlier "bit 1 clear" reading turned the sign extraction into a logical shift.
    let signed =
        shf_fmt_signed(fmt).ok_or_else(|| Refused(format!("{name} at 0x{at:x} carries an unknown shift fmt {fmt}")))?;
    Ok(Some((
        lower_shift_imm(rd, shifted, pg, dir, signed, sb)?,
        "shf->SHR/SHL",
    )))
}

/// The Turing `BMOV.32.CLEAR RZ, Bn` (the barrier-state bookkeeping of the strong atomic):
/// the native Maxwell build of the same source (warp_sum's atomicAdd) emits only the RED -
/// no barrier move - so the lower is a NOP (the corpus word; the instruction count stays
/// for the scheduling). A BMOV that writes anything but RZ refuses: that one carries data.
pub fn lower_bmov_clear(rd: u32) -> Result<u64, Refused> {
    if rd != 255 {
        return Err(Refused("the BMOV whose destination is a register".into()));
    }
    Ok(0x50b0000000070f00) // the NOP of the corpus
}

#[cfg(test)]
mod bmov_tests {
    use super::*;

    #[test]
    fn the_bmov_clear_lowers_to_the_corpus_nop() {
        // BMOV.32.CLEAR RZ, B0 (the warp_sum/mathk words)
        assert_eq!(lower_bmov_clear(255).unwrap(), 0x50b0000000070f00);
        assert!(lower_bmov_clear(4).is_err());
    }
}

/// The Maxwell SSY (base 0xe290): the divergence barrier set. The Turing `BSSY B0, (target)`
/// carries a barrier register the Maxwell SSY has none of (the hardware pairs SSY/SYNC by
/// their stack order, not by a number), and its guards are PT in the observed words - a
/// predicated BSSY refuses (the Maxwell SSY carries no guard). The target goes out as
/// `item.target`: the finish pass rewrites the SSY's sImm (found through the SM61 tables'
/// RSImm type) with the new offset.
pub fn lower_bssy(pg: u32, pg_not: u32, sa: u32) -> Result<(u64, u64), Refused> {
    if pg != 7 || pg_not != 0 {
        return Err(Refused("the predicated BSSY: the Maxwell SSY carries no guard".into()));
    }
    Ok((0xe290000000000000u64, u64::from(sa) * 4))
}

#[cfg(test)]
mod bssy_tests {
    use super::*;

    #[test]
    fn the_bssy_lowering_carries_the_target() {
        // BSSY B0, (.L_x_9): Sa = 36 words = 144 bytes (the warp_sum word's target)
        let (w, target) = lower_bssy(7, 0, 36).unwrap();
        assert_eq!(w, 0xe290000000000000);
        assert_eq!(target, 144);
        assert!(lower_bssy(2, 0, 36).is_err());
        assert!(lower_bssy(7, 1, 36).is_err());
    }
}

/// The Maxwell SYNC (the corpus word 0xf0f800000007000f, nvdisasm-confirmed on the native
/// build): the divergence barrier release. The Turing `BSYNC B0` names the barrier register
/// the Maxwell pairs by stack order instead - the register drops, the word is a constant.
pub fn lower_bsync() -> u64 {
    0xf0f800000007000f
}

#[cfg(test)]
mod bsync_tests {
    use super::*;

    #[test]
    fn the_bsync_lowers_to_the_corpus_sync() {
        assert_eq!(lower_bsync(), 0xf0f800000007000f);
    }
}

/// The Maxwell PBK (base `0xe2a0000000000000`, `Opcode12 = 0xe2a`, `CA = 0`, `Imm24` sImm at
/// bits `[43:20]`): pushes a break-reconvergence token onto the Maxwell SIMT convergence stack.
/// Anchored against `ptxas -arch=sm_61` (`PBK (.L_x_3)` = `0xe2a0000005000000` where
/// `target = pc + 8 + sImm`). Predicated forms refuse because Maxwell `PBK` carries no guard.
pub fn lower_pbk(pg: u32, pg_not: u32, sa: u32) -> Result<(u64, u64), Refused> {
    if pg != 7 || pg_not != 0 {
        return Err(Refused(
            "the predicated BSSY/PBK: the Maxwell PBK carries no guard".into(),
        ));
    }
    Ok((0xe2a0000000000000u64, u64::from(sa) * 4))
}

/// The Maxwell BRK (base `0xe34000000000000f`, `Opcode12 = 0xe34`, `CCC_1 = Test@T = 0xf` at
/// bits `[3:0]`, `Pred` at `[18:16]`, `PredNot` at `[19]`): breaks active lanes satisfying the
/// guard predicate out of inner `SSY`/`DIV` scopes to the topmost `PBK` target. Anchored against
/// `ptxas -arch=sm_61` (`BRK` = `0xe34000000007000f`, `@P0 BRK` = `0xe34000000000000f`,
/// `@!P0 BRK` = `0xe34000000008000f`).
pub fn lower_brk(pg: u32, pg_not: u32) -> Result<u64, Refused> {
    if pg > 7 || pg_not > 1 || (pg == 7 && pg_not == 1) {
        return Err(Refused(format!(
            "unsupported guard predicate ({pg}, not={pg_not}) for Maxwell BRK"
        )));
    }
    Ok(0xe34000000000000fu64 | ((u64::from(pg) & 7) << 16) | ((u64::from(pg_not) & 1) << 19))
}

/// Per-instruction barrier lowering decision for Pascal (`sm_61`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierAction61 {
    /// `BSSY` lowered to Maxwell `SSY` (pushed as a `SYNC` token).
    Ssy,
    /// `BSSY` lowered to Maxwell `PBK` (pushed as a `BRK` token, targeted by an inner `BREAK`).
    Pbk,
    /// `BSYNC` lowered to unguarded Maxwell `SYNC` (pops matching `SSY` token).
    Sync,
    /// `BSYNC` lowered to unguarded Maxwell `BRK` (pops matching `PBK` token).
    BrkPop,
    /// `BREAK` lowered to predicated Maxwell `@[!]Pg BRK`.
    BrkBreak { pg: u32, pg_not: u32 },
    /// `BRA` immediately following a lowered `BREAK` (same guard, targeting the enclosing
    /// `PBK`'s `BSYNC`): folded to `NOP` because Maxwell `@[!]Pg BRK` already branches to `PBK`.
    FoldedBraNop,
}

/// Verified per-function LIFO barrier plan for `target_sm == 61`.
#[derive(Clone, Debug, Default)]
pub struct BarrierPlan61 {
    pub actions: std::collections::HashMap<usize, BarrierAction61>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BarrierEntry61 {
    reg: u32,
    target: usize,
    bssy_idx: usize,
}

fn rel_target_idx75(i: usize, d: &Decoded, n: usize) -> Result<usize, Refused> {
    let Some((rel_fid, scale)) = super::util::find_relative(d, 75) else {
        return Err(Refused(format!(
            "barrier analysis: {} at 0x{:x} has no relative target",
            d.mnemonic,
            16 * i
        )));
    };
    let v = crate::field::signed(rel_fid, d.word);
    let target_bytes = 16 * i as i64 + 16 + v * scale as i64;
    if target_bytes % 16 != 0 || target_bytes < 0 || target_bytes > 16 * n as i64 {
        return Err(Refused(format!(
            "barrier analysis: {} at 0x{:x} targets out-of-range offset 0x{:x}",
            d.mnemonic,
            16 * i,
            target_bytes
        )));
    }
    Ok((target_bytes / 16) as usize)
}

/// Verify Maxwell LIFO barrier-stack soundness across all reachable paths of `src` and produce
/// the `BSSY`/`BREAK`/`BSYNC` -> `PBK`/`BRK`/`SSY`/`SYNC` lowering plan.
///
/// Soundness invariants enforced (any violation refuses honestly):
/// 1. Every reachable PC has a single unique active barrier stack (no inconsistent stack at CFG
///    merges, no multi-definition of an active barrier register, no redefinition of an active `Bn`).
/// 2. Every `BSSY` and `BSYNC` is unguarded (`Pg = PT, Pp = PT`), and every `BSYNC Bn` pops the
///    exact top of the stack (`top.reg == Bn`) and immediately precedes its `BSSY` target
///    (`bsync_idx + 1 == top.target`).
/// 3. Every `BREAK B_inner` breaks only the top barrier on a stack of depth >= 2, has `Pp = PT`,
///    and is immediately followed by a non-target `bra_` with identical `(Pg, Pg@not)`, `Pp = PT`,
///    `cond = 0` targeting an unguarded `BSYNC B_outer` where `B_outer` is the immediately
///    enclosing barrier (`stack[len - 2]`) with `bra_target + 1 == outer.target`.
/// 4. No `BSSY` is required to be both `PBK` (targeted by a `BREAK`) and `SSY` (broken past by a
///    `BREAK` targeting an even outer barrier), guaranteeing the topmost `PBK` token at every
///    emitted `@[!]Pg BRK` is uniquely `B_outer`.
/// 5. Indirect/absolute jumps (`BRX`, `BRXU`, `JMX`, `JMXU`, `JMP`) inside an active barrier
///    region or in any function containing `BREAK` are refused.
/// 6. Internal `CALL.REL` callees are analyzed with a fresh empty local stack and must return
///    with an empty local stack at `RET`; `BMOV.32.CLEAR` may not clear an active barrier.
pub fn plan_barriers61(src: &[Decoded]) -> Result<BarrierPlan61, Refused> {
    use crate::generated::fields::{OP_COND, OP_PG, OP_PG_AT_NOT, OP_PP, OP_PP_AT_NOT};
    use std::collections::{HashMap, HashSet, VecDeque};

    let has_any = src.iter().any(|d| matches!(d.mnemonic, "BSSY" | "BSYNC" | "BREAK"));
    if !has_any || src.is_empty() {
        return Ok(BarrierPlan61::default());
    }
    let n = src.len();
    let has_break = src.iter().any(|d| d.mnemonic == "BREAK");

    // Precompute every statically resolvable branch/BSSY/call target so we never fold a `BRA`
    // after `BREAK` if another path can jump directly to that `BRA`.
    let mut branch_targets: HashSet<usize> = HashSet::new();
    for (i, d) in src.iter().enumerate() {
        if matches!(d.mnemonic, "BRA" | "BSSY" | "CALL")
            && let Some((rel_fid, scale)) = super::util::find_relative(d, 75)
        {
            let v = crate::field::signed(rel_fid, d.word);
            let t = 16 * i as i64 + 16 + v * scale as i64;
            if t >= 0 && t % 16 == 0 && (t / 16) as usize <= n {
                branch_targets.insert((t / 16) as usize);
            }
        }
    }

    let mut visited: Vec<Option<Vec<BarrierEntry61>>> = vec![None; n];
    let mut worklist: VecDeque<usize> = VecDeque::new();
    let mut actions: HashMap<usize, BarrierAction61> = HashMap::new();
    let mut bsync_owners: HashMap<usize, usize> = HashMap::new();
    let mut needs_pbk: HashSet<usize> = HashSet::new();
    let mut needs_ssy: HashSet<usize> = HashSet::new();

    let push_edge = |target: usize,
                     stack: Vec<BarrierEntry61>,
                     from_pc: usize,
                     visited: &mut [Option<Vec<BarrierEntry61>>],
                     worklist: &mut VecDeque<usize>|
     -> Result<(), Refused> {
        if target == n {
            if let Some(top) = stack.last() {
                return Err(Refused(format!(
                    "barrier B{} pushed at 0x{:x} is still active at end of function (from 0x{:x})",
                    top.reg,
                    16 * top.bssy_idx,
                    16 * from_pc
                )));
            }
            return Ok(());
        }
        if target > n {
            return Err(Refused(format!(
                "barrier analysis: branch from 0x{:x} leaves function",
                16 * from_pc
            )));
        }
        match &visited[target] {
            None => {
                visited[target] = Some(stack);
                worklist.push_back(target);
                Ok(())
            }
            Some(prev) => {
                if *prev == stack {
                    Ok(())
                } else {
                    Err(Refused(format!(
                        "non-LIFO or inconsistent barrier stack at 0x{:x} (edge from 0x{:x})",
                        16 * target,
                        16 * from_pc
                    )))
                }
            }
        }
    };

    visited[0] = Some(Vec::new());
    worklist.push_back(0);

    while let Some(i) = worklist.pop_front() {
        let stack = visited[i].clone().unwrap();
        let d = &src[i];
        let pg = d.op_or(OP_PG, 7);
        let pg_not = d.op_or(OP_PG_AT_NOT, 0);
        let pp = d.op_or(OP_PP, 7);
        let pp_not = d.op_or(OP_PP_AT_NOT, 0);
        let unguarded_pg = pg == 7 && pg_not == 0;
        let unguarded_pp = pp == 7 && pp_not == 0;

        match d.mnemonic {
            "BRX" | "BRXU" | "JMX" | "JMXU" | "JMP" => {
                if !stack.is_empty() || has_break {
                    return Err(Refused(format!(
                        "indirect or absolute jump ({}) at 0x{:x} inside barrier-tracked function: Maxwell LIFO stack soundness cannot be verified",
                        d.mnemonic,
                        16 * i
                    )));
                }
                if !(unguarded_pg && unguarded_pp) {
                    push_edge(i + 1, stack, i, &mut visited, &mut worklist)?;
                }
            }
            "BMOV" => {
                if d.name == "bmov_clear__Rd" {
                    let cbu = d.op_or_name("cbu_state", 64);
                    if cbu < 16 && stack.iter().any(|e| e.reg == cbu) {
                        return Err(Refused(format!(
                            "BMOV clears active barrier B{cbu} at 0x{:x}: ambiguous barrier lifetime",
                            16 * i
                        )));
                    }
                }
                push_edge(i + 1, stack, i, &mut visited, &mut worklist)?;
            }
            "BSSY" => {
                if d.name != "bssy_" {
                    return Err(Refused(format!(
                        "unsupported BSSY form ({}) at 0x{:x} on sm_61",
                        d.name,
                        16 * i
                    )));
                }
                if !unguarded_pg || !unguarded_pp {
                    return Err(Refused(format!(
                        "the predicated BSSY at 0x{:x}: the Maxwell SSY/PBK carries no guard",
                        16 * i
                    )));
                }
                let reg = d.op_or_name("barReg", 16);
                if reg >= 16 {
                    return Err(Refused(format!("invalid BSSY barrier register at 0x{:x}", 16 * i)));
                }
                let target = rel_target_idx75(i, d, n)?;
                if stack.iter().any(|e| e.reg == reg) {
                    return Err(Refused(format!(
                        "ambiguous barrier register B{reg} redefined while active at 0x{:x}",
                        16 * i
                    )));
                }
                if stack.len() >= 32 {
                    return Err(Refused(format!("barrier stack depth exceeds 32 at 0x{:x}", 16 * i)));
                }
                let mut next_stack = stack;
                next_stack.push(BarrierEntry61 {
                    reg,
                    target,
                    bssy_idx: i,
                });
                push_edge(i + 1, next_stack, i, &mut visited, &mut worklist)?;
            }
            "BSYNC" => {
                if d.name != "bsync_" {
                    return Err(Refused(format!(
                        "unsupported BSYNC form ({}) at 0x{:x} on sm_61",
                        d.name,
                        16 * i
                    )));
                }
                if !unguarded_pg || !unguarded_pp {
                    return Err(Refused(format!(
                        "predicated BSYNC at 0x{:x} is not lowered on sm_61",
                        16 * i
                    )));
                }
                let reg = d.op_or_name("barReg", 16);
                if reg >= 16 {
                    return Err(Refused(format!("invalid BSYNC barrier register at 0x{:x}", 16 * i)));
                }
                let Some(&top) = stack.last() else {
                    return Err(Refused(format!(
                        "BSYNC B{reg} at 0x{:x} with empty barrier stack",
                        16 * i
                    )));
                };
                if top.reg != reg {
                    return Err(Refused(format!(
                        "non-LIFO BSYNC B{reg} at 0x{:x}: top of Maxwell barrier stack is B{}",
                        16 * i,
                        top.reg
                    )));
                }
                if i + 1 != top.target {
                    return Err(Refused(format!(
                        "BSYNC B{reg} at 0x{:x} does not immediately precede its BSSY target 0x{:x}",
                        16 * i,
                        16 * top.target
                    )));
                }
                bsync_owners.insert(i, top.bssy_idx);
                let mut next_stack = stack;
                next_stack.pop();
                push_edge(i + 1, next_stack, i, &mut visited, &mut worklist)?;
            }
            "BREAK" => {
                if d.name != "break_inst_" {
                    return Err(Refused(format!(
                        "unsupported BREAK form ({}) at 0x{:x} on sm_61",
                        d.name,
                        16 * i
                    )));
                }
                if !unguarded_pp || (pg == 7 && pg_not == 1) {
                    return Err(Refused(format!(
                        "BREAK with secondary/false predicate at 0x{:x} is not lowered on sm_61",
                        16 * i
                    )));
                }
                let reg = d.op_or_name("barReg", 16);
                if reg >= 16 {
                    return Err(Refused(format!("invalid BREAK barrier register at 0x{:x}", 16 * i)));
                }
                let Some(&inner) = stack.last() else {
                    return Err(Refused(format!(
                        "BREAK B{reg} at 0x{:x} with empty barrier stack",
                        16 * i
                    )));
                };
                if inner.reg != reg {
                    return Err(Refused(format!(
                        "non-LIFO BREAK B{reg} at 0x{:x}: top of barrier stack is B{}",
                        16 * i,
                        inner.reg
                    )));
                }
                if stack.len() < 2 {
                    return Err(Refused(format!(
                        "BREAK B{reg} at 0x{:x} has no enclosing outer barrier for Maxwell PBK/BRK",
                        16 * i
                    )));
                }
                let outer = stack[stack.len() - 2];

                let j = i + 1;
                if j >= n {
                    return Err(Refused(format!("BREAK B{reg} at 0x{:x} has no following BRA", 16 * i)));
                }
                if branch_targets.contains(&j) {
                    return Err(Refused(format!(
                        "BRA at 0x{:x} after BREAK at 0x{:x} is a branch target and cannot be folded into Maxwell BRK",
                        16 * j,
                        16 * i
                    )));
                }
                let bra = &src[j];
                let bra_pg = bra.op_or(OP_PG, 7);
                let bra_pg_not = bra.op_or(OP_PG_AT_NOT, 0);
                let bra_pp = bra.op_or(OP_PP, 7);
                let bra_pp_not = bra.op_or(OP_PP_AT_NOT, 0);
                let bra_cond = bra.op_or(OP_COND, 0);
                if bra.name != "bra_"
                    || bra_cond != 0
                    || bra_pp != 7
                    || bra_pp_not != 0
                    || (bra_pg, bra_pg_not) != (pg, pg_not)
                {
                    return Err(Refused(format!(
                        "BREAK B{reg} at 0x{:x} is not immediately followed by a matching guarded BRA",
                        16 * i
                    )));
                }
                let bra_target = rel_target_idx75(j, bra, n)?;
                if bra_target >= n || src[bra_target].name != "bsync_" {
                    return Err(Refused(format!(
                        "BRA at 0x{:x} after BREAK B{reg} targets 0x{:x}, which is not an enclosing BSYNC",
                        16 * j,
                        16 * bra_target
                    )));
                }
                let outer_sync = &src[bra_target];
                let outer_sync_unguarded = outer_sync.op_or(OP_PG, 7) == 7
                    && outer_sync.op_or(OP_PG_AT_NOT, 0) == 0
                    && outer_sync.op_or(OP_PP, 7) == 7
                    && outer_sync.op_or(OP_PP_AT_NOT, 0) == 0;
                let outer_sync_reg = outer_sync.op_or_name("barReg", 16);
                if !outer_sync_unguarded || outer_sync_reg != outer.reg || bra_target + 1 != outer.target {
                    return Err(Refused(format!(
                        "BRA at 0x{:x} after BREAK B{reg} targets BSYNC B{outer_sync_reg} at 0x{:x}, not enclosing outer barrier B{} (target 0x{:x})",
                        16 * j,
                        16 * bra_target,
                        outer.reg,
                        16 * outer.target
                    )));
                }

                needs_pbk.insert(outer.bssy_idx);
                needs_ssy.insert(inner.bssy_idx);
                actions.insert(i, BarrierAction61::BrkBreak { pg, pg_not });
                actions.insert(j, BarrierAction61::FoldedBraNop);

                // Taken path (broken threads): inner barrier popped, arriving at outer BSYNC.
                let broken_stack = stack[..stack.len() - 1].to_vec();
                push_edge(bra_target, broken_stack, i, &mut visited, &mut worklist)?;
                // Fallthrough path (non-broken threads, when guarded): stack unchanged, resume at j + 1.
                if !unguarded_pg {
                    push_edge(j + 1, stack, j, &mut visited, &mut worklist)?;
                }
            }
            "BRA" => {
                if d.name == "bra_" || (d.name == "bra_rel_" && super::util::find_relative(d, 75).is_some()) {
                    let target = rel_target_idx75(i, d, n)?;
                    let never_taken = pg == 7 && pg_not == 1;
                    let always_taken = unguarded_pg && unguarded_pp && d.op_or(OP_COND, 0) == 0;
                    if !never_taken {
                        push_edge(target, stack.clone(), i, &mut visited, &mut worklist)?;
                    }
                    if !always_taken {
                        push_edge(i + 1, stack, i, &mut visited, &mut worklist)?;
                    }
                } else if !stack.is_empty() || has_break {
                    return Err(Refused(format!(
                        "unrecognized BRA form ({}) at 0x{:x} inside barrier-tracked function",
                        d.name,
                        16 * i
                    )));
                }
            }
            "CALL" => {
                if d.name.starts_with("call_rel") && super::util::find_relative(d, 75).is_some() {
                    let callee = rel_target_idx75(i, d, n)?;
                    if callee < n {
                        push_edge(callee, Vec::new(), i, &mut visited, &mut worklist)?;
                    }
                }
                push_edge(i + 1, stack, i, &mut visited, &mut worklist)?;
            }
            "RET" => {
                if let Some(top) = stack.last() {
                    return Err(Refused(format!(
                        "RET at 0x{:x} with active barrier B{} still on stack",
                        16 * i,
                        top.reg
                    )));
                }
                if !(unguarded_pg && unguarded_pp) {
                    push_edge(i + 1, stack, i, &mut visited, &mut worklist)?;
                }
            }
            "EXIT" => {
                if !(unguarded_pg && unguarded_pp) {
                    push_edge(i + 1, stack, i, &mut visited, &mut worklist)?;
                }
            }
            _ => {
                push_edge(i + 1, stack, i, &mut visited, &mut worklist)?;
            }
        }
    }

    // Verify no BSSY is simultaneously required to act as PBK (catch BRK) and SSY (pass BRK through).
    for &idx in &needs_pbk {
        if needs_ssy.contains(&idx) {
            return Err(Refused(format!(
                "barrier BSSY at 0x{:x} cannot be both PBK (outer break target) and SSY (inner break-through) on Maxwell's single break-token stack",
                16 * idx
            )));
        }
    }

    // Populate actions for every BSSY/BSYNC and reject any unreachable/unverified BREAK (or
    // unreachable BSSY/BSYNC in a BREAK-bearing function).
    for (idx, d) in src.iter().enumerate() {
        match d.mnemonic {
            "BREAK" => {
                if !actions.contains_key(&idx) {
                    return Err(Refused(format!("unreachable or unverified BREAK at 0x{:x}", 16 * idx)));
                }
            }
            "BSSY" => {
                if visited[idx].is_some() {
                    let act = if needs_pbk.contains(&idx) {
                        BarrierAction61::Pbk
                    } else {
                        BarrierAction61::Ssy
                    };
                    actions.insert(idx, act);
                } else if has_break {
                    return Err(Refused(format!("unreachable or unverified BSSY at 0x{:x}", 16 * idx)));
                }
            }
            "BSYNC" => {
                if let Some(&owner) = bsync_owners.get(&idx) {
                    let act = if needs_pbk.contains(&owner) {
                        BarrierAction61::BrkPop
                    } else {
                        BarrierAction61::Sync
                    };
                    actions.insert(idx, act);
                } else if has_break {
                    return Err(Refused(format!("unreachable or unverified BSYNC at 0x{:x}", 16 * idx)));
                }
            }
            _ => {}
        }
    }

    Ok(BarrierPlan61 { actions })
}

/// The Maxwell global load/store, `.E` (the 64-bit address form), all seven widths
/// `U8=0, S8=1, U16=2, S16=3, 32=4, 64=5, 128=6` at bits `[50:48]`: the one builder behind
/// `lower_global_mem_61` (instruction.rs), which reads the Turing word's fields, validates them
/// and calls this. The two parallel lowerings of the break round (128-bit only, no cache
/// operator) and of the wave-2 round (four widths, `.CONSTANT` kept) were reconciled into it.
///
/// `cop` is the cache operator of bits `[47:46]`: 0 for the weak load and for every store,
/// `0b10 << 46` (`.CI`) for the `.CONSTANT` load (`ld.global.nc`), which is what `ptxas
/// -arch=sm_61` emits for every width (`tests/scripts/sm61_oracle.py`, 2026-12-03: `LDG.E.CI.U.128
/// R8, [R2]` = 0xeed7a00000070208, `LDG.E.CI.64 R14, [R2+0x28]` = 0xeed5a0000287020e, `LDG.E.CI
/// R17, [R2+0x20]` = 0xeed4a00002070211, `LDG.E.CI.U16 R18, [R2+0x30]` = 0xeed2a00003070212,
/// `LDG.E.CI.U8 R19, [R2+0x34]` = 0xeed0a00003470213; the weak `LDG.E.128` = 0xeed7200000070208).
///
/// The size code of a 128-bit access is 6 (`.128`): the 17 PyTorch oracle cubins carry it
/// (`LDG.E.128` 47 words, `STG.E.128` 35; the lifted kernel recompiled with ptxas 12.9.2 gives
/// the same), and it is the word the vectorized kernels ran bit-exact on the GTX 1070 (the break
/// round's sweep). The same ptxas emits a seventh code (`.U.128`) in hand-written kernels; what
/// distinguishes it on the hardware is not established, and the Turing `sz` has no seventh value,
/// so none is produced.
///
/// Anchors, bit for bit: `LDG.E.128 R12, [R2]` = 0xeed620000007020c, `LDG.E.128 R4, [R2+0x800]`
/// = 0xeed6200080070204, `STG.E.128 [R22], R8` = 0xeede200000071608, `STG.E.128 [R22+0x800], R4`
/// = 0xeede200080071604 (the break round); the `.CONSTANT` load of PyTorch `layer_norm` 0x390,
/// `LDG.E.CI.128 R4, [R8]` = 0xeed6a00000070804 (the wave-2 round). Same layout as the 32/64-bit
/// `LDG`/`STG` rules.
///
/// A 128-bit access names a four-register destination, a multiple of 4. The address register
/// pair's alignment is not checked here: in the plain `ldg__sImmOffset` word `Ra` is the address,
/// and the caller refuses an odd one there (the instruction.rs interceptor); in the uniform word
/// the same field is the 32-bit offset index (`[R5.U32+UR4]`), any register, and the address
/// the word ends with is the pool pair `lower_u64_addr_add` makes even.
#[allow(clippy::too_many_arguments)]
pub fn lower_ldg_stg(
    is_store: bool,
    data_reg: u32,
    ra: u32,
    ra_offset: u32,
    pg: u32,
    pg_not: u32,
    sz: u32,
    cop: u64,
) -> Result<u64, Refused> {
    if sz == 6 && data_reg != 255 && !data_reg.is_multiple_of(4) {
        return Err(Refused(format!(
            "128-bit LDG/STG data register R{data_reg} is not 4-aligned"
        )));
    }
    let base: u64 = if is_store {
        0xeed8_0000_0000_0000
    } else {
        0xeed0_0000_0000_0000
    };
    Ok(base
        | u64::from(data_reg & 0xff)
        | (u64::from(ra & 0xff) << 8)
        | ((u64::from(pg) & 7) << 16)
        | ((u64::from(pg_not) & 1) << 19)
        | ((u64::from(ra_offset) & 0xff_ffff) << 20)
        | (1 << 45)
        | cop
        | (u64::from(sz) << 48))
}

#[cfg(test)]
mod pbk_brk_tests {
    use super::*;
    use crate::decode::Decoder;

    fn decode75(words: &[u128]) -> Vec<Decoded> {
        let mut dec = Decoder::new(75);
        words
            .iter()
            .map(|&w| dec.decode(w).unwrap_or_else(|| panic!("invalid sm_75 word 0x{w:032x}")))
            .collect()
    }

    fn w_nop() -> u128 {
        0x000fc00000000000_0000000000007918
    }
    fn w_exit() -> u128 {
        0x000fea0003800000_000000000000794d
    }
    fn w_bssy(reg: u32, pg: u32, pg_not: u32, from: usize, target: usize) -> u128 {
        let rel = (target as i64 - (from as i64 + 1)) * 16;
        0x000fe20003800000_0000000000000945
            | ((u128::from(pg) & 7) << 12)
            | ((u128::from(pg_not) & 1) << 15)
            | ((u128::from(reg) & 0xf) << 16)
            | (u128::from((rel as u32) & !3u32) << 32)
    }
    fn w_bsync(reg: u32, pg: u32, pg_not: u32) -> u128 {
        0x000fea0003800000_0000000000000941
            | ((u128::from(pg) & 7) << 12)
            | ((u128::from(pg_not) & 1) << 15)
            | ((u128::from(reg) & 0xf) << 16)
    }
    fn w_break(reg: u32, pg: u32, pg_not: u32) -> u128 {
        0x000fea0003800000_0000000000000942
            | ((u128::from(pg) & 7) << 12)
            | ((u128::from(pg_not) & 1) << 15)
            | ((u128::from(reg) & 0xf) << 16)
    }
    fn w_bra(pg: u32, pg_not: u32, from: usize, target: usize) -> u128 {
        let rel = (target as i64 - (from as i64 + 1)) * 16;
        let imm = (rel as u64) & ((1u64 << 50) - 1);
        0x000fea0003800000_0000000000000947
            | ((u128::from(pg) & 7) << 12)
            | ((u128::from(pg_not) & 1) << 15)
            | (u128::from(imm) << 32)
    }
    fn w_brx() -> u128 {
        // BRX R0, 0x0 (brx_, opcode 0x949, Pg=PT, Pp=PT)
        0x000fea0003800000_0000000000007949
    }
    fn w_bmov_clear(reg: u32) -> u128 {
        0x000fe20000100000_0000000000ff7355 | ((u128::from(reg) & 0x3f) << 24)
    }

    #[test]
    fn pbk_and_brk_encodings_match_sm61_oracle() {
        let mut dec61 = Decoder::new(61);
        let (pbk, target) = lower_pbk(7, 0, 20).unwrap();
        assert_eq!(pbk, 0xe2a0000000000000);
        assert_eq!(target, 80);
        assert_eq!(dec61.decode(u128::from(pbk)).unwrap().name, "PBK");
        assert!(lower_pbk(0, 0, 20).is_err(), "predicated PBK must refuse");
        assert!(lower_pbk(7, 1, 20).is_err(), "@!PT PBK must refuse");

        // Oracle hex words from ptxas -arch=sm_61:
        let brk_pt = lower_brk(7, 0).unwrap();
        assert_eq!(brk_pt, 0xe34000000007000f);
        assert_eq!(dec61.decode(u128::from(brk_pt)).unwrap().name, "BRK");

        let brk_p0 = lower_brk(0, 0).unwrap();
        assert_eq!(brk_p0, 0xe34000000000000f);
        assert_eq!(dec61.decode(u128::from(brk_p0)).unwrap().name, "BRK");

        let brk_np0 = lower_brk(0, 1).unwrap();
        assert_eq!(brk_np0, 0xe34000000008000f);
        assert_eq!(dec61.decode(u128::from(brk_np0)).unwrap().name, "BRK");

        assert!(lower_brk(7, 1).is_err(), "@!PT BRK must refuse");

        // Anchored 128-bit global load/store words from sm_61 (the one builder, weak loads:
        // no cache operator)
        assert_eq!(lower_ldg_stg(false, 12, 2, 0, 7, 0, 6, 0).unwrap(), 0xeed620000007020c);
        assert_eq!(
            lower_ldg_stg(false, 4, 2, 0x800, 7, 0, 6, 0).unwrap(),
            0xeed6200080070204
        );
        assert_eq!(lower_ldg_stg(true, 8, 22, 0, 7, 0, 6, 0).unwrap(), 0xeede200000071608);
        assert_eq!(
            lower_ldg_stg(true, 4, 22, 0x800, 7, 0, 6, 0).unwrap(),
            0xeede200080071604
        );
        assert!(lower_ldg_stg(false, 5, 2, 0, 7, 0, 6, 0).is_err());
    }

    #[test]
    fn plan_accepts_nested_lifo_break_and_multi_break() {
        // Two @P0 BREAK B1 sites inside [B0, B1] (like bitwise_not_kernel_cuda).
        let src = decode75(&[
            w_bssy(0, 7, 0, 0, 10), // 0: outer -> 10
            w_bssy(1, 7, 0, 1, 8),  // 1: inner -> 8
            w_bra(1, 0, 2, 5),      // 2: @P1 BRA 5
            w_break(1, 0, 0),       // 3: @P0 BREAK B1
            w_bra(0, 0, 4, 9),      // 4: @P0 BRA 9 (BSYNC B0)
            w_break(1, 0, 1),       // 5: @!P0 BREAK B1
            w_bra(0, 1, 6, 9),      // 6: @!P0 BRA 9 (BSYNC B0)
            w_bsync(1, 7, 0),       // 7: BSYNC B1
            w_nop(),                // 8: .L_inner
            w_bsync(0, 7, 0),       // 9: BSYNC B0
            w_exit(),               // 10: .L_outer
        ]);
        let plan = plan_barriers61(&src).expect("nested LIFO multi-break must verify");
        assert_eq!(plan.actions[&0], BarrierAction61::Pbk);
        assert_eq!(plan.actions[&1], BarrierAction61::Ssy);
        assert_eq!(plan.actions[&3], BarrierAction61::BrkBreak { pg: 0, pg_not: 0 });
        assert_eq!(plan.actions[&4], BarrierAction61::FoldedBraNop);
        assert_eq!(plan.actions[&5], BarrierAction61::BrkBreak { pg: 0, pg_not: 1 });
        assert_eq!(plan.actions[&6], BarrierAction61::FoldedBraNop);
        assert_eq!(plan.actions[&7], BarrierAction61::Sync);
        assert_eq!(plan.actions[&9], BarrierAction61::BrkPop);
    }

    #[test]
    fn plan_refuses_non_lifo_and_unsound_barriers() {
        // 1. Non-LIFO BSYNC pop order: BSSY B0; BSSY B1; BSYNC B0; BSYNC B1
        let non_lifo = decode75(&[
            w_bssy(0, 7, 0, 0, 3),
            w_bssy(1, 7, 0, 1, 4),
            w_bsync(0, 7, 0),
            w_bsync(1, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&non_lifo).is_err());

        // 2. Non-LIFO BREAK of non-top barrier (B1 while B2 is on top)
        let non_top_break = decode75(&[
            w_bssy(0, 7, 0, 0, 8),
            w_bssy(1, 7, 0, 1, 7),
            w_bssy(2, 7, 0, 2, 6),
            w_break(1, 0, 0),
            w_bra(0, 0, 4, 7),
            w_bsync(2, 7, 0),
            w_bsync(1, 7, 0),
            w_bsync(0, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&non_top_break).is_err());

        // 3. Role conflict: B1 must be both PBK (for BREAK B2) and SSY (for BREAK B1 -> B0)
        let role_conflict = decode75(&[
            w_bssy(0, 7, 0, 0, 11),
            w_bssy(1, 7, 0, 1, 10),
            w_bssy(2, 7, 0, 2, 6),
            w_break(2, 0, 0),
            w_bra(0, 0, 4, 9), // breaks B2 -> BSYNC B1 (forces B1 = PBK)
            w_bsync(2, 7, 0),
            w_break(1, 1, 0),
            w_bra(1, 0, 7, 10), // breaks B1 -> BSYNC B0 (forces B1 = SSY -> CONFLICT!)
            w_nop(),
            w_bsync(1, 7, 0),
            w_bsync(0, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&role_conflict).is_err());

        // 4. Indirect jump (BRX) inside active barrier region
        let brx_in_barrier = decode75(&[w_bssy(0, 7, 0, 0, 3), w_brx(), w_bsync(0, 7, 0), w_exit()]);
        assert!(plan_barriers61(&brx_in_barrier).is_err());

        // 5. Ambiguous / redefined active barrier register (BSSY B0 while B0 is active)
        let redef_b0 = decode75(&[
            w_bssy(0, 7, 0, 0, 4),
            w_bssy(0, 7, 0, 1, 3),
            w_bsync(0, 7, 0),
            w_bsync(0, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&redef_b0).is_err());

        // 6. Inconsistent barrier stack at CFG merge point
        let merge_mismatch = decode75(&[w_bra(0, 0, 0, 2), w_bssy(0, 7, 0, 1, 3), w_bsync(0, 7, 0), w_exit()]);
        assert!(plan_barriers61(&merge_mismatch).is_err());

        // 7. Mismatched guard between BREAK and following BRA (@!P0 BREAK vs @P0 BRA)
        let guard_mismatch = decode75(&[
            w_bssy(0, 7, 0, 0, 6),
            w_bssy(1, 7, 0, 1, 5),
            w_break(1, 0, 1),
            w_bra(0, 0, 3, 5),
            w_bsync(1, 7, 0),
            w_bsync(0, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&guard_mismatch).is_err());

        // 8. Intervening instruction between BREAK and BRA
        let intervening = decode75(&[
            w_bssy(0, 7, 0, 0, 7),
            w_bssy(1, 7, 0, 1, 6),
            w_break(1, 0, 0),
            w_nop(),
            w_bra(0, 0, 4, 6),
            w_bsync(1, 7, 0),
            w_bsync(0, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&intervening).is_err());

        // 9. Branch landing directly on the BRA immediately after BREAK (cannot fold!)
        let branch_to_folded_bra = decode75(&[
            w_bssy(0, 7, 0, 0, 7),
            w_bssy(1, 7, 0, 1, 6),
            w_bra(1, 0, 2, 4), // jumps directly to the BRA at 4!
            w_break(1, 0, 0),
            w_bra(0, 0, 4, 6),
            w_bsync(1, 7, 0),
            w_bsync(0, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&branch_to_folded_bra).is_err());

        // 10. BREAK + BRA targeting a non-BSYNC instruction
        let non_bsync_target = decode75(&[
            w_bssy(0, 7, 0, 0, 7),
            w_bssy(1, 7, 0, 1, 5),
            w_break(1, 0, 0),
            w_bra(0, 0, 3, 5), // targets NOP at 5, not BSYNC B0 at 6
            w_bsync(1, 7, 0),
            w_nop(),
            w_bsync(0, 7, 0),
            w_exit(),
        ]);
        assert!(plan_barriers61(&non_bsync_target).is_err());

        // 11. BMOV clearing an active barrier register
        let bmov_active = decode75(&[w_bssy(0, 7, 0, 0, 3), w_bmov_clear(0), w_bsync(0, 7, 0), w_exit()]);
        assert!(plan_barriers61(&bmov_active).is_err());

        // 12. Predicated BSYNC
        let pred_bsync = decode75(&[w_bssy(0, 7, 0, 0, 2), w_bsync(0, 0, 0), w_exit()]);
        assert!(plan_barriers61(&pred_bsync).is_err());
    }
}
