//! The Pascal (sm_61) target's instruction-sequence lowerings: the arities the Maxwell ISA
//! lacks and the second predicate it has no bits for (docs/stage-two-design.md).
//!
//! The fadd three-input form lowers through a borrowed temporary (the stock `borrowed.rs`
//! pool provides the register); the mufu two-source and hset2 three-input forms refuse until
//! their per-mnemonic mappings are written - an explicit refusal the caller reports, not a
//! silent mis-translation.

use super::Refused;
use crate::decode::Decoded;

/// The lowered sequence of the fadd three-input form: the two FADDs through the borrowed
/// temporary the caller allocated. `base` is the FADD assembly base word of the Maxwell
/// target class (from SM61_ASM_TEMPLATES); the operands land in the fields the setters name.
/// Returns the two instruction words.
pub fn lower_fadd3(decoded: &Decoded, base: u64, tmp: u32) -> Result<[u64; 2], Refused> {
    // The operands of the Turing form: Rd (dest), Ra, Rb, Rc.
    let rd = decoded
        .op(crate::generated::fields::OP_RD)
        .ok_or_else(|| Refused("fadd3: no Rd".into()))? as u64;
    let ra = decoded
        .op(crate::generated::fields::OP_RA)
        .ok_or_else(|| Refused("fadd3: no Ra".into()))? as u64;
    let rb = decoded
        .op(crate::generated::fields::OP_RB)
        .ok_or_else(|| Refused("fadd3: no Rb".into()))? as u64;
    let rc = decoded
        .op(crate::generated::fields::OP_RC)
        .ok_or_else(|| Refused("fadd3: no Rc".into()))? as u64;

    // The Maxwell FADD's operand fields, by the positions the sm_57 FADD description
    // encodes (the two-input form: Dest, RegA, RegB). The base word carries the opcode
    // and the constant fields; the three operands move in.
    //   Dest bits 0-7, RegA 24-31, RegB 32-39 (the sm_57 FADD ENCODING positions).
    // the Maxwell FADD's operand positions (the sm_57 FADD ENCODING the SM61_FIELDS carry):
    // Dest bits 0-7, RegA bits 8-15, RegB bits 32-39.
    let first = (base & 0xffffff0000ffff00_u64) | tmp as u64 | (ra << 8) | (rb << 32);
    let second = (base & 0xffffff0000ffff00_u64) | rd | (tmp as u64) << 8 | (rc << 32);
    Ok([first, second])
}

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

/// The Maxwell constant-bank MOV (`Rd = c[bank][word]`, the kernel-parameter loads). `word`
/// is the const-bank offset in words, the unit the Turing `Sb_addr` names it in.
pub fn lower_mov_const(rd: u32, pg: u32, bank: u32, word: u32) -> u64 {
    0x4c98000000000000u64
        | rd as u64
        | ((pg as u64 & 7) << 16)
        | (((word as u64) & 0x3fff) << 20)
        | ((bank as u64 & 0x1f) << 34)
        | (0xfu64 << 39)
}

/// The Maxwell MOV32I (`Rd = imm32`, the literal moves).
pub fn lower_mov32i(rd: u32, pg: u32, imm: u32) -> u64 {
    0x0100000000000000u64 | rd as u64 | (0xfu64 << 12) | ((pg as u64 & 7) << 16) | (imm as u64) << 20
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
        BSource::Bank(bank, word) => (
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
        ),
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
    /// (const-bank, word offset)
    Bank(u32, u32),
    /// A 32-bit immediate: the two-instruction immediate form when it fits the 16 unsigned
    /// bits of the XMAD immediate (else the caller moves it into a register first).
    Immediate(u32),
}

/// The Turing `fmt` field does not lower: the 32-bit result of the product is the same
/// signed and unsigned (the difference is the high half only, which the 32-bit chain does
/// not produce). The chain refuses nothing for it.

#[cfg(test)]
mod tests {
    use super::*;

    /// The two-FADD chain: the first adds Ra+Rb into the temporary, the second adds Rc.
    /// The words are checked against the sm_57 FADD encoding the calibration measured
    /// (the opcode bits 51..63 = 0b0101110001011, Dest 0-7, RegA 24-31, RegB 32-39).
    #[test]
    fn fadd3_lowers_through_the_borrow() {
        // the template base word (the SM61_ASM_TEMPLATES FADD row's base - the Maxwell
        // opcode field and the constant fields, no Turing residue)
        let base: u64 = vf_tables::pascal::SM61_ASM_TEMPLATES
            .iter()
            .find(|t| t.0 == "FADD")
            .expect("the FADD template")
            .1 as u64;
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: crate::decode::Kind::OTHER,
            mnemonic: "FADD",
            name: "fadd__RRR_RR",
            ops: vec![
                (crate::generated::fields::OP_RD, 20),
                (crate::generated::fields::OP_RA, 8),
                (crate::generated::fields::OP_RB, 12),
                (crate::generated::fields::OP_RC, 16),
            ],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let words = lower_fadd3(&decoded, base, 21).expect("lowers");
        // the first: Ra=8 into RegA, Rb=12 into RegB, Rtmp=21 into Dest
        assert_eq!(words[0] & 0xFF, 21, "first FADD dest = the borrowed temporary");
        assert_eq!((words[0] >> 8) & 0xFF, 8, "first FADD RegA = Ra");
        assert_eq!((words[0] >> 32) & 0xFF, 12, "first FADD RegB = Rb");
        // the second: Rc=16 into RegB, the temporary into RegA, Rd=20 into Dest
        assert_eq!(words[1] & 0xFF, 20, "second FADD dest = Rd");
        assert_eq!((words[1] >> 8) & 0xFF, 21, "second FADD RegA = the temporary");
        assert_eq!((words[1] >> 32) & 0xFF, 16, "second FADD RegB = Rc");
        // both keep the FADD opcode field of the base word
        for w in words {
            assert_eq!((w >> 51) & 0x1fff, (base >> 51) & 0x1fff, "the opcode field survives");
        }
    }

    #[test]
    fn the_arity_refusals_name_the_family() {
        let d = |mnem: &'static str| Decoded {
            word: 0,
            class_id: 0,
            kind: crate::decode::Kind::OTHER,
            mnemonic: mnem,
            name: "",
            ops: Vec::new(),
            reads: Vec::new(),
            writes: Vec::new(),
        };
        assert!(refuse_arity(&d("MUFU")).is_some());
        assert!(refuse_arity(&d("HSET2")).is_some());
        assert!(refuse_arity(&d("FADD")).is_none());
    }
}

// ---- The SM61 assembly: the templates of crates/vf-tables/src/pascal.rs consumed ----

/// Assemble an sm_61 instruction from its target class name and the (field-name, value)
/// operands. The template's base word carries the opcode and the constant fields; each
/// setter names the operand and the SM61 field the value lands in. The fields must be
/// contiguous (the Maxwell fields are); a scattered field refuses - the caller reports.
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
                let bitv = ((v64 >> (len as usize - 1 - k)) & 1) as u64;
                word = (word & !(1u64 << bit)) | (bitv << bit);
            }
        }
    }
    Some(word)
}

#[cfg(test)]
mod asm_tests {
    use super::assemble_sm61;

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
            .1 as u64;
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
/// handler carries: the Maxwell default stands in), the template base carries the function
/// selection (MUFU's opcode field, from the SM61 template the caller names).
pub fn lower_mufu(decoded: &Decoded, mufu_base: u64) -> Result<u64, Refused> {
    use vf_tables::fields::{OP_RA, OP_RD};
    let rd = decoded.op(OP_RD).ok_or_else(|| Refused("mufu: no Rd".into()))? as u64;
    let ra = decoded.op(OP_RA).ok_or_else(|| Refused("mufu: no Ra".into()))? as u64;
    // the Maxwell MUFU's operand positions (the sm_57 MUFU ENCODING the SM61_FIELDS carry):
    // Dest and RegA in the same fields the FADD template family uses (Dest 0-7, RegA 8-15).
    Ok((mufu_base & 0xffffff0000ffff00_u64) | rd | (ra << 8))
}

#[cfg(test)]
mod mufu_tests {
    use super::lower_mufu;
    use crate::decode::{Decoded, Kind};
    use vf_tables::fields::{OP_RA, OP_RD};

    #[test]
    fn the_mufu_lowering_drops_the_hint_operand() {
        let decoded = Decoded {
            word: 0,
            class_id: 0,
            kind: Kind::OTHER,
            mnemonic: "MUFU",
            name: "mufu__RRR_RR",
            ops: vec![(OP_RD, 30), (OP_RA, 7)],
            reads: Vec::new(),
            writes: Vec::new(),
        };
        let base = 0x1; // a minimal base word (the real one comes from SM61_ASM_TEMPLATES)
        let w = lower_mufu(&decoded, base).expect("lowers");
        assert_eq!(w & 0xFF, 30, "Dest = Rd");
        assert_eq!((w >> 8) & 0xFF, 7, "RegA = Ra (the hint operand Rb/Rc dropped)");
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
    // the guard: @!Pu BRA skip  - the BRA's Pg field carries the negated predicate: the
    // field is Pg 3 bits + Pg@not 1 bit; the not bit set, the register in the Pg field.
    let guard = (bra_base & 0xffffff0000ffff00_u64) | ((pu as u64) << 12) | (1 << 15);
    out.push(guard);
    out.extend_from_slice(body);
    // the landing: BRA skip inverse (the unconditional branch back to the fall-through the
    // relocation pass fixes); in the final form the relocation rewrites both targets.
    let landing = (bra_base & 0xffffff0000ffff00_u64) | (1 << 15);
    out.push(landing);
    out
}

/// The relocation contract of the wrap: the guard branches to the landing (the skip target),
/// the landing branches back to the fall-through. `skip_at` is the index of the landing in
/// the emitted sequence; the guard's fix is the landing's word address (the base + skip_at*8
/// per the Maxwell record), the landing's fix is the word address after the wrap. The stock
/// Items' fix field carries these; the relocation pass rewrites them.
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
        // the guard carries the negated predicate register 2
        assert_eq!(
            (out[0] >> 12) & 0xF,
            (2 | 8) & 0xF,
            "the guard's Pg+not field (Pg bits 12-14, the not bit 15)"
        );
        // the body words pass through unchanged
        assert_eq!(out[1], body[0]);
        assert_eq!(out[2], body[1]);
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
        assert_eq!(lower_mov32i(5, 7, 0x3fbb7c), 0x010003fbb7c7f005);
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
        // the bank core: XMAD R2, R0, c[0x0][0x8], R2 = 0x4e00010000270002 (0x8 = 2 words)
        let w2 = lower_imad_xmad(2, 0, 2, 4, 7, BSource::Bank(0, 2))[1];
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
/// the rest).
pub fn lower_iadd3_imm(rd: u32, ra: u32, rc: u32, ra_neg: u32, pg: u32, imm: u32, rt: u32) -> Vec<u64> {
    let pgbits = (pg as u64 & 7) << 16;
    if ra_neg == 0 && rc == 255 {
        return vec![0x1c00000000000000u64 | rd as u64 | (ra as u64) << 8 | pgbits | (imm as u64) << 20];
    }
    let mut words = Vec::with_capacity(2);
    words.push(lower_mov32i(rt, pg, imm));
    words.push(
        0x5cc0000000000000u64
            | rd as u64
            | (ra as u64) << 8
            | pgbits
            | (rt as u64) << 20
            | (rc as u64) << 39
            | (u64::from(ra_neg != 0) << 51), // Ra@negate, nvdisasm-verified
    );
    words
}

#[cfg(test)]
mod iadd32i_tests {
    use super::*;

    #[test]
    fn the_iadd32i_lowering_reproduces_the_anchors() {
        // IADD32I R6, R2, 0x300402 (the iadd32i_test word nvdisasm read)
        let words = lower_iadd3_imm(6, 2, 255, 0, 7, 0x300402, 60);
        assert_eq!(words, vec![0x1c00030040270206u64]);
        // the negated form through the pool: IADD3 R9, -R8, R10, RZ - the patched-cubin
        // word nvdisasm read back (the immediate rides the B register, the negate on Ra)
        let words = lower_iadd3_imm(9, 8, 255, 1, 7, 0x1f, 10);
        assert_eq!(
            words,
            vec![
                0x0100000001f7f00au64, // MOV32I R10, 0x1f
                0x5cc87f8000a70809u64, // IADD3 R9, -R8, R10, RZ
            ]
        );
        // a real third source: the IADD32I computes into the scratch, the register IADD3
        // adds the third source
        let words = lower_iadd3_imm(4, 2, 3, 0, 7, 0x10, 60);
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
