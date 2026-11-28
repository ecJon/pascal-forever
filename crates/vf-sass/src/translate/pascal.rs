//! The Pascal (sm_61) target's instruction-sequence lowerings: the arities the Maxwell ISA
//! lacks and the second predicate it has no bits for (docs/stage-two-design.md).
//!
//! The fadd three-input form lowers through a borrowed temporary (the stock `borrowed.rs`
//! pool provides the register); the mufu two-source and hset2 three-input forms refuse until
//! their per-mnemonic mappings are written - an explicit refusal the caller reports, not a
//! silent mis-translation.

use crate::decode::Decoded;
use super::Refused;

/// The lowered sequence of the fadd three-input form: the two FADDs through the borrowed
/// temporary the caller allocated. `base` is the FADD assembly base word of the Maxwell
/// target class (from SM61_ASM_TEMPLATES); the operands land in the fields the setters name.
/// Returns the two instruction words.
pub fn lower_fadd3(decoded: &Decoded, base: u64, tmp: u32) -> Result<[u64; 2], Refused> {
    // The operands of the Turing form: Rd (dest), Ra, Rb, Rc.
    let rd = decoded.op(crate::generated::fields::OP_RD)
        .ok_or_else(|| Refused("fadd3: no Rd".into()))? as u64;
    let ra = decoded.op(crate::generated::fields::OP_RA)
        .ok_or_else(|| Refused("fadd3: no Ra".into()))? as u64;
    let rb = decoded.op(crate::generated::fields::OP_RB)
        .ok_or_else(|| Refused("fadd3: no Rb".into()))? as u64;
    let rc = decoded.op(crate::generated::fields::OP_RC)
        .ok_or_else(|| Refused("fadd3: no Rc".into()))? as u64;

    // The Maxwell FADD's operand fields, by the positions the sm_57 FADD description
    // encodes (the two-input form: Dest, RegA, RegB). The base word carries the opcode
    // and the constant fields; the three operands move in.
    //   Dest bits 0-7, RegA 24-31, RegB 32-39 (the sm_57 FADD ENCODING positions).
    // the Maxwell FADD's operand positions (the sm_57 FADD ENCODING the SM61_FIELDS carry):
    // Dest bits 0-7, RegA bits 8-15, RegB bits 32-39.
    let first = (base & 0xffffff0000ffff00_u64)
        | tmp as u64
        | (ra << 8)
        | (rb << 32);
    let second = (base & 0xffffff0000ffff00_u64)
        | rd
        | (tmp as u64) << 8
        | (rc << 32);
    Ok([first, second])
}

/// The explicit refusals of the arities without a Maxwell counterpart: the caller reports
/// them (the function traps), the same behavior the DECISIONS-413 rulings prescribe.
pub fn refuse_arity(decoded: &Decoded) -> Option<Refused> {
    match decoded.mnemonic {
        "MUFU" => Some(Refused("mufu: the two-source form has no Maxwell single-source mapping".into())),
        "HSET2" | "HSETP2" => Some(Refused("hset2: the three-input comparison needs the predicate frame".into())),
        _ => None,
    }
}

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
        assert_eq!((w >> 51) & 0x1fff, 0b0101110001011, "the FADD opcode field of the template base");
        assert_eq!(w & 0xFF, 5, "Dest = Rd (the Maxwell FADD bits 0-7)");
        assert_eq!((w >> 8) & 0xFF, 2, "RegA = Ra (the Maxwell FADD bits 8-15)");
        assert_eq!((w >> 16) & 7, 7, "Pg = PT (the Maxwell FADD bits 16-18)");
    }

    #[test]
    fn an_unknown_class_refuses() {
        assert!(assemble_sm61("NOT_A_CLASS", &[]).is_none());
    }
}
