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
    let first = (base & !0xFF00_0000_0000_00FF_u64)
        | tmp as u64
        | (ra << 24)
        | (rb << 32);
    let second = (base & !0xFF00_0000_0000_00FF_u64)
        | rd
        | (tmp as u64) << 24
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
        let base: u64 = 0x5c58_0000_0000_0000; // the FADD opcode field set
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
        assert_eq!((words[0] >> 24) & 0xFF, 8, "first FADD RegA = Ra");
        assert_eq!((words[0] >> 32) & 0xFF, 12, "first FADD RegB = Rb");
        // the second: Rc=16 into RegB, the temporary into RegA, Rd=20 into Dest
        assert_eq!(words[1] & 0xFF, 20, "second FADD dest = Rd");
        assert_eq!((words[1] >> 24) & 0xFF, 21, "second FADD RegA = the temporary");
        assert_eq!((words[1] >> 32) & 0xFF, 16, "second FADD RegB = Rc");
        // both keep the FADD opcode field of the base word
        let opcode = (0x5c58u64 << 51) & u64::MAX;
        for w in words {
            assert_eq!((w >> 51) & 0x1fff, (base >> 51) & 0x1fff, "the opcode field survives");
        }
        let _ = opcode;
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
