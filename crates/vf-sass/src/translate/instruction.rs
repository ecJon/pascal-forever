//! Per-instruction translation: `translate_one` decides what each sm_75 instruction
//! becomes (a plain rule, a sequence for a uniform operand, a matrix instruction,
//! or nothing at all), and the specific translators for IMAD_HI, IMNMX, strided
//! constants, ULDC, and ULDC at an index.

use crate::assemble;
use crate::decode::{Decoded, LETTER_Q, LETTER_U};
use crate::generated::fields::*;
use crate::generated::special::*;
use crate::rule;

use super::context::{Ctx, apply_rule};
use super::matrix::{translate_matrix_load, translate_matrix_product};
use super::matrix::{translate_rule, translate_uniform_address};
use super::util::{late, put_operand, put_operand_by_class, put_operand_on_word};
use super::{ARRIVES, Item, Refused, with_stall};

// ---- translate_one ----

pub(super) fn translate_one(ctx: &mut Ctx, i: usize, d: &Decoded) -> Result<Vec<Item>, Refused> {
    let w = d.word;
    let name = d.name;

    // 1. Already an sm_70 instruction with no uniform operands. A word rides only when
    // the target decoder names it the class the source decoder named: on the Volta
    // target the two ISA tables share the encodings. The Pascal target's sm_61 tables
    // share none - a Turing word whose low bits "decode" there names some other class
    // (warp_sum's shfl words came out as FADD32I, dbl's IMAD.WIDE as an LD), so on sm_61
    // the fast path never passes a word through: every record takes its rule or lowering
    // below, and what has neither refuses.
    let rides = match ctx.dec70.decode(w) {
        Some(t) => ctx.target_sm != 61 || t.name == name,
        None => false,
    };
    if rides
        && !d.reads.iter().any(|&(l, _, _)| l == LETTER_U || l == LETTER_Q)
        && !d.writes.iter().any(|&(l, _)| l == LETTER_U || l == LETTER_Q)
    {
        return Ok(vec![Item::new(w, i, "same", false)]);
    }

    let guard = if d.has_op(OP_PG) {
        vec![
            ("Pg", assemble::OpVal::Int(d.op_or(OP_PG, 7))),
            ("Pg_not", assemble::OpVal::Int(d.op_or(OP_PG_AT_NOT, 0))),
        ]
    } else {
        Vec::new()
    };
    let wait = w & (63u128 << WAIT);

    // The uniform variants' second predicate: the caller's gate (docs/stage-two-design.md 2).
    // Pu == 7 (PT): the instruction is unconditional - it translates through the ordinary
    // rules. Any other register: the wrap path (wrap_predicated around the lowered body) -
    // the frame is in place; the Pu families' rules carry the refusal until their bodies
    // translate through the rules-sm61 table's non-Pu rows.
    if ctx.target_sm == 61
        && d.name.contains("uniform")
        && let Some(pu) = d.op(crate::generated::fields::OP_PU)
        && (super::pascal::needs_wrap(pu) || d.op_or_name("Pu@not", 0) != 0)
    {
        if d.op_or_name("Pu@not", 0) != 0 {
            return Err(Refused(format!(
                "{} at 0x{:x} inverts its uniform gate Pu - wrap_predicated has no inverted form",
                d.name,
                16 * i
            )));
        }
        // the wrap path: the body is the uniform variant's own rule translation (the
        // rules-sm61.tsv row, applied without the Pu operand), wrapped by the
        // bra pair the prototype's contract carries.
        // the body: the source class's own rule_of target (the rules-sm61.tsv row),
        // applied through the pre-computed mapping if one exists
        let target = vf_tables::pascal::SM61_RULE_OF
            .iter()
            .find(|&&(id, _)| {
                vf_tables::classes::SM75_CLASSES
                    .get(id as usize)
                    .map(|c| c.0 == d.name)
                    .unwrap_or(false)
            })
            .map(|t| t.1);
        if let Some(target) = target {
            // the body: the target's rule applied (the pre-computed mappings carry
            // the moves; the uniform variant's Pu field drops per the rule's allowed
            // constraints)
            let body_word = {
                // the rule index (the source class's own rule for this mnemonic)
                let idx = rule::find_rule_61(d.name, target);
                match idx {
                    Some(idx) => match rule::apply_61(idx, d.word, &|u| Some(100 + u), &|q| Some(q)) {
                        crate::rule::Applied::Word(w) => Some(w as u64),
                        _ => None,
                    },
                    None => None,
                }
            };
            if let Some(body) = body_word {
                let bra_base = vf_tables::pascal::SM61_ASM_TEMPLATES
                    .iter()
                    .find(|t| t.0 == "BRA")
                    .map(|t| t.1)
                    .unwrap_or(0xe240_0000_0000_0000);
                let words = super::pascal::wrap_predicated(&[body], pu, bra_base);
                // the relocation contract: the guard (index 0) branches to the landing
                // (index 2), the landing branches to the fall-through (past the wrap) -
                // the stock Items' fix fields carry the targets the relocation pass
                // rewrites (return_addr.rs's fixups pattern).
                let mut items: Vec<Item> = words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "uniform->wrap", true))
                    .collect();
                let base = 16 * i as u64;
                items[0].fix = Some(base + 3 * 8); // the guard -> the landing
                items[2].fix = Some(base + 4 * 8); // the landing -> the fall-through
                return Ok(items);
            }
        }
        return Err(Refused(format!(
            "uniform variant under Pu=P{}: the body's rule has no pre-computed mapping yet",
            pu
        )));
    }
    // Pu == PT (or any other register that needs no wrap): the fall-through translates
    // below, the ordinary rules handle it.

    // The Pascal target's arities: the explicit refusals DECISIONS-413 prescribes (the
    // mufu two-source and the hset2 three-input forms - the caller reports, the function
    // traps; no silent mis-translation), and the fadd three-input form lowers through the
    // borrowed temporary (the pool's first register, docs/stage-two-design.md).
    if ctx.target_sm == 61 {
        // the mufu splitting: the hint operand drops, the single-source MUFU stands
        if d.mnemonic == "MUFU" {
            // the EX2 is the two-word native pairing (RRO.EX2 in front; a lone MUFU.EX2
            // converts garbage on the GP104 - the whole expf came out as bare powers of
            // two, lower_mufu_ex2's comment has the twins' numbers)
            if d.op_or_name("mufuop", 0) == 2 {
                let (rro, w) = super::pascal::lower_mufu_ex2(d)?;
                return Ok(vec![
                    Item::new(rro as u128, i, "mufu->RRO+EX2", true),
                    Item::new(w as u128, i, "mufu->RRO+EX2", true),
                ]);
            }
            let base = vf_tables::pascal::SM61_ASM_TEMPLATES
                .iter()
                .find(|t| t.0 == "MUFU")
                .ok_or_else(|| Refused("the SM61 MUFU template is missing".into()))?
                .1;
            let w = super::pascal::lower_mufu(d, base)?;
            return Ok(vec![Item::new(w as u128, i, "mufu->single-source", true)]);
        }
        if let Some(r) = super::pascal::refuse_arity(d) {
            return Err(r);
        }
        // The const-bank wide multiply-add `Rd:Rd+1 = Ra * Rb + c[0x0][off]`: the XMAD
        // chain (lower_imad_wide's register-form, the wide_uns61/wide_imm61 anchor words)
        // plus the const-bank fold of the native pairing (the u64add61 words
        // `IADD R2.CC, R8, c[0x0][0x148]` = 0x4c10800005270802 and
        // `IADD.X R3, R0, c[0x0][0x14c]` = 0x4c10080005370003). The earlier sm_61 rule
        // produced ONE 32-bit Maxwell IMAD here (nvdisasm: `IMAD.U32.U32`, one
        // destination) - the high word of the product was never computed, and the address
        // every kernel of the corpus computes through this form was silently wrong in its
        // upper half. The other const-bank forms refuse: no anchor carries them.
        if name == "imad_wide__RRC_RRC" {
            let fmt = d.op_or(crate::generated::fields::OP_FMT, 0);
            if fmt > 1 {
                return Err(Refused(format!(
                    "{} at 0x{:x} carries an unknown fmt {}",
                    d.name,
                    16 * i,
                    fmt
                )));
            }
            let rb = d.op_or(OP_RB, 255);
            if rb == 255 {
                return Err(Refused(format!("{} at 0x{:x} multiplies RZ", d.name, 16 * i)));
            }
            if d.op_or(OP_SC_BANK, 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: the addend reads const bank {} - only bank 0 is anchored",
                    d.name,
                    16 * i,
                    d.op_or(OP_SC_BANK, 0)
                )));
            }
            let rd = d.op_or(OP_RD, 255);
            let pg = d.op_or(OP_PG, 7);
            let pgb = ((pg as u64) & 7) << 16;
            // The constant power-of-two multiplier: the native pairing runs the wide
            // multiply as the shift pair (the widx461 anchors, `lower_wide_shift`), not
            // the general chain - whose sign word shifts by 31 where the native's high
            // word shifts by 30 ((i*4) >> 32 for every i). The multiplier's value is the
            // one its register was written with (`const_value_of`: saxpy's `MOV R5, 0x4`,
            // and the window walk: half_dot's `MOV R11, 0x4` six words before its wide).
            if let (Some(c), Some(ra)) = (
                super::pascal::const_value_of(ctx.src, i, rb, pg, d.op_or(OP_PG_AT_NOT, 0), ctx.entered.as_ref()),
                (d.op_or(OP_RA, 255) != 255).then_some(d.op_or(OP_RA, 255)),
            ) && let Some(k) = super::pascal::wide_shift_amount(c, fmt == 1)
            {
                let mut words = super::pascal::lower_wide_shift(rd, ra, pg, k, fmt == 1)?;
                super::pascal::carry_the_guard(&mut words, pg, d.op_or(OP_PG_AT_NOT, 0));
                let addr = super::pascal::cbank_addr61(d.op_or(OP_SC_BANK, 0), u64::from(d.op_or(OP_SC_ADDR, 0)));
                let pgi = pgb | (((d.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 19);
                words.push(0x4c10_0000_0000_0000u64 | rd as u64 | (rd as u64) << 8 | pgi | (addr << 20) | (1 << 47));
                words.push(
                    0x4c10_0000_0000_0000u64
                        | (rd as u64 + 1)
                        | ((rd as u64 + 1) << 8)
                        | pgi
                        | ((addr + 1) << 20)
                        | (1 << 43),
                );
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "imad.wide.rrc->shift pair+fold", true))
                    .collect());
            }
            let temps_base = ctx.pool(super::pascal::WIDE_CHAIN_TEMPS)?;
            let temps9 = [
                temps_base,
                temps_base + 1,
                temps_base + 2,
                temps_base + 3,
                temps_base + 4,
                temps_base + 5,
                temps_base + 6,
                temps_base + 7,
                temps_base + 8,
            ];
            let mut words =
                super::pascal::lower_imad_wide(rd, d.op_or(OP_RA, 255), rb, pg, fmt == 1, temps9, 255, false, false)?;
            super::pascal::carry_the_guard(&mut words, pg, d.op_or(OP_PG_AT_NOT, 0));
            // the addend's parameter-bank address shifts to the Maxwell's own
            // (cbank_addr61; the bank is 0 - the non-zero ones refuse above)
            let addr = super::pascal::cbank_addr61(d.op_or(OP_SC_BANK, 0), u64::from(d.op_or(OP_SC_ADDR, 0)));
            let pgi = pgb | (((d.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 19);
            words.push(0x4c10_0000_0000_0000u64 | rd as u64 | (rd as u64) << 8 | pgi | (addr << 20) | (1 << 47));
            words.push(
                0x4c10_0000_0000_0000u64
                    | (rd as u64 + 1)
                    | ((rd as u64 + 1) << 8)
                    | pgi
                    | ((addr + 1) << 20)
                    | (1 << 43),
            );
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad.wide.rrc->XMAD chain+fold", true))
                .collect());
        }
        if name.starts_with("imad_wide")
            && name != "imad_wide__RsIR_RIR"
            && name != "imad_wide_x__RsIR_RIR"
            && name != "imad_wide__RRR_RRR"
            && name != "imad_wide_x__RRR_RRR"
            && name != "imad_wide__RCR_RCR"
        {
            return Err(Refused(format!(
                "{} at 0x{:x}: the sm_61 rule word is a 32-bit IMAD - the high word of the wide product is not computed",
                d.name,
                16 * i
            )));
        }
        // The Turing predicate-carry pairs (a producer's Pu, a consumer's Pp with the X
        // flag): Maxwell has no predicate carry - the native pairing writes the carry flag
        // (writeCC) and reads it back (xmode); see pascal.rs's carry section for the
        // anchors and for what the scan refuses.
        if let Some(form) = super::pascal::carry_role(d) {
            super::pascal::carry_scan(ctx.src, i, &form)?;
            use super::pascal::Carry;
            let guard = (((d.op_or(OP_PG, 7) as u64) & 7) << 16) | (((d.op_or_name("Pg@not", 0) as u64) & 1) << 19);
            match (&form, name) {
                // The WIDE chain's own fold handles its producer's Pu and consumer's Pp.
                (Carry::Producer(_), "imad_wide__RsIR_RIR" | "imad_wide__RRR_RRR" | "imad_wide__RCR_RCR")
                | (Carry::Consumer(_), "imad_wide_x__RsIR_RIR" | "imad_wide_x__RRR_RRR") => {}
                // `IADD3 Rd, Pq, Ra, c[0x0][off], RZ` -> `IADD Rd.CC, Ra, c[0x0][off]`
                // (the u64add61 anchor 0x4c10800005270802).
                (Carry::Producer(_), "iadd3_noimm__RCR_RCR") => {
                    if d.op_or(OP_RC, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the three-source carry add (Rc a register) has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    if d.op_or(OP_SB_BANK, 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry add reads const bank {} - only bank 0 is anchored",
                            name,
                            16 * i,
                            d.op_or(OP_SB_BANK, 0)
                        )));
                    }
                    let w = 0x4c10_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | (super::pascal::cbank_addr61(d.op_or(OP_SB_BANK, 0), u64::from(d.op_or(OP_SB_ADDR, 0)))
                            << 20)
                        | (1 << 47);
                    return Ok(vec![Item::new(w as u128, i, "iadd3.carry->IADD.CC", true)]);
                }
                // `IADD3 Rd, Pq, Ra, Rb, RZ` -> `IADD Rd.CC, Ra, Rb` (the u64add61 anchor
                // 0x5c10800000470206; the carry-only form `IADD RZ.CC, R7, R8` is
                // patch-checked against nvdisasm on a native-layout cubin).
                (Carry::Producer(_), "iadd3_noimm__RRR_RRR") => {
                    if d.op_or(OP_RC, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the three-source carry add (Rc a register) has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    let w = 0x5c10_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | (d.op_or(OP_RB, 255) as u64) << 20
                        | (1 << 47);
                    return Ok(vec![Item::new(w as u128, i, "iadd3.carry->IADD.CC", true)]);
                }
                // `IADD3 Rd, Pq, [-]Ra, imm, RZ` -> `IADD32I Rd.CC, [-]Ra, imm`
                // (u64cadd61 anchor `0x1c12345678970204`; negated `Ra@negate` anchored by
                // `sm61_oracle.py` `IADD32I R19.CC, -R0, 0x4` = `0x1d10000000470013`).
                (Carry::Producer(_), "iadd3_imm__RsIR_RIR") => {
                    if d.op_or(OP_RC, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the three-source carry add (Rc a register) has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    if d.op_or_name("Rc@negate", 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: negated Rc on carry-producing immediate add has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let ra_neg = u64::from(d.op_or_name("Ra@negate", 0) & 1);
                    let w = 0x1c00_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | ((d.op_or(OP_SB, 0) as u64) << 20)
                        | (1 << 52)
                        | (ra_neg << 56);
                    return Ok(vec![Item::new(w as u128, i, "iadd3.carry->IADD32I.CC", true)]);
                }
                // `UIADD3 URd, UPq, URa, imm, URZ` -> `IADD32I R(home).CC, R(home), imm`: the
                // native pairing of this very word's source (mathk61: `IADD32I R21.CC, R21,
                // 0x4`, its `IADD.X R9, RZ, R9` two slots behind) and the u64cadd61 anchor's
                // carry bit (0x1c12345678970204). The homes arithmetic: both registers carry
                // the source's home, as the carry-less form below does.
                (Carry::Producer(_), "uiadd3__URsIUR_RIR") => {
                    if d.op_or(OP_URC, 63) != 63 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the three-source carry add (URc a register) has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    if d.op_or_name("URa@negate", 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the negated carry-producing add has no anchor of its own",
                            name,
                            16 * i
                        )));
                    }
                    let rd = ctx.r(d.op_or(OP_URD, 63))?;
                    let ra = ctx.r(d.op_or(OP_URA, 63))?;
                    let upg = d.op_or(OP_UPG, 7);
                    let pg = if upg == 7 { 7 } else { ctx.p(upg)? };
                    let w = 0x1c00_0000_0000_0000u64
                        | rd as u64
                        | (ra as u64) << 8
                        | (((pg as u64) & 7) << 16)
                        | (((d.op_or(OP_UPG_AT_NOT, 0) as u64) & 1) << 19)
                        | ((d.op_or(OP_SB, 0) as u64) << 20)
                        | (1 << 52);
                    return Ok(vec![Item::new(w as u128, i, "uiadd3.carry->IADD32I.CC", true)]);
                }
                // `LEA Rd, Pq, Ra, c[0x0][off], scale` -> `LEA Rd.CC, Ra, c[0x0][off], scale`
                // (the native mathk61 word 0x4bd7810005270002).
                (Carry::Producer(_), "lea_lo_noimm__RCR_RCR") => {
                    if d.op_or(OP_SB_BANK, 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry LEA reads const bank {} - only bank 0 is anchored",
                            name,
                            16 * i,
                            d.op_or(OP_SB_BANK, 0)
                        )));
                    }
                    let w = 0x4bd0_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | (super::pascal::cbank_addr61(d.op_or(OP_SB_BANK, 0), u64::from(d.op_or(OP_SB_ADDR, 0)))
                            << 20)
                        | ((d.op_or(OP_SCALEU5, 0) as u64) << 39)
                        | (1 << 47)
                        | (7 << 48);
                    return Ok(vec![Item::new(w as u128, i, "lea.carry->LEA.CC", true)]);
                }
                // `LEA Rd, Pq, [-]Ra, Rb, scale` (`lea_lo_noimm__RRR_RRR` carry producer, e.g. PyTorch
                // `sum`/`mean` 0x1010) -> Maxwell `LEA_LO_REG` with `writeCC = 1`, `Pd = PT`.
                (Carry::Producer(_), "lea_lo_noimm__RRR_RRR") => {
                    if ((d.word >> 63) & 1) != 0 || ((d.word >> 80) & 1) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: Rb@negate or hilo!=0 on LEA carry producer has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let w = 0x5bd0_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | (d.op_or(OP_RB, 255) as u64) << 20
                        | ((d.op_or(OP_SCALEU5, 0) as u64) << 39)
                        | (((d.word >> 72) & 1) as u64) << 45
                        | (1 << 47)
                        | (7 << 48);
                    return Ok(vec![Item::new(w as u128, i, "lea.carry->LEA.CC", true)]);
                }
                (Carry::Producer(_), "lea_lo_imm__RuIR_RIR") => {
                    if ((d.word >> 80) & 1) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: hilo!=0 on LEA.IMM carry producer has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let rd = d.op_or(OP_RD, 255);
                    let ra = d.op_or(OP_RA, 255);
                    let pg = d.op_or(OP_PG, 7);
                    let pg_not = ((d.word >> 15) & 1) as u64;
                    let scale = d.op_or(OP_SCALEU5, 0);
                    let ra_neg = ((d.word >> 72) & 1) as u64;
                    let imm = d.op_or(OP_SB, 0) as i32;
                    if (-0x8_0000..=0x7_ffff).contains(&imm) {
                        let w = super::pascal::lower_lea_lo_imm(rd, ra, pg, pg_not, imm as u32, scale, ra_neg, 1);
                        return Ok(vec![Item::new(w as u128, i, "lea.carry->LEA_LO_IMM.CC", true)]);
                    }
                    let temp = ctx.pool(1)?;
                    let mov = super::pascal::lower_mov32i(temp, pg, pg_not, imm as u32);
                    let lea = 0x5bd0_0000_0000_0000u64
                        | (rd as u64 & 0xff)
                        | ((ra as u64 & 0xff) << 8)
                        | guard
                        | ((temp as u64 & 0xff) << 20)
                        | ((scale as u64 & 0x1f) << 39)
                        | ((ra_neg & 1) << 45)
                        | (1 << 47)
                        | (7u64 << 48);
                    return Ok(vec![
                        Item::new(mov as u128, i, "lea.carry->MOV32I+LEA.CC", true),
                        Item::new(lea as u128, i, "lea.carry->MOV32I+LEA.CC", true),
                    ]);
                }
                // `LEA.HI Rd, Pq, Ra, Rb, Rc, scale` -> `LEA.HI Rd.CC, Ra, Rb, Rc, scale`
                // (the LEA_HI_REG class's own writeCC field, patch-checked against
                // nvdisasm on a native-layout cubin; Pd, the Maxwell predicate-write
                // field, stays PT).
                (Carry::Producer(_), "lea_hi_noimm__RRR_RRR") => {
                    let w = 0x5bd8_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | (d.op_or(OP_RB, 255) as u64) << 20
                        | ((d.op_or(OP_SCALEU5, 0) as u64) << 28)
                        | (d.op_or(OP_RC, 255) as u64) << 39
                        | (1 << 47)
                        | (7 << 48);
                    return Ok(vec![Item::new(w as u128, i, "lea.carry->LEA.HI.CC", true)]);
                }
                (Carry::Producer(_), "lea_hi_noimm__RCR_RCR") => {
                    if ((d.word >> 63) & 1) != 0 || ((d.word >> 80) & 1) == 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: Sb@negate or hilo=0 on const-bank LEA.HI carry producer has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let w = super::pascal::lower_lea_hi_const(
                        d.op_or(OP_RD, 255),
                        d.op_or(OP_RA, 255),
                        d.op_or(OP_RC, 255),
                        d.op_or(OP_PG, 7),
                        ((d.word >> 15) & 1) as u64,
                        d.op_or(OP_SB_BANK, 0),
                        d.op_or(OP_SB_ADDR, 0),
                        d.op_or(OP_SCALEU5, 0),
                        ((d.word >> 72) & 1) as u64,
                        0,
                        1,
                    )?;
                    return Ok(vec![Item::new(w as u128, i, "lea.carry->LEA.HI.CC", true)]);
                }
                // `IMAD.X Rd, Ra, Rb, c[0x0][off], Pq` with a zero product ->
                // `IADD.X Rd, RZ, c[0x0][off]` (the u64add61 anchor 0x4c10080005370003; the
                // Ra = RZ form is patch-checked). The rule this replaces put the carry-in
                // predicate into the guard (@P0) and read no carry at all.
                (Carry::Consumer(_), "imad_x__RRC_RRC") => {
                    if d.op_or(OP_RA, 255) != 255 && d.op_or(OP_RB, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry consumer multiplies two registers - the Maxwell carry form has one const-bank source",
                            name,
                            16 * i
                        )));
                    }
                    if d.op_or(OP_SC_BANK, 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry consumer reads const bank {} - only bank 0 is anchored",
                            name,
                            16 * i,
                            d.op_or(OP_SC_BANK, 0)
                        )));
                    }
                    let w = 0x4c10_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (255u64) << 8
                        | guard
                        | (super::pascal::cbank_addr61(d.op_or(OP_SC_BANK, 0), u64::from(d.op_or(OP_SC_ADDR, 0)))
                            << 20)
                        | (1 << 43);
                    return Ok(vec![Item::new(w as u128, i, "imad.x.carry->IADD.X", true)]);
                }
                // `IMAD.X Rd, RZ, RZ, imm, Pq` (zero product + immediate + carry-in, e.g. PyTorch
                // `sum`/`mean` 0x1000 `IMAD.X R6, RZ, RZ, -0x1, P0`) -> `IADD32I.X Rd, RZ, imm`.
                (Carry::Consumer(_), "imad_x__RRsI_RRI") => {
                    if d.op_or(OP_RA, 255) != 255 && d.op_or(OP_RB, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry consumer multiplies two non-zero registers - no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    if ((d.word >> 90) & 1) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: inverted carry-in predicate on IMAD.X has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let w = 0x1c20_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (255u64 << 8)
                        | guard
                        | ((d.op_or(OP_SC, 0) as u64) << 20);
                    return Ok(vec![Item::new(w as u128, i, "imad.x.carry->IADD32I.X", true)]);
                }
                // `IMAD.X Rd, Ra, Rb, Rc, Pq` with a zero product -> `IADD.X Rd, RZ, Rc`
                // (the native mathk61 word 0x5c1008000097ff09).
                (Carry::Consumer(_), "imad_x__RRR_RRR") => {
                    let (ra, rb, rc) = (d.op_or(OP_RA, 255), d.op_or(OP_RB, 255), d.op_or(OP_RC, 255));
                    if ra != 255 && rb != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry consumer multiplies two registers - the Maxwell carry form has one register source",
                            name,
                            16 * i
                        )));
                    }
                    if d.op_or_name("Rc@negate", 0) != 0 || ((d.word >> 90) & 1) != 0 || d.op_or(OP_PU, 7) != 7 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: negated Rc, inverted carry-in, or carry-out on IMAD.X has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let w = 0x5c10_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (255u64) << 8
                        | guard
                        | (rc as u64) << 20
                        | (1 << 43);
                    return Ok(vec![Item::new(w as u128, i, "imad.x.carry->IADD.X", true)]);
                }
                // `IADD3.X Rd, Ra, Rb, Rc, Pq` with one register source -> `IADD.X Rd, RZ,
                // Rb` (the native mathk61 word 0x5c1008000097ff09); the two-source and
                // three-source forms have no native Maxwell carry anchor.
                (Carry::Consumer(_), "iadd3_x_noimm__RRR_RRR") | (Carry::Consumer(_), "iadd3_x_noimm__RUR_RUR") => {
                    if d.op_or(OP_RC, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the three-source carry add (Rc a register) has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    // the mixed class iadd3_x_noimm__RUR_RUR names its first source with
                    // the plain R (a program register, passed through as it is; RZ stays
                    // RZ) and its second with the U (a uniform register, through its home)
                    let ra = d.op_or(OP_RA, 255);
                    let mut rb = d.op_or(OP_RB, 255);
                    if name.ends_with("__RUR_RUR") {
                        let urb = d.op_or(OP_URB, 63);
                        rb = if urb == 63 { 255 } else { ctx.r(urb)? };
                    }
                    // Both sources real: `IADD.X Rd, Ra, Rb` - the native anchor
                    // `IADD.X R7, R3, R5` = 0x5c10080000570307 (u64add61's 64-bit integer
                    // add, its high word reading the carry the IADD.CC low word wrote).
                    // One source real: `IADD.X Rd, RZ, Rb` - the mathk61 anchor
                    // 0x5c1008000097ff09.
                    let (rd, value, other) = if ra == 255 {
                        (d.op_or(OP_RD, 255), rb, 255u32)
                    } else if rb == 255 {
                        (d.op_or(OP_RD, 255), ra, 255u32)
                    } else {
                        (d.op_or(OP_RD, 255), ra, rb)
                    };
                    let w = 0x5c10_0000_0000_0000u64
                        | rd as u64
                        | (value as u64) << 8
                        | guard
                        | (other as u64) << 20
                        | (1 << 43);
                    return Ok(vec![Item::new(w as u128, i, "iadd3.x.carry->IADD.X", true)]);
                }
                // `IADD3.X Rd, Ra, c[bank][addr], RZ, Pp, !PT` (2-input single-carry const-bank add,
                // e.g. PyTorch `layer_norm` 0x170) -> Maxwell `Const_IADD` `IADD.X Rd, Ra, c[bank][addr]`.
                (Carry::Consumer(_), "iadd3_x_noimm__RCR_RCR") => {
                    let pq = ((d.word >> 77) & 7) as u32;
                    let pq_not = ((d.word >> 80) & 1) as u32;
                    let pu = d.op_or(OP_PU, 7);
                    let pv = d.op_or(OP_PV, 7);
                    let pp_not = ((d.word >> 90) & 1) as u32;
                    let invs = ((d.word >> 63) & 1) | ((d.word >> 72) & 1) | ((d.word >> 75) & 1);
                    if d.op_or(OP_RC, 255) != 255
                        || pq != 7
                        || pq_not != 1
                        || pu != 7
                        || pv != 7
                        || pp_not != 0
                        || invs != 0
                    {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: three-source, dual-carry, carry-out, or inverted const-bank IADD3.X has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let bank = d.op_or(OP_SB_BANK, 0);
                    let addr = d.op_or(OP_SB_ADDR, 0);
                    let w = 0x4c10_0800_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | ((super::pascal::cbank_addr61(bank, u64::from(addr)) & 0x3fff) << 20)
                        | ((bank as u64 & 0x1f) << 34);
                    return Ok(vec![Item::new(w as u128, i, "iadd3.x.carry->IADD.X", true)]);
                }
                // `UIADD3.X URd, URa, URb, URc, UPq`: the same two forms in the homes of the
                // uniform registers - `IADD.X Rd, RZ, Rb` (the native mathk61 0x02a8 `IADD.X
                // R9, RZ, R9`, this very word's source) or `IADD.X Rd, Ra, Rb` (u64add61
                // `IADD.X R7, R3, R5`); URc a register refuses as the plain form's does. (The
                // earlier lowering assembled the IADD3 class with its xmode bit, a form no
                // native anchor carries, and the producer above wrote no carry for it.)
                (Carry::Consumer(_), "uiadd3_x__URURUR_URURUR") => {
                    if d.op_or(OP_URC, 63) != 63 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the three-source carry add (URc a register) has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    if d.op_or_name("URa@invert", 0) != 0 || d.op_or_name("URb@invert", 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the inverted carry-consuming add has no anchor of its own",
                            name,
                            16 * i
                        )));
                    }
                    // a uniform register through its home; URZ is RZ
                    let homes = [
                        (d.op_or(OP_URA, 63), "URa"),
                        (d.op_or(OP_URB, 63), "URb"),
                        (d.op_or(OP_URD, 63), "URd"),
                    ]
                    .map(|(u, what)| match u {
                        63 => Ok(255),
                        _ => ctx
                            .r(u)
                            .map_err(|e| Refused(format!("{} at 0x{:x}, {what}: {}", name, 16 * i, e.0))),
                    });
                    let [ra, rb, rd] = match homes {
                        [Ok(ra), Ok(rb), Ok(rd)] => [ra, rb, rd],
                        [Err(e), ..] | [_, Err(e), _] | [.., Err(e)] => return Err(e),
                    };
                    if ra == 255 && rb == 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry consumer adds no register - the form has no anchor",
                            name,
                            16 * i
                        )));
                    }
                    let (value, other) = if ra == 255 {
                        (rb, 255u32)
                    } else if rb == 255 {
                        (ra, 255u32)
                    } else {
                        (ra, rb)
                    };
                    let upg = d.op_or(OP_UPG, 7);
                    let pg = if upg == 7 { 7 } else { ctx.p(upg)? };
                    let w = 0x5c10_0000_0000_0000u64
                        | rd as u64
                        | (value as u64) << 8
                        | (((pg as u64) & 7) << 16)
                        | (((d.op_or(OP_UPG_AT_NOT, 0) as u64) & 1) << 19)
                        | (other as u64) << 20
                        | (1 << 43);
                    return Ok(vec![Item::new(w as u128, i, "uiadd3.x.carry->IADD.X", true)]);
                }
                // `IADD3.X Rd, Ra, imm, Rc, Pq` with Rc = RZ -> `IADD32I.X Rd, Ra, imm`
                // (the u64cadd61 anchor 0x1c20000000170305).
                (Carry::Consumer(_), "iadd3_x_imm__RIR_RIR") => {
                    if d.op_or(OP_RC, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the three-source carry add (Rc a register) has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    if d.op_or_name("Ra@invert", 0) != 0 || d.op_or_name("Rc@invert", 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the inverted carry-consuming add has no anchor of its own",
                            name,
                            16 * i
                        )));
                    }
                    let w = 0x1c00_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | ((d.op_or(OP_SB, 0) as u64) << 20)
                        | (1 << 53);
                    return Ok(vec![Item::new(w as u128, i, "iadd3.x.carry->IADD32I.X", true)]);
                }
                // `LEA.HI.X Rd, Ra, c[0x0][off], Rc, scale, Pq` -> the native mathk61 word
                // 0x1a17018005370003's class and fields.
                (Carry::Consumer(_), "lea_hi_noimm_x__RCR_RCR") => {
                    if d.op_or(OP_SB_BANK, 0) != 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the carry LEA reads const bank {} - only bank 0 is anchored",
                            name,
                            16 * i,
                            d.op_or(OP_SB_BANK, 0)
                        )));
                    }
                    let w = 0x1800_0000_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | (super::pascal::cbank_addr61(d.op_or(OP_SB_BANK, 0), u64::from(d.op_or(OP_SB_ADDR, 0)))
                            << 20)
                        | (d.op_or(OP_RC, 255) as u64) << 39
                        | (7 << 48)
                        | ((d.op_or(OP_SCALEU5, 0) as u64) << 51)
                        | (1 << 57);
                    return Ok(vec![Item::new(w as u128, i, "lea.x.carry->LEA.HI.X", true)]);
                }
                // `LEA.HI.X Rd, Ra, Rb, Rc, scale, Pp` (`lea_hi_noimm_x__RRR_RRR`, e.g. PyTorch
                // `sum`/`mean` 0x1020) -> Maxwell `LEA_HI_REG` with `xmode = 1` (bit 38), `Pd = PT`.
                (Carry::Consumer(_), "lea_hi_noimm_x__RRR_RRR") => {
                    if ((d.word >> 63) & 1) != 0
                        || ((d.word >> 72) & 1) != 0
                        || ((d.word >> 80) & 1) == 0
                        || d.op_or(OP_PU, 7) != 7
                        || ((d.word >> 90) & 1) != 0
                    {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: inverted operand, carry-out Pu, or negated carry-in on LEA.HI.X has no Maxwell lowering",
                            name,
                            16 * i
                        )));
                    }
                    let w = 0x5bd8_0040_0000_0000u64
                        | d.op_or(OP_RD, 255) as u64
                        | (d.op_or(OP_RA, 255) as u64) << 8
                        | guard
                        | (d.op_or(OP_RB, 255) as u64) << 20
                        | ((d.op_or(OP_SCALEU5, 0) as u64) << 28)
                        | (d.op_or(OP_RC, 255) as u64) << 39
                        | (7 << 48);
                    return Ok(vec![Item::new(w as u128, i, "lea.x.carry->LEA.HI.X", true)]);
                }
                // `LEA.HI.X.SX32 Rd, Ra, RZ, scale, Pq`: the high word of (sx(Ra) << scale)
                // is Ra shifted right ARITHMETICALLY by 32 - scale (the identity at both
                // paired anchors: the corpus modulo's scale 25 and the %997 build's 24), so
                // the native Maxwell pairing of the same source (the dbl61 words
                // `SHR R7, R11, 0x7` signed = 0x3829000000770b07 and
                // `IADD.X R7, RZ, R7` = 0x5c1008000077ff07; the %997 pairing shifts by 8
                // both sides) lowers the word: the signed shift, then the carry read.
                (Carry::Consumer(_), "lea_hi_noimm_sx32_x__RRR_RRR") => {
                    if d.op_or(OP_RB, 255) != 255 {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: the sign-extending LEA's second source is a register - the sign word of the sum has no Maxwell anchor",
                            name,
                            16 * i
                        )));
                    }
                    let scale = d.op_or(OP_SCALEU5, 0);
                    if scale == 0 {
                        return Err(Refused(format!(
                            "{} at 0x{:x} shifts by 0 - the sign fill has no single-shift anchor",
                            name,
                            16 * i
                        )));
                    }
                    let rd = d.op_or(OP_RD, 255);
                    let pg = d.op_or(OP_PG, 7);
                    let mut words = vec![super::pascal::lower_shift_imm(
                        rd,
                        d.op_or(OP_RA, 255),
                        pg,
                        1,
                        true,
                        32 - scale,
                    )?];
                    words.push(0x5c10_0000_0000_0000u64 | rd as u64 | (255u64) << 8 | (rd as u64) << 20 | (1 << 43));
                    super::pascal::carry_the_guard(&mut words, pg, d.op_or_name("Pg@not", 0));
                    return Ok(vec![
                        Item::new(words[0] as u128, i, "lea.hi.x.sx32->SHR.S32", true),
                        Item::new(words[1] as u128, i, "lea.hi.x.sx32->IADD.X", true),
                    ]);
                }
                (_, _) => {
                    return Err(Refused(format!(
                        "{} at 0x{:x} carries a predicate carry (P{}) with no Maxwell lowering",
                        name,
                        16 * i,
                        match form {
                            Carry::Producer(p) | Carry::Consumer(p) => p,
                        }
                    )));
                }
            }
        }
        // The constant-bank and immediate families: the Maxwell forms the anchor-verified
        // lowerings build (docs/pascal-plan.md, the runs of 2026-11-28). The Turing `fmt`
        // drops: the 32-bit product is the same signed and unsigned.
        if name == "mov__RC" {
            // the guard's inversion rides bit 15 of the Turing word and bit 19 of the Maxwell
            // one; dropped, `@!P0 MOV R4, c[0x0][0x160]` ran on the wrong side of its compare
            // (the same hole the break round closed on the SHF and LOP32I words, closed here
            // for the constant-bank MOV, the immediate FADD and FRND: the expm1 kernels).
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or(OP_PG_AT_NOT, 0);
            let mut words = vec![super::pascal::lower_mov_const(
                d.op_or(OP_RD, 255),
                pg,
                d.op_or(OP_SB_BANK, 0),
                d.op_or(OP_SB_ADDR, 0),
            )];
            super::pascal::carry_the_guard(&mut words, pg, pg_not);
            return Ok(vec![Item::new(words[0] as u128, i, "mov->bank MOV", true)]);
        }
        if name == "mov__RI" {
            // the guard's inversion rides bit 15 of the Turing word and bit 19 of the
            // Maxwell one; dropped, `@!P0 MOV R4, 0x7fffffff` ran on the wrong side of its
            // compare (the mathk2 round's NaN).
            let w = super::pascal::lower_mov32i(
                d.op_or(OP_RD, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB, 0),
            );
            return Ok(vec![Item::new(w as u128, i, "mov->MOV32I", true)]);
        }
        // The Turing IMAD with register sources - the copy and the product - never lowers to
        // the IMAD class. No anchor of the whole set carries a 0x5a-opcode IMAD word (nvcc
        // emits XMAD and MOV for sm_61, never IMAD), and the word is a race on the GP104: the
        // blk54 round's probe, a native nvcc stream with one IADD3 flipped to the word, read
        // the destination back as Ra*Rb + Rc in 12 of 24 launches and as another value in the
        // other 12 - at nvcc's own stalls, at u = 15 and behind 90 cycles of NOPs alike; the
        // result reaches a fixed-latency reader on no stall. (Announced on a scoreboard and
        // waited by its reader it came right 24 of 24: the word is of variable latency, and
        // the native streams establish no such discipline for it - none carries it.) What a
        // kernel pays for one: block_sum's `w` came out 0x7f82 for 0x80 in every launch, its
        // shared loads addressed past their window (sync 700 on either corpus), and the
        // products of the blk54_mul and blk54_rur kernels read back as other values in 20 of
        // 20 launches each. The rule path refuses the forms below (translate_rule_61) and the
        // emitter refuses the word should any other path make one (finish.rs, prepare61).
        //
        // - The copy `IMAD.MOV.U32 Rd, RZ, RZ, Rc` (the corpus's every `imad__RRR_RRR`) and
        //   its uniform sibling `IMAD.U32 Rd, RZ, RZ, URc` (`imad__RRU_RRU`, the uniform
        //   register in the ordinary one that holds it: block_sum's `w`) are the Maxwell MOV
        //   with the source in Rb, the native mathk61 words `@!P0 MOV R6, R4` =
        //   0x5c98078000480006 (0xac8) and `MOV R4, RZ` = 0x5c9807800ff70004 (0x130). Until
        //   the blk54 round the sibling went out as the IMAD word: the one raw 0x5a word of
        //   either corpus, and the whole of block_sum's fault. A source modifier refuses: the
        //   corpus carries one negate move (`IMAD.MOV R10, RZ, RZ, -R9`, the 129 corpus) and
        //   the MOV names none.
        // - The product-add `Rd = Ra * Rb + Rc` of real registers (`imad__RRR_RRR`,
        //   `imad__RRU_RRU` with its addend in a uniform register, `imad__RUR_RUR` with its
        //   second factor in one) is the XMAD chain, lower_imad_xmad's register form - the
        //   native blk54_mul61 words for `a * b + c`: `XMAD.MRG R0, R6.H1, R0.H1, RZ` =
        //   0x5b007fa800070600, `XMAD R11, R6, R0, R3` = 0x5b0001800007060b and `XMAD.PSL.CBCC
        //   R0, R6.H1, R0.H1, R11` = 0x5b30059800070600 - the chain the RRsI and RsIR forms
        //   already take. The Turing `fmt` drops: the low 32 bits of a product are the same
        //   signed and unsigned. A factor or the destination at RZ refuses (ptxas writes that
        //   as the move, and no anchor carries the XMAD with an RZ operand). A product into
        //   its first factor's register (the accumulator `a = a * b + c`) runs the chain in a
        //   second register of the pool and moves the result home: the chain's last word
        //   reads that factor, and the first has written the destination by then.
        if matches!(name, "imad__RRR_RRR" | "imad__RRU_RRU" | "imad__RUR_RUR") {
            // the operand the class names with a U is the uniform register, in the ordinary
            // one that holds it (URZ is RZ)
            let home = |u: u32| -> Result<u32, Refused> { if u == 63 { Ok(255) } else { ctx.r(u) } };
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or_name("Pg@not", 0);
            let (rd, ra) = (d.op_or(OP_RD, 255), d.op_or(OP_RA, 255));
            let rb = if name == "imad__RUR_RUR" {
                home(d.op_or(OP_URB, 63))?
            } else {
                d.op_or(OP_RB, 255)
            };
            let rc = if name == "imad__RRU_RRU" {
                home(d.op_or(OP_URC, 63))?
            } else {
                d.op_or(OP_RC, 255)
            };
            let neg_rc = d.op_or_name("Rc@negate", 0) != 0 || d.op_or_name("URc@negate", 0) != 0;
            let mov = |rd: u32, rb: u32| {
                0x5c98000000000000u64
                    | (15u64 << 39)
                    | u64::from(rd)
                    | ((pg as u64 & 7) << 16)
                    | (((d.word >> 15) & 1) as u64) << 19
                    | (u64::from(rb) << 20)
            };
            if ra == 255 && rb == 255 {
                if neg_rc {
                    // `IMAD.MOV Rd, RZ, RZ, -Rc` -> `IADD Rd, -Rc, RZ`
                    // (sm_61 oracle `neg.s32`: `IADD R7, -R0, RZ` = 0x5c1200000ff70007,
                    // PSign[48..49]=2 negates Ra, Rb=RZ).
                    let guard = ((pg as u64 & 7) << 16) | (((d.word >> 15) & 1) as u64) << 19;
                    let w = 0x5c12_0000_0ff0_0000u64 | guard | u64::from(rd) | (u64::from(rc) << 8);
                    return Ok(vec![Item::new(w as u128, i, "imad.mov.neg->IADD", true)]);
                }
                return Ok(vec![Item::new(mov(rd, rc) as u128, i, "imad->MOV", true)]);
            }
            if neg_rc {
                return Err(Refused(format!(
                    "{} at 0x{:x} negates its source (the addend) - the Maxwell XMAD names no negate and no anchor word carries one",
                    name,
                    16 * i
                )));
            }
            if ra == 255 || rb == 255 || rd == 255 {
                return Err(Refused(format!(
                    "{} at 0x{:x} multiplies or writes RZ - ptxas writes that as the move, and no anchor carries the XMAD with an RZ operand",
                    name,
                    16 * i
                )));
            }
            // the chain carries the predicate but not its inversion (carry_the_guard)
            if rd == ra {
                let pair = ctx.pool(2)?;
                let mut words =
                    super::pascal::lower_imad_xmad(pair, ra, rc, pair + 1, pg, super::pascal::BSource::Register(rb));
                super::pascal::carry_the_guard(&mut words, pg, pg_not);
                words.push(mov(rd, pair));
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "imad->XMAD chain+MOV", true))
                    .collect());
            }
            let rt = ctx.pool(1)?;
            let mut chain = super::pascal::lower_imad_xmad(rd, ra, rc, rt, pg, super::pascal::BSource::Register(rb));
            super::pascal::carry_the_guard(&mut chain, pg, pg_not);
            return Ok(chain
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad->XMAD chain", true))
                .collect());
        }
        if name == "imad__RCR_RCR" || name == "imad__RRC_RRC" {
            // RCR: Rd = Ra * c[bank] + Rc (the multiply's second source is the bank word);
            // RRC: Rd = Ra * Rb + c[bank] (the bank is the addend, which the Maxwell XMAD's
            // register-only addend position first moves into the pool's second register).
            // The merge takes the pool's first. The Turing `fmt` drops: the 32-bit product
            // is the same signed and unsigned.
            // When `rd == ra`, `lower_imad_xmad`'s second word (`XMAD dst, ra, b, rc`) would
            // overwrite `ra.H1` before the third word (`XMAD.PSL.CBCC dst, ra.H1, rt.H1, dst`)
            // reads it (caught on GTX 1070 in PyTorch IntDivider `IMAD R4, R4, c[0x0][0x16c], R3`).
            // Compute into a pool temp and MOV to `rd` at the end when `rd == ra`!
            if d.op_or_name("Rc@negate", 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: negated Rc addend has no sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or_name("Pg@not", 0);
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            let mut words: Vec<u64> = Vec::with_capacity(5);
            let (dst, rc, rt, b) = if name == "imad__RCR_RCR" {
                let rc = d.op_or(OP_RC, 255);
                let b = super::pascal::BSource::Bank(d.op_or(OP_SB_BANK, 0), d.op_or(OP_SB_ADDR, 0));
                if rd == ra && rd != 255 {
                    let pair = ctx.pool(2)?;
                    (pair, rc, pair + 1, b)
                } else {
                    (rd, rc, ctx.pool(1)?, b)
                }
            } else {
                let pair = ctx.pool(2)?;
                words.push(super::pascal::lower_mov_const(
                    pair + 1,
                    pg,
                    d.op_or(OP_SC_BANK, 0),
                    d.op_or(OP_SC_ADDR, 0),
                ));
                let dst = if rd == ra && rd != 255 { pair + 1 } else { rd };
                (
                    dst,
                    pair + 1,
                    pair,
                    super::pascal::BSource::Register(d.op_or(OP_RB, 255)),
                )
            };
            // the whole sequence runs under the source's own guard, the const move included
            // (the inversion too: carry_the_guard)
            words.extend(super::pascal::lower_imad_xmad(dst, ra, rc, rt, pg, b));
            if dst != rd {
                words.push(0x5c98_0780_0000_0000u64 | rd as u64 | ((pg as u64 & 7) << 16) | ((dst as u64) << 20));
            }
            super::pascal::carry_the_guard(&mut words, pg, pg_not);
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad->XMAD chain", true))
                .collect());
        }
        // The SHF records: one lowering, one place (pascal.rs's lower_shf, the case analysis
        // beside the builders it drives - the DECISIONS-413 lesson's merge, after a widening
        // of the earlier two copies went into the uniform entry block, dead code). This side
        // keeps only the register homes: the uniform record's UR fields map through Ctx, the
        // plain record's own fields are the words'.
        // The register-amount funnel shift (`shf__RRR_RRR` - only mathk's corpus words
        // carry it): the amount lives in Rb, one half in Ra or Rc with the other at RZ.
        if name == "shf__RRR_RRR" {
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or(OP_PG_AT_NOT, 0);
            let taken = super::pascal::lower_shf(
                name,
                16 * i,
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RC, 255),
                d.op_or(OP_RB, 255),
                0,
                pg,
                d.op_or(crate::generated::fields::OP_CW, 0),
                d.op_or(crate::generated::fields::OP_FMT, 0),
                d.op_or(crate::generated::fields::OP_DIR, 0),
                d.op_or(crate::generated::fields::OP_HILO, 0),
            )?;
            if let Some((w, what)) = taken {
                let mut words = vec![w];
                super::pascal::carry_the_guard(&mut words, pg, pg_not);
                return Ok(vec![Item::new(words[0] as u128, i, what, true)]);
            }
            // dir 0, hilo 0: the low word of the left shift - the rule path's funnel.
        }
        // Constant-bank funnel shift (`shf__RCR_RCR`, e.g. PyTorch IntDivider `SHF.R.U32.HI Rd, RZ, c[0x0][...], Rc`):
        // load the shift amount into a borrowed temporary and delegate to `lower_shf`.
        if name == "shf__RCR_RCR" {
            let rt = ctx.pool(1)?;
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u32;
            let bank = d.op_or(OP_SB_BANK, 0);
            let addr = d.op_or(OP_SB_ADDR, 0);
            let mut mov = vec![super::pascal::lower_mov_const(rt, pg, bank, addr)];
            super::pascal::carry_the_guard(&mut mov, pg, pg_not);
            let taken = super::pascal::lower_shf(
                name,
                16 * i,
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RC, 255),
                rt,
                0,
                pg,
                d.op_or(crate::generated::fields::OP_CW, 0),
                d.op_or(crate::generated::fields::OP_FMT, 0),
                d.op_or(crate::generated::fields::OP_DIR, 0),
                d.op_or(crate::generated::fields::OP_HILO, 0),
            )?;
            if let Some((w, what)) = taken {
                let mut shift = vec![w];
                super::pascal::carry_the_guard(&mut shift, pg, pg_not);
                return Ok(vec![
                    Item::new(mov[0] as u128, i, "shf-cbank->MOV", true),
                    Item::new(shift[0] as u128, i, what, true),
                ]);
            }
            return Err(Refused(format!(
                "shf__RCR_RCR at 0x{:x}: left-low funnel shift with constant-bank amount has no Maxwell lowering",
                16 * i
            )));
        }
        // Zero-register CS2R (`CS2R Rd, SRZ`, 32-bit or 64-bit): Maxwell CS2R has no 64-bit sz.
        if name == "cs2r_" && d.op_or_name("SRa", 0) == 255 {
            let rd = d.op_or(OP_RD, 255);
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u64;
            let is_64 = ((d.word >> 80) & 1) != 0;
            let words = super::pascal::lower_cs2r_srz(rd, pg, pg_not, is_64)?;
            return Ok(words
                .into_iter()
                .map(|w| Item::new(w as u128, i, "cs2r-srz->MOV32I", true))
                .collect());
        }
        // Immediate permute (`prmt__RuIR_RIR`) -> Maxwell `Imm_PRMT`.
        if name == "prmt__RuIR_RIR" {
            let w = super::pascal::lower_prmt_imm(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RC, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB, 0),
                ((d.word >> 72) & 0x7) as u32,
            )?;
            return Ok(vec![Item::new(w as u128, i, "prmt->Imm_PRMT", true)]);
        }
        // The uniform constant shift: with the funnel's low half at RZ it is the plain
        // shift of the stand-in register (the compiler pairing of block_sum anchors it).
        if name == "ushf__URuIUR_URIR" || name == "shf__RuIR_RIR" {
            let (ura, urd, urc, upg) = if name == "ushf__URuIUR_URIR" {
                (
                    d.op_or(OP_URA, 63),
                    d.op_or(OP_URD, 63),
                    d.op_or(OP_URC, 63),
                    d.op_or(OP_UPG, 7),
                )
            } else {
                (
                    d.op_or(OP_RA, 63),
                    d.op_or(OP_RD, 63),
                    d.op_or(OP_RC, 63),
                    d.op_or(OP_PG, 7),
                )
            };
            let is_uniform = name == "ushf__URuIUR_URIR";
            let rd = if urd == 63 {
                255
            } else if is_uniform {
                ctx.r(urd)?
            } else {
                urd
            };
            let rc = if urc == 63 {
                255
            } else if is_uniform {
                ctx.r(urc)?
            } else {
                urc
            };
            let ra = if ura == 63 {
                255
            } else if is_uniform {
                ctx.r(ura)?
            } else {
                ura
            };
            let pg = if upg == 7 {
                7
            } else if is_uniform {
                ctx.p(upg)?
            } else {
                upg
            };
            let pg_not = if is_uniform {
                d.op_or(OP_UPG_AT_NOT, 0)
            } else {
                d.op_or(OP_PG_AT_NOT, 0)
            };
            let (w, what) = super::pascal::lower_shf(
                name,
                16 * i,
                rd,
                ra,
                rc,
                255,
                d.op_or(OP_SB, 0),
                pg,
                0,
                d.op_or(crate::generated::fields::OP_FMT, 0),
                d.op_or(crate::generated::fields::OP_DIR, 0),
                d.op_or(crate::generated::fields::OP_HILO, 0),
            )?
            .expect("the immediate-amount SHF lowers or refuses, it has no rule-path form");
            let mut words = vec![w];
            super::pascal::carry_the_guard(&mut words, pg, pg_not);
            return Ok(vec![Item::new(words[0] as u128, i, what, true)]);
        }
        // Verified LIFO convergence-barrier lowering (BSSY/BREAK/BSYNC -> PBK/BRK/SSY/SYNC
        // and folded BRA after BREAK -> NOP), produced by `plan_barriers61`.
        if let Some(action) = ctx.barriers61.actions.get(&i).copied() {
            match action {
                super::pascal::BarrierAction61::Ssy => {
                    let (w, target) =
                        super::pascal::lower_bssy(d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0), d.op_or(OP_SA, 0))?;
                    let mut item = Item::new(w as u128, i, "bssy->SSY", true);
                    item.target = Some(target);
                    return Ok(vec![item]);
                }
                super::pascal::BarrierAction61::Pbk => {
                    let (w, target) =
                        super::pascal::lower_pbk(d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0), d.op_or(OP_SA, 0))?;
                    let mut item = Item::new(w as u128, i, "bssy->PBK", true);
                    item.target = Some(target);
                    return Ok(vec![item]);
                }
                super::pascal::BarrierAction61::Sync => {
                    if d.op_or(OP_PG, 7) != 7 || d.op_or(OP_PG_AT_NOT, 0) != 0 {
                        return Err(Refused(format!(
                            "predicated BSYNC at 0x{:x} is not lowered on sm_61",
                            16 * i
                        )));
                    }
                    let w = super::pascal::lower_bsync();
                    return Ok(vec![Item::new(w as u128, i, "bsync->SYNC", true)]);
                }
                super::pascal::BarrierAction61::BrkPop => {
                    let w = super::pascal::lower_brk(7, 0)?;
                    return Ok(vec![Item::new(w as u128, i, "bsync->BRK", true)]);
                }
                super::pascal::BarrierAction61::BrkBreak { pg, pg_not } => {
                    let w = super::pascal::lower_brk(pg, pg_not)?;
                    return Ok(vec![Item::new(w as u128, i, "break->BRK", true)]);
                }
                super::pascal::BarrierAction61::FoldedBraNop => {
                    return Ok(vec![Item::new(super::finish::NOP61, i, "bra(break)->NOP", true)]);
                }
            }
        }
        // Fallback for BSSY/BSYNC in unreachable code without BREAK (already checked in plan_barriers61).
        if name == "bssy_" {
            let (w, target) =
                super::pascal::lower_bssy(d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0), d.op_or(OP_SA, 0))?;
            let mut item = Item::new(w as u128, i, "bssy->SSY", true);
            item.target = Some(target);
            return Ok(vec![item]);
        }
        if name == "bsync_" {
            if d.op_or(OP_PG, 7) != 7 || d.op_or(OP_PG_AT_NOT, 0) != 0 {
                return Err(Refused(format!(
                    "predicated BSYNC at 0x{:x} is not lowered on sm_61",
                    16 * i
                )));
            }
            let w = super::pascal::lower_bsync();
            return Ok(vec![Item::new(w as u128, i, "bsync->SYNC", true)]);
        }
        // The uniform-addressed RED: the word decodes as red_uniform__RaRZ (warp_sum's
        // `[UR4], R4`, nvdisasm) while the address lives in the uniform-register pair
        // URn:URn+1 - the bits sit at [64-69] of the 88-bit record. Pascal has no uniform
        // registers; the lowering is the native Maxwell pairing (the native build of the
        // same source: the pair in two adjacent registers, then the register-address RED -
        // `MOV R2, c[..]; MOV R3, c[..]; RED.E.ADD.F32.FTZ.RN [R2], R7`): the UR homes move
        // into an adjacent pool pair (the RED reads the 64-bit address from [Ra:Ra+1], and
        // two unrelated homes need not be adjacent), and the red__RaNonRZ -> RED rule
        // carries the value, the op, the size and the predicate - the two source classes
        // name those fields at the same record positions (checked field by field), the
        // address slot is overwritten with the pair. The offset (the observed words carry
        // 0) refuses.
        if name == "red_uniform__RaRZ" {
            let urc = d
                .op(crate::generated::fields::OP_RA_URC)
                .unwrap_or(((d.word >> 64) & 0x3f) as u32); // the Ra_URc bits [64-69]
            let offset = d.op_or(OP_RA_OFFSET, 0);
            if offset != 0 {
                return Err(Refused(
                    "the uniform-addressed RED with a non-zero offset: the sequence needs the offset add first".into(),
                ));
            }
            let r_lo = ctx.r(urc)?;
            let r_hi = ctx.r(urc + 1)?;
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or(OP_PG_AT_NOT, 0);
            let pair = ctx.pool(2)?;
            // the address pair copies: IADD3 pair, r_lo, RZ, RZ (the register IADD3 the
            // iadd_test native word verified: base 0x5cc, Pg at [16-18], Pg@not at [19],
            // Rb [20-27], Rc [39-46])
            let iadd3 = |rd: u32, ra: u32| -> u64 {
                0x5cc0000000000000u64
                    | rd as u64
                    | (ra as u64) << 8
                    | ((pg as u64 & 7) << 16)
                    | ((pg_not as u64 & 1) << 19)
                    | (255 << 20)
                    | (255 << 39)
            };
            let mut words = vec![iadd3(pair, r_lo), iadd3(pair + 1, r_hi)];
            // the rule of the register-address sibling: it moves every field the two
            // classes share and pins the size to the anchored values
            let rule_idx = rule::find_rule_61("red__RaNonRZ", "RED")
                .ok_or_else(|| Refused("the red__RaNonRZ -> RED rule is missing".into()))?;
            let out = match rule::apply_61(rule_idx, d.word, &|u| ctx.r(u).ok(), &|q| ctx.p(q).ok()) {
                rule::Applied::Word(word) => word,
                rule::Applied::NotAllowed => {
                    return Err(Refused(
                        "the RED carries a size or op the sm_61 anchors do not have".into(),
                    ));
                }
                rule::Applied::NoRegister(u) => return Err(super::context::no_register(u)),
                rule::Applied::NoPredicate(q) => return Err(super::context::no_predicate(q)),
            };
            // the address slot: the field covering bits [8-15] of the target word
            let out = crate::field::put61(2, out, pair as u64) as u64;
            words.push(out);
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "red-uniform->RED+pair", true))
                .collect());
        }
        // The Turing barrier-state clear before the strong atomics: the native Maxwell
        // build of the same source emits only the RED - the lower is the corpus NOP.
        if name == "bmov_clear__Rd" {
            let mut words = vec![super::pascal::lower_bmov_clear(d.op_or(OP_RD, 255))?];
            super::pascal::carry_the_guard(&mut words, d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0));
            return Ok(vec![Item::new(words[0] as u128, i, "bmov->NOP", true)]);
        }
        // The wide-immediate LOP3: the LUT folds into the LOP32I op (the even-bit map of
        // lower_lop32i); a three-input LOP3 or a table beyond AND/OR/XOR/PASS_B refuses.
        // A word that also writes a predicate (the `LOP3.LUT P0, RZ, R9, 0x1f, RZ, 0xc0`
        // lane-mask idiom) goes to the Imm_LOP .NZ form - LOP32I has no predicate
        // destination, and the earlier lowering dropped the write there, leaving the
        // following `@P0 EXIT` to read whatever the register held (the G1 rerun: warp_sum
        // ALL ZERO). The trailing predicate Pp (PT on the corpus words) refuses other
        // values: the Maxwell form writes one predicate.
        if name == "lop3_lut__RuIR_RIR" {
            let pd = d.op_or(OP_PU, 7);
            if pd != 7 {
                if d.op_or(OP_PP, 7) != 7 {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: the trailing predicate write is not PT - the lowering writes one predicate",
                        d.name,
                        16 * i
                    )));
                }
                let rd = d.op_or(OP_RD, 255);
                let imm = d.op_or(OP_SB, 0);
                // the pool temp only when the two-word form needs a result register the
                // source does not name (the single-word .NZ form takes none)
                let temp = if rd == 255 && imm >= 1 << 19 { ctx.pool(1)? } else { 255 };
                let words = super::pascal::lower_lop_pred(
                    pd,
                    rd,
                    d.op_or(OP_RA, 255),
                    d.op_or(OP_RC, 255),
                    d.op_or(OP_PG, 7),
                    d.op_or(OP_PG_AT_NOT, 0),
                    imm,
                    d.op_or(OP_IMM8, 0),
                    temp,
                )?;
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "lop3->LOP.NZ", true))
                    .collect());
            }
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            let rc = d.op_or(OP_RC, 255);
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or(OP_PG_AT_NOT, 0);
            let imm = d.op_or(OP_SB, 0);
            let lut = d.op_or(OP_IMM8, 0);
            if rc == 255
                && let Ok(w) = super::pascal::lower_lop32i(rd, ra, rc, pg, imm, lut)
            {
                let mut words = vec![w];
                super::pascal::carry_the_guard(&mut words, pg, pg_not);
                return Ok(vec![Item::new(words[0] as u128, i, "lop3->LOP32I", true)]);
            }
            // Three-input or general LUT with immediate (`LOP3.LUT Rd, Ra, imm32, Rc, lut`,
            // e.g. PyTorch `gelu` 0x660 `0xb8`): materialize `imm32` into a pool temp and emit
            // Maxwell register `LOP3.LUT` (`0x5be0_0000_0000_0000`).
            let temp = ctx.pool(1)?;
            let mov = super::pascal::lower_mov32i(temp, pg, pg_not as u64, imm);
            let lop3 = super::pascal::lower_lop3_reg(rd, ra, temp, rc, pg, pg_not as u64, lut);
            return Ok(vec![
                Item::new(mov as u128, i, "lop3->MOV32I+LOP3", true),
                Item::new(lop3 as u128, i, "lop3->MOV32I+LOP3", true),
            ]);
        }
        // Predicate-to-register with immediate mask (`P2R Rd, PR, Ra, imm`, class `p2r__RsIR_RIR`,
        // e.g. PyTorch `rsqrt` 0x440) -> Maxwell `Imm_P2R` (or `MOV32I + P2R` when `imm > 0x7ffff`).
        if name == "p2r__RsIR_RIR" {
            let imm = d.op_or(OP_SB, 0);
            let temp = if imm > 0x7_ffff { ctx.pool(1)? } else { 255 };
            let words = super::pascal::lower_p2r_imm(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                imm,
                ((d.word >> 76) & 3) as u32,
                temp,
            );
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "p2r->Imm_P2R", true))
                .collect());
        }
        // `LOP3.LUT Rd, RZ, Rb, RZ, 0x33, !PT` (bitwise NOT of Rb; e.g. k_basic.129 mathk
        // 0x730/0x740): the sm_61 rule pins Pp@not=0 so `!PT` refuses, while the sm_61 oracle
        // lowers `@P0 not.b32` directly to `@P0 LOP.PASS_B Rd, RZ, ~Rb` (0x5c4707000060ff06).
        if name == "lop3_lut__RRR_RRR"
            && d.op_or(OP_PU, 7) == 7
            && d.op_or(OP_PP, 7) == 7
            && d.op_or(OP_IMM8, 0) == 0x33
        {
            let guard = ((d.op_or(OP_PG, 7) as u64 & 7) << 16) | ((d.op_or(OP_PG_AT_NOT, 0) as u64 & 1) << 19);
            let rd = u64::from(d.op_or(OP_RD, 255));
            let rb = u64::from(d.op_or(OP_RB, 255));
            let w = 0x5c47_0700_0000_ff00u64 | guard | rd | (rb << 20);
            return Ok(vec![Item::new(w as u128, i, "lop3.not->LOP.PASS_B", true)]);
        }
        // The Turing __syncthreads (bar__SYNC): the native sm_61 build of the same source
        // emits BAR.SYNC 0x0 AND MEMBAR.CTA (the k_basic.sm61 block_sum words at 0xc8/
        // 0xd0 and 0x148/0x150). The barrier alone does not order the shared-memory
        // writes the program made before it against the reads after it: without the
        // fence the reduction loop's s[t + w] reads raced the other threads' s[t]
        // writes and the kernel faulted nondeterministically (the G1 round: sync 700/
        // 716, alternating with the racing values' alignment). The BAR word is the
        // rule's own anchored form (0xf0a81b8000070000, the guard riding Pg), the
        // MEMBAR the native's 0xef98000000070000 under the same guard; the barrier id
        // and the thread count refuse anything but the corpus's zero.
        if name == "bar__SYNC_II_optionalCount_II" {
            if d.op_or(OP_SB, 0) != 0 || d.op_or(OP_SC, 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: the barrier id and the thread count lower only as zero (the corpus's __syncthreads)",
                    d.name,
                    16 * i
                )));
            }
            let guard = ((d.op_or(OP_PG, 7) as u64) & 7) << 16 | ((d.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 19;
            let words = vec![0xf0a8_1b80_0000_0000u64 | guard, 0xef98_0000_0000_0000u64 | guard];
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "bar.sync->BAR+MEMBAR", true))
                .collect());
        }
        // The scaled shared accesses ([R7.X4] - every __shared__ array indexed by
        // threadIdx): the Maxwell word has no stride field and the rule drops the scaling,
        // so the address register went in raw and the 32-bit access landed at `t` bytes
        // into the window (the G1 rerun: block_sum's CUDA_ERROR_MISALIGNED_ADDRESS). The
        // scaled words lower by hand (lower_shared_scaled: the temp, the SHL, the access
        // on it); the unscaled ones fall through to the rule, whose conv 9 carries the
        // size. The X8/X16 strides have no anchor and refuse.
        // Memory barrier (`MEMBAR.{SC|ALL}.{CTA|GPU|SYS}`, class `membar_`, e.g. PyTorch
        // `sum`/`mean`/`amax` 0xaa50 `MEMBAR.SC.GPU`) -> Maxwell `MEMBAR.CTA` (`0xef98000000070000`),
        // `MEMBAR.GL.IVALLD` (`0xef98000000070101`), `MEMBAR.SYS.IVALLD` (`0xef98000000070201`),
        // anchored by `sm61_oracle.py`.
        if name == "membar_" {
            let sco = d.op_or_name("sco", 7);
            let sem = d.op_or_name("sem", 3);
            let mmio = d.op_or_name("mmio", 1);
            if mmio != 0 || sem > 2 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unsupported mmio/sem ({}/{}) on sm_61",
                    d.name,
                    16 * i,
                    mmio,
                    sem
                )));
            }
            let level_ivall: u64 = match sco {
                0 => 0x0000, // CTA -> MEMBAR.CTA
                2 => 0x0101, // GPU -> MEMBAR.GL.IVALLD
                3 => 0x0201, // SYS -> MEMBAR.SYS.IVALLD
                _ => {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: unsupported membar scope {} on sm_61",
                        d.name,
                        16 * i,
                        sco
                    )));
                }
            };
            let guard = ((d.op_or(OP_PG, 7) as u64) & 7) << 16 | (((d.word >> 15) & 1) as u64) << 19;
            let w = 0xef98_0000_0000_0000u64 | guard | level_ivall;
            return Ok(vec![Item::new(w as u128, i, "membar->MEMBAR", true)]);
        }
        // Unscaled shared loads/stores (`lds__uImmOffset`, `lds__sImmOffset`, `sts__uImmOffset`,
        // `sts__sImmOffset`) with 64/128-bit widths (`sz ∈ {5, 6, 13, 14}`, e.g. `layer_norm`
        // 0x2f50 `LDS.U.64 R4, [RZ]`): the pre-computed rule only accepts 32-bit `U.32`/`32`.
        if matches!(
            name,
            "lds__uImmOffset" | "lds__sImmOffset" | "sts__uImmOffset" | "sts__sImmOffset"
        ) && d.op_or(OP_STRIDE, 0) == 0
        {
            let sz = d.op_or(OP_SZ, 0);
            let is_load = name.starts_with("lds");
            if (is_load && matches!(sz, 4 | 5 | 6 | 13 | 14)) || (!is_load && matches!(sz, 5 | 6)) {
                let size = super::pascal::shared_size(sz, is_load)?;
                let guard = ((d.op_or(OP_PG, 7) as u64) & 7) << 16 | (((d.word >> 15) & 1) as u64) << 19;
                let ra = d.op_or(OP_RA, 255) as u64;
                let offset = d.op_or(OP_RA_OFFSET, 0) as u64;
                let w = if is_load {
                    let size_bits =
                        ((size >> 3) & 1) << 50 | ((size >> 2) & 1) << 49 | ((size >> 1) & 1) << 48 | (size & 1) << 44;
                    0xef48_0000_0000_0000u64
                        | (d.op_or(OP_RD, 255) as u64)
                        | (ra << 8)
                        | guard
                        | ((offset & 0xff_ffff) << 20)
                        | size_bits
                } else {
                    0xef58_0000_0000_0000u64
                        | (d.op_or(OP_RB, 255) as u64)
                        | (ra << 8)
                        | guard
                        | ((offset & 0xff_ffff) << 20)
                        | ((size & 7) << 48)
                };
                return Ok(vec![Item::new(w as u128, i, "shared->LDS/STS", true)]);
            }
        }
        if (name == "lds__sImmOffset" || name == "sts__sImmOffset") && d.op_or(OP_STRIDE, 0) != 0 {
            let stride = d.op_or(OP_STRIDE, 0);
            if !matches!(stride, 1..=3) {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unsupported shared stride {}",
                    d.name,
                    16 * i,
                    stride
                )));
            }
            let temp = ctx.pool(1)?;
            let words = super::pascal::lower_shared_scaled(
                name == "lds__sImmOffset",
                d.op_or(OP_RD, 255),
                d.op_or(OP_RB, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_PG, 7),
                d.op_or(OP_PG_AT_NOT, 0),
                d.op_or(OP_RA_OFFSET, 0) as u64,
                d.op_or(OP_SZ, 0),
                stride,
                temp,
            )?;
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "shared-stride->SHL+access", true))
                .collect());
        }
        // The immediate three-input add: the third source at RZ (the observed words) lowers
        // to the single IADD32I; a real third source refuses until the register-IADD3 wiring.
        if name == "iadd3_imm__RsIR_RIR" {
            if d.op_or_name("Rc@negate", 0) != 0 || d.op_or(OP_PV, 7) != 7 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: negated Rc or second carry output Pv has no sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            let rt = ctx.pool(1)?;
            let words = super::pascal::lower_iadd3_imm(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RC, 255),
                d.op_or(OP_RA_AT_NEGATE, 0),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB, 0),
                rt,
            );
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "iadd3->IADD32I", true))
                .collect());
        }
        // The immediate multiply-adds. RRsI carries the immediate as the ADDEND (Sc, the
        // class's own reading - nvdisasm prints `IMAD.MOV.U32 R13, RZ, RZ, 0x4` and the
        // trailing value adds: Rd = Ra * Rb + Sc); RsIR as the second multiply source (Sb:
        // Rd = Ra * Sb + Rc). Until this round both lowered with the immediate in the XMAD's
        // multiply position, so an RRsI word computed Ra * imm + Rb - for the constant moves
        // (the corpus's every RRsI: `IMAD.MOV.U32 R13, RZ, RZ, 0x4`) 0 instead of the
        // constant, every wide address multiply multiplied by nothing, and every thread of
        // mathk read x[0] (the mathk2 round's GPU probes: y=|x| gave 0, y=i gave the right
        // index, y=address gave the pointer unmultiplied). The Maxwell has no addend
        // immediate, so the roles lower differently:
        // - RRsI with both multiply sources at RZ (the constant move) is the MOV32I the
        //   native pairing itself uses for constants (mathk61 0x930 `MOV32I R9, 0x3aaf85ed`
        //   = 0x0103aaf85ed7f009, quadMask 15); the Turing `fmt` drops (a 32-bit copy is the
        //   same signed and unsigned).
        // - RRsI with a real multiply source moves the immediate into a register (MOV32I)
        //   and runs the register chain against it: Rd = Ra * Rb + imm (k_pair_bits' only
        //   shape; the chain is the anchored register form).
        // - RsIR keeps the immediate in the B position - there it IS the multiplier
        //   (Rd = Ra * imm + Rc), which is what the two-instruction form computes.
        if name == "imad__RRsI_RRI" {
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u64;
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            let rb = d.op_or(OP_RB, 255);
            let imm = d.op_or(OP_SC, 0);
            let words = if ra == 255 || rb == 255 {
                vec![super::pascal::lower_mov32i(rd, pg, pg_not, imm)]
            } else if rd == ra {
                let pair = ctx.pool(2)?;
                let mut w = vec![super::pascal::lower_mov32i(pair, pg, pg_not, imm)];
                w.extend(super::pascal::lower_imad_xmad(
                    pair,
                    ra,
                    pair,
                    pair + 1,
                    pg,
                    super::pascal::BSource::Register(rb),
                ));
                w.push(0x5c98_0780_0000_0000u64 | rd as u64 | ((pg as u64 & 7) << 16) | ((pair as u64) << 20));
                super::pascal::carry_the_guard(&mut w, pg, pg_not as u32);
                w
            } else {
                let pair = ctx.pool(2)?;
                let mut w = vec![super::pascal::lower_mov32i(pair, pg, pg_not, imm)];
                w.extend(super::pascal::lower_imad_xmad(
                    rd,
                    ra,
                    pair,
                    pair + 1,
                    pg,
                    super::pascal::BSource::Register(rb),
                ));
                super::pascal::carry_the_guard(&mut w, pg, pg_not as u32);
                w
            };
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad->MOV32I/XMAD chain", true))
                .collect());
        }
        if name == "imad__RsIR_RIR" {
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or_name("Pg@not", 0);
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            let rc = d.op_or(OP_RC, 255);
            let imm = d.op_or(OP_SB, 0);
            let neg_rc = d.op_or_name("Rc@negate", 0) != 0;
            let guard = ((pg as u64 & 7) << 16) | ((pg_not as u64 & 1) << 19);
            let neg_iadd = |dst: u32, src: u32| -> u64 {
                0x5c12_0000_0ff0_0000u64 | guard | u64::from(dst) | (u64::from(src) << 8)
            };
            let mut words = if imm <= 0xffff {
                if rd == ra || neg_rc {
                    let dst = ctx.pool(1)?;
                    let mut w = Vec::with_capacity(3);
                    let addend = if neg_rc {
                        w.push(neg_iadd(dst, rc));
                        dst
                    } else {
                        rc
                    };
                    let mut chain =
                        super::pascal::lower_imad_xmad(dst, ra, addend, 0, pg, super::pascal::BSource::Immediate(imm));
                    // The final XMAD.PSL reads intact ra.H1 and writes rd directly.
                    let last = chain.last_mut().unwrap();
                    *last = (*last & !0xff) | u64::from(rd);
                    w.extend(chain);
                    w
                } else {
                    super::pascal::lower_imad_xmad(rd, ra, rc, 0, pg, super::pascal::BSource::Immediate(imm))
                }
            } else if rd == ra || neg_rc {
                let t = ctx.pool(3)?;
                let (imm_reg, mrg_tmp, dst) = (t, t + 1, t + 2);
                let mut w = vec![super::pascal::lower_mov32i(imm_reg, pg, u64::from(pg_not), imm)];
                let addend = if neg_rc {
                    w.push(neg_iadd(dst, rc));
                    dst
                } else {
                    rc
                };
                let mut chain = super::pascal::lower_imad_xmad(
                    dst,
                    ra,
                    addend,
                    mrg_tmp,
                    pg,
                    super::pascal::BSource::Register(imm_reg),
                );
                // The final XMAD.PSL.CBCC reads intact ra.H1 and writes rd directly.
                let last = chain.last_mut().unwrap();
                *last = (*last & !0xff) | u64::from(rd);
                w.extend(chain);
                w
            } else {
                let pair = ctx.pool(2)?;
                let mut words = vec![super::pascal::lower_mov32i(pair, pg, ((d.word >> 15) & 1) as u64, imm)];
                words.extend(super::pascal::lower_imad_xmad(
                    rd,
                    ra,
                    rc,
                    pair + 1,
                    pg,
                    super::pascal::BSource::Register(pair),
                ));
                words
            };
            super::pascal::carry_the_guard(&mut words, pg, pg_not);
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad->XMAD chain", true))
                .collect());
        }
        // The 64-bit immediate multiply-add `Rd:Rd+1 = Ra * imm32 + Rc`: Maxwell has no
        // wide IMAD - the native pairing loads the multiplier into a register and runs the
        // XMAD chain (DECISIONS-413 "the WIDE chain's native anchor"). The corpus words
        // carry Rc = RZ, and an addend refuses (the anchor chain has no slot for one; the
        // const-bank form RRC keeps its rule path - its multiply is register x register
        // with the bank operand as the ADDEND, a different shape). The unsigned fmt is
        // mathk's (the FMT enum's U32 = 0); the signed one adds the sign-extension terms
        // the native signed build carries.
        let wide_x = name == "imad_wide_x__RsIR_RIR";
        if wide_x || name == "imad_wide__RsIR_RIR" {
            let pg = d.op_or(OP_PG, 7);
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            if ra == 255 {
                return Err(Refused(format!("{} at 0x{:x} multiplies RZ", d.name, 16 * i)));
            }
            if wide_x && (d.op_or(OP_PP, 7) == 7 || d.op_or_name("Pp@not", 0) != 0) {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unsupported X carry-in predicate (PT or negated)",
                    d.name,
                    16 * i
                )));
            }
            if d.op_or_name("Rc@negate", 0) != 0 || d.op_or_name("Rc@invert", 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: negated/inverted Rc addend is not lowered",
                    d.name,
                    16 * i
                )));
            }
            // the addend folds through the IADD.CC/X pair (lower_imad_wide)
            let fmt = d.op_or(crate::generated::fields::OP_FMT, 0);
            if fmt > 1 {
                return Err(Refused(format!(
                    "{} at 0x{:x} carries an unknown fmt {}",
                    d.name,
                    16 * i,
                    fmt
                )));
            }
            let signed = fmt == 1;
            let addend = d.op_or(crate::generated::fields::OP_RC, 255);
            if addend != 255 && addend + 1 == rd {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unaligned addend pair R{}:R{} overlaps destination R{}",
                    d.name,
                    16 * i,
                    addend,
                    addend + 1,
                    rd
                )));
            }
            let addend_overlaps_dest = addend != 255 && (addend == rd || addend == rd + 1);
            let pu_writes_cc = d.op_or(OP_PU, 7) != 7;
            // The constant power-of-two multiplier: the native pairing runs the wide
            // multiply as the shift pair (the widx461 anchors, `lower_wide_shift`) - the
            // immediate is the multiplier itself, no MOV32I and no chain. A general
            // constant keeps the register load and the chain (widx3's own shape, and the
            // wide_uns61/wide_imm61 anchors).
            if let Some(k) = super::pascal::wide_shift_amount(d.op_or(OP_SB, 0), signed) {
                let (lo_prod, hi_prod) = if addend_overlaps_dest {
                    let t = ctx.pool(2)?;
                    (t, t + 1)
                } else {
                    (rd, rd + 1)
                };
                let mut words = super::pascal::lower_wide_shift_into(lo_prod, hi_prod, ra, pg, k, signed)?;
                super::pascal::carry_the_guard(&mut words, pg, d.op_or(OP_PG_AT_NOT, 0));
                if wide_x || addend != 255 || pu_writes_cc {
                    let guard = ((pg as u64) & 7) << 16 | (((d.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 19);
                    words.extend(super::pascal::wide_carry_fold_from(
                        rd,
                        lo_prod,
                        hi_prod,
                        addend,
                        wide_x,
                        pu_writes_cc,
                        guard,
                    ));
                }
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "imad.wide->shift pair", true))
                    .collect());
            }
            // the pool's registers in one call: the nine temporaries of the chain, and,
            // above them, the register that holds B - the multiplier, which must be
            // outside the temporaries the chain writes (the multiplier is read back by
            // every product word; `the_wide_chains_multiplier_is_no_destination_of_the_chain`
            // pins it).
            let base = ctx.pool(super::pascal::WIDE_CHAIN_POOL)?;
            let temps_base = base;
            let temps9 = [
                temps_base,
                temps_base + 1,
                temps_base + 2,
                temps_base + 3,
                temps_base + 4,
                temps_base + 5,
                temps_base + 6,
                temps_base + 7,
                temps_base + 8,
            ];
            let s = base + super::pascal::WIDE_CHAIN_TEMPS;
            let mut words = vec![super::pascal::lower_mov32i(
                s,
                pg,
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB, 0),
            )];
            // The chain only; the fold runs whenever the word adds a 64-bit addend
            // `Rc:Rc+1`, reads an incoming carry (`wide_x`), or writes a 64-bit carry-out
            // (`pu_writes_cc`). When `Rc` overlaps `Rd:Rd+1`, `preserve_dest` keeps both
            // product halves in `(temps9[1], temps9[2])` = `(tc, m)` until the fold reads
            // both words of the intact addend.
            words.extend(super::pascal::lower_imad_wide(
                rd,
                ra,
                s,
                pg,
                signed,
                temps9,
                255,
                false,
                addend_overlaps_dest,
            )?);
            super::pascal::carry_the_guard(&mut words, pg, d.op_or(OP_PG_AT_NOT, 0));
            if wide_x || addend != 255 || pu_writes_cc {
                let guard = ((pg as u64) & 7) << 16 | (((d.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 19);
                let low_prod = if addend_overlaps_dest { temps9[1] } else { rd };
                let hi_prod = if addend_overlaps_dest { temps9[2] } else { rd + 1 };
                words.extend(super::pascal::wide_carry_fold_from(
                    rd,
                    low_prod,
                    hi_prod,
                    addend,
                    wide_x,
                    pu_writes_cc,
                    guard,
                ));
            }
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad.wide->XMAD chain", true))
                .collect());
        }
        // Register-register wide multiply-add (`IMAD.WIDE.U32[.X] Rd, [Pu,] Ra, Rb, Rc [, Pp]`):
        // the unsigned form lowers directly to the 8-word XMAD + IADD3.RS chain verified against
        // `ptxas 12.9.2 -arch=sm_61` (`sm61_oracle.py snippet --reg-inputs`). The signed register
        // form requires `XMAD.S16.S16.CSFU` for signed Rb and stays refused until GPU-verified.
        let wide_reg_x = name == "imad_wide_x__RRR_RRR";
        if wide_reg_x || name == "imad_wide__RRR_RRR" || name == "imad_wide__RCR_RCR" {
            let is_cbank = name == "imad_wide__RCR_RCR";
            let pg = d.op_or(OP_PG, 7);
            let pg_not = d.op_or(OP_PG_AT_NOT, 0);
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            if ra == 255 || (!is_cbank && d.op_or(OP_RB, 255) == 255) {
                return Err(Refused(format!("{} at 0x{:x} multiplies RZ", d.name, 16 * i)));
            }
            if wide_reg_x && (d.op_or(OP_PP, 7) == 7 || d.op_or_name("Pp@not", 0) != 0) {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unsupported X carry-in predicate (PT or negated)",
                    d.name,
                    16 * i
                )));
            }
            if d.op_or_name("Rc@negate", 0) != 0 || d.op_or_name("Rc@invert", 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: negated/inverted Rc addend is not lowered",
                    d.name,
                    16 * i
                )));
            }
            let fmt = d.op_or(crate::generated::fields::OP_FMT, 0);
            if fmt != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: signed/unknown fmt {} on wide multiply has no verified sm_61 lowering",
                    d.name,
                    16 * i,
                    fmt
                )));
            }
            let addend = d.op_or(crate::generated::fields::OP_RC, 255);
            if addend != 255 && addend + 1 == rd {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unaligned addend pair R{}:R{} overlaps destination R{}",
                    d.name,
                    16 * i,
                    addend,
                    addend + 1,
                    rd
                )));
            }
            let addend_overlaps_dest = addend != 255 && (addend == rd || addend == rd + 1);
            let pu_writes_cc = d.op_or(OP_PU, 7) != 7;
            let (temps_base, rb, mut words) = if is_cbank {
                let base = ctx.pool(super::pascal::WIDE_CHAIN_POOL)?;
                let s = base + super::pascal::WIDE_CHAIN_TEMPS;
                let mov = super::pascal::lower_mov_const(s, pg, d.op_or(OP_SB_BANK, 0), d.op_or(OP_SB_ADDR, 0));
                (base, s, vec![mov])
            } else {
                (
                    ctx.pool(super::pascal::WIDE_CHAIN_TEMPS)?,
                    d.op_or(OP_RB, 255),
                    Vec::new(),
                )
            };
            let temps9 = [
                temps_base,
                temps_base + 1,
                temps_base + 2,
                temps_base + 3,
                temps_base + 4,
                temps_base + 5,
                temps_base + 6,
                temps_base + 7,
                temps_base + 8,
            ];
            words.extend(super::pascal::lower_imad_wide(
                rd,
                ra,
                rb,
                pg,
                false,
                temps9,
                255,
                false,
                addend_overlaps_dest,
            )?);
            super::pascal::carry_the_guard(&mut words, pg, pg_not);
            if wide_reg_x || addend != 255 || pu_writes_cc {
                let guard = ((pg as u64) & 7) << 16 | ((pg_not as u64 & 1) << 19);
                let low_prod = if addend_overlaps_dest { temps9[1] } else { rd };
                let hi_prod = if addend_overlaps_dest { temps9[2] } else { rd + 1 };
                words.extend(super::pascal::wide_carry_fold_from(
                    rd,
                    low_prod,
                    hi_prod,
                    addend,
                    wide_reg_x,
                    pu_writes_cc,
                    guard,
                ));
            }
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad.wide.rrr->XMAD chain", true))
                .collect());
        }
        // Unsigned high multiply-add (`IMAD.HI.U32 Rd, Ra, Sb, Rc`, e.g. PyTorch `mul` 0xf0
        // IntDivider `imad_hi__RCR_RCR`): in Turing SASS, `Rc` on `IMAD.HI` is a 64-bit register
        // pair `Rc:Rc+1` (same as `IMAD.WIDE`), computing `((u64(Ra)*u64(Sb) + Rc64) >> 32)`.
        // - When `Rc == RZ`: 5-word `XMAD` + `IADD3.RS` (no carry, no CC clobber).
        // - When `Rc != RZ`: `lower_imad_wide` into `(temps9[1], temps9[2])` (preserving `Rd`),
        //   then `IADD RZ.CC, temps9[1], Rc` + `IADD.X Rd, temps9[2], Rc+1` (matching the sm_61
        //   oracle of `elementwise_kernelILi128ELi2` 0x0088..0x0110).
        if name.starts_with("imad_hi__") {
            let fmt = d.op_or(crate::generated::fields::OP_FMT, 0);
            if fmt != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: signed/unknown fmt {} on IMAD.HI has no sm_61 lowering",
                    d.name,
                    16 * i,
                    fmt
                )));
            }
            if d.op_or(OP_PU, 7) != 7 || d.op_or_name("Rc@negate", 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: carry-out Pu or negated Rc on IMAD.HI has no sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            let rc = d.op_or(OP_RC, 255);
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u64;
            if rc == 255 {
                let (mut words, rb, t0, t1, t2) = match name {
                    "imad_hi__RCR_RCR" => {
                        let base = ctx.pool(4)?;
                        let mut mov = vec![super::pascal::lower_mov_const(
                            base,
                            pg,
                            d.op_or(OP_SB_BANK, 0),
                            d.op_or(OP_SB_ADDR, 0),
                        )];
                        super::pascal::carry_the_guard(&mut mov, pg, pg_not as u32);
                        (mov, base, base + 1, base + 2, base + 3)
                    }
                    "imad_hi__RsIR_RIR" => {
                        let base = ctx.pool(4)?;
                        let mov = vec![super::pascal::lower_mov32i(base, pg, pg_not, d.op_or(OP_SB, 0))];
                        (mov, base, base + 1, base + 2, base + 3)
                    }
                    "imad_hi__RRR_RRR" => {
                        let base = ctx.pool(3)?;
                        (Vec::new(), d.op_or(OP_RB, 255), base, base + 1, base + 2)
                    }
                    "imad_hi__RUR_RUR" => {
                        let urb = d.op_or(OP_URB, 63);
                        if urb == 63 {
                            return Err(Refused(format!("{} at 0x{:x}: URZ multiplier", d.name, 16 * i)));
                        }
                        let rb = ctx.r(urb)?;
                        let base = ctx.pool(3)?;
                        (Vec::new(), rb, base, base + 1, base + 2)
                    }
                    _ => {
                        return Err(Refused(format!(
                            "{} at 0x{:x}: unsupported IMAD.HI form on sm_61",
                            d.name,
                            16 * i
                        )));
                    }
                };
                words.extend(super::pascal::lower_imad_hi_u32(
                    rd, ra, rb, 255, pg, pg_not, t0, t1, t2,
                ));
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "imad.hi->XMAD+IADD3.RS", true))
                    .collect());
            }
            if rc >= 254 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: 64-bit addend R{} overflows register pair",
                    d.name,
                    16 * i,
                    rc
                )));
            }
            if ra == 255 {
                return Err(Refused(format!("{} at 0x{:x} multiplies RZ", d.name, 16 * i)));
            }
            let (mut words, rb, temps_base) = match name {
                "imad_hi__RCR_RCR" => {
                    let base = ctx.pool(super::pascal::WIDE_CHAIN_POOL)?;
                    let s = base + super::pascal::WIDE_CHAIN_TEMPS;
                    let mov = super::pascal::lower_mov_const(s, pg, d.op_or(OP_SB_BANK, 0), d.op_or(OP_SB_ADDR, 0));
                    (vec![mov], s, base)
                }
                "imad_hi__RsIR_RIR" => {
                    let base = ctx.pool(super::pascal::WIDE_CHAIN_POOL)?;
                    let s = base + super::pascal::WIDE_CHAIN_TEMPS;
                    let mov = super::pascal::lower_mov32i(s, pg, pg_not, d.op_or(OP_SB, 0));
                    (vec![mov], s, base)
                }
                "imad_hi__RRR_RRR" => {
                    let rb = d.op_or(OP_RB, 255);
                    if rb == 255 {
                        return Err(Refused(format!("{} at 0x{:x} multiplies RZ", d.name, 16 * i)));
                    }
                    (Vec::new(), rb, ctx.pool(super::pascal::WIDE_CHAIN_TEMPS)?)
                }
                "imad_hi__RUR_RUR" => {
                    let urb = d.op_or(OP_URB, 63);
                    if urb == 63 {
                        return Err(Refused(format!("{} at 0x{:x}: URZ multiplier", d.name, 16 * i)));
                    }
                    let rb = ctx.r(urb)?;
                    (Vec::new(), rb, ctx.pool(super::pascal::WIDE_CHAIN_TEMPS)?)
                }
                _ => {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: unsupported IMAD.HI form on sm_61",
                        d.name,
                        16 * i
                    )));
                }
            };
            let temps9 = [
                temps_base,
                temps_base + 1,
                temps_base + 2,
                temps_base + 3,
                temps_base + 4,
                temps_base + 5,
                temps_base + 6,
                temps_base + 7,
                temps_base + 8,
            ];
            words.extend(super::pascal::lower_imad_wide(
                rd, ra, rb, pg, false, temps9, 255, false, true,
            )?);
            let guard = ((pg as u64) & 7) << 16 | ((pg_not & 1) << 19);
            // Fold 64-bit addend `Rc:Rc+1`: `IADD RZ.CC, lo_prod, Rc` + `IADD.X Rd, hi_prod, Rc+1`.
            words.push(
                0x5c10_8000_0000_0000u64
                    | 255u64
                    | ((temps9[1] as u64 & 0xff) << 8)
                    | guard
                    | ((rc as u64 & 0xff) << 20),
            );
            words.push(
                0x5c10_0800_0000_0000u64
                    | (rd as u64 & 0xff)
                    | ((temps9[2] as u64 & 0xff) << 8)
                    | guard
                    | (((rc + 1) as u64 & 0xff) << 20),
            );
            super::pascal::carry_the_guard(&mut words, pg, pg_not as u32);
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "imad.hi->XMAD+IADD64", true))
                .collect());
        }
        // 64-bit equality/inequality chain (`ISETP.NE.AND.EX` / `ISETP.EQ.AND.EX` with `Pp=PT`,
        // `Pv=PT`, e.g. PyTorch `sum`/`mean`/`amax` 0x9bb0):
        // - `(hi_a != hi_b) || Pr` == plain `ISETP.NE.OR Pu, PT, Ra, Sb, Pr`
        // - `(hi_a == hi_b) && Pr` == plain `ISETP.EQ.AND Pu, PT, Ra, Sb, Pr`
        if matches!(name, "isetp__RCR_RCR" | "isetp__RRR_RRR") && ((d.word >> 72) & 1) != 0 {
            let icmp = d.op_or(OP_ICMP, 0);
            let bop = d.op_or(OP_BOP, 0);
            let pp = d.op_or(OP_PP, 7);
            let pp_not = ((d.word >> 90) & 1) as u32;
            let pv = d.op_or(OP_PV, 7);
            if matches!(icmp, 2 | 5) && bop == 0 && pp == 7 && pp_not == 0 && pv == 7 {
                let pr = (d.word >> 68) & 7;
                let pr_not = (d.word >> 71) & 1;
                let new_bop: u128 = if icmp == 5 { 1 } else { 0 }; // NE -> OR, EQ -> AND
                let rewritten = (d.word
                    & !(1u128 << 72)       // clear ex
                    & !(3u128 << 74)       // clear bop
                    & !(7u128 << 68)       // clear Pr
                    & !(1u128 << 71)       // clear Pr@not
                    & !(7u128 << 87)       // clear Pp
                    & !(1u128 << 90))      // clear Pp@not
                    | (new_bop << 74)
                    | (7u128 << 68)        // Pr = PT
                    | (pr << 87)           // Pp = old Pr
                    | (pr_not << 90); // Pp@not = old Pr@not
                let target = if name == "isetp__RCR_RCR" {
                    "Const_ISETP"
                } else {
                    "ISETP"
                };
                let rule_idx = rule::find_rule_61(name, target)
                    .ok_or_else(|| Refused(format!("no rule from {} to {} on the Pascal target", name, target)))?;
                let out = match rule::apply_61(rule_idx, rewritten, &|u| ctx.r(u).ok(), &|q| ctx.p(q).ok()) {
                    rule::Applied::Word(word) => word,
                    rule::Applied::NotAllowed => {
                        return Err(Refused(format!(
                            "{} at 0x{:x} has a value that sm_61 does not have",
                            d.name,
                            16 * i
                        )));
                    }
                    rule::Applied::NoRegister(u) => return Err(super::context::no_register(u)),
                    rule::Applied::NoPredicate(q) => return Err(super::context::no_predicate(q)),
                };
                return Ok(vec![Item::new(out, i, "isetp.ex->ISETP", true)]);
            }
        }
        // The immediate compare (`ISETP.EQ.AND P4, PT, R12, 0x4, PT`, nvdisasm): the
        // Maxwell ISETP32I carries the 32-bit immediate directly (uImm at [20-56]) - no
        // rule pair exists for the immediate isetp (the const-bank form translates
        // through Const_ISETP's rule). Pd takes the source's write predicate, nPd stays
        // PT (the inverse write the native words leave disabled), the compare, the
        // boolean op and the signedness (the fmt bit, FMT S32 = 1) move raw - the enums
        // the pre-computed isetp rules already transfer. The guard-predicate inversion
        // (Pg@not) of the corpus words carries 0; a non-zero one refuses.
        if name == "isetp__RsIR_RIR" {
            if d.op_or(OP_PG_AT_NOT, 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x} inverts its guard - the lowering takes the plain words",
                    d.name,
                    16 * i
                )));
            }
            if ((d.word >> 72) & 1) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: extended 64-bit immediate ISETP.EX has no sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            let sb = d.op_or(OP_SB, 0);
            let wide = sb >= 1 << 19;
            let (icmp, bop, signed) = (
                d.op_or(crate::generated::fields::OP_ICMP, 0),
                d.op_or(OP_BOP, 0),
                d.op_or(crate::generated::fields::OP_FMT, 0) == 1,
            );
            let npd = d.op_or(OP_PV, 7);
            let pa = d.op_or(OP_PP, 7);
            let pa_not = ((d.word >> 90) & 1) as u32;
            if wide {
                let temp = ctx.pool(1)?;
                let mov = super::pascal::lower_mov32i(temp, d.op_or(OP_PG, 7), 0, sb);
                let word = 0x5b68_0000_0000_0000u64
                    | ((d.op_or(OP_PU, 7) as u64) & 7) << 3
                    | (u64::from(npd) & 7)
                    | (d.op_or(OP_RA, 255) as u64) << 8
                    | ((d.op_or(OP_PG, 7) as u64) & 7) << 16
                    | ((d.op_or(OP_PG_AT_NOT, 0) as u64) & 1) << 19
                    | (temp as u64) << 20
                    | ((u64::from(pa) & 7) << 39)
                    | ((u64::from(pa_not) & 1) << 42)
                    | ((bop as u64) & 3) << 45
                    | ((signed as u64) << 48)
                    | ((icmp as u64) & 7) << 49;
                return Ok(vec![
                    Item::new(mov as u128, i, "isetp.wide MOV32I", true),
                    Item::new(word as u128, i, "isetp.wide->ISETP", true),
                ]);
            }
            let word = super::pascal::lower_isetp_imm_chain(
                d.op_or(OP_PU, 7),
                npd,
                d.op_or(OP_PG, 7),
                d.op_or(OP_RA, 255),
                d.op_or(OP_SB, 0),
                icmp,
                bop,
                signed,
                pa,
                pa_not,
            );
            return Ok(vec![Item::new(word as u128, i, "isetp->ISETP32I", true)]);
        }
        // The float round-to-integral (`FRND[.FTZ][.ROUND|.FLOOR|.CEIL|.TRUNC]`): Maxwell
        // `F2F[.FTZ].F32.F32.{ROUND,FLOOR,CEIL,TRUNC}` (`lower_frnd_full`). Negated/abs source
        // modifiers refuse until anchored.
        if name == "frnd__f32_R" {
            if d.op_or(OP_RB_AT_NEGATE, 0) != 0 || ((d.word >> 62) & 1) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x} carries modifiers the lowering does not take",
                    d.name,
                    16 * i
                )));
            }
            let rd = d.op_or(OP_RD, 255);
            let src = d.op_or(OP_RB, 255);
            if src == 255 {
                return Err(Refused(format!("{} at 0x{:x} rounds RZ", d.name, 16 * i)));
            }
            let rnd = ((d.word >> 78) & 3) as u64;
            let ftz = ((d.word >> 80) & 1) as u64;
            let word = super::pascal::lower_frnd_full(rd, src, d.op_or(OP_PG, 7), rnd, ftz);
            let mut words = vec![word];
            super::pascal::carry_the_guard(&mut words, d.op_or(OP_PG, 7), d.op_or(OP_PG_AT_NOT, 0));
            return Ok(vec![Item::new(words[0] as u128, i, "frnd->F2F.ROUND", true)]);
        }
        // Plain global load/store with widths `U8=0, S8=1, U16=2, S16=3, 128=6` not covered by the
        // pre-computed sm_61 rule (`sz` allowed `[2, 4, 5]`): `lower_global_mem_61` and the one
        // builder behind it (`pascal::lower_ldg_stg`) map all 7 Turing widths 1-to-1 at bits
        // `[48..50]` (verified with `sm61_oracle.py` and `nvdisasm`), the 128-bit one included: the
        // break round's own lowering of it joined this one, so the `.CONSTANT` load keeps its
        // cache operator at every width. `Ra` is the 64-bit address pair here, and the GP104
        // demands an even one (the break round's refusal, now for every width): Turing names a
        // pair at any register. (In the uniform word below, the same field is the 32-bit offset
        // index, and is not an address.)
        if matches!(name, "ldg__sImmOffset" | "stg__sImmOffset") {
            let sz = ((d.word >> 73) & 7) as u32;
            if matches!(sz, 0 | 1 | 3 | 6) {
                let is_stg = name == "stg__sImmOffset";
                let ra = ((d.word >> 24) & 0xff) as u32;
                if ra != 255 && !ra.is_multiple_of(2) {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: the 64-bit address register R{ra} is not even-aligned (the GP104 names a 64-bit pair at an even register)",
                        d.name,
                        16 * i
                    )));
                }
                let set_ci = !is_stg && ((d.word >> 79) & 3) == 0;
                let w = lower_global_mem_61(d, i, is_stg, set_ci)?;
                return Ok(vec![Item::new(w as u128, i, "mem->LDG/STG", true)]);
            }
        }
        // The uniform-addressed memory ops (`*_uniform__RaRZ`, `*_uniform__Ra32`, `*_uniform__Ra64`):
        // every shared field sits at the exact same bit position as its plain sibling (`ldg__sImmOffset`,
        // `stg__sImmOffset`, etc.), so the plain sm_61 rule (or `lower_global_mem_61` for all 7
        // Maxwell widths `U8/S8/U16/S16/32/64/128`) validates all fields and builds the Maxwell word.
        // - For `RaRZ` (`Ra == RZ`): address is directly the uniform home register `UR`.
        // - For `Ra32`/`Ra64` (`Ra != RZ`): compute `(shadow, shadow+1) = (UR, UR+1) + (Ra, RZ|Ra+1)`
        //   using Maxwell `IADD shadow.CC` + `IADD.X shadow+1`, then issue the plain memory op on
        //   `[shadow + sImm]`. Unmapped `UR`/`UR+1`, `URZ`, `e == 0`, or odd `shadow` refuse cleanly.
        let uniform_sibling = match name {
            "ldg_uniform__RaRZ" | "ldg_uniform__Ra32" | "ldg_uniform__Ra64" => {
                Some(("ldg__sImmOffset", "LDG", crate::generated::fields::OP_RA_URB))
            }
            "ldg_zd_uniform__RaRZ" | "ldg_zd_uniform__Ra32" | "ldg_zd_uniform__Ra64" => {
                Some(("ldg_zd__sImmOffset", "LDG", crate::generated::fields::OP_RA_URB))
            }
            "stg_uniform__RaRZ" | "stg_uniform__Ra32" | "stg_uniform__Ra64" => {
                Some(("stg__sImmOffset", "STG", crate::generated::fields::OP_RA_URC))
            }
            "ld_uniform__RaRZ" | "ld_uniform__Ra32" | "ld_uniform__Ra64" => {
                Some(("ld__sImmOffset", "LD", crate::generated::fields::OP_RA_URB))
            }
            "ld_zd_uniform__RaRZ" | "ld_zd_uniform__Ra32" | "ld_zd_uniform__Ra64" => {
                Some(("ld_zd__sImmOffset", "LD", crate::generated::fields::OP_RA_URB))
            }
            "st_uniform__RaRZ" | "st_uniform__Ra32" | "st_uniform__Ra64" => {
                Some(("st__sImmOffset", "ST", crate::generated::fields::OP_RA_URC))
            }
            _ => None,
        };
        if let Some((plain, target, ur_op)) = uniform_sibling {
            let ur = d.op_or(ur_op, 63);
            if ur == 63 {
                return Err(Refused(format!(
                    "{} at 0x{:x} has no uniform address register",
                    d.name,
                    16 * i
                )));
            }
            let is_indexed = name.ends_with("__Ra32") || name.ends_with("__Ra64");
            let u_lo = ctx.r(ur)?;
            let u_hi = if is_indexed || name == "stg_uniform__RaRZ" {
                if ur + 1 >= 63 {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: uniform address pair UR{} overflows",
                        d.name,
                        16 * i,
                        ur
                    )));
                }
                if ((d.word >> 72) & 1) == 0 {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: 32-bit (non-.E) uniform-addressed memory op has no sm_61 lowering",
                        d.name,
                        16 * i
                    )));
                }
                Some(ctx.r(ur + 1)?)
            } else {
                None
            };
            let set_ci = matches!(name, "ldg_uniform__RaRZ" | "ldg_zd_uniform__RaRZ")
                || (target == "LDG" && ((d.word >> 79) & 3) == 0);
            let out: u128 = if matches!(target, "LDG" | "STG") && !name.contains("_zd_") {
                lower_global_mem_61(d, i, target == "STG", set_ci)? as u128
            } else {
                let rule_idx = rule::find_rule_61(plain, target)
                    .ok_or_else(|| Refused(format!("the {} -> {} rule is missing", plain, target)))?;
                let w = match rule::apply_61(rule_idx, d.word, &|u| ctx.r(u).ok(), &|q| ctx.p(q).ok()) {
                    rule::Applied::Word(word) => word,
                    rule::Applied::NotAllowed => {
                        return Err(Refused(format!(
                            "{} at 0x{:x} carries a value the sm_61 encoding does not have",
                            d.name,
                            16 * i
                        )));
                    }
                    rule::Applied::NoRegister(u) => return Err(super::context::no_register(u)),
                    rule::Applied::NoPredicate(q) => return Err(super::context::no_predicate(q)),
                };
                if set_ci {
                    (w & !(0b11u128 << 46)) | (0b10u128 << 46)
                } else {
                    w
                }
            };
            let ra = d.op_or(OP_RA, 255);
            if !is_indexed || ra == 255 {
                if let Some(hi) = u_hi
                    && (!u_lo.is_multiple_of(2) || hi != u_lo + 1)
                {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: uniform base pair UR{} homes (R{}, R{}) are not an even consecutive pair",
                        d.name,
                        16 * i,
                        ur,
                        u_lo,
                        hi
                    )));
                }
                let out = crate::field::put61(2, out, u_lo as u64) as u128;
                return Ok(vec![Item::new(out, i, "uniform->plain+home", true)]);
            }
            let ra_hi = if name.ends_with("__Ra64") {
                if ra >= 254 {
                    return Err(Refused(format!(
                        "{} at 0x{:x}: 64-bit offset register R{} overflows register pair",
                        d.name,
                        16 * i,
                        ra
                    )));
                }
                ra + 1
            } else {
                255 // RZ: zero-extend 32-bit unsigned offset (`Ra.U32`)
            };
            let shadow = ctx.pool(2)?;
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u64;
            let [add_lo, add_hi] =
                super::pascal::lower_u64_addr_add(shadow, ra, ra_hi, u_lo, u_hi.unwrap(), pg, pg_not)?;
            let mem = crate::field::put61(2, out, shadow as u64) as u128;
            let mut mem_item = Item::new(mem, i, "uniform->IADD.CC+IADD.X+mem", true);
            // LDG/STG/LD/ST read the pool address pair `shadow:shadow+1` asynchronously in
            // the LSU pipe; announce a read scoreboard (`says = true`) so the next instruction
            // waits before reusing `shadow:shadow+1` (caught on GTX 1070 as a WAR race where
            // back-to-back LDGs overwrote `shadow` before the first LDG read it).
            mem_item.says = true;
            return Ok(vec![
                Item::new(add_lo as u128, i, "uniform->IADD.CC+IADD.X+mem", true),
                Item::new(add_hi as u128, i, "uniform->IADD.CC+IADD.X+mem", true),
                mem_item,
            ]);
        }
        // The uniform three-input add with an immediate (`UIADD3 UR6, UR6, 0x4, URZ` -
        // the corpus word): the homes arithmetic - the plain IADD32I (the anchors
        // IADD32I R23, R23, 0x1 = 0x1c00000000171717, base 0x1c00000000000000, the
        // 32-bit signed immediate at [20-51]). URc = RZ only; a real URc refuses (the
        // three-input home add is the next calibration).
        if name == "uiadd3__URsIUR_RIR" {
            let urc = d.op_or(crate::generated::fields::OP_URC, 63);
            if urc != 63 {
                return Err(Refused(format!(
                    "{} at 0x{:x} adds UR{} - the three-input home add is not calibrated",
                    d.name,
                    16 * i,
                    urc
                )));
            }
            if d.op_or_name("URa@negate", 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x} negates URa - no calibrated sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            let rd = ctx.r(d.op_or(OP_URD, 63))?;
            let ra = ctx.r(d.op_or(OP_URA, 63))?;
            let upg = d.op_or(OP_UPG, 7);
            let pg = if upg == 7 { 7 } else { ctx.p(upg)? };
            let pg_not = d.op_or(OP_UPG_AT_NOT, 0);
            let w = 0x1c00_0000_0000_0000u64
                | rd as u64
                | (ra as u64) << 8
                | (((pg as u64) & 7) << 16)
                | (((pg_not as u64) & 1) << 19)
                | ((d.op_or(OP_SB, 0) as u64) << 20);
            return Ok(vec![Item::new(w as u128, i, "uiadd3->IADD32I", true)]);
        }
        // The uniform-register flavor of the carry add (the iadd3_x_noimm__RUR_RUR): the
        // carry forms live in the carry section above (the Pp read as the flag). What
        // reaches here has the X flag with no carry-in predicate, or no X at all: both
        // refuse - the earlier lowering set the Maxwell xmode bit unconditionally, reading
        // a carry flag nobody wrote for the purpose.
        if name == "iadd3_x_noimm__RUR_RUR" {
            return Err(Refused(format!(
                "{} at 0x{:x}: the X carry-in predicate is PT, or the X flag is clear - no carry form applies",
                d.name,
                16 * i
            )));
        }
        // The uniform carry add's consumer half (`UIADD3.X URd, URa, URb, URc, UPq`): the
        // carry form (a real UPq and the X flag) lives in the carry section above, as the
        // native `IADD.X`. What reaches here has no carry-in predicate, or no X flag: it
        // refuses, as the plain form does - the earlier lowering assembled the IADD3 class
        // with its xmode bit unconditionally, reading a carry flag nobody wrote (and its
        // producer wrote none: the 12.9 corpus's mathk pair came out as `IADD32I R12, R12,
        // 0x4` then `IADD3.X R13, RZ, R13, RZ`, the emitter's carry check caught the read).
        if name == "uiadd3_x__URURUR_URURUR" {
            return Err(Refused(format!(
                "{} at 0x{:x}: the X carry-in predicate is UPT, or the X flag is clear - no carry form applies",
                d.name,
                16 * i
            )));
        }
        // The uniform move (`UMOV UR4, URZ` - the corpus word): the home register takes
        // the zero (the plain MOV32I immediate form). A register-source UMOV (URd, URb
        // both real: the home-to-home copy) refuses - the corpus words carry only the RZ
        // source.
        if name == "umov__UR" {
            let urd = d.op_or(OP_URD, 63);
            if urd == 63 {
                return Err(Refused(format!("{} at 0x{:x} writes URZ", d.name, 16 * i)));
            }
            let urb = d.op_or(OP_URB, 63);
            if urb != 63 {
                return Err(Refused(format!(
                    "{} at 0x{:x} copies UR{} - the home-to-home copy is not calibrated",
                    d.name,
                    16 * i,
                    urb
                )));
            }
            let r = ctx.r(urd)?;
            // The Maxwell word carries the predicate and not its inversion (the plain MOV32I of
            // the corpus word, unguarded): an inverted uniform guard refuses here rather than
            // run on the wrong side of its compare.
            if d.op_or(OP_UPG_AT_NOT, 0) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x} inverts its uniform guard - the lowering takes the plain word",
                    d.name,
                    16 * i
                )));
            }
            let upg = d.op_or(OP_UPG, 7);
            let pg = if upg == 7 { 7 } else { ctx.p(upg)? };
            let w = super::pascal::lower_mov32i(r, pg, 0, 0);
            return Ok(vec![Item::new(w as u128, i, "umov->MOV32I 0", true)]);
        }
        // The immediate float add (`FADD Rd, Ra, F32Imm`): the Maxwell pairing picks
        // Imm_FADD for the floats its low-12-bit-truncating immediate carries exactly,
        // FADD32I for the rest - the anchor-verified forms in lower_fadd_imm. The
        // modifiers read off the source word's own bit positions; FADD32I has no rounding
        // or SAT field, so those refuse on it.
        if name == "fadd__RRI_RI" {
            let imm = d.op_or(OP_SC, 0);
            let rnd = ((d.word >> 78) & 3) as u64;
            let sat = ((d.word >> 77) & 1) as u64;
            if imm & 0xfff != 0 && (rnd != 0 || sat != 0) {
                return Err(Refused(format!(
                    "{} at 0x{:x} rounds or saturates a float the FADD32I form has no field for",
                    d.name,
                    16 * i
                )));
            }
            let pg = d.op_or(OP_PG, 7);
            let mut words = vec![super::pascal::lower_fadd_imm(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                pg,
                imm,
                ((d.word >> 80) & 1) as u64,
                rnd,
                sat,
                ((d.word >> 72) & 1) as u64,
                ((d.word >> 73) & 1) as u64,
            )];
            // The guard's inversion (Pg@not, bit 19): the GTX 1070 found it dropped. PyTorch's
            // expm1 computes `k` with `@!P1 FADD R13, R13, -1` and undoes it with `@!P1 FADD
            // R12, R12, R12`; with the first word predicated `@P1` the kernel decremented where
            // it should not and never doubled, exp(x)/2 - 1 for every input (the merge round,
            // 2026-12-03; the oracle carries the guard at [16..18] and its inversion at [19] on
            // the class: `@P2 FADD R9, R7, -1` = 0x3958003f80020709).
            super::pascal::carry_the_guard(&mut words, pg, d.op_or(OP_PG_AT_NOT, 0));
            return Ok(vec![Item::new(words[0] as u128, i, "fadd->FADD32I", true)]);
        }
        // The immediate float multiply (`FMUL Rd, Ra, F32Imm`): Imm_FMUL for the aligned
        // floats, FMUL32I for the rest - lower_fmul_imm, the same pairing lower_fadd_imm
        // documents. The fmz reads off the scattered bits [76, 80] (the Turing FMZ enum
        // numbers FTZ above FMZ; the lowering swaps), the scale off [84..86] (noscale 4
        // only), the rounding off [78..79].
        if name == "fmul__RIR_RI" {
            let fmz = (((d.word >> 76) & 1) | ((d.word >> 79) & 2)) as u64;
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u64;
            let ra = d.op_or(OP_RA, 255);
            let ra_abs = ((d.word >> 73) & 1) as u64;
            let mut words = Vec::with_capacity(2);
            let mul_ra = if ra_abs != 0 {
                // Imm_FMUL / FMUL32I carry no Ra@absolute field: clear the sign bit into a
                // temporary with LOP32I.AND so subnormals are preserved (no FTZ side-effect).
                let temp = ctx.pool(1)?;
                let mut lop = vec![super::pascal::lower_lop32i(temp, ra, 255, pg, 0x7fff_ffff, 0xc0)?];
                super::pascal::carry_the_guard(&mut lop, pg, pg_not as u32);
                words.push(Item::new(lop[0] as u128, i, "fmul.abs->LOP32I.AND", true));
                temp
            } else {
                ra
            };
            let w = super::pascal::lower_fmul_imm(
                d.op_or(OP_RD, 255),
                mul_ra,
                pg,
                pg_not,
                d.op_or(OP_SB, 0),
                fmz,
                ((d.word >> 78) & 3) as u64,
                ((d.word >> 77) & 1) as u64,
                ((d.word >> 84) & 7) as u64,
                ((d.word >> 72) & 1) as u64,
            )?;
            words.push(Item::new(w as u128, i, "fmul->FMUL32I", true));
            return Ok(words);
        }
        // The register float multiply whose modifiers the pre-computed rule drops (the
        // fmz pin [0], the absolute and the negates attr0-pinned): the FTZ word, the
        // absolute-source word take the sequences lower_fmul_mod builds (the FADD of the
        // absolute value is the native pairing's own fabsf shape); the plain words stay
        // on the rule path.
        if name == "fmul__RRR_RR" {
            let fmz = (((d.word >> 76) & 1) | ((d.word >> 79) & 2)) as u64;
            let abs_ = ((d.word >> 73) & 1) as u64;
            let neg = (((d.word >> 72) & 1) | ((d.word >> 63) & 1) | ((d.word >> 62) & 1)) as u64;
            if fmz != 0 || abs_ != 0 {
                let temp = ctx.pool(1)?;
                let words = super::pascal::lower_fmul_mod(
                    d.op_or(OP_RD, 255),
                    d.op_or(OP_RA, 255),
                    d.op_or(OP_RB, 255),
                    d.op_or(OP_PG, 7),
                    ((d.word >> 15) & 1) as u64,
                    fmz,
                    ((d.word >> 78) & 3) as u64,
                    ((d.word >> 77) & 1) as u64,
                    ((d.word >> 84) & 7) as u64,
                    abs_,
                    neg,
                    temp,
                )?;
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "fmul.fabs->FADD+FMUL", true))
                    .collect());
            }
        }
        // The immediate float multiply-add, both operand orders (`FFMA Rd, Ra, Rb, F32Imm`
        // and `FFMA Rd, Ra, F32Imm, Rc`): Imm_FFMA for the aligned floats (the immediate
        // the second source on the Maxwell side either way - the third register moves into
        // Rc), the MOV32I + register-FFMA pair for the rest. The register sources' negates
        // ride nAB [48] and Rc@negate [49]; the fmz reads off [76, 80].
        if name == "ffma__RIR_RIR" {
            if ((d.word >> 73) & 1) != 0 || ((d.word >> 74) & 1) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: |Ra| or |Rc| on immediate FFMA has no sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            // the word's product is Ra*imm with the register addend Rc: the Maxwell
            // Imm_FFMA is the same shape (FFMA Rd, Ra, uImm, Rc), so it maps directly
            let fmz = (((d.word >> 76) & 1) | ((d.word >> 79) & 2)) as u64;
            let words = super::pascal::lower_ffma_imm(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RC, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB, 0),
                fmz,
                ((d.word >> 78) & 3) as u64,
                ((d.word >> 77) & 1) as u64,
                ((d.word >> 72) & 1) as u64,
                ((d.word >> 75) & 1) as u64,
                ctx.pool(1)?,
            );
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "ffma->Imm_FFMA", true))
                .collect());
        }
        if name == "ffma__RRI_RRI" {
            // the word's product is Ra*Rb with the immediate in the ADDEND, but the
            // Maxwell Imm_FFMA's product is Ra*imm - the immediate form cannot express
            // it, and the old mapping went out as Ra*imm+Rb, the operands swapped (the
            // whole sin polynomial of mathk computed the wrong products, dbl's too).
            // The immediate moves to a register (MOV32I, the corpus's own constant-move
            // form) and the register FFMA carries the product, every modifier natively
            // (the nAB XOR and the SAT/Round/FMZ fields, lower_ffma_mod's anchored
            // forms). The modifiers: Ra at [72/73], Rb at [75/74] on this class.
            let imm = d.op_or(OP_SC, 0);
            let ra_neg = ((d.word >> 72) & 1) as u64;
            let ra_abs = ((d.word >> 73) & 1) as u64;
            let rb_neg = ((d.word >> 75) & 1) as u64;
            let rb_abs = ((d.word >> 74) & 1) as u64;
            let fmz = (((d.word >> 76) & 1) | ((d.word >> 79) & 2)) as u64;
            let abs_temps = (ra_abs + rb_abs) as u32;
            let temp = ctx.pool(1 + abs_temps)?;
            let mov =
                super::pascal::lower_mov32i(temp + abs_temps, d.op_or(OP_PG, 7), ((d.word >> 15) & 1) as u64, imm);
            let mut words = vec![Item::new(mov as u128, i, "ffma->MOV32I+FFMA", true)];
            words.extend(
                super::pascal::lower_ffma_mod(
                    d.op_or(OP_RD, 255),
                    d.op_or(OP_RA, 255),
                    d.op_or(OP_RB, 255),
                    temp + abs_temps,
                    d.op_or(OP_PG, 7),
                    ((d.word >> 15) & 1) as u64,
                    ra_neg,
                    ra_abs,
                    rb_neg,
                    rb_abs,
                    0,
                    0,
                    fmz,
                    ((d.word >> 78) & 3) as u64,
                    ((d.word >> 77) & 1) as u64,
                    temp,
                )?
                .into_iter()
                .map(|word| Item::new(word as u128, i, "ffma->MOV32I+FFMA", true)),
            );
            return Ok(words);
        }
        // The register float multiply-add whose modifiers the pre-computed rule drops
        // silently: the two product negates fold into the one Maxwell PSignFFMA field (the
        // XOR lower_ffma_mod anchors on the native twins), the absolutes and the fmz have
        // no rule move at all. The plain words stay on the rule path (their produced words
        // are the rule's own); a negated addend without an absolute rides the rule's
        // Rc@negate move, so it stays too.
        if matches!(name, "ffma__RRR_RRR" | "ffma__RRU_RRU" | "ffma__RUR_RUR") {
            let ra_neg = ((d.word >> 72) & 1) as u64;
            let ra_abs = ((d.word >> 73) & 1) as u64;
            let rb_neg = ((d.word >> 63) & 1) as u64;
            let rb_abs = ((d.word >> 62) & 1) as u64;
            let rc_neg = ((d.word >> 75) & 1) as u64;
            let rc_abs = ((d.word >> 74) & 1) as u64;
            // the fmz reads off the scattered bits [76, 80] (the neighbours' idiom)
            let fmz = (((d.word >> 76) & 1) | ((d.word >> 79) & 2)) as u64;
            if fmz != 0 || (ra_neg | ra_abs | rb_neg | rb_abs | rc_abs) != 0 {
                let (rb, rc) = match name {
                    "ffma__RRR_RRR" => (d.op_or(OP_RB, 255), d.op_or(OP_RC, 255)),
                    // the uniform variants name the uniform source URb/URc (6 bits, the
                    // context's stand-in maps it like the rule's register move does)
                    "ffma__RRU_RRU" => (d.op_or(OP_RB, 255), ctx.r(d.op_or(OP_URC, 63))?),
                    _ => (ctx.r(d.op_or(OP_URB, 63))?, d.op_or(OP_RC, 255)),
                };
                let abs_temps = ra_abs + rb_abs + rc_abs;
                let words = super::pascal::lower_ffma_mod(
                    d.op_or(OP_RD, 255),
                    d.op_or(OP_RA, 255),
                    rb,
                    rc,
                    d.op_or(OP_PG, 7),
                    ((d.word >> 15) & 1) as u64,
                    ra_neg,
                    ra_abs,
                    rb_neg,
                    rb_abs,
                    rc_neg,
                    rc_abs,
                    fmz,
                    ((d.word >> 78) & 3) as u64,
                    ((d.word >> 77) & 1) as u64,
                    if abs_temps > 0 { ctx.pool(abs_temps as u32)? } else { 0 },
                )?;
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "ffma->FADD+FFMA", true))
                    .collect());
            }
        }
        // The immediate double arithmetic: DFMA (both operand orders), DMUL, DSETP - the
        // Imm_ classes whose 20-bit immediate carries the double's high word's top 20
        // (lower_dfma_imm / lower_dmul_imm / lower_dsetp_imm). The low 12 bits of the high
        // word are the encoding's own zeros: an immediate outside that refuses (the family
        // has no wider class), as does a negate modifier the corpus words never carry.
        if name == "dfma__RsIR_RIR" {
            if ((d.word >> 73) & 1) != 0 || ((d.word >> 74) & 1) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: |Ra| or |Rc| on immediate DFMA has no sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            // the word's product is Ra*imm with the register addend Rc: the Maxwell
            // Imm_DFMA is the same shape, so it maps directly
            let w = super::pascal::lower_dfma_imm(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RC, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB, 0),
                ((d.word >> 78) & 3) as u64,
                ((d.word >> 72) & 1) as u64,
                ((d.word >> 75) & 1) as u64,
            )?;
            return Ok(vec![Item::new(w as u128, i, "dfma->Imm_DFMA", true)]);
        }
        if name == "dfma__RRsI_RRI" {
            // the word's product is Ra*Rb with the immediate in the ADDEND, but the
            // Maxwell Imm_DFMA's product is Ra*imm - the immediate form cannot express
            // it, and the old mapping went out as Ra*imm+Rb, the operands swapped (every
            // `DFMA R4, R2, R2, 1` of dbl's division computed 2*R2). The immediate
            // assembles in a register pair and the register DFMA carries the product
            // (lower_dfma_rrs, the corpus's own register words and rule).
            let words = super::pascal::lower_dfma_rrs(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RB, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SC, 0),
                ((d.word >> 72) & 1) as u64,
                ((d.word >> 75) & 1) as u64,
                ((d.word >> 74) & 1) as u64,
                ((d.word >> 73) & 1) as u64,
                ((d.word >> 78) & 3) as u64,
                ctx.pool(2)?,
            )?;
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "dfma->MOV32I+DFMA", true))
                .collect());
        }
        if name == "dmul__RsIR_RI" {
            if ((d.word >> 73) & 1) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: |Ra| on immediate DMUL has no sm_61 lowering",
                    d.name,
                    16 * i
                )));
            }
            let w = super::pascal::lower_dmul_imm(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB, 0),
                ((d.word >> 78) & 3) as u64,
                ((d.word >> 72) & 1) as u64,
            )?;
            return Ok(vec![Item::new(w as u128, i, "dmul->Imm_DMUL", true)]);
        }
        if name == "dsetp__RRsI_RI" {
            let w = super::pascal::lower_dsetp_imm(
                d.op_or(OP_PU, 7),
                d.op_or(OP_PV, 7),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_RA, 255),
                d.op_or(OP_SC, 0),
                ((d.word >> 76) & 0xf) as u64,
                ((d.word >> 74) & 3) as u64,
                d.op_or(OP_PP, 7),
                ((d.word >> 90) & 1) as u64,
                ((d.word >> 73) & 1) as u64,
                ((d.word >> 72) & 1) as u64,
            )?;
            return Ok(vec![Item::new(w as u128, i, "dsetp->Imm_DSETP", true)]);
        }
        // The float selects (`FSEL Rd, Ra, F32Imm, !Pp` and `FSEL Rd, Ra, -Rb, !Pp`) and the
        // integer select with an immediate (`SEL Rd, Ra, 0x83000000, Pp`): the Maxwell SEL
        // names neither a float immediate nor a negate, so the constant moves into a
        // register (MOV32I) and the negate becomes the sign-bit XOR (LOP32I, the native
        // LOP32I.XOR shape) before the register SEL. The predicates: the source's trailing
        // Pp/Pp@not are the SEL's Pa/Pa@not (the same frame the ISETP rules move).
        if name == "fsel__RCR_RCR" {
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u64;
            let (pa, pa_not) = (d.op_or(OP_PP, 7), ((d.word >> 90) & 1) as u64);
            let bank = d.op_or(OP_SB_BANK, 0);
            let addr = d.op_or(OP_SB_ADDR, 0);
            let ra_neg = ((d.word >> 72) & 1) as u64;
            let ra_abs = ((d.word >> 73) & 1) as u64;
            let sb_abs = ((d.word >> 62) & 1) as u64;
            let sb_neg = ((d.word >> 63) & 1) as u64;
            if ra_neg == 0 && ra_abs == 0 && pa_not == 0 && sb_abs == 0 && sb_neg == 0 {
                let w = super::pascal::lower_fsel_const(rd, ra, pg, pg_not, bank, addr, pa);
                return Ok(vec![Item::new(w as u128, i, "fsel->Const_SEL", true)]);
            }
            let (temp_b, temp_a) = if ra_neg != 0 || ra_abs != 0 {
                let pair = ctx.pool(2)?;
                (pair, pair + 1)
            } else {
                let t = ctx.pool(1)?;
                (t, t)
            };
            let mut mov = vec![super::pascal::lower_mov_const(temp_b, pg, bank, addr)];
            super::pascal::carry_the_guard(&mut mov, pg, pg_not as u32);
            let mut words = mov;
            let rest = super::pascal::lower_fsel_reg(
                rd, ra, temp_b, pg, pg_not, pa, pa_not, ra_neg, ra_abs, sb_neg, sb_abs, temp_a, temp_b,
            )?;
            words.extend(rest);
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "fsel-cbank->MOV+SEL", true))
                .collect());
        }
        if name == "fsel__RIR_RIR" || name == "fsel__RRR_RRR" || name == "sel__RuIR_RIR" {
            let (pa, pa_not) = (d.op_or(OP_PP, 7), ((d.word >> 90) & 1) as u64);
            let words = match name {
                "fsel__RIR_RIR" => {
                    let temp = ctx.pool(1)?;
                    super::pascal::lower_fsel_imm(
                        d.op_or(OP_RD, 255),
                        d.op_or(OP_RA, 255),
                        d.op_or(OP_PG, 7),
                        ((d.word >> 15) & 1) as u64,
                        d.op_or(OP_SB, 0),
                        pa,
                        pa_not,
                        ((d.word >> 72) & 1) as u64,
                        ((d.word >> 73) & 1) as u64,
                        temp,
                    )?
                }
                "fsel__RRR_RRR" => {
                    let ra_neg = ((d.word >> 72) & 1) as u64;
                    let ra_abs = ((d.word >> 73) & 1) as u64;
                    let rb_abs = ((d.word >> 62) & 1) as u64;
                    let rb_neg = ((d.word >> 63) & 1) as u64;
                    let ra_mod = ra_neg != 0 || ra_abs != 0;
                    let rb_mod = rb_neg != 0 || rb_abs != 0;
                    let (temp_a, temp_b) = match (ra_mod, rb_mod) {
                        (true, true) => {
                            let pair = ctx.pool(2)?;
                            (pair, pair + 1)
                        }
                        (true, false) | (false, true) => {
                            let t = ctx.pool(1)?;
                            (t, t)
                        }
                        (false, false) => (255, 255),
                    };
                    super::pascal::lower_fsel_reg(
                        d.op_or(OP_RD, 255),
                        d.op_or(OP_RA, 255),
                        d.op_or(OP_RB, 255),
                        d.op_or(OP_PG, 7),
                        ((d.word >> 15) & 1) as u64,
                        pa,
                        pa_not,
                        ra_neg,
                        ra_abs,
                        rb_neg,
                        rb_abs,
                        temp_a,
                        temp_b,
                    )?
                }
                _ => {
                    let temp = ctx.pool(1)?;
                    super::pascal::lower_sel_imm(
                        d.op_or(OP_RD, 255),
                        d.op_or(OP_RA, 255),
                        d.op_or(OP_PG, 7),
                        ((d.word >> 15) & 1) as u64,
                        d.op_or(OP_SB, 0),
                        pa,
                        pa_not,
                        temp,
                    )
                }
            };
            let what = match name {
                "fsel__RIR_RIR" | "fsel__RRR_RRR" => "fsel->MOV32I+SEL",
                _ => "sel->MOV32I+SEL",
            };
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, what, true))
                .collect());
        }
        // The float compare whose immediate the Maxwell 20-bit form cannot carry: the
        // Imm_FSETP immediate is the float's bits 12..31 (bits [12..30] at the field's
        // [20..38], the sign alone at [56]), and a constant with bits 0..11 set came out
        // silently rounded - mathk's sinf range check went out comparing |x| against
        // 105600.0 where the source compares 105615.0 (0x47ce4800: bits 0x800 drop). The
        // constant moves into a register (MOV32I, the corpus's own constant-move form) and
        // the register sibling's rule translates the compare: the same word with the
        // immediate read as a register, so the predicate frame and the comparison move as
        // the corpus's own register compares do. The exact constants stay on the rule path.
        if name == "fsetp__RIR_RIR" && ((d.word >> 32) & 0xfff) != 0 {
            let temp = ctx.pool(1)?;
            let imm = ((d.word >> 32) & 0xffff_ffff) as u32;
            let mov = super::pascal::lower_mov32i(temp, d.op_or(OP_PG, 7), ((d.word >> 15) & 1) as u64, imm);
            // the register sibling: the predicate fields (Pu, Pv, Pp, bop, fcomp, ftz) sit
            // at the same bits in the two source classes - only the Sb span becomes Rb
            let rrr = (d.word & !0xffff_ffff_0000_0000u128) | ((temp as u128) << 32);
            let rule_idx = rule::find_rule_61("fsetp__RRR_RRR", "FSETP")
                .ok_or_else(|| Refused("the fsetp__RRR_RRR -> FSETP rule is missing".into()))?;
            let out = match rule::apply_61(rule_idx, rrr, &|u| ctx.r(u).ok(), &|q| ctx.p(q).ok()) {
                rule::Applied::Word(word) => word as u64,
                rule::Applied::NotAllowed => {
                    return Err(Refused(
                        "the synthesized register FSETP carries a comparison value the rule pins out".into(),
                    ));
                }
                rule::Applied::NoRegister(u) => return Err(super::context::no_register(u)),
                rule::Applied::NoPredicate(q) => return Err(super::context::no_predicate(q)),
            };
            return Ok(vec![
                Item::new(mov as u128, i, "fsetp->MOV32I+FSETP", true),
                Item::new(out as u128, i, "fsetp->MOV32I+FSETP", true),
            ]);
        }
        // The LEA whose SHIFTED source negates (`LEA Rd, Ra, -Rb, #s`): the Maxwell LEA
        // carries a negate only on the UNSHIFTED source (Ra@negate), so the rule dropped
        // the bit silently and the add went out as a subtract-less add - mathk's powf
        // exponent assembly `LEA R9, R9, -R6, 0x17` computed R9 + (R6 << 23) where
        // R9 - (R6 << 23) was meant. The negate hoists into a register with the anchored
        // negate form (`IADD3 Rt, -Rb, RZ, RZ`, the shape the iadd3 chains' own words
        // carry: 0x5cc87f800ff7090a), and the plain rule translates the word with the
        // negate read as that copy.
        // Constant-bank high LEA (`LEA.HI Rd, [-]Ra, c[bank][addr], Rc, scale`, class
        // `lea_hi_noimm__RCR_RCR`) -> Maxwell `LEA_HI_CONST` (`0x1800_0000_0000_0000`).
        // Anchored by PyTorch `layer_norm` sm_61 oracle (`0x18177f8005070700`); `Sb@negate`
        // refuses because Maxwell `LEA_HI_CONST` has no `Sb@negate` field.
        if name == "lea_hi_noimm__RCR_RCR" {
            if ((d.word >> 63) & 1) != 0 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: Sb@negate on const-bank LEA.HI has no Maxwell lowering",
                    d.name,
                    16 * i
                )));
            }
            if ((d.word >> 80) & 1) == 0 || d.op_or(OP_PU, 7) != 7 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unexpected hilo/Pu on const-bank LEA.HI",
                    d.name,
                    16 * i
                )));
            }
            let w = super::pascal::lower_lea_hi_const(
                d.op_or(OP_RD, 255),
                d.op_or(OP_RA, 255),
                d.op_or(OP_RC, 255),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                d.op_or(OP_SB_BANK, 0),
                d.op_or(OP_SB_ADDR, 0),
                d.op_or(OP_SCALEU5, 0),
                ((d.word >> 72) & 1) as u64,
                0,
                0,
            )?;
            return Ok(vec![Item::new(w as u128, i, "lea_hi_const->LEA_HI_CONST", true)]);
        }
        // Small-immediate low LEA (`LEA Rd, [-]Ra, imm, scale`, class `lea_lo_imm__RuIR_RIR`,
        // e.g. PyTorch `sum` 0x10d0 `LEA R9, R11, 0x3, 0x2`) -> Maxwell `LEA_LO_IMM`
        // (`0x36d0_0000_0000_0000`). A 32-bit immediate wider than the 20-bit signed field
        // lowers via `MOV32I` + register `LEA_LO_REG`.
        if name == "lea_lo_imm__RuIR_RIR" {
            if ((d.word >> 80) & 1) != 0 || d.op_or(OP_PU, 7) != 7 {
                return Err(Refused(format!(
                    "{} at 0x{:x}: unexpected hilo/Pu on immediate LEA",
                    d.name,
                    16 * i
                )));
            }
            let rd = d.op_or(OP_RD, 255);
            let ra = d.op_or(OP_RA, 255);
            let pg = d.op_or(OP_PG, 7);
            let pg_not = ((d.word >> 15) & 1) as u64;
            let scale = d.op_or(OP_SCALEU5, 0);
            let ra_neg = ((d.word >> 72) & 1) as u64;
            let imm = d.op_or(OP_SB, 0) as i32;
            if (-0x8_0000..=0x7_ffff).contains(&imm) {
                let w = super::pascal::lower_lea_lo_imm(rd, ra, pg, pg_not, imm as u32, scale, ra_neg, 0);
                return Ok(vec![Item::new(w as u128, i, "lea_lo_imm->LEA_LO_IMM", true)]);
            }
            let temp = ctx.pool(1)?;
            let mov = super::pascal::lower_mov32i(temp, pg, pg_not, imm as u32);
            let lea = 0x5bd0_0000_0000_0000u64
                | (rd as u64 & 0xff)
                | ((ra as u64 & 0xff) << 8)
                | ((pg as u64 & 7) << 16)
                | (pg_not << 19)
                | ((temp as u64 & 0xff) << 20)
                | ((scale as u64 & 0x1f) << 39)
                | ((ra_neg & 1) << 45)
                | (7u64 << 48);
            return Ok(vec![
                Item::new(mov as u128, i, "lea_lo_imm->MOV32I+LEA", true),
                Item::new(lea as u128, i, "lea_lo_imm->MOV32I+LEA", true),
            ]);
        }
        if matches!(
            name,
            "lea_lo_noimm__RRR_RRR" | "lea_hi_noimm__RRR_RRR" | "lea_hi_noimm_sx32__RRR_RRR"
        ) && ((d.word >> 63) & 1) != 0
        {
            let target = match name {
                "lea_lo_noimm__RRR_RRR" => "LEA_LO_REG",
                _ => "LEA_HI_REG",
            };
            let temp = ctx.pool(1)?;
            let rb = d.op_or(OP_RB, 255);
            let pg = d.op_or(OP_PG, 7) as u64;
            let pg_not = ((d.word >> 15) & 1) as u64;
            let negate = 0x5cc8_0000_0000_0000u64
                | (255u64 << 20)
                | (255u64 << 39)
                | temp as u64
                | (rb as u64) << 8
                | ((pg & 7) << 16)
                | (pg_not << 19)
                | (1 << 45);
            let plain = (d.word & !(1u128 << 63)) | ((temp as u128) << 32);
            let rule_idx = rule::find_rule_61(d.name, target)
                .ok_or_else(|| Refused(format!("no rule from {} to {} on the Pascal target", d.name, target)))?;
            let out = match rule::apply_61(rule_idx, plain, &|u| ctx.r(u).ok(), &|q| ctx.p(q).ok()) {
                rule::Applied::Word(word) => word as u64,
                rule::Applied::NotAllowed => {
                    return Err(Refused(
                        "the negated-source LEA carries a value the rule pins out".into(),
                    ));
                }
                rule::Applied::NoRegister(u) => return Err(super::context::no_register(u)),
                rule::Applied::NoPredicate(q) => return Err(super::context::no_predicate(q)),
            };
            // the shifted source: the rule's register move reads the uniform stand-in,
            // so the copy's slot is forced back to the pool register the negate wrote
            // (the red lowering's own pattern: put61 of the field's id over the output)
            let out = crate::field::put61(3, out as u128, temp as u64) as u64;
            return Ok(vec![
                Item::new(negate as u128, i, "lea->IADD3-negate+LEA", true),
                Item::new(out as u128, i, "lea->IADD3-negate+LEA", true),
            ]);
        }
        // Turing 3-input predicate LUT (`PLOP3.LUT Pu, Pv, [!]Pp, [!]Pq, [!]Pr, uimm8, vimm8`,
        // class `plop3_lut_2out_`) -> Maxwell `PSETP`.
        if name == "plop3_lut_2out_" {
            let uimm8 = (((d.word >> 64) & 0x7) | (((d.word >> 72) & 0x1f) << 3)) as u32;
            let vimm8 = ((d.word >> 16) & 0xff) as u32;
            let words = super::pascal::lower_plop3(
                d.op_or(OP_PU, 7),
                d.op_or(OP_PV, 7),
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u32,
                d.op_or(OP_PP, 7),
                ((d.word >> 90) & 1) as u32,
                ((d.word >> 77) & 7) as u32,
                ((d.word >> 80) & 1) as u32,
                ((d.word >> 68) & 7) as u32,
                ((d.word >> 71) & 1) as u32,
                uimm8,
                vimm8,
            )?;
            return Ok(words
                .into_iter()
                .map(|word| Item::new(word as u128, i, "plop3->PSETP", true))
                .collect());
        }
        // Non-default `BRA` forms (`BRA.U`, two-predicate `@[!]Pg BRA [!]Pp, target`):
        // single-predicate `BRA` with `cond=0, depth=0, Pp=PT` stays on the rule path.
        if name == "bra_" {
            let cond = ((d.word >> 32) & 3) as u32;
            let depth = ((d.word >> 85) & 3) as u32;
            let pp = d.op_or(OP_PP, 7);
            let pp_not = ((d.word >> 90) & 1) as u32;
            if cond != 0 || depth != 0 || pp != 7 || pp_not != 0 {
                let words =
                    super::pascal::lower_bra(d.op_or(OP_PG, 7), ((d.word >> 15) & 1) as u32, pp, pp_not, cond, depth)?;
                return Ok(words
                    .into_iter()
                    .map(|word| Item::new(word as u128, i, "bra->ISET+BRA", true))
                    .collect());
            }
        }
        // The call (`CALL.REL.NOINC `(...)`, the Turing call_rel__RIR): the Maxwell CAL,
        // the offset the finish pass relocates from the item's target (the machinery that
        // fixes every branch). The corpus's calls are unconditional; the return address is
        // the MOV after the call, which the return-address machinery already rewrites.
        if name == "call_rel__RIR" {
            let w = super::pascal::lower_cal(d.op_or(OP_PG, 7), ((d.word >> 15) & 1) as u64)?;
            return Ok(vec![Item::new(w as u128, i, "call->CAL", true)]);
        }
        // The return (`RET.REL.NODEC R4`, the Turing ret__REL): the registerless Maxwell
        // RET (the address is the call stack the ABI's CALL laid down - the native pairing
        // after the same CALL + MOV protocol). The corpus's return is the outermost one
        // (depth 1, no decrement): anything else refuses.
        if name == "ret__REL" {
            let w = super::pascal::lower_ret(
                d.op_or(OP_PG, 7),
                ((d.word >> 15) & 1) as u64,
                ((d.word >> 86) & 1) as u64,
                ((d.word >> 85) & 1) as u64,
            )?;
            return Ok(vec![Item::new(w as u128, i, "ret->RET", true)]);
        }
        // The register carry-chained add (the iadd3_x_noimm__RRR_RRR): the carry forms live
        // in the carry section above. What reaches here has the X flag with no carry-in
        // predicate, or no X at all: both refuse - the earlier lowering set the Maxwell
        // xmode bit unconditionally, and its IADD3-with-xmode has no native word against it.
        if name == "iadd3_x_noimm__RRR_RRR" {
            return Err(Refused(format!(
                "{} at 0x{:x}: the X carry-in predicate is PT, or the X flag is clear - no carry form applies",
                d.name,
                16 * i
            )));
        }
    }

    // Matrix instructions: Turing's LDSM and HMMA.1688 (Volta 128-bit target only; on sm_61
    // matrix/HMMA instructions have no verified lowering and refuse cleanly).
    if ctx.target_sm == 61 && name == "hmma_x8_" {
        let pred_note = if d.op_or(OP_PG, 7) != 7 || d.op_or(OP_PG_AT_NOT, 0) != 0 {
            " (under a predicate)"
        } else {
            ""
        };
        return Err(Refused(format!(
            "HMMA at 0x{:x} has no sm_61 lowering{pred_note}",
            16 * i
        )));
    }
    if ctx.target_sm != 61 {
        if matches!(name, "ldsm__sImmOffset" | "ldsm__URsIR") {
            if ctx.q.is_some() && ctx.q.unwrap().loads.contains_key(&i) {
                return ctx.whole_rows(i, d, wait);
            }
            return translate_matrix_load(ctx, i, d, &guard, wait);
        }
        if name == "hmma_x8_" {
            if ctx.q.is_some() && ctx.q.unwrap().sites.contains_key(&i) {
                return ctx.half_of_pair(i, d, wait);
            }
            return translate_matrix_product(ctx, i, d, wait);
        }

        // 2. IMAD.HI
        if name.starts_with("imad_hi__") {
            return translate_imad_hi(ctx, i, d, &guard, wait);
        }

        // 3. IMNMX
        if name.starts_with("imnmx__") {
            return translate_imnmx(ctx, i, d, &guard, wait);
        }

        // 4. Memory with stride
        if STRIDED.contains(&name) && d.op_or(OP_STRIDE, 0) != 0 {
            return translate_stride(ctx, i, d, wait);
        }
    }

    // 5. ULDC (handles both sm_70 and sm_61 inside translate_uldc)
    if name == "uldc_const__RCR" {
        return translate_uldc(ctx, i, d, w);
    }

    if ctx.target_sm != 61 {
        // A constant at a place that a uniform register gives
        if name == "uldc_ur_offset_" {
            return translate_uldc_at_index(ctx, i, d, wait);
        }

        // 6. Uniform address
        for &(prefix, plain) in UNIFORM_ADDRESS {
            if name.starts_with(prefix) {
                return translate_uniform_address(ctx, i, d, plain);
            }
        }

        // 7. R2UR
        if name == "r2ur__noOR" && d.op_or(OP_PU, 7) == 7 {
            let r_dest = ctx.r(d.op_or(OP_URD, 63))?;
            let mut ops = guard.clone();
            ops.push(("Rd", assemble::OpVal::Int(r_dest)));
            ops.push(("Rb", assemble::OpVal::Int(d.op_or(OP_RA, 255))));
            let mov = assemble::assemble("mov__RRR_RR", &ops)
                .ok_or_else(|| Refused("cannot assemble MOV for R2UR".into()))?;
            let mov = (mov & !(31u128 << USCHED)) | (w & (31u128 << USCHED)) | wait;
            return Ok(vec![Item::new(mov, i, "move", true)]);
        }

        // 8. Cache hint
        if matches!(name, "ldg__sImmOffset" | "ld__sImmOffset") && d.op_or(OP_SP2, 0) != 0 {
            let cleared = put_operand(d, OP_SP2, 0, 75)?;
            if ctx.dec70.decode(cleared).is_some() {
                return Ok(vec![Item::new(cleared, i, "without its cache hint", true)]);
            }
        }
    }

    // 9. Rule
    if ctx.target_sm == 61 {
        if let Some(target) = rule::rule_of_target_61(d.class_id) {
            return translate_rule_61(ctx, i, d, target);
        }
    } else if let Some(target) = rule::rule_of_target(d.class_id) {
        return translate_rule(ctx, i, d, target);
    }

    Err(Refused(format!(
        "no translation for {} ({}) at 0x{:x}",
        d.name,
        d.mnemonic,
        16 * i
    )))
}

/// Lower a Turing global load (`ldg*`) or store (`stg*`) covering all 7 Maxwell widths
/// `U8=0, S8=1, U16=2, S16=3, 32=4, 64=5, 128=6` (verified against `sm61_oracle.py` and
/// `nvdisasm -b SM61`) through the one builder (`pascal::lower_ldg_stg`). Validates `.E` (the
/// 64-bit address form: the only one with an anchor, and the one `hands61` tracks as a pair),
/// `private=0`, `sco=SYS (3)`, `sem in {CONSTANT=0, WEAK=1}`, and on loads `Pu=PT (7)` and
/// `Pnz=0`, refusing any unmodeled modifier cleanly. `set_ci`: the `.CONSTANT` cache operator.
fn lower_global_mem_61(d: &Decoded, i: usize, is_stg: bool, set_ci: bool) -> Result<u64, Refused> {
    let w = d.word;
    let e = ((w >> 72) & 1) as u32;
    let sz = ((w >> 73) & 7) as u32;
    let private = ((w >> 76) & 1) as u64;
    let sco = ((w >> 77) & 3) as u64;
    let sem = ((w >> 79) & 3) as u64;
    if e != 1 || private != 0 || sco != 3 || sem > 1 || sz > 6 {
        return Err(Refused(format!(
            "{} at 0x{:x} carries a value the sm_61 encoding does not have",
            d.name,
            16 * i
        )));
    }
    if !is_stg {
        let pu = ((w >> 81) & 7) as u64;
        let pnz = ((w >> 64) & 0xf) as u64;
        if pu != 7 || pnz != 0 {
            return Err(Refused(format!(
                "{} at 0x{:x} carries a value the sm_61 encoding does not have",
                d.name,
                16 * i
            )));
        }
    }
    let data_reg = if is_stg {
        ((w >> 32) & 0xff) as u32
    } else {
        ((w >> 16) & 0xff) as u32
    };
    let ra = ((w >> 24) & 0xff) as u32;
    let pg = ((w >> 12) & 7) as u32;
    let pg_not = ((w >> 15) & 1) as u32;
    let simm = ((w >> 40) & 0xff_ffff) as u32;
    let cop = if !is_stg && set_ci { 0b10u64 << 46 } else { 0 };
    super::pascal::lower_ldg_stg(is_stg, data_reg, ra, simm, pg, pg_not, sz, cop)
}

/// The Pascal rule path: the sm_61 rule of `target` applied to the source word, the uniform
/// registers and predicates standing in as everywhere (the context's `r`/`p`). The stock
/// path's late-reading refinement reads the sm_70 class tables of the output, which the SM61
/// tables do not carry (no reads/writes/kind data): the output goes out as it is.
fn translate_rule_61(ctx: &mut Ctx, i: usize, d: &Decoded, target: &str) -> Result<Vec<Item>, Refused> {
    let rule_idx = rule::find_rule_61(d.name, target)
        .ok_or_else(|| Refused(format!("no rule from {} to {} on the Pascal target", d.name, target)))?;
    // The IMAD class reaches no stream (the reason is at the register IMADs above, in
    // translate_one: the 0x5a word is a race on the GP104). The forms with a lowering
    // never come here; this is the rest of them - the const-bank X forms, IMAD.HI - and the
    // refusal is what they get rather than the word.
    if matches!(target, "IMAD" | "Imm_IMAD" | "Const1_IMAD") {
        return Err(Refused(format!(
            "{} at 0x{:x}: its sm_61 rule word is an IMAD (opcode 0x5a), a word the GP104 delivers to a fixed-latency reader in only half the launches (the blk54 round's probe); nvcc emits XMAD and MOV for sm_61, never IMAD",
            d.name,
            16 * i
        )));
    }
    let out = match rule::apply_61(rule_idx, d.word, &|u| ctx.r(u).ok(), &|q| ctx.p(q).ok()) {
        rule::Applied::Word(word) => word,
        rule::Applied::NotAllowed => {
            return Err(Refused(format!(
                "{} at 0x{:x} has a value that sm_61 does not have",
                d.name,
                16 * i
            )));
        }
        rule::Applied::NoRegister(u) => return Err(super::context::no_register(u)),
        rule::Applied::NoPredicate(q) => return Err(super::context::no_predicate(q)),
    };
    Ok(vec![Item::new(out, i, "ordinary registers", true)])
}

fn translate_imad_hi(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    _wait: u128,
) -> Result<Vec<Item>, Refused> {
    let name = d.name;
    // Its carry into the predicate that guards the instruction: the move after the product
    // would go by the carry. No code seen does that.
    let carry = d.op_or(OP_PU, 7);
    if carry != 7 && carry == d.op_or(OP_PG, 7) {
        return Err(Refused(format!(
            "IMAD.HI with its carry into the predicate that guards it at 0x{:x}",
            16 * i
        )));
    }
    let suffix = &name["imad_hi__".len()..];
    let wide_target = format!("imad_wide__{}", suffix.replace("RUR_RUR", "RRR_RRR"));
    let rule_idx = rule::find_rule(name, &wide_target, "")
        .ok_or_else(|| Refused(format!("no rule from {} to {}", name, wide_target)))?;
    let wide = apply_rule(ctx, rule_idx, i, d)?;
    let wide_name70 = rule::rule_sm70_name(rule_idx);
    let pair = ctx.pool(2)?;
    let wide = put_operand_by_class(wide_name70, wide, "Rd", pair as u64, 70)?;
    let mut ops = guard.to_vec();
    ops.push(("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))));
    ops.push(("Rb", assemble::OpVal::Int(pair + 1)));
    let mov =
        assemble::assemble("mov__RRR_RR", &ops).ok_or_else(|| Refused("cannot assemble MOV for IMAD.HI".into()))?;
    let mov = (mov & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED));
    Ok(vec![
        Item::new(wide & !REUSE, i, "product", true),
        Item::new(mov, i, "upper half", true),
    ])
}

fn translate_imnmx(
    ctx: &mut Ctx,
    i: usize,
    d: &Decoded,
    guard: &[(&str, assemble::OpVal)],
    wait: u128,
) -> Result<Vec<Item>, Refused> {
    if d.op_or(OP_PP, 7) != 7 {
        return Err(Refused(format!(
            "IMNMX under a predicate that is not constant at 0x{:x}",
            16 * i
        )));
    }
    let (p, saved) = ctx.predicates.scratch_at[&i];
    let larger = d.op_or(OP_PP_AT_NOT, 0);
    let fmt_val = d.op_or(OP_FMT, 0);
    // FMT enum for IMNMX: 0=U32, 1=S32
    let fmt_name = match fmt_val {
        0 => "U32".to_string(),
        1 => "S32".to_string(),
        _ => fmt_val.to_string(),
    };

    let name = d.name;
    let (compare, select) = if name.ends_with("__RRR_RRR") || name.ends_with("__RUR_RUR") {
        let b = if d.has_op(OP_URB) {
            ctx.r(d.op_or(OP_URB, 63))?
        } else {
            d.op_or(OP_RB, 255)
        };
        let cmp = assemble::assemble(
            "isetp__RRR_RR",
            &[
                ("Pu", assemble::OpVal::Int(p)),
                ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
                ("Rb", assemble::OpVal::Int(b)),
                ("icmp", assemble::OpVal::Str("LT")),
                ("fmt", assemble::OpVal::Str(&fmt_name)),
                ("bop", assemble::OpVal::Str("AND")),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble ISETP for IMNMX".into()))?;
        let mut ops = guard.to_vec();
        ops.extend([
            ("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("Rb", assemble::OpVal::Int(b)),
            ("Pp", assemble::OpVal::Int(p)),
            ("Pp_not", assemble::OpVal::Int(larger)),
        ]);
        let sel =
            assemble::assemble("sel__RRR_RRR", &ops).ok_or_else(|| Refused("cannot assemble SEL for IMNMX".into()))?;
        (cmp, sel)
    } else if name.ends_with("__RsIR_RIR") {
        let cmp = assemble::assemble(
            "isetp__RsIR_RI",
            &[
                ("Pu", assemble::OpVal::Int(p)),
                ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
                ("Sb", assemble::OpVal::Int(d.op_or(OP_SB, 0))),
                ("icmp", assemble::OpVal::Str("LT")),
                ("fmt", assemble::OpVal::Str(&fmt_name)),
                ("bop", assemble::OpVal::Str("AND")),
            ],
        )
        .ok_or_else(|| Refused("cannot assemble ISETP for IMNMX".into()))?;
        let mut ops = guard.to_vec();
        ops.extend([
            ("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("Sb", assemble::OpVal::Int(d.op_or(OP_SB, 0))),
            ("Pp", assemble::OpVal::Int(p)),
            ("Pp_not", assemble::OpVal::Int(larger)),
        ]);
        let sel =
            assemble::assemble("sel__RuIR_RIR", &ops).ok_or_else(|| Refused("cannot assemble SEL for IMNMX".into()))?;
        (cmp, sel)
    } else if name.ends_with("__RCR_RCR") {
        let cmp_ops = vec![
            ("Pu", assemble::OpVal::Int(p)),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("icmp", assemble::OpVal::Str("LT")),
            ("fmt", assemble::OpVal::Str(&fmt_name)),
            ("bop", assemble::OpVal::Str("AND")),
            ("Sb_bank", assemble::OpVal::Int(d.op_or(OP_SB_BANK, 0))),
            ("Sb_addr", assemble::OpVal::Int(d.op_or(OP_SB_ADDR, 0))),
        ];
        let cmp = assemble::assemble("isetp__RCR_RC", &cmp_ops)
            .ok_or_else(|| Refused("cannot assemble ISETP for IMNMX".into()))?;
        let mut ops = guard.to_vec();
        ops.extend([
            ("Rd", assemble::OpVal::Int(d.op_or(OP_RD, 255))),
            ("Ra", assemble::OpVal::Int(d.op_or(OP_RA, 255))),
            ("Pp", assemble::OpVal::Int(p)),
            ("Pp_not", assemble::OpVal::Int(larger)),
            ("Sb_bank", assemble::OpVal::Int(d.op_or(OP_SB_BANK, 0))),
            ("Sb_addr", assemble::OpVal::Int(d.op_or(OP_SB_ADDR, 0))),
        ]);
        let sel =
            assemble::assemble("sel__RCR_RCR", &ops).ok_or_else(|| Refused("cannot assemble SEL for IMNMX".into()))?;
        (cmp, sel)
    } else {
        return Err(Refused(format!("this form of IMNMX: {}", name)));
    };

    let select = (select & !(31u128 << USCHED))
        | (d.word & (31u128 << USCHED))
        | if !name.ends_with("RUR") { d.word & REUSE } else { 0 };
    let mut new = vec![
        Item::new(compare | wait, i, "comparison", true),
        Item::new(select | wait, i, "selection", true),
    ];
    if let Some(k) = saved {
        // (Every predicate holds something there: the one it computes into is saved around it.)
        new.insert(0, ctx.saved(k, p, i)?);
        new.push(ctx.given_back(k, p, i)?);
    }
    Ok(new)
}

fn translate_stride(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    let stride_val = d.op_or(OP_STRIDE, 0);
    let shift = match stride_val {
        1 => 2,
        2 => 3,
        3 => 4,
        _ => return Err(Refused(format!("unknown stride {}", stride_val))),
    };
    let ra = d.op_or(OP_RA, 255);
    // The register times the stride in the pool, then the plain instruction on it.
    let shadow = ctx.pool(1)?;
    let scale = assemble::assemble(
        "shf__RuIR_RIR",
        &[
            ("Rd", assemble::OpVal::Int(shadow)),
            ("Ra", assemble::OpVal::Int(ra)),
            ("Sb", assemble::OpVal::Int(shift)),
            ("Rc", assemble::OpVal::Int(255)),
            ("dir", assemble::OpVal::Str("L")),
            ("fmt", assemble::OpVal::Str("U32")),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble SHF for stride".into()))?;
    let mut plain = put_operand(d, OP_STRIDE, 0, 75)?;
    plain = put_operand_on_word(d, plain, OP_RA, shadow as u64, 75)?;
    Ok(vec![
        Item::new(scale | wait, i, "stride", true),
        late(d.name, plain, i, "on the product")?,
    ])
}

fn translate_uldc(ctx: &mut Ctx, i: usize, d: &Decoded, w: u128) -> Result<Vec<Item>, Refused> {
    let sz_val = d.op_or(OP_SZ, 0);
    let urd = d.op_or(OP_URD, 63);
    let sa_bank = d.op_or(OP_SA_BANK, 0);
    let sa_addr = d.op_or(OP_SA_ADDR, 0);

    let upg = d.op_or(OP_UPG, 7);
    let upg_not = d.op_or(OP_UPG_AT_NOT, 0);
    let guard = vec![
        ("Pg", assemble::OpVal::Int(ctx.p(upg)?)),
        ("Pg_not", assemble::OpVal::Int(upg_not)),
    ];
    // The Pascal target's constant-bank MOV (`lower_mov_const`) carries the predicate and not
    // its inversion: an inverted uniform guard refuses there rather than run on the wrong side
    // of its compare (the sm_70 word below carries it).
    if ctx.target_sm == 61 && upg_not != 0 {
        return Err(Refused(format!(
            "{} at 0x{:x} inverts its uniform guard - the Pascal lowering takes the plain word",
            d.name,
            16 * i
        )));
    }

    // Determine size from enum value (SZ_U8_S8_U16_S16_32_64 enum of uldc_const__RCR)
    let sizes: Vec<&str> = match sz_val {
        0 => vec!["U8"],
        1 => vec!["S8"],
        2 => vec!["U16"],
        3 => vec!["S16"],
        4 => vec!["32"],
        5 => vec!["64"],
        _ => vec![],
    };
    let small = sizes.iter().find(|&&s| matches!(s, "U8" | "S8" | "U16" | "S16"));
    if let Some(kind) = small {
        let bits: u32 = kind[1..].parse().unwrap_or(8);
        let at = sa_addr % 4;
        if at * 8 + bits > 32 {
            return Err(Refused(format!(
                "ULDC of bytes that straddle two words at 0x{:x}",
                16 * i
            )));
        }
        let r = ctx.r(urd)?;
        let pg61 = ctx.p(upg)?;
        let mut out = vec![];
        // the word the bytes sit in: the Maxwell address the shared helper makes of it
        // (cbank_addr61 - the parameter and system areas move; the 32/64-bit path below
        // goes through the same lower)
        let mov_word: u128 = if ctx.target_sm == 61 {
            super::pascal::lower_mov_const(r, pg61, sa_bank, sa_addr / 4).into()
        } else {
            let mut ops = guard.clone();
            ops.push(("Rd", assemble::OpVal::Int(r)));
            ops.push(("Sb_bank", assemble::OpVal::Int(sa_bank)));
            ops.push(("Sb_addr", assemble::OpVal::Int(sa_addr / 4)));
            assemble::assemble("mov__RCR_RC", &ops).ok_or_else(|| Refused("cannot assemble MOV for ULDC".into()))?
        };
        out.push(Item::new(mov_word, i, "constant", true));
        let up = 32 - bits - 8 * at;
        if ctx.target_sm == 61 {
            if up > 0 {
                let shl = super::pascal::lower_shift_imm(r, r, pg61, 0, false, up)?;
                out.push(Item::new(shl.into(), i, "bytes", true));
            }
            let shr = super::pascal::lower_shift_imm(r, r, pg61, 1, kind.starts_with('S'), 32 - bits)?;
            out.push(Item::new(shr.into(), i, "bytes", true));
            return Ok(out);
        }
        if up > 0 {
            let mut ops2 = guard.clone();
            ops2.extend([
                ("Rd", assemble::OpVal::Int(r)),
                ("Ra", assemble::OpVal::Int(r)),
                ("Sb", assemble::OpVal::Int(up)),
                ("Rc", assemble::OpVal::Int(255)),
                ("dir", assemble::OpVal::Str("L")),
                ("fmt", assemble::OpVal::Str("U32")),
            ]);
            out.push(Item::new(
                assemble::assemble("shf__RuIR_RIR", &ops2)
                    .ok_or_else(|| Refused("cannot assemble SHF for ULDC".into()))?,
                i,
                "bytes",
                true,
            ));
        }
        let fmt_str = if kind.starts_with('S') { "S32" } else { "U32" };
        let mut ops3 = guard.clone();
        ops3.extend([
            ("Rd", assemble::OpVal::Int(r)),
            ("Ra", assemble::OpVal::Int(255)),
            ("Sb", assemble::OpVal::Int(32 - bits)),
            ("Rc", assemble::OpVal::Int(r)),
            ("dir", assemble::OpVal::Str("R")),
            ("fmt", assemble::OpVal::Str(fmt_str)),
            ("hilo", assemble::OpVal::Str("HI")),
        ]);
        let last =
            assemble::assemble("shf__RuIR_RIR", &ops3).ok_or_else(|| Refused("cannot assemble SHF for ULDC".into()))?;
        let last = (last & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
        out.push(Item::new(last, i, "bytes", true));
        return Ok(out);
    }

    if !sizes.iter().any(|&s| s == "32" || s == "64") {
        return Err(Refused(format!("ULDC of {} bits at 0x{:x}", sizes.join("/"), 16 * i)));
    }
    if !sa_addr.is_multiple_of(4) {
        return Err(Refused(format!(
            "ULDC of a constant that is not at a multiple of 4 at 0x{:x}",
            16 * i
        )));
    }
    let is_64 = sizes.contains(&"64");
    let n_halves = if is_64 { 2 } else { 1 };
    let mut out = vec![];
    for half in 0..n_halves {
        let rd = ctx.r(urd + half)?;
        let word: u128 = if ctx.target_sm == 61 {
            // the Pascal target: the constant-bank MOV the anchor-verified lower builds
            // (the Maxwell MOV of c[bank][word])
            super::pascal::lower_mov_const(rd, ctx.p(upg)?, sa_bank, sa_addr / 4 + half).into()
        } else {
            let mut ops = guard.clone();
            ops.push(("Rd", assemble::OpVal::Int(rd)));
            ops.push(("Sb_bank", assemble::OpVal::Int(sa_bank)));
            ops.push(("Sb_addr", assemble::OpVal::Int(sa_addr / 4 + half)));
            assemble::assemble("mov__RCR_RC", &ops).ok_or_else(|| Refused("cannot assemble MOV for ULDC".into()))?
        };
        out.push(Item::new(word, i, "constant", true));
    }
    if ctx.target_sm != 61 {
        let last = out.last_mut().unwrap();
        last.word = (last.word & !(31u128 << USCHED)) | (w & (31u128 << USCHED));
    }
    Ok(out)
}

/// A constant at a place that a uniform register gives. Turing has it at once. On Volta a load of
/// constants brings it some cycles later and says so on a scoreboard, which what follows was not
/// written to wait for: an instruction that does nothing waits for it there. (By then the load has
/// long read the register: it needs no copy.)
fn translate_uldc_at_index(ctx: &mut Ctx, i: usize, d: &Decoded, wait: u128) -> Result<Vec<Item>, Refused> {
    use assemble::OpVal::Int;
    if d.op_or(OP_URA, 63) == 63 {
        return Err(Refused(format!(
            "ULDC at an index that is the zero register at 0x{:x}",
            16 * i
        )));
    }
    let guard = ctx.p(d.op_or(OP_UPG, 7))?;
    let to = ctx.r(d.op_or(OP_URD, 63))?;
    let index = ctx.r(d.op_or(OP_URA, 63))?;
    let load = assemble::assemble(
        "ldc__RaNonRZ",
        &[
            ("Pg", Int(guard)),
            ("Pg_not", Int(d.op_or(OP_UPG_AT_NOT, 0))),
            ("sz", Int(d.op_or(OP_SZ, 0))),
            ("Rd", Int(to)),
            ("Ra", Int(index)),
            ("Sa_bank", Int(d.op_or(OP_SA_BANK, 0))),
            ("Ra_offset", Int(d.op_or(OP_SA_OFFSET, 0))),
            ("dst_wr_sb", Int(ARRIVES)),
        ],
    )
    .ok_or_else(|| Refused("cannot assemble LDC for ULDC".into()))?;
    let arrived =
        (with_stall(NOP, 1, false) & !(31u128 << USCHED)) | (d.word & (31u128 << USCHED)) | (1u128 << (WAIT + ARRIVES));
    Ok(vec![
        Item::new(load | wait, i, "constant at an index", true),
        Item::new(arrived, i, "until it is there", true),
    ])
}
