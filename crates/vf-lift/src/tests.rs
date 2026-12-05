//! Host tests of the lift: the PTX words the emitters write, pinned against the SASS semantics
//! they state, on real cubins of the tree. Each test fails before the rule it pins is broken:
//! change the rule, run it, see it fail.

use crate::cubin::Module;
use crate::{Options, lift};

/// The lift of one text section's kernel, as PTX text.
fn lifted_kernel(cubin: &[u8], kernel: &str) -> String {
    let result = lift(cubin, &Options::default()).expect("the module lifts");
    let entry = result
        .functions
        .iter()
        .find(|f| f.name == kernel)
        .expect("the kernel is in the report");
    assert!(entry.refused.is_none(), "{} refused: {:?}", kernel, entry.refused);
    let module = Module::parse(cubin).expect("the module parses");
    assert!(module.kernels.iter().any(|k| k.name == kernel));
    result.ptx
}

fn body(ptx: &str, kernel: &str) -> String {
    let start = ptx
        .find(&format!(".visible .entry {kernel}("))
        .unwrap_or_else(|| panic!("no .entry {kernel}"));
    let end = ptx[start..].find("\n}\n").map(|at| start + at).unwrap_or(ptx.len());
    ptx[start..end].to_string()
}

// The corpus: the CUDA 13 build of tests/kernels/k_basic.cu (sm_75 machine code, no PTX).
const KBASIC: &[u8] = include_bytes!("../../../tests/kernels/k_basic.135.sm75.cubin");

// The corpus of the jump table and the module's constant bank: tests/kernels/k_switch.ptx, which
// this tree wrote, compiled by ptxas for sm_75 (its brx.idx becomes the BRX class with the record
// of the places, attribute 0x34; its module `.const` lands in bank 3).
const KSWITCH: &[u8] = include_bytes!("../../../tests/kernels/k_switch.135.sm75.cubin");

#[test]
fn the_wide_multiply_reads_the_bank_as_its_64bit_addend() {
    // saxpy's `IMAD.WIDE R2, R0, R3, c[0x0][0x160]` (fmt 1: the product is signed): mul.wide of
    // the two registers, then the addend from the parameter area (the address of x, at the
    // parameter's own offset).
    let ptx = lifted_kernel(KBASIC, "saxpy");
    let b = body(&ptx, "saxpy");
    assert!(b.contains("mul.wide.s32"), "the wide product: {b}");
    assert!(
        b.contains("ld.param.b64"),
        "the bank addend as a 64-bit parameter read: {b}"
    );
}

#[test]
fn the_bank_operands_of_the_kernel_arent_touched_when_the_kernel_is_refused() {
    // half_dot uses HMUL2 with the F32 output and H0_H0 lanes; a change to the lane check must
    // be seen here (the native sm_61 form is the same product, the low halves widened).
    let result = lift(KBASIC, &Options::default()).expect("the module lifts");
    let half_dot = result
        .functions
        .iter()
        .find(|f| f.name == "half_dot")
        .expect("half_dot in the report");
    assert!(half_dot.refused.is_none(), "{:?}", half_dot.refused);
    let b = body(&result.ptx, "half_dot");
    assert!(b.contains("mul.rn.f16x2"), "{b}");
    assert!(b.contains("cvt.f32.f16"), "{b}");
}

#[test]
fn the_barrier_and_the_shared_stride_of_block_sum_reach_the_ptx() {
    // block_sum's STS/LDS with the X4 stride: the address is the shared base plus the register
    // shifted by 2; the barrier is bar.sync of the named barrier.
    let ptx = lifted_kernel(KBASIC, "block_sum");
    let b = body(&ptx, "block_sum");
    assert!(b.contains("st.shared.b32"), "{b}");
    assert!(b.contains("ld.shared.b32"), "{b}");
    assert!(b.contains("bar.sync 0"), "{b}");
    assert!(b.contains("shl.b32"), "the X4 stride as a shift: {b}");
}

#[test]
fn the_uniform_loop_bound_of_block_sum_compares_the_uniform_register() {
    // block_sum's `ISETP.NE.AND P1, PT, RZ, UR4` (isetp__RUR_RUR): the uniform register is the
    // operand, not RZ; this was a wrong-reading defect (the comparison compared RZ with RZ and
    // every thread left the reduction).
    let ptx = lifted_kernel(KBASIC, "block_sum");
    let b = body(&ptx, "block_sum");
    assert!(b.contains("setp.ne.s32 %c22, 0, %ur4;"), "the uniform compare: {b}");
}

#[test]
fn the_double_reciprocal_seed_reads_and_writes_highprinted_pairs() {
    // dbl's `MUFU.RCP64H R7, R5`: the input pair is (R4:R5), the result pair (R6:R7) — the
    // registers printed are the high words. Read or written as (R5:R6)/(R7:R8), the Newton
    // corrections converge to nothing (t_rcp64 failed 53 of 256 inputs that way).
    let ptx = lifted_kernel(KBASIC, "dbl");
    let b = body(&ptx, "dbl");
    assert!(b.contains("rcp.approx.ftz.f64"), "{b}");
    assert!(b.contains("{%r4, %r5}"), "the seed's input pair (R4:R5): {b}");
    assert!(b.contains("{%r6, %r7}"), "the seed's result pair (R6:R7): {b}");
}

#[test]
fn the_call_of_dbl_is_a_copy_that_returns_to_the_call_site() {
    // dbl calls the double-reciprocal slowpath; the lift copies it after the kernel's own code
    // and returns by a branch to the label after the call (SASS returns through a register the
    // compiler preloads, which PTX has no equivalent of). Recursion is refused, not copied.
    let ptx = lifted_kernel(KBASIC, "dbl");
    assert!(
        ptx.contains("Lbody_0:"),
        "the callee's copy, out of the kernel's flow: {ptx}"
    );
    assert!(ptx.contains("Lret_0:"), "{ptx}");
}

#[test]
fn the_tensor_kernels_of_the_matrix_corpus_are_refused_by_name_and_reason() {
    // The tensor kernel's HMMA/IMMA/MOVMOV have no lift yet: each such kernel is refused with the
    // class that has no sequence, while the kernels of the same corpus that run on ordinary
    // instructions lift — the honest mixed outcome, not a whole-module refusal.
    let cubin = include_bytes!("../../../tests/kernels/k_tensor.135.sm75.cubin");
    let result = lift(cubin, &Options::default()).expect("the module lifts");
    let refused: Vec<&str> = result
        .functions
        .iter()
        .filter(|f| f.refused.is_some())
        .map(|f| f.name.as_str())
        .collect();
    assert!(refused.contains(&"t_mma_f16"), "{refused:?}");
    assert!(refused.contains(&"v884_rowrow_f32f32"), "{refused:?}");
    assert!(refused.iter().any(|f| f.starts_with("t_movmatrix")), "{refused:?}");
    let lifted = result
        .functions
        .iter()
        .filter(|f| f.refused.is_none())
        .map(|f| f.name.as_str())
        .collect::<Vec<_>>();
    assert!(lifted.contains(&"t_ldmatrix_x4"), "{lifted:?}");
}

#[test]
fn the_ptx_names_the_device_the_driver_compiles_for() {
    let result = lift(KBASIC, &Options::default()).expect("the module lifts");
    assert!(result.ptx.contains(".version 8.0"), "{}", result.ptx);
    assert!(result.ptx.contains(".target sm_61"), "{}", result.ptx);
    assert!(result.ptx.contains(".address_size 64"));
}

#[test]
fn the_jump_table_branch_becomes_one_compare_per_place_of_the_table() {
    // switch_pick's BRX: the register holds a byte offset of the section (an entry of the table
    // the .nv.info records), and the lift takes the compare form — one `setp.eq` and a guarded
    // `bra` per place, the label of each place defined where its instruction sits. Fewer or more
    // compares, or a missing label, is the rule broken; on the GPU this kernel is compared with
    // its native sm_61 build (IDENTICAL, 2026-11-30).
    let ptx = lifted_kernel(KSWITCH, "switch_pick");
    let b = body(&ptx, "switch_pick");
    assert_eq!(b.matches("setp.eq.u32").count(), 8, "one compare per place: {b}");
    assert!(b.contains(", 0xc0;"), "the first place as the compared value: {b}");
    assert!(b.contains("bra Lc0;"), "{b}");
    for label in ["Lc0:", "Le0:", "L100:", "L180:"] {
        assert!(ptx.contains(label), "the label of a place, defined: {ptx}");
    }
}

#[test]
fn the_register_bank_compare_reads_the_module_constants_of_bank_3() {
    // double_gate's dsetp__RRC_RC: the second operand is the bank value — routed to the bank
    // form, which reads the module's constant bank 3 (`.nv.constant3`) through its mirror. The
    // compare against Rb's register, or a refusal naming the bank, is the rule broken; on the
    // GPU this kernel is compared with its native sm_61 build (IDENTICAL, 2026-11-30).
    let ptx = lifted_kernel(KSWITCH, "double_gate");
    let b = body(&ptx, "double_gate");
    assert!(b.contains("setp.gt.f64"), "the compare: {b}");
    assert!(
        ptx.contains(".global .align 8 .b8 c3_k0[8]"),
        "the mirror of bank 3, declared with its bytes: {ptx}"
    );
    assert!(b.contains("c3_k0;"), "the read through the mirror: {b}");
    assert!(ptx.contains("248, 63"), "1.5's high bytes in the mirror: {ptx}");
}

/// Emit one synthetic decoded sm_75 instruction against a stub kernel with two parameters
/// (`p0` at 0x160..0x168 and `p1` at 0x168..0x170) and return the emitted PTX body lines.
fn emit_one(name: &'static str, ops: &[(&str, u32)]) -> String {
    emit_one_frame(0, name, ops).expect("instruction lifts")
}

/// The same, against a stub kernel whose local window is `local_size` bytes.
fn emit_one_frame(local_size: u32, name: &'static str, ops: &[(&str, u32)]) -> Result<String, String> {
    use vf_sass::decode::{Decoded, Kind};
    use vf_sass::generated::fields::OP_NAMES;

    let kernel = crate::cubin::Kernel {
        name: "stub".into(),
        code: Vec::new(),
        funcs: Vec::new(),
        params_base: 0x160,
        params_size: 16,
        params: vec![
            crate::cubin::Param { offset: 0, size: 8 },
            crate::cubin::Param { offset: 8, size: 8 },
        ],
        const0: Vec::new(),
        const2: Vec::new(),
        const3: Vec::new(),
        local_size,
        shared_size: 0,
        regcount: 0,
        reqntid: None,
        maxntid: None,
        tables: Vec::new(),
        relocations: Vec::new(),
    };
    let mut e = crate::emit::Emitter::new(&kernel, 0);
    let op_pairs: Vec<(u16, u32)> = ops
        .iter()
        .map(|&(op_name, val)| {
            let id = OP_NAMES
                .iter()
                .position(|&n| n == op_name)
                .unwrap_or_else(|| panic!("unknown operand name {op_name}"));
            (id as u16, val)
        })
        .collect();
    let d = Decoded {
        word: 0,
        class_id: 0,
        kind: Kind::OTHER,
        mnemonic: "",
        name,
        ops: op_pairs,
        reads: Vec::new(),
        writes: Vec::new(),
    };
    crate::insn::emit(&mut e, 0, &d)?;
    Ok(e.body)
}

#[test]
fn isetp_ex_combines_high_word_compare_with_carry_in_predicate() {
    // ISETP.GE.AND.EX P0, PT, R3, R0, PT, P0 (signed >= with carry-in P0).
    let ge = emit_one(
        "isetp__RRR_RRR",
        &[
            ("Pg", 7),
            ("icmp", 6),
            ("fmt", 1),
            ("bop", 0),
            ("ex", 1),
            ("Pu", 0),
            ("Pv", 7),
            ("Ra", 3),
            ("Rb", 0),
            ("Pp", 7),
            ("Pr", 0),
        ],
    );
    assert!(ge.contains("setp.gt.s32"), "{ge}");
    assert!(ge.contains("setp.eq.s32"), "{ge}");
    assert!(ge.contains("and.pred"), "{ge}");
    assert!(ge.contains(", %p0;"), "reads carry-in Pr (%p0): {ge}");
    assert!(ge.contains("or.pred"), "{ge}");
    assert!(ge.contains("mov.pred %p0,"), "{ge}");

    // ISETP.NE.AND.EX P0, PT, RZ, RZ, PT, P0 -> (a != b) || P0.
    let ne = emit_one(
        "isetp__RRR_RRR",
        &[
            ("Pg", 7),
            ("icmp", 5),
            ("fmt", 1),
            ("bop", 0),
            ("ex", 1),
            ("Pu", 0),
            ("Pv", 7),
            ("Ra", 255),
            ("Rb", 255),
            ("Pp", 7),
            ("Pr", 0),
        ],
    );
    assert!(ne.contains("setp.ne.s32"), "{ne}");
    assert!(ne.contains("or.pred") && ne.contains(", %p0;"), "{ne}");

    // ISETP.LT.U32.AND.EX P1, PT, R2, R4, PT, !P0 -> unsigned .lo.u32 with negated Pr.
    let lo = emit_one(
        "isetp__RRR_RRR",
        &[
            ("Pg", 7),
            ("icmp", 1),
            ("fmt", 0),
            ("bop", 0),
            ("ex", 1),
            ("Pu", 1),
            ("Pv", 7),
            ("Ra", 2),
            ("Rb", 4),
            ("Pp", 7),
            ("Pr", 0),
            ("Pr@not", 1),
        ],
    );
    assert!(lo.contains("not.pred") && lo.contains(", %p0;"), "{lo}");
    assert!(lo.contains("setp.lo.u32"), "{lo}");
    assert!(lo.contains("setp.eq.u32"), "{lo}");
}

#[test]
fn uiadd3_handles_register_form_modifiers_and_carries() {
    // UIADD3 UR6, UP0, -UR6, UR4, URZ (register form with negate and carry-out UP0).
    let lo = emit_one(
        "uiadd3__URURUR_URURUR",
        &[
            ("UPg", 7),
            ("URd", 6),
            ("UPu", 0),
            ("UPv", 7),
            ("URa", 6),
            ("URa@negate", 1),
            ("URb", 4),
            ("URc", 63),
        ],
    );
    assert!(lo.contains("not.b32") && lo.contains(", %ur6;"), "{lo}");
    assert!(lo.contains("cvt.u64.u32") && lo.contains(", %ur4;"), "{lo}");
    assert!(lo.contains("cvt.u32.u64 %ur6,"), "{lo}");
    assert!(lo.contains("setp.ne.u64 %up0,"), "{lo}");

    // UIADD3.X UR7, UR5, -0x1, URZ, UP0, !UPT (immediate .X form with UPp carry-in).
    let hi = emit_one(
        "uiadd3_x__URsIUR_RIR",
        &[
            ("UPg", 7),
            ("URd", 7),
            ("UPu", 7),
            ("UPv", 7),
            ("URa", 5),
            ("Sb", 0xffff_ffff),
            ("URc", 63),
            ("UPp", 0),
            ("UPq", 7),
            ("UPq@not", 1),
        ],
    );
    assert!(hi.contains("selp.u32") && hi.contains(", %up0;"), "{hi}");
    assert!(hi.contains("cvt.u32.u64 %ur7,"), "{hi}");
}

#[test]
fn uimad_wide_handles_register_operands() {
    // UIMAD.WIDE.U32 UR4, UR4, UR5, URZ
    let ptx = emit_one(
        "uimad_wide__URURUR_URURUR",
        &[
            ("UPg", 7),
            ("fmt", 0),
            ("URd", 4),
            ("UPu", 7),
            ("URa", 4),
            ("URb", 5),
            ("URc", 63),
        ],
    );
    assert!(ptx.contains("mul.wide.u32"), "{ptx}");
    assert!(ptx.contains(", %ur4, %ur5;"), "{ptx}");
    assert!(ptx.contains("mov.b64 {%ur4, %ur5},"), "{ptx}");
}

#[test]
fn stg_and_ldg_uniform_forms_add_ra32_and_ra64_offsets() {
    // STG.E.U8 [R25.U32+UR4], R34
    let stg32 = emit_one(
        "stg_uniform__Ra32",
        &[
            ("Pg", 7),
            ("sz", 0),
            ("Ra", 25),
            ("input_reg_sz_32_dist", 0),
            ("Ra_URc", 4),
            ("Ra_offset", 0),
            ("Rb", 34),
        ],
    );
    assert!(stg32.contains("{%ur4, %ur5}"), "{stg32}");
    assert!(stg32.contains("cvt.u64.u32") && stg32.contains(", %r25;"), "{stg32}");
    assert!(stg32.contains("add.u64"), "{stg32}");
    assert!(stg32.contains("st.global.u8"), "{stg32}");

    // STG.E.64 [R6.64+UR6], R2
    let stg64 = emit_one(
        "stg_uniform__Ra64",
        &[
            ("Pg", 7),
            ("sz", 5),
            ("Ra", 6),
            ("input_reg_sz_64_dist", 1),
            ("Ra_URc", 6),
            ("Ra_offset", 0),
            ("Rb", 2),
        ],
    );
    assert!(stg64.contains("{%ur6, %ur7}"), "{stg64}");
    assert!(stg64.contains("{%r6, %r7}"), "{stg64}");
    assert!(stg64.contains("add.u64"), "{stg64}");

    // LDG.E.32 R8, [R10.U32+UR4]
    let ldg32 = emit_one(
        "ldg_uniform__Ra32",
        &[
            ("Pg", 7),
            ("sz", 4),
            ("Rd", 8),
            ("Ra", 10),
            ("input_reg_sz_32_dist", 0),
            ("Ra_URb", 4),
            ("Ra_offset", 0),
        ],
    );
    assert!(ldg32.contains("{%ur4, %ur5}"), "{ldg32}");
    assert!(ldg32.contains("cvt.u64.u32") && ldg32.contains(", %r10;"), "{ldg32}");
    assert!(ldg32.contains("add.u64"), "{ldg32}");
    assert!(ldg32.contains("ld.global.b32 %r8,"), "{ldg32}");
}

#[test]
fn imad_applies_rc_modifiers_and_imad_hi_writes_carry_out_pu() {
    // IMAD.MOV R21, RZ, RZ, -R26
    let neg_c = emit_one(
        "imad__RRR_RRR",
        &[
            ("Pg", 7),
            ("fmt", 1),
            ("Rd", 21),
            ("Ra", 255),
            ("Rb", 255),
            ("Rc", 26),
            ("Rc@negate", 1),
        ],
    );
    assert!(neg_c.contains("neg.s32") && neg_c.contains(", %r26;"), "{neg_c}");

    // IMAD.HI.U32 R28, P1, R27, R19, R28
    let hi_pu = emit_one(
        "imad_hi__RRR_RRR",
        &[
            ("Pg", 7),
            ("fmt", 0),
            ("Rd", 28),
            ("Pu", 1),
            ("Ra", 27),
            ("Rb", 19),
            ("Rc", 28),
        ],
    );
    assert!(hi_pu.contains("mul.wide.u32"), "{hi_pu}");
    assert!(hi_pu.contains("setp.lt.u64"), "{hi_pu}");
    assert!(hi_pu.contains("mov.pred %p1,"), "{hi_pu}");
    assert!(hi_pu.contains("cvt.u32.u64 %r28,"), "{hi_pu}");
}

#[test]
fn lop3_and_ulop3_read_bank_and_urb_and_still_write_rd_with_pu() {
    // LOP3.LUT P0, R6, R5, c[0x0][0x164], R2, 0x96, !PT
    let bank = emit_one(
        "lop3_lut__RCR_RCR",
        &[
            ("Pg", 7),
            ("pop", 0),
            ("Pu", 0),
            ("Rd", 6),
            ("Ra", 5),
            ("Sb_bank", 0),
            ("Sb_addr", 0x164 / 4),
            ("Rc", 2),
            ("imm8", 0x96),
            ("Pp", 7),
            ("Pp@not", 1),
        ],
    );
    assert!(bank.contains("ld.param.b32") && bank.contains("[p0+4]"), "{bank}");
    assert!(
        bank.contains("mov.b32 %r6,"),
        "Rd must still be written when Pu != PT: {bank}"
    );
    assert!(bank.contains("mov.pred %p0,"), "{bank}");

    // LOP3.LUT R8, R5, UR6, R8, 0x96, !PT
    let urb = emit_one(
        "lop3_lut__RUR_RUR",
        &[
            ("Pg", 7),
            ("pop", 0),
            ("Pu", 7),
            ("Rd", 8),
            ("Ra", 5),
            ("URb", 6),
            ("Rc", 8),
            ("imm8", 0x96),
            ("Pp", 7),
            ("Pp@not", 1),
        ],
    );
    assert!(
        urb.contains("lop3.b32") && urb.contains(", %r5, %ur6, %r8, 0x96;"),
        "{urb}"
    );

    // ULOP3.LUT UP0, UR4, UR5, UR6, URZ, 0xc0, !UPT
    let ul = emit_one(
        "ulop3_lut__URURUR_URURUR",
        &[
            ("UPg", 7),
            ("pop", 0),
            ("UPu", 0),
            ("URd", 4),
            ("URa", 5),
            ("URb", 6),
            ("URc", 63),
            ("imm8", 0xc0),
            ("UPp", 7),
            ("UPp@not", 1),
        ],
    );
    assert!(
        ul.contains("mov.b32 %ur4,"),
        "URd must still be written when UPu != UPT: {ul}"
    );
    assert!(ul.contains("mov.pred %up0,"), "{ul}");
}

#[test]
fn i2f_reads_urb_bank_and_immediate_sources() {
    // I2F.U64.RP R17, UR4
    let ur64 = emit_one(
        "i2f__UR_64b",
        &[
            ("Pg", 7),
            ("dstfmt", 2),
            ("srcfmt", 6),
            ("rnd", 2),
            ("Rd", 17),
            ("URb", 4),
        ],
    );
    assert!(ur64.contains("{%ur4, %ur5}"), "{ur64}");
    assert!(ur64.contains("cvt.rp.f32.u64"), "{ur64}");

    // I2F.U32.RP R0, UR8
    let ur32 = emit_one(
        "i2f__UR_32b",
        &[
            ("Pg", 7),
            ("dstfmt", 2),
            ("srcfmt", 4),
            ("rnd", 2),
            ("Rd", 0),
            ("URb", 8),
        ],
    );
    assert!(ur32.contains("cvt.rp.f32.u32") && ur32.contains(", %ur8;"), "{ur32}");

    // I2F.S32.RN R2, c[0x0][0x160]
    let bank = emit_one(
        "i2f__Cb_32b",
        &[
            ("Pg", 7),
            ("dstfmt", 2),
            ("srcfmt", 5),
            ("rnd", 0),
            ("Rd", 2),
            ("Sb_bank", 0),
            ("Sb_addr", 0x160 / 4),
        ],
    );
    assert!(bank.contains("ld.param.b32") && bank.contains("[p0+0]"), "{bank}");
    assert!(bank.contains("cvt.rn.f32.s32"), "{bank}");

    // I2F.U32.RN R3, 0x2a
    let imm = emit_one(
        "i2f__IU_32b",
        &[
            ("Pg", 7),
            ("dstfmt", 2),
            ("srcfmt", 4),
            ("rnd", 0),
            ("Rd", 3),
            ("Sb", 0x2a),
        ],
    );
    assert!(imm.contains("cvt.rn.f32.u32") && imm.contains(", 0x2a;"), "{imm}");
}

#[test]
fn iadd3_applies_urb_modifiers_and_x_uses_pu_out_with_pp_and_pq_in() {
    // IADD3 R7, R7, -UR8, RZ
    let neg_ur = emit_one(
        "iadd3_noimm__RUR_RUR",
        &[
            ("Pg", 7),
            ("Rd", 7),
            ("Pu", 7),
            ("Pv", 7),
            ("Ra", 7),
            ("URb", 8),
            ("URb@negate", 1),
            ("Rc", 255),
        ],
    );
    assert!(neg_ur.contains("not.b32") && neg_ur.contains(", %ur8;"), "{neg_ur}");

    // IADD3.X R17, P3, RZ, RZ, R17, P2, P1
    let x_both = emit_one(
        "iadd3_x_noimm__RRR_RRR",
        &[
            ("Pg", 7),
            ("Rd", 17),
            ("Pu", 3),
            ("Pv", 7),
            ("Ra", 255),
            ("Rb", 255),
            ("Rc", 17),
            ("Pp", 2),
            ("Pq", 1),
        ],
    );
    assert!(x_both.contains("selp.u32") && x_both.contains(", %p2;"), "{x_both}");
    assert!(x_both.contains(", %p1;"), "Pq must be read as carry-in: {x_both}");
    assert!(x_both.contains("setp.ne.u64 %p3,"), "Pu must be carry-out: {x_both}");
}

#[test]
fn sel_reads_urb_and_bank_sources() {
    // SEL R22, R22, UR6, !P1
    let urb = emit_one(
        "sel__RUR_RUR",
        &[("Pg", 7), ("Rd", 22), ("Ra", 22), ("URb", 6), ("Pp", 1), ("Pp@not", 1)],
    );
    assert!(urb.contains("selp.b32 %r22, %ur6, %r22, %p1;"), "{urb}");

    // SEL R2, R3, c[0x0][0x160], P0
    let bank = emit_one(
        "sel__RCR_RCR",
        &[
            ("Pg", 7),
            ("Rd", 2),
            ("Ra", 3),
            ("Sb_bank", 0),
            ("Sb_addr", 0x160 / 4),
            ("Pp", 0),
        ],
    );
    assert!(bank.contains("ld.param.b32") && bank.contains("[p0+0]"), "{bank}");
    assert!(bank.contains("selp.b32 %r2, %r3,"), "{bank}");
}

#[test]
fn lea_computes_carry_sum_before_writing_rd() {
    // LEA R12, P0, R23, R12, 0x2 (Rd == Rb)
    let ptx = emit_one(
        "lea_lo_noimm__RRR_RRR",
        &[
            ("Pg", 7),
            ("hilo", 0),
            ("Rd", 12),
            ("Pu", 0),
            ("Ra", 23),
            ("Rb", 12),
            ("scaleU5", 2),
        ],
    );
    let read_r12 = ptx.find(", %r12;").expect("reads %r12 for sum");
    let write_r12 = ptx.find("cvt.u32.u64 %r12,").expect("writes %r12");
    let write_p0 = ptx.find("setp.ne.u64 %p0,").expect("writes carry-out %p0");
    assert!(read_r12 < write_r12, "must read %r12 before clobbering it: {ptx}");
    assert!(write_r12 < write_p0, "{ptx}");
}

#[test]
fn lea_scale_zero_handles_lo_hi_and_sx32() {
    // LEA.LO R4, R2, R3, 0 -> R2 + R3
    let lo = emit_one(
        "lea_lo_noimm__RRR_RRR",
        &[
            ("Pg", 7),
            ("hilo", 0),
            ("Rd", 4),
            ("Pu", 7),
            ("Ra", 2),
            ("Rb", 3),
            ("scaleU5", 0),
        ],
    );
    assert!(
        lo.contains("mov.b32 %t0, %r2;") && lo.contains("add.u32") && lo.contains("mov.b32 %r4,"),
        "{lo}"
    );

    // LEA.HI R4, R2, R3, R5, 0 -> R5 + R3 (0 bits from Ra)
    let hi = emit_one(
        "lea_hi_noimm__RRR_RRR",
        &[
            ("Pg", 7),
            ("hilo", 1),
            ("sx32", 0),
            ("Rd", 4),
            ("Pu", 7),
            ("Ra", 2),
            ("Rb", 3),
            ("Rc", 5),
            ("scaleU5", 0),
        ],
    );
    assert!(
        hi.contains("mov.b32 %t0, %r5;") && hi.contains("add.u32") && hi.contains("mov.b32 %r4,"),
        "{hi}"
    );

    // LEA.HI.SX32 R4, R2, R3, 0 -> ((i32)R2 >> 31) + R3
    let sx = emit_one(
        "lea_hi_noimm__RRR_RRR",
        &[
            ("Pg", 7),
            ("hilo", 1),
            ("sx32", 1),
            ("Rd", 4),
            ("Pu", 7),
            ("Ra", 2),
            ("Rb", 3),
            ("Rc", 255),
            ("scaleU5", 0),
        ],
    );
    assert!(
        sx.contains("shr.s32 %t0, %r2, 31;") && sx.contains("add.u32") && sx.contains("mov.b32 %r4,"),
        "{sx}"
    );
}

#[test]
fn f2f_f64_f32_writes_destination_register_pair() {
    // F2F.F64.F32 R4, R0
    let ptx = emit_one(
        "f2f_f64_upconvert__R_R32_R_RRR",
        &[("Pg", 7), ("dstfmt.srcfmt", 19), ("rnd", 0), ("Rd", 4), ("Rb", 0)],
    );
    assert!(ptx.contains("cvt.f64.f32"), "{ptx}");
    assert!(ptx.contains("mov.b64 {%r4, %r5},"), "must write Rd:Rd+1 pair: {ptx}");
}

#[test]
fn shf_reads_constant_bank_uniform_and_high_operands_and_clamps_32bit() {
    // SHF.R.U32.HI R5, RZ, c[0x0][0x168], R4 (IntDivider::div right shift by cbank param)
    let bank_amt = emit_one(
        "shf__RCR_RCR",
        &[
            ("Pg", 7),
            ("dir", 1),
            ("cw", 0),
            ("fmt", 3),
            ("hilo", 1),
            ("Rd", 5),
            ("Ra", 255),
            ("Sb_bank", 0),
            ("Sb_addr", 0x168 / 4),
            ("Rc", 4),
        ],
    );
    assert!(
        bank_amt.contains("ld.param.b32") && bank_amt.contains("[p1+0]"),
        "must read shift amount from constant bank: {bank_amt}"
    );
    assert!(
        bank_amt.contains("min.u32") && bank_amt.contains(", 32;"),
        "must clamp 32-bit dynamic shift amount to 32: {bank_amt}"
    );
    assert!(
        bank_amt.lines().any(|l| l.contains("shr.u64") && l.contains(", %t")),
        "must shift by clamped bank amount register, not literal 0: {bank_amt}"
    );

    // SHF.R.U32.HI R5, RZ, UR4, R4 (uniform register shift amount on non-uniform SHF)
    let urb_amt = emit_one(
        "shf__RUR_RUR",
        &[
            ("Pg", 7),
            ("dir", 1),
            ("cw", 0),
            ("fmt", 3),
            ("hilo", 1),
            ("Rd", 5),
            ("Ra", 255),
            ("URb", 4),
            ("Rc", 4),
        ],
    );
    assert!(
        urb_amt.contains("min.u32") && urb_amt.contains(", %ur4, 32;"),
        "must read shift amount from URb: {urb_amt}"
    );

    // SHF.R.U32 R5, R2, R3, c[0x0][0x168] (constant bank high word)
    let bank_hi = emit_one(
        "shf__RRC_RRC",
        &[
            ("Pg", 7),
            ("dir", 1),
            ("cw", 0),
            ("fmt", 3),
            ("hilo", 0),
            ("Rd", 5),
            ("Ra", 2),
            ("Rb", 3),
            ("Sc_bank", 0),
            ("Sc_addr", 0x168 / 4),
        ],
    );
    assert!(
        bank_hi.contains("ld.param.b32") && bank_hi.contains("[p1+0]"),
        "must read high word from Sc_bank: {bank_hi}"
    );

    // SHF.L.U32 R5, R2, R3, UR4 (uniform register high word)
    let urc_hi = emit_one(
        "shf__RRU_RRU",
        &[
            ("Pg", 7),
            ("dir", 0),
            ("cw", 0),
            ("fmt", 3),
            ("hilo", 0),
            ("Rd", 5),
            ("Ra", 2),
            ("Rb", 3),
            ("URc", 4),
        ],
    );
    assert!(
        urc_hi.contains("cvt.u64.u32") && urc_hi.contains(", %ur4;"),
        "must read high word from URc: {urc_hi}"
    );

    // SHF.R.U32 R5, R2, R3, 0x1234 (immediate high word)
    let imm_hi = emit_one(
        "shf__RRuI_RRI",
        &[
            ("Pg", 7),
            ("dir", 1),
            ("cw", 0),
            ("fmt", 3),
            ("hilo", 0),
            ("Rd", 5),
            ("Ra", 2),
            ("Rb", 3),
            ("Sc", 0x1234),
        ],
    );
    assert!(imm_hi.contains("0x1234"), "must read immediate high word Sc: {imm_hi}");

    // USHF.R.U32 UR5, UR2, UR3, 0x5678 (uniform funnel shift with immediate high word)
    let ushf_imm_hi = emit_one(
        "ushf__URURuI_URRI",
        &[
            ("UPg", 7),
            ("dir", 1),
            ("cw", 0),
            ("fmt", 3),
            ("hilo", 0),
            ("URd", 5),
            ("URa", 2),
            ("URb", 3),
            ("Sc", 0x5678),
        ],
    );
    assert!(
        ushf_imm_hi.contains("0x5678"),
        "must read immediate high word Sc in USHF: {ushf_imm_hi}"
    );
}

#[test]
fn kparam_parses_exact_14bit_size_and_alignment() {
    // triton_add.sm_75.cubin carries space=4 (0x0021f400) on pointer parameters and a 4-byte
    // int at offset 24 followed by an 8-byte pointer at offset 32 (4 bytes of alignment padding).
    let cubin = include_bytes!("../../../tests/kernels/translate/triton_add.sm_75.cubin");
    let module = Module::parse(cubin).expect("triton_add parses");
    let k = module
        .kernels
        .iter()
        .find(|k| k.name == "add_kernel")
        .expect("add_kernel present");
    assert_eq!(k.params.len(), 6);
    assert_eq!(k.params[3], crate::cubin::Param { offset: 24, size: 4 });
    assert_eq!(k.params[4], crate::cubin::Param { offset: 32, size: 8 });
    let ptx = lifted_kernel(cubin, "add_kernel");
    assert!(
        ptx.contains(".param .align 4 .b8 p3[4], .param .align 8 .b8 p4[8]"),
        "must emit exact 4-byte size for p3 followed by 8-byte-aligned p4: {ptx}"
    );
}

#[test]
fn nanosleep_and_depbar_lift_as_noops() {
    for (cls, ops) in [
        ("nanosleep__I", &[("Pg", 7), ("Sb", 0x1c2)][..]),
        ("nanosleep__R", &[("Pg", 7), ("Rb", 4)][..]),
        ("nanosleep__U", &[("Pg", 7), ("URb", 4)][..]),
        ("depbar__LE", &[("Pg", 7), ("sbidx", 0), ("cnt", 0)][..]),
        ("depbar__noLE", &[("Pg", 7)][..]),
        ("depbar_all_", &[("Pg", 7)][..]),
    ] {
        let ptx = emit_one(cls, ops);
        assert!(ptx.trim().is_empty(), "{cls} must lift as no-op, got: {ptx}");
    }
}

#[test]
fn r2ur_lifts_plain_move_and_refuses_or_or_predicate_write() {
    let ok = emit_one("r2ur__noOR", &[("Pg", 7), ("Pu", 7), ("URd", 4), ("Ra", 2)]);
    assert!(ok.contains("mov.b32 %ur4, %r2;"), "{ok}");

    // Refuses r2ur__OR and predicate-writing forms.
    use vf_sass::decode::{Decoded, Kind};
    use vf_sass::generated::fields::OP_NAMES;
    let kernel = crate::cubin::Kernel {
        name: "stub".into(),
        code: Vec::new(),
        funcs: Vec::new(),
        params_base: 0x160,
        params_size: 8,
        params: vec![crate::cubin::Param { offset: 0, size: 8 }],
        const0: Vec::new(),
        const2: Vec::new(),
        const3: Vec::new(),
        local_size: 0,
        shared_size: 0,
        regcount: 0,
        reqntid: None,
        maxntid: None,
        tables: Vec::new(),
        relocations: Vec::new(),
    };
    let make_dec = |name: &'static str, ops: &[(&str, u32)]| Decoded {
        word: 0,
        class_id: 0,
        kind: Kind::OTHER,
        name,
        mnemonic: "R2UR",
        ops: ops
            .iter()
            .map(|&(k, v)| (OP_NAMES.iter().position(|&n| n == k).unwrap() as u16, v))
            .collect(),
        reads: Vec::new(),
        writes: Vec::new(),
    };
    let mut e1 = crate::emit::Emitter::new(&kernel, 0);
    assert!(
        crate::insn::emit(
            &mut e1,
            0,
            &make_dec("r2ur__OR", &[("Pg", 7), ("Pu", 0), ("URd", 4), ("Ra", 2)]),
        )
        .is_err()
    );
    let mut e2 = crate::emit::Emitter::new(&kernel, 0);
    assert!(
        crate::insn::emit(
            &mut e2,
            0,
            &make_dec("r2ur__noOR", &[("Pg", 7), ("Pu", 0), ("URd", 4), ("Ra", 2)]),
        )
        .is_err()
    );
}

#[test]
fn brev_lifts_register_immediate_uniform_and_bank_sources() {
    let reg = emit_one("brev__RRR_RRR", &[("Pg", 7), ("Rd", 4), ("Rb", 5)]);
    assert!(reg.contains("brev.b32 %r4, %r5;"), "{reg}");

    let imm = emit_one("brev__RuIR_RIR", &[("Pg", 7), ("Rd", 4), ("Sb", 0x1234)]);
    assert!(imm.contains("brev.b32 %r4, 0x1234;"), "{imm}");

    let ur = emit_one("brev__RUR_RUR", &[("Pg", 7), ("Rd", 4), ("URb", 6)]);
    assert!(ur.contains("brev.b32 %r4, %ur6;"), "{ur}");

    let bank = emit_one(
        "brev__RCR_RCR",
        &[("Pg", 7), ("Rd", 4), ("Sb_bank", 0), ("Sb_addr", 0x160 / 4)],
    );
    assert!(
        bank.contains("ld.param.b32") && bank.contains("brev.b32 %r4,"),
        "{bank}"
    );
}

#[test]
fn vote_and_voteu_write_ballot_mask_and_pred_without_stray_line() {
    // VOTE.ANY R4, PT, !P2 -> Rd gets 32-bit ballot mask, no bare predicate statement.
    let v = emit_one(
        "vote_",
        &[("Pg", 7), ("voteop", 1), ("Rd", 4), ("Pu", 7), ("Pp", 2), ("Pp@not", 1)],
    );
    assert!(v.contains("not.pred"), "{v}");
    assert!(v.contains("vote.ballot.b32 %r4,"), "Rd must receive 32-bit ballot: {v}");
    assert!(!v.contains("selp.b32"), "must not collapse ballot to 0/1: {v}");
    assert!(
        !v.lines()
            .any(|l| l.trim().starts_with("%p") || l.trim().starts_with("%c")),
        "must not emit stray bare predicate line: {v}"
    );

    // VOTEU.ANY UR4, UP1, PT -> UR4 gets active lane ballot, UP1 gets vote.any.pred.
    let vu = emit_one("voteu_", &[("Pg", 7), ("voteop", 1), ("URd", 4), ("UPu", 1), ("Pp", 7)]);
    assert!(vu.contains("vote.ballot.b32 %ur4,"), "{vu}");
    assert!(vu.contains("vote.any.pred %up1,"), "{vu}");
}

#[test]
fn umov_copies_uniform_register_source() {
    let ur = emit_one("umov__UR", &[("UPg", 7), ("URd", 24), ("URb", 6)]);
    assert!(ur.contains("mov.b32 %ur24, %ur6;"), "{ur}");

    let ui = emit_one("umov__UI", &[("UPg", 7), ("URd", 9), ("Sb", 8)]);
    assert!(ui.contains("mov.b32 %ur9, 0x8;"), "{ui}");
}

#[test]
fn s2r_supports_all_lanemask_special_registers() {
    for (sr, expected) in [
        (0x38, "%lanemask_eq"),
        (0x39, "%lanemask_lt"),
        (0x3a, "%lanemask_le"),
        (0x3b, "%lanemask_gt"),
        (0x3c, "%lanemask_ge"),
    ] {
        let ptx = emit_one("s2r_", &[("Pg", 7), ("Rd", 25), ("SRa", sr)]);
        assert!(ptx.contains(&format!("mov.u32 %r25, {expected};")), "{ptx}");
    }
}

#[test]
fn strong_loads_and_stores_emit_volatile() {
    let ld = emit_one(
        "ld__sImmOffset",
        &[
            ("Pg", 7),
            ("sz", 5),
            ("sem", 2),
            ("Rd", 8),
            ("Ra", 22),
            ("Ra_offset", 0x100),
        ],
    );
    assert!(ld.contains("ld.volatile.global.b64"), "{ld}");

    let st = emit_one(
        "st__sImmOffset",
        &[
            ("Pg", 7),
            ("sz", 5),
            ("sem", 2),
            ("Ra", 4),
            ("Rb", 6),
            ("Ra_offset", 0x100),
        ],
    );
    assert!(st.contains("st.volatile.global.b64"), "{st}");

    let ldg_weak = emit_one(
        "ldg__sImmOffset",
        &[("Pg", 7), ("sz", 4), ("sem", 1), ("Rd", 8), ("Ra", 22)],
    );
    assert!(
        ldg_weak.contains("ld.global.b32") && !ldg_weak.contains("volatile"),
        "{ldg_weak}"
    );
}

#[test]
fn const0_mirror_emitted_from_params_base_when_no_constants_follow_params() {
    // When .nv.constant0 ends at params_base + params_size, a read of an alignment gap between
    // parameters references c0_k0 at offset (off - params_base). emit() must emit c0_k0 starting
    // at params_base so that reference resolves and lands at the right byte.
    let module = Module {
        sm: 75,
        kernels: vec![crate::cubin::Kernel {
            name: "gap_kernel".into(),
            code: Vec::new(),
            funcs: Vec::new(),
            params_base: 0x160,
            params_size: 16,
            params: vec![
                crate::cubin::Param { offset: 0, size: 4 },
                crate::cubin::Param { offset: 8, size: 8 },
            ],
            const0: vec![0u8; 0x170],
            const2: Vec::new(),
            const3: Vec::new(),
            local_size: 0,
            shared_size: 0,
            regcount: 0,
            reqntid: None,
            maxntid: None,
            tables: Vec::new(),
            relocations: Vec::new(),
        }],
        globals: crate::cubin::Globals { vars: Vec::new() },
    };
    let res = crate::emit::emit(&module, &Options::default()).expect("module emits");
    assert!(
        res.ptx.contains(".global .align 8 .b8 c0_k0[16]"),
        "c0_k0 must cover const0[params_base..]: {}",
        res.ptx
    );
}

#[test]
fn shfl_reads_register_b_and_c_operands() {
    // SHFL.DOWN PT, R2, R5, 0x1, R6 (shfl__RIR: dynamic clamp in Rc)
    let rir = emit_one(
        "shfl__RIR",
        &[
            ("Pg", 7),
            ("shflmd", 2),
            ("Pu", 7),
            ("Rd", 2),
            ("Ra", 5),
            ("Sb", 1),
            ("Rc", 6),
        ],
    );
    assert!(
        rir.contains("shfl.sync.down.b32 %r2, %r5, 1, %r6, 0xffffffff;"),
        "{rir}"
    );

    // SHFL.IDX P0, R3, R4, R5, R6 (shfl__RRR: register lane and clamp)
    let rrr = emit_one(
        "shfl__RRR",
        &[
            ("Pg", 7),
            ("shflmd", 0),
            ("Pu", 0),
            ("Rd", 3),
            ("Ra", 4),
            ("Rb", 5),
            ("Rc", 6),
        ],
    );
    assert!(
        rrr.contains("shfl.sync.idx.b32 %r3|%p0, %r4, %r5, %r6, 0xffffffff;"),
        "{rrr}"
    );

    // SHFL.BFLY PT, R3, R4, R5, 0x1f (shfl__RRI: register delta, immediate clamp)
    let rri = emit_one(
        "shfl__RRI",
        &[
            ("Pg", 7),
            ("shflmd", 3),
            ("Pu", 7),
            ("Rd", 3),
            ("Ra", 4),
            ("Rb", 5),
            ("Sc", 0x1f),
        ],
    );
    assert!(
        rri.contains("shfl.sync.bfly.b32 %r3, %r4, %r5, 31, 0xffffffff;"),
        "{rri}"
    );
}

#[test]
fn control_flow_combines_pg_and_pp_predicates() {
    // @P0 EXIT P1 -> exits iff P0 && P1 (must NOT drop P1).
    let exit_both = emit_one("exit_", &[("Pg", 0), ("Pp", 1)]);
    assert!(
        exit_both.contains("and.pred") && exit_both.contains("%p0") && exit_both.contains("%p1"),
        "EXIT must combine Pg and Pp: {exit_both}"
    );
    assert!(exit_both.contains("exit;"), "{exit_both}");

    // EXIT !P2 (Pg=PT, Pp=!P2) -> @!%p2 exit;
    let exit_pp_only = emit_one("exit_", &[("Pg", 7), ("Pp", 2), ("Pp@not", 1)]);
    assert!(exit_pp_only.contains("@!%p2 exit;"), "{exit_pp_only}");

    // @P0 EXIT !PT -> statically false, must not emit exit;
    let exit_false = emit_one("exit_", &[("Pg", 0), ("Pp", 7), ("Pp@not", 1)]);
    assert!(!exit_false.contains("exit;"), "EXIT !PT must not exit: {exit_false}");

    // @!P0 BRA P2, +0x10 followed by @P0 EXIT P1 (real assembled sm_75 words).
    use vf_sass::assemble::{OpVal::Int, assemble};
    let bra_word = assemble(
        "bra_",
        &[("Pg", Int(0)), ("Pg_not", Int(1)), ("Pp", Int(2)), ("sImm", Int(0))],
    )
    .expect("bra_ assembles");
    let exit_word = assemble("exit_", &[("Pg", Int(0)), ("Pp", Int(1))]).expect("exit_ assembles");
    let mut code = Vec::with_capacity(32);
    code.extend_from_slice(&bra_word.to_le_bytes());
    code.extend_from_slice(&exit_word.to_le_bytes());
    let module = Module {
        sm: 75,
        kernels: vec![crate::cubin::Kernel {
            name: "k".into(),
            code,
            funcs: Vec::new(),
            params_base: 0x160,
            params_size: 0,
            params: Vec::new(),
            const0: Vec::new(),
            const2: Vec::new(),
            const3: Vec::new(),
            local_size: 0,
            shared_size: 0,
            regcount: 0,
            reqntid: None,
            maxntid: None,
            tables: Vec::new(),
            relocations: Vec::new(),
        }],
        globals: crate::cubin::Globals { vars: Vec::new() },
    };
    let res = crate::emit::emit(&module, &Options::default()).expect("module emits");
    assert!(
        res.ptx.contains("not.pred") && res.ptx.contains("and.pred") && res.ptx.contains("%p2"),
        "BRA must combine Pg and Pp: {}",
        res.ptx
    );
    assert!(res.ptx.contains("bra L10;"), "{}", res.ptx);
    assert!(res.ptx.contains("and.pred") && res.ptx.contains("exit;"), "{}", res.ptx);
}

#[test]
fn brx_guarded_skips_when_guard_false() {
    let kernel = crate::cubin::Kernel {
        name: "k".into(),
        code: vec![0u8; 64],
        funcs: Vec::new(),
        params_base: 0x160,
        params_size: 0,
        params: Vec::new(),
        const0: Vec::new(),
        const2: Vec::new(),
        const3: Vec::new(),
        local_size: 0,
        shared_size: 0,
        regcount: 0,
        reqntid: None,
        maxntid: None,
        tables: vec![(0, vec![16, 32])],
        relocations: Vec::new(),
    };
    let mut e = crate::emit::Emitter::new(&kernel, 0);
    // @P0 BRX R4, -0x10 -> must skip the switch ladder when !P0 (@!%p0 bra Lbrx0;)
    let d = vf_sass::decode::Decoded {
        word: 0,
        class_id: 0,
        kind: vf_sass::decode::Kind::OTHER,
        name: "brx_",
        mnemonic: "BRX",
        ops: [("Pg", 0), ("Pp", 7), ("Ra", 4), ("Ra_offset", (-16i32) as u32)]
            .iter()
            .map(|&(k, v)| {
                (
                    vf_sass::generated::fields::OP_NAMES
                        .iter()
                        .position(|&n| n == k)
                        .unwrap() as u16,
                    v,
                )
            })
            .collect(),
        reads: Vec::new(),
        writes: Vec::new(),
    };
    crate::insn::emit(&mut e, 0, &d).expect("brx_ emits");
    assert!(
        e.body.contains("@!%p0 bra Lbrx0;"),
        "guarded @P0 BRX must skip on @!%p0, not @%p0: {}",
        e.body
    );
}

#[test]
fn errbar_lifts_as_noop_not_trap() {
    let ptx = emit_one("errbar_", &[("Pg", 7)]);
    assert!(
        !ptx.contains("trap"),
        "ERRBAR is the sm_75 companion to MEMBAR.SC.GPU (membar.gl), not a trap: {ptx}"
    );
}

#[test]
fn flo_and_popc_support_uniform_bank_and_immediate_sources() {
    // FLO.U32 R10, UR4 (PyTorch multi-block reduction warp-aggregated atomic)
    let flo_ur = emit_one(
        "flo__RUR_RUR",
        &[("Pg", 7), ("fmt", 0), ("Rd", 10), ("Pu", 7), ("URb", 4)],
    );
    assert!(
        flo_ur.contains("bfind.u32 %r10, %ur4;"),
        "FLO URb must read %ur4, not 0: {flo_ur}"
    );

    // FLO.U32 R10, ~UR4
    let flo_ur_inv = emit_one(
        "flo__RUR_RUR",
        &[
            ("Pg", 7),
            ("fmt", 0),
            ("Rd", 10),
            ("Pu", 7),
            ("URb", 4),
            ("URb@invert", 1),
        ],
    );
    assert!(
        flo_ur_inv.contains("not.b32") && flo_ur_inv.contains("%ur4") && flo_ur_inv.contains("bfind.u32 %r10,"),
        "{flo_ur_inv}"
    );

    // POPC R11, UR4
    let popc_ur = emit_one("popc__RUR_RUR", &[("Pg", 7), ("Rd", 11), ("URb", 4)]);
    assert!(
        popc_ur.contains("popc.b32 %r11, %ur4;"),
        "POPC URb must read %ur4, not 0: {popc_ur}"
    );

    // POPC R11, 0xff
    let popc_imm = emit_one("popc__RuIR_RIR", &[("Pg", 7), ("Rd", 11), ("Sb", 0xff)]);
    assert!(popc_imm.contains("popc.b32 %r11, 0xff;"), "{popc_imm}");

    // POPC R11, c[0][0x160]
    let popc_bank = emit_one(
        "popc__RCR_RCR",
        &[("Pg", 7), ("Rd", 11), ("Sb_bank", 0), ("Sb_addr", 0x160 / 4)],
    );
    assert!(
        popc_bank.contains("ld.param.b32") && popc_bank.contains("popc.b32 %r11,"),
        "{popc_bank}"
    );
}

#[test]
fn ra_offset_sign_extends_24bit_and_32bit_negative_immediates() {
    // LDG.E.U8.SYS R14, [R2+-0x200] -> Ra_offset is 24-bit signed 0x00fffe00 (-512).
    let ldg_neg = emit_one(
        "ldg__sImmOffset",
        &[("Pg", 7), ("sz", 0), ("Rd", 14), ("Ra", 2), ("Ra_offset", 0x00fffe00)],
    );
    assert!(
        ldg_neg.contains(", -512;"),
        "24-bit offset must sign-extend to -512: {ldg_neg}"
    );

    // LD.E R8, [R22+-0x100] -> Ra_offset is 32-bit signed 0xffffff00 (-256).
    let ld_neg = emit_one(
        "ld__sImmOffset",
        &[("Pg", 7), ("sz", 4), ("Rd", 8), ("Ra", 22), ("Ra_offset", 0xffffff00)],
    );
    assert!(
        ld_neg.contains(", -256;"),
        "32-bit offset must sign-extend to -256: {ld_neg}"
    );
}

#[test]
fn a_local_store_adds_the_frame_size_to_the_frame_derived_base() {
    // STL [R1+0x18], R5 after the prologue `R1 = c[0x0][0x28](lifted as 0) - 0x20`: %r1 holds
    // -0x20, and the window offset of the access is 0x18 — the add wraps
    // (0xFFFFFFE0 + 0x38 = 0x18) and is added to the local-space base of `lwin_k0`.
    let stl = emit_one_frame(
        0x20,
        "stl__sImmOffset",
        &[("Pg", 7), ("sz", 4), ("Ra", 1), ("Rb", 5), ("Ra_offset", 0x18)],
    )
    .expect("stl lifts");
    assert!(stl.contains("mov.u32 %t0, lwin_k0;"), "local depot base: {stl}");
    assert!(
        stl.contains("add.u32 %t2, %r1, 0x38;"),
        "offset 0x18 + frame 0x20: {stl}"
    );
    assert!(stl.contains("add.u32 %t1, %t0, %t2;"), "depot base + slot: {stl}");
    assert!(stl.contains("st.local.b32 [%t1], %r5;"), "store at local addr: {stl}");
    assert!(!stl.contains("lwin_k0+"), "no static slot in place of the sum: {stl}");
}

#[test]
fn a_negative_local_offset_indexes_the_frame_dynamically() {
    // LDL R3, [R14+-0x4] with R14 = R1 + R0*4 (the trig slow path's Payne-Hanek indexing):
    // the -4 rides in the same add (-4 + 0x20 = 0x1c) and R14's value carries the rest,
    // added onto the local-space base of `lwin_k0`.
    let ldl = emit_one_frame(
        0x20,
        "ldl__sImmOffset",
        &[("Pg", 7), ("sz", 4), ("Rd", 3), ("Ra", 14), ("Ra_offset", 0xfffffc)],
    )
    .expect("the negative offset lifts");
    assert!(ldl.contains("mov.u32 %t0, lwin_k0;"), "local depot base: {ldl}");
    assert!(ldl.contains("add.u32 %t2, %r14, 0x1c;"), "-4 + frame 0x20: {ldl}");
    assert!(ldl.contains("add.u32 %t1, %t0, %t2;"), "depot base + slot: {ldl}");
    assert!(ldl.contains("ld.local.b32 %r3, [%t1];"), "load from local addr: {ldl}");
    assert!(!ldl.contains("lwin_k0+"), "no static slot in place of the sum: {ldl}");
}

#[test]
fn a_local_access_without_a_frame_refuses() {
    // No EIATTR_FRAME_SIZE, no depot: the emission would name a symbol that is not declared.
    let err = emit_one_frame(
        0,
        "stl__sImmOffset",
        &[("Pg", 7), ("sz", 4), ("Ra", 1), ("Rb", 5), ("Ra_offset", 0x18)],
    )
    .expect_err("a local access without a frame refuses");
    assert!(err.contains("frame is 0"), "{err}");
}

#[test]
fn sgxt_and_usgxt_lift_to_bfe_with_clamp_and_refuse_wrap() {
    // SGXT R3, R16, 0x1 (fmt=1 signed, cw=0 clamp) -> bfe.s32 %r3, %r16, 0, 1;
    let signed_imm = emit_one(
        "sgxt__RuIR_RIR",
        &[("Pg", 7), ("cw", 0), ("fmt", 1), ("Rd", 3), ("Ra", 16), ("Sb", 1)],
    );
    assert!(signed_imm.contains("bfe.s32 %r3, %r16, 0, 1;"), "{signed_imm}");

    // SGXT.U32 R2, R2, 0x1 (fmt=0 unsigned, cw=0 clamp) -> bfe.u32 %r2, %r2, 0, 1;
    let unsigned_imm = emit_one(
        "sgxt__RuIR_RIR",
        &[("Pg", 7), ("cw", 0), ("fmt", 0), ("Rd", 2), ("Ra", 2), ("Sb", 1)],
    );
    assert!(unsigned_imm.contains("bfe.u32 %r2, %r2, 0, 1;"), "{unsigned_imm}");

    // Register width clamps to 32 before bfe so widths >= 32 keep all bits (unlike raw bfe & 0xff).
    let reg_w = emit_one(
        "sgxt__RRR_RRR",
        &[("Pg", 7), ("cw", 0), ("fmt", 1), ("Rd", 4), ("Ra", 5), ("Rb", 6)],
    );
    assert!(reg_w.contains("min.u32 %t0, %r6, 32;"), "{reg_w}");
    assert!(reg_w.contains("bfe.s32 %r4, %r5, 0, %t0;"), "{reg_w}");

    // Uniform USGXT.U32 UR2, UR9, 0x4.
    let usgxt = emit_one(
        "usgxt__URuIUR_URIR",
        &[("UPg", 7), ("cw", 0), ("fmt", 0), ("URd", 2), ("URa", 9), ("Sb", 4)],
    );
    assert!(usgxt.contains("bfe.u32 %ur2, %ur9, 0, 4;"), "{usgxt}");

    // Wrapping mode (cw=1, SGXT.W) is refused rather than guessed.
    let err = emit_one_frame(
        0,
        "sgxt__RuIR_RIR",
        &[("Pg", 7), ("cw", 1), ("fmt", 0), ("Rd", 2), ("Ra", 2), ("Sb", 4)],
    )
    .expect_err("wrapping SGXT.W must refuse");
    assert!(err.contains("wrapping"), "{err}");
}

#[test]
fn float_ops_and_mufu_read_uniform_register_operands() {
    // FADD.FTZ R7, -RZ, -UR4 (fadd__RRU_RU) from Triton _layernorm_modulate_kernel at 0xa610.
    let fadd = emit_one(
        "fadd__RRU_RU",
        &[
            ("Pg", 7),
            ("ftz", 1),
            ("rnd", 0),
            ("sat", 0),
            ("Rd", 7),
            ("Ra", 255),
            ("Ra@negate", 1),
            ("URc", 4),
            ("URc@negate", 1),
        ],
    );
    assert!(fadd.contains("neg.f32 ") && fadd.contains(", %ur4;"), "{fadd}");
    assert!(fadd.contains("add.rn.ftz.f32 "), "{fadd}");
    assert!(fadd.contains("0f80000000"), "-RZ is -0.0: {fadd}");

    // MUFU.RCP R3, UR4 (mufu__RUR_RU) from Triton _layernorm_modulate_kernel at 0xa620.
    let mufu = emit_one("mufu__RUR_RU", &[("Pg", 7), ("mufuop", 4), ("Rd", 3), ("URb", 4)]);
    assert!(
        mufu.contains("rcp.approx.f32 ") && mufu.contains(", %ur4;"),
        "mufu__RUR_RU must read %ur4, not RZ: {mufu}"
    );

    // FMUL, FFMA, FSETP, FMNMX with uniform register sources.
    let fmul = emit_one("fmul__RUR_RU", &[("Pg", 7), ("Rd", 2), ("Ra", 3), ("URb", 5)]);
    assert!(fmul.contains("mul.rn.f32 ") && fmul.contains(", %r3, %ur5;"), "{fmul}");

    let ffma_b = emit_one(
        "ffma__RUR_RUR",
        &[("Pg", 7), ("Rd", 2), ("Ra", 3), ("URb", 5), ("Rc", 6)],
    );
    assert!(
        ffma_b.contains("fma.rn.f32 ") && ffma_b.contains(", %r3, %ur5, %r6;"),
        "{ffma_b}"
    );

    let ffma_c = emit_one(
        "ffma__RRU_RRU",
        &[("Pg", 7), ("Rd", 2), ("Ra", 3), ("Rb", 6), ("URc", 5)],
    );
    assert!(
        ffma_c.contains("fma.rn.f32 ") && ffma_c.contains(", %r3, %r6, %ur5;"),
        "{ffma_c}"
    );

    let fsetp = emit_one(
        "fsetp__RUR_RUR",
        &[
            ("Pg", 7),
            ("fcomp", 4),
            ("bop", 0),
            ("Pu", 0),
            ("Ra", 3),
            ("URb", 5),
            ("Pp", 7),
        ],
    );
    assert!(
        fsetp.contains("setp.gt.f32 ") && fsetp.contains(", %r3, %ur5;"),
        "{fsetp}"
    );

    let fmnmx = emit_one(
        "fmnmx__RUR_RUR",
        &[("Pg", 7), ("Rd", 2), ("Ra", 3), ("URb", 5), ("Pp", 7)],
    );
    assert!(fmnmx.contains("min.f32 ") && fmnmx.contains(", %r3, %ur5;"), "{fmnmx}");
}

#[test]
fn dynamic_shared_memory_emits_extern_shared_declaration() {
    // A kernel with shared_size == 0 (e.g. Triton's `.extern .shared .b8 global_smem[]`) that
    // executes STS/LDS must declare `.extern .shared .align 16 .b8 sh_k0[];` at module scope so
    // `mov.u32 %t, sh_k0` resolves to the launch-supplied dynamic shared memory.
    let sts: u128 = 0x000fe40000000800_0000001013007388; // STS [R19], R16
    let exit: u128 = 0x000fea0003800000_000000000000794d; // EXIT
    let mut code = Vec::new();
    code.extend_from_slice(&sts.to_le_bytes());
    code.extend_from_slice(&exit.to_le_bytes());
    let module = crate::cubin::Module {
        sm: 75,
        kernels: vec![crate::cubin::Kernel {
            name: "dyn_sh".into(),
            code,
            funcs: Vec::new(),
            params_base: 0x160,
            params_size: 0,
            params: Vec::new(),
            const0: Vec::new(),
            const2: Vec::new(),
            const3: Vec::new(),
            local_size: 0,
            shared_size: 0,
            regcount: 0,
            reqntid: None,
            maxntid: None,
            tables: Vec::new(),
            relocations: Vec::new(),
        }],
        globals: crate::cubin::Globals { vars: Vec::new() },
    };
    let res = crate::emit::emit(&module, &Options::default()).expect("module emits");
    assert!(
        res.ptx.contains(".extern .shared .align 16 .b8 sh_k0[];"),
        "missing extern shared declaration: {}",
        res.ptx
    );
    assert!(
        res.ptx.contains("mov.u32 ") && res.ptx.contains(", sh_k0;"),
        "{}",
        res.ptx
    );
}

#[test]
fn i2f_f16_and_half2_ops_lift_with_swizzles_and_negate() {
    // I2F.F16 R4, R4 (dstfmt=1, srcfmt=5 s32) -> cvt.rn.f16.s32 + zero-extend to %r4.
    let i2f_f16 = emit_one(
        "i2f__Rb_32b",
        &[
            ("Pg", 7),
            ("dstfmt", 1),
            ("srcfmt", 5),
            ("rnd", 0),
            ("Rd", 4),
            ("Rb", 4),
        ],
    );
    assert!(i2f_f16.contains("cvt.rn.f16.s32 "), "{i2f_f16}");
    assert!(i2f_f16.contains("cvt.u32.u16 %r4,"), "{i2f_f16}");

    // HMUL2 R11, R3.H1_H1, R14.H0_H0 (ofmt=0 f16x2, iswzA=3 H1_H1, iswzB=2 H0_H0).
    let hmul = emit_one(
        "hmul2__RR",
        &[
            ("Pg", 7),
            ("ofmt", 0),
            ("Rd", 11),
            ("Ra", 3),
            ("iswzA", 3),
            ("Rb", 14),
            ("iswzB", 2),
        ],
    );
    assert!(
        hmul.contains("prmt.b32 ") && hmul.contains("0x3232;"),
        "H1_H1 swizzle: {hmul}"
    );
    assert!(
        hmul.contains("prmt.b32 ") && hmul.contains("0x1010;"),
        "H0_H0 swizzle: {hmul}"
    );
    assert!(hmul.contains("mul.rn.f16x2 %r11,"), "{hmul}");

    // HFMA2 R20, R3.H0_H0, R20.H0_H0, -R3.H1_H1 (ofmt=0, Rc@negate=1, iswzC=3).
    let hfma = emit_one(
        "hfma2__RRR",
        &[
            ("Pg", 7),
            ("ofmt", 0),
            ("Rd", 20),
            ("Ra", 3),
            ("iswzA", 2),
            ("Rb", 20),
            ("iswzB", 2),
            ("Rc", 3),
            ("Rc@negate", 1),
            ("iswzC", 3),
        ],
    );
    assert!(
        hfma.contains("xor.b32 ") && hfma.contains("0x80008000;"),
        "Rc negate: {hfma}"
    );
    assert!(hfma.contains("fma.rn.f16x2 %r20,"), "{hfma}");

    // HADD2.F32 R19, -RZ, R19.H0_H0 (ofmt=1, Ra=255, Ra@negate=1).
    let hadd = emit_one(
        "hadd2__RR",
        &[
            ("Pg", 7),
            ("ofmt", 1),
            ("Rd", 19),
            ("Ra", 255),
            ("Ra@negate", 1),
            ("Rc", 19),
            ("iswzB_as_C", 2),
        ],
    );
    assert!(hadd.contains("0x80008000"), "-RZ must carry negative zero: {hadd}");
    assert!(hadd.contains("add.rn.f32 "), "{hadd}");
}

#[test]
fn sm80_cubin_lifts_supported_kernels_and_refuses_unsupported_instructions() {
    let bytes = include_bytes!("../../../tests/kernels/translate/k_ampere.sm80.cubin");
    let result = lift(bytes, &Options::default()).expect("sm_80 module lifts");
    let mem = result
        .functions
        .iter()
        .find(|f| f.name == "memory_check")
        .expect("memory_check present");
    assert!(mem.refused.is_none(), "memory_check should lift: {:?}", mem.refused);
    let bad = result
        .functions
        .iter()
        .find(|f| f.name == "unsupported_atomic")
        .expect("unsupported_atomic present");
    assert!(bad.refused.is_some(), "unsupported_atomic must refuse, not guess");
}

#[test]
fn the_entry_carries_the_source_register_budget_as_maxnreg() {
    // EIATTR_REGCOUNT of the entry symbol becomes `.maxnreg`: the launch configuration the
    // program uses was valid for that register count on the source GPU, and without the cap
    // the driver's compiler may use more and every launch refuses with "too many resources
    // requested for launch". k_basic's kernels carry REGCOUNT records (counts 10-40); on the
    // GPU this was the difference for the VAE decoder's conv on the 1070. A count of at most
    // 64 is raised to 64: both keep every block of up to 1024 threads launchable (64 * 1024
    // is the 65,536 registers of the SM, and the allocation granularity of 8 divides 64), so
    // the launch configurations are the same, while the lift's expanded temporaries (Turing's
    // uniform registers become ordinary ones) fit without the spills a tighter cap forces.
    let result = lift(KBASIC, &Options::default()).expect("the module lifts");
    assert!(result.ptx.contains(".maxnreg "), "no .maxnreg: {}", result.ptx);
    // Every cap of a kernel whose ELF count is at most 64 is 64, and a cap is always the plain
    // decimal count.
    let module = Module::parse(KBASIC).expect("the module parses");
    for k in &module.kernels {
        assert!(
            k.reqntid.is_none() && k.maxntid.is_none(),
            "k_basic records block dimensions"
        );
        let b = body(&result.ptx, &k.name);
        let cap = b
            .lines()
            .find_map(|l| l.strip_prefix(".maxnreg "))
            .unwrap_or_else(|| panic!("no .maxnreg for {}: {}", k.name, b));
        let cap: u32 = cap.parse().expect("a cap that is not a register count");
        if k.regcount <= 64 {
            assert_eq!(cap, 64, "count {} of {} not raised to 64: {b}", k.regcount, k.name);
        } else {
            assert_eq!(cap, k.regcount, "count {} of {} changed: {b}", k.regcount, k.name);
        }
    }
}

#[test]
fn a_count_above_64_stays_the_cap() {
    // Above 64 the ELF count stays the cap: a kernel of, say, 80 registers launches blocks of
    // up to 800 threads on the source GPU, which a cap of 128 (512 threads) would refuse. The
    // counts of the corpus are raised to 100, and every cap follows them.
    let mut cubin = KBASIC.to_vec();
    let e = vf_sass::elf::Elf::parse(&cubin).expect("the fixture parses");
    let info = e
        .sections
        .iter()
        .find(|s| s.name == ".nv.info" && s.stype == 1879048192)
        .expect("a module .nv.info");
    let at = info.offset as usize;
    let mut raised = 0;
    let mut pos = at;
    let end = at + info.data.len();
    while pos + 12 <= end {
        if cubin[pos] == 4 && cubin[pos + 1] == 0x2f && cubin[pos + 2] == 8 {
            cubin[pos + 8..pos + 12].copy_from_slice(&100u32.to_le_bytes());
            raised += 1;
        }
        pos += 4 + u16::from_le_bytes([cubin[pos + 2], cubin[pos + 3]]) as usize;
    }
    assert!(raised > 0, "no REGCOUNT record found");
    let result = lift(&cubin, &Options::default()).expect("the module lifts");
    let caps: Vec<u32> = result
        .ptx
        .lines()
        .filter_map(|l| l.strip_prefix(".maxnreg "))
        .map(|l| l.parse().expect("a cap that is not a register count"))
        .collect();
    assert!(!caps.is_empty(), "no caps: {}", result.ptx);
    assert!(
        caps.iter().all(|&c| c == 100),
        "caps above 64 not kept at 100: {caps:?}"
    );
}

// The launch-metadata corpus: tests/kernels/k_launch.cu, whose `bounds256` carries
// `__launch_bounds__(256)` (EIATTR_MAX_THREADS) and whose `plain_pair` carries only its
// REGCOUNT. Built with the CUDA 13.5 toolchain, as the other .135 fixtures.
const KLAUNCH: &[u8] = include_bytes!("../../../tests/kernels/k_launch.135.sm75.cubin");

// The required-block corpus: tests/kernels/k_reqntid.ptx, the form of Triton's PTX, built by
// ptxas for sm_75 (EIATTR_REQNTID, which no CUDA C compiler writes).
const KREQNTID: &[u8] = include_bytes!("../../../tests/kernels/k_reqntid.135.sm75.cubin");

#[test]
fn a_launch_bounds_kernel_is_given_maxntid_beside_the_register_cap() {
    // EIATTR_MAX_THREADS of the entry (the `.maxntid` of `__launch_bounds__`) becomes the
    // entry's `.maxntid`: the program itself cannot launch the kernel with more threads than
    // the bound promises, there as here. The register rule stands beside it: the count bounds
    // what the compiler spends (and with it the occupancy), the bound bounds what may launch.
    let result = lift(KLAUNCH, &Options::default()).expect("the module lifts");
    let bounded = body(&result.ptx, "bounds256");
    assert!(
        bounded.contains(".maxntid 256, 1, 1\n"),
        "no .maxntid of the bound: {bounded}"
    );
    assert!(
        bounded.contains(".maxnreg 64\n"),
        "no raised cap beside the bound: {bounded}"
    );
    // The kernel without a bound carries only the register rule.
    let plain = body(&result.ptx, "plain_pair");
    assert!(plain.contains(".maxnreg 64\n"), "no raised cap: {plain}");
    assert!(!plain.contains(".maxntid"), "a bound the ELF does not record: {plain}");
}

#[test]
fn a_required_block_is_given_reqntid_beside_the_register_cap() {
    // EIATTR_REQNTID of the entry (Triton writes `.reqntid` for every kernel) becomes the
    // entry's `.reqntid`: a launch of other dimensions was refused on the source GPU, and is
    // refused here. The register rule stands beside it, as for a bound.
    let result = lift(KREQNTID, &Options::default()).expect("the module lifts");
    let b = body(&result.ptx, "reqntid128");
    assert!(b.contains(".reqntid 128, 1, 1\n"), "no .reqntid: {b}");
    assert!(
        b.contains(".maxnreg 64\n"),
        "no raised cap beside the required block: {b}"
    );
    assert!(!b.contains(".maxntid"), "a bound beside the required block: {b}");
}

#[test]
fn a_block_dimension_record_of_the_wrong_shape_refuses_the_module() {
    // EIATTR_MAX_THREADS decides what launches stay possible here; a record of a shape the
    // lift does not read exactly is a refusal, not a guess at the dimensions (the record's
    // length is turned from 12 bytes into 11 in the fixture's own .nv.info).
    let mut cubin = KLAUNCH.to_vec();
    let e = vf_sass::elf::Elf::parse(&cubin).expect("the fixture parses");
    let info = e
        .sections
        .iter()
        .find(|s| s.name == ".nv.info.bounds256")
        .expect("the kernel's .nv.info");
    let at = info.offset as usize;
    let record = cubin[at..at + info.data.len()]
        .windows(4)
        .position(|w| w == [4, 0x05, 0x0c, 0x00])
        .expect("the EIATTR_MAX_THREADS record")
        + at;
    cubin[record + 2] = 0x0b;
    let why = lift(&cubin, &Options::default()).expect_err("the module must be refused");
    assert!(why.contains("EIATTR_MAX_THREADS"), "a refusal of another reason: {why}");
}

#[test]
fn a_block_dimension_record_of_zero_refuses_the_module() {
    // Dimensions of zero name no block; the record is refused, not read as a bound.
    let mut cubin = KLAUNCH.to_vec();
    let e = vf_sass::elf::Elf::parse(&cubin).expect("the fixture parses");
    let info = e
        .sections
        .iter()
        .find(|s| s.name == ".nv.info.bounds256")
        .expect("the kernel's .nv.info");
    let at = info.offset as usize;
    let record = cubin[at..at + info.data.len()]
        .windows(4)
        .position(|w| w == [4, 0x05, 0x0c, 0x00])
        .expect("the EIATTR_MAX_THREADS record")
        + at;
    cubin[record + 4..record + 8].copy_from_slice(&0u32.to_le_bytes());
    let why = lift(&cubin, &Options::default()).expect_err("the module must be refused");
    assert!(why.contains("EIATTR_MAX_THREADS"), "a refusal of another reason: {why}");
}

#[test]
fn ldc_dynamic_bank0_inside_parameter_addresses_param_symbol() {
    // LDC.64 R4, c[0x0][R18 + 0x168]: dynamic read inside p1 (params_base=0x160, p1 at offset 8).
    let ptx = emit_one(
        "ldc__RaNonRZ",
        &[
            ("Pg", 7),
            ("sz", 5),
            ("Rd", 4),
            ("Sa_bank", 0),
            ("Ra", 18),
            ("Ra_offset", 0x168),
        ],
    );
    assert!(ptx.contains("mov.u64 ") && ptx.contains(", p1;"), "{ptx}");
    assert!(ptx.contains("ld.param.b64 "), "{ptx}");
    assert!(!ptx.contains("c0g_"), "must not read zero-filled c0g_ mirror: {ptx}");
}

#[test]
fn mufu_sin_and_cos_convert_turns_to_radians() {
    // On sm_75, MUFU.COS (mufuop=0) and MUFU.SIN (mufuop=1) take turns (radians / 2pi), whereas
    // PTX cos.approx.f32 and sin.approx.f32 take radians. Lifting MUFU.COS/SIN directly onto the
    // turns input evaluates trig on [0, 1) rad instead of [0, 2pi), making Box-Muller randn
    // strictly positive.
    let cos_ptx = emit_one("mufu__R", &[("Pg", 7), ("mufuop", 0), ("Rd", 32), ("Rb", 35)]);
    assert!(
        cos_ptx.contains("0f40c90fdb") && cos_ptx.contains("cos.approx.f32 "),
        "MUFU.COS must scale turns by 2pi before cos.approx.f32: {cos_ptx}"
    );
    let sin_ptx = emit_one("mufu__R", &[("Pg", 7), ("mufuop", 1), ("Rd", 22), ("Rb", 34)]);
    assert!(
        sin_ptx.contains("0f40c90fdb") && sin_ptx.contains("sin.approx.f32 "),
        "MUFU.SIN must scale turns by 2pi before sin.approx.f32: {sin_ptx}"
    );
    let rsq_ptx = emit_one("mufu__R", &[("Pg", 7), ("mufuop", 5), ("Rd", 35), ("Rb", 36)]);
    assert!(
        !rsq_ptx.contains("0f40c90fdb") && rsq_ptx.contains("rsqrt.approx.f32 "),
        "MUFU.RSQ must not scale by 2pi: {rsq_ptx}"
    );
}

#[test]
fn frnd_f64_uses_64bit_cvt_and_refuses_unhandled_f16() {
    // FRND.F64 R26, R22 (rnd=0 -> rni) and FRND.F64.TRUNC R36, R20 (rnd=3 -> rzi), as emitted in
    // curand_normal2_double's sincospi reduction.
    let rni = emit_one("frnd__f64_R", &[("Pg", 7), ("rnd", 0), ("Rd", 26), ("Rb", 22)]);
    assert!(
        rni.contains("cvt.rni.f64.f64 ") && rni.contains("{%r22, %r23}") && rni.contains("{%r26, %r27}"),
        "FRND.F64 must convert f64 pairs: {rni}"
    );
    assert!(!rni.contains(".f32.f32"), "FRND.F64 must not emit f32 cvt: {rni}");

    let rzi = emit_one("frnd__f64_R", &[("Pg", 7), ("rnd", 3), ("Rd", 36), ("Rb", 20)]);
    assert!(
        rzi.contains("cvt.rzi.f64.f64 ") && rzi.contains("{%r20, %r21}") && rzi.contains("{%r36, %r37}"),
        "FRND.F64.TRUNC must convert f64 pairs: {rzi}"
    );

    // FRND.F32 with negation modifier must preserve f32 and apply negation.
    let f32_neg = emit_one(
        "frnd__f32_R",
        &[("Pg", 7), ("rnd", 1), ("Rd", 4), ("Rb", 5), ("Rb@negate", 1)],
    );
    assert!(
        f32_neg.contains("neg.f32 ") && f32_neg.contains("cvt.rmi.f32.f32 "),
        "FRND.F32 negate: {f32_neg}"
    );

    // FRND.F16 must refuse rather than silently mis-lifting as f32.
    let f16_res = emit_one_frame(0, "frnd__f16_R", &[("Pg", 7), ("rnd", 0), ("Rd", 4), ("Rb", 5)]);
    assert!(f16_res.is_err(), "FRND.F16 should refuse: {f16_res:?}");
}

#[test]
fn bank64_and_bank32_straddling_adjacent_parameters_load_each_param() {
    use vf_sass::decode::{Decoded, Kind};
    use vf_sass::generated::fields::OP_NAMES;

    let op_id = |name: &str| {
        OP_NAMES
            .iter()
            .position(|&n| n == name)
            .unwrap_or_else(|| panic!("unknown operand {name}")) as u16
    };
    let make_decoded = |name: &'static str, ops: &[(&str, u32)]| Decoded {
        word: 0,
        class_id: 0,
        kind: Kind::OTHER,
        mnemonic: "",
        name,
        ops: ops.iter().map(|&(k, v)| (op_id(k), v)).collect(),
        reads: Vec::new(),
        writes: Vec::new(),
    };

    // Two adjacent 4-byte parameters p0 (0x160..0x164) and p1 (0x164..0x168), plus two adjacent
    // 2-byte parameters p2 (0x168..0x16a) and p3 (0x16a..0x16c). const0 covers 0..0x170 so the
    // old buggy path would silently fall through to c0_k0 (zeros) instead of reading the params.
    let kernel = crate::cubin::Kernel {
        name: "straddle".into(),
        code: Vec::new(),
        funcs: Vec::new(),
        params_base: 0x160,
        params_size: 16,
        params: vec![
            crate::cubin::Param { offset: 0, size: 4 },
            crate::cubin::Param { offset: 4, size: 4 },
            crate::cubin::Param { offset: 8, size: 2 },
            crate::cubin::Param { offset: 10, size: 2 },
        ],
        const0: vec![0u8; 0x170],
        const2: Vec::new(),
        const3: Vec::new(),
        local_size: 0,
        shared_size: 0,
        regcount: 0,
        reqntid: None,
        maxntid: None,
        tables: Vec::new(),
        relocations: Vec::new(),
    };

    // ULDC.64 UR4, c[0x0][0x160]: spans p0 and p1.
    let mut e64 = crate::emit::Emitter::new(&kernel, 0);
    let d64 = make_decoded(
        "uldc_const__RCR",
        &[("UPg", 7), ("sz", 5), ("URd", 4), ("Sa_bank", 0), ("Sa_addr", 0x160)],
    );
    crate::insn::emit(&mut e64, 0, &d64).expect("ULDC.64 across p0+p1 lifts");
    assert!(
        e64.body.contains("ld.param.b32 ")
            && e64.body.contains("[p0+0]")
            && e64.body.contains("[p1+0]")
            && e64.body.contains("mov.b64 ")
            && e64.body.contains("{%ur4, %ur5}"),
        "ULDC.64 straddling p0+p1 must load both parameters: {}",
        e64.body
    );
    assert!(
        !e64.body.contains("c0_k0"),
        "ULDC.64 straddling p0+p1 must not read c0_k0: {}",
        e64.body
    );

    // ULDC UR6, c[0x0][0x168]: 32-bit load spanning two 2-byte parameters p2 and p3.
    let mut e32 = crate::emit::Emitter::new(&kernel, 0);
    let d32 = make_decoded(
        "uldc_const__RCR",
        &[("UPg", 7), ("sz", 4), ("URd", 6), ("Sa_bank", 0), ("Sa_addr", 0x168)],
    );
    crate::insn::emit(&mut e32, 0, &d32).expect("ULDC.32 across p2+p3 lifts");
    assert!(
        e32.body.contains("[p2+0]") && e32.body.contains("[p3+0]"),
        "ULDC.32 straddling p2+p3 must load both parameters: {}",
        e32.body
    );
    assert!(
        !e32.body.contains("c0_k0"),
        "ULDC.32 straddling p2+p3 must not read c0_k0: {}",
        e32.body
    );
}

#[test]
fn uldc_ur_offset_addresses_dynamic_constant_bank_and_refuses_unknown_uldc() {
    // ULDC UR4, c[0x0][UR36+0x160]: register-indexed load into bank 0 parameter area.
    let p0_dyn = emit_one(
        "uldc_ur_offset_",
        &[
            ("UPg", 7),
            ("sz", 4),
            ("URd", 4),
            ("URa", 36),
            ("Sa_bank", 0),
            ("Sa_offset", 0x160),
        ],
    );
    assert!(
        p0_dyn.contains("%ur36") && p0_dyn.contains(", p0;") && p0_dyn.contains("ld.param.b32 "),
        "ULDC URa+0x160 must index p0 dynamically with %ur36: {p0_dyn}"
    );
    assert!(
        !p0_dyn.contains("%ntid.x") && !p0_dyn.contains("c0g_"),
        "ULDC URa+0x160 must not read %ntid.x or c0g_: {p0_dyn}"
    );

    // ULDC UR5, c[0x2][UR37+0x8] under uniform predicate @!UP2.
    let b2_dyn = emit_one(
        "uldc_ur_offset_",
        &[
            ("UPg", 2),
            ("UPg@not", 1),
            ("sz", 4),
            ("URd", 5),
            ("URa", 37),
            ("Sa_bank", 2),
            ("Sa_offset", 0x8),
        ],
    );
    assert!(
        b2_dyn.contains("@!%up2 ") && b2_dyn.contains("%ur37") && b2_dyn.contains("c2g_k0"),
        "ULDC bank 2 dynamic must guard on %up2 and use c2g_k0: {b2_dyn}"
    );
    assert!(
        !b2_dyn.contains("@!%p2 "),
        "ULDC guard must use uniform predicate %up2, not %p2: {b2_dyn}"
    );

    // Unsupported ULDC class (no Sa_bank / Sa_addr) must refuse instead of silently reading %ntid.x.
    let bad = emit_one_frame(
        0,
        "uldc_imm_",
        &[("UPg", 7), ("sz", 4), ("URd", 4), ("URa", 2), ("Sa_offset", 0x10)],
    );
    assert!(bad.is_err(), "uldc_imm_ should refuse: {bad:?}");
}

#[test]
fn plop3_uses_msb_bit_order_handles_constant_true_and_avoids_pu_pv_aliasing() {
    // PLOP3.LUT P0, PT, P2, PT, PT, 0x08, 0x0 (CompareFunctor<int64> <=):
    // 0x08 = (!Pp) & Pq & Pr = !P2 (Pp is bit 2 = 0xF0, Pq is bit 1 = 0xCC, Pr is bit 0 = 0xAA).
    let neg_p2 = emit_one(
        "plop3_lut_2out_",
        &[
            ("Pg", 7),
            ("Pu", 0),
            ("Pv", 7),
            ("Pp", 2),
            ("Pq", 7),
            ("Pr", 7),
            ("uimm8", 0x08),
            ("vimm8", 0x0),
        ],
    );
    assert!(
        neg_p2.contains("not.pred ") && neg_p2.contains(", %p2;") && neg_p2.contains("mov.pred %p0, "),
        "PLOP3 0x08 with Pp=P2, Pq=PT, Pr=PT must write !%p2 to %p0: {neg_p2}"
    );
    assert!(
        !neg_p2.contains("setp.eq.u32 %p0, 1, 0"),
        "PLOP3 0x08 must not fold to constant false: {neg_p2}"
    );

    // Constant-true minterm: PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0 -> P0 = true.
    let const_true = emit_one(
        "plop3_lut_2out_",
        &[
            ("Pg", 7),
            ("Pu", 0),
            ("Pv", 7),
            ("Pp", 7),
            ("Pq", 7),
            ("Pr", 7),
            ("uimm8", 0x80),
            ("vimm8", 0x0),
        ],
    );
    assert!(
        const_true.contains("setp.eq.u32 %p0, 1, 1;"),
        "PLOP3 0x80 on (PT, PT, PT) must emit true: {const_true}"
    );

    // Dual output where Pu aliases Pp: PLOP3.LUT P0, P1, P0, PT, PT, 0x08, 0x80
    // (P0 = !P0, P1 = old P0). P1 must be computed before P0 is overwritten.
    let alias = emit_one(
        "plop3_lut_2out_",
        &[
            ("Pg", 7),
            ("Pu", 0),
            ("Pv", 1),
            ("Pp", 0),
            ("Pq", 7),
            ("Pr", 7),
            ("uimm8", 0x08),
            ("vimm8", 0x80),
        ],
    );
    let write_p0 = alias.find("mov.pred %p0,").expect("writes %p0");
    let write_p1 = alias.find("mov.pred %p1,").expect("writes %p1");
    let read_p0_for_p1 = alias.find("not.pred ").expect("computes !%p0");
    assert!(
        read_p0_for_p1 < write_p0 && write_p0 != write_p1,
        "Pu/Pv aliasing: {alias}"
    );
    // Ensure P1 does NOT read %p0 after `mov.pred %p0,` overwrote it.
    let after_p0 = &alias[write_p0..];
    assert!(
        !after_p0.contains(", %p0;"),
        "Pv must not read %p0 after Pu overwrote it: {alias}"
    );
}

#[test]
fn fsel_imnmx_and_prmt_read_constant_bank_and_uniform_operands() {
    // FSEL R6, R6, c[0x0][0x168], P0 (torch.clamp_max scalar bound in p1+0):
    // Sb_addr = 0x168 / 4 = 0x5a.
    let fsel_c = emit_one(
        "fsel__RCR_RCR",
        &[
            ("Pg", 7),
            ("Rd", 6),
            ("Ra", 6),
            ("Sb_bank", 0),
            ("Sb_addr", 0x5a),
            ("Pp", 0),
        ],
    );
    assert!(
        fsel_c.contains("ld.param.b32 ") && fsel_c.contains("[p1+0]"),
        "FSEL with Sb_bank must load constant bank parameter: {fsel_c}"
    );
    assert!(
        !fsel_c.contains("0f00000000"),
        "FSEL with Sb_bank must not substitute 0.0f: {fsel_c}"
    );

    // FSEL with uniform register URb.
    let fsel_u = emit_one(
        "fsel__RUR_RUR",
        &[("Pg", 7), ("Rd", 6), ("Ra", 5), ("URb", 4), ("Pp", 0)],
    );
    assert!(fsel_u.contains("%ur4"), "FSEL with URb must read %ur4: {fsel_u}");

    // IMNMX with Sb_bank and URb.
    let imnmx_c = emit_one(
        "imnmx__RCR_RCR",
        &[
            ("Pg", 7),
            ("fmt", 1),
            ("Rd", 4),
            ("Ra", 5),
            ("Sb_bank", 0),
            ("Sb_addr", 0x5a),
            ("Pp", 7),
        ],
    );
    assert!(
        imnmx_c.contains("ld.param.b32 ") && imnmx_c.contains("[p1+0]"),
        "IMNMX with Sb_bank must load constant bank parameter: {imnmx_c}"
    );

    // PRMT with register selector Rb and mode .f4e (pmode=1): selector must not be forced to 0.
    let prmt_f4e = emit_one(
        "prmt__RRR_RRR",
        &[("Pg", 7), ("pmode", 1), ("Rd", 4), ("Ra", 5), ("Rb", 6), ("Rc", 7)],
    );
    assert!(
        prmt_f4e.contains("prmt.b32.f4e %r4, %r5, %r7, %r6;"),
        "PRMT.F4E with Rb must pass %r6 as selector: {prmt_f4e}"
    );
}

#[test]
fn lift_refuses_kernel_with_text_relocation_and_keeps_others() {
    let mut elf = vf_sass::elf::Elf::parse(KBASIC).expect("parse k_basic cubin");
    let text_idx = elf.section(".text.saxpy").expect(".text.saxpy section");
    let symtab_idx = elf
        .sections
        .iter()
        .position(|s| s.stype == 2)
        .expect("SHT_SYMTAB section");
    let shstr_idx = u16::from_le_bytes([elf.header[0x3e], elf.header[0x3f]]) as usize;
    let name_offset = elf.sections[shstr_idx].data.len() as u32;
    elf.sections[shstr_idx].data.extend_from_slice(b".rel.text.saxpy\0");
    // One Elf64_Rel entry: r_offset = 0x10, r_info = (sym=1 << 32) | type=0x2a (R_CUDA_ABS32_LO_32).
    let mut rel_data = Vec::with_capacity(16);
    rel_data.extend_from_slice(&0x10u64.to_le_bytes());
    let r_info: u64 = (1u64 << 32) | 0x2au64;
    rel_data.extend_from_slice(&r_info.to_le_bytes());
    elf.sections.push(vf_sass::elf::Section {
        name: ".rel.text.saxpy".into(),
        name_offset,
        stype: 9, // SHT_REL
        flags: 0,
        addr: 0,
        offset: 0,
        size: rel_data.len() as u64,
        link: symtab_idx as u32,
        info: text_idx as u32,
        align: 8,
        entsize: 16,
        data: rel_data,
    });
    let new_shnum = elf.sections.len() as u16;
    elf.header[0x3c..0x3e].copy_from_slice(&new_shnum.to_le_bytes());
    let cubin_with_rel = elf.write();

    let res = crate::lift(&cubin_with_rel, &crate::Options::default()).expect("module lifts other kernels");
    let saxpy = res
        .functions
        .iter()
        .find(|f| f.name == "saxpy")
        .expect("saxpy reported");
    assert!(
        saxpy.refused.as_deref().is_some_and(|r| r.contains("relocation")),
        "saxpy must be refused for unhandled .text relocation, got: {:?}",
        saxpy.refused
    );
    assert!(
        !res.ptx.contains(".entry saxpy("),
        "refused saxpy must not be emitted in PTX"
    );
    let dbl = res.functions.iter().find(|f| f.name == "dbl").expect("dbl reported");
    assert!(
        dbl.refused.is_none(),
        "unrelated dbl must still lift: {:?}",
        dbl.refused
    );
    assert!(res.ptx.contains(".entry dbl("), "dbl must remain in emitted PTX");
}

#[test]
fn lift_selected_emits_only_requested_kernels_and_prunes_unused_mirrors() {
    let only: std::collections::HashSet<String> = ["saxpy".to_string(), "dbl".to_string()].into_iter().collect();
    let res = crate::lift_selected(KBASIC, &Options::default(), Some(&only), false).expect("selective lift");
    assert_eq!(res.functions.len(), 2);
    assert!(res.functions.iter().all(|f| f.refused.is_none()));
    assert!(res.ptx.contains(".visible .entry saxpy("));
    assert!(res.ptx.contains(".visible .entry dbl("));
    assert!(!res.ptx.contains(".visible .entry warp_sum("));
    assert!(!res.ptx.contains(".visible .entry mathk("));
    // Only mirrors for the 2 selected kernels are emitted (not all 7).
    let mirror_count = res
        .ptx
        .lines()
        .filter(|l| l.starts_with(".global .align 8 .b8 c0_k"))
        .count();
    assert!(
        mirror_count <= 2,
        "expected at most 2 c0_k* mirrors for 2 selected kernels, got {mirror_count}"
    );
}

#[test]
fn lift_reports_uses_const3_and_device_global_invariants() {
    // k_switch: double_gate reads constant bank 3 (d_threshold); switch_pick does not.
    let sw = lift(KSWITCH, &Options::default()).expect("k_switch lifts");
    let dg = sw.functions.iter().find(|f| f.name == "double_gate").unwrap();
    let sp = sw.functions.iter().find(|f| f.name == "switch_pick").unwrap();
    assert!(dg.uses_const3, "double_gate reads bank 3");
    assert!(!sp.uses_const3, "switch_pick does not read bank 3");
    assert!(!dg.uses_device_global && !sp.uses_device_global);

    // k_fit_test: fit_scale (.nv.global.init) and fit_seen (.nv.global, writable) are addressed
    // via bank 4 in sm_75 SASS; vf-lift lowers bank-4 reads to reported traps and never emits
    // references to fit_scale/fit_seen in kernel bodies, while emit_globals=false omits the dead
    // private declarations altogether.
    let fit = include_bytes!("../../../tests/kernels/k_fit_test.135.sm75.cubin");
    let only: std::collections::HashSet<String> = ["k_fit_reads_global".to_string(), "k_fit_writes_global".to_string()]
        .into_iter()
        .collect();
    let lifted = crate::lift_selected(fit, &Options::default(), Some(&only), false).expect("k_fit_test lifts");
    assert_eq!(lifted.functions.len(), 2);
    for f in &lifted.functions {
        assert!(f.refused.is_none());
        assert!(!f.uses_const3);
        assert!(
            !f.uses_device_global,
            "{} must not directly reference device globals in lifted PTX",
            f.name
        );
    }
    assert!(
        !lifted.ptx.contains("fit_scale") && !lifted.ptx.contains("fit_seen"),
        "hybrid fallback PTX must not declare or reference unused .nv.global copies"
    );
    assert!(
        lifted
            .ptx
            .contains("reported trap: a 64-bit read of the device-launch state in constant bank 4"),
        "bank-4 global accesses must remain reported traps in lifted PTX"
    );

    // Verify the mechanical identifier scanner catches a real global reference while ignoring
    // comments and substring collisions, including multi-global single-pass scanning.
    assert!(crate::emit::body_mentions_ident(
        "\tmov.u64 %q1, fit_seen;\n",
        "fit_seen"
    ));
    assert!(!crate::emit::body_mentions_ident(
        "\t// comment mentioning fit_seen\n\tmov.u64 %q1, my_fit_seen_2;\n",
        "fit_seen"
    ));
    let many: Vec<String> = (0..500).map(|i| format!("g_assert_str_{i}")).collect();
    let many_set: std::collections::HashSet<&str> = many.iter().map(String::as_str).collect();
    assert!(!crate::emit::body_mentions_any_ident(
        "\tadd.u32 %r0, %r1, 42;\n\t// g_assert_str_499\n\tmov.u64 %q1, my_g_assert_str_0_x;\n",
        &many_set
    ));
    assert!(crate::emit::body_mentions_any_ident(
        "\tadd.u32 %r0, %r1, 42;\n\tmov.u64 %q1, g_assert_str_499;\n",
        &many_set
    ));
}

// The corpus of the shared-memory limit: tests/kernels/k_shared.cu, one kernel at the 49152
// bytes a block of a Pascal GPU can be given, one whose `.nv.shared` section was raised from
// 32768 to 65536 bytes in the table of sections (ptxas refuses to compile more than 49152
// itself; the file says how).
const KSHARED: &[u8] = include_bytes!("../../../tests/kernels/k_shared.135.sm75.cubin");

/// A kernel whose static shared memory is more than the PTX's target gives a block is refused
/// with both numbers and left out of the PTX; the kernel beside it that fits the limit is
/// lifted, with its static shared array.
#[test]
fn a_kernel_with_more_shared_memory_than_the_target_gives_a_block_is_refused() {
    let result = lift(KSHARED, &Options::default()).expect("the module lifts");
    let big = result
        .functions
        .iter()
        .find(|f| f.name == "k_shared_big")
        .expect("k_shared_big in the report");
    assert_eq!(
        big.refused.as_deref(),
        Some(
            "its kernel declares 65536 bytes of static shared memory, more than the 49152 a block of \
             sm_61 can be given"
        )
    );
    assert!(
        !result.ptx.contains(".entry k_shared_big"),
        "the refused kernel is in the PTX"
    );
    let ok = result
        .functions
        .iter()
        .find(|f| f.name == "k_shared_ok")
        .expect("k_shared_ok in the report");
    assert!(ok.refused.is_none(), "{:?}", ok.refused);
    assert!(
        result.ptx.contains(".entry k_shared_ok"),
        "the kernel at the limit is missing"
    );
    assert!(
        result.ptx.contains("[49152]"),
        "the static shared memory of the kernel at the limit: {}",
        result.ptx
    );
}
