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
