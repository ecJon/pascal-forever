//! The Pascal lowerings against native sm_61 words (tests only).
//!
//! Every lowering of `pascal.rs` and every Pascal interceptor of `instruction.rs` builds its
//! words by hand. A word that decodes is not a right word: the session before these tests
//! shipped several that decoded and computed something else, and each was caught only by
//! comparison with a native anchor (reference/DECISIONS-413.md, "the baseline"). So each test
//! here drives the real code path (the lowering, the rule through `rule::apply_61`, or the
//! translation of a cubin), decodes what comes out with the sm_61 decoder and compares it field
//! by field with the same instruction as nvcc emits it for sm_61: a word read off a cubin built
//! from the same source operation with
//! `toolkits/cuda-12.9.2/bin/nvcc -arch=sm_61 -cubin -Wno-deprecated-gpu-targets -isystem
//! ANCHORS/stub` (the cubins live outside the repository, under `~/code/pascal-forever-anchors`,
//! their source beside them; `python3 -I reference/anchor61.py native FILE` prints a cubin's
//! words with nvdisasm's text and the fields). The literal of each anchor is copied from that
//! output, never derived by hand, and each test pins what nvdisasm says of it (class, operands),
//! so that a mistyped digit fails there.
//!
//! `same_but` is the comparison: two words are the same instruction when their classes agree and
//! they differ in no bit outside the fields the test names - the base of one is the base of the
//! other, the operand and attribute fields masked out - and each named field carries on both
//! sides the value the test states. A register that lands in another field, a modifier on
//! another bit, another class: each fails.
//!
//! The Turing words the tests translate come from the two corpora and from small kernels built
//! with the CUDA 12.9 nvcc for sm_75 (`tests/kernels/k_pascal_*.cu`, the build command in each
//! source): the forms the corpora have no instance of.

use std::collections::HashMap;

use super::{Options, TranslateResult, translate_with_options};
use crate::decode::{Decoded, Decoder};
use crate::elf::Elf;
use vf_tables::pascal::{SM61_CLASSES, SM61_FIELD_BITS, SM61_FIELDS, SM61_OP_NAMES, SM61_OPERANDS};

// ---- helpers ---------------------------------------------------------------------------------------

/// One field of a decoded sm_61 word: its name in the sm_61 description and its bits.
struct Field {
    name: &'static str,
    mask: u64,
}

impl Field {
    fn value(&self, word: u64) -> u64 {
        (word & self.mask) >> self.mask.trailing_zeros()
    }
}

/// The operands and modifiers of a decoded sm_61 word, by the names the sm_61 description gives
/// them. (The decoder keys its `ops` by the ids of `SM61_OP_NAMES`, which are not the sm_75
/// `OP_*` ids: `Decoded::op` reads another operand of a word decoded for 61.)
fn fields(d: &Decoded) -> Vec<Field> {
    let cls = SM61_CLASSES[d.class_id as usize];
    (0..cls.10 as usize)
        .map(|k| {
            let (nid, fid, _scale, _kind) = SM61_OPERANDS[cls.9 as usize + k];
            let (offset, len, ..) = SM61_FIELDS[fid as usize];
            let mut mask = 0u64;
            for &bit in &SM61_FIELD_BITS[offset as usize..offset as usize + len as usize] {
                assert!(
                    bit < 64,
                    "the field {} sits in the control word",
                    SM61_OP_NAMES[nid as usize]
                );
                mask |= 1u64 << bit;
            }
            Field {
                name: SM61_OP_NAMES[nid as usize],
                mask,
            }
        })
        .collect()
}

/// A word of the target, decoded; the panic says when it decodes as nothing.
fn decode(word: u64) -> Decoded {
    Decoder::new(61)
        .decode(u128::from(word))
        .unwrap_or_else(|| panic!("0x{word:016x} is no sm_61 instruction"))
}

/// `0x...`, the class, and the fields that are set, as `reference/anchor61.py` prints a word.
fn describe(word: u64) -> String {
    match Decoder::new(61).decode(u128::from(word)) {
        None => format!("0x{word:016x} (no class)"),
        Some(d) => {
            let set: Vec<String> = fields(&d)
                .iter()
                .filter_map(|f| {
                    let value = f.value(word);
                    (value != 0).then(|| format!("{}={}", f.name, value))
                })
                .collect();
            format!("0x{word:016x} {} {}", d.name, set.join(" "))
        }
    }
}

/// The value of the field `name` of a decoded word; the panic says when the class has no such
/// field.
fn get(d: &Decoded, name: &str) -> u64 {
    let word = (d.word & ((1u128 << 64) - 1)) as u64;
    let field = fields(d)
        .into_iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("{} has no field {name}: {}", d.name, describe(word)));
    field.value(word)
}

/// `produced` and `anchor` are the same instruction: the same class; the same bits wherever
/// `differing` names no field (the base - opcode and constants - and every operand and modifier
/// the test does not name); and each named field carries the value the test states for each
/// side, `(field, in the produced word, in the anchor)`. The names are the sm_61 description's
/// (`describe` prints them).
fn same_but(produced: u64, anchor: u64, differing: &[(&str, u64, u64)]) {
    let (a, b) = (decode(produced), decode(anchor));
    assert_eq!(
        a.name,
        b.name,
        "the produced word is a {} and the anchor a {}: {} against {}",
        a.name,
        b.name,
        describe(produced),
        describe(anchor)
    );
    let mut mask = 0u64;
    for &(name, in_produced, in_anchor) in differing {
        let fa = fields(&a)
            .into_iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name} is no field of {}", a.name));
        let fb = fields(&b)
            .into_iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name} is no field of {}", b.name));
        assert_eq!(fa.mask, fb.mask, "the field {name} sits on other bits in the anchor");
        assert_eq!(
            fa.value(produced),
            in_produced,
            "the produced word: {}",
            describe(produced)
        );
        assert_eq!(fb.value(anchor), in_anchor, "the anchor: {}", describe(anchor));
        mask |= fa.mask;
    }
    let named: Vec<&str> = differing.iter().map(|&(name, _, _)| name).collect();
    assert_eq!(
        produced & !mask,
        anchor & !mask,
        "outside {} the words differ: produced {}, anchor {}",
        named.join(", "),
        describe(produced),
        describe(anchor)
    );
}

/// Translate a cubin for sm_61, with the map.
fn pascal(bytes: &[u8]) -> TranslateResult {
    let opts = Options {
        target_sm: 61,
        ..Options::default()
    };
    translate_with_options(bytes, true, &opts).unwrap()
}

/// A kernel's code in a cubin: one 16-byte record per instruction.
fn records(bytes: &[u8], kernel: &str) -> Vec<u128> {
    let elf = Elf::parse(bytes).unwrap();
    let section = &elf.sections[elf.section(&format!(".text.{kernel}")).expect("the kernel's section")];
    assert!(section.data.len().is_multiple_of(16));
    (0..section.data.len() / 16)
        .map(|i| u128::from_le_bytes(section.data[16 * i..16 * i + 16].try_into().unwrap()))
        .collect()
}

/// A cubin whose kernel has `new` in place of its records: (offset, record).
fn patched(bytes: &[u8], kernel: &str, new: &[(usize, u128)]) -> Vec<u8> {
    let mut elf = Elf::parse(bytes).unwrap();
    let si = elf.section(&format!(".text.{kernel}")).expect("the kernel's section");
    for &(at, record) in new {
        elf.sections[si].data[at..at + 16].copy_from_slice(&record.to_le_bytes());
    }
    elf.write()
}

/// A kernel's records, decoded as sm_75.
fn sources(bytes: &[u8], kernel: &str) -> Vec<Decoded> {
    let mut dec = Decoder::new(75);
    records(bytes, kernel)
        .into_iter()
        .map(|r| {
            dec.decode(r)
                .unwrap_or_else(|| panic!("the record {r:032x} is no sm_75 instruction"))
        })
        .collect()
}

/// The translated kernel's words: the low 8 bytes of each record of the output.
fn words(result: &TranslateResult, kernel: &str) -> Vec<u64> {
    records(&result.bytes, kernel)
        .iter()
        .map(|r| (r & ((1u128 << 64) - 1)) as u64)
        .collect()
}

/// What the instruction at source offset `at` of `kernel` became: (its offset in the output,
/// its word, what the map calls it).
fn became(result: &TranslateResult, kernel: &str, at: usize) -> Vec<(usize, u64, String)> {
    let words = words(result, kernel);
    result
        .map
        .as_ref()
        .expect("the translation with its map")
        .iter()
        .filter_map(|entry| {
            let (name, new, old, what) = entry;
            (name == kernel && *old == at as u64).then(|| (*new as usize, words[*new as usize / 16], what.clone()))
        })
        .collect()
}

/// The one word the instruction at source offset `at` became; the panic says when it became
/// another number.
fn became_one(result: &TranslateResult, kernel: &str, at: usize) -> u64 {
    let all = became(result, kernel, at);
    assert_eq!(
        all.len(),
        1,
        "the instruction at 0x{at:x} became {} words, not one: {:016x?}",
        all.len(),
        all.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    all[0].1
}

/// Why the kernel refused.
fn refusal(result: &TranslateResult, kernel: &str) -> Option<String> {
    result
        .report
        .iter()
        .find(|f| f.name == kernel)
        .expect("the kernel's report")
        .refused
        .clone()
}

/// The value of the field `name` of a word; the class and the field from the word's own decode.
fn field(word: u64, name: &str) -> u64 {
    get(&decode(word), name)
}

/// `word` with the field `name` cleared (its mask comes from the word's own decode).
fn clear(word: u64, name: &str) -> u64 {
    let f = fields(&decode(word))
        .into_iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("{name} is no field of {}", describe(word)));
    word & !f.mask
}

/// The sm_75 record of the kernel at `at`, with the operand `name` (an sm_75 operand name) set
/// to `value` - a word of a form the corpus has no instance of, the rest of it the corpus's.
fn with_operand(bytes: &[u8], kernel: &str, at: usize, name: &str, value: u64) -> u128 {
    let d = &sources(bytes, kernel)[at / 16];
    let nid = crate::generated::fields::OP_NAMES
        .iter()
        .position(|&n| n == name)
        .unwrap_or_else(|| panic!("no sm_75 operand {name}"));
    super::util::put_operand(d, nid as u16, value, 75).unwrap()
}

const CORPUS_129: &[u8] = include_bytes!("../../../../tests/kernels/k_basic.129.sm75.cubin");
const CORPUS_135: &[u8] = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");

/// mathk of the 12.9 corpus with the classes its sm_61 rules do not pair yet replaced by
/// records that translate (word-level tests do not care what the patched instructions
/// compute): the immediate FFMAs take a register-FFMA record (mathk 0x980), the immediate
/// float adds a register-fadd record (mathk 0xed0), the f2f downconvert whose rule word
/// fails the sm_61 decode (the ignored test below) and the two LEA records of the epilogue
/// take a mov__RI record (mathk 0x810). This is the only way to see the produced words of
/// the lowerings late in the function: a refused kernel's code is a trap, so nothing of it
/// reaches the output.
fn patched_mathk() -> Vec<u8> {
    let src = sources(CORPUS_129, "mathk");
    let records = records(CORPUS_129, "mathk");
    let ffma_donor = records[0x980 / 16];
    assert_eq!(src[0x980 / 16].name, "ffma__RRR_RRR");
    let fadd_donor = records[0xed0 / 16];
    assert_eq!(src[0xed0 / 16].name, "fadd__RRR_RR");
    let mov_donor = records[0x810 / 16];
    assert_eq!(src[0x810 / 16].name, "mov__RI");
    let mut new: Vec<(usize, u128)> = Vec::new();
    for (k, d) in src.iter().enumerate() {
        let donor = match d.name {
            "ffma__RRI_RRI" => Some(ffma_donor),
            "fadd__RRI_RI" => Some(fadd_donor),
            "f2f_f64_downconvert__RRR_RRR" | "lea_lo_noimm__RCR_RCR" | "lea_hi_noimm_x__RCR_RCR" => Some(mov_donor),
            _ => None,
        };
        if let Some(donor) = donor {
            new.push((16 * k, donor));
        }
    }
    patched(CORPUS_129, "mathk", &new)
}

// ---- the shifts (pascal.rs's lower_shift_reg, lower_shift_imm, lower_shf_s64; the
// interceptors' plain-shift and register-amount paths) ----------------------------------------------

/// The sign extraction and the plain shifts of mathk (12.9 corpus) against native words of the
/// same source operations (the mathk61 build, the same C source): the `SHF.R.S32.HI Rd, RZ,
/// 0x1f, Ra` of `i >> 31` is the native `SHR R3, R0, 0x1f` (arithmetic, the IsSigned bit), the
/// `SHF.L.U32` of `x << 8` the native `SHL R6, R2, 0x8`, the `SHF.R.U32.HI Rd, RZ, imm, Rc`
/// of an unsigned `>> imm` the native `SHR.U32`. The bases match the anchors in every bit the
/// registers and the amounts do not carry - an earlier reading of the Turing fmt turned the
/// sign extraction into a logical shift; this is its anchor.
#[test]
fn the_plain_shift_words_match_the_native_shr_and_shl() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());

    // mathk 0x0b0: SHF.R.S32.HI R3, RZ, 0x1f, R0 (i >> 31). Native mathk61 0x0098:
    // `SHR R3, R0, 0x1f` = 0x3829000001f70003 - the same registers, the same word.
    let produced = became_one(&result, "mathk", 0x0b0);
    same_but(produced, 0x3829000001f70003, &[]);

    // mathk 0x180: SHF.L.U32 R5, R2, 0x8, RZ (x << 8). Native mathk61 0x0118:
    // `SHL R6, R2, 0x8` = 0x3848000000870206.
    let produced = became_one(&result, "mathk", 0x180);
    same_but(produced, 0x3848000000870206, &[("Rd", 5, 6)]);

    // mathk 0x160: SHF.R.U32.HI R4, RZ, 0x17, R2. Native mathk61 0x0178:
    // `SHR.U32 R7, R5, 0x5` = 0x3828000000570507 (the logical right of the same form).
    let produced = became_one(&result, "mathk", 0x160);
    same_but(
        produced,
        0x3828000000570507,
        &[("Rd", 4, 7), ("Ra", 2, 5), ("uImm", 0x17, 5)],
    );

    // mathk 0x200: SHF.R.U32.HI R8, RZ, 0x5, R6 - the same form once more.
    let produced = became_one(&result, "mathk", 0x200);
    same_but(
        produced,
        0x3828000000570507,
        &[("Rd", 8, 7), ("Ra", 6, 5), ("uImm", 5, 5)],
    );
}

/// The register-amount shifts of mathk (12.9 corpus, the four `shf__RRR_RRR` records): the
/// lowering the interceptor carries for them (`lower_shift_reg`) is the native plain shift
/// with the register B (`SHL R7, R5, R10` = 0x5c48000000a70507 and `SHR.U32 R5, R9, R6` =
/// 0x5c28000000670905, the mathk61 words of the same source lines). This test states what the
/// produced words must be for the words to be right.
///
/// IGNORED: the interceptor branch is dead code. Its gate (`instruction.rs`) admits only
/// `ushf__URuIUR_URIR` and `shf__RuIR_RIR`, never `shf__RRR_RRR`, so the four records fall to
/// the rule path, whose single row (`rules-sm61.tsv`: `shf__RRR_RRR SHF_L_reg corpus 1/2`)
/// targets SHF_L_reg for both directions. The left words come out as SHF_L_reg funnels - the
/// native is a plain SHL, and the low word of (Ra:RZ) << Rb equals Ra << Rb, so they compute
/// the right value - but the two right words (`SHF.R.U32.HI Rd, RZ, Rb, Rc`, the high word of
/// a 64-bit right shift) come out as the same SHF_L_reg: `R7 >> R4` is translated into the
/// funnel (RZ:R7) << R4, whose low word is 0 for any amount in 1..=32. Un-ignored, the first
/// assertion below fails with produced 0x5bf803800047ff07 (SHF_L_reg) against the native
/// 0x5c28000000670808 (SHR.U32 with the register B).
#[test]
#[ignore = "BUG: the register-amount right shifts lower to SHF_L_reg left funnels. The \
interceptor's shf__RRR_RRR branch is dead (its gate names only shf__RuIR_RIR and \
ushf__URuIUR_URIR), and the rule table's single row targets SHF_L_reg for both directions. \
mathk 0x640 (`SHF.R.U32.HI R7, RZ, R4, R7` = R7 >> R4) produced 0x5bf803800047ff07 (SHF_L_reg \
Rd=7 Ra=255 Rb=4 Rc=7: the low word of (RZ:R7) << R4, i.e. 0); native mathk61 0x04c8 \
`SHR.U32 R8, R8, R6` = 0x5c28000000670808 is the native pairing's form (Rc >> Rb). Likewise \
mathk 0x690 produced 0x5bf802800047ff05 against the native 0x5c28000000670905."]
fn the_register_amount_right_shifts_lower_to_the_native_shr_form() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());

    // mathk 0x640: SHF.R.U32.HI R7, RZ, R4, R7 (fmt 3, U32 - logical). Native: SHR.U32 with
    // the register B, the base of mathk61 0x04c8 `SHR.U32 R8, R8, R6` = 0x5c28000000670808.
    let produced = became_one(&result, "mathk", 0x640);
    let expected = super::pascal::lower_shift_reg(7, 7, 4, 7, 0, 1, false);
    same_but(produced, expected, &[]);
    same_but(
        expected,
        0x5c28000000670808,
        &[("Rd", 7, 8), ("Ra", 7, 8), ("Rb", 4, 6)],
    );

    // mathk 0x690: SHF.R.U32.HI R5, RZ, R4, R5. Native mathk61 0x04b8:
    // `SHR.U32 R5, R9, R6` = 0x5c28000000670905.
    let produced = became_one(&result, "mathk", 0x690);
    let expected = super::pascal::lower_shift_reg(5, 5, 4, 7, 0, 1, false);
    same_but(produced, expected, &[]);
    same_but(expected, 0x5c28000000670905, &[]);
}

/// The register-amount left shifts of mathk (12.9 corpus): what is produced today is the rule
/// table's SHF_L_reg funnel (`SHF.L.W R11, R2, R11, R4` = 0x5bfc020000b7020b is the native
/// fun_l61 word that pins the class's roles: Ra the low word, Rb the amount, Rc the high word
/// flowing in). For the corpus's forms (Rc at RZ) the funnel's low word equals the native
/// pairing's plain SHL (`SHL R7, R5, R10` = 0x5c48000000a70507, mathk61 0x0498), so the words
/// compute right - but they are not the native instruction, and the direction the rule drops
/// is exactly what makes the right shifts wrong (the ignored test above). This test pins the
/// produced words field by field: a change of the rule, of the roles, or a fall to another
/// class fails here.
#[test]
fn the_register_amount_left_shifts_come_out_as_the_anchored_shf_l_reg_roles() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());

    // The fun_l61 anchor pins the roles: decode it and name them.
    let funnel = 0x5bfc020000b7020b;
    assert_eq!(
        decode(funnel).name,
        "SHF_L_reg",
        "the fun_l61 anchor `SHF.L.W R11, R2, R11, R4`"
    );
    assert_eq!(field(funnel, "Ra"), 2, "the low word");
    assert_eq!(field(funnel, "Rb"), 11, "the amount register");
    assert_eq!(field(funnel, "Rc"), 4, "the high word flowing in");

    // mathk 0x610: SHF.L.U32 R8, R9, R6, RZ -> the low word of (R9:RZ) << R6.
    let produced = became_one(&result, "mathk", 0x610);
    assert_eq!(decode(produced).name, "SHF_L_reg", "0x{produced:016x}");
    same_but(
        produced,
        funnel,
        &[
            ("Rd", 8, 11),
            ("Ra", 9, 2),
            ("Rb", 6, 11),
            ("Rc", 255, 4),
            ("CWMode", 0, 1),
        ],
    );
    // and the native pairing of the same source line (mathk61 0x0498 `SHL R7, R5, R10`)
    // carries the same (dest, value, amount) triple:
    let shl = 0x5c48000000a70507;
    assert_eq!(decode(shl).name, "SHL", "the mathk61 anchor");
    assert_eq!(field(shl, "Rd"), 7);
    assert_eq!(field(shl, "Ra"), 5);
    assert_eq!(field(shl, "Rb"), 10);

    // mathk 0x630: SHF.L.U32 R6, R7, R6, RZ.
    let produced = became_one(&result, "mathk", 0x630);
    assert_eq!(decode(produced).name, "SHF_L_reg", "0x{produced:016x}");
    same_but(
        produced,
        funnel,
        &[
            ("Rd", 6, 11),
            ("Ra", 7, 2),
            ("Rb", 6, 11),
            ("Rc", 255, 4),
            ("CWMode", 0, 1),
        ],
    );
}

/// The immediate right funnel's low word (dbl of the 12.9 corpus, 0x190: `SHF.R` dir 1, hilo
/// 0, fmt 0 - the signed 64-bit form, both halves real: Ra=9, Rc=6, Sb=7): the Maxwell
/// SHF_R_imm computes it directly, and the native build of the same source line is
/// shift6461's `SHF.R.S64 R14, R2, 0x7, R3` = 0x38f801e00077020e. The maxshift field carries
/// the 64-bit clamp code 3 (the S64 member of `maxShift "32"=0, .., U64=2, S64=3`) on both
/// sides - the anchor pins it.
#[test]
fn the_immediate_right_funnel_low_word_reproduces_the_native_anchor() {
    let result = pascal(CORPUS_129);
    assert!(refusal(&result, "dbl").is_none(), "dbl translates on the 12.9 corpus");

    let produced = became_one(&result, "dbl", 0x190);
    // the anchor of the same source operation: shift6461 0x00a8 block `SHF.R.S64 R14, R2,
    // 0x7, R3` (maxshift 3 = the S64 clamp).
    let anchor = 0x38f801e00077020e;
    assert_eq!(decode(anchor).name, "SHF_R_imm", "the shift6461 anchor");
    assert_eq!(field(anchor, "maxshift"), 3, "the S64 clamp code");
    assert_eq!(field(anchor, "uImm"), 7);
    same_but(
        produced,
        anchor,
        &[("Rd", 9, 14), ("Ra", 9, 2), ("Rc", 6, 3), ("uImm", 7, 7)],
    );
    // the produced word is the pure lowering's own:
    assert_eq!(produced, super::pascal::lower_shf_s64(9, 9, 6, 7, 7).unwrap());
}

/// The unsigned form of the same funnel (fmt 3): nvcc's native word is the U64 member
/// (shift6461 0x0088 `SHF.R.U64 R10, R2, 0x7, R3` = 0x38f801c00077020a, maxshift 2), the
/// lowering emits the signed clamp 3 for every form. For amounts below 32 the low word is
/// unaffected (the fill bits of a right funnel live above bit 32), so the value is right;
/// this test pins what is emitted, and the gate that keeps the unsigned forms below 32.
#[test]
fn the_unsigned_funnel_form_takes_the_signed_clamp_below_32() {
    // the anchor: shift6461 0x0088 `SHF.R.U64 R10, R2, 0x7, R3`, maxshift 2 (U64).
    let anchor = 0x38f801c00077020a;
    assert_eq!(decode(anchor).name, "SHF_R_imm");
    assert_eq!(field(anchor, "maxshift"), 2, "the U64 clamp code");
    // the lowering always emits 3 (the S64 member); the low word of the shift is the same
    // while the amount stays below 32.
    let produced = super::pascal::lower_shf_s64(10, 2, 3, 7, 7).unwrap();
    assert_eq!(field(produced, "maxshift"), 3);
    same_but(produced, anchor, &[("maxshift", 3, 2)]);

    // the gate: an unsigned form of 32 and up refuses (the low word of an unsigned funnel
    // from 32 up fills with zeros where the signed one fills with the high word's sign - the
    // anchored class has no native word for it). dbl 0x190 is the signed fmt 0; patched to
    // the unsigned fmt 3 with Sb 40 it must refuse.
    let bytes = patched(
        CORPUS_129,
        "dbl",
        &[(
            0x190,
            with_operand(CORPUS_129, "dbl", 0x190, "fmt", 3).set_bit(0x190, "Sb", 40),
        )],
    );
    let result = pascal(&bytes);
    assert!(
        refusal(&result, "dbl")
            .unwrap_or_default()
            .contains("only the signed form has a native anchor for amounts of 32 and above"),
        "the unsigned funnel of 40 refused: {:?}",
        refusal(&result, "dbl")
    );
}

/// A u128 with the sm_75 operand `name` set: the helper's two-step shape (put_operand gives a
/// word, this sets the field of the record's low word) is what the patched-record tests need.
trait SetBit {
    fn set_bit(self, at: usize, name: &str, value: u64) -> u128;
}
impl SetBit for u128 {
    fn set_bit(mut self, _at: usize, name: &str, value: u64) -> u128 {
        let nid = crate::generated::fields::OP_NAMES
            .iter()
            .position(|&n| n == name)
            .unwrap_or_else(|| panic!("no sm_75 operand {name}"));
        let d = Decoder::new(75)
            .decode(self)
            .unwrap_or_else(|| panic!("the record is no sm_75 instruction"));
        self = super::util::put_operand(&d, nid as u16, value, 75).unwrap();
        self
    }
}
