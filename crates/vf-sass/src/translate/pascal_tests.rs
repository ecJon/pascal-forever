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
//!
//! On reading decoded sm_61 words: `decode_sm61` keys its `ops` by the ids of
//! `vf_tables::pascal::SM61_OP_NAMES` (the sm_61 descriptions' operand names), which are NOT
//! the sm_75 `OP_*` ids of `vf_tables::fields` - `Decoded::op(OP_RD)` on a word decoded for 61
//! reads another operand or none (the baseline's reported disagreement: an IADD word with
//! Rd=12, Ra=12, Rb=6 reported (0, 12, 255) through the `OP_*` ids). These tests therefore
//! never use `op`/`op_or` on an sm_61 decode: `fields` reads the class's rows of
//! `SM61_OPERANDS` directly, and `field`/`get`/`describe` name fields the way the sm_61
//! description (and `reference/anchor61.py`) names them. The same mixing of the two id spaces
//! sits in `util.rs`'s `put_operand_by_class_61` (it looks the operand name up in the sm_75
//! `OP_NAMES` and matches the result against the `SM61_OP_NAMES` ids of `SM61_OPERANDS`), and
//! `assemble_sm61` names its operands in the sm_61 space correctly.

use super::{Options, TranslateResult, translate_with_options};
use crate::decode::{Decoded, Decoder};
use crate::elf::Elf;
use vf_tables::pascal::{SM61_CLASSES, SM61_FIELD_BITS, SM61_FIELDS, SM61_OP_NAMES, SM61_OPERANDS};

// ---- helpers ---------------------------------------------------------------------------------------

/// One field of a decoded sm_61 word: its name in the sm_61 description and its bits.
pub(crate) struct Field {
    pub(crate) name: &'static str,
    pub(crate) mask: u64,
}

impl Field {
    pub(crate) fn value(&self, word: u64) -> u64 {
        (word & self.mask) >> self.mask.trailing_zeros()
    }
}

/// The operands and modifiers of a decoded sm_61 word, by the names the sm_61 description gives
/// them. (The decoder keys its `ops` by the ids of `SM61_OP_NAMES`, which are not the sm_75
/// `OP_*` ids: `Decoded::op` reads another operand of a word decoded for 61.)
pub(crate) fn fields(d: &Decoded) -> Vec<Field> {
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
pub(crate) fn decode(word: u64) -> Decoded {
    Decoder::new(61)
        .decode(u128::from(word))
        .unwrap_or_else(|| panic!("0x{word:016x} is no sm_61 instruction"))
}

/// `0x...`, the class, and the fields that are set, as `reference/anchor61.py` prints a word.
pub(crate) fn describe(word: u64) -> String {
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
pub(crate) fn same_but(produced: u64, anchor: u64, differing: &[(&str, u64, u64)]) {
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

/// The translated kernel's words, in stream order: the three instruction slots of
/// each 32-byte block (the emitter's layout; the padding NOPs of a short last
/// block come along and are simply past the items).
fn words(result: &TranslateResult, kernel: &str) -> Vec<u64> {
    let elf = Elf::parse(&result.bytes).unwrap();
    let section = &elf.sections[elf.section(&format!(".text.{kernel}")).expect("the kernel's section")];
    assert!(section.data.len().is_multiple_of(32));
    let mut out = Vec::new();
    for block in section.data.chunks(32).filter(|b| b.len() == 32) {
        for word in block[8..].chunks(8).filter(|w| w.len() == 8) {
            out.push(u64::from_le_bytes(word.try_into().unwrap()));
        }
    }
    out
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
            (name == kernel && *old == at as u64).then(|| {
                // The item index of the offset, worked out here rather than through
                // the emitter's inverse, so the layout is checked independently.
                let k = (3 * (new / 32) + ((new % 32) / 8) - 1) as usize;
                (*new as usize, words[k], what.clone())
            })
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
pub(crate) fn field(word: u64, name: &str) -> u64 {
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

/// The Turing `IMAD.MOV.U32 Rd, RZ, RZ, imm` (the corpus's every `imad__RRsI_RRI`, the
/// constant move through the multiply-add) is the MOV32I the native pairing itself uses
/// for constants: mathk61 0x930 `MOV32I R9, 0x3aaf85ed` = 0x0103aaf85ed7f009. Until this
/// round the lowering put the immediate in the XMAD's multiply position (`RZ * imm + RZ`),
/// computing 0 - mathk's wide address multiply multiplied by nothing and every thread read
/// x[0] (the mathk2 round's GPU probes: y=|x| gave 0, y=i gave the right index, y=address
/// gave the pointer unmultiplied). The immediate of the class is the ADDEND (Sc, nvdisasm's
/// own reading), so the move is the whole computation.
#[test]
fn the_imad_constant_move_is_the_mov32i_the_native_uses() {
    let result = pascal(CORPUS_135);
    // mathk 0x60: `IMAD.MOV.U32 R13, RZ, RZ, 0x4` (the wide address multiply's multiplier)
    let w = became_one(&result, "mathk", 0x60);
    let anchor = 0x0103aaf85ed7f009u64; // native mathk61 0x930, `MOV32I R9, 0x3aaf85ed`
    assert_eq!(decode(w).name, "MOV32I", "{} is not the constant move", describe(w));
    assert_eq!(field(w, "quadMask"), 15, "the MOV32I's always-form");
    assert_eq!(field(w, "Pg"), 7, "unguarded, as the source is");
    assert_eq!(field(w, "uImm"), 4, "the constant 4 as the whole value");
    same_but(
        w,
        anchor,
        &[("Rd", 13, 9), ("uImm", field(w, "uImm"), field(anchor, "uImm"))],
    );
    // a second one with a float payload: mathk 0x9c0 `IMAD.MOV.U32 R4, RZ, RZ, 0x3f800000`
    let w = became_one(&result, "mathk", 0x9c0);
    assert_eq!(decode(w).name, "MOV32I", "{} is not the constant move", describe(w));
    assert_eq!(field(w, "uImm"), 0x3f800000, "the float constant whole");
    // and one that loads zero: dbl 0x600 `IMAD.MOV.U32 R5, RZ, RZ, 0x0`
    let w = became_one(&result, "dbl", 0x600);
    assert_eq!(decode(w).name, "MOV32I");
    assert_eq!(w, 0x010000000007f005, "MOV32I R5, 0, the zero constant");
}

/// The guard's inversion rides the Turing word's bit 15 and the Maxwell word's bit 19, and
/// `mov__RI`'s MOV32I carries it: block_sum 135 0x60 `@!P0 MOV R3, 0x4` against the native
/// mathk61 anchor `@!P0 MOV32I R6, 0x7fffffff` = 0x0107fffffff8f006 (0xae8). Dropped, the
/// constant loaded on the wrong side of its compare (the produced word ran `@P0`, the
/// mathk2 round found it word-walking the slowpath).
#[test]
fn the_mov32i_keeps_the_guards_inversion() {
    let result = pascal(CORPUS_135);
    let w = became_one(&result, "block_sum", 0x60);
    let anchor = 0x0107fffffff8f006u64;
    assert_eq!(decode(w).name, "MOV32I");
    assert_eq!(field(w, "Pg@not"), 1, "the inversion bit 19: {}", describe(w));
    assert_eq!(field(w, "Pg"), 0, "the guard P0");
    assert_eq!(field(w, "uImm"), 4, "the constant");
    same_but(
        w,
        anchor,
        &[("Rd", 3, 6), ("uImm", field(w, "uImm"), field(anchor, "uImm"))],
    );
    // the unguarded neighbour stays unguarded: mathk 0xfc0's `MOV R5, 0x0` keeps Pg 7 and
    // no inversion.
    let w = became_one(&result, "mathk", 0xfc0);
    assert_eq!(field(w, "Pg@not"), 0, "no inversion where the source has none");
    assert_eq!(field(w, "Pg"), 7, "PT");
}

/// The Turing `IMAD.MOV.U32 Rd, RZ, RZ, Rc` (the register copy through the multiply, the
/// corpus's every `imad__RRR_RRR`) is the Maxwell MOV with the source in Rb: the native
/// mathk61 words `@!P0 MOV R6, R4` = 0x5c98078000480006 (0xac8) and `MOV R4, RZ` =
/// 0x5c9807800ff70004 (0x130). Until this round it lowered to the IMAD class (opcode 0x5a),
/// a form no anchor holds and one the GP104 executes unlike its description; the produced
/// words are MOV now. The negate move (`IMAD.MOV R10, RZ, RZ, -R9`, Rc@negate) refuses -
/// the MOV names no negate.
#[test]
fn the_imad_register_move_is_the_mov_the_native_uses() {
    let result = pascal(CORPUS_135);
    // mathk 0xe80: `@!P0 IMAD.MOV.U32 R4, RZ, RZ, R12` - the guarded one
    let w = became_one(&result, "mathk", 0xe80);
    assert_eq!(w, 0x5c98078000c80004, "MOV R4, R12 under !P0 (the native 0xac8 shape)");
    let anchor = 0x5c98078000480006u64;
    same_but(w, anchor, &[("Rd", 4, 6), ("Rb", 12, 4)]);
    // mathk 0xfa0: `IMAD.MOV.U32 R8, RZ, RZ, R4` - the unguarded one
    let w = became_one(&result, "mathk", 0xfa0);
    assert_eq!(w, 0x5c98078000470008, "MOV R8, R4, PT (the Pg 7 of 0x5c9807800ff70004)");
    assert_eq!(field(w, "Pg"), 7, "PT");
    assert_eq!(field(w, "Pg@not"), 0, "no inversion");
    // The negated move (`IMAD.MOV Rd, RZ, RZ, -Rc`, Rc@negate at record bit 75) lowers to
    // `IADD Rd, -Rc, RZ` (sm_61 oracle `neg.s32`: 0x5c1200000ff70007), never passing as a plain
    // MOV; patching mathk 0xfa0 (`IMAD.MOV.U32 R8, RZ, RZ, R4`) with bit 75 yields `IADD R8, -R4, RZ`.
    let record = records(CORPUS_135, "mathk")[0xfa0 / 16];
    let negated = record | (1u128 << 75);
    let bytes = patched(CORPUS_135, "mathk", &[(0xfa0, negated)]);
    let translated_neg = pascal(&bytes);
    let w_neg = became_one(&translated_neg, "mathk", 0xfa0);
    assert_eq!(
        w_neg, 0x5c1200000ff70408,
        "IMAD.MOV R8, RZ, RZ, -R4 -> IADD R8, -R4, RZ"
    );
}

/// The IMAD products with register sources (k_pascal_imad.129.sm75.cubin, the CUDA 12.9 sm_75
/// build of k_pascal_imad.cu): the forms whose sm_61 rule word is the IMAD class, opcode 0x5a.
const IMAD_129: &[u8] = include_bytes!("../../../../tests/kernels/k_pascal_imad.129.sm75.cubin");

/// What the instruction at source offset `at` became, in stream order (the map's rows come in
/// no order of their own).
fn sequence(result: &TranslateResult, kernel: &str, at: usize) -> Vec<(usize, u64, String)> {
    let mut all = became(result, kernel, at);
    all.sort_by_key(|p| p.0);
    all
}

/// The native chain for `a * b + c` on sm_61, the words of blk54_mul61 (the ANCHORS build of
/// the same source: `a * b + c` of three loaded registers), each with nvdisasm's text:
const XMAD_MRG: u64 = 0x5b007fa800070600; // `XMAD.MRG R0, R6.H1, R0.H1, RZ`       (0xb0)
const XMAD_CORE: u64 = 0x5b0001800007060b; // `XMAD R11, R6, R0, R3`                 (0xa8)
const XMAD_PSL: u64 = 0x5b30059800070600; // `XMAD.PSL.CBCC R0, R6.H1, R0.H1, R11`  (0xd8)

/// The three words a product `Rd = Ra * Rb + Rc` became are the native XMAD chain: the merge
/// of the two high halves in a register of the pool, the low product with the addend, and the
/// combine that re-reads the low product (`lower_imad_xmad`'s register form). Each word is the
/// native word of its role in every bit but the registers, which the caller states by role.
fn is_the_xmad_chain(produced: &[(usize, u64, String)], rd: u64, ra: u64, rb: u64, rc: u64) {
    let words: Vec<u64> = produced.iter().map(|p| p.1).collect();
    assert_eq!(
        words.len(),
        3,
        "the product became {words:016x?}, not the three words of the chain"
    );
    for (k, w) in words.iter().enumerate() {
        assert_eq!(decode(*w).name, "XMAD", "word {k} is not an XMAD: {}", describe(*w));
    }
    let rt = field(words[0], "Rd");
    assert_ne!(rt, 255, "the merge has no register of its pool");
    // the merge: the two high halves into the pool's register, no addend
    same_but(
        words[0],
        XMAD_MRG,
        &[("Rd", rt, 0), ("Ra", ra, 6), ("Rb", rb, 0), ("Rc", 255, 255)],
    );
    // the low product with the addend, into the destination
    same_but(
        words[1],
        XMAD_CORE,
        &[("Rd", rd, 11), ("Ra", ra, 6), ("Rb", rb, 0), ("Rc", rc, 3)],
    );
    // the combine: the high halves' product shifted in, the low product re-read as the addend
    same_but(
        words[2],
        XMAD_PSL,
        &[("Rd", rd, 0), ("Ra", ra, 6), ("Rb", rt, 0), ("Rc", rd, 11)],
    );
    assert_ne!(rt, rd, "the merge overwrote the destination before the combine read it");
}

/// The uniform copy `IMAD.U32 Rd, RZ, RZ, URc` (`imad__RRU_RRU`: block_sum's `w`) is the MOV
/// of its register sibling, the uniform register in the ordinary one that holds it (UR4 is
/// R18 there): `MOV R3, R18` = 0x5c98078001270003, the native mathk61 shape of `MOV R8, R21`
/// = 0x5c98078001570008 (0x188). Until the blk54 round it went out as the IMAD word - the one
/// raw 0x5a word of either corpus, and the whole of block_sum's fault: the word is a race on
/// the GP104 (a native nvcc stream with one IADD3 flipped to it read the destination back as
/// Ra*Rb + Rc in 12 of 24 launches and as another value in the other 12, on no stall that was
/// tried), and `w` came out 0x7f82 for 0x80 in every launch, the shared loads addressing past
/// their window (sync 700). One word replaced by this MOV, the stream otherwise untouched,
/// was IDENTICAL to the native run 8 of 8 on either corpus.
#[test]
fn the_uniform_copy_through_the_multiply_is_the_mov_the_native_uses() {
    for corpus in [CORPUS_135, CORPUS_129] {
        let result = pascal(corpus);
        // block_sum 0x110: `IMAD.U32 R3, RZ, RZ, UR4`
        let w = became_one(&result, "block_sum", 0x110);
        assert_eq!(w, 0x5c98078001270003, "MOV R3, R18: {}", describe(w));
        let anchor = 0x5c98078001570008u64; // native mathk61 0x188, `MOV R8, R21`
        same_but(w, anchor, &[("Rd", 3, 8), ("Rb", 18, 21)]);
    }
}

/// No word of either corpus's translated stream is of the IMAD class: no native anchor carries
/// a 0x5a-opcode word (nvcc emits XMAD and MOV for sm_61), and the GP104 delivers its result
/// to a fixed-latency reader in only half the launches (the blk54 round's probe).
#[test]
fn no_translated_word_is_an_imad() {
    for corpus in [CORPUS_129, CORPUS_135] {
        let result = pascal(corpus);
        let elf = Elf::parse(&result.bytes).unwrap();
        for section in &elf.sections {
            let Some(kernel) = section.name.strip_prefix(".text.") else {
                continue;
            };
            for w in words(&result, kernel) {
                assert!(
                    !decode(w).name.contains("IMAD"),
                    "{kernel} carries {}, an IMAD word: {}",
                    describe(w),
                    "the GP104 delivers its result to a fixed-latency reader in only half the launches"
                );
            }
        }
    }
}

/// The products with register sources - `imad__RRR_RRR`, `imad__RUR_RUR` (its second factor in
/// a uniform register), `imad__RRU_RRU` (its addend in one) - are the XMAD chain, the uniform
/// registers in the ordinary ones that hold them (the same register the USHF that wrote UR4
/// wrote). Until the blk54 round each was the IMAD word: the layer's output of the three
/// kernels of the cubin differed from the native sm_61 run in 20 of 20 launches each.
#[test]
fn the_register_products_are_the_native_xmad_chain() {
    let result = pascal(IMAD_129);
    for kernel in ["imad_regs", "imad_acc", "imad_guarded"] {
        assert!(
            refusal(&result, kernel).is_none(),
            "{kernel} refuses: {:?}",
            refusal(&result, kernel)
        );
    }
    // imad_regs 0xa0: `IMAD R11, R0, R7, R9` - three registers
    is_the_xmad_chain(&sequence(&result, "imad_regs", 0xa0), 11, 0, 7, 9);
    // 0xb0: `IMAD R9, R0, UR4, R9` - the second factor is the uniform register
    let rur = sequence(&result, "imad_regs", 0xb0);
    let home = field(rur[0].1, "Rb");
    is_the_xmad_chain(&rur, 9, 0, home, 9);
    // 0xc0: `IMAD R7, R0, R7, UR4` - the addend is, in the same register
    let rru = sequence(&result, "imad_regs", 0xc0);
    is_the_xmad_chain(&rru, 7, 0, 7, field(rru[1].1, "Rc"));
    assert_eq!(field(rru[1].1, "Rc"), home, "UR4 has one register");
    // and that register is the one `USHF.R.U32.HI UR4, URZ, 0x1, UR4` (0x90) wrote: the
    // native block_sum61 form of the shift, into the home of UR4
    let sh = became_one(&result, "imad_regs", 0x90);
    assert_eq!(decode(sh).name, "Imm_SHR", "the uniform shift: {}", describe(sh));
    assert_eq!(
        (field(sh, "Rd"), field(sh, "Ra")),
        (home, home),
        "the shift reads and writes UR4's register"
    );
}

/// A product into its first factor's register (the accumulator `a = a * b + c`: imad_acc 0x90
/// `IMAD R0, R0, R5, R4`) runs the chain in two registers of the pool and moves the result
/// home: the chain's last word reads that factor, and its first has written the destination by
/// then. The move is the native register MOV (mathk61 0x188 `MOV R8, R21` = 0x5c98078001570008).
#[test]
fn the_accumulator_product_moves_home_after_the_chain() {
    let result = pascal(IMAD_129);
    let produced = sequence(&result, "imad_acc", 0x90);
    assert_eq!(
        produced.len(),
        4,
        "the accumulator product became {} words: {:016x?}",
        produced.len(),
        produced.iter().map(|p| p.1).collect::<Vec<_>>()
    );
    let into = field(produced[1].1, "Rd");
    assert!(
        !matches!(into, 0 | 5 | 4),
        "the chain's register {into} is one of the product's own"
    );
    is_the_xmad_chain(&produced[..3], into, 0, 5, 4);
    let m = produced[3].1;
    assert_eq!(decode(m).name, "MOV", "the last word is no MOV: {}", describe(m));
    assert_eq!(
        (field(m, "Rd"), field(m, "Rb")),
        (0, into),
        "MOV R0, the chain's register"
    );
    same_but(m, 0x5c98078001570008, &[("Rd", 0, 8), ("Rb", into, 21)]);
    // the second product, `IMAD R7, R0, R7, R6` (0xb0), names a destination of its own and
    // takes the plain chain
    is_the_xmad_chain(&sequence(&result, "imad_acc", 0xb0), 7, 0, 7, 6);
}

/// A guarded product carries its guard, the inversion included, on every word of its sequence:
/// imad_guarded 0xa0 `@!P0 IMAD R7, R7, R0, R5` against the native pascal_imad61 words
/// `@!P0 XMAD R7, R6, R0, R7` = 0x5b00038000080607 (0x88), `@!P0 XMAD.MRG R0, R6, R0.H1,
/// RZ` = 0x5b007fa800080600 (0x90) and `@!P0 XMAD.PSL.CBCC R6, R6.H1, R0.H1, R7` =
/// 0x5b30039800080606 (0x98). The chain lowerings carried the predicate but not its
/// inversion (`carry_the_guard`'s own finding for the wide chain).
#[test]
fn the_guarded_product_carries_the_inversion_on_every_word() {
    let result = pascal(IMAD_129);
    let produced = sequence(&result, "imad_guarded", 0xa0);
    assert_eq!(
        produced.len(),
        4,
        "the guarded accumulator became {} words",
        produced.len()
    );
    let words: Vec<u64> = produced.iter().map(|p| p.1).collect();
    let (merge, into) = (field(words[0], "Rd"), field(words[1], "Rd"));
    for &w in &words {
        assert_eq!(
            (field(w, "Pg"), field(w, "Pg@not")),
            (0, 1),
            "the guard !P0 on {}",
            describe(w)
        );
    }
    same_but(
        words[0],
        0x5b007fa800080600,
        &[("Rd", merge, 0), ("Ra", 7, 6), ("Rb", 0, 0), ("Rc", 255, 255)],
    );
    same_but(
        words[1],
        0x5b00038000080607,
        &[("Rd", into, 7), ("Ra", 7, 6), ("Rb", 0, 0), ("Rc", 5, 7)],
    );
    same_but(
        words[2],
        0x5b30039800080606,
        &[("Rd", into, 6), ("Ra", 7, 6), ("Rb", merge, 0), ("Rc", into, 7)],
    );
    // the move home is the native register MOV under the same guard (the anchor is unguarded)
    same_but(
        words[3],
        0x5c98078001570008,
        &[("Rd", 7, 8), ("Rb", into, 21), ("Pg", 0, 7), ("Pg@not", 1, 0)],
    );
}

/// The const-bank multiplies took the chain without the inversion (their corpus words are
/// unguarded): block_sum 135 0x40 `IMAD R2, R6, c[0x0][0x0], R7` under `!P0` - the record
/// with bit 15 set and Pg 0 - makes its three words guarded by !P0, like the native pairing's
/// own guarded chain (pascal_imad61 imad_guarded 0x88..0x98); and mathk's `IMAD R12, R6, R13,
/// c[0x2][0x0]` (0x240, under !P6 there), its addend's const move included, its four.
#[test]
fn the_const_bank_chain_carries_the_inversion_too() {
    let record = records(CORPUS_135, "block_sum")[0x40 / 16];
    let guarded = (record & !(7u128 << 12)) | (1u128 << 15);
    let result = pascal(&patched(CORPUS_135, "block_sum", &[(0x40, guarded)]));
    let words = sequence(&result, "block_sum", 0x40);
    assert_eq!(words.len(), 3, "the chain's three words");
    for (_, w, _) in &words {
        assert_eq!(
            (field(*w, "Pg"), field(*w, "Pg@not")),
            (0, 1),
            "the guard !P0 on {}",
            describe(*w)
        );
    }
    // (under !P6: P0 of mathk is the carry predicate of an IMAD.X pair, which the carry
    // scan guards - a word reading it as its guard refuses before it comes here)
    let record = records(CORPUS_135, "mathk")[0x240 / 16];
    let guarded = (record & !(7u128 << 12)) | (6u128 << 12) | (1u128 << 15);
    let result = pascal(&patched(CORPUS_135, "mathk", &[(0x240, guarded)]));
    let words = sequence(&result, "mathk", 0x240);
    assert_eq!(words.len(), 4, "the addend's const move and the chain's three words");
    assert_eq!(
        decode(words[0].1).name,
        "Const_MOV",
        "the addend's move: {}",
        describe(words[0].1)
    );
    for (_, w, _) in &words {
        assert_eq!(
            (field(*w, "Pg"), field(*w, "Pg@not")),
            (6, 1),
            "the guard !P6 on {}",
            describe(*w)
        );
    }
}

/// The integer compare with an immediate keeps its immediate. `lower_isetp_imm`'s base word
/// carried its anchor's 4 until the blk54 round, so the compare was against `imm | 4`: mathk's
/// `ISETP.EQ.AND P0, PT, R12.reuse, 0x8` (135 0x2c0) came out as 0xc and its 0x10 (0x2f0) as
/// 0x14 - two different cases of the libdevice dispatch on one value. The native words carry
/// each immediate as it is (mathk61 `ISETP.EQ.AND P2, PT, R10.reuse, 0x8, PT` =
/// 0x3665038000870a17).
#[test]
fn the_immediate_compare_keeps_its_immediate() {
    // (the 129 corpus's ISETP immediates are mathk's too, and its mathk refuses: a wide
    // IMAD no lowering takes yet)
    let ats = [
        (0x270u64, 4u64),
        (0x2c0, 8),
        (0x2d0, 0xc),
        (0x2f0, 0x10),
        (0x370, 0x14),
        (0x3b0, 0x18),
        (0x400, 0x1c),
        (0x490, 0x20),
    ];
    let result = pascal(CORPUS_135);
    for &(at, imm) in &ats {
        let w = became_one(&result, "mathk", at as usize);
        assert_eq!(decode(w).name, "Imm_ISETP", "mathk 0x{at:x} is {}", describe(w));
        assert_eq!(
            field(w, "uImm"),
            imm,
            "mathk 0x{at:x} compares with {} for 0x{imm:x}: {}",
            field(w, "uImm"),
            describe(w)
        );
    }
    // the fixture's compares are the native words with their own registers and immediates:
    // imad_cmp 0x80 `ISETP.GE.U32.AND P1, PT, R0, 0x28, PT` and 0x90 `... P3, PT, R0, 0x1b`
    // against pascal_imad61's `ISETP.NE.U32.AND P0, PT, R0, 0x1, PT` = 0x366a038000170007
    // (imad_guarded 0x30), and 0xa0 `ISETP.NE.AND P0, PT, R4, 0x1, PT` and 0xb0
    // `ISETP.NE.AND P2, PT, R4, 0x20, PT` against mathk61's `ISETP.NE.AND P0, PT, R23,
    // 0x6, PT` = 0x366b038000671707 (0x1e8)
    let result = pascal(IMAD_129);
    for (at, imm, pd, ra, anchor) in [
        (0x80, 0x28, 1, 0, 0x366a038000170007u64),
        (0x90, 0x1b, 3, 0, 0x366a038000170007),
        (0xa0, 1, 0, 4, 0x366b038000671707),
        (0xb0, 0x20, 2, 4, 0x366b038000671707),
    ] {
        let w = became_one(&result, "imad_cmp", at);
        assert_eq!(decode(w).name, "Imm_ISETP", "imad_cmp 0x{at:x} is {}", describe(w));
        assert_eq!(field(w, "uImm"), imm, "imad_cmp 0x{at:x}: {}", describe(w));
        same_but(
            w,
            anchor,
            &[
                ("Pd", pd, 0),
                ("Ra", ra, if anchor == 0x366a038000170007 { 0 } else { 23 }),
                ("uImm", imm, if anchor == 0x366a038000170007 { 1 } else { 6 }),
                ("ICmpAll", field(w, "ICmpAll"), field(anchor, "ICmpAll")),
            ],
        );
    }
}

/// A negative immediate takes the register form: no native ISETP carries one (the native ISET
/// words carry its sign at bit 56, `ISET.EQ.AND R9, R0, -0x1, PT` = 0x375503fffff70009), and
/// the single word built from it was no sm_61 instruction at all - `imm << 20` ran through
/// the Pa, bop and compare fields (imad_cmp 0xc0 `ISETP.NE.AND P4, PT, R4, -0x1, PT`: the
/// layer declined the kernel, lookup 218). The value moves into a register of the pool with
/// the MOV32I and the compare reads it: the native `ISETP.GE.AND P1, PT, R7, R4, PT` =
/// 0x5b6d03800047070f (isetp61 0x48), the same form the wide immediates take.
#[test]
fn the_negative_immediate_compare_takes_the_register_form() {
    let result = pascal(IMAD_129);
    let produced = sequence(&result, "imad_cmp", 0xc0);
    assert_eq!(
        produced.len(),
        2,
        "imad_cmp 0xc0 became {}: {:016x?}",
        produced.len(),
        produced.iter().map(|p| p.1).collect::<Vec<_>>()
    );
    let (mov, cmp) = (produced[0].1, produced[1].1);
    assert_eq!(decode(mov).name, "MOV32I", "{}", describe(mov));
    let temp = field(mov, "Rd");
    assert_eq!(field(mov, "uImm"), 0xffff_ffff, "the value as it is: {}", describe(mov));
    assert_eq!(decode(cmp).name, "ISETP", "{}", describe(cmp));
    same_but(
        cmp,
        0x5b6d03800047070f,
        &[
            ("Pd", 4, 1),
            ("Ra", 4, 7),
            ("Rb", temp, 4),
            ("Integer32", field(cmp, "Integer32"), 1),
            ("ICmpAll", field(cmp, "ICmpAll"), field(0x5b6d03800047070f, "ICmpAll")),
        ],
    );
}

/// What has no lowering refuses rather than coming out as the IMAD word: a factor or the
/// destination at RZ (ptxas writes that as the move; no anchor carries the XMAD with an RZ
/// operand) and a negated addend (the corpus's negate move `IMAD.MOV R10, RZ, RZ, -R9` is the
/// 129 corpus's own, its test above). Before the blk54 round all of these passed as the word.
#[test]
fn the_imad_forms_without_a_lowering_refuse() {
    // block_sum 0x110 `IMAD.U32 R3, RZ, RZ, UR4` with its Rb a register: a product by zero
    let zero = with_operand(CORPUS_135, "block_sum", 0x110, "Rb", 7);
    let result = pascal(&patched(CORPUS_135, "block_sum", &[(0x110, zero)]));
    let message = refusal(&result, "block_sum").unwrap_or_else(|| panic!("a product by RZ must refuse"));
    assert!(
        message.contains("multiplies or writes RZ"),
        "the refusal names the zero factor: {message}"
    );
    // the destination at RZ, on a real product: `IMAD.U32 RZ, R0, R7, UR4`-like (Rb a
    // register here too, or it would be the copy)
    let bytes = patched(CORPUS_135, "block_sum", &[(0x110, zero)]);
    let nowhere = with_operand(&bytes, "block_sum", 0x110, "Rd", 255);
    let result = pascal(&patched(&bytes, "block_sum", &[(0x110, nowhere)]));
    let message = refusal(&result, "block_sum").unwrap_or_else(|| panic!("a product into RZ must refuse"));
    assert!(
        message.contains("multiplies or writes RZ"),
        "the refusal names RZ: {message}"
    );
    // a real product with its uniform addend negated (URc@negate, record bit 63):
    // imad_regs 0xc0 `IMAD R7, R0, R7, UR4`
    let negated = records(IMAD_129, "imad_regs")[0xc0 / 16] | (1u128 << 63);
    let result = pascal(&patched(IMAD_129, "imad_regs", &[(0xc0, negated)]));
    let message = refusal(&result, "imad_regs").unwrap_or_else(|| panic!("a negated addend must refuse"));
    assert!(
        message.contains("negates its source"),
        "the refusal names the negate: {message}"
    );
}

/// The register count the ELF declares covers every register the translated words name. The
/// GTX 1070 faults a kernel at its first sync (715) whose words touch a register above the
/// count declared in the global `.nv.info` attribute 0x2f (the function named by the index
/// of its FUNC symbol, the count the second word; the launch bisect of the anchors'
/// g1-logs: the word `XMAD.MRG` `0x4f107f8000070408` with Rd=8 in a kernel of 7 declared
/// registers syncs 715, the same word with Rd=3 or with the count raised syncs 0 - the
/// bank-form modifier bits are not what the hardware rejects). The count was written by a
/// section index the attr did not carry (one function's count landed in another's entry:
/// the corpus's saxpy kept its source count of 10 under words naming R16), and the wide
/// chain's temporaries were never counted (`ctx.pool(9)` against a reservation of two:
/// saxpy's chain named R13-R16 under 12).
#[test]
fn the_declared_register_count_covers_every_register_the_words_name() {
    for corpus in [CORPUS_129, CORPUS_135] {
        let result = pascal(corpus);
        let elf = Elf::parse(&result.bytes).unwrap();
        // The declared counts: attr 0x2f of the global .nv.info, the function named by the
        // index of its FUNC symbol (the emitter's own key).
        let symbols = elf.symbols().expect("the symbol table");
        let info = &elf.sections[elf.section(".nv.info").expect("the global .nv.info")];
        let data = &info.data;
        let mut declared = std::collections::HashMap::new();
        let mut pos = 0;
        while pos + 4 <= data.len() {
            let fmt = data[pos];
            let attr = data[pos + 1];
            let val = u16::from_le_bytes(data[pos + 2..pos + 4].try_into().unwrap()) as usize;
            if fmt == 4 && attr == 0x2f && pos + 12 <= data.len() {
                let symbol = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap());
                let count = u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap());
                let named = symbols
                    .get(symbol as usize)
                    .filter(|s| s.info & 0xf == 2)
                    .map(|s| s.name.clone());
                if let Some(name) = named {
                    declared.insert(name, count);
                }
            }
            pos += if fmt == 4 { 4 + val } else { 4 };
        }
        assert!(
            !declared.is_empty(),
            "the global .nv.info carries no 0x2f register counts"
        );
        for report in &result.report {
            if report.refused.is_some() {
                continue;
            }
            let count = *declared
                .get(&report.name)
                .unwrap_or_else(|| panic!("no declared count for {}", report.name));
            let mut top = 0u64;
            for word in words(&result, &report.name) {
                let dec = decode(word);
                for f in fields(&dec) {
                    if matches!(f.name, "Rd" | "Ra" | "Rb" | "Rc") {
                        let v = f.value(word);
                        if v != 255 {
                            top = top.max(v);
                        }
                    }
                }
            }
            assert!(
                u64::from(count) > top,
                "{}: the ELF declares {count} registers but its words name R{top}",
                report.name
            );
        }
    }
}

/// mathk of the 12.9 corpus with the classes its sm_61 rules do not pair yet replaced by
/// records that translate (word-level tests do not care what the patched instructions
/// compute): the immediate FFMAs take a register-FFMA record (mathk 0x980), the immediate
/// float adds a register-fadd record (mathk 0xed0), the f2f downconvert whose rule word
/// fails the sm_61 decode (the ignored test below) and the two LEA records of the epilogue
/// take a mov__RI record (mathk 0x810). This is the only way to see the produced words of
/// the lowerings late in the function: a refused kernel's code is a trap, so nothing of it
/// The classes the sm_61 rules do not pair yet, replaced by records that translate (a
/// word-level test does not care what the patched instructions compute): a refused kernel's
/// code is a trap, so nothing of it reaches the output and no produced word can be checked.
/// The 12.9 corpus's mathk carries, as of the carry merge (2026-11-30): no rule for
/// fmul__RIR_RI (5), ffma__RIR_RIR (13), ffma__RRI_RRI (12), fsel__RRR_RRR (6) and
/// sel__RuIR_RIR (1); the honest refusal of imad_wide__RRR_RRR (1, the rule word would be a
/// 32-bit IMAD); the f2f downconvert whose rule word fails the sm_61 decode (1, the ignored
/// BUG test) and the fadd__RI words whose lowering builds words that fail the decode (5, the
/// ignored BUG test); and the regressed mixed carry add at 0x2e0 with its carry producer at
/// 0x2d0 (the ignored BUG test: the merged carry frame looks the plain Ra=5 up in the
/// uniform homes). The mov__RI record at 0x810 is the donor. The lop3_lut__RRR_RRR records
/// (0x730, 0x740: `LOP3.LUT R4, RZ, R4, RZ, 0x33, !PT`) joined the list when the dropped
/// fields' pins began to enforce (rule.rs): their trailing Pp@not = 1 sits on the rule's
/// attr0 pin [0], and the modified words refuse rather than ride with the inversion dropped.
fn patched_mathk() -> Vec<u8> {
    patch_kernel(
        CORPUS_129,
        "mathk",
        &[
            "fmul__RIR_RI",
            "ffma__RIR_RIR",
            "ffma__RRI_RRI",
            "fsel__RRR_RRR",
            "fsel__RIR_RIR",
            "sel__RuIR_RIR",
            "imad_wide__RRR_RRR",
            "f2f_f64_downconvert__RRR_RRR",
            "fadd__RRI_RI",
            "lop3_lut__RRR_RRR",
            // the negate register move refuses since the imad__RRR_RRR round (the MOV
            // names no negate): this patch's purpose is the other classes' words.
            "imad__RRR_RRR",
        ],
        &[],
    )
}

/// dbl of the 12.9 corpus with the classes it refuses on replaced (the mov__RI record is the
/// donor): no rule for dfma__RRsI_RRI (1) and dmul__RsIR_RI (1), the honest refusal of the
/// sign-extending LEA (2, no Maxwell sx32 - the kernel's own documented refusal), and the
/// X-carry wide multiply whose consumer the LEA pair was (patching the consumers leaves the
/// carry predicate unread, so the producer goes too). The immediate DFMA whose rule row the
/// generator drops rides no rule either: `the_dfma_immediate_rule_is_absent_and_unanchored`
/// pins that the Imm_DFMA rule stays absent, so the records refuse rather than
/// mistranslate.
fn patched_dbl() -> Vec<u8> {
    patch_kernel(
        CORPUS_129,
        "dbl",
        &[
            "lea_hi_noimm_sx32_x__RRR_RRR",
            "lea_lo_noimm__RCR_RCR",
            "dfma__RRsI_RRI",
            "dmul__RsIR_RI",
            "imad_wide_x__RsIR_RIR",
        ],
        &[
            (0x130, "the carry producer of the patched imad_wide_x"),
            (0x1a0, "its carry write, orphaned by the patches"),
        ],
    )
}

/// half_dot of the 12.9 corpus with its unpaired HMUL2 replaced (no rule; the mov__RI donor).
fn patched_half_dot() -> Vec<u8> {
    patch_kernel(CORPUS_129, "half_dot", &["hmul2__RR"], &[])
}

/// Replace every record whose class is in `classes` (and the named offsets) with a translating
/// donor record of the same kernel.
fn patch_kernel(bytes: &[u8], kernel: &str, classes: &[&str], ats: &[(usize, &str)]) -> Vec<u8> {
    let src = sources(bytes, kernel);
    let donor = src
        .iter()
        .position(|d| d.name == "mov__RI")
        .map(|k| 16 * k)
        .unwrap_or_else(|| panic!("{kernel} has no mov__RI donor"));
    let donor_record = records(bytes, kernel)[donor / 16];
    assert_eq!(src[donor / 16].name, "mov__RI");
    let mut new: Vec<(usize, u128)> = Vec::new();
    for (k, d) in src.iter().enumerate() {
        if classes.contains(&d.name) {
            new.push((16 * k, donor_record));
        }
    }
    for &(at, why) in ats {
        assert_ne!(
            src[at / 16].name,
            "mov__RI",
            "{why}: the record to patch at 0x{at:x} moved"
        );
        new.push((at, donor_record));
    }
    patched(bytes, kernel, &new)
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
/// The bug this test pinned: the interceptor branch for the class was dead code - its gate
/// (`instruction.rs`) admitted only `ushf__URuIUR_URIR` and `shf__RuIR_RIR`, never
/// `shf__RRR_RRR`, so the four records fell to the rule path, whose SHF_L_reg row targets the
/// left funnel for both directions: `R7 >> R4` came out as the funnel (RZ:R7) << R4, whose
/// low word is 0 for any amount in 1..=32 (produced 0x5bf803800047ff07 against the native
/// 0x5c28000000670808). The interceptor now takes the dir-1 records itself (lower_shift_reg,
/// the native SHR form) and leaves the dir-0 low words on the rule path's funnel.
#[test]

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
    // `SHR.U32 R5, R9, R6` = 0x5c28000000670905. (The corpus record's registers are the
    // test's own R5/R4; the anchor's R9/R6 are named in `differing`.)
    let produced = became_one(&result, "mathk", 0x690);
    let expected = super::pascal::lower_shift_reg(5, 5, 4, 7, 0, 1, false);
    same_but(produced, expected, &[]);
    same_but(expected, 0x5c28000000670905, &[("Ra", 5, 9), ("Rb", 4, 6)]);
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
    // the unpatched kernel translates whole since the sx32 round (its sign-extending LEA
    // lowers to the native SHR + IADD.X pairing); the funnel sits before it, and the
    // patched driver produces it.
    let unpatched = pascal(CORPUS_129);
    assert!(
        refusal(&unpatched, "dbl").is_none(),
        "dbl translates: {:?}",
        refusal(&unpatched, "dbl")
    );
    let result = pascal(&patched_dbl());
    assert!(refusal(&result, "dbl").is_none());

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
    let base = patched_dbl();
    let bytes = patched(
        &base,
        "dbl",
        &[(
            0x190,
            with_operand(&base, "dbl", 0x190, "fmt", 3).set_bit(0x190, "Sb", 40),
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

// ---- the .HI-left funnel (the reversed-amount SHF_R_imm) -------------------------------------------

/// The .HI-left funnel of mathk (12.9 corpus, 0x6c0: `SHF.L.U32.HI R4, R7, 0x2, R9` - the
/// high word of (R7:R9) << 2): the lowering emits the Maxwell SHF_R_imm with the REVERSED
/// amount (the high word of a left shift by s is the low word of the right shift by 32-s on
/// the same pair), while nvcc's native word for the same source line is a SHF_L with the
/// amount as given (shift6461 0x0068 `SHF.L.U64 R7, R2, 0x7, R3` = 0x36f801c000770207,
/// maxshift 2 = the U64 member). The two compute the same 32 bits for the covered amounts
/// (1..=32, i.e. reversed 0..=31: the fill bits of the right funnel live above the low
/// word), but the emitted instruction is not the native one and its clamp says S64 where
/// the native says U64. This test pins the relation field by field.
#[test]
fn the_hi_left_funnel_lowers_to_the_reversed_amount_of_the_native_l_form() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());

    // the corpus record's own operands (the sm_75 decoder reads them):
    let d = &sources(CORPUS_129, "mathk")[0x6c0 / 16];
    assert_eq!(d.name, "shf__RuIR_RIR");
    let (ra, rc, sb) = (
        u64::from(d.op_or_name("Ra", 255)),
        u64::from(d.op_or_name("Rc", 255)),
        u64::from(d.op_or_name("Sb", 0)),
    );
    assert_eq!(
        (ra, rc, sb),
        (7, 9, 2),
        "the corpus record SHF.L.U32.HI R4, R7, 0x2, R9"
    );

    let produced = became_one(&result, "mathk", 0x6c0);
    assert_eq!(decode(produced).name, "SHF_R_imm", "0x{produced:016x}");
    assert_eq!(field(produced, "Rd"), 4);
    assert_eq!(field(produced, "Ra"), ra, "the pair's low word");
    assert_eq!(field(produced, "Rc"), rc, "the pair's high word");
    assert_eq!(field(produced, "Pg"), 7);

    // the native anchor: shift6461 0x0068 `SHF.L.U64 R7, R2, 0x7, R3` (the same source
    // operation, a 64-bit left shift's high word, native amount 7):
    let native = 0x36f801c000770207;
    assert_eq!(decode(native).name, "SHF_L_imm", "the shift6461 anchor");
    assert_eq!(field(native, "uImm"), 7, "the native carries the amount as given");
    assert_eq!(field(native, "maxshift"), 2, "the native says U64");
    // the relation: the emitted right funnel carries 32 minus the record's amount (the
    // native anchor demonstrates the direction nvcc takes - the amount as given - with its
    // own source's amount 7), and the S64 clamp where the native carries the U64 one.
    assert_eq!(field(produced, "uImm"), 32 - sb, "the reversed amount");
    assert_eq!(field(produced, "maxshift"), 3, "the lowering emits the S64 clamp");
    // and the produced word is the pure lowering's own:
    assert_eq!(
        produced,
        super::pascal::lower_shf_s64(4, ra as u32, rc as u32, 7, (32 - sb) as u32).unwrap()
    );
}

// ---- the Scale map (rule.rs's conv 7) --------------------------------------------------------------

/// The Scale value map: every Turing Scale member must land on the Maxwell member of the same
/// name. The two descriptions number them differently - Turing `Scale "D8"=1, "D4"=2, "D2"=3,
/// "noscale"=4, "M2"=5, "M4"=6, "M8"=7, "INVALID0"=0` (sm75_1.txt) against Maxwell `Scale
/// NONE, D2, D4, D8, M8, M4, M2, INVALIDSCALE37` (sm57_1.txt: 0..6) - and a name-blind move
/// put the Maxwell D4 where the Turing noscale belongs (the DECISIONS-413 ruling that added
/// conv 7). The rule fmul__RRR_RR -> FMUL is applied to the corpus's own record (mathk 0x820,
/// which carries noscale) with each member patched in; the produced words must decode (the
/// Maxwell domain excludes 7) and carry the name-matched value.
#[test]
fn the_scale_map_lands_every_turing_member_on_the_maxwell_one() {
    // (Turing raw, Maxwell raw of the same name)
    let map = [(1u64, 3u64), (2, 2), (3, 1), (4, 0), (5, 6), (6, 5), (7, 4)];
    let rule_idx = crate::rule::find_rule_61("fmul__RRR_RR", "FMUL").expect("the fmul rule");
    let record = records(CORPUS_129, "mathk")[0x820 / 16];
    assert_eq!(sources(CORPUS_129, "mathk")[0x820 / 16].name, "fmul__RRR_RR");
    for (turing, maxwell) in map {
        let word = with_operand(CORPUS_129, "mathk", 0x820, "scale", turing);
        let out = match crate::rule::apply_61(rule_idx, word, &|u| Some(u), &Some) {
            crate::rule::Applied::Word(w) => (w & ((1u128 << 64) - 1)) as u64,
            other => panic!("scale {turing} did not apply: {other:?}"),
        };
        assert_eq!(decode(out).name, "FMUL", "scale {turing} -> 0x{out:016x}");
        assert_eq!(
            field(out, "Scale"),
            maxwell,
            "Turing scale {turing} must land on the Maxwell member of the same name"
        );
    }
    // Turing INVALID0 (0) has no Maxwell member: the rule refuses it.
    let word = with_operand(CORPUS_129, "mathk", 0x820, "scale", 0);
    assert!(
        matches!(
            crate::rule::apply_61(rule_idx, word, &|u| Some(u), &Some),
            crate::rule::Applied::NotAllowed
        ),
        "Turing INVALID0 must refuse"
    );
    // the corpus's own words carry noscale and come out as Maxwell NONE (0):
    let out = match crate::rule::apply_61(rule_idx, record, &|u| Some(u), &Some) {
        crate::rule::Applied::Word(w) => (w & ((1u128 << 64) - 1)) as u64,
        other => panic!("the corpus record did not apply: {other:?}"),
    };
    assert_eq!(field(out, "Scale"), 0, "noscale -> NONE");
}

// ---- the i2f conversions ---------------------------------------------------------------------------

/// The i2f fixed-word patch: the rule rows carry neither the destination format nor the
/// source-type encoding - the generator's success pass patches them per target class and
/// source width from the native anchors (DECISIONS-413, "i2f 修复落地"). The anchors:
/// `I2F.F64.S64 R6, R6` = 0x5cb8000000672f06 (I2F_F64: dstfmt 3, the source type 11 at bits
/// [10-13]) and `I2F.F32.S32 R7, R6` = 0x5cb8000000672a07 (I2F: dstfmt 2, the source type
/// 10). The corpus's own words (mathk 0x780 the 64-bit one, mathk 0x0f0 and half_dot 0x0f0
/// the 32-bit ones) must come out as those anchors with the registers alone different.
#[test]
fn the_i2f_words_carry_the_fixed_bits_the_native_anchors_name() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());

    // mathk 0x780: i2f_Rd64__Rb_64b Rd=4 Rb=6 (I2F.F64.S64 R4, R6).
    let produced = became_one(&result, "mathk", 0x780);
    same_but(produced, 0x5cb8000000672f06, &[("Rd", 4, 6)]);

    // mathk 0x0f0: i2f__Rb_32b Rd=7 Rb=9 (I2F.F32.S32 R7, R9).
    let produced = became_one(&result, "mathk", 0x0f0);
    same_but(produced, 0x5cb8000000672a07, &[("Rd", 7, 7), ("Rb", 9, 6)]);

    // half_dot 0x0f0: i2f__Rb_32b Rd=7 Rb=7 (the anchor's own registers are Rb=6); the
    // patched driver - the kernel's HMUL2 has no rule pair, and a refused kernel produces
    // nothing.
    let result = pascal(&patched_half_dot());
    let produced = became_one(&result, "half_dot", 0x0f0);
    same_but(produced, 0x5cb8000000672a07, &[("Rb", 7, 6)]);
}

// ---- the DADD and DFMA alias rules -----------------------------------------------------------------

/// The DADD alias: the Turing three-input form's Rc is the second source pair, which the
/// Maxwell DADD names Rb (DECISIONS-413, "DADD 别名落地": the corpus word `DADD R4 = R4 + R6`
/// checked field by field). The rule dadd__RRR_RR -> DADD applied to dbl's own record (12.9
/// corpus 0x240: Ra=4, Rc=6, Rd=4) must come out as the native dbl61 word
/// `DADD R2, R8, R2` = 0x5c70000000270802 with the registers alone different - Ra rides,
/// Rc lands in Rb.
#[test]
fn the_dadd_rule_moves_the_turing_rc_into_the_maxwell_rb() {
    let rule_idx = crate::rule::find_rule_61("dadd__RRR_RR", "DADD").expect("the dadd rule");
    let record = records(CORPUS_129, "dbl")[0x240 / 16];
    assert_eq!(sources(CORPUS_129, "dbl")[0x240 / 16].name, "dadd__RRR_RR");
    let out = match crate::rule::apply_61(rule_idx, record, &|u| Some(u), &Some) {
        crate::rule::Applied::Word(w) => (w & ((1u128 << 64) - 1)) as u64,
        other => panic!("the rule did not apply: {other:?}"),
    };
    let anchor = 0x5c70000000270802; // dbl61 0x05b0 `DADD R2, R8, R2`
    assert_eq!(decode(anchor).name, "DADD", "the dbl61 anchor");
    same_but(out, anchor, &[("Rd", 4, 2), ("Ra", 4, 8), ("Rb", 6, 2)]);
    // the produced word is what the translation of dbl carries at that offset (the patched
    // driver: the unpatched kernel refuses at its epilogue's LEA before reaching nothing -
    // 0x240 sits after the records the sm_61 rules do not pair, and a refused kernel
    // produces nothing at all):
    let result = pascal(&patched_dbl());
    assert_eq!(became_one(&result, "dbl", 0x240), out);
}

/// The DFMA const-bank MULTIPLIER: the Turing form's bank is the SECOND source (the
/// product's operand - `DFMA R8, R2, c[0x2][0x0], R8` reads R2*const + R8), so the rule
/// dfma__RCR_RCR targets Const_DFMA (Ra*const + Rc, the bank in the multiplier) - not
/// Const1_DFMA (Ra*Rb + const), which carries the bank in the ADDEND and the register
/// addend in the multiplier: dbl's final `fma(x, 1.000001, recip)` went out computing
/// `x*recip + 1.000001` and every element of dbl carried the constant where the division
/// result belongs (the GPU run: at x=0 the native says 1.0, the translation said
/// 1.000001 - bit pattern 0x3ff000010c6f7a0b, the image's own bank word). The record is
/// the 135 corpus's own word (dbl 0x1c0, the one the GPU run executes); the anchor the
/// native dbl61 division tail's own Const_DFMA word (0x0178 `DFMA R8, R2, c[0x2][0x10],
/// R8` = 0x4b70040800470208) - the registers and the bank bank agree, only the offset
/// differs (each compiler lays its own constant bank out).
#[test]
fn the_dfma_bank_multiplier_rule_keeps_the_bank_in_the_multiplier() {
    let rule_idx = crate::rule::find_rule_61("dfma__RCR_RCR", "Const_DFMA")
        .expect("the dfma bank-multiplier rule targets Const_DFMA");
    let record = records(CORPUS_135, "dbl")[0x1c0 / 16];
    assert_eq!(sources(CORPUS_135, "dbl")[0x1c0 / 16].name, "dfma__RCR_RCR");
    let out = match crate::rule::apply_61(rule_idx, record, &|u| Some(u), &Some) {
        crate::rule::Applied::Word(w) => (w & ((1u128 << 64) - 1)) as u64,
        other => panic!("the rule did not apply: {other:?}"),
    };
    let anchor = 0x4b70040800470208; // dbl61 0x0178 `DFMA R8, R2, c[0x2][0x10], R8`
    assert_eq!(decode(anchor).name, "Const_DFMA", "the dbl61 anchor");
    assert_eq!(field(anchor, "constBank"), 2, "the bank word c[0x2][0x10]");
    // the offset field counts 4-byte words: the source's c[0x2][0x0] is word 0, the
    // anchor's c[0x2][0x10] word 4.
    same_but(out, anchor, &[("immConstOffset", 0, 4)]);
    // the produced word is what the translation of dbl carries at that offset:
    let result = pascal(CORPUS_135);
    assert_eq!(became_one(&result, "dbl", 0x1c0), out);
}

/// The extended-const sibling (CX, the 20-bit-offset bank in the same multiplier slot)
/// pairs the same way - never to the Const1_ (bank-addend) class the old table gave it.
/// Neither corpus carries a word of these classes (map_sm61's own count), so the pin is
/// the pairing itself: whatever the analysis makes of them, the Const1_ target that
/// swapped the operands is gone.
#[test]
fn the_extended_bank_multiplier_rows_never_pair_to_the_bank_addend_class() {
    assert!(
        crate::rule::find_rule_61("ffma__RCxR_RCxR", "Const1_FFMA").is_none(),
        "ffma__RCxR_RCxR still pairs to the bank-addend Const1_FFMA"
    );
    assert!(
        crate::rule::find_rule_61("dfma__RCxR_RCxR", "Const1_DFMA").is_none(),
        "dfma__RCxR_RCxR still pairs to the bank-addend Const1_DFMA"
    );
}

/// The DFMA immediate form (dbl 0x200: `DFMA R4, R2, R2, 1.0`): `rules-sm61.tsv` carries the
/// row `dfma__RRsI_RRI Imm_DFMA corpus 1/18`, but the generated `SM61_RULES` table has no
/// such row (the generator emitted the DFMA-family rules except the two Imm_DFMA ones) - the
/// rule cannot be found, and no anchor cubin carries an Imm_DFMA word for calibration. The
/// corpus record does not reach this gap today: its raw word decodes on the sm_61 tables and
/// the "same" fast path passes it through (the ignored BUG test pins that). When the
/// pass-through is fixed, this class must refuse until the rule is generated and anchored.
#[test]
fn the_dfma_immediate_rule_is_absent_and_unanchored() {
    assert!(
        crate::rule::find_rule_61("dfma__RRsI_RRI", "Imm_DFMA").is_none(),
        "the Imm_DFMA rule row the tsv carries is not in the generated tables"
    );
    assert!(
        crate::rule::find_rule_61("dfma__RsIR_RIR", "Imm_DFMA").is_none(),
        "the second Imm_DFMA row is missing too"
    );
}

// ---- the retag -------------------------------------------------------------------------------------

/// The retag condition (`cubin.rs`: `e.header[7] == 0x41 || e.header[8] != target / 10`) must
/// fire on the CUDA 12 corpus too: its images carry header[7] = 0x33 with header[8] = 7 (the
/// CUDA 12 ABI), and an sm_75 image translated for sm_61 must not go out saying ABI 7. The
/// earlier condition matched only the 0x41, which left every CUDA-12-built image unretagged.
/// Each corpus's output says 0x33/6 and carries sm_61 in its ELF flags.
#[test]
fn the_retag_fires_on_the_cuda_12_corpus() {
    for (corpus, name) in [(CORPUS_129, "k_basic.129"), (CORPUS_135, "k_basic.135")] {
        let result = pascal(corpus);
        let out = Elf::parse(&result.bytes).unwrap();
        assert_eq!(out.header[7], 0x33, "{name}: the ABI byte");
        assert_eq!(out.header[8], 6, "{name}: the ABI major says 6.1");
        let flags = u32::from_le_bytes(out.header[0x30..0x34].try_into().unwrap());
        assert_eq!(flags & 0xff, 61, "{name}: sm_61 in the ELF flags");
    }
}

// ---- the FUNC symbols --------------------------------------------------------------------------------

/// The FUNC symbols of the translated image say what nvcc's own sm_61 images say (every
/// native anchor of `~/code/pascal-forever-anchors/*61.cubin`, 21 files): the function that
/// starts its section carries st_value 0 - the first control word of the Pascal stream,
/// which is where the driver takes the entry address from (a symbol left at 8, the first
/// instruction slot behind the control word, enters the block from the middle) - and
/// st_size of the whole section. The source symbols must not ride along either: the trap
/// body of a refused function is shorter or longer than the source's code was, and a stale
/// st_size nvdisasm fatal-rejects the whole file with `Invalid symbol size`; a weak helper
/// of a refused function has no code in the body any more and goes out empty (its index is
/// named by attributes and relocations, so it stays in the table). The 12.9 corpus has the
/// translated kernels (saxpy, histo, warp_sum, block_sum) beside the refused ones (dbl,
/// half_dot, mathk); the refused dbl and mathk of the 13.5 corpus carry their weak
/// slowpath helpers.
#[test]
fn the_pascal_symbols_say_what_nvccs_sm61_images_say() {
    for (corpus, name) in [(CORPUS_129, "k_basic.129"), (CORPUS_135, "k_basic.135")] {
        let result = pascal(corpus);
        let out = Elf::parse(&result.bytes).unwrap();
        let why_of = |function: &str| {
            result
                .report
                .iter()
                .find(|f| f.name == function)
                .and_then(|f| f.refused.clone())
        };
        let mut seen = 0;
        for sym in out.symbols().unwrap() {
            if sym.info & 0xf != 2 || sym.shndx == 0 {
                continue;
            }
            let s = &out.sections[sym.shndx as usize];
            if !s.name.starts_with(".text.") {
                continue;
            }
            seen += 1;
            let function = &s.name[".text.".len()..];
            if why_of(function).is_some() {
                // The refused function: the section is the trap body now. The entry says
                // so - 0, and the body's length - and a helper of the source is empty.
                if sym.other & 0x10 != 0 {
                    assert_eq!(sym.value, 0, "{name}: {function}: the refused entry's st_value");
                    assert_eq!(
                        sym.size,
                        s.data.len() as u64,
                        "{name}: {function}: the refused entry's st_size is the trap body's (the stale source size is what nvdisasm fatal-rejects)"
                    );
                } else {
                    assert_eq!(sym.value, 0, "{name}: {function}: a refused helper's st_value");
                    assert_eq!(sym.size, 0, "{name}: {function}: a refused helper's st_size");
                }
            } else if sym.value == 0 {
                // The translated function's entry: nvcc's own - at the section's first
                // byte, with the whole section as its size.
                assert_eq!(
                    sym.size,
                    s.data.len() as u64,
                    "{name}: {function}: the entry's st_size is the section's"
                );
            } else {
                // A local helper of a translated function (the weak `$__internal..`
                // slowpath): moved with its code, covering the tail - the rule of every
                // native image, and the shape the symbol pass gives it (mathk of the CUDA
                // 13 corpus translates since the immediate-arithmetic round; its slowpath
                // helper rides the translated body).
                assert!(
                    sym.value < s.data.len() as u64,
                    "{name}: {function}: a helper at {}, past the section's {} bytes",
                    sym.value,
                    s.data.len()
                );
                assert_eq!(
                    sym.size,
                    s.data.len() as u64 - sym.value,
                    "{name}: {function}: a helper's st_size covers to the section's end"
                );
            }
            assert!(
                sym.value.saturating_add(sym.size) <= s.data.len() as u64,
                "{name}: {function}: the symbol runs past its section (nvdisasm: Invalid symbol size)"
            );
        }
        assert!(seen >= 7, "{name}: {seen} FUNC symbols of .text. sections seen");
    }
}

// ---- the f2f downconvert (BUG) ---------------------------------------------------------------------

/// The f2f_f64_downconvert rule (F2F_2_64): the produced word carries no source-format code
/// (fmts 0) where the native F2F.F32.F64 carries 14 - the produced word matches no class of
/// the sm_61 tables and the finish pass refuses the whole function (the record sits at mathk
/// 0x7b0, `F2F.F32.F64 R4, R4` - the earlier notes said 0x780, which is the i2f_Rd64__Rb_64b
/// record the i2f test pins; nvdisasm reads the F2F at 0x7b0). The generator's success pass
/// patches the i2f rows per target class and source width from the native anchors; the f2f
/// rows got no such patch; the fixed now carries fmts 14 there too (0x5ca8000000470004, no
/// class, became 0x5ca8000000470e04, decodable and matching the native mathk61 0x0578
/// `F2F.F32.F64 R7, R6` = 0x5ca8000000670e07, F2F_2_64, fmts 14). The corpus record's source
/// register (Rb=4) differs from the anchor's (R6) and is named in `differing`.
#[test]

fn the_f2f_downconvert_rule_word_carries_the_source_format_the_native_has() {
    let rule_idx = crate::rule::find_rule_61("f2f_f64_downconvert__RRR_RRR", "F2F_2_64").expect("the f2f rule");
    let record = records(CORPUS_129, "mathk")[0x7b0 / 16];
    assert_eq!(
        sources(CORPUS_129, "mathk")[0x7b0 / 16].name,
        "f2f_f64_downconvert__RRR_RRR"
    );
    let out = match crate::rule::apply_61(rule_idx, record, &|u| Some(u), &Some) {
        crate::rule::Applied::Word(w) => (w & ((1u128 << 64) - 1)) as u64,
        other => panic!("the rule did not apply: {other:?}"),
    };
    let anchor = 0x5ca8000000670e07; // mathk61 0x0578 `F2F.F32.F64 R7, R6`
    assert_eq!(decode(anchor).name, "F2F_2_64", "the mathk61 anchor");
    assert_eq!(field(anchor, "fmts"), 14);
    same_but(out, anchor, &[("Rd", 4, 7), ("Rb", 4, 6)]);
}

// ---- the immediate float add (BUG) -----------------------------------------------------------------

/// The FADD32I lowering against its native anchors. The immediate-float encodings of sm_61
/// are two classes: Imm_FADD (base 0x3858 - the 19 low bits of the float's top 20 sit at
/// [20..38], the exponent at [31..38] and the mantissa's top 11 at [20..30], the sign
/// alone at bit 56 - with Round1 at [39-40], FTZ at [44], Ra@absolute at [46], Ra@negate
/// at [48], SAT at [50]) and FADD32I (base 0x0800, the raw 32-bit float at [20-51], FTZ
/// at [55], Ra@absolute at [54], Ra@negate at [56]) for the floats Imm_FADD cannot carry
/// (their low 12 bits are not stored: nvcc pairs them by the low bits - zero takes
/// Imm_FADD, anything else FADD32I). The old lowering built the Imm_FADD base with
/// `imm << 20`, which is neither layout. The anchors (all nvdisasm words of native sm_61
/// builds; sources under pascal-forever-anchors: faddimm.cu, faddftz.cu built with
/// -ftz=true, and k_basic's mathk): plain `FADD R8, R7, 1` 0x3858003f80070708;
/// `FADD R7, |R2|, 1` 0x3858403f80070207; -ftz=true `FADD.FTZ R6, R0, 1`
/// 0x3858103f80070006 and `FADD.FTZ.RZ R7, R0, 1` 0x385811bf80070007; `FADD.RZ R11, R4, 1`
/// 0x385801bf8007040b; `FADD.RP R12, R4, 1` 0x3858013f8007040c; `FADD.RM R4, R4, 1`
/// 0x385800bf80070404; `FADD R5, -R4, 1` 0x3859003f80070405; mathk's `FADD R5, R6,
/// -12583039` emitted natively as the FADD32I word 0x080cb40007f70407; faddimm's
/// `FADD R8, R4, -2` 0x3958004000070408 and mathk's `FADD R7, R7, -1` 0x3958003f80070707
/// as the small-float Imm_FADD words. (The bug this test pinned: the old lowering built the
/// word with `imm << 20`, and its first assertion failed with produced 0x385bf80000070708.)
#[test]

fn the_fadd32i_words_reproduce_the_native_anchor_words() {
    // plain 1.0f: the cited anchor.
    assert_eq!(
        super::pascal::lower_fadd_imm(8, 7, 7, 0x3f800000, 0, 0, 0, 0, 0),
        0x3858003f80070708
    );
    // the absolute-value anchor.
    assert_eq!(
        super::pascal::lower_fadd_imm(7, 2, 7, 0x3f800000, 0, 0, 0, 0, 1),
        0x3858403f80070207
    );
    // the ftz bit (the -ftz=true build's word).
    assert_eq!(
        super::pascal::lower_fadd_imm(6, 0, 7, 0x3f800000, 1, 0, 0, 0, 0),
        0x3858103f80070006
    );
    // ftz and the roundings together.
    assert_eq!(
        super::pascal::lower_fadd_imm(7, 0, 7, 0x3f800000, 1, 3, 0, 0, 0),
        0x385811bf80070007
    );
    assert_eq!(
        super::pascal::lower_fadd_imm(11, 4, 7, 0x3f800000, 0, 3, 0, 0, 0),
        0x385801bf8007040b
    );
    assert_eq!(
        super::pascal::lower_fadd_imm(12, 4, 7, 0x3f800000, 0, 2, 0, 0, 0),
        0x3858013f8007040c
    );
    assert_eq!(
        super::pascal::lower_fadd_imm(4, 4, 7, 0x3f800000, 0, 1, 0, 0, 0),
        0x385800bf80070404
    );
    // the negated source.
    assert_eq!(
        super::pascal::lower_fadd_imm(5, 4, 7, 0x3f800000, 0, 0, 0, 1, 0),
        0x3859003f80070405
    );
    // k_basic's own immediates: mathk 0x8c0 (Sc = 0xcb40007f, the float Imm_FADD cannot
    // carry) as nvcc pairs it natively for the same source line; and the small-float
    // anchor (faddimm61 0x0088 `FADD R8, R4, -2` = 0x3958004000070408, Rd/Ra named):
    // 0xc0000000's exponent 128 is the only immediate bit above 1.0f's.
    assert_eq!(
        super::pascal::lower_fadd_imm(5, 6, 7, 0xcb40007f, 0, 0, 0, 0, 0),
        0x080cb40007f70605
    );
    assert_eq!(
        super::pascal::lower_fadd_imm(8, 8, 7, 0xc0000000, 0, 0, 0, 0, 0),
        0x3958004000070808
    );
    // mathk's own small float (0xb40, Sc = 0xbf800000 = -1.0f; the native mathk61 word
    // 0x3958003f80070707 carries it with the test's registers):
    assert_eq!(
        super::pascal::lower_fadd_imm(8, 8, 7, 0xbf800000, 0, 0, 0, 0, 0),
        0x3958003f80070808
    );
}

// ---- the "same" fast path (BUG) --------------------------------------------------------------------

/// `translate_one`'s first step ("Already an sm_70 instruction with no uniform operands")
/// decodes the word with the TARGET decoder - for the Pascal target, the sm_61 tables. A
/// Turing record whose low 64 bits happen to match a Maxwell class pattern therefore passes
/// through UNCHANGED as "same": the output is that Maxwell class, not the Turing instruction.
/// 74 records of the 12.9 corpus and 95 of the CUDA 13 corpus do this - among them words of
/// the kernels the layer reports as fully translated: the five SHFLs of warp_sum go out as
/// FADD32I words (0x0a001f0003007f89 ...), half_dot's HMUL2 as an Imm_VADD (0x2000000502067232),
/// dbl's wide multiply, immediate adds, immediate DFMA and immediate DMUL as LD/IADD32I/
/// TLD4S/LOP3 words (7 records on the 12.9 corpus, 16 on the CUDA 13 one). The finish pass
/// accepts them: they decode - as the wrong instruction. Un-ignored, the first failure below
/// names the first such record.
///
/// (2026-11-30, after the carry merge fc17f92: the fast path now gates on
/// `ctx.target_sm != 61` and this test PASSES un-ignored on the merged tree - the attribute
/// can be dropped at the fix merge. Kept ignored here so the fix agent's branch carries the
/// change.)
#[test]

fn no_turing_word_passes_through_as_an_sm61_class_it_is_not() {
    const WIDE_SIGNED: &[u8] = include_bytes!("../../../../tests/kernels/k_pascal_wide_signed.129.sm75.cubin");
    for (name, corpus) in [("129", CORPUS_129), ("135", CORPUS_135), ("wide_signed", WIDE_SIGNED)] {
        let result = pascal(corpus);
        let elf = Elf::parse(corpus).unwrap();
        let kernels: Vec<String> = elf
            .sections
            .iter()
            .filter(|s| s.name.starts_with(".text."))
            .map(|s| s.name[6..].to_string())
            .collect();
        let mut dec61 = Decoder::new(61);
        for k in &kernels {
            for (i, d) in sources(corpus, k).iter().enumerate() {
                let low = (d.word & ((1u128 << 64) - 1)) as u64;
                let Some(t) = dec61.decode(u128::from(low)) else {
                    continue;
                };
                let got = became(&result, k, i * 16);
                let passthrough = got.iter().any(|(_, w, what)| *what == "same" && *w == low);
                assert!(
                    !passthrough,
                    "{name} {k} 0x{:03x} ({}) decodes on the sm_61 tables as {} and went \
                     out unchanged as 0x{low:016x}",
                    i * 16,
                    d.name,
                    t.name
                );
            }
        }
    }
}

// ---- the WIDE chain (lower_imad_wide) --------------------------------------------------------------

/// The WIDE chain's SIGNED form against the native signed build: wide_imm61.cubin is nvcc's
/// own pairing of `(long long)x[i] * 3680671129LL` (the same source this test's registers are
/// named after), and its chain - the sign-extension SHR, the plain and MRG products of the
/// sign, the sign PSL fold, the IADD3.RS of the middle terms, the PSL producing the low word
/// and the final IADD - is what `lower_imad_wide(signed: true)` must assemble. The lowering
/// keeps its own temporaries where the native reuses registers (the native recomputes a.lo *
/// s.lo into R7 and R3, and holds the constant in R5, R8 and R9), so every comparison names
/// the register fields; every other bit (the XMAD modifiers mrg/bsel/asel/cop/psl, the SHR's
/// IsSigned, the IADD3's dir=.RS, the IADD's plain form) must match the anchors.
///
/// No corpus record drives this form: the CUDA 12.9 compiler splits the sign correction of a
/// signed 64-bit multiply into separate words itself (SHF.R.S32.HI for the sign, an IMAD for
/// the correction, an IADD3 folding it - k_pascal_wide_signed.129.sm75.cubin shows the
/// shape), so every imad_wide the corpora carry is the unsigned fmt.
#[test]

fn the_signed_wide_chain_assembles_the_native_signed_words() {
    // the lowering's registers, chosen beside wide_imm61's: dest lo=R2 hi=R3, Ra=R2, s=R4,
    // t0=R7, tc=R3, m=R5, t1=R6, t3=R8, sign=R0, t4=R9, t5=R11, mid=R12.
    let words =
        super::pascal::lower_imad_wide(2, 2, 4, 7, true, [7, 3, 5, 6, 8, 0, 9, 11, 12], 255, false, false).unwrap();
    assert_eq!(
        words.len(),
        13,
        "SHR + 2 sign products + 5 products + fold + PSL + IADD3 + IADD"
    );

    // wide_imm61 0x00b0 `SHR R0, R2, 0x1f` = 0x3829000001f70200 - the sign extension, the
    // same registers and the same word.
    same_but(words[0], 0x3829000001f70200, &[]);

    // wide_imm61 0x00e8 `XMAD R10, R0, R9, RZ` = 0x5b007f800097000a - sign * s.lo.
    same_but(
        words[1],
        0x5b007f800097000a,
        &[("Rd", 9, 10), ("Ra", 0, 0), ("Rb", 4, 9)],
    );
    // wide_imm61 0x00f0 `XMAD.MRG R9, R0, R9.H1, RZ` = 0x5b007fa800970009 - mrg(sign * s.hi).
    same_but(
        words[2],
        0x5b007fa800970009,
        &[("Rd", 11, 9), ("Ra", 0, 0), ("Rb", 4, 9)],
    );
    // wide_imm61 0x00a8 `XMAD R7, R2, R5, RZ` = 0x5b007f8000570207 - a.lo * s.lo (the CHI's
    // addend).
    same_but(words[3], 0x5b007f8000570207, &[("Rd", 7, 7), ("Rb", 4, 5)]);
    // wide_imm61 0x0108 `XMAD R3, R2, R5, RZ` = 0x5b007f8000570203 - the PSL's addend.
    same_but(words[4], 0x5b007f8000570203, &[("Rd", 3, 3), ("Rb", 4, 5)]);
    // wide_imm61 0x0118 `XMAD.MRG R5, R2, R5.H1, RZ` = 0x5b007fa800570205.
    same_but(words[5], 0x5b007fa800570205, &[("Rd", 5, 5), ("Rb", 4, 5)]);
    // wide_imm61 0x00b8 `XMAD R6, R2, R5.H1, RZ` = 0x5b007f8800570206.
    same_but(words[6], 0x5b007f8800570206, &[("Rd", 6, 6), ("Rb", 4, 5)]);
    // wide_imm61 0x00c8 `XMAD.CHI R8, R2.H1, R5, R7` = 0x5b28038000570208 - the carry folds
    // into the low product in place.
    same_but(
        words[7],
        0x5b28038000570208,
        &[("Rd", 7, 8), ("Rb", 4, 5), ("Rc", 7, 7)],
    );
    // wide_imm61 0x00d0 `XMAD R7, R2.H1, R5.H1, RZ` = 0x5b207f8800570207.
    same_but(words[8], 0x5b207f8800570207, &[("Rd", 8, 7), ("Rb", 4, 5)]);
    // wide_imm61 0x0130 `XMAD.PSL.CBCC R0, R0.H1, R9.H1, R10` = 0x5b30051800970000 - the sign
    // fold (the PSL reads the sign's high half, which a 0/1 sign reduces to its addend).
    same_but(
        words[9],
        0x5b30051800970000,
        &[("Rd", 0, 0), ("Ra", 0, 0), ("Rb", 11, 9), ("Rc", 9, 10)],
    );
    // wide_imm61 0x0138 `XMAD.PSL.CBCC R2, R2.H1, R5.H1, R3` = 0x5b30019800570202 - the low
    // word, the addend re-read.
    same_but(
        words[10],
        0x5b30019800570202,
        &[("Rd", 2, 2), ("Ra", 2, 2), ("Rb", 5, 5), ("Rc", 3, 3)],
    );
    // wide_imm61 0x00f8 `IADD3.RS R6, R8, R6, R7` = 0x5cc003a000670806 - the middle terms.
    same_but(
        words[11],
        0x5cc003a000670806,
        &[("Rd", 12, 6), ("Ra", 7, 8), ("Rb", 6, 6), ("Rc", 8, 7)],
    );
    // wide_imm61 0x0150 `IADD R3, R6, R0` = 0x5c10000000070603 - hi = mid + the sign side.
    same_but(
        words[12],
        0x5c10000000070603,
        &[("Rd", 3, 3), ("Ra", 12, 6), ("Rb", 0, 0)],
    );
}

/// The WIDE chain in the real path: dbl of the 12.9 corpus carries `IMAD.WIDE.U32.U32 R6,
/// R5, -0x1cac0831, RZ` at 0xd0 (imad_wide__RsIR_RIR, no addend) - the unsigned chain the
/// interceptor lowers. The produced sequence (the MOV32I of the constant, then the eight
/// words) must match wide_uns61.cubin's own chain - nvcc's pairing of the same source line
/// (wide_uns.cu) - in every non-register bit. (dbl's other wide records, 0xa0/0x100/0x140,
/// pass through the "same" fast path today; the ignored scan below covers them. The same
/// source built for sm_75 alone lives as tests/kernels/k_pascal_wide_signed.129.sm75.cubin.)
#[test]
fn the_unsigned_wide_chain_in_the_path_matches_the_native_words() {
    let result = pascal(&patched_dbl());
    assert!(refusal(&result, "dbl").is_none());
    let got = became(&result, "dbl", 0xd0);
    assert_eq!(got.len(), 9, "MOV32I + the eight chain words: {got:#018x?}");

    // wide_uns61 0x0090 `MOV32I R8, 0xdb629599` = 0x010db6295997f008.
    // the MOV32I (registers named, the constant equal):
    let (_, mov, ref mov_what) = got[0];
    assert_eq!(mov_what, "imad.wide->XMAD chain", "the map names the chain");
    same_but(
        mov,
        0x010db6295997f008,
        &[("Rd", field(mov, "Rd"), 8), ("uImm", 3813930959, 0xdb629599)],
    );
    let s = field(mov, "Rd");
    // the chain words against wide_uns61 0x00b8..0x0110 (the anchors in source order):
    let anchors = [
        0x5b007f8000870209u64, // XMAD R9, R2, R8, RZ      (t0)
        0x5b007f8000570207,    // XMAD R7, R2, R5, RZ      (tc, the PSL's addend)
        0x5b007fa800570205,    // XMAD.MRG R5, R2, R5.H1   (m)
        0x5b007f8800870206,    // XMAD R6, R2, R8.H1       (t1)
        0x5b28048000870209,    // XMAD.CHI R9, R2.H1, R8, R9 (in place)
        0x5b207f8800870208,    // XMAD R8, R2.H1, R8.H1    (t3)
        0x5b30039800570202,    // XMAD.PSL.CBCC R2, R2.H1, R5.H1, R7
        0x5cc0042000670903,    // IADD3.RS R3, R9, R6, R8
    ];
    // the register flow the roles carry: t0's register, tc's register
    let mut t0_rd = 0u64;
    let mut tc_rd = 0u64;
    for (k, anchor) in anchors.iter().enumerate() {
        let (_, produced, ref what) = got[k + 1];
        assert!(what.starts_with("imad.wide"), "the map names the chain: {what}");
        // the anchor's Ra/Rb/Rc are wide_uns61's own registers; the produced words carry the
        // pool's. Everything but the four register fields must match the anchor.
        let named = [
            ("Rd", field(produced, "Rd"), field(*anchor, "Rd")),
            ("Ra", field(produced, "Ra"), field(*anchor, "Ra")),
            ("Rb", field(produced, "Rb"), field(*anchor, "Rb")),
            ("Rc", field(produced, "Rc"), field(*anchor, "Rc")),
        ];
        same_but_masked(produced, *anchor, &named);
        // and the register flow: the multiply source is the MOV32I's register wherever the
        // anchor's word reads its constant copy
        if (0..=5).contains(&k) {
            assert_eq!(
                field(produced, "Rb"),
                s,
                "word {k}: the multiply source is not the constant's register"
            );
        }
        match k {
            0 => t0_rd = field(produced, "Rd"),
            1 => tc_rd = field(produced, "Rd"),
            4 => assert_eq!(field(produced, "Rc"), t0_rd, "the CHI's addend is not t0"),
            6 => {
                assert_eq!(field(produced, "Rc"), tc_rd, "the PSL's addend is not tc");
                assert_eq!(field(produced, "Rb"), field(got[3].1, "Rd"), "the PSL's merge is not m");
                assert_eq!(
                    field(produced, "Ra"),
                    u64::from(sources(CORPUS_129, "dbl")[0xd0 / 16].op_or_name("Ra", 255)),
                    "the PSL's low half is not Ra"
                );
            }
            7 => assert_eq!(field(produced, "Ra"), t0_rd, "the IADD3 does not add t0"),
            _ => {}
        }
    }
}

/// The wide chain's multiplier stays out of the chain's own destinations. The real path used
/// to give `ctx.pool(1)` (the register that holds B, moved in by the chain's first MOV32I)
/// the same register as `ctx.pool(9)` (the chain's temporaries): `s == t0`, and the chain
/// read the first product back as the multiplier from the second word on - the low word of
/// the wide product computed `ra.lo * (ra.lo * s.lo)` instead of `ra.lo * s.lo`. Every word
/// the native pairing multiplies by `s` must therefore name a destination no chain word
/// writes (the lowering keeps its own temporaries, so `s` sits outside them).
#[test]
fn the_wide_chains_multiplier_is_no_destination_of_the_chain() {
    let result = pascal(&patched_dbl());
    assert!(refusal(&result, "dbl").is_none());
    let got = became(&result, "dbl", 0xd0);
    assert_eq!(got.len(), 9, "MOV32I + the eight chain words: {got:#018x?}");
    let s = field(got[0].1, "Rd");
    let destinations: Vec<u64> = got[1..].iter().map(|(_, word, _)| field(*word, "Rd")).collect();
    assert!(
        !destinations.contains(&s),
        "the chain's multiplier R{s} is also a destination: {destinations:?} - \
         the chain reads the product back as the multiplier"
    );
}

/// The chain fold whose addend rides the destination register (the compiled
/// division/modulo chains' `IMAD.WIDE.U32 Rd, Ra, imm, Rd`): the low product keeps off
/// `dest` and the fold reads product and addend from two registers. The earlier fold
/// computed `IADD dest, dest, dest` after the chain's PSL had overwritten the addend -
/// the GPU probe's `(i * 2654435761) % 1000` answered -38057995632 where the native
/// twin on the same card answers 761, and dbl's every element carried the multiplier
/// where the division result belongs (2026-11-30, dbg.adapted61). The record is the
/// 135 corpus's own dbl word (0x300: `IMAD.WIDE.U32 R4, R7, -0x3e8, R4`, Rd = Rc = 4).
#[test]
fn the_wide_chain_fold_reads_the_addend_the_chain_did_not_overwrite() {
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "dbl").is_none());
    let got = became(&result, "dbl", 0x300);
    assert!(got.len() >= 10, "the chain with its fold: {got:#018x?}");
    let rd = 4u64;
    // the fold is the pair's first word (the last is its IADD.X into dest+1)
    let (fold_off, fold, _) = got[got.len() - 2];
    assert_eq!(decode(fold).name, "IADD", "the fold: {}", describe(fold));
    assert_eq!(field(fold, "Rb"), rd, "the fold's addend is Rd: {}", describe(fold));
    assert_eq!(field(fold, "Rd"), rd, "the fold writes Rd: {}", describe(fold));
    // the product it reads (Ra) is not Rd: the chain kept it off the destination
    let low_prod = field(fold, "Ra");
    assert_ne!(
        low_prod,
        rd,
        "the fold reads its product from Rd itself - the chain overwrote the addend: {}",
        describe(fold)
    );
    // the chain's low word (its PSL) writes that register, and sits before the fold
    let psl = got
        .iter()
        .rev()
        .find(|(_, w, _)| decode(*w).name == "XMAD" && field(*w, "Rd") == low_prod)
        .unwrap_or_else(|| panic!("no chain word writes the product register R{low_prod}: {got:#018x?}"));
    assert!(
        psl.0 < fold_off,
        "the chain's low word lands after the fold that reads it: {got:#018x?}"
    );
}

/// `same_but` for two words whose register fields carry different allocations: names each
/// field with both sides' values (so a register landing in the wrong field still fails -
/// Ra=Rb mismatches are visible) but does not demand them equal.
fn same_but_masked(produced: u64, anchor: u64, named: &[(&str, u64, u64)]) {
    let (a, b) = (decode(produced), decode(anchor));
    assert_eq!(a.name, b.name, "{} against {}", describe(produced), describe(anchor));
    let mut mask = 0u64;
    for &(name, in_produced, in_anchor) in named {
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
    assert_eq!(
        produced & !mask,
        anchor & !mask,
        "the words differ outside the named fields: produced {}, anchor {}",
        describe(produced),
        describe(anchor)
    );
}

/// The unsigned chain's own words, at unit level against wide_uns61 (the role-named form of
/// `asm_tests`'s exact-literal test, through the pure function): every modifier bit the
/// anchors carry must be produced.
#[test]
fn the_unsigned_wide_chain_carries_the_native_modifiers() {
    let words =
        super::pascal::lower_imad_wide(2, 2, 4, 7, false, [9, 8, 5, 6, 10, 0, 0, 0, 0], 255, false, false).unwrap();
    let named = |produced: u64, anchor: u64| {
        [
            ("Rd", field(produced, "Rd"), field(anchor, "Rd")),
            ("Ra", field(produced, "Ra"), field(anchor, "Ra")),
            ("Rb", field(produced, "Rb"), field(anchor, "Rb")),
            ("Rc", field(produced, "Rc"), field(anchor, "Rc")),
        ]
    };
    // wide_uns61's chain words (0x00b8..0x0110), in the lowering's order:
    let anchors = [
        0x5b007f8000870209u64, // t0  (XMAD R9, R2, R8, RZ)
        0x5b007f8000570207,    // tc  (XMAD R7, R2, R5, RZ)
        0x5b007fa800570205,    // m   (XMAD.MRG R5)
        0x5b007f8800870206,    // t1  (XMAD R6, R2, R8.H1)
        0x5b28048000870209,    // CHI (XMAD.CHI R9, R2.H1, R8, R9)
        0x5b207f8800870208,    // t3  (XMAD R8, R2.H1, R8.H1)
        0x5b30039800570202,    // PSL (XMAD.PSL.CBCC R2, R2.H1, R5.H1, R7)
        0x5cc0042000670903,    // IADD3.RS R3, R9, R6, R8
    ];
    for (produced, anchor) in words.iter().zip(anchors.iter()) {
        same_but_masked(*produced, *anchor, &named(*produced, *anchor));
    }
}

// ---- the uniform family (the homes arithmetic) -----------------------------------------------------

/// The uniform move (`UMOV UR4, URZ`, mathk of the 12.9 corpus at 0x1b0): the home register
/// takes the zero through the plain MOV32I. Native anchor: wide_imm61 0x0090
/// `MOV32I R5, 0xdb629599` = 0x010db6295997f005 (the same class and modifiers, the immediate
/// the only difference that matters, quadMask 15 and Pg 7 equal).
#[test]
fn the_uniform_move_lowers_to_the_zero_mov32i() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());
    let produced = became_one(&result, "mathk", 0x1b0);
    assert_eq!(decode(produced).name, "MOV32I", "0x{produced:016x}");
    assert_eq!(field(produced, "uImm"), 0, "the zero");
    assert_eq!(field(produced, "quadMask"), 15);
    same_but(
        produced,
        0x010db6295997f005,
        &[("Rd", field(produced, "Rd"), 5), ("uImm", 0, 0xdb629599)],
    );
    // the produced destination is a register of the pool (not one of the program's own):
    // mathk's own live registers are the ones its other words read - the home here is new.
}

/// The uniform-addressed load (`LDG.E.CONSTANT.SYS R4, [UR6]`, mathk 0x210): the plain
/// sibling rule carries the word and the address slot (field 2, bits [8-15] - the anchor
/// `LDG.E R3, [R2]` = 0xeed4200000070203 names Ra there) is overwritten with the uniform
/// register's home. Native anchor of the same source load: ldgc61 0x0048 `LDG.E.CI R2, [R2]`
/// = 0xeed4a00000070202 (`__ldg`, LoadCacheOp 2 = .CI) - and the produced word now carries
/// it (the interceptor names the .CI for the read-only-cache loads; the plain loads take
/// the no-cache-op default the plain pairings show, the SCO scope having no Maxwell
/// counterpart at all - the raw ride used to land the scope on .CV, a collision).
#[test]
fn the_uniform_load_takes_the_sibling_rule_and_the_home_register() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());
    let produced = became_one(&result, "mathk", 0x210);
    assert_eq!(decode(produced).name, "LDG", "0x{produced:016x}");
    // the size and the enable the memory-size box pins (the DECISIONS-413 ruling):
    assert_eq!(field(produced, "E"), 1);
    assert_eq!(field(produced, "LDInteger"), 4, "the 32-bit load");
    // the address slot: the home of UR6, never R0 (the silent drop the earlier rule made).
    let home = field(produced, "Ra");
    assert_ne!(home, 0, "the address fell to R0");
    assert_ne!(home, 255);
    // against the native anchor: everything but the registers equal, the .CI included.
    same_but_masked(
        produced,
        0xeed4a00000070202,
        &[("Rd", field(produced, "Rd"), 2), ("Ra", home, 2), ("LoadCacheOp", 2, 2)],
    );
    assert_eq!(
        field(produced, "LoadCacheOp"),
        2,
        "the native __ldg pairing's .CI (the raw SCO ride used to read .CV)"
    );
}

/// The uniform home add without a carry (`UIADD3 UR6, UR6, 0x4, URZ`): the plain IADD32I into
/// the home. Native anchor: mathk61 0x0198 `IADD32I R23, R23, 0x1` = 0x1c00000000171717. The
/// corpus's own word at mathk 0x230 carries a carry out (`UIADD3 UR6, UP0, UR6, 0x4, URZ`, the
/// test below); this test reads it as the carry-less form the corpus has no instance of: its
/// UPu set to UPT, and its consumer at 0x260 replaced by the donor record.
#[test]
fn the_uniform_home_add_lowers_to_the_iadd32i() {
    let bytes = patch_kernel(&patched_mathk(), "mathk", &[], &[(0x260, "mov__RI")]);
    let no_carry = with_operand(&bytes, "mathk", 0x230, "UPu", 7);
    let result = pascal(&patched(&bytes, "mathk", &[(0x230, no_carry)]));
    assert!(refusal(&result, "mathk").is_none(), "{:?}", refusal(&result, "mathk"));
    let produced = became_one(&result, "mathk", 0x230);
    assert_eq!(decode(produced).name, "IADD32I", "0x{produced:016x}");
    assert_eq!(field(produced, "writeCC"), 0, "no carry out: the flag stays unwritten");
    assert_eq!(field(produced, "sImm"), 4);
    let home = field(produced, "Rd");
    assert_eq!(field(produced, "Ra"), home, "the home adds to itself");
    same_but(
        produced,
        0x1c00000000171717,
        &[("Rd", home, 23), ("Ra", home, 23), ("sImm", 4, 1)],
    );
}

/// The uniform carry chain is the native pairing. The 12.9 corpus's mathk carries an address
/// arithmetic on the uniform datapath: `UIADD3 UR6, UP0, UR6, 0x4, URZ` (0x230) writes the
/// uniform carry UP0, `UIADD3.X UR7, URZ, UR7, URZ, UP0, !UPT` (0x260) reads it. The native
/// build of the same source (mathk61) pairs `IADD32I R21.CC, R21, 0x4` with `IADD.X R9, RZ,
/// R9` = 0x5c1008000097ff09 (0x02a8), and the translation produces those two shapes in the
/// homes of the uniform registers. What this test replaced (seen to fail before the fix): the
/// producer came out as `IADD32I R12, R12, 0x4` with no carry write - its lowering was outside
/// the carry framework (`carry_role` knew no uniform form) - and the consumer as the IADD3
/// class with its xmode bit, a form no native anchor carries, reading a flag nobody wrote.
#[test]
fn the_uniform_carry_chain_is_the_native_pairing() {
    let result = pascal(&patched_mathk());
    assert!(
        refusal(&result, "mathk").is_none(),
        "the patched mathk refuses: {:?}",
        refusal(&result, "mathk")
    );

    // the native anchors of the pair
    let native_consumer = 0x5c1008000097ff09u64; // mathk61 0x02a8 `IADD.X R9, RZ, R9`
    assert_eq!(decode(native_consumer).name, "IADD", "the mathk61 anchor");
    assert_eq!(field(native_consumer, "xmode"), 1, "it reads the carry");
    assert_eq!(field(native_consumer, "Ra"), 255);
    let native_producer = 0x1c12345678970204u64; // u64cadd61 `IADD32I R4.CC, R2, 0x23456789`
    assert_eq!(decode(native_producer).name, "IADD32I", "the u64cadd61 anchor");
    assert_eq!(
        field(native_producer, "writeCC"),
        1,
        "the IADD32I anchor writes the carry"
    );

    // mathk 0x230: the producer writes the flag. URd = URa = 6 (one home), the immediate 4.
    let produced = became_one(&result, "mathk", 0x230);
    assert_eq!(decode(produced).name, "IADD32I", "0x{produced:016x}");
    assert_eq!(
        field(produced, "writeCC"),
        1,
        "0x{produced:016x}: the uniform carry writes the flag"
    );
    assert_eq!(
        field(produced, "Rd"),
        field(produced, "Ra"),
        "URd = URa: the home adds to itself"
    );
    assert_eq!(field(produced, "sImm"), 4);
    assert_ne!(field(produced, "Rd"), 0);
    same_but(
        produced,
        native_producer,
        &[
            ("Rd", field(produced, "Rd"), 4),
            ("Ra", field(produced, "Ra"), 2),
            ("sImm", 4, 0x23456789),
        ],
    );

    // mathk 0x260: the consumer is the native word's class and carry bit, in UR7's home. The
    // single source rides in Ra, as the plain carry consumers place it (`IADD.X R9, R9, RZ`
    // in the translated 13.5 mathk, bit-identical to the native run on the GTX 1070 since the
    // mathk4 round): the anchor's `IADD.X R9, RZ, R9` with its two addends exchanged.
    let produced = became_one(&result, "mathk", 0x260);
    assert_eq!(
        decode(produced).name,
        "IADD",
        "0x{produced:016x}: the carry consumer is the anchored IADD.X, not the IADD3 class"
    );
    assert_eq!(field(produced, "Rb"), 255, "the other addend is RZ");
    assert_eq!(
        field(produced, "Rd"),
        field(produced, "Ra"),
        "URd = URb: the home adds to itself"
    );
    assert_ne!(field(produced, "Rd"), 0);
    same_but(
        produced,
        native_consumer,
        &[
            ("Rd", field(produced, "Rd"), 9),
            ("Ra", field(produced, "Ra"), 255),
            ("Rb", 255, 9),
        ],
    );

    // mathk 0x2e0 (the mixed form: Rd=11 and Ra=5 plain, URb=4 uniform, Rc=RZ, X=1) no
    // longer produces - see the ignored BUG test below.
}

/// The divergence barriers: the Maxwell SSY, SYNC and the corpus NOP the BMOV clear lowers
/// to, against the native words (warp_sum61: `SSY `(.L_x_0)` = 0xe290000008000000 at 0x0018,
/// `SYNC` = 0xf0f800000007000f at 0x0098, `NOP` = 0x50b0000000070f00 at 0x0148). The SSY's
/// target rides item.target and the finish pass rewrites its sImm (found through the SM61
/// tables' RSImm type), so the test compares the word with the sImm cleared and checks the
/// target landed: the raw field counts words of 4 bytes, as the native's 128 does.
#[test]
fn the_barrier_words_are_the_native_ones() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "warp_sum").is_none());
    let find = |name: &str| {
        sources(CORPUS_129, "warp_sum")
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
            .map(|(k, _)| 16 * k)
            .unwrap_or_else(|| panic!("warp_sum has no {name}"))
    };
    // the SSY: the same base as the native, the target in words of four bytes.
    let ssy_at = find("bssy_");
    let produced = became_one(&result, "warp_sum", ssy_at);
    assert_eq!(decode(produced).name, "SSY", "0x{produced:016x}");
    let native_ssy = 0xe290000008000000u64; // warp_sum61 0x0018
    assert_eq!(
        field(native_ssy, "sImm"),
        128,
        "the native's raw field: 128 words of 4 bytes"
    );
    assert_eq!(
        clear(produced, "sImm"),
        clear(native_ssy, "sImm"),
        "the SSY word without its target"
    );
    assert_ne!(field(produced, "sImm"), 0, "the target landed");

    // the SYNC: the native word itself, unmodified.
    let sync_at = find("bsync_");
    assert_eq!(became_one(&result, "warp_sum", sync_at), 0xf0f800000007000f);

    // the barrier-state clear: the native NOP the pairing emits (the native build of the
    // same source has no BMOV at all - it is only a NOP keeping the instruction count).
    let bmov_at = find("bmov_clear__Rd");
    assert_eq!(became_one(&result, "warp_sum", bmov_at), 0x50b0000000070f00);
    assert_eq!(
        decode(0x50b0000000070f00).name,
        "NOP",
        "the native NOP (warp_sum61 0x0148)"
    );
}

/// The predicate-write LOP3's two native forms (lower_lop_pred). The small immediate
/// without a data destination lowers to the single `LOP.AND.NZ P0, RZ, R7, 0x1f`
/// = 0x3840300001f707ff (the k_basic.sm61 warp_sum word at 0xa8 - the same source
/// instruction as the corpus's `LOP3.LUT P0, RZ, R9, 0x1f, RZ, 0xc0` at warp_sum 0xe0:
/// the lane mask `P0 = (tid & 31) != 0`); the earlier lowering sent every word to LOP32I,
/// which has no predicate destination - the write was dropped and the following
/// `@P0 EXIT` read what the register held (the G1 rerun: warp_sum ALL ZERO). The wide
/// immediate with a data destination lowers to `LOP32I.AND` + `ISETP.NE`: the native
/// mathk61 word at 0x538 (`LOP32I.AND R8, R2, 0x80000000` = 0x0408000000070208) for the
/// AND, and the ISETP.NE anchor `ISETP.NE.AND P1, PT, R4, RZ, PT`
/// = 0x5b6b03800ff7040f (the k_basic.sm61 block_sum word at 0x98) with the registers and
/// the destination swapped in.
#[test]
fn the_predicate_lop3_lowers_to_the_native_predicated_forms() {
    // the single word: the warp_sum lane mask
    let words = super::super::translate::pascal::lower_lop_pred(0, 255, 9, 255, 7, 0, 31, 0xc0, 255)
        .expect("the lane mask lowers");
    assert_eq!(words.len(), 1, "the small form is one word");
    let w = words[0];
    // the native anchor `LOP.AND.NZ P0, RZ, R7, 0x1f` = 0x3840300001f707ff carries its
    // build's own register for the tid (R7); the corpus's is R9 - everything else agrees
    assert_eq!(
        clear(w, "Ra"),
        clear(0x3840300001f707ff, "Ra"),
        "the anchor word, the register aside: 0x{w:016x}"
    );
    assert_eq!(field(w, "Ra"), 9, "the corpus's own tid register");
    assert_eq!(decode(w).name, "Imm_LOP", "nvdisasm's class for the anchor");
    assert_eq!(field(w, "Pd"), 0, "the predicate destination is P0");
    assert_eq!(field(w, "POP"), 3, "the .NZ mode the anchor carries");

    // the two words: the mathk sign bit (P1, R8 = R2 & 0x80000000)
    let words = super::super::translate::pascal::lower_lop_pred(1, 8, 2, 255, 7, 0, 0x8000_0000, 0xc0, 255)
        .expect("the sign-bit form lowers");
    assert_eq!(words.len(), 2, "the wide form is two words");
    assert_eq!(words[0], 0x0408000000070208, "the native mathk61 0x538 AND word");
    // the ISETP.NE: the anchor 0x5b6b03800ff7040f with Ra = R8 and Pd = P1
    assert_eq!(
        words[1], 0x5b6b03800ff7080f,
        "the ISETP.NE anchor with the registers in"
    );
    let d = decode(words[1]);
    assert_eq!(d.name, "ISETP", "nvdisasm's class");
    assert_eq!(field(words[1], "ICmpAll"), 5, "NE");
    assert_eq!(field(words[1], "Pd"), 1, "the destination the source names");
    assert_eq!(field(words[1], "nPd"), 7, "the second write the native words carry");

    // through the translator: warp_sum's LOP3 produces the .NZ word and the kernel keeps
    // translating (the whole path, not the helper alone)
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "warp_sum").is_none());
    let lop_at = sources(CORPUS_135, "warp_sum")
        .iter()
        .position(|d| d.name == "lop3_lut__RuIR_RIR")
        .map(|k| 16 * k)
        .expect("warp_sum has the lane-mask LOP3");
    let produced = became_one(&result, "warp_sum", lop_at);
    assert_eq!(
        clear(produced, "Ra"),
        clear(0x3840300001f707ff, "Ra"),
        "the corpus word becomes the native anchor, the register aside: 0x{produced:016x}"
    );
}

/// The scaled shared accesses ([R7.X4], the s[tid] of every __shared__ array indexed by
/// threadIdx): each lowers to a pair - the SHL by 2 under the word's own guard, then the
/// access on the temp. The Maxwell word has no stride field, and the earlier rule dropped
/// the scaling: the address went in raw and the 32-bit access landed at `t` bytes into
/// the window (the G1 rerun: block_sum's CUDA_ERROR_MISALIGNED_ADDRESS). The shapes are
/// the native build of the same source: `SHL R5, R7, 0x2` = 0x3848000000270705 (the
/// k_basic.sm61 block_sum word at 0xb0) and the accesses on it (`STS [R5], R0` =
/// 0xef5c000000070500 at 0xb8: CInteger 4; `LDS.U.32 R2, [R5]` at 0xf8: the U bit at 44).
#[test]
fn the_scaled_shared_accesses_lower_to_the_shift_and_the_access() {
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "block_sum").is_none());
    let at = |name: &str| {
        sources(CORPUS_135, "block_sum")
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
            .map(|(k, _d)| 16 * k)
            .unwrap_or_else(|| panic!("block_sum has no {name}"))
    };
    // the storing side: STS [R7.X4], R0 at 0xd0 (Pg PT) and STS [R7.X4], R4 at 0x180
    // (@!P1) - both become the SHL and the store, the temp shared where the lives allow
    {
        let (src_at, want_rb, want_pg, want_not, what) = (at("sts__sImmOffset"), 0u64, 7u64, 0u64, "the first store");
        let all = became(&result, "block_sum", src_at);
        assert_eq!(
            all.len(),
            2,
            "{what} became {} words: {:016x?}",
            all.len(),
            all.iter().map(|w| w.1).collect::<Vec<_>>()
        );
        let (shl, sts) = (all[0].1, all[1].1);
        assert_eq!(decode(shl).name, "Imm_SHL", "{what}: the shift first: 0x{shl:016x}");
        assert_eq!((shl >> 20) & 0xfffff, 2, "{what}: the shift is by 2");
        assert_eq!(decode(sts).name, "STS", "{what}: then the store: 0x{sts:016x}");
        assert_eq!(
            field(sts, "CInteger"),
            4,
            "{what}: the 32-bit store the native anchor carries"
        );
        assert_eq!(
            field(sts, "Ra"),
            field(shl, "Rd"),
            "{what}: the store addresses the shift's own temp"
        );
        assert_eq!(field(sts, "Rb"), want_rb, "{what}: the value register the source names");
        assert_eq!(field(sts, "Pg"), want_pg, "{what}: the guard");
        assert_eq!(field(sts, "Pg@not"), want_not, "{what}: the guard's inversion");
    }
    // the loading side: LDS.U R4, [R7.X4] at 0x140 (@!P1) - the shift then the load,
    // the load's size the U.32 of the anchor (LDSInteger 9: the U bit at 44 set)
    let lds_at = at("lds__sImmOffset");
    let all = became(&result, "block_sum", lds_at);
    assert_eq!(all.len(), 2, "the load became {} words", all.len());
    let (shl, lds) = (all[0].1, all[1].1);
    assert_eq!(decode(shl).name, "Imm_SHL", "the shift first: 0x{shl:016x}");
    assert_eq!((shl >> 20) & 0xfffff, 2, "the shift is by 2");
    assert_eq!(decode(lds).name, "LDS", "then the load: 0x{lds:016x}");
    assert_eq!((lds >> 44) & 1, 1, "the load's U bit (LDSInteger 9, the anchor's)");
    assert_eq!(
        field(lds, "Ra"),
        field(shl, "Rd"),
        "the load addresses the shift's own temp"
    );
    assert_eq!(field(lds, "Rd"), 4, "the destination the source names");
    assert_eq!(field(lds, "Pg"), 1, "the @!P1 guard");
}

// ---- the MUFU function selection (BUG) -------------------------------------------------------------

/// The MUFU lowering: the Maxwell MUFU selects the function with the MufuOp field (the
/// description's `MufuOp COS, SIN, EX2, LG2, RCP, RSQ, RCP64H, RSQ64H, SQRT` - 0..8), and
/// mathk of the 12.9 corpus carries three MUFU words (EX2 at 0x970, SQRT at 0x9b0, RCP at
/// 0xb50). `lower_mufu` masks its template base with 0xffffff0000ffff00, which clears bits
/// [32-47] where the op lives, and the base carries none - so every MUFU comes out as op 0
/// (COS). The native anchors (mufu61.cubin, built from mufu.cu under the anchors directory;
/// mathk61 carries the same source's own words): EX2 = 0x5080000000270807 (MufuOp 2), RCP =
/// 0x5080000000470005 (MufuOp 4). No anchor word carries MufuOp 8 (precise sqrtf lowers to
/// a CAL slowpath natively; the description's enum names SQRT = 8). (The bug this test
/// pinned: the old lowering never wrote the op - produced 0x5080000000000707, MufuOp 0 and
/// no Pg, against the native EX2 form 0x5080000000270707 - and the field sits at [20..23],
/// not the [32-38] the first notes guessed.)
#[test]

fn the_mufu_words_carry_the_function_selection_the_native_has() {
    let result = pascal(&patched_mathk());
    assert!(refusal(&result, "mathk").is_none());
    // EX2: the native anchor 0x5080000000270807 (Rd=7, Ra=8) with the corpus's registers -
    // and since the mathk4 round the RRO.EX2 partner rides in front of it (the lone
    // MUFU.EX2 word converted garbage on the GP104; lower_mufu_ex2's comment has the
    // twins' numbers), so the source word becomes two: the RRO self-form with the source
    // in Rb and Rd (k_basic.sm61 mathk 0x6d0 = 0x5c90008000b7000b with R11), then the
    // MUFU word the anchor names.
    let all = became(&result, "mathk", 0x970);
    assert_eq!(
        all.len(),
        2,
        "the EX2 at 0x970 became {} words, not the RRO+MUFU pair: {:016x?}",
        all.len(),
        all.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let (rro, produced) = (all[0].1, all[1].1);
    assert_eq!(decode(rro).name, "RRO", "0x{rro:016x}");
    assert_eq!(field(rro, "RROOp"), 1, "the RRO's function selection is EX2");
    assert_eq!(field(rro, "Rb"), 7, "the source register");
    assert_eq!(field(rro, "Rd"), 7, "the RRO's own Rd holds the source (the self-form)");
    assert_eq!(decode(produced).name, "MUFU", "0x{produced:016x}");
    assert_eq!(field(produced, "Rd"), 7);
    assert_eq!(field(produced, "Ra"), 7, "the source register");
    same_but(produced, 0x5080000000270807, &[("Rd", 7, 7), ("Ra", 7, 8)]);
    // RCP: the native anchor 0x5080000000470005 with the corpus's registers (Rd=6, Ra=6).
    let produced = became_one(&result, "mathk", 0xb50);
    same_but(produced, 0x5080000000470005, &[("Rd", 6, 5), ("Ra", 6, 0)]);
}

/// The mixed carry add after the carry merge: mathk 0x2e0 (`IADD3.X R11, R5, UR4, RZ, P6` -
/// the class `iadd3_x_noimm__RUR_RUR`, whose suffix names Rd and Ra PLAIN, Rb uniform, Rc
/// plain) used to lower to the assembled IADD3.X with the plain registers passed through and
/// URb through its home; the merged carry frame instead looks Ra up in the uniform homes
/// (`ctx.r(d.op_or(OP_RA, 255))` in the `__RUR_RUR` arm), and plain R5 is not a uniform
/// register: the translation refuses with "uniform register UR5 is used in a way that was
/// not foreseen" - and the carry producer at 0x2d0 refuses after it ("the carry predicate P6
/// written at 0x2d0 is read by no carry consumer"). Before the merge the produced word was
/// the IADD3.X of the earlier test (Rd=11, Ra=5, Rb=UR4's home, Rc=255, xmode 1); the native
/// pairing of the plain two-source carry add is the IADD.X (u64add61 `IADD.X R7, R3, R5` =
/// 0x5c10080000570307). Un-ignored, the became_one panics with the refusal.
#[test]
fn the_mixed_carry_add_keeps_lowering_through_the_uniform_home() {
    let result = pascal(&patched_mathk());
    assert!(
        refusal(&result, "mathk").is_none(),
        "the patched mathk refuses: {:?}",
        refusal(&result, "mathk")
    );
    let corpus = &sources(CORPUS_129, "mathk")[0x2e0 / 16];
    assert_eq!(corpus.name, "iadd3_x_noimm__RUR_RUR");
    let produced = became_one(&result, "mathk", 0x2e0);
    // the native two-source IADD.X (u64add61 0x5c10080000570307), not the assembled IADD3
    assert_eq!(decode(produced).name, "IADD", "0x{produced:016x}");
    assert_eq!(field(produced, "xmode"), 1);
    assert_eq!(field(produced, "Rd"), 11, "the plain destination passes through");
    assert_eq!(field(produced, "Ra"), 5, "the plain source passes through");
    // the two-source IADD has no Rc field: the third operand was RZ in the source
    let home = field(produced, "Rb");
    assert_ne!(home, 0, "the uniform register fell to R0");
    assert_ne!(home, 255);
}

// ---- the immediate arithmetic round (hmul2, the float/double immediates, the selects,
// ---- the slowpath call and return) ---------------------------------------------------------

/// The corpus words translate, and their words are the native anchors': half_dot's HMUL2
/// against the native `__hmul` build (float_imm61 0x0128), the immediates against the
/// native sm_61 words the same source operations produce. Every corpus kernel of the CUDA
/// 13 build but dbl now translates (the two documented-refusal tests in tests.rs pin dbl's
/// remaining LEA); these pin the words.
#[test]
fn the_immediate_arithmetic_kernels_translate_and_carry_the_native_words() {
    let result = pascal(CORPUS_135);
    for kernel in ["half_dot", "mathk"] {
        assert!(
            refusal(&result, kernel).is_none(),
            "{kernel} refuses: {:?}",
            refusal(&result, kernel)
        );
    }

    // half_dot 0x120: `HMUL2.F32 R6, R2.H0_H0, R5.H0_H0` - the hmul2__RR -> hmul2__v2 rule.
    // The anchor is the native __hmul build's own word (float_imm61 0x0128):
    // `HMUL2.F32 R10, R8.H0_H0, R10.H0_H0` = 0x5d0b000020a7080a.
    let out = became_one(&result, "half_dot", 0x120);
    let anchor = 0x5d0b000020a7080a;
    assert_eq!(decode(anchor).name, "hmul2__v2", "the float_imm61 anchor");
    assert_eq!(field(anchor, "ofmt"), 1, "the anchor's .F32 output format");
    assert_eq!(field(anchor, "iswz_Ra_mod"), 2, "the anchor's H0_H0 swizzle");
    same_but(out, anchor, &[("Rd", 6, 10), ("Ra", 2, 8), ("Rb", 5, 10)]);

    // mathk 0xc0: `FMUL R6, R2.reuse, 0.63661974668502807617` - the float's low 12 bits
    // are not zero, so the pairing takes FMUL32I: the native mul_imm61 word
    // `FMUL32I R6, R2, 0.63661974668502807617` = 0x1e03f22f98370206, byte for byte.
    let out = became_one(&result, "mathk", 0xc0);
    assert_eq!(decode(out).name, "FMUL32I", "0x{out:016x}");
    assert_eq!(out, 0x1e03f22f98370206, "the mul_imm61 anchor, same registers");

    // mathk 0x930: `FMUL.FTZ R9, R9, 0.5` - aligned, FTZ: Imm_FMUL, the fmz swap (the
    // Turing FTZ 2 reads Maxwell FMZ 1). Anchor: mathk61 0x0758
    // `FMUL.FTZ R6, R6, 0.5` = 0x3868103f00070606.
    let out = became_one(&result, "mathk", 0x930);
    let anchor = 0x3868103f00070606;
    assert_eq!(decode(anchor).name, "Imm_FMUL", "the mathk61 anchor");
    assert_eq!(field(anchor, "uImm") >> 19, 0, "the anchor's sign bit clear (0.5)");
    assert_eq!(field(anchor, "FMZ"), 1, "the anchor's FTZ");
    same_but(out, anchor, &[("Rd", 9, 6), ("Ra", 9, 6)]);

    // mathk 0x8c0: `@P0 FFMA R6, R6, -1, RZ` - aligned immediate, register third: Imm_FFMA.
    // Anchor: mathk61 0x0728 `@P0 FFMA R5, R5, -1, RZ` = 0x33807fbf80000505.
    let out = became_one(&result, "mathk", 0x8c0);
    let anchor = 0x33807fbf80000505;
    assert_eq!(decode(anchor).name, "Imm_FFMA", "the mathk61 anchor");
    same_but(out, anchor, &[("Rd", 6, 5), ("Ra", 6, 5), ("Pg", 0, 0)]);

    // mathk 0xad0: `FFMA R5, R4, 1.1920928955078125e-07, RZ` - aligned: Imm_FFMA. Anchor:
    // mathk61 0x0870 `FFMA R6, R5, 1.1920928955078125e-07, RZ` = 0x32807fb400070506.
    let out = became_one(&result, "mathk", 0xad0);
    let anchor = 0x32807fb400070506;
    same_but(out, anchor, &[("Rd", 5, 6), ("Ra", 4, 5)]);

    // mathk 0x100: `FFMA R8, R7, -1.5707962512969970703, R2` - the immediate's low 12 bits
    // are not zero, so the pairing takes MOV32I (the float's own bits) + the register FFMA.
    let words = became(&result, "mathk", 0x100);
    assert_eq!(
        words.len(),
        2,
        "the two-word pairing: {:016x?}",
        words.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let (mov, ffma) = (words[0].1, words[1].1);
    assert_eq!(decode(mov).name, "MOV32I", "0x{mov:016x}");
    assert_eq!(
        field(mov, "uImm"),
        3217625050,
        "the float's own bits (the corpus immediate -1.5707962513)"
    );
    assert_eq!(decode(ffma).name, "FFMA", "0x{ffma:016x}");
    assert_eq!(field(ffma, "Ra"), 7, "the first source");
    assert_eq!(field(ffma, "Rd"), 8, "the destination");
    assert_eq!(field(ffma, "Rc"), 2, "the register third source");
    let temp = field(ffma, "Rb");
    assert_eq!(field(mov, "Rd"), temp, "the MOV32I writes the register the FFMA reads");
}

/// dbl of the CUDA 13 corpus with the sign-extending LEA pair (0x2e0 writes the carry
/// predicate 0x2f0 reads - both go: a lone producer refuses, its carry read by no one)
/// replaced by translating donors: the kernel's words reach the output only through a
/// driver like this - a refused kernel's code is a trap.
fn patched_dbl135() -> Vec<u8> {
    patch_kernel(
        CORPUS_135,
        "dbl",
        &["lea_hi_noimm__RRR_RRR", "lea_hi_noimm_sx32_x__RRR_RRR"],
        &[],
    )
}

#[test]
fn the_double_immediates_match_the_native_doubles() {
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "half_dot").is_none());
    // dbl translates whole since the sx32 round (its sign-extending LEA lowers to the
    // native SHR + IADD.X pairing); the driver donors below still produce the words.
    assert!(refusal(&result, "dbl").is_none(), "{:?}", refusal(&result, "dbl"));
    let result = pascal(&patched_dbl135());
    assert!(refusal(&result, "dbl").is_none(), "{:?}", refusal(&result, "dbl"));

    // dbl 0x3e0: `ISETP.GE.U32.AND P0, PT, R6, 0x7fefffff, PT` - the immediate wider than
    // the Maxwell Imm_ISETP's 20 bits takes the register form: the MOV32I of the value,
    // then the ISETP whose register B reads it (the native anchor `ISETP.GE.AND P1, PT,
    // R7, R4, PT` = 0x5b6d03800047070f).
    let words = became(&result, "dbl", 0x3e0);
    assert_eq!(words.len(), 2, "MOV32I + ISETP");
    let (mov, isetp) = (words[0].1, words[1].1);
    assert_eq!(decode(mov).name, "MOV32I");
    assert_eq!(field(mov, "uImm"), 2146435071, "0x7fefffff, the compare's own value");
    assert_eq!(decode(isetp).name, "ISETP", "0x{isetp:016x}");
    let anchor = 0x5b6d03800047070f;
    assert_eq!(decode(anchor).name, "ISETP", "the k_basic.sm61 anchor");
    assert_eq!(field(anchor, "ICmpAll"), 6, "the anchor's GE");
    assert_eq!(field(anchor, "Integer32"), 1, "the anchor's signed form");
    same_but(
        isetp,
        anchor,
        &[
            ("Pd", 0, 1),
            ("Ra", 6, 7),
            ("Rb", field(mov, "Rd"), 4),
            ("Integer32", 0, 1),
            ("ICmpAll", 6, 6),
        ],
    );

    // dbl 0xc0: `DFMA R4, R2, R2, 1` - the product Ra*Rb with the immediate in the
    // ADDEND. The Maxwell Imm_DFMA's product is Ra*imm (the encoding-form anchor
    // dfma_probe61 `DFMA R4, R2, 1, R4` = 0x3670023ff0070204: a word of the shape
    // fma(R2, 1.0, R4), whose own expression has the immediate in the MULTIPLICAND -
    // the round that read it pinned the operands swapped and dbl's whole division
    // computed 2*R2; the mathk3 tree's GPU round answered NaN everywhere). The
    // immediate assembles in a register pair and the register DFMA carries the product
    // (the word-level assertions live in the_immediate_addend_multiply_add_keeps_its_operands).
    let words = became(&result, "dbl", 0xc0);
    assert_eq!(words.len(), 3, "MOV32I pair + register DFMA");
    let anchor = 0x3670023ff0070204;
    assert_eq!(decode(anchor).name, "Imm_DFMA", "the dfma_probe61 encoding-form anchor");
    assert_eq!(field(anchor, "uImm"), 0x3ff00, "the double 1.0's top 20");
    assert_eq!(field(anchor, "Rc"), 4, "the probe's own expression: fma(R2, 1.0, R4)");

    // dbl 0x100: `DFMA R8, -R4, R6, 1` - the same shape with the negate riding the
    // register DFMA's nAB function bit [48], the position the native negated DFMA word
    // carries (dbl61 0x00d0 `DFMA R10, R6, -R8, c[0x2][0x0]` = 0x537104080007060a:
    // PSignFFMA = 1).
    let words = became(&result, "dbl", 0x100);
    assert_eq!(words.len(), 3);
    let w = words[2].1;
    assert_eq!(decode(w).name, "DFMA", "0x{w:016x}");
    assert_eq!(field(w, "Ra"), 4, "the negated first source");
    assert_eq!(field(w, "Rb"), 6, "the register second source in the product");
    assert_eq!(
        (w >> 48) & 1,
        1,
        "the nAB function bit the native negated DFMA word carries (dbl61 0x00d0 = 0x537104080007060a: bit 48 set)"
    );
}

/// The selects and the slowpath call/return of mathk: the register SEL anchor
/// (k_basic.sm61 0x0258 `SEL R7, R7, R5, P0` = 0x5ca0000000570707), the LOP32I sign flip
/// (k_basic.sm61 0x0250 `LOP32I.XOR RZ.CC, R5, 0x20c49ba5`'s class), the CAL
/// (k_basic.sm61 0x0738) and the registerless RET (k_basic.sm61 0x0758
/// `RET` = 0xe32000000007000f).
#[test]
fn the_selects_call_and_ret_are_the_native_shapes() {
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "mathk").is_none());

    // mathk 0x670: `FSEL R8, R4, -R4, !P0` - the negate becomes the sign-bit XOR
    // (LOP32I, the truth table of the XOR), the select the register form under !P0.
    let words = became(&result, "mathk", 0x670);
    assert_eq!(words.len(), 2, "LOP32I + SEL");
    let (lop, sel) = (words[0].1, words[1].1);
    assert_eq!(decode(lop).name, "LOP32I", "0x{lop:016x}");
    assert_eq!(field(lop, "uImm"), 0x80000000, "the sign bit");
    assert_eq!(field(lop, "Ra"), 4, "the negated source");
    let temp = field(lop, "Rd");
    assert_eq!(decode(sel).name, "SEL", "0x{sel:016x}");
    let anchor = 0x5ca0000000570707;
    assert_eq!(decode(anchor).name, "SEL", "the k_basic.sm61 anchor");
    assert_eq!(field(anchor, "Pa"), 0, "the anchor's selected predicate");
    // the inverted selection went out as the swapped form (the anchor's own shape: no
    // native sm_61 SEL word carries the predicate inversion): !P0 ? Ra : temp is
    // P0 ? temp : Ra.
    same_but(
        sel,
        anchor,
        &[("Rd", 8, 7), ("Ra", temp, 7), ("Rb", 4, 5), ("Pa", 0, 0)],
    );

    // mathk 0xd10: `SEL R6, RZ, 0x83000000, P0` - the constant wider than the Maxwell
    // immediate: MOV32I + the register SEL.
    let words = became(&result, "mathk", 0xd10);
    assert_eq!(words.len(), 2, "MOV32I + SEL");
    let (mov, sel) = (words[0].1, words[1].1);
    assert_eq!(decode(mov).name, "MOV32I");
    assert_eq!(field(mov, "uImm") as u32, 0x83000000, "the constant's own bits");
    assert_eq!(decode(sel).name, "SEL");
    assert_eq!(field(sel, "Rd"), 6);
    assert_eq!(field(sel, "Ra"), 255, "the RZ source");
    let temp = field(sel, "Rb");
    assert_eq!(field(mov, "Rd"), temp);
    assert_eq!(field(sel, "Pa"), 0, "P0");
    assert_eq!(field(sel, "Pa@not"), 0, "no inversion");

    // mathk 0x8f0: the slowpath call - the Maxwell CAL, the finish pass's own relocation
    // writing the offset (the anchor `CAL `(...)`` = 0xe260000037800040: INC 1, no guard).
    let out = became_one(&result, "mathk", 0x8f0);
    assert_eq!(decode(out).name, "CAL", "0x{out:016x}");
    const CAL_SIMM: u64 = 0x00ff_ffff_f000; // the offset field [20..43]; the INC bit below it
    assert_eq!(
        out & !CAL_SIMM,
        0xe260000037800040 & !CAL_SIMM,
        "every bit outside the relocated offset is the native anchor's (INC 1, no guard bits)"
    );

    // mathk 0xfd0: the return - the registerless RET, the native anchor word itself.
    let out = became_one(&result, "mathk", 0xfd0);
    assert_eq!(out, 0xe32000000007000f, "the k_basic.sm61 `RET` word");
}

/// The FTZ register multiply of mathk with an absolute first source (`FMUL.FTZ R5, |R2|,
/// R9`): the FADD of the absolute value is the native pairing's own fabsf shape (mathk61
/// 0x0698 `FADD R4, |R2|, -RZ` = 0x5c5860000ff70204), the multiply the FTZ register form
/// (mathk61 0x0750 `FMUL.FTZ R7, R6, R4` = 0x5c68100000470607).
#[test]
fn the_ftz_absolute_fmul_takes_the_fadd_and_fmul() {
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "mathk").is_none());
    let words = became(&result, "mathk", 0x920);
    assert_eq!(words.len(), 2, "FADD (the absolute) + FMUL.FTZ");
    let (fadd, fmul) = (words[0].1, words[1].1);
    let fadd_anchor = 0x5c5860000ff70204;
    assert_eq!(decode(fadd_anchor).name, "FADD", "the mathk61 absolute anchor");
    assert_eq!(field(fadd_anchor, "Ra@absolute"), 1);
    assert_eq!(field(fadd_anchor, "Rb@negate"), 1, "the -RZ addend");
    let temp = field(fadd, "Rd");
    same_but(fadd, fadd_anchor, &[("Rd", temp, 4), ("Ra", 2, 2), ("Rb", 255, 255)]);
    let fmul_anchor = 0x5c68100000470607;
    assert_eq!(decode(fmul_anchor).name, "FMUL", "the mathk61 FTZ anchor");
    assert_eq!(field(fmul_anchor, "FMZ"), 1);
    same_but(fmul, fmul_anchor, &[("Rd", 5, 7), ("Ra", temp, 6), ("Rb", 9, 4)]);
}

/// The constant index multiply lowers the way the native pairing does. The corpus's
/// `MOV R5, 0x4` (saxpy 0x60, an unconditional immediate move) feeds two
/// `IMAD.WIDE R?, R4, R5, c[0x0][0x1??]` words (0x70/0x80): with the multiplier's value a
/// known power of two, the native sm_61 builds of the same indexing run two shift words -
/// the low word `SHL i, k` and the high word `SHR i, 32-k`, arithmetic for the signed fmt
/// (widx461, built from `(long)i * 4` and `(long long)i * 4`: widx4s 0x68/0x70
/// `SHL R2, R0, 0x2` = 0x3848000000270002 and `SHR R3, R0, 0x1e` = 0x3829000001e70003,
/// widx4 0x0090 `SHR R0, R4, 0x1e` = 0x3829000001e70400; unsigned `SHR.U32 R3, R0, 0x1e`
/// = 0x3828000001e70003, the IsSigned bit clear; a non-power-of-two constant keeps the
/// full chain - widx3). The lowering used to run the whole 32x32 chain here, whose sign
/// word shifts by 31 - the difftab's SUSPICIOUS 31/30 against the native's high word in
/// saxpy, block_sum and warp_sum alike. The high word of (i*4) is i >> 30 for every i,
/// which the GPU runs below 2^30 cannot see.
#[test]
fn the_constant_wide_multiply_lowers_to_the_native_shift_pair() {
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "saxpy").is_none());
    for (at, dest, hi_dest, fold_lo, fold_hi) in [
        (0x70usize, 2u64, 3u64, 82u64, 83u64), // x: c[0x148], c[0x14c]
        (0x80, 4, 5, 84, 85),                  // y: c[0x150], c[0x154]
    ] {
        let got = became(&result, "saxpy", at);
        assert_eq!(
            got.len(),
            4,
            "SHR + SHL + the two pointer fold words at 0x{at:x}: {got:#018x?}"
        );
        // SHR runs before SHL so lo_dest == Ra (saxpy 0x80: dest=4, Ra=4) does not clobber Ra.
        // widx4s 0x70 `SHR R3, R0, 0x1e` = 0x3829000001e70003 - 30, the arithmetic bit set.
        assert_eq!(
            got[0].1,
            0x3829000001e70000 | hi_dest | (4 << 8) | (7 << 16),
            "the high word is SHR dest+1, Ra, 0x1e (arithmetic): 0x{:016x}",
            got[0].1
        );
        // widx4s 0x68 `SHL R2, R0, 0x2` = 0x3848000000270002 with this word's registers.
        assert_eq!(
            got[1].1,
            0x3848000000000000 | dest | (4 << 8) | (7 << 16) | (2 << 20),
            "the low word is SHL dest, Ra, 0x2: 0x{:016x}",
            got[1].1
        );
        // the pointer folds, the same words the chain path emitted (u64add61 shapes)
        assert_eq!((got[2].1 >> 20) & 0x7ffff, fold_lo, "the fold's bank word");
        assert_eq!((got[3].1 >> 20) & 0x7ffff, fold_hi, "the second fold's bank word");
    }
    // block_sum's move and wide run under the very guard `@!P0` (0x60/0x70): the fold
    // takes the guarded move (the same guard as its consumer - wherever the wide runs the
    // move has run, and nothing sits between them), the words carry the guard.
    assert!(refusal(&result, "block_sum").is_none());
    let got = became(&result, "block_sum", 0x70);
    assert_eq!(got.len(), 4, "the guarded wide's shift pair and folds: {got:#018x?}");
    assert_eq!(
        got[0].1, 0x3829000001e80203,
        "SHR R3, R2, 0x1e under @!P0 runs first so R2 is intact"
    );
    assert_eq!(
        got[1].1, 0x3848000000280202,
        "SHL R2, R2, 0x2 under @!P0 runs second (Pg 0, the inversion kept)"
    );
    // warp_sum and histo lower the same shape (each one wide through a MOV R?, 0x4).
    for kernel in ["warp_sum", "histo"] {
        assert!(refusal(&result, kernel).is_none(), "{kernel} refuses");
    }
    let got = became(&result, "histo", 0x70);
    assert_eq!(
        got.len(),
        4,
        "histo's wide is the shift pair and folds too: {got:#018x?}"
    );
    assert_eq!(got[0].1, 0x3829000001e70203, "SHR R3, R2, 0x1e (the high word)");
    assert_eq!(got[1].1, 0x3848000000270202, "SHL R2, R2, 0x2 (the low word)");
    // The pair's own semantics at and beyond 2^30, where the GPU runs' small n says
    // nothing: hi32(i * 4) = i >>a 30 for every i, the words above compute exactly that.
    for i in [
        0x3fffffffu32,
        0x40000000,
        0x40000001,
        0x7ffffffe,
        0x7fffffff,
        0x80000000,
        0xfffffffe,
        0xffffffff,
    ] {
        let lo = i.wrapping_shl(2);
        let hi = ((i as i32) >> 30) as u32;
        let prod = (i as i32 as i64).wrapping_mul(4) as u64;
        assert_eq!(
            (u64::from(hi) << 32) | u64::from(lo),
            prod,
            "the shift pair's 64-bit value at i = 0x{i:08x}"
        );
    }
    // The tracker itself: saxpy's value from both wides, and the refusals - the wide's
    // own destination pair is no constant, and warp_sum's wide reads its move directly.
    let src = sources(CORPUS_135, "saxpy");
    assert_eq!(src[6].name, "mov__RI");
    assert_eq!(super::pascal::const_value_of(&src, 7, 5, 7, 0, None), Some(4));
    assert_eq!(super::pascal::const_value_of(&src, 8, 5, 7, 0, None), Some(4));
    assert_eq!(
        super::pascal::const_value_of(&src, 7, 2, 7, 0, None),
        None,
        "R2 is the wide's own dest"
    );
    let bs = sources(CORPUS_135, "block_sum");
    assert_eq!(bs[6].name, "mov__RI");
    assert_eq!(
        super::pascal::const_value_of(&bs, 7, 3, 0, 1, None),
        Some(4),
        "the guarded move passes under the identical guard"
    );
    assert_eq!(
        super::pascal::const_value_of(&bs, 7, 3, 7, 0, None),
        None,
        "a consumer under another guard reads no constant of a guarded move"
    );
}
/// The F2I destination: the Maxwell class carries the destination width at [8..9] and its
/// signedness at bit 12, and its own steps name neither (the class shows the union only as
/// a default), so the rule's fixed carried neither and the Turing dstfmt dropped - every
/// produced F2I went out with destination 0, signed 0 (byte1 0x08 against the anchor's
/// 0x1a). The GPU round answered for mathk 715 with NaNs besides: the wrong-format results
/// routed execution into words the driver's hardware refuses. The native twin: mathk61
/// `F2I.S32.F32 R6, R6` = 0x5cb0000000671a06 against the corpus's f2i__Rb_32b
/// (`F2I.NTZ R9, R6`, DSTFMT S32) at 0xe0.
#[test]
fn the_f2i_carries_the_destination_format_the_anchor_names() {
    let result = pascal(CORPUS_135);
    let words = became(&result, "mathk", 0xe0);
    assert_eq!(words.len(), 1, "one word out of the conversion");
    let w = words[0].1;
    let anchor = 0x5cb0000000671a06u64;
    assert_eq!(decode(anchor).name, "F2I", "the mathk61 anchor: F2I.S32.F32 R6, R6");
    assert_eq!(decode(w).name, "F2I", "the produced conversion");
    // the operands move as before (the corpus converts R6 into R9; the anchor R6 into R6);
    // everything unnamed - the format bits at [8..12] among them - must equal the anchor.
    same_but(w, anchor, &[("Rd", 9, 6)]);
    // the second corpus instance (0xc90, R4 into R9) carries the same format
    let words = became(&result, "mathk", 0xc90);
    assert_eq!(words.len(), 1);
    same_but(words[0].1, anchor, &[("Rd", 9, 6), ("Rb", 4, 6)]);
    // the negative control: a non-S32 destination refuses - the anchor for it exists on
    // the Maxwell side (float_imm61 `F2I.U32.F32.TRUNC` = 0x5cb0018000270a08, signedness
    // 0) but no rule form here is verified against a corpus word, so the rule pins the
    // S32 and lets the rest refuse (refuse rather than a guessed conv). The dstfmt field's
    // bits are 72, 75 and 76; flipping bit 76 turns S32 into S8.
    let rec = records(CORPUS_135, "mathk")[0xe0 / 16];
    let flipped = rec ^ (1u128 << 76);
    let refused = pascal(&patched(CORPUS_135, "mathk", &[(0xe0, flipped)]));
    assert!(
        refusal(&refused, "mathk").is_some(),
        "an F2I of another destination format than the S32 the rule pins must refuse"
    );
}

/// The FSETP predicate frame: the comparison's destination Pu rides to the Maxwell Pd, the
/// second write Pv (PT on every corpus word) to nPd, and the boolean op's operand read Pp
/// to Pa with its inversion bit Pp@not to Pa@not. The greedy fit before put Pp (PT, 7)
/// into the Maxwell Pd and the real destination into Pa: every produced FSETP wrote its
/// comparison to PT - discarded - and every branch read what the register held (the GPU
/// round: mathk answered NaN for every element). The native twin: mathk61 0x0f8
/// `FSETP.NEU.AND P0, PT, |R2|, +INF, PT` = 0x36bd03ff80070287 (Pd 0, nPd 7, Pg 7, Pa 7,
/// Pa@not 0, Ra 2) against the corpus's fsetp__RIR_RIR at 0x140 (`FSETP.NEU.AND P0, PT,
/// |R2|, 105615, PT`).
#[test]
fn the_fsetp_predicate_frame_matches_the_native_anchors() {
    let result = pascal(CORPUS_135);
    // the immediate form: P0 destination, |R2| register source, PT boolean operand, PT guard
    let words = became(&result, "mathk", 0x140);
    assert_eq!(words.len(), 1, "one word out of the compare");
    let w = words[0].1;
    let anchor = 0x36bd03ff80070287u64;
    assert_eq!(decode(anchor).name, "Imm_FSETP", "the mathk61 anchor");
    assert_eq!(decode(w).name, "Imm_FSETP", "the produced compare");
    // the payloads differ (the corpus compares against 105615, the anchor against +INF);
    // the frame fields - Pd, nPd, Pg, Pa, Pa@not - and the compare operator must match.
    same_but(
        w,
        anchor,
        &[
            ("Pd", 0, 0),
            ("nPd", 7, 7),
            ("Pg", 7, 7),
            ("Pa", 7, 7),
            ("Pa@not", 0, 0),
            ("Ra", 2, 2),
            ("uImm", field(w, "uImm"), field(anchor, "uImm")),
        ],
    );
    // the register form with a real boolean operand and its inversion: fsetp__RRR_RRR at
    // 0xa10 (`FSETP.EQ.OR P0, PT, R5, RZ, !P0`: Pu 0, Pv 7, Pp 0, Pp@not 1)
    let words = became(&result, "mathk", 0xa10);
    assert_eq!(words.len(), 1);
    let w = words[0].1;
    assert_eq!(decode(w).name, "FSETP");
    assert_eq!(field(w, "Pd"), 0, "the comparison's destination (Pu)");
    assert_eq!(field(w, "Pa"), 0, "the boolean op's operand (Pp)");
    assert_eq!(field(w, "Pa@not"), 1, "its inversion (Pp@not)");
    assert_eq!(field(w, "nPd"), 7, "the second write (Pv, PT)");
    assert_eq!(field(w, "Pg"), 7, "the guard (PT)");
    assert_eq!(field(w, "Test"), 2, "the compare EQ");
    assert_eq!(field(w, "bopopt"), 1, "the boolean op OR");
}

/// The source modifiers of the register FFMA - the fields the pre-computed rule moves
/// nowhere: the two product negates fold into the one Maxwell PSignFFMA bit by XOR (the
/// ffma_sign261 twins: `(-x)*y + z` sets it 0x5981048000670004, `(-x)*(-y) + z` leaves the
/// plain product 0x5980038000670007), an absolute source goes through the FADD `|x|, -RZ`
/// copy the native fabsf pairing uses (no Maxwell FFMA field carries an absolute), and a
/// negated absolute addend folds its negate into that copy. Until this round the rule
/// produced the plain FFMA of the same registers: mathk's `FFMA R4, -R5, R5, |R2|` computed
/// +R5*R5 + R2 where -(R5*R5) + |R2| was meant (the expf of -x*x taking +x*x, the NaN
/// payload the GPU rounds read).
#[test]
fn the_ffma_source_modifiers_reach_the_psignffma_and_the_abs_copies() {
    let result = pascal(CORPUS_135);
    // mathk 0xb50: `FFMA R10, R6, -R9, R10` - one product negate, no copy needed
    let words = became(&result, "mathk", 0xb50);
    assert_eq!(
        words.len(),
        1,
        "the negated product needs no copy: {:016x?}",
        words.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let w = words[0].1;
    assert_eq!(decode(w).name, "FFMA", "{}", describe(w));
    assert_eq!(field(w, "Ra@negate"), 1, "the product negate bit: {}", describe(w));
    same_but(
        w,
        0x5981048000670004,
        &[("Rd", 10, 4), ("Ra", 6, 0), ("Rb", 9, 6), ("Rc", 10, 9)],
    );
    // mathk 0x940: `FFMA R4, -R5, R5, |R2|` - the negate beside the addend copy; the twin's
    // `(-|x|)*y + z` = FADD R16, |R0|, -RZ = 0x5c5860000ff70010 then
    // FFMA R13, R6, -R16, R11 = 0x598105800107060d
    let words = became(&result, "mathk", 0x940);
    assert_eq!(
        words.len(),
        2,
        "the absolute addend takes the FADD copy: {:016x?}",
        words.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let temp = field(words[0].1, "Rd");
    same_but(words[0].1, 0x5c5860000ff70010, &[("Rd", temp, 16), ("Ra", 2, 0)]);
    let w = words[1].1;
    same_but(
        w,
        0x598105800107060d,
        &[("Rd", 4, 13), ("Ra", 5, 6), ("Rb", 5, 16), ("Rc", temp, 11)],
    );
    assert_eq!(
        field(w, "Ra@negate"),
        1,
        "the product negate beside the copy: {}",
        describe(w)
    );
    assert_eq!(field(w, "Rc@negate"), 0, "the addend is absolute, not negated");
    // the both-negates control: the XOR, not the OR - with Ra@negate added to 0xb50 the
    // product is plain (the twin's `(-x)*(-y) + z` = FFMA R7, R0, R6, R7 0x5980038000670007)
    let record = records(CORPUS_135, "mathk")[0xb50 / 16];
    let both = record | (1u128 << 72);
    let words = became(&pascal(&patched(CORPUS_135, "mathk", &[(0xb50, both)])), "mathk", 0xb50);
    assert_eq!(words.len(), 1);
    assert_eq!(
        field(words[0].1, "Ra@negate"),
        0,
        "both negates: the product negated twice is plain: {}",
        describe(words[0].1)
    );
    // the negated absolute addend: its negate folds into the copy -|x| (the twin's
    // FADD R17, -|R9|, -RZ = 0x5c5960000ff70911) and the FFMA reads the copy plain
    let record = records(CORPUS_135, "mathk")[0x940 / 16];
    let neg_abs = record | (1u128 << 75);
    let words = became(
        &pascal(&patched(CORPUS_135, "mathk", &[(0x940, neg_abs)])),
        "mathk",
        0x940,
    );
    assert_eq!(words.len(), 2, "still one copy");
    let temp = field(words[0].1, "Rd");
    same_but(words[0].1, 0x5c5960000ff70911, &[("Rd", temp, 17), ("Ra", 2, 9)]);
    // the FFMA: the -R5 product negate stays in PSignFFMA (no twin holds this hybrid -
    // the product negate of one source beside the negated absolute copy of the addend -
    // so the fields carry the assertion), the addend negate spent in the copy
    let w = words[1].1;
    assert_eq!(decode(w).name, "FFMA", "{}", describe(w));
    assert_eq!(field(w, "Ra@negate"), 1, "the -R5 product negate: {}", describe(w));
    assert_eq!(
        field(w, "Rc@negate"),
        0,
        "the addend negate is spent in the copy: {}",
        describe(w)
    );
    assert_eq!(field(w, "Rd"), 4);
    assert_eq!(field(w, "Ra"), 5);
    assert_eq!(field(w, "Rb"), 5);
    assert_eq!(field(w, "Rc"), temp, "the FFMA reads the copy");
    assert_eq!(field(w, "Pg"), 7);
    // the fmz: the Turing FTZ reads FMZ 1 on the Maxwell side (the ffma_ftz61 twin carries
    // it beside the product negate: FFMA.FTZ R11, R4, -R6, R9 = 0x59a104800067040b)
    let record = records(CORPUS_135, "mathk")[0xb50 / 16];
    let ftz = record | (1u128 << 80);
    let words = became(&pascal(&patched(CORPUS_135, "mathk", &[(0xb50, ftz)])), "mathk", 0xb50);
    assert_eq!(words.len(), 1);
    assert_eq!(field(words[0].1, "FMZ"), 1, "FTZ: {}", describe(words[0].1));
    assert_eq!(
        field(words[0].1, "Ra@negate"),
        1,
        "the FMZ rides beside the product negate"
    );
    // INVALID3 refuses: the Turing word with both fmz bits is no sm_75 word at all (the
    // decode refuses it before the lowering would), and the lowering itself refuses a
    // value 3 should one ever reach it
    let invalid = record | (1u128 << 76) | (1u128 << 80);
    let refused = pascal(&patched(CORPUS_135, "mathk", &[(0xb50, invalid)]));
    assert!(refusal(&refused, "mathk").is_some(), "the fmz INVALID3 must refuse");
}

/// The float compare with an immediate the Maxwell 20-bit form cannot carry: the Imm_FSETP
/// immediate is the float's bits 12..31, so mathk's sinf range check `FSETP.GE.AND P0, PT,
/// |R2|, 105615` (0x47ce4780, bits 0..11 = 0x780) came out comparing 105600.0 - silently, a
/// different threshold. The fix moves the constant into a register (MOV32I, the corpus's own
/// constant-move form, native mathk61 0x930) and translates the compare as the register
/// sibling (`FSETP.GE.AND P0, PT, |R2|, Rtemp`): the predicate fields sit at the same bits in
/// the two source classes, the rule of fsetp__RRR_RRR moves them (the emitsc round's anchored
/// frame). The exact constants (+INF, 1, -1, 152) stay on the rule path, word for word.
#[test]
fn the_fsetp_immediate_the_twenty_bit_form_cannot_carry_goes_through_a_register() {
    let result = pascal(CORPUS_135);
    // mathk 0xd0: `FSETP.GE.AND P0, PT, |R2|, 105615` - the constant 105615.0 =
    // 0x47ce4780, whose bits 0..11 (0x780) the 20-bit immediate form drops
    let words = became(&result, "mathk", 0xd0);
    assert_eq!(
        words.len(),
        2,
        "the inexact compare is MOV32I + register FSETP: {:016x?}",
        words.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let temp = field(words[0].1, "Rd");
    assert_eq!(decode(words[0].1).name, "MOV32I", "{}", describe(words[0].1));
    assert_eq!(
        field(words[0].1, "uImm"),
        0x47ce4780,
        "the float whole: {}",
        describe(words[0].1)
    );
    let w = words[1].1;
    assert_eq!(decode(w).name, "FSETP", "{}", describe(w));
    assert_eq!(field(w, "Rb"), temp, "the compare reads the copy");
    assert_eq!(field(w, "Test"), 6, "the compare GE");
    assert_eq!(field(w, "Ra@absolute"), 1, "the |R2| absolute rides");
    assert_eq!(field(w, "Pd"), 0, "the comparison's destination");
    assert_eq!(field(w, "nPd"), 7, "the second write (Pv, PT)");
    assert_eq!(field(w, "Pg"), 7, "the guard (PT)");
    assert_eq!(field(w, "bopopt"), 0, "the boolean op AND");
    // the exact constants stay on the rule path: 0x140 (+INF), 0xa60 (-1), 0xc50 (152)
    for at in [0x140usize, 0xa60, 0xc50] {
        let words = became(&result, "mathk", at);
        assert_eq!(
            words.len(),
            1,
            "0x{at:x} is exact, one word on the rule path: {:016x?}",
            words.iter().map(|w| w.1).collect::<Vec<_>>()
        );
        assert_eq!(decode(words[0].1).name, "Imm_FSETP");
    }
    // and the -1 compare keeps its sign through the 20-bit form (bit 56 of the word, read
    // at value bit 36 by the field's mask): the produced immediate of 0xa60 is -1
    let w = became_one(&result, "mathk", 0xa60);
    let v = field(w, "uImm");
    let bits32 = ((v & 0x7_ffff) << 12) | (((v >> 36) & 1) << 31);
    assert_eq!(bits32, 0xbf800000u64, "-1.0 whole: uImm {v:#x}");
}

/// The immediate-ADDEND multiply-add: the Turing `FFMA Rd, Ra, Rb, imm` (the product
/// Ra*Rb, the immediate the addend) cannot map onto the Maxwell Imm_FFMA, whose product
/// is Ra*imm - the old lowering swapped the operands and computed Ra*imm+Rb. The whole
/// sin polynomial of mathk (every `FFMA R6, R5, R6, coeff`) and dbl's division
/// (`DFMA R4, R2, R2, 1` computing 2*R2) ran under it. The fix moves the immediate to a
/// register (MOV32I, the corpus's own constant-move form) and the register FFMA/DFMA
/// carries the product with every modifier natively. The RIR order (the immediate a
/// PRODUCT source on both sides) stays on the direct map.
#[test]
fn the_immediate_addend_multiply_add_keeps_its_operands() {
    let result = pascal(CORPUS_135);
    // mathk 0x710: `FFMA.SAT R4, -R5, R4, 0.5` - the product (-R5)*R4, the addend 0.5,
    // the negate folding into PSignFFMA (the ffma_sign twins' XOR truth table)
    let words = became(&result, "mathk", 0x710);
    assert_eq!(
        words.len(),
        2,
        "the immediate moves to a register: {:016x?}",
        words.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let temp = field(words[0].1, "Rd");
    assert_eq!(decode(words[0].1).name, "MOV32I", "{}", describe(words[0].1));
    assert_eq!(field(words[0].1, "uImm"), 0x3f000000, "0.5 whole");
    let w = words[1].1;
    assert_eq!(decode(w).name, "FFMA", "{}", describe(w));
    assert_eq!(field(w, "Rd"), 4);
    assert_eq!(field(w, "Ra"), 5, "the product's first source");
    assert_eq!(
        field(w, "Rb"),
        4,
        "the product's SECOND source (the swap is the defect)"
    );
    assert_eq!(field(w, "Rc"), temp, "the addend is the copy");
    assert_eq!(field(w, "Ra@negate"), 1, "the -R5 product negate");
    assert_eq!(field(w, "SAT"), 1, "the saturation rides");
    // mathk 0x750: `FFMA.RM R6, R4, R7, 12582913` - the rounding trick's multiply R4*252
    // + 12582913; the swap computed R4*12582913 + 252 (the trick destroyed)
    let words = became(&result, "mathk", 0x750);
    assert_eq!(words.len(), 2);
    let temp = field(words[0].1, "Rd");
    assert_eq!(
        field(words[0].1, "uImm"),
        0x4b400001,
        "the float bits of 12582913.0 (the rounding trick's constant) whole"
    );
    let w = words[1].1;
    assert_eq!(field(w, "Rd"), 6);
    assert_eq!(field(w, "Ra"), 4);
    assert_eq!(field(w, "Rb"), 7, "252.0 is the PRODUCT source");
    assert_eq!(field(w, "Rc"), temp, "12582913 the addend");
    assert_eq!(field(w, "Round1"), 1, "RM");
    // the RIR sibling keeps its direct map: mathk 0x100 `FFMA R8, R7, -1.5708, R2`
    // (the immediate a PRODUCT source on both sides) - its non-20-bit immediate rides
    // lower_ffma_imm's own MOV32I + register-FFMA pair, and the product stays R7*imm
    // with R2 the addend
    let words = became(&result, "mathk", 0x100);
    assert_eq!(words.len(), 2);
    let temp = field(words[0].1, "Rd");
    assert_eq!(field(words[0].1, "uImm"), 0xbfc90fda, "-1.57079625 whole");
    let w = words[1].1;
    assert_eq!(decode(w).name, "FFMA");
    assert_eq!(field(w, "Ra"), 7, "the product's first source");
    assert_eq!(field(w, "Rb"), temp, "the immediate is the PRODUCT's second source");
    assert_eq!(field(w, "Rc"), 2, "the register addend");
    // dbl 0xc0: `DFMA R4, R2, R2, 1` - x*x+1; the swap computed 2*R2
    let words = became(&result, "dbl", 0xc0);
    assert_eq!(
        words.len(),
        3,
        "the pair assembles: {:016x?}",
        words.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let t0 = field(words[0].1, "Rd");
    assert_eq!(decode(words[0].1).name, "MOV32I");
    assert_eq!(field(words[0].1, "uImm"), 0, "the low word, the encoding's own zero");
    assert_eq!(decode(words[1].1).name, "MOV32I");
    assert_eq!(field(words[1].1, "Rd"), t0 + 1, "side by side");
    assert_eq!(field(words[1].1, "uImm"), 0x3ff00000, "the high word of 1.0");
    let w = words[2].1;
    assert_eq!(decode(w).name, "DFMA", "{}", describe(w));
    assert_eq!(field(w, "Rd"), 4);
    assert_eq!(field(w, "Ra"), 2);
    assert_eq!(field(w, "Rb"), 2, "the product's second source");
    assert_eq!(field(w, "Rc"), t0, "the assembled double the addend");
    // dbl 0x100: `DFMA R8, -R4, R6, 1` - the negate rides PSignFFMA
    let words = became(&result, "dbl", 0x100);
    assert_eq!(words.len(), 3);
    let w = words[2].1;
    assert_eq!(field(w, "Ra"), 4);
    assert_eq!(field(w, "Rb"), 6);
    assert_eq!(field(w, "Ra@negate"), 1, "the -R4 product negate");
}

/// The LEA whose SHIFTED source negates: the Turing `LEA R9, R9, -R6, 0x17` (mathk
/// 0xd50, powf's exponent assembly, Rb@negate bit 63). The Maxwell LEA carries a
/// negate only on the UNSHIFTED source (Ra@negate), and the rule moved the negate
/// nowhere: the add went out as `LEA R9, R9, R6, 0x17`, adding where the source
/// subtracted (the wrong exponent sign for every powf). The fix hoists the negate
/// into a register with the anchored negate form (`IADD3 Rt, -Rb, RZ, RZ`, the
/// iadd3 chains' own words: 0x5cc87f800ff7090a) and rides the plain rule.
#[test]
fn the_negated_shifted_lea_source_subtracts() {
    let result = pascal(CORPUS_135);
    assert!(refusal(&result, "mathk").is_none(), "{:?}", refusal(&result, "mathk"));
    let words = became(&result, "mathk", 0xd50);
    assert_eq!(
        words.len(),
        2,
        "the negate hoists: {:016x?}",
        words.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    let temp = field(words[0].1, "Rd");
    // the negate: IADD3 Rt, -R6, RZ, RZ - the anchored shape with the registers moved
    let anchor = 0x5cc87f800ff7090au64;
    assert_eq!(decode(anchor).name, "IADD3", "the iadd3-chain negate anchor");
    assert_eq!(decode(words[0].1).name, "IADD3", "{}", describe(words[0].1));
    assert_eq!(field(words[0].1, "Ra@negate"), 1, "the negate bit");
    assert_eq!(field(words[0].1, "Ra"), 6, "the negated source");
    assert_eq!(field(words[0].1, "Rb"), 255, "RZ");
    assert_eq!(field(words[0].1, "Rc"), 255, "RZ");
    same_but(words[0].1, anchor, &[("Rd", temp, 10), ("Ra", 6, 9)]);
    // the LEA: the plain rule on the word with the negate read as the copy
    let w = words[1].1;
    assert_eq!(decode(w).name, "LEA_LO_REG", "{}", describe(w));
    assert_eq!(field(w, "Rd"), 9);
    assert_eq!(field(w, "Ra"), 9, "the unshifted addend");
    assert_eq!(field(w, "Rb"), temp, "the negated copy, shifted");
    assert_eq!(field(w, "uImm5"), 23, "the shift");
}

// ---- the const-value window (pascal.rs's const_value_of, the third shape) ------------------------

/// half_dot's store-address wide `IMAD.WIDE R2, R0, R11, c[0x0][0x170]` (0x130) has its
/// constant `MOV R11, 0x4` six words before (0xd0: its own popc/clz/float words between) -
/// past the two tight shapes, so the general XMAD expansion chain ran there, and the GP104
/// executes the chain's CBCC carries unlike the native's schedule of the same forms (the
/// native wide_imm61 anchor runs the very chain right; the translated one gave half_dot a
/// run-varying permutation of its output). The window walk reads the move's constant, and
/// the wide takes the native strength reduction: the widx461 anchor's own words
/// `SHL R2, R0, 0x2` = 0x3848000000270002 and `SHR R3, R0, 0x1e` = 0x3829000001e70003,
/// with the addend pair of the anchored caller.
#[test]
fn the_wide_const_beyond_the_tight_window_takes_the_native_shift_pair() {
    let result = pascal(CORPUS_135);
    let all = became(&result, "half_dot", 0x130);
    assert_eq!(
        all.len(),
        4,
        "the wide at 0x130 became {} words, not the shift pair and its addend pair: {:016x?}",
        all.len(),
        all.iter().map(|w| w.1).collect::<Vec<_>>()
    );
    // the anchor words themselves, registers already the kernel's (SHR before SHL)
    assert_eq!(all[0].1, 0x3829000001e70003, "SHR R3, R0, 0x1e: {:016x}", all[0].1);
    assert_eq!(all[1].1, 0x3848000000270002, "SHL R2, R0, 0x2: {:016x}", all[1].1);
    assert_eq!(decode(all[2].1).name, "Const_IADD", "the low addend");
    assert_eq!(decode(all[3].1).name, "Const_IADD", "the high addend (IADD.X)");
    // and the loads' own wides keep their shift pairs: the two tight shapes still pass.
    let lo = became(&result, "half_dot", 0x70);
    assert_eq!(lo.len(), 4, "the load's wide stays the shift pair and its addends");
    assert_eq!(lo[0].1, 0x3829000001f70003, "SHR R3, R0, 0x1f: {:016x}", lo[0].1);
    assert_eq!(lo[1].1, 0x3848000000170002, "SHL R2, R0, 0x1: {:016x}", lo[1].1);
}

/// The window walk refuses when a path can enter it and skip the move: a branch aimed
/// inside the window (half_dot's @P0 EXIT at 0x50 becomes @P0 BRA to 0x110, inside
/// (0xd0, 0x130]) leaves the wide no readable constant - the general chain stays (which
/// is correct for every multiplier) rather than a shift pair on a wrong value.
#[test]
fn the_wide_const_window_refuses_an_entry_inside_it() {
    // dbl 0x150's `@P0 BRA (.L_x_1)` is the corpus's guarded branch; its target field is
    // retargeted at half_dot's 0x110.
    let bra = with_operand(CORPUS_135, "dbl", 0x150, "sImm", (0x110 - 0x50 - 16) / 16);
    let bytes = patched(CORPUS_135, "half_dot", &[(0x50, bra)]);
    let result = pascal(&bytes);
    let all = became(&result, "half_dot", 0x130);
    assert!(
        all.len() != 4 || !matches!(decode(all[0].1).mnemonic, "SHR" | "SHL"),
        "the wide at 0x130 took the shift pair although an entry lands inside its window: {:016x?}",
        all.iter().map(|w| w.1).collect::<Vec<_>>()
    );
}

/// half_dot's `FLO.U32 R8, R8` and `POPC R7, R0` announce their results on a scoreboard
/// the way the native half_dot61 words do (FLO sb=w0 at 0xd8, POPC w0 at 0x70, both their
/// distance-1 readers carrying wait=01), and their readers wait it: without the
/// announcement the emitter gave both `sb=w7 wait=00`, and half_dot's clz term ran with
/// the FLO's input in place of its result - every wrong element carried exactly
/// `popc(i) + (30 - i)` where `31 - flo(i+1)` belongs, for a run-dependent subset of the
/// elements (the fixed-function write loses the race against its reader).
#[test]
fn the_flo_and_popc_results_are_announced_the_native_way() {
    let result = pascal(CORPUS_135);
    let elf = Elf::parse(&result.bytes).unwrap();
    let section = &elf.sections[elf.section(".text.half_dot").expect("half_dot's section")];
    // a block: the control word, then three instruction slots.
    let mut slot: Vec<(u64, u32, u32, u32, u32)> = Vec::new(); // (word, u, wsb, rsb, wait)
    for block in section.data.chunks(32).filter(|b| b.len() == 32) {
        let ctrl = u64::from_le_bytes(block[0..8].try_into().unwrap());
        for k in 0..3 {
            let w = u64::from_le_bytes(block[8 + 8 * k..16 + 8 * k].try_into().unwrap());
            let (u, wsb, rsb, wait) = super::finish::group_of(ctrl, k);
            slot.push((w, u, wsb, rsb, wait));
        }
    }
    let g = |word: u64| -> (u32, u32, u32, u32) {
        let (_, u, wsb, rsb, wait) = slot
            .iter()
            .find(|(w, ..)| *w == word)
            .unwrap_or_else(|| panic!("no slot carries {:016x}", word));
        let _ = rsb;
        (*u, *wsb, *wait, *rsb)
    };
    let (_, wsb_flo, wait_flo, _) = g(0x5c30000000870008); // FLO.U32 R8, R8
    let (_, wsb_popc, wait_popc, _) = g(0x5c08000000070007); // POPC R7, R0
    let (_, _, wait_flo_reader, _) = g(0x5cc87f8000c70809); // IADD3 R9, -R8, R12, RZ (the clz)
    let (_, _, wait_popc_reader, _) = g(0x5cb8000000772a07); // I2F.F32.S32 R7, R7
    // the announced boards are the allocator's lowest free of {0, 1, 2, 3, 5} (the native
    // carried w0; which board matters less than that one is announced and waited), 4 and 6
    // are never allocated and 7 is no announcement.
    assert!(
        wsb_flo <= 3 || wsb_flo == 5,
        "the FLO announces its write on a board of the set (native w0), got w{wsb_flo}"
    );
    assert!(
        wsb_popc <= 3 || wsb_popc == 5,
        "the POPC announces its write on a board of the set (native w0), got w{wsb_popc}"
    );
    assert_eq!(
        wait_flo_reader & (1 << wsb_flo),
        1 << wsb_flo,
        "the clz IADD3 waits the FLO's board w{wsb_flo}"
    );
    assert_eq!(
        wait_popc_reader & (1 << wsb_popc),
        1 << wsb_popc,
        "the popc I2F waits the POPC's board w{wsb_popc}"
    );
    let _ = (wait_flo, wait_popc);
}

/// Every Turing `IMAD.WIDE` with a register addend `Rc != RZ` adds a 64-bit register pair
/// `(Rc, Rc+1)` to the 64-bit product, and when `Pu != PT` publishes the 64-bit carry-out
/// from the HIGH add (`IADD.X Rd+1.CC, hi_prod, Rc+1`, verified against the sm_61 oracle).
/// When `Rc` overlaps `Rd:Rd+1` (`dbl` 0x300: `IMAD.WIDE.U32 R4, R7, -0x3e8, R4`), both
/// product halves must stay in temporaries until the fold reads the intact `R4:R5`.
#[test]
fn the_wide_addend_fold_adds_both_words_and_preserves_the_high_word() {
    let result = pascal(CORPUS_135);
    let iadd_fields = |w: u64| {
        assert_eq!(decode(w).name, "IADD", "expected IADD, got 0x{w:016x}");
        (
            (w & 0xff) as u32,
            ((w >> 8) & 0xff) as u32,
            ((w >> 20) & 0xff) as u32,
            ((w >> 43) & 1) as u32, // xmode
            ((w >> 47) & 1) as u32, // writeCC
        )
    };

    // 1. dbl 0x230: IMAD.WIDE.U32 R10, P0, R4, 0x20c49ba5, R6 (64-bit addend R6:R7, carry-out P0)
    let w230 = became(&result, "dbl", 0x230);
    let (lo, hi) = (w230[w230.len() - 2].1, w230[w230.len() - 1].1);
    assert_eq!(iadd_fields(lo), (10, 10, 6, 0, 1), "dbl 0x230 low fold 0x{lo:016x}");
    assert_eq!(iadd_fields(hi), (11, 11, 7, 1, 1), "dbl 0x230 high fold 0x{hi:016x}");

    // 2. dbl 0x280: IMAD.WIDE.U32.X R6, R5, 0x20c49ba5, R12, P0 (64-bit addend R12:R13, carry-in P0)
    let w280 = became(&result, "dbl", 0x280);
    let (lo, hi) = (w280[w280.len() - 2].1, w280[w280.len() - 1].1);
    assert_eq!(iadd_fields(lo), (6, 6, 12, 1, 1), "dbl 0x280 low fold 0x{lo:016x}");
    assert_eq!(iadd_fields(hi), (7, 7, 13, 1, 0), "dbl 0x280 high fold 0x{hi:016x}");

    // 3. dbl 0x300: IMAD.WIDE.U32 R4, R7, -0x3e8, R4 (in-place 64-bit addend R4:R5)
    let w300 = became(&result, "dbl", 0x300);
    // Before the final two fold words, nothing may overwrite R4 or R5.
    for (_, w, _) in &w300[..w300.len() - 2] {
        let w = *w;
        let rd = (w & 0xff) as u32;
        assert!(
            rd != 4 && rd != 5,
            "dbl 0x300 overwrote R{rd} before reading addend R4:R5 (word 0x{w:016x})"
        );
    }
    let (lo, hi) = (w300[w300.len() - 2].1, w300[w300.len() - 1].1);
    let (lo_rd, lo_ra, lo_rb, lo_x, lo_cc) = iadd_fields(lo);
    let (hi_rd, hi_ra, hi_rb, hi_x, hi_cc) = iadd_fields(hi);
    assert_eq!(
        (lo_rd, lo_rb, lo_x, lo_cc),
        (4, 4, 0, 1),
        "dbl 0x300 low fold 0x{lo:016x}"
    );
    assert!(
        lo_ra != 4 && lo_ra != 5,
        "dbl 0x300 low product must come from temp, got R{lo_ra}"
    );
    assert_eq!(
        (hi_rd, hi_rb, hi_x, hi_cc),
        (5, 5, 1, 0),
        "dbl 0x300 high fold 0x{hi:016x}"
    );
    assert!(
        hi_ra != 4 && hi_ra != 5,
        "dbl 0x300 high product must come from temp, got R{hi_ra}"
    );
    assert_ne!(lo_ra, hi_ra, "low and high product temps must be distinct");
}

/// On GP104 (sm_61), FP16 arithmetic (`HMUL2`, `HADD2`, `HFMA2`, `HSET2`, `HSETP2`) executes on
/// the variable-latency half-precision pipe and announces its result on a write scoreboard
/// (verified against both native `k_basic.sm61` `HMUL2.F32` `[u=22 w=1]` and sm_61 oracle
/// snippets for all five mnemonics). Without the announcement, `half_dot`'s `FADD R6, R6, R7`
/// raced ahead of `HMUL2.F32 R6, R2.H0_H0, R5.H0_H0` and read stale R6.
#[test]
fn the_fp16_instructions_announce_their_results_on_a_scoreboard() {
    for corpus in [CORPUS_135, CORPUS_129] {
        let result = pascal(corpus);
        let elf = Elf::parse(&result.bytes).unwrap();
        let section = &elf.sections[elf.section(".text.half_dot").expect("half_dot's section")];
        let mut slots: Vec<(u64, u32, u32, u32)> = Vec::new(); // (word, u, wsb, wait)
        for block in section.data.chunks(32).filter(|b| b.len() == 32) {
            let ctrl = u64::from_le_bytes(block[0..8].try_into().unwrap());
            for k in 0..3 {
                let w = u64::from_le_bytes(block[8 + 8 * k..16 + 8 * k].try_into().unwrap());
                let (u, wsb, _rsb, wait) = super::finish::group_of(ctrl, k);
                slots.push((w, u, wsb, wait));
            }
        }
        let &(_, _, wsb_hmul2, _) = slots
            .iter()
            .find(|(w, ..)| *w == 0x5d0b000020570206) // HMUL2.F32 R6, R2.H0_H0, R5.H0_H0
            .expect("HMUL2.F32 in half_dot");
        let &(_, _, _, wait_fadd) = slots
            .iter()
            .find(|(w, ..)| *w == 0x5c58000000770606) // FADD R6, R6, R7
            .expect("FADD R6, R6, R7 in half_dot");
        assert!(
            wsb_hmul2 <= 3 || wsb_hmul2 == 5,
            "HMUL2.F32 must announce on a write scoreboard, got w{wsb_hmul2}"
        );
        assert_eq!(
            wait_fadd & (1 << wsb_hmul2),
            1 << wsb_hmul2,
            "FADD R6, R6, R7 must wait HMUL2.F32's scoreboard w{wsb_hmul2} (wait=0x{wait_fadd:02x})"
        );
    }
}

/// The register-register unsigned wide multiply (`imad_wide__RRR_RRR`, `mathk` 0x2c0 of the
/// CUDA 12.9 corpus: `IMAD.WIDE.U32 R4, R4, R7, RZ`) lowers directly to the 8-word unsigned
/// XMAD + IADD3.RS chain verified against `ptxas 12.9.2 -arch=sm_61` (`sm61_oracle.py snippet`),
/// without needing a `MOV32I` materialization of the multiplier.
#[test]
fn the_register_wide_multiply_lowers_to_the_native_xmad_chain() {
    let result = pascal(CORPUS_129);
    assert!(
        refusal(&result, "mathk").is_none(),
        "k_basic.129 mathk should translate: {:?}",
        refusal(&result, "mathk")
    );
    let words = became(&result, "mathk", 0x2c0);
    assert_eq!(
        words.len(),
        8,
        "unsigned reg*reg IMAD.WIDE is 8 words (7 XMAD + IADD3.RS)"
    );
    // First 7 words are XMAD reading Ra=R4 and Rb=R7 (the last reads merge temp), word 7 is
    // IADD3.RS writing Rd+1=R5; word 6 is XMAD.PSL.CBCC writing Rd=R4.
    for (idx, (_, w, _)) in words[..7].iter().enumerate() {
        assert_eq!(decode(*w).name, "XMAD", "word {idx} must be XMAD: 0x{w:016x}");
    }
    assert_eq!(words[6].1 & 0xff, 4, "XMAD.PSL.CBCC writes Rd=R4");
    assert_eq!(decode(words[7].1).name, "IADD3", "word 7 must be IADD3.RS");
    assert_eq!(words[7].1 & 0xff, 5, "IADD3.RS writes Rd+1=R5");
    assert_eq!((words[7].1 >> 37) & 3, 1, "IADD3.RS dir=1");

    // 0x720: IMAD.MOV R10, RZ, RZ, -R9 -> IADD R10, -R9, RZ (oracle: 0x5c1200000ff70007)
    let w720 = became(&result, "mathk", 0x720);
    assert_eq!(w720.len(), 1);
    assert_eq!(w720[0].1, 0x5c1200000ff7090a, "IMAD.MOV -R9 -> IADD R10, -R9, RZ");

    // 0x730: @P0 LOP3.LUT R4, RZ, R4, RZ, 0x33, !PT -> @P0 LOP.PASS_B R4, RZ, ~R4 (oracle: 0x5c4707000060ff06)
    let w730 = became(&result, "mathk", 0x730);
    assert_eq!(w730.len(), 1);
    assert_eq!(
        w730[0].1, 0x5c4707000040ff04,
        "@P0 LOP3 NOT -> @P0 LOP.PASS_B R4, RZ, ~R4"
    );

    // 0x940: FSEL R10, R5, |R2|, !P1 -> LOP32I.AND temp, R2, 0x7fffffff + SEL R10, temp, R5, P1
    let w940 = became(&result, "mathk", 0x940);
    assert_eq!(w940.len(), 2, "FSEL |R2| must clear sign bit before SEL");
    assert_eq!(decode(w940[0].1).name, "LOP32I");
    assert_eq!((w940[0].1 >> 20) & 0xffff_ffff, 0x7fff_ffff);
    assert_eq!(decode(w940[1].1).name, "SEL");
}

/// Immediate float multiply with `|Ra|` (`fmul__RIR_RI`, e.g. `k_basic.129 mathk` 0x920:
/// `FMUL R5, |R2|, 16777216`): Maxwell `Imm_FMUL` has no `Ra@absolute` field, so `|Ra|` must
/// clear the sign bit (`LOP32I.AND temp, Ra, 0x7fffffff`) before multiplying. Dropping `|Ra|`
/// turned negative denormals negative before `MUFU.SQRT`, producing NaN on the GTX 1070.
#[test]
fn the_immediate_fmul_preserves_ra_absolute() {
    let result = pascal(CORPUS_129);
    let w920 = became(&result, "mathk", 0x920);
    assert_eq!(w920.len(), 2, "FMUL R5, |R2|, 16777216 must emit LOP32I.AND + Imm_FMUL");
    assert_eq!(decode(w920[0].1).name, "LOP32I", "first word clears sign bit of R2");
    let temp = (w920[0].1 & 0xff) as u32;
    assert_eq!((w920[0].1 >> 8) & 0xff, 2, "LOP32I reads R2");
    assert_eq!((w920[0].1 >> 20) & 0xffff_ffff, 0x7fff_ffff, "mask is 0x7fffffff");
    assert_eq!(decode(w920[1].1).name, "Imm_FMUL", "second word is Imm_FMUL");
    assert_eq!((w920[1].1 & 0xff) as u32, 5, "Imm_FMUL writes R5");
    assert_eq!(((w920[1].1 >> 8) & 0xff) as u32, temp, "Imm_FMUL reads |R2| from temp");
}

/// Immediate multiply-add with `-Rc` and `Rd == Ra` (`imad__RsIR_RIR`, `k_basic.129 mathk`
/// 0xe10: `IMAD R7, R7, 0x800000, -R6`): must negate `Rc` via `IADD dst, -R6, RZ` (oracle
/// `0x5c1200000ff70007`) and must NOT overwrite `R7` (`Ra`) before `XMAD.PSL.CBCC` reads
/// `R7.H1`. Without both fixes, `powf` underflowed to 0.0 for `|x| <= 0.25`.
#[test]
fn the_immediate_imad_negates_rc_and_preserves_ra_when_rd_equals_ra() {
    let result = pascal(CORPUS_129);
    let we10 = became(&result, "mathk", 0xe10);
    // Must contain an IADD negating R6 (`PSign[48..49]=2, Ra=6, Rb=255`).
    let has_neg_r6 = we10.iter().any(|(_, w, _)| {
        decode(*w).name == "IADD" && ((*w >> 8) & 0xff) == 6 && ((*w >> 20) & 0xff) == 255 && ((*w >> 48) & 3) == 2
    });
    assert!(has_neg_r6, "0xe10 must negate R6 with IADD dst, -R6, RZ: {we10:#018x?}");
    // Nothing before the final XMAD.PSL.CBCC may overwrite R7 (Ra).
    for (_, w, _) in &we10[..we10.len() - 1] {
        assert_ne!(
            *w & 0xff,
            7,
            "0xe10 overwrote R7 before XMAD.PSL.CBCC read R7.H1: 0x{w:016x}"
        );
    }
    let last = we10.last().unwrap().1;
    assert_eq!(decode(last).name, "XMAD");
    assert_eq!(last & 0xff, 7, "final XMAD.PSL.CBCC writes Rd=R7");
    assert_eq!((last >> 8) & 0xff, 7, "final XMAD.PSL.CBCC reads intact Ra=R7");
}

// ---- BSSY / BREAK / BSYNC -> PBK / BRK / SSY / SYNC (fail-first) ---------------------------------

/// Replace `.text.saxpy` inside `CORPUS_129` with a 15-instruction synthetic sm_75 body
/// (preserving the `EXIT` at offset `0xd0` and section size `0xf0` so ELF metadata stays valid)
/// and translate the cubin for `sm_61`.
fn translate_synthetic_saxpy61(words: &[u128; 15]) -> TranslateResult {
    let edits: Vec<(usize, u128)> = words.iter().enumerate().map(|(i, &w)| (16 * i, w)).collect();
    let bytes = patched(CORPUS_129, "saxpy", &edits);
    pascal(&bytes)
}

fn sm75_nop() -> u128 {
    0x000fc00000000000_0000000000007918
}
fn sm75_exit(pg: u32, pg_not: u32) -> u128 {
    0x000fea0003800000_000000000000094d | ((u128::from(pg) & 7) << 12) | ((u128::from(pg_not) & 1) << 15)
}
fn sm75_bssy(reg: u32, from: usize, target: usize) -> u128 {
    let rel = (target as i64 - (from as i64 + 1)) * 16;
    0x000fe20003800000_0000000000007945 | ((u128::from(reg) & 0xf) << 16) | (u128::from((rel as u32) & !3u32) << 32)
}
fn sm75_bsync(reg: u32) -> u128 {
    0x000fea0003800000_0000000000007941 | ((u128::from(reg) & 0xf) << 16)
}
fn sm75_break(pg: u32, pg_not: u32, reg: u32) -> u128 {
    0x000fea0003800000_0000000000000942
        | ((u128::from(pg) & 7) << 12)
        | ((u128::from(pg_not) & 1) << 15)
        | ((u128::from(reg) & 0xf) << 16)
}
fn sm75_bra(pg: u32, pg_not: u32, from: usize, target: usize) -> u128 {
    let rel = (target as i64 - (from as i64 + 1)) * 16;
    let imm = (rel as u64) & ((1u64 << 50) - 1);
    0x000fea0003800000_0000000000000947
        | ((u128::from(pg) & 7) << 12)
        | ((u128::from(pg_not) & 1) << 15)
        | (u128::from(imm) << 32)
}
fn sm75_isetp_p0() -> u128 {
    // ISETP.GE.AND P0, PT, R2, R3, PT
    0x000fe20003f06070_000000030200720c
}

/// Nested Turing `BSSY B0, L_outer; BSSY B1, L_inner; ... @P0 BREAK B1; @P0 BRA L_outer_sync;
/// ... BSYNC B1; L_inner: ... L_outer_sync: BSYNC B0; L_outer: EXIT` (the PyTorch
/// `vectorized_elementwise_kernel` idiom) must lower to Maxwell `PBK L_outer; SSY L_inner; ...
/// @P0 BRK; NOP; ... SYNC; ... BRK; EXIT` with exact relocations.
#[test]
fn nested_bssy_break_bsync_lowers_to_pbk_ssy_brk_sync() {
    //  0: ISETP.GE.AND P0, PT, R2, R3, PT
    //  1: BSSY B0, 12       (.L_outer = 12 -> 0xc0)
    //  2: BSSY B1, 9        (.L_inner = 9  -> 0x90)
    //  3: @P0 BRA 6         (divergent forward branch inside inner region)
    //  4: NOP
    //  5: @P0 EXIT          (matches CORPUS_129 saxpy EIATTR_EXIT_INSTR_OFFSETS = 0x50)
    //  6: @P0 BREAK B1      -> @P0 BRK (0xe34000000000000f)
    //  7: @P0 BRA 11        -> folded NOP (targets BSYNC B0 at 11)
    //  8: BSYNC B1          -> SYNC (0xf0f800000007000f)
    //  9: NOP               (.L_inner)
    // 10: NOP
    // 11: BSYNC B0          -> BRK (0xe34000000007000f)
    // 12: NOP               (.L_outer)
    // 13: EXIT              (matches CORPUS_129 saxpy EIATTR_EXIT_INSTR_OFFSETS = 0xd0)
    // 14: BRA 14
    let words: [u128; 15] = [
        sm75_isetp_p0(),
        sm75_bssy(0, 1, 12),
        sm75_bssy(1, 2, 9),
        sm75_bra(0, 0, 3, 6),
        sm75_nop(),
        sm75_exit(0, 0),
        sm75_break(0, 0, 1),
        sm75_bra(0, 0, 7, 11),
        sm75_bsync(1),
        sm75_nop(),
        sm75_nop(),
        sm75_bsync(0),
        sm75_nop(),
        sm75_exit(7, 0),
        sm75_bra(7, 0, 14, 14),
    ];
    let result = translate_synthetic_saxpy61(&words);
    let saxpy_refused = result
        .report
        .iter()
        .find(|r| r.name == "saxpy")
        .and_then(|r| r.refused.as_deref());
    assert_eq!(
        saxpy_refused, None,
        "nested LIFO BSSY/BREAK/BSYNC should translate cleanly, got: {saxpy_refused:?}"
    );
    let pbk = became(&result, "saxpy", 0x10);
    let ssy = became(&result, "saxpy", 0x20);
    let brk_early = became(&result, "saxpy", 0x60);
    let folded_bra = became(&result, "saxpy", 0x70);
    let sync = became(&result, "saxpy", 0x80);
    let brk_pop = became(&result, "saxpy", 0xb0);
    let l_inner = became(&result, "saxpy", 0x90)[0].0;
    let l_outer = became(&result, "saxpy", 0xc0)[0].0;

    // Exact classes and words anchored against native sm_61 / sm61_oracle.py.
    assert_eq!(decode(pbk[0].1).name, "PBK", "outer BSSY B0 lowers to PBK");
    assert_eq!(decode(ssy[0].1).name, "SSY", "inner BSSY B1 lowers to SSY");
    assert_eq!(brk_early[0].1, 0xe34000000000000f, "@P0 BREAK B1 lowers to @P0 BRK");
    assert_eq!(folded_bra[0].1, 0x50b0000000070f00, "@P0 BRA BSYNC_B0 folds to NOP");
    assert_eq!(sync[0].1, 0xf0f800000007000f, "inner BSYNC B1 lowers to SYNC");
    assert_eq!(
        brk_pop[0].1, 0xe34000000007000f,
        "outer BSYNC B0 lowers to unguarded BRK"
    );

    // Exact relative byte relocations: target = slot + 8 + signed(sImm).
    let pbk_simm = get(&decode(pbk[0].1), "sImm");
    let pbk_off = if pbk_simm >= (1 << 23) {
        pbk_simm as i64 - (1 << 24)
    } else {
        pbk_simm as i64
    };
    assert_eq!(
        pbk[0].0 as i64 + 8 + pbk_off,
        l_outer as i64,
        "PBK sImm must land on .L_outer"
    );

    let ssy_simm = get(&decode(ssy[0].1), "sImm");
    let ssy_off = if ssy_simm >= (1 << 23) {
        ssy_simm as i64 - (1 << 24)
    } else {
        ssy_simm as i64
    };
    assert_eq!(
        ssy[0].0 as i64 + 8 + ssy_off,
        l_inner as i64,
        "SSY sImm must land on .L_inner"
    );
}

/// Negative control (fail-first): non-LIFO barrier nesting (`BSSY B0; BSSY B1; BSYNC B0; BSYNC B1`)
/// is valid on Turing's register-addressed barriers but UNSOUND on Maxwell's LIFO stack — it must
/// be refused honestly instead of silently emitting mismatched SSY/SYNC pairs.
#[test]
fn non_lifo_bsync_nesting_is_refused() {
    let words: [u128; 15] = [
        sm75_nop(),
        sm75_bssy(0, 1, 7),
        sm75_bssy(1, 2, 9),
        sm75_nop(),
        sm75_nop(),
        sm75_exit(0, 0),
        sm75_bsync(0), // non-LIFO: B1 is still on top of the stack!
        sm75_nop(),
        sm75_bsync(1),
        sm75_nop(),
        sm75_nop(),
        sm75_nop(),
        sm75_nop(),
        sm75_exit(7, 0),
        sm75_bra(7, 0, 14, 14),
    ];
    let result = translate_synthetic_saxpy61(&words);
    let saxpy_refused = result
        .report
        .iter()
        .find(|r| r.name == "saxpy")
        .and_then(|r| r.refused.as_deref());
    assert!(
        saxpy_refused.is_some(),
        "non-LIFO BSSY B0; BSSY B1; BSYNC B0; BSYNC B1 MUST be refused on sm_61"
    );
}

/// Regression test: `@!P0 SHF.R.U32` and `@!P0 LOP3.LUT` (as emitted in PyTorch's
/// `bfloat16_copy_kernel_cuda`) must preserve the inverted guard bit (`Pg@not` = bit 19) on the
/// lowered Maxwell `SHR.U32` and `LOP32I.AND` words instead of dropping inversion to `@P0`.
#[test]
fn negated_guard_preserved_on_shf_and_lop32i() {
    // @!P0 SHF.R.U32.HI R4, RZ, 0x10, R3 (Pg=0, Pg@not=1 at bit 15)
    let shf_np0: u128 = 0x000fe20000011603_00000010ff048819;
    // @!P0 LOP3.LUT R4, R4, 0x1, RZ, 0xc0, !PT (Pg=0, Pg@not=1 at bit 15)
    let lop3_np0: u128 = 0x000fe200078ec0ff_0000000104048812;
    let words: [u128; 15] = [
        sm75_isetp_p0(),
        shf_np0,
        lop3_np0,
        sm75_nop(),
        sm75_nop(),
        sm75_exit(0, 0),
        sm75_nop(),
        sm75_nop(),
        sm75_nop(),
        sm75_nop(),
        sm75_nop(),
        sm75_nop(),
        sm75_nop(),
        sm75_exit(7, 0),
        sm75_bra(7, 0, 14, 14),
    ];
    let result = translate_synthetic_saxpy61(&words);
    let saxpy_refused = result
        .report
        .iter()
        .find(|r| r.name == "saxpy")
        .and_then(|r| r.refused.as_deref());
    assert_eq!(saxpy_refused, None, "refused: {saxpy_refused:?}");
    let shr = became(&result, "saxpy", 0x10)[0].1;
    let lop = became(&result, "saxpy", 0x20)[0].1;
    assert_eq!(
        (shr >> 16) & 0xf,
        8,
        "SHR.U32 must keep @!P0 (bits [19:16]=8): 0x{shr:016x}"
    );
    assert_eq!(
        (lop >> 16) & 0xf,
        8,
        "LOP32I must keep @!P0 (bits [19:16]=8): 0x{lop:016x}"
    );
}

// ---- Wave-2 Oracle-verified single-instruction / local-rule tests ----------------------------------

/// Run a synthetic sequence of Turing (`sm_75`) 128-bit instruction words through the full
/// Pascal (`sm_61`) translation + `finish61` emitter, returning the emitted sm_61 64-bit
/// instruction words (padding NOPs excluded) along with the raw sm_61 code bytes.
fn translate_sm75_seq_61(
    words: &[u128],
    uniform_homes: &[(u32, u32)],
    pool: Option<(u32, u32)>,
) -> Result<(Vec<u64>, Vec<u8>), super::Refused> {
    use std::collections::HashMap;
    let mut bytes = Vec::with_capacity(words.len() * 16);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let mut dec61 = Decoder::new(61);
    let fd = super::parse::parse_function(&mut dec75, "synth_wave2", &bytes, 32, vec![])?;
    let predicates = super::context::stand_ins(&fd)?;
    let place: HashMap<u32, u32> = uniform_homes.iter().copied().collect();
    let hold_at: HashMap<u32, u32> = HashMap::new();
    let res = super::function::translate_function(
        61,
        &mut dec61,
        &fd,
        &predicates,
        &place,
        pool,
        None,
        None,
        None,
        None,
        None,
        32,
        None,
        HashMap::new(),
        HashMap::new(),
        false,
        false,
        &hold_at,
        None,
    )?;
    let code = res.code;
    let mut out = Vec::new();
    for b in 0..code.len() / 32 {
        let ctrl = u64::from_le_bytes(code[b * 32..b * 32 + 8].try_into().unwrap());
        for k in 0..3 {
            let w = u64::from_le_bytes(code[b * 32 + 8 * (k + 1)..b * 32 + 8 * (k + 2)].try_into().unwrap());
            let u = (ctrl >> (21 * k)) & 31;
            if w == 0x50b0_0000_0007_0f00 && u == 0 {
                continue;
            }
            out.push(w);
        }
    }
    Ok((out, code))
}

/// Rule 1 (`fsel__RRR_RRR` with `Ra` sign/abs modifiers — PyTorch `gelu` 0x520 blocker):
/// - `FSEL R12, |R19|, R12, P1` (note `Rd == Rb == R12`! Must NOT clobber `R12` before `SEL`).
/// - `FSEL R12, |R19|, -|R12|, P1` (both `Ra` and `Rb` modifiers simultaneously -> 2 pool temps).
/// - `FSEL R14, |R14|, 1.0, P1` (`fsel__RIR_RIR` with `Ra@abs`).
#[test]
fn wave2_fsel_ra_modifiers_lower_without_aliasing() {
    // Exact PyTorch gelu 0x520 word: `FSEL R12, |R19|, R12, P1`
    let gelu_fsel: u128 = 0x0000_000c_130c_7208u128 | (0x000f_e400_0080_0200u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[gelu_fsel, exit_75], &[], Some((24, 2)))
        .expect("gelu FSEL R12, |R19|, R12, P1 must lower");
    assert_eq!(out.len(), 3, "LOP32I.AND + SEL + EXIT");
    // First word: LOP32I.AND temp(=R24), R19, 0x7fffffff (must NOT overwrite Rd/Rb=R12!)
    assert_eq!(decode(out[0]).name, "LOP32I");
    assert_eq!(out[0] & 0xff, 24, "writes pool temp R24, preserving Rb=R12");
    assert_eq!((out[0] >> 8) & 0xff, 19, "reads Ra=R19");
    assert_eq!((out[0] >> 20) & 0xffff_ffff, 0x7fff_ffff, "abs mask 0x7fffffff");
    assert_eq!((out[0] >> 53) & 3, 0, "LOP32I.AND");
    // Second word: SEL R12, R24, R12, P1
    assert_eq!(decode(out[1]).name, "SEL");
    assert_eq!(out[1] & 0xff, 12, "SEL writes R12");
    assert_eq!((out[1] >> 8) & 0xff, 24, "SEL Ra = |R19| in R24");
    assert_eq!((out[1] >> 20) & 0xff, 12, "SEL Rb = intact R12");
    assert_eq!((out[1] >> 39) & 7, 1, "SEL predicate P1");

    // Both Ra@abs and Rb@abs|Rb@neg (`FSEL R12, |R19|, -|R12|, P1`)
    let both_mods = gelu_fsel | (1u128 << 62) | (1u128 << 63);
    let (out2, _) = translate_sm75_seq_61(&[both_mods, exit_75], &[], Some((24, 2)))
        .expect("FSEL with both Ra and Rb modifiers must lower");
    assert_eq!(out2.len(), 4, "LOP32I(Ra) + LOP32I(Rb) + SEL + EXIT");
    assert_eq!(decode(out2[0]).name, "LOP32I");
    assert_eq!(decode(out2[1]).name, "LOP32I");
    assert_eq!(out2[0] & 0xff, 24, "Ra mod writes temp_a=R24");
    assert_eq!(out2[1] & 0xff, 25, "Rb mod writes temp_b=R25");
    assert_eq!((out2[1] >> 20) & 0xffff_ffff, 0x8000_0000, "-|Rb| mask");
    assert_eq!((out2[1] >> 53) & 3, 1, "LOP32I.OR for -|Rb|");
    assert_eq!(decode(out2[2]).name, "SEL");
    assert_eq!((out2[2] >> 8) & 0xff, 24, "SEL Ra = temp_a");
    assert_eq!((out2[2] >> 20) & 0xff, 25, "SEL Rb = temp_b");

    // Immediate FSEL with Ra@abs (`FSEL R14, |R14|, 1.0, P1`)
    let imm_abs: u128 = 0x3f80_0000_0e0e_7808u128 | (0x000f_e400_0080_0200u128 << 64);
    let (out3, _) =
        translate_sm75_seq_61(&[imm_abs, exit_75], &[], Some((24, 2))).expect("FSEL imm with Ra@abs must lower");
    assert_eq!(out3.len(), 4, "LOP32I.AND + MOV32I + SEL + EXIT");
    assert_eq!(decode(out3[0]).name, "LOP32I");
    assert_eq!((out3[0] >> 20) & 0xffff_ffff, 0x7fff_ffff, "abs mask 0x7fffffff");
    assert_eq!((out3[0] >> 53) & 3, 0, "LOP32I.AND");
}

/// Rule 2 (`lea_hi_noimm__RCR_RCR` — PyTorch `layer_norm` 0xc0 blocker):
/// - Exact layer_norm 0xc0 word: `LEA.HI R0, R0, c[0x0][0x160], RZ, 0x2` ->
///   Maxwell `LEA_HI_CONST` `LEA.HI R0, R0, c[0x0][0x140], RZ, 0x2` = `0x1817_7f80_0507_0000`
///   (anchored by `layer_norm` sm_61 oracle `0x18177f8005070700` with `Ra=R7`).
/// - `Ra@negate` sets bit 56 (`0x1917_7f80_0507_0000`, verified via `nvdisasm -b SM61`).
/// - `Sb@negate` refuses cleanly (Maxwell `LEA_HI_CONST` has no `Sb@negate` bit).
#[test]
fn wave2_lea_hi_const_matches_oracle_and_refuses_sb_negate() {
    // Exact PyTorch layer_norm 0xc0 word: `LEA.HI R0, R0, c[0x0][0x160], RZ, 0x2`
    let ln_lea: u128 = 0x0000_5800_0000_7a11u128 | (0x000f_e200_078f_10ffu128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[ln_lea, exit_75], &[], None).expect("layer_norm LEA.HI const must lower");
    assert_eq!(out.len(), 2, "LEA_HI_CONST + EXIT");
    assert_eq!(
        out[0], 0x1817_7f80_0507_0000,
        "exact oracle LEA.HI R0, R0, c[0x0][0x140], RZ, 0x2"
    );
    assert_eq!(decode(out[0]).name, "LEA_HI_CONST");

    // Ra@negate (bit 72 in Turing -> bit 56 in Maxwell LEA_HI_CONST)
    let neg_ra = ln_lea | (1u128 << 72);
    let (out_neg, _) = translate_sm75_seq_61(&[neg_ra, exit_75], &[], None).expect("LEA.HI -Ra const must lower");
    assert_eq!(
        out_neg[0], 0x1917_7f80_0507_0000,
        "exact nvdisasm-verified LEA.HI R0, -R0, c[0x0][0x140], RZ, 0x2"
    );

    // Sb@negate (bit 63 in Turing): Maxwell LEA_HI_CONST has no Sb@negate -> must refuse
    let neg_sb = ln_lea | (1u128 << 63);
    assert!(
        translate_sm75_seq_61(&[neg_sb, exit_75], &[], None).is_err(),
        "LEA.HI const with Sb@negate must refuse cleanly"
    );
}

/// Rule 3 (`bra_` two-predicate `@[!]Pg BRA [!]Pp, target` and `BRA.U` — PyTorch `sum`/`mean`
/// 0xf50 blocker):
/// - `@P0 BRA P1, target` -> `ISET.EQ.AND RZ.CC, RZ, RZ, P1` (`0x5b5580800ff7ffff`, u>=13)
///   + `@P0 BRA CC.NEU, target` (`Test=0xd`, u=29, target relocated in bytes).
/// - Unguarded `BRA !P2, target` collapses to a single `@!P2 BRA target` (`Test=0xf`).
/// - `BRA.U` (`cond=1`) emits Maxwell `BRA.U` (`U=1` bit 7).
/// - `BRA.DIV` (`cond=2`) and `BRA.CONV` (`cond=3`) refuse cleanly.
/// - A live carry chain spanning a two-predicate `BRA` refuses cleanly (CC clobber protection).
#[test]
fn wave2_bra_two_pred_and_uniform_lower_and_refuse_div_conv() {
    let nop_75: u128 = 0x0000_0000_0000_7918u128 | (0x000f_c000_0000_0000u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // PyTorch sum 0xf50 shape: `@P0 BRA P1, +0x10` (jumps over 1 NOP at 0x10 to EXIT at 0x20)
    // sImm = +0x10 = 16 -> SCALE 4 -> encoded value = 16/16? Wait: sImm[34..81] with scale 4 -> 16/4 = 4 -> 4 << 34 = 0x10_0000_0000.
    // Verify against real sum 0xf50 (`+0x50` = 80 = 20*4 -> 0x14 << 34 = 0x50_0000_0000): exact!
    let bra_p0_p1: u128 = 0x0000_0010_0000_0947u128 | (0x000f_ea00_0080_0000u128 << 64);
    let (out, code) =
        translate_sm75_seq_61(&[bra_p0_p1, nop_75, exit_75], &[], None).expect("@P0 BRA P1, target must lower");
    assert_eq!(out.len(), 4, "ISET.CC + @P0 BRA CC.NEU + NOP + EXIT");
    assert_eq!(
        out[0], 0x5b55_8080_0ff7_ffff,
        "ISET.EQ.AND RZ.CC, RZ, RZ, P1 matches nvdisasm/oracle"
    );
    assert_eq!(decode(out[0]).name, "ISET");
    assert_eq!(decode(out[1]).name, "BRA");
    assert_eq!(out[1] & 0x1f, 0x0d, "BRA uses CC.NEU (Test=13)");
    assert_eq!((out[1] >> 16) & 7, 0, "BRA guard is P0");
    assert_eq!((out[1] >> 19) & 1, 0, "BRA guard not inverted");
    // Verify control word gives ISET u >= 13 (oracle latency for ISET.CC -> BRA CC.NEU) and BRA u = 29.
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    let u_iset = ctrl0 & 31;
    let u_bra = (ctrl0 >> 21) & 31;
    assert!(u_iset >= 13, "ISET.CC -> BRA CC.NEU stall must be >= 13, got {u_iset}");
    assert_eq!(u_bra, 29, "conditional BRA CC.NEU carries u=29, got {u_bra}");

    // Unguarded `BRA !P2, +0x10` (Pg=7, Pg@not=0, Pp=2, Pp@not=1): folds into single `@!P2 BRA`
    let bra_pt_notp2: u128 = 0x0000_0010_0000_7947u128 | (0x000f_ea00_0500_0000u128 << 64);
    let (out2, _) = translate_sm75_seq_61(&[bra_pt_notp2, nop_75, exit_75], &[], None)
        .expect("unguarded BRA !P2 folds into @!P2 BRA");
    assert_eq!(out2.len(), 3, "single BRA + NOP + EXIT");
    assert_eq!(decode(out2[0]).name, "BRA");
    assert_eq!(out2[0] & 0x1f, 0x0f, "single BRA uses Test=T (15)");
    assert_eq!((out2[0] >> 16) & 7, 2, "folded guard P2");
    assert_eq!((out2[0] >> 19) & 1, 1, "folded guard inverted");

    // Uniform `BRA.U +0x10` (cond=1 at bits 32..33, Pg=PT, Pp=PT)
    let bra_u: u128 = 0x0000_0011_0000_7947u128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out3, _) = translate_sm75_seq_61(&[bra_u, nop_75, exit_75], &[], None).expect("BRA.U must lower");
    assert_eq!(out3.len(), 3, "BRA.U + NOP + EXIT");
    assert_eq!(decode(out3[0]).name, "BRA");
    assert_eq!((out3[0] >> 7) & 1, 1, "BRA.U sets Maxwell U bit (bit 7)");

    // BRA.DIV (cond=2) and BRA.CONV (cond=3) must refuse cleanly
    let bra_div: u128 = 0x0000_0012_0000_7947u128 | (0x000f_ea00_0380_0000u128 << 64);
    let bra_conv: u128 = 0x0000_0013_0000_7947u128 | (0x000f_ea00_0380_0000u128 << 64);
    assert!(
        translate_sm75_seq_61(&[bra_div, nop_75, exit_75], &[], None).is_err(),
        "BRA.DIV must refuse cleanly"
    );
    assert!(
        translate_sm75_seq_61(&[bra_conv, nop_75, exit_75], &[], None).is_err(),
        "BRA.CONV must refuse cleanly"
    );
}

/// Rule 4 (`ldg_uniform__Ra32` / `stg_uniform__Ra32` — PyTorch `mul` hotspot + 457 functions):
/// - `LDG.E.SYS R4, [R4.U32+UR4]` with `UR4->R10, UR5->R11`, even pool `R24`:
///   `IADD R24.CC, R4, R10` + `IADD.X R25, RZ, R11` + `LDG.E R4, [R24]`, with `u >= 6`
///   between `IADD.CC -> IADD.X` AND between `IADD.X -> LDG.E` (64-bit address pair `R24:R25`).
/// - `STG.E.SYS [R2.U32+UR4], R5` lowers symmetrically via `IADD.CC + IADD.X + STG.E`.
/// - Unmapped `UR4` or `UR5`, `URZ`, and odd pool registers all refuse cleanly.
#[test]
fn wave2_uniform_ra32_ldg_stg_lower_and_refuse_unmapped() {
    // Exact PyTorch mul 0x1070 (`LDG.E.SYS R4, [R4.U32+UR4]`) and 0x10c0 (`STG.E.SYS [R2.U32+UR4], R5`)
    let ldg_u32: u128 = 0x0000_0004_0404_7981u128 | (0x000e_a800_081e_e900u128 << 64);
    let stg_u32: u128 = 0x0000_0005_0200_7986u128 | (0x0001_e400_0810_e904u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    let (out, code) = translate_sm75_seq_61(&[ldg_u32, stg_u32, exit_75], &[(4, 10), (5, 11)], Some((24, 2)))
        .expect("LDG/STG [Ra.U32+UR4] must lower when UR4:UR5 mapped and pool even");
    assert_eq!(out.len(), 7, "3 (LDG) + 3 (STG) + 1 (EXIT)");
    // LDG sequence: IADD R24.CC, R4, R10; IADD.X R25, RZ, R11; LDG.E R4, [R24]
    assert_eq!(out[0], 0x5c10_8000_00a7_0418, "IADD R24.CC, R4, R10");
    assert_eq!(out[1], 0x5c10_0800_00b7_ff19, "IADD.X R25, RZ, R11");
    assert_eq!(out[2], 0xeed4_2000_0007_1804, "LDG.E R4, [R24]");
    // Verify finish61 saw the 64-bit address pair dependency (IADD.X R25 -> LDG.E [R24:R25])
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    let u_iadd_cc = ctrl0 & 31;
    let u_iadd_x = (ctrl0 >> 21) & 31;
    assert!(u_iadd_cc >= 6, "IADD.CC -> IADD.X stall must be >= 6, got {u_iadd_cc}");
    assert!(
        u_iadd_x >= 6,
        "IADD.X R25 -> LDG.E [R24:R25] stall must be >= 6, got {u_iadd_x}"
    );
    // STG sequence: IADD R24.CC, R2, R10; IADD.X R25, RZ, R11; STG.E [R24], R5
    assert_eq!(out[3], 0x5c10_8000_00a7_0218, "IADD R24.CC, R2, R10");
    assert_eq!(out[4], 0x5c10_0800_00b7_ff19, "IADD.X R25, RZ, R11");
    assert_eq!(out[5], 0xeedc_2000_0007_1805, "STG.E [R24], R5");

    // Unmapped UR4 or missing UR5 high half -> refuse cleanly
    assert!(
        translate_sm75_seq_61(&[ldg_u32, exit_75], &[], Some((24, 2))).is_err(),
        "unmapped UR4 must refuse"
    );
    assert!(
        translate_sm75_seq_61(&[ldg_u32, exit_75], &[(4, 10)], Some((24, 2))).is_err(),
        "unmapped UR5 high half must refuse"
    );
    // Odd pool register -> refuse cleanly (Maxwell .E requires even pair)
    assert!(
        translate_sm75_seq_61(&[ldg_u32, exit_75], &[(4, 10), (5, 11)], Some((25, 2))).is_err(),
        "odd pool register for 64-bit address pair must refuse"
    );
    // URZ (Ra_URb = 63) -> refuse cleanly
    let ldg_urz = (ldg_u32 & !(0x3fu128 << 32)) | (63u128 << 32);
    assert!(
        translate_sm75_seq_61(&[ldg_urz, exit_75], &[(4, 10), (5, 11)], Some((24, 2))).is_err(),
        "URZ uniform address must refuse"
    );
}

/// Evaluate a Maxwell `PSETP` 64-bit word on a predicate register assignment `vals[0..8]`
/// (with `vals[7] = true` for `PT`).
fn eval_psetp(w: u64, vals: &[bool; 8]) -> bool {
    let pc = ((w >> 12) & 7) as usize;
    let pc_not = ((w >> 15) & 1) != 0;
    let bop0 = (w >> 24) & 3;
    let pb = ((w >> 29) & 7) as usize;
    let pb_not = ((w >> 32) & 1) != 0;
    let pa = ((w >> 39) & 7) as usize;
    let pa_not = ((w >> 42) & 1) != 0;
    let bopopt = (w >> 45) & 3;
    let c = vals[pc] ^ pc_not;
    let b = vals[pb] ^ pb_not;
    let a = vals[pa] ^ pa_not;
    let t = match bop0 {
        0 => c & b,
        1 => c | b,
        2 => c ^ b,
        _ => panic!("invalid bop0 {bop0}"),
    };
    match bopopt {
        0 => t & a,
        1 => t | a,
        2 => t ^ a,
        _ => panic!("invalid bopopt {bopopt}"),
    }
}

/// Regression caught on real GTX 1070 (nondeterministic `mul_bcast` 3d odd shapes computing `a*a`
/// on 5 warps): two back-to-back `ldg_uniform__Ra32` share the same pool address pair `R24:R25`.
/// The first `LDG.E [R24]` reads `R24:R25` asynchronously in the LSU pipe, so it MUST announce a
/// read scoreboard (`item.says = true`, `read_sb < 7`), and the next instruction (`IADD R24.CC`)
/// MUST wait on that read scoreboard (`(wait & (1 << read_sb)) != 0`) before overwriting `R24:R25`.
#[test]
fn wave2_uniform_addr_mem_announces_read_sb_to_prevent_war_race() {
    let ldg_u32: u128 = 0x0000_0004_0404_7981u128 | (0x000e_a800_081e_e900u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (_, code) = translate_sm75_seq_61(&[ldg_u32, ldg_u32, exit_75], &[(4, 10), (5, 11)], Some((24, 2)))
        .expect("back-to-back LDG [Ra.U32+UR4] must lower");
    // Block 0: slot 0 = IADD R24.CC, slot 1 = IADD.X R25, slot 2 = LDG.E [R24]
    // Block 1: slot 0 = next IADD R24.CC (overwrites R24!)
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    let ctrl1 = u64::from_le_bytes(code[32..40].try_into().unwrap());
    let ldg_g = (ctrl0 >> 42) & ((1 << 21) - 1);
    let u_ldg = ldg_g & 31;
    let read_sb = (ldg_g >> 8) & 7;
    assert!(
        read_sb < 7,
        "LDG.E [R24] must announce a read scoreboard (r<7) to prevent WAR race on R24:R25, got r={read_sb}"
    );
    assert!(
        u_ldg >= 18,
        "distance-1 scoreboard wait requires stall >= 2 (u >= 18, never u = 17) on GP104, got u={u_ldg}"
    );
    let next_iadd_g = ctrl1 & ((1 << 21) - 1);
    let wait_mask = (next_iadd_g >> 11) & 63;
    assert_ne!(
        wait_mask & (1 << read_sb),
        0,
        "next IADD R24.CC must wait on LDG.E read scoreboard r={read_sb}, got wait=0x{wait_mask:02x}"
    );
}

/// Rule 5 (`plop3_lut_2out_` -> Maxwell `PSETP` — PyTorch `rsqrt` 0x3e0 blocker + 28 functions):
/// - Exact PyTorch rsqrt 0x3e0 word (`PLOP3.LUT P3, PT, PT, PT, PT, 0x80, 0x0`) ->
///   `PSETP.AND.AND P3, PT, PT, PT, PT` (`0x5090_0380_e007_701f`).
/// - 3-input PyTorch LUTs (`0x80`, `0x08`, `0xa8`, `0x2a`, `0xe0`, `0x28`) lower to a single
///   Maxwell `PSETP` whose truth table matches all 8 `(P0, P1, P2)` rows bit-for-bit.
/// - Non-PSETP 3-input LUTs (`0xe8` MAJ3, `0xca` MUX) with 3 distinct predicates refuse cleanly.
#[test]
fn wave2_plop3_lowers_to_psetp_and_refuses_non_psetp_luts() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // Exact PyTorch rsqrt 0x3e0 word: `PLOP3.LUT P3, PT, PT, PT, PT, 0x80, 0x0`
    let rsqrt_plop3: u128 = 0x0000_0000_0000_781cu128 | (0x000f_e400_03f6_f070u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[rsqrt_plop3, exit_75], &[], None)
        .expect("rsqrt PLOP3.LUT P3, PT, PT, PT, PT, 0x80, 0x0 must lower");
    assert_eq!(out.len(), 2, "PSETP + EXIT");
    assert_eq!(decode(out[0]).name, "PSETP");
    assert_eq!(out[0], 0x5090_0380_e007_701f, "PSETP.AND.AND P3, PT, PT, PT, PT");

    // Helper to build a Turing plop3_lut_2out_ with Pu=P3, Pv=PT, Pp=P0, Pq=P1, Pr=P2, given uimm8.
    let make_plop3 = |uimm8: u8| -> u128 {
        let base_lo: u128 = 0x0000_0000_0000_781cu128; // Pg=7, Pg@not=0, vimm8=0
        let u_lo = (uimm8 & 0x7) as u128;
        let u_hi = ((uimm8 >> 3) & 0x1f) as u128;
        let hi: u128 = 0x000f_e400_0000_0000u128
            | u_lo
            | (2u128 << 4) // Pr = P2 at bits 68..70 (hi bits 4..6)
            | (u_hi << 8)  // uimm8[7:3] at bits 72..76 (hi bits 8..12)
            | (1u128 << 13) // Pq = P1 at bits 77..79 (hi bits 13..15)
            | (3u128 << 17) // Pu = P3 at bits 81..83 (hi bits 17..19)
            | (7u128 << 20); // Pv = PT at bits 84..86 (hi bits 20..22); Pp = P0 at bits 87..89 (0)
        base_lo | (hi << 64)
    };

    for lut in [0x80u8, 0x08, 0xa8, 0x2a, 0xe0, 0x28, 0x00, 0xff, 0x96, 0x69] {
        let w75 = make_plop3(lut);
        let (seq, _) = translate_sm75_seq_61(&[w75, exit_75], &[], None)
            .unwrap_or_else(|e| panic!("PLOP3 LUT {lut:#04x} should lower to PSETP: {e:?}"));
        assert_eq!(seq.len(), 2, "single PSETP + EXIT for LUT {lut:#04x}");
        assert_eq!(decode(seq[0]).name, "PSETP");
        assert_eq!((seq[0] >> 3) & 7, 3, "Pd = P3");
        assert_eq!(seq[0] & 7, 7, "nPd = PT");
        for bits in 0u8..8 {
            let p0 = ((bits >> 2) & 1) != 0;
            let p1 = ((bits >> 1) & 1) != 0;
            let p2 = (bits & 1) != 0;
            let vals = [p0, p1, p2, false, false, false, false, true];
            let expected = ((lut >> bits) & 1) != 0;
            let got = eval_psetp(seq[0], &vals);
            assert_eq!(
                got, expected,
                "LUT {lut:#04x} mismatch at (P0={p0},P1={p1},P2={p2}): word=0x{:016x}",
                seq[0]
            );
        }
    }

    // MAJ3 (0xe8) and MUX (0xca) on 3 distinct predicates have no single-PSETP realization -> refuse
    for bad_lut in [0xe8u8, 0xca] {
        let w75 = make_plop3(bad_lut);
        assert!(
            translate_sm75_seq_61(&[w75, exit_75], &[], None).is_err(),
            "non-PSETP 3-input LUT {bad_lut:#04x} must refuse cleanly"
        );
    }
}

/// Bonus local rule A (`lop3_lut__RuIR_RIR` with 3 inputs `Rc != RZ` — PyTorch `gelu` 0x660):
/// `@P1 LOP3.LUT R14, R12, 0x80000000, R19, 0xb8, !PT` lowers to
/// `@P1 MOV32I temp, 0x80000000` + `@P1 LOP3.LUT R14, R12, temp, R19, 0xb8` (`0x5be7098b81810c0e`).
#[test]
fn wave2_lop3_imm_3input_lowers_to_mov32i_plus_lop3() {
    let gelu_lop3: u128 = 0x8000_0000_0c0e_1812u128 | (0x000f_e200_078e_b813u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[gelu_lop3, exit_75], &[], Some((24, 1)))
        .expect("3-input LOP3.LUT with immediate must lower");
    assert_eq!(out.len(), 3, "MOV32I + LOP3.LUT + EXIT");
    assert_eq!(decode(out[0]).name, "MOV32I");
    assert_eq!(out[0] & 0xff, 24);
    assert_eq!((out[0] >> 20) & 0xffff_ffff, 0x8000_0000);
    assert_eq!((out[0] >> 16) & 7, 1, "MOV32I keeps @P1 guard");
    assert_eq!(
        out[1], 0x5be7_098b_8181_0c0e,
        "exact nvdisasm-verified @P1 LOP3.LUT R14, R12, R24, R19, 0xb8"
    );
}

/// Bonus local rule B (`p2r__RsIR_RIR` — PyTorch `rsqrt` 0x440):
/// `P2R R13, PR, RZ, 0x10` lowers to Maxwell `Imm_P2R` `0x38e800000107ff0d` and waits for
/// preceding predicate writers (`ISETP` gets `u >= 13`).
#[test]
fn wave2_p2r_imm_matches_oracle_and_tracks_predicate_stall() {
    // ISETP.GE.AND P4, PT, R7, R2, PT (rsqrt 0x410) -> P2R R13, PR, RZ, 0x10 (rsqrt 0x440)
    let isetp_p4: u128 = 0x0000_0002_0700_720cu128 | (0x000f_e400_03f8_6270u128 << 64);
    let rsqrt_p2r: u128 = 0x0000_0010_ff0d_7803u128 | (0x000f_e400_0000_0000u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, code) = translate_sm75_seq_61(&[isetp_p4, rsqrt_p2r, exit_75], &[], Some((24, 1)))
        .expect("P2R R13, PR, RZ, 0x10 must lower");
    assert_eq!(out.len(), 3, "ISETP + Imm_P2R + EXIT");
    assert_eq!(out[1], 0x38e8_0000_0107_ff0d, "exact Imm_P2R R13, PR, RZ, 0x10");
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    let u_isetp = ctrl0 & 31;
    assert!(u_isetp >= 13, "ISETP -> P2R must stall >= 13 cycles, got {u_isetp}");
}

/// Bonus local rule C (`imad_wide__RCR_RCR` and `imad_hi__RCR_RCR` — `layer_norm` 0x100 & `mul` 0xf0):
/// - `IMAD.WIDE.U32 R2, R4, c[0x0][0x160], RZ` lowers via `Const_MOV + XMAD chain`.
/// - `IMAD.HI.U32 R6, R3, c[0x0][0x170], R2` lowers via `Const_MOV + 4x XMAD + IADD3.RS`.
#[test]
fn wave2_imad_wide_and_hi_cbank_lower_via_xmad() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // layer_norm 0x100: `IMAD.WIDE.U32 R2, R4, c[0x0][0x160], RZ`
    let ln_wide: u128 = 0x0000_5800_0402_7a25u128 | (0x002f_c600_078e_00ffu128 << 64);
    let (out_w, _) = translate_sm75_seq_61(&[ln_wide, exit_75], &[], Some((16, super::pascal::WIDE_CHAIN_POOL)))
        .expect("IMAD.WIDE.U32 const-bank must lower");
    assert_eq!(decode(out_w[0]).name, "Const_MOV", "loads c[0x0][0x140] into s");
    assert_eq!(decode(out_w[1]).name, "XMAD", "starts XMAD wide chain");

    // mul 0xf0: `IMAD.HI.U32 R6, R3, c[0x0][0x170], R2` — in Turing SASS, `Rc` on IMAD.HI is a
    // 64-bit pair `Rc:Rc+1` (`R2:R3`), so `R6 = ((u64(R3)*u64(c) + (u64(R3)<<32 | u64(R2))) >> 32)`.
    // Must compute low+high product, then `IADD RZ.CC, lo, R2` + `IADD.X R6, hi, R3` (matching
    // the sm_61 oracle of `elementwise_kernelILi128ELi2` lines 0x00f0..0x0110!).
    let mul_hi: u128 = 0x0000_5c00_0306_7a27u128 | (0x000f_e200_078e_0002u128 << 64);
    let (out_h, _) = translate_sm75_seq_61(&[mul_hi, exit_75], &[], Some((16, super::pascal::WIDE_CHAIN_POOL)))
        .expect("IMAD.HI.U32 const-bank with 64-bit Rc pair must lower");
    assert_eq!(decode(out_h[0]).name, "Const_MOV");
    let n = out_h.len();
    let iadd_cc = out_h[n - 3];
    let iadd_x = out_h[n - 2];
    assert_eq!(decode(iadd_cc).name, "IADD", "low carry fold IADD RZ.CC, lo, R2");
    assert_eq!(iadd_cc & 0xff, 255, "IADD.CC writes RZ");
    assert_eq!((iadd_cc >> 20) & 0xff, 2, "IADD.CC adds Rc_lo = R2");
    assert_eq!((iadd_cc >> 47) & 1, 1, "IADD.CC sets writeCC");
    assert_eq!(decode(iadd_x).name, "IADD", "high fold IADD.X R6, hi, R3");
    assert_eq!(iadd_x & 0xff, 6, "IADD.X writes Rd = R6");
    assert_eq!((iadd_x >> 20) & 0xff, 3, "IADD.X adds Rc_hi = R3");
    assert_eq!((iadd_x >> 43) & 1, 1, "IADD.X sets xmode");

    // When Rc == RZ (no 64-bit addend), IMAD.HI.U32 lowers directly to Const_MOV + 4x XMAD + IADD3.RS.
    let mul_hi_rz: u128 = 0x0000_5c00_0306_7a27u128 | (0x000f_e200_078e_00ffu128 << 64);
    let (out_rz, _) =
        translate_sm75_seq_61(&[mul_hi_rz, exit_75], &[], Some((16, 4))).expect("IMAD.HI.U32 with Rc=RZ must lower");
    assert_eq!(out_rz.len(), 7, "Const_MOV + 4x XMAD + IADD3.RS + EXIT");
    assert_eq!(decode(out_rz[5]).name, "IADD3");
    assert_eq!(out_rz[5] & 0xff, 6, "IADD3.RS writes Rd=R6");
}

/// Bonus local rule D (`imad_x__RRsI_RRI` zero-product carry consumer — PyTorch `sum`/`mean` 0x1000):
/// `IADD3 R9, P0, R0, -R13, RZ` + `IMAD.X R6, RZ, RZ, -0x1, P0` lowers to
/// `IADD R9.CC, R0, -R13` + `IADD32I.X R6, RZ, -0x1` (`0x1c2ffffffff7ff06`).
#[test]
fn wave2_imad_x_zero_product_imm_lowers_to_iadd32i_x() {
    // Exact PyTorch sum 0xff0 (`IADD3 R9, P0, R0, -R13, RZ`) and 0x1000 (`IMAD.X R6, RZ, RZ, -0x1, P0`)
    let prod: u128 = 0x8000_000d_0009_7210u128 | (0x000f_ca00_07f1_e0ffu128 << 64);
    let cons: u128 = 0xffff_ffff_ff06_7424u128 | (0x000f_e200_000e_06ffu128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[prod, cons, exit_75], &[], None)
        .expect("IMAD.X zero-product immediate carry consumer must lower");
    assert_eq!(out.len(), 3, "IADD.CC + IADD32I.X + EXIT");
    assert_eq!(out[1], 0x1c2f_ffff_fff7_ff06, "exact IADD32I.X R6, RZ, -0x1");
}

/// Bonus local rule E (`lea_lo_noimm__RRR_RRR` carry producer + `lea_hi_noimm_x__RRR_RRR` carry
/// consumer from PyTorch `sum`/`mean` 0x1010-0x1020, and `iadd3_x_noimm__RCR_RCR` single-carry
/// consumer from `layer_norm` 0x170):
/// - `LEA R8, P0, R9, R4, 0x2` + `LEA.HI.X R9, R9, R5, R6, 0x2, P0` ->
///   `LEA R8.CC, R9, R4, 0x2` (`0x5bd7810000470908`) + `LEA.HI.X R9, R9, R5, R6, 0x2` (`0x5bdf034020570909`).
/// - `IADD3.X R13, R31, c[0x0][0x16c], RZ, P1, !PT` -> `IADD.X R13, R31, c[0x0][0x14c]` (`0x4c10080005371f0d`).
#[test]
fn wave2_lea_reg_carry_pair_and_iadd3_x_cbank_lower_to_maxwell_anchors() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // Exact PyTorch sum 0x1010 (`LEA R8, P0, R9, R4, 0x2`) + 0x1020 (`LEA.HI.X R9, R9, R5, R6, 0x2, P0`)
    let lea_lo_cc: u128 = 0x0000_0004_0908_7211u128 | (0x000f_c800_0780_10ffu128 << 64);
    let lea_hi_x: u128 = 0x0000_0005_0909_7211u128 | (0x000f_e200_000f_1406u128 << 64);
    let (out_lea, _) =
        translate_sm75_seq_61(&[lea_lo_cc, lea_hi_x, exit_75], &[], None).expect("LEA reg carry pair must lower");
    assert_eq!(out_lea.len(), 3, "LEA.CC + LEA.HI.X + EXIT");
    assert_eq!(out_lea[0], 0x5bd7_8100_0047_0908, "exact LEA R8.CC, R9, R4, 0x2");
    assert_eq!(out_lea[1], 0x5bdf_0340_2057_0909, "exact LEA.HI.X R9, R9, R5, R6, 0x2");

    // IADD3 R12, P1, R30, R4, RZ (producer of P1) + exact layer_norm 0x170 `IADD3.X R13, R31, c[0x0][0x16c], RZ, P1, !PT`
    let prod_p1: u128 =
        (0x8000_000d_0009_7210u128 | (0x000f_ca00_07f1_e0ffu128 << 64)) & !(7u128 << 81) | (1u128 << 81);
    let ln_iadd3_x: u128 = 0x0000_5b00_1f0d_7a10u128 | (0x000f_e200_00ff_e4ffu128 << 64);
    let (out_iadd, _) = translate_sm75_seq_61(&[prod_p1, ln_iadd3_x, exit_75], &[], None)
        .expect("IADD3.X const-bank single-carry consumer must lower");
    assert_eq!(out_iadd.len(), 3, "IADD.CC + Const_IADD.X + EXIT");
    assert_eq!(
        out_iadd[1], 0x4c10_0800_0537_1f0d,
        "exact IADD.X R13, R31, c[0x0][0x14c]"
    );
}

/// Bonus local rule F (`iadd3_imm__RsIR_RIR` negated carry producer from `sum`/`mean`/`amax` 0x1060
/// and `f2i__Rb_32b` `F2I.FTZ.U32.TRUNC.NTZ` from `layer_norm` 0x260):
/// - `IADD3 R9, P0, -R13, 0x4, RZ` + `IADD3.X R8, RZ, -0x1, RZ, P0, !PT` ->
///   `IADD32I R9.CC, -R13, 0x4` (`0x1d10000000470d09`, anchored by oracle `0x1d10000000470013`)
///   + `IADD32I.X R8, RZ, -0x1` (`0x1c2ffffffff7ff08`).
/// - `F2I.FTZ.U32.TRUNC.NTZ R5, R5` -> `F2I.FTZ.U32.F32.TRUNC R5, R5` (`0x5cb0118000570a05`,
///   anchored by oracle `0x5cb0118000e70a0e`).
#[test]
fn wave2_negated_iadd3_imm_carry_and_f2i_u32_ntz_match_oracle() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // Exact PyTorch sum 0x1060 + 0x1080
    let neg_prod: u128 = 0x0000_0004_0d09_7810u128 | (0x040f_e400_07f1_e1ffu128 << 64);
    let cons_imm: u128 = 0xffff_ffff_ff08_7810u128 | (0x000f_e400_007f_e4ffu128 << 64);
    let (out_sub, _) = translate_sm75_seq_61(&[neg_prod, cons_imm, exit_75], &[], None)
        .expect("negated IADD32I.CC carry producer must lower");
    assert_eq!(out_sub.len(), 3);
    assert_eq!(out_sub[0], 0x1d10_0000_0047_0d09, "exact IADD32I R9.CC, -R13, 0x4");
    assert_eq!(out_sub[1], 0x1c2f_ffff_fff7_ff08, "exact IADD32I.X R8, RZ, -0x1");

    // Exact PyTorch layer_norm 0x260: `F2I.FTZ.U32.TRUNC.NTZ R5, R5`
    let ln_f2i: u128 = 0x0000_0005_0005_7305u128 | (0x000e_2400_0021_f000u128 << 64);
    let (out_f2i, _) = translate_sm75_seq_61(&[ln_f2i, exit_75], &[], None).expect("F2I.FTZ.U32.TRUNC.NTZ must lower");
    assert_eq!(out_f2i.len(), 2);
    assert_eq!(out_f2i[0], 0x5cb0_1180_0057_0a05, "exact F2I.FTZ.U32.F32.TRUNC R5, R5");
}

/// Bonus local rule G (`lea_lo_imm__RuIR_RIR` from `sum`/`mean`/`amax` 0x10d0, and all 7
/// Maxwell global memory widths `U8/S8/U16/S16/32/64/128` on `ldg__sImmOffset`,
/// `stg__sImmOffset`, and uniform `ldg`/`stg` including `layer_norm` 0x390 `LDG.E.128`):
/// - `LEA R9, R11, 0x3, 0x2` -> `LEA_LO_IMM` `0x36d7010000370b09`.
/// - `LDG.E.128.CONSTANT.SYS R4, [R8]` -> `LDG.E.CI.128 R4, [R8]` (`0xeed6a00000070804`),
///   and `LDG.E.U8.SYS R4, [R4.U32+UR4]` -> `IADD.CC + IADD.X + LDG.E.U8`.
#[test]
fn wave2_lea_lo_imm_and_all_ldg_stg_widths_match_oracle() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // Exact PyTorch sum 0x10d0: `LEA R9, R11, 0x3, 0x2`
    let sum_lea_imm: u128 = 0x0000_0003_0b09_7811u128 | (0x000f_e200_078e_10ffu128 << 64);
    let (out_lea, _) =
        translate_sm75_seq_61(&[sum_lea_imm, exit_75], &[], Some((24, 1))).expect("LEA R9, R11, 0x3, 0x2 must lower");
    assert_eq!(out_lea.len(), 2, "LEA_LO_IMM + EXIT");
    assert_eq!(out_lea[0], 0x36d7_0100_0037_0b09, "exact LEA_LO_IMM R9, R11, 0x3, 0x2");

    // Large 32-bit immediate (>20-bit signed): `LEA R9, R11, 0x123456, 0x2` -> MOV32I + LEA_LO_REG
    let big_lea_imm: u128 = 0x0012_3456_0b09_7811u128 | (0x000f_e200_078e_10ffu128 << 64);
    let (out_big, _) = translate_sm75_seq_61(&[big_lea_imm, exit_75], &[], Some((24, 1)))
        .expect("large-imm LEA must lower via MOV32I + LEA_LO_REG");
    assert_eq!(out_big.len(), 3, "MOV32I + LEA_LO_REG + EXIT");
    assert_eq!(decode(out_big[0]).name, "MOV32I");
    assert_eq!(decode(out_big[1]).name, "LEA_LO_REG");

    // Exact layer_norm 0x390: `LDG.E.128.CONSTANT.SYS R4, [R8]`
    let ldg_128: u128 = 0x0000_0000_0804_7381u128 | (0x000e_a200_001e_6d00u128 << 64);
    let (out_128, _) = translate_sm75_seq_61(&[ldg_128, exit_75], &[], None).expect("LDG.E.128 must lower");
    assert_eq!(out_128.len(), 2);
    assert_eq!(out_128[0], 0xeed6_a000_0007_0804, "exact LDG.E.CI.128 R4, [R8]");

    // Uniform U8 load (`ldg_uniform__Ra32` with sz=0 U8, sem=1 WEAK)
    let ldg_u8_u32: u128 = (0x0000_0004_0404_7981u128 | (0x000e_a800_081e_e900u128 << 64)) & !(7u128 << 73);
    let (out_u8, _) = translate_sm75_seq_61(&[ldg_u8_u32, exit_75], &[(4, 10), (5, 11)], Some((24, 2)))
        .expect("LDG.E.U8 [R4.U32+UR4] must lower");
    assert_eq!(out_u8.len(), 4, "IADD.CC + IADD.X + LDG.E.U8 + EXIT");
    assert_eq!(out_u8[2], 0xeed0_2000_0007_1804, "exact LDG.E.U8 R4, [R24]");
}

/// Bonus local rule H (`ISETP.NE/EQ.AND.EX` 64-bit equality chain from `sum`/`mean`/`amax` 0x9bb0,
/// and `STS`/`LDS` X8/X16 shared strides + 64/128-bit widths from `layer_norm` 0x2b10):
/// - `ISETP.NE.AND.EX P0, PT, RZ, c[0x0][0x54c], PT, P0` -> `ISETP.NE.OR P0, PT, RZ, c[0x0][0x52c], P0`.
/// - `@!P1 STS.64 [R9.X8], R4` -> `@!P1 SHL temp, R9, 0x3` + `@!P1 STS.64 [temp], R4`.
#[test]
fn wave2_isetp_ex_ne_eq_and_shared_x8_64bit_lower_to_oracle() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // Exact sum 0xa910: `ISETP.NE.AND.EX P0, PT, RZ, c[0x0][0x54c], PT, P0`
    let sum_isetp_ex: u128 = 0x0001_5300_ff00_7a0cu128 | (0x000f_e400_03f0_5300u128 << 64);
    let (out_ex, _) = translate_sm75_seq_61(&[sum_isetp_ex, exit_75], &[], None)
        .expect("ISETP.NE.AND.EX must lower to Const_ISETP NE.OR");
    assert_eq!(out_ex.len(), 2);
    assert_eq!(decode(out_ex[0]).name, "Const_ISETP");
    assert_eq!((out_ex[0] >> 45) & 3, 1, "bopopt = OR (1) for NE.EX");
    assert_eq!((out_ex[0] >> 39) & 7, 0, "Pa = P0 (from Pr)");
    assert_eq!((out_ex[0] >> 49) & 7, 5, "ICmpAll = NE (5)");

    // Exact layer_norm 0x2b10: `@!P1 STS.64 [R9.X8], R4`
    let ln_sts_x8: u128 = 0x0000_0004_0900_9388u128 | (0x000f_e800_0000_8a00u128 << 64);
    let (out_sts, _) =
        translate_sm75_seq_61(&[ln_sts_x8, exit_75], &[], Some((24, 1))).expect("@!P1 STS.64 [R9.X8], R4 must lower");
    assert_eq!(out_sts.len(), 3, "SHL(3) + STS.64 + EXIT");
    assert_eq!(out_sts[0], 0x3848_0000_0039_0918, "@!P1 SHL R24, R9, 0x3");
    assert_eq!(out_sts[1], 0xef5d_0000_0009_1804, "@!P1 STS.64 [R24], R4");
}

/// Bonus local rule I (`membar_` `MEMBAR.SC.GPU` from `sum`/`mean`/`amax` 0xaa50 and
/// unscaled 64/128-bit `lds__uImmOffset` / `lds__sImmOffset` / `sts__*` from `layer_norm` 0x2f50):
/// - `MEMBAR.SC.GPU` -> `MEMBAR.GL.IVALLD` (`0xef98000000070101`, anchored by `sm61_oracle.py`).
/// - `LDS.U.64 R4, [RZ]` (`lds__uImmOffset` `sz=13`) -> `LDS.U.64 R4, [RZ]` (`0xef4d10000007ff04`).
#[test]
fn wave2_membar_gpu_sys_and_unscaled_lds_64_match_oracle() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // Exact sum 0xaa50: `MEMBAR.SC.GPU`
    let sum_membar: u128 = 0x0000_0000_0000_7992u128 | (0x000f_ea00_0000_2000u128 << 64);
    let (out_mb, _) = translate_sm75_seq_61(&[sum_membar, exit_75], &[], None).expect("MEMBAR.SC.GPU must lower");
    assert_eq!(out_mb.len(), 2);
    assert_eq!(out_mb[0], 0xef98_0000_0007_0101, "exact MEMBAR.GL.IVALLD");

    // Exact layer_norm 0x2f50: `LDS.U.64 R4, [RZ]`
    let ln_lds64: u128 = 0x0000_0000_ff04_7984u128 | (0x000e_6400_0000_1a00u128 << 64);
    let (out_lds, _) = translate_sm75_seq_61(&[ln_lds64, exit_75], &[], None).expect("LDS.U.64 [RZ] must lower");
    assert_eq!(out_lds.len(), 2);
    assert_eq!(out_lds[0], 0xef4d_1000_0007_ff04, "exact LDS.U.64 R4, [RZ]");
}

/// Regression caught on real GTX 1070 (`mul_bcast_f32` IntDivider): `shf__RCR_RCR`
/// (`SHF.R.U32.HI R7, RZ, c[0x0][0x174], R6`) loaded the shift count into a pool temp `rt`,
/// then delegated to `lower_shf` which only branched to register-shift for `"shf__RRR_RRR"` —
/// causing `"shf__RCR_RCR"` to emit `Imm_SHR R7, R6, 0x0` (shifting by immediate 0 instead of
/// `rt`!). Must emit `Const_MOV rt, c[0x0][0x154]` + register `SHR R7, R6, rt`.
#[test]
fn wave2_shf_cbank_uses_register_shift_not_imm_zero() {
    let mul_shf: u128 = 0x0000_5d00_ff07_7a19u128 | (0x000f_c800_0001_1606u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, _) =
        translate_sm75_seq_61(&[mul_shf, exit_75], &[], Some((24, 1))).expect("SHF.R.U32.HI const-bank must lower");
    assert_eq!(out.len(), 3, "Const_MOV + register SHR + EXIT");
    assert_eq!(decode(out[0]).name, "Const_MOV");
    assert_eq!(out[0] & 0xff, 24, "loads shift count into temp R24");
    assert_eq!(
        decode(out[1]).name,
        "SHR",
        "must emit register SHR (not Imm_SHR 0x0!): got 0x{:016x}",
        out[1]
    );
    assert_eq!(out[1] & 0xff, 7, "writes R7");
    assert_eq!((out[1] >> 8) & 0xff, 6, "shifts R6");
    assert_eq!((out[1] >> 20) & 0xff, 24, "shift amount read from temp R24");
}

/// Regression caught on real GTX 1070 (`mul_bcast_f32` IntDivider remainder `0x130`
/// `IMAD R4, R4, c[0x0][0x16c], R3`): when `Rd == Ra`, `lower_imad_xmad` emitted
/// `XMAD R4, R4, c[0x0][0x14c], R3` which overwrote `R4.H1` before `XMAD.PSL.CBCC` read
/// `R4.H1` (turning negative quotient `-1 = 0xffffffff` into garbage!). Must compute into a
/// pool temp first so `Ra` (`R4`) stays intact until `XMAD.PSL.CBCC` reads `R4.H1`.
#[test]
fn wave2_imad_rcr_preserves_ra_when_rd_equals_ra() {
    let mul_imad: u128 = 0x0000_5b00_0404_7a24u128 | (0x000f_c800_078e_0203u128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[mul_imad, exit_75], &[], Some((24, 2)))
        .expect("IMAD R4, R4, c[0x0][0x16c], R3 must lower");
    // Nothing before the final MOV/writeback may overwrite R4 (Ra) before XMAD.PSL.CBCC reads R4.H1.
    let psl_idx = out
        .iter()
        .position(|&w| decode(w).name == "XMAD" && ((w >> 36) & 1) == 1)
        .expect("must contain XMAD.PSL.CBCC");
    for &w in &out[..psl_idx] {
        assert_ne!(
            w & 0xff,
            4,
            "imad__RCR_RCR overwrote Ra=R4 before XMAD.PSL.CBCC read R4.H1: 0x{w:016x}"
        );
    }
    assert_eq!(out[psl_idx] & 0xff, 24, "XMAD.PSL.CBCC writes pool temp R24");
    assert_eq!(decode(out[psl_idx + 1]).name, "MOV", "final MOV copies result to R4");
    assert_eq!(out[psl_idx + 1] & 0xff, 4, "final MOV writes Rd=R4");
}

/// The even-address refusal is the plain word's, not the uniform word's (the merge round's
/// fail-first: the break round's check, put into the builder the two lowerings share, refused
/// the uniform word too - 124 functions of the torch capture that the wave-2 tree translated,
/// e.g. the bool kernels and PyTorch `gelu` backward, with `[R5.U32+UR4]`-style addresses).
/// - `LDG.E.SYS R4, [R5.U32+UR4]` (PyTorch `mul` 0x1070, the 32-bit offset index in R5 instead
///   of R4) lowers: `IADD R24.CC, R5, R10; IADD.X R25, RZ, R11; LDG.E R4, [R24]` - the address
///   the word names is the pool pair, even, and R5 is a 32-bit index any register may hold.
/// - `LDG.E.CI.U8 R4, [R5]` (the plain word, PyTorch `layer_norm` 0x390 at the U8 width, the
///   address pair at an odd register - which Turing allows and the GP104 does not) refuses;
///   the same word at `[R4]` lowers to `0xeed0a00000070404`.
#[test]
fn wave2_even_address_refusal_is_the_plain_word_not_the_uniform_offset() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // the uniform word: the offset index in R5
    let ldg_u32_odd: u128 = 0x0000_0004_0504_7981u128 | (0x000e_a800_081e_e900u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[ldg_u32_odd, exit_75], &[(4, 10), (5, 11)], Some((24, 2)))
        .expect("LDG.E [R5.U32+UR4] must lower: R5 is the 32-bit offset index, not an address pair");
    assert_eq!(out.len(), 4, "IADD.CC + IADD.X + LDG.E + EXIT");
    assert_eq!(out[0], 0x5c10_8000_00a7_0518, "IADD R24.CC, R5, R10");
    assert_eq!(out[1], 0x5c10_0800_00b7_ff19, "IADD.X R25, RZ, R11");
    assert_eq!(out[2], 0xeed4_2000_0007_1804, "LDG.E R4, [R24]");

    // the plain word at the U8 width: sz (bits 73..75) cleared, the address in R5 / R4
    let high_u8 = (0x000e_a200_001e_6d00u128 << 64) & !(7u128 << 73);
    let ldg_u8_r5: u128 = 0x0000_0000_0504_7381u128 | high_u8;
    let err = translate_sm75_seq_61(&[ldg_u8_r5, exit_75], &[], None)
        .expect_err("a plain LDG.E.U8 with its address pair at an odd register must refuse");
    assert!(
        format!("{err:?}").contains("address register R5 is not even-aligned"),
        "{err:?}"
    );
    let ldg_u8_r4: u128 = 0x0000_0000_0404_7381u128 | high_u8;
    let (out, _) = translate_sm75_seq_61(&[ldg_u8_r4, exit_75], &[], None).expect("LDG.E.CI.U8 R4, [R4] lowers");
    assert_eq!(out.len(), 2, "LDG.E.CI.U8 + EXIT");
    assert_eq!(out[0], 0xeed0_a000_0007_0404, "exact LDG.E.CI.U8 R4, [R4]");
}

/// The guard's inversion on the words the break round did not reach (the merge round's GTX
/// 1070 finding): PyTorch's `expm1` computes `k` with `@!P1 FADD R13, R13, -1` and undoes it
/// with `@!P1 FADD R12, R12, R12`; the first word came out `@P1`, so the kernel decremented
/// where it should not and never doubled - exp(x)/2 - 1 for every input, and a fault on the
/// 6389-element shape (the vectorized kernel, which only the merged tree translated: 28
/// translated kernels carry such a word). The same hole was in the constant-bank MOV and in
/// FRND (no word under an inverted guard reaches them in the capture today); the immediate
/// ISETP already refused its inverted guard, and the two uniform paths now refuse theirs.
/// - `@!P0 MOV R1, c[0x0][0x28]` (PyTorch `expm1` 0x0 under the guard): bits [19:16] = 8
/// - `@!P1 FADD R13, R13, -1` (PyTorch `expm1` 0x4b0): bits [19:16] = 9
/// - `@!P0 FRND R0, R0` (PyTorch `expm1` 0x2020 under the guard): bits [19:16] = 8
///
/// Each is the unguarded word with those bits alone different (the oracle carries the guard at
/// [16..18] and its inversion at [19] on these classes: `@P2 FADD R9, R7, -1` =
/// 0x3958003f80020709, `@P2 F2F.F32.F32.ROUND R8, R7` = 0x5ca8040000720a08, `@!P0 STG.E [R2],
/// R0` = 0xeedc200000080200).
#[test]
fn negated_guard_preserved_on_mov_const_fadd_imm_and_frnd() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let mov_r1: u128 = 0x000f_e400_0000_0f00_0000_0a00_0001_7a02; // MOV R1, c[0x0][0x28]
    let fadd_np1: u128 = 0x000f_e400_0000_0000_bf80_0000_0d0d_9421; // @!P1 FADD R13, R13, -1
    let frnd_r0: u128 = 0x000e_6400_0020_1000_0000_0000_0000_7307; // FRND R0, R0
    let np0 = |w: u128| (w & !(7u128 << 12)) | (1 << 15); // the guard @!P0: Pg = 0, Pg@not = 1
    let (guarded, _) = translate_sm75_seq_61(&[np0(mov_r1), fadd_np1, np0(frnd_r0), exit_75], &[], None)
        .expect("the guarded words lower");
    assert_eq!(guarded.len(), 4, "MOV + FADD + FRND + EXIT");
    let (plain, _) = translate_sm75_seq_61(&[mov_r1, fadd_np1 & !(1 << 15), frnd_r0, exit_75], &[], None)
        .expect("the unguarded words lower");
    assert_eq!(plain.len(), 4);
    for (k, want, plain_guard) in [(0usize, 8u64, 7u64), (1, 9, 1), (2, 8, 7)] {
        assert_eq!(
            (guarded[k] >> 16) & 0xf,
            want,
            "word {k} must keep the inverted guard (bits [19:16]): 0x{:016x}",
            guarded[k]
        );
        assert_eq!(
            (plain[k] >> 16) & 0xf,
            plain_guard,
            "the unguarded word {k}: 0x{:016x}",
            plain[k]
        );
        assert_eq!(
            guarded[k] & !0xf_0000,
            plain[k] & !0xf_0000,
            "word {k} differs in the guard alone"
        );
    }

    // the uniform paths refuse an inverted uniform guard rather than drop it: `ULDC UR4,
    // c[0x0][0x168]` (k_basic warp_sum 0x190) and `UMOV UR4, URZ` (k_basic.129 mathk 0x1b0)
    let uldc: u128 = 0x000f_e400_0000_0a00_0000_5a00_0004_7ab9;
    let err = translate_sm75_seq_61(&[np0(uldc), exit_75], &[(4, 8)], None)
        .expect_err("an inverted uniform guard on ULDC must refuse");
    assert!(format!("{err:?}").contains("inverts its uniform guard"), "{err:?}");
    let (out, _) = translate_sm75_seq_61(&[uldc, exit_75], &[(4, 8), (5, 9)], None).expect("ULDC lowers unguarded");
    assert_eq!(out.len(), 3, "the 64-bit ULDC is two constant MOVs, then EXIT");
    // `UMOV UR4, URZ`: k_basic.129 mathk 0x1b0
    let umov: u128 = 0x000f_e200_0800_0000_0000_003f_0004_7c82;
    let err = translate_sm75_seq_61(&[np0(umov), exit_75], &[(4, 8)], None)
        .expect_err("an inverted uniform guard on UMOV must refuse");
    assert!(format!("{err:?}").contains("inverts its uniform guard"), "{err:?}");
}

/// Helper for the guard-inversion audit: decode every emitted 64-bit sm_61 word with
/// `Decoder::new(61)` and assert that every word carrying a decoded `Pg` / `Pg@not`
/// operand has `Pg == want_pg` and `Pg@not == want_pg_not`.
fn assert_decoded_guard61(words: &[u64], want_pg: u32, want_pg_not: u32, label: &str) {
    use vf_tables::pascal::SM61_OP_NAMES;
    assert!(!words.is_empty(), "{label}: no emitted words");
    let mut dec61 = Decoder::new(61);
    for (idx, &w) in words.iter().enumerate() {
        let d = dec61
            .decode(u128::from(w))
            .unwrap_or_else(|| panic!("{label}: word[{idx}] 0x{w:016x} did not decode as sm_61"));
        let pg = d
            .ops
            .iter()
            .find(|&&(id, _)| SM61_OP_NAMES[id as usize] == "Pg")
            .map(|&(_, v)| v);
        let pg_not = d
            .ops
            .iter()
            .find(|&&(id, _)| SM61_OP_NAMES[id as usize] == "Pg@not")
            .map(|&(_, v)| v);
        if let Some(got_pg) = pg {
            assert_eq!(
                got_pg, want_pg,
                "{label}: word[{idx}] ({}) 0x{w:016x} decoded Pg={got_pg}, want {want_pg}",
                d.name
            );
        }
        if let Some(got_not) = pg_not {
            assert_eq!(
                got_not, want_pg_not,
                "{label}: word[{idx}] ({}) 0x{w:016x} decoded Pg@not={got_not}, want {want_pg_not}",
                d.name
            );
        }
    }
}

/// Find the first sm_75 instruction word of class `class_name` across a list of cubins.
fn find_sm75_class(cubins: &[&[u8]], class_name: &str) -> u128 {
    let mut dec = Decoder::new(75);
    for &cubin in cubins {
        let elf = Elf::parse(cubin).unwrap();
        for s in &elf.sections {
            if s.name.starts_with(".text.") && s.stype == 1 {
                for &chunk in s.data.as_chunks::<16>().0 {
                    let w = u128::from_le_bytes(chunk);
                    if let Some(d) = dec.decode(w)
                        && d.name == class_name
                    {
                        return w;
                    }
                }
            }
        }
    }
    panic!("class {class_name} not found in test cubins");
}

/// Guard-inversion audit part 1: mechanically drive ALL 208 pre-computed sm_61 rules in
/// `SM61_RULES` with `Pg = 2, Pg@not = 1` (bit 15 set) and `Pg = 2, Pg@not = 0` (bit 15 clear),
/// verifying that every rule transfers bit 15 -> bit 19 (and decoded `Pg@not` == 1 whenever the
/// synthesized input forms a legal sm_61 word).
#[test]
fn guard_inversion_audit_every_sm61_rule() {
    use vf_tables::classes::SM75_CLASSES;
    use vf_tables::pascal::{SM61_OP_NAMES, SM61_RULE_ALLOWED, SM61_RULE_ALLOWED_VALUES, SM61_RULES};
    let mut dec61 = Decoder::new(61);
    let mut checked = 0usize;
    let mut decoded_count = 0usize;
    for (rule_idx, r) in SM61_RULES.iter().enumerate() {
        let base_word: u128 = SM75_CLASSES
            .iter()
            .find(|c| c.0 == r.0)
            .map(|c| (u128::from(c.4) << 64) | u128::from(c.3))
            .unwrap_or(0);
        let mut word = base_word;
        let allowed = &SM61_RULE_ALLOWED[r.6 as usize..(r.6 + r.7) as usize];
        for &(fid, values_offset) in allowed {
            let v = SM61_RULE_ALLOWED_VALUES[values_offset as usize];
            if v != 0xFFFF_FFFF {
                word = crate::field::put61(fid, word, u64::from(v));
            }
        }
        // Indexed bank-0 LDC refuses offsets < 0x160; populate a valid parameter-bank offset 0x160.
        if r.0.starts_with("ldc__") {
            word = (word & !(0xffffu128 << 38)) | (0x160u128 << 38);
        }
        let pos_word = (word & !(0xfu128 << 12)) | (2u128 << 12);
        let neg_word = pos_word | (1u128 << 15);
        let out_pos = match crate::rule::apply_61(rule_idx, pos_word, &|u| Some(16 + u), &|q| Some((q + 1) % 7)) {
            crate::rule::Applied::Word(w) => w as u64,
            other => panic!("SM61_RULES[{rule_idx}] {} -> {} pos failed: {other:?}", r.0, r.1),
        };
        let out_neg = match crate::rule::apply_61(rule_idx, neg_word, &|u| Some(16 + u), &|q| Some((q + 1) % 7)) {
            crate::rule::Applied::Word(w) => w as u64,
            other => panic!("SM61_RULES[{rule_idx}] {} -> {} neg failed: {other:?}", r.0, r.1),
        };
        assert_eq!(
            out_pos ^ out_neg,
            1u64 << 19,
            "SM61_RULES[{rule_idx}] {} -> {}: flipping bit 15 must flip bit 19 alone (pos=0x{out_pos:016x}, neg=0x{out_neg:016x})",
            r.0,
            r.1
        );
        assert_eq!(
            (out_neg >> 19) & 1,
            1,
            "SM61_RULES[{rule_idx}] {} -> {}: bit 19 must be 1",
            r.0,
            r.1
        );
        if let Some(d) = dec61.decode(u128::from(out_neg)) {
            let pg_not = d
                .ops
                .iter()
                .find(|&&(id, _)| SM61_OP_NAMES[id as usize] == "Pg@not")
                .map(|&(_, v)| v);
            assert_eq!(
                pg_not,
                Some(1),
                "SM61_RULES[{rule_idx}] {} -> {}: decoded Pg@not={pg_not:?} (word 0x{out_neg:016x})",
                r.0,
                r.1
            );
            decoded_count += 1;
        }
        checked += 1;
    }
    assert_eq!(checked, SM61_RULES.len(), "every SM61 rule must be audited");
    assert!(
        decoded_count > 140,
        "expected most rules to decode cleanly, got {decoded_count}"
    );
}

/// Same as `translate_sm75_seq_61`, with explicit `(UPn -> Pn)` uniform-predicate stand-ins
/// populated across all instructions so `@[!]UPn` lowerings can be tested cleanly.
fn translate_sm75_seq_61_with_upreds(
    words: &[u128],
    uniform_homes: &[(u32, u32)],
    upreds: &[(u32, u32)],
    pool: Option<(u32, u32)>,
) -> Result<(Vec<u64>, Vec<u8>), super::Refused> {
    use std::collections::HashMap;
    let mut bytes = Vec::with_capacity(words.len() * 16);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut dec75 = Decoder::new(75);
    let mut dec61 = Decoder::new(61);
    let fd = super::parse::parse_function(&mut dec75, "synth_audit", &bytes, 32, vec![])?;
    let mut predicates = super::context::stand_ins(&fd)?;
    for &(up, p) in upreds {
        for idx in 0..words.len() {
            predicates.stand.insert((up, idx), p);
        }
    }
    let place: HashMap<u32, u32> = uniform_homes.iter().copied().collect();
    let hold_at: HashMap<u32, u32> = HashMap::new();
    let res = super::function::translate_function(
        61,
        &mut dec61,
        &fd,
        &predicates,
        &place,
        pool,
        None,
        None,
        None,
        None,
        None,
        32,
        None,
        HashMap::new(),
        HashMap::new(),
        false,
        false,
        &hold_at,
        None,
    )?;
    let code = res.code;
    let mut out = Vec::new();
    for b in 0..code.len() / 32 {
        let ctrl = u64::from_le_bytes(code[b * 32..b * 32 + 8].try_into().unwrap());
        for k in 0..3 {
            let w = u64::from_le_bytes(code[b * 32 + 8 * (k + 1)..b * 32 + 8 * (k + 2)].try_into().unwrap());
            let u = (ctrl >> (21 * k)) & 31;
            if w == 0x50b0_0000_0007_0f00 && u == 0 {
                continue;
            }
            out.push(w);
        }
    }
    Ok((out, code))
}

/// Guard-inversion audit part 2: fail-first tests for all findings uncovered by the
/// mechanical audit across `instruction.rs`, `pascal.rs`, and `matrix.rs`.
#[test]
fn guard_inversion_audit_findings() {
    use vf_tables::pascal::SM61_OP_NAMES;
    const TENSOR_135: &[u8] = include_bytes!("../../../../tests/kernels/k_tensor.135.sm75.cubin");
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let set_guard = |w: u128, pg: u32, pg_not: u32| -> u128 {
        (w & !(0xfu128 << 12)) | ((u128::from(pg) & 7) << 12) | ((u128::from(pg_not) & 1) << 15)
    };
    let mut failures: Vec<String> = Vec::new();
    let mut check_guard = |words: &[u64], want_pg: u32, want_pg_not: u32, label: &str| {
        let mut dec61 = Decoder::new(61);
        for (idx, &w) in words.iter().enumerate() {
            let Some(d) = dec61.decode(u128::from(w)) else {
                failures.push(format!("{label}: word[{idx}] 0x{w:016x} did not decode"));
                continue;
            };
            let pg = d
                .ops
                .iter()
                .find(|&&(id, _)| SM61_OP_NAMES[id as usize] == "Pg")
                .map(|&(_, v)| v);
            let pg_not = d
                .ops
                .iter()
                .find(|&&(id, _)| SM61_OP_NAMES[id as usize] == "Pg@not")
                .map(|&(_, v)| v);
            if pg != Some(want_pg) || pg_not != Some(want_pg_not) {
                failures.push(format!(
                    "{label}: word[{idx}] ({}) 0x{w:016x} got Pg={pg:?} Pg@not={pg_not:?}, want ({want_pg}, {want_pg_not})",
                    d.name
                ));
            }
        }
    };

    // Finding 1: `red_uniform__RaRZ` dropped Pg@not on both IADD3 address copies.
    let red_u = find_sm75_class(&[CORPUS_135], "red_uniform__RaRZ");
    let (out, _) = translate_sm75_seq_61(&[set_guard(red_u, 1, 1), exit_75], &[(4, 10), (5, 11)], Some((20, 2)))
        .expect("red_uniform__RaRZ under @!P1 must lower");
    check_guard(&out[..3], 1, 1, "Finding 1 (red_uniform__RaRZ @!P1)");

    // Finding 2: `bar__SYNC_II_optionalCount_II` OR'd `guard` onto 0xef98_0000_0007_0000,
    // turning MEMBAR.CTA's guard into @!PT (Pg=7, Pg@not=1) instead of @!P1.
    let bar_sync = find_sm75_class(&[CORPUS_135], "bar__SYNC_II_optionalCount_II");
    let (out, _) =
        translate_sm75_seq_61(&[set_guard(bar_sync, 1, 1), exit_75], &[], None).expect("bar.sync under @!P1 lowers");
    check_guard(&out[..2], 1, 1, "Finding 2 (bar__SYNC @!P1)");

    // Finding 3: `uiadd3__URsIUR_RIR` (non-carry) dropped UPg@not AND failed to map UPg via ctx.p.
    // Map UP0 -> P1 so both inversion and mapping are checked simultaneously.
    let uiadd3_plain = find_sm75_class(&[CORPUS_129], "uiadd3__URsIUR_RIR");
    let uiadd3_np = set_guard((uiadd3_plain & !(7u128 << 81)) | (7u128 << 81), 0, 1);
    let (out, _) = translate_sm75_seq_61_with_upreds(
        &[uiadd3_np, exit_75],
        &[(0, 6), (1, 7), (4, 8), (5, 9), (6, 10), (7, 11)],
        &[(0, 1)],
        None,
    )
    .expect("uiadd3__URsIUR_RIR under @!UP0 must lower");
    check_guard(&out[..1], 1, 1, "Finding 3 (uiadd3__URsIUR_RIR @!UP0 -> P1)");

    // Finding 4a/4b: `uiadd3` carry producer + `uiadd3_x` carry consumer passed raw UPg instead of ctx.p.
    let uiadd3_cc = find_sm75_class(&[CORPUS_129], "uiadd3__URsIUR_RIR");
    let uiadd3_x = find_sm75_class(&[CORPUS_129], "uiadd3_x__URURUR_URURUR");
    let uiadd3_cc_g = set_guard((uiadd3_cc & !(7u128 << 81)) | (1u128 << 81), 0, 1);
    let uiadd3_x_g = set_guard((uiadd3_x & !(7u128 << 87)) | (1u128 << 87), 0, 1);
    let (out_c, _) = translate_sm75_seq_61_with_upreds(
        &[uiadd3_cc_g, uiadd3_x_g, exit_75],
        &[(0, 6), (1, 7), (4, 8), (5, 9), (6, 10), (7, 11)],
        &[(0, 1)],
        None,
    )
    .expect("uiadd3/uiadd3_x carry pair under @!UP0 must lower");
    check_guard(&out_c[..2], 1, 1, "Finding 4a/4b (uiadd3+uiadd3_x carry @!UP0 -> P1)");

    // Finding 4c: `umov__UR` with positive `@UP0` (UP0 mapped to P1).
    let umov_u: u128 = 0x000f_e200_0800_0000_0000_003f_0004_7c82;
    let umov_p0 = set_guard(umov_u, 0, 0);
    let (out_u, _) = translate_sm75_seq_61_with_upreds(
        &[umov_p0, exit_75],
        &[(0, 6), (1, 7), (4, 8), (5, 9), (6, 10), (7, 11)],
        &[(0, 1)],
        None,
    )
    .expect("umov__UR under @UP0 must lower");
    check_guard(&out_u[..1], 1, 0, "Finding 4c (umov__UR @UP0 -> P1)");

    // Finding 7: `bmov_clear__Rd` under `@!P1` preserves guard on its emitted NOP.
    let bmov = find_sm75_class(&[CORPUS_135], "bmov_clear__Rd");
    let (out_b, _) =
        translate_sm75_seq_61(&[set_guard(bmov, 1, 1), exit_75], &[], None).expect("bmov_clear under @!P1 lowers");
    check_guard(&out_b[..1], 1, 1, "Finding 7 (bmov_clear__Rd @!P1)");

    // Finding 5: unreachable `@!PT BSSY` and unreachable `@!P1 BSYNC` must refuse.
    let dead_bssy = set_guard(sm75_bssy(0, 1, 2), 7, 1);
    if translate_sm75_seq_61(&[exit_75, dead_bssy, exit_75], &[], None).is_ok() {
        failures.push("Finding 5a: unreachable @!PT BSSY unexpectedly succeeded".into());
    }
    let dead_bsync = set_guard(sm75_bsync(0), 1, 1);
    if translate_sm75_seq_61(&[exit_75, dead_bsync, exit_75], &[], None).is_ok() {
        failures.push("Finding 5b: unreachable @!P1 BSYNC unexpectedly succeeded".into());
    }

    // Finding 6: predicated `@!P1 HMMA` on target_sm == 61 must refuse with "under a predicate".
    let hmma = find_sm75_class(&[TENSOR_135], "hmma_x8_");
    match translate_sm75_seq_61(&[set_guard(hmma, 1, 1), exit_75], &[], Some((20, 64))) {
        Err(e) if e.0.contains("under a predicate") => {}
        other => failures.push(format!(
            "Finding 6: predicated @!P1 HMMA on sm_61 expected 'under a predicate' refusal, got {other:?}"
        )),
    }

    assert!(
        failures.is_empty(),
        "guard-inversion audit findings failed ({}):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

/// Guard-inversion audit part 3: mechanically drive every remaining hand-written sm_61
/// lowering path across `instruction.rs`, `pascal.rs`, and `finish.rs` with an inverted
/// guard (`@!P1` or `@!UP0 -> P1`) and assert decoded `Pg` and `Pg@not == 1` on every
/// emitted sm_61 word carrying a predicate field (or clean refusal where the Maxwell word
/// cannot carry an inverted guard).
#[test]
fn guard_inversion_audit_every_hand_lowering() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let nop_75: u128 = 0x0000_0000_0000_7918u128 | (0x000f_c000_0000_0000u128 << 64);
    let set_guard = |w: u128, pg: u32, pg_not: u32| -> u128 {
        (w & !(0xfu128 << 12)) | ((u128::from(pg) & 7) << 12) | ((u128::from(pg_not) & 1) << 15)
    };
    let np1 = |w: u128| set_guard(w, 1, 1);

    // 1. MUFU (plain RCP) & MUFU.EX2 (RRO.EX2 + MUFU.EX2)
    let mufu_rcp = find_sm75_class(&[CORPUS_135], "mufu__RRR_RR");
    let mufu_rcp = (mufu_rcp & !(0xfu128 << 74)) | (4u128 << 74); // mufuop=4 (RCP)
    let (out, _) = translate_sm75_seq_61(&[np1(mufu_rcp), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "MUFU.RCP @!P1");
    let mufu_ex2 = (mufu_rcp & !(0xfu128 << 74)) | (2u128 << 74); // mufuop=2 (EX2)
    let (out, _) = translate_sm75_seq_61(&[np1(mufu_ex2), exit_75], &[], None).unwrap();
    assert_eq!(out.len(), 3, "RRO.EX2 + MUFU.EX2 + EXIT");
    assert_decoded_guard61(&out[..2], 1, 1, "MUFU.EX2 (RRO+MUFU) @!P1");

    // 2. imad_wide__RRC_RRC (both shift-pair branch via MOV R5, 4 and XMAD chain branch)
    let mov_r5_4 = records(CORPUS_135, "saxpy")[0x60 / 16];
    let wide_rrc = records(CORPUS_135, "saxpy")[0x70 / 16];
    let (out, _) = translate_sm75_seq_61(&[mov_r5_4, np1(wide_rrc), exit_75], &[], Some((16, 10))).unwrap();
    assert_decoded_guard61(&out[1..out.len() - 1], 1, 1, "imad_wide__RRC_RRC shift-pair @!P1");
    let (out, _) = translate_sm75_seq_61(&[np1(wide_rrc), exit_75], &[], Some((16, 10))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad_wide__RRC_RRC XMAD-chain @!P1");

    // 3. Carry producers & consumers (IADD3 RCR/RRR/imm, LEA lo RCR/RRR/imm small+big, LEA hi RRR/RCR,
    //    IMAD.X RRC/RRsI/RRR, IADD3.X RRR/RUR/RCR/imm, LEA.HI.X RCR/RRR/SX32)
    let prod_rrc_iadd = find_sm75_class(&[CORPUS_135], "iadd3_noimm__RCR_RCR") & !(7u128 << 81); // Pu=P0
    let cons_imad_rrc = find_sm75_class(&[CORPUS_135], "imad_x__RRC_RRC") & !(7u128 << 87); // Pp=P0
    let (out, _) = translate_sm75_seq_61(&[np1(prod_rrc_iadd), np1(cons_imad_rrc), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "carry iadd3_noimm__RCR_RCR + imad_x__RRC_RRC @!P1");

    let prod_rrr: u128 = 0x8000_000d_0009_7210u128 | (0x000f_ca00_07f1_e0ffu128 << 64);
    let cons_imad_imm: u128 = 0xffff_ffff_ff06_7424u128 | (0x000f_e200_000e_06ffu128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(prod_rrr), np1(cons_imad_imm), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "carry iadd3_noimm__RRR_RRR + imad_x__RRsI_RRI @!P1");

    let neg_prod: u128 = 0x0000_0004_0d09_7810u128 | (0x040f_e400_07f1_e1ffu128 << 64);
    let cons_imm: u128 = 0xffff_ffff_ff08_7810u128 | (0x000f_e400_007f_e4ffu128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(neg_prod), np1(cons_imm), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "carry iadd3_imm__RsIR_RIR + iadd3_x_imm__RIR_RIR @!P1");

    let lea_lo_cc: u128 = 0x0000_0004_0908_7211u128 | (0x000f_c800_0780_10ffu128 << 64);
    let lea_hi_x: u128 = 0x0000_0005_0909_7211u128 | (0x000f_e200_000f_1406u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(lea_lo_cc), np1(lea_hi_x), exit_75], &[], None).unwrap();
    assert_decoded_guard61(
        &out[..2],
        1,
        1,
        "carry lea_lo_noimm__RRR_RRR + lea_hi_noimm_x__RRR_RRR @!P1",
    );

    let prod_p1: u128 = (prod_rrr & !(7u128 << 81)) | (1u128 << 81);
    let ln_iadd3_x: u128 = 0x0000_5b00_1f0d_7a10u128 | (0x000f_e200_00ff_e4ffu128 << 64);
    let (out, _) = translate_sm75_seq_61(
        &[set_guard(prod_p1, 2, 1), set_guard(ln_iadd3_x, 2, 1), exit_75],
        &[],
        None,
    )
    .unwrap();
    assert_decoded_guard61(&out[..2], 2, 1, "carry iadd3_x_noimm__RCR_RCR @!P2");

    let lea_lo_rcr = find_sm75_class(&[CORPUS_135], "lea_lo_noimm__RCR_RCR") & !(7u128 << 81);
    let lea_hi_x_rcr = find_sm75_class(&[CORPUS_135], "lea_hi_noimm_x__RCR_RCR") & !(7u128 << 87);
    let (out, _) = translate_sm75_seq_61(&[np1(lea_lo_rcr), np1(lea_hi_x_rcr), exit_75], &[], None).unwrap();
    assert_decoded_guard61(
        &out[..2],
        1,
        1,
        "carry lea_lo_noimm__RCR_RCR + lea_hi_noimm_x__RCR_RCR @!P1",
    );

    // `lower_lea_lo_imm` carry-producing form (`write_cc = 1`) directly:
    let lea_lo_imm_cc_w = super::pascal::lower_lea_lo_imm(9, 11, 1, 1, 3, 2, 0, 1);
    assert_decoded_guard61(&[lea_lo_imm_cc_w], 1, 1, "lower_lea_lo_imm write_cc=1 @!P1");

    let lea_hi_rcr_cc = (0x0000_5800_0000_7a11u128 | (0x000f_e200_078f_10ffu128 << 64)) & !(7u128 << 81);
    let (out, _) = translate_sm75_seq_61(&[np1(lea_hi_rcr_cc), np1(cons_imm), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "carry lea_hi_noimm__RCR_RCR @!P1");

    let sx32_x = find_sm75_class(&[CORPUS_135], "lea_hi_noimm_sx32_x__RRR_RRR") & !(7u128 << 87);
    let (out, _) = translate_sm75_seq_61(&[np1(prod_rrr), np1(sx32_x), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..3], 1, 1, "carry lea_hi_noimm_sx32_x__RRR_RRR @!P1");

    let iadd3_x_rrr = find_sm75_class(&[CORPUS_135], "iadd3_x_noimm__RRR_RRR") & !(7u128 << 87);
    let (out, _) = translate_sm75_seq_61(&[np1(prod_rrr), np1(iadd3_x_rrr), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "carry iadd3_x_noimm__RRR_RRR @!P1");

    // 4. mov__RC, mov__RI
    let mov_rc: u128 = 0x000f_e400_0000_0f00_0000_0a00_0001_7a02;
    let mov_ri = records(CORPUS_135, "saxpy")[0x60 / 16];
    let (out, _) = translate_sm75_seq_61(&[np1(mov_rc), np1(mov_ri), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "mov__RC + mov__RI @!P1");

    // 5. imad__RRR_RRR (copy, neg-copy, XMAD rd!=ra, XMAD rd==ra), imad__RCR_RCR, imad__RRC_RRC,
    //    imad__RRsI_RRI, imad__RsIR_RIR (small/wide, rd==ra/plain)
    let imad_copy = find_sm75_class(&[CORPUS_135], "imad__RRR_RRR");
    let (out, _) = translate_sm75_seq_61(&[np1(imad_copy), exit_75], &[], Some((20, 4))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad__RRR_RRR copy @!P1");
    let imad_mul = records(IMAD_129, "imad_regs")[0xc0 / 16];
    let (out, _) = translate_sm75_seq_61(&[np1(imad_mul), exit_75], &[(4, 10)], Some((20, 4))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad__RUR_RUR mul @!P1");
    let mul_imad_rcr: u128 = 0x0000_5b00_0404_7a24u128 | (0x000f_c800_078e_0203u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(mul_imad_rcr), exit_75], &[], Some((20, 4))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad__RCR_RCR (rd==ra) @!P1");
    let imad_rrsi = find_sm75_class(&[CORPUS_135], "imad__RRsI_RRI");
    let (out, _) = translate_sm75_seq_61(&[np1(imad_rrsi), exit_75], &[], Some((20, 4))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad__RRsI_RRI @!P1");
    let imad_rsir = find_sm75_class(&[CORPUS_135, CORPUS_129, IMAD_129], "imad__RsIR_RIR");
    let (out, _) = translate_sm75_seq_61(&[np1(imad_rsir), exit_75], &[], Some((20, 4))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad__RsIR_RIR @!P1");

    // 6. shf__RRR_RRR, shf__RCR_RCR, shf__RuIR_RIR, ushf__URuIUR_URIR
    let shf_rrr = find_sm75_class(&[CORPUS_135], "shf__RRR_RRR");
    let (out, _) = translate_sm75_seq_61(&[np1(shf_rrr), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "shf__RRR_RRR @!P1");
    let shf_rcr: u128 = 0x0000_5d00_ff07_7a19u128 | (0x000f_c800_0001_1606u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(shf_rcr), exit_75], &[], Some((20, 1))).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "shf__RCR_RCR @!P1");
    let shf_imm: u128 = 0x000fe20000011603_00000010ff048819;
    let (out, _) = translate_sm75_seq_61(&[np1(shf_imm), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "shf__RuIR_RIR @!P1");
    let ushf = find_sm75_class(&[CORPUS_135], "ushf__URuIUR_URIR");
    let (out, _) = translate_sm75_seq_61_with_upreds(
        &[set_guard(ushf, 0, 1), exit_75],
        &[(0, 6), (4, 8), (5, 9), (6, 10)],
        &[(0, 1)],
        None,
    )
    .unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "ushf__URuIUR_URIR @!UP0 -> P1");

    // 7. cs2r_ SRZ (32-bit and 64-bit) & prmt__RuIR_RIR
    let cs2r_32: u128 = 0x0000_0000_0004_7805u128 | (0x000f_e200_0000_ff00u128 << 64);
    let cs2r_64 = cs2r_32 | (1u128 << 80);
    let (out, _) = translate_sm75_seq_61(&[np1(cs2r_32), np1(cs2r_64), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..3], 1, 1, "cs2r_ SRZ 32/64 @!P1");
    let prmt_imm: u128 = 0x0000_5410_0204_7816u128 | (0x000f_e200_0000_0003u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(prmt_imm), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "prmt__RuIR_RIR @!P1");

    // 8. lop3_lut__RuIR_RIR (pred small, pred wide, 2-in LOP32I, 3-in MOV32I+LOP3),
    //    lop3_lut__RRR_RRR (0x33), p2r__RsIR_RIR (small & wide)
    let lop3_pred_small = find_sm75_class(&[CORPUS_135], "lop3_lut__RuIR_RIR");
    // Make it pred-write (Pu=P2) with Rd=RZ, imm=0x1f
    let lop3_ps = (lop3_pred_small & !(7u128 << 81) & !(0xffu128 << 16) & !(0xffff_ffffu128 << 32))
        | (2u128 << 81)
        | (255u128 << 16)
        | (0x1fu128 << 32);
    let lop3_pw = (lop3_ps & !(0xffff_ffffu128 << 32)) | (0x8000_0000u128 << 32);
    let (out, _) = translate_sm75_seq_61(&[np1(lop3_ps), exit_75], &[], Some((20, 2))).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "lop3 pred-write small @!P1");
    let (out, _) = translate_sm75_seq_61(&[np1(lop3_pw), exit_75], &[], Some((20, 2))).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "lop3 pred-write wide @!P1");
    let lop3_2in: u128 = 0x000fe200078ec0ff_0000000104048812;
    let (out, _) = translate_sm75_seq_61(&[np1(lop3_2in), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "lop3 2-in LOP32I @!P1");
    let lop3_3in: u128 = 0x8000_0000_0c0e_1812u128 | (0x000f_e200_078e_b813u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(lop3_3in), exit_75], &[], Some((20, 2))).unwrap();
    assert_decoded_guard61(&out[..2], 1, 1, "lop3 3-in MOV32I+LOP3 @!P1");
    let lop3_not = find_sm75_class(&[CORPUS_129], "lop3_lut__RRR_RRR");
    let lop3_not = (lop3_not & !(0xffu128 << 72) & !(7u128 << 81) & !(7u128 << 87))
        | (0x33u128 << 72)
        | (7u128 << 81)
        | (7u128 << 87);
    let (out, _) = translate_sm75_seq_61(&[np1(lop3_not), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "lop3_lut__RRR_RRR 0x33 @!P1");
    let p2r_s: u128 = 0x0000_0010_ff0d_7803u128 | (0x000f_e400_0000_0000u128 << 64);
    let p2r_w: u128 = 0x0010_0010_ff0d_7803u128 | (0x000f_e400_0000_0000u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(p2r_s), np1(p2r_w), exit_75], &[], Some((20, 2))).unwrap();
    assert_decoded_guard61(&out[..3], 1, 1, "p2r__RsIR_RIR small+wide @!P1");

    // 9. membar_, unscaled LDS.64, scaled STS.64, iadd3_imm (2-in & 3-in), imad_wide RsIR/RCR, imad_hi
    let sum_membar: u128 = 0x0000_0000_0000_7992u128 | (0x000f_ea00_0000_2000u128 << 64);
    let ln_lds64: u128 = 0x0000_0000_ff04_7984u128 | (0x000e_6400_0000_1a00u128 << 64);
    let ln_sts_x8: u128 = 0x0000_0004_0900_9388u128 | (0x000f_e800_0000_8a00u128 << 64);
    let (out, _) = translate_sm75_seq_61(
        &[np1(sum_membar), np1(ln_lds64), np1(ln_sts_x8), exit_75],
        &[],
        Some((20, 2)),
    )
    .unwrap();
    assert_decoded_guard61(&out[..4], 1, 1, "membar_ + unscaled LDS.64 + scaled STS.64 @!P1");

    let iadd3_2in = find_sm75_class(&[CORPUS_135], "iadd3_imm__RsIR_RIR");
    let iadd3_2in = (iadd3_2in & !(7u128 << 81)) | (7u128 << 81); // Pu=PT
    let iadd3_3in = (iadd3_2in & !(0xffu128 << 64)) | (4u128 << 64); // Rc=R4
    let (out, _) = translate_sm75_seq_61(&[np1(iadd3_2in), np1(iadd3_3in), exit_75], &[], Some((20, 2))).unwrap();
    assert_decoded_guard61(&out[..3], 1, 1, "iadd3_imm 2-in + 3-in @!P1");

    let wide_rsir = find_sm75_class(&[CORPUS_135], "imad_wide__RsIR_RIR");
    let (out, _) = translate_sm75_seq_61(&[np1(wide_rsir), exit_75], &[], Some((16, 10))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad_wide__RsIR_RIR @!P1");

    let ln_wide_rcr: u128 = 0x0000_5800_0402_7a25u128 | (0x002f_c600_078e_00ffu128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(ln_wide_rcr), exit_75], &[], Some((16, 10))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad_wide__RCR_RCR @!P1");

    let mul_hi_rz: u128 = 0x0000_5c00_0306_7a27u128 | (0x000f_e200_078e_00ffu128 << 64);
    let mul_hi_rc: u128 = 0x0000_5c00_0306_7a27u128 | (0x000f_e200_078e_0002u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(mul_hi_rz), exit_75], &[], Some((16, 10))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad_hi Rc=RZ @!P1");
    let (out, _) = translate_sm75_seq_61(&[np1(mul_hi_rc), exit_75], &[], Some((16, 10))).unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "imad_hi Rc!=RZ @!P1");

    // 10. isetp .EX, isetp__RsIR_RIR refusal, f2i, frnd, ldg/stg 128/U8, uniform ldg Ra32
    let sum_isetp_ex: u128 = 0x0001_5300_ff00_7a0cu128 | (0x000f_e400_03f0_5300u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(sum_isetp_ex), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "isetp.EX @!P1");
    let isetp_imm = find_sm75_class(&[CORPUS_135], "isetp__RsIR_RIR");
    assert!(
        translate_sm75_seq_61(&[np1(isetp_imm), exit_75], &[], Some((20, 2))).is_err(),
        "isetp__RsIR_RIR must refuse inverted guard"
    );

    let ln_f2i: u128 = 0x0000_0005_0005_7305u128 | (0x000e_2400_0021_f000u128 << 64);
    let frnd_r0: u128 = 0x000e_6400_0020_1000_0000_0000_0000_7307;
    let ldg_128: u128 = 0x0000_0000_0804_7381u128 | (0x000e_a200_001e_6d00u128 << 64);
    let ldg_u32: u128 = 0x0000_0004_0404_7981u128 | (0x000e_a800_081e_e900u128 << 64);
    let (out, _) = translate_sm75_seq_61(
        &[np1(ln_f2i), np1(frnd_r0), np1(ldg_128), np1(ldg_u32), exit_75],
        &[(4, 10), (5, 11)],
        Some((20, 2)),
    )
    .unwrap();
    assert_decoded_guard61(&out[..6], 1, 1, "f2i + frnd + ldg128 + ldg_uniform__Ra32 @!P1");

    // 11. fadd__RRI_RI (Imm_FADD & FADD32I), fmul__RIR_RI (Imm_FMUL, FMUL32I, abs),
    //     fmul__RRR_RR (mod), ffma__RIR_RIR, ffma__RRI_RRI, ffma__RRR_RRR (mod)
    let fadd_20: u128 = 0x000f_e400_0000_0000_bf80_0000_0d0d_9421; // -1.0 -> Imm_FADD
    let fadd_32: u128 = 0x000f_e400_0000_0000_3f80_0001_0d0d_9421; // non-zero low 12 -> FADD32I
    let fmul_imm = find_sm75_class(&[CORPUS_135], "fmul__RIR_RI");
    let fmul_abs = fmul_imm | (1u128 << 73);
    let fmul_rrr_ftz = find_sm75_class(&[CORPUS_135], "fmul__RRR_RR") | (1u128 << 80);
    let ffma_rir = find_sm75_class(&[CORPUS_135], "ffma__RIR_RIR");
    let ffma_rri = find_sm75_class(&[CORPUS_135], "ffma__RRI_RRI");
    let ffma_rrr_abs = find_sm75_class(&[CORPUS_135], "ffma__RRR_RRR") | (1u128 << 73);
    let (out, _) = translate_sm75_seq_61(
        &[
            np1(fadd_20),
            np1(fadd_32),
            np1(fmul_imm),
            np1(fmul_abs),
            np1(fmul_rrr_ftz),
            np1(ffma_rir),
            np1(ffma_rri),
            np1(ffma_rrr_abs),
            exit_75,
        ],
        &[],
        Some((18, 4)),
    )
    .unwrap();
    assert_decoded_guard61(
        &out[..out.len() - 1],
        1,
        1,
        "fadd/fmul/ffma immediate & modified forms @!P1",
    );

    // 12. dfma__RsIR_RIR, dfma__RRsI_RRI, dmul__RsIR_RI, dsetp__RRsI_RI
    let dfma_rrsi = find_sm75_class(&[CORPUS_135], "dfma__RRsI_RRI");
    let dmul_imm = find_sm75_class(&[CORPUS_135], "dmul__RsIR_RI");
    let dsetp_imm = find_sm75_class(&[CORPUS_135], "dsetp__RRsI_RI");
    let (out, _) = translate_sm75_seq_61(
        &[np1(dfma_rrsi), np1(dmul_imm), np1(dsetp_imm), exit_75],
        &[],
        Some((18, 4)),
    )
    .unwrap();
    assert_decoded_guard61(&out[..out.len() - 1], 1, 1, "dfma/dmul/dsetp immediate forms @!P1");

    // 13. fsel (RIR, RRR, RCR plain+mod), sel__RuIR_RIR, fsetp wide, lea_hi_const, lea_lo_imm, lea neg
    let gelu_fsel: u128 = 0x0000_000c_130c_7208u128 | (0x000f_e400_0080_0200u128 << 64);
    let imm_fsel: u128 = 0x3f80_0000_0e0e_7808u128 | (0x000f_e400_0080_0200u128 << 64);
    let sel_imm = find_sm75_class(&[CORPUS_135], "sel__RuIR_RIR");
    let fsetp_wide = find_sm75_class(&[CORPUS_135], "fsetp__RIR_RIR") | (1u128 << 32);
    let ln_lea_hi: u128 = 0x0000_5800_0000_7a11u128 | (0x000f_e200_078f_10ffu128 << 64);
    let sum_lea_imm: u128 = 0x0000_0003_0b09_7811u128 | (0x000f_e200_078e_10ffu128 << 64);
    let big_lea_imm: u128 = 0x0012_3456_0b09_7811u128 | (0x000f_e200_078e_10ffu128 << 64);
    let lea_neg = find_sm75_class(&[CORPUS_135], "lea_lo_noimm__RRR_RRR") | (1u128 << 63);
    let (out, _) = translate_sm75_seq_61(
        &[
            np1(gelu_fsel),
            np1(imm_fsel),
            np1(sel_imm),
            np1(fsetp_wide),
            np1(ln_lea_hi),
            np1(sum_lea_imm),
            np1(big_lea_imm),
            np1(lea_neg),
            exit_75,
        ],
        &[],
        Some((18, 4)),
    )
    .unwrap();
    assert_decoded_guard61(
        &out[..out.len() - 1],
        1,
        1,
        "fsel/sel/fsetp-wide/lea_hi_const/lea_lo_imm/lea-neg @!P1",
    );

    // 14. plop3_lut_2out_, bra_ (BRA.U and two-predicate), ret__REL, call_rel refusal,
    //     BREAK -> BRK under @!P1, and finish.rs `guarded61` u=29 on @!P1 BRA/EXIT/RET.
    let rsqrt_plop3: u128 = 0x0000_0000_0000_781cu128 | (0x000f_e400_03f6_f070u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[np1(rsqrt_plop3), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "plop3_lut_2out_ @!P1");

    let bra_u: u128 = 0x0000_0011_0000_7947u128 | (0x000f_ea00_0380_0000u128 << 64);
    let (out, code) = translate_sm75_seq_61(&[np1(bra_u), nop_75, exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "bra_ BRA.U @!P1");
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    assert_eq!(ctrl0 & 31, 29, "finish.rs guarded61 must give u=29 to @!P1 BRA.U");

    let bra_2p: u128 = 0x0000_0010_0000_0947u128 | (0x000f_ea00_0080_0000u128 << 64); // @P0 BRA P1 -> @!P1 BRA P2
    let bra_2p = (set_guard(bra_2p, 1, 1) & !(7u128 << 87)) | (2u128 << 87);
    let (out, _) = translate_sm75_seq_61(&[bra_2p, nop_75, exit_75], &[], None).unwrap();
    assert_eq!(decode(out[0]).name, "ISET");
    assert_decoded_guard61(&out[1..2], 1, 1, "bra_ two-predicate BRA word @!P1");

    let ret_rel = find_sm75_class(&[CORPUS_135], "ret__REL");
    let (out, code) = translate_sm75_seq_61(&[np1(ret_rel), exit_75], &[], None).unwrap();
    assert_decoded_guard61(&out[..1], 1, 1, "ret__REL @!P1");
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    assert_eq!(ctrl0 & 31, 29, "finish.rs guarded61 must give u=29 to @!P1 RET");

    let call_rel = find_sm75_class(&[CORPUS_135], "call_rel__RIR");
    assert!(
        translate_sm75_seq_61(&[np1(call_rel), exit_75], &[], None).is_err(),
        "call_rel__RIR under @!P1 must refuse"
    );

    // BREAK under @!P1 inside a valid LIFO nested BSSY/BREAK/BSYNC structure
    let brk_seq = [
        sm75_bssy(0, 0, 7),
        sm75_bssy(1, 1, 5),
        sm75_break(1, 1, 1),
        sm75_bra(1, 1, 3, 6),
        sm75_bsync(1),
        nop_75,
        sm75_bsync(0),
        exit_75,
    ];
    let (out, _) = translate_sm75_seq_61(&brk_seq, &[], None).unwrap();
    let brk_word = out
        .iter()
        .copied()
        .find(|&w| decode(w).name == "BRK" && ((w >> 16) & 7) != 7)
        .expect("must emit predicated BRK");
    assert_decoded_guard61(&[brk_word], 1, 1, "break_inst_ -> BRK @!P1");
}

/// Item 4: a refused function's stub on sm_61 must start with Maxwell `BPT.TRAP 0x1`
/// (`0xe3a0_0000_0010_00c0`, control group u=29, wr=7, rd=7, wait=0) followed by
/// `BRA` to itself (`0xe240_0fff_ff87_000f`, control group u=31, wr=7, rd=7, wait=0),
/// matching `ptxas -arch=sm_61` on a `trap;` kernel, while preserving remapped `EXIT`
/// words at `.nv.info.<fn>` 0x1c offsets and symbol sizes.
#[test]
fn refused_sm61_stub_traps_loudly_with_oracle_words() {
    // Patch saxpy's first instruction (0x00) to an unsupported predicated CALL so saxpy is
    // refused while keeping its real `.nv.info.saxpy` 0x1c exits and symbols.
    let call_rel = find_sm75_class(&[CORPUS_135], "call_rel__RIR");
    let bad_call = (call_rel & !(0xfu128 << 12)) | (1u128 << 12) | (1u128 << 15); // @!P1 CALL -> refused
    let bytes = patched(CORPUS_135, "saxpy", &[(0x00, bad_call)]);
    let result = pascal(&bytes);
    assert!(
        refusal(&result, "saxpy").is_some(),
        "saxpy with @!P1 CALL must be refused"
    );
    assert!(
        refusal(&result, "histo").is_none(),
        "other kernels in the same cubin still translate"
    );

    let out_elf = Elf::parse(&result.bytes).unwrap();
    let si = out_elf.section(".text.saxpy").unwrap();
    let code = &out_elf.sections[si].data;
    assert!(
        code.len() >= 32 && code.len().is_multiple_of(32),
        "whole 32-byte blocks"
    );

    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    let slot0 = u64::from_le_bytes(code[8..16].try_into().unwrap());
    let slot1 = u64::from_le_bytes(code[16..24].try_into().unwrap());

    // Exact ptxas -arch=sm_61 Oracle words & control groups for `trap;`:
    assert_eq!(slot0, 0xe3a0_0000_0010_00c0, "slot 0 must be BPT.TRAP 0x1");
    assert_eq!(slot1, 0xe240_0fff_ff87_000f, "slot 1 must be BRA self (-8)");
    assert_eq!(
        super::finish::group_of(ctrl0, 0),
        (29, 7, 7, 0),
        "slot 0 (BPT.TRAP) must carry Oracle control group (29, 7, 7, 0)"
    );
    assert_eq!(
        super::finish::group_of(ctrl0, 1),
        (31, 7, 7, 0),
        "slot 1 (BRA self) must carry Oracle control group (31, 7, 7, 0)"
    );

    // Recorded exits in .nv.info.saxpy (0x1c) must still point to EXIT61 words with u=31.
    let ii = out_elf.section(".nv.info.saxpy").unwrap();
    let exits = super::attributes::find_exits(&out_elf.sections[ii].data);
    assert!(!exits.is_empty(), "saxpy keeps its recorded 0x1c exit offsets");
    for off in exits {
        let off = off as usize;
        let w = u64::from_le_bytes(code[off..off + 8].try_into().unwrap());
        assert_eq!(w, super::finish::EXIT61, "exit offset 0x{off:x} must hold EXIT61");
        let blk = off / 32;
        let lane = (off % 32) / 8 - 1;
        let ctrl = u64::from_le_bytes(code[blk * 32..blk * 32 + 8].try_into().unwrap());
        assert_eq!(
            super::finish::group_of(ctrl, lane),
            (31, 7, 7, 0),
            "EXIT at 0x{off:x} must carry u=31"
        );
    }

    // FUNC symbol bookkeeping stays intact: entry at 0 with size == code.len().
    let syms = out_elf.symbols().unwrap();
    let saxpy_sym = syms
        .iter()
        .find(|s| s.shndx as usize == si && s.info & 0xf == 2 && s.value == 0)
        .expect("saxpy FUNC symbol at 0");
    assert_eq!(saxpy_sym.size, code.len() as u64);
}

// =========================================================================
// Fail-first regression tests & permanent mechanical audits (G4: LDC, I2F,
// F2I/F2F/I2I/FRND, ISETP Pp@not, IMNMX/FLO, Const_FSETP/DSETP/FFMA,
// bank-0 constant rebase audit, dropped-qualifier audit across SM61_RULES)
// =========================================================================

/// Bug 1 & Bug 2 (`LDC` width & bank-0 `-0x20` rebase + scoreboard/pair scheduling):
/// - Real Qwen `LDC.U8 R5, c[0x0][0x164]`, `LDC.64 R2, c[0x0][R2+0x168]`, `LDC R0, c[0x0][R5+0x560]`,
///   and `LDC.64 R2, c[0x4][R0]` must preserve all 6 widths (`U8=0..64=5`), rebase bank-0
///   parameter offsets (`>= 0x160`) by `-0x20`, leave non-zero banks untouched (including negative
///   offsets), rebase static anchored system slots (`0x0..0x17`, `0x28..0x2b`), and refuse
///   ambiguous bank-0 `< 0x160` indexed/unanchored offsets, odd `LDC.64` destinations, `ad != 0`,
///   and invalid sizes.
/// - `finish.rs` must announce a write scoreboard for `LDC`, set `u = 31` when immediately
///   consumed, and track both halves `(Rd, Rd+1)` for `LDC.64`.
#[test]
fn ldc_preserves_all_widths_and_rebases_bank0_offsets() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    let nop_75: u128 = 0x0000_0000_0000_7918u128 | (0x000f_c000_0000_0000u128 << 64);
    // Construct real Turing LDC words (base opcode 0x7b82 = ldc__RaRZ / ldc__RaNonRZ):
    // Rd [23..16], Ra [31..24], Ra_offset [53..38] (signed 16b), Sa_bank [58..54], sz [75..73], ad [79..78]
    let mk_ldc = |rd: u32, ra: u32, bank: u32, off: i16, sz: u32, ad: u32| -> u128 {
        let lo: u64 = 0x0000_0000_0000_7b82u64
            | (u64::from(rd & 0xff) << 16)
            | (u64::from(ra & 0xff) << 24)
            | (u64::from(off as u16) << 38)
            | (u64::from(bank & 0x1f) << 54);
        let hi: u64 = 0x000e_2200_0000_0000u64 | (u64::from(sz & 7) << 9) | (u64::from(ad & 3) << 14);
        (u128::from(hi) << 64) | u128::from(lo)
    };

    // 1. All 6 widths on static bank-0 parameter offset 0x164 -> 0x144 (exact FillFunctor<bool> shape)
    for sz in 0..=5u32 {
        let rd = if sz == 5 { 4 } else { 5 }; // even Rd for LDC.64
        let w75 = mk_ldc(rd, 255, 0, 0x164, sz, 0);
        let (out, _) = translate_sm75_seq_61(&[w75, exit_75], &[], None)
            .unwrap_or_else(|e| panic!("static LDC sz={sz} should translate, got {e:?}"));
        let w61 = out[0];
        let d61 = decode(w61);
        assert_eq!(d61.mnemonic, "LDC", "sz={sz} must emit LDC (got {})", d61.name);
        assert_eq!(
            (w61 >> 48) & 7,
            u64::from(sz),
            "sz={sz} width dropped on I_LDC: 0x{w61:016x}"
        );
        assert_eq!((w61 >> 36) & 0x1f, 0, "bank 0");
        assert_eq!(
            (w61 >> 20) & 0xffff,
            0x144,
            "bank 0 offset 0x164 must rebase to 0x144: 0x{w61:016x}"
        );
        assert_eq!((w61 >> 8) & 0xff, 255, "Ra=RZ");
        assert_eq!(w61 & 0xff, u64::from(rd), "Rd");
    }

    // 2. Real Qwen CatArrayBatchedCopy indexed bank-0 loads:
    //    LDC R0, c[0x0][R5+0x560] -> c[0x0][R5+0x540]
    //    LDC.64 R2, c[0x0][R2+0x168] -> LDC.64 R2, c[0x0][R2+0x148]
    //    LDC.U8 R7, c[0x0][R4+0x668] -> LDC.U8 R7, c[0x0][R4+0x648]
    //    LDC.64 R2, c[0x4][R0] -> LDC.64 R2, c[0x4][R0] (non-zero bank untouched)
    let ldc_r5_560: u128 = 0x0001_5800_0500_7b82u128 | (0x000e_2200_0000_0800u128 << 64);
    let ldc64_r2_168: u128 = 0x0000_5a00_0202_7b82u128 | (0x000f_2200_0000_0a00u128 << 64);
    let ldcu8_r4_668: u128 = 0x0001_9a00_0407_7b82u128 | (0x0000_6200_0000_0000u128 << 64);
    let ldc64_b4_r0: u128 = 0x0100_0000_0002_7b82u128 | (0x0000_6200_0000_0a00u128 << 64);
    let ldc_b2_neg = mk_ldc(6, 4, 2, -0x10, 4, 0);
    let (out, _) = translate_sm75_seq_61(
        &[ldc_r5_560, ldc64_r2_168, ldcu8_r4_668, ldc64_b4_r0, ldc_b2_neg, exit_75],
        &[],
        None,
    )
    .expect("real Qwen LDC instructions must translate");
    assert_eq!((out[0] >> 48) & 7, 4, "32-bit LDC");
    assert_eq!((out[0] >> 20) & 0xffff, 0x540, "0x560 -> 0x540");
    assert_eq!((out[1] >> 48) & 7, 5, "64-bit LDC.64 must preserve sz=5");
    assert_eq!((out[1] >> 20) & 0xffff, 0x148, "0x168 -> 0x148");
    assert_eq!((out[2] >> 48) & 7, 0, "LDC.U8 must preserve sz=0");
    assert_eq!((out[2] >> 20) & 0xffff, 0x648, "0x668 -> 0x648");
    assert_eq!((out[3] >> 48) & 7, 5, "bank 4 LDC.64");
    assert_eq!((out[3] >> 36) & 0x1f, 4, "bank 4");
    assert_eq!((out[3] >> 20) & 0xffff, 0, "bank 4 offset 0 untouched");
    assert_eq!((out[4] >> 36) & 0x1f, 2, "bank 2");
    assert_eq!(
        (out[4] >> 20) & 0xffff,
        0xfff0,
        "bank 2 negative offset -0x10 untouched"
    );

    // 3. Static bank-0 anchored system slots: 0x0 (blockDim.x) -> 0x8, 0x28 (stack) -> 0x20
    let (out, _) = translate_sm75_seq_61(
        &[mk_ldc(4, 255, 0, 0x0, 4, 0), mk_ldc(1, 255, 0, 0x28, 4, 0), exit_75],
        &[],
        None,
    )
    .expect("static anchored bank-0 system LDC translates");
    assert_eq!((out[0] >> 20) & 0xffff, 0x8, "blockDim.x 0x0 -> 0x8");
    assert_eq!((out[1] >> 20) & 0xffff, 0x20, "stack 0x28 -> 0x20");

    // 4. Honest refusals:
    //    - bank-0 indexed with offset < 0x160 (0x0, 0x15c, -0x10)
    //    - bank-0 static unanchored system/negative offset (0x18, 0x15c, -0x4)
    //    - LDC.64 odd Rd (R3) or R254
    //    - non-zero AdMode (IL=1, IS=2, ISL=3)
    //    - invalid sz (6, 7)
    for (desc, w) in [
        ("indexed bank0 off=0", mk_ldc(4, 6, 0, 0x0, 4, 0)),
        ("indexed bank0 off=0x15c", mk_ldc(4, 6, 0, 0x15c, 4, 0)),
        ("indexed bank0 off=-0x10", mk_ldc(4, 6, 0, -0x10, 4, 0)),
        ("static bank0 unanchored 0x18", mk_ldc(4, 255, 0, 0x18, 4, 0)),
        ("static bank0 unanchored 0x15c", mk_ldc(4, 255, 0, 0x15c, 4, 0)),
        ("static bank0 negative -4", mk_ldc(4, 255, 0, -4, 4, 0)),
        ("LDC.64 odd Rd=R3", mk_ldc(3, 2, 0, 0x168, 5, 0)),
        ("LDC.64 Rd=R254", mk_ldc(254, 2, 0, 0x168, 5, 0)),
        ("LDC ad=IL(1)", mk_ldc(4, 2, 0, 0x168, 4, 1)),
        ("LDC ad=IS(2)", mk_ldc(4, 2, 0, 0x168, 4, 2)),
        ("LDC sz=6 invalid", mk_ldc(4, 2, 0, 0x168, 6, 0)),
    ] {
        assert!(
            translate_sm75_seq_61(&[w, exit_75], &[], None).is_err(),
            "{desc} must refuse rather than guess"
        );
    }

    // 5. Scoreboard & pair scheduling in finish.rs:
    //    `LDC.64 R2, c[0x0][R2+0x168]` immediately followed by `IADD3 R8, R3, R3, RZ` (reads R3 = high half!)
    let iadd_r3: u128 = 0x0000_0003_0308_7210u128 | (0x000f_e200_07ff_e0ffu128 << 64);
    let (_, code) = translate_sm75_seq_61(&[ldc64_r2_168, iadd_r3, nop_75, exit_75], &[], None)
        .expect("LDC.64 + R3 consumer translates");
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    let (u0, w0, _r0, _wait0) = super::finish::group_of(ctrl0, 0);
    let (_u1, _w1, _r1, wait1) = super::finish::group_of(ctrl0, 1);
    assert_ne!(w0, 7, "LDC.64 must announce a write scoreboard (got w=7)");
    assert_eq!(u0, 31, "LDC.64 immediately consumed by R3 reader must get u=31");
    assert_ne!(
        wait1 & (1 << w0),
        0,
        "consumer of high half R3 must wait on LDC.64 write scoreboard {w0} (wait1=0x{wait1:x})"
    );
}

/// Bug 3 (`I2F` unsignedness, widths, target classes, rounding, and 64-bit pair tracking):
/// - Real Qwen `I2F.U32.RP R15, R12` must emit `I2F.F32.U32.RP` (`0x5cb8_0100_00c7_0a0f`), NOT `S32`.
/// - `i2f__Rb_64b` must target `I2F64` (`F32.{U64,S64}`), NOT `I2F_F64`.
/// - `i2f_Rd64__Rb_32b` must target `I2F_F64` (`F64.{U32,S32}`), NOT `I2F`.
/// - `i2f_Rd64__Rb_64b` must target `I2F64` (`F64.{U64,S64}`).
/// - `i2f__Rb_16b` (`F32/F16.{U16,S16}` with `hsel`) and `i2f__Rb_8b` (`F32.{U8,S8}` with `bsel`)
///   must preserve `Round1` and encode `B1B0`.
/// - Unanchored `I2F.F16.{U32,S32,U64,S64}` and odd 64-bit register pairs must refuse.
#[test]
fn i2f_preserves_signedness_widths_and_rounding() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);
    // Exact Qwen CatArrayBatchedCopy word: I2F.U32.RP R15, R12
    let qwen_i2f_u32_rp: u128 = 0x0000_000c_000f_7306u128 | (0x001e_2200_0020_9000u128 << 64);
    // Same with S32 (bit 74 set)
    let i2f_s32_rp = qwen_i2f_u32_rp | (1u128 << 74);
    // Helper to build register I2F words:
    // opcode 0x7306 for 32b/16b/8b -> F16/F32 (`i2f__Rb_{8b,16b,32b}`),
    // opcode 0x7312 for 64b src or F64 dst (`i2f__Rb_64b`, `i2f_Rd64__Rb_*`).
    // Rd [23..16], Rb [39..32], srcfmt [85,84,74], dstfmt [76..75], rnd [79..78], bsel/hsel [61..60]
    let mk_i2f = |rd: u32, rb: u32, dstfmt: u32, srcfmt: u32, rnd: u32, sel: u32| -> u128 {
        let opc: u64 = if dstfmt == 3 || srcfmt >= 6 { 0x7312 } else { 0x7306 };
        let lo: u64 = opc | (u64::from(rd & 0xff) << 16) | (u64::from(rb & 0xff) << 32) | (u64::from(sel & 3) << 60);
        let hi: u64 = 0x000e_2200_0000_0000u64
            | (u64::from(srcfmt & 1) << 10)
            | (u64::from(dstfmt & 3) << 11)
            | (u64::from(rnd & 3) << 14)
            | (u64::from((srcfmt >> 1) & 3) << 20);
        (u128::from(hi) << 64) | u128::from(lo)
    };

    let (out, _) = translate_sm75_seq_61(
        &[
            qwen_i2f_u32_rp,
            i2f_s32_rp,
            mk_i2f(8, 4, 2, 6, 0, 0), // F32.U64.RN
            mk_i2f(8, 4, 2, 7, 1, 0), // F32.S64.RM
            mk_i2f(8, 4, 3, 4, 2, 0), // F64.U32.RP
            mk_i2f(8, 4, 3, 5, 3, 0), // F64.S32.RZ
            mk_i2f(8, 4, 3, 6, 0, 0), // F64.U64.RN
            mk_i2f(8, 4, 3, 7, 0, 0), // F64.S64.RN
            mk_i2f(8, 4, 2, 2, 2, 1), // F32.U16.RP H1
            mk_i2f(8, 4, 1, 3, 0, 1), // F16.S16.RN H1
            mk_i2f(8, 4, 2, 0, 3, 3), // F32.U8.RZ B3
            exit_75,
        ],
        &[],
        None,
    )
    .expect("native single-instruction I2F forms must translate");
    // Filter any scoreboard drain NOPs inserted by finish61 between >5 consecutive scoreboard ops.
    let out: Vec<u64> = out
        .into_iter()
        .filter(|&w| u128::from(w) != super::finish::NOP61)
        .collect();

    assert_eq!(out[0], 0x5cb8_0100_00c7_0a0f, "I2F.F32.U32.RP R15, R12");
    assert_eq!(out[1], 0x5cb8_0100_00c7_2a0f, "I2F.F32.S32.RP R15, R12");
    assert_eq!(out[2], 0x5cb8_0000_0047_0e08, "I2F.F32.U64.RN R8, R4");
    assert_eq!(out[3], 0x5cb8_0080_0047_2e08, "I2F.F32.S64.RM R8, R4");
    assert_eq!(out[4], 0x5cb8_0100_0047_0b08, "I2F.F64.U32.RP R8, R4");
    assert_eq!(out[5], 0x5cb8_0180_0047_2b08, "I2F.F64.S32.RZ R8, R4");
    assert_eq!(out[6], 0x5cb8_0000_0047_0f08, "I2F.F64.U64.RN R8, R4");
    assert_eq!(out[7], 0x5cb8_0000_0047_2f08, "I2F.F64.S64.RN R8, R4");
    assert_eq!(
        out[8], 0x5cb8_0500_0047_0608,
        "I2F.F32.U16.RP R8, R4.H1 (B1B0=2, rnd=2)"
    );
    assert_eq!(
        out[9], 0x5cb8_0400_0047_2508,
        "I2F.F16.S16.RN R8, R4.H1 (B1B0=2, rnd=0)"
    );
    assert_eq!(
        out[10], 0x5cb8_0780_0047_0208,
        "I2F.F32.U8.RZ R8, R4.B3 (B1B0=3, rnd=3)"
    );

    // Refusals: F16.{U32,S32,U64,S64} (not single-instruction on sm_61), F64.{U8,S8,U16,S16},
    // odd Rd on F64 dest, odd Rb on 64-bit src
    for (desc, w) in [
        ("I2F.F16.U32", mk_i2f(8, 4, 1, 4, 0, 0)),
        ("I2F.F16.S32", mk_i2f(8, 4, 1, 5, 0, 0)),
        ("I2F.F16.U64", mk_i2f(8, 4, 1, 6, 0, 0)),
        ("I2F.F64.U16", mk_i2f(8, 4, 3, 2, 0, 0)),
        ("I2F.F64.U8", mk_i2f(8, 4, 3, 0, 0, 0)),
        ("I2F.F64.U32 odd Rd=R7", mk_i2f(7, 4, 3, 4, 0, 0)),
        ("I2F.F32.U64 odd Rb=R5", mk_i2f(8, 5, 2, 6, 0, 0)),
    ] {
        assert!(
            translate_sm75_seq_61(&[w, exit_75], &[], None).is_err(),
            "{desc} must refuse on sm_61"
        );
    }

    // 64-bit source pair tracking in finish.rs:
    // S2R writes R5 (high half of R4:R5), followed immediately by I2F.F32.U64 R8, R4 -> must wait on S2R!
    let s2r_r5: u128 = 0x0000_0000_0005_7919u128 | (0x000e_2200_0000_2100u128 << 64);
    let i2f_u64_r4 = mk_i2f(8, 4, 2, 6, 0, 0);
    let (_, code) = translate_sm75_seq_61(&[s2r_r5, i2f_u64_r4, exit_75], &[], None)
        .expect("S2R R5 + I2F.F32.U64 R8, R4 translates");
    let ctrl0 = u64::from_le_bytes(code[0..8].try_into().unwrap());
    let (_u0, w0, _, _) = super::finish::group_of(ctrl0, 0);
    let (_, _, _, wait1) = super::finish::group_of(ctrl0, 1);
    assert_ne!(w0, 7, "S2R announces a scoreboard");
    assert_ne!(
        wait1 & (1 << w0),
        0,
        "I2F.F32.U64 R8, R4 must wait on R5 writer scoreboard {w0} (wait1=0x{wait1:x})"
    );
}

/// Audit fixes for `F2I`, `F2F`, `I2I`, and `FRND`:
/// - `F2I`: encodes signedness & width (`U16/S16/U32/S32/U64/S64` x `F32/F64`), `FTZ`, `rnd`,
///   refuses `U8/S8` and odd 64-bit register pairs.
/// - `F2F`: `f2f_f32_downconvert` emits `F2F.F16.F32` (`fmts=9`, REFUSING BF16 `E8M7.F32=20`!),
///   `f2f_f64_downconvert` emits `F2F.F32.F64` (`fmts=14`, REFUSING `F16.F64=25`!),
///   `f2f_f32_upconvert` preserves `hsel` (`H0/H1`), `f2f_f64_upconvert__R_R32` emits `F2F.F64.F32` (`fmts=11`).
/// - `I2I`: `i2i__RRR_RRR` encodes `dstfmt` (`U8/S8/U16/S16`) + `srcfmt=S32` + `SAT=1`.
/// - `FRND`: `frnd__f32_R` preserves `rnd` (`ROUND/FLOOR/CEIL/TRUNC`) AND `ftz`.
#[test]
fn f2i_f2f_i2i_frnd_preserve_formats_signedness_and_rounding() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // 1. FRND: ROUND(0), FLOOR(1), CEIL(2), TRUNC(3), and FTZ.FLOOR
    // frnd__f32_R: fmt=F32(10) at [85,84,76,75] => 0x0020_1000 in hi word
    let frnd_base: u128 = 0x000e_6400_0020_1000_0000_0008_0005_7307; // Rd=R5, Rb=R8, rnd=0, ftz=0
    let (out, _) = translate_sm75_seq_61(
        &[
            frnd_base,
            frnd_base | (1u128 << 78),                 // FLOOR
            frnd_base | (2u128 << 78),                 // CEIL
            frnd_base | (3u128 << 78),                 // TRUNC
            frnd_base | (1u128 << 78) | (1u128 << 80), // FTZ.FLOOR
            exit_75,
        ],
        &[],
        None,
    )
    .expect("FRND variants translate");
    assert_eq!(out[0], 0x5ca8_0400_0087_0a05, "FRND.ROUND");
    assert_eq!(out[1], 0x5ca8_0480_0087_0a05, "FRND.FLOOR");
    assert_eq!(out[2], 0x5ca8_0500_0087_0a05, "FRND.CEIL");
    assert_eq!(out[3], 0x5ca8_0580_0087_0a05, "FRND.TRUNC");
    assert_eq!(out[4], 0x5ca8_1480_0087_0a05, "FRND.FTZ.FLOOR");

    // 2. F2F downconvert (F16.F32 ok, BF16 E8M7.F32 MUST REFUSE; F32.F64 ok, F16.F64 MUST REFUSE)
    // f2f_f32_downconvert__RRR_RRR: opcode 0x7304, dstfmt.srcfmt at [85,84,77,76,75]
    let set_f2f_fmt = |base: u128, v: u32| -> u128 {
        let mut w = base & !((3u128 << 84) | (7u128 << 75));
        w |= u128::from((v >> 3) & 3) << 84;
        w |= u128::from(v & 7) << 75;
        w
    };
    let f2f_32_base: u128 = 0x000e_2200_0000_0000_0000_0004_0008_7304; // Rd=R8, Rb=R4
    let f2f_f16_f32 = set_f2f_fmt(f2f_32_base, 17); // F16.F32
    let f2f_bf16_f32 = set_f2f_fmt(f2f_32_base, 20); // E8M7.F32 (BF16)
    let (out, _) = translate_sm75_seq_61(&[f2f_f16_f32, exit_75], &[], None).expect("F2F.F16.F32 translates");
    assert_eq!(
        (out[0] >> 8) & 0xf,
        9,
        "F2F.F16.F32 must set fmts=9, NOT F32.F16(6): 0x{:016x}",
        out[0]
    );
    assert!(
        translate_sm75_seq_61(&[f2f_bf16_f32, exit_75], &[], None).is_err(),
        "F2F.E8M7.F32 (BF16) must refuse on sm_61"
    );

    let f2f_64_base: u128 = 0x000e_2200_0000_0000_0000_0004_0008_7310; // f2f_f64_downconvert / upconvert
    let f2f_f32_f64 = set_f2f_fmt(f2f_64_base, 26); // F32.F64
    let f2f_f16_f64 = set_f2f_fmt(f2f_64_base, 25); // F16.F64
    let f2f_f64_f32 = set_f2f_fmt(f2f_64_base, 19); // F64.F32
    let (out, _) = translate_sm75_seq_61(&[f2f_f32_f64, f2f_f64_f32, exit_75], &[], None)
        .expect("F2F.F32.F64 and F2F.F64.F32 translate");
    assert_eq!((out[0] >> 8) & 0xf, 14, "F2F.F32.F64 fmts=14");
    assert_eq!((out[1] >> 8) & 0xf, 11, "F2F.F64.F32 fmts=11");
    assert!(
        translate_sm75_seq_61(&[f2f_f16_f64, exit_75], &[], None).is_err(),
        "F2F.F16.F64 must refuse on sm_61"
    );

    // f2f_f32_upconvert__RRR_RRR: F32.F16 (10) with hsel=H0 vs hsel=H1 (bit 60)
    let f2f_f32_f16_h0 = set_f2f_fmt(f2f_32_base, 10);
    let f2f_f32_f16_h1 = f2f_f32_f16_h0 | (1u128 << 60);
    let (out, _) = translate_sm75_seq_61(&[f2f_f32_f16_h0, f2f_f32_f16_h1, exit_75], &[], None)
        .expect("F2F.F32.F16 H0/H1 translate");
    assert_eq!((out[0] >> 8) & 0xf, 6, "F2F.F32.F16 fmts=6");
    assert_eq!((out[0] >> 41) & 1, 0, "H0 -> halfsel=0");
    assert_eq!((out[1] >> 41) & 1, 1, "H1 -> halfsel=1 (must not drop hsel!)");

    // 3. F2I: U16/S16/U32/S32/U64/S64 x F32/F64, refusing U8/S8
    // f2i__Rb_32b (opcode 0x7305, srcfmt=2 at [85..84], dstfmt at [76,75,72])
    let mk_f2i = |opc: u64, rd: u32, rb: u32, dstfmt: u32, srcfmt: u32, rnd: u32, ftz: u32| -> u128 {
        let lo = opc | (u64::from(rd & 0xff) << 16) | (u64::from(rb & 0xff) << 32);
        let hi = 0x000e_2200_0000_0000u64
            | (u64::from(dstfmt & 1) << 8)
            | (u64::from((dstfmt >> 1) & 3) << 11)
            | (u64::from(rnd & 3) << 14)
            | (u64::from(ftz & 1) << 16)
            | (u64::from(srcfmt & 3) << 20);
        (u128::from(hi) << 64) | u128::from(lo)
    };
    let (out, _) = translate_sm75_seq_61(
        &[
            mk_f2i(0x7305, 8, 4, 2, 2, 3, 0), // F2I.U16.F32.TRUNC
            mk_f2i(0x7305, 8, 4, 3, 2, 3, 0), // F2I.S16.F32.TRUNC
            mk_f2i(0x7311, 8, 4, 6, 2, 3, 0), // F2I.U64.F32.TRUNC
            mk_f2i(0x7311, 8, 4, 7, 2, 3, 0), // F2I.S64.F32.TRUNC
            mk_f2i(0x7311, 8, 4, 4, 3, 3, 0), // F2I.U32.F64.TRUNC
            mk_f2i(0x7311, 8, 4, 5, 3, 3, 0), // F2I.S32.F64.TRUNC
            mk_f2i(0x7311, 8, 4, 6, 3, 3, 0), // F2I.U64.F64.TRUNC
            mk_f2i(0x7311, 8, 4, 7, 3, 3, 0), // F2I.S64.F64.TRUNC
            exit_75,
        ],
        &[],
        None,
    )
    .expect("native F2I variants must translate");
    let out: Vec<u64> = out
        .into_iter()
        .filter(|&w| u128::from(w) != super::finish::NOP61)
        .collect();
    assert_eq!(out[0], 0x5cb0_0180_0047_0908, "F2I.U16.F32.TRUNC");
    assert_eq!(out[1], 0x5cb0_0180_0047_1908, "F2I.S16.F32.TRUNC");
    assert_eq!(out[2], 0x5cb0_0180_0047_0b08, "F2I.U64.F32.TRUNC");
    assert_eq!(out[3], 0x5cb0_0180_0047_1b08, "F2I.S64.F32.TRUNC");
    assert_eq!(out[4], 0x5cb0_0180_0047_0e08, "F2I.U32.F64.TRUNC");
    assert_eq!(out[5], 0x5cb0_0180_0047_1e08, "F2I.S32.F64.TRUNC");
    assert_eq!(out[6], 0x5cb0_0180_0047_0f08, "F2I.U64.F64.TRUNC");
    assert_eq!(out[7], 0x5cb0_0180_0047_1f08, "F2I.S64.F64.TRUNC");
    assert!(
        translate_sm75_seq_61(&[mk_f2i(0x7305, 8, 4, 0, 2, 3, 0), exit_75], &[], None).is_err(),
        "F2I.U8.F32 must refuse on sm_61"
    );
    assert!(
        translate_sm75_seq_61(&[mk_f2i(0x7305, 8, 4, 1, 2, 3, 0), exit_75], &[], None).is_err(),
        "F2I.S8.F32 must refuse on sm_61"
    );

    // 4. I2I (`i2i__RRR_RRR`, opcode 0x7238): U8(0)/S8(1)/U16(2)/S16(3) -> SAT=1 (bit 50), srcfmt=S32 (0x2800), dstfmt rotated
    let mk_i2i = |rd: u32, rb: u32, dstfmt: u32| -> u128 {
        let lo: u64 = 0x0000_0000_0000_7238u64 | (u64::from(rd & 0xff) << 16) | (u64::from(rb & 0xff) << 32);
        let hi: u64 = 0x000f_e200_0000_0000u64 | (u64::from(dstfmt & 3) << 12);
        (u128::from(hi) << 64) | u128::from(lo)
    };
    let (out, _) = translate_sm75_seq_61(
        &[
            mk_i2i(8, 4, 0), // I2I.U8.S32.SAT
            mk_i2i(8, 4, 1), // I2I.S8.S32.SAT
            mk_i2i(8, 4, 2), // I2I.U16.S32.SAT
            mk_i2i(8, 4, 3), // I2I.S16.S32.SAT
            exit_75,
        ],
        &[],
        None,
    )
    .expect("I2I.{U8,S8,U16,S16}.S32.SAT must translate");
    let out: Vec<u64> = out
        .into_iter()
        .filter(|&w| u128::from(w) != super::finish::NOP61)
        .collect();
    for (idx, (expect_bits, lbl)) in [
        (0x2800u64, "I2I.U8.S32.SAT"),
        (0x3800u64, "I2I.S8.S32.SAT"),
        (0x2900u64, "I2I.U16.S32.SAT"),
        (0x3900u64, "I2I.S16.S32.SAT"),
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(decode(out[idx]).name, "I2I", "{lbl}");
        assert_eq!((out[idx] >> 50) & 1, 1, "{lbl}: SAT bit 50 must be set");
        assert_eq!(out[idx] & 0x3f00, *expect_bits, "{lbl}: fmt bits 0x{:016x}", out[idx]);
    }
}

/// Audit findings across SM61_RULES & hand lowerings:
/// - Bug 4 (live in Qwen `BitwiseAndFunctor<bool>`): `ISETP` `Pp@not` preserved (bit 42) on
///   `isetp__RRR_RRR`, `isetp__RCR_RCR`, `isetp__RsIR_RIR` (plus `Pv` -> `nPd`, `Pp` -> `Pa`,
///   and `ex != 0` refused on `isetp__RsIR_RIR`).
/// - `IMNMX` & `FLO`: `fmt` (`U32`/`S32`) preserved at bit 48 (`IMNMX` no longer hijacked by Volta
///   `translate_imnmx`).
/// - `Const_FSETP` & `Const_DSETP`: `Sb@absolute`/`Sb@negate` not swapped; `Const_DSETP` `Pu/Pv/Pp`
///   not scrambled.
/// - `Const1_FFMA`: `Ra@absolute == 1` refuses (does not set `srcConst@negate`).
/// - `lower_ffma_mod`: emitted `FFMA` reads `|Ra|`/`|Rb|` temp copies (not raw `ra`/`rb`), and
///   `ra_abs=0, rb_abs=1` writes `temp` (not out-of-bounds `temp + 1`).
/// - `imad_x__RRR_RRR`: `IMAD.X Rd, RZ, RZ, Rc, P0` adds `Rc` (not `RZ`).
/// - `uiadd3__URsIUR_RIR`: `URd != URa` writes `ctx.r(URd)` (not `ctx.r(URa)`).
/// - `translate_uldc` small (`U8/S8/U16/S16`) on `sm_61`: emits valid 64-bit Maxwell instructions.
/// - `VABSDIFF4` and `DEPBAR noLE` refuse cleanly.
#[test]
fn audit_findings_isetp_imnmx_flo_fsetp_ffma_hand_lowerings() {
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    // 1. Live Qwen Bug 4: ISETP.NE.AND P1, PT, R10, RZ, !P0 (Pp=0, Pp@not=1)
    let isetp_np0: u128 = 0x0000_00ff_0a00_720cu128 | (0x000f_e200_0402_5270u128 << 64); // Pu=1, Pv=7, Pp=0, Pp@not=1, icmp=NE(5), fmt=S32(1), bop=AND(0)
    let (out, _) = translate_sm75_seq_61(&[isetp_np0, exit_75], &[], None).expect("ISETP !P0 translates");
    assert_eq!((out[0] >> 39) & 7, 0, "Pa must be P0");
    assert_eq!(
        (out[0] >> 42) & 1,
        1,
        "Pa@not (bit 42) must be 1 for !P0: 0x{:016x}",
        out[0]
    );

    // isetp__RsIR_RIR with Pv=P2, Pp=P3, Pp@not=1 (both small imm and wide imm)
    let isetp_imm_base = find_sm75_class(&[CORPUS_135], "isetp__RsIR_RIR");
    let isetp_imm_chain = (isetp_imm_base
        & !(7u128 << 81)
        & !(7u128 << 84)
        & !(7u128 << 87)
        & !(1u128 << 90)
        & !(0xffff_ffffu128 << 32))
        | (1u128 << 81) // Pu=P1
        | (2u128 << 84) // Pv=P2
        | (3u128 << 87) // Pp=P3
        | (1u128 << 90) // Pp@not=1
        | (4u128 << 32); // imm=4
    let isetp_imm_wide = (isetp_imm_chain & !(0xffff_ffffu128 << 32)) | (0x1234_5678u128 << 32);
    let isetp_imm_ex = isetp_imm_chain | (1u128 << 72);
    let (out, _) = translate_sm75_seq_61(&[isetp_imm_chain, isetp_imm_wide, exit_75], &[], Some((20, 2)))
        .expect("isetp__RsIR_RIR with Pv/Pp/!Pp translates");
    assert_eq!(out[0] & 7, 2, "Imm_ISETP nPd must be P2");
    assert_eq!((out[0] >> 39) & 7, 3, "Imm_ISETP Pa must be P3");
    assert_eq!((out[0] >> 42) & 1, 1, "Imm_ISETP Pa@not must be 1");
    assert_eq!(out[2] & 7, 2, "wide ISETP nPd must be P2");
    assert_eq!((out[2] >> 39) & 7, 3, "wide ISETP Pa must be P3");
    assert_eq!((out[2] >> 42) & 1, 1, "wide ISETP Pa@not must be 1");
    assert!(
        translate_sm75_seq_61(&[isetp_imm_ex, exit_75], &[], Some((20, 2))).is_err(),
        "isetp__RsIR_RIR with ex=1 must refuse"
    );

    // 2. IMNMX U32 vs S32 (not hijacked by Volta translate_imnmx!)
    let imnmx_u32: u128 = 0x0000_0003_0201_7217u128 | (0x000f_e200_0380_0000u128 << 64); // fmt=0(U32), Pp=PT
    let imnmx_s32 = imnmx_u32 | (1u128 << 73); // fmt=1(S32)
    let (out, _) = translate_sm75_seq_61(&[imnmx_u32, imnmx_s32, exit_75], &[], None)
        .expect("IMNMX U32/S32 must translate to Maxwell IMNMX");
    assert_eq!(decode(out[0]).name, "IMNMX");
    assert_eq!((out[0] >> 48) & 1, 0, "IMNMX.U32 must clear bit 48");
    assert_eq!((out[1] >> 48) & 1, 1, "IMNMX.S32 must set bit 48");

    // 3. FLO U32 vs S32
    let flo_u32: u128 = 0x0000_0002_0001_7300u128 | (0x000e_2200_000e_0000u128 << 64); // Pu=PT(7), fmt=0(U32)
    let flo_s32 = flo_u32 | (1u128 << 73);
    let (out, _) = translate_sm75_seq_61(&[flo_u32, flo_s32, exit_75], &[], None).expect("FLO U32/S32 translates");
    assert_eq!(decode(out[0]).name, "FLO");
    assert_eq!((out[0] >> 48) & 1, 0, "FLO.U32 must clear bit 48");
    assert_eq!((out[1] >> 48) & 1, 1, "FLO.S32 must set bit 48");

    // 4. Const_FSETP: Sb@absolute (bit 62) -> srcConst@absolute (bit 44), Sb@negate (bit 63) -> srcConst@negate (bit 6)
    let fsetp_rcr_base: u128 = 0x0000_5800_0200_7a0bu128 | (0x000f_e200_03e2_2000u128 << 64); // Pu=P0, Pv=PT, Pp=PT, EQ.AND
    let (out, _) = translate_sm75_seq_61(
        &[
            fsetp_rcr_base | (1u128 << 62), // |c[0x0][0x160]|
            fsetp_rcr_base | (1u128 << 63), // -c[0x0][0x160]
            exit_75,
        ],
        &[],
        None,
    )
    .expect("Const_FSETP abs/neg translate");
    assert_eq!((out[0] >> 44) & 1, 1, "Const_FSETP Sb@absolute -> bit 44");
    assert_eq!((out[0] >> 6) & 1, 0, "Const_FSETP Sb@absolute must not set bit 6");
    assert_eq!((out[1] >> 6) & 1, 1, "Const_FSETP Sb@negate -> bit 6");
    assert_eq!((out[1] >> 44) & 1, 0, "Const_FSETP Sb@negate must not set bit 44");

    // 5. lower_ffma_mod bug: |Ra| and |Rb| must be read by emitted FFMA, and ra_abs=0, rb_abs=1 must use temp (not temp+1)
    let w_both = super::pascal::lower_ffma_mod(10, 2, 3, 4, 7, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 20).unwrap();
    assert_eq!(w_both.len(), 3, "FADD |Ra|, FADD |Rb|, FFMA");
    assert_eq!(w_both[0] & 0xff, 20, "FADD |Ra| writes temp=20");
    assert_eq!(w_both[1] & 0xff, 21, "FADD |Rb| writes temp+1=21");
    assert_eq!((w_both[2] >> 8) & 0xff, 20, "FFMA must read |Ra| copy temp=20, not R2");
    assert_eq!(
        (w_both[2] >> 20) & 0xff,
        21,
        "FFMA must read |Rb| copy temp+1=21, not R3"
    );

    let w_rb_only = super::pascal::lower_ffma_mod(10, 2, 3, 4, 7, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 20).unwrap();
    assert_eq!(w_rb_only.len(), 2, "FADD |Rb|, FFMA");
    assert_eq!(
        w_rb_only[0] & 0xff,
        20,
        "when ra_abs=0, FADD |Rb| must write temp=20 (not out-of-bounds temp+1)"
    );
    assert_eq!((w_rb_only[1] >> 8) & 0xff, 2, "FFMA reads R2 unchanged");
    assert_eq!((w_rb_only[1] >> 20) & 0xff, 20, "FFMA must read |Rb| copy temp=20");

    // 6. imad_x__RRR_RRR carry consumer: `IMAD.X R5, RZ, RZ, R9, P0` must add R9 (Rc), NOT RZ!
    let prod_rrr: u128 = 0x8000_000d_0009_7210u128 | (0x000f_ca00_07f1_e0ffu128 << 64); // Pu=P0
    let imad_x_rrr: u128 = 0x0000_00ff_ff05_7224u128 | (0x000f_e200_000e_0409u128 << 64); // Ra=RZ, Rb=RZ, Rc=R9, X=1, Pp=P0
    let (out, _) = translate_sm75_seq_61(&[prod_rrr, imad_x_rrr, exit_75], &[], None)
        .expect("imad_x__RRR_RRR carry consumer translates");
    let rb61 = (out[1] >> 20) & 0xff;
    let ra61 = (out[1] >> 8) & 0xff;
    assert!(
        (ra61 == 9 && rb61 == 255) || (ra61 == 255 && rb61 == 9),
        "IMAD.X R5, RZ, RZ, R9, P0 must add R9, got Ra=R{ra61}, Rb=R{rb61} (0x{:016x})",
        out[1]
    );

    // 7. uiadd3__URsIUR_RIR with URd != URa: must write home(URd), not home(URa)!
    let uiadd3_base = find_sm75_class(&[CORPUS_129, CORPUS_135], "uiadd3__URsIUR_RIR");
    // Patch URd [21..16]=6, URa [29..24]=4, UPu [83..81]=7 (PT, non-carry), URc [69..64]=63 (URZ)
    let uiadd3_diff = (uiadd3_base & !(0x3fu128 << 16) & !(0x3fu128 << 24) & !(7u128 << 81) & !(0x3fu128 << 64))
        | (6u128 << 16)
        | (4u128 << 24)
        | (7u128 << 81)
        | (63u128 << 64);
    let (out, _) = translate_sm75_seq_61(&[uiadd3_diff, exit_75], &[(4, 14), (6, 16)], None)
        .expect("uiadd3 UR6, UR4, imm translates");
    assert_eq!(out[0] & 0xff, 16, "IADD32I Rd must be home(UR6)=R16, not home(UR4)=R14");
    assert_eq!((out[0] >> 8) & 0xff, 14, "IADD32I Ra must be home(UR4)=R14");

    // 8. ULDC.U8 on target_sm == 61: must emit valid 64-bit Maxwell words (no Volta SHF!)
    let uldc_base = find_sm75_class(&[CORPUS_135, CORPUS_129], "uldc_const__RCR");
    // Patch URd [21..16]=4, sz [75..73]=0 (U8), Sa_bank [58..54]=0, Sa_addr [53..38]=0x164
    let uldc_u8 = (uldc_base & !(0x3fu128 << 16) & !(7u128 << 73) & !(0x1fu128 << 54) & !(0xffffu128 << 38))
        | (4u128 << 16)
        | (0x164u128 << 38);
    let (out, _) =
        translate_sm75_seq_61(&[uldc_u8, exit_75], &[(4, 12)], None).expect("ULDC.U8 on sm_61 translates cleanly");
    assert_eq!(out.len(), 4, "MOV + SHL + SHR + EXIT");
    assert_eq!(decode(out[0]).mnemonic, "MOV", "const-bank load");
    assert_eq!(decode(out[1]).mnemonic, "SHL", "left shift to align byte");
    assert_eq!(decode(out[2]).mnemonic, "SHR", "right shift to zero-extend U8");
}

/// Mechanical Audit 1: EVERY `SM61_RULES` entry targeting a Maxwell class with a constant-bank
/// operand (`constBank` / `immConstOffset`) MUST rebase bank-0 parameter offset `0x160` (`0x58`
/// words for `ConstBankAddress2`, `0x160` bytes for `ConstBankAddress0`) to `0x140` (`0x50` words /
/// `0x140` bytes), AND must preserve bank-2 offsets unchanged.
#[test]
fn bank0_constant_rebase_audit_every_sm61_rule() {
    use vf_tables::classes::SM75_CLASSES;
    use vf_tables::pascal::{
        SM61_CLASSES, SM61_OP_NAMES, SM61_OPERANDS, SM61_RULE_ALLOWED, SM61_RULE_ALLOWED_VALUES, SM61_RULE_MOVES,
        SM61_RULES,
    };
    let mut dec61 = Decoder::new(61);
    let mut audited = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for (rule_idx, r) in SM61_RULES.iter().enumerate() {
        let tgt_cls = SM61_CLASSES.iter().find(|c| c.0 == r.1);
        let Some(tgt_cls) = tgt_cls else { continue };
        let tgt_ops = &SM61_OPERANDS[tgt_cls.9 as usize..(tgt_cls.9 + tgt_cls.10) as usize];
        let has_cbank = tgt_ops
            .iter()
            .any(|&(nid, _, _, _)| matches!(SM61_OP_NAMES[nid as usize], "constBank" | "immConstOffset"));
        if !has_cbank {
            continue;
        }
        audited += 1;

        // Determine whether this target uses byte-addressed ConstBankAddress0 (LDC/I_LDC) or word-addressed ConstBankAddress2.
        let is_byte_addressed = matches!(r.1, "LDC" | "I_LDC" | "LDC_64" | "I_LDC_64");
        let (in_off, expect_b0_off) = if is_byte_addressed {
            (0x160u64, 0x140u64)
        } else {
            (0x58u64, 0x50u64)
        };

        // Find the source bank and offset field ids from the rule moves targeting constBank / (immConstOffset | sImm).
        let bank_dst_fid = tgt_ops
            .iter()
            .find(|&&(nid, _, _, _)| SM61_OP_NAMES[nid as usize] == "constBank")
            .map(|&(_, fid, _, _)| fid);
        let off_dst_fid = tgt_ops
            .iter()
            .find(|&&(nid, _, _, _)| {
                let n = SM61_OP_NAMES[nid as usize];
                n == "immConstOffset" || (is_byte_addressed && n == "sImm")
            })
            .map(|&(_, fid, _, _)| fid);
        let moves = &SM61_RULE_MOVES[r.4 as usize..(r.4 + r.5) as usize];
        let bank_src_fid = bank_dst_fid.and_then(|df| moves.iter().find(|&&(_, d, _)| d == df).map(|&(s, _, _)| s));
        let off_src_fid = off_dst_fid.and_then(|df| moves.iter().find(|&&(_, d, _)| d == df).map(|&(s, _, _)| s));
        let (Some(bank_sf), Some(off_sf)) = (bank_src_fid, off_src_fid) else {
            failures.push(format!(
                "SM61_RULES[{rule_idx}] {} -> {}: missing constBank/immConstOffset rule move",
                r.0, r.1
            ));
            continue;
        };

        let mut base_word: u128 = SM75_CLASSES
            .iter()
            .find(|c| c.0 == r.0)
            .map(|c| (u128::from(c.4) << 64) | u128::from(c.3))
            .unwrap_or(0);
        let allowed = &SM61_RULE_ALLOWED[r.6 as usize..(r.6 + r.7) as usize];
        for &(fid, values_offset) in allowed {
            let v = SM61_RULE_ALLOWED_VALUES[values_offset as usize];
            if v != 0xFFFF_FFFF {
                base_word = crate::field::put61(fid, base_word, u64::from(v));
            }
        }
        base_word = (base_word & !(0xfu128 << 12)) | (7u128 << 12); // Pg=PT

        // Check bank 0 -> rebased -0x20 bytes (-8 words)
        let w_b0 = crate::field::put61(off_sf, crate::field::put61(bank_sf, base_word, 0), in_off);
        match crate::rule::apply_61(rule_idx, w_b0, &|u| Some(16 + u), &|q| Some(q % 7)) {
            crate::rule::Applied::Word(out) => {
                let Some(d61) = dec61.decode(out) else {
                    failures.push(format!(
                        "SM61_RULES[{rule_idx}] {} -> {}: bank 0 output 0x{out:016x} failed to decode",
                        r.0, r.1
                    ));
                    continue;
                };
                let got_bank = d61
                    .ops
                    .iter()
                    .find(|&&(id, _)| SM61_OP_NAMES[id as usize] == "constBank")
                    .map(|&(_, v)| v);
                let got_off = d61
                    .ops
                    .iter()
                    .find(|&&(id, _)| {
                        let n = SM61_OP_NAMES[id as usize];
                        n == "immConstOffset" || (is_byte_addressed && n == "sImm")
                    })
                    .map(|&(_, v)| v);
                if got_bank != Some(0) || got_off != Some(expect_b0_off as u32) {
                    failures.push(format!(
                        "SM61_RULES[{rule_idx}] {} -> {}: bank 0 off=0x{in_off:x} produced bank={got_bank:?} off={got_off:?}, expected bank=0 off=0x{expect_b0_off:x}",
                        r.0, r.1
                    ));
                }
            }
            other => failures.push(format!(
                "SM61_RULES[{rule_idx}] {} -> {}: bank 0 off=0x{in_off:x} failed: {other:?}",
                r.0, r.1
            )),
        }

        // Check bank 2 -> unchanged
        let w_b2 = crate::field::put61(off_sf, crate::field::put61(bank_sf, base_word, 2), in_off);
        match crate::rule::apply_61(rule_idx, w_b2, &|u| Some(16 + u), &|q| Some(q % 7)) {
            crate::rule::Applied::Word(out) => {
                if let Some(d61) = dec61.decode(out) {
                    let got_bank = d61
                        .ops
                        .iter()
                        .find(|&&(id, _)| SM61_OP_NAMES[id as usize] == "constBank")
                        .map(|&(_, v)| v);
                    let got_off = d61
                        .ops
                        .iter()
                        .find(|&&(id, _)| {
                            let n = SM61_OP_NAMES[id as usize];
                            n == "immConstOffset" || (is_byte_addressed && n == "sImm")
                        })
                        .map(|&(_, v)| v);
                    if got_bank != Some(2) || got_off != Some(in_off as u32) {
                        failures.push(format!(
                            "SM61_RULES[{rule_idx}] {} -> {}: bank 2 off=0x{in_off:x} produced bank={got_bank:?} off={got_off:?}, expected bank=2 off=0x{in_off:x}",
                            r.0, r.1
                        ));
                    }
                }
            }
            other => failures.push(format!(
                "SM61_RULES[{rule_idx}] {} -> {}: bank 2 off=0x{in_off:x} failed: {other:?}",
                r.0, r.1
            )),
        }
    }

    assert!(audited >= 30, "expected >=30 const-bank SM61 rules, audited {audited}");
    assert!(
        failures.is_empty(),
        "bank-0 constant rebase audit failed ({} findings across {audited} rules):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

/// Mechanical Audit 2: EVERY `SM61_RULES` entry must neither silently drop a multi-value semantic
/// qualifier without pinning it to a single valid value (barring a tiny documented semantic-equiv
/// allowlist) nor mis-pair incompatible operand kinds (e.g. `@absolute` <-> `@negate`, `@invert`
/// -> `@negate`, `Pp` -> `Pg`, or register `Ra/Rb/Rc` -> immediate `sImm/uImm`).
#[test]
fn dropped_qualifier_audit_every_sm61_rule() {
    use vf_tables::classes::{
        SM75_CLASSES, SM75_CONST_CHECKS, SM75_DOMAIN_CHECKS, SM75_DOMAIN_OFFSETS, SM75_DOMAIN_VALUES, SM75_OPERANDS,
    };
    use vf_tables::fields::{FIELD_BITS, FIELDS, OP_NAMES};
    use vf_tables::pascal::{
        SM61_CLASSES, SM61_FIELD_BITS, SM61_FIELDS, SM61_OP_NAMES, SM61_OPERANDS, SM61_RULE_ALLOWED,
        SM61_RULE_ALLOWED_VALUES, SM61_RULE_MOVES, SM61_RULES,
    };

    let field_bits75 = |fid: u16| -> Vec<u8> {
        let (off, len, _, _, _) = FIELDS[fid as usize];
        FIELD_BITS[off as usize..off as usize + len as usize].to_vec()
    };
    let field_bits61 = |fid: u16| -> Vec<u8> {
        let (off, len, _, _, _) = SM61_FIELDS[fid as usize];
        SM61_FIELD_BITS[off as usize..off as usize + len as usize].to_vec()
    };

    // Dead scheduling/hint fields that have no semantic effect on Maxwell execution.
    let ignored_ops = [
        "req",
        "req_bit_set",
        "rd",
        "src_rel_sb",
        "wr",
        "dst_wr_sb",
        "usched_info",
        "batch_t",
        "reuse_src_a",
        "reuse_src_b",
        "reuse_src_c",
        "no_atexit",
        "nodep",
        "ndv",
        "NODEP",
        "NODEV",
        "le",
        "lut",
        "bf",
    ];

    let mut failures: Vec<String> = Vec::new();
    for (rule_idx, r) in SM61_RULES.iter().enumerate() {
        // IMAD rules are explicitly refused at translate_rule_61 (0x5a GP104 race); skip their dead entries.
        if matches!(r.1, "IMAD" | "Imm_IMAD" | "Const1_IMAD") {
            continue;
        }
        let Some(src_cls) = SM75_CLASSES.iter().find(|c| c.0 == r.0) else {
            continue;
        };
        let Some(tgt_cls) = SM61_CLASSES.iter().find(|c| c.0 == r.1) else {
            continue;
        };
        let src_ops = &SM75_OPERANDS[src_cls.10 as usize..(src_cls.10 + src_cls.11) as usize];
        let src_consts = &SM75_CONST_CHECKS[src_cls.6 as usize..(src_cls.6 + src_cls.7) as usize];
        let src_domains = &SM75_DOMAIN_CHECKS[src_cls.8 as usize..(src_cls.8 + src_cls.9) as usize];
        let tgt_ops = &SM61_OPERANDS[tgt_cls.9 as usize..(tgt_cls.9 + tgt_cls.10) as usize];
        let moves = &SM61_RULE_MOVES[r.4 as usize..(r.4 + r.5) as usize];
        let allowed = &SM61_RULE_ALLOWED[r.6 as usize..(r.6 + r.7) as usize];

        let moved_src_bits: Vec<Vec<u8>> = moves.iter().map(|&(sf, _, _)| field_bits61(sf)).collect();
        let mut const_src_bits: Vec<Vec<u8>> = src_consts.iter().map(|&(cf, _)| field_bits75(cf)).collect();
        for &(df, did) in src_domains {
            let (doff, dlen) = SM75_DOMAIN_OFFSETS[did as usize];
            let mut uniq: Vec<u32> = Vec::new();
            for &v in &SM75_DOMAIN_VALUES[doff as usize..doff as usize + dlen as usize] {
                if !uniq.contains(&v) {
                    uniq.push(v);
                }
            }
            if uniq.len() == 1 {
                const_src_bits.push(field_bits75(df));
            }
        }
        let allowed_for = |bits: &[u8]| -> Option<Vec<u32>> {
            for &(fid, voff) in allowed {
                if field_bits61(fid) == bits {
                    let mut vals = Vec::new();
                    let mut idx = voff as usize;
                    while SM61_RULE_ALLOWED_VALUES[idx] != 0xFFFF_FFFF {
                        let v = SM61_RULE_ALLOWED_VALUES[idx];
                        if !vals.contains(&v) {
                            vals.push(v);
                        }
                        idx += 1;
                    }
                    return Some(vals);
                }
            }
            None
        };

        // Check 1: Suspicious / incompatible move pairings
        for &(sf, df, _conv) in moves {
            let sbits = field_bits61(sf);
            let dbits = field_bits61(df);
            let sname = src_ops
                .iter()
                .find(|&&(_, fid, _, _)| field_bits75(fid) == sbits)
                .map(|&(nid, _, _, _)| OP_NAMES[nid as usize]);
            let dname = tgt_ops
                .iter()
                .find(|&&(_, fid, _, _)| field_bits61(fid) == dbits)
                .map(|&(nid, _, _, _)| SM61_OP_NAMES[nid as usize]);
            if let (Some(sn), Some(dn)) = (sname, dname) {
                let bad = (sn.ends_with("@absolute") && dn.ends_with("@negate"))
                    || (sn.ends_with("@negate") && dn.ends_with("@absolute"))
                    || (sn.ends_with("@invert") && dn.ends_with("@negate"))
                    || (sn == "Pp" && dn == "Pg")
                    || (matches!(sn, "Ra" | "Rb" | "Rc") && matches!(dn, "sImm" | "uImm"))
                    || (matches!(sn, "bsel" | "hsel") && dn == "Round1")
                    || (sn == "scoreboard_list" && dn == "cnt");
                if bad {
                    failures.push(format!(
                        "SM61_RULES[{rule_idx}] {} -> {}: bad move pairing {sn} -> {dn}",
                        r.0, r.1
                    ));
                }
            }
        }

        // Check 2: Unmoved source operands must be pinned to <= 1 value (unless explicitly semantically equivalent)
        let pu_pinned_pt = src_ops
            .iter()
            .find(|&&(nid, _, _, _)| OP_NAMES[nid as usize] == "Pu")
            .and_then(|&(_, fid, _, _)| allowed_for(&field_bits75(fid)))
            .is_some_and(|v| v == [7]);

        for &(nid, fid, _, _) in src_ops {
            let oname = OP_NAMES[nid as usize];
            if ignored_ops.contains(&oname) || oname.starts_with("TABLES_opex_") {
                continue;
            }
            let bits = field_bits75(fid);
            if bits.is_empty() || moved_src_bits.iter().any(|mb| mb == &bits) {
                continue;
            }
            // If this field overlaps a moved field (composite step like ConstBankAddress), skip.
            if bits.iter().all(|b| moved_src_bits.iter().any(|mb| mb.contains(b))) {
                continue;
            }
            // Single-value class discriminators (SM75_CONST_CHECKS) are fixed by the class itself
            // (e.g. `Ra=RZ` on `ldc__RaRZ`, `mode=4A` on `idp_4a__R`, `barmode=SYNC` on `bar__SYNC`),
            // EXCEPT semantic mode discriminators that Maxwell's target class lacks (`sx32`, `defer_blocking`, `zd`).
            let const_fixed =
                const_src_bits.iter().any(|cb| cb == &bits) && !matches!(oname, "sx32" | "defer_blocking" | "zd");
            if const_fixed {
                continue;
            }
            let vals = allowed_for(&bits);
            // Explicit semantic-equivalence allowlist (each entry proven equivalent on Maxwell):
            let equiv_ok = match (r.1, oname) {
                // LDG/STG/LD/ST ordering/cache hints: CONSTANT(0) & WEAK(1) are plain Maxwell loads/stores;
                // cop (evict hint) and sp2 (L2 prefetch hint) are performance hints that do not alter memory values.
                ("LDG" | "STG" | "LD" | "ST", "sem") => vals.as_deref() == Some(&[0, 1]),
                ("LDG" | "STG" | "LD" | "ST", "cop" | "sp2") => true,
                // F2I.NTZ: Maxwell F2I always converts NaN to 0 (no non-NTZ mode)
                ("F2I" | "F2I_I64" | "F2I_64" | "Const_F2I" | "Const_F2I_I64" | "Const_F2I_64", "ntz") => true,
                // SHF_L_reg: left shift fills zeros for both S32(2) and U32(3)
                ("SHF_L_reg", "fmt") => vals.as_deref() == Some(&[2, 3]),
                // LOP3_LUT with Pu pinned to PT(7): predicate combine inputs (pop/Pp/Pp@not) are discarded
                ("LOP3_LUT", "pop" | "Pp" | "Pp@not") if pu_pinned_pt => true,
                _ => false,
            };
            if equiv_ok {
                continue;
            }
            match vals {
                Some(ref v) if v.len() <= 1 => {} // pinned to a single value: all others refused cleanly!
                other => failures.push(format!(
                    "SM61_RULES[{rule_idx}] {} -> {}: unmoved qualifier `{oname}` has allowed={other:?} (silent drop!)",
                    r.0, r.1
                )),
            }
        }
    }

    assert!(
        failures.is_empty(),
        "dropped-qualifier audit failed ({} findings):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

#[test]
fn prepare61_arms_read_board_for_ldc_war_and_stg_loop_hazards() {
    // Regression for GP104 WAR hazard observed on GTX 1070 in PyTorch CatArrayBatchedCopy_vectorized:
    //   00e0: LDC R8, c[0x0][R4+0x560]
    //   00f0: IMAD.MOV.U32 R4, RZ, RZ, RZ   (overwrites R4 while LDC is still reading R4 in LSU!)
    //   0100: IADD3 R9, R8, RZ, RZ          (consumes R8)
    // Without a read scoreboard on LDC and wait on MOV R4, RZ, GP104 clobbers R4 to 0 on cold
    // constant-cache warps, reading c[0x0][0x540] instead of c[0x0][0x548].
    let ldc_r8_r4: u128 = 0x0001_5800_0408_7b82u128 | (0x0000_a400_0000_0800u128 << 64);
    let mov_r4_rz: u128 = 0x0000_00ff_ff04_7224u128 | (0x001f_e400_078e_00ffu128 << 64);
    let iadd_r9_r8: u128 = 0x0000_00ff_0809_7210u128 | (0x000f_e200_07ff_e0ffu128 << 64);
    let exit_75: u128 = 0x0000_0000_0000_794du128 | (0x000f_ea00_0380_0000u128 << 64);

    let (words, code) = translate_sm75_seq_61(&[ldc_r8_r4, mov_r4_rz, iadd_r9_r8, exit_75], &[], None)
        .expect("LDC WAR sequence must translate");
    let ctrl_of = |slot: usize| -> (u32, u32, u32, u32) {
        let blk = (slot / 3) * 32;
        let cw = u64::from_le_bytes(code[blk..blk + 8].try_into().unwrap());
        let g = ((cw >> ((slot % 3) * 21)) & 0x1f_ffff) as u32;
        (g & 0x1f, (g >> 5) & 7, (g >> 8) & 7, (g >> 11) & 0x3f)
    };
    let mut dec61 = Decoder::new(61);
    let mut ldc_slot = None;
    let mut mov_slot = None;
    let mut use_slot = None;
    for (idx, &w) in words.iter().enumerate() {
        let d = dec61.decode(w as u128).unwrap();
        if d.mnemonic == "LDC" && ldc_slot.is_none() {
            ldc_slot = Some(idx);
        } else if d.mnemonic == "MOV" && ldc_slot.is_some() && mov_slot.is_none() {
            mov_slot = Some(idx);
        } else if d.mnemonic == "IADD3" && mov_slot.is_some() && use_slot.is_none() {
            use_slot = Some(idx);
        }
    }
    let (li, mi, ui) = (ldc_slot.unwrap(), mov_slot.unwrap(), use_slot.unwrap());
    let (lu, lwr, lrd, _) = ctrl_of(li);
    let (_, _, _, mwt) = ctrl_of(mi);
    let (_, _, _, uwt) = ctrl_of(ui);
    assert_eq!(lwr, 5, "LDC write_board must stay SB5");
    assert!(
        lrd < 7 && lrd != lwr,
        "LDC must arm a distinct read_board (got rd={lrd})"
    );
    assert_eq!(
        lu, 29,
        "distance-1 wait on LDC read_board must raise LDC u to 29 (got {lu})"
    );
    assert_ne!(
        mwt & (1 << lrd),
        0,
        "MOV R4, RZ must wait on LDC read_board {lrd} (wait={mwt:#x})"
    );
    assert_eq!(mwt & (1 << lwr), 0, "MOV R4, RZ must NOT release LDC write_board SB5");
    assert_ne!(
        uwt & (1 << lwr),
        0,
        "consumer of R8 must still wait on LDC write_board SB5 (wait={uwt:#x})"
    );

    // Also verify STG before a loop-back BRA arms a read_board that BRA drains (preventing the
    // loop head from clobbering STG's address/data registers while STG is still reading them).
    let stg_r8_r4: u128 = 0x0000_0004_0800_7386u128 | (0x0041_f600_0010_ed00u128 << 64);
    let bra_back: u128 = 0xffff_ffe0_0000_7947u128 | (0x000f_ea00_0383_ffffu128 << 64);
    let (words2, code2) = translate_sm75_seq_61(&[mov_r4_rz, stg_r8_r4, bra_back, exit_75], &[], None)
        .expect("STG + BRA loop sequence must translate");
    let ctrl_of2 = |slot: usize| -> (u32, u32, u32, u32) {
        let blk = (slot / 3) * 32;
        let cw = u64::from_le_bytes(code2[blk..blk + 8].try_into().unwrap());
        let g = ((cw >> ((slot % 3) * 21)) & 0x1f_ffff) as u32;
        (g & 0x1f, (g >> 5) & 7, (g >> 8) & 7, (g >> 11) & 0x3f)
    };
    let stg_idx = words2
        .iter()
        .position(|&w| dec61.decode(w as u128).is_some_and(|d| d.mnemonic == "STG"))
        .expect("STG slot");
    let bra_idx = words2
        .iter()
        .skip(stg_idx + 1)
        .position(|&w| dec61.decode(w as u128).is_some_and(|d| d.mnemonic == "BRA"))
        .map(|o| stg_idx + 1 + o)
        .expect("BRA slot");
    let (su, _, srd, _) = ctrl_of2(stg_idx);
    let (_, _, _, bwt) = ctrl_of2(bra_idx);
    assert!(srd < 7, "STG before BRA must arm a read_board (got {srd})");
    assert_eq!(su, 29, "STG with distance-1 BRA wait must raise u to 29 (got {su})");
    assert_ne!(
        bwt & (1 << srd),
        0,
        "BRA must drain STG read_board {srd} (wait={bwt:#x})"
    );
}
