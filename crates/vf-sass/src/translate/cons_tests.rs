//! The two decoders on the records of the Pascal corpora, and the Pascal carry chains: the tests
//! of the correctness investigations (the word-level tests of the lowerings are in tests.rs and in
//! pascal.rs).
use super::*;
use crate::decode::Decoder;

const CORPUS_135: &[u8] = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");
const CORPUS_129: &[u8] = include_bytes!("../../../../tests/kernels/k_basic.129.sm75.cubin");

fn records(bytes: &[u8]) -> Vec<(String, usize, u128)> {
    let image = crate::elf::Elf::parse(bytes).unwrap();
    let mut out = Vec::new();
    for s in &image.sections {
        if !s.name.starts_with(".text.") {
            continue;
        }
        for (r, chunk) in s.data.as_chunks::<16>().0.iter().enumerate() {
            let word = u128::from_le_bytes(chunk.as_slice().try_into().unwrap());
            out.push((s.name.clone(), 16 * r, word));
        }
    }
    out
}

/// The Rust sm_75 decoder's class for every record of the corpora, one line each:
/// `DUMP corpus section offset word class` (`-` where it decodes to nothing). tests/sass/decoders.py
/// reads this and holds it against the Python reference's decoder and nvdisasm. The cubins are the
/// two corpora, or those `VF_DECODE_CUBINS` names (paths separated by `:`), each under its file name.
#[test]
fn dump_rust_decoding_of_both_corpora() {
    let named: Vec<(String, Vec<u8>)> = match std::env::var("VF_DECODE_CUBINS") {
        Ok(list) if !list.is_empty() => list
            .split(':')
            .map(|p| {
                let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
                (
                    std::path::Path::new(p)
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                    bytes,
                )
            })
            .collect(),
        _ => vec![
            ("k_basic.135.sm75.cubin".to_string(), CORPUS_135.to_vec()),
            ("k_basic.129.sm75.cubin".to_string(), CORPUS_129.to_vec()),
        ],
    };
    let mut dec = Decoder::new(75);
    for (name, bytes) in &named {
        for (section, at, word) in records(bytes) {
            let class = dec.decode(word).map_or("-".to_string(), |d| d.name.to_string());
            println!("DUMP {name} {section} {at:#06x} {word:032x} {class}");
        }
    }
}

/// The records ptxas writes with a bit set that the description marks unused for their class. The
/// sm_75 decoder takes them as the class they match, as the Python reference does (machine.py,
/// `decode`: the bits a class does not use are checked on the words given to Volta, and on native
/// words; never on the sm_75 words a program brings), and as nvdisasm does.
///
/// The bit is 90 of the record, the size of the register Ra: with a register there nvdisasm reads
/// `[R4.64+UR4]` for 1 and `[R4.U32+UR4]` for 0; with Ra = RZ it prints the same instruction for
/// both, and ptxas (12.9 and 13.5) writes 1. Of 17,576 records in the 22 sm_75 cubins of this
/// tree, 51 carry such a bit (ldg_uniform 33, atomg_uniform 8 at bit 70, ld_uniform 4,
/// st_uniform 4, red_uniform 2): all compiler output. Filtering them (`unused_clear`, the rule
/// for sm_70 words) made the Python side of one investigation "name nothing" where Rust, the
/// reference translator and nvdisasm name the class: the test pins that the decoder is not
/// "corrected" into refusing them (with `check_unused` on for sm_75 it fails on all three).
#[test]
fn the_sm75_decoder_takes_the_words_ptxas_writes_with_the_size_bit() {
    use crate::generated::fields::{OP_RA, OP_RA_URC, OP_RB};
    let mut dec = Decoder::new(75);
    // warp_sum 0x1a0 of both corpora: `RED.E.ADD.F32.FTZ.RN.STRONG.GPU [UR4], R4` (nvdisasm)
    let red: u128 = 0x000fe2000c11470400000004ff00798e;
    let d = dec
        .decode(red)
        .unwrap_or_else(|| panic!("the RED record decodes to nothing: {red:032x}"));
    assert_eq!(d.name, "red_uniform__RaRZ");
    assert_eq!(
        (d.op(OP_RA), d.op(OP_RA_URC), d.op(OP_RB)),
        (Some(255), Some(4), Some(4)),
        "[UR4], R4"
    );
    // the same instruction with bit 90 clear: the same class, the same operands (nvdisasm prints
    // the same text for both)
    let clear = red & !(1u128 << 90);
    let d2 = dec
        .decode(clear)
        .unwrap_or_else(|| panic!("the RED record with bit 90 clear decodes to nothing"));
    assert_eq!((d2.name, d2.ops.clone()), (d.name, d.ops.clone()));
    // mathk 0x210 of the 12.9 corpus: `LDG.E.CONSTANT.SYS R4, [UR6]` (nvdisasm)
    let ldg: u128 = 0x000ea2000c1e690000000006ff047981;
    let d = dec
        .decode(ldg)
        .unwrap_or_else(|| panic!("the LDG record decodes to nothing: {ldg:032x}"));
    assert_eq!(d.name, "ldg_uniform__RaRZ");
    // (the uniform memory classes carry the address in Ra_URb, the RED's in Ra_URc)
    assert_eq!(
        (d.op(OP_RD), d.op(OP_RA), d.op(crate::generated::fields::OP_RA_URB)),
        (Some(4), Some(255), Some(6)),
        "R4, [UR6]"
    );
    // the sibling histo 0xe0 takes both decoders as the register-address class: `RED.E.ADD.STRONG.GPU
    // [R4], R7`, bit 90 clear
    let histo: u128 = 0x000fe20000114100000000070400798e;
    let d = dec.decode(histo).unwrap();
    assert_eq!(d.name, "red__RaNonRZ");
    assert_eq!((d.op(OP_RA), d.op(OP_RB)), (Some(4), Some(7)), "[R4], R7");
}

/// What the Pascal path emits today for the functions of the corpora, per source instruction:
/// `EMIT section old_off what produced_word produced_class` (the words of one source instruction
/// follow their EMIT line as `WORD`). The dump of the correctness investigations.
#[test]
fn dump_pascal_emission_of_the_corpora() {
    for (name, bytes) in [("135", CORPUS_135), ("129", CORPUS_129)] {
        let opts = Options {
            target_sm: 61,
            ..Options::default()
        };
        let result = match translate_with_options(bytes, true, &opts) {
            Ok(r) => r,
            Err(e) => {
                println!("EMIT {name} TRANSLATE REFUSED {e}");
                continue;
            }
        };
        let image = crate::elf::Elf::parse(&result.bytes).unwrap();
        let map = result.map.clone().unwrap();
        let mut dec = Decoder::new(61);
        for f in &result.report {
            let section = format!(".text.{}", f.name);
            let Some(si) = image.sections.iter().position(|s| s.name == section) else {
                continue;
            };
            let data = &image.sections[si].data;
            let rows: Vec<_> = map.iter().filter(|(fun, _, _, _)| fun == &f.name).collect();
            println!(
                "EMIT {name} {} {} functions of {} (refused: {:?})",
                section,
                f.name,
                result.report.len(),
                f.refused
            );
            for (k, (_, new_off, old_off, what)) in rows.iter().enumerate() {
                let next = rows.get(k + 1).map_or(data.len(), |(_, n, _, _)| *n as usize);
                let at = *new_off as usize;
                if at + 16 > data.len() || next > data.len() {
                    continue;
                }
                let word = u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
                let class = dec.decode(word as u128).map_or("-".to_string(), |d| d.name.to_string());
                if old_off.is_multiple_of(16) {
                    println!("EMIT {name} {section} {old_off:#05x} {what} {word:#018x} {class}");
                } else {
                    println!("WORD {name} {section} old {old_off:#05x} {what} {word:#018x} {class}");
                }
            }
        }
    }
}

// ---- the predicate-carry chains (investigation 2) ----

use crate::decode::Kind;
use crate::generated::fields::{OP_PG, OP_PP, OP_PU};

fn dec(name: &'static str, ops: Vec<(u16, u32)>) -> Decoded {
    Decoded {
        word: 0,
        class_id: 0,
        kind: Kind::OTHER,
        mnemonic: "",
        name,
        ops,
        reads: Vec::new(),
        writes: Vec::new(),
    }
}

/// The Turing carry pair of histo (.text.histo 0xc0 producer, 0xd0 consumer) lowers to the
/// native sm_61 pairing nvcc emits for the same source (the u64add61 build's const forms,
/// patch-checked against nvdisasm with these very registers). The parameter-bank address
/// shifts with the target (cbank_addr61): the Turing word reads the parameter at
/// c[0x0][0x168] and the produced Maxwell word reads it at c[0x0][0x148] - 0x20 lower,
/// where the native u64add61 pairing's own words read it (`IADD R2.CC, R8, c[0x0][0x148]`
/// = 0x4c10800005270802 carries the same 0x52-word field; the translated pair now names
/// the native's addresses, registers aside):
///   `IADD3 R4, P0, R0, c[0x0][0x168], RZ` -> `IADD R4.CC, R0, c[0x0][0x148]` = 0x4c10800005270004
///   `IMAD.X R5, RZ, RZ, c[0x0][0x16c], P0` -> `IADD.X R5, RZ, c[0x0][0x14c]` = 0x4c1008000537ff05
/// (The words before the shift kept the Turing offsets 0x5a/0x5b words - 0x4c10800005a70004
/// and 0x4c10080005b7ff05 - reading every parameter 0x20 bytes off.) The earlier words were
/// a BConst_IADD3 with writeCC 0 (the carry written nowhere) and a Const1_IMAD with X 0 and
/// the carry-in predicate P0 in the guard (@P0 - the instruction ran only when the carry
/// was set, and added none of it).
#[test]
fn the_histo_carry_pair_produces_the_native_words() {
    let opts = Options {
        target_sm: 61,
        ..Options::default()
    };
    let result = translate_with_options(CORPUS_135, true, &opts).unwrap();
    let histo = result.report.iter().find(|f| f.name == "histo").unwrap();
    assert!(histo.refused.is_none(), "histo translates: {:?}", histo.refused);
    let image = crate::elf::Elf::parse(&result.bytes).unwrap();
    let data = &image.sections[image.section(".text.histo").unwrap()].data;
    let map = result.map.unwrap();
    let word_of = |old: u64| -> u64 {
        let row = map.iter().find(|(fun, _, o, _)| fun == "histo" && *o == old).unwrap();
        let at = row.1 as usize;
        u64::from_le_bytes(data[at..at + 8].try_into().unwrap())
    };
    assert_eq!(
        word_of(0xc0),
        0x4c10800005270004,
        "the producer: IADD R4.CC, R0, c[0x0][0x148] (the Turing c[0x0][0x168] shifted)"
    );
    assert_eq!(
        word_of(0xd0),
        0x4c1008000537ff05,
        "the consumer: IADD.X R5, RZ, c[0x0][0x14c] (the Turing c[0x0][0x16c] shifted)"
    );
    let mut d61 = Decoder::new(61);
    assert_eq!(d61.decode(word_of(0xc0) as u128).unwrap().name, "Const_IADD");
    assert_eq!(d61.decode(word_of(0xd0) as u128).unwrap().name, "Const_IADD");
    assert_eq!((word_of(0xc0) >> 47) & 1, 1, "the producer writes the carry flag");
    assert_eq!((word_of(0xd0) >> 43) & 1, 1, "the consumer reads the carry flag");
    assert_eq!(
        (word_of(0xd0) >> 16) & 7,
        7,
        "the consumer is not guarded by the carry predicate"
    );
}

/// The Turing sign-extending LEA of dbl's index modulo (`.text.dbl` 0x2f0, the consumer of
/// the LEA.HI producer at 0x2e0) lowers to the native sm_61 pairing nvcc emits for the same
/// source (the dbl61 build; the %997 twin pairs at scale 24 the same way, shift 8):
///   `LEA.HI.X.SX32 R6, R10, RZ, 0x19, P0` -> `SHR R6, R10, 0x7` (signed) = 0x3829000000770a06
///                                        -> `IADD.X R6, RZ, R6`            = 0x5c1008000067ff06
/// the high word of (sx(Ra) << scale) being Ra shifted right arithmetically by 32 - scale,
/// and the .X the flag read. The earlier state refused the word (the sm_57 description has
/// no sx32; the pre-computed rule's Maxwell LEA.HI would drop the sign extension).
#[test]
fn the_sx32_lea_becomes_the_signed_shift_and_the_carry_read() {
    let opts = Options {
        target_sm: 61,
        ..Options::default()
    };
    let result = translate_with_options(CORPUS_135, true, &opts).unwrap();
    let dbl = result.report.iter().find(|f| f.name == "dbl").unwrap();
    assert!(dbl.refused.is_none(), "dbl translates: {:?}", dbl.refused);
    // the premise: the source word is the sign-extending consumer (Ra=R10, Rd=R6, Rb=RZ,
    // scale 25, the X carry-in)
    let mut dec75 = Decoder::new(75);
    let source = records(CORPUS_135)
        .into_iter()
        .find(|(s, at, _)| s == ".text.dbl" && *at == 0x2f0)
        .map(|(_, _, w)| w)
        .unwrap();
    let src = dec75.decode(source).unwrap();
    assert_eq!(src.name, "lea_hi_noimm_sx32_x__RRR_RRR");
    assert_eq!(src.op_or_name("Ra", 255), 10);
    assert_eq!(src.op_or_name("Rd", 255), 6);
    assert_eq!(src.op_or_name("Rb", 255), 255);
    assert_eq!(src.op_or_name("scaleU5", 0), 25);
    let image = crate::elf::Elf::parse(&result.bytes).unwrap();
    let data = &image.sections[image.section(".text.dbl").unwrap()].data;
    let map = result.map.unwrap();
    let mut rows: Vec<&(String, u64, u64, String)> = map
        .iter()
        .filter(|(fun, _, o, _)| fun == "dbl" && *o == 0x2f0)
        .collect();
    rows.sort_by_key(|r| r.1);
    assert_eq!(rows.len(), 2, "two Maxwell words for the sx32 LEA: {rows:#?}");
    assert_eq!(
        rows[0].3, "lea.hi.x.sx32->SHR.S32",
        "the shift first, the carry read second"
    );
    assert_eq!(rows[1].3, "lea.hi.x.sx32->IADD.X");
    let words: Vec<u64> = rows
        .iter()
        .map(|r| u64::from_le_bytes(data[r.1 as usize..r.1 as usize + 8].try_into().unwrap()))
        .collect();
    // the anchor words (dbl61's native pairing, the corpus word's own registers)
    assert_eq!(words[0], 0x3829000000770a06, "SHR.S32 R6, R10, 0x7");
    assert_eq!(words[1], 0x5c1008000067ff06, "IADD.X R6, RZ, R6");
    let mut d61 = Decoder::new(61);
    let shr = d61.decode(words[0] as u128).unwrap();
    assert_eq!(shr.mnemonic, "SHR", "the shift decodes as the Maxwell SHR");
    assert_eq!((words[0] >> 48) & 1, 1, "the shift is arithmetic (IsSigned bit 48)");
    assert_eq!(words[0] & 0xff, 6, "Rd");
    assert_eq!((words[0] >> 8) & 0xff, 10, "Ra: the LEA's source register");
    assert_eq!((words[0] >> 20) & 0x3f, 7, "the shift 32 - scale");
    let addx = d61.decode(words[1] as u128).unwrap();
    assert_eq!(addx.mnemonic, "IADD", "the carry read decodes as the Maxwell IADD");
    assert_eq!((words[1] >> 43) & 1, 1, "the carry-in is read");
    assert_eq!((words[1] >> 47) & 1, 0, "the carry read writes none");
    assert_eq!(words[1] & 0xff, 6, "Rd");
    assert_eq!((words[1] >> 8) & 0xff, 255, "Ra = RZ");
    assert_eq!((words[1] >> 20) & 0xff, 6, "Rb = the shift's own word");
    // the producer: the LEA.HI.CC write (bit 47) the IADD.X reads
    let producer_row = map.iter().find(|(fun, _, o, _)| fun == "dbl" && *o == 0x2e0).unwrap();
    let producer = u64::from_le_bytes(
        data[producer_row.1 as usize..producer_row.1 as usize + 8]
            .try_into()
            .unwrap(),
    );
    assert_eq!((producer >> 47) & 1, 1, "the producer writes the carry flag");
}

/// The carry scan refuses the chains the single Maxwell carry flag cannot carry: a
/// producer with no consumer, a consumer with no producer, another carry form between a
/// producer and its consumer, and a plain read of the carry predicate inside the
/// producer's window (the translation writes the flag, not the predicate).
#[test]
fn the_carry_scan_refuses_the_chains_the_flag_cannot_carry() {
    use super::pascal::{Carry, carry_scan};
    let producer = |pu: u32| dec("iadd3_noimm__RRR_RRR", vec![(OP_PU, pu), (OP_PG, 7)]);
    let producer2 = |pu: u32| dec("iadd3_noimm__RRR_RRR", vec![(OP_PU, pu), (OP_PG, 7)]);
    let consumer = |pp: u32| dec("imad_x__RRR_RRR", vec![(OP_PP, pp), (OP_PG, 7), (154, 1)]);
    let reader = dec("sel__RRR_RRR", vec![(46, 0), (OP_PG, 7)]); // a plain read of P0
    // a clean pair passes
    let clean = vec![producer(0), consumer(0)];
    assert!(carry_scan(&clean, 0, &Carry::Producer(0)).is_ok());
    assert!(carry_scan(&clean, 1, &Carry::Consumer(0)).is_ok());
    // a producer whose carry nobody reads refuses
    let orphan = vec![producer(0)];
    assert!(carry_scan(&orphan, 0, &Carry::Producer(0)).is_err());
    // a consumer with no producer before it refuses
    let orphaned = vec![consumer(0)];
    assert!(carry_scan(&orphaned, 0, &Carry::Consumer(0)).is_err());
    // another carry form between the producer and its consumer refuses (the flag is one)
    let inter = vec![producer(0), producer2(2), consumer(0)];
    assert!(carry_scan(&inter, 0, &Carry::Producer(0)).is_err());
    // a plain read of the carry predicate inside the window refuses
    let read = vec![producer(0), reader, consumer(0)];
    assert!(carry_scan(&read, 0, &Carry::Producer(0)).is_err());
}

/// The WIDE chain's 64-bit addend fold adds `(addend, addend+1)` (or `RZ:RZ` when `addend == 255`)
/// to `(dest, dest+1)`: the low word (`IADD[.X] dest.CC, dest, addend`) always publishes its
/// bit-32 carry into the high word and reads the incoming carry iff `xcarry` (`Pp` with `X`),
/// while the high word (`IADD.X dest+1[.CC], dest+1, addend+1`) always reads the low word's
/// carry and publishes the 64-bit carry-out iff `write_cc_hi` (`Pu != PT`), matching the
/// sm_61 oracle (`IADD R4.CC, R4, R6` = 0x5c10800000670404 + `IADD.X R5.CC, R5, R0` =
/// 0x5c10880000070505).
#[test]
fn the_wide_fold_writes_and_reads_the_flag_only_as_the_turing_word_does() {
    use super::pascal::wide_carry_fold;
    // Pu set, X set: low word reads incoming carry and writes bit-32 carry; high word adds
    // addend+1 (R7), reads bit-32 carry, and publishes the 64-bit carry-out.
    let w = wide_carry_fold(12, 6, true, true, 7 << 16);
    assert_eq!((w[0] >> 47) & 1, 1, "low word writes bit-32 carry");
    assert_eq!((w[0] >> 43) & 1, 1, "low word reads incoming carry");
    assert_eq!((w[1] >> 43) & 1, 1, "high word reads bit-32 carry");
    assert_eq!((w[1] >> 47) & 1, 1, "high word publishes 64-bit carry-out for Pu");
    assert_eq!(w[0] & 0xff, 12);
    assert_eq!((w[0] >> 20) & 0xff, 6);
    assert_eq!(w[1] & 0xff, 13);
    assert_eq!((w[1] >> 20) & 0xff, 7, "high word adds Rc+1");
    assert_eq!((w[0] >> 16) & 7, 7, "guarded PT");
    // the X variant of a word that writes no 64-bit carry-out (dbl 0x280: IMAD.WIDE.U32.X
    // with Pu = PT): low word still writes internal bit-32 carry for the high word; high word
    // adds addend+1 (R11) and does NOT write a 64-bit carry-out.
    let w = wide_carry_fold(6, 10, true, false, 7 << 16);
    assert_eq!((w[0] >> 47) & 1, 1, "low word passes internal carry to high word");
    assert_eq!((w[0] >> 43) & 1, 1, "the carry-in is still read");
    assert_eq!((w[1] >> 43) & 1, 1, "high word reads internal carry");
    assert_eq!((w[1] >> 47) & 1, 0, "high word writes no carry when Pu = PT");
    assert_eq!((w[1] >> 20) & 0xff, 11, "high word adds Rc+1");
}

/// The const-bank wide multiply-add (`IMAD.WIDE R2, R2, R3, c[0x0][0x160]`, the address
/// arithmetic of every kernel of the corpus) computes both words of the address: the
/// constant power-of-two multiplier lowers to the native shift pair (the widx461 anchors,
/// `the_constant_wide_multiply_lowers_to_the_native_shift_pair`) plus the const-bank
/// fold - the earlier sm_61 rule produced ONE 32-bit Maxwell IMAD (nvdisasm:
/// `IMAD.U32.U32`, one destination), the high word of the product was never computed and
/// the address was wrong in its upper half.
#[test]
fn the_const_bank_wide_multiply_add_computes_both_words() {
    let opts = Options {
        target_sm: 61,
        ..Options::default()
    };
    let result = translate_with_options(CORPUS_135, true, &opts).unwrap();
    let histo = result.report.iter().find(|f| f.name == "histo").unwrap();
    assert!(histo.refused.is_none(), "histo translates: {:?}", histo.refused);
    let image = crate::elf::Elf::parse(&result.bytes).unwrap();
    let data = &image.sections[image.section(".text.histo").unwrap()].data;
    let map = result.map.unwrap();
    // the words of the source instruction at 0x70 (the wide multiply-add), last two first
    let mut rows: Vec<&(String, u64, u64, String)> = map
        .iter()
        .filter(|(fun, _, o, _)| fun == "histo" && *o == 0x70)
        .collect();
    rows.sort_by_key(|r| r.1);
    // the shift pair (histo's multiplier is the constant 4 in R3, written by the MOV
    // before) plus the two const-bank fold words
    assert_eq!(rows.len(), 4, "the shift pair plus the const-bank fold");
    let word =
        |r: &(String, u64, u64, String)| u64::from_le_bytes(data[r.1 as usize..r.1 as usize + 8].try_into().unwrap());
    let shl = word(rows[0]);
    let shr = word(rows[1]);
    let cc = word(rows[rows.len() - 2]);
    let x = word(rows[rows.len() - 1]);
    let mut d61 = Decoder::new(61);
    assert_eq!(d61.decode(shl as u128).unwrap().name, "Imm_SHL");
    assert_eq!(d61.decode(shr as u128).unwrap().name, "Imm_SHR");
    // the widx4s anchor pair with histo's own registers (dest R2, index R2, guard PT):
    // `SHL R2, R0, 0x2` = 0x3848000000270002, `SHR R3, R0, 0x1e` = 0x3829000001e70003 -
    // the high word shifts by 30, where the old chain's sign word shifted by 31
    assert_eq!(shl, 0x3848000000270202, "the low word SHL i, 2");
    assert_eq!(shr, 0x3829000001e70203, "the high word SHR i, 30, arithmetic");
    assert_eq!(d61.decode(cc as u128).unwrap().name, "Const_IADD");
    assert_eq!(d61.decode(x as u128).unwrap().name, "Const_IADD");
    assert_eq!((cc >> 47) & 1, 1, "the low fold writes the carry");
    // the parameter bank shifts with the target: the Turing addend c[0x0][0x160] (88
    // words) comes out at c[0x0][0x140] (80 words), the second word at c[0x0][0x144] -
    // where the native u64add61 pairing's own fold words read it (cbank_addr61).
    assert_eq!(
        (cc >> 20) & 0x7ffff,
        80,
        "the addend is c[0x0][0x140] (80 words; the Turing c[0x0][0x160] shifted)"
    );
    assert_eq!((x >> 43) & 1, 1, "the high fold reads the carry");
    assert_eq!((x >> 20) & 0x7ffff, 81, "the high addend is c[0x0][0x144]");
}

/// The exits keep their guards: the corpus's `@P0 EXIT` (saxpy 0x50 of the CUDA 13 build)
/// must produce a Maxwell EXIT whose Pg is P0, and the unguarded `EXIT` (0xd0) one whose Pg
/// is PT. The exit rule used to move the Turing Pp (PT) into the Maxwell Pg after the guard,
/// turning every guarded exit unconditional - saxpy's early exit would run on every thread.
#[test]
fn the_exits_keep_their_guards() {
    use crate::rule::{Applied, apply_61, find_rule_61};
    let idx = find_rule_61("exit_", "EXIT").expect("the exit rule is pre-computed");
    let reg = |u: u32| Some(100 + u);
    for (at, want_pg, what) in [(0x50, 0u32, "the guarded exit"), (0xd0, 7, "the unguarded exit")] {
        let record = {
            let bytes = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");
            let off = {
                // saxpy's .text section: find it by name and add the offset
                let image = crate::elf::Elf::parse(bytes).unwrap();
                let mut base = 0u64;
                for s in &image.sections {
                    if s.name == ".text.saxpy" {
                        base = s.offset;
                        break;
                    }
                }
                base + at
            };
            u128::from_le_bytes(bytes[off as usize..off as usize + 16].try_into().unwrap())
        };
        let produced = match apply_61(idx, record, &reg, &Some) {
            Applied::Word(w) => w,
            other => panic!("{} did not apply: {:?}", what, other),
        };
        let pg = ((produced >> 16) & 7) as u32;
        assert_eq!(pg, want_pg, "{} lost its guard: 0x{produced:016x}", what);
    }
}

/// The branches keep their guards: the corpus's `@P0 BRA` (warp_sum 0x80) must produce a
/// Maxwell BRA whose Pg is P0 with no inversion, the `@!P1 BRA` (block_sum 0xf0) one whose
/// Pg is P1 with the inversion, and the unguarded `BRA` (warp_sum 0x1c0) one whose Pg is
/// PT. The bra_ rule used to move the Turing Pp (PT, the FORMAT's trailing second
/// predicate) into the Maxwell Pg after the guard, turning every guarded branch
/// unconditional - the G1 rerun's warp_sum skipped its load for every thread and read
/// zero, and block_sum's `@!P1` loop exit never took (the sImm fields differ per build,
/// each branch's target is the layout pass's own, so the guards and the Test nibble are
/// the assert: the native `@!P1 BRA` anchor is k_basic.sm61 block_sum 0xd8
/// = 0xe24000000809000f, Pg 1, inversion 1, Test 15).
#[test]
fn the_branches_keep_their_guards() {
    use crate::rule::{Applied, apply_61, find_rule_61};
    let reg = |u: u32| Some(100 + u);
    let idx = find_rule_61("bra_", "BRA").expect("the branch rule is pre-computed");
    for (record, want_pg, want_not, what) in [
        (
            0x000fea00038000000000003000000947u128,
            0u64,
            0,
            "the warp_sum @P0 branch",
        ),
        (0x000fea0003800000000000c000009947, 1, 1, "the block_sum @!P1 branch"),
        (0x000fc0000383fffffffffff000007947, 7, 0, "the unguarded branch"),
    ] {
        let produced = match apply_61(idx, record, &reg, &Some) {
            Applied::Word(w) => w as u64,
            other => panic!("{what} did not apply: {other:?}"),
        };
        assert_eq!(
            (produced >> 16) & 7,
            want_pg,
            "{what} lost its guard: 0x{produced:016x}"
        );
        assert_eq!(
            (produced >> 19) & 1,
            want_not,
            "{what}'s inversion moved: 0x{produced:016x}"
        );
        assert_eq!(produced & 0xf, 0xf, "{what} lost the Test default: 0x{produced:016x}");
    }
}

/// The barrier sync is the native word byte for byte: the corpus BAR.SYNC (block_sum 0xe0)
/// produces `BAR.SYNC 0x0` = 0xf0a81b8000070000, the k_basic.sm61 block_sum words at 0xc8
/// and 0x148. The earlier rule's fixed carried the plan steps' defaults there (Ra = RZ,
/// no mode bits), and nvdisasm refused the produced word (`Unrecognized operation for
/// functional unit 'uC'`) - the barrier stands on every block_sum path.
#[test]
fn the_barrier_sync_word_is_the_native_anchor() {
    use crate::rule::{Applied, apply_61, find_rule_61};
    let idx = find_rule_61("bar__SYNC_II_optionalCount_II", "BAR_Sync").expect("the bar rule is pre-computed");
    let produced = match apply_61(idx, 0x000fee00000000000000000000007b1d, &|u| Some(u), &Some) {
        Applied::Word(w) => w as u64,
        other => panic!("the barrier did not apply: {other:?}"),
    };
    assert_eq!(produced, 0xf0a81b8000070000, "the native BAR.SYNC 0x0 anchor word");
}

/// The flow-control words carry the native Test default: the produced EXIT, BRA and NOP are
/// the native saxpy61 anchor words. Maxwell's low nibble is the floating-point Test the
/// descriptions name `Test` in the ENCODING (`CCC_1 = Test`) and `CCTest`/`fcomp` in the
/// FORMAT; the native words carry 15 there (`EXIT` = 0xe30000000007000f at saxpy61 0xf0,
/// `@P0 EXIT` = 0xe30000000000000f at 0x58, `BRA` = 0xe2400fffff87000f at 0xf8, the NOP
/// 0x50b0000000070f00 at 0x50 and 0xe8), and a word with 0 is what the hardware rejects
/// (the G1 launch verification: every kernel faults at its own EXIT, sync 715).
#[test]
fn the_flow_control_words_carry_the_native_test_default() {
    use crate::rule::{Applied, apply_61, find_rule_61};
    let reg = |u: u32| Some(100 + u);
    let record = |section: &str, at: u64| {
        let bytes = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");
        let off = {
            let image = crate::elf::Elf::parse(bytes).unwrap();
            let mut base = 0u64;
            for s in &image.sections {
                if s.name == section {
                    base = s.offset;
                    break;
                }
            }
            base + at
        };
        u128::from_le_bytes(bytes[off as usize..off as usize + 16].try_into().unwrap())
    };
    // The exits are the native anchor words byte for byte (the corpus's own texts: `@P0
    // EXIT` and `EXIT`; the guard rides the Pg move, Test is the unmoved default).
    let idx = find_rule_61("exit_", "EXIT").expect("the exit rule is pre-computed");
    for (at, native, what) in [
        (0x50u64, 0xe30000000000000fu64, "the guarded exit (@P0 EXIT)"),
        (0xd0, 0xe30000000007000f, "the unguarded exit (EXIT)"),
    ] {
        let produced = match apply_61(idx, record(".text.saxpy", at), &reg, &Some) {
            Applied::Word(w) => w as u64,
            other => panic!("{what} did not apply: {other:?}"),
        };
        assert_eq!(
            produced, native,
            "{what}: 0x{produced:016x} against the native saxpy61 word 0x{native:016x}"
        );
    }
    // The branch: the native Test low nibble, the guard kept, the zero defaults zero. The
    // native saxpy61 0xf8 word differs only in sImm (each build's own branch target).
    let idx = find_rule_61("bra_", "BRA").expect("the branch rule is pre-computed");
    let produced = match apply_61(idx, record(".text.saxpy", 0xe0), &reg, &Some) {
        Applied::Word(w) => w as u64,
        other => panic!("the branch did not apply: {other:?}"),
    };
    assert_eq!(
        produced & 0xf,
        0xf,
        "the branch carries the native Test=15: 0x{produced:016x}"
    );
    assert_eq!((produced >> 16) & 7, 7, "the branch keeps its guard: 0x{produced:016x}");
    // The nop is the emitter's padding word, which is the native's (saxpy61 0x50).
    let idx = find_rule_61("nop_", "NOP").expect("the nop rule is pre-computed");
    let produced = match apply_61(idx, record(".text.saxpy", 0xf0), &reg, &Some) {
        Applied::Word(w) => w as u64,
        other => panic!("the nop did not apply: {other:?}"),
    };
    assert_eq!(
        produced, 0x50b0000000070f00,
        "the nop: 0x{produced:016x} against the native 0x50b0000000070f00"
    );
}

/// The other rules whose target classes carry non-zero unmoved defaults hold them in their
/// fixed words, each at the field position the native anchors name: the const load's size 4
/// at [48..50] (flowctl_ldc61 `LDC R0, c[0x3][R4]` = 0xef94003000070400,
/// CInteger_n64_n128=4), the barrier reduction's barmode 2 at [32..34] (flowctl_barred61
/// `BAR.RED.AND 0x0, PT` = 0xf0a81b8a00070000, BarRED=2), the barrier arrive's barmode 1
/// (flowctl_bararv61 `BAR.ARV 0x0, 0x20` = 0xf0a81b8102070000, the same bits = 1), and the
/// video absolute difference's lane mask 15 across the scattered bits [52,51,37,36]
/// (flowctl_vabs61 `VABSDIFF4.U8.U8 R0, R0, RZ, RZ` = 0x50187fb44ff70000). The ENCODING
/// names these operands by words their FORMAT lines spell otherwise (`CInteger_n64_n128`
/// against `size`, `BarRED` against `barmode`, `LaneMask4` against `laneMsk`), so the
/// generator's default read was 0 there. No corpus word reaches these pairs (their
/// rules-sm61.tsv rows carry 0), so the pins are on the table words themselves.
#[test]
fn the_rule_fixed_words_carry_the_anchored_operand_defaults() {
    use crate::rule::find_rule_61;
    for (sm75, target, want, what) in [
        (
            "ldc__RaRZ",
            "I_LDC",
            0xef9400000000ff00u64,
            "the const load's RZ form (the RZ default stays)",
        ),
        (
            "ldc__RaNonRZ",
            "I_LDC",
            0xef94000000000000,
            "the const load's register form",
        ),
        (
            "bar__RED_RI_optionalCount_RI",
            "BAR_Red_a_b",
            0xf0a8180200000000,
            "the barrier reduction",
        ),
        (
            "bar__RED_dfrBlk_RI_optionalCount_RI",
            "BAR_Red_a_b",
            0xf0a8180200000000,
            "the device-scope barrier reduction",
        ),
        (
            "bar__ARV_RI_RI",
            "BAR_Arv_imm_a",
            0xf0a8180100000000,
            "the barrier arrive",
        ),
        (
            "vabsdiff4__RRR_RRR",
            "SImm_VABSDIFF4",
            0x50180034f0000000,
            "the video absolute difference",
        ),
        (
            "vabsdiff4__RRU_RRU",
            "SImm_VABSDIFF4",
            0x50180034f0000000,
            "the video absolute difference (uniform)",
        ),
    ] {
        let idx = find_rule_61(sm75, target).expect(what);
        let r = crate::generated::pascal::SM61_RULES[idx];
        let fixed = (u128::from(r.3) << 64) | u128::from(r.2);
        assert_eq!(fixed, u128::from(want), "{what}: the fixed word of {sm75}");
    }
}

/// The pre-computed const-bank rules carry the parameter shift (conv 8) on the address
/// half of the ConstBankAddress2 move: the Turing words read the kernel parameters at
/// c[0x0][0x160..] (nvdisasm on this corpus: saxpy 0x40's isetp carries Sb_addr 94 words
/// = 0x178 bytes, histo 0x40's 92 words = 0x170), the Maxwell at 0x140 - the raw move
/// would have every executed kernel read its parameters 0x20 bytes off. The produced
/// Const_ISETP words carry the address 8 words lower and are the pre-fix words with only
/// that field moved (the immConstOffset at [20-38], the anchors' field positions).
#[test]
fn the_const_bank_rules_shift_the_parameter_area() {
    use crate::rule::{Applied, apply_61, find_rule_61};
    let idx = find_rule_61("isetp__RCR_RCR", "Const_ISETP").expect("the const isetp rule is pre-computed");
    let reg = |u: u32| Some(100 + u);
    let record = |section: &str, at: u64| {
        let bytes = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");
        let image = crate::elf::Elf::parse(bytes).unwrap();
        let mut base = 0u64;
        for s in &image.sections {
            if s.name == section {
                base = s.offset;
                break;
            }
        }
        u128::from_le_bytes(
            bytes[(base + at) as usize..(base + at) as usize + 16]
                .try_into()
                .unwrap(),
        )
    };
    // saxpy 0x40: Sb_addr 94 words = 0x178 bytes -> 86 words = 0x158 bytes (0x178 - 0x20)
    let produced = match apply_61(idx, record(".text.saxpy", 0x40), &reg, &Some) {
        Applied::Word(w) => w,
        other => panic!("the saxpy isetp did not apply: {other:?}"),
    };
    let produced = produced as u64;
    assert_eq!(
        (produced >> 20) & 0x7ffff,
        86,
        "saxpy's c[0x0][0x178] must come out c[0x0][0x158]: 0x{produced:016x}"
    );
    // The native k_basic.sm61 saxpy word at 0x48, the address register aside: the same
    // source instruction (`ISETP.GE.AND P0, PT, R4, c[0x0][0x178], PT` at the shifted
    // address) is the native build's own `ISETP.GE.AND P0, PT, R0, c[0x0][0x158], PT` =
    // 0x4b6d038005670007; the two builds allocate their own registers (Ra 4 against 0),
    // every encoding field agrees - the destination P0 at [3..5], nPd = PT at [0..2],
    // Pa = PT at [39..41] with no inversion, IsSigned at [48], the compare at [49..51],
    // the const at 86 = c[0x158]. The earlier rule wrote the Turing Pr (PT) into the
    // Maxwell destination-predicate field and the compare's destination was lost
    // (`0x4b6c080005670438`: Pd = 7 = PT, the write discarded), and carried the Turing
    // Pp@not into Pa@not where the native has 0.
    let mask = !(0xffu64 << 8);
    assert_eq!(
        produced & mask,
        0x4b6d038005670007u64 & mask,
        "the native saxpy61 anchor word, the address register aside: 0x{produced:016x}"
    );
    // histo 0x40: Sb_addr 92 words = 0x170 bytes -> 84 words = 0x154 bytes
    let produced = match apply_61(idx, record(".text.histo", 0x40), &reg, &Some) {
        Applied::Word(w) => w,
        other => panic!("the histo isetp did not apply: {other:?}"),
    };
    let produced = produced as u64;
    assert_eq!(
        (produced >> 20) & 0x7ffff,
        84,
        "histo's c[0x0][0x170] must come out c[0x0][0x154]: 0x{produced:016x}"
    );
    // Below the parameter area is the system area, and it is not the two generations'
    // shared one: the Maxwell keeps the six dimensions a word higher than the Turing
    // (blockDim.x the saxpys: Turing c[0x0][0x0], Maxwell c[0x0][0x8]; blockDim.y/z and
    // gridDim.x/y/z the dimy/dimz/gridx/gridy/gridz native builds: Turing 0x4/0x8/0xc/
    // 0x10/0x14, Maxwell 0xc/0x10/0x14/0x18/0x1c) and reads the stack setup at 0x20 where
    // the Turing words say 0x28 (every native sm_61 kernel's `MOV R1, c[0x0][0x20]`).
    // The word 8 of Turing (0x20, the frame walk of __noinline__ calls - k_pairs) has no
    // Maxwell counterpart anchored: native Maxwell call code reads no frame constant, and
    // the word passes as it is, a named limit. The saxpy record with its address patched -
    // through the rule's own addr field id (the conv-8 move's second half: the generator
    // emits the bank half first, the addr half second).
    let r = crate::generated::pascal::SM61_RULES[idx];
    let conv8: Vec<u16> = crate::generated::pascal::SM61_RULE_MOVES[r.4 as usize..(r.4 + r.5) as usize]
        .iter()
        .filter(|&&(_, _, c)| c == 8)
        .map(|&(s, _, _)| s)
        .collect();
    assert_eq!(conv8.len(), 2, "the const-bank move's two halves carry the conv");
    let addr_fid = conv8[1];
    let patch = |word: u128, addr: u64| crate::field::put61(addr_fid, word, addr);
    for (addr, want, what) in [
        (0u64, 2u64, "c[0x0][0x0], blockDim.x, comes out c[0x0][0x8]"),
        (2u64, 4u64, "c[0x0][0x8], blockDim.z, comes out c[0x0][0x10]"),
        (3u64, 5u64, "c[0x0][0xc], gridDim.x, comes out c[0x0][0x14]"),
        (8u64, 8u64, "c[0x0][0x20], the frame walk, stays (no Maxwell anchor)"),
        (10u64, 8u64, "c[0x0][0x28], the stack setup, comes out c[0x0][0x20]"),
        (87, 87, "c[0x0][0x15c], the word below the area, no anchor, stays"),
        (88, 80, "c[0x0][0x160], the area's first word"),
    ] {
        let produced = match apply_61(idx, patch(record(".text.saxpy", 0x40), addr), &reg, &Some) {
            Applied::Word(w) => w,
            other => panic!("{what}: the patched isetp did not apply: {other:?}"),
        };
        assert_eq!(((produced as u64 >> 20) & 0x7ffff), want, "{what}: 0x{produced:016x}");
    }
    // And a word of another bank passes whole: a pool of bank 2 (dbl's DFMA c[0x2][0x0],
    // k_fit's c[0x4][0x0]) is the cubin's own layout - the bank half comes out 2 and the
    // address takes no shift (the address half reads the word's bank; the bank half is a
    // bank number, not an address - through the helper it would come out another bank).
    let bank_fid = conv8[0];
    let patched = {
        let w = record(".text.saxpy", 0x40);
        let addr_fid = conv8[1];
        crate::field::put61(bank_fid, crate::field::put61(addr_fid, w, 0), 2)
    };
    let produced = match apply_61(idx, patched, &reg, &Some) {
        Applied::Word(w) => w as u64,
        other => panic!("the bank-2 word did not apply: {other:?}"),
    };
    assert_eq!((produced >> 34) & 0x1f, 2, "the bank stays 2: 0x{produced:016x}");
    assert_eq!(
        (produced >> 20) & 0x3fff,
        0,
        "the pool's first word takes no shift: 0x{produced:016x}"
    );
}

/// The hand lowerings' const-bank words read the parameters where the Maxwell driver
/// puts them: the address half of every produced word shifts by the target (cbank_addr61;
/// the sm_75 ABI places the parameters at c[0x0][0x160..], Maxwell's at 0x140 - the G1
/// bisect's EIATTR_PARAM_CBANK 0x140 against the refused 0x160 - so a word left at the
/// Turing offset would pass the lookups and read every parameter 0x20 bytes off). The
/// produced words decode field by field at the SM61 field positions the native anchors
/// name (Dest [0-7], RegA [8-15], Pg [16-18], the const word [20-38], writeCC [47],
/// xmode [43], RegB [39]; the anchor `IADD R2.CC, R8, c[0x0][0x148]` = 0x4c10800005270802
/// carries 0x52 in the const field). The system area below 0x160 passes as it is, and the
/// sm_70 path is untouched: a word without uniform operands rides "same" bit for bit.
#[test]
fn the_sm61_const_words_read_the_maxwell_parameter_area() {
    let opts = Options {
        target_sm: 61,
        ..Options::default()
    };
    let result = translate_with_options(CORPUS_135, true, &opts).unwrap();
    let image = crate::elf::Elf::parse(&result.bytes).unwrap();
    let map = result.map.unwrap();
    let words_of = |kernel: &str, section: &str, old: u64| -> Vec<u64> {
        let mut rows: Vec<&(String, u64, u64, String)> =
            map.iter().filter(|(fun, _, o, _)| fun == kernel && *o == old).collect();
        rows.sort_by_key(|r| r.1);
        let data = &image.sections[image.section(section).unwrap()].data;
        rows.iter()
            .map(|r| u64::from_le_bytes(data[r.1 as usize..r.1 as usize + 8].try_into().unwrap()))
            .collect()
    };
    let mut d61 = Decoder::new(61);
    // histo 0xc0: the carry producer `IADD3 R4, P0, R0, c[0x0][0x168], RZ` -> the native
    // pairing's `IADD R4.CC, R0, c[0x0][0x148]`, decoded field by field at the anchor's
    // positions: Dest 4, RegA 0, Pg PT, the const word 82 (0x148 bytes), writeCC 1.
    let words = words_of("histo", ".text.histo", 0xc0);
    assert_eq!(words.len(), 1, "the carry producer is one word");
    let w = words[0];
    assert_eq!(d61.decode(w as u128).unwrap().name, "Const_IADD", "0x{w:016x}");
    assert_eq!(w & 0xff, 4, "Dest = R4: 0x{w:016x}");
    assert_eq!((w >> 8) & 0xff, 0, "RegA = R0: 0x{w:016x}");
    assert_eq!((w >> 16) & 7, 7, "Pg = PT: 0x{w:016x}");
    assert_eq!(
        (w >> 20) & 0x7ffff,
        82,
        "the const word c[0x0][0x148] (82 words; the Turing c[0x0][0x168] less 0x20 bytes): 0x{w:016x}"
    );
    assert_eq!((w >> 47) & 1, 1, "writeCC: 0x{w:016x}");
    assert_eq!(w, 0x4c10800005270004, "the anchor's word with this word's registers");
    // The system area is not the two generations' shared one: the Maxwell keeps the six
    // dimensions a word higher (the dimy/dimz/gridx/gridy/gridz native anchors: Turing
    // c[0x0][0x4/0x8/0xc/0x10/0x14], Maxwell c[0x0][0xc/0x10/0x14/0x18/0x1c]; blockDim.x
    // the saxpys: Turing c[0x0][0x0], Maxwell c[0x0][0x8]) and the stack setup R1 loads
    // reads from 0x20 where the Turing words say 0x28 (every native sm_61 kernel's
    // `MOV R1, c[0x0][0x20]` against every Turing kernel's `c[0x0][0x28]`).
    // histo 0x000's first word: the imad__RRC_RRC load of the stack setup, c[0x0][0x28]
    // (10 words) -> c[0x0][0x20] (8 words).
    let w = words_of("histo", ".text.histo", 0x0)[0];
    assert_eq!(
        (w >> 20) & 0x3fff,
        8,
        "c[0x0][0x28] comes out c[0x0][0x20] (8 words): 0x{w:016x}"
    );
    // block_sum 0x090: the uldc of c[0x0][0x0] (blockDim.x through the uniform bank: the
    // loop that follows divides it by two) comes out c[0x0][0x8] (2 words).
    let w = words_of("block_sum", ".text.block_sum", 0x90)[0];
    assert_eq!(
        (w >> 20) & 0x3fff,
        2,
        "c[0x0][0x0] comes out c[0x0][0x8] (2 words): 0x{w:016x}"
    );
    // warp_sum 0x190: the uldc pair of the Turing c[0x0][0x168]/[0x16c] (90/91 words,
    // Sa_addr 360 bytes) comes out c[0x0][0x148]/[0x14c] (82/83 words).
    let words = words_of("warp_sum", ".text.warp_sum", 0x190);
    assert_eq!(words.len(), 2, "the uldc pair");
    assert_eq!(
        (words[0] >> 20) & 0x7ffff,
        82,
        "the first uldc word is c[0x0][0x148]: 0x{:016x}",
        words[0]
    );
    assert_eq!(
        (words[1] >> 20) & 0x7ffff,
        83,
        "the second uldc word is c[0x0][0x14c]: 0x{:016x}",
        words[1]
    );
    // The sm_70 path is untouched: histo 0x40's isetp (no uniform operands) rides "same",
    // the record bit for bit - the Turing offsets are the Volta driver's own.
    let opts70 = Options {
        target_sm: 70,
        ..Options::default()
    };
    let result70 = translate_with_options(CORPUS_135, true, &opts70).unwrap();
    let map70 = result70.map.unwrap();
    let image70 = crate::elf::Elf::parse(&result70.bytes).unwrap();
    let src = {
        let bytes: &[u8] = CORPUS_135;
        let im = crate::elf::Elf::parse(bytes).unwrap();
        let s = &im.sections[im.section(".text.histo").unwrap()];
        u128::from_le_bytes(s.data[0x40..0x40 + 16].try_into().unwrap())
    };
    let row = map70
        .iter()
        .find(|(fun, _, o, _)| fun == "histo" && *o == 0x40)
        .expect("histo 0x40 in the sm_70 map");
    let out = {
        let data = &image70.sections[image70.section(".text.histo").unwrap()].data;
        u128::from_le_bytes(data[row.1 as usize..row.1 as usize + 16].try_into().unwrap())
    };
    assert_eq!(out, src, "the sm_70 word rides as it was");
}

/// The saxpy FFMA keeps the const bank in the multiply. The corpus word
/// `FFMA R7, R2, c[0x0][0x160], R7` (ffma__RCR_RCR: the class name's C says the bank is the
/// B source) must produce the Maxwell Const_FFMA form - `Ra * c[bank] + Rc`, the native
/// launch-verify anchor `FFMA R0, R4, c[0x0][0x140], R6` = 0x4980030005070400 (k_basic.sm61
/// saxpy 0xb8; this word is it with the corpus's own registers) - the bank in
/// ConstBankAddress2, the register addend at [39..46]. The rule table paired the class with
/// Const1_FFMA, whose opcode 163 nvdisasm reads as `Ra * Rb[39..46] + c[bank]` (mufu61 0x108
/// `FFMA R4, R0, R5, c[0x2][0x4]` = 0x5180028800170004): the bank in the ADDEND, so saxpy
/// computed x[i] * y[i] + a - the arithmetic residual the GPU runs showed (1994 of 2000
/// wrong) with the difftab's FORM row naming the form choice.
#[test]
fn the_ffma_bank_rule_keeps_the_bank_in_the_multiply() {
    use crate::rule::{Applied, apply_61, find_rule_61};
    let idx = find_rule_61("ffma__RCR_RCR", "Const_FFMA")
        .expect("the ffma bank-multiply rule targets the bank-in-multiply form");
    let record = {
        let bytes = CORPUS_135;
        let image = crate::elf::Elf::parse(bytes).unwrap();
        let base = image
            .sections
            .iter()
            .find(|s| s.name == ".text.saxpy")
            .expect("saxpy's section")
            .offset;
        u128::from_le_bytes(
            bytes[(base + 0xb0) as usize..(base + 0xb0) as usize + 16]
                .try_into()
                .unwrap(),
        )
    };
    let reg = |u: u32| Some(u);
    let produced = match apply_61(idx, record, &reg, &Some) {
        Applied::Word(w) => w as u64,
        other => panic!("the ffma word did not apply: {other:?}"),
    };
    // The native anchor 0x4980030005070400 with the corpus word's registers: Rd 7, Ra 2,
    // the bank shifted to the Maxwell parameter area (0x160 -> 0x140, 80 words), Rc 7.
    assert_eq!(
        produced, 0x4980038005070207,
        "the FFMA is not the native Const_FFMA shape with the corpus's operands"
    );
    let d = Decoder::new(61)
        .decode(u128::from(produced))
        .expect("the produced word decodes");
    assert_eq!(d.name, "Const_FFMA", "the form the native pairs with ffma__RCR_RCR");
}

/// The plain loads and stores carry no cache-op hint. The corpus's global memory words
/// (`LDG.E.SYS R2, [R2]`, saxpy 0x90: sco 3, the Turing SCO enum's SYS scope) must produce
/// the native pairing's plain words - every native sm_61 build of the same source carries
/// LDG.E/STG.E with LoadCacheOp/StoreCacheOp 0 (saxpy61 0x00b0 0xeed4200000070404, widx461
/// 0x0088 0xeed4200000070202, `STG.E [R6], R0` = 0xeedc200000070600) - because the SCO
/// values are a memory scope, which the Maxwell LDG/STG have no field for: the raw move
/// landed the SYS scope on the cop value 3, and Maxwell's 3 is CV/WT (`LDG.E.CV`,
/// `STG.E.WT`). The rule pins the anchored scope (SYS) and refuses any other at the
/// application - no native pairing names one (the RED family, whose words carry the GPU
/// scope, drops sco through its own rule).
#[test]
fn the_plain_loads_and_stores_carry_no_cache_op_hint() {
    use crate::rule::{Applied, apply_61, find_rule_61};
    let record = |section: &str, at: u64| {
        let bytes = CORPUS_135;
        let image = crate::elf::Elf::parse(bytes).unwrap();
        let base = image
            .sections
            .iter()
            .find(|s| s.name == section)
            .expect("the section")
            .offset;
        u128::from_le_bytes(
            bytes[(base + at) as usize..(base + at) as usize + 16]
                .try_into()
                .unwrap(),
        )
    };
    let reg = |u: u32| Some(u);
    let idx = find_rule_61("ldg__sImmOffset", "LDG").expect("the ldg rule is pre-computed");
    let load = match apply_61(idx, record(".text.saxpy", 0x90), &reg, &Some) {
        Applied::Word(w) => w as u64,
        other => panic!("the load did not apply: {other:?}"),
    };
    // The native anchor word 0xeed4200000070202 (LDG.E R2, [R2], widx461 0x0088): this
    // corpus load reads the same registers.
    assert_eq!(load, 0xeed4200000070202, "the load is not the plain native LDG.E");
    let idx = find_rule_61("stg__sImmOffset", "STG").expect("the stg rule is pre-computed");
    let store = match apply_61(idx, record(".text.saxpy", 0xc0), &reg, &Some) {
        Applied::Word(w) => w as u64,
        other => panic!("the store did not apply: {other:?}"),
    };
    assert_eq!(
        (store >> 46) & 3,
        0,
        "the store carries a cache-op hint: 0x{store:016x}"
    );
    assert_eq!((store >> 45) & 1, 1, "the store lost its .E");
    assert_eq!((store >> 48) & 7, 4, "the store lost its 32-bit size");
    // a scope the corpus does not carry refuses rather than guessing its Maxwell meaning
    let other = {
        let nid = crate::generated::fields::OP_NAMES
            .iter()
            .position(|&n| n == "sco")
            .expect("the sm_75 field named sco") as u16;
        let d = Decoder::new(75).decode(record(".text.saxpy", 0x90)).unwrap();
        super::util::put_operand(&d, nid, 2, 75).expect("the patched word")
    };
    assert!(
        !matches!(apply_61(idx, other, &reg, &Some), Applied::Word(_)),
        "the GPU-scope load translated with no native pairing"
    );
}
