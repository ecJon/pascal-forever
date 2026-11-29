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
        for (r, chunk) in s.data.chunks_exact(16).enumerate() {
            let word = u128::from_le_bytes(chunk.try_into().unwrap());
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
