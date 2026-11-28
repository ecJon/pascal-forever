//! Decode the instructions of a real sm_61 cubin (`tests/kernels/calib/calib1.cubin`, a ptxas
//! product whose reading nvdisasm confirms) with the generated SM61 tables: every word must
//! decode to a class of the mnemonic nvdisasm prints. The words are those of the cubin's `calib1`
//! function, in section order; the expected mnemonics are nvdisasm's, with its modifier suffixes
//! dropped (`IADD.X` counts as `IADD`): the classes carry the instruction, the suffix is a
//! rendering of its operands.

use vf_tables::pascal::*;

/// (instruction word, mnemonic nvdisasm prints)
const CALIB: [(u64, &str); 24] = [
    (0x4c98078000870001, "MOV"),
    (0xf0c8000002570000, "S2R"),
    (0xf0c8000002170002, "S2R"),
    (0x4f107f8000270003, "XMAD.MRG"),
    (0x4e00010000270002, "XMAD"),
    (0x5b30011800370000, "XMAD.PSL.CBCC"),
    (0x4b6c038005470007, "ISETP.GE.U32.AND"),
    (0x50b0000000070f00, "NOP"),
    (0xe30000000000000f, "EXIT"),
    (0x3848000000270004, "SHL"),
    (0x3828000001e70005, "SHR.U32"),
    (0x4c10800005270402, "IADD"),
    (0x4c10080005370503, "IADD.X"),
    (0xeed4200000070202, "LDG.E"),
    (0x4c10800005070404, "IADD"),
    (0x4c10080005170505, "IADD.X"),
    (0x5c58000000270200, "FADD"),
    (0x5980010000070000, "FFMA"),
    (0x386003ff80070000, "FMNMX"),
    (0x396007ff80070006, "FMNMX"),
    (0x5ba1030000070606, "FCMP.LT"),
    (0xeedc200000070406, "STG.E"),
    (0xe30000000007000f, "EXIT"),
    (0xe2400fffff87000f, "BRA"),
];

fn field_get(word: u64, fid: usize) -> u128 {
    let (offset, len, _mask_lo, _mask_hi, _start) = SM61_FIELDS[fid];
    let mut v = 0u128;
    for k in 0..len as usize {
        let b = SM61_FIELD_BITS[offset as usize + k] as usize;
        v = (v << 1) | ((word as u128 >> b) & 1);
    }
    v
}

/// The candidates of a word, by the same rules the Python decoder applies: the opcode field reads
/// the class's opcode, the constant fields hold their values, the operand fields stay within their
/// domains, the unused bits are clear, and non-alternate classes only.
fn decode(word: u64) -> Vec<&'static str> {
    let w = word as u128;
    let mut out = Vec::new();
    for cls in SM61_CLASSES.iter() {
        let (
            _name,
            mnemonic,
            alternate,
            opcode_fid,
            opcode_value,
            cc_off,
            cc_len,
            dc_off,
            dc_len,
            _op_off,
            _op_len,
            unused_lo,
            unused_hi,
        ) = *cls;
        if alternate {
            continue;
        }
        if field_get(word, opcode_fid as usize) != opcode_value as u128 {
            continue;
        }
        let mut ok = true;
        for k in 0..cc_len as usize {
            let (fid, val) = SM61_CONST_CHECKS[cc_off as usize + k];
            if field_get(word, fid as usize) != val as u128 {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        for k in 0..dc_len as usize {
            let (fid, did) = SM61_DOMAIN_CHECKS[dc_off as usize + k];
            let (doff, dlen) = SM61_DOMAIN_OFFSETS[did as usize];
            let v = field_get(word, fid as usize);
            let found = (0..dlen as usize).any(|k| SM61_DOMAIN_VALUES[doff as usize + k] == v as u32);
            if !found {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let unused = ((unused_hi as u128) << 64) | unused_lo as u128;
        if w & unused != 0 {
            continue;
        }
        out.push(mnemonic);
    }
    out
}

#[test]
fn decodes_a_real_sm61_function() {
    for (word, mnemonic) in CALIB {
        let got = decode(word);
        assert!(!got.is_empty(), "word 0x{:016x}: nothing decoded", word);
        // nvdisasm renders the modifiers of the operands into the mnemonic (`IADD.X`,
        // `LDG.E`): the class carries the instruction, its mnemonic is the first word.
        let base = mnemonic.split('.').next().unwrap();
        assert!(
            got.iter().any(|m| *m == mnemonic || *m == base),
            "word 0x{:016x}: expected mnemonic {}, decoded {:?}",
            word,
            mnemonic,
            got
        );
    }
}
