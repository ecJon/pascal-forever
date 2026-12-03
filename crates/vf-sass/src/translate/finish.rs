//! Finish: resolve branch targets and produce the final code bytes, once every
//! item has its word and its stall.
//!
//! For the Volta target (sm_70) the code is one 16-byte record per item, the
//! control bits in the record's upper half. For the Pascal target (sm_61) the
//! emitter below packs the same items into the native sm_61 stream instead:
//! 32-byte blocks of one 64-bit control word and three 8-byte instruction
//! slots, the control word built here from the dependency structure (the
//! Volta control bits of the items are another architecture's and are not
//! carried over). `reference/control61.py` states the layout and asserts it
//! against the native anchors; its findings are what this emitter follows.

use std::collections::HashMap;

use crate::decode::Decoder;
use crate::field;
use crate::generated::pascal::SM61_OP_NAMES;

use super::util::{find_relative, put_operand_by_class};
use super::{Item, Refused};
use crate::decode::Decoded;

// ---- Finish ----

/// The code of a function, where each of its old offsets now is, and its register count.
pub(super) type Finished = (Vec<u8>, HashMap<u64, u64>, u32);

pub(super) fn finish(
    items: &mut Vec<Item>,
    src: &[Decoded],
    next_register: u32,
    dec70: &mut Decoder,
) -> Result<Finished, Refused> {
    // Decode any items that need it (inserted NOPs)
    for item in items.iter_mut() {
        if item.d.is_none() {
            item.d = Some(
                dec70
                    .decode(item.word)
                    .ok_or_else(|| Refused("inserted NOP is not a valid sm_70 instruction".into()))?,
            );
        }
    }

    if dec70.sm() == 61 {
        return finish61(items, src, next_register, dec70);
    }

    let mut new_of: HashMap<u64, u64> = HashMap::new();
    for (k, item) in items.iter().enumerate() {
        if item.first {
            new_of.insert(16 * item.origin as u64, 16 * k as u64);
        }
    }
    new_of.insert(16 * src.len() as u64, 16 * items.len() as u64);

    for (k, item) in items.iter_mut().enumerate() {
        let Some(d) = item.d.clone() else { continue };
        if let Some(target) = item.target {
            let Some((rel_fid, scale)) = find_relative(&d, dec70.sm()) else {
                return Err(Refused(format!(
                    "the translation of the branch at 0x{:x} has nowhere to say where it goes",
                    16 * item.origin
                )));
            };
            let new_target = new_of[&target];
            let new_offset = (new_target as i64 - 16 * k as i64 - 16).div_euclid(scale as i64);
            let (width, put) = (field::width(rel_fid), field::put as fn(u16, u128, u64) -> u128);
            let mask = (1u64 << width) - 1;
            item.word = put(rel_fid, item.word, (new_offset as u64) & mask);
        }
        if let Some(fix) = item.fix {
            item.word = put_operand_by_class(d.name, item.word, "Sb", new_of[&fix], dec70.sm())?;
        }
        if dec70.decode(item.word).is_none() {
            return Err(Refused(format!(
                "after its operands were set, the instruction for 0x{:x} is not an sm_70 instruction",
                16 * item.origin
            )));
        }
    }

    let code: Vec<u8> = items
        .iter()
        .flat_map(|item| item.word.to_le_bytes().into_iter().take(16))
        .collect();
    let count = next_register + 2;

    Ok((code, new_of, count))
}

// ---- The sm_61 emitter ----

// The layout (reference/control61.py, asserted against the native anchors): a .text
// section is 32-byte blocks; block b holds one 64-bit control word and the three
// instruction slots at 8, 16 and 24. Slot k of the function sits at byte
// 32*(k/3) + 8*(k%3 + 1). The control word packs three 21-bit groups, group k
// governing the slot at 8*(k+1):
//   bits  0.. 4  u         0 only on padding NOPs; 1..15 stall cycles; 16 a dual-issue
//                        pair's first half (this emitter writes no pairs: issuing in
//                        sequence is always right, pairing is a speed choice whose
//                        shape the corpus does not fix for translated code); 17..31
//                        end-of-group codes, written here for the families the native
//                        anchors carry them for
//   bits  5.. 7  write_sb  7 = none, else the scoreboard (0..5) the result is
//                        announced on
//   bits  8..10  read_sb   7 = none, else where "operand read complete" is announced
//   bits 11..16  wait      bit b = wait scoreboard b before issuing
//   bits 17..19  reuse     register-forwarding hints; this emitter writes none (none
//                        is what the words are without them)
//   bit  20      coupled; bit 63 of the word: always clear in native code.
// Branches: target = pc + 8 + sImm, sImm the signed byte distance of the Imm24
// field [20..43] (a multiple of 8, as every slot is 8 bytes; 66 branch samples of
// control61.py --selftest agree).

/// The padding NOP of the sm_61 stream, with u = 0 (saxpy61 block 0x1f8 slot 3;
/// the same word fills every short block of the anchors).
pub(crate) const NOP61: u128 = 0x50b0000000070f00;

/// The plain EXIT of the corpus (saxpy61 at 0xf0: `EXIT` = 0xe30000000007000f),
/// for the body of a refused function of the Pascal target.
pub(crate) const EXIT61: u64 = 0xe30000000007000f;

/// What ptxas 12.9.2 writes for `trap;` on sm_61: `BPT.TRAP 0x1` (group u=29, wr=7, rd=7, wait=0),
/// then `BRA` to itself (`sImm = -8`, group u=31, wr=7, rd=7, wait=0).
pub(crate) const TRAP61: u64 = 0xe3a00000001000c0;
pub(crate) const STAY61: u64 = 0xe2400fffff87000f;

/// Byte offset of the slot of item `k`.
pub(crate) fn slot_offset(k: usize) -> u64 {
    (32 * (k / 3) + 8 * (k % 3 + 1)) as u64
}

/// The 21-bit group the control word carries for one slot. Scoreboards 4 and 6
/// are never written and wait bit 4 is never set: native code never does (520
/// blocks of the anchors), and the emitter allocates none.
pub(crate) fn group61(u: u32, write_sb: u32, read_sb: u32, wait: u32) -> u64 {
    debug_assert!(u <= 31 && write_sb <= 7 && read_sb <= 7 && wait <= 63);
    debug_assert_ne!(write_sb, 4);
    debug_assert_ne!(write_sb, 6);
    debug_assert_ne!(read_sb, 4);
    debug_assert_ne!(read_sb, 6);
    debug_assert_eq!(wait & (1 << 4), 0);
    (u as u64 & 31) | ((write_sb as u64 & 7) << 5) | ((read_sb as u64 & 7) << 8) | ((wait as u64 & 63) << 11)
}

/// (u, write_sb, read_sb, wait) of the control word's group `k`: the inverse of
/// `group61`, for the block builder's packing check and the tests that decode a
/// stream back into its fields.
pub(crate) fn group_of(ctrl: u64, k: usize) -> (u32, u32, u32, u32) {
    let g = (ctrl >> (21 * k)) & ((1 << 21) - 1);
    (
        (g & 31) as u32,
        ((g >> 5) & 7) as u32,
        ((g >> 8) & 7) as u32,
        ((g >> 11) & 63) as u32,
    )
}

/// The control word of one block from its three groups. Bits 20 and 63 stay clear.
pub(crate) fn control_word61(groups: [u64; 3]) -> u64 {
    groups[0] | (groups[1] << 21) | (groups[2] << 42)
}

/// The group fields of a padding NOP: u = 0, no boards, no wait
/// (saxpy61's short blocks, and the NOP fills of block_sum61 at 0x160..).
pub(crate) fn padding_group() -> u64 {
    group61(0, 7, 7, 0)
}

// ---- What an sm_61 instruction reads and writes ----
//
// The SM61 tables carry no reads/writes data (`decode_sm61`), so the emitter takes
// them from the operands: the register and predicate names of `SM61_OP_NAMES`. The
// test `every_operand_name_of_the_stream_is_classified` holds this table against
// every name that occurs on a translated word.

fn nid61(name: &str) -> u16 {
    SM61_OP_NAMES
        .iter()
        .position(|&n| n == name)
        .unwrap_or_else(|| panic!("SM61_OP_NAMES has no {name}")) as u16
}

/// The register and predicate operands by the first two letters of their names:
/// reads are the sources Ra, Rb, Rc (with their modifier forms, `Ra@negate`,
/// `Rb@absolute`, `Rc@invert`, and the RZ alias `Register@RZ` the RED forms take)
/// and the guards Pa, Pg, Ps; writes are Rd and the guards' Pd/nPd. The names that
/// share the letters but name fields (`Round1`, `PO`, `PNWord`) and the constant
/// `Predicate@PT` match none of these two-letter prefixes.
fn reads_reg61(name: &str) -> bool {
    name.starts_with("Ra") || name.starts_with("Rb") || name.starts_with("Rc") || name == "Register@RZ"
}
fn reads_pred61(name: &str) -> bool {
    name.starts_with("Pa") || name == "Pb" || name == "Pc" || name.starts_with("Pg") || name.starts_with("Ps")
}
fn writes_reg61(name: &str) -> bool {
    name.starts_with("Rd")
}
fn writes_pred61(name: &str) -> bool {
    name == "Pd" || name == "nPd"
}

/// An XMAD operand in the high half of a register: the `.H1` forms encode the
/// register with 16 added (DECISIONS-413, the XMAD chain: "`.H1` 后缀 = 操作数高
/// 16 位,寄存器位 +16 编码差"). A high-half read of R n reads what a write of
/// R n wrote, so the emitter tracks that name for it as well.
fn fold_half(mnemonic: &str, reg: u32) -> Option<u32> {
    (mnemonic.starts_with("XMAD") && (16..32).contains(&reg)).then(|| reg - 16)
}

/// What an emitted word reads and writes, as (letter, register) lists with letters
/// 'R' and 'P'.
type Hands = (Vec<(u8, u32)>, Vec<(u8, u32)>);

/// Which of the word's register hands are 64-bit register pairs: (reads pairs,
/// writes pairs). The Maxwell classes are anchor-read (the native dbl61 division,
/// nvdisasm and control61.py's wait-contract replay):
/// - DFMA/DADD/DMUL: the double arithmetic - every register source and the
///   destination is a pair (the descriptions: IDEST_SIZE/ISRC_*_SIZE = 64; their
///   MISALIGNED_REG_ERROR demands even registers).
/// - DSETP: reads two pairs, writes predicates.
/// - the loads and stores of 8 bytes: the size fields say it (LDInteger/CInteger 5;
///   the adapted LDG.E.64/STG.E.64 words carry 5 where the 32-bit words carry 2/4).
///   The load's address read stays a single register (the pair is the data).
/// - I2F with the F64 destination (dstfmt 3, the class the dbl/mathk conversions
///   take): the destination is a pair. The S64 SOURCE reads stay single-named here:
///   the class models no source-width field the hands could read, its producers in
///   the corpus announce no scoreboard (fixed-latency ALU), and the stall floor
///   covers them - recorded, not guessed.
///
/// The pairs are why the 2026-11-30 GPU run's dbl division came out garbage under
/// the correct words: the t-DFMA's write named R4 alone, the MUFU.RCP64H read R5
/// (the pair's high half) found no writer, waited nothing and read the register's
/// leftover context value - the reciprocal was garbage, deterministically per
/// process, on the fast path and behind it every element.
fn pairs61(d: &Decoded) -> (bool, bool) {
    match d.mnemonic {
        "DFMA" | "DADD" | "DMUL" => (true, true),
        "DSETP" => (true, false),
        "LDG" | "LDL" => {
            let sz = d
                .ops
                .iter()
                .find(|&&(n, _)| SM61_OP_NAMES[n as usize] == "LDInteger")
                .map(|&(_, v)| v);
            (false, sz == Some(5))
        }
        "STG" => {
            let sz = d
                .ops
                .iter()
                .find(|&&(n, _)| SM61_OP_NAMES[n as usize] == "CInteger")
                .map(|&(_, v)| v);
            (sz == Some(5), false)
        }
        "LDC" => (false, ((d.word as u64 >> 48) & 7) == 5),
        "I2F" | "F2I" | "F2F" => {
            let w = d.word as u64;
            (((w >> 10) & 3) == 3, ((w >> 8) & 3) == 3)
        }
        _ => (false, false),
    }
}

/// Whether the word reads and writes the carry flag: (reads, writes).
///
/// The flag is one piece of state a word reaches without naming a register. A word in
/// a `.CC` form writes it (`IADD R2.CC, R2, c[0x0][0x140]` = 0x4c10800005070202;
/// `I2I.S32.S32 RZ.CC, R5` = 0x5ce0800000573aff, the native test of a sign bit); a word
/// in an `.X` form reads it (`IADD.X R3, R3, c[0x0][0x144]` = 0x4c10080005170303, the
/// other half of every 64-bit address; `LEA.HI.X`, `ISETP.GE.X.AND`, `IADD32I.X`), and
/// `CSETP` reads nothing else (`CSETP.SFT.AND P0, PT, CC, PT` = 0x50a0038000071507).
/// The descriptions name the read operand `Xm`, `Xm2`, `Xm5` or `Xm6` by class, and
/// the tables carry it as `X`, `xmode` or `XMode`: any of the three set is a read.
/// The GTX 1070 evidence (the dblfix round, 2026-11-30, DECISIONS-413): the flag is
/// not cleared for a new kernel, and an `.X` word issued less than six cycles after its
/// `.CC` producer reads what the previous kernel on the warp slot left.
pub(crate) fn carry61(d: &Decoded) -> (bool, bool) {
    let set = |name: &str| {
        SM61_OP_NAMES
            .iter()
            .position(|&n| n == name)
            .is_some_and(|p| d.op(p as u16) == Some(1))
    };
    let bra_reads_cc = d.mnemonic == "BRA"
        && SM61_OP_NAMES
            .iter()
            .position(|&n| n == "Test")
            .is_some_and(|p| d.op(p as u16).is_some_and(|v| v != 15));
    (
        d.mnemonic == "CSETP" || bra_reads_cc || set("X") || set("xmode") || set("XMode"),
        set("writeCC"),
    )
}

/// Whether `Ra` of a memory instruction is a 64-bit address register pair `(Ra, Ra+1)`
/// (Maxwell `.E` 64-bit addressing: `E == 1`). Without this, `IADD.X shadow+1` immediately
/// before `LDG.E [shadow]` / `STG.E [shadow]` has no detected RAW consumer on `shadow+1`.
fn addr_pair61(d: &Decoded) -> bool {
    matches!(d.mnemonic, "LDG" | "STG" | "LD" | "ST" | "ATOM" | "RED")
        && d.ops.iter().any(|&(n, v)| SM61_OP_NAMES[n as usize] == "E" && v == 1)
}

/// Number of 32-bit registers in the data operand of a global/local/shared memory op
/// (`LDG`/`LDL`/`LDS` `Rd`, `STG`/`STL`/`STS` `Rb`): 2 for 64-bit, 4 for 128-bit, else 1.
fn mem_data_width61(d: &Decoded) -> u32 {
    match d.mnemonic {
        "LDG" | "LDL" => match d
            .ops
            .iter()
            .find(|&&(n, _)| SM61_OP_NAMES[n as usize] == "LDInteger")
            .map(|&(_, v)| v)
        {
            Some(5) => 2,
            Some(6) | Some(7) => 4,
            _ => 1,
        },
        "STG" | "STL" | "STS" => match d
            .ops
            .iter()
            .find(|&&(n, _)| SM61_OP_NAMES[n as usize] == "CInteger")
            .map(|&(_, v)| v)
        {
            Some(5) => 2,
            Some(6) | Some(7) => 4,
            _ => 1,
        },
        "LDS" => match (d.word as u64 >> 48) & 7 {
            5 => 2, // LDS.64 / LDS.U.64 (0xef4d...)
            6 => 4, // LDS.128 / LDS.U.128 (0xef4e...)
            _ => 1,
        },
        "LDC" => match (d.word as u64 >> 48) & 7 {
            5 => 2, // LDC.64 (0xef95...)
            _ => 1,
        },
        _ => 1,
    }
}

/// The reads and writes of an emitted word. RZ (255) and PT (7) are constants and
/// name nothing. The carry flag is the hand ('C', 0).
pub(crate) fn hands61(d: &Decoded, more_reads: &[(u8, u32, u8)], more_writes: &[(u8, u32)]) -> Hands {
    let mut reads: Vec<(u8, u32)> = Vec::new();
    let mut writes: Vec<(u8, u32)> = Vec::new();
    let (reads_carry, writes_carry) = carry61(d);
    let push = |list: &mut Vec<(u8, u32)>, letter: u8, reg: u32| {
        let constant = (letter == b'R' && reg == 255) || (letter == b'P' && reg == 7);
        if !constant && !list.contains(&(letter, reg)) {
            list.push((letter, reg));
        }
    };
    let (read_pairs, write_pairs) = pairs61(d);
    let ra_pair = addr_pair61(d);
    let mem_w = mem_data_width61(d);
    for &(name_id, value) in &d.ops {
        let name = SM61_OP_NAMES[name_id as usize];
        if reads_reg61(name) {
            push(&mut reads, b'R', value);
            if value != 255 {
                if matches!(d.mnemonic, "STG" | "STL" | "STS") && name == "Rb" && mem_w > 1 {
                    for k in 1..mem_w {
                        push(&mut reads, b'R', value + k);
                    }
                } else if read_pairs || (name == "Ra" && ra_pair) {
                    push(&mut reads, b'R', value + 1);
                }
            }
            if let Some(half) = fold_half(d.mnemonic, value) {
                push(&mut reads, b'R', half);
            }
        } else if reads_pred61(name) {
            push(&mut reads, b'P', value);
        } else if writes_reg61(name) {
            push(&mut writes, b'R', value);
            if value != 255 {
                if matches!(d.mnemonic, "LDG" | "LDL" | "LDS" | "LDC") && name == "Rd" && mem_w > 1 {
                    for k in 1..mem_w {
                        push(&mut writes, b'R', value + k);
                    }
                } else if write_pairs {
                    push(&mut writes, b'R', value + 1);
                }
            }
        } else if writes_pred61(name) {
            push(&mut writes, b'P', value);
        }
    }
    for &(letter, register, _) in more_reads {
        push(&mut reads, letter, register);
    }
    for &(letter, register) in more_writes {
        push(&mut writes, letter, register);
    }
    if reads_carry {
        push(&mut reads, b'C', 0);
    }
    if writes_carry {
        push(&mut writes, b'C', 0);
    }
    // P2R reads the predicate register file PR (P0..P6), so it must wait for any preceding
    // predicate writer (ISETP/FSETP/PSETP) to retire.
    if d.mnemonic == "P2R" {
        for p in 0..7u32 {
            push(&mut reads, b'P', p);
        }
    }
    (reads, writes)
}

// ---- The control values of one group ----
//
// Everything here is calibrated on the native anchors (`~/code/pascal-forever-anchors`,
// the 31 cubins reference/control61.py --selftest reads), each value with its source.

/// The end-of-group code of a guarded branch or exit is 29, of an unguarded one 31:
/// every EXIT and BRA of the anchors follows this (`saxpy61`: @P0 EXIT u=29 at 0x58,
/// plain EXIT u=31 at 0xf0, BRA u=31 at 0xf8; `block_sum61`: @!P1 BRA u=29 at 0xd8,
/// @P2 BRA u=29 at 0x158, plain BRA u=31 at 0x1f0; the one exception is a guarded
/// BRA u=22 in `mathk61`).
fn guarded61(d: &Decoded) -> bool {
    // The guard rides Pg (PT = 7 when there is none) and the negated form Pg@not,
    // whose 0 is the disabled form: the native @!P1 BRA of block_sum61 0xd8
    // carries Pg = 1 and Pg@not = 1, the translation's bra rule words carry
    // Pg = 7 with the predicate in Pg@not (an anomaly of the rule reported, not
    // the emitter's), so both fields are read. A BRA with a CC test (`Test != 15`)
    // is also conditional and carries u = 29 (verified on sum oracle `BRA CC.NEU`).
    let (pg, pg_not, test) = (nid61("Pg"), nid61("Pg@not"), nid61("Test"));
    let mut guarded = false;
    for &(name_id, value) in &d.ops {
        if name_id == pg {
            guarded |= value != 7;
        } else if name_id == pg_not {
            guarded |= value != 0;
        } else if d.mnemonic == "BRA" && name_id == test {
            guarded |= value != 15;
        }
    }
    guarded
}

/// u = the end-of-group code of the families the anchors always carry one for, or
/// None for the instructions whose u is a stall count. Sources, per line:
/// - EXIT/BRA/RET: 29 guarded, 31 not (the anchors above; RET's one sample, in
///   `dbl61`, is the unguarded 31).
/// - BRK/SYNC/CAL: 29 (`block_sum61` BRK u=29; `dbl61` SYNC u=29 when unguarded and
///   CAL u=29; SYNC's one guarded sample is 30, a single word).
/// - SSY: 17 (`dbl61` and `block_sum61`, 17 both times); PBK: 15 (`dbl61`).
/// - BAR: 31 (`block_sum61` BAR.SYNC u=31 both times); MEMBAR: 21 (both times).
/// - S2R: 17 (`saxpy61` S2R u=17 at 0x10; the anchors' other S2R codes are 22 and
///   31, the rest of the unestablished 17..31 band).
/// - SHFL: 31 (all five samples, `warp_sum61` and `block_sum61`).
/// - the loads and stores, MUFU and the conversions: 17 (LDG 17 in `saxpy61` at
///   0xb0, LDS 17 in `block_sum61` at 0x1a8, STS 17 at 0xb8, STG 17 at 0x1c8, RED
///   17 in `histo61`; MUFU/F2F/F2I/I2F/I2I all sample 17 among their codes).
fn control_u61(d: &Decoded) -> Option<u32> {
    Some(match d.mnemonic {
        "EXIT" | "BRA" | "RET" => {
            if guarded61(d) {
                29
            } else {
                31
            }
        }
        "BRK" | "SYNC" | "CAL" => 29,
        "SSY" => 17,
        "PBK" => 15,
        "BAR" => 31,
        "MEMBAR" => 21,
        "S2R" => 17,
        "SHFL" => 31,
        // LDG: 18 (stall 2, no-yield), not 17. On GP104, `LDG` with `u = 17` (1-cycle
        // no-yield) faults with CUDA_ERROR_ILLEGAL_ADDRESS (700) on repeated launches of
        // PyTorch's vectorized `expm1` tail path (all 8 tested sizes with `N % 1024 >= 256`);
        // raising `LDG` to `u = 18` (matching `ptxas -arch=sm_61`'s `u >= 18` floor across
        // the 17 PyTorch oracle cubins) passes 400/400 launches across all 8 sizes.
        "LDG" | "LDC" => 18,
        "LDS" | "LDL" | "STS" | "STG" | "RED" | "FLO" | "POPC" => 17,
        // MUFU: 29, the code the native EX2 pairing and the RCP anchor carry in the
        // layout the emitter produces (`t_expf` of the twin ladder: MUFU.EX2 u=29 with
        // its FMUL consumer in the next slot; `mufu61` MUFU.RCP u=29). With the floor's
        // 17 the expf through the layer came out as the bare 2^k scale times the
        // consumer's stale register (exp(-1) = 0.25 = 2^-2 * 1.0 with 1.0 = x*x still
        // in the destination; exp(-4) = 0.0625 = 2^-6 * 4): the same early read the
        // sweep caught on the conversions.
        "MUFU" => 29,
        // RRO: 18, the code both native EX2 pairings carry (`k_basic.sm61` mathk 0x6d0,
        // the t_expf twin's own native 0x108; the class is the EX2's range-reduction
        // partner, see lower_mufu_ex2 in pascal.rs).
        "RRO" => 18,
        // The conversions: 29, not 17. The GTX 1070 said why (the mathk4 source-twin walk,
        // a ladder of sm_61/sm_75 twin kernels approaching the mathk expression stepwise):
        // the layer's same-block FMUL32I -> F2I -> I2F run with the floor's 17 on both
        // conversions converted wrong - the I2F read the register while the F2I's write was
        // still landing (the values came out as the float's bits seen as an integer, and
        // INT_MIN for -0.0), deterministically over six runs, and the element counts of the
        // translated sinf moved 1988/1996 between runs where the write raced farther. With
        // the end code 29 the identical instruction words convert right (6/6 runs), and so
        // do 2 and 22; 17 breaks the pair for every value of the consumer's own code but 0.
        // The natives never place a consumer this tight behind a 17-ended conversion either:
        // the F2I -> I2F pair of one function sits in different blocks there
        // (`k_basic.sm61` mathk 0xb0 u=17, the I2F in the next block at 0xc8 u=29), and the
        // same-block native conversions carry 29 (`t_q` of the twin ladder: F2I u=29, I2F
        // u=29; `rnd61` F2F.F32.F32.TRUNC u=29; `mufu61` MUFU.RCP u=29). 29 is anchored for
        // the family and the only code of the sweep the anchors carry in this layout.
        "F2F" | "F2I" | "I2F" | "I2I" => 29,
        _ => return None,
    })
}

/// Which writers announce a scoreboard, and where. Sources: the writers the native
/// anchors announce on, with no exception in 1560 slots (reference/control61.py),
/// and none of the others ever do, so the emitter follows the native set rather
/// than announcing more:
/// - loads (LDG, LDS, LDL and the atomics, which write their old value):
///   scoreboard 5, the convention of the anchors ("loads conventionally 5";
///   `saxpy61` LDG w5 at 0xb0, `block_sum61` LDG w5 at 0x90; the analysis recorded
///   up to six outstanding announcements on 5). A wait releases the board whole
///   (the hardware counts the announcements down), so a later reader of a second
///   announcement needs no wait of its own.
/// - S2R: 0 then 1 (`saxpy61` S2R w0 at 0x10 and w1 at 0x18; `block_sum61` the
///   same), rotating through 0..3.
/// - MUFU, the conversions, SHFL and the double-precision arithmetic: the lowest
///   free of 0, 1, 2, 3, 5 (native MUFU w0/w1/w3, DADD w0, SHFL w0/w1).
///
/// Scoreboards 4 and 6 are never allocated: native code never writes them, and
/// wait bit 4 is never set.
#[derive(Clone, Copy, PartialEq)]
enum Announces61 {
    Loads,
    S2R,
    Lowest,
}

fn announces61(d: &Decoded) -> Option<Announces61> {
    Some(match d.mnemonic {
        "LDG" | "LDS" | "LDL" | "LDC" => Announces61::Loads,
        _ if d.mnemonic.starts_with("ATOM") => Announces61::Loads,
        "S2R" => Announces61::S2R,
        // FLO, POPC, MUFU, conversions, SHFL, FP64, and FP16 (HADD2/HMUL2/HFMA2/HSET2/HSETP2):
        // all execute on variable-latency pipes on GP104 and announce on the lowest free
        // scoreboard (verified against native k_basic.sm61 half_dot and sm_61 oracle snippets
        // for all five FP16 mnemonics). Without FP16 announcement, half_dot's FADD read stale R6
        // before HMUL2.F32 finished writing it.
        "FLO" | "POPC" | "MUFU" | "F2F" | "F2I" | "I2F" | "I2I" | "SHFL" | "DADD" | "DMUL" | "DFMA" | "DSETP"
        | "HADD2" | "HMUL2" | "HFMA2" | "HSET2" | "HSETP2" => Announces61::Lowest,
        _ => return None,
    })
}

/// Variable-latency instructions whose operand reads occur asynchronously in the
/// LSU / MIO / FP64 / conversion pipes on GP104, so overwriting a source register
/// before the read completes is a hardware WAR hazard unless protected by a read
/// scoreboard (observed on GTX 1070 in PyTorch `CatArrayBatchedCopy_vectorized`:
/// `LDC R8, c[0x0][R4+0x540]` followed by `MOV R4, RZ` clobbered `R4` to `0` on
/// cold-cache warps, reading `c[0x0][0x540]` instead of `c[0x0][0x548]`).
fn is_late_reader61(d: &Decoded) -> bool {
    matches!(d.mnemonic, "STG" | "STS" | "STL" | "ST" | "LD" | "RED")
        || (announces61(d).is_some() && d.mnemonic != "S2R")
}

/// Whether item `k` needs a read scoreboard (`read_board`) to protect its GPR/predicate
/// source operands against a later write (WAR) or loop-back control transfer before
/// `k`'s own `write_board` is guaranteed to be waited.
fn needs_read_board61(items: &[Item], k: usize, d: &Decoded, reads: &[(u8, u32)], writes: &[(u8, u32)]) -> bool {
    if items[k].says {
        return true;
    }
    if !is_late_reader61(d) {
        return false;
    }
    let reg_reads: Vec<(u8, u32)> = reads
        .iter()
        .copied()
        .filter(|&(kind, _)| kind == b'R' || kind == b'P')
        .collect();
    if reg_reads.is_empty() {
        return false;
    }
    let has_write_board = announces61(d).is_some() && !writes.is_empty();
    for item in items.iter().skip(k + 1) {
        let Some(md) = item.d.as_ref() else {
            continue;
        };
        let (m_reads, m_writes) = hands61(md, &item.more_reads, &item.more_writes);
        if m_writes.iter().any(|w| reg_reads.contains(w)) {
            return true;
        }
        if transfers61(md) {
            return md.mnemonic != "EXIT";
        }
        if has_write_board && m_reads.iter().any(|r| writes.contains(r)) {
            // Straight-line consumer waits `k`'s write_board before issuing, guaranteeing
            // `k` has completed both its read and its write before any later instruction.
            return false;
        }
    }
    false
}

/// The stall floor of a writer whose family the native anchors never announce: the
/// smallest u any distance-1 dependent pair of the anchors carries for the family,
/// taken as the family maximum so that no reader family is served too early (the
/// reader families differ: SHL->STG u=2 but SHL->STS u=11 in `block_sum61`).
/// Extracted over all 31 anchors, every distance-1 dependent pair with sub-16 u:
/// - the predicate setters: 13 (ISETP->BRA 13 three times, ISETP->FFMA/ISCADD/
///   LOP32I/SHR/SYNC 13, FSETP->BRA/BRK/FADD/FFMA/FSETP/MOV32I 13, PSETP->IADD32I
///   13; "ISETP-before-branch u=13", the control-word analysis).
/// - LOP: 13 (LOP->MOV 13; LOP32I->LOP32I/SHF sampled 6, which 13 covers).
/// - everything else that writes and does not announce: 6 (FFMA->FFMA 6 six times,
///   FADD->FFMA 6, XMAD->XMAD 6, LEA->IADD 6, LOP32I->SHF 6; the pairs the anchors
///   cover with 2 are store readers, and 6 is above every minimum of their writer
///   families).
fn stall_floor61(d: &Decoded) -> u32 {
    let m = d.mnemonic;
    if (m.ends_with("SETP") && !m.starts_with('D')) || m == "ISET" || m.starts_with("LOP") {
        13
    } else if m == "SHL" {
        // The SHL family's own distance-1 pairs: SHL->STS u=11 (the k_basic.sm61
        // block_sum words: `SHL R5, R7, 0x2` at 0xb0, `STS [R5], R0` at 0xb8, the
        // group of 0xb0 carrying u 11), SHL->STG u=2 - the family maximum 11. The
        // shared-memory strides the translation inserts (`lower_shared_scaled`: the
        // temp SHL, then the access on it) produce exactly this pair in every
        // __shared__ kernel. The floor was raised from 6 for block_sum's sync 700/716,
        // which was the IMAD word's doing and not the shift's (the blk54 round): on
        // the native stream, only the stall changed, the pair came out right in 100
        // launches of 100 at 1 (and an ISCADD three slots before the LDS that reads
        // it needs the stalls between to sum to 4: 0 of 100 at 3). 11 stays what the
        // native carries; it costs waiting and nothing else.
        11
    } else if m.starts_with("XMAD") {
        // The XMAD family's merge forms (`XMAD.MRG`, `XMAD.PSL.CBCC`: the wide
        // multiply's merge and combine) are not nameable in the SM61 decode - their
        // variant bits sit where the class description models nothing - so the family
        // rides the everything-else floor of 6. The GP104 answers them unlike that:
        // block_sum's merge chain faulted at the floor and ran clean with the first
        // two blocks' groups pinned at u 15 (the blk round's NOP bisection and the
        // u15 experiment, DECISIONS-413), and mathk's identical prologue chain made
        // the element count jitter 1994/1996/1996 across runs (the mathk3 round's
        // three runs of the same cubin) once its value faults were fixed - the stale
        // read the floor allows is a race, not a constant. (block_sum's share of that
        // evidence is void since the blk54 round: its fault was the IMAD word's, and
        // every bisection that moved its stalls raced that word; mathk's jitter stands
        // on its own.) 15 is the largest stall the encoding stores; a floor only ever
        // adds waiting, so the anchored XMAD->XMAD 6 is covered.
        15
    } else {
        6
    }
}

/// What the emitter decided for one item.
struct Prepared {
    /// The scoreboard its result is announced on, if its family announces.
    write_board: Option<u32>,
    /// The scoreboard it says "operand read complete" on (`late` items: an
    /// instruction of the program made to say when it has read; the native late
    /// readers carry a read scoreboard the same way, LDG r0 in the anchors).
    read_board: Option<u32>,
    /// The wait mask of its group.
    wait: u32,
    /// The u of its group.
    u: u32,
}

/// A writer that announces nothing, whose result a reader may still reach:
/// which registers, how many cycles of its floor the stalls still owe, who wrote
/// (mnemonic) and where (offset, for the refusal's message).
type Pending = (Vec<(u8, u32)>, i32, String, u64);

/// One scoreboard free again: a wait releases the board whole (the hardware
/// counts the announcements on it down to zero), so every announcement on it has
/// arrived and its later readers are safe without a wait.
fn release(board: u32, busy: &mut [bool; 8], outstanding: &mut Vec<u32>) {
    busy[board as usize] = false;
    outstanding.retain(|&b| b != board);
}

/// A NOP whose group waits every outstanding scoreboard: the boards all free and
/// the stream goes on. The item goes in before item `k` (and its record with the
/// others), so the current item shifts one slot down.
#[allow(clippy::too_many_arguments)]
fn insert_drain61(
    items: &mut Vec<Item>,
    k: usize,
    busy: &mut [bool; 8],
    outstanding: &mut Vec<u32>,
    prepared: &mut Vec<Prepared>,
    dec61: &mut Decoder,
    pending: &mut [Pending],
    carry_owed: &mut i32,
) {
    let mut wait = 0u32;
    for board in outstanding.drain(..) {
        wait |= 1 << board;
        busy[board as usize] = false;
    }
    let origin = items[k].origin;
    let mut item = Item::new(NOP61, origin, "wait", true);
    item.d = Some(dec61.decode(NOP61).expect("the sm_61 padding NOP decodes"));
    items.insert(k, item);
    for entry in pending.iter_mut() {
        entry.1 -= 1; // the drain's own stall is a cycle of distance too
    }
    *carry_owed -= 1; // for the carry flag as well
    prepared.push(Prepared {
        write_board: None,
        read_board: None,
        wait,
        u: 1,
    });
}

/// The stall cycles a carry reader must sit behind the word that wrote the flag.
/// The GTX 1070 evidence (the dblfix round, DECISIONS-413): with the load-address pair
/// of the translated dbl (`IADD R2.CC, R2, c[0x0][0x140]`, `IADD.X R3, R3, c[0x0][0x144]`)
/// pinned at a producer stall of 1..5, the next launch faulted (700) at its first load,
/// the address x + 2^32 - the `.X` word read the carry a previous kernel left, 1 in 1921
/// of 2000 lanes after one run of the translated dbl - and at 6 it loaded right (4 of 4
/// each). The native dbl61 carries 6 on the same pair (`IADD R2.CC, R0, c[0x0][0x140]`
/// at 0x88, u 6), and so does every one of the 104 address pairs of the anchors; the
/// 330 native carry pairs never hold the flag across a control-flow word.
const CARRY_FLOOR: u32 = 6;

/// Whether the word transfers control: after it, the flag was last written by a word
/// of another path, or by none.
fn transfers61(d: &Decoded) -> bool {
    matches!(d.mnemonic, "BRK" | "RET" | "CAL" | "EXIT" | "SYNC")
        || d.mnemonic.starts_with("BRA")
        || d.mnemonic.starts_with("JMX")
}

/// The emitter's pass over the items: scoreboard allocation, wait masks, the stall
/// floor, and drain NOPs where the five scoreboards of {0, 1, 2, 3, 5} are all
/// waiting for a consumer. Scoreboards 4 and 6 are never allocated, so wait bit 4
/// is never set.
fn prepare61(items: &mut Vec<Item>, src: &[Decoded], dec61: &mut Decoder) -> Result<Vec<Prepared>, Refused> {
    let mut prepared: Vec<Prepared> = Vec::new();
    // busy[b]: the scoreboard b holds an announcement no one has waited yet.
    let mut busy = [false; 8];
    let mut outstanding: Vec<u32> = Vec::new();
    // The item each register was last written by (indices are of `prepared`).
    let mut last_writer: HashMap<(u8, u32), usize> = HashMap::new();
    // Outstanding late readers whose `read_board` is still busy: (prepared index, GPR/pred reads).
    let mut active_readers: Vec<(usize, Vec<(u8, u32)>)> = Vec::new();
    let mut pending: Vec<Pending> = Vec::new();
    // The item whose announcements the next one waits whole (`then`/`also`/`says`:
    // the borrowed-register structure the Volta stream carried in its own bits).
    let mut force_next: Option<(usize, bool)> = None;
    let mut s2r_turn = 0usize;
    // The carry flag: the item that last wrote it (an index of `prepared`), and how many
    // of the CARRY_FLOOR cycles the stalls since still owe a reader. A word that
    // transfers control, or that a branch can enter, ends the producer: what the flag
    // holds there was written on another path or by another kernel.
    let targets: std::collections::HashSet<u64> = items.iter().filter_map(|item| item.target).collect();
    let mut carry: Option<usize> = None;
    let mut carry_owed: i32 = 0;

    let mut k = 0;
    while k < items.len() {
        let d = items[k].d.clone().unwrap();
        // The IMAD class reaches no stream. No anchor carries a 0x5a-opcode IMAD word (nvcc
        // emits XMAD and MOV for sm_61), and the word is a race on the GP104: the blk54
        // round's probe - a native nvcc stream with one IADD3 flipped to the word - read
        // the destination back as Ra*Rb + Rc in 12 of 24 launches and as another value in the
        // other 12, at nvcc's own stalls, at u = 15 and behind 90 cycles of NOPs alike; the
        // result reaches a fixed-latency reader on no stall. Announced on a scoreboard and
        // waited by its reader it came right 24 of 24, but the native streams establish no
        // such discipline for the word, so this emitter does not invent one: the register
        // IMADs lower to the MOV and the XMAD chain (instruction.rs), the other forms refuse
        // at their rule, and a word of the class that reaches this emitter anyway stops the
        // function here rather than run as a coin toss (block_sum's `w` was 0x7f82 for 0x80
        // in every launch: the shared loads addressed past their window, sync 700).
        if d.name.contains("IMAD") {
            return Err(Refused(format!(
                "the IMAD word at 0x{:x} ({}): the GP104 delivers the result of a 0x5a-opcode IMAD to a fixed-latency reader in only half the launches, and no native stream establishes the scoreboard discipline the word would need",
                slot_offset(k),
                d.mnemonic
            )));
        }
        let (reads, writes) = hands61(&d, &items[k].more_reads, &items[k].more_writes);
        let (reads_carry, writes_carry) = carry61(&d);
        let mut wait = 0u32;

        // The flag at a branch target: not this path's. (A control transfer itself may
        // read CC — e.g. `BRA CC.NEU` — so `transfers61(&d)` clears `carry` after `d`
        // consumes it below.)
        let is_target = items[k].first && targets.contains(&(16 * items[k].origin as u64));
        if is_target {
            carry = None;
            carry_owed = 0;
        }

        // A reader of the carry flag. The flag must have its producer on this straight
        // path, and CARRY_FLOOR cycles of stall between them: the producer's own and
        // the stalls of the slots between (a word that reads the flag itself adds
        // nothing: its own read may be the early one; an end-of-group code, u >= 16, is
        // not a cycle count). What is missing is raised on the slots between, or on the
        // producer itself where they cannot take it.
        if reads_carry {
            let producer = carry.ok_or_else(|| {
                Refused(format!(
                    "the {} at 0x{:x} reads the carry flag that no word before it on its path wrote: on the GP104 the flag is not cleared for a new kernel, and the word would read what the previous kernel on the warp slot left",
                    d.mnemonic,
                    slot_offset(k)
                ))
            })?;
            let mut left = carry_owed.max(0);
            let mut j = k;
            while left > 0 && j > producer {
                j -= 1;
                let take = (15u32.saturating_sub(prepared[j].u)).min(left as u32);
                prepared[j].u += take;
                left -= take as i32;
            }
            if left > 0 {
                let take = (15u32.saturating_sub(prepared[producer].u)).min(left as u32);
                prepared[producer].u += take;
                left -= take as i32;
            }
            if left > 0 {
                return Err(Refused(format!(
                    "the {} at 0x{:x} reads the carry flag {} cycles closer to the word that wrote it than the GP104 delivers it, and no slot between can stall further",
                    d.mnemonic,
                    slot_offset(k),
                    left
                )));
            }
            carry_owed = 0;
        }

        // The announcements of the item before: `then`/`also` wait both write and read
        // boards whole; `says` alone ("operand read complete" on a memory instruction that
        // reads a pool address register) waits ONLY `read_board`, leaving `write_board`
        // (e.g. SB5 of an LDG) armed for the actual consumer of the loaded data.
        if let Some((j, wait_write)) = force_next.take() {
            let boards = if wait_write {
                [prepared[j].write_board, prepared[j].read_board]
            } else {
                [None, prepared[j].read_board]
            };
            for board in boards.into_iter().flatten() {
                if busy[board as usize] {
                    wait |= 1 << board;
                    release(board, &mut busy, &mut outstanding);
                }
            }
        }

        // The announced results this instruction reads (RAW): wait each board once.
        for key in &reads {
            if let Some(&wi) = last_writer.get(key)
                && let Some(board) = prepared[wi].write_board
                && busy[board as usize]
            {
                wait |= 1 << board;
                release(board, &mut busy, &mut outstanding);
            }
        }
        // WAR: a write to a register still being read by an outstanding late reader waits
        // its read_board before overwriting the register.
        for &(ri, ref r_reads) in &active_readers {
            if writes.iter().any(|w| r_reads.contains(w))
                && let Some(board) = prepared[ri].read_board
                && busy[board as usize]
            {
                wait |= 1 << board;
                release(board, &mut busy, &mut outstanding);
            }
        }
        // WAW: overwriting a register with an in-flight write_board waits that write_board
        // so the older late write cannot land after the newer write.
        for key in &writes {
            if let Some(&wi) = last_writer.get(key)
                && let Some(board) = prepared[wi].write_board
                && busy[board as usize]
            {
                wait |= 1 << board;
                release(board, &mut busy, &mut outstanding);
            }
        }
        active_readers.retain(|&(ri, _)| prepared[ri].read_board.is_some_and(|b| busy[b as usize]));

        // A control transfer (`BRA`/`BRK`/`SYNC`/`CAL`/`RET`/`JMX`) can jump past a fallthrough
        // consumer that later releases a scoreboard in this linear pass (e.g. `LDG.E.128 R4;
        // @!P0 BRA .L_target` where the fallthrough path waits bit 5 and `.L_target` reads R4).
        // Waiting all outstanding scoreboards on the transfer itself (anchored in native sm_61:
        // `BRA` with `wait=0x20`) guarantees every taken and fallthrough path observes them.
        if transfers61(&d) && d.mnemonic != "EXIT" && !outstanding.is_empty() {
            for board in outstanding.drain(..) {
                wait |= 1 << board;
                busy[board as usize] = false;
            }
            active_readers.clear();
        }

        // Distance-1 scoreboard arming on the GP104 (verified on the GTX 1070 + all 17 PyTorch
        // oracle sm_61 cubins): a wait on a board announced by the immediately preceding slot
        // (`write_board` or `read_board`) misses the barrier if that preceding slot runs
        // u = 17 (1-cycle no-yield) or u = 18 (`LDC` read_board -> `MOV`). `ptxas -arch=sm_61`
        // emits u >= 29 for distance-1 `read_sb` waits (`STG`/`LDG` `u = 29`). Raise `u` in
        // `{1, 17, 18}` to `29` whenever this instruction immediately waits on a board
        // announced by the previous slot. The drain above is included.
        if wait != 0
            && let Some(prev) = prepared.last_mut()
        {
            let prev_mask = prev.write_board.map_or(0, |b| 1u32 << b) | prev.read_board.map_or(0, |b| 1u32 << b);
            if (wait & prev_mask) != 0 && matches!(prev.u, 1 | 17 | 18) {
                prev.u = 29;
            }
        }

        // A reader of a result that announces nothing: the floor must be covered
        // by the stalls since the writer. What is missing is raised on the items
        // between, which is always safe; where they cannot take it, the function
        // is refused rather than issued short. (The carry flag has its own accounting
        // above: its debt is not a register's.)
        for key in &reads {
            if *key == (b'C', 0) {
                continue;
            }
            let owing: Vec<usize> = pending
                .iter()
                .enumerate()
                .filter(|(_, (regs, left, _, _))| *left > 0 && regs.contains(key))
                .map(|(i, _)| i)
                .collect();
            for i in owing {
                let mut left = pending[i].1;
                let (who, at) = (pending[i].2.clone(), pending[i].3);
                let mut j = k;
                while left > 0 && j > 0 {
                    j -= 1;
                    // Only a stall count takes more stall: `u >= 16` is a family end code
                    // (control61: 15 PBK, 16 a dual-issue pair, 17..31 the group ends),
                    // whose parameters the native anchors do not establish - raising it
                    // would corrupt the code the group ends with. As written this walk
                    // never reaches such an item anyway (the entry's debt decays by every
                    // intermediate item's own u, and 17 pays more than the largest floor
                    // of 13 - a live entry never survives past a family-code item, and the
                    // walk always covers before it reaches the writer, whose pushed debt
                    // floor - its own u is below its 15 - u headroom); saturating here
                    // keeps it honest if that ever changes, and the refusal below stays
                    // the contract for a dependency nothing between can serve.
                    let take = (15u32.saturating_sub(prepared[j].u)).min(left as u32);
                    prepared[j].u += take;
                    let take = take as i32;
                    left -= take;
                    for entry in pending.iter_mut() {
                        entry.1 -= take;
                    }
                }
                if left > 0 {
                    return Err(Refused(format!(
                        "the {} at 0x{:x} reads what the {} at 0x{:x} wrote with {} cycles of the sm_61 stall floor still owed, and nothing between can stall further: the native streams carry such a dependency on end-of-group codes whose parameters are not established",
                        d.mnemonic,
                        16 * items[k].origin,
                        who,
                        at,
                        left
                    )));
                }
                pending[i].1 = 0;
            }
        }

        // u: the end-of-group code of the family, or the stall: what the schedule
        // left, and what the source record had (a run of items of one source
        // instruction shares its stall, on the run's last item). The Volta pair
        // bit is dropped: this emitter writes no dual-issue pairs.
        //
        // The source record's other control bits (the Turing write and read
        // barriers and its wait mask) do not carry: their numbers are Turing's six
        // scoreboards, and the Maxwell stream's boards are these own (allocation
        // below, from the dependency structure). Nothing of the pascal path relies
        // on those bits — `says` never fires for its items (the sm_61 decode gives
        // every class kind OTHER, so no instruction is marked as reading late) and
        // `then`/`also` stand empty; the borrowed-register protection is the
        // placement's (Borrowed::spans), not the control stream's. So the bits are
        // discarded rather than mapped, and the emitter refuses nothing for them.
        let next_consumes = items.get(k + 1).is_some_and(|next| {
            let nd = next.d.clone().unwrap();
            let (next_reads, _) = hands61(&nd, &next.more_reads, &next.more_writes);
            next_reads.iter().any(|r| writes.contains(r))
        });
        // On GP104, an S2R or LDC whose destination is read in the immediately following slot must
        // carry u = 31 (verified across 492/493 distance-1 LDC consumer waits in 98 sm_61 oracle
        // cubins and native S2R anchors).
        let family_u = if matches!(d.mnemonic, "S2R" | "LDC") && next_consumes {
            Some(31)
        } else {
            control_u61(&d)
        };
        let run_ends = items.get(k + 1).is_none_or(|next| next.origin != items[k].origin)
            && !super::AROUND.contains(&items[k].what);
        let origin_stall = if run_ends {
            src.get(items[k].origin).map_or(0, |s| super::stall_of(s.word)) & 15
        } else {
            0
        };
        let base = super::stall_of(items[k].word).max(origin_stall).clamp(1, 15);
        let u = family_u.unwrap_or(if next_consumes {
            base.max(stall_floor61(&d))
        } else {
            base
        });

        // The board of its result, when its family announces, and its read board when
        // `says` or an upcoming WAR hazard requires one. Allocate both together so that if
        // a drain NOP is needed, it is inserted before committing either board (and the
        // two boards are always distinct).
        let want_read = needs_read_board61(items, k, &d, &reads, &writes);
        let mut write_board = None;
        let mut read_board = None;
        let want_write_kind = if !writes.is_empty() { announces61(&d) } else { None };

        if let Some(kind) = want_write_kind {
            let wanted: &[u32] = match kind {
                Announces61::Loads => &[5],
                Announces61::S2R => {
                    let board = [0u32, 1, 2, 3][s2r_turn % 4];
                    s2r_turn += 1;
                    &[board, 5]
                }
                Announces61::Lowest => &[0, 1, 2, 3, 5],
            };
            let mut wb_opt = wanted
                .iter()
                .copied()
                .find(|b| !busy[*b as usize])
                .or_else(|| (kind == Announces61::Loads).then_some(5));
            let rb_ok = !want_read
                || wb_opt.is_some_and(|wb| [0u32, 1, 2, 3, 5].into_iter().any(|b| b != wb && !busy[b as usize]));
            if wb_opt.is_none() || !rb_ok {
                insert_drain61(
                    items,
                    k,
                    &mut busy,
                    &mut outstanding,
                    &mut prepared,
                    dec61,
                    &mut pending,
                    &mut carry_owed,
                );
                active_readers.clear();
                k += 1;
                wb_opt = Some(if kind == Announces61::Loads { 5 } else { wanted[0] });
            }
            let wb = wb_opt.unwrap();
            busy[wb as usize] = true;
            if !outstanding.contains(&wb) {
                outstanding.push(wb);
            }
            write_board = Some(wb);
        }

        if want_read {
            let rb_opt = [0u32, 1, 2, 3, 5]
                .into_iter()
                .find(|&b| Some(b) != write_board && !busy[b as usize]);
            let board = match rb_opt {
                Some(b) => b,
                None => {
                    // Only reachable when `write_board` is `None` (above handled the both-busy case).
                    insert_drain61(
                        items,
                        k,
                        &mut busy,
                        &mut outstanding,
                        &mut prepared,
                        dec61,
                        &mut pending,
                        &mut carry_owed,
                    );
                    active_readers.clear();
                    k += 1;
                    0
                }
            };
            busy[board as usize] = true;
            if !outstanding.contains(&board) {
                outstanding.push(board);
            }
            read_board = Some(board);
            let reg_reads: Vec<(u8, u32)> = reads
                .iter()
                .copied()
                .filter(|&(kind, _)| kind == b'R' || kind == b'P')
                .collect();
            if !reg_reads.is_empty() {
                active_readers.push((prepared.len(), reg_reads));
            }
        }

        // Time passes: what future readers still owe of each stall-floor writer
        // shrinks by the item's stall; a new write supersedes the old value. The
        // end-of-group codes (u >= 16) pay nothing: the code's number is not a cycle
        // count (the t_q sweep of the source-twin round: the F2I group's code 17 broke
        // the conversion where 29 fixed it, same words - the codes time differently,
        // and by how much is unestablished), and counting them as cycles believed
        // more time had passed than the hardware gives. The GP104 answered exactly
        // that with mathk's powf-skip compare: the FADD of |x|+1 and the FSETP that
        // reads it are separated by an SSY-ended run, the debt was gone by decay, the
        // compare read the register the FADD had not written yet - and only the
        // inputs whose stale value happened to compare equal to the immediate (the
        // x = +-1 elements, whose stale r*z is exactly 1.0) showed it, as powf
        // contributing its skipped-path 1.0.
        for entry in pending.iter_mut() {
            if u < 16 {
                entry.1 -= u as i32;
            }
        }
        pending.retain(|(regs, left, _, _)| *left > 0 && !regs.iter().any(|r| writes.contains(r)));
        if write_board.is_none() && !writes.is_empty() {
            let left = stall_floor61(&d) as i32 - u as i32;
            if left > 0 {
                pending.push((
                    writes.iter().copied().filter(|&key| key != (b'C', 0)).collect(),
                    left,
                    d.mnemonic.to_string(),
                    16 * items[k].origin as u64,
                ));
            }
        }
        for key in &writes {
            last_writer.insert(*key, prepared.len());
        }

        // Time passes for the carry flag too, by stall counts only, and a word that
        // reads the flag pays nothing of its own. A word that writes the flag is the
        // producer from here: what it still owes is the floor less its own stall (a
        // producer ending its group in a family code owes nothing: its reader waits its
        // announced board, the natives carry such producers with the reader in the next
        // slot - `IADD.CC` at 16..22, `I2I RZ.CC` at 29).
        if carry.is_some() {
            carry_owed = if u < 16 && !reads_carry {
                (carry_owed - u as i32).max(0)
            } else {
                carry_owed.max(0)
            };
        }
        if writes_carry {
            carry = Some(prepared.len());
            carry_owed = if u < 16 {
                (CARRY_FLOOR as i32 - u as i32).max(0)
            } else {
                0
            };
        }
        if transfers61(&d) {
            carry = None;
            carry_owed = 0;
        }

        // Whose result (or operand read) the next instruction is made to wait.
        let wait_write = items[k].then.is_some() || !items[k].also.is_empty();
        if wait_write || items[k].says {
            force_next = Some((prepared.len(), wait_write));
        }

        prepared.push(Prepared {
            write_board,
            read_board,
            wait,
            u,
        });
        k += 1;
    }
    Ok(prepared)
}

/// The finish of the Pascal target: the items as the native sm_61 stream.
fn finish61(
    items: &mut Vec<Item>,
    src: &[Decoded],
    next_register: u32,
    dec61: &mut Decoder,
) -> Result<Finished, Refused> {
    let prepared = prepare61(items, src, dec61)?;

    // Where each old offset now is: the slot of the item, in the block stream.
    let mut new_of: HashMap<u64, u64> = HashMap::new();
    for (k, item) in items.iter().enumerate() {
        if item.first {
            new_of.insert(16 * item.origin as u64, slot_offset(k));
        }
    }
    new_of.insert(16 * src.len() as u64, slot_offset(items.len()));

    // Branches: target = pc + 8 + sImm, with sImm the signed byte distance of the
    // field (the native word counts bytes; every slot is 8 bytes, so the distance
    // is a multiple of 8: saxpy61's epilogue BRA at 0xf8, which loops to itself,
    // carries sImm = -8). The scale the sm_61 operand rows carry is 1: bytes.
    for (k, item) in items.iter_mut().enumerate() {
        let Some(d) = item.d.clone() else { continue };
        if let Some(target) = item.target {
            let Some((rel_fid, _)) = find_relative(&d, 61) else {
                return Err(Refused(format!(
                    "the translation of the branch at 0x{:x} has nowhere to say where it goes",
                    slot_offset(k)
                )));
            };
            let new_target = new_of[&target] as i64;
            let new_offset = new_target - slot_offset(k) as i64 - 8;
            if new_offset % 8 != 0 {
                return Err(Refused(format!(
                    "the branch at 0x{:x} targets 0x{:x}, which is not a whole slot away",
                    slot_offset(k),
                    new_target
                )));
            }
            let width = field::width61(rel_fid);
            let mask = (1u64 << width) - 1;
            item.word = field::put61(rel_fid, item.word, (new_offset as u64) & mask);
        }
        if let Some(fix) = item.fix {
            item.word = put_operand_by_class(d.name, item.word, "Sb", new_of[&fix], 61)?;
        }
        if dec61.decode(item.word).is_none() {
            return Err(Refused(format!(
                "after its operands were set, the instruction for 0x{:x} is not an sm_61 instruction",
                slot_offset(k)
            )));
        }
    }

    // The blocks. A branch that targets the end of the function needs the slot
    // past the last item to exist.
    let needs_end_slot =
        items.iter().any(|item| item.target == Some(16 * src.len() as u64)) && items.len().is_multiple_of(3);
    let slots = items.len() + usize::from(needs_end_slot);
    let blocks = slots.div_ceil(3);
    let mut code = Vec::with_capacity(blocks * 32);
    for b in 0..blocks {
        let mut groups = [padding_group(), padding_group(), padding_group()];
        for (j, group) in groups.iter_mut().enumerate() {
            let k = 3 * b + j;
            if k < items.len() {
                let p = &prepared[k];
                let write_sb = p.write_board.unwrap_or(7);
                let read_sb = p.read_board.unwrap_or(7);
                *group = group61(p.u, write_sb, read_sb, p.wait);
                // the packing carries the fields whole: the group reads back the
                // same, which is what a reader of the stream (and the tests) decode
                debug_assert_eq!(group_of(*group, 0), (p.u, write_sb, read_sb, p.wait));
            }
        }
        code.extend_from_slice(&control_word61(groups).to_le_bytes());
        for j in 0..3 {
            let k = 3 * b + j;
            let word = if k < items.len() {
                items[k].word as u64
            } else {
                NOP61 as u64
            };
            code.extend_from_slice(&word.to_le_bytes());
        }
    }
    let count = next_register.max(top_register_61(items, dec61) + 1) + 2;

    Ok((code, new_of, count))
}

/// The highest register the words name (the `Rd`, `Ra`, `Rb`, `Rc`, `Rd2` and
/// `Register@RZ` fields of their sm_61 classes; RZ, 255, is not one). The declared count
/// must cover what the words name: the GTX 1070 answers a kernel that touches a register
/// above its declared count with 715 at the first sync (the launch bisect of the anchors'
/// g1-logs: the same `XMAD.MRG` word with Rd 8 in a kernel of 7 declared registers faults,
/// with Rd 3 or with the count raised runs), and a lowering whose registers the placement
/// did not count (a pool taken wider than its reservation, a register taken at an
/// instruction) wrote above it silently. `next_register + 2` (the formula this scan
/// guards) is the count of the placement; the scan raises it for whatever else the
/// words name.
fn top_register_61(items: &[Item], dec61: &mut Decoder) -> u32 {
    use crate::generated::pascal::{SM61_CLASSES, SM61_FIELD_BITS, SM61_FIELDS, SM61_OPERANDS};
    const REGISTER_FIELDS: [&str; 6] = ["Rd", "Ra", "Rb", "Rc", "Rd2", "Register@RZ"];
    let mut top = 0u32;
    for item in items {
        let Some(d) = dec61.decode(u128::from(item.word as u64)) else {
            continue;
        };
        let word = item.word as u64;
        let cls = SM61_CLASSES[d.class_id as usize];
        for k in 0..cls.10 as usize {
            let (nid, fid, _scale, _kind) = SM61_OPERANDS[cls.9 as usize + k];
            if !REGISTER_FIELDS.contains(&SM61_OP_NAMES[nid as usize]) {
                continue;
            }
            let (offset, len, ..) = SM61_FIELDS[fid as usize];
            let mut mask = 0u64;
            for &bit in &SM61_FIELD_BITS[offset as usize..offset as usize + len as usize] {
                if bit < 64 {
                    mask |= 1u64 << bit;
                }
            }
            if mask == 0 {
                continue;
            }
            let value = (word & mask) >> mask.trailing_zeros();
            if value != 255 {
                top = top.max(value as u32);
            }
        }
    }
    top
}

// ---- The emitter's tests ----
//
// The native references are the anchor cubins (`~/code/pascal-forever-anchors`),
// the words quoted here as control61.py --selftest asserts them; where the corpus
// and a native anchor carry the same shape, the fields must be the same.

#[cfg(test)]
mod emit61_tests {
    use super::*;
    use crate::generated::pascal::{SM61_CLASSES, SM61_OPERANDS};

    const CORPUS_135: &[u8] = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");
    const CORPUS_129: &[u8] = include_bytes!("../../../../tests/kernels/k_basic.129.sm75.cubin");

    /// The group fields of one slot: (u, write_sb, read_sb, wait).
    type GroupFields = (u32, u32, u32, u32);

    /// The control word, the three slot words and their groups of one 32-byte block.
    fn block_of(data: &[u8], b: usize) -> (u64, [u64; 3], [GroupFields; 3]) {
        assert_eq!(
            data.len() % 32,
            0,
            "a .text of {} bytes is not whole blocks",
            data.len()
        );
        let at = b * 32;
        let ctrl = u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
        let mut words = [0u64; 3];
        let mut groups = [(0u32, 0u32, 0u32, 0u32); 3];
        for j in 0..3 {
            words[j] = u64::from_le_bytes(data[at + 8 + 8 * j..at + 16 + 8 * j].try_into().unwrap());
            groups[j] = group_of(ctrl, j);
        }
        (ctrl, words, groups)
    }

    fn translate61(bytes: &[u8]) -> crate::translate::TranslateResult {
        let opts = crate::translate::Options {
            target_sm: 61,
            ..crate::translate::Options::default()
        };
        crate::translate::translate_with_options(bytes, true, &opts).unwrap()
    }

    /// The items of one translated function, in stream order: (offset, word, decoded).
    fn items_of(result: &crate::translate::TranslateResult, kernel: &str) -> Vec<(u64, u64, Decoded)> {
        let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
        let si = elf
            .section(&format!(".text.{kernel}"))
            .unwrap_or_else(|| panic!("no .text.{kernel}"));
        let data = &elf.sections[si].data;
        let mut dec = Decoder::new(61);
        let mut out = Vec::new();
        for entry in result.map.as_ref().unwrap().iter().filter(|(name, ..)| name == kernel) {
            let (off, _, what) = (entry.1, entry.2, &entry.3);
            let word = u64::from_le_bytes(data[off as usize..off as usize + 8].try_into().unwrap());
            let d = dec
                .decode(word as u128)
                .unwrap_or_else(|| panic!("the word at 0x{off:x} of {kernel} ({what}) is no sm_61 instruction"));
            out.push((off, word, d));
        }
        out
    }

    /// The group fields of the item at `off`, read out of the section's bytes.
    fn fields_of(result: &crate::translate::TranslateResult, kernel: &str, off: u64) -> (u32, u32, u32, u32) {
        let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
        let si = elf.section(&format!(".text.{kernel}")).unwrap();
        let data = &elf.sections[si].data;
        let at = (off / 32 * 32) as usize;
        let ctrl = u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
        group_of(ctrl, ((off % 32) / 8 - 1) as usize)
    }

    /// The field id of the operand `operand` of the sm_61 class `class`.
    fn field61_fid(class: &str, operand: &str) -> u16 {
        let nid = SM61_OP_NAMES.iter().position(|&n| n == operand).unwrap() as u16;
        let cls = SM61_CLASSES
            .iter()
            .find(|c| c.0 == class)
            .unwrap_or_else(|| panic!("no class {class}"));
        for &(n, fid, _, _) in &SM61_OPERANDS[cls.9 as usize..(cls.9 + cls.10) as usize] {
            if n == nid {
                return fid;
            }
        }
        panic!("class {class} has no operand {operand}");
    }

    /// The value of the sm_61 field `operand` of the class `class` in `word`.
    fn field61(class: &str, operand: &str, word: u64) -> u64 {
        field::get61(field61_fid(class, operand), word as u128)
    }

    // ---- the format ----

    /// The 64-bit classes move whole register pairs: the emitter's hands must name
    /// both halves, or the second half's readers wait nothing. The GPU evidence
    /// (the dbl division, 2026-11-30): the t-DFMA wrote the pair (R4,R5) while the
    /// hands named R4 alone - the MUFU.RCP64H reading R5 found no writer, waited
    /// nothing, and took R5's leftover context value as the high word of t; the
    /// reciprocal came out garbage (-4.2e12 at x=0 where the native says 1.0),
    /// deterministically per process. The anchors: the native dbl61 division's own
    /// control words (DFMA t w0 wait - its MUFU reader wait=01 one slot later; the
    /// refinement DFMA reading the seed pair wait=01; the STG.E.64 reading the DADD's
    /// result pair), replayed register by register by control61.py's
    /// check_wait_contract.
    #[test]
    fn the_64bit_classes_move_whole_pairs_in_the_hands() {
        let mut dec = Decoder::new(61);
        // the adapted dbl's own words (Fix A's Const_DFMA stream): the t-DFMA, the
        // MUFU.RCP64H, the final DADD and the STG.E.64.
        let dfma = dec.decode(0x5b70070000270204u128).expect("the DFMA decodes");
        let (reads, writes) = hands61(&dfma, &[], &[]);
        assert!(
            writes.contains(&(b'R', 4)) && writes.contains(&(b'R', 5)),
            "the DFMA's write names the pair: {writes:?}"
        );
        assert!(
            reads.contains(&(b'R', 2)) && reads.contains(&(b'R', 3)),
            "the DFMA's x read names the pair: {reads:?}"
        );
        let mufu = dec.decode(0x5080000000670507u128).expect("the MUFU decodes");
        let (mureads, muwrites) = hands61(&mufu, &[], &[]);
        assert!(
            mureads.contains(&(b'R', 5)) && muwrites.contains(&(b'R', 7)),
            "the MUFU.RCP64H reads t's high half and writes the seed high half: {mureads:?} {muwrites:?}"
        );
        // and the translated dbl carries the waits the contract then demands: the
        // MUFU waits the t-writer's board, the STG.E.64 waits its value pair's.
        let result = translate61(CORPUS_135);
        let items = items_of(&result, "dbl");
        let mufu_at = items
            .iter()
            .position(|(_, _, d)| d.mnemonic == "MUFU")
            .expect("dbl has its MUFU");
        let t_writer = items[..mufu_at]
            .iter()
            .rev()
            .find(|(_, _, d)| d.mnemonic == "DFMA")
            .expect("the t-DFMA before the MUFU");
        let (_, tboard, _, _) = fields_of(&result, "dbl", t_writer.0);
        let (_, _, _, mufu_wait) = fields_of(&result, "dbl", items[mufu_at].0);
        assert!(
            tboard != 7 && mufu_wait & (1 << tboard) != 0,
            "the MUFU waits the t-pair writer's board {tboard}: its wait is {mufu_wait:#06b}"
        );
        let stg_at = items
            .iter()
            .rposition(|(_, _, d)| d.mnemonic == "STG")
            .expect("dbl has its store");
        let dadd = items[..stg_at]
            .iter()
            .rev()
            .find(|(_, _, d)| d.mnemonic == "DADD")
            .expect("the DADD before the store");
        let (_, dboard, _, _) = fields_of(&result, "dbl", dadd.0);
        let (_, _, _, stg_wait) = fields_of(&result, "dbl", items[stg_at].0);
        assert!(
            dboard != 7 && stg_wait & (1 << dboard) != 0,
            "the STG.E.64 waits the value pair's writer's board {dboard}: its wait is {stg_wait:#06b}"
        );
    }
    #[test]
    fn the_control_word_packs_three_groups_and_reads_back() {
        let native = 0x001fd842fec20ff1u64; // saxpy61 block 1
        let (u0, w0, r0, wait0) = group_of(native, 0);
        let (u1, w1, r1, wait1) = group_of(native, 1);
        let (u2, w2, r2, wait2) = group_of(native, 2);
        assert_eq!((u0, w0, r0, wait0), (17, 7, 7, 1));
        assert_eq!((u1, w1, r1, wait1), (22, 7, 7, 2));
        assert_eq!((u2, w2, r2, wait2), (22, 7, 7, 0));
        let packed = control_word61([
            group61(u0, w0, r0, wait0),
            group61(u1, w1, r1, wait1),
            group61(u2, w2, r2, wait2),
        ]);
        // the one difference to the native word is its reuse marks (bits 17..19 of
        // each group), which the emitter does not carry: clear them and the words
        // agree.
        let without_reuse = native & !(0x7u64 << 17) & !(0x7u64 << (21 + 17)) & !(0x7u64 << (42 + 17));
        assert_eq!(
            packed, without_reuse,
            "the packing reproduces the native control word without its reuse marks"
        );
        // bit 20 of a group and bit 63 of the word stay clear in native code, so
        // the emitter's packing cannot set them either.
        for b in 0..3 {
            assert_eq!((packed >> (21 * b + 20)) & 1, 0, "group bit 20 set in group {b}");
        }
        assert_eq!((packed >> 63) & 1, 0, "word bit 63 set");
        // the padding group is the u = 0, no-board, no-wait group.
        assert_eq!(padding_group(), group61(0, 7, 7, 0));
    }

    /// The slots sit at 8, 16 and 24 of each 32-byte block: five items become two
    /// blocks, the last block's empty slots padding NOP words with u = 0. The
    /// words are the native saxpy61 ones (block 0 and the first slots of block 1),
    /// and the S2R boards follow the native (w0, then w1).
    #[test]
    fn five_items_fill_two_blocks_with_padding_nops() {
        let words: [u64; 5] = [
            0x4c98078000870001, // MOV R1, c[0x0][0x20]      (saxpy61 0x08)
            0xf0c8000002570000, // S2R R0, SR_CTAID.X        (saxpy61 0x10)
            0xf0c8000002170002, // S2R R2, SR_TID.X          (saxpy61 0x18)
            0x4f107f8000270003, // XMAD.MRG R3, R0, c.H1, RZ (saxpy61 0x28)
            0x4e00010000270002, // XMAD R2, R0, c[0x8], R2   (saxpy61 0x30)
        ];
        let mut dec = Decoder::new(61);
        let mut items: Vec<Item> = words
            .iter()
            .enumerate()
            .map(|(k, &w)| {
                let mut item = Item::new(w as u128, k, "same", true);
                item.first = true;
                item.d = dec.decode(w as u128);
                item
            })
            .collect();
        // no source stalls: the src records are bare words.
        let src: Vec<Decoded> = (0..6)
            .map(|i| Decoded {
                word: i as u128,
                class_id: 0,
                kind: crate::decode::Kind::OTHER,
                mnemonic: "",
                name: "",
                ops: Vec::new(),
                reads: Vec::new(),
                writes: Vec::new(),
            })
            .collect();
        let mut dec61 = Decoder::new(61);
        let (code, new_of, _) = finish61(&mut items, &src, 8, &mut dec61).unwrap();
        assert_eq!(code.len(), 64, "two blocks for five items");
        let (_, w0, g0) = block_of(&code, 0);
        assert_eq!([w0[0], w0[1], w0[2]], [words[0], words[1], words[2]]);
        assert_eq!(g0[1].0, 17, "the S2R carries its family code (saxpy61 0x10: u=17)");
        assert_eq!(g0[1].1, 0, "the first S2R announces scoreboard 0 (saxpy61: w0)");
        assert_eq!(g0[2].0, 17, "the second S2R carries its family code");
        assert_eq!(g0[2].1, 1, "the second S2R announces scoreboard 1 (saxpy61: w1)");
        let (ctrl1, w1, g1) = block_of(&code, 1);
        assert_eq!(w1[0], words[3]);
        assert_eq!(w1[1], words[4]);
        assert_eq!(w1[2], NOP61 as u64, "the empty slot is a padding NOP");
        assert_eq!(g1[2], (0, 7, 7, 0), "the padding NOP carries u = 0 and no boards");
        assert_eq!((ctrl1 >> 63) & 1, 0);
        // the map: each item's slot offset (8, 16, 24, then the next block's 40 and 48).
        assert_eq!(new_of[&0], 8);
        assert_eq!(new_of[&16], 16);
        assert_eq!(new_of[&32], 24);
        assert_eq!(new_of[&48], 40);
        assert_eq!(new_of[&64], 48);
    }

    // ---- the relocation ----

    /// target = pc + 8 + sImm with sImm signed, counting 8-byte units. The native
    /// word pins the arithmetic: saxpy61's epilogue BRA at 0xf8 targets 0xf0, and
    /// its Imm24 [20..43] holds (0xf0 - 0xf8 - 8) / 8 = -2.
    #[test]
    fn a_branch_relocates_in_bytes_with_base_pc_plus_eight() {
        let native_bra: u64 = 0xe2400fffff87000f; // saxpy61 0xf8, BRA to 0xf0
        let imm = field61("BRA", "sImm", native_bra);
        let signed = if imm >= (1 << 23) {
            imm as i64 - (1 << 24)
        } else {
            imm as i64
        };
        // the field counts bytes: the BRA loops to its own slot, so target =
        // pc + 8 + sImm gives sImm = -8.
        assert_eq!(signed, -8, "the native word's sImm is (target - pc - 8) in bytes");
        // the same arithmetic through the emitter: item 1 a BRA to item 0.
        let mut dec = Decoder::new(61);
        let s2r = 0xf0c8000002570000u64; // S2R R0 (saxpy61 0x10)
        let bra = native_bra & !(0xFFFFFFu64 << 20); // the BRA with its target cleared
        let mut items: Vec<Item> = Vec::new();
        let mut s2r_item = Item::new(s2r as u128, 0, "same", true);
        s2r_item.first = true;
        s2r_item.d = dec.decode(s2r as u128);
        items.push(s2r_item);
        let mut bra_item = Item::new(bra as u128, 1, "same", true);
        bra_item.first = true;
        bra_item.target = Some(0); // the old offset of item 0
        bra_item.d = dec.decode(bra as u128);
        items.push(bra_item);
        let src: Vec<Decoded> = (0..3)
            .map(|i| Decoded {
                word: i as u128,
                class_id: 0,
                kind: crate::decode::Kind::OTHER,
                mnemonic: "",
                name: "",
                ops: Vec::new(),
                reads: Vec::new(),
                writes: Vec::new(),
            })
            .collect();
        let mut dec61 = Decoder::new(61);
        let (code, _, _) = finish61(&mut items, &src, 8, &mut dec61).unwrap();
        // item 0 sits at 8, the BRA at 16: sImm = 8 - 16 - 8 = -16 bytes.
        let got = field61("BRA", "sImm", u64::from_le_bytes(code[16..24].try_into().unwrap()));
        assert_eq!(
            got,
            (-16i64) as u64 & 0xFFFFFF,
            "the emitter relocates in bytes like the native word"
        );
        // and forward: item 0 a BRA to item 1 (slot 16): sImm = 16 - 8 - 8 = 0.
        let mut items2: Vec<Item> = Vec::new();
        let mut b0 = Item::new(bra as u128, 0, "same", true);
        b0.first = true;
        b0.target = Some(16);
        b0.d = dec.decode(bra as u128);
        items2.push(b0);
        let mut s1 = Item::new(s2r as u128, 1, "same", true);
        s1.first = true;
        s1.d = dec.decode(s2r as u128);
        items2.push(s1);
        let (code2, _, _) = finish61(&mut items2, &src, 8, &mut dec61).unwrap();
        let got2 = field61("BRA", "sImm", u64::from_le_bytes(code2[8..16].try_into().unwrap()));
        assert_eq!(got2, 0, "a branch to the next slot carries sImm 0 (two slots on)");
        // and backward over one slot: item 1 a BRA to item 0 is -16 bytes, as the
        // native self-loop's -8 for a half-slot distance shows the unit.
    }

    // ---- the corpus streams ----

    /// Every .text of both translated corpora is whole 32-byte blocks whose words
    /// all decode as sm_61 instructions or are the padding NOP, with the control
    /// words' invariants of the native streams: bit 63 clear, group bit 20 clear,
    /// no scoreboard 4 or 6, no wait bit 4, u = 0 only on padding NOPs, and a
    /// padding NOP carries no boards and no wait.
    #[test]
    fn the_translated_corpus_is_whole_native_blocks() {
        for corpus in [CORPUS_135, CORPUS_129] {
            let result = translate61(corpus);
            let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
            let mut dec = Decoder::new(61);
            let mut checked_blocks = 0;
            for s in &elf.sections {
                if !s.name.starts_with(".text.") {
                    continue;
                }
                assert_eq!(s.data.len() % 32, 0, "{} is not whole 32-byte blocks", s.name);
                for b in 0..s.data.len() / 32 {
                    let (ctrl, words, groups) = block_of(&s.data, b);
                    checked_blocks += 1;
                    assert_eq!((ctrl >> 63) & 1, 0, "{} block {b}: bit 63 set", s.name);
                    for j in 0..3 {
                        let (u, write_sb, read_sb, wait) = groups[j];
                        assert_eq!(
                            (ctrl >> (21 * j + 20)) & 1,
                            0,
                            "{} block {b} group {j}: bit 20 set",
                            s.name
                        );
                        assert_ne!(write_sb, 4, "{} block {b} group {j}: scoreboard 4 written", s.name);
                        assert_ne!(write_sb, 6, "{} block {b} group {j}: scoreboard 6 written", s.name);
                        assert_ne!(read_sb, 4, "{} block {b} group {j}: read scoreboard 4", s.name);
                        assert_ne!(read_sb, 6, "{} block {b} group {j}: read scoreboard 6", s.name);
                        assert_eq!(wait & (1 << 4), 0, "{} block {b} group {j}: wait bit 4 set", s.name);
                        let word = words[j];
                        if word == NOP61 as u64 && u == 0 {
                            assert_eq!(
                                (write_sb, read_sb, wait),
                                (7, 7, 0),
                                "{} block {b} group {j}: a u = 0 NOP with boards",
                                s.name
                            );
                            continue;
                        }
                        assert!(
                            u >= 1,
                            "{} block {b} group {j}: u = 0 on {:?}",
                            s.name,
                            dec.decode(word as u128).map(|d| d.name.to_string())
                        );
                        assert!(
                            dec.decode(word as u128).is_some(),
                            "{} block {b}: the word {word:#018x} is no sm_61 instruction",
                            s.name
                        );
                    }
                }
            }
            assert!(checked_blocks > 20, "the corpora produced only {checked_blocks} blocks");
        }
    }

    /// Every announced result is waited for by its readers: replaying the stream
    /// register by register, a reader of a register whose last writer announced a
    /// scoreboard finds that bit in its wait mask (or an instruction since has
    /// waited the board, which releases the whole board). This is the contract the
    /// native streams hold (control61.py's check_wait_contract) and the emitter's.
    #[test]
    fn the_wait_contract_holds_in_the_translated_stream() {
        for corpus in [CORPUS_135, CORPUS_129] {
            let result = translate61(corpus);
            for kernel in ["saxpy", "histo", "warp_sum", "block_sum"] {
                let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
                let si = match elf.section(&format!(".text.{kernel}")) {
                    Some(si) => si,
                    None => continue, // refused: no translated stream
                };
                let data = &elf.sections[si].data;
                let mut dec = Decoder::new(61);
                // the announcements not waited yet, as (board, registers)
                let mut outstanding: Vec<(u32, Vec<(u8, u32)>)> = Vec::new();
                let mut checks = 0;
                for entry in result.map.as_ref().unwrap().iter().filter(|(name, ..)| name == kernel) {
                    let off = entry.1 as usize;
                    let block_at = (off / 32) * 32;
                    let ctrl = u64::from_le_bytes(data[block_at..block_at + 8].try_into().unwrap());
                    let (u, write_sb, read_sb, wait) = group_of(ctrl, (off % 32) / 8 - 1);
                    let _ = u;
                    let word = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as u128;
                    let Some(d) = dec.decode(word) else { continue };
                    let (reads, writes) = hands61(&d, &[], &[]);
                    // the readers wait, and the board is released whole
                    for key in &reads {
                        if let Some(&mut (board, _)) = outstanding.iter_mut().find(|(_, regs)| regs.contains(key)) {
                            let waited_here = (wait >> board) & 1 != 0;
                            assert!(
                                waited_here,
                                "{kernel} at 0x{off:x} ({}) reads {key:?} announced on {board} with wait {:06b}",
                                d.name, wait
                            );
                            checks += 1;
                            outstanding.retain(|(b, _)| *b != board);
                            break;
                        }
                    }
                    if wait != 0 {
                        outstanding.retain(|(b, _)| (wait >> b) & 1 == 0);
                    }
                    let _ = read_sb;
                    if write_sb != 7 && !writes.is_empty() {
                        outstanding.push((write_sb, writes));
                    }
                }
                // saxpy: two S2R edges and the two loads stacked on one board = 3;
                // the others have more.
                assert!(checks >= 3, "{kernel}: only {checks} wait cases");
            }
        }
    }

    /// The saxpy shape where the dependency structure matches the native one:
    /// the two S2R results announce 0 and 1 (native saxpy61 0x10 w0, 0x18 w1), the
    /// first readers wait them (native XMAD wait=01 and wait=02 in block 1), the
    /// loads announce 5 (native LDG w5 at 0xb0) and their consumer waits bit 5
    /// (native FFMA wait=20 at 0xd0), the guarded EXIT carries 29 and the final
    /// one 31 (native 0x58 u=29, 0xf0 u=31).
    #[test]
    fn the_saxpy_shape_matches_the_native_one() {
        let result = translate61(CORPUS_135);
        let items = items_of(&result, "saxpy");
        // the two S2Rs and their boards
        let s2rs: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, (_, _, d))| d.mnemonic == "S2R")
            .map(|(k, _)| k)
            .collect();
        assert!(s2rs.len() >= 2, "saxpy lost its S2Rs");
        for (n, &k) in s2rs.iter().take(2).enumerate() {
            let f = fields_of(&result, "saxpy", items[k].0);
            assert_eq!(f.0, 17, "S2R {n}: the family code (saxpy61: u=17)");
            assert_eq!(f.1, n as u32, "S2R {n} announces scoreboard {n} (saxpy61: w0 then w1)");
        }
        // the first reader of each S2R's destination waits its board
        for (n, &k) in s2rs.iter().take(2).enumerate() {
            let (_, _, wd) = &items[k];
            let dest = wd
                .ops
                .iter()
                .find(|&&(nid, _)| SM61_OP_NAMES[nid as usize].starts_with("Rd"))
                .unwrap()
                .1;
            let reader = items[k + 1..]
                .iter()
                .enumerate()
                .find(|(_, (_, _, d))| {
                    let (reads, _) = hands61(d, &[], &[]);
                    reads.contains(&(b'R', dest))
                })
                .expect("no reader of the S2R's destination");
            let f = fields_of(&result, "saxpy", reader.1.0);
            assert_eq!(
                f.3 & (1 << n),
                1 << n,
                "the first reader of S2R {n}'s register waits its board (native: wait={:06b})",
                1 << n
            );
        }
        // the loads announce 5, and the instruction that consumes a load waits it
        let loads: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, (_, _, d))| matches!(d.mnemonic, "LDG" | "LDS" | "LDL"))
            .map(|(k, _)| k)
            .collect();
        assert!(loads.len() >= 2, "saxpy lost its loads");
        for &k in &loads {
            let f = fields_of(&result, "saxpy", items[k].0);
            assert_eq!(f.1, 5, "the load announces 5 (native saxpy61 LDG: w5)");
        }
        let consumer = loads[loads.len() - 1]
            + 1
            + items[loads[loads.len() - 1] + 1..]
                .iter()
                .enumerate()
                .find(|(_, (_, _, d))| {
                    let (reads, _) = hands61(d, &[], &[]);
                    let (_, lwrites) = hands61(&items[loads[loads.len() - 1]].2, &[], &[]);
                    reads.iter().any(|r| lwrites.contains(r))
                })
                .map(|(dk, _)| dk)
                .expect("nothing reads the last load's result");
        let f = fields_of(&result, "saxpy", items[consumer].0);
        assert_eq!(
            f.3 & (1 << 5),
            1 << 5,
            "the load's consumer waits bit 5 (native FFMA: wait=20)"
        );
        // the exits: guarded 29, unguarded 31
        for (_, _, d) in items.iter().filter(|(_, _, d)| d.mnemonic == "EXIT") {
            let (_, writes) = hands61(d, &[], &[]);
            let _ = writes;
            let pg = d
                .ops
                .iter()
                .find(|&&(nid, _)| SM61_OP_NAMES[nid as usize] == "Pg")
                .map(|&(_, v)| v);
            let f = fields_of(&result, "saxpy", {
                items
                    .iter()
                    .find(|(_, _, dd)| std::ptr::eq(dd, d))
                    .map(|(off, ..)| *off)
                    .unwrap()
            });
            if pg.is_some_and(|v| v != 7) {
                assert_eq!(f.0, 29, "the guarded EXIT carries 29 (native saxpy61 0x58: u=29)");
            } else {
                assert_eq!(f.0, 31, "the unguarded EXIT carries 31 (native saxpy61 0xf0: u=31)");
            }
        }
    }

    /// The block_sum shape: a guarded BRA carries 29 (native 0xd8 @!P1 BRA u=29)
    /// and an unguarded one 31, BAR.SYNC carries 31 and MEMBAR 21 (native 0xc8 and
    /// 0xd0), a store reading a loaded register waits bit 5 (native STS 0xb8
    /// wait=20), and every branch's target is pc + 8 + 8*sImm of where the map
    /// says it goes.
    #[test]
    fn the_block_sum_shape_matches_the_native_one() {
        let result = translate61(CORPUS_135);
        let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
        let si = elf.section(".text.block_sum").expect("block_sum translated");
        let data = &elf.sections[si].data;
        let items = items_of(&result, "block_sum");
        let mut guarded_bras = 0;
        for (off, _, d) in &items {
            let f = fields_of(&result, "block_sum", *off);
            match d.mnemonic {
                "BRA" => {
                    let guarded = d.ops.iter().any(|&(nid, v)| {
                        let name = SM61_OP_NAMES[nid as usize];
                        (name == "Pg" && v != 7) || (name == "Pg@not" && v != 0)
                    });
                    if guarded {
                        assert_eq!(f.0, 29, "the guarded BRA carries 29 (native block_sum61 0xd8: u=29)");
                        guarded_bras += 1;
                    } else {
                        assert_eq!(f.0, 31, "the unguarded BRA carries 31 (native 0x1f0: u=31)");
                    }
                }
                "BAR" => assert_eq!(f.0, 31, "BAR.SYNC carries 31 (native block_sum61 0xc8: u=31)"),
                "MEMBAR" => assert_eq!(f.0, 21, "MEMBAR carries 21 (native block_sum61 0xd0: u=21)"),
                _ => {}
            }
        }
        assert!(guarded_bras >= 1, "block_sum lost its guarded branches");
        // a store that reads what a load wrote waits bit 5 (native STS wait=20)
        let stores_reading_loads = items.windows(2).any(|w| {
            let ld_writes = hands61(&w[0].2, &[], &[]).1;
            let (reads, _) = hands61(&w[1].2, &[], &[]);
            matches!(w[0].2.mnemonic, "LDG" | "LDS")
                && matches!(w[1].2.mnemonic, "STS" | "STG")
                && reads.iter().any(|r| ld_writes.contains(r))
        });
        if stores_reading_loads {
            let k = items
                .windows(2)
                .position(|w| {
                    let ld_writes = hands61(&w[0].2, &[], &[]).1;
                    let (reads, _) = hands61(&w[1].2, &[], &[]);
                    matches!(w[0].2.mnemonic, "LDG" | "LDS")
                        && matches!(w[1].2.mnemonic, "STS" | "STG")
                        && reads.iter().any(|r| ld_writes.contains(r))
                })
                .unwrap();
            let f = fields_of(&result, "block_sum", items[k + 1].0);
            assert_eq!(
                f.3 & (1 << 5),
                1 << 5,
                "the store reading the load waits bit 5 (native STS 0xb8: wait=20)"
            );
        }
        // every branch lands in range and on a whole slot, and where it lands is
        // an instruction of the map or a padding NOP (the emitter's relocation
        // arithmetic itself is the unit test above; this is the stream's property).
        let places: Vec<u64> = result
            .map
            .as_ref()
            .unwrap()
            .iter()
            .filter(|(name, ..)| name == "block_sum")
            .map(|entry| entry.1)
            .collect();
        let mut branches = 0;
        for (off, word, d) in &items {
            if !matches!(d.mnemonic, "BRA" | "SSY" | "PBK") {
                continue;
            }
            let cls = SM61_CLASSES.iter().find(|c| c.1 == "BRA").unwrap();
            let fid = field61_fid(cls.0, "sImm");
            let imm = field::get61(fid, *word as u128);
            let imm = if imm >= 1 << 23 {
                imm as i64 - (1 << 24)
            } else {
                imm as i64
            };
            // the field counts bytes (every slot is 8)
            let landing = *off as i64 + 8 + imm;
            assert!(
                landing >= 0 && (landing as usize) < data.len(),
                "the branch at 0x{off:x} leaves the function"
            );
            assert_eq!(landing % 8, 0, "the branch at 0x{off:x} lands off-slot");
            let on_an_instruction = places.contains(&(landing as u64))
                || u64::from_le_bytes(data[landing as usize..landing as usize + 8].try_into().unwrap()) == NOP61 as u64;
            assert!(
                on_an_instruction,
                "the branch at 0x{off:x} lands where no instruction is"
            );
            branches += 1;
        }
        assert!(branches >= 2, "block_sum has only {branches} branches");
    }

    /// Every operand name that occurs on a translated word is one the emitter
    /// classifies (a register or predicate read/write) or one named here as a
    /// field: a new register-like operand name the classifier misses would make
    /// the dependency tracking blind to it.
    #[test]
    fn every_operand_name_of_the_stream_is_classified() {
        let classified =
            |name: &str| reads_reg61(name) || reads_pred61(name) || writes_reg61(name) || writes_pred61(name);
        // names of these letters that are fields, not registers or predicates
        let ignored: &[&str] = &[
            "Predicate@PT",
            "PO",
            "PNWord",
            "Round1",
            "RedOp",
            "POP",
            "RROOp",
            "Pb@not",
            "Pc@not",
        ];
        let mut seen: std::collections::BTreeMap<String, bool> = std::collections::BTreeMap::new();
        for corpus in [CORPUS_135, CORPUS_129] {
            let result = translate61(corpus);
            let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
            let mut dec = Decoder::new(61);
            for s in &elf.sections {
                if !s.name.starts_with(".text.") {
                    continue;
                }
                for b in 0..s.data.len() / 32 {
                    let (_, words, _) = block_of(&s.data, b);
                    for word in words {
                        if word == NOP61 as u64 {
                            continue;
                        }
                        if let Some(d) = dec.decode(word as u128) {
                            for &(nid, _) in &d.ops {
                                let name = SM61_OP_NAMES[nid as usize];
                                if (name.starts_with('R') || name.starts_with('P') || name == "nPd")
                                    && !classified(name)
                                {
                                    assert!(
                                        ignored.contains(&name),
                                        "{}: the operand {} of {} is neither classified nor a known field",
                                        s.name,
                                        name,
                                        d.name
                                    );
                                }
                                seen.insert(name.to_string(), classified(name));
                            }
                        }
                    }
                }
            }
        }
        // the corpus does exercise the classes this is about
        for name in [
            "Ra",
            "Rb",
            "Rc",
            "Rd",
            "Pd",
            "Pg",
            "nPd",
            "Ra@negate",
            "Rb@absolute",
            "Ra@invert",
        ] {
            assert!(seen.contains_key(name), "the corpus never produced the operand {name}");
        }
    }
    /// The emitter refuses a word of the IMAD class should one reach it. No native anchor
    /// carries a 0x5a-opcode IMAD word (nvcc emits XMAD and MOV for sm_61), and on the GP104
    /// the word is a race: the blk54 round's probe, a native nvcc stream with one IADD3
    /// flipped to the word, read the destination back as Ra*Rb + Rc in 12 of 24 launches and
    /// as another value in the other 12, at nvcc's own stalls, at u = 15 and behind 90 cycles
    /// of NOPs alike. The register IMADs lower to the MOV and the XMAD chain before they come
    /// here and the other forms refuse at their rule; this is what stops a word of the class
    /// that another path makes. It is block_sum's own word until that round: with it in the
    /// stream the kernel's `w` was 0x7f82 for 0x80 in every launch (sync 700).
    #[test]
    fn the_emitter_refuses_an_imad_word() {
        let mut dec61 = Decoder::new(61);
        let one = |word: u128, dec61: &mut Decoder| {
            let mut item = Item::new(word, 0, "the word", true);
            item.d = Some(dec61.decode(word).expect("the word decodes"));
            vec![item]
        };
        let word = 0x5a0009000ff7ff03u128; // `IMAD.U32.U32 R3, RZ, RZ, R18`, block_sum's
        let mut items = one(word, &mut dec61);
        let refused = match prepare61(&mut items, &[], &mut dec61) {
            Err(refused) => refused,
            Ok(_) => panic!("an IMAD word must not be emitted"),
        };
        assert!(
            refused.0.contains("IMAD") && refused.0.contains("half the launches"),
            "the refusal names the word and the law: {}",
            refused.0
        );
        // the MOV it lowers to passes the same emitter
        let mut items = one(0x5c98078001270003u128, &mut dec61);
        assert!(
            prepare61(&mut items, &[], &mut dec61).is_ok(),
            "the register MOV is emitted"
        );
    }

    /// Every conversion of the translated mathk ends its group with 29, the code the
    /// natives carry for the family in the layout the emitter produces (the comment at
    /// control_u61 has the GTX 1070 sweep: the floor's 17 made the F2I -> I2F pairs
    /// convert wrong - the consumer read the register while the write was still
    /// landing, and the translated sinf's element counts moved 1988/1996 between
    /// runs). With 29 the identical instruction words convert right.
    #[test]
    fn the_conversions_end_their_groups_with_the_native_code() {
        for corpus in [CORPUS_135, CORPUS_129] {
            let result = translate61(corpus);
            // the 129 corpus's mathk refuses on the unanchored imad_wide register form
            // (its own, older story): the tests below are about the translated stream
            if result.map.as_ref().unwrap().iter().all(|(name, ..)| name != "mathk") {
                continue;
            }
            let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
            let Some(si) = elf.section(".text.mathk") else {
                panic!("mathk is not translated");
            };
            let data = &elf.sections[si].data;
            let mut dec = Decoder::new(61);
            let mut checks = 0;
            for entry in result.map.as_ref().unwrap().iter().filter(|(name, ..)| name == "mathk") {
                let off = entry.1 as usize;
                let word = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as u128;
                let Some(d) = dec.decode(word) else { continue };
                if !matches!(d.mnemonic, "F2I" | "I2F" | "F2F" | "I2I") {
                    continue;
                }
                let block_at = (off / 32) * 32;
                let ctrl = u64::from_le_bytes(data[block_at..block_at + 8].try_into().unwrap());
                let (u, _, _, _) = group_of(ctrl, (off % 32) / 8 - 1);
                assert_eq!(u, 29, "mathk {} at 0x{:x} ends its group with {u}, not 29", d.name, off);
                checks += 1;
            }
            assert!(checks >= 3, "only {checks} conversion words found in mathk");
        }
    }

    /// Every EX2 of the translated mathk carries its RRO.EX2 partner in the slot
    /// right before it with the same source register (lower_mufu_ex2's comment: the
    /// lone MUFU.EX2 word converted garbage on the GP104, the expf of every input a
    /// bare power of two, exp(-1) = 2^-2 exactly, exp(0) = 0, exp(-inf) = +inf).
    #[test]
    fn the_ex2_carries_its_rro_partner() {
        for corpus in [CORPUS_135, CORPUS_129] {
            let result = translate61(corpus);
            // the 129 corpus's mathk refuses on the unanchored imad_wide register form
            // (its own, older story): the tests below are about the translated stream
            if result.map.as_ref().unwrap().iter().all(|(name, ..)| name != "mathk") {
                continue;
            }
            let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
            let Some(si) = elf.section(".text.mathk") else {
                panic!("mathk is not translated");
            };
            let data = &elf.sections[si].data;
            let mut dec = Decoder::new(61);
            let mut ex2s = 0;
            let offs: Vec<usize> = result
                .map
                .as_ref()
                .unwrap()
                .iter()
                .filter(|(name, ..)| name == "mathk")
                .map(|(_, off, _, _)| *off as usize)
                .collect();
            for k in 1..offs.len() {
                let (prev, at) = (offs[k - 1], offs[k]);
                let adjacent = at == prev + 8 || (prev % 32 == 24 && at == prev + 16);
                if !adjacent {
                    continue;
                }
                let word = u64::from_le_bytes(data[at..at + 8].try_into().unwrap()) as u128;
                let Some(d) = dec.decode(word) else { continue };
                if d.mnemonic != "MUFU" || (word >> 20) & 0xf != 2 {
                    // the MufuOp field sits at [20..23] (the sm_61 tables; the EX2 = 2)
                    continue;
                }
                let pword = u64::from_le_bytes(data[prev..prev + 8].try_into().unwrap()) as u128;
                let Some(pd) = dec.decode(pword) else { continue };
                assert_eq!(
                    pd.mnemonic, "RRO",
                    "the MUFU.EX2 at 0x{at:x} has no RRO.EX2 in the slot before it"
                );
                assert_eq!(
                    (pword >> 20) & 0xff, // the RRO's Rb [20..27]
                    (word >> 8) & 0xff,   // the MUFU's Ra [8..15]
                    "the RRO of the EX2 at 0x{at:x} reads another register than the MUFU"
                );
                ex2s += 1;
            }
            assert!(ex2s >= 1, "no EX2 found in the translated mathk");
        }
    }

    // ---- the carry flag ----

    /// The slots of one translated function in stream order: (offset, u, decoded). The
    /// control words are not slots.
    fn slots_of(result: &crate::translate::TranslateResult, kernel: &str) -> Vec<(u64, u32, Decoded)> {
        let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
        let si = elf.section(&format!(".text.{kernel}")).unwrap();
        let data = &elf.sections[si].data;
        let mut dec = Decoder::new(61);
        let mut out = Vec::new();
        for off in (0..data.len() as u64).step_by(8) {
            if off % 32 == 0 {
                continue;
            }
            let word = u64::from_le_bytes(data[off as usize..off as usize + 8].try_into().unwrap());
            let d = dec.decode(word as u128).expect("every slot is an sm_61 word");
            out.push((off, fields_of(result, kernel, off).0, d));
        }
        out
    }

    /// The carry flag is a hand of its own, ('C', 0): a word in a `.CC` form writes it and a
    /// word in an `.X` form reads it. dbl's own address pair (the adapted 135 stream): `IADD
    /// R2.CC, R2, c[0x0][0x140]` at 0x98 and `IADD.X R3, R3, c[0x0][0x144]` at 0xa8.
    #[test]
    fn the_carry_flag_is_a_hand() {
        let mut dec = Decoder::new(61);
        let hands = |word: u128, dec: &mut Decoder| {
            let d = dec.decode(word).expect("the word decodes");
            hands61(&d, &[], &[])
        };
        let (reads, writes) = hands(0x4c10800005070202, &mut dec); // IADD R2.CC, R2, c[0x0][0x140]
        assert!(writes.contains(&(b'C', 0)), "the .CC add writes the carry: {writes:?}");
        assert!(!reads.contains(&(b'C', 0)));
        let (reads, writes) = hands(0x4c10080005170303, &mut dec); // IADD.X R3, R3, c[0x0][0x144]
        assert!(reads.contains(&(b'C', 0)), "the .X add reads the carry: {reads:?}");
        assert!(!writes.contains(&(b'C', 0)));
        let (reads, writes) = hands(0x5c10880000c70606, &mut dec); // IADD.X R6.CC, R6, R12: both
        assert!(reads.contains(&(b'C', 0)) && writes.contains(&(b'C', 0)));
        let (reads, writes) = hands(0x5c10000000470404, &mut dec); // IADD R4, R4, R4: neither
        assert!(!reads.contains(&(b'C', 0)) && !writes.contains(&(b'C', 0)));
        let (_, writes) = hands(0x5ce0800000573aff, &mut dec); // the native I2I.S32.S32 RZ.CC, R5
        assert!(writes.contains(&(b'C', 0)));
        let (reads, _) = hands(0x50a0038000071507, &mut dec); // the native CSETP.SFT.AND P0, PT, CC, PT
        assert!(reads.contains(&(b'C', 0)));
    }

    /// Every carry read of the translated streams sits at least the native's six cycles of stall
    /// behind the word that wrote the carry: the producer's stall and the stalls of every slot
    /// between (an end-of-group code, u >= 16, is not a cycle count and adds nothing). The
    /// GTX 1070 evidence (the dblfix round, 2026-11-30): the flag is not cleared for a new
    /// kernel - after one run of the translated dbl, whose last `.CC` add leaves a carry of 1,
    /// 1921 of 2000 lanes of the next launch read 1 before writing any carry - and a `.X`
    /// add issued one cycle after its `.CC` producer reads that leftover, not the producer's:
    /// with the load address pair of dbl pinned at u 1..5 the next launch faulted (700) at its
    /// first load, the address x + 2^32, and at 6 it loaded right (4 of 4 each). The native
    /// dbl61 carries 6 on the same pair (`IADD R2.CC, R0, c[0x0][0x140]` at 0x88, u 6), and so
    /// does every one of the 104 address pairs of the anchors.
    #[test]
    fn the_carry_reaches_its_reader_after_the_native_six() {
        for corpus in [CORPUS_135, CORPUS_129] {
            let result = translate61(corpus);
            let elf = crate::elf::Elf::parse(&result.bytes).unwrap();
            let kernels: Vec<String> = elf
                .sections
                .iter()
                .filter(|s| s.name.starts_with(".text."))
                .map(|s| s.name[6..].to_string())
                .collect();
            let mut pairs = 0;
            for kernel in &kernels {
                let slots = slots_of(&result, kernel);
                // where the branches of the stream go (pc + 8 + sImm, bytes): a word there is
                // the entry of a path
                let entries: std::collections::HashSet<u64> = slots
                    .iter()
                    .filter_map(|(off, _, d)| {
                        let (fid, scale) = find_relative(d, 61)?;
                        Some((*off as i64 + 8 + field::signed61(fid, d.word) * scale as i64) as u64)
                    })
                    .collect();
                let mut producer: Option<(u64, u32, u32)> = None; // (offset, distance, the producer's u)
                for (off, u, d) in &slots {
                    // read off the words themselves, not through the emitter's hands
                    let flag = |name: &str| d.op(nid61(name)) == Some(1);
                    let reads = d.mnemonic == "CSETP"
                        || flag("X")
                        || flag("XMode")
                        || (matches!(d.mnemonic, "IADD" | "IADD32I" | "ISCADD" | "LEA" | "IADD3") && flag("xmode"));
                    let writes = flag("writeCC");
                    if reads {
                        let (at, distance, producer_u) = producer.unwrap_or_else(|| {
                            panic!("{kernel} 0x{off:x}: a carry read follows no carry write on its path")
                        });
                        pairs += 1;
                        assert!(
                            distance >= 6,
                            "{kernel} 0x{off:x} reads the carry {distance} cycles after the write at 0x{at:x} (producer u {producer_u}); the native carries 6"
                        );
                    }
                    if transfers61(d) || entries.contains(off) {
                        producer = None; // another path's flag, or none
                    }
                    if writes {
                        producer = Some((*off, if *u < 16 { *u } else { 6 }, *u));
                    } else if let Some(p) = producer.as_mut()
                        && !reads
                        && *u < 16
                    {
                        p.1 += *u;
                    }
                }
            }
            assert!(pairs >= 6, "the corpus carries carry chains");
        }
    }

    /// The emitter's own accounting on hand-made words: a write to the address register
    /// between the pair does not pay the flag's debt (the flag is not that register), and a
    /// slot between that ends its group in a family code takes no stall and cannot be raised:
    /// in both the producer holds the six.
    #[test]
    fn the_carry_debt_is_not_the_registers() {
        let mut dec61 = Decoder::new(61);
        let one = |word: u128, dec61: &mut Decoder| {
            let mut item = Item::new(word, 0, "the word", true);
            item.d = Some(dec61.decode(word).expect("the word decodes"));
            item
        };
        let producer = 0x4c10800005070202u128; // IADD R2.CC, R2, c[0x0][0x140]
        let consumer = 0x4c10080005170303u128; // IADD.X R3, R3, c[0x0][0x144]
        let mov = 0x5c98078000470006u128; // MOV R6, R4 (the native mathk61 word)

        let mut items = vec![
            one(producer, &mut dec61),
            one(mov, &mut dec61),
            one(consumer, &mut dec61),
        ];
        let prepared = prepare61(&mut items, &[], &mut dec61).expect("the pair is emitted");
        let stalls: Vec<u32> = prepared.iter().map(|p| p.u).collect();
        assert!(
            stalls[0] + stalls[1] >= 6,
            "the stalls from the producer to the reader: {stalls:?}"
        );
    }

    /// A carry read after a control transfer, or at a branch target, has no producer on its
    /// path: the flag there is another path's, or the previous kernel's. Both refuse.
    #[test]
    fn a_carry_read_across_control_flow_refuses() {
        let mut dec61 = Decoder::new(61);
        let one = |word: u128, dec61: &mut Decoder, origin: usize| {
            let mut item = Item::new(word, origin, "the word", true);
            item.d = Some(dec61.decode(word).expect("the word decodes"));
            item
        };
        let producer = 0x4c10800005070202u128; // IADD R2.CC, R2, c[0x0][0x140]
        let consumer = 0x4c10080005170303u128; // IADD.X R3, R3, c[0x0][0x144]
        let bra = 0xe2400fffff87000fu128; // BRA, the native saxpy61 epilogue (to itself)
        assert!(dec61.decode(bra).is_some(), "the BRA decodes");

        // after a control transfer
        let mut items = vec![
            one(producer, &mut dec61, 0),
            one(bra, &mut dec61, 1),
            one(consumer, &mut dec61, 2),
        ];
        let refused = match prepare61(&mut items, &[], &mut dec61) {
            Err(refused) => refused,
            Ok(_) => panic!("a carry read after a branch must not be emitted"),
        };
        assert!(
            refused.0.contains("carry") && refused.0.contains("IADD"),
            "{}",
            refused.0
        );

        // at a branch target: a branch above jumps to the reader over its producer
        let mut items = vec![
            one(bra, &mut dec61, 0),
            one(producer, &mut dec61, 1),
            one(consumer, &mut dec61, 2),
        ];
        items[0].target = Some(16 * items[2].origin as u64);
        items[2].first = true; // the reader is where the branch lands
        let refused = match prepare61(&mut items, &[], &mut dec61) {
            Err(refused) => refused,
            Ok(_) => panic!("a carry read at a branch target must not be emitted"),
        };
        assert!(refused.0.contains("carry"), "{}", refused.0);
    }

    /// A carry read that no word of the stream wrote refuses: the flag holds what the previous
    /// kernel on the warp slot left (the probe above), so such a read is a coin toss on the
    /// value and on the address it may build.
    #[test]
    fn a_carry_read_no_word_wrote_refuses() {
        let mut dec61 = Decoder::new(61);
        let one = |word: u128, dec61: &mut Decoder| {
            let mut item = Item::new(word, 0, "the word", true);
            item.d = Some(dec61.decode(word).expect("the word decodes"));
            item
        };
        let consumer = 0x4c10080005170303u128; // IADD.X R3, R3, c[0x0][0x144]
        let mut items = vec![one(consumer, &mut dec61)];
        let refused = match prepare61(&mut items, &[], &mut dec61) {
            Err(refused) => refused,
            Ok(_) => panic!("a carry read no word wrote must not be emitted"),
        };
        assert!(
            refused.0.contains("carry") && refused.0.contains("IADD"),
            "the refusal names the flag and the word: {}",
            refused.0
        );
        // with its producer the same word is emitted, and the producer holds the native six
        let producer = 0x4c10800005070202u128; // IADD R2.CC, R2, c[0x0][0x140]
        let mut items = vec![one(producer, &mut dec61), one(consumer, &mut dec61)];
        let prepared = prepare61(&mut items, &[], &mut dec61).expect("the pair is emitted");
        assert_eq!(prepared[0].u, 6, "the producer's stall");
    }

    /// Every sm_61 FP16 instruction (`HMUL2`, `HADD2`, `HFMA2`, `HSET2`, `HSETP2`, words from
    /// ptxas 12.9.2 -arch=sm_61 oracle snippets) announces on a write scoreboard, and its
    /// dependent consumer waits that board.
    #[test]
    fn all_fp16_ops_announce_on_a_scoreboard_and_consumers_wait() {
        let mut dec61 = Decoder::new(61);
        let one = |word: u128, dec61: &mut Decoder| {
            let mut item = Item::new(word, 0, "fp16", true);
            item.d = Some(dec61.decode(word).expect("sm_61 word decodes"));
            item
        };
        // (producer word from sm_61 oracle, consumer reading producer's Rd or Pd)
        let pairs: &[(&str, u128, u128)] = &[
            ("HMUL2", 0x5d0b000020570206, 0x5c58000000770606), // HMUL2.F32 R6 -> FADD R6, R6, R7
            ("HADD2", 0x5d10000000270005, 0x5c98078000570000), // HADD2 R5 -> MOV R0, R5
            ("HFMA2", 0x5d00000000270003, 0x5c98078000370000), // HFMA2 R3 -> MOV R0, R3
            ("HSET2", 0x5d18039000270006, 0x5c10000000670000), // HSET2 R6 -> IADD R0, R0, R6
            ("HSETP2", 0x5d2103e820270007, 0x5c98078000580000), // HSETP2 P0 -> @!P0 MOV R0, R5
        ];
        for &(label, prod, cons) in pairs {
            let mut items = vec![one(prod, &mut dec61), one(cons, &mut dec61)];
            let prepared = prepare61(&mut items, &[], &mut dec61).expect(label);
            let wb = prepared[0]
                .write_board
                .unwrap_or_else(|| panic!("{label} must announce a write scoreboard"));
            assert_eq!(
                prepared[1].wait & (1 << wb),
                1 << wb,
                "{label} consumer must wait write board {wb} (wait=0x{:02x})",
                prepared[1].wait
            );
        }
    }

    /// On GP104, an `S2R` whose destination is consumed in the immediately following slot must
    /// carry `u = 31` (matching native sm_61 `S2R R0, SR_CTAID.X; SHL R28, R0, 0xa`); when the
    /// next slot does not read it, `u = 17` stands (native `saxpy61`).
    #[test]
    fn s2r_with_immediate_consumer_carries_u31() {
        let mut dec61 = Decoder::new(61);
        let one = |word: u128, dec61: &mut Decoder| {
            let mut item = Item::new(word, 0, "s2r", true);
            item.d = Some(dec61.decode(word).expect("sm_61 word decodes"));
            item
        };
        let s2r_r0 = 0xf0c8000002570000u128; // S2R R0, SR_CTAID.X
        let shl_r0 = 0x3848000000a70000u128; // SHL R0, R0, 0xa
        let mut items = vec![one(s2r_r0, &mut dec61), one(shl_r0, &mut dec61)];
        let prepared = prepare61(&mut items, &[], &mut dec61).expect("s2r+shl prepares");
        assert_eq!(
            prepared[0].u, 31,
            "S2R immediately consumed by next slot must carry u=31"
        );
        assert_eq!(prepared[1].wait & 1, 1, "immediate consumer waits board 0");
    }

    /// A control transfer (`BRA`, `BRK`, `SYNC`) drains outstanding scoreboards so a taken branch
    /// skipping a fallthrough consumer still waits for prior loads (`LDG.E.128 R4; @!P0 BRA`).
    /// Also verifies `hands61` tracks all 4 registers (`Rd..Rd+3` / `Rb..Rb+3`) of 128-bit
    /// `LDG.E.128` / `STG.E.128`.
    #[test]
    fn ldg128_quad_hands_and_control_transfer_wait_drain() {
        let mut dec61 = Decoder::new(61);
        let ldg128 = 0xeed6200000070204u128; // LDG.E.128 R4, [R2]
        let stg128 = 0xeede200000070608u128; // STG.E.128 [R6], R8
        let (l_reads, l_writes) = hands61(&dec61.decode(ldg128).unwrap(), &[], &[]);
        assert!(l_reads.contains(&(b'R', 2)) && l_reads.contains(&(b'R', 3)));
        for r in 4..8 {
            assert!(l_writes.contains(&(b'R', r)), "LDG.E.128 must write R{r}");
        }
        let (s_reads, _) = hands61(&dec61.decode(stg128).unwrap(), &[], &[]);
        assert!(s_reads.contains(&(b'R', 6)) && s_reads.contains(&(b'R', 7)));
        for r in 8..12 {
            assert!(s_reads.contains(&(b'R', r)), "STG.E.128 must read R{r}");
        }

        let one = |word: u128, dec61: &mut Decoder| {
            let mut item = Item::new(word, 0, "w", true);
            item.d = Some(dec61.decode(word).expect("sm_61 word decodes"));
            item
        };
        let bra = 0xe24000000008000fu128; // @!P0 BRA
        let mut items = vec![one(ldg128, &mut dec61), one(bra, &mut dec61)];
        let prepared = prepare61(&mut items, &[], &mut dec61).expect("ldg128+bra prepares");
        assert_eq!(prepared[0].write_board, Some(5));
        assert_eq!(
            prepared[1].wait & (1 << 5),
            1 << 5,
            "BRA after outstanding LDG.E.128 must wait board 5"
        );
    }

    /// `LDG` must carry `u = 18` (stall 2, no-yield), not `17` (1-cycle no-yield).
    /// On GP104, `LDG` with `u = 17` faults (700) on repeated launches of PyTorch's
    /// vectorized `expm1` tail path; `u = 18` matches `ptxas -arch=sm_61`'s `u >= 18`
    /// floor and passes 400/400 launches across all 8 faulting sizes.
    #[test]
    fn ldg_carries_u_18_not_17() {
        let mut dec61 = Decoder::new(61);
        let one = |word: u128, dec61: &mut Decoder| {
            let mut item = Item::new(word, 0, "w", true);
            item.d = Some(dec61.decode(word).expect("sm_61 word decodes"));
            item
        };
        let ldg = 0xeed42000000e0c09u128; // @!P6 LDG.E R9, [R12]
        let mov = 0x5c98078000170002u128; // MOV R2, R1 (unrelated)
        let mut items = vec![one(ldg, &mut dec61), one(mov, &mut dec61)];
        let prepared = prepare61(&mut items, &[], &mut dec61).expect("ldg+mov prepares");
        assert_eq!(prepared[0].u, 18, "LDG must carry u=18 (not 17)");
    }
}
