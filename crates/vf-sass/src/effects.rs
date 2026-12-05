//! What the machine code of a kernel can do to memory that outlives it.
//!
//! A library compiled for several architectures holds, for each kernel, the code that its source
//! gives for each architecture, and a source can give nothing for some of them: PyTorch's attention
//! kernels for sm_80 are, in its code for sm_75, a call to `printf` and nothing else, and the program
//! launches them when it is told 8.0. Such code is told apart from a kernel by what it writes: a
//! kernel that writes no memory that outlives it computes nothing for the program, whatever it was
//! asked. The answer is read from the instructions alone, with the instruction set of sm_75: the
//! forms of sm_80 that write memory are decoded by it (they have the encodings of sm_75), and a word
//! it does not decode makes the answer unknown unless a write was found.

use crate::decode::Decoder;
use crate::elf::Elf;
use crate::field;
use crate::translate::find_relative_decoded;

/// What the code of a kernel can do to memory that outlives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// It writes none: no store to global or generic memory, no atomic or reduction, no write to a
    /// surface, and it calls no code but its own and the driver's `vprintf` and `__assertfail`. It
    /// can print, trap or wait; it cannot compute anything for the program.
    None,
    /// It has an instruction that writes such memory.
    Writes,
    /// Neither is shown: a word is not decoded, or it calls code that is not looked at.
    Unknown,
}

/// The instructions that write memory that outlives the kernel (local and shared memory do not).
const WRITES: [&str; 8] = ["STG", "ST", "ATOM", "ATOMG", "RED", "SUST", "SURED", "SUATOM"];

/// The functions of the driver that a kernel may call and still write nothing of the program's.
const HARMLESS: [&str; 2] = ["vprintf", "__assertfail"];

const SHT_RELA: u32 = 4;
const SHT_REL: u32 = 9;
const STT_FUNC: u8 = 2;
/// The mark of an entry point (a kernel) in the `st_other` of its symbol.
const STO_ENTRY: u8 = 0x10;

/// The kernels of `cubin` (machine code for sm_75 or sm_80), each with what its code can do.
pub fn kernel_effects(cubin: &[u8]) -> Result<Vec<(String, Effect)>, String> {
    let elf = Elf::parse(cubin)?;
    let symbols = elf.symbols()?;
    // The places in code and data where an address is relocated, by section: (section, offset,
    // symbol). A function whose address is taken outside the debugging information can be called
    // through a register; when none but the harmless ones is, a call through a register reaches
    // one of these.
    let mut relocations: Vec<(usize, u64, usize)> = Vec::new();
    for section in &elf.sections {
        let size = match section.stype {
            SHT_REL => 16,
            SHT_RELA => 24,
            _ => continue,
        };
        let target = section.info as usize;
        for entry in section.data.chunks_exact(size) {
            let offset = u64::from_le_bytes(entry[..8].try_into().unwrap());
            let info = u64::from_le_bytes(entry[8..16].try_into().unwrap());
            relocations.push((target, offset, (info >> 32) as usize));
        }
    }
    let harmless = |index: usize| {
        symbols
            .get(index)
            .is_some_and(|s| s.shndx == 0 && HARMLESS.contains(&s.name.as_str()))
    };
    let is_function = |index: usize| symbols.get(index).is_some_and(|s| s.info & 0xf == STT_FUNC);
    let debugging = |section: usize| elf.sections.get(section).is_none_or(|s| s.name.starts_with(".debug"));
    let indirect_calls_harmless = relocations
        .iter()
        .all(|&(section, _, symbol)| debugging(section) || !is_function(symbol) || harmless(symbol));

    let mut decoder = Decoder::new(75);
    let mut kernels = Vec::new();
    for symbol in &symbols {
        if symbol.info & 0xf != STT_FUNC || symbol.other & STO_ENTRY == 0 {
            continue;
        }
        let index = symbol.shndx as usize;
        let Some(section) = elf.sections.get(index) else {
            continue;
        };
        let code = &section.data;
        let (instructions, tail) = code.as_chunks::<16>();
        let mut writes = false;
        let mut unknown = !tail.is_empty() || instructions.is_empty();
        for (i, bytes) in instructions.iter().enumerate() {
            let at = 16 * i as u64;
            let word = u128::from_le_bytes(*bytes);
            let Some(d) = decoder.decode(word) else {
                // A form of a later architecture: a write when its opcode is that of writes only.
                let classes = Decoder::opcode_mnemonics_sm75(word);
                if !classes.is_empty() && classes.iter().all(|m| WRITES.contains(m)) {
                    writes = true;
                    break;
                }
                unknown = true;
                continue;
            };
            if WRITES.contains(&d.mnemonic) {
                writes = true;
                break;
            }
            if d.mnemonic != "CALL" {
                continue;
            }
            // A call relocated to another symbol, or to a place outside the kernel's own code, is to
            // code that is not looked at. One through a register reaches a function whose address is
            // taken.
            let relocated = relocations.iter().any(|&(s, offset, _)| s == index && offset == at);
            let inside = find_relative_decoded(&d, 75).map(|(fid, scale)| {
                let target = at as i64 + 16 + field::signed(fid, d.word) * i64::from(scale);
                target >= 0 && target < code.len() as i64
            });
            match inside {
                Some(inside) => unknown |= relocated || !inside,
                None => unknown |= !indirect_calls_harmless,
            }
        }
        let effect = if writes {
            Effect::Writes
        } else if unknown {
            Effect::Unknown
        } else {
            Effect::None
        };
        kernels.push((symbol.name.clone(), effect));
    }
    Ok(kernels)
}

/// What ptxas writes for `trap` on sm_70 and sm_75, `BPT.TRAP 0x1`, and for the end of a kernel,
/// `EXIT`, without their guard (bits 12 to 15) and the bits that schedule them (105 and up).
const BPT_TRAP: u128 = 0x0000000000300000_000000040000095c;
const EXIT: u128 = 0x0000000003800000_000000000000094d;
/// `MOV R1, c[0x0][0x28]`, unguarded: the stack pointer that a function sets first, so scheduled.
const SET_STACK: u128 = 0x0000000000000f00_00000a0000017a02;
/// The bits of an instruction that say what it does, and those of its guard.
const OPERATION: u128 = (1 << 105) - 1;
const GUARD: u128 = 0xf << 12;
/// The guard that holds always (`PT`), and the one that never does (`!PT`).
const ALWAYS: u128 = 0x7 << 12;
const NEVER: u128 = 0xf << 12;

/// The kernels of a cubin whose code does nothing but trap, prints and then traps, or nothing at
/// all, at entry.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct EntryStubs {
    /// The first instruction that runs is an unguarded `BPT.TRAP`: what a kernel built without code
    /// for this architecture is (CUDA's `__trap()` alone). Launched, it ends the context.
    pub trap_only: Vec<String>,
    /// Nothing runs before an unguarded `BPT.TRAP` but the setting of the stack, instructions that
    /// never run, and the setting up of one call to the driver's `vprintf`: the diagnostic that a
    /// toolchain prints for a kernel whose instructions no GPU of the image's code runs. What nvcc
    /// 13.5 emits for such a kernel for sm_75 is, after the setting of the stack pointer, the
    /// arguments of the call in registers and the local depot (`IMAD.MOV`, `MOV`, `IADD3`, `LDC`,
    /// `STL` of the thread's own stack), the call itself (`CALL.ABS.NOINC`, relocated to
    /// `vprintf`), then `BPT.TRAP 0x1` without a guard, and the branch to itself that ptxas puts
    /// after a trap. Launched, the kernel prints and ends the context at the trap.
    pub print_trap: Vec<String>,
    /// The first instruction that runs is an unguarded `EXIT`: launched, it does nothing.
    pub empty: Vec<String>,
}

/// What the instructions of a kernel's body come to, read from its entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtEntry {
    /// An unguarded `BPT.TRAP` with nothing but stack setup, instructions that never run, and at
    /// most the setup of a call to `vprintf` before it. `printed`: the call was among them.
    Trap { printed: bool },
    /// An unguarded `EXIT` with nothing before it (it does nothing).
    Empty,
    /// Anything else.
    Code,
}

/// The body of the kernel whose section is `section` from its entry `start`, read with what
/// `calls` says of the cubin's relocations: what runs before the first `BPT.TRAP` or `EXIT`
/// without a guard. The setting of the stack pointer and instructions guarded by `!PT`, which
/// never run (ptxas puts one in each kernel for sm_70), are not looked at; an unguarded
/// `BPT.TRAP` or `EXIT` ends it. Strict, on purpose: a form this does not decode is code, and so
/// is a guarded instruction (the trap or the print may be behind a test), a branch (the trap may
/// be behind it), a store to memory that outlives the kernel, a call to code that is not the
/// driver's `vprintf`, and an `EXIT` after instructions of a print (the body would print and come
/// back).
fn body_at_entry(section: usize, code: &[u8], start: usize, calls: &Calls) -> AtEntry {
    let mut decoder = Decoder::new(75);
    let mut setup = false;
    let mut printed = false;
    let code = &code[start..];
    for (i, bytes) in code.as_chunks::<16>().0.iter().enumerate() {
        let raw = u128::from_le_bytes(*bytes);
        let word = raw & OPERATION;
        if word & GUARD == NEVER {
            continue;
        }
        if word == SET_STACK {
            continue;
        }
        if word & GUARD == ALWAYS {
            if word & !GUARD == BPT_TRAP {
                return AtEntry::Trap { printed };
            }
            if word & !GUARD == EXIT {
                return if setup || printed {
                    AtEntry::Code
                } else {
                    AtEntry::Empty
                };
            }
        }
        let Some(d) = decoder.decode(raw) else {
            // A form of a later architecture, or one this does not know: not judged.
            return AtEntry::Code;
        };
        if word & GUARD != ALWAYS {
            // Under a guard: it may not run, so what follows is not all that can.
            return AtEntry::Code;
        }
        if WRITES.contains(&d.mnemonic) {
            return AtEntry::Code;
        }
        if d.mnemonic == "CALL" {
            let at = start as u64 + 16 * i as u64;
            let target = calls
                .relocations
                .iter()
                .find_map(|&(s, offset, sym)| (s == section && offset == at).then_some(sym));
            match target {
                Some(sym) if calls.is_harmless(sym) => printed = true,
                // Relocated to code that is not looked at, or a call into the kernel's own code,
                // or one through a register that may reach either.
                Some(_) => return AtEntry::Code,
                None => {
                    if find_relative_decoded(&d, 75).is_some() || !calls.indirect_harmless {
                        return AtEntry::Code;
                    }
                    printed = true;
                }
            }
            continue;
        }
        if d.kind == crate::decode::Kind::BRU {
            // A branch, and the instructions that serve one (`BSSY`, `BMOV`): the trap may be
            // behind it, and something else may run first. (A call was dealt with above: it is of
            // this kind too.)
            return AtEntry::Code;
        }
        setup = true;
    }
    // No trap, no end: code (whatever the last instruction of the section is worth).
    AtEntry::Code
}

/// What a cubin says about its calls: the places in its code and data where an address is
/// relocated, whether a symbol is one of the driver's functions a kernel may call and still write
/// nothing of the program's (`HARMLESS`), and whether every function its relocations name is one of
/// those (so that a call through a register reaches only such).
struct Calls {
    relocations: Vec<(usize, u64, usize)>,
    harmless: Vec<bool>,
    indirect_harmless: bool,
}

impl Calls {
    /// Of the cubin `elf` and its `symbols`.
    fn of(elf: &Elf, symbols: &[crate::elf::Symbol]) -> Self {
        let mut relocations = Vec::new();
        for rel in &elf.sections {
            let size = match rel.stype {
                SHT_REL => 16,
                SHT_RELA => 24,
                _ => continue,
            };
            let target = rel.info as usize;
            for entry in rel.data.chunks_exact(size) {
                let offset = u64::from_le_bytes(entry[..8].try_into().unwrap());
                let info = u64::from_le_bytes(entry[8..16].try_into().unwrap());
                relocations.push((target, offset, (info >> 32) as usize));
            }
        }
        let harmless: Vec<bool> = symbols
            .iter()
            .map(|s| s.shndx == 0 && HARMLESS.contains(&s.name.as_str()))
            .collect();
        let is_function = |index: usize| symbols.get(index).is_some_and(|s| s.info & 0xf == STT_FUNC);
        let debugging = |at: usize| elf.sections.get(at).is_none_or(|s| s.name.starts_with(".debug"));
        let indirect_harmless = relocations
            .iter()
            .all(|&(at, _, sym)| debugging(at) || !is_function(sym) || harmless.get(sym) == Some(&true));
        Self {
            relocations,
            harmless,
            indirect_harmless,
        }
    }

    /// Whether the symbol `index` is one of the driver's (`vprintf`, `__assertfail`).
    fn is_harmless(&self, index: usize) -> bool {
        self.harmless.get(index) == Some(&true)
    }
}

/// The kernels of `cubin` (machine code for sm_70 or sm_75, whose encodings these are) that trap,
/// print and trap, or end at entry (`EntryStubs`).
pub fn entry_stubs(cubin: &[u8]) -> Result<EntryStubs, String> {
    let elf = Elf::parse(cubin)?;
    let symbols = elf.symbols()?;
    let calls = Calls::of(&elf, &symbols);
    let mut found = EntryStubs::default();
    for symbol in &symbols {
        if symbol.info & 0xf != STT_FUNC || symbol.other & STO_ENTRY == 0 {
            continue;
        }
        let Some(section) = elf.sections.get(symbol.shndx as usize) else {
            continue;
        };
        let Ok(start) = usize::try_from(symbol.value) else {
            continue;
        };
        if section.data.len() <= start {
            continue;
        }
        match body_at_entry(symbol.shndx as usize, &section.data, start, &calls) {
            AtEntry::Trap { printed: false } => found.trap_only.push(symbol.name.clone()),
            AtEntry::Trap { printed: true } => found.print_trap.push(symbol.name.clone()),
            AtEntry::Empty => found.empty.push(symbol.name.clone()),
            AtEntry::Code => {}
        }
    }
    Ok(found)
}

/// `entry_stubs(cubin)`'s kernels that trap at entry.
pub fn trap_at_entry(cubin: &[u8]) -> Result<Vec<String>, String> {
    entry_stubs(cubin).map(|found| found.trap_only)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tests/kernels/k_stub.cu`, for sm_75 and sm_80.
    const STUBS: &[u8] = include_bytes!("../../../tests/kernels/k_stub.135.sm75-sm80.fatbin");

    fn cubin(sm: u32) -> Vec<u8> {
        let fat = vf_fatbin::parse(STUBS).unwrap();
        let entry = fat
            .entries
            .iter()
            .find(|e| e.kind() == vf_fatbin::KIND_ELF && e.sm() == sm)
            .unwrap();
        entry.payload().unwrap().into_owned()
    }

    fn effects(sm: u32) -> Vec<(String, Effect)> {
        let mut found = kernel_effects(&cubin(sm)).unwrap();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    }

    /// `tests/kernels/k_nocode.cu`, for sm_75 (CUDA 13.5) and sm_70 (CUDA 12.9).
    const NOCODE_75: &[u8] = include_bytes!("../../../tests/kernels/k_nocode.135.sm75.cubin");
    const NOCODE_70: &[u8] = include_bytes!("../../../tests/kernels/k_nocode.129.sm70.cubin");

    /// `tests/kernels/k_printtrap.cu`, for sm_75 (CUDA 13.5): the stub that prints and traps, and
    /// the kernels it must be told apart from (one that prints and comes back, one that stores
    /// before its trap, one that traps behind a test).
    const PRINTTRAP: &[u8] = include_bytes!("../../../tests/kernels/k_printtrap.135.sm75.cubin");

    #[test]
    fn a_kernel_that_prints_and_traps_is_found_and_no_other() {
        // print_trap: the stack and the arguments of the call, `vprintf`, then the trap.
        // print_ret prints and comes back; store_then_trap writes before its trap; guarded_trap
        // traps behind a test: none is a kernel without code. `trap_only` and `empty` are the
        // stubs beside them.
        let found = entry_stubs(PRINTTRAP).unwrap();
        assert_eq!(found.print_trap, ["print_trap"]);
        assert_eq!(found.trap_only, ["trap_only"]);
        assert_eq!(found.empty, ["empty"]);
        let classified = |name: &str| {
            found
                .trap_only
                .iter()
                .chain(&found.print_trap)
                .chain(&found.empty)
                .any(|n| n == name)
        };
        assert!(!classified("print_ret"));
        assert!(!classified("store_then_trap"));
        assert!(!classified("guarded_trap"));
    }

    #[test]
    fn a_kernel_whose_code_is_a_trap_at_entry_is_found_and_no_other() {
        // For sm_75: the stack pointer, then the trap. For sm_70: the same with an instruction guarded
        // by !PT between them. `trap_if` traps behind a test, `store_then_trap` after a store, `empty`
        // does nothing: none is a trap at entry.
        for cubin in [NOCODE_75, NOCODE_70] {
            let found = entry_stubs(cubin).unwrap();
            assert_eq!(found.trap_only, ["no_code"]);
            assert_eq!(found.empty, ["empty"]);
        }
        assert!(trap_at_entry(&cubin(75)).unwrap().is_empty());
    }

    #[test]
    fn a_trap_under_a_guard_is_code() {
        // The trap of no_code given the guard P0: it traps only when P0 holds.
        let mut elf = Elf::parse(NOCODE_75).unwrap();
        let symbols = elf.symbols().unwrap();
        let no_code = symbols.iter().find(|s| s.name == "no_code").unwrap();
        let section = &mut elf.sections[no_code.shndx as usize];
        let at = section
            .data
            .as_chunks::<16>()
            .0
            .iter()
            .position(|bytes| u128::from_le_bytes(*bytes) & OPERATION & !GUARD == BPT_TRAP)
            .unwrap();
        let word = u128::from_le_bytes(section.data[16 * at..16 * at + 16].try_into().unwrap());
        // (P0 is predicate 0: the guard bits all clear.)
        section.data[16 * at..16 * at + 16].copy_from_slice(&(word & !GUARD).to_le_bytes());
        assert!(trap_at_entry(&elf.write()).unwrap().is_empty());
    }

    #[test]
    fn a_kernel_that_writes_no_memory_is_told_apart_in_each_architecture() {
        let of = |name: &str, effect| (name.to_string(), effect);
        // sm_75: the stub prints, `k_check` asserts, `k_wait` waits; `k_real` stores.
        assert_eq!(
            effects(75),
            [
                of("k_check", Effect::None),
                of("k_real", Effect::Writes),
                of("k_stub", Effect::None),
                of("k_wait", Effect::None),
            ]
        );
        // sm_80, read with the instruction set of sm_75: the stub's real body stores. (Its form of
        // the assertion's call is not one of sm_75: `k_check` is not known to write nothing there.)
        assert_eq!(
            effects(80),
            [
                of("k_check", Effect::Unknown),
                of("k_real", Effect::Writes),
                of("k_stub", Effect::Writes),
                of("k_wait", Effect::None),
            ]
        );
    }

    #[test]
    fn a_call_to_code_that_is_not_looked_at_makes_the_answer_unknown() {
        let mut elf = Elf::parse(&cubin(75)).unwrap();
        let symbols = elf.symbols().unwrap();
        // The address of the kernel `k_real` taken in data: a call through a register can reach it.
        let target = symbols.iter().position(|s| s.name == "k_real").unwrap() as u64;
        let relocation = elf
            .sections
            .iter()
            .position(|s| s.stype == SHT_REL && !s.name.starts_with(".rel.debug"))
            .expect("a section of relocations");
        let mut entry = Vec::new();
        entry.extend_from_slice(&0u64.to_le_bytes());
        entry.extend_from_slice(&((target << 32) | 2).to_le_bytes());
        elf.sections[relocation].data.extend_from_slice(&entry);
        let changed = kernel_effects(&elf.write()).unwrap();
        let effect = |name: &str| changed.iter().find(|(n, _)| n == name).unwrap().1;
        // The stub and the check call `vprintf` and `__assertfail` through a register: now unknown.
        assert_eq!(effect("k_stub"), Effect::Unknown);
        assert_eq!(effect("k_check"), Effect::Unknown);
        // No call: as before.
        assert_eq!(effect("k_wait"), Effect::None);
        assert_eq!(effect("k_real"), Effect::Writes);
    }

    #[test]
    fn what_is_not_a_cubin_is_an_error() {
        assert!(kernel_effects(b"not a cubin").is_err());
    }
}
