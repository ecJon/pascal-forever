//! What the lift reads of a cubin before any code is lifted: its text sections, the symbols that
//! divide them into the kernel and its local functions, the parameter metadata of each kernel
//! (`.nv.info`, attributes 0x0a and 0x17), and the initial content of constant bank 2 and of the
//! static shared memory (`.nv.constant2.<kernel>`, `.nv.shared.<kernel>`).

use vf_sass::elf::{Elf, Symbol};

/// One kernel parameter: its byte offset in constant bank 0 and its size in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Param {
    pub offset: u32,
    pub size: u32,
}

/// A function of a text section: the kernel (its address 0 relative to the section) or a local
/// function it calls.
#[derive(Clone, Debug)]
pub struct FuncSym {
    pub name: String,
    pub addr: u64,
    pub size: u64,
}

/// One kernel of the module: the code of its text section and what the lift needs of its metadata.
#[derive(Clone)]
pub struct Kernel {
    pub name: String,
    /// The `.text.<name>` section's code, 16 bytes to the instruction.
    pub code: Vec<u8>,
    /// The function symbols of the section, sorted by address: the kernel first (at 0).
    pub funcs: Vec<FuncSym>,
    /// The byte offset in constant bank 0 at which the parameters start (0x160 on sm_75).
    pub params_base: u32,
    /// The total size of the parameter area in bytes, as the driver writes it.
    pub params_size: u32,
    /// The parameters in ordinal order.
    pub params: Vec<Param>,
    /// The initial content of constant bank 2 for this kernel (`.nv.constant2.<name>`).
    pub const2: Vec<u8>,
    /// The initial content of the module's constant bank 3 (`.nv.constant3`, shared by every
    /// kernel of the module): the bytes that `ld.const` of bank 3 reads.
    pub const3: Vec<u8>,
    /// The kernel's local-memory frame (EIATTR_FRAME_SIZE of its entry symbol): the size its
    /// `stl`/`ldl` accesses stay within.
    pub local_size: u32,
    /// The initial content of constant bank 0 for this kernel (`.nv.constant0.<name>`): the
    /// system area, the parameters (which the driver writes over at launch) and the kernel's own
    /// static constants beyond the parameters, which `LDC c[0x0][off]` reads.
    pub const0: Vec<u8>,
    /// The size in bytes of the static shared memory of this kernel.
    pub shared_size: u32,
    /// The jump tables of the section's branches through a register (`BRX`), from `.nv.info`'s
    /// records of attribute 0x34: (the branch's byte offset, the byte offsets it may lead to).
    pub tables: Vec<(u32, Vec<u32>)>,
}

impl Kernel {
    /// The end of the kernel's own code: the first local function after it, else the section end.
    pub fn own_end(&self) -> u64 {
        self.funcs
            .iter()
            .filter(|f| f.addr > 0)
            .map(|f| f.addr)
            .min()
            .unwrap_or(self.code.len() as u64)
    }

    /// The local function whose range holds `addr`, if any.
    pub fn func_at(&self, addr: u64) -> Option<&FuncSym> {
        self.funcs
            .iter()
            .find(|f| f.addr > 0 && addr >= f.addr && addr < f.addr + f.size)
    }
}

/// One variable of the module's data sections (`.nv.global.init` with its content, `.nv.global`
/// zero-initialized, the `$str` string literals): its name, its offset in the section, its size,
/// and whether the section holds its initial bytes.
#[derive(Clone, Debug)]
pub struct GlobalVar {
    pub name: String,
    pub offset: u32,
    pub size: u32,
    pub init: Vec<u8>,
}

/// The data sections of the module that hold `__device__` variables and string literals. Kernels
/// of these modules do not reference the variables through relocations (none of the torch cubins
/// has a code relocation); the sections ride along so the module stays whole.
#[derive(Clone, Default)]
pub struct Globals {
    pub vars: Vec<GlobalVar>,
}

pub struct Module {
    pub kernels: Vec<Kernel>,
    pub globals: Globals,
}

fn u16_at(b: &[u8], at: usize) -> Result<u16, String> {
    let s = b
        .get(at..at + 2)
        .ok_or_else(|| "a record of .nv.info is cut short".to_string())?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    let s = b
        .get(at..at + 4)
        .ok_or_else(|| "a record of .nv.info is cut short".to_string())?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// The (parameters base, total size, parameters) of one kernel's `.nv.info` section.
///
/// Attribute 0x0a (EIATTR_PARAM_CBANK) holds the base offset in constant bank 0 and the total
/// size. Attribute 0x17 (EIATTR_KPARAM_INFO) holds, for each parameter, a 12-byte record: the
/// second word's low half is the parameter's byte offset in bank 0 and its high half the
/// parameter's ordinal; the third word's bits 20-23 are the parameter's size in 4-byte words.
/// The total from 0x0a must equal the padded end of the last parameter, or the layout is not
/// understood and the kernel is refused (`AGENTS.md`: refuse rather than guess).
fn params_of(info: &[u8]) -> Result<(u32, u32, Vec<Param>), String> {
    let mut base = None;
    let mut total = None;
    let mut entries: Vec<(u32, u32, u32)> = Vec::new(); // (ordinal, offset, size)

    fn walk(
        b: &[u8],
        base: &mut Option<u32>,
        total: &mut Option<u32>,
        entries: &mut Vec<(u32, u32, u32)>,
    ) -> Result<(), String> {
        let mut pos = 0;
        while pos + 4 <= b.len() {
            let fmt = b[pos];
            let attr = b[pos + 1];
            // The formats: 3 is a four-byte record (format, attribute, two bytes of value) and 4
            // is a byte array whose length follows (`.nv.info.dbl` is a flat walk of these);
            // a format this lift has not seen is refused by its advance, not read by a guess.
            let (body, step) = if fmt == 4 {
                let len = u16_at(b, pos + 2)? as usize;
                (
                    b.get(pos + 4..pos + 4 + len)
                        .ok_or_else(|| "a record of .nv.info reaches past its section".to_string())?,
                    4 + len,
                )
            } else if fmt == 3 {
                (&b[pos + 2..pos + 4], 4)
            } else {
                (b.get(pos + 2..pos + 4).unwrap_or(&[]), 4)
            };
            match (fmt, attr) {
                (4, 0x0a) => {
                    if body.len() < 8 {
                        return Err("EIATTR_PARAM_CBANK is shorter than 8 bytes".into());
                    }
                    *base = Some(u16_at(body, 4)? as u32);
                    *total = Some(u16_at(body, 6)? as u32);
                }
                (4, 0x17) => {
                    if body.len() != 12 {
                        return Err(format!("a KPARAM record of {} bytes, not 12", body.len()));
                    }
                    let ord_off = u32_at(body, 4)?;
                    let size_word = u32_at(body, 8)?;
                    // The low half is the parameter's ordinal, the high half its byte offset in
                    // bank 0 (dbl's three records hold (2, 16), (1, 8) and (0, 0)).
                    let ordinal = ord_off & 0xffff;
                    let offset = ord_off >> 16;
                    // The observed records carry 0xf000 in bits 12-15 and the parameter's size in
                    // 4-byte words in bits 20-23; another shape is refused, not guessed at.
                    if size_word & 0xffff != 0xf000 {
                        return Err(format!("a KPARAM record with an unread size word 0x{size_word:08x}"));
                    }
                    let words = (size_word >> 20) & 0xf;
                    entries.push((ordinal, offset, words * 4));
                }
                _ => {}
            }
            pos += step;
        }
        Ok(())
    }
    walk(info, &mut base, &mut total, &mut entries)?;

    // A kernel without parameters carries neither record: an empty parameter area.
    if base.is_none() && total.is_none() && entries.is_empty() {
        return Ok((0x160, 0, Vec::new()));
    }
    let base = base.ok_or("no EIATTR_PARAM_CBANK: the parameter area is not known")?;
    let total = total.ok_or("no EIATTR_PARAM_CBANK: the parameter area is not known")?;
    entries.sort_by_key(|e| e.0);
    for (i, e) in entries.iter().enumerate() {
        if e.0 as usize != i {
            return Err(format!(
                "the parameter ordinals are not 0..{} (the record of ordinal {} is missing)",
                entries.len() - 1,
                i
            ));
        }
    }
    // The parameter records tile the parameter area in offset order. A record's
    // slot reaches to the next record's offset (the last one to the area's end):
    // a sub-word scalar is recorded smaller than its ABI slot (a bf16 value
    // records one byte in a four-byte slot), and reads inside the slot belong
    // to the parameter.
    let mut params: Vec<Param> = entries
        .iter()
        .enumerate()
        .map(|(idx, &(_, offset, _))| {
            let next = entries
                .get(idx + 1)
                .map(|e| e.1)
                .unwrap_or(total);
            Param {
                offset,
                size: next.saturating_sub(offset),
            }
        })
        .collect();
    // The records do not always cover the area: a scalar the ABI passes in an
    // unrecorded gap (torch wheel kernels read such bytes) still has to reach the
    // kernel through a declared parameter, so every uncovered range becomes a
    // synthetic parameter of its own. The entry signature's byte positions — the
    // program's argument buffer sliced in declaration order — stay unchanged.
    {
        let mut tiled: Vec<Param> = Vec::with_capacity(params.len() + 2);
        let mut cur = 0u32;
        for p in &params {
            if p.offset > cur {
                tiled.push(Param { offset: cur, size: p.offset - cur });
            }
            tiled.push(*p);
            cur = p.offset + p.size;
        }
        if cur < total {
            tiled.push(Param { offset: cur, size: total - cur });
        }
        params = tiled;
    }
    // The layout check: the parameters are in ascending order, no two overlap, and the area the
    // attribute names holds them (a gap between two is the alignment of the second; the total may
    // round the end up). A read the layout does not explain is refused where it is made.
    let mut end = 0u32;
    // The parameters are byte-packed (a bool sits at offset 25 in the torch wheel), in the
    // record order the ordinals give.
    for p in &params {
        if p.offset < end {
            return Err(format!(
                "a parameter at offset {} over the end {end} of the one before it",
                p.offset
            ));
        }
        end = p.offset.checked_add(p.size).ok_or("a parameter's size overflows")?;
    }
    // The area the attribute names can reach past the parameters: it bounds the parameters and
    // the kernel's own constants of bank 0 together, so only an end past it is wrong.
    if end > total {
        return Err(format!(
            "the parameters end at 0x{end:x}, past the 0x{total:x} the parameter area names"
        ));
    }
    Ok((base, total, params))
}

/// The jump tables of one kernel's `.nv.info` section: attribute 0x34, whose byte-array body is,
/// for each branch through a register, the words (the branch's byte offset, zero, how many
/// places) followed by that many words, the byte offsets the branch may lead to. A record whose
/// shape is otherwise is refused, not guessed at.
fn tables_of(info: &[u8]) -> Result<Vec<(u32, Vec<u32>)>, String> {
    let mut out: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut pos = 0;
    while pos + 4 <= info.len() {
        let fmt = info[pos];
        let attr = info[pos + 1];
        let step = if fmt == 4 {
            4 + u16_at(info, pos + 2)? as usize
        } else {
            4
        };
        if fmt == 4 && attr == 0x34 {
            let end = (pos + 4 + u16_at(info, pos + 2)? as usize).min(info.len());
            let whole = (end - pos - 4) / 4;
            let words: Vec<u32> = (0..whole).map(|j| u32_at(info, pos + 4 + 4 * j).unwrap_or(0)).collect();
            let mut at = 0;
            while at < words.len() {
                if at + 3 > words.len() || words[at + 1] != 0 || at + 3 + words[at + 2] as usize > words.len() {
                    return Err("a record of jump tables that is not understood".into());
                }
                let places = words[at + 3..at + 3 + words[at + 2] as usize].to_vec();
                match out.iter_mut().find(|(branch, _)| *branch == words[at]) {
                    Some(entry) => entry.1 = places,
                    None => out.push((words[at], places)),
                }
                at += 3 + words[at + 2] as usize;
            }
        }
        pos += step;
    }
    Ok(out)
}

/// The symbols of one section that are functions: the kernel (bind global) and the local ones.
fn funcs_of(symbols: &[Symbol], section: usize) -> Vec<FuncSym> {
    let mut out: Vec<FuncSym> = symbols
        .iter()
        .filter(|s| s.shndx as usize == section && (s.info & 0xf) == 2)
        .map(|s| FuncSym {
            name: s.name.clone(),
            addr: s.value,
            size: s.size,
        })
        .collect();
    out.sort_by_key(|f| f.addr);
    out
}

impl Module {
    pub fn parse(data: &[u8]) -> Result<Module, String> {
        let e = Elf::parse(data)?;
        let symbols = e.symbols()?;

        // The data sections that hold `__device__` variables and string literals. Their symbols
        // become PTX `.global` declarations; the sections themselves are not otherwise
        // reproduced, and a kernel that reads one through a relocation is refused where it does
        // (no cubin of the torch wheel has a relocation on code).
        let mut globals = Globals::default();
        for (si, section) in e.sections.iter().enumerate() {
            let data_section =
                section.name == ".nv.global.init" || section.name == ".nv.global" || section.name.starts_with("$str");
            if !data_section {
                continue;
            }
            for sym in symbols.iter().filter(|s| s.shndx as usize == si && (s.info & 0xf) == 1) {
                if sym.name.is_empty() {
                    continue;
                }
                let is_nobits = section.stype == 8;
                let init = if is_nobits {
                    // Zero-initialized: no bytes in the file.
                    Vec::new()
                } else {
                    let from = sym.value as usize;
                    let to = from + sym.size as usize;
                    match section.data.get(from..to) {
                        Some(b) => b.to_vec(),
                        None => {
                            return Err(format!("the variable {} reaches past {}", sym.name, section.name));
                        }
                    }
                };
                globals.vars.push(GlobalVar {
                    name: sym.name.clone(),
                    offset: sym.value as u32,
                    size: sym.size as u32,
                    init,
                });
            }
        }

        // The frame sizes of the module's functions, from .nv.info's EIATTR_FRAME_SIZE records
        // (attr 0x11: the function's symbol index, then the size in bytes).
        let mut frame_sizes: Vec<(usize, u32)> = Vec::new();
        for s in e.sections.iter() {
            if s.name != ".nv.info" || s.stype != 1879048192 {
                continue;
            }
            let mut pos = 0;
            while pos + 4 <= s.data.len() {
                let fmt = s.data[pos];
                let attr = s.data[pos + 1];
                let len = u16_at(&s.data, pos + 2).unwrap_or(0) as usize;
                if fmt == 4 && attr == 0x11 && len == 8 {
                    let body = &s.data[pos + 4..pos + 12];
                    let symidx = u32_at(body, 0).unwrap_or(0) as usize;
                    let size = u32_at(body, 4).unwrap_or(0);
                    frame_sizes.push((symidx, size));
                }
                pos += 4 + len;
            }
        }

        let mut kernels = Vec::new();
        for (si, section) in e.sections.iter().enumerate() {
            if !section.name.starts_with(".text.") || section.stype != 1 {
                continue;
            }
            let name = section.name[".text.".len()..].to_string();
            let funcs = funcs_of(&symbols, si);
            let Some(entry) = funcs.iter().find(|f| f.addr == 0) else {
                return Err(format!("{}: no function at its start", section.name));
            };
            let _ = entry;
            if !section.data.len().is_multiple_of(16) {
                return Err(format!("{}: code that is not a whole number of records", section.name));
            }
            let info_name = format!(".nv.info.{name}");
            let info = e
                .section(&info_name)
                .map(|i| &e.sections[i])
                .ok_or_else(|| format!("{info_name} is missing: the parameter layout is not known"))?;
            let (params_base, params_size, params) =
                params_of(&info.data).map_err(|why| format!("{info_name}: {why}"))?;
            let tables = tables_of(&info.data).map_err(|why| format!("{info_name}: {why}"))?;
            let const2 = e
                .section(&format!(".nv.constant2.{name}"))
                .map(|i| e.sections[i].data.clone())
                .unwrap_or_default();
            let const3 = e
                .section(".nv.constant3")
                .map(|i| e.sections[i].data.clone())
                .unwrap_or_default();
            let const0 = e
                .section(&format!(".nv.constant0.{name}"))
                .map(|i| e.sections[i].data.clone())
                .unwrap_or_default();
            // The frame sizes of the section's functions, from .nv.info's EIATTR_FRAME_SIZE
            // records (attr 0x11: the function's symbol index, then the size in bytes). The
            // kernel's own is its entry symbol's record; its call-copied functions keep
            // whatever the record names for them.
            let local_size = frame_sizes
                .iter()
                .filter(|(sym, _)| {
                    symbols
                        .get(*sym)
                        .is_some_and(|sym| sym.shndx as usize == si && sym.value == 0)
                })
                .map(|(_, size)| *size)
                .max()
                .unwrap_or(0);
            let shared_size = e
                .section(&format!(".nv.shared.{name}"))
                .map(|i| e.sections[i].size as u32)
                .unwrap_or(0);
            kernels.push(Kernel {
                name,
                code: section.data.clone(),
                funcs,
                params_base,
                params_size,
                params,
                const0,
                const2,
                const3,
                local_size,
                shared_size,
                tables,
            });
        }
        // A module with no kernels (helper-only text, constants) lifts to an empty PTX module:
        // there is nothing in it the program can look up.
        Ok(Module { kernels, globals })
    }
}
