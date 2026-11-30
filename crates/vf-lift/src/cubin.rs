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
    /// The size in bytes of the static shared memory of this kernel.
    pub shared_size: u32,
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

pub struct Module {
    pub kernels: Vec<Kernel>,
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
    let params: Vec<Param> = entries
        .iter()
        .map(|&(_, offset, size)| Param { offset, size })
        .collect();
    // The layout check: the parameters are in ascending order, no two overlap, and the area the
    // attribute names holds them (a gap between two is the alignment of the second; the total may
    // round the end up). A read the layout does not explain is refused where it is made.
    let mut end = 0u32;
    for p in &params {
        if p.offset < end || !p.offset.is_multiple_of(4) {
            return Err(format!(
                "a parameter at offset {} over the end {end} of the one before it",
                p.offset
            ));
        }
        end = p.offset.checked_add(p.size).ok_or("a parameter's size overflows")?;
    }
    if end > total || total - end >= 8 {
        return Err(format!(
            "the parameters end at 0x{end:x} where EIATTR_PARAM_CBANK says 0x{total:x}"
        ));
    }
    Ok((base, total, params))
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

        // Data the lift does not reproduce yet: global and local variables with initial content,
        // and `__constant__` variables outside bank 2. Their presence is not a refusal of the
        // module by itself (no kernel may use them), but nothing here can prove a kernel does
        // not: the code would name a bank or a symbol this lift does not emit.
        for s in &e.sections {
            if (s.name.starts_with(".nv.global") || s.name.starts_with(".nv.local")) && !s.data.is_empty() {
                return Err(format!(
                    "the module has {} (global or local data), which this lift does not reproduce yet",
                    s.name
                ));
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
            let const2 = e
                .section(&format!(".nv.constant2.{name}"))
                .map(|i| e.sections[i].data.clone())
                .unwrap_or_default();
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
                const2,
                shared_size,
            });
        }
        if kernels.is_empty() {
            return Err("no kernel: the module has no .text section with a function at its start".into());
        }
        Ok(Module { kernels })
    }
}
