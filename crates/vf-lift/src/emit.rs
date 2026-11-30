//! The PTX text: the module shell, one `.entry` per kernel with its parameters, the constant and
//! shared declarations, and the body of each function. Local functions are lifted as copies
//! placed out of the kernel's flow, entered by a branch at each call and returning by a branch to
//! the label after the call: SASS returns through a register the compiler preloads, which PTX has
//! no equivalent of. A local function is copied once per call site, and each copy returns to its
//! own site; a call that would recurse is refused.

use std::collections::HashSet;
use std::fmt::Write as _;

use vf_sass::decode::{Decoded, Decoder};
use vf_sass::field;

use crate::cubin::{FuncSym, Kernel, Module};
use crate::insn;
use crate::{FunctionReport, LiftResult, Options};

/// The temporary registers the lift allocates: one pool per type, each declared where first used.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    B16,
    B32,
    B64,
    F32,
    F64,
    Pred,
}

pub struct Emitter<'a> {
    pub kernel: &'a Kernel,
    pub dec: Decoder,
    pub body: String,
    pub decls: String,
    temps: u32,
    copies: u32,
    /// The namespace of the range being emitted ("" for the kernel's own code).
    pub ns: String,
    /// The label a RET of the current range jumps to, when it is a call's copy.
    pub ret_label: Option<String>,
    labels: HashSet<u64>,
    range: (u64, u64),
    calls: Vec<CallCopy>,
    active: Vec<(u64, u64)>,
    pub lifted: u32,
}

struct CallCopy {
    callee: FuncSym,
    body: String,
    ret: String,
}

impl<'a> Emitter<'a> {
    pub fn new(kernel: &'a Kernel) -> Self {
        Self {
            kernel,
            dec: Decoder::new(75),
            body: String::new(),
            decls: String::new(),
            temps: 0,
            copies: 0,
            ns: String::new(),
            ret_label: None,
            labels: HashSet::new(),
            range: (0, 0),
            calls: Vec::new(),
            active: Vec::new(),
            lifted: 0,
        }
    }

    pub fn line(&mut self, s: &str) {
        self.body.push('\t');
        self.body.push_str(s);
        self.body.push('\n');
    }

    /// A fresh temporary of the given type.
    pub fn temp(&mut self, ty: Ty) -> String {
        let n = self.temps;
        self.temps += 1;
        let (prefix, ptx) = match ty {
            Ty::B16 => ("h", ".b16"),
            Ty::B32 => ("t", ".b32"),
            Ty::B64 => ("q", ".b64"),
            Ty::F32 => ("f", ".f32"),
            Ty::F64 => ("d", ".f64"),
            Ty::Pred => ("c", ".pred"),
        };
        let name = format!("%{prefix}{n}");
        writeln!(self.decls, "\t.reg {ptx} {name};").unwrap();
        name
    }

    /// A guest register as a source: RZ is the literal zero.
    pub fn src(&self, r: u32) -> String {
        if r >= 255 { "0".to_string() } else { format!("%r{r}") }
    }

    /// A guest register as a destination: RZ is nowhere (None).
    pub fn dst(&self, r: u32) -> Option<String> {
        if r >= 255 { None } else { Some(format!("%r{r}")) }
    }

    /// A uniform register as a source (URZ is UR63: the literal zero).
    pub fn usrc(&self, r: u32) -> String {
        if r >= 63 { "0".to_string() } else { format!("%ur{r}") }
    }

    /// A predicate as a source, when it is a register (None for PT).
    pub fn pred(&self, p: u32) -> Option<String> {
        if p >= 7 { None } else { Some(format!("%p{p}")) }
    }

    /// The guard of an instruction (`@!%p1 ` etc.), empty when unconditional.
    pub fn guard(&self, d: &Decoded) -> String {
        self.guard_of(d.op_or_name("Pg", 7), d.op_or_name("Pg@not", 0))
    }

    pub fn guard_of(&self, p: u32, not: u32) -> String {
        match self.pred(p) {
            None => String::new(),
            Some(p) => {
                if not != 0 {
                    format!("@!{p} ")
                } else {
                    format!("@{p} ")
                }
            }
        }
    }

    /// The label of an address in the current namespace.
    pub fn label(&self, addr: u64) -> String {
        format!("L{}{:x}", self.ns, addr)
    }

    /// A 32-bit guest value with its negation/inversion applied (a temp for RZ too when negated).
    pub fn val32(&mut self, r: u32, negate: bool, invert: bool, g: &str) -> String {
        if invert {
            let t = self.temp(Ty::B32);
            self.line(&format!("{g}not.b32 {t}, {};", self.src(r)));
            t
        } else if negate {
            let t = self.temp(Ty::B32);
            self.line(&format!("{g}neg.s32 {t}, {};", self.src(r)));
            t
        } else {
            self.src(r)
        }
    }

    /// A 32-bit operand (any string) with its negation/inversion applied.
    pub fn val32_of(&mut self, src: &str, negate: bool, invert: bool, g: &str) -> String {
        if invert {
            let t = self.temp(Ty::B32);
            self.line(&format!("{g}not.b32 {t}, {src};"));
            t
        } else if negate {
            let t = self.temp(Ty::B32);
            self.line(&format!("{g}neg.s32 {t}, {src};"));
            t
        } else {
            src.to_string()
        }
    }

    /// A float operand (any string) with its absolute/negate modifiers applied.
    pub fn fsrc_of(&mut self, src: &str, abs: bool, neg: bool, width: u32, g: &str) -> Result<String, String> {
        if !abs && !neg {
            return Ok(src.to_string());
        }
        let ty = if width == 64 { ".f64" } else { ".f32" };
        let t = self.temp(if width == 64 { Ty::F64 } else { Ty::F32 });
        if abs && neg {
            let u = self.temp(if width == 64 { Ty::F64 } else { Ty::F32 });
            self.line(&format!("{g}abs{ty} {u}, {src};"));
            self.line(&format!("{g}neg{ty} {t}, {u};"));
        } else if abs {
            self.line(&format!("{g}abs{ty} {t}, {src};"));
        } else {
            self.line(&format!("{g}neg{ty} {t}, {src};"));
        }
        Ok(t)
    }

    /// A guest pair as a `.b64` temporary.
    pub fn pair(&mut self, lo: u32) -> String {
        let q = self.temp(Ty::B64);
        if lo >= 255 {
            self.line(&format!("mov.u64 {q}, 0;"));
        } else if lo + 1 >= 255 {
            self.line(&format!("cvt.u64.u32 {q}, %r{lo};"));
        } else {
            self.line(&format!("mov.b64 {q}, {{%r{lo}, %r{}}};", lo + 1));
        }
        q
    }

    /// Write a `.b64` or `.f64` temporary into a guest pair.
    pub fn put_pair(&mut self, lo: u32, q: &str, g: &str) {
        if lo < 254 {
            self.line(&format!("{g}mov.b64 {{%r{lo}, %r{}}}, {q};", lo + 1));
        }
    }

    /// A float source with its absolute/negate modifiers applied.
    pub fn fsrc(&mut self, r: u32, abs: bool, neg: bool, width: u32, g: &str) -> Result<String, String> {
        if r >= 255 {
            return Ok(if width == 64 {
                "0d0000000000000000".to_string()
            } else {
                "0f00000000".to_string()
            });
        }
        let src = if width == 64 { self.pair(r) } else { format!("%r{r}") };
        if !abs && !neg {
            return Ok(src);
        }
        let ty = if width == 64 { ".f64" } else { ".f32" };
        let t = self.temp(if width == 64 { Ty::F64 } else { Ty::F32 });
        if abs && neg {
            let u = self.temp(if width == 64 { Ty::F64 } else { Ty::F32 });
            self.line(&format!("{g}abs{ty} {u}, {src};"));
            self.line(&format!("{g}neg{ty} {t}, {u};"));
        } else if abs {
            self.line(&format!("{g}abs{ty} {t}, {src};"));
        } else {
            self.line(&format!("{g}neg{ty} {t}, {src};"));
        }
        Ok(t)
    }

    /// A float temporary written into a guest register (or the pair of a 64-bit one).
    pub fn put_float(&mut self, rd: u32, v: &str, width: u32, g: &str) {
        if width == 64 {
            self.put_pair(rd, v, g);
        } else if let Some(d) = self.dst(rd) {
            self.line(&format!("{g}mov.b32 {d}, {v};"));
        }
    }

    /// The carry-in predicate of an `.X` instruction, as the 0/1 value an add takes (unguarded:
    /// it only reads).
    pub fn carry_in(&mut self, p: u32, not: bool) -> Result<String, String> {
        let t = self.temp(Ty::B32);
        match self.pred(p) {
            None => {
                let v = if not { 0 } else { 1 };
                self.line(&format!("mov.u32 {t}, {v};"));
            }
            Some(pr) => {
                if not {
                    self.line(&format!("selp.u32 {t}, 0, 1, {pr};"));
                } else {
                    self.line(&format!("selp.u32 {t}, 1, 0, {pr};"));
                }
            }
        }
        Ok(t)
    }

    /// The boolean combination of a comparison with the input predicate `Pp` (ISETP/FSETP's
    /// `bop` and `Pp`): the compare's predicate `nz` is written to `pd` as `nz bop Pp`.
    pub fn combine(&mut self, nz: String, pd: String, d: &Decoded, g: &str) -> Result<(), String> {
        let bop = d.op_or_name("bop", 0);
        let p = d.op_or_name("Pp", 7);
        let not = d.op_or_name("Pp@not", 0) != 0;
        let input = self.pred(p);
        match (input, not) {
            // The input predicate is PT (true).
            (None, false) => match bop {
                0 => self.line(&format!("{g}mov.pred {pd}, {nz};")),
                1 => self.line(&format!("{g}setp.eq.u32 {pd}, 1, 1;")),
                2 => self.line(&format!("{g}not.pred {pd}, {nz};")),
                b => return Err(format!("a boolean operation {b}")),
            },
            // The input predicate is !PT (false).
            (None, true) => match bop {
                0 => self.line(&format!("{g}setp.eq.u32 {pd}, 1, 0;")),
                1 | 2 => self.line(&format!("{g}mov.pred {pd}, {nz};")),
                b => return Err(format!("a boolean operation {b}")),
            },
            (Some(pr), _) => {
                let pr = if not {
                    let t = self.temp(Ty::Pred);
                    self.line(&format!("not.pred {t}, {pr};"));
                    t
                } else {
                    pr
                };
                match bop {
                    0 => self.line(&format!("{g}and.pred {pd}, {nz}, {pr};")),
                    1 => self.line(&format!("{g}or.pred {pd}, {nz}, {pr};")),
                    2 => self.line(&format!("{g}xor.pred {pd}, {nz}, {pr};")),
                    b => return Err(format!("a boolean operation {b}")),
                }
            }
        }
        Ok(())
    }

    /// Read a 32-bit value from constant bank `bank` at byte offset `off`.
    pub fn bank32(&mut self, bank: u32, off: u32) -> Result<String, String> {
        let t = self.temp(Ty::B32);
        match bank {
            0 => {
                if off >= self.kernel.params_base && off + 4 <= self.kernel.params_base + self.kernel.params_size {
                    let rel = off - self.kernel.params_base;
                    let i = self
                        .kernel
                        .params
                        .iter()
                        .position(|p| rel >= p.offset && rel + 4 <= p.offset + p.size)
                        .ok_or_else(|| format!("a 4-byte read at c[0x0][0x{off:x}] crosses a parameter's end"))?;
                    let at = rel - self.kernel.params[i].offset;
                    self.line(&format!("ld.param.b32 {t}, [p{i}+{at}];"));
                } else {
                    let v = match off {
                        0x0 => "%ntid.x",
                        0x4 => "%ntid.y",
                        0x8 => "%ntid.z",
                        // The stack pointer and the local window base are meaningful only to
                        // code with local memory, which this lift refuses.
                        0x20 | 0x28 => {
                            self.line(&format!("mov.u32 {t}, 0;"));
                            return Ok(t);
                        }
                        _ => {
                            return Err(format!(
                                "a read of c[0x0][0x{off:x}], which is neither a parameter nor a system value this lift knows"
                            ));
                        }
                    };
                    self.line(&format!("mov.u32 {t}, {v};"));
                }
            }
            2 => {
                let len = self.kernel.const2.len() as u32;
                if off + 4 > len {
                    return Err(format!(
                        "a read of c[0x2][0x{off:x}] past the {len} bytes of .nv.constant2"
                    ));
                }
                let name = self.const2_name();
                self.line(&format!("ld.const.b32 {t}, [{name} + {off}];"));
            }
            b => return Err(format!("a read of constant bank {b}, which this lift does not emit")),
        }
        Ok(t)
    }

    /// Read a 64-bit value from constant bank `bank` at byte offset `off`.
    pub fn bank64(&mut self, bank: u32, off: u32) -> Result<String, String> {
        let t = self.temp(Ty::B64);
        match bank {
            0 => {
                if off >= self.kernel.params_base && off + 8 <= self.kernel.params_base + self.kernel.params_size {
                    let rel = off - self.kernel.params_base;
                    let i = self
                        .kernel
                        .params
                        .iter()
                        .position(|p| rel >= p.offset && rel + 8 <= p.offset + p.size)
                        .ok_or_else(|| format!("an 8-byte read at c[0x0][0x{off:x}] crosses a parameter's end"))?;
                    let at = rel - self.kernel.params[i].offset;
                    self.line(&format!("ld.param.b64 {t}, [p{i}+{at}];"));
                } else {
                    return Err(format!("a 64-bit read of c[0x0][0x{off:x}], which is not a parameter"));
                }
            }
            2 => {
                let len = self.kernel.const2.len() as u32;
                if off + 8 > len {
                    return Err(format!(
                        "a 64-bit read of c[0x2][0x{off:x}] past the {len} bytes of .nv.constant2"
                    ));
                }
                let name = self.const2_name();
                self.line(&format!("ld.const.b64 {t}, [{name} + {off}];"));
            }
            b => return Err(format!("a read of constant bank {b}, which this lift does not emit")),
        }
        Ok(t)
    }

    pub fn const2_name(&self) -> String {
        format!("c2_{}", self.kernel.name)
    }

    pub fn shared_name(&self) -> String {
        format!("sh_{}", self.kernel.name)
    }

    /// The shared-space address of the kernel's static shared memory.
    pub fn shared_base(&mut self) -> String {
        let t = self.temp(Ty::B32);
        let name = self.shared_name();
        self.line(&format!("mov.u32 {t}, {name};"));
        t
    }

    /// The target of a relative field (a branch or a call).
    pub fn target_of(&self, d: &Decoded, pc: u64) -> Result<Option<i64>, String> {
        let Some((fid, scale)) = vf_sass::translate::find_relative_decoded(d, 75) else {
            return Ok(None);
        };
        Ok(Some(pc as i64 + 16 + field::signed(fid, d.word) * scale as i64))
    }

    /// A branch to an address of the current range; refuses one that leaves it.
    pub fn branch_to(&mut self, pc: u64, target: i64) -> Result<String, String> {
        if target < 0 {
            return Err(format!("a branch at 0x{pc:x} leaves the code before it"));
        }
        let target = target as u64;
        let (start, end) = self.range;
        if target < start || target > end || !target.is_multiple_of(16) {
            return Err(format!(
                "a branch at 0x{pc:x} goes to 0x{target:x}, outside its function (0x{start:x}..0x{end:x})"
            ));
        }
        Ok(self.label(target))
    }

    /// Lift a call: the branch to a copy of the callee and the return label after it.
    pub fn call(&mut self, target: i64, g: &str) -> Result<(), String> {
        if target < 0 {
            return Err("a call to a negative address".into());
        }
        let Some(callee) = self.kernel.func_at(target as u64).cloned() else {
            return Err(format!(
                "a call to 0x{target:x}, which is not a local function of this section"
            ));
        };
        let (s, e) = (callee.addr, callee.addr + callee.size);
        if self.active.iter().any(|&(a, b)| s < b && a < e) {
            return Err(format!(
                "a call to {} recurses (its code is already being lifted)",
                callee.name
            ));
        }
        let id = self.copies;
        self.copies += 1;
        let body = format!("Lbody_{id}");
        let ret = format!("Lret_{id}");
        self.line(&format!("{g}bra {body};"));
        self.line(&format!("{ret}:"));
        self.calls.push(CallCopy { callee, body, ret });
        Ok(())
    }

    fn word(&self, at: u64) -> Result<u128, String> {
        let code = &self.kernel.code;
        let a = at as usize;
        let s = code
            .get(a..a + 16)
            .ok_or_else(|| format!("the address 0x{at:x} is outside the section"))?;
        Ok(u128::from_le_bytes(s.try_into().unwrap()))
    }

    /// Lift one range of the section: `start..end`, labels prefixed with `ns`, RET going to `ret`.
    fn emit_range(&mut self, start: u64, end: u64, ns: String, ret: Option<String>) -> Result<(), String> {
        let saved = (
            std::mem::take(&mut self.ns),
            self.ret_label.take(),
            std::mem::take(&mut self.labels),
            self.range,
        );
        self.ns = ns;
        self.ret_label = ret;
        self.range = (start, end);
        let mut at = start;
        while at < end {
            let w = self.word(at)?;
            let d = self
                .dec
                .decode(w)
                .ok_or_else(|| format!("the word at 0x{at:x} is not an sm_75 instruction"))?;
            if d.mnemonic == "BRA"
                && let Some(t) = self.target_of(&d, at)?
                && t >= start as i64
                && t <= end as i64
            {
                self.labels.insert(t as u64);
            }
            at += 16;
        }
        let mut at = start;
        while at < end {
            let w = self.word(at)?;
            let d = self
                .dec
                .decode(w)
                .ok_or_else(|| format!("the word at 0x{at:x} is not an sm_75 instruction"))?;
            if self.labels.contains(&at) {
                let l = self.label(at);
                self.line(&format!("{l}:"));
            }
            insn::emit(self, at, &d).map_err(|why| format!("0x{at:x}: {why}"))?;
            self.lifted += 1;
            at += 16;
        }
        // The copies this range called, emitted after it. Control never falls into them: the
        // range ends with exit or with the branch of a ret.
        let calls = std::mem::take(&mut self.calls);
        for c in calls {
            self.line(&format!("{}:", c.body));
            self.active.push((c.callee.addr, c.callee.addr + c.callee.size));
            let ns = format!("{}{}_", self.ns, c.callee.addr);
            self.emit_range(c.callee.addr, c.callee.addr + c.callee.size, ns, Some(c.ret))?;
            self.active.pop();
            let here = self.ns.clone();
            self.ns = here;
        }
        self.ns = saved.0;
        self.ret_label = saved.1;
        self.labels = saved.2;
        self.range = saved.3;
        Ok(())
    }
}

/// Emit the PTX of the whole module.
pub fn emit(module: &Module, opts: &Options) -> Result<LiftResult, String> {
    let mut out = String::new();
    writeln!(out, "//").unwrap();
    writeln!(out, "// Lifted from sm_75 machine code by vf-lift. Not edited by hand.").unwrap();
    writeln!(out, "//").unwrap();
    writeln!(out, ".version {}.{}", opts.version_major, opts.version_minor).unwrap();
    writeln!(out, ".target sm_{}", opts.target_sm).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();

    for k in &module.kernels {
        if !k.const2.is_empty() {
            writeln!(out, ".const .align 4 .b8 c2_{}[{}] = {{", k.name, k.const2.len()).unwrap();
            for (i, chunk) in k.const2.chunks(16).enumerate() {
                let vals: Vec<String> = chunk.iter().map(|b| b.to_string()).collect();
                let comma = if (i + 1) * 16 < k.const2.len() { "," } else { "" };
                writeln!(out, "\t{}{comma}", vals.join(", ")).unwrap();
            }
            writeln!(out, "}};").unwrap();
        }
        if k.shared_size > 0 {
            writeln!(out, ".shared .align 4 .b8 sh_{}[{}];", k.name, k.shared_size).unwrap();
        }
    }
    writeln!(out).unwrap();

    let mut functions = Vec::new();
    for k in &module.kernels {
        let end = k.own_end();
        let mut e = Emitter::new(k);
        e.active.push((0, end));
        let lifted = e.emit_range(0, end, String::new(), None);
        match lifted {
            Ok(()) => {
                functions.push(FunctionReport {
                    name: k.name.clone(),
                    entry: true,
                    instructions: e.lifted,
                    refused: None,
                });
                out.push_str(&entry_text(k, &e));
            }
            Err(why) => {
                functions.push(FunctionReport {
                    name: k.name.clone(),
                    entry: true,
                    instructions: e.lifted,
                    refused: Some(why),
                });
            }
        }
    }
    Ok(LiftResult { ptx: out, functions })
}

fn entry_text(k: &Kernel, e: &Emitter) -> String {
    let mut out = String::new();
    let mut params = Vec::new();
    for (i, p) in k.params.iter().enumerate() {
        let align = if p.size.is_multiple_of(8) {
            8
        } else if p.size.is_multiple_of(4) {
            4
        } else {
            1
        };
        params.push(format!(".param .align {align} .b8 p{i}[{}]", p.size));
    }
    writeln!(out, ".visible .entry {}({})", k.name, params.join(", ")).unwrap();
    writeln!(out, "{{").unwrap();
    writeln!(out, "\t.reg .b32 %r<256>;").unwrap();
    writeln!(out, "\t.reg .pred %p<7>;").unwrap();
    writeln!(out, "\t.reg .b32 %ur<64>;").unwrap();
    writeln!(out, "\t.reg .pred %up<7>;").unwrap();
    out.push_str(&e.decls);
    out.push_str(&e.body);
    writeln!(out, "}}").unwrap();
    writeln!(out).unwrap();
    out
}
