//! The PTX text: the module shell, one `.entry` per kernel with its parameters, the constant and
//! shared declarations, and the body of each function. Local functions are lifted as copies
//! placed out of the kernel's flow, entered by a branch at each call and returning by a branch to
//! the label after the call: SASS returns through a register the compiler preloads, which PTX has
//! no equivalent of. A local function is copied once per call site, and each copy returns to its
//! own site; a call that would recurse is refused.

use std::collections::{HashMap, HashSet};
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
    /// The kernel's index in the module: the depot and mirror names use it (short and unique),
    /// not the kernel's name — PTX identifiers end at 255 characters and torch's mangled kernel
    /// names pass that long before a prefix fits.
    pub index: usize,
    pub dec: Decoder,
    pub body: String,
    pub decls: String,
    temps: u32,
    copies: u32,
    /// The brx.idx target lists emitted so far (their labels are counted, one per site).
    brx_lists: u32,
    /// The reinterpretation slot is declared once per entry.
    bits_slot_declared: bool,
    /// The kernel read a constant bank through a register (`ldc`): the PTX gets a `.global`
    /// mirror of the bank's bytes, which generic loads reach.
    pub needs_mirror: bool,
    /// The convergence regions the source names (BSSY's barrier register → the address its Sa
    /// field gives): a BREAK of that register branches to the label.
    pub bssy_targets: HashMap<u32, u64>,
    /// Reported-trap labels, one per site: the branch lands on `trap;`, appended at the entry's
    /// end. The established reported-trap semantics (the multimem treatment of the Volta line):
    /// the kernel is given, and runs right on every path that does not reach the trap.
    pub traps: Vec<String>,
    pub trap_count: u32,
    /// The bank whose mirror the dynamic constant reads asked for (0, 2 or 3): the mirror the
    /// entry emits when `needs_mirror` is set.
    pub mirror_bank: u32,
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
    /// The copy's id: two calls of the same callee from one kernel each get a copy of their
    /// own, and the labels inside must not collide (the lazy compiler refuses a duplicated
    /// label: "Duplicate definition of label 'L6400_1e40'").
    id: u32,
}

impl<'a> Emitter<'a> {
    pub fn new(kernel: &'a Kernel, index: usize) -> Self {
        Self {
            kernel,
            index,
            dec: Decoder::new(75),
            body: String::new(),
            decls: String::new(),
            temps: 0,
            copies: 0,
            brx_lists: 0,
            bits_slot_declared: false,
            needs_mirror: false,
            mirror_bank: 0,
            traps: Vec::new(),
            trap_count: 0,
            bssy_targets: HashMap::new(),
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

    /// A uniform predicate as a source (None for UPT).
    pub fn upred(&self, p: u32) -> Option<String> {
        if p >= 7 { None } else { Some(format!("%up{p}")) }
    }

    /// A dynamic read of the module's constant bank 2 (or of bank 0 past its parameters, which
    /// `mirror_of` names): the `.global` mirror of the bytes at a byte offset, read through the
    /// generic window. PTX has no dynamic index into `.const`; the mirror is the same bytes.
    pub fn const_dynamic(&mut self, mirror: &str, ty: &str, index: &str, g: &str) -> Result<String, String> {
        self.needs_mirror = true;
        let base = self.temp(Ty::B64);
        let addr = self.temp(Ty::B64);
        let full = format!("{mirror}k{}", self.index);
        self.line(&format!("{g}mov.u64 {base}, {full};"));
        self.line(&format!("{g}add.s64 {addr}, {base}, {index};"));
        let t = if ty == "b64" {
            self.temp(Ty::B64)
        } else {
            self.temp(Ty::B32)
        };
        self.line(&format!("{g}ld.global.{ty} {t}, [{addr}];"));
        Ok(t)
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

    /// Effective guard for a control-flow instruction that carries both an execution guard
    /// (`Pg`, `Pg@not`) and a secondary condition predicate (`Pp`, `Pp@not`): `EXIT`, `BRA`,
    /// `BRX`, `CALL`, `RET`, `BREAK`. The instruction takes effect iff both `Pg` and `Pp` hold.
    ///
    /// Returns `None` when the combined condition is statically false (`@!PT`, `!PT`, or
    /// `P && !P`), `Some("")` when statically true, or a single PTX guard string otherwise.
    pub fn cf_guard(&mut self, d: &Decoded) -> Option<String> {
        let pg = d.op_or_name("Pg", 7);
        let pg_not = d.op_or_name("Pg@not", 0) != 0;
        let pp = d.op_or_name("Pp", 7);
        let pp_not = d.op_or_name("Pp@not", 0) != 0;

        if (pg >= 7 && pg_not) || (pp >= 7 && pp_not) {
            return None;
        }
        let g = self.pred(pg);
        let p = self.pred(pp);
        match (g, p) {
            (None, None) => Some(String::new()),
            (Some(a), None) => Some(if pg_not { format!("@!{a} ") } else { format!("@{a} ") }),
            (None, Some(b)) => Some(if pp_not { format!("@!{b} ") } else { format!("@{b} ") }),
            (Some(a), Some(b)) => {
                if pg == pp {
                    return if pg_not == pp_not {
                        Some(if pg_not { format!("@!{a} ") } else { format!("@{a} ") })
                    } else {
                        None
                    };
                }
                let lhs = if pg_not {
                    let t = self.temp(Ty::Pred);
                    self.line(&format!("not.pred {t}, {a};"));
                    t
                } else {
                    a
                };
                let rhs = if pp_not {
                    let t = self.temp(Ty::Pred);
                    self.line(&format!("not.pred {t}, {b};"));
                    t
                } else {
                    b
                };
                let c = self.temp(Ty::Pred);
                self.line(&format!("and.pred {c}, {lhs}, {rhs};"));
                Some(format!("@{c} "))
            }
        }
    }

    /// The label of an address in the current namespace.
    pub fn label(&self, addr: u64) -> String {
        format!("L{}{:x}", self.ns, addr)
    }

    /// A fresh label for a brx.idx's target list (no address carries it). The name holds letters
    /// no address label can pick up, so it collides with none.
    pub fn fresh_label(&mut self) -> String {
        let n = self.brx_lists;
        self.brx_lists += 1;
        format!("Lbrx{n}")
    }

    /// The places a branch through a register (BRX) at `at` leads to, as the addresses in the
    /// section. The register holds a byte offset of the section — an entry of the jump table the
    /// `.nv.info` records (attribute 0x34) — the immediate is minus where the next instruction
    /// is, and the target is the sum of the three. A place that is not an instruction of the
    /// section is refused, not guessed at.
    pub(crate) fn brx_targets(&self, at: u64, d: &Decoded) -> Result<Vec<u64>, String> {
        let Some((_, places)) = self.kernel.tables.iter().find(|(off, _)| *off as u64 == at) else {
            return Err("a branch through a register with no table of its places".into());
        };
        if places.is_empty() {
            return Err("a branch through a register whose table is empty".into());
        }
        let imm = d.op_or_name("Ra_offset", 0) as i32 as i64;
        let mut targets = Vec::with_capacity(places.len());
        for &p in places {
            let t = p as i64 + imm + at as i64 + 16;
            if t < 0 || t % 16 != 0 || t as u64 >= self.kernel.code.len() as u64 {
                return Err(format!(
                    "a branch through a register whose place 0x{p:x} lands at 0x{t:x}, no instruction of the section"
                ));
            }
            targets.push(t as u64);
        }
        Ok(targets)
    }

    /// The 8-byte reinterpretation slot: a float value's bits cross between the general .b32
    /// registers and the float-typed registers through this untyped local (ptxas matches
    /// instruction operand types strictly, and no register-to-register bit cast exists).
    fn bits_slot(&mut self) -> &'static str {
        if !self.bits_slot_declared {
            writeln!(self.decls, "\t.local .align 8 .b8 vf_bits[8];").unwrap();
            self.bits_slot_declared = true;
        }
        "vf_bits"
    }

    /// The .f32 register holding the bits of a general .b32 register.
    pub fn bits_to_f32(&mut self, src: &str, g: &str) -> String {
        let slot = self.bits_slot();
        self.line(&format!("{g}st.local.b32 {slot}[0], {src};"));
        let f = self.temp(Ty::F32);
        self.line(&format!("{g}ld.local.f32 {f}, {slot}[0];"));
        f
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

    /// Read a 32-bit value from constant bank `bank` at byte offset `off`. Bank 0 is the
    /// system area, the parameters the driver writes (a read that lands inside one of them), and
    /// everything else — the parameter gaps and the area past them — which the `.nv.constant0`
    /// image holds: the driver writes only the parameters, so the image is the authority for the
    /// rest. Bank 2 is the module's constants (`.nv.constant2`). Bank 4 is the device-launch
    /// state (a device-side launch reads its grid and function pointers there), which the lift
    /// refuses by function.
    pub fn bank32(&mut self, guard: &str, bank: u32, off: u32) -> Result<String, String> {
        let t = self.temp(Ty::B32);
        match bank {
            0 => {
                if let Some(v) = self.system_value(off) {
                    self.line(&format!("mov.u32 {t}, {v};"));
                } else if let Some(i) = self.kernel.params.iter().position(|p| {
                    off >= self.kernel.params_base + p.offset && off + 4 <= self.kernel.params_base + p.offset + p.size
                }) {
                    let at = off - self.kernel.params_base - self.kernel.params[i].offset;
                    self.line(&format!("ld.param.b32 {t}, [p{i}+{at}];"));
                } else if off >= self.kernel.params_base && off + 4 <= self.kernel.const0.len() as u32 {
                    let rel = (off - self.kernel.params_base) as i64;
                    let name = self.const0_name();
                    return self.global_static_read(&name, "b32", rel, false, guard);
                } else {
                    return Err(format!(
                        "a read of c[0x0][0x{off:x}], which is neither a parameter, a system value this lift knows, nor within the {} bytes of .nv.constant0",
                        self.kernel.const0.len()
                    ));
                }
            }
            2 => {
                let len = self.kernel.const2.len() as u32;
                if off + 4 > len {
                    return Err(format!(
                        "a read of c[0x2][0x{off:x}] past the {len} bytes of .nv.constant2"
                    ));
                }
                return self.global_static_read(&self.const2_name(), "b32", off as i64, false, guard);
            }
            3 => {
                // Bank 3 is the module's constant bank (.nv.constant3, shared by its kernels).
                let len = self.kernel.const3.len() as u32;
                if off + 4 > len {
                    return Err(format!(
                        "a read of c[0x3][0x{off:x}] past the {len} bytes of .nv.constant3"
                    ));
                }
                return self.global_static_read(&self.const3_name(), "b32", off as i64, false, guard);
            }
            4 => {
                // The device-launch state (a device-side launch reads its grid and function
                // pointers here): a reported trap — the kernel is given, and stops loudly on
                // the path that reads this, per the multimem treatment of the Volta line.
                return Ok(self.reported_trap(guard, "a read of the device-launch state in constant bank 4"));
            }
            b => {
                return Err(format!(
                    "a read of constant bank {b}, which holds nothing this lift emits"
                ));
            }
        }
        Ok(t)
    }

    /// A read of a module-level `.global` mirror (the constant images) at a byte offset:
    /// `ld.global` takes a register address, so the base goes through `mov.u64` of the
    /// variable's generic address.
    pub fn global_static_read(
        &mut self,
        name: &str,
        ty: &str,
        rel: i64,
        wide: bool,
        g: &str,
    ) -> Result<String, String> {
        let base = self.temp(Ty::B64);
        self.line(&format!("mov.u64 {base}, {name};"));
        let addr = if rel == 0 {
            base
        } else {
            let a = self.temp(Ty::B64);
            self.line(&format!("add.s64 {a}, {base}, {rel};"));
            a
        };
        let t = if wide { self.temp(Ty::B64) } else { self.temp(Ty::B32) };
        let k = if wide {
            "b64"
        } else if matches!(ty, "u8" | "s8" | "u16" | "s16") {
            ty
        } else {
            "b32"
        };
        self.line(&format!("{g}ld.global.{k} {t}, [{addr}];"));
        Ok(t)
    }

    /// A sub-word read of bank 0 or 2 (1 or 2 bytes at `off`): `ld.const.u8/.s8/.u16/.s16`
    /// directly at the mirror's offset (ptxas accepts each; the containing-word read of an
    /// earlier round overran the mirror's end on byte-packed tails).
    pub fn bank_sub(&mut self, guard: &str, bank: u32, off: u32, size: u32, signed: bool) -> Result<String, String> {
        let t = self.temp(Ty::B32);
        match (bank, size) {
            (0, 1) | (0, 2) => {
                // A sub-word read inside a parsed parameter is a parameter read.
                if let Some(i) = self.kernel.params.iter().position(|p| {
                    off >= self.kernel.params_base + p.offset
                        && off + size <= self.kernel.params_base + p.offset + p.size
                }) {
                    let at = off - self.kernel.params_base - self.kernel.params[i].offset;
                    let k = match (size, signed) {
                        (1, false) => "u8",
                        (1, true) => "s8",
                        _ => {
                            if signed {
                                "s16"
                            } else {
                                "u16"
                            }
                        }
                    };
                    self.line(&format!("ld.param.{k} {t}, [p{i}+{at}];"));
                    return Ok(t);
                }
                if off + size > self.kernel.const0.len() as u32 {
                    return Err(format!(
                        "a sub-word read at c[0x0][0x{off:x}] past the {} bytes of .nv.constant0",
                        self.kernel.const0.len()
                    ));
                }
                let rel = (off - self.kernel.params_base) as i64;
                let name = self.const0_name();
                let k = match (size, signed) {
                    (1, false) => "u8",
                    (1, true) => "s8",
                    _ => {
                        if signed {
                            "s16"
                        } else {
                            "u16"
                        }
                    }
                };
                return self.global_static_read(&name, k, rel, false, guard);
            }
            (2, 1) | (2, 2) | (3, 1) | (3, 2) => {
                let len = if bank == 2 {
                    self.kernel.const2.len()
                } else {
                    self.kernel.const3.len()
                } as u32;
                if off + size > len {
                    return Err(format!(
                        "a sub-word read at c[0x{bank}][0x{off:x}] past the {len} bytes of the constant bank"
                    ));
                }
                let name = if bank == 2 {
                    self.const2_name()
                } else {
                    self.const3_name()
                };
                let k = match (size, signed) {
                    (1, false) => "u8",
                    (1, true) => "s8",
                    _ => {
                        if signed {
                            "s16"
                        } else {
                            "u16"
                        }
                    }
                };
                return self.global_static_read(&name, k, off as i64, false, guard);
            }
            _ => {
                let word = self.bank32(guard, bank, off & !3)?;
                let shift = (off & 3) * 8;
                let op = if signed { "bfe.s32" } else { "bfe.u32" };
                self.line(&format!("{op} {t}, {word}, {shift}, {size};"));
            }
        }
        Ok(t)
    }

    fn system_value(&self, off: u32) -> Option<&'static str> {
        match off {
            // The sm_75 system area, anchored: blockDim.x/y/z at 0x0/0x4/0x8 (the G1 corpus:
            // saxpy's `IMAD R4, R4(=CTAID.X), c[0x0][0x0], R3(=TID.X)`), then gridDim.x/y/z at
            // 0xc/0x10/0x14 (the torch bf16-to-float kernel's grid-stride loop:
            // `R2 = blockDim.x; R2 = R2 * c[0x0][0xc] + idx`), then the stack pointer and the
            // local window base, meaningful only to code with local memory and read as zero.
            0x0 => Some("%ntid.x"),
            0x4 => Some("%ntid.y"),
            0x8 => Some("%ntid.z"),
            0xc => Some("%nctaid.x"),
            0x10 => Some("%nctaid.y"),
            0x14 => Some("%nctaid.z"),
            0x20 | 0x28 => Some("0"),
            _ => None,
        }
    }

    pub fn const0_name(&self) -> String {
        format!("c0_k{}", self.index)
    }

    /// A reported trap for `why`, under the instruction's guard: the site branches to a label
    /// whose body is `trap;` (the driver stops the context with CUDA_ERROR_ASSERT and a line
    /// naming the function). Returns an undefined value for the consumer's register (which the
    /// trap path never produces at runtime).
    pub fn reported_trap(&mut self, guard: &str, why: &str) -> String {
        let t = self.temp(Ty::B32);
        let label = format!("trap_{}", self.traps.len());
        let shown = label.clone();
        self.traps.push(label);
        self.trap_count += 1;
        let g = if guard.is_empty() {
            String::new()
        } else {
            format!("{guard} ")
        };
        self.line(&format!("{g}bra {shown}; // reported trap: {why}"));
        t
    }

    /// The name of the kernel's local-memory depot (`stl`/`ldl` addresses it by offset).
    pub fn local_depot(&self) -> String {
        format!("lwin_k{}", self.index)
    }

    /// Read a 64-bit value from constant bank `bank` at byte offset `off`.
    pub fn bank64(&mut self, guard: &str, bank: u32, off: u32) -> Result<String, String> {
        let t = self.temp(Ty::B64);
        match bank {
            0 => {
                // As bank32: the system area, a read inside one parameter, and otherwise the
                // `.nv.constant0` image (the parameter gaps and the area past the parameters).
                if let Some(v) = self.system_value(off) {
                    let q = self.temp(Ty::B64);
                    self.line(&format!("mov.u64 {q}, {v};"));
                    return Ok(q);
                }
                if off >= self.kernel.params_base
                    && off + 8 <= self.kernel.params_base + self.kernel.params_size
                    && let Some(i) = self.kernel.params.iter().position(|p| {
                        off >= self.kernel.params_base + p.offset
                            && off + 8 <= self.kernel.params_base + p.offset + p.size
                    })
                {
                    let at = off - self.kernel.params_base - self.kernel.params[i].offset;
                    self.line(&format!("ld.param.b64 {t}, [p{i}+{at}];"));
                } else if off >= self.kernel.params_base && off + 8 <= self.kernel.const0.len() as u32 {
                    let rel = (off - self.kernel.params_base) as i64;
                    let name = self.const0_name();
                    return self.global_static_read(&name, "b64", rel, true, guard);
                } else {
                    return Err(format!(
                        "a 64-bit read of c[0x0][0x{off:x}], which is not a parameter and is not within the {} bytes of .nv.constant0",
                        self.kernel.const0.len()
                    ));
                }
            }
            2 => {
                let len = self.kernel.const2.len() as u32;
                if off + 8 > len {
                    return Err(format!(
                        "a 64-bit read of c[0x2][0x{off:x}] past the {len} bytes of .nv.constant2"
                    ));
                }
                return self.global_static_read(&self.const2_name(), "b64", off as i64, true, guard);
            }
            3 => {
                let len = self.kernel.const3.len() as u32;
                if off + 8 > len {
                    return Err(format!(
                        "a 64-bit read of c[0x3][0x{off:x}] past the {len} bytes of .nv.constant3"
                    ));
                }
                return self.global_static_read(&self.const3_name(), "b64", off as i64, true, guard);
            }
            4 => {
                // The read is a reported trap; the value the callers go on naming (the path that
                // reaches it branched away) is a defined zero of the right width, so a caller's
                // own instruction on it — a pair mov of a uniform load, for one — still compiles.
                let why = "a 64-bit read of the device-launch state in constant bank 4";
                let _ = self.reported_trap(guard, why);
                self.line(&format!("mov.u64 {t}, 0;"));
            }
            b => {
                return Err(format!(
                    "a 64-bit read of constant bank {b}, which holds nothing this lift emits"
                ));
            }
        }
        Ok(t)
    }

    pub fn const2_name(&self) -> String {
        format!("c2_k{}", self.index)
    }

    /// The name of the mirror of the module's constant bank 3 (shared by the module's kernels;
    /// the index keeps the name short and unique).
    pub fn const3_name(&self) -> String {
        format!("c3_k{}", self.index)
    }

    pub fn shared_name(&self) -> String {
        format!("sh_k{}", self.index)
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
        self.calls.push(CallCopy { callee, body, ret, id });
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
            // The places of a branch through a register get labels too: the brx.idx's list names
            // each of them.
            if d.name.starts_with("brx") {
                for t in self.brx_targets(at, &d)? {
                    self.labels.insert(t);
                }
            }
            // A BSSY's region end gets a label too: a BREAK of that region branches there.
            if d.mnemonic == "BSSY"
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
            let ns = format!("{}{}_{}", self.ns, c.callee.addr, c.id);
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

    // The module's own variables (`__device__` objects, string literals).
    for v in &module.globals.vars {
        if v.init.is_empty() {
            // Zero-initialized (a NOBITS section) or empty.
            writeln!(out, ".global .align 1 .b8 {}[{}];", v.name, v.size).unwrap();
        } else {
            writeln!(out, ".global .align 1 .b8 {}[{}] = {{", v.name, v.init.len()).unwrap();
            for (i, chunk) in v.init.chunks(16).enumerate() {
                let vals: Vec<String> = chunk.iter().map(|b| b.to_string()).collect();
                let comma = if (i + 1) * 16 < v.init.len() { "," } else { "" };
                writeln!(out, "\t{}{comma}", vals.join(", ")).unwrap();
            }
            writeln!(out, "}};").unwrap();
        }
    }
    writeln!(out).unwrap();

    // The kernels first (into strings): what they need of the data sections is known only after
    // they are lifted, and PTX wants the declarations before the code.
    let mut functions = Vec::new();
    let mut entries: Vec<String> = Vec::new();
    let mut mirrors: Vec<(usize, &Kernel, Vec<u8>, u32)> = Vec::new();
    for (ki, k) in module.kernels.iter().enumerate() {
        let end = k.own_end();
        let mut e = Emitter::new(k, ki);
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
                if e.needs_mirror {
                    let params_end = k.params_base + k.params_size;
                    let bytes = match e.mirror_bank {
                        2 => k.const2.clone(),
                        3 => k.const3.clone(),
                        _ => {
                            if k.const0.len() > params_end as usize {
                                k.const0[params_end as usize..].to_vec()
                            } else {
                                vec![0u8; (k.params_size as usize).max(4)]
                            }
                        }
                    };
                    mirrors.push((ki, k, bytes, e.mirror_bank));
                }
                entries.push(entry_text(k, &e));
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

    // The data the kernels asked for, then the static data sections, then the code.
    for (ki, _k, bytes, bank) in &mirrors {
        let name = match *bank {
            2 => format!("c2g_k{ki}"),
            3 => format!("c3g_k{ki}"),
            _ => format!("c0g_k{ki}"),
        };
        let align = 16;
        writeln!(out, ".global .align {align} .b8 {name}[{}] = {{", bytes.len()).unwrap();
        for (i, chunk) in bytes.chunks(16).enumerate() {
            let vals: Vec<String> = chunk.iter().map(|b| b.to_string()).collect();
            let comma = if (i + 1) * 16 < bytes.len() { "," } else { "" };
            writeln!(out, "\t{}{comma}", vals.join(", ")).unwrap();
        }
        writeln!(out, "}};").unwrap();
    }
    for (ki, k) in module.kernels.iter().enumerate() {
        let base = k.params_base as usize;
        if k.const0.len() > base {
            let bytes = &k.const0[base..];
            // Bank 0 from params_base onward (parameter gaps and constants past the parameters):
            // bank32/bank_sub/bank64 all address c0_k{ki} at `off - params_base`.
            writeln!(out, ".global .align 8 .b8 c0_k{ki}[{}] = {{", bytes.len()).unwrap();
            for (i, chunk) in bytes.chunks(16).enumerate() {
                let vals: Vec<String> = chunk.iter().map(|b| b.to_string()).collect();
                let comma = if (i + 1) * 16 < bytes.len() { "," } else { "" };
                writeln!(out, "\t{}{comma}", vals.join(", ")).unwrap();
            }
            writeln!(out, "}};").unwrap();
        }
        if !k.const2.is_empty() {
            writeln!(out, ".global .align 4 .b8 c2_k{ki}[{}] = {{", k.const2.len()).unwrap();
            for (i, chunk) in k.const2.chunks(16).enumerate() {
                let vals: Vec<String> = chunk.iter().map(|b| b.to_string()).collect();
                let comma = if (i + 1) * 16 < k.const2.len() { "," } else { "" };
                writeln!(out, "\t{}{comma}", vals.join(", ")).unwrap();
            }
            writeln!(out, "}};").unwrap();
        }
        if !k.const3.is_empty() {
            writeln!(out, ".global .align 8 .b8 c3_k{ki}[{}] = {{", k.const3.len()).unwrap();
            for (i, chunk) in k.const3.chunks(16).enumerate() {
                let vals: Vec<String> = chunk.iter().map(|b| b.to_string()).collect();
                let comma = if (i + 1) * 16 < k.const3.len() { "," } else { "" };
                writeln!(out, "\t{}{comma}", vals.join(", ")).unwrap();
            }
            writeln!(out, "}};").unwrap();
        }
    }
    writeln!(out).unwrap();
    for text in entries {
        out.push_str(&text);
    }
    Ok(LiftResult { ptx: out, functions })
}

fn entry_text(k: &Kernel, e: &Emitter) -> String {
    let mut out = String::new();
    let mut params = Vec::new();
    let mut prev_end = 0u32;
    for (i, p) in k.params.iter().enumerate() {
        if p.size == 0 {
            // A zero-byte parameter carries nothing to read; PTX allows an
            // incomplete array only as the last parameter, so it is left out.
            continue;
        }
        // Choose a power-of-2 alignment compatible with p.offset and large enough to reproduce
        // any alignment padding between the previous parameter and this one.
        let mut align = if p.size.is_multiple_of(8) && p.offset.is_multiple_of(8) {
            8
        } else if p.size.is_multiple_of(4) && p.offset.is_multiple_of(4) {
            4
        } else if p.size.is_multiple_of(2) && p.offset.is_multiple_of(2) {
            2
        } else {
            1
        };
        if p.offset > prev_end && prev_end > 0 {
            let mut needed = 1u32;
            while needed < 64 && prev_end.div_ceil(needed) * needed < p.offset {
                needed *= 2;
            }
            if prev_end.div_ceil(needed) * needed == p.offset && needed > align {
                align = needed;
            }
        }
        params.push(format!(".param .align {align} .b8 p{i}[{}]", p.size));
        prev_end = p.offset + p.size;
    }
    writeln!(out, ".visible .entry {}({})", k.name, params.join(", ")).unwrap();
    writeln!(out, "{{").unwrap();
    writeln!(out, "\t.reg .b32 %r<256>;").unwrap();
    writeln!(out, "\t.reg .pred %p<7>;").unwrap();
    writeln!(out, "\t.reg .b32 %ur<64>;").unwrap();
    writeln!(out, "\t.reg .pred %up<7>;").unwrap();
    if k.local_size > 0 {
        // The kernel's local window (register spills): the frame size the ELF declares.
        let size = k.local_size + 8;
        writeln!(out, "\t.local .align 8 .b8 {}[{}];", e.local_depot(), size).unwrap();
    }
    if k.shared_size > 0 {
        // The kernel's static shared memory, declared in the entry body: a sub-module of the
        // lazy path then carries it with the code that reads it.
        writeln!(out, "\t.shared .align 4 .b8 {}[{}];", e.shared_name(), k.shared_size).unwrap();
    }
    out.push_str(&e.decls);
    out.push_str(&e.body);
    for (i, label) in e.traps.iter().enumerate() {
        writeln!(out, "{label}:").unwrap();
        writeln!(out, "\ttrap; // reported trap {}", i + 1).unwrap();
    }
    writeln!(out, "}}").unwrap();
    writeln!(out).unwrap();
    out
}
