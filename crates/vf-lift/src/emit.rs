//! The PTX text: the module shell, one `.entry` per kernel with its parameters, the constant and
//! shared declarations, and the body of each function. Local functions are lifted as copies
//! placed out of the kernel's flow, entered by a branch at each call and returning by a branch to
//! the label after the call: SASS returns through a register the compiler preloads, which PTX has
//! no equivalent of. A local function is copied once per call site, and each copy returns to its
//! own site; a call that would recurse is refused.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use vf_sass::assemble::{
    OpVal::{Int, Str},
    assemble,
};
use vf_sass::decode::{Decoded, Decoder};
use vf_sass::field;
use vf_sass::generated::ampere::{
    ATOM_ADD32, BF16_ADD, BF16_PACK, BRA_MASK_ALL, COMMIT, HALF_CONSTANT, LOAD, LOAD_CONST, PACK, STORE,
};
use vf_sass::generated::special::USCHED;
use vf_sass::translate::{AmpereWord, ampere_word};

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
    /// Source SM architecture of the kernel's machine code (`75` or `80`).
    pub sm: u32,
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
    /// Whether this kernel read constant bank 3 (`.nv.constant3`, emitted as a private mirror
    /// `c3_k*` / `c3g_k*`).
    pub uses_const3: bool,
    /// Whether this kernel's body referenced shared memory (`LDS`/`STS`): when `shared_size == 0`,
    /// it uses launch-supplied dynamic shared memory and needs a module-scope `.extern .shared`
    /// declaration.
    pub uses_shared: bool,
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
        Self::new_with_sm(kernel, index, 75)
    }

    pub fn new_with_sm(kernel: &'a Kernel, index: usize, sm: u32) -> Self {
        Self {
            kernel,
            index,
            sm,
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
            uses_const3: false,
            uses_shared: false,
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
        if mirror == "c3g_" {
            self.uses_const3 = true;
        }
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

    /// Guard of a uniform instruction (`@%up1 ` / `@!%up1 `), empty when unconditional (`UPT`).
    pub fn uguard_of(&self, p: u32, not: u32) -> String {
        match self.upred(p) {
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
                if neg {
                    "0d8000000000000000"
                } else {
                    "0d0000000000000000"
                }
                .to_string()
            } else {
                if neg { "0f80000000" } else { "0f00000000" }.to_string()
            });
        }
        let src = if width == 64 { self.pair(r) } else { format!("%r{r}") };
        self.fsrc_of(&src, abs, neg, width, g)
    }

    /// A uniform register (or uniform pair for 64-bit) as a float source, with optional
    /// absolute-value and negation modifiers.
    pub fn ufsrc(&mut self, ur: u32, abs: bool, neg: bool, width: u32, g: &str) -> Result<String, String> {
        if ur >= 63 {
            return Ok(if width == 64 {
                if neg {
                    "0d8000000000000000"
                } else {
                    "0d0000000000000000"
                }
                .to_string()
            } else {
                if neg { "0f80000000" } else { "0f00000000" }.to_string()
            });
        }
        let src = if width == 64 {
            let q = self.temp(Ty::B64);
            if ur + 1 >= 63 {
                self.line(&format!("{g}cvt.u64.u32 {q}, %ur{ur};"));
            } else {
                self.line(&format!("{g}mov.b64 {q}, {{%ur{ur}, %ur{}}};", ur + 1));
            }
            q
        } else {
            format!("%ur{ur}")
        };
        self.fsrc_of(&src, abs, neg, width, g)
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
                    let start = self.kernel.params_base + p.offset;
                    off >= start
                        && off + 4 <= start + p.size
                        && (off - start).is_multiple_of(4)
                        && p.offset.is_multiple_of(4)
                        && p.size.is_multiple_of(4)
                }) {
                    let at = off - self.kernel.params_base - self.kernel.params[i].offset;
                    self.line(&format!("ld.param.b32 {t}, [p{i}+{at}];"));
                } else if off >= self.kernel.params_base
                    && off < self.kernel.params_base + self.kernel.params_size
                    && self.kernel.params.iter().any(|p| {
                        let start = self.kernel.params_base + p.offset;
                        start < off + 4 && start + p.size > off
                    })
                {
                    // A 32-bit load in the parameter area that straddles sub-word parameters,
                    // spans a sub-word parameter and alignment padding, or sits at a non-4-byte
                    // alignment inside a parameter: assemble it byte by byte.
                    self.line(&format!("mov.b32 {t}, 0;"));
                    for byte in 0..4u32 {
                        let addr = off + byte;
                        let in_param = self.kernel.params.iter().any(|p| {
                            let start = self.kernel.params_base + p.offset;
                            addr >= start && addr < start + p.size
                        });
                        if !in_param && addr >= self.kernel.const0.len() as u32 {
                            continue;
                        }
                        let b = self.bank_sub(guard, 0, addr, 1, false)?;
                        if byte == 0 {
                            self.line(&format!("or.b32 {t}, {t}, {b};"));
                        } else {
                            let shifted = self.temp(Ty::B32);
                            self.line(&format!("shl.b32 {shifted}, {b}, {};", byte * 8));
                            self.line(&format!("or.b32 {t}, {t}, {shifted};"));
                        }
                    }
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
                self.uses_const3 = true;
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
                    self.uses_const3 = true;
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
            // On sm_80, c[0x0][0x118] holds the 64-bit system descriptor paired with default
            // global LDG/STG instructions (which lift to ordinary PTX global accesses).
            0x118 if self.sm == 80 => Some("0"),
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

    /// The local-space address of the kernel's local-memory depot (`lwin_k{i}`).
    pub fn local_base(&mut self) -> String {
        let t = self.temp(Ty::B32);
        let name = self.local_depot();
        self.line(&format!("mov.u32 {t}, {name};"));
        t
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
                        let start = self.kernel.params_base + p.offset;
                        off >= start
                            && off + 8 <= start + p.size
                            && (off - start).is_multiple_of(8)
                            && p.offset.is_multiple_of(8)
                            && p.size.is_multiple_of(8)
                    })
                {
                    let at = off - self.kernel.params_base - self.kernel.params[i].offset;
                    self.line(&format!("ld.param.b64 {t}, [p{i}+{at}];"));
                } else if off >= self.kernel.params_base
                    && off < self.kernel.params_base + self.kernel.params_size
                    && self.kernel.params.iter().any(|p| {
                        let start = self.kernel.params_base + p.offset;
                        start < off + 8 && start + p.size > off
                    })
                {
                    // A 64-bit load in the parameter area that straddles adjacent parameters (e.g.
                    // ptxas coalescing two adjacent 32-bit parameters into ULDC.64 / LDC.64),
                    // spans a parameter and an alignment gap, or is only 4-byte aligned inside a
                    // parameter: load the two 32-bit halves separately and pack them.
                    let lo = self.bank32(guard, 0, off)?;
                    let hi = self.bank32(guard, 0, off + 4)?;
                    self.line(&format!("mov.b64 {t}, {{{lo}, {hi}}};"));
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
                self.uses_const3 = true;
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

    /// The shared-space address of the kernel's shared memory (static or dynamic).
    pub fn shared_base(&mut self) -> String {
        self.uses_shared = true;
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
}

const CONTROLS: u128 = 0x1ffff << USCHED;
const REUSE: u128 = 0xf << 122;
const BYTE: u128 = 0xff;

/// sm_80 `HFMA2.MMA Rd, Ra, Rb, Rc` (register-register-register, optional guard, abs/neg, sat).
const HFMA2_MMA: (u128, u128) = (0x0000000000000000_0000000000000235, 0x00000000001823ff_c00000fffffff000);

fn matches_form(bits: u128, (fixed, var): (u128, u128)) -> bool {
    bits & !var == fixed
}

enum LiftedWord {
    Sm75(Decoded),
    Bf16Pack {
        pg: u32,
        pg_not: u32,
        rd: u32,
        ra: u32,
        rb: u32,
    },
    F16Pack {
        pg: u32,
        pg_not: u32,
        rd: u32,
        ra: u32,
        rb: u32,
    },
    Bf16Add {
        pg: u32,
        pg_not: u32,
        rd: u32,
        ra: u32,
        rc: u32,
    },
    Hfma2Mma {
        pg: u32,
        pg_not: u32,
        rd: u32,
        ra: u32,
        rb: u32,
        rc: u32,
        ra_abs: bool,
        ra_neg: bool,
        rb_abs: bool,
        rb_neg: bool,
        rc_abs: bool,
        rc_neg: bool,
        sat: bool,
    },
}

/// Round one f32 value in a `.b32` register to its 16-bit bf16 bits in the low half of a `.b32`
/// temp (ties to even, canonical quiet NaN `0x7fff`).
fn bf16_round_to_u32(e: &mut Emitter, src: &str, g: &str) -> String {
    let bit16 = e.temp(Ty::B32);
    let sum = e.temp(Ty::B32);
    let rounded = e.temp(Ty::B32);
    let mag = e.temp(Ty::B32);
    let isnan = e.temp(Ty::Pred);
    let out = e.temp(Ty::B32);
    e.line(&format!("{g}shr.u32 {bit16}, {src}, 16;"));
    e.line(&format!("{g}and.b32 {bit16}, {bit16}, 1;"));
    e.line(&format!("{g}add.u32 {sum}, {src}, 0x7fff;"));
    e.line(&format!("{g}add.u32 {sum}, {sum}, {bit16};"));
    e.line(&format!("{g}shr.u32 {rounded}, {sum}, 16;"));
    e.line(&format!("{g}and.b32 {mag}, {src}, 0x7fffffff;"));
    e.line(&format!("{g}setp.gt.u32 {isnan}, {mag}, 0x7f800000;"));
    e.line(&format!("{g}selp.u32 {out}, 0x7fff, {rounded}, {isnan};"));
    out
}

impl<'a> Emitter<'a> {
    fn decode_word(&mut self, at: u64) -> Result<LiftedWord, String> {
        let w = self.word(at)?;
        if self.sm == 75 {
            let d = self
                .dec
                .decode(w)
                .ok_or_else(|| format!("the word at 0x{at:x} is not an sm_75 instruction"))?;
            return Ok(LiftedWord::Sm75(d));
        }
        // sm_80: match Ampere-specific encodings first (explicitly verified bitmasks from
        // `vf_tables::ampere`), then accept only words verified identical to sm_75 by the two
        // grammar descriptions (`AmpereWord::Same | AmpereWord::Described`).
        let bits = w & !(CONTROLS | REUSE);
        let pg = ((w >> 12) & 7) as u32;
        let pg_not = ((w >> 15) & 1) as u32;
        let rd = ((w >> 16) & BYTE) as u32;
        let addr = ((w >> 24) & BYTE) as u32;
        let rb = ((w >> 32) & BYTE) as u32;
        let offset = (w >> 40) as u32 & 0xff_ffff;
        let size = (w >> 73) as u32 & 7;

        let is_load = matches_form(bits, LOAD);
        let is_load_const = matches_form(bits, LOAD_CONST);
        let is_store = matches_form(bits, STORE);
        if is_load || is_load_const || is_store {
            if size == 7 {
                return Err(format!("invalid size of an sm_80 global access at 0x{at:x}"));
            }
            let desc = if is_store {
                (w >> 64) as u8 & 63
            } else {
                (w >> 32) as u8 & 63
            };
            if (desc > 60 && desc != 62 && desc != 63)
                || (desc <= 60 && !desc.is_multiple_of(2))
                || addr > 252
                || !addr.is_multiple_of(2)
            {
                return Err(format!("unsupported sm_80 address register pair at 0x{at:x}"));
            }
            if size >= 5 {
                let vector = if is_store { rb } else { rd };
                let width = if size == 6 { 4 } else { 2 };
                let zero_store = is_store && size == 6 && vector == 255;
                let valid_group = vector.is_multiple_of(width) && vector <= 256 - 2 * width;
                if !(valid_group || zero_store) {
                    return Err(format!("invalid register group for sm_80 vector access at 0x{at:x}"));
                }
            }
            let norm = if is_load || is_load_const {
                assemble(
                    "ldg__sImmOffset",
                    &[
                        ("e", Str("E")),
                        ("sz", Int(size)),
                        ("sem", Str(if is_load { "WEAK" } else { "CONSTANT" })),
                        ("sco", Str("SYS")),
                        ("cop", Str("EN")),
                        ("Rd", Int(rd)),
                        ("Ra", Int(addr)),
                        ("Ra_offset", Int(offset)),
                        ("Pu", Int(7)),
                        ("Pg", Int(pg)),
                        ("Pg_not", Int(pg_not)),
                    ],
                )
            } else {
                assemble(
                    "stg__sImmOffset",
                    &[
                        ("e", Str("E")),
                        ("sz", Int(size)),
                        ("sem", Str("WEAK")),
                        ("sco", Str("SYS")),
                        ("cop", Str("EN")),
                        ("Pg", Int(pg)),
                        ("Pg_not", Int(pg_not)),
                        ("Rb", Int(rb)),
                        ("Ra", Int(addr)),
                        ("Ra_offset", Int(offset)),
                    ],
                )
            }
            .ok_or_else(|| format!("cannot normalize sm_80 global access at 0x{at:x}"))?;
            let d = self
                .dec
                .decode(norm)
                .ok_or_else(|| format!("cannot decode normalized sm_80 global access at 0x{at:x}"))?;
            return Ok(LiftedWord::Sm75(d));
        }
        if matches_form(bits, BRA_MASK_ALL) {
            let norm = assemble("bra_", &[("Pg", Int(7)), ("Pp", Int(7)), ("cond", Str("DIV"))])
                .map(|op| op | (bits & BRA_MASK_ALL.1))
                .ok_or_else(|| format!("cannot normalize sm_80 branch at 0x{at:x}"))?;
            let d = self
                .dec
                .decode(norm)
                .ok_or_else(|| format!("cannot decode normalized sm_80 branch at 0x{at:x}"))?;
            return Ok(LiftedWord::Sm75(d));
        }
        if matches_form(bits, ATOM_ADD32) {
            let desc = (w >> 64) as u8 & 63;
            if (desc > 60 && desc != 62 && desc != 63)
                || (desc <= 60 && !desc.is_multiple_of(2))
                || addr > 252
                || !addr.is_multiple_of(2)
            {
                return Err(format!("unsupported sm_80 atomic address pair at 0x{at:x}"));
            }
            let norm = assemble(
                "atomg__RaNonRZ",
                &[
                    ("Rd", Int(rd)),
                    ("Pu", Int(7)),
                    ("Ra", Int(addr)),
                    ("Ra_offset", Int(offset)),
                    ("Rb", Int(rb)),
                    ("e", Str("E")),
                    ("sz", Str("32")),
                    ("op", Str("ADD")),
                    ("cop", Str("EN")),
                    ("sem", Str("STRONG")),
                    ("sco", Str("GPU")),
                ],
            )
            .ok_or_else(|| format!("cannot normalize sm_80 atomic at 0x{at:x}"))?;
            let d = self
                .dec
                .decode(norm)
                .ok_or_else(|| format!("cannot decode normalized sm_80 atomic at 0x{at:x}"))?;
            return Ok(LiftedWord::Sm75(d));
        }
        if matches_form(bits, HALF_CONSTANT) {
            let pair = (w >> 32) as u32;
            if [pair, pair >> 16].iter().any(|&half| half & 0x7c00 == 0x7c00) {
                return Err(format!("nonfinite sm_80 half constant at 0x{at:x}"));
            }
            let norm = assemble(
                "imad__RRsI_RRI",
                &[("Rd", Int(rd)), ("Ra", Int(255)), ("Rb", Int(255)), ("Sc", Int(pair))],
            )
            .ok_or_else(|| format!("cannot normalize sm_80 half constant at 0x{at:x}"))?;
            let d = self
                .dec
                .decode(norm)
                .ok_or_else(|| format!("cannot decode normalized sm_80 half constant at 0x{at:x}"))?;
            return Ok(LiftedWord::Sm75(d));
        }
        if matches_form(bits, COMMIT) {
            let norm = assemble("membar_", &[("sem", Str("SC")), ("sco", Str("CTA"))])
                .ok_or_else(|| format!("cannot normalize sm_80 commit at 0x{at:x}"))?;
            let d = self
                .dec
                .decode(norm)
                .ok_or_else(|| format!("cannot decode normalized sm_80 commit at 0x{at:x}"))?;
            return Ok(LiftedWord::Sm75(d));
        }
        let bf16_pack_pred = (BF16_PACK.0 & !0xf000, BF16_PACK.1 | 0xf000);
        if matches_form(bits, bf16_pack_pred) {
            return Ok(LiftedWord::Bf16Pack {
                pg,
                pg_not,
                rd,
                ra: addr,
                rb,
            });
        }
        let pack_pred = (PACK.0 & !0xf000, PACK.1 | 0xf000);
        if matches_form(bits, pack_pred) {
            return Ok(LiftedWord::F16Pack {
                pg,
                pg_not,
                rd,
                ra: addr,
                rb,
            });
        }
        let bf16_add_pred = (BF16_ADD.0 & !0xf000, BF16_ADD.1 | 0xf000);
        if matches_form(bits, bf16_add_pred) {
            let rc = ((w >> 64) & BYTE) as u32;
            return Ok(LiftedWord::Bf16Add {
                pg,
                pg_not,
                rd,
                ra: addr,
                rc,
            });
        }
        if matches_form(bits, HFMA2_MMA) {
            let rc = ((w >> 64) & BYTE) as u32;
            return Ok(LiftedWord::Hfma2Mma {
                pg,
                pg_not,
                rd,
                ra: addr,
                rb,
                rc,
                ra_neg: ((w >> 72) & 1) != 0,
                ra_abs: ((w >> 73) & 1) != 0,
                rb_abs: ((w >> 62) & 1) != 0,
                rb_neg: ((w >> 63) & 1) != 0,
                rc_abs: ((w >> 83) & 1) != 0,
                rc_neg: ((w >> 84) & 1) != 0,
                sat: ((w >> 77) & 1) != 0,
            });
        }
        // Any remaining word must be verified identical between sm_80 and sm_75 by the two
        // descriptions (`Same` or `Described`), or be an FP16 `HADD2`/`HMUL2`/`HFMA2` (verified
        // identical to sm_75 when sm_80-only `.RELU` bit 79 and `.BF16_V2` bit 85 are zero).
        let aw = ampere_word(w);
        let aw = if matches!(aw, AmpereWord::Same | AmpereWord::Described) {
            aw
        } else {
            ampere_word(w & !REUSE)
        };
        if matches!(aw, AmpereWord::Same | AmpereWord::Described) {
            let d = self
                .dec
                .decode(w)
                .ok_or_else(|| format!("the sm_80 word at 0x{at:x} failed to decode"))?;
            return Ok(LiftedWord::Sm75(d));
        }
        if let Some(d) = self.dec.decode(w)
            && (matches!(d.mnemonic, "HADD2" | "HMUL2")
                || (d.mnemonic == "HFMA2" && (w & ((1u128 << 79) | (1u128 << 85))) == 0))
            && matches!(
                d.name,
                "hadd2__RR"
                    | "hadd2__RI"
                    | "hadd2__RC"
                    | "hadd2__RU"
                    | "hmul2__RR"
                    | "hmul2__RI"
                    | "hmul2__RC"
                    | "hmul2__RU"
                    | "hfma2__RRR"
                    | "hfma2__RIR"
                    | "hfma2__RCR"
                    | "hfma2__RUR"
                    | "hfma2__RRI"
                    | "hfma2__RRC"
                    | "hfma2__RRU"
            )
        {
            return Ok(LiftedWord::Sm75(d));
        }
        Err(format!("unsupported sm_80 instruction {w:032x} at 0x{at:x}"))
    }

    fn emit_word(&mut self, at: u64, lw: &LiftedWord) -> Result<(), String> {
        match lw {
            LiftedWord::Sm75(d) => insn::emit(self, at, d),
            &LiftedWord::Bf16Pack { pg, pg_not, rd, ra, rb } => {
                let g = self.guard_of(pg, pg_not);
                let Some(dst) = self.dst(rd) else { return Ok(()) };
                // F2FP.BF16.PACK_AB Rd, Ra, Rb: low half = bf16(Rb), high half = bf16(Ra).
                let lo = if rb >= 255 {
                    "0".to_string()
                } else {
                    bf16_round_to_u32(self, &format!("%r{rb}"), &g)
                };
                if ra >= 255 {
                    self.line(&format!("{g}mov.b32 {dst}, {lo};"));
                } else {
                    let hi = bf16_round_to_u32(self, &format!("%r{ra}"), &g);
                    self.line(&format!("{g}prmt.b32 {dst}, {lo}, {hi}, 0x5410;"));
                }
                Ok(())
            }
            &LiftedWord::F16Pack { pg, pg_not, rd, ra, rb } => {
                let g = self.guard_of(pg, pg_not);
                let Some(dst) = self.dst(rd) else { return Ok(()) };
                // F2FP.PACK_AB Rd, Ra, Rb: low half = f16(Rb), high half = f16(Ra).
                let h_lo = self.temp(Ty::B16);
                let h_hi = self.temp(Ty::B16);
                if rb >= 255 {
                    self.line(&format!("{g}mov.b16 {h_lo}, 0;"));
                } else {
                    self.line(&format!("{g}cvt.rn.f16.f32 {h_lo}, %r{rb};"));
                }
                if ra >= 255 {
                    self.line(&format!("{g}mov.b16 {h_hi}, 0;"));
                } else {
                    self.line(&format!("{g}cvt.rn.f16.f32 {h_hi}, %r{ra};"));
                }
                self.line(&format!("{g}mov.b32 {dst}, {{{h_lo}, {h_hi}}};"));
                Ok(())
            }
            &LiftedWord::Bf16Add { pg, pg_not, rd, ra, rc } => {
                let g = self.guard_of(pg, pg_not);
                let Some(dst) = self.dst(rd) else { return Ok(()) };
                let a = self.src(ra);
                let c = self.src(rc);
                let (a_lo, c_lo, a_hi, c_hi) = (
                    self.temp(Ty::B32),
                    self.temp(Ty::B32),
                    self.temp(Ty::B32),
                    self.temp(Ty::B32),
                );
                self.line(&format!("{g}shl.b32 {a_lo}, {a}, 16;"));
                self.line(&format!("{g}shl.b32 {c_lo}, {c}, 16;"));
                self.line(&format!("{g}and.b32 {a_hi}, {a}, 0xffff0000;"));
                self.line(&format!("{g}and.b32 {c_hi}, {c}, 0xffff0000;"));
                let (s_lo, s_hi) = (self.temp(Ty::F32), self.temp(Ty::F32));
                self.line(&format!("{g}add.rn.f32 {s_lo}, {a_lo}, {c_lo};"));
                self.line(&format!("{g}add.rn.f32 {s_hi}, {a_hi}, {c_hi};"));
                let (b_lo, b_hi) = (self.temp(Ty::B32), self.temp(Ty::B32));
                self.line(&format!("{g}mov.b32 {b_lo}, {s_lo};"));
                self.line(&format!("{g}mov.b32 {b_hi}, {s_hi};"));
                let lo = bf16_round_to_u32(self, &b_lo, &g);
                let hi = bf16_round_to_u32(self, &b_hi, &g);
                self.line(&format!("{g}prmt.b32 {dst}, {lo}, {hi}, 0x5410;"));
                Ok(())
            }
            &LiftedWord::Hfma2Mma {
                pg,
                pg_not,
                rd,
                ra,
                rb,
                rc,
                ra_abs,
                ra_neg,
                rb_abs,
                rb_neg,
                rc_abs,
                rc_neg,
                sat,
            } => {
                let g = self.guard_of(pg, pg_not);
                let Some(dst) = self.dst(rd) else { return Ok(()) };
                let a_raw = self.src(ra);
                let b_raw = self.src(rb);
                let c_raw = self.src(rc);
                let a = insn::hsrc2(self, &a_raw, 0, ra_abs, ra_neg, &g)?;
                let b = insn::hsrc2(self, &b_raw, 0, rb_abs, rb_neg, &g)?;
                let c = insn::hsrc2(self, &c_raw, 0, rc_abs, rc_neg, &g)?;
                let sat_s = if sat { ".sat" } else { "" };
                self.line(&format!("{g}fma.rn.f16x2{sat_s} {dst}, {a}, {b}, {c};"));
                Ok(())
            }
        }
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
            if let LiftedWord::Sm75(d) = self.decode_word(at)? {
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
            }
            at += 16;
        }
        let mut at = start;
        while at < end {
            let lw = self.decode_word(at)?;
            if self.labels.contains(&at) {
                let l = self.label(at);
                self.line(&format!("{l}:"));
            }
            self.emit_word(at, &lw).map_err(|why| format!("0x{at:x}: {why}"))?;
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

/// Whether `body` mentions any identifier in `idents` as a whole PTX identifier (not inside a
/// comment or a longer identifier), scanned in a single O(|body|) pass.
pub(crate) fn body_mentions_any_ident(body: &str, idents: &HashSet<&str>) -> bool {
    if idents.is_empty() {
        return false;
    }
    let skip_reg_and_num = !idents
        .iter()
        .any(|s| s.as_bytes().first().is_some_and(|&b| b == b'%' || b.is_ascii_digit()));
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b == b'%';
    for line in body.lines() {
        let code = line.split("//").next().unwrap_or(line);
        let bytes = code.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if is_id(bytes[i]) {
                let start = i;
                i += 1;
                while i < bytes.len() && is_id(bytes[i]) {
                    i += 1;
                }
                if skip_reg_and_num && (bytes[start] == b'%' || bytes[start].is_ascii_digit()) {
                    continue;
                }
                if idents.contains(&code[start..i]) {
                    return true;
                }
            } else {
                i += 1;
            }
        }
    }
    false
}

/// Whether `body` mentions `ident` as a whole PTX identifier (not inside a comment or longer name).
#[cfg(test)]
pub(crate) fn body_mentions_ident(body: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let set = HashSet::from([ident]);
    body_mentions_any_ident(body, &set)
}

/// Emit the PTX of the whole module.
pub fn emit(module: &Module, opts: &Options) -> Result<LiftResult, String> {
    emit_selected(module, opts, None, true)
}

/// Emit PTX for only the kernels in `only` (or all kernels when `None`). When `only` is `Some`,
/// constant-bank mirrors (`c0_k*`, `c2_k*`, `c3_k*`) are emitted only for kernels that succeeded;
/// when `emit_globals` is `false`, top-level `module.globals.vars` declarations are omitted.
pub fn emit_selected(
    module: &Module,
    opts: &Options,
    only: Option<&HashSet<String>>,
    emit_globals: bool,
) -> Result<LiftResult, String> {
    let mut out = String::new();
    writeln!(out, "//").unwrap();
    writeln!(
        out,
        "// Lifted from sm_{} machine code by vf-lift. Not edited by hand.",
        module.sm
    )
    .unwrap();
    writeln!(out, "//").unwrap();
    writeln!(out, ".version {}.{}", opts.version_major, opts.version_minor).unwrap();
    writeln!(out, ".target sm_{}", opts.target_sm).unwrap();
    writeln!(out, ".address_size 64").unwrap();
    writeln!(out).unwrap();

    // The module's own variables (`__device__` objects, string literals).
    if emit_globals {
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
    }

    // The kernels first (into strings): what they need of the data sections is known only after
    // they are lifted, and PTX wants the declarations before the code.
    let mut functions = Vec::new();
    let mut entries: Vec<String> = Vec::new();
    let mut mirrors: Vec<(usize, &Kernel, Vec<u8>, u32)> = Vec::new();
    let mut dyn_shared: Vec<String> = Vec::new();
    let mut emitted_indices: HashSet<usize> = HashSet::new();
    let global_names: HashSet<&str> = module
        .globals
        .vars
        .iter()
        .filter(|v| !v.name.is_empty())
        .map(|v| v.name.as_str())
        .collect();
    for (ki, k) in module.kernels.iter().enumerate() {
        if let Some(selected) = only
            && !selected.contains(&k.name)
        {
            continue;
        }
        // The kernel's static shared memory (`k.shared_size`, its `.nv.shared.<name>` section):
        // more than the PTX's target gives a block, the compiler for the device refuses the
        // module as a whole. Refused here, like a kernel whose code cannot be lifted: it is left
        // out of the PTX, and named with both numbers. (A kernel at the limit exactly is lifted.)
        if let Some(limit) = vf_sass::translate::shared_memory_per_block(opts.target_sm)
            && k.shared_size > limit
        {
            functions.push(FunctionReport {
                name: k.name.clone(),
                entry: true,
                instructions: 0,
                refused: Some(vf_sass::translate::shared_memory_refusal(k.shared_size, opts.target_sm)),
                uses_const3: false,
                uses_device_global: false,
            });
            continue;
        }
        if let Some(rel) = k.relocations.first() {
            functions.push(FunctionReport {
                name: k.name.clone(),
                entry: true,
                instructions: 0,
                refused: Some(format!(
                    "an unhandled code relocation (type 0x{:x} at 0x{:x} targeting {})",
                    rel.rtype, rel.offset, rel.target
                )),
                uses_const3: false,
                uses_device_global: false,
            });
            continue;
        }
        let end = k.own_end();
        let mut e = Emitter::new_with_sm(k, ki, module.sm);
        e.active.push((0, end));
        let lifted = e.emit_range(0, end, String::new(), None);
        match lifted {
            Ok(()) => {
                let uses_device_global = body_mentions_any_ident(&e.body, &global_names);
                functions.push(FunctionReport {
                    name: k.name.clone(),
                    entry: true,
                    instructions: e.lifted,
                    refused: None,
                    uses_const3: e.uses_const3,
                    uses_device_global,
                });
                emitted_indices.insert(ki);
                if e.uses_shared && k.shared_size == 0 {
                    dyn_shared.push(e.shared_name());
                }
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
                    uses_const3: e.uses_const3,
                    uses_device_global: false,
                });
            }
        }
    }

    // The data the kernels asked for, then the static data sections, then the code.
    for name in &dyn_shared {
        writeln!(out, ".extern .shared .align 16 .b8 {name}[];").unwrap();
    }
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
        if only.is_some() && !emitted_indices.contains(&ki) {
            continue;
        }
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
    // The launch contract of the source kernel, so that every block size that launched it on the
    // GPU it was built for launches the lifted kernel here: both architectures have the same
    // 64K-register SM file and the same 1024-thread block limit. A kernel whose ELF records block
    // dimensions carries them again (`.reqntid`, `.maxntid`): the driver enforces on this GPU
    // what it enforced on the source's. And every kernel with a register count carries a cap:
    // without one, the compiler may use more registers than the source kernel had (the lift's
    // temporaries enlarge the pressure) and a launch refuses with "too many resources requested
    // for launch". A spill is the compiler's own local allocation and never touches the window
    // the LDL/STL names.
    if let Some([x, y, z]) = k.reqntid {
        // The kernel demands these dimensions (Triton writes `.reqntid` for every kernel): a
        // launch of others was refused on the source GPU, and is refused here.
        writeln!(out, ".reqntid {x}, {y}, {z}").unwrap();
    } else if let Some([x, y, z]) = k.maxntid {
        // The kernel was built under `__launch_bounds__` (`__global__` kernels of the CUDA C
        // compiler record the bound as EIATTR_MAX_THREADS): the program itself cannot launch
        // the kernel with more threads than it promises, there as here.
        writeln!(out, ".maxntid {x}, {y}, {z}").unwrap();
    }
    if k.regcount > 0 {
        // The register count is the kernel's occupancy as much as its launch contract: a count
        // of R keeps a block of up to ceil(R / 8) * 8 * 32 * ceil(threads / 32) registers —
        // with 65,536 on the SM, at most ceil(R / 8) * 8 <= 64 keeps every block of up to 1024
        // threads launchable, which is what a count of at most 64 allowed on the source GPU
        // too. Such a kernel is capped at 64, not at its own count: the launch configurations
        // are the same, and the lift's expanded temporaries (Turing's uniform registers become
        // ordinary ones) fit without the spills a tighter cap forces. Above 64 the count
        // stays: a kernel of, say, 80 registers launches blocks of up to 800 threads there,
        // which a cap of 128 (512 threads) would refuse. (Measured on the GTX 1070,
        // Qwen-Image-2.1: the kernels of the pipeline that ran at 30-42 registers for their
        // source counts lost their local-memory spills and ran up to 2.9x faster at the 64
        // cap; where the compiler then takes far more registers than the source had, a
        // latency-bound kernel can give up its occupancy and run slower, which is why the cap
        // bounds the compiler at twice the source's budget rather than leaving it free.)
        writeln!(out, ".maxnreg {}", k.regcount.max(64)).unwrap();
    }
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
