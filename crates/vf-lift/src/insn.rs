//! The meaning of each sm_75 class this lift knows, as PTX. One function per family; the class
//! name selects the family and the operand shapes, and every operand is read by its name from the
//! decoded record (the names are the descriptions' operand names, the same the assembler uses).
//!
//! Every rule states the SASS semantics it reproduces. Where the corpus or a twin build has not
//! pinned a meaning, the class is refused instead of emitted.

use vf_sass::decode::Decoded;

use crate::emit::{Emitter, Ty};

fn s(d: &Decoded, name: &str, default: u32) -> u32 {
    d.op_or_name(name, default)
}

fn has(d: &Decoded, name: &str) -> bool {
    d.has_op_name(name)
}

fn hex(v: u32) -> String {
    format!("0x{v:x}")
}

fn hexf32(v: u32) -> String {
    format!("0f{v:08x}")
}

/// A 64-bit float immediate of the descriptions: the high 32 bits of the double (dbl's `DFMA R4,
/// R2, R2, 1` carries 0x3ff00000 and `DMUL ..., 2.2250738585072014e-308` 0x00100000).
fn hexf64(hi: u32) -> String {
    format!("0d{:016x}", (hi as u64) << 32)
}

/// The uniform carry-in predicate of an `.X` instruction, as the 0/1 value an add takes
/// (unguarded: it only reads).
fn ucarry_in(e: &mut Emitter, p: u32, not: bool) -> String {
    let t = e.temp(Ty::B32);
    match e.upred(p) {
        None => {
            let v = if not { 0 } else { 1 };
            e.line(&format!("mov.u32 {t}, {v};"));
        }
        Some(pr) => {
            if not {
                e.line(&format!("selp.u32 {t}, 0, 1, {pr};"));
            } else {
                e.line(&format!("selp.u32 {t}, 1, 0, {pr};"));
            }
        }
    }
    t
}

/// A 32-bit addend widened to 64 bits with its negate/invert modifier applied.
/// On non-`.X` adds, hardware negation `-x` is `(~x) + 1` in 33-bit arithmetic, so `-0`
/// produces `0x1_0000_0000` (sum 0, carry 1 — no borrow in a 64-bit subtraction).
fn add_operand64(e: &mut Emitter, src: &str, neg: bool, inv: bool, g: &str) -> String {
    let q = e.temp(Ty::B64);
    if inv {
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}not.b32 {t}, {src};"));
        e.line(&format!("{g}cvt.u64.u32 {q}, {t};"));
    } else if neg {
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}not.b32 {t}, {src};"));
        e.line(&format!("{g}cvt.u64.u32 {q}, {t};"));
        e.line(&format!("{g}add.u64 {q}, {q}, 1;"));
    } else {
        e.line(&format!("{g}cvt.u64.u32 {q}, {src};"));
    }
    q
}

/// A uniform register pair `URlo:URlo+1` as a `.b64` temporary (URZ is 0).
fn upair(e: &mut Emitter, lo: u32, g: &str) -> String {
    let q = e.temp(Ty::B64);
    if lo >= 63 {
        e.line(&format!("{g}mov.u64 {q}, 0;"));
    } else if lo + 1 >= 63 {
        e.line(&format!("{g}cvt.u64.u32 {q}, %ur{lo};"));
    } else {
        e.line(&format!("{g}mov.b64 {q}, {{%ur{lo}, %ur{}}};", lo + 1));
    }
    q
}

/// The rounding suffix of a Round1 field (RN/RM/RP/RZ).
fn rnd1(v: u32) -> Result<&'static str, String> {
    Ok(match v {
        0 => ".rn",
        1 => ".rm",
        2 => ".rp",
        3 => ".rz",
        _ => return Err(format!("a rounding mode {v}")),
    })
}

/// The `.ftz` of the instruction: the `fmz` field (nofmz/FMZ/FTZ) when a class has it, else the
/// `ftz` field (noftz/FTZ).
fn ftz(d: &Decoded) -> Result<&'static str, String> {
    if has(d, "fmz") {
        match s(d, "fmz", 0) {
            0 => Ok(""),
            2 => Ok(".ftz"),
            v => Err(format!("the fmz mode {v}")),
        }
    } else if has(d, "ftz") {
        match s(d, "ftz", 0) {
            0 => Ok(""),
            1 => Ok(".ftz"),
            v => Err(format!("the ftz mode {v}")),
        }
    } else {
        Ok("")
    }
}

pub fn emit(e: &mut Emitter, pc: u64, d: &Decoded) -> Result<(), String> {
    let n = d.name;
    // The source's convergence bookkeeping: PTX branches carry the reconvergence the driver's
    // compiler builds, so these have no instruction of their own (the word route drops them too:
    // "bmov→NOP, bssy→SSY", and the Pascal target's emit has no barrier bookkeeping).
    if n.starts_with("bssy_") {
        // The convergence region's name: BREAK of the same register branches to the label.
        let reg = s(d, "barReg", 0);
        if let Some(target) = e.target_of(d, pc)?
            && target >= 0
        {
            e.bssy_targets.insert(reg, target as u64);
        }
        return Ok(());
    }
    if n.starts_with("break") {
        let Some(g) = e.cf_guard(d) else {
            return Ok(());
        };
        let reg = s(d, "barReg", 0);
        let Some(&target) = e.bssy_targets.get(&reg) else {
            return Err(format!(
                "a BREAK of barrier register {reg} whose region this lift did not see"
            ));
        };
        let l = e.branch_to(pc, target as i64)?;
        e.line(&format!("{g}bra {l};"));
        return Ok(());
    }
    if n.starts_with("lepc") {
        // LEPC (the current instruction's address — the bank-4 system-call path's return
        // address): a reported trap, as that whole unreproducible path's reads are.
        let v = e.reported_trap("", "LEPC (the bank-4 system-call path's return address)");
        let Some(dst) = e.dst(s(d, "Rd", 255)) else {
            return Ok(());
        };
        e.line(&format!("mov.b32 {dst}, {v};"));
        return Ok(());
    }
    if n == "nop_"
        || n.starts_with("bsync_")
        || n.starts_with("bmov_")
        || n.starts_with("warpsync")
        || n.starts_with("depbar")
    {
        return Ok(());
    }
    if n.starts_with("mov__") {
        return mov(e, d);
    }
    if n.starts_with("umov") {
        return umov(e, d);
    }
    if n.starts_with("r2ur") {
        return r2ur(e, d);
    }
    if n.starts_with("yield") || n.starts_with("nanosleep") {
        // Scheduler / backoff hints with no architectural state change (and nanosleep has no
        // sm_61 PTX form; PTX allows an approximate 0 ns sleep).
        return Ok(());
    }
    if n.starts_with("s2r_") {
        return s2r(e, d);
    }
    if n.starts_with("imad") {
        return imad(e, d);
    }
    if n.starts_with("uimad") {
        return uimad(e, d);
    }
    if n.starts_with("uiadd3") {
        return uiadd3(e, d);
    }
    if n.starts_with("ulea") {
        return ulea(e, d);
    }
    if n.starts_with("usel") {
        return usel(e, d);
    }
    if n.starts_with("imnmx") {
        return imnmx(e, d);
    }
    if n.starts_with("cs2r") {
        return cs2r(e, d);
    }
    if n.starts_with("iabs") {
        return iabs(e, d);
    }
    if n.starts_with("s2ur") {
        return s2ur(e, d);
    }
    if n.starts_with("prmt") {
        return prmt(e, d);
    }
    if n.starts_with("hadd2") {
        return hadd2(e, d);
    }
    if n == "vote_" || n == "voteu_" {
        return vote(e, d);
    }
    if n.starts_with("ldc") {
        return ldc(e, d);
    }
    if n.starts_with("iadd3") {
        return iadd3(e, d);
    }
    if n.starts_with("lea") {
        return lea(e, d);
    }
    if n.starts_with("shfl") {
        return shfl(e, d);
    }
    if n.starts_with("ushf") {
        return shf(e, d, true);
    }
    if n.starts_with("shf") {
        return shf(e, d, false);
    }
    if n.starts_with("usgxt") {
        return sgxt(e, d, true);
    }
    if n.starts_with("sgxt") {
        return sgxt(e, d, false);
    }
    if n.starts_with("lop3") {
        return lop3(e, d);
    }
    if n.starts_with("ulop3") {
        return ulop3(e, d);
    }
    if n.starts_with("uisetp") {
        return uisetp(e, d);
    }
    if n.starts_with("fmnmx") {
        return fmnmx(e, d);
    }
    if n.starts_with("p2r") {
        return p2r(e, d);
    }
    if n.starts_with("plop3") {
        return plop3(e, d);
    }
    if n.starts_with("fchk") {
        return fchk(e, d);
    }
    if n.starts_with("sel") {
        return sel(e, d);
    }
    if n.starts_with("isetp") {
        return isetp(e, d);
    }
    if n.starts_with("fsetp") {
        return fsetp(e, d, false);
    }
    // The bank form before the generic dsetp route: it reads the second operand from the bank.
    if n.starts_with("dsetp__RRC_RC") {
        return dsetp_bank(e, d);
    }
    if n.starts_with("dsetp") {
        return fsetp(e, d, true);
    }
    if n.starts_with("ffma") || n.starts_with("fadd") || n.starts_with("fmul") {
        return f_arith(e, d, 32);
    }
    if n.starts_with("dfma__RRC_RRC") || n.starts_with("dfma__RsIR_RIR") {
        return dfma_more(e, d);
    }
    if n.starts_with("dfma") || n.starts_with("dadd") || n.starts_with("dmul") {
        return f_arith(e, d, 64);
    }
    if n.starts_with("ldg") {
        return ldg(e, d);
    }
    if n.starts_with("ld__") {
        return ld_generic(e, d);
    }
    if n.starts_with("stg") {
        return stg(e, d);
    }
    if n.starts_with("st__") {
        return st_generic(e, d);
    }
    if n.starts_with("membar") {
        return membar(e, d);
    }
    if n.starts_with("fset__") {
        return fset(e, d);
    }
    if n.starts_with("uprmt") {
        return uprmt(e, d);
    }
    if n.starts_with("lds") {
        return shared(e, d, true);
    }
    if n.starts_with("stl") {
        return local(e, d, false);
    }
    if n.starts_with("ldl") {
        return local(e, d, true);
    }
    if n.starts_with("sts") {
        return shared(e, d, false);
    }
    if n.starts_with("uldc") {
        return uldc(e, d);
    }
    if n.starts_with("red") || n.starts_with("atom") {
        return red(e, d);
    }
    if n.starts_with("bar__") {
        let g = e.guard(d);
        let id = s(d, "Sb", 0);
        let count = s(d, "Sc", 0);
        if count == 0 {
            e.line(&format!("{g}bar.sync {id};"));
        } else {
            e.line(&format!("{g}bar.sync {id}, {count};"));
        }
        return Ok(());
    }
    if n.starts_with("mufu") {
        return mufu(e, d);
    }
    if n.starts_with("popc") {
        return popc(e, d);
    }
    if n.starts_with("brev") {
        return brev(e, d);
    }
    if n.starts_with("flo") {
        return flo(e, d);
    }
    if n.starts_with("i2f") {
        return i2f(e, d);
    }
    if n.starts_with("f2i") {
        return f2i(e, d);
    }
    if n.starts_with("f2f") {
        return f2f(e, d);
    }
    if n.starts_with("frnd") {
        return frnd(e, d);
    }
    if n.starts_with("fsel") {
        return fsel(e, d);
    }
    if n.starts_with("hmul2") {
        return hmul2(e, d);
    }
    if n.starts_with("hfma2") {
        return hfma2(e, d);
    }
    if n.starts_with("exit") {
        let Some(g) = e.cf_guard(d) else {
            return Ok(());
        };
        e.line(&format!("{g}exit;"));
        return Ok(());
    }
    if n.starts_with("cctl") {
        // Cache management (invalidate/write-back): no sm_61 form. It is a
        // hint-class instruction — the lifted kernel's data flow goes through
        // the ordinary load/store sequence on this GPU, as with the cache hints
        // of ldg, which the plain family drops.
        return Ok(());
    }
    if n.starts_with("errbar") {
        // ERRBAR is emitted by ptxas for sm_75 immediately after MEMBAR.SC.GPU as
        // part of membar.gl / __threadfence() (waits for asynchronous memory error
        // reporting; it does not trap). Pascal (sm_61) has no separate ERRBAR and
        // MEMBAR.SC.GPU already lifts to membar.gl (MEMBAR.GL.IVALLD on sm_61).
        return Ok(());
    }
    if n.starts_with("bra_") {
        let Some(g) = e.cf_guard(d) else {
            return Ok(());
        };
        let Some(target) = e.target_of(d, pc)? else {
            return Err("a branch with no relative field".into());
        };
        let l = e.branch_to(pc, target)?;
        e.line(&format!("{g}bra {l};"));
        return Ok(());
    }
    if n.starts_with("brx") {
        return brx_(e, d, pc);
    }
    if n.starts_with("call") {
        let Some(g) = e.cf_guard(d) else {
            return Ok(());
        };
        let Some(target) = e.target_of(d, pc)? else {
            // The indirect call (CALL.ABS.NOINC R2): the target is a register — the bank-4
            // system-call path. A reported trap, as that whole path's reads are.
            let v = e.reported_trap(&g, "an indirect call (the bank-4 system-call path)");
            let _ = v;
            return Ok(());
        };
        return e.call(target, &g);
    }
    if n.starts_with("ret") {
        let Some(g) = e.cf_guard(d) else {
            return Ok(());
        };
        match e.ret_label.clone() {
            Some(l) => {
                e.line(&format!("{g}bra {l};"));
                Ok(())
            }
            None => Err(format!("a ret at 0x{pc:x} outside a called function")),
        }
    } else {
        Err(format!("the class {n} is not lifted"))
    }
}

/// BRX: the branch through a register whose table the `.nv.info` records (attribute 0x34). The
/// register holds the byte offset of the target in the section and the immediate is minus where
/// the next instruction is (`reference/translate.py`, `relative`), so the target is the
/// register's own value — one of the places of the table, and the places of a compiler's table
/// sit far apart (each case of the switch is a block of its own). PTX has no indexed branch to
/// scattered targets, so the lift takes the compare form: one `setp.eq` and a guarded `bra` per
/// place. On a value that is no place of the table the source jumps as wildly as this falls
/// through: the kernel's own bounds check, lifted with the rest, is what keeps the register on
/// the table. Under a guard the ladder is skipped whole: the inverse branch of the guard jumps
/// past it, so the compares never run where the source's branch does not.
fn brx_(e: &mut Emitter, d: &Decoded, pc: u64) -> Result<(), String> {
    let Some(g) = e.cf_guard(d) else {
        return Ok(());
    };
    let ra = s(d, "Ra", 255);
    if ra >= 255 {
        return Err("a branch through RZ".into());
    }
    let targets = e.brx_targets(pc, d)?;
    let skip = if g.is_empty() {
        None
    } else {
        // The inverse of the guard: where it would not run, the ladder is left out whole.
        let g = g.trim().trim_start_matches('@');
        let (p, neg) = match g.strip_prefix('!') {
            Some(p) => (p, false),
            None => (g, true),
        };
        let l = e.fresh_label();
        e.line(&format!("@{}{p} bra {l};", if neg { "!" } else { "" }));
        Some(l)
    };
    for t in &targets {
        let c = e.temp(Ty::Pred);
        e.line(&format!("setp.eq.u32 {c}, %r{ra}, {t:#x};"));
        e.line(&format!("@{c} bra {};", e.label(*t)));
    }
    if let Some(l) = skip {
        e.line(&format!("{l}:"));
    }
    Ok(())
}

// ---- Data movement ----

/// USEL: the uniform-register select by a uniform predicate.
fn usel(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let urd = s(d, "URd", 63);
    if urd >= 63 {
        return Ok(());
    }
    let a = e.usrc(s(d, "URa", 63));
    let b = if has(d, "Sb") {
        hex(s(d, "Sb", 0))
    } else {
        e.usrc(s(d, "URb", 63))
    };
    let Some(p) = e.upred(s(d, "UPp", 7)) else {
        let not = s(d, "UPp@not", 0) != 0;
        let v = if not { b } else { a };
        e.line(&format!("{g}mov.b32 %ur{urd}, {v};"));
        return Ok(());
    };
    if s(d, "UPp@not", 0) != 0 {
        e.line(&format!("{g}selp.b32 %ur{urd}, {b}, {a}, {p};"));
    } else {
        e.line(&format!("{g}selp.b32 %ur{urd}, {a}, {b}, {p};"));
    }
    Ok(())
}

/// UMOV: an immediate (`umov__UI`) or uniform register (`umov__UR`) into a uniform register.
fn umov(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let urd = s(d, "URd", 63);
    if urd >= 63 {
        return Ok(());
    }
    let v = if has(d, "URb") {
        e.usrc(s(d, "URb", 63))
    } else if has(d, "Sb") {
        hex(s(d, "Sb", 0))
    } else {
        return Err(format!("the class {} is not lifted", d.name));
    };
    e.line(&format!("{g}mov.b32 %ur{urd}, {v};"));
    Ok(())
}

/// R2UR: move a warp-uniform value from an ordinary register into a uniform register.
/// Only the plain `r2ur__noOR` form without a predicate write (`Pu == PT`) is lifted, matching
/// the Volta translator; `.OR` and predicate-writing forms are refused.
fn r2ur(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    if d.name != "r2ur__noOR" || s(d, "Pu", 7) != 7 {
        return Err(format!("the class {} is not lifted", d.name));
    }
    let g = e.guard(d);
    let urd = s(d, "URd", 63);
    if urd >= 63 {
        return Ok(());
    }
    let ra = e.src(s(d, "Ra", 255));
    e.line(&format!("{g}mov.b32 %ur{urd}, {ra};"));
    Ok(())
}

/// MOV: `Rd = c[bank][addr]` (`mov__RC`, the address in 4-byte units), `Rd = imm` (`mov__RI`),
/// `Rd = Rb` (`mov__RR`).
fn mov(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let v = if d.name.starts_with("mov__RC") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else if d.name.starts_with("mov__RI") {
        hex(s(d, "Sb", 0))
    } else if d.name.starts_with("mov__RR") {
        e.src(s(d, "Rb", 255))
    } else if d.name.starts_with("mov__RU") {
        let ur = s(d, "URb", 63);
        if ur >= 63 {
            "0".to_string()
        } else {
            let t = e.temp(Ty::B32);
            e.line(&format!("mov.b32 {t}, %ur{ur};"));
            t
        }
    } else {
        return Err(format!("the class {} is not lifted", d.name));
    };
    if let Some(dst) = e.dst(rd) {
        e.line(&format!("{g}mov.b32 {dst}, {v};"));
    }
    Ok(())
}

/// S2R: the special registers this lift knows, as PTX's own.
fn s2r(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(rd) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    let sr = s(d, "SRa", 0);
    if sr == 0x51 {
        // SR_CLOCKHI: the high word of the 64-bit clock.
        let q = e.temp(Ty::B64);
        let t = e.temp(Ty::B64);
        e.line(&format!("mov.u64 {q}, %clock64;"));
        e.line(&format!("shr.u64 {t}, {q}, 32;"));
        e.line(&format!("{g}cvt.u32.u64 {rd}, {t};"));
        return Ok(());
    }
    let v = sr_value(sr)?;
    e.line(&format!("{g}mov.u32 {rd}, {v};"));
    Ok(())
}

// ---- Integer arithmetic ----

enum Src2 {
    Reg(u32),
    UReg(u32),
    Imm(u32),
    Bank(u32, u32),
}

enum Src3 {
    Reg(u32),
    UReg(u32),
    Imm(u32),
    Bank(u32, u32),
}

/// IMAD: `Rd = Ra * f2 + add`, `fmt` giving the multiply's signedness, `.X` adding the carry of
/// `Pp`. A wide form writes the 64-bit product-sum into `Rd:Rd+1`; its `Pu` is the carry out of
/// the 64-bit sum (dbl's 96-bit product materializes it: `IMAD.WIDE.U32 R10, P0, R4, k, R6` then
/// `IMAD.X R13, RZ, RZ, RZ, P0`), while a 32-bit form's `Pu` is the carry out of its 32-bit sum.
fn imad(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let wide = d.name.starts_with("imad_wide");
    let hi_form = d.name.starts_with("imad_hi");
    let xf = d.name.contains("_x__");
    let shape = d.name.rsplit("__").next().unwrap_or("");
    let signed = s(d, "fmt", 0) == 1;
    let rd = s(d, "Rd", 255);
    let ra = s(d, "Ra", 255);
    let ra_neg = s(d, "Ra@negate", 0) != 0;
    let pu = s(d, "Pu", 7);

    let (f2, add) = match shape {
        "RCR_RCR" => (
            Src2::Bank(s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4),
            Src3::Reg(s(d, "Rc", 255)),
        ),
        "RRC_RRC" => (
            Src2::Reg(s(d, "Rb", 255)),
            Src3::Bank(s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4),
        ),
        "RsIR_RIR" => (Src2::Imm(s(d, "Sb", 0)), Src3::Reg(s(d, "Rc", 255))),
        "RRsI_RRI" => (Src2::Reg(s(d, "Rb", 255)), Src3::Imm(s(d, "Sc", 0))),
        "RRR_RRR" => (Src2::Reg(s(d, "Rb", 255)), Src3::Reg(s(d, "Rc", 255))),
        "RRU_RRU" => (Src2::Reg(s(d, "Rb", 255)), Src3::UReg(s(d, "URc", 63))),
        // The mixed shapes: one register of each kind (imad__RUR_RUR).
        "RUR_RUR" => (Src2::UReg(s(d, "URb", 63)), Src3::Reg(s(d, "Rc", 255))),
        _ => return Err(format!("the operand shape {shape} of {}", d.name)),
    };
    let cin = if xf {
        Some((s(d, "Pp", 7), s(d, "Pp@not", 0) != 0))
    } else {
        None
    };
    let (c_neg, c_inv) = match &add {
        Src3::Reg(_) => (s(d, "Rc@negate", 0) != 0, s(d, "Rc@invert", 0) != 0),
        Src3::UReg(_) => (s(d, "URc@negate", 0) != 0, s(d, "URc@invert", 0) != 0),
        Src3::Bank(..) => (s(d, "Sc@negate", 0) != 0, s(d, "Sc@invert", 0) != 0),
        Src3::Imm(_) => (false, false),
    };

    if hi_form {
        // IMAD.HI: the upper half of a product-sum — the 64-bit product of Ra and the
        // immediate/register plus the 64-bit addend pair at Rc, shifted right 32, with 64-bit
        // carry-out written to Pu when present.
        let a = e.val32(ra, ra_neg, false, &g);
        let b = match f2 {
            Src2::Reg(r) => e.src(r),
            Src2::UReg(u) => e.usrc(u),
            Src2::Imm(v) => hex(v),
            Src2::Bank(bank, off) => e.bank32(&g, bank, off)?,
        };
        let prod = e.temp(Ty::B64);
        let mop = if signed { "mul.wide.s32" } else { "mul.wide.u32" };
        e.line(&format!("{g}{mop} {prod}, {a}, {b};"));
        let pair = match add {
            Src3::Reg(r) => e.pair(r),
            Src3::UReg(u) => upair(e, u, &g),
            Src3::Bank(bank, off) => e.bank64(&g, bank, off)?,
            Src3::Imm(v) => {
                let q = e.temp(Ty::B64);
                e.line(&format!("{g}mov.u64 {q}, {};", hex(v)));
                q
            }
        };
        let sum = e.temp(Ty::B64);
        if c_inv {
            let inv_q = e.temp(Ty::B64);
            e.line(&format!("{g}not.b64 {inv_q}, {pair};"));
            e.line(&format!("{g}add.u64 {sum}, {prod}, {inv_q};"));
        } else if c_neg {
            e.line(&format!("{g}sub.u64 {sum}, {prod}, {pair};"));
        } else {
            e.line(&format!("{g}add.u64 {sum}, {prod}, {pair};"));
        }
        let mut total = sum.clone();
        let mut cin_added = false;
        if let Some((p, not)) = cin
            && !(p >= 7 && not)
        {
            let c = e.carry_in(p, not)?;
            let c64 = e.temp(Ty::B64);
            e.line(&format!("{g}cvt.u64.u32 {c64}, {c};"));
            let t = e.temp(Ty::B64);
            e.line(&format!("{g}add.u64 {t}, {total}, {c64};"));
            total = t;
            cin_added = true;
        }
        let hi = e.temp(Ty::B64);
        e.line(&format!("{g}shr.u64 {hi}, {total}, 32;"));
        if let Some(dst) = e.dst(rd) {
            e.line(&format!("{g}cvt.u32.u64 {dst}, {hi};"));
        }
        if pu != 7 {
            let Some(pd) = e.pred(pu) else {
                return Err("a carry-out to PT".into());
            };
            let c1 = e.temp(Ty::Pred);
            if c_neg {
                e.line(&format!("{g}setp.ge.u64 {c1}, {prod}, {pair};"));
            } else {
                e.line(&format!("{g}setp.lt.u64 {c1}, {sum}, {prod};"));
            }
            if cin_added {
                let c2 = e.temp(Ty::Pred);
                let c3 = e.temp(Ty::Pred);
                e.line(&format!("{g}setp.lt.u64 {c2}, {total}, {sum};"));
                e.line(&format!("{g}or.pred {c3}, {c1}, {c2};"));
                e.line(&format!("{g}mov.pred {pd}, {c3};"));
            } else {
                e.line(&format!("{g}mov.pred {pd}, {c1};"));
            }
        }
        return Ok(());
    }
    if wide {
        let a = e.val32(ra, ra_neg, false, &g);
        let prod = e.temp(Ty::B64);
        let mop = if signed { "mul.wide.s32" } else { "mul.wide.u32" };
        match f2 {
            Src2::Reg(r) => e.line(&format!("{g}{mop} {prod}, {a}, {};", e.src(r))),
            Src2::UReg(u) => {
                let b = e.usrc(u);
                e.line(&format!("{g}{mop} {prod}, {a}, {b};"));
            }
            Src2::Imm(v) => e.line(&format!("{g}{mop} {prod}, {a}, {v};")),
            Src2::Bank(bank, off) => {
                let b = e.bank32(&g, bank, off)?;
                e.line(&format!("{g}{mop} {prod}, {a}, {b};"));
            }
        }
        let sum = e.temp(Ty::B64);
        let addend_q = match add {
            Src3::Reg(r) => Some(e.pair(r)),
            Src3::UReg(u) => Some(upair(e, u, &g)),
            Src3::Bank(bank, off) => Some(e.bank64(&g, bank, off)?),
            Src3::Imm(v) => {
                e.line(&format!("{g}add.u64 {sum}, {prod}, {v};"));
                None
            }
        };
        if let Some(ref q) = addend_q {
            if c_inv {
                let inv_q = e.temp(Ty::B64);
                e.line(&format!("{g}not.b64 {inv_q}, {q};"));
                e.line(&format!("{g}add.u64 {sum}, {prod}, {inv_q};"));
            } else if c_neg {
                e.line(&format!("{g}sub.u64 {sum}, {prod}, {q};"));
            } else {
                e.line(&format!("{g}add.u64 {sum}, {prod}, {q};"));
            }
        }
        let mut total = sum.clone();
        let mut cin_added = false;
        if let Some((p, not)) = cin
            && !(p >= 7 && not)
        {
            let c = e.carry_in(p, not)?;
            let c64 = e.temp(Ty::B64);
            e.line(&format!("{g}cvt.u64.u32 {c64}, {c};"));
            let t = e.temp(Ty::B64);
            e.line(&format!("{g}add.u64 {t}, {total}, {c64};"));
            total = t;
            cin_added = true;
        }
        e.put_pair(rd, &total, &g);
        if pu != 7 {
            let Some(pd) = e.pred(pu) else {
                return Err("a carry-out to PT".into());
            };
            // The sum of non-negative 64-bit addends wrapped, in the first or the second add.
            let c1 = e.temp(Ty::Pred);
            if c_neg && let Some(ref q) = addend_q {
                e.line(&format!("{g}setp.ge.u64 {c1}, {prod}, {q};"));
            } else {
                e.line(&format!("{g}setp.lt.u64 {c1}, {sum}, {prod};"));
            }
            if cin_added {
                let c2 = e.temp(Ty::Pred);
                let c3 = e.temp(Ty::Pred);
                e.line(&format!("{g}setp.lt.u64 {c2}, {total}, {sum};"));
                e.line(&format!("{g}or.pred {c3}, {c1}, {c2};"));
                e.line(&format!("{g}mov.pred {pd}, {c3};"));
            } else {
                e.line(&format!("{g}mov.pred {pd}, {c1};"));
            }
        }
        return Ok(());
    }

    let a = e.val32(ra, ra_neg, false, &g);
    let b = match f2 {
        Src2::Reg(r) => e.src(r),
        Src2::UReg(u) => e.usrc(u),
        Src2::Imm(v) => hex(v),
        Src2::Bank(bank, off) => e.bank32(&g, bank, off)?,
    };
    let prod = e.temp(Ty::B32);
    let mop = if signed { "mul.lo.s32" } else { "mul.lo.u32" };
    e.line(&format!("{g}{mop} {prod}, {a}, {b};"));
    let c_raw = match add {
        Src3::Reg(r) => e.src(r),
        Src3::UReg(u) => e.usrc(u),
        Src3::Imm(v) => hex(v),
        Src3::Bank(bank, off) => e.bank32(&g, bank, off)?,
    };
    let c = e.val32_of(&c_raw, c_neg, c_inv, &g);
    let addop = if signed { "add.s32" } else { "add.u32" };
    let mut sum = e.temp(Ty::B32);
    e.line(&format!("{g}{addop} {sum}, {prod}, {c};"));
    if let Some((p, not)) = cin
        && !(p >= 7 && not)
    {
        let ci = e.carry_in(p, not)?;
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}add.u32 {t}, {sum}, {ci};"));
        sum = t;
    }
    if pu != 7 {
        // The 32-bit carry is the carry of (low product) + addend.
        let Some(pd) = e.pred(pu) else {
            return Err("a carry-out to PT".into());
        };
        let qa = e.temp(Ty::B64);
        let qb = e.temp(Ty::B64);
        let qc = e.temp(Ty::B64);
        let q = e.temp(Ty::B64);
        let hi = e.temp(Ty::B64);
        e.line(&format!("{g}cvt.u64.u32 {qa}, {a};"));
        e.line(&format!("{g}cvt.u64.u32 {qb}, {b};"));
        e.line(&format!("{g}cvt.u64.u32 {qc}, {c};"));
        e.line(&format!("{g}mul.lo.u64 {q}, {qa}, {qb};"));
        e.line(&format!("{g}add.u64 {q}, {q}, {qc};"));
        e.line(&format!("{g}shr.u64 {hi}, {q}, 32;"));
        e.line(&format!("{g}setp.ne.u64 {pd}, {hi}, 0;"));
    }
    if let Some(dst) = e.dst(rd) {
        e.line(&format!("{g}mov.b32 {dst}, {sum};"));
    }
    Ok(())
}

/// IADD3: `Rd = Ra + b + c` (+ the carry-ins of `Pp` and `Pq` on `.X`). The carry out is `Pu`
/// (and `Pv` when present) from the 64-bit unsigned sum of the three 32-bit addends (with
/// `@negate` as `(~x) + 1` in 64-bit so `-0` produces carry 1, and `@invert` as `~x`).
fn iadd3(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let xf = d.name.contains("_x_");
    let shape = d.name.rsplit("__").next().unwrap_or("");
    let rd = s(d, "Rd", 255);
    let ra = s(d, "Ra", 255);
    let ra_neg = s(d, "Ra@negate", 0) != 0;
    let ra_inv = s(d, "Ra@invert", 0) != 0;
    let (b, c, rb_neg, rb_inv) = match shape {
        "RRR_RRR" => (
            e.src(s(d, "Rb", 255)),
            e.src(s(d, "Rc", 255)),
            s(d, "Rb@negate", 0) != 0,
            s(d, "Rb@invert", 0) != 0,
        ),
        // The mixed shape: the middle operand is a uniform register (iadd3__RUR_RUR).
        "RUR_RUR" => (
            e.usrc(s(d, "URb", 63)),
            e.src(s(d, "Rc", 255)),
            s(d, "URb@negate", 0) != 0,
            s(d, "URb@invert", 0) != 0,
        ),
        "RCR_RCR" => (
            e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?,
            e.src(s(d, "Rc", 255)),
            s(d, "Sb@negate", 0) != 0,
            s(d, "Sb@invert", 0) != 0,
        ),
        "RsIR_RIR" | "RIR_RIR" => (hex(s(d, "Sb", 0)), e.src(s(d, "Rc", 255)), false, false),
        _ => return Err(format!("the operand shape {shape} of {}", d.name)),
    };
    let c_neg = s(d, "Rc@negate", 0) != 0;
    let c_inv = s(d, "Rc@invert", 0) != 0;
    let cout = s(d, "Pu", 7);
    let cout2 = s(d, "Pv", 7);
    let cin1 = if xf {
        Some((s(d, "Pp", 7), s(d, "Pp@not", 0) != 0))
    } else {
        None
    };
    let cin2 = if xf && has(d, "Pq") {
        Some((s(d, "Pq", 7), s(d, "Pq@not", 0) != 0))
    } else {
        None
    };

    let simple = !ra_neg && !ra_inv && !rb_neg && !rb_inv && !c_neg && !c_inv && cout == 7 && cout2 == 7 && !xf;
    if simple {
        if let Some(dst) = e.dst(rd) {
            let t = e.temp(Ty::B32);
            e.line(&format!("{g}add.u32 {t}, {}, {b};", e.src(ra)));
            e.line(&format!("{g}add.u32 {dst}, {t}, {c};"));
        }
        return Ok(());
    }

    let qa = add_operand64(e, &e.src(ra), ra_neg, ra_inv, &g);
    let qb = add_operand64(e, &b, rb_neg, rb_inv, &g);
    let qc = add_operand64(e, &c, c_neg, c_inv, &g);
    let t = e.temp(Ty::B64);
    let mut sum = e.temp(Ty::B64);
    e.line(&format!("{g}add.u64 {t}, {qa}, {qb};"));
    e.line(&format!("{g}add.u64 {sum}, {t}, {qc};"));
    for cin in [cin1, cin2].into_iter().flatten() {
        let (p, not) = cin;
        if p >= 7 && not {
            continue;
        }
        let ci = e.carry_in(p, not)?;
        let ci64 = e.temp(Ty::B64);
        e.line(&format!("{g}cvt.u64.u32 {ci64}, {ci};"));
        let t2 = e.temp(Ty::B64);
        e.line(&format!("{g}add.u64 {t2}, {sum}, {ci64};"));
        sum = t2;
    }
    if let Some(dst) = e.dst(rd) {
        e.line(&format!("{g}cvt.u32.u64 {dst}, {sum};"));
    }
    if cout != 7 || cout2 != 7 {
        let hi = e.temp(Ty::B64);
        e.line(&format!("{g}shr.u64 {hi}, {sum}, 32;"));
        if cout != 7 && cout2 != 7 {
            let Some(pd) = e.pred(cout) else {
                return Err("a carry-out to PT".into());
            };
            let Some(pd2) = e.pred(cout2) else {
                return Err("a carry-out to PT".into());
            };
            let c1 = e.temp(Ty::Pred);
            let c2 = e.temp(Ty::Pred);
            e.line(&format!("{g}setp.ne.u64 {c1}, {hi}, 0;"));
            e.line(&format!("{g}setp.ge.u64 {c2}, {hi}, 2;"));
            e.line(&format!("{g}mov.pred {pd}, {c1};"));
            e.line(&format!("{g}mov.pred {pd2}, {c2};"));
        } else if cout != 7 {
            let Some(pd) = e.pred(cout) else {
                return Err("a carry-out to PT".into());
            };
            e.line(&format!("{g}setp.ne.u64 {pd}, {hi}, 0;"));
        } else {
            let Some(pd2) = e.pred(cout2) else {
                return Err("a carry-out to PT".into());
            };
            e.line(&format!("{g}setp.ge.u64 {pd2}, {hi}, 2;"));
        }
    }
    Ok(())
}

/// LEA: the address arithmetic. `LEA.LO Rd, Ra, b, scale` is the low word of `(Ra << scale) + b`;
/// `LEA.HI Rd, Ra, b, Rc, scale` is `((Rc << scale) | (Ra >> (32 - scale))) + b` — the high word
/// of the 64-bit pair `(Rc:Ra)` shifted left by `scale`, plus `b`. `.SX32` sign-extends Ra before
/// that shift (`(i32)Ra >> (32 - scale)`). The carry out `Pu` is the carry of the word the
/// instruction computes, and `.X` takes the carry in of `Pp`.
fn lea(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let shape = d.name.rsplit("__").next().unwrap_or("");
    let rd = s(d, "Rd", 255);
    let scale = s(d, "scaleU5", 0);
    let hi = s(d, "hilo", 0) == 1;
    let sx32 = s(d, "sx32", 0) == 1;
    let xf = d.name.contains("_x_");
    let ra = s(d, "Ra", 255);
    let ra_neg = s(d, "Ra@negate", 0) != 0;
    let ra_inv = s(d, "Ra@invert", 0) != 0;
    let (b, b_neg, b_inv, rc, sc_imm) = match shape {
        "RRR_RRR" => (
            e.src(s(d, "Rb", 255)),
            s(d, "Rb@negate", 0) != 0,
            s(d, "Rb@invert", 0) != 0,
            if has(d, "Rc") { s(d, "Rc", 255) } else { 255 },
            None,
        ),
        "RCR_RCR" => (
            e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?,
            s(d, "Sb@negate", 0) != 0,
            s(d, "Sb@invert", 0) != 0,
            if has(d, "Rc") { s(d, "Rc", 255) } else { 255 },
            None,
        ),
        "RuIR_RIR" => (
            hex(s(d, "Sb", 0)),
            false,
            false,
            if has(d, "Rc") { s(d, "Rc", 255) } else { 255 },
            None,
        ),
        "RRuI_RRI" => (
            e.src(s(d, "Rb", 255)),
            s(d, "Rb@negate", 0) != 0,
            s(d, "Rb@invert", 0) != 0,
            255,
            Some(s(d, "Sc", 0)),
        ),
        "RUR_RUR" => (
            e.usrc(s(d, "URb", 63)),
            s(d, "URb@negate", 0) != 0,
            s(d, "URb@invert", 0) != 0,
            if has(d, "Rc") { s(d, "Rc", 255) } else { 255 },
            None,
        ),
        _ => return Err(format!("the operand shape {shape} of {}", d.name)),
    };
    if scale >= 32 {
        return Err(format!("a LEA with scale {scale}"));
    }

    // The word of (Rc:Ra)<<scale (or sx(Ra)<<scale) that the instruction computes.
    let part = e.temp(Ty::B32);
    let part_neg;
    if hi {
        part_neg = false;
        if scale == 0 {
            if sx32 {
                let a = e.val32(ra, ra_neg, ra_inv, &g);
                e.line(&format!("{g}shr.s32 {part}, {a}, 31;"));
            } else if let Some(sc) = sc_imm {
                e.line(&format!("{g}mov.b32 {part}, {};", hex(sc)));
            } else if rc < 255 {
                e.line(&format!("{g}mov.b32 {part}, {};", e.src(rc)));
            } else {
                e.line(&format!("{g}mov.b32 {part}, 0;"));
            }
        } else if sx32 {
            let a = e.val32(ra, ra_neg, ra_inv, &g);
            e.line(&format!("{g}shr.s32 {part}, {a}, {};", 32 - scale));
        } else {
            let a = e.val32(ra, ra_neg, ra_inv, &g);
            if let Some(sc) = sc_imm {
                let lo_p = e.temp(Ty::B32);
                e.line(&format!("{g}shr.u32 {lo_p}, {a}, {};", 32 - scale));
                e.line(&format!("{g}or.b32 {part}, {lo_p}, {};", hex(sc.wrapping_shl(scale))));
            } else if rc < 255 {
                let lo_p = e.temp(Ty::B32);
                let hi_p = e.temp(Ty::B32);
                e.line(&format!("{g}shr.u32 {lo_p}, {a}, {};", 32 - scale));
                e.line(&format!("{g}shl.b32 {hi_p}, {}, {scale};", e.src(rc)));
                e.line(&format!("{g}or.b32 {part}, {hi_p}, {lo_p};"));
            } else {
                e.line(&format!("{g}shr.u32 {part}, {a}, {};", 32 - scale));
            }
        }
    } else {
        part_neg = ra_neg;
        let a = e.val32(ra, false, ra_inv, &g);
        if scale == 0 {
            e.line(&format!("{g}mov.b32 {part}, {a};"));
        } else {
            e.line(&format!("{g}shl.b32 {part}, {a}, {scale};"));
        }
    }

    let pu = s(d, "Pu", 7);
    if pu != 7 {
        let Some(pd) = e.pred(pu) else {
            return Err("a carry-out to PT".into());
        };
        // Compute the 64-bit sum (including carry-in) BEFORE writing Rd so Rd==Rb/Rc never
        // clobbers a source operand needed for the carry-out.
        let qa = add_operand64(e, &part, part_neg, false, &g);
        let qb = add_operand64(e, &b, b_neg, b_inv, &g);
        let mut q = e.temp(Ty::B64);
        e.line(&format!("{g}add.u64 {q}, {qa}, {qb};"));
        if xf {
            let (p, not) = (s(d, "Pp", 7), s(d, "Pp@not", 0) != 0);
            if !(p >= 7 && not) {
                let ci = e.carry_in(p, not)?;
                let ci64 = e.temp(Ty::B64);
                e.line(&format!("{g}cvt.u64.u32 {ci64}, {ci};"));
                let q2 = e.temp(Ty::B64);
                e.line(&format!("{g}add.u64 {q2}, {q}, {ci64};"));
                q = q2;
            }
        }
        if let Some(dst) = e.dst(rd) {
            e.line(&format!("{g}cvt.u32.u64 {dst}, {q};"));
        }
        let h = e.temp(Ty::B64);
        e.line(&format!("{g}shr.u64 {h}, {q}, 32;"));
        e.line(&format!("{g}setp.ne.u64 {pd}, {h}, 0;"));
        return Ok(());
    }

    let pv = e.val32_of(&part, part_neg, false, &g);
    let bv = e.val32_of(&b, b_neg, b_inv, &g);
    let mut sum = e.temp(Ty::B32);
    e.line(&format!("{g}add.u32 {sum}, {pv}, {bv};"));
    if xf {
        let (p, not) = (s(d, "Pp", 7), s(d, "Pp@not", 0) != 0);
        if !(p >= 7 && not) {
            let ci = e.carry_in(p, not)?;
            let t2 = e.temp(Ty::B32);
            e.line(&format!("{g}add.u32 {t2}, {sum}, {ci};"));
            sum = t2;
        }
    }
    if let Some(dst) = e.dst(rd) {
        e.line(&format!("{g}mov.b32 {dst}, {sum};"));
    }
    Ok(())
}

/// SHF/USHF: the funnel shift. The printed operands are `Rd, Ra, amount, Rc` with `Ra` the LOW
/// word of the 64-bit value and `Rc` the high one. block_sum's `SHF.R.U32.HI R13, RZ, R5, R14`
/// with `R5 = 32 - R10` is `R14 >> R5`, the high word of `(R13:R14) << R10` completed at the next
/// instruction; mathk's `SHF.R.S32.HI R3, RZ, 0x1f, R0` is `R0 >> 31` arithmetic, so the sign
/// comes from bit 63, R0's own sign. A 32-bit form (S32/U32) clamps the shift amount to 32; a
/// 64-bit form (S64/U64) clamps to 64. `.HI` takes bits 63:32 of the shifted value.
fn shf(e: &mut Emitter, d: &Decoded, uniform: bool) -> Result<(), String> {
    let g = if uniform {
        e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0))
    } else {
        e.guard(d)
    };
    if s(d, "cw", 0) != 0 {
        return Err("a wrapping funnel shift".into());
    }
    if has(d, "Sb_offset") || has(d, "Sc_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let rd = s(d, if uniform { "URd" } else { "Rd" }, if uniform { 63 } else { 255 });
    let dst = if uniform {
        if rd >= 63 { None } else { Some(format!("%ur{rd}")) }
    } else {
        e.dst(rd)
    };
    let Some(dst) = dst else { return Ok(()) };

    let lo_r = s(d, if uniform { "URa" } else { "Ra" }, if uniform { 63 } else { 255 });
    let lo = if uniform { e.usrc(lo_r) } else { e.src(lo_r) };
    let hi = if has(d, "Sc_bank") {
        e.bank32(&g, s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4)?
    } else if has(d, "Sc") {
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}mov.b32 {t}, {};", hex(s(d, "Sc", 0))));
        t
    } else if has(d, "URc") {
        e.usrc(s(d, "URc", 63))
    } else if has(d, "Rc") {
        e.src(s(d, "Rc", 255))
    } else {
        return Err(format!("the high operand of {}", d.name));
    };

    enum ShiftAmt {
        Dyn(String),
        Imm(u32),
    }
    let amount = if has(d, "Sb_bank") {
        ShiftAmt::Dyn(e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?)
    } else if has(d, "URb") {
        let r = s(d, "URb", 63);
        if r >= 63 {
            ShiftAmt::Imm(0)
        } else {
            ShiftAmt::Dyn(e.usrc(r))
        }
    } else if has(d, "Rb") {
        let r = s(d, "Rb", 255);
        if r >= 255 {
            ShiftAmt::Imm(0)
        } else {
            ShiftAmt::Dyn(e.src(r))
        }
    } else if has(d, "Sb") {
        ShiftAmt::Imm(s(d, "Sb", 0))
    } else {
        return Err(format!("the shift amount of {}", d.name));
    };

    let dir_r = s(d, "dir", 1) == 1;
    let fmt = s(d, "fmt", 3);
    let signed = fmt == 0 || fmt == 2;
    let width: u32 = if fmt < 2 { 64 } else { 32 };
    let hi_out = s(d, "hilo", 0) == 1;
    let value = e.temp(Ty::B64);
    {
        let qlo = e.temp(Ty::B64);
        let qhi = e.temp(Ty::B64);
        e.line(&format!("{g}cvt.u64.u32 {qlo}, {lo};"));
        e.line(&format!("{g}cvt.u64.u32 {qhi}, {hi};"));
        e.line(&format!("{g}shl.b64 {qhi}, {qhi}, 32;"));
        e.line(&format!("{g}or.b64 {value}, {qhi}, {qlo};"));
    }

    match amount {
        ShiftAmt::Dyn(amt) if width == 32 => {
            // 32-bit clamp mode (S32/U32): clamp the amount to 32. Because `value` is 64-bit,
            // shifting by 0..=32 is well-defined and produces the exact clamped result for all
            // four combinations of direction (L/R) and output half (LO/HI), signed or unsigned.
            let clamped = e.temp(Ty::B32);
            e.line(&format!("{g}min.u32 {clamped}, {amt}, 32;"));
            let t = e.temp(Ty::B64);
            if dir_r {
                let op = if signed { "shr.s64" } else { "shr.u64" };
                e.line(&format!("{g}{op} {t}, {value}, {clamped};"));
            } else {
                e.line(&format!("{g}shl.b64 {t}, {value}, {clamped};"));
            }
            if hi_out {
                let h = e.temp(Ty::B64);
                e.line(&format!("{g}shr.u64 {h}, {t}, 32;"));
                e.line(&format!("{g}cvt.u32.u64 {dst}, {h};"));
            } else {
                e.line(&format!("{g}cvt.u32.u64 {dst}, {t};"));
            }
        }
        ShiftAmt::Dyn(amt) => {
            // 64-bit clamp mode (S64/U64): clamp the amount to 64.
            let full = e.temp(Ty::Pred);
            let masked = e.temp(Ty::B32);
            e.line(&format!("{g}setp.ge.u32 {full}, {amt}, 64;"));
            e.line(&format!("{g}and.b32 {masked}, {amt}, 63;"));
            let t = e.temp(Ty::B64);
            if dir_r {
                let op = if signed { "shr.s64" } else { "shr.u64" };
                e.line(&format!("{g}{op} {t}, {value}, {masked};"));
            } else {
                e.line(&format!("{g}shl.b64 {t}, {value}, {masked};"));
            }
            let out = e.temp(Ty::B32);
            if hi_out {
                let h = e.temp(Ty::B64);
                e.line(&format!("{g}shr.u64 {h}, {t}, 32;"));
                e.line(&format!("{g}cvt.u32.u64 {out}, {h};"));
            } else {
                e.line(&format!("{g}cvt.u32.u64 {out}, {t};"));
            }
            let fill = e.temp(Ty::B32);
            if dir_r && signed && hi != "0" {
                e.line(&format!("{g}shr.s32 {fill}, {hi}, 31;"));
            } else {
                e.line(&format!("{g}mov.u32 {fill}, 0;"));
            }
            e.line(&format!("{g}selp.b32 {dst}, {fill}, {out}, {full};"));
        }
        ShiftAmt::Imm(a) => {
            if a >= 64 {
                return Err(format!("a funnel shift by {a}"));
            }
            let eff = if width == 32 { a.min(32) } else { a };
            let out = e.temp(Ty::B32);
            let t = e.temp(Ty::B64);
            if dir_r {
                let op = if signed { "shr.s64" } else { "shr.u64" };
                e.line(&format!("{g}{op} {t}, {value}, {eff};"));
            } else {
                e.line(&format!("{g}shl.b64 {t}, {value}, {eff};"));
            }
            if hi_out {
                let h = e.temp(Ty::B64);
                e.line(&format!("{g}shr.u64 {h}, {t}, 32;"));
                e.line(&format!("{g}cvt.u32.u64 {out}, {h};"));
            } else {
                e.line(&format!("{g}cvt.u32.u64 {out}, {t};"));
            }
            e.line(&format!("{g}mov.b32 {dst}, {out};"));
        }
    }
    Ok(())
}

/// LOP3: PTX's `lop3.b32` takes the same truth table and operand order, so the LUT passes
/// through. Writes `Rd` (when not RZ) and, when `Pu` is not PT, also writes `Pu` as
/// `(result != 0) pop Pp` (POR/PAND) — warp_sum's `LOP3.LUT RZ, R9, 0x1f, RZ, 0xc0, !PT`
/// writing `P0` is `(R9 & 0x1f) != 0`.
fn lop3(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let pu = s(d, "Pu", 7);
    let pp = s(d, "Pp", 7);
    let pp_not = s(d, "Pp@not", 0) != 0;
    let pop = s(d, "pop", 0);
    let lut = s(d, "imm8", 0);
    let a = e.src(s(d, "Ra", 255));
    let b = if has(d, "Sb_bank") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else if has(d, "URb") {
        e.usrc(s(d, "URb", 63))
    } else if has(d, "Sb") {
        let t = e.temp(Ty::B32);
        e.line(&format!("mov.b32 {t}, {};", hex(s(d, "Sb", 0))));
        t
    } else {
        e.src(s(d, "Rb", 255))
    };
    let c = e.src(s(d, "Rc", 255));
    let res = e.temp(Ty::B32);
    e.line(&format!("{g}lop3.b32 {res}, {a}, {b}, {c}, {};", hex(lut)));
    if let Some(dst) = e.dst(rd) {
        e.line(&format!("{g}mov.b32 {dst}, {res};"));
    }
    if pu != 7 {
        let Some(pd) = e.pred(pu) else {
            return Err("a predicate write to PT".into());
        };
        let nz = e.temp(Ty::Pred);
        e.line(&format!("{g}setp.ne.s32 {nz}, {res}, 0;"));
        let input = e.pred(pp);
        match (input, pp_not, pop) {
            (None, false, 0) => e.line(&format!("{g}mov.pred {pd}, {nz};")),
            (None, false, 1) => e.line(&format!("{g}mov.pred {pd}, {nz};")),
            (None, true, 0) => e.line(&format!("{g}mov.pred {pd}, {nz};")),
            (None, true, 1) => e.line(&format!("{g}setp.eq.u32 {pd}, 1, 0;")),
            (Some(p), _, 0) => {
                let p = if pp_not {
                    let t = e.temp(Ty::Pred);
                    e.line(&format!("not.pred {t}, {p};"));
                    t
                } else {
                    p
                };
                e.line(&format!("{g}or.pred {pd}, {nz}, {p};"));
            }
            (Some(p), _, 1) => {
                let p = if pp_not {
                    let t = e.temp(Ty::Pred);
                    e.line(&format!("not.pred {t}, {p};"));
                    t
                } else {
                    p
                };
                e.line(&format!("{g}and.pred {pd}, {nz}, {p};"));
            }
            (_, _, p) => return Err(format!("a predicate combine mode {p}")),
        }
    }
    Ok(())
}

/// SEL: `Rd = Pp ? Ra : b`, with `Pp`'s inversion applied.
fn sel(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let ra = e.src(s(d, "Ra", 255));
    let b = if has(d, "Sb_bank") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else if has(d, "URb") {
        e.usrc(s(d, "URb", 63))
    } else if has(d, "Sb") {
        hex(s(d, "Sb", 0))
    } else {
        e.src(s(d, "Rb", 255))
    };
    let pp = s(d, "Pp", 7);
    let not = s(d, "Pp@not", 0) != 0;
    let Some(dst) = e.dst(rd) else { return Ok(()) };
    match e.pred(pp) {
        None => {
            let v = if not { b } else { ra };
            e.line(&format!("{g}mov.b32 {dst}, {v};"));
        }
        Some(p) => {
            if not {
                e.line(&format!("{g}selp.b32 {dst}, {b}, {ra}, {p};"));
            } else {
                e.line(&format!("{g}selp.b32 {dst}, {ra}, {b}, {p};"));
            }
        }
    }
    Ok(())
}

/// The PTX comparator of an integer ISETP code (ICmpAll: F/LT/EQ/LE/GT/NE/GE/T, with the
/// unsigned names LO/LS/HI/HS on the same values).
fn icmp_suffix(code: u32, unsigned: bool) -> Result<&'static str, String> {
    Ok(match (code, unsigned) {
        (1, false) => ".lt",
        (2, _) => ".eq",
        (3, false) => ".le",
        (4, false) => ".gt",
        (5, _) => ".ne",
        (6, false) => ".ge",
        (1, true) => ".lo",
        (3, true) => ".ls",
        (4, true) => ".hi",
        (6, true) => ".hs",
        _ => return Err(format!("an integer comparator {code}")),
    })
}

/// ISETP: `Pu = (Ra cmp b) bop Pp`; `fmt` chooses the signed or unsigned comparison. When `.EX`
/// (`ex != 0`), extends a 64-bit comparison using carry-in `Pr` (with `Pr@not`) from the low-word
/// comparison.
fn isetp(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let pu = e.pred(s(d, "Pu", 7));
    let pv = e.pred(s(d, "Pv", 7));
    if pu.is_none() && pv.is_none() {
        return Ok(());
    }
    let unsigned = s(d, "fmt", 0) == 0;
    let ty = if unsigned { ".u32" } else { ".s32" };
    let a = e.src(s(d, "Ra", 255));
    let b = if has(d, "URb") {
        // The mixed form (isetp__RUR_RUR): the second operand is a uniform register
        // (block_sum's loop bound: P1 = (RZ != UR4), UR4 = blockDim.x >> 1).
        e.usrc(s(d, "URb", 63))
    } else if has(d, "Rb") && !has(d, "Sb") {
        e.src(s(d, "Rb", 255))
    } else if has(d, "Sb_bank") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else {
        hex(s(d, "Sb", 0))
    };
    let ex = s(d, "ex", 0) != 0;
    let t = if ex {
        let pr = s(d, "Pr", 7);
        let pr_not = s(d, "Pr@not", 0) != 0;
        let carry_in = match e.pred(pr) {
            None => {
                let c = e.temp(Ty::Pred);
                let v = if pr_not { 0 } else { 1 };
                e.line(&format!("{g}setp.eq.u32 {c}, {v}, 1;"));
                c
            }
            Some(p) => {
                if pr_not {
                    let c = e.temp(Ty::Pred);
                    e.line(&format!("{g}not.pred {c}, {p};"));
                    c
                } else {
                    p
                }
            }
        };
        let icmp = s(d, "icmp", 0);
        match icmp {
            // EQ: (a == b) && carry_in
            2 => {
                let eq = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp.eq{ty} {eq}, {a}, {b};"));
                e.line(&format!("{g}and.pred {res}, {eq}, {carry_in};"));
                res
            }
            // NE: (a != b) || carry_in
            5 => {
                let ne = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp.ne{ty} {ne}, {a}, {b};"));
                e.line(&format!("{g}or.pred {res}, {ne}, {carry_in};"));
                res
            }
            // LT / LE (unsigned LO / LS): (a < b) || ((a == b) && carry_in)
            1 | 3 => {
                let lt_op = if unsigned { ".lo" } else { ".lt" };
                let lt = e.temp(Ty::Pred);
                let eq = e.temp(Ty::Pred);
                let andp = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp{lt_op}{ty} {lt}, {a}, {b};"));
                e.line(&format!("{g}setp.eq{ty} {eq}, {a}, {b};"));
                e.line(&format!("{g}and.pred {andp}, {eq}, {carry_in};"));
                e.line(&format!("{g}or.pred {res}, {lt}, {andp};"));
                res
            }
            // GT / GE (unsigned HI / HS): (a > b) || ((a == b) && carry_in)
            4 | 6 => {
                let gt_op = if unsigned { ".hi" } else { ".gt" };
                let gt = e.temp(Ty::Pred);
                let eq = e.temp(Ty::Pred);
                let andp = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp{gt_op}{ty} {gt}, {a}, {b};"));
                e.line(&format!("{g}setp.eq{ty} {eq}, {a}, {b};"));
                e.line(&format!("{g}and.pred {andp}, {eq}, {carry_in};"));
                e.line(&format!("{g}or.pred {res}, {gt}, {andp};"));
                res
            }
            code => return Err(format!("an integer comparator {code}")),
        }
    } else {
        let cmp = icmp_suffix(s(d, "icmp", 0), unsigned)?;
        let t = e.temp(Ty::Pred);
        e.line(&format!("{g}setp{cmp}{ty} {t}, {a}, {b};"));
        t
    };
    match (pu, pv) {
        (Some(pd), None) => e.combine(t, pd, d, &g),
        (None, Some(pdv)) => {
            let nt = e.temp(Ty::Pred);
            e.line(&format!("{g}not.pred {nt}, {t};"));
            e.combine(nt, pdv, d, &g)
        }
        (Some(pd), Some(pdv)) => {
            let nt = e.temp(Ty::Pred);
            e.line(&format!("{g}not.pred {nt}, {t};"));
            let t1 = e.temp(Ty::Pred);
            let t2 = e.temp(Ty::Pred);
            e.combine(t, t1.clone(), d, &g)?;
            e.combine(nt, t2.clone(), d, &g)?;
            e.line(&format!("{g}mov.pred {pd}, {t1};"));
            e.line(&format!("{g}mov.pred {pdv}, {t2};"));
            Ok(())
        }
        (None, None) => Ok(()),
    }
}

/// The FTX comparators of FSETP/DSETP (FCMP/DSETP_FCMP: MIN, LT .. MAX).
fn fcmp_suffix(code: u32) -> Result<&'static str, String> {
    Ok(match code {
        1 => ".lt",
        2 => ".eq",
        3 => ".le",
        4 => ".gt",
        5 => ".ne",
        6 => ".ge",
        7 => ".num",
        8 => ".nan",
        9 => ".ltu",
        10 => ".equ",
        11 => ".leu",
        12 => ".gtu",
        13 => ".neu",
        14 => ".geu",
        _ => return Err(format!("a float comparator {code}")),
    })
}

/// FSETP/DSETP: the float comparison, `Pu = (Ra cmp b) bop Pp`.
fn fsetp(e: &mut Emitter, d: &Decoded, dbl: bool) -> Result<(), String> {
    let g = e.guard(d);
    let Some(pd) = e.pred(s(d, "Pu", 7)) else {
        return Ok(());
    };
    let width: u32 = if dbl { 64 } else { 32 };
    let code = if dbl { s(d, "test", 0) } else { s(d, "fcomp", 0) };
    let cmp = fcmp_suffix(code)?;
    let f = ftz(d)?;
    let a = e.fsrc(
        s(d, "Ra", 255),
        s(d, "Ra@absolute", 0) != 0,
        s(d, "Ra@negate", 0) != 0,
        width,
        &g,
    )?;
    if has(d, "Sb_offset") || has(d, "Sc_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let b = if has(d, "Rb") {
        // The register form of FSETP (fsetp__RRR_RRR).
        e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "URb") {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "Rc") && !has(d, "Sb") && !has(d, "Sc") {
        // The register form of DSETP (dsetp__RRR_RR): the second operand is Rc (a pair).
        e.fsrc(
            s(d, "Rc", 255),
            s(d, "Rc@absolute", 0) != 0,
            s(d, "Rc@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "URc") {
        e.ufsrc(
            s(d, "URc", 63),
            s(d, "URc@absolute", 0) != 0,
            s(d, "URc@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "Sb_bank") {
        let bank = s(d, "Sb_bank", 0);
        let off = s(d, "Sb_addr", 0) * 4;
        let raw = if width == 64 {
            e.bank64(&g, bank, off)?
        } else {
            e.bank32(&g, bank, off)?
        };
        e.fsrc_of(&raw, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, width, &g)?
    } else if has(d, "Sb") && width == 32 {
        let bits = s(d, "Sb", 0);
        let bits = if s(d, "Sb@negate", 0) != 0 {
            bits ^ 0x8000_0000
        } else {
            bits
        };
        hexf32(bits)
    } else if has(d, "Sc") && width == 64 {
        let bits = s(d, "Sc", 0);
        let bits = if s(d, "Sc@negate", 0) != 0 {
            bits ^ 0x8000_0000
        } else {
            bits
        };
        hexf64(bits)
    } else {
        return Err(format!("the float comparison {} is not lifted", d.name));
    };
    let ty = if dbl { ".f64" } else { ".f32" };
    let t = e.temp(Ty::Pred);
    e.line(&format!("{g}setp{cmp}{f}{ty} {t}, {a}, {b};"));
    e.combine(t, pd, d, &g)
}

// ---- Float arithmetic ----

/// FFMA/FADD/FMUL and DFMA/DADD/DMUL in the operand shapes of the corpus, with the source
/// modifiers applied to temporaries and the rounding and ftz of the instruction carried over.
fn f_arith(e: &mut Emitter, d: &Decoded, width: u32) -> Result<(), String> {
    let g = e.guard(d);
    let name = d.name;
    let shape = name.rsplit("__").next().unwrap_or("");
    let rd = s(d, "Rd", 255);
    let rnd = rnd1(s(d, "rnd", 0))?;
    let f = ftz(d)?;
    let sat = if s(d, "sat", 0) != 0 { ".sat" } else { "" };
    let ty = if width == 64 { ".f64" } else { ".f32" };
    let ra_abs = s(d, "Ra@absolute", 0) != 0;
    let ra_neg = s(d, "Ra@negate", 0) != 0;
    let rb_abs = s(d, "Rb@absolute", 0) != 0;
    let rb_neg = s(d, "Rb@negate", 0) != 0;
    let rc_abs = s(d, "Rc@absolute", 0) != 0;
    let rc_neg = s(d, "Rc@negate", 0) != 0;
    let a = e.fsrc(s(d, "Ra", 255), ra_abs, ra_neg, width, &g)?;
    let bank_f = |e: &mut Emitter, d: &Decoded| -> Result<String, String> {
        let bank = s(d, "Sb_bank", 0);
        let off = s(d, "Sb_addr", 0) * 4;
        if width == 64 {
            let q = e.bank64(&g, bank, off)?;
            e.fsrc_of(&q, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, width, &g)
        } else {
            let t = e.bank32(&g, bank, off)?;
            e.fsrc_of(&t, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, width, &g)
        }
    };
    let imm32 = |d: &Decoded, field: &str| -> String {
        let bits = s(d, field, 0);
        let bits = if s(d, &format!("{field}@negate"), 0) != 0 {
            bits ^ 0x8000_0000
        } else {
            bits
        };
        hexf32(bits)
    };
    let imm64 = |d: &Decoded, field: &str| -> String {
        let bits = s(d, field, 0);
        let bits = if s(d, &format!("{field}@negate"), 0) != 0 {
            bits ^ 0x8000_0000
        } else {
            bits
        };
        hexf64(bits)
    };
    let rb =
        |e: &mut Emitter, d: &Decoded| -> Result<String, String> { e.fsrc(s(d, "Rb", 255), rb_abs, rb_neg, width, &g) };
    let rc =
        |e: &mut Emitter, d: &Decoded| -> Result<String, String> { e.fsrc(s(d, "Rc", 255), rc_abs, rc_neg, width, &g) };
    let urb = |e: &mut Emitter, d: &Decoded| -> Result<String, String> {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            width,
            &g,
        )
    };
    let urc = |e: &mut Emitter, d: &Decoded| -> Result<String, String> {
        e.ufsrc(
            s(d, "URc", 63),
            s(d, "URc@absolute", 0) != 0,
            s(d, "URc@negate", 0) != 0,
            width,
            &g,
        )
    };
    let ins = match (width, shape) {
        // FFMA shapes.
        (32, "RCR_RCR") if name.starts_with("ffma") => {
            let b = bank_f(e, d)?;
            let c = rc(e, d)?;
            format!("fma{rnd}{f}{sat}.f32 {{r}}, {a}, {b}, {c};")
        }
        (32, "RRC_RRC") if name.starts_with("ffma") => {
            // The register-register-bank form: the bank value is the addend.
            let b = rb(e, d)?;
            let c = {
                let t = e.bank32(&g, s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4)?;
                e.fsrc_of(&t, s(d, "Sc@absolute", 0) != 0, s(d, "Sc@negate", 0) != 0, width, &g)?
            };
            format!("fma{rnd}{f}{sat}.f32 {{r}}, {a}, {b}, {c};")
        }
        (32, "RUR_RUR") if name.starts_with("ffma") => {
            let b = urb(e, d)?;
            let c = rc(e, d)?;
            format!("fma{rnd}{f}{sat}.f32 {{r}}, {a}, {b}, {c};")
        }
        (32, "RRU_RRU") if name.starts_with("ffma") => {
            let b = rb(e, d)?;
            let c = urc(e, d)?;
            format!("fma{rnd}{f}{sat}.f32 {{r}}, {a}, {b}, {c};")
        }
        (32, "RIR_RIR") => {
            let b = imm32(d, "Sb");
            let c = rc(e, d)?;
            format!("fma{rnd}{f}{sat}.f32 {{r}}, {a}, {b}, {c};")
        }
        (32, "RRI_RRI") => {
            let b = rb(e, d)?;
            let c = imm32(d, "Sc");
            format!("fma{rnd}{f}{sat}.f32 {{r}}, {a}, {b}, {c};")
        }
        (32, "RRR_RRR") if name.starts_with("ffma") => {
            let b = rb(e, d)?;
            let c = rc(e, d)?;
            format!("fma{rnd}{f}{sat}.f32 {{r}}, {a}, {b}, {c};")
        }
        // FADD shapes.
        (32, "RRR_RR") if name.starts_with("fadd") => {
            let c = rc(e, d)?;
            format!("add{rnd}{f}{sat}.f32 {{r}}, {a}, {c};")
        }
        (32, "RRU_RU") if name.starts_with("fadd") => {
            let c = urc(e, d)?;
            format!("add{rnd}{f}{sat}.f32 {{r}}, {a}, {c};")
        }
        (32, "RRI_RI") => {
            let c = imm32(d, "Sc");
            format!("add{rnd}{f}{sat}.f32 {{r}}, {a}, {c};")
        }
        // FMUL shapes.
        (32, "RRR_RR") => {
            let b = rb(e, d)?;
            format!("mul{rnd}{f}{sat}.f32 {{r}}, {a}, {b};")
        }
        (32, "RUR_RU") if name.starts_with("fmul") => {
            let b = urb(e, d)?;
            format!("mul{rnd}{f}{sat}.f32 {{r}}, {a}, {b};")
        }
        (32, "RIR_RI") => {
            let b = imm32(d, "Sb");
            format!("mul{rnd}{f}{sat}.f32 {{r}}, {a}, {b};")
        }
        (32, "RCR_RC") => {
            let b = bank_f(e, d)?;
            format!("mul{rnd}{f}{sat}.f32 {{r}}, {a}, {b};")
        }
        (32, "RRR_RRR") => {
            let b = rb(e, d)?;
            format!("mul{rnd}{f}{sat}.f32 {{r}}, {a}, {b};")
        }
        // DFMA shapes.
        (64, "RRR_RRR") if name.starts_with("dfma") => {
            let b = rb(e, d)?;
            let c = rc(e, d)?;
            format!("fma{rnd}{f}{sat}.f64 {{r}}, {a}, {b}, {c};")
        }
        (64, "RUR_RUR") if name.starts_with("dfma") => {
            let b = urb(e, d)?;
            let c = rc(e, d)?;
            format!("fma{rnd}{f}{sat}.f64 {{r}}, {a}, {b}, {c};")
        }
        (64, "RRU_RRU") if name.starts_with("dfma") => {
            let b = rb(e, d)?;
            let c = urc(e, d)?;
            format!("fma{rnd}{f}{sat}.f64 {{r}}, {a}, {b}, {c};")
        }
        (64, "RRsI_RRI") => {
            let b = rb(e, d)?;
            let c = imm64(d, "Sc");
            format!("fma{rnd}{f}{sat}.f64 {{r}}, {a}, {b}, {c};")
        }
        (64, "RCR_RCR") => {
            let b = bank_f(e, d)?;
            let c = rc(e, d)?;
            format!("fma{rnd}{f}{sat}.f64 {{r}}, {a}, {b}, {c};")
        }
        // FADD's register-bank form: the bank value is the second addend.
        (32, "RRC_RC") if name.starts_with("fadd") => {
            let c = {
                let t = e.bank32(&g, s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4)?;
                e.fsrc_of(&t, s(d, "Sc@absolute", 0) != 0, s(d, "Sc@negate", 0) != 0, width, &g)?
            };
            format!("add{rnd}{f}{sat}.f32 {{r}}, {a}, {c};")
        }
        // DADD.
        (64, "RRR_RR") if name.starts_with("dadd") => {
            let c = rc(e, d)?;
            format!("add{rnd}{f}{sat}.f64 {{r}}, {a}, {c};")
        }
        (64, "RRU_RU") if name.starts_with("dadd") => {
            let c = urc(e, d)?;
            format!("add{rnd}{f}{sat}.f64 {{r}}, {a}, {c};")
        }
        (64, "RRsI_RI") if name.starts_with("dadd") => {
            let c = imm64(d, "Sc");
            format!("add{rnd}{f}{sat}.f64 {{r}}, {a}, {c};")
        }
        (64, "RRC_RC") if name.starts_with("dadd") => {
            let c = {
                let q = e.bank64(&g, s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4)?;
                e.fsrc_of(&q, s(d, "Sc@absolute", 0) != 0, s(d, "Sc@negate", 0) != 0, width, &g)?
            };
            format!("add{rnd}{f}{sat}.f64 {{r}}, {a}, {c};")
        }
        // DMUL.
        (64, "RsIR_RI") => {
            let b = imm64(d, "Sb");
            format!("mul{rnd}{f}{sat}.f64 {{r}}, {a}, {b};")
        }
        (64, "RCR_RC") => {
            let b = bank_f(e, d)?;
            format!("mul{rnd}{f}{sat}.f64 {{r}}, {a}, {b};")
        }
        (64, "RUR_RU") if name.starts_with("dmul") => {
            let b = urb(e, d)?;
            format!("mul{rnd}{f}{sat}.f64 {{r}}, {a}, {b};")
        }
        (64, "RRR_RR") => {
            let b = rb(e, d)?;
            format!("mul{rnd}{f}{sat}.f64 {{r}}, {a}, {b};")
        }
        _ => return Err(format!("the operand shape {shape} of {name}")),
    };
    let r = e.temp(if width == 64 { Ty::F64 } else { Ty::F32 });
    let ins = ins.replace("{r}", &r);
    e.line(&format!("{g}{ins}"));
    e.put_float(rd, &r, width, &g);
    let _ = ty;
    Ok(())
}

// ---- Memory ----

/// Sign-extend `Ra_offset` according to its class's operand width and signedness:
/// - `ld__` / `st__`: SImm(32) on `sImmOffset`, UImm(32) on `uImmOffset`
/// - `ldc`: SImm(17)
/// - `ldg` / `stg` / `lds` / `sts` / `ldl` / `stl` / `red` / `atom`: UImm(24) on `uImmOffset` or
///   non-uniform `RaRZ`, SImm(24) on all other forms (`sImmOffset`, `uniform`, `RaNonRZ`).
fn ra_offset(d: &Decoded) -> i64 {
    let raw = s(d, "Ra_offset", 0);
    let n = d.name;
    if n.starts_with("ld__") || n.starts_with("st__") {
        if n.contains("uImmOffset") {
            raw as i64
        } else {
            (raw as i32) as i64
        }
    } else if n.starts_with("ldc") {
        (((raw as i32) << 15) >> 15) as i64
    } else if n.contains("uImmOffset") || (n.contains("__RaRZ") && !n.contains("uniform")) {
        raw as i64
    } else {
        (((raw as i32) << 8) >> 8) as i64
    }
}

/// The PTX type of a memory size field (LDSSIZE_DIST/SZ: U8=0, S8=1, U16=2, S16=3, 32=4, 64=5,
/// 128=6, and the `.U.` variants 8..14 in the same order).
fn mem_type(sz: u32) -> Result<(&'static str, u32), String> {
    Ok(match sz {
        0 | 8 => ("u8", 1),
        1 | 9 => ("s8", 1),
        2 | 10 => ("u16", 2),
        3 | 11 => ("s16", 2),
        4 | 12 => ("b32", 4),
        5 | 13 => ("b64", 8),
        6 | 14 => ("v4.b32", 16),
        _ => return Err(format!("a memory size {sz}")),
    })
}

/// LDG: an ordinary global load. The source's scope and cache hints are not carried; the
/// translator's plain family drops them and the Pascal anchors are plain `LDG.E`.
fn ldg(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let ra = s(d, "Ra", 255);
    let off = ra_offset(d);
    let (ty, size) = mem_type(s(d, "sz", 4))?;
    if s(d, "private", 0) != 0 {
        return Err("a generic (private) global load".into());
    }
    // The uniform-addressed forms (ldg_uniform__RaRZ / Ra32 / Ra64): the base is the uniform pair
    // at Ra_URb, plus the optional 32-bit (unsigned) or 64-bit Ra register offset.
    let q = if has(d, "Ra_URb") {
        let base = upair(e, s(d, "Ra_URb", 63), &g);
        if ra < 255 {
            let idx = if has(d, "input_reg_sz_64_dist") || d.name.ends_with("Ra64") {
                e.pair(ra)
            } else {
                let t = e.temp(Ty::B64);
                e.line(&format!("{g}cvt.u64.u32 {t}, {};", e.src(ra)));
                t
            };
            let sum = e.temp(Ty::B64);
            e.line(&format!("{g}add.u64 {sum}, {base}, {idx};"));
            sum
        } else {
            base
        }
    } else if ra >= 255 {
        return Err("a load through RZ".into());
    } else {
        e.pair(ra)
    };
    let addr = if off == 0 {
        q
    } else {
        let t = e.temp(Ty::B64);
        e.line(&format!("{g}add.s64 {t}, {q}, {off};"));
        t
    };
    let qual = if s(d, "sem", 1) == 2 { ".volatile" } else { "" };
    match size {
        1 | 2 | 4 => {
            let Some(dst) = e.dst(rd) else { return Ok(()) };
            e.line(&format!("{g}ld{qual}.global.{ty} {dst}, [{addr}];"));
        }
        8 => {
            let t = e.temp(Ty::B64);
            e.line(&format!("{g}ld{qual}.global.b64 {t}, [{addr}];"));
            e.put_pair(rd, &t, &g);
        }
        16 => {
            if rd > 251 {
                return Err("a 128-bit load to a pair ending at RZ".into());
            }
            e.line(&format!(
                "{g}ld{qual}.global.v4.b32 {{%r{rd}, %r{}, %r{}, %r{}}}, [{addr}];",
                rd + 1,
                rd + 2,
                rd + 3
            ));
        }
        _ => return Err("a load size".into()),
    }
    Ok(())
}

/// STG: an ordinary global store.
fn stg(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let ra = s(d, "Ra", 255);
    let rb = s(d, "Rb", 255);
    let off = ra_offset(d);
    let (ty, size) = mem_type(s(d, "sz", 4))?;
    // The uniform-addressed forms (stg_uniform__RaRZ / Ra32 / Ra64): the base is the uniform pair
    // at Ra_URc (or Ra_URb), plus the optional 32-bit (unsigned) or 64-bit Ra register offset.
    let q = if has(d, "Ra_URc") || has(d, "Ra_URb") {
        let u = if has(d, "Ra_URc") {
            s(d, "Ra_URc", 63)
        } else {
            s(d, "Ra_URb", 63)
        };
        let base = upair(e, u, &g);
        if ra < 255 {
            let idx = if has(d, "input_reg_sz_64_dist") || d.name.ends_with("Ra64") {
                e.pair(ra)
            } else {
                let t = e.temp(Ty::B64);
                e.line(&format!("{g}cvt.u64.u32 {t}, {};", e.src(ra)));
                t
            };
            let sum = e.temp(Ty::B64);
            e.line(&format!("{g}add.u64 {sum}, {base}, {idx};"));
            sum
        } else {
            base
        }
    } else if ra >= 255 {
        return Err("a store through RZ".into());
    } else {
        e.pair(ra)
    };
    let addr = if off == 0 {
        q
    } else {
        let t = e.temp(Ty::B64);
        e.line(&format!("{g}add.s64 {t}, {q}, {off};"));
        t
    };
    let qual = if s(d, "sem", 1) == 2 { ".volatile" } else { "" };
    match size {
        1 | 2 | 4 => e.line(&format!("{g}st{qual}.global.{ty} [{addr}], {};", e.src(rb))),
        8 => {
            let v = e.pair(rb);
            e.line(&format!("{g}st{qual}.global.b64 [{addr}], {v};"));
        }
        16 => {
            if rb >= 252 {
                return Err("a 128-bit store from a pair ending at RZ".into());
            }
            e.line(&format!(
                "{g}st{qual}.global.v4.b32 [{addr}], {{%r{rb}, %r{}, %r{}, %r{}}};",
                rb + 1,
                rb + 2,
                rb + 3
            ));
        }
        _ => return Err("a store size".into()),
    }
    Ok(())
}

/// LDS/STS: shared memory. The static array is the kernel's `.nv.shared` section (its base is a
/// 32-bit shared-space address, `mov.u32 r, sh_name`); the address is that base plus the register
/// scaled by `stride` (X4/X8/X16) and the immediate offset.
fn shared(e: &mut Emitter, d: &Decoded, load: bool) -> Result<(), String> {
    let g = e.guard(d);
    let ra = s(d, "Ra", 255);
    let off = ra_offset(d);
    let (ty, size) = mem_type(s(d, "sz", 4))?;
    let scale = match s(d, "stride", 0) {
        0 => 0,
        1 => 2,
        2 => 3,
        3 => 4,
        v => return Err(format!("a shared stride {v}")),
    };
    let base = e.shared_base();
    let addr = if ra >= 255 {
        base
    } else {
        let t = if scale > 0 {
            let t = e.temp(Ty::B32);
            e.line(&format!("shl.b32 {t}, {}, {scale};", e.src(ra)));
            t
        } else {
            e.src(ra)
        };
        let a = e.temp(Ty::B32);
        e.line(&format!("add.u32 {a}, {base}, {t};"));
        a
    };
    let aop = if off == 0 {
        format!("[{addr}]")
    } else {
        format!("[{addr}+{off}]")
    };
    if load {
        let rd = s(d, "Rd", 255);
        match size {
            1 | 2 | 4 => {
                let Some(dst) = e.dst(rd) else { return Ok(()) };
                e.line(&format!("{g}ld.shared.{ty} {dst}, {aop};"));
            }
            8 => {
                let t = e.temp(Ty::B64);
                e.line(&format!("{g}ld.shared.b64 {t}, {aop};"));
                e.put_pair(rd, &t, &g);
            }
            16 => {
                if rd > 251 {
                    return Err("a 128-bit shared load to a pair ending at RZ".into());
                }
                e.line(&format!(
                    "{g}ld.shared.v4.b32 {{%r{rd}, %r{}, %r{}, %r{}}}, {aop};",
                    rd + 1,
                    rd + 2,
                    rd + 3
                ));
            }
            _ => return Err("a shared load size".into()),
        }
    } else {
        let rb = s(d, "Rb", 255);
        match size {
            1 | 2 | 4 => e.line(&format!("{g}st.shared.{ty} {aop}, {};", e.src(rb))),
            8 => {
                let v = e.pair(rb);
                e.line(&format!("{g}st.shared.b64 {aop}, {v};"));
            }
            16 => {
                if rb >= 252 {
                    return Err("a 128-bit shared store from a pair ending at RZ".into());
                }
                e.line(&format!(
                    "{g}st.shared.v4.b32 {aop}, {{%r{rb}, %r{}, %r{}, %r{}}};",
                    rb + 1,
                    rb + 2,
                    rb + 3
                ));
            }
            _ => return Err("a shared store size".into()),
        }
    }
    Ok(())
}

/// Dynamic (register-indexed) constant-bank read shared by `LDC` and `ULDC` (`uldc_ur_offset_`).
fn load_const_dynamic(
    e: &mut Emitter,
    g: &str,
    bank: u32,
    off: i64,
    dyn_src: &str,
    ty: &str,
    size: u32,
) -> Result<(String, bool), String> {
    if bank == 4 {
        let v = e.reported_trap(
            g,
            "a register-indexed read of the device-launch state in constant bank 4 (a device-side launch)",
        );
        if size == 8 {
            let q = e.temp(Ty::B64);
            e.line(&format!("{g}mov.b64 {q}, 0;"));
            return Ok((q, true));
        }
        return Ok((v, false));
    }
    if bank == 2 {
        let idx = e.temp(Ty::B64);
        e.mirror_bank = 2;
        e.line(&format!("{g}cvt.s64.s32 {idx}, {dyn_src};"));
        if off != 0 {
            e.line(&format!("{g}add.s64 {idx}, {idx}, {off};"));
        }
        let v = e.const_dynamic("c2g_", if size == 8 { "b64" } else { ty }, &idx, g)?;
        return Ok((v, size == 8));
    }
    if bank == 3 {
        let idx = e.temp(Ty::B64);
        e.mirror_bank = 3;
        e.line(&format!("{g}cvt.s64.s32 {idx}, {dyn_src};"));
        if off != 0 {
            e.line(&format!("{g}add.s64 {idx}, {idx}, {off};"));
        }
        let v = e.const_dynamic("c3g_", if size == 8 { "b64" } else { ty }, &idx, g)?;
        return Ok((v, size == 8));
    }
    if bank == 0 {
        let params_end = e.kernel.params_base + e.kernel.params_size;
        let param_anchor = if off >= 0 {
            let off_u = off as u32;
            e.kernel
                .params
                .iter()
                .position(|p| {
                    let start = e.kernel.params_base + p.offset;
                    off_u >= start && off_u < start + p.size
                })
                .or_else(|| {
                    let in_param_region = off_u >= e.kernel.params_base && off_u < params_end;
                    let no_tail_const0 = off_u < e.kernel.params_base && e.kernel.const0.len() <= params_end as usize;
                    if in_param_region || no_tail_const0 {
                        e.kernel.params.iter().position(|p| p.size > 0)
                    } else {
                        None
                    }
                })
        } else {
            None
        };
        if let Some(i) = param_anchor {
            // Dynamic index into the kernel parameter area: address the PTX `.param` symbol
            // directly so ptxas lowers it to a native `LDC c[0x0][R+...]` on sm_61.
            let p_start = (e.kernel.params_base + e.kernel.params[i].offset) as i64;
            let rel = off - p_start;
            let idx = e.temp(Ty::B64);
            e.line(&format!("{g}cvt.s64.s32 {idx}, {dyn_src};"));
            if rel != 0 {
                e.line(&format!("{g}add.s64 {idx}, {idx}, {rel};"));
            }
            let base = e.temp(Ty::B64);
            e.line(&format!("{g}mov.u64 {base}, p{i};"));
            let addr = e.temp(Ty::B64);
            e.line(&format!("{g}add.s64 {addr}, {base}, {idx};"));
            let k = if size == 8 { "b64" } else { ty };
            let t = if size == 8 { e.temp(Ty::B64) } else { e.temp(Ty::B32) };
            e.line(&format!("{g}ld.param.{k} {t}, [{addr}];"));
            return Ok((t, size == 8));
        }
        // Dynamic read of the kernel's own constants past the parameters (`c0g_`).
        let idx = e.temp(Ty::B64);
        e.line(&format!("{g}cvt.s64.s32 {idx}, {dyn_src};"));
        let shift = off - params_end as i64;
        if shift != 0 {
            e.line(&format!("{g}add.s64 {idx}, {idx}, {shift};"));
        }
        e.mirror_bank = 0;
        let v = e.const_dynamic("c0g_", if size == 8 { "b64" } else { ty }, &idx, g)?;
        return Ok((v, size == 8));
    }
    Err(format!(
        "a register-indexed read of constant bank {bank}, which holds nothing this lift emits"
    ))
}

/// ULDC: a uniform load of constant bank 0, 2, or 3 (static `uldc_const__RCR` or register-indexed
/// `uldc_ur_offset_`). Unsupported ULDC classes are refused rather than mis-read.
fn uldc(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.uguard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let urd = s(d, "URd", 63);
    if urd >= 63 {
        return Ok(());
    }
    let sz = s(d, "sz", 4);
    let (ty, size) = match sz {
        0 => ("u8", 1u32),
        1 => ("s8", 1),
        2 => ("u16", 2),
        3 => ("s16", 2),
        4 => ("b32", 4),
        5 => ("b64", 8),
        _ => return Err(format!("a uniform constant load of size {sz}")),
    };
    let signed = matches!(sz, 1 | 3);

    let (bank, off, dyn_ureg) = match d.name {
        "uldc_const__RCR" => (s(d, "Sa_bank", 0), s(d, "Sa_addr", 0) as i64, None),
        "uldc_ur_offset_" => {
            let ura = s(d, "URa", 63);
            let raw = s(d, "Sa_offset", 0);
            let dyn_u = if ura >= 63 { None } else { Some(ura) };
            (s(d, "Sa_bank", 0), raw as i64, dyn_u)
        }
        other => return Err(format!("an unsupported ULDC form {other}")),
    };

    let (value, is64) = if let Some(ura) = dyn_ureg {
        let dyn_src = e.usrc(ura);
        load_const_dynamic(e, &g, bank, off, &dyn_src, ty, size)?
    } else {
        match size {
            1 | 2 => (e.bank_sub(&g, bank, off as u32, size, signed)?, false),
            4 => (e.bank32(&g, bank, off as u32)?, false),
            8 => (e.bank64(&g, bank, off as u32)?, true),
            _ => return Err(format!("a uniform constant load of size {sz}")),
        }
    };

    if is64 {
        if urd + 1 >= 63 {
            return Err(format!("a 64-bit uniform constant load into UR{urd}"));
        }
        e.line(&format!("{g}mov.b64 {{%ur{urd}, %ur{}}}, {value};", urd + 1));
    } else {
        e.line(&format!("{g}mov.b32 %ur{urd}, {value};"));
    }
    Ok(())
}

/// RED/ATOM: `red.global.op.type [addr], value` (or the atom form, whose old value goes to a
/// destination register).
fn red(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let atom = d.name.starts_with("atom");
    let ty = match s(d, "sz", 0) {
        0 => "u32",
        1 => "s32",
        2 => "u64",
        3 => "f32",
        4 => "f64",
        v => return Err(format!("a reduction size {v}")),
    };
    let opname = match s(d, "op", 0) {
        0 => "add",
        1 => "min",
        2 => "max",
        3 => "inc",
        4 => "dec",
        5 => "and",
        6 => "or",
        7 => "xor",
        v => return Err(format!("a reduction operation {v}")),
    };
    let addr = if has(d, "Ra_URc") {
        let u = s(d, "Ra_URc", 0);
        let q = e.temp(Ty::B64);
        e.line(&format!("mov.b64 {q}, {{%ur{u}, %ur{}}};", u + 1));
        q
    } else {
        e.pair(s(d, "Ra", 255))
    };
    let rb = s(d, "Rb", 255);
    let v = if ty == "u64" || ty == "f64" {
        e.pair(rb)
    } else {
        e.src(rb)
    };
    if atom && e.dst(s(d, "Rd", 255)).is_some() {
        let rd = s(d, "Rd", 255);
        if ty == "u64" || ty == "f64" {
            let q = e.temp(Ty::B64);
            e.line(&format!("{g}atom.global.{opname}.{ty} {q}, [{addr}], {v};"));
            e.put_pair(rd, &q, &g);
        } else {
            let dst = e.dst(rd).unwrap();
            e.line(&format!("{g}atom.global.{opname}.{ty} {dst}, [{addr}], {v};"));
        }
    } else {
        e.line(&format!("{g}red.global.{opname}.{ty} [{addr}], {v};"));
    }
    Ok(())
}

/// MUFU: the hardware approximations. ptxas for sm_61 emits the plain `MUFU.*` for each of these
/// forms, `rcp.approx.ftz.f64` as the single `MUFU.RCP64H` the source has (checked with the 12.9
/// ptxas).
fn mufu(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    if d.name.starts_with("mufu_fp16") {
        return Err(format!("the half-precision MUFU {} is not lifted", d.name));
    }
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let g = e.guard(d);
    let op = s(d, "mufuop", 0);
    let rd = s(d, "Rd", 255);
    if op == 6 || op == 7 {
        // MUFU.RCP64H / MUFU.RSQ64H: the double reciprocal / reciprocal-sqrt estimates, which
        // are `rcp.approx.ftz.f64` and `rsqrt.approx.f64` — the seeds of the Newton corrections
        // the code carries after them (as dbl and the sqrt slowpath do). Both the source and the
        // result are 64-bit pairs whose registers are printed as the HIGH word: the input pair is
        // (Rb-1 : Rb) and the result goes to (Rd-1 : Rd) — t_rcp64's seed works out to
        // 1.1412e-8 for d = 8.76e7 only in that reading, with the caller's `IADD3 R6, R5,
        // 0x300402` overwriting the result pair's low word as the Newton correction (Rd = 7
        // odd, Rb = 5 odd; the pairs are even-aligned).
        if rd % 2 != 1 {
            return Err(format!("an RCP64H/RSQ64H whose Rd pair is not even-aligned (Rd {rd})"));
        }
        let q = if has(d, "Rb") {
            let rb = s(d, "Rb", 255);
            if rb == 0 || rb % 2 != 1 {
                return Err(format!(
                    "an RCP64H/RSQ64H whose pair is not even-aligned (Rb {rb}, Rd {rd})"
                ));
            }
            let q = e.temp(Ty::B64);
            e.line(&format!("{g}mov.b64 {q}, {{%r{}, %r{rb}}};", rb - 1));
            e.fsrc_of(&q, s(d, "Rb@absolute", 0) != 0, s(d, "Rb@negate", 0) != 0, 64, &g)?
        } else if has(d, "URb") {
            let urb = s(d, "URb", 63);
            if urb == 0 || urb % 2 != 1 {
                return Err(format!(
                    "an RCP64H/RSQ64H whose pair is not even-aligned (URb {urb}, Rd {rd})"
                ));
            }
            let q = e.temp(Ty::B64);
            e.line(&format!("{g}mov.b64 {q}, {{%ur{}, %ur{urb}}};", urb - 1));
            e.fsrc_of(&q, s(d, "URb@absolute", 0) != 0, s(d, "URb@negate", 0) != 0, 64, &g)?
        } else {
            return Err(format!("a 64-bit MUFU operand form in {}", d.name));
        };
        let r = e.temp(Ty::F64);
        if op == 6 {
            e.line(&format!("{g}rcp.approx.ftz.f64 {r}, {q};"));
        } else {
            e.line(&format!("{g}rsqrt.approx.f64 {r}, {q};"));
        }
        if rd >= 2 {
            e.line(&format!("{g}mov.b64 {{%r{}, %r{rd}}}, {r};", rd - 1));
        }
        return Ok(());
    }
    let src = if has(d, "Rb") {
        e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "URb") {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "Sb_bank") {
        let t = e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?;
        e.fsrc_of(&t, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, 32, &g)?
    } else if has(d, "Sb") {
        hexf32(s(d, "Sb", 0))
    } else {
        return Err(format!("a MUFU source operand in {}", d.name));
    };
    let f = e.temp(Ty::F32);
    let op_name = match op {
        0 => "cos.approx.f32",
        1 => "sin.approx.f32",
        2 => "ex2.approx.f32",
        3 => "lg2.approx.f32",
        4 => "rcp.approx.f32",
        5 => "rsqrt.approx.f32",
        8 => "sqrt.approx.f32",
        9 => "tanh.approx.f32",
        v => return Err(format!("the MUFU operation {v}")),
    };
    let arg = if op == 0 || op == 1 {
        // On sm_75/sm_80, MUFU.COS and MUFU.SIN take cycles/turns (radians / 2pi: ptxas emits
        // `FMUL.RZ R, R, 0x3e22f983` ahead of them), whereas PTX cos/sin.approx.f32 take radians.
        // Reduce to the fractional turn in [-0.5, 0.5] before scaling by 2pi (0f40c90fdb) so large
        // turn counts do not accumulate phase drift from 2pi's f32 rounding, while preserving -0.0
        // and mapping +-Inf/NaN to NaN.
        let whole = e.temp(Ty::F32);
        let diff = e.temp(Ty::F32);
        let is_z = e.temp(Ty::Pred);
        let frac = e.temp(Ty::F32);
        let rad = e.temp(Ty::F32);
        e.line(&format!("{g}cvt.rni.f32.f32 {whole}, {src};"));
        e.line(&format!("{g}sub.rn.f32 {diff}, {src}, {whole};"));
        e.line(&format!("{g}setp.eq.f32 {is_z}, {whole}, 0f00000000;"));
        e.line(&format!("{g}selp.f32 {frac}, {src}, {diff}, {is_z};"));
        e.line(&format!("{g}mul.rn.f32 {rad}, {frac}, 0f40c90fdb;"));
        rad
    } else {
        src
    };
    e.line(&format!("{g}{op_name} {f}, {arg};"));
    e.put_float(rd, &f, 32, &g);
    Ok(())
}

/// SHFL: the warp shuffle. The SASS form is the non-sync shuffle of a converged CUDA warp; PTX's
/// `.sync` form with the full mask says the same, and on Pascal warps are always converged at an
/// instruction. `b` comes from `Rb` or `Sb` and `c` (clamp/mask) from `Rc` or `Sc`.
fn shfl(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let pred_opt = e.pred(s(d, "Pu", 7));
    let dst = match e.dst(s(d, "Rd", 255)) {
        Some(dst) => dst,
        None if pred_opt.is_some() => e.temp(Ty::B32),
        None => return Ok(()),
    };
    let mode = match s(d, "shflmd", 0) {
        0 => "idx",
        1 => "up",
        2 => "down",
        3 => "bfly",
        v => return Err(format!("a shuffle mode {v}")),
    };
    let b = if has(d, "Rb") {
        e.src(s(d, "Rb", 255))
    } else {
        s(d, "Sb", 0).to_string()
    };
    let c = if has(d, "Rc") {
        e.src(s(d, "Rc", 255))
    } else {
        s(d, "Sc", 0).to_string()
    };
    let pred = match pred_opt {
        Some(p) => format!("|{p}"),
        None => String::new(),
    };
    e.line(&format!(
        "{g}shfl.sync.{mode}.b32 {dst}{pred}, {}, {b}, {c}, 0xffffffff;",
        e.src(s(d, "Ra", 255))
    ));
    Ok(())
}

/// Read the single b-position 32-bit operand of unary bit ops (POPC, BREV, FLO), handling
/// general register, uniform register, constant bank, and immediate forms with optional inversion.
fn unary_b(e: &mut Emitter, d: &Decoded, g: &str) -> Result<String, String> {
    if has(d, "Sb_offset") {
        return Err(format!("the class {} is not lifted", d.name));
    }
    let (raw, inv) = if has(d, "Sb_bank") {
        (
            e.bank32(g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?,
            s(d, "Sb@invert", 0) != 0,
        )
    } else if has(d, "URb") {
        (e.usrc(s(d, "URb", 63)), s(d, "URb@invert", 0) != 0)
    } else if has(d, "Sb") {
        (hex(s(d, "Sb", 0)), false)
    } else {
        (e.src(s(d, "Rb", 255)), s(d, "Rb@invert", 0) != 0)
    };
    Ok(e.val32_of(&raw, false, inv, g))
}

/// POPC: the population count (with the source inversion when the field has it).
fn popc(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    let v = unary_b(e, d, &g)?;
    e.line(&format!("{g}popc.b32 {dst}, {v};"));
    Ok(())
}

/// BREV: reverse the 32 bits of the source operand (`brev.b32`).
fn brev(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    let v = unary_b(e, d, &g)?;
    e.line(&format!("{g}brev.b32 {dst}, {v};"));
    Ok(())
}

/// FLO: the highest set bit (`bfind`, which returns 0xffffffff for zero as FLO does).
fn flo(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    if s(d, "sh", 0) != 0 {
        return Err("a FLO with the SH modifier".into());
    }
    if s(d, "Pu", 7) != 7 {
        return Err("a FLO with a predicate write".into());
    }
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    let v = unary_b(e, d, &g)?;
    let op = if s(d, "fmt", 0) == 1 { "bfind.s32" } else { "bfind.u32" };
    e.line(&format!("{g}{op} {dst}, {v};"));
    Ok(())
}

// ---- Conversions and rounding ----

/// I2F: an integer to float conversion, 32- or 64-bit on either side (`i2f_Rd64__Rb_32b` is
/// `I2F.F64.S32` and `i2f_Rd64__Rb_64b` with srcfmt 7 is `I2F.F64.S64`), reading from a general
/// register, uniform register, constant bank, or immediate.
fn i2f(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rnd = rnd1(s(d, "rnd", 0))?;
    let srcfmt = s(d, "srcfmt", 5);
    let src = match srcfmt {
        0 => "u8",
        1 => "s8",
        2 => "u16",
        3 => "s16",
        4 => "u32",
        5 => "s32",
        6 => "u64",
        7 => "s64",
        v => return Err(format!("an integer source format {v}")),
    };
    let wide_src = srcfmt >= 6;
    let src_val = if wide_src {
        if has(d, "URb") {
            upair(e, s(d, "URb", 63), &g)
        } else if has(d, "Sb_bank") {
            e.bank64(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
        } else if has(d, "Sb") {
            if srcfmt == 7 {
                format!("{}", s(d, "Sb", 0) as i32 as i64)
            } else {
                hex(s(d, "Sb", 0))
            }
        } else {
            e.pair(s(d, "Rb", 255))
        }
    } else {
        let mut v = if has(d, "URb") {
            e.usrc(s(d, "URb", 63))
        } else if has(d, "Sb_bank") {
            e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
        } else if has(d, "Sb") {
            hex(s(d, "Sb", 0))
        } else {
            e.src(s(d, "Rb", 255))
        };
        if srcfmt <= 1 {
            let bsel = s(d, "bsel", 0);
            if bsel != 0 {
                let t = e.temp(Ty::B32);
                e.line(&format!("{g}shr.u32 {t}, {v}, {};", bsel * 8));
                v = t;
            }
        } else if srcfmt <= 3 && s(d, "hsel", 0) != 0 {
            let t = e.temp(Ty::B32);
            e.line(&format!("{g}shr.u32 {t}, {v}, 16;"));
            v = t;
        }
        v
    };
    let dstfmt = s(d, "dstfmt", 2);
    if d.name.contains("Rd64") || dstfmt == 3 {
        let r = e.temp(Ty::F64);
        e.line(&format!("{g}cvt{rnd}.f64.{src} {r}, {src_val};"));
        e.put_float(s(d, "Rd", 255), &r, 64, &g);
        return Ok(());
    }
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    match dstfmt {
        1 => {
            // I2F.F16: convert integer to fp16 in the low 16 bits of Rd (high 16 bits zeroed).
            // Widen sub-32-bit integer sources into a .b32 temp because PTX `cvt.f16.{u,s}16`
            // expects a .b16 operand and `cvt.f16.{u,s}8` does not exist.
            let (cvtsrc, cvtval) = match srcfmt {
                0 => {
                    let t = e.temp(Ty::B32);
                    e.line(&format!("{g}and.b32 {t}, {src_val}, 0xff;"));
                    ("u32", t)
                }
                1 => {
                    let t = e.temp(Ty::B32);
                    e.line(&format!("{g}bfe.s32 {t}, {src_val}, 0, 8;"));
                    ("s32", t)
                }
                2 => {
                    let t = e.temp(Ty::B32);
                    e.line(&format!("{g}and.b32 {t}, {src_val}, 0xffff;"));
                    ("u32", t)
                }
                3 => {
                    let t = e.temp(Ty::B32);
                    e.line(&format!("{g}bfe.s32 {t}, {src_val}, 0, 16;"));
                    ("s32", t)
                }
                _ => (src, src_val),
            };
            let h = e.temp(Ty::B16);
            e.line(&format!("{g}cvt{rnd}.f16.{cvtsrc} {h}, {cvtval};"));
            e.line(&format!("{g}cvt.u32.u16 {dst}, {h};"));
        }
        2 => {
            let r = e.temp(Ty::F32);
            e.line(&format!("{g}cvt{rnd}.f32.{src} {r}, {src_val};"));
            e.line(&format!("{g}mov.b32 {dst}, {r};"));
        }
        v => return Err(format!("an I2F destination format {v}")),
    }
    Ok(())
}

/// F2I: a float to integer conversion, 32- or 64-bit on either side (`f2i_Rd64__Rb_64b` with
/// dstfmt 7 is `F2I.TRUNC.S64.F64`; the sm_75 form's `NTZ` is not reproduced — the native sm_61
/// build of the same source uses the plain conversion, and the 1070 comparison is the check).
fn f2i(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rnd = match s(d, "rnd", 0) {
        0 => "rni",
        1 => "rmi",
        2 => "rpi",
        3 => "rzi",
        v => return Err(format!("a conversion rounding {v}")),
    };
    let f = ftz(d)?;
    let dstfmt = s(d, "dstfmt", 5);
    let srcfmt = s(d, "srcfmt", 2);
    let sf = match srcfmt {
        2 => "f32",
        3 => "f64",
        v => return Err(format!("a float source format {v}")),
    };
    let wide = dstfmt >= 6;
    let dst = match dstfmt {
        0 => "u8",
        1 => "s8",
        2 => "u16",
        3 => "s16",
        4 => "u32",
        5 => "s32",
        6 => "u64",
        7 => "s64",
        v => return Err(format!("an integer destination format {v}")),
    };
    let width = if sf == "f64" { 64 } else { 32 };
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let src = if has(d, "Rb") {
        e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "URb") {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "Sb_bank") {
        let t = if width == 64 {
            e.bank64(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
        } else {
            e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
        };
        e.fsrc_of(&t, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, width, &g)?
    } else if has(d, "Sb") {
        let lit = if width == 64 {
            hexf64(s(d, "Sb", 0))
        } else {
            hexf32(s(d, "Sb", 0))
        };
        e.fsrc_of(&lit, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, width, &g)?
    } else {
        return Err(format!("a float source operand in {}", d.name));
    };
    if wide {
        let r = e.temp(Ty::B64);
        e.line(&format!("{g}cvt.{rnd}{f}.{dst}.{sf} {r}, {src};"));
        e.put_pair(s(d, "Rd", 255), &r, &g);
        return Ok(());
    }
    let Some(out) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    e.line(&format!("{g}cvt.{rnd}{f}.{dst}.{sf} {out}, {src};"));
    Ok(())
}

/// F2F: float to float conversions (F64 to F32, F16 to/from F32, F32 to F64).
fn f2f(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rnd = rnd1(s(d, "rnd", 0))?;
    let f = ftz(d)?;
    match s(d, "dstfmt.srcfmt", 0) {
        26 => {
            let Some(dst) = e.dst(s(d, "Rd", 255)) else {
                return Ok(());
            };
            let q = if has(d, "Sb_bank") {
                let raw = e.bank64(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?;
                e.fsrc_of(&raw, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, 64, &g)?
            } else if has(d, "URb") {
                let raw = upair(e, s(d, "URb", 63), &g);
                e.fsrc_of(&raw, s(d, "URb@absolute", 0) != 0, s(d, "URb@negate", 0) != 0, 64, &g)?
            } else if has(d, "Sb") {
                hexf64(s(d, "Sb", 0))
            } else {
                e.fsrc(
                    s(d, "Rb", 255),
                    s(d, "Rb@absolute", 0) != 0,
                    s(d, "Rb@negate", 0) != 0,
                    64,
                    &g,
                )?
            };
            let r = e.temp(Ty::F32);
            e.line(&format!("{g}cvt{rnd}{f}.f32.f64 {r}, {q};"));
            e.line(&format!("{g}mov.b32 {dst}, {r};"));
            Ok(())
        }
        17 => {
            // F16.F32: the half result in the low half of the destination.
            let Some(dst) = e.dst(s(d, "Rd", 255)) else {
                return Ok(());
            };
            let src = if has(d, "Sb_bank") {
                let raw = e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?;
                e.fsrc_of(&raw, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, 32, &g)?
            } else if has(d, "URb") {
                let raw = e.usrc(s(d, "URb", 63));
                e.fsrc_of(&raw, s(d, "URb@absolute", 0) != 0, s(d, "URb@negate", 0) != 0, 32, &g)?
            } else if has(d, "Sb") {
                hexf32(s(d, "Sb", 0))
            } else {
                e.fsrc(
                    s(d, "Rb", 255),
                    s(d, "Rb@absolute", 0) != 0,
                    s(d, "Rb@negate", 0) != 0,
                    32,
                    &g,
                )?
            };
            let h = e.temp(Ty::B16);
            e.line(&format!("{g}cvt{rnd}{f}.f16.f32 {h}, {src};"));
            e.line(&format!("{g}mov.b32 {dst}, 0;"));
            e.line(&format!("{g}cvt.u32.u16 {dst}, {h};"));
            Ok(())
        }
        19 => {
            // F64.F32: the f32 to f64 upconvert (the destination is the pair).
            let rd = s(d, "Rd", 255);
            let fsrc = if has(d, "Sb_bank") {
                let raw = e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?;
                let f = e.bits_to_f32(&raw, &g);
                e.fsrc_of(&f, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, 32, &g)?
            } else if has(d, "URb") {
                let raw = e.usrc(s(d, "URb", 63));
                let f = if raw == "0" {
                    "0f00000000".to_string()
                } else {
                    e.bits_to_f32(&raw, &g)
                };
                e.fsrc_of(&f, s(d, "URb@absolute", 0) != 0, s(d, "URb@negate", 0) != 0, 32, &g)?
            } else if has(d, "Sb") {
                hexf32(s(d, "Sb", 0))
            } else {
                let raw = e.src(s(d, "Rb", 255));
                let f = if raw == "0" {
                    "0f00000000".to_string()
                } else {
                    e.bits_to_f32(&raw, &g)
                };
                e.fsrc_of(&f, s(d, "Rb@absolute", 0) != 0, s(d, "Rb@negate", 0) != 0, 32, &g)?
            };
            let r = e.temp(Ty::F64);
            // The f32 to f64 upconvert is exact: PTX takes no rounding or ftz here.
            e.line(&format!("{g}cvt.f64.f32 {r}, {fsrc};"));
            e.put_pair(rd, &r, &g);
            Ok(())
        }
        v => Err(format!("the float conversion form {v}")),
    }
}

/// FRND: round to an integer in the float format (ROUND/FLOOR/CEIL/TRUNC), in F32 or F64.
fn frnd(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    if s(d, "sat", 0) != 0 {
        return Err(format!("a saturating FRND in {}", d.name));
    }
    let width = if d.name.contains("__f64_") {
        64
    } else if d.name.contains("__f32_") {
        32
    } else {
        return Err(format!("the FRND form {} is not lifted", d.name));
    };
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let rnd = match s(d, "rnd", 0) {
        0 => "rni",
        1 => "rmi",
        2 => "rpi",
        3 => "rzi",
        v => return Err(format!("a rounding mode {v}")),
    };
    let src = if has(d, "Rb") {
        e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "URb") {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            width,
            &g,
        )?
    } else if has(d, "Sb_bank") {
        let t = if width == 64 {
            e.bank64(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
        } else {
            e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
        };
        e.fsrc_of(&t, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, width, &g)?
    } else if has(d, "Sb") {
        let lit = if width == 64 {
            hexf64(s(d, "Sb", 0))
        } else {
            hexf32(s(d, "Sb", 0))
        };
        e.fsrc_of(&lit, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, width, &g)?
    } else {
        return Err(format!("an FRND source operand in {}", d.name));
    };
    if width == 64 {
        let r = e.temp(Ty::F64);
        e.line(&format!("{g}cvt.{rnd}.f64.f64 {r}, {src};"));
        e.put_pair(rd, &r, &g);
    } else {
        let Some(dst) = e.dst(rd) else {
            return Ok(());
        };
        let f = ftz(d)?;
        let r = e.temp(Ty::F32);
        e.line(&format!("{g}cvt.{rnd}{f}.f32.f32 {r}, {src};"));
        e.line(&format!("{g}mov.b32 {dst}, {r};"));
    }
    Ok(())
}

/// FSEL: `Rd = selector ? Ra : b`, the selector `Pp` with its inversion.
fn fsel(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    let a = e.fsrc(
        s(d, "Ra", 255),
        s(d, "Ra@absolute", 0) != 0,
        s(d, "Ra@negate", 0) != 0,
        32,
        &g,
    )?;
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let b = if has(d, "Rb") {
        e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "URb") {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "Sb_bank") {
        let t = e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?;
        e.fsrc_of(&t, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, 32, &g)?
    } else if has(d, "Sb") {
        let mut bits = s(d, "Sb", 0);
        if s(d, "Sb@absolute", 0) != 0 {
            bits &= 0x7fff_ffff;
        }
        if s(d, "Sb@negate", 0) != 0 {
            bits ^= 0x8000_0000;
        }
        hexf32(bits)
    } else {
        return Err(format!("a float source operand in {}", d.name));
    };
    let pp = s(d, "Pp", 7);
    let not = s(d, "Pp@not", 0) != 0;
    let t = e.temp(Ty::F32);
    match e.pred(pp) {
        None => {
            let v = if not { b } else { a };
            e.line(&format!("{g}mov.b32 {t}, {v};"));
        }
        Some(p) => {
            if not {
                e.line(&format!("{g}selp.b32 {t}, {b}, {a}, {p};"));
            } else {
                e.line(&format!("{g}selp.b32 {t}, {a}, {b}, {p};"));
            }
        }
    }
    e.line(&format!("{g}mov.b32 {dst}, {t};"));
    Ok(())
}

/// IMNMX: the integer minimum or maximum. The predicate operand chooses: PT takes the minimum,
/// a set predicate the maximum (with the record's inversion through `@not` handled as the
/// predicate's own value). Verified against the source twin `t_imnmx` on the 1070.
fn imnmx(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let a = e.val32(
        s(d, "Ra", 255),
        s(d, "Ra@negate", 0) != 0,
        s(d, "Ra@invert", 0) != 0,
        &g,
    );
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let b = if has(d, "Sb_bank") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else if has(d, "URb") {
        e.usrc(s(d, "URb", 63))
    } else if has(d, "Sb") && !has(d, "Rb") {
        hex(s(d, "Sb", 0))
    } else {
        e.src(s(d, "Rb", 255))
    };
    let signed = s(d, "fmt", 0) == 1;
    let ty = if signed { ".s32" } else { ".u32" };
    let (mn, mx) = (e.temp(Ty::B32), e.temp(Ty::B32));
    e.line(&format!("{g}min{ty} {mn}, {a}, {b};"));
    e.line(&format!("{g}max{ty} {mx}, {a}, {b};"));
    let Some(dst) = e.dst(rd) else {
        return Ok(());
    };
    let pp = s(d, "Pp", 7);
    match e.pred(pp) {
        None => {
            // PT: the minimum, or the maximum when the record's predicate reads inverted.
            let v = if s(d, "Pp@not", 0) != 0 { mx } else { mn };
            e.line(&format!("{g}mov.b32 {dst}, {v};"));
        }
        Some(p) => {
            let p = if s(d, "Pp@not", 0) != 0 {
                let t = e.temp(Ty::Pred);
                e.line(&format!("not.pred {t}, {p};"));
                t
            } else {
                p
            };
            e.line(&format!("{g}selp.b32 {dst}, {mx}, {mn}, {p};"));
        }
    }
    Ok(())
}

/// CS2R: the special-register copy. `CS2R Rd, SRZ` (the form the corpus uses) writes a zero, to
/// one register or the pair; any other special register reads as `s2r` does, 32 bits.
fn cs2r(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let sz = s(d, "sz", 0);
    let sr = s(d, "SRa", 0);
    if sr >= 255 {
        // SRZ: zeros, to the register or the pair.
        if sz == 0 {
            if let Some(dst) = e.dst(rd) {
                e.line(&format!("{g}mov.b32 {dst}, 0;"));
            }
        } else if sz == 1 {
            if rd < 254 {
                e.line(&format!("{g}mov.b64 {{%r{rd}, %r{}}}, 0;", rd + 1));
            }
        } else {
            return Err(format!("a CS2R of size {sz}"));
        }
        return Ok(());
    }
    if sz != 0 {
        return Err(format!("a CS2R reading a special register at size {sz}"));
    }
    let Some(dst) = e.dst(rd) else {
        return Ok(());
    };
    let v = sr_value(sr)?;
    e.line(&format!("{g}mov.u32 {dst}, {v};"));
    Ok(())
}

/// IABS: the absolute value of a 32-bit signed integer (the corpus reads it from a bank).
fn iabs(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let v = if has(d, "Sb_bank") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else if has(d, "URb") {
        e.usrc(s(d, "URb", 63))
    } else if has(d, "Sb") && !has(d, "Rb") {
        hex(s(d, "Sb", 0))
    } else {
        e.src(s(d, "Rb", 255))
    };
    let t = e.temp(Ty::B32);
    e.line(&format!("{g}abs.s32 {t}, {v};"));
    e.line(&format!("{g}mov.b32 {dst}, {t};"));
    Ok(())
}

fn sr_value(sr: u32) -> Result<&'static str, String> {
    Ok(match sr {
        0x00 => "%laneid",
        0x01 | 0x50 => "%clock",
        0x20 | 0x21 => "%tid.x",
        0x22 => "%tid.y",
        0x23 => "%tid.z",
        0x25 => "%ctaid.x",
        0x26 => "%ctaid.y",
        0x27 => "%ctaid.z",
        0x28 => "%ntid.x",
        0x38 => "%lanemask_eq",
        0x39 => "%lanemask_lt",
        0x3a => "%lanemask_le",
        0x3b => "%lanemask_gt",
        0x3c => "%lanemask_ge",
        v => return Err(format!("the special register 0x{v:x}")),
    })
}

/// S2UR: a special register into a uniform register.
fn s2ur(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let urd = s(d, "URd", 63);
    if urd >= 63 {
        return Ok(());
    }
    let sr = s(d, "SRa", 0);
    if sr == 0x51 {
        // SR_CLOCKHI: the high word of the 64-bit clock.
        let q = e.temp(Ty::B64);
        let t = e.temp(Ty::B64);
        e.line(&format!("mov.u64 {q}, %clock64;"));
        e.line(&format!("shr.u64 {t}, {q}, 32;"));
        e.line(&format!("{g}cvt.u32.u64 %ur{urd}, {t};"));
        return Ok(());
    }
    let v = sr_value(sr)?;
    e.line(&format!("{g}mov.u32 %ur{urd}, {v};"));
    Ok(())
}

/// UIMAD: the uniform-register multiply-add (32-bit and wide 64-bit, with optional `.X` carry-in
/// and `URc@negate`/`URc@invert`).
fn uimad(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let wide = d.name.starts_with("uimad_wide");
    let xf = d.name.contains("_x__");
    let shape = d.name.rsplit("__").next().unwrap_or("");
    let signed = s(d, "fmt", 0) == 1;
    let urd = s(d, "URd", 63);
    let a = e.usrc(s(d, "URa", 63));
    let (b, c_is_imm) = match shape {
        "URURUR_URURUR" => (e.usrc(s(d, "URb", 63)), false),
        "URsIUR_URIUR" => (hex(s(d, "Sb", 0)), false),
        "URURsI_URURI" => (e.usrc(s(d, "URb", 63)), true),
        _ => return Err(format!("the operand shape {shape} of {}", d.name)),
    };
    let c_neg = !c_is_imm && s(d, "URc@negate", 0) != 0;
    let c_inv = !c_is_imm && s(d, "URc@invert", 0) != 0;
    let cin = if xf {
        Some((s(d, "UPp", 7), s(d, "UPp@not", 0) != 0))
    } else {
        None
    };

    if wide {
        // The wide uniform form: URd:URd+1 = URa * b + URc:URc+1 (+ UPp if .X), carry-out to UPu.
        let prod = e.temp(Ty::B64);
        let mop = if signed { "mul.wide.s32" } else { "mul.wide.u32" };
        e.line(&format!("{g}{mop} {prod}, {a}, {b};"));
        let pair = upair(e, s(d, "URc", 63), &g);
        let sum = e.temp(Ty::B64);
        if c_inv {
            let inv_q = e.temp(Ty::B64);
            e.line(&format!("{g}not.b64 {inv_q}, {pair};"));
            e.line(&format!("{g}add.u64 {sum}, {prod}, {inv_q};"));
        } else if c_neg {
            e.line(&format!("{g}sub.u64 {sum}, {prod}, {pair};"));
        } else {
            e.line(&format!("{g}add.u64 {sum}, {prod}, {pair};"));
        }
        let mut total = sum.clone();
        let mut cin_added = false;
        if let Some((p, not)) = cin
            && !(p >= 7 && not)
        {
            let ci = ucarry_in(e, p, not);
            let ci64 = e.temp(Ty::B64);
            e.line(&format!("{g}cvt.u64.u32 {ci64}, {ci};"));
            let t = e.temp(Ty::B64);
            e.line(&format!("{g}add.u64 {t}, {total}, {ci64};"));
            total = t;
            cin_added = true;
        }
        if urd < 62 {
            e.line(&format!("{g}mov.b64 {{%ur{urd}, %ur{}}}, {total};", urd + 1));
        }
        if let Some(pd) = e.upred(s(d, "UPu", 7)) {
            let c1 = e.temp(Ty::Pred);
            if c_neg {
                e.line(&format!("{g}setp.ge.u64 {c1}, {prod}, {pair};"));
            } else {
                e.line(&format!("{g}setp.lt.u64 {c1}, {sum}, {prod};"));
            }
            if cin_added {
                let c2 = e.temp(Ty::Pred);
                let c3 = e.temp(Ty::Pred);
                e.line(&format!("{g}setp.lt.u64 {c2}, {total}, {sum};"));
                e.line(&format!("{g}or.pred {c3}, {c1}, {c2};"));
                e.line(&format!("{g}mov.pred {pd}, {c3};"));
            } else {
                e.line(&format!("{g}mov.pred {pd}, {c1};"));
            }
        }
        return Ok(());
    }

    if urd >= 63 {
        return Ok(());
    }
    let prod = e.temp(Ty::B32);
    let mop = if signed { "mul.lo.s32" } else { "mul.lo.u32" };
    e.line(&format!("{g}{mop} {prod}, {a}, {b};"));
    let c_raw = if c_is_imm {
        hex(s(d, "Sc", 0))
    } else {
        e.usrc(s(d, "URc", 63))
    };
    let c = e.val32_of(&c_raw, c_neg, c_inv, &g);
    let addop = if signed { "add.s32" } else { "add.u32" };
    if let Some((p, not)) = cin
        && !(p >= 7 && not)
    {
        let sum = e.temp(Ty::B32);
        e.line(&format!("{g}{addop} {sum}, {prod}, {c};"));
        let ci = ucarry_in(e, p, not);
        e.line(&format!("{g}add.u32 %ur{urd}, {sum}, {ci};"));
    } else {
        e.line(&format!("{g}{addop} %ur{urd}, {prod}, {c};"));
    }
    Ok(())
}

/// UIADD3: the uniform-register three-input add (`URd = URa + b + URc` + carry-ins `UPp`, `UPq`
/// on `.X`, with carry-outs `UPu`, `UPv` and `@negate`/`@invert` modifiers).
fn uiadd3(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    if d.name.starts_with("uiadd3_64") {
        return Err(format!("the class {} is not lifted", d.name));
    }
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let xf = d.name.contains("_x__");
    let shape = d.name.rsplit("__").next().unwrap_or("");
    let urd = s(d, "URd", 63);
    let a = e.usrc(s(d, "URa", 63));
    let ra_neg = s(d, "URa@negate", 0) != 0;
    let ra_inv = s(d, "URa@invert", 0) != 0;
    let (b, rb_neg, rb_inv) = match shape {
        "URURUR_URURUR" => (
            e.usrc(s(d, "URb", 63)),
            s(d, "URb@negate", 0) != 0,
            s(d, "URb@invert", 0) != 0,
        ),
        "URsIUR_RIR" => (hex(s(d, "Sb", 0)), false, false),
        _ => return Err(format!("the operand shape {shape} of {}", d.name)),
    };
    let c = e.usrc(s(d, "URc", 63));
    let c_neg = s(d, "URc@negate", 0) != 0;
    let c_inv = s(d, "URc@invert", 0) != 0;
    let cout = s(d, "UPu", 7);
    let cout2 = s(d, "UPv", 7);
    let cin1 = if xf {
        Some((s(d, "UPp", 7), s(d, "UPp@not", 0) != 0))
    } else {
        None
    };
    let cin2 = if xf && has(d, "UPq") {
        Some((s(d, "UPq", 7), s(d, "UPq@not", 0) != 0))
    } else {
        None
    };

    let simple = !ra_neg && !ra_inv && !rb_neg && !rb_inv && !c_neg && !c_inv && cout == 7 && cout2 == 7 && !xf;
    if simple {
        if urd < 63 {
            let t = e.temp(Ty::B32);
            e.line(&format!("{g}add.u32 {t}, {a}, {b};"));
            e.line(&format!("{g}add.u32 %ur{urd}, {t}, {c};"));
        }
        return Ok(());
    }

    let qa = add_operand64(e, &a, ra_neg, ra_inv, &g);
    let qb = add_operand64(e, &b, rb_neg, rb_inv, &g);
    let qc = add_operand64(e, &c, c_neg, c_inv, &g);
    let t = e.temp(Ty::B64);
    let mut sum = e.temp(Ty::B64);
    e.line(&format!("{g}add.u64 {t}, {qa}, {qb};"));
    e.line(&format!("{g}add.u64 {sum}, {t}, {qc};"));
    for cin in [cin1, cin2].into_iter().flatten() {
        let (p, not) = cin;
        if p >= 7 && not {
            continue;
        }
        let ci = ucarry_in(e, p, not);
        let ci64 = e.temp(Ty::B64);
        e.line(&format!("{g}cvt.u64.u32 {ci64}, {ci};"));
        let t2 = e.temp(Ty::B64);
        e.line(&format!("{g}add.u64 {t2}, {sum}, {ci64};"));
        sum = t2;
    }
    if urd < 63 {
        e.line(&format!("{g}cvt.u32.u64 %ur{urd}, {sum};"));
    }
    if cout != 7 || cout2 != 7 {
        let hi = e.temp(Ty::B64);
        e.line(&format!("{g}shr.u64 {hi}, {sum}, 32;"));
        if cout != 7 && cout2 != 7 {
            let Some(pd) = e.upred(cout) else {
                return Err("a uniform carry-out to UPT".into());
            };
            let Some(pd2) = e.upred(cout2) else {
                return Err("a uniform carry-out to UPT".into());
            };
            let c1 = e.temp(Ty::Pred);
            let c2 = e.temp(Ty::Pred);
            e.line(&format!("{g}setp.ne.u64 {c1}, {hi}, 0;"));
            e.line(&format!("{g}setp.ge.u64 {c2}, {hi}, 2;"));
            e.line(&format!("{g}mov.pred {pd}, {c1};"));
            e.line(&format!("{g}mov.pred {pd2}, {c2};"));
        } else if cout != 7 {
            let Some(pd) = e.upred(cout) else {
                return Err("a uniform carry-out to UPT".into());
            };
            e.line(&format!("{g}setp.ne.u64 {pd}, {hi}, 0;"));
        } else {
            let Some(pd2) = e.upred(cout2) else {
                return Err("a uniform carry-out to UPT".into());
            };
            e.line(&format!("{g}setp.ge.u64 {pd2}, {hi}, 2;"));
        }
    }
    Ok(())
}

/// ULEA: the uniform-register `(URa << scale) + URb` (or `.HI`), with the carry out to `UPu`.
fn ulea(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let shape = d.name.rsplit("__").next().unwrap_or("").to_string();
    if shape == "RuIR_URIUR" && s(d, "sx32", 0) == 1 {
        // The high word of the sign-extended shift, plus an immediate: (i32)URa >> (32-scale),
        // + Sb — the `.SX32` reading of the pascal branch's LEA.HI.X.SX32 (the record's own
        // note: the high word of (sx(Ra) << scale) is Ra shifted right by 32 - scale).
        let urd = s(d, "URd", 63);
        if urd >= 63 {
            return Ok(());
        }
        let scale = s(d, "scaleU5", 0);
        if scale == 0 || scale >= 32 {
            return Err(format!("a uniform LEA with scale {scale}"));
        }
        let a = e.usrc(s(d, "URa", 63));
        let v = hex(s(d, "Sb", 0));
        let sh = e.temp(Ty::B32);
        e.line(&format!("{g}shr.s32 {sh}, {a}, {};", 32 - scale));
        e.line(&format!("{g}add.u32 %ur{urd}, {sh}, {v};"));
        return Ok(());
    }
    if shape != "URURUR_URURUR" {
        return Err(format!("the operand shape {shape} of {}", d.name));
    }
    let urd = s(d, "URd", 63);
    let scale = s(d, "scaleU5", 0);
    if scale == 0 || scale >= 32 {
        return Err(format!("a uniform LEA with scale {scale}"));
    }
    let hi = s(d, "hilo", 0) == 1;
    let xf = d.name.contains("_x_");
    let a = e.usrc(s(d, "URa", 63));
    let b = e.usrc(s(d, "URb", 63));
    let sh = e.temp(Ty::B32);
    if hi {
        let urc = s(d, "URc", 63);
        if urc < 63 {
            let lo_p = e.temp(Ty::B32);
            let hi_p = e.temp(Ty::B32);
            e.line(&format!("{g}shr.u32 {lo_p}, {a}, {};", 32 - scale));
            e.line(&format!("{g}shl.b32 {hi_p}, %ur{urc}, {scale};"));
            e.line(&format!("{g}or.b32 {sh}, {hi_p}, {lo_p};"));
        } else {
            e.line(&format!("{g}shr.u32 {sh}, {a}, {};", 32 - scale));
        }
    } else {
        e.line(&format!("{g}shl.b32 {sh}, {a}, {scale};"));
    }
    let pu = s(d, "UPu", 7);
    if pu != 7 {
        let Some(pd) = e.upred(pu) else {
            return Err("a uniform carry-out to UPT".into());
        };
        let qa = e.temp(Ty::B64);
        let qb = e.temp(Ty::B64);
        let mut q = e.temp(Ty::B64);
        e.line(&format!("{g}cvt.u64.u32 {qa}, {sh};"));
        e.line(&format!("{g}cvt.u64.u32 {qb}, {b};"));
        e.line(&format!("{g}add.u64 {q}, {qa}, {qb};"));
        if xf {
            let (p, not) = (s(d, "UPp", 7), s(d, "UPp@not", 0) != 0);
            if !(p >= 7 && not) {
                let ci = ucarry_in(e, p, not);
                let ci64 = e.temp(Ty::B64);
                e.line(&format!("{g}cvt.u64.u32 {ci64}, {ci};"));
                let q2 = e.temp(Ty::B64);
                e.line(&format!("{g}add.u64 {q2}, {q}, {ci64};"));
                q = q2;
            }
        }
        if urd < 63 {
            e.line(&format!("{g}cvt.u32.u64 %ur{urd}, {q};"));
        }
        let h = e.temp(Ty::B64);
        e.line(&format!("{g}shr.u64 {h}, {q}, 32;"));
        e.line(&format!("{g}setp.ne.u64 {pd}, {h}, 0;"));
        return Ok(());
    }
    if urd >= 63 {
        return Ok(());
    }
    if xf {
        let (p, not) = (s(d, "UPp", 7), s(d, "UPp@not", 0) != 0);
        if !(p >= 7 && not) {
            let sum = e.temp(Ty::B32);
            e.line(&format!("{g}add.u32 {sum}, {sh}, {b};"));
            let ci = ucarry_in(e, p, not);
            e.line(&format!("{g}add.u32 %ur{urd}, {sum}, {ci};"));
            return Ok(());
        }
    }
    e.line(&format!("{g}add.u32 %ur{urd}, {sh}, {b};"));
    Ok(())
}

/// PRMT: the byte permutation. The generic form (pmode IDX, the mode and selectors in the
/// immediate) passes through: PTX's `prmt.b32 d, a, b, c` takes the same encoding in its last
/// operand. The named modes (f4e, rc8, ...) map to PTX's own names.
fn prmt(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    if has(d, "Sb_offset") || has(d, "Sc_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let a = e.src(s(d, "Ra", 255));
    let c = if has(d, "Sc_bank") {
        e.bank32(&g, s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4)?
    } else if has(d, "URc") {
        e.usrc(s(d, "URc", 63))
    } else if has(d, "Sc") && !has(d, "Rc") {
        hex(s(d, "Sc", 0))
    } else {
        e.src(s(d, "Rc", 255))
    };
    let mode = s(d, "pmode", 0);
    let suffix = match mode {
        0 => String::new(),
        1 => ".f4e".to_string(),
        2 => ".b4e".to_string(),
        3 => ".rc8".to_string(),
        4 => ".ecl".to_string(),
        5 => ".ecr".to_string(),
        6 => ".rc16".to_string(),
        v => return Err(format!("a permutation mode {v}")),
    };
    let sel = if has(d, "Sb_bank") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else if has(d, "URb") {
        e.usrc(s(d, "URb", 63))
    } else if has(d, "Sb") && !has(d, "Rb") {
        hex(s(d, "Sb", 0))
    } else {
        e.src(s(d, "Rb", 255))
    };
    e.line(&format!("{g}prmt.b32{suffix} {dst}, {a}, {c}, {sel};"));
    Ok(())
}

/// Prepare a packed f16x2 operand in a `.b32` register with lane swizzle (`iswz`: 0 = H0_H1,
/// 2 = H0_H0, 3 = H1_H1; 1 = F32 refuses) and IEEE-754 `abs`/`neg` applied to both 16-bit lanes.
/// Always returns a register name (constants are moved into a temp) so PTX `*.f16x2` accepts it.
pub(crate) fn hsrc2(e: &mut Emitter, raw: &str, iswz: u32, abs: bool, neg: bool, g: &str) -> Result<String, String> {
    if raw == "0" {
        let t = e.temp(Ty::B32);
        let imm = if neg { "0x80008000" } else { "0" };
        e.line(&format!("{g}mov.b32 {t}, {imm};"));
        return Ok(t);
    }
    let mut v = match iswz {
        0 => raw.to_string(),
        2 => {
            let t = e.temp(Ty::B32);
            e.line(&format!("{g}prmt.b32 {t}, {raw}, 0, 0x1010;"));
            t
        }
        3 => {
            let t = e.temp(Ty::B32);
            e.line(&format!("{g}prmt.b32 {t}, {raw}, 0, 0x3232;"));
            t
        }
        v => return Err(format!("a half2 lane swizzle {v}")),
    };
    if abs && neg {
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}or.b32 {t}, {v}, 0x80008000;"));
        v = t;
    } else if abs {
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}and.b32 {t}, {v}, 0x7fff7fff;"));
        v = t;
    } else if neg {
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}xor.b32 {t}, {v}, 0x80008000;"));
        v = t;
    }
    Ok(v)
}

/// The operand names an f16x2 source may take: the register, the uniform register, the constant
/// bank (whose fields are prefixed), and the packed-halves immediate.
struct HOps {
    reg: &'static str,
    ureg: &'static str,
    bank: &'static str,
    imm_lo: &'static str,
    imm_hi: &'static str,
    /// The swizzle fields, most specific first (a class may name one of several aliases).
    swz: &'static [&'static str],
}

const RA2: HOps = HOps {
    reg: "Ra",
    ureg: "URa",
    bank: "Sa",
    imm_lo: "Sa",
    imm_hi: "Sa1",
    swz: &["iswzA"],
};
const RB2: HOps = HOps {
    reg: "Rb",
    ureg: "URb",
    bank: "Sb",
    imm_lo: "Sb",
    imm_hi: "Sb1",
    swz: &["iswzB"],
};
const RB2_AS_C: HOps = HOps {
    reg: "Rb",
    ureg: "URb",
    bank: "Sb",
    imm_lo: "Sb",
    imm_hi: "Sb1",
    swz: &["iswzB", "iswzC_as_B"],
};
const RC2: HOps = HOps {
    reg: "Rc",
    ureg: "URc",
    bank: "Sc",
    imm_lo: "Sc",
    imm_hi: "Sc1",
    swz: &["iswzC", "iswzB_as_C"],
};
const RC2_AS_B: HOps = HOps {
    reg: "Rc",
    ureg: "URc",
    bank: "Sc",
    imm_lo: "Sc",
    imm_hi: "Sc1",
    swz: &["iswzB_as_C", "iswzB"],
};

/// Read an f16x2 operand from a register, uniform register, constant bank, or packed half2 immediate.
fn h_op(e: &mut Emitter, d: &Decoded, ops: &HOps, g: &str) -> Result<String, String> {
    let reg_name = ops.reg;
    let ureg_name = ops.ureg;
    let bank_prefix = ops.bank;
    if has(d, &format!("{bank_prefix}_offset")) {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let swz = ops.swz.iter().find(|&&k| has(d, k)).map_or(0, |&k| s(d, k, 0));
    if has(d, reg_name) {
        let raw = e.src(s(d, reg_name, 255));
        let abs = s(d, &format!("{reg_name}@absolute"), 0) != 0;
        let neg = s(d, &format!("{reg_name}@negate"), 0) != 0;
        hsrc2(e, &raw, swz, abs, neg, g)
    } else if has(d, ureg_name) {
        let raw = e.usrc(s(d, ureg_name, 63));
        let abs = s(d, &format!("{ureg_name}@absolute"), 0) != 0;
        let neg = s(d, &format!("{ureg_name}@negate"), 0) != 0;
        hsrc2(e, &raw, swz, abs, neg, g)
    } else if has(d, &format!("{bank_prefix}_bank")) {
        let raw = e.bank32(
            g,
            s(d, &format!("{bank_prefix}_bank"), 0),
            s(d, &format!("{bank_prefix}_addr"), 0) * 4,
        )?;
        let abs = s(d, &format!("{bank_prefix}@absolute"), 0) != 0;
        let neg = s(d, &format!("{bank_prefix}@negate"), 0) != 0;
        hsrc2(e, &raw, swz, abs, neg, g)
    } else if has(d, ops.imm_lo) {
        let lo = s(d, ops.imm_lo, 0) & 0xffff;
        let hi = s(d, ops.imm_hi, lo) & 0xffff;
        let packed = (hi << 16) | lo;
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}mov.b32 {t}, 0x{packed:08x};"));
        Ok(t)
    } else {
        Err(format!("a half2 source operand ({reg_name}) in {}", d.name))
    }
}

/// Widen the low f16 lane of a `.b32` register into an `.f32` temporary.
fn h_lo_to_f32(e: &mut Emitter, src: &str, g: &str) -> String {
    let half = e.temp(Ty::B16);
    let f = e.temp(Ty::F32);
    e.line(&format!("{g}cvt.u16.u32 {half}, {src};"));
    e.line(&format!("{g}cvt.f32.f16 {f}, {half};"));
    f
}

/// HADD2: the half2 add, in both F16_V2 and F32-widened output forms, with lane swizzles and
/// source abs/neg modifiers.
fn hadd2(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    if s(d, "ftz", 0) != 0 {
        return Err("a half2 add with flush-to-zero".into());
    }
    let ofmt = s(d, "ofmt", 0);
    let sat = if s(d, "sat", 0) != 0 { ".sat" } else { "" };
    let a = h_op(e, d, &RA2, &g)?;
    let c = h_op(e, d, &RC2_AS_B, &g)?;
    match ofmt {
        0 => {
            e.line(&format!("{g}add.rn.f16x2{sat} {dst}, {a}, {c};"));
        }
        1 => {
            let fa = h_lo_to_f32(e, &a, &g);
            let fc = h_lo_to_f32(e, &c, &g);
            let f = e.temp(Ty::F32);
            e.line(&format!("{g}add.rn{sat}.f32 {f}, {fa}, {fc};"));
            e.line(&format!("{g}mov.b32 {dst}, {f};"));
        }
        v => return Err(format!("an HADD2 output format {v}")),
    }
    Ok(())
}

/// VOTE / VOTEU: the warp-wide reductions (`vote_` writes `Rd` and `Pu`; `voteu_` writes `URd`
/// and `UPu`). In sm_75 SASS, the register destination (`Rd`/`URd`) always receives the 32-bit
/// ballot mask (`vote.ballot.b32`) regardless of `voteop`, while `voteop` (0=ALL, 1=ANY, 2=EQ)
/// chooses the reduction predicate written to `Pu`/`UPu` (`vote.all/any/uni.pred`).
fn vote(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let uniform = d.name == "voteu_";
    let op = s(d, "voteop", 0);
    let pred_kind = match op {
        0 => "all",
        1 => "any",
        2 => "uni",
        v => return Err(format!("a vote operation {v}")),
    };
    let pp = s(d, "Pp", 7);
    let input = match e.pred(pp) {
        None => {
            let v = if s(d, "Pp@not", 0) != 0 { 0 } else { 1 };
            let t = e.temp(Ty::Pred);
            e.line(&format!("setp.eq.u32 {t}, {v}, 1;"));
            t
        }
        Some(p) => {
            if s(d, "Pp@not", 0) != 0 {
                let t = e.temp(Ty::Pred);
                e.line(&format!("not.pred {t}, {p};"));
                t
            } else {
                p
            }
        }
    };
    let reg_dst = if uniform {
        let urd = s(d, "URd", 63);
        if urd >= 63 { None } else { Some(format!("%ur{urd}")) }
    } else {
        e.dst(s(d, "Rd", 255))
    };
    if let Some(dst) = reg_dst {
        e.line(&format!("{g}vote.ballot.b32 {dst}, {input};"));
    }
    let pd = if uniform {
        e.upred(s(d, "UPu", 7))
    } else {
        e.pred(s(d, "Pu", 7))
    };
    if let Some(pd) = pd {
        e.line(&format!("{g}vote.{pred_kind}.pred {pd}, {input};"));
    }
    Ok(())
}

/// LDC: a constant-bank read through a register or at a static offset beyond what the MOV and
/// IMAD forms carry. Static sub-word and word reads of banks 0 and 2 go through the mirrors;
/// reads of bank 4 are the device-launch state and refuse (a device-side launch cannot be
/// reproduced); a dynamic read of bank 0 has no meaning (the parameters are fixed).
fn ldc(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let (ty, size) = mem_type(s(d, "sz", 4))?;
    let signed = matches!(s(d, "sz", 4), 1 | 3);
    let bank = s(d, "Sa_bank", 0);
    let off = ra_offset(d);
    let dyn_reg = s(d, "Ra", 255);
    let Some(dst) = e.dst(rd) else {
        return Ok(());
    };
    if bank == 4 {
        // The device-launch state: a reported trap (the kernel is given; the path that reads
        // this stops loudly), as the multimem treatment of the Volta line does.
        let v = e.reported_trap(
            &g,
            "a read of the device-launch state in constant bank 4 (a device-side launch)",
        );
        let Some(dst) = e.dst(rd) else {
            return Ok(());
        };
        e.line(&format!("{g}mov.b32 {dst}, {v};"));
        return Ok(());
    }
    let (value, is64) = if dyn_reg >= 255 {
        // Static: the mirrors carry it.
        match size {
            1 | 2 => {
                let v = e.bank_sub(&g, bank, off as u32, size, signed)?;
                (v, false)
            }
            4 => (e.bank32(&g, bank, off as u32)?, false),
            8 => (e.bank64(&g, bank, off as u32)?, true),
            _ => return Err(format!("a constant load of size {size}")),
        }
    } else {
        let dyn_src = e.src(dyn_reg);
        load_const_dynamic(e, &g, bank, off, &dyn_src, ty, size)?
    };
    if is64 {
        let q = e.temp(Ty::B64);
        e.line(&format!("{g}mov.b64 {q}, {value};"));
        e.put_pair(rd, &q, &g);
    } else {
        e.line(&format!("{g}mov.b32 {dst}, {value};"));
    }
    Ok(())
}

/// ULOP3: the uniform-register LOP3, with the predicate destination and input of the same
/// kind. The truth table passes through, as the ordinary LOP3's does.
fn ulop3(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let urd = s(d, "URd", 63);
    let upu = s(d, "UPu", 7);
    let upp = s(d, "UPp", 7);
    let upp_not = s(d, "UPp@not", 0) != 0;
    let pop = s(d, "pop", 0);
    let lut = s(d, "imm8", 0);
    let a = e.usrc(s(d, "URa", 63));
    let b = if has(d, "Sb_bank") {
        e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?
    } else if has(d, "Sb") {
        let t = e.temp(Ty::B32);
        e.line(&format!("mov.b32 {t}, {};", hex(s(d, "Sb", 0))));
        t
    } else {
        e.usrc(s(d, "URb", 63))
    };
    let c = e.usrc(s(d, "URc", 63));
    if upu != 7 {
        let Some(pd) = e.upred(upu) else {
            return Err("a uniform predicate write to UPT".into());
        };
        let res = e.temp(Ty::B32);
        e.line(&format!("{g}lop3.b32 {res}, {a}, {b}, {c}, {};", hex(lut)));
        if urd < 63 {
            e.line(&format!("{g}mov.b32 %ur{urd}, {res};"));
        }
        let nz = e.temp(Ty::Pred);
        e.line(&format!("{g}setp.ne.s32 {nz}, {res}, 0;"));
        let input = e.upred(upp);
        match (input, upp_not, pop) {
            (None, _, 0) => e.line(&format!("{g}mov.pred {pd}, {nz};")),
            (None, false, 1) => e.line(&format!("{g}mov.pred {pd}, {nz};")),
            (None, true, 1) => e.line(&format!("{g}setp.eq.u32 {pd}, 1, 0;")),
            (Some(p), _, 0) => {
                let p = if upp_not {
                    let t = e.temp(Ty::Pred);
                    e.line(&format!("not.pred {t}, {p};"));
                    t
                } else {
                    p
                };
                e.line(&format!("{g}or.pred {pd}, {nz}, {p};"));
            }
            (Some(p), _, 1) => {
                let p = if upp_not {
                    let t = e.temp(Ty::Pred);
                    e.line(&format!("not.pred {t}, {p};"));
                    t
                } else {
                    p
                };
                e.line(&format!("{g}and.pred {pd}, {nz}, {p};"));
            }
            (_, _, p) => return Err(format!("a predicate combine mode {p}")),
        }
        return Ok(());
    }
    if urd >= 63 {
        return Ok(());
    }
    e.line(&format!("{g}lop3.b32 %ur{urd}, {a}, {b}, {c}, {};", hex(lut)));
    Ok(())
}

/// UISETP: the uniform-register integer comparison, writing a uniform predicate. When `.EX`
/// (`ex != 0`), extends a 64-bit comparison using carry-in `UPr` (with `UPr@not`).
fn uisetp(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let pu = e.upred(s(d, "UPu", 7));
    let pv = e.upred(s(d, "UPv", 7));
    if pu.is_none() && pv.is_none() {
        return Ok(());
    }
    let unsigned = s(d, "fmt", 0) == 0;
    let ty = if unsigned { ".u32" } else { ".s32" };
    let a = e.usrc(s(d, "URa", 63));
    let b = if has(d, "Sb") {
        hex(s(d, "Sb", 0))
    } else {
        e.usrc(s(d, "URb", 63))
    };
    let ex = s(d, "ex", 0) != 0;
    let t = if ex {
        let pr = s(d, "UPr", 7);
        let pr_not = s(d, "UPr@not", 0) != 0;
        let carry_in = match e.upred(pr) {
            None => {
                let c = e.temp(Ty::Pred);
                let v = if pr_not { 0 } else { 1 };
                e.line(&format!("{g}setp.eq.u32 {c}, {v}, 1;"));
                c
            }
            Some(p) => {
                if pr_not {
                    let c = e.temp(Ty::Pred);
                    e.line(&format!("{g}not.pred {c}, {p};"));
                    c
                } else {
                    p
                }
            }
        };
        let icmp = s(d, "icmp", 0);
        match icmp {
            2 => {
                let eq = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp.eq{ty} {eq}, {a}, {b};"));
                e.line(&format!("{g}and.pred {res}, {eq}, {carry_in};"));
                res
            }
            5 => {
                let ne = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp.ne{ty} {ne}, {a}, {b};"));
                e.line(&format!("{g}or.pred {res}, {ne}, {carry_in};"));
                res
            }
            1 | 3 => {
                let lt_op = if unsigned { ".lo" } else { ".lt" };
                let lt = e.temp(Ty::Pred);
                let eq = e.temp(Ty::Pred);
                let andp = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp{lt_op}{ty} {lt}, {a}, {b};"));
                e.line(&format!("{g}setp.eq{ty} {eq}, {a}, {b};"));
                e.line(&format!("{g}and.pred {andp}, {eq}, {carry_in};"));
                e.line(&format!("{g}or.pred {res}, {lt}, {andp};"));
                res
            }
            4 | 6 => {
                let gt_op = if unsigned { ".hi" } else { ".gt" };
                let gt = e.temp(Ty::Pred);
                let eq = e.temp(Ty::Pred);
                let andp = e.temp(Ty::Pred);
                let res = e.temp(Ty::Pred);
                e.line(&format!("{g}setp{gt_op}{ty} {gt}, {a}, {b};"));
                e.line(&format!("{g}setp.eq{ty} {eq}, {a}, {b};"));
                e.line(&format!("{g}and.pred {andp}, {eq}, {carry_in};"));
                e.line(&format!("{g}or.pred {res}, {gt}, {andp};"));
                res
            }
            code => return Err(format!("an integer comparator {code}")),
        }
    } else {
        let cmp = icmp_suffix(s(d, "icmp", 0), unsigned)?;
        let t = e.temp(Ty::Pred);
        e.line(&format!("{g}setp{cmp}{ty} {t}, {a}, {b};"));
        t
    };
    let ucombine = |e: &mut Emitter, nz: String, pd: String| -> Result<(), String> {
        let bop = s(d, "bop", 0);
        let p = s(d, "UPp", 7);
        let not = s(d, "UPp@not", 0) != 0;
        let input = e.upred(p);
        match (input, not) {
            (None, false) => match bop {
                0 => e.line(&format!("{g}mov.pred {pd}, {nz};")),
                1 => e.line(&format!("{g}setp.eq.u32 {pd}, 1, 1;")),
                2 => e.line(&format!("{g}not.pred {pd}, {nz};")),
                b => return Err(format!("a boolean operation {b}")),
            },
            (None, true) => match bop {
                0 => e.line(&format!("{g}setp.eq.u32 {pd}, 1, 0;")),
                1 | 2 => e.line(&format!("{g}mov.pred {pd}, {nz};")),
                b => return Err(format!("a boolean operation {b}")),
            },
            (Some(pr), _) => {
                let pr = if not {
                    let t2 = e.temp(Ty::Pred);
                    e.line(&format!("not.pred {t2}, {pr};"));
                    t2
                } else {
                    pr
                };
                match bop {
                    0 => e.line(&format!("{g}and.pred {pd}, {nz}, {pr};")),
                    1 => e.line(&format!("{g}or.pred {pd}, {nz}, {pr};")),
                    2 => e.line(&format!("{g}xor.pred {pd}, {nz}, {pr};")),
                    b => return Err(format!("a boolean operation {b}")),
                }
            }
        }
        Ok(())
    };
    match (pu, pv) {
        (Some(pd), None) => ucombine(e, t, pd),
        (None, Some(pdv)) => {
            let nt = e.temp(Ty::Pred);
            e.line(&format!("{g}not.pred {nt}, {t};"));
            ucombine(e, nt, pdv)
        }
        (Some(pd), Some(pdv)) => {
            let nt = e.temp(Ty::Pred);
            e.line(&format!("{g}not.pred {nt}, {t};"));
            let t1 = e.temp(Ty::Pred);
            let t2 = e.temp(Ty::Pred);
            ucombine(e, t, t1.clone())?;
            ucombine(e, nt, t2.clone())?;
            e.line(&format!("{g}mov.pred {pd}, {t1};"));
            e.line(&format!("{g}mov.pred {pdv}, {t2};"));
            Ok(())
        }
        (None, None) => Ok(()),
    }
}

/// FMNMX: the float minimum or maximum with an immediate second operand; the predicate chooses
/// the maximum, as IMNMX's does.
fn fmnmx(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let f = ftz(d)?;
    let a = e.fsrc(
        s(d, "Ra", 255),
        s(d, "Ra@absolute", 0) != 0,
        s(d, "Ra@negate", 0) != 0,
        32,
        &g,
    )?;
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let b = if has(d, "Rb") {
        e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "URb") {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "Sb_bank") {
        let t = e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?;
        e.fsrc_of(&t, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, 32, &g)?
    } else if has(d, "Sb") {
        let bits = s(d, "Sb", 0);
        let bits = if s(d, "Sb@negate", 0) != 0 {
            bits ^ 0x8000_0000
        } else {
            bits
        };
        hexf32(bits)
    } else {
        return Err(format!("a float source operand in {}", d.name));
    };
    let (mn, mx) = (e.temp(Ty::F32), e.temp(Ty::F32));
    e.line(&format!("{g}min.f32{f} {mn}, {a}, {b};"));
    e.line(&format!("{g}max.f32{f} {mx}, {a}, {b};"));
    let Some(dst) = e.dst(rd) else {
        return Ok(());
    };
    let pp = s(d, "Pp", 7);
    match e.pred(pp) {
        None => {
            let v = if s(d, "Pp@not", 0) != 0 { mx } else { mn };
            e.line(&format!("{g}mov.b32 {dst}, {v};"));
        }
        Some(p) => {
            let p = if s(d, "Pp@not", 0) != 0 {
                let t = e.temp(Ty::Pred);
                e.line(&format!("not.pred {t}, {p};"));
                t
            } else {
                p
            };
            e.line(&format!("{g}selp.b32 {dst}, {mx}, {mn}, {p};"));
        }
    }
    Ok(())
}

/// P2R: the predicates packed into a register. `Rd = (Ra & ~mask) | (bits of Pr at the mask's
/// positions)`, the mask in the immediate (one bit per predicate, PT's bit reads 1).
fn p2r(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    let mask = s(d, "Sb", 0) & 0xff;
    let src = e.src(s(d, "Ra", 255));
    // Start from Ra with the mask's bits cleared.
    let cleared = e.temp(Ty::B32);
    e.line(&format!(
        "{g}lop3.b32 {cleared}, {src}, {}, 0, 0x2a;",
        hex(!mask & 0xff)
    ));
    // Each selected predicate's bit.
    let mut acc = cleared;
    for bit in 0..7 {
        if mask & (1 << bit) == 0 {
            continue;
        }
        let Some(p) = e.pred(bit as u32) else {
            continue;
        };
        let one = e.temp(Ty::B32);
        e.line(&format!("{g}selp.b32 {one}, 1, 0, {p};"));
        let shifted = e.temp(Ty::B32);
        e.line(&format!("{g}shl.b32 {shifted}, {one}, {bit};"));
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}or.b32 {t}, {acc}, {shifted};"));
        acc = t;
    }
    if mask & 0x80 != 0 {
        // PT reads 1.
        let one = e.temp(Ty::B32);
        e.line(&format!("{g}mov.b32 {one}, {};", hex(1 << 7)));
        let t = e.temp(Ty::B32);
        e.line(&format!("{g}or.b32 {t}, {acc}, {one};"));
        acc = t;
    }
    e.line(&format!("{g}mov.b32 {dst}, {acc};"));
    Ok(())
}

/// FCHK: the division range check of the compiler's fast path. The lift forces the predicate to
/// "out of range", so the division always takes the accurate slow path — the same choice safe
/// mode makes where an approximation cannot be reproduced, and a correct one (the slow path is
/// the IEEE-correct sequence the code carries).
fn fchk(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(pd) = e.pred(s(d, "Pu", 7)) else {
        return Ok(());
    };
    e.line(&format!("{g}setp.eq.u32 {pd}, 1, 0;"));
    Ok(())
}

/// PLOP3 (two outputs): the predicate logic `Pu = uimm8(Pp, Pq, Pr)` and `Pv = vimm8(...)`,
/// the truth table of the same shape LOP3's is (bit index = a + 2b + 4c over the three inputs,
/// the pass-through of which the GPU comparison of the lifted corpora checks). Each output is
/// the OR of the minterms its table's bits name; the inputs' inversions are applied first. The
/// corpus writes one output (Pv is PT) with the tables 0x80 (Pp AND Pq AND Pr) and 0xa8
/// (Pp AND (Pq OR Pr)).
fn plop3(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    if !has(d, "uimm8") {
        return Err(format!("an unsupported PLOP3 form {}", d.name));
    }
    let g = e.guard(d);
    // Input truth-table bit positions in NVIDIA SASS (same convention as LOP3.LUT):
    //   Pp (index 0) = bit 2 (0xF0), Pq (index 1) = bit 1 (0xCC), Pr/UPr (index 2) = bit 0 (0xAA).
    let in_p = (e.pred(s(d, "Pp", 7)), s(d, "Pp@not", 0) != 0);
    let in_q = (e.pred(s(d, "Pq", 7)), s(d, "Pq@not", 0) != 0);
    let in_r = if has(d, "UPr") {
        (e.upred(s(d, "UPr", 7)), s(d, "UPr@not", 0) != 0)
    } else {
        (e.pred(s(d, "Pr", 7)), s(d, "Pr@not", 0) != 0)
    };
    let ins = [in_p, in_q, in_r];

    enum Term {
        False,
        True,
        Expr(String),
    }

    // A minterm: the AND of the inputs at the values `combo` names. Check constant inputs first so
    // a contradicting constant short-circuits to False without emitting dead instructions.
    let term = |e: &mut Emitter, combo: usize, g: &str| -> Term {
        for (idx, (p, not)) in ins.iter().enumerate() {
            let want = (combo >> (2 - idx)) & 1 == 1;
            if p.is_none() && *not == want {
                return Term::False;
            }
        }
        let mut acc: Option<String> = None;
        for (idx, (p, not)) in ins.iter().enumerate() {
            let want = (combo >> (2 - idx)) & 1 == 1;
            let Some(pr) = p else {
                continue;
            };
            // Input signal is `val = if *not { !pr } else { pr }`; matching `val == want` needs
            // `!pr` iff `*not == want`.
            let inverted = *not == want;
            let v = if inverted {
                let t = e.temp(Ty::Pred);
                e.line(&format!("{g}not.pred {t}, {pr};"));
                t
            } else {
                pr.clone()
            };
            acc = Some(match acc {
                None => v,
                Some(a) => {
                    let t = e.temp(Ty::Pred);
                    e.line(&format!("{g}and.pred {t}, {a}, {v};"));
                    t
                }
            });
        }
        match acc {
            None => Term::True,
            Some(expr) => Term::Expr(expr),
        }
    };

    let eval_table = |e: &mut Emitter, table: u32, g: &str| -> Term {
        let mut acc: Option<String> = None;
        for combo in 0..8usize {
            if table & (1 << combo) == 0 {
                continue;
            }
            match term(e, combo, g) {
                Term::False => {}
                Term::True => return Term::True,
                Term::Expr(m) => {
                    acc = Some(match acc {
                        None => m,
                        Some(a) => {
                            let t = e.temp(Ty::Pred);
                            e.line(&format!("{g}or.pred {t}, {a}, {m};"));
                            t
                        }
                    });
                }
            }
        }
        match acc {
            None => Term::False,
            Some(expr) => Term::Expr(expr),
        }
    };

    let pu_dst = e.pred(s(d, "Pu", 7));
    let pv_dst = if has(d, "Pv") { e.pred(s(d, "Pv", 7)) } else { None };
    let val_u = pu_dst.as_ref().map(|_| eval_table(e, s(d, "uimm8", 0), &g));
    let mut val_v = pv_dst.as_ref().map(|_| eval_table(e, s(d, "vimm8", 0), &g));

    // If both Pu and Pv are written and Pv's expression refers directly to Pu's destination
    // predicate register, snapshot it into a temp before Pu overwrites it.
    if let (Some(pu), Some(Term::Expr(v_reg))) = (&pu_dst, &mut val_v)
        && v_reg == pu
    {
        let snap = e.temp(Ty::Pred);
        e.line(&format!("{g}mov.pred {snap}, {v_reg};"));
        *v_reg = snap;
    }

    let write_out = |e: &mut Emitter, pd: &str, val: Term, g: &str| match val {
        Term::False => e.line(&format!("{g}setp.eq.u32 {pd}, 1, 0;")),
        Term::True => e.line(&format!("{g}setp.eq.u32 {pd}, 1, 1;")),
        Term::Expr(t) => e.line(&format!("{g}mov.pred {pd}, {t};")),
    };
    if let (Some(pd), Some(val)) = (pu_dst, val_u) {
        write_out(e, &pd, val, &g);
    }
    if let (Some(pd), Some(val)) = (pv_dst, val_v) {
        write_out(e, &pd, val, &g);
    }
    Ok(())
}

/// STL/LDL: the thread's local memory (register spills and addressable frame slots). The ABI:
/// `c[0x0][0x28]` is the top of the thread's local stack, the prologue computes the frame
/// pointer `R1 = c[0x0][0x28] - frame_size` (the `IADD3 R1, R1, -0x20` of the G1 corpus), and
/// an access `[Rn + imm]` names the byte `V = Rn + imm` of that stack: the frame counts from
/// the frame pointer down, which puts the kernel's frame — and, when a call-copied function
/// subtracts its own frame size from R1, its frame below — in
/// `[c[0x0][0x28] - frame, c[0x0][0x28])`. The lift reads `c[0x0][0x28]` as zero, so a lifted
/// register holds `V - c[0x0][0x28]`, and the offset in the declared window (`lwin_k{i}`, its
/// size covering the kernel's frame and the frames of its call-copied functions) is
/// `V + local_size`, wrapped at 32 bits. The sum rides in the one `add.u32` (the wrap is the
/// arithmetic: `0xFFFFFFE0 + 0x38` is `0x18`), then the byte offset is the address. Static
/// spills (`[R1+0x18]`) and the dynamic indexing of the trig slow path (`IMAD R14, R0, 0x4,
/// R1`, then `LDL [R14+-0x4]` with its negative immediate) take the one rule. A uniform
/// register as the base is a different beast and refuses; so does a local access in a kernel
/// whose declared frame is 0 (the depot the access names would not exist).
fn local(e: &mut Emitter, d: &Decoded, load: bool) -> Result<(), String> {
    if d.name.contains("uniform") {
        return Err("a uniform-addressed local access".into());
    }
    let g = e.guard(d);
    let (ty, size) = mem_type(s(d, "sz", 4))?;
    let off = ra_offset(d);
    let ra = s(d, "Ra", 255);
    let frame = i64::from(e.kernel.local_size);
    if frame == 0 {
        return Err("a local access in a kernel whose frame is 0".into());
    }
    let disp = (off + frame) as u32;
    let base = e.local_base();
    let addr = e.temp(Ty::B32);
    if ra >= 255 {
        e.line(&format!("add.u32 {addr}, {base}, 0x{disp:x};"));
    } else {
        let slot = e.temp(Ty::B32);
        e.line(&format!("add.u32 {slot}, {}, 0x{disp:x};", e.src(ra)));
        e.line(&format!("add.u32 {addr}, {base}, {slot};"));
    }
    let aop = format!("[{addr}]");
    if load {
        let rd = s(d, "Rd", 255);
        match size {
            1 | 2 | 4 => {
                let Some(dst) = e.dst(rd) else { return Ok(()) };
                e.line(&format!("{g}ld.local.{ty} {dst}, {aop};"));
            }
            8 => {
                let t = e.temp(Ty::B64);
                e.line(&format!("{g}ld.local.b64 {t}, {aop};"));
                e.put_pair(rd, &t, &g);
            }
            16 => {
                let rd = s(d, "Rd", 255);
                if rd > 251 {
                    return Err("a 128-bit local load to a pair ending at RZ".into());
                }
                e.line(&format!(
                    "{g}ld.local.v4.b32 {{%r{rd}, %r{}, %r{}, %r{}}}, {aop};",
                    rd + 1,
                    rd + 2,
                    rd + 3
                ));
            }
            _ => return Err("a local load size".into()),
        }
    } else {
        let rb = s(d, "Rb", 255);
        match size {
            1 | 2 | 4 => e.line(&format!("{g}st.local.{ty} {aop}, {};", e.src(rb))),
            8 => {
                let v = e.pair(rb);
                e.line(&format!("{g}st.local.b64 {aop}, {v};"));
            }
            16 => {
                if rb >= 252 {
                    return Err("a 128-bit local store from a pair ending at RZ".into());
                }
                e.line(&format!(
                    "{g}st.local.v4.b32 {aop}, {{%r{rb}, %r{}, %r{}, %r{}}};",
                    rb + 1,
                    rb + 2,
                    rb + 3
                ));
            }
            _ => return Err("a local store size".into()),
        }
    }
    Ok(())
}

/// DFMA's remaining shapes: `RRC_RRC` (register × register + bank) and `RsIR_RIR`
/// (register × f64 immediate + register).
fn dfma_more(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let name = d.name;
    let rd = s(d, "Rd", 255);
    let rnd = rnd1(s(d, "rnd", 0))?;
    let a = e.fsrc(
        s(d, "Ra", 255),
        s(d, "Ra@absolute", 0) != 0,
        s(d, "Ra@negate", 0) != 0,
        64,
        &g,
    )?;
    let r = e.temp(Ty::F64);
    if name.starts_with("dfma__RRC_RRC") {
        // (the guard g is threaded for the bank read below)
        let b = e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            64,
            &g,
        )?;
        let q = e.bank64(&g, s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4)?;
        let c = e.fsrc_of(&q, false, s(d, "Sc@negate", 0) != 0, 64, &g)?;
        e.line(&format!("{g}fma{rnd}.f64 {r}, {a}, {b}, {c};"));
    } else {
        // RsIR_RIR: the f64 immediate is the SECOND factor, Rc the addend.
        let bits = s(d, "Sb", 0);
        let bits = if s(d, "Sb@negate", 0) != 0 {
            bits ^ 0x8000_0000
        } else {
            bits
        };
        let imm = hexf64(bits);
        let c = e.fsrc(
            s(d, "Rc", 255),
            s(d, "Rc@absolute", 0) != 0,
            s(d, "Rc@negate", 0) != 0,
            64,
            &g,
        )?;
        e.line(&format!("{g}fma{rnd}.f64 {r}, {a}, {imm}, {c};"));
    }
    e.put_float(rd, &r, 64, &g);
    Ok(())
}

/// DSETP's register-bank form (dsetp__RRC_RC): the second operand is the bank value.
fn dsetp_bank(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(pd) = e.pred(s(d, "Pu", 7)) else {
        return Ok(());
    };
    let code = s(d, "test", 0);
    let cmp = fcmp_suffix(code)?;
    let a = e.fsrc(
        s(d, "Ra", 255),
        s(d, "Ra@absolute", 0) != 0,
        s(d, "Ra@negate", 0) != 0,
        64,
        &g,
    )?;
    let q = e.bank64(&g, s(d, "Sc_bank", 0), s(d, "Sc_addr", 0) * 4)?;
    let b = e.fsrc_of(&q, false, s(d, "Sc@negate", 0) != 0, 64, &g)?;
    let t = e.temp(Ty::Pred);
    e.line(&format!("{g}setp{cmp}.f64 {t}, {a}, {b};"));
    e.combine(t, pd, d, &g)
}

/// FSET: the float compare to a REGISTER (0/1), as ISETP is for integers. The bf (bfloat)
/// modifier has no PTX form on this target and is refused.
fn fset(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    if s(d, "bf", 0) != 0 {
        return Err("a float compare in the bfloat form".into());
    }
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    let cmp = fcmp_suffix(s(d, "fcomp", 0))?;
    let f = ftz(d)?;
    let a = e.fsrc(
        s(d, "Ra", 255),
        s(d, "Ra@absolute", 0) != 0,
        s(d, "Ra@negate", 0) != 0,
        32,
        &g,
    )?;
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let b = if has(d, "Rb") {
        e.fsrc(
            s(d, "Rb", 255),
            s(d, "Rb@absolute", 0) != 0,
            s(d, "Rb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "URb") {
        e.ufsrc(
            s(d, "URb", 63),
            s(d, "URb@absolute", 0) != 0,
            s(d, "URb@negate", 0) != 0,
            32,
            &g,
        )?
    } else if has(d, "Sb_bank") {
        let t = e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0) * 4)?;
        e.fsrc_of(&t, s(d, "Sb@absolute", 0) != 0, s(d, "Sb@negate", 0) != 0, 32, &g)?
    } else if has(d, "Sb") {
        let bits = s(d, "Sb", 0);
        let bits = if s(d, "Sb@negate", 0) != 0 {
            bits ^ 0x8000_0000
        } else {
            bits
        };
        hexf32(bits)
    } else {
        return Err(format!("a float source operand in {}", d.name));
    };
    let t = e.temp(Ty::Pred);
    e.line(&format!("{g}setp{cmp}{f}.f32 {t}, {a}, {b};"));
    // Rd = (compare) bop Pp, then 0/1.
    let r = e.temp(Ty::Pred);
    let bop = s(d, "bop", 0);
    let p = s(d, "Pp", 7);
    let not = s(d, "Pp@not", 0) != 0;
    let input = e.pred(p);
    match (input, not) {
        (None, false) => match bop {
            0 => e.line(&format!("{g}mov.pred {r}, {t};")),
            1 => e.line(&format!("{g}setp.eq.u32 {r}, 1, 1;")),
            2 => e.line(&format!("{g}not.pred {r}, {t};")),
            b => return Err(format!("a boolean operation {b}")),
        },
        (None, true) => match bop {
            0 => e.line(&format!("{g}setp.eq.u32 {r}, 1, 0;")),
            1 | 2 => e.line(&format!("{g}mov.pred {r}, {t};")),
            b => return Err(format!("a boolean operation {b}")),
        },
        (Some(pr), _) => {
            let pr = if not {
                let t2 = e.temp(Ty::Pred);
                e.line(&format!("not.pred {t2}, {pr};"));
                t2
            } else {
                pr
            };
            match bop {
                0 => e.line(&format!("{g}and.pred {r}, {t}, {pr};")),
                1 => e.line(&format!("{g}or.pred {r}, {t}, {pr};")),
                2 => e.line(&format!("{g}xor.pred {r}, {t}, {pr};")),
                b => return Err(format!("a boolean operation {b}")),
            }
        }
    }
    e.line(&format!("{g}selp.b32 {dst}, 1, 0, {r};"));
    Ok(())
}

/// MEMBAR: the memory fence. PTX's `membar.cta/gl` — the `fence` instruction
/// requires .target sm_70 and does not exist on Pascal (found on the torch wheel's
/// reduction kernels); the classic `membar` runs on every generation and carries the
/// same scope.
fn membar(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let sco = s(d, "sco", 0);
    let scope = match sco {
        0 => ".cta",
        1 => ".gl",
        2 => ".gl",
        3 => ".gl",
        v => return Err(format!("a memory fence scope {v}")),
    };
    e.line(&format!("{g}membar{scope};"));
    Ok(())
}

/// UPRMT: the uniform-register byte permutation (the generic form, as PRMT's).
fn uprmt(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.uguard_of(s(d, "UPg", 7), s(d, "UPg@not", 0));
    let urd = s(d, "URd", 63);
    if urd >= 63 {
        return Ok(());
    }
    let a = e.usrc(s(d, "URa", 63));
    let c = e.usrc(s(d, "URc", 63));
    let mode = s(d, "pmode", 0);
    let suffix = match mode {
        0 => String::new(),
        1 => ".f4e".to_string(),
        2 => ".b4e".to_string(),
        3 => ".rc8".to_string(),
        4 => ".ecl".to_string(),
        5 => ".ecr".to_string(),
        6 => ".rc16".to_string(),
        v => return Err(format!("a permutation mode {v}")),
    };
    let sel = if has(d, "URb") {
        e.usrc(s(d, "URb", 63))
    } else {
        hex(s(d, "Sb", 0))
    };
    e.line(&format!("{g}prmt.b32{suffix} %ur{urd}, {a}, {c}, {sel};"));
    Ok(())
}

/// ST (generic): the same data movement as STG; the generic address covers global (what the
/// corpus stores through), and the loader's flat window makes the generic form a plain global
/// store on this GPU. `private` (a generic pointer into the local window) is refused.
fn st_generic(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let ra = s(d, "Ra", 255);
    let rb = s(d, "Rb", 255);
    let off = ra_offset(d);
    let (ty, size) = mem_type(s(d, "sz", 4))?;
    if s(d, "private", 0) != 0 {
        return Err("a generic store through the local window".into());
    }
    if ra >= 255 {
        return Err("a store through RZ".into());
    }
    let q = e.pair(ra);
    let addr = if off == 0 {
        q
    } else {
        let t = e.temp(Ty::B64);
        e.line(&format!("add.s64 {t}, {q}, {off};"));
        t
    };
    let qual = if s(d, "sem", 1) == 2 { ".volatile" } else { "" };
    match size {
        1 | 2 | 4 => e.line(&format!("{g}st{qual}.global.{ty} [{addr}], {};", e.src(rb))),
        8 => {
            let v = e.pair(rb);
            e.line(&format!("{g}st{qual}.global.b64 [{addr}], {v};"));
        }
        16 => {
            if rb >= 252 {
                return Err("a 128-bit store from a pair ending at RZ".into());
            }
            e.line(&format!(
                "{g}st{qual}.global.v4.b32 [{addr}], {{%r{rb}, %r{}, %r{}, %r{}}};",
                rb + 1,
                rb + 2,
                rb + 3
            ));
        }
        _ => return Err("a store size".into()),
    }
    Ok(())
}

/// LD (generic): the load counterpart of ST generic. `private` (the local window through a
/// generic pointer) is refused.
fn ld_generic(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let rd = s(d, "Rd", 255);
    let ra = s(d, "Ra", 255);
    let off = ra_offset(d);
    let (ty, size) = mem_type(s(d, "sz", 4))?;
    if s(d, "private", 0) != 0 {
        return Err("a generic load through the local window".into());
    }
    if ra >= 255 {
        return Err("a load through RZ".into());
    }
    let q = e.pair(ra);
    let addr = if off == 0 {
        q
    } else {
        let t = e.temp(Ty::B64);
        e.line(&format!("add.s64 {t}, {q}, {off};"));
        t
    };
    let qual = if s(d, "sem", 1) == 2 { ".volatile" } else { "" };
    match size {
        1 | 2 | 4 => {
            let Some(dst) = e.dst(rd) else { return Ok(()) };
            e.line(&format!("{g}ld{qual}.global.{ty} {dst}, [{addr}];"));
        }
        8 => {
            let t = e.temp(Ty::B64);
            e.line(&format!("{g}ld{qual}.global.b64 {t}, [{addr}];"));
            e.put_pair(rd, &t, &g);
        }
        16 => {
            if rd > 251 {
                return Err("a 128-bit load to a pair ending at RZ".into());
            }
            e.line(&format!(
                "{g}ld{qual}.global.v4.b32 {{%r{rd}, %r{}, %r{}, %r{}}}, [{addr}];",
                rd + 1,
                rd + 2,
                rd + 3
            ));
        }
        _ => return Err("a load size".into()),
    }
    Ok(())
}

/// HMUL2: half2 multiply in both F16_V2 (`ofmt=0`) and F32-widened (`ofmt=1`) forms, with lane
/// swizzles and abs/neg modifiers. The f16 multiply rounds once, as `__hmul` must.
fn hmul2(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    if s(d, "fmz", 0) != 0 {
        return Err("an HMUL2 with flush-to-zero".into());
    }
    let ofmt = s(d, "ofmt", 0);
    let sat = if s(d, "sat", 0) != 0 { ".sat" } else { "" };
    let a = h_op(e, d, &RA2, &g)?;
    let b = h_op(e, d, &RB2, &g)?;
    match ofmt {
        0 => {
            e.line(&format!("{g}mul.rn.f16x2{sat} {dst}, {a}, {b};"));
        }
        1 => {
            let prod = e.temp(Ty::B32);
            e.line(&format!("{g}mul.rn.f16x2{sat} {prod}, {a}, {b};"));
            let f = h_lo_to_f32(e, &prod, &g);
            e.line(&format!("{g}mov.b32 {dst}, {f};"));
        }
        v => return Err(format!("an HMUL2 output format {v}")),
    }
    Ok(())
}

/// HFMA2: half2 fused multiply-add in both F16_V2 (`ofmt=0`) and F32-widened (`ofmt=1`) forms,
/// with lane swizzles and source abs/neg modifiers.
fn hfma2(e: &mut Emitter, d: &Decoded) -> Result<(), String> {
    let g = e.guard(d);
    let Some(dst) = e.dst(s(d, "Rd", 255)) else {
        return Ok(());
    };
    if s(d, "fmz", 0) != 0 {
        return Err("an HFMA2 with flush-to-zero".into());
    }
    let ofmt = s(d, "ofmt", 0);
    let sat = if s(d, "sat", 0) != 0 { ".sat" } else { "" };
    let a = h_op(e, d, &RA2, &g)?;
    let b = h_op(e, d, &RB2_AS_C, &g)?;
    let c = h_op(e, d, &RC2, &g)?;
    match ofmt {
        0 => {
            e.line(&format!("{g}fma.rn.f16x2{sat} {dst}, {a}, {b}, {c};"));
        }
        1 => {
            let prod = e.temp(Ty::B32);
            e.line(&format!("{g}fma.rn.f16x2{sat} {prod}, {a}, {b}, {c};"));
            let f = h_lo_to_f32(e, &prod, &g);
            e.line(&format!("{g}mov.b32 {dst}, {f};"));
        }
        v => return Err(format!("an HFMA2 output format {v}")),
    }
    Ok(())
}

/// SGXT/USGXT: sign-extend (`fmt=1`, default) or zero-extend (`fmt=0`, `.U32`) the low `width`
/// bits of a 32-bit integer. With `cw=0` (clamp, default), `width` is clamped to `32`, so
/// `bfe.{s32|u32} dst, a, 0, min(width, 32)` matches hardware for every width (0 -> 0, 1..31 ->
/// sign/zero extend low bits, >=32 -> unchanged). Wrapping mode (`cw=1`, `.W`) refuses.
fn sgxt(e: &mut Emitter, d: &Decoded, uniform: bool) -> Result<(), String> {
    let g = if uniform {
        e.guard_of(s(d, "UPg", 7), s(d, "UPg@not", 0))
    } else {
        e.guard(d)
    };
    if s(d, "cw", 0) != 0 {
        return Err("a wrapping sign-extension (SGXT.W)".into());
    }
    if has(d, "Sb_offset") {
        return Err(format!("an indexed constant-bank operand in {}", d.name));
    }
    let rd = s(d, if uniform { "URd" } else { "Rd" }, if uniform { 63 } else { 255 });
    let dst = if uniform {
        if rd >= 63 { None } else { Some(format!("%ur{rd}")) }
    } else {
        e.dst(rd)
    };
    let Some(dst) = dst else { return Ok(()) };
    let ty = match s(d, "fmt", 1) {
        0 => "u32",
        1 => "s32",
        v => return Err(format!("an SGXT format {v}")),
    };
    let a = if uniform {
        e.usrc(s(d, "URa", 63))
    } else {
        e.src(s(d, "Ra", 255))
    };
    let len = if has(d, "Sb") {
        format!("{}", s(d, "Sb", 0).min(32))
    } else {
        let raw = if has(d, "Rb") {
            e.src(s(d, "Rb", 255))
        } else if has(d, "URb") {
            e.usrc(s(d, "URb", 63))
        } else if has(d, "Sb_bank") {
            e.bank32(&g, s(d, "Sb_bank", 0), s(d, "Sb_addr", 0))?
        } else {
            return Err(format!("an SGXT width operand in {}", d.name));
        };
        let clamped = e.temp(Ty::B32);
        e.line(&format!("{g}min.u32 {clamped}, {raw}, 32;"));
        clamped
    };
    e.line(&format!("{g}bfe.{ty} {dst}, {a}, 0, {len};"));
    Ok(())
}
