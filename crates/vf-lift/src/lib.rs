//! Lifts the machine code of an sm_75 cubin to PTX text for the driver's compiler.
//!
//! The route exists for images that carry no code a Pascal GPU can execute and no PTX either
//! (PyTorch's wheels: sm_75 machine code and nothing else). The lifted PTX is compiled by the
//! driver's JIT for sm_61, which needs no knowledge of Pascal's encodings, control words or
//! scheduling from this crate: it decides those, as it does for PTX any compiler writes.
//!
//! What the lift must not guess (`AGENTS.md`, "refuse rather than guess"): a class, a field or a
//! meaning it does not know makes its function refused, with the reason, and the function is not
//! emitted at all: the program gets `CUDA_ERROR_INVALID_PTX` when it looks the kernel up, as the
//! word translator refuses. A refused local function refuses every kernel that calls it.

pub mod cubin;
pub mod emit;
pub mod insn;

#[cfg(test)]
mod tests;

use std::collections::HashSet;

use cubin::Module;

/// The PTX the lift writes: `.version` and `.target` as the driver's JIT of the 580 branch takes
/// them (PTX ISA 9.0 is the highest it accepts; 8.0 has every instruction this lift emits).
#[derive(Clone, Debug)]
pub struct Options {
    pub version_major: u32,
    pub version_minor: u32,
    pub target_sm: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            version_major: 8,
            version_minor: 0,
            target_sm: 61,
        }
    }
}

impl Options {
    /// The (major, minor) of the PTX ISA the text is written for, as a fat-binary entry records it.
    pub fn version_tuple(&self) -> (u16, u16) {
        (self.version_major as u16, self.version_minor as u16)
    }
}

/// What became of one function: the kernel entries and the local functions of the module.
#[derive(Clone, Debug)]
pub struct FunctionReport {
    pub name: String,
    pub entry: bool,
    pub instructions: u32,
    /// Why it is not in the PTX, when it is not.
    pub refused: Option<String>,
    /// Whether the kernel read constant bank 3 (`.nv.constant3`, copied into private `c3_k*` /
    /// `c3g_k*` mirrors in the lifted PTX).
    pub uses_const3: bool,
    /// Whether the emitted kernel body directly references a module device global from
    /// `.nv.global` / `.nv.global.init`. Currently always `false`: constant bank 4 reads lower to
    /// reported traps and `.text.*` relocations are refused, so no lifted kernel reads or writes a
    /// separate copy of a device global.
    pub uses_device_global: bool,
}

#[derive(Clone, Debug)]
pub struct LiftResult {
    pub ptx: String,
    pub functions: Vec<FunctionReport>,
}

/// Lifts every kernel of `data` (a cubin whose code is sm_75 or sm_80 machine code) to one PTX
/// module. A module whose format or code this crate does not understand is an error; individual
/// functions that cannot be lifted are refused in the report and left out of the PTX.
pub fn lift(data: &[u8], opts: &Options) -> Result<LiftResult, String> {
    lift_selected(data, opts, None, true)
}

/// Lifts only the kernels named in `only` (or all kernels when `only` is `None`). When `only` is
/// `Some`, constant-bank mirrors (`c0_k*`, `c2_k*`, `c3_k*`) are emitted only for the lifted
/// kernels; when `emit_globals` is `false`, unused top-level `.nv.global`/`.nv.global.init`
/// declarations are omitted (used for hybrid fallback PTX where the primary SASS cubin owns the
/// module's real data sections).
pub fn lift_selected(
    data: &[u8],
    opts: &Options,
    only: Option<&HashSet<String>>,
    emit_globals: bool,
) -> Result<LiftResult, String> {
    let module = Module::parse(data)?;
    emit::emit_selected(&module, opts, only, emit_globals)
}

/// Lift a single named entry kernel from `data`, returning `Ok(None)` when `data` does not define
/// `.text.<kernel>`, or `Ok(Some((result, params)))` with its `.nv.info` parameter descriptors.
pub fn lift_one(
    data: &[u8],
    opts: &Options,
    kernel: &str,
    emit_globals: bool,
) -> Result<Option<(LiftResult, Vec<cubin::Param>)>, String> {
    if !cubin::has_kernel(data, kernel) {
        return Ok(None);
    }
    let module = Module::parse(data)?;
    let Some(k) = module.kernels.iter().find(|k| k.name == kernel) else {
        return Ok(None);
    };
    let params = k.params.clone();
    let only: HashSet<String> = [kernel.to_string()].into_iter().collect();
    let res = emit::emit_selected(&module, opts, Some(&only), emit_globals)?;
    Ok(Some((res, params)))
}
