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
}

#[derive(Clone, Debug)]
pub struct LiftResult {
    pub ptx: String,
    pub functions: Vec<FunctionReport>,
}

/// Lifts every kernel of `data` (a cubin whose code is sm_75 machine code) to one PTX module.
/// A module whose format or code this crate does not understand is an error; individual
/// functions that cannot be lifted are refused in the report and left out of the PTX.
pub fn lift(data: &[u8], opts: &Options) -> Result<LiftResult, String> {
    let module = Module::parse(data)?;
    emit::emit(&module, opts)
}
