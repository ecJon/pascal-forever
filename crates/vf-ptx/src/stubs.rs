//! Kernels that a module holds without code: a body that is a trap and nothing else, a body that
//! prints a diagnostic and then traps, or a body that does nothing.
//!
//! A compiler that builds a kernel for some architectures only still emits it for the others, with
//! a body that traps (CUDA's `__trap()` in the `#else` of an architecture test), with one that
//! prints a diagnostic and then traps (what nvcc emits when no GPU the image has code for runs the
//! kernel's instructions: the print is the toolchain's word that the launch can only end the
//! process), or with an empty one. Such a kernel is not code that the layer could run otherwise:
//! launched on any GPU, the first two end the context at the trap, the third does nothing. The
//! layer does not refuse them at a lookup (fat binaries are full of them, and programs that never
//! launch them look them up all the same); it refuses a launch of the first two (`vf-proxy`,
//! `guard`), and names the third at log level 2.

use crate::functions;
use crate::scan::{self, Kind};

/// What the instructions of a body come to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Body {
    /// Its first instruction is a `trap` without a guard, and the others only return: it traps
    /// whenever it runs, before anything else. (What a stack pointer sets up first is not counted.)
    TrapOnly,
    /// Its instructions set up one call to the driver's `vprintf` — the diagnostic that a toolchain
    /// prints for a kernel it has no code for — and then trap unconditionally: the call only
    /// prints, and the trap is all that can follow it. The others only return.
    PrintTrap,
    /// It has no instruction but returns.
    Empty,
    /// Anything else, or a body that does not divide into statements.
    Code,
}

/// What `text[body]` (a function body, braces included) does. Declarations and directives
/// (`.reg`, `.local`, `.pragma`, ...), debug lines, labels and inner braces are not instructions.
/// Strict on purpose: a `trap` under a guard, after a branch or after any other instruction is code.
fn classify(text: &[u8], body: std::ops::Range<usize>) -> Body {
    // A body of more statements than this is code: the test reads every body of modules of tens of
    // megabytes, and a body without code is a few statements (and a few declarations).
    const AT_MOST: usize = 32;
    if text[body.clone()].iter().filter(|&&b| b == b';').nth(AT_MOST).is_some() {
        return Body::Code;
    }
    let Some(items) = scan::items(text, body) else {
        return Body::Code;
    };
    let mut first = None;
    // What ran before a trap or a return: instructions that prepare a diagnostic print (`setup`),
    // and whether the print itself was among them (`printed`). A body that returns after them is
    // not an empty one: it may have been meant to do more, and says something it was built never
    // to run.
    let mut setup = false;
    let mut printed = false;
    for item in &items {
        let Kind::Statement {
            guarded,
            opcode,
            operands,
        } = &item.kind
        else {
            continue;
        };
        let opcode = &text[opcode.clone()];
        if opcode.first() == Some(&b'.') {
            continue;
        }
        if *guarded {
            return Body::Code;
        }
        let base = opcode.split(|&b| b == b'.').next().unwrap_or(opcode);
        match base {
            b"trap" if first.is_none() => {
                first = Some(if printed { Body::PrintTrap } else { Body::TrapOnly });
            }
            b"ret" | b"exit" => {
                // After the trap nothing runs, so the body keeps what the trap made of it; on its
                // own it is empty, but after instructions of a print it is code.
                first.get_or_insert(if setup { Body::Code } else { Body::Empty });
            }
            _ if first.is_none() && print_setup(opcode, base, &text[operands.clone()]) => {
                setup = true;
                if base == b"call" {
                    printed = true;
                }
            }
            _ => return Body::Code,
        }
    }
    // A body that ends without a return and without a trap is code (it does not divide the way a
    // stub's body does); only a body with no instruction at all is empty.
    first.unwrap_or(if setup { Body::Code } else { Body::Empty })
}

/// Whether `opcode`, whose `base` is the text before its first dot, may come before the trap of a
/// stub that prints: the setting up of the call to the driver's `vprintf`, or the call itself,
/// whose operands must name `vprintf` and no other function. This is what nvcc 13.5 emits between
/// the entry and the `trap` of such a stub for sm_75 (`mov` of the local depot and of the format
/// string, `cvta` of the addresses, `add` of the pointers, `st.local` and `st.param` of the call's
/// arguments, `ld.param` of the result, `call.uni vprintf`): memory that dies with the thread and
/// arithmetic on registers, nothing of the program's. Anything else is code, on purpose: a store
/// that outlives the body, a branch, a call to code that is not looked at, a conversion this does
/// not know of — where in doubt, the body is not judged a stub.
fn print_setup(opcode: &[u8], base: &[u8], operands: &[u8]) -> bool {
    match base {
        // The diagnostic itself: `call.uni (retval0), vprintf, (param0, param1)`. The name of what
        // is called is a whole token of the operands; a call through a register names none.
        b"call" => operands
            .split(|&b| !(u8::is_ascii_alphanumeric(&b) || b == b'_'))
            .any(|token| token == b"vprintf"),
        b"mov" | b"cvta" | b"add" | b"sub" | b"mul" | b"mad" => true,
        b"st" | b"ld" => {
            let second = opcode.split(|&b| b == b'.').nth(1);
            second == Some(b"local") || second == Some(b"param")
        }
        _ => false,
    }
}

/// The kernels of a module without code, by what their body is.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Stubs {
    /// The kernels (`.entry`) whose body is a trap and nothing else: the first instruction is an
    /// unguarded `trap`, and the only others are `ret` and `exit`. Launched, such a kernel ends
    /// the context on any GPU. Device functions are not looked at: a function that only traps is
    /// how a program aborts, and a kernel that calls it does other things too.
    pub trap_only: Vec<String>,
    /// The kernels whose body prints a diagnostic (a call to the driver's `vprintf`) and then
    /// traps: what the toolchain emits for a kernel whose instructions no GPU of the image's code
    /// runs. Launched, it prints and ends the context at the trap.
    pub print_trap: Vec<String>,
    /// The kernels whose body has no instruction but returns: launched, they do nothing. (Some are
    /// meant to: a kernel launched to measure a launch, or to load a module.)
    pub empty: Vec<String>,
}

/// The kernels of the module `text` without code (`Stubs`).
pub fn stubs(text: &[u8]) -> Stubs {
    let mut found = Stubs::default();
    for function in functions(text).into_iter().filter(|function| function.entry) {
        let list = match classify(text, function.body.clone()) {
            Body::TrapOnly => &mut found.trap_only,
            Body::PrintTrap => &mut found.print_trap,
            Body::Empty => &mut found.empty,
            Body::Code => continue,
        };
        list.push(String::from_utf8_lossy(&text[function.name]).into_owned());
    }
    found
}

/// `stubs(text).trap_only`.
pub fn trap_only_kernels(text: &[u8]) -> Vec<String> {
    stubs(text).trap_only
}

/// `stubs(text).print_trap`.
pub fn print_trap_kernels(text: &[u8]) -> Vec<String> {
    stubs(text).print_trap
}

/// `stubs(text).empty`.
pub fn empty_kernels(text: &[u8]) -> Vec<String> {
    stubs(text).empty
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(bodies: &[(&str, &str)]) -> String {
        let mut text = String::from(".version 9.0\n.target sm_120\n.address_size 64\n\n");
        for (name, body) in bodies {
            text.push_str(&format!(
                ".visible .entry {name}(\n.param .u64 {name}_p\n)\n.maxntid 256\n{{\n{body}\n}}\n\n"
            ));
        }
        text
    }

    #[test]
    fn a_body_that_only_traps_is_found() {
        // What nvcc 13 writes for an instantiation built without code for the target: `trap; ret;`.
        let text = module(&[
            ("stub", "\n\n\ntrap;\n\nret;\n"),
            ("stub_exit", "trap;\nexit;"),
            ("stub_alone", "trap;"),
            // Declarations, a debug line, a label, comments and inner braces are not instructions.
            (
                "stub_dressed",
                ".reg .b32 %r<2>;\n.loc 1 7 3\n// a comment\n$L__BB0_1:\n{\n/* inner */ trap;\n}\nret.uni;",
            ),
        ]);
        assert_eq!(
            trap_only_kernels(text.as_bytes()),
            ["stub", "stub_exit", "stub_alone", "stub_dressed"]
        );
        assert!(empty_kernels(text.as_bytes()).is_empty());
        assert!(print_trap_kernels(text.as_bytes()).is_empty());
    }

    #[test]
    fn a_body_that_prints_and_traps_is_found() {
        // What nvcc 13.5 writes for a kernel whose instructions no GPU the image has code for
        // runs, between the entry and the `trap` (the PTX of tests/kernels/k_printtrap.cu): the
        // local depot and the arguments of the call, the call to `vprintf`, then the trap.
        let text = module(&[
            (
                "stub",
                ".local .align 8 .b8 __local_depot0[8];\n.reg .b64 %SP;\n.reg .b64 %SPL;\n\
                 mov.u64 %SPL, __local_depot0;\ncvta.local.u64 %SP, %SPL;\nadd.u64 %rd1, %SP, 0;\n\
                 add.u64 %rd2, %SPL, 0;\nmov.u32 %r1, 75;\nst.local.u32 [%rd2], %r1;\n\
                 mov.u64 %rd3, $str;\ncvta.global.u64 %rd4, %rd3;\nst.param.b64 [param0+0], %rd4;\n\
                 st.param.b64 [param1+0], %rd1;\ncall.uni (retval0), vprintf, (param0, param1);\n\
                 ld.param.b32 %r2, [retval0+0];\ntrap;\nret;",
            ),
            // The call spread over the lines, as ptxas keeps it in a cubin's own PTX.
            (
                "stub_lines",
                "mov.u64 %rd3, $str;\ncall.uni (retval0),\nvprintf,\n(param0, param1);\ntrap;\nret;",
            ),
        ]);
        assert_eq!(print_trap_kernels(text.as_bytes()), ["stub", "stub_lines"]);
        assert!(trap_only_kernels(text.as_bytes()).is_empty());
        assert!(empty_kernels(text.as_bytes()).is_empty());
    }

    #[test]
    fn a_print_before_a_return_is_code() {
        // It prints and comes back: whatever the print says, the body is code (and is not an empty
        // one: it was meant to say something).
        let text = module(&[
            (
                "print_ret",
                "mov.u64 %rd1, $str;\ncall.uni (retval0), vprintf, (param0);\nret;",
            ),
            // Set something up, then come back without printing.
            ("setup_ret", "mov.u32 %r1, 5;\nret;"),
            // Set something up and end without a return or a trap: not judged a stub at all.
            ("setup_no_ret", "mov.u32 %r1, 5;\nst.local.u32 [%rd1], %r1;"),
        ]);
        assert!(print_trap_kernels(text.as_bytes()).is_empty());
        assert!(trap_only_kernels(text.as_bytes()).is_empty());
        assert!(empty_kernels(text.as_bytes()).is_empty());
    }

    #[test]
    fn a_trap_after_an_effect_or_behind_a_branch_is_code() {
        let text = module(&[
            // An effect first: the store happens before the trap.
            (
                "store_then_trap",
                ".reg .b64 %rd<2>;\nld.param.u64 %rd1, [store_then_trap_p];\nst.global.u32 [%rd1], 1;\ntrap;\nret;",
            ),
            // Under a guard: it traps only when the predicate holds.
            ("guarded", ".reg .pred %p<2>;\nsetp.eq.u32 %p1, 1, 1;\n@%p1 trap;\nret;"),
            ("guarded_alone", "@%p1 trap;\nret;"),
            ("negated", "@!%p1 trap;\nret;"),
            // Behind a branch.
            ("branch", "bra $L__end;\ntrap;\n$L__end:\nret;"),
            // Returns first: the trap is never reached.
            ("returns_first", "ret;\ntrap;"),
            // A call that might not return.
            ("call_then_trap", "call.uni abort, ();\ntrap;"),
            // A call to a function that only has vprintf in its name.
            ("call_other_then_trap", "call.uni my_vprintf, ();\ntrap;"),
            // A guarded print, then a trap: the print may not have run.
            ("guarded_print", "@%p1 call.uni (retval0), vprintf, ();\ntrap;\nret;"),
            // A store to shared memory: another state a later run may read through one.
            ("shared_then_trap", "st.shared.u32 [%r1], 1;\ntrap;\nret;"),
        ]);
        assert!(trap_only_kernels(text.as_bytes()).is_empty());
        assert!(print_trap_kernels(text.as_bytes()).is_empty());
        assert!(empty_kernels(text.as_bytes()).is_empty());
    }

    #[test]
    fn an_empty_body_is_told_apart() {
        let text = module(&[
            ("noop", "\n\nret;\n"),
            ("bare", ""),
            ("only_decls", ".reg .b32 %r<3>;\nret;"),
        ]);
        assert_eq!(empty_kernels(text.as_bytes()), ["noop", "bare", "only_decls"]);
        assert!(trap_only_kernels(text.as_bytes()).is_empty());
        assert!(print_trap_kernels(text.as_bytes()).is_empty());
    }

    #[test]
    fn a_device_function_that_only_traps_is_not_a_kernel_without_code() {
        let text = ".version 9.0\n.target sm_75\n.address_size 64\n\n.func abort()\n{\ntrap;\nret;\n}\n\n\
                    .visible .entry k()\n{\ncall.uni abort, ();\nret;\n}\n";
        assert!(trap_only_kernels(text.as_bytes()).is_empty());
        assert!(print_trap_kernels(text.as_bytes()).is_empty());
    }

    #[test]
    fn a_body_that_does_not_divide_into_statements_is_code() {
        let text = module(&[("broken", "trap")]);
        assert!(trap_only_kernels(text.as_bytes()).is_empty());
        assert!(print_trap_kernels(text.as_bytes()).is_empty());
    }
}
