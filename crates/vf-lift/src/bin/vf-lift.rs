//! The offline lift: an sm_75 cubin in, PTX text out, with a line per function saying what became
//! of it.
//!
//! usage: vf-lift IN.cubin [-o OUT.ptx] [--report]
//!
//! With no `-o`, the PTX goes to standard output; `--report` writes the per-function lines to
//! standard error.

use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut input = None;
    let mut output = None;
    let mut report = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-o" | "--output" => match args.next() {
                Some(v) => output = Some(v),
                None => {
                    eprintln!("vf-lift: -o needs a file");
                    return ExitCode::from(2);
                }
            },
            "--report" => report = true,
            "-h" | "--help" => {
                println!("usage: vf-lift IN.cubin [-o OUT.ptx] [--report]");
                return ExitCode::SUCCESS;
            }
            other => {
                if input.is_some() {
                    eprintln!("vf-lift: one input only");
                    return ExitCode::from(2);
                }
                input = Some(other.to_string());
            }
        }
    }
    let Some(input) = input else {
        eprintln!("usage: vf-lift IN.cubin [-o OUT.ptx] [--report]");
        return ExitCode::from(2);
    };
    let data = match std::fs::read(&input) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("vf-lift: {input}: {e}");
            return ExitCode::from(2);
        }
    };
    let opts = vf_lift::Options::default();
    let result = match vf_lift::lift(&data, &opts) {
        Ok(r) => r,
        Err(why) => {
            eprintln!("vf-lift: {input}: {why}");
            return ExitCode::FAILURE;
        }
    };
    if report {
        for f in &result.functions {
            match &f.refused {
                None => eprintln!("lifted {} ({} instructions)", f.name, f.instructions),
                Some(why) => eprintln!("refused {}: {why}", f.name),
            }
        }
    }
    match output {
        Some(path) => {
            if let Err(e) = std::fs::write(&path, &result.ptx) {
                eprintln!("vf-lift: {path}: {e}");
                return ExitCode::from(2);
            }
        }
        None => print!("{}", result.ptx),
    }
    // Refusals are reported, and the exit status says whether every kernel was lifted.
    if result.functions.iter().any(|f| f.refused.is_some() && f.entry) {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
