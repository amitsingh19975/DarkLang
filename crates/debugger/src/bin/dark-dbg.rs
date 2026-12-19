//! `dark-dbg prog.dil function [args...]`: runs a function of an IR program under the terminal debugger. With the `jit` feature (default) the code
//! pane also has tabs for what the program compiles to: MLIR, the `llvm` dialect, LLVM IR (before and after optimization) and the host's machine
//! code, so a bug that only the JIT has can be read in the code it runs. `--opt N` sets the LLVM optimization level of those tabs (default 2).
//!
//! `dark-dbg --diff prog.dil function [args...]` does not open the debugger: it runs the function in the VM and in the JIT, with every scalar
//! it computes reported, and prints the first value on which the two disagree, with the function at each stage (see `dark_lang_mlir::diff`).
//! `--ulps N` lets floats within N units in the last place count as equal (the VM rounds `math` functions correctly; libm does not always).
//! `--ignore a,b` leaves the values named `%a`, `%b` out of the comparison (handles and addresses that differ from run to run); on a program with
//! several threads the VM is run twice and the values that differ between those two runs are left out by themselves.
//!
//! `dark-dbg --native prog.dil function [args...]` runs the function in the JIT (no TUI), with its machine code registered with debuggers (the GDB JIT
//! interface) and line tables for the program's source: attach `lldb` or `gdb` to the printed process id and break on source lines, step
//! instructions, read registers and disassemble the code the JIT made.

use dark_lang_debugger::tool::{Job, Mode, parse_value, run};

fn main() {
    if let Err(e) = job().and_then(run) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn job() -> Result<Job, String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut flag = |name: &str| match args.iter().position(|a| a == name) {
        Some(at) => {
            args.remove(at);
            true
        }
        None => false,
    };
    let (native, diff) = (flag("--native"), flag("--diff"));
    let check = flag("--check-memory");
    let mut value_of = |name: &str| -> Result<Option<String>, String> {
        match args.iter().position(|a| a == name) {
            Some(at) => {
                let v = args
                    .get(at + 1)
                    .ok_or_else(|| format!("{name} takes a value"))?
                    .clone();
                args.drain(at..at + 2);
                Ok(Some(v))
            }
            None => Ok(None),
        }
    };
    let level = value_of("--opt")?
        .map(|n| n.parse::<u8>().map_err(|_| "--opt takes 0 to 3".to_owned()))
        .transpose()?
        .unwrap_or(2);
    let ulps = value_of("--ulps")?
        .map(|n| {
            n.parse::<u64>()
                .map_err(|_| "--ulps takes a number".to_owned())
        })
        .transpose()?
        .unwrap_or(0);
    let mut ignore: Vec<String> = Vec::new();
    while let Some(names) = value_of("--ignore")? {
        ignore.extend(
            names
                .split(',')
                .map(|n| n.trim_start_matches('%').to_owned()),
        );
    }
    let mut rest = args.into_iter();
    let (Some(file), Some(function)) = (rest.next(), rest.next()) else {
        return Err("usage: dark-dbg [--diff | --native] [--check-memory] [--opt N] [--ulps N] [--ignore a,b] prog.dil function [args...]".into());
    };
    let args = rest
        .map(|a| parse_value(&a))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Job {
        optimized: false,
        file,
        imports: Vec::new(),
        function,
        args,
        mode: if native {
            Mode::Native
        } else if diff {
            Mode::Diff
        } else {
            Mode::Debug
        },
        level,
        ulps,
        ignore,
        tier: true,
        eager: false,
        memory: dark_lang_debugger::tool::MemoryMode {
            check,
            ..Default::default()
        },
    })
}
