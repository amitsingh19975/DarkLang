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

use dark_lang_dil::vm::{Value, Vm};

/// The host functions every program of `dark-dbg` can call: `log`, and the stack probes (`stack_used`, `stack_capacity`).
fn host_functions(vm: &Vm) -> Result<(), String> {
    vm.add_host_function("log", |args| Ok(args[0].clone()))?;
    vm.add_stack_probes()
}

fn parse(arg: &str) -> Result<Value, String> {
    if let Ok(n) = arg.parse::<i64>() {
        Ok(Value::Int(n))
    } else {
        arg.parse::<f64>().map(Value::Float).map_err(|_| format!("`{arg}` is not a number"))
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(feature = "jit")]
struct Native(Vec<dark_lang_mlir::inspect::Stage>);

#[cfg(feature = "jit")]
impl dark_lang_debugger::NativeViews for Native {
    fn stages(&self) -> Vec<String> {
        self.0.iter().map(|s| s.name.to_owned()).collect()
    }

    fn function(&self, stage: usize, function: &str) -> Result<dark_lang_debugger::NativeCode, String> {
        let s = self.0.get(stage).ok_or("no such stage")?;
        let (text, lines) = dark_lang_mlir::inspect::function_lines(s, function).ok_or_else(|| format!("`{function}` is not in the {} (inlined or removed?)", s.name))?;
        // the lines of the stages are 1 based, the debugger's 0 based
        Ok(dark_lang_debugger::NativeCode { text, lines: lines.into_iter().map(|l| l.map(|l| l - 1)).collect() })
    }
}

/// The `diff` command: the program, its entry and arguments, compared in the VM and in the JIT.
#[cfg(feature = "jit")]
struct Compare {
    source: String,
    function: String,
    args: Vec<Value>,
    level: u8,
    ignore: Vec<String>,
}

#[cfg(feature = "jit")]
impl dark_lang_debugger::Differ for Compare {
    fn diff(&self, ulps: u64, ignore: &[String]) -> Result<dark_lang_debugger::DiffOutcome, String> {
        use dark_lang_mlir::diff::{Options, compare_options, show_bits};
        let report = compare_options(&self.source, &self.function, &self.args, &Options { level: self.level, ulps, ignore: self.ignore.iter().cloned().chain(ignore.iter().cloned()).collect() }, &host_functions)?;
        let mut lines = vec![
            format!("VM:  {:?}   ({} values traced)", report.vm.result, report.vm.trace.len()),
            format!("JIT: {:?}   ({} values traced, -O{})", report.jit.result, report.jit.trace.len(), self.level),
        ];
        let Some(d) = &report.divergence else {
            lines.extend(report.notes.iter().map(|n| format!("note: {n}")));
            lines.push(format!("the VM and the JIT agree on every value ({} sites)", report.sites.len()));
            return Ok(dark_lang_debugger::DiffOutcome { lines, site: None });
        };
        let shown = |side: &Option<(u64, u64)>| match side {
            Some((_, bits)) => show_bits(d.site.as_ref(), *bits),
            None => "(its run had ended)".to_owned(),
        };
        let Some(site) = &d.site else {
            lines.push(format!("the runs differ at value #{} (a site that is not in the table)", d.at));
            return Ok(dark_lang_debugger::DiffOutcome { lines, site: None });
        };
        lines.extend(report.notes.iter().map(|n| format!("note: {n}")));
        lines.push(format!("the first difference is value #{}{}: @{} {} : {}", d.at, d.thread.map(|t| format!(" of thread {t}")).unwrap_or_default(), site.function, site.value, site.ty));
        lines.push(format!("  VM:  {}", shown(&d.vm)));
        lines.push(format!("  JIT: {}", shown(&d.jit)));
        if let Some(hint) = dark_lang_mlir::diff::address_hint(d) {
            lines.push(format!("  hint: {hint}"));
        }
        // which time that value is computed (the runs agreed on all the earlier ones)
        let stream = match d.thread {
            Some(t) => &report.vm.threads[t.min(report.vm.threads.len().saturating_sub(1))],
            None => &report.vm.trace,
        };
        let nth = stream[..=d.at.min(stream.len().saturating_sub(1))].iter().filter(|(id, _)| *id == site.id).count().max(1) as u32;
        Ok(dark_lang_debugger::DiffOutcome {
            lines,
            site: Some(dark_lang_debugger::DiffSite { function: site.function.clone(), value: site.value.trim_start_matches('%').to_owned(), nth }),
        })
    }
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut level = 2u8;
    if let Some(at) = args.iter().position(|a| a == "--opt") {
        level = args.get(at + 1).and_then(|n| n.parse().ok()).ok_or("--opt takes 0 to 3")?;
        args.drain(at..at + 2);
    }
    let native = match args.iter().position(|a| a == "--native") {
        Some(at) => {
            args.remove(at);
            true
        }
        None => false,
    };
    let mut ulps = 0u64;
    if let Some(at) = args.iter().position(|a| a == "--ulps") {
        ulps = args.get(at + 1).and_then(|n| n.parse().ok()).ok_or("--ulps takes a number")?;
        args.drain(at..at + 2);
    }
    let mut ignore: Vec<String> = Vec::new();
    while let Some(at) = args.iter().position(|a| a == "--ignore") {
        let names = args.get(at + 1).ok_or("--ignore takes value names (`--ignore thread,handle`)")?.clone();
        ignore.extend(names.split(',').map(|n| n.trim_start_matches('%').to_owned()));
        args.drain(at..at + 2);
    }
    let diff = match args.iter().position(|a| a == "--diff") {
        Some(at) => {
            args.remove(at);
            true
        }
        None => false,
    };
    let mut args = args.into_iter();
    let (Some(file), Some(function)) = (args.next(), args.next()) else {
        return Err("usage: dark-dbg prog.dil function [args...]".into());
    };
    let values = args.map(|a| parse(&a)).collect::<Result<Vec<_>, _>>()?;
    let source = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
    if native {
        #[cfg(feature = "jit")]
        return native_run(&file, &source, &function, &values, level);
        #[cfg(not(feature = "jit"))]
        return Err("--native needs the `jit` feature".into());
    }
    if diff {
        #[cfg(feature = "jit")]
        return differential(&source, &function, &values, level, ulps, &ignore);
        #[cfg(not(feature = "jit"))]
        return Err("--diff needs the `jit` feature".into());
    }
    let vm = Vm::new();
    vm.add_host_function("log", |args| Ok(args[0].clone()))?;
    vm.add_stack_probes()?;
    vm.add_source(&source, None)?;
    let debugger = dark_lang_debugger::Debugger::attach(&vm)?;
    // the native stages take a moment to compile: the screen is up first and the tabs appear when they are ready
    #[cfg(feature = "jit")]
    {
        let (engine, source) = (debugger.handle(), source.clone());
        std::thread::spawn(move || match dark_lang_mlir::inspect::stages(&source, level) {
            Ok(stages) => engine.set_native_views(std::sync::Arc::new(Native(stages))),
            Err(why) => engine.say(format!("no native views: {}", why.lines().next().unwrap_or(""))),
        });
    }
    #[cfg(feature = "jit")]
    debugger.set_differ(std::sync::Arc::new(Compare { source: source.clone(), function: function.clone(), args: values.clone(), level, ignore: ignore.clone() }));
    #[cfg(not(feature = "jit"))]
    let _ = level;
    let result = vm.call(&function, &values);
    debugger.finish(match result {
        Ok(v) => format!("{function} = {v:?}"),
        Err(e) => format!("{function} failed: {e}"),
    });
    Ok(())
}

#[cfg(feature = "jit")]
fn differential(source: &str, function: &str, args: &[Value], level: u8, ulps: u64, ignore: &[String]) -> Result<(), String> {
    use dark_lang_mlir::diff::{Options, compare_options, show_bits};
    let report = compare_options(source, function, args, &Options { level, ulps, ignore: ignore.to_vec() }, &host_functions)?;
    println!("{function}({args:?}) in the VM:  {:?}   ({} values traced)", report.vm.result, report.vm.trace.len());
    println!("{function}({args:?}) in the JIT: {:?}   ({} values traced, -O{level})", report.jit.result, report.jit.trace.len());
    for note in &report.notes {
        println!("\nnote: {note}");
    }
    let Some(d) = &report.divergence else {
        println!("\nthe VM and the JIT agree on every value ({} sites)", report.sites.len());
        return Ok(());
    };
    match d.thread {
        Some(t) => println!("\nthe first difference is value #{} of thread {t}:", d.at),
        None => println!("\nthe first difference is value #{} of the run:", d.at),
    }
    match &d.site {
        Some(site) => println!("  @{} {} : {}", site.function, site.value, site.ty),
        None => println!("  (a site that is not in the table)"),
    }
    let shown = |side: &Option<(u64, u64)>| match side {
        Some((_, bits)) => show_bits(d.site.as_ref(), *bits),
        None => "(its run had ended)".to_owned(),
    };
    println!("  VM:  {}\n  JIT: {}", shown(&d.vm), shown(&d.jit));
    if let Some(hint) = dark_lang_mlir::diff::address_hint(d) {
        println!("  hint: {hint}");
    }
    println!("\nthe values before it (both agreed):");
    let stream = match d.thread {
        Some(t) => &report.vm.threads[t.min(report.vm.threads.len().saturating_sub(1))],
        None => &report.vm.trace,
    };
    for (id, bits) in stream[d.at.saturating_sub(5).min(stream.len())..d.at.min(stream.len())].iter() {
        let site = report.sites.iter().find(|s| s.id == *id);
        println!("  {} {} = {}", site.map(|s| format!("@{}", s.function)).unwrap_or_default(), site.map(|s| s.value.as_str()).unwrap_or("?"), show_bits(site, *bits));
    }
    if let Some(site) = &d.site {
        match dark_lang_mlir::inspect::stages(&report.program, level) {
            Ok(stages) => {
                for stage in ["dil", "mlir", "optimized", "asm"] {
                    if let Some(s) = stages.iter().find(|s| s.name == stage) {
                        println!("\n── @{} at the stage `{stage}` ──", site.function);
                        match dark_lang_mlir::inspect::function_text(s.name, &s.text, &site.function) {
                            Some(text) => println!("{text}"),
                            None => println!("(not in this stage)"),
                        }
                    }
                }
            }
            Err(why) => println!("\n(no stages: {})", why.lines().next().unwrap_or("")),
        }
    }
    std::process::exit(2);
}

/// Runs the function natively, with the JIT's code visible to `lldb`/`gdb`, and waits for them (Enter runs it, again and again).
#[cfg(feature = "jit")]
fn native_run(file: &str, source: &str, function: &str, args: &[Value], level: u8) -> Result<(), String> {
    use std::{io::BufRead, sync::Arc};
    let path = std::fs::canonicalize(file).map_err(|e| format!("{file}: {e}"))?.to_string_lossy().into_owned();
    let runtime = Arc::new(dark_lang_common::runtime::Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_host_function("log", |args| Ok(args[0].clone()))?;
    vm.add_source(source, None)?;
    let orc = Arc::new(dark_lang_mlir::orc::OrcJit::new()?);
    // from here on what is compiled carries the file name and its line tables, and is registered with debuggers
    orc.enable_debugger_support(&path)?;
    let tiering = Arc::new(dark_lang_mlir::tier::Tiering::start_with(runtime, Some(orc), source, dark_lang_mlir::tier::Policy { threshold: 1, level })?);
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(120));
    let id = vm.function_id(function).ok_or_else(|| format!("no function `{function}`"))?;
    if tiering.outcome(id) != Some(dark_lang_mlir::tier::Outcome::Native) {
        return Err(format!("`{function}` was not compiled by the JIT: {:?}", tiering.outcome(id)));
    }
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    let pid = std::process::id();
    println!("the functions of {path} are compiled (-O{level}) and registered with debuggers.\n");
    println!("attach a debugger to this process:\n");
    println!("  lldb -p {pid}");
    println!("    (lldb) breakpoint set -n {function}              # or: breakpoint set -f {path} -l LINE");
    println!("    (lldb) continue");
    println!("  gdb -p {pid}      (same breakpoints, `break {function}`)\n");
    println!("then press Enter here to run {function}({args:?}); the debugger stops in the JIT's code. In lldb: `thread step-inst`, `next`, `register read`, `disassemble`.");
    println!("Enter runs it again; `q` Enter quits.");
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        if line.map_err(|e| e.to_string())?.trim() == "q" {
            break;
        }
        println!("{function}({args:?}) = {:?}", vm.call(function, args));
        println!("(Enter to run again, q to quit)");
    }
    Ok(())
}
