//! `dark-dbg prog.dil function [args...]`: runs a function of an IR program under the terminal debugger. With the `jit` feature (default) the code
//! pane also has tabs for what the program compiles to: MLIR, the `llvm` dialect, LLVM IR (before and after optimization) and the host's machine
//! code, so a bug that only the JIT has can be read in the code it runs. `--opt N` sets the LLVM optimization level of those tabs (default 2).
//!
//! `dark-dbg --diff prog.dil function [args...]` does not open the debugger: it runs the function in the VM and in the JIT, with every scalar
//! it computes reported, and prints the first value on which the two disagree, with the function at each stage (see `dark_lang_mlir::diff`).
//! `--ulps N` lets floats within N units in the last place count as equal (the VM rounds `math` functions correctly; libm does not always).

use dark_lang_dil::vm::{Value, Vm};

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

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut level = 2u8;
    if let Some(at) = args.iter().position(|a| a == "--opt") {
        level = args.get(at + 1).and_then(|n| n.parse().ok()).ok_or("--opt takes 0 to 3")?;
        args.drain(at..at + 2);
    }
    let mut ulps = 0u64;
    if let Some(at) = args.iter().position(|a| a == "--ulps") {
        ulps = args.get(at + 1).and_then(|n| n.parse().ok()).ok_or("--ulps takes a number")?;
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
    if diff {
        #[cfg(feature = "jit")]
        return differential(&source, &function, &values, level, ulps);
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
fn differential(source: &str, function: &str, args: &[Value], level: u8, ulps: u64) -> Result<(), String> {
    use dark_lang_mlir::diff::{compare_within, show_bits};
    let report = compare_within(source, function, args, level, ulps)?;
    println!("{function}({args:?}) in the VM:  {:?}   ({} values traced)", report.vm.result, report.vm.trace.len());
    println!("{function}({args:?}) in the JIT: {:?}   ({} values traced, -O{level})", report.jit.result, report.jit.trace.len());
    let Some(d) = &report.divergence else {
        println!("\nthe VM and the JIT agree on every value ({} sites)", report.sites.len());
        return Ok(());
    };
    println!("\nthe first difference is value #{} of the run:", d.at);
    match &d.site {
        Some(site) => println!("  @{} {} : {}", site.function, site.value, site.ty),
        None => println!("  (a site that is not in the table)"),
    }
    let shown = |side: &Option<(u64, u64)>| match side {
        Some((_, bits)) => show_bits(d.site.as_ref(), *bits),
        None => "(its run had ended)".to_owned(),
    };
    println!("  VM:  {}\n  JIT: {}", shown(&d.vm), shown(&d.jit));
    println!("\nthe values before it (both agreed):");
    for (id, bits) in report.vm.trace[d.at.saturating_sub(5)..d.at].iter() {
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
