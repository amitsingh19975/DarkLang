//! `dark-dbg prog.dil function [args...]`: runs a function of an IR program under the terminal debugger. With the `jit` feature (default) the code
//! pane also has tabs for what the program compiles to: MLIR, the `llvm` dialect, LLVM IR (before and after optimization) and the host's machine
//! code, so a bug that only the JIT has can be read in the code it runs. `--opt N` sets the LLVM optimization level of those tabs (default 2).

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

    fn function(&self, stage: usize, function: &str) -> Result<String, String> {
        let s = self.0.get(stage).ok_or("no such stage")?;
        dark_lang_mlir::inspect::function_text(s.name, &s.text, function).ok_or_else(|| format!("`{function}` is not in the {} (inlined or removed?)", s.name))
    }
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut level = 2u8;
    if let Some(at) = args.iter().position(|a| a == "--opt") {
        level = args.get(at + 1).and_then(|n| n.parse().ok()).ok_or("--opt takes 0 to 3")?;
        args.drain(at..at + 2);
    }
    let mut args = args.into_iter();
    let (Some(file), Some(function)) = (args.next(), args.next()) else {
        return Err("usage: dark-dbg prog.dil function [args...]".into());
    };
    let values = args.map(|a| parse(&a)).collect::<Result<Vec<_>, _>>()?;
    let source = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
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
