//! `dark-dbg prog.dil function [args...]`: runs a function of an IR program under the terminal debugger.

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

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (Some(file), Some(function)) = (args.next(), args.next()) else {
        return Err("usage: dark-dbg prog.dil function [args...]".into());
    };
    let values = args.map(|a| parse(&a)).collect::<Result<Vec<_>, _>>()?;
    let source = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
    let vm = Vm::new();
    vm.add_host_function("log", |args| Ok(args[0].clone()))?;
    vm.add_stack_probes()?;
    vm.add_source(&source, None)?;
    let result = {
        let _debugger = dark_lang_debugger::Debugger::attach(&vm)?;
        vm.call(&function, &values)
    };
    match result {
        Ok(v) => println!("{function} = {v:?}"),
        Err(e) => println!("{function} failed: {e}"),
    }
    Ok(())
}
