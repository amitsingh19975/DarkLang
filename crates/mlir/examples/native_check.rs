//! Memory checking in native code, from a host program: what a refused access looks like to the code that called the function.
//!
//! ```text
//! cargo run -p dark-lang-mlir --example native_check                       # examples/dil/native_check.dil
//! cargo run -p dark-lang-mlir --example native_check -- path/to.dil f 7    # your own program, a function of it and an integer argument
//! ```
//!
//! The program is compiled by the JIT with `Policy { check: true, .. }`: before the accesses that the function does not show to be right, the code asks the
//! runtime whether the memory is the program's (a block that is live, an index inside its shape, bytes that were written). When the answer is no, the native
//! code is stopped at the access and the call that started it returns `Err` with the report: the message, and a stack trace that points at the access in the source. The VM
//! goes on, and so does the same function with an argument that is right.

use std::sync::Arc;
use std::time::Duration;

use dark_lang_common::runtime::Runtime;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_mlir::tier::{Policy, Tiering};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/dil/native_check.dil"
        )
        .to_owned()
    });
    let source = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;

    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    // (the report of what was never freed is not the point here: the call that was stopped could not free what it made)
    vm.set_leak_report(false);
    vm.set_check_memory(true);
    vm.add_source_named(&source, &path)?;

    // every function is compiled before the first call, so the calls below are native
    let tiering = Arc::new(Tiering::start(
        runtime,
        &source,
        Policy {
            threshold: 1,
            level: 1,
            check: true,
        },
    )?);
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(Duration::from_secs(120));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));

    let call = |function: &str, argument: Option<i64>| {
        let arguments: Vec<Value> = argument.map(Value::Int).into_iter().collect();
        let shown = argument.map(|n| n.to_string()).unwrap_or_default();
        match vm.call_traced(function, &arguments) {
            Ok(value) => println!("{function}({shown}) = {value:?}"),
            // a stack trace as any failure of the VM has: the access, in the source the program was written in
            Err(error) => {
                println!("{function}({shown}) was stopped:");
                println!("{}", error.render());
            }
        }
    };

    if let (Some(function), argument) = (args.next(), args.next()) {
        call(
            &function,
            argument
                .map(|n| n.parse::<i64>())
                .transpose()
                .map_err(|e| format!("the argument is an integer: {e}"))?,
        );
        return Ok(());
    }

    println!(
        "-- right: nothing is asked of a block the function shows to be right, and the rest is let through"
    );
    call("fixed", None);
    call("fill", Some(4));
    call("cell", Some(2));
    println!("-- wrong: the code is stopped at the access");
    // (the code that is stopped cannot free what it made: that block stays, next to the ones made later, so the freed block is first)
    call("stale", None);
    call("fill", Some(6));
    call("cell", Some(9));
    println!("-- and the VM goes on");
    call("fill", Some(3));
    Ok(())
}
