//! The VM's heap from Rust: a result handed to the host, an error with its stack trace, and the report of what a program did not free.
//!
//! ```text
//! cargo run -p dark-lang-dil --example heap                       # runs examples/dil/heap_report.dil
//! cargo run -p dark-lang-dil --example heap -- path/to/prog.dil   # your own program (it should define `gift`, `boom`, `fill`, or this just lists the report)
//! ```

use dark_lang_dil::vm::{Value, Vm};

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/dil/heap_report.dil"
        )
        .to_owned()
    });
    let source = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    // the name the stack traces show
    let path = std::fs::canonicalize(&path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or(path);
    let vm = Vm::new();
    // the report is printed here, on purpose, below (it is also printed by itself when the last handle of the VM is dropped)
    vm.set_leak_report(false);
    vm.add_source_named(&source, &path)?;

    println!("── a block the program gives to the host ──");
    if vm.has_function("gift") {
        let (value, owned) = vm
            .call_owned("gift", &[Value::Int(48)])
            .map_err(|e| e.to_string())?;
        let block = owned
            .block()
            .expect("`gift` returns a pointer marked `own`");
        println!(
            "returned {value:?}: a block of {} bytes, first word {:?}",
            block.len(),
            &block.as_slice()[..8]
        );
        println!(
            "the VM's accounts: {}",
            if vm.leak_report().is_clean() {
                "clean (it is the host's now)"
            } else {
                "not clean"
            }
        );
        drop(block);
        println!("dropped: the host freed it\n");
    }

    println!("── an error, with where it happened ──");
    if vm.has_function("boom") {
        match vm.call_traced("boom", &[Value::Int(5)]) {
            Ok(v) => println!("no error: {v:?}"),
            Err(error) => println!("{}", error.render()),
        }
    }

    println!("── what a program does not free ──");
    for function in ["fill", "bad_frees"] {
        if vm.has_function(function) {
            let args = if function == "fill" {
                vec![Value::Int(3)]
            } else {
                vec![]
            };
            println!("{function}{args:?} = {:?}", vm.call(function, &args));
        }
    }
    let report = vm.leak_report();
    println!(
        "{} blocks never freed, {} bad frees, {} allocations in all\n",
        report.leaks.len(),
        report.bad.len(),
        report.stats.allocations
    );
    print!("{}", report.render());
    Ok(())
}
