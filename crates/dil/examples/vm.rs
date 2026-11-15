//! The VM on its own (no JIT): IR source, a host function, and libc/libm through `dlopen`.
//!
//! ```text
//! cargo run -p dark-lang-dil --example vm                              # the built-in demo
//! cargo run -p dark-lang-dil --example vm -- prog.dil                  # load a file, list its functions
//! cargo run -p dark-lang-dil --example vm -- prog.dil sum_to 100       # ...and call one (integer / float arguments)
//! ```
//!
//! Every program also gets the host function `log(i64) -> i64`, which prints; declare it with `func.func private @log(i64) -> i64`.

use dark_lang_dil::vm::{Value, Vm};

const DEMO: &str = "
// a loop of blocks
func.func @sum_to(%n: i64) -> i64 {
  %zero = arith.constant 0 : i64
  cf.br ^head(%zero, %zero : i64, i64)
^head(%i: i64, %acc: i64):
  %done = arith.cmpi sge, %i, %n : i64
  cf.cond_br %done, ^exit(%acc : i64), ^body(%i, %acc : i64, i64)
^body(%j: i64, %total: i64):
  %one = arith.constant 1 : i64
  %next = arith.addi %j, %one : i64
  %sum = arith.addi %total, %next : i64
  cf.br ^head(%next, %sum : i64, i64)
^exit(%r: i64):
  func.return %r : i64
}

// recursion
func.func @fib(%n: i64) -> i64 {
  %two = arith.constant 2 : i64
  %small = arith.cmpi slt, %n, %two : i64
  cf.cond_br %small, ^base, ^rec
^base:
  func.return %n : i64
^rec:
  %one = arith.constant 1 : i64
  %a = arith.subi %n, %one : i64
  %b = arith.subi %n, %two : i64
  %x = func.call @fib(%a) : (i64) -> i64
  %y = func.call @fib(%b) : (i64) -> i64
  %r = arith.addi %x, %y : i64
  func.return %r : i64
}

// the host's function, and functions of libc and libm opened with dlopen
func.func private @log(i64) -> i64
func.func private @strlen(!llvm.ptr) -> i64 attributes {lib = \"c\", cc = \"c\"}
func.func private @labs(i64) -> i64 attributes {lib = \"c\", cc = \"c\"}
func.func private @cos(f64) -> f64 attributes {lib = \"m\", cc = \"c\"}
func.func private @snprintf(!llvm.ptr, i64, !llvm.ptr) -> i32 attributes {lib = \"c\", cc = \"c\", variadic}

func.func @shout(%x: i64) -> i64 {
  %r = func.call @log(%x) : (i64) -> i64
  %n = func.call @labs(%r) : (i64) -> i64
  func.return %n : i64
}
";

fn show(label: &str, result: Result<Value, String>) {
    match result {
        Ok(value) => println!("  {label} = {value:?}"),
        Err(e) => println!("  {label} failed: {e}"),
    }
}

fn parse(arg: &str) -> Result<Value, String> {
    if let Ok(n) = arg.parse::<i64>() {
        Ok(Value::Int(n))
    } else {
        arg.parse::<f64>()
            .map(Value::Float)
            .map_err(|_| format!("`{arg}` is not a number"))
    }
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let file = args.next();
    let vm = Vm::new();
    vm.add_host_function("log", |args| {
        println!("  [host] log({})", args[0].int()?);
        Ok(args[0].clone())
    })?;

    // for programs that check their own stack (`examples/dil/stack_threads.dil`)
    vm.add_stack_probes()?;

    let source = match &file {
        Some(path) => std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?,
        None => DEMO.to_owned(),
    };
    let names = vm.add_source(&source)?;
    println!("functions: {}", names.join(", "));

    if let Some(name) = args.next() {
        let values = args.map(|a| parse(&a)).collect::<Result<Vec<_>, _>>()?;
        show(&format!("{name}({values:?})"), vm.call(&name, &values));
        return Ok(());
    }
    if file.is_some() {
        return Ok(());
    }

    println!("\nIR:");
    show("sum_to(100)", vm.call("sum_to", &[Value::Int(100)]));
    show("fib(15)", vm.call("fib", &[Value::Int(15)]));
    println!("\nthe host function, called from IR:");
    show("shout(-7)", vm.call("shout", &[Value::Int(-7)]));
    println!("\nlibc and libm, straight from the VM:");
    let text = vm.add_data("text", b"hello, dlopen\0")?;
    show(
        "strlen(\"hello, dlopen\")",
        vm.call("strlen", &[text.clone()]),
    );
    show("cos(0.0)", vm.call("cos", &[Value::Float(0.0)]));
    let out = vm.add_buffer("out", 64)?;
    let format = vm.add_data("format", b"%ld + %ld\0")?;
    show(
        "snprintf(out, 64, \"%ld + %ld\", 20, 22)",
        vm.call(
            "snprintf",
            &[
                out.clone(),
                Value::Int(64),
                format,
                Value::Int(20),
                Value::Int(22),
            ],
        ),
    );
    // SAFETY: `out` is a buffer of 64 bytes that snprintf wrote a NUL-terminated string into
    let written = unsafe { std::ffi::CStr::from_ptr(out.int()? as *const std::ffi::c_char) };
    println!("  out = {:?}", written.to_string_lossy());
    Ok(())
}
