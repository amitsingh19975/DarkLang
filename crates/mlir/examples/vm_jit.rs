//! The VM from `dark_lang_dil::vm` with tiering and a host function.
//!
//! ```text
//! cargo run -p dark-lang-mlir --example vm_jit                      # the built-in program
//! cargo run -p dark-lang-mlir --example vm_jit -- path/to.dil       # your own (functions of i64, `cf` control flow)
//! ```
//!
//! A `Vm` context gets IR source and a host function (`log`, a "method" the language provides); IR calls it like any function. Every call of
//! an IR function goes through `Tiering`, which hands hot functions to the `dark-jit` thread; when that patches the entry cell, the VM calls
//! native code instead of interpreting.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dark_lang_common::runtime::{Runtime, Tier};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_mlir::tier::{Outcome, Policy, Tiering};

const PROGRAM: &str = "
// 1 + 2 + ... + n, as a loop of blocks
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

// naive recursion: the VM calls itself through the runtime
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

// calls a method the host provides
func.func private @log(i64) -> i64
func.func @hello(%x: i64) -> i64 {
  %r = func.call @log(%x) : (i64) -> i64
  func.return %r : i64
}
";

fn tier(vm: &Vm, name: &str) -> &'static str {
    match vm.function_id(name).map(|id| vm.runtime().tier(id)) {
        Some(Tier::Native) => "native",
        Some(Tier::Vm) => "vm",
        _ => "-",
    }
}

fn timed(vm: &Vm, name: &str, n: i64) -> Result<(i64, &'static str, Duration), String> {
    let tier = tier(vm, name);
    let start = Instant::now();
    let value = vm.call(name, &[Value::Int(n)])?.int()?;
    Ok((value, tier, start.elapsed()))
}

fn main() -> Result<(), String> {
    let source = match std::env::args().nth(1) {
        Some(path) => std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
        None => PROGRAM.to_owned(),
    };
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());

    // a method the host gives the language
    vm.add_host_function("log", |args| {
        println!("  [host] log({})", args[0].int()?);
        Ok(args[0].clone())
    })?;
    let names = vm.add_source(&source)?;
    println!("functions: {}", names.join(", "));

    // tiering: every call of an IR function is reported; the hot ones are compiled in the background
    let tiering = Arc::new(Tiering::start(
        runtime,
        &source,
        Policy {
            threshold: 20,
            level: 2,
            check: false,
        },
    )?);
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));

    if vm.has_function("sum_to") {
        println!("\nsum_to(10000), called 40 times (the JIT takes it at the 20th call):");
        for i in 1..=40 {
            let (value, tier, took) = timed(&vm, "sum_to", 10_000)?;
            if matches!(i, 1 | 2 | 19 | 20 | 21 | 22 | 40) {
                println!("  call {i:>2}: {value}  ran in {tier:<6} {took:>10.2?}");
            }
            if i == 20 {
                tiering.wait_idle(Duration::from_secs(60));
                match vm.function_id("sum_to").and_then(|id| tiering.outcome(id)) {
                    Some(Outcome::Native) => println!("  -- sum_to is native now"),
                    other => println!("  -- sum_to stays in the VM: {other:?}"),
                }
            }
        }
    }
    if vm.has_function("fib") {
        println!("\nfib(20), the VM calls itself through the runtime:");
        let (value, tier_before, took) = timed(&vm, "fib", 20)?;
        println!("  fib(20) = {value}  started in {tier_before}, {took:.2?}");
        tiering.wait_idle(Duration::from_secs(60));
        let (value, tier_now, took) = timed(&vm, "fib", 20)?;
        println!("  fib(20) = {value}  now {tier_now}, {took:.2?}");
    }
    if vm.has_function("hello") {
        println!("\nhello() calls the host function:");
        println!("  = {:?}", vm.call("hello", &[Value::Int(7)])?);
    }
    Ok(())
}
