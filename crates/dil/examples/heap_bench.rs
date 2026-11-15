//! What the heap's accounting costs: the same loop of `malloc`/store/`free` with the tracked heap, with call sites off, with memory checking on,
//! and with plain `std::alloc` host functions (no accounting) as the floor.
//!
//! ```text
//! cargo run --release -p dark-lang-dil --example heap_bench
//! ```

use dark_lang_dil::vm::{Value, Vm};
use std::time::Instant;

const N: i64 = 1_000_000;

const LOOP: &str = "
func.func private @malloc(index) -> !llvm.ptr
func.func private @free(!llvm.ptr)
func.func private @rmalloc(index) -> !llvm.ptr
func.func private @rfree(!llvm.ptr)
func.func @tracked(%n: i64) -> i64 {
  %z = arith.constant 0 : i64
  cf.br ^h(%z : i64)
^h(%i: i64):
  %c = arith.cmpi slt, %i, %n : i64
  cf.cond_br %c, ^b(%i : i64), ^x
^b(%j: i64):
  %sz = arith.constant 64 : index
  %p = func.call @malloc(%sz) : (index) -> !llvm.ptr
  llvm.store %j, %p : i64, !llvm.ptr
  %v = llvm.load %p : !llvm.ptr -> i64
  func.call @free(%p) : (!llvm.ptr) -> ()
  %one = arith.constant 1 : i64
  %k = arith.addi %v, %one : i64
  cf.br ^h(%k : i64)
^x:
  func.return %n : i64
}
func.func @raw(%n: i64) -> i64 {
  %z = arith.constant 0 : i64
  cf.br ^h(%z : i64)
^h(%i: i64):
  %c = arith.cmpi slt, %i, %n : i64
  cf.cond_br %c, ^b(%i : i64), ^x
^b(%j: i64):
  %sz = arith.constant 64 : index
  %p = func.call @rmalloc(%sz) : (index) -> !llvm.ptr
  llvm.store %j, %p : i64, !llvm.ptr
  %v = llvm.load %p : !llvm.ptr -> i64
  func.call @rfree(%p) : (!llvm.ptr) -> ()
  %one = arith.constant 1 : i64
  %k = arith.addi %v, %one : i64
  cf.br ^h(%k : i64)
^x:
  func.return %n : i64
}
func.func @empty(%n: i64) -> i64 {
  %z = arith.constant 0 : i64
  cf.br ^h(%z : i64)
^h(%i: i64):
  %c = arith.cmpi slt, %i, %n : i64
  cf.cond_br %c, ^b(%i : i64), ^x
^b(%j: i64):
  %one = arith.constant 1 : i64
  %k = arith.addi %j, %one : i64
  cf.br ^h(%k : i64)
^x:
  func.return %n : i64
}
";

fn vm(sites: bool, check: bool, level: dark_lang_dil::vm::heap::Accounting) -> Vm {
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.set_accounting(level);
    vm.heap().set_sites(sites);
    vm.set_check_memory(check);
    let layout = std::alloc::Layout::from_size_align(64, 8).unwrap();
    vm.add_host_function("rmalloc", move |_| {
        Ok(Value::Int(unsafe { std::alloc::alloc(layout) } as i64))
    })
    .unwrap();
    vm.add_host_function("rfree", move |a| {
        unsafe { std::alloc::dealloc(a[0].int()? as *mut u8, layout) };
        Ok(Value::Int(0))
    })
    .unwrap();
    vm.add_source(LOOP).unwrap();
    vm
}

fn time(vm: &Vm, f: &str) -> f64 {
    vm.call(f, &[Value::Int(1000)]).unwrap();
    let t = Instant::now();
    let n = std::env::var("BENCH_N")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(N);
    vm.call(f, &[Value::Int(n)]).unwrap();
    t.elapsed().as_nanos() as f64 / n as f64
}

fn main() {
    use dark_lang_dil::vm::heap::Accounting::{Counters, Full, Off};
    let base = vm(true, false, Full);
    let empty = time(&base, "empty");
    println!(
        "{:<34}{:>9}{:>12}",
        "per iteration (ns)", "total", "alloc only"
    );
    println!("{:<34}{:>9.0}{:>12}", "loop with no allocation", empty, "-");
    for (name, f, sites, check, level) in [
        ("std::alloc host fns (no account)", "raw", true, false, Full),
        ("full, sites on", "tracked", true, false, Full),
        ("full, sites off", "tracked", false, false, Full),
        ("full + memory checking", "tracked", true, true, Full),
        ("counters", "tracked", true, false, Counters),
        ("off (straight to mimalloc)", "tracked", true, false, Off),
    ] {
        if let Ok(only) = std::env::var("BENCH_ONLY") {
            if name != only {
                continue;
            }
        }
        let v = vm(sites, check, level);
        let t = time(&v, f);
        println!("{name:<34}{t:>9.0}{:>12.0}", t - empty);
    }
}
