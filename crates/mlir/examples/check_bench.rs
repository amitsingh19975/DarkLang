//! What memory checking costs: three loops, each run interpreted and native, with checking off and on.
//!
//! ```text
//! cargo run --release -p dark-lang-mlir --example check_bench
//! ```

use std::sync::Arc;
use std::time::{Duration, Instant};

use dark_lang_common::runtime::Runtime;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_mlir::tier::{Policy, Tiering};

const PROGRAM: &str = "func.func private @malloc(index) -> !llvm.ptr
func.func private @free(!llvm.ptr)
// stores into a block of a size only known at run time (every store is asked about)
func.func @store_loop(%n: i64) -> i64 {
  %eight = arith.constant 8 : index
  %len = arith.index_cast %n : i64 to index
  %bytes = arith.muli %len, %eight : index
  %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr
  %zero = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  cf.br ^head(%zero : i64)
^head(%i: i64):
  %more = arith.cmpi slt, %i, %n : i64
  cf.cond_br %more, ^body, ^done
^body:
  %at = arith.index_cast %i : i64 to index
  %q = llvm.getelementptr %p[%at] : (!llvm.ptr, index) -> !llvm.ptr, i64
  llvm.store %i, %q : i64, !llvm.ptr
  %next = arith.addi %i, %one : i64
  cf.br ^head(%next : i64)
^done:
  %last = arith.subi %n, %one : i64
  %lat = arith.index_cast %last : i64 to index
  %lq = llvm.getelementptr %p[%lat] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %r = llvm.load %lq : !llvm.ptr -> i64
  func.call @free(%p) : (!llvm.ptr) -> ()
  func.return %r : i64
}
// as store_loop, with a second way out of the loop (so it cannot be asked about once before it): the size is compared at each trip
func.func @store_until(%n: i64) -> i64 {
  %eight = arith.constant 8 : index
  %len = arith.index_cast %n : i64 to index
  %bytes = arith.muli %len, %eight : index
  %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr
  %zero = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  cf.br ^head(%zero : i64)
^head(%i: i64):
  %more = arith.cmpi slt, %i, %n : i64
  cf.cond_br %more, ^body, ^done
^body:
  %at = arith.index_cast %i : i64 to index
  %q = llvm.getelementptr %p[%at] : (!llvm.ptr, index) -> !llvm.ptr, i64
  llvm.store %i, %q : i64, !llvm.ptr
  %next = arith.addi %i, %one : i64
  %stop = arith.cmpi eq, %next, %n : i64
  cf.cond_br %stop, ^done, ^head(%next : i64)
^done:
  %last = arith.subi %n, %one : i64
  %lat = arith.index_cast %last : i64 to index
  %lq = llvm.getelementptr %p[%lat] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %r = llvm.load %lq : !llvm.ptr -> i64
  func.call @free(%p) : (!llvm.ptr) -> ()
  func.return %r : i64
}
// a memref swept by an index that is an argument (the shape test)
func.func @sweep(%n: index) -> i64 {
  %m = memref.alloc() : memref<1024xi64>
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %mask = arith.constant 1023 : index
  %v = arith.constant 5 : i64
  cf.br ^head(%zero : index)
^head(%i: index):
  %more = arith.cmpi slt, %i, %n : index
  cf.cond_br %more, ^body, ^done
^body:
  %j = arith.andi %i, %mask : index
  memref.store %v, %m[%j] : memref<1024xi64>
  %next = arith.addi %i, %one : index
  cf.br ^head(%next : index)
^done:
  %back = memref.load %m[%zero] : memref<1024xi64>
  memref.dealloc %m : memref<1024xi64>
  func.return %back : i64
}
// allocate, write, free
func.func @churn(%n: i64) -> i64 {
  %eight = arith.constant 8 : index
  %zero = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  cf.br ^head(%zero, %zero : i64, i64)
^head(%i: i64, %acc: i64):
  %more = arith.cmpi slt, %i, %n : i64
  cf.cond_br %more, ^body, ^done
^body:
  %p = func.call @malloc(%eight) : (index) -> !llvm.ptr
  llvm.store %i, %p : i64, !llvm.ptr
  %got = llvm.load %p : !llvm.ptr -> i64
  func.call @free(%p) : (!llvm.ptr) -> ()
  %sum = arith.addi %acc, %got : i64
  %next = arith.addi %i, %one : i64
  cf.br ^head(%next, %sum : i64, i64)
^done:
  func.return %acc : i64
}";

fn time(vm: &Vm, function: &str, n: i64, runs: usize) -> Duration {
    let mut best = Duration::MAX;
    for _ in 0..runs {
        let start = Instant::now();
        vm.call(function, &[Value::Int(n)]).unwrap();
        best = best.min(start.elapsed());
    }
    best
}

fn vm_for(check: bool, native: bool) -> (Vm, Option<Arc<Tiering>>) {
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.set_check_memory(check);
    vm.add_source(PROGRAM).unwrap();
    if !native {
        return (vm, None);
    }
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            PROGRAM,
            Policy {
                threshold: 1,
                level: 2,
                check,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(Duration::from_secs(120));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    (vm, Some(tiering))
}

fn main() {
    // `check_bench vm FUNCTION`: only the interpreter, for a profiler
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("vm") {
        let (vm, _) = vm_for(false, false);
        let name = args.get(2).map(String::as_str).unwrap_or("store_loop");
        for _ in 0..40 {
            time(&vm, name, 400_000, 1);
        }
        return;
    }
    let cases: [(&str, i64, i64); 4] = [
        ("store_loop", 2_000_000, 2_000_000),
        ("store_until", 2_000_000, 2_000_000),
        ("sweep", 2_000_000, 2_000_000),
        ("churn", 300_000, 5_000_000),
    ];
    println!(
        "{:<12} {:>12} {:>12} {:>7}   {:>12} {:>12} {:>7}",
        "", "vm off", "vm on", "x", "native off", "native on", "x"
    );
    let interp = [vm_for(false, false), vm_for(true, false)];
    let native = [vm_for(false, true), vm_for(true, true)];
    let quiet = vm_for(true, true);
    quiet.0.set_sites(false);
    for (name, n_vm, n_native) in cases {
        let (a, b) = (
            time(&interp[0].0, name, n_vm / 10, 3),
            time(&interp[1].0, name, n_vm / 10, 3),
        );
        let (c, d) = (
            time(&native[0].0, name, n_native, 5),
            time(&native[1].0, name, n_native, 5),
        );
        let e = time(&quiet.0, name, n_native, 5);
        println!(
            "{:<12} {:>12} {:>12} {:>7}   {:>12} {:>12.2?}   (checking on, sites off)",
            "", "", "", "", "", e
        );
        println!(
            "{name:<12} {:>12.2?} {:>12.2?} {:>6.1}x   {:>12.2?} {:>12.2?} {:>6.1}x   (vm n={}, native n={})",
            a,
            b,
            b.as_secs_f64() / a.as_secs_f64(),
            c,
            d,
            d.as_secs_f64() / c.as_secs_f64(),
            n_vm / 10,
            n_native
        );
    }
}
