//! How fast the VM starts and runs, and how fast the JIT's code is: the numbers every performance change is measured against.
//!
//! ```text
//! cargo run --release -p dark-lang-mlir --example perf                       # the table
//! cargo run --release -p dark-lang-mlir --example perf -- --save base.tsv    # and keep it
//! cargo run --release -p dark-lang-mlir --example perf -- --compare base.tsv # against a kept one
//! cargo run --release -p dark-lang-mlir --example perf -- --check base.tsv   # and fail when a speed column is 40% slower
//! cargo run --release -p dark-lang-mlir --example perf -- vm fib             # only the interpreter on one workload, for a profiler
//! ```
//!
//! Per workload:
//! * `load`    - a new VM takes the source (front end, checks, lowering): the cold start.
//! * `first`   - the first call (the interpreter builds the code of what it runs).
//! * `vm`      - nanoseconds per unit of work in the interpreter, warm.
//! * `compile` - the JIT makes native code of every function.
//! * `jit`     - nanoseconds per unit of work in native code.
//! * `tiered`  - a VM that tiers by itself (the hot functions go native on their own), the whole run from the first call, in nanoseconds per unit.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use dark_lang_common::runtime::Runtime;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::builder::Built;
use dark_lang_dil::vm::{Value as Arg, Vm};
use dark_lang_mlir::tier::{Policy, Tiering};

struct Workload {
    name: &'static str,
    build: Make,
    function: &'static str,
    /// The argument for the interpreter, and for native code (which is much faster).
    n_vm: i64,
    n_native: i64,
    /// What it computes for `n_vm`, to be sure every tier agrees.
    expect: Option<i64>,
}

type Make = fn() -> Built;

/// A call by name of a function that may not be defined yet, or that the VM provides (`malloc`).
fn call(b: &mut Builder, name: &str, args: &[Value], results: &[Ty]) -> Values {
    b.op("func.call").operands(args).results(results).attr("callee", Attr::sym(name)).build()
}

/// `llvm.getelementptr %p[%at] : (!llvm.ptr, index) -> !llvm.ptr, elem`
fn offset(b: &mut Builder, p: Value, at: Value, elem: Ty) -> Value {
    let ptr = b.ptr();
    b.op("llvm.getelementptr").operands(&[p, at]).result(ptr).attr("elem_type", Attr::ty(elem)).attr("rawConstantIndices", Attr::list([Attr::int(i32::MIN)])).build().one()
}

fn load(b: &mut Builder, p: Value, ty: Ty) -> Value {
    b.op("llvm.load").operand(p).result(ty).build().one()
}

fn store(b: &mut Builder, v: Value, p: Value) {
    b.op("llvm.store").operands(&[v, p]).build();
}

/// Recursion: calls and returns, compares, adds.
fn fib() -> Built {
    let mut b = Builder::new();
    let i64 = b.i64();
    b.func("fib").arg("n", i64).returns(&[i64]).define(|b, a| {
        let two = b.const_int(i64, 2);
        let small = b.cmpi(IntPredicate::Slt, a[0], two);
        let (base, rec) = (b.block(&[]), b.block(&[]));
        b.cond_br(small, (base, &[]), (rec, &[]));
        b.at(base);
        b.ret(&[a[0]]);
        b.at(rec);
        let one = b.const_int(i64, 1);
        let (n1, n2) = (b.subi(a[0], one), b.subi(a[0], two));
        let x = call(b, "fib", &[n1], &[i64]).one();
        let y = call(b, "fib", &[n2], &[i64]).one();
        let r = b.addi(x, y);
        b.ret(&[r]);
    });
    b.finish().unwrap()
}

/// A tight integer loop: the dispatch cost of the interpreter, nothing else.
fn spin() -> Built {
    let mut b = Builder::new();
    let (i64, index) = (b.i64(), b.index());
    b.func("spin").arg("n", i64).returns(&[i64]).define(|b, a| {
        let (zero, one) = (b.const_index(0), b.const_index(1));
        let (z, n) = (b.const_int(i64, 0), b.index_cast(a[0], index));
        let r = b.for_loop(zero, n, one, &[z], |b, i, c| {
            let i = b.index_cast(i, i64);
            let p = b.addi(c[0], i);
            b.xori(p, i)
        });
        r[0]
    });
    b.finish().unwrap()
}

/// Branches and a data dependent loop: the longest Collatz chain below `n`.
fn collatz() -> Built {
    let mut b = Builder::new();
    let i64 = b.i64();
    b.func("collatz").arg("n", i64).returns(&[i64]).define(|b, a| {
        let (one, two, three, zero) = (b.const_int(i64, 1), b.const_int(i64, 2), b.const_int(i64, 3), b.const_int(i64, 0));
        let outer = b.block(&[i64, i64]);
        let (start, step, finish, done) = (b.block(&[]), b.block(&[i64, i64]), b.block(&[]), b.block(&[]));
        let (go, up, down) = (b.block(&[]), b.block(&[]), b.block(&[]));
        b.br(outer, &[one, zero]);
        b.at(outer);
        let (i, best) = (b.block_arg(outer, 0), b.block_arg(outer, 1));
        let more = b.cmpi(IntPredicate::Slt, i, a[0]);
        b.cond_br(more, (start, &[]), (done, &[]));
        b.at(start);
        b.br(step, &[i, zero]);
        b.at(step);
        let (x, len) = (b.block_arg(step, 0), b.block_arg(step, 1));
        let is_one = b.cmpi(IntPredicate::Eq, x, one);
        b.cond_br(is_one, (finish, &[]), (go, &[]));
        b.at(go);
        let r = b.remsi(x, two);
        let odd = b.cmpi(IntPredicate::Eq, r, one);
        b.cond_br(odd, (up, &[]), (down, &[]));
        b.at(up);
        let t = b.muli(x, three);
        let u = b.addi(t, one);
        let l1 = b.addi(len, one);
        b.br(step, &[u, l1]);
        b.at(down);
        let h = b.divsi(x, two);
        let l2 = b.addi(len, one);
        b.br(step, &[h, l2]);
        b.at(finish);
        let better = b.cmpi(IntPredicate::Sgt, len, best);
        let nb = b.select(better, len, best);
        let next = b.addi(i, one);
        b.br(outer, &[next, nb]);
        b.at(done);
        b.ret(&[best]);
    });
    b.finish().unwrap()
}

/// Memory: a sieve over bytes from the allocator.
fn sieve() -> Built {
    let mut b = Builder::new();
    let (i64, i8, i1, index, ptr) = (b.i64(), b.i8(), b.i1(), b.index(), b.ptr());
    b.func("sieve").arg("n", i64).returns(&[i64]).define(|b, a| {
        let len = b.index_cast(a[0], index);
        let p = call(b, "malloc", &[len], &[ptr]).one();
        let (zero, one, two) = (b.const_int(i64, 0), b.const_int(i64, 1), b.const_int(i64, 2));
        let (zero8, one8) = (b.const_int(i8, 0), b.const_int(i8, 1));
        let (zi, oi) = (b.const_index(0), b.const_index(1));
        b.for_loop(zi, len, oi, &[], |b, i, _| {
            let q = offset(b, p, i, i8);
            store(b, one8, q);
        });
        let (outer, body, cross, inner, istore, after, done) = (
            b.block(&[i64, i64]),
            b.block(&[]),
            b.block(&[]),
            b.block(&[i64]),
            b.block(&[]),
            b.block(&[]),
            b.block(&[]),
        );
        let _ = (i1, zero);
        b.br(outer, &[two, zero]);
        b.at(outer);
        let (i, c) = (b.block_arg(outer, 0), b.block_arg(outer, 1));
        let more = b.cmpi(IntPredicate::Slt, i, a[0]);
        b.cond_br(more, (body, &[]), (done, &[]));
        b.at(body);
        let at = b.index_cast(i, index);
        let q = offset(b, p, at, i8);
        let flag = load(b, q, i8);
        let prime = b.cmpi(IntPredicate::Ne, flag, zero8);
        let sq = b.muli(i, i);
        let inside = b.cmpi(IntPredicate::Slt, sq, a[0]);
        let mark = b.andi(prime, inside);
        b.cond_br(mark, (cross, &[]), (after, &[]));
        b.at(cross);
        b.br(inner, &[sq]);
        b.at(inner);
        let j = b.block_arg(inner, 0);
        let jm = b.cmpi(IntPredicate::Slt, j, a[0]);
        b.cond_br(jm, (istore, &[]), (after, &[]));
        b.at(istore);
        let jat = b.index_cast(j, index);
        let jq = offset(b, p, jat, i8);
        store(b, zero8, jq);
        let jn = b.addi(j, i);
        b.br(inner, &[jn]);
        b.at(after);
        let add = b.extui(prime, i64);
        let c2 = b.addi(c, add);
        let i2 = b.addi(i, one);
        b.br(outer, &[i2, c2]);
        b.at(done);
        call(b, "free", &[p], &[]);
        b.ret(&[c]);
    });
    b.finish().unwrap()
}

/// Floats and a nested loop over a memref: n x n matrices, multiplied.
fn matmul() -> Built {
    let mut b = Builder::new();
    let (i64, f64, index) = (b.i64(), b.f64(), b.index());
    let matrix = b.memref(&[Dim::Dynamic, Dim::Dynamic], f64);
    b.func("matmul").arg("n", i64).returns(&[i64]).define(|b, a| {
        let size = b.index_cast(a[0], index);
        let (ma, mb, mc) = (b.alloc(matrix, &[size, size]), b.alloc(matrix, &[size, size]), b.alloc(matrix, &[size, size]));
        let (z, one) = (b.const_index(0), b.const_index(1));
        let (f1, f0) = (b.const_float(f64, 1.5), b.const_float(f64, 0.0));
        b.for_loop(z, size, one, &[], |b, i, _| {
            b.for_loop(z, size, one, &[], |b, j, _| {
                b.store(f1, ma, &[i, j]);
                b.store(f1, mb, &[i, j]);
                b.store(f0, mc, &[i, j]);
            });
        });
        b.for_loop(z, size, one, &[], |b, i, _| {
            b.for_loop(z, size, one, &[], |b, j, _| {
                let sum = b.for_loop(z, size, one, &[f0], |b, k, acc| {
                    let x = b.load(ma, &[i, k]);
                    let y = b.load(mb, &[k, j]);
                    let m = b.mulf(x, y);
                    b.addf(acc[0], m)
                });
                b.store(sum[0], mc, &[i, j]);
            });
        });
        let last = b.subi(size, one);
        let v = b.load(mc, &[last, last]);
        b.dealloc(ma);
        b.dealloc(mb);
        b.dealloc(mc);
        b.fptosi(v, i64)
    });
    b.finish().unwrap()
}

/// Calls: a small function called from a loop.
fn calls() -> Built {
    let mut b = Builder::new();
    let (i64, index) = (b.i64(), b.index());
    b.func("poly").arg("x", i64).arg("k", i64).returns(&[i64]).define(|b, a| {
        let (zero, one) = (b.const_index(0), b.const_index(1));
        let (z, k) = (b.const_int(i64, 0), b.index_cast(a[1], index));
        let r = b.for_loop(zero, k, one, &[z], |b, i, c| {
            let i = b.index_cast(i, i64);
            let p = b.addi(a[0], i);
            let q = b.xori(a[0], i);
            let m = b.muli(p, q);
            b.addi(c[0], m)
        });
        r[0]
    });
    b.func("calls").arg("reps", i64).returns(&[i64]).define(|b, a| {
        let (zero, one) = (b.const_index(0), b.const_index(1));
        let (z, k, n) = (b.const_int(i64, 0), b.const_int(i64, 8), b.index_cast(a[0], index));
        let r = b.for_loop(zero, n, one, &[z], |b, i, c| {
            let i = b.index_cast(i, i64);
            let p = call(b, "poly", &[i, k], &[i64]).one();
            b.addi(c[0], p)
        });
        r[0]
    });
    b.finish().unwrap()
}

/// A struct in memory: an array of points written and read through pointers.
fn structs() -> Built {
    let mut b = Builder::new();
    let (i64, index, ptr) = (b.i64(), b.index(), b.ptr());
    let point = b.struct_type(&[("x", i64), ("y", i64)]);
    b.func("points").arg("n", i64).returns(&[i64]).define(|b, a| {
        let len = b.index_cast(a[0], index);
        let sixteen = b.const_index(16);
        let bytes = b.muli(len, sixteen);
        let p = call(b, "malloc", &[bytes], &[ptr]).one();
        let (zi, oi, one, z) = (b.const_index(0), b.const_index(1), b.const_int(i64, 1), b.const_int(i64, 0));
        b.for_loop(zi, len, oi, &[], |b, i, _| {
            let q = offset(b, p, i, point);
            let iv = b.index_cast(i, i64);
            let s = b.struct_make(point, &[iv, one]);
            store(b, s, q);
        });
        let sum = b.for_loop(zi, len, oi, &[z], |b, i, c| {
            let q = offset(b, p, i, point);
            let s = load(b, q, point);
            let x = b.struct_extract(s, "x");
            let y = b.struct_extract(s, "y");
            let t = b.addi(x, y);
            b.addi(c[0], t)
        });
        call(b, "free", &[p], &[]);
        sum[0]
    });
    b.finish().unwrap()
}

fn workloads() -> Vec<Workload> {
    vec![
        Workload { name: "fib", build: fib, function: "fib", n_vm: 27, n_native: 38, expect: Some(196418) },
        Workload { name: "spin", build: spin, function: "spin", n_vm: 5_000_000, n_native: 500_000_000, expect: None },
        Workload { name: "collatz", build: collatz, function: "collatz", n_vm: 30_000, n_native: 3_000_000, expect: Some(307) },
        Workload { name: "sieve", build: sieve, function: "sieve", n_vm: 2_000_000, n_native: 100_000_000, expect: Some(148933) },
        Workload { name: "matmul", build: matmul, function: "matmul", n_vm: 80, n_native: 512, expect: Some(180) },
        Workload { name: "calls", build: calls, function: "calls", n_vm: 300_000, n_native: 30_000_000, expect: None },
        Workload { name: "structs", build: structs, function: "points", n_vm: 1_000_000, n_native: 50_000_000, expect: None },
    ]
}

/// The units of work a call of `function` with `n` does, so tiers with different sizes can be compared: iterations for loops, calls for `fib`.
fn units(name: &str, n: i64) -> f64 {
    match name {
        // calls of fib(n) is 2*fib(n+1)-1
        "fib" => {
            let (mut a, mut b) = (0f64, 1f64);
            for _ in 0..=n {
                (a, b) = (b, a + b);
            }
            2.0 * a - 1.0
        }
        "matmul" => (n as f64).powi(3),
        // the average chain is about 100 steps
        "collatz" => n as f64 * 100.0,
        "calls" => n as f64 * 8.0,
        _ => n as f64,
    }
}

fn best_of(vm: &Vm, function: &str, n: i64, runs: usize) -> (Duration, Arg) {
    let mut best = Duration::MAX;
    let mut value = Arg::Int(0);
    for _ in 0..runs {
        let start = Instant::now();
        value = vm.call(function, &[Arg::Int(n)]).unwrap_or_else(|e| panic!("{function}: {e}"));
        best = best.min(start.elapsed());
    }
    (best, value)
}

struct Row {
    load: Duration,
    first: Duration,
    vm_ns: f64,
    compile: Duration,
    jit_ns: f64,
    tiered_ns: f64,
}

fn measure(w: &Workload) -> Row {
    // the cold start and the first call
    // (the module is built before the clock starts: building it is the front end's work, not the VM's)
    let built = (w.build)();
    let start = Instant::now();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).unwrap_or_else(|e| panic!("{}: {e}", w.name));
    let load = start.elapsed();
    let small = 3;
    let start = Instant::now();
    vm.call(w.function, &[Arg::Int(small)]).unwrap();
    let first = start.elapsed();
    // the interpreter, warm
    let (time, value) = best_of(&vm, w.function, w.n_vm, 3);
    if let (Some(want), Arg::Int(got)) = (w.expect, &value) {
        assert_eq!(*got, want, "{} in the interpreter", w.name);
    }
    let vm_ns = time.as_nanos() as f64 / units(w.name, w.n_vm);
    // native code of everything
    let runtime = Arc::new(Runtime::new());
    let native = Vm::with_runtime(runtime.clone());
    native.set_leak_report(false);
    native.add_built(&built).unwrap();
    let tiering = Arc::new(
        Tiering::start(runtime, &built, Policy { threshold: 1, level: level(), check: false }).unwrap(),
    );
    let start = Instant::now();
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    assert!(tiering.wait_idle(Duration::from_secs(120)), "{} did not finish compiling", w.name);
    let compile = start.elapsed();
    let hook = tiering.clone();
    native.set_call_hook(move |id| hook.called(id));
    let (time, value) = best_of(&native, w.function, w.n_native, 5);
    let jit_ns = time.as_nanos() as f64 / units(w.name, w.n_native);
    // (the native answer for the interpreter's size must be the interpreter's)
    if let (Some(want), Arg::Int(got)) = (w.expect, native.call(w.function, &[Arg::Int(w.n_vm)]).unwrap()) {
        assert_eq!(got, want, "{} natively", w.name);
    }
    let _ = value;
    // a VM that tiers by itself: the whole run, compile latency included
    let runtime = Arc::new(Runtime::new());
    let auto = Vm::with_runtime(runtime.clone());
    auto.set_leak_report(false);
    auto.add_built(&built).unwrap();
    let tiering = Arc::new(Tiering::start(runtime, &built, Policy { threshold: 20, level: level(), check: false }).unwrap());
    tiering.attach(&auto);
    let start = Instant::now();
    auto.call(w.function, &[Arg::Int(w.n_native)]).unwrap();
    let tiered_ns = start.elapsed().as_nanos() as f64 / units(w.name, w.n_native);
    Row { load, first, vm_ns, compile, jit_ns, tiered_ns }
}

/// The optimization level of the JIT (`PERF_LEVEL=1`; default 2).
fn level() -> u8 {
    std::env::var("PERF_LEVEL").ok().and_then(|l| l.parse().ok()).unwrap_or(2)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let all = workloads();
    // `vm NAME`: only the interpreter, repeated, for a profiler
    if args.first().map(String::as_str) == Some("vm") {
        let name = args.get(1).map(String::as_str).unwrap_or("spin");
        let w = all.iter().find(|w| w.name == name).expect("a workload");
        let vm = Vm::new();
        vm.set_leak_report(false);
        let built = (w.build)();
        vm.add_built(&built).unwrap();
        for _ in 0..30 {
            best_of(&vm, w.function, w.n_vm, 1);
        }
        return;
    }
    // `tiered NAME`: only the run of a VM that tiers by itself (with DARK_JIT_TRACE=1 the compiles are shown, with times from the start)
    if args.first().map(String::as_str) == Some("tiered") {
        let name = args.get(1).map(String::as_str).unwrap_or("calls");
        let w = all.iter().find(|w| w.name == name).expect("a workload");
        let built = (w.build)();
        for _ in 0..3 {
            let runtime = Arc::new(Runtime::new());
            let auto = Vm::with_runtime(runtime.clone());
            auto.set_leak_report(false);
            auto.add_built(&built).unwrap();
            let tiering = Arc::new(Tiering::start(runtime, &built, Policy { threshold: 20, level: level(), check: false }).unwrap());
            if std::env::var_os("NO_INLINE").is_some() {
                tiering.disable_inlining();
            }
            if std::env::var_os("NO_SPECULATION").is_some() {
                tiering.disable_speculation();
            }
            tiering.attach(&auto);
            eprintln!("---- run");
            let start = Instant::now();
            auto.call(w.function, &[Arg::Int(w.n_native)]).unwrap();
            eprintln!("run: {:.3} ns/unit, {:?}", start.elapsed().as_nanos() as f64 / units(w.name, w.n_native), start.elapsed());
        }
        return;
    }
    // `compile NAME`: native code of a workload made again and again (new JIT each time), for a profiler
    if args.first().map(String::as_str) == Some("compile") {
        let name = args.get(1).map(String::as_str).unwrap_or("matmul");
        let w = all.iter().find(|w| w.name == name).expect("a workload");
        let built = (w.build)();
        for _ in 0..std::env::var("ROUNDS").ok().and_then(|r| r.parse().ok()).unwrap_or(300) {
            let runtime = Arc::new(Runtime::new());
            let tiering = Tiering::start(runtime, &built, Policy { threshold: 1, level: level(), check: false }).unwrap();
            for (_, id) in tiering.functions().to_vec() {
                tiering.request(id);
            }
            assert!(tiering.wait_idle(Duration::from_secs(120)));
        }
        return;
    }
    // `load N`: a cold start of a module of N functions (a mix of the workloads): the time the VM takes to be ready, which is what a short run pays
    if args.first().map(String::as_str) == Some("load") {
        let n: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(500);
        let mut b = Builder::new();
        let (i64, index) = (b.i64(), b.index());
        for k in 0..n {
            b.func(&format!("f{k}")).arg("n", i64).returns(&[i64]).define(|b, a| {
                let (zero, one) = (b.const_index(0), b.const_index(1));
                let (z, c) = (b.const_int(i64, k as i64), b.index_cast(a[0], index));
                let r = b.for_loop(zero, c, one, &[z], |b, i, acc| {
                    let i = b.index_cast(i, i64);
                    let p = b.addi(acc[0], i);
                    let q = b.muli(p, i);
                    b.xori(q, i)
                });
                let two = b.const_int(i64, 2);
                b.addi(r[0], two)
            });
        }
        let built = b.finish().unwrap();
        for round in 0..3 {
            let start = Instant::now();
            let vm = Vm::new();
            vm.add_built(&built).unwrap();
            let load = start.elapsed();
            let start = Instant::now();
            vm.call("f0", &[Arg::Int(10)]).unwrap();
            println!("round {round}: {n} functions: load {load:?} ({:.1} us each), first call {:?}", load.as_secs_f64() * 1e6 / n as f64, start.elapsed());
        }
        return;
    }
    // `dump NAME`: the IR the interpreter runs for a workload (after the VM's checks and lowering)
    if args.first().map(String::as_str) == Some("dump") {
        use dark_lang_dil::parser::{pass::{PassManager, PassRegistry, Pipeline}, passes::{VM_CHECKS, VM_LOWER, register_standard}};
        use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
        let name = args.get(1).map(String::as_str).unwrap_or("matmul");
        let w = all.iter().find(|w| w.name == name).expect("a workload");
        let mut built = (w.build)();
        built.module.target = dark_lang_features::target::TargetSpec::host(true);
        built.module.export_symbols(dark_lang_dil::vm::runtime_symbols());
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        for passes in [VM_CHECKS, VM_LOWER] {
            let mut manager = PassManager::new();
            manager.set_pipeline(Pipeline::parse(passes, &registry).unwrap()).keep_going(true);
            let _ = manager.run(&built.ctx, &mut built.module, &consumer, &codes);
        }
        let mut text = String::new();
        let mut dumper = dark_lang_dil::parser::ir::dumper::Writer::new(&mut text);
        dumper.write_module(&built.ctx, &built.module).unwrap();
        println!("{text}{}", capture.take());
        return;
    }
    // `osr NAME`: what became of each loop header of a workload run by a self-tiering VM
    if args.first().map(String::as_str) == Some("osr") {
        let name = args.get(1).map(String::as_str).unwrap_or("matmul");
        let w = all.iter().find(|w| w.name == name).expect("a workload");
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.set_leak_report(false);
        let built = (w.build)();
        vm.add_built(&built).unwrap();
        let tiering = Arc::new(Tiering::start(runtime, &built, Policy { threshold: 20, level: level(), check: false }).unwrap());
        tiering.attach(&vm);
        let start = Instant::now();
        let n = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(w.n_native.min(w.n_vm * 4));
        vm.call(w.function, &[Arg::Int(n)]).unwrap();
        println!("{:?} for n = {n}", start.elapsed());
        tiering.wait_idle(Duration::from_secs(60));
        for h in 0..20 {
            if let Some(o) = tiering.osr_outcome(w.function, h) {
                println!("header {h}: {o:?}");
            }
        }
        return;
    }
    let value_of = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let mut kept: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    if let Some(path) = value_of("--compare").or_else(|| value_of("--check")) {
        for line in std::fs::read_to_string(&path).expect("the kept numbers").lines() {
            let mut parts = line.split('\t');
            let name = parts.next().unwrap().to_owned();
            kept.insert(name, parts.map(|p| p.parse().unwrap()).collect());
        }
    }
    println!(
        "{:<9} {:>9} {:>9} {:>10} {:>10} {:>9} {:>11}",
        "", "load ms", "first ms", "vm ns/u", "compile ms", "jit ns/u", "tiered ns/u"
    );
    let mut table = String::new();
    // `--check FILE [--max PERCENT]`: like `--compare`, and the exit status says whether a speed column went back by more than PERCENT (default 40)
    let limit: f64 = value_of("--max").and_then(|m| m.parse().ok()).unwrap_or(40.0);
    let mut slower: Vec<String> = Vec::new();
    for w in &all {
        let r = measure(w);
        let numbers = [ms(r.load), ms(r.first), r.vm_ns, ms(r.compile), r.jit_ns, r.tiered_ns];
        println!(
            "{:<9} {:>9.2} {:>9.2} {:>10.2} {:>10.1} {:>9.3} {:>11.3}",
            w.name, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], numbers[5]
        );
        if let (Some(old), true) = (kept.get(w.name), args.iter().any(|a| a == "--check")) {
            // (the speed columns: the interpreter, the JIT's compile time, native code, the VM that tiers by itself)
            for (i, label) in [(2, "vm"), (3, "compile"), (4, "jit"), (5, "tiered")] {
                if numbers[i] > old[i] * (1.0 + limit / 100.0) {
                    slower.push(format!("{} {label}: {:.2} against {:.2}", w.name, numbers[i], old[i]));
                }
            }
        }
        if let Some(old) = kept.get(w.name) {
            let change: Vec<String> = numbers
                .iter()
                .zip(old)
                .map(|(new, old)| format!("{:>+8.0}%", (new / old - 1.0) * 100.0))
                .collect();
            println!("{:<9} {}   (change since the kept numbers; negative is faster)", "", change.join(" "));
        }
        table.push_str(&format!(
            "{}\t{}\n",
            w.name,
            numbers.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("\t")
        ));
    }
    if let Some(path) = value_of("--save") {
        std::fs::write(&path, table).expect("write the numbers");
        println!("saved to {path}");
    }
    if !slower.is_empty() {
        eprintln!("slower by more than {limit}%:\n  {}", slower.join("\n  "));
        std::process::exit(1);
    }
}
