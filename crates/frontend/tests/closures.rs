//! End-to-end tests for refined closures (item 1.4):
//! - Swift-style explicit capture lists `{ [move x, in y, &z, n = expr, ..] ... }` with C++ closed semantics (`E328`)
//! - Capture mutability enforcement via existing `in` / `inout` / `move` modes (`E329`)
//! - Escape analysis & `@copy` auto-copy (`E330`)
//! - Concrete zero-heap escaping value closures (`-> some fn(A) -> R`), direct monomorphic calls, stateful env mutation,
//!   and coercion to non-escaping borrowed `fn(A) -> R` / `inout fn(A) -> R`
//! - Thin 8-byte C function pointers (`cc = .c` callbacks)

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn compile(src: &str) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` declared");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let res = lowered.map(|p| (p.built, p.roots[0].1.clone()));
    (res, report)
}

fn check_only(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let fns: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && matches!(entity.kind, EntityKind::Function(_))
        })
        .map(|f| fe.key(UnitId::Entity(f), EntityStage::Body))
        .collect();
    let _ = fe.run(&fns);
    consumer.take()
}

fn run(src: &str, args: &[Value]) -> (Value, String) {
    let (built, report) = compile(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (built, main) = built.expect("lowering succeeded");
    let ir_text = built.text();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).unwrap_or_else(|e| panic!("VM load failed: {e}\nIR:\n{ir_text}"));
    let val = vm.call(&main, args).unwrap_or_else(|e| panic!("VM call failed: {e}\nIR:\n{ir_text}"));
    (val, ir_text)
}

#[test]
fn explicit_capture_lists_parse_check_and_run() {
    let src = "\
use std.core.base
use std.core.ops

apply :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)
applyMut :: fn(x: i64, f: inout fn(i64) -> ()) { f(x) }

main :: fn() -> i64 {
    // 1. Captureless `{ [] ... }`
    a := apply(10, { [] |x: i64| x + 1 })

    // 2. Bare `[k]` snapshots `@copy` value (subsequent mutation to outer `k` does NOT affect closure)
    k := 5i64
    snap := { [k] |x: i64| x + k }
    k = 999
    b := apply(10, snap)

    // 3. Explicit `[in v]` borrows outer variable (sees later outer updates while non-escaping)
    v := 3i64
    borrowed := { [in v] |x: i64| x + v }
    v = 7
    c := apply(10, borrowed)

    // 4. Explicit `[&sum]` and `[inout sum]` mutate outer local
    sum := 0i64
    applyMut(12, { [&sum] |x: i64| sum = sum + x })
    applyMut(8, { [inout sum] |x: i64| sum = sum + x })

    // 5. Capture initializer `[n = base * 2 + 1]` + shadowing `[base = base + 10]` + `$0` shorthand
    base := 4i64
    d := apply(10, { [n = base * 2 + 1] $0 + n })
    e := apply(1, { [base = base + 10] $0 + base })

    // 6. `[.., n = base + 5]` opts back into default capture for unlisted locals
    other := 2i64
    f := apply(1, { [.., n = base + 5] |x: i64| x + n + other })

    // 7. `{ [1, 2, 3] }` still parses as an array literal block (no grammar ambiguity!)
    arr := { [1i64, 2i64, 3i64] }
    g := arr[0] + arr[1] + arr[2]

    // a=11, b=15, c=17, sum=20, d=19, e=15, f=12, g=6 => total = 115
    return a + b + c + sum + d + e + f + g
}
";
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(115));
}

#[test]
fn closed_capture_list_and_duplicate_diagnostics_e328() {
    let src = "\
use std.core.base
use std.core.ops

apply :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)

badEmpty :: fn() -> i64 {
    outer := 5i64
    return apply(1, { [] |x: i64| x + outer })
}

badUnlisted :: fn() -> i64 {
    a := 1i64
    b := 2i64
    return apply(1, { [a] |x: i64| x + a + b })
}

badDup :: fn() -> i64 {
    a := 1i64
    return apply(1, { [a, a] |x: i64| x + a })
}

badOut :: fn() -> i64 {
    a := 1i64
    return apply(1, { [out a] |x: i64| x + a })
}

badModeInit :: fn() -> i64 {
    a := 1i64
    return apply(1, { [move n = a + 1] |x: i64| x + n })
}
";
    let report = check_only(src);
    assert!(report.contains("E328"), "expected E328 diagnostics, got:\n{report}");
    assert!(report.contains("cannot capture `outer`"), "expected captureless error:\n{report}");
    assert!(report.contains("cannot capture `b`"), "expected unlisted capture error:\n{report}");
    assert!(report.contains("duplicate capture `a`"), "expected duplicate capture error:\n{report}");
    assert!(report.contains("`out` is not a valid closure capture mode"), "expected bad out capture:\n{report}");
    assert!(report.contains("capture initializer"), "expected bad mode+init error:\n{report}");
}

#[test]
fn closure_mode_enforcement_in_inout_move_e329() {
    // Diagnostics: mutating closure passed to `in fn`, consuming closure passed to `in`/`inout fn`.
    let bad = "\
use std.core.base
use std.core.ops

Token :: struct: ~Copy { id: i64 }

consume :: fn(t: move Token) -> i64 = t.id
readOnly :: fn(x: i64, f: in fn(i64) -> ()) { f(x) }
runIn :: fn(f: in fn() -> i64) -> i64 = f()
runInout :: fn(f: inout fn() -> i64) -> i64 = f()

badMutIn :: fn() -> i64 {
    sum := 0i64
    readOnly(10, { sum = sum + $0 })
    return sum
}

badNamedMutIn :: fn() -> i64 {
    sum := 0i64
    cb := { |x: i64| sum = sum + x }
    readOnly(10, cb)
    return sum
}

badMoveIn :: fn() -> i64 {
    tok := Token.{ id = 7 }
    return runIn({ consume(move tok) })
}

badMoveInout :: fn() -> i64 {
    tok := Token.{ id = 9 }
    return runInout({ consume(move tok) })
}
";
    let report = check_only(bad);
    let e329_count = report.matches("E329").count();
    assert!(
        e329_count >= 4,
        "expected at least 4 E329 errors (got {e329_count}):\n{report}"
    );

    // Valid execution: inline closure on `inout fn` (no `&`), named closure with `&cb`,
    // consuming closure on `move fn`, and `arr.forEach { ... }`.
    let good = "\
use std.core.base
use std.core.ops
use std.core.iter

Token :: struct { id: i64 }

consume :: fn(t: move Token) -> i64 = t.id
applyMut :: fn(x: i64, f: inout fn(i64) -> ()) { f(x) }
runOnce :: fn(f: move fn() -> i64) -> i64 = f()

main :: fn() -> i64 {
    sum := 0i64
    // Inline closure literal on `inout fn` omits `&`
    applyMut(10, { sum = sum + $0 })
    // Named closure local on `inout fn` uses `&cb`
    cb := { |x: i64| sum = sum + x * 2 }
    applyMut(5, &cb)
    // `forEach` takes `inout fn`
    arr := [1i64, 2i64, 3i64, 4i64]
    arr.forEach { sum = sum + $0 }
    // One-shot consuming closure on `move fn`
    tok := Token.{ id = 12 }
    v := runOnce({ consume(move tok) })
    // sum = 10 + 10 + 10 = 30, v = 12 => 42
    return sum + v
}
";
    let (val, _ir) = run(good, &[]);
    assert_eq!(val, Value::Int(42));
}

#[test]
fn closure_escape_analysis_and_auto_copy_e330() {
    let bad = "\
use std.core.base
use std.core.ops

Boxed :: struct: ~Copy { v: i64 }

badInoutEscape :: fn() -> some fn(i64) -> i64 {
    acc := 0i64
    return { [&acc] |x: i64| acc = acc + x; acc }
}

badNonCopyInEscape :: fn() -> some fn() -> i64 {
    b := Boxed.{ v = 42 }
    return { b.v }
}

badFatFnEscape :: fn(k: i64) -> fn(i64) -> i64 {
    return move { $0 + k }
}
";
    let report = check_only(bad);
    let e330_count = report.matches("E330").count();
    assert!(
        e330_count >= 2,
        "expected at least 2 E330 escape errors (got {e330_count}):\n{report}"
    );
    assert!(report.contains("inout"), "expected inout escape diagnostic:\n{report}");
    assert!(report.contains("non-`Copy`"), "expected non-copy in escape diagnostic:\n{report}");

    // Valid escapes:
    // 1. Captureless closure escaping as `-> fn(i64) -> i64` (null env ptr)
    // 2. `@copy` `in` capture auto-copied when returning `-> some fn(i64) -> i64`
    let good = "\
use std.core.base
use std.core.ops

makeCapturelessFn :: fn() -> fn(i64) -> i64 = { [] $0 * 2 }

makeAutoCopyAdder :: fn(k: i64) -> some fn(i64) -> i64 {
    offset := k + 1
    // `offset` is `@copy` (i64) and captured `in` — auto-copied by value on escape!
    return { |x: i64| x + offset }
}

main :: fn() -> i64 {
    f := makeCapturelessFn()
    g := makeAutoCopyAdder(9)
    // f(11) = 22, g(10) = 20 => 42
    return f(11) + g(10)
}
";
    let (val, _ir) = run(good, &[]);
    assert_eq!(val, Value::Int(42));
}

#[test]
fn concrete_some_fn_value_closures_zero_heap_direct_call_and_coercion() {
    let src = "\
use std.core.base
use std.core.ops

// 1. Concrete value closure capturing `k: i64` inline by value
makeAdder :: fn(k: i64) -> some fn(i64) -> i64 = move { $0 + k }

// 2. Captureless 0-byte concrete value closure
makeDouble :: fn() -> some fn(i64) -> i64 = { [] $0 * 2 }

// 3. Stateful escaping value closure mutating its own env in-place across calls!
makeCounter :: fn(start: i64) -> some fn() -> i64 = { [n = start] n = n + 1; n }

// 4. Generic function returning `-> some fn(T) -> T`
makeAdderG :: fn(k: $T) -> some fn(T) -> T where Integer(T) = move { $0 + k }

// 5. Borrowed `fn(...)` & `in some fn(...)` & `inout fn(...)` consumers
apply :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)
applySome :: fn(x: i64, f: in some fn(i64) -> i64) -> i64 = f(x)
stepTwice :: fn(f: inout fn() -> i64) -> i64 = f() + f()

main :: fn() -> i64 {
    // Direct calls on concrete `some fn` values (zero `call_indirect`, zero heap!)
    add10 := makeAdder(10)
    r1 := add10(5)

    // Captureless 0-byte `some fn`
    dbl := makeDouble()
    r2 := dbl(4)

    // Stateful `some fn` mutated in-place across direct calls AND via coerced `inout fn`!
    ctr := makeCounter(0)
    c1 := ctr()
    c2 := ctr()
    c34 := stepTwice(&ctr)

    // Generic `-> some fn`
    addG := makeAdderG(7i64)
    r3 := addG(3)

    // Coercion of `some fn` -> `fn` and `in some fn`
    r4 := apply(2, add10)
    r5 := applySome(3, dbl)

    // r1=15, r2=8, c1=1, c2=2, c34=3+4=7, r3=10, r4=12, r5=6 => total = 61
    return r1 + r2 + c1 + c2 + c34 + r3 + r4 + r5
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(61));
    // Verify `makeAdder` returns inline env struct directly (no `llvm.alloca` in `makeAdder`)
    // and direct calls on `add10`/`dbl`/`ctr`/`addG` lower to direct `func.call @...$cl0`!
    assert!(
        ir.contains("$cl0"),
        "expected lambda-lifted closure symbol in IR:\n{ir}"
    );
    // Verify `main` invokes `@makeAdder...$cl0` directly via `func.call`, NOT `func.call_indirect`
    let main_ir = ir
        .split("func.func @\"main$")
        .nth(1)
        .or_else(|| ir.split("func.func @main").nth(1))
        .unwrap_or_else(|| panic!("main function not found in IR:\n{ir}"));
    let main_body = main_ir.split("\nfunc.func").next().unwrap_or(main_ir);
    assert!(
        !main_body.contains("func.call_indirect"),
        "direct calls on `some fn` values in `main` must NOT use `func.call_indirect`!\n{main_body}"
    );
    // Verify `makeAdder` packs captures inline by value with zero stack `llvm.alloca`!
    let adder_ir = ir
        .split("func.func private @\"makeAdder$")
        .nth(1)
        .unwrap_or_else(|| panic!("makeAdder function not found in IR:\n{ir}"));
    let adder_body = adder_ir.split("\nfunc.func").next().unwrap_or(adder_ir);
    assert!(
        !adder_body.contains("llvm.alloca"),
        "`makeAdder -> some fn` must return inline env struct by value with zero `llvm.alloca`!\n{adder_body}"
    );
}

#[test]
fn thin_c_function_pointer_callbacks() {
    // Reject capturing closures passed to a `cc = .c` function with E330.
    let bad = "\
use std.core.base
use std.core.ops

@export(\"c_apply_bad\", cc = .c)
cApply :: fn(x: i64, cb: fn(i64) -> i64) -> i64 = cb(x)

bad :: fn(k: i64) -> i64 {
    return cApply(10, { |v: i64| v + k })
}
";
    let report = check_only(bad);
    assert!(
        report.contains("E330") && report.contains("cc = .c"),
        "expected E330 rejecting capturing closure for C callback, got:\n{report}"
    );

    // Valid: captureless `{ [] ... }` closure AND plain Dark function coerce to thin 8-byte C callbacks!
    let good = "\
use std.core.base
use std.core.ops

@export(\"c_apply\", cc = .c)
cApply :: fn(x: i64, cb: fn(i64) -> i64) -> i64 = cb(x)

triple :: fn(v: i64) -> i64 = v * 3

main :: fn() -> i64 {
    a := cApply(10, { [] |v: i64| v + 2 })
    b := cApply(10, triple)
    return a + b
}
";
    let (val, ir) = run(good, &[]);
    assert_eq!(val, Value::Int(42));
    // Verify `@c_apply` takes an 8-byte `!llvm.ptr` (NOT a 16-byte struct) and trampolines use `cc = "c"`!
    assert!(
        ir.contains("@c_apply(") && ir.contains("%cb: !llvm.ptr"),
        "expected thin `!llvm.ptr` callback parameter on `@c_apply`:\n{ir}"
    );
    assert!(
        ir.contains("$c_cb"),
        "expected thin `$c_cb` C callback trampoline in IR:\n{ir}"
    );
}

#[test]
fn placeholder_currying_and_rest_partial_application_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.range

Point :: struct {
    x: i64,
    y: i64,
}

extend Point {
    scaled :: fn(in self, a: i64, b: i64, c: i64) -> i64 = self.x * a + self.y * b + c
}

add :: fn(a: i64, b: i64) -> i64 = a + b
combine :: fn(a: i64, b: i64, c: i64, d: i64) -> i64 = a * 1000 + b * 100 + c * 10 + d
withDefault :: fn(a: i64, b: i64 = 7) -> i64 = a * 10 + b
apply1 :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)
apply2 :: fn(x: i64, y: i64, f: fn(i64, i64) -> i64) -> i64 = f(x, y)
applyPred :: fn(x: i64, f: fn(i64) -> bool) -> i64 = if f(x) { 1 } else { 0 }
applyBool :: fn(b: bool, f: fn(bool) -> bool) -> i64 = if f(b) { 1 } else { 0 }
applyPt :: fn(p: Point, f: fn(Point) -> i64) -> i64 = f(p)
sumRange :: fn(r: Range(i64)) -> i64 {
    acc := 0i64
    for v in r {
        acc = acc + v
    }
    return acc
}

main :: fn(k: i64) -> i64 {
    // 1. Expression currying (`_ > 0`, `_ > k`, `k + _`, `_ * k + 1`, `_ + _`, `-_`, `!_`, `(_ + 1) * 2`, `_.x + 1`)
    e1 := applyPred(5, _ > 0)                  // 1
    e2 := applyPred(5, _ > k)                  // k=2 => 1
    e3 := apply1(10, k + _)                    // 12
    e4 := apply1(4, _ * k + 1)                 // 9
    e5 := apply2(3, 7, _ + _)                  // 10
    e6 := apply1(6, -_)                        // -6
    e7 := applyBool(false, !_)                 // 1
    e8 := apply1(3, (_ + 1) * 2)               // 8
    e9 := applyPt(Point.{ x = 9, y = 4 }, _.x + 1) // 10

    // 2. Single-hole & named-hole partial application (standalone + contextual + defaults)
    p1 := add(k, _)
    p2 := add(_, 5)
    p3 := combine(d = _, b = 2, a = _, c = 3)
    p4 := withDefault(_)
    r1 := p1(8) + p2(3) + p3(4, 1) + p4(5)     // 10 + 8 + 1234 + 57 = 1309

    // 3. Rest `..` partial application (`f(_, a, ..)`, `f(a, .., b = 4)`, `f(a = _, .., _)`, `f(1, .., 4)`, 0-arg thunk)
    c1 := combine(_, k, ..)                    // fn(a, c, d) -> combine(a, k, c, d)
    c2 := combine(k, .., d = 4)                // fn(b, c) -> combine(k, b, c, 4)
    c3 := combine(a = _, .., _)                // fn(a, b, c, d) -> combine(a, b, c, d)
    c4 := combine(1, .., 4)                    // fn(b, c) -> combine(1, b, c, 4)
    c5 := combine(1, 2, 3, 4, ..)              // fn() -> 1234
    r2 := c1(1, 3, 4) + c2(2, 3) + c3(1, 2, 3, 4) + c4(2, 3) + c5()
    // 1234 + 2234 + 1234 + 1234 + 1234 = 7170

    // 4. Method & function-value partial application with `_` and `..`
    pt := Point.{ x = 10, y = 2 }
    m1 := pt.scaled(_, .., c = 5)              // fn(a, b) -> 10*a + 2*b + 5
    fnVal: fn(i64, i64, i64) -> i64 = c1
    v1 := fnVal(1, ..)                         // fn(c, d) -> combine(1, k, c, d)
    r3 := m1(3, 4) + v1(3, 4)                  // (30+8+5=43) + 1234 = 1277

    // 5. Range `0..n` inside a call is NOT confused with `..` partial application!
    rng := sumRange(0i64..5i64)               // 0+1+2+3+4 = 10

    // Total: (1+1+12+9+10-6+1+8+10 = 46) + 1309 + 7170 + 1277 + 10 = 9812
    return e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9 + r1 + r2 + r3 + rng
}
";
    let (val, _ir) = run(src, &[Value::Int(2)]);
    assert_eq!(val, Value::Int(9812));

    // Reject duplicate `..` in a single partial application call cleanly.
    let bad = "\
use std.core.base
combine :: fn(a: i64, b: i64, c: i64) -> i64 = a + b + c
bad :: fn() -> i64 {
    f := combine(.., ..)
    return 0
}
";
    let report = check_only(bad);
    assert!(
        report.contains("at most one `..`"),
        "expected duplicate `..` diagnostic, got:\n{report}"
    );
}

#[test]
fn thin_fn_pointers_end_to_end_and_diagnostics() {
    let src = r#"
use std.core.base
use std.core.ops
use std.core.mem.{ sizeOf }
use std.core.option.{ Option }

Big4 :: struct { a: i64, b: i64, c: i64, d: i64 }

Callbacks :: struct {
    f: fn.thin(i64) -> i64,
    opt: Option(fn.thin(i64) -> i64),
    big: fn.thin(Big4) -> i64,
}

double :: fn(x: i64) -> i64 = x * 2
sumBig :: fn(b: Big4) -> i64 = b.a + b.b + b.c + b.d

applyThin :: fn(x: i64, f: fn.thin(i64) -> i64) -> i64 = f(x)

makeThin :: fn(flag: bool) -> fn.thin(i64) -> i64 {
    if flag {
        return { |x| x * 3 }
    }
    return fn(x: i64) -> i64 = x + 5
}

main :: fn() -> i64 {
    // 1. Sizes & non-null pointer niche: `fn.thin` and `Option(fn.thin)` are both 1 pointer word!
    if sizeOf(fn.thin(i64) -> i64) != sizeOf(usize) { return 1 }
    if sizeOf(Option(fn.thin(i64) -> i64)) != sizeOf(usize) { return 2 }
    if sizeOf(fn(i64) -> i64) != 2 * sizeOf(usize) { return 3 }
    if sizeOf(Callbacks) != 3 * sizeOf(usize) { return 4 }

    // 2. Plain function + captureless closures (returned, stored in structs/Option, passed as args).
    cbs := Callbacks.{
        f = double,
        opt = .some(makeThin(true)),
        big = sumBig,
    }
    r1 := cbs.f(10) // 20
    r2 := match cbs.opt {
        .some(g) => g(7), // 21
        .none => return 5,
    }
    r3 := applyThin(10, makeThin(false)) // 15
    r4 := applyThin(4, { $0 + 10 })      // 14
    r5 := cbs.big(Big4.{ a = 1, b = 2, c = 3, d = 4 }) // 10

    if r1 + r2 + r3 + r4 + r5 != 80 { return 6 }
    return 0
}
"#;
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(0));
    assert!(
        !ir.contains("$thin"),
        "expected thin closures to emit directly without $thin trampoline wrappers:\n{ir}"
    );
    assert!(
        !ir.contains("$cl0(%env"),
        "expected thin closure to emit without dummy %env parameter:\n{ir}"
    );

    let bad = r#"
use std.core.base
use std.core.ops

takeThin :: fn(f: fn.thin(i64) -> i64) -> i64 = f(1)

badCaptureAssign :: fn(k: i64) -> i64 {
    f: fn.thin(i64) -> i64 = { |x| x + k }
    return f(2)
}

badCaptureArg :: fn(k: i64) -> i64 {
    return takeThin({ |x| x + k })
}

badExplicitCapture :: fn(k: i64) -> i64 {
    f: fn.thin(i64) -> i64 = { [k] |x| x + k }
    return f(2)
}

badFatToThin :: fn(fat: fn(i64) -> i64) -> i64 {
    t: fn.thin(i64) -> i64 = fat
    return t(3)
}
"#;
    let rep = check_only(bad);
    let norm: String = rep.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        norm.matches("thin function pointer `fn.thin` cannot capture `k`").count() >= 3,
        "expected per-variable capture rejection for fn.thin:\n{rep}"
    );
    assert!(
        norm.contains("expected fn.thin(i64) -> i64, found fn(i64) -> i64"),
        "expected fat->thin type mismatch diagnostic:\n{rep}"
    );
}

#[test]
fn non_movable_closure_param_captured_by_nested_closure_not_double_dropped() {
    // Regression test: a `: ~Move` closure parameter (`|h|`) passed by reference into an outer
    // closure and then captured inside a nested closure must be captured by reference (not by
    // value), so its `@drop` runs exactly once when the owner drops it.
    let src = r#"
use std.core.base
use std.core.ops
use std.core.ptr.{ Ptr }

Handle :: struct: ~Move {
    id: i64,
    drops: Ptr(i64),
}

extend Handle {
    @drop
    drop :: fn(move self) {
        unsafe { self.drops.write(self.drops.read() + 1) }
    }

    value :: fn(in self) -> i64 = self.id
}

withHandle :: fn(drops: Ptr(i64), body: fn(in Handle) -> i64) -> i64 {
    h := Handle.{ id = 21, drops = drops }
    return body(h)
}

runNested :: fn(f: fn() -> i64) -> i64 = f()

main :: fn() -> i64 {
    dropCount: i64 = 0
    dropsPtr := Ptr.of(dropCount)
    sum := withHandle(dropsPtr) { |h|
        a := runNested { h.value() }
        b := runNested { h.value() }
        a + b
    }
    if dropCount != 1 {
        return 1000 + dropCount
    }
    return sum
}
"#;
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(42));
}

#[test]
fn inout_closure_param_captured_by_nested_closure_mutates_in_place() {
    // Regression test: an `inout` parameter of an outer closure captured by a nested closure
    // must be addressable (`by_ref`), allowing the inner closure to mutate fields and pass
    // `inout` sub-places directly back to the outer caller's state.
    let src = r#"
use std.core.base
use std.core.ops

AppState :: struct {
    count: i64,
    flag: bool,
}

withState :: fn(inout s: AppState, body: fn(inout AppState)) {
    body(inout s)
}

runNested :: fn(inout body: fn()) {
    body()
}

bump :: fn(inout x: i64, delta: i64) {
    x += delta
}

main :: fn() -> i64 {
    state := AppState.{ count = 10, flag = false }
    withState(inout state) { |inout s|
        runNested {
            s.count += 5
            s.flag = true
            runNested {
                bump(inout s.count, 27)
            }
        }
    }
    if !state.flag {
        return -1
    }
    return state.count
}
"#;
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(42));
}

#[test]
fn moving_non_copy_capture_in_assign_var_return_requires_move_closure() {
    // Regression test: moving a captured non-Copy value via assignment (`x.items = lines`),
    // local binding (`y := lines`), struct literal (`Boxed.{ items = lines }`), or `return`
    // inside a closure must mark the closure as `ClosureReqMode::Move` and reject passing it
    // to an `in` / `inout` closure parameter (preventing silent shallow copy + double-free).
    let bad = r#"
use std.core.base
use std.core.ptr.{ Ptr }

Owned :: struct {
    id: i64,
}

extend Owned {
    @drop
    drop :: fn(move self) {}
}

Holder :: struct {
    item: Owned,
}

Cell :: struct($T: type) {
    ptr: Ptr(T),
}

extend Cell($T) {
    mutate :: fn(in self, f: inout fn(inout T)) {
        unsafe { f(&self.ptr.*) }
    }
}

runInout :: fn(f: inout fn()) { f() }
runRet :: fn(f: in fn() -> Owned) -> Owned = f()

badAssign :: fn(c: Cell(Holder)) {
    val := Owned.{ id = 1 }
    c.mutate { |inout h|
        h.item = val
    }
}

badVar :: fn() {
    val := Owned.{ id = 2 }
    runInout {
        moved := val
        _ = moved
    }
}

badStructLit :: fn() {
    val := Owned.{ id = 3 }
    runInout {
        h := Holder.{ item = val }
        _ = h
    }
}

badReturn :: fn() -> Owned {
    val := Owned.{ id = 4 }
    return runRet {
        return val
    }
}
"#;
    let rep = check_only(bad);
    let norm: String = rep.split_whitespace().collect::<Vec<_>>().join(" ");
    let hits = norm
        .matches("closure consumes a captured value and requires a `move` function parameter")
        .count();
    assert_eq!(
        hits, 4,
        "expected 4 ClosureModeViolation diagnostics (assign, var, struct lit, return), got {hits}:\n{rep}"
    );
}

/// `v += 1` writes a capture as `v = v + 1` does, so it is captured by reference: also where the parameter is `move`.
#[test]
fn a_compound_assignment_writes_the_captured_variable() {
    let (value, said) = run(
        r#"
once :: fn(f: move fn.once()) { f() }

main :: fn() -> i64 {
    calls: i64 = 0
    once(fn() { calls += 1 })
    once(fn() { calls += 10 })
    return calls
}
"#,
        &[],
    );
    assert_eq!(value, Value::Int(11), "{said}");
}

/// A function type keeps each parameter's mode: a closure's `out` is written on every way out, a call through a value
/// marks its arguments, and a function goes only where its own modes are written.
#[test]
fn a_function_type_keeps_the_modes_of_its_parameters() {
    let (value, said) = run(
        r#"
fill :: fn(x: out i64) { x = 7 }
bump :: fn(x: inout i64) { x += 1 }

main :: fn() -> i64 {
    f: fn(out i64) = fill
    x: i64 = _
    f(out x)
    g: fn(inout i64) = bump
    g(&x)
    h: fn(inout i64) = { |v| v += 1 }
    h(&x)
    k: fn(inout i64) = { $0 += 1 }
    k(&x)
    return x
}
"#,
        &[],
    );
    assert_eq!(value, Value::Int(10), "{said}");

    let unwritten = check_only(
        r#"
main :: fn() {
    f: fn(out i64) = fn(v: out i64) {}
    x: i64 = _
    f(out x)
}
"#,
    );
    assert!(unwritten.contains("must be initialized before returning"), "{unwritten}");
    let written_on_one_way = check_only(
        r#"
main :: fn() {
    yes := false
    f: fn(out i64) = { |out v: i64| if true { v = 1 } }
    g: fn(out i64) = fn(v: out i64) { if false { v = 1 } }
    x: i64 = _
    f(out x)
    g(out x)
}
"#,
    );
    assert!(written_on_one_way.contains("must be initialized before returning"), "{written_on_one_way}");

    let unset = check_only(
        r#"
bump :: fn(x: inout i64) { x += 1 }
main :: fn() {
    f: fn(inout i64) = bump
    x: i64 = _
    f(&x)
}
"#,
    );
    assert!(unset.contains("cannot read uninitialized `x`"), "{unset}");

    let mismatch = check_only(
        r#"
take :: fn(f: fn(i64)) { f(1) }
bump :: fn(x: inout i64) { x += 1 }
main :: fn() { take(bump) }
"#,
    );
    assert!(mismatch.contains("found fn(inout i64)"), "{mismatch}");
}

/// A `{ $0 .. }` block given modes by its type has no list of parameters to look for a binding in.
#[test]
fn a_block_closure_with_modes_leaves_other_bindings_alone() {
    let said = check_only(
        r#"
main :: fn() {
    f: fn(inout i64) = { $0 += 1 }
    o: Option(i64) = .some(1)
    if o is .some(inout v) {
        v += 1
    }
}
"#,
    );
    // (the write is looked up and refused; it used to panic on the block)
    assert!(said.contains("would be lost"), "{said}");
}

/// A closure that moves a capture is followed wherever it goes: it is not kept where it could be called again.
#[test]
fn a_closure_that_moves_a_capture_is_called_once_wherever_it_goes() {
    let prelude = r#"
Text :: struct: ~Copy { n: usize }
take :: fn(s: move Text) -> usize { return s.n }
Holder :: struct { f: fn() -> usize }
Once :: struct { f: fn.once() -> usize }
"#;
    let check = |body: &str| {
        check_only(&format!(
            "{prelude}\nmain :: fn() {{\n    s := Text.{{ n = 5 }}\n    f := move {{ take(s) }}\n    {body}\n}}\n"
        ))
    };
    for body in [
        "_ = Holder.{ f = f }",
        "_ = Holder.{ f }",
        "a: fn() -> usize = f",
        "a := [f]",
        "a: fn() -> usize = if true { f } else { f }",
    ] {
        let said = check(body);
        assert!(said.contains("can only be called once"), "{body}:\n{said}");
    }
    for body in [
        "_ = f()\n    _ = f()",
        "for i in 0..2 { _ = f() }",
        "if true { _ = f() }\n    _ = f()",
        "defer { _ = f() }\n    _ = f()",
        "g := f\n    _ = g()\n    _ = g()",
    ] {
        let said = check(body);
        assert!(said.contains("moves a captured value and can only be called once"), "{body}:\n{said}");
    }
    let said = check("h := Once.{ f = f }\n    _ = h.f()\n    _ = h.f()");
    assert!(said.contains("use of moved value `h`"), "{said}");

    let (value, said) = run(
        &format!(
            "{prelude}\nmain :: fn() -> usize {{\n    s := Text.{{ n = 5 }}\n    f := move {{ take(s) }}\n    h := Once.{{ f = f }}\n    return h.f()\n}}\n"
        ),
        &[],
    );
    assert!(matches!(value, Value::Int(5)), "{value:?}\n{said}");
}
