//! End-to-end tests for:
//! 1. Generic constructor currying / partial application (`Vec3 :: Vec(_, 3)`, named holes, `..` rest, chaining,
//!    struct literal inference `Vec3.{ ... }`).
//! 2. Full package module paths without `use` (`std.core.simd.zeroVec()`, `std.core.mem.sizeOf(...)`,
//!    `std.core.option.Option(i32)`).

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::{
    parser::pass::{PassManager, PassRegistry, Pipeline},
    parser::passes::register_standard,
    vm::{Value, Vm},
};
use dark_lang_frontend::{
    ids::EntityId,
    lower,
    sched::Outcome,
    session::Frontend,
    units::{entity::EntityKind, FileStage, UnitId},
    workspace::Workspace,
};

fn run_program(src: &str) -> Result<Value, String> {
    let capture = StringConsumer::new();
    let mut fe = Frontend::new(capture.clone());
    fe.allow_project_code();
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("the std library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "partial_and_paths.dk", src);
    if !matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done) {
        return Err(format!("import failed:\n{}", capture.take()));
    }
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .ok_or_else(|| "no `main` function".to_owned())?;
    let mut prog = lower::lower(&mut fe, &[main]).map_err(|e| {
        let diags = capture.take();
        if diags.is_empty() { e } else { format!("{e}\ndiagnostics:\n{diags}") }
    })?;
    let diags = capture.take();
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(
        "verify-structure, verify-types, ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .map_err(|_| format!("DIL pipeline failed:\n{}", capture.take()))?;
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built)?;
    vm.call(&prog.roots[0].1, &[])
}

#[test]
fn generic_constructor_currying_positional_named_rest_chained_and_literals() {
    let src = r#"
Vec :: struct($T: type, $N: usize) {
    elems: [N]T,
}

Pair :: struct($A: type, $B: type) {
    a: A,
    b: B,
}

Triple :: struct($A: type, $B: type, $C: type) {
    a: A,
    b: B,
    c: C,
}

makePair :: fn($A: type, $B: type) -> type = Pair(A, B)

// Positional hole, named holes (reordered), rest placeholder, chaining, enum, and type-fn currying.
Vec3      :: Vec(_, 3)
Vec3f     :: Vec3(f32)
Vec3Named :: Vec(N = 3, T = _)
SwapPair  :: Pair(B = _, A = _)
FirstI64  :: Triple(i64, ..)
Step2     :: FirstI64(i32, _)
IntRes    :: Result(_, i64)
IntPairFn :: makePair(i64, _)

main :: fn() -> i64 {
    // 1. Concrete application of curried struct aliases (positional + named + chained)
    v1: Vec3(i64) = Vec3(i64).{ elems = [1i64, 2i64, 3i64] }
    v2: Vec3f = Vec3f.{ elems = [1.5f32, 2.5f32, 3.5f32] }
    v3: Vec3Named(i64) = Vec3Named(i64).{ elems = [4i64, 5i64, 6i64] }

    // 2. Struct literal inference through curried constructor (`Vec3.{ ... }`) and direct partial (`Vec(_, 3).{ ... }`)
    v4 := Vec3.{ elems = [10i64, 20i64, 30i64] }
    v5 := Vec(_, 3).{ elems = [7i64, 8i64, 9i64] }
    v6: Vec3 = .{ elems = [2i64, 3i64, 4i64] }

    // 3. Reordered named holes: SwapPair(bool, i64) == Pair(i64, bool)
    sp: SwapPair(bool, i64) = SwapPair(bool, i64).{ a = 11i64, b = true }

    // 4. `..` rest + chained currying: FirstI64(i32, _) -> Step2(bool) == Triple(i64, i32, bool)
    tr: Step2(bool) = Step2(bool).{ a = 12i64, b = 3i32, c = true }

    // 5. Enum currying and compile-time type-fn currying
    res: IntRes(i64) = .ok(5i64)
    rv: i64 = if res is .ok(x) { x } else { 0 }
    pf: IntPairFn(bool) = IntPairFn(bool).{ a = 6i64, b = true }

    bonus: i64 = if v2.elems[0] > 1.0f32 && sp.b && tr.c && pf.b { 1 } else { 0 }
    // (1+2+3) + (4+5+6) + 10 + 7 + 2 + 11 + (12+3) + 5 + 6 + 1 = 78
    return v1.elems[0] + v1.elems[1] + v1.elems[2]
        + v3.elems[0] + v3.elems[1] + v3.elems[2]
        + v4.elems[0] + v5.elems[0] + v6.elems[0]
        + sp.a + tr.a + tr.b.to(i64, .wrap) + rv + pf.a + bonus
}
"#;
    let val = run_program(src).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(val, Value::Int(78));
}

#[test]
fn full_package_module_paths_without_use_imports() {
    let capture = StringConsumer::new();
    let mut fe = Frontend::new(capture.clone());
    fe.allow_project_code();
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("the std library");
    let helper_pkg = fe.add_package("geomlib");
    fe.add_file(
        helper_pkg,
        "vec_ops.dk",
        r#"
zeroPair :: fn($T: type) -> [2]T = [0, 0]
"#,
    );
    let app = fe.add_package("app");
    let src = r#"
Vec :: struct($T: type, $N: usize) {
    data: std.core.simd.Simd(T, .fixed(N)),
}

PairBox :: struct($T: type) {
    data: [2]T,
}

Opt :: std.core.option.Option(_)

shadowTest :: fn() -> i64 {
    std := 40i64
    return std + 2i64
}

main :: fn() -> i64 {
    // Full package path in struct literal field!
    p := PairBox(i64).{
        data = geomlib.vec_ops.zeroPair(i64)
    }
    // Full std package path for SIMD type & static method without `use`
    v := Vec(f32, 4).{
        data = std.core.simd.Simd(f32, .fixed(4)).splat(0.0f32)
    }
    // Full package path in expression call & comptime call
    sz := std.core.mem.sizeOf(i64)
    // Full package path in type annotation and combined with generic currying
    o1: std.core.option.Option(i64) = .some(10i64)
    o2: Opt(i64) = .some(20i64)
    a: i64 = if o1 is .some(x) { x } else { 0 }
    b: i64 = if o2 is .some(x) { x } else { 0 }
    z: i64 = if p.data[0] == 0 && p.data[1] == 0 && std.core.mem.sizeOf(Vec(f32, 4)) == 16 { 1 } else { 0 }
    // 8 + 10 + 20 + 1 + 42 = 81
    return sz.to(i64, .wrap) + a + b + z + shadowTest()
}
"#;
    let file = fe.add_file(app, "partial_and_paths.dk", src);
    assert!(
        matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done),
        "import failed:\n{}",
        capture.take()
    );
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let mut prog = lower::lower(&mut fe, &[main]).unwrap_or_else(|e| {
        let diags = capture.take();
        panic!("{e}\ndiagnostics:\n{diags}")
    });
    let diags = capture.take();
    assert!(diags.is_empty(), "diagnostics:\n{diags}");
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(
        "verify-structure, verify-types, ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL pipeline failed:\n{}", capture.take()));
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).expect("vm add_built");
    let val = vm.call(&prog.roots[0].1, &[]).expect("vm call");
    assert_eq!(val, Value::Int(81));
}

#[test]
fn function_composition_via_nested_placeholders() {
    let src = r#"
use std.core.base

inc :: fn(x: i64) -> i64 = x + 1
dbl :: fn(x: i64) -> i64 = x * 2
sq  :: fn(x: i64) -> i64 = x * x
add :: fn(a: i64, b: i64) -> i64 = a + b

Scaler :: struct { k: i64 }
extend Scaler {
    scale :: fn(in self, x: i64) -> i64 = self.k * x
}

sumComposed :: fn(xs: Slice(i64), g: some fn(i64) -> i64, f: some fn(i64) -> i64) -> i64 {
    acc: i64 = 0
    for v in xs.map(f(g(_))) {
        acc = acc + v
    }
    return acc
}

main :: fn() -> i64 {
    // 1. Basic composition: f(g(_))
    h := inc(dbl(_))
    r1 := h(5) // 11

    // 2. 3-level nested composition: a(b(c(_)))
    h3 := sq(inc(dbl(_)))
    r2 := h3(3) // (3*2 + 1)^2 = 49

    // 3. Multi-hole composition: add(dbl(_), inc(_))
    both := add(dbl(_), inc(_))
    r3 := both(4, 9) // 8 + 10 = 18

    // 4. Composition with partial application: sq(add(10, _))
    partial := sq(add(10, _))
    r4 := partial(2) // 144

    // 5. Composition passed to higher-order `map`: xs.map(inc(dbl(_)))
    arr: [3]i64 = [1, 2, 3]
    xs := arr.asSlice()
    mut_sum1: i64 = 0
    for v in xs.map(inc(dbl(_))) {
        mut_sum1 = mut_sum1 + v
    } // 3 + 5 + 7 = 15

    // 6. Regular higher-order partial call must NOT lift `map`: xs.map(dbl(_))
    mut_sum2: i64 = 0
    for v in xs.map(dbl(_)) {
        mut_sum2 = mut_sum2 + v
    } // 2 + 4 + 6 = 12

    // 7. Composition with expression placeholder: xs.map(inc(_ * 3))
    mut_sum3: i64 = 0
    for v in xs.map(inc(_ * 3)) {
        mut_sum3 = mut_sum3 + v
    } // 4 + 7 + 10 = 21

    // 8. Function values / closures composed: fv(gv(_))
    fv: fn(i64) -> i64 = { |x| x + 10 }
    gv: fn(i64) -> i64 = { |x| x * 2 }
    cv := fv(gv(_))
    r5 := cv(5) // 20

    // 9. Method call composition: inc(s.scale(_))
    s := Scaler.{ k = 4 }
    ms := inc(s.scale(_))
    r6 := ms(3) // 13

    // 10. Generic `Fn`-bounded composition: xs.map(f(g(_)))
    r7 := sumComposed(xs, { |x: i64| x * 2 }, { |x: i64| x + 1 }) // 3 + 5 + 7 = 15

    // 11 + 49 + 18 + 144 + 15 + 12 + 21 + 20 + 13 + 15 = 318
    return r1 + r2 + r3 + r4 + mut_sum1 + mut_sum2 + mut_sum3 + r5 + r6 + r7
}
"#;
    let val = run_program(src).expect("nested placeholder composition should run");
    assert_eq!(val, Value::Int(318));
}

#[test]
fn custom_syntax_capture_known_attributed_and_directive_end_to_end() {
    let capture = StringConsumer::new();
    let mut fe = Frontend::new(capture.clone());
    fe.allow_project_code();
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("the std library");
    let app = fe.add_package("app");
    let _macros = fe.add_file(
        app,
        "macros.dk",
        r#"
use std.core.base

// 1. Custom `fn.syntax` (`Builds::Itself` returning `#code { ... }`)
unless :: fn.syntax(unless, cond: .expr, body: .block) -> stmt {
    #code {
        if !(#insert(cond)) {
            #insert(body)
        }
    }
}
"#,
    );
    let src = r#"
use std.core.base
use.syntax .macros

// 2. `#known(p)` on a `$$` bake parameter
scale :: fn(x: i64, $$k: i64) -> i64 {
    #if #known(k) {
        return x * k + 100
    } else {
        return x * k + 1
    }
}

main :: fn() -> i64 {
    // 1. Custom `fn.syntax`
    acc: i64 = 0
    unless false {
        acc = acc + 10
    }
    unless true {
        acc = acc + 999
    }

    // 2. `#known(p)`: baked constant vs runtime local
    a := scale(5, 3)         // 5*3 + 100 = 115
    rt: i64 = 3
    b := scale(5, rt)        // 5*3 + 1 = 16
    c: i64 = if #known(42) && !#known(rt) { 1 } else { 0 }

    // 3. `e#name` (`NodeKind::Capture`): evaluates to `e` and binds `name: Loc`
    price: i64 = 7
    count: i64 = 6
    total := price#p * count#cnt // 42
    pLine := p.line().to(u32)
    cLine := cnt.line().to(u32)
    pCol := p.col().to(u32)
    cCol := cnt.col().to(u32)
    locOk: i64 = if pLine > 0u32 && pLine == cLine && cCol > pCol { 1 } else { 0 }

    // 4. `NodeKind::Attributed`: attributed inline `fn(...)` expression
    inc := @inline fn(x: i64) -> i64 = x + 1
    d := inc(9) // 10

    // 10 + 115 + 16 + 1 + 42 + 1 + 10 = 195
    return acc + a + b + c + total + locOk + d
}
"#;
    let file = fe.add_file(app, "main.dk", src);
    assert!(
        matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done),
        "import failed:\n{}",
        capture.take()
    );
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let mut prog = lower::lower(&mut fe, &[main]).unwrap_or_else(|e| {
        let diags = capture.take();
        panic!("{e}\ndiagnostics:\n{diags}")
    });
    let diags = capture.take();
    assert!(diags.is_empty(), "diagnostics:\n{diags}");
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(
        "verify-structure, verify-types, ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL pipeline failed:\n{}", capture.take()));
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).expect("vm add_built");
    let val = vm.call(&prog.roots[0].1, &[]).expect("vm call");
    assert_eq!(val, Value::Int(195));
}

#[test]
fn build_args_and_result_methods_end_to_end() {
    let src = r#"
use std.core.base
use std.core.compiler.{ Args }

main :: fn() -> i64 {
    rawArr: [4]str = ["--release", "--target=arm64", "--out", "dist"]
    args := Args.{ raw = rawArr.asSlice() }
    ok1: i64 = if args.has("release") && args.has("target") && !args.has("missing") { 1 } else { 0 }
    ok2: i64 = match args.get("target") {
        .some(v) => if v == "arm64" { 10 } else { 0 },
        .none => 0,
    }
    ok3: i64 = match args.get("out") {
        .some(v) => if v == "dist" { 100 } else { 0 },
        .none => 0,
    }
    return ok1 + ok2 + ok3
}
"#;
    let val = run_program(src).expect("Build.Args methods should run");
    assert_eq!(val, Value::Int(111));
}
