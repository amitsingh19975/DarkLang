//! End-to-end tests for frontend -> DIL `gen` dialect generic lowering (`lower/generic.rs`).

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

fn lower_program(src: &str) -> Result<(lower::Program, String), String> {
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
    let file = fe.add_file(app, "generic_dil.dk", src);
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
    let prog = lower::lower(&mut fe, &[main]).map_err(|e| {
        let diags = capture.take();
        if diags.is_empty() { e } else { format!("{e}\ndiagnostics:\n{diags}") }
    })?;
    let diags = capture.take();
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let ir = prog.built.text();
    Ok((prog, ir))
}

fn run_vm(prog: &lower::Program) -> Result<Value, String> {
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built)?;
    let main_sym = &prog.roots[0].1;
    vm.call(main_sym, &[])
}

#[test]
fn frontend_emits_dil_gen_dialect_once_and_runs_on_vm() {
    let src = r#"
use std.core.mem.{ sizeOf, alignOf }

id :: fn(x: $T) -> T = x

swap :: fn(a: $A, b: $B) -> (B, A) = (b, a)

layoutSum :: fn($T: type) -> usize = sizeOf(T) + alignOf(T)

main :: fn() -> i64 {
    a := id(42i64)
    b := id(3.5f64)
    p := swap(10i64, true)
    s1 := layoutSum(i64)
    s2 := layoutSum(u8)
    bonus: i64 = if p.0 && b > 3.0 { 1 } else { 0 }
    return a + p.1 + s1.to(i64, .wrap) + s2.to(i64, .wrap) + bonus
}
"#;
    let (mut prog, ir) = lower_program(src).unwrap_or_else(|e| panic!("{e}"));

    // Generic functions are emitted ONCE with `!gen.t<0>` instead of eagerly monomorphized per call.
    assert!(ir.contains("!gen.t<0"), "expected DIL `!gen.t<0` generic function in IR:\n{ir}");
    assert!(ir.contains("gen.sizeof"), "expected `gen.sizeof` in IR:\n{ir}");
    assert!(ir.contains("gen.alignof"), "expected `gen.alignof` in IR:\n{ir}");
    // Verify `id` was lowered once (no `id$...$0` and `id$...$1` frontend copies).
    let id_defs: Vec<&str> = ir.lines().filter(|l| l.contains("func.func") && l.contains("@\"id$")).collect();
    assert_eq!(id_defs.len(), 1, "expected exactly 1 generic DIL definition for `id`, got:\n{id_defs:?}\nFull IR:\n{ir}");

    // Verify full DIL verification + specialization pipeline passes cleanly.
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(
        "verify-structure, verify-types, ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL specialize pipeline failed:\n{}", capture.take()));

    // Run on VM (42 + 10 + 16 + 2 + 1 = 71).
    let val = run_vm(&prog).unwrap_or_else(|e| panic!("VM failed: {e}"));
    assert_eq!(val, Value::Int(71));
}

#[test]
fn generic_dil_cleanly_falls_back_for_zst_and_comptime_if() {
    let src = r#"
id :: fn(x: $T) -> T = x

kindTag :: fn(x: $T) -> i64 {
    #if T == i64 {
        return 100
    } else {
        return 200
    }
}

main :: fn() -> i64 {
    id(())
    a := id(7i64)
    b := kindTag(a)
    c := kindTag(true)
    return a + b + c
}
"#;
    let (prog, _ir) = lower_program(src).unwrap_or_else(|e| panic!("{e}"));
    let val = run_vm(&prog).unwrap_or_else(|e| panic!("VM failed: {e}"));
    assert_eq!(val, Value::Int(307));
}

#[test]
fn generic_to_generic_calls_and_gen_dialect_ops_lower_once() {
    let src = r#"
use std.core.mem.{ sizeOf }

id :: fn(x: $T) -> T = x
outerId :: fn(x: $T) -> T = id(x)

sizeOnly :: fn($T: type) -> usize = sizeOf(T)
outerSize :: fn($T: type) -> usize = sizeOnly(T)

addWrap :: fn(a: $T, b: T) -> T = a +% b
bitXor :: fn(a: $T, b: T) -> T = a ^ b
minVal :: fn(a: $T, b: T) -> T = if a < b { a } else { b }
poly :: fn(x: $T, a: T, b: T) -> T = a * x * x + b

main :: fn() -> i64 {
    x := outerId(10i64)
    y := outerId(2.5f64)
    sz := outerSize(i64)
    w1 := addWrap(20i64, 5i64)
    w2 := addWrap(250u8, 10u8)
    bx := bitXor(15i64, 6i64)
    m1 := minVal(30i64, 12i64)
    m2 := minVal(4.5f64, 1.5f64)
    pf := poly(2.0f64, 3.0f64, 1.0f64)
    pi := poly(2i64, 3i64, 1i64)
    fbonus: i64 = if y > 2.0 && m2 < 2.0 && pf > 12.5 { 1 } else { 0 }
    // 10 + 8 + 25 + 4 + 9 + 12 + 13 + 1 = 82
    return x + sz.to(i64, .wrap) + w1 + w2.to(i64, .wrap) + bx + m1 + pi + fbonus
}
"#;
    let (mut prog, ir) = lower_program(src).unwrap_or_else(|e| panic!("{e}"));

    // Generic-to-generic calls and generic arithmetic/comparison/bitwise ops all lower once via `gen` dialect.
    assert!(ir.contains("gen.add"), "expected `gen.add` in IR:\n{ir}");
    assert!(ir.contains("gen.xor"), "expected `gen.xor` in IR:\n{ir}");
    assert!(ir.contains("gen.lt"), "expected `gen.lt` in IR:\n{ir}");
    assert!(ir.contains("gen.mul"), "expected `gen.mul` in IR:\n{ir}");
    let outer_defs: Vec<&str> = ir.lines().filter(|l| l.contains("func.func") && l.contains("@\"outerId$")).collect();
    assert_eq!(outer_defs.len(), 1, "expected 1 generic `outerId`:\n{ir}");
    let add_defs: Vec<&str> = ir.lines().filter(|l| l.contains("func.func") && l.contains("@\"addWrap$")).collect();
    assert_eq!(add_defs.len(), 1, "expected 1 generic `addWrap`:\n{ir}");
    let min_defs: Vec<&str> = ir.lines().filter(|l| l.contains("func.func") && l.contains("@\"minVal$")).collect();
    assert_eq!(min_defs.len(), 1, "expected 1 generic `minVal`:\n{ir}");

    // Full DIL verify + specialize pipeline passes cleanly.
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(
        "verify-structure, verify-types, ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL specialize pipeline failed:\n{}", capture.take()));

    let val = run_vm(&prog).unwrap_or_else(|e| panic!("VM failed: {e}"));
    assert_eq!(val, Value::Int(82));
}

#[test]
fn generic_struct_extension_methods_lower_once_via_gen_dialect() {
    let src = r#"
Pair :: struct($A: type, $B: type) {
    a: A,
    b: B,
}

extend Pair($A, $B) {
    first :: fn(self) -> A = self.a
    second :: fn(self) -> B = self.b
    flipped :: fn(self) -> Pair(B, A) = Pair(B, A).{ a = self.b, b = self.a }
}

main :: fn() -> i64 {
    p1 := Pair(i64, bool).{ a = 40i64, b = true }
    p2 := Pair(f64, i64).{ a = 3.5f64, b = 2i64 }
    f1 := p1.first()
    s2 := p2.second()
    fl := p1.flipped()
    bonus: i64 = if fl.first() && p2.first() > 3.0 { 1 } else { 0 }
    return f1 + s2 + fl.second() + bonus
}
"#;
    let (mut prog, ir) = lower_program(src).unwrap_or_else(|e| panic!("{e}"));

    let first_defs: Vec<&str> = ir.lines().filter(|l| l.contains("func.func") && l.contains("@\"first$")).collect();
    assert_eq!(first_defs.len(), 1, "expected 1 generic DIL `first` method:\n{ir}");
    assert!(ir.contains("!gen.t<0"), "expected `!gen.t<0` in generic extension IR:\n{ir}");

    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(
        "verify-structure, verify-types, ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL specialize pipeline failed:\n{}", capture.take()));

    // 40 + 2 + 40 + 1 = 83
    let val = run_vm(&prog).unwrap_or_else(|e| panic!("VM failed: {e}"));
    assert_eq!(val, Value::Int(83));
}

#[test]
fn generic_slice_loops_zero_one_and_unsigned_cmp_lower_once() {
    let src = r#"
sumSlice :: fn(xs: Slice($T)) -> T {
    acc: T = 0
    for i in 0..xs.len() {
        acc = acc +% xs[i]
    }
    return acc
}

sumSliceFloat :: fn(xs: Slice($T)) -> T {
    acc: T = 0
    for i in 0..xs.len() {
        acc = acc + xs[i]
    }
    return acc
}

addOne :: fn(x: $T) -> T = x +% 1
addOneF :: fn(x: $T) -> T = x + 1

minVal :: fn(a: $T, b: T) -> T = if a < b { a } else { b }
maxVal :: fn(a: $T, b: T) -> T = if a > b { a } else { b }

main :: fn() -> i64 {
    a1: Slice(i32) = [1i32, 2i32, 3i32, 4i32]
    a2: Slice(i64) = [10i64, 20i64]
    a3: Slice(u8) = [5u8, 10u8, 15u8]
    a4: Slice(f64) = [1.5f64, 2.5f64]
    s1 := sumSlice(a1)
    s2 := sumSlice(a2)
    s3 := sumSlice(a3)
    s4 := sumSliceFloat(a4)
    o1 := addOne(9i64)
    o2 := addOneF(2.0f64)
    // Unsigned comparisons with high bit set (200u8 > 50u8, whereas signed i8(-56) < 50).
    u_min := minVal(200u8, 50u8)
    u_max := maxVal(200u8, 50u8)
    s_min := minVal(-5i64, 10i64)
    bonus: i64 = if s4 > 3.9 && o2 > 2.9 { 1 } else { 0 }
    // 10 + 30 + 30 + 10 + 50 + 200 + (-5) + 1 = 326
    return s1.to(i64, .wrap) + s2 + s3.to(i64, .wrap) + o1 + u_min.to(i64, .wrap) + u_max.to(i64, .wrap) + s_min + bonus
}
"#;
    let (mut prog, ir) = lower_program(src).unwrap_or_else(|e| panic!("{e}"));

    assert!(ir.contains("gen.zero"), "expected `gen.zero` in IR:\n{ir}");
    assert!(ir.contains("gen.one"), "expected `gen.one` in IR:\n{ir}");
    assert!(ir.contains("memref<?x!gen.t<0"), "expected `memref<?x!gen.t<0` in IR:\n{ir}");
    assert!(ir.contains("unsigned"), "expected `{{unsigned}}` on unsigned `gen.lt`/`gen.gt` in IR:\n{ir}");
    let sum_defs: Vec<&str> = ir.lines().filter(|l| l.contains("func.func") && l.contains("@\"sumSlice$")).collect();
    assert_eq!(sum_defs.len(), 1, "expected 1 generic `sumSlice`:\n{ir}");

    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(
        "verify-structure, verify-types, ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL specialize pipeline failed:\n{}", capture.take()));

    let val = run_vm(&prog).unwrap_or_else(|e| panic!("VM failed: {e}"));
    assert_eq!(val, Value::Int(326));
}

#[test]
fn generic_fixed_array_value_params_and_pre_specialize_inlining() {
    let src = r#"
idArr :: fn($T: type, $N: usize, a: [N]T) -> [N]T = a

addWrap :: fn(a: $T, b: T) -> T = a +% b
quadWrap :: fn(x: $T) -> T = addWrap(addWrap(x, x), addWrap(x, x))

main :: fn() -> i64 {
    a1: [2]i32 = [3i32, 7i32]
    a2: [4]u8 = [1u8, 2u8, 3u8, 4u8]
    b1 := idArr(i32, 2, a1)
    b2 := idArr(u8, 4, a2)
    q1 := quadWrap(5i64)
    q2 := quadWrap(3i32)
    // (3 + 7) + (1 + 4) + 20 + 12 = 47
    return b1[0].to(i64, .wrap) + b1[1].to(i64, .wrap) + b2[0].to(i64, .wrap) + b2[3].to(i64, .wrap) + q1 + q2.to(i64, .wrap)
}
"#;
    let (mut prog, ir) = lower_program(src).unwrap_or_else(|e| panic!("{e}"));

    let arr_defs: Vec<&str> = ir.lines().filter(|l| l.contains("func.func") && l.contains("@\"idArr$")).collect();
    assert_eq!(arr_defs.len(), 1, "expected 1 generic `idArr` with value param:\n{ir}");

    // Run `inline` BEFORE `specialize`: `addWrap` should be inlined into `quadWrap` while still generic!
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pre_inline = Pipeline::parse("verify-structure, verify-types, inline", &registry).expect("valid pipeline");
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.set_pipeline(pre_inline).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL pre-specialize inline failed:\n{}", capture.take()));

    let after_inline = prog.built.text();
    // `quadWrap` should still be generic and have its `addWrap` calls inlined directly as `gen.add`.
    let quad_idx = after_inline.find("func.func private @\"quadWrap$").expect("quadWrap def present");
    let quad_end = after_inline[quad_idx..].find("\n}").map(|o| quad_idx + o).unwrap_or(after_inline.len());
    let quad_body = &after_inline[quad_idx..quad_end];
    assert!(
        !quad_body.contains("func.call") && quad_body.contains("gen.add"),
        "expected `addWrap` to be inlined into generic `quadWrap` before specialization:\n{quad_body}"
    );

    // Finish specialization and execute on VM.
    let spec_pipe = Pipeline::parse(
        "ownership, specialize, ownership-instances, verify-dialects",
        &registry,
    )
    .expect("valid pipeline");
    manager.set_pipeline(spec_pipe).keep_going(true);
    manager
        .run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("DIL specialize pipeline failed:\n{}", capture.take()));

    let val = run_vm(&prog).unwrap_or_else(|e| panic!("VM failed: {e}"));
    assert_eq!(val, Value::Int(47));
}

#[test]
fn if_is_some_inside_some_trait_generic_fn() {
    let src = r#"
use std.core.option.{ Option }

Foo :: trait {
    val :: fn(inout self) -> i64
}

Bar :: struct { x: i64 }
extend Bar: Foo {
    val :: fn(inout self) -> i64 = self.x
}

Big :: struct {
    a: u64 = 0u64,
    b: u64 = 0u64,
    c: u64 = 0u64,
    root: Option(usize) = .none,
}

extend Big {
    testGeneric :: fn(in self, f: inout some Foo) -> i64 {
        if self.root is .some(r) {
            return r.to(i64) + f.val()
        }
        return -1
    }
}

main :: fn() -> i64 {
    b := Big.{ root = .some(0usize) }
    bar := Bar.{ x = 42 }
    return b.testGeneric(&bar)
}
"#;
    let (prog, ir) = lower_program(src).unwrap_or_else(|e| panic!("{e}"));
    let val = run_vm(&prog).unwrap_or_else(|e| panic!("VM failed: {e}\nIR:\n{ir}"));
    assert_eq!(val, Value::Int(42), "IR:\n{ir}");
}
