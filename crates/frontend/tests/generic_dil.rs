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
    let prog = lower::lower(&mut fe, &[main])?;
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
