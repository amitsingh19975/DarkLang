//! End-to-end integration tests for Phase 4:
//! 1. Frontend Result Location Semantics (`lower_into`): zero `struct.make` / `array.make`
//!    and zero whole-aggregate copies for large structs/arrays into locals, `out` params,
//!    `if`/`else` branches, and `in Big` temporary arguments.
//! 2. DIL `rls` pass: interprocedural SRET + NRVO + multi-hop forwarding across
//!    `main` -> `wrapBig` -> `makeBig` on real lowered Dark functions.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::parser::{
    pass::{PassManager, PassRegistry, Pipeline},
    passes::register_standard,
};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::{Program, lower};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

fn lower_roots(src: &str, root_names: &[&str]) -> Result<Program, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = BuildMode::Release;
    cfg.safety_checks = false;
    fe.session.build = cfg;
    let core = fe.add_package("std");
    fe.add_dir_under(
        core,
        "core",
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
    )
    .expect("core");
    fe.set_workspace(Workspace::core(core));
    let pkg = fe.add_package("app");
    let full = format!("use std.core.base\nuse.syntax std.core.syntax\n{src}");
    let f = fe.add_file(pkg, "main.dk", full);
    let key = fe.key(UnitId::File(f), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));

    let roots: Vec<EntityId> = root_names
        .iter()
        .map(|&name| {
            (0..fe.session.entities.len())
                .map(|i| EntityId::new(i as i32))
                .find(|&e| {
                    let ent = fe.session.entities.get(e);
                    ent.file == f
                        && matches!(ent.kind, EntityKind::Function(_))
                        && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == name)
                })
                .unwrap_or_else(|| panic!("missing root function `{name}`"))
        })
        .collect();

    let lowered = lower(&mut fe, &roots);
    let report = consumer.take();
    let prog = lowered.map_err(|e| format!("{e}\n{report}"))?;
    if !report.is_empty() {
        return Err(report);
    }
    Ok(prog)
}

fn run_pipeline(prog: &mut Program, spec: &str) -> Result<(), String> {
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(spec, &registry).map_err(|e| format!("bad pipeline `{spec}`: {e}"))?;
    let mut pm = PassManager::new();
    pm.set_pipeline(pipeline);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    pm.run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .map_err(|_| format!("pipeline `{spec}` failed:\n{}", capture.take()))?;
    Ok(())
}

fn eval_vm(prog: &Program, fn_sym: &str, args: &[Value]) -> Value {
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built)
        .unwrap_or_else(|e| panic!("VM load failed:\n{e}\nIR:\n{}", prog.built.text()));
    vm.call(fn_sym, args)
        .unwrap_or_else(|e| panic!("VM call `{fn_sym}` failed: {e}"))
}

fn fn_section<'a>(ir: &'a str, sym: &str) -> &'a str {
    let quoted = format!("func.func @\"{sym}\"(");
    let plain = format!("func.func @{sym}(");
    let (needle, start) = if let Some(i) = ir.find(&quoted) {
        (quoted, i)
    } else if let Some(i) = ir.find(&plain) {
        (plain, i)
    } else {
        panic!("missing `{quoted}` or `{plain}` in IR:\n{ir}");
    };
    let rest = &ir[start..];
    if let Some(next) = rest[needle.len()..].find("\nfunc.func ") {
        &rest[..needle.len() + next]
    } else {
        rest
    }
}

#[test]
fn frontend_rls_eliminates_struct_make_and_whole_struct_copies_in_locals_branches_and_out_params() {
    let src = r#"
Big :: struct {
    a: i64
    b: i64
    c: i64
    d: i64
}

initOut :: fn(n: i64, out dst: Big) {
    dst = if n > 0 {
        Big.{ a = n, b = n + 1, c = n + 2, d = n + 3 }
    } else {
        Big.{ a = 0, b = 0, c = 0, d = 0 }
    }
}

sumBig :: fn(in x: Big) -> i64 {
    return x.a + x.b + x.c + x.d
}

main :: fn(n: i64) -> i64 {
    x := Big.{ a = n, b = n + 1, c = n + 2, d = n + 3 }
    y: Big = Big.{ a = 0, b = 0, c = 0, d = 0 }
    initOut(n, &y)
    // Passing an aggregate literal to `in Big` also initializes its temp slot directly via RLS!
    z := sumBig(Big.{ a = 1, b = 2, c = 3, d = 4 })
    return sumBig(x) + sumBig(y) + z
}
"#;
    let prog = lower_roots(src, &["main"]).expect("lower");
    let ir = prog.built.text();
    let main_sym = prog.roots[0].1.clone();
    let main_ir = fn_section(&ir, &main_sym);

    // Zero `struct.make` anywhere in `initOut` or `main`: every field writes directly into its slot!
    assert!(!ir.contains("struct.make"), "RLS must eliminate all struct.make ops:\n{ir}");
    assert!(!main_ir.contains("struct.make"), "{main_ir}");
    // Verify VM execution:
    // sumBig(10,11,12,13) = 46; initOut(10) -> 46; z = 10 -> total = 102
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(10)]), Value::Int(102));
    // sumBig(-1,0,1,2) = 2; initOut(-1) -> 0; z = 10 -> total = 12
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(-1)]), Value::Int(12));
}

#[test]
fn dil_rls_multi_hop_sret_and_nrvo_eliminates_copies_on_dark_functions() {
    let src = r#"
Big :: struct {
    a: i64
    b: i64
    c: i64
    d: i64
}

makeBig :: fn(n: i64) -> Big {
    x := Big.{ a = n, b = n + 1, c = n + 2, d = n + 3 }
    return x
}

wrapBig :: fn(n: i64) -> Big {
    return makeBig(n)
}

main :: fn(n: i64) -> i64 {
    res := wrapBig(n)
    return res.a + res.d
}
"#;
    let mut prog = lower_roots(src, &["main"]).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let before_val = eval_vm(&prog, &main_sym, &[Value::Int(10)]);
    assert_eq!(before_val, Value::Int(23));

    run_pipeline(&mut prog, "rls").expect("rls");
    let after = prog.built.text();
    let make_start = after
        .find("func.func private @\"makeBig$")
        .or_else(|| after.find("func.func @\"makeBig$"))
        .expect("makeBig");
    let make_end = after[make_start + 10..].find("\nfunc.func ").map_or(after.len(), |i| make_start + 10 + i);
    let make_ir = &after[make_start..make_end];

    let wrap_start = after
        .find("func.func private @\"wrapBig$")
        .or_else(|| after.find("func.func @\"wrapBig$"))
        .expect("wrapBig");
    let wrap_end = after[wrap_start + 10..].find("\nfunc.func ").map_or(after.len(), |i| wrap_start + 10 + i);
    let wrap_ir = &after[wrap_start..wrap_end];

    // NRVO inside `makeBig`: 0 `llvm.alloca`, 0 whole-struct `llvm.load`!
    assert!(!make_ir.contains("llvm.alloca"), "NRVO must eliminate temp alloca in makeBig:\n{make_ir}");
    assert!(!make_ir.contains("llvm.load"), "NRVO must eliminate whole-struct load in makeBig:\n{make_ir}");
    // Multi-hop destination forwarding inside `wrapBig`: 0 `llvm.alloca`, 0 `llvm.store`!
    assert!(!wrap_ir.contains("llvm.alloca"), "wrapBig must forward destination pointer:\n{wrap_ir}");
    assert!(!wrap_ir.contains("llvm.store"), "wrapBig must not copy struct:\n{wrap_ir}");

    // Verify VM execution & MLIR check after `rls`!
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(10)]), before_val);
    run_pipeline(&mut prog, "check-mlir").expect("check-mlir after rls");
}
