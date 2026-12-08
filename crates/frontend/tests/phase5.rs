//! End-to-end Dark frontend integration tests for Phase 5:
//! 1. Speculative `Contiguous` stride-1 guard feeding `@fact` into Stage 1 `rewrite` (`hl-egraph`).
//! 2. `reorder` struct local arrays (`FixedArray(Particle, 8)`) + niche-encoded `Option` loops
//!    lowering cleanly through `OPT` + `check-mlir` and executing identically on VM.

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
    let full = if src.contains("use std.core.base") {
        src.to_owned()
    } else {
        format!("use std.core.base\nuse.syntax std.core.syntax\n{src}")
    };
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

    let lowered = lower(&mut fe, &roots)?;
    let report = consumer.take();
    if report.contains("main.dk") {
        return Err(report);
    }
    Ok(lowered)
}

fn dump_program(prog: &Program) -> String {
    let mut out = String::new();
    dark_lang_dil::parser::ir::dumper::Writer::new(&mut out)
        .write_module(&prog.built.ctx, &prog.built.module)
        .unwrap();
    out
}

fn run_pass_pipeline(prog: &mut Program, spec: &str) {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut reg = PassRegistry::new();
    register_standard(&mut reg);
    let pipeline = Pipeline::parse(spec, &reg).expect("parse pipeline");
    let mut pm = PassManager::new();
    pm.set_pipeline(pipeline);
    pm.run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("pipeline `{spec}` failed:\n{}", capture.take()));
}

#[test]
fn dark_speculative_contiguous_guard_fires_rewrite_and_runs() {
    let src = r#"
@fact Contiguous :: fn(v: StridedView) -> bool

StridedView :: struct {
    base: i64
    len: i64
    stride: i64
}

@cost(alloc = 0, work = .linear, cycles = 40)
sumViewGeneric :: fn(v: StridedView) -> i64 {
    acc: i64 = 0
    i: i64 = 0
    while i < v.len {
        acc = acc + (v.base + i * v.stride)
        i = i + 1
    }
    return acc
}

@cost(alloc = 0, work = .const, cycles = 4)
sumViewContiguous :: fn(v: StridedView) -> i64 {
    return v.len * v.base + (v.len * (v.len - 1)) / 2
}

rewrite(v: StridedView) {
    sumViewGeneric(v) => sumViewContiguous(v) if Contiguous(v)
}

main :: fn(n: i64, stride: i64) -> i64 {
    v := StridedView.{ base = 5, len = n, stride = stride }
    return sumViewGeneric(v)
}
"#;
    let mut prog = lower_roots(src, &["main"]).expect("lower");
    run_pass_pipeline(
        &mut prog,
        "sroa, mem2reg, speculate-guards, hl-egraph, verify-structure, verify-types",
    );
    let ir = dump_program(&prog);
    let main_sym = ir
        .lines()
        .find_map(|l| {
            let rest = l.trim().strip_prefix("func.func ")?;
            let after_at = rest.split('@').nth(1)?;
            let name = after_at.split('(').next()?.trim().trim_matches('"');
            (name == "main" || name.starts_with("main$") || name.ends_with(".main"))
                .then(|| name.to_owned())
        })
        .unwrap_or_else(|| panic!("missing main function in:\n{ir}"));
    let main_hdr = format!("@{main_sym}(");
    let main_hdr_q = format!("@\"{main_sym}\"(");
    let pos = ir.find(&main_hdr).or_else(|| ir.find(&main_hdr_q)).expect("main body");
    let main_ir = &ir[pos..];
    assert!(
        main_ir.contains("sumViewContiguous"),
        "expected speculative `v.stride == 1` guard to fire `Contiguous` rewrite:\n{main_ir}"
    );
    assert!(
        main_ir.contains("sumViewGeneric"),
        "expected fallback branch to retain generic call:\n{main_ir}"
    );

    // Execute both stride == 1 (fast path) and stride == 2 (fallback) on VM!
    let vm = Vm::new();
    vm.add_built(&prog.built)
        .unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{ir}"));
    // base=5, n=10, stride=1 -> 10*5 + 45 = 95
    assert_eq!(vm.call(&main_sym, &[Value::Int(10), Value::Int(1)]).unwrap(), Value::Int(95));
    // base=5, n=10, stride=2 -> sum_{i=0..9} (5 + 2i) = 50 + 90 = 140
    assert_eq!(vm.call(&main_sym, &[Value::Int(10), Value::Int(2)]).unwrap(), Value::Int(140));
}

#[test]
fn dark_phase5_example_lowers_optimizes_and_checks_mlir() {
    let example = include_str!("../examples/phase5_simd_soa_spec.dk");
    let mut prog = lower_roots(example, &["main"]).expect("lower phase5 example");
    run_pass_pipeline(
        &mut prog,
        "sroa, mem2reg, speculate-guards, hl-egraph, aos-to-soa, niche-simd, shaped-schedule, verify-structure, verify-types, check-mlir",
    );
    let ir = dump_program(&prog);
    let main_sym = ir
        .lines()
        .find_map(|l| {
            let rest = l.trim().strip_prefix("func.func ")?;
            let after_at = rest.split('@').nth(1)?;
            let name = after_at.split('(').next()?.trim().trim_matches('"');
            (name == "main" || name.starts_with("main$") || name.ends_with(".main"))
                .then(|| name.to_owned())
        })
        .unwrap_or_else(|| panic!("missing main function in:\n{ir}"));
    let vm = Vm::new();
    vm.add_built(&prog.built)
        .unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{ir}"));
    // main(16, 1):
    // - runGuardedView(5, 16, 1) = 16*5 + 16*15/2 = 80 + 120 = 200
    // - sumParticles(1) = sum_{i=0..7} (1 + i) = 36
    // - countTrueOptions() = 4 * 10 + 2 * 1 + 2 * 0 = 42
    // Total = 200 + 36 + 42 = 278
    assert_eq!(vm.call(&main_sym, &[Value::Int(16), Value::Int(1)]).unwrap(), Value::Int(278));
    // main(16, 2):
    // - runGuardedView(5, 16, 2) = 16*5 + 2*120 = 320 -> + 36 + 42 = 398
    assert_eq!(vm.call(&main_sym, &[Value::Int(16), Value::Int(2)]).unwrap(), Value::Int(398));
}
