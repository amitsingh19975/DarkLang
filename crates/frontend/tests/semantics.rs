//! `@semantics(...)` end to end: what the optimizer does with a function the author tagged (`loans.md`, section 8).

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::parser::{
    pass::{PassManager, PassRegistry, Pipeline},
    passes::{OPT, register_standard},
};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

fn compile_with_config(
    src: &str,
    mode: BuildMode,
    safety_checks: bool,
) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = mode;
    cfg.safety_checks = safety_checks;
    fe.set_build_config(cfg);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(
        core,
        "core",
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
    )
    .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]),
        Outcome::Done
    ));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` declared");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let res = lowered.map(|p| (p.built, p.roots[0].1.clone()));
    (res, report)
}

fn compile(src: &str) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    compile_with_config(src, BuildMode::Debug, true)
}

fn optimize(built: &mut dark_lang_dil::builder::Built) {
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(OPT, &registry).expect("valid OPT pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    let codes = dark_lang_diagnostics::code_registry();
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    manager
        .run(&built.ctx, &mut built.module, &consumer, &codes)
        .unwrap_or_else(|e| panic!("OPT failed: {e:?}\n{}\nIR:\n{}", capture.take(), built.text()));
}

fn calls_of(src: &str, callee: &str) -> usize {
    let (built, report) = compile_with_config(src, BuildMode::Release, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, _main) = built.expect("lowered");
    optimize(&mut built);
    let text = built.text();
    // inside `@main`-like exported functions only, not the callee's own body
    let marker = "func.func @export_main(";
    let start = text.find(marker).unwrap_or_else(|| panic!("missing {marker}:\n{text}"));
    let rest = &text[start..];
    let end = rest[1..].find("\nfunc.func ").map(|i| i + 1).unwrap_or(rest.len());
    let body = &rest[..end];
    body.matches(callee).count()
}

const CHECK: &str = "
use std.core.base
use std.core.ops

@inline(never)
%TAG%
inRange :: fn(i: i64, n: i64) {
    assert(i >= 0 && i < n, \"index out of range\")
}

@export
export_main :: fn(x: i64, n: i64) -> i64 {
    inRange(x, n)
    inRange(x, n)
    inRange(x + 1, n)
    return n
}

main :: fn() -> i64 = export_main(3, 10)
";

#[test]
fn a_check_the_same_values_already_made_is_not_made_again() {
    let tagged = calls_of(&CHECK.replace("%TAG%", "@semantics(check)"), "func.call @\"inRange$");
    let plain = calls_of(&CHECK.replace("%TAG%", ""), "func.call @\"inRange$");
    assert_eq!(plain, 3, "an untagged function is called each time");
    assert_eq!(tagged, 2, "the second identical call is redundant, the one with another index is not");
}
