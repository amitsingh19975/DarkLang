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

fn lowered_text(src: &str) -> (String, String) {
    let (built, report) = compile_with_config(src, BuildMode::Release, true);
    let Ok((built, _)) = built else {
        return (String::new(), report);
    };
    // the ownership checks run when the program is loaded
    let loaded = Vm::new().add_built(&built).err().unwrap_or_default();
    (built.text(), format!("{report}{loaded}"))
}

#[test]
fn semantics_kinds_reach_the_ir_as_attributes() {
    let src = "
use std.core.base
use std.core.ops

@inline(never)
@semantics(writes(dst), reads(src), no_unwind)
copyInto :: fn(dst: i64, src: i64) -> i64 = dst + src

@inline(never)
@semantics(check(in_bounds), allocates)
inRange :: fn(i: i64, n: i64) {
    assert(i >= 0 && i < n, \"index out of range\")
}

main :: fn() -> i64 {
    inRange(1, 2)
    return copyInto(1, 2)
}
";
    let (text, report) = lowered_text(src);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    assert!(text.contains("effects = \"r:1;w:0;f:\""), "{text}");
    assert!(text.contains("semantics = \"no_unwind\""), "{text}");
    assert!(text.contains("check_kind = \"in_bounds\""), "{text}");
    assert!(text.contains("semantics = \"check,allocates\""), "{text}");
}

#[test]
fn a_semantics_tag_that_names_nothing_real_is_refused() {
    let (_, report) = lowered_text(
        "
use std.core.base
@semantics(check(in_bounz))
f :: fn(i: i64) {}
@semantics(writes(nope))
g :: fn(i: i64) {}
@semantics(sparkles)
h :: fn() {}
main :: fn() -> i64 {
    f(1)
    g(1)
    h()
    return 0
}
",
    );
    assert!(report.contains("in_bounds"), "{report}");
    assert!(report.contains("writes(nope)"), "{report}");
    assert!(report.contains("sparkles"), "{report}");
}

const GROW: &str = "
use std.core.base
use std.core.ops
use std.core.index

%TAG%
grow :: fn(inout a: [4]i64) { a[0] = 1 }

main :: fn() -> i64 {
    a: [4]i64 = [1, 2, 3, 4]
    v := a.asSlice()
    grow(&a)
    return v[0]
}
";

#[test]
fn a_call_tagged_invalidates_views_says_it_may_reallocate() {
    let (_, tagged) = lowered_text(&GROW.replace("%TAG%", "@semantics(invalidates_views)"));
    assert!(tagged.contains("cannot call `grow` on `a` because it may reallocate"), "{tagged}");
    // untagged it is an ordinary write under a borrow
    let (_, plain) = lowered_text(&GROW.replace("%TAG%", ""));
    assert!(plain.contains("cannot assign to `a` because it is borrowed"), "{plain}");
    // `writes_elements` is the author's word that the layout stays: the view survives the call
    let (_, kept) = lowered_text(&GROW.replace("%TAG%", "@semantics(writes_elements)"));
    assert!(kept.is_empty(), "{kept}");
}
