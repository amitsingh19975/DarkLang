//! End-to-end tests for compile-time `Code` values, `#code { ... }` quotes, `#insert(...)` splices,
//! `core.assert` (`assert` and `debugAssert` in debug & release modes), lexical hygiene, and throughput.

use std::path::Path;
use std::sync::Arc;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

const CORE_FILES: &[&str] = &[
    "syntax.dk",
    "base.dk",
    "ops.dk",
    "index.dk",
    "ptr.dk",
    "array.dk",
    "slice.dk",
    "str.dk",
    "cmp.dk",
    "option.dk",
    "result.dk",
    "range.dk",
    "iter.dk",
    "trait.dk",
    "literal.dk",
    "loc.dk",
    "assert.dk",
    "compiler.dk",
    "reflection.dk",
    "dyn.dk",
    "keypath.dk",
    "fmt.dk",
    "loop.dk",
    "meta.dk",
    "build.dk",
];

fn setup_with_config(src: &str, mode: BuildMode, safety_checks: bool) -> (Frontend, Arc<StringConsumer>, FileId) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = mode;
    cfg.safety_checks = safety_checks;
    fe.set_build_config(cfg);
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    let core_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core"));
    for name in CORE_FILES {
        let path = core_dir.join(name);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        fe.add_file(core, name, text);
    }
    let app = fe.add_package("app");
    let source = format!(
        "use core.base\nuse.syntax core.syntax\nuse core.syntax.{{ Code }}\nuse core.assert.{{ assert, debugAssert }}\nuse core.str.{{ str }}\n{src}"
    );
    let file = fe.add_file(app, "main.dk", source);
    (fe, consumer, file)
}

fn setup_with_mode(src: &str, mode: BuildMode) -> (Frontend, Arc<StringConsumer>, FileId) {
    setup_with_config(src, mode, BuildConfig::default_safety_checks(mode))
}

fn check_report(src: &str) -> String {
    let (mut fe, consumer, file) = setup_with_mode(src, BuildMode::Debug);
    let _ = fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
    let goals: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == file)
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let _ = fe.run(&goals);
    consumer.take()
}

fn run_config(src: &str, mode: BuildMode, safety_checks: bool, args: &[Value]) -> Result<Value, String> {
    let (mut fe, consumer, file) = setup_with_config(src, mode, safety_checks);
    assert!(matches!(
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]),
        Outcome::Done
    ));
    let main_entity: EntityId = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` function");
    let prog = lower(&mut fe, &[main_entity]);
    let report = consumer.take();
    let prog = match prog {
        Ok(p) => p,
        Err(e) => return Err(format!("lower failed: {e}\n{report}")),
    };
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let main_sym = prog.roots[0].1.clone();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built)
        .map_err(|e| format!("vm load failed: {e}"))?;
    vm.call(&main_sym, args)
}

fn run_mode(src: &str, mode: BuildMode, args: &[Value]) -> Result<Value, String> {
    run_config(src, mode, BuildConfig::default_safety_checks(mode), args)
}

#[test]
fn assert_code_macro_passes_and_traps_with_formatted_messages() {
    let src = r#"
main :: fn(x: i64) -> i64 {
    assert(x > 0)
    assert(x < 100, "too large")
    return x * 2
}
"#;
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(21)]).expect("ok"),
        Value::Int(42)
    );

    let err_default = run_mode(src, BuildMode::Debug, &[Value::Int(0)]).unwrap_err();
    assert!(
        err_default.contains("assertion failed"),
        "expected default message, got: {err_default}"
    );

    let err_custom = run_mode(src, BuildMode::Debug, &[Value::Int(150)]).unwrap_err();
    assert!(
        err_custom.contains("assertion failed: too large"),
        "expected custom message, got: {err_custom}"
    );
}

#[test]
fn debug_assert_expands_in_debug_and_eliminates_condition_in_release() {
    let src = r#"
bump :: fn(inout counter: i64) -> bool {
    counter += 1
    return counter == 1
}

main :: fn(should_fail: i64) -> i64 {
    count: i64 = 0
    debugAssert(bump(&count), "first bump")
    debugAssert(should_fail == 0, "debug failure")
    return count
}
"#;
    // Debug mode: condition runs (`count` becomes 1) and failing debugAssert traps.
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(0)]).expect("debug pass"),
        Value::Int(1)
    );
    let err = run_mode(src, BuildMode::Debug, &[Value::Int(1)]).unwrap_err();
    assert!(
        err.contains("assertion failed: debug failure"),
        "expected debugAssert trap, got: {err}"
    );

    // Release mode: `debugAssert` expands to `Code.empty()`, so `bump` never runs (`count` stays 0)
    // and `debugAssert(false, ...)` does not trap — even when `safety_checks` is enabled.
    assert_eq!(
        run_mode(src, BuildMode::Release, &[Value::Int(1)]).expect("release skips debugAssert"),
        Value::Int(0)
    );
    assert_eq!(
        run_config(src, BuildMode::Release, true, &[Value::Int(1)]).expect("release+safety still skips debugAssert"),
        Value::Int(0)
    );
}

#[test]
fn assert_respects_safety_checks_flag() {
    let src = r#"
bump :: fn(inout counter: i64) -> bool {
    counter += 1
    return counter == 1
}

main :: fn(should_fail: i64) -> i64 {
    count: i64 = 0
    assert(bump(&count), "first bump")
    assert(should_fail == 0, "safety failure")
    return count
}
"#;
    // Default debug (`safety_checks = true`): evaluates condition and traps on failure.
    assert_eq!(run_mode(src, BuildMode::Debug, &[Value::Int(0)]).expect("ok"), Value::Int(1));
    let err = run_mode(src, BuildMode::Debug, &[Value::Int(1)]).unwrap_err();
    assert!(err.contains("assertion failed: safety failure"), "got: {err}");

    // Default release (`safety_checks = false`): strips `assert` completely.
    assert_eq!(run_mode(src, BuildMode::Release, &[Value::Int(1)]).expect("stripped"), Value::Int(0));

    // Debug with `--no-safety-checks` (`safety_checks = false`): strips `assert`.
    assert_eq!(run_config(src, BuildMode::Debug, false, &[Value::Int(1)]).expect("stripped"), Value::Int(0));

    // Release with `--safety-checks` (`safety_checks = true`, ReleaseSafe): keeps `assert` active!
    let err_safe = run_config(src, BuildMode::Release, true, &[Value::Int(1)]).unwrap_err();
    assert!(err_safe.contains("assertion failed: safety failure"), "got: {err_safe}");
}

#[test]
fn user_defined_code_macros_hygiene_nesting_and_direct_insert() {
    let src = r#"
twice :: fn(x: Code) -> Code {
    return #code {
        tmp := #insert(x)
        tmp + tmp
    }
}

unless :: fn(cond: Code, body: Code) -> Code {
    return #code {
        if !(#insert(cond)) {
            #insert(body)
        }
    }
}

assertPositive :: fn(x: Code) -> Code {
    return assert(#code { (#insert(x)) > 0 }, "must be positive")
}

makePlusOne :: fn(n: i64) -> Code {
    return #code { #insert(n) + 1 }
}

main :: fn(v: i64) -> i64 {
    assertPositive(v)
    tmp: i64 = 100
    doubled := twice(v + 3)
    bonus: i64 = 0
    unless(v == 0, { bonus = #insert(makePlusOne(41)) })
    return tmp + doubled + bonus
}
"#;
    // tmp (100) + twice(5 + 3) (16) + bonus (42) = 158; verifies `twice`'s `tmp` did not clobber caller's `tmp`.
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(5)]).expect("ok"),
        Value::Int(158)
    );

    let err = run_mode(src, BuildMode::Debug, &[Value::Int(-1)]).unwrap_err();
    assert!(
        err.contains("assertion failed: must be positive"),
        "expected nested macro assert trap, got: {err}"
    );
}

#[test]
fn assert_non_bool_reports_type_mismatch_at_call_site() {
    let report = check_report(
        r#"
main :: fn() {
    assert(42, "bad condition")
}
"#,
    );
    assert!(
        report.contains("E270") && report.contains("expected bool"),
        "expected bool mismatch diagnostic, got:\n{report}"
    );
    assert!(
        report.contains(".dark/expansions.dk:5:16")
            && report.contains("assert(42")
            && report.contains("main.dk:8:"),
        "expected expansion-file location and expanded snippet in diagnostic, got:\n{report}"
    );
}

#[test]
fn single_expansion_file_collects_expansions_and_tags_core_nodes_and_ir() {
    let src = r#"
twice :: fn(x: Code) -> Code {
    return #code {
        tmp := #insert(x)
        tmp + tmp
    }
}

makePlusOne :: fn(n: i64) -> Code {
    return #code { #insert(n) + 1 }
}

main :: fn(x: i64) -> i64 {
    assert(x > 0, "positive")
    y := twice(x + 1)
    return y + #insert(makePlusOne(41))
}
"#;
    let (mut fe, consumer, file) = setup_with_mode(src, BuildMode::Debug);
    let custom_path = std::env::temp_dir().join("dark_test_expansions.dk");
    fe.set_expansion_path(custom_path.to_string_lossy().into_owned());
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main_entity: EntityId = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` function");
    let prog = lower(&mut fe, &[main_entity]).expect("lowers cleanly");
    let report = consumer.take();
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");

    // 1. Single expansion file contains all expansions with call-site headers.
    let exp_src = fe.expansion_source();
    assert!(exp_src.contains("expansion #1:"), "missing expansion #1:\n{exp_src}");
    assert!(
        exp_src.contains("builtin.assert(") && exp_src.contains("\"assertion failed: positive\"") && exp_src.contains("Label.value("),
        "missing assert expansion:\n{exp_src}"
    );
    assert!(exp_src.contains("tmp := x + 1"), "missing twice expansion:\n{exp_src}");
    assert!(exp_src.contains("41 + 1"), "missing #insert expansion:\n{exp_src}");

    // 2. Core body nodes carry exact expansion-file line/col ranges.
    let core = fe.session.cores.get(&main_entity).expect("core").as_ref().expect("core ok");
    assert!(!core.exp_locs.is_empty(), "expected expansion ranges attached to core::Body nodes");

    // 3. Lowered DIL IR ops carry `loc(callsite("<expansion_file>":line:col to ... at ...))`.
    let custom_str = custom_path.to_string_lossy();
    let has_callsite_loc = prog.built.module.ops.iter().any(|(_, op)| {
        let loc = op.loc;
        if !dark_lang_common::index::Index::is_valid(&loc) {
            return false;
        }
        if let dark_lang_dil::parser::ir::loc::Loc::Callsite { callee, .. } = prog.built.module.location(loc)
            && let dark_lang_dil::parser::ir::loc::Loc::FileRange { file: f, .. } = prog.built.module.location(*callee)
        {
            return prog.built.module.get_string(*f) == custom_str.as_ref();
        }
        false
    });
    assert!(has_callsite_loc, "expected DIL IR ops to carry Loc::Callsite pointing into expansion file");

    // 4. Writing the single expansion file to disk works and matches in-memory text.
    let written = fe.write_expansion_file().expect("write expansion file").expect("non-empty");
    assert_eq!(written, custom_path);
    let disk_text = std::fs::read_to_string(&written).expect("read written expansion file");
    assert_eq!(disk_text, exp_src);
    let _ = std::fs::remove_file(&written);
}

#[test]
fn many_assert_expansions_compile_quickly() {
    let mut body = String::from("main :: fn(x: i64) -> i64 {\n");
    for i in 0..200 {
        body.push_str(&format!("    assert(x + {i} >= {i}, \"check {i}\")\n"));
    }
    body.push_str("    return x\n}\n");

    let start = std::time::Instant::now();
    let res = run_mode(&body, BuildMode::Debug, &[Value::Int(7)]).expect("200 asserts run");
    let elapsed = start.elapsed();
    assert_eq!(res, Value::Int(7));
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "200 assert expansions took too long: {elapsed:?}"
    );
}

#[test]
fn power_assert_in_dark_reports_binary_lhs_rhs_single_eval_and_custom_call_macro() {
    // 1. Binary comparison reports both evaluated `lhs` and `rhs` values (ints, untyped literals on either side, str),
    //    and evaluates side-effecting operands exactly once.
    let src = r#"
bump :: fn(inout counter: i64) -> i64 {
    counter += 1
    return counter
}

main :: fn(kind: i64) -> i64 {
    if kind == 0 {
        arr := [2, 4, 6]
        assert(arr[2] == 2)
    }
    if kind == 1 {
        x: i64 = 0
        assert(0 < x)
    }
    if kind == 2 {
        s := "hello"
        assert(s == "world")
    }
    if kind == 3 {
        count: i64 = 0
        assert(bump(&count) == 99)
    }
    return 1
}
"#;
    let err0 = run_mode(src, BuildMode::Debug, &[Value::Int(0)]).unwrap_err();
    assert!(
        err0.contains("lhs = 6") && err0.contains("rhs = 2"),
        "expected lhs=6, rhs=2 for arr[2] == 2, got:\n{err0}"
    );

    let err1 = run_mode(src, BuildMode::Debug, &[Value::Int(1)]).unwrap_err();
    assert!(
        err1.contains("lhs = 0") && err1.contains("rhs = 0"),
        "expected lhs=0, rhs=0 for 0 < x, got:\n{err1}"
    );

    let err2 = run_mode(src, BuildMode::Debug, &[Value::Int(2)]).unwrap_err();
    assert!(
        err2.contains("lhs = \"hello\"") && err2.contains("rhs = \"world\""),
        "expected string lhs/rhs values, got:\n{err2}"
    );

    let err3 = run_mode(src, BuildMode::Debug, &[Value::Int(3)]).unwrap_err();
    assert!(
        err3.contains("lhs = 1") && err3.contains("rhs = 99"),
        "expected single evaluation (lhs=1, rhs=99), got:\n{err3}"
    );

    // 2. User-defined `Code` macro using `Code.form()` `.call(callee, args)` + `Label.value`
    //    to expand call arguments and report each argument's runtime value without touching the compiler.
    let call_macro_src = r#"
builtin :: use @compiler(builtin)
use core.loc.{ Loc, Label }

expectCall :: fn(expr: Code) -> Code {
    match expr.form() {
        .call(callee, args) => {
            if args.len() == 2 {
                a0 := args[0]
                a1 := args[1]
                return #code {
                    v0 := #insert(a0)
                    v1 := #insert(a1)
                    builtin.assert(
                        (#insert(callee))(v0, v1),
                        "call check failed",
                        loc = #insert(Loc.of(expr.span())),
                        labels = [
                            Label.value(#insert(Loc.of(a0.span())), "arg0", v0),
                            Label.value(#insert(Loc.of(a1.span())), "arg1", v1),
                        ],
                    )
                }
            }
        }
        _ => {}
    }
    return assert(expr, "call check failed")
}

same :: fn(a: i64, b: i64) -> bool = a == b

main :: fn(x: i64) -> i64 {
    expectCall(same(x, x + 5))
    return x
}
"#;
    let err_call = run_mode(call_macro_src, BuildMode::Debug, &[Value::Int(10)]).unwrap_err();
    assert!(
        err_call.contains("call check failed")
            && err_call.contains("arg0 = 10")
            && err_call.contains("arg1 = 15"),
        "expected call-arg expansion values (arg0=10, arg1=15), got:\n{err_call}"
    );
}
