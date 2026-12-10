//! End-to-end tests for compile-time `Code` values, `#code { ... }` quotes, `#insert(...)` splices,
//! `std.core.assert` (`assert` and `debugAssert` in debug & release modes), lexical hygiene, and throughput.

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
    "int.dk",
    "float.dk",
    "math.dk",
    "simd.dk",
    "ops.dk",
    "index.dk",
    "deref.dk",
    "ptr.dk",
    "mem.dk",
    "array.dk",
    "slice.dk",
    "view.dk",
    "char.dk",
    "str.dk",
    "cmp.dk",
    "convert.dk",
    "error.dk",
    "option.dk",
    "result.dk",
    "range.dk",
    "iter.dk",
    "trait.dk",
    "literal.dk",
    "loc.dk",
    "diag.dk",
    "assert.dk",
    "compiler.dk",
    "reflection.dk",
    "dyn.dk",
    "keypath.dk", "enum.dk",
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
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let core_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core"));
    for name in CORE_FILES {
        let path = core_dir.join(name);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        fe.add_file(core, &format!("core/{name}"), text);
    }
    let app = fe.add_package("app");
    let source = format!(
        "use std.core.base\nuse.syntax std.core.syntax\nuse std.core.syntax.{{ Code }}\nuse std.core.assert.{{ assert, debugAssert }}\nuse std.core.str.{{ str }}\n{src}"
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
fn unreachable_traps_in_debug_lowers_to_llvm_unreachable_in_release_and_requires_unsafe() {
    // 1. Calling `unreachable()` outside an unsafe context is rejected with E294.
    let err_report = check_report(
        r#"
use std.core.assert.{ unreachable }
bad :: fn() -> i64 = unreachable()
"#,
    );
    assert!(err_report.contains("E294"), "expected E294 for safe call to unreachable, got:\n{err_report}");

    // 2. Works in `@unsafe` functions and `unsafe { ... }` blocks, coerces `never` to `i64`,
    //    and satisfies `out` initialization on diverging paths.
    let src = r#"
use std.core.assert.{ unreachable }

@unsafe
initOrDiverge :: fn(dst: out i64, x: i64) {
    if x < 0 {
        unreachable("negative input")
    }
    dst = x * 2
}

main :: fn(x: i64) -> i64 {
    if x == 99 {
        return unsafe { unreachable() }
    }
    v: i64
    unsafe { initOrDiverge(out v, x) }
    return v
}
"#;
    // Normal path works in both debug and release.
    assert_eq!(run_mode(src, BuildMode::Debug, &[Value::Int(21)]).expect("debug ok"), Value::Int(42));
    assert_eq!(run_mode(src, BuildMode::Release, &[Value::Int(21)]).expect("release ok"), Value::Int(42));

    // Debug (`safety_checks = true`): traps cleanly with default and custom messages.
    let err_default = run_mode(src, BuildMode::Debug, &[Value::Int(99)]).unwrap_err();
    assert!(
        err_default.contains("entered unreachable code"),
        "expected default unreachable panic in debug, got:\n{err_default}"
    );
    let err_custom = run_mode(src, BuildMode::Debug, &[Value::Int(-1)]).unwrap_err();
    assert!(
        err_custom.contains("negative input"),
        "expected custom unreachable panic in debug, got:\n{err_custom}"
    );

    // Release (`safety_checks = false`): lowers directly to `llvm.unreachable` with no `cf.panic`.
    let (mut fe, consumer, file) = setup_with_config(src, BuildMode::Release, false);
    let _ = fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
    let main_entity = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main entity");
    let prog = lower(&mut fe, &[main_entity])
        .unwrap_or_else(|e| panic!("release lowering failed: {e}\n{}", consumer.take()));
    let ir = prog.built.text();
    assert!(ir.contains("llvm.unreachable"), "expected llvm.unreachable in release IR:\n{ir}");
    assert!(!ir.contains("cf.panic"), "expected no cf.panic in release IR:\n{ir}");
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
use std.core.loc.{ Loc, Label }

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

#[test]
fn token_stream_lexing_custom_construction_and_code_tokens() {
    let src = r#"
use std.core.syntax.{
    Token, TokenStream, TokenTree, Delimiter, Spacing, TokenKind,
    SemanticKind, SemanticModifier,
}

// 1. Default balanced lexer (`TokenStream.lex`) on C++ snippet with comment trivia + LSP semantic tokens:
//    auto main() -> int {
//       // entry
//       return 0;
//    }
translateCpp :: fn() -> Code {
    ts := TokenStream.lex("// header\nauto main() -> int {\n   // entry\n   return 0;\n}")
    trees := ts.trees()
    // Top-level: `auto`, `main`, `()`, `-`, `>`, `int`, `{ return 0; }` => 7 trees
    n := ts.len()
    // Comment trivia preserved for LSP highlighting (1 top-level comment, 1 inside `{ ... }`):
    top_comments := ts.comments().len()
    kw_auto := match trees[0] {
        .ident(t) => t.isIdent("auto") && t.span().line == 2 && t.span().col == 1,
        _ => false,
    }
    fn_name := match trees[1] {
        .ident(t) => t.text(),
        _ => "",
    }
    arrow_ok := match trees[3] {
        .punct(p1) => p1.isPunct("-") && p1.isJoint() && match trees[4] {
            .punct(p2) => p2.isPunct(">") && p2.isAlone(),
            _ => false,
        },
        _ => false,
    }
    ret_ty := match trees[5] {
        .ident(t) => if t.text() == "int" { "i32" } else { t.text() },
        _ => "",
    }
    // Extract body `{ return 0; }` and drop trailing `;`, checking number literal + inner comment trivia:
    body_ok := match trees[6] {
        .group(.brace, body) => {
            bt := body.trees()
            has_num := match bt[1] {
                .literal(lit) => lit.kind() == .number && lit.text() == "0",
                _ => false,
            }
            body.len() == 3 && body.comments().len() == 1 && has_num
        }
        _ => false,
    }
    // Build Dark output stream AND tag tokens with LSP semantic roles + modifiers:
    dk_body := TokenStream.fromTrees([
        TokenTree.ident(Token.keyword("return").withSemantic(.keyword)),
        TokenTree.literal(Token.number("0")),
    ])
    dk := TokenStream.empty()
        .push(.ident(Token.ident(fn_name).withSemantic(.function).withModifier(.declaration)))
        .push(.punct(Token.punct(":", .joint)))
        .push(.punct(Token.punct(":", .alone)))
        .push(.ident(Token.keyword("fn")))
        .push(.group(.parenthesis, TokenStream.empty()))
        .push(.punct(Token.punct("-", .joint)))
        .push(.punct(Token.punct(">", .alone)))
        .push(.ident(Token.ident(ret_ty).withSemantic(.type)))
        .push(.group(.brace, dk_body))
    // Verify LSP semantic tokens on `dk` (all 9 tokens have explicit or default semantic kinds):
    sems := dk.semanticTokens()
    // Verify `ts.at(0)` bounds-safe lookahead & `ts.at(99)` == `.none`:
    at_ok := match ts.at(99) { .none => true, _ => false }
    if n == 7 && top_comments == 1 && kw_auto && arrow_ok && body_ok && at_ok
        && dk.text() == "main :: fn () -> i32 { return 0 }"
        && sems.len() == 9
    {
        return #code { 100 }
    }
    return #code { 0 }
}

// 2. Custom lexer / builder API (`Token.ident/punct/number/string/charLit`, `append`, `slice`, `allTokens`).
buildCustomStream :: fn() -> Code {
    inner := TokenStream.fromTrees([
        TokenTree.ident(Token.ident("x")),
        TokenTree.punct(Token.punct("+", .alone)),
        TokenTree.literal(Token.number("1")),
    ])
    s := TokenStream.empty()
        .push(.ident(Token.keyword("fn")))
        .push(.group(.parenthesis, inner))
        .append(TokenStream.lex("-> i64 'a' \"ok\""))
    sub := s.slice(0, 2)
    lit_kinds_ok := match s.trees()[5] {
        .literal(c) => c.kind() == .char && match s.trees()[6] {
            .literal(st) => st.kind() == .string,
            _ => false,
        },
        _ => false,
    }
    if s.len() == 7 && !s.isEmpty() && sub.len() == 2 && lit_kinds_ok
        && s.allTokens().len() == 9
        && s.text() == "fn (x + 1) -> i64 'a' \"ok\""
    {
        return #code { 20 }
    }
    return #code { 0 }
}

// 3. Dark `Code` interop (`Code.tokens()`, `Token.text/kind/span/withSemantic`, and `code.tokenStream()`).
inspectCode :: fn(expr: Code) -> Code {
    toks := expr.tokens()
    t0 := toks[0]
    t1 := toks[1]
    t2 := toks[2]
    tagged := t0.withSemantic(.variable)
    sem_ok := match tagged.semantic() {
        .some(.variable) => true,
        _ => false,
    }
    tok_ok := t0.text() == "a" && t0.kind() == .ident && sem_ok
        && t1.text() == "==" && t1.kind() == .punct
        && t2.text() == "(" && t2.kind() == .delim
    ts := expr.tokenStream()
    // `a`, `=`, `=`, `(b + 1)` => 4 top-level token trees
    ts_ok := ts.len() == 4 && match ts.trees()[3] {
        .group(.parenthesis, inner) => inner.len() == 3,
        _ => false,
    }
    if tok_ok && ts_ok {
        return #code { 3 }
    }
    return #code { 0 }
}

main :: fn() -> isize {
    a := 1
    b := 2
    x := #insert(translateCpp())
    y := #insert(buildCustomStream())
    z := inspectCode(a == (b + 1))
    return x + y + z
}
"#;
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[]).expect("TokenStream test must run"),
        Value::Int(123)
    );
}

#[test]
fn compile_time_diag_api_emits_errors_warnings_labels_and_fixes() {
    // 1. Rich builder diagnostic with custom code, primary span, secondary label, note, help, and fix-it,
    //    plus one-liners (`diag.warn`, `meta.report`) emitted in the same pass.
    let err_src = r#"
use std.core.diag.{ Diag, warn }
use std.core.meta.{ report }

checkPair :: fn(a: Code, b: Code) -> Code {
    Diag.error("unsupported pair operand")
        .at(b.span())
        .code("DSL001")
        .label(a.span(), "paired with this left operand")
        .note("custom compile-time diagnostic from Dark code")
        .help("replace the right operand with a literal `0`")
        .fix(b.span(), "0", "use `0`")
        .emit()
    warn("deprecated macro form", at = .some(a.span()))
    report(.note, "reported via std.core.meta.report")
    return #code { #insert(a) + #insert(b) }
}

main :: fn(x: i32) -> i32 {
    return checkPair(x, x + 1)
}
"#;
    let report = check_report(err_src);
    assert!(
        report.contains("error[DSL001]: unsupported pair operand")
            && report.contains("paired with this left operand")
            && report.contains("custom compile-time diagnostic from Dark code")
            && report.contains("replace the right operand with a literal `0`")
            && report.contains("warning: deprecated macro form")
            && report.contains("note: reported via std.core.meta.report"),
        "expected full compile-time diagnostics report, got:\n{report}"
    );

    // 2. Warning-only diagnostic does not block compilation or runtime execution.
    let warn_src = r#"
use std.core.diag.{ Diag }

warnAndDouble :: fn(expr: Code) -> Code {
    Diag.warning("consider using `x * 2`")
        .at(expr.span())
        .emit()
    return #code {
        v := #insert(expr)
        v + v
    }
}

main :: fn(x: i32) -> i32 {
    return warnAndDouble(x)
}
"#;
    let (mut fe, consumer, file) = setup_with_mode(warn_src, BuildMode::Debug);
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
    let prog = lower(&mut fe, &[main_entity]).expect("warning-only macro must still lower");
    let warn_report = consumer.take();
    assert!(
        warn_report.contains("warning: consider using `x * 2`"),
        "expected warning diagnostic, got:\n{warn_report}"
    );
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).expect("vm load");
    assert_eq!(
        vm.call(&prog.roots[0].1, &[Value::Int(21)]).expect("run"),
        Value::Int(42)
    );
}

#[test]
fn diag_and_meta_report_execute_in_loops_on_dil_vm() {
    let src = r#"
use std.core.diag.{ Diag }
use std.core.meta.{ report }

emitLoop :: fn(n: i64) -> i64 {
    d := Diag.warning("loop-built warning")
        .code("VM001")
    total := 0i64
    i := 0i64
    while i < n {
        total = total + i
        d = d.note("step note")
        i = i + 1i64
    }
    d.emit()
    report(.note, "vm meta note")
    return total
}

VAL :: emitLoop(4i64)
main :: fn() -> i64 {
    return VAL
}
"#;
    let (mut fe, consumer, file) = setup_with_mode(src, BuildMode::Debug);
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
    let prog = lower(&mut fe, &[main_entity]).expect("loop diag program must lower");
    let report = consumer.take();
    assert!(
        report.contains("warning[VM001]: loop-built warning")
            && report.matches("step note").count() == 4
            && report.contains("note: vm meta note"),
        "expected loop-built VM diagnostics with 4 loop notes, got:\n{report}"
    );
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).expect("vm load");
    assert_eq!(vm.call(&prog.roots[0].1, &[]).expect("run"), Value::Int(6));
}

#[test]
fn token_stream_and_token_execute_in_loops_on_dil_vm() {
    let src = r#"
use std.core.syntax.{ Token, TokenStream, TokenTree }

countIdents :: fn(src: str) -> usize {
    ts := TokenStream.lex(src)
    trees := ts.trees()
    acc := TokenStream.empty()
    n := trees.len()
    i := 0usize
    idents := 0usize
    while i < n {
        match trees[i] {
            .ident(t) => {
                idents = idents + 1usize
                acc = acc.push(.ident(t.withSemantic(.function)))
            }
            .group(.brace, body) => {
                idents = idents + body.len()
            }
            _ => {}
        }
        i = i + 1usize
    }
    sems := acc.semanticTokens()
    return idents + sems.len() + ts.comments().len()
}

TOTAL :: countIdents("// cmt\nfoo + bar { x y }")
main :: fn() -> usize {
    return TOTAL
}
"#;
    // foo (ident) + bar (ident) + { x y } (2 trees) => idents = 4; sems = 2 (foo, bar); comments = 1 => 7
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[]).expect("TokenStream VM loop must run"),
        Value::Int(7)
    );
}

#[test]
fn code_macro_with_while_loop_and_quote_chaining_runs_on_dil_vm() {
    let src = r#"
repeatAdd :: fn(expr: Code, times: i64) -> Code {
    acc := #code { 0i64 }
    i := 0i64
    while i < times {
        acc = #code { (#insert(acc)) + (#insert(expr)) }
        i = i + 1i64
    }
    return acc
}

main :: fn(x: i64) -> i64 {
    return repeatAdd(x + 1i64, 4i64)
}
"#;
    // (10 + 1) repeated 4 times = 44
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(10)]).expect("Code macro VM loop must run"),
        Value::Int(44)
    );
}

#[test]
fn token_stream_to_code_converts_exprs_multiline_stmts_and_c_macro_rewrites() {
    let src = r#"
use std.core.syntax.{ Token, TokenStream, TokenTree }

// 1. C-style macro `MAX(a, b)` built directly by transforming `TokenStream` -> `Code`!
cMax :: fn(a: Code, b: Code) -> Code {
    ta := a.tokenStream()
    tb := b.tokenStream()
    cond := TokenStream.empty()
        .push(.group(.parenthesis, ta))
        .push(.punct(Token.punct(">", .alone)))
        .push(.group(.parenthesis, tb))
    ts := TokenStream.empty()
        .push(.ident(Token.keyword("if")))
        .append(cond)
        .push(.group(.brace, ta))
        .push(.ident(Token.keyword("else")))
        .push(.group(.brace, tb))
    return ts.toCode()
}

// 2. Multi-line `TokenStream.lex` preserving statement boundaries -> `Code.fromTokenStream`.
multiLineBlock :: fn() -> Code {
    ts := TokenStream.lex("a := 10i64\nb := a + 5i64\nb * 2i64")
    return Code.fromTokenStream(ts)
}

// 3. Round-trip `Code -> TokenStream -> Code` preserving calls and field access (`p.x`).
roundTripCode :: fn(expr: Code) -> Code = expr.tokenStream().toCode()

// 4. Empty `TokenStream` converts to empty `Code`.
noopTokens :: fn() -> Code = TokenStream.empty().toCode()

Pair :: struct { x: i64, y: i64 }

addOne :: fn(v: i64) -> i64 = v + 1i64

main :: fn(n: i64) -> i64 {
    #insert(noopTokens())
    p := Pair.{ x = n, y = 7i64 }
    m := cMax(p.x, p.y)
    mp := cMax(n, 10i64)
    blk := { #insert(multiLineBlock()) }
    rt := roundTripCode(addOne(p.x) + p.y)
    return m + mp + blk + rt
}
"#;
    // n = 5: m = 7; mp = 10; blk = 30; rt = 13 => 60
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(5)]).expect("TokenStream.toCode must run"),
        Value::Int(60)
    );
    // n = 12: m = 12; mp = 12; blk = 30; rt = 20 => 74
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(12)]).expect("TokenStream.toCode must run"),
        Value::Int(74)
    );
}

#[test]
fn token_stream_large_push_slice_append_is_linear_and_fast() {
    // Builds a 2,505-token statement block (`sum := 0i64; sum += 1i64; ...; sum`, 500 updates)
    // via `.push(...)` in a comptime loop, tests O(log N) `.at(i)` and O(1)/O(log N) `.slice(...)`
    // + `.append(...)`, then converts via `.toCode()` and runs the resulting block.
    // Previously `push` was O(N²) (~3M deep clones); with the persistent rope + zero-clone fast paths
    // this completes in milliseconds.
    let src = r#"
use std.core.syntax.{ Token, TokenStream, TokenTree }

buildLargeBlock :: fn() -> Code {
    sum_tok := Token.ident("sum")
    colon := Token.punct(":", .joint)
    plus := Token.punct("+", .joint)
    eq := Token.punct("=", .alone)
    semi := Token.punct(";", .alone)
    zero := Token.number("0i64")
    one := Token.number("1i64")
    ts := TokenStream.empty()
        .push(.ident(sum_tok))
        .push(.punct(colon))
        .push(.punct(eq))
        .push(.literal(zero))
        .push(.punct(semi))
    i := 0
    while i < 500 {
        ts = ts
            .push(.ident(sum_tok))
            .push(.punct(plus))
            .push(.punct(eq))
            .push(.literal(one))
            .push(.punct(semi))
        i += 1
    }
    ts = ts.push(.ident(sum_tok))
    // Exercise `.len()`, `.at(i)` across rope boundaries, `.slice(lo, hi)`, and `.append(...)`
    half := ts.slice(0, 1250)
    rest := ts.slice(1250, ts.len())
    rebuilt := half.append(rest)
    last_ok := match rebuilt.at(2505) {
        .some(.ident(tok)) => tok.kind() == .ident && tok.text() == "sum",
        _ => false,
    }
    if rebuilt.len() == 2506 && last_ok {
        return rebuilt.toCode()
    }
    return #code { 0i64 }
}

main :: fn() -> i64 = { #insert(buildLargeBlock()) }
"#;
    let start = std::time::Instant::now();
    let res = run_mode(src, BuildMode::Debug, &[]).expect("large TokenStream push/slice/append/toCode must run");
    let elapsed = start.elapsed();
    assert_eq!(res, Value::Int(500));
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "2,506-token TokenStream build + toCode took too long: {elapsed:?}"
    );
}

#[test]
fn token_quote_syntax_splicing_partial_fragments_and_vm_loops() {
    let src = r#"
use std.core.syntax.{ Token, TokenStream, TokenTree }

// 1. One-line C-style MAX macro built with `#tokens { ... #insert(...) ... }.toCode()`!
cMax :: fn(a: Code, b: Code) -> Code =
    #tokens { if (#insert(a)) > (#insert(b)) { #insert(a) } else { #insert(b) } }.toCode()

// 2. Arbitrary partial syntax fragments (not valid standalone Dark statements) composed via `#insert`!
buildTypedAdd :: fn($T: type, name: Token, delta: i64) -> Code {
    sig_part := #tokens { -> #insert(T) }
    op_part := #tokens { += #insert(delta); }
    // Verify partial fragments have expected token counts and text
    if sig_part.len() != 3 || op_part.len() != 4 {
        return #code { 0i64 }
    }
    ts := #tokens {
        #insert(name): #insert(T) = 10
        #insert(name) #insert(op_part)
        #insert(name)
    }
    return ts.toCode()
}

// 3. Splice TokenStream, Token, TokenTree, Code, int (including negative), bool, str, and nested #tokens!
spliceAllKinds :: fn(expr: Code) -> Code {
    x_tok := Token.ident("x")
    tree := TokenTree.ident(x_tok)
    neg := -3i64
    flag := true
    empty := #tokens {}
    nested := #tokens { #insert(empty) #insert(tree) + #insert(expr) }
    ts := #tokens {
        #insert(x_tok) := 20i64
        res := if #insert(flag) { #insert(nested) + #insert(neg) } else { 0i64 }
        res
    }
    return ts.toCode()
}

// 4. Comptime VM loop using `#tokens { #insert(body) sum += 1i64; }` (500 statements, O(1) rope append + cached chunks).
buildLoopWithTokenQuote :: fn() -> Code {
    body := #tokens { sum := 0i64; }
    i := 0
    while i < 500 {
        body = #tokens { #insert(body) sum += 1i64; }
        i += 1
    }
    return #tokens { #insert(body) sum }.toCode()
}

// 5. Direct `#run` folding of `#tokens { ... }` (tests Folder::fold_token_quote as well as DIL VM Kind::CtTokens).
STATIC_LEN :: #run #tokens { fn (a + b) -> i64 }.len()
SPLICED_LEN :: #run #tokens { #insert(#tokens { x y }) z }.len()

main :: fn(n: i64) -> i64 {
    m := cMax(n, 7i64)
    t := { #insert(buildTypedAdd(i64, Token.ident("acc"), 5i64)) }
    s := { #insert(spliceAllKinds(#code { n * 2i64 })) }
    l := { #insert(buildLoopWithTokenQuote()) }
    // STATIC_LEN = 5 (`fn`, `(a + b)`, `-`, `>`, `i64`); SPLICED_LEN = 3 (`x`, `y`, `z`)
    extra := if STATIC_LEN == 5 && SPLICED_LEN == 3 { 1i64 } else { 0i64 }
    return m + t + s + l + extra
}
"#;
    // n = 10:
    //   m = max(10, 7) = 10
    //   t = 10 + 5 = 15
    //   s = 20 + (10 * 2) + (-3) = 37
    //   l = 500
    //   extra = 1
    //   total = 10 + 15 + 37 + 500 + 1 = 563
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(10)]).expect("#tokens quote must run"),
        Value::Int(563)
    );
    // n = 3:
    //   m = max(3, 7) = 7
    //   t = 15
    //   s = 20 + 6 - 3 = 23
    //   l = 500
    //   extra = 1
    //   total = 546
    assert_eq!(
        run_mode(src, BuildMode::Debug, &[Value::Int(3)]).expect("#tokens quote must run"),
        Value::Int(546)
    );
}
