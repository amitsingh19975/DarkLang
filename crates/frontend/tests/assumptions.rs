//! Facts the compiler takes without proof (`dil/src/doc/verification.md`, section 7).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, Verify, Workspace};
use dark_lang_frontend::ids::EntityId;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_dil::builder::Built;

/// The diagnostics of lowering `main`, or nothing if it compiles.
fn errors(src: &str) -> String {
    compile(src, true).err().unwrap_or_default()
}

/// Runs `main(n)` with safety checks off: what it gives, or the message of its trap.
fn run_unchecked(src: &str, n: i64) -> Result<i64, String> {
    let (built, main) = compile(src, false).unwrap_or_else(|report| panic!("{report}"));
    let vm = Vm::new();
    vm.add_built(&built).expect("loads");
    match vm.call(&main, &[Value::Int(n)])? {
        Value::Int(out) => Ok(out),
        other => panic!("an integer, got {other:?}"),
    }
}

/// `main` lowered, with its symbol, or the diagnostics.
fn compile(src: &str, safety_checks: bool) -> Result<(Built, String), String> {
    compile_as(src, safety_checks, true, Verify::Off)
}

fn compile_as(src: &str, safety_checks: bool, contracts: bool, verify: Verify) -> Result<(Built, String), String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    let mut config = BuildConfig::default();
    config.safety_checks = safety_checks;
    config.contracts = contracts;
    // (most of these are about what is trusted and what is checked as it runs, not what is proved)
    config.verify = verify;
    fe.set_build_config(config);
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
    // (a declaration's error is reported even where lowering goes through)
    assert!(lowered.is_ok() || !report.is_empty(), "a failure with no diagnostic");
    match lowered {
        Ok(p) if report.is_empty() => Ok((p.built, p.roots[0].1.clone())),
        _ => Err(report),
    }
}

const PRELUDE: &str = "use std.core.base
use std.core.ops
builtin :: use @compiler(builtin)
Small :: i32 within 0..=10
";

#[test]
fn stating_a_range_without_a_check_needs_unsafe() {
    let report = errors(&format!(
        "{PRELUDE}main :: fn(n: i32) -> i32 {{
    y: Small = builtin.integer.assume(Small, n)
    return y.get()
}}
"
    ));
    assert!(report.contains("E294"), "{report}");
}

#[test]
fn an_unsafe_block_may_state_a_range() {
    let report = errors(&format!(
        "{PRELUDE}main :: fn(n: i32) -> i32 {{
    y: Small = unsafe {{ builtin.integer.assume(Small, n) }}
    return y.get()
}}
"
    ));
    assert_eq!(report, "");
}

#[test]
fn the_checked_conversions_to_a_range_stay_safe() {
    let report = errors(&format!(
        "{PRELUDE}main :: fn(n: i32) -> i32 {{
    a := n.to(Small)
    b := n.to(Small, .clamp)
    return a.get() + b.get()
}}
"
    ));
    assert_eq!(report, "");
}

#[test]
fn a_conversion_into_a_range_traps_with_safety_checks_off() {
    for (from, to, bad) in [
        ("i32", "i32 within 0..=10", 100),
        ("i64", "i32 within 0..=10", 100),
        ("f64", "i32 within 0..=10", 100),
        ("i32", "u32 within 1..=10", 0),
        // wrapped to the base width it would be 44, inside the range
        ("i32", "u8 within 0..=100", 300),
    ] {
        let src = format!(
            "use std.core.base
use std.core.ops
T :: {to}
main :: fn(n: i32) -> i32 {{
    y := n.to({from}).to(T)
    return y.get().to(i32)
}}
"
        );
        assert_eq!(run_unchecked(&src, 7), Ok(7), "{from} to {to}");
        let trapped = run_unchecked(&src, bad);
        assert!(trapped.as_ref().is_err_and(|e| e.contains("range")), "{from} to {to}: {trapped:?}");
    }
}

#[test]
fn a_post_compares_with_what_a_value_was_on_entry() {
    for (step, ok) in [(1, true), (2, false)] {
        let src = format!(
            "use std.core.base
use std.core.ops
bump :: fn(n: inout i32)
post n == old(n) + 1
{{
    n += {step}
}}
main :: fn(n: i32) -> i32 {{
    x := n
    bump(&x)
    return x
}}
"
        );
        let out = run_unchecked(&src, 4);
        if ok {
            assert_eq!(out, Ok(5));
        } else {
            assert!(out.as_ref().is_err_and(|e| e.contains("old(n)")), "{out:?}");
        }
    }
}

#[test]
fn old_takes_one_plain_value() {
    for clause in ["old() == 0", "old(result) == 0", "old(old(n)) == 0", "old(xs).len() == 0"] {
        let report = errors(&format!(
            "use std.core.base
use std.core.ops
f :: fn(n: i32, xs: Slice(i32)) -> i32
post {clause}
{{
    return n
}}
main :: fn(n: i32) -> i32 {{
    a: [2]i32 = [1, 2]
    return f(n, a.asSlice())
}}
"
        ));
        assert!(report.contains("E376"), "{clause}: {report}");
    }
}

#[test]
fn clauses_say_something_of_every_or_some_value_in_a_range() {
    let src = "use std.core.base
use std.core.ops
use std.core.assert.{ forall, exists }
f :: fn(n: i32) -> i32
pre forall(0..n) { |i| i < 5 }
post exists(0..n + 1) { |i| i == result }
{
    return n
}
g :: fn(n: i32) -> i32
post exists(0..n) { |i| i == result }
{
    return n
}
main :: fn(n: i32) -> i32 {
    if n < 0 { return g(3) }
    return f(n)
}
";
    assert_eq!(run_unchecked(src, 5), Ok(5));
    let every = run_unchecked(src, 6);
    assert!(every.as_ref().is_err_and(|e| e.contains("forall")), "{every:?}");
    let some = run_unchecked(src, -1);
    assert!(some.as_ref().is_err_and(|e| e.contains("exists")), "{some:?}");
}

#[test]
fn raw_ir_that_assumes_something_needs_unsafe() {
    let program = |wrap: (&str, &str), ir: &str| {
        format!(
            "use std.core.base
use std.core.ops
main :: fn(n: i32) -> i32 {{
    big := n > 0
    {}#ir(%c = big) -> () {{ {ir} }}{}
    return n
}}
",
            wrap.0, wrap.1
        )
    };
    let claim = "\"llvm.intr.assume\"(%c) : (i1) -> ()";
    assert!(errors(&program(("", ""), claim)).contains("assuming op"));
    assert_eq!(run_unchecked(&program(("unsafe { ", " }"), claim), 3), Ok(3));
    // a check, and a word in a message or a comment, claim nothing
    let checked = "cf.assert %c, \"not unreachable\" // nsw\n";
    assert_eq!(run_unchecked(&program(("", ""), checked), 3), Ok(3));
}

#[test]
fn an_ir_function_that_assumes_something_is_unsafe() {
    let program = |attr: &str, call: (&str, &str)| {
        format!(
            "use std.core.base
use std.core.ops
{attr}claim :: fn.ir(%c: bool) {{
    \"llvm.intr.assume\"(%c) : (i1) -> ()
    func.return
}}
main :: fn(n: i32) -> i32 {{
    {}claim(n > 0){}
    return n
}}
",
            call.0, call.1
        )
    };
    let report = errors(&program("", ("", "")));
    assert!(report.contains("E377"), "{report}");
    assert_eq!(run_unchecked(&program("@unsafe\n", ("unsafe { ", " }")), 3), Ok(3));
}

/// `main(n)` of a build with the safety checks off too, which says nothing about contracts.
fn run_with_contracts(src: &str, n: i64, contracts: bool, verify: Verify) -> Result<i64, String> {
    let (built, main) = compile_as(src, false, contracts, verify).unwrap_or_else(|report| panic!("{report}"));
    let vm = Vm::new();
    vm.add_built(&built).expect("loads");
    match vm.call(&main, &[Value::Int(n)])? {
        Value::Int(out) => Ok(out),
        other => panic!("an integer, got {other:?}"),
    }
}

#[test]
fn contracts_are_checked_with_safety_off_and_never_run_with_contracts_off() {
    // (each clause divides by `n`: were one run at all, 0 would trap)
    let unproved = r#"
half :: fn(n: i64) -> i64
pre 10 / n > 0
post 10 / result > 0
= n / 2
@inline
spliced :: fn(n: i64) -> i64 pre n > 0 post result > 0 = n
count :: fn(n: i64) -> i64 {
    i: i64 = 0
    while i < 3
    invariant 10 / n > 100
    {
        i += 1
    }
    return i
}
main :: fn(n: i64) -> i64 = half(n) + spliced(n) + count(n)
"#;
    let unproved = format!("{PRELUDE}{unproved}");
    assert_eq!(run_with_contracts(&unproved, 0, false, Verify::Off), Ok(3));
    assert_eq!(run_with_contracts(&unproved, -8, false, Verify::Off), Ok(-9));
    assert!(run_with_contracts(&unproved, -8, true, Verify::Off).is_err());

    // the same where the callee is proved and its caller, which states nothing, is not
    let proved = format!("{PRELUDE}pos :: fn(n: i64) -> i64 pre n > 0 post result > 0 = n\nmain :: fn(n: i64) -> i64 = pos(n)\n");
    assert_eq!(run_with_contracts(&proved, -1, false, Verify::Contracts), Ok(-1));
    assert!(run_with_contracts(&proved, -1, true, Verify::Contracts).is_err());

    // what is proved is still proved
    let wrong = format!("{PRELUDE}bad :: fn(n: i64) -> i64 post result > n = n\nmain :: fn(n: i64) -> i64 = bad(n)\n");
    let said = compile_as(&wrong, true, false, Verify::Contracts).err().unwrap_or_default();
    assert!(said.contains("E379"), "{said}");
}
