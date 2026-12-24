//! `@invariant` under writes (`dil/src/doc/verification.md`, section 6): a broken invariant is never assumed.

use dark_lang_diagnostics::consumer::StringConsumer;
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
    lower_main(&mut fe, &consumer, file)
}

fn lower_main(
    fe: &mut Frontend,
    consumer: &StringConsumer,
    file: dark_lang_frontend::ids::FileId,
) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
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
    let lowered = lower(fe, &[main]);
    let report = strip_ansi(&consumer.take());
    let res = lowered.map(|p| (p.built, p.roots[0].1.clone()));
    (res, report)
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for next in chars.by_ref() {
                if next == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

const PRELUDE: &str = "
use std.core.base
use std.core.ops

@invariant(self.val <= 10)
Small :: struct {
    val: i64,
}

@invariant(self.lo <= self.hi)
Span :: struct {
    lo: i64,
    hi: i64,
}

Holder :: struct {
    small: Small,
}

@inline(never)
read :: fn(s: in Small) -> i64 {
    if s.val > 10 { return 111 }
    return s.val
}
";

fn run(body: &str, safety_checks: bool, arg: i64) -> Result<Value, String> {
    let src = format!("{PRELUDE}\n{body}");
    let (built, report) = compile_with_config(&src, BuildMode::Debug, safety_checks);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (built, main) = built.expect("lowered");
    let vm = Vm::new();
    vm.add_built(&built).expect("loads");
    vm.call(&main, &[Value::Int(arg.into())]).map_err(|e| e.to_string())
}

/// `body` runs with a value that keeps the invariant, and stops at the assert with one that breaks it.
fn asserts(body: &str, good: (i64, i64), bad: i64) {
    assert_eq!(run(body, true, good.0), Ok(Value::Int(good.1.into())), "{body}");
    let err = run(body, true, bad).expect_err(body);
    assert!(err.contains("struct invariant violated"), "{body}\n{err}");
}

#[test]
fn a_broken_local_that_is_only_read_is_not_assumed() {
    // the program of the design's section 2
    let body = "
main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    s.val = n
    if s.val > 10 { return 111 }
    return s.val
}";
    assert_eq!(run(body, true, 50), Ok(Value::Int(111)));
    assert_eq!(run(body, false, 50), Ok(Value::Int(111)));
    assert_eq!(run(body, true, 7), Ok(Value::Int(7)));
}

#[test]
fn nothing_is_assumed_without_safety_checks() {
    let body = "
main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    s.val = n
    return read(s)
}";
    assert_eq!(run(body, false, 50), Ok(Value::Int(111)));
}

#[test]
fn passing_the_value_on_shows_the_invariant() {
    asserts(
        "
main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    s.val = n
    return read(s)
}",
        (7, 7),
        50,
    );
}

#[test]
fn returning_the_value_shows_it() {
    asserts(
        "
@inline(never)
make :: fn(n: i64) -> Small {
    s := Small.{ val = 1 }
    s.val = n
    return s
}

main :: fn(n: i64) -> i64 = read(make(n))",
        (7, 7),
        50,
    );
}

#[test]
fn storing_the_value_shows_it() {
    asserts(
        "
main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    s.val += n
    h := Holder.{ small = s }
    return h.small.val
}",
        (6, 7),
        50,
    );
}

#[test]
fn a_callers_value_is_shown_at_every_return() {
    let body = "
@inline(never)
set :: fn(s: inout Small, n: i64) {
    s.val = n
    if n == 3 { return }
}

main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    set(&s, n)
    return s.val
}";
    asserts(body, (7, 7), 50);
    assert_eq!(run(body, true, 3), Ok(Value::Int(3)));
}

#[test]
fn two_fields_change_one_after_the_other() {
    asserts(
        "
@inline(never)
move_to :: fn(s: inout Span, at: i64) {
    s.lo = at
    s.hi = 10
}

main :: fn(n: i64) -> i64 {
    s := Span.{ lo = 0, hi = 0 }
    move_to(&s, n)
    return s.hi - s.lo
}",
        (7, 3),
        50,
    );
}

#[test]
fn a_struct_inside_another_is_shown() {
    asserts(
        "
main :: fn(n: i64) -> i64 {
    h := Holder.{ small = Small.{ val = 1 } }
    h.small.val = n
    return read(h.small)
}",
        (7, 7),
        50,
    );
}

#[test]
fn a_write_through_a_parameter_of_a_field_is_shown() {
    asserts(
        "
@inline(never)
fill :: fn(x: inout i64, n: i64) { x = n }

main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    fill(&s.val, n)
    return read(s)
}",
        (7, 7),
        50,
    );
}

/// What checking `app`, which uses `lib`, reports.
fn check_two(lib: &str, app: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let lib_pkg = fe.add_package("lib");
    fe.add_file(lib_pkg, "cell.dk", lib);
    let app_pkg = fe.add_package("app");
    let file = fe.add_file(app_pkg, "main.dk", app);
    lower_main(&mut fe, &consumer, file).1
}

const CELL: &str = "
use std.core.base
use std.core.ops

@invariant(self.val <= 10)
Cell :: struct {
    val: i64,
    tag: i64,
}

extend Cell {
    set :: fn(inout self, n: i64) { self.val = n }
}
";

#[test]
fn another_package_writes_the_field_only_through_the_types_own() {
    let app = |body: &str| format!("use std.core.base\nuse std.core.ops\nuse lib.cell.{{ Cell }}\nmain :: fn() -> i64 {{\n    c := Cell.{{ val = 1, tag = 0 }}\n    {body}\n    return c.val\n}}\n");
    for allowed in ["c.tag = 99", "c.set(2)", "c = Cell.{ val = 2, tag = 0 }"] {
        let report = check_two(CELL, &app(allowed));
        assert!(report.is_empty(), "{allowed}\n{report}");
    }
    for refused in ["c.val = 99", "c.val += 1", "bump(&c.val)\n}\nbump :: fn(x: inout i64) { x = 99\n"] {
        let report = check_two(CELL, &app(refused));
        assert!(report.contains("E375"), "{refused}\n{report}");
    }
}

#[test]
fn an_element_written_in_place_is_asserted_at_once() {
    asserts(
        "
main :: fn(n: i64) -> i64 {
    cells: FixedArray(Small, 2) = [Small.{ val = 1 }, Small.{ val = 2 }]
    i: usize = 1
    cells[i].val = n
    return read(cells[i])
}",
        (7, 7),
        50,
    );
}

#[test]
fn a_loops_writes_are_shown_after_it() {
    asserts(
        "
main :: fn(n: i64) -> i64 {
    s := Small.{ val = 0 }
    for i in 0..n {
        s.val += 1
    }
    return read(s)
}",
        (7, 7),
        50,
    );
}

#[test]
fn a_method_on_the_value_is_shown() {
    asserts(
        "
extend Small {
    @inline(never)
    put :: fn(inout self, n: i64) { self.val = n }
}

main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    s.put(n)
    return read(s)
}",
        (7, 7),
        50,
    );
}

#[test]
fn a_closures_write_is_shown() {
    asserts(
        "
main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    set := { |v: i64| s.val = v }
    set(n)
    return read(s)
}",
        (7, 7),
        50,
    );
}

#[test]
fn the_value_is_shown_before_a_later_argument_and_after_a_match() {
    asserts(
        "
main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    if n > 0 {
        s.val = n
    }
    t := s
    return read(t)
}",
        (7, 7),
        50,
    );
}

#[test]
fn a_write_through_a_key_path_is_asserted_at_once() {
    asserts(
        "
use std.core.keypath.{ KeyPath }

main :: fn(n: i64) -> i64 {
    s := Small.{ val = 1 }
    key: KeyPath(Small, i64) = \\.val
    s[key] = n
    return read(s)
}",
        (7, 7),
        50,
    );
}

#[test]
fn a_key_path_into_a_nested_struct_is_asserted() {
    asserts(
        "
use std.core.keypath.{ KeyPath }

main :: fn(n: i64) -> i64 {
    h := Holder.{ small = Small.{ val = 1 } }
    key: KeyPath(Holder, i64) = \\.small.val
    h[key] = n
    return read(h.small)
}",
        (7, 7),
        50,
    );
}

#[test]
fn a_length_of_zero_sized_elements_bounds_nothing() {
    let body = "
use std.core.slice.{ Slice }

Unit :: struct {}

@invariant(self.len <= self.buf.len())
Counted :: struct {
    buf: Slice(Unit),
    len: usize,
}

@inline(never)
size :: fn(c: in Counted) -> usize = c.len

main :: fn(n: i64) -> i64 {
    c := Counted.{ buf = Slice(Unit).empty(), len = 0 }
    for i in 0..n {
        c.len += 1
    }
    return size(c).to(i64)
}";
    assert_eq!(run(body, true, 3), Ok(Value::Int(3)));
}
