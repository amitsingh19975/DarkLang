//! What is part of a value something else owns (a field, an element, the place a projection gives) is used where it
//! is: nothing moves out of it.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn check(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("the std library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    fe.check_type_decls(&[file]);
    let fns: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && matches!(entity.kind, EntityKind::Function(_))
        })
        .map(|f| fe.key(UnitId::Entity(f), EntityStage::Body))
        .collect();
    let _ = fe.run(&fns);
    consumer.take()
}

const PRELUDE: &str = "\
use std.box.{ Box }
Handle :: struct: ~Copy { fd: i64 }
W :: struct { h: Handle, o: Option(Handle) }
V :: struct { h: Handle }
first :: fn(w: in W) -> in Handle = w.h
firstMut :: fn(w: inout W) -> inout Handle = w.h
maybe :: fn(w: in W) -> in Option(Handle) = w.o
extend W { handle :: fn(self) -> in Handle = self.h }
peek :: fn(h: Handle) -> i64 = h.fd
consume :: fn(h: move Handle) -> i64 = h.fd
make :: fn() -> W = W.{ h = Handle.{ fd = 1 }, o = .none }
";

#[track_caller]
fn rejects(body: &str) {
    let said = check(&format!("{PRELUDE}{body}\n"));
    assert_eq!(said.matches("error[").count(), 1, "{body}\n{said}");
    assert!(said.contains("cannot move out of"), "{body}\n{said}");
}

#[test]
fn a_projection_is_not_bound_or_moved() {
    rejects("g :: fn(w: W) -> i64 {\n    h := first(w)\n    return h.fd\n}");
    rejects("g :: fn() -> i64 {\n    w := make()\n    h := first(w)\n    return h.fd\n}");
    rejects("g :: fn() -> i64 {\n    w := make()\n    h := firstMut(&w)\n    return h.fd\n}");
    rejects("g :: fn(w: W) -> i64 {\n    h := w.handle()\n    return h.fd\n}");
    rejects("g :: fn(w: W) -> i64 {\n    h := Handle.{ fd = 0 }\n    h = first(w)\n    return h.fd\n}");
    rejects("g :: fn(w: W) -> i64 {\n    v := V.{ h = first(w) }\n    return v.h.fd\n}");
    rejects("g :: fn(w: W) -> i64 {\n    t := (first(w), 1)\n    return t.0.fd\n}");
    rejects("g :: fn(w: W) -> i64 {\n    h := { first(w) }\n    return h.fd\n}");
    rejects("g :: fn(w: W) -> i64 = consume(move first(w))");
    rejects("g :: fn(w: W) -> Handle {\n    return first(w)\n}");
    rejects("g :: fn(w: W) -> i64 {\n    h := maybe(w) ?? return 0\n    return h.fd\n}");
}

#[test]
fn a_projection_is_not_a_function_value() {
    let said = check(&format!("{PRELUDE}g :: fn() {{\n    f := first\n}}\n"));
    assert!(said.contains("a projection can't be a function value"), "{said}");
}

#[test]
fn a_dereference_that_only_borrows_is_not_moved_out_of() {
    let boxed = "Two :: struct { b: Box(Box(i64)) }\n";
    rejects(&format!("{boxed}g :: fn(w: Two) -> i64 {{\n    b := w.b.*\n    return b.*\n}}"));
    rejects(&format!("{boxed}g :: fn(w: move Two) -> i64 {{\n    t := (w.b.*, 1)\n    return t.0.*\n}}"));
}

#[test]
fn what_a_pattern_binds_out_of_a_part_stays_there() {
    // a field of a local, and a projection
    for subject in ["w.o", "maybe(w)"] {
        rejects(&format!(
            "g :: fn() -> i64 {{\n    w := make()\n    match {subject} {{ .some(h) => {{ return consume(move h) }}, .none => {{ return 0 }} }}\n}}"
        ));
        rejects(&format!(
            "g :: fn() -> i64 {{\n    w := make()\n    if {subject} is .some(h) {{ return consume(move h) }}\n    return 0\n}}"
        ));
    }
}

#[test]
fn a_part_is_used_where_it_is() {
    let said = check(&format!(
        "{PRELUDE}member :: fn(w: W) -> i64 = first(w).fd
passed :: fn(w: W) -> i64 = peek(first(w))
fallback :: fn(w: W) -> i64 = (maybe(w) ?? return 0).fd
matched :: fn(w: W) -> i64 {{
    match maybe(w) {{ .some(h) => {{ return peek(h) }}, .none => {{ return 0 }} }}
}}
number :: fn(xs: FixedArray(i64, 2)) -> in i64 = xs[0]
copied :: fn(xs: FixedArray(i64, 2)) -> i64 {{
    x := number(xs)
    return x
}}
Own :: struct {{ o: Option(Handle) }}
extend Own {{
    take :: fn(move self) -> i64 {{
        match self.o {{ .some(h) => {{ return consume(move h) }}, .none => {{ return 0 }} }}
    }}
}}
"
    ));
    assert!(said.is_empty(), "{said}");
}
