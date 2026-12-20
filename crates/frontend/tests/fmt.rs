//! Tests for std.core.fmt runtime formatting.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn run_main(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.session.build.info_level = dark_lang_frontend::workspace::InfoLevel::Full;
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]);
    let diags = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("lower error: {e}\n{diags}")),
    };
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}


#[test]
fn fmt_integers_floats_strings_and_runtime_interpolation() {
    let src = r#"
use std.core.fmt.{ FixedWriter, Format, bufPrint, CountingWriter }

main :: fn() -> i64 {
    buf: [128]u8 = _
    n := 255
    s := bufPrint(out buf, f"[{n}][{n:x}][{n:#X}][{n:b}][{n:>6}][{n:<6}][{n:06}]")
    match s {
        .some(t) => if t != "[255][ff][0XFF][11111111][   255][255   ][000255]" { return 1 },
        .none => return 2,
    }
    neg := -42
    s2 := bufPrint(out buf, f"{neg}|{neg:+}|{7:+}|{1000000:,}")
    match s2 {
        .some(t) => if t != "-42|-42|+7|1,000,000" { return 3 },
        .none => return 4,
    }
    name := "dark"
    s3 := bufPrint(out buf, f"{name}|{name:>6}|{name:*^8}|{name=}|{true}")
    match s3 {
        .some(t) => if t != "dark|  dark|**dark**|name = \"dark\"|true" { return 5 },
        .none => return 6,
    }
    x := 3.5
    s4 := bufPrint(out buf, f"{x}|{x:.2}|{0.1}")
    match s4 {
        .some(t) => if t != "3.5|3.50|0.1" { return 7 },
        .none => return 8,
    }
    w: usize = 5
    s5 := bufPrint(out buf, f"{n:>{w}}|{n=}")
    match s5 {
        .some(t) => if t != "  255|n = 255" { return 9 },
        .none => return 10,
    }
    tiny: [3]u8 = _
    if bufPrint(out tiny, f"{n}{n}") is .some(_) { return 11 }
    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn fmt_universal_display_reflection_collections_depth_and_override() {
    let src = r#"
use std.core.fmt.{ Display, Format, Writer, bufPrint, CountingWriter, Text }
use std.core.dyn.{ Dyn }

Point :: struct { x: i32, y: i32 }
Color :: enum { red, green, blue }
User :: struct { name: str, ch: char }
Boxed :: struct { inner: Point }
Custom :: struct { v: i32 }

extend Custom: Display {
    show :: fn(self, w: inout Dyn(Writer), f: Format) {
        w.print(f"Custom({self.v})")
    }
}

main :: fn() -> i64 {
    buf: [1024]u8 = _
    p := Point.{ x = 3, y = -4 }
    s := bufPrint(out buf, f"{p}")
    match s {
        .some(t) => if t != "Point { x: 3, y: -4 }" { return 1 },
        .none => return 2,
    }
    // Pretty multiline with `{p:#}`
    sp := bufPrint(out buf, f"{p:#}")
    match sp {
        .some(t) => if t != "Point {\n  x: 3,\n  y: -4\n}" { return 12 },
        .none => return 13,
    }
    c := Color.green
    s2 := bufPrint(out buf, f"{c}")
    match s2 {
        .some(t) => if t != "green" { return 3 },
        .none => return 4,
    }
    o: Option(i32) = .some(7)
    e: Option(i32) = .none
    s3 := bufPrint(out buf, f"{o}|{e}")
    match s3 {
        .some(t) => if t != ".some(7)|.none" { return 5 },
        .none => return 6,
    }
    arr: [3]i32 = [1, 2, 3]
    sl: []i32 = arr
    s4 := bufPrint(out buf, f"{sl}")
    match s4 {
        .some(t) => if t != "[1, 2, 3]" { return 7 },
        .none => return 8,
    }
    // Nested strings and chars quote & escape automatically while top-level stay unquoted
    u := User.{ name = "a\nb", ch = 'a' }
    s5 := bufPrint(out buf, f"{u.ch}|{u}")
    match s5 {
        .some(t) => if t != "a|User { name: \"a\\nb\", ch: 'a' }" { return 9 },
        .none => return 10,
    }
    // Custom Display overrides automatic reflection
    cu := Custom.{ v = 9 }
    s6 := bufPrint(out buf, f"{cu}")
    match s6 {
        .some(t) => if t != "Custom(9)" { return 14 },
        .none => return 15,
    }
    // User-overridable maxDepth truncates deep values cleanly
    b := Boxed.{ inner = p }
    cw := CountingWriter.new()
    b.show(&cw, Format.{ maxDepth = 1 })
    // "Boxed { inner: Point { ... } }" = 30 bytes
    if cw.count() != 30 { return 16 }

    cw2 := CountingWriter.new()
    t: Text = f"{p}-{c}"
    t.writeTo(&cw2)
    if cw2.count() != 27 { return 11 }
    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn fmt_type_decl_and_type_info_value() {
    let src = r#"
use std.core.fmt.{ Format, CountingWriter, Writer, bufPrint }
use std.core.dyn.{ Dyn }

Point :: struct { x: i32, y: i32 }
Color :: enum { red, rgb(u8, u8, u8) }
Node :: struct { val: i32, next: Ptr(Node) }

measureType :: fn(t: type) -> usize {
    cw := CountingWriter.new()
    t.show(&cw, Format.{})
    return cw.count()
}

// "Point" = 5 bytes via `extend type`'s `show`
CT_LEN :: measureType(Point)

main :: fn() -> i64 {
    if CT_LEN != 5 { return 1 }

    buf: [1024]u8 = _
    p := Point.{ x = 1, y = 2 }
    s := bufPrint(out buf, f"{i32}|{Point}|{p.Type}")
    match s {
        .some(t) => if t != "i32|Point :: struct { x: i32, y: i32 }|Point :: struct { x: i32, y: i32 }" { return 2 },
        .none => return 3,
    }
    se := bufPrint(out buf, f"{Color}")
    match se {
        .some(t) => if t != "Color :: enum { red, rgb(u8, u8, u8) }" { return 4 },
        .none => return 5,
    }
    // Self-referential struct prints cleanly without infinite recursion
    sn := bufPrint(out buf, f"{Node}")
    match sn {
        .some(t) => if t != "Node :: struct { val: i32, next: Ptr(Node) }" { return 6 },
        .none => return 7,
    }
    // Pretty multiline type declaration with `{Point:#}` and `{p.Type=}` (not quoted like a `str`)
    sp := bufPrint(out buf, f"{Point:#}")
    match sp {
        .some(t) => if t != "Point :: struct {\n    x: i32,\n    y: i32,\n}" { return 8 },
        .none => return 9,
    }
    speq := bufPrint(out buf, f"{p.Type=}")
    match speq {
        .some(t) => if t != "p.Type = Point :: struct { x: i32, y: i32 }" { return 15 },
        .none => return 16,
    }
    // `Point.Info` is a TypeInfo struct value, so it prints its fields!
    si := bufPrint(out buf, f"{Point.Info}")
    match si {
        .some(t) => if !t.startsWith("TypeInfo { ") || !t.contains("name: \"Point\"") { return 10 },
        .none => return 11,
    }
    // `p.Type.Info` and `p.Type.Info.name` on a local variable
    sli := bufPrint(out buf, f"{p.Type.Info}")
    match sli {
        .some(t) => if !t.startsWith("TypeInfo { ") || !t.contains("name: \"Point\"") { return 12 },
        .none => return 13,
    }
    if p.Type.Info.name != "Point" { return 14 }
    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}
