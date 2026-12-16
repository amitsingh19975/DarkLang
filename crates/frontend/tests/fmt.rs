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
    s3 := bufPrint(out buf, f"{name}|{name:>6}|{name:*^8}|{name:?}|{true}")
    match s3 {
        .some(t) => if t != "dark|  dark|**dark**|\"dark\"|true" { return 5 },
        .none => return 6,
    }
    x := 3.5
    s4 := bufPrint(out buf, f"{x}|{x:.2}|{2.0:?}|{0.1}")
    match s4 {
        .some(t) => if t != "3.5|3.50|2.0|0.1" { return 7 },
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
fn fmt_debug_reflection_collections_and_fixed_writer() {
    let src = r#"
use std.core.fmt.{ Format, bufPrint, CountingWriter, Text }

Point :: struct { x: i32, y: i32 }
Color :: enum { red, green, blue }

main :: fn() -> i64 {
    buf: [160]u8 = _
    p := Point.{ x = 3, y = -4 }
    s := bufPrint(out buf, f"{p:?}")
    match s {
        .some(t) => if t != "Point { x: 3, y: -4 }" { return 1 },
        .none => return 2,
    }
    c := Color.green
    s2 := bufPrint(out buf, f"{c:?}")
    match s2 {
        .some(t) => if t != "green" { return 3 },
        .none => return 4,
    }
    o: Option(i32) = .some(7)
    e: Option(i32) = .none
    s3 := bufPrint(out buf, f"{o:?}|{e:?}")
    match s3 {
        .some(t) => if t != ".some(7)|.none" { return 5 },
        .none => return 6,
    }
    arr: [3]i32 = [1, 2, 3]
    sl: []i32 = arr
    s4 := bufPrint(out buf, f"{sl:?}")
    match s4 {
        .some(t) => if t != "[1, 2, 3]" { return 7 },
        .none => return 8,
    }
    ch := 'a'
    q := "a\nb"
    s5 := bufPrint(out buf, f"{ch}|{ch:?}|{q:?}")
    match s5 {
        .some(t) => if t != "a|'a'|\"a\\nb\"" { return 9 },
        .none => return 10,
    }
    cw := CountingWriter.new()
    t: Text = f"{p:?}-{c:?}"
    t.writeTo(&cw)
    if cw.count() != 27 { return 11 }
    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn fmt_type_show_and_debug() {
    let src = r#"
use std.core.fmt.{ Format, CountingWriter, Writer, bufPrint }
use std.core.dyn.{ Dyn }

Point :: struct { x: i32, y: i32 }

measureType :: fn(t: type) -> usize {
    cw := CountingWriter.new()
    t.show(&cw, Format.{})
    t.debug(&cw, Format.{})
    return cw.count()
}

// "Point" + "Point" = 10 bytes, evaluated on the comptime VM via `extend type`'s `show`/`debug`
CT_LEN :: measureType(Point)

main :: fn() -> i64 {
    if CT_LEN != 10 { return 1 }

    buf: [128]u8 = _
    s := bufPrint(out buf, f"{i32}:{Point}")
    match s {
        .some(t) => if t != "i32:Point" { return 2 },
        .none => return 3,
    }
    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}
