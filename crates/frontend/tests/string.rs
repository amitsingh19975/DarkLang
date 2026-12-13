//! Runtime tests for enriched `str` (`std.core.str`) and `String` (`std.string`) APIs.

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
fn str_split_once_boundaries_and_trim_matches() {
    let src = r#"
main :: fn() -> i64 {
    assert("key=val=2".splitOnce("=") is .some(p1) && p1.0 == "key" && p1.1 == "val=2")
    assert("plain".splitOnce("=") is .none)
    assert("a/b/c".rsplitOnce("/") is .some(p2) && p2.0 == "a/b" && p2.1 == "c")
    assert("host:8080".splitOnceByte(b':') is .some(p3) && p3.0 == "host" && p3.1 == "8080")
    assert("hello".splitAtChecked(2) is .some(p4) && p4.0 == "he" && p4.1 == "llo")
    assert("hello".splitAtChecked(99) is .none)
    assert("Hello".eqIgnoreAsciiCase("hELLo"))
    assert(!"Hello".eqIgnoreAsciiCase("world"))
    assert("abc".floorCharBoundary(2) == 2)
    assert("abc".ceilCharBoundary(99) == 3)
    assert("abc".firstChar() is .some(c1) && c1 == 'a')
    assert("abc".lastChar() is .some(c2) && c2 == 'c')
    assert("".firstChar() is .none)
    assert("".lastChar() is .none)
    assert("///path".trimStartMatches("/") == "path")
    assert("path///".trimEndMatches("/") == "path")
    assert("---hi---".trimMatches("-") == "hi")
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn string_editing_transforms_and_traits() {
    let src = r#"
use std.hash.{ hashOf }

main :: fn() -> i64 {
    s := String.fromStr("helo")
    s.insertStr(3, "l")
    assert(s.view() == "hello")
    s.insertChar(5, '!')
    assert(s.view() == "hello!")
    assert(s.pop() is .some(c1) && c1 == '!')
    assert(s.remove(1).toU32() == 'e'.toU32())
    assert(s.view() == "hllo")

    tail := s.splitOff(2)
    assert(s.view() == "hl")
    assert(tail.view() == "lo")

    s.shrinkToFit()
    assert(s.cap() == 2)

    up := String.fromStr("Hello, Dark!")
    up.makeAsciiUppercase()
    assert(up.view() == "HELLO, DARK!")
    up.makeAsciiLowercase()
    assert(up.view() == "hello, dark!")

    assert("ab".repeat(5).view() == "ababababab")
    assert("a-b-c".replace("-", "::").view() == "a::b::c")
    assert("AbC".toAsciiLowercase().view() == "abc")
    assert("AbC".toAsciiUppercase().view() == "ABC")

    parts := ["one", "two", "three"]
    joined := String.join(parts, ", ")
    assert(joined.view() == "one, two, three")

    a := String.fromStr("same")
    b := a.clone()
    assert(a.asBytes().len() == 4)
    assert(a.asBytes()[0] == b's')
    eq := a == b
    assert(eq)
    assert(hashOf(a.view()) == hashOf("same"))
    assert(hashOf(a) == hashOf(b))
    assert(hashOf(a) == hashOf("same"))
    assert(String.fromStr("alpha") < String.fromStr("beta"))

    fromBytes := String.fromUtf8("utf8".asBytes())
    assert(fromBytes is .ok(okS) && okS.view() == "utf8")
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}
