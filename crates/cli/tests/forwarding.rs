//! An argument a `Code` macro inserts behaves as if written where it is inserted: a new value is freed, moved or kept as
//! its use there says, and a place stays a place.

use std::process::{Command, Output};

const PRELUDE: &str = r#"use.syntax std.core.syntax
use std.core.syntax.{ Code }
use std.collections.vec.{ Vec }
use std.io.{ println }
make :: fn() -> String {
    s := String.new()
    s.pushStr("made")
    return s
}
N :: struct { name: str }
O :: struct { held: String }
P :: struct { s: String }
borrow :: fn(s: str) {}
whole :: fn(s: in String) {}
take :: fn(s: move String) {}
grow :: fn(s: inout String) { s.pushStr("!") }
both :: fn(a: in $T, b: in T) {}
mBorrow :: fn(a: Code) -> Code { return #code { borrow(#insert(a)) } }
mTake :: fn(a: Code) -> Code { return #code { take(#insert(a)) } }
mTakeMove :: fn(a: Code) -> Code { return #code { take(move #insert(a)) } }
mGrow :: fn(a: Code) -> Code { return #code { grow(inout #insert(a)) } }
mBind :: fn(a: Code) -> Code { return #code { x := #insert(a); borrow(x.view()) } }
mBoth :: fn(a: Code) -> Code { return #code { both(#insert(a), #insert(a)) } }
mId :: fn(a: Code) -> Code { return #code { #insert(a) } }
mLocal :: fn(a: Code) -> Code { return #code { t := #insert(a); t } }
mMethod :: fn(a: Code) -> Code { return #code { borrow(#insert(a).view()) } }
mInterp :: fn(a: Code) -> Code { return #code { println(f"{#insert(a)}") } }
mLit :: fn(a: Code) -> Code { return #code { borrow(N.{ name = #insert(a) }.name) } }
mOwn :: fn(a: Code) -> Code { return #code { o := O.{ held = #insert(a) }; borrow(o.held.view()) } }
mPush :: fn(a: Code) -> Code { return #code { v := Vec(String).new(); v.push(#insert(a)) } }
mAppend :: fn(a: Code) -> Code { return #code { #insert(a).pushStr("?") } }
mSet :: fn(a: Code) -> Code { return #code { #insert(a) = make() } }
mField :: fn(a: Code) -> Code { return #code { grow(inout #insert(a).s) } }
mDeep :: fn(a: Code) -> Code { return #code { mTake(#insert(a)) } }
mNest :: fn(a: Code) -> Code { return #code { mGrow(#insert(a)) } }
mTwice :: fn(a: Code) -> Code { return #code { take(#insert(a)); take(#insert(a)) } }
mUseAfter :: fn(a: Code) -> Code { return #code { take(#insert(a)); borrow(#insert(a)) } }
mTakeLoop :: fn(a: Code) -> Code { return #code { for _ in 0..3 { take(#insert(a)) } } }
mNever :: fn(a: Code) -> Code { return #code { if false { borrow(#insert(a)) } } }
"#;

fn run(name: &str, body: &str, jit: &[&str]) -> Output {
    let dir = std::env::temp_dir().join(format!("dark-forwarding-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, format!("{PRELUDE}main :: fn() {{\n{body}\n}}\n")).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--fail-on-leaks"])
        .args(jit)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    out
}

#[test]
fn a_forwarded_argument_is_owned_as_its_use_says() {
    // each in a block of its own, all in one program
    let new_values = [
        "mBorrow(make())", "mBorrow(make().view())", "mTake(make())", "mTakeMove(make())", "mBind(make())",
        "mBoth(make())", "mId(make())", "x := mId(make()); borrow(x)", "borrow(mId(make()))", "whole(mId(make()))",
        "take(mId(make()))", "borrow(mLocal(make()))", "x := mLocal(make())", "mMethod(make())", "mInterp(make())",
        "mLit(make())", "mOwn(make())", "mPush(make())", "mDeep(make())", "mTwice(make())", "mUseAfter(make())",
        "mTakeLoop(make())", "mNever(make())", "assert(make() == make(), \"both\")",
    ];
    let places = [
        "s := make(); mGrow(s); mNest(s); assert(s == \"made!!\")",
        "s := make(); mAppend(s); assert(s == \"made?\")",
        "s := make(); mBorrow(s); mBorrow(s)",
        "s := make(); mTake(move s)",
        "s := make(); mTake(s); s = make(); borrow(s)",
        "s := make(); mSet(s); borrow(s)",
        "p := P.{ s = make() }; mField(p); assert(p.s == \"made!\")",
        "s := make(); t := mId(s); borrow(t)",
    ];
    let body: String = new_values.iter().chain(&places).map(|b| format!("    {{ {b} }}\n")).collect();
    for jit in [&["--no-jit"][..], &[]] {
        let out = run("accepted", &body, jit);
        assert!(out.status.success(), "{jit:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn a_forwarded_argument_is_checked_as_if_written_there() {
    let moved = [
        "mTake(s); borrow(s)",
        "mTake(move s); borrow(s)",
        "mBorrow(move s); borrow(s)",
        "mTwice(s)",
        "mUseAfter(s)",
        "mTakeLoop(s)",
        "mDeep(s); borrow(s)",
        "t := mId(s); borrow(s)",
        "take(mId(s)); borrow(s)",
        // moved on one path is moved
        "take(if 1 == 2 { make() } else { s }); borrow(s)",
        "o: Option(String) = .none; take(o ?? s); borrow(s)",
    ];
    for (i, body) in moved.iter().enumerate() {
        let out = run(&format!("moved-{i}"), &format!("    s := make()\n    {body}"), &[]);
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && said.contains("use of moved value `s`"), "{body}: {said}");
    }
    let out = run("unassignable", "    mGrow(make())", &[]);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && said.contains("can't be assigned"), "{said}");
}
