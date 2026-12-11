//! The memory flags say the same with and without the JIT.

use std::process::Command;

const PROGRAM: &str = r#"use std.box.{ Box }
use std.core.mem.{ forget }

main :: fn() -> i64 {
    b := Box.new(7)
    forget(b)
    return 0
}
"#;

#[test]
fn leaks_fail_and_stay_quiet_as_asked_with_and_without_the_jit() {
    let dir = std::env::temp_dir().join(format!("dark-leaks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("leaks.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let run = |flags: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main"])
            .args(flags)
            .current_dir(&dir)
            .output()
            .unwrap();
        (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    for jit in [&["--no-jit"][..], &[]] {
        let flags = |more: &[&'static str]| [jit, more].concat();
        let (code, said) = run(&flags(&[]));
        assert!(code == Some(0) && said.contains("never freed"), "{jit:?}: {code:?} {said}");
        let (code, said) = run(&flags(&["--fail-on-leaks"]));
        assert!(code == Some(1) && said.contains("never freed"), "{jit:?}: {code:?} {said}");
        for quiet in [&["--no-leak-report"][..], &["--accounting", "off"]] {
            let (code, said) = run(&flags(quiet));
            assert!(code == Some(0) && !said.contains("never freed"), "{jit:?} {quiet:?}: {code:?} {said}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

const MATCHED: &str = r#"use std.box.{ Box }
use std.io.{ println }

fail :: fn(n: i64) -> Result(Box(i64), Box(i64)) { if n > 0 { return .ok(Box.new(n)) }; return .err(Box.new(-n)) }

unused :: fn() {
    for i in 0..3 { match fail(1) { .ok(v) => v, .err(_) => Box.new(7) } }
    for i in 0..3 { fail(1) ?? Box.new(7) }
    for i in 0..3 { if i < 2 { fail(1) } }
    // a loop's last value is decided though nothing takes it
    for i in 0..3 { Box.new(1) }
    n: i64 = 0
    while n < 2 {
        n += 1
        Box.new(2)
    }
    for {
        n += 1
        if n > 4 { break }
        Box.new(3)
    }
}
last :: fn() { fail(1) ?? Box.new(7) }

// one iteration takes the `.err` arm, the later ones the `.ok` arm
used :: fn() -> i64 {
    t: i64 = 0
    for i in 0..3 {
        k := i.to(i64, .wrap)
        a := match fail(k) { .ok(v) => v, .err(_) => Box.new(7) }
        b := fail(k) ?? Box.new(7)
        t += a.* + b.*
    }
    n: i64 = 0
    while n < 3 {
        c := match fail(n) { .ok(v) => v, .err(_) => Box.new(7) }
        t += c.*
        n += 1
    }
    return t
}
// the value goes to a local that outlives the loop
kept :: fn() -> i64 {
    a := Box.new(0.to(i64, .wrap))
    b := Box.new(0.to(i64, .wrap))
    for i in 0..3 {
        k := i.to(i64, .wrap)
        a = match fail(k) { .ok(v) => v, .err(_) => Box.new(7) }
        b = fail(k) ?? Box.new(7)
    }
    return a.* + b.*
}
// a guard that fails leaves the payload for the next arm
guarded :: fn() -> i64 {
    t: i64 = 0
    for i in 0..3 {
        c := match fail(i.to(i64, .wrap)) { .ok(v) if v.* > 1 => v, .ok(w) => w, .err(e) => e }
        t += c.*
    }
    return t
}
// a borrowed parameter keeps its payload
peek :: fn(r: Result(Box(i64), Box(i64))) -> i64 { return match r { .ok(v) => v.*, .err(e) => e.* } }

main :: fn() -> i64 {
    unused()
    last()
    r := fail(2)
    println(f"{used()} {kept()} {guarded()} {peek(r) + peek(r)}")
    return 0
}
"#;

#[test]
fn a_match_or_fallback_frees_what_it_does_not_hand_on() {
    let dir = std::env::temp_dir().join(format!("dark-match-leaks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("matched.dk");
    std::fs::write(&file, MATCHED).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", mode, "--check-memory", "--fail-on-leaks"])
            .current_dir(&dir)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        let errors = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && said.starts_with("30 4 3 4\n"), "{mode}: {} {said} {errors}", out.status);
    }
    std::fs::remove_dir_all(&dir).ok();
}

const PARTS: &str = r#"use std.box.{ Box }
use std.io.{ println }

W :: struct { b: Box(i64), o: Option(Box(i64)) }
first :: fn(w: in W) -> in Box(i64) = w.b
maybe :: fn(w: in W) -> in Option(Box(i64)) = w.o

// a field or a projection that is matched keeps its value, whether `w` is borrowed or this function's own
field :: fn(w: W) -> i64 { match w.o { .some(v) => { return v.* }, .none => { return 0 } } }
projected :: fn(w: W) -> i64 { match maybe(w) { .some(v) => { return v.* }, .none => { return 0 } } }
whole :: fn(w: W) -> i64 { match first(w) { v => { return v.* } } }
fallback :: fn(w: W) -> i64 = (maybe(w) ?? return 0).*
local :: fn() -> i64 {
    w := W.{ b = Box.new(1), o = .some(Box.new(2)) }
    t: i64 = 0
    for i in 0..3 {
        match w.o { .some(v) => { t += v.* }, .none => {} }
        match maybe(w) { .some(v) => { t += v.* }, .none => {} }
    }
    return t + first(w).*
}

main :: fn() -> i64 {
    w := W.{ b = Box.new(3), o = .some(Box.new(4)) }
    println(f"{field(w)} {projected(w)} {whole(w)} {fallback(w)} {first(w).*} {local()}")
    println(f"{field(w)} {projected(w)} {whole(w)}")
    return 0
}
"#;

#[test]
fn a_matched_field_or_projection_is_not_freed() {
    let dir = std::env::temp_dir().join(format!("dark-parts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("parts.dk");
    std::fs::write(&file, PARTS).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", mode, "--check-memory", "--fail-on-leaks"])
            .current_dir(&dir)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        let errors = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && said.starts_with("4 4 3 4 3 13\n4 4 3\n"), "{mode}: {} {said} {errors}", out.status);
    }
    std::fs::remove_dir_all(&dir).ok();
}
