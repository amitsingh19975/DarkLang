//! Hashing: what derives a hash, what a `Dict` takes as a key, and what a type with its own `==` must write.

use std::process::Command;

// every lookup adds what it found, so a missed or a wrong key changes the sum
const KEYS: &str = r#"use std.hash.{ Hash, Hasher, DefaultHasher, hashOf }

Point :: struct { x: i32, y: i32 }
Shape :: enum { dot, line(i64), box(i32, i32) }
Id :: struct { n: u64, seen: u64 }
extend Id: Eq, Hash {
    eq :: fn(in self, other: in Self) -> bool = self.n == other.n
    hash :: fn(in self, state: inout some Hasher) { self.n.hash(state) }
}

main :: fn() -> i64 {
    d: [str: i64] = [:]
    _ = d.insert("a", 1)
    _ = d.insert("abcdefghij", 2)
    p: Dict(Point, i64) = Dict(Point, i64).new()
    for i in 0i32..200i32 {
        _ = p.insert(Point.{ x = i, y = i * 2 }, i.to(i64))
    }
    s: Dict(Shape, i64) = Dict(Shape, i64).new()
    _ = s.insert(.dot, 1)
    _ = s.insert(.line(4), 2)
    _ = s.insert(.box(1, 2), 3)
    t: Dict((i64, str), i64) = Dict((i64, str), i64).new()
    _ = t.insert((1, "x"), 5)
    ids: Dict(Id, i64) = Dict(Id, i64).new()
    _ = ids.insert(Id.{ n = 7, seen = 1 }, 9)
    wide: Dict(i128, i64) = Dict(i128, i64).new()
    _ = wide.insert(-1, 4)
    odd: i65 = -1
    up: FixedArray(i64, 3) = [1, 2, 3]
    down: FixedArray(i64, 3) = [3, 2, 1]
    r: i64 = 0
    r += (d.get("a") ?? 0) + (d.get("abcdefghij") ?? 0)
    r += (p.get(Point.{ x = 150, y = 300 }) ?? 0)
    r += (s.get(.box(1, 2)) ?? 0) + (s.get(.line(4)) ?? 0) + (s.get(.dot) ?? 0) + (s.get(.line(5)) ?? 100)
    r += (t.get((1, "x")) ?? 0) + (ids.get(Id.{ n = 7, seen = 99 }) ?? 0) + (wide.get(-1) ?? 0)
    // different values should not collide, and equal ones agree
    if hashOf(Shape.line(1)) == hashOf(Shape.line(2)) { r += 1000000 }
    if hashOf(("ab", "c")) == hashOf(("a", "bc")) { r += 2000000 }
    if hashOf(odd) != hashOf(odd) || hashOf(up) == hashOf(down) || hashOf('a') == hashOf('b') { r += 4000000 }
    return r
}
"#;

// the sign of a constant wider than 64 bits reaches native code
const WIDE: &str = r#"main :: fn() -> i64 {
    a: i65 = -1
    b: i128 = -1
    return (a.to(i128, .wrap) >> 64i128).to(i64, .wrap) + (b >> 64i128).to(i64, .wrap)
}
"#;

// where a type gets a member: 3 its own `extend`, 2 a blanket, 1 nowhere
const SOURCES: &str = r#"use std.core.keypath.{ MemberSource, memberSource }
P :: struct { n: i64 }
Q :: struct { n: i64 }
extend Q: PartialEq { eq :: fn(in self, other: in Self) -> bool = true }
extend P { twice :: fn(in self) -> i64 = self.n * 2 }
eqOf :: fn($T: type) -> i64 where memberSource(T, \PartialEq.eq) == MemberSource.own = 3
eqOf :: fn($T: type) -> i64 where memberSource(T, \PartialEq.eq) == MemberSource.blanket = 2
eqOf :: fn($T: type) -> i64 where memberSource(T, \PartialEq.eq) == MemberSource.missing = 1
twiceOf :: fn($T: type) -> i64 where memberSource(T, \P.twice) == MemberSource.own = 3
twiceOf :: fn($T: type) -> i64 where memberSource(T, \P.twice) == MemberSource.missing = 1
derived :: fn($T: type) -> bool = memberSource(T, \PartialEq.eq) == MemberSource.blanket
main :: fn() -> i64 {
    ran: i64 = if #run derived(P) { 1 } else { 0 }
    return eqOf(P) * 100000 + eqOf(Q) * 10000 + eqOf(fn(i64) -> i64) * 1000 + twiceOf(P) * 100 + twiceOf(Q) * 10 + ran
}
"#;

// every length up to 200 takes some path through the byte hasher: each prefix is its own key, found again
const LENGTHS: &str = r#"use std.hash.{ hashOf }
main :: fn() -> i64 {
    text: str = "abcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghijabcdefghij"
    d: [str: u64] = [:]
    for n in 0usize..201usize { _ = d.insert(text.slice(0, n), n.to(u64)) }
    wrong: i64 = 0
    // `??` in a loop did not compile to native code
    for n in 0usize..201usize {
        if (d.get(text.slice(0, n)) ?? 999) != n.to(u64) { wrong += 1 }
    }
    // the same letters elsewhere in the text hash the same
    for n in 0usize..191usize {
        if hashOf(text.slice(0, n)) != hashOf(text.slice(10, 10 +% n)) { wrong += 1000 }
    }
    return d.len().to(i64) * 100000 + wrong
}
"#;

// thousands of inserts, removes and re-inserts, so groups fill, wrap past the end and hold deleted slots
const CHURN: &str = r#"// inserts, removes and re-inserts, checked against what must be there
main :: fn() -> i64 {
    d := Dict(u64, u64).new()
    wrong: i64 = 0
    for i in 0u64..5000u64 { _ = d.insert(i *% 7, i) }
    for i in 0u64..5000u64 { if i % 3 == 0 { _ = d.remove(i *% 7) } }
    for i in 0u64..5000u64 {
        want: u64 = if i % 3 == 0 { 999999 } else { i }
        if (d.get(i *% 7) ?? 999999) != want { wrong += 1 }
    }
    for round in 0u64..20u64 {
        for i in 0u64..200u64 { _ = d.insert(1000000 +% round *% 200 +% i, i) }
        for i in 0u64..200u64 { _ = d.remove(1000000 +% round *% 200 +% i) }
    }
    for i in 0u64..5000u64 { if i % 3 != 0 && (d.get(i *% 7) ?? 999999) != i { wrong += 100 } }
    return d.len().to(i64) * 1000 + wrong
}
"#;

// builds `source` to a native program and runs it: the exit status is what `main` returned
fn native(dir: &std::path::Path, lib: &str, source: &str) -> Option<i32> {
    let file = dir.join("native.dk");
    let out = dir.join("native.bin");
    std::fs::write(&file, source).unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--release", "-o"])
        .arg(&out)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    Command::new(&out).status().unwrap().code()
}

#[test]
fn keys_are_found_by_what_they_hold() {
    let dir = std::env::temp_dir().join(format!("dark-hash-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let run = |name: &str, source: &str, mode: &str| {
        let file = dir.join(name);
        std::fs::write(&file, source).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", mode])
            .current_dir(&dir)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
    };
    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let said = run("keys.dk", KEYS, mode);
        assert!(said.trim() == "277" || said.contains("Int(277)"), "{mode}: {said}");
        let said = run("wide.dk", WIDE, mode);
        assert!(said.trim() == "-2" || said.contains("Int(-2)"), "{mode}: {said}");
    }
    for mode in ["--no-jit", "--release"] {
        let said = run("lengths.dk", LENGTHS, mode);
        assert!(said.trim() == "20100000" || said.contains("Int(20100000)"), "{mode}: {said}");
    }
    assert_eq!(native(&dir, lib, LENGTHS), Some(20100000 % 256));
    for mode in ["--no-jit", "--release"] {
        let said = run("churn.dk", CHURN, mode);
        assert!(said.trim() == "3333000" || said.contains("Int(3333000)"), "{mode}: {said}");
    }
    assert_eq!(native(&dir, lib, CHURN), Some(3333000 % 256));
    let said = run("sources.dk", SOURCES, "--no-jit");
    assert_eq!(said.trim(), "231311", "{said}");
    // a member is named by its path, so a misspelled one does not quietly answer `missing`
    let said = run("typo.dk", &SOURCES.replace("memberSource(T, \\PartialEq.eq) == MemberSource.own", "memberSource(T, \\PartialEq.eqq) == MemberSource.own"), "--no-jit");
    assert!(said.contains("error"), "{said}");
    // neither a float nor a type whose `==` is its own has a hash to derive
    for (name, source) in [
        ("float.dk", "main :: fn() { d := Dict(f64, i64).new() }\n"),
        (
            "own.dk",
            "Id :: struct { n: u64 }\nextend Id: PartialEq, Eq { eq :: fn(in self, other: in Self) -> bool = self.n % 10 == other.n % 10 }\nmain :: fn() { d := Dict(Id, i64).new() }\n",
        ),
    ] {
        let said = run(name, source, "--no-jit");
        assert!(said.contains("E276"), "{name}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
