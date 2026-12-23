//! Std generics used with what can't be copied, and with views: each of these was refused inside the library.

use std::process::Command;

fn run(name: &str, source: &str, mode: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-generic-own-{name}{mode}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib, "--run", "main", mode]).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const OWNED: &str = r#"use std.io.{ println }
mem :: use std.core.mem
use std.collections.{ Vec }

mk :: fn(n: u8) -> Vec(u8) {
    v := Vec(u8).new()
    for i in 0..n { v.push(i) }
    return v
}

main :: fn() {
    a := mk(1)
    b := mk(2)
    mem.swap(inout a, inout b)
    println(f"{a.len()} {b.len()}")
    old := mem.replace(inout a, move b)
    println(f"{old.len()} {a.len()}")
    o: Option(Vec(u8)) = .some(mk(3))
    d := mk(4)
    v := o.unwrapOr(move d)
    println(f"{v.len()}")
    x := 1
    y: i32 = 5
    z: i32 = 2
    mem.swap(inout y, inout z)
    p := mem.replace(inout z, x.to(i32, .wrap))
    println(f"{p} {y} {z}")
}
"#;

const VIEWS: &str = r#"use std.io.{ println }
use std.collections.{ Vec, Deque }
use std.box.{ Box }
use std.sync.rc.{ Rc }

show :: fn(q: in Deque(usize)) {
    i: usize = 0
    while i < q.len() {
        println(f"{q[i]}")
        i += 1
    }
}

main :: fn() {
    s: []u8 = [1, 2]
    v := Vec([]u8).new()
    v.push(s)
    v.insert(0, s)
    v[0] = s
    v.resize(3, s)
    q := Deque([]u8).new()
    q.pushBack(s)
    q.pushFront(s)
    q[0] = s
    _ := Box([]u8).new(s)
    _ := Rc([]u8).new(s)
    println(f"{v.len()} {q.len()}")
    r := Deque(usize).new()
    for i in 0..6usize { r.pushBack(i) }
    r.popFront()
    r.pushBack(6)
    r.rotateLeft(2)
    show(r)
    r.rotateRight(5)
    show(r)
    a: []i32 = [1, 2]
    b: []i32 = [3, 4]
    for x in a.chain(b) { println(f"{x}") }
    for t in a.zip(b) { println(f"{t.0}{t.1}") }
}
"#;

const ESCAPE: &str = r#"use std.collections.{ Vec }
fill :: fn(inout v: Vec([]u8)) {
    local: [3]u8 = [1, 2, 3]
    t: []u8 = local
    v.push(move t)
}
main :: fn() {
    v := Vec([]u8).new()
    fill(inout v)
}
"#;

/// Views through `mem.swap` and `mem.replace`, and through a function of the program's own that keeps a moved view and
/// hands the old one back from inside `#if`.
const SWAPPED: &str = r#"use std.io.{ println }
mem :: use std.core.mem

keep :: fn(inout dst: $T, src: move T) -> T {
    #if T.Info.flags.copy {
        old := dst
        dst = src
        return old
    } else {
        return dst
    }
}

main :: fn() {
    s: []u8 = [1, 2]
    t: []u8 = [3]
    a := s
    b := t
    mem.swap(inout a, inout b)
    println(f"{a.len()} {b.len()}")
    old := mem.replace(inout a, t)
    println(f"{old.len()} {a.len()}")
    back := keep(inout b, t)
    println(f"{back.len()} {b.len()}")
}
"#;

const ESCAPE_KEPT: &str = r#"mem :: use std.core.mem
fill :: fn(inout a: []u8) {
    local: [3]u8 = [1, 2, 3]
    t: []u8 = local
    _ := mem.replace(inout a, move t)
}
main :: fn() {
    s: []u8 = [1, 2]
    a := s
    fill(inout a)
}
"#;

#[test]
fn views_are_swapped_and_replaced() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run("swapped", SWAPPED, mode);
        assert!(said.starts_with("1 2\n1 1\n2 1\n"), "{mode}:\n{said}");
    }
    let said = run("escape-kept", ESCAPE_KEPT, "--no-jit");
    assert!(said.contains("E181"), "{said}");
}

#[test]
fn std_generics_take_values_that_cannot_be_copied() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run("owned", OWNED, mode);
        assert!(said.starts_with("2 1\n2 1\n3\n5 2 1\n"), "{mode}:\n{said}");
    }
}

#[test]
fn containers_and_adapters_hold_views() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run("views", VIEWS, mode);
        let lines: Vec<&str> = said.lines().collect();
        assert!(lines.join(" ").starts_with("3 2 3 4 5 6 1 2 4 5 6 1 2 3 1 2 3 4 13 24 "), "{mode}:\n{said}");
    }
}

#[test]
fn a_container_still_cannot_keep_a_view_of_a_local() {
    let said = run("escape", ESCAPE, "--no-jit");
    assert!(said.contains("E181"), "{said}");
}
