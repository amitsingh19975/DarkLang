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

/// Builds a binary and runs it: `--run` does not make every ownership check a build does.
fn build(name: &str, source: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-generic-own-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (file, bin) = (dir.join("main.dk"), dir.join("main"));
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let built = Command::new(env!("CARGO_BIN_EXE_dark")).arg("build").arg(&file).arg("-o").arg(&bin).env("DARK_LIB_DIR", lib).env("DARK_NO_CACHE", "1").output().unwrap();
    let mut out = String::from_utf8_lossy(&built.stdout).into_owned() + &String::from_utf8_lossy(&built.stderr);
    if built.status.success() {
        let ran = Command::new(&bin).output().unwrap();
        out = String::from_utf8_lossy(&ran.stdout).into_owned() + &String::from_utf8_lossy(&ran.stderr);
    }
    std::fs::remove_dir_all(&dir).ok();
    out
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

/// Views taken out of a container or a channel and put back, adapters over containers that can't be copied, and a
/// read-only value that is copied handed to `move self`.
const TAKEN: &str = r#"use std.io.{ println }
use std.collections.{ Vec, Deque, Dict }
use std.sync.channel.{ unbounded }

count :: fn(o: Option(str)) -> str = o.unwrapOr("-")

mk :: fn() -> Vec(i64) {
    v := Vec(i64).new()
    v.push(1)
    v.push(2)
    return v
}

noise :: fn() -> i64 {
    a: []i64 = [7, 7, 7, 7, 7, 7, 7, 7]
    t: i64 = 0
    for x in a { t += x }
    return t
}

C :: struct: ~Copy { n: i64 }
extend C: Iterator {
    Item :: i64
    next :: fn(inout self) -> Option(i64) {
        if self.n >= 43 { return .none }
        self.n += 1
        return .some(self.n)
    }
}

main :: fn() {
    s: []u8 = [1, 2]
    q := Deque([]u8).new()
    q.pushBack(s)
    q.pushBack(s)
    if q.popFront() is .some(x) { q.pushBack(move x) }
    d := Dict(i64, []u8).new()
    _ := d.insert(1, s)
    if d.removeEntry(1) is .some(e) { _ := d.insert(2, e.1) }
    c := unbounded([]u8)
    _ := c.tx.send(s)
    if c.rx.recv() is .ok(x) { println(f"{q.len()} {d.len()} {x.len()}") }
    v := mk()
    for x in v.rev() { println(f"{x}") }
    for x in v.take(1) { println(f"{x}") }
    for p in v.enumerate() { println(f"{p.1}") }
    o: Option(Vec(i64)) = .some(mk())
    for x in o.iter() { println(f"{x.len()}") }
    k := C.{ n = 40 }
    t := k.take(2)
    println(f"{noise()}")
    for x in t { println(f"{x}") }
    println(count(.none))
}
"#;

const HELD: &str = r#"use std.io.{ println }
use std.collections.{ Vec }
main :: fn() {
    v := Vec(i64).new()
    v.push(1)
    r := v.rev()
    v.push(2)
    for x in r { println(f"{x}") }
}
"#;

const ESCAPE_UNWRAPPED: &str = r#"use std.collections.{ Vec }
bad :: fn() -> []u8 {
    v := Vec(u8).new()
    v.push(1)
    o: Option([]u8) = .some(v.asSlice())
    e: []u8 = []
    return o.unwrapOr(e)
}
main :: fn() {
    _ := bad()
}
"#;

#[test]
fn what_is_taken_out_of_a_container_can_be_put_back() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run("taken", TAKEN, mode);
        assert!(said.replace('\n', " ").starts_with("2 1 2 2 1 1 1 2 2 56 41 42 - "), "{mode}:\n{said}");
    }
}

#[test]
fn an_adapter_over_a_container_borrows_it() {
    let said = run("held", HELD, "--no-jit");
    assert!(said.contains("E176"), "{said}");
    let said = run("unwrapped", ESCAPE_UNWRAPPED, "--no-jit");
    assert!(said.contains("E176") || said.contains("E181"), "{said}");
}

/// A struct with a view in it, passed by address only because it is large: what a result takes from it is the view,
/// not the local it was passed from.
const BY_ADDRESS: &str = r#"use std.io.{ println }
S :: struct { name: str, n: i64 }
Node :: struct { style: S }
F :: struct { last: Node }
extend F { push :: fn(inout self, n: move Node) { self.last = n } }
mk :: fn(style: S) -> Node = .{ style = style }
big :: struct { name: str, a: i64, b: i64, c: i64 }
N2 :: struct { style: big }
G :: struct { last: N2 }
extend G { push :: fn(inout self, n: move N2) { self.last = n } }
mk2 :: fn(style: big) -> N2 = .{ style = style }
add :: fn(inout f: G) {
    st := big.{ name = "x", a = 1, b = 2, c = 3 }
    f.push(mk2(st))
}
main :: fn() {
    g := G.{ last = .{ style = .{ name = "", a = 0, b = 0, c = 0 } } }
    add(inout g)
    println(f"{g.last.style.name}{g.last.style.c}")
}
"#;

/// The same, where the view is of a local array.
const BY_ADDRESS_ESCAPES: &str = r#"use std.io.{ println }
Big :: struct { bytes: []u8, a: i64, b: i64, c: i64 }
N :: struct { style: Big }
G :: struct { last: N }
extend G { push :: fn(inout self, n: move N) { self.last = n } }
mk :: fn(style: Big) -> N = .{ style = style }
fill :: fn(inout f: G) {
    local: [3]u8 = [97, 98, 99]
    view: []u8 = local
    st := Big.{ bytes = view, a = 1, b = 2, c = 3 }
    f.push(mk(st))
}
main :: fn() {
    e: []u8 = []
    g := G.{ last = .{ style = .{ bytes = e, a = 0, b = 0, c = 0 } } }
    fill(inout g)
    println(f"{g.last.style.bytes.len()}")
}
"#;

/// A closure holding a local, given to an `inout` method of a value made with the same allocator.
const SAME_ALLOCATOR: &str = r#"use std.io.{ println }
use std.core.assert.{ assert }
use std.core.atomic.{ Atomic, Ordering }
use std.sync.arc.{ Arc }
use std.ui.runtime.{ UiHarness }
use std.ui.state.{ AppLifecycleEvent }
use std.ui.theme.{ Theme }
use std.ui.lifecycle.{ onMount, onUnmount, onChange, onAppLifecycle }
main :: fn() {
    harness := UiHarness.new(80u32, 60u32, Theme.dark())
    mounted := Arc(Atomic(i64)).new(Atomic(i64).new(0i64))
    harness.step { onMount { _ = mounted.*.fetchAdd(1i64, .acqRel) } }
    println("ok")
}
"#;

#[test]
fn a_copied_value_passed_by_address_lends_only_what_it_holds() {
    let said = run("by-address", BY_ADDRESS, "--no-jit");
    assert!(said.starts_with("x3\n"), "{said}");
    let said = run("by-address-escapes", BY_ADDRESS_ESCAPES, "--no-jit");
    assert!(said.contains("E181"), "{said}");
}

#[test]
fn two_values_from_one_allocator_are_not_one_passed_twice() {
    let said = run("same-allocator", SAME_ALLOCATOR, "--jit-eager");
    assert!(said.starts_with("ok\n"), "{said}");
}

#[test]
fn a_writing_method_on_a_field_of_an_indexed_element_takes_the_element_inout() {
    let source = r#"use std.io.{ println }
use std.collections.{ Vec }

Counter :: struct { n: usize }
extend Counter { bump :: fn(inout self) { self.n += 1usize } }
Node :: struct { count: Counter, children: Vec(usize) }
Doc :: struct { nodes: Vec(Node) }

add :: fn(doc: inout Doc) {
    doc.nodes[0usize].children.push(1usize)
    doc.nodes[0usize].count.bump()
}

main :: fn() {
    d := Doc.{ nodes = Vec(Node).new() }
    d.nodes.push(Node.{ count = Counter.{ n = 0usize }, children = Vec(usize).new() })
    add(&d)
    println(f"{d.nodes[0usize].children.len()} {d.nodes[0usize].count.n}")
}
"#;
    let out = build("elem-inout", source);
    assert!(out.contains("1 1"), "{out}");
}

#[test]
fn a_new_value_from_the_context_allocator_can_be_stored_through_a_state_handle() {
    let source = r#"use std.io.{ println }
use std.collections.{ Vec }
use std.string.{ String }
use std.ui.{ useStateWith }

Doc :: struct { v: Vec(String) }

read :: fn(json: str) -> Doc {
    errors := Vec(String).new()
    d := Doc.{ v = Vec(String).new() }
    d.v.push(String.from(json))
    if errors.len() > 0usize { return Doc.{ v = errors } }
    return d
}

// state needs a UI frame to run: this only has to be accepted
replace :: fn() {
    doc := useStateWith { read("first") }
    doc.set(read("second"))
}

main :: fn() {
    d := read("checked")
    if d.v.len() == 0usize { replace() }
    println(d.v[0usize].view())
}
"#;
    let out = build("state-set", source);
    assert!(out.contains("checked"), "{out}");
}

/// A generic body is shared by types that drop: its `gen.drop` calls the instance's own drop, once per value, and is
/// nothing for a type with no drop. `pick` drops whichever value it does not return, and `pass` hands the drop on.
#[test]
fn a_shared_generic_body_drops_what_its_instance_has_to() {
    let source = r#"use std.io.{ println }

Noisy :: struct { id: i64 }
extend Noisy {
    @drop
    bye :: fn(move self) { println(f"drop {self.id}") }
}

eat :: fn($T: type, x: move T) {}
// a `Copy` value is copied: there is nothing to move or to drop
twice :: fn($T: type, x: move T) -> (T, T) where Copy(T) { return (x, x) }
pick :: fn($T: type, c: bool, a: move T, b: move T) -> T {
    if c { return a }
    return b
}
pass :: fn($T: type, x: move T) { eat(T, x) }

main :: fn() {
    eat(Noisy, Noisy.{ id = 1 })
    n := pick(Noisy, true, Noisy.{ id = 2 }, Noisy.{ id = 3 })
    println(f"picked {n.id}")
    pass(Noisy, Noisy.{ id = 4 })
    eat(i64, 5)
    pass(i64, 6)
    p := twice(i64, 7)
    println(f"{p.0} {p.1}")
    println("end")
}
"#;
    let expected = "drop 1\ndrop 3\npicked 2\ndrop 2\ndrop 4\n7 7\nend\n";
    for mode in ["--no-jit", "--jit-eager"] {
        let out = run("shared-drop", source, mode);
        assert!(out.starts_with(expected), "{mode}: {out}");
    }
    let out = build("shared-drop", source);
    assert!(out.starts_with(expected), "build: {out}");
}
