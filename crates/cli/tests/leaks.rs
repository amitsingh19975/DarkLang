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

// new values that are only read where they are made, and what must not be taken for one
const TEMPORARIES: &str = r#"use std.box.{ Box }
use std.io.{ println }

mk :: fn(x: i64) -> Box(i64) = Box.new(x)
peek :: fn(b: Box(i64)) -> i64 = b.*
both :: fn(a: Box(i64), b: Box(i64)) -> i64 = a.* + b.*
take :: fn(b: move Box(i64)) -> i64 = b.*
touch :: fn(b: Box(i64)) {}
W :: struct { b: Box(i64), n: i64 }
w :: fn(n: i64) -> W = .{ b = Box.new(n), n = n }
first :: fn(x: in W) -> in Box(i64) = x.b
extend W {
    sum :: fn(self) -> i64 = self.b.* + self.n
}
// each notes that it ran: a temporary is made where it is written
made :: fn(log: inout i64) -> Box(i64) {
    log = log * 10 + 2
    return Box.new(1)
}
number :: fn(log: inout i64) -> i64 {
    log = log * 10 + 1
    return 0
}
pair :: fn(a: i64, b: Box(i64)) -> i64 = a + b.*
borrowed :: fn(r: Option(Box(i64))) -> i64 = (match r { .some(v) => v, .none => return 0 }).* + peek(r ?? return 0)

main :: fn() -> i64 {
    read := mk(1).* + peek(mk(2)) + both(mk(3), mk(4)) + peek(mk(peek(mk(5)))) + take(mk(6))
    parts := w(1).b.* + w(2).sum() + first(w(3)).* + (if read > 0 { mk(4) } else { mk(5) }).*
    looped: i64 = 0
    for i in 0..3 {
        touch(mk(1))
        looped += peek(mk(1))
    }
    n: i64 = 0
    while peek(mk(n)) < 3 { n += 1 }
    x := w(5)
    // parts of what is still owned are left alone
    kept := first(x).* + peek(first(x)) + peek(x.b) + x.b.*
    o: Option(Box(i64)) = .some(mk(5))
    log: i64 = 0
    ordered := pair(number(&log), made(&log))
    println(f"{read} {parts} {looped} {n} {kept} {borrowed(o) + borrowed(o)} {log} {ordered} {mk(7).*}")
    return 0
}
"#;

#[test]
fn a_value_read_where_it_is_made_is_freed() {
    let dir = std::env::temp_dir().join(format!("dark-temporaries-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("temporaries.dk");
    std::fs::write(&file, TEMPORARIES).unwrap();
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
        assert!(out.status.success() && said.starts_with("21 12 3 3 20 20 12 1 7\n"), "{mode}: {} {said} {errors}", out.status);
    }
    std::fs::remove_dir_all(&dir).ok();
}

// what `memset` writes in native code counts as written, and what it writes past the end is refused, as in the VM
#[test]
fn checked_native_code_sees_what_memset_writes() {
    let dir = std::env::temp_dir().join(format!("dark-check-memset-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let run = |written: usize, mode: &str| {
        let file = dir.join("memset.dk");
        let source = format!(
            "use std.core.mem.{{ writeBytes }}\nmain :: fn() -> i64 {{\n    v := Vec(u8).withCapacity(16)\n    n: usize = {written}\n    unsafe {{ writeBytes(v.asPtr(), 7u8, n) }}\n    s := unsafe {{ Slice(u8).fromRaw(v.asPtr(), 16) }}\n    t: i64 = 0\n    for i in 0usize..16usize {{ t += unsafe {{ s.getUnchecked(i) }}.to(i64) }}\n    d := Dict(u64, u64).new()\n    _ = d.insert(1, 2)\n    return t\n}}\n"
        );
        std::fs::write(&file, source).unwrap();
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", "--check-memory", mode])
            .current_dir(&dir)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
    };
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run(16, mode);
        assert!(said.contains("112") && !said.contains("uninitialized"), "{mode}: {said}");
        let said = run(8, mode);
        assert!(said.contains("read of uninitialized memory: byte 8"), "{mode}: {said}");
        let said = run(40, mode);
        // (the VM stops at the first byte past it, native code is asked about all of them at once; a long line is cut)
        assert!(said.contains("write of") && said.contains("the end of the 16-byte"), "{mode}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

// Regression tests for DynCall, IndirectCall, inout/indexed overwrite drops, and out-struct init.
const DYN_AND_OVERWRITE: &str = r#"use std.box.{ Box }
use std.core.dyn.{ Dyn }
use std.io.{ println }

Worker :: trait {
    tag :: fn(self) -> i64
    pushAndCount :: fn(self, dst: inout Vec(i64), count: inout i64)
    consume :: fn(self, b: move Box(i64)) -> i64
}

extend $W where Worker(W) {
    tag :: fn(self) -> i64 = -1
}

Adder :: struct { delta: i64 }

extend Adder: Worker {
    tag :: fn(self) -> i64 = self.delta
    pushAndCount :: fn(self, dst: inout Vec(i64), count: inout i64) {
        dst.push(self.delta)
        count += self.delta
    }
    consume :: fn(self, b: move Box(i64)) -> i64 = self.delta + b.*
}

mutateViaFn :: fn(dst: inout Vec(i64), count: inout i64) {
    dst.push(10)
    count += 10
}

replaceInout :: fn(b: inout Box(i64), v: i64) {
    b = Box.new(v)
}

Pair :: struct { first: Box(i64), second: Box(i64) }

initOutPair :: fn(p: out Pair) {
    p = Pair.{ first = Box.new(3i64), second = Box.new(4i64) }
}

main :: fn() -> i64 {
    // 1. Dyn(Worker): blanket default must not shadow concrete override; inout struct & scalar + move arg
    a := Adder.{ delta = 5 }
    d: Dyn(Worker) = a
    dst := Vec(i64).new()
    count: i64 = 0
    d.pushAndCount(&dst, &count)
    consumed := d.consume(Box.new(7i64))
    tagVal := d.tag()

    // 2. IndirectCall with inout struct & scalar
    cb: fn(inout Vec(i64), inout i64) = mutateViaFn
    cb(&dst, &count)

    // 3. Whole inout parameter reassignment drops old Box
    bx := Box.new(1i64)
    replaceInout(&bx, 20)

    // 4. Indexed Vec & fixed array element reassignment drops old Box
    boxes := Vec(Box(i64)).new()
    boxes.push(Box.new(100i64))
    boxes.push(Box.new(200i64))
    boxes[0] = Box.new(30i64)

    arr: [2]Box(i64) = [Box.new(11i64), Box.new(22i64)]
    arr[1] = Box.new(40i64)

    // 5. Out-param initialization does not drop uninitialized memory
    pair: Pair = _
    initOutPair(out pair)

    println(f"{tagVal} {dst.len()} {count} {consumed} {bx.*} {boxes[0].*} {arr[1].*} {pair.first.* + pair.second.*}")
    return 0
}
"#;

#[test]
fn dyn_indirect_and_overwrite_drops_have_no_leaks_or_double_frees() {
    let dir = std::env::temp_dir().join(format!("dark-dyn-overwrite-leaks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("dyn_overwrite.dk");
    std::fs::write(&file, DYN_AND_OVERWRITE).unwrap();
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
        assert!(
            out.status.success() && said.starts_with("5 2 15 12 20 30 40 7\n"),
            "{mode}: {} {said} {errors}",
            out.status
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Runs `source` in each mode with the memory checker: it prints `said` and leaks nothing.
fn runs_clean(name: &str, source: &str, said: &str) {
    let dir = std::env::temp_dir().join(format!("dark-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(format!("{name}.dk"));
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", mode, "--check-memory", "--fail-on-leaks"])
            .current_dir(&dir)
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&out.stdout);
        let errors = String::from_utf8_lossy(&out.stderr);
        // (a native build that fails says so and runs the program all the same)
        assert!(out.status.success() && printed.starts_with(said) && !errors.contains("error:") && !errors.contains("native build failed"), "{mode}: {} {printed} {errors}", out.status);
    }
    std::fs::remove_dir_all(&dir).ok();
}

// each turn hands the view one local along, against the order the assignments are written
const HANDED_ALONG: &str = r#"
use std.io.{ println }

main :: fn() {
    owner := String.fromStr("viewed through a long chain")
    empty := ""
    a := empty
    b := empty
    c := empty
    d := empty
    e := empty
    f := empty
    g := empty
    h := empty
    j := empty
    k := empty
    l := empty
    m := empty
    turn := 0
    while turn < 16 {
        a = b
        b = c
        c = d
        d = e
        e = f
        f = g
        g = h
        h = j
        j = k
        k = l
        l = m
        m = owner.view()
        turn += 1
    }
    println(a)
}
"#;

// the string is made and dropped inside the branch whose value is yielded
const YIELDED: &str = r#"
use std.io.{ println }
use std.coro.{ Coroutine }

peek :: fn(s: String) -> i64 = 1

gen :: fn(c: bool) -> Coroutine(i64) {
    yield if c { peek(String.fromStr("made inside the yielded branch")) } else { 0 }
}

main :: fn() {
    for x in gen(true) { println(f"{x}") }
}
"#;

// what is given beside an `inout` parameter may be kept there: it lives until its block ends, however the block ends
const PINNED: &str = r#"
use std.io.{ println }

note :: fn(inout total: isize, s: str) { total += s.len().to(isize) }

count :: fn(inout total: isize) -> isize {
    n := {
        owner := String.fromStr("kept until the block ends")
        note(inout total, owner.view())
        unsafe {
            k := total
            k
        }
    }
    return n
}

main :: fn() {
    total: isize = 0
    println(f"{count(inout total)}")
}
"#;

#[test]
fn an_owner_lives_while_a_long_chain_of_views_of_it_does() {
    runs_clean("chain", HANDED_ALONG, "viewed through a long chain\n");
}

#[test]
fn a_value_made_inside_a_yielded_branch_is_freed() {
    runs_clean("yielded", YIELDED, "1\n");
}

#[test]
fn a_value_kept_to_the_end_of_its_block_is_freed_there() {
    runs_clean("pinned", PINNED, "25\n");
}

// the VM has to move an array whose elements hold a buffer
const MOVED_ARRAY: &str = r#"
use std.io.{ println }

main :: fn() {
    a: [2]String = [String.fromStr("first element"), String.fromStr("second element")]
    b := a
    println(b[0].view())
}
"#;

#[test]
fn an_array_of_strings_is_moved_and_freed_once() {
    runs_clean("moved-array", MOVED_ARRAY, "first element\n");
}

/// `source` is not run: it is refused with `code`.
fn refused(name: &str, source: &str, code: &str) {
    let file = std::env::temp_dir().join(format!("dark-{name}-{}.dk", std::process::id()));
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib, "--run", "main", "--no-jit"]).output().unwrap();
    let errors = String::from_utf8_lossy(&out.stderr) + String::from_utf8_lossy(&out.stdout);
    assert!(errors.contains(code), "{errors}");
    std::fs::remove_file(&file).ok();
}

// `a[0]` is a place a call gives: a view through it is a view of `a`
#[test]
fn an_array_is_not_moved_while_an_element_of_it_is_viewed() {
    let source = MOVED_ARRAY.replace("    b := a\n    println(b[0].view())", "    v := a[0].view()\n    b := a\n    println(v)");
    refused("viewed-array", &source, "E324");
}

// a closure moved into a container keeps what it borrows borrowed
const PUSHED: &str = r#"
use std.io.{ println }
use std.collections.{ Vec }

main :: fn() {
    owner := String.fromStr("closure pushed into a container")
    all := Vec(fn() -> usize).new()
    all.push({ println(owner.view()); owner.len() })
    println(f"{(all[0])()}")
}
"#;

#[test]
fn what_a_closure_in_a_container_borrows_lives_on_and_is_not_moved() {
    runs_clean("pushed-closure", PUSHED, "closure pushed into a container\n31\n");
    let moved = PUSHED.replace("    println(f\"{(all[0])()}\")", "    other := owner\n    println(f\"{(all[0])()} {other.view()}\")");
    refused("pushed-closure-moved", &moved, "E324");
}

// a view captured by value is still a view of what it was of
#[test]
fn a_returned_closure_does_not_capture_a_view_of_a_local() {
    let source = r#"
Holder :: struct { f: fn() -> usize }

make :: fn() -> Holder {
    owner := String.fromStr("a view captured by a move closure")
    v := owner.view()
    return Holder.{ f = move { v.len() } }
}

main :: fn() {
    _ := make()
}
"#;
    refused("captured-view", source, "E330");
}

// an `in` parameter stays the caller's, by whichever way it is kept: it would be freed twice
#[test]
fn a_borrowed_parameter_is_not_kept_through_a_branch_or_a_named_element() {
    for (name, keep) in [
        ("kept-if", "keep :: fn(in s: String) -> String = if s.len() > 0 { s } else { String.fromStr(\"x\") }"),
        ("kept-match", "keep :: fn(in s: String) -> String = match s.len() { 0 => String.fromStr(\"x\"), _ => { s } }"),
        ("kept-named", "keep :: fn(in s: String) -> (value: String) = (value = s)"),
    ] {
        let source = format!("{keep}\n\nmain :: fn() {{\n    a := String.fromStr(\"probe\")\n    _ := keep(a)\n}}\n");
        refused(name, &source, "E324");
    }
}

// a global outlives every function: nothing kept in it may borrow what a function owns
#[test]
fn a_global_or_an_inout_parameter_does_not_keep_what_borrows_a_local() {
    let owner = "owner := String.fromStr(\"probe\")";
    for (name, global, set, code) in [
        ("global-closure", "KEPT: Option(fn() -> usize) = .none", "KEPT = .some({ owner.len() })", "E330"),
        ("global-capture", "KEPT: Option(fn() -> usize) = .none", "v := owner.view()\n    KEPT = .some(move { v.len() })", "E330"),
        ("global-view", "KEPT: str = \"\"", "KEPT = owner.view()", "E324"),
    ] {
        let source = format!("{global}\n\nset :: fn() {{\n    {owner}\n    {set}\n}}\n\nmain :: fn() {{\n    set()\n}}\n");
        refused(name, &source, code);
    }
    let inout = format!("set :: fn(dst: inout str) {{\n    {owner}\n    dst = owner.view()\n}}\n\nmain :: fn() {{\n    s: str = \"\"\n    set(inout s)\n}}\n");
    refused("inout-view", &inout, "E324");
}

// what a function keeps of what it is handed is read from its body
const KEEPS: &str = r#"
use std.io.{ println }
use std.collections.{ Vec }

KEPT: Option(fn() -> usize) = .none

Holder :: struct { f: Option(fn() -> usize) }

keep :: fn(move f: fn() -> usize) { KEPT = .some(f) }
relay :: fn(move f: fn() -> usize) { keep(f) }
run :: fn(move f: fn() -> usize) -> usize = f()
put :: fn(move f: fn() -> usize, inout slot: Option(fn() -> usize)) { slot = .some(f) }
wrap :: fn(move f: fn() -> usize) -> Holder { return Holder.{ f = .some(f) } }
same :: fn(move f: fn() -> usize) -> Option(fn() -> usize) { return Option(fn() -> usize).some(f) }

main :: fn() {
    held: Option(fn() -> usize) = .none
    h := Holder.{ f = .none }
    all := Vec(fn() -> usize).new()
    {
        owner := String.fromStr("owned by a block that ends before what was kept is used")
        println(f"{run({ owner.len() })}")
        other := String.fromStr("taken by the closure that is kept")
        keep(move { other.len() })
        HERE
    }
    if held is .some(f) { println(f"{f()}") }
    if h.f is .some(f) { println(f"{f()}") }
    for f in all { println(f"{f()}") }
}
"#;

#[test]
fn what_runs_a_closure_and_returns_takes_one_that_borrows() {
    runs_clean("keeps-nothing", &KEEPS.replace("HERE", ""), "55\n");
}

#[test]
fn a_closure_that_borrows_is_not_handed_to_what_keeps_it() {
    for (name, call, code) in [
        ("kept-global", "keep({ owner.len() })", "E389"),
        ("kept-global-twice", "relay({ owner.len() })", "E389"),
        ("kept-global-indirect", "k := keep\n        k({ owner.len() })", "E389"),
        ("kept-global-result", "KEPT = same({ owner.len() })", "E389"),
        ("kept-inout", "put({ owner.len() }, &held)", "E176"),
        ("kept-result", "h = wrap({ owner.len() })", "E176"),
        ("kept-container", "all.push({ owner.len() })", "E176"),
    ] {
        refused(name, &KEEPS.replace("HERE", call), code);
    }
}

// through a trait object the closure is handed over in a slot
#[test]
fn a_trait_object_that_keeps_a_closure_is_not_handed_one_that_borrows() {
    refused(
        "kept-dyn",
        r#"
use std.core.dyn.{ Dyn }

KEPT: Option(fn() -> usize) = .none

Sink :: trait { take :: fn(self, f: move fn() -> usize) }
Global :: struct { n: i64 }
extend Global: Sink {
    take :: fn(self, f: move fn() -> usize) { KEPT = .some(f) }
}

main :: fn() {
    g := Global.{ n = 1 }
    d: Dyn(Sink) = g
    owner := String.fromStr("handed to a method called through a trait object")
    d.take({ owner.len() })
}
"#,
        "E389",
    );
}

// a `str` can't point into a value that stores no bytes: what it hands back is a view of what it views
const NAMES: &str = r#"
use std.io.{ println }
use std.xml.{ Reader }

main :: fn() {
    input := String.fromStr("<a><b/><c/></a>")
    r := Reader.new(input.view())
    names := Vec(str).new()
    for {
        if r.next() is .ok(e) {
            match e {
                .start(n) => names.push(n),
                .eof => break,
                _ => {},
            }
        } else {
            break
        }
    }
    for n in names { println(n) }
}
"#;

#[test]
fn names_a_parser_hands_back_outlive_its_next_step() {
    runs_clean("parser-names", NAMES, "a\nb\nc\n");
    let grown = NAMES.replace("    for n in names", "    input.push(\"<d/>\")\n    for n in names");
    refused("parser-names-grown", &grown, "E324");
}

#[test]
fn a_view_of_what_a_value_stores_ends_when_it_changes() {
    refused(
        "stored-view",
        r#"
use std.io.{ println }

Own :: struct { many: Vec(String) }
extend Own {
    first :: fn(inout self) -> str = self.many[0usize].view()
    clear :: fn(inout self) { self.many.clear() }
}

main :: fn() {
    o := Own.{ many = Vec(String).new() }
    o.many.push(String.fromStr("abc"))
    n := o.first()
    o.clear()
    println(n)
}
"#,
        "E324",
    );
}

// a view out of a global is refused only to what can reach the global by name: a function value or a trait object it can't
const OUT_OF_A_GLOBAL: &str = r#"
use std.io.{ println }

SEEN: Option(str) = .none
change :: fn(n: i64) { SEEN = .some("y") }

show :: fn(s: str, then: fn(i64)) {
    println(s)
    then(1i64)
    println(s)
}

quiet :: fn(n: i64) {}

main :: fn() {
    SEEN = .some("x")
    if SEEN is .some(s) { println(s) }
    if SEEN is .some(s) { show(s, quiet) }
    change(0i64)
}
"#;

#[test]
fn a_view_out_of_a_global_reaches_what_cannot_write_it() {
    runs_clean("global-view", OUT_OF_A_GLOBAL, "x\nx\nx\n");
    let writes = OUT_OF_A_GLOBAL.replace("show(s, quiet)", "show(s, change)");
    refused("global-view-written", &writes, "E378");
}

/// An f-string holds a view of what it shows while it is built, and the string built holds nothing of it: copying the bytes a
/// closure reads is not keeping the closure.
#[test]
fn a_string_built_from_a_local_outlives_it() {
    runs_clean(
        "interpolated",
        r#"use std.io.{ println }

wrap :: fn(s: str) -> String {
    local := String.from(s)
    return f"a {local.view()}"
}

main :: fn() {
    all := Vec(String).new()
    for i in 0..3 {
        local := String.from("x")
        line := f"{local.view()}{i}"
        all.push(line)
    }
    shown := wrap("b")
    println(f"{shown.view()} {all.len()}")
}
"#,
        "a b 3",
    );
}
