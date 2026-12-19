//! A thread is handed the context, so what the context's allocators are is followed from where they are assigned to the call that
//! starts it (`regions.md`, section 7.0). Each is shareable, in a local, or cannot be told, and nothing is checked while running.

use std::process::Command;

fn dark(source: &str) -> String {
    dark_with(source, &[])
}

fn dark_with(source: &str, extra: &[&str]) -> String {
    let dir = {
        static RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!("dark-context-tree-{}-{run}", std::process::id()))
    };
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
        .args(extra)
        .current_dir(&dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}


const PROGRAM: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator, HeapAllocator, Align, heap }
use std.core.loc.{ Loc }
use std.core.option.{ Option }
use std.arena.{ Arena }
use std.context.{ context }
use std.allocator.{ TempAllocator }
use std.io.{ println }
thread :: use std.thread

Holder :: struct { a: Dyn(Allocator) }

// `Send` and `Sync`, and of some size: where it lives matters
Counted :: struct { h: HeapAllocator, n: i64 }
extend Counted: Allocator {
    alloc :: fn(inout self, size: usize, align: Align, at: Loc = #loc) -> move Option([]u8) = self.h.alloc(size, align, at)
    resize :: fn(inout self, buf: move []u8, newSize: usize, align: Align, at: Loc = #loc) -> move ([]u8, bool) =
        self.h.resize(move buf, newSize, align, at)
    free :: fn(inout self, buf: move []u8, align: Align) { self.h.free(move buf, align) }
}

helper :: fn() {
    g := thread.spawn {
        _ = (context.allocator, context.tempAllocator)
        1i64
    }
    println(f\"{g.join()}\")
}
outer :: fn() { helper() }
under :: fn(a: Dyn(Allocator)) {
    context.allocator = a
    helper()
}
safe :: fn() {
    context.allocator = heap.asDyn(Allocator)
    helper()
}
again :: fn(n: i64) {
    if n > 0i64 { again(n - 1i64) } else { helper() }
}
held :: fn(h: Holder) {
    context.allocator = h.a
    helper()
}
promised :: fn(h: Holder) {
    context.allocator = unsafe { h.a.assumeShareable() }
    helper()
}

main :: fn() -> i32 {
    arena := Arena.new()
    counted := Counted.{ h = heap, n = 0 }
    n := 3i64
%BODY%
    return 0
}
";

const ARENA: &str = "context.allocator = arena.asDyn(Allocator)";

/// A fact is carried however long the way: `c0` calls `c1` and so on to `helper`.
#[test]
fn a_thread_far_down_the_calls_is_refused() {
    let mut chain: String = (0..40).map(|i| format!("c{i} :: fn() {{ c{}() }}\n", i + 1)).collect();
    chain.push_str("c40 :: fn() { helper() }\nmain :: fn");
    let source = PROGRAM.replace("main :: fn", &chain).replace("%BODY%", &format!("    {ARENA}\n    c0()"));
    let out = dark(&source);
    assert!(out.contains("E366"), "{out}");
}

/// Runs `main` with each body, all at once, and hands each output to `check`.
fn each(bodies: &[String], check: impl Fn(&str, &str) + Sync) {
    std::thread::scope(|scope| {
        for body in bodies {
            let check = &check;
            scope.spawn(move || check(body, &dark(&PROGRAM.replace("%BODY%", body))));
        }
    });
}

#[test]
fn a_thread_is_not_started_with_a_context_allocator_it_cannot_share() {
    let refused = [
        format!("    {ARENA}\n    helper()"),
        format!("    {ARENA}\n    outer()"),
        format!("    {ARENA}\n    again(n)"),
        format!("    {ARENA}\n    if n > 1i64 {{\n        context.tempAllocator = context.tempAllocator\n        helper()\n    }}"),
        // the handle is a parameter of the function that assigns it
        "    under(arena.asDyn(Allocator))".to_owned(),
        // the thread keeps the caller's scratch allocator too
        "    context.tempAllocator = arena.asDyn(TempAllocator)\n    helper()".to_owned(),
        format!("    {ARENA}\n    g := thread.spawn {{ _ = context.allocator\n        1i64 }}\n    println(f\"{{g.join()}}\")"),
        format!("    {ARENA}\n    thread.scope(fn(s) {{\n        s.spawn(fn() {{ _ = context.allocator }})\n    }})"),
    ];
    each(&refused, |body, out| assert!(out.contains("E366") && out.contains("Send"), "{body}: {out}"));
}

#[test]
fn a_context_that_can_be_shared_starts_the_thread() {
    let accepted = [
        "    helper()".to_owned(),
        "    context.allocator = heap.asDyn(Allocator)\n    helper()".to_owned(),
        "    context.tempAllocator = heap.asDyn(TempAllocator)\n    helper()".to_owned(),
        format!("    {ARENA}\n    safe()"),
        format!("    {ARENA}\n    context.allocator = heap.asDyn(Allocator)\n    helper()"),
        format!("    if n > 1i64 {{\n        {ARENA}\n    }}\n    outer()"),
        "    under(heap.asDyn(Allocator))".to_owned(),
        // assigned after the thread was started: it was not handed that one
        format!("    context.allocator = heap.asDyn(Allocator)\n    helper()\n    {ARENA}"),
        // the author's word
        "    promised(Holder.{ a = arena.asDyn(Allocator) })".to_owned(),
    ];
    each(&accepted, |body, out| assert!(out.starts_with("1\n"), "{body}: {out}"));
}

#[test]
fn a_handle_that_cannot_be_followed_is_refused() {
    let out = dark(&PROGRAM.replace("%BODY%", "    held(Holder.{ a = heap.asDyn(Allocator) })"));
    assert!(out.contains("E366") && out.contains("cannot be told") && out.contains("assumeShareable"), "{out}");
}

#[test]
fn an_allocator_in_a_local_goes_only_to_a_thread_that_is_joined_in_its_scope() {
    let local = "context.allocator = counted.asDyn(Allocator)";
    let free = dark(&PROGRAM.replace("%BODY%", &format!("    {local}\n    helper()")));
    assert!(free.contains("E366") && free.contains("local, and the thread"), "{free}");
    let body = format!("    {local}\n    thread.scope(fn(s) {{\n        s.spawn(fn() {{ _ = context.allocator }})\n    }})\n    println(f\"joined\")");
    let scoped = dark(&PROGRAM.replace("%BODY%", &body));
    assert!(scoped.starts_with("joined\n"), "{scoped}");
}

/// A thread that uses neither of its caller's allocators asks nothing of them; `println` of a formatted string does.
#[test]
fn a_thread_that_does_not_allocate_takes_any_context() {
    let source = |set: &str, body: &str| {
        PROGRAM
            .replace("thread.spawn {\n        _ = (context.allocator, context.tempAllocator)\n        1i64\n    }", &format!("thread.spawn {{ {body} }}"))
            .replace("%BODY%", &format!("    {set}\n    helper()"))
    };
    let scratch = "context.tempAllocator = arena.asDyn(TempAllocator)";
    for set in [ARENA, scratch] {
        let pure = dark(&source(set, "40i64 + 2i64"));
        assert!(pure.starts_with("42\n"), "{set}: {pure}");
    }
    let formats = dark(&source(scratch, "println(f\"hi {1i64}\")\n        1i64"));
    assert!(formats.contains("E366"), "{formats}");
}

const USER_DATA: &str = r#"use std.core.base
use std.core.ops
use std.any.{ AnyView }
use std.context.{ context }
use std.io.{ println }
thread :: use std.thread

Id :: struct { n: i64 }
Raw :: struct: ~Send { n: i64 }

read :: fn() -> i64 = context.user.require(Id).n
peek :: fn() {
    thread.scope(fn(s) {
        s.spawn(fn() { if context.user.find(Raw) is .some(r) { println(f"raw {r.n}") } })
    })
}

main :: fn() -> i32 {
    id := Id.{ n = 7i64 }
    raw := Raw.{ n = 9i64 }
    n := 3i64
%BODY%
    return 0
}
"#;

const WITH_ID: &str = "    a := context.user\n    context.user = a.with(AnyView.of(id))\n";
const WITH_RAW: &str = "    b := context.user\n    context.user = b.with(AnyView.of(raw))\n";

fn scoped(body: &str) -> String {
    format!("    thread.scope(fn(s) {{\n        s.spawn(fn() {{ {body} }})\n    }})\n")
}

fn user_data(cases: &[(String, &str)]) {
    std::thread::scope(|scope| {
        for (body, said) in cases {
            scope.spawn(move || {
                let out = dark(&USER_DATA.replace("%BODY%", body));
                assert!(out.contains(said), "{body}: {out}");
            });
        }
    });
}

#[test]
fn a_thread_does_not_search_for_user_data_it_may_not_be_given() {
    let found = "if context.user.find(Raw) is .some(r) { println(f\"{r.n}\") }";
    user_data(&[
        (format!("{WITH_RAW}{}", scoped(found)), "E366"),
        (format!("{WITH_RAW}    peek()"), "E366"),
        // the spawning function is called through a value
        (format!("{WITH_RAW}    f := peek\n    f()"), "E366"),
        // a scoped thread's own scoped thread is handed the same chain
        (format!("{WITH_RAW}{}", scoped(&format!("println(f\"x\")\n            thread.scope(fn(t) {{ t.spawn(fn() {{ {found} }}) }})"))), "E366"),
        // `Id` is `Send + Sync`; `Raw` is searched for where it was added; nothing added it; the thread may outlive the chain
        (format!("{WITH_ID}{WITH_RAW}{}", scoped("if context.user.find(Id) is .some(r) { println(f\"{r.n}\") }")), "7\n"),
        (format!("{WITH_RAW}    {found}"), "9\n"),
        (format!("{WITH_ID}    peek()\n    println(f\"done\")"), "done\n"),
        (format!("{WITH_RAW}    h := thread.spawn(fn() {{ {found} }})\n    h.join()\n    println(f\"done\")"), "done\n"),
    ]);
}

#[test]
fn a_required_value_is_there_on_every_path() {
    let read = "    println(f\"{read()}\")";
    user_data(&[
        (format!("{WITH_ID}{read}"), "7\n"),
        (format!("{WITH_ID}{}", scoped("println(f\"{context.user.require(Id).n}\")")), "7\n"),
        (read.to_owned(), "E368"),
        (format!("    if n > 1i64 {{\n{WITH_ID}    println(f\"in\")\n    }}\n{read}"), "E368"),
        (scoped("println(f\"{context.user.require(Id).n}\")"), "E368"),
    ]);
}

/// The link that holds the type was made here: a release build reads it, with no walk along the chain.
#[test]
fn a_release_build_reads_user_data_without_searching_the_chain() {
    let body = format!("{WITH_ID}{WITH_RAW}    println(f\"start\")\n    if context.user.find(Id) is .some(r) {{ println(f\"{{r.n}}\") }}");
    let source = USER_DATA.replace("%BODY%", &body);
    let said = dark_with(&source, &["--release"]);
    assert!(said.starts_with("start\n7\n"), "{said}");
    let ir = dark_with(&source, &["--release", "--dump-ir"]);
    let main = &ir[ir.find("func.func @\"main").expect("main")..];
    let main = &main[..main.find("\n}").expect("end of main")];
    assert!(!main.contains("llvm.icmp"), "{main}");
}

/// `require` is inlined, and its search is then answered in the caller.
#[test]
fn a_release_build_reads_a_required_value_from_its_link() {
    let source = USER_DATA.replace("%BODY%", &format!("{WITH_ID}{WITH_RAW}    println(f\"start\")\n    println(f\"{{context.user.require(Id).n}}\")"));
    let said = dark_with(&source, &["--release"]);
    assert!(said.starts_with("start\n7\n"), "{said}");
    let ir = dark_with(&source, &["--release", "--dump-ir"]);
    let main = &ir[ir.find("func.func @\"main").expect("main")..];
    let main = &main[..main.find("\n}").expect("end of main")];
    assert!(!main.contains("llvm.icmp") && !main.contains("@\"require$") && !main.contains("@\"find$"), "{main}");
}

const THREAD_PANIC: &str = r#"use std.core.base
use std.core.ops
use std.core.assert.{ panic }
use std.io.{ println }
thread :: use std.thread

main :: fn() -> i32 {
    h := thread.spawn(fn() { println(f"before"); panic("boom in thread") })
    h.join()
    println(f"after join")
    return 0
}
"#;

#[test]
fn a_panic_on_a_spawned_thread_ends_the_program() {
    let out = dark(THREAD_PANIC);
    assert!(out.contains("before\n") && out.contains("boom in thread"), "{out}");
    assert!(!out.contains("after join"), "{out}");
}
