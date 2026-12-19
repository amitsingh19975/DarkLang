//! A `Dyn` handle carries what its concrete type is: the vtable's `flags` word has `Send` (bit 0) and `Sync` (bit 1), so a function that
//! only has the handle (the context fork at a thread boundary) can still ask.

use std::process::Command;

fn dark(source: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-dyn-flags-{}-{}", std::process::id(), source.len()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
        .current_dir(&dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const THREAD_FLAGS: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.core.ptr.{ Ptr }
use std.io.{ println }

Tr :: trait {
    get :: fn(self) -> i64
}

Plain :: struct { n: i64 }
extend Plain: Tr {
    get :: fn(self) -> i64 = self.n
}

Raw :: struct { p: Ptr(u8) }
extend Raw: Tr {
    get :: fn(self) -> i64 = 1
}

OnlySend :: struct { p: Ptr(u8) }
extend OnlySend: Send {}
extend OnlySend: Tr {
    get :: fn(self) -> i64 = 2
}

show :: fn(d: Dyn(Tr)) {
    println(f\"{d.isSend()} {d.isSync()}\")
}

main :: fn() -> i32 {
    a := Plain.{ n = 1 }
    b := Raw.{ p = Ptr(u8).dangling() }
    c := OnlySend.{ p = Ptr(u8).dangling() }
    show(a.asDyn(Tr))
    show(b.asDyn(Tr))
    show(c.asDyn(Tr))
    return 0
}
";

#[test]
fn a_dyn_handle_carries_whether_its_type_is_send_and_sync() {
    // read through a function that only has the `Dyn`: the vtable is where the type is still known
    let out = dark(THREAD_FLAGS);
    assert!(out.starts_with("true true\nfalse false\ntrue false\n"), "{out}");
}

const SPAWN: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator, heap }
use std.arena.{ Arena }
use std.context.{ context }
use std.io.{ println }
thread :: use std.thread

// the handle's type is not known here: only the run-time check can tell
under :: fn(a: Dyn(Allocator)) {
    context.allocator = a
    g := thread.spawn { 1i64 }
    println(f\"{g.join()}\")
}

main :: fn() -> i32 {
    arena := Arena.new()
    n := 3i64
%BODY%
    return 0
}
";

const JOIN: &str = "        println(f\"{g.join()}\")";

#[test]
fn a_thread_is_not_started_with_a_context_allocator_it_cannot_share() {
    let run = |body: &str| dark(&SPAWN.replace("%BODY%", &body.replace("%JOIN%", JOIN)));
    let arena = "context.allocator = arena.asDyn(Allocator)";
    let spawn = "g := thread.spawn { 1i64 }\n%JOIN%";
    // seen while compiling: assigned in this function, before the call or around it
    let straight = run(&format!("    {arena}\n    {spawn}"));
    assert!(straight.contains("E366"), "{straight}");
    let inside = run(&format!("    {arena}\n    if n > 1i64 {{\n        {spawn}\n    }}"));
    assert!(inside.contains("E366"), "{inside}");
    // the assignment is over, or was replaced, or was never made
    let ended = run(&format!("    if n > 1i64 {{\n        {arena}\n    }}\n    {spawn}"));
    assert!(ended.starts_with("1\n"), "{ended}");
    let back = run(&format!("    {arena}\n    context.allocator = heap.asDyn(Allocator)\n    {spawn}"));
    assert!(back.starts_with("1\n"), "{back}");
    let plain = run(&format!("    {spawn}"));
    assert!(plain.starts_with("1\n"), "{plain}");
    // a handle whose type is not known is stopped when it runs
    let erased = run("    under(arena.asDyn(Allocator))");
    assert!(!erased.contains("E366") && erased.contains("pre context.allocator.isThreadSafe()"), "{erased}");
    let erased_heap = run("    under(heap.asDyn(Allocator))");
    assert!(erased_heap.starts_with("1\n"), "{erased_heap}");
}

const USER_DATA: &str = r#"use std.core.base
use std.core.ops
use std.core.index
use std.core.ptr.{ Ptr }
use std.any.{ AnyView }
use std.context.{ context }
use std.io.{ println }
thread :: use std.thread

Id :: struct { n: i64 }
Raw :: struct: ~Send { n: i64 }

main :: fn() -> i32 {
    id := Id.{ n = 7i64 }
    raw := Raw.{ n = 9i64 }
    a := context.user
    b := a.with(AnyView.of(id))
    c := b.with(AnyView.of(raw))
    context.user = c
    if context.user.find(Raw) is .some(r) { println(f"here {r.n}") }
    thread.scope(fn(s) {
        s.spawn(fn() {
            if context.user.find(Id) is .some(found) { println(f"id {found.n}") }
            %CHILD%
        })
    })
    return 0
}
"#;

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

#[test]
fn user_data_of_another_thread_is_used_only_if_its_type_can_be() {
    let run = |child: &str| dark(&USER_DATA.replace("%CHILD%", child));
    // `Id` is `Send + Sync`: the thread reads it. `Raw` is not: fine where it was added, stopped on the other thread
    let fine = run("println(f\"done\")");
    assert!(fine.starts_with("here 9\nid 7\ndone\n"), "{fine}");
    let other = run("if context.user.find(Raw) is .some(r) { println(f\"raw {r.n}\") }");
    assert!(other.contains("here 9") && other.contains("added by another thread") && !other.contains("raw 9"), "{other}");
}

#[test]
fn a_thread_that_may_outlive_its_caller_starts_with_no_user_data() {
    // `spawn` (not a scope): the links are on `main`'s stack
    let source = USER_DATA.replace(
        "thread.scope(fn(s) {\n        s.spawn(fn() {",
        "h := thread.spawn(fn() {",
    ).replace(
        "            %CHILD%\n        })\n    })\n",
        "            if context.user.find(Id) is .none { println(f\"nothing\") }\n    })\n    h.join()\n",
    );
    let out = dark(&source);
    assert!(out.starts_with("here 9\nnothing\n"), "{out}");
}
