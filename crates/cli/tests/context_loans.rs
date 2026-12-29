//! Loans through the context, checked as `dark` checks a program: a container made while `context.allocator` is an arena holds the
//! arena's loan, and what a scope hands out (`tempScope`'s shape) cannot hold the loan of the allocator the scope rewinds.

use std::process::Command;

fn dark(source: &str) -> String {
    dark_with(source, &[])
}

fn dark_with(source: &str, extra: &[&str]) -> String {
    let dir = std::env::temp_dir().join(format!("dark-context-loans-{}-{}", std::process::id(), source.len() + extra.len()));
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

const ARENA: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator }
use std.arena.{ Arena }
use std.collections.vec.{ Vec }
use std.context.{ context }

main :: fn() -> i32 {
    arena := Arena.new()
    %BODY%
    return 0
}
";

const SCOPE: &str = "
use std.core.base
use std.core.ops
use std.collections.vec.{ Vec }
use std.context.{ context }
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator, TempAllocator, Region }

// `tempScope` without `scoped`: the loan alone decides what may come out
myScope :: fn(body: inout fn() -> $R) -> R {
    region := context.temp.child()
    context.allocator = region.asDyn(Allocator)
    return body()
}

main :: fn() -> i32 {
    %BODY%
    return 0
}
";

#[test]
fn a_vec_made_under_an_arena_context_cannot_be_used_after_the_arena_is_reset() {
    let run = |body: &str| dark(&ARENA.replace("%BODY%", body));
    let refused = run("context.allocator = arena.asDyn(Allocator)\n    v := Vec(i64).new()\n    v.push(7)\n    arena.reset()\n    n := v.len()");
    assert!(refused.contains("E176"), "{refused}");
    // the labels point at the borrow and at the use, not at the function header
    assert!(refused.contains("context.allocator = arena.asDyn(Allocator)"), "{refused}");
    assert!(refused.contains("v.len()"), "{refused}");
    assert!(!refused.contains("main :: fn"), "{refused}");
    // not used after the reset
    let fine = run("context.allocator = arena.asDyn(Allocator)\n    v := Vec(i64).new()\n    v.push(7)\n    n := v.len()\n    arena.reset()");
    assert!(!fine.contains("E176"), "{fine}");
    // made before the context was assigned, or with no change at all: not the arena's
    let before = run("v := Vec(i64).new()\n    v.push(7)\n    context.allocator = arena.asDyn(Allocator)\n    arena.reset()\n    n := v.len()");
    assert!(!before.contains("E176"), "{before}");
    let plain = run("v := Vec(i64).new()\n    v.push(7)\n    arena.reset()\n    n := v.len()");
    assert!(!plain.contains("E176"), "{plain}");
}

#[test]
fn a_container_made_inside_a_scope_cannot_come_out_of_it() {
    let run = |body: &str| dark(&SCOPE.replace("%BODY%", body));
    // a plain value comes out
    let plain = run("n := myScope({ ||\n        x := Vec(i64).new()\n        x.push(1)\n        x.len()\n    })");
    assert!(!plain.contains("E176") && !plain.contains("E181"), "{plain}");
    // the container does not: it holds the loan of the temp allocator, which the scope rewinds
    let leaked = run("v := myScope({ ||\n        x := Vec(i64).new()\n        x.push(1)\n        x\n    })\n    n := v.len()");
    assert!(leaked.contains("E176") || leaked.contains("E181"), "{leaked}");
    // a release build is checked too (the optimizer would inline the scope away before anything looked)
    let release = dark_with(&SCOPE.replace("%BODY%", "v := myScope({ ||\n        x := Vec(i64).new()\n        x.push(1)\n        x\n    })\n    n := v.len()"), &["--release"]);
    assert!(release.contains("E176") || release.contains("E181"), "{release}");
    let plain = dark_with(&SCOPE.replace("%BODY%", "n := myScope({ ||\n        x := Vec(i64).new()\n        x.push(1)\n        x.len()\n    })"), &["--release"]);
    assert!(!plain.contains("E176") && !plain.contains("E181"), "{plain}");
}

const LOOP: &str = "
use std.core.base
use std.core.ops
use std.core.index

main :: fn() -> i64 {
    a: [4]i64 = [1, 2, 3, 4]
    v := a.asSlice()
    i := 0usize
    s: i64 = 0
    while i < 3usize {
%BODY%
        i = i + 1usize
    }
    return s
}
";

#[test]
fn a_loan_is_held_across_the_back_edge_of_a_loop() {
    let run = |body: &str| dark(&LOOP.replace("%BODY%", body));
    // written after the read: the read is reached again on the next round
    let after = run("        s = s + v[0]\n        a[0] = 100");
    assert!(after.contains("E176"), "{after}");
    // written before the read
    let before = run("        a[0] = 100\n        s = s + v[0]");
    assert!(before.contains("E176"), "{before}");
    // written on one path only
    let some = run("        if i == 2usize {\n            a[0] = 100\n        }\n        s = s + v[0]");
    assert!(some.contains("E176"), "{some}");
    // the view is made again after the write: the old one is not read any more
    let renewed = run("        s = s + v[0]\n        a[0] = 100\n        v = a.asSlice()");
    assert!(!renewed.contains("E176"), "{renewed}");
    // a view made and dropped inside the body
    let inside = run("        w := a.asSlice()\n        s = s + w[0]\n        a[0] = 100");
    assert!(!inside.contains("E176"), "{inside}");
}

const MAKE: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator }
use std.arena.{ Arena }
use std.collections.vec.{ Vec }
use std.context.{ context }

%ATTR%make :: fn(arena: mut Arena) -> Vec(i64) {
    context.allocator = arena.asDyn(Allocator)
    v := Vec(i64).new()
    v.push(7)
    return v
}

main :: fn() -> i32 {
    arena := Arena.new()
    v := make(arena)
    %USE%
    return 0
}
";

#[test]
fn a_container_made_under_a_context_set_in_a_callee_carries_the_loan_out() {
    // returned with nothing said about where it comes from: callers would never learn of the loan
    let undeclared = dark(&MAKE.replace("%ATTR%", "").replace("%USE%", "n := v.len()"));
    assert!(undeclared.contains("E178"), "{undeclared}");
    // declared: the caller holds the arena while the container is used
    let declared = |use_: &str| dark(&MAKE.replace("%ATTR%", "@borrows(arena)\n").replace("%USE%", use_));
    let reset_first = declared("arena.reset()\n    n := v.len()");
    assert!(reset_first.contains("E176"), "{reset_first}");
    let reset_last = declared("n := v.len()\n    arena.reset()");
    assert!(!reset_last.contains("E176") && !reset_last.contains("E178"), "{reset_last}");
}

/// A raw pointer read out of a struct is a copy of an address: a value that holds one can be bound and returned (it was E177, "borrows
/// from a local", for a struct whose `Option` uses the pointer as its niche).
#[test]
fn a_struct_with_a_raw_pointer_can_be_bound_and_returned() {
    let out = dark("
use std.core.base
use std.core.ops
use std.core.ptr.{ Ptr }
use std.any.{ AnyView }
use std.io.{ println }

Raw :: struct { p: Ptr(u8), n: i64 }

pick :: fn(v: AnyView) -> Option(Raw) {
    if v.get(Raw) is .some(found) { return .some(found) }
    return .none
}

main :: fn() -> i32 {
    r := Raw.{ p = Ptr(u8).dangling(), n = 3i64 }
    if pick(AnyView.of(r)) is .some(x) { println(f\"{x.n}\") }
    return 0
}
");
    assert!(out.starts_with("3\n"), "{out}");
}

/// A value a context assignment borrows lives to the end of its block: every call reads the context without naming it. The arena was
/// dropped right after `context.allocator = arena.asDyn(..)` in a function with a `return`, and what ran next used freed memory.
#[test]
fn what_the_context_is_given_is_not_dropped_before_the_block_ends() {
    let source = "
use std.core.base
use std.core.ops
use std.allocator.{ Allocator }
use std.arena.{ Arena }
use std.context.{ context }
use std.io.{ println }

main :: fn() -> i32 {
    arena := Arena.new()
    context.allocator = arena.asDyn(Allocator)
    println(f\"{1i64}\")
    println(\"done\")
    return 0
}
";
    let release = dark_with(source, &["--release"]);
    assert!(release.starts_with("1\ndone\n"), "{release}");
    // the drop comes after the last call that runs under the arena
    let ir = dark_with(source, &["--dump-ir"]);
    let main = &ir[ir.find("func.func @\"main").expect("main")..];
    let main = &main[..main.find("\n}").expect("end of main")];
    let dropped = main.find("drop_glue").expect("the arena is dropped");
    assert!(dropped > main.rfind("@\"println").expect("println"), "{main}");
}

const SCRATCH: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator, heap }
use std.collections.vec.{ Vec }
use std.context.{ context }
use std.io.{ println }

main :: fn() -> i32 {
    context.allocator = context.temp
    v := Vec(i64).new()
    v.push(42)
    %BODY%
    return 0
}
";

#[test]
fn what_was_made_in_scratch_memory_cannot_be_used_after_it_is_reset() {
    let run = |body: &str| dark(&SCRATCH.replace("%BODY%", body));
    let refused = run("context.temp.reset()\n    println(f\"{v[0]}\")");
    assert!(refused.contains("E176"), "{refused}");
    // what is made after the context was given the heap again holds nothing of the scratch allocator
    let fine = run("context.allocator = heap.asDyn(Allocator)\n    out := Vec(i64).new()\n    out.push(v[0])\n    context.temp.reset()\n    println(f\"{out[0]}\")");
    assert!(fine.starts_with("42\n"), "{fine}");
}

const HELPERS: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.collections.vec.{ Vec }
use std.context.{ context }
use std.io.{ println }
async :: use std.async

make :: fn() -> Vec(i64) {
    context.allocator = context.temp
    v := Vec(i64).new()
    v.push(42)
    return v
}
wrap :: fn() -> Vec(i64) = make()

main :: fn() -> i32 {
    %BODY%
    return 0
}
";

#[test]
fn a_result_made_in_scratch_memory_is_followed_to_the_caller() {
    let run = |body: &str| dark(&HELPERS.replace("%BODY%", body));
    for call in ["make()", "wrap()", "g()"] {
        let body = format!("g: fn() -> Vec(i64) = make\n    r := {call}\n    context.temp.reset()\n    println(f\"{{r[0]}}\")");
        let refused = run(&body);
        assert!(refused.contains("E176"), "{call}: {refused}");
    }
    // not used after the reset, or only what was copied out of it
    let fine = run("r := make()\n    println(f\"{r[0]}\")");
    assert!(fine.starts_with("42\n"), "{fine}");
}

/// A coroutine is checked before it is split: what it does after it suspends is checked like any other code.
#[test]
fn async_code_is_loan_checked() {
    let refused = dark(&HELPERS.replace(
        "%BODY%",
        "async.run {\n        r := make()\n        async.yieldNow()\n        context.temp.reset()\n        println(f\"{r[0]}\")\n    }",
    ));
    assert!(refused.contains("E176"), "{refused}");
}

const LOCAL_ARENA: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator }
use std.arena.{ Arena }
use std.collections.vec.{ Vec }
use std.context.{ context }
use std.io.{ println }

%MAKE%
main :: fn() -> i32 {
    %BODY%
    return 0
}
";

const FILL: &str = "r := Arena.new()\n    context.allocator = r.asDyn(Allocator)\n    v := Vec(i64).new()\n    v.push(42)";

#[test]
fn what_was_made_in_a_local_arena_does_not_outlive_it() {
    let run = |make: &str, body: &str| dark(&LOCAL_ARENA.replace("%MAKE%", make).replace("%BODY%", body));
    // returned
    let returned = run(&format!("make :: fn() -> Vec(i64) {{\n    {FILL}\n    return v\n}}"), "x := make()\n    println(f\"{x[0]}\")");
    assert!(returned.contains("E176"), "{returned}");
    // kept in a variable of the block around the arena's
    let kept = run("", &format!("out := Vec(i64).new()\n    {{\n    {FILL}\n    out = v\n    }}\n    println(f\"{{out[0]}}\")"));
    assert!(kept.contains("E176"), "{kept}");
    // a value dropped after a loop that printed a view of it, each round filling the same argument slot
    let looped = run(
        "",
        "for i in 0..2 {\n        s := Vec(i64).new()\n        s.push(i.to(i64, .wrap))\n        println(f\"{s.asSlice()[0]}\")\n        println(f\"{s.len()}\")\n    }",
    );
    assert!(looped.starts_with("0\n1\n1\n1\n"), "{looped}");
}

#[test]
fn a_container_borrows_what_the_values_it_keeps_borrow() {
    let run = |make: &str, body: &str| dark(&LOCAL_ARENA.replace("%MAKE%", make).replace("%BODY%", body));
    let inside = format!("out := Vec(Vec(i64)).new()\n    {{\n    {FILL}\n    out.push(v)\n    }}\n    println(f\"{{out[0][0]}}\")");
    let refused = run("", &inside);
    assert!(refused.contains("E176"), "{refused}");
    let helper = run(
        &format!("fill :: fn(out: inout Vec(Vec(i64))) {{\n    {FILL}\n    out.push(v)\n}}"),
        "x := Vec(Vec(i64)).new()\n    fill(&x)\n    println(f\"{x[0][0]}\")",
    );
    assert!(helper.contains("E181"), "{helper}");
    // both in the same arena, which outlives both
    let same = run("", &format!("{FILL}\n    out := Vec(Vec(i64)).new()\n    out.push(v)\n    println(f\"{{out[0][0]}}\")"));
    assert!(same.starts_with("42\n"), "{same}");
}

const REGION: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.core.mem.{ Align }
use std.allocator.{ Allocator, TempAllocator, Region }
use std.collections.vec.{ Vec }
use std.context.{ context }
use std.io.{ println }

%MAKE%
main :: fn() -> i32 {
    %BODY%
    return 0
}
";

const OPEN: &str = "r := context.temp.child()\n    context.allocator = r.asDyn(Allocator)\n    v := Vec(i64).new()\n    v.push(42)";

#[test]
fn nothing_made_in_a_child_region_leaves_it() {
    let run = |make: &str, body: &str| dark(&REGION.replace("%MAKE%", make).replace("%BODY%", body));
    let used = run("", &format!("for i in 0..2 {{\n    {OPEN}\n    println(f\"{{v[0]}}\")\n    }}"));
    assert!(used.starts_with("42\n42\n"), "{used}");
    let refused = [
        run(&format!("make :: fn() -> Vec(i64) {{\n    {OPEN}\n    return v\n}}"), "x := make()\n    println(f\"{x[0]}\")"),
        run("", &format!("out := Vec(i64).new()\n    {{\n    {OPEN}\n    out = v\n    }}\n    println(f\"{{out[0]}}\")")),
        run("", &format!("out := Vec(Vec(i64)).new()\n    {{\n    {OPEN}\n    out.push(v)\n    }}\n    println(f\"{{out[0][0]}}\")")),
        // a raw block borrows the region too
        run(
            "make :: fn() -> []u8 {\n    r := context.temp.child()\n    got: Option([]u8) = r.alloc(8usize, Align.of(u8))\n    match got {\n        .some(b) => { return b },\n        .none => { return make() },\n    }\n}",
            "println(f\"{make().len()}\")",
        ),
    ];
    for out in refused {
        assert!(out.contains("E176"), "{out}");
    }
}

#[test]
fn while_a_child_region_is_open_its_parent_is_not_taken_from() {
    let run = |make: &str, body: &str| dark(&REGION.replace("%MAKE%", make).replace("%BODY%", body));
    let older = "context.allocator = context.temp\n    v := Vec(i64).new()\n    v.push(11)\n    r := context.temp.child()";
    let close = "\n    println(f\"{v[0]}\")\n    _ = r.asDyn(Allocator)";
    let refused = [
        // an older container grows, here or in a helper
        run("", &format!("{older}\n    v.push(12){close}")),
        run("grow :: fn(v: inout Vec(i64)) { v.push(12) }", &format!("{older}\n    grow(&v){close}")),
        // a second child, or a reset
        run("", &format!("{older}\n    s := context.temp.child(){close}\n    _ = s")),
        run("", &format!("{older}\n    context.temp.reset(){close}")),
    ];
    for out in refused {
        assert!(out.contains("E371"), "{out}");
    }
    // before it opens, or a container made in the region
    let fine = run("", &format!("{older}\n    context.allocator = r.asDyn(Allocator)\n    w := Vec(i64).new()\n    w.push(1)\n    println(f\"{{v[0]}} {{w[0]}}\")"));
    assert!(fine.starts_with("11 1\n"), "{fine}");
}

/// Several values lend the same memory and are at one place in the source: which of them an error names is the same in
/// every build, not what a hash map's order made of it.
#[test]
fn the_borrower_an_error_names_is_the_same_in_every_build() {
    let older = "context.allocator = context.temp\n    v := Vec(i64).new()\n    v.push(11)\n    r := context.temp.child()";
    let close = "\n    println(f\"{v[0]}\")\n    _ = r.asDyn(Allocator)";
    for (make, body) in [("", "v.push(12)"), ("grow :: fn(v: inout Vec(i64)) { v.push(12) }", "grow(&v)"), ("", "context.temp.reset()")] {
        let source = REGION.replace("%MAKE%", make).replace("%BODY%", &format!("{older}\n    {body}{close}"));
        // the report, without the lines that name this build's own directory or how long it took
        let report = || {
            let out = dark(&source);
            out.lines().filter(|l| !l.contains("-->") && !l.contains("checking") && !l.contains("Finished")).collect::<Vec<_>>().join("\n")
        };
        let first = report();
        assert!(first.contains("E371"), "{first}");
        for _ in 0..7 {
            assert_eq!(report(), first);
        }
    }
}

/// `tempScope` opens its region inside itself: what the closure grows of the scratch memory outside is refused at the call.
#[test]
fn a_closure_run_in_a_region_does_not_grow_what_is_outside_it() {
    let run = |body: &str| {
        dark(&REGION
            .replace("use std.context.{ context }", "use std.context.{ context, tempScope }")
            .replace("%MAKE%", "grow :: fn(v: inout Vec(i64)) { v.push(12) }")
            .replace("%BODY%", &format!("context.allocator = context.temp\n    v := Vec(i64).new()\n    v.push(11)\n    {body}")))
    };
    let refused = [
        "tempScope { v.push(12) }",
        "tempScope { grow(&v) }",
        "u := Vec(i64).new()\n    tempScope { u.push(1)\n        v.push(12) }",
        "tempScope { tempScope { v.push(12) } }",
    ];
    for body in refused {
        let out = run(body);
        assert!(out.contains("E371"), "{body}: {out}");
    }
    // reading it, and growing what was made inside
    let fine = run("n := tempScope {\n        w := Vec(i64).new()\n        w.push(v[0])\n        w[0]\n    }\n    println(f\"{n}\")");
    assert!(fine.starts_with("11\n"), "{fine}");
}

/// Nothing marks `Stack`: that `add` takes from the allocator it keeps is read from its body.
const OWN_CONTAINER: &str = "
Stack :: struct { alloc: Dyn(Allocator), len: usize }
extend Stack {
    add :: fn(inout self) {
        a := self.alloc
        got: Option([]u8) = a.alloc(8usize, Align.of(u8), #loc)
        _ = got
        self.len += 1usize
    }
    size :: fn(self) -> usize = self.len
}
";

#[test]
fn growth_needs_no_mark_to_be_seen() {
    let run = |body: &str| dark(&REGION.replace("%MAKE%", OWN_CONTAINER).replace("%BODY%", body));
    let made = "context.allocator = context.temp\n    s := Stack.{ alloc = context.allocator, len = 0usize }\n    r := context.temp.child()";
    let close = "\n    println(f\"{s.size()}\")\n    _ = r.asDyn(Allocator)";
    let grown = run(&format!("{made}\n    s.add(){close}"));
    assert!(grown.contains("E371"), "{grown}");
    // a raw block taken from the parent is lost at the child's end as well
    let raw = run(&format!("{made}\n    a := context.temp\n    got: Option([]u8) = a.alloc(8usize, Align.of(u8), #loc)\n    _ = got{close}"));
    assert!(raw.contains("E371"), "{raw}");
    let fine = run(&format!("{made}{close}"));
    assert!(fine.starts_with("0\n"), "{fine}");
}

/// Neither trait writes `takes_from_self`. `Pool.grab` is shaped as an allocator's; `Raw.more` says it, and the
/// implementation's own word takes nothing of the trait's away. Neither body allocates anything that could be read.
const OWN_ALLOCATORS: &str = "
Pool :: trait { grab :: fn(inout self) -> move Option([]u8) }
Raw :: trait {
    @semantics(takes_from_self)
    more :: fn(inout self)
}
Bump :: struct { alloc: Dyn(Allocator) }
extend Bump: Pool { grab :: fn(inout self) -> move Option([]u8) = .none }
extend Bump: Raw {
    @semantics(no_allocator)
    more :: fn(inout self) {}
}
";

#[test]
fn an_allocator_of_ones_own_is_known_to_take() {
    let run = |call: &str| {
        dark(&REGION.replace("%MAKE%", OWN_ALLOCATORS).replace(
            "%BODY%",
            &format!("context.allocator = context.temp\n    b := Bump.{{ alloc = context.allocator }}\n    r := context.temp.child()\n    {call}\n    println(f\"ok\")\n    _ = r.asDyn(Allocator)"),
        ))
    };
    for call in ["_ = b.grab()", "b.more()"] {
        let out = run(call);
        assert!(out.contains("E371"), "{call}: {out}");
    }
    let fine = run("_ = 1i64");
    assert!(fine.starts_with("ok\n"), "{fine}");
}

/// The closure is built before the child and handed to what opens it: `run2`'s summary says it runs `f` inside one.
#[test]
fn a_closure_handed_to_what_opens_a_region_does_not_grow_what_is_outside() {
    let program = |grow: &str| {
        REGION
            .replace("%MAKE%", "use std.context.{ tempScope }\nrun2 :: fn(f: inout fn()) {\n    tempScope {\n        f()\n    }\n}\n")
            .replace("%BODY%", &format!("context.allocator = context.temp\n    v := Vec(i64).new()\n    f := fn() {{ {grow} }}\n    run2(inout f)\n    println(f\"{{v.len()}}\")"))
    };
    let grown = dark(&program("v.push(1i64)"));
    assert!(grown.contains("E371"), "{grown}");
    let read = dark(&program("_ = v.len()"));
    assert!(read.starts_with("0\n"), "{read}");
}

/// `alloc` hands out an owned block, which no loan ties to the allocator: the summary says whose memory it lies in.
#[test]
fn a_block_of_a_local_arena_is_not_handed_back() {
    let program = |from: &str, body: &str| {
        REGION
            .replace("%MAKE%", &format!("use std.arena.{{ Arena }}\nleak :: fn() -> Option([]u8) {{\n    a := Arena.new()\n    {from}\n    return b.alloc(8usize, Align.of(u8), #loc)\n}}\n"))
            .replace("%BODY%", body)
    };
    for from in ["b := a.asDyn(Allocator)"] {
        let out = dark(&program(from, "_ = leak()\n    println(f\"x\")"));
        assert!(out.contains("goes with it"), "{from}: {out}");
    }
    // and inside a struct, from a function that holds no loan at all
    let inside = dark(
        &REGION
            .replace("%MAKE%", "use std.arena.{ Arena }\nKept :: struct { n: i64, block: Option([]u8) }\nleak :: fn() -> Kept {\n    a := Arena.new()\n    got: Option([]u8) = a.alloc(8usize, Align.of(u8), #loc)\n    return Kept.{ n = 1, block = got }\n}\n")
            .replace("%BODY%", "_ = leak()"),
    );
    assert!(inside.contains("goes with it"), "{inside}");
    // an arena handed back with its block keeps it
    let together = dark(
        &REGION
            .replace("%MAKE%", "use std.arena.{ Arena }\nKept :: struct { arena: Arena, block: Option([]u8) }\nboth :: fn() -> Kept {\n    a := Arena.new()\n    got: Option([]u8) = a.alloc(8usize, Align.of(u8), #loc)\n    return Kept.{ arena = a, block = got }\n}\n")
            .replace("%BODY%", "_ = both()\n    println(f\"ok\")"),
    );
    assert!(together.starts_with("ok\n"), "{together}");
    let heap = dark(&program("b := context.allocator", "_ = leak()\n    println(f\"ok\")"));
    assert!(heap.starts_with("ok\n"), "{heap}");
}

/// A closure built over a local may not leave with it, however it is written or wrapped; `move` takes the local along, onto
/// the heap, and drops it with the closure.
#[test]
fn a_closure_over_a_local_leaves_only_when_it_owns_it() {
    let program = |closure: &str| {
        format!(
            "use std.core.base\nuse std.core.ops\nuse std.core.index\nuse std.collections.vec.{{ Vec }}\nuse std.io.{{ println }}\nView :: struct {{ f: fn() -> usize }}\nmake :: fn() -> View {{\n    v: [..]f32 = [0, 1, 2, 3]\n    t := View.{{ f = {closure} }}\n    return t\n}}\nmain :: fn() -> i32 {{\n    t := make()\n    println(f\"{{t.f()}}\")\n    return 0\n}}\n"
        )
    };
    for borrowing in ["{ v.len() }", "{ [in v] v.len() }", "fn() = v.len()"] {
        let out = dark(&program(borrowing));
        assert!(out.contains("E372") && out.contains("borrows `v`"), "{borrowing}: {out}");
    }
    for owning in ["move { v.len() }", "{ [move v] v.len() }"] {
        let out = dark(&program(owning));
        assert!(out.starts_with("4\n"), "{owning}: {out}");
    }
}
