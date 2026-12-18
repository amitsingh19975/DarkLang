//! Loans through the context, checked as `dark` checks a program: a container made while `context.allocator` is an arena holds the
//! arena's loan, and what a scope hands out (`tempScope`'s shape) cannot hold the loan of the allocator the scope rewinds.

use std::process::Command;

fn dark(source: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-context-loans-{}-{}", std::process::id(), source.len()));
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

// `tempScope` without `scoped`: the loan alone decides what may come out
myScope :: fn(body: inout fn() -> $R) -> R {
    saved := context.tempAllocator.mark()
    context.allocator = context.tempAllocator
    res := body()
    context.tempAllocator.rewind(saved)
    return res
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
}
