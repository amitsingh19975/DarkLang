//! Tasks and threads are regions (`regions.md`, section 7): a region resets only what it made, nobody resets what a running one
//! was handed, what it returns may not be in its scratch memory, and a suspended function goes on with its own context.

use std::process::Command;

fn dark(source: &str) -> String {
    static RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dark-regions-{}-{run}", std::process::id()));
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

const PROGRAM: &str = r#"use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.arena.{ Arena }
use std.context.{ context, tempScope }
use std.allocator.{ TempAllocator }
use std.io.{ println }
use std.collections.{ Vec }
thread :: use std.thread
async :: use std.async

work :: fn() {
    tempScope {
        u := Vec(i64).new()
        u.push(1)
        println(f"{u[0]}")
    }
}

main :: fn() -> i32 {
    arena := Arena.new()
%BODY%
    println(f"end")
    return 0
}
"#;

const SHARED: &str = "context.temp = arena.asDyn(TempAllocator)";

/// The body of `async.run`: `before`, then `tasks` inside a scope, then `after`.
fn run(before: &str, tasks: &str, after: &str) -> String {
    format!("    async.run {{\n        {before}\n        async.scope {{ |s|\n            {tasks}\n        }}\n        {after}\n    }}")
}

fn each(cases: &[(String, &str)]) {
    std::thread::scope(|scope| {
        for (body, said) in cases {
            scope.spawn(move || {
                let out = dark(&PROGRAM.replace("%BODY%", body));
                assert!(out.contains(said), "{body}: {out}");
            });
        }
    });
}

#[test]
fn a_task_resets_only_what_it_made_and_nobody_resets_what_a_task_holds() {
    let own = "s.launch {\n                mine := Arena.new()\n                context.temp = mine.asDyn(TempAllocator)\n                work()\n            }";
    each(&[
        (run(SHARED, "s.launch { work() }", ""), "E369"),
        (run(SHARED, "t := s.async { work()\n                1i64 }\n            println(f\"{t.await()}\")", ""), "E369"),
        (run(SHARED, "s.launch { async.yieldNow() }\n            work()", ""), "E369"),
        // each task's scratch memory is its own, as is an arena it made; before the tasks and after them nothing runs
        (run("", "s.launch { work() }\n            work()", ""), "end\n"),
        (run("", own, ""), "end\n"),
        (run(&format!("{SHARED}\n        work()"), "s.launch { async.yieldNow() }", ""), "end\n"),
        (run(SHARED, "s.launch { async.yieldNow() }", "work()"), "end\n"),
    ]);
}

#[test]
fn what_a_task_or_thread_returns_is_not_in_its_scratch_memory() {
    let made = "context.allocator = context.temp\n                v := Vec(i64).new()\n                v.push(42)\n                v";
    let task = |body: &str| run("", &format!("t := s.async {{\n                {body}\n            }}\n            println(f\"{{t.await()[0]}}\")"), "");
    let thread = format!("    h := thread.spawn {{\n        {made}\n    }}\n    println(f\"{{h.join()[0]}}\")");
    each(&[
        (task(made), "E370"),
        (task(&format!("async.yieldNow()\n                {made}")), "E370"),
        (thread, "E370"),
        // on the heap; or scratch work that stays in its `tempScope`
        (task("v := Vec(i64).new()\n                v.push(42)\n                v"), "42\nend\n"),
        (
            task("n := tempScope {\n                    v := Vec(i64).new()\n                    v.push(42)\n                    v[0]\n                }\n                out := Vec(i64).new()\n                out.push(n)\n                out"),
            "42\nend\n",
        ),
    ]);
}

#[test]
fn a_suspended_function_goes_on_with_the_context_it_had() {
    // (an allocator's address says which one the context holds)
    let who = "println(f\"{unsafe { context.temp.dynData() }.addr()}\")";
    let out = dark(&PROGRAM.replace(
        "%BODY%",
        &run(&format!("{SHARED}\n        {who}"), &format!("s.launch {{\n                async.yieldNow()\n                {who}\n            }}"), who),
    ));
    let seen: Vec<&str> = out.lines().take(3).collect();
    assert!(seen.len() == 3 && seen[0] == seen[1] && seen[0] == seen[2], "{out}");
}

/// Through a `Dyn` the reset is seen at the call, where the allocator is known, not again in the vtable's entry, where it is
/// only a pointer.
#[test]
fn a_thread_resets_its_own_allocator_through_dyn() {
    let thread = |body: &str| format!("    h := thread.spawn {{\n        {body}\n    }}\n    h.join()");
    let own = "mine := Arena.new()\n        context.temp = mine.asDyn(TempAllocator)\n        context.temp.reset()";
    each(&[
        (thread("context.temp.reset()"), "end\n"),
        (thread(own), "end\n"),
        (thread("arena.reset()"), "error["),
        // a task may run at once on its starter's scratch memory, so it does not reset the default one
        (run("", "s.launch { context.temp.reset() }", ""), "E369"),
    ]);
}

/// An arena's own `reset` ends what it handed out, as the one through `TempAllocator` does: the same arena by either name is
/// not reset while a task runs on it.
#[test]
fn an_arena_is_not_reset_by_its_own_name_while_a_task_runs_on_it() {
    let program = |reset: &str| {
        format!(
            "    async.run {{\n        async.scope {{ |s|\n            local := Arena.new()\n            context.temp = local.asDyn(TempAllocator)\n            s.launch {{ async.yieldNow() }}\n            {reset}\n        }}\n    }}"
        )
    };
    each(&[(program("local.reset()"), "E369"), (program("context.temp.reset()"), "E369")]);
}

/// A helper that resets what it is given is judged by what the caller gives it: the arena a task holds, or another.
#[test]
fn a_reset_in_a_helper_is_of_the_arena_the_caller_passes() {
    let body = |passed: &str| {
        format!(
            "    async.run {{\n        async.scope {{ |s|\n            local := Arena.new()\n            other := Arena.new()\n            context.temp = local.asDyn(TempAllocator)\n            s.launch {{ async.yieldNow() }}\n            wipe(inout {passed})\n        }}\n    }}"
        )
    };
    let program = |passed: &str| {
        PROGRAM.replace("work :: fn() {", "wipe :: fn(inout a: Arena) { a.reset() }\n\nwork :: fn() {").replace("%BODY%", &body(passed))
    };
    let held = dark(&program("local"));
    assert!(held.contains("E369"), "{held}");
    let other = dark(&program("other"));
    assert!(other.starts_with("end\n"), "{other}");
}

/// What was joined no longer runs, so what it was handed may be reset; what was not, or was joined on one path only, may.
#[test]
fn a_reset_after_the_join_of_what_was_started_is_accepted() {
    let body = |after: &str| {
        format!(
            "    async.run {{\n        local := Arena.new()\n        context.temp = local.asDyn(TempAllocator)\n        async.scope {{ |s|\n            t := s.async {{ 1i64 }}\n            {after}\n        }}\n    }}"
        )
    };
    let reset = "context.temp.reset()";
    each(&[
        (body(&format!("println(f\"{{t.await()}}\")\n            {reset}")), "1\nend\n"),
        (body(&format!("{reset}\n            println(f\"{{t.await()}}\")")), "E369"),
        (body(&format!("s.launch {{ async.yieldNow() }}\n            println(f\"{{t.await()}}\")\n            {reset}")), "E369"),
    ]);
}

/// A helper that points a field at the arena a task holds is seen: the reset through the field is of either.
#[test]
fn what_a_helper_writes_into_an_argument_is_reset_with_it() {
    let program = |point: &str| {
        let body = format!(
            "    async.run {{\n        async.scope {{ |s|\n            local := Arena.new()\n            other := Arena.new()\n            context.temp = local.asDyn(TempAllocator)\n            s.launch {{ async.yieldNow() }}\n            h := H.{{ a = other.asDyn(TempAllocator) }}\n            {point}\n            h.a.reset()\n        }}\n    }}"
        );
        PROGRAM
            .replace("work :: fn() {", "H :: struct { a: Dyn(TempAllocator) }\npoint :: fn(inout h: H, a: Dyn(TempAllocator)) { h.a = a }\n\nwork :: fn() {")
            .replace("%BODY%", &body)
    };
    let redirected = dark(&program("point(inout h, local.asDyn(TempAllocator))"));
    assert!(redirected.contains("E369"), "{redirected}");
}

/// Detached tasks require a static, `Send + Sync` context and are cancelled and drained when `async.run` returns.
#[test]
fn detached_tasks_require_static_send_sync_and_drain_on_run_exit() {
    let runs = dark(&PROGRAM.replace(
        "%BODY%",
        "    async.run {\n        async.detach {\n            while !async.isCancelled() {\n                async.yieldNow()\n            }\n            println(f\"cancelled\")\n        }\n        async.yieldNow()\n        println(f\"main\")\n    }",
    ));
    assert!(runs.contains("main\ncancelled\nend\n"), "{runs}");

    let local_refused = dark(&PROGRAM.replace(
        "%BODY%",
        "    async.run {\n        local := Arena.new()\n        context.allocator = local.asDyn(Allocator)\n        async.detach {\n            _ = context.allocator\n        }\n    }",
    ));
    assert!(local_refused.contains("E366"), "{local_refused}");
}
