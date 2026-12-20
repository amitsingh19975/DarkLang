//! Closures: what stays in its function borrows and allocates nothing, what leaves must own what it captured, and what owns
//! drops it exactly once. Every program runs interpreted and compiled, with leaks reported.

use std::process::Command;

fn dark(source: &str) -> Vec<String> {
    static RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dark-closures-{}-{run}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let said = ["--no-jit", "--jit-eager"]
        .into_iter()
        .map(|mode| {
            let out = Command::new(env!("CARGO_BIN_EXE_dark"))
                .arg(&file)
                .args(["--lib-dir", lib, "--run", "main", mode])
                .env("DARK_CHECK_LEAKS", "1")
                .current_dir(&dir)
                .output()
                .unwrap();
            format!("{:?}\n", out.status.code()) + &String::from_utf8_lossy(&out.stdout) + &String::from_utf8_lossy(&out.stderr)
        })
        .collect();
    std::fs::remove_dir_all(&dir).ok();
    said
}

/// Both runs exit well, say `lines` first, and report no leak or bad free.
fn says(source: &str, lines: &str) {
    for out in dark(source) {
        assert!(out.starts_with(&format!("Some(0)\n{lines}")), "{source}\n{out}");
        assert!(!out.contains("never freed") && !out.contains("bad free:"), "{source}\n{out}");
    }
}

const HEAD: &str = "use std.core.base\nuse std.core.ops\nuse std.core.index\nuse std.collections.vec.{ Vec }\nuse std.collections.{ Dict }\nuse std.io.{ println }\nthread :: use std.thread\n";

#[test]
fn a_closure_that_stays_borrows_however_it_is_written() {
    for closure in ["{ v.len() }", "{ [in v] v.len() }", "fn() = v.len()", "move { v.len() }", "{ [move v] v.len() }"] {
        says(
            &format!("{HEAD}main :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    f: fn() -> usize = {closure}\n    println(f\"{{f()}}\")\n    println(f\"{{f()}}\")\n    return 0\n}}\n"),
            "3\n3\n",
        );
    }
    // a copied value, and one passed straight to a call
    says(
        &format!("{HEAD}apply :: fn(f: fn(i64) -> i64) -> i64 = f(1)\nmain :: fn() -> i64 {{\n    n := 5i64\n    h: fn() -> i64 = move {{ n + 1i64 }}\n    println(f\"{{h()}}\")\n    println(f\"{{apply({{ |x| x + n }})}}\")\n    return 0\n}}\n"),
        "6\n6\n",
    );
}

#[test]
fn what_a_closure_owns_is_dropped_once_wherever_it_goes() {
    // out of its function, held by a struct; and as a `some fn`, also seen as a `fn` and moved into one
    says(
        &format!("{HEAD}View :: struct {{ f: fn() -> usize }}\nmake :: fn() -> View {{\n    v: [..]i64 = [1, 2, 3, 4]\n    return View.{{ f = move {{ v.len() }} }}\n}}\nmain :: fn() -> i64 {{\n    t := make()\n    println(f\"{{t.f()}}\")\n    return 0\n}}\n"),
        "4\n",
    );
    says(
        &format!("{HEAD}make :: fn() -> some fn() -> usize {{\n    v: [..]i64 = [1, 2, 3]\n    return move {{ v.len() }}\n}}\napply :: fn(f: fn() -> usize) -> usize = f()\nmain :: fn() -> i64 {{\n    s := make()\n    println(f\"{{s()}} {{apply(s)}}\")\n    t: fn() -> usize = s\n    println(f\"{{t()}}\")\n    return 0\n}}\n"),
        "3 3\n3\n",
    );
    // into a thread, among other captures
    says(
        &format!("{HEAD}main :: fn() -> i64 {{\n    owned := Dict(i64, i64).new()\n    _ = owned.insert(1i64, 99i64)\n    bias: i64 = 1\n    h := thread.spawn(move {{ (owned.get(1i64) ?? 0i64) + bias }})\n    println(f\"{{h.join()}}\")\n    return 0\n}}\n"),
        "100\n",
    );
}

/// A struct field declared `in` only borrows the closure: dropping the struct leaves it to its owner.
#[test]
fn a_field_that_borrows_a_closure_does_not_drop_it() {
    says(
        &format!("{HEAD}Holds :: struct {{ f: in fn() -> usize }}\nkeep :: fn(f: fn() -> usize) -> usize {{\n    h := Holds.{{ f = f }}\n    return h.f()\n}}\nmain :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    g: fn() -> usize = move {{ v.len() }}\n    println(f\"{{keep(g)}}\")\n    println(f\"{{g()}}\")\n    return 0\n}}\n"),
        "3\n3\n",
    );
}
