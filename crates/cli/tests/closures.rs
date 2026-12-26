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
/// Without `in`, storing a borrowed `in` parameter into an owning struct field is refused.
#[test]
fn a_field_that_borrows_a_closure_does_not_drop_it() {
    says(
        &format!("{HEAD}Holds :: struct {{ f: in fn() -> usize }}\nkeep :: fn(f: fn() -> usize) -> usize {{\n    h := Holds.{{ f = f }}\n    return h.f()\n}}\nmain :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    g: fn() -> usize = move {{ v.len() }}\n    println(f\"{{keep(g)}}\")\n    println(f\"{{g()}}\")\n    return 0\n}}\n"),
        "3\n3\n",
    );
    let moved = dark(&format!(
        "{HEAD}Holds :: struct {{ f: fn() -> usize }}\nkeep :: fn(f: fn() -> usize) -> usize {{\n    h := Holds.{{ f = f }}\n    return h.f()\n}}\nmain :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    g: fn() -> usize = move {{ v.len() }}\n    println(f\"{{keep(g)}}\")\n    return 0\n}}\n"
    ));
    assert!(moved[0].contains("cannot move out of borrowed parameter `f`"), "{}", moved[0]);
}

/// A borrowing closure objects when what it borrows ends (drop at block end, move, reset),
/// but allows reads and writes to the borrowed local while it is live.
#[test]
fn a_borrowing_closure_objects_when_what_it_borrows_ends() {
    // dropped at end of `if` block while outer `f` still borrows it
    let block_drop = dark(&format!(
        "{HEAD}main :: fn() -> i64 {{\n    a: usize = 0\n    f: fn() -> usize = {{ a }}\n    if true {{\n        v: [..]i64 = [1, 2, 3]\n        f = {{ v.len() }}\n    }}\n    println(f\"{{f()}}\")\n    return 0\n}}\n"
    ));
    assert!(block_drop[0].contains("E176"), "{}", block_drop[0]);

    // moved while `f` still borrows it
    let moved = dark(&format!(
        "{HEAD}consume :: fn(move v: [..]i64) {{}}\nmain :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    f: fn() -> usize = {{ v.len() }}\n    consume(v)\n    println(f\"{{f()}}\")\n    return 0\n}}\n"
    ));
    assert!(moved[0].contains("E324"), "{}", moved[0]);

    // arena reset while `f` borrows a Vec allocated from it
    let reset = dark(&format!(
        "{HEAD}use std.core.dyn.{{ Dyn }}\nuse std.allocator.{{ Allocator }}\nuse std.arena.{{ Arena }}\nuse std.context.{{ context }}\nmain :: fn() -> i64 {{\n    arena := Arena.new()\n    context.allocator = arena.asDyn(Allocator)\n    v := Vec(i64).new()\n    v.push(7)\n    f: fn() -> usize = {{ v.len() }}\n    arena.reset()\n    println(f\"{{f()}}\")\n    return 0\n}}\n"
    ));
    assert!(reset[0].contains("E176"), "{}", reset[0]);

    // reads and writes to the borrowed local are allowed
    says(
        &format!("{HEAD}main :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    f: fn() -> usize = {{ v.len() }}\n    v.push(4)\n    println(f\"{{v.len()}} {{f()}}\")\n    a: i64 = 10\n    g: fn() -> i64 = {{ a }}\n    a = 20\n    println(f\"{{g()}}\")\n    return 0\n}}\n"),
        "4 4\n20\n",
    );
}

/// A consuming `move f: fn.once()` whose body moves a capture out drops it once when called,
/// drops it when never called, and drops it on the branch that did not move it.
#[test]
fn a_consuming_closure_drops_each_capture_once() {
    says(
        &format!(
            "{HEAD}consume :: fn(move v: [..]i64) -> usize = v.len()\nrun :: fn(do_call: bool, move f: fn.once() -> usize) -> usize {{\n    if do_call {{ return f() }}\n    return 0\n}}\nmain :: fn() -> i64 {{\n    v1: [..]i64 = [1, 2, 3]\n    println(f\"{{run(true, move {{ consume(v1) }})}}\")\n    v2: [..]i64 = [1, 2, 3, 4]\n    println(f\"{{run(false, move {{ consume(v2) }})}}\")\n    v3: [..]i64 = [1, 2]\n    println(f\"{{run(true, move {{ if true {{ v3.len() }} else {{ consume(v3) }} }})}}\")\n    return 0\n}}\n"
        ),
        "3\n0\n2\n",
    );
}

/// Escaping closures copy `Copy` captures and own `[v = expr]` init-captures; non-escaping closures
/// borrow variables written after creation or in the body, and copy small read-only `Copy` captures.
#[test]
fn escaping_copy_and_init_captures_and_non_escaping_policy() {
    // escaping implicit `i64` capture and `[v = v.clone()]` init-capture as `fn()`
    says(
        &format!(
            "{HEAD}makeNum :: fn() -> fn() -> i64 {{\n    n: i64 = 41\n    return {{ n + 1 }}\n}}\nmakeClone :: fn() -> fn() -> usize {{\n    v: [..]i64 = [1, 2, 3]\n    return {{ [v = v.clone()] v.len() }}\n}}\nmain :: fn() -> i64 {{\n    f := makeNum()\n    g := makeClone()\n    println(f\"{{f()}} {{g()}}\")\n    return 0\n}}\n"
        ),
        "42 3\n",
    );
    // non-escaping: variable written after creation stays by-ref; body-mutated stays by-ref; large Copy stays by-ref
    says(
        &format!(
            "{HEAD}Big :: struct {{ a: i64, b: i64, c: i64, d: i64 }}\napply :: fn(f: inout fn() -> i64) -> i64 = f()\nmain :: fn() -> i64 {{\n    a: i64 = 10\n    g: fn() -> i64 = {{ a }}\n    a = 25\n    big := Big.{{ a = 1, b = 2, c = 3, d = 4 }}\n    h: fn() -> i64 = {{ big.a + big.d }}\n    mut_n: i64 = 0\n    _ = apply({{ mut_n = mut_n + 7; mut_n }})\n    println(f\"{{g()}} {{h()}} {{mut_n}}\")\n    return 0\n}}\n"
        ),
        "25 5 7\n",
    );
}

/// Body shorthands `in v` / `inout v` act like `[in v]` / `[inout v]` for outer captures.
#[test]
fn body_shorthands_in_and_inout_borrow_outer_captures() {
    says(
        &format!(
            "{HEAD}apply :: fn(f: inout fn() -> usize) -> usize = f()\nmain :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    w: [..]i64 = [4, 5]\n    f: fn() -> usize = move {{ in v.len() + w.len() }}\n    println(f\"{{f()}} {{v.len()}}\")\n    x: usize = 10\n    _ = apply(move {{ inout x = x + 5; x }})\n    println(f\"{{x}}\")\n    return 0\n}}\n"
        ),
        "5 3\n15\n",
    );
}

/// `v.clone()` on an outer variable inside a closure body (including `a := v.clone()`)
/// bubbles up to an owned init-capture so the closure can escape and be called repeatedly.
#[test]
fn clone_in_closure_body_bubbles_to_capture_list() {
    says(
        &format!(
            "{HEAD}makeBind :: fn() -> fn() -> usize {{\n    v: [..]i64 = [1, 2, 3]\n    return {{ a := v.clone(); return a.len() }}\n}}\nmakeInline :: fn() -> fn() -> usize {{\n    v: [..]i64 = [10, 20, 30, 40]\n    return {{ v.clone().len() }}\n}}\nmain :: fn() -> i64 {{\n    f := makeBind()\n    g := makeInline()\n    println(f\"{{f()}} {{f()}} {{g()}} {{g()}}\")\n    return 0\n}}\n"
        ),
        "3 3 4 4\n",
    );
}

/// A non-escaping `move` closure (passed to an `in` parameter or only called locally) keeps its
/// environment on the stack with zero heap allocation, and still drops its owned captures once.
#[test]
fn non_escaping_move_closure_uses_stack_env_without_alloc() {
    let src = format!(
        "{HEAD}apply :: fn(f: fn() -> usize) -> usize = f()\nmain :: fn() -> i64 {{\n    n: usize = 5\n    v: [..]i64 = [1, 2, 3]\n    w: [..]i64 = [10, 20, 30, 40]\n    a := apply(move {{ n + 1 }})\n    b := apply(move {{ v.len() }})\n    f: fn() -> usize = move {{ w.len() }}\n    println(f\"{{a}} {{b}} {{f()}}\")\n    return 0\n}}\n"
    );
    says(&src, "6 3 4\n");
    let dir = std::env::temp_dir().join(format!("dark-closures-noalloc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, &src).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg("--dump-ir")
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
        .current_dir(&dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let ir = String::from_utf8_lossy(&out.stdout);
    let main_ir: String = ir
        .lines()
        .skip_while(|l| !l.starts_with("func.func @\"main"))
        .take_while(|l| !l.starts_with('}'))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!main_ir.contains("memref.alloc"), "non-escaping move closure heap-allocated:\n{main_ir}");
}

/// A non-escaping closure called unconditionally once on every path drops its by-value captures
/// inside its own body and needs no `drop_glue` or `$drop` hook; one with an early-return path
/// keeps its drop hook so the uncalled path still frees its captures.
#[test]
fn single_call_closure_drops_in_body_without_drop_glue() {
    let src = format!(
        "{HEAD}early :: fn(bail: bool) -> usize {{\n    v: [..]i64 = [1, 2, 3, 4]\n    f: fn() -> usize = move {{ v.len() }}\n    if bail {{ return 0 }}\n    return f()\n}}\nmain :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    f: fn() -> usize = move {{ v.len() }}\n    println(f\"{{f()}} {{early(true)}} {{early(false)}}\")\n    return 0\n}}\n"
    );
    says(&src, "3 0 4\n");
    let dir = std::env::temp_dir().join(format!("dark-closures-once-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, &src).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg("--dump-ir")
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
        .current_dir(&dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let ir = String::from_utf8_lossy(&out.stdout);
    let main_ir: String = ir
        .lines()
        .skip_while(|l| !l.starts_with("func.func @\"main"))
        .take_while(|l| !l.starts_with('}'))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !main_ir.contains("drop_glue") && !main_ir.contains("memref.alloc"),
        "called-once closure emitted drop_glue or heap alloc:\n{main_ir}"
    );
}

/// `fn.once(...)` is consumed on call (`E324` on a second call), accepts `fn(...)` and `fn.thin(...)`
/// via one-way coercion, refuses coercing back to `fn(...)`, and works across `Option`, `Result`,
/// and `iter.onceWith`.
#[test]
fn fn_once_type_enforces_single_call_coercions_and_stdlib_apis() {
    says(
        &format!(
            "{HEAD}use std.core.option.{{ Option }}\nuse std.core.result.{{ Result }}\nuse std.core.iter.{{ onceWith }}\napplyOnce :: fn(f: move fn.once(i64) -> i64) -> i64 = f(10)\naddOne :: fn(x: i64) -> i64 = x + 1\nmain :: fn() -> i64 {{\n    v: [..]i64 = [1, 2, 3]\n    f: fn.once() -> usize = move {{ v.len() }}\n    n := f()\n    a := applyOnce(addOne)\n    g: fn(i64) -> i64 = {{ |x: i64| x + 2 }}\n    b := applyOnce(move g)\n    opt: Option(i64) = .some(5)\n    c := opt.map({{ |x: i64| x * 3 }}).unwrapOrElse({{ 0 }})\n    res: Result(i64, i64) = .ok(7)\n    d := res.andThen({{ |x: i64| Result(i64, i64).ok(x + 1) }}).unwrapOrElse({{ |e: i64| e }})\n    it := onceWith({{ 42i64 }})\n    e1 := it.next().unwrapOr(0)\n    e2 := it.next().unwrapOr(0)\n    println(f\"{{n}} {{a}} {{b}} {{c}} {{d}} {{e1}} {{e2}}\")\n    return 0\n}}\n"
        ),
        "3 11 12 15 8 42 0\n",
    );
    // Calling a `fn.once` twice is E324 (use of moved value)
    for twice in dark(&format!(
        "{HEAD}main :: fn() -> i64 {{\n    f: fn.once() -> i64 = {{ 1 }}\n    a := f()\n    b := f()\n    return a + b\n}}\n"
    )) {
        assert!(twice.contains("E324"), "calling fn.once twice should be E324:\n{twice}");
    }
    // Passing a `fn.once` where a multi-call `fn` is expected is refused
    for wrong in dark(&format!(
        "{HEAD}takeMany :: fn(f: fn() -> i64) -> i64 = f() + f()\nmain :: fn() -> i64 {{\n    f: fn.once() -> i64 = {{ 1 }}\n    return takeMany(f)\n}}\n"
    )) {
        assert!(wrong.contains("E270"), "passing fn.once to fn should be E270:\n{wrong}");
    }
}

#[test]
fn closure_reassigned_before_local_ends_is_allowed() {
    let source = format!(
        "{HEAD}main :: fn() -> i64 {{\n\
    f: fn() -> usize = {{ 0usize }}\n\
    acc: usize = 0\n\
    if true {{\n\
        v: [..]i64 = [1, 2, 3]\n\
        f = {{ v.len() }}\n\
        acc += f()\n\
        f = {{ 42usize }}\n\
    }}\n\
    acc += f()\n\
    println(f\"{{acc}}\")\n\
    return 0\n\
}}\n"
    );
    for out in dark(&source) {
        assert!(out.starts_with("Some(0)\n45\n"), "reassigned closure should compile and print 45:\n{out}");
    }
}

#[test]
fn borrowing_closure_outliving_block_local_inout_scalar_is_refused() {
    let source = format!(
        "{HEAD}main :: fn() -> i64 {{\n\
    f: fn() -> i64 = {{ 0i64 }}\n\
    if true {{\n\
        x: i64 = 10\n\
        f = {{ [inout x] x += 1; return x }}\n\
    }}\n\
    println(f\"{{f()}}\")\n\
    return 0\n\
}}\n"
    );
    for out in dark(&source) {
        assert!(out.contains("E372"), "closure outliving block-local inout scalar should be E372:\n{out}");
    }
}

#[test]
fn closure_growing_outer_temp_vec_inside_temp_scope_is_refused_but_reading_is_allowed() {
    let bad = format!(
        "{HEAD}use std.context.{{ context, tempScope }}\n\
main :: fn() -> i64 {{\n\
    tempScope {{\n\
        context.allocator = context.temp\n\
        v := Vec(i64).new()\n\
        v.push(1)\n\
        f: fn() = {{ [inout v] v.push(2) }}\n\
        tempScope {{\n\
            f()\n\
        }}\n\
        println(f\"{{v.len()}}\")\n\
    }}\n\
    return 0\n\
}}\n"
    );
    for out in dark(&bad) {
        assert!(out.contains("E371"), "closure growing outer temp Vec inside tempScope should be E371:\n{out}");
    }
    let good = format!(
        "{HEAD}use std.context.{{ context, tempScope }}\n\
main :: fn() -> i64 {{\n\
    tempScope {{\n\
        context.allocator = context.temp\n\
        v := Vec(i64).new()\n\
        v.push(10)\n\
        f: fn() -> usize = {{ v.len() }}\n\
        n := tempScope {{\n\
            f()\n\
        }}\n\
        println(f\"{{n}}\")\n\
    }}\n\
    return 0\n\
}}\n"
    );
    for out in dark(&good) {
        assert!(out.starts_with("Some(0)\n1\n"), "read-only closure over outer temp Vec in tempScope should pass:\n{out}");
    }
}

#[test]
fn field_level_closure_capture_allows_disjoint_field_mutation() {
    let good = format!(
        "{HEAD}Pair :: struct {{ a: Vec(i64), b: Vec(i64) }}\n\
main :: fn() -> i64 {{\n\
    p := Pair.{{ a = [1, 2, 3], b = [10, 20] }}\n\
    f: fn() -> usize = {{ p.a.len() }}\n\
    p.b.push(30)\n\
    println(f\"{{f()}} {{p.b.len()}}\")\n\
    return 0\n\
}}\n"
    );
    for out in dark(&good) {
        assert!(out.starts_with("Some(0)\n3 3\n"), "disjoint field mutation while closure borrows p.a should pass:\n{out}");
    }
    let bad = format!(
        "{HEAD}Pair :: struct {{ a: Vec(i64), b: Vec(i64) }}\n\
main :: fn() -> i64 {{\n\
    f: fn() -> usize = {{ 0usize }}\n\
    if true {{\n\
        p := Pair.{{ a = [1, 2, 3], b = [10, 20] }}\n\
        f = {{ p.a.len() }}\n\
    }}\n\
    println(f\"{{f()}}\")\n\
    return 0\n\
}}\n"
    );
    for out in dark(&bad) {
        assert!(out.contains("E176") || out.contains("E372"), "closure borrowing p.a outliving p should be refused:\n{out}");
    }
}
