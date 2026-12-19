//! An `fn.ir`'s `Ptr(Context)` parameter is the context: its one, last parameter of that type, carried in the context
//! register. A plain `fn` has the context without writing it, so there a `Ptr(Context)` is ordinary data.

use std::process::Command;

// each callee compares the address it was given with the one that was passed, so a lost register is seen
const PROGRAM: &str = r#"use std.core.ptr.{ Ptr }
use std.context.{ Context }

got :: fn.ir(%want: i64, %ctx: Ptr(Context)) -> i64 {
    %a = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %eq = arith.cmpi eq, %a, %want : i64
    %r = arith.extui %eq : i1 to i64
    func.return %r : i64
}
@inline(.never)
indirect :: fn(f: fn(i64, Ptr(Context)) -> i64, want: i64, c: Ptr(Context)) -> i64 = f(want, c)

// a plain function: there the pointer is data and may stand anywhere
@inline(.never)
same :: fn(c: Ptr(Context), a: i64) -> i64 = if c.addr() != 0u64 { a } else { 0 }

main :: fn() -> i64 {
    c := Context.default()
    p := Ptr.of(c)
    want := p.addr().to(i64, .wrap)
    n: i64 = 0
    for i in 0..3000 {
        n += got(want, p) + indirect(got, want, p)
    }
    return n * 10 + same(p, 7)
}
"#;

fn dark(dir: &std::path::Path, name: &str, source: &str, args: &[&str]) -> String {
    let file = dir.join(name);
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

#[test]
fn the_context_reaches_an_fn_ir_and_is_checked_where_it_is_declared() {
    let dir = std::env::temp_dir().join(format!("dark-context-slot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "slot.dk", PROGRAM, &["--run", "main", mode]);
        assert!(said.trim() == "60007" || said.contains("Int(60007)"), "{mode}: {said}");
    }
    let binary = dir.join("slot.bin");
    let said = dark(&dir, "slot.dk", PROGRAM, &["--release", "-o", binary.to_str().unwrap()]);
    let status = Command::new(&binary).status().unwrap_or_else(|e| panic!("{e}: {said}"));
    assert_eq!(status.code(), Some(60007 % 256));
    let ir = "f :: fn.ir(%a: Ptr(Context), %b: Ptr(Context)) {\n    func.return\n}\n";
    let head = "use std.core.ptr.{ Ptr }\nuse std.context.{ Context }\n";
    let said = dark(&dir, "two.dk", &format!("{head}{ir}"), &[]);
    assert!(said.contains("E354"), "{said}");
    let ir = "f :: fn.ir(%ctx: Ptr(Context), %n: i64) {\n    func.return\n}\n";
    let said = dark(&dir, "first.dk", &format!("{head}{ir}"), &[]);
    assert!(said.contains("E355"), "{said}");
    // a C function has no context to hand over, one it builds itself included
    let source = format!(
        "{head}f :: fn.ir(%ctx: Ptr(Context)) {{\n    func.return\n}}\n@export(cc = .c)\ncb :: fn() {{\n    c := Context.default()\n    f(Ptr.of(c))\n}}\n"
    );
    let said = dark(&dir, "c.dk", &source, &[]);
    assert!(said.contains("E356"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}

// calls of every kind between the two reads: direct, through a function value, and through a `dyn`
const CURRENT: &str = r#"use std.context.{ currentContext }
use std.core.ptr.{ Ptr }
use std.core.dyn.{ Dyn }

Reads :: trait { at :: fn(in self) -> u64 }
S :: struct { n: i32 }
extend S: Reads { at :: fn(in self) -> u64 = currentContext().addr() }

@inline(.never)
direct :: fn() -> u64 = currentContext().addr()
@inline(.never)
through :: fn(f: fn() -> u64) -> u64 = f()

main :: fn() -> i64 {
    here := currentContext().addr()
    s := S.{ n = 1 }
    d := s.asDyn(Reads)
    n: i64 = 0
    for i in 0..3000 {
        if here != 0u64 && direct() == here && through(direct) == here && d.at() == here { n += 1 }
    }
    return n
}
"#;

#[test]
fn the_context_a_program_starts_with_reaches_every_call() {
    let dir = std::env::temp_dir().join(format!("dark-context-current-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "current.dk", CURRENT, &["--run", "main", mode]);
        assert!(said.trim() == "3000" || said.contains("Int(3000)"), "{mode}: {said}");
    }
    let binary = dir.join("current.bin");
    let said = dark(&dir, "current.dk", CURRENT, &["--release", "-o", binary.to_str().unwrap()]);
    let status = Command::new(&binary).status().unwrap_or_else(|e| panic!("{e}: {said}"));
    assert_eq!(status.code(), Some(3000 % 256));
    std::fs::remove_dir_all(&dir).ok();
}

// an allocator that only counts tells apart which context each call was given
const OVERRIDE: &str = r#"use std.context.{ Context }
use std.allocator.{ Allocator, HeapAllocator }
use std.core.dyn.{ Dyn }
use std.core.loc.{ Loc }

// hands out nothing: it only has to be told apart by how often it is asked
Count :: struct { n: i64 }
extend Count: Allocator {
    alloc :: fn(inout self, size: usize, align: Align, at: Loc = #loc) -> move Option([]u8) {
        self.n += 1
        return .none
    }
    resize :: fn(inout self, buf: move []u8, newSize: usize, align: Align, at: Loc = #loc) -> move ([]u8, bool) = (buf, false)
    free :: fn(inout self, buf: move []u8, align: Align) {}
}

@inline(.never)
ask :: fn() {
    a := context.allocator
    _ = a.alloc(u8)
}

early :: fn(x: inout Count, leave: bool) -> i64 {
    context.allocator = x.asDyn(Allocator)
    if leave {
        return 1
    }
    ask()
    return 2
}

Oops :: enum { bad }

failing :: fn() -> i32 ! Oops = .err(.bad)

fails :: fn(x: inout Count) -> i32 ! Oops {
    context.allocator = x.asDyn(Allocator)
    ask()
    n := failing()?
    return .ok(n)
}

pick :: fn(x: inout Count) -> i32 {
    v := {
        context.allocator = x.asDyn(Allocator)
        ask()
        seven: i32 = 7
        seven
    }
    return v
}

@inline(.always)
inlined :: fn(x: inout Count) {
    context.allocator = x.asDyn(Allocator)
    ask()
}

scoped :: fn() -> i64 {
    a := Count.{ n = 0 }
    b := Count.{ n = 0 }
    context.allocator = a.asDyn(Allocator)
    ask()                                   // a
    {
        context.allocator = b.asDyn(Allocator)
        ask()                               // b
    }
    ask()                                   // a
    if true { context.allocator = b.asDyn(Allocator); ask() }   // b
    ask()                                   // a
    for i in 0..3 {
        context.allocator = b.asDyn(Allocator)
        if i == 1 { continue }
        ask()                               // b twice
    }
    ask()                                   // a
    _ = early(&b, true)
    ask()                                   // a
    _ = early(&b, false)                     // b
    ask()                                   // a
    for i in 0..3 {
        context.allocator = b.asDyn(Allocator)
        ask()                               // b once
        break
    }
    ask()                                   // a
    _ = fails(&b)                           // b
    ask()                                   // a
    {
        context = Context.default()
        context.allocator = b.asDyn(Allocator)
        ask()                               // b
    }
    ask()                                   // a
    {
        context.allocator = b.asDyn(Allocator)
        defer ask()                         // b: before the context goes back
    }
    f := fn() { ask() }
    f()                                     // a
    {
        context.allocator = b.asDyn(Allocator)
        f()                                 // b
    }
    v := pick(&b)                           // b
    ask()                                   // a
    inlined(&b)                             // b
    ask()                                   // a
    _ = context.allocator.alloc(u8)         // a: through the variable itself
    saved := context                        // a copy as data
    {
        context.allocator = b.asDyn(Allocator)
        context = saved                     // a again, in this block
        ask()                               // a
    }
    match v {
        _ => context.allocator = b.asDyn(Allocator),   // a bare arm is a block of its own
    }
    ask()                                   // a
    return a.n * 10000 + b.n * 100 + v.to(i64, .wrap)
}

// the same at compile time, where the current context is the compiler's cell, and then again at run time
AT_COMPILE :: #run scoped()

main :: fn() -> i64 = if scoped() == AT_COMPILE { AT_COMPILE } else { 0 }
"#;

#[test]
fn assigning_the_context_lasts_for_its_block_however_it_is_left() {
    let dir = std::env::temp_dir().join(format!("dark-context-assign-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "assign.dk", OVERRIDE, &["--run", "main", mode]);
        assert!(said.trim() == "151207" || said.contains("Int(151207)"), "{mode}: {said}");
    }
    let binary = dir.join("assign.bin");
    let said = dark(&dir, "assign.dk", OVERRIDE, &["--release", "-o", binary.to_str().unwrap()]);
    let status = Command::new(&binary).status().unwrap_or_else(|e| panic!("{e}: {said}"));
    assert_eq!(status.code(), Some(151207 % 256));
    std::fs::remove_dir_all(&dir).ok();
}

// a heap that counts: what a container takes from it, it gives back to it, whatever `context` says by then
const CONTAINERS: &str = r#"use std.allocator.{ Allocator, HeapAllocator }
use std.core.dyn.{ Dyn }
use std.core.loc.{ Loc }
use std.core.ptr.{ Ptr }
use std.collections.{ Vec }
use std.string.{ String }
use std.collections.{ Dict }
use std.box.{ Box }

Counting :: struct { allocs: Ptr(i64), frees: Ptr(i64) }
extend Counting: Allocator {
    alloc :: fn(inout self, size: usize, align: Align, at: Loc = #loc) -> move Option([]u8) {
        unsafe { self.allocs.* = self.allocs.* + 1 }
        h := HeapAllocator.{}
        return h.alloc(size, align, at = at)
    }
    resize :: fn(inout self, buf: move []u8, newSize: usize, align: Align, at: Loc = #loc) -> move ([]u8, bool) {
        h := HeapAllocator.{}
        return h.resize(move buf, newSize, align, at = at)
    }
    free :: fn(inout self, buf: move []u8, align: Align) {
        unsafe { self.frees.* = self.frees.* + 1 }
        h := HeapAllocator.{}
        h.free(move buf, align)
    }
}

// one allocation each, made by whoever's context this is
fill :: fn() {
    v := Vec(i64).new()
    v.push(1)
    s := String.new()
    s.pushStr("hello")
    d := Dict(i32, i32).new()
    d.insert(1, 2)
    b := Box(i64).new(5)
}

main :: fn() -> i64 {
    allocs: i64 = 0
    frees: i64 = 0
    fill()                                  // the heap: not counted
    if allocs != 0 { return 1 }
    kept := Vec(i64).new()                  // made on the heap
    {
        counting := Counting.{ allocs = Ptr.of(allocs), frees = Ptr.of(frees) }
        context.allocator = counting.asDyn(Allocator)
        fill()
        kept.push(1)                        // grows where it was made
        if kept.len() != 1 { return 2 }
    }
    fill()
    return allocs * 100 + frees
}
"#;

#[test]
fn an_override_reaches_what_containers_are_made_from() {
    let dir = std::env::temp_dir().join(format!("dark-context-containers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "containers.dk", CONTAINERS, &["--run", "main", mode]);
        assert!(said.trim() == "404" || said.contains("Int(404)"), "{mode}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_contextless_function_needs_a_context_assigned_before_what_needs_one() {
    let dir = std::env::temp_dir().join(format!("dark-contextless-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let head = "use std.context.{ Context }\nuse std.collections.{ Vec }\n\nwork :: fn() -> i64 {\n    v := Vec(i64).new()\n    v.push(1)\n    return v.len().to(i64, .wrap)\n}\nplain :: fn() -> i64 = 10\n";
    let run = |body: &str| {
        let source = format!("{head}{body}\nmain :: fn() -> i64 = f()\n");
        dark(&dir, "none.dk", &source, &["--run", "main", "--no-jit"])
    };
    // wrong: before any context, after the block that gave one, reading it, and from a C function
    for body in [
        "@contextless\nf :: fn() -> i64 = work()",
        "@contextless\nf :: fn() -> i64 {\n    if true {\n        context = Context.default()\n        _ = work()\n    }\n    return work()\n}",
        "@contextless\nf :: fn() -> i64 {\n    context.allocator = Context.default().allocator\n    return 1\n}",
        "@export(cc = .c)\ncb :: fn() -> i64 = work()\nf :: fn() -> i64 = cb()",
    ] {
        let said = run(body);
        assert!(said.contains("E357"), "{body}: {said}");
        let checked = dark(&dir, "none.dk", &format!("{head}{body}\nmain :: fn() -> i64 = f()\n"), &["--check"]);
        // (a C function is lowered for the check; one that isn't contextless is not)
        assert!(checked.contains("E357"), "--check {body}: {checked}");
    }
    // right: what needs none, after assigning one, in a C function, and as a function value
    for (body, result) in [
        ("@contextless\nf :: fn() -> i64 = plain()", 10),
        ("@contextless\nf :: fn() -> i64 {\n    context = Context.default()\n    return work() + work()\n}", 2),
        ("@export(cc = .c)\ncb :: fn() -> i64 {\n    context = Context.default()\n    return work()\n}\nf :: fn() -> i64 = cb() + work()", 2),
        ("@contextless\ng :: fn() -> i64 = 7\nf :: fn() -> i64 {\n    h := g\n    return h()\n}", 7),
    ] {
        let said = run(body);
        assert!(said.trim() == result.to_string() || said.contains(&format!("Int({result})")), "{body}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

// values of a `@contextless fn` type are called without a context, and a named one goes into a plain `fn` wrapped
const TYPED: &str = r#"use std.context.{ Context }
use std.collections.{ Vec }

Handler :: struct { run: @contextless fn(i64) -> i64, raw: @contextless fn.thin(i64) -> i64 }

@contextless
double :: fn(n: i64) -> i64 = n * 2

work :: fn(n: i64) -> i64 {
    v := Vec(i64).new()
    v.push(n)
    return v.len().to(i64, .wrap)
}

// no context: it may call what its own type says is contextless
@contextless
apply :: fn(f: @contextless fn(i64) -> i64, n: i64) -> i64 = f(n)

// an ordinary slot takes a contextless function through a wrapper
plain :: fn(f: fn(i64) -> i64, n: i64) -> i64 = f(n)

@contextless
onEvent :: fn() -> i64 {
    h := Handler.{ run = double, raw = double }
    r := h.run(1) + h.raw(2) + apply(double, 3) + apply(h.run, 4)
    context = Context.default()
    return r + plain(double, 5) + plain(work, 6) + work(1)
}

main :: fn() -> i64 = onEvent()
"#;

#[test]
fn a_contextless_function_type_is_called_without_a_context() {
    let dir = std::env::temp_dir().join(format!("dark-contextless-type-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "typed.dk", TYPED, &["--run", "main", mode]);
        assert!(said.trim() == "32" || said.contains("Int(32)"), "{mode}: {said}");
    }
    let binary = dir.join("typed.bin");
    let said = dark(&dir, "typed.dk", TYPED, &["--release", "-o", binary.to_str().unwrap()]);
    let status = Command::new(&binary).status().unwrap_or_else(|e| panic!("{e}: {said}"));
    assert_eq!(status.code(), Some(32));
    // nothing else converts: a function that has the context, a value of the contextless type into a plain slot, and a
    // thin pointer, which is the function itself
    let head = "@contextless\ndouble :: fn(n: i64) -> i64 = n * 2\nwork :: fn(n: i64) -> i64 = n\ntake :: fn(f: @contextless fn(i64) -> i64) -> i64 = f(1)\nplain :: fn(f: fn(i64) -> i64) -> i64 = f(1)\n";
    for body in [
        "return take(work)",
        "h: @contextless fn(i64) -> i64 = double\n    return plain(h)",
        "h: fn.thin(i64) -> i64 = double\n    return h(1)",
    ] {
        let source = format!("{head}main :: fn() -> i64 {{\n    {body}\n}}\n");
        let said = dark(&dir, "wrong.dk", &source, &["--check"]);
        assert!(said.contains("E270"), "{body}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

// a closure wanted as a `@contextless fn` is one, its types written or not, and is checked as a contextless function
const CLOSURES: &str = r#"use std.context.{ Context }
use std.collections.{ Vec }

work :: fn(n: i64) -> i64 {
    v := Vec(i64).new()
    v.push(n)
    return v.len().to(i64, .wrap)
}

@contextless
apply :: fn(f: @contextless fn(i64) -> i64, n: i64) -> i64 = f(n)

@contextless
start :: fn() -> i64 {
    k: i64 = 100
    captured: @contextless fn(i64) -> i64 = fn(x: i64) -> i64 = x + k
    thin: @contextless fn.thin(i64) -> i64 = fn(x: i64) -> i64 = x * 2
    assigns: @contextless fn(i64) -> i64 = fn(x: i64) -> i64 {
        context = Context.default()
        return work(x) + work(x)
    }
    return apply({ |x| x + 1 }, 1) + apply({ |x: i64| x + 2 }, 1) + captured(1) + thin(5) + apply(assigns, 9) + apply(captured, 2)
}

main :: fn() -> i64 = start()
"#;

#[test]
fn a_closure_of_a_contextless_type_is_given_no_context() {
    let dir = std::env::temp_dir().join(format!("dark-contextless-closure-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "closures.dk", CLOSURES, &["--run", "main", mode]);
        assert!(said.trim() == "220" || said.contains("Int(220)"), "{mode}: {said}");
    }
    let wrong = "make :: fn(n: i64) -> i64 {\n    v := Vec(i64).new()\n    v.push(n)\n    return n\n}\n@contextless\nstart :: fn() -> i64 {\n    f: @contextless fn(i64) -> i64 = fn(x: i64) -> i64 = make(x)\n    return f(1)\n}\nmain :: fn() -> i64 = start()\n";
    let said = dark(&dir, "wrong.dk", &format!("use std.collections.{{ Vec }}\n{wrong}"), &["--check"]);
    assert!(said.contains("E357"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}

// values ride along with the context, the newest of a type found first, and a C callback gets them back
const USER_DATA: &str = r#"use std.context.{ Context }
use std.any.{ AnyView }
use std.core.ptr.{ Ptr }

Request :: struct { id: i64 }

// the newest `Request` and the newest `i32`, as one number
seen :: fn() -> i64 {
    n: i64 = 0
    if context.user.find(Request) is .some(r) { n = r.id * 100 }
    if context.user.find(i32) is .some(v) { n += v.to(i64, .wrap) }
    return n
}

@export(cc = .c)
onEvent :: fn(data: Ptr(u8)) -> i64 {
    context = unsafe { Context.fromUserData(data) }
    return seen()
}

outer :: fn() -> i64 {
    info := Request.{ id = 7 }
    prev := context.user
    context.user = prev.with(AnyView.of(info))
    a := seen()                                     // 700
    b: i64 = 0
    {
        number: i32 = 42
        mid := context.user
        context.user = mid.with(AnyView.of(number))
        second := Request.{ id = 8 }
        top := context.user
        context.user = top.with(AnyView.of(second))
        b = seen() + onEvent(context.asUserData())  // 842 twice
    }
    return a + b * 1000 + seen() * 10000000         // and 700 again
}

main :: fn() -> i64 = if seen() == 0 { outer() } else { -1 }
"#;

const SELF_LINK: &str = r#"use std.context.{ Context }
use std.any.{ AnyView }

// the second link is made from the field it is assigned to, so it would point at itself
main :: fn() -> i64 {
    a: i64 = 1
    b: i64 = 2
    context.user = context.user.with(AnyView.of(a))
    context.user = context.user.with(AnyView.of(b))
    return if context.user.find(i32) is .some(_) { 1 } else { 0 }
}
"#;

#[test]
fn user_data_rides_along_with_the_context() {
    let dir = std::env::temp_dir().join(format!("dark-context-user-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "user.dk", USER_DATA, &["--run", "main", mode]);
        assert!(said.trim() == "7001684700" || said.contains("Int(7001684700)"), "{mode}: {said}");
    }
    let said = dark(&dir, "link.dk", SELF_LINK, &["--run", "main", "--no-jit"]);
    assert!(said.contains("points at itself"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}

// the logger and the panic handler are the context's: what is set there is used, until the block is left
const LOGGING: &str = r#"use std.context.{ Context }
use std.logger.{ LogLevel }
use std.core.fmt.{ Text }
use std.core.loc.{ Loc }
use std.io.{ eprintln }

mine :: fn(level: LogLevel, message: Text, at: Loc) {
    eprintln(f"[{level.label()}]")
    eprintln(message)
}

report :: fn(message: str, at: Loc) {
    eprintln(f"handler saw: {message}")
    context.logger.error("from the handler")
}

work :: fn(n: i64) {
    context.logger.debug(f"debug {n}")
    context.logger.info(f"info {n}")
    context.logger.warn("plain warn")
}

@contextless
quiet :: fn() {
    panic("no context here")
}

main :: fn() -> i64 {
    work(1)
    {
        context.logger.level = .debug
        work(2)
        context.logger.write = mine
        context.logger.error(f"custom {3}")
    }
    work(4)
    context.panicHandler = report
    panic("boom")
}
"#;

#[test]
fn logging_and_panics_go_where_the_context_says() {
    let dir = std::env::temp_dir().join(format!("dark-context-log-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let said_first = "info: info 1\nwarning: plain warn\ndebug: debug 2\ninfo: info 2\nwarning: plain warn\n[error]\ncustom 3\ninfo: info 4\nwarning: plain warn\nhandler saw: boom\nerror: from the handler\npanic: boom";
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "log.dk", LOGGING, &["--run", "main", mode]);
        assert!(said.starts_with(said_first), "{mode}: {said}");
    }
    // a handler that panics is not run again, and a contextless function has none to run
    let body = "again :: fn(message: str, at: Loc) {\n    panic(\"inside the handler\")\n}\n";
    let head = "use std.context.{ Context }\nuse std.core.loc.{ Loc }\n";
    let said = dark(&dir, "twice.dk", &format!("{head}{body}main :: fn() -> i64 {{\n    context.panicHandler = again\n    panic(\"first\")\n}}\n"), &["--run", "main", "--no-jit"]);
    assert!(said.starts_with("panic: inside the handler"), "{said}");
    let none = "@contextless\nquiet :: fn() -> i64 {\n    panic(\"no context\")\n}\nmain :: fn() -> i64 = quiet()\n";
    let said = dark(&dir, "none.dk", none, &["--run", "main", "--no-jit"]);
    assert!(said.starts_with("panic: no context"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A release build calls the context's allocator directly: the handle stored by the assignment is the one read back after other calls
/// (`forward-context`), so `devirt` sees which allocator it is.
#[test]
fn a_release_build_calls_the_context_allocator_directly() {
    let dir = std::env::temp_dir().join(format!("dark-forward-context-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(
        &file,
        r#"use std.core.base
use std.core.ops
use std.core.dyn.{ Dyn }
use std.core.mem.{ Align }
use std.allocator.{ Allocator }
use std.arena.{ Arena }
use std.context.{ context }
use std.io.{ println }

@inline(never)
other :: fn() { println("other") }

main :: fn() -> i32 {
    arena := Arena.new()
    context.allocator = arena.asDyn(Allocator)
    other()
    a: Option(Slice(u8)) = context.allocator.alloc(64usize, Align.of(u8))
    if a is .some(b) { println(f"{b.len()}") }
    other()
    c: Option(Slice(u8)) = context.allocator.alloc(32usize, Align.of(u8))
    if c is .some(d) { println(f"{d.len()}") }
    return 0
}
"#,
    )
    .unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let run = |extra: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", "--release"])
            .args(extra)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
    };
    let said = run(&[]);
    assert!(said.starts_with("other\n64\nother\n32\n"), "{said}");
    let ir = run(&["--dump-ir"]);
    let main = &ir[ir.find("func.func @\"main").expect("main")..];
    let main = &main[..main.find("\n}").expect("end of main")];
    // slot 0 of the allocator is `alloc`
    assert!(!main.lines().any(|l| l.contains("dyn.call") && l.contains("\"Allocator") && l.contains("\"[0]")), "{main}");
    std::fs::remove_dir_all(&dir).ok();
}
