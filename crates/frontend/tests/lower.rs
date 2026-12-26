//! Lowering checked bodies to DIL (frontend-arch.md section 10), against the real `core` library: what is lowered runs on the
//! VM, and what isn't lowered yet says so, where it is.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

/// `src` (with `use std.core.base`) lowered from its `main`, run on the VM: what `main` returns, or the error.
fn run(src: &str, args: &[Value]) -> Result<Value, String> {
    lowered(src).and_then(|(built, main)| {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_built(&built).map_err(|e| format!("loads: {e}"))?;
        vm.call(&main, args)
    })
}

/// `src` lowered from its `main`: the module, and `main`'s name in it.
fn lowered(src: &str) -> Result<(dark_lang_dil::builder::Built, String), String> {
    lowered_in(src).map(|(built, main, _)| (built, main))
}

/// `lowered`, with the front end it ran in (what it ran at compile time).
fn lowered_in(src: &str) -> Result<(dark_lang_dil::builder::Built, String, Frontend), String> {
    let (lowered, report) = lowered_reporting(src);
    let (built, main, fe) = lowered?;
    assert!(report.is_empty(), "{report}");
    Ok((built, main, fe))
}

/// `src` lowered from its `main`, and what was reported on the way (a lowering that failed says why, with the report).
fn lowered_reporting(src: &str) -> (Result<(dark_lang_dil::builder::Built, String, Frontend), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    // the program is built to be run: its compile-time code may call C
    fe.allow_project_code();
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", format!("use std.core.base\n{src}"));
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("a main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return (Err(format!("{e}\n{report}")), report),
    };
    let main = lowered.roots[0].1.clone();
    (Ok((lowered.built, main, fe)), report)
}

#[test]
fn locals_calls_and_operators_run() {
    let got = run(
        "twice :: fn(x: i32) -> i32 = x + x
main :: fn() -> i32 {
    a: i32 = 40
    b := twice(1)
    return a + b
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn parameters_negation_and_methods() {
    let got = run(
        "extend i32 {
    triple :: fn(self) -> i32 = self + self + self
}
main :: fn(n: i32) -> i32 {
    m := 0 - n
    k: i32 = -2
    return m.triple() * k
}
",
        &[Value::Int(5)],
    );
    assert_eq!(got, Ok(Value::Int(30)));
}

#[test]
fn inline_ir_in_the_program() {
    let got = run(
        "addThree :: fn(a: i32) -> i32 {
    return #ir(%three = 3i32) -> i32 {
        %r = arith.addi %a, %three : i32
        scf.yield %r : i32
    }
}
main :: fn() -> i32 = addThree(39)
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn an_overflow_stops_the_program() {
    let got = run("bump :: fn(x: i32) -> i32 = x + 1\nmain :: fn() -> i32 = bump(2147483647)\n", &[]);
    let error = got.expect_err("it overflows");
    assert!(error.contains("integer overflow: 2147483647 + 1"), "{error}");
}

/// A generic body is checked again for each instance it is lowered for, with its binders' types (section 19): `-n` is the
/// library's `0 - a`, `%` binds `intSpec(a.Type).bits` (computed per instance), `..` builds a `Range` of the argument's
/// type. In an instance, an `if` whose condition is known at compile time (`T == i32`) checks only the arm it takes: the
/// other may hold code that is wrong for this `T` (Zig's rule).
#[test]
fn generic_bodies_are_checked_per_instance() {
    // -1 as the VM gives an `i32`: its bits
    assert_eq!(run("main :: fn(n: i32) -> i32 = -n\n", &[Value::Int(1)]), Ok(Value::Int(0xFFFF_FFFF)));
    assert_eq!(run("main :: fn() -> i32 = 17 % 5\n", &[]), Ok(Value::Int(2)));
    let range = "use std.core.range\nmain :: fn() -> isize {\n r := 2..5\n total := 0\n for i in r { total += i }\n return total\n}\n";
    assert_eq!(run(range, &[]), Ok(Value::Int(9)));
    let twice = "twice :: fn(x: $T) -> T = x + x\nmain :: fn() -> i64 {\n one: i64 = 1\n return twice(20).to(i64) + twice(one)\n}\n";
    assert_eq!(run(twice, &[]), Ok(Value::Int(42)));
    let pick = "pick :: fn(x: $T) -> i32 {\n if T == isize { return 1 } else { return x.nothing() }\n}\nmain :: fn() -> i32 = pick(5)\n";
    assert_eq!(run(pick, &[]), Ok(Value::Int(1)));
}

#[test]
fn what_isnt_lowered_yet_says_where() {
    // an `if` with a value, its literals typed by the join of its branches
    let got = run("main :: fn(n: i32) -> i32 {\n    return if n > 0 { 1 } else { 2 }\n}\n", &[Value::Int(1)]);
    assert_eq!(got, Ok(Value::Int(1)));
    // a capturing closure lowers and executes on the VM
    let got = run("main :: fn(n: i32) -> i32 {\n    f := { |x: i32| x + n }\n    return f(1)\n}\n", &[Value::Int(1)]);
    assert_eq!(got, Ok(Value::Int(2)));
}

/// A function whose body is only IR (the library's `+`) is inlined wherever it is called; one with a body of its own is not.
#[test]
fn a_function_of_only_ir_is_always_inlined() {
    let (built, _) = lowered("twice :: fn(x: i32) -> i32 = x + x\nmain :: fn() -> i32 = twice(21)\n").expect("lowers");
    let text = built.text();
    let header = |name: &str| {
        text.lines()
            .find(|l| {
                l.starts_with(&format!("func.func @\"{name}"))
                    || l.starts_with(&format!("func.func private @\"{name}"))
            })
            .unwrap_or_default()
            .to_owned()
    };
    assert!(header("_$").contains("inline}") || header("_$").contains("inline,"), "{text}");
    assert!(!header("twice$").contains("inline"), "{text}");
}

/// `@inline`, `@inline(always)`, `@inline(never)` lower to `inlinehint`, `alwaysinline`, `noinline`
/// (including through generic instantiation and DIL `inline` pass), and invalid args are rejected.
#[test]
fn inline_and_inline_always_lower_and_control_inlining() {
    let src = "\
@inline
hinted :: fn(x: i64) -> i64 = x + 1

@inline(always)
forced :: fn(x: i64) -> i64 = x + 2

@inline(.always)
forcedGeneric :: fn($T: type, x: T) -> T = x

@inline(never)
blocked :: fn(x: i64) -> i64 = x + 3

main :: fn(x: i64) -> i64 = hinted(x) + forced(x) + forcedGeneric(i64, x) + blocked(x)
";
    let (built, main_sym) = lowered(src).expect("lowers");
    let text = built.text();
    let header = |name: &str| {
        text.lines()
            .find(|l| {
                l.starts_with(&format!("func.func @\"{name}"))
                    || l.starts_with(&format!("func.func private @\"{name}"))
            })
            .unwrap_or_default()
            .to_owned()
    };
    assert!(header("hinted$").contains("inlinehint"), "expected inlinehint:\n{}", header("hinted$"));
    assert!(header("forced$").contains("alwaysinline"), "expected alwaysinline:\n{}", header("forced$"));
    assert!(
        header("forcedGeneric$").contains("alwaysinline"),
        "expected generic instance to inherit alwaysinline:\n{}",
        header("forcedGeneric$")
    );
    assert!(header("blocked$").contains("noinline"), "expected noinline:\n{}", header("blocked$"));

    // Verify end-to-end VM execution agrees.
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("VM load");
    assert_eq!(vm.call(&main_sym, &[Value::Int(10)]), Ok(Value::Int(46)));

    // Verify invalid argument to `@inline(...)` is reported.
    let (_, report) = lowered_reporting("@inline(bogus) f :: fn(x: i64) -> i64 = x\nmain :: fn() -> i64 = f(1)\n");
    assert!(report.contains("always") && report.contains("never"), "unexpected diagnostic:\n{report}");
}

/// `@export` gives a function the symbol it is called by from outside: its own name, or the one written.
#[test]
fn export_names_the_symbol() {
    let (built, main) = lowered(
        "@export add :: fn(a: i32, b: i32) -> i32 = a + b
@export(\"entry\") main :: fn() -> i32 = add(40, 2)
",
    )
    .expect("lowers");
    assert_eq!(main, "entry");
    let text = built.text();
    assert!(text.contains("func.func @add(") && text.contains("func.call @add("), "{text}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call("entry", &[]), Ok(Value::Int(42)));
    assert_eq!(vm.call("add", &[Value::Int(1), Value::Int(2)]), Ok(Value::Int(3)));
}

/// An `@import` or `@export` block gives its library and `cc` to each function in it; what a function writes adds to it.
#[test]
fn extern_and_export_blocks_give_their_arguments_to_each_function() {
    let (built, main) = lowered(
        "libc :: @library(\"c\")
@import(libc, cc = .c) {
    abs :: fn(x: i32) -> i32
    @import(name = \"labs\")
    wide :: fn(x: i64) -> i64;
}
@export(cc = .c) {
    add :: fn(a: i32, b: i32) -> i32 = a + b
    @export(\"dk_sub\") sub :: fn(a: i32, b: i32) -> i32 = a - b
}
main :: fn() -> i32 = add(abs(-40), sub(if wide(-5) == 5 { 5 } else { 0 }, 3))
",
    )
    .expect("lowers");
    let text = built.text();
    let line = |name: &str| text.lines().find(|l| l.contains(&format!("func.func @{name}("))).unwrap_or_else(|| panic!("no {name}: {text}"));
    for name in ["abs", "labs"] {
        assert!(line(name).contains("lib = \"c\"") && line(name).contains("cc = \"c\""), "{text}");
    }
    assert!(line("labs").contains("symbol = \"labs\""), "{text}");
    assert!(line("add").contains("cc = \"c\"") && line("dk_sub").contains("cc = \"c\""), "{text}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call(&main, &[]), Ok(Value::Int(42)));
}

/// `.c` alone is `cc = .c`, on a function and on a block.
#[test]
fn a_bare_convention_is_cc() {
    let (built, _) = lowered(
        "libc :: @library(\"c\")
@import(libc, .c) abs :: fn(x: i32) -> i32
@import(.c, name = \"labs\") wide :: fn(x: i64) -> i64
@import(libc, .c) { @import(name = \"llabs\", cc = .c) longest :: fn(x: i64) -> i64 }
@export(\"plus\", .c) add :: fn(a: i32, b: i32) -> i32 = a + b
@export(.c) { sub :: fn(a: i32, b: i32) -> i32 = a - b }
main :: fn() -> i32 = add(abs(-40), sub(if wide(-5) == longest(-5) { 5 } else { 0 }, 3))
",
    )
    .expect("lowers");
    let text = built.text();
    for name in ["abs", "labs", "llabs", "plus", "sub"] {
        let line = text.lines().find(|l| l.contains(&format!("func.func @{name}("))).unwrap_or_else(|| panic!("no {name}: {text}"));
        assert!(line.contains("cc = \"c\""), "{text}");
    }
}

/// `naming = .snake` imports a function under its name in snake_case, unless it says its `name`.
#[test]
fn snake_naming_makes_the_symbol_from_the_name() {
    let (built, _) = lowered(
        "libc :: @library(\"c\")
@import(libc, .c, naming = .snake) {
    fdPwrite :: fn(x: i32) -> i32
    getHTTPCode :: fn(x: i32) -> i32
    bindInt64V :: fn(x: i32) -> i32
    @import(name = \"__open\") open :: fn(x: i32) -> i32
}
@import(libc, .c, naming = .snake) schedYield :: fn(x: i32) -> i32
main :: fn() -> i32 = unsafe { fdPwrite(1) + getHTTPCode(1) + bindInt64V(1) + open(1) + schedYield(1) }
",
    )
    .expect("lowers");
    let text = built.text();
    for symbol in ["fd_pwrite", "get_http_code", "bind_int64_v", "__open", "sched_yield"] {
        assert!(text.contains(&format!("symbol = \"{symbol}\"")), "no {symbol}: {text}");
    }
}

#[test]
fn two_functions_cant_export_one_symbol() {
    let got = run("@export(\"same\") f :: fn() -> i32 = 1\n@export(\"same\") main :: fn() -> i32 = f()\n", &[]);
    let error = got.expect_err("one symbol, two functions");
    assert!(error.contains("two functions are exported as `@same` (main.dk:"), "{error}");
}

/// `@export` accepts `cc = .c` and `cc = .naked`, lowering the convention into the IR function's `cc` attribute;
/// a `cc = .naked` function is not marked `inline` and supports both `#ir` and regular frontend code.
#[test]
fn export_lowers_cc_and_naked() {
    let (built, main) = lowered(
        "@export(\"c_add\", cc = .c) add :: fn(a: i32, b: i32) -> i32 = a + b
@export(cc = .c) main :: fn() -> i32 = add(20, 22)
",
    )
    .expect("lowers");
    assert_eq!(main, "main");
    let text = built.text();
    assert!(text.contains("func.func @c_add(") && text.contains("cc = \"c\""), "{text}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call("main", &[]), Ok(Value::Int(42)));

    let arch = if cfg!(target_arch = "aarch64") { "aarch64" } else { "x86_64" };
    let (built, _) = lowered(&format!(
        "@export(\"__start\", cc = .naked)
main :: fn() = #ir {{
    asm.block {arch} {{
        ret
    }}
}}
"
    ))
    .expect("lowers naked");
    let text = built.text();
    assert!(text.contains("func.func @\"__start\"() attributes {cc = \"naked\"}"), "{text}");
    assert!(!text.contains("inline"), "naked function must not be marked inline:\n{text}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads naked into VM");
    let err = vm.call("__start", &[]).expect_err("naked cannot run in VM");
    assert!(err.contains("naked") && err.contains("native code only"), "{err}");

    // a naked function may also contain regular frontend code (calls, returns, etc.)
    let (built, _) = lowered(
        "helper :: fn() -> i32 = 42
@export(\"__start_call\", cc = .naked)
main :: fn() -> i32 = helper()
",
    )
    .expect("lowers naked with frontend code");
    let text = built.text();
    assert!(text.contains("func.func @\"__start_call\"() -> i32 attributes {") && text.contains("cc = \"naked\""), "{text}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads naked frontend fn into VM");
    let err = vm.call("__start_call", &[]).expect_err("naked cannot run in VM");
    assert!(err.contains("naked") && err.contains("native code only"), "{err}");

    // `CallingConvention` enum values work directly, through constants, and through compile-time functions
    let (built, main_sym) = lowered(
        "pickCC :: fn(isLinux: bool) -> CallingConvention = if isLinux { CallingConvention.naked } else { CallingConvention.c }
@export(\"c_qual\", cc = CallingConvention.c) f1 :: fn() -> i32 = 10
@export(\"c_ct\", cc = pickCC(false)) f2 :: fn() -> i32 = 32
main :: fn() -> i32 = f1() + f2()
",
    )
    .expect("lowers CallingConvention enum forms");
    let text = built.text();
    assert!(text.contains("func.func @c_qual() -> i32 attributes {") && text.contains("cc = \"c\""), "{text}");
    assert!(text.contains("func.func @c_ct() -> i32 attributes {") && text.contains("cc = \"c\""), "{text}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call(&main_sym, &[]), Ok(Value::Int(42)));

    // `CallingConvention.naked` through a constant and through a compile-time function
    let (built, _) = lowered(
        "START_CC :: CallingConvention.naked
@export(\"naked_const\", cc = START_CC) main :: fn() { }
",
    )
    .expect("lowers naked via constant");
    assert!(built.text().contains("func.func @naked_const() attributes {cc = \"naked\"}"), "{}", built.text());

    let (built, _) = lowered(
        "pickCC :: fn(isLinux: bool) -> CallingConvention = if isLinux { CallingConvention.naked } else { CallingConvention.c }
@export(\"naked_ct\", cc = pickCC(true)) main :: fn() { }
",
    )
    .expect("lowers naked via comptime function");
    assert!(built.text().contains("func.func @naked_ct() attributes {cc = \"naked\"}"), "{}", built.text());

    let (built, _) = lowered(
        "defaultNaked :: fn() -> CallingConvention = .naked
@export(\"naked_ret\", cc = defaultNaked()) main :: fn() { }
",
    )
    .expect("lowers naked via shorthand return type");
    assert!(built.text().contains("func.func @naked_ret() attributes {cc = \"naked\"}"), "{}", built.text());
}

/// `@import` calls a function of another library through the VM's loader: by the declaration's name, or the symbol it
/// names; the library by a name the platform expands or by its path.
#[test]
fn extern_functions_are_called_in_their_library() {
    let path = if cfg!(target_os = "macos") { "/usr/lib/libSystem.B.dylib" } else { "libc.so.6" };
    let got = run(
        &format!(
            "libc :: @library(\"c\")
system :: @library(\"{path}\")
@import(libc, cc = .c)
abs :: fn(x: i32) -> i32
@import(system, name = \"labs\", cc = .c)
absLong :: fn(x: i64) -> i64
main :: fn() -> i64 {{
    a := abs(-40)
    return absLong(-2) + 40
}}
"
        ),
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
    let (built, _) = lowered("libc :: @library(\"c\")\n@import(libc, cc = .c)\nabs :: fn(x: i32) -> i32\nmain :: fn() -> i32 = abs(-1)\n")
        .expect("lowers");
    assert!(built.text().contains("func.func @abs(i32) -> i32 attributes {lib = \"c\", cc = \"c\", symbol = \"abs\"}"), "{}", built.text());

    // Calling `exit` or `abort` from Dark code is isolated to the VM call and never terminates the host process
    let (built, main_sym) = lowered(
        "libc :: @library(\"c\")
@import(libc, cc = .c) exit :: fn(code: i32)
main :: fn() {
    exit(42)
}
",
    )
    .expect("lowers exit");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call_isolated(&main_sym, &[]), dark_lang_dil::vm::CallOutcome::Exit(42));

    let (built, main_sym) = lowered(
        "libc :: @library(\"c\")
@import(libc, cc = .c) abort :: fn()
main :: fn() {
    abort()
}
",
    )
    .expect("lowers abort");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("loads");
    assert_eq!(vm.call_isolated(&main_sym, &[]), dark_lang_dil::vm::CallOutcome::Abort);

    // `@noexit` marks `@import` and regular functions in IR so Layer 3 avoids subprocesses; `@pure` forbids impure asm
    let (built, _) = lowered(
        "libc :: @library(\"c\")
@noexit
@import(libc, cc = .c) abs :: fn(x: i32) -> i32
@noexit
@export(\"safe_fn\") safe :: fn(x: i32) -> i32 = abs(x)
main :: fn() -> i32 = safe(-42)
",
    )
    .expect("lowers @noexit");
    let text = built.text();
    assert!(text.contains("symbol = \"abs\", noexit}"), "{text}");
    assert!(text.contains("func.func @safe_fn") && (text.contains("noexit}") || text.contains("noexit,")), "{text}");
    assert!(!dark_lang_dil::vm::isolate::needs_subprocess_module(&built.ctx, &built.module));

    let arch = if cfg!(target_arch = "aarch64") { "aarch64" } else { "x86_64" };
    // Pure, non-mutating asm inside `@pure` passes purity verification and stays in-process
    let (built, _) = lowered(&format!(
        "@pure
main :: fn() = #ir {{
    asm.block {arch} {{
        nop
    }}
}}
"
    ))
    .expect("lowers pure with pure asm");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("pure function allows non-mutating asm");
    assert!(!dark_lang_dil::vm::isolate::needs_subprocess_module(&built.ctx, &built.module));

    // Control-flow / mutating asm inside `@pure` is rejected by ISA-verified purity checking
    let (built, _) = lowered(&format!(
        "@pure
main :: fn() = #ir {{
    asm.block {arch} {{
        ret
    }}
}}
"
    ))
    .expect("lowers pure with impure asm");
    let vm = Vm::new();
    vm.set_leak_report(false);
    let err = vm.add_built(&built).expect_err("pure function must reject ret in asm.block");
    assert!(err.contains("E174") && err.contains("asm.inst(ret)"), "{err}");
}

/// No `cc` is the language's own convention (`dark`).
#[test]
fn an_extern_calls_by_the_languages_convention_by_default() {
    let (built, _) = lowered("lib :: @library(\"mine\")\n@import(lib)\nf :: fn(x: i32) -> i32\nmain :: fn() -> i32 = f(1)\n").expect("lowers");
    assert!(built.text().contains("cc = \"dark\""), "{}", built.text());
}

/// A library's name is read where something is lowered through it: one that isn't a string says so.
#[test]
fn a_library_is_named_by_a_string() {
    let got = run("bad :: @library(1)\n@import(bad)\nf :: fn() -> i32\nmain :: fn() -> i32 = f()\n", &[]);
    let error = got.expect_err("no name");
    assert!(error.contains("E304"), "{error}");
}

/// A string literal is the library's `str`, made by its `fromString` hook from a `Slice(u8)` over read-only bytes; structs
/// are made field by field (the rest from a base), read by field, and a `transparent` one is its field.
#[test]
fn strings_and_structs() {
    let got = run(
        "use std.core.str
Point :: struct { x: i32, y: i32 }
sum :: fn(p: Point) -> i32 = p.x + p.y
main :: fn() -> i64 {
    s := \"hello\"
    p := Point.{ x = 40, y = 2 }
    q := Point.{ x = 1, ..p }
    return s.len().to(i64) + sum(q).to(i64)
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(8)));
}

/// `$U: type` and `.wrap` are compile-time: `x.to(i64)`, `x.to(u8, .wrap)`, and `.to(i64)` each become an instance
/// with no run-time argument for the target type or tag.
#[test]
fn a_compile_time_type_argument_makes_an_instance() {
    let (built, _) = lowered("main :: fn(x: i32) -> i64 = x.to(i64) + x.to(u8, .wrap).to(i64)\n").expect("lowers");
    let text = built.text();
    let tos = text.lines().filter(|l| l.starts_with("func.func private @\"to$")).count();
    assert_eq!(tos, 3, "{text}");
    assert!(text.contains("(%self: i32 {noundef}) -> i64"), "{text}");
    assert!(text.contains("(%self: i32 {noundef}) -> i8"), "{text}");
    assert_eq!(run("main :: fn(x: i32) -> i64 = x.to(i64) + x.to(u8, .wrap).to(i64)\n", &[Value::Int(300)]), Ok(Value::Int(300 + 44)));
}

/// An attribute's argument can call any function (section 3): it is checked, lowered with what it calls and run on a VM
/// at compile time, and the attribute takes what it computed.
#[test]
fn attribute_arguments_are_computed_at_compile_time() {
    let src = "use std.core.str
libName :: fn() -> str = \"c\"
same :: fn(s: str) -> str = s
libc :: @library(libName())
@import(libc, name = same(\"abs\"), cc = .c)
magnitude :: fn(x: i32) -> i32
@export(same(\"plus\"))
add :: fn(a: i32, b: i32) -> i32 = a + b
main :: fn() -> i32 = add(magnitude(-40), 2)
";
    assert_eq!(run(src, &[]), Ok(Value::Int(42)));
    let (built, _) = lowered(src).expect("lowers");
    let text = built.text();
    assert!(text.contains("func.func @plus("), "{text}");
    assert!(text.contains("attributes {lib = \"c\", cc = \"c\", symbol = \"abs\"}"), "{text}");
    // what only runs at compile time isn't in the program
    assert!(!text.contains("libName") && !text.contains("same") && !text.contains("comptime$"), "{text}");
}

/// A pure call (its value depends on its arguments alone) written twice with the same arguments runs once; what an
/// earlier run loaded into the session's VM a later one calls (`same` runs twice, loaded once).
#[test]
fn a_pure_compile_time_call_runs_once_for_its_arguments() {
    let src = "use std.core.str
libName :: fn() -> str = \"c\"
same :: fn(s: str) -> str = s
one :: @library(libName())
two :: @library(libName())
@import(one, name = same(\"abs\"), cc = .c)
magnitude :: fn(x: i32) -> i32
@import(two, name = same(\"labs\"), cc = .c)
wide :: fn(x: i64) -> i64
main :: fn() -> i32 = magnitude(-40) + 2 + wide(0).to(i32)
";
    let (_, _, fe) = lowered_in(src).expect("lowers");
    // `libName()` once, `same(\"abs\")` and `same(\"labs\")` once each
    assert_eq!(fe.session.comptime_runs, 3);
    assert_eq!(run(src, &[]), Ok(Value::Int(42)));
}

/// A call that reaches another library's function (here through a function it calls) isn't pure: each one runs.
#[test]
fn a_compile_time_call_that_reaches_a_library_runs_each_time() {
    let src = "use std.core.str
libc :: @library(\"c\")
@import(libc, name = \"abs\", cc = .c)
magnitude :: fn(x: i32) -> i32
probe :: fn() -> i32 = magnitude(-1)
pick :: fn() -> str {
    n := probe()
    return \"c\"
}
one :: @library(pick())
two :: @library(pick())
@import(one, name = \"abs\", cc = .c)
first :: fn(x: i32) -> i32
@import(two, name = \"labs\", cc = .c)
second :: fn(x: i64) -> i64
main :: fn() -> i32 = first(-40) + 2 + second(0).to(i32)
";
    let (_, _, fe) = lowered_in(src).expect("lowers");
    assert_eq!(fe.session.comptime_runs, 2);
    assert_eq!(run(src, &[]), Ok(Value::Int(42)));
}

/// A library's function declared `@pure` is pure: a compile-time call that reaches it is cached like any pure one, and
/// its declaration says so in the IR.
#[test]
fn a_compile_time_call_that_reaches_a_pure_library_function_runs_once() {
    let src = "use std.core.str
libc :: @library(\"c\")
@pure
@import(libc, name = \"abs\", cc = .c)
magnitude :: fn(x: i32) -> i32
probe :: fn() -> i32 = magnitude(-1)
pick :: fn() -> str {
    n := probe()
    return \"c\"
}
one :: @library(pick())
two :: @library(pick())
@import(one, name = \"labs\", cc = .c)
first :: fn(x: i64) -> i64
@import(two, name = \"llabs\", cc = .c)
second :: fn(x: i64) -> i64
main :: fn() -> i32 = magnitude(-40) + 2 + first(0).to(i32) + second(0).to(i32)
";
    let (built, _, fe) = lowered_in(src).expect("lowers");
    assert_eq!(fe.session.comptime_runs, 1);
    let text = built.text();
    assert!(text.contains("symbol = \"abs\", pure}"), "{text}");
    assert_eq!(run(src, &[]), Ok(Value::Int(42)));
}

/// Two declarations of one library symbol say the same of it: one `@pure` and one without `@pure` is an error naming both, whether
/// both are in the program or one ran at compile time.
#[test]
fn a_symbol_declared_pure_and_not_is_an_error() {
    let src = "libc :: @library(\"c\")
@pure
@import(libc, name = \"abs\", cc = .c)
magnitude :: fn(x: i32) -> i32
@import(libc, name = \"abs\", cc = .c)
size :: fn(x: i32) -> i32
main :: fn() -> i32 = magnitude(-40) + size(2)
";
    let error = run(src, &[]).expect_err("they disagree");
    assert!(error.contains("`abs` is declared `@pure` (main.dk:5:1) and without `@pure` (main.dk:7:1)"), "{error}");
    let compile_time = "use std.core.str
libc :: @library(\"c\")
@pure
@import(libc, name = \"abs\", cc = .c)
magnitude :: fn(x: i32) -> i32
@import(libc, name = \"abs\", cc = .c)
size :: fn(x: i32) -> i32
pick :: fn() -> str {
    n := magnitude(-1)
    return \"c\"
}
other :: @library(pick())
@import(other, name = \"labs\", cc = .c)
wide :: fn(x: i64) -> i64
main :: fn() -> i32 = size(-40) + 2 + wide(0).to(i32)
";
    let error = run(compile_time, &[]).expect_err("they disagree");
    assert!(error.contains("declared `@pure`") && error.contains("without `@pure`"), "{error}");
}

/// `&&` and `||` evaluate their right side only when it decides (`lazy = .rhs`): `x + 1` would trap for `x = 255`.
#[test]
fn and_or_skip_their_right_side() {
    let src = "both :: fn(x: u8) -> bool = x < 255 && x + 1 > 0
either :: fn(x: u8) -> bool = x == 255 || x + 1 > 0
main :: fn() -> i32 {
    total: i32 = 0
    if both(255) { total += 1 }
    if either(255) { total += 10 }
    if both(3) { total += 100 }
    return total
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(110)));
}

/// What fails while it runs at compile time is reported at the argument.
#[test]
fn a_compile_time_argument_that_fails_says_so_where_it_is() {
    let got = run(
        "use std.core.str
name :: fn(n: i32) -> str {
    m := n + 1
    return \"f\"
}
@export(name(2147483647))
f :: fn() -> i32 = 1
main :: fn() -> i32 = f()
",
        &[],
    );
    let error = got.expect_err("it overflows at compile time");
    assert!(error.contains("E305") && error.contains("integer overflow"), "{error}");
}

/// `()` is the unit type and its one value: it has no run-time value, so a parameter, argument, local or result of it
/// lowers to nothing; a struct's `()` field is an empty struct in the layout and reads as nothing.
#[test]
fn unit_has_no_run_time_value() {
    let src = "P :: struct { a: i32, u: () }
nothing :: fn() -> () = ()
keep :: fn(u: (), n: i32) -> i32 {
    v: () = u
    return n
}
noop :: fn() {}
main :: fn() -> i32 {
    a := nothing()
    noop()
    p := P.{ a = 5, u = a }
    q := p.u
    return keep(q, p.a) + 2
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(7)));
    let (built, _) = lowered(src).expect("lowers");
    let text = built.text();
    assert!(text.contains("(i32) -> (i32)") && text.contains("func.func private @\"nothing$"), "{text}");
}

/// `#run e` runs `e` while compiling and writes its value into the code as constants, by its type; a constant computed
/// with `#run` is read the same way. What only ran at compile time isn't in the program.
#[test]
fn run_writes_its_value_into_code() {
    let src = "use std.core.str
P :: struct { a: i32, b: i64 }
square :: fn(n: i32) -> i32 = n * n - 45
make :: fn(x: i32) -> P = P.{ a = x, b = 2 }
answer :: #run square(10)
main :: fn() -> i64 {
    p := #run make(40)
    s := #run \"hey\"
    return p.b + (answer + p.a).to(i64) + s.len().to(i64)
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(100)));
    let (built, _) = lowered(src).expect("lowers");
    let text = built.text();
    assert!(!text.contains("square") && !text.contains("make$"), "{text}");
    let kinds = "Color :: enum { red, green, blue }
half :: fn(x: f64) -> f64 = x / 2.0
pick :: fn() -> Color = .blue
pair :: fn() -> (i32, i64) = (3, 4)
yes :: fn() -> bool = true
";
    let main = |body: &str| format!("{kinds}{body}");
    assert_eq!(run(&main("main :: fn() -> f64 = #run half(5.0)"), &[]), Ok(Value::Float(2.5)));
    assert_eq!(run(&main("main :: fn() -> Color = #run pick()"), &[]), Ok(Value::Int(2)));
    assert_eq!(run(&main("main :: fn() -> bool = #run yes()"), &[]), Ok(Value::Int(1)));
    assert_eq!(run(&main("main :: fn() -> (i32, i64) = #run pair()"), &[]), Ok(Value::Struct(vec![Value::Int(3), Value::Int(4)].into())));
}

/// `#run` can't read a local of the function around it (it runs before that function does): an error at the local, and
/// nothing more.
#[test]
fn run_cant_read_a_run_time_local() {
    let src = "twice :: fn(n: i32) -> i32 = n + n
main :: fn() -> i32 {
    x := 3
    return #run twice(x)
}
";
    let error = run(src, &[]).expect_err("x is a run-time local");
    assert!(error.contains("E307") && error.contains("is declared here"), "{error}");
    assert!(!error.contains("E305"), "{error}");
}

/// Loops take the strongest form they can: a counted loop nothing leaves is `affine.for` when its bounds are affine
/// operands (constants, values at the function's top level, an outer affine loop's counter), else `scf.for`; a `while`
/// nothing leaves is `scf.while`; a loop that `break`, `continue` or `return` leaves is `cf` blocks. An `if` inside a
/// structured loop is `affine.if` inside an affine loop when its condition is affine (comparisons of the counters,
/// constants, `+`, `-`, `*` by a constant, joined by `&&`), else it goes in `scf.execute_region`.
#[test]
fn loops_take_the_strongest_form_they_can() {
    let src = "use std.core.range
sum :: fn(n: i32) -> i32 {
    total: i32 = 0
    for i in 0..n {
        if i < 5 { total += i } else { total += 1 }
    }
    return total
}
tri :: fn() -> i32 {
    total: i32 = 0
    for i in 0..10 {
        for j in i..10 { total += 1 }
    }
    return total
}
upto :: fn(n: i32) -> i32 {
    total: i32 = 0
    for i in 1..=n { total += i }
    k: i32 = 0
    while k < 3 { k += 1 }
    return total + k
}
nested :: fn(n: i32) -> i32 {
    total: i32 = 0
    k: i32 = 0
    while k < 2 {
        for i in 0..n { total += 1 }
        k += 1
    }
    return total
}
first :: fn(n: i32) -> i32 {
    for i in 0..n {
        if i * i > 50 { return i }
    }
    return -1
}
skip :: fn(n: i32) -> i32 {
    total: i32 = 0
    for i in 0..n outer@{
        for j in 0..3 {
            if i == 3 { continue@outer }
        }
        if i == 7 { break }
        total += i
    }
    return total
}
top :: fn() -> i32 {
    count: i32 = 0
    lo: u8 = 250
    for i in lo..=255 {
        if count > 100 { break }
        count += 1
    }
    return count
}
conds :: fn() -> i32 {
    total: i32 = 0
    for i in 0..6 {
        for j in 0..6 {
            if i + 2 * j > 6 && i <= j { total += 1 }
            if i != j { total += 10 }
            if total > 400 { total += 1000 }
        }
    }
    return total
}
main :: fn() -> i32 = sum(10) + tri() + upto(4) + nested(3) + first(100) + skip(100) + top()
";
    // 15 + 55 + 13 + 6 + 8 + 18 + 6
    assert_eq!(run(src, &[]), Ok(Value::Int(121)));
    // the same loops in Rust
    let mut expect = 0;
    for i in 0..6 {
        for j in 0..6 {
            if i + 2 * j > 6 && i <= j {
                expect += 1;
            }
            if i != j {
                expect += 10;
            }
            if expect > 400 {
                expect += 1000;
            }
        }
    }
    let conds = src.replace("main :: fn() -> i32 = sum(10)", "main :: fn() -> i32 = conds()\nunused :: fn() -> i32 = sum(10)");
    assert_eq!(run(&conds, &[]), Ok(Value::Int(expect)));
    let (built, _) = lowered(src).expect("lowers");
    let text = built.text();
    let body = |name: &str| {
        let start = text
            .find(&format!("func.func private @\"{name}$"))
            .or_else(|| text.find(&format!("func.func @\"{name}$")))
            .unwrap_or_else(|| panic!("{name} in {text}"));
        let rest = &text[start..];
        rest[..rest[1..].find("\nfunc.func").map_or(rest.len(), |e| e + 1)].to_string()
    };
    assert!(body("sum").contains("affine.for") && body("sum").contains("affine.if"), "{}", body("sum"));
    assert_eq!(body("tri").matches("affine.for").count(), 2, "{}", body("tri"));
    assert!(body("upto").contains("affine.for") && body("upto").contains("scf.while"), "{}", body("upto"));
    assert!(body("nested").contains("scf.while") && body("nested").contains("scf.for"), "{}", body("nested"));
    let (built, _) = lowered(&conds).expect("lowers");
    let text = built.text();
    let start = text.find("func.func private @\"conds$").or_else(|| text.find("func.func @\"conds$")).expect("conds");
    let c = &text[start..];
    let c = &c[..c[1..].find("\nfunc.func").map_or(c.len(), |e| e + 1)];
    // `&&` of two comparisons is one set of two constraints, `!=` is `==` with the branches swapped; the third reads a
    // local, so it is `cf` in `scf.execute_region`
    assert_eq!(c.matches("affine.if").count(), 2, "{c}");
    assert!(c.contains("scf.execute_region"), "{c}");
    for name in ["first", "skip", "top"] {
        let b = body(name);
        assert!(!b.contains("affine.for") && !b.contains("scf.for") && b.contains("cf.cond_br"), "{name}: {b}");
    }
}

/// Enums with payloads (built, tested and taken apart by `match` with guards, by `is`), `Option`, a labeled block and a
/// loop that `break` with a value, field assignment (`p.x = v`, `p.y += 1`), `defer` at each exit, a `for` of two clauses,
/// and an iterator of the program's own through `next(inout self)`.
#[test]
fn enums_patterns_and_the_rest_of_control_lower() {
    let src = "use std.core.range
use std.core.option
Shape :: enum { dot, circle(i32), rect(i32, i32) }
area :: fn(s: Shape) -> i32 {
    return match s {
        .dot => 0,
        .circle(r) => 3 * r * r,
        .rect(w, h) if w == h => 100,
        .rect(w, h) => w * h,
    }
}
P :: struct { x: i32, y: i32 }
Counter :: struct { at: i32, end: i32 }
extend Counter {
    next :: fn(inout self) -> Option(i32) {
        if self.at >= self.end { return .none }
        v := self.at
        self.at += 1
        return .some(v)
    }
}
fields :: fn() -> i32 {
    p := P.{ x = 1, y = 2 }
    p.x = 40
    p.y += 1
    return p.x + p.y
}
labeled :: fn(n: i32) -> i32 {
    v := found@ {
        for i in 0..n {
            if i * i > 20 { break@found i }
        }
        break@found -1
    }
    return v
}
loopval :: fn() -> i32 {
    k: i32 = 0
    r := for {
        k += 1
        if k == 7 { break k * 2 }
    }
    return r
}
deferred :: fn() -> i32 {
    total: i32 = 0
    for i in 0..3 {
        defer total += 10
        if i == 1 { continue }
        total += 1
    }
    return total
}
pairs :: fn() -> i32 {
    count: i32 = 0
    for i in 0..4, j in i..4 { count += 1 }
    return count
}
iterate :: fn() -> i32 {
    total: i32 = 0
    c := Counter.{ at = 2, end = 6 }
    for v in c { total += v }
    return total
}
maybe :: fn(o: Option(i32)) -> i32 {
    if o is .some(v) { return v }
    return -1
}
main :: fn() -> i32 {
    a := area(.dot) + area(.circle(2)) + area(.rect(3, 3)) + area(.rect(2, 5))
    return a + fields() + labeled(10) + loopval() + deferred() + pairs() + iterate() + maybe(.some(5)) + maybe(.none)
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(244)));
}

/// `#if` picks its arm while compiling: only that arm is checked and lowered (the others may be wrong for this program or
/// this instance); in a generic body each instance decides. A condition known only at run time is E308.
#[test]
fn ct_if_picks_its_arm_while_compiling() {
    let plain = "big :: false\nmain :: fn() -> i32 {\n    #if big { return nothing() } else { return 7 }\n}\n";
    assert_eq!(run(plain, &[]), Ok(Value::Int(7)));
    let generic = "size :: fn(x: $T) -> i32 {\n    #if T == isize { return 4 } else #if T == i64 { return 8 } else { return x.nothing() }\n}\nmain :: fn() -> i32 {\n    w: i64 = 1\n    return size(1) + size(w)\n}\n";
    assert_eq!(run(generic, &[]), Ok(Value::Int(12)));
    let unknown = "main :: fn(n: i32) -> i32 {\n    #if n > 0 { return 1 } else { return 2 }\n}\n";
    let (_, report) = lowered_reporting(unknown);
    assert!(report.contains("E308"), "{report}");
}

/// A literal with a suffix glued to it: a type gives the literal that type (`5u8`, `2.5f32`); a function declared
/// `fn.suffix` is given the literal (`3x`, `2ms`), its parameter's type the literal's. Any other name is E311.
#[test]
fn literal_suffixes() {
    let src = "Scale :: struct { by: i32 }
x :: fn.suffix(n: i32) -> Scale = Scale.{ by = n }
Duration :: struct { ns: i64 }
ms :: fn.suffix(n: i64) -> Duration = Duration.{ ns = n * 1000000 }
main :: fn() -> i64 {
    a := 5u8
    s := 3x
    d := 2ms
    d2 := 2_ms
    return a.to(i64) + s.by.to(i64) + d.ns + d2.ns
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(4_000_008)));
    let (_, report) = lowered_reporting("main :: fn() -> i32 = 5q\n");
    assert!(report.contains("E311"), "{report}");
}

/// `std.core.float` defines `f :: fn.suffix(v: f32) -> f32 = v` for both float and integer literals (`1.5f`, `2f`,
/// `1.5_f`, `-2.5f`, `-2f`), explicit float type suffixes also accept integer literals (`2f32`, `2f64`, `-2f32`),
/// `fn.suffix` is isolated from normal calls/values (so user `f :: fn(...)` never clashes), and comptime folds them.
#[test]
fn float_suffix_via_fn_suffix() {
    let src = "\
CA :: 1.5f
CB :: 2f
CC :: 3f32
CD :: -4f

f :: fn(n: i32) -> i32 = n + 10

isF32 :: fn(x: f32) -> f32 = x
isF64 :: fn(x: f64) -> f64 = x

deg :: fn.suffix(v: f32) -> f32 = v * 2.0f
deg :: fn.suffix(v: i32) -> i32 = v * 3

main :: fn() -> i64 {
    a := isF32(1.5f)
    b := isF32(2f)
    c := isF32(1.5_f)
    d := isF32(2_f)
    e := isF32(-2.5f)
    g := isF32(-2f)
    h := isF32(1.0e1f)
    k := isF32(2f32)
    l := isF32(-2f32)
    m := isF64(4f64)
    ct := isF32(CA + CB + CC + CD)
    df := isF32(1.5deg)
    di := 4deg
    sum := a + b + c + d + e + g + h + k + l + ct + df
    if sum == 18.0f && m == 4.0 && di == 12 && f(5) == 15 {
        return 1
    }
    return 0
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(1)));

    // `fn.suffix` `f` cannot be called as a regular function when no plain `f` is declared.
    let (_, report_call) = lowered_reporting("main :: fn() -> f32 = f(1.5f32)\n");
    assert!(
        report_call.contains("E259"),
        "expected unknown-name error (E259) when calling suffix `f` as a regular function, got:\n{report_call}"
    );

    // An unsuffixed whole number fits `f32` when `f32` holds it exactly; one it can't hold is an error, not a rounding.
    let (_, report_unsuffixed) = lowered_reporting("main :: fn() -> f32 = 2\n");
    assert!(report_unsuffixed.is_empty(), "a whole number fits an `f32`, got:\n{report_unsuffixed}");
    let (_, report_inexact) = lowered_reporting("main :: fn() -> f32 = 16777217\n");
    assert!(report_inexact.contains("E273"), "2^24 + 1 is not an `f32`, got:\n{report_inexact}");
}

/// A trait in a parameter's place is a bound satisfied structurally (Rust-like traits with no `impl`): `+ :: fn.op(a: Add,
/// b: a.Type)` is one `+` for every type with an `add`, and adds to the library's `+` rather than hiding it. `Add.add(a, b)`
/// calls the member the trait names, of `a`'s type. A type without `add` gets no `+` (E276).
#[test]
fn traits_bound_parameters_and_operators() {
    let base = "V :: struct { x: i32, y: i32 }
Add :: trait {
    add :: fn(self, b: Self) -> Self
}
extend V {
    add :: fn(self, b: V) -> V = V.{ x = self.x + b.x, y = self.y + b.y }
}
W :: struct { x: i32 }
";
    for body in [
        "plus :: fn(a: some Add, b: a.Type) -> a.Type = a.add(b)\nmain :: fn() -> i32 {\n v := plus(V.{ x = 1, y = 2 }, V.{ x = 3, y = 4 })\n return v.x + v.y\n}\n",
        "+ :: fn.op(a: some Add, b: a.Type) -> a.Type = a.add(b)\nmain :: fn() -> i32 {\n v := V.{ x = 1, y = 2 } + V.{ x = 3, y = 4 }\n return v.x + v.y\n}\n",
        "main :: fn() -> i32 {\n v := Add.add(V.{ x = 1, y = 2 }, V.{ x = 3, y = 4 })\n return v.x + v.y\n}\n",
    ] {
        assert_eq!(run(&format!("{base}{body}"), &[]), Ok(Value::Int(10)), "{body}");
    }
    let wrong = format!("{base}+ :: fn.op(a: some Add, b: a.Type) -> a.Type = a.add(b)\nmain :: fn() -> i32 {{\n w := W.{{ x = 1 }} + W.{{ x = 2 }}\n return w.x\n}}\n");
    let (_, report) = lowered_reporting(&wrong);
    assert!(report.contains("E276"), "{report}");
}

/// A trait written as a compile-time function over `Requires` (`fn.trait`): its body's registrations are what it asks, so it
/// bounds a parameter as the sugar does. A type satisfies it when it has each member and field (refined traits' too, through
/// `r.extends`) and meets each `r.require` with the subject bound to it.
#[test]
fn fn_trait_bodies_register_requirements() {
    let base = "use std.core.trait
V :: struct { x: i32, name: i32 }
W :: struct { x: i32 }
extend V {
    bark :: fn(self) -> i32 = self.x * 2
}
extend W {
    bark :: fn(self) -> i32 = self.x
}
Named :: fn.trait(r: Requires($T)) {
    r.field(\"name\", i32)
}
Bark :: fn.trait(r: Requires($T)) {
    r.method(\"bark\", fn() -> i32)
    r.extends(Named)
}
Wide :: fn.trait(r: Requires($T)) {
    r.require(T.Info.bits >= 32, \"needs at least 32 bits\")
}
loud :: fn(a: some Bark) -> i32 = a.bark() + 1
big :: fn(a: some Wide) -> i32 = 7
";
    assert_eq!(run(&format!("{base}main :: fn() -> i32 = loud(V.{{ x = 20, name = 0 }})\n"), &[]), Ok(Value::Int(41)));
    assert_eq!(run(&format!("{base}main :: fn() -> i32 = Bark.bark(V.{{ x = 21, name = 0 }})\n"), &[]), Ok(Value::Int(42)));
    assert_eq!(run(&format!("{base}main :: fn() -> i32 {{\n w: i64 = 1\n return big(w)\n}}\n"), &[]), Ok(Value::Int(7)));
    // `W` has no field `name` (from `Named`, which `Bark` refines); an `i8` fails `Wide`'s condition
    for wrong in ["main :: fn() -> i32 = loud(W.{ x = 20 })\n", "main :: fn() -> i32 {\n n: i8 = 1\n return big(n)\n}\n"] {
        let (_, report) = lowered_reporting(&format!("{base}{wrong}"));
        assert!(report.contains("E276"), "{wrong}: {report}");
    }
}

/// `where Tr(T)` at a call is the same structural check as a bound; a member with another signature doesn't satisfy a
/// trait (its receiver, parameters and result are compared, the subject bound to the type).
#[test]
fn where_clauses_and_signatures_check_traits() {
    let base = "V :: struct { x: i32 }
W :: struct { x: i32 }
Show :: trait {
    show :: fn(self) -> i32
}
extend V {
    show :: fn(self) -> i32 = self.x
}
extend W {
    show :: fn(self) -> bool = true
}
twice :: fn(a: $T) -> i32 where Show(T) = a.show() * 2
";
    assert_eq!(run(&format!("{base}main :: fn() -> i32 = twice(V.{{ x = 21 }})\n"), &[]), Ok(Value::Int(42)));
    let (_, report) = lowered_reporting(&format!("{base}main :: fn() -> i32 = twice(W.{{ x = 21 }})\n"));
    assert!(report.contains("E276"), "{report}");
}

/// Overloads that differ only in their result (Swift's rule): the type expected where the call is read picks one (a typed
/// local, a parameter, a return); with none expected it is E313, listing them.
#[test]
fn overloads_on_the_result_type() {
    let base = "zero :: fn() -> i32 = 0
zero :: fn() -> i64 = 5
";
    let typed = format!("{base}main :: fn() -> i64 {{\n a: i32 = zero()\n b: i64 = zero()\n return a.to(i64) + b\n}}\n");
    assert_eq!(run(&typed, &[]), Ok(Value::Int(5)));
    assert_eq!(run(&format!("{base}take :: fn(x: i64) -> i64 = x\nmain :: fn() -> i64 = take(zero())\n"), &[]), Ok(Value::Int(5)));
    assert_eq!(run(&format!("{base}main :: fn() -> i64 = zero()\n"), &[]), Ok(Value::Int(5)));
    let (_, report) = lowered_reporting(&format!("{base}main :: fn() -> i64 {{\n x := zero()\n return 1\n}}\n"));
    assert!(report.contains("E313") && report.contains("zero :: fn() -> i32"), "{report}");
}

/// A name glued to a string is its prefix: a type gives the string that type through its `fromString` (`Path"/tmp"`); a
/// function declared `fn.prefix` is given the string (`count"hello"`). Any other name is E314.
#[test]
fn string_prefixes() {
    let src = "use std.core.str
use std.core.slice
Path :: struct { bytes: Slice(u8) }
extend Path {
    fromString :: fn(bytes: Slice(u8)) -> Self = Self.{ bytes = bytes }
}
count :: fn.prefix(text: str) -> i64 = text.len().to(i64) * 10
main :: fn() -> i64 {
    p := Path\"/tmp\"
    return p.bytes.len().to(i64) + count\"hello\"
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(54)));
    let (_, report) = lowered_reporting("use std.core.str\nmain :: fn() -> i32 {\n    q := zz\"x\"\n    return 1\n}\n");
    assert!(report.contains("E314"), "{report}");
}

/// `e.(T)` says the type `e` is, without a declaration, so the call chains: an overload on the result picks by it, a
/// literal takes it, and a value of another type is a mismatch (nothing converts).
#[test]
fn ascription_picks_a_result_overload_inline() {
    let base = "zero :: fn() -> i32 = 2
zero :: fn() -> i64 = 5
";
    assert_eq!(run(&format!("{base}main :: fn() -> i64 = zero().(i64) + zero().(i32).to(i64)\n"), &[]), Ok(Value::Int(7)));
    assert_eq!(run("main :: fn() -> i64 {\n    k := 300.(i64)\n    return k\n}\n", &[]), Ok(Value::Int(300)));
    let (_, report) = lowered_reporting("main :: fn() -> i64 {\n    k: i32 = 1\n    return k.(i64)\n}\n");
    assert!(report.contains("E270"), "{report}");
}

/// Lowers and runs `src` after applying `configure` to the [`Frontend`] (for custom targets, build config, defines).
fn run_with(src: &str, configure: impl FnOnce(&mut Frontend)) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    configure(&mut fe);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", format!("use std.core.base\n{src}"));
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("a main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    assert!(report.is_empty(), "{report}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
}

/// `@compiler(Target.*)` hooks fold in `#if` (skipping untaken branches) and lower cleanly to runtime values.
#[test]
fn core_build_target_and_build_info() {
    use dark_lang_features::target::TargetSpec;
    use dark_lang_frontend::workspace::{BuildConfig, BuildMode, OptLevel};

    // 1. Default host target: comptime `#if` and runtime queries agree
    let src = "use std.core.compiler.{ target, host, info, inComptime }
main :: fn() -> i64 {
    score: i64 = 0
    #if target().pointerWidth == 64 {
        score += 10
    } else {
        // untaken branch: invalid code must be skipped
        score += nonexistent_symbol()
    }
    #if info().isDebug() {
        score += 20
    } else {
        score += nonexistent_symbol()
    }
    #if inComptime() {
        score += 30
    } else {
        score += nonexistent_symbol()
    }
    // runtime `inComptime()` must be false, while `#run inComptime()` must be true
    if !inComptime() {
        score += 40
    }
    ct := #run inComptime()
    if ct {
        score += 50
    }
    // target() == host() by default
    if target().pointerWidth == host().pointerWidth && target().simdLanes(f32) >= 1 {
        score += 60
    }
    return score
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(210)));

    // 2. Cross-compilation: `target()` reflects Linux x86_64 musl while `host()` stays the real host
    let cross_src = "use std.core.compiler.{ target, host, info }
main :: fn() -> i64 {
    score: i64 = 0
    #if target().os == .linux && target().arch == .x86_64 && target().env == .musl && target().isUnix() && !target().isApple() {
        score += 100
    } else {
        score += nonexistent_symbol()
    }
    #if target().abi == .sysV && target().isLittleEndian() && !target().requiresLibc() {
        score += 20
    } else {
        score += nonexistent_symbol()
    }
    #if info().isRelease() && !info().isDebug() && info().opt == .speed && info().lto && !info().linkLibc && !info().safetyChecks {
        score += 3
    } else {
        score += nonexistent_symbol()
    }
    // runtime fields match too
    t := target()
    if t.os == .linux && t.arch == .x86_64 && t.env == .musl && t.pointerWidth == 64 && t.cacheLineSize == 64 {
        score += 1000
    }
    // host() still matches the actual host machine (not overridden by set_target)
    if host().pointerWidth == 64 || host().pointerWidth == 32 {
        score += 1
    }
    return score
}
";
    let linux_musl: TargetSpec = "x86_64-unknown-linux-musl".parse().expect("valid triple");
    let got = run_with(cross_src, |fe| {
        let mut cfg = BuildConfig::host();
        cfg.target = linux_musl.clone();
        cfg.mode = BuildMode::Release;
        cfg.opt = OptLevel::Speed;
        cfg.lto = true;
        cfg.link_libc = false;
        cfg.safety_checks = false;
        fe.set_build_config(cfg);
    });
    assert_eq!(got, Ok(Value::Int(1124)));
}

/// `Target.hasFeature`, `Target.simdLanes`, and `std.core.build.define` work in both `#if`/constants and runtime code.
#[test]
fn core_build_features_simd_and_define() {
    use dark_lang_features::target::TargetSpec;
    use dark_lang_frontend::comptime::value::CtValue;

    let mut x86_avx2: TargetSpec = "x86_64-unknown-linux-gnu".parse().expect("valid triple");
    x86_avx2.features.push("+avx2".to_string());
    x86_avx2.vec_ext = dark_lang_features::simd::VecExt::Avx2;

    let src = "use std.core.compiler.{ target, define }
use std.core.str
PORT :: define(i32, \"PORT\").unwrapOr(80)
MISSING :: define(i32, \"MISSING\").unwrapOr(99)
VER :: define(str, \"VERSION\").unwrapOr(\"dev\")
main :: fn() -> i64 {
    score: i64 = 0
    #if target().hasFeature(\"avx2\") && !target().hasFeature(\"neon\") {
        score += 10
    } else {
        score += nonexistent_symbol()
    }
    #if target().simdLanes(f32) == 8 && target().simdLanes(f64) == 4 {
        score += 20
    } else {
        score += nonexistent_symbol()
    }
    #if define(i32, \"PORT\").isSome() && define(i32, \"MISSING\").isNone() {
        score += 30
    } else {
        score += nonexistent_symbol()
    }
    // runtime calls to hasFeature, simdLanes, and define
    if target().hasFeature(\"avx2\") && !target().hasFeature(\"neon\") {
        score += 1
    }
    score += target().simdLanes(f32).to(i64)
    score += PORT
    score += MISSING
    // runtime define returning Option(i32)
    p := define(i32, \"PORT\").unwrapOr(0)
    m := define(i32, \"MISSING\").unwrapOr(7)
    bad := define(bool, \"PORT\").unwrapOr(false)
    if !bad {
        score += p.to(i64) + m.to(i64)
    }
    if VER.len() == 5 {
        score += 100
    }
    return score
}
";
    let got = run_with(src, |fe| {
        fe.set_target(x86_avx2);
        fe.define("PORT", CtValue::Int(8080));
        fe.define("VERSION", CtValue::Bytes(b"1.2.3".to_vec().into()));
    });
    // 10 + 20 + 30 + 1 + 8 + 8080 + 99 + 8080 + 7 + 100 = 16435
    assert_eq!(got, Ok(Value::Int(16435)));
}

/// `#run` returns payload-bearing enums (`Option`, custom enums), fixed arrays, arbitrary `Slice(T)` (structs, `str`,
/// `Option`), and SIMD vectors, lowering them to relocatable constants and running cleanly on the VM.
#[test]
fn run_returns_payload_enums_arrays_slices_and_vectors() {
    let src = "use std.core.option.{ Option }
use std.core.str
use std.core.slice.{ Slice }
use std.core.ptr.{ Ptr }
use std.core.array.{ FixedArray }

libc :: @library(\"c\")
@import(libc, cc = .c) malloc :: fn(size: usize) -> Ptr(u8)

Point :: struct { x: i64, y: i64 }
Expr :: enum { empty, num(i64), pair(i64, i64) }

make_some :: fn() -> Option(i64) = .some(42)
make_none :: fn() -> Option(i64) = .none
make_opt_str :: fn() -> Option(str) = .some(\"hello\")
make_expr :: fn() -> Expr = .pair(10, 20)
make_arr :: fn() -> FixedArray(i64, 3) = [1, 2, 3]
make_pts :: fn() -> Slice(Point) {
    raw := malloc(32)
    p := #ir(%r = raw) -> Ptr(Point) {
        scf.yield %r : !llvm.ptr
    }
    unsafe {
        p.write(Point.{ x = 3, y = 4 })
        p.add(1).write(Point.{ x = 5, y = 6 })
    }
    return unsafe { Slice(Point).fromRaw(p, 2) }
}
make_strs :: fn() -> Slice(str) {
    raw := malloc(80)
    p := #ir(%r = raw) -> Ptr(str) {
        scf.yield %r : !llvm.ptr
    }
    unsafe {
        p.write(\"ab\")
        p.add(1).write(\"cde\")
    }
    return unsafe { Slice(str).fromRaw(p, 2) }
}
make_vec :: fn() -> i32x4 {
    return #ir() -> i32x4 {
        %c1 = arith.constant 1 : i32
        %c2 = arith.constant 2 : i32
        %c3 = arith.constant 3 : i32
        %c4 = arith.constant 4 : i32
        %v = vector.from_elements %c1, %c2, %c3, %c4 : vector<4xi32>
        scf.yield %v : vector<4xi32>
    }
}

main :: fn() -> i64 {
    score: i64 = 0
    a := #run make_some()
    b := #run make_none()
    s := #run make_opt_str()
    e := #run make_expr()
    arr := #run make_arr()
    pts := #run make_pts()
    strs := #run make_strs()
    v := #run make_vec()

    score += a.unwrapOr(0)
    score += b.unwrapOr(5)
    score += s.unwrapOr(\"\").len().to(i64)
    score += match e {
        .empty => 0,
        .num(n) => n,
        .pair(l, r) => l + r,
    }
    arrSum := #ir(!A = FixedArray(i64, 3), %xs = arr) -> i64 {
        %e0 = array.extract %xs, 0 : A
        %e1 = array.extract %xs, 1 : A
        %e2 = array.extract %xs, 2 : A
        %s0 = arith.addi %e0, %e1 : i64
        %s1 = arith.addi %s0, %e2 : i64
        scf.yield %s1 : i64
    }
    score += arrSum
    unsafe {
        p0 := pts.asPtr().read()
        p1 := pts.asPtr().add(1).read()
        score += p0.x + p0.y + p1.x + p1.y
        s0 := strs.asPtr().read()
        s1 := strs.asPtr().add(1).read()
        score += (s0.len() + s1.len()).to(i64)
    }
    vsum := #ir(%vec = v) -> i32 {
        %r = vector.reduction <add>, %vec : vector<4xi32> into i32
        scf.yield %r : i32
    }
    score += vsum.to(i64)
    return score
}
";
    // 42 + 5 + 5 + 30 + 6 + 18 + 5 + 10 = 121
    assert_eq!(run(src, &[]), Ok(Value::Int(121)));
}

/// `#run` snapshots pointers (`Ptr(T)`), pointer-to-pointer (`Ptr(Ptr(T))`), structs containing pointers/strings/`Option(Ptr)`,
/// shared DAG pointers (preserving pointer identity), and cyclic graphs into relocatable read-only globals.
#[test]
fn run_returns_pointers_ptr_to_ptr_linked_list_dag_and_cycles() {
    let src = "use std.core.option.{ Option }
use std.core.str
use std.core.ptr.{ Ptr }

libc :: @library(\"c\")
@import(libc, cc = .c) malloc :: fn(size: usize) -> Ptr(u8)

Node :: struct {
    val: i64,
    label: str,
    next: Option(Ptr(Node)),
}

Pair :: struct {
    a: Ptr(i64),
    b: Ptr(i64),
}

Cycle :: struct {
    val: i64,
    next: Ptr(Cycle),
}

alloc :: fn($T: type, bytes: usize) -> Ptr(T) {
    raw := malloc(bytes)
    return #ir(%r = raw) -> Ptr(T) {
        scf.yield %r : !llvm.ptr
    }
}

make_ptr :: fn() -> Ptr(i64) {
    p := alloc(i64, 8)
    unsafe { p.write(100) }
    return p
}

make_ptr_ptr :: fn() -> Ptr(Ptr(i64)) {
    inner := alloc(i64, 8)
    outer := alloc(Ptr(i64), 8)
    unsafe {
        inner.write(200)
        outer.write(inner)
    }
    return outer
}

make_list :: fn() -> Ptr(Node) {
    tail := alloc(Node, 64)
    head := alloc(Node, 64)
    unsafe {
        tail.write(Node.{ val = 20, label = \"tail\", next = .none })
        head.write(Node.{ val = 10, label = \"head!\", next = .some(tail) })
    }
    return head
}

make_dag :: fn() -> Pair {
    shared := alloc(i64, 8)
    unsafe { shared.write(77) }
    return Pair.{ a = shared, b = shared }
}

make_cycle :: fn() -> Ptr(Cycle) {
    n1 := alloc(Cycle, 16)
    n2 := alloc(Cycle, 16)
    unsafe {
        n1.write(Cycle.{ val = 11, next = n2 })
        n2.write(Cycle.{ val = 22, next = n1 })
    }
    return n1
}

LIST :: #run make_list()

main :: fn() -> i64 {
    score: i64 = 0
    p := #run make_ptr()
    pp := #run make_ptr_ptr()
    dag := #run make_dag()
    cyc := #run make_cycle()

    unsafe {
        score += p.read()
        score += pp.read().read()

        // Traverse module-level `#run` linked list with `str` and `Option(Ptr(Node))`
        h := LIST.read()
        score += h.val + h.label.len().to(i64)
        match h.next {
            .some(tp) => {
                t := tp.read()
                score += t.val + t.label.len().to(i64)
            }
            .none => {}
        }

        // Shared DAG preserves pointer identity!
        if dag.a.addr() == dag.b.addr() {
            score += dag.a.read() + dag.b.read()
        }

        // Cyclic graph: terminates at comptime and links back to itself at runtime!
        c1 := cyc.read()
        c2 := c1.next.read()
        c3 := c2.next.read()
        if c2.next.addr() == cyc.addr() {
            score += c1.val + c2.val + c3.val
        }
    }
    return score
}
";
    // 100 + 200 + (10 + 5) + (20 + 4) + (77 + 77) + (11 + 22 + 11) = 537
    assert_eq!(run(src, &[]), Ok(Value::Int(537)));
}

/// `#run` validates every pointer against live VM heap/runtime memory before dereferencing:
/// freed pointers, wild addresses, out-of-bounds pointers, and escaping stack pointers are cleanly rejected.
#[test]
fn run_rejects_invalid_and_dangling_pointers() {
    let header = "use std.core.ptr.{ Ptr }
libc :: @library(\"c\")
@import(libc, cc = .c) malloc :: fn(size: usize) -> Ptr(u8)
@import(libc, cc = .c) free :: fn(p: Ptr(u8))
";

    let flat = |s: String| s.split_whitespace().collect::<Vec<_>>().join(" ");

    // 1. Dangling (freed) pointer
    let dangling = format!("{header}
bad :: fn() -> Ptr(i64) {{
    raw := malloc(8)
    p := #ir(%r = raw) -> Ptr(i64) {{ scf.yield %r : !llvm.ptr }}
    unsafe {{ p.write(1) }}
    free(raw)
    return p
}}
main :: fn() -> i64 {{
    p := #run bad()
    return unsafe {{ p.read() }}
}}
");
    let err = flat(run(&dangling, &[]).expect_err("freed pointer must fail"));
    assert!(err.contains("dangling compile-time pointer"), "{err}");

    // 2. Wild / arbitrary integer address
    let wild = format!("{header}
bad :: fn() -> Ptr(i64) {{
    return #ir() -> Ptr(i64) {{
        %a = arith.constant 1193046 : i64
        %p = llvm.inttoptr %a : i64 to !llvm.ptr
        scf.yield %p : !llvm.ptr
    }}
}}
main :: fn() -> i64 {{
    p := #run bad()
    return unsafe {{ p.read() }}
}}
");
    let err = flat(run(&wild, &[]).expect_err("wild address must fail"));
    assert!(err.contains("does not point into live compile-time VM memory"), "{err}");

    // 3. Out-of-bounds pointer (4-byte allocation read as 8-byte `i64`)
    let oob = format!("{header}
bad :: fn() -> Ptr(i64) {{
    raw := malloc(4)
    return #ir(%r = raw) -> Ptr(i64) {{ scf.yield %r : !llvm.ptr }}
}}
main :: fn() -> i64 {{
    p := #run bad()
    return unsafe {{ p.read() }}
}}
");
    let err = flat(run(&oob, &[]).expect_err("out-of-bounds pointer must fail"));
    assert!(err.contains("past the end of its 4-byte VM allocation"), "{err}");

    // 4. Escaping stack pointer (`llvm.alloca`)
    let stack = format!("{header}
bad :: fn() -> Ptr(i64) {{
    return #ir() -> Ptr(i64) {{
        %one = arith.constant 1 : i64
        %p = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
        scf.yield %p : !llvm.ptr
    }}
}}
main :: fn() -> i64 {{
    p := #run bad()
    return unsafe {{ p.read() }}
}}
");
    let err = flat(run(&stack, &[]).expect_err("stack pointer must fail"));
    assert!(err.contains("does not point into live compile-time VM memory"), "{err}");
}

#[test]
fn run_embeds_updated_meta_and_build_structs_at_runtime() {
    let src = "use std.core.ptr.{ Ptr }
use std.core.slice.{ Slice }
use std.core.str.{ str }
use std.core.meta.{ Capability, Symbol, Output, Hint }
use std.core.compiler.{ Args, Artifact }

libc :: @library(\"c\")
@import(libc, cc = .c) malloc :: fn(size: usize) -> Ptr(u8)

alloc :: fn($T: type, bytes: usize) -> Ptr(T) {
    raw := malloc(bytes)
    return #ir(%r = raw) -> Ptr(T) { scf.yield %r : !llvm.ptr }
}

makeArtifact :: fn() -> Artifact = .{
    path = \"target/app\",
    target = \"aarch64-apple-darwin\",
    size = 8192,
}

makeArgs :: fn() -> Args {
    p := alloc(str, 128)
    unsafe {
        p.write(\"--release\")
        p.add(1).write(\"--verbose\")
    }
    return .{ raw = unsafe { Slice(str).fromRaw(p, 2) } }
}

makeGrants :: fn() -> Slice(Capability) {
    p := alloc(Capability, 256)
    c0: Capability = .net
    c1: Capability = .fsRead(\"*.dk\")
    unsafe {
        p.write(c0)
        p.add(1).write(c1)
    }
    return unsafe { Slice(Capability).fromRaw(p, 2) }
}

makeOutput :: fn() -> Output {
    p := alloc(Symbol, 256)
    unsafe {
        p.write(Symbol.{ name = \"main\", size = 128 })
        p.add(1).write(Symbol.{ name = \"helper\", size = 64 })
    }
    return .{
        target = \"linux-x64\",
        symbols = unsafe { Slice(Symbol).fromRaw(p, 2) },
    }
}

makeHint :: fn() -> Hint = .{ text = \"try `foo`\", fix = .some(\"foo\") }

CONST_ART    :: #run makeArtifact()
CONST_GRANTS :: #run makeGrants()

main :: fn() -> i64 {
    art    := #run makeArtifact()
    cli    := #run makeArgs()
    output := #run makeOutput()
    h      := #run makeHint()

    if art.size != 8192 { return 1 }
    if art.path.len() != 10 { return 2 }
    if CONST_ART.size != 8192 { return 3 }
    if cli.raw.len() != 2 { return 4 }
    if cli.raw[0].len() != 9 { return 5 }

    if CONST_GRANTS.len() != 2 { return 6 }
    match CONST_GRANTS[1] {
        .fsRead(glob) => { if glob.len() != 4 { return 7 } },
        _ => { return 8 },
    }

    if output.symbols.len() != 2 { return 9 }
    if output.symbols[0].size != 128 || output.symbols[1].size != 64 { return 10 }
    match h.fix {
        .some(s) => { if s.len() != 3 { return 11 } },
        .none => { return 12 },
    }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn keypaths_run_end_to_end_reads_writes_composition_offsets_and_cases() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.keypath.{ KeyPath, CasePath, offsetOf }

@repr(c)
CAddr :: struct {
    tag: u8,
    zip: i32,
}

// Explicitly reordered struct (`b: i32` reordered to offset 0, `a: u8` to offset 4, `c: u8` to offset 5)
@repr(reorder)
Reordered :: struct {
    a: u8,
    b: i32,
    c: u8,
}

User :: struct {
    id: i32,
    addr: CAddr,
}

OFF_ZIP :: offsetOf(\\CAddr.zip)
OFF_REORDERED_B :: offsetOf(\\Reordered.b)
OFF_REORDERED_A :: offsetOf(\\Reordered.a)

readField :: fn(u: User, kp: KeyPath(User, i32)) -> i32 = u[kp]

writeField :: fn(u: inout User, kp: KeyPath(User, i32), v: i32) {
    u[kp] = v
}

main :: fn() -> i64 {
    // 1. Compile-time offsets match DIL layout (both @repr(c) and default reordered!)
    if OFF_ZIP != 4 { return 1 }
    if OFF_REORDERED_B != 0 { return 2 }
    if OFF_REORDERED_A != 4 { return 3 }
    if offsetOf(\\User.addr.zip) != (\\User.addr).then(\\CAddr.zip).offset() { return 4 }

    // 2. Runtime KeyPath read & write on nested struct + composition `.then(...)`
    u := User.{ id = 10, addr = .{ tag = 7, zip = 12345 } }
    kp_id := \\User.id
    kp_zip := (\\User.addr).then(\\CAddr.zip)
    if readField(u, kp_id) != 10 { return 5 }
    if readField(u, kp_zip) != 12345 { return 6 }
    if u[\\.addr.zip] != 12345 { return 7 }

    writeField(&u, kp_zip, 90210)
    if u.addr.zip != 90210 { return 8 }
    u[\\.id] = 42
    if u[kp_id] != 42 { return 9 }

    // 3. Reordered struct runtime KeyPath read & write
    r := Reordered.{ a = 5, b = 1000, c = 9 }
    kpb := \\Reordered.b
    kpa := \\Reordered.a
    if r[kpb] != 1000 { return 10 }
    if r[kpa] != 5 { return 11 }
    r[kpb] = 2000
    r[kpa] = 6
    if r.b != 2000 || r.a != 6 || r.c != 9 { return 12 }

    // 4. Tuple KeyPath read & write
    t := (11, 22)
    tkp := \\(isize, isize).1
    if t[tkp] != 22 { return 13 }
    t[tkp] = 33
    if t.0 != 11 || t.1 != 33 { return 14 }

    // 5. Compile-time `.name()` and `.path()` metadata
    if (\\User.addr.zip).name().len() != 3 { return 15 }
    if (\\User.addr.zip).path().len() != 8 { return 16 }

    // 6. Enum CasePath `.embed(...)` and `.extract(...)`
    opt := (\\Option(i32).some).embed(77)
    match (\\Option(i32).some).extract(opt) {
        .some(v) => { if v != 77 { return 17 } },
        .none => { return 18 },
    }
    empty: Option(i32) = .none
    match (\\Option(i32).some).extract(empty) {
        .some(_) => { return 19 },
        .none => {},
    }

    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn wildcard_discards_evaluate_side_effects_and_never_bind() {
    let src = "\
use std.core.base
use std.core.ops

_ :: 10
_ :: 20

bump :: fn(x: inout i64, by: i64) -> i64 {
    x += by
    return x
}

ignoreTwo :: fn(_: i64, _: i64) -> i64 = 7

main :: fn() -> i64 {
    total: i64 = 0
    _ = 3
    _ := 4
    _: i64 = 5
    _ :: 6
    _ = bump(&total, 10)
    _ := bump(&total, 20)
    _: i64 = bump(&total, 5)
    return total + ignoreTwo(1, 2)
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(42));
}

#[test]
fn dyn_fat_pointer_inout_fields_and_custom_containers() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.ptr.{ Ptr }
use std.core.dyn.{ Dyn, VTable, Witness, FromDyn, FromDynOwned, DynDispatch }
use std.core.trait.{ Requires }

// 1. Basic read-only trait + heterogeneous dispatch (implicit & explicit `.asDyn`)
Shape :: trait {
    area :: fn(self) -> i64
}

Rect :: struct { w: i64, h: i64 }
extend Rect: Shape {
    area :: fn(self) -> i64 = self.w * self.h
}

Square :: struct { s: i64 }
extend Square: Shape {
    area :: fn(self) -> i64 = self.s * self.s
}

measure :: fn(s: Dyn(Shape)) -> i64 = s.area()

// 2. Mutable `inout self` trait + forwarding `inout Dyn`
Counter :: trait {
    add :: fn(inout self, n: i64)
    value :: fn(self) -> i64
}

MyCounter :: struct { total: i64 }
extend MyCounter: Counter {
    add :: fn(inout self, n: i64) { self.total += n }
    value :: fn(self) -> i64 = self.total
}

bumpTwice :: fn(c: inout Dyn(Counter), n: i64) {
    c.add(n)
    c.add(n)
}

forwardBump :: fn(c: inout Dyn(Counter), n: i64) {
    bumpTwice(&c, n)
}

incDirect :: fn(c: inout MyCounter, n: i64) {
    c.total += n
}

// 3. Trait with a required field read via vtable offset
Identified :: fn.trait(r: Requires($T)) {
    r.field(\"id\", i64)
    r.method(\"tag\", fn() -> i64)
}

Entity :: struct { pad: i64, id: i64 }
extend Entity: Identified {
    tag :: fn(self) -> i64 = self.pad + self.id
}

readId :: fn(e: Dyn(Identified)) -> i64 = e.id + e.tag()

// 4. Custom user-defined inline container using KeyPath `Witness.method(\\.add)` (ZERO strings, no vtable!)
FastCounter :: struct {
    data: Ptr(u8),
    addFn: fn(Ptr(u8), i64) -> (),
    getFn: fn(Ptr(u8)) -> i64,
    objSize: usize,
    objAlign: usize,
}

extend FastCounter: FromDyn(Counter) {
    @unsafe
    fromDyn :: fn(data: Ptr(u8), $w: Witness($T, Counter)) -> Self = .{
        data = data,
        addFn = w.method(\\.add),
        getFn = w.method(\\.value),
        objSize = w.size(),
        objAlign = w.align(),
    }

    push :: fn(inout self, n: i64) {
        self.addFn(self.data, n)
    }

    read :: fn(self) -> i64 = self.getFn(self.data)
}

useFast :: fn(fc: inout FastCounter, n: i64) -> i64 {
    fc.push(n)
    return fc.read()
}

// 5. Custom user-defined `DynDispatch` container with reversed field layout + `vtable.size()` / `vtable.align()`
CustomDyn :: struct($Tr: type) {
    vt: Ptr(VTable(Tr)),
    ptr: Ptr(u8),
}

extend CustomDyn($Tr): FromDyn(Tr), DynDispatch(Tr) {
    @unsafe
    fromDyn :: fn(data: Ptr(u8), $w: Witness($T, Tr)) -> Self = .{
        vt = w.vtable(),
        ptr = data,
    }

    @unsafe
    dynData :: fn(self) -> Ptr(u8) = self.ptr

    @unsafe
    dynVTable :: fn(self) -> Ptr(VTable(Tr)) = self.vt
}

measureCustom :: fn(s: CustomDyn(Shape)) -> i64 {
    sz := s.vt.size()
    al := s.vt.align()
    if sz == 0 || al == 0 { return -1 }
    return s.area()
}

// 6. Custom `FromDyn` capturing compile-time `w.fieldOffset(\\.id)`
IdProbe :: struct {
    idOffset: usize,
}

extend IdProbe: FromDyn(Identified) {
    @unsafe
    fromDyn :: fn(data: Ptr(u8), $w: Witness($T, Identified)) -> Self = .{
        idOffset = w.fieldOffset(\\.id),
    }
}

probeIdOffset :: fn(p: IdProbe) -> usize = p.idOffset

// 7. Custom `FromDynOwned` taking ownership of `value: move $T`
OwnedShapeMeta :: struct {
    vt: Ptr(VTable(Shape)),
    size: usize,
}

extend OwnedShapeMeta: FromDynOwned(Shape) {
    fromDynOwned :: fn(value: move $T, $w: Witness(T, Shape)) -> Self {
        _ = value
        return .{ vt = w.vtable(), size = w.size() }
    }
}

inspectOwned :: fn(o: OwnedShapeMeta) -> usize = o.size + o.vt.align()

main :: fn() -> i64 {
    // 1. Implicit coercion & `.asDyn`
    r := Rect.{ w = 3, h = 4 }
    sq := Square.{ s = 5 }
    if measure(r) != 12 { return 1 }
    if measure(sq) != 25 { return 2 }
    d := r.asDyn(Shape)
    if d.area() != 12 { return 3 }

    // 2. Mutable `inout Dyn` + forwarding + mixing regular `inout`
    c := MyCounter.{ total = 10 }
    incDirect(&c, 5)          // 15
    forwardBump(&c, 10)       // 15 + 20 = 35
    if c.total != 35 { return 4 }

    // 3. Required field + method through vtable
    e := Entity.{ pad = 100, id = 7 }
    if readId(e) != 114 { return 5 }

    // 4. Custom inline `FastCounter` with KeyPath `w.method(\\.add)` & `w.method(\\.value)`
    c2 := MyCounter.{ total = 1 }
    got := useFast(&c2, 41)
    if got != 42 || c2.total != 42 { return 6 }

    // 5. Custom `DynDispatch` container with reversed layout + `vtable.size()` / `vtable.align()`
    //    AND bidirectional `asDyn` inference (`c: CustomDyn(Shape) = r.asDyn(Shape)`, `r.asDyn()`, `r.asDyn(CustomDyn(Shape))`)
    if measureCustom(r) != 12 { return 7 }
    if measureCustom(sq) != 25 { return 8 }
    cd1: CustomDyn(Shape) = r.asDyn(Shape)
    if cd1.area() != 12 { return 11 }
    cd2: CustomDyn(Shape) = sq.asDyn()
    if cd2.area() != 25 { return 12 }
    cd3 := r.asDyn(CustomDyn(Shape))
    if cd3.area() != 12 { return 13 }

    // 6. `Witness.fieldOffset(\\.id)` on `Entity.{ pad: i64, id: i64 }`
    if probeIdOffset(e) != 8 { return 9 }

    // 7. `FromDynOwned(Shape)` with moved value + `w.vtable()` + `w.size()`
    if inspectOwned(Rect.{ w = 2, h = 3 }) != 24 { return 10 }

    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn universal_bidirectional_type_placeholder_inference() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.array.{ FixedArray }
use std.core.keypath.{ KeyPath }
use std.core.ptr.{ Ptr }
use std.core.dyn.{ Dyn, VTable, Witness, FromDyn, DynDispatch }

Pair :: struct($A: type, $B: type) {
    first: A,
    second: B,
}

Point :: struct { x: i64, y: i64 }

Shape :: trait { area :: fn(self) -> i64 }
Rect :: struct { w: i64, h: i64 }
extend Rect: Shape { area :: fn(self) -> i64 = self.w * self.h }

CustomDyn :: struct($Tr: type) {
    vt: Ptr(VTable(Tr)),
    ptr: Ptr(u8),
}
extend CustomDyn($Tr): FromDyn(Tr), DynDispatch(Tr) {
    @unsafe fromDyn :: fn(data: Ptr(u8), $w: Witness($T, Tr)) -> Self = .{ vt = w.vtable(), ptr = data }
    @unsafe dynData :: fn(self) -> Ptr(u8) = self.ptr
    @unsafe dynVTable :: fn(self) -> Ptr(VTable(Tr)) = self.vt
}

main :: fn() -> i64 {
    // 1. Bare `_`
    x: _ = 10
    if x != 10 { return 1 }

    // 2. Enum `Option(_)` from `.some(...)` AND from ascription `(.some(7)).(Option(_))`
    o: Option(_) = .some(42)
    match o {
        .some(v) => { if v != 42 { return 2 } },
        .none => { return 3 },
    }
    o2 := (.some(7)).(Option(_))
    match o2 {
        .some(v) => { if v != 7 { return 4 } },
        .none => { return 5 },
    }

    // 3. Generic struct `Pair(_, i64)` with implicit struct literal (first inferred as bool, second gets i64!)
    p: Pair(_, i64) = .{ first = true, second = 99 }
    if !p.first || p.second != 99 { return 6 }

    // 4. Nested generic: `Option(Pair(_, i64))`
    nested: Option(Pair(_, i64)) = .some(.{ first = true, second = 123 })
    match nested {
        .some(np) => { if !np.first || np.second != 123 { return 7 } },
        .none => { return 8 },
    }

    // 5. Partial tuple `(_, i64)`
    t: (_, i64) = (true, 55)
    if !t.0 || t.1 != 55 { return 9 }

    // 6. FixedArray element and/or length placeholders
    a1: FixedArray(i64, _) = [1, 2, 3]
    a2: FixedArray(_, 2) = [10, 20]
    a3: FixedArray(_, _) = [4, 5]
    _ = a1
    _ = a2
    _ = a3

    // 7. KeyPath placeholders (`KeyPath(Point, _)` and `KeyPath(_, i64)`)
    pt := Point.{ x = 11, y = 22 }
    kp1: KeyPath(Point, _) = \\.y
    kp2: KeyPath(_, i64) = \\Point.x
    if pt[kp1] != 22 || pt[kp2] != 11 { return 10 }

    // 8. `Dyn(_)` and `CustomDyn(_)` with `r.asDyn(Shape)` (annotation + ascription)
    r := Rect.{ w = 3, h = 4 }
    d1: Dyn(_) = r.asDyn(Shape)
    if d1.area() != 12 { return 11 }
    d2: CustomDyn(_) = r.asDyn(Shape)
    if d2.area() != 12 { return 12 }
    d3 := r.asDyn(Shape).(CustomDyn(_))
    if d3.area() != 12 { return 13 }

    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn as_dyn_infers_trait_from_lhs_and_supports_identity() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.dyn.{ Dyn }

Shape :: trait { area :: fn(self) -> i64 }
Rect :: struct { w: i64, h: i64 }
Square :: struct { s: i64 }
extend Rect: Shape { area :: fn(self) -> i64 = self.w * self.h }
extend Square: Shape { area :: fn(self) -> i64 = self.s * self.s }

takeShape :: fn(s: Dyn(Shape)) -> i64 = s.area()
makeShape :: fn(in r: Rect) -> Dyn(Shape) { return r.asDyn() }
Holder :: struct { s: Dyn(Shape) }

main :: fn() -> i64 {
    // LHS inference on local declaration + shadowing (`a: Dyn(Shape) = a.asDyn()`)
    a := Rect.{ w = 3, h = 4 }
    a: Dyn(Shape) = a.asDyn()
    if a.area() != 12 { return 1 }

    // Identity `.asDyn()` / `.asDyn(Shape)` / `.asDyn(Dyn(Shape))` on an existing `Dyn(Shape)`
    id1: Dyn(Shape) = a.asDyn()
    if id1.area() != 12 { return 2 }
    id2 := a.asDyn(Shape)
    if id2.area() != 12 { return 3 }
    id3 := a.asDyn(Dyn(Shape))
    if id3.area() != 12 { return 4 }

    // Call arg, return value, struct field, branch, array element, reassignment
    sq := Square.{ s = 5 }
    r := Rect.{ w = 2, h = 6 }
    if takeShape(sq.asDyn()) != 25 { return 5 }
    if makeShape(r).area() != 12 { return 6 }
    h := Holder.{ s = sq.asDyn() }
    if h.s.area() != 25 { return 7 }
    cond: Dyn(Shape) = if true { r.asDyn() } else { sq.asDyn() }
    if cond.area() != 12 { return 8 }
    cond = sq.asDyn()
    if cond.area() != 25 { return 9 }
    arr: [2]Dyn(Shape) = [r.asDyn(), sq.asDyn()]
    if arr[0].area() + arr[1].area() != 37 { return 10 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn dyn_from_box_and_ptr_executes_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.dyn.{ Dyn }
use std.core.ptr.{ Ptr }
use std.box.{ Box }

Shape :: trait {
    area :: fn(self) -> i32
    scale :: fn(inout self, k: i32)
}

Rect :: struct {
    w: i32,
    h: i32,
}

extend Rect: Shape {
    area :: fn(self) -> i32 = self.w * self.h
    scale :: fn(inout self, k: i32) {
        self.w = self.w * k
        self.h = self.h * k
    }
}

takeShape :: fn(s: in Dyn(Shape)) -> i32 = s.area()
scaleShape :: fn(s: inout Dyn(Shape), k: i32) { s.scale(k) }

main :: fn() -> i32 {
    // 1. Box(Rect) -> Dyn(Shape): implicit local, call arg, inout arg, and explicit .asDyn
    b := Box.new(Rect.{ w = 3, h = 4 })
    d1: Dyn(Shape) = b
    if d1.area() != 12 { return 1 }
    if takeShape(b) != 12 { return 2 }

    // Mutate the boxed Rect in place via `inout Dyn(Shape)`
    scaleShape(&b, 2)
    if b.w != 6 || b.h != 8 { return 3 }

    // Explicit `.asDyn(Shape)` and `.asDyn()` on Box
    d2 := b.asDyn(Shape)
    if d2.area() != 48 { return 4 }
    d3: Dyn(Shape) = b.asDyn()
    if d3.area() != 48 { return 5 }

    // 2. Ptr(Rect) -> Dyn(Shape) via explicit `unsafe { p.asDyn(...) }`
    p := b.asPtr()
    dp1 := unsafe { p.asDyn(Shape) }
    if dp1.area() != 48 { return 6 }
    unsafe {
        dp2: Dyn(Shape) = p.asDyn()
        if dp2.area() != 48 { return 7 }
        dp2.scale(2)
    }
    if b.w != 12 || b.h != 16 { return 8 }
    if takeShape(b) != 192 { return 9 }

    // 3. Ptr.of(stack_local) -> Dyn(Shape)
    r := Rect.{ w = 5, h = 7 }
    pr := Ptr.of(r)
    dpr := unsafe { pr.asDyn(Shape) }
    if dpr.area() != 35 { return 10 }

    return 0
}
";
    assert_eq!(run_with_std(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn fast_local_bidirectional_inference_executes_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.array.{ FixedArray }
use std.core.dyn.{ Dyn }

Box :: struct($T: type) {
    val: Option(T),
}

extend Box($T) {
    empty :: fn() -> Self = .{ val = .none }
    of :: fn(v: T) -> Self = .{ val = .some(v) }
    unwrapOr :: fn(self, fallback: T) -> T = match self.val {
        .some(v) => v,
        .none => fallback,
    }
}

makeNone :: fn() -> Option($T) = .none
add :: fn(a: $T, b: T) -> T = a + b
wrap :: fn(v: $T) -> Box(T) = .{ val = .some(v) }

Shape :: trait { area :: fn(self) -> i64 }
Rect :: struct { w: i64, h: i64 }
Square :: struct { s: i64 }
extend Rect: Shape { area :: fn(self) -> i64 = self.w * self.h }
extend Square: Shape { area :: fn(self) -> i64 = self.s * self.s }

choose :: fn(cond: bool, r: Rect, sq: Square) -> i64 {
    // 1. Numeric & float operator literal propagation (nested operators!)
    a: i64 = 1 + 2 * 3          // 7 as i64
    b: u8 = 10 + 20             // 30 as u8
    f: f32 = 1.5 + 2.5 * 2.0    // 6.5 as f32
    c := a + (1 + 2)            // 10 as i64 (soft op adopts sibling `a: i64`)
    if a != 7 || b != 30 || f != 6.5 || c != 10 { return 1 }

    // 2. Soft `if`/`else` & `match` branching + sibling coalescing + heterogeneous `Dyn` coercion
    iv: i64 = if cond { 1 + 2 } else { 3 * 4 }
    if cond && iv != 3 { return 2 }
    if !cond && iv != 12 { return 3 }

    o1: Option(i64) = if cond { .some(1 + 2) } else { .none }
    match o1 {
        .some(v) => { if v != 3 { return 4 } },
        .none => { if cond { return 5 } },
    }

    o2: Option(_) = if cond { .some(42) } else { .none }
    match o2 {
        .some(v) => { if v != 42 { return 6 } },
        .none => { if cond { return 7 } },
    }

    // Heterogeneous `if` branches coerced into `Dyn(Shape)` via expected type!
    dynShape: Dyn(Shape) = if cond { r } else { sq }
    if cond && dynShape.area() != 12 { return 8 }
    if !cond && dynShape.area() != 25 { return 9 }

    // Sibling coalescing in array literal with soft op!
    arr := [1 + 2, 3i64]
    _ = arr

    // 3. Return-type-driven generic calls & explicit `Type(Args).method()` / `Enum(Args).variant`
    b1: Box(i64) = Box.empty()
    b2 := Box(i64).empty()
    b3 := Box.of(42i64)
    o3: Option(i64) = makeNone()
    o4 := Option(i64).some(99)
    o5 := Option(i64).none
    _ = b1
    _ = b2
    _ = o3
    _ = o5
    match b3.val {
        .some(v) => { if v != 42 { return 10 } },
        .none => { return 11 },
    }
    match o4 {
        .some(v) => { if v != 99 { return 12 } },
        .none => { return 13 },
    }

    // 4. Unified generic functions & non-basic operators (no hardcoded operator list!)
    g1: i64 = add(1, 2)                 // 3 as i64
    g2: u8 = add(10, 20)                // 30 as u8
    g3 := add(1, 2)                     // 3 as i32 (defaults at statement wall)
    g4: i64 = add(1 + 2, 3 * 4)         // 15 as i64 (nested generic call + operators)
    w1: u8 = 250 +% 10                  // 4 as u8 (wrapping add!)
    s1: u8 = 250 +| 20                  // 255 as u8 (saturating add!)
    sh1: i64 = 1 << 4                   // 16 as i64 (shift!)
    if g1 != 3 || g2 != 30 || g3 != 3 || g4 != 15 || w1 != 4 || s1 != 255 || sh1 != 16 { return 14 }

    bw1: Box(i64) = wrap(42)
    bw2: Box(_) = wrap(7)
    if bw1.unwrapOr(0) != 42 || bw2.unwrapOr(0) != 7 { return 15 }
    // Direct member read & method call on deferred generic calls
    if Box.of(55).unwrapOr(0) != 55 { return 16 }
    match wrap(9).val {
        .some(v) => { if v != 9 { return 17 } },
        .none => { return 18 },
    }

    return 0
}

main :: fn() -> i64 {
    r := Rect.{ w = 3, h = 4 }
    sq := Square.{ s = 5 }
    if choose(true, r, sq) != 0 { return 100 }
    if choose(false, r, sq) != 0 { return 200 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn pinned_marker_guarantees_pointer_abi_and_address_stability() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.slice.{ Slice }
use std.core.str.{ str }
use std.core.fmt.{ Writer }
use std.core.dyn.{ Dyn }

@repr(transparent)
RelPtr :: struct($T: type): ~Move {
    @private(file) off: i32,
}
extend RelPtr($T) {
    @unsafe fromOffset :: fn(off: i32) -> Self = .{ off = off }
    offset :: fn(self) -> i32 = self.off
}

// Real `std.core.fmt.Writer` trait conformance: movable struct, zero `Pinned`, zero `unsafe`!
ByteCounter :: struct {
    total: usize,
}
extend ByteCounter: Writer {
    write :: fn(inout self, bytes: Slice(u8)) {
        self.total = self.total + bytes.len()
    }
}
writeTwo :: fn(w: inout Dyn(Writer)) {
    w.write(\"hi\".asBytes())
    w.write(\"dark!\".asBytes())
}

// Trait used to inspect the live runtime address (`dynData().addr()`) of any pinned value
Addr :: trait {
    val :: fn(self) -> i64
}

extend RelPtr(i32): Addr {
    val :: fn(self) -> i64 = self.offset().to(i64)
}

// 8-byte intrusive vtable struct (<= 16 bytes!) marked `: ~Move` — guaranteed pass-by-pointer!
MiniWriter :: struct: ~Move {
    writeFn: fn(self: inout MiniWriter, delta: i64) -> i64,
}

extend MiniWriter {
    write :: fn(inout self, delta: i64) -> i64 = self.writeFn(self, delta)
}

extend MiniWriter: Addr {
    val :: fn(self) -> i64 = 77
}

// Non-zero-offset container embedding `RelPtr(i32)` after an 8-byte field
Holder :: struct {
    pad: i64,
    rel: RelPtr(i32),
}

// Intrusive vtable container embedding `MiniWriter` at offset 0
CounterSink :: struct {
    base: MiniWriter,
    total: i64,
}

calleeRelAddr :: fn(r: in RelPtr(i32)) -> u64 {
    d: Dyn(Addr) = r.asDyn(Addr)
    return unsafe { d.dynData().addr() }
}

calleeRelRead :: fn(r: in RelPtr(i32)) -> i32 = r.offset()

sinkWrite :: fn(self: inout MiniWriter, delta: i64) -> i64 {
    d: Dyn(Addr) = self.asDyn(Addr)
    return unsafe { d.dynData().addr().to(i64) } + delta
}

main :: fn() -> i64 {
    // 1. 4-byte `RelPtr(i32)` (`@repr(transparent)` + ZST `Pinned`): size == 4, passed by `!llvm.ptr` with exact caller address!
    r := unsafe { RelPtr(i32).fromOffset(42) }
    callerD: Dyn(Addr) = r.asDyn(Addr)
    if unsafe { callerD.dynVTable().size() } != 4 { return 1 }
    if calleeRelAddr(r) != unsafe { callerD.dynData().addr() } { return 2 }
    if calleeRelRead(r) != 42 { return 3 }
    if callerD.val() != 42 { return 4 }

    // 2. Field projection at non-zero byte offset (`h.rel` at offset 8) MUST pass exact field address!
    h := Holder.{ pad = 99, rel = unsafe { RelPtr(i32).fromOffset(123) } }
    fieldD: Dyn(Addr) = h.rel.asDyn(Addr)
    if calleeRelAddr(h.rel) != unsafe { fieldD.dynData().addr() } { return 5 }
    if calleeRelRead(h.rel) != 123 { return 6 }

    // 3. 16-byte `MiniWriter` (`<= 16` bytes!) indirect vtable call `cw.base.write(7)` passes exact address of `cw.base`!
    cw := CounterSink.{
        base = .{ writeFn = sinkWrite },
        total = 10,
    }
    sinkD: Dyn(Addr) = cw.base.asDyn(Addr)
    if unsafe { sinkD.dynVTable().size() } != 16 { return 7 }
    expected := unsafe { sinkD.dynData().addr().to(i64) } + 7
    if cw.base.write(7) != expected { return 8 }

    // 4. `std.core.fmt.Writer` trait via `inout Dyn(Writer)`: movable sink, zero `unsafe`!
    bc := ByteCounter.{ total = 0 }
    writeTwo(&bc)
    if bc.total != 7 { return 9 }

    return 0
}
";
    // Verify lowered DIL IR: `calleeRelRead(r: in RelPtr(i32))` takes `!llvm.ptr`, NOT `i32`!
    let (built, _, fe) = lowered_in(src).unwrap();
    assert!(fe.session.well_known.move_trait.is_some(), "std.core.marker.Move trait bound");
    let ir_text = built.text();
    assert!(
        ir_text.contains("calleeRelRead")
            && ir_text.contains("(%r: !llvm.ptr {borrow, nonnull, noundef, dereferenceable = 4 : i64, align = 4 : i64}) -> i32"),
        "expected `calleeRelRead` to take `!llvm.ptr` for 4-byte `RelPtr(i32)`, got:\n{ir_text}"
    );
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn dyn_devirtualization_and_vtable_compaction_end_to_end() {
    use dark_lang_diagnostics::consumer::StringConsumer;
    use dark_lang_dil::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{OPT, register_standard},
    };

    let src = "
use std.core.dyn.Dyn

// 1. Multi-implementor trait with unused methods & unused field: vtables must compact to 1 slot!
Device :: fn.trait(r: Requires($T)) {
    r.field(\"tag\", i64)
    r.method(\"read\", fn(bias: i64) -> i64)
    r.method(\"deadMethodOne\", fn() -> i64)
    r.method(\"deadMethodTwo\", fn() -> i64)
}

SensorA :: struct { tag: i64, scale: i64 }
extend SensorA: Device {
    read :: fn(self, bias: i64) -> i64 = self.scale + bias
    deadMethodOne :: fn(self) -> i64 = 111
    deadMethodTwo :: fn(self) -> i64 = 222
}

SensorB :: struct { tag: i64, offset: i64 }
extend SensorB: Device {
    read :: fn(self, bias: i64) -> i64 = self.offset * 2 + bias
    deadMethodOne :: fn(self) -> i64 = 333
    deadMethodTwo :: fn(self) -> i64 = 444
}

readDevice :: fn(d: Dyn(Device), bias: i64) -> i64 = d.read(bias)

// 2. Single-implementor trait: whole-program RTA must devirtualize opaque calls and remove vtable!
OnlyOne :: trait {
    compute :: fn(self, n: i64) -> i64
    neverCalled :: fn(self) -> i64
}

Solo :: struct { base: i64 }
extend Solo: OnlyOne {
    compute :: fn(self, n: i64) -> i64 = self.base + n
    neverCalled :: fn(self) -> i64 = 999
}

runSolo :: fn(x: Dyn(OnlyOne), n: i64) -> i64 = x.compute(n)

main :: fn(pick: i64) -> i64 {
    a := SensorA.{ tag = 1, scale = 10 }
    b := SensorB.{ tag = 2, offset = 7 }
    d: Dyn(Device) = if pick != 0 { a } else { b }
    r1 := readDevice(d, 5)

    s := Solo.{ base = 100 }
    r2 := runSolo(s, 23)
    return r1 + r2
}
";

    let (mut built, name, _) = lowered_in(src).unwrap();
    let before = built.text();
    assert!(before.contains("dyn.call"), "frontend must emit dyn.call:\n{before}");
    assert!(before.contains("vtable_trait"), "frontend must tag vtables:\n{before}");

    // Run the DIL `OPT` pipeline (devirtualize + inline + sroa + compact-vtables + symbol-dce)
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(OPT, &registry).expect("valid OPT pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    let capture = StringConsumer::new();
    let consumer: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    manager
        .run(&built.ctx, &mut built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("OPT failed:\n{}", capture.take()));

    let after = built.text();
    // 1. `Device` had 6 slots (size, align, 3 methods, 1 field = 48 bytes) -> compacted to 1 slot (8 bytes)!
    assert!(after.contains("array<8xi8>"), "Device vtables should compact to 8 bytes:\n{after}");
    assert!(!after.contains("array<48xi8>"), "uncompacted 48-byte Device vtables should be gone:\n{after}");
    assert!(!after.contains("deadMethodOne"), "unused Device method 1 should be DCE'd:\n{after}");
    assert!(!after.contains("deadMethodTwo"), "unused Device method 2 should be DCE'd:\n{after}");

    // 2. `OnlyOne` had 1 implementor (`Solo`) -> fully devirtualized, `neverCalled` and its vtable gone!
    assert!(!after.contains("neverCalled"), "unused OnlyOne method should be DCE'd:\n{after}");
    assert!(!after.contains("OnlyOne"), "OnlyOne vtable and dyn.call should be completely gone:\n{after}");

    // 3. Execute BOTH unoptimized and optimized modules on the VM and verify identical results!
    assert_eq!(run(src, &[Value::Int(1)]).unwrap(), Value::Int(138));
    assert_eq!(run(src, &[Value::Int(0)]).unwrap(), Value::Int(142));

    let vm = Vm::new();
    vm.add_built(&built).unwrap();
    assert_eq!(vm.call(&name, &[Value::Int(1)]).unwrap(), Value::Int(138));
    assert_eq!(vm.call(&name, &[Value::Int(0)]).unwrap(), Value::Int(142));

    // 4. `OPT_SPECULATE` goes even further on the 2-implementor `Device` trait:
    //    eliminates all remaining `dyn.call`s into guarded direct calls and inlines them!
    let (mut spec_built, spec_name, _) = lowered_in(src).unwrap();
    let spec_pipe = Pipeline::parse(dark_lang_dil::parser::passes::OPT_SPECULATE, &registry)
        .expect("valid OPT_SPECULATE pipeline");
    let mut spec_mgr = PassManager::new();
    spec_mgr.set_pipeline(spec_pipe);
    let spec_cap = StringConsumer::new();
    let spec_cons: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = spec_cap.clone();
    spec_mgr
        .run(&spec_built.ctx, &mut spec_built.module, &spec_cons, &codes)
        .unwrap_or_else(|_| panic!("OPT_SPECULATE failed:\n{}", spec_cap.take()));
    let spec_after = spec_built.text();
    assert!(!spec_after.contains("dyn.call"), "OPT_SPECULATE removes 2-target dyn.call:\n{spec_after}");
    assert!(!spec_after.contains("dyn.slot_word"), "OPT_SPECULATE removes dyn.slot_word:\n{spec_after}");

    let spec_vm = Vm::new();
    spec_vm.add_built(&spec_built).unwrap();
    assert_eq!(spec_vm.call(&spec_name, &[Value::Int(1)]).unwrap(), Value::Int(138));
    assert_eq!(spec_vm.call(&spec_name, &[Value::Int(0)]).unwrap(), Value::Int(142));
}

#[test]
fn empty_tag_structs_and_hot_loop_dyn_inlining_end_to_end() {
    use dark_lang_diagnostics::consumer::StringConsumer;
    use dark_lang_dil::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{OPT, register_standard},
    };
    use dark_lang_dil::vm::{Value, Vm};

    let src = "use std.core.dyn.Dyn
use std.core.range

// 1. Empty tag structs acting purely as compile-time markers/tags.
Metric :: struct {}
ReadOnly :: struct {}

withTags :: fn(m: Metric, x: i64, r: ReadOnly) -> i64 = x + 10
makeTag :: fn() -> Metric = Metric.{}

// 2. Two-implementor trait called inside a hot loop.
Stepper :: trait {
    step :: fn(self, acc: i64) -> i64
}

AddOne :: struct { bias: i64 }
extend AddOne: Stepper {
    step :: fn(self, acc: i64) -> i64 = acc + self.bias
}

AddDouble :: struct { bias: i64 }
extend AddDouble: Stepper {
    step :: fn(self, acc: i64) -> i64 = acc + self.bias * 2
}

runLoop :: fn(d: Dyn(Stepper), n: i64) -> i64 {
    acc: i64 = 0
    for i in 0..n {
        acc = d.step(acc)
    }
    return acc
}

main :: fn(pick: i64, n: i64) -> i64 {
    t := makeTag()
    base := withTags(t, 5, ReadOnly.{})
    a := AddOne.{ bias = 3 }
    b := AddDouble.{ bias = 4 }
    d: Dyn(Stepper) = if pick != 0 { a } else { b }
    return base + runLoop(d, n)
}
";

    let (mut built, name, _) = lowered_in(src).unwrap();
    let before = built.text();
    // Frontend elides zero-sized tag structs (`Metric`, `ReadOnly`) completely from IR!
    assert!(!before.contains("struct<>"), "empty tag structs elided at lowering:\n{before}");

    // Run `OPT` (which includes `speculate-devirt-loops`, `inline`, `elim-empty-structs`, `symbol-dce`).
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(OPT, &registry).expect("valid OPT pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    let capture = StringConsumer::new();
    let consumer: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    manager
        .run(&built.ctx, &mut built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("OPT failed:\n{}", capture.take()));

    let after = built.text();
    assert!(!after.contains("dyn.call"), "hot-loop virtual calls specialized & inlined:\n{after}");
    assert!(!after.contains("struct<>"), "no empty structs in optimized IR:\n{after}");

    // Verify identical VM results before and after OPT:
    // base = 15; pick=1 -> 15 + 5*3 = 30; pick=0 -> 15 + 5*8 = 55
    assert_eq!(run(src, &[Value::Int(1), Value::Int(5)]).unwrap(), Value::Int(30));
    assert_eq!(run(src, &[Value::Int(0), Value::Int(5)]).unwrap(), Value::Int(55));

    let vm = Vm::new();
    vm.add_built(&built).unwrap();
    assert_eq!(vm.call(&name, &[Value::Int(1), Value::Int(5)]).unwrap(), Value::Int(30));
    assert_eq!(vm.call(&name, &[Value::Int(0), Value::Int(5)]).unwrap(), Value::Int(55));
}

#[test]
fn rust_style_niche_and_reordered_enum_layouts_run_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.str.{ str }

@repr(packed)
TypeRef :: struct { index: u31 }

Color :: enum { red, green, blue }
Tri :: enum { a, b, val(bool) }
Wrap :: enum { only(i64) }
Pair :: enum { none, both(u8, i32) }
FlatMulti :: enum { a(u8, i32), b(u16, u8), empty }

makeOptBoolTrue :: fn() -> Option(Option(bool)) = .some(.some(true))
makeOptBoolInnerNone :: fn() -> Option(Option(bool)) = .some(.none)
makeOptBoolOuterNone :: fn() -> Option(Option(bool)) = .none
makeOptStr :: fn() -> Option(str) = .some(\"dark\")
makeFlat :: fn() -> FlatMulti = .a(7, 1000)

evalTri :: fn(t: Tri) -> i64 = match t {
    .a => 10,
    .b => 20,
    .val(b) => { if b { 40 } else { 30 } },
}

evalFlat :: fn(e: FlatMulti) -> i64 = match e {
    .a(x, y) => x.to(i64) + y.to(i64),
    .b(x, y) => x.to(i64) * 10 + y.to(i64),
    .empty => 5,
}

main :: fn() -> i64 {
    acc: i64 = 0

    // 1. Nested `Option(Option(bool))` (1 byte!) at runtime and via `#run`
    b0: Option(Option(bool)) = .none
    b1: Option(Option(bool)) = .some(.none)
    b2: Option(Option(bool)) = .some(.some(false))
    b3: Option(Option(bool)) = .some(.some(true))
    acc = acc + match b0 { .none => 1, .some(_) => 0 }
    acc = acc + match b1 { .some(.none) => 2, _ => 0 }
    acc = acc + match b2 { .some(.some(false)) => 4, _ => 0 }
    acc = acc + match b3 { .some(.some(true)) => 8, _ => 0 }
    ctBool := #run makeOptBoolTrue()
    ctInnerNone := #run makeOptBoolInnerNone()
    ctOuterNone := #run makeOptBoolOuterNone()
    acc = acc + match ctBool { .some(.some(true)) => 16, _ => 0 }
    acc = acc + match ctInnerNone { .some(.none) => 32, _ => 0 }
    acc = acc + match ctOuterNone { .none => 64, _ => 0 }

    // 2. `Option((i64, bool))` (16 bytes, niche inside tuple field 1!)
    tp1: Option((i64, bool)) = .some((100, true))
    tp0: Option((i64, bool)) = .none
    acc = acc + match tp1 { .some((v, f)) => { if f { v } else { 0 } }, .none => 0 }
    acc = acc + match tp0 { .none => 1, .some(_) => 0 }

    // 3. `Option(Option(i64))` (16 bytes, tag niche!)
    oo0: Option(Option(i64)) = .none
    oo1: Option(Option(i64)) = .some(.none)
    oo2: Option(Option(i64)) = .some(.some(77))
    acc = acc + match oo0 { .none => 1, _ => 0 }
    acc = acc + match oo1 { .some(.none) => 2, _ => 0 }
    acc = acc + match oo2 { .some(.some(v)) => v, _ => 0 }

    // 4. `Option(Color)` (1 byte) and `Tri` (1 byte, 2 unit variants + bool niche!)
    c1: Option(Color) = .some(.green)
    c0: Option(Color) = .none
    acc = acc + match c1 { .some(.green) => 10, _ => 0 }
    acc = acc + match c0 { .none => 1, _ => 0 }
    acc = acc + evalTri(.a) + evalTri(.b) + evalTri(.val(false)) + evalTri(.val(true))

    // 5. `Option(str)` (16 bytes, Ptr niche) via runtime & `#run`
    os0: Option(str) = .none
    acc = acc + match os0 { .none => 1, .some(_) => 0 }
    ctStr := #run makeOptStr()
    acc = acc + match ctStr { .some(s) => s.len().to(i64, .wrap), .none => 0 }

    // 6. `Option(NonZero(u32))` (4 bytes)
    nz1 := NonZero(u32).new(42)
    nz0 := NonZero(u32).new(0)
    acc = acc + match nz1 { .some(n) => n.get().to(i64), .none => 0 }
    acc = acc + match nz0 { .none => 1, .some(_) => 0 }

    // 7. `Option(TypeRef)` (4 bytes, packed u31 niche!)
    tr1: Option(TypeRef) = .some(TypeRef.{ index = 123 })
    tr0: Option(TypeRef) = .none
    acc = acc + match tr1 { .some(r) => r.index.to(i64), .none => 0 }
    acc = acc + match tr0 { .none => 1, .some(_) => 0 }

    // 8. `Wrap` (tagless single-variant, 8B), `Pair` (reordered single-data, 8B), `FlatMulti` (flattened multi-variant, 8B)
    w := Wrap.only(50)
    acc = acc + match w { .only(x) => x }
    p1: Pair = .both(3, 40)
    p0: Pair = .none
    acc = acc + match p1 { .both(a, b) => a.to(i64) + b.to(i64), .none => 0 }
    acc = acc + match p0 { .none => 1, .both(_, _) => 0 }
    ctFlat := #run makeFlat()
    acc = acc + evalFlat(.a(4, 200)) + evalFlat(.b(30, 5)) + evalFlat(.empty) + evalFlat(ctFlat)

    return acc
}
";
    let expected =
        (1 + 2 + 4 + 8 + 16 + 32 + 64)
        + (100 + 1)
        + (1 + 2 + 77)
        + (10 + 1 + 10 + 20 + 30 + 40)
        + (1 + 4)
        + (42 + 1)
        + (123 + 1)
        + (50 + 43 + 1 + 204 + 305 + 5 + 1007);
    assert_eq!(run(src, &[]).unwrap(), Value::Int(expected));
}

#[test]
fn arbitrary_width_int_types_u3_and_i1024_run_end_to_end() {
    let src = r#"
use std.core.base
use std.core.ops

main :: fn() -> i64 {
    a := 1u3
    b := 5_u3
    c := a + b

    x := -4i3
    y := 3_i3
    z := x + y

    min8 := -128i8
    hex8 := 0xff_u8

    big1 := 1i1024
    big2 := 0x1_0000_0000_0000_0000_0000_0000_0000_0000_i1024
    sum := big1 + big2
    diff := sum - big2

    w3: usize = u3.Info.bits
    w1024: usize = i1024.Info.bits

    return c.to(i64) + z.to(i64) + min8.to(i64) + hex8.to(i64) + diff.to(i64) + w3.to(i64) + w1024.to(i64)
}
"#;
    // c = 6, z = -1, min8 = -128, hex8 = 255, diff = 1, w3 = 3, w1024 = 1024 => 6 - 1 - 128 + 255 + 1 + 3 + 1024 = 1160
    assert_eq!(run(src, &[]).unwrap(), Value::Int(1160));
}

#[test]
fn default_int_type_runs_end_to_end() {
    let src = r#"
use std.core.base
use std.core.ops

takesUnsigned :: fn(x: some Unsigned) -> x.Type = x

main :: fn() -> i64 {
    a := 10
    b := -3
    c := a + b

    wide := 0x8000_0000_0000_0000
    widePlus := wide + 5
    wideDiff := widePlus - wide

    huge := 0x1_0000_0000_0000_0000_0000_0000_0000_0000
    hugeDiff := (huge + 2) - huge

    arr := [1, 0x8000_0000_0000_0000]
    arrElem := arr[0]

    u := takesUnsigned(20)
    ok := 3 < 4
    bonus: i64 = if ok { 100 } else { 0 }

    return c.to(i64) + wideDiff.to(i64) + hugeDiff.to(i64) + arrElem.to(i64) + u.to(i64) + bonus
}
"#;
    // c = 7, wideDiff = 5, hugeDiff = 2, arrElem = 1, u = 20, bonus = 100 => 135
    assert_eq!(run(src, &[]).unwrap(), Value::Int(135));
}

#[test]
fn pure_attribute_on_fn_and_ops_with_inferred_simple_helpers() {
    // 1. `@pure` works on `fn`, `fn.op`, `fn.op.prefix`, and calls simple unannotated helpers
    //    and total stdlib operators (`+%`, `+|`, `&`, `==`, float `+`, `Option.isSome`, `Slice.len`,
    //    `Range` `..`) whose purity is inferred automatically by DIL without annotation noise.
    let src = r#"
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.range
use std.core.slice.{ Slice }

Vec2 :: struct {
    x: i64,
    y: i64,
}

@pure
+ :: fn.op(a: Vec2, b: Vec2) -> Vec2 = .{ x = a.x +% b.x, y = a.y +% b.y }

@pure
- :: fn.op.prefix(a: Vec2) -> Vec2 = .{ x = 0i64 -% a.x, y = 0i64 -% a.y }

// Simple helper with NO `@pure` annotation — compiler infers purity automatically!
doubleWrap :: fn(x: i64) -> i64 = x +% x

// Complex recursive function explicitly promises `@pure`.
@pure
sumDown :: fn(n: i64, acc: i64) -> i64 {
    if n <= 0 {
        return acc
    }
    return sumDown(n -% 1, acc +% n)
}

@pure
compute :: fn(xs: []i64, opt: Option(i64), f: f64) -> i64 {
    v := -(Vec2.{ x = 3, y = 4 } + Vec2.{ x = 7, y = 1 })
    n := xs.len().to(i64, .wrap)
    w := doubleWrap(v.x +% v.y)
    sat := (200u8 +| 100u8).to(i64)
    optVal := if opt.isSome() { opt.unwrapOr(0) } else { 0 }
    r := 0i64..5i64
    fBonus: i64 = if f + 1.5 == 4.0 { 10 } else { 0 }
    return n +% w +% sat +% optVal +% r.end +% fBonus +% sumDown(4, 0)
}

main :: fn() -> i64 {
    arr: [3]i64 = [1, 2, 3]
    return compute(arr.asView(), .some(12), 2.5)
}
"#;
    // v = (-10, -5), n = 3, w = doubleWrap(-15) = -30, sat = 255, optVal = 12, r.end = 5, fBonus = 10, sumDown(4,0) = 10
    // 3 - 30 + 255 + 12 + 5 + 10 + 10 = 265
    let (built, _) = lowered(src).expect("should lower cleanly");
    let mut ir = String::new();
    dark_lang_dil::parser::ir::dumper::Writer::new(&mut ir)
        .write_module(&built.ctx, &built.module)
        .expect("dump");
    assert!(ir.contains("attributes {pure}"), "expected `pure` attribute in DIL:\n{ir}");
    assert_eq!(run(src, &[]).unwrap(), Value::Int(265));

    // 2. `@pure` rejects mutating an `inout` parameter (`E174`).
    let mutates = r#"
@pure
badMut :: fn(x: inout i64) {
    x = 1
}
main :: fn() -> i64 {
    a: i64 = 0
    badMut(&a)
    return a
}
"#;
    let err = run(mutates, &[]).expect_err("mutating inout inside @pure must fail");
    assert!(err.contains("E174"), "{err}");

    // 3. `@pure` rejects calling an unannotated recursive function (`E174`).
    let unannotated_rec = r#"
use std.core.base
rec :: fn(n: i64) -> i64 {
    if n <= 0 { return 0 }
    return rec(n -% 1)
}
@pure
badCaller :: fn(n: i64) -> i64 = rec(n)
main :: fn() -> i64 = badCaller(3)
"#;
    let err = run(unannotated_rec, &[]).expect_err("calling unannotated recursive fn from @pure must fail");
    assert!(err.contains("E174"), "{err}");

    // 4. Removed `fn.pure` flavour produces a clear migration diagnostic pointing to `@pure`.
    let removed_flavour = "f :: fn.pure(x: i64) -> i64 = x\nmain :: fn() -> i64 = f(1)\n";
    let (res, report) = lowered_reporting(removed_flavour);
    let combined = format!("{report}\n{}", res.err().unwrap_or_default());
    assert!(combined.contains("@pure") && combined.contains("fn.pure"), "{combined}");

    // 5. `@pure(arg)` rejects arguments.
    let bad_args = "@pure(true)\nf :: fn(x: i64) -> i64 = x\nmain :: fn() -> i64 = f(1)\n";
    let (res, report) = lowered_reporting(bad_args);
    let combined = format!("{report}\n{}", res.err().unwrap_or_default());
    assert!(combined.contains("no arguments for `@pure`"), "{combined}");
}

#[test]
fn tier2_switch_niches_transparent_str_and_cold_attrs_end_to_end() {
    let src = r#"
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.slice.{ Slice }
use std.core.str.{ str }
use std.core.mem.{ sizeOf }

Op :: enum { add, sub, mul, div }

@cold
@inline(.never)
coldFallback :: fn(x: i64) -> i64 = x * 100

evalInt :: fn(k: i64) -> i64 = match k {
    1 => 10,
    2 => 20,
    3 => 30,
    _ => coldFallback(k),
}

evalOp :: fn(op: Op, a: i64, b: i64) -> i64 = match op {
    .add => a + b,
    .sub => a - b,
    .mul => a * b,
    .div => a + b + 1,
}

strLen :: fn(s: str) -> usize = s.len()

addOne :: fn(x: i64) -> i64 = x + 1

main :: fn() -> i64 {
    // 1. `cf.switch` on dense integer and enum matches
    r1 := evalInt(1) + evalInt(2) + evalInt(3) + evalInt(4)
    r2 := evalOp(.add, 10, 5) + evalOp(.sub, 10, 5) + evalOp(.mul, 3, 4) + evalOp(.div, 2, 3)

    // 2. `@repr(transparent)` `str` passes as SSA `memref<?xi8>` & `Option(str)`/`Option(Slice)` use MemRef niche!
    s1: Option(str) = .some("hello")
    s0: Option(str) = .none
    r3 := match s1 { .some(s) => strLen(s).to(i64, .wrap), .none => 0 }
        + match s0 { .none => 1, .some(_) => 0 }
    sameStrSize: i64 = if sizeOf(Option(str)) == sizeOf(str) { 1 } else { 0 }
    sameSliceSize: i64 = if sizeOf(Option(Slice(i64))) == sizeOf(Slice(i64)) { 1 } else { 0 }

    // 3. `Option(fn(i64) -> i64)` uses `Type::Fn` non-null code-pointer niche (16B instead of 24B)!
    f1: Option(fn(i64) -> i64) = .some(addOne)
    f0: Option(fn(i64) -> i64) = .none
    r4: i64 = match f1 { .some(f) => f(41), .none => 0 }
        + match f0 { .none => 1, .some(_) => 0 }
    sameFnSize: i64 = if sizeOf(Option(fn(i64) -> i64)) == sizeOf(fn(i64) -> i64) { 1 } else { 0 }

    return r1 + r2 + r3 + r4 + sameStrSize * 1000 + sameSliceSize * 2000 + sameFnSize * 4000
}
"#;
    let (built, _) = lowered(src).unwrap();
    let ir = built.text();
    assert!(ir.contains("cf.switch "), "dense matches should lower to cf.switch:\n{ir}");
    assert!(
        ir.contains("strLen$") && ir.contains("(%s: memref<?xi8>"),
        "`str` should pass directly as SSA memref<?xi8>:\n{ir}"
    );
    assert!(
        ir.contains("coldFallback$") && ir.contains("cold"),
        "`@cold` should lower to DIL `cold` attribute:\n{ir}"
    );
    assert!(
        !ir.contains("Slice.fromRaw$"),
        "string literal should construct memref.from_ptr directly without calling Slice.fromRaw:\n{ir}"
    );
    let expected = (10 + 20 + 30 + 400) + (15 + 5 + 12 + 6) + (5 + 1) + (42 + 1) + 1000 + 2000 + 4000;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(expected));
}

#[test]
fn tier5_constant_str_match_lowers_to_o1_length_and_byte_switch() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.str

routeMethod :: fn(m: str) -> i64 {
    return match m {
        \"GET\" => 1,
        \"PUT\" => 2,
        \"POST\" => 3,
        \"HEAD\" => 4,
        \"PATCH\" => 5,
        \"DELETE\" => 6,
        \"\" => 7,
        _ => 99,
    }
}

main :: fn() -> i64 {
    return routeMethod(\"GET\") * 1
        + routeMethod(\"PUT\") * 10
        + routeMethod(\"POST\") * 100
        + routeMethod(\"HEAD\") * 1000
        + routeMethod(\"PATCH\") * 10000
        + routeMethod(\"DELETE\") * 100000
        + routeMethod(\"\") * 1000000
        + routeMethod(\"OPTIONS\") * 10000000
        + routeMethod(\"PEX\") * 100000000
}
";
    let (built, _) = lowered(src).unwrap();
    let ir = built.text();
    // Should emit BOTH a top-level `cf.switch` on length AND nested `cf.switch` on distinguishing bytes (`i8`)!
    assert!(
        ir.matches("cf.switch ").count() >= 2,
        "expected length + distinguishing-byte cf.switch tables:\n{ir}"
    );
    let expected = 1 + 20 + 300 + 4000 + 50000 + 600000 + 7000000 + 990000000 + 9900000000;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(expected));
}

#[test]
fn nested_dynamic_struct_and_inclusive_loops_stay_affine() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.range

Dims :: struct { rows: i64, cols: i64 }

gridSum :: fn(d: Dims) -> i64 {
    acc: i64 = 0
    for i in 0..d.rows {
        for j in 0..d.cols {
            acc += i * 10 + j
        }
    }
    return acc
}

triInclusive :: fn(n: i64) -> i64 {
    acc: i64 = 0
    for i in 0..n {
        for j in 0..=i {
            acc += i + j
        }
    }
    return acc
}

main :: fn() -> i64 {
    d := Dims.{ rows = 4, cols = 5 }
    return gridSum(d) + triInclusive(4)
}
";
    let (built, _) = lowered(src).unwrap();
    let ir = built.text();
    let body = |name: &str| {
        let start = ir
            .find(&format!("func.func private @\"{name}$"))
            .or_else(|| ir.find(&format!("func.func @\"{name}$")))
            .unwrap_or_else(|| panic!("{name} not found in:\n{ir}"));
        let rest = &ir[start..];
        rest[..rest[1..].find("\nfunc.func").map_or(rest.len(), |e| e + 1)].to_string()
    };
    let gs = body("gridSum");
    assert_eq!(gs.matches("affine.for").count(), 2, "gridSum should keep nested affine.for:\n{gs}");
    assert!(!gs.contains("scf.for"), "gridSum should not degrade to scf.for:\n{gs}");
    let ti = body("triInclusive");
    assert_eq!(ti.matches("affine.for").count(), 2, "triInclusive should keep nested affine.for:\n{ti}");
    assert!(ti.contains("affine.apply"), "triInclusive inclusive inner bound should use affine.apply:\n{ti}");
    assert!(!ti.contains("scf.for"), "triInclusive should not degrade to scf.for:\n{ti}");

    let mut expected_grid = 0i64;
    for i in 0..4 {
        for j in 0..5 {
            expected_grid += i * 10 + j;
        }
    }
    let mut expected_tri = 0i64;
    for i in 0..4 {
        for j in 0..=i {
            expected_tri += i + j;
        }
    }
    assert_eq!(run(src, &[]).unwrap(), Value::Int(expected_grid + expected_tri));
}

#[test]
fn array_and_tagged_flat_niches_and_dereferenceable_align_attrs() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option
use std.core.str
use std.core.mem.{ sizeOf }

Big :: struct { a: i64, b: i64, c: i64 }

extend Big {
    total :: fn(self) -> i64 = self.a + self.b + self.c
}

Color :: enum { red, green, blue }

// TaggedFlat enum: tag (1 B) + u8/u16 payload vs i64 payload -> fits in 16 B (same as Option(Flat))!
Flat :: enum {
    a(u8, i64),
    b(u16, i64),
    c,
}

readBig :: fn(in x: Big) -> i64 = x.a + x.b + x.c
peekBig :: fn(in x: Big) -> in Big = x

checkNiches :: fn() -> i64 {
    s_arr := sizeOf([2]Color)
    s_opt_arr := sizeOf(Option([2]Color))
    s_flat := sizeOf(Flat)
    s_opt_flat := sizeOf(Option(Flat))

    oa: Option([2]Color) = .some([.red, .blue])
    na: Option([2]Color) = .none
    v1: i64 = match oa {
        .some(a) => if a[0] == .red && a[1] == .blue { 4 } else { -1 },
        .none => -1,
    }
    v2: i64 = match na {
        .some(_) => -1,
        .none => 10,
    }

    of: Option(Flat) = .some(.a(7, 100))
    nf: Option(Flat) = .none
    v3: i64 = match of {
        .some(.a(k, m)) => if k == 7 { m + 7 } else { -1 },
        _ => -1,
    }
    v4: i64 = match nf {
        .none => 20,
        _ => -1,
    }

    same_arr: i64 = if s_arr == s_opt_arr { 1000 } else { 0 }
    same_flat: i64 = if s_flat == s_opt_flat { 2000 } else { 0 }
    return same_arr + same_flat + v1 + v2 + v3 + v4
}

main :: fn() -> i64 {
    b := Big.{ a = 1, b = 2, c = 3 }
    return readBig(peekBig(b)) + checkNiches()
}
";
    let (built, _) = lowered(src).unwrap();
    let ir = built.text();
    assert!(
        ir.contains("dereferenceable = 24") && ir.contains("align = 8"),
        "expected dereferenceable(24) and align(8) on Big pointer param/return:\n{ir}"
    );
    let expected = (1 + 2 + 3) + 1000 + 2000 + 4 + 10 + 107 + 20;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(expected));
}

#[test]
fn single_ref_closure_env_array_memset_rodata_and_load_range_hints() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.option

apply :: fn(f: inout fn(i64) -> ()) {
    f(10)
    f(32)
}

testSingleRefClosure :: fn() -> i64 {
    acc: i64 = 0
    apply({ |x: i64| acc = acc + x })
    return acc
}

testLargeConstArrays :: fn() -> i64 {
    // 8 x i64 = 64 bytes uniform zero splat -> llvm.intr.memset
    zeros: [8]i64 = [0, 0, 0, 0, 0, 0, 0, 0]
    // 8 x i64 = 64 bytes non-uniform constant table -> .rodata + llvm.intr.memcpy
    tbl: [8]i64 = [1, 2, 3, 4, 5, 6, 7, 8]
    return zeros[0] + zeros[7] + tbl[0] + tbl[7]
}

testPayloadRangeHint :: fn(o: Option(NonZero(u64))) -> u64 {
    return match o {
        .some(nz) => nz.get(),
        .none => 0,
    }
}

main :: fn() -> i64 {
    a := testSingleRefClosure()
    b := testLargeConstArrays()
    c := testPayloadRangeHint(.some(unsafe { NonZero(u64).newUnchecked(5) })).to(i64, .wrap)
    return a + b + c
}
";
    let (built, _) = lowered(src).unwrap();
    let ir = built.text();
    assert!(
        ir.contains("llvm.intr.memset"),
        "expected large uniform zero array to lower to llvm.intr.memset:\n{ir}"
    );
    assert!(
        ir.contains("llvm.intr.memcpy"),
        "expected large non-uniform constant array to lower to .rodata + llvm.intr.memcpy:\n{ir}"
    );
    assert!(
        ir.contains("arith.assume_range"),
        "expected Payload unpack of NonZero(u64) to emit arith.assume_range:\n{ir}"
    );
    // In `testSingleRefClosure`, the single `by_ref` capture (`&acc`) is passed directly as `%env`
    // without allocating a wrapper env struct `struct<reorder, 0: !llvm.ptr>`.
    let cl_start = ir.find("testSingleRefClosure$").expect("closure fn");
    let cl_end = ir[cl_start..].find("\n  }\n").map(|i| cl_start + i).unwrap_or(ir.len());
    let cl_ir = &ir[cl_start..cl_end];
    assert!(
        !cl_ir.contains("struct<reorder, 0: !llvm.ptr>"),
        "single by_ref closure should pass captured ptr directly in %env:\n{cl_ir}"
    );
    assert_eq!(run(src, &[]).unwrap(), Value::Int(42 + 9 + 5));
}

#[test]
fn alignment_derived_multi_value_pointer_niches_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.ptr.{ Ptr }
use std.core.slice.{ Slice }
use std.core.mem.{ sizeOf }

PtrState :: enum {
    some(Ptr(i64)),
    empty,
    pending,
    closed,
}

Node :: struct {
    val: i64,
    next: Option(Option(Ptr(Node))),
}

BufVec :: struct {
    buf: Slice(i32),
    len: usize,
}

classifyNestedPtr :: fn(x: Option(Option(Ptr(i32)))) -> i64 {
    match x {
        .none => { return 1 },
        .some(inner) => {
            return match inner {
                .none => 2,
                .some(p) => unsafe { p.read().to(i64) },
            }
        },
    }
}

classifyPtrState :: fn(s: Option(PtrState)) -> i64 {
    match s {
        .none => { return 10 },
        .some(inner) => {
            return match inner {
                .empty => 20,
                .pending => 30,
                .closed => 40,
                .some(p) => unsafe { p.read() },
            }
        },
    }
}

classifyNestedSlice :: fn(x: Option(Option(Slice(i32)))) -> i64 {
    match x {
        .none => { return 100 },
        .some(inner) => {
            return match inner {
                .none => 200,
                .some(s) => s.len().to(i64),
            }
        },
    }
}

classifyNestedBufVec :: fn(x: Option(Option(BufVec))) -> i64 {
    match x {
        .none => { return 1000 },
        .some(inner) => {
            return match inner {
                .none => 2000,
                .some(v) => v.len.to(i64),
            }
        },
    }
}

makePending :: fn() -> Option(PtrState) = .some(.pending)
makeOuterNoneSlice :: fn() -> Option(Option(Slice(i32))) = .none
makeInnerNoneSlice :: fn() -> Option(Option(Slice(i32))) = .some(.none)

comptimeCheck :: fn() -> i64 {
    s1: Option(PtrState) = .none
    s2: Option(PtrState) = .some(.pending)
    s3: Option(PtrState) = .some(.closed)
    o1: Option(Option(Slice(i32))) = .none
    o2: Option(Option(Slice(i32))) = .some(.none)
    return classifyPtrState(s1) + classifyPtrState(s2) + classifyPtrState(s3)
        + classifyNestedSlice(o1) + classifyNestedSlice(o2)
}

CT_SUM :: #run comptimeCheck()

main :: fn() -> i64 {
    // 1. Nested Option over aligned pointers stays 8 bytes!
    if sizeOf(Option(Ptr(i32))) != 8 { return 1 }
    if sizeOf(Option(Option(Ptr(i32)))) != 8 { return 2 }
    if sizeOf(Option(Option(Option(Ptr(i64))))) != 8 { return 3 }

    // 2. Multi-unit pointer enum + outer Option stays 8 bytes!
    if sizeOf(PtrState) != 8 { return 4 }
    if sizeOf(Option(PtrState)) != 8 { return 5 }

    // 3. Double-Option over Slice(i32) and BufVec adds ZERO tag bytes!
    if sizeOf(Option(Option(Slice(i32)))) != sizeOf(Slice(i32)) { return 6 }
    if sizeOf(Option(Option(BufVec))) != sizeOf(BufVec) { return 7 }

    // 4. Recursive struct with double-Option self-pointer stays 16 bytes (8 + 8)!
    if sizeOf(Node) != 16 { return 8 }

    // 5. Align-1 pointer falls back cleanly (only null niche -> 16 bytes when double-wrapped)
    if sizeOf(Option(Ptr(u8))) != 8 { return 9 }
    if sizeOf(Option(Option(Ptr(u8)))) != 16 { return 10 }

    // 6. Runtime matching of all nested pointer niche variants
    arr: [2]i32 = [77, 88]
    s: Slice(i32) = arr
    if classifyNestedPtr(.none) != 1 { return 11 }
    if classifyNestedPtr(.some(.none)) != 2 { return 12 }
    if classifyNestedPtr(.some(.some(s.asPtr()))) != 77 { return 13 }

    arr64: [1]i64 = [99]
    s64: Slice(i64) = arr64
    if classifyPtrState(.none) != 10 { return 14 }
    if classifyPtrState(.some(.empty)) != 20 { return 15 }
    if classifyPtrState(.some(.pending)) != 30 { return 16 }
    if classifyPtrState(.some(.closed)) != 40 { return 17 }
    if classifyPtrState(.some(.some(s64.asPtr()))) != 99 { return 18 }

    // 7. Runtime matching of nested Slice and BufVec niches
    if classifyNestedSlice(.none) != 100 { return 19 }
    if classifyNestedSlice(.some(.none)) != 200 { return 20 }
    if classifyNestedSlice(.some(.some(s))) != 2 { return 21 }
    if classifyNestedSlice(.some(.some(Slice(i32).empty()))) != 0 { return 22 }

    bv := BufVec.{ buf = s, len = 2 }
    if classifyNestedBufVec(.none) != 1000 { return 23 }
    if classifyNestedBufVec(.some(.none)) != 2000 { return 24 }
    if classifyNestedBufVec(.some(.some(bv))) != 2 { return 25 }
    if classifyNestedBufVec(.some(.some(BufVec.{ buf = Slice(i32).empty(), len = 0 }))) != 0 { return 26 }

    // 8. Recursive struct runtime check
    n := Node.{ val = 42, next = .some(.none) }
    ok: i64 = 0
    match n.next {
        .none => {},
        .some(inner) => {
            match inner {
                .none => { ok = n.val },
                .some(_) => {},
            }
        },
    }
    if ok != 42 { return 27 }

    // 9. Comptime `#run` evaluation & serialization round-trip check
    if CT_SUM != 380 { return 28 }
    ctPending := #run makePending()
    ctOuterNone := #run makeOuterNoneSlice()
    ctInnerNone := #run makeInnerNoneSlice()
    if classifyPtrState(ctPending) != 30 { return 29 }
    if classifyNestedSlice(ctOuterNone) != 100 { return 30 }
    if classifyNestedSlice(ctInnerNone) != 200 { return 31 }

    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_simd_vectors_masks_memory_reductions_and_shuffles_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array.{ FixedArray }
use std.core.compiler.{ NativeSimd }
use std.core.option.{ Option }
use std.core.simd.{ Simd, SimdLanes, SimdType, FixedSimd, ScalableSimd, SimdElem, SimdMask, simdLanes, simdMinLanes, simdBits }
use std.core.slice.{ Slice }

main :: fn() -> i64 {
    // 1. Unified type constructors, shorthands, and comptime introspection
    if simdMinLanes(Simd(u8, .fixed(16))) != 16 { return 1 }
    if f32x4.lanes() != 4 || f32x4.LANES != 4 { return 2 }
    if boolx16.lanes() != 16 || boolx16.LANES != 16 { return 3 }
    if simdBits(u8x16) != 128 || simdBits(f64x2) != 128 { return 4 }
    if !SimdType(u8x16) || !SimdType(f32x8) || SimdType(i32) { return 5 }
    if !SimdType(NativeSimd(u8)) || NativeSimd(u8).lanes() < 16 || !ScalableSimd(Simd(u8)) || FixedSimd(Simd(u8)) { return 6 }

    // 2. Construction, lane access, fromArray / toArray, iota
    v := i32x4.iota()
    if v.get(0) != 0 || v.get(1) != 1 || v.get(2) != 2 || v.get(3) != 3 { return 7 }
    v2 := v.with(2, 20)
    if v2.get(2) != 20 || v.get(2) != 2 { return 8 }
    arr: [4]i32 = [10, 20, 30, 40]
    va := i32x4.fromArray(arr)
    arrOut := va.toArray()
    if arrOut[0] != 10 || arrOut[3] != 40 { return 9 }

    // 3. Horizontal reductions
    if va.reduceAdd() != 100 { return 10 }
    if va.reduceMin() != 10 || va.reduceMax() != 40 { return 11 }
    vMul := i32x4.fromArray([2, 3, 4, 5])
    if vMul.reduceMul() != 120 { return 12 }
    vb := u8x4.fromArray([0b1100u8, 0b1010u8, 0b1110u8, 0b1000u8])
    if vb.reduceAnd() != 0b1000u8 || vb.reduceOr() != 0b1110u8 || vb.reduceXor() != 0b0000u8 { return 13 }

    // 4. Mask operations: comparisons, .&, .|, .^, !, any/all/none, prefix, select, toBitmask/fromBitmask
    m := va .> i32x4.splat(15)
    if !m.any() || m.all() || m.none() { return 14 }
    if m.toBitmask() != 0b1110u64 { return 15 }
    if m.countOnes() != 3 { return 16 }
    if match m.firstSet() { .some(i) => i != 1, .none => true } { return 17 }
    if match m.lastSet() { .some(i) => i != 3, .none => true } { return 18 }
    mXor := m .^ boolx4.fromBitmask(0b0101u64)
    if mXor.toBitmask() != 0b1011u64 { return 19 }
    pref := boolx8.prefix(5)
    if pref.toBitmask() != 0b00011111u64 { return 20 }
    sel := m.select(i32x4.splat(100), i32x4.splat(1))
    if sel.reduceAdd() != 301 { return 21 }

    // 5. Slice load/store, loadOr, storePartial, compressStoreUnchecked, raw Ptr loadPtr/storePtr
    buf: [6]i32 = [5, 6, 7, 8, 9, 10]
    s: Slice(i32) = buf
    loaded := i32x4.load(s, 1)
    if loaded.reduceAdd() != 30 { return 22 }
    tail := i32x4.loadOr(s, 4, i32x4.splat(100))
    if tail.get(0) != 9 || tail.get(1) != 10 || tail.get(2) != 100 || tail.get(3) != 100 { return 23 }
    dstBuf: [4]i32 = [0, 0, 0, 0]
    dstSlice: Slice(i32) = dstBuf
    unsafe { va.compressStoreUnchecked(inout dstSlice, 0, m) }
    if dstBuf[0] != 20 || dstBuf[1] != 30 || dstBuf[2] != 40 { return 24 }
    rawV := unsafe { i32x4.loadPtr(s.asPtr()) }
    if rawV.reduceAdd() != 26 { return 25 }

    // 6. bitCast and castTo (int <-> int, int <-> float, float <-> float)
    u4 := u8x4.fromArray([1u8, 2u8, 3u8, 4u8])
    widened := u4.to(u32x4)
    if widened.reduceAdd() != 10u32 { return 26 }
    fv := i32x4.fromArray([-4, 9, -16, 25]).to(f32x4)
    fAbs := fv.abs().sqrt()
    if fAbs.reduceAdd() != 14.0f { return 27 }
    fClamp := f32x4.fromArray([-2.5f, 0.5f, 3.7f, 10.0f]).clamp(f32x4.splat(0.0f), f32x4.splat(5.0f))
    if fClamp.floor().to(i32x4).reduceAdd() != 8 { return 28 }
    bytes4 := u8x4.fromArray([0x01u8, 0x00u8, 0x00u8, 0x00u8])
    signed4 := bytes4.bitCast(i8x4)
    if signed4.get(0) != 1i8 { return 29 }

    // 7. Shuffles & structural ops: interleave, deinterleave, reverse, split, concat, rotate, shift
    a2 := i32x2.fromArray([1, 3])
    b2 := i32x2.fromArray([2, 4])
    inter := a2.interleave(b2)
    if inter.get(0) != 1 || inter.get(1) != 2 || inter.get(2) != 3 || inter.get(3) != 4 { return 30 }
    de := inter.deinterleave()
    if de.0.reduceAdd() != 4 || de.1.reduceAdd() != 6 { return 31 }
    rev := inter.reverse()
    if rev.get(0) != 4 || rev.get(3) != 1 { return 32 }
    sp := inter.split()
    if sp.0.reduceAdd() != 3 || sp.1.reduceAdd() != 7 { return 33 }
    cat := sp.1.concat(sp.0)
    if cat.get(0) != 3 || cat.get(2) != 1 { return 34 }
    rotL := inter.rotateLeftLanes(1)
    if rotL.get(0) != 2 || rotL.get(3) != 1 { return 35 }
    rotR := inter.rotateRightLanes(1)
    if rotR.get(0) != 4 || rotR.get(1) != 1 { return 36 }
    shL := inter.shiftLeftLanes(2, 99)
    if shL.get(0) != 3 || shL.get(1) != 4 || shL.get(2) != 99 || shL.get(3) != 99 { return 37 }
    shR := inter.shiftRightLanes(2, 77)
    if shR.get(0) != 77 || shR.get(1) != 77 || shR.get(2) != 1 || shR.get(3) != 2 { return 38 }

    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_simd_scalable_default_and_register_aggregates_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.simd.{ Simd, SimdLanes, SimdType, FixedSimd, ScalableSimd, SimdMask, simdLanes, simdMinLanes }
use std.core.slice.{ Slice }

SimdAcc :: struct {
    sum: Simd(i32),
    count: usize,
}

makeAcc :: fn(x: i32, c: usize) -> SimdAcc {
    return .{ sum = Simd(i32).splat(x), count = c }
}

maybeVec :: fn(flag: bool, x: i32) -> Option(Simd(i32)) {
    if flag {
        return .some(Simd(i32).splat(x))
    }
    return .none
}

V :: Simd(i32)
U :: Simd(u8)
F :: Simd(f32)
W16 :: Simd(u16, simdLanes(U))

main :: fn() -> i64 {
    // 1. Default Simd(T) is scalable; Simd(T, .fixed(N)) is fixed; Simd(T, .scalable(N)) preserves shape
    if !ScalableSimd(V) || !ScalableSimd(U) || !ScalableSimd(F) { return 1 }
    if FixedSimd(V) || !FixedSimd(Simd(i32, .fixed(4))) { return 2 }
    if simdMinLanes(V) != 4 || simdMinLanes(U) != 16 || simdMinLanes(F) != 4 { return 3 }
    if V.lanes() < 4 || V.byteSize() != V.lanes() *% 4 { return 4 }

    // 2. Unified arithmetic, iota, reductions, reverse, interleave/deinterleave
    idx := V.iota()
    if idx.get(0) != 0 || idx.get(1) != 1 || idx.get(3) != 3 { return 5 }
    doubled := idx + idx
    if doubled.get(3) != 6 { return 6 }
    rev := idx.reverse()
    if rev.get(0) != (V.lanes() -% 1).to(i32, .wrap) || rev.get(V.lanes() -% 1) != 0 { return 7 }
    de := idx.deinterleave()
    if de.0.get(0) != 0 || de.0.get(1) != 2 || de.1.get(0) != 1 || de.1.get(1) != 3 { return 8 }

    // 3. Predicate-first scalable Mask ops (any, all, none, countOnes, firstSet, lastSet, clearFirstSet, select)
    m := idx .>= V.splat(2)
    if !m.any() || m.all() || m.none() { return 9 }
    if m.countOnes() != V.lanes() -% 2 { return 10 }
    if match m.firstSet() { .some(i) => i != 2, .none => true } { return 11 }
    if match m.lastSet() { .some(i) => i != V.lanes() -% 1, .none => true } { return 12 }
    m2 := m.clearFirstSet()
    if match m2.firstSet() { .some(i) => i != 3, .none => true } { return 13 }
    sel := m.select(V.splat(10), V.splat(1))
    if sel.get(0) != 1 || sel.get(1) != 1 || sel.get(2) != 10 { return 14 }

    // 4. Scalable bitCast & castTo (including shape-preserving Simd(U, simdLanes(V)) widening)
    fv := idx.to(F)
    if fv.get(3) != 3.0f { return 15 }
    bits := F.splat(1.0f).bitCast(Simd(u32))
    if bits.get(0) != 0x3f800000u32 { return 16 }
    if !ScalableSimd(W16) || simdMinLanes(W16) != 16 { return 17 }
    wu := U.splat(5u8).to(W16)
    if wu.get(0) != 5u16 || wu.get(15) != 5u16 { return 18 }

    // 5. Register-only scalable aggregates: struct SimdAcc, Option(Simd(i32)), tuple (Simd(i32), Simd(i32))
    acc := makeAcc(7, 3)
    if acc.count != 3 || acc.sum.get(0) != 7 { return 19 }
    if match maybeVec(true, 42) { .some(v) => v.get(0) != 42, .none => true } { return 20 }
    if match maybeVec(false, 42) { .some(_) => true, .none => false } { return 21 }

    // 6. Scalable Slice loadOr / storePartial
    buf: [6]i32 = [11, 22, 33, 44, 55, 66]
    s: Slice(i32) = buf
    loaded := V.loadOr(s, 3, V.splat(99))
    if loaded.get(0) != 44 || loaded.get(1) != 55 || loaded.get(2) != 66 || loaded.get(3) != 99 { return 22 }

    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_simd_scalable_rejects_memory_layouts() {
    let bad_array = "\
use std.core.base
use std.core.simd.{ Simd }
main :: fn() -> i64 {
    a: [4]Simd(f32) = [Simd(f32).zero(), Simd(f32).zero(), Simd(f32).zero(), Simd(f32).zero()]
    return 0
}
";
    assert!(run(bad_array, &[]).is_err(), "[4]Simd(f32) must be rejected");

    let bad_slice = "\
use std.core.base
use std.core.simd.{ Simd }
use std.core.slice.{ Slice }
take :: fn(s: Slice(Simd(f32))) -> usize = s.len()
main :: fn() -> i64 {
    f := take
    return 0
}
";
    assert!(run(bad_slice, &[]).is_err(), "Slice(Simd(f32)) must be rejected");

    let bad_repr_c = "\
use std.core.base
use std.core.simd.{ Simd }
@repr(c)
BadC :: struct {
    v: Simd(f32),
}
main :: fn() -> i64 {
    b := BadC { v = Simd(f32).zero() }
    return 0
}
";
    assert!(run(bad_repr_c, &[]).is_err(), "@repr(c) struct with Simd(f32) must be rejected");

    let bad_sizeof = "\
use std.core.base
use std.core.mem.{ sizeOf }
use std.core.simd.{ Simd }
main :: fn() -> i64 = sizeOf(Simd(f32)).to(i64, .wrap)
";
    assert!(run(bad_sizeof, &[]).is_err(), "sizeOf(Simd(f32)) must be rejected");
}

#[test]
fn enum_inference_comptime_closures_and_generics_end_to_end() {
    let src = "\
use std.core.base
use std.core.option.{ Option }

E :: enum { a, b };
P :: enum { a, b(i32), c(E) };
G :: enum($T: type) { none, some(T) };

t1 :: fn() -> E { return .a };
t2 :: fn() -> E = .b;
p1 :: fn() -> P { return .b(42) };
p2 :: fn() -> P { return .c(.b) };
g1 :: fn($T: type) -> G(T) { return .none };
g2 :: fn($T: type, $x: T) -> G(T) { return .some(x) };
ctLocal :: fn() -> P {
    x: P = .a;
    x = .b(17);
    return x;
};
ctMatch :: fn(n: i32) -> P = match n { 0 => .a, _ => .b(n) };
ctUnwrap :: fn($p: P) -> i32 = match p { .a => 1, .b(n) => n, .c(.a) => 2, .c(.b) => 3 };

C1 :: t1();
C2 :: p1();
C3 :: p2();
C4 :: g1(i32);
C5 :: g2(i32, 99);
C6 :: ctLocal();
C7 :: ctMatch(7);
C8 :: ctUnwrap(p1());
EQ1 :: if p1() == .b(42) && .b(42) == p1() { 1 } else { 0 };
NE1 :: if p1() != .a && .a != p1() { 1 } else { 0 };

applyE :: fn(f: fn() -> E) -> E = f()
applyP :: fn(f: fn() -> P) -> P = f()
applyBoolE :: fn(f: fn(bool) -> E) -> E = f(true)
id :: fn(x: $T) -> T = x
takeOpt :: fn(x: Option($T)) -> T = match x { .some(v) => v, .none => 0 }

main :: fn() -> i64 {
    if C1 != .a { return 1 }
    if match C2 { .b(n) => n != 42, _ => true } { return 2 }
    if match C3 { .c(.b) => false, _ => true } { return 3 }
    if match C4 { .none => false, .some(_) => true } { return 4 }
    if match C5 { .some(n) => n != 99, .none => true } { return 5 }
    if match C6 { .b(n) => n != 17, _ => true } { return 6 }
    if match C7 { .b(n) => n != 7, _ => true } { return 7 }
    if C8 != 42 || EQ1 != 1 || NE1 != 1 { return 8 }

    if applyE(fn() { return .a }) != .a { return 9 }
    if applyE(fn() = .b) != .b { return 10 }
    if applyE({ .a }) != .a { return 11 }
    if match applyP(fn() { return .b(3) }) { .b(n) => n != 3, _ => true } { return 12 }
    if match applyP(fn() = .b(4)) { .b(n) => n != 4, _ => true } { return 13 }
    if applyBoolE(fn(c: bool) = if c { .a } else { .b }) != .a { return 14 }
    if applyBoolE(fn(c: bool) { if c { return .b }; return .a }) != .b { return 15 }

    e: E = id(.b)
    if e != .b { return 16 }
    p: P = id(.b(55))
    if match p { .b(n) => n != 55, _ => true } { return 17 }
    if takeOpt(.some(12i32)) != 12 { return 18 }
    if t2() != .b { return 19 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn local_constants_comptime_value_args_defaults_and_nested_match_end_to_end() {
    let src = "\
use std.core.base
use std.core.option.{ Option }
use std.core.simd.{ Simd }

E :: enum { a, b }
P :: enum { a, b(i32) }
Wrap :: enum { x(E), y }

mkA :: fn() -> E { return .a }
evalE :: fn($e: E) -> i32 = match e { .a => 10, .b => 20 }
evalCtIf :: fn($e: E) -> i32 {
    #if e == .a { return 11 }
    return 22
}
evalPayload :: fn($p: P) -> i32 = match p { .a => 1, .b(n) => n + 5 }
addN :: fn(x: i32, $n: i32) -> i32 = x + n
mulK :: fn(x: i32, $$k: i32) -> i32 = x * k
defE :: fn($e: E = .a) -> i32 = match e { .a => 1, .b => 2 }
defP :: fn($p: P = .b(9)) -> i32 = match p { .a => 1, .b(n) => n }
defInt :: fn($n: i32 = 5) -> i32 = n * 2
rtDefP :: fn(p: P = .b(15)) -> i32 = match p { .a => 1, .b(n) => n }

matchWrap :: fn(w: Wrap) -> i32 = match w { .x(.a) => 1, .x(.b) => 2, .y => 3 }
matchWrapOr :: fn(w: Wrap) -> i32 = match w { .x(.a | .b) => 10, .y => 5 }
matchOptBool :: fn(o: ?bool) -> i32 = match o { .some(true) => 1, .some(false) => 2, .none => 3 }
matchPair :: fn(t: (bool, E)) -> i32 = match t { (true, .a) => 1, (true, .b) => 2, (false, _) => 3 }

main :: fn() -> i64 {
    if evalE(mkA()) != 10 { return 1 }
    if evalE(.b) != 20 { return 2 }
    if evalCtIf(.a) + evalCtIf(.b) != 33 { return 3 }
    if evalPayload(.b(37)) != 42 { return 4 }
    if addN(30, 12) != 42 { return 5 }
    if mulK(6, 7) != 42 { return 6 }
    if defE() + defE(.b) != 3 { return 7 }
    if defP() + defP(.a) != 10 { return 8 }
    if defInt() + defInt(3) != 16 { return 9 }
    if rtDefP() != 15 { return 10 }

    x :: mkA()
    if match x { .a => false, .b => true } { return 11 }
    N :: 4
    arr: [N]i32 = [10, 20, 30, 40]
    if arr[2] != 30 { return 12 }
    localE :: E.b
    if evalE(localE) != 20 { return 13 }
    V :: Simd(i32)
    sv := V.splat(5)
    if sv.get(0) != 5 { return 14 }

    if matchWrap(.x(.a)) + matchWrap(.x(.b)) + matchWrap(.y) != 6 { return 15 }
    if matchWrapOr(.x(.b)) + matchWrapOr(.y) != 15 { return 16 }
    if matchOptBool(.some(true)) + matchOptBool(.some(false)) + matchOptBool(.none) != 6 { return 17 }
    if matchPair((true, .b)) + matchPair((false, .a)) != 5 { return 18 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn comptime_calls_execute_loops_mutation_aggregates_and_generics_on_vm() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.range
use std.core.str

// 1. Loops + mutable locals at compile time (impossible in the old AST folder!)
fib :: fn(n: i64) -> i64 {
    a: i64 = 0
    b: i64 = 1
    for _ in 0..n {
        next := a + b
        a = b
        b = next
    }
    return a
}

// 2. Recursion at compile time
fact :: fn(n: i64) -> i64 {
    if n <= 1 { return 1 }
    return n * fact(n - 1)
}

// 3. Large (> 16 B, by-ptr ABI) struct passed to and returned from comptime VM
Big :: struct { a: i64, b: i64, c: i64 }

extend Big {
    total :: fn(self) -> i64 = self.a + self.b + self.c
}

makeBig :: fn(base: i64) -> Big {
    return Big.{ a = base, b = base * 2, c = base * 3 }
}

sumBig :: fn(x: Big) -> i64 {
    return x.a + x.b + x.c
}

// 4. Payload & niche enums passed to and returned from comptime VM
Val :: enum {
    none,
    small(u8),
    pair(i64, i64),
}

evalVal :: fn(v: Val) -> i64 {
    return match v {
        .none => 0,
        .small(x) => x.to(i64),
        .pair(a, b) => a * 10 + b,
    }
}

makeVal :: fn(n: i64) -> Val {
    if n == 0 { return .none }
    if n < 10 { return .small(n.to(u8)) }
    return .pair(n, n + 1)
}

// 5. Strings at compile time (including scalable Simd(u8) findByte inside str!)
strWeight :: fn(s: str) -> i64 {
    bs := s.asBytes()
    acc: i64 = 0
    for i in 0usize..bs.len() {
        acc += bs[i].to(i64)
    }
    return acc
}

findInStr :: fn(s: str, b: u8) -> i64 {
    return match s.findByte(b) {
        .some(idx) => idx.to(i64),
        .none => -1,
    }
}

// 6. Generic function with a loop executed at compile time
repeatAdd :: fn($T: type, start: T, step: T, n: i64) -> T {
    acc := start
    for _ in 0..n {
        acc = acc + step
    }
    return acc
}

// All of these are evaluated at compile time as constants (including array length)!
FIB10 :: fib(10)
FACT6 :: fact(6)
BIG_VAL :: makeBig(7)
BIG_SUM :: sumBig(BIG_VAL)
VAL_A :: evalVal(makeVal(0))
VAL_B :: evalVal(makeVal(5))
VAL_C :: evalVal(makeVal(12))
STR_W :: strWeight(\"ABC\")
STR_POS :: findInStr(\"hello_dark_simd_world\", 100u8) // 'd' at index 6
STR_LEN :: \"hello\".len()
BIG_TOT :: BIG_VAL.total()
GEN_I :: repeatAdd(i64, 10, 3, 5)
ARR_LEN :: fib(6) // 8

main :: fn() -> i64 {
    if FIB10 != 55 { return 1 }
    if FACT6 != 720 { return 2 }
    if BIG_SUM != 42 || BIG_TOT != 42 { return 3 }
    if VAL_A != 0 || VAL_B != 5 || VAL_C != 133 { return 4 }
    if STR_W != 65 + 66 + 67 { return 5 }
    if STR_POS != 6 || STR_LEN != 5usize { return 8 }
    if GEN_I != 25 { return 6 }
    arr: [ARR_LEN]i64 = [1, 2, 3, 4, 5, 6, 7, 8]
    if arr[7] != 8 { return 7 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn comptime_type_functions_and_host_intrinsics_run_on_vm() {
    let src = "\
use std.core.base
use std.core.float
use std.core.int
use std.core.ops
use std.core.range

// 1. Plain `-> type` function with runtime-style loop computing bit width!
nextPow2Int :: fn(minBits: usize, signed: bool) -> type {
    bits: usize = 8
    while bits < minBits {
        bits = bits * 2
    }
    if signed {
        if bits <= 8 { return i8 }
        if bits <= 16 { return i16 }
        if bits <= 32 { return i32 }
        return i64
    }
    if bits <= 8 { return u8 }
    if bits <= 16 { return u16 }
    if bits <= 32 { return u32 }
    return u64
}

// 2. Plain `(T: type) -> type` function with zero monomorphization (lowers `type` to `i64`!)
widenInt :: fn(T: type) -> type {
    if !Integer(T) {
        return T
    }
    return nextPow2Int(T.Info.bits * 2, T.Info.flags.signed)
}

// 3. `type == type` and `type != type` executed on the DIL VM as `i64` comparison
isFloatOrBool :: fn(T: type) -> bool {
    if T == bool { return true }
    if Floating(T) && T != f16 { return true }
    return false
}

// 4. `T.Info.bits`, `T.Info.format`, `T.Info.lanes`, and `builtin.array.make` on the DIL VM
typeScore :: fn(T: type) -> i64 {
    if Integer(T) {
        return T.Info.bits.to(i64)
    }
    if Floating(T) {
        return match T.Info.format {
            .f16 => 16,
            .bf16 => 17,
            .f32 => 32,
            .f64 => 64,
            .f128 => 128,
        }
    }
    if MaskType(T) {
        return T.Info.lanes.to(i64)
    }
    return -1
}

T20 :: nextPow2Int(20, true)   // i32
U10 :: nextPow2Int(10, false)  // u16
W_I16 :: widenInt(i16)         // i32
W_U8 :: widenInt(u8)           // u16
W_F32 :: widenInt(f32)         // f32 (unchanged)
OK_B :: isFloatOrBool(bool)
OK_F :: isFloatOrBool(f64)
NO_F16 :: isFloatOrBool(f16)
NO_I32 :: isFloatOrBool(i32)
S_I32 :: typeScore(i32)
S_F64 :: typeScore(f64)
S_BF16 :: typeScore(bf16)
S_MASK :: typeScore(boolx8)

main :: fn() -> i64 {
    a: T20 = -100000
    b: U10 = 60000
    c: W_I16 = 42
    d: W_U8 = 300
    e: W_F32 = 1.5
    if a != -100000i32 { return 1 }
    if b != 60000u16 { return 2 }
    if c != 42i32 { return 3 }
    if d != 300u16 { return 4 }
    if e < 1.0f || e > 2.0f { return 5 }
    if !OK_B || !OK_F || NO_F16 || NO_I32 { return 6 }
    if S_I32 != 32 || S_F64 != 64 || S_BF16 != 17 || S_MASK != 8 { return 7 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

/// Helper like `run` that also loads the `std` package (for `std.vec`, `std.dict`, `std.string`).
fn run_with_std(src: &str, args: &[Value]) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("the std library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", format!("use std.core.base\n{src}"));
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("a main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    if !report.is_empty() {
        return Err(report);
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, args)
}

#[test]
fn all_dk_constructs_lower_and_run_at_comptime_on_dil_vm() {
    let src = "\
use std.core.ops
use std.core.range
use std.core.iter
use std.core.option.{ Option }
use std.core.slice.{ Slice }
use std.core.str.{ str }
use std.core.simd
use std.core.dyn.{ Dyn }
use std.core.ptr.{ Ptr }
use std.core.mem.{ sizeOf, alignOf }
use std.core.syntax.{ Code, TokenStream }
use std.core.loc.{ Loc }
use std.core.schema.{ Schema, FieldSpec, fieldsOf, paramsOf }
use std.collections.{ Vec }
use std.collections.{ Dict }

// 1. Control flow: while, for .., for ..=, labeled break with value, continue, match w/ guards & or-patterns, is, defer
Shape :: enum {
    empty,
    circle(i64),
    rect(i64, i64),
}

evalControlFlow :: fn() -> i64 {
    acc := 0i64
    // for .. and ..=
    for i in 0i64..5 {
        if i == 2 { continue }
        acc += i
    } // 0+1+3+4 = 8
    for i in 1i64..=3 {
        acc += i
    } // +6 = 14

    // labeled block break with value
    found := outer@ {
        j := 0i64
        while j < 10 {
            if j == 7 { break@outer j * 2 }
            j += 1
        }
        break@outer 0
    }
    acc += found // +14 = 28

    // match with payload enums, or-patterns, guards, `is`
    shapes: [3]Shape = [.empty, .circle(5), .rect(3, 4)]
    for idx in 0usize..3 {
        s := shapes[idx]
        if s is .empty {
            acc += 1
        }
        v := match s {
            .circle(r) if r > 3 => r * 2,
            .rect(w, h) => w * h,
            .empty | .circle(_) => 0,
        }
        acc += v
    } // +1 + 10 + 12 = +23 => 51

    // defer executes on return
    acc += withDefer(4) // 4 + 10 = 14 => 65
    return acc
}

withDefer :: fn(start: i64) -> i64 {
    x := start
    bumpDeferred(&x)
    return x
}

bumpDeferred :: fn(x: inout i64) {
    defer { x += 10 }
}

// 2. Types: union punning, arbitrary-width ints, Within, floats, SIMD, pointers, tuples, arrays
Bits :: union {
    u: u32,
    f: f32,
}

makeUnion :: fn(bits: u32) -> Bits = Bits.{ u = bits }

Small :: u32 within 1..=10

evalTypesAndSimd :: fn() -> i64 {
    // Union marshaling across comptime boundary + unsafe field read
    u := makeUnion(0x3f80_0000u32) // 1.0f32
    fval := unsafe { u.f }
    total := 0i64
    if fval > 0.5f && fval < 1.5f { total += 10 }

    // Arbitrary-width ints & Within
    tiny: i3 = 3
    w: Small = 7
    if tiny == 3i3 { total += 5 }
    total += w.to(i64) // +7 => 22

    // SIMD vector + mask reduction
    v := i32x4.fromArray([10, 20, 30, 40])
    m := v .> i32x4.splat(15)
    if m.countOnes() == 3 { total += v.reduceAdd().to(i64) } // +100 => 122

    // Unsafe pointer read & pointer arithmetic
    buf: [2]i64 = [11, 9]
    bufSlice: Slice(i64) = buf
    unsafe {
        p := bufSlice.asPtr()
        total += p.read() + p.add(1).read()
    } // +20 => 142

    // Tuple + fixed array + slice
    pair := (3i64, true)
    if pair.1 { total += pair.0 } // +3 => 145
    return total
}

// 3. Closures, generics, Dyn(Tr), extension methods, default/named args, #if, Vec & Dict at comptime!
Adder :: trait {
    add :: fn(inout self, n: i64)
    val :: fn(self) -> i64
}

Boxed :: struct { v: i64 }
extend Boxed: Adder {
    add :: fn(inout self, n: i64) { self.v += n }
    val :: fn(self) -> i64 = self.v
}

bumpDyn :: fn(a: inout Dyn(Adder), delta: i64 = 5) {
    a.add(delta)
}

applyTwice :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(f(x))

evalPolyAndStd :: fn() -> i64 {
    // Closure capturing local
    offset := 3i64
    res := applyTwice(10, { $0 + offset }) // 16

    // Dyn(Adder) with inout self + default & named arg
    b := Boxed.{ v = 1 }
    bumpDyn(&b)
    bumpDyn(&b, delta = 4)
    res += b.val() // +10 => 26

    // #if conditional compilation
    #if true {
        res += 4 // => 30
    } else {
        res += 999
    }

    // std.vec.Vec at comptime (heap alloc + growth + indexing + drop!)
    vec := Vec(i64).new()
    for i in 1i64..=5 {
        vec.push(i * 10)
    }
    for i in 0usize..vec.len() {
        res += vec[i]
    } // +150 => 180

    // std.dict.Dict at comptime (hash table alloc + insert + get!)
    map := Dict(i64, i64).new()
    map.insert(1, 100)
    map.insert(2, 200)
    if match map.get(2) { .some(v) => v == 200, .none => false } {
        res += 20 // => 200
    }
    return res
}

// 4. Metaprogramming on DIL VM: Code.parse, #code, Loc.{of,file,line,col}, TokenStream, Schema closures!
Record :: struct {
    a: i64,
    drop_me: i64,
    @private(file) secret: i64,
}

// Schema with closure callbacks (.filter, .map, .update) + .omitNamed + .rename running on DIL VM!
Transformed :: struct {
    ..fieldsOf(Record)
        .filter({ $0.isPublic() })
        .rename(\\.a, \"alpha\")
        .omitNamed(\"drop_me\")
        .map({ $0.withDefault(42i64) })
}

helperFn :: fn(first: i64, second: i64 = 7) -> i64 = first + second
PARAM_COUNT :: paramsOf(helperFn).len()

// Code.parse + #insert
parseAdd :: fn.code() -> Code = Code.parse(\"19 + 23\")

// TokenStream.lex + Loc.{of,file,line,col}
evalSyntaxAndLoc :: fn() -> i64 {
    ts := TokenStream.lex(\"x := 1 + 2\")
    toks := ts.semanticTokens()
    if toks.len() < 4 { return -1 }
    sp := toks[0].span
    loc := Loc.of(sp)
    score := toks.len().to(i64)
    if loc.line().to(u32) >= 1u32 && loc.col().to(u32) >= 1u32 && loc.file().len() > 0 {
        score += 100
    }
    return score
}

CT_FLOW :: evalControlFlow()
CT_TYPES :: evalTypesAndSimd()
CT_UNION :: makeUnion(0x4000_0000u32) // 2.0f32 marshaled directly as top-level union const!
CT_POLY :: evalPolyAndStd()
CT_SYNTAX :: evalSyntaxAndLoc()

main :: fn() -> i64 {
    if CT_FLOW != 65 { return 1 }
    if CT_TYPES != 145 { return 2 }
    if unsafe { CT_UNION.u } != 0x4000_0000u32 { return 3 }
    if CT_POLY != 200 { return 4 }
    if CT_SYNTAX < 104 { return 5 }
    if PARAM_COUNT != 2usize { return 6 }
    // Spliced Transformed struct has single field `alpha: i64 = 42`
    t := Transformed.{}
    if t.alpha != 42 { return 7 }
    // Code.parse spliced via #insert
    parsed := #insert(parseAdd())
    if parsed != 42 { return 8 }
    if evalPolyAndStd() != 200 { return 10 }
    if sizeOf(Transformed) != 8usize || alignOf(Transformed) != 8usize { return 9 }
    return 0
}
";
    assert_eq!(run_with_std(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn comptime_vm_performance_heavy_loops_and_macros() {
    let src = "\
use std.core.ops
use std.core.range
use std.core.str.{ str }
use std.core.syntax.{ Code, TokenStream }
use std.core.schema.{ Schema, FieldSpec, fieldsOf }

// 1. Heavy numeric comptime loop: count primes up to 4000 (~550 primes)
countPrimes :: fn(limit: i64) -> i64 {
    count := 0i64
    n := 2i64
    while n <= limit {
        isPrime := true
        d := 2i64
        while d * d <= n {
            if n % d == 0 {
                isPrime = false
                break
            }
            d += 1
        }
        if isPrime { count += 1 }
        n += 1
    }
    return count
}

// 2. Repeated TokenStream.lex loop on DIL VM
lexLoop :: fn(iters: i64) -> i64 {
    total := 0i64
    i := 0i64
    while i < iters {
        ts := TokenStream.lex(\"alpha := beta * 2 + gamma - 1\")
        total += ts.semanticTokens().len().to(i64)
        i += 1
    }
    return total
}

// 3. Repeated Schema transforms with VM closure callbacks in a loop
Row :: struct {
    id: i64,
    a: i64,
    b: i64,
    @private(file) hidden: i64,
}

schemaLoop :: fn(iters: i64) -> i64 {
    total := 0i64
    i := 0i64
    while i < iters {
        s := fieldsOf(Row)
            .filter({ $0.isPublic() })
            .omitNamed(\"id\")
            .map({ $0.withDefault(i) })
        total += s.len().to(i64)
        i += 1
    }
    return total
}

// 4. Dynamic Code.parse macro
makeExpr :: fn.code() -> Code = Code.parse(\"100 + 200 + 300\")

PRIMES :: countPrimes(4000)
LEX_TOKS :: lexLoop(100)
SCHEMA_FIELDS :: schemaLoop(50)

main :: fn() -> i64 {
    if PRIMES != 550 { return 1 }
    if LEX_TOKS < 500 { return 2 }
    if SCHEMA_FIELDS != 100 { return 3 }
    if #insert(makeExpr()) != 600 { return 4 }
    return 0
}
";
    let start = std::time::Instant::now();
    let val = run(src, &[]).unwrap();
    let elapsed = start.elapsed();
    eprintln!(
        "[perf] comptime_vm_performance_heavy_loops_and_macros: {:.2} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    assert_eq!(val, Value::Int(0));
    assert!(
        elapsed.as_secs() < 15,
        "comptime VM heavy workload took too long: {elapsed:?}"
    );
}

#[test]
fn kotlin_style_keyword_and_named_block_labels_work_at_runtime_and_comptime() {
    let src = "\
use std.core.ops
use std.core.range
use std.core.iter
use std.core.option.{ Option }

evalKotlinLabels :: fn() -> i64 {
    score := 0i64

    // 1. Closest keyword label: `break@while` directly inside `while`
    i := 0i64
    while i < 10 {
        if i == 4 { break@while }
        i += 1
    }
    if i != 4 { return -1 }
    score += i // 4

    // 2. `break@while` and `continue@while` from inside an inner `for` loop
    outerI := 0i64
    innerHits := 0i64
    while outerI < 5 {
        outerI += 1
        for j in 0i64..5 {
            innerHits += 1
            if outerI == 3 && j == 1 { break@while }
            if j == 0 { continue@while }
        }
    }
    // outerI=1: j=0 -> continue@while (1 hit)
    // outerI=2: j=0 -> continue@while (2 hits)
    // outerI=3: j=0 -> continue@while (3 hits)
    // Wait: j==0 continues before j==1! Let's test j==1 continue and j==2 break cleanly:
    outer2 := 0i64
    hits2 := 0i64
    while outer2 < 5 {
        outer2 += 1
        for j in 0i64..5 {
            hits2 += 1
            if outer2 == 3 && j == 1 { break@while }
            if j == 2 { continue@while }
        }
    }
    // outer2=1: j=0,1,2 (3 hits) -> continue@while
    // outer2=2: j=0,1,2 (3 hits) -> continue@while
    // outer2=3: j=0,1 (2 hits) -> break@while
    if outer2 != 3 || hits2 != 8 || innerHits != 5 { return -2 }
    score += hits2 // 12

    // 3. `break@for` and `continue@for` from inside an inner `while` loop
    forHits := 0i64
    for a in 0i64..5 {
        b := 0i64
        while b < 5 {
            forHits += 1
            if a == 2 && b == 1 { break@for }
            if b == 2 { continue@for }
            b += 1
        }
    }
    // a=0: b=0,1,2 (3 hits) -> continue@for
    // a=1: b=0,1,2 (3 hits) -> continue@for
    // a=2: b=0,1 (2 hits) -> break@for
    if forHits != 8 { return -3 }
    score += forHits // 20

    // 4. Value-producing `break@while v`, `break@for v`, exhaustion `.none`, and infinite `for { break@for v }`
    wVal := while true { break@while 10i64 }
    fVal := for k in 0i64..10 { if k == 6 { break@for k * 2 } }
    fMiss := for k in 0i64..4 { if k == 99 { break@for k } }
    wMiss := while false { break@while 1i64 }
    infVal := for { break@for 7i64 }
    wUnwrapped := match wVal { .some(v) => v, .none => -100 }
    fUnwrapped := match fVal { .some(v) => v, .none => -100 }
    if wUnwrapped != 10 || fUnwrapped != 12 || infVal != 7 || !(fMiss is .none) || !(wMiss is .none) { return -4 }
    score += wUnwrapped + fUnwrapped + infVal // 49

    // 5. Shadowing: `break@while` exits only the closest (inner) `while`
    outerCount := 0i64
    while outerCount < 3 {
        outerCount += 1
        k := 0i64
        while k < 10 {
            if k == 2 { break@while }
            k += 1
        }
    }
    if outerCount != 3 { return -5 }
    score += outerCount // 52

    // 6. Body-attached named block on `while`: `while i < 10 test@{ break@test }` & `continue@test`
    t := 0i64
    tSum := 0i64
    while t < 10 test@{
        t += 1
        if t == 2 { continue@test }
        if t == 5 { break@test }
        tSum += t
    }
    // t=1 (+1), t=2 (skip), t=3 (+3), t=4 (+4), t=5 (break) => tSum = 8
    if t != 5 || tSum != 8 { return -6 }
    score += tSum // 60

    // 7. Value-producing body-attached named blocks on `while`, `for`, and infinite `for`
    wNamed := while true test@{ break@test 11i64 }
    fNamed := for x in 0i64..5 outer@{
        for y in 0i64..5 inner@{
            if x == 2 && y == 3 { break@outer x * 10 + y }
            if y == 4 { continue@inner }
        }
    }
    infNamed := for spin@{ break@spin 9i64 }
    wn := match wNamed { .some(v) => v, .none => -100 }
    fn_ := match fNamed { .some(v) => v, .none => -100 }
    if wn != 11 || fn_ != 23 || infNamed != 9 { return -7 }
    score += wn + fn_ + infNamed // 103

    // 8. Glued standalone labeled block `done@{ ... }` & labeled `if` branch `if c branch@{ ... }`
    blk := done@{
        if true { break@done 17i64 }
        0i64
    }
    ifBlk := if score > 0 branch@{
        if true { break@branch 13i64 }
        0i64
    } else {
        0i64
    }
    if blk != 17 || ifBlk != 13 { return -8 }
    score += blk + ifBlk // 133

    // 9. Labeled loop containing a labeled inner block (`while c outer@{ step@{ ... } }`)
    sIdx := 0i64
    sAcc := 0i64
    while sIdx < 5 outer@{
        step@{
            sIdx += 1
            if sIdx == 2 { break@step }   // exits `step` block only, continues `outer` while!
            if sIdx == 4 { break@outer }  // exits `outer` while loop!
            sAcc += sIdx
        }
    }
    // sIdx=1 (+1), sIdx=2 (skip rest of step), sIdx=3 (+3), sIdx=4 (break outer) => sAcc = 4
    if sIdx != 4 || sAcc != 4 { return -9 }
    score += sAcc // 137

    // 10. Unlabeled `break` inside a labeled block exits the enclosing loop (not just the block)
    uIdx := 0i64
    while uIdx < 10 {
        uIdx += 1
        guard@{
            if uIdx == 3 { break }
        }
    }
    if uIdx != 3 { return -10 }
    score += uIdx // 140

    // 11. `if` / `else if` / `else` with guard-skipping `break@if val` AND implicit `Option(T)` when `else` is omitted!
    optBreak := if score > 0 {
        if score == 140 { break@if 10i64 }
        999i64
    }
    optFall := if score > 0 {
        if score == 999 { break@if 10i64 }
        42i64
    }
    optNone := if score < 0 {
        if score == -1 { break@if 10i64 }
        999i64
    }
    optElif := if false {
        1i64
    } else if true {
        if true { break@if 15i64 }
        2i64
    }
    ifVal := if score > 0 {
        if score == 140 { break@if 10i64 }
        999i64
    } else {
        -1i64
    }
    elifVal := if false {
        1i64
    } else if true {
        if true { break@if 15i64 }
        2i64
    } else {
        3i64
    }
    namedIf := check@{
        if true {
            inner := if true { break@if 5i64 } else { 0i64 }
            if inner == 5 { break@check inner + 7 }
            0i64
        } else {
            0i64
        }
    }
    stmtIf := 1i64
    if true {
        for _ in 0i64..3 {
            break@if
        }
        stmtIf = 999
    }
    ob := match optBreak { .some(v) => v, .none => -1 }
    of_ := match optFall { .some(v) => v, .none => -1 }
    oe := match optElif { .some(v) => v, .none => -1 }
    if ob != 10 || of_ != 42 || !(optNone is .none) || oe != 15 { return -11 }
    if ifVal != 10 || elifVal != 15 || namedIf != 12 || stmtIf != 1 { return -11 }
    score += ifVal + elifVal + namedIf + stmtIf // 178

    // 12. `match` with `break@match val` and named block `pick@{ match ... }`
    opt: Option(i64) = .some(6)
    m1 := match opt {
        .some(v) => {
            if v > 5 { break@match v * 2 }
            v
        },
        .none => 0i64,
    }
    m2 := pick@{
        match opt {
            .some(v) => {
                if v == 6 { break@pick 11i64 }
                1i64
            },
            .none => 0i64,
        }
    }
    if m1 != 12 || m2 != 11 { return -12 }
    score += m1 + m2 // 201

    // 13. Functions & closures with Kotlin-style `return@label val`
    // - named function `return@namedHelper` and keyword `return@fn`
    fnRes := namedHelper(-3) + namedHelper(4) // 1 + 8 = 9
    // - implicit callee label (positional, trailing, shorthand `$0`, method call)
    c1 := applyFn(10, { |x|
        if x > 5 { return@applyFn x + 1 }
        0
    }) // 11
    c2 := applyFn(10) { |x|
        if x > 5 { return@applyFn x + 2 }
        0
    } // 12
    c3 := applyFn(10, {
        if $0 > 5 { return@applyFn $0 + 3 }
        0
    }) // 13
    box := NumBox.{ v = 5 }
    c4 := box.mapVal { |x|
        if x > 0 { return@mapVal x * 3 }
        0
    } // 15
    // - explicit labeled closures (`work@{ |x| ... }`, trailing `applyFn(10) work@{ ... }`, standalone, `@closure`/`@fn`)
    c5 := applyFn(10, work@{ |x|
        if x > 5 { return@work x + 4 }
        0
    }) // 14
    c6 := applyFn(10) step@{ |x|
        if x > 5 { return@step x + 5 }
        0
    } // 15
    standalone := calc@{ |x: i64|
        if x < 0 { return@calc 0 }
        return@fn x + 6
    }
    c7 := standalone(10) // 16
    c8 := applyFn(10, { |x|
        if x > 5 { return@closure x + 7 }
        0
    }) // 17
    if fnRes != 9 || c1 != 11 || c2 != 12 || c3 != 13 || c4 != 15 || c5 != 14 || c6 != 15 || c7 != 16 || c8 != 17 {
        return -13
    }
    score += fnRes + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 // 201 + 122 = 323

    return score
}

namedHelper :: fn(x: i64) -> i64 {
    if x < 0 { return@namedHelper 1 }
    return@fn x * 2
}

applyFn :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)

NumBox :: struct { v: i64 }
extend NumBox {
    mapVal :: fn(self, f: fn(i64) -> i64) -> i64 = f(self.v)
}

CT_KOTLIN_LABELS :: evalKotlinLabels()

main :: fn() -> i64 {
    if CT_KOTLIN_LABELS != 323 { return 1 }
    if evalKotlinLabels() != 323 { return 2 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn promoted_using_structs_dot_type_fn_ir_ct_match_ct_for_and_for_parallel_run() {
    let src = "\
use std.core.ops
use std.core.range
use std.core.iter
use std.core.option.{ Option }
use std.core.loop.{ LoopOptions, ParallelOptions }

// 1. Promoted `using` structs (single + nested) & `.Type`
Base2D :: struct { x: i64, y: i64 }
WithZ :: struct { using pos: Base2D, z: i64 }
Entity :: struct { using loc: WithZ, id: i64 }

bump :: fn(v: inout i64, d: i64) { v += d }

isI64 :: fn($T: type, val: T) -> bool = val.Type == i64

// 2. Standalone `fn.ir` (plain + generic)
irMix :: fn.ir(%a: i64, %b: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %m = arith.muli %a, %c3 : i64
    %r = arith.addi %m, %b : i64
    func.return %r : i64
}

irAdd :: fn.ir($T: type, %a: T, %b: T) -> T {
    %r = arith.addi %a, %b : T
    func.return %r : T
}

// 3. `#match` (dead arm skipped, type patterns, variant payload bindings) & `#for` (range, tuple, array)
OpMode :: enum { add(i64), mul(i64) }

typeWeight :: fn($T: type, v: T) -> i64 {
    return #match T {
        i64 => v + 100i64,
        i32 => 50i64,
        _ => 1i64,
    }
}

applyMode :: fn($M: OpMode, x: i64) -> i64 {
    return #match M {
        .add(k) => x + k,
        .mul(k) => x * k,
    }
}

evalAll :: fn() -> i64 {
    score := 0i64

    // 1. `using` promoted fields: read, write, compound assign, inout borrow, `.Type`
    e := Entity.{ loc = WithZ.{ pos = Base2D.{ x = 10, y = 20 }, z = 30 }, id = 7 }
    e.x = 12
    e.y += 5
    bump(&e.z, 4)
    // 12 + 25 + 34 + 7 = 78
    if e.x != 12 || e.y != 25 || e.z != 34 || e.id != 7 { return -1 }
    if !isI64(i64, e.x) || isI64(i32, 3i32) { return -2 }
    if e.x.Type != i64 { return -3 }
    score += e.x + e.y + e.z + e.id // 78

    // 2. `fn.ir`: plain + generic (i64 and i32)
    ir1 := irMix(4, 5) // 17
    ir2 := irAdd(i64, 10i64, 20i64) // 30
    ir3 := irAdd(i32, 3i32, 4i32) // 7
    if ir1 != 17 || ir2 != 30 || ir3 != 7i32 { return -4 }
    score += ir1 + ir2 // 125

    // 3. `#match` + `#for`
    tw1 := typeWeight(i64, 7i64) // 107
    tw2 := typeWeight(i32, 7i32) // 50
    tw3 := typeWeight(bool, true) // 1
    am1 := applyMode(.add(9), 11) // 20
    am2 := applyMode(.mul(3), 7) // 21
    if tw1 != 107 || tw2 != 50 || tw3 != 1 || am1 != 20 || am2 != 21 { return -5 }
    score += tw1 + tw2 + tw3 + am1 + am2 // 324

    ctSum := 0i64
    #for k in 0i64..5 {
        ctSum += k
    } // 0+1+2+3+4 = 10
    #for k in 1i64..=3 {
        ctSum += k * 2
    } // 2+4+6 = 12 => 22
    #for elem in (3i64, 4i64, 5i64) {
        ctSum += elem
    } // +12 => 34
    if ctSum != 34 { return -6 }
    score += ctSum // 358

    // 4. `for ... with .{ ... }`, `while ... with .{ ... }`, `for.parallel` + `for.reduce`
    hintSum := 0i64
    for i in 0i64..5 with .{ unroll = .some(4), vectorize = .some(2) } {
        hintSum += i
    } // 10
    w := 0i64
    while w < 3 with .{ unroll = .some(2) } {
        w += 1
        hintSum += w
    } // +6 => 16
    if hintSum != 16 { return -7 }
    score += hintSum // 374

    parSum := 0i64
    parXor := 0i64
    for.parallel i in 0i64..100 with .{ deterministic = true, loop = .{ unroll = .some(4) } } {
        v := i + 1
        for.reduce {
            parSum += v
            parXor ^= v
        }
    }
    // sum 1..=100 = 5050; xor 1..=100 = 100
    if parSum != 5050 || parXor != 100 { return -8 }

    // 2D `for.parallel` with conditional `for.reduce`
    gridSum := 0i64
    for.parallel r in 0i64..5, c in 0i64..4 {
        if c >= 2 {
            for.reduce { gridSum += r * 10 + c }
        }
    }
    // r in 0..5, c in {2, 3}: sum_r (20*r + 5) = 20*10 + 25 = 225
    if gridSum != 225 { return -9 }

    // `for.parallel` over a `Slice(i64)`
    arr: [4]i64 = [10, 20, 30, 40]
    sl: Slice(i64) = arr
    slSum := 0i64
    for.parallel x in sl {
        for.reduce { slSum += x }
    }
    if slSum != 100 { return -10 }

    return score + parSum + parXor + gridSum + slSum // 374 + 5050 + 100 + 225 + 100 = 5849
}

CT_ALL :: evalAll()

main :: fn() -> i64 {
    if CT_ALL != 5849 { return 1 }
    if evalAll() != 5849 { return 2 }
    return 0
}
";
    let (built, main) = lowered(src).unwrap();
    let mut dumped = String::new();
    dark_lang_dil::parser::ir::dumper::Writer::new(&mut dumped)
        .write_module(&built.ctx, &built.module)
        .unwrap();
    assert!(dumped.contains("scf.parallel"), "expected scf.parallel in IR:\n{dumped}");
    assert!(dumped.contains("scf.reduce"), "expected scf.reduce in IR:\n{dumped}");
    assert!(dumped.contains("dark.unroll"), "expected dark.unroll hint in IR:\n{dumped}");
    assert!(dumped.contains("dark.deterministic"), "expected dark.deterministic hint in IR:\n{dumped}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).unwrap();
    assert_eq!(vm.call(&main, &[]), Ok(Value::Int(0)));
}

/// The program of [`byte_literals_are_u8_and_a_char_becomes_a_byte_only_checked`]: `main` returns 0 when every check holds.
const BYTE_PROGRAM: &str = "
classify :: fn(c: u8) -> i64 {
    return match c {
        b'a' => 1,
        b'b'..=b'y' => 2,
        b'z' => 3,
        b'\\xFF' => 4,
        _ => 0,
    }
}

CT_BYTE :: b'q'

byteOf :: fn(c: char) -> i64 {
    return match c.to(u8, .try) {
        .ok(b) => b.to(i64),
        .err(_) => -1,
    }
}

main :: fn() -> i64 {
    x := b'a'
    y: u8 = x
    if x != 97u8 || y != b'a' { return -1 }
    if b'\\xFF' != 255u8 || b'\\x00' != 0u8 || b'\\n' != 10u8 || b'\\'' != 39u8 { return -2 }
    if classify(b'a') != 1 || classify(b'm') != 2 || classify(b'z') != 3 { return -3 }
    if classify(b'\\xFF') != 4 || classify(b'#') != 0 { return -3 }
    if CT_BYTE != 113u8 { return -4 }
    bytes := [b'h', b'i']
    if bytes[0] != 104u8 || bytes[1] != 105u8 { return -5 }
    if byteOf('a') != 97 || byteOf('\\u{e9}') != 233 || byteOf('€') != -1 { return -6 }
    if '€'.to(u8, .wrap) != 0xACu8 { return -7 }
    if 'a'.to(i64) != 97 { return -8 }
    return 0
}
";

/// `b'a'` is a `u8` whatever its context (`\xNN` is any byte, and it matches in patterns); a `char` becomes a byte only
/// checked (`.to(u8, .try)`, `U+0000..=U+00FF`) or truncated on request (`.to(u8, .wrap)`), never silently.
/// Of two members that both fit, the one whose parameters are less generic wins: a type's own member beats a blanket
/// `extend $T` one instead of being an ambiguity.
#[test]
fn a_types_own_member_beats_a_blanket_extension() {
    let program = "
Tagged :: trait { tag :: fn(in self) -> i64 }
extend $T: Tagged where T.Info.kind == .record {
    tag :: fn(in self) -> i64 = 1
}
Plain :: struct { y: i64 }
Custom :: struct { x: i64 }
extend Custom: Tagged {
    tag :: fn(in self) -> i64 = 2
}
main :: fn() -> i64 {
    if Plain.{ y = 0 }.tag() != 1 { return 1 }
    if Custom.{ x = 0 }.tag() != 2 { return 2 }
    return 0
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
}

/// Structs, tuples and enums compare part by part with no `eq` written; a type's own `eq` wins; integers, floats, `bool`
/// and `()` conform to `PartialEq` in the library (a float is not `Eq`).
#[test]
fn structural_equality_comes_from_the_library_through_type_info() {
    let program = "
Shape :: enum { circle(i64), rect(i64, i64), point }
Pt :: struct { x: i64, y: i64 }
Wrap :: struct { s: Shape, p: Pt, o: ?i64, flag: bool }
Custom :: struct { x: i64, junk: i64 }
extend Custom: PartialEq { eq :: fn(in self, other: in Self) -> bool = self.x == other.x }

same :: fn(a: $T, b: T) -> bool where PartialEq(T) = a == b

main :: fn() -> i64 {
    if !(Shape.rect(1, 2) == Shape.rect(1, 2)) { return 1 }
    if Shape.rect(1, 2) == Shape.rect(1, 3) { return 2 }
    if Shape.point == Shape.circle(1) { return 3 }
    w1 := Wrap.{ s = .rect(1, 2), p = Pt.{ x = 1, y = 2 }, o = .some(5), flag = true }
    w2 := Wrap.{ s = .rect(1, 2), p = Pt.{ x = 1, y = 2 }, o = .some(5), flag = true }
    w3 := Wrap.{ s = .rect(1, 2), p = Pt.{ x = 1, y = 2 }, o = .none, flag = true }
    if !(w1 == w2) { return 4 }
    if w1 == w3 { return 5 }
    if !(Custom.{ x = 1, junk = 1 } == Custom.{ x = 1, junk = 9 }) { return 6 }
    if !same(7i64, 7i64) || same(7i64, 8i64) { return 7 }
    if !same(1.5, 1.5) || same(1.5, 2.5) { return 8 }
    nan := 0.0 / 0.0
    if same(nan, nan) { return 9 }
    if !same(true, true) || same(true, false) { return 10 }
    t1: (i64, i64, i64) = (1, 2, 3)
    t2: (i64, i64, i64) = (1, 2, 3)
    t3: (i64, i64, i64) = (1, 2, 4)
    if !same(t1, t2) || same(t1, t3) { return 11 }
    return 0
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
}

/// `T.Info` says where an enum keeps its tag and payload, and a variant gives its case path and a tuple its elements by
/// a position known at compile time.
#[test]
fn type_info_describes_enum_layouts_and_hands_out_case_paths() {
    let program = "
Shape :: enum { circle(i64), rect(i64, i64), point }

describe :: fn() -> i64 {
    n: i64 = 0
    #match Shape.Info.detail {
        .some(d) => {
            #match d.* {
                .variants(vi) => {
                    #for v in vi.variants {
                        #if v.isUnit { n += 1 }
                        n += v.index.to(i64) * 10
                    }
                    #if vi.layout == .tagged { n += 1000 }
                }
                _ => {}
            }
        }
        .none => {}
    }
    return n
}

pick :: fn(a: in Shape) -> i64 {
    #match Shape.Info.detail {
        .some(d) => {
            #match d.* {
                .variants(vi) => {
                    #for v in vi.variants {
                        if #insert(v.casePath(Shape)).extract(a) is .some(p) { return v.index.to(i64) + 100 }
                    }
                }
                _ => {}
            }
        }
        .none => {}
    }
    return -1
}

tsum :: fn(a: in (i64, i64)) -> i64 {
    n: i64 = 0
    #match (i64, i64).Info.detail {
        .some(d) => {
            #match d.* {
                .record(r) => { #for m in r.members { n += a.#insert(m.index) } }
                _ => {}
            }
        }
        .none => {}
    }
    return n
}

main :: fn() -> i64 {
    if describe() != 1031 { return 1 }
    if pick(.rect(1, 2)) != 101 || pick(.point) != 102 { return 2 }
    if tsum((3, 4)) != 7 { return 3 }
    return 0
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
}

/// A `#run` inside a generic function reads the function's `$` parameters and is computed once per instance; it still
/// can't read a run-time parameter.
#[test]
fn a_run_reads_the_dollar_parameters_of_its_function_once_per_instance() {
    let program = "
Pt :: struct { x: i64, y: i64, z: bool }
size :: fn($T: type) -> usize {
    return #run T.Info.size
}
main :: fn() -> i64 {
    if size(i64) != 8 { return 1 }
    if size(Pt) != 24 { return 2 }
    if size(u8) != 1 { return 3 }
    return 0
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
    let err = lowered("f :: fn($T: type, n: usize) -> usize {\n    return #run n\n}\nmain :: fn() -> usize = f(u8, 3)\n").unwrap_err();
    assert!(err.contains("E307") || err.contains("only exists at run time"), "{err}");
}

/// `#run { }` gives a single expression's value, or what `return` says (as a `fn` body does); a bare operator expression
/// computes (its wait for an operator's header is not dropped); it reads a scalar constant of the function around it.
#[test]
fn a_run_takes_a_block_operators_and_local_constants() {
    let program = "
twice :: fn(n: i64) -> i64 = n * 2
K :: #run {
    a: i64 = 3
    return a + 4
}
ONE :: #run { 3i64 + 4 }
RET :: #run { return 5i64 }
total :: #run {
    s: i64 = 0
    for i in 0i64..10i64 { s += i }
    return s
}
plain :: fn() -> i64 {
    return #run 3i64 + 4
}
sized :: fn($T: type) -> usize {
    extra :: 3usize
    return #run {
        n: usize = T.Info.size
        return n + extra
    }
}
main :: fn() -> i64 {
    k :: 21
    if K != 7 || total != 45 || ONE != 7 || RET != 5 { return 1 }
    if plain() != 7 { return 2 }
    if sized(i64) != 11 || sized(u8) != 4 { return 3 }
    if #run twice(k) != 42 { return 4 }
    return 0
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
}

/// In a `#run`, which executes on the VM, a `type` is a value: compared, passed to functions and kept in arrays.
#[test]
fn types_are_values_inside_a_run() {
    let program = "
same :: fn(a: type, b: type) -> bool {
    return a == b
}
both :: fn(T: type) -> bool {
    return same(T, T) && !same(T, u8)
}
countI64 :: fn() -> i64 {
    ts: FixedArray(type, 3) = [i64, u8, i64]
    n: i64 = 0
    for t in ts {
        if same(t, i64) {
            n += 1
        }
    }
    return n
}
A :: #run both(i64)
B :: #run countI64()
main :: fn() -> i64 {
    if !A || B != 2 { return 1 }
    return 0
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
}

/// `.Info` of a type that is only a value while a `#run` executes is looked up as it runs, members and payloads too.
#[test]
fn a_run_reads_the_info_of_type_values() {
    let program = "
Pt :: struct { x: i64, y: u8, z: u32 }
Shape :: enum { circle(i64), rect(i64, i64), point }

memberBytes :: fn(T: type) -> usize {
    n: usize = 0
    match T.Info.detail {
        .some(d) => {
            match unsafe { d.* } {
                .record(r) => {
                    for m in r.members {
                        n += unsafe { m.type.* }.size
                    }
                }
                .variants(vi) => {
                    for v in vi.variants {
                        for p in v.payload {
                            n += unsafe { p.* }.size
                        }
                    }
                }
                _ => {}
            }
        }
        .none => {}
    }
    return n
}
total :: fn() -> usize {
    ts: FixedArray(type, 2) = [Pt, Shape]
    n: usize = 0
    for t in ts {
        n = n * 1000 + memberBytes(t) * 10 + t.Info.name.len()
    }
    return n
}
K :: #run total()
main :: fn() -> i64 {
    if K != 132 * 1000 + 245 { return 1 }
    return 0
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
}

/// Match arms may be separated by a line end instead of a comma; both forms mean the same.
#[test]
fn match_arms_on_their_own_lines_need_no_commas() {
    let program = "
f :: fn(a: ?i64, b: ?i64) -> bool {
    return match (a, b) {
        (.some(l), .some(r)) => l == r
        (.none, .none) => true
        _ => false
    }
}
g :: fn(a: ?i64, b: ?i64) -> bool {
    return match (a, b) {
        (.some(l), .some(r)) => l == r,
        (.none, .none) => true,
        _ => false,
    }
}
main :: fn() -> i64 {
    if f(.some(1), .some(1)) && g(.none, .none) && !f(.some(1), .none) { return 0 }
    return 1
}
";
    assert_eq!(run(program, &[]).unwrap(), Value::Int(0));
}

#[test]
fn byte_literals_are_u8_and_a_char_becomes_a_byte_only_checked() {
    assert_eq!(run(BYTE_PROGRAM, &[]).unwrap(), Value::Int(0));
    // not a context-typed literal: it never becomes an `i32`
    let err = lowered("main :: fn() -> i32 {\n    x: i32 = b'a'\n    return x\n}\n").unwrap_err();
    assert!(err.contains("expected i32, found u8"), "{err}");
    // a byte is ASCII or a `\xNN` escape
    let err = lowered("main :: fn() -> u8 = b'é'\n").unwrap_err();
    assert!(err.contains("byte literal") && err.contains("E342"), "{err}");
    // a lossy `.to` is refused: the narrow target needs `.try` or `.wrap`
    let err = lowered("main :: fn() -> u8 = '€'.to(u8)\n").unwrap_err();
    assert!(err.contains("no `.to`"), "{err}");
}

#[test]
fn char_unicode_scalar_niche_patterns_methods_and_comptime_run() {
    let src = "
use std.core.convert.{ From }
use std.core.fmt.{ Format }
use std.core.mem.{ sizeOf, alignOf }

SEP :: ','

ctClassify :: fn($c: char) -> i64 {
    return #match c {
        'a'..='z' => 10i64,
        '0'..='9' => 20i64,
        '\\u{1F600}' => 30i64,
        _ => 40i64,
    }
}

classify :: fn(c: char) -> i64 {
    return match c {
        '0'..='9' => 1,
        'a'..='z' => 2,
        'A'..'G' => 3,
        '\\n' | '\\t' => 4,
        '\\u{1F600}' => 5,
        _ => 6,
    }
}

evalChars :: fn() -> i64 {
    // 1. Default `char` type, escapes, Unicode scalars, top-level const, array & branch settling
    a := 'a'
    nl := '\\n'
    smile := '\\u{1F600}'
    lambda := 'λ'
    kanji := '日'
    if a.toU32() != 97u32 { return -1 }
    if nl.toU32() != 10u32 { return -2 }
    if smile.toU32() != 0x1F600u32 { return -3 }
    if SEP != ',' { return -4 }

    // 2. Niche layout: `char` is 4 bytes and `Option(char)` is ALSO 4 bytes (niche via `u32 within 0..=0x10FFFF`)!
    if sizeOf(char) != 4usize || alignOf(char) != 4usize { return -5 }
    if sizeOf(Option(char)) != 4usize || alignOf(Option(char)) != 4usize { return -6 }

    // 3. Comparisons, ordering, and `From(char)` for `u32`
    if !('a' < 'b' && 'a' <= 'a' && 'z' > 'a' && 'z' >= 'z' && 'a' == 'a' && 'a' != 'b') { return -7 }
    if u32.from(smile) != 0x1F600u32 { return -8 }

    // 4. `fromU32` validation (ASCII, max scalar, rejects UTF-16 surrogates & > 0x10FFFF)
    okAscii := char.fromU32(65u32)
    okMax := char.fromU32(0x10FFFFu32)
    badSurLo := char.fromU32(0xD800u32)
    badSurHi := char.fromU32(0xDFFFu32)
    badOver := char.fromU32(0x110000u32)
    if !(okAscii is .some('A')) { return -9 }
    if !(okMax is .some(m) && m.toU32() == 0x10FFFFu32) { return -10 }
    if !(badSurLo is .none && badSurHi is .none && badOver is .none) { return -11 }

    // 5. Helper predicates, ASCII case conversion, and UTF-8 byte lengths
    if !('5'.isAsciiDigit() && 'a'.isAsciiAlphabetic() && 'Z'.isAsciiUppercase() && ' '.isAsciiWhitespace()) { return -12 }
    if smile.isAscii() || '5'.isAsciiAlphabetic() { return -13 }
    if 'g'.toAsciiUppercase() != 'G' || 'M'.toAsciiLowercase() != 'm' || smile.toAsciiUppercase() != smile { return -14 }
    if a.lenUtf8() != 1usize || lambda.lenUtf8() != 2usize || kanji.lenUtf8() != 3usize || smile.lenUtf8() != 4usize { return -15 }
    if '\\u{7F}'.lenUtf8() != 1usize || '\\u{80}'.lenUtf8() != 2usize || '\\u{7FF}'.lenUtf8() != 2usize { return -23 }
    if '\\u{800}'.lenUtf8() != 3usize || '\\u{FFFF}'.lenUtf8() != 3usize || '\\u{10000}'.lenUtf8() != 4usize || '\\u{10FFFF}'.lenUtf8() != 4usize { return -24 }

    // 6. ASCII char literals fit `u8` (including `std.core.fmt.Format`'s `$fill: u8 = ' '`)
    spaceByte: u8 = ' '
    if spaceByte != 32u8 { return -16 }
    fmt := Format.{}
    if fmt.width is .some(_) { return -17 }

    // 7. Runtime `match` (single, or-pattern, inclusive & exclusive char ranges) + `is`
    if classify('7') != 1 || classify('m') != 2 || classify('F') != 3 || classify('G') != 6 { return -18 }
    if classify('\\t') != 4 || classify(smile) != 5 || classify('!') != 6 { return -19 }
    if !('5' is '0'..='9') || ('a' is '0'..='9') { return -20 }

    // 8. Soft array & branch settling to `char`
    arr := ['x', 'y', 'z']
    picked := if a < 'z' { arr[1] } else { arr[2] }
    if picked != 'y' { return -21 }

    // 9. Compile-time `#match` on `char` (single + range patterns)
    ctSum := ctClassify('k') + ctClassify('4') + ctClassify('\\u{1F600}') + ctClassify('!')
    if ctSum != 100 { return -22 }

    return ctSum + a.toU32().to(i64) // 197
}

CT_CHARS :: evalChars()

main :: fn() -> i64 {
    if CT_CHARS != 197 { return 1 }
    if evalChars() != 197 { return 2 }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));

    // Non-ASCII character literal must be rejected when assigned to `u8`.
    let bad = "main :: fn() { b: u8 = '\\u{1F600}' }";
    let err = lowered(bad).unwrap_err();
    assert!(
        err.contains("only ASCII characters") || err.contains("doesn't fit") || err.contains("u8"),
        "expected ASCII range error for non-ASCII char in u8, got:\n{err}"
    );
}

#[test]
fn core_mem_and_slice_bulk_ops_run_at_runtime_and_comptime() {
    let src = "
mem :: use std.core.mem
use std.core.algo
use std.core.ptr.{ Ptr }

Empty :: struct {}

evalMemAndSlice :: fn() -> i64 {
    // 1. ZST and count == 0 with dangling pointers are safe no-ops (via module-qualified `mem.*` calls!)
    unsafe {
        mem.copy(Ptr(Empty).dangling(), Ptr(Empty).dangling(), 10)
        mem.copyNonOverlapping(Ptr(i64).dangling(), Ptr(i64).dangling(), 0)
        mem.writeBytes(Ptr(i64).dangling(), 0xAAu8, 0)
        mem.zeroBytes(Ptr(Empty).dangling(), 5)
    }

    // 2. `mem.copyNonOverlapping`, `mem.writeBytes`, `mem.zeroBytes`
    srcArr: [4]i64 = [10, 20, 30, 40]
    dstArr: [4]i64 = [0, 0, 0, 0]
    srcSl: Slice(i64) = srcArr
    dstSl: Slice(i64) = dstArr
    unsafe {
        mem.copyNonOverlapping(dstSl.asPtr(), srcSl.asPtr(), 4)
    }
    if dstSl[0] != 10 || dstSl[1] != 20 || dstSl[2] != 30 || dstSl[3] != 40 { return -1 }

    bytesArr: [4]u8 = [1, 2, 3, 4]
    bytesSl: Slice(u8) = bytesArr
    unsafe {
        mem.writeBytes(bytesSl.asPtr(), 7u8, 4)
    }
    if bytesSl[0] != 7u8 || bytesSl[3] != 7u8 { return -2 }
    unsafe {
        mem.zeroBytes(bytesSl.asPtr(), 2)
    }
    if bytesSl[0] != 0u8 || bytesSl[1] != 0u8 || bytesSl[2] != 7u8 || bytesSl[3] != 7u8 { return -3 }

    // 3. `Slice.copyWithin` (overlapping forward & backward)
    bufArr: [6]i64 = [1, 2, 3, 4, 5, 6]
    buf: Slice(i64) = bufArr
    buf.copyWithin(0, 4, 2) // [1, 2, 1, 2, 3, 4]
    if buf[0] != 1 || buf[1] != 2 || buf[2] != 1 || buf[3] != 2 || buf[4] != 3 || buf[5] != 4 { return -4 }
    buf.copyWithin(2, 6, 0) // [1, 2, 3, 4, 3, 4]
    if buf[0] != 1 || buf[1] != 2 || buf[2] != 3 || buf[3] != 4 || buf[4] != 3 || buf[5] != 4 { return -5 }

    buf.copyWithin(0, 4, 1) // [1, 1, 2, 3, 4, 4]
    if buf[0] != 1 || buf[1] != 1 || buf[2] != 2 || buf[3] != 3 || buf[4] != 4 || buf[5] != 4 { return -6 }

    // 4. `Slice.swap`, `Slice.reverse`, `Slice.rotateLeft`, `Slice.rotateRight`, `Slice.splitAt`
    sArr: [5]i64 = [1, 2, 3, 4, 5]
    s: Slice(i64) = sArr
    s.swap(0, 4) // [5, 2, 3, 4, 1]
    if s[0] != 5 || s[4] != 1 { return -7 }
    s.swap(0, 4) // [1, 2, 3, 4, 5]
    s.reverse()  // [5, 4, 3, 2, 1]
    if s[0] != 5 || s[1] != 4 || s[2] != 3 || s[3] != 2 || s[4] != 1 { return -8 }
    s.reverse()  // [1, 2, 3, 4, 5]
    s.rotate(left = 2) // [3, 4, 5, 1, 2]
    if s[0] != 3 || s[1] != 4 || s[2] != 5 || s[3] != 1 || s[4] != 2 { return -9 }
    s.rotate(right = 2) // [1, 2, 3, 4, 5]
    if s[0] != 1 || s[1] != 2 || s[2] != 3 || s[3] != 4 || s[4] != 5 { return -10 }

    parts := s.splitAt(2)
    if parts.0.len() != 2 || parts.1.len() != 3 || parts.0[1] != 2 || parts.1[0] != 3 { return -11 }

    // 5. `Slice.fill` delegating to `mem.writeBytes` for `u8`, `i8`, `bool`
    fBytesArr: [3]i8 = [0, 0, 0]
    fBytes: Slice(i8) = fBytesArr
    fBytes.fill(-5i8)
    if fBytes[0] != -5i8 || fBytes[2] != -5i8 { return -12 }

    // 6. `Ptr` equality/ordering + `sub`, `byteAdd`, `byteSub`, `readUnaligned`, `writeUnaligned`
    p0 := s.asPtr()
    p2 := unsafe { p0.add(2) }
    if !(p0 == p0 && p0 != p2 && p0 < p2 && p2 > p0) { return -13 }
    if unsafe { p2.sub(2) != p0 } { return -14 }
    if unsafe { p0.byteAdd(16).byteSub(16) != p0 } { return -15 }
    unalignedArr: [8]u8 = [0, 0, 0, 0, 0, 0, 0, 0]
    unalignedSl: Slice(u8) = unalignedArr
    unsafe {
        uPtr := unalignedSl.asPtr().byteAdd(1).cast(u32)
        uPtr.writeUnaligned(0x12345678u32)
        if uPtr.readUnaligned() != 0x12345678u32 { return -16 }
    }

    // 7. SIMD byte ops: `eqBytes`, `cmpBytes`, `findByte`, `rfindByte`, `countByte` + `str` ordering
    longA := \"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ!\" // 63 bytes (crosses 16/32B SIMD + tail)
    longB := \"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ!\"
    longC := \"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ?\"
    if !mem.eqBytes(longA.asBytes(), longB.asBytes()) || mem.eqBytes(longA.asBytes(), longC.asBytes()) { return -17 }
    if !(mem.cmpBytes(longA.asBytes(), longB.asBytes()) is .equal) { return -18 }
    if !(mem.cmpBytes(longA.asBytes(), longC.asBytes()) is .less) { return -19 }
    if !(mem.cmpBytes(longC.asBytes(), longA.asBytes()) is .greater) { return -20 }
    if !(\"abc\" < \"abd\" && \"ab\" < \"abc\" && \"abd\" > \"abc\" && \"abc\" <= \"abc\") { return -21 }

    // `findByte`, `rfindByte`, `countByte` across short (<16B) and long (>32B) inputs
    rep := \"ab_cd_ef_gh_ij_kl_mn_op_qr_st_uv_wx_yz_01_23_45_67_89_ab\" // 56 bytes
    if !(mem.findByte(rep.asBytes(), 'a') is .some(0)) { return -22 }
    if !(mem.rfindByte(rep.asBytes(), 'a') is .some(54)) { return -23 }
    if !(mem.findByte(rep.asBytes(), 'z') is .some(37)) { return -24 }
    if !(mem.rfindByte(rep.asBytes(), 'z') is .some(37)) { return -25 }
    if !(mem.findByte(rep.asBytes(), '~') is .none && mem.rfindByte(rep.asBytes(), '~') is .none) { return -26 }
    if mem.countByte(rep.asBytes(), '_') != 18usize || mem.countByte(rep.asBytes(), 'a') != 2usize { return -27 }
    if !(\"hello\".findByte('l') is .some(2) && \"hello\".rfindByte('l') is .some(3)) { return -28 }
    if \"banana\".countByte('a') != 3usize || \"\".countByte('a') != 0usize { return -29 }

    // Short 2..15B big-endian word `cmpBytes` + borrow-free SWAR `findByte`/`rfindByte` (incl. `a` followed by `` ` `` = `a ^ 1`!)
    if !(mem.cmpBytes(\"abcdefghij\".asBytes(), \"abcdefghik\".asBytes()) is .less) { return -30 }
    if !(mem.cmpBytes(\"abcdefghik\".asBytes(), \"abcdefghij\".asBytes()) is .greater) { return -31 }
    if !(mem.cmpBytes(\"abcd\".asBytes(), \"abce\".asBytes()) is .less && mem.cmpBytes(\"ab\".asBytes(), \"ac\".asBytes()) is .less) { return -32 }
    if !(\"a`xxxxxxxx\".findByte('a') is .some(0) && \"a`xxxxxxxx\".rfindByte('a') is .some(0)) { return -33 }
    if !(\"a`xx\".findByte('a') is .some(0) && \"a`xx\".rfindByte('a') is .some(0)) { return -34 }
    if !(\"0123456789abcd\".rfindByte('c') is .some(12) && \"0123456789abcd\".findByte('c') is .some(12)) { return -35 }

    // 140-byte inputs to exercise the 2x-unrolled scalable `Simd(u8)` loop even on 64B (vscale=4) vectors!
    bigA := \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaXa\" // 140 bytes ('X' at 138)
    bigB := \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaYa\" // 140 bytes ('Y' at 138)
    if !mem.eqBytes(bigA.asBytes(), bigA.asBytes()) || mem.eqBytes(bigA.asBytes(), bigB.asBytes()) { return -36 }
    if !(mem.cmpBytes(bigA.asBytes(), bigB.asBytes()) is .less && mem.cmpBytes(bigB.asBytes(), bigA.asBytes()) is .greater) { return -37 }
    if !(mem.findByte(bigA.asBytes(), 'X') is .some(138) && mem.rfindByte(bigA.asBytes(), 'X') is .some(138)) { return -38 }
    if mem.countByte(bigA.asBytes(), 'a') != 139usize || mem.countByte(bigA.asBytes(), 'X') != 1usize { return -39 }

    return s[0] + s[1] + s[2] + s[3] + s[4] + buf[3] + dstSl[3] // 15 + 3 + 40 = 58
}

CT_MEM :: evalMemAndSlice()

main :: fn() -> i64 {
    if CT_MEM != 58 { return CT_MEM }
    rt := evalMemAndSlice()
    if rt != 58 { return 1000 + rt }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_mem_part3_and_str_utf8_run_at_runtime_and_comptime() {
    let src = "
mem :: use std.core.mem

Pair :: struct { a: i64, b: u32 }
Empty :: struct {}

evalPart3AndStr :: fn() -> i64 {
    // 1. `mem.swap`, `mem.replace`, `mem.zeroed`, `mem.transmute`
    x := 11i64
    y := 22i64
    mem.swap(inout x, inout y)
    if x != 22 || y != 11 { return -1 }

    p1: Pair = .{ a = 1, b = 2 }
    p2: Pair = .{ a = 3, b = 4 }
    mem.swap(inout p1, inout p2)
    if p1.a != 3 || p1.b != 4 || p2.a != 1 || p2.b != 2 { return -2 }

    e1: Empty = .{}
    e2: Empty = .{}
    mem.swap(inout e1, inout e2)

    old := mem.replace(inout x, 99)
    if old != 22 || x != 99 { return -3 }

    zp := unsafe { mem.zeroed(Pair) }
    if zp.a != 0 || zp.b != 0u32 { return -4 }

    bits := unsafe { mem.transmute(1.0f32, u32) }
    if bits != 0x3F80_0000u32 { return -5 }
    back := unsafe { mem.transmute(bits, f32) }
    if back != 1.0f32 { return -6 }

    // 2. `mem.findByte2` & `mem.findByte3` across scalar, SWAR 4B/8B, u8x16, and 140B SIMD
    if !(mem.findByte2(\"ab\".asBytes(), 'x', 'b') is .some(1)) { return -7 }
    if !(mem.findByte2(\"hello\".asBytes(), 'o', 'l') is .some(2)) { return -8 }
    if !(mem.findByte2(\"0123456789\".asBytes(), '9', '7') is .some(7)) { return -9 }
    if !(mem.findByte2(\"0123456789abcdef0123456789abcdefZ\".asBytes(), '!', 'Z') is .some(32)) { return -10 }
    if !(mem.findByte3(\"abcd\".asBytes(), 'z', 'd', 'b') is .some(1)) { return -11 }
    if !(mem.findByte3(\"0123456789\".asBytes(), 'x', 'y', '8') is .some(8)) { return -12 }
    big := \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaX\\n\" // 140 bytes
    if !(mem.findByte2(big.asBytes(), '\\r', '\\n') is .some(139)) { return -13 }
    if !(mem.findByte3(big.asBytes(), '\\r', 'X', '\\n') is .some(138)) { return -14 }
    if !(mem.findByte2(big.asBytes(), 'Q', 'W') is .none && mem.findByte3(big.asBytes(), 'Q', 'W', 'E') is .none) { return -15 }

    // 3. `mem.findBytes` & `mem.rfindBytes` (empty, 1B, 2B overlapping, false-prefix SIMD candidates, 140B+)
    if !(mem.findBytes(\"abc\".asBytes(), \"\".asBytes()) is .some(0)) { return -16 }
    if !(mem.rfindBytes(\"abc\".asBytes(), \"\".asBytes()) is .some(3)) { return -17 }
    if !(mem.findBytes(\"ab\".asBytes(), \"abc\".asBytes()) is .none && mem.rfindBytes(\"ab\".asBytes(), \"abc\".asBytes()) is .none) { return -18 }
    if !(mem.findBytes(\"aaaa\".asBytes(), \"aa\".asBytes()) is .some(0) && mem.rfindBytes(\"aaaa\".asBytes(), \"aa\".asBytes()) is .some(2)) { return -19 }
    hay := \"aX_aY_aZ_aaaa_needle_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef_nXXXXe_needle_end\"
    if !(hay.find(\"needle\") is .some(14)) { return -20 }
    if !(hay.rfind(\"needle\") is .some(125)) { return -21 }
    if !(hay.find(\"missing\") is .none && hay.rfind(\"missing\") is .none) { return -22 }

    // 4. `str.fromUtf8` / `str.isValidUtf8` / `str.isAscii` (valid 1/2/3/4-byte + RFC 3629 rejections)
    // Valid: 'a' (0x61), 'é' (0xC3 0xA9), '☃' (0xE2 0x98 0x83), '🚀' (0xF0 0x9F 0x9A 0x80) = 10 bytes
    validUtf8Arr: [10]u8 = [0x61, 0xC3, 0xA9, 0xE2, 0x98, 0x83, 0xF0, 0x9F, 0x9A, 0x80]
    validUtf8Sl: Slice(u8) = validUtf8Arr
    utf8Str := match str.fromUtf8(validUtf8Sl) {
        .ok(v) => v,
        .err(_) => return -23,
    }
    if utf8Str.len() != 10 || utf8Str.isAscii() { return -24 }
    if !big.isAscii() || !str.isValidUtf8(big.asBytes()) { return -25 }

    // Overlong 2-byte (0xC0 0xAF) -> validUpTo=0, errorLen=.some(1)
    overlongArr: [2]u8 = [0xC0, 0xAF]
    overlongSl: Slice(u8) = overlongArr
    if !(str.fromUtf8(overlongSl) is .err(e) && e.validUpTo == 0 && e.errorLen is .some(1)) { return -26 }

    // UTF-16 surrogate U+D800 (0xED 0xA0 0x80) -> validUpTo=0, errorLen=.some(1)
    surrogateArr: [3]u8 = [0xED, 0xA0, 0x80]
    surrogateSl: Slice(u8) = surrogateArr
    if !(str.fromUtf8(surrogateSl) is .err(e) && e.validUpTo == 0 && e.errorLen is .some(1)) { return -27 }

    // Out-of-range > U+10FFFF (0xF4 0x90 0x80 0x80) -> validUpTo=0, errorLen=.some(1)
    tooHighArr: [4]u8 = [0xF4, 0x90, 0x80, 0x80]
    tooHighSl: Slice(u8) = tooHighArr
    if !(str.fromUtf8(tooHighSl) is .err(e) && e.validUpTo == 0 && e.errorLen is .some(1)) { return -28 }

    // Invalid 3rd byte after valid prefix ('a', 0xE2, 0x98, 'b') -> validUpTo=1, errorLen=.some(2)
    badContArr: [4]u8 = [0x61, 0xE2, 0x98, 0x62]
    badContSl: Slice(u8) = badContArr
    if !(str.fromUtf8(badContSl) is .err(e) && e.validUpTo == 1 && e.errorLen is .some(2)) { return -29 }

    // Truncated 4-byte at EOF ('a', 0xF0, 0x9F) -> validUpTo=1, errorLen=.none
    truncArr: [3]u8 = [0x61, 0xF0, 0x9F]
    truncSl: Slice(u8) = truncArr
    if !(str.fromUtf8(truncSl) is .err(e) && e.validUpTo == 1 && e.errorLen is .none) { return -30 }

    // 5. Char boundaries, `slice`, `get`, `splitAt`
    if !utf8Str.isCharBoundary(0) || !utf8Str.isCharBoundary(1) || utf8Str.isCharBoundary(2) { return -31 }
    if !utf8Str.isCharBoundary(3) || utf8Str.isCharBoundary(4) || !utf8Str.isCharBoundary(6) || !utf8Str.isCharBoundary(10) { return -32 }
    if !(utf8Str.get(1, 2) is .none) { return -33 }
    s0 := match utf8Str.get(0, 3) {
        .some(v) => v,
        .none => return -34,
    }
    if s0.len() != 3 { return -34 }
    parts := utf8Str.splitAt(3)
    if parts.0.len() != 3 || parts.1.len() != 7 { return -35 }

    // 6. `startsWith`, `endsWith`, `stripPrefix`, `stripSuffix`, `contains`, `trim*`
    if !\"dark-lang\".startsWith(\"dark\") || !\"dark-lang\".endsWith(\"lang\") || !\"dark-lang\".contains(\"k-l\") { return -36 }
    sp := match \"dark-lang\".stripPrefix(\"dark-\") {
        .some(v) => v,
        .none => return -37,
    }
    if sp != \"lang\" { return -37 }
    ss := match \"dark-lang\".stripSuffix(\"-lang\") {
        .some(v) => v,
        .none => return -38,
    }
    if ss != \"dark\" { return -38 }
    if !(\"dark-lang\".stripPrefix(\"rust\") is .none) { return -39 }
    if \"  \\t\\nhello world\\r\\n \".trimAscii() != \"hello world\" { return -40 }

    // Unicode whitespace trimming: U+00A0 (0xC2 0xA0) + \"hi\" + U+3000 (0xE3 0x80 0x80)
    wsArr: [7]u8 = [0xC2, 0xA0, 0x68, 0x69, 0xE3, 0x80, 0x80]
    wsSl: Slice(u8) = wsArr
    wsStr := match str.fromUtf8(wsSl) {
        .ok(v) => v,
        .err(_) => return -41,
    }
    if wsStr.trim() != \"hi\" { return -42 }

    // 7. Iterators: `chars()`, `charIndices()`, `lines()`, `split()`, `splitAsciiWhitespace()`
    chIt := utf8Str.chars()
    c0 := chIt.next()
    c1 := chIt.next()
    c2 := chIt.next()
    c3 := chIt.next()
    c4 := chIt.next()
    if !(c0 is .some(v0) && v0.toU32() == 0x61u32) { return -43 }
    if !(c1 is .some(v1) && v1.toU32() == 0xE9u32) { return -44 }
    if !(c2 is .some(v2) && v2.toU32() == 0x2603u32) { return -45 }
    if !(c3 is .some(v3) && v3.toU32() == 0x1F680u32 && c4 is .none) { return -46 }

    idxSum := 0usize
    for pair in utf8Str.charIndices() {
        idxSum = idxSum +% pair.0
    }
    if idxSum != 0usize + 1usize + 3usize + 6usize { return -47 }

    lineCount := 0i64
    for line in \"one\\ntwo\\r\\nthree\\n\".lines() {
        if lineCount == 0 && line != \"one\" { return -48 }
        if lineCount == 1 && line != \"two\" { return -49 }
        if lineCount == 2 && line != \"three\" { return -50 }
        lineCount = lineCount + 1
    }
    if lineCount != 3 { return -51 }
    emptyLineCount := 0i64
    for _ in \"\".lines() {
        emptyLineCount = emptyLineCount + 1
    }
    if emptyLineCount != 0 { return -52 }

    splitCount := 0i64
    for tok in \"core::mem::findBytes\".split(\"::\") {
        if splitCount == 0 && tok != \"core\" { return -53 }
        if splitCount == 1 && tok != \"mem\" { return -54 }
        if splitCount == 2 && tok != \"findBytes\" { return -55 }
        splitCount = splitCount + 1
    }
    if splitCount != 3 { return -56 }

    emptyPatCount := 0i64
    for tok in utf8Str.slice(0, 3).split(\"\") {
        // \"aé\" split on \"\" -> \"\", \"a\", \"é\", \"\"
        if emptyPatCount == 0 && tok != \"\" { return -57 }
        if emptyPatCount == 1 && tok != \"a\" { return -58 }
        if emptyPatCount == 2 && tok.len() != 2 { return -59 }
        if emptyPatCount == 3 && tok != \"\" { return -60 }
        emptyPatCount = emptyPatCount + 1
    }
    if emptyPatCount != 4 { return -61 }

    wsWords := 0i64
    for w in \"  hello\\t\\nworld  \".splitAsciiWhitespace() {
        if wsWords == 0 && w != \"hello\" { return -62 }
        if wsWords == 1 && w != \"world\" { return -63 }
        wsWords = wsWords + 1
    }
    if wsWords != 2 { return -64 }

    return 77
}

CT_PART3 :: evalPart3AndStr()

main :: fn() -> i64 {
    if CT_PART3 != 77 { return CT_PART3 }
    rt := evalPart3AndStr()
    if rt != 77 { return 1000 + rt }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_error_trait_utf8_range_and_dyn_dispatch() {
    let src = "
use std.core.dyn.{ Dyn }
use std.core.fmt.{ Writer }
mem :: use std.core.mem

BufWriter :: struct {
    buf: [128]u8,
    len: usize,
}

extend BufWriter {
    new :: fn() -> Self = .{ buf = unsafe { mem.zeroed([128]u8) }, len = 0 }
    asStr :: fn(in self) -> str {
        sl: Slice(u8) = self.buf
        return unsafe { str.fromBytesUnchecked(sl.sliceUnchecked(0, self.len)) }
    }
    clear :: fn(inout self) { self.len = 0 }
}

extend BufWriter: Writer {
    write :: fn(inout self, bytes: Slice(u8)) {
        sl: Slice(u8) = self.buf
        dst := unsafe { sl.sliceUnchecked(self.len, self.len +% bytes.len()) }
        dst.copyFrom(bytes)
        self.len = self.len +% bytes.len()
    }
}

WrappedError :: struct {
    inner: Utf8Error,
}

extend WrappedError: Error {
    writeError :: fn(in self, w: inout Dyn(Writer)) {
        w.write(\"decode failed\".asBytes())
    }

    source :: fn(in self) -> Option(Dyn(Error)) {
        return .some(self.inner.asDyn(Error))
    }
}

renderDynError :: fn(e: in Dyn(Error), w: inout BufWriter) {
    dw: Dyn(Writer) = w.asDyn(Writer)
    e.writeError(inout dw)
}

evalErrors :: fn() -> i64 {
    w := BufWriter.new()

    // 1. `str: TryFrom(Slice(u8))` via `.to(str, .try)`
    okArr: [4]u8 = [0x64, 0x61, 0x72, 0x6B] // \"dark\"
    okSl: Slice(u8) = okArr
    okStr := match okSl.to(str, .try) {
        .ok(v) => v,
        .err(_) => return -1,
    }
    if okStr != \"dark\" { return -2 }

    // 2. Invalid UTF-8 -> `Utf8Error` via concrete & `Dyn(Error)` dispatch
    badArr: [4]u8 = [0x61, 0xE2, 0x98, 0x62]
    badSl: Slice(u8) = badArr
    utf8Err := match badSl.to(str, .try) {
        .ok(_) => return -3,
        .err(e) => e,
    }
    renderDynError(utf8Err.asDyn(Error), inout w)
    if w.asStr() != \"invalid utf-8 sequence of 2 byte(s) from index 1\" { return -4 }
    if !(utf8Err.source() is .none) { return -5 }

    // 3. Truncated UTF-8 -> `incomplete utf-8 byte sequence from index 1`
    truncArr: [3]u8 = [0x61, 0xF0, 0x9F]
    truncSl: Slice(u8) = truncArr
    truncErr := match str.fromUtf8(truncSl) {
        .ok(_) => return -6,
        .err(e) => e,
    }
    w.clear()
    renderDynError(truncErr.asDyn(Error), inout w)
    if w.asStr() != \"incomplete utf-8 byte sequence from index 1\" { return -7 }

    // 4. `RangeError: Error` via `Dyn(Error)`
    rangeErr := RangeError.{}
    w.clear()
    renderDynError(rangeErr.asDyn(Error), inout w)
    if w.asStr() != \"out of range numeric conversion attempted\" { return -8 }
    if !(rangeErr.source() is .none) { return -9 }

    // 5. Error chaining through `Error.source()` returning `Option(Dyn(Error))`
    wrapped := WrappedError.{ inner = utf8Err }
    w.clear()
    renderDynError(wrapped.asDyn(Error), inout w)
    if w.asStr() != \"decode failed\" { return -10 }

    wd: Dyn(Error) = wrapped.asDyn(Error)
    cause := match wd.source() {
        .some(c) => c,
        .none => return -11,
    }
    w.clear()
    renderDynError(cause, inout w)
    if w.asStr() != \"invalid utf-8 sequence of 2 byte(s) from index 1\" { return -12 }
    if !(cause.source() is .none) { return -13 }

    return 42
}

main :: fn() -> i64 {
    rt := evalErrors()
    if rt != 42 { return 1000 + rt }
    return 0
}
";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_str_simd_utf_codecs_runtime() {
    let src = r#"
use std.core.char.{ char }
mem :: use std.core.mem
use std.core.option.{ Option }
use std.core.result.{ Result }
use std.core.simd
use std.core.slice.{ Slice }
use std.core.str.{ str, Utf8Error }

checkBadUtf8 :: fn(bytes: Slice(u8), expectedPos: usize, expectedLen: Option(usize)) -> bool {
    return match str.fromUtf8(bytes) {
        .ok(_) => false,
        .err(e) => e == Utf8Error.{ validUpTo = expectedPos, errorLen = expectedLen },
    }
}

main :: fn() -> i64 {
    // 1. `u8x16.swizzle`, `subSat`, `ext15/14/13`
    tbl := u8x16.fromArray([10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8, 90u8, 100u8, 110u8, 120u8, 130u8, 140u8, 150u8, 160u8])
    idx := u8x16.fromArray([3u8, 0u8, 15u8, 16u8, 255u8, 1u8, 2u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8])
    sw := tbl.swizzle(idx)
    if sw.get(0) != 40u8 || sw.get(1) != 10u8 || sw.get(2) != 160u8 || sw.get(3) != 0u8 || sw.get(4) != 0u8 { return 1 }
    sat := u8x16.splat(10u8).subSat(u8x16.splat(25u8))
    if sat.reduceMax() != 0u8 { return 2 }
    a := u8x16.iota()
    b := u8x16.splat(100u8)
    if u8x16.ext15(a, b).get(0) != 15u8 || u8x16.ext15(a, b).get(1) != 100u8 { return 3 }
    if u8x16.ext14(a, b).get(0) != 14u8 || u8x16.ext14(a, b).get(2) != 100u8 { return 4 }
    if u8x16.ext13(a, b).get(0) != 13u8 || u8x16.ext13(a, b).get(3) != 100u8 { return 5 }

    // 2. `char.lenUtf16`, `encodeUtf8`, `encodeUtf16`
    cAscii := match char.fromU32(0x41u32) { .some(c) => c, .none => return 60 }
    cRocket := match char.fromU32(0x1F680u32) { .some(c) => c, .none => return 61 }
    if cAscii.lenUtf16() != 1 || cRocket.lenUtf16() != 2 { return 6 }
    eb8: [4]u8 = [0, 0, 0, 0]
    es8: Slice(u8) = eb8
    if cRocket.encodeUtf8(inout es8) != 4 { return 7 }
    if eb8[0] != 0xF0u8 || eb8[1] != 0x9Fu8 || eb8[2] != 0x9Au8 || eb8[3] != 0x80u8 { return 8 }
    eb16: [2]u16 = [0, 0]
    es16: Slice(u16) = eb16
    if cRocket.encodeUtf16(inout es16) != 2 { return 9 }
    if eb16[0] != 0xD83Du16 || eb16[1] != 0xDE80u16 { return 10 }

    // 3. Long ASCII + Multi-byte Keiser-Lemire `fromUtf8`, `isAscii`, `countChars` across 64B boundaries
    asciiLong := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    if !asciiLong.isAscii() || !str.isValidUtf8(asciiLong.asBytes()) || asciiLong.countChars() != 80 { return 11 }

    // Cyrillic (2B), CJK (3B), Mixed 1-4B crossing 16B and 64B boundaries
    cyr := "ПриветмирКириллицабыстраяпроверкаЮникодаПриветмирКириллицабыстрая"
    if cyr.isAscii() || !str.isValidUtf8(cyr.asBytes()) { return 12 }
    if cyr.countChars() != 65 { return 13 }

    cjk := "高速ユニコード検証と変換ベンチマーク漢字仮名交じり文高速ユニコード検証"
    if cjk.isAscii() || !str.isValidUtf8(cjk.asBytes()) { return 14 }
    if cjk.countChars() != 35 { return 15 }

    mixed := "Hello, 世界! Café 🚀 Dark-lang — Привет 🌍 12345 Hello, 世界! Café 🚀 Dark-lang — Привет 🌍"
    if mixed.isAscii() || !str.isValidUtf8(mixed.asBytes()) { return 16 }
    // Verify countChars matches chars() iterator
    iterCnt := 0usize
    for _ in mixed.chars() { iterCnt = iterCnt +% 1 }
    if mixed.countChars() != iterCnt { return 17 }

    // 4. Invalid UTF-8 inside SIMD 64B+ path (overlong, surrogate, >10FFFF, stray cont, truncated at boundary)
    buf: [80]u8 = unsafe { mem.zeroed([80]u8) }
    sl: Slice(u8) = buf
    unsafe { mem.writeBytes(sl.asPtr(), 0x61u8, 80) }
    // a view of `buf` lives only for its call: `buf` is written between the checks
    // Surrogate at offset 66 (in 2nd block)
    buf[66] = 0xEDu8; buf[67] = 0xA0u8; buf[68] = 0x80u8
    if !checkBadUtf8(buf.asSlice(), 66, .some(1)) { return 18 }
    // Overlong 2-byte at offset 66
    buf[66] = 0xC0u8; buf[67] = 0xAFu8; buf[68] = 0x61u8
    if !checkBadUtf8(buf.asSlice(), 66, .some(1)) { return 19 }
    // Overlong 3-byte at offset 66
    buf[66] = 0xE0u8; buf[67] = 0x80u8; buf[68] = 0xAFu8
    if !checkBadUtf8(buf.asSlice(), 66, .some(1)) { return 20 }
    // Overlong 4-byte at offset 66
    buf[66] = 0xF0u8; buf[67] = 0x80u8; buf[68] = 0x80u8; buf[69] = 0xAFu8
    if !checkBadUtf8(buf.asSlice(), 66, .some(1)) { return 21 }
    // > U+10FFFF at offset 66
    buf[66] = 0xF4u8; buf[67] = 0x90u8; buf[68] = 0x80u8; buf[69] = 0x80u8
    if !checkBadUtf8(buf.asSlice(), 66, .some(1)) { return 22 }
    // Stray continuation at offset 66
    buf[66] = 0x80u8; buf[67] = 0x61u8; buf[68] = 0x61u8; buf[69] = 0x61u8
    if !checkBadUtf8(buf.asSlice(), 66, .some(1)) { return 23 }
    // Truncated 3-byte sequence at the very end (offset 78..80)
    buf[66] = 0x61u8; buf[78] = 0xE2u8; buf[79] = 0x82u8
    if !checkBadUtf8(buf.asSlice(), 78, .none) { return 24 }
    // Truncated 2-byte lead at exact 16B boundary (len = 16, byte 15 = 0xC2)
    b16: [16]u8 = unsafe { mem.zeroed([16]u8) }
    s16: Slice(u8) = b16
    unsafe { mem.writeBytes(s16.asPtr(), 0x61u8, 16) }
    b16[15] = 0xC2u8
    if !checkBadUtf8(b16.asSlice(), 15, .none) { return 25 }

    // 5. Bulk UTF-16 & UTF-32 round-trip codecs across ASCII, 2B, 3B, and Mixed 1-4B
    u16Buf: [256]u16 = unsafe { mem.zeroed([256]u16) }
    u32Buf: [256]u32 = unsafe { mem.zeroed([256]u32) }
    rtBuf: [256]u8 = unsafe { mem.zeroed([256]u8) }
    u16Sl: Slice(u16) = u16Buf
    u32Sl: Slice(u32) = u32Buf
    rtSl: Slice(u8) = rtBuf

    // ASCII round-trip
    n16 := asciiLong.encodeUtf16(inout u16Sl)
    if n16 != 80 || !str.isValidUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }) { return 26 }
    r16 := str.decodeUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }, inout rtSl)
    if !(r16 is .ok(80)) || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, 80)) } != asciiLong { return 27 }

    n32 := asciiLong.encodeUtf32(inout u32Sl)
    if n32 != 80 || !str.isValidUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }) { return 28 }
    r32 := str.decodeUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }, inout rtSl)
    if !(r32 is .ok(80)) || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, 80)) } != asciiLong { return 29 }

    // 2B Cyrillic round-trip
    n16 = cyr.encodeUtf16(inout u16Sl)
    if n16 != 65 || !str.isValidUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }) { return 30 }
    r16 = str.decodeUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }, inout rtSl)
    if match r16 { .ok(m) => m != cyr.len() || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, m)) } != cyr, .err(_) => true } { return 31 }

    n32 = cyr.encodeUtf32(inout u32Sl)
    if n32 != 65 || !str.isValidUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }) { return 32 }
    r32 = str.decodeUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }, inout rtSl)
    if match r32 { .ok(m) => m != cyr.len() || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, m)) } != cyr, .err(_) => true } { return 33 }

    // 3B CJK round-trip
    n16 = cjk.encodeUtf16(inout u16Sl)
    if n16 != 35 || !str.isValidUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }) { return 34 }
    r16 = str.decodeUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }, inout rtSl)
    if match r16 { .ok(m) => m != cjk.len() || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, m)) } != cjk, .err(_) => true } { return 35 }

    n32 = cjk.encodeUtf32(inout u32Sl)
    if n32 != 35 || !str.isValidUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }) { return 36 }
    r32 = str.decodeUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }, inout rtSl)
    if match r32 { .ok(m) => m != cjk.len() || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, m)) } != cjk, .err(_) => true } { return 37 }

    // Mixed 1-4B round-trip (with surrogate pairs in UTF-16)
    n16 = mixed.encodeUtf16(inout u16Sl)
    if !str.isValidUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }) { return 38 }
    r16 = str.decodeUtf16(unsafe { u16Sl.sliceUnchecked(0, n16) }, inout rtSl)
    if match r16 { .ok(m) => m != mixed.len() || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, m)) } != mixed, .err(_) => true } { return 39 }

    n32 = mixed.encodeUtf32(inout u32Sl)
    if n32 != iterCnt || !str.isValidUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }) { return 40 }
    r32 = str.decodeUtf32(unsafe { u32Sl.sliceUnchecked(0, n32) }, inout rtSl)
    if match r32 { .ok(m) => m != mixed.len() || unsafe { str.fromBytesUnchecked(rtSl.sliceUnchecked(0, m)) } != mixed, .err(_) => true } { return 41 }

    // 6. Negative UTF-16 & UTF-32 validation/decode errors
    badU16: [4]u16 = [0x0041u16, 0xD800u16, 0x0042u16, 0x0043u16]
    badU16Sl: Slice(u16) = badU16
    if str.isValidUtf16(badU16Sl) { return 42 }
    if match str.decodeUtf16(badU16Sl, inout rtSl) { .ok(_) => true, .err(e) => e != Utf8Error.{ validUpTo = 1, errorLen = .some(1) } } { return 43 }

    truncU16: [2]u16 = [0x0041u16, 0xD83Du16]
    truncU16Sl: Slice(u16) = truncU16
    if str.isValidUtf16(truncU16Sl) { return 44 }
    if match str.decodeUtf16(truncU16Sl, inout rtSl) { .ok(_) => true, .err(e) => e != Utf8Error.{ validUpTo = 1, errorLen = .none } } { return 45 }

    badU32: [4]u32 = [0x41u32, 0xD800u32, 0x42u32, 0x43u32]
    badU32Sl: Slice(u32) = badU32
    if str.isValidUtf32(badU32Sl) { return 46 }
    if match str.decodeUtf32(badU32Sl, inout rtSl) { .ok(_) => true, .err(e) => e != Utf8Error.{ validUpTo = 1, errorLen = .some(1) } } { return 47 }

    bigU32: [2]u32 = [0x41u32, 0x110000u32]
    bigU32Sl: Slice(u32) = bigU32
    if str.isValidUtf32(bigU32Sl) { return 48 }
    if match str.decodeUtf32(bigU32Sl, inout rtSl) { .ok(_) => true, .err(e) => e != Utf8Error.{ validUpTo = 1, errorLen = .some(1) } } { return 49 }

    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_mem_part4_align_layout_uninit_slice_and_find_not_byte() {
    let src = r#"
mem :: use std.core.mem
use std.core.mem.{ Align, Layout, sizeOf, alignOf, offsetOf }
use std.core.option.{ Option }
use std.core.slice.{ Slice }

@repr(c)
PairOff :: struct { a: u32, b: u64 }

evalMemPart4 :: fn() -> i64 {
    // 1. `Align`: 1-byte representation + 1-byte `Option(Align)` niche + power-of-two validation
    if sizeOf(Align) != 1 || sizeOf(Option(Align)) != 1 { return -1 }
    a1 := Align.one()
    a8 := Align.of(u64)
    a16 := match Align.fromBytes(16) { .some(a) => a, .none => return -2 }
    if a1.bytes() != 1 || a8.bytes() != 8 || a8.log2() != 3u8 || a16.mask() != 15 { return -3 }
    if !(Align.fromBytes(0) is .none) || !(Align.fromBytes(3) is .none) || !(Align.fromBytes(12) is .none) { return -4 }
    if a16.alignUp(18) != 32 || !a16.isAligned(32) || a16.alignDown(31) != 16 { return -40 }
    if alignOf(u64) != 8 || offsetOf(\PairOff.b) != 8 { return -41 }
    if a8.max(a16) != a16 || !(a8 < a16) || !(a16 > a1) { return -5 }

    // 2. Total alignment arithmetic (`alignDown`, `alignUp`, `isAligned`, `paddingFor`)
    if mem.alignDown(19, a8) != 16 || mem.alignDown(16, a8) != 16 { return -6 }
    if !(mem.alignUp(13, a8) is .some(16)) || !(mem.alignUp(16, a8) is .some(16)) { return -7 }
    if !(mem.alignUp(usize.MAX, a8) is .none) { return -8 }
    if mem.alignUpUnchecked(17, a16) != 32 { return -9 }
    if !mem.isAligned(32, a16) || mem.isAligned(33, a16) { return -10 }
    if mem.paddingFor(0, a8) != 0 || mem.paddingFor(1, a8) != 7 || mem.paddingFor(5, a8) != 3 || mem.paddingFor(8, a8) != 0 { return -11 }

    // 3. `Layout`: comptime `of`, `array`, `fromSizeAlign`, `padToAlign`, `extend`, `repeat`
    lU8 := Layout.of(u8)
    lU64 := Layout.of(u64)
    if lU8.size != 1 || lU8.align != a1 || lU64.size != 8 || lU64.align != a8 { return -12 }
    if !(Layout.fromSizeAlignBytes(10, 6) is .none) { return -13 }
    lArr := match Layout.array(u32, 10) { .some(l) => l, .none => return -14 }
    if lArr.size != 40 || lArr.align.bytes() != 4 { return -15 }
    if !(Layout.array(u64, usize.MAX) is .none) { return -16 }

    ext := match lU8.extend(lU64) { .some(pair) => pair, .none => return -17 }
    if ext.1 != 8 || ext.0.size != 16 || ext.0.align != a8 { return -18 }

    unpadded := Layout.fromSizeAlign(9, a8)
    padded := match unpadded.padToAlign() { .some(l) => l, .none => return -19 }
    if padded.size != 16 || padded.align != a8 { return -20 }

    rep := match unpadded.repeat(4) { .some(pair) => pair, .none => return -21 }
    if rep.1 != 16 || rep.0.size != 64 || rep.0.align != a8 { return -22 }

    // 4. Uninitialized stack buffers (`buf: [N]T = _`) + `out []T` primitives (`mem.fill`, `mem.copyInto`)
    rawInts: [16]i64 = _
    filled := mem.fill(out rawInts, 7i64)
    if filled.len() != 16 || filled[0] != 7 || filled[15] != 7 { return -24 }

    rawBytes: [16]u8 = _
    srcBytes: [4]u8 = [10u8, 20u8, 30u8, 40u8]
    srcSl: Slice(u8) = srcBytes
    p1 := mem.copyInto(out rawBytes, srcSl)
    if p1.len() != 4 || p1[0] != 10u8 || p1[3] != 40u8 { return -26 }

    // 5. `fillBytes`, `copyBytes`, and `findNotByte` across short (<8), 8..15, 16..63, and 64+ buffers
    buf80: [80]u8 = unsafe { mem.zeroed([80]u8) }
    sl80: Slice(u8) = buf80
    mem.fillBytes(inout sl80, 0x55u8)
    if !(mem.findNotByte(sl80, 0x55u8) is .none) { return -29 }
    buf80[73] = 0xAAu8
    if !(mem.findNotByte(sl80, 0x55u8) is .some(73)) { return -30 }
    // Test short 10B and 5B slices
    if !(mem.findNotByte(unsafe { sl80.sliceUnchecked(68, 78) }, 0x55u8) is .some(5)) { return -31 }
    if !(mem.findNotByte(unsafe { sl80.sliceUnchecked(71, 76) }, 0x55u8) is .some(2)) { return -32 }

    dst80: [80]u8 = unsafe { mem.zeroed([80]u8) }
    dstSl80: Slice(u8) = dst80
    mem.copyBytes(inout dstSl80, sl80)
    if !mem.eqBytes(dstSl80, sl80) || dst80[73] != 0xAAu8 { return -33 }

    return 42
}

CT_PART4 :: evalMemPart4()

main :: fn() -> i64 {
    if CT_PART4 != 42 { return 1000 + CT_PART4 }
    rt := evalMemPart4()
    if rt != 42 { return 2000 + rt }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn core_mem_part5_typeinfo_predicates_safe_cast_and_security() {
    let src = r#"
mem :: use std.core.mem
use std.core.mem.{ Align, ZeroValid, NoPadding, AllBitPatternsValid, isZst, isCopy, needsDrop, strideOf }
use std.core.option.{ Option }
use std.core.ptr.{ Ptr }
use std.core.slice.{ Slice }
use std.core.str.{ str }
use std.core.char.{ char }

@repr(c)
TightPair :: struct { a: u32, b: u32 }

@repr(c)
PaddedPair :: struct { a: u8, b: u64 }

@repr(open)
OpenByte :: enum: u8 { a = 0, b = 1 }

ClosedByte :: enum: u8 { a = 0, b = 1 }

HasDtor :: struct { id: i64 }
extend HasDtor {
    @drop
    drop :: fn(move self) {}
}

WrapsDtor :: struct { inner: HasDtor, tag: u8 }

EmptyZst :: struct {}

evalMemPart5 :: fn() -> i64 {
    // 1. TypeInfo layout & property predicates
    if !isZst(EmptyZst) || isZst(u8) { return -1 }
    if strideOf(u8) != 1 || strideOf(TightPair) != 8 || strideOf(PaddedPair) != 16 { return -2 }
    if !isCopy(u64) || !isCopy(TightPair) || isCopy(HasDtor) { return -3 }
    if needsDrop(u64) || needsDrop(TightPair) || !needsDrop(HasDtor) || !needsDrop(WrapsDtor) { return -4 }

    // ZeroValid
    if !ZeroValid(u64) || !ZeroValid(f32) || !ZeroValid(bool) || !ZeroValid(char) || !ZeroValid(Align) { return -5 }
    if !ZeroValid(Option(Ptr(i32))) || !ZeroValid(Option(Slice(u8))) || !ZeroValid(Option(NonZero(u64))) { return -6 }
    if ZeroValid(Ptr(u8)) || ZeroValid(Slice(u8)) || ZeroValid(str) || ZeroValid(NonZero(u64)) { return -7 }

    // NoPadding
    if !NoPadding(u32) || !NoPadding(TightPair) || !NoPadding([4]u16) || NoPadding(PaddedPair) { return -8 }

    // AllBitPatternsValid
    if !AllBitPatternsValid(u32) || !AllBitPatternsValid(f32) || !AllBitPatternsValid(TightPair) || !AllBitPatternsValid(OpenByte) { return -9 }
    if AllBitPatternsValid(bool) || AllBitPatternsValid(char) || AllBitPatternsValid(Ptr(u8)) || AllBitPatternsValid(PaddedPair) || AllBitPatternsValid(ClosedByte) { return -10 }

    // 2. Safe zero-copy casting & zeroInit
    if mem.zeroInit(u64) != 0u64 { return -11 }
    if !(mem.zeroInit(Option(Ptr(i32))) is .none) { return -12 }
    if mem.zeroInit(Align).bytes() != 1 { return -13 }
    if mem.bitCast(1.0f32, u32) != 0x3F80_0000u32 { return -14 }
    if mem.bitCast(0x3F80_0000u32, f32) != 1.0f32 { return -15 }

    bytes := mem.toBytes(0x0102u16.toLe())
    if bytes[0] != 0x02u8 || bytes[1] != 0x01u8 { return -16 }
    raw: [4]u8 = [0x02u8, 0x01u8, 0x04u8, 0x03u8]
    rawSl: Slice(u8) = raw
    v16 := match mem.fromBytes(rawSl, u16) { .some(v) => u16.fromLe(v), .none => return -17 }
    if v16 != 0x0102u16 { return -18 }
    if !(mem.fromBytesExact(rawSl, u16) is .none) { return -19 }
    if !(mem.fromBytesExact(rawSl, u32) is .some(_)) { return -20 }

    pairs: [2]TightPair = [TightPair.{ a = 1u32, b = 2u32 }, TightPair.{ a = 3u32, b = 4u32 }]
    pairSl: Slice(TightPair) = pairs
    pBytes := mem.sliceAsBytes(pairSl)
    if pBytes.len() != 16 { return -21 }
    roundtrip := match mem.sliceFromBytes(pBytes, TightPair) { .some(s) => s, .none => return -22 }
    if roundtrip.len() != 2 || roundtrip[0].a != 1u32 || roundtrip[1].b != 4u32 { return -23 }
    // Misaligned or wrong-length byte slice rejected safely
    if !(mem.sliceFromBytes(unsafe { pBytes.sliceUnchecked(1, 9) }, TightPair) is .none) { return -24 }
    if !(mem.sliceFromBytes(unsafe { pBytes.sliceUnchecked(0, 10) }, TightPair) is .none) { return -25 }

    // 3. Systems & security primitives (`drop`, `volatile`, `secureZeroBytes`, `eqBytesConstTime`, `blackBox`, `prefetch`)
    tmp := HasDtor.{ id = 7 }
    mem.drop(move tmp)

    vbuf: [2]u64 = [11u64, 22u64]
    vsl: Slice(u64) = vbuf
    unsafe {
        mem.volatileWrite(vsl.asPtr(), 99u64)
        if mem.volatileRead(vsl.asPtr()) != 99u64 { return -26 }
    }
    mem.prefetchRead(vsl.asPtr())
    mem.prefetchRead(vsl.asPtr(), .none)
    mem.prefetchRead(vsl.asPtr(), .low, .icache)
    mem.prefetchRead(vsl.asPtr(), cacheType = .icache)
    mem.prefetchWrite(vsl.asPtr())
    mem.prefetchWrite(vsl.asPtr(), .moderate)

    secret: [8]u8 = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8]
    secSl: Slice(u8) = secret
    same: [8]u8 = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8]
    diff: [8]u8 = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 9u8]
    if !mem.eqBytesConstTime(secSl, same) || mem.eqBytesConstTime(secSl, diff) { return -27 }
    mem.secureZeroBytes(inout secSl)
    if secret[0] != 0u8 || secret[7] != 0u8 { return -28 }

    if mem.blackBox(123i64) != 123i64 { return -29 }

    return 42
}

CT_PART5 :: evalMemPart5()

main :: fn() -> i64 {
    if CT_PART5 != 42 { return 1000 + CT_PART5 }
    rt := evalMemPart5()
    if rt != 42 { return 2000 + rt }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));

    // Compile-time safety rejections via flat `T.Info.flags.*` `where` clauses
    let bad_bitcast = r#"
mem :: use std.core.mem
main :: fn() -> i64 {
    _ = mem.bitCast(42u8, bool)
    return 0
}
"#;
    assert!(run(bad_bitcast, &[]).is_err(), "bitCast to bool must be rejected at compile time");

    let bad_zeroinit = r#"
mem :: use std.core.mem
use std.core.algo
use std.core.ptr.{ Ptr }
main :: fn() -> i64 {
    _ = mem.zeroInit(Ptr(u8))
    return 0
}
"#;
    assert!(run(bad_zeroinit, &[]).is_err(), "zeroInit(Ptr(u8)) must be rejected at compile time");

    let bad_tobytes = r#"
mem :: use std.core.mem
@repr(c)
Padded :: struct { a: u8, b: u64 }
main :: fn() -> i64 {
    _ = mem.toBytes(Padded.{ a = 1u8, b = 2u64 })
    return 0
}
"#;
    assert!(run(bad_tobytes, &[]).is_err(), "toBytes on padded struct must be rejected at compile time");
}

#[test]
fn flat_type_info_fields_comptime_runtime_and_vm() {
    let src = r#"
use std.core.simd.{ Simd }
use std.core.ptr.{ Ptr }
use std.core.dyn.{ Dyn }

@repr(packed)
PackedPair :: struct { a: u8, b: u8, c: u16 }

@repr(transparent)
TransparentU64 :: struct { v: u64 }

PinnedThing :: struct: ~Move {
    x: i32,
}

Color :: enum { red, green, blue }
RawUnion :: union { a: i32, b: f32 }
Showable :: trait { show :: fn(self) -> i64 }

// Dynamic (non-monomorphized) comptime `(T: type)` function reading flat `T.Info.*` on the DIL VM
dynInspect :: fn(T: type) -> i64 {
    acc: i64 = 0
    if T.Info.flags.sized {
        acc = acc + T.Info.size.to(i64) * 100 + T.Info.align.bytes().to(i64)
    }
    acc = acc + T.Info.bits.to(i64) * 10 + T.Info.lanes.to(i64)
    if T.Info.flags.signed { acc = acc + 10000 }
    if T.Info.flags.scalable { acc = acc + 20000 }
    if T.Info.kind == .float && T.Info.format == .bf16 { acc = acc + 50000 }
    if T.Info.kind == .record && T.Info.flags.isPacked { acc = acc + 100000 }
    if T.Info.kind == .record && T.Info.flags.isTransparent { acc = acc + 200000 }
    if T.Info.flags.pinned { acc = acc + 400000 }
    return acc
}

CT_I32   :: dynInspect(i32)
CT_BF16  :: dynInspect(bf16)
CT_VEC   :: dynInspect(u8x16)
CT_SCAL  :: dynInspect(Simd(f32))
CT_PACK  :: dynInspect(PackedPair)
CT_TRANS :: dynInspect(TransparentU64)
CT_PIN   :: dynInspect(PinnedThing)

checkAll :: fn() -> i64 {
    // 1. Hot primitive & layout fields directly from `T.Info.*`
    if i32.Info.size != 4 || i32.Info.align.bytes() != 4 { return 1 }
    if i32.Info.bits != 32 || i32.Info.lanes != 1 { return 2 }
    if i32.Info.kind != .int || !i32.Info.flags.signed || i32.Info.flags.scalable { return 3 }
    if u8x16.Info.bits != 8 || u8x16.Info.lanes != 16 || u8x16.Info.flags.signed { return 4 }
    if f64.Info.kind != .float || f64.Info.format != .f64 || f64.Info.bits != 64 { return 5 }
    if Simd(f32).Info.kind != .float || !Simd(f32).Info.flags.scalable || Simd(f32).Info.flags.sized { return 6 }
    if Simd(f32).Info.bits != 32 || Simd(f32).Info.lanes != 4 || Simd(f32).Info.format != .f32 { return 7 }
    if boolx8.Info.kind != .mask || boolx8.Info.bits != 1 || boolx8.Info.lanes != 8 { return 8 }

    // 2. Structural kinds, flags, id, and name
    if PackedPair.Info.kind != .record || !PackedPair.Info.flags.isPacked { return 9 }
    if TransparentU64.Info.kind != .record || !TransparentU64.Info.flags.isTransparent { return 10 }
    if !PinnedThing.Info.flags.pinned || PinnedThing.Info.flags.copy { return 11 }
    if Color.Info.kind != .variants || !Color.Info.flags.copy { return 12 }
    if RawUnion.Info.kind != .`union` { return 23 }
    if Dyn(Showable).Info.kind != .dyn { return 24 }
    if Ptr(u8).Info.kind != .pointer || Ptr(u8).Info.flags.zeroValid { return 13 }
    if Ptr.of(i32.Info) == Ptr.of(u32.Info) || Ptr.of(i32.Info) != Ptr.of(i32.Info) { return 14 }
    if i32.Info.name != "i32" || f64.Info.name != "f64" { return 15 }

    // 3. Dynamic VM `fn(T: type)` results
    // i32: size=4*100 + align=4 + bits=32*10 + lanes=1 + signed=10000 = 10725
    if CT_I32 != 10725 { return 16 }
    // bf16: size=2*100 + align=2 + bits=16*10 + lanes=1 + signed=10000 + bf16=50000 = 60363
    if CT_BF16 != 60363 { return 17 }
    // u8x16: size=16*100 + align=16 + bits=8*10 + lanes=16 = 1712
    if CT_VEC != 1712 { return 18 }
    // Simd(f32): !sized + bits=32*10 + lanes=4 + signed=10000 + scalable=20000 = 30324
    if CT_SCAL != 30324 { return 19 }
    // PackedPair (i32 packed): size=4*100 + align=4 + isPacked=100000 = 100404
    if CT_PACK != 100404 { return 20 }
    // TransparentU64: size=8*100 + align=8 + isTransparent=200000 = 200808
    if CT_TRANS != 200808 { return 21 }
    // PinnedThing: size=4*100 + align=4 + pinned=400000 = 400404
    if CT_PIN != 400404 { return 22 }

    return 42
}

CT_CHECK :: checkAll()

main :: fn() -> i64 {
    if CT_CHECK != 42 { return 1000 + CT_CHECK }
    rt := checkAll()
    if rt != 42 { return 2000 + rt }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn runtime_type_info_detail_any_vtable_info_and_comptime_debug_fields() {
    let run_with_std = |src: &str, info_level: dark_lang_frontend::workspace::InfoLevel| -> Result<Value, String> {
        let consumer = StringConsumer::new();
        let mut fe = Frontend::new(consumer.clone());
        fe.session.build.info_level = info_level;
        let std_pkg = fe.add_package("std");
        fe.set_workspace(Workspace::std(std_pkg));
        fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
            .expect("std");
        let app = fe.add_package("app");
        let file = fe.add_file(app, "main.dk", src);
        let imp = fe.key(UnitId::File(file), FileStage::Imported);
        let _ = fe.run(&[imp]);
        let main_id = fe.session.stores.identifiers().intern("main");
        let main = fe.session.sources.get(file).scope.get().expect("scope").get(main_id)[0];
        let program = lower(&mut fe, &[main]).map_err(|e| format!("{e}\n{}", consumer.take()))?;
        let rep = consumer.take();
        if !rep.is_empty() {
            return Err(rep);
        }
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_built(&program.built).map_err(|e| format!("loads: {e}"))?;
        vm.call(&program.roots[0].1, &[])
    };

    let src = r#"
use std.core.reflection.{ TypeInfo, TypeDetail, typeInfo }
use std.core.dyn.{ Dyn }
use std.core.fmt.{ Writer, Format, Display, showFields }
use std.any.{ Any }
use std.context.{ Context }
use std.collections.{ Vec }

@repr(c)
Point :: struct {
    x: i64,
    y: i64,
}

Color :: enum { red, green, blue }

// Self-referential recursive struct: tests cycle-safe static `TypeInfo` emission!
Node :: struct {
    val: i64,
    next: Option(Ptr(Node)),
}

// Type with `@drop` destructor to test `mem.dropFn` + `Any.box` destruction!
DropTracker :: struct {
    counter: Ptr(i64),
    delta: i64,
}

extend DropTracker {
    @drop
    drop :: fn(move self) {
        unsafe {
            self.counter.write(self.counter.read() + self.delta)
        }
    }
}

Greet :: trait {
    code :: fn(self) -> i64
}

extend Point: Greet {
    code :: fn(self) -> i64 = self.x + self.y
}

// Custom Display leaf + Writer sink for testing `std.core.fmt.showFields` end-to-end
Flag :: struct { on: bool }
extend Flag: Display {
    show :: fn(self, w: inout Dyn(Writer), f: Format) {
        if self.on { w.write("ON".asBytes()) } else { w.write("OFF".asBytes()) }
    }
}

Pair :: struct {
    first: Flag,
    second: bool,
}

BufWriter :: struct {
    buf: Vec(u8),
}
extend BufWriter: Writer {
    write :: fn(inout self, bytes: Slice(u8)) {
        for b in bytes {
            self.buf.push(b)
        }
    }
}

// Generic compile-time reflection sum using `#match T.Info.detail`, `#for m in r.members`, and `x.#insert(m.ident())`!
sumStructFields :: fn(x: $T) -> i64 {
    total: i64 = 0
    #match T.Info.detail {
        .some(d) => {
            #match d.* {
                .record(r) => {
                    #for m in r.members {
                        total = total + x.#insert(m.ident())
                    }
                }
                _ => {}
            }
        }
        .none => {}
    }
    return total
}

inspectInfo :: fn(info: in TypeInfo) -> i64 {
    if info.size != 16 || info.align.bytes() != 8 { return 1 }
    if info.kind != .record || !info.flags.copy || info.flags.needsDrop { return 2 }
    if info.name != "Point" { return 3 }
    match info.detail {
        .some(d) => {
            match unsafe { d.read() } {
                .record(r) => {
                    if r.members.len() != 2 { return 4 }
                    if r.members[0].name != "x" || r.members[0].offset != 0 { return 5 }
                    if r.members[1].name != "y" || r.members[1].offset != 8 { return 6 }
                    if unsafe { r.members[0].type.name } != "i64" { return 7 }
                    if r.isUnion || r.isReordered { return 8 }
                }
                _ => return 9,
            }
        }
        .none => return 10,
    }
    return 0
}

main :: fn() -> i64 {
    // 1. Pass `T.Info` by `in TypeInfo` and read hot + cold `TypeDetail` fields at runtime
    rc := inspectInfo(Point.Info)
    if rc != 0 { return rc }
    if Ptr.of(Point.Info) != Ptr.of(typeInfo(Point)) { return 11 }

    // 2. Runtime `TypeDetail` for enums, pointers, slices, arrays, within ranges, recursive structs, and Dyn
    colorInfo := Ptr.of(Color.Info)
    if unsafe { colorInfo.kind } != .variants || unsafe { colorInfo.name } != "Color" { return 12 }
    match unsafe { colorInfo.detail } {
        .some(d) => match unsafe { d.read() } {
            .variants(v) => {
                if v.variants.len() != 3 || v.hasPayload { return 13 }
                if v.variants[1].name != "green" || v.variants[1].value != 1 { return 14 }
            }
            _ => return 15,
        },
        .none => return 16,
    }

    // Recursive `Node` type terminates cleanly without infinite recursion
    nodeInfo := Ptr.of(Node.Info)
    if unsafe { nodeInfo.name } != "Node" || unsafe { nodeInfo.kind } != .record { return 17 }
    match unsafe { nodeInfo.detail } {
        .some(d) => match unsafe { d.read() } {
            .record(r) => {
                if r.members.len() != 2 || r.members[0].name != "val" || r.members[1].name != "next" { return 18 }
            }
            _ => return 19,
        },
        .none => return 20,
    }

    // `Ptr(i32)`, `FixedArray(i32, 4)`, `u8 within 1..=10`
    match unsafe { Ptr.of(Ptr(i32).Info).detail } {
        .some(d) => match unsafe { d.read() } {
            .pointer(p) => { if p != Ptr.of(i32.Info) { return 21 } }
            _ => return 22,
        },
        .none => return 23,
    }
    match unsafe { Ptr.of(FixedArray(i32, 4).Info).detail } {
        .some(d) => match unsafe { d.read() } {
            .array(a) => { if a.len != 4 || a.elem != Ptr.of(i32.Info) { return 24 } }
            _ => return 25,
        },
        .none => return 26,
    }
    match unsafe { Ptr.of((u8 within 1..=10).Info).detail } {
        .some(d) => match unsafe { d.read() } {
            .intRange(ir) => { if ir.lo != 1 || ir.hi != 10 { return 27 } }
            _ => return 28,
        },
        .none => return 29,
    }

    // 3. `VTable.info()` on `Dyn(Greet)` returns exact `Ptr.of(Point.Info)`!
    pt := Point.{ x = 13, y = 29 }
    g: Dyn(Greet) = pt.asDyn(Greet)
    vtInfo := unsafe { g.dynVTable().info() }
    if vtInfo != Ptr.of(Point.Info) || unsafe { vtInfo.name } != "Point" { return 30 }
    if g.code() != 42 { return 31 }

    // 4. `std.any.Any`: `Any.view` on 4-byte scalar + struct (no dangling ptr!), `is`, `get`, `asPtr`
    n: i32 = 77
    an := Any.view(n)
    if !an.is(i32) || an.is(i64) || unsafe { an.typeInfo().name } != "i32" { return 32 }
    match an.get(i32) {
        .some(v) => { if v != 77 { return 33 } }
        .none => return 34,
    }
    ap := Any.view(pt)
    if !ap.is(Point) { return 35 }
    match ap.asPtr(Point) {
        .some(p) => { if unsafe { p.read().x } != 13 { return 36 } }
        .none => return 37,
    }

    // 5. `Any.box` + dynamic `@drop` destructor via `mem.dropFn`!
    dropped: i64 = 0
    boxed := Any.box(DropTracker.{ counter = Ptr.of(dropped), delta = 55 })
    if !boxed.is(DropTracker) || !unsafe { boxed.typeInfo().flags.needsDrop } { return 38 }
    boxed.drop()
    if dropped != 55 { return 39 }

    // 6. Compile-time reflection `#for m in r.members` + `x.#insert(m.ident())`
    if sumStructFields(pt) != 42 { return 40 }

    // 7. `std.core.fmt.showFields` end-to-end on `Pair`
    bw := BufWriter.{ buf = Vec(u8).new() }
    pair := Pair.{ first = Flag.{ on = true }, second = false }
    showFields(pair, &bw, Format.{})
    gotStr := unsafe { str.fromBytesUnchecked(bw.buf.asView()) }
    if gotStr != "Pair { first: ON, second: false }" { return 41 }

    return 0
}
"#;
    assert_eq!(
        run_with_std(src, dark_lang_frontend::workspace::InfoLevel::Full).unwrap(),
        Value::Int(0)
    );

    // 8. Under `InfoLevel::Minimal`, runtime `detail` is `.none` while hot fields still work!
    let minimal_src = r#"
use std.core.reflection.{ TypeInfo }
Point :: struct { x: i64, y: i64 }
main :: fn() -> i64 {
    info := Ptr.of(Point.Info)
    if unsafe { info.size } != 16 || unsafe { info.name } != "Point" { return 1 }
    match unsafe { info.detail } {
        .some(_) => return 2,
        .none => return 0,
    }
}
"#;
    assert_eq!(
        run_with_std(minimal_src, dark_lang_frontend::workspace::InfoLevel::Minimal).unwrap(),
        Value::Int(0)
    );
}

#[test]
fn deref_traits_smart_pointers_unsafe_deref_deref_move_and_coercions() {
    let src = r#"
Point :: struct {
    x: i32,
    y: i32,
}

extend Point {
    sum :: fn(in self) -> i32 = self.x + self.y
    scale :: fn(inout self, k: i32) {
        self.x = self.x * k
        self.y = self.y * k
    }
    tag :: fn(in self) -> i32 = 100 + self.x
}

// Non-Copy owning value to test `DerefMove`.
Token :: struct {
    id: i32,
}

// 1. Safe owning smart pointer: ONE mode-polymorphic `deref` handles `in`, `inout`, AND `move`!
CellBox :: struct($T: type) {
    @private(file)
    val: T,
}

extend CellBox($T) {
    new :: fn(v: move T) -> Self = Self.{ val = v }
    tag :: fn(in self) -> i32 = 999
}

extend CellBox($T): Deref {
    deref :: fn(_ self) -> _ T = self.val
}

// 2. Safe read+mut guard (no move) via `where m != .move`.
Guard :: struct($T: type) {
    @private(file)
    val: T,
}

extend Guard($T): Deref {
    deref :: fn($m self) -> m T where m != .move = self.val
}

// 3. Safe owning box using `#if m == .move` inside a single mode-polymorphic `deref`.
TrackBox :: struct($T: type) {
    @private(file)
    val: T,
}

extend TrackBox($T): Deref {
    deref :: fn($m self) -> m T {
        #if m == .move {
            return self.val
        } else {
            return self.val
        }
    }
}

// 4. Safe read-only wrapper implementing ONLY read-only `Deref` (`in self -> in T`).
RoWrap :: struct($T: type) {
    @private(file)
    inner: T,
}

extend RoWrap($T): Deref {
    deref :: fn(in self) -> in T = self.inner
}

// 5. Custom unsafe raw pointer: ONE `@unsafe deref` with `in self` handle projecting `$m T where m != .move`!
RawHandle :: struct($T: type) {
    @private(file)
    ptr: Ptr(T),
}

extend RawHandle($T): Deref {
    @unsafe
    deref :: fn(in self) -> _ T = self.ptr.*
}

// Type functions using `Deref` as a comptime predicate and associated type query.
TargetOf :: fn($P: type) -> type = Deref(P).Target

Unwrap :: fn($T: type) -> type {
    #if Deref(T) {
        return T.Target
    } else {
        return T
    }
}

Innermost :: fn($T: type) -> type {
    #if Deref(T) {
        return Innermost(T.Target)
    } else {
        return T
    }
}

// Call-site coercion helpers (`in Point`, `inout Point`, `[]i32`, `inout []i32`, `move Token`).
readPoint :: fn(p: in Point) -> i32 = p.x * 10 + p.y

bumpPoint :: fn(p: inout Point, dx: i32) {
    p.x = p.x + dx
}

sumSlice :: fn(xs: []i32) -> i32 {
    total: i32 = 0
    for x in xs {
        total = total + x
    }
    return total
}

zeroFirst :: fn(xs: inout []i32) {
    xs[0] = 0
}

consumeToken :: fn(t: move Token) -> i32 = t.id

// Generic functions bounded by single parameterized `Deref` (both `where` and `some`).
readGeneric :: fn(p: in $P) -> i32 where Deref(P) {
    return p.x + p.y
}

scaleGeneric :: fn(p: inout $P, k: i32) where Deref(P, _) {
    p.scale(k)
}

readAnyPointer :: fn(p: in $P) -> i32 where Deref(P, _, .unsafe) {
    return unsafe { p.x + p.y }
}

readSome :: fn(p: in some Deref) -> i32 = p.x + p.y

scaleSome :: fn(p: inout some Deref(_), k: i32) {
    p.scale(k)
}

readUnsafeSome :: fn(p: in some Deref(_, .unsafe)) -> i32 = unsafe { p.x + p.y }

unwrapSome :: fn(p: move $P) -> P.Target where Deref(P, _) = p.*

mutateThroughRawParam :: fn(p: Ptr(Point), h: RawHandle(Point)) {
    unsafe {
        p.x = p.x + 1
        h.y = h.y + 2
        p.scale(2)
    }
}

main :: fn() -> i64 {
    // 0. Comptime `Deref` predicates and type functions!
    #if TargetOf(CellBox(Point)) != Point { return 90 }
    #if Unwrap(i32) != i32 { return 91 }
    #if Unwrap(CellBox(Point)) != Point { return 92 }
    #if Innermost(CellBox(CellBox(Point))) != Point { return 93 }
    #if !Deref(CellBox(Point)) || !Deref(CellBox(Point), .inout) || !Deref(CellBox(Point), .move) { return 94 }
    #if !Deref(Guard(Point), .inout) || Deref(Guard(Point), .move) { return 95 }
    #if !Deref(RoWrap(Point)) || Deref(RoWrap(Point), .inout) { return 96 }
    #if Deref(Ptr(Point)) || !Deref(Ptr(Point), _, .unsafe) || !Deref(Ptr(Point), .inout, .unsafe) || Deref(Ptr(Point), .move, .unsafe) { return 97 }

    // A. Safe `CellBox(Point)`: `.*`, field read/write, method auto-deref, wrapper shadowing + `b.*.tag()`.
    b := CellBox(Point).new(Point.{ x = 3, y = 4 })
    if b.*.x != 3 || b.y != 4 { return 1 }
    if b.sum() != 7 { return 2 }
    if b.tag() != 999 || b.*.tag() != 103 { return 3 }
    b.x = 5
    b.scale(2) // (10, 8)
    if b.x != 10 || b.y != 8 { return 4 }
    b.* = Point.{ x = 6, y = 7 }
    if b.sum() != 13 { return 5 }

    // B. Safe call-site `Deref` and `Deref(.inout)` coercion!
    if readPoint(b) != 67 { return 6 }
    bumpPoint(&b, 4) // (10, 7)
    if b.x != 10 || b.y != 7 { return 7 }

    // C. Multi-step safe `Deref` chain: `CellBox(CellBox(Point))`.
    nested := CellBox(CellBox(Point)).new(CellBox(Point).new(Point.{ x = 2, y = 9 }))
    if nested.x != 2 || nested.sum() != 11 { return 8 }
    nested.y = 11
    nested.scale(3) // (6, 33)
    if readPoint(nested) != 93 { return 9 }
    bumpPoint(&nested, 1) // (7, 33)
    if nested.x != 7 || nested.y != 33 { return 10 }

    // D. Index auto-deref AND chained `Deref -> View` / `Deref(.inout) -> ViewMut`!
    arrBox := CellBox(FixedArray(i32, 3)).new([10, 20, 30])
    if arrBox[1] != 20 { return 11 }
    arrBox[2] = 35
    if sumSlice(arrBox) != 65 { return 12 }
    zeroFirst(&arrBox)
    if arrBox[0] != 0 || sumSlice(arrBox) != 55 { return 13 }

    // E. `Deref(.move)` (including `#if m == .move` in `TrackBox` and generic `unwrapSome`):
    t1 := CellBox(Token).new(Token.{ id = 41 })
    moved1 := t1.*
    t2 := CellBox(Token).new(Token.{ id = 42 })
    id2 := consumeToken(move t2.*)
    t3 := CellBox(Token).new(Token.{ id = 43 })
    id3 := consumeToken(t3.*)
    tb := TrackBox(Token).{ val = Token.{ id = 44 } }
    if tb.id != 44 { return 24 }
    moved4 := unwrapSome(move tb)
    if moved1.id != 41 || id2 != 42 || id3 != 43 || moved4.id != 44 { return 14 }

    // F. Safe read-only `RoWrap(Point)` and read+mut `Guard(Point)`.
    ro := RoWrap(Point).{ inner = Point.{ x = 8, y = 1 } }
    if ro.*.x != 8 || ro.sum() != 9 || readPoint(ro) != 81 { return 15 }
    g := Guard(Point).{ val = Point.{ x = 2, y = 3 } }
    g.x = 4
    scaleSome(&g, 2) // (8, 6)
    if g.x != 8 || g.y != 6 { return 25 }

    // G. `Ptr(T)` and custom `RawHandle(T)` via `@unsafe deref` (read-only handles mutate pointee!).
    pt := Point.{ x = 4, y = 5 }
    p := Ptr.of(pt)
    h := RawHandle(Point).{ ptr = p }
    mutateThroughRawParam(p, h) // (4+1=5, 5+2=7) * 2 = (10, 14)
    if pt.x != 10 || pt.y != 14 { return 16 }
    arr := [100, 200, 300]
    ap := Ptr.of(arr)
    if unsafe { ap[1] } != 200 { return 17 }
    unsafe { ap[2] = 333 }
    if arr[2] != 333 { return 18 }

    // H. Generic functions over `where Deref(...)` and `some Deref(...)` (safe + unsafe)!
    if readGeneric(b) != 17 || readGeneric(ro) != 9 || readSome(b) != 17 || readSome(ro) != 9 { return 19 }
    scaleGeneric(&b, 3) // (30, 21)
    if b.x != 30 || b.y != 21 { return 20 }
    if readAnyPointer(p) != 24 || readAnyPointer(h) != 24 || readAnyPointer(b) != 51 { return 21 }
    if readUnsafeSome(p) != 24 || readUnsafeSome(h) != 24 || readUnsafeSome(b) != 51 { return 22 }

    return 0
}
"#;
    assert_eq!(run(src, &[]), Ok(Value::Int(0)));
}

#[test]
fn deref_safety_mutability_explicit_and_soundness_rejections() {
    let check_err = |src: &str| -> String {
        let consumer = StringConsumer::new();
        let mut fe = Frontend::new(consumer.clone());
        let core = fe.add_package("std");
        fe.set_workspace(Workspace::core(core));
        fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
            .expect("core");
        let app = fe.add_package("app");
        let file = fe.add_file(app, "main.dk", src.to_owned());
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
        let mut roots = Vec::new();
        for i in 0..fe.session.entities.len() {
            let e = EntityId::new(i as i32);
            let ent = fe.session.entities.get(e);
            if ent.file == file {
                match ent.kind {
                    EntityKind::Function(_) => {
                        roots.push(fe.key(UnitId::Entity(e), dark_lang_frontend::units::EntityStage::Body))
                    }
                    EntityKind::Extension => {
                        roots.push(fe.key(UnitId::Entity(e), dark_lang_frontend::units::EntityStage::Body))
                    }
                    _ => {}
                }
            }
        }
        fe.run(&roots);
        consumer.take()
    };

    // 1. `@explicit`: a struct with a `deref` method but NO `extend ...: Deref` cannot use `.*`.
    let rep = check_err(
        r#"
Fake :: struct { x: i32 }
extend Fake {
    deref :: fn(in self) -> in i32 = self.x
}
bad :: fn(f: Fake) -> i32 = f.*
"#,
    );
    assert!(rep.contains("E295"), "expected E295 for non-explicit Deref:\n{rep}");

    // 2. Soundness: `@unsafe` method CANNOT satisfy a safe trait's method.
    let rep = check_err(
        r#"
SafeOp :: trait { run :: fn(in self) -> i32 }
BadOp :: struct { x: i32 }
extend BadOp: SafeOp {
    @unsafe run :: fn(in self) -> i32 = self.x
}
"#,
    );
    assert!(!rep.is_empty(), "expected conformance error when @unsafe method implements safe trait");

    // 3. Soundness: `Ptr(T)` CANNOT satisfy safe `where Deref(P)` or `some Deref`!
    let rep = check_err(
        r#"
safeRead :: fn(p: in $P) -> i32 where Deref(P) = p.*
safeSome :: fn(p: in some Deref) -> i32 = p.*
bad1 :: fn(p: Ptr(i32)) -> i32 = safeRead(p)
bad2 :: fn(p: Ptr(i32)) -> i32 = safeSome(p)
"#,
    );
    assert!(!rep.is_empty(), "expected Ptr(i32) rejected by safe Deref:\n{rep}");

    // 4. Generic `where Deref(P, safety = .unsafe)` and `some Deref(safety = .unsafe)` require `unsafe`!
    let rep = check_err(
        r#"
badGeneric :: fn(p: in $P) -> i32 where Deref(P, safety = .unsafe) = p.*
badSome :: fn(p: in some Deref(safety = .unsafe)) -> i32 = p.*
"#,
    );
    assert!(rep.contains("E294"), "expected E294 for unsafe Deref without unsafe block:\n{rep}");

    // 5. `@unsafe deref` (`Ptr(T)`) NEVER coerces implicitly at call sites.
    let rep = check_err(
        r#"
takeI32 :: fn(x: in i32) -> i32 = x
bad :: fn(p: Ptr(i32)) -> i32 = unsafe { takeI32(p) }
"#,
    );
    assert!(!rep.is_empty(), "expected Ptr(i32) NOT to coerce implicitly to in i32");

    // 6. Read-only `Deref` rejects `.* =`, `.x =`, `inout self` method, `&r` -> `inout Target`, and `some Deref(.inout)`.
    let rep = check_err(
        r#"
Point :: struct { x: i32 }
extend Point { bump :: fn(inout self) { self.x = self.x + 1 } }
Ro :: struct($T: type) { v: T }
extend Ro($T): Deref { deref :: fn(in self) -> in T = self.v }
mutPt :: fn(p: inout Point) { p.x = 1 }
mutSome :: fn(p: inout some Deref(.inout)) { p.x = 1 }
bad :: fn() {
    r := Ro(Point).{ v = Point.{ x = 1 } }
    r.* = Point.{ x = 2 }
    r.x = 3
    r.bump()
    mutPt(&r)
    mutSome(&r)
}
"#,
    );
    assert!(
        rep.contains("read-only `Deref`, not `.inout` mutable")
            && rep.contains("only supports read-only Deref, not Deref(.inout)"),
        "expected crisp read-only Deref(.inout) diagnostics, got:\n{rep}"
    );

    // 7. `in MyBox(Point)` (read-only handle where `deref` takes `$m self`) rejects mutations.
    let rep = check_err(
        r#"
Point :: struct { x: i32 }
MyBox :: struct($T: type) { v: T }
extend MyBox($T): Deref { deref :: fn($m self) -> m T = self.v }
bad :: fn(b: in MyBox(Point)) {
    b.x = 5
}
"#,
    );
    assert!(rep.contains("E281"), "expected E281 mutating through `in MyBox(Point)`:\n{rep}");

    // 8. `move r.*` on read-only or `where m != .move` `Guard` is rejected, and use-after-move on `Deref(.move)` is rejected.
    let rep = check_err(
        r#"
Tok :: struct: ~Copy { id: i32 }
Guard :: struct($T: type) { v: T }
extend Guard($T): Deref { deref :: fn($m self) -> m T where m != .move = self.v }
MyBox :: struct($T: type) { v: T }
extend MyBox($T): Deref { deref :: fn($m self) -> m T = self.v }
takeTok :: fn(t: move Tok) -> i32 = t.id
badNoMove :: fn() -> i32 {
    g := Guard(Tok).{ v = Tok.{ id = 1 } }
    return takeTok(move g.*)
}
badUseAfterMove :: fn() -> i32 {
    b := MyBox(Tok).{ v = Tok.{ id = 2 } }
    t := b.*
    return t.id + b.id
}
"#,
    );
    assert!(
        rep.contains("allow `.move`") && rep.contains("moved"),
        "expected Deref(.move) rejection and use-after-move error, got:\n{rep}"
    );

    // 9. Soundness: safe code CANNOT escalate `in self` to `-> inout T` or `-> $m T` via direct field projection.
    let rep = check_err(
        r#"
Box1 :: struct($T: type) { v: T }
extend Box1($T) {
    badMut :: fn(in self) -> inout T = self.v
}
Box2 :: struct($T: type) { v: T }
extend Box2($T): Deref {
    deref :: fn(in self) -> $m T where m != .move = self.v
}
"#,
    );
    assert!(
        rep.matches("cannot return `inout` mutable projection from read-only parameter").count() == 2,
        "expected 2 E324 in->inout projection rejections, got:\n{rep}"
    );
}

#[test]
fn unified_mode_polymorphic_index_view_iterable_end_to_end() {
    let src = r#"
use std.core.iter.{ Iterable }

// 1. Read-only Index vs mode-polymorphic Index
RoArr :: struct { data: [3]i64 }
extend RoArr: Index {
    index :: fn(in self, i: usize) -> in i64 = self.data[i]
}

RwArr :: struct { data: [3]i64 }
extend RwArr: Index {
    index :: fn($m self, i: usize) -> m i64 where m != .move = self.data[i]
}

// 2. Read-only View vs mode-polymorphic View
RoView :: struct { data: [2]i64 }
extend RoView: View([]i64) {
    asView :: fn(in self) -> []i64 = unsafe { Slice(i64).fromRaw(self.data.asPtr(), 2) }
}

RwView :: struct { data: [2]i64 }
extend RwView: View([]i64) {
    asView :: fn($m self) -> []i64 where m != .move = unsafe { Slice(i64).fromRaw(self.data.asPtr(), 2) }
}

// 3. Mode-polymorphic Iterable (`for x in bag` and `for &x in bag` through a single `iter` method!)
Bag :: struct { items: [3]i64 }
extend Bag: Iterable {
    iter :: fn($m self) -> Slice(i64) where m != .move = unsafe { Slice(i64).fromRaw(self.items.asPtr(), 3) }
}

RoBag :: struct { items: [3]i64 }
extend RoBag: Iterable {
    iter :: fn(in self) -> Slice(i64) = unsafe { Slice(i64).fromRaw(self.items.asPtr(), 3) }
}

// 4. User-defined normal `trait` with polymorphic `$mode: Access` and `$safety: Safety` + `@unsafe(safety == .unsafe)`
Peek :: trait($mode: Access = .in, $safety: Safety = .safe) {
    Item: type
    @unsafe(safety == .unsafe)
    peek :: fn(mode self) -> mode Self.Item
}

SafeCell :: struct { v: i64 }
extend SafeCell: Peek {
    peek :: fn($m self) -> m i64 where m != .move = self.v
}

UnsafeCell :: struct { p: Ptr(i64) }
extend UnsafeCell: Peek {
    @unsafe
    peek :: fn(in self) -> _ i64 = self.p.*
}

addAll :: fn(xs: inout []i64, delta: i64) {
    for &x in xs { x += delta }
}

main :: fn() -> i64 {
    // Direct mode-polymorphic `index` calls as lvalues (without `[]` sugar)
    rw := RwArr.{ data = [1, 2, 3] }
    rw.index(0) = 10
    rw.index(1) += 20
    assert(rw.index(0) == 10 && rw.index(1) == 22 && rw.index(2) == 3)

    // Vec.index forwards `$m` through `self.buf.getUnchecked(i)` for both read and write
    arr := [4i64, 5, 6]
    sl: []i64 = arr
    sl.index(2) = 60
    assert(arr[2] == 60)

    v: [..]i64 = [7, 8, 9]
    v.index(1) += 10
    assert(v.index(0) == 7 && v.index(1) == 18 && v[2] == 9)

    // Mode-polymorphic View coercion (`&rv` -> `inout []i64`)
    rv := RwView.{ data = [5, 7] }
    addAll(&rv, 3)
    assert(rv.data[0] == 8 && rv.data[1] == 10)

    // Mode-polymorphic Iterable (`for x in bag` and `for &x in bag`)
    bag := Bag.{ items = [1, 2, 3] }
    for &x in bag { x *= 10 }
    bag_sum: i64 = 0
    for x in bag { bag_sum += x }
    assert(bag_sum == 60)

    // Direct mode-polymorphic user trait `Peek`
    cell := SafeCell.{ v = 100 }
    cell.peek() = 123
    assert(cell.peek() == 123)

    // Comptime `#if` trait queries on unified normal traits
    ok_index_rw := #if Index(RwArr, .inout) { 1i64 } else { 0i64 }
    ok_index_ro := #if Index(RoArr, .inout) { 0i64 } else { 1i64 }
    ok_index_hole := #if Index(RoArr, _) { 1i64 } else { 0i64 }
    ok_view_rw := #if View(RwView, []i64, .inout) { 1i64 } else { 0i64 }
    ok_view_ro := #if View(RoView, []i64, .inout) { 0i64 } else { 1i64 }
    ok_iter_rw := #if Iterable(Bag, .inout) { 1i64 } else { 0i64 }
    ok_iter_ro := #if Iterable(RoBag, .inout) { 0i64 } else { 1i64 }
    ok_peek_safe := #if Peek(SafeCell, .inout) { 1i64 } else { 0i64 }
    ok_peek_unsafe := #if Peek(UnsafeCell, .inout, .unsafe) { 1i64 } else { 0i64 }
    ok_peek_unsafe_not_safe := #if Peek(UnsafeCell, .in, .safe) { 0i64 } else { 1i64 }

    checks := ok_index_rw + ok_index_ro + ok_index_hole
        + ok_view_rw + ok_view_ro
        + ok_iter_rw + ok_iter_ro
        + ok_peek_safe + ok_peek_unsafe + ok_peek_unsafe_not_safe
    assert(checks == 10)

    return rw.index(0) + rw.index(1) + bag_sum + cell.peek() + checks
}
"#;
    assert_eq!(run_with_std(src, &[]), Ok(Value::Int(10 + 22 + 60 + 123 + 10)));
}

#[test]
fn mode_overloaded_trait_methods_end_to_end() {
    let src = r#"
use std.core.iter.{ Iterable, Shaped }

Cell :: struct { val: i64 }
extend Cell {
    bump :: fn(inout self) { self.val += 1 }
}

// 1. Separate `in` and `inout` overloads inside `extend TrackedMat: Index` (omitting `Elem` & `Rank`!)
TrackedMat :: struct {
    data: [4]Cell,
    writes: i64,
}

extend TrackedMat: Index {
    index :: fn(in self, r: usize, c: usize) -> in Cell = self.data[r * 2 + c]
    index :: fn(inout self, r: usize, c: usize) -> inout Cell {
        self.writes += 1
        return self.data[r * 2 + c]
    }
}

extend TrackedMat: Shaped {
    Rank :: 2
    shape :: fn(in self) -> [2]usize = [2, 2]
}

// 2. Separate `in` and `inout` overloads inside `extend TrackedView: View([]i64)`
TrackedView :: struct {
    data: [2]i64,
    dirty: bool,
}

extend TrackedView: View([]i64) {
    asView :: fn(in self) -> []i64 = unsafe { Slice(i64).fromRaw(self.data.asPtr(), 2) }
    asView :: fn(inout self) -> []i64 {
        self.dirty = true
        return unsafe { Slice(i64).fromRaw(self.data.asPtr(), 2) }
    }
}

// 3. Separate `in`, `inout`, and `move` overloads inside `extend TrackedBox($T): Deref`
TrackedBox :: struct($T: type) {
    inner: T,
    mut_hits: i64,
}

extend TrackedBox($T): Deref {
    deref :: fn(in self) -> in T = self.inner
    deref :: fn(inout self) -> inout T {
        self.mut_hits += 1
        return self.inner
    }
    deref :: fn(move self) -> T = self.inner
}

// 4. Separate `in` and `inout` overloads inside `extend TrackedBag: Iterable`
TrackedBag :: struct {
    items: [3]i64,
    mut_iters: i64,
}

extend TrackedBag: Iterable {
    iter :: fn(in self) -> []i64 = unsafe { Slice(i64).fromRaw(self.items.asPtr(), 3) }
    iter :: fn(inout self) -> []i64 {
        self.mut_iters += 1
        return unsafe { Slice(i64).fromRaw(self.items.asPtr(), 3) }
    }
}

sumSlice :: fn(xs: []i64) -> i64 {
    s: i64 = 0
    for x in xs { s += x }
    return s
}

incSlice :: fn(xs: inout []i64) {
    for &x in xs { x += 10 }
}

takeCell :: fn(c: move Cell) -> i64 = c.val

main :: fn() -> i64 {
    // Index: reads hit `in` (writes unchanged), writes/mut-methods hit `inout` (writes incremented)
    m := TrackedMat.{
        data = [Cell.{ val = 1 }, Cell.{ val = 2 }, Cell.{ val = 3 }, Cell.{ val = 4 }],
        writes = 0,
    }
    r0 := m[0, 1].val + m.index(1, 0).val
    assert(r0 == 5 && m.writes == 0)

    m[0, 0] = Cell.{ val = 10 }           // writes = 1
    m.index(1, 1) = Cell.{ val = 40 }     // writes = 2
    m.index(0, 1).bump()                  // writes = 3 (Cell(2) -> Cell(3))
    assert(m.writes == 3)

    // `for x in m` calls `in` (writes stays 3); `for &x in m` calls `inout` (4 cells -> writes = 7)
    s_before: i64 = 0
    for c in m { s_before += c.val }
    assert(s_before == 10 + 3 + 3 + 40 && m.writes == 3)

    for &c in m { c.val += 1 }
    assert(m.writes == 7)
    assert(m[0, 0].val == 11 && m[0, 1].val == 4 && m[1, 0].val == 4 && m[1, 1].val == 41)

    // View: read coercion keeps `dirty == false`, mut coercion sets `dirty == true`
    tv := TrackedView.{ data = [5, 7], dirty = false }
    assert(sumSlice(tv) == 12 && !tv.dirty)
    incSlice(&tv)
    assert(tv.dirty && tv.data[0] == 15 && tv.data[1] == 17)

    // Deref: read keeps `mut_hits == 0`, mut increments `mut_hits`, `move b.*` calls move overload
    b := TrackedBox(Cell).{ inner = Cell.{ val = 50 }, mut_hits = 0 }
    assert(b.*.val == 50 && b.val == 50 && b.mut_hits == 0)
    b.val = 60                            // mut_hits = 1
    b.bump()                              // mut_hits = 2 (61)
    assert(b.mut_hits == 2 && b.val == 61)
    moved := takeCell(move b.*)
    assert(moved == 61)

    // Iterable: `for x in bag` keeps `mut_iters == 0`, `for &x in bag` increments `mut_iters`
    bag := TrackedBag.{ items = [1, 2, 3], mut_iters = 0 }
    bs0: i64 = 0
    for x in bag { bs0 += x }
    assert(bs0 == 6 && bag.mut_iters == 0)
    for &x in bag { x *= 2 }
    assert(bag.mut_iters == 1 && bag.items[0] == 2 && bag.items[1] == 4 && bag.items[2] == 6)

    // Comptime `#if` trait checks confirm all modes are satisfied
    c0 := #if Index(TrackedMat, .in) { 1i64 } else { 0i64 }
    c1 := #if Index(TrackedMat, .inout) { 1i64 } else { 0i64 }
    c2 := #if View(TrackedView, []i64, .in) { 1i64 } else { 0i64 }
    c3 := #if View(TrackedView, []i64, .inout) { 1i64 } else { 0i64 }
    c4 := #if Deref(TrackedBox(Cell), .in) { 1i64 } else { 0i64 }
    c5 := #if Deref(TrackedBox(Cell), .inout) { 1i64 } else { 0i64 }
    c6 := #if Deref(TrackedBox(Cell), .move) { 1i64 } else { 0i64 }
    c7 := #if Iterable(TrackedBag, .in) { 1i64 } else { 0i64 }
    c8 := #if Iterable(TrackedBag, .inout) { 1i64 } else { 0i64 }
    ok := c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8
    assert(ok == 9)

    return m.writes + moved + tv.data[0] + bag.items[2] + ok
}
"#;
    assert_eq!(run_with_std(src, &[]), Ok(Value::Int(7 + 61 + 15 + 6 + 9)));

    // Duplicate same-mode overloads in a trait conformance block MUST still be rejected,
    // and mutating through a read-only `in TrackedMat` MUST report E281.
    let check_err = |code: &str| -> String {
        let consumer = StringConsumer::new();
        let mut fe = Frontend::new(consumer.clone());
        let core = fe.add_package("std");
        fe.set_workspace(Workspace::core(core));
        fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
            .expect("core");
        let app = fe.add_package("app");
        let file = fe.add_file(app, "main.dk", code.to_owned());
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
        let mut roots = Vec::new();
        for i in 0..fe.session.entities.len() {
            let e = EntityId::new(i as i32);
            let ent = fe.session.entities.get(e);
            if ent.file == file {
                match ent.kind {
                    EntityKind::Function(_) | EntityKind::Extension => {
                        roots.push(fe.key(UnitId::Entity(e), dark_lang_frontend::units::EntityStage::Body));
                    }
                    _ => {}
                }
            }
        }
        fe.run(&roots);
        consumer.take()
    };

    let dup_rep = check_err(
        r#"
Dup :: struct { data: [2]i64 }
extend Dup: Index {
    index :: fn(in self, i: usize) -> in i64 = self.data[i]
    index :: fn(in self, i: usize) -> in i64 = self.data[i]
}
"#,
    );
    assert!(dup_rep.contains("duplicate member `index`"), "expected duplicate member error:\n{dup_rep}");

    let ro_rep = check_err(
        r#"
Mat :: struct { data: [4]i64 }
extend Mat: Index {
    index :: fn(in self, r: usize, c: usize) -> in i64 = self.data[r * 2 + c]
    index :: fn(inout self, r: usize, c: usize) -> inout i64 = self.data[r * 2 + c]
}
bad :: fn(m: in Mat) {
    m.index(0, 1) = 99
}
"#,
    );
    assert!(ro_rep.contains("E281"), "expected E281 mutating read-only `in Mat` via `m.index(0, 1) = 99`:\n{ro_rep}");
}

#[test]
fn std_box_and_compound_ct_if_traits_end_to_end() {
    let src = r#"
use std.core.loc.{ Loc }
use std.core.iter.{ Iterable }
use std.allocator.{ Align, Allocator, HeapAllocator }
use std.context.{ Context }

Point :: struct { x: i64, y: i64 }
extend Point {
    sum :: fn(in self) -> i64 = self.x + self.y
    shift :: fn(inout self, dx: i64, dy: i64) {
        self.x += dx
        self.y += dy
    }
}

Token :: struct { id: i64 }

// Tracking allocator wrapping HeapAllocator to verify Box.new, intoInner, and drop free counts
TrackAlloc :: struct {
    allocs: i64,
    frees: i64,
}

extend TrackAlloc: Allocator {
    alloc :: fn(inout self, size: usize, align: Align, at: Loc = #loc) -> move Option([]u8) {
        self.allocs += 1
        h := HeapAllocator.{}
        return h.alloc(size, align, at = at)
    }
    resize :: fn(inout self, buf: move []u8, newSize: usize, align: Align, at: Loc = #loc) -> move ([]u8, bool) {
        h := HeapAllocator.{}
        return h.resize(move buf, newSize, align, at = at)
    }
    free :: fn(inout self, buf: move []u8, align: Align) {
        self.frees += 1
        h := HeapAllocator.{}
        h.free(move buf, align)
    }
}

readPoint :: fn(p: in Point) -> i64 = p.x * 10 + p.y
bumpPoint :: fn(p: inout Point) { p.x += 100 }
takeToken :: fn(t: move Token) -> i64 = t.id
sumSlice :: fn(xs: []i64) -> i64 {
    s: i64 = 0
    for x in xs { s += x }
    return s
}
doubleSlice :: fn(xs: inout []i64) {
    for &x in xs { x *= 2 }
}

main :: fn() -> i64 {
    // 1. Default heap Box: deref read/write, field & method auto-deref, safe call-site deref coercion
    b := Box(Point).new(Point.{ x = 3, y = 4 })
    assert(b.*.x == 3 && b.y == 4 && b.sum() == 7)
    b.x = 10
    b.shift(5, 6)
    assert(b.x == 15 && b.y == 10)
    assert(readPoint(b) == 160)
    bumpPoint(&b)
    assert(b.x == 115)
    pt := b.intoInner()
    assert(pt.x == 115 && pt.y == 10)

    // 2. Non-copy `move b.*` calls `Deref(.move)` -> `intoInner()`, freeing heap storage
    ta := TrackAlloc.{ allocs = 0, frees = 0 }
    context.allocator = ta.asDyn(Allocator)
    tb := Box(Token).new(Token.{ id = 42 })
    assert(tb.id == 42 && ta.allocs == 1 && ta.frees == 0)
    tok := takeToken(move tb.*)
    assert(tok == 42 && ta.allocs == 1 && ta.frees == 1)

    // 3. `tryNewIn`, `intoRaw` / `fromRaw`, and explicit `@drop`
    raw_box := match Box(i64).tryNew(77) {
        .some(x) => x,
        .none => Box(i64).new(0),
    }
    assert(raw_box.* == 77 && ta.allocs == 2 && ta.frees == 1)
    raw_p := raw_box.intoRaw()
    reclaimed := unsafe { Box(i64).fromRaw(raw_p) }
    assert(reclaimed.* == 77)
    reclaimed.drop()
    assert(ta.allocs == 2 && ta.frees == 2)

    // 4. ZST Box does zero allocations
    zb := Box(()).new(())
    _ = zb.intoInner()
    assert(ta.allocs == 2 && ta.frees == 2)

    // 5. Nested `Box(Box(Point))` and `Box(Vec(i64))` auto-deref indexing + chained `Deref -> View`
    nested := Box(Box(Point)).new(Box(Point).new(Point.{ x = 1, y = 2 }))
    nested.shift(3, 4)
    assert(nested.x == 4 && nested.y == 6)
    inner_box := nested.intoInner()
    assert(inner_box.intoInner().sum() == 10)

    bv := Box(Vec(i64)).new([2i64, 3, 5])
    bv[1] = 30
    assert(sumSlice(bv) == 37)
    doubleSlice(&bv)
    assert(bv[0] == 4 && bv[1] == 60 && bv[2] == 10)
    bv_inner := bv.intoInner()
    bv_inner.drop()

    // 6. Compound boolean `#if` trait queries (`&&`, `||`, `!`, and `_` mode holes)
    ok_compound := #if Deref(Box(Point), .in)
        && Deref(Box(Point), .inout)
        && Deref(Box(Point), .move)
        && Deref(Box(Point), _)
        && Deref(Box(Point), .in, .safe)
        && Deref(Box(Point), .in, .unsafe)
        && Deref(Ptr(Point), _, .unsafe)
        && !Deref(Ptr(Point), _, .safe)
        && Index(Vec(i64), .in)
        && Index(Vec(i64), .inout)
        && View(Vec(i64), []i64, .inout)
        && (Deref(i64) || Index(FixedArray(i64, 3), .inout))
    { 10i64 } else { 0i64 }
    assert(ok_compound == 10)

    return pt.x + tok + ok_compound
}
"#;
    assert_eq!(run_with_std(src, &[]), Ok(Value::Int(115 + 42 + 10)));
}

#[test]
fn automatic_drop_recursive_glue_drop_flags_and_box_cleanup_end_to_end() {
    let src = r#"
use std.core.mem.{ drop, forget }
use std.core.ptr.{ Ptr }

Log :: struct {
    items: FixedArray(i64, 32),
    len: usize,
}

extend Log {
    new :: fn() -> Log = .{ items = [0i64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], len = 0usize }
    push :: fn(inout self, v: i64) {
        self.items[self.len] = v
        self.len = self.len + 1usize
    }
}

Tracker :: struct {
    id: i64,
    log: Ptr(Log),
}

extend Tracker {
    new :: fn(id: i64, log: Ptr(Log)) -> Tracker = .{ id = id, log = log }
    @drop
    drop :: fn(move self) {
        unsafe { self.log.push(self.id) }
    }
}

PairWrap :: struct {
    first: Tracker,
    second: Tracker,
}

LoggedWrap :: struct {
    tag: i64,
    log: Ptr(Log),
    inner: Tracker,
}

extend LoggedWrap {
    @drop
    drop :: fn(move self) {
        unsafe { self.log.push(self.tag) }
    }
}

Holder :: enum {
    empty,
    one(Tracker),
    two(Tracker, Tracker),
}

consume :: fn(t: move Tracker) {
    // Drops `t` at exit of `consume`
}

peek :: fn(t: in Tracker) -> i64 = t.id

peekTwo :: fn(a: in Tracker, b: in Tracker) -> i64 = a.id + b.id

testLastUseAndEarlyExit :: fn(log: Ptr(Log), early: bool) {
    a := Tracker.new(1, log)
    b := Tracker.new(2, log)
    if early {
        c := Tracker.new(3, log)
        _ = peek(c)
        return
    }
    // `a` and `b` both have their last use at `peekTwo`: drop in LIFO creation order (2, then 1)
    // immediately after `peekTwo`, BEFORE `log.push(9)` and BEFORE `d` is created!
    _ = peekTwo(a, b)
    unsafe { log.push(9) }
    d := Tracker.new(4, log)
    _ = peek(d)
}

testLoopBreakContinue :: fn(log: Ptr(Log)) {
    outer := Tracker.new(99, log)
    i := 0i64
    while i < 3 {
        t := Tracker.new(10 + i, log)
        _ = peek(outer)
        i = i + 1
        if i == 1 {
            continue
        }
        if i == 2 {
            break
        }
        _ = peek(t)
    }
    // `outer` must survive all iterations and drop right after the loop (BEFORE 88).
    unsafe { log.push(88) }
}

testDynamicDropFlag :: fn(log: Ptr(Log), cond: bool) {
    x := Tracker.new(50, log)
    if cond {
        consume(move x)
    }
    // Under last-use drop, `else` drops `x` before `log.push(51)` too!
    unsafe { log.push(51) }
}

testReassignAndFieldOverwrite :: fn(log: Ptr(Log)) {
    x := Tracker.new(60, log)
    x = Tracker.new(x.id + 1, log)
    // `x` is dead after reassignment: drops `61` immediately before `w` is created!
    w := PairWrap.{ first = Tracker.new(70, log), second = Tracker.new(71, log) }
    w.first = Tracker.new(72, log)
}

testForgetAndExplicitDrop :: fn(log: Ptr(Log)) {
    a := Tracker.new(80, log)
    b := Tracker.new(81, log)
    forget(move a)
    drop(move b)
    unsafe { log.push(82) }
    Tracker.new(83, log)
    _ = Tracker.new(84, log)
    unsafe { log.push(85) }
}

testRecursiveGlue :: fn(log: Ptr(Log)) {
    // 1. Struct with own `@drop` + droppable field: own `@drop` (100) runs BEFORE field drop (101)
    {
        lw := LoggedWrap.{ tag = 100, log = log, inner = Tracker.new(101, log) }
    }
    // 2. Option(Tracker) niche-optimized enum
    {
        o1: Option(Tracker) = .some(Tracker.new(102, log))
        o2: Option(Tracker) = .none
    }
    // 3. Multi-variant tagged enum
    {
        h1 := Holder.two(Tracker.new(103, log), Tracker.new(104, log))
        h2 := Holder.empty
    }
    // 4. Tuple
    {
        tup := (Tracker.new(105, log), 999i64, Tracker.new(106, log))
    }
    // 5. FixedArray
    {
        arr: FixedArray(Tracker, 2) = [Tracker.new(107, log), Tracker.new(108, log)]
    }
    // 6. Box(PairWrap) automatic cleanup via recursive `mem.dropFn(T)` (no manual `.drop()`!)
    {
        bp := Box(PairWrap).new(PairWrap.{ first = Tracker.new(109, log), second = Tracker.new(110, log) })
        assert(bp.first.id == 109 && bp.second.id == 110)
    }
    // 7. Match consuming Option(Tracker) without double-drop
    {
        mo: Option(Tracker) = .some(Tracker.new(111, log))
        match mo {
            .some(t) => {
                assert(t.id == 111)
            }
            .none => {}
        }
    }
}

main :: fn() -> i64 {
    log := Log.new()
    lp := Ptr.of(&log)

    // 1. Last-use normal exit: `b` (2), `a` (1) drop right after `peekTwo`, BEFORE 9, then `d` (4)
    testLastUseAndEarlyExit(lp, false)
    assert(log.len == 4usize)
    assert(log.items[0] == 2 && log.items[1] == 1 && log.items[2] == 9 && log.items[3] == 4)

    // 2. Last-use early return: `a`/`b` drop at entry of `if early` (2, 1), then `c` (3) after `peek(c)`
    //    Wait: `a` and `b` aren't used inside `if early` -> drop BEFORE `c` is created: [2, 1, 3]!
    log.len = 0usize
    testLastUseAndEarlyExit(lp, true)
    assert(log.len == 3usize)
    assert(log.items[0] == 2 && log.items[1] == 1 && log.items[2] == 3)

    // 3. Loop continue & break + outer variable preserved across iterations:
    //    iter 0 drops 10 on continue, iter 1 drops 11 on break, loop exit drops `outer` (99) BEFORE 88!
    log.len = 0usize
    testLoopBreakContinue(lp)
    assert(log.len == 4usize)
    assert(log.items[0] == 10 && log.items[1] == 11 && log.items[2] == 99 && log.items[3] == 88)

    // 4. Branch-precise last-use drop: both cond==true (consume) and cond==false (else drop) drop 50 BEFORE 51!
    log.len = 0usize
    testDynamicDropFlag(lp, true)
    assert(log.len == 2usize && log.items[0] == 50 && log.items[1] == 51)
    log.len = 0usize
    testDynamicDropFlag(lp, false)
    assert(log.len == 2usize && log.items[0] == 50 && log.items[1] == 51)

    // 5. Reassignment & field overwrite under last-use drop:
    //    x = 61 drops 60 then immediately drops 61; w.first = 72 drops 70 then drops w (71, 72)
    log.len = 0usize
    testReassignAndFieldOverwrite(lp)
    assert(log.len == 5usize)
    assert(log.items[0] == 60 && log.items[1] == 61 && log.items[2] == 70 && log.items[3] == 71 && log.items[4] == 72)

    // 6. forget (80 not dropped), drop (81 before 82), discarded temps (83, 84 before 85)
    log.len = 0usize
    testForgetAndExplicitDrop(lp)
    assert(log.len == 5usize)
    assert(log.items[0] == 81 && log.items[1] == 82 && log.items[2] == 83 && log.items[3] == 84 && log.items[4] == 85)

    // 7. Recursive drop glue (struct+own drop, Option niche, tagged enum, tuple, FixedArray, Box(PairWrap), match)
    log.len = 0usize
    testRecursiveGlue(lp)
    // Expected exact sequence:
    // 100, 101 | 102 | 104, 103 | 106, 105 | 107, 108 | 110, 109 | 111
    assert(log.len == 12usize)
    assert(log.items[0] == 100 && log.items[1] == 101)
    assert(log.items[2] == 102)
    assert(log.items[3] == 104 && log.items[4] == 103)
    assert(log.items[5] == 106 && log.items[6] == 105)
    assert(log.items[7] == 107 && log.items[8] == 108)
    assert(log.items[9] == 110 && log.items[10] == 109)
    assert(log.items[11] == 111)

    return 42
}
"#;
    assert_eq!(run_with_std(src, &[]), Ok(Value::Int(42)));
}

#[test]
fn scf_for_iter_args_and_inbounds_geps_end_to_end() {
    let src = r#"
use std.core.base
use std.core.ops
use std.core.range
use std.core.option.{ Option }

Pair :: struct { a: i64, b: i64 }

sumCond :: fn(xs: []Option(i64), reps: i64) -> i64 {
    sum := 0i64
    count := 0i64
    r := 0i64
    while r < reps {
        // Inside `while` (`self.top == false`, `affine_depth == 0`): counted loop lowers to
        // `scf.for` with promoted `iter_args` for `sum` and `count`!
        for x in xs {
            if x is .some(v) {
                sum = sum + v
                count = count + 1
            }
        }
        r = r + 1
    }
    return sum * 10 + count
}

readField :: fn(p: in Pair) -> i64 = p.b

main :: fn() -> i64 {
    arr: FixedArray(Option(i64), 4) = [.some(3i64), .none, .some(7i64), .some(5i64)]
    p := Pair.{ a = 1, b = 2 }
    return sumCond(arr.asView(), 2) + readField(p)
}
"#;
    let (built, _) = lowered(src).expect("lowers");
    let ir = built.text();
    assert!(
        ir.contains("scf.for") && ir.contains("iter_args("),
        "expected `scf.for` with promoted `iter_args(...)` for conditional reduction loop:\n{ir}"
    );
    assert!(
        ir.contains("llvm.getelementptr") && ir.contains("inbounds"),
        "expected `inbounds` attribute on lowered GEPs:\n{ir}"
    );
    assert_eq!(run(src, &[]), Ok(Value::Int(30 * 10 + 6 + 2)));
}

#[test]
fn defer_and_last_use_drop_interleaving_end_to_end() {
    let src = r#"
use std.core.base
use std.core.ops
use std.core.ptr.{ Ptr }
use std.core.range

Log :: struct {
    items: FixedArray(i64, 16),
    len: usize,
}

extend Log {
    new :: fn() -> Log = .{
        items = [0i64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        len = 0usize,
    }
    push :: fn(inout self, v: i64) {
        self.items[self.len] = v
        self.len = self.len + 1usize
    }
}

Tracker :: struct {
    id: i64,
    log: Ptr(Log),
}

extend Tracker {
    new :: fn(id: i64, log: Ptr(Log)) -> Tracker = .{ id = id, log = log }

    @drop
    drop :: fn(move self) {
        unsafe { self.log.push(self.id) }
    }
}

consume :: fn(t: move Tracker) {}
peek :: fn(t: in Tracker) -> i64 = t.id

// 1. LIFO defer + late variable reading + return value evaluated BEFORE defer runs
testDeferLifoAndLateEval :: fn(log: Ptr(Log)) -> i64 {
    x := 10i64
    defer {
        unsafe { log.push(x + 1) }
    }
    defer {
        unsafe { log.push(x + 2) }
    }
    x = 20i64
    return x
}

// 2. Trailing block value evaluated BEFORE block's defer mutates local
testBlockValueBeforeDefer :: fn(log: Ptr(Log)) -> i64 {
    res := {
        v := 7i64
        defer {
            unsafe { log.push(v * 10) }
            v = 999i64
        }
        v
    }
    return res
}

// 3. Per-iteration loop defer + continue + break + labeled block break@lbl with value
testLoopAndLabeledDefer :: fn(log: Ptr(Log)) -> i64 {
    i := 0i64
    while i < 4 {
        defer {
            unsafe { log.push(100 + i) }
        }
        i = i + 1
        if i == 1 {
            continue
        }
        if i == 2 {
            break
        }
    }
    val := done@{
        defer {
            unsafe { log.push(200) }
        }
        if true {
            break@done 55i64
        }
        0i64
    }
    return val
}

// 4. Nested defer inside defer + local loop break inside defer + closure return inside defer
testNestedDeferLocalControl :: fn(log: Ptr(Log)) {
    defer {
        defer {
            unsafe { log.push(302) }
        }
        k := 0i64
        while k < 5 {
            k = k + 1
            if k == 2 {
                break
            }
        }
        f := fn() -> i64 { return 300 + k }
        unsafe { log.push(f()) }
    }
    unsafe { log.push(301) }
}

// 5. Defer + last-use drop interleaving across nested scopes and early return:
//    - `unused_by_defer` drops eagerly at its last use BEFORE any defer runs!
//    - `a` and `b` are referenced by their respective defers, so they stay live until those defers run,
//      then drop immediately after each defer in exact LIFO order: defer(b) -> drop(b) -> defer(a) -> drop(a)!
testDeferDropInterleaving :: fn(log: Ptr(Log), early: bool) {
    a := Tracker.new(1, log)
    defer {
        unsafe { log.push(a.id * 10) }
    }
    {
        eager := Tracker.new(9, log)
        _ = peek(eager)
        // `eager` has no defer referencing it -> drops (9) right here, BEFORE 50!
        unsafe { log.push(50) }

        b := Tracker.new(2, log)
        defer {
            unsafe { log.push(b.id * 10) }
        }
        if early {
            return
        }
        unsafe { log.push(60) }
    }
    unsafe { log.push(70) }
}

// 6. Defer consuming an owned `@drop` value via `move` (no double drop on either normal or early return!)
testDeferConsumesDrop :: fn(log: Ptr(Log), early: bool) {
    t := Tracker.new(44, log)
    defer consume(move t)
    unsafe { log.push(40) }
    if early {
        return
    }
    unsafe { log.push(41) }
}

// 7. Last-use drop soundness with closures capturing an owned value:
//    closure borrows `t`, so `t` stays alive through `f()` and drops immediately after `f()` (before 80)!
testClosureExtendsLastUse :: fn(log: Ptr(Log)) -> i64 {
    t := Tracker.new(77, log)
    f := fn() -> i64 { return t.id }
    r := f()
    unsafe { log.push(80) }
    return r
}

main :: fn() -> i64 {
    log := Log.new()
    lp := Ptr.of(&log)

    // 1. Returns 20; defers saw late value x=20 in LIFO order: 22, 21
    assert(testDeferLifoAndLateEval(lp) == 20)
    assert(log.len == 2usize && log.items[0] == 22 && log.items[1] == 21)

    // 2. Trailing block value returns 7; defer saw v=7 and logged 70
    log.len = 0usize
    assert(testBlockValueBeforeDefer(lp) == 7)
    assert(log.len == 1usize && log.items[0] == 70)

    // 3. Loop defer runs on continue (101) and break (102); labeled block defer runs on break@done (200)
    log.len = 0usize
    assert(testLoopAndLabeledDefer(lp) == 55)
    assert(log.len == 3usize && log.items[0] == 101 && log.items[1] == 102 && log.items[2] == 200)

    // 4. Nested defer + local break + closure return: 301, 302 (from 300+2), 302 (inner defer)
    log.len = 0usize
    testNestedDeferLocalControl(lp)
    assert(log.len == 3usize && log.items[0] == 301 && log.items[1] == 302 && log.items[2] == 302)

    // 5a. Normal exit: eager(9) -> 50 -> 60 -> defer(b:20) -> drop(b:2) -> 70 -> defer(a:10) -> drop(a:1)
    log.len = 0usize
    testDeferDropInterleaving(lp, false)
    assert(log.len == 8usize)
    assert(log.items[0] == 9 && log.items[1] == 50 && log.items[2] == 60 && log.items[3] == 20)
    assert(log.items[4] == 2 && log.items[5] == 70 && log.items[6] == 10 && log.items[7] == 1)

    // 5b. Early return: eager(9) -> 50 -> defer(b:20) -> drop(b:2) -> defer(a:10) -> drop(a:1)
    log.len = 0usize
    testDeferDropInterleaving(lp, true)
    assert(log.len == 6usize)
    assert(log.items[0] == 9 && log.items[1] == 50 && log.items[2] == 20)
    assert(log.items[3] == 2 && log.items[4] == 10 && log.items[5] == 1)

    // 6a. Defer move-consumes `@drop` (normal): 40 -> 41 -> 44 (dropped once!)
    log.len = 0usize
    testDeferConsumesDrop(lp, false)
    assert(log.len == 3usize && log.items[0] == 40 && log.items[1] == 41 && log.items[2] == 44)

    // 6b. Defer move-consumes `@drop` (early return): 40 -> 44 (dropped once!)
    log.len = 0usize
    testDeferConsumesDrop(lp, true)
    assert(log.len == 2usize && log.items[0] == 40 && log.items[1] == 44)

    // 7. Closure capture extends last-use lifetime through `f()`, then drops 77 BEFORE 80
    log.len = 0usize
    assert(testClosureExtendsLastUse(lp) == 77)
    assert(log.len == 2usize && log.items[0] == 77 && log.items[1] == 80)

    return 42
}
"#;
    assert_eq!(run_with_std(src, &[]), Ok(Value::Int(42)));
}

/// An exported symbol is the name as written: no module path or suffix, whichever module it is in.
#[test]
fn an_export_in_another_module_keeps_its_bare_name() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    fe.add_file(app, "other.dk", "use std.core.base\n@export(.c) { dark_add :: fn(a: i32, b: i32) -> i32 = a + b }\n".to_owned());
    let src = "use std.core.base\nuse .other.{ dark_add }\nmain :: fn() -> i32 = dark_add(1, 2)\n";
    let file = fe.add_file(app, "main.dk", src.to_owned());
    fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let built = lower(&mut fe, &[main]);
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");
    let text = built.expect("lowers").built.text();
    assert!(text.contains("func.func @dark_add("), "{text}");
}

#[test]
fn types_of_one_name_in_two_modules_are_two_types_to_compile_time_code() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    // `other`'s `Pt` holds a function, so what holds it doesn't compare; this file's `Pt` is a number
    fe.add_file(app, "other.dk", "use std.core.base\nPt :: struct { f: fn(_: i64) -> i64 }\nHolder :: struct { p: Pt }\n".to_owned());
    let src = "use std.core.base\nuse .other.{ Holder }\nPt :: struct { x: i64 }\nGood :: struct { p: Pt }\n\
        compares :: fn(a: Good, b: Holder) -> bool {\n    x := a == a\n    y := b == b\n    return x\n}\n\
        main :: fn() -> i64 {\n    a := Good.{ p = Pt.{ x = 1 } }\n    if !(a == a) { return 1 }\n    return 0\n}\n";
    let file = fe.add_file(app, "main.dk", src.to_owned());
    fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
    let compares = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "compares")
        })
        .expect("compares");
    let _ = lower(&mut fe, &[compares]);
    let report = consumer.take();
    assert!(report.contains("no `==` takes Holder and Holder"), "{report}");
    assert!(!report.contains("takes Good"), "{report}");
}

#[test]
fn one_type_info_serves_a_static_type_and_a_type_that_is_a_value() {
    // `sizeBoth` takes its type as a value, so both forms look the record up while it runs; `main` names the type
    let src = "use std.core.reflection.{ TypeInfo, typeInfo }\n\
        sizeBoth :: fn(t: type) -> usize = t.Info.size + typeInfo(t).size\n\
        A :: sizeBoth(i32)\n\
        main :: fn() -> i64 {\n    if A != 8 { return 1 }\n    if typeInfo(u8).size != 1 { return 2 }\n    return 0\n}\n";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_type_record_where_it_lies_is_a_type_again() {
    // `sizes` goes from a type to its record and back; `parts` does the same through each member's record pointer
    let src = r#"
Pt :: struct { x: i64, y: u8 }

sizes :: fn(t: type) -> usize {
    same := t.Info.asType()
    n: usize = same.Info.size
    return n
}

parts :: fn(t: type) -> usize {
    n: usize = 0
    match t.Info.detail {
        .some(d) => {
            match unsafe { d.* } {
                .record(r) => {
                    for m in r.members {
                        part := unsafe { m.type.asType() }
                        n += part.Info.size
                    }
                }
                _ => {}
            }
        }
        .none => {}
    }
    return n
}

A :: sizes(i64)
B :: parts(Pt)

main :: fn() -> i64 {
    if A != 8 { return 1 }
    if B != 9 { return 2 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_type_info_call_is_a_constant_like_the_member_form() {
    let src = r#"
use std.core.reflection.{ TypeInfo, typeInfo }

Pt :: struct { x: i64, y: u8 }
B :: typeInfo(i64).size
C :: typeInfo(Pt).size
N :: typeInfo(Pt).name
F :: typeInfo(i64).flags.signed
D :: typeInfo(Pt).detail
arr: FixedArray(u8, typeInfo(u32).size) = undefined

main :: fn() -> i64 {
    if B != 8 { return 1 }
    if C != 16 { return 2 }
    if N != "Pt" { return 3 }
    if !F { return 4 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_dollar_dollar_argument_is_baked_when_known_and_passed_otherwise() {
    // each parameter on its own, beside ordinary ones
    let mixed = r#"
Pt :: struct { x: i64, y: i64 }
pick :: fn(p: Pt, $$a: i64, b: i64, $$c: i64) -> i64 = p.x + a * 100 + b * 10 + c

K :: 3

run :: fn(v: i64) -> i64 {
    w := v + 1
    p := Pt.{ x = 1000, y = 0 }
    r := pick(p, v, 1, K)       // a at run time, c baked
    s := pick(p, K - 1, v, w)   // a baked, c at run time
    return r * 10000 + s
}

main :: fn() -> i64 {
    // r = 1000 + 500 + 10 + 3 = 1513 ; s = 1000 + 200 + 50 + 6 = 1256
    if run(5) != 15131256 { return run(5) }
    return 0
}
"#;
    assert_eq!(run(mixed, &[]).unwrap(), Value::Int(0));
    // from inside a baked function, with constants, operators, and `#run`
    let nested = r#"
add :: fn($$a: i64, $$b: i64) -> i64 = a * 10 + b
K :: 3
wrap :: fn($n: i64, $$m: i64) -> i64 = add(n, m) + add(m, K) + add(-K, (K + 1) * 2)
run :: fn(v: i64) -> i64 = wrap(2, v)
main :: fn() -> i64 {
    // add(2, 5)=25, add(5, 3)=53, add(-3, 8)=-22
    if run(5) != 56 { return run(5) }
    c :: #run add(1, 2)
    if c != 12 { return 99 }
    return 0
}
"#;
    assert_eq!(run(nested, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_dollar_parameter_refuses_a_run_time_value() {
    let src = "twice :: fn($n: i64) -> i64 = n * 2\nmain :: fn(x: i64) -> i64 = twice(x)\n";
    let (result, report) = lowered_reporting(src);
    assert!(result.is_err() || !report.is_empty());
    assert!(report.contains("x isn't known at compile time"), "{report}");
}

#[test]
fn compile_time_code_has_one_record_for_a_type() {
    // `back` writes `i32`'s record into its code and looks it up from a type that is a value: one address
    let src = r#"
back :: fn(t: type) -> bool {
    n: i64 = 0
    if Ptr.of(i32.Info) == Ptr.of(t.Info) { n += 1 }
    if unsafe { Ptr.of(i32.Info).*.asType() }.Info.size == 4 { n += 1 }
    return n == 2
}

B :: #run back(i32)

// the same fields, and still two types with two records
First :: struct { x: i64, y: u8 }
Second :: struct { x: i64, y: u8 }
apart :: fn(s: type, t: type) -> bool = Ptr.of(s.Info) != Ptr.of(t.Info)
APART :: #run apart(First, Second)
KEPT :: #run Ptr.of(i32.Info)

main :: fn() -> i64 {
    if !B { return 2 }
    if !APART || Ptr.of(First.Info) == Ptr.of(Second.Info) { return 4 }
    // a record pointer a `#run` returned is the program's record of that type
    if KEPT != Ptr.of(i32.Info) { return 3 }
    return 0
}
"#;
    assert_eq!(run(&format!("use std.core.reflection.{{ TypeInfo }}\n{src}"), &[]).unwrap(), Value::Int(0));
}

#[test]
fn types_that_look_alike_are_never_equal() {
    let src = r#"
use std.core.reflection.{ TypeInfo }
use std.core.option.{ Option }

First :: struct { x: i64, y: u8 }
Second :: struct { x: i64, y: u8 }
Swapped :: struct { y: u8, x: i64 }
Renamed :: struct { a: i64, b: u8 }
Newtype :: struct { x: i64 }
Red :: enum { none, one(i64) }
Blue :: enum { none, one(i64) }
Wrap :: struct($T: type) { value: T }
Alias :: First

// while compiling: as `type` values, and by the addresses of their records
apartNow :: fn(s: type, t: type) -> bool = s != t && Ptr.of(s.Info) != Ptr.of(t.Info)
sameNow :: fn(s: type, t: type) -> bool = s == t && Ptr.of(s.Info) == Ptr.of(t.Info)
// two records, and one description of the members behind both
shared :: fn(s: type, t: type) -> bool {
    match s.Info.detail {
        .some(a) => {
            match t.Info.detail {
                .some(b) => { return a == b && Ptr.of(s.Info) != Ptr.of(t.Info) }
                .none => { return false }
            }
        }
        .none => { return false }
    }
}
SHARED :: #run shared(First, Second)
UNSHARED :: #run shared(First, Swapped)

// while running
apartLater :: fn($S: type, $T: type) -> bool = Ptr.of(S.Info) != Ptr.of(T.Info)
// the same of the types of two values: how a tuple's type is named here
apartValues :: fn(a: $A, b: $B) -> bool = Ptr.of(A.Info) != Ptr.of(B.Info)

APART0 :: #run apartNow(First, Second)
APART1 :: #run apartNow(First, Swapped)
APART2 :: #run apartNow(First, Renamed)
APART6 :: #run apartNow(i64, u64)
APART7 :: #run apartNow(i32, f32)
APART8 :: #run apartNow(Newtype, i64)
APART9 :: #run apartNow(Red, Blue)
APART10 :: #run apartNow(Wrap(First), Wrap(Second))
APART11 :: #run apartNow(Wrap(i64), Wrap(u64))
APART12 :: #run apartNow(Option(i32), Option(u32))
APART13 :: #run apartNow(FixedArray(i32, 3), FixedArray(i32, 4))
APART14 :: #run apartNow(Ptr(First), Ptr(Second))
SAME0 :: #run sameNow(First, Alias)
SAME1 :: #run sameNow(Wrap(i64), Wrap(i64))

main :: fn() -> i64 {
    if !APART0 { return 100 }
    if !apartLater(First, Second) { return 200 }
    if !APART1 { return 101 }
    if !apartLater(First, Swapped) { return 201 }
    if !APART2 { return 102 }
    if !apartLater(First, Renamed) { return 202 }
    if !APART6 { return 106 }
    if !apartLater(i64, u64) { return 206 }
    if !APART7 { return 107 }
    if !apartLater(i32, f32) { return 207 }
    if !APART8 { return 108 }
    if !apartLater(Newtype, i64) { return 208 }
    if !APART9 { return 109 }
    if !apartLater(Red, Blue) { return 209 }
    if !APART10 { return 110 }
    if !apartLater(Wrap(First), Wrap(Second)) { return 210 }
    if !APART11 { return 111 }
    if !apartLater(Wrap(i64), Wrap(u64)) { return 211 }
    if !APART12 { return 112 }
    if !apartLater(Option(i32), Option(u32)) { return 212 }
    if !APART13 { return 113 }
    if !apartLater(FixedArray(i32, 3), FixedArray(i32, 4)) { return 213 }
    if !APART14 { return 114 }
    if !apartLater(Ptr(First), Ptr(Second)) { return 214 }
    if !SAME0 { return 300 }
    if apartLater(First, Alias) { return 400 }
    if !SAME1 { return 301 }
    if apartLater(Wrap(i64), Wrap(i64)) { return 401 }
    if !SHARED || UNSHARED { return 600 }
    pair := (1i64, 2u8)
    if !apartValues(First.{ x = 1, y = 2 }, pair) { return 500 }
    if !apartValues(pair, (2u8, 1i64)) { return 501 }
    if !apartValues(pair, (x = 1i64, y = 2u8)) { return 502 }
    if !apartValues((x = 1i64, y = 2u8), (a = 1i64, b = 2u8)) { return 503 }
    if apartValues(pair, (3i64, 4u8)) { return 504 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn types_of_one_name_and_shape_in_two_modules_are_never_equal() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    fe.add_file(app, "other.dk", "Pt :: struct { x: i64, y: u8 }\nHolder :: struct { p: Pt }\n".to_owned());
    let src = r#"
use std.core.base
use std.core.reflection.{ TypeInfo }
other :: use .other

// `other` has a `Pt` and a `Holder` of the same names and fields: their records hold the same bytes
Pt :: struct { x: i64, y: u8 }
Holder :: struct { p: Pt }

apartNow :: fn(s: type, t: type) -> bool = s != t && Ptr.of(s.Info) != Ptr.of(t.Info)
PTS :: #run apartNow(Pt, other.Pt)
HOLDERS :: #run apartNow(Holder, other.Holder)

main :: fn() -> i64 {
    if !PTS { return 1 }
    if !HOLDERS { return 2 }
    if Ptr.of(Pt.Info) == Ptr.of(other.Pt.Info) { return 3 }
    if Ptr.of(Holder.Info) == Ptr.of(other.Holder.Info) { return 4 }
    if Pt.Info.name != other.Pt.Info.name || Pt.Info.size != other.Pt.Info.size { return 5 }
    return 0
}
"#;
    let file = fe.add_file(app, "main.dk", src.to_owned());
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done), "{}", consumer.take());
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("a main");
    let lowered = lower(&mut fe, &[main]).unwrap_or_else(|e| panic!("{e}\n{}", consumer.take()));
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).expect("loads");
    assert_eq!(vm.call(&lowered.roots[0].1, &[]), Ok(Value::Int(0)));
}

#[test]
fn a_trait_asked_about_a_type_is_a_bool_in_a_body() {
    // `PartialEq` has a parameter with a default (`Self`): where a `bool` is wanted, `PartialEq(T)` asks about `T`
    let src = r#"
Test :: struct { a: i32, b: f32 }
Opaque :: struct { f: fn(_: i64) -> i64 }

asks :: fn($T: type) -> i64 = if PartialEq(T) { 1 } else { 0 }

main :: fn() -> i64 {
    if !PartialEq(Test) { return 1 }
    if PartialEq(Opaque) { return 2 }
    if PartialEq(Test).to(i64) != 1 { return 3 }
    if asks(Test) != 1 || asks(Opaque) != 0 { return 4 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_constant_asking_a_trait_about_a_type_is_a_bool() {
    let src = r#"
Test :: struct { a: i32, b: f32 }
Opaque :: struct { f: fn(_: i64) -> i64 }

YES :: PartialEq(Test)
NO :: PartialEq(Opaque)
BOTH :: PartialEq(i64) && !PartialEq(Opaque)

main :: fn() -> i64 {
    if !YES { return 1 }
    if NO { return 2 }
    if !BOTH { return 3 }
    if YES.to(i64) != 1 { return 4 }
    k :: PartialEq(i64)
    if !k { return 5 }
    j :: PartialEq(Opaque)
    if j { return 6 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn an_unnamed_struct_takes_its_type_from_what_it_spreads() {
    // alone, nested, of a generic struct, as an argument to a function of a named type and of a generic one
    let body = r#"
Test :: struct { a: i32, b: f32 }
Wrap :: struct($T: type) { v: T, n: i32 }

take :: fn(t: Test) -> i32 = t.a
same :: fn(x: $T) -> T = x

main :: fn() -> i64 {
    a := Test.{ a = 3, b = 5.0 }
    b := .{ b = 2.0, ..a }
    if b.a != 3 || b.b != 2.0 { return 1 }
    if a.b != 5.0 { return 2 }
    c := .{ ..b }
    if c.a != 3 || c.b != 2.0 { return 3 }
    d := .{ a = 9, ..(.{ b = 1.0, ..a }) }
    if d.a != 9 || d.b != 1.0 { return 4 }
    w := Wrap(i64).{ v = 7, n = 1 }
    x := .{ n = 2, ..w }
    if x.v != 7 || x.n != 2 { return 5 }
    if take(.{ a = 4, ..a }) != 4 { return 6 }
    e := same(.{ a = 8, ..a })
    if e.a != 8 { return 7 }
    return 0
}
"#;
    assert_eq!(run(body, &[]).unwrap(), Value::Int(0));
    // in constants, which are read while compiling
    let constants = r#"
Test :: struct { a: i32, b: f32 }
A :: Test.{ a = 3, b = 5.0 }
B :: .{ b = 2.0, ..A }
C :: Test.{ a = 8, ..B }
OK :: B.a == 3 && B.b == 2.0 && C.a == 8 && C.b == 2.0
main :: fn() -> i64 {
    if !OK { return 1 }
    return 0
}
"#;
    assert_eq!(run(constants, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_run_in_a_generic_function_with_ordinary_parameters() {
    // `T` declared each way, with an ordinary parameter beside it: as a statement and as a local's value
    let src = r#"
use std.core.mem.{ sizeOf }

Box :: struct($T: type) { v: T }

explicit :: fn(x: i64, $T: type) -> i64 {
    #run assert(sizeOf(T) == 4)
    n := #run sizeOf(T)
    return x + n.to(i64)
}
fromValue :: fn(x: $T) -> i64 {
    #run assert(sizeOf(T) == 4)
    n := #run sizeOf(T)
    return n.to(i64)
}
fromInside :: fn(x: Box($T)) -> i64 {
    #run assert(sizeOf(T) == 4)
    n := #run sizeOf(T)
    return n.to(i64)
}
extend Box($T) {
    size :: fn(self) -> i64 {
        #run assert(sizeOf(T) > 0)
        n := #run sizeOf(T)
        return n.to(i64)
    }
}

main :: fn() -> i64 {
    if explicit(10, i32) != 14 { return 1 }
    if fromValue(1i32) != 4 { return 2 }
    if fromInside(Box(i32).{ v = 1 }) != 4 { return 3 }
    if Box(i32).{ v = 1 }.size() != 4 || Box(u8).{ v = 1 }.size() != 1 { return 4 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_some_function_parameter_introduces_its_result_type() {
    let src = r#"
Maybe :: enum($T) { some(T), none }

extend Maybe($T) {
    map :: fn($mode self, f: some fn(val: mode T) -> $U) -> Maybe(U) = match self {
        .some(v) => .some(f(v)),
        .none => .none
    }
}

main :: fn() -> i64 {
    o: Maybe(i32) = .some(3)
    p := o.map { |v| v.to(i64) + 1 }
    return match p { .some(v) => v, .none => 0 }
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(4));
}

#[test]
fn an_extension_sees_the_parameters_of_the_traits_it_conforms_to() {
    // the argument written or the default, in a signature and a body, of a generic extension, of a trait declared later
    let src = r#"
Test :: struct { a: i32 }
Wrap :: struct($T: type) { v: T }

// the argument written
extend Test: PartialEq(i32) {
    eq :: fn(in self, other: in Rhs) -> bool {
        n: Rhs = other
        return self.a == n
    }
}

// a generic extension: `Rhs` is `Self`, per instance
extend Wrap($T): PartialEq where PartialEq(T) {
    eq :: fn(in self, other: in Rhs) -> bool {
        o: Rhs = other
        return self.v.eq(o.v)
    }
}

// a trait declared after what extends it, with two parameters, one by default
extend Test: Joins(i64) {
    join :: fn(self, other: Other) -> Out = self.a.to(i64) + other
}
Joins :: trait($Other: type, $Out: type = Other) {
    join :: fn(self, other: Other) -> Out
}

main :: fn() -> i64 {
    t := Test.{ a = 3 }
    if !t.eq(3i32) { return 1 }
    w := Wrap(i64).{ v = 4 }
    x := Wrap(i64).{ v = 4 }
    if !w.eq(x) { return 2 }
    if t.join(10) != 13 { return 3 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_generic_types_own_eq_beats_the_structural_one() {
    let src = r#"
Wrap :: struct($T: type) { v: T }

extend Wrap($T): PartialEq where PartialEq(T) {
    eq :: fn(in self, other: in Self) -> bool = false
}

main :: fn() -> i64 {
    w := Wrap(i64).{ v = 4 }
    x := Wrap(i64).{ v = 4 }
    if w == x { return 1 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_trait_written_as_a_function_is_a_value_too() {
    // `Copy` is a `fn.trait`
    let src = "use std.core.reflection.{ TypeInfo }\nPoint :: struct { x: i32 }\n\
        copies :: fn(t: type) -> bool = t.Info.satisfies(Copy)\nYES :: #run copies(Point)\n\
        main :: fn() -> i64 {\n    if !YES { return 1 }\n    return 0\n}\n";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn every_enum_has_a_tag_and_a_plain_one_comes_back_from_it() {
    let src = r#"
Color :: enum: u8 { red, green = 5, blue }
Shape :: enum { empty, circle(f64), rect(f64, f64) }
Err :: enum: i32 { bad = -2, ok = 0 }

main :: fn() -> i64 {
    if Color.green.tag() != 5u8 { return 1 }
    if Color.blue.tag() != 6u8 { return 2 }
    if Shape.rect(1.0, 2.0).tag() != 2u8 { return 3 }
    s := Shape.circle(1.0)
    if s.tag() != 1u8 { return 4 }
    if Err.bad.tag() != -2i32 { return 5 }
    n: u8 = 6
    if !(Color.from(n) is .some(.blue)) { return 6 }
    if !(Color.from(1u8) is .none) { return 7 }
    if !(Err.from(-2i32) is .some(.bad)) { return 8 }
    c := unsafe { Color.fromUnchecked(5u8) }
    if c != .green { return 9 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
    // layouts that store no tag, generic enums, constants, reflection's values, a type's own `tag`
    let layouts = r#"
use std.core.reflection.{ TypeInfo, TypeDetail }

Color :: enum: u8 { red, green = 5, blue }
Only :: enum { one }
Wrap :: enum { it(i64) }
@repr(packed) Small :: enum { none, flag(bool) }
Gen :: enum($T: type) { nothing, thing(T) }
Own :: enum { a, b }
extend Own { tag :: fn(self) -> i64 = 99 }

KNOWN :: Color.blue.tag()
RAN :: #run Color.green.tag()

// the written values reach reflection too
values :: fn(t: type) -> i64 {
    n: i64 = 0
    match t.Info.detail {
        .some(d) => {
            match unsafe { d.* } {
                .variants(info) => { for v in info.variants { n = n * 10 + v.value } }
                _ => {}
            }
        }
        .none => {}
    }
    return n
}
VALUES :: #run values(Color)

main :: fn() -> i64 {
    if KNOWN != 6u8 || RAN != 5u8 { return 1 }
    if VALUES != 56 { return 2 }
    if Only.one.tag() != 0u8 { return 3 }
    if Wrap.it(4).tag() != 0u8 { return 4 }
    a: Small = .flag(true)
    b: Small = .none
    if a.tag() != 1u8 || b.tag() != 0u8 { return 5 }
    g: Gen(i64) = .thing(3)
    if g.tag() != 1u8 { return 6 }
    o: Option(i64) = .some(1)
    p: Option(i64) = .none
    if o.tag() == p.tag() { return 7 }
    if Own.b.tag() != 99 { return 8 }
    if !(Only.from(0u8) is .some(.one)) { return 9 }
    return 0
}
"#;
    assert_eq!(run(layouts, &[]).unwrap(), Value::Int(0));
}

#[test]
fn an_enum_that_stores_nothing_is_passed_and_matched() {
    let src = "Only :: enum { one }\ntake :: fn(o: Only) -> i64 = if o is .one { 0 } else { 1 }\n\
        main :: fn() -> i64 {\n    x: Only = .one\n    return take(x) + take(.one)\n}\n";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn an_enum_backed_by_a_value_gives_it_and_comes_back_from_it() {
    for (src, what) in [
        (r#"
Planet :: enum: str { mercury = "Mercury", venus, earth }

main :: fn() -> i64 {
    if Planet.mercury.raw() != "Mercury" { return 1 }
    if Planet.venus.raw() != "venus" { return 2 }
    if Planet.earth.tag() != 2u8 { return 3 }
    if !(Planet.from("venus") is .some(.venus)) { return 4 }
    if !(Planet.from("pluto") is .none) { return 5 }
    p: Planet = .earth
    if p.raw() != "earth" { return 6 }
    return 0
}
"#, "str"),
        (r#"
Key :: enum: char { quit = 'q', help = '?' }
Flag :: enum: bool { off = false, on = true }
Status :: enum: u16 { ok = 200, notFound = 404 }

main :: fn() -> i64 {
    if Key.quit.tag() != 113u8 { return 1 }
    if Key.help.raw() != '?' { return 2 }
    if !(Key.from('q') is .some(.quit)) { return 3 }
    if !(Key.from('z') is .none) { return 4 }
    if !Flag.on.raw() || Flag.off.raw() { return 5 }
    if !(Flag.from(true) is .some(.on)) { return 6 }
    if Status.notFound.raw() != 404u16 { return 7 }
    if !(Status.from(200u16) is .some(.ok)) { return 8 }
    return 0
}
"#, "char, bool, integer"),
        (r#"
Rgb :: struct { r: u8, g: u8, b: u8 }
Color :: enum: Rgb {
    red = Rgb.{ r = 255, g = 0, b = 0 },
    green = Rgb.{ r = 0, g = 255, b = 0 },
}

main :: fn() -> i64 {
    c: Color = .green
    v := c.raw()
    if v.g != 255 || v.r != 0 { return 1 }
    if Color.red.tag() != 0u8 { return 2 }
    if !(Color.from(Rgb.{ r = 255, g = 0, b = 0 }) is .some(.red)) { return 3 }
    if !(Color.from(Rgb.{ r = 1, g = 2, b = 3 }) is .none) { return 4 }
    return 0
}
"#, "struct"),
        (r#"
Planet :: enum: str { mercury, venus }
NAME :: #run Planet.venus.raw()
finds :: fn(s: str) -> bool = Planet.from(s) is .some(.venus)
FOUND :: #run finds("venus")

describe :: fn(p: Planet) -> i64 = match p { .mercury => 1, .venus => 2 }

main :: fn() -> i64 {
    if NAME != "venus" { return 1 }
    if !FOUND { return 2 }
    if describe(.venus) != 2 { return 3 }
    if Planet.mercury == Planet.venus { return 4 }
    return 0
}
"#, "at compile time"),
    ] {
        assert_eq!(run(src, &[]).unwrap(), Value::Int(0), "{what}");
    }
}

#[test]
fn an_enum_value_that_wont_do_is_reported() {
    for (decl, code) in [
        ("R :: struct { r: u8 }\nE :: enum: R { a }", "E343"),
        ("E :: enum: str { x = \"a\", y = \"a\" }", "E344"),
        ("E :: enum: u8 { a = 1, b = 1 }", "E344"),
        ("E :: enum: char { q(i64) = 'q' }", "E345"),
        ("E :: enum: bool { a = 3 }", "E346"),
        ("E :: enum { a = \"x\" }", "E346"),
        ("@repr(open) E :: enum: str { a }", "E347"),
    ] {
        let src = format!("use std.core.option.{{ Option }}\n{decl}\nmain :: fn() -> i64 {{\n    x: Option(E) = .none\n    return 0\n}}\n");
        let (_, report) = lowered_reporting(&src);
        assert!(report.contains(code), "{decl}: expected {code}\n{report}");
    }
}

#[test]
fn a_string_is_compared_while_compiling() {
    // a function loaded earlier and only declared later is still known to be pure
    let src = "same :: fn(a: str) -> bool = a == \"venus\"\nS :: #run same(\"venus\")\nT :: #run same(\"mars\")\n\
        main :: fn() -> i64 = if S && !T { 0 } else { 1 }\n";
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn an_enum_names_counts_lists_and_converts_its_variants() {
    let src = r#"
Color :: enum { red, green, blue }
Status :: enum: u16 { ok = 200, notFound = 404 }
Planet :: enum: str { mercury = "Mercury", venus }
Shape :: enum { empty, circle(f64) }

main :: fn() -> i64 {
    if Color.green.name() != "green" { return 1 }
    if Shape.circle(1.0).name() != "circle" || Shape.empty.name() != "empty" { return 2 }
    if Color.count() != 3 { return 3 }
    all := Color.all()
    n: u32 = 0
    for c in all { n = n * 10 + c.to(u32) + 1 }
    if n != 123 { return 4 }
    if all[2] != .blue { return 5 }
    if Status.notFound.to(u32) != 404u32 { return 6 }
    wide: i64 = Status.ok.to()
    if wide != 200 { return 7 }
    if !(Status.ok.to(u8, .try) is .ok(200)) { return 8 }
    if !(Status.notFound.to(u8, .try) is .err(_)) { return 9 }
    if Planet.mercury.to(str) != "Mercury" { return 10 }
    if Planet.mercury.name() != "mercury" { return 11 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
    // at compile time, as an array length, and a type's own methods in their place
    let more = r#"
Color :: enum { red, green }
N :: Color.count()
named :: fn() -> bool = Color.green.name() == "green"
S :: #run named()

Own :: enum { one, two }
extend Own {
    name :: fn(self) -> i64 = 7
    to :: fn(self, $U: type) -> U = 5
}

main :: fn() -> i64 {
    xs: FixedArray(i64, Color.count()) = [1, 2]
    if N != 2 || !S || xs[1] != 2 { return 1 }
    if Own.two.name() != 7 || Own.two.to(i64) != 5 { return 2 }
    return 0
}
"#;
    assert_eq!(run(more, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_case_path_has_its_variants_tag() {
    let src = r#"
Shape :: enum { empty, circle(f64), square(f64) }
Msg :: enum: u16 { quit = 10, text(i64) = 20, other }
Color :: enum { red, green }

circle :: fn() -> u8 = (\Shape.circle).tag()
C :: #run circle()

main :: fn() -> i64 {
    if (\Shape.empty).tag() != 0u8 { return 1 }
    if (\Shape.square).tag() != Shape.square(2.0).tag() { return 2 }
    p := \Msg.text
    if p.tag() != 20u16 || (\Msg.other).tag() != 21u16 { return 3 }
    if (\Color.green).tag() != Color.green.tag() { return 4 }
    if C != 1u8 || (\Option(i64).some).tag() != Option(i64).some(4).tag() { return 5 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn an_ir_snippet_takes_a_constant_as_an_attribute() {
    for src in [
        r##"
konst :: fn($v: i64) -> i64 {
    return #ir(#v = v) -> i64 {
        %c = "arith.constant"() <{value = #v}> : () -> i64
        scf.yield %c : i64
    }
}
main :: fn() -> i64 = konst(40) + konst(2) - 42
"##,
        r##"
N :: 5
main :: fn() -> i64 {
    r: i64 = #ir(#v = N * 8 + 2) -> i64 {
        %c = "arith.constant"() <{value = #v}> : () -> i64
        scf.yield %c : i64
    }
    return r - 42
}
"##,
        r##"
konst :: fn($v: i64) -> i64 {
    return #ir(#v = v) -> i64 {
        %c = "arith.constant"() <{value = #v}> : () -> i64
        scf.yield %c : i64
    }
}
R :: #run konst(7)
main :: fn() -> i64 = R - 7
"##,
        r##"
konst :: fn($v: bool) -> bool {
    return #ir(#v = v) -> bool {
        %c = "arith.constant"() <{value = #v}> : () -> i1
        scf.yield %c : i1
    }
}
main :: fn() -> i64 = if konst(true) && !konst(false) { 0 } else { 1 }
"##,
    ] {
        assert_eq!(run(src, &[]).unwrap(), Value::Int(0), "{src}");
    }
    // what is only known at run time can't be one
    for src in [
        r##"
main :: fn() -> i64 {
    x := 3i64
    r: i64 = #ir(#v = x) -> i64 {
        %c = "arith.constant"() <{value = #v}> : () -> i64
        scf.yield %c : i64
    }
    return r
}
"##,
        r##"
main :: fn() -> i64 {
    x := 3i64
    r: i64 = #ir(#v = x + 1) -> i64 {
        %c = "arith.constant"() <{value = #v}> : () -> i64
        scf.yield %c : i64
    }
    return r
}
"##,
        r##"
f :: fn(x: i64) -> i64 {
    r: i64 = #ir(#v = x) -> i64 {
        %c = "arith.constant"() <{value = #v}> : () -> i64
        scf.yield %c : i64
    }
    return r
}
main :: fn() -> i64 = f(1)
"##,
    ] {
        let (_, report) = lowered_reporting(src);
        assert!(report.contains("E348"), "{src}\n{report}");
    }
}

#[test]
fn an_ir_snippet_from_parsed_code_is_lowered() {
    // its nodes are in the parsed text, not in the function's file
    let src = r##"
use std.core.ptr.{ Ptr }
use std.core.syntax.{ Code }
use.syntax std.core.syntax

build :: fn.code() -> Code = Code.parse(#"#ir(%p = ptr) -> () { "llvm.intr.prefetch"(%p) <{rw = 0 : i32, hint = 2 : i32, cache = 1 : i32}> : (!llvm.ptr) -> () }"#)
hint :: fn(ptr: Ptr(i64)) {
    #insert(build())
}
main :: fn() -> i64 {
    x: i64 = 0
    hint(Ptr.of(x))
    return 0
}
"##;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_function_that_can_end_without_its_result_is_reported() {
    let main = "main :: fn() -> i64 = 0\n";
    for body in [
        "y := x",
        "x",
        "if x > 0 { return 1 }",
        "if x > 0 { return 1 } else { y := x }",
        "while x > 0 { return 1 }",
        "while true { if x > 0 { break } }",
        "for { if x > 0 { break } }",
    ] {
        let (_, report) = lowered_reporting(&format!("main :: fn() -> i64 = f(1)\nf :: fn(x: i64) -> i64 {{\n    {body}\n}}\n"));
        assert!(report.contains("E349"), "{body}\n{report}");
    }
    // every way through returns, or never gets to the end
    for body in [
        "return x",
        "if x > 0 { return 1 } else if x < 0 { return 2 } else { return 3 }",
        "while true { if x > 0 { return 1 } }",
        "while true {\n        while x > 0 { break }\n        return 1\n    }",
        "for { if x > 0 { return 1 } }",
        "{ return x }",
        "return x;",
        "if x > 0 { return 1; } else { return 2; };",
        "#if 1 == 2 { return 1 } else { return x }",
    ] {
        let (_, report) = lowered_reporting(&format!("f :: fn(x: i64) -> i64 {{\n    {body}\n}}\n{main}"));
        assert!(!report.contains("E349"), "{body}\n{report}");
    }
}

#[test]
fn arrays_are_equal_when_their_elements_are() {
    let src = r#"
P :: struct { id: FixedArray(u8, 4), n: u32 }
Big :: struct { h: FixedArray(u64, 8) }
F :: struct { v: FixedArray(f64, 2) }
Name :: struct { text: str }

same :: fn() -> bool {
    a: FixedArray(u8, 4) = [1, 2, 3, 4]
    return a == a
}
CT :: #run same()

main :: fn() -> i64 {
    a: FixedArray(u8, 4) = [1, 2, 3, 4]
    b: FixedArray(u8, 4) = [1, 2, 3, 5]
    if !(a == a) || a == b || !(a != b) { return 1 }
    c: FixedArray(i32, 3) = [1, -2, 3]
    d: FixedArray(i32, 3) = [1, -2, 3]
    if c != d { return 2 }
    e: FixedArray(u64, 8) = [1, 2, 3, 4, 5, 6, 7, 8]
    f: FixedArray(u64, 8) = [1, 2, 3, 4, 5, 6, 7, 9]
    if e == f || !(e == e) { return 3 }
    g: FixedArray(bool, 3) = [true, false, true]
    h: FixedArray(bool, 3) = [true, true, true]
    if g == h || g != g { return 4 }
    // floats go element by element: NaN is not itself, -0.0 is 0.0
    nan := 0.0 / 0.0
    x: FixedArray(f64, 2) = [nan, 1.0]
    z: FixedArray(f64, 2) = [0.0, 1.0]
    nz: FixedArray(f64, 2) = [-0.0, 1.0]
    if x == x || !(z == nz) { return 5 }
    s: FixedArray(str, 2) = ["ab", "cd"]
    t: FixedArray(str, 2) = ["ab", "ce"]
    if s == t || !(s == s) { return 6 }
    p := P.{ id = a, n = 7 }
    q := P.{ id = b, n = 7 }
    if p == q || !(p == p) { return 7 }
    if !(Big.{ h = e } == Big.{ h = e }) || Big.{ h = e } == Big.{ h = f } { return 8 }
    if F.{ v = x } == F.{ v = x } { return 9 }
    if !CT { return 10 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
}

#[test]
fn an_ir_spread_that_is_not_a_set_of_attributes_is_reported() {
    for (spread, why) in [
        ("..(fastmth = \"nsz\")", "isn't one"),
        ("..(1, 2)", "no named fields"),
        ("..(fastmath = x)", "run-time value"),
    ] {
        let src = format!(
            "main :: fn() -> i64 {{\n    x := \"nsz\"\n    return #ir({spread}) -> i64 {{\n        \
             %c = arith.constant 1 : i64\n        scf.yield %c : i64\n    }}\n}}\n"
        );
        let (_, report) = lowered_reporting(&src);
        assert!(report.contains("E350") && report.contains(why), "{spread}\n{report}");
    }
}

#[test]
fn a_view_in_a_payload_is_bound_by_is_and_compared() {
    // the binding is stored on the only way to where it is read; `&&`, `||`, `!is` and `while` too
    let src = r#"
E :: enum { s(str), n(i32), pair(str, str) }

len :: fn(x: in E) -> usize {
    if x is .s(v) && v.len() > 1 { return v.len() }
    if x is .s(w) || x is .n(_) { return 100 }
    if x !is .pair(_, _) { return 200 }
    if x is .pair(a, b) { return a.len() * 10 + b.len() }
    return 0
}

main :: fn() -> i64 {
    if len(.s("abc")) != 3 { return 1 }
    if len(.s("a")) != 100 { return 2 }
    if len(.n(5)) != 100 { return 3 }
    if len(.pair("ab", "c")) != 21 { return 4 }
    // a loop whose test binds
    x: E = .s("abcd")
    seen: usize = 0
    while x is .s(v) {
        seen += v.len()
        x = .n(1)
    }
    if seen != 4 { return 5 }
    // as a value, and in an `if` that is one
    yes := x is .n(k) && k == 1
    got := if x is .n(k) { k } else { 0 }
    if !yes || got != 1 { return 6 }
    o: Option(str) = .some("hey")
    if o is .some(t) { if t.len() != 3 { return 7 } } else { return 8 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));
    let eq = r#"
E :: enum { s(str), n(i32), two(str, i32) }

held :: fn(x: in E) -> usize {
    if (\E.s).extract(x) is .some(v) { return v.len() }
    return 0
}

main :: fn() -> i64 {
    if held(.s("ab")) != 2 || held(.n(1)) != 0 { return 1 }
    if E.s("a") != E.s("a") || E.s("a") == E.s("b") { return 2 }
    if E.two("q", 4) != E.two("q", 4) || E.two("q", 4) == E.two("r", 4) { return 3 }
    return 0
}
"#;
    assert_eq!(run(eq, &[]).unwrap(), Value::Int(0));
    // in a counted loop what the condition binds is not one of the loop's running values
    let counted = r#"
use std.core.range
total :: fn(xs: []Option(str), reps: i64) -> usize {
    sum := 0usize
    r := 0i64
    while r < reps {
        for x in xs {
            if x is .some(s) && s.len() > 1 { sum += s.len() }
        }
        r += 1
    }
    return sum
}
main :: fn() -> i64 {
    a: FixedArray(Option(str), 3) = [.some("ab"), .none, .some("cde")]
    return total(a.asView(), 2).to(i64) - 10
}
"#;
    assert_eq!(run(counted, &[]).unwrap(), Value::Int(0));
}

#[test]
fn float_patterns_refutable_for_and_descending_counted_loops() {
    let src = r#"
use std.core.option
use std.core.range

classify :: fn(x: f64) -> i64 {
    return match x {
        -2.5 => 10,
        0.0..=1.0 => 20,
        3.5 => 30,
        _ => 1,
    }
}

main :: fn() -> i64 {
    f := classify(-2.5) + classify(0.5) + classify(3.5) + classify(9.0)
    arr: [4]Option(i64) = [.some(3), .none, .some(7), .none]
    refSum := 0i64
    for .some(v) in arr {
        refSum += v
    }
    descSum := 0i64
    for i in 10i64..0:-2 {
        descSum += i
    }
    descInc := 0i64
    for i in 5i64..=1:-1 {
        descInc += i
    }
    // f = 10 + 20 + 30 + 1 = 61
    // refSum = 3 + 7 = 10
    // descSum = 10 + 8 + 6 + 4 + 2 = 30
    // descInc = 5 + 4 + 3 + 2 + 1 = 15
    return f + refSum + descSum + descInc
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(116));
}

#[test]
fn binding_or_patterns_and_constant_range_patterns() {
    let src = r#"
Shape :: enum {
    square(i64),
    circle(i64),
    rect(i64, i64),
    empty,
}

LOW :: 10i64
HIGH :: 20i64

measure :: fn(s: Shape) -> i64 {
    return match s {
        .square(v) | .circle(v) => v * 2,
        .rect(a, b) => a + b,
        .empty => 0,
    }
}

bucket :: fn(n: i64) -> i64 {
    return match n {
        0..LOW => 1,
        10..=HIGH => 2,
        _ => 3,
    }
}

main :: fn() -> i64 {
    s := measure(.square(5)) + measure(.circle(7)) + measure(.rect(3, 4)) + measure(.empty)
    b := bucket(5) + bucket(10) + bucket(20) + bucket(25)
    // s = 10 + 14 + 7 + 0 = 31; b = 1 + 2 + 2 + 3 = 8 -> 39
    return s + b
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(39));
}

#[test]
fn witness_drop_fn_returns_none_for_pod_and_invokes_drop_for_resource() {
    let src = r#"
use std.core.dyn.{ Witness, FromDyn }
use std.core.mem.{ forget }
use std.core.option
use std.core.ptr.{ Ptr }

Ping :: trait {
    ping :: fn(in self) -> i64
}

Plain :: struct { v: i64 }
extend Plain: Ping {
    ping :: fn(in self) -> i64 = self.v
}

Tracked :: struct: ~Copy {
    sink: Ptr(i64),
    delta: i64,
}
extend Tracked: Ping {
    ping :: fn(in self) -> i64 = self.delta
}
extend Tracked {
    @drop
    drop :: fn(move self) {
        unsafe { self.sink.* = self.sink.* + self.delta }
    }
}

DropBox :: struct {
    data: Ptr(u8),
    dropper: Option(fn(_: Ptr(u8)) -> ()),
}
extend DropBox: FromDyn(Ping) {
    @unsafe
    fromDyn :: fn(data: Ptr(u8), $w: Witness($T, Ping)) -> Self = .{
        data = data,
        dropper = w.dropFn(),
    }
}

main :: fn() -> i64 {
    p := Plain.{ v = 1 }
    pb: DropBox = p
    if pb.dropper is .some(_) { return 1 }
    acc := 0i64
    t := Tracked.{ sink = unsafe { Ptr.of(acc) }, delta = 42 }
    tb: DropBox = t
    if tb.dropper is .some(f) {
        f(tb.data)
    } else {
        return 2
    }
    forget(move t)
    return acc
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(42));
}

#[test]
fn inout_pattern_bindings_mutate_struct_fields_in_place() {
    let src = r#"
Pair :: struct { x: i64, y: i64 }

main :: fn() -> i64 {
    p := Pair.{ x = 10, y = 20 }
    match p {
        Pair.{ x = inout a, y = b } => {
            a += b
        }
    }
    if p is Pair.{ x = inout c, y = _ } {
        c *= 2
    }
    // p.x = (10 + 20) * 2 = 60, p.y = 20 -> 80
    return p.x + p.y
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(80));
}

/// The dead payload of a `.none` is frozen, not left `poison`: LLVM packs it with the tag into one integer store, which `poison`
/// would turn into nothing, leaving whatever the memory held before (an `Option` then reads back as `.some`).
#[test]
fn a_dead_variant_payload_is_never_poison() {
    let src = "
main :: fn() -> i32 {
    n: Option(u32) = .none
    return match n {
        .some(_) => 1,
        .none => 0,
    }
}
";
    let (built, _) = lowered(&format!("use std.core.option.{{ Option }}\n{src}")).expect("lowers");
    let mut text = String::new();
    dark_lang_dil::parser::ir::dumper::Writer::new(&mut text).write_module(&built.ctx, &built.module).expect("prints");
    assert!(text.contains("llvm.freeze"), "{text}");
    assert_eq!(run(&format!("use std.core.option.{{ Option }}\n{src}"), &[]).unwrap(), Value::Int(0));
}

#[test]
fn a_constant_written_with_a_suffix_has_that_type() {
    let src = "H :: 1520usize
B :: 7u8
takes :: fn(n: usize) -> usize = n
byte :: fn(n: u8) -> u8 = n
main :: fn() -> i64 {
    t := H
    b := B
    return takes(t).to(i64) + byte(b).to(i64)
}
";
    assert_eq!(run_with(src, |_| {}), Ok(Value::Int(1520 + 7)));
}


/// The range check of a float-to-integer conversion is made in `f32` when that is exact, so a kernel on a GPU without `f64` can convert.
#[test]
fn an_f32_to_integer_conversion_needs_no_f64() {
    let src = "
convert :: fn(v: f32) -> u32 = v.to(u32) + v.to(u32, .clamp)
main :: fn() -> i64 = convert(3.9).to(i64)
";
    let (built, _) = lowered(src).expect("lowers");
    let mut text = String::new();
    dark_lang_dil::parser::ir::dumper::Writer::new(&mut text).write_module(&built.ctx, &built.module).expect("prints");
    assert!(!text.contains("f64"), "{text}");
    assert_eq!(run(src, &[]).unwrap(), Value::Int(6));
}
