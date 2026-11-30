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

/// `src` (with `use core.base`) lowered from its `main`, run on the VM: what `main` returns, or the error.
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
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", format!("use core.base\n{src}"));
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
    let main = lowered.roots[0].1.clone();
    Ok((lowered.built, main, fe))
}

#[test]
fn locals_calls_and_operators_run() {
    let got = run(
        "twice :: fn(x: i32) -> i32 = x + x
main :: fn() -> i32 {
    a := 40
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
    k := -2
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
    return #ir(%three = 3) -> i32 {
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

/// `-n` is the library's `0 - a`, a generic body whose calls its instance decides: instance checking comes with generics.
#[test]
fn a_generic_body_beyond_ir_waits_for_instance_checking() {
    let got = run("main :: fn(n: i32) -> i32 = -n\n", &[Value::Int(1)]);
    let error = got.expect_err("not lowered yet");
    assert!(error.contains("deferred to its instance"), "{error}");
}

#[test]
fn what_isnt_lowered_yet_says_where() {
    let got = run("main :: fn(n: i32) -> i32 {\n    return if n > 0 { 1 } else { 2 }\n}\n", &[Value::Int(1)]);
    let error = got.expect_err("not lowered yet");
    assert!(error.contains("isn't lowered yet (main.dk:3:"), "{error}");
}

/// A function whose body is only IR (the library's `+`) is inlined wherever it is called; one with a body of its own is not.
#[test]
fn a_function_of_only_ir_is_always_inlined() {
    let (built, _) = lowered("twice :: fn(x: i32) -> i32 = x + x\nmain :: fn() -> i32 = twice(21)\n").expect("lowers");
    let text = built.text();
    let header = |name: &str| text.lines().find(|l| l.starts_with(&format!("func.func @\"{name}"))).unwrap_or_default().to_owned();
    assert!(header("_$").contains("attributes {inline}"), "{text}");
    assert!(!header("twice$").contains("inline"), "{text}");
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

#[test]
fn two_functions_cant_export_one_symbol() {
    let got = run("@export(\"same\") f :: fn() -> i32 = 1\n@export(\"same\") main :: fn() -> i32 = f()\n", &[]);
    let error = got.expect_err("one symbol, two functions");
    assert!(error.contains("two functions are exported as `@same` (main.dk:"), "{error}");
}

/// `@extern` calls a function of another library through the VM's loader: by the declaration's name, or the symbol it
/// names; the library by a name the platform expands or by its path.
#[test]
fn extern_functions_are_called_in_their_library() {
    let path = if cfg!(target_os = "macos") { "/usr/lib/libSystem.B.dylib" } else { "libc.so.6" };
    let got = run(
        &format!(
            "libc :: @library(\"c\")
system :: @library(\"{path}\")
@extern(libc, cc = .c)
abs :: fn(x: i32) -> i32
@extern(system, name = \"labs\", cc = .c)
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
    let (built, _) = lowered("libc :: @library(\"c\")\n@extern(libc, cc = .c)\nabs :: fn(x: i32) -> i32\nmain :: fn() -> i32 = abs(-1)\n")
        .expect("lowers");
    assert!(built.text().contains("func.func @abs(i32) -> i32 attributes {lib = \"c\", cc = \"c\", symbol = \"abs\"}"), "{}", built.text());
}

/// No `cc` is the language's own convention (`dark`).
#[test]
fn an_extern_calls_by_the_languages_convention_by_default() {
    let (built, _) = lowered("lib :: @library(\"mine\")\n@extern(lib)\nf :: fn(x: i32) -> i32\nmain :: fn() -> i32 = f(1)\n").expect("lowers");
    assert!(built.text().contains("cc = \"dark\""), "{}", built.text());
}

/// A library's name is read where something is lowered through it: one that isn't a string says so.
#[test]
fn a_library_is_named_by_a_string() {
    let got = run("bad :: @library(1)\n@extern(bad)\nf :: fn() -> i32\nmain :: fn() -> i32 = f()\n", &[]);
    let error = got.expect_err("no name");
    assert!(error.contains("E304"), "{error}");
}

/// A string literal is the library's `str`, made by its `fromString` hook from a `Slice(u8)` over read-only bytes; structs
/// are made field by field (the rest from a base), read by field, and a `transparent` one is its field.
#[test]
fn strings_and_structs() {
    let got = run(
        "use core.str
Point :: struct { x: i32, y: i32 }
sum :: fn(p: Point) -> i32 = p.x + p.y
main :: fn() -> i64 {
    s := \"hello\"
    p := Point { x = 40, y = 2 }
    q := Point { x = 1, ..p }
    return s.len().to(i64) + sum(q).to(i64)
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(8)));
}

/// `$U: type` is the instance's: `x.to(i64)` and `x.to(u8)` are two functions, and the type is no run-time argument.
#[test]
fn a_compile_time_type_argument_makes_an_instance() {
    let (built, _) = lowered("main :: fn(x: i32) -> i64 = x.to(i64) + x.wrapTo(u8).to(i64)\n").expect("lowers");
    let text = built.text();
    let tos = text.lines().filter(|l| l.starts_with("func.func @\"to$")).count();
    assert_eq!(tos, 2, "{text}");
    assert!(text.contains("(%self: i32) -> i64"), "{text}");
    assert_eq!(run("main :: fn(x: i32) -> i64 = x.to(i64) + x.wrapTo(u8).to(i64)\n", &[Value::Int(300)]), Ok(Value::Int(300 + 44)));
}

/// An attribute's argument can call any function (section 3): it is checked, lowered with what it calls and run on a VM
/// at compile time, and the attribute takes what it computed.
#[test]
fn attribute_arguments_are_computed_at_compile_time() {
    let src = "use core.str
libName :: fn() -> str = \"c\"
same :: fn(s: str) -> str = s
libc :: @library(libName())
@extern(libc, name = same(\"abs\"), cc = .c)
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
    let src = "use core.str
libName :: fn() -> str = \"c\"
same :: fn(s: str) -> str = s
one :: @library(libName())
two :: @library(libName())
@extern(one, name = same(\"abs\"), cc = .c)
magnitude :: fn(x: i32) -> i32
@extern(two, name = same(\"labs\"), cc = .c)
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
    let src = "use core.str
libc :: @library(\"c\")
@extern(libc, name = \"abs\", cc = .c)
magnitude :: fn(x: i32) -> i32
probe :: fn() -> i32 = magnitude(-1)
pick :: fn() -> str {
    n := probe()
    return \"c\"
}
one :: @library(pick())
two :: @library(pick())
@extern(one, name = \"abs\", cc = .c)
first :: fn(x: i32) -> i32
@extern(two, name = \"labs\", cc = .c)
second :: fn(x: i64) -> i64
main :: fn() -> i32 = first(-40) + 2 + second(0).to(i32)
";
    let (_, _, fe) = lowered_in(src).expect("lowers");
    assert_eq!(fe.session.comptime_runs, 2);
    assert_eq!(run(src, &[]), Ok(Value::Int(42)));
}

/// A library's function declared `fn.pure` is pure: a compile-time call that reaches it is cached like any pure one, and
/// its declaration says so in the IR.
#[test]
fn a_compile_time_call_that_reaches_a_pure_library_function_runs_once() {
    let src = "use core.str
libc :: @library(\"c\")
@extern(libc, name = \"abs\", cc = .c)
magnitude :: fn.pure(x: i32) -> i32
probe :: fn() -> i32 = magnitude(-1)
pick :: fn() -> str {
    n := probe()
    return \"c\"
}
one :: @library(pick())
two :: @library(pick())
@extern(one, name = \"labs\", cc = .c)
first :: fn(x: i64) -> i64
@extern(two, name = \"llabs\", cc = .c)
second :: fn(x: i64) -> i64
main :: fn() -> i32 = magnitude(-40) + 2 + first(0).to(i32) + second(0).to(i32)
";
    let (built, _, fe) = lowered_in(src).expect("lowers");
    assert_eq!(fe.session.comptime_runs, 1);
    let text = built.text();
    assert!(text.contains("symbol = \"abs\", pure}"), "{text}");
    assert_eq!(run(src, &[]), Ok(Value::Int(42)));
}

/// Two declarations of one library symbol say the same of it: one `fn.pure` and one `fn` is an error naming both, whether
/// both are in the program or one ran at compile time.
#[test]
fn a_symbol_declared_pure_and_not_is_an_error() {
    let src = "libc :: @library(\"c\")
@extern(libc, name = \"abs\", cc = .c)
magnitude :: fn.pure(x: i32) -> i32
@extern(libc, name = \"abs\", cc = .c)
size :: fn(x: i32) -> i32
main :: fn() -> i32 = magnitude(-40) + size(2)
";
    let error = run(src, &[]).expect_err("they disagree");
    assert!(error.contains("`abs` is declared `fn.pure` (main.dk:4:1) and `fn` (main.dk:6:1)"), "{error}");
    let compile_time = "use core.str
libc :: @library(\"c\")
@extern(libc, name = \"abs\", cc = .c)
magnitude :: fn.pure(x: i32) -> i32
@extern(libc, name = \"abs\", cc = .c)
size :: fn(x: i32) -> i32
pick :: fn() -> str {
    n := magnitude(-1)
    return \"c\"
}
other :: @library(pick())
@extern(other, name = \"labs\", cc = .c)
wide :: fn(x: i64) -> i64
main :: fn() -> i32 = size(-40) + 2 + wide(0).to(i32)
";
    let error = run(compile_time, &[]).expect_err("they disagree");
    assert!(error.contains("declared `fn.pure`") && error.contains("and `fn`"), "{error}");
}

/// `&&` and `||` evaluate their right side only when it decides (`lazy = .rhs`): `x + 1` would trap for `x = 255`.
#[test]
fn and_or_skip_their_right_side() {
    let src = "both :: fn(x: u8) -> bool = x < 255 && x + 1 > 0
either :: fn(x: u8) -> bool = x == 255 || x + 1 > 0
main :: fn() -> i32 {
    total := 0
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
        "use core.str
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
    p := P { a = 5, u = a }
    q := p.u
    return keep(q, p.a) + 2
}
";
    assert_eq!(run(src, &[]), Ok(Value::Int(7)));
    let (built, _) = lowered(src).expect("lowers");
    let text = built.text();
    assert!(text.contains("(i32) -> (i32)") && text.contains("func.func @\"nothing$"), "{text}");
}

/// `#run e` runs `e` while compiling and writes its value into the code as constants, by its type; a constant computed
/// with `#run` is read the same way. What only ran at compile time isn't in the program.
#[test]
fn run_writes_its_value_into_code() {
    let src = "use core.str
P :: struct { a: i32, b: i64 }
square :: fn(n: i32) -> i32 = n * n - 45
make :: fn(x: i32) -> P = P { a = x, b = 2 }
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
    let src = "use core.range
sum :: fn(n: i32) -> i32 {
    total := 0
    for i in 0..n {
        if i < 5 { total += i } else { total += 1 }
    }
    return total
}
tri :: fn() -> i32 {
    total := 0
    for i in 0..10 {
        for j in i..10 { total += 1 }
    }
    return total
}
upto :: fn(n: i32) -> i32 {
    total := 0
    for i in 1..=n { total += i }
    k := 0
    while k < 3 { k += 1 }
    return total + k
}
nested :: fn(n: i32) -> i32 {
    total := 0
    k := 0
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
    total := 0
    outer@ for i in 0..n {
        for j in 0..3 {
            if i == 3 { continue@outer }
        }
        if i == 7 { break }
        total += i
    }
    return total
}
top :: fn() -> i32 {
    count := 0
    lo: u8 = 250
    for i in lo..=255 {
        if count > 100 { break }
        count += 1
    }
    return count
}
conds :: fn() -> i32 {
    total := 0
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
        let start = text.find(&format!("func.func @\"{name}$")).unwrap_or_else(|| panic!("{name} in {text}"));
        let rest = &text[start..];
        rest[..rest[1..].find("\nfunc.func").map_or(rest.len(), |e| e + 1)].to_string()
    };
    assert!(body("sum").contains("affine.for") && body("sum").contains("affine.if"), "{}", body("sum"));
    assert_eq!(body("tri").matches("affine.for").count(), 2, "{}", body("tri"));
    assert!(body("upto").contains("affine.for") && body("upto").contains("scf.while"), "{}", body("upto"));
    assert!(body("nested").contains("scf.while") && body("nested").contains("scf.for"), "{}", body("nested"));
    let (built, _) = lowered(&conds).expect("lowers");
    let text = built.text();
    let start = text.find("func.func @\"conds$").expect("conds");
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
