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
    Ok((lowered.built, main))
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
