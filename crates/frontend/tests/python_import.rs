//! End-to-end integration tests for Python 3 interop (`use @python(...)`):
//! - Typed Python functions extracted via `ast` from inline `code = "..."` and `.py` files
//! - Standard library module import (`use @python("math")`) with `PyObj` dynamic calls + ARC `@drop`
//! - Zero-copy CPython buffer protocol (`PyBuffer` -> `asBytes()`, `asI64Slice()`, `@drop` `PyBuffer_Release`)
//! - Python exception propagation (`exceptions = true` -> `Result(T, str)`)
//! - `@unsafe` by default enforcement.

use std::path::Path;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

const CORE_FILES: &[&str] = &[
    "syntax.dk", "base.dk", "int.dk", "float.dk", "softfloat.dk", "math.dk", "simd.dk", "ops.dk", "index.dk", "deref.dk",
    "ptr.dk", "mem.dk", "array.dk", "slice.dk", "view.dk", "char.dk", "str.dk", "cmp.dk",
    "convert.dk", "error.dk", "option.dk", "result.dk", "range.dk", "iter.dk", "trait.dk",
    "literal.dk", "loc.dk", "diag.dk", "assert.dk", "compiler.dk", "reflection.dk", "dyn.dk",
    "keypath.dk", "enum.dk", "fmt.dk", "loop.dk", "meta.dk", "time.dk",
];

fn run_dark(src: &str, args: &[Value]) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = BuildMode::Debug;
    fe.set_build_config(cfg);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let core_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core"));
    for name in CORE_FILES {
        let path = core_dir.join(name);
        let text = std::fs::read_to_string(&path).unwrap();
        fe.add_file(core, &format!("core/{name}"), text);
    }
    let app = fe.add_package("app");
    let source = format!(
        "use std.core.base\nuse.syntax std.core.syntax\nuse std.core.ptr.{{ Ptr }}\n{src}"
    );
    let file: FileId = fe.add_file(app, "main.dk", source);
    let out = fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
    if !matches!(out, Outcome::Done) {
        return Err(format!("import failed:\n{}", consumer.take()));
    }
    let main_entity: EntityId = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");

    let prog = lower(&mut fe, &[main_entity]);
    let report = consumer.take();
    let prog = match prog {
        Ok(p) => p,
        Err(e) => return Err(format!("lower failed: {e}\n{report}")),
    };
    if !report.is_empty() {
        return Err(format!("unexpected diagnostics:\n{report}"));
    }
    let main_sym = prog.roots[0].1.clone();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).map_err(|e| format!("vm load failed: {e}"))?;
    vm.call(&main_sym, args)
}

#[test]
fn python_import_typed_fns_stdlib_buffers_and_exceptions_end_to_end() {
    let src = r#"
use std.core.index

py :: use @python(
    code = "
def add(a: int, b: int) -> int:
    return a + b

def greet(name: str) -> str:
    return f'Hello from Python, {name}!'

def make_bytes():
    return bytearray([10, 20, 30, 40])
",
    safe = ["add"],
)

pymath :: use @python("math")

pyexc :: use @python(
    code = "
def checked_div(a: int, b: int) -> int:
    return a // b
",
    exceptions = true,
)

main :: fn() -> i64 {
    // 1. Safe typed Python function (`add(20, 22) == 42`)
    sum := py.add(20, 22)

    // 2. Typed Python string function returning ARC-managed `PyObj` -> zero-copy `asStr()`
    msg_obj := unsafe { py.greet("Dark") }
    msg_ok := match msg_obj.asStr() {
        .ok(s) => if s == "Hello from Python, Dark!" { 24i64 } else { -1000i64 },
        .err(_) => -1001i64,
    }

    // 3. Zero-copy CPython buffer protocol (`bytearray([10, 20, 30, 40])` -> `Slice(u8)`)!
    ba := unsafe { py.make_bytes() }
    buf_sum := match unsafe { ba.buffer() } {
        .ok(buf) => {
            bytes := buf.asBytes()
            if bytes.len() != 4 { return -2 }
            (bytes[0].to(i64) + bytes[1].to(i64) + bytes[2].to(i64) + bytes[3].to(i64)) // 100
        },
        .err(_) => return -3,
    }

    // 4. Installed Python stdlib module (`math.factorial(5) == 120`)
    fact5 := match unsafe { pymath.module() } {
        .ok(m) => match unsafe { m.getattr("factorial") } {
            .ok(f) => {
                arg := unsafe { pymath.PyObj.fromInt(5) }
                match unsafe { f.call1(arg) } {
                    .ok(r) => {
                        ri := r.toInt()
                        match ri {
                            .ok(v) => v,
                            .err(_) => return -4,
                        }
                    },
                    .err(_) => return -5,
                }
            },
            .err(_) => return -6,
        },
        .err(_) => return -7,
    }

    // 5. Python exceptions caught cleanly as Dark `Result(i64, str)`!
    ok_div := match unsafe { pyexc.checked_div(84, 2) } {
        .ok(v) => v, // 42
        .err(_) => return -8,
    }
    err_div := match unsafe { pyexc.checked_div(10, 0) } {
        .ok(_) => return -9,
        .err(e) => if e.len() > 0 { 50i64 } else { return -10 },
    }

    // 42 + 24 + 100 + 120 + 42 + 50 = 378
    return sum + msg_ok + buf_sum + fact5 + ok_div + err_div
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("Python interop must run end-to-end"),
        Value::Int(378)
    );
}

#[test]
fn python_import_functions_are_unsafe_by_default() {
    let src = r#"
py :: use @python(code = "def triple(x: int) -> int:\n    return x * 3\n")

main :: fn() -> i64 {
    return py.triple(7)
}
"#;
    let err = run_dark(src, &[]).expect_err("calling Python fn without unsafe must fail");
    assert!(
        err.contains("unsafe"),
        "expected unsafe diagnostic when calling imported Python fn in safe code, got:\n{err}"
    );
}
