//! End-to-end integration tests for Rust interop (`use @rust(...)`):
//! - Inline Rust `code = "..."` with `#[repr(C)] struct`, `#[repr(C)] enum`, plain `pub fn`,
//!   and `pub extern "C" fn` compiled automatically via `rustc --crate-type cdylib`
//! - External `.rs` file import
//! - `@unsafe` by default with selective `safe = [...]` opt-in.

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
    "syntax.dk", "base.dk", "int.dk", "float.dk", "math.dk", "simd.dk", "ops.dk", "index.dk", "deref.dk",
    "ptr.dk", "mem.dk", "array.dk", "slice.dk", "view.dk", "char.dk", "str.dk", "cmp.dk",
    "convert.dk", "error.dk", "option.dk", "result.dk", "range.dk", "iter.dk", "trait.dk",
    "literal.dk", "loc.dk", "diag.dk", "assert.dk", "compiler.dk", "reflection.dk", "dyn.dk",
    "keypath.dk", "enum.dk", "fmt.dk", "loop.dk", "meta.dk", "build.dk",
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
fn rust_import_inline_structs_enums_and_plain_pub_fns_end_to_end() {
    let src = r#"
rs :: use @rust(
    module = "rs_demo",
    code = "
        #[repr(C)]
        pub struct Vec2 {
            pub x: f64,
            pub y: f64,
        }

        #[repr(C)]
        pub enum Scale {
            Normal = 1,
            Boost = 10,
        }

        pub fn fib(n: i64) -> i64 {
            if n <= 1 { return n; }
            let (mut a, mut b) = (0i64, 1i64);
            for _ in 2..=n {
                let next = a + b;
                a = b;
                b = next;
            }
            b
        }

        #[unsafe(no_mangle)]
        pub extern \"C\" fn vec2_len_sq(p: *const Vec2) -> f64 {
            let v = unsafe { &*p };
            v.x * v.x + v.y * v.y
        }

        pub fn scaled_add(a: i32, b: i32, s: Scale) -> i32 {
            (a + b) * (s as i32)
        }
    ",
    safe = ["fib", "scaled_add"],
)

main :: fn() -> i64 {
    f10 := rs.fib(10)                                 // 55
    s := rs.scaled_add(3, 4, rs.Scale_Boost).to(i64)  // 70
    v := rs.Vec2.{ x = 3.0, y = 4.0 }
    lsq := unsafe { rs.vec2_len_sq(Ptr.of(v)) }
    v_ok := if lsq > 24.5 && lsq < 25.5 { 25i64 } else { 0i64 }

    // 55 + 70 + 25 = 150
    return f10 + s + v_ok
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("inline Rust interop must run end-to-end"),
        Value::Int(150)
    );
}

#[test]
fn rust_import_external_rs_file_and_unsafe_default() {
    let dir = std::env::temp_dir().join("dark_rust_file_import_test");
    let _ = std::fs::create_dir_all(&dir);
    let rs_path = dir.join("calc.rs");
    std::fs::write(
        &rs_path,
        r#"
pub fn sum_squares(n: i64) -> i64 {
    (1..=n).map(|x| x * x).sum()
}
"#,
    )
    .unwrap();
    let path_str = rs_path.to_string_lossy().replace('\\', "\\\\");

    let ok_src = format!(
        r#"
rs :: use @rust("{path_str}")
main :: fn() -> i64 = unsafe {{ rs.sum_squares(5) }}
"#
    );
    // 1 + 4 + 9 + 16 + 25 = 55
    assert_eq!(
        run_dark(&ok_src, &[]).expect("external .rs file import must run"),
        Value::Int(55)
    );

    let err_src = format!(
        r#"
rs :: use @rust("{path_str}")
main :: fn() -> i64 = rs.sum_squares(5)
"#
    );
    let err = run_dark(&err_src, &[]).expect_err("calling Rust fn without unsafe must fail");
    assert!(
        err.contains("unsafe"),
        "expected unsafe diagnostic when calling imported Rust fn in safe code, got:\n{err}"
    );
}
