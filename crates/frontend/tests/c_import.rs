//! End-to-end integration tests for Phase 1 Clang C++ shim + `use @c(...)` C interop:
//! - Real system headers (`stdlib.h`, `math.h`)
//! - Selective `use @c(...).{ ... }` and module-alias `c :: use @c(...)`
//! - `@repr(c)` structs, unions, enums, typedefs, `void -> ()`, `Ptr(T)`
//! - Object-like `#define` constants and function-like `#define` macros (`MAX`, `SQR`) via `#tokens` -> `Code`
//! - `static inline` C helper functions compiled transparently
//! - Real external C library (`.c` + `.h` compiled to a `.dylib`/`.so`) called across the C ABI!

use std::path::Path;
use std::process::Command;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

fn run_dark(src: &str, args: &[Value]) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = BuildMode::Debug;
    fe.set_build_config(cfg);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let core_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core"));
    // the whole core library: a list of its files goes stale as modules are added
    fe.add_dir_under(core, "core", core_dir).expect("the core library");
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
fn c_import_system_stdlib_and_math_run_end_to_end() {
    // By default, imported C functions are `@unsafe`; `safe = [...]` opts audited pure functions out.
    let src = r#"
c :: use @c("stdlib.h", "math.h", safe = ["abs", "sqrt", "floor"])
use @c("stdlib.h").{ labs }

main :: fn(x: i32) -> i64 {
    // Audited pure C math functions callable directly without `unsafe`
    a := c.abs(x)
    r := c.sqrt(81.0) + c.floor(3.9)
    bonus := if r > 11.5 && r < 12.5 { 12i64 } else { 0i64 }
    // Unaudited C functions (`labs`, `malloc`, `free`) require `unsafe`
    b := unsafe { labs(-100i64) }
    unsafe {
        p := c.malloc(16)
        c.free(p)
    }
    return (if a == 42 { 42i64 } else { 0i64 }) + b + bonus
}
"#;
    // 42 + 100 + 12 = 154
    assert_eq!(
        run_dark(src, &[Value::Int(-42)]).expect("system stdlib.h + math.h import must run"),
        Value::Int(154)
    );
}

#[test]
fn c_import_functions_are_unsafe_by_default() {
    let src = r#"
c :: use @c("stdlib.h")

main :: fn() -> i32 {
    return c.abs(-5)
}
"#;
    let err = run_dark(src, &[]).expect_err("calling imported C fn without unsafe must fail");
    assert!(
        err.contains("unsafe"),
        "expected unsafe diagnostic when calling imported C fn in safe code, got:\n{err}"
    );
}

#[test]
fn c_import_structs_unions_enums_macros_and_static_inline_end_to_end() {
    let src = r#"
c :: use @c(header = "
    #define MAGIC_NUM 42
    #define MASK_BITS (1 << 4)
    #define SQR(x) ((x) * (x))
    #define MAX(a, b) ((a) > (b) ? (a) : (b))

    typedef struct {
        int x;
        int y;
    } Point;

    typedef union {
        int i;
        float f;
    } Word;

    typedef enum {
        COLOR_RED = 0,
        COLOR_GREEN = 1,
        COLOR_BLUE = 2,
    } Color;

    static inline int double_val(int x) {
        return x * 2;
    }

    static inline int sum_three(int a, int b, Color c) {
        return a + b + (int)c;
    }

    static inline Point add_points(Point a, Point b) {
        Point r = { a.x + b.x, a.y + b.y };
        return r;
    }
")

main :: fn(n: i32) -> i64 {
    // Structs, unions, enums, `#define` constants, and pure `#define` macros are safe!
    pt := c.Point.{ x = 3, y = 4 }
    pt2 := c.Point.{ x = 1, y = 2 }
    w := c.Word.{ i = 7 }
    col: c.Color = c.COLOR_BLUE
    // Call C `static inline` functions (including struct-by-value!) inside `unsafe`
    d := unsafe { c.double_val(n) }
    s3 := unsafe { c.sum_three(pt.x, pt.y, col) }
    sum_pt := unsafe { c.add_points(pt, pt2) }
    // Call C `#define` function-like macros (`SQR`, `MAX`) directly as Dark Code macros (safe!)
    sq := c.SQR(5i64)
    mx := c.MAX(10i64, 25i64)
    // Combine with object-like `#define` constants (`MAGIC_NUM = 42`, `MASK_BITS = 16`)
    k := if d == 20 && s3 == 9 && w.i == 7 && sum_pt.x == 4 && sum_pt.y == 6 { 100i64 } else { 0i64 }
    return k + sq + mx + c.MAGIC_NUM + c.MASK_BITS
}
"#;
    // n = 10: d = 20, s3 = 3 + 4 + 2 = 9, w.i = 7, sum_pt = (4, 6) => k = 100; sq = 25; mx = 25; MAGIC_NUM = 42; MASK_BITS = 16 => 208
    assert_eq!(
        run_dark(src, &[Value::Int(10)]).expect("custom C header import must run"),
        Value::Int(208)
    );
}

#[test]
fn c_import_external_c_library_structs_by_value_and_ptr_end_to_end() {
    let dir = std::env::temp_dir().join("dark_c_import_geom_test");
    let _ = std::fs::create_dir_all(&dir);
    let h_path = dir.join("geom.h");
    let c_path = dir.join("geom.c");
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_path = dir.join(format!("libgeom.{ext}"));

    std::fs::write(
        &h_path,
        r#"
#pragma once
#define GEOM_SCALE_DEFAULT 3

typedef struct {
    int x;
    int y;
} geom_Vec2;

int geom_dot_vec2(geom_Vec2 a, geom_Vec2 b);
void geom_scale_vec2(geom_Vec2 *v, int k);
"#,
    )
    .unwrap();

    std::fs::write(
        &c_path,
        r#"
#include "geom.h"

int geom_dot_vec2(geom_Vec2 a, geom_Vec2 b) {
    return a.x * b.x + a.y * b.y;
}

void geom_scale_vec2(geom_Vec2 *v, int k) {
    v->x *= k;
    v->y *= k;
}
"#,
    )
    .unwrap();

    let mut cmd = Command::new("clang");
    cmd.arg("-shared").arg("-O2").arg("-fPIC");
    if let Some(sysroot) = dark_lang_clang_import::detect_sysroot() {
        cmd.arg("-isysroot").arg(sysroot);
    }
    let status = cmd
        .arg(&c_path)
        .arg("-o")
        .arg(&lib_path)
        .status()
        .expect("run clang to compile test C library");
    assert!(status.success(), "clang failed to compile libgeom");

    let inc_str = dir.to_string_lossy().replace('\\', "\\\\");
    let lib_str = lib_path.to_string_lossy().replace('\\', "\\\\");
    // Strip `geom_` / `GEOM_` prefixes and opt `dot_vec2` in as safe while keeping `scale_vec2` unsafe!
    let src = format!(
        r#"
g :: use @c(
    "geom.h",
    include = ["{inc_str}"],
    lib = "{lib_str}",
    strip = ["geom_", "GEOM_"],
    safe = ["dot_vec2"],
)

main :: fn() -> i32 {{
    v := g.Vec2.{{ x = 2, y = 5 }}
    u := g.Vec2.{{ x = 4, y = 1 }}
    // `scale_vec2` stays `@unsafe`; `SCALE_DEFAULT` was stripped from `GEOM_SCALE_DEFAULT`
    unsafe {{
        g.scale_vec2(Ptr.of(v), g.SCALE_DEFAULT)
    }}
    // `dot_vec2` was stripped from `geom_dot_vec2` and opted into `safe = ["dot_vec2"]`
    // v is now (6, 15); dot((6, 15), (4, 1)) = 24 + 15 = 39
    return g.dot_vec2(v, u)
}}
"#
    );

    assert_eq!(
        run_dark(&src, &[]).expect("external C library import must run"),
        Value::Int(39)
    );
}

#[test]
fn c_import_nullable_ptrs_and_cstr_helpers_end_to_end() {
    let src = r#"
c :: use @c("stdlib.h", "string.h", nullable = true)

main :: fn() -> i64 {
    return unsafe {
        // 1. Nullable `malloc` -> `Option(Ptr(u8))` via null-pointer niche, `c.null(u8)` -> `.none`
        c.free(c.null(u8))
        alloc_ok := if c.malloc(32) is .some(p) {
            c.free(.some(p))
            10i64
        } else {
            0i64
        }

        // 2. `c.cstr("hello dark\0")` + C `strlen` + nullable `strchr` + `c.fromCStr(...)`
        s := c.cstr("hello dark\0")
        len := c.strlen(.some(s)).to(i64)
        // `strchr(s, 'd')` -> `.some(ptr to "dark")` -> `fromCStr` has len 4
        found_len := if c.strchr(.some(s), 100i32) is .some(sub) {
            c.fromCStr(sub).len().to(i64)
        } else {
            -100i64
        }
        // `strchr(s, 'z')` -> C `NULL` -> `.none`!
        miss_bonus := if c.strchr(.some(s), 122i32) is .none { 100i64 } else { 0i64 }

        alloc_ok + len + found_len + miss_bonus
    }
}
"#;
    // 10 + 10 ("hello dark") + 4 ("dark") + 100 = 124
    assert_eq!(
        run_dark(src, &[]).expect("nullable ptrs + cstr/fromCStr helpers must run"),
        Value::Int(124)
    );
}

#[test]
fn c_import_refuses_unknown_imports_and_non_string_arguments() {
    for (import, expected) in [
        (r#"@java("x")"#, "there is no `@java` import"),
        (r#"@c(1, "stdlib.h")"#, "`@c` takes strings"),
        (r#"@c("stdlib.h", define = ["A=1", 2])"#, "`define` takes a string or a list of them"),
    ] {
        let src = format!("c :: use {import}\n\nmain :: fn() {{}}\n");
        let err = run_dark(&src, &[]).expect_err(import);
        assert!(err.contains(expected), "{import}: {err}");
    }
}

#[test]
fn c_import_static_inline_takes_a_callback() {
    let src = r#"
c :: use @c(header = "
    static inline int apply_twice(int (*f)(int), int x) { return f(f(x)); }
", safe = true)

double :: fn(x: i32) -> i32 = x * 2

main :: fn() -> i32 {
    return c.apply_twice(double, 3)
}
"#;
    assert_eq!(run_dark(src, &[]).expect("runs"), Value::Int(12));
}
