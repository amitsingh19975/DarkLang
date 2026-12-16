//! End-to-end integration tests for Phase 4 Swift interop (`use @swift(...)`):
//! - Inline Swift `code = "..."` compiled automatically by `swiftc` with `-cxx-interoperability-mode=default`
//! - External `.swift` file import (`use @swift("MathKit.swift", ...)`)
//! - Swift `struct` value types (`init`, properties, methods, ValueWitnessTable `@drop`)
//! - Swift `class` reference types (`init`, methods, ARC `deinit` triggered automatically via Dark `@drop`!)
//! - Swift `String` (`SwiftString.fromStr`, `len`, `eqStr`, `copyBytes`, passing/returning across Swift ABI)
//! - Swift `enum` with raw values & case queries
//! - `@unsafe` by default with selective `safe = [...]` opt-in.

#![cfg(target_os = "macos")]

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
fn swift_import_structs_classes_arc_deinit_and_strings_end_to_end() {
    let src = r#"
sw :: use @swift(
    module = "SwiftDemo",
    code = "
        public struct Vec2 {
            public var x: Double
            public var y: Double
            public init(x: Double, y: Double) { self.x = x; self.y = y }
            public func lengthSq() -> Double { return x * x + y * y }
        }

        public class Counter {
            public var value: Int64
            private var deinitTarget: UnsafeMutablePointer<Int64>?
            public init(start: Int64, deinitTarget: UnsafeMutablePointer<Int64>?) {
                self.value = start
                self.deinitTarget = deinitTarget
            }
            deinit {
                if let p = deinitTarget {
                    p.pointee += 100
                }
            }
            public func add(_ delta: Int64) { self.value += delta }
            public func get() -> Int64 { return self.value }
        }

        public func addInts(_ a: Int64, _ b: Int64) -> Int64 { return a + b }
        public func greet(_ name: String) -> String { return \"Hello from Swift, \" + name + \"!\" }
    ",
    safe = ["addInts"],
)

main :: fn() -> i64 {
    // 1. Pure Swift free function opted into `safe = ["addInts"]` (callable without `unsafe`)
    sum := sw.addInts(20, 22) // 42

    // 2. Swift value-type `struct Vec2` with `static init` + method + automatic `@drop`
    v := unsafe { sw.Vec2.init(3.0, 4.0) }
    lsq := unsafe { v.lengthSq() }
    v_score := if lsq > 24.5 && lsq < 25.5 { 25i64 } else { -1000i64 }

    // 3. Swift reference-type `class Counter` with ARC `deinit` driven by Dark's `@drop`!
    deinit_hits := 0i64
    c_score := 0i64
    {
        c := unsafe { sw.Counter.init(10, Ptr.of(deinit_hits)) }
        if deinit_hits != 0 { return -1 }
        unsafe { c.add(15) }
        c_score = unsafe { c.get() } // 25
    }
    // `c` dropped at last use -> Swift ARC `swift_release` MUST have invoked `deinit`!
    if deinit_hits != 100 { return -2 }

    // 4. Real Swift `String` (`SwiftString`) passed into and returned from Swift `greet(_:)`!
    name := unsafe { sw.SwiftString.fromStr("Dark") }
    msg := unsafe { sw.greet(name) }
    if !msg.eqStr("Hello from Swift, Dark!") { return -3 }
    str_len := msg.len().to(i64) // 23

    // 42 + 25 + 25 + 100 + 23 = 215
    return sum + v_score + c_score + deinit_hits + str_len
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("Swift structs, classes, ARC deinit, and String must run"),
        Value::Int(215)
    );
}

#[test]
fn swift_import_external_swift_file_end_to_end() {
    let dir = std::env::temp_dir().join("dark_swift_file_import_test");
    let _ = std::fs::create_dir_all(&dir);
    let swift_path = dir.join("MathKit.swift");
    std::fs::write(
        &swift_path,
        r#"
public func fib(_ n: Int64) -> Int64 {
    if n <= 1 { return n }
    var a: Int64 = 0
    var b: Int64 = 1
    for _ in 2...n {
        let next = a + b
        a = b
        b = next
    }
    return b
}
"#,
    )
    .unwrap();

    let path_str = swift_path.to_string_lossy().replace('\\', "\\\\");
    let src = format!(
        r#"
math :: use @swift("{path_str}", safe = ["fib"])

main :: fn() -> i64 {{
    return math.fib(10) // 55
}}
"#
    );
    assert_eq!(
        run_dark(&src, &[]).expect("external .swift file import must run"),
        Value::Int(55)
    );
}

#[test]
fn swift_import_functions_are_unsafe_by_default() {
    let src = r#"
sw :: use @swift(
    module = "UnsafeProbe",
    code = "public func triple(_ x: Int64) -> Int64 { return x * 3 }",
)

main :: fn() -> i64 {
    return sw.triple(7)
}
"#;
    let err = run_dark(src, &[]).expect_err("calling imported Swift fn without unsafe must fail");
    assert!(
        err.contains("unsafe"),
        "expected unsafe diagnostic when calling imported Swift fn in safe code, got:\n{err}"
    );
}

#[test]
fn swift_import_array_for_loop_and_optional_to_option_end_to_end() {
    let src = r#"
use std.core.iter

sw :: use @swift(
    module = "SwiftCollections",
    code = "
        public func makeNumbers() -> [Int64] {
            return [10, 20, 30, 40]
        }
        public func maybeDouble(_ x: Int64) -> Int64? {
            if x < 0 { return nil }
            return x * 2
        }
    ",
    instantiate = [
        "IntArray = swift::Array<int64_t>",
        "OptInt = swift::Optional<int64_t>",
    ],
)

main :: fn() -> i64 {
    // 1. Swift `[Int64]` iterated natively with `for x in arr` via synthesized `Shaped + IndexedIterator`!
    arr := unsafe { sw.makeNumbers() }
    if arr.len() != 4 || arr.isEmpty() { return -1 }
    sum := 0i64
    for x in arr {
        sum += x
    }
    if sum != 100 { return -2 }

    // 2. Swift `Int64?` converted directly into Dark `Option(i64)` via `toOption()`!
    o1 := unsafe { sw.maybeDouble(21) }
    v1 := match o1.toOption() {
        .some(v) => v, // 42
        .none => return -3,
    }
    o2 := unsafe { sw.maybeDouble(-5) }
    v2 := match o2.toOption() {
        .some(_) => return -4,
        .none => 8i64,
    }

    // 100 + 42 + 8 = 150
    return sum + v1 + v2
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("Swift Array<Int64> + Optional<Int64> must run"),
        Value::Int(150)
    );
}
