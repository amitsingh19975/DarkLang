//! End-to-end integration tests for Phase 2 C++ interop (`use @cpp(...)`):
//! - Namespaces (`namespace = "demo"` promotion)
//! - Overloaded C++ free functions resolved by Dark's native overloading (Itanium mangled symbols)
//! - Standard-layout C++ structs with direct field access, methods, and struct-by-value returns
//! - Non-trivial C++ classes with private fields, constructors (`new`/`init`), destructors (`delete`/`destroy`),
//!   instance & static methods, `T&` / `const T&` references, and virtual inheritance
//! - C++ `enum class` scoped enums
//! - C++ templates (`Box<int>`, `Pair<int, double>`) and real C++ STL (`std::vector<int>`) via `instantiate = [...]`
//! - `@unsafe` by default with selective `safe = [...]` opt-in.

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
fn cpp_import_external_lib_classes_namespaces_overloads_refs_and_virtuals_end_to_end() {
    let dir = std::env::temp_dir().join("dark_cpp_import_demo_test");
    let _ = std::fs::create_dir_all(&dir);
    let hpp_path = dir.join("demo.hpp");
    let cpp_path = dir.join("demo.cpp");
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_path = dir.join(format!("libdemo_cpp.{ext}"));

    std::fs::write(
        &hpp_path,
        r#"
#pragma once

namespace demo {

enum class Mode : int {
    Normal = 1,
    Boost = 10,
};

// Overloaded C++ free functions (direct Itanium-mangled symbols!)
int add(int a, int b);
double add(double a, double b);

// Standard-layout C++ struct with direct fields + methods + by-value return
struct Vec3 {
    double x;
    double y;
    double z;

    double length_sq() const;
    Vec3 scaled(double factor) const;
};

Vec3 add_vec(const Vec3 &a, const Vec3 &b);

// Non-trivial C++ class with private fields, ctor/dtor, static method, and mutable ref
class Counter {
    int val_;
    int steps_;
public:
    explicit Counter(int start);
    ~Counter();

    void inc(int delta, Mode mode);
    int value() const;
    void add_into(int &target) const;
    static int bonus();
};

// Polymorphic virtual inheritance
class Shape {
public:
    virtual ~Shape() = default;
    virtual int area() const = 0;
};

class Rect : public Shape {
    int w_;
    int h_;
public:
    Rect(int w, int h);
    int area() const override;
};

int eval_shape(const Shape *s);

} // namespace demo
"#,
    )
    .unwrap();

    std::fs::write(
        &cpp_path,
        r#"
#include "demo.hpp"

namespace demo {

int add(int a, int b) { return a + b; }
double add(double a, double b) { return a + b; }

double Vec3::length_sq() const { return x * x + y * y + z * z; }
Vec3 Vec3::scaled(double factor) const { return Vec3{ x * factor, y * factor, z * factor }; }
Vec3 add_vec(const Vec3 &a, const Vec3 &b) { return Vec3{ a.x + b.x, a.y + b.y, a.z + b.z }; }

Counter::Counter(int start) : val_(start), steps_(0) {}
Counter::~Counter() {}
void Counter::inc(int delta, Mode mode) {
    val_ += delta * static_cast<int>(mode);
    steps_ += 1;
}
int Counter::value() const { return val_ + steps_; }
void Counter::add_into(int &target) const { target += val_; }
int Counter::bonus() { return 7; }

Rect::Rect(int w, int h) : w_(w), h_(h) {}
int Rect::area() const { return w_ * h_; }

int eval_shape(const Shape *s) { return s ? s->area() : -1; }

} // namespace demo
"#,
    )
    .unwrap();

    let mut cmd = Command::new("clang++");
    cmd.arg("-shared").arg("-O2").arg("-fPIC").arg("-std=c++20");
    if let Some(sysroot) = dark_lang_clang_import::detect_sysroot() {
        cmd.arg("-isysroot").arg(sysroot);
    }
    let status = cmd
        .arg(&cpp_path)
        .arg("-o")
        .arg(&lib_path)
        .status()
        .expect("run clang++ to compile test C++ library");
    assert!(status.success(), "clang++ failed to compile libdemo_cpp");

    let inc_str = dir.to_string_lossy().replace('\\', "\\\\");
    let lib_str = lib_path.to_string_lossy().replace('\\', "\\\\");
    let src = format!(
        r#"
cpp :: use @cpp(
    "demo.hpp",
    include = "{inc_str}",
    lib = "{lib_str}",
    namespace = "demo",
    safe = ["add"],
)

main :: fn() -> i64 {{
    // 1. Overloaded C++ free functions (opted into `safe = ["add"]`)
    i_sum := cpp.add(10i32, 20i32)       // 30
    f_sum := cpp.add(1.5, 2.5)           // 4.0
    f_ok := if f_sum > 3.9 && f_sum < 4.1 {{ 4i64 }} else {{ 0i64 }}

    // 2. Standard-layout C++ struct (`Vec3`) with direct fields + C++ methods + by-value return!
    v := cpp.Vec3.{{ x = 3.0, y = 4.0, z = 0.0 }}
    v2 := unsafe {{ v.scaled(2.0) }}
    v3 := unsafe {{ cpp.add_vec(v, v2) }} // (9.0, 12.0, 0.0) => length_sq = 225.0
    lsq := unsafe {{ v3.length_sq() }}
    v_ok := if lsq > 224.5 && lsq < 225.5 {{ 225i64 }} else {{ 0i64 }}

    // 3. Non-trivial C++ class (`Counter`) + `enum class Mode` + `inout` C++ ref + static method
    c_total := unsafe {{
        c := cpp.Counter.new(100)
        defer c.delete()
        c.inc(5, cpp.Mode_Boost)         // val_ = 150, steps_ = 1
        c.inc(3, cpp.Mode_Normal)        // val_ = 153, steps_ = 2 => value() = 155
        acc := 10i32
        c.add_into(inout acc)            // acc = 10 + 153 = 163
        (c.value() + acc + cpp.Counter.bonus()).to(i64) // 155 + 163 + 7 = 325
    }}

    // 4. Virtual inheritance (`Rect : public Shape`)
    r_area := unsafe {{
        r := cpp.Rect.new(6, 7)
        defer r.delete()
        a1 := r.area()                   // 42
        a2 := cpp.eval_shape(r.cast(cpp.Shape)) // virtual dispatch -> 42
        (a1 + a2).to(i64)                // 84
    }}

    // 30 + 4 + 225 + 325 + 84 = 668
    return i_sum.to(i64) + f_ok + v_ok + c_total + r_area
}}
"#
    );

    assert_eq!(
        run_dark(&src, &[]).expect("external C++ library import must run"),
        Value::Int(668)
    );
}

#[test]
fn cpp_import_templates_and_stack_placement_new_end_to_end() {
    let src = r#"
mem :: use std.core.mem
cpp :: use @cpp(
    header = "
        template <typename T>
        class Box {
            T val_;
        public:
            explicit Box(T v) : val_(v) {}
            T get() const { return val_; }
            void set(T v) { val_ = v; }
            void add(const T &delta) { val_ += delta; }
        };

        template <typename A, typename B>
        struct Pair {
            A first;
            B second;
            A sum_floor() const { return first + static_cast<A>(second); }
        };
    ",
    instantiate = ["IntBox = Box<int>", "IntDoublePair = Pair<int, double>"],
)

main :: fn() -> i64 {
    // 1. Placement-new stack C++ template instance (`init` + `destroy`) — zero heap allocation!
    box_val := unsafe {
        slot := mem.zeroInit(cpp.IntBox)
        cpp.IntBox.init(Ptr.of(slot), 30)
        defer cpp.IntBox.destroy(Ptr.of(slot))
        slot.add(12)
        slot.get().to(i64) // 42
    }

    // 2. Standard-layout template struct (`Pair<int, double>`) with direct fields + method!
    p := cpp.IntDoublePair.{ first = 50, second = 8.7 }
    pair_val := unsafe { p.sum_floor().to(i64) } // 58

    // 42 + 58 = 100
    return box_val + pair_val
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("C++ template instantiation import must run"),
        Value::Int(100)
    );
}

#[test]
fn cpp_import_real_stl_std_vector_end_to_end() {
    let src = r#"
stl :: use @cpp(
    "<vector>",
    instantiate = ["IntVec = std::vector<int>"],
)

main :: fn() -> i64 {
    return unsafe {
        v := stl.IntVec.new()
        defer v.delete()

        v.push_back(10)
        v.push_back(20)
        v.push_back(12)

        // Mutate element 1 through `int& at(size_t)` -> `Ptr(i32)`!
        v.at(1).* = 25

        // size = 3; elements = 10 + 25 + 12 = 47 => 3 * 100 + 47 = 347
        n := v.size().to(i64)
        sum := (v.at(0).* + v.at(1).* + v.at(2).*).to(i64)
        n * 100 + sum
    }
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("real C++ STL std::vector<int> must run"),
        Value::Int(347)
    );
}

#[test]
fn cpp_import_methods_and_functions_are_unsafe_by_default() {
    let src = r#"
cpp :: use @cpp(header = "inline int triple(int x) { return x * 3; }")

main :: fn() -> i32 {
    return cpp.triple(7)
}
"#;
    let err = run_dark(src, &[]).expect_err("calling imported C++ fn without unsafe must fail");
    assert!(
        err.contains("unsafe"),
        "expected unsafe diagnostic when calling imported C++ fn in safe code, got:\n{err}"
    );
}

#[test]
fn cpp_import_exceptions_as_dark_result_end_to_end() {
    let src = r#"
cpp :: use @cpp(
    "<stdexcept>",
    "<vector>",
    header = "
        inline int safe_double(int x) noexcept {
            return x * 2;
        }
        inline int checked_div(int a, int b) {
            if (b == 0) {
                throw std::runtime_error(\"divide by zero\");
            }
            return a / b;
        }
    ",
    instantiate = ["IntVec = std::vector<int>"],
    exceptions = true,
)

main :: fn() -> i64 {
    return unsafe {
        // 1. `noexcept` function returns `i32` directly (zero `Result` overhead!)
        d := cpp.safe_double(21).to(i64) // 42

        // 2. Non-`noexcept` function returns `Result(i32, str)`
        ok_val := match cpp.checked_div(100, 4) {
            .ok(v) => v.to(i64),
            .err(_) => -1000i64,
        }
        err_ok := match cpp.checked_div(10, 0) {
            .ok(_) => -1000i64,
            .err(msg) => if msg == "divide by zero" { 100i64 } else { -500i64 },
        }

        // 3. Real STL `std::vector<int>`: `size()` is `noexcept` (returns `u64` directly),
        //    while `at(999)` is throwing (returns `Result(Ptr(i32), str)` -> `.err(...)`!)
        vec_score := if cpp.IntVec.new() is .ok(v) {
            defer v.delete()
            _ := v.push_back(77)
            n := v.size().to(i64) // 1 (no unwrap needed — `noexcept`!)
            hit := match v.at(0) {
                .ok(p) => p.*.to(i64),
                .err(_) => -1000i64,
            }
            oob := match v.at(999) {
                .ok(_) => -1000i64,
                .err(msg) => if msg.len() > 0 { 200i64 } else { -500i64 },
            }
            n + hit + oob
        } else {
            -2000i64
        }

        // 42 + 25 + 100 + 1 + 77 + 200 = 445
        d + ok_val + err_ok + vec_score
    }
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("C++ exceptions -> Result(T, str) must run cleanly"),
        Value::Int(445)
    );
}

#[test]
fn cpp_import_raii_drop_index_for_loop_and_zero_copy_views_end_to_end() {
    let src = r#"
use std.core.slice.{ Slice }
use std.core.str.{ str }
use std.core.index
use std.core.iter

stl :: use @cpp(
    "<vector>",
    "<string>",
    "<string_view>",
    header = "
        class DropCounter {
            int *target_;
            int delta_;
        public:
            DropCounter(int *target, int delta) noexcept : target_(target), delta_(delta) {}
            ~DropCounter() noexcept {
                if (target_) *target_ += delta_;
            }
            int ping() const noexcept { return 1; }
        };
    ",
    instantiate = [
        "IntVec = std::vector<int>",
        "CppString = std::string",
        "CppStringView = std::string_view",
    ],
)

exc :: use @cpp(
    "<stdexcept>",
    header = "
        class ThrowingRaii {
            int *dtors_;
        public:
            ThrowingRaii(int *dtors, bool fail) : dtors_(dtors) {
                if (fail) throw std::runtime_error(\"ctor failed\");
            }
            ~ThrowingRaii() noexcept {
                if (dtors_) (*dtors_) += 1;
            }
        };
    ",
    exceptions = true,
)

sumSlice :: fn(xs: Slice(i32)) -> i64 {
    acc := 0i64
    for x in xs {
        acc += x.to(i64)
    }
    return acc
}

strLen :: fn(s: str) -> i64 = s.len().to(i64)

main :: fn() -> i64 {
    // 1. Automatic `@drop` invokes C++ `~DropCounter()` at last use / scope exit!
    drops := 0i32
    {
        guard := unsafe { stl.DropCounter.create(Ptr.of(drops), 55) }
        if drops != 0 { return -1 }
        if unsafe { guard.ping() } != 1 { return -100 }
    }
    if drops != 55 { return -2 }

    // 2. Stack-allocated `std::vector<int>` with automatic `@drop`, `Index` (`v[i] = x`),
    //    `Shaped` (`for x in v`), zero-copy `asSlice()`, and implicit `View(Slice(i32))`!
    vec_score := 0i64
    {
        v := unsafe { stl.IntVec.create() }
        // Empty container guards against `data() == nullptr`
        if !v.isEmpty() || v.len() != 0 || v.asSlice().len() != 0 { return -3 }

        unsafe {
            v.push_back(10)
            v.push_back(20)
            v.push_back(12)
        }
        // Safe mutable subscripting via synthesized `Index`
        v[1] = 25
        if v.len() != 3 || v.isEmpty() { return -4 }

        // Native `for x in v` via synthesized `Shaped + Index`
        for_sum := 0i64
        for x in v {
            for_sum += x.to(i64)
        }
        // Zero-copy `asSlice()` + implicit `View(Slice(i32))` coercion
        slice_sum := sumSlice(v.asSlice())
        view_sum := sumSlice(v)
        if for_sum != 47 || slice_sum != 47 || view_sum != 47 { return -5 }
        vec_score = for_sum // 47
        // `~std::vector<int>()` runs automatically here!
    }

    // 3. Stack-allocated `std::string` (`fromStr`, `asStr`, `View(str)`, empty guard, `@drop`)
    str_score := 0i64
    {
        empty_s := unsafe { stl.CppString.create() }
        if empty_s.asStr() != "" || !empty_s.isEmpty() { return -6 }

        s := unsafe { stl.CppString.fromStr("Hello C++ RAII!") }
        if s.len() != 15 || s.asStr() != "Hello C++ RAII!" { return -7 }
        // Implicit `View(str)` coercion directly to a Dark `str` parameter!
        if strLen(s) != 15 { return -8 }
        str_score = strLen(s) // 15
        // `~std::string()` runs automatically here!
    }

    // 4. Read-only `std::string_view` (`fromStr`, `asStr`, read-only `Index`)
    sv := unsafe { stl.CppStringView.fromStr("Dark") }
    if sv.len() != 4 || sv.asStr() != "Dark" || sv[0] != 68i8 { return -9 }

    // 5. Exception-safe `create()` calls `mem.forget` on thrown ctor so `~ThrowingRaii()`
    //    is NOT called on uninitialized memory, while a successful ctor DOES run `~ThrowingRaii()`!
    dtor_count := 0i32
    {
        match unsafe { exc.ThrowingRaii.create(Ptr.of(dtor_count), true) } {
            .ok(_) => return -10,
            .err(msg) => {
                if msg != "ctor failed" { return -11 }
            },
        }
    }
    if dtor_count != 0 { return -12 }
    {
        match unsafe { exc.ThrowingRaii.create(Ptr.of(dtor_count), false) } {
            .ok(_obj) => {},
            .err(_) => return -13,
        }
    }
    if dtor_count != 1 { return -14 }

    // 55 + 47 + 15 + 4 + 1 = 122
    return drops.to(i64) + vec_score + str_score + sv.len().to(i64) + dtor_count.to(i64)
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("C++ RAII @drop + container traits must run cleanly"),
        Value::Int(122)
    );
}
