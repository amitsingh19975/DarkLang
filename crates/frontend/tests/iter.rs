//! End-to-end tests for `std.core.iter` (`Iterator`, `IndexedIterator`,
//! `Iterable`, `.indices()`, `.enumerate()`, `.zip()`, `.rev()`),
//! `for inout` in-place mutation, Rank-N `Matrix`/`Tensor` loops, and DIL `OPT`
//! loop bounds-check elimination & hoisting.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::parser::{
    pass::{PassManager, PassRegistry, Pipeline},
    passes::{OPT, register_standard},
};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

fn compile_with_config(
    src: &str,
    mode: BuildMode,
    safety_checks: bool,
) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = mode;
    cfg.safety_checks = safety_checks;
    fe.set_build_config(cfg);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(
        core,
        "core",
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
    )
    .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]),
        Outcome::Done
    ));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` declared");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let res = lowered.map(|p| (p.built, p.roots[0].1.clone()));
    (res, report)
}

fn compile(src: &str) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    compile_with_config(src, BuildMode::Debug, true)
}

fn optimize(built: &mut dark_lang_dil::builder::Built) {
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(OPT, &registry).expect("valid OPT pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    let codes = dark_lang_diagnostics::code_registry();
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    manager
        .run(&built.ctx, &mut built.module, &consumer, &codes)
        .unwrap_or_else(|e| panic!("OPT failed: {e:?}\n{}\nIR:\n{}", capture.take(), built.text()));
}

fn run_built(built: &dark_lang_dil::builder::Built, main: &str, args: &[Value]) -> Result<Value, String> {
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(built).map_err(|e| format!("VM load failed: {e}"))?;
    vm.call(main, args).map_err(|e| format!("{e}"))
}

fn run(src: &str, args: &[Value]) -> (Value, String) {
    let (built, report) = compile(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (built, main) = built.expect("lowering succeeded");
    let ir_text = built.text();
    let val = run_built(&built, &main, args)
        .unwrap_or_else(|e| panic!("VM call failed: {e}\nIR:\n{ir_text}"));
    (val, ir_text)
}

#[test]
fn fixed_array_for_value_and_for_inout_and_adapters() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index

main :: fn() -> i64 {
    arr: FixedArray(i64, 4) = [10, 20, 30, 40]

    // 1. Direct `for x in arr` (1D IndexedIterator / Index).
    sum: i64 = 0
    for x in arr {
        sum = sum + x
    }

    // 2. `for inout x in arr` mutates elements in place with zero copy!
    for inout x in arr {
        x = x + 1
    }

    // 3. `arr.indices()` yields `FixedArray(usize, 1)`.
    idxSum: i64 = 0
    for c in arr.indices() {
        idxSum = idxSum + arr[...c]
    }

    // 4. `arr.enumerate()` yields `(FixedArray(usize, 1), i64)`.
    enumSum: i64 = 0
    for (c, v) in arr.enumerate() {
        enumSum = enumSum + c[0].to(i64, .wrap) * 100 + v
    }

    // 5. `arr.rev()` iterates in reverse order: 41, 31, 21, 11.
    revWeighted: i64 = 0
    w: i64 = 1
    for x in arr.rev() {
        revWeighted = revWeighted + x * w
        w = w * 10
    }

    // 6. `a.zip(b)` iterates lockstep.
    b: FixedArray(i64, 4) = [1, 2, 3, 4]
    dot: i64 = 0
    for (x, y) in arr.zip(b) {
        dot = dot + x * y
    }

    // Expected:
    // sum = 100
    // arr after inout = [11, 21, 31, 41] -> idxSum = 104
    // enumSum = (0+11) + (100+21) + (200+31) + (300+41) = 600 + 104 = 704
    // revWeighted = 41*1 + 31*10 + 21*100 + 11*1000 = 41 + 310 + 2100 + 11000 = 13451
    // dot = 11*1 + 21*2 + 31*3 + 41*4 = 11 + 42 + 93 + 164 = 310
    return sum + idxSum + enumSum + revWeighted + dot
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(100 + 104 + 704 + 13451 + 310), "IR:\n{ir}");
}

#[test]
fn rank_2_matrix_and_rank_3_tensor_unified_iteration() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index
use std.core.assert.{ assert }

// 2D Matrix backed by a fixed array (2x3 = 6 elements).
Mat2x3 :: struct {
    data: FixedArray(i64, 6),
}

extend Mat2x3: Index {
    Elem :: i64
    Rank :: 2
    index :: fn($m self, ...[2] i: usize) -> m i64 where m != .move {
        assert(i[0] < 2, \"row out of bounds\")
        assert(i[1] < 3, \"col out of bounds\")
        return self.data[i[0] * 3 + i[1]]
    }
}

extend Mat2x3: Shaped {
    Rank :: 2
    shape :: fn(in self) -> FixedArray(usize, 2) = [2, 3]
}

// Notice: NO `IndexedIterator`, NO `at` needed!
// `Shaped + Index` automatically bridges to `IndexedIterator` via `std.core.iter`.

main :: fn() -> i64 {
    m := Mat2x3.{ data = [1, 2, 3, 4, 5, 6] }
    n := Mat2x3.{ data = [10, 20, 30, 40, 50, 60] }
    res := Mat2x3.{ data = [0, 0, 0, 0, 0, 0] }

    // 1. Direct `for x in m` lifts to 2D nested counted loops!
    s0: i64 = 0
    for x in m {
        s0 = s0 + x
    }

    // 2. `for inout x in m` mutates every cell in place!
    for inout x in m {
        x = x * 2
    }

    // 3. Unified N-D `.indices()` with variadic splat `...c`!
    for c in m.indices() {
        res[...c] = m[...c] + n[...c]
    }

    // 4. Unified N-D `.enumerate()` yields `(FixedArray(usize, 2), i64)`!
    weighted: i64 = 0
    for (c, v) in res.enumerate() {
        r := c[0].to(i64, .wrap)
        col := c[1].to(i64, .wrap)
        weighted = weighted + (r * 10 + col) * v
    }

    // 5. Unified N-D `.zip()` in lockstep!
    zipSum: i64 = 0
    for (a, b) in m.zip(n) {
        zipSum = zipSum + a + b
    }

    // 6. `continue` (inner axis) & `break` (exits ALL nested axes) on Rank-2 `for`!
    early: i64 = 0
    for x in res {
        if x == 36 {
            continue
        }
        if x == 48 {
            break
        }
        early = early + x
    }

    // Expected:
    // s0 = 1+2+3+4+5+6 = 21
    // m after *2 = [2, 4, 6, 8, 10, 12]
    // res = [12, 24, 36, 48, 60, 72]
    // weighted = 0*12 + 1*24 + 2*36 + 10*48 + 11*60 + 12*72
    //          = 0 + 24 + 72 + 480 + 660 + 864 = 2100
    // zipSum = sum(res) = 12+24+36+48+60+72 = 252
    // early = 12 + 24 (skip 36, break on 48) = 36
    return s0 + weighted + zipSum + early
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(21 + 2100 + 252 + 36), "IR:\n{ir}");
}

#[test]
fn pull_based_iterator_and_range_and_iterable() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.iter
use std.core.option.{ Option }
use std.core.range

StepBy2 :: struct {
    cur: i64,
    end: i64,
}

extend StepBy2: Iterator {
    Item :: i64
    next :: fn(inout self) -> Option(i64) {
        if self.cur >= self.end {
            return .none
        }
        v := self.cur
        self.cur = self.cur + 2
        return .some(v)
    }
}

main :: fn() -> i64 {
    // Custom pull-based Iterator
    it := StepBy2.{ cur = 1, end = 10 }
    s1: i64 = 0
    for x in it {
        s1 = s1 + x
    }

    // Range & RangeInclusive
    s2: isize = 0
    for i in 1..5 {
        s2 = s2 + i
    }
    s3: isize = 0
    for i in 1..=5 {
        s3 = s3 + i
    }

    // s1 = 1 + 3 + 5 + 7 + 9 = 25
    // s2 = 1 + 2 + 3 + 4 = 10
    // s3 = 1 + 2 + 3 + 4 + 5 = 15
    return s1 + s2.to(i64) + s3.to(i64)
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(25 + 10 + 15), "IR:\n{ir}");
}

fn main_func_ir<'a>(ir: &'a str, main: &str) -> &'a str {
    let header = format!("func.func @\"{main}\"");
    let start = ir.find(&header).unwrap_or_else(|| panic!("missing {header} in IR:\n{ir}"));
    let rest = &ir[start..];
    match rest[header.len()..].find("\nfunc.func ") {
        Some(end) => &rest[..header.len() + end],
        None => rest,
    }
}

#[test]
fn end_to_end_bounds_check_elimination_and_hoisting_and_release_stripping() {
    // 1. Direct `for x in arr` with safetyChecks=true: after `OPT`, tautological `i < 4`
    //    is COMPLETELY ELIMINATED (0 `index out of bounds` asserts in `main`)!
    let src_arr = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index

main :: fn() -> i64 {
    arr: FixedArray(i64, 4) = [10, 20, 30, 40]
    sum: i64 = 0
    for x in arr {
        sum = sum + x
    }
    return sum
}
";
    let (built, report) = compile_with_config(src_arr, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, main) = built.expect("lowered");
    let before_ir = built.text();
    assert!(
        before_ir.contains("index out of bounds"),
        "expected bounds safety check before OPT in debug mode:\n{before_ir}"
    );
    optimize(&mut built);
    let after_ir = built.text();
    let main_ir = main_func_ir(&after_ir, &main);
    assert!(
        !main_ir.contains("index out of bounds"),
        "expected OPT to eliminate tautological `for x in arr` bounds assert in main:\n{main_ir}"
    );
    assert_eq!(run_built(&built, &main, &[]).unwrap(), Value::Int(100));

    // 2. Dynamic `for i in 0..n { sum += arr[i] }` with safetyChecks=true:
    //    `OPT` hoists the bounds check BEFORE the loop (0 bounds checks inside loop),
    //    while preserving exact runtime trapping when `n > 4`!
    let src_dyn = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.range
use std.core.index

main :: fn(n: usize) -> i64 {
    arr: FixedArray(i64, 4) = [10, 20, 30, 40]
    sum: i64 = 0
    for i in 0..n {
        sum = sum + arr[i]
    }
    return sum
}
";
    let (built_dyn, report_dyn) = compile_with_config(src_dyn, BuildMode::Debug, true);
    assert!(report_dyn.is_empty(), "diagnostics:\n{report_dyn}");
    let (mut built_dyn, main_dyn) = built_dyn.expect("lowered");
    optimize(&mut built_dyn);
    let after_dyn = built_dyn.text();
    let main_dyn_ir = main_func_ir(&after_dyn, &main_dyn);
    let loop_pos = main_dyn_ir
        .find("affine.for")
        .or_else(|| main_dyn_ir.find("scf.for"));
    if let Some(pos) = loop_pos {
        assert!(
            !main_dyn_ir[pos..].contains("index out of bounds"),
            "expected bounds check hoisted BEFORE loop in `0..n`:\n{main_dyn_ir}"
        );
    }
    assert!(
        main_dyn_ir.contains("index out of bounds"),
        "expected hoisted bounds `cf.assert` to remain before loop:\n{main_dyn_ir}"
    );
    assert_eq!(run_built(&built_dyn, &main_dyn, &[Value::Int(0)]).unwrap(), Value::Int(0));
    assert_eq!(run_built(&built_dyn, &main_dyn, &[Value::Int(4)]).unwrap(), Value::Int(100));
    assert!(
        run_built(&built_dyn, &main_dyn, &[Value::Int(5)]).is_err(),
        "out-of-bounds `n = 5` must still trap after hoisting!"
    );

    // 3. Release mode (`safety_checks = false`): bounds `cf.assert` is stripped at comptime even before OPT!
    let (built_rel, report_rel) = compile_with_config(src_dyn, BuildMode::Release, false);
    assert!(report_rel.is_empty(), "diagnostics:\n{report_rel}");
    let (built_rel, _) = built_rel.expect("lowered");
    let rel_ir = built_rel.text();
    assert!(
        !rel_ir.contains("index out of bounds"),
        "expected zero bounds `cf.assert` in release mode (`safetyChecks == false`):\n{rel_ir}"
    );

    // 4. 2D Matrix `for x in m`: BOTH `row out of bounds` AND `col out of bounds` are
    //    eliminated from `main` by `OPT` (innermost-first across the 2D `affine.for` nest)!
    let src_2d = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index
use std.core.assert.{ assert }

Mat2x3 :: struct {
    data: FixedArray(i64, 6),
}

extend Mat2x3: Index {
    Elem :: i64
    Rank :: 2
    index :: fn(in self, ...[2] i: usize) -> in i64 {
        assert(i[0] < 2, \"row out of bounds\")
        assert(i[1] < 3, \"col out of bounds\")
        return self.data[i[0] * 3 + i[1]]
    }
}

extend Mat2x3: Shaped {
    Rank :: 2
    shape :: fn(in self) -> FixedArray(usize, 2) = [2, 3]
}

main :: fn() -> i64 {
    m := Mat2x3.{ data = [1, 2, 3, 4, 5, 6] }
    sum: i64 = 0
    for x in m {
        sum = sum + x
    }
    return sum
}
";
    let (built_2d, report_2d) = compile_with_config(src_2d, BuildMode::Debug, true);
    assert!(report_2d.is_empty(), "diagnostics:\n{report_2d}");
    let (mut built_2d, main_2d) = built_2d.expect("lowered");
    optimize(&mut built_2d);
    let after_2d = built_2d.text();
    let main_2d_ir = main_func_ir(&after_2d, &main_2d);
    assert!(
        !main_2d_ir.contains("row out of bounds") && !main_2d_ir.contains("col out of bounds"),
        "expected OPT to eliminate BOTH 2D bounds asserts in `for x in m`:\n{main_2d_ir}"
    );
    assert_eq!(run_built(&built_2d, &main_2d, &[]).unwrap(), Value::Int(21));

    // 5. Dynamic lower+upper bound `for i in lo..hi { sum += arr[i] }`:
    //    `OPT` hoists the bounds check BEFORE the loop even when `lo` is dynamic!
    let src_range = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.range
use std.core.index

main :: fn(lo: usize, hi: usize) -> i64 {
    arr: FixedArray(i64, 5) = [1, 2, 4, 8, 16]
    sum: i64 = 0
    for i in lo..hi {
        sum = sum + arr[i]
    }
    return sum
}
";
    let (built_rng, report_rng) = compile_with_config(src_range, BuildMode::Debug, true);
    assert!(report_rng.is_empty(), "diagnostics:\n{report_rng}");
    let (mut built_rng, main_rng) = built_rng.expect("lowered");
    optimize(&mut built_rng);
    let after_rng = built_rng.text();
    let main_rng_ir = main_func_ir(&after_rng, &main_rng);
    if let Some(pos) = main_rng_ir.find("affine.for").or_else(|| main_rng_ir.find("scf.for")) {
        assert!(
            !main_rng_ir[pos..].contains("index out of bounds"),
            "expected dynamic `lo..hi` bounds check hoisted BEFORE loop:\n{main_rng_ir}"
        );
    }
    assert_eq!(run_built(&built_rng, &main_rng, &[Value::Int(1), Value::Int(4)]).unwrap(), Value::Int(14));
    assert_eq!(run_built(&built_rng, &main_rng, &[Value::Int(4), Value::Int(2)]).unwrap(), Value::Int(0));
    assert!(run_built(&built_rng, &main_rng, &[Value::Int(1), Value::Int(6)]).is_err());

    // 6. Stencil `for i in 0..n { sum += arr[i + 1] }` in debug mode (`safetyChecks = true`):
    //    BOTH the `i + 1` overflow assert AND the bounds assert hoist BEFORE the loop!
    let src_stencil = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.range
use std.core.index

main :: fn(n: usize) -> i64 {
    arr: FixedArray(i64, 5) = [10, 20, 30, 40, 50]
    sum: i64 = 0
    for i in 0..n {
        sum = sum + arr[i + 1]
    }
    return sum
}
";
    let (built_st, report_st) = compile_with_config(src_stencil, BuildMode::Debug, true);
    assert!(report_st.is_empty(), "diagnostics:\n{report_st}");
    let (mut built_st, main_st) = built_st.expect("lowered");
    optimize(&mut built_st);
    let after_st = built_st.text();
    let main_st_ir = main_func_ir(&after_st, &main_st);
    if let Some(pos) = main_st_ir.find("affine.for").or_else(|| main_st_ir.find("scf.for")) {
        assert!(
            !main_st_ir[pos..].contains("index out of bounds")
                && !main_st_ir[pos..].contains("uadd.with.overflow"),
            "expected BOTH stencil bounds and `i + 1` uadd overflow asserts hoisted BEFORE loop:\n{main_st_ir}"
        );
        assert!(
            main_st_ir[..pos].contains("index out of bounds"),
            "expected hoisted stencil bounds check before loop:\n{main_st_ir}"
        );
    }
    assert_eq!(run_built(&built_st, &main_st, &[Value::Int(4)]).unwrap(), Value::Int(140));
    assert_eq!(run_built(&built_st, &main_st, &[Value::Int(0)]).unwrap(), Value::Int(0));
    assert!(run_built(&built_st, &main_st, &[Value::Int(5)]).is_err());
}

#[test]
fn rank_3_tensor_and_zip_shape_mismatch_trap_and_iterable_wrapper() {
    // 1. Rank-3 Tensor (2x2x3 = 12 elements) + Iterable container delegating via `iter(in self)`.
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index
use std.core.assert.{ assert }

Tensor3 :: struct {
    dims: FixedArray(usize, 3),
    data: FixedArray(i64, 12),
}

extend Tensor3: Index {
    Elem :: i64
    Rank :: 3
    index :: fn($m self, ...[3] i: usize) -> m i64 where m != .move {
        assert(i[0] < self.dims[0], \"d0 oob\")
        assert(i[1] < self.dims[1], \"d1 oob\")
        assert(i[2] < self.dims[2], \"d2 oob\")
        stride0 := self.dims[1] * self.dims[2]
        return self.data[i[0] * stride0 + i[1] * self.dims[2] + i[2]]
    }
}

extend Tensor3: Shaped {
    Rank :: 3
    shape :: fn(in self) -> FixedArray(usize, 3) = self.dims
}

// Wrapper implementing `Iterable` (`iter`) returning a `Tensor3`!
TensorBox :: struct {
    inner: Tensor3,
}

extend TensorBox: Iterable {
    Iter :: Tensor3
    iter :: fn(in self) -> Tensor3 = self.inner
}

main :: fn(mismatch: i64) -> i64 {
    t := Tensor3.{
        dims = [2, 2, 3],
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    }
    for inout v in t {
        v = v + 10
    }
    sum: i64 = 0
    for (c, v) in t.enumerate() {
        coord := c[0].to(i64, .wrap) + c[1].to(i64, .wrap) + c[2].to(i64, .wrap)
        sum = sum + coord + v
    }

    // Iterate via `Iterable.iter(in self)`
    bx := TensorBox.{ inner = t }
    boxSum: i64 = 0
    for v in bx {
        boxSum = boxSum + v
    }

    // Dynamic shape mismatch check in `.zip()` traps when `mismatch != 0`!
    if mismatch != 0 {
        other := Tensor3.{
            dims = [2, 3, 2],
            data = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }
        for (a, b) in t.zip(other) {
            sum = sum + a + b
        }
    }

    // t after +10 = [11..=22], sum(t) = 198
    // sum of (d0+d1+d2) over 2x2x3 = 6*(0+1) + 6*(0+1) + 4*(0+1+2) = 6 + 6 + 12 = 24
    // sum = 198 + 24 = 222; boxSum = 198; total = 420
    return sum + boxSum
}
";
    let (built, report) = compile_with_config(src, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (built, main) = built.expect("lowered");
    assert_eq!(run_built(&built, &main, &[Value::Int(0)]).unwrap(), Value::Int(420));
    let err = run_built(&built, &main, &[Value::Int(1)]).unwrap_err();
    assert!(
        err.contains("zipped iterators must have matching shapes"),
        "expected shape-mismatch assert trap, got: {err}"
    );
}

#[test]
fn computed_fill_view_and_pinned_container_iteration() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index
use std.core.marker

// 1. Virtual computed view (no backing storage -> `Shaped` + `IndexedIterator`, NOT `Index`).
Fill :: struct($T: type, $R: usize) {
    dims: FixedArray(usize, R),
    val: T,
}

extend Fill($T, $R): Shaped, IndexedIterator {
    Rank :: R
    Elem :: T
    shape :: fn(in self) -> FixedArray(usize, R) = self.dims
    at :: fn(in self, ...[R] i: usize) -> T = self.val
}

// 2. `: ~Move` element inside a container: `for`, `for inout`, and `.indices()` all work zero-copy!
Worker :: struct: ~Move {
    id: i64,
    load: i64,
}

main :: fn() -> i64 {
    // Virtual 2x3 tensor filled with 7
    f := Fill(i64, 2).{ dims = [2, 3], val = 7 }
    fillSum: i64 = 0
    for (c, v) in f.enumerate() {
        fillSum = fillSum + c[0].to(i64, .wrap) + c[1].to(i64, .wrap) + v
    }

    // FixedArray of @pinned Worker: zero-copy `for`, `for inout`, and `.indices()`!
    workers: FixedArray(Worker, 3) = [
        Worker.{ id = 1, load = 10 },
        Worker.{ id = 2, load = 20 },
        Worker.{ id = 3, load = 30 },
    ]
    for inout w in workers {
        w.load = w.load + w.id
    }
    wSum: i64 = 0
    for w in workers {
        wSum = wSum + w.load
    }
    idxSum: i64 = 0
    for c in workers.indices() {
        idxSum = idxSum + workers[...c].id
    }

    // fillSum: 6*7 + sum(r+c for r in 0..2, c in 0..3) = 42 + (0+1+2 + 1+2+3) = 42 + 9 = 51
    // wSum: (10+1) + (20+2) + (30+3) = 66
    // idxSum: 1 + 2 + 3 = 6
    return fillSum + wSum + idxSum
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(51 + 66 + 6), "IR:\n{ir}");
}

#[test]
fn swift_closure_adapters_and_fused_consumers_1d_and_nd() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index
use std.core.range
use std.core.option.{ Option }
use std.core.assert.{ assert }

Mat2x2 :: struct {
    data: FixedArray(i64, 4),
}

extend Mat2x2: Index {
    Elem :: i64
    Rank :: 2
    index :: fn(in self, ...[2] i: usize) -> in i64 {
        assert(i[0] < 2, \"r oob\")
        assert(i[1] < 2, \"c oob\")
        return self.data[i[0] * 2 + i[1]]
    }
}

extend Mat2x2: Shaped {
    Rank :: 2
    shape :: fn(in self) -> FixedArray(usize, 2) = [2, 2]
}

main :: fn(factor: i64) -> i64 {
    arr: FixedArray(i64, 5) = [10, 20, 30, 40, 50]
    b: FixedArray(i64, 2) = [2, 3]

    // 1. Swift shorthand `{ $0 * factor }` capturing parameter + `.sum()` (stays IndexedIterator!)
    s1 := arr.map { $0 * factor }.sum()                  // 150 * 3 = 450

    // 2. 1D IndexedIterator `.skip`, `.take`, `.stepBy`, `.chain`, `.product()`, `.count()`
    s2 := arr.skip(1).take(3).stepBy(2).sum()            // [20, 40] -> 60
    s3 := arr.take(2).chain(b).count().to(i64, .wrap)       // 4
    s4 := b.product()                                    // 6

    // 3. `.filter`, `.filterMap`, `.takeWhile`, `.skipWhile`, `.fold` with Swift shorthand closures
    s5 := arr.filter { $0 > 20 }.map { $0 + 1 }.fold(0i64) { $0 + $1 }  // 31 + 41 + 51 = 123
    s6 := arr.filterMap { if $0 >= 30 { Option(i64).some($0 / 10) } else { .none } }.sum() // 3 + 4 + 5 = 12
    s7 := arr.takeWhile { $0 < 35 }.count().to(i64, .wrap)  // 3
    s8 := arr.skipWhile { $0 < 35 }.sum()                // 40 + 50 = 90

    // 4. `.any`, `.all`, `.find`, `.min`, `.max`, `.forEach` with mutable capture!
    has30 := arr.any { $0 == 30 }
    allPos := arr.all { $0 > 0 }
    found := match (arr.find { $0 > 25 }) { .some(v) => v, .none => 0 } // 30
    lo := match arr.min() { .some(v) => v, .none => 0 }                 // 10
    hi := match arr.max() { .some(v) => v, .none => 0 }                 // 50
    forEachSum: i64 = 0
    arr.forEach { forEachSum = forEachSum + $0 }                        // 150

    // 5. Pull-based `Range` rvalue chaining: `.filter`, `.map`, `.skip`, `.take`, `.stepBy`, `.enumerate`, `.zip`, `.chain`
    r1 := (1i64..=10i64).filter { $0 % 2 == 0 }.map { $0 * 3 }.sum()    // (2+4+6+8+10)*3 = 90
    r2 := (1i64..10i64).skip(2).take(4).stepBy(2).sum()                 // [3, 5] -> 8
    r3 := (1i64..4i64).chain(10i64..13i64).zip(0i64..6i64).map { |(a, b)| a + b }.sum() // (1+2+3+10+11+12) + (0+1+2+3+4+5) = 39 + 15 = 54
    r4 := (10i64..13i64).enumerate().fold(0i64) { |acc, pair| acc + pair.0.to(i64, .wrap) + pair.1 } // (0+10)+(1+11)+(2+12) = 36

    // 6. Rank-2 Matrix `.map { $0 * $0 }.sum()` & `.count()` (stays 2D IndexedIterator!)
    m := Mat2x2.{ data = [1, 2, 3, 4] }
    mSq := m.map { $0 * $0 }.sum()                       // 1 + 4 + 9 + 16 = 30
    mCnt := m.count().to(i64, .wrap)                        // 4

    if !has30 || !allPos {
        return -1
    }
    return s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + found + lo + hi + forEachSum + r1 + r2 + r3 + r4 + mSq + mCnt
}
";
    let (val, ir) = run(src, &[Value::Int(3)]);
    let expected = 450 + 60 + 4 + 6 + 123 + 12 + 3 + 90 + 30 + 10 + 50 + 150 + 90 + 8 + 54 + 36 + 30 + 4;
    assert_eq!(val, Value::Int(expected), "IR:\n{ir}");
}

#[test]
fn opt_fuses_map_closure_and_eliminates_call_indirect_and_bounds_checks() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.index

main :: fn(factor: i64) -> i64 {
    arr: FixedArray(i64, 4) = [10, 20, 30, 40]
    m := arr.map { $0 * factor + 1 }
    return m.sum()
}
";
    let (built, report) = compile_with_config(src, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, main) = built.expect("lowered");
    optimize(&mut built);
    let after_ir = built.text();
    let main_ir = main_func_ir(&after_ir, &main);
    assert!(
        !main_ir.contains("func.call_indirect"),
        "expected OPT to devirtualize and inline closure in `arr.map {{ ... }}.sum()`:\n{main_ir}"
    );
    assert!(
        !main_ir.contains("index out of bounds"),
        "expected OPT to eliminate bounds check in fused `arr.map {{ ... }}.sum()`:\n{main_ir}"
    );
    assert_eq!(run_built(&built, &main, &[Value::Int(3)]).unwrap(), Value::Int(304));
}

#[test]
fn opt_fuses_curried_map_and_filter_to_single_affine_loop_with_zero_allocas() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.slice

add :: fn(a: i64, b: i64) -> i64 = a + b

@export
map_gt_zero :: fn(xs: Slice(i64)) -> i64 {
    return xs.map(_ > 0).fold(0i64, { |acc, ok| if ok { acc + 1i64 } else { acc } })
}

@export
map_mul_add_capture :: fn(xs: Slice(i64), scale: i64, bias: i64) -> i64 {
    return xs.map(_ * scale + bias).sum()
}

@export
filter_gt_zero_sum :: fn(xs: Slice(i64)) -> i64 {
    return xs.filter(_ > 0).map(_ * 2).sum()
}

@export
filter_gt_x_count :: fn(xs: Slice(i64), limit: i64) -> usize {
    return xs.filter(_ > limit).count()
}

@export
map_partial_add :: fn(xs: Slice(i64), k: i64) -> i64 {
    return xs.map(add(k, _)).sum()
}

main :: fn() -> i64 {
    arr: FixedArray(i64, 8) = [-2, -1, 0, 1, 2, 3, 4, 5]
    xs := arr.asView()
    a := map_gt_zero(xs)
    b := map_mul_add_capture(xs, 3, 1)
    c := filter_gt_zero_sum(xs)
    d := filter_gt_x_count(xs, 2).to(i64)
    e := map_partial_add(xs, 5)
    // 5 + 44 + 30 + 3 + 52 = 134
    return a + b + c + d + e
}
";
    let (built, report) = compile_with_config(src, BuildMode::Release, false);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, main) = built.expect("lowered");
    optimize(&mut built);
    let after_ir = built.text();
    for fname in [
        "map_gt_zero",
        "map_mul_add_capture",
        "filter_gt_zero_sum",
        "filter_gt_x_count",
        "map_partial_add",
    ] {
        let marker = format!("func.func @{fname}(");
        let start = after_ir
            .find(&marker)
            .unwrap_or_else(|| panic!("missing {marker} in IR:\n{after_ir}"));
        let rest = &after_ir[start..];
        let end = rest[1..]
            .find("\nfunc.func ")
            .map(|i| i + 1)
            .unwrap_or(rest.len());
        let body = &rest[..end];
        assert!(
            !body.contains("func.call_indirect"),
            "expected zero `func.call_indirect` in `{fname}`:\n{body}"
        );
        assert!(
            !body.contains("llvm.alloca"),
            "expected zero `llvm.alloca` (no closure env / adapter structs) in `{fname}`:\n{body}"
        );
        // the iterator terminals loop with `while`, which `loop-raise` makes an `scf.for`: either is a counted loop
        assert!(
            body.contains("affine.for") || body.contains("scf.for"),
            "expected a counted loop (`affine.for` or `scf.for`) in `{fname}`:\n{body}"
        );
    }
    assert_eq!(run_built(&built, &main, &[]).unwrap(), Value::Int(134));
}

#[test]
fn opt_fuses_iter_take_and_iter_zip_on_indexed_iter_1d_to_affine_for() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.slice

@export
take_pull_sum :: fn(xs: Slice(i64), n: usize) -> i64 {
    return xs.toIter().take(n).sum()
}

@export
zip_pull_dot :: fn(xs: Slice(i64), ys: Slice(i64)) -> i64 {
    return xs.toIter().zip(ys.toIter()).map { |(a, b)| a * b }.sum()
}

main :: fn() -> i64 {
    a: FixedArray(i64, 5) = [1, 2, 3, 4, 5]
    b: FixedArray(i64, 3) = [10, 20, 30]
    // take(3) of [1,2,3,4,5] = 6; take(10) = 15
    t1 := take_pull_sum(a.asView(), 3)
    t2 := take_pull_sum(a.asView(), 10)
    // zip([1,2,3,4,5], [10,20,30]) -> 1*10 + 2*20 + 3*30 = 140
    z := zip_pull_dot(a.asView(), b.asView())
    return t1 + t2 + z
}
";
    let (built, report) = compile_with_config(src, BuildMode::Release, false);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, main) = built.expect("lowered");
    optimize(&mut built);
    let after_ir = built.text();
    for fname in ["take_pull_sum", "zip_pull_dot"] {
        let marker = format!("func.func @{fname}(");
        let start = after_ir
            .find(&marker)
            .unwrap_or_else(|| panic!("missing {marker} in IR:\n{after_ir}"));
        let rest = &after_ir[start..];
        let end = rest[1..]
            .find("\nfunc.func ")
            .map(|i| i + 1)
            .unwrap_or(rest.len());
        let body = &rest[..end];
        assert!(
            !body.contains("func.call_indirect"),
            "expected zero `func.call_indirect` in `{fname}`:\n{body}"
        );
        assert!(
            !body.contains("llvm.alloca"),
            "expected zero `llvm.alloca` in `{fname}`:\n{body}"
        );
        // a vectorized main loop and its remainder are `scf.for`
        assert!(
            body.contains("affine.for") || body.contains("scf.for"),
            "expected a counted loop (`affine.for` or `scf.for`) in `{fname}`:\n{body}"
        );
    }
    assert_eq!(run_built(&built, &main, &[]).unwrap(), Value::Int(6 + 15 + 140));
}

#[test]
fn option_fast_iterator_and_auto_empty_nonempty_slice_detection_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array
use std.core.iter
use std.core.option.{ Option }
use std.core.slice.{ Slice }

@export
opt_filter_map_sum :: fn(x: Option(i64)) -> i64 {
    return x.iter().filter { $0 > 0 }.map { $0 * 3 + 1 }.sum()
}

@export
non_empty_slice_first_last :: fn(xs: Slice(i64)) -> i64 {
    if xs.isEmpty() {
        return 0
    }
    a := xs[0]
    b := xs[xs.len() -% 1]
    c := match xs.first() {
        .some(v) => v,
        .none => -999,
    }
    d := match xs.last() {
        .some(v) => v,
        .none => -999,
    }
    return a + b + c + d
}

@export
empty_slice_loop_eliminated :: fn(xs: Slice(i64)) -> i64 {
    if xs.isEmpty() {
        total: i64 = 42
        for x in xs {
            total = total + x
        }
        return total
    }
    return 0
}

@export
static_non_empty_array_slice :: fn() -> i64 {
    arr: FixedArray(i64, 3) = [10, 20, 30]
    xs := arr.asView()
    if xs.isEmpty() {
        return -999
    }
    return xs[0] + xs[xs.len() -% 1]
}

main :: fn() -> i64 {
    // 1. Option as Iterable (`for x in opt`) and FastIterator (`.iter().filter().map().sum()`)
    acc: i64 = 0
    o1: Option(i64) = .some(10)
    o2: Option(i64) = .none
    for v in o1 {
        acc = acc + v
    }
    for v in o2 {
        acc = acc + v
    }
    if acc != 10 { return 1 }

    if opt_filter_map_sum(.some(5)) != 16 { return 2 }
    if opt_filter_map_sum(.some(-3)) != 0 { return 3 }
    if opt_filter_map_sum(.none) != 0 { return 4 }

    // 2. Automatic empty / non-empty Slice detection
    empty := Slice(i64).empty()
    if non_empty_slice_first_last(empty) != 0 { return 5 }
    if empty_slice_loop_eliminated(empty) != 42 { return 6 }

    arr: FixedArray(i64, 3) = [10, 20, 30]
    if non_empty_slice_first_last(arr.asView()) != 80 { return 7 }
    if empty_slice_loop_eliminated(arr.asView()) != 0 { return 8 }
    if static_non_empty_array_slice() != 40 { return 9 }

    return 0
}
";
    // Test with Debug safety checks ON so `xs[0]` / `xs[len - 1]` emit real `cf.assert` bounds checks
    // before optimization, proving VRP eliminates them automatically!
    let (built, report) = compile_with_config(src, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, main) = built.expect("lowered");
    optimize(&mut built);
    let after_ir = built.text();

    let extract_fn = |fname: &str| -> &str {
        let marker = format!("func.func @{fname}(");
        let start = after_ir
            .find(&marker)
            .unwrap_or_else(|| panic!("missing {marker}:\n{after_ir}"));
        let rest = &after_ir[start..];
        let end = rest[1..].find("\nfunc.func ").map(|i| i + 1).unwrap_or(rest.len());
        &rest[..end]
    };

    let opt_body = extract_fn("opt_filter_map_sum");
    assert!(
        !opt_body.contains("scf.while") && !opt_body.contains("scf.for") && !opt_body.contains("affine.for"),
        "expected ZERO loop in `opt_filter_map_sum`:\n{opt_body}"
    );
    assert!(
        !opt_body.contains("llvm.alloca") && !opt_body.contains("func.call_indirect"),
        "expected zero alloca and zero call_indirect in `opt_filter_map_sum`:\n{opt_body}"
    );

    let nes_body = extract_fn("non_empty_slice_first_last");
    assert!(
        !nes_body.contains("index out of bounds"),
        "expected ZERO bounds-check `cf.assert` after `if xs.isEmpty()`:\n{nes_body}"
    );
    assert!(
        !nes_body.contains("-999"),
        "expected dead `.none` arms of `xs.first()`/`xs.last()` to fold away:\n{nes_body}"
    );
    assert!(
        nes_body.matches("memref.load").count() == 2,
        "expected `xs[0]`+`xs.first()` and `xs[len-1]`+`xs.last()` to fold to just 2 loads:\n{nes_body}"
    );

    let emp_body = extract_fn("empty_slice_loop_eliminated");
    assert!(
        !emp_body.contains("scf.for") && !emp_body.contains("affine.for"),
        "expected zero-trip loop over statically empty Slice to be erased:\n{emp_body}"
    );

    let lit_body = extract_fn("static_non_empty_array_slice");
    assert!(
        !lit_body.contains("index out of bounds")
            && !lit_body.contains("-999")
            && !lit_body.contains("cf.cond_br"),
        "expected static non-empty slice checks & dead branch to fold away:\n{lit_body}"
    );

    assert_eq!(run_built(&built, &main, &[]).unwrap(), Value::Int(0));
}

#[test]
fn struct_invariants_check_construction_and_eliminate_bounds_checks_end_to_end() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.assert.{ assert }
use std.core.array
use std.core.slice.{ Slice }

@invariant(self.x >= 1 && self.x <= 100)
Percent :: struct {
    x: i64,
}

@invariant(self.len <= self.buf.len())
BoundedBuf :: struct {
    buf: Slice(i64),
    len: usize,
}

@export
use_percent :: fn(p: Percent) -> i64 {
    assert(p.x > 0, \"must be positive\")
    assert(p.x <= 100, \"must be <= 100\")
    if p.x == 0 {
        return -999
    }
    return p.x
}

@export
read_bounded_at :: fn(b: in BoundedBuf, i: usize) -> i64 {
    if i >= b.len {
        return 0
    }
    // `i < b.len` and `@invariant(self.len <= self.buf.len())` => `i < b.buf.len()`!
    return b.buf[i]
}

main :: fn() -> i64 {
    p := Percent.{ x = 42 }
    if use_percent(p) != 42 { return 1 }

    arr: FixedArray(i64, 4) = [10, 20, 30, 40]
    bb := BoundedBuf.{ buf = arr.asView(), len = 3 }
    if read_bounded_at(bb, 0) != 10 { return 2 }
    if read_bounded_at(bb, 2) != 30 { return 3 }
    if read_bounded_at(bb, 3) != 0 { return 4 }

    return 0
}
";
    let (built, report) = compile_with_config(src, BuildMode::Debug, true);
    assert!(report.is_empty(), "diagnostics:\n{report}");
    let (mut built, main) = built.expect("lowered");
    optimize(&mut built);
    let after_ir = built.text();

    let extract_fn = |fname: &str| -> &str {
        let marker = format!("func.func @{fname}(");
        let start = after_ir
            .find(&marker)
            .unwrap_or_else(|| panic!("missing {marker}:\n{after_ir}"));
        let rest = &after_ir[start..];
        let end = rest[1..].find("\nfunc.func ").map(|i| i + 1).unwrap_or(rest.len());
        &rest[..end]
    };

    let pct_ir = extract_fn("use_percent");
    assert!(
        !pct_ir.contains("cf.assert") && !pct_ir.contains("-999") && !pct_ir.contains("cf.cond_br"),
        "expected @invariant(self.x >= 1 && self.x <= 100) to eliminate all asserts & dead branch:\n{pct_ir}"
    );

    let bbuf_ir = extract_fn("read_bounded_at");
    assert!(
        !bbuf_ir.contains("index out of bounds"),
        "expected @invariant(self.len <= self.buf.len()) to eliminate `b.buf[i]` bounds check:\n{bbuf_ir}"
    );

    assert_eq!(run_built(&built, &main, &[]).unwrap(), Value::Int(0));

    // Verify invalid struct construction traps in debug mode (`safety_checks = true`)!
    let bad_src = "\
use std.core.base
use std.core.ops

@invariant(self.x >= 1 && self.x <= 100)
Percent :: struct {
    x: i64,
}

main :: fn() -> i64 {
    p := Percent.{ x = 0 }
    return p.x
}
";
    let (bad_built, bad_report) = compile_with_config(bad_src, BuildMode::Debug, true);
    assert!(bad_report.is_empty(), "diagnostics:\n{bad_report}");
    let (bad_built, bad_main) = bad_built.expect("lowered");
    let err = run_built(&bad_built, &bad_main, &[]).expect_err("expected invariant trap");
    assert!(
        err.contains("struct invariant violated"),
        "expected `struct invariant violated` trap, got: {err}"
    );

    // Verify unknown field in `@invariant` is diagnosed at compile time.
    let err_src = "\
use std.core.base
use std.core.ops

@invariant(self.nope >= 0)
Bad :: struct {
    x: i64,
}

main :: fn() -> i64 {
    b := Bad.{ x = 1 }
    return b.x
}
";
    let (_, err_report) = compile_with_config(err_src, BuildMode::Debug, true);
    assert!(
        err_report.contains("unknown field `nope`"),
        "expected compile-time error for unknown invariant field:\n{err_report}"
    );
}
