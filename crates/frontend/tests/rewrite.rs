//! End-to-end integration tests for Phase 3: Unified `rewrite` + `@fact` + `@cost` + `hl-egraph`.
//!
//! Covers:
//! 1. Bidirectional commutation + involution (`rev(mapStep(rev(xs), f))` -> `mapStep(xs, f)`),
//!    including method-call syntax inside `extend`.
//! 2. `@fact` lattice propagation (`Sorted`) + `@cost(work = ...)` upgrade (`contains` -> `binarySearch`)
//!    with automatic demand-lowering of RHS target callees.
//! 3. `Unique(x)` buffer donation with strict linearity enforcement (`singleUse` rewrites, `sharedUse` stays safe).
//! 4. Multi-pattern join (`a := mySin(x), b := myCos(x) => { p := mySinCos(x); a => p.0; b => p.1 }`)
//!    fusing into a single shared `mySinCos` call via DAG-aware `@cost(cycles = ...)` extraction.
//! 5. Built-in `Range(x).lo >= 0` guard integrated with Dark's `T within lo..=hi` range types.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::parser::{
    pass::{PassManager, PassRegistry, Pipeline},
    passes::register_standard,
};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::{Program, lower};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

fn lower_roots(src: &str, root_names: &[&str], mode: BuildMode) -> Result<Program, String> {
    lower_roots_with_std(src, root_names, mode, false)
}

fn lower_roots_with_std(src: &str, root_names: &[&str], mode: BuildMode, full_std: bool) -> Result<Program, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = mode;
    cfg.safety_checks = false;
    fe.session.build = cfg;
    let core = fe.add_package("std");
    if full_std {
        fe.set_workspace(Workspace::std(core));
        fe.add_dir(
            core,
            std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
        )
        .expect("std");
    } else {
        fe.add_dir_under(
            core,
            "core",
            std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
        )
        .expect("core");
        fe.set_workspace(Workspace::core(core));
    }
    let pkg = fe.add_package("app");
    let full = format!("use std.core.base\nuse.syntax std.core.syntax\n{src}");
    let f = fe.add_file(pkg, "main.dk", full);
    let key = fe.key(UnitId::File(f), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));

    let roots: Vec<EntityId> = root_names
        .iter()
        .map(|&name| {
            (0..fe.session.entities.len())
                .map(|i| EntityId::new(i as i32))
                .find(|&e| {
                    let ent = fe.session.entities.get(e);
                    ent.file == f
                        && matches!(ent.kind, EntityKind::Function(_))
                        && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == name)
                })
                .unwrap_or_else(|| panic!("missing root function `{name}`"))
        })
        .collect();

    let lowered = lower(&mut fe, &roots);
    let report = consumer.take();
    let prog = lowered.map_err(|e| format!("{e}\n{report}"))?;
    if !report.is_empty() {
        return Err(report);
    }
    Ok(prog)
}

fn run_pipeline(prog: &mut Program, spec: &str) -> Result<(), String> {
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(spec, &registry).map_err(|e| format!("bad pipeline `{spec}`: {e}"))?;
    let mut pm = PassManager::new();
    pm.set_pipeline(pipeline);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    pm.run(&prog.built.ctx, &mut prog.built.module, &consumer, &codes)
        .map_err(|_| format!("pipeline `{spec}` failed:\n{}", capture.take()))?;
    Ok(())
}

fn eval_vm(prog: &Program, fn_sym: &str, args: &[Value]) -> Value {
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built)
        .unwrap_or_else(|e| panic!("VM load failed:\n{e}\nIR:\n{}", prog.built.text()));
    vm.call(fn_sym, args)
        .unwrap_or_else(|e| panic!("VM call `{fn_sym}` failed: {e}"))
}

fn fn_section<'a>(ir: &'a str, sym: &str) -> &'a str {
    let quoted = format!("func.func @\"{sym}\"(");
    let plain = format!("func.func @{sym}(");
    let (needle, start) = if let Some(i) = ir.find(&quoted) {
        (quoted, i)
    } else if let Some(i) = ir.find(&plain) {
        (plain, i)
    } else {
        panic!("missing `{quoted}` or `{plain}` in IR:\n{ir}");
    };
    let rest = &ir[start..];
    if let Some(next) = rest[needle.len()..].find("\nfunc.func ") {
        &rest[..needle.len() + next]
    } else {
        rest
    }
}

fn count_calls(section: &str, name: &str) -> usize {
    section.matches(&format!("func.call @\"{name}$")).count()
        + section.matches(&format!("func.call @{name}(")).count()
        + section.matches(&format!("func.call @\"{name}\"(")).count()
}

#[test]
fn rewrite_bidirectional_commutation_and_involution_end_to_end() {
    let src = r#"
rev :: fn(xs: i64) -> i64 {
    return 0 - xs
}

mapStep :: fn(xs: i64, f: i64) -> i64 {
    return xs * f
}

seqLaws :: rewrite(xs: i64, f: i64) {
    rev(rev(xs)) => xs
    rev(mapStep(xs, f)) <=> mapStep(rev(xs), f)
}

main :: fn(xs: i64, f: i64) -> i64 {
    return rev(mapStep(rev(xs), f))
}
"#;
    let mut prog = lower_roots(src, &["main"], BuildMode::Release).expect("lower");
    let before = prog.built.text();
    let main_sym = prog.roots[0].1.clone();
    let before_val = eval_vm(&prog, &main_sym, &[Value::Int(10), Value::Int(3)]);
    assert_eq!(before_val, Value::Int(30));
    assert!(before.contains("\"rewrite.rule\""), "expected rewrite.rule in DIL:\n{before}");
    assert_eq!(count_calls(fn_section(&before, &main_sym), "rev"), 2, "{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let main_after = fn_section(&after, &main_sym);
    assert_eq!(count_calls(main_after, "rev"), 0, "expected both rev calls eliminated:\n{main_after}");
    assert_eq!(count_calls(main_after, "mapStep"), 1, "{main_after}");
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(10), Value::Int(3)]), before_val);
}

#[test]
fn rewrite_sorted_fact_lattice_and_cost_upgrade_end_to_end() {
    let src = r#"
@fact Sorted :: fn(xs: i64) -> bool

@cost(work = .nLogN)
sortVec :: fn(xs: i64) -> i64 {
    return xs + 1
}

@cost(work = .linear)
filterVec :: fn(xs: i64, p: i64) -> i64 {
    return xs + p
}

@cost(work = .linear)
contains :: fn(xs: i64, k: i64) -> i64 {
    return xs * 10 + k
}

@cost(work = .logN)
binarySearch :: fn(xs: i64, k: i64) -> i64 {
    return xs * 10 + k
}

rewrite(xs: i64, p: i64, k: i64) {
    Sorted(sortVec(xs)) => true
    Sorted(filterVec(xs, p)) => Sorted(xs)
    sortVec(xs) => xs if Sorted(xs)
    contains(xs, k) => binarySearch(xs, k) if Sorted(xs)
}

main :: fn(xs: i64, p: i64, k: i64) -> i64 {
    return contains(sortVec(filterVec(sortVec(xs), p)), k)
}
"#;
    let mut prog = lower_roots(src, &["main"], BuildMode::Release).expect("lower");
    let before = prog.built.text();
    let main_sym = prog.roots[0].1.clone();
    let before_val = eval_vm(&prog, &main_sym, &[Value::Int(5), Value::Int(2), Value::Int(7)]);
    assert!(before.contains("\"rewrite.fact\""), "expected rewrite.fact in DIL:\n{before}");
    assert!(before.contains("binarySearch"), "expected demand-lowered binarySearch:\n{before}");
    assert_eq!(count_calls(fn_section(&before, &main_sym), "sortVec"), 2, "{before}");
    assert_eq!(count_calls(fn_section(&before, &main_sym), "contains"), 1, "{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let main_after = fn_section(&after, &main_sym);
    assert_eq!(
        count_calls(main_after, "sortVec"),
        1,
        "redundant outer sortVec must be eliminated:\n{main_after}"
    );
    assert_eq!(
        count_calls(main_after, "binarySearch"),
        1,
        "contains must upgrade to binarySearch:\n{main_after}"
    );
    assert_eq!(
        count_calls(main_after, "contains"),
        0,
        "contains must be replaced:\n{main_after}"
    );
    // Outer sortVec (+1) was redundant semantically on sorted data; verify VM executes cleanly!
    let after_val = eval_vm(&prog, &main_sym, &[Value::Int(5), Value::Int(2), Value::Int(7)]);
    assert_eq!(after_val, Value::Int((5 + 1 + 2) * 10 + 7));
    assert_eq!(before_val, Value::Int((5 + 1 + 2 + 1) * 10 + 7));
}

#[test]
fn rewrite_unique_buffer_donation_respects_linearity_end_to_end() {
    let src = r#"
@cost(alloc = 0, work = .linear)
mapBuf :: fn(xs: i64, f: i64) -> i64 {
    return xs + f
}

@cost(alloc = 1, work = .linear)
collectBuf :: fn(xs: i64) -> i64 {
    return xs * 2
}

@cost(alloc = 0, work = .linear)
mapInPlace :: fn(xs: i64, f: i64) -> i64 {
    return (xs + f) * 2
}

rewrite(xs: i64, f: i64) {
    collectBuf(mapBuf(xs, f)) => mapInPlace(xs, f) if Unique(xs)
}

singleUse :: fn(xs: i64, f: i64) -> i64 {
    return collectBuf(mapBuf(xs, f))
}

sharedUse :: fn(xs: i64, f: i64) -> i64 {
    a := collectBuf(mapBuf(xs, f))
    return a + xs
}
"#;
    let mut prog = lower_roots(src, &["singleUse", "sharedUse"], BuildMode::Release).expect("lower");
    let single_sym = prog.roots[0].1.clone();
    let shared_sym = prog.roots[1].1.clone();
    let s_before = eval_vm(&prog, &single_sym, &[Value::Int(10), Value::Int(5)]);
    let h_before = eval_vm(&prog, &shared_sym, &[Value::Int(10), Value::Int(5)]);

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let single_after = fn_section(&after, &single_sym);
    let shared_after = fn_section(&after, &shared_sym);
    assert_eq!(
        count_calls(single_after, "mapInPlace"),
        1,
        "singleUse must fuse to mapInPlace:\n{single_after}"
    );
    assert_eq!(
        count_calls(single_after, "collectBuf"),
        0,
        "singleUse must eliminate allocating collectBuf:\n{single_after}"
    );
    assert_eq!(
        count_calls(shared_after, "collectBuf"),
        1,
        "sharedUse must NOT donate shared xs:\n{shared_after}"
    );
    assert_eq!(
        count_calls(shared_after, "mapInPlace"),
        0,
        "sharedUse must not call mapInPlace:\n{shared_after}"
    );
    assert_eq!(eval_vm(&prog, &single_sym, &[Value::Int(10), Value::Int(5)]), s_before);
    assert_eq!(eval_vm(&prog, &shared_sym, &[Value::Int(10), Value::Int(5)]), h_before);
}

#[test]
fn rewrite_multi_pattern_join_sincos_fusion_end_to_end() {
    let src = r#"
@cost(cycles = 14)
mySin :: fn(x: i64) -> i64 {
    return x * 3 + 1
}

@cost(cycles = 14)
myCos :: fn(x: i64) -> i64 {
    return x * 5 + 2
}

@cost(cycles = 18)
mySinCos :: fn(x: i64) -> (i64, i64) {
    return (x * 3 + 1, x * 5 + 2)
}

rewrite(x: i64) {
    a := mySin(x), b := myCos(x) => {
        p := mySinCos(x)
        a => p.0
        b => p.1
    }
}

main :: fn(x: i64) -> i64 {
    s := mySin(x)
    c := myCos(x)
    return s + c
}
"#;
    let mut prog = lower_roots(src, &["main"], BuildMode::Release).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let before = prog.built.text();
    let before_val = eval_vm(&prog, &main_sym, &[Value::Int(7)]);
    assert_eq!(count_calls(fn_section(&before, &main_sym), "mySin"), 1, "{before}");
    assert_eq!(count_calls(fn_section(&before, &main_sym), "myCos"), 1, "{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let main_after = fn_section(&after, &main_sym);
    assert_eq!(
        count_calls(main_after, "mySinCos"),
        1,
        "expected single shared mySinCos call:\n{main_after}"
    );
    assert_eq!(
        count_calls(main_after, "mySin") + count_calls(main_after, "myCos"),
        0,
        "expected mySin and myCos replaced:\n{main_after}"
    );
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(7)]), before_val);
}

#[test]
fn rewrite_range_guard_with_within_types_end_to_end() {
    let src = r#"
myAbs :: fn(x: i64) -> i64 {
    if x < 0 {
        return 0 - x
    }
    return x
}

rewrite(x: i64) {
    myAbs(x) => x if Range(x).lo >= 0
}

nonneg :: fn(x: i64 within 0..=100) -> i64 {
    return myAbs(x.get())
}

unbounded :: fn(x: i64) -> i64 {
    return myAbs(x)
}
"#;
    let mut prog = lower_roots(src, &["nonneg", "unbounded"], BuildMode::Release).expect("lower");
    let nonneg_sym = prog.roots[0].1.clone();
    let unb_sym = prog.roots[1].1.clone();
    let n_before = eval_vm(&prog, &nonneg_sym, &[Value::Int(42)]);
    let u_before = eval_vm(&prog, &unb_sym, &[Value::Int(-7)]);
    assert_eq!(n_before, Value::Int(42));
    assert_eq!(u_before, Value::Int(7));

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let nonneg_after = fn_section(&after, &nonneg_sym);
    let unb_after = fn_section(&after, &unb_sym);
    assert_eq!(
        count_calls(nonneg_after, "myAbs"),
        0,
        "nonneg must elide myAbs using Range(x).lo >= 0:\n{nonneg_after}"
    );
    assert_eq!(
        count_calls(unb_after, "myAbs"),
        1,
        "unbounded must keep myAbs:\n{unb_after}"
    );
    assert_eq!(eval_vm(&prog, &nonneg_sym, &[Value::Int(42)]), Value::Int(42));
    assert_eq!(eval_vm(&prog, &unb_sym, &[Value::Int(-7)]), Value::Int(7));
}

#[test]
fn rewrite_method_syntax_and_full_opt_and_check_mlir() {
    let src = r#"
extend i64 {
    myRev :: fn(self) -> i64 {
        return 0 - self
    }
    myScale :: fn(self, k: i64) -> i64 {
        return self * k
    }
}

rewrite(xs: i64, k: i64) {
    xs.myRev().myRev() => xs
    xs.myRev().myScale(k) <=> xs.myScale(k).myRev()
}

main :: fn(xs: i64, k: i64) -> i64 {
    return xs.myRev().myScale(k).myRev()
}
"#;
    let mut prog = lower_roots(src, &["main"], BuildMode::Release).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let before = prog.built.text();
    let before_val = eval_vm(&prog, &main_sym, &[Value::Int(12), Value::Int(4)]);
    assert_eq!(before_val, Value::Int(48));
    assert_eq!(count_calls(fn_section(&before, &main_sym), "myRev"), 2, "{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let mid = prog.built.text();
    let main_mid = fn_section(&mid, &main_sym);
    assert_eq!(count_calls(main_mid, "myRev"), 0, "expected both myRev calls eliminated:\n{main_mid}");
    assert_eq!(count_calls(main_mid, "myScale"), 1, "{main_mid}");
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(12), Value::Int(4)]), before_val);

    // Also verify full `OPT` pipeline + `check-mlir` succeed cleanly with `rewrite.rule` & `cost` present.
    run_pipeline(&mut prog, dark_lang_dil::parser::passes::OPT).expect("OPT");
    run_pipeline(&mut prog, "check-mlir").expect("check-mlir");
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(12), Value::Int(4)]), before_val);
}

#[test]
fn rewrite_infers_cost_automatically_without_cost_attributes_end_to_end() {
    // NO `@cost(...)` attributes anywhere — `hl-egraph` infers `work` (linear `for` vs logN halving `while`)
    // and `cycles` (shared `t := x * x` in `bothApprox` vs duplicated work in `partA` + `partB`) from IR bodies!
    let src = r#"
@fact Sorted :: fn(xs: i64) -> bool

sortN :: fn(xs: i64) -> i64 {
    return xs
}

linearScan :: fn(n: i64, k: i64) -> i64 {
    acc: i64 = 0
    for i in 0..n {
        acc = acc + k
    }
    return acc
}

binaryScan :: fn(n: i64, k: i64) -> i64 {
    cur: i64 = n
    steps: i64 = 0
    while cur > 0 {
        cur = cur / 2
        steps = steps + k
    }
    return steps
}

partA :: fn(x: i64) -> i64 {
    t := x * x
    return t + 1
}

partB :: fn(x: i64) -> i64 {
    t := x * x
    return t + 2
}

bothParts :: fn(x: i64) -> (i64, i64) {
    t := x * x
    return (t + 1, t + 2)
}

rewrite(xs: i64, k: i64, x: i64) {
    Sorted(sortN(xs)) => true
    linearScan(xs, k) => binaryScan(xs, k) if Sorted(xs)
    a := partA(x), b := partB(x) => {
        p := bothParts(x)
        a => p.0
        b => p.1
    }
}

main :: fn(n: i64, k: i64) -> i64 {
    s := sortN(n)
    found := linearScan(s, k)
    a := partA(k)
    b := partB(k)
    return found + a + b
}
"#;
    let mut prog = lower_roots(src, &["main"], BuildMode::Release).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let before = prog.built.text();
    assert!(!before.contains("cost = {"), "test expects zero explicit cost attrs:\n{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let main_after = fn_section(&after, &main_sym);
    assert_eq!(
        count_calls(main_after, "binaryScan"),
        1,
        "expected inferred logN < linear upgrade to binaryScan:\n{main_after}"
    );
    assert_eq!(count_calls(main_after, "linearScan"), 0, "{main_after}");
    assert_eq!(
        count_calls(main_after, "bothParts"),
        1,
        "expected inferred cycles DAG fusion to 1 bothParts call:\n{main_after}"
    );
    assert_eq!(count_calls(main_after, "partA") + count_calls(main_after, "partB"), 0, "{main_after}");
    // Verify VM executes the rewritten program cleanly!
    // binaryScan(8, 3): 8 -> 4 -> 2 -> 1 -> 0 (4 iterations * 3 = 12); bothParts(3) = (10, 11) -> 12 + 10 + 11 = 33
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(8), Value::Int(3)]), Value::Int(33));
}

#[test]
fn rewrite_generic_stdlib_iter_rev_sum_and_chain_count_end_to_end() {
    let src = r#"
use std.core.iter
use std.core.slice.{ Slice }

revSum :: fn(xs: Slice(i64)) -> i64 {
    return xs.rev().sum()
}

revCount :: fn(xs: Slice(i64)) -> usize {
    return xs.rev().count()
}

main :: fn() -> i64 {
    a := [10i64, 20, 30, 40]
    s: Slice(i64) = a
    return revSum(s) + revCount(s).to(i64, .wrap)
}
"#;
    let mut prog = lower_roots(src, &["main", "revSum", "revCount"], BuildMode::Release).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let rev_sum_sym = prog.roots[1].1.clone();
    let rev_count_sym = prog.roots[2].1.clone();
    let before = prog.built.text();
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(104));
    assert!(before.contains("\"rewrite.rule\""), "expected generic stdlib rewrite.rule in DIL:\n{before}");
    assert_eq!(count_calls(fn_section(&before, &rev_sum_sym), "rev"), 1, "{before}");
    assert_eq!(count_calls(fn_section(&before, &rev_count_sym), "rev"), 1, "{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let rs_after = fn_section(&after, &rev_sum_sym);
    let rc_after = fn_section(&after, &rev_count_sym);
    assert_eq!(count_calls(rs_after, "rev"), 0, "expected xs.rev().sum() => xs.sum():\n{rs_after}");
    assert_eq!(count_calls(rc_after, "rev"), 0, "expected xs.rev().count() => xs.count():\n{rc_after}");
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(104));

    run_pipeline(&mut prog, dark_lang_dil::parser::passes::OPT).expect("OPT");
    run_pipeline(&mut prog, "check-mlir").expect("check-mlir");
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(104));
}

#[test]
fn rewrite_generic_fact_and_demand_lowered_rhs_end_to_end() {
    let src = r#"
use std.core.base
use std.core.cmp.{ PartialOrd, PartialEq }
use std.core.slice.{ Slice }

@fact Sorted :: fn(xs: Slice($T)) -> bool

@cost(work = .nLogN)
markSorted :: fn(xs: Slice($T)) -> Slice(T) where PartialOrd(T) {
    if xs.len() > 1 && xs[1] < xs[0] {
        return xs
    }
    return xs
}

@cost(work = .linear)
findLinear :: fn(xs: Slice($T), k: T) -> i64 where PartialEq(T) {
    i: usize = 0
    while i < xs.len() {
        if xs[i] == k { return i.to(i64, .wrap) }
        i = i + 1
    }
    return -1
}

@cost(work = .logN)
findBinary :: fn(xs: Slice($T), k: T) -> i64 where PartialOrd(T) {
    lo: usize = 0
    hi: usize = xs.len()
    while lo < hi {
        mid := lo + (hi - lo) / 2
        if xs[mid] < k {
            lo = mid + 1
        } else if k < xs[mid] {
            hi = mid
        } else {
            return mid.to(i64, .wrap)
        }
    }
    return -1
}

genericSearchLaws :: rewrite(xs: Slice($T), k: T) {
    Sorted(markSorted(xs)) => true
    findLinear(xs, k) => findBinary(xs, k) if Sorted(xs)
}

searchSorted :: fn(xs: Slice(i32), k: i32) -> i64 {
    return findLinear(markSorted(xs), k)
}

main :: fn() -> i64 {
    a := [10i32, 20, 30, 40, 50]
    s: Slice(i32) = a
    return searchSorted(s, 40)
}
"#;
    let mut prog = lower_roots(src, &["main", "searchSorted"], BuildMode::Release).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let search_sym = prog.roots[1].1.clone();
    let before = prog.built.text();
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(3));
    assert!(before.contains("\"rewrite.fact\""), "expected rewrite.fact:\n{before}");
    assert!(
        before.contains("findBinary"),
        "expected generic findBinary to be demand-lowered for i32:\n{before}"
    );
    assert_eq!(count_calls(fn_section(&before, &search_sym), "findLinear"), 1, "{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let search_after = fn_section(&after, &search_sym);
    assert_eq!(
        count_calls(search_after, "findBinary"),
        1,
        "expected findLinear upgraded to generic findBinary:\n{search_after}"
    );
    assert_eq!(
        count_calls(search_after, "findLinear"),
        0,
        "expected findLinear replaced:\n{search_after}"
    );
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(3));
}

#[test]
fn rewrite_stdlib_algo_contains_upgrades_to_binary_search_end_to_end() {
    let src = r#"
use std.core.algo.{ assumeSorted, contains }
use std.core.slice.{ Slice }

checkPresent :: fn(xs: Slice(i32), k: i32) -> bool {
    return contains(assumeSorted(xs), k)
}

main :: fn() -> i64 {
    a := [2i32, 5, 9, 14, 27, 42]
    s: Slice(i32) = a
    hit := if checkPresent(s, 27) { 1i64 } else { 0i64 }
    miss := if checkPresent(s, 13) { 10i64 } else { 0i64 }
    return hit + miss
}
"#;
    let mut prog = lower_roots(src, &["main", "checkPresent"], BuildMode::Release).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let check_sym = prog.roots[1].1.clone();
    let before = prog.built.text();
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(1));
    assert!(before.contains("containsSorted"), "expected std.core.algo.containsSorted demand-lowered:\n{before}");
    assert_eq!(count_calls(fn_section(&before, &check_sym), "contains"), 1, "{before}");

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let check_after = fn_section(&after, &check_sym);
    assert_eq!(
        count_calls(check_after, "containsSorted"),
        1,
        "expected std.core.algo.contains upgraded to O(log n) containsSorted:\n{check_after}"
    );
    assert_eq!(
        count_calls(check_after, "contains$"),
        0,
        "expected linear contains eliminated:\n{check_after}"
    );
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(1));
}

#[test]
fn rewrite_vec_into_iter_map_and_filter_fuse_to_in_place_end_to_end() {
    let src = r#"
use std.collections.vec.{ Vec }
use std.core.iter

doubleAll :: fn(xs: move Vec(i32)) -> Vec(i32) {
    return Vec(i32).fromIter(xs.intoIter().map({ |x| x * 2 }))
}

keepEvens :: fn(xs: move Vec(i32)) -> Vec(i32) {
    return Vec(i32).fromIter(xs.intoIter().filter({ |x| x % 2 == 0 }))
}

main :: fn() -> i64 {
    a := Vec(i32).new()
    a.push(1)
    a.push(2)
    a.push(3)
    a.push(4)
    b := doubleAll(move a)
    c := keepEvens(move b)
    return (c.len().to(i64, .wrap)) * 100 + c[0].to(i64, .wrap) + c[3].to(i64, .wrap)
}
"#;
    let mut prog = lower_roots_with_std(src, &["main", "doubleAll", "keepEvens"], BuildMode::Release, true).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let dbl_sym = prog.roots[1].1.clone();
    let flt_sym = prog.roots[2].1.clone();
    let before = prog.built.text();
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(410));
    assert!(before.contains("mapInPlace"), "expected mapInPlace demand-lowered:\n{before}");
    assert!(before.contains("filterInPlace"), "expected filterInPlace demand-lowered:\n{before}");
    let rules: Vec<&str> = before.lines().filter(|l| l.contains("rewrite.rule")).collect();
    assert!(
        rules.iter().any(|l| l.contains("mapInPlace")),
        "expected mapInPlace rewrite.rule, got:\n{}",
        rules.join("\n")
    );

    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");
    let after = prog.built.text();
    let dbl_after = fn_section(&after, &dbl_sym);
    let flt_after = fn_section(&after, &flt_sym);
    assert_eq!(
        count_calls(dbl_after, "mapInPlace"),
        1,
        "expected Vec.fromIter(xs.intoIter().map(f)) => xs.mapInPlace(f):\n{dbl_after}"
    );
    assert_eq!(
        count_calls(dbl_after, "fromIter"),
        0,
        "expected allocating fromIter eliminated in doubleAll:\n{dbl_after}"
    );
    assert_eq!(
        count_calls(flt_after, "filterInPlace"),
        1,
        "expected Vec.fromIter(xs.intoIter().filter(p)) => xs.filterInPlace(p):\n{flt_after}"
    );
    assert_eq!(
        count_calls(flt_after, "fromIter"),
        0,
        "expected allocating fromIter eliminated in keepEvens:\n{flt_after}"
    );
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(410));
}

#[test]
fn rewrite_vec_and_deque_multi_stage_map_filter_take_fusion_end_to_end() {
    let src = r#"
use std.collections.vec.{ Vec }
use std.collections.deque.{ Deque }
use std.core.iter

mapMapVec :: fn(xs: move Vec(i32)) -> Vec(i32) {
    return Vec(i32).fromIter(xs.intoIter().map({ |x| x + 1 }).map({ |y| y * 3 }))
}

filterMapVec :: fn(xs: move Vec(i32)) -> Vec(i32) {
    return Vec(i32).fromIter(xs.intoIter().filter({ |x| x > 2 }).map({ |x| x * 10 }))
}

takeVec :: fn(xs: move Vec(i32), n: usize) -> Vec(i32) {
    return Vec(i32).fromIter(xs.intoIter().take(n))
}

filterDeque :: fn(xs: move Deque(i32)) -> Deque(i32) {
    return Deque(i32).fromIter(xs.intoIter().filter({ |x| x % 2 == 0 }))
}

main :: fn() -> i64 {
    a := Vec(i32).new()
    a.push(1)
    a.push(2)
    a.push(3)
    a.push(4)
    b := mapMapVec(move a)         // [6, 9, 12, 15]
    c := filterMapVec(move b)      // [60, 90, 120, 150]
    d := takeVec(move c, 2)        // [60, 90]

    dq := Deque(i32).new()
    dq.pushBack(1)
    dq.pushBack(2)
    dq.pushBack(3)
    dq.pushBack(4)
    dq2 := filterDeque(move dq)    // [2, 4]

    return d[0].to(i64, .wrap) + d[1].to(i64, .wrap) + dq2[0].to(i64, .wrap) + dq2[1].to(i64, .wrap)
}
"#;
    let mut prog = lower_roots_with_std(
        src,
        &["main", "mapMapVec", "filterMapVec", "takeVec", "filterDeque"],
        BuildMode::Release,
        true,
    )
    .expect("lower");
    let main_sym = prog.roots[0].1.clone();
    let mm_sym = prog.roots[1].1.clone();
    let fm_sym = prog.roots[2].1.clone();
    let tk_sym = prog.roots[3].1.clone();
    let dq_sym = prog.roots[4].1.clone();

    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(156));
    run_pipeline(&mut prog, "hl-egraph").expect("hl-egraph");

    let after = prog.built.text();
    assert_eq!(count_calls(fn_section(&after, &mm_sym), "mapInPlace"), 1, "{after}");
    assert_eq!(count_calls(fn_section(&after, &mm_sym), "compose"), 1, "{after}");
    assert_eq!(count_calls(fn_section(&after, &mm_sym), "fromIter"), 0, "{after}");
    assert_eq!(count_calls(fn_section(&after, &fm_sym), "filterMapInPlace"), 1, "{after}");
    assert_eq!(count_calls(fn_section(&after, &fm_sym), "fromIter"), 0, "{after}");
    assert_eq!(count_calls(fn_section(&after, &tk_sym), "takeInPlace"), 1, "{after}");
    assert_eq!(count_calls(fn_section(&after, &tk_sym), "fromIter"), 0, "{after}");
    assert_eq!(count_calls(fn_section(&after, &dq_sym), "filterInPlace"), 1, "{after}");
    assert_eq!(count_calls(fn_section(&after, &dq_sym), "fromIter"), 0, "{after}");
    assert_eq!(eval_vm(&prog, &main_sym, &[]), Value::Int(156));
}



#[test]
fn rewrite_law_over_a_small_function_applies_before_it_is_inlined() {
    let src = r#"
@cost(work = .linear)
slow :: fn(x: i64) -> i64 { return x + 1 }
@cost(work = .const)
fast :: fn(x: i64) -> i64 { return x + 100 }

rewrite(x: i64) { slow(x) => fast(x) }

main :: fn(x: i64) -> i64 {
    return slow(x)
}
"#;
    let mut prog = lower_roots(src, &["main"], BuildMode::Release).expect("lower");
    let main_sym = prog.roots[0].1.clone();
    run_pipeline(&mut prog, dark_lang_dil::parser::passes::OPT).expect("opt");
    assert_eq!(eval_vm(&prog, &main_sym, &[Value::Int(5)]), Value::Int(105));
}

#[test]
fn rewrite_law_naming_something_that_does_not_exist_is_refused() {
    for (law, name) in [
        ("slow(x) => nothing(x)", "nothing"),
        ("missing(x) => slow(x)", "missing"),
        ("slow(x) => slow(y)", "y"),
        ("slow(x) => x if Sortd(x)", "Sortd"),
    ] {
        let src = format!("slow :: fn(x: i64) -> i64 {{ return x }}\nrewrite(x: i64) {{ {law} }}\nmain :: fn() -> i64 {{ return slow(1) }}\n");
        let err = lower_roots(&src, &["main"], BuildMode::Release).err().unwrap_or_else(|| panic!("`{law}` was accepted"));
        assert!(err.contains("E259") && err.contains(name), "`{law}`: {err}");
    }
}
