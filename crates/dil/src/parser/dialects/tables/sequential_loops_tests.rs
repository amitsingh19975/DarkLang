//! The loop transformations, cancellation, scans, iterators and interop of `omp`.

use super::sequential_more_tests::{int, run};

/// `acc = acc * 7 + v`, wrapping: what an order-sensitive loop body leaves.
fn fold(order: &[i64]) -> i64 {
    order.iter().fold(0i32, |a, &v| a.wrapping_mul(7).wrapping_add(v as i32)) as i64
}

const PRELUDE: &str = "  %acc = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %seven = arith.constant 7 : i32
  %ten = arith.constant 10 : i32
  memref.store %z, %acc[] : memref<i32>
";

/// `acc = acc * 7 + %v`
fn step(v: &str) -> String {
    let name = v.trim_start_matches('%');
    format!("    %o_{name} = memref.load %acc[] : memref<i32>\n    %m_{name} = arith.muli %o_{name}, %seven : i32\n    %n_{name} = arith.addi %m_{name}, {v} : i32\n    memref.store %n_{name}, %acc[] : memref<i32>\n")
}

fn program(body: &str) -> String {
    format!("func.func @run() -> i32 {{\n{PRELUDE}{body}\n  %r = memref.load %acc[] : memref<i32>\n  func.return %r : i32\n}}")
}

#[test]
fn a_canonical_loop_counts_from_zero() {
    let r = run(&program(&format!(
        "  %tc = arith.constant 5 : i32
  omp.canonical_loop %iv : i32 in range(%tc) {{
{}    omp.terminator
  }}",
        step("%iv")
    )));
    assert_eq!(int(r), fold(&[0, 1, 2, 3, 4]));
}

#[test]
fn unrolling_changes_no_result() {
    let r = run(&program(&format!(
        "  %tc = arith.constant 5 : i32
  %a = omp.new_cli : !omp.cli
  %b = omp.new_cli : !omp.cli
  %c = omp.new_cli : !omp.cli
  omp.canonical_loop(%a) %iv : i32 in range(%tc) {{
{}    omp.terminator
  }}
  omp.canonical_loop(%b) %jv : i32 in range(%tc) {{
{}    omp.terminator
  }}
  omp.canonical_loop(%c) %kv : i32 in range(%tc) {{
{}    omp.terminator
  }}
  omp.unroll_full(%a)
  omp.unroll_heuristic(%b)
  omp.unroll_partial(%c) {{unroll_factor = 2 : i64}}",
        step("%iv"),
        step("%jv"),
        step("%kv")
    )));
    let once = [0, 1, 2, 3, 4];
    let all: Vec<i64> = once.iter().chain(&once).chain(&once).copied().collect();
    assert_eq!(int(r) as i32 as i64, fold(&all));
}

#[test]
fn tile_visits_the_tiles_one_after_the_other() {
    let r = run(&program(&format!(
        "  %t1 = arith.constant 4 : i32
  %t2 = arith.constant 3 : i32
  %two = arith.constant 2 : i32
  %outer = omp.new_cli : !omp.cli
  %inner = omp.new_cli : !omp.cli
  %g0 = omp.new_cli : !omp.cli
  %g1 = omp.new_cli : !omp.cli
  %i0 = omp.new_cli : !omp.cli
  %i1 = omp.new_cli : !omp.cli
  omp.canonical_loop(%outer) %iv : i32 in range(%t1) {{
    omp.canonical_loop(%inner) %jv : i32 in range(%t2) {{
      %a = arith.muli %iv, %ten : i32
      %v = arith.addi %a, %jv : i32
{}      omp.terminator
    }}
    omp.terminator
  }}
  omp.tile (%g0, %g1, %i0, %i1) <- (%outer, %inner) sizes(%two, %two : i32, i32)
  omp.unroll_partial(%i1) {{unroll_factor = 2 : i64}}",
        step("%v")
    )));
    let mut order = Vec::new();
    for gi in 0..2 {
        for gj in 0..2 {
            for i in (gi * 2)..(gi * 2 + 2).min(4) {
                for j in (gj * 2)..(gj * 2 + 2).min(3) {
                    order.push(i * 10 + j);
                }
            }
        }
    }
    assert_eq!(int(r), fold(&order));
}

#[test]
fn reverse_runs_the_iterations_backwards() {
    let r = run(&program(&format!(
        "  %tc = arith.constant 5 : i32
  %a = omp.new_cli : !omp.cli
  %g = omp.new_cli : !omp.cli
  omp.canonical_loop(%a) %iv : i32 in range(%tc) {{
{}    omp.terminator
  }}
  omp.reverse (%g) <- (%a)",
        step("%iv")
    )));
    assert_eq!(int(r), fold(&[4, 3, 2, 1, 0]));
}

#[test]
fn interchange_swaps_the_loops_of_a_nest() {
    let r = run(&program(&format!(
        "  %t1 = arith.constant 2 : i32
  %t2 = arith.constant 3 : i32
  %outer = omp.new_cli : !omp.cli
  %inner = omp.new_cli : !omp.cli
  omp.canonical_loop(%outer) %iv : i32 in range(%t1) {{
    omp.canonical_loop(%inner) %jv : i32 in range(%t2) {{
      %a = arith.muli %iv, %ten : i32
      %v = arith.addi %a, %jv : i32
{}      omp.terminator
    }}
    omp.terminator
  }}
  omp.interchange <- (%outer, %inner) permutation(2, 1)",
        step("%v")
    )));
    let mut order = Vec::new();
    for j in 0..3 {
        for i in 0..2 {
            order.push(i * 10 + j);
        }
    }
    assert_eq!(int(r), fold(&order));
}

#[test]
fn fuse_merges_loops_of_different_lengths() {
    let r = run(&program(&format!(
        "  %t1 = arith.constant 3 : i32
  %t2 = arith.constant 5 : i32
  %hundred = arith.constant 100 : i32
  %a = omp.new_cli : !omp.cli
  %b = omp.new_cli : !omp.cli
  %g = omp.new_cli : !omp.cli
  omp.canonical_loop(%a) %iv : i32 in range(%t1) {{
{}    omp.terminator
  }}
  omp.canonical_loop(%b) %jv : i32 in range(%t2) {{
    %w = arith.addi %jv, %hundred : i32
{}    omp.terminator
  }}
  omp.fuse (%g) <- (%a, %b)",
        step("%iv"),
        step("%w")
    )));
    let mut order = Vec::new();
    for k in 0..5 {
        if k < 3 {
            order.push(k);
        }
        order.push(k + 100);
    }
    assert_eq!(int(r), fold(&order));
}

#[test]
fn stripe_visits_the_iterations_a_stripe_apart() {
    let r = run(&program(&format!(
        "  %tc = arith.constant 7 : i32
  %three = arith.constant 3 : i32
  %a = omp.new_cli : !omp.cli
  %g0 = omp.new_cli : !omp.cli
  %g1 = omp.new_cli : !omp.cli
  omp.canonical_loop(%a) %iv : i32 in range(%tc) {{
{}    omp.terminator
  }}
  omp.stripe (%g0, %g1) <- (%a) sizes(%three : i32)",
        step("%iv")
    )));
    assert_eq!(int(r), fold(&[0, 3, 6, 1, 4, 2, 5]));
}

// MARK: iterators, ordered, scan, interop

#[test]
fn an_iterator_runs_its_body_for_every_point_and_counts_them() {
    let r = run(&program(
        "  %lb = arith.constant 0 : i32
  %ub = arith.constant 7 : i32
  %st = arith.constant 2 : i32
  %it = omp.iterator(%i: i32) = (%lb to %ub step %st) {
    %o = memref.load %acc[] : memref<i32>
    %n = arith.addi %o, %i : i32
    memref.store %n, %acc[] : memref<i32>
    omp.yield(%i : i32)
  } -> !omp.iterated<i32>
  %c = arith.index_cast %it : index to i32
  %o = memref.load %acc[] : memref<i32>
  %h = arith.constant 100 : i32
  %x = arith.muli %c, %h : i32
  %y = arith.addi %x, %o : i32
  memref.store %y, %acc[] : memref<i32>",
    ));
    // the points 0, 2, 4, 6: four of them, summing 12
    assert_eq!(int(r), 412);
}

#[test]
fn doacross_ordered_and_interop_do_nothing_but_run_in_order() {
    let r = run(&program(&format!(
        "  %tc = arith.constant 4 : i32
  %dev = arith.constant 0 : i32
  %h = memref.alloca() : memref<i32>
  omp.canonical_loop %iv : i32 in range(%tc) {{
    omp.ordered depend_type(source)
    omp.ordered depend_type(sink) depend_vec(%iv : i32) num_loops(1)
    omp.ordered.region {{
{}      omp.terminator
    }}
    omp.terminator
  }}
  omp.interop.init %h : memref<i32> interop_types(target) device(%dev : i32)
  omp.interop.use %h : memref<i32>
  omp.interop.destroy %h : memref<i32>",
        step("%iv")
    )));
    assert_eq!(int(r), fold(&[0, 1, 2, 3]));
}

const PLUS: &str = "omp.declare_reduction @plus : i32 init {
^bb0(%arg: i32):
  %c = arith.constant 0 : i32
  omp.yield(%c : i32)
} combiner {
^bb0(%a: i32, %b: i32):
  %s = arith.addi %a, %b : i32
  omp.yield(%s : i32)
}
";

fn scan_program(exclusive: bool) -> String {
    let (before, after, kind) = if exclusive {
        ("    %x1 = memref.load %x[] : memref<i32>\n    %ix = arith.index_cast %i : i32 to index\n    memref.store %x1, %out[%ix] : memref<5xi32>\n", "    %a = arith.addi %i, %one : i32\n    %x2 = memref.load %x[] : memref<i32>\n    %x3 = arith.addi %x2, %a : i32\n    memref.store %x3, %x[] : memref<i32>\n", "exclusive")
    } else {
        ("    %a = arith.addi %i, %one : i32\n    %x2 = memref.load %x[] : memref<i32>\n    %x3 = arith.addi %x2, %a : i32\n    memref.store %x3, %x[] : memref<i32>\n", "    %x1 = memref.load %x[] : memref<i32>\n    %ix = arith.index_cast %i : i32 to index\n    memref.store %x1, %out[%ix] : memref<5xi32>\n", "inclusive")
    };
    format!(
        "{PLUS}func.func @run() -> i32 {{
  %s = memref.alloca() : memref<i32>
  %out = memref.alloca() : memref<5xi32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %five = arith.constant 5 : i32
  memref.store %z, %s[] : memref<i32>
  omp.parallel {{
    omp.wsloop reduction(mod: inscan, @plus %s -> %x : memref<i32>) {{
      omp.loop_nest (%i) : i32 = (%z) to (%five) step (%one) {{
{before}    omp.scan {kind}(%x : memref<i32>)
{after}        omp.yield
      }}
    }}
    omp.terminator
  }}
  %c1 = arith.constant 1 : index
  %i4 = arith.constant 4 : index
  %i3 = arith.constant 3 : index
  %i2 = arith.constant 2 : index
  %o4 = memref.load %out[%i4] : memref<5xi32>
  %o3 = memref.load %out[%i3] : memref<5xi32>
  %o2 = memref.load %out[%i2] : memref<5xi32>
  %o1 = memref.load %out[%c1] : memref<5xi32>
  %k1 = arith.constant 1000 : i32
  %k2 = arith.constant 100 : i32
  %k3 = arith.constant 10 : i32
  %p4 = arith.muli %o4, %k1 : i32
  %p3 = arith.muli %o3, %k2 : i32
  %p2 = arith.muli %o2, %k3 : i32
  %t1 = arith.addi %p4, %p3 : i32
  %t2 = arith.addi %t1, %p2 : i32
  %t3 = arith.addi %t2, %o1 : i32
  %fin = memref.load %s[] : memref<i32>
  %big = arith.constant 100000 : i32
  %f = arith.muli %fin, %big : i32
  %res = arith.addi %t3, %f : i32
  func.return %res : i32
}}"
    )
}

#[test]
fn a_scan_sees_the_prefix_inclusive_or_exclusive() {
    // a[i] = i + 1: the prefixes 1 3 6 10 15, and the total 15 reaches the variable
    let inclusive = run(&scan_program(false));
    assert_eq!(int(inclusive), 15 * 100_000 + 15 * 1000 + 10 * 100 + 6 * 10 + 3);
    // exclusive: 0 1 3 6 10
    let exclusive = run(&scan_program(true));
    assert_eq!(int(exclusive), 15 * 100_000 + 10 * 1000 + 6 * 100 + 3 * 10 + 1);
}

// MARK: cancellation

#[test]
fn cancel_parallel_skips_the_rest_when_its_condition_holds() {
    let make = |cond: &str| {
        program(&format!(
            "  %yes = arith.constant true
  %no = arith.constant false
  omp.parallel {{
{}    omp.cancel cancellation_construct_type(parallel) if({cond})
{}    omp.terminator
  }}",
            step("%one"),
            step("%ten")
        ))
    };
    assert_eq!(int(run(&make("%yes"))), fold(&[1]));
    assert_eq!(int(run(&make("%no"))), fold(&[1, 10]));
}

#[test]
fn cancel_loop_stops_the_iterations() {
    let r = run(&program(&format!(
        "  %tc = arith.constant 6 : i32
  %three = arith.constant 3 : i32
  omp.parallel {{
    omp.wsloop {{
      omp.loop_nest (%i) : i32 = (%z) to (%tc) step (%one) {{
{}        %hit = arith.cmpi eq, %i, %three : i32
        omp.cancel cancellation_construct_type(loop) if(%hit)
{}        omp.yield
      }}
    }}
    omp.terminator
  }}",
        step("%i"),
        step("%ten")
    )));
    // iterations 0, 1, 2 run in full; 3 stops after its first step; nothing after it
    assert_eq!(int(r), fold(&[0, 10, 1, 10, 2, 10, 3]));
}

#[test]
fn cancel_sections_skips_the_other_sections_and_a_cancellation_point_is_a_check() {
    let r = run(&program(&format!(
        "  %yes = arith.constant true
  omp.parallel {{
    omp.sections {{
      omp.section {{
{}        omp.cancellation_point cancellation_construct_type(sections)
        omp.cancel cancellation_construct_type(sections) if(%yes)
{}        omp.terminator
      }}
      omp.section {{
{}        omp.terminator
      }}
      omp.terminator
    }}
    omp.terminator
  }}",
        step("%one"),
        step("%ten"),
        step("%seven")
    )));
    assert_eq!(int(r), fold(&[1]));
}

#[test]
fn cancel_finds_its_construct_through_regions_that_run_in_place() {
    let r = run(&program(&format!(
        "  %yes = arith.constant true
  omp.parallel {{
    omp.single {{
{}      omp.cancel cancellation_construct_type(parallel) if(%yes)
{}      omp.terminator
    }}
{}    omp.terminator
  }}",
        step("%one"),
        step("%ten"),
        step("%seven")
    )));
    assert_eq!(int(r), fold(&[1]));
}
