//! `acc`: bounds, compute regions, shared memory, the reduction ops, privatization handles and the clauses of `acc.loop`.

use super::sequential_more_tests::{int, run};

#[test]
fn the_bounds_getters_read_the_operands_or_the_defaults() {
    let r = run("func.func @run() -> i32 {
  %lb = arith.constant 2 : index
  %ub = arith.constant 9 : index
  %st = arith.constant 3 : index
  %ext = arith.constant 5 : index
  %b = acc.bounds lowerbound(%lb : index) upperbound(%ub : index) stride(%st : index) -> !acc.data_bounds_ty
  %c = acc.bounds extent(%ext : index) -> !acc.data_bounds_ty
  %e = acc.get_extent %b : (!acc.data_bounds_ty) -> index
  %l = acc.get_lowerbound %b : (!acc.data_bounds_ty) -> index
  %u = acc.get_upperbound %b : (!acc.data_bounds_ty) -> index
  %s = acc.get_stride %b : (!acc.data_bounds_ty) -> index
  %e2 = acc.get_extent %c : (!acc.data_bounds_ty) -> index
  %l2 = acc.get_lowerbound %c : (!acc.data_bounds_ty) -> index
  %u2 = acc.get_upperbound %c : (!acc.data_bounds_ty) -> index
  %s2 = acc.get_stride %c : (!acc.data_bounds_ty) -> index
  %k1 = arith.constant 1000000 : index
  %k2 = arith.constant 100000 : index
  %k3 = arith.constant 10000 : index
  %k4 = arith.constant 1000 : index
  %k5 = arith.constant 100 : index
  %k6 = arith.constant 10 : index
  %p1 = arith.muli %e, %k1 : index
  %p2 = arith.muli %l, %k2 : index
  %p3 = arith.muli %u, %k3 : index
  %p4 = arith.muli %s, %k4 : index
  %p5 = arith.muli %e2, %k5 : index
  %p6 = arith.muli %u2, %k6 : index
  %q1 = arith.addi %p1, %p2 : index
  %q2 = arith.addi %q1, %p3 : index
  %q3 = arith.addi %q2, %p4 : index
  %q4 = arith.addi %q3, %p5 : index
  %q5 = arith.addi %q4, %p6 : index
  %q6 = arith.addi %q5, %l2 : index
  %q7 = arith.addi %q6, %s2 : index
  %r = arith.index_cast %q7 : index to i32
  func.return %r : i32
}");
    // b: extent 9 - 2 + 1 = 8, lower 2, upper 9, stride 3; c: extent 5, upper 4, lower 0, stride 1
    assert_eq!(int(r), 8_000_000 + 200_000 + 90_000 + 3_000 + 500 + 40 + 0 + 1);
}

#[test]
fn a_compute_region_runs_once_with_the_widths_it_was_given() {
    let r = run("func.func @run() -> i32 {
  %c4 = arith.constant 4 : index
  %m = memref.alloca() : memref<i32>
  %w0 = acc.par_width %c4 par_dim(#acc.par_dim<thread_x>)
  %w1 = acc.par_width par_dim(#acc.par_dim<block_x>)
  %v = acc.compute_region launch(%a0 = %w0, %a1 = %w1) ins(%x = %m) : (memref<i32>) -> (i32) {
    %i0 = arith.index_cast %a0 : index to i32
    %i1 = arith.index_cast %a1 : index to i32
    %s = arith.addi %i0, %i1 : i32
    memref.store %s, %x[] : memref<i32>
    acc.yield %s : i32
  } <{origin = \"acc.parallel\"}>
  %o = memref.load %m[] : memref<i32>
  %t = arith.addi %o, %v : i32
  func.return %t : i32
}");
    // the known width 4 and the unknown one, 1: 5 stored and yielded
    assert_eq!(int(r), 10);
}

#[test]
fn shared_memory_is_an_alloca() {
    let r = run("func.func @run() -> i32 {
  %sz = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %k = arith.constant 41 : i32
  %cache = acc.gpu_shared_memory(%sz) <{num_copies = 1 : i64, static_upper_bound_bytes = 16 : i64}> : (index) -> memref<?xi32>
  memref.store %k, %cache[%c3] : memref<?xi32>
  %v = memref.load %cache[%c3] : memref<?xi32>
  %one = arith.constant 1 : i32
  %r = arith.addi %v, %one : i32
  func.return %r : i32
}");
    assert_eq!(int(r), 42);
}

#[test]
fn the_reduction_ops_accumulate_combine_and_run_their_regions() {
    let r = run("func.func @run() -> i32 {
  %m = memref.alloca() : memref<i32>
  %arr = memref.alloca() : memref<3xi32>
  %part = memref.alloca() : memref<3xi32>
  %z = arith.constant 0 : i32
  %two = arith.constant 2 : i32
  %three = arith.constant 3 : i32
  %seven = arith.constant 7 : i32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  memref.store %two, %m[] : memref<i32>
  acc.reduction_accumulate %three to %m <mul> par_dims(#acc<par_dims[thread_x]>) : i32 -> memref<i32>
  acc.reduction_accumulate %seven to %m <add> : i32 -> memref<i32>
  %p = acc.reduction_init %m <add> : memref<i32> {
    %a = memref.alloca() : memref<i32>
    %c = arith.constant 100 : i32
    memref.store %c, %a[] : memref<i32>
    acc.yield %a : memref<i32>
  }
  %pv = memref.load %p[] : memref<i32>
  %ten = arith.constant 10 : i32
  %q = arith.addi %pv, %ten : i32
  memref.store %q, %p[] : memref<i32>
  acc.reduction_combine_region %p into %m : memref<i32> {
    %x = memref.load %p[] : memref<i32>
    %y = memref.load %m[] : memref<i32>
    %s = arith.addi %x, %y : i32
    memref.store %s, %m[] : memref<i32>
    acc.yield
  }
  linalg.fill ins(%two : i32) outs(%arr : memref<3xi32>)
  linalg.fill ins(%three : i32) outs(%part : memref<3xi32>)
  memref.store %seven, %part[%c1] : memref<3xi32>
  acc.reduction_combine %part into %arr <add> par_dims(#acc<par_dims[thread_x]>) : memref<3xi32>
  acc.reduction_accumulate_array %arr bounds() <add> par_dims(#acc<par_dims[thread_x]>) : memref<3xi32>
  %a1 = memref.load %arr[%c1] : memref<3xi32>
  %a2 = memref.load %arr[%c2] : memref<3xi32>
  %mv = memref.load %m[] : memref<i32>
  %k = arith.constant 1000 : i32
  %h = arith.constant 100 : i32
  %x1 = arith.muli %mv, %k : i32
  %x2 = arith.muli %a1, %h : i32
  %x3 = arith.addi %x1, %x2 : i32
  %x4 = arith.addi %x3, %a2 : i32
  func.return %x4 : i32
}");
    // m: 2 * 3 + 7 = 13, then + (100 + 10) = 123; arr: [2,2,2] + [3,7,3] = [5,9,5]
    assert_eq!(int(r), 123_000 + 900 + 5);
}

#[test]
fn a_privatization_handle_is_storage_and_on_device_is_the_host() {
    let r = run("func.func @run() -> i32 {
  %h = acc.privatize : () -> !acc.private_type<memref<i32>>
  %p = acc.private_local %h : (!acc.private_type<memref<i32>>) -> memref<i32>
  %k = arith.constant 30 : i32
  memref.store %k, %p[] : memref<i32>
  %v = memref.load %p[] : memref<i32>
  %host = arith.constant 2 : i32
  %gpu = arith.constant 4 : i32
  %on = acc.on_device %host : i32 -> i1
  %off = acc.on_device %gpu : i32 -> i1
  %a = arith.extui %on : i1 to i32
  %b = arith.extui %off : i1 to i32
  %ten = arith.constant 10 : i32
  %a10 = arith.muli %a, %ten : i32
  %s = arith.addi %v, %a10 : i32
  %t = arith.addi %s, %b : i32
  func.return %t : i32
}");
    assert_eq!(int(r), 40);
}

// MARK: acc.loop

fn order_program(clauses: &str) -> String {
    format!(
        "func.func @run() -> i32 {{
  %acc = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %three = arith.constant 3 : i32
  %four = arith.constant 4 : i32
  %seven = arith.constant 7 : i32
  %ten = arith.constant 10 : i32
  memref.store %z, %acc[] : memref<i32>
  acc.parallel {{
    acc.loop {clauses} control(%i : i32, %j : i32) = (%z, %z : i32, i32) to (%four, %three : i32, i32) step (%one, %one : i32, i32) {{
      %a = arith.muli %i, %ten : i32
      %v = arith.addi %a, %j : i32
      %o = memref.load %acc[] : memref<i32>
      %m = arith.muli %o, %seven : i32
      %n = arith.addi %m, %v : i32
      memref.store %n, %acc[] : memref<i32>
      acc.yield
    }}
    acc.yield
  }}
  %r = memref.load %acc[] : memref<i32>
  func.return %r : i32
}}"
    )
}

fn fold(order: &[i32]) -> i64 {
    order.iter().fold(0i32, |a, &v| a.wrapping_mul(7).wrapping_add(v)) as i64
}

#[test]
fn tile_runs_the_loop_tile_by_tile_and_gang_worker_vector_change_nothing() {
    // the first size is for the innermost loop (j), the last for i
    let r = run(&order_program("tile(%two, %two : i32, i32)"));
    let mut order = Vec::new();
    for ti in 0..2 {
        for tj in 0..2 {
            for i in (ti * 2)..(ti * 2 + 2).min(4) {
                for j in (tj * 2)..(tj * 2 + 2).min(3) {
                    order.push(i * 10 + j);
                }
            }
        }
    }
    assert_eq!(int(r) as i32 as i64, fold(&order));
    // sizes that differ: j in tiles of 3 (all of it), i in tiles of 1
    let r = run(&order_program("tile(%three, %one : i32, i32)"));
    let mut order = Vec::new();
    for i in 0..4 {
        for j in 0..3 {
            order.push(i * 10 + j);
        }
    }
    assert_eq!(int(r) as i32 as i64, fold(&order));
    // no tile: the plain order, and the parallelism clauses are not seen
    let plain = run(&order_program(""));
    let decorated = run(&order_program("gang worker(%two : i32) vector(%four : i32)"));
    assert_eq!(plain, decorated);
    assert_eq!(int(decorated) as i32 as i64, fold(&[0, 1, 2, 10, 11, 12, 20, 21, 22, 30, 31, 32]));
}

#[test]
fn an_acc_loop_private_and_reduction_clauses_are_settled_around_the_loop() {
    let r = run("acc.reduction.recipe @red : memref<i32> reduction_operator<add> init {
^bb0(%original: memref<i32>):
  %a = memref.alloca() : memref<i32>
  %c = arith.constant 0 : i32
  memref.store %c, %a[] : memref<i32>
  acc.yield %a : memref<i32>
} combiner {
^bb0(%lhs: memref<i32>, %rhs: memref<i32>):
  %x = memref.load %lhs[] : memref<i32>
  %y = memref.load %rhs[] : memref<i32>
  %k = arith.constant 2 : i32
  %d = arith.muli %y, %k : i32
  %s = arith.addi %x, %d : i32
  memref.store %s, %lhs[] : memref<i32>
  acc.yield %lhs : memref<i32>
}
func.func @run() -> i32 {
  %m = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %four = arith.constant 4 : i32
  %ten = arith.constant 10 : i32
  memref.store %ten, %m[] : memref<i32>
  %r = acc.reduction varPtr(%m : memref<i32>) recipe(@red) -> memref<i32> {name = \"m\"}
  acc.loop reduction(%r : memref<i32>) control(%i : i32) = (%z : i32) to (%four : i32) step (%one : i32) {
    %old = memref.load %r[] : memref<i32>
    %new = arith.addi %old, %i : i32
    memref.store %new, %r[] : memref<i32>
    acc.yield
  }
  %res = memref.load %m[] : memref<i32>
  func.return %res : i32
}");
    // 10 + 2 * (0 + 1 + 2 + 3)
    assert_eq!(int(r), 22);
}
