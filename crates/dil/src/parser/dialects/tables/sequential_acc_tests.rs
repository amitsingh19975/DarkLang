use super::sequential_more_tests::{M, int, run};

#[test]
fn acc_private_and_firstprivate_recipes_make_the_copies() {
    let r = run(&format!(
        "acc.private.recipe @priv_i32 : memref<i32> init {{
^bb0(%original: memref<i32>):
  %a = memref.alloca() : memref<i32>
  %c = arith.constant 7 : i32
  memref.store %c, %a[] : memref<i32>
  acc.yield %a : memref<i32>
}}
acc.firstprivate.recipe @fp_i32 : memref<i32> init {{
^bb0(%original: memref<i32>):
  %a = memref.alloca() : memref<i32>
  acc.yield %a : memref<i32>
}} copy {{
^bb0(%original: memref<i32>, %privatized: memref<i32>):
  %v = memref.load %original[] : memref<i32>
  %k = arith.constant 1000 : i32
  %w = arith.addi %v, %k : i32
  memref.store %w, %privatized[] : memref<i32>
  acc.terminator
}}
func.func @run() -> i32 {{
{M}
  %n = memref.alloca() : memref<i32>
  memref.store %two, %n[] : memref<i32>
  %seen = memref.alloca() : memref<i32>
  %seen2 = memref.alloca() : memref<i32>
  %p = acc.private varPtr(%m : memref<i32>) recipe(@priv_i32) -> memref<i32> {{name = \"m\"}}
  %f = acc.firstprivate varPtr(%n : memref<i32>) recipe(@fp_i32) -> memref<i32> {{name = \"n\"}}
  acc.parallel private(%p : memref<i32>) firstprivate(%f : memref<i32>) {{
    %v = memref.load %p[] : memref<i32>
    memref.store %v, %seen[] : memref<i32>
    %w = memref.load %f[] : memref<i32>
    memref.store %w, %seen2[] : memref<i32>
    memref.store %big, %p[] : memref<i32>
    memref.store %big, %f[] : memref<i32>
    acc.yield
  }}
  %a = memref.load %seen[] : memref<i32>
  %b = memref.load %seen2[] : memref<i32>
  %o = memref.load %m[] : memref<i32>
  %p2 = memref.load %n[] : memref<i32>
  %h = arith.constant 100000 : i32
  %t = arith.constant 1000000 : i32
  %x = arith.muli %a, %t : i32
  %y = arith.muli %b, %h : i32
  %s1 = arith.addi %x, %y : i32
  %o10 = arith.constant 10 : i32
  %oo = arith.muli %o, %o10 : i32
  %s2 = arith.addi %s1, %oo : i32
  %s3 = arith.addi %s2, %p2 : i32
  func.return %s3 : i32
}}"
    ));
    // private 7, firstprivate 2 + 1000, the originals 5 and 2 stay
    assert_eq!(int(r), 7_000_000 + 100_200_000 + 50 + 2);
}

#[test]
fn an_acc_reduction_recipe_initialises_and_combines() {
    let r = run(&format!(
        "acc.reduction.recipe @red_add : memref<i32> reduction_operator<add> init {{
^bb0(%original: memref<i32>):
  %a = memref.alloca() : memref<i32>
  %c = arith.constant 0 : i32
  memref.store %c, %a[] : memref<i32>
  acc.yield %a : memref<i32>
}} combiner {{
^bb0(%lhs: memref<i32>, %rhs: memref<i32>):
  %x = memref.load %lhs[] : memref<i32>
  %y = memref.load %rhs[] : memref<i32>
  %k = arith.constant 2 : i32
  %d = arith.muli %y, %k : i32
  %s = arith.addi %x, %d : i32
  memref.store %s, %lhs[] : memref<i32>
  acc.yield %lhs : memref<i32>
}}
func.func @run() -> i32 {{
{M}
  %r = acc.reduction varPtr(%m : memref<i32>) recipe(@red_add) -> memref<i32> {{name = \"m\"}}
  acc.parallel reduction(%r : memref<i32>) {{
    acc.loop control(%i : i32) = (%z : i32) to (%five : i32) step (%one : i32) {{
      %old = memref.load %r[] : memref<i32>
      %new = arith.addi %old, %i : i32
      memref.store %new, %r[] : memref<i32>
      acc.yield
    }}
    acc.yield
  }}
  %res = memref.load %m[] : memref<i32>
  func.return %res : i32
}}"
    ));
    // the copy sums 0..5 = 10 from 0; the combiner gives 5 + 2 * 10
    assert_eq!(int(r), 25);
}
