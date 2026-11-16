//! The `omp` and `acc` programs of `dialect_tests`: the clause semantics and the loop transformations, each through MLIR and run natively equal to the VM.

const M: &str = "  %m = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %five = arith.constant 5 : i32
  %four = arith.constant 4 : i32
  %big = arith.constant 99 : i32
  memref.store %five, %m[] : memref<i32>
";

fn with_m(decls: &str, name: &str, body: &str) -> String {
    format!("{decls}\nfunc.func @{name}() -> i32 {{\n{M}{body}\n}}")
}

pub(super) fn programs() -> Vec<(&'static str, String)> {
    let mut all = base();
    all.extend(super::omp_more::programs());
    all
}

fn base() -> Vec<(&'static str, String)> {
    vec![
        (
            "omp private copy",
            with_m(
                "omp.private {type = private} @tp_priv : i32",
                "t_omp_private",
                "  omp.parallel private(@tp_priv %m -> %a : memref<i32>) {
    memref.store %big, %a[] : memref<i32>
    omp.terminator
  }
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32",
            ),
        ),
        (
            "omp privatizer regions",
            with_m(
                "omp.private {type = firstprivate} @tp_fp : i32 init {
^bb0(%mold: memref<i32>, %priv: memref<i32>):
  %ten = arith.constant 10 : i32
  memref.store %ten, %priv[] : memref<i32>
  omp.yield(%priv : memref<i32>)
} copy {
^bb0(%orig: memref<i32>, %priv: memref<i32>):
  %o = memref.load %orig[] : memref<i32>
  %p = memref.load %priv[] : memref<i32>
  %s = arith.addi %o, %p : i32
  memref.store %s, %priv[] : memref<i32>
  omp.yield(%priv : memref<i32>)
} dealloc {
^bb0(%priv: memref<i32>):
  omp.yield
}",
                "t_omp_privatizer",
                "  %seen = memref.alloca() : memref<i32>
  omp.parallel private(@tp_fp %m -> %a : memref<i32>) {
    %v = memref.load %a[] : memref<i32>
    memref.store %v, %seen[] : memref<i32>
    omp.terminator
  }
  %s = memref.load %seen[] : memref<i32>
  func.return %s : i32",
            ),
        ),
        (
            "omp lastprivate",
            with_m(
                "omp.private {type = private} @tp_lp : i32",
                "t_omp_lastprivate",
                "  omp.parallel {
    omp.wsloop lastprivate(@tp_lp %m -> %a : memref<i32>) {
      omp.loop_nest (%i) : i32 = (%z) to (%four) step (%one) {
        memref.store %i, %a[] : memref<i32>
        omp.yield
      }
    }
    omp.terminator
  }
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32",
            ),
        ),
        (
            "omp declared reduction",
            with_m(
                "omp.declare_reduction @tp_add2 : i32 init {
^bb0(%arg: i32):
  %c = arith.constant 0 : i32
  omp.yield(%c : i32)
} combiner {
^bb0(%a: i32, %b: i32):
  %two = arith.constant 2 : i32
  %d = arith.muli %b, %two : i32
  %s = arith.addi %a, %d : i32
  omp.yield(%s : i32)
}",
                "t_omp_reduction",
                "  omp.parallel {
    omp.wsloop reduction(@tp_add2 %m -> %acc : memref<i32>) {
      omp.loop_nest (%i) : i32 = (%z) to (%five) step (%one) {
        %old = memref.load %acc[] : memref<i32>
        %new = arith.addi %old, %i : i32
        memref.store %new, %acc[] : memref<i32>
        omp.yield
      }
    }
    omp.terminator
  }
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32",
            ),
        ),
        (
            "acc private/firstprivate recipes",
            with_m(
                "acc.private.recipe @tp_priv_i32 : memref<i32> init {
^bb0(%original: memref<i32>):
  %a = memref.alloca() : memref<i32>
  %c = arith.constant 7 : i32
  memref.store %c, %a[] : memref<i32>
  acc.yield %a : memref<i32>
}
acc.firstprivate.recipe @tp_fp_i32 : memref<i32> init {
^bb0(%original: memref<i32>):
  %a = memref.alloca() : memref<i32>
  acc.yield %a : memref<i32>
} copy {
^bb0(%original: memref<i32>, %privatized: memref<i32>):
  %v = memref.load %original[] : memref<i32>
  %k = arith.constant 1000 : i32
  %w = arith.addi %v, %k : i32
  memref.store %w, %privatized[] : memref<i32>
  acc.terminator
}",
                "t_acc_private",
                "  %n = memref.alloca() : memref<i32>
  memref.store %two, %n[] : memref<i32>
  %seen = memref.alloca() : memref<i32>
  %seen2 = memref.alloca() : memref<i32>
  %p = acc.private varPtr(%m : memref<i32>) recipe(@tp_priv_i32) -> memref<i32> {name = \"m\"}
  %f = acc.firstprivate varPtr(%n : memref<i32>) recipe(@tp_fp_i32) -> memref<i32> {name = \"n\"}
  acc.parallel private(%p : memref<i32>) firstprivate(%f : memref<i32>) {
    %v = memref.load %p[] : memref<i32>
    memref.store %v, %seen[] : memref<i32>
    %w = memref.load %f[] : memref<i32>
    memref.store %w, %seen2[] : memref<i32>
    memref.store %big, %p[] : memref<i32>
    memref.store %big, %f[] : memref<i32>
    acc.yield
  }
  %a = memref.load %seen[] : memref<i32>
  %b = memref.load %seen2[] : memref<i32>
  %o = memref.load %m[] : memref<i32>
  %t = arith.constant 1000 : i32
  %x = arith.muli %a, %t : i32
  %s1 = arith.addi %x, %b : i32
  %oo = arith.addi %s1, %o : i32
  func.return %oo : i32",
            ),
        ),
        (
            "acc reduction recipe",
            with_m(
                "acc.reduction.recipe @tp_red_add : memref<i32> reduction_operator<add> init {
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
}",
                "t_acc_reduction",
                "  %r = acc.reduction varPtr(%m : memref<i32>) recipe(@tp_red_add) -> memref<i32> {name = \"m\"}
  acc.parallel reduction(%r : memref<i32>) {
    acc.loop control(%i : i32) = (%z : i32) to (%five : i32) step (%one : i32) {
      %old = memref.load %r[] : memref<i32>
      %new = arith.addi %old, %i : i32
      memref.store %new, %r[] : memref<i32>
      acc.yield
    }
    acc.yield
  }
  %res = memref.load %m[] : memref<i32>
  func.return %res : i32",
            ),
        ),
    ]
}
