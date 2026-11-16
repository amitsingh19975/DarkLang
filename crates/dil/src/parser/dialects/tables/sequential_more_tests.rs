use crate::vm::{Value, Vm};

pub(super) fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

pub(super) fn int(r: Result<Value, String>) -> i64 {
    match r {
        Ok(Value::Int(n)) => n,
        other => panic!("{other:?}"),
    }
}

/// The scalar the programs below keep in `%m`.
pub(super) const M: &str = "  %m = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %five = arith.constant 5 : i32
  %four = arith.constant 4 : i32
  %big = arith.constant 99 : i32
  memref.store %five, %m[] : memref<i32>
";

// MARK: private, firstprivate, lastprivate

#[test]
fn a_private_variable_is_a_fresh_copy_and_the_original_stays() {
    let r = run(&format!(
        "omp.private {{type = private}} @p_i32 : i32
func.func @run() -> i32 {{
{M}
  omp.parallel private(@p_i32 %m -> %a : memref<i32>) {{
    memref.store %big, %a[] : memref<i32>
    omp.terminator
  }}
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"
    ));
    assert_eq!(int(r), 5);
}

#[test]
fn firstprivate_starts_from_the_original_and_writes_do_not_reach_it() {
    let r = run(&format!(
        "omp.private {{type = firstprivate}} @fp_i32 : i32
func.func @run() -> i32 {{
{M}
  %seen = memref.alloca() : memref<i32>
  omp.parallel private(@fp_i32 %m -> %a : memref<i32>) {{
    %v = memref.load %a[] : memref<i32>
    memref.store %v, %seen[] : memref<i32>
    memref.store %big, %a[] : memref<i32>
    omp.terminator
  }}
  %s = memref.load %seen[] : memref<i32>
  %o = memref.load %m[] : memref<i32>
  %h = arith.constant 100 : i32
  %x = arith.muli %s, %h : i32
  %r = arith.addi %x, %o : i32
  func.return %r : i32
}}"
    ));
    // the copy held 5, the original is still 5
    assert_eq!(int(r), 505);
}

#[test]
fn a_privatizer_runs_its_init_copy_and_dealloc_regions() {
    let r = run(&format!(
        "omp.private {{type = firstprivate}} @fp : i32 init {{
^bb0(%mold: memref<i32>, %priv: memref<i32>):
  %ten = arith.constant 10 : i32
  memref.store %ten, %priv[] : memref<i32>
  omp.yield(%priv : memref<i32>)
}} copy {{
^bb0(%orig: memref<i32>, %priv: memref<i32>):
  %o = memref.load %orig[] : memref<i32>
  %p = memref.load %priv[] : memref<i32>
  %s = arith.addi %o, %p : i32
  memref.store %s, %priv[] : memref<i32>
  omp.yield(%priv : memref<i32>)
}} dealloc {{
^bb0(%priv: memref<i32>):
  omp.yield
}}
func.func @run() -> i32 {{
{M}
  %seen = memref.alloca() : memref<i32>
  omp.parallel private(@fp %m -> %a : memref<i32>) {{
    %v = memref.load %a[] : memref<i32>
    memref.store %v, %seen[] : memref<i32>
    omp.terminator
  }}
  %s = memref.load %seen[] : memref<i32>
  func.return %s : i32
}}"
    ));
    // init stored 10, copy added the original 5
    assert_eq!(int(r), 15);
}

#[test]
fn lastprivate_copies_the_last_iteration_back() {
    let r = run(&format!(
        "omp.private {{type = private}} @lp : i32
func.func @run() -> i32 {{
{M}
  omp.parallel {{
    omp.wsloop private(@lp %m -> %a : memref<i32>) {{
      omp.loop_nest (%i) : i32 = (%z) to (%four) step (%one) {{
        memref.store %i, %a[] : memref<i32>
        omp.yield
      }}
    }}
    omp.terminator
  }}
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"
    ));
    // a private copy never reaches the original
    assert_eq!(int(r), 5);
    let r = run(&format!(
        "omp.private {{type = private}} @lp : i32
func.func @run() -> i32 {{
{M}
  omp.parallel {{
    omp.wsloop lastprivate(@lp %m -> %a : memref<i32>) {{
      omp.loop_nest (%i) : i32 = (%z) to (%four) step (%one) {{
        memref.store %i, %a[] : memref<i32>
        omp.yield
      }}
    }}
    omp.terminator
  }}
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"
    ));
    // the last iteration is 3
    assert_eq!(int(r), 3);
}

// MARK: reduction

const ADD2: &str = "omp.declare_reduction @add2 : i32 init {
^bb0(%arg: i32):
  %c = arith.constant 0 : i32
  omp.yield(%c : i32)
} combiner {
^bb0(%a: i32, %b: i32):
  %two = arith.constant 2 : i32
  %d = arith.muli %b, %two : i32
  %s = arith.addi %a, %d : i32
  omp.yield(%s : i32)
}";

#[test]
fn a_reduction_runs_the_declared_init_and_combiner() {
    let r = run(&format!(
        "{ADD2}
func.func @run() -> i32 {{
{M}
  omp.parallel {{
    omp.wsloop reduction(@add2 %m -> %acc : memref<i32>) {{
      omp.loop_nest (%i) : i32 = (%z) to (%five) step (%one) {{
        %old = memref.load %acc[] : memref<i32>
        %new = arith.addi %old, %i : i32
        memref.store %new, %acc[] : memref<i32>
        omp.yield
      }}
    }}
    omp.terminator
  }}
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"
    ));
    // the copy sums 0..5 = 10 from the identity 0, the combiner gives 5 + 2 * 10
    assert_eq!(int(r), 25);
}
