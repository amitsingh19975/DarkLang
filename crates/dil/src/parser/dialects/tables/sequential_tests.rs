use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn a_worksharing_loop_is_a_loop() {
    let r = run("func.func @run() -> i32 {
  %m = memref.alloca() : memref<1xi32>
  %c0 = arith.constant 0 : index
  %z = arith.constant 0 : i32
  %lb = arith.constant 0 : i32
  %ub = arith.constant 5 : i32
  %st = arith.constant 1 : i32
  memref.store %z, %m[%c0] : memref<1xi32>
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%i) : i32 = (%lb) to (%ub) step (%st) {
        %old = memref.load %m[%c0] : memref<1xi32>
        %new = arith.addi %old, %i : i32
        memref.store %new, %m[%c0] : memref<1xi32>
        omp.yield
      }
    }
    omp.terminator
  }
  omp.barrier
  %r = memref.load %m[%c0] : memref<1xi32>
  func.return %r : i32
}");
    // 0 + 1 + 2 + 3 + 4
    assert_eq!(r, Ok(Value::Int(10)));
}

#[test]
fn single_critical_and_acc_regions_run_once() {
    let r = run("func.func @run() -> i32 {
  %m = memref.alloca() : memref<1xi32>
  %c0 = arith.constant 0 : index
  %one = arith.constant 1 : i32
  %z = arith.constant 0 : i32
  memref.store %z, %m[%c0] : memref<1xi32>
  omp.parallel {
    omp.single {
      %a = memref.load %m[%c0] : memref<1xi32>
      %b = arith.addi %a, %one : i32
      memref.store %b, %m[%c0] : memref<1xi32>
      omp.terminator
    }
    omp.terminator
  }
  acc.parallel {
    %a = memref.load %m[%c0] : memref<1xi32>
    %b = arith.addi %a, %one : i32
    memref.store %b, %m[%c0] : memref<1xi32>
    acc.yield
  }
  %r = memref.load %m[%c0] : memref<1xi32>
  func.return %r : i32
}");
    assert_eq!(r, Ok(Value::Int(2)));
}
