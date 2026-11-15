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

const MEM: &str = "  %m = memref.alloca() : memref<i32>
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %three = arith.constant 3 : i32
  %c0 = arith.constant 0 : index
  memref.store %z, %m[] : memref<i32>
";

#[test]
fn a_loop_nest_of_two_dimensions_and_a_reduction_clause() {
    let r = run(&format!("func.func @run() -> i32 {{\n{MEM}
  omp.parallel {{
    omp.wsloop reduction(@add_i32 %m -> %acc : memref<i32>) {{
      omp.loop_nest (%i, %j) : i32 = (%z, %z) to (%two, %three) step (%one, %one) {{
        %p = arith.muli %i, %three : i32
        %q = arith.addi %p, %j : i32
        %old = memref.load %acc[] : memref<i32>
        %new = arith.addi %old, %q : i32
        memref.store %new, %acc[] : memref<i32>
        omp.yield
      }}
    }}
    omp.terminator
  }}
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"));
    // 0 + 1 + 2 + 3 + 4 + 5
    assert_eq!(r, Ok(Value::Int(15)));
}

#[test]
fn simd_task_taskloop_sections_critical_and_scope() {
    let r = run(&format!("func.func @run() -> i32 {{\n{MEM}
  %add = arith.constant 1 : i32
  omp.parallel {{
    omp.sections {{
      omp.section {{
        %a = memref.load %m[] : memref<i32>
        %b = arith.addi %a, %add : i32
        memref.store %b, %m[] : memref<i32>
        omp.terminator
      }}
      omp.section {{
        %a = memref.load %m[] : memref<i32>
        %b = arith.addi %a, %add : i32
        memref.store %b, %m[] : memref<i32>
        omp.terminator
      }}
      omp.terminator
    }}
    omp.critical {{
      %a = memref.load %m[] : memref<i32>
      %b = arith.addi %a, %add : i32
      memref.store %b, %m[] : memref<i32>
      omp.terminator
    }}
    omp.task {{
      %a = memref.load %m[] : memref<i32>
      %b = arith.addi %a, %add : i32
      memref.store %b, %m[] : memref<i32>
      omp.terminator
    }}
    omp.simd {{
      omp.loop_nest (%i) : i32 = (%z) to (%three) step (%one) {{
        %a = memref.load %m[] : memref<i32>
        %b = arith.addi %a, %add : i32
        memref.store %b, %m[] : memref<i32>
        omp.yield
      }}
    }}
    omp.taskloop.context {{
      omp.taskloop.wrapper {{
        omp.loop_nest (%i) : i32 = (%z) to (%two) step (%one) {{
          %a = memref.load %m[] : memref<i32>
          %b = arith.addi %a, %add : i32
          memref.store %b, %m[] : memref<i32>
          omp.yield
        }}
      }}
      omp.terminator
    }}
    omp.terminator
  }}
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"));
    // 2 sections, the critical, the task, 3 simd iterations and 2 of the taskloop
    assert_eq!(r, Ok(Value::Int(9)));
}

#[test]
fn atomics_read_write_update_and_capture() {
    let r = run(&format!("func.func @run() -> i32 {{\n{MEM}
  %v = memref.alloca() : memref<i32>
  omp.atomic.write %m = %three : memref<i32>, i32
  omp.atomic.update %m : memref<i32> {{
  ^bb0(%x: i32):
    %y = arith.addi %x, %two : i32
    omp.yield(%y : i32)
  }}
  omp.atomic.read %v = %m : memref<i32>, memref<i32>, i32
  %r = memref.load %v[] : memref<i32>
  func.return %r : i32
}}"));
    assert_eq!(r, Ok(Value::Int(5)));
    let r = run(&format!("func.func @run() -> i32 {{\n{MEM}
  %v = memref.alloca() : memref<i32>
  omp.atomic.capture {{
    omp.atomic.read %v = %m : memref<i32>, memref<i32>, i32
    omp.atomic.update %m : memref<i32> {{
    ^bb0(%x: i32):
      %y = arith.addi %x, %three : i32
      omp.yield(%y : i32)
    }}
    omp.terminator
  }}
  %a = memref.load %v[] : memref<i32>
  %b = memref.load %m[] : memref<i32>
  %r = arith.addi %a, %b : i32
  func.return %r : i32
}}"));
    // the old value 0, then the new 3
    assert_eq!(r, Ok(Value::Int(3)));
}

#[test]
fn declarations_and_target_data_do_nothing() {
    let r = run(&format!("omp.declare_reduction @add_i32 : i32 init {{
^bb0(%arg: i32):
  %c = arith.constant 0 : i32
  omp.yield(%c : i32)
}} combiner {{
^bb0(%a: i32, %b: i32):
  %s = arith.addi %a, %b : i32
  omp.yield(%s : i32)
}}
func.func @run() -> i32 {{\n{MEM}
  %info = omp.map.info var_ptr(%m : memref<i32>, i32) map_clauses(tofrom) capture(ByRef) -> memref<i32> {{name = \"m\"}}
  omp.target map_entries(%info -> %arg : memref<i32>) {{
    %k = arith.constant 3 : i32
    memref.store %k, %arg[] : memref<i32>
    omp.terminator
  }}
  omp.target_update map_entries(%info : memref<i32>)
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"));
    assert_eq!(r, Ok(Value::Int(3)));
}

#[test]
fn acc_loop_data_clauses_and_waits() {
    let r = run(&format!("func.func @run() -> i32 {{\n{MEM}
  %d = acc.copyin varPtr(%m : memref<i32>) -> memref<i32> {{name = \"m\"}}
  acc.enter_data dataOperands(%d : memref<i32>)
  acc.parallel dataOperands(%d : memref<i32>) {{
    acc.loop control(%i : i32) = (%z : i32) to (%three : i32) step (%one : i32) {{
      %a = memref.load %d[] : memref<i32>
      %b = arith.addi %a, %i : i32
      memref.store %b, %d[] : memref<i32>
      acc.yield
    }}
    acc.yield
  }}
  acc.wait
  acc.update host(%d : memref<i32>)
  acc.copyout accPtr(%d : memref<i32>) to varPtr(%m : memref<i32>) {{name = \"m\"}}
  acc.exit_data dataOperands(%d : memref<i32>)
  %r = memref.load %m[] : memref<i32>
  func.return %r : i32
}}"));
    // 0 + 1 + 2
    assert_eq!(r, Ok(Value::Int(3)));
}

#[test]
fn acc_loop_without_control_runs_once_and_atomics() {
    let r = run(&format!("func.func @run() -> i32 {{\n{MEM}
  %v = memref.alloca() : memref<i32>
  acc.loop {{
    acc.atomic.write %m = %three : memref<i32>, i32
    acc.yield
  }}
  acc.atomic.update %m : memref<i32> {{
  ^bb0(%x: i32):
    %y = arith.addi %x, %two : i32
    acc.yield %y : i32
  }}
  acc.atomic.read %v = %m : memref<i32>, memref<i32>, i32
  %r = memref.load %v[] : memref<i32>
  func.return %r : i32
}}"));
    assert_eq!(r, Ok(Value::Int(5)));
}
