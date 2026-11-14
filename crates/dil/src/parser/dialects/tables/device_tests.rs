use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn a_kernel_reads_its_ids_through_nvvm_and_rocdl() {
    let r = run("func.func @run() -> i32 {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c0 = arith.constant 0 : index
  %out = memref.alloca() : memref<8xi32>
  gpu.launch blocks(%c1, %c1, %c1) threads(%c4, %c1, %c1) {
    %t = nvvm.read.ptx.sreg.tid.x : i32
    %n = nvvm.read.ptx.sreg.ntid.x : i32
    %w = rocdl.workitem.id.x : i32
    %v = arith.addi %t, %w : i32
    %s = arith.addi %v, %n : i32
    nvvm.barrier
    %i = gpu.thread_id {dim = \"x\"}
    memref.store %s, %out[%i] : memref<8xi32>
  }
  %r = memref.load %out[%c1] : memref<8xi32>
  func.return %r : i32
}");
    // thread 1: 1 + 1 + 4
    assert_eq!(r, Ok(Value::Int(6)));
}
