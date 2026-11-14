use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn one_rank_world_and_allreduce() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 2.5 : f32
  %send = memref.alloca() : memref<2xf32>
  %recv = memref.alloca() : memref<2xf32>
  memref.store %f, %send[%c0] : memref<2xf32>
  %rc0 = mpi.init : !mpi.retval
  %comm = mpi.comm_world : !mpi.comm
  %rc1, %size = mpi.comm_size(%comm) : !mpi.retval, i32
  %rc2 = mpi.allreduce(%send, %recv, MPI_SUM, %comm) : memref<2xf32>, memref<2xf32> -> !mpi.retval
  %x = memref.load %recv[%c0] : memref<2xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(2.5)));
}
