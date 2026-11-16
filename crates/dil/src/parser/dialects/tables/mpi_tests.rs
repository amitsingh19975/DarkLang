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

#[test]
fn messages_to_oneself() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 4.5 : f32
  %g = arith.constant 1.0 : f32
  %rank = arith.constant 0 : i32
  %tag = arith.constant 7 : i32
  %a = memref.alloca() : memref<2xf32>
  %b = memref.alloca() : memref<2xf32>
  memref.store %f, %a[%c0] : memref<2xf32>
  %comm = mpi.comm_world : !mpi.comm
  %rc = mpi.send(%a, %tag, %rank, %comm) : memref<2xf32>, i32, i32 -> !mpi.retval
  memref.store %g, %a[%c0] : memref<2xf32>
  %rc2 = mpi.recv(%b, %tag, %rank, %comm) : memref<2xf32>, i32, i32 -> !mpi.retval
  %ok = mpi.retval_check %rc2 = MPI_SUCCESS : i1
  %x = memref.load %b[%c0] : memref<2xf32>
  %y = arith.select %ok, %x, %g : f32
  func.return %y : f32
}");
    assert_eq!(r, Ok(Value::Float(4.5)));
}

#[test]
fn nonblocking_and_split() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 3.5 : f32
  %rank = arith.constant 0 : i32
  %tag = arith.constant 1 : i32
  %a = memref.alloca() : memref<1xf32>
  %b = memref.alloca() : memref<1xf32>
  memref.store %f, %a[%c0] : memref<1xf32>
  %comm = mpi.comm_world : !mpi.comm
  %rc, %sub = mpi.comm_split(%comm, %rank, %rank) : !mpi.retval, !mpi.comm
  %r1, %req1 = mpi.isend(%a, %tag, %rank, %sub) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request
  %r2, %req2 = mpi.irecv(%b, %tag, %rank, %sub) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request
  %r3 = mpi.wait(%req2) : !mpi.request -> !mpi.retval
  %x = memref.load %b[%c0] : memref<1xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(3.5)));
}

#[test]
fn a_receive_posted_before_its_send_is_filled_by_it() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 6.5 : f32
  %rank = arith.constant 0 : i32
  %tag = arith.constant 3 : i32
  %a = memref.alloca() : memref<1xf32>
  %b = memref.alloca() : memref<1xf32>
  memref.store %f, %a[%c0] : memref<1xf32>
  %comm = mpi.comm_world : !mpi.comm
  %r1, %req1 = mpi.irecv(%b, %tag, %rank, %comm) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request
  %r2, %req2 = mpi.isend(%a, %tag, %rank, %comm) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request
  %r3 = mpi.wait(%req1) : !mpi.request -> !mpi.retval
  %r4 = mpi.wait(%req2) : !mpi.request -> !mpi.retval
  %x = memref.load %b[%c0] : memref<1xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(6.5)));
}

#[test]
fn a_wait_before_the_send_is_not_paired() {
    // the `wait` for the receive comes before the send: it would wait for ever, so the receive stays and the program does not lower
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 6.5 : f32
  %rank = arith.constant 0 : i32
  %tag = arith.constant 3 : i32
  %a = memref.alloca() : memref<1xf32>
  %b = memref.alloca() : memref<1xf32>
  memref.store %f, %a[%c0] : memref<1xf32>
  %comm = mpi.comm_world : !mpi.comm
  %r1, %req1 = mpi.irecv(%b, %tag, %rank, %comm) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request
  %r3 = mpi.wait(%req1) : !mpi.request -> !mpi.retval
  %r2, %req2 = mpi.isend(%a, %tag, %rank, %comm) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request
  %x = memref.load %b[%c0] : memref<1xf32>
  func.return %x : f32
}");
    assert!(r.is_err(), "{r:?}");
}
