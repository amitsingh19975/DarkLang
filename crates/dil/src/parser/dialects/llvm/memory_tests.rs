use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

const CUSTOM: &str = "llvm.mlir.global constant @table(dense<[10, 20, 30, 40]> : tensor<4xi32>) : !llvm.array<4 x i32>
func.func @run() -> i32 {
  %n = arith.constant 4 : i64
  %one = arith.constant 1 : index
  %five = arith.constant 5 : i32
  %nine = arith.constant 9 : i32
  %p = llvm.alloca %n x i32 {alignment = 4 : i64} : (i64) -> !llvm.ptr
  %q = llvm.getelementptr %p[%one] : (!llvm.ptr, index) -> !llvm.ptr, i32
  llvm.store %five, %q {alignment = 4 : i64} : i32, !llvm.ptr
  %pair = llvm.cmpxchg %q, %five, %nine seq_cst seq_cst : !llvm.ptr, i32
  %old = \"llvm.extractvalue\"(%pair) <{position = array<i64: 0>}> : (!llvm.struct<(i32, i1)>) -> i32
  %added = llvm.atomicrmw add %q, %five seq_cst : !llvm.ptr, i32
  %now = llvm.load %q : !llvm.ptr -> i32
  %t = llvm.mlir.addressof @table : !llvm.ptr
  %third = llvm.getelementptr %t[2] : (!llvm.ptr) -> !llvm.ptr, i32
  %x = llvm.load %third : !llvm.ptr -> i32
  %i = llvm.ptrtoint %t : !llvm.ptr to i64
  %back = llvm.inttoptr %i : i64 to !llvm.ptr
  %first = llvm.load %back : !llvm.ptr -> i32
  %z = llvm.mlir.zero : !llvm.ptr
  %zi = llvm.ptrtoint %z : !llvm.ptr to i64
  %s = arith.addi %old, %added : i32
  %s2 = arith.addi %s, %now : i32
  %s3 = arith.addi %s2, %x : i32
  %s4 = arith.addi %s3, %first : i32
  %zt = arith.trunci %zi : i64 to i32
  %r = arith.addi %s4, %zt : i32
  func.return %r : i32
}";

#[test]
fn the_memory_ops_in_mlir_syntax_run() {
    // old 5, add returns 9 and leaves 14, the table's third is 30 and its first 10, null is 0
    assert_eq!(run(CUSTOM), Ok(Value::Int(5 + 9 + 14 + 30 + 10)));
}

#[test]
fn a_gep_into_an_aggregate_goes_by_the_layout() {
    let r = run("func.func @run() -> i32 {
  %one = arith.constant 1 : i64
  %v = arith.constant 7 : i32
  %p = llvm.alloca %one x struct<a: i8, b: i32> : (i64) -> !llvm.ptr
  %f = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i32>
  llvm.store %v, %f : i32, !llvm.ptr
  %g = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i32>
  %x = llvm.load %g : !llvm.ptr -> i32
  func.return %x : i32
}");
    assert_eq!(r, Ok(Value::Int(7)));
}

#[test]
fn the_memory_ops_print_in_mlir_syntax() {
    let text = crate::testing::convert::round_trip(CUSTOM);
    for part in [
        "llvm.alloca %n x i32 {alignment = 4 : i64} : (i64) -> !llvm.ptr",
        "llvm.getelementptr %p[%one] : (!llvm.ptr, index) -> !llvm.ptr, i32",
        "llvm.getelementptr %t[2] : (!llvm.ptr) -> !llvm.ptr, i32",
        "llvm.store %five, %q {alignment = 4 : i64} : i32, !llvm.ptr",
        "llvm.cmpxchg %q, %five, %nine seq_cst seq_cst : !llvm.ptr, i32",
        "llvm.atomicrmw add %q, %five seq_cst : !llvm.ptr, i32",
        "llvm.load %q : !llvm.ptr -> i32",
        "llvm.ptrtoint %t : !llvm.ptr to i64",
        "llvm.inttoptr %i : i64 to !llvm.ptr",
        "llvm.mlir.zero : !llvm.ptr",
        "llvm.mlir.addressof @table : !llvm.ptr",
        "llvm.mlir.global external constant @table(dense<[10, 20, 30, 40]> : tensor<4xi32>) : !llvm.array<4 x i32>",
    ] {
        // (`array<…>` is how the IR writes its own array type)
        let part = part.replace("!llvm.array<4 x i32>", "array<4xi32>");
        assert!(text.contains(&part), "{part}\n{text}");
    }
}

#[test]
fn atomicrmw_uinc_udec_usub_ops() {
    let r = run("func.func @run() -> i32 {
  %one = arith.constant 1 : i64
  %p = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  llvm.store %c2, %p : i32, !llvm.ptr
  // uinc_wrap(2, 3) -> old=2, new=3; uinc_wrap(3, 3) -> old=3, new=0
  %a = llvm.atomicrmw uinc_wrap %p, %c3 seq_cst : !llvm.ptr, i32
  %b = llvm.atomicrmw uinc_wrap %p, %c3 seq_cst : !llvm.ptr, i32
  // udec_wrap(0, 5) -> old=0, new=5; udec_wrap(5, 5) -> old=5, new=4
  %c = llvm.atomicrmw udec_wrap %p, %c5 seq_cst : !llvm.ptr, i32
  %d = llvm.atomicrmw udec_wrap %p, %c5 seq_cst : !llvm.ptr, i32
  // usub_cond(4, 5) -> old=4, new=4 (4 < 5); usub_cond(4, 3) -> old=4, new=1
  %e = llvm.atomicrmw usub_cond %p, %c5 seq_cst : !llvm.ptr, i32
  %f = llvm.atomicrmw usub_cond %p, %c3 seq_cst : !llvm.ptr, i32
  // usub_sat(1, 5) -> old=1, new=0
  %g = llvm.atomicrmw usub_sat %p, %c5 seq_cst : !llvm.ptr, i32
  %fin = llvm.load %p : !llvm.ptr -> i32
  // 2 + 3 + 0 + 5 + 4 + 4 + 1 + 0 = 19
  %s1 = arith.addi %a, %b : i32
  %s2 = arith.addi %s1, %c : i32
  %s3 = arith.addi %s2, %d : i32
  %s4 = arith.addi %s3, %e : i32
  %s5 = arith.addi %s4, %f : i32
  %s6 = arith.addi %s5, %g : i32
  %s7 = arith.addi %s6, %fin : i32
  func.return %s7 : i32
}");
    assert_eq!(r, Ok(Value::Int(19)));
}
