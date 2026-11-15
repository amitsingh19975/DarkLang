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
        // (`ptr` and `array<…>` are how the IR writes its own types)
        let part = part.replace("!llvm.ptr", "ptr").replace("!llvm.array<4 x i32>", "array<4xi32>");
        assert!(text.contains(&part), "{part}\n{text}");
    }
}
