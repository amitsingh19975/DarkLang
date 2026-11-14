use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn arithmetic_compare_and_select() {
    let r = run("func.func @run() -> i32 {
  %a = \"llvm.mlir.constant\"() <{value = 20 : i32}> : () -> i32
  %b = \"llvm.mlir.constant\"() <{value = 6 : i32}> : () -> i32
  %s = \"llvm.add\"(%a, %b) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  %m = \"llvm.mul\"(%s, %b) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  %d = \"llvm.sdiv\"(%m, %a) : (i32, i32) -> i32
  %lt = \"llvm.icmp\"(%b, %a) <{predicate = 2 : i64}> : (i32, i32) -> i1
  %r = \"llvm.select\"(%lt, %d, %b) : (i1, i32, i32) -> i32
  func.return %r : i32
}");
    // 26 * 6 / 20 = 7, and 6 < 20
    assert_eq!(r, Ok(Value::Int(7)));
}

#[test]
fn memory_through_alloca_gep_load_and_store() {
    let r = run("func.func @run() -> i32 {
  %n = \"llvm.mlir.constant\"() <{value = 4 : i64}> : () -> i64
  %one = \"llvm.mlir.constant\"() <{value = 1 : i64}> : () -> i64
  %v = \"llvm.mlir.constant\"() <{value = 42 : i32}> : () -> i32
  %p = \"llvm.alloca\"(%n) <{elem_type = i32, alignment = 4 : i64}> : (i64) -> !llvm.ptr
  %q = \"llvm.getelementptr\"(%p, %one) <{elem_type = i32, rawConstantIndices = array<i32: -2147483648>}> : (!llvm.ptr, i64) -> !llvm.ptr
  \"llvm.store\"(%v, %q) : (i32, !llvm.ptr) -> ()
  %x = \"llvm.load\"(%q) : (!llvm.ptr) -> i32
  func.return %x : i32
}");
    assert_eq!(r, Ok(Value::Int(42)));
}

#[test]
fn branches_and_intrinsics() {
    let r = run("func.func @run() -> f32 {
  %a = \"llvm.mlir.constant\"() <{value = 9.0 : f32}> : () -> f32
  %t = \"llvm.mlir.constant\"() <{value = true}> : () -> i1
  \"llvm.cond_br\"(%t)[^yes, ^no] <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (i1) -> ()
^yes:
  %r = \"llvm.intr.sqrt\"(%a) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> f32
  \"llvm.br\"()[^done(%r : f32)] : () -> ()
^no:
  \"llvm.br\"()[^done(%a : f32)] : () -> ()
^done(%x: f32):
  \"llvm.return\"(%x) : (f32) -> ()
}");
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn memcpy_memset_and_the_integer_intrinsics() {
    let r = run("func.func @run() -> i32 {
  %n = \"llvm.mlir.constant\"() <{value = 8 : i64}> : () -> i64
  %four = \"llvm.mlir.constant\"() <{value = 4 : i64}> : () -> i64
  %v = \"llvm.mlir.constant\"() <{value = 7 : i8}> : () -> i8
  %a = \"llvm.alloca\"(%n) <{elem_type = i8}> : (i64) -> !llvm.ptr
  %b = \"llvm.alloca\"(%n) <{elem_type = i8}> : (i64) -> !llvm.ptr
  \"llvm.intr.memset\"(%a, %v, %four) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
  \"llvm.intr.memcpy\"(%b, %a, %four) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  %x = \"llvm.load\"(%b) : (!llvm.ptr) -> i32
  %big = \"llvm.mlir.constant\"() <{value = 5 : i32}> : () -> i32
  %small = \"llvm.mlir.constant\"() <{value = 9 : i32}> : () -> i32
  %m = \"llvm.intr.smax\"(%big, %small) : (i32, i32) -> i32
  %c = \"llvm.intr.ucmp\"(%big, %small) : (i32, i32) -> i32
  %s = \"llvm.add\"(%m, %c) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  %r = \"llvm.add\"(%s, %x) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  func.return %r : i32
}");
    // 9 + (-1) + 0x07070707
    assert_eq!(r.map(|v| v.int().unwrap() as i32), Ok(8 + 0x0707_0707));
}

#[test]
fn a_switch_takes_its_case() {
    let r = run("func.func @run() -> i32 {
  %x = \"llvm.mlir.constant\"() <{value = 2 : i32}> : () -> i32
  \"llvm.switch\"(%x)[^other, ^one, ^two] <{case_operand_segments = array<i32: 0, 0>, case_values = dense<[1, 2]> : vector<2xi32>, operandSegmentSizes = array<i32: 1, 0, 0>}> : (i32) -> ()
^other:
  %z = \"llvm.mlir.constant\"() <{value = 0 : i32}> : () -> i32
  \"llvm.return\"(%z) : (i32) -> ()
^one:
  %a = \"llvm.mlir.constant\"() <{value = 10 : i32}> : () -> i32
  \"llvm.return\"(%a) : (i32) -> ()
^two:
  %b = \"llvm.mlir.constant\"() <{value = 20 : i32}> : () -> i32
  \"llvm.return\"(%b) : (i32) -> ()
}");
    assert_eq!(r, Ok(Value::Int(20)));
}

#[test]
fn llvm_func_is_a_function() {
    let vm = Vm::new();
    vm.add_source(
        "llvm.func @double(%x: i32) -> i32 {
  %t = \"llvm.add\"(%x, %x) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  \"llvm.return\"(%t) : (i32) -> ()
}
func.func @run() -> i32 {
  %a = \"llvm.mlir.constant\"() <{value = 21 : i32}> : () -> i32
  %r = \"llvm.call\"(%a) <{callee = @double, operandSegmentSizes = array<i32: 1, 0>, op_bundle_sizes = array<i32>}> : (i32) -> i32
  func.return %r : i32
}",
    )
    .unwrap();
    assert_eq!(vm.call("run", &[]), Ok(Value::Int(42)));
}

#[test]
fn struct_and_array_values() {
    let r = run("func.func @run() -> i32 {
  %zero = \"llvm.mlir.zero\"() : () -> !llvm.struct<(i32, f32)>
  %a = \"llvm.mlir.constant\"() <{value = 40 : i32}> : () -> i32
  %s = \"llvm.insertvalue\"(%zero, %a) <{position = array<i64: 0>}> : (!llvm.struct<(i32, f32)>, i32) -> !llvm.struct<(i32, f32)>
  %x = \"llvm.extractvalue\"(%s) <{position = array<i64: 0>}> : (!llvm.struct<(i32, f32)>) -> i32
  %arr = \"llvm.mlir.zero\"() : () -> !llvm.array<3 x i32>
  %two = \"llvm.mlir.constant\"() <{value = 2 : i32}> : () -> i32
  %b = \"llvm.insertvalue\"(%arr, %two) <{position = array<i64: 2>}> : (!llvm.array<3 x i32>, i32) -> !llvm.array<3 x i32>
  %y = \"llvm.extractvalue\"(%b) <{position = array<i64: 2>}> : (!llvm.array<3 x i32>) -> i32
  %r = \"llvm.add\"(%x, %y) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  func.return %r : i32
}");
    assert_eq!(r, Ok(Value::Int(42)));
}

#[test]
fn compare_exchange_and_atomic_add() {
    let r = run("func.func @run() -> i32 {
  %one = \"llvm.mlir.constant\"() <{value = 1 : i64}> : () -> i64
  %five = \"llvm.mlir.constant\"() <{value = 5 : i32}> : () -> i32
  %nine = \"llvm.mlir.constant\"() <{value = 9 : i32}> : () -> i32
  %p = \"llvm.alloca\"(%one) <{elem_type = i32}> : (i64) -> !llvm.ptr
  \"llvm.store\"(%five, %p) : (i32, !llvm.ptr) -> ()
  %pair = \"llvm.cmpxchg\"(%p, %five, %nine) <{success_ordering = 5 : i64, failure_ordering = 5 : i64}> : (!llvm.ptr, i32, i32) -> !llvm.struct<(i32, i1)>
  %old = \"llvm.extractvalue\"(%pair) <{position = array<i64: 0>}> : (!llvm.struct<(i32, i1)>) -> i32
  %added = \"llvm.atomicrmw\"(%p, %five) <{bin_op = 1 : i64, ordering = 5 : i64}> : (!llvm.ptr, i32) -> i32
  %now = \"llvm.load\"(%p) : (!llvm.ptr) -> i32
  %s = \"llvm.add\"(%old, %added) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  %r = \"llvm.add\"(%s, %now) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  func.return %r : i32
}");
    // old 5, then the cell is 9 and the add returns 9 and leaves 14: 5 + 9 + 14
    assert_eq!(r, Ok(Value::Int(28)));
}
