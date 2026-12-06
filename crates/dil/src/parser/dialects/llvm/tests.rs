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

fn i32c(name: &str, v: i64) -> String {
    format!("  %{name} = \"llvm.mlir.constant\"() <{{value = {v} : i32}}> : () -> i32\n")
}

/// A function `run` of two `i32` constants and the op `name` (a binary intrinsic), returning its result.
fn binary(name: &str, a: i64, b: i64) -> Result<Value, String> {
    run(&format!(
        "func.func @run() -> i32 {{\n{}{}  %r = \"{name}\"(%a, %b) : (i32, i32) -> i32\n  func.return %r : i32\n}}",
        i32c("a", a),
        i32c("b", b)
    ))
}

fn int(r: Result<Value, String>) -> i64 {
    r.unwrap().int().unwrap() as i32 as i64
}

#[test]
fn saturating_integer_intrinsics() {
    let max = i32::MAX as i64;
    let min = i32::MIN as i64;
    assert_eq!(int(binary("llvm.intr.sadd.sat", max, 5)), max);
    assert_eq!(int(binary("llvm.intr.sadd.sat", min, -5)), min);
    assert_eq!(int(binary("llvm.intr.sadd.sat", 7, 5)), 12);
    assert_eq!(int(binary("llvm.intr.ssub.sat", min, 5)), min);
    assert_eq!(int(binary("llvm.intr.ssub.sat", max, -5)), max);
    assert_eq!(int(binary("llvm.intr.ssub.sat", 7, 5)), 2);
    // unsigned: -1 is 4294967295
    assert_eq!(int(binary("llvm.intr.uadd.sat", -1, 5)), -1);
    assert_eq!(int(binary("llvm.intr.uadd.sat", 7, 5)), 12);
    assert_eq!(int(binary("llvm.intr.usub.sat", 3, 5)), 0);
    assert_eq!(int(binary("llvm.intr.usub.sat", 9, 5)), 4);
    assert_eq!(int(binary("llvm.intr.ushl.sat", 3, 2)), 12);
    assert_eq!(int(binary("llvm.intr.ushl.sat", 0x4000_0000, 2)), -1);
    assert_eq!(int(binary("llvm.intr.ushl.sat", 1, 40)), -1);
    assert_eq!(int(binary("llvm.intr.ushl.sat", 0, 40)), 0);
    assert_eq!(int(binary("llvm.intr.sshl.sat", -3, 2)), -12);
    assert_eq!(int(binary("llvm.intr.sshl.sat", 0x4000_0000, 2)), max);
    assert_eq!(int(binary("llvm.intr.sshl.sat", -0x4000_0001, 2)), min);
}

/// The value of one part of the `{i32, i1}` an overflow-checking intrinsic gives.
fn overflow(name: &str, a: i64, b: i64, part: i64) -> i64 {
    let flag = part == 1;
    run(&format!(
        "func.func @run() -> i32 {{\n{}{}  %p = \"{name}\"(%a, %b) : (i32, i32) -> !llvm.struct<(i32, i1)>\n  %x = \"llvm.extractvalue\"(%p) <{{position = array<i64: {part}>}}> : (!llvm.struct<(i32, i1)>) -> {ty}\n  %r = \"llvm.zext\"(%x) : ({ty}) -> i32\n  func.return %r : i32\n}}",
        i32c("a", a),
        i32c("b", b),
        ty = if flag { "i1" } else { "i32" },
    ))
    .map(|v| v.int().unwrap() as i32 as i64)
    .unwrap()
}

#[test]
fn overflow_checking_intrinsics() {
    let max = i32::MAX as i64;
    let min = i32::MIN as i64;
    assert_eq!((overflow("llvm.intr.sadd.with.overflow", max, 1, 0), overflow("llvm.intr.sadd.with.overflow", max, 1, 1)), (min, 1));
    assert_eq!((overflow("llvm.intr.sadd.with.overflow", 2, 3, 0), overflow("llvm.intr.sadd.with.overflow", 2, 3, 1)), (5, 0));
    assert_eq!(overflow("llvm.intr.ssub.with.overflow", min, 1, 1), 1);
    assert_eq!(overflow("llvm.intr.ssub.with.overflow", 5, 3, 1), 0);
    assert_eq!((overflow("llvm.intr.uadd.with.overflow", -1, 2, 0), overflow("llvm.intr.uadd.with.overflow", -1, 2, 1)), (1, 1));
    assert_eq!(overflow("llvm.intr.usub.with.overflow", 1, 2, 1), 1);
    assert_eq!(overflow("llvm.intr.usub.with.overflow", 3, 2, 1), 0);
    assert_eq!((overflow("llvm.intr.umul.with.overflow", 0x10000, 0x10000, 0), overflow("llvm.intr.umul.with.overflow", 0x10000, 0x10000, 1)), (0, 1));
    assert_eq!(overflow("llvm.intr.umul.with.overflow", 1000, 1000, 1), 0);
    assert_eq!(overflow("llvm.intr.smul.with.overflow", 0x10000, 0x8000, 1), 1);
    assert_eq!(overflow("llvm.intr.smul.with.overflow", -0x10000, 0x8000, 1), 0);
    assert_eq!(overflow("llvm.intr.smul.with.overflow", -3, 4, 0), -12);
}

fn unary(name: &str, ty: &str, v: &str) -> Result<Value, String> {
    run(&format!(
        "func.func @run() -> {ty} {{\n  %a = \"llvm.mlir.constant\"() <{{value = {v} : {ty}}}> : () -> {ty}\n  %r = \"{name}\"(%a) : ({ty}) -> {ty}\n  func.return %r : {ty}\n}}"
    ))
}

#[test]
fn bit_reversal() {
    assert_eq!(unary("llvm.intr.bitreverse", "i8", "1").unwrap().int(), Ok(0x80));
    assert_eq!(int(unary("llvm.intr.bitreverse", "i32", "1")), i32::MIN as i64);
    assert_eq!(unary("llvm.intr.bitreverse", "i16", "0x00ff").unwrap().int(), Ok(0xff00));
    assert_eq!(int(unary("llvm.intr.bitreverse", "i32", "0x12345678")), 0x1e6a2c48);
}

#[test]
fn memmove_with_overlap() {
    let r = run("func.func @run() -> i32 {
  %n = \"llvm.mlir.constant\"() <{value = 8 : i64}> : () -> i64
  %one = \"llvm.mlir.constant\"() <{value = 1 : i64}> : () -> i64
  %three = \"llvm.mlir.constant\"() <{value = 3 : i64}> : () -> i64
  %a = \"llvm.alloca\"(%n) <{elem_type = i8}> : (i64) -> !llvm.ptr
  %x0 = \"llvm.mlir.constant\"() <{value = 10 : i8}> : () -> i8
  %x1 = \"llvm.mlir.constant\"() <{value = 20 : i8}> : () -> i8
  %x2 = \"llvm.mlir.constant\"() <{value = 30 : i8}> : () -> i8
  %p1 = \"llvm.getelementptr\"(%a, %one) <{elem_type = i8, rawConstantIndices = array<i32: -2147483648>}> : (!llvm.ptr, i64) -> !llvm.ptr
  %two = \"llvm.mlir.constant\"() <{value = 2 : i64}> : () -> i64
  %p2 = \"llvm.getelementptr\"(%a, %two) <{elem_type = i8, rawConstantIndices = array<i32: -2147483648>}> : (!llvm.ptr, i64) -> !llvm.ptr
  \"llvm.store\"(%x0, %a) : (i8, !llvm.ptr) -> ()
  \"llvm.store\"(%x1, %p1) : (i8, !llvm.ptr) -> ()
  \"llvm.store\"(%x2, %p2) : (i8, !llvm.ptr) -> ()
  \"llvm.intr.memmove\"(%p1, %a, %three) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  %three_p = \"llvm.getelementptr\"(%a, %three) <{elem_type = i8, rawConstantIndices = array<i32: -2147483648>}> : (!llvm.ptr, i64) -> !llvm.ptr
  %last = \"llvm.load\"(%three_p) : (!llvm.ptr) -> i8
  %mid = \"llvm.load\"(%p2) : (!llvm.ptr) -> i8
  %m = \"llvm.zext\"(%mid) : (i8) -> i32
  %l = \"llvm.zext\"(%last) : (i8) -> i32
  %s = \"llvm.add\"(%m, %l) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  func.return %s : i32
}");
    // [10 20 30] moved up by one: [10 10 20 30]: byte 2 is 20, byte 3 is 30
    assert_eq!(r.map(|v| v.int().unwrap()), Ok(50));
}

#[test]
fn float_intrinsics() {
    // sincos of 0 is (0, 1)
    let r = run("func.func @run() -> f32 {
  %x = \"llvm.mlir.constant\"() <{value = 0.0 : f32}> : () -> f32
  %p = \"llvm.intr.sincos\"(%x) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> !llvm.struct<(f32, f32)>
  %c = \"llvm.extractvalue\"(%p) <{position = array<i64: 1>}> : (!llvm.struct<(f32, f32)>) -> f32
  func.return %c : f32
}");
    assert_eq!(r, Ok(Value::Float(1.0)));
    // exp10(2) is 100
    let r = run("func.func @run() -> f64 {
  %x = \"llvm.mlir.constant\"() <{value = 2.0 : f64}> : () -> f64
  %r = \"llvm.intr.exp10\"(%x) <{fastmathFlags = #llvm.fastmath<none>}> : (f64) -> f64
  func.return %r : f64
}");
    assert_eq!(r, Ok(Value::Float(100.0)));
}

/// A float constant: a number, or `bits:N` for the float whose bits are the integer N (a subnormal has no short literal).
fn float_def(ty: &str, v: &str) -> String {
    match v.strip_prefix("bits:") {
        Some(n) => {
            let int = if ty == "f64" { "i64" } else { "i32" };
            format!("  %raw = \"llvm.mlir.constant\"() <{{value = {n} : {int}}}> : () -> {int}\n  %x = \"llvm.bitcast\"(%raw) : ({int}) -> {ty}\n")
        }
        None => format!("  %x = \"llvm.mlir.constant\"() <{{value = {v} : {ty}}}> : () -> {ty}\n"),
    }
}

fn frexp(ty: &str, v: &str, part: i64) -> Result<Value, String> {
    let (field, rty) = if part == 0 { (ty, ty) } else { ("i32", "i32") };
    run(&format!(
        "func.func @run() -> {rty} {{\n{def}  %p = \"llvm.intr.frexp\"(%x) : ({ty}) -> !llvm.struct<({ty}, i32)>\n  %r = \"llvm.extractvalue\"(%p) <{{position = array<i64: {part}>}}> : (!llvm.struct<({ty}, i32)>) -> {field}\n  func.return %r : {rty}\n}}",
        def = float_def(ty, v)
    ))
}

#[test]
fn frexp_splits_a_float() {
    // 8 = 0.5 * 2^4
    assert_eq!(frexp("f64", "8.0", 0), Ok(Value::Float(0.5)));
    assert_eq!(frexp("f64", "8.0", 1).map(|v| v.int().unwrap()), Ok(4));
    assert_eq!(frexp("f32", "-3.0", 0), Ok(Value::Float(-0.75)));
    assert_eq!(frexp("f32", "-3.0", 1).map(|v| v.int().unwrap()), Ok(2));
    assert_eq!(frexp("f64", "0.0", 1).map(|v| v.int().unwrap()), Ok(0));
    // a subnormal: 2^-1074 is 0.5 * 2^-1073
    assert_eq!(frexp("f64", "bits:1", 0), Ok(Value::Float(0.5)));
    assert_eq!(frexp("f64", "bits:1", 1).map(|v| v.int().unwrap() as i32), Ok(-1073));
}

fn fpclass(ty: &str, v: &str, classes: i64) -> i64 {
    run(&format!(
        "func.func @run() -> i1 {{\n{def}  %r = \"llvm.intr.is.fpclass\"(%x) <{{bit = {classes} : i32}}> : ({ty}) -> i1\n  func.return %r : i1\n}}",
        def = float_def(ty, v)
    ))
    .unwrap()
    .int()
    .unwrap()
}

#[test]
fn fp_class_tests() {
    // normal numbers: negative 0x8, positive 0x100
    assert_eq!(fpclass("f32", "1.5", 0x100), 1);
    assert_eq!(fpclass("f32", "1.5", 0x8), 0);
    assert_eq!(fpclass("f32", "-1.5", 0x8), 1);
    assert_eq!(fpclass("f64", "0.0", 0x40), 1);
    assert_eq!(fpclass("f64", "0.0", 0x100), 0);
    assert_eq!(fpclass("f64", "bits:1", 0x80), 1);
    assert_eq!(fpclass("f64", "1.0", 0x3ff & !0x100), 0);
}

#[test]
fn what_only_the_optimizer_reads() {
    let r = run("func.func @run() -> i32 {
  %n = \"llvm.mlir.constant\"() <{value = 1 : i64}> : () -> i64
  %a = \"llvm.alloca\"(%n) <{elem_type = i32}> : (i64) -> !llvm.ptr
  %v = \"llvm.mlir.constant\"() <{value = 5 : i32}> : () -> i32
  \"llvm.store\"(%v, %a) : (i32, !llvm.ptr) -> ()
  %save = \"llvm.intr.stacksave\"() : () -> !llvm.ptr
  \"llvm.intr.stackrestore\"(%save) : (!llvm.ptr) -> ()
  %p = \"llvm.intr.launder.invariant.group\"(%a) : (!llvm.ptr) -> !llvm.ptr
  %q = \"llvm.addrspacecast\"(%p) : (!llvm.ptr) -> !llvm.ptr
  %x = \"llvm.load\"(%q) : (!llvm.ptr) -> i32
  %e = \"llvm.intr.expect.with.probability\"(%x, %x) <{prob = 0.5 : f64}> : (i32, i32) -> i32
  func.return %e : i32
}");
    assert_eq!(r, Ok(Value::Int(5)));
}

#[test]
fn vector_forms() {
    // stepvector, extract and insert, interleave and deinterleave
    let r = run("func.func @run() -> i32 {
  %s = \"llvm.intr.stepvector\"() : () -> vector<4xi32>
  %hi = \"llvm.intr.vector.extract\"(%s) <{pos = 2 : i64}> : (vector<4xi32>) -> vector<2xi32>
  %i1 = \"llvm.mlir.constant\"() <{value = 1 : i32}> : () -> i32
  %x = \"llvm.extractelement\"(%hi, %i1) : (vector<2xi32>, i32) -> i32
  func.return %x : i32
}");
    assert_eq!(r, Ok(Value::Int(3)));
    let r = run("func.func @run() -> i32 {
  %a = \"llvm.intr.stepvector\"() : () -> vector<2xi32>
  %b = \"llvm.intr.stepvector\"() : () -> vector<2xi32>
  %v = \"llvm.intr.vector.interleave2\"(%a, %b) : (vector<2xi32>, vector<2xi32>) -> vector<4xi32>
  %i3 = \"llvm.mlir.constant\"() <{value = 3 : i32}> : () -> i32
  %x = \"llvm.extractelement\"(%v, %i3) : (vector<4xi32>, i32) -> i32
  func.return %x : i32
}");
    assert_eq!(r, Ok(Value::Int(1)));
    let lane = |i: i64| {
        run(&format!("func.func @run() -> i32 {{
  %base = \"llvm.mlir.constant\"() <{{value = 2 : i32}}> : () -> i32
  %n = \"llvm.mlir.constant\"() <{{value = 4 : i32}}> : () -> i32
  %m = \"llvm.intr.get.active.lane.mask\"(%base, %n) : (i32, i32) -> vector<4xi1>
  %i = \"llvm.mlir.constant\"() <{{value = {i} : i32}}> : () -> i32
  %x = \"llvm.extractelement\"(%m, %i) : (vector<4xi1>, i32) -> i1
  %w = \"llvm.zext\"(%x) : (i1) -> i32
  func.return %w : i32
}}"))
        .map(|v| v.int().unwrap())
    };
    // the lanes hold 2, 3, 4, 5: below 4 are the first two
    assert_eq!((lane(0), lane(1), lane(2), lane(3)), (Ok(1), Ok(1), Ok(0), Ok(0)));
}

#[test]
fn masked_memory() {
    let r = run("func.func @run() -> i32 {
  %n = \"llvm.mlir.constant\"() <{value = 4 : i64}> : () -> i64
  %a = \"llvm.alloca\"(%n) <{elem_type = i32}> : (i64) -> !llvm.ptr
  %v = \"llvm.intr.stepvector\"() : () -> vector<4xi32>
  %m = \"llvm.mlir.constant\"() <{value = dense<[true, false, true, false]> : vector<4xi1>}> : () -> vector<4xi1>
  %z = \"llvm.mlir.constant\"() <{value = dense<-1> : vector<4xi32>}> : () -> vector<4xi32>
  \"llvm.intr.masked.store\"(%z, %a, %m) <{alignment = 4 : i32}> : (vector<4xi32>, !llvm.ptr, vector<4xi1>) -> ()
  \"llvm.intr.masked.store\"(%v, %a, %m) <{alignment = 4 : i32}> : (vector<4xi32>, !llvm.ptr, vector<4xi1>) -> ()
  %pass = \"llvm.mlir.constant\"() <{value = dense<100> : vector<4xi32>}> : () -> vector<4xi32>
  %l = \"llvm.intr.masked.load\"(%a, %m, %pass) <{alignment = 4 : i32}> : (!llvm.ptr, vector<4xi1>, vector<4xi32>) -> vector<4xi32>
  %i0 = \"llvm.mlir.constant\"() <{value = 0 : i32}> : () -> i32
  %i1 = \"llvm.mlir.constant\"() <{value = 1 : i32}> : () -> i32
  %i2 = \"llvm.mlir.constant\"() <{value = 2 : i32}> : () -> i32
  %x0 = \"llvm.extractelement\"(%l, %i0) : (vector<4xi32>, i32) -> i32
  %x1 = \"llvm.extractelement\"(%l, %i1) : (vector<4xi32>, i32) -> i32
  %x2 = \"llvm.extractelement\"(%l, %i2) : (vector<4xi32>, i32) -> i32
  %s1 = \"llvm.add\"(%x0, %x1) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  %s2 = \"llvm.add\"(%s1, %x2) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
  func.return %s2 : i32
}");
    // lane 0 is 0, lane 1 is the pass-through 100, lane 2 is 2
    assert_eq!(r, Ok(Value::Int(102)));
}

#[test]
fn vector_predicated_ops() {
    let r = run("func.func @run() -> i32 {
  %a = \"llvm.intr.stepvector\"() : () -> vector<4xi32>
  %m = \"llvm.mlir.constant\"() <{value = dense<true> : vector<4xi1>}> : () -> vector<4xi1>
  %evl = \"llvm.mlir.constant\"() <{value = 3 : i32}> : () -> i32
  %start = \"llvm.mlir.constant\"() <{value = 10 : i32}> : () -> i32
  %r = \"llvm.intr.vp.reduce.add\"(%start, %a, %m, %evl) : (i32, vector<4xi32>, vector<4xi1>, i32) -> i32
  func.return %r : i32
}");
    // only the first three lanes count: 10 + 0 + 1 + 2
    assert_eq!(r, Ok(Value::Int(13)));
    let r = run("func.func @run() -> i32 {
  %a = \"llvm.intr.stepvector\"() : () -> vector<4xi32>
  %zero = \"llvm.mlir.constant\"() <{value = dense<[1, 1, 0, 0]> : vector<4xi32>}> : () -> vector<4xi32>
  %m = \"llvm.mlir.constant\"() <{value = dense<true> : vector<4xi1>}> : () -> vector<4xi1>
  %evl = \"llvm.mlir.constant\"() <{value = 2 : i32}> : () -> i32
  %q = \"llvm.intr.vp.sdiv\"(%a, %zero, %m, %evl) : (vector<4xi32>, vector<4xi32>, vector<4xi1>, i32) -> vector<4xi32>
  %one = \"llvm.mlir.constant\"() <{value = dense<1> : vector<4xi32>}> : () -> vector<4xi32>
  %s = \"llvm.intr.vp.add\"(%a, %one, %m, %evl) : (vector<4xi32>, vector<4xi32>, vector<4xi1>, i32) -> vector<4xi32>
  %i1 = \"llvm.mlir.constant\"() <{value = 1 : i32}> : () -> i32
  %x = \"llvm.extractelement\"(%s, %i1) : (vector<4xi32>, i32) -> i32
  func.return %x : i32
}");
    // lanes 2 and 3 are off and their divisor is zero: they divide by one instead, and nothing traps
    assert_eq!(r, Ok(Value::Int(2)));
}

#[test]
fn matrix_intrinsics() {
    // [1 3; 2 4] (column-major 1 2 3 4) times the identity is itself
    let r = run("func.func @run() -> i32 {
  %a = \"llvm.mlir.constant\"() <{value = dense<[1, 2, 3, 4]> : vector<4xi32>}> : () -> vector<4xi32>
  %id = \"llvm.mlir.constant\"() <{value = dense<[1, 0, 0, 1]> : vector<4xi32>}> : () -> vector<4xi32>
  %p = \"llvm.intr.matrix.multiply\"(%a, %id) <{lhs_rows = 2 : i32, lhs_columns = 2 : i32, rhs_columns = 2 : i32}> : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
  %t = \"llvm.intr.matrix.transpose\"(%p) <{rows = 2 : i32, columns = 2 : i32}> : (vector<4xi32>) -> vector<4xi32>
  %i1 = \"llvm.mlir.constant\"() <{value = 1 : i32}> : () -> i32
  %x = \"llvm.extractelement\"(%t, %i1) : (vector<4xi32>, i32) -> i32
  func.return %x : i32
}");
    // transposed: [1 2; 3 4] in column-major is 1 3 2 4: lane 1 is 3
    assert_eq!(r, Ok(Value::Int(3)));
}

#[test]
fn constrained_conversions() {
    let r = run("func.func @run() -> f64 {
  %x = \"llvm.mlir.constant\"() <{value = 2.5 : f32}> : () -> f32
  %r = \"llvm.intr.experimental.constrained.fpext\"(%x) <{fpExceptionBehavior = #llvm.fp_exception_behavior<ignore>}> : (f32) -> f64
  func.return %r : f64
}");
    assert_eq!(r, Ok(Value::Float(2.5)));
}

#[test]
fn packed_mask_bitcast_round_trip() {
    let r = run("func.func @run() -> i64 {
  %bits = arith.constant 42405 : i16
  %m = llvm.bitcast %bits : i16 to vector<16xi1>
  %back = llvm.bitcast %m : vector<16xi1> to i16
  %ext = arith.extui %back : i16 to i64
  func.return %ext : i64
}");
    assert_eq!(r, Ok(Value::Int(42405)));
}
