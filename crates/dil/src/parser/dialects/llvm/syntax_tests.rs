use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

/// The arithmetic and intrinsic ops in the custom syntax of `syntax.rs`.
const CUSTOM: &str = "func.func @run() -> i32 {
  %max = arith.constant 2147483647 : i32
  %five = arith.constant 5 : i32
  %two = arith.constant 2 : i32
  %a = llvm.add %five, %two : i32
  %b = llvm.mul %a, %two : i32
  %c = llvm.intr.sadd.sat %max, %five : i32
  %d = llvm.intr.usub.sat %two, %five : i32
  %e = llvm.intr.bitreverse %five : i32
  %p = llvm.intr.sadd.with.overflow %max, %five : i32
  %w = llvm.extractvalue %p[0] : !llvm.struct<(i32, i1)>
  %f = llvm.extractvalue %p[1] : !llvm.struct<(i32, i1)>
  %o = llvm.zext %f : i1 to i32
  %x = llvm.xor %a, %b : i32
  %s1 = llvm.sub %c, %w : i32
  %s2 = llvm.add %s1, %d : i32
  %s3 = llvm.add %s2, %o : i32
  %s4 = llvm.add %s3, %e : i32
  %s5 = llvm.add %s4, %x : i32
  func.return %s5 : i32
}";

#[test]
fn the_custom_syntax_runs() {
    // c = max, w = max + 5 wrapped = min + 4, d = 0, o = 1, e = 5 reversed = 0xa0000000, x = 7 ^ 14 = 9
    let c = i32::MAX;
    let w = i32::MAX.wrapping_add(5);
    let e = 5u32.reverse_bits() as i32;
    let want = c.wrapping_sub(w).wrapping_add(0).wrapping_add(1).wrapping_add(e).wrapping_add(7 ^ 14);
    assert_eq!(run(CUSTOM).map(|v| v.int().unwrap() as i32), Ok(want));
}

#[test]
fn the_custom_syntax_is_the_generic_form() {
    // a program in the generic form gives the same result
    let generic = "func.func @run() -> i32 {
  %a = \"llvm.mlir.constant\"() <{value = 2147483647 : i32}> : () -> i32
  %b = \"llvm.mlir.constant\"() <{value = 5 : i32}> : () -> i32
  %c = \"llvm.intr.sadd.sat\"(%a, %b) : (i32, i32) -> i32
  func.return %c : i32
}";
    let custom = "func.func @run() -> i32 {
  %a = arith.constant 2147483647 : i32
  %b = arith.constant 5 : i32
  %c = llvm.intr.sadd.sat %a, %b : i32
  func.return %c : i32
}";
    assert_eq!(run(generic), run(custom));
}

#[test]
fn the_ops_print_in_the_custom_syntax() {
    let text = crate::testing::convert::round_trip(CUSTOM);
    for part in [
        "llvm.add %five, %two : i32",
        "llvm.mul %a, %two : i32",
        "llvm.intr.sadd.sat %max, %five : i32",
        "llvm.intr.usub.sat %two, %five : i32",
        "llvm.intr.bitreverse %five : i32",
        "llvm.intr.sadd.with.overflow %max, %five : i32",
        "llvm.xor %a, %b : i32",
        "llvm.zext %f : i1 to i32",
    ] {
        assert!(text.contains(part), "{part}\n{text}");
    }
}

#[test]
fn a_mismatch_of_types_is_an_error() {
    let r = run("func.func @run() -> i32 {
  %a = arith.constant 1 : i32
  %b = arith.constant 2 : i64
  %c = llvm.add %a, %b : i32
  func.return %c : i32
}");
    assert!(r.is_err(), "{r:?}");
}
