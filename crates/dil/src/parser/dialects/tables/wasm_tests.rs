use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn numeric_instructions() {
    let r = run("func.func @run() -> i32 {
  %a = \"wasmssa.const\"() <{value = 7 : i32}> : () -> i32
  %b = \"wasmssa.const\"() <{value = 5 : i32}> : () -> i32
  %s = \"wasmssa.add\"(%a, %b) : (i32, i32) -> i32
  %lt = \"wasmssa.lt_si\"(%b, %a) : (i32, i32) -> i32
  %r = \"wasmssa.select\"(%s, %b, %lt) : (i32, i32, i32) -> i32
  func.return %r : i32
}");
    // 5 < 7 is 1, so the first value, 12
    assert_eq!(r, Ok(Value::Int(12)));
    let r = run("func.func @run() -> f64 {
  %a = \"wasmssa.const\"() <{value = 2.25 : f64}> : () -> f64
  %r = \"wasmssa.sqrt\"(%a) : (f64) -> f64
  func.return %r : f64
}");
    assert_eq!(r, Ok(Value::Float(1.5)));
}

fn i32v(x: i64) -> Result<Value, String> {
    Ok(Value::Int(x & 0xFFFF_FFFF))
}

fn func(body: &str) -> Result<Value, String> {
    run(&format!("wasmssa.func @run() -> i32 {{\n{body}\n}}"))
}

#[test]
fn custom_syntax_numeric_ops() {
    let r = func(" %a = wasmssa.const 7 : i32\n %b = wasmssa.const 5 : i32\n %s = wasmssa.add %a %b : i32\n %lt = wasmssa.lt_si %b %a : i32 -> i32\n %r = wasmssa.select %lt, %s, %b : i32\n wasmssa.return %r : i32");
    assert_eq!(r, i32v(12));
    let r = run("wasmssa.func @run() -> f64 {\n %a = wasmssa.const 2.25 : f64\n %r = wasmssa.sqrt %a : f64\n wasmssa.return %r : f64\n}");
    assert_eq!(r, Ok(Value::Float(1.5)));
    let r = func(" %a = wasmssa.const 3 : i32\n %f = wasmssa.convert_s %a : i32 to f64\n %t = wasmssa.trunc_si %f : f64 to i32\n %w = wasmssa.extend_i32_u %t to i64\n %x = wasmssa.wrap %w : i64 to i32\n %z = wasmssa.eqz %x : i32 -> i32\n %r = wasmssa.add %x %z : i32\n wasmssa.return %r : i32");
    assert_eq!(r, i32v(3));
}

#[test]
fn bit_counting_rotating_shifting_and_saturating() {
    let one = |op: &str, x: i64| func(&format!(" %a = wasmssa.const {x} : i32\n %r = wasmssa.{op} %a : i32\n wasmssa.return %r : i32"));
    assert_eq!(one("clz", 1), i32v(31));
    assert_eq!(one("ctz", 8), i32v(3));
    assert_eq!(one("popcnt", 0b1011), i32v(3));
    let two = |op: &str, x: i64, n: i64| func(&format!(" %a = wasmssa.const {x} : i32\n %n = wasmssa.const {n} : i32\n %r = wasmssa.{op} %a by %n bits : i32\n wasmssa.return %r : i32"));
    assert_eq!(two("rotl", 0x8000_0001, 1), i32v(3));
    assert_eq!(two("rotr", 3, 1), i32v(0x8000_0001));
    assert_eq!(two("rotl", 5, 0), i32v(5));
    // the shift amount is taken modulo the width
    assert_eq!(two("shl", 1, 33), i32v(2));
    assert_eq!(two("shr_u", 4, 34), i32v(1));
    assert_eq!(two("shr_s", -8, 1), i32v(-4));
    let ext = func(" %a = wasmssa.const 254 : i32\n %r = wasmssa.extend 8 low bits from %a : i32\n wasmssa.return %r : i32");
    assert_eq!(ext, i32v(-2));
    let sat = |op: &str, x: &str| func(&format!(" %a = wasmssa.const {x} : f32\n %r = wasmssa.{op} %a : f32 to i32\n wasmssa.return %r : i32"));
    assert_eq!(sat("trunc_sat_si", "3.9"), i32v(3));
    assert_eq!(sat("trunc_sat_si", "-3.9"), i32v(-3));
    assert_eq!(sat("trunc_sat_si", "3000000000.0"), i32v(i64::from(i32::MAX)));
    assert_eq!(sat("trunc_sat_si", "-3000000000.0"), i32v(i64::from(i32::MIN)));
    assert_eq!(sat("trunc_sat_ui", "-5.0"), i32v(0));
    assert_eq!(sat("trunc_sat_ui", "3000000000.0"), i32v(3_000_000_000));
    assert_eq!(sat("trunc_sat_ui", "9000000000.0"), i32v(-1));
}

#[test]
fn locals_are_cells() {
    let r = run("wasmssa.func @run() -> i32 {
  %x = wasmssa.local of type i32
  %y = wasmssa.local of type i32
  %a = wasmssa.local_get %x : ref to i32
  %c = wasmssa.const 40 : i32
  wasmssa.local_set %x : ref to i32 to %c : i32
  %d = wasmssa.const 2 : i32
  %t = wasmssa.local_tee %y : ref to i32 to %d : i32
  %p = wasmssa.local_get %x : ref to i32
  %q = wasmssa.local_get %y : ref to i32
  %s = wasmssa.add %p %q : i32
  %u = wasmssa.add %s %a : i32
  %v = wasmssa.add %u %t : i32
  wasmssa.return %v : i32
}");
    // the first read is of the zero the local starts with: 40 + 2 + 0 + 2
    assert_eq!(r, i32v(44));
}

#[test]
fn parameters_are_locals_and_calls_pass_values() {
    let r = run("wasmssa.func @twice(%a: !wasmssa<local ref to i32>) -> i32 {
  %x = wasmssa.local_get %a : ref to i32
  %y = wasmssa.add %x %x : i32
  wasmssa.local_set %a : ref to i32 to %y : i32
  %z = wasmssa.local_get %a : ref to i32
  wasmssa.return %z : i32
}
wasmssa.func @run() -> i32 {
  %c = wasmssa.const 21 : i32
  %r = wasmssa.call @twice(%c) : (i32) -> i32
  wasmssa.return %r : i32
}");
    assert_eq!(r, i32v(42));
}

#[test]
fn blocks_if_and_branches() {
    // a block whose body returns 5 to the block that follows
    let r = func(" wasmssa.block : {
  %c = wasmssa.const 5 : i32
  wasmssa.block_return %c : i32
 } > ^next
^next(%r: i32):
 wasmssa.return %r : i32");
    assert_eq!(r, i32v(5));
    let branch = |cond: i64| func(&format!(" %c = wasmssa.const {cond} : i32\n wasmssa.if %c : {{
  %a = wasmssa.const 10 : i32
  wasmssa.block_return %a : i32
 }} else {{
  %b = wasmssa.const 20 : i32
  wasmssa.block_return %b : i32
 }} > ^next
^next(%r: i32):
 wasmssa.return %r : i32"));
    assert_eq!(branch(1), i32v(10));
    assert_eq!(branch(0), i32v(20));
    // a branch out of a block, to level 0: skips the rest of the body
    let r = func(" wasmssa.block : {
  %t = wasmssa.const 1 : i32
  %v = wasmssa.const 7 : i32
  wasmssa.branch_if %t to level 0 with args(%v : i32) else ^rest
 ^rest:
  %w = wasmssa.const 9 : i32
  wasmssa.block_return %w : i32
 } > ^next
^next(%r: i32):
 wasmssa.return %r : i32");
    assert_eq!(r, i32v(7));
}

#[test]
fn a_loop_counts_to_ten() {
    // the loop takes the counter and the sum as inputs; `branch_if … to level 0` goes round again with the next ones
    let r = func(" %zero = wasmssa.const 0 : i32
 %one = wasmssa.const 1 : i32
 %ten = wasmssa.const 10 : i32
 wasmssa.loop(%zero, %zero) : i32, i32 : {
 ^entry(%i: i32, %s: i32):
  %s2 = wasmssa.add %s %i : i32
  %i2 = wasmssa.add %i %one : i32
  %more = wasmssa.lt_si %i2 %ten : i32 -> i32
  wasmssa.branch_if %more to level 0 with args(%i2, %s2 : i32, i32) else ^done
 ^done:
  wasmssa.block_return %s2 : i32
 } > ^next
^next(%r: i32):
 wasmssa.return %r : i32");
    // 0 + 1 + ... + 9
    assert_eq!(r, i32v(45));
}

#[test]
fn globals_are_read_and_written() {
    let r = run("wasmssa.global @g i32 mutable : {
  %k = wasmssa.const 40 : i32
  wasmssa.return %k : i32
}
wasmssa.func @run() -> i32 {
  %a = wasmssa.global_get @g : i32
  %two = wasmssa.const 2 : i32
  %b = wasmssa.add %a %two : i32
  wasmssa.global_set @g to %b : i32
  %c = wasmssa.global_get @g : i32
  wasmssa.return %c : i32
}");
    assert_eq!(r, i32v(42));
}

#[test]
fn an_imported_function_is_declared() {
    let r = run("wasmssa.import_func \"ext\" from \"env\" as @ext : (i32) -> i32
wasmssa.func @run() -> i32 {
  %a = wasmssa.const 1 : i32
  wasmssa.return %a : i32
}");
    assert_eq!(r, i32v(1));
}
