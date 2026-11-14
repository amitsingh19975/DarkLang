use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn index_arithmetic_runs() {
    let r = run("func.func @run() -> index {
  %a = index.constant 20
  %b = index.constant 6
  %s = index.add %a, %b
  %m = index.mul %s, %b
  %d = index.floordivs %m, %a
  %w = index.sizeof
  %x = index.add %d, %w
  func.return %x : index
}");
    assert_eq!(r, Ok(Value::Int(7 + 64)));
}

#[test]
fn compares_and_casts_run() {
    let r = run("func.func @run() -> i64 {
  %a = index.constant 5
  %b = index.constant 9
  %lt = index.cmp slt(%a, %b)
  %t = index.bool.constant true
  %both = arith.andi %lt, %t : i1
  %n = index.castu %a : index to i64
  %z = arith.constant 0 : i64
  %r = arith.select %both, %n, %z : i64
  func.return %r : i64
}");
    assert_eq!(r, Ok(Value::Int(5)));
}

#[test]
fn dlti_attributes_keep_their_entries() {
    use crate::testing::convert::round_trip;
    for src in [
        "\"d.op\"() {k = #dlti.dl_spec<\"dlti.endianness\" = \"little\", i64 = dense<64> : vector<2xi64>>} : () -> ()",
        "\"d.op\"() {k = #dlti.map<\"a\" = 1 : i32>} : () -> ()",
    ] {
        let text = round_trip(src);
        assert!(text.contains("dlti"), "{text}");
    }
}
