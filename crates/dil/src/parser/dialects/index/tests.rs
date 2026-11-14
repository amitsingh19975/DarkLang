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
fn probe_dlti() {
    use crate::testing::convert::run;
    for src in [
        "module attributes {dlti.dl_spec = #dlti.dl_spec<\"dlti.endianness\" = \"little\", i64 = dense<64> : vector<2xi64>>} { }",
        "module attributes {dlti.map = #dlti.map<\"a\" = 1 : i32>} { }",
        "\"d.op\"() {k = #dlti.dl_entry<\"x\", 1>} : () -> ()",
    ] {
        let c = run(src);
        eprintln!("{src}\n -> {} {}", c.has_error, c.diagnostics.lines().next().unwrap_or(""));
    }
}
