use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

/// A solver with `decls` and `body` (declarations, assertions), whose check gives 1 for sat, 0 for unknown, -1 for unsat.
fn check(decls: &str, body: &str) -> i64 {
    let src = format!(
        "func.func @run() -> i32 {{
  %r = smt.solver () : () -> i32 {{
{decls}
{body}
    %chk = smt.check sat {{
      %c1 = arith.constant 1 : i32
      smt.yield %c1 : i32
    }} unknown {{
      %c0 = arith.constant 0 : i32
      smt.yield %c0 : i32
    }} unsat {{
      %cm = arith.constant -1 : i32
      smt.yield %cm : i32
    }} -> i32
    smt.yield %chk : i32
  }}
  func.return %r : i32
}}"
    );
    run(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).int().unwrap() as i32 as i64
}

const BV8: &str = "!smt.bv<8>";

fn c8(name: &str, v: u32) -> String {
    format!("    %{name} = smt.bv.constant #smt.bv<{v}> : {BV8}\n")
}

#[test]
fn booleans() {
    assert_eq!(check("%x = smt.declare_fun \"x\" : !smt.bool", "smt.assert %x"), 1);
    assert_eq!(check("%x = smt.declare_fun : !smt.bool\n %n = smt.not %x", "smt.assert %x\n smt.assert %n"), -1);
    assert_eq!(
        check(
            "%x = smt.declare_fun : !smt.bool\n %y = smt.declare_fun : !smt.bool\n %i = smt.implies %x, %y\n %nx = smt.not %y",
            "smt.assert %i\n smt.assert %x\n smt.assert %nx"
        ),
        -1
    );
    // xor / and / or / eq / distinct / ite
    assert_eq!(
        check(
            "%t = smt.constant true\n %f = smt.constant false\n %a = smt.xor %t, %f\n %b = smt.and %t, %a, %t\n %c = smt.or %f, %f\n %d = smt.eq %a, %b : !smt.bool\n %e = smt.distinct %t, %f : !smt.bool\n %i = smt.ite %c, %f, %e : !smt.bool",
            "smt.assert %d\n smt.assert %i"
        ),
        1
    );
    assert_eq!(check("%t = smt.constant true\n %f = smt.constant false\n %d = smt.distinct %t, %t : !smt.bool", "smt.assert %d"), -1);
}

#[test]
fn bit_vectors() {
    // x + 1 = 0 forces x = 255
    let decls = format!("%x = smt.declare_fun \"x\" : {BV8}\n{}{}%s = smt.bv.add %x, %one : {BV8}\n %e = smt.eq %s, %zero : {BV8}", c8("one", 1), c8("zero", 0));
    assert_eq!(check(&decls, "smt.assert %e"), 1);
    let m = format!("{}%ne = smt.eq %x, %c254 : {BV8}", c8("c254", 254));
    assert_eq!(check(&format!("{decls}\n{m}"), "smt.assert %e\n smt.assert %ne"), -1);
    // ult / slt on the same pair differ
    let d = format!(
        "{}{}%u = smt.bv.cmp ult %a, %b : {BV8}\n %s = smt.bv.cmp slt %a, %b : {BV8}\n %nu = smt.not %s",
        c8("a", 200),
        c8("b", 100)
    );
    assert_eq!(check(&d, "smt.assert %nu\n smt.assert %u"), -1);
    assert_eq!(check(&d, "smt.assert %s\n smt.assert %nu"), -1);
    assert_eq!(check(&d, "smt.assert %s"), 1);
}

#[test]
fn bit_vector_operations() {
    // concat, extract, repeat, shifts, multiplication, division
    let d = format!(
        "%a = smt.bv.constant #smt.bv<10> : !smt.bv<4>
 %b = smt.bv.constant #smt.bv<5> : !smt.bv<4>
 %cat = smt.bv.concat %a, %b : !smt.bv<4>, !smt.bv<4>
 %want = smt.bv.constant #smt.bv<165> : {BV8}
 %e1 = smt.eq %cat, %want : {BV8}
 %hi = smt.bv.extract %cat from 4 : ({BV8}) -> !smt.bv<4>
 %e2 = smt.eq %hi, %a : !smt.bv<4>
 %rep = smt.bv.repeat 2 times %b : !smt.bv<4>
 %e3 = smt.eq %rep, %want : {BV8}
 {}{}%shl = smt.bv.shl %k3, %k2 : {BV8}
 %c12 = smt.bv.constant #smt.bv<12> : {BV8}
 %e4 = smt.eq %shl, %c12 : {BV8}
 %mul = smt.bv.mul %c12, %k3 : {BV8}
 %c36 = smt.bv.constant #smt.bv<36> : {BV8}
 %e5 = smt.eq %mul, %c36 : {BV8}
 %div = smt.bv.udiv %c36, %c12 : {BV8}
 %e6 = smt.eq %div, %k3 : {BV8}",
        c8("k3", 3),
        c8("k2", 2)
    );
    assert_eq!(check(&d, "smt.assert %e1\n smt.assert %e2\n smt.assert %e4\n smt.assert %e5\n smt.assert %e6"), 1);
    // the repeat of 5 (0101) twice is 0x55 = 85, not 165
    assert_eq!(check(&d, "smt.assert %e3"), -1);
}

#[test]
fn signed_operations() {
    let d = format!(
        "{}{}{}{}{}{}%q = smt.bv.sdiv %m7, %k2 : {BV8}
 %r = smt.bv.srem %m7, %k2 : {BV8}
 %m = smt.bv.smod %m7, %k2 : {BV8}
 %sh = smt.bv.ashr %m7, %k1 : {BV8}
 %e1 = smt.eq %q, %m3 : {BV8}
 %e2 = smt.eq %r, %m1 : {BV8}
 %e3 = smt.eq %m, %k1 : {BV8}
 %e4 = smt.eq %sh, %m4 : {BV8}",
        c8("m7", 249),
        c8("k2", 2),
        c8("k1", 1),
        c8("m3", 253),
        c8("m1", 255),
        c8("m4", 252)
    );
    assert_eq!(check(&d, "smt.assert %e1\n smt.assert %e2\n smt.assert %e3\n smt.assert %e4"), 1);
}

#[test]
fn integers_with_bounds_are_decided() {
    let d = "%x = smt.declare_fun \"x\" : !smt.int
 %zero = smt.int.constant 0
 %ten = smt.int.constant 10
 %c49 = smt.int.constant 49
 %ge = smt.int.cmp ge %x, %zero
 %lt = smt.int.cmp lt %x, %ten
 %sq = smt.int.mul %x, %x
 %e = smt.eq %sq, %c49 : !smt.int";
    assert_eq!(check(d, "smt.assert %ge\n smt.assert %lt\n smt.assert %e"), 1);
    let d2 = format!("{d}\n %c50 = smt.int.constant 50\n %e50 = smt.eq %sq, %c50 : !smt.int");
    assert_eq!(check(&d2, "smt.assert %ge\n smt.assert %lt\n smt.assert %e50"), -1);
    // x mod 3 = 2, x div 3 = 4 : x = 14
    let d3 = "%x = smt.declare_fun : !smt.int
 %three = smt.int.constant 3
 %two = smt.int.constant 2
 %four = smt.int.constant 4
 %m = smt.int.mod %x, %three
 %q = smt.int.div %x, %three
 %e1 = smt.eq %m, %two : !smt.int
 %e2 = smt.eq %q, %four : !smt.int";
    assert_eq!(check(d3, "smt.assert %e1\n smt.assert %e2"), 1);
    // with x pinned elsewhere the two clash
    let d4 = format!("{d3}\n %c15 = smt.int.constant 15\n %p = smt.eq %x, %c15 : !smt.int");
    assert_eq!(check(&d4, "smt.assert %e1\n smt.assert %e2\n smt.assert %p"), -1);
}

#[test]
fn unbounded_integers_are_sat_or_unknown() {
    let d = "%x = smt.declare_fun : !smt.int
 %five = smt.int.constant 5
 %three = smt.int.constant 3
 %one = smt.int.constant 1
 %gt = smt.int.cmp gt %x, %five
 %lt = smt.int.cmp lt %x, %three
 %p = smt.int.add %x, %one
 %same = smt.eq %p, %x : !smt.int";
    assert_eq!(check(d, "smt.assert %gt"), 1);
    // the bounds clash
    assert_eq!(check(d, "smt.assert %gt\n smt.assert %lt"), -1);
    // x + 1 = x is unsat over the integers, but no bound says so: the answer is `unknown`
    assert_eq!(check(d, "smt.assert %same"), 0);
}

#[test]
fn division_by_a_variable_is_unknown() {
    let d = "%x = smt.declare_fun : !smt.int
 %y = smt.declare_fun : !smt.int
 %d = smt.int.div %x, %y
 %e = smt.eq %d, %x : !smt.int";
    assert_eq!(check(d, "smt.assert %e"), 0);
}

#[test]
fn conversions_between_bit_vectors_and_integers() {
    let d = format!(
        "{}%i = smt.bv2int %m1 : {BV8}
 %si = smt.bv2int %m1 signed : {BV8}
 %c255 = smt.int.constant 255
 %cm1 = smt.int.constant -1
 %e1 = smt.eq %i, %c255 : !smt.int
 %e2 = smt.eq %si, %cm1 : !smt.int
 %back = smt.int2bv %cm1 : {BV8}
 %e3 = smt.eq %back, %m1 : {BV8}",
        c8("m1", 255)
    );
    assert_eq!(check(&d, "smt.assert %e1\n smt.assert %e2\n smt.assert %e3"), 1);
    let bad = format!("{d}\n %ne = smt.not %e2");
    assert_eq!(check(&bad, "smt.assert %ne"), -1);
}

#[test]
fn uninterpreted_functions() {
    let d = "%f = smt.declare_fun \"f\" : !smt.func<(!smt.bv<3>) !smt.bool>
 %x = smt.declare_fun : !smt.bv<3>
 %y = smt.declare_fun : !smt.bv<3>
 %fx = smt.apply_func %f(%x) : !smt.func<(!smt.bv<3>) !smt.bool>
 %fy = smt.apply_func %f(%y) : !smt.func<(!smt.bv<3>) !smt.bool>
 %xy = smt.eq %x, %y : !smt.bv<3>
 %diff = smt.xor %fx, %fy";
    assert_eq!(check(d, "smt.assert %diff"), 1);
    assert_eq!(check(d, "smt.assert %diff\n smt.assert %xy"), -1);
}

#[test]
fn arrays() {
    let d = "%a = smt.declare_fun : !smt.array<[!smt.bv<2> -> !smt.bv<4>]>
 %i = smt.declare_fun : !smt.bv<2>
 %j = smt.declare_fun : !smt.bv<2>
 %v = smt.bv.constant #smt.bv<9> : !smt.bv<4>
 %b = smt.array.store %a[%i], %v : !smt.array<[!smt.bv<2> -> !smt.bv<4>]>
 %r = smt.array.select %b[%i] : !smt.array<[!smt.bv<2> -> !smt.bv<4>]>
 %bad = smt.distinct %r, %v : !smt.bv<4>
 %rj = smt.array.select %b[%j] : !smt.array<[!smt.bv<2> -> !smt.bv<4>]>
 %aj = smt.array.select %a[%j] : !smt.array<[!smt.bv<2> -> !smt.bv<4>]>
 %ne = smt.distinct %rj, %aj : !smt.bv<4>
 %ij = smt.distinct %i, %j : !smt.bv<2>
 %ieq = smt.eq %i, %j : !smt.bv<2>";
    assert_eq!(check(d, "smt.assert %bad"), -1);
    // a read elsewhere is what was there; at the same index it can differ
    assert_eq!(check(d, "smt.assert %ne\n smt.assert %ij"), -1);
    assert_eq!(check(d, "smt.assert %ne\n smt.assert %ieq"), 1);
    // a broadcast reads the same everywhere
    let d2 = "%v = smt.bv.constant #smt.bv<3> : !smt.bv<4>
 %c = smt.array.broadcast %v : !smt.array<[!smt.bv<2> -> !smt.bv<4>]>
 %i = smt.declare_fun : !smt.bv<2>
 %r = smt.array.select %c[%i] : !smt.array<[!smt.bv<2> -> !smt.bv<4>]>
 %ne = smt.distinct %r, %v : !smt.bv<4>";
    assert_eq!(check(d2, "smt.assert %ne"), -1);
}

#[test]
fn quantifiers_over_small_domains() {
    let d = "%all = smt.forall {
    ^bb0(%x: !smt.bv<3>):
      %z = smt.bv.constant #smt.bv<0> : !smt.bv<3>
      %ge = smt.bv.cmp uge %x, %z : !smt.bv<3>
      smt.yield %ge : !smt.bool
    }
 %some = smt.exists {
    ^bb0(%x: !smt.bv<3>):
      %k = smt.bv.constant #smt.bv<7> : !smt.bv<3>
      %e = smt.eq %x, %k : !smt.bv<3>
      smt.yield %e : !smt.bool
    }
 %none = smt.forall {
    ^bb0(%x: !smt.bv<3>):
      %k = smt.bv.constant #smt.bv<7> : !smt.bv<3>
      %e = smt.eq %x, %k : !smt.bv<3>
      smt.yield %e : !smt.bool
    }";
    assert_eq!(check(d, "smt.assert %all\n smt.assert %some"), 1);
    assert_eq!(check(d, "smt.assert %none"), -1);
}

#[test]
fn a_quantifier_over_integers_is_unknown() {
    let d = "%all = smt.forall {
    ^bb0(%x: !smt.int):
      %z = smt.int.constant 0
      %ge = smt.int.cmp ge %x, %z
      smt.yield %ge : !smt.bool
    }";
    assert_eq!(check(d, "smt.assert %all"), 0);
}

#[test]
fn push_pop_and_reset() {
    let d = "%x = smt.declare_fun : !smt.bool\n %n = smt.not %x";
    // inside the pushed level the clash is unsat, after the pop it is sat again, after a reset nothing is asserted
    let src = format!(
        "func.func @run() -> i32 {{
  %r = smt.solver () : () -> i32 {{
{d}
    smt.assert %x
    smt.push 1
    smt.assert %n
    %a = smt.check sat {{ %c = arith.constant 1 : i32
 smt.yield %c : i32 }} unknown {{ %c = arith.constant 0 : i32
 smt.yield %c : i32 }} unsat {{ %c = arith.constant 2 : i32
 smt.yield %c : i32 }} -> i32
    smt.pop 1
    %b = smt.check sat {{ %c = arith.constant 10 : i32
 smt.yield %c : i32 }} unknown {{ %c = arith.constant 0 : i32
 smt.yield %c : i32 }} unsat {{ %c = arith.constant 20 : i32
 smt.yield %c : i32 }} -> i32
    smt.assert %n
    smt.reset
    %c3 = smt.check sat {{ %c = arith.constant 100 : i32
 smt.yield %c : i32 }} unknown {{ %c = arith.constant 0 : i32
 smt.yield %c : i32 }} unsat {{ %c = arith.constant 200 : i32
 smt.yield %c : i32 }} -> i32
    %s = arith.addi %a, %b : i32
    %t = arith.addi %s, %c3 : i32
    smt.yield %t : i32
  }}
  func.return %r : i32
}}"
    );
    assert_eq!(run(&src), Ok(Value::Int(2 + 10 + 100)));
}

#[test]
fn inputs_and_results_pass_through_the_solver() {
    let src = "func.func @run(%n: i32) -> i32 {
  %r = smt.solver (%n) : (i32) -> i32 {
  ^bb0(%arg: i32):
    %t = smt.constant true
    smt.assert %t
    %one = arith.constant 1 : i32
    %v = smt.check sat { smt.yield %one : i32 } unknown { smt.yield %arg : i32 } unsat { smt.yield %arg : i32 } -> i32
    %s = arith.addi %v, %arg : i32
    smt.yield %s : i32
  }
  func.return %r : i32
}";
    let vm = Vm::new();
    vm.add_source(src).unwrap();
    assert_eq!(vm.call("run", &[Value::Int(41)]), Ok(Value::Int(42)));
}

#[test]
fn the_generic_form_runs_too() {
    let src = "func.func @run() -> i32 {
  %r = \"smt.solver\"() ({
    %x = \"smt.declare_fun\"() : () -> !smt.bool
    \"smt.assert\"(%x) : (!smt.bool) -> ()
    %v = \"smt.check\"() ({
      %c = arith.constant 7 : i32
      \"smt.yield\"(%c) : (i32) -> ()
    }, {
      %c = arith.constant 0 : i32
      \"smt.yield\"(%c) : (i32) -> ()
    }, {
      %c = arith.constant 9 : i32
      \"smt.yield\"(%c) : (i32) -> ()
    }) : () -> i32
    \"smt.yield\"(%v) : (i32) -> ()
  }) : () -> i32
  func.return %r : i32
}";
    assert_eq!(run(src), Ok(Value::Int(7)));
}

#[test]
fn a_solver_under_a_branch_of_its_own_is_not_lowered() {
    let src = "func.func @run() -> i32 {
  %r = smt.solver () : () -> i32 {
    %c = arith.constant true
    %v = scf.if %c -> (i32) {
      %t = smt.constant true
      smt.assert %t
      %one = arith.constant 1 : i32
      scf.yield %one : i32
    } else {
      %two = arith.constant 2 : i32
      scf.yield %two : i32
    }
    smt.yield %chk : i32
  }
  func.return %r : i32
}";
    let e = run(src).unwrap_err();
    assert!(e.contains("E161") || e.contains("smt"), "{e}");
}
