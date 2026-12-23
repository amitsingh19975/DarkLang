use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn a_module_with_functions_calls_and_returns() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.func @twice(%a: i32) -> i32 \"None\" {
    %r = spirv.IAdd %a, %a : i32
    spirv.ReturnValue %r : i32
  }
  spirv.func @unit(%p: !spirv.ptr<i32, Function>) -> () \"None\" {
    %v = spirv.Load \"Function\" %p : i32
    %w = spirv.FunctionCall @twice(%v) : (i32) -> i32
    spirv.Store \"Function\" %p, %w : i32
    spirv.Return
  }
  spirv.func @run() -> i32 \"None\" {
    %c = spirv.Constant 21 : i32
    %x = spirv.Variable init(%c) : !spirv.ptr<i32, Function>
    spirv.FunctionCall @unit(%x) : (!spirv.ptr<i32, Function>) -> ()
    %r = spirv.Load \"Function\" %x [\"Volatile\"] : i32
    spirv.ReturnValue %r : i32
  }
}");
    assert_eq!(r, Ok(Value::Int(42)));
}

#[test]
fn variables_hold_aggregates_and_access_chains_reach_into_them() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.func @run() -> i32 \"None\" {
    %i0 = spirv.Constant 0 : i32
    %i1 = spirv.Constant 1 : i32
    %i2 = spirv.Constant 2 : i32
    %v = spirv.Variable : !spirv.ptr<!spirv.struct<(i32, !spirv.array<4 x i32>)>, Function>
    %a = spirv.Constant 10 : i32
    %b = spirv.Constant 20 : i32
    %f = spirv.AccessChain %v[%i0] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<4 x i32>)>, Function>, i32 -> !spirv.ptr<i32, Function>
    spirv.Store \"Function\" %f, %a : i32
    %e = spirv.AccessChain %v[%i1, %i2] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<4 x i32>)>, Function>, i32, i32 -> !spirv.ptr<i32, Function>
    spirv.Store \"Function\" %e, %b : i32
    %x = spirv.Load \"Function\" %f : i32
    %y = spirv.Load \"Function\" %e : i32
    %whole = spirv.Load \"Function\" %v : !spirv.struct<(i32, !spirv.array<4 x i32>)>
    %arr = spirv.CompositeExtract %whole[1 : i32] : !spirv.struct<(i32, !spirv.array<4 x i32>)>
    %z = spirv.CompositeExtract %arr[2 : i32] : !spirv.array<4 x i32>
    %s = spirv.IAdd %x, %y : i32
    %t = spirv.IAdd %s, %z : i32
    spirv.ReturnValue %t : i32
  }
}");
    // 10 + 20 + 20
    assert_eq!(r, Ok(Value::Int(50)));
}

#[test]
fn a_selection_with_a_variable() {
    let src = |cond: &str| {
        format!("spirv.module Logical GLSL450 {{
  spirv.func @run() -> i32 \"None\" {{
    %zero = spirv.Constant 0 : i32
    %one = spirv.Constant 1 : i32
    %two = spirv.Constant 2 : i32
    %c = spirv.Constant {cond}
    %x = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
    spirv.mlir.selection {{
      spirv.BranchConditional %c, ^then, ^else
    ^then:
      spirv.Store \"Function\" %x, %one : i32
      spirv.Branch ^merge
    ^else:
      spirv.Store \"Function\" %x, %two : i32
      spirv.Branch ^merge
    ^merge:
      spirv.mlir.merge
    }}
    %r = spirv.Load \"Function\" %x : i32
    spirv.ReturnValue %r : i32
  }}
}}")
    };
    assert_eq!(run(&src("true")), Ok(Value::Int(1)));
    assert_eq!(run(&src("false")), Ok(Value::Int(2)));
}

#[test]
fn a_selection_yields_values() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.func @run() -> i32 \"None\" {
    %c = spirv.Constant true
    %y:2 = spirv.mlir.selection -> i32, i32 {
      spirv.BranchConditional %c, ^then, ^else
    ^then:
      %one = spirv.Constant 1 : i32
      %three = spirv.Constant 3 : i32
      spirv.Branch ^merge(%one, %three : i32, i32)
    ^else:
      %two = spirv.Constant 2 : i32
      spirv.Branch ^merge(%two, %two : i32, i32)
    ^merge(%p: i32, %q: i32):
      spirv.mlir.merge %p, %q : i32, i32
    }
    %r = spirv.IAdd %y#0, %y#1 : i32
    spirv.ReturnValue %r : i32
  }
}");
    assert_eq!(r, Ok(Value::Int(4)));
}

#[test]
fn a_loop_sums_the_numbers_below_ten() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.func @run() -> i32 \"None\" {
    %zero = spirv.Constant 0 : i32
    %one = spirv.Constant 1 : i32
    %ten = spirv.Constant 10 : i32
    %i = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
    %sum = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %iv = spirv.Load \"Function\" %i : i32
      %lt = spirv.SLessThan %iv, %ten : i32
      spirv.BranchConditional %lt, ^body, ^merge
    ^body:
      %s = spirv.Load \"Function\" %sum : i32
      %iv2 = spirv.Load \"Function\" %i : i32
      %s2 = spirv.IAdd %s, %iv2 : i32
      spirv.Store \"Function\" %sum, %s2 : i32
      spirv.Branch ^continue
    ^continue:
      %iv3 = spirv.Load \"Function\" %i : i32
      %n = spirv.IAdd %iv3, %one : i32
      spirv.Store \"Function\" %i, %n : i32
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    %r = spirv.Load \"Function\" %sum : i32
    spirv.ReturnValue %r : i32
  }
}");
    assert_eq!(r, Ok(Value::Int(45)));
}

#[test]
fn unreachable_stops_the_program() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.func @run() -> i32 \"None\" {
    spirv.Unreachable
  }
}");
    assert!(r.is_err(), "{r:?}");
}

#[test]
fn the_fallback_for_mlir_lowers_a_copy_of_a_function_with_structured_control_flow() {
    use crate::parser::{ir::walk::ops_under, passes::to_mlir::{fallback_copy, leftovers}};
    let c = crate::testing::convert::run("spirv.func @f() -> i32 \"None\" {
  %zero0 = spirv.Constant 0 : i32
  %one = spirv.Constant 1 : i32
  %ten = spirv.Constant 10 : i32
  %i = spirv.Variable init(%zero0) : !spirv.ptr<i32, Function>
  spirv.mlir.loop {
    spirv.Branch ^header
  ^header:
    %iv = spirv.Load \"Function\" %i : i32
    %lt = spirv.SLessThan %iv, %ten : i32
    spirv.BranchConditional %lt, ^body, ^merge
  ^body:
    %n = spirv.IAdd %iv, %one : i32
    spirv.Store \"Function\" %i, %n : i32
    spirv.Branch ^header
  ^merge:
    spirv.mlir.merge
  }
  %c = spirv.Constant true
  %zero = spirv.Constant 0 : i32
  %y = spirv.mlir.selection -> i32 {
    spirv.BranchConditional %c, ^then, ^else
  ^then:
    spirv.Branch ^merge(%zero : i32)
  ^else:
    spirv.Branch ^merge(%zero : i32)
  ^merge(%p: i32):
    spirv.mlir.merge %p : i32
  }
  spirv.ReturnValue %y : i32
}");
    assert!(!c.has_error, "{}", c.diagnostics);
    let f = ops_under(&c.module, c.module.root).into_iter().find(|&o| c.module.get_string(c.module.op(o).name) == "spirv.func").unwrap();
    let (copy, root) = fallback_copy(&c.ctx, &c.module, f).unwrap_or_else(|e| panic!("{e}"));
    let left = leftovers(&c.ctx, &copy, root, &Default::default());
    assert!(left.is_empty(), "{left:?}");
}
