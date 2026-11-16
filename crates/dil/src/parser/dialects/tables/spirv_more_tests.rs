//! `spirv.Switch`, `spirv.Kill`, `spirv.CopyMemory`, the casts between storage classes, constants of arrays and structs, module-level globals and specialization constants.

use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn a_switch_takes_the_case_of_its_selector_or_the_default() {
    let source = |at: i64| {
        format!(
            "spirv.module Logical GLSL450 {{
  spirv.func @pick(%sel: i32) -> i32 \"None\" {{
    %a = spirv.Constant 100 : i32
    %b = spirv.Constant 20 : i32
    %c = spirv.Constant 3 : i32
    spirv.Switch %sel : i32, [
      default: ^dflt(%a : i32),
      0: ^zero(%b : i32),
      1: ^one,
      -2: ^neg(%c : i32)
    ]
  ^dflt(%x: i32):
    spirv.ReturnValue %x : i32
  ^zero(%y: i32):
    spirv.ReturnValue %y : i32
  ^one:
    %k = spirv.Constant 7 : i32
    spirv.ReturnValue %k : i32
  ^neg(%z: i32):
    spirv.ReturnValue %z : i32
  }}
  spirv.func @run() -> i32 \"None\" {{
    %at = spirv.Constant {at} : i32
    %r = spirv.FunctionCall @pick(%at) : (i32) -> i32
    spirv.ReturnValue %r : i32
  }}
}}"
        )
    };
    assert_eq!(run(&source(0)), Ok(Value::Int(20)));
    assert_eq!(run(&source(1)), Ok(Value::Int(7)));
    assert_eq!(run(&source(-2)), Ok(Value::Int(3)));
    assert_eq!(run(&source(5)), Ok(Value::Int(100)));
    assert_eq!(run(&source(-1)), Ok(Value::Int(100)));
}

/// The text of a function `@run` with the variables `%i` and `%sum` (both 0), `%one`, `%two`, `%ten` and `%limit` (20), then `body`, and a return of `%sum`.
fn with_counters(body: &str) -> String {
    format!(
        "spirv.func @run() -> i32 \"None\" {{
  %zero = spirv.Constant 0 : i32
  %one = spirv.Constant 1 : i32
  %two = spirv.Constant 2 : i32
  %ten = spirv.Constant 10 : i32
  %limit = spirv.Constant 20 : i32
  %i = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
  %sum = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
{body}
  %r = spirv.Load \"Function\" %sum : i32
  spirv.ReturnValue %r : i32
}}"
    )
}

#[test]
fn a_loop_breaks_out_of_its_body_to_the_merge_block() {
    // no condition in the header: the body leaves when the sum is above the limit (a `break`, a branch to the merge block from the middle of the loop)
    let r = run(&with_counters(
        "  spirv.mlir.loop {
    spirv.Branch ^header
  ^header:
    spirv.Branch ^body
  ^body:
    %s = spirv.Load \"Function\" %sum : i32
    %done = spirv.SGreaterThan %s, %limit : i32
    spirv.BranchConditional %done, ^merge, ^work
  ^work:
    %iv = spirv.Load \"Function\" %i : i32
    %s2 = spirv.IAdd %s, %iv : i32
    spirv.Store \"Function\" %sum, %s2 : i32
    spirv.Branch ^continue
  ^continue:
    %iv2 = spirv.Load \"Function\" %i : i32
    %n = spirv.IAdd %iv2, %one : i32
    spirv.Store \"Function\" %i, %n : i32
    spirv.Branch ^header
  ^merge:
    spirv.mlir.merge
  }",
    ));
    // 0 + 1 + 2 + 3 + 4 + 5 = 15, + 6 = 21: above 20
    assert_eq!(r, Ok(Value::Int(21)));
}

#[test]
fn a_loop_continues_early_to_the_continue_block() {
    // the odd numbers go straight to the continue block, which is what increments
    let r = run(&with_counters(
        "  spirv.mlir.loop {
    spirv.Branch ^header
  ^header:
    %iv = spirv.Load \"Function\" %i : i32
    %lt = spirv.SLessThan %iv, %ten : i32
    spirv.BranchConditional %lt, ^body, ^merge
  ^body:
    %iv1 = spirv.Load \"Function\" %i : i32
    %bit = spirv.BitwiseAnd %iv1, %one : i32
    %odd = spirv.IEqual %bit, %one : i32
    spirv.BranchConditional %odd, ^continue, ^work
  ^work:
    %s = spirv.Load \"Function\" %sum : i32
    %s2 = spirv.IAdd %s, %iv1 : i32
    spirv.Store \"Function\" %sum, %s2 : i32
    spirv.Branch ^continue
  ^continue:
    %iv2 = spirv.Load \"Function\" %i : i32
    %n = spirv.IAdd %iv2, %one : i32
    spirv.Store \"Function\" %i, %n : i32
    spirv.Branch ^header
  ^merge:
    spirv.mlir.merge
  }",
    ));
    // 0 + 2 + 4 + 6 + 8
    assert_eq!(r, Ok(Value::Int(20)));
}

#[test]
fn a_loop_that_never_runs_and_one_that_yields_values() {
    // the condition is false the first time: the merge is reached from the header, with the values it takes
    let r = run("spirv.func @run() -> i32 \"None\" {
  %zero = spirv.Constant 0 : i32
  %one = spirv.Constant 1 : i32
  %ten = spirv.Constant 10 : i32
  %i = spirv.Variable init(%ten) : !spirv.ptr<i32, Function>
  %acc = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
  %r:2 = spirv.mlir.loop -> i32, i32 {
    spirv.Branch ^header
  ^header:
    %iv = spirv.Load \"Function\" %i : i32
    %a = spirv.Load \"Function\" %acc : i32
    %lt = spirv.SLessThan %iv, %ten : i32
    spirv.BranchConditional %lt, ^body, ^merge(%iv, %a : i32, i32)
  ^body:
    %a2 = spirv.Load \"Function\" %acc : i32
    %b = spirv.IAdd %a2, %one : i32
    spirv.Store \"Function\" %acc, %b : i32
    spirv.Branch ^continue
  ^continue:
    %iv2 = spirv.Load \"Function\" %i : i32
    %n = spirv.IAdd %iv2, %one : i32
    spirv.Store \"Function\" %i, %n : i32
    spirv.Branch ^header
  ^merge(%x: i32, %y: i32):
    spirv.mlir.merge %x, %y : i32, i32
  }
  %s = spirv.IAdd %r#0, %r#1 : i32
  spirv.ReturnValue %s : i32
}");
    assert_eq!(r, Ok(Value::Int(10)));
    // and one that runs: the counter reaches ten, the accumulator counts the rounds
    let r = run("spirv.func @run() -> i32 \"None\" {
  %zero = spirv.Constant 0 : i32
  %one = spirv.Constant 1 : i32
  %ten = spirv.Constant 10 : i32
  %i = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
  %acc = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
  %r:2 = spirv.mlir.loop -> i32, i32 {
    spirv.Branch ^header
  ^header:
    %iv = spirv.Load \"Function\" %i : i32
    %a = spirv.Load \"Function\" %acc : i32
    %lt = spirv.SLessThan %iv, %ten : i32
    spirv.BranchConditional %lt, ^body, ^merge(%iv, %a : i32, i32)
  ^body:
    %a2 = spirv.Load \"Function\" %acc : i32
    %b = spirv.IAdd %a2, %one : i32
    spirv.Store \"Function\" %acc, %b : i32
    spirv.Branch ^continue
  ^continue:
    %iv2 = spirv.Load \"Function\" %i : i32
    %n = spirv.IAdd %iv2, %one : i32
    spirv.Store \"Function\" %i, %n : i32
    spirv.Branch ^header
  ^merge(%x: i32, %y: i32):
    spirv.mlir.merge %x, %y : i32, i32
  }
  %s = spirv.IAdd %r#0, %r#1 : i32
  spirv.ReturnValue %s : i32
}");
    assert_eq!(r, Ok(Value::Int(20)));
}

#[test]
fn nested_loops_each_leave_by_their_own_merge_block() {
    // the inner loop breaks when `j` is 3; the outer one runs 4 times: 4 * 3 rounds of the inner body
    let r = run(&with_counters(
        "  %j = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>
  %three = spirv.Constant 3 : i32
  %four = spirv.Constant 4 : i32
  spirv.mlir.loop {
    spirv.Branch ^header
  ^header:
    %iv = spirv.Load \"Function\" %i : i32
    %lt = spirv.SLessThan %iv, %four : i32
    spirv.BranchConditional %lt, ^body, ^merge
  ^body:
    spirv.Store \"Function\" %j, %zero : i32
    spirv.mlir.loop {
      spirv.Branch ^h2
    ^h2:
      spirv.Branch ^b2
    ^b2:
      %jv = spirv.Load \"Function\" %j : i32
      %stop = spirv.IEqual %jv, %three : i32
      spirv.BranchConditional %stop, ^m2, ^w2
    ^w2:
      %s = spirv.Load \"Function\" %sum : i32
      %s2 = spirv.IAdd %s, %one : i32
      spirv.Store \"Function\" %sum, %s2 : i32
      spirv.Branch ^c2
    ^c2:
      %jv2 = spirv.Load \"Function\" %j : i32
      %jn = spirv.IAdd %jv2, %one : i32
      spirv.Store \"Function\" %j, %jn : i32
      spirv.Branch ^h2
    ^m2:
      spirv.mlir.merge
    }
    spirv.Branch ^continue
  ^continue:
    %iv2 = spirv.Load \"Function\" %i : i32
    %n = spirv.IAdd %iv2, %one : i32
    spirv.Store \"Function\" %i, %n : i32
    spirv.Branch ^header
  ^merge:
    spirv.mlir.merge
  }",
    ));
    assert_eq!(r, Ok(Value::Int(12)));
}

#[test]
fn a_selection_in_a_loop_chooses_what_the_continue_block_adds() {
    let r = run(&with_counters(
        "  spirv.mlir.loop {
    spirv.Branch ^header
  ^header:
    %iv = spirv.Load \"Function\" %i : i32
    %lt = spirv.SLessThan %iv, %ten : i32
    spirv.BranchConditional %lt, ^body, ^merge
  ^body:
    %iv1 = spirv.Load \"Function\" %i : i32
    %bit = spirv.BitwiseAnd %iv1, %one : i32
    %odd = spirv.IEqual %bit, %one : i32
    %w = spirv.mlir.selection -> i32 {
      spirv.BranchConditional %odd, ^t, ^f
    ^t:
      spirv.Branch ^m(%two : i32)
    ^f:
      spirv.Branch ^m(%one : i32)
    ^m(%p: i32):
      spirv.mlir.merge %p : i32
    }
    %s = spirv.Load \"Function\" %sum : i32
    %s2 = spirv.IAdd %s, %w : i32
    spirv.Store \"Function\" %sum, %s2 : i32
    spirv.Branch ^continue
  ^continue:
    %iv2 = spirv.Load \"Function\" %i : i32
    %n = spirv.IAdd %iv2, %one : i32
    spirv.Store \"Function\" %i, %n : i32
    spirv.Branch ^header
  ^merge:
    spirv.mlir.merge
  }",
    ));
    // five even numbers add 1, five odd ones add 2
    assert_eq!(r, Ok(Value::Int(15)));
}

#[test]
fn a_switch_with_only_a_default() {
    // the cases may be none: the switch is a branch to the default
    let r = run("spirv.func @run() -> i32 \"None\" {
  %sel = spirv.Constant 3 : i32
  %one = spirv.Constant 1 : i32
  spirv.Switch %sel : i32, [
    default: ^out(%one : i32)
  ]
^out(%x: i32):
  spirv.ReturnValue %x : i32
}");
    assert_eq!(r, Ok(Value::Int(1)));
}

#[test]
fn a_switch_with_the_cases_of_the_docs() {
    let r = run("spirv.func @run() -> i32 \"None\" {
  %sel = spirv.Constant 1 : i32
  %a = spirv.Constant 5 : i32
  %b = spirv.Constant 6 : i32
  spirv.Switch %sel : i32, [
    default: ^bb1(%a : i32),
    0: ^bb1(%b : i32),
    1: ^bb3(%b : i32)
  ]
^bb1(%x: i32):
  spirv.ReturnValue %x : i32
^bb3(%y: i32):
  %t = spirv.IAdd %y, %y : i32
  spirv.ReturnValue %t : i32
}");
    assert_eq!(r, Ok(Value::Int(12)));
}

#[test]
fn kill_ends_the_invocation() {
    let source = |kill: &str| {
        format!(
            "spirv.func @run() -> i32 \"None\" {{
  %c = spirv.Constant {kill}
  spirv.BranchConditional %c, ^discard, ^keep
^discard:
  spirv.Kill
^keep:
  %k = spirv.Constant 9 : i32
  spirv.ReturnValue %k : i32
}}"
        )
    };
    assert_eq!(run(&source("false")), Ok(Value::Int(9)));
    let killed = run(&source("true"));
    assert!(killed.as_ref().is_err_and(|e| e.contains("spirv.Kill")), "{killed:?}");
}

#[test]
fn copy_memory_copies_what_a_pointer_points_at() {
    let r = run("spirv.func @run() -> i32 \"None\" {
  %x = spirv.Constant 41 : i32
  %one = spirv.Constant 1 : i32
  %a = spirv.Variable init(%x) : !spirv.ptr<i32, Function>
  %b = spirv.Variable : !spirv.ptr<i32, Function>
  spirv.CopyMemory \"Function\" %b, \"Function\" %a : i32
  %v = spirv.Load \"Function\" %b : i32
  %s = spirv.IAdd %v, %one : i32
  spirv.ReturnValue %s : i32
}");
    assert_eq!(r, Ok(Value::Int(42)));
    // a whole struct, with the access masks of both sides
    let r = run("spirv.func @run() -> i32 \"None\" {
  %i0 = spirv.Constant 0 : i32
  %i1 = spirv.Constant 1 : i32
  %a = spirv.Variable : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>
  %b = spirv.Variable : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>
  %x = spirv.Constant 30 : i32
  %y = spirv.Constant 12 : i32
  %f = spirv.AccessChain %a[%i0] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32 -> !spirv.ptr<i32, Function>
  spirv.Store \"Function\" %f, %x : i32
  %e = spirv.AccessChain %a[%i1, %i1] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32, i32 -> !spirv.ptr<i32, Function>
  spirv.Store \"Function\" %e, %y : i32
  spirv.CopyMemory \"Function\" %b, \"Function\" %a [\"Aligned\", 4], [\"Aligned\", 4] : !spirv.struct<(i32, !spirv.array<2 x i32>)>
  %g = spirv.AccessChain %b[%i0] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32 -> !spirv.ptr<i32, Function>
  %h = spirv.AccessChain %b[%i1, %i1] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32, i32 -> !spirv.ptr<i32, Function>
  %p = spirv.Load \"Function\" %g : i32
  %q = spirv.Load \"Function\" %h : i32
  %s = spirv.IAdd %p, %q : i32
  spirv.ReturnValue %s : i32
}");
    assert_eq!(r, Ok(Value::Int(42)));
}

#[test]
fn casts_between_storage_classes_keep_the_address() {
    let r = run("spirv.func @run() -> i32 \"None\" {
  %x = spirv.Constant 40 : i32
  %two = spirv.Constant 2 : i32
  %a = spirv.Variable init(%x) : !spirv.ptr<i32, Function>
  %g = spirv.PtrCastToGeneric %a : !spirv.ptr<i32, Function> to !spirv.ptr<i32, Generic>
  %v = spirv.Load \"Generic\" %g : i32
  %w = spirv.IAdd %v, %two : i32
  spirv.Store \"Generic\" %g, %w : i32
  %back = spirv.GenericCastToPtr %g : !spirv.ptr<i32, Generic> to !spirv.ptr<i32, Function>
  %r = spirv.Load \"Function\" %back : i32
  %e = spirv.GenericCastToPtrExplicit %g : !spirv.ptr<i32, Generic> to !spirv.ptr<i32, Function>
  %s = spirv.Load \"Function\" %e : i32
  %t = spirv.ISub %s, %r : i32
  %u = spirv.IAdd %r, %t : i32
  spirv.ReturnValue %u : i32
}");
    assert_eq!(r, Ok(Value::Int(42)));
}

#[test]
fn constants_of_arrays_structs_and_matrices() {
    let r = run("spirv.func @run() -> i32 \"None\" {
  %a = spirv.Constant [1 : i32, 2 : i32, 3 : i32] : !spirv.array<3 x i32>
  %s = spirv.Constant [4 : i32, 2.5 : f32] : !spirv.struct<(i32, f32)>
  %n = spirv.Constant [[10 : i32, 20 : i32], [30 : i32, 40 : i32]] : !spirv.array<2 x !spirv.array<2 x i32>>
  %m = spirv.Constant [dense<[1.0, 2.0]> : vector<2xf32>, dense<[3.0, 4.0]> : vector<2xf32>] : !spirv.matrix<2 x vector<2xf32>>
  %a2 = spirv.CompositeExtract %a[2 : i32] : !spirv.array<3 x i32>
  %s0 = spirv.CompositeExtract %s[0 : i32] : !spirv.struct<(i32, f32)>
  %s1 = spirv.CompositeExtract %s[1 : i32] : !spirv.struct<(i32, f32)>
  %n10 = spirv.CompositeExtract %n[1 : i32, 0 : i32] : !spirv.array<2 x !spirv.array<2 x i32>>
  %m11 = spirv.CompositeExtract %m[1 : i32, 1 : i32] : !spirv.matrix<2 x vector<2xf32>>
  %t = spirv.IAdd %a2, %s0 : i32
  %u = spirv.IAdd %t, %n10 : i32
  %f = spirv.FMul %s1, %m11 : f32
  %fi = spirv.ConvertFToS %f : f32 to i32
  %r = spirv.IAdd %u, %fi : i32
  spirv.ReturnValue %r : i32
}");
    // 3 + 4 + 30 + 10 (2.5 * 4.0)
    assert_eq!(r, Ok(Value::Int(47)));
}

#[test]
fn a_global_variable_is_memory_that_functions_share() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.GlobalVariable @counter : !spirv.ptr<i32, Private>
  spirv.func @bump() -> () \"None\" {
    %p = spirv.mlir.addressof @counter : !spirv.ptr<i32, Private>
    %v = spirv.Load \"Private\" %p : i32
    %one = spirv.Constant 1 : i32
    %w = spirv.IAdd %v, %one : i32
    spirv.Store \"Private\" %p, %w : i32
    spirv.Return
  }
  spirv.func @run() -> i32 \"None\" {
    spirv.FunctionCall @bump() : () -> ()
    spirv.FunctionCall @bump() : () -> ()
    spirv.FunctionCall @bump() : () -> ()
    %p = spirv.mlir.addressof @counter : !spirv.ptr<i32, Private>
    %r = spirv.Load \"Private\" %p : i32
    spirv.ReturnValue %r : i32
  }
}");
    assert_eq!(r, Ok(Value::Int(3)));
}

#[test]
fn globals_start_as_their_initializer_and_hold_aggregates() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.SpecConstant @base spec_id(1) = 40 : i32
  spirv.SpecConstant @half = 1.5 : f32
  spirv.SpecConstantComposite @pair (@base, @half) : !spirv.struct<(i32, f32)>
  spirv.GlobalVariable @a initializer(@base) : !spirv.ptr<i32, Private>
  spirv.GlobalVariable @s initializer(@pair) : !spirv.ptr<!spirv.struct<(i32, f32)>, Private>
  spirv.GlobalVariable @k : !spirv.ptr<!spirv.array<4 x i32>, UniformConstant>
  spirv.func @run() -> i32 \"None\" {
    %i1 = spirv.Constant 1 : i32
    %i2 = spirv.Constant 2 : i32
    %pa = spirv.mlir.addressof @a : !spirv.ptr<i32, Private>
    %ps = spirv.mlir.addressof @s : !spirv.ptr<!spirv.struct<(i32, f32)>, Private>
    %pk = spirv.mlir.addressof @k : !spirv.ptr<!spirv.array<4 x i32>, UniformConstant>
    %x = spirv.Load \"Private\" %pa : i32
    %f0 = spirv.AccessChain %ps[%i1] : !spirv.ptr<!spirv.struct<(i32, f32)>, Private>, i32 -> !spirv.ptr<f32, Private>
    %f = spirv.Load \"Private\" %f0 : f32
    %two = spirv.Constant 2.0 : f32
    %g = spirv.FMul %f, %two : f32
    %gi = spirv.ConvertFToS %g : f32 to i32
    %k2 = spirv.AccessChain %pk[%i2] : !spirv.ptr<!spirv.array<4 x i32>, UniformConstant>, i32 -> !spirv.ptr<i32, UniformConstant>
    %kv = spirv.Load \"UniformConstant\" %k2 : i32
    %s = spirv.IAdd %x, %gi : i32
    %t = spirv.IAdd %s, %kv : i32
    spirv.ReturnValue %t : i32
  }
}");
    // 40 + 3 + 0
    assert_eq!(r, Ok(Value::Int(43)));
}

#[test]
fn specialization_constants_are_their_default_value() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.SpecConstant @flag = true
  spirv.SpecConstant @n spec_id(5) = 42 : i32
  spirv.SpecConstant @w spec_id(6) = 2.5 : f64
  spirv.SpecConstantComposite @v (@w, @w) : vector<2xf64>
  spirv.func @run() -> i32 \"None\" {
    %f = spirv.mlir.referenceof @flag : i1
    %n = spirv.mlir.referenceof @n : i32
    %v = spirv.mlir.referenceof @v : vector<2xf64>
    %e = spirv.CompositeExtract %v[1 : i32] : vector<2xf64>
    %ei = spirv.ConvertFToS %e : f64 to i32
    %z = spirv.Constant 0 : i32
    %pick = spirv.Select %f, %n, %z : i1, i32
    %r = spirv.IAdd %pick, %ei : i32
    spirv.ReturnValue %r : i32
  }
}");
    assert_eq!(r, Ok(Value::Int(44)));
}

#[test]
fn a_specialization_constant_operation_is_computed_from_constants() {
    let r = run("spirv.module Logical GLSL450 {
  spirv.SpecConstant @n spec_id(5) = 40 : i32
  spirv.func @run() -> i32 \"None\" {
    %a = spirv.mlir.referenceof @n : i32
    %b = spirv.Constant 2 : i32
    %c = spirv.SpecConstantOperation wraps \"spirv.IAdd\"(%a, %b) : (i32, i32) -> i32
    %d = \"spirv.SpecConstantOperation\"() ({
      %m = \"spirv.IMul\"(%c, %b) : (i32, i32) -> i32
      spirv.mlir.yield %m : i32
    }) : () -> i32
    spirv.ReturnValue %d : i32
  }
}");
    assert_eq!(r, Ok(Value::Int(84)));
}

#[test]
fn global_variables_of_a_device_stay_behind_the_target() {
    let said = |class: &str| {
        run(&format!(
            "spirv.module Logical GLSL450 {{
  spirv.GlobalVariable @g : !spirv.ptr<i32, {class}>
  spirv.func @run() -> i32 \"None\" {{
    %p = spirv.mlir.addressof @g : !spirv.ptr<i32, {class}>
    %v = spirv.Load \"{class}\" %p : i32
    spirv.ReturnValue %v : i32
  }}
}}"
        ))
    };
    assert_eq!(said("Private"), Ok(Value::Int(0)));
    for class in ["Input", "Output", "StorageBuffer", "Uniform", "Workgroup", "PushConstant"] {
        let r = said(class);
        assert!(r.as_ref().is_err_and(|e| e.contains("E203")), "{class}: {r:?}");
    }
}
