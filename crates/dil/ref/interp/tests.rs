//! The reference interpreter, driven from source text.

use super::convert::run;
use crate::interp::{Interpreter, Trap, Value};

/// Compiles `src` (which must be valid) and calls `func` on `args`.
fn exec(src: &str, func: &str, args: &[Value]) -> Result<Vec<Value>, Trap> {
    let c = run(src);
    assert!(
        !c.has_error,
        "does not compile:\n{}",
        c.diagnostics
    );
    Interpreter::new(&c.module, &c.ctx).run(func, args)
}

fn exec_fuel(src: &str, func: &str, args: &[Value], fuel: u64) -> Result<Vec<Value>, Trap> {
    let c = run(src);
    assert!(!c.has_error, "does not compile:\n{}", c.diagnostics);
    Interpreter::new(&c.module, &c.ctx).with_fuel(fuel).run(func, args)
}

fn i32v(v: i128) -> Value {
    Value::int(32, v)
}

fn one(r: Result<Vec<Value>, Trap>) -> Value {
    let mut v = r.expect("no trap");
    assert_eq!(v.len(), 1, "{v:?}");
    v.remove(0)
}

mod programs {
    use super::*;

    #[test]
    fn a_constant() {
        let src = "func.func @f() -> i32 {\n %c = arith.constant 42 : i32\n func.return %c : i32\n}";
        assert_eq!(one(exec(src, "f", &[])), i32v(42));
    }

    #[test]
    fn arguments_and_results() {
        let src = "func.func @add(%a: i32, %b: i32) -> i32 {\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}";
        assert_eq!(one(exec(src, "add", &[i32v(2), i32v(40)])), i32v(42));
    }

    #[test]
    fn recursion_with_a_base_case_by_branching() {
        let src = "func.func @fact(%n: i32) -> i32 {\n %one = arith.constant 1 : i32\n\
            %c = arith.cmpi sle, %n, %one : i32\n cf.cond_br %c, ^base, ^step\n\
            ^base:\n func.return %one : i32\n\
            ^step:\n %m = arith.subi %n, %one : i32\n %r = func.call @fact(%m) : (i32) -> i32\n\
            %p = arith.muli %n, %r : i32\n func.return %p : i32\n}";
        for (n, want) in [(1, 1), (5, 120), (10, 3628800)] {
            assert_eq!(one(exec(src, "fact", &[i32v(n)])), i32v(want), "fact({n})");
        }
    }

    #[test]
    fn fibonacci_by_a_loop() {
        let src = "func.func @fib(%n: index) -> i64 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
            %a0 = arith.constant 0 : i64\n %b0 = arith.constant 1 : i64\n\
            %a:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %a0, %y = %b0) -> (i64, i64) {\n\
            %z = arith.addi %x, %y : i64\n scf.yield %y, %z : i64, i64\n }\n func.return %a#0 : i64\n}";
        for (n, want) in [(0, 0), (1, 1), (2, 1), (10, 55), (50, 12586269025)] {
            assert_eq!(one(exec(src, "fib", &[Value::index(n)])), Value::int(64, want), "fib({n})");
        }
    }

    #[test]
    fn a_loop_over_integers_with_a_signed_bound() {
        let src = "func.func @sum(%n: i32) -> i32 {\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n\
            %s = scf.for %i = %z to %n step %one : i32 iter_args(%acc = %z) -> (i32) {\n\
            %next = arith.addi %acc, %i : i32\n scf.yield %next : i32\n }\n func.return %s : i32\n}";
        assert_eq!(one(exec(src, "sum", &[i32v(10)])), i32v(45));
        // a negative bound runs zero times
        assert_eq!(one(exec(src, "sum", &[i32v(-5)])), i32v(0));
    }

    #[test]
    fn a_while_loop() {
        // double until at least 100
        let src = "func.func @grow(%x: i32) -> i32 {\n %h = arith.constant 100 : i32\n\
            %r = scf.while (%v = %x) : (i32) -> (i32) {\n %go = arith.cmpi slt, %v, %h : i32\n scf.condition(%go) %v : i32\n\
            } do {\n ^bb0(%w: i32):\n %n = arith.addi %w, %w : i32\n scf.yield %n : i32\n }\n func.return %r : i32\n}";
        assert_eq!(one(exec(src, "grow", &[i32v(3)])), i32v(192));
        assert_eq!(one(exec(src, "grow", &[i32v(500)])), i32v(500));
    }

    #[test]
    fn if_else_yields_values() {
        let src = "func.func @abs(%x: i32) -> i32 {\n %z = arith.constant 0 : i32\n %neg = arith.cmpi slt, %x, %z : i32\n\
            %r = scf.if %neg -> (i32) {\n %n = arith.subi %z, %x : i32\n scf.yield %n : i32\n } else {\n scf.yield %x : i32\n }\n\
            func.return %r : i32\n}";
        assert_eq!(one(exec(src, "abs", &[i32v(-7)])), i32v(7));
        assert_eq!(one(exec(src, "abs", &[i32v(7)])), i32v(7));
    }

    #[test]
    fn a_return_inside_a_region_leaves_the_function() {
        let src = "func.func @f(%c: i1) -> i32 {\n %a = arith.constant 1 : i32\n %b = arith.constant 2 : i32\n\
            scf.if %c {\n func.return %a : i32\n }\n func.return %b : i32\n}";
        assert_eq!(one(exec(src, "f", &[Value::boolean(true)])), i32v(1));
        assert_eq!(one(exec(src, "f", &[Value::boolean(false)])), i32v(2));
    }

    #[test]
    fn a_switch() {
        let src = "func.func @name(%f: i32) -> i32 {\n\
            cf.switch %f : i32, [default: ^other, 1: ^one, -2: ^minus]\n\
            ^one:\n %a = arith.constant 100 : i32\n func.return %a : i32\n\
            ^minus:\n %b = arith.constant 200 : i32\n func.return %b : i32\n\
            ^other:\n %c = arith.constant 300 : i32\n func.return %c : i32\n}";
        assert_eq!(one(exec(src, "name", &[i32v(1)])), i32v(100));
        assert_eq!(one(exec(src, "name", &[i32v(-2)])), i32v(200));
        assert_eq!(one(exec(src, "name", &[i32v(9)])), i32v(300));
    }

    #[test]
    fn a_branching_loop_with_block_arguments() {
        let src = "func.func @count(%n: i32) -> i32 {\n %zero = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n\
            cf.br ^head(%zero : i32)\n\
            ^head(%i: i32):\n %done = arith.cmpi sge, %i, %n : i32\n cf.cond_br %done, ^exit(%i : i32), ^body\n\
            ^body:\n %next = arith.addi %i, %one : i32\n cf.br ^head(%next : i32)\n\
            ^exit(%r: i32):\n func.return %r : i32\n}";
        assert_eq!(one(exec(src, "count", &[i32v(7)])), i32v(7));
    }

    #[test]
    fn calls_between_functions() {
        let src = "func.func @sq(%x: i32) -> i32 {\n %r = arith.muli %x, %x : i32\n func.return %r : i32\n}\n\
            func.func @sumsq(%a: i32, %b: i32) -> i32 {\n %x = func.call @sq(%a) : (i32) -> i32\n %y = func.call @sq(%b) : (i32) -> i32\n\
            %r = arith.addi %x, %y : i32\n func.return %r : i32\n}";
        assert_eq!(one(exec(src, "sumsq", &[i32v(3), i32v(4)])), i32v(25));
    }

    #[test]
    fn several_results() {
        let src = "func.func @swap(%a: i32, %b: f32) -> (f32, i32) {\n func.return %b, %a : f32, i32\n}";
        assert_eq!(exec(src, "swap", &[i32v(1), Value::F32(2.0)]).unwrap(), vec![Value::F32(2.0), i32v(1)]);
    }

    #[test]
    fn a_function_without_results() {
        let src = "func.func @f() {\n func.return\n}";
        assert_eq!(exec(src, "f", &[]).unwrap(), vec![]);
    }

    #[test]
    fn mutual_recursion() {
        let src = "func.func @even(%n: i32) -> i1 {\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n\
            %c = arith.cmpi eq, %n, %z : i32\n cf.cond_br %c, ^yes, ^no\n ^yes:\n %t = arith.constant true\n func.return %t : i1\n\
            ^no:\n %m = arith.subi %n, %one : i32\n %r = func.call @odd(%m) : (i32) -> i1\n func.return %r : i1\n}\n\
            func.func @odd(%n: i32) -> i1 {\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n\
            %c = arith.cmpi eq, %n, %z : i32\n cf.cond_br %c, ^yes, ^no\n ^yes:\n %f = arith.constant false\n func.return %f : i1\n\
            ^no:\n %m = arith.subi %n, %one : i32\n %r = func.call @even(%m) : (i32) -> i1\n func.return %r : i1\n}";
        assert_eq!(one(exec(src, "even", &[i32v(10)])), Value::boolean(true));
        assert_eq!(one(exec(src, "even", &[i32v(7)])), Value::boolean(false));
    }
}

mod arithmetic {
    use super::*;

    fn bin(op: &str, ty: &str, a: Value, b: Value) -> Result<Vec<Value>, Trap> {
        let src = format!("func.func @f(%a: {ty}, %b: {ty}) -> {ty} {{\n %r = arith.{op} %a, %b : {ty}\n func.return %r : {ty}\n}}");
        exec(&src, "f", &[a, b])
    }

    fn i8v(v: i128) -> Value {
        Value::int(8, v)
    }

    #[test]
    fn integers_wrap_at_their_width() {
        assert_eq!(one(bin("addi", "i8", i8v(127), i8v(1))), i8v(-128));
        assert_eq!(one(bin("subi", "i8", i8v(-128), i8v(1))), i8v(127));
        assert_eq!(one(bin("muli", "i8", i8v(100), i8v(3))), i8v(44));
        assert_eq!(one(bin("addi", "i1", Value::boolean(true), Value::boolean(true))), Value::boolean(false));
    }

    #[test]
    fn wide_and_odd_widths() {
        assert_eq!(one(bin("addi", "i128", Value::int(128, i128::MAX), Value::int(128, 1))), Value::int(128, i128::MIN));
        assert_eq!(one(bin("addi", "i12", Value::int(12, 2047), Value::int(12, 1))), Value::int(12, -2048));
    }

    #[test]
    fn division_and_remainder() {
        assert_eq!(one(bin("divsi", "i32", i32v(-7), i32v(2))), i32v(-3));
        assert_eq!(one(bin("remsi", "i32", i32v(-7), i32v(2))), i32v(-1));
        assert_eq!(one(bin("divui", "i8", i8v(-2), i8v(2))), i8v(127));
        assert_eq!(one(bin("remui", "i8", i8v(-1), i8v(10))), i8v(5));
        assert_eq!(one(bin("ceildivsi", "i32", i32v(7), i32v(2))), i32v(4));
        assert_eq!(one(bin("ceildivsi", "i32", i32v(-7), i32v(2))), i32v(-3));
        assert_eq!(one(bin("floordivsi", "i32", i32v(7), i32v(2))), i32v(3));
        assert_eq!(one(bin("floordivsi", "i32", i32v(-7), i32v(2))), i32v(-4));
    }

    #[test]
    fn division_traps() {
        for op in ["divsi", "divui", "remsi", "remui", "ceildivsi", "floordivsi"] {
            assert_eq!(bin(op, "i32", i32v(1), i32v(0)), Err(Trap::DivideByZero), "{op}");
        }
        assert!(matches!(bin("divsi", "i8", i8v(-128), i8v(-1)), Err(Trap::Overflow(_))));
        assert!(matches!(bin("remsi", "i8", i8v(-128), i8v(-1)), Err(Trap::Overflow(_))));
    }

    #[test]
    fn bit_operations_and_shifts() {
        assert_eq!(one(bin("andi", "i8", i8v(0b1100), i8v(0b1010))), i8v(0b1000));
        assert_eq!(one(bin("ori", "i8", i8v(0b1100), i8v(0b1010))), i8v(0b1110));
        assert_eq!(one(bin("xori", "i8", i8v(0b1100), i8v(0b1010))), i8v(0b0110));
        assert_eq!(one(bin("shli", "i8", i8v(0b0100_0001), i8v(1))), i8v(-126));
        assert_eq!(one(bin("shrui", "i8", i8v(-128), i8v(7))), i8v(1));
        assert_eq!(one(bin("shrsi", "i8", i8v(-128), i8v(7))), i8v(-1));
        assert!(matches!(bin("shli", "i8", i8v(1), i8v(8)), Err(Trap::Overflow(_))));
    }

    #[test]
    fn min_and_max() {
        assert_eq!(one(bin("maxsi", "i8", i8v(-1), i8v(1))), i8v(1));
        assert_eq!(one(bin("maxui", "i8", i8v(-1), i8v(1))), i8v(-1));
        assert_eq!(one(bin("minsi", "i8", i8v(-1), i8v(1))), i8v(-1));
        assert_eq!(one(bin("minui", "i8", i8v(-1), i8v(1))), i8v(1));
    }

    #[test]
    fn integer_comparisons() {
        let cmp = |p: &str, a: i128, b: i128| {
            let src = format!("func.func @f(%a: i8, %b: i8) -> i1 {{\n %r = arith.cmpi {p}, %a, %b : i8\n func.return %r : i1\n}}");
            one(exec(&src, "f", &[i8v(a), i8v(b)])).as_bool().unwrap()
        };
        // -1 is 255 unsigned
        assert!(cmp("slt", -1, 1) && !cmp("ult", -1, 1));
        assert!(cmp("sgt", 1, -1) && !cmp("ugt", 1, -1));
        assert!(cmp("sle", 1, 1) && cmp("sge", 1, 1) && cmp("ule", 1, 1) && cmp("uge", 1, 1));
        assert!(cmp("eq", 3, 3) && !cmp("ne", 3, 3) && cmp("ne", 3, 4));
    }

    #[test]
    fn float_arithmetic() {
        let f = |op: &str, a: f32, b: f32| {
            let src = format!("func.func @f(%a: f32, %b: f32) -> f32 {{\n %r = arith.{op} %a, %b : f32\n func.return %r : f32\n}}");
            match one(exec(&src, "f", &[Value::F32(a), Value::F32(b)])) {
                Value::F32(v) => v,
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(f("addf", 1.5, 2.25), 3.75);
        assert_eq!(f("subf", 1.5, 2.25), -0.75);
        assert_eq!(f("mulf", 1.5, 2.0), 3.0);
        assert_eq!(f("divf", 1.0, 4.0), 0.25);
        assert_eq!(f("remf", 7.5, 2.0), 1.5);
        assert!(f("divf", 1.0, 0.0).is_infinite());
        assert!(f("maximumf", f32::NAN, 1.0).is_nan());
        assert_eq!(f("maxnumf", f32::NAN, 1.0), 1.0);
        assert_eq!(f("minnumf", 2.0, 1.0), 1.0);
    }

    #[test]
    fn single_precision_rounds_like_single_precision() {
        // 16777216 + 1 is not representable in an f32
        let src = "func.func @f(%a: f32, %b: f32) -> f32 {\n %r = arith.addf %a, %b : f32\n func.return %r : f32\n}";
        assert_eq!(one(exec(src, "f", &[Value::F32(16777216.0), Value::F32(1.0)])), Value::F32(16777216.0));
        let src = "func.func @f(%a: f64, %b: f64) -> f64 {\n %r = arith.addf %a, %b : f64\n func.return %r : f64\n}";
        assert_eq!(one(exec(src, "f", &[Value::F64(16777216.0), Value::F64(1.0)])), Value::F64(16777217.0));
    }

    #[test]
    fn float_comparisons_and_nan() {
        let cmp = |p: &str, a: f32, b: f32| {
            let src = format!("func.func @f(%a: f32, %b: f32) -> i1 {{\n %r = arith.cmpf {p}, %a, %b : f32\n func.return %r : i1\n}}");
            one(exec(&src, "f", &[Value::F32(a), Value::F32(b)])).as_bool().unwrap()
        };
        let nan = f32::NAN;
        assert!(cmp("olt", 1.0, 2.0) && !cmp("olt", nan, 2.0) && cmp("ult", nan, 2.0));
        assert!(cmp("oeq", 1.0, 1.0) && !cmp("oeq", nan, nan) && cmp("ueq", nan, nan));
        assert!(cmp("one", 1.0, 2.0) && !cmp("one", nan, 2.0) && cmp("une", nan, 2.0));
        assert!(cmp("ord", 1.0, 2.0) && !cmp("ord", nan, 2.0));
        assert!(!cmp("uno", 1.0, 2.0) && cmp("uno", nan, 2.0));
        assert!(cmp("ogt", 3.0, 2.0) && cmp("oge", 2.0, 2.0) && cmp("ole", 2.0, 2.0));
    }

    #[test]
    fn negation() {
        let src = "func.func @f(%a: f64) -> f64 {\n %r = arith.negf %a : f64\n func.return %r : f64\n}";
        assert_eq!(one(exec(src, "f", &[Value::F64(2.5)])), Value::F64(-2.5));
    }

    fn cast(op: &str, from: &str, to: &str, v: Value) -> Value {
        let src = format!("func.func @f(%a: {from}) -> {to} {{\n %r = arith.{op} %a : {from} to {to}\n func.return %r : {to}\n}}");
        one(exec(&src, "f", &[v]))
    }

    #[test]
    fn integer_casts() {
        assert_eq!(cast("extsi", "i8", "i32", i8v(-1)), i32v(-1));
        assert_eq!(cast("extui", "i8", "i32", i8v(-1)), i32v(255));
        assert_eq!(cast("trunci", "i32", "i8", i32v(0x1ff)), i8v(-1));
        assert_eq!(cast("index_cast", "i8", "index", i8v(-3)), Value::index(-3));
        assert_eq!(cast("index_castui", "i8", "index", i8v(-3)), Value::index(253));
        assert_eq!(cast("index_cast", "index", "i8", Value::index(300)), i8v(44));
    }

    #[test]
    fn float_conversions() {
        assert_eq!(cast("sitofp", "i32", "f32", i32v(-3)), Value::F32(-3.0));
        assert_eq!(cast("uitofp", "i8", "f32", i8v(-1)), Value::F32(255.0));
        assert_eq!(cast("fptosi", "f32", "i32", Value::F32(-2.9)), i32v(-2));
        assert_eq!(cast("fptoui", "f32", "i32", Value::F32(2.9)), i32v(2));
        assert_eq!(cast("extf", "f32", "f64", Value::F32(0.5)), Value::F64(0.5));
        assert_eq!(cast("truncf", "f64", "f32", Value::F64(0.1)), Value::F32(0.1f32));
    }

    #[test]
    fn float_to_integer_saturates() {
        assert_eq!(cast("fptosi", "f32", "i8", Value::F32(1000.0)), i8v(127));
        assert_eq!(cast("fptosi", "f32", "i8", Value::F32(-1000.0)), i8v(-128));
        assert_eq!(cast("fptoui", "f32", "i8", Value::F32(1000.0)), i8v(-1));
        assert_eq!(cast("fptoui", "f32", "i8", Value::F32(-5.0)), i8v(0));
        assert_eq!(cast("fptosi", "f32", "i8", Value::F32(f32::NAN)), i8v(0));
    }

    #[test]
    fn bitcast() {
        assert_eq!(cast("bitcast", "f32", "i32", Value::F32(1.0)), i32v(0x3f800000));
        assert_eq!(cast("bitcast", "i32", "f32", i32v(0x3f800000)), Value::F32(1.0));
        assert_eq!(cast("bitcast", "f64", "i64", Value::F64(1.0)), Value::int(64, 0x3ff0000000000000));
    }

    #[test]
    fn constants_of_every_kind() {
        let src = "func.func @f() -> (i8, index, f32, f64, i1) {\n %a = arith.constant -3 : i8\n %b = arith.constant 7 : index\n\
            %c = arith.constant 1.5 : f32\n %d = arith.constant -2.25 : f64\n %e = arith.constant true\n\
            func.return %a, %b, %c, %d, %e : i8, index, f32, f64, i1\n}";
        assert_eq!(
            exec(src, "f", &[]).unwrap(),
            vec![i8v(-3), Value::index(7), Value::F32(1.5), Value::F64(-2.25), Value::boolean(true)]
        );
    }

    #[test]
    fn shaped_arithmetic_is_elementwise() {
        let src = "func.func @f() -> tensor<3xi32> {\n %a = arith.constant dense<[1, 2, 3]> : tensor<3xi32>\n\
            %b = arith.constant dense<10> : tensor<3xi32>\n %r = arith.addi %a, %b : tensor<3xi32>\n func.return %r : tensor<3xi32>\n}";
        let r = one(exec(src, "f", &[]));
        let Value::Aggregate(a) = r else { panic!() };
        assert_eq!(a.elems, vec![i32v(11), i32v(12), i32v(13)]);
        assert_eq!(a.dims, vec![3]);
    }

    #[test]
    fn shaped_select_and_compare() {
        let src = "func.func @f() -> vector<3xi32> {\n %a = arith.constant dense<[1, 5, 3]> : vector<3xi32>\n\
            %b = arith.constant dense<[4, 2, 6]> : vector<3xi32>\n %c = arith.cmpi slt, %a, %b : vector<3xi32>\n\
            %r = arith.select %c, %a, %b : vector<3xi32>\n func.return %r : vector<3xi32>\n}";
        let Value::Aggregate(a) = one(exec(src, "f", &[])) else { panic!() };
        assert_eq!(a.elems, vec![i32v(1), i32v(2), i32v(3)]);
    }

    #[test]
    fn dense_float_constants() {
        let src = "func.func @f() -> tensor<2x2xf32> {\n %a = arith.constant dense<[[1.5, 2.0], [3.0, 4.25]]> : tensor<2x2xf32>\n func.return %a : tensor<2x2xf32>\n}";
        let Value::Aggregate(a) = one(exec(src, "f", &[])) else { panic!() };
        assert_eq!(a.dims, vec![2, 2]);
        assert_eq!(a.elems, vec![Value::F32(1.5), Value::F32(2.0), Value::F32(3.0), Value::F32(4.25)]);
    }
}

mod memory {
    use super::*;

    #[test]
    fn a_buffer_sum() {
        let src = "func.func @sum(%n: index) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
            %m = memref.alloc(%n) : memref<?xi32>\n\
            scf.for %i = %c0 to %n step %c1 {\n %v = arith.index_cast %i : index to i32\n memref.store %v, %m[%i] : memref<?xi32>\n }\n\
            %z = arith.constant 0 : i32\n\
            %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i32) {\n %x = memref.load %m[%i] : memref<?xi32>\n\
            %next = arith.addi %acc, %x : i32\n scf.yield %next : i32\n }\n memref.dealloc %m : memref<?xi32>\n func.return %s : i32\n}";
        assert_eq!(one(exec(src, "sum", &[Value::index(10)])), i32v(45));
    }

    #[test]
    fn a_matrix() {
        let src = "func.func @f() -> f32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %v = arith.constant 7.5 : f32\n\
            %m = memref.alloc() : memref<2x3xf32>\n memref.store %v, %m[%c1, %c0] : memref<2x3xf32>\n\
            %x = memref.load %m[%c1, %c0] : memref<2x3xf32>\n %y = memref.load %m[%c0, %c0] : memref<2x3xf32>\n\
            %r = arith.addf %x, %y : f32\n func.return %r : f32\n}";
        assert_eq!(one(exec(src, "f", &[])), Value::F32(7.5));
    }

    #[test]
    fn memory_starts_zeroed() {
        let src = "func.func @f() -> i32 {\n %c0 = arith.constant 0 : index\n %m = memref.alloc() : memref<4xi32>\n %x = memref.load %m[%c0] : memref<4xi32>\n func.return %x : i32\n}";
        assert_eq!(one(exec(src, "f", &[])), i32v(0));
    }

    #[test]
    fn views_share_their_buffer() {
        let src = "func.func @f() -> i32 {\n %c1 = arith.constant 1 : index\n %v = arith.constant 9 : i32\n\
            %m = memref.alloc() : memref<4xi32>\n %d = memref.cast %m : memref<4xi32> to memref<?xi32>\n\
            memref.store %v, %d[%c1] : memref<?xi32>\n %x = memref.load %m[%c1] : memref<4xi32>\n func.return %x : i32\n}";
        assert_eq!(one(exec(src, "f", &[])), i32v(9));
    }

    #[test]
    fn copy() {
        let src = "func.func @f() -> i32 {\n %c2 = arith.constant 2 : index\n %v = arith.constant 5 : i32\n\
            %a = memref.alloc() : memref<4xi32>\n %b = memref.alloc() : memref<4xi32>\n memref.store %v, %a[%c2] : memref<4xi32>\n\
            memref.copy %a, %b : memref<4xi32> to memref<4xi32>\n %x = memref.load %b[%c2] : memref<4xi32>\n func.return %x : i32\n}";
        assert_eq!(one(exec(src, "f", &[])), i32v(5));
    }

    #[test]
    fn dim_reports_the_runtime_size() {
        let src = "func.func @f(%n: index) -> index {\n %c0 = arith.constant 0 : index\n %m = memref.alloc(%n) : memref<?xf32>\n %d = memref.dim %m, %c0 : memref<?xf32>\n func.return %d : index\n}";
        assert_eq!(one(exec(src, "f", &[Value::index(12)])), Value::index(12));
    }

    #[test]
    fn out_of_bounds_traps() {
        let src = "func.func @f(%i: index) -> i32 {\n %m = memref.alloc() : memref<4xi32>\n %x = memref.load %m[%i] : memref<4xi32>\n func.return %x : i32\n}";
        assert_eq!(exec(src, "f", &[Value::index(4)]), Err(Trap::OutOfBounds { index: 4, size: 4 }));
        assert!(matches!(exec(src, "f", &[Value::index(-1)]), Err(Trap::OutOfBounds { .. })));
        assert_eq!(one(exec(src, "f", &[Value::index(3)])), i32v(0));
    }

    #[test]
    fn use_after_free_traps() {
        let src = "func.func @f() -> i32 {\n %c0 = arith.constant 0 : index\n %m = memref.alloc() : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n\
            %x = memref.load %m[%c0] : memref<4xi32>\n func.return %x : i32\n}";
        assert_eq!(exec(src, "f", &[]), Err(Trap::UseAfterFree));
        let src = "func.func @g() {\n %m = memref.alloc() : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n func.return\n}";
        assert_eq!(exec(src, "g", &[]), Err(Trap::UseAfterFree));
    }

    #[test]
    fn a_cast_to_the_wrong_shape_traps() {
        let src = "func.func @f(%n: index) {\n %m = memref.alloc(%n) : memref<?xi32>\n %c = memref.cast %m : memref<?xi32> to memref<4xi32>\n func.return\n}";
        assert!(exec(src, "f", &[Value::index(4)]).is_ok());
        assert!(matches!(exec(src, "f", &[Value::index(5)]), Err(Trap::Type(_))));
    }

    #[test]
    fn tensors_are_values() {
        let src = "func.func @f() -> (f32, f32) {\n %c0 = arith.constant 0 : index\n %v = arith.constant 3.0 : f32\n\
            %t = tensor.empty() : tensor<2xf32>\n %u = tensor.insert %v into %t[%c0] : tensor<2xf32>\n\
            %old = tensor.extract %t[%c0] : tensor<2xf32>\n %new = tensor.extract %u[%c0] : tensor<2xf32>\n func.return %old, %new : f32, f32\n}";
        assert_eq!(exec(src, "f", &[]).unwrap(), vec![Value::F32(0.0), Value::F32(3.0)]);
    }

    #[test]
    fn tensor_construction() {
        let src = "func.func @f(%v: i32) -> (tensor<3xi32>, tensor<2xi32>, index) {\n %c0 = arith.constant 0 : index\n\
            %a = tensor.splat %v : tensor<3xi32>\n %b = tensor.from_elements %v, %v : tensor<2xi32>\n\
            %n = arith.constant 5 : index\n %d = tensor.empty(%n) : tensor<?xi32>\n %k = tensor.dim %d, %c0 : tensor<?xi32>\n\
            func.return %a, %b, %k : tensor<3xi32>, tensor<2xi32>, index\n}";
        let out = exec(src, "f", &[i32v(7)]).unwrap();
        let Value::Aggregate(a) = &out[0] else { panic!() };
        assert_eq!(a.elems, vec![i32v(7); 3]);
        let Value::Aggregate(b) = &out[1] else { panic!() };
        assert_eq!(b.elems, vec![i32v(7); 2]);
        assert_eq!(out[2], Value::index(5));
    }

    #[test]
    fn tensor_bounds() {
        let src = "func.func @f(%i: index) -> i32 {\n %t = tensor.empty() : tensor<3xi32>\n %x = tensor.extract %t[%i] : tensor<3xi32>\n func.return %x : i32\n}";
        assert_eq!(exec(src, "f", &[Value::index(3)]), Err(Trap::OutOfBounds { index: 3, size: 3 }));
    }
}

mod generics {
    use super::*;

    const DOUBLE: &str = "func.func @double<T: integer>(%a: T) -> T {\n %r = arith.addi %a, %a : T\n func.return %r : T\n}\n";

    #[test]
    fn a_generic_function_runs_on_whatever_it_is_given() {
        assert_eq!(one(exec(DOUBLE, "double", &[i32v(21)])), i32v(42));
        assert_eq!(one(exec(DOUBLE, "double", &[Value::int(8, 100)])), Value::int(8, -56));
        assert_eq!(one(exec(DOUBLE, "double", &[Value::int(64, 1 << 40)])), Value::int(64, 1 << 41));
    }

    #[test]
    fn called_with_different_types() {
        let src = format!(
            "{DOUBLE}func.func @main(%a: i32, %b: i64) -> (i32, i64) {{\n %x = func.call @double(%a) : (i32) -> i32\n\
             %y = func.call @double<i64>(%b) : (i64) -> i64\n func.return %x, %y : i32, i64\n}}"
        );
        assert_eq!(exec(&src, "main", &[i32v(1), Value::int(64, 2)]).unwrap(), vec![i32v(2), Value::int(64, 4)]);
    }

    #[test]
    fn generic_calls_generic() {
        let src = format!(
            "{DOUBLE}func.func @quad<U: integer>(%a: U) -> U {{\n %x = func.call @double<U>(%a) : (U) -> U\n\
             %y = func.call @double<U>(%x) : (U) -> U\n func.return %y : U\n}}"
        );
        assert_eq!(one(exec(&src, "quad", &[i32v(5)])), i32v(20));
    }

    #[test]
    fn shaped_generics() {
        let src = "func.func @twice<T: type, N: index>(%a: tensor<NxT>) -> tensor<NxT> {\n func.return %a : tensor<NxT>\n}\n\
            func.func @main() -> tensor<2xi32> {\n %t = arith.constant dense<[1, 2]> : tensor<2xi32>\n\
            %r = func.call @twice(%t) : (tensor<2xi32>) -> tensor<2xi32>\n func.return %r : tensor<2xi32>\n}";
        let Value::Aggregate(a) = one(exec(src, "main", &[])) else { panic!() };
        assert_eq!(a.elems, vec![i32v(1), i32v(2)]);
    }
}

mod limits {
    use super::*;

    #[test]
    fn unknown_function() {
        assert_eq!(exec("func.func @f() {\n func.return\n}", "g", &[]), Err(Trap::UnknownFunction("g".into())));
    }

    #[test]
    fn wrong_argument_count() {
        let src = "func.func @f(%a: i32) {\n func.return\n}";
        assert!(matches!(exec(src, "f", &[]), Err(Trap::BadArgs(_))));
        assert!(matches!(exec(src, "f", &[i32v(1), i32v(2)]), Err(Trap::BadArgs(_))));
    }

    #[test]
    fn running_out_of_fuel() {
        let src = "func.func @spin() {\n cf.br ^loop\n ^loop:\n cf.br ^loop\n}";
        assert_eq!(exec_fuel(src, "spin", &[], 1000), Err(Trap::FuelExhausted));
    }

    #[test]
    fn enough_fuel_finishes() {
        let src = "func.func @f() -> i32 {\n %c = arith.constant 1 : i32\n func.return %c : i32\n}";
        assert_eq!(one(exec_fuel(src, "f", &[], 5)), i32v(1));
        assert_eq!(exec_fuel(src, "f", &[], 1), Err(Trap::FuelExhausted));
    }

    #[test]
    fn unbounded_recursion() {
        let src = "func.func @f() {\n func.call @f() : () -> ()\n func.return\n}";
        assert_eq!(exec(src, "f", &[]), Err(Trap::StackOverflow));
    }

    #[test]
    fn calling_a_declaration() {
        let src = "func.func private @ext(i32) -> i32\nfunc.func @f(%a: i32) -> i32 {\n %r = func.call @ext(%a) : (i32) -> i32\n func.return %r : i32\n}";
        assert!(matches!(exec(src, "f", &[i32v(1)]), Err(Trap::Unsupported(_))));
    }

    #[test]
    fn an_op_it_does_not_run() {
        let src = "func.func @f() {\n \"d.mystery\"() : () -> ()\n func.return\n}";
        assert!(matches!(exec(src, "f", &[]), Err(Trap::Unsupported(_))));
    }

    #[test]
    fn values_print_readably() {
        assert_eq!(i32v(-3).to_string(), "-3 : i32");
        assert_eq!(Value::boolean(true).to_string(), "true : i1");
        assert_eq!(Value::F32(1.5).to_string(), "1.5 : f32");
        assert_eq!(Value::index(4).to_string(), "4 : i64");
    }
}

mod affine {
    use super::*;

    #[test]
    fn apply_evaluates_the_map() {
        let src = "func.func @f(%i: index, %j: index, %n: index) -> index {\n\
            %a = affine.apply #affine.map<(d0, d1)[s0] -> (d0 * 4 + d1 + s0)>(%i, %j)[%n]\n func.return %a : index\n}";
        assert_eq!(
            one(exec(src, "f", &[Value::index(2), Value::index(3), Value::index(100)])),
            Value::index(111)
        );
    }

    #[test]
    fn floordiv_and_mod_follow_the_affine_definition() {
        let src = "func.func @f(%i: index) -> (index, index) {\n\
            %a = affine.apply #affine.map<(d0) -> (d0 floordiv 4)>(%i)\n %b = affine.apply #affine.map<(d0) -> (d0 mod 4)>(%i)\n func.return %a, %b : index, index\n}";
        assert_eq!(exec(src, "f", &[Value::index(-5)]).unwrap(), vec![Value::index(-2), Value::index(3)]);
    }

    #[test]
    fn a_constant_bound_loop() {
        let src = "func.func @sum() -> index {\n %m = memref.alloc() : memref<1xindex>\n %z = arith.constant 0 : index\n memref.store %z, %m[%z] : memref<1xindex>\n\
            affine.for %k = 0 to 10 step 3 {\n %c0 = arith.constant 0 : index\n %acc = memref.load %m[%c0] : memref<1xindex>\n %n = arith.addi %acc, %k : index\n memref.store %n, %m[%c0] : memref<1xindex>\n }\n\
            %r = memref.load %m[%z] : memref<1xindex>\n func.return %r : index\n}";
        // 0 + 3 + 6 + 9
        assert_eq!(one(exec(src, "sum", &[])), Value::index(18));
    }

    #[test]
    fn value_bounds() {
        let src = "func.func @count(%lo: index, %hi: index) -> index {\n %m = memref.alloc() : memref<1xindex>\n %z = arith.constant 0 : index\n %one = arith.constant 1 : index\n\
            affine.for %k = %lo to %hi {\n %acc = memref.load %m[%z] : memref<1xindex>\n %n = arith.addi %acc, %one : index\n memref.store %n, %m[%z] : memref<1xindex>\n }\n\
            %r = memref.load %m[%z] : memref<1xindex>\n func.return %r : index\n}";
        assert_eq!(one(exec(src, "count", &[Value::index(3), Value::index(10)])), Value::index(7));
        assert_eq!(one(exec(src, "count", &[Value::index(10), Value::index(3)])), Value::index(0));
    }

    #[test]
    fn a_matrix_filled_by_nested_loops() {
        let src = "func.func @f() -> index {\n %m = memref.alloc() : memref<3x4xindex>\n\
            affine.for %i = 0 to 3 {\n affine.for %j = 0 to 4 {\n %v = affine.apply #affine.map<(d0, d1) -> (d0 * 10 + d1)>(%i, %j)\n memref.store %v, %m[%i, %j] : memref<3x4xindex>\n }\n }\n\
            %a = arith.constant 2 : index\n %b = arith.constant 3 : index\n %r = memref.load %m[%a, %b] : memref<3x4xindex>\n func.return %r : index\n}";
        assert_eq!(one(exec(src, "f", &[])), Value::index(23));
    }
}
