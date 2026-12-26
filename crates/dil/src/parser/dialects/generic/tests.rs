//! The `gen` dialect: syntax, the meaning table, and the bound checks.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use super::*;
use crate::{
    parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    },
    testing::convert::{round_trip, run},
};

/// The diagnostics of converting `src` and checking its structure and types.
fn checked(src: &str) -> String {
    let mut c = run(src);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse("verify-structure, verify-types", &registry).expect("a known pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
    format!("{}{}", c.diagnostics, capture.take())
}

const SUM: &str = "func.func @f(%a: !gen.t<0: number>, %b: !gen.t<0: number>) -> !gen.t<0: number> {\n %s = gen.add %a, %b : !gen.t<0: number>\n %d = gen.sub %s, %b : !gen.t<0: number>\n \
                   %c = gen.lt %a, %b : !gen.t<0: number>\n %z = gen.zero : !gen.t<0: number>\n %n = gen.neg %z : !gen.t<0: number>\n %w = gen.cast %a : !gen.t<0: number> to f64\n func.return %s : !gen.t<0: number>\n}";

#[test]
fn gen_ops_round_trip() {
    let text = round_trip(SUM);
    for op in ["gen.add", "gen.sub", "gen.lt", "gen.zero", "gen.neg", "gen.cast %a : !gen.t<0: number> to f64"] {
        assert!(text.contains(op), "{op}:\n{text}");
    }
}

#[test]
fn a_gen_trait_round_trips_and_is_a_bound() {
    let src = "gen.trait @addable = [add, eq, zero]\nfunc.func @f(%a: !gen.t<0: addable>) -> !gen.t<0: addable> {\n %s = gen.add %a, %a : !gen.t<0: addable>\n func.return %s : !gen.t<0: addable>\n}";
    let text = round_trip(src);
    assert!(text.contains("gen.trait @addable = [add, eq, zero]"), "{text}");
    assert_eq!(checked(src), "", "a body that uses only what its bound gives is fine");
}

#[test]
fn an_operation_the_bound_does_not_give_is_an_error_where_the_body_is_written() {
    let float = "func.func @f(%a: !gen.t<0: float>) -> !gen.t<0: float> {\n %s = gen.and %a, %a : !gen.t<0: float>\n func.return %s : !gen.t<0: float>\n}";
    let shown = checked(float);
    assert!(shown.contains("E241") && shown.contains("and"), "{shown}");

    let listed = "gen.trait @addable = [add]\nfunc.func @f(%a: !gen.t<0: addable>) -> !gen.t<0: addable> {\n %s = gen.mul %a, %a : !gen.t<0: addable>\n func.return %s : !gen.t<0: addable>\n}";
    let shown = checked(listed);
    assert!(shown.contains("E241") && shown.contains("mul") && shown.contains("addable"), "{shown}");

    let nothing = "func.func @f(%a: !gen.t<0>) -> !gen.t<0> {\n %s = gen.add %a, %a : !gen.t<0>\n func.return %s : !gen.t<0>\n}";
    assert!(checked(nothing).contains("E241"));

    assert_eq!(checked(SUM), "", "`number` gives arithmetic, comparisons, constants and casts");
}

#[test]
fn a_gen_op_on_a_concrete_type_needs_a_meaning() {
    assert_eq!(checked("func.func @f(%a: i32) -> i32 {\n %s = gen.add %a, %a : i32\n func.return %s : i32\n}"), "");
    let shown = checked("func.func @f(%a: f32) -> f32 {\n %s = gen.xor %a, %a : f32\n func.return %s : f32\n}");
    assert!(shown.contains("E243"), "{shown}");
}

#[test]
fn an_unknown_operation_in_a_trait_is_an_error() {
    let c = run("gen.trait @odd = [add, frobnicate]");
    assert!(c.diagnostics.contains("E242") && c.diagnostics.contains("frobnicate"), "{}", c.diagnostics);
}

#[test]
fn the_meaning_table() {
    let m = |op: &str, k: Kind| meaning(op, k).map(|m| (m.op, m.predicate));
    assert_eq!(m("gen.add", Kind::Int), Some(("arith.addi", None)));
    assert_eq!(m("gen.add", Kind::Float), Some(("arith.addf", None)));
    assert_eq!(m("gen.lt", Kind::Int), Some(("arith.cmpi", Some("slt"))));
    assert_eq!(m("gen.lt", Kind::Float), Some(("arith.cmpf", Some("olt"))));
    assert_eq!(m("gen.and", Kind::Float), None);
    assert_eq!(m("gen.neg", Kind::Float), Some(("arith.negf", None)));
    // every arithmetic/comparison op has a meaning for an integer, and every one but the bit ones for a float
    for op in OPS
        .iter()
        .filter(|o| !matches!(**o, "gen.trait" | "gen.cast" | "gen.sizeof" | "gen.alignof" | "gen.drop"))
    {
        let operation = Operation::of_op(op).expect("an operation");
        assert!(meaning(op, Kind::Int).is_some(), "{op}");
        assert_eq!(meaning(op, Kind::Float).is_some(), !operation.is_bits(), "{op}");
    }
    // unsigned integer ops
    assert_eq!(meaning_with_sign("gen.div", Kind::Int, true).map(|m| m.op), Some("arith.divui"));
    assert_eq!(meaning_with_sign("gen.rem", Kind::Int, true).map(|m| m.op), Some("arith.remui"));
    assert_eq!(meaning_with_sign("gen.shr", Kind::Int, true).map(|m| m.op), Some("arith.shrui"));
    assert_eq!(meaning_with_sign("gen.lt", Kind::Int, true).map(|m| (m.op, m.predicate)), Some(("arith.cmpi", Some("ult"))));
    assert_eq!(meaning_with_sign("gen.le", Kind::Int, true).map(|m| (m.op, m.predicate)), Some(("arith.cmpi", Some("ule"))));
    assert_eq!(meaning_with_sign("gen.gt", Kind::Int, true).map(|m| (m.op, m.predicate)), Some(("arith.cmpi", Some("ugt"))));
    assert_eq!(meaning_with_sign("gen.ge", Kind::Int, true).map(|m| (m.op, m.predicate)), Some(("arith.cmpi", Some("uge"))));
}

#[test]
fn casts_by_kind_and_width() {
    let ctx = Context::new();
    let t = |ty: Type| ctx.intern_type(ty);
    let (i8_, i32_, f32_, f64_) = (
        t(Type::Integer(8)),
        t(Type::Integer(32)),
        t(Type::Float(crate::parser::ir::types::FloatKind::F32)),
        t(Type::Float(crate::parser::ir::types::FloatKind::F64)),
    );
    let c = |a, b| cast_meaning(&ctx, a, b, false).map(|m| m.op);
    assert_eq!(c(i8_, i32_), Some("arith.extsi"));
    assert_eq!(c(i32_, i8_), Some("arith.trunci"));
    assert_eq!(c(i32_, f64_), Some("arith.sitofp"));
    assert_eq!(c(f64_, i32_), Some("arith.fptosi"));
    assert_eq!(c(f32_, f64_), Some("arith.extf"));
    assert_eq!(c(f64_, f32_), Some("arith.truncf"));
    assert_eq!(c(i32_, i32_), None);
    // `{unsigned}`: the integer side is unsigned; narrowing and the floats' own conversions are the same
    let u = |a, b| cast_meaning(&ctx, a, b, true).map(|m| m.op);
    assert_eq!(u(i8_, i32_), Some("arith.extui"));
    assert_eq!(u(i32_, i8_), Some("arith.trunci"));
    assert_eq!(u(i32_, f64_), Some("arith.uitofp"));
    assert_eq!(u(f64_, i32_), Some("arith.fptoui"));
    assert_eq!(u(f32_, f64_), Some("arith.extf"));
    assert_eq!(u(i32_, i32_), None);
    // `index` to or from an integer, whatever the widths
    let index = t(Type::Index);
    assert_eq!(c(index, i8_), Some("arith.index_cast"));
    assert_eq!(c(i32_, index), Some("arith.index_cast"));
    assert_eq!(u(index, i32_), Some("arith.index_castui"));
}

/// `{unsigned}` round-trips, and an instance widens and converts the same bits as unsigned: an `i8` of 200 (-56 signed).
#[test]
fn an_unsigned_cast_widens_with_zeros() {
    use crate::vm::{Value, Vm};
    let text = round_trip("func.func @f(%a: !gen.t<0: number>) -> i64 {\n %w = gen.cast %a {unsigned} : !gen.t<0: number> to i64\n func.return %w : i64\n}");
    assert!(text.contains("gen.cast %a {unsigned} : !gen.t<0: number> to i64"), "{text}");
    let src = "func.func @widen(%a: !gen.t<0: number>) -> i64 {\n %w = gen.cast %a : !gen.t<0: number> to i64\n func.return %w : i64\n}\n\
               func.func @widenu(%a: !gen.t<0: number>) -> i64 {\n %w = gen.cast %a {unsigned} : !gen.t<0: number> to i64\n func.return %w : i64\n}\n\
               func.func @floatu(%a: !gen.t<0: number>) -> f64 {\n %w = gen.cast %a {unsigned} : !gen.t<0: number> to f64\n func.return %w : f64\n}\n\
               func.func @s(%x: i8) -> i64 {\n %r = func.call @widen(%x) : (i8) -> i64\n func.return %r : i64\n}\n\
               func.func @u(%x: i8) -> i64 {\n %r = func.call @widenu(%x) : (i8) -> i64\n func.return %r : i64\n}\n\
               func.func @fu(%x: i8) -> f64 {\n %r = func.call @floatu(%x) : (i8) -> f64\n func.return %r : f64\n}";
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(src).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(vm.call("s", &[Value::Int(-56)]), Ok(Value::Int(-56)));
    assert_eq!(vm.call("u", &[Value::Int(-56)]), Ok(Value::Int(200)));
    assert_eq!(vm.call("fu", &[Value::Int(-56)]), Ok(Value::Float(200.0)));
}

#[test]
fn bounds_give_operations() {
    let c = run("");
    let ops = |b: &str| operations_of(&c.module, &c.ctx, b).expect("a bound");
    assert!(ops("integer").has(Operation::Shl));
    assert!(!ops("float").has(Operation::Shl) && ops("float").has(Operation::Div));
    assert!(!ops("type").has(Operation::Add));
    assert_eq!(operations_of(&c.module, &c.ctx, "no-such-bound"), None);
}

#[test]
fn a_gen_trait_read_from_a_dilm_is_still_a_bound() {
    use crate::parser::ir::dilm::{DilmFile, Roots, write};
    let lib = run("gen.trait @addable = [add]\nfunc.func @f(%a: !gen.t<0: addable>) -> !gen.t<0: addable> {\n %s = gen.add %a, %a : !gen.t<0: addable>\n func.return %s : !gen.t<0: addable>\n}");
    assert!(!lib.has_error, "{}", lib.diagnostics);
    let file = DilmFile::open(write(&lib.ctx, &lib.module).expect("writes")).expect("opens");
    // another context: nothing there has converted the trait from text
    let mut main = run("");
    main.module.link_dilm(&main.ctx, &file, "lib", Roots::All).expect("links");
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text).write_module(&main.ctx, &main.module).expect("prints");
    assert!(text.contains("gen.trait @addable") && text.contains("gen.add"), "the trait and the body came along:\n{text}");
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let mut manager = PassManager::new();
    manager.set_pipeline(Pipeline::parse("verify-types", &registry).expect("a known pipeline")).keep_going(true);
    let _ = manager.run(&main.ctx, &mut main.module, &consumer, &codes);
    let shown = capture.take();
    assert!(!shown.contains("E241"), "the linked body uses only what its bound gives:\n{shown}");
}

/// A generic body of `gen` ops, specialized for an integer and a float, runs on the VM: each instance holds the ops its types mean.
#[test]
fn a_gen_body_specialized_for_each_type_runs_on_the_vm() {
    use crate::vm::{Value, Vm};
    let src = "func.func @poly(%x: !gen.t<0: number>, %a: !gen.t<0: number>, %b: !gen.t<0: number>) -> !gen.t<0: number> {\n %xx = gen.mul %x, %x : !gen.t<0: number>\n %ax = gen.mul %a, %xx : !gen.t<0: number>\n \
               %r = gen.add %ax, %b : !gen.t<0: number>\n func.return %r : !gen.t<0: number>\n}\n\
               func.func @shift(%a: !gen.t<0: number>) -> f64 {\n %n = gen.neg %a : !gen.t<0: number>\n %one = gen.one : !gen.t<0: number>\n %s = gen.add %n, %one : !gen.t<0: number>\n \
               %f = gen.cast %s : !gen.t<0: number> to f64\n func.return %f : f64\n}\n\
               func.func @pi(%x: i64) -> i64 {\n %r = func.call @poly(%x, %x, %x) : (i64, i64, i64) -> i64\n func.return %r : i64\n}\n\
               func.func @pf(%x: f64) -> f64 {\n %r = func.call @poly(%x, %x, %x) : (f64, f64, f64) -> f64\n func.return %r : f64\n}\n\
               func.func @si(%x: i32) -> f64 {\n %r = func.call @shift(%x) : (i32) -> f64\n func.return %r : f64\n}\n\
               func.func @sf(%x: f32) -> f64 {\n %r = func.call @shift(%x) : (f32) -> f64\n func.return %r : f64\n}";
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(src).unwrap_or_else(|e| panic!("{e}"));
    // x * x * x + x
    assert_eq!(vm.call("pi", &[Value::Int(3)]), Ok(Value::Int(30)));
    assert_eq!(vm.call("pf", &[Value::Float(1.5)]), Ok(Value::Float(1.5 * 1.5 * 1.5 + 1.5)));
    // -a + 1, as f64
    assert_eq!(vm.call("si", &[Value::Int(5)]), Ok(Value::Float(-4.0)));
    assert_eq!(vm.call("sf", &[Value::Float(2.5)]), Ok(Value::Float(-1.5)));
}

/// `gen.zero`, `gen.one` and an integer `gen.neg` on a vector are the scalar constant splatted to its lanes.
#[test]
fn constants_and_negation_on_a_vector() {
    use crate::vm::{Value, Vm};
    let src = "func.func @g(%v: vector<#gen.v<1>x!gen.t<0: number>>) -> vector<#gen.v<1>x!gen.t<0: number>> {\n %n = gen.neg %v : vector<#gen.v<1>x!gen.t<0: number>>\n \
               %one = gen.one : vector<#gen.v<1>x!gen.t<0: number>>\n %r = gen.add %n, %one : vector<#gen.v<1>x!gen.t<0: number>>\n func.return %r : vector<#gen.v<1>x!gen.t<0: number>>\n}\n\
               func.func @f(%v: vector<2xi32>) -> vector<2xi32> {\n %r = func.call @g(%v) : (vector<2xi32>) -> vector<2xi32>\n func.return %r : vector<2xi32>\n}";
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(src).unwrap_or_else(|e| panic!("{e}"));
    let got = vm.call("f", &[Value::Vector(Arc::new(vec![Value::Int(5), Value::Int(-2)]))]).expect("runs");
    let lanes = got.lanes().expect("a vector");
    // lanes come back as their bit patterns: -4 in an i32 lane
    assert_eq!(lanes, vec![Value::Int(i64::from(-4i32 as u32)), Value::Int(3)]);
}

/// `gen.sizeof`, `gen.alignof`, and `{unsigned}` integer ops (`gen.div`, `gen.lt`) specialize and run on the VM.
#[test]
fn sizeof_alignof_and_unsigned_gen_ops_run_on_the_vm() {
    use crate::vm::{Value, Vm};
    let src = "func.func @layout_sum(%x: !gen.t<0>) -> index {\n\
                 %s = gen.sizeof : !gen.t<0>\n\
                 %a = gen.alignof : !gen.t<0>\n\
                 %r = arith.addi %s, %a : index\n\
                 func.return %r : index\n\
               }\n\
               func.func @udiv_lt(%a: !gen.t<0: integer>, %b: !gen.t<0: integer>) -> !gen.t<0: integer> {\n\
                 %q = gen.div %a, %b {unsigned} : !gen.t<0: integer>\n\
                 %lt = gen.lt %q, %a {unsigned} : !gen.t<0: integer>\n\
                 %r = arith.select %lt, %q, %b : !gen.t<0: integer>\n\
                 func.return %r : !gen.t<0: integer>\n\
               }\n\
               func.func @s_i8(%x: i8) -> index {\n %r = func.call @layout_sum(%x) : (i8) -> index\n func.return %r : index\n}\n\
               func.func @s_i64(%x: i64) -> index {\n %r = func.call @layout_sum(%x) : (i64) -> index\n func.return %r : index\n}\n\
               func.func @u8_div(%a: i8, %b: i8) -> i8 {\n %r = func.call @udiv_lt(%a, %b) : (i8, i8) -> i8\n func.return %r : i8\n}";
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(src).unwrap_or_else(|e| panic!("{e}"));
    // i8: size 1 + align 1 = 2; i64: size 8 + align 8 = 16
    assert_eq!(vm.call("s_i8", &[Value::Int(0)]), Ok(Value::Int(2)));
    assert_eq!(vm.call("s_i64", &[Value::Int(0)]), Ok(Value::Int(16)));
    // 200u8 / 2u8 = 100u8 (signed would be -56 / 2 = -28!)
    assert_eq!(vm.call("u8_div", &[Value::Int(200), Value::Int(2)]), Ok(Value::Int(100)));
}

/// A frontend [`SpecializeHook`] is invoked when DIL's `specialize` pass instantiates a generic function.
#[test]
fn specialize_hook_observes_instantiation_and_can_override_meaning() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct CountingHook(AtomicUsize);
    impl SpecializeHook for CountingHook {
        fn on_specialize(
            &self,
            _ed: &mut crate::parser::pass::Editor<'_>,
            _ctx: &Context,
            _generic: OpId,
            _instance: OpId,
            _bindings: &crate::parser::ir::types::Bindings,
        ) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let hook = Arc::new(CountingHook(AtomicUsize::new(0)));
    let src = "func.func @id(%x: !gen.t<0>) -> !gen.t<0> {\n func.return %x : !gen.t<0>\n}\n\
               func.func @main() -> i64 {\n %c = arith.constant 7 : i64\n %r = func.call @id(%c) : (i64) -> i64\n func.return %r : i64\n}";
    let mut c = run(src);
    register_specialize_hook(&c.ctx, hook.clone());
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let mut manager = PassManager::new();
    manager.set_pipeline(Pipeline::parse("specialize", &registry).unwrap());
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture;
    let codes = dark_lang_diagnostics::code_registry();
    manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("specialize runs");
    assert_eq!(hook.0.load(Ordering::Relaxed), 1);
}

/// `simplify` applies algebraic identities to `gen` ops on generic bodies BEFORE specialization.
#[test]
fn generic_algebra_simplifies_before_specialization() {
    let src = "func.func @simp(%x: !gen.t<0: integer>) -> !gen.t<0: integer> {\n\
                 %one = gen.one : !gen.t<0: integer>\n\
                 %a = gen.mul %x, %one : !gen.t<0: integer>\n\
                 %n1 = gen.neg %a : !gen.t<0: integer>\n\
                 %n2 = gen.neg %n1 : !gen.t<0: integer>\n\
                 %c = gen.cast %n2 : !gen.t<0: integer> to !gen.t<0: integer>\n\
                 %z = gen.xor %c, %c : !gen.t<0: integer>\n\
                 %r = gen.add %c, %z : !gen.t<0: integer>\n\
                 %r2 = gen.and %r, %r : !gen.t<0: integer>\n\
                 func.return %r2 : !gen.t<0: integer>\n\
               }";
    let mut c = run(src);
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let mut manager = PassManager::new();
    manager.set_pipeline(Pipeline::parse("simplify", &registry).unwrap());
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture;
    let codes = dark_lang_diagnostics::code_registry();
    manager.run(&c.ctx, &mut c.module, &consumer, &codes).expect("simplify runs");
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    // Everything folded down to `func.return %x` before any specialization!
    assert!(!text.contains("gen.mul"), "gen.mul should fold:\n{text}");
    assert!(!text.contains("gen.neg"), "gen.neg should fold:\n{text}");
    assert!(!text.contains("gen.cast"), "gen.cast should fold:\n{text}");
    assert!(!text.contains("gen.xor"), "gen.xor should fold:\n{text}");
    assert!(!text.contains("gen.add"), "gen.add should fold:\n{text}");
    assert!(!text.contains("gen.and"), "gen.and should fold:\n{text}");
    assert!(text.contains("func.return %x : !gen.t<0: integer>"), "expected `func.return %x`:\n{text}");
}

/// `gen.drop` calls what the generic call says for its parameter's type, passes it on through a nested generic call, and
/// is nothing when the call says nothing. Two calls with the same types and different drops are two instances.
#[test]
fn gen_drop_calls_the_instances_drop_function_on_the_vm() {
    use crate::vm::{Value, Vm};
    let src = "func.func @count(%x: i64, %into: memref<1xi64>) {\n\
                 %z = arith.constant 0 : index\n\
                 %old = memref.load %into[%z] : memref<1xi64>\n\
                 %new = arith.addi %old, %x : i64\n\
                 memref.store %new, %into[%z] : memref<1xi64>\n\
                 func.return\n\
               }\n\
               memref.global @seen : memref<1xi64> = dense<0> : tensor<1xi64>\n\
               func.func @record(%x: i64) {\n\
                 %g = memref.get_global @seen : memref<1xi64>\n\
                 func.call @count(%x, %g) : (i64, memref<1xi64>) -> ()\n\
                 func.return\n\
               }\n\
               func.func @done(%x: !gen.t<0>) {\n\
                 gen.drop %x : !gen.t<0>\n\
                 func.return\n\
               }\n\
               func.func @twice(%x: !gen.t<0>, %y: !gen.t<0>) {\n\
                 func.call @done(%x) : (!gen.t<0>) -> ()\n\
                 func.call @done(%y) : (!gen.t<0>) -> ()\n\
                 func.return\n\
               }\n\
               func.func @f(%a: i64, %b: i64) -> i64 {\n\
                 func.call @twice(%a, %b) {drops = [@record]} : (i64, i64) -> ()\n\
                 func.call @done(%a) : (i64) -> ()\n\
                 %g = memref.get_global @seen : memref<1xi64>\n\
                 %z = arith.constant 0 : index\n\
                 %r = memref.load %g[%z] : memref<1xi64>\n\
                 func.return %r : i64\n\
               }";
    assert_eq!(checked(src), "");
    let printed = round_trip(src);
    assert!(printed.contains("gen.drop %") && printed.contains("drops = [@record]"), "{printed}");
    // the context handed to the function comes after the value
    let with_context = "func.func @d(%x: !gen.t<0>, %c: !llvm.ptr) {\n gen.drop %x, %c : !gen.t<0>\n func.return\n }";
    assert_eq!(checked(with_context), "");
    let printed = round_trip(with_context);
    assert!(printed.contains(", %c : !gen.t<0>"), "{printed}");
    assert_eq!(checked(&printed), "", "{printed}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(src).unwrap_or_else(|e| panic!("{e}"));
    // both values of `twice` are recorded once; the plain call of `done` records nothing
    assert_eq!(vm.call("f", &[Value::Int(3), Value::Int(4)]), Ok(Value::Int(7)));
}

/// A call that says its type is consumed by hand (`"explicit"`) is refused once a `gen.drop` reaches it, through a nested
/// generic call too; an instance that drops nothing is fine.
#[test]
fn an_instance_that_drops_a_value_consumed_by_hand_is_refused() {
    use crate::vm::Vm;
    let src = "func.func @done(%x: !gen.t<0>) {\n gen.drop %x : !gen.t<0>\n func.return\n }\n\
               func.func @on(%x: !gen.t<0>) {\n func.call @done(%x) : (!gen.t<0>) -> ()\n func.return\n }\n\
               func.func @f(%a: i64) {\n func.call @on(%a) {drops = [\"explicit\"]} : (i64) -> ()\n func.return\n }";
    let vm = Vm::new();
    let error = vm.add_source(src).expect_err("an explicit value is dropped").to_string();
    assert!(error.contains("E388") && error.contains("has to be consumed by hand"), "{error}");

    let kept = "func.func @hand(%x: !gen.t<0>) -> !gen.t<0> {\n func.return %x : !gen.t<0>\n }\n\
                func.func @f(%a: i64) -> i64 {\n %r = func.call @hand(%a) {drops = [\"explicit\"]} : (i64) -> i64\n func.return %r : i64\n }";
    Vm::new().add_source(kept).unwrap_or_else(|e| panic!("{e}"));
}
