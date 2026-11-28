//! A program made of several modules (`Module::absorb_module`) runs in the VM and natively with the same answers.

use std::{sync::Arc, time::Duration};

use dark_lang_common::runtime::Runtime;
use dark_lang_dil::{
    builder::{ArithOps, Builder},
    parser::ir::{context::Context, module::Module},
    vm::{Value, Vm, parse_module},
};

use crate::{
    frontend::Program,
    tier::{Policy, Tiering, is_native},
};

/// The module that calls into the others: a loop, a call of a generic function, a path two modules deep, and the memory of a library.
const MAIN: &str = "func.func @go(%n: i64) -> i64 {\n \
    %s = func.call @lib::@sum_to(%n) : (i64) -> i64\n \
    %m = func.call @lib::@sum_array(%n) : (i64) -> i64\n \
    %d = func.call @lib::@inner::@deep(%n) : (i64) -> i64\n \
    %q = func.call @built::@sq(%n) : (i64) -> i64\n \
    %w = arith.trunci %n : i64 to i32\n \
    %g = func.call @lib::@add(%w, %w) : (i32, i32) -> i32\n \
    %x = arith.extsi %g : i32 to i64\n \
    %h = func.call @lib::@add(%s, %s) : (i64, i64) -> i64\n \
    %a = arith.addi %s, %m : i64\n %b = arith.addi %a, %d : i64\n %c = arith.addi %b, %q : i64\n %e = arith.addi %c, %x : i64\n %f = arith.addi %e, %h : i64\n \
    func.return %f : i64\n}";

const LIB: &str = "func.func @sum_to(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n\
    ^head(%i: i64, %acc: i64):\n %done = arith.cmpi sge, %i, %n : i64\n cf.cond_br %done, ^exit(%acc : i64), ^body(%i, %acc : i64, i64)\n\
    ^body(%j: i64, %t: i64):\n %one = arith.constant 1 : i64\n %next = arith.addi %j, %one : i64\n %sum = arith.addi %t, %next : i64\n cf.br ^head(%next, %sum : i64, i64)\n\
    ^exit(%r: i64):\n func.return %r : i64\n}\n\
    func.func @sum_array(%n: i64) -> i64 {\n %i0 = arith.constant 0 : index\n %i1 = arith.constant 1 : index\n \
    %buf = memref.alloca() : memref<2xi64>\n %b = arith.constant 2 : i64\n memref.store %n, %buf[%i0] : memref<2xi64>\n memref.store %b, %buf[%i1] : memref<2xi64>\n \
    %x = memref.load %buf[%i0] : memref<2xi64>\n %y = memref.load %buf[%i1] : memref<2xi64>\n %t = arith.addi %x, %y : i64\n func.return %t : i64\n}\n\
    func.func @add(%a: !gen.t<0: integer>, %b: !gen.t<0: integer>) -> !gen.t<0: integer> {\n %s = gen.add %a, %b : !gen.t<0: integer>\n func.return %s : !gen.t<0: integer>\n}\n\
    module @inner {\n func.func @leaf(%a: i64) -> i64 {\n %h = arith.constant 100 : i64\n %r = arith.addi %a, %h : i64\n func.return %r : i64\n }\n \
    func.func @deep(%a: i64) -> i64 {\n %r = func.call @leaf(%a) : (i64) -> i64\n func.return %r : i64\n }\n}";

/// `main`, the library and a module the builder made, in one context, joined into one module.
fn unit() -> (Arc<Context>, Module) {
    let ctx = Arc::new(Context::new());
    let mut main = parse_module(&ctx, MAIN, "main.dil").unwrap();
    let lib = parse_module(&ctx, LIB, "lib.dil").unwrap();
    let mut b = Builder::with_context(ctx.clone());
    let i64 = b.i64();
    b.func("sq").arg("x", i64).returns(&[i64]).define(|b, a| b.muli(a[0], a[0]));
    let built = b.finish().expect("well formed").module;
    main.absorb_module(&ctx, lib, "lib").unwrap();
    main.absorb_module(&ctx, built, "built").unwrap();
    (ctx, main)
}

fn expected(n: i64) -> i64 {
    let sum = n * (n + 1) / 2;
    // sum_to + sum_array + deep + sq + (n + n as i32) + (sum + sum)
    sum + (n + 2) + (n + 100) + n * n + 2 * n + 2 * sum
}

#[test]
fn the_vm_runs_a_unit() {
    let (ctx, module) = unit();
    let vm = Vm::new();
    vm.add_module(ctx, module, "unit").unwrap();
    for n in [0, 1, 7, 100] {
        assert_eq!(vm.call("go", &[Value::Int(n)]), Ok(Value::Int(expected(n))), "n = {n}");
    }
}

#[test]
fn a_unit_runs_natively_with_the_answers_of_the_vm() {
    let (ctx, module) = unit();
    // the VM alone, for the answers to compare with
    let reference = Vm::new();
    reference.add_module(ctx.clone(), module.clone(), "unit").unwrap();

    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_module(ctx.clone(), module.clone(), "unit").unwrap();
    let tiering = Arc::new(
        Tiering::start(runtime, Program::unit(ctx, module), Policy { threshold: 5, level: 1, check: false }).unwrap(),
    );
    let calls = tiering.clone();
    vm.set_call_hook(move |id| calls.called(id));
    let names: Vec<_> = tiering.functions().iter().map(|(n, _)| n.clone()).collect();
    for name in ["go", "lib::sum_to", "lib::sum_array", "lib::inner::deep", "built::sq"] {
        assert!(names.contains(&name.to_owned()), "{name} in {names:?}");
    }
    let go = vm.function_id("go").unwrap();
    for n in 0..20 {
        assert_eq!(vm.call("go", &[Value::Int(n)]), Ok(Value::Int(expected(n))));
    }
    assert!(tiering.wait_idle(Duration::from_secs(120)));
    assert!(is_native(vm.runtime(), go), "{:?}", tiering.outcome(go));
    for n in [0, 1, 7, 100, 1000] {
        let native = vm.call("go", &[Value::Int(n)]);
        assert_eq!(native, reference.call("go", &[Value::Int(n)]), "n = {n}");
        assert_eq!(native, Ok(Value::Int(expected(n))));
    }
}

/// Assembly operands of a module made apart survive the absorb and reach the MLIR as `llvm.inline_asm`.
#[test]
fn a_module_with_assembly_goes_through_the_mlir_path() {
    let ctx = Arc::new(Context::new());
    let mut main = parse_module(
        &ctx,
        "func.func @go(%a: i64, %b: i64) -> i64 {\n %r = func.call @lib::@f(%a, %b) : (i64, i64) -> i64\n func.return %r : i64\n}",
        "main.dil",
    )
    .unwrap();
    // assembly for another architecture is refused (E136), so the block is the host's
    let (block, line, mnemonic) = match std::env::consts::ARCH {
        "aarch64" => ("asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n adds x0, x0, x1\n }", "adds x0, x0, x1", "adds"),
        "x86_64" => ("asm.block x86_64 ins(rax = %a, rbx = %b) outs(rax : i64) {\n add rax, rbx\n }", "add rax, rbx", "add"),
        _ => return,
    };
    let lib = parse_module(
        &ctx,
        &format!("func.func @f(%a: i64, %b: i64) -> i64 {{\n %s = {block}\n func.return %s : i64\n}}"),
        "lib.dil",
    )
    .unwrap();
    main.absorb_module(&ctx, lib, "lib").unwrap();
    let compiled = crate::frontend::compile_module(ctx, main).unwrap_or_else(|e| panic!("{e}"));
    assert!(compiled.text().contains(line), "{}", compiled.text());
    let context = crate::jit::context();
    let mlir = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
    let text = mlir.as_operation().to_string();
    assert!(text.contains("llvm.inline_asm") && text.contains(mnemonic), "{text}");
}
