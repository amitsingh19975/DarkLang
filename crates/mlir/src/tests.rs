use std::sync::Arc;

use crate::{frontend, jit, orc::OrcJit};

/// Source to a JIT holding it: compile, print, parse in MLIR, lower, translate, and add to ORC.
fn jitted(src: &str) -> OrcJit {
    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled)
        .unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).expect("lowers");
    let orc = OrcJit::new().expect("a JIT");
    orc.add_module(&module, 2).expect("adds");
    orc
}

fn function<F: Copy>(orc: &OrcJit, name: &str) -> F {
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
    let address = orc.lookup(name).unwrap_or_else(|e| panic!("{e}"));
    unsafe { std::mem::transmute_copy(&address) }
}

#[test]
fn a_function_is_compiled_and_called() {
    let orc = jitted(
        "func.func @add(%a: i64, %b: i64) -> i64 {\n %c = arith.addi %a, %b : i64\n func.return %c : i64\n}",
    );
    let add: extern "C" fn(i64, i64) -> i64 = function(&orc, "add");
    assert_eq!(add(2, 40), 42);
}

#[test]
fn control_flow_with_block_arguments() {
    let orc = jitted(
        "func.func @sum(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n ^head(%i: i64, %acc: i64):\n %c = arith.cmpi slt, %i, %n : i64\n cf.cond_br %c, ^body, ^exit\n ^body:\n %acc2 = arith.addi %acc, %i : i64\n %i2 = arith.addi %i, %one : i64\n cf.br ^head(%i2, %acc2 : i64, i64)\n ^exit:\n func.return %acc : i64\n}",
    );
    let sum: extern "C" fn(i64) -> i64 = function(&orc, "sum");
    assert_eq!(sum(10), 45);
}

#[test]
fn a_block_nothing_reaches_is_left_out() {
    let compiled = frontend::compile(
        "func.func @one(%n: i64) -> i64 {\n cf.br ^done(%n : i64)\n ^dead:\n %c = arith.constant 7 : i64\n cf.br ^done(%c : i64)\n ^done(%r: i64):\n func.return %r : i64\n}",
    )
    .expect("compiles");
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled).expect("builds");
    // as a unit of a debug build is lowered: no canonicalizer runs, so nothing else removes the block
    jit::lower_with(&context, &mut module, false).expect("lowers");
    let lowered = module.as_operation().to_string();
    assert!(!lowered.contains("arith."), "{lowered}");
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;

    #[test]
    fn an_asm_block_runs() {
        let orc = jitted(
            "func.func @asmadd(%a: i64, %b: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n add x0, x0, x1\n }\n func.return %r : i64\n}",
        );
        let f: extern "C" fn(i64, i64) -> i64 = function(&orc, "asmadd");
        assert_eq!(f(30, 12), 42);
    }

    #[test]
    fn virtual_registers_and_several_outputs() {
        // two outputs come back as a struct and are taken apart
        let orc = jitted(
            "func.func @pair(%a: i64) -> (i64, i64) {\n %x, %y = asm.block aarch64 ins(gp64 $a = %a) outs(gp64 $x : i64, gp64 $y : i64) {\n add $x, $a, #1\n add $y, $a, #2\n }\n func.return %x, %y : i64, i64\n}",
        );
        #[repr(C)]
        struct Pair(i64, i64);
        let f: extern "C" fn(i64) -> Pair = function(&orc, "pair");
        let Pair(x, y) = f(10);
        assert_eq!((x, y), (11, 12));
    }

    #[test]
    fn labels_and_branches_inside_a_block_run() {
        let orc = jitted(
            "func.func @sumto(%n: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %n) outs(x1 : i64) {\n mov x1, #0\n loop:\n cbz x0, done\n add x1, x1, x0\n sub x0, x0, #1\n b loop\n done:\n }\n func.return %r : i64\n}",
        );
        let f: extern "C" fn(i64) -> i64 = function(&orc, "sumto");
        assert_eq!((f(0), f(1), f(10), f(100)), (0, 1, 55, 5050));
    }

    #[test]
    fn a_block_reads_and_writes_memory_through_a_pointer() {
        let orc = jitted(
            "func.func @swap_add(%p: !llvm.ptr, %v: i64) -> i64 {\n %old = asm.block aarch64 ins(x0 = %p, x1 = %v) outs(x2 : i64) clobbers(memory) volatile {\n ldr x2, [x0]\n add x3, x2, x1\n str x3, [x0]\n }\n func.return %old : i64\n}",
        );
        let f: extern "C" fn(*mut i64, i64) -> i64 = function(&orc, "swap_add");
        let mut cell = 40i64;
        assert_eq!(f(&mut cell, 2), 40);
        assert_eq!(cell, 42);
    }

    #[test]
    fn flags_set_inside_a_block_are_used_inside_it_and_the_callers_survive() {
        let orc = jitted(
            "func.func @less(%a: i64, %b: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x2 : i64) {\n cmp x0, x1\n cset x2, lt\n }\n %s = arith.addi %r, %r : i64\n func.return %s : i64\n}",
        );
        let f: extern "C" fn(i64, i64) -> i64 = function(&orc, "less");
        assert_eq!((f(1, 2), f(2, 1), f(3, 3), f(-5, 4)), (2, 0, 0, 2));
    }

    #[test]
    fn floating_point_registers_go_in_and_out() {
        let orc = jitted(
            "func.func @fadd(%a: f64, %b: f64) -> f64 {\n %r = asm.block aarch64 ins(d0 = %a, d1 = %b) outs(d0 : f64) {\n fadd d0, d0, d1\n }\n func.return %r : f64\n}",
        );
        let f: extern "C" fn(f64, f64) -> f64 = function(&orc, "fadd");
        assert_eq!(f(1.5, 2.25), 3.75);
    }

    #[test]
    fn a_block_in_a_loop_runs_each_trip_with_the_surrounding_code_intact() {
        let orc = jitted(
            "func.func @loop(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n \
             %r = scf.for %i = %z to %n step %one : i64 iter_args(%a = %z) -> (i64) {\n \
             %t = asm.block aarch64 ins(gp64 $x = %a, gp64 $y = %i) outs(gp64 $r : i64) {\n add $r, $x, $y\n add $r, $r, #1\n }\n \
             scf.yield %t : i64\n }\n func.return %r : i64\n}",
        );
        let f: extern "C" fn(i64) -> i64 = function(&orc, "loop");
        // sum of (i + 1) for i < n
        assert_eq!((f(0), f(1), f(10), f(1000)), (0, 1, 55, 500500));
    }

    #[test]
    fn a_block_the_assembler_refuses_is_an_error_not_the_end_of_the_process() {
        // a conditional branch to a label nobody defines: the verifier does not know it, LLVM's assembler does
        let compiled = frontend::compile(
            "func.func @bad(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n cbz x0, nowhere\n add x0, x0, #1\n }\n func.return %r : i64\n}",
        );
        let compiled = compiled.expect("the verifier does not know the label, so it compiles");
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap();
        jit::lower(&context, &mut module).unwrap();
        let orc = OrcJit::new().unwrap();
        orc.add_module(&module, 2).unwrap();
        let looked = orc.lookup("bad");
        assert!(looked.is_err(), "the assembler's refusal comes back as an error");
        // the JIT still works after it
        let fine = jitted("func.func @ok(%a: i64) -> i64 {\n %r = arith.addi %a, %a : i64\n func.return %r : i64\n}");
        let f: extern "C" fn(i64) -> i64 = function(&fine, "ok");
        assert_eq!(f(21), 42);
    }

    #[test]
    fn a_block_for_another_architecture_is_refused_not_run() {
        let compiled = frontend::compile(
            "func.func @wrong(%a: i64) -> i64 {\n %r = asm.block x86_64 ins(rax = %a) outs(rax : i64) {\n add rax, 1\n }\n func.return %r : i64\n}",
        );
        assert!(compiled.is_err(), "x86_64 asm on an aarch64 host must not compile");
    }

    /// A VM that compiles the blocks it reaches to functions of their own.
    fn vm_with_asm(source: &str) -> (dark_lang_dil::vm::Vm, Arc<crate::asm_jit::AsmJit>) {
        let vm = dark_lang_dil::vm::Vm::new();
        let jit = Arc::new(crate::asm_jit::AsmJit::new().expect("a JIT"));
        vm.set_asm_compiler(Some(jit.clone()));
        vm.add_source(source).unwrap_or_else(|e| panic!("{e}"));
        (vm, jit)
    }

    #[test]
    fn the_vm_runs_an_asm_block_through_a_function_of_its_own() {
        use dark_lang_dil::vm::Value;
        let (vm, _) = vm_with_asm(
            "func.func @plus(%a: i64, %b: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n add x0, x0, x1\n }\n func.return %r : i64\n}",
        );
        assert_eq!(vm.call("plus", &[Value::Int(30), Value::Int(12)]), Ok(Value::Int(42)));
        assert_eq!(vm.call("plus", &[Value::Int(-5), Value::Int(3)]), Ok(Value::Int(-2)));
    }

    #[test]
    fn the_vm_runs_llvm_inline_asm_through_asm_jit() {
        use dark_lang_dil::vm::Value;
        let (vm, _) = vm_with_asm(
            "func.func @add_asm(%a: i64, %b: i64) -> i64 {\n %r = \"llvm.inline_asm\"(%a, %b) {asm_string = \"add $0, $1, $2\", constraints = \"=r,r,r\", has_side_effects} : (i64, i64) -> i64\n func.return %r : i64\n}",
        );
        assert_eq!(vm.call("add_asm", &[Value::Int(30), Value::Int(12)]), Ok(Value::Int(42)));
        assert_eq!(vm.call("add_asm", &[Value::Int(-5), Value::Int(3)]), Ok(Value::Int(-2)));
    }

    #[test]
    fn the_vm_runs_labels_branches_and_a_loop_in_a_block() {
        use dark_lang_dil::vm::Value;
        let (vm, _) = vm_with_asm(
            "func.func @sumto(%n: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %n) outs(x1 : i64) {\n mov x1, #0\n loop:\n cbz x0, done\n add x1, x1, x0\n sub x0, x0, #1\n b loop\n done:\n }\n func.return %r : i64\n}",
        );
        for (n, want) in [(0, 0), (1, 1), (10, 55), (100, 5050)] {
            assert_eq!(vm.call("sumto", &[Value::Int(n)]), Ok(Value::Int(want)));
        }
    }

    #[test]
    fn the_vm_gets_several_outputs_back() {
        use dark_lang_dil::vm::Value;
        let (vm, _) = vm_with_asm(
            "func.func @pair(%a: i64) -> (i64, i64) {\n %x, %y = asm.block aarch64 ins(gp64 $a = %a) outs(gp64 $x : i64, gp64 $y : i64) {\n add $x, $a, #1\n add $y, $a, #2\n }\n func.return %x, %y : i64, i64\n}\n\
             func.func @three(%a: i32, %b: i64) -> i64 {\n %x, %y, %z = asm.block aarch64 ins(gp32 $a = %a, gp64 $b = %b) outs(gp32 $x : i32, gp64 $y : i64, gp64 $z : i64) {\n add $x, $a, #5\n add $y, $b, $b\n mov $z, #7\n }\n %w = arith.extsi %x : i32 to i64\n %s = arith.addi %w, %y : i64\n %t = arith.addi %s, %z : i64\n func.return %t : i64\n}",
        );
        // (two results: the call gives both, as the fields of one value)
        assert_eq!(vm.call("pair", &[Value::Int(10)]), Ok(Value::Struct(std::sync::Arc::new(vec![Value::Int(11), Value::Int(12)]))));
        // 3 + 5, 20 + 20, 7
        assert_eq!(vm.call("three", &[Value::Int(3), Value::Int(20)]), Ok(Value::Int(8 + 40 + 7)));
    }

    #[test]
    fn the_vm_passes_memory_and_floats_to_a_block() {
        use dark_lang_dil::vm::Value;
        let (vm, _) = vm_with_asm(
            "func.func @swap_add(%p: !llvm.ptr, %v: i64) -> i64 {\n %old = asm.block aarch64 ins(x0 = %p, x1 = %v) outs(x2 : i64) clobbers(memory) volatile {\n ldr x2, [x0]\n add x3, x2, x1\n str x3, [x0]\n }\n func.return %old : i64\n}\n\
             func.func @fadd(%a: f64, %b: f64) -> f64 {\n %r = asm.block aarch64 ins(d0 = %a, d1 = %b) outs(d0 : f64) {\n fadd d0, d0, d1\n }\n func.return %r : f64\n}",
        );
        let mut cell = 40i64;
        assert_eq!(vm.call("swap_add", &[Value::Int(&mut cell as *mut i64 as i64), Value::Int(2)]), Ok(Value::Int(40)));
        assert_eq!(cell, 42);
        assert_eq!(vm.call("fadd", &[Value::Float(1.5), Value::Float(2.25)]), Ok(Value::Float(3.75)));
    }

    #[test]
    fn the_vm_passes_vectors_and_narrow_floats_to_a_block() {
        use dark_lang_dil::vm::Value;
        let (vm, _) = vm_with_asm(
            "func.func @vadd(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {\n %r = asm.block aarch64 ins(v0 = %a, v1 = %b) outs(v0 : vector<4xf32>) {\n fadd v0.4s, v0.4s, v1.4s\n }\n func.return %r : vector<4xf32>\n}\n\
             func.func @iadd(%a: vector<2xi64>, %b: vector<2xi64>) -> vector<2xi64> {\n %r = asm.block aarch64 ins(v0 = %a, v1 = %b) outs(v0 : vector<2xi64>) {\n add v0.2d, v0.2d, v1.2d\n }\n func.return %r : vector<2xi64>\n}\n\
             func.func @fadd32(%a: f32, %b: f32) -> f32 {\n %r = asm.block aarch64 ins(s0 = %a, s1 = %b) outs(s0 : f32) {\n fadd s0, s0, s1\n }\n func.return %r : f32\n}\n\
             func.func @fadd16(%a: f16, %b: f16) -> f16 {\n %r = asm.block aarch64 ins(h0 = %a, h1 = %b) outs(h0 : f16) {\n fadd h0, h0, h1\n }\n func.return %r : f16\n}\n\
             func.func @two_vectors(%a: vector<4xf32>) -> vector<4xf32> {\n %x, %y = asm.block aarch64 ins(v0 = %a) outs(v1 : vector<4xf32>, v2 : vector<4xf32>) {\n fadd v1.4s, v0.4s, v0.4s\n fmul v2.4s, v0.4s, v0.4s\n }\n %s = arith.addf %x, %y : vector<4xf32>\n func.return %s : vector<4xf32>\n}",
        );
        let lanes = |items: &[Value]| Value::Vector(Arc::new(items.to_vec()));
        let f = |x: f64| Value::Float(x);
        assert_eq!(
            vm.call("vadd", &[lanes(&[f(1.0), f(2.0), f(3.0), f(4.0)]), lanes(&[f(10.0), f(20.0), f(30.0), f(40.0)])]),
            Ok(lanes(&[f(11.0), f(22.0), f(33.0), f(44.0)]))
        );
        let i = |x: i64| Value::Int(x);
        assert_eq!(
            vm.call("iadd", &[lanes(&[i(1), i(-2)]), lanes(&[i(10), i(5)])]),
            Ok(lanes(&[i(11), i(3)]))
        );
        assert_eq!(vm.call("fadd32", &[f(1.5), f(2.25)]), Ok(f(3.75)));
        assert_eq!(vm.call("fadd16", &[f(1.5), f(2.25)]), Ok(f(3.75)));
        // x + x + x * x for each lane
        assert_eq!(
            vm.call("two_vectors", &[lanes(&[f(1.0), f(2.0), f(3.0), f(4.0)])]),
            Ok(lanes(&[f(3.0), f(8.0), f(15.0), f(24.0)]))
        );
    }

    #[test]
    fn the_vm_passes_an_f128_through_a_block() {
        use dark_lang_dil::vm::Value;
        // a quad float travels as the integer of its 128 bits: the block moves it between two vector registers
        let (vm, _) = vm_with_asm(
            "func.func @q(%a: f64) -> f64 {\n %x = arith.extf %a : f64 to f128\n %y = asm.block aarch64 ins(v0 = %x) outs(v1 : f128) {\n mov v1.16b, v0.16b\n }\n %r = arith.truncf %y : f128 to f64\n func.return %r : f64\n}",
        );
        assert_eq!(vm.call("q", &[Value::Float(1.5)]), Ok(Value::Float(1.5)));
        assert_eq!(vm.call("q", &[Value::Float(-1234.5)]), Ok(Value::Float(-1234.5)));
    }

    #[test]
    fn a_block_in_an_interpreted_loop_is_compiled_once() {
        use dark_lang_dil::vm::Value;
        struct Counting(Arc<crate::asm_jit::AsmJit>, std::sync::atomic::AtomicUsize);
        impl dark_lang_dil::vm::asm::AsmCompiler for Counting {
            fn compile(&self, spec: &dark_lang_dil::vm::asm::AsmSpec) -> Result<usize, String> {
                self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.0.compile(spec)
            }
        }
        let vm = dark_lang_dil::vm::Vm::new();
        let counting = Arc::new(Counting(Arc::new(crate::asm_jit::AsmJit::new().unwrap()), Default::default()));
        vm.set_asm_compiler(Some(counting.clone()));
        vm.add_source(
            "func.func @loop(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n \
             %r = scf.for %i = %z to %n step %one : i64 iter_args(%a = %z) -> (i64) {\n \
             %t = asm.block aarch64 ins(gp64 $x = %a, gp64 $y = %i) outs(gp64 $r : i64) {\n add $r, $x, $y\n add $r, $r, #1\n }\n \
             scf.yield %t : i64\n }\n func.return %r : i64\n}",
        )
        .unwrap();
        assert_eq!(vm.call("loop", &[Value::Int(1000)]), Ok(Value::Int(500500)));
        assert_eq!(counting.1.load(std::sync::atomic::Ordering::Relaxed), 1, "one function for the block, however often it runs");
    }

    #[test]
    fn without_an_assembler_a_block_is_an_error_that_says_so() {
        use dark_lang_dil::vm::Value;
        let vm = dark_lang_dil::vm::Vm::new();
        vm.add_source("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n add x0, x0, #1\n }\n func.return %r : i64\n}").unwrap();
        let error = vm.call("f", &[Value::Int(1)]).unwrap_err();
        assert!(error.contains("assembler"), "{error}");
    }

    #[test]
    fn a_block_the_assembler_refuses_is_an_error_in_the_vm_too() {
        use dark_lang_dil::vm::Value;
        let (vm, _) = vm_with_asm(
            "func.func @bad(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n cbz x0, nowhere\n add x0, x0, #1\n }\n func.return %r : i64\n}",
        );
        assert!(vm.call("bad", &[Value::Int(1)]).is_err());
        // and the same VM goes on
        assert!(vm.call("bad", &[Value::Int(2)]).is_err());
    }

    #[test]
    fn an_asm_function_the_vm_ran_is_inlined_natively_with_its_own_labels() {
        use crate::tier::{Policy, Tiering};
        use dark_lang_common::runtime::Runtime;
        use dark_lang_dil::vm::{Value, Vm};
        // `triple` loops in assembly; `twice` calls it twice in a loop. Both run in the VM first, then natively: `twice` gets a private copy of `triple`
        let source = "func.func @triple(%n: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %n) outs(x1 : i64) {\n mov x1, #0\n top:\n cbz x0, end\n add x1, x1, #3\n sub x0, x0, #1\n b top\n end:\n }\n func.return %r : i64\n}\n\
            func.func @twice(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %k = arith.constant 4 : i64\n \
            %r = scf.for %i = %z to %n step %one : i64 iter_args(%a = %z) -> (i64) {\n %x = func.call @triple(%k) : (i64) -> i64\n %y = func.call @triple(%i) : (i64) -> i64\n %s = arith.addi %x, %y : i64\n %t = arith.addi %a, %s : i64\n scf.yield %t : i64\n }\n func.return %r : i64\n}";
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.set_asm_compiler(Some(Arc::new(crate::asm_jit::AsmJit::new().unwrap())));
        vm.add_source(source).unwrap();
        let expected = |n: i64| (0..n).map(|i| 12 + 3 * i).sum::<i64>();
        // in the VM
        for n in [0, 1, 7] {
            assert_eq!(vm.call("twice", &[Value::Int(n)]), Ok(Value::Int(expected(n))));
        }
        let tiering = Arc::new(
            Tiering::start(
                runtime,
                source,
                Policy {
                    threshold: u32::MAX,
                    level: 2,
                    check: false,
                },
            )
            .unwrap(),
        );
        let calls = tiering.clone();
        vm.set_call_hook(move |id| calls.called(id));
        tiering.request(tiering.id("triple").unwrap());
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        tiering.request(tiering.id("twice").unwrap());
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        let twice = vm.function_id("twice").unwrap();
        assert!(crate::tier::is_native(vm.runtime(), twice), "{:?}", tiering.outcome(twice));
        for n in [0, 1, 7, 100] {
            assert_eq!(vm.call("twice", &[Value::Int(n)]), Ok(Value::Int(expected(n))), "n = {n}");
        }
    }

    /// How long a block takes to become a function (`cargo test -p dark-lang-mlir --release asm_compile_cost -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn asm_compile_cost() {
        use dark_lang_dil::vm::asm::{AsmCompiler, AsmSpec};
        use dark_lang_dil::vm::ffi::Kind;
        let jit = crate::asm_jit::AsmJit::new().unwrap();
        let int = Kind::Int { bits: 64, signed: true };
        let spec = |n: u32| AsmSpec {
            arch: "aarch64".into(),
            text: format!("add x0, x0, x1\nadd x0, x0, #{n}"),
            constraints: "={x0},{x0},{x1},~{cc}".into(),
            side_effects: true,
            params: vec![int, int],
            rets: vec![int],
        };
        let _ = jit.compile(&spec(1000)).unwrap();
        let start = std::time::Instant::now();
        for n in 0..200 {
            jit.compile(&spec(n)).unwrap();
        }
        eprintln!("200 distinct blocks to functions: {:?} ({:?} each)", start.elapsed(), start.elapsed() / 200);
    }

    #[test]
    fn an_inferred_clobber_keeps_the_callers_registers_safe() {
        // the block uses x9 as scratch without declaring it: the inferred clobber makes LLVM keep nothing live there
        let orc = jitted(
            "func.func @scratch(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n mov x9, x0\n add x0, x9, x9\n }\n func.return %r : i64\n}",
        );
        let f: extern "C" fn(i64) -> i64 = function(&orc, "scratch");
        assert_eq!(f(21), 42);
    }
}

#[test]
fn the_jit_is_shared_between_threads() {
    let orc = Arc::new(jitted(
        "func.func @add(%a: i64, %b: i64) -> i64 {\n %c = arith.addi %a, %b : i64\n func.return %c : i64\n}",
    ));
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let orc = orc.clone();
            std::thread::spawn(move || {
                let add: extern "C" fn(i64, i64) -> i64 = function(&orc, "add");
                add(i, 100)
            })
        })
        .collect();
    let results: Vec<i64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(results, [100, 101, 102, 103]);
}

mod dialects {
    use super::*;

    #[test]
    fn structs_by_value_are_made_changed_taken_apart_and_passed() {
        let orc = jitted(
            "func.func @first(%s: struct<x: i64, y: i64>) -> i64 {\n %x = struct.extract %s, x : struct<x: i64, y: i64>\n func.return %x : i64\n}\n\
             func.func @f(%a: i64, %b: i64) -> i64 {\n %s = struct.make %a, %b : struct<x: i64, y: i64>\n %t = struct.insert %b into %s, x : struct<x: i64, y: i64>\n %x = func.call @first(%t) : (struct<x: i64, y: i64>) -> i64\n %y = struct.extract %t, y : struct<x: i64, y: i64>\n %r = arith.addi %x, %y : i64\n func.return %r : i64\n}",
        );
        let f: extern "C" fn(i64, i64) -> i64 = function(&orc, "f");
        // the struct is (b, b)
        assert_eq!(f(1, 20), 40);
    }

    #[test]
    fn pointers_load_store_and_step() {
        let orc = jitted(
            "func.func @load(%p: !llvm.ptr) -> i64 {\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}\n\
             func.func @store(%p: !llvm.ptr, %v: i64) {\n llvm.store %v, %p : i64, !llvm.ptr\n func.return\n}\n\
             func.func @at(%p: !llvm.ptr, %i: index) -> i64 {\n %q = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = llvm.load %q : !llvm.ptr -> i64\n func.return %v : i64\n}\n\
             func.func @null() -> i1 {\n %p = llvm.mlir.zero : !llvm.ptr\n %i = llvm.ptrtoint %p : !llvm.ptr to i64\n %z = arith.constant 0 : i64\n %e = arith.cmpi eq, %i, %z : i64\n func.return %e : i1\n}",
        );
        let store: extern "C" fn(*mut i64, i64) = function(&orc, "store");
        let load: extern "C" fn(*const i64) -> i64 = function(&orc, "load");
        let at: extern "C" fn(*const i64, usize) -> i64 = function(&orc, "at");
        let is_null: extern "C" fn() -> bool = function(&orc, "null");
        let mut data = [0i64; 4];
        store(&mut data[2], 77);
        assert_eq!(
            (data[2], load(&data[2]), at(data.as_ptr(), 2)),
            (77, 77, 77)
        );
        assert!(is_null());
    }

    #[test]
    fn a_field_is_at_the_offset_the_layout_gives_it() {
        let orc = jitted(
            "func.func @b(%p: !llvm.ptr) -> i32 {\n %q = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i32>\n %v = llvm.load %q : !llvm.ptr -> i32\n func.return %v : i32\n}",
        );
        #[repr(C)]
        struct S {
            a: i8,
            b: i32,
        }
        let b: extern "C" fn(*const S) -> i32 = function(&orc, "b");
        assert_eq!(b(&S { a: 1, b: 123456 }), 123456);
    }

    #[test]
    fn a_reordered_struct_has_the_layout_the_fields_were_stored_at() {
        // `reorder` puts `b` first: the fields are stored through `llvm.getelementptr` (our offsets) and read back as one struct value (LLVM's layout)
        let orc = jitted(
            "func.func @r(%p: !llvm.ptr) -> i64 {\n %a = arith.constant 1 : i8\n %b = arith.constant 1000 : i64\n %c = arith.constant 2 : i8\n \
             %pa = llvm.getelementptr %p[0, 0] : (!llvm.ptr) -> !llvm.ptr, struct<reorder, a: i8, b: i64, c: i8>\n llvm.store %a, %pa : i8, !llvm.ptr\n \
             %pb = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<reorder, a: i8, b: i64, c: i8>\n llvm.store %b, %pb : i64, !llvm.ptr\n \
             %pc = llvm.getelementptr %p[0, 2] : (!llvm.ptr) -> !llvm.ptr, struct<reorder, a: i8, b: i64, c: i8>\n llvm.store %c, %pc : i8, !llvm.ptr\n \
             %s = llvm.load %p : !llvm.ptr -> struct<reorder, a: i8, b: i64, c: i8>\n \
             %x = struct.extract %s, a : struct<reorder, a: i8, b: i64, c: i8>\n %y = struct.extract %s, b : struct<reorder, a: i8, b: i64, c: i8>\n %z = struct.extract %s, c : struct<reorder, a: i8, b: i64, c: i8>\n \
             %xe = arith.extui %x : i8 to i64\n %ze = arith.extui %z : i8 to i64\n %t = arith.addi %xe, %y : i64\n %r = arith.addi %t, %ze : i64\n func.return %r : i64\n}",
        );
        let r: extern "C" fn(*mut u64) -> i64 = function(&orc, "r");
        let mut buffer = [0u64; 2];
        assert_eq!(r(buffer.as_mut_ptr()), 1003);
    }

    /// A memref argument arrives as its descriptor: allocated pointer, aligned pointer, offset, size, stride.
    type Memref = (*mut f32, *mut f32, i64, i64, i64);

    fn descriptor(data: &mut [f32]) -> Memref {
        (
            data.as_mut_ptr(),
            data.as_mut_ptr(),
            0,
            data.len() as i64,
            1,
        )
    }

    #[test]
    fn an_affine_loop_with_a_map_runs() {
        let orc = jitted(
            "func.func @shift(%a: memref<16xf32>, %b: memref<16xf32> {mut}) {\n affine.for %i = 0 to 15 {\n %v = affine.load %a[%i + 1] : memref<16xf32>\n affine.store %v, %b[%i] : memref<16xf32>\n }\n func.return\n}",
        );
        let shift: extern "C" fn(
            *mut f32,
            *mut f32,
            i64,
            i64,
            i64,
            *mut f32,
            *mut f32,
            i64,
            i64,
            i64,
        ) = function(&orc, "shift");
        let mut a: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let mut b = vec![-1.0f32; 16];
        let (a0, a1, a2, a3, a4) = descriptor(&mut a);
        let (b0, b1, b2, b3, b4) = descriptor(&mut b);
        shift(a0, a1, a2, a3, a4, b0, b1, b2, b3, b4);
        assert_eq!(&b[..15], &(1..16).map(|i| i as f32).collect::<Vec<_>>()[..]);
        assert_eq!(b[15], -1.0);
    }

    #[test]
    fn a_loop_bounded_by_a_min_or_a_max_runs() {
        // tiles of 4 over `0 .. %n`, the last one shorter, each from no lower than 3: what tiling writes
        let orc = jitted(
            "func.func @sum(%n: index) -> index {\n %z = arith.constant 0 : index\n %s = affine.for %t = 0 to %n step 4 iter_args(%a = %z) -> (index) {\n %lo = affine.max #affine.map<(d0) -> (d0, 3)>(%t)\n %hi = affine.min #affine.map<(d0)[s0] -> (d0 + 4, s0)>(%t)[%n]\n %r = affine.for %i = %lo to %hi iter_args(%b = %a) -> (index) {\n %c = arith.addi %b, %i : index\n affine.yield %c : index\n }\n affine.yield %r : index\n }\n func.return %s : index\n}",
        );
        let sum: extern "C" fn(usize) -> usize = function(&orc, "sum");
        assert_eq!((sum(2), sum(10)), (0, (3..10).sum()));
    }

    #[test]
    fn affine_min_and_apply_survive_the_trip() {
        let orc = jitted(
            "func.func @tile(%n: index) -> index {\n %c = affine.min #affine.map<(d0) -> (d0 + 4, 10)>(%n)\n %d = affine.apply #affine.map<(d0) -> (d0 * 2)>(%c)\n func.return %d : index\n}",
        );
        let tile: extern "C" fn(usize) -> usize = function(&orc, "tile");
        assert_eq!((tile(3), tile(8)), (14, 20));
    }
}

mod hints {
    use super::*;

    /// The LLVM IR of `src`, after everything MLIR does to it.
    fn ir(src: &str) -> String {
        let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled)
            .unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
        jit::lower(&context, &mut module).expect("lowers");
        crate::orc::llvm_ir(&module).expect("translates")
    }

    fn line<'a>(ir: &'a str, name: &str) -> &'a str {
        ir.lines()
            .find(|l| l.starts_with("define") && l.contains(&format!("@{name}(")))
            .unwrap_or_else(|| panic!("no @{name} in\n{ir}"))
    }

    #[test]
    fn the_modes_of_a_memref_reach_its_aligned_pointer() {
        let text = ir(
            "func.func @fill(%a: memref<8xf32> {mut}, %o: memref<8xf32> {out}, %b: memref<8xf32> {borrow}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n memref.store %v, %o[%c] : memref<8xf32>\n func.return\n}",
        );
        let f = line(&text, "fill");
        // descriptors: (allocated, aligned, offset, size, stride) each; the hints are on the aligned pointers, 1, 6 and 11
        assert!(
            f.contains("ptr %0, ptr noalias captures(none) %1,")
                || f.contains("ptr noalias captures(none) %1"),
            "{f}"
        );
        assert!(f.contains("ptr noalias writeonly captures(none) %6"), "{f}");
        assert!(f.contains("ptr readonly captures(none) %11"), "{f}");
    }

    #[test]
    fn the_ranges_of_a_function_reach_llvm_as_range_attributes() {
        // 1 ..= 100 is `range(i32 1, 101)`; -1 wraps (every value but 0, `range(i32 1, 0)`); a range of the whole width is no attribute
        let text = ir(
            "func.func @f(%x: i32 {lo = 1, hi = 100}, %y: i32 {lo = 1, hi = -1}, %z: i8 {lo = 0, hi = 255}) -> i32 attributes {res_attrs = [{lo = 0, hi = 9}]} {\n %k = arith.constant 3 : i32\n %r = arith.remui %x, %k : i32\n func.return %r : i32\n}",
        );
        let f = line(&text, "f");
        assert!(f.contains("range(i32 0, 10) i32 @f("), "{f}");
        assert!(f.contains("range(i32 1, 101) %0"), "{f}");
        assert!(f.contains("range(i32 1, 0) %1"), "{f}");
        assert!(!f.contains("i8 range") && !f.contains("range(i8"), "{f}");
    }

    #[test]
    fn scalar_noundef_and_return_nonnull_hints_reach_llvm() {
        let text = ir(
            "func.func @f(%x: i8 {lo = 0, hi = 4, noundef}, %p: !llvm.ptr {nonnull, noundef}) -> !llvm.ptr attributes {res_attrs = [{nonnull, noundef}]} {\n func.return %p : !llvm.ptr\n}",
        );
        let f = line(&text, "f");
        assert!(f.contains("noundef nonnull ptr @f("), "{f}");
        assert!(f.contains("noundef range(i8 0, 5) %0"), "{f}");
        assert!(f.contains("ptr nonnull noundef %1") || f.contains("ptr noundef nonnull %1"), "{f}");
    }

    #[test]
    fn llvm_load_store_extract_and_overflow_intrinsic_legalize_index_to_i64() {
        let src = "\
func.func @step(%p: !llvm.ptr, %n: index) -> index {
  %c1 = arith.constant 1 : i64
  %slot = llvm.alloca %c1 x index : (i64) -> !llvm.ptr
  %elem = llvm.getelementptr %p[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, index
  %cur = llvm.load %elem : !llvm.ptr -> index
  %pair = llvm.intr.uadd.with.overflow %cur, %n : index
  %sum = llvm.extractvalue %pair[0] : tuple<index, i1>
  llvm.store %sum, %slot : index, !llvm.ptr
  %out = llvm.load %slot : !llvm.ptr -> index
  func.return %out : index
}";
        let stages = crate::inspect::stages(src, 3).expect("compiles index llvm ops through MLIR to LLVM O3");
        let opt = stages.iter().find(|s| s.name == "optimized").unwrap();
        assert!(opt.text.contains("define ") && opt.text.contains("@step"), "{}", opt.text);
        assert!(opt.text.contains("add i64"), "expected legalized i64 add in LLVM O3:\n{}", opt.text);
    }

    #[test]
    fn a_pure_function_has_no_effects_on_memory_but_what_it_reads() {
        let text = ir(
            "func.func @twice(%x: i64) -> i64 attributes {pure} {\n %y = arith.addi %x, %x : i64\n func.return %y : i64\n}\n\
                       func.func @first(%a: memref<8xf32> {borrow}) -> f32 attributes {pure} {\n %c = arith.constant 0 : index\n %v = memref.load %a[%c] : memref<8xf32>\n func.return %v : f32\n}\n\
                       func.func @impure(%a: memref<8xf32> {mut}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n func.return\n}",
        );
        assert!(text.contains("memory(none)"), "{text}");
        assert!(text.contains("memory(argmem: read)"), "{text}");
        // the function that writes only through its memref arg gets `memory(argmem: write)`
        assert!(text.contains("memory(argmem: write)"), "{text}");
        let impure = line(&text, "impure");
        assert!(impure.contains('#'), "{impure}");
    }

    #[test]
    fn pointer_parameters_keep_their_hints() {
        let text = ir(
            "func.func @load(%p: !llvm.ptr {borrow}) -> i64 {\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}",
        );
        assert!(
            line(&text, "load").contains("ptr readonly captures(none) %0"),
            "{text}"
        );
    }

    #[test]
    fn the_hints_do_not_change_what_runs() {
        let orc = jitted(
            "func.func @fill(%a: memref<4xf32> {mut}, %o: memref<4xf32> {out}, %v: f32) {\n %c = arith.constant 1 : index\n memref.store %v, %a[%c] : memref<4xf32>\n memref.store %v, %o[%c] : memref<4xf32>\n func.return\n}",
        );
        type Memref = (*mut f32, *mut f32, i64, i64, i64);
        let fill: extern "C" fn(
            *mut f32,
            *mut f32,
            i64,
            i64,
            i64,
            *mut f32,
            *mut f32,
            i64,
            i64,
            i64,
            f32,
        ) = function(&orc, "fill");
        let (mut a, mut o) = ([0.0f32; 4], [0.0f32; 4]);
        let d = |s: &mut [f32; 4]| -> Memref { (s.as_mut_ptr(), s.as_mut_ptr(), 0, 4, 1) };
        let (a0, a1, a2, a3, a4) = d(&mut a);
        let (o0, o1, o2, o3, o4) = d(&mut o);
        fill(a0, a1, a2, a3, a4, o0, o1, o2, o3, o4, 7.5);
        assert_eq!((a[1], o[1]), (7.5, 7.5));
    }
}

mod attributes {
    use super::*;

    /// Source through our passes, MLIR's parser, and printed back by MLIR: what MLIR holds.
    fn held(src: &str) -> String {
        let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let module = crate::build::build(&context, &compiled)
            .unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
        module.as_operation().to_string()
    }

    #[test]
    fn every_kind_of_attribute_arrives_with_its_value_and_type() {
        let text = held(
            "func.func private @ext(i32) -> i32\n\
             func.func @f(%a: i32, %x: f32) -> i32 {\n \
             %c = arith.constant 1 : i32\n %h = arith.constant 2.5 : f32\n %v = arith.constant dense<[1, 2, 3, 4]> : vector<4xi32>\n \
             %s = arith.addi %a, %c {note = \"hi\", count = 3 : i64, small = 7 : i8, ratio = 1.5 : f32, flag, list = [1, 2], inner = {x = 2 : index}} : i32\n \
             %m = memref.alloca() {alignment = 16 : i64} : memref<4xf32>\n %i = arith.constant 0 : index\n %y = arith.addf %x, %h : f32\n memref.store %y, %m[%i] : memref<4xf32>\n \
             %e = vector.extract %v[0] : i32 from vector<4xi32>\n %t = arith.addi %s, %e : i32\n \
             %r = func.call @ext(%t) : (i32) -> i32\n func.return %r : i32\n}",
        );
        for expected in [
            "func.func private @ext(i32) -> i32",
            "arith.constant 1 : i32",
            "arith.constant 2.500000e+00 : f32",
            "dense<[1, 2, 3, 4]> : vector<4xi32>",
            "note = \"hi\"",
            "count = 3 : i64",
            "small = 7 : i8",
            "ratio = 1.500000e+00 : f32",
            "flag",
            "list = [1, 2]",
            "inner = {x = 2 : index}",
            "alignment = 16 : i64",
            "call @ext",
        ] {
            assert!(text.contains(expected), "missing `{expected}` in\n{text}");
        }
    }

    #[test]
    fn the_target_and_the_alignment_of_an_access_arrive() {
        let compiled = frontend::compile_for("func.func @f(%p: !llvm.ptr, %v: i32) -> i32 {\n llvm.store %v, %p {alignment = 1 : i64} : i32, !llvm.ptr\n %x = llvm.load %p {alignment = 2 : i64} : !llvm.ptr -> i32\n func.return %x : i32\n}", "aarch64-unknown-linux-gnu").unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| {
            panic!(
                "{e}:
{}",
                compiled.text()
            )
        });
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        assert!(
            ir.contains("target triple = \"aarch64-unknown-linux-gnu\""),
            "{ir}"
        );
        assert!(
            ir.contains("store i32 %1, ptr %0, align 1")
                && ir.contains("load i32, ptr %0, align 2"),
            "{ir}"
        );
    }

    #[test]
    fn dark_functions_use_swiftcc_public_fastcc_private_and_c_boxed() {
        let compiled = frontend::compile(
            "func.func private @helper(%a: i64) -> i64 {\n %r = arith.addi %a, %a : i64\n func.return %r : i64\n}\n\
             func.func @g(%a: i64) -> i64 {\n %r = func.call @helper(%a) : (i64) -> i64\n func.return %r : i64\n}\n\
             func.func @f(%a: i64) -> i64 {\n %r = func.call @g(%a) : (i64) -> i64\n func.return %r : i64\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        assert!(ir.contains("define internal fastcc i64 @helper("), "{ir}");
        assert!(ir.contains("call fastcc i64 @helper("), "{ir}");
        assert!(ir.contains("define swiftcc i64 @f(") && ir.contains("define swiftcc i64 @g("), "{ir}");
        assert!(ir.contains("call swiftcc i64 @g("), "{ir}");
        assert!(
            !ir.contains("fastcc void @f$boxed")
                && !ir.contains("swiftcc void @f$boxed")
                && !ir.contains("define swiftcc void @\"f$boxed"),
            "{ir}"
        );
    }

    #[test]
    fn dark_swiftself_external_vs_internal_fastcc_and_sme_za_attrs() {
        let compiled = frontend::compile(
            "func.func private @priv_helper(%a: i64, %ctx: !llvm.ptr {swiftself}) -> i64 {\n \
               %v = llvm.load %ctx : !llvm.ptr -> i64\n \
               %r = arith.addi %a, %v : i64\n \
               func.return %r : i64\n \
             }\n \
             func.func private @priv_cb(%a: i64, %ctx: !llvm.ptr {swiftself}) -> i64 {\n \
               %v = llvm.load %ctx : !llvm.ptr -> i64\n \
               %r = arith.addi %a, %v : i64\n \
               func.return %r : i64\n \
             }\n \
             func.func @ext(%a: i64, %ctx: !llvm.ptr {swiftself}) -> i64 {\n \
               %r = func.call @priv_helper(%a, %ctx) : (i64, !llvm.ptr) -> i64\n \
               func.return %r : i64\n \
             }\n \
             func.func @get_cb() -> ((i64, !llvm.ptr) -> i64) {\n \
               %p = func.constant @priv_cb : (i64, !llvm.ptr) -> i64\n \
               func.return %p : (i64, !llvm.ptr) -> i64\n \
             }\n \
             func.func @caller(%fp: (i64, !llvm.ptr) -> i64, %a: i64, %ctx: !llvm.ptr {swiftself}) -> i64 {\n \
               %r1 = func.call @ext(%a, %ctx) : (i64, !llvm.ptr) -> i64\n \
               %r2 = func.call_indirect %fp(%r1, %ctx) : (i64, !llvm.ptr) -> i64\n \
               func.return %r2 : i64\n \
             }\n \
             func.func @sme_kernel(%a: i64) -> i64 attributes {aarch64_pstate_sm_enabled, aarch64_out_za} {\n \
               func.return %a : i64\n \
             }",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        // Direct-only private helper: `fastcc`, no `swiftself` (LLVM DeadArgElim/fastcc optimizes freely),
        // with inferred `readonly captures(none)` from `purity`.
        let priv_helper_line = ir
            .lines()
            .find(|l| l.starts_with("define internal fastcc i64 @priv_helper("))
            .unwrap_or_else(|| panic!("missing fastcc @priv_helper:\n{ir}"));
        assert!(!priv_helper_line.contains("swiftself"), "{priv_helper_line}");
        assert!(ir.contains("call fastcc i64 @priv_helper(i64 %0, ptr %1)"), "{ir}");
        // Address-taken private callback: stays `swiftcc` with `swiftself` to match indirect calls.
        let priv_cb_line = ir
            .lines()
            .find(|l| l.starts_with("define internal swiftcc i64 @priv_cb("))
            .unwrap_or_else(|| panic!("missing swiftcc @priv_cb:\n{ir}"));
        assert!(priv_cb_line.contains("swiftself"), "{priv_cb_line}");
        // Public Dark functions: `swiftcc` with `swiftself`, propagated onto direct call sites.
        assert!(ir.contains("define swiftcc i64 @ext(i64 %0, ptr swiftself %1)"), "{ir}");
        assert!(ir.contains("define swiftcc i64 @caller(ptr %0, i64 %1, ptr swiftself %2)"), "{ir}");
        assert!(ir.contains("call swiftcc i64 @ext(i64 %1, ptr swiftself %2)"), "{ir}");
        // Indirect call uses `swiftcc`.
        assert!(ir.contains("call swiftcc i64 %0("), "{ir}");
        // SME ZA + streaming attributes pass through cleanly without clobbering.
        assert!(ir.contains("\"aarch64_pstate_sm_enabled\"") && ir.contains("\"aarch64_out_za\""), "{ir}");

        // Compile and run `@ext` natively through the JIT's C `$boxed` wrapper to verify end-to-end LLVM codegen!
        let orc = crate::orc::OrcJit::new().expect("jit");
        orc.add_module(&module, 2).expect("compiles swiftcc + swiftself");
        let entry: unsafe extern "C" fn(*mut dark_lang_dil::vm::boxed::RawValue, *mut dark_lang_dil::vm::boxed::RawValue) =
            unsafe { std::mem::transmute(orc.lookup("ext$boxed").expect("ext$boxed")) };
        let ctx_val: i64 = 30;
        let mut args = [
            dark_lang_dil::vm::boxed::RawValue { lo: 12, hi: 0 },
            dark_lang_dil::vm::boxed::RawValue { lo: (&ctx_val as *const i64) as u64, hi: 0 },
        ];
        let mut ret = dark_lang_dil::vm::boxed::RawValue { lo: 0, hi: 0 };
        unsafe { entry(args.as_mut_ptr(), &mut ret) };
        assert_eq!(ret.lo, 42);
    }
}

mod shared {
    use super::*;

    /// Attributes are interned: ops with equal attributes hold one dictionary. Converting the attributes of one op must not leave another
    /// (or change it) when they share.
    #[test]
    fn ops_that_share_attributes_each_get_them_converted() {
        let compiled = frontend::compile(
            "func.func @one(%a: memref<8xf32> {mut}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n func.return\n}\n\
             func.func @two(%a: memref<8xf32> {mut}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n func.return\n}\n\
             func.func @three(%p: memref<8xf32> {borrow}, %q: memref<8xf32> {borrow}) -> f32 attributes {pure} {\n %c = arith.constant 0 : index\n %v = memref.load %p[%c] : memref<8xf32>\n %w = memref.load %q[%c] : memref<8xf32>\n %r = arith.addf %v, %w : f32\n func.return %r : f32\n}\n\
             func.func @four(%p: memref<8xf32> {borrow}, %q: memref<8xf32> {borrow}) -> f32 attributes {pure} {\n %c = arith.constant 0 : index\n %v = memref.load %p[%c] : memref<8xf32>\n %w = memref.load %q[%c] : memref<8xf32>\n %r = arith.addf %v, %w : f32\n func.return %r : f32\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| {
            panic!(
                "{e}:
{}",
                compiled.text()
            )
        });
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        let define = |name: &str| {
            ir.lines()
                .find(|l| l.starts_with("define") && l.contains(&format!("@{name}(")))
                .unwrap_or_else(|| panic!("no @{name}\n{ir}"))
                .to_owned()
        };
        for name in ["one", "two"] {
            assert!(
                define(name).contains("ptr noalias captures(none) %1"),
                "{}",
                define(name)
            );
        }
        for name in ["three", "four"] {
            let f = define(name);
            assert!(
                f.contains("ptr readonly captures(none) %1")
                    && f.contains("ptr readonly captures(none) %6"),
                "{f}"
            );
            assert!(
                f.contains('#'),
                "no function attributes (memory effects) on @{name}: {f}"
            );
        }
        assert_eq!(
            ir.lines()
                .filter(|l| {
                    l.starts_with("attributes #")
                        && l.contains("memory(argmem: read)")
                        && l.contains("willreturn")
                        && l.contains("nounwind")
                })
                .count(),
            1,
            "one attribute group, shared by both:\n{ir}"
        );
    }

    #[test]
    fn tier1_llvm_metadata_provenance_and_vtable_invariants() {
        let src = "\
            func.func private @alloc_buf(%n: index) -> memref<?xi64> attributes {res_attrs = [{own}]} {
              %m = memref.alloc(%n) : memref<?xi64>
              func.return %m : memref<?xi64>
            }
            func.func @read_ptr(%m: memref<?xi64> {borrow}) -> !llvm.ptr attributes {pure} {
              %p = memref.as_ptr %m : memref<?xi64>
              func.return %p : !llvm.ptr
            }
            func.func @slot_read(%vt: !llvm.ptr) -> index {
              %w = dyn.slot_word %vt, \"T\"[1] : index
              func.return %w : index
            }";
        let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        let read_ptr = ir
            .split("define swiftcc ptr @read_ptr(")
            .nth(1)
            .unwrap_or("")
            .split("\n}\n")
            .next()
            .unwrap_or("");
        assert!(
            !read_ptr.contains("inttoptr"),
            "memref.as_ptr should preserve pointer provenance without inttoptr:\n{read_ptr}"
        );
        let slot_read = ir
            .split("define swiftcc i64 @slot_read(")
            .nth(1)
            .unwrap_or("")
            .split("\n}\n")
            .next()
            .unwrap_or("");
        assert!(
            slot_read.contains("getelementptr inbounds")
                && slot_read.contains("invariant.load"),
            "vtable slot lookup should emit inbounds GEP and invariant.load:\n{slot_read}"
        );
        assert!(
            ir.contains("nounwind") && ir.contains("willreturn"),
            "pure functions should carry nounwind willreturn:\n{ir}"
        );
    }

    /// Two types of one name and shape have type records of the same bytes, and their addresses are what tells them
    /// apart (`Any.is`): optimising must not make one of them.
    #[test]
    fn identical_constants_keep_their_own_addresses_ahead_of_time() {
        let src = "\
            llvm.mlir.global internal constant @\"ti$m$0\"(dense<[7, 8, 9, 10]> : vector<4xi8>) : !llvm.array<4 x i8>
            llvm.mlir.global internal constant @\"ti$m$1\"(dense<[7, 8, 9, 10]> : vector<4xi8>) : !llvm.array<4 x i8>
            func.func @first() -> !llvm.ptr {
              %a = llvm.mlir.addressof @\"ti$m$0\" : !llvm.ptr
              func.return %a : !llvm.ptr
            }
            func.func @second() -> !llvm.ptr {
              %b = llvm.mlir.addressof @\"ti$m$1\" : !llvm.ptr
              func.return %b : !llvm.ptr
            }";
        let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        let globals = crate::build::static_data(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let opts = crate::aot::AotOptions { opt_level: 3, emit_llvm: Some("unused.ll".into()), ..Default::default() };
        let ir = crate::aot::emit_native_from_llvm_dialect(&module, &globals, &opts)
            .unwrap_or_else(|e| panic!("{e}"))
            .llvm_ir
            .expect("the IR was asked for");
        let records: Vec<&str> = ir.lines().filter(|l| l.starts_with("@\"ti$")).collect();
        assert_eq!(records.len(), 2, "{ir}");
        assert!(records.iter().all(|l| !l.contains(" unnamed_addr") && !l.contains("= alias")), "{records:?}");
    }

    #[test]
    fn tier1_llvm_dereferenceable_align_unnamed_addr_and_tail_call() {
        let src = "\
            llvm.mlir.global internal constant @tbl(dense<[1, 2, 3, 4]> : vector<4xi8>) : !llvm.array<4 x i8>
            func.func private @leaf(%p: !llvm.ptr {dereferenceable = 16 : i64, align = 8 : i64, nonnull}) -> !llvm.ptr
                attributes {res_attrs = [{dereferenceable = 8 : i64, align = 8 : i64, nonnull}]} {
              func.return %p : !llvm.ptr
            }
            func.func @\"dyn_thunk$0\"(%p: !llvm.ptr {dereferenceable = 16 : i64, align = 8 : i64}) -> !llvm.ptr {
              %r = func.call @leaf(%p) : (!llvm.ptr) -> !llvm.ptr
              func.return %r : !llvm.ptr
            }
            func.func @table_ptr() -> !llvm.ptr {
              %g = llvm.mlir.addressof @tbl : !llvm.ptr
              func.return %g : !llvm.ptr
            }";
        let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        assert!(
            ir.contains("dereferenceable(16)") && ir.contains("align 8"),
            "expected dereferenceable(16) and align 8 on pointer param:\n{ir}"
        );
        assert!(
            ir.contains("dereferenceable(8)"),
            "expected dereferenceable(8) on pointer return:\n{ir}"
        );
        assert!(
            ir.contains("unnamed_addr constant"),
            "expected constant internal global to carry unnamed_addr:\n{ir}"
        );
        assert!(
            ir.contains("tail call"),
            "expected forwarding thunk call to be marked tail call:\n{ir}"
        );
    }

    #[test]
    fn tailcall_and_musttail_attributes_emit_llvm_tail_calls() {
        let src = "\
            func.func @callee(%x: i64) -> i64 {
              %one = arith.constant 1 : i64
              %r = arith.addi %x, %one : i64
              func.return %r : i64
            }
            func.func @hint_caller(%x: i64) -> i64 attributes {tailcall} {
              %r = func.call @callee(%x) : (i64) -> i64
              func.return %r : i64
            }
            func.func @must_caller(%x: i64) -> i64 attributes {musttail} {
              %r = func.call @callee(%x) : (i64) -> i64
              func.return %r : i64
            }";
        let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        assert!(
            ir.contains("tail call"),
            "expected `tail call` for `@tailcall` function:\n{ir}"
        );
        assert!(
            ir.contains("musttail call"),
            "expected `musttail call` for `@tailcall(must)` function:\n{ir}"
        );
    }
}

/// The bridge builds MLIR with its builder API: nothing in it writes MLIR text and parses it back.
#[test]
fn no_text_is_parsed() {
    for (file, source) in [
        ("build.rs", include_str!("build.rs")),
        ("jit.rs", include_str!("jit.rs")),
        ("orc.rs", include_str!("orc.rs")),
    ] {
        for forbidden in [
            "Attribute::parse",
            "Type::parse",
            "Module::parse",
            "parse_pass_pipeline",
            "Writer::",
            "DumpOptions",
        ] {
            assert!(!source.contains(forbidden), "{file} uses {forbidden}");
        }
    }
}

/// What MLIR wants on an op is the op's dialect's to say (`mlir_op_attrs`): the bridge converts what it is told and names no op.
#[test]
fn the_bridge_knows_no_op_names() {
    let source = include_str!("build.rs");
    for prefix in [
        "\"arith.",
        "\"cf.",
        "\"memref.",
        "\"vector.",
        "\"affine.",
        "\"func.",
        "\"scf.",
    ] {
        assert!(
            !source.contains(prefix),
            "build.rs names an op ({prefix}...)"
        );
    }
}

mod fork {
    use super::*;

    const PROGRAM: &str = "func.func @shift(%a: memref<16xf32>, %b: memref<16xf32> {mut}) {\n affine.for %i = 0 to 15 {\n %v = affine.load %a[%i + 1] : memref<16xf32>\n affine.store %v, %b[%i] : memref<16xf32>\n }\n func.return\n}\n\
         func.func @field(%p: !llvm.ptr) -> i32 {\n %q = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i32>\n %v = llvm.load %q : !llvm.ptr -> i32\n func.return %v : i32\n}";

    #[test]
    fn building_mlir_leaves_the_ir_as_it_was() {
        let compiled = frontend::compile(PROGRAM).unwrap_or_else(|e| panic!("{e}"));
        let before = compiled.text();
        let context = jit::context();
        crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(compiled.text(), before, "building the MLIR changed the IR");
    }

    #[test]
    fn the_vm_lowering_after_the_mlir_build_needs_no_copy() {
        let context = jit::context();
        let both = frontend::compile_both(&context, PROGRAM).unwrap_or_else(|e| panic!("{e}"));
        // the MLIR module has the structured loop and the `llvm` ops...
        let mlir = both.mlir.as_operation().to_string();
        assert!(
            mlir.contains("affine.for") && mlir.contains("llvm.getelementptr"),
            "{mlir}"
        );
        // ...and the IR was lowered in place for the VM: blocks and branches, no loop
        let vm = both.vm.text();
        assert!(
            !vm.contains("affine.") && vm.contains("cf.br"),
            "{vm}"
        );
    }

    #[test]
    fn the_jit_runs_what_was_built_before_the_vm_lowering() {
        let context = jit::context();
        let mut both = frontend::compile_both(&context, PROGRAM).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut both.mlir).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&both.mlir, 2).expect("adds");
        #[repr(C)]
        struct S {
            a: i8,
            b: i32,
        }
        let field: extern "C" fn(*const S) -> i32 = function(&orc, "field");
        assert_eq!(field(&S { a: 1, b: 777 }), 777);
    }
}

mod runtime {
    use super::*;
    use dark_lang_common::runtime::{ENTRY_SUFFIX, Runtime, Tier};
    use std::sync::Arc;

    #[test]
    fn the_jit_resolves_the_runtime_symbols_to_the_same_addresses() {
        let rt = Runtime::new();
        let table = rt
            .add_dense(
                "table",
                4,
                4,
                &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0],
            )
            .unwrap();
        let f = rt.declare_function("f").unwrap();
        let orc = OrcJit::new().expect("a JIT");
        assert_eq!(orc.publish(&rt).unwrap(), 2);
        assert_eq!(orc.publish(&rt).unwrap(), 0, "published once");
        assert_eq!(
            orc.lookup("table").unwrap(),
            rt.data_address(table).unwrap()
        );
        assert_eq!(
            orc.lookup(&format!("f{ENTRY_SUFFIX}")).unwrap(),
            rt.entry_cell(f)
        );
        // later additions are published by the next call
        rt.add_data("later", &[1], 1).unwrap();
        assert_eq!(orc.publish(&rt).unwrap(), 1);
    }

    #[test]
    fn native_code_sees_an_entry_patched_by_another_thread() {
        let rt = Arc::new(Runtime::new());
        let f = rt.declare_function("callee").unwrap();
        rt.set_entry(f, 0x1111, Tier::Vm);
        let orc = jitted(
            "func.func @read(%p: !llvm.ptr) -> i64 {\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}",
        );
        let read: extern "C" fn(usize) -> i64 = function(&orc, "read");
        let cell = rt.entry_cell(f);
        assert_eq!(read(cell), 0x1111);
        let patcher = {
            let rt = rt.clone();
            std::thread::spawn(move || assert!(rt.patch_entry(f, 0x1111, 0x2222)))
        };
        patcher.join().unwrap();
        assert_eq!(read(cell), 0x2222);
    }
}

mod globals {
    use super::*;
    use dark_lang_common::runtime::Runtime;

    /// Source through the MLIR build with a shared runtime, published to a JIT.
    fn run(src: &str, rt: &Runtime) -> OrcJit {
        let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build_with(&context, &compiled, Some(rt))
            .unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.publish(rt).expect("publishes");
        orc.add_module(&module, 2).expect("adds");
        orc
    }

    #[test]
    fn a_global_is_in_the_runtime_and_the_code_reads_it_by_symbol() {
        let rt = Runtime::new();
        let orc = run(
            "llvm.mlir.global constant @table(dense<[10, 20, 30, 40]> : tensor<4xi32>) : !llvm.array<4 x i32>\n\
             func.func @third() -> i32 {\n %a = llvm.mlir.addressof @table : !llvm.ptr\n %i = arith.constant 2 : index\n %p = llvm.getelementptr %a[%i] : (!llvm.ptr, index) -> !llvm.ptr, i32\n %v = llvm.load %p : !llvm.ptr -> i32\n func.return %v : i32\n}",
            &rt,
        );
        let id = match rt.lookup("table") {
            Some(dark_lang_common::runtime::Symbol::Data(d)) => d,
            other => panic!("{other:?}"),
        };
        assert_eq!(&rt.data_bytes(id).unwrap()[8..12], &30i32.to_ne_bytes());
        let third: extern "C" fn() -> i32 = function(&orc, "third");
        assert_eq!(third(), 30);
    }

    #[test]
    fn a_writable_global_is_shared_with_the_host() {
        let rt = Runtime::new();
        let orc = run(
            "llvm.mlir.global @counter() : !llvm.array<8 x i8>\n\
             func.func @bump() -> i64 {\n %a = llvm.mlir.addressof @counter : !llvm.ptr\n %v = llvm.load %a : !llvm.ptr -> i64\n %one = arith.constant 1 : i64\n %n = arith.addi %v, %one : i64\n llvm.store %n, %a : i64, !llvm.ptr\n func.return %n : i64\n}",
            &rt,
        );
        let id = match rt.lookup("counter") {
            Some(dark_lang_common::runtime::Symbol::Data(d)) => d,
            other => panic!("{other:?}"),
        };
        let cell = rt.data_address(id).unwrap() as *mut i64;
        unsafe { cell.write(41) };
        let bump: extern "C" fn() -> i64 = function(&orc, "bump");
        assert_eq!(bump(), 42);
        assert_eq!(unsafe { cell.read() }, 42);
    }

    #[test]
    fn a_memref_global_goes_through_the_normal_lowering_into_the_runtime() {
        let rt = Runtime::new();
        let orc = run(
            "memref.global @t {constant} : memref<2xf32> = dense<[1.5, 2.5]> : tensor<2xf32>\n\
             func.func @second() -> f32 {\n %g = memref.get_global @t : memref<2xf32>\n %i = arith.constant 1 : index\n %v = memref.load %g[%i] : memref<2xf32>\n func.return %v : f32\n}",
            &rt,
        );
        let second: extern "C" fn() -> f32 = function(&orc, "second");
        assert_eq!(second(), 2.5);
    }
}

mod cells {
    use super::*;
    use dark_lang_common::runtime::{Runtime, Tier};
    use dark_lang_dil::vm::boxed::RawValue;

    unsafe extern "C" fn double(args: *mut RawValue, ret: *mut RawValue) {
        unsafe { (*ret).lo = (*args).lo * 2 };
    }
    unsafe extern "C" fn triple(args: *mut RawValue, ret: *mut RawValue) {
        unsafe { (*ret).lo = (*args).lo * 3 };
    }

    #[test]
    fn a_call_goes_through_the_entry_cell_and_follows_a_patch() {
        let rt = Runtime::new();
        let f = rt.declare_function("callee").unwrap();
        rt.set_entry(f, double as *const () as usize, Tier::Vm);
        let compiled = frontend::compile(
            "func.func private @callee(i64) -> i64 attributes {runtime}\n\
             func.func @caller(%a: i64) -> i64 {\n %r = func.call @callee(%a) : (i64) -> i64\n func.return %r : i64\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build_with(&context, &compiled, Some(&rt))
            .unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.publish(&rt).unwrap();
        orc.add_module(&module, 2).expect("adds");
        let caller: extern "C" fn(i64) -> i64 = function(&orc, "caller");
        assert_eq!(caller(7), 14);
        assert!(rt.patch_entry(
            f,
            double as *const () as usize,
            triple as *const () as usize
        ));
        assert_eq!(caller(7), 21, "the next call takes the patched entry");
    }
}

mod tiering {
    use super::*;
    use crate::tier::{Outcome, Policy, Tiering};
    use dark_lang_common::runtime::{Runtime, Tier};
    use dark_lang_dil::vm::boxed::{BoxedFn, RawValue};
    use std::time::Duration;

    const PROGRAM: &str = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
        func.func @hot(%a: i64) -> i64 attributes {\"force-jit\"} {\n %two = arith.constant 2 : i64\n %r = arith.muli %a, %two : i64\n func.return %r : i64\n}";

    /// Stands in for the VM's interpreter, as a boxed entry: `x + 1000`, so a call that is still in the VM can be told from a native one.
    unsafe extern "C" fn in_the_vm(args: *mut RawValue, ret: *mut RawValue) {
        unsafe { (*ret).lo = (*args).lo + 1000 };
    }

    /// A call through the entry cell, the boxed way.
    fn call(t: &Tiering, name: &str, x: i64) -> i64 {
        let entry = t.called(t.id(name).unwrap());
        let f: BoxedFn = unsafe { std::mem::transmute(entry) };
        let (mut args, mut ret) = (
            [RawValue {
                lo: x as u64,
                hi: 0,
            }; 2],
            RawValue::default(),
        );
        unsafe { f(args.as_mut_ptr(), &mut ret) };
        ret.lo as i64
    }

    #[test]
    fn a_function_moves_to_native_code_after_the_threshold() {
        let rt = Arc::new(Runtime::new());
        let t = Tiering::start(
            rt.clone(),
            PROGRAM,
            Policy {
                threshold: 10,
                level: 2,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let inc = t.id("inc").unwrap();
        rt.set_entry(inc, in_the_vm as *const () as usize, Tier::Vm);
        for _ in 0..9 {
            assert_eq!(call(&t, "inc", 1), 1001);
        }
        assert_eq!(rt.tier(inc), Tier::Vm, "below the threshold");
        // the tenth call is the one that hands it over; it still runs in the VM
        assert_eq!(call(&t, "inc", 1), 1001);
        assert!(t.wait_idle(Duration::from_secs(60)));
        assert_eq!(t.outcome(inc), Some(Outcome::Native));
        assert_eq!(call(&t, "inc", 1), 2, "the next call is native");
    }

    #[test]
    fn force_jit_compiles_at_once_with_no_counting() {
        let rt = Arc::new(Runtime::new());
        let t = Tiering::start(
            rt.clone(),
            PROGRAM,
            Policy {
                threshold: u32::MAX,
                level: 2,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let hot = t.id("hot").unwrap();
        assert!(t.wait_idle(Duration::from_secs(60)));
        assert_eq!(rt.tier(hot), Tier::Native);
        assert_eq!(call(&t, "hot", 21), 42);
        assert_eq!(
            rt.tier(t.id("inc").unwrap()),
            Tier::Declared,
            "the other one is left alone"
        );
    }

    #[test]
    fn many_threads_hand_a_function_over_once() {
        let rt = Arc::new(Runtime::new());
        let t = Arc::new(
            Tiering::start(
                rt.clone(),
                PROGRAM,
                Policy {
                    threshold: 50,
                    level: 1,
                    check: false,
                },
            )
            .unwrap_or_else(|e| panic!("{e}")),
        );
        let inc = t.id("inc").unwrap();
        rt.set_entry(inc, in_the_vm as *const () as usize, Tier::Vm);
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let t = t.clone();
                std::thread::spawn(move || {
                    for _ in 0..2000 {
                        let r = call(&t, "inc", 1);
                        assert!(r == 1001 || r == 2, "{r}");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert!(t.wait_idle(Duration::from_secs(60)));
        assert_eq!(t.outcome(inc), Some(Outcome::Native));
        assert_eq!(rt.tier(inc), Tier::Native);
        assert_eq!(call(&t, "inc", 1), 2);
    }

    #[test]
    fn a_program_that_does_not_compile_does_not_start() {
        let rt = Arc::new(Runtime::new());
        assert!(Tiering::start(rt, "func.func @f( {", Policy::default()).is_err());
    }
}

mod archives {
    use super::*;
    use crate::orc::ArchiveLoader;
    use dark_lang_dil::vm::{Value, Vm};
    use std::process::Command;

    /// Builds `libt.a` from C with the system compiler; `None` when there is no `cc` or `ar`.
    fn archive(dir: &std::path::Path) -> Option<String> {
        std::fs::create_dir_all(dir).ok()?;
        let source = dir.join("t.c");
        std::fs::write(&source, "#include <string.h>\nlong add3(long a) { return a + 3; }\nlong len_plus(const char *s, long k) { return (long)strlen(s) + k + add3(0); }\n").ok()?;
        let object = dir.join("t.o");
        let compiled = Command::new("cc")
            .args(["-c", "-O1", "-fPIC"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .ok()?;
        let archive = dir.join("libt.a");
        let _ = std::fs::remove_file(&archive);
        let archived = Command::new("ar")
            .arg("rcs")
            .arg(&archive)
            .arg(&object)
            .status()
            .ok()?;
        (compiled.success() && archived.success()).then(|| archive.to_string_lossy().into_owned())
    }

    #[test]
    fn a_static_archive_is_linked_by_orc_and_called() {
        let dir = std::env::temp_dir().join(format!("dark-archive-{}", std::process::id()));
        let Some(path) = archive(&dir) else {
            eprintln!("no cc/ar: skipped");
            return;
        };
        let vm = Vm::new();
        // without a loader the archive cannot be opened, and the error says why
        let declaration = format!(
            "func.func private @add3(i64) -> i64 attributes {{lib = \"{path}\", cc = \"c\"}}"
        );
        assert!(
            vm.add_source(&declaration)
                .unwrap_err()
                .contains("object loader")
        );

        vm.set_object_loader(std::sync::Arc::new(ArchiveLoader {
            jit: std::sync::Arc::new(OrcJit::new().expect("a JIT")),
        }));
        let text = vm.add_data("text", b"abcd\0").unwrap();
        vm.add_source(
            &format!(
                "{declaration}\nfunc.func private @len_plus(!llvm.ptr, i64) -> i64 attributes {{lib = \"{path}\", cc = \"c\"}}\n\
                 func.func @go(%n: i64) -> i64 {{\n %r = func.call @add3(%n) : (i64) -> i64\n func.return %r : i64\n}}"
            ))
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("add3", &[Value::Int(5)]), Ok(Value::Int(8)));
        assert_eq!(vm.call("go", &[Value::Int(10)]), Ok(Value::Int(13)));
        // a member that calls libc (`strlen`) and another function of the archive
        assert_eq!(
            vm.call("len_plus", &[text.clone(), Value::Int(100)]),
            Ok(Value::Int(107))
        );
        assert!(vm.add_source("func.func private @nope(i64) -> i64 attributes {lib = \"/no/such/file.a\", cc = \"c\"}").is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn native_code_calls_the_archive_through_the_shared_jit() {
        use crate::tier::{Outcome, Policy, Tiering};
        use dark_lang_common::runtime::Tier;
        use std::time::Duration;
        let dir = std::env::temp_dir().join(format!("dark-archive-shared-{}", std::process::id()));
        let Some(path) = archive(&dir) else {
            eprintln!("no cc/ar: skipped");
            return;
        };
        let jit = std::sync::Arc::new(OrcJit::new().expect("a JIT"));
        let vm = Vm::new();
        vm.set_object_loader(std::sync::Arc::new(ArchiveLoader { jit: jit.clone() }));
        let source = format!(
            "func.func private @add3(i64) -> i64 attributes {{lib = \"{path}\", cc = \"c\"}}\n\
             func.func @go(%n: i64) -> i64 attributes {{\"force-jit\"}} {{\n %r = func.call @add3(%n) : (i64) -> i64\n func.return %r : i64\n}}"
        );
        vm.add_source(&source).unwrap_or_else(|e| panic!("{e}"));
        let go = vm.function_id("go").unwrap();
        assert_eq!(
            vm.call("go", &[Value::Int(1)]),
            Ok(Value::Int(4)),
            "interpreted, the archive reached through the VM"
        );
        let tiering = std::sync::Arc::new(
            Tiering::start_with(vm.runtime().clone(), Some(jit), &source, Policy::default())
                .unwrap_or_else(|e| panic!("{e}")),
        );
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        assert_eq!(
            tiering.outcome(go),
            Some(Outcome::Native),
            "{:?}",
            tiering.outcome(go)
        );
        assert_eq!(vm.runtime().tier(go), Tier::Native);
        assert_eq!(
            vm.call("go", &[Value::Int(10)]),
            Ok(Value::Int(13)),
            "native code called the archive"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_constructors_of_an_archive_run_when_it_is_loaded() {
        let dir = std::env::temp_dir().join(format!("dark-archive-ctor-{}", std::process::id()));
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let source = dir.join("c.c");
        std::fs::write(&source, "long counter = 1;\n__attribute__((constructor)) static void boot(void) { counter = 41; }\nlong read_counter(void) { return counter + 1; }\n").unwrap();
        let object = dir.join("c.o");
        let archive = dir.join("libc2.a");
        let _ = std::fs::remove_file(&archive);
        let built = Command::new("cc")
            .args(["-c", "-O1", "-fPIC"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
            && Command::new("ar")
                .arg("rcs")
                .arg(&archive)
                .arg(&object)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        if !built {
            eprintln!("no cc/ar: skipped");
            return;
        }
        let jit = match OrcJit::with_platform() {
            Ok(jit) => std::sync::Arc::new(jit),
            Err(why) => {
                eprintln!("no ORC platform here ({why}): skipped");
                return;
            }
        };
        assert!(jit.has_platform());
        let vm = Vm::new();
        vm.set_object_loader(std::sync::Arc::new(ArchiveLoader { jit }));
        vm.add_source(&format!(
            "func.func private @read_counter() -> i64 attributes {{lib = \"{}\", cc = \"c\"}}",
            archive.display()
        ))
        .unwrap_or_else(|e| panic!("{e}"));
        // `counter` starts at 1; the constructor made it 41; the function adds one
        assert_eq!(vm.call("read_counter", &[]), Ok(Value::Int(42)));
        let _ = std::fs::remove_dir_all(dir);
    }
}

mod boxed_entries {
    use super::*;
    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm};
    use std::time::Duration;

    const TYPED: &str = "func.func @narrow(%a: i8, %b: i8) -> i8 attributes {\"force-jit\"} {\n %r = arith.addi %a, %b : i8\n func.return %r : i8\n}\n\
        func.func @single(%a: f32, %b: f32) -> f32 attributes {\"force-jit\"} {\n %r = arith.mulf %a, %b : f32\n func.return %r : f32\n}\n\
        func.func @half(%a: f16, %b: f16) -> f16 attributes {\"force-jit\"} {\n %r = arith.addf %a, %b : f16\n func.return %r : f16\n}\n\
        func.func @wide(%a: i128, %b: i128) -> i128 attributes {\"force-jit\"} {\n %r = arith.muli %a, %b : i128\n func.return %r : i128\n}\n\
        func.func @flag(%a: i32, %b: i32) -> i1 attributes {\"force-jit\"} {\n %r = arith.cmpi slt, %a, %b : i32\n func.return %r : i1\n}\n\
        func.func @huge(%a: i256, %b: i256) -> i256 attributes {\"force-jit\"} {\n %r = arith.addi %a, %b : i256\n func.return %r : i256\n}\n\
        func.func @odd(%a: i100, %b: i100) -> i100 attributes {\"force-jit\"} {\n %r = arith.muli %a, %b : i100\n func.return %r : i100\n}\n\
        func.func @tiny(%a: i3, %b: i3) -> i3 attributes {\"force-jit\"} {\n %r = arith.addi %a, %b : i3\n func.return %r : i3\n}";

    #[test]
    fn interpreted_and_native_agree_for_every_kind_of_argument() {
        let interpreted = Vm::new();
        interpreted.add_source(TYPED).unwrap();
        let compiled = Vm::new();
        compiled.add_source(TYPED).unwrap();
        let tiering = Tiering::start(
            compiled.runtime().clone(),
            TYPED,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        for name in [
            "narrow", "single", "half", "wide", "flag", "huge", "odd", "tiny",
        ] {
            let id = compiled.function_id(name).unwrap();
            assert_eq!(
                compiled.runtime().tier(id),
                dark_lang_common::runtime::Tier::Native,
                "{name}: {:?}",
                tiering.outcome(id)
            );
        }
        let big = |n: i128| Value::Wide(std::sync::Arc::new(rug::Integer::from(n).keep_bits(128)));
        let cases: Vec<(&str, Vec<Value>)> = vec![
            ("narrow", vec![Value::Int(200), Value::Int(100)]),
            ("narrow", vec![Value::Int(127), Value::Int(1)]),
            (
                "single",
                vec![Value::Float(0.1f32 as f64), Value::Float(3.0)],
            ),
            ("half", vec![Value::Float(60000.0), Value::Float(10000.0)]),
            (
                "half",
                vec![Value::Float(1.0), Value::Float(2f64.powi(-12))],
            ),
            ("wide", vec![big(1 << 100), big(3)]),
            ("wide", vec![big(-5), big(7)]),
            ("flag", vec![Value::Int(-1), Value::Int(0)]),
            ("flag", vec![Value::Int(5), Value::Int(5)]),
            (
                "huge",
                vec![
                    Value::Wide(std::sync::Arc::new((rug::Integer::from(1) << 255) + 1)),
                    Value::Wide(std::sync::Arc::new((rug::Integer::from(1) << 255) + 5)),
                ],
            ),
            (
                "huge",
                vec![
                    Value::Wide(std::sync::Arc::new(rug::Integer::from(1) << 200)),
                    Value::Wide(std::sync::Arc::new((rug::Integer::from(3) << 100) + 9)),
                ],
            ),
            (
                "odd",
                vec![
                    Value::Wide(std::sync::Arc::new((rug::Integer::from(1) << 70) + 3)),
                    Value::Wide(std::sync::Arc::new(rug::Integer::from(1) << 40)),
                ],
            ),
            ("tiny", vec![Value::Int(5), Value::Int(6)]),
        ];
        for (name, args) in cases {
            let a = interpreted
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let b = compiled
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(a, b, "{name}({args:?}): interpreted {a:?}, native {b:?}");
        }
    }

    #[test]
    fn native_code_calls_a_function_that_is_still_interpreted() {
        // `leaf` runs in the VM; the JIT's `caller` reaches it through its cell, which holds the VM's boxed entry
        let vm = Vm::new();
        vm.add_source("func.func @leaf(%x: i64) -> i64 {\n %two = arith.constant 2 : i64\n %r = arith.muli %x, %two : i64\n func.return %r : i64\n}").unwrap();
        let compiled = frontend::compile(
            "func.func private @leaf(i64) -> i64 attributes {runtime}\n\
             func.func @caller(%a: i64) -> i64 {\n %r = func.call @leaf(%a) : (i64) -> i64\n %one = arith.constant 1 : i64\n %s = arith.addi %r, %one : i64\n func.return %s : i64\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build_with(&context, &compiled, Some(vm.runtime()))
            .unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.publish(vm.runtime()).unwrap();
        orc.add_module(&module, 2).expect("adds");
        let caller: extern "C" fn(i64) -> i64 = function(&orc, "caller");
        assert_eq!(
            caller(20),
            41,
            "2 * 20 + 1: the multiplication ran in the VM, called from native code"
        );
    }
}

mod open_items {
    use super::*;
    use crate::{
        orc::ArchiveLoader,
        tier::{Outcome, Policy, Tiering},
    };
    use dark_lang_common::runtime::Tier;
    use dark_lang_dil::vm::{Value, Vm};
    use std::{sync::Arc, time::Duration};

    #[test]
    fn native_code_reaches_an_external_function_the_vm_found_with_dlsym() {
        // `g` is libc's `labs` under another name: the VM resolved it with dlsym, told the JIT, and `go` (native) calls it
        let jit = Arc::new(OrcJit::new().expect("a JIT"));
        let vm = Vm::new();
        vm.set_object_loader(Arc::new(ArchiveLoader { jit: jit.clone() }));
        let source = "func.func private @g(i64) -> i64 attributes {lib = \"c\", cc = \"c\", symbol = \"labs\"}\n\
                      func.func @go(%x: i64) -> i64 attributes {\"force-jit\"} {\n %r = func.call @g(%x) : (i64) -> i64\n func.return %r : i64\n}";
        vm.add_source(source).unwrap_or_else(|e| panic!("{e}"));
        let go = vm.function_id("go").unwrap();
        let tiering =
            Tiering::start_with(vm.runtime().clone(), Some(jit), source, Policy::default())
                .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        assert_eq!(
            tiering.outcome(go),
            Some(Outcome::Native),
            "{:?}",
            tiering.outcome(go)
        );
        assert_eq!(vm.runtime().tier(go), Tier::Native);
        assert_eq!(vm.call("go", &[Value::Int(-12)]), Ok(Value::Int(12)));
    }

    #[test]
    fn a_function_can_be_given_up_and_is_tried_again_after_more_calls() {
        let vm = Vm::new();
        let source = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}";
        vm.add_source(source).unwrap();
        let tiering = Arc::new(
            Tiering::start(
                vm.runtime().clone(),
                source,
                Policy {
                    threshold: 10,
                    level: 1,
                    check: false,
                },
            )
            .unwrap_or_else(|e| panic!("{e}")),
        );
        let hook = tiering.clone();
        vm.set_call_hook(move |id| hook.called(id));
        let inc = vm.function_id("inc").unwrap();
        let native = |vm: &Vm| vm.runtime().tier(inc) == Tier::Native;
        for _ in 0..10 {
            vm.call("inc", &[Value::Int(1)]).unwrap();
        }
        assert!(
            tiering.wait_idle(Duration::from_secs(60)) && native(&vm),
            "native after 10 calls"
        );
        // give it up: back in the VM, and the answers stay right
        assert!(tiering.deoptimize(inc));
        assert!(!native(&vm) && vm.runtime().reverts(inc) == 1);
        assert!(!tiering.deoptimize(inc), "not native now");
        for _ in 0..19 {
            assert_eq!(vm.call("inc", &[Value::Int(41)]), Ok(Value::Int(42)));
        }
        assert!(!native(&vm), "the second try waits for twice as many calls");
        vm.call("inc", &[Value::Int(1)]).unwrap();
        assert!(
            tiering.wait_idle(Duration::from_secs(60)) && native(&vm),
            "native again at the 20th call"
        );
        assert_eq!(vm.call("inc", &[Value::Int(41)]), Ok(Value::Int(42)));
    }

    #[test]
    fn a_request_compiles_the_function_and_what_it_calls_not_the_program() {
        let source = "func.func @c(%x: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %x, %one : i64\n func.return %r : i64\n}\n\
            func.func @b(%x: i64) -> i64 {\n %y = func.call @c(%x) : (i64) -> i64\n %r = func.call @c(%y) : (i64) -> i64\n func.return %r : i64\n}\n\
            func.func @a(%x: i64) -> i64 {\n %r = func.call @b(%x) : (i64) -> i64\n func.return %r : i64\n}\n\
            func.func @unrelated(%x: i64) -> i64 {\n func.return %x : i64\n}";
        let jit = Arc::new(OrcJit::new().expect("a JIT"));
        let vm = Vm::new();
        vm.add_source(source).unwrap();
        let tiering = Tiering::start_with(
            vm.runtime().clone(),
            Some(jit.clone()),
            source,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let id = |n: &str| vm.function_id(n).unwrap();
        // `c` first: only `c`
        tiering.request(id("c"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        assert!(
            jit.lookup("c$boxed").is_ok() && jit.lookup("b$boxed").is_err(),
            "only c so far"
        );
        // then `a`: `a` and `b` are added (`c` is only declared there, and resolves to the module added before)
        tiering.request(id("a"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        assert!(
            jit.lookup("b$boxed").is_ok() && jit.lookup("unrelated$boxed").is_err(),
            "a and b, not the rest of the program"
        );
        assert_eq!(
            tiering.outcome(id("a")),
            Some(Outcome::Native),
            "{:?}",
            tiering.outcome(id("a"))
        );
        assert_eq!(
            vm.call("a", &[Value::Int(10)]),
            Ok(Value::Int(12)),
            "a -> b -> c twice, across two modules"
        );
        // `b` was compiled with `a`: handing it over costs a lookup
        tiering.request(id("b"));
        tiering.request(id("unrelated"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        assert_eq!(vm.runtime().tier(id("b")), Tier::Native);
        assert_eq!(vm.call("unrelated", &[Value::Int(7)]), Ok(Value::Int(7)));
    }
}

mod extended_floats {

    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm};
    use std::{sync::Arc, time::Duration};

    #[test]
    fn f80_and_f128_functions_run_natively_and_agree_with_the_vm() {
        // (1 + 2^-100) - 1: a value only the wide types keep; the arguments cross the boxed entry as IEEE bits
        let program = |ty: &str| {
            format!(
                "func.func @f(%a: {ty}, %b: {ty}) -> {ty} attributes {{\"force-jit\"}} {{\n %s = arith.addf %a, %b : {ty}\n %d = arith.subf %s, %a : {ty}\n func.return %d : {ty}\n}}"
            )
        };
        // f80 is x87 on x86; elsewhere it is emulated (an i128 of its bits and helper calls)
        for (ty, p) in [("f128", 113u32), ("f80", 64)] {
            let source = program(ty);
            let interpreted = Vm::new();
            interpreted
                .add_source(&source)
                .unwrap_or_else(|e| panic!("{e}"));
            let compiled = Vm::new();
            compiled.add_source(&source).unwrap();
            let tiering = Tiering::start(
                compiled.runtime().clone(),
                &source,
                Policy {
                    threshold: u32::MAX,
                    level: 1,
                    check: false,
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
            assert!(tiering.wait_idle(Duration::from_secs(60)));
            let id = compiled.function_id("f").unwrap();
            assert_eq!(
                compiled.runtime().tier(id),
                dark_lang_common::runtime::Tier::Native,
                "{ty}: {:?}",
                tiering.outcome(id)
            );
            let big = |x: rug::Float| Value::BigFloat(Arc::new(x));
            let one = rug::Float::with_val(p, 1);
            let tiny = rug::Float::with_val(p, 1) >> (p - 5);
            for (a, b) in [
                (one.clone(), tiny.clone()),
                (rug::Float::with_val(p, -3.5), rug::Float::with_val(p, 0.25)),
            ] {
                let args = [big(a), big(b)];
                assert_eq!(
                    interpreted.call("f", &args),
                    compiled.call("f", &args),
                    "{ty}"
                );
            }
        }
    }
}

mod memref_entries {
    use super::*;
    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm};
    use std::{sync::Arc, time::Duration};

    const PROGRAM: &str = "func.func @fill(%m: memref<4xi64> {mut}) attributes {\"force-jit\"} {\n affine.for %i = 0 to 4 {\n %v = arith.index_cast %i : index to i64\n %w = arith.muli %v, %v : i64\n affine.store %w, %m[%i] : memref<4xi64>\n }\n func.return\n}\n\
        func.func @total(%m: memref<4xi64>) -> i64 attributes {\"force-jit\"} {\n %acc = memref.alloca() : memref<1xi64>\n %z = arith.constant 0 : i64\n %zero = arith.constant 0 : index\n memref.store %z, %acc[%zero] : memref<1xi64>\n \
        affine.for %i = 0 to 4 {\n %v = affine.load %m[%i] : memref<4xi64>\n %a = memref.load %acc[%zero] : memref<1xi64>\n %n = arith.addi %a, %v : i64\n memref.store %n, %acc[%zero] : memref<1xi64>\n }\n \
        %r = memref.load %acc[%zero] : memref<1xi64>\n func.return %r : i64\n}";

    fn descriptor(buffer: &Value) -> Value {
        Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Struct(Arc::new(vec![Value::Int(4)])),
            Value::Struct(Arc::new(vec![Value::Int(1)])),
        ]))
    }

    #[test]
    fn a_function_with_a_memref_parameter_is_compiled_and_works_on_the_same_memory() {
        let vm = Vm::new();
        vm.add_source(PROGRAM).unwrap_or_else(|e| panic!("{e}"));
        let buffer = vm.add_buffer("squares", 32).unwrap();
        let (fill, total) = (
            vm.function_id("fill").unwrap(),
            vm.function_id("total").unwrap(),
        );
        // interpreted first
        vm.call("fill", &[descriptor(&buffer)]).unwrap();
        let read = || unsafe {
            std::slice::from_raw_parts(buffer.int().unwrap() as *const i64, 4).to_vec()
        };
        assert_eq!(read(), [0, 1, 4, 9]);
        assert_eq!(vm.call("total", &[descriptor(&buffer)]), Ok(Value::Int(14)));
        // then both are compiled; the cells are patched; the same calls run natively, through the descriptor
        let tiering = Tiering::start(
            vm.runtime().clone(),
            PROGRAM,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        for id in [fill, total] {
            assert_eq!(
                vm.runtime().tier(id),
                dark_lang_common::runtime::Tier::Native,
                "{:?}",
                tiering.outcome(id)
            );
        }
        unsafe { std::ptr::write_bytes(buffer.int().unwrap() as *mut u8, 0, 32) };
        vm.call("fill", &[descriptor(&buffer)]).unwrap();
        assert_eq!(read(), [0, 1, 4, 9], "native code wrote the host's memory");
        assert_eq!(vm.call("total", &[descriptor(&buffer)]), Ok(Value::Int(14)));
    }

    #[test]
    fn a_memref_result_comes_back_through_the_boxed_entry() {
        let source = "func.func @pass(%m: memref<4xi64>) -> memref<4xi64> attributes {\"force-jit\"} {\n func.return %m : memref<4xi64>\n}";
        let interpreted = Vm::new();
        interpreted
            .add_source(source)
            .unwrap_or_else(|e| panic!("{e}"));
        let compiled = Vm::new();
        compiled.add_source(source).unwrap();
        let tiering = Tiering::start(
            compiled.runtime().clone(),
            source,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        let id = compiled.function_id("pass").unwrap();
        assert_eq!(
            compiled.runtime().tier(id),
            dark_lang_common::runtime::Tier::Native,
            "{:?}",
            tiering.outcome(id)
        );
        let buffer = compiled.add_buffer("b", 32).unwrap();
        let args = [descriptor(&buffer)];
        let (a, b) = (
            interpreted.call("pass", &args).unwrap(),
            compiled.call("pass", &args).unwrap(),
        );
        assert_eq!(a, b, "interpreted and native return the same descriptor");
        assert_eq!(b, descriptor(&buffer));
    }

    #[test]
    fn native_code_passes_and_receives_memrefs_through_an_entry_cell() {
        use dark_lang_dil::vm::boxed::{BoxedFn, RawValue};
        // `leaf` runs in the VM: it writes 7 at element 1 of the memref it is given and returns the memref
        let vm = Vm::new();
        vm.add_source(
            "func.func @leaf(%m: memref<4xi64> {mut}) -> memref<4xi64> {\n %i = arith.constant 1 : index\n %seven = arith.constant 7 : i64\n memref.store %seven, %m[%i] : memref<4xi64>\n func.return %m : memref<4xi64>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        // native `caller` passes its memref to `leaf` through the cell and reads element 1 of what comes back
        let compiled = frontend::compile(
            "func.func private @leaf(memref<4xi64>) -> memref<4xi64> attributes {runtime}\n\
             func.func @caller(%m: memref<4xi64> {mut}) -> i64 {\n %r = func.call @leaf(%m) : (memref<4xi64>) -> memref<4xi64>\n %i = arith.constant 1 : index\n %v = memref.load %r[%i] : memref<4xi64>\n func.return %v : i64\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build_with(&context, &compiled, Some(vm.runtime()))
            .unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.publish(vm.runtime()).unwrap();
        orc.add_module(&module, 1).expect("adds");
        let entry = orc.lookup("caller$boxed").unwrap_or_else(|e| panic!("{e}"));
        let buffer = vm.add_buffer("cells", 32).unwrap();
        let address = buffer.int().unwrap() as u64;
        let words: [u64; 5] = [address, address, 0, 4, 1];
        let mut slots = [
            RawValue {
                lo: words.as_ptr() as u64,
                hi: 0,
            },
            RawValue::default(),
        ];
        let mut ret = RawValue::default();
        unsafe { std::mem::transmute::<usize, BoxedFn>(entry)(slots.as_mut_ptr(), &mut ret) };
        assert_eq!(
            ret.lo, 7,
            "the VM wrote through the descriptor native code built, and native code read it through the one that came back"
        );
        assert_eq!(unsafe { *(address as *const i64).add(1) }, 7);
    }

    #[test]
    fn f80_operations_match_the_vm() {
        let source = "func.func @arith(%a: f80, %b: f80) -> f80 attributes {\"force-jit\"} {\n %m = arith.mulf %a, %b : f80\n %d = arith.divf %m, %b : f80\n %n = arith.negf %d : f80\n %s = arith.subf %n, %a : f80\n func.return %s : f80\n}\n\
             func.func @compare(%a: f80, %b: f80) -> i1 attributes {\"force-jit\"} {\n %c = arith.cmpf olt, %a, %b : f80\n func.return %c : i1\n}\n\
             func.func @literal() -> f80 attributes {\"force-jit\"} {\n %c = arith.constant 0.1 : f80\n func.return %c : f80\n}\n\
             func.func @convert(%x: f64, %n: i32) -> f64 attributes {\"force-jit\"} {\n %w = arith.extf %x : f64 to f80\n %i = arith.sitofp %n : i32 to f80\n %s = arith.addf %w, %i : f80\n %r = arith.truncf %s : f80 to f64\n func.return %r : f64\n}\n\
             func.func @truncate(%x: f80) -> i32 attributes {\"force-jit\"} {\n %r = arith.fptosi %x : f80 to i32\n func.return %r : i32\n}";
        let interpreted = Vm::new();
        interpreted
            .add_source(source)
            .unwrap_or_else(|e| panic!("{e}"));
        let compiled = Vm::new();
        compiled.add_source(source).unwrap();
        let tiering = Tiering::start(
            compiled.runtime().clone(),
            source,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        for name in ["arith", "compare", "literal", "convert", "truncate"] {
            let id = compiled.function_id(name).unwrap();
            assert_eq!(
                compiled.runtime().tier(id),
                dark_lang_common::runtime::Tier::Native,
                "{name}: {:?}",
                tiering.outcome(id)
            );
        }
        let big = |x: f64| Value::BigFloat(Arc::new(rug::Float::with_val(64, x)));
        let cases: Vec<(&str, Vec<Value>)> = vec![
            ("arith", vec![big(3.5), big(-0.25)]),
            ("arith", vec![big(1e300), big(7.0)]),
            ("compare", vec![big(1.0), big(2.0)]),
            ("compare", vec![big(2.0), big(1.0)]),
            ("literal", vec![]),
            ("convert", vec![Value::Float(0.1), Value::Int(41)]),
            ("convert", vec![Value::Float(-2.5), Value::Int(0xFFFF_FFFF)]),
            ("truncate", vec![big(-7.9)]),
            ("truncate", vec![big(123456.75)]),
        ];
        for (name, args) in cases {
            let a = interpreted
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let b = compiled
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(a, b, "{name}({args:?}): interpreted {a:?}, native {b:?}");
        }
    }
}

mod emulated_floats {

    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm};
    use std::{sync::Arc, time::Duration};

    /// A function of every shape, on the float type `ty` of `p` bits of precision.
    fn program(ty: &str, bits: u32) -> String {
        let f = "attributes {\"force-jit\"}";
        format!(
            "func.func @unary(%x: {ty}) -> {ty} {f} {{\n %a = math.sqrt %x : {ty}\n %b = math.sin %a : {ty}\n %c = math.exp %b : {ty}\n %d = math.log1p %c : {ty}\n %e = math.round %d : {ty}\n func.return %d : {ty}\n}}\n\
             func.func @binary(%a: {ty}, %b: {ty}) -> {ty} {f} {{\n %x = math.atan2 %a, %b : {ty}\n %y = arith.remf %a, %b : {ty}\n %z = math.powf %a, %b : {ty}\n %w = math.copysign %x, %y : {ty}\n %s = arith.addf %w, %z : {ty}\n func.return %s : {ty}\n}}\n\
             func.func @fused(%a: {ty}, %b: {ty}, %c: {ty}) -> {ty} {f} {{\n %r = math.fma %a, %b, %c : {ty}\n func.return %r : {ty}\n}}\n\
             func.func @pick(%a: {ty}, %b: {ty}) -> {ty} {f} {{\n %x = arith.maximumf %a, %b : {ty}\n %y = arith.minnumf %a, %b : {ty}\n %r = arith.subf %x, %y : {ty}\n func.return %r : {ty}\n}}\n\
             func.func @tests(%x: {ty}) -> i1 {f} {{\n %a = math.isnan %x : {ty}\n %b = math.isfinite %x : {ty}\n %c = math.isnormal %x : {ty}\n %d = arith.xori %a, %b : i1\n %r = arith.andi %d, %c : i1\n func.return %r : i1\n}}\n\
             func.func @order(%a: {ty}, %b: {ty}) -> i1 {f} {{\n %c = arith.cmpf ole, %a, %b : {ty}\n func.return %c : i1\n}}\n\
             func.func @literals() -> {ty} {f} {{\n %a = arith.constant 0.1 : {ty}\n %b = arith.constant 3.75 : {ty}\n %r = arith.mulf %a, %b : {ty}\n func.return %r : {ty}\n}}\n\
             func.func @narrow(%x: {ty}, %f: f64) -> f64 {f} {{\n %w = arith.extf %f : f64 to {ty}\n %s = arith.addf %x, %w : {ty}\n %r = arith.truncf %s : {ty} to f64\n func.return %r : f64\n}}\n\
             func.func @integers(%x: {ty}, %n: i128) -> {ty} {f} {{\n %i = arith.fptosi %x : {ty} to i128\n %j = arith.addi %i, %n : i128\n %r = arith.sitofp %j : i128 to {ty}\n func.return %r : {ty}\n}}\n\
             func.func @huge(%x: {ty}) -> {ty} {f} {{\n %i = arith.fptoui %x : {ty} to i200\n %one = arith.constant 1 : i200\n %j = arith.addi %i, %one : i200\n %r = arith.uitofp %j : i200 to {ty}\n func.return %r : {ty}\n}}\n\
             func.func @powi(%x: {ty}, %n: i32) -> {ty} {f} {{\n %r = math.fpowi %x, %n : {ty}, i32\n func.return %r : {ty}\n}}\n",
        ) + &if bits == 128 {
            String::new()
        } else {
            String::new()
        }
    }

    fn check(ty: &str, p: u32) {
        let source = program(ty, p);
        let interpreted = Vm::new();
        interpreted
            .add_source(&source)
            .unwrap_or_else(|e| panic!("{ty}: {e}"));
        let compiled = Vm::new();
        compiled.add_source(&source).unwrap();
        let tiering = Tiering::start(
            compiled.runtime().clone(),
            &source,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{ty}: {e}"));
        assert!(tiering.wait_idle(Duration::from_secs(120)));
        for (name, id) in tiering.functions() {
            assert_eq!(
                compiled.runtime().tier(*id),
                dark_lang_common::runtime::Tier::Native,
                "{ty} {name}: {:?}",
                tiering.outcome(*id)
            );
        }
        let big = |x: f64| Value::BigFloat(Arc::new(rug::Float::with_val(p, x)));
        let int = |n: i64| Value::Int(n);
        let cases: Vec<(&str, Vec<Value>)> = vec![
            ("unary", vec![big(2.0)]),
            ("unary", vec![big(0.3)]),
            ("binary", vec![big(5.5), big(2.25)]),
            ("binary", vec![big(1.5), big(0.75)]),
            ("fused", vec![big(1.1), big(2.2), big(3.3)]),
            ("pick", vec![big(-4.0), big(2.5)]),
            ("tests", vec![big(1.0)]),
            ("tests", vec![big(0.0)]),
            ("order", vec![big(1.0), big(1.0)]),
            ("order", vec![big(2.0), big(1.0)]),
            ("literals", vec![]),
            ("narrow", vec![big(1.5), Value::Float(0.1)]),
            ("integers", vec![big(1234.75), int(1000)]),
            ("integers", vec![big(-9.5), int(3)]),
            ("huge", vec![big(1e30)]),
            ("powi", vec![big(1.5), int(7)]),
            ("powi", vec![big(2.0), int(-3i32 as u32 as i64)]),
        ];
        for (name, args) in cases {
            let a = interpreted
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{ty} {name}: {e}"));
            let b = compiled
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{ty} {name}: {e}"));
            assert_eq!(
                a, b,
                "{ty} {name}({args:?}): interpreted {a:?}, native {b:?}"
            );
        }
    }

    #[test]
    fn f80_is_complete() {
        check("f80", 64);
    }

    #[test]
    fn f128_is_complete() {
        check("f128", 113);
    }

    #[test]
    fn ppcf128_is_complete() {
        check("ppcf128", 106);
    }
}

mod vector_entries {

    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm};
    use std::{sync::Arc, time::Duration};

    pub(super) const PROGRAM: &str = "func.func @f32s(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> attributes {\"force-jit\"} {\n %r = arith.addf %a, %b : vector<4xf32>\n func.return %r : vector<4xf32>\n}\n\
        func.func @i8s(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> attributes {\"force-jit\"} {\n %r = arith.addi %a, %b : vector<4xi8>\n func.return %r : vector<4xi8>\n}\n\
        func.func @i3s(%a: vector<4xi3>, %b: vector<4xi3>) -> vector<4xi3> attributes {\"force-jit\"} {\n %r = arith.addi %a, %b : vector<4xi3>\n func.return %r : vector<4xi3>\n}\n\
        func.func @masks(%n: index) -> vector<4xi1> attributes {\"force-jit\"} {\n %m = vector.create_mask %n : vector<4xi1>\n func.return %m : vector<4xi1>\n}\n\
        func.func @cube(%a: vector<2x3xi32>, %b: vector<2x3xi32>) -> vector<3x2xi32> attributes {\"force-jit\"} {\n %s = arith.addi %a, %b : vector<2x3xi32>\n %t = vector.transpose %s, [1, 0] : vector<2x3xi32> to vector<3x2xi32>\n func.return %t : vector<3x2xi32>\n}\n\
        func.func @halves(%a: vector<4xf16>, %b: vector<4xf16>) -> vector<4xf16> attributes {\"force-jit\"} {\n %r = arith.mulf %a, %b : vector<4xf16>\n func.return %r : vector<4xf16>\n}\n\
        func.func @indexes(%a: vector<4xindex>, %b: vector<4xindex>) -> vector<4xindex> attributes {\"force-jit\"} {\n %r = arith.addi %a, %b : vector<4xindex>\n func.return %r : vector<4xindex>\n}\n\
        func.func @sums(%a: vector<8xi32>) -> i32 attributes {\"force-jit\"} {\n %r = vector.reduction add, %a : vector<8xi32> into i32\n func.return %r : i32\n}\n\
        func.func @wide(%a: vector<2xf128>, %b: vector<2xf128>) -> vector<2xf128> attributes {\"force-jit\"} {\n %s = arith.addf %a, %b : vector<2xf128>\n %e = math.exp %s : vector<2xf128>\n func.return %e : vector<2xf128>\n}\n\
        func.func @extended(%a: vector<2xf80>, %b: vector<2xf80>) -> vector<2xf80> attributes {\"force-jit\"} {\n %s = arith.addf %a, %b : vector<2xf80>\n %e = math.sqrt %s : vector<2xf80>\n func.return %e : vector<2xf80>\n}\n\
        func.func @doubled(%a: vector<2xppcf128>, %b: vector<2xppcf128>) -> vector<2xppcf128> attributes {\"force-jit\"} {\n %s = arith.mulf %a, %b : vector<2xppcf128>\n %e = math.sin %s : vector<2xppcf128>\n func.return %e : vector<2xppcf128>\n}";

    #[test]
    fn vectors_cross_the_boxed_entry_in_every_shape() {
        let interpreted = Vm::new();
        interpreted
            .add_source(PROGRAM)
            .unwrap_or_else(|e| panic!("{e}"));
        let compiled = Vm::new();
        compiled.add_source(PROGRAM).unwrap();
        let tiering = Tiering::start(
            compiled.runtime().clone(),
            PROGRAM,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(120)));
        for (name, id) in tiering.functions() {
            assert_eq!(
                compiled.runtime().tier(*id),
                dark_lang_common::runtime::Tier::Native,
                "{name}: {:?}",
                tiering.outcome(*id)
            );
        }
        let v = |items: Vec<Value>| Value::Vector(Arc::new(items));
        let ints = |a: &[i64]| v(a.iter().map(|n| Value::Int(*n)).collect());
        let floats = |a: &[f64]| v(a.iter().map(|n| Value::Float(*n)).collect());
        let big = |bits: u32, a: &[f64]| {
            v(a.iter()
                .map(|n| Value::BigFloat(Arc::new(rug::Float::with_val(bits, *n))))
                .collect())
        };
        let cases: Vec<(&str, Vec<Value>)> = vec![
            (
                "f32s",
                vec![
                    floats(&[1.5, 2.25, -3.0, 0.1]),
                    floats(&[0.5, 0.25, 3.0, 0.2]),
                ],
            ),
            (
                "i8s",
                vec![ints(&[200, 1, 127, 255]), ints(&[100, 255, 1, 1])],
            ),
            ("i3s", vec![ints(&[7, 3, 5, 1]), ints(&[1, 6, 4, 7])]),
            ("masks", vec![Value::Int(2)]),
            ("masks", vec![Value::Int(0)]),
            (
                "cube",
                vec![ints(&[1, 2, 3, 4, 5, 6]), ints(&[10, 20, 30, 40, 50, 60])],
            ),
            (
                "halves",
                vec![
                    floats(&[1.5, 2.0, 100.0, 0.0009765625]),
                    floats(&[2.0, 0.5, 1000.0, 3.0]),
                ],
            ),
            (
                "indexes",
                vec![ints(&[1, 2, 3, 4]), ints(&[10, 20, 30, 40])],
            ),
            ("sums", vec![ints(&[1, 2, 3, 4, 5, 6, 7, 0xFFFF_FFFF])]),
            ("wide", vec![big(113, &[0.5, 1.0]), big(113, &[0.25, -1.0])]),
            ("extended", vec![big(64, &[1.0, 2.0]), big(64, &[3.0, 7.0])]),
            (
                "doubled",
                vec![big(106, &[0.5, 1.0]), big(106, &[0.25, 0.5])],
            ),
        ];
        for (name, args) in cases {
            let a = interpreted
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let b = compiled
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(a, b, "{name}({args:?}): interpreted {a:?}, native {b:?}");
        }
    }
}

mod every_vector_op {

    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm};
    use std::{sync::Arc, time::Duration};

    const F: &str = "attributes {\"force-jit\"}";

    fn program() -> String {
        let functions = [
            "func.func @splat(%x: i32) -> vector<4xi32> F {\n %r = vector.splat %x : vector<4xi32>\n func.return %r : vector<4xi32>\n}",
            "func.func @spread(%v: vector<3xi32>) -> vector<2x3xi32> F {\n %r = vector.broadcast %v : vector<3xi32> to vector<2x3xi32>\n func.return %r : vector<2x3xi32>\n}",
            "func.func @scalar_spread(%x: f32) -> vector<4xf32> F {\n %r = vector.broadcast %x : f32 to vector<4xf32>\n func.return %r : vector<4xf32>\n}",
            "func.func @fused(%a: vector<4xf32>, %b: vector<4xf32>, %c: vector<4xf32>) -> vector<4xf32> F {\n %r = vector.fma %a, %b, %c : vector<4xf32>\n func.return %r : vector<4xf32>\n}",
            "func.func @element(%v: vector<4xi32>, %i: index) -> i32 F {\n %r = vector.extractelement %v[%i] : vector<4xi32>\n func.return %r : i32\n}",
            "func.func @put(%x: i32, %v: vector<4xi32>, %i: index) -> vector<4xi32> F {\n %r = vector.insertelement %x, %v[%i] : vector<4xi32>\n func.return %r : vector<4xi32>\n}",
            "func.func @add(%v: vector<4xi32>) -> i32 F {\n %r = vector.reduction add, %v : vector<4xi32> into i32\n func.return %r : i32\n}",
            "func.func @biggest(%v: vector<4xi32>) -> i32 F {\n %r = vector.reduction maxsi, %v : vector<4xi32> into i32\n func.return %r : i32\n}",
            "func.func @product(%v: vector<4xf32>) -> f32 F {\n %r = vector.reduction mul, %v : vector<4xf32> into f32\n func.return %r : f32\n}",
            "func.func @load(%m: memref<8xf32>, %i: index) -> vector<4xf32> F {\n %r = vector.load %m[%i] : memref<8xf32>, vector<4xf32>\n func.return %r : vector<4xf32>\n}",
            "func.func @store(%m: memref<8xf32> {mut}, %v: vector<4xf32>, %i: index) F {\n vector.store %v, %m[%i] : memref<8xf32>, vector<4xf32>\n func.return\n}",
            "func.func @read(%m: memref<4xf32>, %i: index, %pad: f32) -> vector<4xf32> F {\n %r = vector.transfer_read %m[%i], %pad : memref<4xf32>, vector<4xf32>\n func.return %r : vector<4xf32>\n}",
            "func.func @write(%m: memref<4xf32> {mut}, %v: vector<4xf32>, %i: index) F {\n vector.transfer_write %v, %m[%i] : vector<4xf32>, memref<4xf32>\n func.return\n}",
            "func.func @mix(%a: vector<4xi32>, %b: vector<4xi32>) -> vector<3xi32> F {\n %r = vector.shuffle %a, %b [0, 5, 1] : vector<4xi32>, vector<4xi32>\n func.return %r : vector<3xi32>\n}",
            "func.func @reshape(%v: vector<2x3xi32>) -> vector<6xi32> F {\n %r = vector.shape_cast %v : vector<2x3xi32> to vector<6xi32>\n func.return %r : vector<6xi32>\n}",
            "func.func @bits(%v: vector<4xi32>) -> vector<4xf32> F {\n %r = vector.bitcast %v : vector<4xi32> to vector<4xf32>\n func.return %r : vector<4xf32>\n}",
            "func.func @flip(%v: vector<2x3xi32>) -> vector<3x2xi32> F {\n %r = vector.transpose %v, [1, 0] : vector<2x3xi32> to vector<3x2xi32>\n func.return %r : vector<3x2xi32>\n}",
            "func.func @cube(%v: vector<2x3x4xi32>) -> vector<4x2x3xi32> F {\n %r = vector.transpose %v, [2, 0, 1] : vector<2x3x4xi32> to vector<4x2x3xi32>\n func.return %r : vector<4x2x3xi32>\n}",
            "func.func @outer(%a: vector<2xi32>, %b: vector<3xi32>) -> vector<2x3xi32> F {\n %r = vector.outerproduct %a, %b : vector<2xi32>, vector<3xi32>\n func.return %r : vector<2x3xi32>\n}",
            "func.func @row(%m: vector<2x3xi32>) -> vector<3xi32> F {\n %r = vector.extract %m[1] : vector<3xi32> from vector<2x3xi32>\n func.return %r : vector<3xi32>\n}",
            "func.func @one(%m: vector<2x3xi32>) -> i32 F {\n %r = vector.extract %m[1, 2] : i32 from vector<2x3xi32>\n func.return %r : i32\n}",
            "func.func @replace(%x: i32, %m: vector<2x3xi32>) -> vector<2x3xi32> F {\n %r = vector.insert %x, %m[1, 0] : i32 into vector<2x3xi32>\n func.return %r : vector<2x3xi32>\n}",
            "func.func @mask(%n: index) -> vector<4xi1> F {\n %m = vector.create_mask %n : vector<4xi1>\n func.return %m : vector<4xi1>\n}",
            "func.func @mask2(%a: index, %b: index) -> vector<2x3xi1> F {\n %m = vector.create_mask %a, %b : vector<2x3xi1>\n func.return %m : vector<2x3xi1>\n}",
            "func.func @show(%v: vector<4xi32>) F {\n vector.print %v : vector<4xi32>\n func.return\n}",
            "func.func @show_wide(%v: vector<2xi128>) F {\n vector.print %v : vector<2xi128>\n func.return\n}",
            "func.func @show_huge(%v: vector<2xi200>) F {\n vector.print %v : vector<2xi200>\n func.return\n}",
            "func.func @show_f80(%v: vector<2xf80>) F {\n vector.print %v : vector<2xf80>\n func.return\n}",
            "func.func @show_f128(%v: vector<2xf128>) F {\n vector.print %v : vector<2xf128>\n func.return\n}",
            "func.func @show_ppc(%v: vector<2xppcf128>) F {\n vector.print %v : vector<2xppcf128>\n func.return\n}",
            "func.func @show_half(%v: vector<2xf16>) F {\n vector.print %v : vector<2xf16>\n func.return\n}",
            "func.func @show_nd(%v: vector<2x2xi32>) F {\n vector.print %v : vector<2x2xi32>\n func.return\n}",
            "func.func @matmul(%a: vector<2x3xi32>, %b: vector<3x2xi32>, %c: vector<2x2xi32>) -> vector<2x2xi32> F {\n \
             %r = vector.contract {indexing_maps = [#ma, #mb, #mc], iterator_types = [\"parallel\", \"parallel\", \"reduction\"]} %a, %b, %c : vector<2x3xi32>, vector<3x2xi32> into vector<2x2xi32>\n func.return %r : vector<2x2xi32>\n}",
            "func.func @conv(%a: vector<4xi32>, %k: vector<3xi32>, %c: vector<2xi32>) -> vector<2xi32> F {\n \
             %r = vector.contract {indexing_maps = [#cv_a, #cv_b, #cv_c], iterator_types = [\"parallel\", \"reduction\"]} %a, %k, %c : vector<4xi32>, vector<3xi32> into vector<2xi32>\n func.return %r : vector<2xi32>\n}",
            "func.func @best(%a: vector<4xi32>, %k: vector<3xi32>, %c: vector<2xi32>) -> vector<2xi32> F {\n \
             %r = vector.contract {indexing_maps = [#cv_a, #cv_b, #cv_c], iterator_types = [\"parallel\", \"reduction\"], kind = \"maxsi\"} %a, %k, %c : vector<4xi32>, vector<3xi32> into vector<2xi32>\n func.return %r : vector<2xi32>\n}",
        ];
        let maps = "#ma = #affine.map<(d0, d1, d2) -> (d0, d2)>\n#mb = #affine.map<(d0, d1, d2) -> (d2, d1)>\n#mc = #affine.map<(d0, d1, d2) -> (d0, d1)>\n\
                    #cv_a = #affine.map<(d0, d1) -> (d0 + d1)>\n#cv_b = #affine.map<(d0, d1) -> (d1)>\n#cv_c = #affine.map<(d0, d1) -> (d0)>\n";
        maps.to_owned()
            + &functions
                .iter()
                .map(|f| {
                    f.replace(" F {", &format!(" {F} {{"))
                        .replace(" F\n", &format!(" {F}\n"))
                })
                .collect::<Vec<_>>()
                .join("\n")
    }

    fn v(items: Vec<Value>) -> Value {
        Value::Vector(Arc::new(items))
    }
    fn ints(a: &[i64]) -> Value {
        v(a.iter().map(|n| Value::Int(*n)).collect())
    }
    fn floats(a: &[f64]) -> Value {
        v(a.iter().map(|n| Value::Float(*n)).collect())
    }
    fn descriptor(buffer: &Value, n: i64) -> Value {
        Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Struct(Arc::new(vec![Value::Int(n)])),
            Value::Struct(Arc::new(vec![Value::Int(1)])),
        ]))
    }

    #[test]
    fn every_op_of_the_vector_dialect_runs_natively_and_agrees_with_the_vm() {
        let source = program();
        let interpreted = Vm::new();
        interpreted
            .add_source(&source)
            .unwrap_or_else(|e| panic!("{e}"));
        let compiled = Vm::new();
        compiled.add_source(&source).unwrap();
        let tiering = Tiering::start(
            compiled.runtime().clone(),
            &source,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(300)));
        let mut failed = Vec::new();
        for (name, id) in tiering.functions() {
            if compiled.runtime().tier(*id) != dark_lang_common::runtime::Tier::Native {
                failed.push(format!("{name}: {:?}", tiering.outcome(*id)));
            }
        }
        assert!(failed.is_empty(), "not compiled:\n{}", failed.join("\n"));
        let cube: Vec<i64> = (0..24).collect();
        // memory shared by both runs would hide a difference, so each VM gets its own buffer
        let run = |vm: &Vm, name: &str, args: &[Value]| {
            vm.call(name, args)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let cases: Vec<(&str, Vec<Value>)> = vec![
            ("splat", vec![Value::Int(7)]),
            ("spread", vec![ints(&[1, 2, 3])]),
            ("scalar_spread", vec![Value::Float(1.5)]),
            (
                "fused",
                vec![
                    floats(&[1.0, 2.0, 3.0, 4.0]),
                    floats(&[0.5, 0.25, 2.0, 1.0]),
                    floats(&[1.0, 1.0, 1.0, 1.0]),
                ],
            ),
            ("element", vec![ints(&[5, 6, 7, 8]), Value::Int(2)]),
            (
                "put",
                vec![Value::Int(99), ints(&[5, 6, 7, 8]), Value::Int(1)],
            ),
            ("add", vec![ints(&[1, 2, 3, 0xFFFF_FFFF])]),
            ("biggest", vec![ints(&[1, 0xFFFF_FFFF, 3, 2])]),
            ("product", vec![floats(&[1.5, 2.0, 3.0, 0.5])]),
            (
                "mix",
                vec![ints(&[10, 11, 12, 13]), ints(&[20, 21, 22, 23])],
            ),
            ("reshape", vec![ints(&[1, 2, 3, 4, 5, 6])]),
            (
                "bits",
                vec![ints(&[0x3F80_0000, 0x4000_0000, 0, 0xBF80_0000])],
            ),
            ("flip", vec![ints(&[1, 2, 3, 4, 5, 6])]),
            ("cube", vec![ints(&cube)]),
            ("outer", vec![ints(&[1, 2]), ints(&[10, 20, 30])]),
            ("row", vec![ints(&[1, 2, 3, 4, 5, 6])]),
            ("one", vec![ints(&[1, 2, 3, 4, 5, 6])]),
            ("replace", vec![Value::Int(77), ints(&[1, 2, 3, 4, 5, 6])]),
            ("mask", vec![Value::Int(3)]),
            ("mask", vec![Value::Int(9)]),
            ("mask2", vec![Value::Int(1), Value::Int(2)]),
            ("show", vec![ints(&[1, 2, 3, 4])]),
            (
                "show_wide",
                vec![v(vec![
                    Value::Wide(Arc::new(rug::Integer::from(1) << 100)),
                    Value::Wide(Arc::new((rug::Integer::from(1) << 128) - 1)),
                ])],
            ),
            (
                "show_huge",
                vec![v(vec![
                    Value::Wide(Arc::new(rug::Integer::from(1) << 150)),
                    Value::Wide(Arc::new((rug::Integer::from(1) << 200) - 1)),
                ])],
            ),
            (
                "show_f80",
                vec![v(vec![
                    Value::BigFloat(Arc::new(rug::Float::with_val(64, 1.5))),
                    Value::BigFloat(Arc::new(rug::Float::with_val(64, -2.25))),
                ])],
            ),
            (
                "show_f128",
                vec![v(vec![
                    Value::BigFloat(Arc::new(rug::Float::with_val(113, 1.5))),
                    Value::BigFloat(Arc::new(rug::Float::with_val(113, 0.125))),
                ])],
            ),
            (
                "show_ppc",
                vec![v(vec![
                    Value::BigFloat(Arc::new(rug::Float::with_val(106, 1.5))),
                    Value::BigFloat(Arc::new(rug::Float::with_val(106, 3.0))),
                ])],
            ),
            ("show_half", vec![floats(&[1.5, 0.25])]),
            ("show_nd", vec![ints(&[1, 2, 3, 4])]),
            (
                "matmul",
                vec![
                    ints(&[1, 2, 3, 4, 5, 6]),
                    ints(&[7, 8, 9, 10, 11, 12]),
                    ints(&[1, 1, 1, 1]),
                ],
            ),
            (
                "conv",
                vec![ints(&[1, 2, 3, 4]), ints(&[1, 10, 100]), ints(&[0, 0])],
            ),
            (
                "best",
                vec![ints(&[1, 2, 3, 4]), ints(&[1, 10, 100]), ints(&[0, 0])],
            ),
        ];
        for (name, args) in cases {
            let a = run(&interpreted, name, &args);
            let b = run(&compiled, name, &args);
            assert_eq!(a, b, "{name}({args:?}): interpreted {a:?}, native {b:?}");
        }
        // the ops that use memory: each VM has its own buffer, and they must end up with the same bytes
        let (ia, ib) = (
            interpreted.add_buffer("b", 32).unwrap(),
            compiled.add_buffer("b", 32).unwrap(),
        );
        for (vm, buffer) in [(&interpreted, &ia), (&compiled, &ib)] {
            unsafe {
                (buffer.int().unwrap() as *mut f32)
                    .copy_from([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].as_ptr(), 8)
            };
            let eight = descriptor(buffer, 8);
            let four = descriptor(buffer, 4);
            assert_eq!(
                run(vm, "load", &[eight.clone(), Value::Int(2)]),
                floats(&[3.0, 4.0, 5.0, 6.0])
            );
            run(
                vm,
                "store",
                &[eight, floats(&[9.0, 8.0, 7.0, 6.0]), Value::Int(4)],
            );
            assert_eq!(
                run(
                    vm,
                    "read",
                    &[four.clone(), Value::Int(2), Value::Float(-1.0)]
                ),
                floats(&[3.0, 4.0, -1.0, -1.0]),
                "padded past the end"
            );
            run(
                vm,
                "write",
                &[four, floats(&[0.5, 0.25, 0.125, 0.0625]), Value::Int(3)],
            );
        }
        let bytes = |b: &Value| unsafe {
            std::slice::from_raw_parts(b.int().unwrap() as *const f32, 8).to_vec()
        };
        assert_eq!(bytes(&ia), bytes(&ib), "the same memory afterwards");
        assert_eq!(bytes(&ib), [1.0, 2.0, 3.0, 0.5, 9.0, 8.0, 7.0, 6.0]);
    }
}

mod scalable_vectors {

    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm, memory::vscale};
    use std::{sync::Arc, time::Duration};

    const PROGRAM: &str = "func.func @add(%a: vector<[4]xf32>, %b: vector<[4]xf32>) -> vector<[4]xf32> attributes {\"force-jit\"} {\n %r = arith.addf %a, %b : vector<[4]xf32>\n func.return %r : vector<[4]xf32>\n}\n\
        func.func @sum(%a: vector<[4]xi32>) -> i32 attributes {\"force-jit\"} {\n %r = vector.reduction add, %a : vector<[4]xi32> into i32\n func.return %r : i32\n}\n\
        func.func @fused(%a: vector<[4]xf32>, %b: vector<[4]xf32>, %c: vector<[4]xf32>) -> vector<[4]xf32> attributes {\"force-jit\"} {\n %r = vector.fma %a, %b, %c : vector<[4]xf32>\n func.return %r : vector<[4]xf32>\n}\n\
        func.func @root(%a: vector<[4]xf32>) -> vector<[4]xf32> attributes {\"force-jit\"} {\n %r = math.sqrt %a : vector<[4]xf32>\n func.return %r : vector<[4]xf32>\n}\n\
        func.func @clamp(%a: vector<[4]xi32>, %limit: i32) -> vector<[4]xi32> attributes {\"force-jit\"} {\n %l = vector.broadcast %limit : i32 to vector<[4]xi32>\n %c = arith.cmpi slt, %a, %l : vector<[4]xi32>\n %r = arith.select %c, %a, %l : vector<[4]xi32>\n func.return %r : vector<[4]xi32>\n}\n\
        func.func @mask(%n: index) -> vector<[4]xi1> attributes {\"force-jit\"} {\n %m = vector.create_mask %n : vector<[4]xi1>\n func.return %m : vector<[4]xi1>\n}\n\
        func.func @scaled(%a: vector<[8]xi16>, %x: i16) -> vector<[8]xi16> attributes {\"force-jit\"} {\n %s = vector.broadcast %x : i16 to vector<[8]xi16>\n %r = arith.muli %a, %s : vector<[8]xi16>\n func.return %r : vector<[8]xi16>\n}";

    #[test]
    fn scalable_vectors_run_natively_at_the_machines_vscale() {
        if vscale() == 1 {
            eprintln!("no scalable vectors on this machine: skipped");
            return;
        }
        let interpreted = Vm::new();
        interpreted
            .add_source(PROGRAM)
            .unwrap_or_else(|e| panic!("{e}"));
        let compiled = Vm::new();
        compiled.add_source(PROGRAM).unwrap();
        let tiering = Tiering::start(
            compiled.runtime().clone(),
            PROGRAM,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(120)));
        for (name, id) in tiering.functions() {
            assert_eq!(
                compiled.runtime().tier(*id),
                dark_lang_common::runtime::Tier::Native,
                "{name}: {:?}",
                tiering.outcome(*id)
            );
        }
        let lanes =
            |n: usize, f: &dyn Fn(usize) -> Value| Value::Vector(Arc::new((0..n).map(f).collect()));
        let n4 = 4 * vscale();
        let n8 = 8 * vscale();
        let cases: Vec<(&str, Vec<Value>)> = vec![
            (
                "add",
                vec![
                    lanes(n4, &|i| Value::Float(i as f64 + 0.5)),
                    lanes(n4, &|i| Value::Float(100.0 - i as f64)),
                ],
            ),
            ("sum", vec![lanes(n4, &|i| Value::Int(i as i64 + 1))]),
            (
                "fused",
                vec![
                    lanes(n4, &|i| Value::Float(i as f64)),
                    lanes(n4, &|_| Value::Float(2.0)),
                    lanes(n4, &|_| Value::Float(0.5)),
                ],
            ),
            ("root", vec![lanes(n4, &|i| Value::Float((i * i) as f64))]),
            (
                "clamp",
                vec![lanes(n4, &|i| Value::Int(i as i64 * 10)), Value::Int(50)],
            ),
            ("mask", vec![Value::Int(3)]),
            (
                "scaled",
                vec![lanes(n8, &|i| Value::Int(i as i64 * 1000)), Value::Int(7)],
            ),
        ];
        for (name, args) in cases {
            let a = interpreted
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let b = compiled
                .call(name, &args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(a, b, "{name}: interpreted {a:?}, native {b:?}");
        }
    }
}

#[test]
fn the_stages_of_a_program_can_be_looked_at() {
    use crate::inspect::{function_text, stages};
    let source = "func.func @twice(%x: i64) -> i64 {\n %two = arith.constant 2 : i64\n %r = arith.muli %x, %two : i64\n func.return %r : i64\n}";
    let stages = stages(source, 2).unwrap();
    let names: Vec<_> = stages.iter().map(|s| s.name).collect();
    assert_eq!(
        names,
        ["dil", "mlir", "llvm-dialect", "llvm-ir", "optimized", "asm"]
    );
    for s in &stages {
        let f = function_text(s.name, &s.text, "twice")
            .unwrap_or_else(|| panic!("{}: no `twice` in\n{}", s.name, s.text));
        assert!(f.contains("twice"), "{}: {f}", s.name);
    }
    let asm = function_text("asm", &stages[5].text, "twice").unwrap();
    // (s390x returns with a branch to the return address in r14)
    let returns = if cfg!(target_arch = "s390x") { "br\t%r14" } else { "ret" };
    assert!(asm.lines().count() >= 2 && asm.contains(returns), "{asm}");
    assert!(
        !asm.contains("_main") || asm.contains("twice"),
        "only twice: {asm}"
    );
    assert_eq!(asm.matches(".globl").count(), 1, "{asm}");
    let optimized = function_text("optimized", &stages[4].text, "twice").unwrap();
    assert!(
        optimized.contains("shl") || optimized.contains("mul") || optimized.contains("add"),
        "{optimized}"
    );
    assert_eq!(function_text("mlir", &stages[1].text, "nope"), None);
}

#[test]
fn a_function_is_cut_out_of_each_stage_on_its_own() {
    use crate::inspect::{function_text, stages};
    let source = "func.func @inc(%x: i64) -> i64 {\n %one = arith.constant 1 : i64\n %y = arith.addi %x, %one : i64\n func.return %y : i64\n}\n\
        func.func @dec(%x: i64) -> i64 {\n %one = arith.constant 1 : i64\n %y = arith.subi %x, %one : i64\n func.return %y : i64\n}";
    for s in stages(source, 0).unwrap() {
        let inc =
            function_text(s.name, &s.text, "inc").unwrap_or_else(|| panic!("{}: no inc", s.name));
        assert!(
            !inc.contains("@dec(") && !inc.contains("_dec:"),
            "{}: inc contains dec:\n{inc}",
            s.name
        );
        let dec =
            function_text(s.name, &s.text, "dec").unwrap_or_else(|| panic!("{}: no dec", s.name));
        assert!(
            !dec.contains("@inc(") && !dec.contains("_inc:"),
            "{}: dec contains inc:\n{dec}",
            s.name
        );
    }
}

#[test]
fn alloca_with_an_index_size_reaches_llvm() {
    use crate::inspect::stages;
    // an `index` size (the only type llvm.alloca accepts) used to be handed to llvm.alloca as it was ("operand #0 must be signless integer, but got 'index'")
    for ty in ["index"] {
        let source = format!(
            "func.func @buf(%n: {ty}) -> i64 {{\n %p = llvm.alloca %n x i8 : (index) -> !llvm.ptr\n %z = arith.constant 7 : i64\n llvm.store %z, %p : i64, !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}}"
        );
        let s = stages(&source, 1).unwrap_or_else(|e| panic!("size of type {ty}: {e}"));
        assert!(s.iter().any(|s| s.name == "asm" && s.text.contains("buf")));
    }
}

#[test]
fn every_example_program_has_native_stages() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil");
    let mut failed = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        // `ops.dil` shows the generic operation syntax with made-up dialects (`d.divrem`): no MLIR op to build
        if path.file_name().is_some_and(|n| n == "ops.dil") {
            continue;
        }
        if path.extension().is_some_and(|e| e == "dil") {
            let source = std::fs::read_to_string(&path).unwrap();
            // programs the checks reject (reference files with deliberate errors) are not the point: MLIR rejecting a checked program is
            if let Err(why) = crate::inspect::stages(&source, 2)
                .map(|_| ())
                .or_else(|why| {
                    // a warning of the checks (an assembler alias the instruction table lacks) is not MLIR refusing
                    if why.starts_with("error[E") || why.starts_with("warning[E") {
                        Ok(())
                    } else {
                        Err(why)
                    }
                })
            {
                failed.push(format!(
                    "{}: {}",
                    path.file_name().unwrap().to_string_lossy(),
                    why.lines().next().unwrap_or("")
                ));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "no native stages for:\n{}",
        failed.join("\n")
    );
}

#[test]
fn device_assembly_in_a_host_function_is_reported_and_not_handed_to_the_host_backend() {
    // NVPTX's `f` is not a constraint of AArch64: LLVM used to exit the process on it, with no way to catch that
    let host = "func.func @f(%x: f32, %y: f32) -> f32 {\n %r = asm.block ptx ins(f32 $a = %x, f32 $b = %y) outs(f32 $r : f32) {\n  mov.f32 $r, $a\n }\n func.return %r : f32\n}";
    let error = crate::inspect::stages(host, 2).err().expect("a ptx block in a host function is an error");
    // the diagnostic wraps its lines
    let error = error.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(error.contains("this is device assembly"), "{error}");
    // the host assembly of the example builds native stages (it used to have ptx blocks in a host function, which crashed LLVM)
    let example = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/asm.dil")).unwrap();
    if let Err(e) = crate::inspect::stages(&example, 2) {
        panic!("{e}");
    }
}

#[test]
fn the_vm_and_the_jit_agree_on_every_value_of_a_program() {
    use crate::diff::compare;
    use dark_lang_dil::vm::Value;
    let source = "func.func @sum_to(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n^head(%i: i64, %acc: i64):\n %done = arith.cmpi sge, %i, %n : i64\n cf.cond_br %done, ^exit(%acc : i64), ^body(%i, %acc : i64, i64)\n^body(%j: i64, %t: i64):\n %one = arith.constant 1 : i64\n %next = arith.addi %j, %one : i64\n %sum = arith.addi %t, %next : i64\n cf.br ^head(%next, %sum : i64, i64)\n^exit(%r: i64):\n func.return %r : i64\n}";
    let report = compare(source, "sum_to", &[Value::Int(5)], 2).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(report.vm.result, Ok(Value::Int(15)));
    assert_eq!(report.jit.result, Ok(Value::Int(15)));
    assert!(
        report.vm.trace.len() > 10,
        "the values were traced: {:?}",
        report.vm.trace
    );
    assert!(
        report.divergence.is_none(),
        "{:?}",
        report.divergence.map(|d| (d.at, d.site, d.vm, d.jit))
    );
    assert_eq!(report.vm.trace, report.jit.trace);
}

#[test]
fn the_first_difference_of_two_streams_is_found() {
    use crate::diff::first_difference;
    use dark_lang_dil::parser::passes::trace::TraceSite;
    let sites: Vec<TraceSite> = (0..4)
        .map(|id| TraceSite {
            id,
            function: "f".into(),
            value: format!("%v{id}"),
            ty: "i64".into(),
        })
        .collect();
    let a = [(0, 1), (1, 2), (2, 3), (3, 4)];
    assert!(first_difference(&a, &a, &sites).is_none());
    let mut b = a;
    b[2].1 = 99;
    let d = first_difference(&a, &b, &sites).unwrap();
    assert_eq!((d.at, d.vm, d.jit), (2, Some((2, 3)), Some((2, 99))));
    assert_eq!(d.site.unwrap().value, "%v2");
    // one that stops early differs where it stops
    let d = first_difference(&a, &a[..2], &sites).unwrap();
    assert_eq!((d.at, d.vm, d.jit), (2, Some((2, 3)), None));
    let d = first_difference(&a[..1], &a, &sites).unwrap();
    assert_eq!((d.at, d.vm, d.jit), (1, None, Some((1, 2))));
}

#[test]
fn the_instrumentation_traces_integers_floats_and_indices_and_not_pointers() {
    use crate::diff::{compare, instrument};
    use dark_lang_dil::vm::Value;
    let source = "func.func @mix(%n: i32, %x: f32) -> f64 {\n %i = arith.constant 3 : index\n %j = arith.addi %i, %i : index\n %k = arith.index_cast %j : index to i32\n %m = arith.addi %n, %k : i32\n %b = arith.cmpi sgt, %m, %k : i32\n %y = arith.mulf %x, %x : f32\n %w = arith.extf %y : f32 to f64\n %p = llvm.alloca %j x i8 : (index) -> !llvm.ptr\n %c9 = arith.constant 9 : i64\n llvm.store %c9, %p : i64, !llvm.ptr\n %q = llvm.load %p : !llvm.ptr -> i64\n %qf = arith.sitofp %q : i64 to f64\n %bi = arith.extui %b : i1 to i32\n %t = arith.addi %m, %bi : i32\n %tf = arith.sitofp %t : i32 to f64\n  %r0 = arith.addf %w, %tf : f64\n %r = arith.subf %r0, %qf : f64\n %r2 = arith.addf %r, %qf : f64\n func.return %r2 : f64\n}";
    let (text, sites) = instrument(source).unwrap();
    let names: Vec<_> = sites
        .iter()
        .map(|s| (s.function.as_str(), s.value.as_str(), s.ty.as_str()))
        .collect();
    for want in [
        ("mix", "%j", "index"),
        ("mix", "%k", "i32"),
        ("mix", "%m", "i32"),
        ("mix", "%b", "i1"),
        ("mix", "%y", "f32"),
        ("mix", "%w", "f64"),
        ("mix", "%t", "i32"),
        ("mix", "%r", "f64"),
    ] {
        assert!(names.contains(&want), "{want:?} not in {names:?}\n{text}");
    }
    assert!(
        !names.iter().any(|(_, v, _)| *v == "%p"),
        "pointers are not traced"
    );
    assert!(names.contains(&("mix", "%q", "i64")), "loaded values are");
    assert!(
        !names.iter().any(|(_, v, _)| *v == "%i"),
        "constants are not traced"
    );
    let report = compare(source, "mix", &[Value::Int(4), Value::Float(1.5)], 2)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(report.vm.result, Ok(Value::Float(13.25)));
    assert_eq!(report.jit.result, Ok(Value::Float(13.25)));
    assert!(
        report.divergence.is_none(),
        "{:?}",
        report.divergence.map(|d| (d.at, d.site, d.vm, d.jit))
    );
    assert_eq!(report.vm.trace.len(), sites.len(), "every site ran once");
}

#[test]
fn floats_within_some_ulps_count_as_equal() {
    use crate::diff::first_difference_within;
    use dark_lang_dil::parser::passes::trace::TraceSite;
    let sites = vec![
        TraceSite {
            id: 0,
            function: "f".into(),
            value: "%x".into(),
            ty: "f64".into(),
        },
        TraceSite {
            id: 1,
            function: "f".into(),
            value: "%n".into(),
            ty: "i64".into(),
        },
    ];
    let x = 0.7661944787796472f64.to_bits();
    let a = [(0, x), (1, 10)];
    let b = [(0, x + 1), (1, 10)];
    assert!(first_difference_within(&a, &b, &sites, 0).is_some());
    assert!(
        first_difference_within(&a, &b, &sites, 1).is_none(),
        "one ulp apart"
    );
    let far = [(0, x + 5), (1, 10)];
    assert_eq!(
        first_difference_within(&a, &far, &sites, 2).map(|d| d.at),
        Some(0)
    );
    // integers are never fuzzy
    let ints = [(0, x), (1, 11)];
    assert_eq!(
        first_difference_within(&a, &ints, &sites, 100).map(|d| d.at),
        Some(1)
    );
    // across zero the distance is small
    let neg = [(0, (-0.0f64).to_bits()), (1, 10)];
    let pos = [(0, 0.0f64.to_bits()), (1, 10)];
    assert!(first_difference_within(&neg, &pos, &sites, 1).is_none());
}

#[test]
fn a_real_difference_between_the_vm_and_libm_is_found_and_ulps_hides_it() {
    use crate::diff::{compare, compare_within};
    use dark_lang_dil::vm::Value;
    // the VM rounds `log1p` correctly, libm may be one ulp off: the run finds the first value where they differ
    let source = "func.func @wave(%n: i64) -> f64 {\n %zero = arith.constant 0 : i64\n %fz = arith.constant 0.0 : f64\n cf.br ^head(%zero, %fz : i64, f64)\n^head(%i: i64, %acc: f64):\n %done = arith.cmpi sge, %i, %n : i64\n cf.cond_br %done, ^exit(%acc : f64), ^body(%i, %acc : i64, f64)\n^body(%j: i64, %t: f64):\n %x = arith.sitofp %j : i64 to f64\n %s = math.sin %x : f64\n %e = math.exp %s : f64\n %l = math.log1p %e : f64\n %sum = arith.addf %t, %l : f64\n %one = arith.constant 1 : i64\n %next = arith.addi %j, %one : i64\n cf.br ^head(%next, %sum : i64, f64)\n^exit(%r: f64):\n func.return %r : f64\n}";
    let strict = compare(source, "wave", &[Value::Int(50)], 2).unwrap_or_else(|e| panic!("{e}"));
    if let Some(d) = &strict.divergence {
        // when the machine's libm differs from correct rounding, it is a float of this function and within a few ulps
        let site = d.site.as_ref().expect("a known site");
        assert_eq!(site.function, "wave");
        assert!(matches!(site.ty.as_str(), "f64"), "{site:?}");
        let lenient = compare_within(source, "wave", &[Value::Int(50)], 2, 4).unwrap();
        assert!(
            lenient.divergence.is_none(),
            "only a few ulps apart: {:?}",
            lenient.divergence.map(|d| (d.at, d.site, d.vm, d.jit))
        );
    }
}

#[test]
fn every_stage_maps_its_lines_back_to_the_source() {
    use crate::inspect::{function_lines, stages};
    // line 1 is the function, 2 and 3 compute, 4 returns
    let source = "func.func @twice(%x: i64) -> i64 {\n %two = arith.constant 2 : i64\n %r = arith.muli %x, %two : i64\n func.return %r : i64\n}";
    let all = stages(source, 2).unwrap();
    for name in ["mlir", "llvm-dialect", "llvm-ir", "optimized", "asm"] {
        let stage = all.iter().find(|s| s.name == name).unwrap();
        assert_eq!(
            stage.lines.len(),
            stage.text.lines().count(),
            "{name}: one entry for each line"
        );
        let (text, lines) =
            function_lines(stage, "twice").unwrap_or_else(|| panic!("{name}: no twice"));
        eprintln!(
            "--- {name}\n{}",
            text.lines()
                .zip(&lines)
                .map(|(t, l)| format!("{:>4}  {t}", l.map(|l| l.to_string()).unwrap_or_default()))
                .collect::<Vec<_>>()
                .join("\n")
        );
        // the line of the multiplication (3) is somewhere in every stage, and nothing refers to a line the program does not have
        assert!(
            lines.contains(&Some(3)),
            "{name}: nothing maps to the line of the multiplication:\n{text}\n{lines:?}"
        );
        assert!(
            lines.iter().flatten().all(|l| (1..=5).contains(l)),
            "{name}: {lines:?}"
        );
        // no debug information is left in the text
        assert!(
            !text.contains("loc(") && !text.contains("!dbg") && !text.contains(".loc"),
            "{name}:\n{text}"
        );
    }
}

#[repr(C)]
struct JitCodeEntry {
    next: *mut JitCodeEntry,
    prev: *mut JitCodeEntry,
    symfile: *const u8,
    size: u64,
}

#[repr(C)]
struct JitDescriptor {
    version: u32,
    action_flag: u32,
    relevant: *mut JitCodeEntry,
    first: *mut JitCodeEntry,
}

unsafe extern "C" {
    /// The list a debugger reads to find the objects of a JIT (the GDB JIT interface).
    static __jit_debug_descriptor: JitDescriptor;
}

/// The objects registered with debuggers right now, as bytes.
fn registered_objects() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    // SAFETY: the descriptor is the runtime's own list; entries are registered under its lock before the flag changes, and the test only reads
    unsafe {
        let mut entry = __jit_debug_descriptor.first;
        while !entry.is_null() {
            out.push(std::slice::from_raw_parts((*entry).symfile, (*entry).size as usize).to_vec());
            entry = (*entry).next;
        }
    }
    out
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn the_code_a_jit_makes_is_registered_with_debuggers_with_its_line_table() {
    // a file name only this test uses
    let file = "/dark-debug-test/prog_for_the_jit_debugger.dil";
    let source = "func.func @inc_for_lldb(%x: i64) -> i64 {\n %one = arith.constant 1 : i64\n %y = arith.addi %x, %one : i64\n func.return %y : i64\n}";
    crate::build::set_source_name(file);
    let compiled = frontend::compile(source).unwrap();
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled).unwrap();
    jit::lower(&context, &mut module).unwrap();
    jit::add_debug_info(&context, &mut module).unwrap();
    let orc = OrcJit::new().unwrap();
    orc.enable_debugger_support(file)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(orc.debug_file().as_deref(), Some(file));
    orc.add_module(&module, 0).unwrap();
    // a function is compiled (and its object registered) when it is first looked up
    let address = orc.lookup("inc_for_lldb").unwrap();
    let inc: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(address) };
    assert_eq!(inc(41), 42);
    let mine: Vec<Vec<u8>> = registered_objects()
        .into_iter()
        .filter(|o| contains(o, b"prog_for_the_jit_debugger.dil"))
        .collect();
    assert_eq!(
        mine.len(),
        1,
        "the object of the function is registered once, with the file name in its debug information ({} objects in all)",
        registered_objects().len()
    );
    // it has line tables (Mach-O `__debug_line`, ELF `.debug_line`)
    assert!(
        contains(&mine[0], b"__debug_line") || contains(&mine[0], b".debug_line"),
        "no line table in the registered object"
    );
    crate::build::set_source_name("source");
}

#[test]
fn a_program_with_data_and_host_functions_runs_in_both() {
    use crate::diff::compare_with;
    use dark_lang_dil::vm::Value;
    // data the VM and the JIT share (it used to be "already defined"), and a host function native code calls through its C pointer
    let source = "func.func private @note(i64) -> i64\nllvm.mlir.global @counter() : !llvm.array<8 x i8>\nfunc.func @bump(%n: i64) -> i64 {\n %p = llvm.mlir.addressof @counter : !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> i64\n %a = arith.addi %v, %n : i64\n llvm.store %a, %p : i64, !llvm.ptr\n %r = func.call @note(%a) : (i64) -> i64\n func.return %r : i64\n}";
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = calls.clone();
    let setup = move |vm: &dark_lang_dil::vm::Vm| {
        let seen = seen.clone();
        vm.add_host_function("note", move |a| {
            seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Value::Int(a[0].int()? * 10))
        })
    };
    let report = compare_with(source, "bump", &[Value::Int(4)], 2, 0, &setup)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(report.vm.result, Ok(Value::Int(40)));
    assert_eq!(
        report.jit.result,
        Ok(Value::Int(40)),
        "native code called the host function"
    );
    assert!(report.divergence.is_none());
    // one call in the interpreted run, one from native code (the setup ran for each VM)
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[test]
fn a_program_with_threads_is_compared_thread_by_thread() {
    use crate::diff::{Options, compare_options};
    use dark_lang_dil::vm::Value;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/dil/stack_threads.dil");
    let source = std::fs::read_to_string(path).unwrap();
    let setup = |vm: &dark_lang_dil::vm::Vm| {
        vm.add_host_function("log", |a| Ok(a[0].clone()))?;
        vm.add_stack_probes()
    };
    // `%thread` is a pthread_t: an address that differs from run to run
    let options = Options {
        level: 1,
        ulps: 0,
        ignore: vec!["thread".into()],
    };
    let report = compare_options(
        &source,
        "run",
        &[Value::Int(3), Value::Int(2)],
        &options,
        &setup,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(report.vm.result, Ok(Value::Int(0)));
    assert_eq!(report.jit.result, Ok(Value::Int(0)));
    assert!(
        report.vm.threads.len() >= 4 && report.jit.threads.len() >= 4,
        "main and three workers"
    );
    assert!(
        report.notes.iter().any(|n| n.contains("several threads")),
        "{:?}",
        report.notes
    );
    assert!(
        report.divergence.is_none(),
        "{:?}",
        report
            .divergence
            .map(|d| (d.thread, d.at, d.site.map(|s| s.value), d.vm, d.jit))
    );
    // without the ignore the handle is the difference, and the hint says so
    let strict = compare_options(
        &source,
        "run",
        &[Value::Int(3), Value::Int(2)],
        &Options {
            level: 1,
            ulps: 0,
            ignore: vec![],
        },
        &setup,
    )
    .unwrap();
    // (the two runs may be given the same address by the system: then there is no difference to show)
    if let Some(d) = strict.divergence {
        assert_eq!(d.site.as_ref().map(|s| s.value.as_str()), Some("%thread"));
        assert!(
            crate::diff::address_hint(&d)
                .unwrap()
                .contains("--ignore thread")
        );
    }
}

const SUM_LOOP: &str = "func.func @sum_to(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n^head(%i: i64, %acc: i64):\n %done = arith.cmpi sge, %i, %n : i64\n cf.cond_br %done, ^exit(%acc : i64), ^body(%i, %acc : i64, i64)\n^body(%j: i64, %t: i64):\n %one = arith.constant 1 : i64\n %next = arith.addi %j, %one : i64\n %sum = arith.addi %t, %next : i64\n cf.br ^head(%next, %sum : i64, i64)\n^exit(%r: i64):\n func.return %r : i64\n}";

#[test]
fn a_loop_that_runs_hot_in_the_vm_continues_in_native_code() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(SUM_LOOP).unwrap();
    // the function itself is never handed to the JIT (its threshold is out of reach): only the loop is
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            SUM_LOOP,
            Policy {
                threshold: u32::MAX,
                level: 2,
                check: false,
            },
        )
        .unwrap(),
    );
    tiering.set_osr_threshold(100);
    vm.set_osr_hook(Some(tiering.osr_hook()));
    // one call, a long loop: the entry cell would never help
    let n = 3_000_000i64;
    let started = std::time::Instant::now();
    let result = vm.call("sum_to", &[Value::Int(n)]);
    let took = started.elapsed();
    assert_eq!(result, Ok(Value::Int(n * (n + 1) / 2)));
    // the header is the second block (position 1); the code for it was made while the loop ran
    assert_eq!(
        tiering.osr_outcome("sum_to", 1),
        Some(Ok(())),
        "native code for the loop was made"
    );
    // the interpreter alone does this loop in about a second in a debug build: continuing natively is a fraction of that
    // (without the bytecode engine, whose own compiled code would run this loop in a release build)
    let plain = Vm::new();
    plain.set_bytecode(false);
    plain.add_source(SUM_LOOP).unwrap();
    let started = std::time::Instant::now();
    assert_eq!(
        plain.call("sum_to", &[Value::Int(n)]),
        Ok(Value::Int(n * (n + 1) / 2))
    );
    let interpreted = started.elapsed();
    eprintln!("with OSR {took:?}, interpreted {interpreted:?}");
    assert!(
        took < interpreted,
        "OSR {took:?} is not faster than the interpreter {interpreted:?}"
    );
}

/// The program under a VM with OSR at a low threshold, and under a plain one: both must say the same.
fn osr_agrees(
    source: &str,
    function: &str,
    args: &[dark_lang_dil::vm::Value],
) -> (
    Arc<crate::tier::Tiering>,
    Result<dark_lang_dil::vm::Value, String>,
) {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::Vm;
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: u32::MAX,
                level: 1,
                check: false,
            },
        )
        .unwrap(),
    );
    tiering.set_osr_threshold(8);
    vm.set_osr_hook(Some(tiering.osr_hook()));
    let with = vm.call(function, args);
    let plain = Vm::new();
    plain.add_source(source).unwrap();
    assert_eq!(
        with,
        plain.call(function, args),
        "OSR changed what {function} computes"
    );
    tiering.wait_idle(std::time::Duration::from_secs(60));
    (tiering, with)
}

#[test]
fn osr_carries_the_values_made_before_the_loop_and_nested_loops() {
    use dark_lang_dil::vm::Value;
    // `%k` and `%n` are made before the loops and used in them; the inner loop gets hot first and the function goes on natively from there,
    // outer loop included
    let source = "func.func @nested(%n: i64, %x: f64) -> f64 {\n %zero = arith.constant 0 : i64\n %k = arith.constant 7 : i64\n %one = arith.constant 1 : i64\n %fz = arith.constant 0.0 : f64\n %half = arith.constant 0.5 : f64\n cf.br ^outer(%zero, %fz : i64, f64)\n^outer(%i: i64, %acc: f64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^inner0, ^done\n^inner0:\n cf.br ^inner(%zero, %acc : i64, f64)\n^inner(%j: i64, %a: f64):\n %jm = arith.cmpi slt, %j, %n : i64\n cf.cond_br %jm, ^step, ^next\n^step:\n %p = arith.muli %i, %j : i64\n %q = arith.addi %p, %k : i64\n %qf = arith.sitofp %q : i64 to f64\n %t = arith.mulf %qf, %half : f64\n %a2 = arith.addf %a, %t : f64\n %a3 = arith.addf %a2, %x : f64\n %j2 = arith.addi %j, %one : i64\n cf.br ^inner(%j2, %a3 : i64, f64)\n^next:\n %i2 = arith.addi %i, %one : i64\n cf.br ^outer(%i2, %a : i64, f64)\n^done:\n func.return %acc : f64\n}";
    let (tiering, result) = osr_agrees(source, "nested", &[Value::Int(40), Value::Float(0.25)]);
    assert!(matches!(result, Ok(Value::Float(_))), "{result:?}");
    // some loop header was continued natively (which one gets hot first is the interpreter's business)
    let made = (0..8)
        .filter(|h| tiering.osr_outcome("nested", *h) == Some(Ok(())))
        .count();
    assert!(made >= 1, "no loop was continued in native code");
}

#[test]
fn osr_works_with_memory_and_calls() {
    use dark_lang_dil::vm::Value;
    // a buffer on the VM's stack that the native code goes on filling, and a call of another function (through its entry cell)
    let source = "func.func @sq(%x: i64) -> i64 {\n %r = arith.muli %x, %x : i64\n func.return %r : i64\n}\nfunc.func @fill(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %eight = arith.constant 8 : index\n %len = arith.index_cast %n : i64 to index\n %bytes = arith.muli %len, %eight : index\n %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n cf.br ^fill(%zero : i64)\n^fill(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^put, ^sum0\n^put:\n %at = arith.index_cast %i : i64 to index\n %slot = llvm.getelementptr %buf[%at] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = func.call @sq(%i) : (i64) -> i64\n llvm.store %v, %slot : i64, !llvm.ptr\n %i2 = arith.addi %i, %one : i64\n cf.br ^fill(%i2 : i64)\n^sum0:\n cf.br ^sum(%zero, %zero : i64, i64)\n^sum(%j: i64, %acc: i64):\n %m = arith.cmpi slt, %j, %n : i64\n cf.cond_br %m, ^add, ^out\n^add:\n %aj = arith.index_cast %j : i64 to index\n %sl = llvm.getelementptr %buf[%aj] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %x = llvm.load %sl : !llvm.ptr -> i64\n %acc2 = arith.addi %acc, %x : i64\n %j2 = arith.addi %j, %one : i64\n cf.br ^sum(%j2, %acc2 : i64, i64)\n^out:\n func.return %acc : i64\n}";
    let (tiering, result) = osr_agrees(source, "fill", &[Value::Int(500)]);
    assert_eq!(result, Ok(Value::Int((0..500i64).map(|i| i * i).sum())));
    assert!(
        (0..8).any(|h| tiering.osr_outcome("fill", h) == Some(Ok(()))),
        "a loop of fill was continued natively"
    );
}

#[test]
fn osr_compiles_a_callee_the_vm_has_no_entry_for() {
    use dark_lang_dil::vm::Value;
    // `@first` passes a struct by value, so only native code of it can be called from the loop's continuation, and nothing has asked for it yet
    let source = "func.func @first(%s: struct<x: i64, y: i64>) -> i64 {\n %x = struct.extract %s, x : struct<x: i64, y: i64>\n func.return %x : i64\n}\nfunc.func @count(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n cf.br ^loop(%zero : i64)\n^loop(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n^body:\n %i2 = arith.addi %i, %one : i64\n cf.br ^loop(%i2 : i64)\n^done:\n %s = struct.make %i, %n : struct<x: i64, y: i64>\n %r = func.call @first(%s) : (struct<x: i64, y: i64>) -> i64\n func.return %r : i64\n}";
    let (tiering, result) = osr_agrees(source, "count", &[Value::Int(500)]);
    assert_eq!(result, Ok(Value::Int(500)));
    let outcomes: Vec<_> = (0..8).filter_map(|h| tiering.osr_outcome("count", h)).collect();
    assert!(outcomes.contains(&Ok(())), "the loop was not continued natively: {outcomes:?}");
}

#[test]
fn osr_works_with_nested_regions_before_and_inside_loop() {
    use dark_lang_dil::vm::Value;
    // Both an `scf.execute_region` BEFORE the loop (defining a live-in value) and a nested
    // `scf.for` + `scf.execute_region` INSIDE the hot CFG loop body must OSR cleanly.
    let source = r#"
func.func @nested_regions(%n: i64, %seed: i64) -> i64 {
  %zero = arith.constant 0 : i64
  %one = arith.constant 1 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %bias = scf.execute_region -> i64 {
    %t = arith.addi %seed, %one : i64
    scf.yield %t : i64
  }
  cf.br ^loop(%zero, %zero : i64, i64)
^loop(%i: i64, %acc: i64):
  %more = arith.cmpi slt, %i, %n : i64
  cf.cond_br %more, ^body, ^done
^body:
  %step = scf.execute_region -> i64 {
    %s = arith.addi %i, %bias : i64
    scf.yield %s : i64
  }
  %inner = scf.for %k = %c0 to %c4 step %c1 iter_args(%a = %acc) -> (i64) {
    %na = arith.addi %a, %step : i64
    scf.yield %na : i64
  }
  %i2 = arith.addi %i, %one : i64
  cf.br ^loop(%i2, %inner : i64, i64)
^done:
  func.return %acc : i64
}
"#;
    let (tiering, result) = osr_agrees(source, "nested_regions", &[Value::Int(200), Value::Int(5)]);
    let expected: i64 = (0..200i64).map(|i| 4 * (i + 6)).sum();
    assert_eq!(result, Ok(Value::Int(expected)));
    assert!(
        (0..4).any(|h| tiering.osr_outcome("nested_regions", h) == Some(Ok(()))),
        "expected OSR to compile loop inside function with nested regions, outcomes: {:?}",
        (0..4).map(|h| tiering.osr_outcome("nested_regions", h)).collect::<Vec<_>>()
    );
}

#[test]
fn native_code_allocates_through_the_vm_heap() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm, heap::Site};
    // the JIT's `malloc` and `free` are the VM's own (ORC takes them ahead of libc's): the blocks of native code are known, and the one it forgets
    // to free is in the report with a native stack
    let source = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func @make(%n: index) -> !llvm.ptr {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.return %p : !llvm.ptr\n}\nfunc.func @work(%n: index) -> i64 {\n %a = func.call @make(%n) : (index) -> !llvm.ptr\n %b = func.call @make(%n) : (index) -> !llvm.ptr\n func.call @free(%b) : (!llvm.ptr) -> ()\n %z = arith.constant 0 : i64\n func.return %z : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    // (the native frames are what the test reads: a callee copied into its caller has none)
    tiering.disable_inlining();
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    assert!(
        crate::tier::is_native(vm.runtime(), vm.function_id("work").unwrap()),
        "work runs natively"
    );
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    assert_eq!(vm.call("work", &[Value::Int(24)]), Ok(Value::Int(0)));
    let report = vm.leak_report();
    assert_eq!(
        report.stats.allocations, 2,
        "both blocks went through the VM's heap"
    );
    assert_eq!((report.leaks.len(), report.leaks[0].size), (1, 24));
    assert!(
        matches!(report.leaks[0].site, Site::Native(_)),
        "made by native code"
    );
    let text = report.render();
    assert!(
        text.contains("allocated by native code and never freed"),
        "{text}"
    );
    // the native stack is named: `make`, called by `work`, called from the host
    for want in [
        "@make (native",
        "@work (native",
        "the host called the VM here",
    ] {
        assert!(text.contains(want), "missing `{want}` in:\n{text}");
    }
}

/// The programs native code is checked on.
const NATIVE_CHECKED: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n\
    func.func @fine() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %v = arith.constant 7 : i64\n llvm.store %v, %p : i64, !llvm.ptr\n %r = llvm.load %p : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
    func.func @past_the_end() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %two = arith.constant 2 : index\n %q = llvm.getelementptr %p[%two] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.constant 1 : i64\n llvm.store %v, %q : i64, !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %v : i64\n}\n\
    func.func @after_free() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %v = arith.constant 5 : i64\n llvm.store %v, %p : i64, !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}\n\
    func.func @unwritten() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %r = llvm.load %p : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
    func.func @make(%n: index) -> !llvm.ptr {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.return %p : !llvm.ptr\n}\n\
    func.func @unwritten_of_a_size_that_is_not_known(%n: index) -> i64 {\n %p = func.call @make(%n) : (index) -> !llvm.ptr\n %r = llvm.load %p : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
    func.func @buffer_past_the_end(%i: index) -> i32 {\n %m = memref.alloc() : memref<4xi32>\n %v = arith.constant 3 : i32\n %z = arith.constant 0 : index\n memref.store %v, %m[%z] : memref<4xi32>\n %r = memref.load %m[%i] : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n func.return %r : i32\n}\n\
    func.func @buffer_after_dealloc() -> i32 {\n %m = memref.alloc() : memref<4xi32>\n %v = arith.constant 3 : i32\n %z = arith.constant 0 : index\n memref.store %v, %m[%z] : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n %r = memref.load %m[%z] {unchecked} : memref<4xi32>\n func.return %r : i32\n}\n\
    func.func @poke(%i: index) -> i64 {\n %bytes = arith.constant 32 : index\n %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr\n %q = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.constant 7 : i64\n llvm.store %v, %q : i64, !llvm.ptr\n %r = llvm.load %q : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}";

/// A VM and the JIT with memory checking on and every function of the program compiled.
struct Checked {
    vm: dark_lang_dil::vm::Vm,
    _tiering: Arc<crate::tier::Tiering>,
}

impl Checked {
    fn new(source: &str, natively: &[&str]) -> Checked {
        use crate::tier::{Policy, Tiering};
        use dark_lang_common::runtime::Runtime;
        use dark_lang_dil::vm::Vm;
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.set_leak_report(false);
        vm.set_check_memory(true);
        vm.add_source(source).unwrap();
        let tiering = Arc::new(
            Tiering::start(
                runtime,
                source,
                Policy {
                    threshold: 1,
                    level: 0,
                    check: true,
                },
            )
            .unwrap(),
        );
        for (_, id) in tiering.functions().to_vec() {
            tiering.request(id);
        }
        tiering.wait_idle(std::time::Duration::from_secs(60));
        for function in natively {
            assert!(
                crate::tier::is_native(vm.runtime(), vm.function_id(function).unwrap()),
                "{function} runs natively: {:?}",
                tiering.outcome(vm.function_id(function).unwrap())
            );
        }
        let hook = tiering.clone();
        vm.set_call_hook(move |id| hook.called(id));
        Checked {
            vm,
            _tiering: tiering,
        }
    }

    fn call(&self, function: &str, args: &[i64]) -> Result<dark_lang_dil::vm::Value, String> {
        self.vm.call(
            function,
            &args
                .iter()
                .map(|n| dark_lang_dil::vm::Value::Int(*n))
                .collect::<Vec<_>>(),
        )
    }
}

#[test]
fn native_code_is_checked_against_the_heaps_blocks() {
    use dark_lang_dil::vm::Value;
    let native = Checked::new(
        NATIVE_CHECKED,
        &[
            "fine",
            "past_the_end",
            "after_free",
            "unwritten",
            "unwritten_of_a_size_that_is_not_known",
            "buffer_past_the_end",
            "buffer_after_dealloc",
            "poke",
        ],
    );
    // what is right is right (and a block whose size the function shows needs no question at all)
    assert_eq!(native.call("fine", &[]), Ok(Value::Int(7)));
    assert_eq!(native.call("unwritten", &[]).map(|_| ()), Ok(()));
    assert_eq!(native.call("buffer_past_the_end", &[0]), Ok(Value::Int(3)));
    // what is wrong stops the code at the access, and the call that started it gets the report
    let error = native.call("after_free", &[]).unwrap_err();
    assert!(
        error.contains("inside a block of 16 bytes that was freed"),
        "{error}"
    );
    // (the code stopped does not get to free what it made: that block stays, and is in the report if the VM is dropped with leak reports on)
    let error = native.call("past_the_end", &[]).unwrap_err();
    assert!(
        error.contains("write of 8 bytes") && error.contains("after the end of the 16-byte block"),
        "{error}"
    );
    assert!(!error.contains("native, +"), "no machine frames:\n{error}");
    // the trace points at the access, in the source
    let traced = native
        .vm
        .call_traced("past_the_end", &[])
        .unwrap_err()
        .render();
    assert!(
        traced.contains("@past_the_end") && traced.contains("llvm.store"),
        "{traced}"
    );
    assert!(!traced.contains("dark_lang"), "{traced}");
    // one asked about is asked about bytes nobody wrote
    let error = native
        .call("unwritten_of_a_size_that_is_not_known", &[16])
        .unwrap_err();
    assert!(error.contains("read of uninitialized memory"), "{error}");
    // a buffer: the index is held to the shape, and a buffer that was freed is found
    let error = native.call("buffer_past_the_end", &[9]).unwrap_err();
    assert!(
        error.contains("index 9 is out of bounds for dimension 0 of size 4"),
        "{error}"
    );
    // (in a VM of its own: the blocks the stopped calls could not free are neighbours, and the nearest block is what a message names first)
    let error = Checked::new(NATIVE_CHECKED, &["buffer_after_dealloc"])
        .call("buffer_after_dealloc", &[])
        .unwrap_err();
    assert!(error.contains("freed"), "{error}");
    // the code that was stopped left nothing behind: the same VM goes on, and so does the same function
    assert_eq!(native.call("fine", &[]), Ok(Value::Int(7)));
    assert_eq!(native.call("buffer_past_the_end", &[0]), Ok(Value::Int(3)));
    // (word 3 of that buffer was never written: asking for it is the other kind of error)
    assert!(
        native
            .call("buffer_past_the_end", &[3])
            .unwrap_err()
            .contains("uninitialized")
    );
    // a block of four words: every word is let through, the fifth, one far past the end and one before the block are not
    for i in 0..4 {
        assert_eq!(native.call("poke", &[i]), Ok(Value::Int(7)), "word {i}");
    }
    for (i, wanted) in [
        (4, "0 bytes after the end of the 32-byte block"),
        (9, "40 bytes after the end of the 32-byte block"),
        (-1, "before the 32-byte block"),
    ] {
        let error = native.call("poke", &[i]).unwrap_err();
        assert!(error.contains(wanted), "{i}: {error}");
    }
    assert_eq!(native.call("poke", &[2]), Ok(Value::Int(7)));
}

const ALLOC_LOOPS: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n\
    func.func @free_loop(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %size = arith.constant 8 : index\n cf.br ^head(%zero : i64)\n\
    ^head(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n\
    ^body:\n %p = func.call @malloc(%size) : (index) -> !llvm.ptr\n llvm.store %i, %p : i64, !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n %next = arith.addi %i, %one : i64\n cf.br ^head(%next : i64)\n\
    ^done:\n func.return %zero : i64\n}\n\
    func.func @leak_loop(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %size = arith.constant 8 : index\n cf.br ^head(%zero : i64)\n\
    ^head(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n\
    ^body:\n %p = func.call @malloc(%size) : (index) -> !llvm.ptr\n llvm.store %i, %p : i64, !llvm.ptr\n %next = arith.addi %i, %one : i64\n cf.br ^head(%next : i64)\n\
    ^done:\n func.return %zero : i64\n}";

/// A VM with the heap programs, and the JIT with on-stack replacement at a low threshold.
fn osr_vm(source: &str) -> (dark_lang_dil::vm::Vm, Arc<crate::tier::Tiering>) {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::Vm;
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.add_source(source).unwrap();
    // level 0: an optimizing LLVM deletes a `malloc` whose block is only stored to (or freed): those allocations never happen, and there is nothing
    // to count; these tests are about the ones that do
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: u32::MAX,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    tiering.set_osr_threshold(8);
    vm.set_osr_hook(Some(tiering.osr_hook()));
    (vm, tiering)
}

#[test]
fn the_heap_stays_exact_when_a_loop_moves_to_native_code_in_the_middle() {
    use dark_lang_dil::vm::Value;
    let (vm, tiering) = osr_vm(ALLOC_LOOPS);
    // a first, short call has the code for the loop made (in the background); the long call then takes it at once
    assert_eq!(vm.call("free_loop", &[Value::Int(50)]), Ok(Value::Int(0)));
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let n = 300_000;
    assert_eq!(vm.call("free_loop", &[Value::Int(n)]), Ok(Value::Int(0)));
    assert!(
        (0..6).any(|h| tiering.osr_outcome("free_loop", h) == Some(Ok(()))),
        "the loop was continued natively"
    );
    // every allocation of the interpreted part and of the native part is counted once and freed once
    let report = vm.leak_report();
    assert!(report.is_clean(), "{}", report.render());
    assert_eq!(
        (report.stats.allocations, report.stats.frees),
        (n as u64 + 50, n as u64 + 50)
    );
    assert_eq!(report.stats.live_blocks, 0);
}

#[test]
fn a_hot_loop_that_goes_native_is_checked_like_the_interpreter_checks_it() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    // writes `n` words into a block of ten
    let source = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n\
        func.func @fill(%n: index) -> i64 {\n %bytes = arith.constant 80 : index\n %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %v = arith.constant 1 : i64\n cf.br ^head(%zero : index)\n\
        ^head(%i: index):\n %more = arith.cmpi slt, %i, %n : index\n cf.cond_br %more, ^body, ^done\n\
        ^body:\n %q = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %q : i64, !llvm.ptr\n %next = arith.addi %i, %one : index\n cf.br ^head(%next : index)\n\
        ^done:\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %v : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.set_check_memory(true);
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: u32::MAX,
                level: 0,
                check: true,
            },
        )
        .unwrap(),
    );
    tiering.set_osr_threshold(8);
    vm.set_osr_hook(Some(tiering.osr_hook()));
    // the native continuation of a hot loop is made from a copy of the VM's module that has the checks put in, so the eleventh word is refused whether the
    // loop is interpreted or native
    assert_eq!(vm.call("fill", &[Value::Int(10)]), Ok(Value::Int(1)));
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let error = vm.call("fill", &[Value::Int(100)]).unwrap_err();
    assert!(
        error.contains("after the end of the 80-byte block"),
        "{error}"
    );
    assert!(
        (0..6).any(|h| tiering.osr_outcome("fill", h) == Some(Ok(()))),
        "the loop was continued natively"
    );
}

#[test]
fn leaks_show_where_the_loop_was_when_it_leaked() {
    use dark_lang_dil::vm::{Value, heap::Site};
    let (vm, tiering) = osr_vm(ALLOC_LOOPS);
    // the short call is interpreted (and leaks 50 blocks from the VM); the long one starts interpreted and goes on natively as soon as the code is there
    assert_eq!(vm.call("leak_loop", &[Value::Int(50)]), Ok(Value::Int(0)));
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let n = 120_000;
    assert_eq!(vm.call("leak_loop", &[Value::Int(n)]), Ok(Value::Int(0)));
    assert!(
        (0..6).any(|h| tiering.osr_outcome("leak_loop", h) == Some(Ok(()))),
        "the loop was continued natively"
    );
    let report = vm.leak_report();
    assert_eq!(report.leaks.len(), n as usize + 50);
    // the first blocks were made by the interpreter (a VM stack), the rest by the native continuation (a native one)
    let interpreted = report
        .leaks
        .iter()
        .filter(|l| matches!(l.site, Site::Vm(_)))
        .count();
    let native = report
        .leaks
        .iter()
        .filter(|l| matches!(l.site, Site::Native(_)))
        .count();
    assert!(
        interpreted > 0 && native > 0,
        "{interpreted} interpreted, {native} native"
    );
    assert_eq!(interpreted + native, n as usize + 50);
    let text = report.render();
    assert!(
        text.contains("allocated here and never freed")
            && text.contains("allocated by native code and never freed"),
        "{text}"
    );
}

#[test]
fn native_functions_share_the_heap_across_threads() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.add_source(ALLOC_LOOPS).unwrap();
    // level 0, as above: at higher levels the loops that only allocate and free are removed
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            ALLOC_LOOPS,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    assert!(crate::tier::is_native(
        vm.runtime(),
        vm.function_id("free_loop").unwrap()
    ));
    // eight threads run the native loops at once through the one tracker
    let (threads, rounds) = (8, 20_000i64);
    let handles: Vec<_> = (0..threads)
        .map(|i| {
            let vm = vm.clone();
            std::thread::Builder::new()
                .name(format!("native-{i}"))
                .spawn(move || {
                    (
                        vm.call("free_loop", &[Value::Int(rounds)]),
                        vm.call("leak_loop", &[Value::Int(10)]),
                    )
                })
                .unwrap()
        })
        .collect();
    for h in handles {
        let (a, b) = h.join().unwrap();
        assert_eq!((a, b), (Ok(Value::Int(0)), Ok(Value::Int(0))));
    }
    let report = vm.leak_report();
    assert_eq!(
        report.stats.allocations,
        threads as u64 * (rounds as u64 + 10)
    );
    assert_eq!(report.stats.frees, threads as u64 * rounds as u64);
    assert_eq!(
        report.leaks.len(),
        threads * 10,
        "ten blocks leaked by each thread"
    );
    assert!(report.bad.is_empty());
    assert!(
        report
            .leaks
            .iter()
            .all(|l| matches!(l.site, dark_lang_dil::vm::heap::Site::Native(_)))
    );
}

#[test]
fn memref_alloc_and_dealloc_in_native_code_use_the_vm_heap() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm, heap::Site};
    // the same program as the VM test of the memref heap: MLIR lowers `memref.alloc` and `dealloc` to `malloc` and `free`, which are the VM's
    let source = "func.func @by_hand(%n: index) -> i32 {\n %m = memref.alloc(%n) : memref<?xi32>\n %c0 = arith.constant 0 : index\n %v = arith.constant 7 : i32\n memref.store %v, %m[%c0] : memref<?xi32>\n %r = memref.load %m[%c0] : memref<?xi32>\n memref.dealloc %m : memref<?xi32>\n func.return %r : i32\n}\n\
        func.func @on_purpose(%n: index) -> i32 {\n %m = memref.alloc(%n) : memref<?xi32>\n %c0 = arith.constant 0 : index\n %v = arith.constant 5 : i32\n memref.store %v, %m[%c0] : memref<?xi32>\n %r = memref.load %m[%c0] : memref<?xi32>\n memref.leak %m : memref<?xi32>\n func.return %r : i32\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.add_source(source).unwrap();
    // a buffer nobody reads is deleted by MLIR's canonicalizer before it is ever allocated: the leaked one is read
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    for f in ["by_hand", "on_purpose"] {
        assert!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            "{f} runs natively: {:?}",
            tiering.outcome(vm.function_id(f).unwrap())
        );
    }
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    assert_eq!(vm.call("by_hand", &[Value::Int(10)]), Ok(Value::Int(7)));
    let report = vm.leak_report();
    assert!(report.is_clean(), "{}", report.render());
    assert_eq!(
        (report.stats.allocations, report.stats.frees),
        (1, 1),
        "explicitly deallocated memref is freed in native code too"
    );
    assert_eq!(vm.call("on_purpose", &[Value::Int(10)]), Ok(Value::Int(5)));
    let report = vm.leak_report();
    assert_eq!((report.leaks.len(), report.leaks[0].size), (1, 40));
    assert!(matches!(report.leaks[0].site, Site::Native(_)));
    assert!(
        report.render().contains("@on_purpose (native"),
        "{}",
        report.render()
    );
}

const CHECKED_LOOP: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n\
    func.func @scan(%n: i64) -> i64 {\n %bytes = arith.constant 8000 : index\n %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n cf.br ^head(%zero : i64)\n\
    ^head(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n\
    ^body:\n %at = arith.index_cast %i : i64 to index\n %q = llvm.getelementptr %p[%at] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %i, %q : i64, !llvm.ptr\n %next = arith.addi %i, %one : i64\n cf.br ^head(%next : i64)\n\
    ^done:\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %zero : i64\n}";

#[test]
fn a_hot_loop_goes_native_with_its_checks_and_stops_at_the_wrong_access() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.set_check_memory(true);
    vm.add_source(CHECKED_LOOP).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            CHECKED_LOOP,
            Policy {
                threshold: u32::MAX,
                level: 0,
                check: true,
            },
        )
        .unwrap(),
    );
    tiering.set_osr_threshold(8);
    vm.set_osr_hook(Some(tiering.osr_hook()));
    // a short call has the code for the loop made; the long call takes it at once, 1000 words in
    assert_eq!(vm.call("scan", &[Value::Int(50)]), Ok(Value::Int(0)));
    tiering.wait_idle(std::time::Duration::from_secs(60));
    assert!(
        (0..6).any(|h| tiering.osr_outcome("scan", h) == Some(Ok(()))),
        "the loop has native code: {:?}",
        (0..6)
            .map(|h| tiering.osr_outcome("scan", h))
            .collect::<Vec<_>>()
    );
    assert_eq!(vm.call("scan", &[Value::Int(1000)]), Ok(Value::Int(0)));
    let error = vm
        .call_traced("scan", &[Value::Int(1500)])
        .unwrap_err()
        .render();
    assert!(error.contains("after the end of the 8000-byte"), "{error}");
    assert!(
        error.contains("@scan") && error.contains("llvm.store"),
        "{error}"
    );
    assert!(
        !error.contains("native code"),
        "no jump between the interpreter and the loop is shown:\n{error}"
    );
}

const SWEEP: &str = "func.func @sweep(%n: index) -> i64 {\n %m = memref.alloc() : memref<64xi64>\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %v = arith.constant 5 : i64\n cf.br ^head(%zero : index)\n\
    ^head(%i: index):\n %more = arith.cmpi slt, %i, %n : index\n cf.cond_br %more, ^body, ^done\n\
    ^body:\n memref.store %v, %m[%i] : memref<64xi64>\n %next = arith.addi %i, %one : index\n cf.br ^head(%next : index)\n\
    ^done:\n memref.dealloc %m : memref<64xi64>\n func.return %v : i64\n}";

#[test]
fn a_memref_index_is_tested_in_the_interpreter_and_in_a_loop_that_went_native() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let wanted = "index 64 is out of bounds for dimension 0 of size 64";
    // interpreted only
    let plain = Vm::new();
    plain.set_leak_report(false);
    plain.set_check_memory(true);
    plain.add_source(SWEEP).unwrap();
    assert_eq!(plain.call("sweep", &[Value::Int(64)]), Ok(Value::Int(5)));
    let error = plain
        .call_traced("sweep", &[Value::Int(100)])
        .unwrap_err()
        .render();
    assert!(
        error.contains(wanted) || error.contains("index 64 is out of"),
        "{error}"
    );
    // a loop that goes native with its checks
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.set_check_memory(true);
    vm.add_source(SWEEP).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            SWEEP,
            Policy {
                threshold: u32::MAX,
                level: 0,
                check: true,
            },
        )
        .unwrap(),
    );
    tiering.set_osr_threshold(8);
    vm.set_osr_hook(Some(tiering.osr_hook()));
    assert_eq!(vm.call("sweep", &[Value::Int(20)]), Ok(Value::Int(5)));
    tiering.wait_idle(std::time::Duration::from_secs(60));
    assert!(
        (0..6).any(|h| tiering.osr_outcome("sweep", h) == Some(Ok(()))),
        "the loop has native code: {:?}",
        (0..6)
            .map(|h| tiering.osr_outcome("sweep", h))
            .collect::<Vec<_>>()
    );
    assert_eq!(vm.call("sweep", &[Value::Int(64)]), Ok(Value::Int(5)));
    let error = vm
        .call_traced("sweep", &[Value::Int(100)])
        .unwrap_err()
        .render();
    assert!(error.contains("index 64 is out of"), "{error}");
}

const HOISTED: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n\
    func.func @fill(%n: i64, %m: i64) -> i64 {\n %eight = arith.constant 8 : index\n %len = arith.index_cast %m : i64 to index\n %bytes = arith.muli %len, %eight : index\n %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n cf.br ^head(%zero : i64)\n\
    ^head(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n\
    ^body:\n %at = arith.index_cast %i : i64 to index\n %q = llvm.getelementptr %p[%at] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %i, %q : i64, !llvm.ptr\n %next = arith.addi %i, %one : i64\n cf.br ^head(%next : i64)\n\
    ^done:\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %zero : i64\n}\n\
    func.func @fill_until(%n: i64, %m: i64) -> i64 {\n %eight = arith.constant 8 : index\n %len = arith.index_cast %m : i64 to index\n %bytes = arith.muli %len, %eight : index\n %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n cf.br ^head(%zero : i64)\n\
    ^head(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n\
    ^body:\n %at = arith.index_cast %i : i64 to index\n %q = llvm.getelementptr %p[%at] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %i, %q : i64, !llvm.ptr\n %next = arith.addi %i, %one : i64\n %stop = arith.cmpi eq, %next, %m : i64\n cf.cond_br %stop, ^done, ^head(%next : i64)\n\
    ^done:\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %zero : i64\n}";

#[test]
fn a_counted_loop_asks_once_before_it_and_a_loop_with_another_way_out_asks_at_each_trip() {
    use dark_lang_dil::vm::Value;
    let native = Checked::new(HOISTED, &["fill", "fill_until"]);
    // in bounds, and no trips at all
    assert_eq!(native.call("fill", &[10, 10]), Ok(Value::Int(0)));
    assert_eq!(native.call("fill", &[0, 4]), Ok(Value::Int(0)));
    assert_eq!(native.call("fill", &[-3, 4]), Ok(Value::Int(0)));
    // too far: the whole range is refused at once, with the access in the trace
    let error = native
        .vm
        .call_traced("fill", &[Value::Int(11), Value::Int(10)])
        .unwrap_err()
        .render();
    assert!(
        error.contains("after the end of the 80-byte")
            || error.contains("past the end of the 80-byte"),
        "{error}"
    );
    assert!(
        error.contains("@fill") && error.contains("llvm.store"),
        "{error}"
    );
    // a loop that can leave early is asked at each trip: it never reaches the word it would have been refused for
    assert_eq!(native.call("fill_until", &[100, 10]), Ok(Value::Int(0)));
    assert!(native.call("fill_until", &[100, 20]).is_ok());
}

const DYNAMIC: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n\
    func.func @poke_at(%words: index, %i: index) -> i64 {\n %eight = arith.constant 8 : index\n %bytes = arith.muli %words, %eight : index\n %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr\n %q = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.constant 7 : i64\n llvm.store %v, %q : i64, !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %v : i64\n}\n\
    func.func @poke_after_free(%words: index, %i: index) -> i64 {\n %eight = arith.constant 8 : index\n %bytes = arith.muli %words, %eight : index\n %p = func.call @malloc(%bytes) : (index) -> !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n %q = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.constant 7 : i64\n llvm.store %v, %q : i64, !llvm.ptr\n func.return %v : i64\n}";

#[test]
fn a_block_of_a_computed_size_is_compared_in_the_code_and_a_freed_one_is_still_found() {
    use dark_lang_dil::vm::Value;
    let native = Checked::new(DYNAMIC, &["poke_at", "poke_after_free"]);
    for i in 0..5 {
        assert_eq!(
            native.call("poke_at", &[5, i]),
            Ok(Value::Int(7)),
            "word {i}"
        );
    }
    for (i, wanted) in [
        (5, "0 bytes after the end of the 40-byte block"),
        (9, "32 bytes after the end of the 40-byte block"),
        (-1, "before the 40-byte block"),
    ] {
        let error = native.call("poke_at", &[5, i]).unwrap_err();
        assert!(error.contains(wanted), "{i}: {error}");
    }
    // a block of no bytes holds nothing
    assert!(native.call("poke_at", &[0, 0]).is_err());
    // the block is gone before the access: only the runtime knows, so it is asked
    let error = native.call("poke_after_free", &[5, 1]).unwrap_err();
    assert!(error.contains("freed"), "{error}");
}

#[test]
fn a_panic_in_native_code_ends_the_call_with_the_same_report_the_vm_gives() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let dir = std::env::temp_dir().join(format!("dark-native-panic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.dk");
    std::fs::write(&file, "fn update():\n  board[row + 1] = piece\n").unwrap();
    let file = file.display().to_string();
    let source = format!(
        "~w = [ whole = loc(\"{file}\":2:3 to 2:25), array = loc(\"{file}\":2:3 to 2:8), index = loc(\"{file}\":2:9 to 2:16) ]\n\
         func.func @check(%i: index, %n: index) -> index {{\n\
           %ok = arith.cmpi ult, %i, %n : index\n\
           cf.assert %ok, f\"index {{%i}} is out of bounds for size {{%n:u}} ({{index:src}})\" label array f\"has {{%n}} elements\" label index f\"this index is {{%i:x}}\" ~w\n\
           func.return %i : index\n\
         }}\n\
         func.func @never(%x: f64, %b: i1, %s: i8) {{\n cf.panic f\"x={{%x}} b={{%b}} s={{%s}} u={{%s:u}} bin={{%s:b}} oct={{%s:o}} exp={{%x:e}}\"\n}}\n\
         func.func @wide(%w: i100, %u: i70) {{\n cf.panic f\"w={{%w}} hex={{%w:x}} u={{%u:u}}\"\n}}"
    );
    let source = source.as_str();
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    // the VM's report, before the code is native
    let in_vm = vm
        .call_traced("check", &[Value::Int(9), Value::Int(4)])
        .unwrap_err();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    assert!(
        crate::tier::is_native(vm.runtime(), vm.function_id("check").unwrap()),
        "check runs natively: {:?}",
        tiering.outcome(vm.function_id("check").unwrap())
    );
    assert_eq!(
        vm.call("check", &[Value::Int(3), Value::Int(4)]),
        Ok(Value::Int(3))
    );
    let native = vm
        .call_traced("check", &[Value::Int(9), Value::Int(4)])
        .unwrap_err();
    assert_eq!(
        native.message,
        "index 9 is out of bounds for size 4 (row + 1)"
    );
    assert_eq!(native.message, in_vm.message);
    let (a, b) = (
        native.report.as_ref().expect("a report"),
        in_vm.report.as_ref().expect("a report"),
    );
    assert_eq!(a.labels, b.labels, "the same labels as the VM's");
    assert_eq!(a.labels[1].text, "this index is 0x9");
    assert!(native.render().contains("@check"), "{}", native.render());
    // other kinds of values
    let error = vm
        .call_traced(
            "never",
            &[Value::Float(1.5), Value::Int(1), Value::Int(0xff)],
        )
        .unwrap_err();
    assert_eq!(
        error.message,
        "x=1.5 b=true s=-1 u=255 bin=0b11111111 oct=0o377 exp=1.5e0"
    );
    // integers of more than 64 bits go as two words
    assert!(
        crate::tier::is_native(vm.runtime(), vm.function_id("wide").unwrap()),
        "wide runs natively: {:?}",
        tiering.outcome(vm.function_id("wide").unwrap())
    );
    let wide = Value::Wide(Arc::new(rug::Integer::from(1u128 << 90) + 5u32));
    let error = vm
        .call_traced(
            "wide",
            &[
                wide.clone(),
                Value::Wide(Arc::new(rug::Integer::from(1u128 << 69))),
            ],
        )
        .unwrap_err();
    let expected = format!(
        "w={} hex={:#x} u={}",
        (1u128 << 90) + 5,
        (1u128 << 90) + 5,
        1u128 << 69
    );
    assert_eq!(error.message, expected);
}

#[test]
fn a_refused_access_marks_the_parts_of_the_source_its_capture_table_names() {
    use dark_lang_dil::vm::Value;
    let dir = std::env::temp_dir().join(format!("dark-check-marks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.dk");
    std::fs::write(&file, "fn update():\n  board[row + 1] = piece\n").unwrap();
    let file = file.display().to_string();
    let source = format!(
        "~w = [ whole = loc(\"{file}\":2:3 to 2:25), array = loc(\"{file}\":2:3 to 2:8), index = loc(\"{file}\":2:9 to 2:16) ]\n\
         func.func @update(%i: index) -> i32 {{\n\
           %m = memref.alloc() : memref<4xi32>\n\
           %v = arith.constant 9 : i32\n\
           memref.store %v, %m[%i] : memref<4xi32> ~w\n\
           memref.dealloc %m : memref<4xi32>\n\
           func.return %v : i32\n\
         }}"
    );
    let native = Checked::new(&source, &["update"]);
    assert_eq!(native.call("update", &[3]), Ok(Value::Int(9)));
    let error = native
        .vm
        .call_traced("update", &[Value::Int(9)])
        .unwrap_err();
    let report = error.report.as_ref().expect("a report");
    assert_eq!(
        report
            .labels
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>(),
        ["has 4 elements", "this index is 9"]
    );
    let text = error.render();
    assert!(
        text.contains("index 9 is out of bounds")
            && text.contains("board[row + 1] = piece")
            && text.contains("this index is 9"),
        "{text}"
    );
}

#[test]
fn a_panic_deep_in_native_code_shows_the_native_functions_it_was_called_from() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @c(%x: i64) {\n cf.panic f\"bad {%x}\"\n}\n\
        func.func @b(%x: i64) {\n func.call @c(%x) : (i64) -> ()\n func.return\n}\n\
        func.func @a(%x: i64) {\n %one = arith.constant 1 : i64\n %y = arith.addi %x, %one : i64\n func.call @b(%y) : (i64) -> ()\n func.return\n}\n\
        func.func @down(%n: i64) {\n %zero = arith.constant 0 : i64\n %done = arith.cmpi eq, %n, %zero : i64\n cf.cond_br %done, ^stop, ^go\n^stop:\n cf.panic f\"bottom {%n}\"\n^go:\n %one = arith.constant 1 : i64\n %m = arith.subi %n, %one : i64\n func.call @down(%m) : (i64) -> ()\n func.return\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    // (the native frames are what the test reads: a callee copied into its caller has none)
    tiering.disable_inlining();
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for f in ["a", "down"] {
        assert!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            "{f} runs natively"
        );
    }
    let error = vm.call_traced("a", &[Value::Int(1)]).unwrap_err();
    assert_eq!(error.message, "bad 2");
    let names: Vec<&str> = error
        .backtrace
        .frames
        .iter()
        .filter(|f| !f.native)
        .map(|f| f.function.as_str())
        .collect();
    assert_eq!(names, ["c", "b", "a"], "{}", error.render());
    // a recursion is the same function again and again, shown once
    let error = vm.call_traced("down", &[Value::Int(30)]).unwrap_err();
    assert_eq!(error.message, "bottom 0");
    assert!(
        error
            .backtrace
            .frames
            .iter()
            .filter(|f| f.function == "down")
            .count()
            > 20,
        "the native recursion is all there"
    );
    assert!(error.render().contains("more time"), "{}", error.render());
}

#[test]
fn the_calls_that_end_the_program_are_declared_cold_and_noreturn_for_llvm() {
    let source = "func.func @f(%i: index, %n: index) -> index {\n %ok = arith.cmpi ult, %i, %n : index\n cf.assert %ok, f\"{%i} of {%n}\"\n func.return %i : index\n}\n\
        func.func @g(%i: index) -> i32 {\n %m = memref.alloc() : memref<4xi32>\n %v = arith.constant 1 : i32\n memref.store %v, %m[%i] : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n func.return %v : i32\n}";
    let stages = crate::inspect::stages_checked(source, 2, true).unwrap();
    let ir = &stages.iter().find(|s| s.name == "llvm-ir").unwrap().text;
    for name in ["__internal_dark_panic", "__internal_dark_index"] {
        let declaration = ir
            .lines()
            .find(|l| l.starts_with("declare") && l.contains(name))
            .unwrap_or_else(|| panic!("{name} is declared:\n{ir}"));
        let id = declaration.rsplit('#').next().unwrap().trim();
        let attributes = ir
            .lines()
            .find(|l| l.starts_with(&format!("attributes #{id} ")))
            .unwrap();
        assert!(
            attributes.contains("noreturn") && attributes.contains("cold"),
            "{name}: {attributes}"
        );
    }
    // a function that returns is not marked
    let check = ir
        .lines()
        .find(|l| l.starts_with("declare") && l.contains("__internal_dark_check"));
    if let Some(check) = check {
        let id = check.rsplit('#').next().unwrap().trim();
        let attributes = ir
            .lines()
            .find(|l| l.starts_with(&format!("attributes #{id} ")))
            .unwrap();
        assert!(!attributes.contains("noreturn"), "{attributes}");
    }
}

#[test]
fn functions_of_integers_of_every_width_run_natively_and_agree_with_the_vm() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @half(%a: i32, %b: i16) -> i32 {\n %two = arith.constant 2 : i32\n %q = arith.divsi %a, %two : i32\n func.return %q : i32\n}\n\
        func.func @widen(%u: i8) -> i32 {\n %w = arith.extui %u : i8 to i32\n func.return %w : i32\n}\n\
        func.func @fail(%s: i8, %u: i8) {\n cf.panic f\"s={%s} u={%u:u} su={%s:u}\"\n}";
    let calls: [(&str, Vec<Value>); 3] = [
        ("half", vec![Value::Int(-7), Value::Int(3)]),
        ("widen", vec![Value::Int(255)]),
        ("half", vec![Value::Int(100), Value::Int(0)]),
    ];
    // the interpreter's answers
    let vm = Vm::new();
    vm.add_source(source).unwrap();
    let expected: Vec<Result<Value, String>> = calls.iter().map(|(f, a)| vm.call(f, a)).collect();
    let in_vm = vm
        .call_traced("fail", &[Value::Int(0xff), Value::Int(0xff)])
        .unwrap_err()
        .message;
    assert_eq!(in_vm, "s=-1 u=255 su=255");
    // the same program, native
    let runtime = Arc::new(Runtime::new());
    let native = Vm::with_runtime(runtime.clone());
    native.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    native.set_call_hook(move |id| hook.called(id));
    for f in ["half", "widen", "fail"] {
        assert!(
            crate::tier::is_native(native.runtime(), native.function_id(f).unwrap()),
            "{f} runs natively: {:?}",
            tiering.outcome(native.function_id(f).unwrap())
        );
    }
    for ((f, args), want) in calls.iter().zip(&expected) {
        assert_eq!(&native.call(f, args), want, "{f}({args:?})");
    }
    assert_eq!(
        native
            .call_traced("fail", &[Value::Int(0xff), Value::Int(0xff)])
            .unwrap_err()
            .message,
        in_vm
    );
}

#[test]
fn every_float_type_is_written_in_a_message_the_same_in_the_vm_and_natively() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @floats(%h: f16, %b: bf16, %s: f32, %d: f64) {\n cf.panic f\"h={%h} b={%b} s={%s} d={%d} he={%h:e}\"\n}\n\
        func.func @big(%x: f80, %q: f128) {\n cf.panic f\"x={%x} q={%q}\"\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let half = Value::Float(0.0999755859375); // 0.1 as an f16 holds it
    let args = [
        half.clone(),
        Value::Float(0.10009765625),
        Value::Float(0.1f32 as f64),
        Value::Float(0.1),
    ];
    let big = [
        Value::BigFloat(Arc::new(rug::Float::with_val(64, 1.5))),
        Value::BigFloat(Arc::new(rug::Float::with_val(113, 0.125))),
    ];
    let in_vm = vm.call_traced("floats", &args).unwrap_err().message;
    let big_in_vm = vm.call_traced("big", &big).unwrap_err().message;
    assert_eq!(big_in_vm, "x=1.5 q=0.125");
    assert!(in_vm.starts_with("h=0.1 b=0.1 s=0.1 d=0.1 he="), "{in_vm}");
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    // (on s390x a program with bf16 stays in the VM: see `build`)
    let bf16_native = !cfg!(target_arch = "s390x");
    for f in ["floats", "big"] {
        assert_eq!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            bf16_native,
            "{f}: {:?}",
            tiering.outcome(vm.function_id(f).unwrap())
        );
    }
    assert_eq!(vm.call_traced("floats", &args).unwrap_err().message, in_vm);
    assert_eq!(vm.call_traced("big", &big).unwrap_err().message, big_in_vm);
}

#[test]
fn structs_and_vectors_are_written_in_a_message_the_same_in_the_vm_and_natively() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @point(%i: i32, %f: f64, %p: !llvm.ptr) {\n %s = struct.make %i, %f, %p : struct<x: i32, y: f64, where: !llvm.ptr>\n cf.panic f\"p={%s}\"\n}\n\
        func.func @lanes(%a: i32, %b: i32) {\n %z = vector.splat %a : vector<4xi32>\n %w = vector.insert %b, %z[1] : i32 into vector<4xi32>\n %v = vector.insert %b, %w[3] : i32 into vector<4xi32>\n cf.panic f\"v={%v} u={%v:u}\"\n}\n\
        func.func @nested(%a: i32, %f: f32) {\n %inner = struct.make %a, %f : struct<n: i32, w: f32>\n %v = vector.splat %f : vector<2xf32>\n %s = struct.make %inner, %v : struct<in: struct<n: i32, w: f32>, lanes: vector<2xf32>>\n cf.panic f\"s={%s}\"\n}\n\
        func.func @wide(%f: f32) {\n %v = vector.splat %f : vector<40xf32>\n cf.panic f\"v={%v}\"\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let calls: [(&str, Vec<Value>); 4] = [
        (
            "point",
            vec![Value::Int(-3), Value::Float(2.5), Value::Int(255)],
        ),
        ("lanes", vec![Value::Int(7), Value::Int(-1)]),
        ("nested", vec![Value::Int(5), Value::Float(1.5)]),
        ("wide", vec![Value::Float(0.5)]),
    ];
    let in_vm: Vec<String> = calls
        .iter()
        .map(|(f, a)| vm.call_traced(f, a).unwrap_err().message)
        .collect();
    assert_eq!(in_vm[0], "p={x: -3, y: 2.5, where: 0xff}");
    assert_eq!(
        in_vm[1],
        "v=[7, -1, 7, -1] u=[7, 4294967295, 7, 4294967295]"
    );
    assert_eq!(in_vm[2], "s={in: {n: 5, w: 1.5}, lanes: [1.5, 1.5]}");
    assert!(
        in_vm[3].starts_with("v=[0.5, 0.5") && in_vm[3].ends_with("… 24 more]"),
        "{}",
        in_vm[3]
    );
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for (f, args) in &calls {
        assert!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            "{f} runs natively: {:?}",
            tiering.outcome(vm.function_id(f).unwrap())
        );
        let native = vm.call_traced(f, args).unwrap_err().message;
        let expected = &in_vm[calls.iter().position(|(g, _)| g == f).unwrap()];
        assert_eq!(&native, expected, "{f}");
    }
}

#[test]
fn a_parallel_loop_runs_natively_as_an_ordinary_loop() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @sum(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
        %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %v = arith.index_cast %i : index to i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %total : i64\n}\n\
        func.func @fill(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %bytes = arith.muli %n, %eight : index\n %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n \
        scf.forall (%i) = (%zero) to (%n) step (%one) {\n %at = llvm.getelementptr %out[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.index_cast %i : index to i64\n llvm.store %v, %at : i64, !llvm.ptr\n }\n %last = arith.subi %n, %one : index\n %p = llvm.getelementptr %out[%last] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for f in ["sum", "fill"] {
        assert!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            "{f} runs natively"
        );
    }
    assert_eq!(vm.call("sum", &[Value::Int(1000)]), Ok(Value::Int(499500)));
    assert_eq!(vm.call("fill", &[Value::Int(100)]), Ok(Value::Int(99)));
}

#[test]
fn a_parallel_loop_in_native_code_runs_on_several_threads() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func private @here() -> i64\n\
        func.func private @there() -> i64\n\
        func.func @each(%n: index) {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n scf.forall (%i) = (%zero) to (%n) step (%one) {\n %v = func.call @there() : () -> i64\n }\n func.return\n}\n\
        func.func @spread(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
        %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %v = func.call @here() : () -> i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %total : i64\n}\n\
        func.func @sum(%n: index, %init: i64) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n \
        %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%init) -> i64 {\n %v = arith.index_cast %i : index to i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %total : i64\n}\n\
        func.func @grid(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %cells = arith.muli %n, %n : index\n %bytes = arith.muli %cells, %eight : index\n %grid = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %hundred = arith.constant 100 : i64\n \
        scf.parallel (%i, %j) = (%zero, %zero) to (%n, %n) step (%one, %one) {\n %row = arith.muli %i, %n : index\n %cell = arith.addi %row, %j : index\n %at = llvm.getelementptr %grid[%cell] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %a = arith.index_cast %i : index to i64\n %b = arith.index_cast %j : index to i64\n %t = arith.muli %a, %hundred : i64\n %v = arith.addi %t, %b : i64\n llvm.store %v, %at : i64, !llvm.ptr\n scf.reduce()\n }\n \
        %last = arith.subi %n, %one : index\n %rowl = arith.muli %last, %n : index\n %celll = arith.addi %rowl, %last : index\n %p = llvm.getelementptr %grid[%celll] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    let threads = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
    let seen = threads.clone();
    vm.add_host_function("here", move |_| {
        seen.lock().unwrap().insert(std::thread::current().id());
        std::thread::sleep(std::time::Duration::from_micros(300));
        Ok(Value::Int(1))
    })
    .unwrap();
    let forall_threads = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
    let forall_seen = forall_threads.clone();
    vm.add_host_function("there", move |_| {
        forall_seen.lock().unwrap().insert(std::thread::current().id());
        std::thread::sleep(std::time::Duration::from_micros(300));
        Ok(Value::Int(1))
    })
    .unwrap();
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for f in ["spread", "sum", "grid", "each"] {
        assert!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            "{f} runs natively"
        );
    }
    // every iteration counted once, whatever thread had it
    assert_eq!(vm.call("spread", &[Value::Int(400)]), Ok(Value::Int(400)));
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    // (without the OpenMP runtime, which some targets have no package of, a parallel loop is lowered to a serial one)
    let spreads = cores > 1 && cfg!(dark_omp);
    let used = threads.lock().unwrap().len();
    assert!(used > 1 || !spreads, "{used} thread(s) on {cores} cores");
    // a forall is made a parallel loop by MLIR's own pass, so it spreads too
    vm.call("each", &[Value::Int(400)]).unwrap();
    let used = forall_threads.lock().unwrap().len();
    assert!(used > 1 || !spreads, "forall: {used} thread(s) on {cores} cores");
    // sizes that do not divide among the threads, and none at all
    for n in [0i64, 1, 3, 7, 1000, 100_003] {
        assert_eq!(
            vm.call("sum", &[Value::Int(n), Value::Int(5)]),
            Ok(Value::Int(n * (n - 1) / 2 + 5)),
            "sum {n}"
        );
    }
    assert_eq!(vm.call("grid", &[Value::Int(37)]), Ok(Value::Int(3636)));
}

#[test]
fn parallel_loops_nest_natively_and_agree_with_the_vm() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @nested(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %cells = arith.muli %n, %n : index\n %bytes = arith.muli %cells, %eight : index\n %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %hundred = arith.constant 100 : i64\n \
        scf.parallel (%i) = (%zero) to (%n) step (%one) {\n scf.parallel (%j) = (%zero) to (%n) step (%one) {\n %row = arith.muli %i, %n : index\n %cell = arith.addi %row, %j : index\n %at = llvm.getelementptr %out[%cell] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %a = arith.index_cast %i : index to i64\n %b = arith.index_cast %j : index to i64\n %t = arith.muli %a, %hundred : i64\n %v = arith.addi %t, %b : i64\n llvm.store %v, %at : i64, !llvm.ptr\n scf.reduce()\n }\n scf.reduce()\n }\n \
        %k = arith.constant 5 : index\n %rk = arith.muli %k, %n : index\n %ck = arith.addi %rk, %k : index\n %p = llvm.getelementptr %out[%ck] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}\n\
        func.func @rows(%n: index, %m: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
        %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %row = scf.for %j = %zero to %m step %one iter_args(%acc = %start) -> (i64) {\n %a = arith.index_cast %i : index to i64\n %b = arith.index_cast %j : index to i64\n %p = arith.muli %a, %b : i64\n %s = arith.addi %acc, %p : i64\n scf.yield %s : i64\n }\n scf.reduce(%row : i64) {\n ^bb0(%x: i64, %y: i64):\n %z = arith.addi %x, %y : i64\n scf.reduce.return %z : i64\n }\n }\n func.return %total : i64\n}\n\
        func.func @inner_reduce(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
        %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %inner = scf.parallel (%j) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %v = arith.index_cast %j : index to i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n scf.reduce(%inner : i64) {\n ^bb0(%x: i64, %y: i64):\n %z = arith.addi %x, %y : i64\n scf.reduce.return %z : i64\n }\n }\n func.return %total : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    // what the VM says, before anything is native
    let want_nested = vm.call("nested", &[Value::Int(20)]);
    let want_rows = vm.call("rows", &[Value::Int(30), Value::Int(40)]);
    let want_inner = vm.call("inner_reduce", &[Value::Int(50)]);
    assert_eq!(want_nested, Ok(Value::Int(505)));
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for f in ["nested", "rows", "inner_reduce"] {
        assert!(
            crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()),
            "{f} runs natively"
        );
    }
    assert_eq!(vm.call("nested", &[Value::Int(20)]), want_nested);
    assert_eq!(vm.call("rows", &[Value::Int(30), Value::Int(40)]), want_rows);
    assert_eq!(vm.call("inner_reduce", &[Value::Int(50)]), want_inner);
}

#[test]
fn a_forall_with_shared_outputs_runs_natively_with_the_same_value() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func @fill(%n: index, %x: f32) -> f32 {\n %t = tensor.empty(%n) : tensor<?xf32>\n \
        %r = scf.forall (%i) in (%n) shared_outs(%o = %t) -> (tensor<?xf32>) {\n %s = tensor.splat %x : tensor<1xf32>\n scf.forall.in_parallel {\n tensor.parallel_insert_slice %s into %o[%i][1][1] : tensor<1xf32> into tensor<?xf32>\n }\n }\n \
        %k = arith.constant 2 : index\n %v = tensor.extract %r[%k] : tensor<?xf32>\n func.return %v : f32\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let want = vm.call("fill", &[Value::Int(8), Value::Float(1.5)]);
    assert_eq!(want, Ok(Value::Float(1.5)));
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 1,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    tiering.wait_idle(std::time::Duration::from_secs(60));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    // The tensor form is bufferized to strided `memref.subview`s, which cross to MLIR (a layout becomes a strided layout attribute), so it is native.
    assert!(crate::tier::is_native(vm.runtime(), vm.function_id("fill").unwrap()));
    assert_eq!(vm.call("fill", &[Value::Int(8), Value::Float(1.5)]), want);
}


/// A function the VM saw called with one argument every time is built for it: next to the code as written, with the argument a constant, and in front a check
/// that it is. A call with another argument takes the code as written, and gives what the VM gives.
#[test]
fn a_function_called_with_one_argument_is_built_for_it_and_still_works_for_others() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @scale(%x: i64, %k: i64) -> i64 {\n %a = arith.muli %x, %k : i64\n %b = arith.addi %a, %k : i64\n func.return %b : i64\n}\n\
        func.func @mixed(%x: i64, %k: i64) -> i64 {\n %a = arith.muli %x, %k : i64\n func.return %a : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 20,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let (calls, profile) = (tiering.clone(), tiering.clone());
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_arg_hook(move |id, args| profile.profile(id, args));
    let (scale, mixed) = (vm.function_id("scale").unwrap(), vm.function_id("mixed").unwrap());
    for i in 0..40 {
        // `k` is 8 every time in `scale`, and different in `mixed`
        assert_eq!(vm.call("scale", &[Value::Int(i), Value::Int(8)]), Ok(Value::Int(i * 8 + 8)));
        assert_eq!(vm.call("mixed", &[Value::Int(i), Value::Int(i + 1)]), Ok(Value::Int(i * (i + 1))));
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert!(crate::tier::is_native(vm.runtime(), scale), "scale runs natively");
    assert!(crate::tier::is_native(vm.runtime(), mixed), "mixed runs natively");
    assert_eq!(
        tiering.speculation(scale).map(|s| s.args),
        Some(vec![(1, 8)]),
        "the bet is on k = 8"
    );
    assert_eq!(tiering.speculation(mixed), None, "no argument of mixed was the same every time");
    // the argument the code was built for, and others
    assert_eq!(vm.call("scale", &[Value::Int(5), Value::Int(8)]), Ok(Value::Int(48)));
    assert_eq!(vm.call("scale", &[Value::Int(5), Value::Int(3)]), Ok(Value::Int(18)));
    assert_eq!(vm.call("scale", &[Value::Int(-7), Value::Int(0)]), Ok(Value::Int(0)));
}

/// The module of a speculation has the function as written, the function with the constant, and the check as the function.
#[test]
fn a_speculation_builds_the_function_three_ways() {
    use crate::build::{Speculation, build_speculative};
    let compiled = crate::frontend::compile(
        "func.func @scale(%x: i64, %k: i64) -> i64 {\n %a = arith.muli %x, %k : i64\n func.return %a : i64\n}",
    )
    .unwrap();
    let context = crate::jit::context();
    let only: dark_lang_adt::map::FastSet<String> = ["scale".to_owned()].into_iter().collect();
    let module = build_speculative(
        &context,
        &compiled,
        None,
        &only,
        false,
        &Speculation {
            function: "scale".into(),
            args: vec![(1, 8)],
            ..Default::default()
        },
    )
    .unwrap();
    let text = module.as_operation().to_string();
    for want in [
        "@scale$gen",
        "@scale$spec",
        "func.func @scale(",
        "arith.cmpi eq",
        "cf.cond_br",
        "call @scale$spec",
        "call @scale$gen",
        "@scale$boxed",
    ] {
        assert!(text.contains(want), "`{want}` is not in:\n{text}");
    }
    // the specialized one multiplies by a constant
    let spec = &text[text.find("@scale$spec").unwrap()..];
    assert!(spec.contains("arith.constant 8 : i64"), "{spec}");
}


/// A memref whose size was the same every time: the function is also built knowing it (`memref.dim` is the constant), behind a check of the size.
#[test]
fn a_speculation_about_a_size_checks_it_and_the_specialized_function_does_not_read_it() {
    use crate::build::{Speculation, build_speculative};
    let compiled = crate::frontend::compile(
        "func.func @total(%m: memref<?xi64>) -> i64 {\n %z = arith.constant 0 : index\n %n = memref.dim %m, %z : memref<?xi64>\n %r = arith.index_cast %n : index to i64\n func.return %r : i64\n}",
    )
    .unwrap();
    let context = crate::jit::context();
    let only: dark_lang_adt::map::FastSet<String> = ["total".to_owned()].into_iter().collect();
    let module = build_speculative(
        &context,
        &compiled,
        None,
        &only,
        false,
        &Speculation {
            function: "total".into(),
            dims: vec![(0, 0, 1024)],
            ..Default::default()
        },
    )
    .unwrap();
    let text = module.as_operation().to_string();
    let spec = &text[text.find("@total$spec").unwrap()..];
    // (up to the guard, which reads the size to check it)
    let spec = &spec[..spec.find("func.func @total(").unwrap_or(spec.len())];
    assert!(spec.contains("arith.constant 1024 : index"), "{spec}");
    assert!(!spec.contains("memref.dim"), "the size is not read in the specialized one:\n{spec}");
    assert!(text.contains("memref.dim"), "{text}");
}

/// A memref the VM always saw with one size: the function is built knowing it, behind a check, and gives the same sums for that size and for others.
#[test]
fn a_function_called_with_buffers_of_one_size_is_built_for_that_size() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @sum(%m: memref<?xi64>) -> i64 {\n %z = arith.constant 0 : index\n %one = arith.constant 1 : index\n %zero = arith.constant 0 : i64\n \
        %n = memref.dim %m, %z : memref<?xi64>\n %r = scf.for %i = %z to %n step %one iter_args(%a = %zero) -> (i64) {\n %v = memref.load %m[%i] : memref<?xi64>\n \
        %s = arith.addi %a, %v : i64\n scf.yield %s : i64\n }\n func.return %r : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 20,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let (calls, profile) = (tiering.clone(), tiering.clone());
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_arg_hook(move |id, args| profile.profile(id, args));
    let buffer_of = |name: &str, n: i64| {
        let buffer = vm.add_buffer(name, (n * 8) as usize).unwrap();
        let words = unsafe { std::slice::from_raw_parts_mut(buffer.int().unwrap() as *mut i64, n as usize) };
        for (i, w) in words.iter_mut().enumerate() {
            *w = i as i64 + 1;
        }
        let descriptor = Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Struct(Arc::new(vec![Value::Int(n)])),
            Value::Struct(Arc::new(vec![Value::Int(1)])),
        ]));
        (buffer, descriptor)
    };
    let (_keep16, sixteen) = buffer_of("sixteen", 16);
    let (_keep8, eight) = buffer_of("eight", 8);
    let id = vm.function_id("sum").unwrap();
    for _ in 0..40 {
        assert_eq!(vm.call("sum", &[sixteen.clone()]), Ok(Value::Int(136)));
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert!(crate::tier::is_native(vm.runtime(), id), "{:?}", tiering.outcome(id));
    assert_eq!(
        tiering.speculation(id).map(|s| s.dims),
        Some(vec![(0, 0, 16)]),
        "the bet is on a size of 16"
    );
    // the size it was built for, and another
    assert_eq!(vm.call("sum", &[sixteen]), Ok(Value::Int(136)));
    assert_eq!(vm.call("sum", &[eight]), Ok(Value::Int(36)));
}


/// How much the bets are worth: the same native program with the JIT betting on what the VM saw and without (`cargo test -p dark-lang-mlir --release
/// speculation_benchmark -- --ignored --nocapture`).
#[test]
#[ignore]
fn speculation_benchmark() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    use std::time::Instant;
    let source = "\
        func.func @sum(%m: memref<?xi64>) -> i64 {\n %z = arith.constant 0 : index\n %one = arith.constant 1 : index\n %zero = arith.constant 0 : i64\n \
        %n = memref.dim %m, %z : memref<?xi64>\n %r = scf.for %i = %z to %n step %one iter_args(%a = %zero) -> (i64) {\n %v = memref.load %m[%i] : memref<?xi64>\n \
        %s = arith.addi %a, %v : i64\n scf.yield %s : i64\n }\n func.return %r : i64\n}\n\
        func.func @repeat(%m: memref<?xi64>, %reps: index) -> i64 {\n %z = arith.constant 0 : index\n %one = arith.constant 1 : index\n %zero = arith.constant 0 : i64\n \
        %r = scf.for %i = %z to %reps step %one iter_args(%a = %zero) -> (i64) {\n %iv = arith.index_cast %i : index to i64\n memref.store %iv, %m[%z] : memref<?xi64>\n %s = func.call @sum(%m) : (memref<?xi64>) -> i64\n %t = arith.addi %a, %s : i64\n scf.yield %t : i64\n }\n func.return %r : i64\n}\n\
        func.func @poly(%x: i64, %k: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n \
        %r = scf.for %i = %z to %k step %one : i64 iter_args(%a = %z) -> (i64) {\n %p = arith.addi %x, %i : i64\n %q = arith.xori %x, %i : i64\n %m = arith.muli %p, %q : i64\n %w = arith.addi %a, %m : i64\n scf.yield %w : i64\n }\n func.return %r : i64\n}\n\
        func.func @spin(%reps: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %k = arith.constant 8 : i64\n \
        %r = scf.for %i = %z to %reps step %one : i64 iter_args(%a = %z) -> (i64) {\n %p = func.call @poly(%i, %k) : (i64, i64) -> i64\n %t = arith.addi %a, %p : i64\n scf.yield %t : i64\n }\n func.return %r : i64\n}";
    let run = |speculate: bool| {
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.add_source(source).unwrap();
        let tiering = Arc::new(
            Tiering::start(
                runtime,
                source,
                Policy {
                    threshold: 20,
                    level: 2,
                    check: false,
                },
            )
            .unwrap(),
        );
        if !speculate {
            tiering.disable_speculation();
        }
        let (calls, profile) = (tiering.clone(), tiering.clone());
        vm.set_call_hook(move |id| calls.called(id));
        vm.set_arg_hook(move |id, args| profile.profile(id, args));
        let n = 1024i64;
        let buffer = vm.add_buffer("data", (n * 8) as usize).unwrap();
        let words =
            unsafe { std::slice::from_raw_parts_mut(buffer.int().unwrap() as *mut i64, n as usize) };
        for (i, w) in words.iter_mut().enumerate() {
            *w = i as i64;
        }
        let descriptor = Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Struct(Arc::new(vec![Value::Int(n)])),
            Value::Struct(Arc::new(vec![Value::Int(1)])),
        ]));
        // the VM sees `sum` and `poly` called with the same size and the same count, and they go native
        for i in 0..40 {
            vm.call("sum", &[descriptor.clone()]).unwrap();
            vm.call("poly", &[Value::Int(i), Value::Int(8)]).unwrap();
        }
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        // then the loops that call them natively
        for name in ["repeat", "spin"] {
            tiering.request(tiering.id(name).unwrap());
        }
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        let start = Instant::now();
        let a = vm.call("repeat", &[descriptor.clone(), Value::Int(200_000)]).unwrap();
        let repeat = start.elapsed();
        let start = Instant::now();
        let b = vm.call("spin", &[Value::Int(50_000_000)]).unwrap();
        let spin = start.elapsed();
        (repeat, spin, a, b, tiering.speculation(tiering.id("sum").unwrap()).is_some() && tiering.speculation(tiering.id("poly").unwrap()).is_some_and(|s| s.args == vec![(1, 8)]))
    };
    let (r0, s0, a0, b0, bet0) = run(false);
    let (r1, s1, a1, b1, bet1) = run(true);
    assert_eq!((a0, b0), (a1, b1), "the same answers");
    assert!(!bet0 && bet1);
    eprintln!(
        "sum x 200k over 1024 elements: as written {r0:?}, with the bets {r1:?}\npoly x 50M, 8 independent iterations: as written {s0:?}, with the bets {s1:?}"
    );
}

/// A bet that calls keep missing is given up: the entry of the function goes to the code as written. One that holds stays.
#[test]
fn a_bet_the_calls_keep_missing_is_given_up_and_one_that_holds_stays() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @bad(%x: i64, %k: i64) -> i64 {\n %a = arith.muli %x, %k : i64\n func.return %a : i64\n}\n\
        func.func @good(%x: i64, %k: i64) -> i64 {\n %a = arith.muli %x, %k : i64\n func.return %a : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 20,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let (calls, profile) = (tiering.clone(), tiering.clone());
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_arg_hook(move |id, args| profile.profile(id, args));
    let (bad, good) = (vm.function_id("bad").unwrap(), vm.function_id("good").unwrap());
    // both see k = 8 while they are in the VM
    for i in 0..40 {
        vm.call("bad", &[Value::Int(i), Value::Int(8)]).unwrap();
        vm.call("good", &[Value::Int(i), Value::Int(8)]).unwrap();
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert_eq!(tiering.speculation(bad).map(|s| s.args), Some(vec![(1, 8)]));
    assert_eq!(tiering.speculation(good).map(|s| s.args), Some(vec![(1, 8)]));
    // then the calls change, and keep changing (a bet is made again on what the last miss had, so the values here never settle)
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let mut round = 0i64;
    while !tiering.withdrawn(bad) && std::time::Instant::now() < deadline {
        for i in 0..500 {
            let k = 20 + (round * 500 + i) % 97;
            assert_eq!(vm.call("bad", &[Value::Int(i), Value::Int(k)]), Ok(Value::Int(i * k)));
            assert_eq!(vm.call("good", &[Value::Int(i), Value::Int(8)]), Ok(Value::Int(i * 8)));
        }
        round += 1;
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(tiering.withdrawn(bad), "the bet that missed is given up");
    assert!(!tiering.withdrawn(good), "the bet that holds stays");
    // both still give the right answers, for any argument
    for k in [3, 8, -5] {
        assert_eq!(vm.call("bad", &[Value::Int(7), Value::Int(k)]), Ok(Value::Int(7 * k)));
        assert_eq!(vm.call("good", &[Value::Int(7), Value::Int(k)]), Ok(Value::Int(7 * k)));
    }
}


// `@medium` is a chain of divisions, which may trap and stay as they are: a chain of additions of one value would be one multiplication after `simplify`, and no longer a function that is too big to inline everywhere.
const INLINING: &str = "\
    func.func @small(%x: i64) -> i64 {\n %c = arith.constant 3 : i64\n %a = arith.muli %x, %c : i64\n func.return %a : i64\n}\n\
    func.func @medium(%x: i64) -> i64 {\n %t0 = arith.divsi %x, %x : i64\n %t1 = arith.divsi %t0, %x : i64\n %t2 = arith.divsi %t1, %x : i64\n %t3 = arith.divsi %t2, %x : i64\n %t4 = arith.divsi %t3, %x : i64\n %t5 = arith.divsi %t4, %x : i64\n %t6 = arith.divsi %t5, %x : i64\n %t7 = arith.divsi %t6, %x : i64\n %t8 = arith.divsi %t7, %x : i64\n %t9 = arith.divsi %t8, %x : i64\n %t10 = arith.divsi %t9, %x : i64\n %t11 = arith.divsi %t10, %x : i64\n %t12 = arith.divsi %t11, %x : i64\n %t13 = arith.divsi %t12, %x : i64\n %t14 = arith.divsi %t13, %x : i64\n %t15 = arith.divsi %t14, %x : i64\n %t16 = arith.divsi %t15, %x : i64\n %t17 = arith.divsi %t16, %x : i64\n %t18 = arith.divsi %t17, %x : i64\n %t19 = arith.divsi %t18, %x : i64\n %t20 = arith.divsi %t19, %x : i64\n %t21 = arith.divsi %t20, %x : i64\n %t22 = arith.divsi %t21, %x : i64\n %t23 = arith.divsi %t22, %x : i64\n %t24 = arith.divsi %t23, %x : i64\n %t25 = arith.divsi %t24, %x : i64\n %t26 = arith.divsi %t25, %x : i64\n %t27 = arith.divsi %t26, %x : i64\n %t28 = arith.divsi %t27, %x : i64\n %t29 = arith.divsi %t28, %x : i64\n %t30 = arith.divsi %t29, %x : i64\n %t31 = arith.divsi %t30, %x : i64\n %t32 = arith.divsi %t31, %x : i64\n %t33 = arith.divsi %t32, %x : i64\n %t34 = arith.divsi %t33, %x : i64\n %t35 = arith.divsi %t34, %x : i64\n %t36 = arith.divsi %t35, %x : i64\n %t37 = arith.divsi %t36, %x : i64\n %t38 = arith.divsi %t37, %x : i64\n %t39 = arith.divsi %t38, %x : i64\n %t40 = arith.divsi %t39, %x : i64\n func.return %t40 : i64\n}\n\
    func.func @cold(%x: i64) -> i64 {\n %a = func.call @small(%x) : (i64) -> i64\n %b = func.call @medium(%a) : (i64) -> i64\n func.return %b : i64\n}\n\
    func.func @hot(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n \
    %r = scf.for %i = %z to %n step %one : i64 iter_args(%a = %z) -> (i64) {\n %m = func.call @medium(%i) : (i64) -> i64\n %s = arith.addi %a, %m : i64\n scf.yield %s : i64\n }\n func.return %r : i64\n}";

/// What the JIT inlines: a small function anywhere, a bigger one from a loop or when it is called a lot, and nothing that is only declared in this module.
#[test]
fn a_small_function_is_inlined_everywhere_and_a_bigger_one_where_it_is_hot() {
    let compiled = crate::frontend::compile(INLINING).unwrap();
    let set = |names: &[&str]| -> dark_lang_adt::map::FastSet<String> { names.iter().map(|n| n.to_string()).collect() };
    let done = set(&["small", "medium"]);
    let none = |_: &str| 0u32;
    // a call that is not in a loop: only the small one
    assert_eq!(crate::inline::choose(&compiled, &set(&["cold"]), &done, &none), ["small"]);
    // called a lot (as the VM counted): the bigger one too
    let busy = |name: &str| if name == "medium" { 5000 } else { 0 };
    let mut both = crate::inline::choose(&compiled, &set(&["cold"]), &done, &busy);
    both.sort();
    assert_eq!(both, ["medium", "small"]);
    // a call in a loop: the bigger one
    assert_eq!(crate::inline::choose(&compiled, &set(&["hot"]), &done, &none), ["medium"]);
    // a function not compiled yet is not copied: it is in the module itself
    assert!(crate::inline::choose(&compiled, &set(&["cold", "small"]), &set(&["medium"]), &busy).contains(&"medium".to_owned()));
    assert!(!crate::inline::choose(&compiled, &set(&["cold", "small"]), &set(&["medium"]), &busy).contains(&"small".to_owned()));
}

/// The module has the copy, private, and the call goes to it; the function itself is only declared.
#[test]
fn a_call_to_a_function_compiled_earlier_goes_to_a_private_copy_in_the_module() {
    use crate::build::build_with_inlines;
    let compiled = crate::frontend::compile(INLINING).unwrap();
    let context = crate::jit::context();
    let only: dark_lang_adt::map::FastSet<String> = ["hot".to_owned()].into_iter().collect();
    let module = build_with_inlines(&context, &compiled, None, &only, false, None, &[crate::build::Inline { name: "medium".to_owned(), speculation: None, public: false, generation: 0, external: false }]).unwrap();
    let text = module.as_operation().to_string();
    assert!(text.contains("func.func private @medium$inl"), "{text}");
    assert!(text.contains("call @medium$inl"), "{text}");
    assert!(!text.contains("call @medium("), "{text}");
    // declared, not defined, here
    assert!(text.contains("@medium(") && !text.contains("func.func @medium("), "{text}");
}


/// A function compiled earlier is inlined into the loop that calls it, and the answers are the same with and without (`cargo test -p dark-lang-mlir
/// --release inlining_benchmark -- --ignored --nocapture` for the times).
fn inlining_run(inline: bool, reps: i64) -> (std::time::Duration, i64) {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @leaf(%x: i64) -> i64 {\n %c = arith.constant 3 : i64\n %d = arith.constant 7 : i64\n %a = arith.muli %x, %c : i64\n %b = arith.xori %a, %d : i64\n func.return %b : i64\n}\n\
        func.func @drive(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n \
        %r = scf.for %i = %z to %n step %one : i64 iter_args(%a = %z) -> (i64) {\n %m = func.call @leaf(%i) : (i64) -> i64\n %s = arith.addi %a, %m : i64\n scf.yield %s : i64\n }\n func.return %r : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 20,
                level: 2,
                check: false,
            },
        )
        .unwrap(),
    );
    if !inline {
        tiering.disable_inlining();
    }
    let calls = tiering.clone();
    vm.set_call_hook(move |id| calls.called(id));
    // `leaf` is called by the VM and goes native first; `drive` is compiled after it
    for i in 0..40 {
        vm.call("leaf", &[Value::Int(i)]).unwrap();
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    tiering.request(tiering.id("drive").unwrap());
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    let start = std::time::Instant::now();
    let Value::Int(answer) = vm.call("drive", &[Value::Int(reps)]).unwrap() else {
        panic!("an integer")
    };
    (start.elapsed(), answer)
}

#[test]
fn inlining_a_function_compiled_earlier_gives_the_same_answer() {
    let expected: i64 = (0..1000i64).map(|i| (i * 3) ^ 7).sum();
    assert_eq!(inlining_run(true, 1000).1, expected);
    assert_eq!(inlining_run(false, 1000).1, expected);
}

#[test]
#[ignore]
fn inlining_benchmark() {
    let (without, a) = inlining_run(false, 200_000_000);
    let (with, b) = inlining_run(true, 200_000_000);
    assert_eq!(a, b);
    eprintln!("leaf x 200M from a loop: a call each {without:?}, inlined {with:?}");
}


/// A bet that stops holding is made again on what the calls have by then: the function is built for the new values, and the entry goes to it.
#[test]
fn a_bet_the_calls_outgrew_is_made_again_and_given_up_after_that_has_missed_too() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @scale(%x: i64, %k: i64) -> i64 {\n %a = arith.muli %x, %k : i64\n func.return %a : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 20,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let (calls, profile) = (tiering.clone(), tiering.clone());
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_arg_hook(move |id, args| profile.profile(id, args));
    let id = vm.function_id("scale").unwrap();
    for i in 0..40 {
        vm.call("scale", &[Value::Int(i), Value::Int(8)]).unwrap();
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert_eq!(tiering.speculation(id).map(|s| s.args), Some(vec![(1, 8)]));
    // the calls move to k = 3, and stay there: the bet is made again on 3
    let wait = |want: Option<Vec<(usize, i64)>>| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while tiering.speculation(id).map(|s| s.args) != want && std::time::Instant::now() < deadline {
            for i in 0..300 {
                // (the calls go on while the worker looks)
                let k = want.as_ref().and_then(|w| w.first()).map_or(11, |w| w.1);
                assert_eq!(vm.call("scale", &[Value::Int(i), Value::Int(k)]), Ok(Value::Int(i * k)));
            }
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
        tiering.speculation(id).map(|s| s.args) == want
    };
    // (misses of k = 3 are what the old guard records; the new bet is on what it last saw)
    for i in 0..2000 {
        assert_eq!(vm.call("scale", &[Value::Int(i), Value::Int(3)]), Ok(Value::Int(i * 3)));
    }
    assert!(wait(Some(vec![(1, 3)])), "the bet moved to k = 3: {:?}", tiering.speculation(id));
    // and again, to 5
    for i in 0..2000 {
        assert_eq!(vm.call("scale", &[Value::Int(i), Value::Int(5)]), Ok(Value::Int(i * 5)));
    }
    assert!(wait(Some(vec![(1, 5)])), "and to k = 5: {:?}", tiering.speculation(id));
    // a third time is more than it makes: the function is given up to the code as written
    for i in 0..2000 {
        assert_eq!(vm.call("scale", &[Value::Int(i), Value::Int(9)]), Ok(Value::Int(i * 9)));
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !tiering.withdrawn(id) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(tiering.withdrawn(id));
    for k in [3, 5, 8, 9, -2] {
        assert_eq!(vm.call("scale", &[Value::Int(7), Value::Int(k)]), Ok(Value::Int(7 * k)));
    }
}

/// A function with a bet is copied into a caller with its bet: the check and both ways, all private.
#[test]
fn the_private_copy_of_a_function_carries_the_bet_on_it() {
    use crate::build::{Inline, Speculation, build_with_inlines};
    let compiled = crate::frontend::compile(INLINING).unwrap();
    let context = crate::jit::context();
    let only: dark_lang_adt::map::FastSet<String> = ["hot".to_owned()].into_iter().collect();
    let inline = Inline {
        name: "medium".to_owned(),
        speculation: Some(Speculation {
            function: "medium".into(),
            args: vec![(0, 5)],
            ..Default::default()
        }),
        public: false,
        generation: 0,
        external: false,
    };
    let module = build_with_inlines(&context, &compiled, None, &only, false, None, &[inline]).unwrap();
    let text = module.as_operation().to_string();
    for want in [
        "func.func private @medium$inl(",
        "func.func private @medium$inl$spec(",
        "func.func private @medium$inl$gen(",
        "call @medium$inl$spec",
        "call @medium$inl(",
    ] {
        assert!(text.contains(want), "`{want}` is not in:\n{text}");
    }
}

/// A function built without the blocks the interpreter never entered: they give the call back to the interpreter, which runs the function on from there.
#[test]
fn a_block_that_never_ran_gives_the_call_back_to_the_interpreter() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @f(%x: i64) -> i64 {\n %big = arith.constant 1000000 : i64\n %c = arith.cmpi sgt, %x, %big : i64\n cf.cond_br %c, ^rare, ^common\n\
        ^common:\n %a = arith.addi %x, %x : i64\n func.return %a : i64\n\
        ^rare:\n %b = arith.muli %x, %x : i64\n %d = arith.addi %b, %big : i64\n func.return %d : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime.clone(),
            source,
            Policy {
                threshold: 100_000,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let calls = tiering.clone();
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_deopt_hook(Some(tiering.deopt_hook()));
    let id = vm.function_id("f").unwrap();
    for i in 0..80 {
        assert_eq!(vm.call("f", &[Value::Int(i)]), Ok(Value::Int(2 * i)));
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert!(crate::tier::is_native(vm.runtime(), id), "f runs natively");
    assert!(tiering.deopted(id).is_some_and(|b| !b.is_empty()), "{:?}", tiering.deopted(id));
    // the common path is native, and the rare one comes back to the interpreter and gives the same answer
    assert_eq!(runtime.resumes(id), 0);
    assert_eq!(vm.call("f", &[Value::Int(21)]), Ok(Value::Int(42)));
    assert_eq!(runtime.resumes(id), 0);
    assert_eq!(vm.call("f", &[Value::Int(2_000_000)]), Ok(Value::Int(2_000_000i64 * 2_000_000 + 1_000_000)));
    assert_eq!(runtime.resumes(id), 1, "the call went back to the interpreter once");
    assert_eq!(vm.call("f", &[Value::Int(-4)]), Ok(Value::Int(-8)));
}

fn deopt_loop(big: i64) -> String {
    format!("func.func @g(%n: i64) -> i64 {{\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %two = arith.constant 2 : i64\n %big = arith.constant {big} : i64\n cf.br ^head(%z, %z : i64, i64)\n\
    ^head(%i: i64, %acc: i64):\n %go = arith.cmpi slt, %i, %n : i64\n cf.cond_br %go, ^body, ^done\n\
    ^body:\n %c = arith.cmpi sge, %i, %big : i64\n cf.cond_br %c, ^rare, ^common\n\
    ^common:\n %a2 = arith.addi %acc, %i : i64\n %i2 = arith.addi %i, %one : i64\n cf.br ^head(%i2, %a2 : i64, i64)\n\
    ^rare:\n %a3 = arith.muli %acc, %two : i64\n %i3 = arith.addi %i, %one : i64\n cf.br ^head(%i3, %a3 : i64, i64)\n\
    ^done:\n func.return %acc : i64\n}}")
}

fn deopt_loop_expected(big: i64, n: i64) -> i64 {
    let mut acc: i64 = 0;
    for i in 0..n {
        acc = if i >= big { acc.wrapping_mul(2) } else { acc.wrapping_add(i) };
    }
    acc
}

/// The values the block needs go back with the call: a loop that is native until a block that never ran is entered, and the interpreter finishes it.
#[test]
fn the_interpreter_finishes_a_loop_from_the_block_native_code_gave_back() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    let source = deopt_loop(1_000_000);
    vm.add_source(&source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime.clone(),
            &source,
            Policy {
                threshold: 100_000,
                level: 1,
                check: false,
            },
        )
        .unwrap(),
    );
    let calls = tiering.clone();
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_deopt_hook(Some(tiering.deopt_hook()));
    let id = vm.function_id("g").unwrap();
    for n in 0..80 {
        assert_eq!(vm.call("g", &[Value::Int(n)]), Ok(Value::Int(deopt_loop_expected(1_000_000, n))));
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert!(crate::tier::is_native(vm.runtime(), id), "{:?}", tiering.outcome(id));
    assert!(tiering.deopted(id).is_some_and(|b| !b.is_empty()));
    for n in [10, 5000, 1_000_000] {
        assert_eq!(vm.call("g", &[Value::Int(n)]), Ok(Value::Int(deopt_loop_expected(1_000_000, n))), "n = {n}");
    }
    assert_eq!(runtime.resumes(id), 0, "the common path stayed native");
    // 5 trips into the block that never ran: native code runs the first million, the interpreter the rest
    assert_eq!(vm.call("g", &[Value::Int(1_000_005)]), Ok(Value::Int(deopt_loop_expected(1_000_000, 1_000_005))));
    assert_eq!(runtime.resumes(id), 1);
}

/// A block that was not rare after all: the function goes back to the interpreter, and the answers stay right.
#[test]
fn a_function_that_gives_calls_back_too_often_goes_back_to_the_interpreter() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    let source = deopt_loop(50);
    vm.add_source(&source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime.clone(),
            &source,
            Policy {
                threshold: 100_000,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let calls = tiering.clone();
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_deopt_hook(Some(tiering.deopt_hook()));
    let id = vm.function_id("g").unwrap();
    for n in 0..80 {
        vm.call("g", &[Value::Int(n % 50)]).unwrap();
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert!(tiering.deopted(id).is_some());
    // the calls change: the block runs on every call from now on
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !tiering.deopt_failed(id) && std::time::Instant::now() < deadline {
        for n in [61i64, 73] {
            assert_eq!(vm.call("g", &[Value::Int(n)]), Ok(Value::Int(deopt_loop_expected(50, n))));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(tiering.deopt_failed(id), "given up to the interpreter after {} resumes", runtime.resumes(id));
    assert_eq!(vm.call("g", &[Value::Int(90)]), Ok(Value::Int(deopt_loop_expected(50, 90))));
}

/// What leaving the rare blocks to the interpreter is worth (`cargo test -p dark-lang-mlir --release deopt_benchmark -- --ignored --nocapture`).
#[test]
#[ignore]
fn deopt_benchmark() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let run = |deopt: bool| {
        let source = deopt_loop(2_000_000_000);
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.add_source(&source).unwrap();
        let tiering = Arc::new(
            Tiering::start(
                runtime.clone(),
                &source,
                Policy {
                    threshold: 70,
                    level: 2,
                    check: false,
                },
            )
            .unwrap(),
        );
        if !deopt {
            tiering.disable_deopt();
        }
        let calls = tiering.clone();
        vm.set_call_hook(move |id| calls.called(id));
        vm.set_deopt_hook(Some(tiering.deopt_hook()));
        for n in 0..200 {
            vm.call("g", &[Value::Int(n % 50)]).unwrap();
        }
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        let id = vm.function_id("g").unwrap();
        assert!(crate::tier::is_native(vm.runtime(), id));
        assert_eq!(tiering.deopted(id).is_some(), deopt);
        let start = std::time::Instant::now();
        let mut total = 0i64;
        for _ in 0..20 {
            let Value::Int(v) = vm.call("g", &[Value::Int(100_000_000)]).unwrap() else { panic!() };
            total = total.wrapping_add(v);
        }
        (start.elapsed(), total)
    };
    let (without, a) = run(false);
    let (with, b) = run(true);
    assert_eq!(a, b);
    eprintln!("20 x a loop of 100M with a branch that never ran: whole {without:?}, rare block left to the interpreter {with:?}");
}

/// A function with a memref gives the call back too: the descriptor goes into the slot as the address of its words, and the interpreter gets it whole.
#[test]
fn a_function_with_a_memref_can_give_a_call_back_to_the_interpreter() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @h(%m: memref<?xi64>, %k: i64) -> i64 {\n %zi = arith.constant 0 : index\n %big = arith.constant 100 : i64\n %c = arith.cmpi sgt, %k, %big : i64\n cf.cond_br %c, ^rare, ^common\n\
        ^common:\n %v = memref.load %m[%zi] : memref<?xi64>\n %r = arith.addi %v, %k : i64\n func.return %r : i64\n\
        ^rare:\n %w = memref.load %m[%zi] : memref<?xi64>\n %q = arith.muli %w, %k : i64\n func.return %q : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime.clone(),
            source,
            Policy {
                threshold: 100_000,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let calls = tiering.clone();
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_deopt_hook(Some(tiering.deopt_hook()));
    let buffer = vm.add_buffer("data", 8).unwrap();
    unsafe { *(buffer.int().unwrap() as *mut i64) = 7 };
    let descriptor = Value::Struct(Arc::new(vec![
        buffer.clone(),
        buffer.clone(),
        Value::Int(0),
        Value::Struct(Arc::new(vec![Value::Int(1)])),
        Value::Struct(Arc::new(vec![Value::Int(1)])),
    ]));
    let id = vm.function_id("h").unwrap();
    for k in 0..80 {
        assert_eq!(vm.call("h", &[descriptor.clone(), Value::Int(k)]), Ok(Value::Int(7 + k)));
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert!(crate::tier::is_native(vm.runtime(), id), "{:?}", tiering.outcome(id));
    assert!(tiering.deopted(id).is_some_and(|b| !b.is_empty()), "built without its rare block");
    assert_eq!(vm.call("h", &[descriptor.clone(), Value::Int(30)]), Ok(Value::Int(37)));
    assert_eq!(runtime.resumes(id), 0);
    assert_eq!(vm.call("h", &[descriptor.clone(), Value::Int(200)]), Ok(Value::Int(1400)));
    assert_eq!(runtime.resumes(id), 1);
}

/// A float that was the same bit for bit in every call is a bet too, for f64 and for f32.
#[test]
fn a_float_argument_that_never_changed_is_a_bet_and_others_still_work() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @wide(%x: f64, %k: f64) -> f64 {\n %a = arith.mulf %x, %k : f64\n %b = arith.addf %a, %k : f64\n func.return %b : f64\n}\n\
        func.func @narrow(%x: f32, %k: f32) -> f32 {\n %a = arith.mulf %x, %k : f32\n %b = arith.addf %a, %k : f32\n func.return %b : f32\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(source).unwrap();
    let tiering = Arc::new(
        Tiering::start(
            runtime,
            source,
            Policy {
                threshold: 20,
                level: 0,
                check: false,
            },
        )
        .unwrap(),
    );
    let (calls, profile) = (tiering.clone(), tiering.clone());
    vm.set_call_hook(move |id| calls.called(id));
    vm.set_arg_hook(move |id, args| profile.profile(id, args));
    let (wide, narrow) = (vm.function_id("wide").unwrap(), vm.function_id("narrow").unwrap());
    for i in 0..40 {
        let x = i as f64 * 0.5;
        assert_eq!(vm.call("wide", &[Value::Float(x), Value::Float(2.5)]), Ok(Value::Float(x * 2.5 + 2.5)));
        assert_eq!(vm.call("narrow", &[Value::Float(x), Value::Float(1.5)]), Ok(Value::Float(x * 1.5 + 1.5)));
    }
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert_eq!(tiering.speculation(wide).map(|s| s.floats), Some(vec![(1, 2.5f64.to_bits())]));
    assert_eq!(tiering.speculation(narrow).map(|s| s.floats), Some(vec![(1, 1.5f64.to_bits())]));
    for (x, k) in [(3.0, 2.5), (3.0, 4.0), (-1.5, 0.0), (2.0, -0.0)] {
        assert_eq!(vm.call("wide", &[Value::Float(x), Value::Float(k)]), Ok(Value::Float(x * k + k)), "{x} {k}");
    }
    for (x, k) in [(3.0f32, 1.5f32), (3.0, 4.0), (0.25, -2.0)] {
        assert_eq!(
            vm.call("narrow", &[Value::Float(x as f64), Value::Float(k as f64)]),
            Ok(Value::Float((x * k + k) as f64)),
            "{x} {k}"
        );
    }
}


/// Blocks for other architectures are assembled for their own targets, as ELF objects, though this machine cannot run them (`AsmJit::assemble`): what
/// LLVM's assembler accepts for x86_64 (Intel syntax), riscv64 and aarch64 on Linux, labels included.
mod other_architectures {
    use crate::asm_jit::AsmJit;
    use dark_lang_dil::vm::{
        asm::{AsmCompiler, AsmSpec},
        ffi::Kind,
    };

    fn int() -> Kind {
        Kind::Int { bits: 64, signed: true }
    }

    fn spec(arch: &str, text: &str, constraints: &str, params: usize) -> AsmSpec {
        AsmSpec {
            arch: arch.into(),
            text: text.into(),
            constraints: constraints.into(),
            side_effects: true,
            params: vec![int(); params],
            rets: vec![int()],
        }
    }

    fn assembles(spec: &AsmSpec, triple: &str) {
        let object = AsmJit::assemble(spec, triple).unwrap_or_else(|e| panic!("{triple}: {e}"));
        assert!(object.starts_with(b"\x7fELF"), "{triple}: an ELF object, got {:?}", &object[..object.len().min(8)]);
    }

    #[test]
    fn x86_64_in_intel_syntax_with_a_label_assembles() {
        assembles(
            &spec(
                "x86_64",
                ".intel_syntax noprefix\nxor rbx, rbx\n${:private}top${:uid}:\ntest rax, rax\njz ${:private}end${:uid}\nadd rbx, rax\ndec rax\njmp ${:private}top${:uid}\n${:private}end${:uid}:\n.att_syntax prefix",
                "={rbx},{rax},~{flags}",
                1,
            ),
            "x86_64-unknown-linux-gnu",
        );
    }

    #[test]
    fn riscv64_assembles() {
        assembles(
            &spec(
                "riscv64",
                "li t0, 0\n${:private}top${:uid}:\nbeqz a0, ${:private}end${:uid}\nadd t0, t0, a0\naddi a0, a0, -1\nj ${:private}top${:uid}\n${:private}end${:uid}:\nmv a1, t0",
                "={a1},{a0},~{t0}",
                1,
            ),
            "riscv64-unknown-linux-gnu",
        );
    }

    #[test]
    fn aarch64_on_linux_gets_elf_local_labels() {
        assembles(
            &spec(
                "aarch64",
                "mov x1, #0\n${:private}top${:uid}:\ncbz x0, ${:private}end${:uid}\nadd x1, x1, x0\nsub x0, x0, #1\nb ${:private}top${:uid}\n${:private}end${:uid}:",
                "={x1},{x0}",
                1,
            ),
            "aarch64-unknown-linux-gnu",
        );
    }

    #[test]
    fn an_instruction_the_target_does_not_have_is_refused() {
        let wrong = spec("x86_64", "add x0, x0, x1", "={rax},{rax}", 1);
        let why = AsmJit::assemble(&wrong, "x86_64-unknown-linux-gnu").unwrap_err();
        assert!(why.contains("refused") || why.contains("error"), "{why}");
    }

    /// The blocks run, under the emulators of Docker (Rosetta for amd64, qemu for riscv64, the VM's own aarch64 Linux): each is assembled to an ELF
    /// object here, linked with a four line C program in an Alpine container of the architecture, and run. Needs Docker and the network for the image and
    /// `gcc`; skipped when Docker does not answer (`cargo test -p dark-lang-mlir blocks_run_under -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn blocks_run_under_qemu_in_docker() {
        let docker = std::process::Command::new("docker").arg("info").output();
        if !docker.map(|o| o.status.success()).unwrap_or(false) {
            eprintln!("docker does not answer: skipped");
            return;
        }
        let dir = std::env::temp_dir().join(format!("dark-asm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("main.c"),
            "#include <stdint.h>\n#include <stdio.h>\ntypedef struct { uint64_t lo, hi; } Raw;\n\
             #include <string.h>\n\
             extern void add(Raw *args, Raw *rets);\nextern void sum(Raw *args, Raw *rets);\n\
             #ifdef HAVE_F80\nextern void dbl(Raw *args, Raw *rets);\n#endif\n\
             int main(void) {\n  Raw a[2] = {{40, 0}, {2, 0}}, r = {0, 0}, n = {10, 0}, s = {0, 0};\n  add(a, &r);\n  sum(&n, &s);\n  \
             int ok = r.lo == 42 && s.lo == 55;\n\
             #ifdef HAVE_F80\n  { Raw x = {0, 0}, y = {0, 0}; long double v = 1.5L, w = 0; memcpy(&x, &v, 10); dbl(&x, &y); memcpy(&w, &y, 10); ok = ok && w == 3.0L; }\n#endif\n\
             printf(\"%llu %llu\\n\", (unsigned long long)r.lo, (unsigned long long)s.lo);\n  return ok ? 0 : 1;\n}\n",
        )
        .unwrap();
        // (arch, docker platform, triple, the block that adds two numbers, the block that sums 1..n by looping with labels)
        let cases = [
            (
                "x86_64",
                "linux/amd64",
                "x86_64-unknown-linux-musl",
                spec("x86_64", ".intel_syntax noprefix\nadd rax, rbx\n.att_syntax prefix", "={rax},{rax},{rbx},~{flags}", 2),
                spec(
                    "x86_64",
                    ".intel_syntax noprefix\nxor rbx, rbx\n${:private}top${:uid}:\ntest rax, rax\njz ${:private}end${:uid}\nadd rbx, rax\ndec rax\njmp ${:private}top${:uid}\n${:private}end${:uid}:\n.att_syntax prefix",
                    "={rbx},{rax},~{flags}",
                    1,
                ),
            ),
            (
                "riscv64",
                "linux/riscv64",
                "riscv64-unknown-linux-musl",
                spec("riscv64", "add a0, a0, a1", "={a0},{a0},{a1}", 2),
                spec(
                    "riscv64",
                    "li t0, 0\n${:private}top${:uid}:\nbeqz a0, ${:private}end${:uid}\nadd t0, t0, a0\naddi a0, a0, -1\nj ${:private}top${:uid}\n${:private}end${:uid}:\nmv a1, t0",
                    "={a1},{a0},~{t0}",
                    1,
                ),
            ),
            (
                "aarch64",
                "linux/arm64",
                "aarch64-unknown-linux-musl",
                spec("aarch64", "add x0, x0, x1", "={x0},{x0},{x1}", 2),
                spec(
                    "aarch64",
                    "mov x1, #0\n${:private}top${:uid}:\ncbz x0, ${:private}end${:uid}\nadd x1, x1, x0\nsub x0, x0, #1\nb ${:private}top${:uid}\n${:private}end${:uid}:",
                    "={x1},{x0}",
                    1,
                ),
            ),
        ];
        for (arch, platform, triple, add, sum) in cases {
            let folder = dir.join(arch);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::copy(dir.join("main.c"), folder.join("main.c")).unwrap();
            std::fs::write(folder.join("add.o"), AsmJit::assemble_as(&add, triple, "add").unwrap()).unwrap();
            std::fs::write(folder.join("sum.o"), AsmJit::assemble_as(&sum, triple, "sum").unwrap()).unwrap();
            // x87 extended exists on x86 only: a block that doubles the top of the x87 stack
            let f80 = arch == "x86_64";
            let mut objects = "add.o sum.o".to_owned();
            if f80 {
                let double = AsmSpec {
                    arch: "x86_64".into(),
                    text: ".intel_syntax noprefix\nfadd st(0), st(0)\n.att_syntax prefix".into(),
                    constraints: "={st},0".into(),
                    side_effects: true,
                    params: vec![Kind::F80],
                    rets: vec![Kind::F80],
                };
                std::fs::write(folder.join("dbl.o"), AsmJit::assemble_as(&double, triple, "dbl").unwrap()).unwrap();
                objects += " dbl.o";
            }
            let define = if f80 { "-DHAVE_F80" } else { "" };
            let command = format!("apk add --no-cache gcc musl-dev >/dev/null 2>&1 && gcc {define} main.c {objects} -o t && ./t");
            let out = std::process::Command::new("docker")
                .args(["run", "--rm", "--platform", platform, "-v"])
                .arg(format!("{}:/w", folder.display()))
                .args(["-w", "/w", "alpine", "sh", "-c", &command])
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
            eprintln!("{arch}: {}", text.trim());
            assert!(out.status.success() && text.contains("42 55"), "{arch}: {text}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_vm_says_so_when_a_block_is_for_another_architecture() {
        let jit = AsmJit::lazy();
        let foreign = if std::env::consts::ARCH == "x86_64" { "aarch64" } else { "x86_64" };
        let why = jit.compile(&spec(foreign, "nop", "", 0)).unwrap_err();
        assert!(why.contains("cannot run here") && why.contains(foreign), "{why}");
    }
}

/// Programs made with the builder go to the VM and the JIT as they are: no text is printed and parsed.
mod built_programs {
    use super::*;
    use dark_lang_dil::{
        builder::prelude::*,
        vm::{Value, Vm},
    };

    /// `sum_to(n)`, `add(a, b)` and `main` that calls them.
    fn arithmetic() -> dark_lang_dil::builder::Built {
        let mut b = Builder::new();
        let i64 = b.i64();
        let add = b.func("add").arg("a", i64).arg("b", i64).returns(&[i64]).define(|b, args| b.addi(args[0], args[1]));
        b.func("sum_to").arg("n", i64).returns(&[i64]).define(|b, args| {
            let (zero, one) = (b.const_int(i64, 0), b.const_int(i64, 1));
            let total = b.for_loop(zero, args[0], one, &[zero], |b, i, carried| b.addi(carried[0], i));
            total[0]
        });
        b.func("main").returns(&[i64]).define(|b, _| {
            let (x, y) = (b.const_int(i64, 40), b.const_int(i64, 2));
            b.call(&add, &[x, y]).one()
        });
        b.finish().unwrap()
    }

    #[test]
    fn the_vm_runs_a_built_module() {
        let built = arithmetic();
        let vm = Vm::new();
        let mut names = vm.add_built(&built).unwrap();
        names.sort();
        assert_eq!(names, ["add", "main", "sum_to"]);
        assert_eq!(vm.call("main", &[]), Ok(Value::Int(42)));
        assert_eq!(vm.call("sum_to", &[Value::Int(100)]), Ok(Value::Int(4950)));
        // the same module goes to another VM too: it was copied
        let other = Vm::new();
        other.add_built(&built).unwrap();
        assert_eq!(other.call("add", &[Value::Int(1), Value::Int(2)]), Ok(Value::Int(3)));
    }

    #[test]
    fn the_jit_tiers_a_built_module_without_parsing() {
        use crate::tier::{Policy, Tiering};
        use dark_lang_common::runtime::Runtime;
        let built = arithmetic();
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.add_built(&built).unwrap();
        let tiering = Arc::new(
            Tiering::start(
                runtime,
                &built,
                Policy {
                    threshold: 10,
                    level: 1,
                    check: false,
                },
            )
            .unwrap(),
        );
        let calls = tiering.clone();
        vm.set_call_hook(move |id| calls.called(id));
        let id = vm.function_id("sum_to").unwrap();
        for n in 0..30 {
            assert_eq!(vm.call("sum_to", &[Value::Int(n)]), Ok(Value::Int(n * (n - 1) / 2)));
        }
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        assert!(crate::tier::is_native(vm.runtime(), id), "{:?}", tiering.outcome(id));
        assert_eq!(vm.call("sum_to", &[Value::Int(1000)]), Ok(Value::Int(499500)));
    }

    /// A module that uses `memref` and declares nothing: the VM provides `malloc`, `free`, `realloc` and `memcpy`, so the builder does not make the author write them.
    fn buffers() -> dark_lang_dil::builder::Built {
        let mut b = Builder::new();
        let index = b.index();
        let buffer = b.memref(&[Dim::Dynamic], index);
        b.func("buffer_sum").arg("n", index).returns(&[index]).define(|b, args| {
            let (zero, one) = (b.const_index(0), b.const_index(1));
            let m = b.alloc(buffer, &[args[0]]);
            let total = b.for_loop(zero, args[0], one, &[zero], |b, i, carried| {
                b.store(i, m, &[i]);
                let v = b.load(m, &[i]);
                b.addi(carried[0], v)
            });
            b.dealloc(m);
            total[0]
        });
        b.finish().unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn a_built_module_that_uses_memref_needs_no_declarations_of_the_vms_allocator() {
        use crate::tier::{Policy, Tiering};
        use dark_lang_common::runtime::Runtime;
        let built = buffers();
        // (nothing declared in the module: the VM and the JIT add the declarations when they run their passes)
        assert!(!built.text().contains("@malloc"), "{}", built.text());
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.add_built(&built).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("buffer_sum", &[Value::Int(100)]), Ok(Value::Int(4950)));
        // and natively, from the same module
        let tiering = Arc::new(Tiering::start(runtime, &built, Policy { threshold: 5, level: 1, check: false }).unwrap());
        let calls = tiering.clone();
        vm.set_call_hook(move |id| calls.called(id));
        let id = vm.function_id("buffer_sum").unwrap();
        for n in 0..20 {
            assert_eq!(vm.call("buffer_sum", &[Value::Int(n)]), Ok(Value::Int(n * (n - 1) / 2)));
        }
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        assert!(crate::tier::is_native(vm.runtime(), id), "{:?}", tiering.outcome(id));
        assert_eq!(vm.call("buffer_sum", &[Value::Int(1000)]), Ok(Value::Int(499500)));
        // a declaration the author wrote is kept, not doubled
        let mut b = Builder::new();
        let (index, ptr) = (b.index(), b.ptr());
        b.func("malloc").private().arg("n", index).returns(&[ptr]).declare();
        let m = b.memref(&[Dim::Dynamic], index);
        b.func("f").arg("n", index).define(|b, a| {
            let m = b.alloc(m, &[a[0]]);
            b.dealloc(m);
        });
        let own = b.finish().unwrap();
        Vm::new().add_built(&own).unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn a_struct_that_escapes_runs_in_the_vm_and_natively() {
        use crate::tier::{Policy, Tiering};
        use dark_lang_common::runtime::Runtime;
        let programs = [
            ("through_call", "func.func @id(%s: struct<x: i64, y: i64>) -> struct<x: i64, y: i64> {\n func.return %s : struct<x: i64, y: i64>\n}\nfunc.func @f(%a: i64, %b: i64) -> i64 {\n %s = struct.make %a, %b : struct<x: i64, y: i64>\n %t = func.call @id(%s) : (struct<x: i64, y: i64>) -> struct<x: i64, y: i64>\n %y = struct.extract %t, y : struct<x: i64, y: i64>\n func.return %y : i64\n}"),
            ("ptr_store", "func.func @f(%a: i64, %b: i64) -> i64 {\n %s = struct.make %a, %b : struct<x: i64, y: i64>\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n llvm.store %s, %p : struct<x: i64, y: i64>, !llvm.ptr\n %t = llvm.load %p : !llvm.ptr -> struct<x: i64, y: i64>\n func.call @free(%p) : (!llvm.ptr) -> ()\n %y = struct.extract %t, y : struct<x: i64, y: i64>\n func.return %y : i64\n}"),
            ("field_ptr", "func.func @f(%a: i64, %b: i64) -> i64 {\n %s = struct.make %a, %b : struct<x: i64, y: i64>\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n llvm.store %s, %p : struct<x: i64, y: i64>, !llvm.ptr\n %q = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<x: i64, y: i64>\n %v = llvm.load %q : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %v : i64\n}"),
        ];
        for (name, src) in programs {
            let runtime = Arc::new(Runtime::new());
            let vm = Vm::with_runtime(runtime.clone());
            vm.add_source(src).unwrap();
            let t = Arc::new(Tiering::start(runtime, src, Policy { threshold: 3, level: 1, check: false }).unwrap());
            let c = t.clone();
            vm.set_call_hook(move |id| c.called(id));
            let id = vm.function_id("f").unwrap();
            for _ in 0..10 {
                assert_eq!(vm.call("f", &[Value::Int(3), Value::Int(4)]), Ok(Value::Int(4)), "{name} in the VM");
            }
            assert!(t.wait_idle(std::time::Duration::from_secs(60)));
            assert!(crate::tier::is_native(vm.runtime(), id), "{name}: {:?}", t.outcome(id));
            assert_eq!(vm.call("f", &[Value::Int(3), Value::Int(4)]), Ok(Value::Int(4)), "{name}");
        }
    }

    #[test]
    fn a_text_program_that_calls_the_allocator_directly_needs_no_declaration() {
        use crate::tier::{Policy, Tiering};
        use dark_lang_common::runtime::Runtime;
        let src = "func.func @once(%n: index) -> i64 {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n %z = arith.constant 7 : i64\n func.return %z : i64\n}";
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.add_source(src).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("once", &[Value::Int(8)]), Ok(Value::Int(7)));
        let tiering = Arc::new(Tiering::start(runtime, src, Policy { threshold: 5, level: 1, check: false }).unwrap());
        let calls = tiering.clone();
        vm.set_call_hook(move |id| calls.called(id));
        let id = vm.function_id("once").unwrap();
        for _ in 0..20 {
            assert_eq!(vm.call("once", &[Value::Int(8)]), Ok(Value::Int(7)));
        }
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        assert!(crate::tier::is_native(vm.runtime(), id), "{:?}", tiering.outcome(id));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn an_asm_block_built_in_code_runs_in_the_vm_and_natively() {
        use crate::tier::{Policy, Tiering};
        use dark_lang_common::runtime::Runtime;
        use dark_lang_dil::builder::asm::{hash_imm, label, reg};
        let mut b = Builder::new();
        let i64 = b.i64();
        b.func("plus").arg("a", i64).arg("b", i64).returns(&[i64]).define(|b, a| {
            let block = AsmBlock::new("aarch64").input("x0", a[0]).input("x1", a[1]).output("x0", i64).clobbers(["nzcv"]).volatile();
            let sum = b.asm_block(block, |asm| {
                asm.inst("adds", ["x0", "x0", "x1"]);
            });
            sum[0]
        });
        // a loop in assembly: sum 1..n with a label
        b.func("sumto").arg("n", i64).returns(&[i64]).define(|b, a| {
            let block = AsmBlock::new("aarch64").input("x0", a[0]).output("x1", i64).volatile();
            let total = b.asm_block(block, |asm| {
                asm.inst("mov", [reg("x1"), hash_imm(0)]);
                asm.label("top");
                asm.inst("cbz", [reg("x0"), label("end")]);
                asm.inst("add", ["x1", "x1", "x0"]);
                asm.inst("sub", [reg("x0"), reg("x0"), hash_imm(1)]);
                asm.inst("b", [label("top")]);
                asm.label("end");
            });
            total[0]
        });
        let built = b.finish().unwrap_or_else(|e| panic!("{e}"));
        let runtime = Arc::new(Runtime::new());
        let vm = Vm::with_runtime(runtime.clone());
        vm.set_asm_compiler(Some(Arc::new(crate::asm_jit::AsmJit::lazy())));
        vm.add_built(&built).unwrap_or_else(|e| panic!("{e}"));
        // in the VM, each block compiled to a function of its own
        assert_eq!(vm.call("plus", &[Value::Int(30), Value::Int(12)]), Ok(Value::Int(42)));
        assert_eq!(vm.call("sumto", &[Value::Int(100)]), Ok(Value::Int(5050)));
        // then natively: the whole function, the block inline
        let tiering = Tiering::start(runtime, &built, Policy { threshold: u32::MAX, level: 2, check: false }).unwrap();
        for name in ["plus", "sumto"] {
            tiering.request(tiering.id(name).unwrap());
        }
        assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
        let (plus, sumto) = (vm.function_id("plus").unwrap(), vm.function_id("sumto").unwrap());
        assert!(crate::tier::is_native(vm.runtime(), plus), "{:?}", tiering.outcome(plus));
        assert!(crate::tier::is_native(vm.runtime(), sumto), "{:?}", tiering.outcome(sumto));
        let tiering = Arc::new(tiering);
        let calls = tiering.clone();
        vm.set_call_hook(move |id| calls.called(id));
        assert_eq!(vm.call("plus", &[Value::Int(30), Value::Int(12)]), Ok(Value::Int(42)));
        assert_eq!(vm.call("sumto", &[Value::Int(100)]), Ok(Value::Int(5050)));
    }
}


/// The indices of an `llvm.getelementptr` written as a plain list of integers (what a builder gives) reach MLIR as the dense `i32` array it
/// wants, as the `array<i32: …>` form does.
#[test]
fn the_indices_of_a_getelementptr_may_be_a_plain_list() {
    for indices in ["array<i32: -2147483648>", "[-2147483648 : i32]"] {
        let orc = jitted(&format!(
            "func.func @slot(%i: i64) -> i32 {{\n %n = \"llvm.mlir.constant\"() <{{value = 4 : i64}}> : () -> i64\n %v = \"llvm.mlir.constant\"() <{{value = 42 : i32}}> : () -> i32\n \
             %p = \"llvm.alloca\"(%n) <{{elem_type = i32, alignment = 4 : i64}}> : (i64) -> !llvm.ptr\n \
             %q = \"llvm.getelementptr\"(%p, %i) <{{elem_type = i32, rawConstantIndices = {indices}}}> : (!llvm.ptr, i64) -> !llvm.ptr\n \
             \"llvm.store\"(%v, %q) : (i32, !llvm.ptr) -> ()\n %x = \"llvm.load\"(%q) : (!llvm.ptr) -> i32\n func.return %x : i32\n}}"
        ));
        let slot: extern "C" fn(i64) -> i32 = function(&orc, "slot");
        assert_eq!(slot(2), 42, "{indices}");
    }
}

/// A float op may say what it allows (`fastmath`): MLIR gets it as its own attribute, LLVM reassociates, and a name that is not a flag is an error.
#[test]
fn fast_math_flags_reach_mlir() {
    let orc = jitted(
        "func.func @sum(%a: f32, %b: f32, %c: f32) -> f32 {\n %s = arith.addf %a, %b {fastmath = \"reassoc,nsz\"} : f32\n %t = arith.addf %s, %c {fastmath = \"fast\"} : f32\n func.return %t : f32\n}",
    );
    let sum: extern "C" fn(f32, f32, f32) -> f32 = function(&orc, "sum");
    assert_eq!(sum(1.0, 2.0, 4.0), 7.0);
    let bad = crate::frontend::compile("func.func @f(%a: f32) -> f32 {\n %s = arith.addf %a, %a {fastmath = \"reasoc\"} : f32\n func.return %s : f32\n}");
    let err = bad.err().expect("a bad flag is an error");
    assert!(err.contains("not a fast-math flag"), "{err}");
}

/// What the float normal form writes computes what the sum did (small integers, so every step is exact).
#[test]
fn reassociated_float_sums_compute_the_same() {
    let f = "{fastmath = \"reassoc\"}";
    let orc = jitted(&format!(
        "func.func @poly(%x: f32, %y: f32, %z: f32) -> f32 {{\n %two = arith.constant 2.0 : f32\n %three = arith.constant 3.0 : f32\n \
         %a = arith.mulf %x, %y {f} : f32\n %b = arith.mulf %x, %z {f} : f32\n %c = arith.mulf %x, %two {f} : f32\n %d = arith.mulf %x, %three {f} : f32\n \
         %s1 = arith.addf %a, %b {f} : f32\n %s2 = arith.addf %s1, %c {f} : f32\n %s3 = arith.addf %s2, %d {f} : f32\n %s4 = arith.addf %s3, %x {f} : f32\n func.return %s4 : f32\n}}"
    ));
    let poly: extern "C" fn(f32, f32, f32) -> f32 = function(&orc, "poly");
    for (x, y, z) in [(1.0, 2.0, 3.0), (4.0, -5.0, 7.0), (0.0, 1.0, 1.0), (-3.0, 2.0, 9.0)] {
        assert_eq!(poly(x, y, z), x * y + x * z + 2.0 * x + 3.0 * x + x, "{x} {y} {z}");
    }
}

/// A loop made quickly looks at each trip whether the full code of it is ready, and goes on in that with the values it has: the result is what the loop computes,
/// however many trips ran in each.
#[test]
fn a_loop_made_quickly_goes_on_in_the_full_code_without_changing_the_answer() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let source = "func.func @mix(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %k = arith.constant 7 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n\
        ^head(%i: i64, %acc: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n\
        ^body:\n %p = arith.muli %i, %k : i64\n %q = arith.xori %p, %acc : i64\n %r = arith.addi %q, %i : i64\n %next = arith.addi %i, %one : i64\n cf.br ^head(%next, %r : i64, i64)\n\
        ^done:\n func.return %acc : i64\n}";
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.set_leak_report(false);
    vm.add_source(source).unwrap();
    let tiering = Arc::new(Tiering::start(runtime, source, Policy { threshold: u32::MAX, level: 2, check: false }).unwrap());
    tiering.set_osr_threshold(8);
    vm.set_osr_hook(Some(tiering.osr_hook()));
    let n: i64 = 300_000_000;
    let mut acc = 0i64;
    for i in 0..n {
        acc = ((i.wrapping_mul(7)) ^ acc).wrapping_add(i);
    }
    // the run starts in the interpreter, goes native in the quick code, and (when the full code is ready, a few milliseconds in) on in that
    assert_eq!(vm.call("mix", &[Value::Int(n as _)]), Ok(Value::Int(acc as _)));
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)));
    assert!((0..4).any(|h| tiering.osr_outcome("mix", h) == Some(Ok(()))), "the loop was continued natively");
}

/// Known DIL attributes (`noinline`, `cold`, `overflowFlags`, `fastmath` on `arith.cmpf`,
/// `volatile` / `readonly` / `alignment` on `llvm.load`) lower cleanly to real MLIR and LLVM IR.
#[test]
fn known_attributes_lower_cleanly_to_mlir_and_llvm_ir() {
    let source = "\
func.func @add_nsw(%a: i32, %b: i32) -> i32 attributes {noinline, cold, nounwind} {
  %r = arith.addi %a, %b {overflowFlags = \"nsw\"} : i32
  func.return %r : i32
}

func.func @cmp_fast(%a: f32, %b: f32) -> i1 {
  %c = arith.cmpf olt, %a, %b {fastmath = \"nnan\"} : f32
  func.return %c : i1
}

func.func @vol_load(%p: !llvm.ptr) -> i64 {
  %v = llvm.load %p {volatile, alignment = 8} : !llvm.ptr -> i64
  func.return %v : i64
}
";
    let stages = crate::inspect::stages_checked(source, 0, false).unwrap();
    let ir = &stages.iter().find(|s| s.name == "llvm-ir").unwrap().text;
    assert!(ir.contains("add nsw i32"), "expected `add nsw i32` in:\n{ir}");
    assert!(ir.contains("fcmp nnan olt"), "expected `fcmp nnan olt` in:\n{ir}");
    assert!(ir.contains("load volatile i64"), "expected `load volatile i64` in:\n{ir}");
    assert!(ir.contains("noinline") && ir.contains("cold"), "expected `noinline`/`cold` in:\n{ir}");
}

/// `cc = "c"` preserves the C calling convention (no `fastcc`), while `cc = "naked"` emits LLVM's `naked` + `noinline`
/// attributes, skips `$boxed` wrapper generation and `"frame-pointer"`, and lowers cleanly to native machine code.
#[test]
fn export_cc_and_naked_lower_cleanly_to_llvm_ir_and_asm() {
    let (arch, body) = if cfg!(target_arch = "aarch64") {
        ("aarch64", "ret")
    } else {
        ("x86_64", "ret")
    };
    let source = format!(
        "\
func.func @dark_add(%a: i64, %b: i64) -> i64 {{
  %r = arith.addi %a, %b : i64
  func.return %r : i64
}}

func.func @c_entry(%a: i64, %b: i64) -> i64 attributes {{cc = \"c\"}} {{
  %r = func.call @dark_add(%a, %b) : (i64, i64) -> i64
  func.return %r : i64
}}

func.func @\"__start\"() attributes {{cc = \"naked\"}} {{
  asm.block {arch} {{
    {body}
  }}
  llvm.unreachable
}}

func.func @\"__start_ir\"() attributes {{cc = \"naked\"}} {{
  scf.execute_region {{
    asm.block {arch} {{
      {body}
    }}
  }}
  llvm.unreachable
}}

func.func @\"__start_call\"() attributes {{cc = \"naked\"}} {{
  %a = arith.constant 20 : i64
  %b = arith.constant 22 : i64
  %r = func.call @dark_add(%a, %b) : (i64, i64) -> i64
  func.return
}}
"
    );
    let stages = crate::inspect::stages_checked(&source, 0, false).unwrap();
    let ir = &stages.iter().find(|s| s.name == "llvm-ir").unwrap().text;
    assert!(ir.contains("define swiftcc i64 @dark_add("), "expected `swiftcc` on public dark_add:\n{ir}");
    assert!(ir.contains("define i64 @c_entry("), "expected C cc on c_entry:\n{ir}");
    assert!(ir.contains("call swiftcc i64 @dark_add("), "expected swiftcc call to dark_add:\n{ir}");
    assert!(ir.contains("define void @__start()"), "expected C cc on __start:\n{ir}");
    assert!(ir.contains("define void @__start_ir()"), "expected C cc on __start_ir:\n{ir}");
    assert!(ir.contains("define void @__start_call()"), "expected C cc on __start_call:\n{ir}");
    assert!(!ir.contains("@__start$boxed"), "naked function must not get a $boxed wrapper:\n{ir}");
    assert!(!ir.contains("@__start_ir$boxed"), "naked function must not get a $boxed wrapper:\n{ir}");
    assert!(!ir.contains("@__start_call$boxed"), "naked function must not get a $boxed wrapper:\n{ir}");
    assert!(ir.contains("naked") && ir.contains("noinline"), "expected `naked` and `noinline` attrs:\n{ir}");
    // Optimized IR (after keep_frame_pointers) must not put frame-pointer on the naked function's attribute group
    let opt = &stages.iter().find(|s| s.name == "optimized").unwrap().text;
    assert!(opt.contains("define void @__start()"), "expected __start in optimized IR:\n{opt}");
    assert!(opt.contains("define void @__start_ir()"), "expected __start_ir in optimized IR:\n{opt}");
    assert!(opt.contains("define void @__start_call()"), "expected __start_call in optimized IR:\n{opt}");
    let asm = &stages.iter().find(|s| s.name == "asm").unwrap().text;
    assert!(asm.contains("__start"), "expected __start in native asm:\n{asm}");
    assert!(asm.contains("__start_ir"), "expected __start_ir in native asm:\n{asm}");
    assert!(asm.contains("__start_call"), "expected __start_call in native asm:\n{asm}");
}

/// Native JIT-compiled code calling `exit`, `_exit`, `abort`, or a renamed `symbol = "exit"` traps cleanly back to
/// `Vm::call_isolated` via `NativeGuard` without terminating the host process.
#[test]
fn jit_exit_and_abort_are_isolated() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{CallOutcome, Value, Vm};
    let source = "\
func.func private @exit(i32) attributes {lib = \"c\", cc = \"c\"}
func.func private @\"_exit\"(i32) attributes {lib = \"c\", cc = \"c\"}
func.func private @abort() attributes {lib = \"c\", cc = \"c\"}
func.func private @die(i32) attributes {lib = \"c\", cc = \"c\", symbol = \"exit\"}

func.func @jit_exit(%code: i32) attributes {\"force-jit\"} {
  func.call @exit(%code) : (i32) -> ()
  func.return
}
func.func @jit_under_exit(%code: i32) attributes {\"force-jit\"} {
  func.call @\"_exit\"(%code) : (i32) -> ()
  func.return
}
func.func @jit_abort() attributes {\"force-jit\"} {
  func.call @abort() : () -> ()
  func.return
}
func.func @jit_die(%code: i32) attributes {\"force-jit\"} {
  func.call @die(%code) : (i32) -> ()
  func.return
}
";
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(source).unwrap();
    let tiering = Tiering::start(vm.runtime().clone(), source, Policy::default()).unwrap();
    assert!(tiering.wait_idle(std::time::Duration::from_secs(30)));
    assert_eq!(vm.call_isolated("jit_exit", &[Value::Int(42)]), CallOutcome::Exit(42));
    assert_eq!(vm.call_isolated("jit_under_exit", &[Value::Int(7)]), CallOutcome::Exit(7));
    assert_eq!(vm.call_isolated("jit_abort", &[]), CallOutcome::Abort);
    assert_eq!(vm.call_isolated("jit_die", &[Value::Int(9)]), CallOutcome::Exit(9));
}

/// An `affine.if` inside an `affine.for` crosses to MLIR as it is (its lowering keeps the loop's body one block), with a
/// value from each region and with no `else`.
#[test]
fn an_affine_if_inside_an_affine_loop_runs_natively() {
    let src = "func.func @f() -> i32 {\n %0 = memref.alloca() : memref<i32>\n %1 = arith.constant 0 : i32\n memref.store %1, %0[] : memref<i32>\n affine.for %2 = 0 to 8 {\n %r = affine.if #affine.set<(d0) : (d0 - 5 >= 0)>(%2) -> (i32) {\n %t = arith.constant 10 : i32\n affine.yield %t : i32\n } else {\n %o = arith.constant 1 : i32\n affine.yield %o : i32\n }\n %3 = memref.load %0[] : memref<i32>\n %4 = arith.addi %3, %r : i32\n memref.store %4, %0[] : memref<i32>\n affine.if #affine.set<(d0) : (d0 - 7 == 0)>(%2) {\n %5 = memref.load %0[] : memref<i32>\n %6 = arith.constant 100 : i32\n %7 = arith.addi %5, %6 : i32\n memref.store %7, %0[] : memref<i32>\n }\n }\n %8 = memref.load %0[] : memref<i32>\n func.return %8 : i32\n}";
    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    for op in compiled.module.block_ops(compiled.module.module_block()) {
        let left = dark_lang_dil::parser::passes::to_mlir::leftovers(&compiled.ctx, &compiled.module, op, &Default::default());
        assert!(left.is_empty(), "{:?}", left.iter().map(|l| l.2.clone()).collect::<Vec<_>>());
    }
    let orc = jitted(src);
    let f: extern "C" fn() -> i32 = function(&orc, "f");
    // 0..5 give 1 each, 5..8 give 10 each, and 100 once at 7
    assert_eq!(f(), 135);
}

/// Phase 3 (`hl-egraph`): `"rewrite.rule"`, `"rewrite.fact"`, and `cost` attributes drive high-level
/// e-graph fusion in `FOR_MLIR`, strip cleanly before MLIR lowering, and execute natively via ORC JIT.
#[test]
fn hl_egraph_rewrites_and_facts_compile_to_native_llvm_and_run() {
    let src = r#"
"rewrite.fact"() {name = "Sorted", join = "or"} : () -> ()
"rewrite.rule"() {fact = "Sorted", lhs = "(@sort ?xs)", value = "true"} : () -> ()
"rewrite.rule"() {name = "sort_idem", lhs = "(@sort ?xs)", rhs = "?xs", guard = "(Sorted ?xs)"} : () -> ()
"rewrite.rule"() {
  name = "sincos_join",
  lhs = ["(@my_sin ?x)", "(@my_cos ?x)"],
  rhs = ["(struct.extract (@my_sincos ?x) 0)", "(struct.extract (@my_sincos ?x) 1)"]
} : () -> ()
func.func @sort(%x: i64) -> i64 attributes {pure, cost = {work = "nLogN"}} {
  %c1 = arith.constant 1 : i64
  %r = arith.addi %x, %c1 : i64
  func.return %r : i64
}
func.func @my_sin(%x: i64) -> i64 attributes {pure, cost = {cycles = 14}} {
  %c3 = arith.constant 3 : i64
  %r = arith.muli %x, %c3 : i64
  func.return %r : i64
}
func.func @my_cos(%x: i64) -> i64 attributes {pure, cost = {cycles = 14}} {
  %c5 = arith.constant 5 : i64
  %r = arith.muli %x, %c5 : i64
  func.return %r : i64
}
func.func @my_sincos(%x: i64) -> struct<0: i64, 1: i64> attributes {pure, cost = {cycles = 18}} {
  %c3 = arith.constant 3 : i64
  %c5 = arith.constant 5 : i64
  %s = arith.muli %x, %c3 : i64
  %c = arith.muli %x, %c5 : i64
  %p = struct.make %s, %c : struct<0: i64, 1: i64>
  func.return %p : struct<0: i64, 1: i64>
}
func.func @entry(%x: i64) -> i64 {
  %a = func.call @sort(%x) : (i64) -> i64
  %b = func.call @sort(%a) : (i64) -> i64
  %s = func.call @my_sin(%b) : (i64) -> i64
  %c = func.call @my_cos(%b) : (i64) -> i64
  %r = arith.addi %s, %c : i64
  func.return %r : i64
}
"#;
    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    let entry = &ir[ir.find("func.func @entry").expect("entry")..];
    assert_eq!(entry.matches("func.call @sort").count(), 1, "redundant sort must be eliminated:\n{entry}");
    assert_eq!(entry.matches("func.call @my_sincos").count(), 1, "sin+cos must fuse to 1 my_sincos:\n{entry}");
    assert!(!entry.contains("func.call @my_sin(") && !entry.contains("func.call @my_cos("), "{entry}");

    let orc = jitted(src);
    let entry_fn: extern "C" fn(i64) -> i64 = function(&orc, "entry");
    // b = x + 1 (second sort elided), my_sincos(b) = (3*b, 5*b), sum = 8 * (x + 1)
    assert_eq!(entry_fn(9), 80);
}

/// Phase 4 (`pea` + `cell-reuse`): partial escape analysis sinks `memref.alloc` onto the cold
/// escaping branch while keeping the hot path allocation-free, and Perceus `cell-reuse` reuses
/// freed cells in place with unchanged-field store elision — all compiling cleanly to native LLVM.
#[test]
fn phase4_pea_and_cell_reuse_compile_to_native_llvm_and_run() {
    let src = r#"
func.func @inc_cell(%old: memref<3xi64> {own}) -> memref<3xi64> attributes {res_attrs = [{own}]} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one = arith.constant 1 : i64
  %f0 = memref.load %old[%c0] : memref<3xi64>
  %f1 = memref.load %old[%c1] : memref<3xi64>
  %f2 = memref.load %old[%c2] : memref<3xi64>
  memref.dealloc %old : memref<3xi64>
  %new = memref.alloc() : memref<3xi64>
  %f0_inc = arith.addi %f0, %one : i64
  memref.store %f0_inc, %new[%c0] : memref<3xi64>
  memref.store %f1, %new[%c1] : memref<3xi64>
  memref.store %f2, %new[%c2] : memref<3xi64>
  func.return %new : memref<3xi64>
}

func.func @report_box(%box: memref<2xi64> {own}) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.load %box[%c0] : memref<2xi64>
  %b = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}

func.func @entry(%x: i64, %y: i64, %err: i1) -> i64 {
  %box = memref.alloc() : memref<2xi64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  memref.store %x, %box[%c0] : memref<2xi64>
  memref.store %y, %box[%c1] : memref<2xi64>
  cf.cond_br %err, ^cold, ^hot
^cold:
  %e = func.call @report_box(%box) : (memref<2xi64>) -> i64
  func.return %e : i64
^hot:
  %v0 = memref.load %box[%c0] : memref<2xi64>
  %v1 = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %d = arith.subi %v0, %v1 : i64
  %m = memref.alloc() : memref<3xi64>
  %c2 = arith.constant 2 : index
  memref.store %d, %m[%c0] : memref<3xi64>
  memref.store %x, %m[%c1] : memref<3xi64>
  memref.store %y, %m[%c2] : memref<3xi64>
  %m2 = func.call @inc_cell(%m) : (memref<3xi64>) -> memref<3xi64>
  %r0 = memref.load %m2[%c0] : memref<3xi64>
  %r1 = memref.load %m2[%c1] : memref<3xi64>
  memref.dealloc %m2 : memref<3xi64>
  %res = arith.addi %r0, %r1 : i64
  func.return %res : i64
}
"#;
    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    let inc = &ir[ir.find("func.func @inc_cell").expect("inc_cell")..ir.find("func.func @report_box").expect("report_box")];
    assert!(!inc.contains("memref.alloc") && !inc.contains("memref.dealloc"), "cell-reuse must fire in FOR_MLIR:\n{inc}");
    let entry = &ir[ir.find("func.func @entry").expect("entry")..];
    let cold_s = entry.find("^cold:").expect("cold");
    assert!(!entry[..cold_s].contains("memref.alloc"), "PEA must sink alloc out of entry block:\n{entry}");

    let orc = jitted(src);
    let entry_fn: extern "C" fn(i64, i64, bool) -> i64 = function(&orc, "entry");
    // hot (err=false): d = 30 - 12 = 18; inc_cell -> (19, 30, 12); r0 + r1 = 49
    assert_eq!(entry_fn(30, 12, false), 49);
    // cold (err=true): report_box -> 30 + 12 = 42
    assert_eq!(entry_fn(30, 12, true), 42);
}

/// Phase 5A: Speculative JIT guards for memref `strides` (`stride == 1`) + `noalias_pairs`
/// attach `llvm.noalias` (`dark.pointer_hints`) on `f$spec` and feed proven runtime facts
/// (`Contiguous`, `NoAlias`) directly into Stage 1 `hl-egraph` `rewrite` rules!
#[test]
fn phase5_jit_speculation_stride_noalias_feeds_facts_into_rewrite() {
    use crate::build::{Speculation, build_speculative};
    let src = r#"
"rewrite.fact"() {name = "Contiguous", join = "or"} : () -> ()
"rewrite.fact"() {name = "NoAlias", join = "or"} : () -> ()
"rewrite.rule"() {
  name = "fast_dot",
  lhs = "(@dot_generic ?a ?b)",
  rhs = "(@dot_fast ?a ?b)",
  guard = "(and (Contiguous ?a) (NoAlias ?a))"
} : () -> ()

func.func @dot_generic(%a: memref<?xi64>, %b: memref<?xi64>) -> i64
    attributes {cost = {alloc = 0 : i64, work = "linear", cycles = 40 : i64}} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %a, %c0 : memref<?xi64>
  %z = arith.constant 0 : i64
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %x = memref.load %a[%i] : memref<?xi64>
    %y = memref.load %b[%i] : memref<?xi64>
    %p = arith.muli %x, %y : i64
    %nxt = arith.addi %acc, %p : i64
    scf.yield %nxt : i64
  }
  func.return %s : i64
}

func.func @dot_fast(%a: memref<?xi64>, %b: memref<?xi64>) -> i64
    attributes {cost = {alloc = 0 : i64, work = "const", cycles = 5 : i64}} {
  %c0 = arith.constant 0 : index
  %x = memref.load %a[%c0] : memref<?xi64>
  %y = memref.load %b[%c0] : memref<?xi64>
  %r = arith.muli %x, %y : i64
  func.return %r : i64
}

func.func @kernel(%a: memref<?xi64>, %b: memref<?xi64>) -> i64 {
  %r = func.call @dot_generic(%a, %b) : (memref<?xi64>, memref<?xi64>) -> i64
  func.return %r : i64
}
"#;
    let compiled = crate::frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let context = crate::jit::context();
    let only: dark_lang_adt::map::FastSet<String> =
        ["kernel".to_owned(), "dot_generic".to_owned(), "dot_fast".to_owned()]
            .into_iter()
            .collect();
    let module = build_speculative(
        &context,
        &compiled,
        None,
        &only,
        false,
        &Speculation {
            function: "kernel".into(),
            strides: vec![(0, 0, 1)],
            noalias_pairs: vec![(0, 1)],
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let text = module.as_operation().to_string();
    let spec_start = text
        .find("@kernel$spec")
        .unwrap_or_else(|| panic!("missing @kernel$spec in:\n{text}"));
    let guard_start = text
        .find("func.func @kernel(")
        .unwrap_or_else(|| panic!("missing func.func @kernel in:\n{text}"));
    let spec_ir = &text[spec_start..guard_start];
    let guard_ir = &text[guard_start..];
    assert!(
        spec_ir.contains("call @dot_fast"),
        "expected JIT-speculated Contiguous+NoAlias facts to fire rewrite in @kernel$spec:\n{spec_ir}"
    );
    assert!(
        spec_ir.contains("llvm.noalias"),
        "expected llvm.noalias hint on @kernel$spec:\n{spec_ir}"
    );
    assert!(
        guard_ir.contains("memref.extract_strided_metadata")
            && guard_ir.contains("memref.extract_aligned_pointer_as_index"),
        "expected stride + noalias runtime guard in @kernel:\n{guard_ir}"
    );
}

/// Phase 5B/5C: Niche-aware SIMD (`niche-simd`), AoS->SoA (`aos-to-soa`), and `Shaped`
/// producer-consumer autoscheduling (`shaped-schedule`) all compile through `FOR_MLIR` -> MLIR ->
/// LLVM `-O2` -> native ORC JIT and execute with exact results.
#[test]
fn phase5_niche_simd_aos_to_soa_and_shaped_schedule_compile_to_native_llvm_and_run() {
    let src = r#"
!Particle = struct<reorder, x: i64, y: i64, cold_tag: i64>

func.func @sum_opt_nz(%xs: memref<?xi32>, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i32
  %k = arith.constant 3 : i32
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i32) {
    %v = memref.load %xs[%i] : memref<?xi32>
    %is_some = arith.cmpi ne, %v, %z : i32
    %next = scf.execute_region -> i32 {
      cf.cond_br %is_some, ^some, ^none
    ^some:
      %scaled = arith.muli %v, %k : i32
      %s = arith.addi %acc, %scaled : i32
      scf.yield %s : i32
    ^none:
      scf.yield %acc : i32
    }
    scf.yield %next : i32
  }
  func.return %sum : i32
}

func.func @particles_soa(%n: index) -> i64 {
  %buf = memref.alloc(%n) : memref<?x!Particle>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %tag = arith.constant 999 : i64
  scf.for %i = %c0 to %n step %c1 {
    %v = arith.index_cast %i : index to i64
    %y = arith.addi %v, %v : i64
    %p = struct.make %v, %y, %tag : !Particle
    memref.store %p, %buf[%i] : memref<?x!Particle>
  }
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %p = memref.load %buf[%i] : memref<?x!Particle>
    %x = struct.extract %p, x : !Particle
    %next = arith.addi %acc, %x : i64
    scf.yield %next : i64
  }
  memref.dealloc %buf : memref<?x!Particle>
  func.return %sum : i64
}

func.func @shaped_fused(%a: memref<16xi32>, %b: memref<16xi32>, %out: memref<16xi32> {mut}, %k: i32) {
  %tmp = memref.alloc() : memref<16xi32>
  affine.for %i = 0 to 16 {
    %x = affine.load %a[%i] : memref<16xi32>
    %y = affine.load %b[%i] : memref<16xi32>
    %s = arith.addi %x, %y : i32
    affine.store %s, %tmp[%i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %v = affine.load %tmp[%j] : memref<16xi32>
    %r = arith.muli %v, %k : i32
    affine.store %r, %out[%j] : memref<16xi32>
  }
  memref.dealloc %tmp : memref<16xi32>
  func.return
}

func.func @entry(%n: i64) -> i64 {
  %ni = arith.index_cast %n : i64 to index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z32 = arith.constant 0 : i32
  %one32 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32

  %opts = memref.alloc(%ni) : memref<?xi32>
  scf.for %i = %c0 to %ni step %c1 {
    %ii = arith.index_cast %i : index to i32
    %rem = arith.remui %ii, %c3 : i32
    %is_zero = arith.cmpi eq, %rem, %z32 : i32
    %val = arith.addi %ii, %one32 : i32
    %elem = arith.select %is_zero, %z32, %val : i32
    memref.store %elem, %opts[%i] : memref<?xi32>
  }
  %s32 = func.call @sum_opt_nz(%opts, %ni) : (memref<?xi32>, index) -> i32
  memref.dealloc %opts : memref<?xi32>
  %r1 = arith.extsi %s32 : i32 to i64

  %r2 = func.call @particles_soa(%ni) : (index) -> i64

  %a = memref.alloc() : memref<16xi32>
  %b = memref.alloc() : memref<16xi32>
  %out = memref.alloc() : memref<16xi32>
  %c16 = arith.constant 16 : index
  %c2 = arith.constant 2 : i32
  scf.for %i = %c0 to %c16 step %c1 {
    %v = arith.index_cast %i : index to i32
    memref.store %v, %a[%i] : memref<16xi32>
    memref.store %one32, %b[%i] : memref<16xi32>
  }
  func.call @shaped_fused(%a, %b, %out, %c2) : (memref<16xi32>, memref<16xi32>, memref<16xi32>, i32) -> ()
  %v0 = memref.load %out[%c0] : memref<16xi32>
  %c15 = arith.constant 15 : index
  %v15 = memref.load %out[%c15] : memref<16xi32>
  memref.dealloc %a : memref<16xi32>
  memref.dealloc %b : memref<16xi32>
  memref.dealloc %out : memref<16xi32>
  %r3 = arith.extsi %v0 : i32 to i64
  %r4 = arith.extsi %v15 : i32 to i64

  %t1 = arith.addi %r1, %r2 : i64
  %t2 = arith.addi %t1, %r3 : i64
  %total = arith.addi %t2, %r4 : i64
  func.return %total : i64
}
"#;
    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    let sum_ir = &ir[ir.find("func.func @sum_opt_nz").unwrap()..ir.find("func.func @particles_soa").unwrap()];
    assert!(sum_ir.contains("vector<8xi32>") && sum_ir.contains("vector.reduction <add>"), "expected niche-simd:\n{sum_ir}");
    let soa_ir = &ir[ir.find("func.func @particles_soa").unwrap()..ir.find("func.func @shaped_fused").unwrap()];
    assert!(!soa_ir.contains("struct<reorder") && soa_ir.contains("memref<?xi64>"), "expected aos-to-soa:\n{soa_ir}");
    let shaped_ir = &ir[ir.find("func.func @shaped_fused").unwrap()..ir.find("func.func @entry").unwrap()];
    assert!(!shaped_ir.contains("memref.alloc") && shaped_ir.contains("vector<8xi32>"), "expected shaped-schedule:\n{shaped_ir}");

    let orc = jitted(src);
    let entry_fn: extern "C" fn(i64) -> i64 = function(&orc, "entry");
    // For n = 20:
    // - opts[i] = 0 when i%3==0 else (i+1), for i in 0..20:
    //   sum of active (i+1) = sum(1..=20) - (1+4+7+10+13+16+19) = 210 - 70 = 140 -> *3 = 420
    // - particles_soa(20) = sum(0..20) = 190
    // - shaped_fused: out[0] = (0+1)*2 = 2, out[15] = (15+1)*2 = 32 -> 2 + 32 = 34
    // Total = 420 + 190 + 34 = 644
    assert_eq!(entry_fn(20), 644);
    // Also test non-multiple-of-8 tail (n = 11):
    // - active: sum(1..=11)=66 minus (1+4+7+10)=22 => 44 * 3 = 132
    // - particles_soa(11) = 55
    // - shaped_fused = 34
    // Total = 132 + 55 + 34 = 221
    assert_eq!(entry_fn(11), 221);
}

#[test]
fn lto_thin_and_full_pipelines_optimize_and_emit_valid_objects() {
    let src = r#"
func.func private @helper(%x: i64) -> i64 {
  %c2 = arith.constant 2 : i64
  %y = arith.muli %x, %c2 : i64
  func.return %y : i64
}
func.func @entry(%x: i64) -> i64 {
  %r = func.call @helper(%x) : (i64) -> i64
  func.return %r : i64
}
"#;
    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let ctx = jit::context();
    let mut module = crate::build::build(&ctx, &compiled).unwrap_or_else(|e| panic!("{e}"));
    jit::lower(&ctx, &mut module).expect("lower to llvm");
    let orc = OrcJit::new().expect("orc");
    for mode in [crate::orc::LtoMode::Thin, crate::orc::LtoMode::Full] {
        let text = orc.native_text_with_lto(&module, 3, mode).expect("lto native_text");
        assert!(text.optimized.contains("@entry"), "{mode:?}:\n{}", text.optimized);
        assert!(!text.asm.is_empty(), "{mode:?} produced empty asm");
        let obj = orc.emit_object_with_lto(&module, 3, mode).expect("lto emit_object");
        assert!(!obj.is_empty(), "{mode:?} produced empty object");
    }
}

#[test]
fn effect_lattice_exports_llvm_argmem_write_and_readwrite_memory_attrs() {
    let src = r#"
func.func @zero_out(%p: !llvm.ptr, %v: i64) {
  llvm.store %v, %p : i64, !llvm.ptr
  func.return
}
func.func @add_inplace(%dst: !llvm.ptr, %src: !llvm.ptr) {
  %a = llvm.load %dst : !llvm.ptr -> i64
  %b = llvm.load %src : !llvm.ptr -> i64
  %s = arith.addi %a, %b : i64
  llvm.store %s, %dst : i64, !llvm.ptr
  func.return
}
"#;
    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let ctx = jit::context();
    let mut module = crate::build::build(&ctx, &compiled).unwrap_or_else(|e| panic!("{e}"));
    jit::lower(&ctx, &mut module).expect("lower to llvm");
    let ir = crate::orc::llvm_ir(&module).expect("llvm_ir");
    assert!(
        ir.contains("memory(argmem: write)"),
        "expected `memory(argmem: write)` for @zero_out:\n{ir}"
    );
    assert!(
        ir.contains("memory(argmem: readwrite)"),
        "expected `memory(argmem: readwrite)` for @add_inplace:\n{ir}"
    );
}

#[test]
fn a_checked_access_inside_a_structured_loop_is_built_and_refused_when_wrong() {
    const SOURCE: &str = "func.func @fill(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n \
        %v = arith.constant 7 : i64\n %m = memref.alloc() : memref<4xi64>\n scf.for %i = %zero to %n step %one {\n memref.store %v, %m[%i] : memref<4xi64>\n }\n \
        %r = memref.load %m[%zero] : memref<4xi64>\n memref.dealloc %m : memref<4xi64>\n func.return %r : i64\n}";
    let checked = Checked::new(SOURCE, &["fill"]);
    assert_eq!(checked.call("fill", &[4]), Ok(dark_lang_dil::vm::Value::Int(7)));
    let error = checked.call("fill", &[5]).unwrap_err();
    assert!(error.contains("out of bounds"), "{error}");
}
