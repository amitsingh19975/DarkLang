use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_features::{cpu::CpuArch, os::OperatingSystem, target::TargetSpec, triple::TargetTriple};

use crate::{parser::pass::PassManager, parser::passes::VerifyTargetOpsPass, testing::convert::run};

/// What `verify-target-ops` says about `src` for a target of `arch`.
fn checked(src: &str, arch: CpuArch) -> String {
    let mut c = run(src);
    assert!(!c.has_error, "{}", c.diagnostics);
    c.module.target = TargetSpec::new(TargetTriple::new(arch, OperatingSystem::Linux));
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(VerifyTargetOpsPass);
    let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
    capture.take()
}

const BARE: &str = "func.func @f(%a: vector<8xf32>) -> vector<8xf32> {\n %r = \"x86.avx.rsqrt\"(%a) : (vector<8xf32>) -> vector<8xf32>\n func.return %r : vector<8xf32>\n}";

#[test]
fn an_instruction_for_another_target_needs_a_guard() {
    let said = checked(BARE, CpuArch::AArch64);
    assert!(said.contains("E203") && said.contains("x86.avx.rsqrt"), "{said}");
    // the target it is for takes it as it is
    assert_eq!(checked(BARE, CpuArch::X86_64), "");
}

#[test]
fn a_target_if_or_a_function_target_is_a_guard() {
    let guarded = "func.func @f(%a: vector<8xf32>) -> vector<8xf32> {
 target.if {family = \"x86\"} {
  %r = \"x86.avx.rsqrt\"(%a) : (vector<8xf32>) -> vector<8xf32>
  target.yield
 } else {
  target.yield
 }
 func.return %a : vector<8xf32>
}";
    assert_eq!(checked(guarded, CpuArch::AArch64), "");
    let attributed = "func.func @f(%a: vector<8xf32>) -> vector<8xf32> attributes {target = {family = \"x86\"}} {\n %r = \"x86.avx.rsqrt\"(%a) : (vector<8xf32>) -> vector<8xf32>\n func.return %r : vector<8xf32>\n}";
    assert_eq!(checked(attributed, CpuArch::AArch64), "");
}

#[test]
fn a_gpu_instruction_is_not_for_a_cpu_target() {
    let nvvm = "func.func @f() {\n %t = \"nvvm.read.ptx.sreg.tid.x\"() : () -> i32\n func.return\n}";
    let said = checked(nvvm, CpuArch::X86_64);
    assert!(said.contains("E203") && said.contains("nvvm"), "{said}");
}

const NVVM_OP: &str = "\"nvvm.read.ptx.sreg.tid.x\"() : () -> i32";

#[test]
fn the_context_has_to_be_the_one_the_instruction_is_for() {
    let inside = |cond: &str| {
        format!("func.func @f() {{\n target.if {{{cond}}} {{\n  %t = {NVVM_OP}\n  target.yield\n }} else {{\n  target.yield\n }}\n func.return\n}}")
    };
    assert_eq!(checked(&inside("gpu = \"nvidia\""), CpuArch::AArch64), "");
    let said = checked(&inside("gpu = \"amd\""), CpuArch::AArch64);
    assert!(said.contains("E203") && said.contains("nvvm"), "{said}");
    // the `else` of a query for NVIDIA is not a context for NVIDIA
    let other = format!("func.func @f() {{\n target.if {{gpu = \"nvidia\"}} {{\n  target.yield\n }} else {{\n  %t = {NVVM_OP}\n  target.yield\n }}\n func.return\n}}");
    assert!(checked(&other, CpuArch::AArch64).contains("E203"));
    // a function written for the device may use its instructions; one written for another may not
    let nvidia = format!("func.func @f() attributes {{target = {{gpu = \"nvidia\"}}}} {{\n %t = {NVVM_OP}\n func.return\n}}");
    assert_eq!(checked(&nvidia, CpuArch::X86_64), "");
    let amd = format!("func.func @f() attributes {{target = {{gpu = \"amd\"}}}} {{\n %t = {NVVM_OP}\n func.return\n}}");
    assert!(checked(&amd, CpuArch::X86_64).contains("E203"));
}

#[test]
fn a_function_with_a_target_is_called_from_its_own_context() {
    let helper = "func.func @helper() -> i32 attributes {target = {gpu = \"nvidia\"}} {\n %t = \"nvvm.read.ptx.sreg.tid.x\"() : () -> i32\n func.return %t : i32\n}\n";
    // from the NVIDIA arm of a `target.if` in a kernel
    let from_kernel = format!("{helper}func.func @k() {{
 %c = arith.constant 1 : index
 gpu.launch blocks(%c, %c, %c) threads(%c, %c, %c) {{
  target.if {{gpu = \"nvidia\"}} {{
   %v = func.call @helper() : () -> i32
   target.yield
  }} else {{
   target.yield
  }}
 }}
 func.return
}}");
    assert_eq!(checked(&from_kernel, CpuArch::AArch64), "");
    // from another function for NVIDIA
    let from_function = format!("{helper}func.func @g() attributes {{target = {{gpu = \"nvidia\"}}}} {{\n %v = func.call @helper() : () -> i32\n func.return\n}}");
    assert_eq!(checked(&from_function, CpuArch::AArch64), "");
    // from nowhere in particular, from the wrong arm
    let bare = format!("{helper}func.func @g() {{\n %v = func.call @helper() : () -> i32\n func.return\n}}");
    let said = checked(&bare, CpuArch::AArch64);
    assert!(said.contains("E203") && said.contains("helper"), "{said}");
    let wrong = format!("{helper}func.func @g() {{\n target.if {{gpu = \"amd\"}} {{\n  %v = func.call @helper() : () -> i32\n  target.yield\n }} else {{\n  target.yield\n }}\n func.return\n}}");
    assert!(checked(&wrong, CpuArch::AArch64).contains("E203"));
}

#[test]
fn a_launch_for_a_device_is_the_context_of_its_body() {
    let kernel = |device: &str| {
        format!("func.func @k() {{\n %c = arith.constant 1 : index\n gpu.launch {device} blocks(%c, %c, %c) threads(%c, %c, %c) {{\n  %t = {NVVM_OP}\n }}\n func.return\n}}")
    };
    assert_eq!(checked(&kernel("device(\"nvidia\")"), CpuArch::AArch64), "");
    // `any` is not NVIDIA: the instruction needs its own `target.if` there
    let said = checked(&kernel("device(\"any\")"), CpuArch::AArch64);
    assert!(said.contains("E203"), "{said}");
    assert!(checked(&kernel(""), CpuArch::AArch64).contains("E203"));
    assert!(checked(&kernel("device(\"amd\")"), CpuArch::AArch64).contains("E203"));
    // a function for NVIDIA is called from a launch for NVIDIA
    let helper = "func.func @helper() -> i32 attributes {target = {gpu = \"nvidia\"}} {\n %t = \"nvvm.read.ptx.sreg.tid.x\"() : () -> i32\n func.return %t : i32\n}\n";
    let call = |device: &str| format!("{helper}func.func @k() {{\n %c = arith.constant 1 : index\n gpu.launch {device} blocks(%c, %c, %c) threads(%c, %c, %c) {{\n  %v = func.call @helper() : () -> i32\n }}\n func.return\n}}");
    assert_eq!(checked(&call("device(\"nvidia\")"), CpuArch::AArch64), "");
    assert!(checked(&call("device(\"any\")"), CpuArch::AArch64).contains("E203"));
}

#[test]
fn the_device_of_a_launch_is_kept_and_checked() {
    use crate::testing::convert::round_trip;
    let text = round_trip("func.func @k() {\n %c = arith.constant 1 : index\n gpu.launch device(\"nvidia\") blocks(%c, %c, %c) threads(%c, %c, %c) {\n }\n func.return\n}");
    assert!(text.contains("gpu.launch device(\"nvidia\") blocks("), "{text}");
    let said = {
        use crate::parser::verify::DialectVerifyPass;
        let mut c = run("func.func @k() {\n %c = arith.constant 1 : index\n gpu.launch device(\"intel\") blocks(%c, %c, %c) threads(%c, %c, %c) {\n }\n func.return\n}");
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.add(DialectVerifyPass::new());
        let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
        capture.take()
    };
    assert!(said.contains("E200") && said.contains("intel"), "{said}");
}

#[test]
fn a_launch_runs_on_the_cpu_for_any_or_cpu_and_not_for_a_vendor_that_is_absent() {
    use crate::vm::{Value, Vm};
    let source = |device: &str| {
        format!("func.func @run() -> i32 {{\n %c1 = arith.constant 1 : index\n %c0 = arith.constant 0 : index\n %m = memref.alloca() : memref<1xi32>\n %v = arith.constant 7 : i32\n gpu.launch {device} blocks(%c1, %c1, %c1) threads(%c1, %c1, %c1) {{\n  memref.store %v, %m[%c0] : memref<1xi32>\n }}\n %r = memref.load %m[%c0] : memref<1xi32>\n func.return %r : i32\n}}")
    };
    let run_with = |device: &str| {
        let vm = Vm::new();
        vm.add_source(&source(device))?;
        vm.call("run", &[])
    };
    assert_eq!(run_with(""), Ok(Value::Int(7)));
    assert_eq!(run_with("device(\"any\")"), Ok(Value::Int(7)));
    assert_eq!(run_with("device(\"cpu\")"), Ok(Value::Int(7)));
    let absent = run_with("device(\"nvidia\")");
    assert!(absent.as_ref().is_err_and(|e| e.contains("no nvidia device")), "{absent:?}");
}

#[test]
fn spirv_arithmetic_is_computation_and_its_device_ops_need_a_device() {
    let add = "func.func @f(%a: i32) -> i32 {\n %r = spirv.IAdd %a, %a : i32\n func.return %r : i32\n}";
    assert_eq!(checked(add, CpuArch::AArch64), "");
    let group = "func.func @f(%a: i32) {\n %r = \"spirv.GroupNonUniformElect\"() <{execution_scope = 3 : i32}> : () -> i1\n func.return\n}";
    let said = checked(group, CpuArch::AArch64);
    assert!(said.contains("E203") && said.contains("spirv"), "{said}");
    let guarded = "func.func @f(%a: i32) {\n target.if {gpu = \"khronos\"} {\n  %r = \"spirv.GroupNonUniformElect\"() <{execution_scope = 3 : i32}> : () -> i1\n  target.yield\n } else {\n  target.yield\n }\n func.return\n}";
    assert_eq!(checked(guarded, CpuArch::AArch64), "");
}
