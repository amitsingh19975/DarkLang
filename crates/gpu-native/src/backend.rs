//! LLVM's NVPTX and AMDGPU backends: IR text in, assembly text out.

use std::ffi::{CStr, CString};

use llvm_sys::{
    core::*,
    ir_reader::LLVMParseIRInContext2,
    target::{LLVM_InitializeAllAsmPrinters, LLVM_InitializeAllTargetInfos, LLVM_InitializeAllTargetMCs, LLVM_InitializeAllTargets},
    target_machine::*,
    transforms::pass_builder::{LLVMCreatePassBuilderOptions, LLVMDisposePassBuilderOptions, LLVMRunPasses},
};

pub fn assemble(ir: &str, triple: &str, cpu: &str) -> Result<String, String> {
    emit(ir, triple, cpu, false).map(|b| String::from_utf8_lossy(&b).into_owned())
}

/// The object file (for AMD: what a linker makes the code object from).
pub fn object(ir: &str, triple: &str, cpu: &str) -> Result<Vec<u8>, String> {
    emit(ir, triple, cpu, true)
}

fn emit(ir: &str, triple: &str, cpu: &str, object: bool) -> Result<Vec<u8>, String> {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        // SAFETY: LLVM's own initialization, once
        unsafe {
            LLVM_InitializeAllTargetInfos();
            LLVM_InitializeAllTargets();
            LLVM_InitializeAllTargetMCs();
            LLVM_InitializeAllAsmPrinters();
        }
    });
    let triple_c = CString::new(triple).map_err(|_| "a triple with a NUL".to_owned())?;
    let cpu_c = CString::new(cpu).map_err(|_| "a cpu with a NUL".to_owned())?;
    let ir_c = CString::new(ir).map_err(|_| "IR with a NUL".to_owned())?;
    // SAFETY: the context, buffer, module and machine are made and disposed here
    unsafe {
        let context = LLVMContextCreate();
        let buffer = LLVMCreateMemoryBufferWithMemoryRangeCopy(ir_c.as_ptr(), ir.len(), c"kernel".as_ptr());
        let mut module = std::ptr::null_mut();
        let mut error: *mut std::ffi::c_char = std::ptr::null_mut();
        // (the parser takes the buffer)
        if LLVMParseIRInContext2(context, buffer, &mut module, &mut error) != 0 {
            let why = CStr::from_ptr(error).to_string_lossy().into_owned();
            LLVMDisposeMessage(error);
            LLVMContextDispose(context);
            return Err(format!("the kernel is not valid LLVM IR: {why}"));
        }
        // (code generation crashes on IR that is not valid: say what is wrong instead)
        let mut problem: *mut std::ffi::c_char = std::ptr::null_mut();
        if llvm_sys::analysis::LLVMVerifyModule(module, llvm_sys::analysis::LLVMVerifierFailureAction::LLVMReturnStatusAction, &mut problem) != 0 {
            let why = CStr::from_ptr(problem).to_string_lossy().into_owned();
            LLVMDisposeMessage(problem);
            LLVMDisposeModule(module);
            LLVMContextDispose(context);
            return Err(format!("the kernel is not valid LLVM IR: {why}"));
        }
        LLVMSetTarget(module, triple_c.as_ptr());
        let mut target = std::ptr::null_mut();
        let mut error: *mut std::ffi::c_char = std::ptr::null_mut();
        if LLVMGetTargetFromTriple(triple_c.as_ptr(), &mut target, &mut error) != 0 {
            let why = CStr::from_ptr(error).to_string_lossy().into_owned();
            LLVMDisposeMessage(error);
            LLVMDisposeModule(module);
            LLVMContextDispose(context);
            return Err(format!("{triple}: {why}"));
        }
        let machine = LLVMCreateTargetMachine(
            target,
            triple_c.as_ptr(),
            cpu_c.as_ptr(),
            c"".as_ptr(),
            LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
            LLVMRelocMode::LLVMRelocDefault,
            LLVMCodeModel::LLVMCodeModelDefault,
        );
        let layout = LLVMCreateTargetDataLayout(machine);
        let text = llvm_sys::target::LLVMCopyStringRepOfTargetData(layout);
        LLVMSetDataLayout(module, text);
        LLVMDisposeMessage(text);
        llvm_sys::target::LLVMDisposeTargetData(layout);
        // Optimize GPU kernel LLVM IR (`default<O2>`) before PTX/AMDGCN emission for LICM,
        // GVN, instcombine, loop unrolling, and coalesced vector load/store selection.
        let pb_opts = LLVMCreatePassBuilderOptions();
        let pass_err = LLVMRunPasses(module, c"default<O2>".as_ptr(), machine, pb_opts);
        LLVMDisposePassBuilderOptions(pb_opts);
        if !pass_err.is_null() {
            let msg = llvm_sys::error::LLVMGetErrorMessage(pass_err);
            let why = CStr::from_ptr(msg).to_string_lossy().into_owned();
            llvm_sys::error::LLVMDisposeErrorMessage(msg);
            LLVMDisposeTargetMachine(machine);
            LLVMDisposeModule(module);
            LLVMContextDispose(context);
            return Err(format!("the optimizer for {triple} ({cpu}) refused the kernel: {why}"));
        }
        let mut out = std::ptr::null_mut();
        let mut error: *mut std::ffi::c_char = std::ptr::null_mut();
        let failed = LLVMTargetMachineEmitToMemoryBuffer(machine, module, if object { LLVMCodeGenFileType::LLVMObjectFile } else { LLVMCodeGenFileType::LLVMAssemblyFile }, &mut error, &mut out) != 0;
        let result = if failed {
            let why = CStr::from_ptr(error).to_string_lossy().into_owned();
            LLVMDisposeMessage(error);
            Err(format!("the backend for {triple} ({cpu}) refused the kernel: {why}"))
        } else {
            let start = LLVMGetBufferStart(out) as *const u8;
            let bytes = std::slice::from_raw_parts(start, LLVMGetBufferSize(out)).to_vec();
            LLVMDisposeMemoryBuffer(out);
            Ok(bytes)
        };
        LLVMDisposeTargetMachine(machine);
        LLVMDisposeModule(module);
        LLVMContextDispose(context);
        result
    }
}
