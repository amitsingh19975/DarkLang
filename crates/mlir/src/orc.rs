//! LLVM's ORCv2 `LLJIT`, used directly through `llvm-sys`.
//!
//! A module in the `llvm` dialect is translated by MLIR to LLVM IR in an LLVM context of its own, optimized with LLVM's
//! pass pipeline, and added to the JIT, which compiles a function when it is first looked up. Each call of [`OrcJit::add_module`]
//! owns its context, so modules can be translated and added from a background thread while others are looked up and
//! run: the `LLJIT` itself is thread safe.

use std::ffi::{CStr, CString, c_char};
use std::sync::Arc;

use dark_lang_adt::map::ConcurrentSet;
use llvm_sys::{
    LLVMAttributeFunctionIndex, LLVMLinkage,
    bit_reader::LLVMParseBitcodeInContext2,
    core::{
        LLVMContextCreate, LLVMContextDispose, LLVMCreateMemoryBufferWithMemoryRangeCopy,
        LLVMDisposeMemoryBuffer, LLVMDisposeMessage, LLVMDisposeModule, LLVMGetFirstFunction,
        LLVMGetNamedFunction, LLVMGetNextFunction, LLVMGetValueName2, LLVMIsDeclaration,
        LLVMRemoveStringAttributeAtIndex, LLVMSetDataLayout, LLVMSetLinkage, LLVMSetTarget,
    },
    error::{LLVMDisposeErrorMessage, LLVMErrorRef, LLVMGetErrorMessage},
    linker::LLVMLinkModules2,
    orc2::{
        LLVMJITEvaluatedSymbol, LLVMJITSymbolFlags, LLVMOrcAbsoluteSymbols, LLVMOrcCSymbolMapPair,
        LLVMOrcCreateDynamicLibrarySearchGeneratorForPath,
        LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess,
        LLVMOrcCreateNewThreadSafeContextFromLLVMContext, LLVMOrcCreateNewThreadSafeModule,
        LLVMOrcCreateStaticLibrarySearchGeneratorForPath, LLVMOrcDefinitionGeneratorRef,
        LLVMOrcDisposeMaterializationUnit, LLVMOrcDisposeThreadSafeContext,
        LLVMOrcJITDylibAddGenerator, LLVMOrcJITDylibDefine,
        lljit::{
            LLVMOrcDisposeLLJIT, LLVMOrcLLJITAddLLVMIRModule,
            LLVMOrcLLJITGetDataLayoutStr, LLVMOrcLLJITGetGlobalPrefix, LLVMOrcLLJITGetMainJITDylib,
            LLVMOrcLLJITGetObjLinkingLayer, LLVMOrcLLJITGetTripleString, LLVMOrcLLJITLookup,
            LLVMOrcLLJITMangleAndIntern, LLVMOrcLLJITRef,
        },
    },
    prelude::{LLVMContextRef, LLVMModuleRef},
    target::{
        LLVM_InitializeNativeAsmParser, LLVM_InitializeNativeAsmPrinter,
        LLVM_InitializeNativeTarget,
    },
    target_machine::{
        LLVMCodeGenOptLevel, LLVMCodeModel, LLVMCreateTargetMachine, LLVMDisposeTargetMachine,
        LLVMGetHostCPUFeatures, LLVMGetHostCPUName, LLVMGetTargetFromTriple, LLVMRelocMode,
        LLVMTargetMachineRef,
    },
    transforms::pass_builder::{
        LLVMCreatePassBuilderOptions, LLVMDisposePassBuilderOptions, LLVMRunPasses,
    },
};
use melior::ir::Module;

/// The text of what a module compiles to (see [`OrcJit::native_text`]).
pub struct NativeText {
    pub llvm: String,
    pub optimized: String,
    pub asm: String,
}

/// What the modes and purity of a function say, read off the lowered module: LLVM's attributes for its parameters and for the function.
struct Facts {
    name: String,
    /// `(argument, hints)`: the position in LLVM's argument list and the hints (`llvm.noalias`, ...) of the pointer there.
    pointers: Vec<(u32, Vec<String>)>,
    /// `(index, hints)`: LLVM attribute index (`0` = return value, `1..` = parameters) and value hints (`llvm.noundef`, `llvm.nonnull`).
    values: Vec<(u32, Vec<String>)>,
    /// `memory(...)`: `0` none, `1` reads through its arguments.
    memory: Option<u64>,
    /// `(index, bits, lower, upper)`: the `range` of the result (index 0) or of a parameter (1 and up).
    ranges: Vec<(u32, u32, u64, u64)>,
    /// Calling convention recorded by `dark.cc` (`"c"`, `"naked"`, `"win64"`, ...).
    cc: Option<String>,
    /// Tail-call policy recorded by `dark.tailcall` (`"tail"` or `"musttail"`).
    tailcall: Option<String>,
    /// Whether the MLIR `llvm.func` carried `sym_visibility = "private"`.
    private: bool,
}

fn facts_of(module: &Module) -> Vec<Facts> {
    use melior::ir::{
        BlockLike,
        attribute::{ArrayAttribute, IntegerAttribute, StringAttribute},
        operation::OperationLike,
    };
    let mut out = Vec::new();
    let body = module.body();
    let mut op = body.first_operation();
    while let Some(f) = op {
        op = f.next_in_block();
        if f.name().as_string_ref().as_str() != Ok("llvm.func") {
            continue;
        }
        let Some(name) = f
            .attribute("sym_name")
            .ok()
            .and_then(|a| StringAttribute::try_from(a).ok())
            .map(|s| s.value().to_owned())
        else {
            continue;
        };
        let memory = f
            .attribute("dark.memory")
            .ok()
            .and_then(|a| IntegerAttribute::try_from(a).ok())
            .and_then(|a| u64::try_from(a.value()).ok());
        let mut pointers = Vec::new();
        if let Some(list) = f
            .attribute("dark.pointer_hints")
            .ok()
            .and_then(|a| ArrayAttribute::try_from(a).ok())
        {
            for i in 0..list.len() {
                let Some(entry) = list
                    .element(i)
                    .ok()
                    .and_then(|e| ArrayAttribute::try_from(e).ok())
                else {
                    continue;
                };
                let Some(argument) = entry
                    .element(0)
                    .ok()
                    .and_then(|e| IntegerAttribute::try_from(e).ok())
                    .and_then(|a| u32::try_from(a.value()).ok())
                else {
                    continue;
                };
                let hints = (1..entry.len())
                    .filter_map(|j| {
                        entry
                            .element(j)
                            .ok()
                            .and_then(|e| StringAttribute::try_from(e).ok())
                            .map(|s| s.value().to_owned())
                    })
                    .collect();
                pointers.push((argument, hints));
            }
        }
        let mut values = Vec::new();
        if let Some(list) = f
            .attribute("dark.value_hints")
            .ok()
            .and_then(|a| ArrayAttribute::try_from(a).ok())
        {
            for i in 0..list.len() {
                let Some(entry) = list
                    .element(i)
                    .ok()
                    .and_then(|e| ArrayAttribute::try_from(e).ok())
                else {
                    continue;
                };
                let Some(index) = entry
                    .element(0)
                    .ok()
                    .and_then(|e| IntegerAttribute::try_from(e).ok())
                    .and_then(|a| u32::try_from(a.value()).ok())
                else {
                    continue;
                };
                let hints = (1..entry.len())
                    .filter_map(|j| {
                        entry
                            .element(j)
                            .ok()
                            .and_then(|e| StringAttribute::try_from(e).ok())
                            .map(|s| s.value().to_owned())
                    })
                    .collect();
                values.push((index, hints));
            }
        }
        let mut ranges = Vec::new();
        if let Some(list) = f.attribute("dark.range_hints").ok().and_then(|a| ArrayAttribute::try_from(a).ok()) {
            for i in 0..list.len() {
                let Some(entry) = list.element(i).ok().and_then(|e| ArrayAttribute::try_from(e).ok()) else { continue };
                let number = |j: usize| entry.element(j).ok().and_then(|e| IntegerAttribute::try_from(e).ok()).map(|a| a.value());
                if let (Some(index), Some(bits), Some(lower), Some(upper)) = (number(0), number(1), number(2), number(3)) {
                    if let (Ok(index), Ok(bits)) = (u32::try_from(index), u32::try_from(bits)) {
                        ranges.push((index, bits, lower as u64, upper as u64));
                    }
                }
            }
        }
        let cc = f
            .attribute("dark.cc")
            .ok()
            .and_then(|a| StringAttribute::try_from(a).ok())
            .map(|s| s.value().to_owned());
        let tailcall = f
            .attribute("dark.tailcall")
            .ok()
            .and_then(|a| StringAttribute::try_from(a).ok())
            .map(|s| s.value().to_owned());
        let private = f
            .attribute("sym_visibility")
            .ok()
            .and_then(|a| StringAttribute::try_from(a).ok())
            .is_some_and(|s| s.value() == "private");
        if memory.is_some()
            || !pointers.is_empty()
            || !values.is_empty()
            || !ranges.is_empty()
            || cc.is_some()
            || tailcall.is_some()
            || private
        {
            out.push(Facts {
                name,
                pointers,
                values,
                memory,
                ranges,
                cc,
                tailcall,
                private,
            });
        }
    }
    out
}

/// Puts the facts on the LLVM functions. MLIR drops the attributes of a memref parameter when it expands the descriptor and has no
/// constructor for `memory(...)`, so they are put on the LLVM function here.
///
/// Must run after [`set_dark_function_conventions`] so `swiftself` is attached only to functions lowered with `swiftcc`.
unsafe fn apply_facts(context: LLVMContextRef, ir: LLVMModuleRef, facts: &[Facts]) {
    use llvm_sys::core::{
        LLVMAddAttributeAtIndex, LLVMCreateEnumAttribute, LLVMGetEnumAttributeKindForName,
        LLVMGetFunctionCallConv, LLVMGetNamedFunction,
    };
    const SWIFT: u32 = llvm_sys::LLVMCallConv::LLVMSwiftCallConv as u32;
    let enumeration = |name: &str, value: u64| {
        // SAFETY: `name` is valid for the length given
        let kind =
            unsafe { LLVMGetEnumAttributeKindForName(name.as_ptr() as *const c_char, name.len()) };
        (kind != 0).then(|| unsafe { LLVMCreateEnumAttribute(context, kind, value) })
    };
    for fact in facts {
        let Ok(name) = CString::new(fact.name.as_str()) else {
            continue;
        };
        let function = unsafe { LLVMGetNamedFunction(ir, name.as_ptr()) };
        if function.is_null() {
            continue;
        }
        let is_swift = unsafe { LLVMGetFunctionCallConv(function) } == SWIFT;
        for (argument, hints) in &fact.pointers {
            for hint in hints {
                // LLVM 22 spells `nocapture` as `captures(none)`
                let attribute = match hint.as_str() {
                    "llvm.noalias" => enumeration("noalias", 0),
                    "llvm.readonly" => enumeration("readonly", 0),
                    "llvm.writeonly" => enumeration("writeonly", 0),
                    "llvm.nocapture" => {
                        enumeration("captures", 0).or_else(|| enumeration("nocapture", 0))
                    }
                    "llvm.nonnull" => enumeration("nonnull", 0),
                    "llvm.noundef" => enumeration("noundef", 0),
                    // `swiftself` is only valid on `swiftcc` functions; internal `fastcc` functions and
                    // targets without `swiftcc` keep `%ctx` as an ordinary pointer argument so LLVM's
                    // `DeadArgElim` and target lowering handle it cleanly.
                    "llvm.swiftself" if is_swift => enumeration("swiftself", 0),
                    s if let Some(n) = s
                        .strip_prefix("llvm.dereferenceable=")
                        .and_then(|v| v.parse::<u64>().ok())
                        .filter(|&n| n > 0) =>
                    {
                        enumeration("dereferenceable", n)
                    }
                    s if let Some(a) = s
                        .strip_prefix("llvm.align=")
                        .and_then(|v| v.parse::<u64>().ok())
                        .filter(|&a| a.is_power_of_two()) =>
                    {
                        enumeration("align", a)
                    }
                    _ => None,
                };
                if let Some(attribute) = attribute {
                    unsafe { LLVMAddAttributeAtIndex(function, argument + 1, attribute) };
                }
            }
        }
        for (index, hints) in &fact.values {
            for hint in hints {
                let attribute = match hint.as_str() {
                    "llvm.nonnull" => enumeration("nonnull", 0),
                    "llvm.noundef" => enumeration("noundef", 0),
                    "llvm.noalias" => enumeration("noalias", 0),
                    s if let Some(n) = s
                        .strip_prefix("llvm.dereferenceable=")
                        .and_then(|v| v.parse::<u64>().ok())
                        .filter(|&n| n > 0) =>
                    {
                        enumeration("dereferenceable", n)
                    }
                    s if let Some(a) = s
                        .strip_prefix("llvm.align=")
                        .and_then(|v| v.parse::<u64>().ok())
                        .filter(|&a| a.is_power_of_two()) =>
                    {
                        enumeration("align", a)
                    }
                    _ => None,
                };
                if let Some(attribute) = attribute {
                    unsafe { LLVMAddAttributeAtIndex(function, *index, attribute) };
                }
            }
        }
        for &(index, bits, lower, upper) in &fact.ranges {
            // SAFETY: `name` is valid for the length given; one word holds a width of up to 64 bits
            let kind = unsafe { llvm_sys::core::LLVMGetEnumAttributeKindForName(c"range".as_ptr(), 5) };
            if kind != 0 {
                let attribute = unsafe { llvm_sys::core::LLVMCreateConstantRangeAttribute(context, kind, bits, &lower, &upper) };
                unsafe { LLVMAddAttributeAtIndex(function, index, attribute) };
            }
        }
        if let Some(effects) = fact.memory {
            unsafe { dark_llvm_set_memory_effects(function, effects as u32) };
        }
        if fact.cc.as_deref() == Some("naked") {
            for attr_name in ["naked", "noinline"] {
                if let Some(attribute) = enumeration(attr_name, 0) {
                    unsafe {
                        LLVMAddAttributeAtIndex(
                            function,
                            llvm_sys::LLVMAttributeFunctionIndex,
                            attribute,
                        )
                    };
                }
            }
        }
    }
}

/// Every function keeps a frame pointer so native stacks can be walked by the heap report and debugger backtraces.
/// Skips `naked` functions, which must have no prologue or epilogue.
/// Rewrites references to external `thread_local` globals in a JIT LLVM module into calls to
/// `@__dark_jit_tls_addr(i64 runtime_ptr, i32 data_id) -> ptr` so JIT and VM tiers share exact
/// per-thread storage addresses in [`dark_lang_common::runtime::Runtime`].
unsafe fn lower_jit_thread_locals(
    context: LLVMContextRef,
    ir: LLVMModuleRef,
    tls_globals: &std::sync::Mutex<std::collections::HashMap<String, (usize, u32)>>,
) {
    use llvm_sys::core::{
        LLVMAddFunction, LLVMBuildCall2, LLVMConstInt, LLVMCreateBuilderInContext,
        LLVMDeleteGlobal, LLVMDisposeBuilder, LLVMFunctionType, LLVMGetEntryBasicBlock,
        LLVMGetFirstBasicBlock, LLVMGetFirstFunction, LLVMGetFirstGlobal,
        LLVMGetFirstInstruction, LLVMGetNamedFunction, LLVMGetNextBasicBlock,
        LLVMGetNextFunction, LLVMGetNextGlobal, LLVMGetNextInstruction, LLVMGetNumOperands,
        LLVMGetOperand, LLVMGetValueName2, LLVMInt32TypeInContext, LLVMInt64TypeInContext,
        LLVMIsDeclaration, LLVMIsThreadLocal, LLVMPointerTypeInContext,
        LLVMPositionBuilderBefore, LLVMSetOperand,
    };
    let map = tls_globals.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if map.is_empty() {
        return;
    }
    unsafe {
        let mut to_rewrite: Vec<(llvm_sys::prelude::LLVMValueRef, usize, u32)> = Vec::new();
        let mut g = LLVMGetFirstGlobal(ir);
        while !g.is_null() {
            let next = LLVMGetNextGlobal(g);
            if LLVMIsThreadLocal(g) != 0 {
                let mut len = 0usize;
                let ptr = LLVMGetValueName2(g, &mut len);
                if !ptr.is_null() && len > 0 {
                    let name = std::str::from_utf8(std::slice::from_raw_parts(ptr as *const u8, len)).unwrap_or("");
                    if let Some(&(rt_ptr, data_id)) = map.get(name) {
                        to_rewrite.push((g, rt_ptr, data_id));
                    }
                }
            }
            g = next;
        }
        if to_rewrite.is_empty() {
            return;
        }
        let i64_ty = LLVMInt64TypeInContext(context);
        let i32_ty = LLVMInt32TypeInContext(context);
        let ptr_ty = LLVMPointerTypeInContext(context, 0);
        let mut param_tys = [i64_ty, i32_ty];
        let fn_ty = LLVMFunctionType(ptr_ty, param_tys.as_mut_ptr(), 2, 0);
        let helper_name = c"__dark_jit_tls_addr";
        let mut helper = LLVMGetNamedFunction(ir, helper_name.as_ptr());
        if helper.is_null() {
            helper = LLVMAddFunction(ir, helper_name.as_ptr(), fn_ty);
        }
        let builder = LLVMCreateBuilderInContext(context);

        let mut func = LLVMGetFirstFunction(ir);
        while !func.is_null() {
            if LLVMIsDeclaration(func) == 0 {
                let entry_bb = LLVMGetEntryBasicBlock(func);
                let first_inst = LLVMGetFirstInstruction(entry_bb);
                let mut cached_calls: Vec<Option<llvm_sys::prelude::LLVMValueRef>> = vec![None; to_rewrite.len()];
                let mut bb = LLVMGetFirstBasicBlock(func);
                while !bb.is_null() {
                    let mut inst = LLVMGetFirstInstruction(bb);
                    while !inst.is_null() {
                        let n_ops = LLVMGetNumOperands(inst);
                        for i in 0..n_ops {
                            let op = LLVMGetOperand(inst, i as u32);
                            if let Some(idx) = to_rewrite.iter().position(|&(gv, _, _)| gv == op) {
                                let call_val = if let Some(c) = cached_calls[idx] {
                                    c
                                } else {
                                    let (_, rt_ptr, data_id) = to_rewrite[idx];
                                    LLVMPositionBuilderBefore(builder, first_inst);
                                    let mut args = [
                                        LLVMConstInt(i64_ty, rt_ptr as u64, 0),
                                        LLVMConstInt(i32_ty, u64::from(data_id), 0),
                                    ];
                                    let c = LLVMBuildCall2(
                                        builder,
                                        fn_ty,
                                        helper,
                                        args.as_mut_ptr(),
                                        2,
                                        c"tls".as_ptr(),
                                    );
                                    cached_calls[idx] = Some(c);
                                    c
                                };
                                LLVMSetOperand(inst, i as u32, call_val);
                            }
                        }
                        inst = LLVMGetNextInstruction(inst);
                    }
                    bb = LLVMGetNextBasicBlock(bb);
                }
            }
            func = LLVMGetNextFunction(func);
        }

        LLVMDisposeBuilder(builder);
        for (gv, _, _) in to_rewrite {
            LLVMDeleteGlobal(gv);
        }
    }
}

pub(crate) unsafe fn keep_frame_pointers(context: LLVMContextRef, ir: LLVMModuleRef) {
    use llvm_sys::core::{
        LLVMAddAttributeAtIndex, LLVMCreateStringAttribute, LLVMGetEnumAttributeAtIndex,
        LLVMGetEnumAttributeKindForName, LLVMGetFirstFunction, LLVMGetNextFunction,
    };
    // SAFETY: the module and the context are the caller's, alive for the call
    unsafe {
        let naked_kind = LLVMGetEnumAttributeKindForName(c"naked".as_ptr(), 5);
        let attribute = LLVMCreateStringAttribute(
            context,
            c"frame-pointer".as_ptr(),
            13,
            c"non-leaf".as_ptr(),
            8,
        );
        let mut function = LLVMGetFirstFunction(ir);
        while !function.is_null() {
            let is_naked = naked_kind != 0
                && !LLVMGetEnumAttributeAtIndex(
                    function,
                    llvm_sys::LLVMAttributeFunctionIndex,
                    naked_kind,
                )
                .is_null();
            if !is_naked {
                LLVMAddAttributeAtIndex(function, llvm_sys::LLVMAttributeFunctionIndex, attribute);
            }
            function = LLVMGetNextFunction(function);
        }
    }
}

/// On hosts whose scalable vectors use SME streaming mode (Apple Silicon), mark any function
/// referencing scalable vectors with `aarch64_pstate_sm_body` and SME/SVE target features.
pub(crate) unsafe fn mark_streaming(context: LLVMContextRef, ir: LLVMModuleRef) {
    use llvm_sys::LLVMTypeKind::LLVMScalableVectorTypeKind;
    use llvm_sys::core::{
        LLVMAddAttributeAtIndex, LLVMCountParams, LLVMCreateStringAttribute,
        LLVMGetFirstBasicBlock, LLVMGetFirstFunction, LLVMGetFirstInstruction,
        LLVMGetNextBasicBlock, LLVMGetNextFunction, LLVMGetNextInstruction, LLVMGetNumOperands,
        LLVMGetOperand, LLVMGetParam, LLVMGetReturnType, LLVMGetTypeKind, LLVMGlobalGetValueType,
        LLVMTypeOf,
    };
    if !dark_lang_dil::vm::memory::streaming_sve() {
        return;
    }
    let target = unsafe {
        let raw = llvm_sys::core::LLVMGetTarget(ir);
        if raw.is_null() {
            ""
        } else {
            CStr::from_ptr(raw).to_str().unwrap_or("")
        }
    };
    if !target.is_empty() && !target.starts_with("aarch64") && !target.starts_with("arm64") {
        return;
    }
    let scalable = |t: llvm_sys::prelude::LLVMTypeRef| unsafe {
        LLVMGetTypeKind(t) == LLVMScalableVectorTypeKind
    };
    let mut function = unsafe { LLVMGetFirstFunction(ir) };
    while !function.is_null() {
        let mut found = false;
        unsafe {
            let function_type = LLVMGlobalGetValueType(function);
            found |= scalable(LLVMGetReturnType(function_type));
            for i in 0..LLVMCountParams(function) {
                found |= scalable(LLVMTypeOf(LLVMGetParam(function, i)));
            }
            let mut block = LLVMGetFirstBasicBlock(function);
            while !block.is_null() && !found {
                let mut instruction = LLVMGetFirstInstruction(block);
                while !instruction.is_null() && !found {
                    found |= scalable(LLVMTypeOf(instruction));
                    if !llvm_sys::core::LLVMIsACallInst(instruction).is_null() {
                        let callee = llvm_sys::core::LLVMGetCalledValue(instruction);
                        if !callee.is_null() {
                            let mut len = 0usize;
                            let ptr = llvm_sys::core::LLVMGetValueName2(callee, &mut len);
                            if !ptr.is_null() && len >= 11 {
                                let name = std::slice::from_raw_parts(ptr as *const u8, len);
                                if name.starts_with(b"llvm.vscale") {
                                    found = true;
                                }
                            }
                        }
                    }
                    for k in 0..LLVMGetNumOperands(instruction).max(0) as u32 {
                        found |= scalable(LLVMTypeOf(LLVMGetOperand(instruction, k)));
                    }
                    instruction = LLVMGetNextInstruction(instruction);
                }
                block = LLVMGetNextBasicBlock(block);
            }
            if found {
                // Skip adding `aarch64_pstate_sm_body` if the function already declared an explicit
                // SME streaming mode attribute (`aarch64_pstate_sm_enabled` or `aarch64_pstate_sm_body`).
                let has_sm = |attr: &str| {
                    !llvm_sys::core::LLVMGetStringAttributeAtIndex(
                        function,
                        llvm_sys::LLVMAttributeFunctionIndex,
                        attr.as_ptr() as *const c_char,
                        attr.len() as u32,
                    )
                    .is_null()
                };
                if !has_sm("aarch64_pstate_sm_enabled") && !has_sm("aarch64_pstate_sm_body") {
                    // (a string attribute, written `"aarch64_pstate_sm_body"` in IR)
                    let name = "aarch64_pstate_sm_body";
                    LLVMAddAttributeAtIndex(
                        function,
                        llvm_sys::LLVMAttributeFunctionIndex,
                        LLVMCreateStringAttribute(
                            context,
                            name.as_ptr() as *const c_char,
                            name.len() as u32,
                            std::ptr::null(),
                            0,
                        ),
                    );
                }
                let (key, value) = ("target-features", "+sme,+sve,+sve2,+neon,+fp-armv8");
                LLVMAddAttributeAtIndex(
                    function,
                    llvm_sys::LLVMAttributeFunctionIndex,
                    LLVMCreateStringAttribute(
                        context,
                        key.as_ptr() as *const c_char,
                        key.len() as u32,
                        value.as_ptr() as *const c_char,
                        value.len() as u32,
                    ),
                );
            }
        }
        function = unsafe { LLVMGetNextFunction(function) };
    }
}

/// Whether `ir`'s target architecture supports LLVM's `swiftcc` + `swiftself` calling convention.
/// Falls back cleanly to `ccc` on targets without `swiftcc` (e.g. embedded/GPU targets).
unsafe fn supports_swiftcc(ir: LLVMModuleRef) -> bool {
    let target = unsafe {
        let raw = llvm_sys::core::LLVMGetTarget(ir);
        if raw.is_null() {
            ""
        } else {
            CStr::from_ptr(raw).to_str().unwrap_or("")
        }
    };
    if target.is_empty() {
        return cfg!(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "powerpc64",
            target_arch = "s390x",
            target_arch = "wasm32",
            target_arch = "wasm64",
        ));
    }
    [
        "x86_64",
        "amd64",
        "aarch64",
        "arm64",
        "arm",
        "thumb",
        "riscv32",
        "riscv64",
        "powerpc64",
        "ppc64",
        "s390x",
        "wasm32",
        "wasm64",
    ]
    .iter()
    .any(|prefix| target.starts_with(prefix))
}

/// External Dark calling convention for `ir`'s target: `swiftcc` when supported, else `ccc`.
unsafe fn dark_external_cc(ir: LLVMModuleRef) -> u32 {
    use llvm_sys::LLVMCallConv;
    if unsafe { supports_swiftcc(ir) } {
        LLVMCallConv::LLVMSwiftCallConv as u32
    } else {
        LLVMCallConv::LLVMCCallConv as u32
    }
}

/// Whether every use of `function` in the module is a direct call/invoke callee (i.e. its address is
/// never taken for indirect calls, vtables, or data storage).
unsafe fn is_direct_only(function: llvm_sys::prelude::LLVMValueRef) -> bool {
    use llvm_sys::core::{
        LLVMGetCalledValue, LLVMGetFirstUse, LLVMGetNextUse, LLVMGetNumArgOperands,
        LLVMGetOperand, LLVMGetUser, LLVMIsACallInst, LLVMIsAInvokeInst,
    };
    unsafe {
        let mut use_ref = LLVMGetFirstUse(function);
        while !use_ref.is_null() {
            let user = LLVMGetUser(use_ref);
            let is_call = !LLVMIsACallInst(user).is_null() || !LLVMIsAInvokeInst(user).is_null();
            if !is_call || LLVMGetCalledValue(user) != function {
                return false;
            }
            // If `function` is also passed as a data argument to the call, its address is taken.
            let num_args = LLVMGetNumArgOperands(user);
            for i in 0..num_args {
                if LLVMGetOperand(user, i) == function {
                    return false;
                }
            }
            use_ref = LLVMGetNextUse(use_ref);
        }
        true
    }
}

/// Maps a Dark/DIL calling convention name to LLVM's calling convention number for `ir`'s target.
unsafe fn llvm_call_conv(cc: &str, ir: LLVMModuleRef) -> u32 {
    use llvm_sys::LLVMCallConv;
    let target = unsafe {
        let raw = llvm_sys::core::LLVMGetTarget(ir);
        if raw.is_null() {
            ""
        } else {
            CStr::from_ptr(raw).to_str().unwrap_or("")
        }
    };
    let is_x86_64 = if target.is_empty() {
        cfg!(target_arch = "x86_64")
    } else {
        target.starts_with("x86_64") || target.starts_with("amd64")
    };
    match cc {
        "dark" | "swift" => unsafe { dark_external_cc(ir) },
        "fast" => LLVMCallConv::LLVMFastCallConv as u32,
        "c" | "naked" | "cdecl" | "aapcs64" => LLVMCallConv::LLVMCCallConv as u32,
        "win64" | "gnuw64" => LLVMCallConv::LLVMWin64CallConv as u32,
        "sysv" | "unix64" => {
            if is_x86_64 {
                LLVMCallConv::LLVMX8664SysVCallConv as u32
            } else {
                LLVMCallConv::LLVMCCallConv as u32
            }
        }
        "stdcall" => LLVMCallConv::LLVMX86StdcallCallConv as u32,
        "fastcall" => LLVMCallConv::LLVMX86FastcallCallConv as u32,
        "thiscall" => LLVMCallConv::LLVMX86ThisCallCallConv as u32,
        "vfp" => LLVMCallConv::LLVMARMAAPCSVFPCallConv as u32,
        _ => LLVMCallConv::LLVMCCallConv as u32,
    }
}

/// Phase 1 of the `dark` calling convention (see `asm.md`): sets every function's LLVM calling convention.
///
/// - Public/exported or address-taken Dark definitions use `swiftcc` (`ccc` fallback on unsupported targets).
/// - Internal/private Dark definitions whose address is not taken use `fastcc` so LLVM optimizes freely
///   (`DeadArgElim`, `ArgumentPromotion`, SROA, TCO, IPRA).
/// - `$boxed` entries and declarations (libc, runtime helpers, archives) stay C unless they name a platform CC.
unsafe fn set_dark_function_conventions(ir: LLVMModuleRef, facts: &[Facts]) {
    use llvm_sys::LLVMLinkage;
    use llvm_sys::core::{
        LLVMCountBasicBlocks, LLVMGetFirstFunction, LLVMGetLinkage, LLVMGetNextFunction,
        LLVMGetValueName2, LLVMSetFunctionCallConv, LLVMSetLinkage,
    };
    const FAST: u32 = llvm_sys::LLVMCallConv::LLVMFastCallConv as u32;
    let ext_cc = unsafe { dark_external_cc(ir) };
    let explicit: std::collections::HashMap<&str, &str> = facts
        .iter()
        .filter_map(|f| f.cc.as_deref().map(|cc| (f.name.as_str(), cc)))
        .collect();
    let privates: std::collections::HashSet<&str> = facts
        .iter()
        .filter(|f| f.private)
        .map(|f| f.name.as_str())
        .collect();
    // SAFETY: the module is the caller's, alive for the call
    unsafe {
        let mut function = LLVMGetFirstFunction(ir);
        while !function.is_null() {
            let mut len = 0;
            let raw_name = LLVMGetValueName2(function, &mut len);
            let name_bytes = std::slice::from_raw_parts(raw_name as *const u8, len);
            let is_boxed = name_bytes.ends_with(b"$boxed");
            if !is_boxed {
                let name = std::str::from_utf8(name_bytes).unwrap_or("");
                let defined = LLVMCountBasicBlocks(function) > 0;
                let is_private = defined
                    && (privates.contains(name)
                        || matches!(
                            LLVMGetLinkage(function),
                            LLVMLinkage::LLVMInternalLinkage | LLVMLinkage::LLVMPrivateLinkage
                        ));
                if is_private {
                    LLVMSetLinkage(function, LLVMLinkage::LLVMInternalLinkage);
                }
                match explicit.get(name).copied() {
                    Some("dark") | None if defined => {
                        let cc = if is_private && is_direct_only(function) {
                            FAST
                        } else {
                            ext_cc
                        };
                        LLVMSetFunctionCallConv(function, cc);
                    }
                    Some(cc) if defined || cc != "dark" => {
                        LLVMSetFunctionCallConv(function, llvm_call_conv(cc, ir));
                    }
                    _ => {}
                }
            }
            function = LLVMGetNextFunction(function);
        }
    }
}

/// Phase 2 of the `dark` calling convention: aligns every `call`/`invoke` instruction with its callee's
/// calling convention (and propagates `swiftself` from `swiftcc` callee parameters onto matching call-site
/// arguments). Indirect calls use the external Dark convention (`swiftcc`, matching address-taken Dark functions).
unsafe fn propagate_call_conventions(context: LLVMContextRef, ir: LLVMModuleRef) {
    use llvm_sys::core::{
        LLVMAddCallSiteAttribute, LLVMCountParams, LLVMCreateEnumAttribute, LLVMGetCalledValue,
        LLVMGetEnumAttributeAtIndex, LLVMGetEnumAttributeKindForName, LLVMGetFirstBasicBlock,
        LLVMGetFirstFunction, LLVMGetFirstInstruction, LLVMGetFunctionCallConv,
        LLVMGetInstructionOpcode, LLVMGetNextBasicBlock, LLVMGetNextFunction,
        LLVMGetNextInstruction, LLVMGetNumArgOperands, LLVMIsAFunction, LLVMIsAInlineAsm,
        LLVMSetInstructionCallConv,
    };
    const SWIFT: u32 = llvm_sys::LLVMCallConv::LLVMSwiftCallConv as u32;
    let ext_cc = unsafe { dark_external_cc(ir) };
    let swiftself_kind = unsafe { LLVMGetEnumAttributeKindForName(c"swiftself".as_ptr(), 9) };
    // SAFETY: the module is the caller's, alive for the call
    unsafe {
        let mut function = LLVMGetFirstFunction(ir);
        while !function.is_null() {
            let mut block = LLVMGetFirstBasicBlock(function);
            while !block.is_null() {
                let mut instruction = LLVMGetFirstInstruction(block);
                while !instruction.is_null() {
                    let opcode = LLVMGetInstructionOpcode(instruction);
                    if matches!(opcode, llvm_sys::LLVMOpcode::LLVMCall | llvm_sys::LLVMOpcode::LLVMInvoke) {
                        let callee = LLVMGetCalledValue(instruction);
                        if !LLVMIsAFunction(callee).is_null() {
                            let cc = LLVMGetFunctionCallConv(callee);
                            LLVMSetInstructionCallConv(instruction, cc);
                            if cc == SWIFT && swiftself_kind != 0 {
                                let n = LLVMCountParams(callee).min(LLVMGetNumArgOperands(instruction));
                                for i in 0..n {
                                    if !LLVMGetEnumAttributeAtIndex(callee, i + 1, swiftself_kind).is_null() {
                                        let attr = LLVMCreateEnumAttribute(context, swiftself_kind, 0);
                                        LLVMAddCallSiteAttribute(instruction, i + 1, attr);
                                    }
                                }
                            }
                        } else if LLVMIsAInlineAsm(callee).is_null() {
                            LLVMSetInstructionCallConv(instruction, ext_cc);
                        }
                    }
                    instruction = LLVMGetNextInstruction(instruction);
                }
                block = LLVMGetNextBasicBlock(block);
            }
            function = LLVMGetNextFunction(function);
        }
    }
}

/// Translates `module` (in the `llvm` dialect) to LLVM IR in a context of its own, with the facts of its functions on them.
pub(crate) fn translate(module: &Module) -> Result<(LLVMContextRef, LLVMModuleRef), String> {
    unsafe {
        let context: LLVMContextRef = LLVMContextCreate();
        let ir: LLVMModuleRef =
            mlir_sys::mlirTranslateModuleToLLVMIR(module.as_operation().to_raw(), context as _)
                as LLVMModuleRef;
        if ir.is_null() {
            LLVMContextDispose(context);
            return Err(
                "MLIR could not translate the module to LLVM IR (is every op in the llvm dialect?)"
                    .into(),
            );
        }
        let facts = facts_of(module);
        set_dark_function_conventions(ir, &facts);
        apply_facts(context, ir, &facts);
        propagate_call_conventions(context, ir);
        mark_unnamed_addr_and_tail_calls(ir, &facts);
        mark_streaming(context, ir);
        Ok((context, ir))
    }
}

/// Marks immutable initialized globals with `unnamed_addr` (so LLVM ConstantMerge / ICF can fold
/// identical string/table/vtable constants) and marks forwarding `call; ret` pairs in thunks and
/// `tco` / `@tailcall`-annotated functions as `tail` or `musttail` calls for LLVM sibling-call elimination.
unsafe fn mark_unnamed_addr_and_tail_calls(ir: LLVMModuleRef, facts: &[Facts]) {
    use llvm_sys::{
        LLVMLinkage, LLVMOpcode, LLVMTailCallKind, LLVMUnnamedAddr,
        core::{
            LLVMGetBasicBlockTerminator, LLVMGetCalledFunctionType, LLVMGetCalledValue,
            LLVMGetFirstBasicBlock, LLVMGetFirstFunction, LLVMGetFirstGlobal,
            LLVMGetFirstInstruction, LLVMGetFunctionCallConv, LLVMGetInitializer,
            LLVMGetInstructionCallConv, LLVMGetInstructionOpcode, LLVMGetLinkage,
            LLVMGetNextBasicBlock, LLVMGetNextFunction, LLVMGetNextGlobal,
            LLVMGetNextInstruction, LLVMGetNumOperands, LLVMGetOperand,
            LLVMGetPreviousInstruction, LLVMGetReturnType, LLVMGetUnnamedAddress,
            LLVMGlobalGetValueType, LLVMIsAAllocaInst, LLVMIsACallInst, LLVMIsAInlineAsm,
            LLVMIsFunctionVarArg, LLVMIsGlobalConstant, LLVMIsTailCall, LLVMSetTailCall,
            LLVMSetTailCallKind, LLVMSetUnnamedAddress,
        },
    };
    let tail_by_name: std::collections::HashMap<&str, &str> = facts
        .iter()
        .filter_map(|f| f.tailcall.as_deref().map(|tc| (f.name.as_str(), tc)))
        .collect();
    unsafe {
        let mut g = LLVMGetFirstGlobal(ir);
        while !g.is_null() {
            if LLVMIsGlobalConstant(g) != 0
                && !LLVMGetInitializer(g).is_null()
                && LLVMGetUnnamedAddress(g) == LLVMUnnamedAddr::LLVMNoUnnamedAddr
            {
                let ua = match LLVMGetLinkage(g) {
                    LLVMLinkage::LLVMInternalLinkage | LLVMLinkage::LLVMPrivateLinkage => {
                        LLVMUnnamedAddr::LLVMGlobalUnnamedAddr
                    }
                    _ => LLVMUnnamedAddr::LLVMLocalUnnamedAddr,
                };
                LLVMSetUnnamedAddress(g, ua);
            }
            g = LLVMGetNextGlobal(g);
        }

        let mut func = LLVMGetFirstFunction(ir);
        while !func.is_null() {
            let mut name_len = 0usize;
            let name_ptr = llvm_sys::core::LLVMGetValueName2(func, &mut name_len);
            let fn_name = if !name_ptr.is_null() && name_len > 0 {
                let slice = std::slice::from_raw_parts(name_ptr as *const u8, name_len);
                std::str::from_utf8(slice).ok()
            } else {
                None
            };
            let is_thunk = fn_name.is_some_and(|n| {
                n.starts_with("dyn_thunk$")
                    || n.starts_with("fnwrap$")
                    || n.starts_with("fncwrap$")
                    || n.contains("$thunk")
            });
            let tail_kind = fn_name
                .and_then(|n| tail_by_name.get(n).copied())
                .or(if is_thunk { Some("tail") } else { None });
            let Some(tail_kind) = tail_kind else {
                func = LLVMGetNextFunction(func);
                continue;
            };
            let mut has_alloca = false;
            let mut bb = LLVMGetFirstBasicBlock(func);
            while !bb.is_null() && !has_alloca {
                let mut inst = LLVMGetFirstInstruction(bb);
                while !inst.is_null() {
                    if !LLVMIsAAllocaInst(inst).is_null() {
                        has_alloca = true;
                        break;
                    }
                    inst = LLVMGetNextInstruction(inst);
                }
                bb = LLVMGetNextBasicBlock(bb);
            }
            if !has_alloca {
                let fn_cc = LLVMGetFunctionCallConv(func);
                let fn_ty = LLVMGlobalGetValueType(func);
                let fn_ret_ty = LLVMGetReturnType(fn_ty);
                let fn_vararg = LLVMIsFunctionVarArg(fn_ty) != 0;
                let mut bb = LLVMGetFirstBasicBlock(func);
                while !bb.is_null() {
                    let term = LLVMGetBasicBlockTerminator(bb);
                    if !term.is_null() && LLVMGetInstructionOpcode(term) == LLVMOpcode::LLVMRet {
                        let prev = LLVMGetPreviousInstruction(term);
                        if !prev.is_null()
                            && !LLVMIsACallInst(prev).is_null()
                            && LLVMIsTailCall(prev) == 0
                            && LLVMIsAInlineAsm(LLVMGetCalledValue(prev)).is_null()
                        {
                            let nops = LLVMGetNumOperands(term);
                            if nops == 0 || (nops == 1 && LLVMGetOperand(term, 0) == prev) {
                                if tail_kind == "musttail" {
                                    let callee_ty = LLVMGetCalledFunctionType(prev);
                                    let same_cc = LLVMGetInstructionCallConv(prev) == fn_cc;
                                    let same_ret = !callee_ty.is_null()
                                        && LLVMGetReturnType(callee_ty) == fn_ret_ty;
                                    let callee_vararg = !callee_ty.is_null()
                                        && LLVMIsFunctionVarArg(callee_ty) != 0;
                                    if same_cc && same_ret && !fn_vararg && !callee_vararg {
                                        LLVMSetTailCallKind(
                                            prev,
                                            LLVMTailCallKind::LLVMTailCallKindMustTail,
                                        );
                                    } else {
                                        LLVMSetTailCall(prev, 1);
                                    }
                                } else {
                                    LLVMSetTailCall(prev, 1);
                                }
                            }
                        }
                    }
                    bb = LLVMGetNextBasicBlock(bb);
                }
            }
            func = LLVMGetNextFunction(func);
        }
    }
}

/// The LLVM IR a module in the `llvm` dialect translates to, as text (what the JIT compiles).
pub fn llvm_ir(module: &Module) -> Result<String, String> {
    let (context, ir) = translate(module)?;
    unsafe {
        let text = llvm_sys::core::LLVMPrintModuleToString(ir);
        let out = CStr::from_ptr(text).to_string_lossy().into_owned();
        LLVMDisposeMessage(text);
        LLVMDisposeModule(ir);
        LLVMContextDispose(context);
        Ok(out)
    }
}

unsafe extern "C" {
    // `shim/lljit.cpp`: what LLVM's C API lacks. Errors are malloc'd messages (null on success).
    fn dark_lljit_create(orc_rt: *const c_char, out: *mut *mut std::ffi::c_void) -> *mut c_char;
    fn dark_lljit_initialize(jit: *mut std::ffi::c_void) -> *mut c_char;
    fn dark_lljit_deinitialize(jit: *mut std::ffi::c_void) -> *mut c_char;
    fn dark_lljit_enable_debugger(jit: *mut std::ffi::c_void) -> *mut c_char;
    fn dark_llvm_mark_quick(module: LLVMModuleRef);
    fn dark_llvm_set_memory_effects(function: llvm_sys::prelude::LLVMValueRef, kind: u32);
    fn free(p: *mut std::ffi::c_void);
}

fn shim_message(error: *mut c_char) -> String {
    // SAFETY: the shim returns a malloc'd NUL-terminated string
    unsafe {
        let text = CStr::from_ptr(error).to_string_lossy().into_owned();
        free(error as *mut _);
        text
    }
}

fn find_clang_archive(env_var: &str, matches: impl Fn(&str) -> bool) -> Option<String> {
    if let Ok(path) = std::env::var(env_var) {
        return Some(path);
    }
    let prefix =
        std::env::var("LLVM_SYS_221_PREFIX").unwrap_or_else(|_| "/opt/homebrew/opt/llvm".into());
    for version in std::fs::read_dir(format!("{prefix}/lib/clang"))
        .ok()?
        .flatten()
    {
        for os in std::fs::read_dir(version.path().join("lib"))
            .ok()?
            .flatten()
        {
            for file in std::fs::read_dir(os.path()).ok()?.flatten() {
                let name = file.file_name().to_string_lossy().into_owned();
                if matches(&name) {
                    return Some(file.path().to_string_lossy().into_owned());
                }
            }
        }
    }
    None
}

/// The ORC runtime archive the platform needs: `DARK_ORC_RT`, or the one in the LLVM install's clang resource directory.
pub fn find_orc_runtime() -> Option<String> {
    find_clang_archive("DARK_ORC_RT", |name| {
        name.contains("orc") && name.ends_with(".a") && !name.contains("iossim")
    })
}

/// The compiler runtime archive of the LLVM install (`libclang_rt.osx.a`, `libclang_rt.builtins-<arch>.a`): the soft-float and integer routines
/// (`__addtf3` for `f128`, `__multi3`, ...) that generated code calls when the hardware has no instruction. `DARK_BUILTINS` overrides.
pub fn find_builtins() -> Option<String> {
    find_clang_archive("DARK_BUILTINS", |name| {
        name.ends_with(".a")
            && (name == "libclang_rt.osx.a" || name.starts_with("libclang_rt.builtins"))
    })
}

fn cached_builtins_path() -> Option<&'static str> {
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PATH.get_or_init(find_builtins).as_deref()
}

/// Link-Time Optimization pipeline mode for LLVM's New Pass Manager.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LtoMode {
    /// Standard per-module optimization pipeline (`default<O{level}>`).
    #[default]
    None,
    /// ThinLTO optimization pipeline (`thinlto<O{level}>`).
    Thin,
    /// Full whole-program LTO optimization pipeline (`lto<O{level}>`).
    Full,
}

impl LtoMode {
    /// Reads `DARK_LTO` (`thin` or `full`, case-insensitive); defaults to [`LtoMode::None`].
    pub fn from_env() -> Self {
        match std::env::var("DARK_LTO")
            .ok()
            .as_deref()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("thin") => LtoMode::Thin,
            Some("full") | Some("lto") => LtoMode::Full,
            _ => LtoMode::None,
        }
    }
}

/// LLVM New Pass Manager pipeline string for optimization level `level` (0..=3) and [`LtoMode`].
/// At O3 (`--release`), runs `mergefunc` after the main pipeline to deduplicate identical
/// monomorphized generic instantiations, vtable thunks, and closure wrappers.
pub fn llvm_pass_pipeline_with_lto(level: u8, lto: LtoMode) -> CString {
    let clamped = level.min(3);
    let base = match (lto, clamped) {
        (LtoMode::None, _) | (_, 0) => format!("default<O{clamped}>"),
        (LtoMode::Thin, _) => format!("thinlto<O{clamped}>"),
        (LtoMode::Full, _) => format!("lto<O{clamped}>"),
    };
    if clamped >= 3 {
        CString::new(format!("{base},mergefunc")).expect("no nul")
    } else {
        CString::new(base).expect("no nul")
    }
}

/// LLVM New Pass Manager pipeline string for optimization level `level` (0..=3), honoring `DARK_LTO`.
fn llvm_pass_pipeline(level: u8) -> CString {
    llvm_pass_pipeline_with_lto(level, LtoMode::from_env())
}

/// An ORCv2 `LLJIT` for the host.
pub struct OrcJit {
    jit: LLVMOrcLLJITRef,
    machine: LLVMTargetMachineRef,
    triple: CString,
    layout: CString,
    /// The host's CPU and feature string the machine is made for (what machine code cached in a file is keyed by).
    cpu: String,
    features: String,
    /// How many times LLVM's pass pipeline ran for a module added ([`OrcJit::pipelines_run`]) and how many object files were added instead.
    pipelines: std::sync::atomic::AtomicUsize,
    objects: std::sync::atomic::AtomicUsize,
    /// The runtime symbols already defined (a symbol is defined once).
    published: ConcurrentSet<String>,
    /// Whether it was made with a platform (initializers can run).
    platform: bool,
    /// The name the source goes by in the debug information of what is compiled (set by [`OrcJit::enable_debugger_support`]).
    debug_file: std::sync::Mutex<Option<String>>,
    /// Where each module added to this JIT has LLVM's errors collected while it compiles (see [`on_diagnostic`]): `lookup` returns them. A JIT has its own
    /// so the errors of one are not blamed on another.
    sinks: std::sync::Mutex<Vec<Arc<Sink>>>,
    /// What runs on a module before it is added: it adds what the module imports (see [`crate::dilm::Imports`]).
    link_hook: std::sync::Mutex<Option<LinkHook>>,
    /// LLVM bitcode (`.bc`) helper modules registered via [`OrcJit::add_bitcode`], merged into
    /// optimized JIT modules before `LLVMRunPasses` for cross-language inlining.
    bitcode_paths: std::sync::Mutex<Vec<String>>,
    /// `thread_local` runtime globals mapped to `(runtime_ptr, data_id)` so JIT code shares exact
    /// per-thread addresses with the VM via `__dark_jit_tls_addr`.
    tls_globals: std::sync::Mutex<std::collections::HashMap<String, (usize, u32)>>,
}

/// Parses each `.bc` file in `bc_paths` and links it into `dest` via `LLVMLinkModules2` (only when
/// `dest` declares at least one symbol defined by that bitcode module), enabling Swift-style
/// cross-language LLVM inlining of C/C++ helpers directly into Dark functions before `LLVMRunPasses`.
pub(crate) unsafe fn link_bitcode_into_module(
    context: LLVMContextRef,
    dest: LLVMModuleRef,
    triple: *const c_char,
    layout: *const c_char,
    bc_paths: &[String],
    internalize: bool,
) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for path in bc_paths {
        if !seen.insert(path.as_str()) {
            continue;
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read LLVM bitcode `{path}`: {e}"))?;
        let name = CString::new(path.as_str()).unwrap_or_default();
        // SAFETY: `bytes` is valid for the duration of `LLVMCreateMemoryBufferWithMemoryRangeCopy`,
        // which copies into an LLVM-owned buffer; `LLVMParseBitcodeInContext2` takes ownership of `bc_mod`.
        unsafe {
            let mem = LLVMCreateMemoryBufferWithMemoryRangeCopy(
                bytes.as_ptr() as *const c_char,
                bytes.len(),
                name.as_ptr(),
            );
            let mut bc_mod: LLVMModuleRef = std::ptr::null_mut();
            let failed = LLVMParseBitcodeInContext2(context, mem, &mut bc_mod);
            LLVMDisposeMemoryBuffer(mem);
            if failed != 0 || bc_mod.is_null() {
                return Err(format!("failed to parse LLVM bitcode `{path}`"));
            }

            // Only link this bitcode module if `dest` actually references at least one defined function in it.
            let mut referenced = false;
            let mut to_internalize: Vec<CString> = Vec::new();
            let mut f = LLVMGetFirstFunction(bc_mod);
            while !f.is_null() {
                if LLVMIsDeclaration(f) == 0 {
                    // Strip Clang's pinned `target-cpu` / `target-features` so merged C/C++ functions
                    // inherit Dark's `TargetMachine` and LLVM's inliner can inline them into Dark callers!
                    LLVMRemoveStringAttributeAtIndex(
                        f,
                        LLVMAttributeFunctionIndex,
                        c"target-cpu".as_ptr(),
                        "target-cpu".len() as u32,
                    );
                    LLVMRemoveStringAttributeAtIndex(
                        f,
                        LLVMAttributeFunctionIndex,
                        c"target-features".as_ptr(),
                        "target-features".len() as u32,
                    );
                    let mut len: usize = 0;
                    let ptr = LLVMGetValueName2(f, &mut len);
                    if !ptr.is_null() && len > 0 {
                        let sym_bytes = std::slice::from_raw_parts(ptr as *const u8, len);
                        if let Ok(sym_c) = CString::new(sym_bytes) {
                            let in_dest = LLVMGetNamedFunction(dest, sym_c.as_ptr());
                            if !in_dest.is_null() && LLVMIsDeclaration(in_dest) != 0 {
                                referenced = true;
                            }
                            if internalize
                                && (sym_bytes.starts_with(b"__dark_cpp_")
                                    || sym_bytes.starts_with(b"__dark_c_inline_"))
                            {
                                to_internalize.push(sym_c);
                            }
                        }
                    }
                }
                f = LLVMGetNextFunction(f);
            }
            if !referenced {
                LLVMDisposeModule(bc_mod);
                continue;
            }
            LLVMSetTarget(bc_mod, triple);
            LLVMSetDataLayout(bc_mod, layout);
            // `LLVMLinkModules2` destroys `bc_mod` regardless of return status.
            // Functions must stay external during `LLVMLinkModules2` so `dest`'s declarations bind to them!
            if LLVMLinkModules2(dest, bc_mod) != 0 {
                return Err(format!("LLVMLinkModules2 failed while merging `{path}`"));
            }
            // Now internalize merged trampolines on `dest` so LLVM's inliner + DCE eliminate them cleanly.
            for sym_c in &to_internalize {
                let linked = LLVMGetNamedFunction(dest, sym_c.as_ptr());
                if !linked.is_null() && LLVMIsDeclaration(linked) == 0 {
                    LLVMSetLinkage(linked, LLVMLinkage::LLVMInternalLinkage);
                }
            }
        }
    }
    Ok(())
}

/// Called with the JIT and a module about to be added; the items it adds go through [`OrcJit::add_module_unlinked`].
pub type LinkHook = Arc<dyn Fn(&OrcJit, &Module) -> Result<(), String> + Send + Sync>;

pub(crate) type Sink = std::sync::Mutex<Vec<String>>;

// SAFETY: the C API of `LLJIT` is thread safe (the execution session is internally locked); the target machine is only read.
unsafe impl Send for OrcJit {}
unsafe impl Sync for OrcJit {}

pub(crate) fn message(error: LLVMErrorRef) -> String {
    unsafe {
        let text = LLVMGetErrorMessage(error);
        let out = CStr::from_ptr(text).to_string_lossy().into_owned();
        LLVMDisposeErrorMessage(text);
        out
    }
}

/// Held while targets are registered with LLVM: the registry is not thread safe.
pub(crate) static TARGET_REGISTRATION: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What the JIT tells LLVM's code generator unless `DARK_LLVM_OPTS` says otherwise: no machine scheduling. The scheduler orders instructions for the pipeline of a
/// core, and the cores this runs on (out of order) do that themselves: measured, the code is as fast (the perf workloads, jit column) and the compile is up to a
/// fifth shorter (the scheduler is the largest single cost of the code generator for a small function).
const DEFAULT_LLVM_OPTS: &str = "-enable-misched=false -enable-post-misched=false";

/// LLVM's own options for the code the JIT makes, once for the process: `DARK_LLVM_OPTS` (words separated by spaces, as on the command line of `llc`; set to
/// nothing for LLVM's defaults).
fn llvm_options() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let text = std::env::var("DARK_LLVM_OPTS").unwrap_or_else(|_| DEFAULT_LLVM_OPTS.to_owned());
        let mut words: Vec<CString> = vec![CString::new("dark").unwrap()];
        words.extend(text.split_whitespace().filter_map(|w| CString::new(w).ok()));
        if words.len() > 1 {
            let pointers: Vec<*const std::ffi::c_char> = words.iter().map(|w| w.as_ptr()).collect();
            // SAFETY: the strings live through the call, which copies what it keeps
            unsafe { llvm_sys::support::LLVMParseCommandLineOptions(pointers.len() as i32, pointers.as_ptr(), std::ptr::null()) };
        }
    });
}

/// The time since the first line of the trace.
fn trace_clock() -> &'static std::time::Instant {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now)
}

impl OrcJit {
    /// A JIT for the host, which resolves the symbols of the running process (libc and the like) too.
    pub fn new() -> Result<OrcJit, String> {
        OrcJit::create(None)
    }

    /// A JIT with a platform (the ORC runtime), so the initializers of what it loads (static constructors of archives, `llvm.global_ctors`)
    /// can run ([`OrcJit::initialize`]). Needs the ORC runtime archive of the LLVM install ([`find_orc_runtime`]).
    pub fn with_platform() -> Result<OrcJit, String> {
        let runtime = find_orc_runtime().ok_or(
            "no ORC runtime archive found (set DARK_ORC_RT to liborc_rt*.a / libclang_rt.orc*.a)",
        )?;
        OrcJit::create(Some(runtime))
    }

    fn create(platform: Option<String>) -> Result<OrcJit, String> {
        llvm_options();
        unsafe {
            // the asm parser is what assembles `llvm.inline_asm`. Registering a target changes LLVM's list of targets, which is not safe to do on two threads at once
            // (two registrations of the same target make the list a ring, and `TargetRegistry::lookupTarget` then never ends): once for the process.
            static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let ready = *NATIVE.get_or_init(|| {
                // (the other places that register targets take the same lock)
                let _only_one = TARGET_REGISTRATION.lock().unwrap_or_else(|e| e.into_inner());
                LLVM_InitializeNativeTarget() == 0 && LLVM_InitializeNativeAsmPrinter() == 0 && LLVM_InitializeNativeAsmParser() == 0
            });
            if !ready {
                return Err("LLVM has no code generator for this machine".into());
            }
            let mut out: *mut std::ffi::c_void = std::ptr::null_mut();
            let runtime_c = match &platform {
                None => None,
                Some(runtime) => Some(
                    CString::new(runtime.as_str()).map_err(|_| "a path with a NUL".to_owned())?,
                ),
            };
            let runtime_ptr = runtime_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
            let error = dark_lljit_create(runtime_ptr, &mut out);
            if !error.is_null() {
                return Err(shim_message(error));
            }
            let jit = out as LLVMOrcLLJITRef;
            let triple = CStr::from_ptr(LLVMOrcLLJITGetTripleString(jit)).to_owned();
            let layout = CStr::from_ptr(LLVMOrcLLJITGetDataLayoutStr(jit)).to_owned();

            // The OpenMP runtime the parallel loops call (`__kmpc_*`) is found in the process. Nothing in Rust calls it, so a linker with
            // `--as-needed` (the Linux default) leaves it out of the program: load it here, globally, so the search below finds it.
            #[cfg(dark_omp)]
            {
                let path = CString::new(env!("DARK_OMP_LIB")).expect("no NUL in the libomp path");
                if llvm_sys::support::LLVMLoadLibraryPermanently(path.as_ptr()) != 0 {
                    return Err(format!("cannot load the OpenMP runtime {}", env!("DARK_OMP_LIB")));
                }
            }
            let mut generator: LLVMOrcDefinitionGeneratorRef = std::ptr::null_mut();
            let error = LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess(
                &mut generator,
                LLVMOrcLLJITGetGlobalPrefix(jit),
                None,
                std::ptr::null_mut(),
            );
            if !error.is_null() {
                return Err(message(error));
            }
            LLVMOrcJITDylibAddGenerator(LLVMOrcLLJITGetMainJITDylib(jit), generator);

            let mut target = std::ptr::null_mut();
            let mut failure: *mut c_char = std::ptr::null_mut();
            if LLVMGetTargetFromTriple(triple.as_ptr(), &mut target, &mut failure) != 0 {
                let why = CStr::from_ptr(failure).to_string_lossy().into_owned();
                LLVMDisposeMessage(failure);
                return Err(why);
            }
            let cpu = LLVMGetHostCPUName();
            let features = LLVMGetHostCPUFeatures();
            let (cpu_text, features_text) =
                (CStr::from_ptr(cpu).to_string_lossy().into_owned(), CStr::from_ptr(features).to_string_lossy().into_owned());
            let machine = LLVMCreateTargetMachine(
                target,
                triple.as_ptr(),
                cpu,
                features,
                LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
                LLVMRelocMode::LLVMRelocDefault,
                LLVMCodeModel::LLVMCodeModelJITDefault,
            );
            LLVMDisposeMessage(cpu);
            LLVMDisposeMessage(features);
            Ok(OrcJit {
                jit,
                machine,
                triple,
                layout,
                cpu: cpu_text,
                features: features_text,
                pipelines: Default::default(),
                objects: Default::default(),
                published: Default::default(),
                platform: platform.is_some(),
                debug_file: Default::default(),
                sinks: Default::default(),
                link_hook: Default::default(),
                bitcode_paths: Default::default(),
                tls_globals: Default::default(),
            })
        }
    }

    /// Translates `module` (in the `llvm` dialect) to LLVM IR, optimizes it with `default<O{level}>` (0 to 3), and adds it.
    /// A function is compiled when it is first looked up.
    pub fn add_module(&self, module: &Module, level: u8) -> Result<(), String> {
        let hook = self.link_hook.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(hook) = hook {
            hook(self, module)?;
        }
        self.add_module_unlinked(module, level)
    }

    /// Makes the JIT run `hook` on every module [`OrcJit::add_module`] is given, before the module is added.
    pub fn set_link_hook(&self, hook: LinkHook) {
        *self.link_hook.lock().unwrap_or_else(|e| e.into_inner()) = Some(hook);
    }

    /// [`OrcJit::add_module`] without the link hook (what the hook itself adds goes this way).
    pub fn add_module_unlinked(&self, module: &Module, level: u8) -> Result<(), String> {
        unsafe {
            let started = std::time::Instant::now();
            let (context, ir) = translate(module)?;
            let translated = started.elapsed();
            // (what LLVM reports as an error while it compiles this module, inline assembly its assembler refuses, is kept and returned by `lookup`:
            // its default is to print it and end the process)
            self.watch(context);
            keep_frame_pointers(context, ir);
            lower_jit_thread_locals(context, ir, &self.tls_globals);
            LLVMSetTarget(ir, self.triple.as_ptr());
            LLVMSetDataLayout(ir, self.layout.as_ptr());

            if level > 0 {
                let bc_paths = self
                    .bitcode_paths
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if !bc_paths.is_empty() {
                    if let Err(e) = link_bitcode_into_module(
                        context,
                        ir,
                        self.triple.as_ptr(),
                        self.layout.as_ptr(),
                        &bc_paths,
                        true,
                    ) {
                        LLVMDisposeModule(ir);
                        LLVMContextDispose(context);
                        return Err(e);
                    }
                }
            }

            self.pipelines.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if level == 0 {
                // Quick tier skips LLVM's middle-end pass pipeline and uses the `CodeGenOptLevel::None` backend.
                dark_llvm_mark_quick(ir);
            } else {
                // Create a per-call TargetMachine so concurrent background JIT worker threads never
                // race on a single shared `self.machine` during `LLVMRunPasses`.
                let mut target = std::ptr::null_mut();
                let mut failure = std::ptr::null_mut();
                let local_machine = if LLVMGetTargetFromTriple(self.triple.as_ptr(), &mut target, &mut failure) == 0 {
                    let cpu_c = CString::new(self.cpu.as_str()).unwrap_or_default();
                    let feat_c = CString::new(self.features.as_str()).unwrap_or_default();
                    let opt = match level {
                        1 => LLVMCodeGenOptLevel::LLVMCodeGenLevelLess,
                        2 => LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
                        _ => LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive,
                    };
                    let tm = LLVMCreateTargetMachine(
                        target,
                        self.triple.as_ptr(),
                        cpu_c.as_ptr(),
                        feat_c.as_ptr(),
                        opt,
                        LLVMRelocMode::LLVMRelocDefault,
                        LLVMCodeModel::LLVMCodeModelJITDefault,
                    );
                    if tm.is_null() { None } else { Some(tm) }
                } else {
                    if !failure.is_null() {
                        LLVMDisposeMessage(failure);
                    }
                    None
                };
                let tm = local_machine.unwrap_or(self.machine);
                let passes = llvm_pass_pipeline(level);
                let options = LLVMCreatePassBuilderOptions();
                let error = LLVMRunPasses(ir, passes.as_ptr(), tm, options);
                LLVMDisposePassBuilderOptions(options);
                if let Some(tm) = local_machine {
                    LLVMDisposeTargetMachine(tm);
                }
                if !error.is_null() {
                    LLVMDisposeModule(ir);
                    LLVMContextDispose(context);
                    return Err(message(error));
                }
            }
            if std::env::var_os("DARK_JIT_TRACE").is_some() {
                eprintln!(
                    "jit: O{level}: translate {translated:?}, middle end {:?} (at {:?})",
                    started.elapsed() - translated,
                    trace_clock().elapsed()
                );
            }

            // the thread safe context owns the LLVM context from here
            let shared = LLVMOrcCreateNewThreadSafeContextFromLLVMContext(context);
            let tsm = LLVMOrcCreateNewThreadSafeModule(ir, shared);
            LLVMOrcDisposeThreadSafeContext(shared);
            let error =
                LLVMOrcLLJITAddLLVMIRModule(self.jit, LLVMOrcLLJITGetMainJITDylib(self.jit), tsm);
            // (the call consumes the module, whether it succeeds or not)
            if !error.is_null() {
                return Err(message(error));
            }
            Ok(())
        }
    }

    /// Has LLVM's errors in `context` collected for [`OrcJit::lookup`] (its default is to print them and end the process).
    unsafe fn watch(&self, context: LLVMContextRef) {
        let sink = Arc::new(Sink::default());
        // SAFETY: the sink is kept by this JIT, which outlives the context it compiles in
        unsafe {
            llvm_sys::core::LLVMContextSetDiagnosticHandler(
                context,
                Some(on_diagnostic),
                Arc::as_ptr(&sink) as *mut std::ffi::c_void,
            );
        }
        self.sinks.lock().expect("not poisoned").push(sink);
    }

    /// The errors LLVM reported compiling what this JIT has been given, since the last call.
    fn take_diagnostics(&self) -> Vec<String> {
        let mut all = Vec::new();
        for sink in self.sinks.lock().expect("not poisoned").iter() {
            all.append(&mut sink.lock().unwrap_or_else(|e| e.into_inner()));
        }
        all
    }

    /// Adds an LLVM module that was built directly (no MLIR, no pass): the JIT compiles it as it is. The context and the module belong to the JIT from here.
    pub(crate) fn add_ir(&self, context: LLVMContextRef, ir: LLVMModuleRef) -> Result<(), String> {
        unsafe {
            // (what LLVM reports as an error while it compiles is returned by `lookup`)
            self.watch(context);
            keep_frame_pointers(context, ir);
            lower_jit_thread_locals(context, ir, &self.tls_globals);
            LLVMSetTarget(ir, self.triple.as_ptr());
            LLVMSetDataLayout(ir, self.layout.as_ptr());

            let shared = LLVMOrcCreateNewThreadSafeContextFromLLVMContext(context);
            let tsm = LLVMOrcCreateNewThreadSafeModule(ir, shared);
            LLVMOrcDisposeThreadSafeContext(shared);
            let error =
                LLVMOrcLLJITAddLLVMIRModule(self.jit, LLVMOrcLLJITGetMainJITDylib(self.jit), tsm);
            if !error.is_null() {
                // `LLVMOrcLLJITAddLLVMIRModule` always consumes `tsm` (even on error).
                return Err(message(error));
            }
            Ok(())
        }
    }

    /// How many modules went through LLVM's pass pipeline on their way into this JIT (an object file added with [`OrcJit::add_object`] does not).
    pub fn pipelines_run(&self) -> usize {
        self.pipelines.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How many object files were added with [`OrcJit::add_object`].
    pub fn objects_added(&self) -> usize {
        self.objects.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// What machine code made for this host at `level` is keyed by: the target triple, the CPU and its features, and the optimization level. Code cached
    /// from another machine, or made at another level, has another key and is not used.
    pub fn host_key(&self, level: u8) -> Vec<u8> {
        format!("{}|{}|{}|O{}", self.triple.to_string_lossy(), self.cpu, self.features, level.min(3)).into_bytes()
    }

    /// Translates `module` (in the `llvm` dialect) like [`OrcJit::add_module`], optimizes it with `default<O{level}>` and returns the object file for this
    /// host that LLVM's code generator makes of it (what [`OrcJit::add_object`] takes). Nothing is added to the JIT.
    pub fn emit_object(&self, module: &Module, level: u8) -> Result<Vec<u8>, String> {
        self.emit_object_with_lto(module, level, LtoMode::from_env())
    }

    /// Like [`OrcJit::emit_object`], with an explicit [`LtoMode`] (`None`, `Thin`, or `Full`).
    pub fn emit_object_with_lto(&self, module: &Module, level: u8, lto: LtoMode) -> Result<Vec<u8>, String> {
        use llvm_sys::target_machine::LLVMCodeGenFileType;
        unsafe {
            let (context, ir) = translate(module)?;
            keep_frame_pointers(context, ir);
            LLVMSetTarget(ir, self.triple.as_ptr());
            LLVMSetDataLayout(ir, self.layout.as_ptr());

            if level > 0 {
                let bc_paths = self
                    .bitcode_paths
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if !bc_paths.is_empty() {
                    if let Err(e) = link_bitcode_into_module(
                        context,
                        ir,
                        self.triple.as_ptr(),
                        self.layout.as_ptr(),
                        &bc_paths,
                        true,
                    ) {
                        LLVMDisposeModule(ir);
                        LLVMContextDispose(context);
                        return Err(e);
                    }
                }
            }
            let dispose = |ir: LLVMModuleRef| {
                LLVMDisposeModule(ir);
                LLVMContextDispose(context);
            };
            // a machine of this host whose code generator works at the level of the pipeline
            let mut target = std::ptr::null_mut();
            let mut failure: *mut c_char = std::ptr::null_mut();
            if LLVMGetTargetFromTriple(self.triple.as_ptr(), &mut target, &mut failure) != 0 {
                let why = CStr::from_ptr(failure).to_string_lossy().into_owned();
                LLVMDisposeMessage(failure);
                dispose(ir);
                return Err(why);
            }
            let cpu = CString::new(self.cpu.as_str()).map_err(|_| "a cpu name with a NUL".to_owned())?;
            let features = CString::new(self.features.as_str()).map_err(|_| "a feature list with a NUL".to_owned())?;
            let codegen = match level {
                0 => LLVMCodeGenOptLevel::LLVMCodeGenLevelNone,
                1 => LLVMCodeGenOptLevel::LLVMCodeGenLevelLess,
                2 => LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
                _ => LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive,
            };
            let machine = LLVMCreateTargetMachine(
                target,
                self.triple.as_ptr(),
                cpu.as_ptr(),
                features.as_ptr(),
                codegen,
                LLVMRelocMode::LLVMRelocDefault,
                LLVMCodeModel::LLVMCodeModelJITDefault,
            );
            let passes = llvm_pass_pipeline_with_lto(level, lto);
            let options = LLVMCreatePassBuilderOptions();
            let error = LLVMRunPasses(ir, passes.as_ptr(), machine, options);
            LLVMDisposePassBuilderOptions(options);
            if !error.is_null() {
                LLVMDisposeTargetMachine(machine);
                dispose(ir);
                return Err(message(error));
            }
            let mut buffer: llvm_sys::prelude::LLVMMemoryBufferRef = std::ptr::null_mut();
            let mut failure: *mut c_char = std::ptr::null_mut();
            let failed = llvm_sys::target_machine::LLVMTargetMachineEmitToMemoryBuffer(
                machine,
                ir,
                LLVMCodeGenFileType::LLVMObjectFile,
                &mut failure,
                &mut buffer,
            ) != 0;
            LLVMDisposeTargetMachine(machine);
            if failed {
                let why = CStr::from_ptr(failure).to_string_lossy().into_owned();
                LLVMDisposeMessage(failure);
                dispose(ir);
                return Err(why);
            }
            let start = llvm_sys::core::LLVMGetBufferStart(buffer) as *const u8;
            let len = llvm_sys::core::LLVMGetBufferSize(buffer);
            let bytes = std::slice::from_raw_parts(start, len).to_vec();
            llvm_sys::core::LLVMDisposeMemoryBuffer(buffer);
            dispose(ir);
            Ok(bytes)
        }
    }

    /// Adds an object file (what [`OrcJit::emit_object`] made, for this host) as it is: the JIT links it and runs no LLVM pass or code generator for it.
    pub fn add_object(&self, object: &[u8]) -> Result<(), String> {
        unsafe {
            let name = CString::new("dilm-object").expect("no nul");
            let buffer = llvm_sys::core::LLVMCreateMemoryBufferWithMemoryRangeCopy(object.as_ptr() as *const c_char, object.len(), name.as_ptr());
            // (the call takes the buffer, whether it succeeds or not)
            let error = llvm_sys::orc2::lljit::LLVMOrcLLJITAddObjectFile(self.jit, LLVMOrcLLJITGetMainJITDylib(self.jit), buffer);
            if !error.is_null() {
                return Err(message(error));
            }
            self.objects.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }

    /// What this JIT would compile `module` (in the `llvm` dialect) to, as text: the LLVM IR as translated, the LLVM IR after the `default<O{level}>`
    /// pipeline, and the machine code (assembly) of the host. Nothing is added to the JIT.
    pub fn native_text(&self, module: &Module, level: u8) -> Result<NativeText, String> {
        self.native_text_with_lto(module, level, LtoMode::from_env())
    }

    /// Like [`OrcJit::native_text`], with an explicit [`LtoMode`] (`None`, `Thin`, or `Full`).
    pub fn native_text_with_lto(&self, module: &Module, level: u8, lto: LtoMode) -> Result<NativeText, String> {
        unsafe {
            let (context, ir) = translate(module)?;
            keep_frame_pointers(context, ir);
            LLVMSetTarget(ir, self.triple.as_ptr());
            LLVMSetDataLayout(ir, self.layout.as_ptr());

            if level > 0 {
                let bc_paths = self
                    .bitcode_paths
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if !bc_paths.is_empty() {
                    if let Err(e) = link_bitcode_into_module(
                        context,
                        ir,
                        self.triple.as_ptr(),
                        self.layout.as_ptr(),
                        &bc_paths,
                        true,
                    ) {
                        LLVMDisposeModule(ir);
                        LLVMContextDispose(context);
                        return Err(e);
                    }
                }
            }
            let print = |ir: LLVMModuleRef| {
                let text = llvm_sys::core::LLVMPrintModuleToString(ir);
                let out = CStr::from_ptr(text).to_string_lossy().into_owned();
                LLVMDisposeMessage(text);
                out
            };
            let unoptimized = print(ir);
            let mut target: llvm_sys::target_machine::LLVMTargetRef = std::ptr::null_mut();
            let mut target_err: *mut c_char = std::ptr::null_mut();
            let local_machine = if LLVMGetTargetFromTriple(self.triple.as_ptr(), &mut target, &mut target_err) == 0 {
                let cpu_c = CString::new(self.cpu.as_str()).unwrap_or_default();
                let feat_c = CString::new(self.features.as_str()).unwrap_or_default();
                let opt = match level {
                    0 => LLVMCodeGenOptLevel::LLVMCodeGenLevelNone,
                    1 => LLVMCodeGenOptLevel::LLVMCodeGenLevelLess,
                    2 => LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault,
                    _ => LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive,
                };
                let tm = LLVMCreateTargetMachine(
                    target,
                    self.triple.as_ptr(),
                    cpu_c.as_ptr(),
                    feat_c.as_ptr(),
                    opt,
                    LLVMRelocMode::LLVMRelocDefault,
                    LLVMCodeModel::LLVMCodeModelJITDefault,
                );
                if tm.is_null() { None } else { Some(tm) }
            } else {
                if !target_err.is_null() {
                    LLVMDisposeMessage(target_err);
                }
                None
            };
            let tm = local_machine.unwrap_or(self.machine);
            let passes = llvm_pass_pipeline_with_lto(level, lto);
            let options = LLVMCreatePassBuilderOptions();
            let error = LLVMRunPasses(ir, passes.as_ptr(), tm, options);
            LLVMDisposePassBuilderOptions(options);
            if !error.is_null() {
                if let Some(m) = local_machine {
                    LLVMDisposeTargetMachine(m);
                }
                LLVMDisposeModule(ir);
                LLVMContextDispose(context);
                return Err(message(error));
            }
            let optimized = print(ir);
            let mut buffer: llvm_sys::prelude::LLVMMemoryBufferRef = std::ptr::null_mut();
            let mut failure: *mut c_char = std::ptr::null_mut();
            let failed = llvm_sys::target_machine::LLVMTargetMachineEmitToMemoryBuffer(
                tm,
                ir,
                llvm_sys::target_machine::LLVMCodeGenFileType::LLVMAssemblyFile,
                &mut failure,
                &mut buffer,
            ) != 0;
            if let Some(m) = local_machine {
                LLVMDisposeTargetMachine(m);
            }
            let asm = if failed {
                let why = CStr::from_ptr(failure).to_string_lossy().into_owned();
                LLVMDisposeMessage(failure);
                LLVMDisposeModule(ir);
                LLVMContextDispose(context);
                return Err(why);
            } else {
                let start = llvm_sys::core::LLVMGetBufferStart(buffer) as *const u8;
                let len = llvm_sys::core::LLVMGetBufferSize(buffer);
                let text =
                    String::from_utf8_lossy(std::slice::from_raw_parts(start, len)).into_owned();
                llvm_sys::core::LLVMDisposeMemoryBuffer(buffer);
                text
            };
            LLVMDisposeModule(ir);
            LLVMContextDispose(context);
            Ok(NativeText {
                llvm: unoptimized,
                optimized,
                asm,
            })
        }
    }

    /// Makes what this JIT compiles visible to a debugger: each object is registered through the GDB JIT interface with its DWARF, so `lldb`
    /// or `gdb` attached to the process can set breakpoints on the source lines (`file` is the name of the program's source, as the debugger
    /// should find it) and on the functions, step, look at registers and disassemble. The code that is added after this carries the line tables
    /// ([`OrcJit::debug_file`] says the callers who build modules to give their locations that file name and run [`crate::jit::add_debug_info`]).
    pub fn enable_debugger_support(&self, file: &str) -> Result<(), String> {
        // SAFETY: the shim wants the LLJIT this holds
        let error = unsafe { dark_lljit_enable_debugger(self.jit as *mut std::ffi::c_void) };
        if !error.is_null() {
            return Err(shim_message(error));
        }
        *self.debug_file.lock().map_err(|_| "poisoned".to_owned())? = Some(file.to_owned());
        Ok(())
    }

    /// The source name for debug information, when [`OrcJit::enable_debugger_support`] was called.
    pub fn debug_file(&self) -> Option<String> {
        self.debug_file.lock().ok().and_then(|f| f.clone())
    }

    /// Makes the symbols of the shared runtime (data by name, function entry cells as `name$entry`) resolvable by the code
    /// this JIT compiles: they are defined as absolute addresses, so nothing is copied and the VM and the JIT see the same
    /// bytes and the same cells. Call it before adding a module that refers to symbols added since the last call; symbols
    /// already published are skipped. Returns how many were defined now.
    pub fn publish(&self, runtime: &dark_lang_common::runtime::Runtime) -> Result<usize, String> {
        let tls = runtime.tls_exports();
        if !tls.is_empty() {
            let rt_ptr = runtime as *const dark_lang_common::runtime::Runtime as usize;
            {
                let mut map = self.tls_globals.lock().unwrap_or_else(|e| e.into_inner());
                for (name, id) in tls {
                    map.insert(name, (rt_ptr, id.0));
                }
            }
            self.define(
                "__dark_jit_tls_addr",
                dark_lang_common::runtime::dark_runtime_tls_addr as *const () as usize,
            )?;
        }
        self.define_all(&runtime.exports())
    }

    /// Writes into the data `name` of `runtime` the addresses its relocations name (`(offset, symbol, addend)`): of other data, or of a function this JIT has
    /// (compiling it now if it has not been). For a program that runs on this JIT alone: with a VM sharing the runtime, the VM wrote them (see
    /// `IrDialect::vm_relocate`).
    pub fn write_relocations(&self, runtime: &dark_lang_common::runtime::Runtime, name: &str, relocs: &[(usize, String, i64)]) -> Result<(), String> {
        use dark_lang_common::runtime::Symbol;
        if relocs.is_empty() {
            return Ok(());
        }
        let Some(Symbol::Data(id)) = runtime.lookup(name) else {
            return Err(format!("`{name}` is not data of the runtime"));
        };
        let base = runtime.template_address(id).ok_or_else(|| format!("`{name}` has no address"))?;
        for (offset, symbol, addend) in relocs {
            let target = match runtime.lookup(symbol) {
                Some(Symbol::Data(other)) => runtime.data_address(other).ok_or_else(|| format!("`{symbol}` has no address"))?,
                _ => self.lookup(symbol).map_err(|e| format!("the relocation of `{name}` at byte {offset}: {symbol}: {e}"))?,
            };
            let address = (target as i64).wrapping_add(*addend) as u64;
            // SAFETY: inside the data of the global (its relocations were checked against its size); only this thread has just made it
            unsafe { std::ptr::copy_nonoverlapping(address.to_ne_bytes().as_ptr(), (base + offset) as *mut u8, std::mem::size_of::<usize>()) };
        }
        Ok(())
    }

    /// [`OrcJit::write_relocations`] for every datum of `data` that has relocations (what `build::static_data` returns).
    pub fn relocate(&self, runtime: &dark_lang_common::runtime::Runtime, data: &[dark_lang_dil::parser::ir::mlir::MlirData]) -> Result<(), String> {
        for d in data {
            self.write_relocations(runtime, &d.name, &d.relocs)?;
        }
        Ok(())
    }

    /// Defines one symbol (`name` at `address`) for the code this JIT compiles; a name already defined is left as it is.
    pub fn define(&self, name: &str, address: usize) -> Result<(), String> {
        self.define_all(&[dark_lang_common::runtime::Export {
            name: name.to_owned(),
            address,
        }])
        .map(|_| ())
    }

    fn define_all(&self, exports: &[dark_lang_common::runtime::Export]) -> Result<usize, String> {
        let fresh: Vec<_> = exports
            .iter()
            .filter(|e| self.published.insert(e.name.clone()))
            .collect();
        if fresh.is_empty() {
            return Ok(0);
        }
        let mut pairs = Vec::with_capacity(fresh.len());
        for export in &fresh {
            let Ok(name) = CString::new(export.name.as_str()) else {
                for e in &fresh {
                    self.published.remove(&e.name);
                }
                return Err("a name with a NUL".to_owned());
            };
            // interning gives the pool entry the unit takes over
            let entry = unsafe { LLVMOrcLLJITMangleAndIntern(self.jit, name.as_ptr()) };
            pairs.push(LLVMOrcCSymbolMapPair {
                Name: entry,
                Sym: LLVMJITEvaluatedSymbol {
                    Address: export.address as u64,
                    Flags: LLVMJITSymbolFlags {
                        GenericFlags: 1,
                        TargetFlags: 0,
                    },
                },
            });
        }
        unsafe {
            let unit = LLVMOrcAbsoluteSymbols(pairs.as_mut_ptr(), pairs.len());
            let error = LLVMOrcJITDylibDefine(LLVMOrcLLJITGetMainJITDylib(self.jit), unit);
            if !error.is_null() {
                LLVMOrcDisposeMaterializationUnit(unit);
                for e in &fresh {
                    self.published.remove(&e.name);
                }
                return Err(message(error));
            }
        }
        Ok(fresh.len())
    }

    /// Runs the initializers (static constructors, `__attribute__((constructor))`) of what has been loaded since the last call. Only a JIT made
    /// by [`OrcJit::with_platform`] has them to run; on another this does nothing.
    pub fn initialize(&self) -> Result<(), String> {
        if !self.platform {
            return Ok(());
        }
        let error = unsafe { dark_lljit_initialize(self.jit as *mut _) };
        if error.is_null() {
            Ok(())
        } else {
            Err(shim_message(error))
        }
    }

    /// Whether this JIT runs initializers.
    pub fn has_platform(&self) -> bool {
        self.platform
    }

    /// Makes the compiler runtime's routines ([`find_builtins`]) resolvable, for code that uses `f128` or other types the hardware lacks, and
    /// defines our own binary128 routines (`softfloat`) when the runtime does not have them.
    pub fn add_builtins(&self) -> Result<(), String> {
        let archive = cached_builtins_path().map(|path| self.add_archive(path));
        // Cache whether the host runtime lacks binary128 routines (e.g. Apple arm64) once per process.
        static NEED_QUAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let need_quad = *NEED_QUAD.get_or_init(|| self.lookup("__addtf3").is_err());
        let mut exports: Vec<dark_lang_common::runtime::Export> = crate::softfloat::routines()
            .into_iter()
            .filter(|(name, _)| need_quad || name.starts_with("__dark_") || name.starts_with("print") || name == "memrefCopy")
            .map(|(name, address)| dark_lang_common::runtime::Export {
                name: name.to_owned(),
                address,
            })
            .collect();
        // Also ensure terminating libc/OS symbols resolve to our trapped shims ahead of host libc.
        crate::guard::install();
        for &name in &dark_lang_dil::vm::isolate::EXIT_NAMES {
            let address = if name == "abort" {
                dark_lang_dil::vm::isolate::native_abort as *const () as usize
            } else {
                dark_lang_dil::vm::isolate::native_exit as *const () as usize
            };
            exports.push(dark_lang_common::runtime::Export {
                name: name.to_owned(),
                address,
            });
        }
        self.define_all(&exports)?;
        archive.unwrap_or(Ok(()))
    }

    /// Makes the symbols of a static archive (or object file) resolvable: ORC's JIT linker loads the members a symbol needs when it is looked up,
    /// and resolves their undefined symbols against the process and the code already added. Once per path.
    pub fn add_archive(&self, path: &str) -> Result<(), String> {
        let key = format!("\0archive:{path}");
        if !self.published.insert(key.clone()) {
            return Ok(());
        }
        let Ok(file) = CString::new(path) else {
            self.published.remove(&key);
            return Err("a path with a NUL".to_owned());
        };
        unsafe {
            let mut generator: LLVMOrcDefinitionGeneratorRef = std::ptr::null_mut();
            let error = LLVMOrcCreateStaticLibrarySearchGeneratorForPath(
                &mut generator,
                LLVMOrcLLJITGetObjLinkingLayer(self.jit),
                file.as_ptr(),
            );
            if !error.is_null() {
                self.published.remove(&key);
                return Err(format!("{path}: {}", message(error)));
            }
            LLVMOrcJITDylibAddGenerator(LLVMOrcLLJITGetMainJITDylib(self.jit), generator);
        }
        Ok(())
    }

    /// Loads an LLVM bitcode (`.bc`) file into this JIT (and any companion `.libs` dynamic libraries
    /// listed beside it), and remembers the `.bc` path so subsequently compiled modules can inline from it.
    pub fn add_bitcode(&self, path: &str) -> Result<(), String> {
        let key = format!("\0bitcode:{path}");
        if !self.published.insert(key.clone()) {
            return Ok(());
        }
        // Load any sidecar dynamic libraries referenced by the bitcode (e.g. a user's `libdemo_cpp.dylib`).
        let sidecar = format!("{path}.libs");
        if let Ok(contents) = std::fs::read_to_string(&sidecar) {
            for line in contents.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let dylib_key = format!("\0dylib:{line}");
                if !self.published.insert(dylib_key) {
                    continue;
                }
                let resolved = if let Some(fw) = line.strip_prefix("framework:") {
                    format!("/System/Library/Frameworks/{fw}.framework/{fw}")
                } else if std::path::Path::new(line).exists() {
                    line.to_owned()
                } else if cfg!(target_os = "macos") {
                    if line == "c++" {
                        "/usr/lib/libc++.1.dylib".to_owned()
                    } else if line == "objc" {
                        "/usr/lib/libobjc.A.dylib".to_owned()
                    } else if line == "swiftCore" {
                        "/usr/lib/swift/libswiftCore.dylib".to_owned()
                    } else if line == "c" {
                        "/usr/lib/libSystem.B.dylib".to_owned()
                    } else {
                        format!("lib{line}.dylib")
                    }
                } else if line == "stdc++" {
                    "libstdc++.so.6".to_owned()
                } else {
                    format!("lib{line}.so")
                };
                if let Ok(cpath) = CString::new(resolved) {
                    unsafe {
                        let mut generator: LLVMOrcDefinitionGeneratorRef = std::ptr::null_mut();
                        let err = LLVMOrcCreateDynamicLibrarySearchGeneratorForPath(
                            &mut generator,
                            cpath.as_ptr(),
                            LLVMOrcLLJITGetGlobalPrefix(self.jit),
                            None,
                            std::ptr::null_mut(),
                        );
                        if err.is_null() {
                            LLVMOrcJITDylibAddGenerator(LLVMOrcLLJITGetMainJITDylib(self.jit), generator);
                        } else {
                            let _ = message(err);
                        }
                    }
                }
            }
        }
        let bytes = std::fs::read(path).map_err(|e| {
            self.published.remove(&key);
            format!("failed to read LLVM bitcode `{path}`: {e}")
        })?;
        let cname = CString::new(path).unwrap_or_default();
        unsafe {
            let context = LLVMContextCreate();
            self.watch(context);
            let mem = LLVMCreateMemoryBufferWithMemoryRangeCopy(
                bytes.as_ptr() as *const c_char,
                bytes.len(),
                cname.as_ptr(),
            );
            let mut ir: LLVMModuleRef = std::ptr::null_mut();
            let failed = LLVMParseBitcodeInContext2(context, mem, &mut ir);
            LLVMDisposeMemoryBuffer(mem);
            if failed != 0 || ir.is_null() {
                LLVMContextDispose(context);
                self.published.remove(&key);
                return Err(format!("failed to parse LLVM bitcode `{path}`"));
            }
            LLVMSetTarget(ir, self.triple.as_ptr());
            LLVMSetDataLayout(ir, self.layout.as_ptr());
            let shared = LLVMOrcCreateNewThreadSafeContextFromLLVMContext(context);
            let tsm = LLVMOrcCreateNewThreadSafeModule(ir, shared);
            LLVMOrcDisposeThreadSafeContext(shared);
            let error = LLVMOrcLLJITAddLLVMIRModule(
                self.jit,
                LLVMOrcLLJITGetMainJITDylib(self.jit),
                tsm,
            );
            if !error.is_null() {
                self.published.remove(&key);
                return Err(format!("{path}: {}", message(error)));
            }
        }
        self.bitcode_paths
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(path.to_owned());
        Ok(())
    }

    /// The address of a function (compiling it now if it has not been), or why not.
    pub fn lookup(&self, name: &str) -> Result<usize, String> {
        let name = CString::new(name).map_err(|_| "a name with a NUL".to_owned())?;
        let mut address = 0u64;
        // (a function is compiled when it is first looked up: what LLVM objected to in it is reported by now)
        let started = std::time::Instant::now();
        let error = unsafe { LLVMOrcLLJITLookup(self.jit, &mut address, name.as_ptr()) };
        if std::env::var_os("DARK_JIT_TRACE").is_some() {
            eprintln!("jit: lookup {name:?}: {:?} (at {:?})", started.elapsed(), trace_clock().elapsed());
        }
        let objections = self.take_diagnostics();
        if !objections.is_empty() {
            if !error.is_null() {
                let _ = message(error);
            }
            return Err(format!("LLVM refused the code:\n{}", objections.join("\n")));
        }
        if error.is_null() {
            Ok(address as usize)
        } else {
            Err(message(error))
        }
    }
}

impl Drop for OrcJit {
    fn drop(&mut self) {
        unsafe {
            if self.platform {
                let error = dark_lljit_deinitialize(self.jit as *mut _);
                if !error.is_null() {
                    let _ = shim_message(error);
                }
            }
            LLVMDisposeTargetMachine(self.machine);
            let error = LLVMOrcDisposeLLJIT(self.jit);
            if !error.is_null() {
                let _ = message(error);
            }
        }
    }
}

/// The VM's linker for static archives: ORC (see [`OrcJit::add_archive`]). Share the JIT with the tiering thread and the code it compiles can
/// call the archive's functions directly.
pub struct ArchiveLoader {
    pub jit: std::sync::Arc<OrcJit>,
}

impl dark_lang_dil::vm::library::ObjectLoader for ArchiveLoader {
    fn load(&self, path: &str, symbol: &str) -> Result<usize, String> {
        if path.ends_with(".bc") {
            self.jit.add_bitcode(path)?;
        } else {
            self.jit.add_archive(path)?;
        }
        let address = self
            .jit
            .lookup(symbol)
            .map_err(|e| format!("{path}: {e}"))?;
        // the member that defines the symbol is loaded now: run its static constructors (and those of the members it pulled in)
        self.jit
            .initialize()
            .map_err(|e| format!("{path}: initializers: {e}"))?;
        Ok(address)
    }

    fn define(&self, name: &str, address: usize) -> Result<(), String> {
        self.jit.define(name, address)
    }
}

/// LLVM's diagnostic handler: an error is kept for [`OrcJit::lookup`] to return (the default prints it and exits).
pub(crate) extern "C" fn on_diagnostic(info: llvm_sys::prelude::LLVMDiagnosticInfoRef, sink: *mut std::ffi::c_void) {
    use llvm_sys::core::{LLVMDisposeMessage, LLVMGetDiagInfoDescription, LLVMGetDiagInfoSeverity};
    // SAFETY: LLVM passes a live diagnostic; the description is a message we free
    unsafe {
        if LLVMGetDiagInfoSeverity(info) != llvm_sys::LLVMDiagnosticSeverity::LLVMDSError {
            return;
        }
        let text = LLVMGetDiagInfoDescription(info);
        let owned = CStr::from_ptr(text).to_string_lossy().into_owned();
        LLVMDisposeMessage(text);
        (*(sink as *const Sink)).lock().unwrap_or_else(|e| e.into_inner()).push(owned);
    }
}
