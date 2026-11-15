//! Inline assembly for the VM: each block is compiled to a small native function, with no pass: the LLVM IR is the block's assembly as one call, built
//! directly, and LLVM only generates code for it (see [`dark_lang_dil::vm::asm`]).
//!
//! The function is a boxed entry with a slot for each output, so every kind of value the VM has can go in and out (integers up to 128 bits, `f16`, `bf16`,
//! `f32`, `f64`, pointers, fixed vectors), not only what the C ABI has:
//!
//! ```text
//! define void @__dark_asm_0(!llvm.ptr %args, !llvm.ptr %rets) {
//!   %a0 = load i128, !llvm.ptr %args            ; slot 0: trunc / bitcast / inttoptr to the input's type
//!   %a1 = load i128, !llvm.ptr (%args + 16)
//!   %r  = call i64 asm sideeffect "add x0, x0, x1", "={x0},{x0},{x1}"(i64 %a, i64 %b)
//!   store i128 (zext %r), !llvm.ptr %rets       ; slot 0 of the outputs
//!   ret void
//! }
//! ```
//!
//! A vector input's slot holds the address of its lanes, and a vector output's the address of room for them.

use std::{
    collections::HashMap,
    ffi::CString,
    sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}},
};

use dark_lang_dil::vm::{
    asm::{AsmCompiler, AsmSpec},
    ffi::{Kind, Scalar},
};
use llvm_sys::{
    LLVMInlineAsmDialect,
    core::*,
    prelude::{LLVMBuilderRef, LLVMContextRef, LLVMModuleRef, LLVMTypeRef, LLVMValueRef},
};

use crate::orc::OrcJit;

/// Compiles the `asm.block`s the VM reaches, in a JIT it may share with the tiering thread (so native code can see the functions too).
pub struct AsmJit {
    /// The JIT, made when the first block is compiled when this was built with [`AsmJit::lazy`].
    orc: std::sync::OnceLock<Result<Arc<OrcJit>, String>>,
    /// A block compiled already, by what it is.
    made: Mutex<HashMap<String, usize>>,
}

/// Names are unique across every `AsmJit` of the process, which may share a JIT.
static COUNT: AtomicUsize = AtomicUsize::new(0);

impl AsmJit {
    pub fn new() -> Result<AsmJit, String> {
        Ok(AsmJit::with_jit(Arc::new(OrcJit::new()?)))
    }

    pub fn with_jit(orc: Arc<OrcJit>) -> AsmJit {
        let jit = AsmJit::lazy();
        let _ = jit.orc.set(Ok(orc));
        jit
    }

    /// An assembler that makes its JIT when the first block is compiled, so installing it costs nothing for a program that has none.
    pub fn lazy() -> AsmJit {
        AsmJit {
            orc: std::sync::OnceLock::new(),
            made: Mutex::new(HashMap::new()),
        }
    }

    fn jit(&self) -> Result<&Arc<OrcJit>, String> {
        self.orc
            .get_or_init(|| OrcJit::new().map(Arc::new))
            .as_ref()
            .map_err(|e| e.clone())
    }
}

/// The LLVM type of a value that travels in or out of a block.
unsafe fn type_of(context: LLVMContextRef, kind: Kind) -> Result<LLVMTypeRef, String> {
    // SAFETY: the context is the caller's
    unsafe {
        Ok(match kind {
            Kind::Int { bits, .. } if bits <= 128 => LLVMIntTypeInContext(context, bits),
            Kind::F16 => LLVMHalfTypeInContext(context),
            Kind::BF16 => LLVMBFloatTypeInContext(context),
            Kind::F32 => LLVMFloatTypeInContext(context),
            Kind::F64 => LLVMDoubleTypeInContext(context),
            Kind::F80 => LLVMX86FP80TypeInContext(context),
            Kind::F128 => LLVMFP128TypeInContext(context),
            Kind::PpcF128 => LLVMPPCFP128TypeInContext(context),
            Kind::Ptr => LLVMPointerTypeInContext(context, 0),
            Kind::Vector { elem, lanes } => {
                let element = match elem {
                    Scalar::Int { bits, .. } => LLVMIntTypeInContext(context, bits),
                    Scalar::F16 => LLVMHalfTypeInContext(context),
                    Scalar::BF16 => LLVMBFloatTypeInContext(context),
                    Scalar::F32 => LLVMFloatTypeInContext(context),
                    Scalar::F64 => LLVMDoubleTypeInContext(context),
                    other => return Err(format!("a vector of {other:?} cannot go in or out of a block")),
                };
                LLVMVectorType(element, lanes)
            }
            other => return Err(format!("a {other:?} cannot go in or out of a block")),
        })
    }
}

/// The address of slot `i` of the array at `base` (a slot is 16 bytes).
unsafe fn slot(context: LLVMContextRef, builder: LLVMBuilderRef, base: LLVMValueRef, i: u32) -> LLVMValueRef {
    // SAFETY: the builder and the context are the caller's
    unsafe {
        let byte = LLVMInt8TypeInContext(context);
        let mut at = [LLVMConstInt(LLVMInt64TypeInContext(context), u64::from(i) * 16, 0)];
        LLVMBuildGEP2(builder, byte, base, at.as_mut_ptr(), 1, c"".as_ptr())
    }
}

/// The input in slot `address`, as a value of the type `kind` has.
unsafe fn decode(
    context: LLVMContextRef,
    builder: LLVMBuilderRef,
    address: LLVMValueRef,
    kind: Kind,
) -> Result<LLVMValueRef, String> {
    // SAFETY: the builder and the context are the caller's
    unsafe {
        let wide = LLVMIntTypeInContext(context, 128);
        let word = LLVMInt64TypeInContext(context);
        let pointer = LLVMPointerTypeInContext(context, 0);
        let load = |ty: LLVMTypeRef, from: LLVMValueRef, align: u32| {
            let v = LLVMBuildLoad2(builder, ty, from, c"".as_ptr());
            LLVMSetAlignment(v, align);
            v
        };
        let target = type_of(context, kind)?;
        Ok(match kind {
            Kind::Int { bits: 128, .. } => load(wide, address, 8),
            Kind::Int { .. } => LLVMBuildTrunc(builder, load(wide, address, 8), target, c"".as_ptr()),
            Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 => {
                let bits = match kind {
                    Kind::F16 | Kind::BF16 => 16,
                    Kind::F32 => 32,
                    _ => 64,
                };
                let narrow = LLVMBuildTrunc(builder, load(wide, address, 8), LLVMIntTypeInContext(context, bits), c"".as_ptr());
                LLVMBuildBitCast(builder, narrow, target, c"".as_ptr())
            }
            Kind::F80 => {
                let narrow = LLVMBuildTrunc(builder, load(wide, address, 8), LLVMIntTypeInContext(context, 80), c"".as_ptr());
                LLVMBuildBitCast(builder, narrow, target, c"".as_ptr())
            }
            Kind::F128 | Kind::PpcF128 => LLVMBuildBitCast(builder, load(wide, address, 8), target, c"".as_ptr()),
            Kind::Ptr => {
                let narrow = LLVMBuildTrunc(builder, load(wide, address, 8), word, c"".as_ptr());
                LLVMBuildIntToPtr(builder, narrow, pointer, c"".as_ptr())
            }
            // the slot holds the address of the lanes, laid out as in memory
            Kind::Vector { .. } => {
                let lanes = LLVMBuildIntToPtr(builder, load(word, address, 8), pointer, c"".as_ptr());
                load(target, lanes, 1)
            }
            other => return Err(format!("a {other:?} cannot go in or out of a block")),
        })
    }
}

/// Writes the output `value` of type `kind` to slot `address`.
unsafe fn encode(
    context: LLVMContextRef,
    builder: LLVMBuilderRef,
    address: LLVMValueRef,
    value: LLVMValueRef,
    kind: Kind,
) -> Result<(), String> {
    // SAFETY: the builder and the context are the caller's
    unsafe {
        let wide = LLVMIntTypeInContext(context, 128);
        let word = LLVMInt64TypeInContext(context);
        let pointer = LLVMPointerTypeInContext(context, 0);
        let store = |v: LLVMValueRef, to: LLVMValueRef, align: u32| {
            let s = LLVMBuildStore(builder, v, to);
            LLVMSetAlignment(s, align);
        };
        match kind {
            Kind::Int { bits: 128, .. } => store(value, address, 8),
            Kind::Int { .. } => store(LLVMBuildZExt(builder, value, wide, c"".as_ptr()), address, 8),
            Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 => {
                let bits = match kind {
                    Kind::F16 | Kind::BF16 => 16,
                    Kind::F32 => 32,
                    _ => 64,
                };
                let as_int = LLVMBuildBitCast(builder, value, LLVMIntTypeInContext(context, bits), c"".as_ptr());
                store(LLVMBuildZExt(builder, as_int, wide, c"".as_ptr()), address, 8);
            }
            Kind::F80 => {
                let as_int = LLVMBuildBitCast(builder, value, LLVMIntTypeInContext(context, 80), c"".as_ptr());
                store(LLVMBuildZExt(builder, as_int, wide, c"".as_ptr()), address, 8);
            }
            Kind::F128 | Kind::PpcF128 => store(LLVMBuildBitCast(builder, value, wide, c"".as_ptr()), address, 8),
            Kind::Ptr => {
                let as_int = LLVMBuildPtrToInt(builder, value, word, c"".as_ptr());
                store(LLVMBuildZExt(builder, as_int, wide, c"".as_ptr()), address, 8);
            }
            // the caller put the address of room for the lanes in the slot
            Kind::Vector { .. } => {
                let room = {
                    let v = LLVMBuildLoad2(builder, word, address, c"".as_ptr());
                    LLVMSetAlignment(v, 8);
                    LLVMBuildIntToPtr(builder, v, pointer, c"".as_ptr())
                };
                store(value, room, 1);
            }
            other => return Err(format!("a {other:?} cannot go in or out of a block")),
        }
        Ok(())
    }
}

/// The architecture of this machine, as the blocks name it.
fn host_arch() -> &'static str {
    match std::env::consts::ARCH {
        "arm64" => "aarch64",
        other => other,
    }
}

impl AsmJit {
    /// Assembles the block for `triple` (`x86_64-unknown-linux-gnu`, `riscv64-unknown-linux-gnu`...) into an object file and returns its bytes. Nothing is run:
    /// this is how a block for another architecture is checked on a machine that cannot run it (LLVM's assembler reads the text, so a wrong
    /// instruction, operand or label is an error here). The file is the format of the triple, so what is checked is what that target would link.
    pub fn assemble(spec: &AsmSpec, triple: &str) -> Result<Vec<u8>, String> {
        AsmJit::assemble_as(spec, triple, "thunk")
    }

    /// [`AsmJit::assemble`], with the function the object defines called `name` (a boxed entry, see the module).
    pub fn assemble_as(spec: &AsmSpec, triple: &str, name: &str) -> Result<Vec<u8>, String> {
        use llvm_sys::{
            target::{
                LLVM_InitializeAllAsmParsers, LLVM_InitializeAllAsmPrinters, LLVM_InitializeAllTargetInfos,
                LLVM_InitializeAllTargetMCs, LLVM_InitializeAllTargets,
            },
            target_machine::*,
        };
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            let _only_one = crate::orc::TARGET_REGISTRATION.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: LLVM's own initialization, once
            unsafe {
                LLVM_InitializeAllTargetInfos();
                LLVM_InitializeAllTargets();
                LLVM_InitializeAllTargetMCs();
                LLVM_InitializeAllAsmParsers();
                LLVM_InitializeAllAsmPrinters();
            }
        });
        let triple_c = CString::new(triple).map_err(|_| "a triple with a NUL".to_owned())?;
        // SAFETY: the context, module, machine and buffer are made and disposed here
        unsafe {
            let context = LLVMContextCreate();
            let module = LLVMModuleCreateWithNameInContext(c"asm".as_ptr(), context);
            let sink = Arc::new(crate::orc::Sink::default());
            LLVMContextSetDiagnosticHandler(
                context,
                Some(crate::orc::on_diagnostic),
                Arc::as_ptr(&sink) as *mut std::ffi::c_void,
            );
            let cleanup = |machine: Option<LLVMTargetMachineRef>| {
                if let Some(m) = machine {
                    LLVMDisposeTargetMachine(m);
                }
                LLVMDisposeModule(module);
                LLVMContextDispose(context);
            };
            if let Err(e) = build(context, module, name, spec) {
                cleanup(None);
                return Err(e);
            }
            LLVMSetTarget(module, triple_c.as_ptr());
            let mut target: LLVMTargetRef = std::ptr::null_mut();
            let mut error: *mut std::ffi::c_char = std::ptr::null_mut();
            if LLVMGetTargetFromTriple(triple_c.as_ptr(), &mut target, &mut error) != 0 {
                let why = std::ffi::CStr::from_ptr(error).to_string_lossy().into_owned();
                LLVMDisposeMessage(error);
                cleanup(None);
                return Err(format!("{triple}: {why}"));
            }
            // (what a Linux toolchain for the architecture links with: RISC-V's default is the soft-float ABI, and `gcc` on riscv64 is `lp64d`)
            let riscv = triple.starts_with("riscv64");
            let options = LLVMCreateTargetMachineOptions();
            LLVMTargetMachineOptionsSetCPU(options, if riscv { c"generic-rv64".as_ptr() } else { c"generic".as_ptr() });
            LLVMTargetMachineOptionsSetFeatures(options, if riscv { c"+m,+a,+f,+d,+c".as_ptr() } else { c"".as_ptr() });
            if riscv {
                LLVMTargetMachineOptionsSetABI(options, c"lp64d".as_ptr());
            }
            LLVMTargetMachineOptionsSetCodeGenOptLevel(options, LLVMCodeGenOptLevel::LLVMCodeGenLevelDefault);
            LLVMTargetMachineOptionsSetRelocMode(options, LLVMRelocMode::LLVMRelocPIC);
            let machine = LLVMCreateTargetMachineWithOptions(target, triple_c.as_ptr(), options);
            LLVMDisposeTargetMachineOptions(options);
            let layout = LLVMCreateTargetDataLayout(machine);
            let text = llvm_sys::target::LLVMCopyStringRepOfTargetData(layout);
            LLVMSetDataLayout(module, text);
            LLVMDisposeMessage(text);
            llvm_sys::target::LLVMDisposeTargetData(layout);
            let mut buffer: llvm_sys::prelude::LLVMMemoryBufferRef = std::ptr::null_mut();
            let mut error: *mut std::ffi::c_char = std::ptr::null_mut();
            let failed = LLVMTargetMachineEmitToMemoryBuffer(
                machine,
                module,
                LLVMCodeGenFileType::LLVMObjectFile,
                &mut error,
                &mut buffer,
            ) != 0;
            let result: Result<Vec<u8>, String> = if failed {
                let why = std::ffi::CStr::from_ptr(error).to_string_lossy().into_owned();
                LLVMDisposeMessage(error);
                Err(why)
            } else {
                let start = LLVMGetBufferStart(buffer) as *const u8;
                let bytes = std::slice::from_raw_parts(start, LLVMGetBufferSize(buffer)).to_vec();
                LLVMDisposeMemoryBuffer(buffer);
                Ok(bytes)
            };
            cleanup(Some(machine));
            let objections: Vec<String> = std::mem::take(&mut *sink.lock().unwrap_or_else(|e| e.into_inner()));
            if !objections.is_empty() {
                return Err(format!("the assembler for {triple} refused the block:\n{}", objections.join("\n")));
            }
            result.map_err(|why| format!("{triple}: {why}"))
        }
    }
}

impl AsmCompiler for AsmJit {
    fn compile(&self, spec: &AsmSpec) -> Result<usize, String> {
        if spec.arch != host_arch() {
            return Err(format!(
                "this block is for {} and this machine is {}: it cannot run here (`AsmJit::assemble` checks that it assembles)",
                spec.arch,
                host_arch()
            ));
        }
        let key = format!("{spec:?}");
        if let Some(&done) = self.made.lock().expect("not poisoned").get(&key) {
            return Ok(done);
        }
        let name = format!("__dark_asm_{}", COUNT.fetch_add(1, Ordering::Relaxed));
        // SAFETY: the context, module and builder are made and disposed here; the JIT takes the module and context over when it is added
        let address = unsafe {
            let context = LLVMContextCreate();
            let module = LLVMModuleCreateWithNameInContext(c"asm".as_ptr(), context);
            let built = build(context, module, &name, spec);
            if let Err(e) = built {
                LLVMDisposeModule(module);
                LLVMContextDispose(context);
                return Err(e);
            }
            let orc = self.jit()?;
            orc.add_ir(context, module)?;
            orc.lookup(&name)?
        };
        self.made.lock().expect("not poisoned").insert(key, address);
        Ok(address)
    }
}

/// Builds `name` in `module`: the function of `spec`.
unsafe fn build(
    context: LLVMContextRef,
    module: LLVMModuleRef,
    name: &str,
    spec: &AsmSpec,
) -> Result<(), String> {
    // SAFETY: everything belongs to `context`, which the caller keeps alive
    unsafe {
        let mut params: Vec<LLVMTypeRef> = spec
            .params
            .iter()
            .map(|k| type_of(context, *k))
            .collect::<Result<_, _>>()?;
        let mut outs: Vec<LLVMTypeRef> = spec
            .rets
            .iter()
            .map(|k| type_of(context, *k))
            .collect::<Result<_, _>>()?;
        let void = LLVMVoidTypeInContext(context);
        // what the assembly returns: nothing, a value, or a struct of them
        let asm_ret = match outs.len() {
            0 => void,
            1 => outs[0],
            n => LLVMStructTypeInContext(context, outs.as_mut_ptr(), n as u32, 0),
        };
        let asm_type = LLVMFunctionType(asm_ret, params.as_mut_ptr(), params.len() as u32, 0);
        let pointer = LLVMPointerTypeInContext(context, 0);
        let mut entry_params = [pointer, pointer];
        let function_type = LLVMFunctionType(void, entry_params.as_mut_ptr(), 2, 0);
        let c_name = CString::new(name).map_err(|_| "a name with a NUL".to_owned())?;
        let function = LLVMAddFunction(module, c_name.as_ptr(), function_type);
        let entry = LLVMAppendBasicBlockInContext(context, function, c"entry".as_ptr());
        let builder = LLVMCreateBuilderInContext(context);
        LLVMPositionBuilderAtEnd(builder, entry);
        let (args, rets) = (LLVMGetParam(function, 0), LLVMGetParam(function, 1));
        let asm: LLVMValueRef = LLVMGetInlineAsm(
            asm_type,
            spec.text.as_ptr() as *const _,
            spec.text.len(),
            spec.constraints.as_ptr() as *const _,
            spec.constraints.len(),
            i32::from(spec.side_effects),
            0,
            LLVMInlineAsmDialect::LLVMInlineAsmDialectATT,
            0,
        );
        let mut inputs: Vec<LLVMValueRef> = Vec::new();
        for (i, kind) in spec.params.iter().enumerate() {
            inputs.push(decode(context, builder, slot(context, builder, args, i as u32), *kind)?);
        }
        let call = LLVMBuildCall2(builder, asm_type, asm, inputs.as_mut_ptr(), inputs.len() as u32, c"".as_ptr());
        match spec.rets.len() {
            0 => {}
            1 => encode(context, builder, rets, call, spec.rets[0])?,
            _ => {
                for (i, kind) in spec.rets.iter().enumerate() {
                    let value = LLVMBuildExtractValue(builder, call, i as u32, c"".as_ptr());
                    encode(context, builder, slot(context, builder, rets, i as u32), value, *kind)?;
                }
            }
        }
        LLVMBuildRetVoid(builder);
        LLVMDisposeBuilder(builder);
        Ok(())
    }
}
