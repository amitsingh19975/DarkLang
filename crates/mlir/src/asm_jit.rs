//! Inline assembly for the VM: each block is compiled to a small native function, with no pass: the LLVM IR is one call of the assembly, built
//! directly, and LLVM only generates code for it (see [`dark_lang_dil::vm::asm`]).
//!
//! ```text
//! define i64 @__dark_asm_0(i64 %a, i64 %b) {
//!   %r = call i64 asm sideeffect "add x0, x0, x1", "={x0},{x0},{x1}"(i64 %a, i64 %b)
//!   ret i64 %r
//! }
//! ```
//!
//! With several outputs the assembly returns a struct, and the function takes a pointer for them: `void @f(…, ptr %out)` writes each to a 64-bit slot.

use std::{
    collections::HashMap,
    ffi::CString,
    sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}},
};

use dark_lang_dil::vm::{
    asm::{AsmCompiler, AsmSpec},
    ffi::Kind,
};
use llvm_sys::{
    LLVMInlineAsmDialect,
    core::*,
    prelude::{LLVMContextRef, LLVMModuleRef, LLVMTypeRef, LLVMValueRef},
};

use crate::orc::OrcJit;

/// Compiles the `asm.block`s the VM reaches, in a JIT it may share with the tiering thread (so native code can see the functions too).
pub struct AsmJit {
    orc: Arc<OrcJit>,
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
        AsmJit {
            orc,
            made: Mutex::new(HashMap::new()),
        }
    }
}

/// The LLVM type of a value that travels in or out of a block.
unsafe fn type_of(context: LLVMContextRef, kind: Kind) -> Result<LLVMTypeRef, String> {
    // SAFETY: the context is the caller's
    unsafe {
        Ok(match kind {
            Kind::Int { bits, .. } if bits <= 64 => LLVMIntTypeInContext(context, bits),
            Kind::F32 => LLVMFloatTypeInContext(context),
            Kind::F64 => LLVMDoubleTypeInContext(context),
            Kind::Ptr => LLVMPointerTypeInContext(context, 0),
            other => return Err(format!("a {other:?} cannot go in or out of a block")),
        })
    }
}

impl AsmCompiler for AsmJit {
    fn compile(&self, spec: &AsmSpec) -> Result<usize, String> {
        let key = format!("{spec:?}");
        if let Some(&done) = self.made.lock().expect("not poisoned").get(&key) {
            return Ok(done);
        }
        let name = format!("__dark_asm_{}", COUNT.fetch_add(1, Ordering::Relaxed));
        let buffered = spec.rets.len() > 1;
        // SAFETY: the context, module and builder are made and disposed here; the JIT takes the module and context over when it is added
        let address = unsafe {
            let context = LLVMContextCreate();
            let module = LLVMModuleCreateWithNameInContext(c"asm".as_ptr(), context);
            let built = build(context, module, &name, spec, buffered);
            if let Err(e) = built {
                LLVMDisposeModule(module);
                LLVMContextDispose(context);
                return Err(e);
            }
            self.orc.add_ir(context, module)?;
            self.orc.lookup(&name)?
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
    buffered: bool,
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
        // what the assembly returns, and what the function does
        let asm_ret = match outs.len() {
            0 => void,
            1 => outs[0],
            n => LLVMStructTypeInContext(context, outs.as_mut_ptr(), n as u32, 0),
        };
        let asm_type = LLVMFunctionType(asm_ret, params.as_mut_ptr(), params.len() as u32, 0);
        let pointer = LLVMPointerTypeInContext(context, 0);
        let own = params.len();
        if buffered {
            params.push(pointer);
        }
        let function_ret = if outs.len() == 1 { outs[0] } else { void };
        let function_type = LLVMFunctionType(function_ret, params.as_mut_ptr(), params.len() as u32, 0);
        let c_name = CString::new(name).map_err(|_| "a name with a NUL".to_owned())?;
        let function = LLVMAddFunction(module, c_name.as_ptr(), function_type);
        let entry = LLVMAppendBasicBlockInContext(context, function, c"entry".as_ptr());
        let builder = LLVMCreateBuilderInContext(context);
        LLVMPositionBuilderAtEnd(builder, entry);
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
        let mut args: Vec<LLVMValueRef> = (0..own as u32).map(|i| LLVMGetParam(function, i)).collect();
        let call = LLVMBuildCall2(builder, asm_type, asm, args.as_mut_ptr(), args.len() as u32, c"".as_ptr());
        if buffered {
            let out = LLVMGetParam(function, own as u32);
            let slot = LLVMInt64TypeInContext(context);
            for i in 0..outs.len() as u32 {
                let value = LLVMBuildExtractValue(builder, call, i, c"".as_ptr());
                let mut at = [LLVMConstInt(slot, u64::from(i), 0)];
                let address = LLVMBuildGEP2(builder, slot, out, at.as_mut_ptr(), 1, c"".as_ptr());
                LLVMBuildStore(builder, value, address);
            }
            LLVMBuildRetVoid(builder);
        } else if outs.len() == 1 {
            LLVMBuildRet(builder, call);
        } else {
            LLVMBuildRetVoid(builder);
        }
        LLVMDisposeBuilder(builder);
        Ok(())
    }
}
