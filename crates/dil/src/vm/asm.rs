//! Inline assembly in the VM: an `asm.block` is compiled to a small native function, which the VM calls.
//!
//! The VM cannot interpret machine code, and compiling the whole function a block is in would cost the start-up time the VM exists to save. So when the
//! interpreter reaches an `asm.block` it asks an [`AsmCompiler`] (installed by the host; the JIT in `dark-lang-mlir` is one) for a function that is just the
//! block: its parameters are the block's inputs and it returns the outputs. No pass runs; the assembly goes straight to the function. The function is
//! kept for the next time the block runs, and called through libffi like any C function.
//!
//! The function's C signature: `ret(params...)` for no output or one, and `void(params..., out*)` for several, which are written to `out` as 64-bit slots
//! in order (a slot holds a value of the kind the output has, in its low bytes).

use std::sync::Arc;

use crate::parser::ir::{context::Context, ids::OpId, module::Module};

use super::{
    Value, Vm,
    boxed::{self, RawValue},
    ffi::{self, Kind, Signature},
};

/// What a block needs of an assembler: the text LLVM's assembler reads, its constraint string, and the types of the inputs and outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct AsmSpec {
    pub arch: String,
    /// The assembly (an x86 block is wrapped in `.intel_syntax noprefix` and back).
    pub text: String,
    /// The constraints of LLVM's inline assembly (`={x0},{x0},~{x9}`...).
    pub constraints: String,
    pub side_effects: bool,
    pub params: Vec<Kind>,
    pub rets: Vec<Kind>,
}

/// Turns an [`AsmSpec`] into the address of a native function with the signature described above.
pub trait AsmCompiler: Send + Sync {
    fn compile(&self, spec: &AsmSpec) -> Result<usize, String>;
}

/// A compiled block.
pub(super) struct Thunk {
    address: usize,
    sig: Signature,
    rets: Vec<Kind>,
    buffered: bool,
}

impl AsmSpec {
    /// The C signature of the function that is compiled for this block.
    pub fn signature(&self) -> Signature {
        let mut params = self.params.clone();
        let ret = match self.rets.as_slice() {
            [] => Kind::Void,
            [one] => *one,
            _ => {
                params.push(Kind::Ptr);
                Kind::Void
            }
        };
        Signature {
            params,
            ret,
            variadic: false,
            abi: None,
        }
    }
}

impl Vm {
    /// Installs (or removes) what compiles the `asm.block`s the interpreter reaches. Without one, a block is an error when it runs.
    pub fn set_asm_compiler(&self, compiler: Option<Arc<dyn AsmCompiler>>) {
        *self.inner.asm.write().expect("not poisoned") = compiler;
    }

    /// Runs the block `op` of `module` on `args`.
    pub(crate) fn run_asm(
        &self,
        ctx: &Context,
        module: &Module,
        op: OpId,
        args: &[Value],
    ) -> Result<Vec<Value>, String> {
        let key = (module as *const Module as usize, op);
        let thunk = match self.inner.asm_thunks.get(&key) {
            Some(t) => t.clone(),
            None => {
                let compiler = self
                    .inner
                    .asm
                    .read()
                    .expect("not poisoned")
                    .clone()
                    .ok_or("inline assembly needs an assembler: install one with `Vm::set_asm_compiler` (the JIT has one)")?;
                let spec = crate::parser::passes::asm_to_llvm::thunk_spec(ctx, module, op)?;
                let address = compiler.compile(&spec)?;
                let thunk = Arc::new(Thunk {
                    address,
                    sig: spec.signature(),
                    buffered: spec.rets.len() > 1,
                    rets: spec.rets,
                });
                self.inner.asm_thunks.insert(key, thunk.clone());
                thunk
            }
        };
        let mut all = args.to_vec();
        let mut slots = vec![0u64; thunk.rets.len()];
        if thunk.buffered {
            all.push(Value::Int(slots.as_mut_ptr() as i64));
        }
        // SAFETY: the function was compiled from this block for exactly this signature
        let returned = unsafe { ffi::call(thunk.address, &thunk.sig, &all)? };
        if thunk.buffered {
            Ok(thunk
                .rets
                .iter()
                .zip(&slots)
                // SAFETY: the function wrote a value of each kind to its slot
                .map(|(k, slot)| unsafe { boxed::from_raw(*k, RawValue { lo: *slot, hi: 0 }) })
                .collect())
        } else if thunk.rets.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![returned])
        }
    }
}
