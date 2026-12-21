//! Inline assembly in the VM: an `asm.block` is compiled to a small native function, which the VM calls.
//!
//! The VM cannot interpret machine code, and compiling the whole function a block is in would cost the start-up time the VM exists to save. So when the
//! interpreter reaches an `asm.block` it asks an [`AsmCompiler`] (installed by the host; the JIT in `dark-lang-mlir` is one) for a function that is just the
//! block: its parameters are the block's inputs and it returns the outputs. No pass runs; the assembly goes straight to the function. The function is
//! kept for the next time the block runs.
//!
//! The function is a *boxed entry* with one slot for each result, `void(args, rets)`: `args` is a slot for each input (the encoding of
//! [`boxed`]: an integer or float in the slot, a vector as the address of its lanes), and `rets` a slot for each output, where a vector output's slot
//! holds the address of room the caller made for its lanes. Every integer up to 128 bits, `f16`, `bf16`, `f32`, `f64`, pointers and fixed vectors can go in
//! and out, not only what the C ABI has.

use std::sync::Arc;

use crate::parser::ir::{context::Context, ids::OpId, module::Module};

use super::{
    Value, Vm,
    boxed::{self, RawValue},
    ffi::{Kind, Scalar},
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

/// Turns an [`AsmSpec`] into the address of a native function that is a boxed entry with a slot for each result (see the module).
pub trait AsmCompiler: Send + Sync {
    fn compile(&self, spec: &AsmSpec) -> Result<usize, String>;
}

/// A compiled block.
pub(super) struct Thunk {
    address: usize,
    params: Vec<Kind>,
    rets: Vec<Kind>,
}

/// What an `asm.block` is for an assembler: its text, constraints and the types it takes and gives (a device compiler reads it too).
pub fn spec_of(ctx: &Context, module: &Module, block: OpId) -> Result<AsmSpec, String> {
    crate::parser::passes::asm_to_llvm::thunk_spec(ctx, module, block)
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
                // the VM runs the block on the host: device assembly has no host to run on
                let arch = crate::parser::passes::asm_to_llvm::arch_of(module, ctx, op);
                crate::parser::passes::asm_to_llvm::host_can_assemble(module, arch)?;
                let spec = crate::parser::passes::asm_to_llvm::thunk_spec(ctx, module, op)?;
                let address = compiler.compile(&spec)?;
                let thunk = Arc::new(Thunk {
                    address,
                    params: spec.params,
                    rets: spec.rets,
                });
                self.inner.asm_thunks.insert(key, thunk.clone());
                thunk
            }
        };
        if args.len() != thunk.params.len() {
            return Err(format!("a block takes {} inputs, got {}", thunk.params.len(), args.len()));
        }
        // the inputs in slots (a wide value or a vector is in memory that `scratch` keeps), a slot for each output, and room for the lanes of a vector output
        let mut scratch = Vec::new();
        let mut raw: Vec<RawValue> = thunk
            .params
            .iter()
            .zip(args)
            .map(|(kind, value)| boxed::to_raw(*kind, value, &mut scratch))
            .collect::<Result<_, _>>()?;
        let mut slots = vec![RawValue::default(); thunk.rets.len()];
        let mut rooms: Vec<Vec<u8>> = Vec::new();
        for (slot, kind) in slots.iter_mut().zip(&thunk.rets) {
            if let Kind::Vector { elem, lanes } = kind {
                let mut room = vec![0u8; Scalar::bytes(*elem) * *lanes as usize];
                slot.lo = room.as_mut_ptr() as u64;
                rooms.push(room);
            }
        }
        // SAFETY: the function was compiled from this block as a boxed entry with these slots
        unsafe {
            let entry: boxed::BoxedFn = std::mem::transmute(thunk.address);
            entry(raw.as_mut_ptr(), slots.as_mut_ptr());
        }
        let _keep = (&scratch, &rooms);
        Ok(thunk
            .rets
            .iter()
            .zip(&slots)
            // SAFETY: the function wrote a value of each kind to its slot (a vector to the room its slot points at)
            .map(|(kind, slot)| unsafe { boxed::from_raw(*kind, *slot) })
            .collect())
    }

    /// JIT-compiles and runs an `llvm.inline_asm` op on `args` via the installed [`AsmCompiler`] (`AsmJit`).
    pub(crate) fn run_llvm_inline_asm(
        &self,
        ctx: &Context,
        module: &Module,
        op: OpId,
        args: &[Value],
    ) -> Result<Vec<Value>, String> {
        use crate::parser::ir::{attr::AttrValue, types::Type};

        let od = module.op(op);
        let packed_struct = match &od.results[..] {
            [(r, _)] => matches!(ctx.get_type(module.value(*r).ty.base()), Some(Type::Struct { .. })),
            _ => false,
        };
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
                    .ok_or("llvm.inline_asm needs an assembler: install one with `Vm::set_asm_compiler` (the JIT has one)")?;
                let get_attr = |wanted: &str| -> Option<&AttrValue> {
                    let AttrValue::Dict(entries, _) = ctx.get_attr(od.attrs)? else {
                        return None;
                    };
                    entries
                        .iter()
                        .find(|(k, _)| module.get_string(*k) == wanted)
                        .and_then(|(_, v)| ctx.get_attr(*v))
                };
                let raw_text = match get_attr("asm_string") {
                    Some(AttrValue::Str(s, _)) => module.get_string(*s).to_owned(),
                    _ => return Err("llvm.inline_asm has no `asm_string` attribute".into()),
                };
                let constraints = match get_attr("constraints") {
                    Some(AttrValue::Str(s, _)) => module.get_string(*s).to_owned(),
                    _ => return Err("llvm.inline_asm has no `constraints` attribute".into()),
                };
                let side_effects = get_attr("has_side_effects").is_some();
                let is_intel = matches!(
                    get_attr("asm_dialect"),
                    Some(AttrValue::Int(id, _)) if module.get_int(*id) == Some(1)
                );
                let host_arch = std::env::consts::ARCH.to_owned();
                let text = if is_intel && host_arch == "x86_64" {
                    format!(".intel_syntax noprefix\n{raw_text}\n.att_syntax prefix")
                } else {
                    raw_text
                };
                let params: Vec<Kind> = od
                    .operands
                    .iter()
                    .map(|o| Kind::of_scalar(ctx, module.value(o.value).ty))
                    .collect::<Result<_, _>>()?;
                let rets: Vec<Kind> = if packed_struct {
                    let rty = module.value(od.results[0].0).ty;
                    let Some(Type::Struct { fields, .. }) = ctx.get_type(rty.base()).cloned() else {
                        unreachable!()
                    };
                    fields
                        .iter()
                        .map(|f| Kind::of_scalar(ctx, f.ty))
                        .collect::<Result<_, _>>()?
                } else {
                    od.results
                        .iter()
                        .map(|(r, _)| Kind::of_scalar(ctx, module.value(*r).ty))
                        .collect::<Result<_, _>>()?
                };
                let spec = AsmSpec {
                    arch: host_arch,
                    text,
                    constraints,
                    side_effects,
                    params,
                    rets,
                };
                let address = compiler.compile(&spec)?;
                let thunk = Arc::new(Thunk {
                    address,
                    params: spec.params,
                    rets: spec.rets,
                });
                self.inner.asm_thunks.insert(key, thunk.clone());
                thunk
            }
        };
        if args.len() != thunk.params.len() {
            return Err(format!(
                "llvm.inline_asm takes {} inputs, got {}",
                thunk.params.len(),
                args.len()
            ));
        }
        let mut scratch = Vec::new();
        let mut raw: Vec<RawValue> = thunk
            .params
            .iter()
            .zip(args)
            .map(|(kind, value)| boxed::to_raw(*kind, value, &mut scratch))
            .collect::<Result<_, _>>()?;
        let mut slots = vec![RawValue::default(); thunk.rets.len()];
        let mut rooms: Vec<Vec<u8>> = Vec::new();
        for (slot, kind) in slots.iter_mut().zip(&thunk.rets) {
            if let Kind::Vector { elem, lanes } = kind {
                let mut room = vec![0u8; Scalar::bytes(*elem) * *lanes as usize];
                slot.lo = room.as_mut_ptr() as u64;
                rooms.push(room);
            }
        }
        // SAFETY: the function was compiled from this op as a boxed entry with these slots
        unsafe {
            let entry: boxed::BoxedFn = std::mem::transmute(thunk.address);
            entry(raw.as_mut_ptr(), slots.as_mut_ptr());
        }
        let _keep = (&scratch, &rooms);
        let out: Vec<Value> = thunk
            .rets
            .iter()
            .zip(&slots)
            // SAFETY: the function wrote a value of each kind to its slot
            .map(|(kind, slot)| unsafe { boxed::from_raw(*kind, *slot) })
            .collect();
        if packed_struct {
            Ok(vec![Value::Struct(Arc::new(out))])
        } else {
            Ok(out)
        }
    }
}
