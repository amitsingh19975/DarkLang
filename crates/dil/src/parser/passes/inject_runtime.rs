//! `inject-runtime`: the functions the VM provides are declared for a module that uses them.
//!
//! `memref.alloc`, `dealloc`, `realloc` and `copy` lower to calls of `malloc`, `free`, `realloc` and `memcpy` (so does a union that is copied), and a program may
//! call them itself. The VM has them, so the program need not say what they are: when a module uses `memref`, `tensor` or `union` ops, or calls one of them by
//! name, and does not declare it, this adds `func.func private @name(…)` to the module, in time for the checks (so a call of `@malloc` resolves) and the
//! lowering. A function the module declares or defines under one of the names is left as it is.
//!
//! It runs first in what the VM runs on a module (`VM_CHECKS`), whether the module was parsed or built. The JIT does not need it: MLIR lowers `memref` to
//! `malloc` and `free` by itself, and a declaration there would be defined twice.

use ahash::AHashSet;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::OpId,
        loc::TokenSpanIndex,
        module::Module,
        types::{Type, TypeSig},
    },
    pass::{ChangeSet, Effect, MutationEvent, Pass, PassCx, PassResult, Place},
};

/// `malloc`, `free`, `realloc` and `memcpy`: name, parameters and results, where `true` is `index` and `false` is `ptr`.
const RUNTIME: [(&str, &[bool], &[bool]); 4] = [
    ("malloc", &[true], &[false]),
    ("free", &[false], &[]),
    ("realloc", &[false, true], &[false]),
    ("memcpy", &[false, false, true], &[]),
];

#[derive(Clone, Copy, Default)]
pub struct InjectRuntimePass;

/// The names of the functions the module defines or declares at its top, and of the runtime functions it calls.
fn survey(module: &Module, ctx: &crate::parser::ir::context::Context) -> (AHashSet<String>, AHashSet<String>, bool) {
    let have: AHashSet<String> = module
        .block_ops(module.module_block())
        .filter(|&op| module.op(op).sym_name.is_valid())
        .map(|op| module.get_ident(module.op(op).sym_name).to_owned())
        .collect();
    let callee_key = module.attr_key("callee");
    let mut called = AHashSet::new();
    let mut uses_memory = false;
    for (_, op) in module.ops.iter() {
        let name = module.get_string(op.name);
        if name.starts_with("memref.") || name.starts_with("tensor.") || name.starts_with("union.") {
            uses_memory = true;
        } else if name == "func.call" {
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) {
                if let Some(AttrValue::SymbolRef(path, _)) = items
                    .iter()
                    .find(|(k, _)| *k == callee_key)
                    .and_then(|(_, v)| ctx.get_attr(*v))
                {
                    if let Some(last) = path.last() {
                        called.insert(module.get_ident(*last).to_owned());
                    }
                }
            }
        }
    }
    (have, called, uses_memory)
}

impl Pass for InjectRuntimePass {
    fn name(&self) -> &'static str {
        "inject-runtime"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let missing: Vec<usize> = {
            let module = cx.module();
            if target != module.root {
                return Ok(());
            }
            let (have, called, uses_memory) = survey(module, ctx);
            (0..RUNTIME.len())
                .filter(|&i| {
                    let name = RUNTIME[i].0;
                    !have.contains(name) && (uses_memory || called.contains(name))
                })
                .collect()
        };
        if missing.is_empty() {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        let block = ed.module().module_block();
        let (index, pointer) = (ctx.intern_type(Type::Index), ctx.intern_type(Type::Ptr));
        let types = |flags: &[bool]| flags.iter().map(|&i| if i { index } else { pointer }).collect();
        for i in missing {
            let (name, params, results) = RUNTIME[i];
            let function_type = ctx.intern_type(Type::Func(TypeSig {
                inputs: types(params),
                outputs: types(results),
            }));
            let (type_attr, name_attr, visibility) = {
                let module = ed.module();
                let text = module.intern_string(name);
                let private = module.intern_string("private");
                (
                    ctx.intern_attr(AttrValue::Type(function_type, TokenSpanIndex::INVALID)),
                    ctx.intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID)),
                    ctx.intern_attr(AttrValue::Str(private, TokenSpanIndex::INVALID)),
                )
            };
            let op = ed.create_op_at(
                ctx,
                Place::End(block),
                "func.func",
                &[],
                &[],
                &[
                    ("function_type", type_attr),
                    ("sym_name", name_attr),
                    ("sym_visibility", visibility),
                ],
                &[],
            );
            let (module, _, log) = ed.parts();
            let ident = module.intern_ident(name);
            module.op_mut(op).sym_name = ident;
            if let Some(table) = module.enclosing_table(module.op(op).parent) {
                module.symbols.define(table, ident, op, TokenIndex::INVALID);
            }
            log.push(MutationEvent {
                changes: ChangeSet::STRUCTURE | ChangeSet::SYMBOLS,
                op: module.root,
            });
        }
        Ok(())
    }
}
