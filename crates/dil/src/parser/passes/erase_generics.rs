//! `erase-generics`: after `specialize`, the generic functions nothing calls are removed, and when none is left so are the type definitions and traits (types
//! are expanded where they are used, so nothing needs the definitions: a backend never sees the `type` dialect).
//!
//! A program that is compiled whole has no use for a generic function once every call of it has an
//! instance, so the pass drops the ones nothing reaches. A generic function is reached when a function
//! that stays mentions it (a call, or any symbol reference), directly or through another generic
//! function that is reached. A module that is a library, whose generic functions other modules call, leaves
//! this pass out of its pipeline.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    analysis::SymbolTableInfo,
    ir::{ids::OpId, module::Module},
    pass::{Effect, Pass, PassCx, PassResult},
};

/// Removes the generic functions no function that stays refers to.
#[derive(Clone, Copy, Default)]
pub struct EraseGenericsPass {
    /// A library's (`erase-generics-for-library`): a generic function MLIR holds generically stays even when nothing calls it, for the
    /// programs that import the library; the others go (they are written from the IR, which keeps them).
    library: bool,
}

impl EraseGenericsPass {
    pub fn for_library() -> Self {
        Self { library: true }
    }
}

impl Pass for EraseGenericsPass {
    fn name(&self) -> &'static str {
        if self.library { "erase-generics-for-library" } else { "erase-generics" }
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (generics, func_name) = (
            cx.module().keys.generics,
            cx.module().intern_string("func.func"),
        );
        let funcs: Vec<(OpId, bool)> = {
            let module = cx.module();
            crate::parser::ir::walk::collect(module, target, false, |op, out| {
                if module.op(op).name == func_name {
                    let generic = matches!(
                        ctx.get_attr(module.op(op).attrs),
                        Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics)
                    );
                    out.push((op, generic));
                }
            })
        };
        // the definitions go with the last generic function
        let type_ops: Vec<OpId> = {
            let module = cx.module();
            crate::parser::ir::walk::collect(module, target, false, |op, out| {
                if matches!(module.get_string(module.op(op).name), "type.def" | "type.trait") {
                    out.push(op);
                }
            })
        };
        if !funcs.iter().any(|&(_, generic)| generic) {
            if type_ops.is_empty() {
                return Ok(());
            }
            let count = type_ops.len() as u64;
            let mut ed = cx.edit()?;
            for op in type_ops {
                ed.erase_op(op);
            }
            drop(ed);
            cx.stat("erased", count);
            return Ok(());
        }
        let generic: AHashSet<OpId> = funcs
            .iter()
            .filter(|&&(_, g)| g)
            .map(|&(op, _)| op)
            .collect();

        // who refers to whom: the function a reference is made in (none: outside any function) and
        // what it names
        let info = cx.analysis::<SymbolTableInfo>(target)?;
        let module = cx.module();
        let mut refs: AHashMap<Option<OpId>, Vec<OpId>> = AHashMap::new();
        for (use_, resolved) in info.resolved() {
            let Some(to) = resolved else { continue };
            if generic.contains(to) {
                refs.entry(enclosing_function(module, use_.op, func_name))
                    .or_default()
                    .push(*to);
            }
        }

        // reached from what stays: every function that is not generic, and the module itself (and, in a library, what MLIR holds)
        let mut kept: AHashSet<OpId> = AHashSet::new();
        let mut work: Vec<Option<OpId>> = vec![None];
        if self.library {
            let generic: Vec<OpId> = generic.iter().copied().collect();
            let held = super::specialize::kept_for_mlir(module, &ctx, &generic);
            work.extend(held.iter().map(|&op| Some(op)));
            kept.extend(held);
        }
        work.extend(funcs.iter().filter(|&&(_, g)| !g).map(|&(op, _)| Some(op)));
        while let Some(from) = work.pop() {
            for &to in refs.get(&from).into_iter().flatten() {
                if kept.insert(to) {
                    work.push(Some(to));
                }
            }
        }

        let doomed: Vec<OpId> = funcs
            .iter()
            .filter(|&&(op, g)| g && !kept.contains(&op))
            .map(|&(op, _)| op)
            .collect();
        drop(info);
        let none_left = doomed.len() == generic.len();
        let mut doomed = doomed;
        if none_left {
            doomed.extend(type_ops);
        }
        if doomed.is_empty() {
            return Ok(());
        }
        let count = doomed.len() as u64;
        let mut ed = cx.edit()?;
        for op in doomed {
            ed.erase_op(op);
        }
        drop(ed);
        cx.stat("erased", count);
        Ok(())
    }
}

/// The function `op` is in, if it is in one.
fn enclosing_function(
    module: &Module,
    op: OpId,
    func_name: dark_lang_common::value_store::StringLiteralId,
) -> Option<OpId> {
    if !op.is_valid() || !module.ops.contains(op) {
        return None;
    }
    if module.op(op).name == func_name {
        return Some(op);
    }
    let mut block = module.op(op).parent;
    while block.is_valid() {
        let owner = module.region(module.block(block).parent).parent;
        if !module.ops.contains(owner) {
            return None;
        }
        if module.op(owner).name == func_name {
            return Some(owner);
        }
        block = module.op(owner).parent;
    }
    None
}

/// `lower-gen`: a `gen` op written on a concrete type (`gen.mul %a, %a : i64`) becomes the op it means there, as an instance's are
/// when it is made. For what runs the IR itself, after the generic functions are specialized: a generic function's own `gen` ops stay.
#[derive(Clone, Copy, Default)]
pub struct LowerGenPass;

impl Pass for LowerGenPass {
    fn name(&self) -> &'static str {
        "lower-gen"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        use crate::parser::ir::dialect::op_id::FuncOp;
        use dark_lang_adt::sync_bump::ArenaVec;
        let ctx = cx.ctx_shared();
        let scratch = cx.scratch();
        let generics = cx.module().keys.generics;
        // Find concrete functions containing a `gen.*` op by walking up from `gen.*` ops directly
        // instead of allocating `ops_under` for every function in the module.
        let mut functions = ArenaVec::new_in(scratch);
        {
            let module = cx.module();
            let mut seen = ahash::AHashSet::new();
            for (op_id, op) in module.ops.iter() {
                if op.op_id.is_known() || !module.get_string(op.name).starts_with("gen.") {
                    continue;
                }
                // Walk up enclosing blocks/regions/ops to find the owning `func.func` (within `target`).
                let mut cur = op_id;
                let mut found_func = None;
                let mut inside_target = target == module.root || cur == target;
                while cur.is_valid() {
                    let parent_blk = module.op(cur).parent;
                    if !parent_blk.is_valid() {
                        break;
                    }
                    let parent_reg = module.block(parent_blk).parent;
                    if !parent_reg.is_valid() {
                        break;
                    }
                    let parent_op = module.region(parent_reg).parent;
                    if !parent_op.is_valid() {
                        break;
                    }
                    if parent_op == target {
                        inside_target = true;
                    }
                    if found_func.is_none() && module.op(parent_op).op_id == FuncOp::FUNC {
                        found_func = Some(parent_op);
                    }
                    cur = parent_op;
                }
                if inside_target
                    && let Some(func) = found_func
                    && seen.insert(func)
                {
                    let generic = matches!(
                        ctx.get_attr(module.op(func).attrs),
                        Some(crate::parser::ir::attr::AttrValue::Dict(items, _))
                            if items.iter().any(|(k, _)| *k == generics)
                    );
                    if !generic {
                        functions.push(func);
                    }
                }
            }
        }
        if functions.is_empty() {
            return Ok(());
        }
        let mut lowered = 0;
        let mut ed = cx.edit()?;
        for &f in functions.as_slice() {
            lowered += crate::parser::dialects::generic::lower(&mut ed, ctx, f);
        }
        drop(ed);
        cx.stat("lowered", lowered);
        Ok(())
    }
}
