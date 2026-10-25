//! `AsmClobbers` — materialize each `asm.block`'s full clobber set.
//!
//! The register allocator needs one authoritative clobber list per `asm.block`:
//! every physical register the body may overwrite. That set is the union of
//!   * **detected** clobbers — explicit destinations + implicit defs of each body
//!     instruction (LLVM-MC), computed by [`block_clobbers`], and
//!   * **user-declared** clobbers — the `clobbers = [...]` attr the author wrote.
//!
//! This pass folds that union back into the op's `clobbers` attr **in place**, so
//! downstream consumers read one canonical list instead of recomputing the merge.
//! The result value, type, and users are untouched — only the attr dict changes,
//! so no RAUW is needed.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::old_parser::ir::{
    attr::{IrAttrKey, IrAttrValue},
    context::Context,
    ids::OpId,
    loc::TokenSpanIndex,
    module::IrModule,
};
use crate::old_parser::ops::asm::block_clobbers;
use crate::old_parser::pass::{
    analysis::AnalysisManager, anchor::OpAnchor, context::PassContext, op_ref::OpRefMut,
    pass::Pass, result::PassResult,
};

/// Rewrite every `asm.block`'s `clobbers` attr to the merged (detected ∪
/// user-declared) register set. Returns the number of blocks rewritten.
pub fn merge_asm_clobbers(module: &mut IrModule, ctx: &Context) -> usize {
    let clob_key = module.intern_ident("clobbers");
    let blocks: Vec<OpId> = module
        .ops
        .iter()
        .filter(|(_, o)| module.get_string(o.op_name) == "asm.block")
        .map(|(id, _)| id)
        .collect();

    let mut rewritten = 0;
    for op in blocks {
        // Detected ∪ user-declared. Synthetic regs get an INVALID span — they
        // have no source token, and diagnostics on this attr already ran.
        let merged = block_clobbers(module, ctx, op);
        let items: Vec<IrAttrValue> = merged
            .iter()
            .map(|r| IrAttrValue::Id(module.intern_ident(r.as_str()), TokenSpanIndex::INVALID))
            .collect();
        let new_val = IrAttrValue::List(items, TokenSpanIndex::INVALID);

        // Rebuild the dict: replace the `clobbers` entry in place, or append it.
        let old = module.op(op).attrs;
        let mut entries: Vec<(IrAttrKey, IrAttrValue)> =
            ctx.get_attr(old).map(|d| d.to_vec()).unwrap_or_default();
        let mut found = false;
        for (k, v) in entries.iter_mut() {
            if let IrAttrKey::Ident(id, _) = k {
                if *id == clob_key {
                    *v = new_val.clone();
                    found = true;
                    break;
                }
            }
        }
        if !found {
            entries.push((IrAttrKey::Ident(clob_key, TokenSpanIndex::INVALID), new_val));
        }

        let new_attrs = ctx.intern_attr(entries.into_boxed_slice());
        module.op_mut(op).attrs = new_attrs;
        rewritten += 1;
    }
    rewritten
}

/// Pass wrapper.
pub struct AsmClobbersPass;

impl Pass for AsmClobbersPass {
    fn name(&self) -> &'static str {
        "asm-clobbers"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Module
    }

    fn run(
        &mut self,
        mut op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        ctx: &mut PassContext,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        let ir_ctx = ctx.ir_ctx.clone();
        merge_asm_clobbers(op.module_mut(), &ir_ctx);
        PassResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    fn clobbers_of(module: &IrModule, ctx: &Context, op: OpId) -> Vec<String> {
        let key = module.intern_ident("clobbers");
        let dict = ctx.get_attr(module.op(op).attrs).expect("attrs");
        dict.iter()
            .find_map(|(k, v)| match (k, v) {
                (IrAttrKey::Ident(id, _), IrAttrValue::List(items, _)) if *id == key => Some(items),
                _ => None,
            })
            .expect("clobbers list")
            .iter()
            .filter_map(|i| match i {
                IrAttrValue::Id(name, _) => Some(module.get_ident(*name).to_string()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn merges_detected_and_user_clobbers() {
        // `adds` clobbers x0 (dest) + NZCV (implicit); user declares x9.
        let mut r = compile(
            r#"
            func.def @f(%a : !i64, %b : !i64) -> !i64 {
            ^entry:
                %r = asm.block %a, %b #{ arch = "aarch64", clobbers = [x9] } : (!i64, !i64) -> !i64 {
                    ^body:
                        adds x0, x0, x1
                }
                ctrl.ret %r : !i64
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let n = merge_asm_clobbers(&mut r.module, &ctx);
        assert_eq!(n, 1);

        let blk = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "asm.block")
            .map(|(id, _)| id)
            .unwrap();
        let cl = clobbers_of(&r.module, &ctx, blk);
        // Detected: x0 + NZCV; user: x9. All present in the rewritten attr.
        assert!(cl.contains(&"x0".to_string()), "got {cl:?}");
        assert!(cl.contains(&"NZCV".to_string()), "got {cl:?}");
        assert!(cl.contains(&"x9".to_string()), "got {cl:?}");
    }

    #[test]
    fn writes_clobbers_attr_when_absent() {
        // No `clobbers` attr in source — the pass synthesizes one from detected.
        let mut r = compile(
            r#"
            func.def @f(%a : !i64, %b : !i64) -> !i64 {
            ^entry:
                %r = asm.block %a, %b #{ arch = "aarch64" } : (!i64, !i64) -> !i64 {
                    ^body:
                        adds x0, x0, x1
                }
                ctrl.ret %r : !i64
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        merge_asm_clobbers(&mut r.module, &ctx);
        let blk = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "asm.block")
            .map(|(id, _)| id)
            .unwrap();
        let cl = clobbers_of(&r.module, &ctx, blk);
        assert!(cl.contains(&"x0".to_string()), "got {cl:?}");
        assert!(cl.contains(&"NZCV".to_string()), "got {cl:?}");
    }
}
