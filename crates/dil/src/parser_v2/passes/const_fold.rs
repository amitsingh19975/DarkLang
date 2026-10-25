use ahash::AHashMap;
use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::Op,
        operand::Operand,
        types::TypeSig,
    },
    op_flags::OpFlags,
    pass::{Pass, PassResult, PassSession},
    passes::fold::basic::{ConstRecipe, DialectFold, FoldCtx, FoldOperand, FoldOutcome, FoldResult},
    rewrite::Rewriter,
};

use super::fold::const_value::{ConstId, ConstStore};

/// Guard against a non-converging worklist. Each fold makes monotone progress,
/// so reaching this bound indicates a bug rather than legitimate work.
const MAX_FOLD_STEPS: usize = 1_000_000;

pub struct ConstantFoldPass;

impl Pass for ConstantFoldPass {
    fn name(&self) -> &'static str {
        "constant-fold"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        // The whole pass runs on `session.rewriter()`; every edit records a
        // mutation the session replays into analysis invalidation. You do NOT
        // touch AnalysisManager directly.
        let mut driver = FoldDriver::new(target);
        driver.run(session);
        Ok(())
    }
}

struct FoldDriver {
    target: OpId,
    /// Pass-local constant interner (see [`ConstStore`]). Transient — dropped
    /// with the driver; no `ConstId` outlives this run.
    consts: ConstStore,
    const_of: AHashMap<ValueId, Option<ConstId>>,
    materialized: AHashMap<(BlockId, ConstId), ValueId>,
}

impl FoldDriver {
    fn new(target: OpId) -> Self {
        Self {
            target,
            consts: ConstStore::new(),
            const_of: AHashMap::new(),
            materialized: AHashMap::new(),
        }
    }

    fn run(&mut self, session: &mut PassSession<'_>) {
        session.rewriter().enqueue_subtree(self.target);

        let mut steps = 0usize;
        while let Some(op_id) = session.rewriter().next() {
            // An op enqueued earlier may have been erased by an intervening fold.
            if !session.rewriter().is_live(op_id) {
                continue;
            }
            if self.try_fold(op_id, session) {
                steps += 1;
                // Progress is monotone (each fold erases an op or forwards its
                // results), so this only trips on a genuine non-converging bug.
                debug_assert!(steps < MAX_FOLD_STEPS, "constant fold failed to converge");
                if steps >= MAX_FOLD_STEPS {
                    break;
                }
            }
        }
    }

    fn try_fold(&mut self, op_id: OpId, session: &mut PassSession<'_>) -> bool {
        let (operands, results, result_types, dialect_id) = {
            let module = session.module();
            let op = module.op(op_id);
            if op.flags.contains(OpFlags::IS_CONST) {
                return false;
            }

            (
                op.operands.clone(),
                op.results.clone(),
                op.results
                    .iter()
                    .map(|&result| module.value(result).ty)
                    .collect::<Vec<_>>(),
                op.dialect,
            )
        };

        let dialect = session.module().resolve_dialect(session.ctx(), dialect_id);
        let Some(dialect) = dialect else {
            return false;
        };
        let Some(hook) = dialect.as_fold() else {
            return false;
        };

        let fold_operands = operands
            .iter()
            .map(|operand| match operand {
                Operand::Ssa(value) => self
                    .constant_of(*value, session.module(), session.ctx())
                    .map_or(FoldOperand::Value(*value), FoldOperand::Constant),
                // A literal operand is interpreted by the op's own dialect — the
                // generic pass never hardcodes literal → constant.
                Operand::IntLit { .. }
                | Operand::RealLit { .. }
                | Operand::BoolLit(_)
                | Operand::StrLit(_) => {
                    self.literal_constant_of(hook, operand, session.module(), session.ctx())
                }
                _ => FoldOperand::Other,
            })
            .collect::<Vec<_>>();

        let outcome = {
            let module = session.module();
            hook.fold(&FoldCtx {
                op: module.op(op_id),
                operands: &fold_operands,
                result_types: &result_types,
                ctx: session.ctx(),
                module,
                consts: &self.consts,
            })
        };
        let FoldOutcome::Fold(folded) = outcome else {
            return false;
        };

        // A malformed hook must not leave a partially rewritten operation.
        if folded.len() != results.len() {
            debug_assert_eq!(folded.len(), results.len(), "fold result arity mismatch");
            return false;
        }

        let mut replacements = Vec::with_capacity(folded.len());
        for ((folded, &ty), &old_result) in folded.into_iter().zip(&result_types).zip(&results) {
            let (value, constant) = match folded {
                FoldResult::Value(value) => (value, None),
                FoldResult::Constant(constant) => {
                    // The owning dialect spells the constant; the driver places it.
                    let Some(recipe) = hook.materialize_constant(
                        constant,
                        ty,
                        session.ctx(),
                        session.module(),
                        &self.consts,
                    ) else {
                        return false;
                    };
                    match self.materialize(recipe, constant, ty, old_result, op_id, session.rewriter()) {
                        Some(value) => (value, Some(constant)),
                        None => return false,
                    }
                }
            };
            replacements.push((old_result, value, constant));
        }

        let rewriter = session.rewriter();
        for &(old, new, constant) in &replacements {
            rewriter.replace_all_uses(old, new);
            if let Some(constant) = constant {
                self.const_of.insert(new, Some(constant));
            }
        }

        if rewriter.is_trivially_dead(op_id) {
            rewriter.erase_op(op_id);
        }

        true
    }

    fn constant_of(
        &mut self,
        value: ValueId,
        module: &Module,
        ctx: &crate::parser::ir::context::Context,
    ) -> Option<ConstId> {
        if let Some(cached) = self.const_of.get(&value) {
            return *cached;
        }

        let constant = match module.value(value).def {
            crate::parser::ir::value::ValueDef::OpResult { op, index } => {
                let defining_op = module.op(op);
                let dialect = module.resolve_dialect(ctx, defining_op.dialect);
                dialect
                    .and_then(|dialect| {
                        dialect.as_fold().and_then(|hook| {
                            hook.constant_value(defining_op, module, ctx, &self.consts)
                        })
                    })
                    .and_then(|values| values.get(index as usize).copied())
            }
            _ => None,
        };
        self.const_of.insert(value, constant);
        constant
    }

    /// Classify a literal operand by asking the folded op's dialect to turn it
    /// into a shared constant (`DialectFold::constant_from_operand`). The generic
    /// pass stays dialect-agnostic: an unrecognized literal is just `Other`.
    fn literal_constant_of(
        &self,
        hook: &dyn DialectFold,
        operand: &Operand,
        module: &Module,
        ctx: &crate::parser::ir::context::Context,
    ) -> FoldOperand {
        hook.constant_from_operand(operand, module, ctx, &self.consts)
            .map_or(FoldOperand::Other, FoldOperand::Constant)
    }

    /// Place `recipe` (the dialect's spelling of constant `c`) before `anchor`,
    /// reusing an identical constant already materialized earlier in the same
    /// block (it dominates every later use there). Returns the constant's value.
    fn materialize(
        &mut self,
        recipe: ConstRecipe,
        c: ConstId,
        ty: TypeId,
        replaced: ValueId,
        anchor: OpId,
        rewriter: &mut Rewriter<'_>,
    ) -> Option<ValueId> {
        let block = rewriter.op(anchor)?.parent;

        // Block-local reuse: an earlier identical constant dominates this use.
        if let Some(&value) = self.materialized.get(&(block, c)) {
            if rewriter.module().values.contains(value) {
                return Some(value);
            }
        }

        // Build `<recipe.op_name> <recipe.operand> : ty` as a constant op. The
        // recipe's name is an identifier; op names live in the string-literal
        // space (both are the same underlying interned string).
        let op_name = {
            let text = rewriter.module().get_ident(recipe.op_name);
            rewriter.module().intern_string(text)
        };
        let dialect = rewriter.op(anchor)?.dialect;

        let mut op = Op::new(op_name);
        op.dialect = dialect;
        op.flags = OpFlags::PURE | OpFlags::IS_CONST;
        op.operands = vec![recipe.operand];
        op.operand_spans = vec![TokenSpanIndex::INVALID];
        op.type_sig = Some(TypeSig {
            inputs: Vec::new(),
            outputs: vec![ty],
        });

        let const_op = rewriter.create_op(op, &[ty]);
        let value = *rewriter.op(const_op)?.results.first()?;

        // The constant is the new definition of the folded result, so it inherits
        // that result's name verbatim — no fresh names invented, no stacking
        // suffixes. The original op is erased right after, so the momentary
        // duplicate name is harmless (names are cosmetic, not use-def).
        let name = rewriter.module().value(replaced).name;
        if name.is_valid() {
            rewriter.set_value_name(value, name);
        }

        rewriter.insert_op_before(anchor, const_op);
        self.materialized.insert((block, c), value);
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use super::ConstantFoldPass;
    use crate::{
        parser::{
            pass::manager::PassManager,
            passes::{AliasResolver, SymbolResolver, TypeInferencePass},
        },
        testing::compile,
    };

    /// Compile, run alias/symbol/inference/const-fold, and return the folded dump.
    fn fold(src: &str) -> String {
        let compiled = compile(src);
        assert!(compiled.diagnostics.is_empty(), "parse:\n{}", compiled.diagnostics);
        let mut module = compiled.module;
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        passes.add_pass(SymbolResolver);
        passes.add_pass(TypeInferencePass);
        passes.add_pass(ConstantFoldPass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, consumer, code_registry());
        module.dump(&compiled.ctx)
    }

    #[test]
    fn folds_add_of_two_constants() {
        let out = fold(
            "func.def @f() -> !i32 {\n^e:\n  %a = arith.const 2 : !i32\n  %b = arith.const 3 : !i32\n  %r = arith.addi %a, %b : !i32\n  ctrl.ret %r : !i32\n}",
        );
        assert!(out.contains("arith.const 5"), "expected a folded `arith.const 5`:\n{out}");
    }

    #[test]
    fn folds_chain_to_fixed_point() {
        // (2 + 3) * 4 = 20, reached only if the first fold unlocks the second.
        let out = fold(
            "func.def @f() -> !i32 {\n^e:\n  %a = arith.const 2 : !i32\n  %b = arith.const 3 : !i32\n  %c = arith.const 4 : !i32\n  %s = arith.addi %a, %b : !i32\n  %r = arith.muli %s, %c : !i32\n  ctrl.ret %r : !i32\n}",
        );
        assert!(out.contains("arith.const 20"), "expected chained fold to 20:\n{out}");
    }

    #[test]
    fn folds_vector_splat_add() {
        // `splat(2) + splat(3)` over a fixed i32×4 vector → `splat(5)`, spelled
        // back as `arith.const 5 : !vec(!i32, 4)`.
        let out = fold(
            "func.def @f() -> !vec(!i32, 4) {\n^e:\n  %a = arith.const 2 : !vec(!i32, 4)\n  %b = arith.const 3 : !vec(!i32, 4)\n  %r = arith.addi %a, %b : !vec(!i32, 4)\n  ctrl.ret %r : !vec(!i32, 4)\n}",
        );
        assert!(out.contains("arith.const 5"), "expected folded splat 5:\n{out}");
    }

    #[test]
    fn folds_float_add() {
        // A decimal literal is decoded to storage bits, folded, and spelled back
        // as the exact bit pattern: 1.5 + 2.5 = 4.0 = 0x40800000 (f32).
        let out = fold(
            "func.def @f() -> !f32 {\n^e:\n  %a = arith.const 1.5 : !f32\n  %b = arith.const 2.5 : !f32\n  %r = arith.addf %a, %b : !f32\n  ctrl.ret %r : !f32\n}",
        );
        assert!(
            out.contains("arith.const 0x40800000"),
            "expected a folded f32 4.0:\n{out}"
        );
    }

    #[test]
    fn folds_float_negative_literal() {
        // 0.5 - 2.0 = -1.5 = 0xBFF8000000000000 (f64). Exercises the written
        // sign on a real literal and f64 decoding.
        let out = fold(
            "func.def @f() -> !f64 {\n^e:\n  %a = arith.const 0.5 : !f64\n  %b = arith.const 2.0 : !f64\n  %r = arith.subf %a, %b : !f64\n  ctrl.ret %r : !f64\n}",
        );
        assert!(
            out.contains("arith.const 0xBFF8000000000000"),
            "expected a folded f64 -1.5:\n{out}"
        );
    }

    #[test]
    fn folds_float_chain_to_fixed_point() {
        // (1.5 * 2.0) + 1.0 = 4.0, reached only if the first fold unlocks the
        // second — i.e. a materialized float constant is itself recognized.
        let out = fold(
            "func.def @f() -> !f32 {\n^e:\n  %a = arith.const 1.5 : !f32\n  %b = arith.const 2.0 : !f32\n  %c = arith.const 1.0 : !f32\n  %m = arith.mulf %a, %b : !f32\n  %r = arith.addf %m, %c : !f32\n  ctrl.ret %r : !f32\n}",
        );
        assert!(
            out.contains("arith.const 0x40800000"),
            "expected a chained float fold to 4.0:\n{out}"
        );
    }
}
