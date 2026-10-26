//! Scalar replacement of aggregates — SSA forwarding.
//!
//! The `aggregate` dialect is value-SSA and immutable: `agg.make` builds an
//! aggregate from field values, `agg.set` yields a *copy* with one field
//! replaced, and `agg.get` reads a field out. So a field read can very often be
//! answered statically by walking back to the operation that put the value
//! there, with no aggregate ever needing to exist:
//!
//! ```text
//! %s = agg.make %a, %b : !S          %s = agg.make %a, %b : !S   (now dead)
//! %x = agg.get %s #{ field = "x" }   =>   %x replaced by %a
//! ```
//!
//! This pass only performs that forwarding. It deliberately does **not** spill
//! escaping aggregates to memory: an aggregate that flows into a call, a return,
//! or a block argument keeps its `agg.make` and stays an aggregate. Guaranteeing
//! the "no `Type::Aggregate` reaches vm-lowering" invariant needs that spill,
//! which is its own pass (`mem.alloca` + field offsets + a layout story).
//!
//! # Unions are excluded
//!
//! Forwarding is sound only when a field read must observe what that same field
//! last wrote. In a union the members *alias one storage* — reading member `b`
//! after writing member `a` is a type pun, and answering it with `a`'s value
//! would be wrong. Only `AggregateKind::Struct` is forwarded.
//!
//! # Ordering
//!
//! The pass erases each `agg.get` it forwards, but leaves the `agg.make` /
//! `agg.set` chain behind — those become unused and are collected by
//! [`DeadCodeEliminationPass`](super::DeadCodeEliminationPass), which should run
//! after this pass.

use smallvec::SmallVec;

use crate::parser::{
    ir::{
        context::Context,
        ids::{OpId, ValueId},
        module::Module,
        op::Op,
        operand::Operand,
        types::{AggregateKind, Type},
        value::ValueDef,
    },
    pass::{Pass, PassResult, PassSession},
};

/// Longest `agg.set` chain walked back through before giving up. A chain this
/// long is pathological; the cap keeps a malformed (cyclic) module from looping.
const MAX_CHAIN_DEPTH: u32 = 64;

/// The field values of an aggregate, in declaration order.
type Fields = SmallVec<[Operand; 4]>;

pub struct ScalarReplacementPass;

impl Pass for ScalarReplacementPass {
    fn name(&self) -> &'static str {
        "sroa"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        session.rewriter().enqueue_subtree(target);

        while let Some(op_id) = session.rewriter().next() {
            if !session.rewriter().is_live(op_id) {
                continue;
            }

            let Some((result, replacement)) = ({
                let module = session.module();
                let op = module.op(op_id);
                forward_get(op, module, session.ctx())
            }) else {
                continue;
            };

            let rewriter = session.rewriter();
            rewriter.replace_all_uses(result, replacement);
            // The read is now unused; its `agg.make`/`agg.set` chain is left for
            // DCE, which also re-checks the operands this erase releases.
            if rewriter.is_trivially_dead(op_id) {
                rewriter.erase_op(op_id);
            }
        }
        Ok(())
    }
}

/// If `op` is an `agg.get` whose field can be resolved statically, return its
/// result and the value that should replace it.
fn forward_get(op: &Op, module: &Module, ctx: &Context) -> Option<(ValueId, ValueId)> {
    if module.get_string(op.op_name) != "agg.get" {
        return None;
    }
    let &result = op.results.first()?;
    let Operand::Ssa(base) = *op.operands.first()? else {
        return None;
    };

    let index = field_index(base, field_attr(op, module, ctx)?, module, ctx)?;
    let fields = fields_of(base, module, ctx, 0)?;

    // A field built from a literal has no `ValueId` to forward to. Constant
    // folding materializes such operands as real values, so running that first
    // lets these resolve on a later pipeline run.
    match fields.get(index)? {
        Operand::Ssa(value) => Some((result, *value)),
        _ => None,
    }
}

/// The field values of the struct `value`, resolved by walking back through the
/// operations that produced it. `None` when the aggregate is opaque here — a
/// block argument, a function parameter, a call result, or a union.
///
/// No memoization: a chain is walked once per `agg.get`, which is quadratic only
/// on long `agg.set` chains and keeps the walk free of cache-invalidation bugs
/// as the surrounding IR is rewritten.
fn fields_of(value: ValueId, module: &Module, ctx: &Context, depth: u32) -> Option<Fields> {
    if depth > MAX_CHAIN_DEPTH {
        return None;
    }
    let ValueDef::OpResult { op, .. } = module.value(value).def else {
        return None;
    };
    let op = module.op(op);

    match module.get_string(op.op_name) {
        "agg.make" => {
            // Arity is checked by the dialect's verifier; treat a mismatch as
            // unresolvable rather than trusting a malformed op.
            let arity = struct_field_count(value, module, ctx)?;
            (op.operands.len() == arity).then(|| op.operands.iter().cloned().collect())
        }
        // `agg.set` is a copy with one field replaced: take the base's fields
        // and overwrite that one slot.
        "agg.set" => {
            let Operand::Ssa(base) = *op.operands.first()? else {
                return None;
            };
            let index = field_index(value, field_attr(op, module, ctx)?, module, ctx)?;
            let mut fields = fields_of(base, module, ctx, depth + 1)?;
            *fields.get_mut(index)? = op.operands.get(1)?.clone();
            Some(fields)
        }
        _ => None,
    }
}

/// Position of `field` in the struct type of `value`.
fn field_index(value: ValueId, field: &str, module: &Module, ctx: &Context) -> Option<usize> {
    let fields = struct_fields(value, module, ctx)?;
    fields
        .iter()
        .position(|f| module.get_ident(f.name) == field)
}

fn struct_field_count(value: ValueId, module: &Module, ctx: &Context) -> Option<usize> {
    Some(struct_fields(value, module, ctx)?.len())
}

/// The declared fields of `value`'s type, but only when it is a **struct** —
/// union members alias one another, so they must not be forwarded.
fn struct_fields<'a>(
    value: ValueId,
    module: &Module,
    ctx: &'a Context,
) -> Option<&'a [crate::parser::ir::types::AggregateField]> {
    match ctx.get_type(module.value(value).ty)? {
        Type::Aggregate {
            kind: AggregateKind::Struct,
            fields,
        } => Some(fields),
        _ => None,
    }
}

/// Read the `field = "…"` attribute an `agg.get`/`agg.set` carries.
fn field_attr<'a>(op: &Op, module: &'a Module, ctx: &'a Context) -> Option<&'a str> {
    use crate::parser::ir::attr::{AttrKey, AttrValue};
    ctx.get_attr(op.attrs)?
        .iter()
        .find_map(|(key, value)| match (key, value) {
            (AttrKey::Ident(name, _), AttrValue::Str(text, _))
                if module.get_ident(*name) == "field" =>
            {
                Some(module.get_string(*text))
            }
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use super::ScalarReplacementPass;
    use crate::{
        parser::{
            pass::manager::PassManager,
            passes::{AliasResolver, DeadCodeEliminationPass, SymbolResolver, TypeInferencePass},
        },
        testing::compile,
    };

    /// Compile, resolve, infer, then run SROA followed by DCE (the order the
    /// pipeline uses — SROA leaves the dead `agg.make` for DCE to collect).
    fn sroa(src: &str) -> String {
        let compiled = compile(src);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse:\n{}",
            compiled.diagnostics
        );
        let mut module = compiled.module;
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        passes.add_pass(SymbolResolver);
        passes.add_pass(TypeInferencePass);
        passes.add_pass(ScalarReplacementPass);
        passes.add_pass(DeadCodeEliminationPass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, consumer, code_registry());
        module.dump(&compiled.ctx)
    }

    const POINT: &str = "!P = struct.def { x: !i32, y: !i32 };\n";

    #[test]
    fn forwards_a_field_read_through_make() {
        let out = sroa(&format!(
            "{POINT}func.def @f() -> !i32 {{\n^e:\n  %a = arith.const 1 : !i32\n  %b = arith.const 2 : !i32\n  %s = agg.make %a, %b : !P\n  %x = agg.get %s #{{ field = \"x\" }} : !i32\n  ctrl.ret %x : !i32\n}}"
        ));
        assert!(!out.contains("agg.get"), "read should be forwarded:\n{out}");
        assert!(
            !out.contains("agg.make"),
            "aggregate is now unused and should be DCE'd:\n{out}"
        );
    }

    #[test]
    fn forwards_the_second_field_not_the_first() {
        // Guards against an off-by-one that would silently return `x` for `y`.
        let out = sroa(&format!(
            "{POINT}func.def @f() -> !i32 {{\n^e:\n  %a = arith.const 1 : !i32\n  %b = arith.const 2 : !i32\n  %s = agg.make %a, %b : !P\n  %y = agg.get %s #{{ field = \"y\" }} : !i32\n  ctrl.ret %y : !i32\n}}"
        ));
        assert!(!out.contains("agg.get"), "read should be forwarded:\n{out}");
        assert!(
            out.contains("arith.const 2"),
            "`y` must forward to the second operand:\n{out}"
        );
        assert!(
            !out.contains("arith.const 1"),
            "`x`'s value is now unused and should be DCE'd:\n{out}"
        );
    }

    #[test]
    fn forwards_through_a_set() {
        // `agg.set` overwrites `x`; reading `x` must see the replacement, and
        // reading `y` must still see what `agg.make` put there.
        let out = sroa(&format!(
            "{POINT}func.def @f() -> !i32 {{\n^e:\n  %a = arith.const 1 : !i32\n  %b = arith.const 2 : !i32\n  %c = arith.const 3 : !i32\n  %s = agg.make %a, %b : !P\n  %t = agg.set %s, %c #{{ field = \"x\" }} : !P\n  %x = agg.get %t #{{ field = \"x\" }} : !i32\n  %y = agg.get %t #{{ field = \"y\" }} : !i32\n  %r = arith.addi %x, %y : !i32\n  ctrl.ret %r : !i32\n}}"
        ));
        assert!(!out.contains("agg."), "all aggregate ops should go:\n{out}");
        assert!(
            out.contains("arith.const 3") && out.contains("arith.const 2"),
            "`x` forwards to the set value, `y` to the make value:\n{out}"
        );
        assert!(
            !out.contains("arith.const 1"),
            "the overwritten field's value is dead:\n{out}"
        );
    }

    #[test]
    fn leaves_an_opaque_aggregate_alone() {
        // The aggregate is a function parameter, so nothing put a field value
        // anywhere this pass can see.
        let out = sroa(&format!(
            "{POINT}func.def @f(%s: !P) -> !i32 {{\n^e:\n  %x = agg.get %s #{{ field = \"x\" }} : !i32\n  ctrl.ret %x : !i32\n}}"
        ));
        assert!(
            out.contains("agg.get"),
            "an opaque aggregate's read must survive:\n{out}"
        );
    }

    #[test]
    fn does_not_forward_union_members() {
        // Reading `b` after building `a` is a type pun; forwarding would answer
        // it with `a`'s value, which is wrong.
        let out = sroa(
            "!U = union.def { a: !i32, b: !i32 };\nfunc.def @f() -> !i32 {\n^e:\n  %a = arith.const 1 : !i32\n  %u = agg.make %a : !U\n  %b = agg.get %u #{ field = \"b\" } : !i32\n  ctrl.ret %b : !i32\n}",
        );
        assert!(
            out.contains("agg.get"),
            "union reads must not be forwarded:\n{out}"
        );
    }
}
