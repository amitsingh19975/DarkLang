//! Type verification: types are explicit, so this is the whole of what is known about them.
//!
//! Checked on every op under the target:
//! - every value it defines (results, block arguments) has a type;
//! - when its dialect describes it declaratively (`IrDialect::op_spec`): the number of operands
//!   and results, the constraint on each operand entry (`IntLike`, ...), and how the types follow
//!   from each other (`Same`, `BoolLike`, ...);
//! - whatever the dialect adds (`IrDialect::as_type_verifier`): a `func.return` against the
//!   function it returns from.
//!
//! A type parameter (`T: integer`) satisfies what its constraint says; generic bodies are checked
//! against their declared constraints when they are converted.

use ahash::AHashMap;
use dark_lang_diagnostics::basic::{Applicability, Confidence};
use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, ResultArityMismatch, ResultTypeMismatch, ReturnArityMismatch, ReturnTypeMismatch,
    UnexpectedOperandCount, UntypedValue, ReturnDeclaredHere,
};
use dark_lang_common::index::Index;
use rayon::prelude::*;

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, TypeRule},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, RegionId, TypeId},
        module::Module,
        types::Type,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    verify::{
        VerifyCx, VerifyOptions,
        dialect::group_by_dialect,
    },
};

/// Implemented by a dialect that checks the types of its ops, and returned by
/// `IrDialect::as_type_verifier`.
pub trait TypeVerify: Send + Sync {
    /// Checks `ops`, all of them ops of this dialect.
    fn verify_types(&self, cx: &VerifyCx<'_>, ops: &[OpId]);
}

/// Checks the types of the IR. Add it to a pipeline over the module, after the structure is checked.
#[derive(Clone, Copy, Default)]
pub struct TypeVerifyPass;

/// Ops are checked on several threads from this many.
const PAR_MIN: usize = 16 * 1024;
const CHUNK: usize = 4096;

impl Pass for TypeVerifyPass {
    fn name(&self) -> &'static str {
        "verify-types"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        let vcx = VerifyCx::new(module, ctx, cx.diagnostics(), VerifyOptions::default());
        let before = vcx.diagnostics().error_count();

        let (groups, total) = group_by_dialect(module, target);
        let parallel = total >= PAR_MIN;
        for (id, ops) in &groups {
            let Some(dialect) = module.resolve_dialect(ctx, *id) else { continue };
            let check = |chunk: &[OpId]| {
                // the descriptions of the ops met, by name: found once, not once per op
                let mut specs: AHashMap<dark_lang_common::value_store::StringLiteralId, Option<&'static OpSpec>> = AHashMap::new();
                for &op in chunk {
                    check_defined(&vcx, op);
                    let name = module.op(op).name;
                    let spec = *specs.entry(name).or_insert_with(|| dialect.op_spec(module.get_string(name)));
                    if let Some(spec) = spec {
                        check_spec(&vcx, op, spec);
                    }
                }
            };
            if parallel {
                ops.par_chunks(CHUNK).for_each(check);
            } else {
                check(ops);
            }
            if let Some(verifier) = dialect.as_type_verifier() {
                verifier.verify_types(&vcx, ops);
            }
        }

        if vcx.diagnostics().error_count() > before { Err(PassFailure) } else { Ok(()) }
    }
}

/// How a type reads in a message.
pub fn type_string(cx: &VerifyCx<'_>, ty: TypeId) -> String {
    let mut out = String::new();
    let _ = crate::parser::ir::dumper::Writer::new(&mut out).write_type(cx.ctx(), cx.module(), ty);
    out
}

// MARK: Every value has a type

fn check_defined(cx: &VerifyCx<'_>, op: OpId) {
    let module = cx.module();
    let data = module.op(op);
    for &(value, _) in &data.results {
        untyped(cx, op, value);
    }
    for &region in &data.regions {
        for &block in &module.region(region).blocks {
            for &arg in &module.block(block).args {
                untyped(cx, op, arg);
            }
        }
    }
}

fn untyped(cx: &VerifyCx<'_>, op: OpId, value: crate::parser::ir::ids::ValueId) {
    let module = cx.module();
    let v = module.value(value);
    if cx.ctx().is_pending(v.ty) {
        let name = if v.name.is_valid() { format!("%{}", module.get_ident(v.name)) } else { "this value".to_owned() };
        cx.diagnostics().error_at(op, UntypedValue::diag(&name));
    }
}

// MARK: Declaratively described ops

/// The element type of a shaped type, or the type itself.
fn element(ctx: &Context, ty: TypeId) -> TypeId {
    match ctx.get_type(ty) {
        Some(Type::Vector { elem, .. }) | Some(Type::Tensor { elem, .. }) | Some(Type::Memref { elem, .. }) => *elem,
        _ => ty,
    }
}

/// Whether `ty` satisfies `constraint`. A type parameter is taken to: its own constraint was
/// checked where the generic function was converted.
pub fn holds(ctx: &Context, constraint: Constraint, ty: TypeId) -> bool {
    let elem = ctx.get_type(element(ctx, ty));
    if matches!(elem, Some(Type::Generic(_))) {
        return true;
    }
    match constraint {
        Constraint::Any => true,
        Constraint::IntLike => matches!(elem, Some(Type::Integer(_)) | Some(Type::Index)),
        Constraint::FloatLike => matches!(elem, Some(Type::Float(_))),
        Constraint::I1Like => matches!(elem, Some(Type::Integer(1))),
        Constraint::Index => matches!(ctx.get_type(ty), Some(Type::Index)),
    }
}

/// `i1`, or the shaped type with `i1` elements.
pub fn bool_like(ctx: &Context, ty: TypeId) -> TypeId {
    let i1 = ctx.intern_type(Type::Integer(1));
    match ctx.get_type(ty).cloned() {
        Some(Type::Vector { dims, .. }) => ctx.intern_type(Type::Vector { elem: i1, dims }),
        Some(Type::Tensor { dims, attrs, .. }) => ctx.intern_type(Type::Tensor { elem: i1, dims, attrs }),
        _ => i1,
    }
}

fn check_spec(cx: &VerifyCx<'_>, op: OpId, spec: &OpSpec) {
    let (module, ctx) = (cx.module(), cx.ctx());
    let data = module.op(op);
    let diagnostics = cx.diagnostics();

    // the operands, split between the entries of the description
    let ty_of = |i: usize| module.value(data.operands[i].value).ty;
    let mut entries: Vec<(&str, std::ops::Range<usize>, Constraint)> = Vec::new();
    let mut at = 0usize;
    let fixed: usize = spec
        .operands
        .iter()
        .map(|o| match o.arity {
            Arity::One => 1,
            Arity::Exactly(n) => n,
            Arity::Variadic => 0,
        })
        .sum();
    let variadic = spec.operands.iter().any(|o| matches!(o.arity, Arity::Variadic));
    if (!variadic && data.operands.len() != fixed) || data.operands.len() < fixed {
        diagnostics.error_at(op, UnexpectedOperandCount::diag(spec.name, &fixed.to_string(), data.operands.len()));
        return;
    }
    for o in spec.operands {
        let n = match o.arity {
            Arity::One => 1,
            Arity::Exactly(n) => n,
            Arity::Variadic => data.operands.len() - fixed,
        };
        entries.push((o.name, at..at + n, o.constraint));
        at += n;
    }

    // each entry has one type, which its constraint accepts
    let mut types: Vec<(&str, Option<TypeId>)> = Vec::new();
    for (name, range, constraint) in &entries {
        let first = range.clone().next().map(ty_of);
        if let Some(first) = first {
            for i in range.clone() {
                let ty = ty_of(i);
                if ty != first {
                    let (found, want) = (type_string(cx, ty), type_string(cx, first));
                    diagnostics.error_at(op, OperandTypeMismatch::diag(&crate::parser::utils::operand_label(module, data.operands[i].value, i), spec.name, &want, &found));
                } else if !holds(ctx, *constraint, ty) {
                    diagnostics.error_at(op, OperandTypeMismatch::diag(&crate::parser::utils::operand_label(module, data.operands[i].value, i), spec.name, constraint.describe(), &type_string(cx, ty)));
                }
            }
        }
        types.push((name, first));
    }

    // the results follow from the operands
    if data.results.len() != spec.results.len() {
        diagnostics.error_at(op, ResultArityMismatch::diag(spec.name, data.results.len(), spec.results.len()));
        return;
    }
    let result_ty = |name: &str| spec.results.iter().position(|r| r.name == name).map(|i| module.value(data.results[i].0).ty);
    let named = |name: &str| types.iter().find(|(n, _)| *n == name).and_then(|(_, t)| *t).or_else(|| result_ty(name));
    for (i, r) in spec.results.iter().enumerate() {
        let actual = module.value(data.results[i].0).ty;
        let expected = match r.ty {
            TypeRule::Free => None,
            TypeRule::Same(n) => named(n),
            TypeRule::BoolLike(n) => named(n).map(|t| bool_like(ctx, t)),
            TypeRule::Element(n) => named(n).map(|t| element(ctx, t)),
            TypeRule::Index => Some(ctx.intern_type(Type::Index)),
            TypeRule::I1 => Some(ctx.intern_type(Type::Integer(1))),
        };
        if let Some(expected) = expected {
            if expected != actual {
                let (found, want) = (type_string(cx, actual), type_string(cx, expected));
                diagnostics.error_at(op, ResultTypeMismatch::diag(i, spec.name, &want, &found));
            }
        }
    }
}

// MARK: A return against its function

/// The types the function whose body is `region` returns: those of its `function_type`.
pub fn declared_returns(module: &Module, ctx: &Context, region: RegionId) -> Option<Vec<TypeId>> {
    let r = module.region(region);
    if !module.ops.contains(r.parent) || module.get_string(module.op(r.parent).name) != "func.func" {
        return None;
    }
    let key = module.intern_string("function_type");
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(r.parent).attrs)? else { return None };
    let (_, value) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::Type(ty, _) = ctx.get_attr(*value)? else { return None };
    match ctx.get_type(*ty)? {
        Type::Func(sig) => Some(sig.outputs.to_vec()),
        _ => None,
    }
}

/// An edit replacing the source text of `span` (a recorded token span) with `text`; none when the
/// IR was not read from text.
fn replace_fix(module: &Module, span: crate::parser::ir::loc::TokenSpanIndex, text: &str, description: String) -> Option<dark_lang_diagnostics::basic::Fix> {
    use dark_lang_common::index::Index;
    if !span.is_valid() {
        return None;
    }
    let tokens = module.get_token_span(span);
    let (first, last) = (tokens.start_index(), tokens.end_index());
    if !first.is_valid() || !last.is_valid() {
        return None;
    }
    let start = module.buf.get_token_offset(first) as usize;
    let end = module.buf.get_token_offset(last) as usize + module.buf.get_token_text(last).len();
    Some(dark_lang_diagnostics::basic::Fix::replace(
        dark_lang_diagnostics::span::Span::new(start, end),
        text.to_owned(),
        Some(description),
    ))
}

/// A `return`-like op `op` (`func.return`) against the function body it is in: how many values and
/// of what types. Points at where the function's result was written, and offers to change it when
/// it is the returned value that says what the function should return.
pub fn check_return(cx: &VerifyCx<'_>, op: OpId) {
    use crate::parser::pass::PassLoc;
    let module = cx.module();
    let data = module.op(op);
    let Some(block) = module.blocks.get(data.parent) else { return };
    let Some(expected) = declared_returns(module, cx.ctx(), block.parent) else { return };
    let func = module.region(block.parent).parent;
    let site = module.region(block.parent).ret_span;
    let shown = expected.iter().map(|&t| type_string(cx, t)).collect::<Vec<_>>().join(", ");
    if data.operands.len() != expected.len() {
        cx.diagnostics().error_with(
            op,
            ReturnArityMismatch::diag(&data.operands.len().to_string(), &expected.len().to_string()),
            |b| b.expected_at_loc(PassLoc::Op(func), ReturnDeclaredHere::diag(&shown).message),
        );
        return;
    }
    for (i, (u, &want)) in data.operands.iter().zip(&expected).enumerate() {
        let have = module.value(u.value).ty;
        if have == want {
            continue;
        }
        let (found, wanted) = (type_string(cx, have), type_string(cx, want));
        // the one result the value does not match: the function may be the one to change
        let fix = (expected.len() == 1)
            .then(|| replace_fix(module, site, &found, format!("make the function return {found}")))
            .flatten()
            .map(|f| f.with_confidence(Confidence::Medium).with_applicability(Applicability::MaybeIncorrect));
        let name = crate::parser::utils::operand_label(module, u.value, i);
        let fixes: Vec<_> = fix.into_iter().collect();
        cx.diagnostics().error_with(op, ReturnTypeMismatch::diag(&found, &wanted), |b| {
            b.expected_at_loc(PassLoc::Op(func), ReturnDeclaredHere::diag(&wanted).message)
                .found_at_loc(PassLoc::Operand { op, index: i }, format!("{} is {found}", name.trim_start_matches("operand ")))
                .fixes(fixes)
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        parser::{ir::module::Module, pass::{PassManager, PassTarget, Pipeline}},
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    /// Converts `src`, lets `tamper` break the IR the way a bad pass or builder call could, and
    /// returns what `verify-types` says.
    fn verify(src: &str, tamper: impl FnOnce(&mut Module, &Context)) -> (String, bool) {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        tamper(&mut c.module, &c.ctx);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut pipeline = Pipeline::new(PassTarget::Module);
        pipeline.add(TypeVerifyPass);
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let report = capture.take().split_whitespace().collect::<Vec<_>>().join(" ");
        (report, ok)
    }

    const SRC: &str = "func.func @f(%a: i32, %b: i32) -> i32 {\n %s = arith.addi %a, %b : i32\n %c = arith.cmpi slt, %a, %b : i32\n func.return %s : i32\n}";

    fn result_of(module: &Module, name: &str) -> crate::parser::ir::ids::ValueId {
        module.values.iter().find_map(|(id, v)| (v.name.is_valid() && module.get_ident(v.name) == name).then_some(id)).unwrap()
    }

    #[test]
    fn well_typed_ir_passes() {
        let (report, ok) = verify(SRC, |_, _| {});
        assert!(ok, "{report}");
    }

    #[test]
    fn a_value_without_a_type_is_reported() {
        let (report, ok) = verify(SRC, |m, _| {
            let v = result_of(m, "s");
            m.value_mut(v).ty = TypeId::PENDING;
        });
        assert!(!ok);
        assert!(report.contains("%s has no type"), "{report}");
    }

    #[test]
    fn a_result_must_follow_from_the_operands() {
        let (report, ok) = verify(SRC, |m, ctx| {
            let v = result_of(m, "s");
            m.value_mut(v).ty = ctx.intern_type(Type::Float(crate::parser::ir::types::FloatKind::F32));
        });
        assert!(!ok);
        assert!(report.contains("arith.addi") && report.contains("f32"), "{report}");
        // a comparison gives an i1
        let (report, ok) = verify(SRC, |m, ctx| {
            let v = result_of(m, "c");
            m.value_mut(v).ty = ctx.intern_type(Type::Integer(8));
        });
        assert!(!ok && report.contains("arith.cmpi"), "{report}");
    }

    #[test]
    fn operands_must_agree_and_satisfy_the_constraint() {
        let (report, ok) = verify(SRC, |m, ctx| {
            let v = result_of(m, "a");
            m.value_mut(v).ty = ctx.intern_type(Type::Float(crate::parser::ir::types::FloatKind::F32));
        });
        assert!(!ok);
        assert!(report.contains("arith.addi"), "{report}");
    }

    #[test]
    fn a_return_must_match_its_function() {
        let (report, ok) = verify(SRC, |m, ctx| {
            let v = result_of(m, "s");
            m.value_mut(v).ty = ctx.intern_type(Type::Integer(64));
        });
        assert!(!ok);
        assert!(report.contains("returns i64, but the function returns i32"), "{report}");
    }
}
