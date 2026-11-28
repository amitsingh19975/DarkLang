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

use std::cell::{Cell, RefCell};

use ahash::AHashMap;
use dark_lang_common::index::Index;
use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, ResultArityMismatch, ResultTypeMismatch, ReturnArityMismatch,
    ReturnDeclaredHere, ReturnTypeMismatch, TraitNotGuaranteed, TypeMismatch,
    UnexpectedOperandCount, UntypedValue,
};
use dark_lang_diagnostics::{
    basic::{Applicability, Confidence},
    errors::Diag,
};
use rayon::prelude::*;

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, TypeRule},
    dialects::typedef::guard::{effective_constraint, innermost_arm},
    ir::{
        attr::AttrValue,
        context::Context,
        dumper::generic_param_name,
        ids::{OpId, RegionId, TypeId, ValueId},
        module::Module,
        traits::{FLOAT, INT, Satisfaction, TraitTable, UNIVERSAL},
        types::{Bindings, GenericVar, Type, subst},
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    verify::{VerifyCx, VerifyOptions, dialect::group_by_dialect},
};

/// What a type check found, before it is reported: the same check serves a function as written
/// and a generic function as instantiated, and says where it is reported.
pub struct Finding {
    pub op: OpId,
    pub diag: Diag,
}

/// Types as the checks see them: those of the module, with a generic function's parameters
/// replaced by what they were instantiated with when `bindings` is set.
pub struct TypeEnv<'a> {
    pub module: &'a Module,
    pub ctx: &'a Context,
    pub bindings: Option<&'a Bindings>,
    /// The op being checked, for the needs recorded while it is.
    current: Cell<OpId>,
    /// Whether anyone is collecting needs: checked before anything is recorded.
    collecting: Cell<bool>,
    /// What the ops checked ask of generic parameters, when someone is collecting it.
    needs: RefCell<Option<Vec<Need>>>,
}

/// What one op asks of a universal parameter: a kind of type, and for `i1` or `index` exactly that.
#[derive(Debug, Clone, Copy)]
pub struct Need {
    pub var: GenericVar,
    pub op: OpId,
    /// The `type.if` arm the op is in, if any: what different arms ask is not compared.
    pub arm: Option<(OpId, usize)>,
    pub kinds: u8,
    pub exact: Option<Exact>,
    pub word: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exact {
    I1,
    Index,
}

impl<'a> TypeEnv<'a> {
    pub fn new(module: &'a Module, ctx: &'a Context, bindings: Option<&'a Bindings>) -> Self {
        TypeEnv {
            module,
            ctx,
            bindings,
            current: Cell::new(OpId::INVALID),
            collecting: Cell::new(false),
            needs: RefCell::new(None),
        }
    }

    /// The op the checks that follow are about.
    pub fn current_op(&self, op: OpId) {
        self.current.set(op);
    }

    /// Starts recording what the ops checked from now on ask of universal parameters.
    pub fn collect_needs(&self) {
        self.collecting.set(true);
        *self.needs.borrow_mut() = Some(Vec::new());
    }

    /// What was recorded since [`Self::collect_needs`].
    pub fn take_needs(&self) -> Vec<Need> {
        self.needs.borrow_mut().take().unwrap_or_default()
    }

    fn record(&self, constraint: Constraint, ty: TypeId) {
        let mut needs = self.needs.borrow_mut();
        let Some(needs) = needs.as_mut() else { return };
        let Some(Type::Generic(var)) = self.ctx.get_type(element(self.ctx, ty)) else {
            return;
        };
        let (kinds, exact, word) = match constraint {
            Constraint::IntLike => (INT, None, "integer"),
            Constraint::FloatLike => (FLOAT, None, "float"),
            Constraint::I1Like => (INT, Some(Exact::I1), "i1"),
            Constraint::Index => (INT, Some(Exact::Index), "index"),
            _ => return,
        };
        let op = self.current.get();
        needs.push(Need {
            var: *var,
            op,
            arm: innermost_arm(self.module, op),
            kinds,
            exact,
            word,
        });
    }

    /// `ty` with the parameters this environment binds replaced by their types.
    pub fn resolve(&self, ty: TypeId) -> TypeId {
        self.bindings.map_or(ty, |b| subst(self.ctx, ty, b))
    }

    /// The type of `value` here.
    pub fn ty(&self, value: ValueId) -> TypeId {
        let ty = self.module.value(value).ty;
        self.bindings.map_or(ty, |b| subst(self.ctx, ty, b))
    }

    /// How a type reads in a message.
    pub fn show(&self, ty: TypeId) -> String {
        let mut out = String::new();
        let _ =
            crate::parser::ir::dumper::Writer::new(&mut out).write_type(self.ctx, self.module, ty);
        out
    }

    /// Whether `ty` has what `constraint` asks for. A bounded parameter has what its bound
    /// implies; a universal one is not known until it is instantiated.
    pub fn satisfies(&self, constraint: Constraint, ty: TypeId) -> Satisfaction {
        let answer = self.answer(constraint, ty);
        // a bounded parameter's uses are recorded too: they say how much of the bound is used
        if self.collecting.get() {
            self.record(constraint, ty);
        }
        answer
    }

    /// What parameter `var` is known to be where the op being checked is: its declared constraint,
    /// narrowed by the `type.if` arms around the op.
    fn declared(&self, var: GenericVar) -> Option<String> {
        match self.current.get() {
            op if op.is_valid() => effective_constraint(self.module, self.ctx, op, var),
            // no op being checked: no header to say what the parameter is
            _ => None,
        }
    }

    fn answer(&self, constraint: Constraint, ty: TypeId) -> Satisfaction {
        if let Some(yes) =
            crate::parser::declarative::shape::structural(constraint, self.ctx.get_type(ty))
        {
            return if yes {
                Satisfaction::Yes
            } else {
                Satisfaction::No
            };
        }
        // the common case first, with no table and no search for what a parameter is known to be:
        // a type that is not a parameter answers from its own kind
        let elem = element(self.ctx, ty);
        let concrete = match self.ctx.get_type(elem) {
            Some(Type::Generic(_)) => None,
            Some(Type::Integer(bits)) => Some((true, false, *bits == 1, false)),
            Some(Type::Index) => Some((true, false, false, true)),
            Some(Type::Float(_)) => Some((false, true, false, false)),
            Some(_) => Some((false, false, false, false)),
            None => return Satisfaction::Yes,
        };
        if let Some((int, float, i1, index)) = concrete {
            let yes = match constraint {
                Constraint::Any => true,
                Constraint::IntLike => int,
                Constraint::FloatLike => float,
                Constraint::I1Like => i1,
                Constraint::Index => index,
                _ => true,
            };
            return if yes {
                Satisfaction::Yes
            } else {
                Satisfaction::No
            };
        }

        let table = self.ctx.extension::<TraitTable>();
        let declared = |var| self.declared(var);
        match constraint {
            Constraint::Any => Satisfaction::Yes,
            Constraint::IntLike => table.satisfaction(self.ctx, "integer", ty, &declared),
            Constraint::FloatLike => table.satisfaction(self.ctx, "float", ty, &declared),
            Constraint::I1Like | Constraint::Index => match self.ctx.get_type(elem) {
                Some(Type::Generic(var)) => match declared(*var) {
                    Some(have) if have != UNIVERSAL => Satisfaction::No,
                    _ => Satisfaction::Deferred,
                },
                _ => Satisfaction::No,
            },
            _ => Satisfaction::Yes,
        }
    }

    /// The finding for an operand of `ty` that `constraint` does not accept: a bounded parameter
    /// is told what its bound lacks, anything else what was expected. None when it is accepted
    /// (or not known yet).
    pub fn constraint_diag(
        &self,
        constraint: Constraint,
        ty: TypeId,
        operand: &str,
        op_name: &str,
    ) -> Option<Diag> {
        if self.satisfies(constraint, ty) != Satisfaction::No {
            return None;
        }
        if let Some(Type::Generic(var)) = self.ctx.get_type(element(self.ctx, ty)) {
            if let (Some(name), Some(declared), Some(needed)) = (
                self.module
                    .enclosing_generic(self.ctx, self.current.get())
                    .and_then(|f| generic_param_name(self.ctx, self.module, f, *var)),
                self.declared(*var),
                constraint.trait_word(),
            ) {
                return Some(TraitNotGuaranteed::diag(name, op_name, needed, &declared));
            }
        }
        let shown = self.show(ty);
        if let Some(diag) = constraint.custom_diag(&shown) {
            return Some(diag);
        }
        Some(OperandTypeMismatch::diag(
            operand,
            op_name,
            constraint.describe(),
            &shown,
        ))
    }
}

/// Implemented by a dialect that checks the types of its ops, and returned by
/// `IrDialect::as_type_verifier`.
pub trait TypeVerify: Send + Sync {
    /// What is wrong with the types of `op`, an op of this dialect, in `env`. Called on several
    /// threads, for the ops `checks_op` says it has something to say about.
    fn type_findings(&self, _env: &TypeEnv<'_>, _op: OpId, _out: &mut Vec<Finding>) {}

    /// Whether `type_findings` looks at ops called `name`: asked once per name, so that the ops
    /// it ignores cost nothing.
    fn checks_op(&self, _name: &str) -> bool {
        false
    }

    /// Checks that need all the ops of the dialect together (one report per distinct callee), after
    /// the per-op ones.
    fn verify_types(&self, _cx: &VerifyCx<'_>, _ops: &[OpId]) {}
}

/// Everything wrong with the types of `op` in `env`: against its description, and what its
/// dialect adds.
pub fn op_findings(env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
    env.current.set(op);
    let data = env.module.op(op);
    let Some(dialect) = env.module.resolve_dialect(env.ctx, data.dialect) else {
        return;
    };
    if let Some(spec) = dialect.op_spec(env.module.get_string(data.name)) {
        spec_findings(env, op, spec, out);
    }
    if let Some(verifier) = dialect.as_type_verifier() {
        verifier.type_findings(env, op, out);
    }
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
            let Some(dialect) = module.resolve_dialect(ctx, *id) else {
                continue;
            };
            let verifier = dialect.as_type_verifier();
            let check = |chunk: &[OpId]| {
                // one per chunk: it records as it checks, so threads do not share it
                let env = TypeEnv::new(module, ctx, None);
                // what to do for each op name met, found once, not once per op
                let mut by_name: AHashMap<
                    dark_lang_common::value_store::StringLiteralId,
                    (Option<&'static OpSpec>, bool),
                > = AHashMap::new();
                for &op in chunk {
                    env.current_op(op);
                    check_defined(&vcx, op);
                    let name = module.op(op).name;
                    let &mut (spec, finds) = by_name.entry(name).or_insert_with(|| {
                        let text = module.get_string(name);
                        (
                            dialect.op_spec(text),
                            verifier.is_some_and(|v| v.checks_op(text)),
                        )
                    });
                    if spec.is_none() && !finds {
                        continue;
                    }
                    let mut found = Vec::new();
                    if let Some(spec) = spec {
                        spec_findings(&env, op, spec, &mut found);
                    }
                    if finds {
                        if let Some(verifier) = verifier {
                            verifier.type_findings(&env, op, &mut found);
                        }
                    }
                    for f in found {
                        vcx.diagnostics().error_at(f.op, f.diag);
                    }
                }
            };
            if parallel {
                ops.par_chunks(CHUNK).for_each(check);
            } else {
                check(ops);
            }
            if let Some(verifier) = verifier {
                verifier.verify_types(&vcx, ops);
            }
        }

        if vcx.diagnostics().error_count() > before {
            Err(PassFailure)
        } else {
            Ok(())
        }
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
        let name = if v.name.is_valid() {
            format!("%{}", module.get_ident(v.name))
        } else {
            "this value".to_owned()
        };
        cx.diagnostics().error_at(op, UntypedValue::diag(&name));
    }
}

// MARK: Declaratively described ops

/// The element type of a shaped type, or the type itself.
fn element(ctx: &Context, ty: TypeId) -> TypeId {
    match ctx.get_type(ty) {
        Some(Type::Vector { elem, .. })
        | Some(Type::Tensor { elem, .. })
        | Some(Type::Memref { elem, .. }) => *elem,
        _ => ty,
    }
}

/// `i1`, or the shaped type with `i1` elements.
pub fn bool_like(ctx: &Context, ty: TypeId) -> TypeId {
    let i1 = ctx.intern_type(Type::Integer(1));
    match ctx.get_type(ty).cloned() {
        Some(Type::Vector { dims, .. }) => ctx.intern_type(Type::Vector { elem: i1, dims }),
        Some(Type::Tensor { dims, attrs, .. }) => ctx.intern_type(Type::Tensor {
            elem: i1,
            dims,
            attrs,
        }),
        _ => i1,
    }
}

fn spec_findings(env: &TypeEnv<'_>, op: OpId, spec: &OpSpec, out: &mut Vec<Finding>) {
    let (module, ctx) = (env.module, env.ctx);
    let data = module.op(op);
    let mut report = |diag: Diag| out.push(Finding { op, diag });

    // the operands, split between the entries of the description
    let ty_of = |i: usize| env.ty(data.operands[i].value);
    let mut entries: smallvec::SmallVec<[(&str, std::ops::Range<usize>, Constraint); 3]> =
        smallvec::SmallVec::new();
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
    let variadic = spec
        .operands
        .iter()
        .any(|o| matches!(o.arity, Arity::Variadic));
    if (!variadic && data.operands.len() != fixed) || data.operands.len() < fixed {
        report(UnexpectedOperandCount::diag(
            spec.name,
            &fixed.to_string(),
            data.operands.len(),
        ));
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
    let mut types: smallvec::SmallVec<[(&str, Option<TypeId>); 3]> = smallvec::SmallVec::new();
    for (name, range, constraint) in &entries {
        let first = range.clone().next().map(ty_of);
        if let Some(first) = first {
            for i in range.clone() {
                let ty = ty_of(i);
                // the name of the operand is built only when there is something to say about it
                let label =
                    || crate::parser::utils::operand_label(module, data.operands[i].value, i);
                if ty != first {
                    report(OperandTypeMismatch::diag(
                        &label(),
                        spec.name,
                        &env.show(first),
                        &env.show(ty),
                    ));
                } else if env.satisfies(*constraint, ty) == Satisfaction::No {
                    if let Some(diag) = env.constraint_diag(*constraint, ty, &label(), spec.name) {
                        report(diag);
                    }
                }
            }
        }
        types.push((name, first));
    }

    // the results follow from the operands
    if data.results.len() != spec.results.len() {
        report(ResultArityMismatch::diag(
            spec.name,
            data.results.len(),
            spec.results.len(),
        ));
        return;
    }
    let result_ty = |name: &str| {
        spec.results
            .iter()
            .position(|r| r.name == name)
            .map(|i| env.ty(data.results[i].0))
    };
    let named = |name: &str| {
        types
            .iter()
            .find(|(n, _)| *n == name)
            .and_then(|(_, t)| *t)
            .or_else(|| result_ty(name))
    };
    for (i, r) in spec.results.iter().enumerate() {
        let actual = env.ty(data.results[i].0);
        let expected = match r.ty {
            TypeRule::Free => None,
            TypeRule::Same(n) => named(n),
            TypeRule::BoolLike(n) => named(n).map(|t| bool_like(ctx, t)),
            TypeRule::Element(n) => named(n).map(|t| element(ctx, t)),
            TypeRule::Index => Some(ctx.intern_type(Type::Index)),
            TypeRule::I1 => Some(ctx.intern_type(Type::Integer(1))),
            TypeRule::Ptr => Some(ctx.intern_type(Type::Ptr)),
        };
        if let Some(expected) = expected {
            if expected != actual {
                report(ResultTypeMismatch::diag(
                    i,
                    spec.name,
                    &env.show(expected),
                    &env.show(actual),
                ));
            }
        } else if r.constraint != Constraint::Any
            && env.satisfies(r.constraint, actual) == Satisfaction::No
        {
            // a result type the format writes, which its constraint does not accept
            let shown = env.show(actual);
            report(r.constraint.custom_diag(&shown).unwrap_or_else(|| {
                ResultTypeMismatch::diag(i, spec.name, r.constraint.describe(), &shown)
            }));
        }
    }

    // the types the op names that belong to no value
    for attr in spec.type_attrs {
        let key = module.attr_key(attr.attr);
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) else {
            continue;
        };
        let Some((_, value)) = items.iter().find(|(k, _)| *k == key) else {
            continue;
        };
        let Some(AttrValue::Type(ty, _)) = ctx.get_attr(*value) else {
            continue;
        };
        let ty = env.resolve(*ty);
        if attr.constraint != Constraint::Any
            && env.satisfies(attr.constraint, ty) == Satisfaction::No
        {
            let shown = env.show(ty);
            report(attr.constraint.custom_diag(&shown).unwrap_or_else(|| {
                TypeMismatch::diag("the type", spec.name, &shown, attr.constraint.describe())
            }));
        }
    }
}

// MARK: A return against its function

/// The types the function whose body is `region` returns: those of its `function_type`.
pub fn declared_returns(module: &Module, ctx: &Context, region: RegionId) -> Option<Vec<TypeId>> {
    declared_returns_with(module, ctx, region, module.keys.function_type)
}

/// [`declared_returns`] with the key of `function_type` already interned, for a caller that asks
/// many times.
pub fn declared_returns_with(
    module: &Module,
    ctx: &Context,
    region: RegionId,
    key: dark_lang_common::value_store::StringLiteralId,
) -> Option<Vec<TypeId>> {
    let r = module.region(region);
    if !module.ops.contains(r.parent) {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(r.parent).attrs)? else {
        return None;
    };
    let (_, value) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::Type(ty, _) = ctx.get_attr(*value)? else {
        return None;
    };
    match ctx.get_type(*ty)? {
        Type::Func(sig) => Some(sig.outputs.to_vec()),
        _ => None,
    }
}

/// An edit replacing the source text of a recorded token span with `text`; none when the IR was
/// not read from text.
fn replace_fix(
    module: &Module,
    span: crate::parser::ir::loc::TokenSpanIndex,
    text: &str,
    description: String,
) -> Option<dark_lang_diagnostics::basic::Fix> {
    if !span.is_valid() {
        return None;
    }
    let tokens = module.get_token_span(span);
    crate::parser::utils::replace_tokens_fix(
        module,
        tokens.start_index(),
        tokens.end_index(),
        text,
        description,
    )
}

/// A `return`-like op `op` (`func.return`) against the function body it is in: how many values and
/// of what types. Points at where the function's result was written, and offers to change it when
/// it is the returned value that says what the function should return.
pub fn check_return(cx: &VerifyCx<'_>, op: OpId) {
    check_return_with(cx, op, cx.module().keys.function_type);
}

/// [`check_return`] with the key of `function_type` already interned.
pub fn check_return_with(
    cx: &VerifyCx<'_>,
    op: OpId,
    function_type: dark_lang_common::value_store::StringLiteralId,
) {
    use crate::parser::pass::PassLoc;
    let module = cx.module();
    let data = module.op(op);
    let Some(block) = module.blocks.get(data.parent) else {
        return;
    };
    // a return in the body of a function; one in a nested region is that region's owner's business
    let owner = module.region(block.parent).parent;
    if !module.ops.contains(owner) || module.get_string(module.op(owner).name) != "func.func" {
        return;
    }
    let Some(expected) = declared_returns_with(module, cx.ctx(), block.parent, function_type)
    else {
        return;
    };
    let func = module.region(block.parent).parent;
    let site = module.region(block.parent).ret_span;
    let shown = expected
        .iter()
        .map(|&t| type_string(cx, t))
        .collect::<Vec<_>>()
        .join(", ");
    if data.operands.len() != expected.len() {
        cx.diagnostics().error_with(
            op,
            ReturnArityMismatch::diag(
                &data.operands.len().to_string(),
                &expected.len().to_string(),
            ),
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
            .then(|| {
                replace_fix(
                    module,
                    site,
                    &found,
                    format!("make the function return {found}"),
                )
            })
            .flatten()
            .map(|f| {
                f.with_confidence(Confidence::Medium)
                    .with_applicability(Applicability::MaybeIncorrect)
            });
        let name = crate::parser::utils::operand_label(module, u.value, i);
        let fixes: Vec<_> = fix.into_iter().collect();
        cx.diagnostics()
            .error_with(op, ReturnTypeMismatch::diag(&found, &wanted), |b| {
                b.expected_at_loc(PassLoc::Op(func), ReturnDeclaredHere::diag(&wanted).message)
                    .found_at_loc(
                        PassLoc::Operand { op, index: i },
                        format!("{} is {found}", name.trim_start_matches("operand ")),
                    )
                    .fixes(fixes)
            });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        parser::{
            ir::module::Module,
            pass::{PassManager, PassTarget, Pipeline},
        },
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    /// Converts `src`, lets `tamper` break the IR the way a bad pass or builder call could, and
    /// returns what `verify-types` says.
    fn verify(src: &str, tamper: impl FnOnce(&mut Module, &Context)) -> (String, bool) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        tamper(&mut c.module, &c.ctx);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut pipeline = Pipeline::new(PassTarget::Module);
        pipeline.add(TypeVerifyPass);
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let report = capture
            .take()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        (report, ok)
    }

    const SRC: &str = "func.func @f(%a: i32, %b: i32) -> i32 {\n %s = arith.addi %a, %b : i32\n %c = arith.cmpi slt, %a, %b : i32\n func.return %s : i32\n}";

    fn result_of(module: &Module, name: &str) -> crate::parser::ir::ids::ValueId {
        module
            .values
            .iter()
            .find_map(|(id, v)| {
                (v.name.is_valid() && module.get_ident(v.name) == name).then_some(id)
            })
            .unwrap()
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
            m.value_mut(v).ty =
                ctx.intern_type(Type::Float(crate::parser::ir::types::FloatKind::F32));
        });
        assert!(!ok);
        assert!(
            report.contains("arith.addi") && report.contains("f32"),
            "{report}"
        );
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
            m.value_mut(v).ty =
                ctx.intern_type(Type::Float(crate::parser::ir::types::FloatKind::F32));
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
        assert!(
            report.contains("returns i64, but the function returns i32"),
            "{report}"
        );
    }
}
