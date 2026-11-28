//! `type.if`: code that exists only for some types of a generic function's parameters.
//!
//! ```text
//! type.if {T = "integer"} {
//!   %r = arith.addi %a, %b : T
//! } else if {T = "float"} {
//!   %r = arith.addf %a, %b : T
//! } else {
//!   ...
//! }
//! ```
//!
//! Like `target.if`, the first arm whose query holds is the one that runs, and a body yields no
//! values. A key is a generic parameter of the enclosing function; a value is a trait (`"integer"`,
//! `"!float"` for the opposite) or a type (`i32`). Inside an arm the parameter is known to have what
//! the query says, so `arith.addi` is accepted on `T` in the `integer` arm, and what the arms ask of
//! `T` is not compared across arms. When the function is instantiated, only the arm its types select
//! is checked.

use dark_lang_diagnostics::errors::diganostic_error::{
    TypeIfBadValue, TypeIfNeedsElse, TypeIfUnknownParam,
};

use crate::parser::{
    convert::dialect::{ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    ir::{
        attr::AttrValue,
        context::Context,
        dumper::generic_param_name,
        ids::{OpId, TypeId},
        loc::TokenSpanIndex,
        module::Module,
        traits::{Satisfaction, TraitTable, declared_constraint},
        types::{Binding, Bindings, GenericVar, Type},
    },
    verify::{DialectVerify, Severity, VerifyCx, report_diag, with_detail},
};

use super::TypeDialect;

/// `[%r =] type.if {query} [-> types] { … } [else if {query} { … }]… [else { … }]`
pub(super) fn parse(p: &mut Parser) -> CstParserResult {
    let mut first = true;
    loop {
        p.attr_dict();
        if first {
            p.opt_result_types();
            first = false;
        }
        p.region();
        if !p.opt_keyword("else") {
            break;
        }
        if !p.opt_keyword("if") {
            p.region();
            break;
        }
    }
    CstParserResult::Success
}

/// The queries, in order, are kept as a list; the regions are the bodies, and one more than there
/// are queries is the `else`.
pub(super) fn convert(cx: &mut OpConv<'_, '_>) -> ConvertResult {
    let mut arms = Vec::new();
    for dict in cx.find_all(NodeKind::AttrDict) {
        let id = cx.attr_node_id(dict);
        if let Some(value) = cx.ctx().get_attr(id).cloned() {
            arms.push(value);
        }
    }
    for region in cx.find_all(NodeKind::Region) {
        let r = cx.region(region);
        cx.ensure_terminator(r, "type.yield");
    }
    let list = cx.intern_attr(AttrValue::List(arms, TokenSpanIndex::INVALID));
    cx.set_attr("arms", list);
    // `-> T`: what each arm yields
    let mut results = Vec::new();
    for node in cx.nodes() {
        let kind = cx.kind(node);
        if kind == NodeKind::ExprList
            || matches!(
                kind,
                NodeKind::BuiltinType
                    | NodeKind::Type
                    | NodeKind::TypeRef
                    | NodeKind::FuncType
                    | NodeKind::SymbolType
            )
        {
            results = cx.types(node);
            break;
        }
    }
    cx.results(&results);
    ConvertResult::Success
}

/// `type.yield %a, %b : T, U`
pub(super) fn convert_yield(cx: &mut OpConv<'_, '_>) -> ConvertResult {
    let tys = cx.colon_types();
    if let Some(list) = cx.find(NodeKind::OperandList) {
        let uses: Vec<_> = cx
            .children(list)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .collect();
        for (i, u) in uses.into_iter().enumerate() {
            cx.operand(u, tys.get(i).copied());
        }
    }
    ConvertResult::Success
}

/// `type.yield %a : T`: printed with its operands (without them the printer leaves it out).
pub(super) fn dump_yield(
    w: &mut crate::parser::ir::dumper::Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &crate::parser::ir::op::Op,
) -> Option<std::fmt::Result> {
    if !op.results.is_empty() {
        return None;
    }
    Some((|| {
        w.write_str("type.yield")?;
        if !op.operands.is_empty() {
            w.write_str(" ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            for (i, u) in op.operands.iter().enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_type(ctx, module, module.value(u.value).ty)?;
            }
        }
        Ok(())
    })())
}

pub(super) fn dump(
    w: &mut crate::parser::ir::dumper::Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &crate::parser::ir::op::Op,
) -> Option<std::fmt::Result> {
    let queries = queries_of(module, ctx, op)?;
    if queries.is_empty() || !(queries.len()..=queries.len() + 1).contains(&op.regions.len()) {
        return None;
    }
    const YIELD: Option<&str> = Some("type.yield");
    Some((|| {
        w.write_str("type.if ")?;
        for (i, arm) in queries.iter().enumerate() {
            if i != 0 {
                w.write_str(" else if ")?;
            }
            w.write_attr_value(ctx, module, arm, true)?;
            if i == 0 && !op.results.is_empty() {
                w.write_str(" -> (")?;
                for (n, (v, _)) in op.results.iter().enumerate() {
                    if n != 0 {
                        w.write_str(", ")?;
                    }
                    w.write_type(ctx, module, module.value(*v).ty)?;
                }
                w.write_str(")")?;
            }
            w.write_str(" ")?;
            w.write_region_body(ctx, module, op.regions[i], false, YIELD)?;
        }
        if let Some(&other) = op.regions.get(queries.len()) {
            w.write_str(" else ")?;
            w.write_region_body(ctx, module, other, false, YIELD)?;
        }
        Ok(())
    })())
}

// MARK: Reading the op

fn queries_of(
    module: &Module,
    ctx: &Context,
    op: &crate::parser::ir::op::Op,
) -> Option<Vec<AttrValue>> {
    let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else {
        return None;
    };
    let key = module.keys.arms;
    let (_, list) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*list)? {
        AttrValue::List(arms, _) => Some(arms.clone()),
        _ => None,
    }
}

/// The `(parameter name, value)` pairs of arm `arm` of the `type.if` `op`.
fn arm_query(
    module: &Module,
    ctx: &Context,
    op: OpId,
    arm: usize,
) -> Vec<(&'static str, AttrValue)> {
    let Some(queries) = queries_of(module, ctx, module.op(op)) else {
        return Vec::new();
    };
    let Some(AttrValue::Dict(items, _)) = queries.get(arm) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|(k, v)| Some((module.get_string(*k), ctx.get_attr(*v)?.clone())))
        .collect()
}

fn is_type_if(module: &Module, op: OpId) -> bool {
    module.get_string(module.op(op).name) == "type.if"
}

/// The `type.if` arms around `op`, innermost first: the op that owns the region `op` is in, and
/// which of its regions that is. Only `type.if` owners are listed.
pub fn enclosing_arms(module: &Module, op: OpId) -> Vec<(OpId, usize)> {
    let mut out = Vec::new();
    if !op.is_valid() || !module.ops.contains(op) {
        return out;
    }
    let mut block = module.op(op).parent;
    while block.is_valid() {
        let region = module.block(block).parent;
        let owner = module.region(region).parent;
        if !module.ops.contains(owner) {
            break;
        }
        if is_type_if(module, owner) {
            if let Some(index) = module.op(owner).regions.iter().position(|&r| r == region) {
                out.push((owner, index));
            }
        }
        block = module.op(owner).parent;
    }
    out
}

/// The function around `op`, if there is one.
fn enclosing_func(module: &Module, op: OpId) -> Option<OpId> {
    let mut block = module.op(op).parent;
    while block.is_valid() {
        let owner = module.region(module.block(block).parent).parent;
        if !module.ops.contains(owner) {
            return None;
        }
        if module.get_string(module.op(owner).name) == "func.func" {
            return Some(owner);
        }
        block = module.op(owner).parent;
    }
    None
}

/// The parameter of `func` called `name`.
fn var_named(module: &Module, ctx: &Context, func: OpId, name: &str) -> Option<GenericVar> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(func).attrs)? else {
        return None;
    };
    let key = module.keys.generics;
    let (_, list) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(entries, _) = ctx.get_attr(*list)? else {
        return None;
    };
    (0..entries.len())
        .map(|i| GenericVar { index: i as u32,
        })
        .find(|&var| generic_param_name(ctx, module, func, var) == Some(name))
}

/// The trait a type has, as a name the trait table knows.
fn trait_of(ctx: &Context, ty: TypeId) -> &'static str {
    match ctx.get_type(ty.base()) {
        Some(Type::Integer(_) | Type::Index) => "integer",
        Some(Type::Float(_)) => "float",
        _ => "type",
    }
}

/// What parameter `var` is known to be at `op`: its declared constraint, narrowed by every
/// enclosing `type.if` arm that asks about it (innermost first). The `else` arm and a negated
/// query narrow nothing.
pub fn effective_constraint(
    module: &Module,
    ctx: &Context,
    op: OpId,
    var: GenericVar,
) -> Option<String> {
    for (owner, arm) in enclosing_arms(module, op) {
        let Some(func) = enclosing_func(module, owner) else {
            continue;
        };
        for (key, value) in arm_query(module, ctx, owner, arm) {
            if var_named(module, ctx, func, key) != Some(var) {
                continue;
            }
            match value {
                AttrValue::Str(s, _) => {
                    let word = module.get_string(s);
                    if !word.starts_with('!') {
                        return Some(word.to_owned());
                    }
                }
                AttrValue::Type(ty, _) => return Some(trait_of(ctx, ty).to_owned()),
                _ => {}
            }
        }
    }
    module.enclosing_generic(ctx, op).and_then(|f| declared_constraint(module, ctx, f, var))
}

/// Whether type `ty` is what `value` asks about: a trait it has (or does not, for `!trait`), or
/// that very type. A type that is not known yet (itself a universal parameter) is taken to match. Specialization only asks with types
/// that mention no parameter, so a parameter in `ty` has no header to look up and promises nothing.
fn query_holds(module: &Module, ctx: &Context, ty: TypeId, value: &AttrValue) -> bool {
    let table = ctx.extension::<TraitTable>();
    let declared = |_: GenericVar| -> Option<String> { None };
    match value {
        AttrValue::Str(s, _) => {
            let word = module.get_string(*s);
            let (negated, word) = match word.strip_prefix('!') {
                Some(rest) => (true, rest),
                None => (false, word),
            };
            match table.satisfaction(ctx, word, ty, &declared) {
                Satisfaction::Yes => !negated,
                Satisfaction::No => negated,
                Satisfaction::Deferred => true,
            }
        }
        AttrValue::Type(wanted, _) => {
            *wanted == ty || matches!(ctx.get_type(ty.base()), Some(Type::Generic(_)))
        }
        _ => true,
    }
}

/// Which region of the `type.if` `op` the types in `bindings` select: the first arm whose every
/// key holds, else the one after the last (the `else`).
pub fn selected_region(module: &Module, ctx: &Context, op: OpId, bindings: &Bindings) -> usize {
    let arms = queries_of(module, ctx, module.op(op)).map_or(0, |q| q.len());
    let func = enclosing_func(module, op);
    for arm in 0..arms {
        let holds = arm_query(module, ctx, op, arm).iter().all(|(key, value)| {
            let Some(func) = func else { return true };
            match var_named(module, ctx, func, key).and_then(|v| bindings.get(v)) {
                Some(Binding::Type(ty)) => query_holds(module, ctx, ty, value),
                _ => true,
            }
        });
        if holds {
            return arm;
        }
    }
    arms
}

/// Whether `op` is in an arm of a `type.if` that `bindings` do not select.
pub fn in_unselected_arm(module: &Module, ctx: &Context, op: OpId, bindings: &Bindings) -> bool {
    enclosing_arms(module, op)
        .into_iter()
        .any(|(owner, region)| selected_region(module, ctx, owner, bindings) != region)
}

/// The innermost arm `op` is in, as an identity to group by.
pub fn innermost_arm(module: &Module, op: OpId) -> Option<(OpId, usize)> {
    enclosing_arms(module, op).into_iter().next()
}

// MARK: Verifying

/// What a `type.yield` gives is what the `type.if` around it produces: the same number of values, of
/// the same types.
fn check_yield(cx: &VerifyCx<'_>, op: OpId) {
    use dark_lang_diagnostics::errors::diganostic_error::{YieldArityMismatch, YieldTypeMismatch};
    let module = cx.module();
    let Some(block) = module.blocks.get(module.op(op).parent) else {
        return;
    };
    let owner = module.region(block.parent).parent;
    if !module.ops.contains(owner) || !is_type_if(module, owner) {
        return;
    }
    let expected: Vec<TypeId> = module
        .op(owner)
        .results
        .iter()
        .map(|(v, _)| module.value(*v).ty)
        .collect();
    let given: Vec<TypeId> = module
        .op(op)
        .operands
        .iter()
        .map(|u| module.value(u.value).ty)
        .collect();
    if expected.len() != given.len() {
        report_diag(
            cx,
            op,
            Severity::Error,
            YieldArityMismatch::diag(&given.len().to_string(), &expected.len().to_string()),
        );
        return;
    }
    for (i, (have, want)) in given.iter().zip(&expected).enumerate() {
        if have != want {
            let (have, want) = (
                crate::parser::verify::type_string(cx, *have),
                crate::parser::verify::type_string(cx, *want),
            );
            report_diag(
                cx,
                op,
                Severity::Error,
                YieldTypeMismatch::diag(i, &have, &want),
            );
        }
    }
}

impl DialectVerify for TypeDialect {
    /// Every key names a parameter of the function around, and every value is a trait or a type.
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        let (module, ctx) = (cx.module(), cx.ctx());
        let table = ctx.extension::<TraitTable>();
        for &op in ops {
            if module.get_string(module.op(op).name) == "type.yield" {
                check_yield(cx, op);
                continue;
            }
            if !is_type_if(module, op) {
                continue;
            }
            let arms = queries_of(module, ctx, module.op(op)).map_or(0, |q| q.len());
            // exactly one arm runs, so with results every type must reach an `else`
            if !module.op(op).results.is_empty() && module.op(op).regions.len() <= arms {
                report_diag(cx, op, Severity::Error, TypeIfNeedsElse::diag());
            }
            let func = enclosing_func(module, op);
            for arm in 0..arms {
                for (key, value) in arm_query(module, ctx, op, arm) {
                    if func.and_then(|f| var_named(module, ctx, f, key)).is_none() {
                        let names: Vec<&str> = func
                            .map(|f| {
                                (0..8u32)
                                    .filter_map(|i| {
                                        generic_param_name(
                                            ctx,
                                            module,
                                            f,
                                            GenericVar { index: i },
                                        )
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let mut diag = TypeIfUnknownParam::diag(key);
                        diag = match names.is_empty() {
                            true => with_detail(
                                diag,
                                "the enclosing function has no generic parameters",
                            ),
                            false => with_detail(
                                diag,
                                format!("its parameters are {}", names.join(", ")),
                            ),
                        };
                        report_diag(cx, op, Severity::Error, diag);
                    }
                    if let AttrValue::Str(s, _) = value {
                        let word = module.get_string(s);
                        if table.kinds(word.trim_start_matches('!')).is_none() {
                            report_diag(cx, op, Severity::Error, TypeIfBadValue::diag(key, word));
                        }
                    }
                }
            }
        }
    }
}
