//! IR for `func.func`, `func.call` and `func.return`.

use dark_lang_common::index::Index as _;
use dark_lang_diagnostics::basic::{Applicability, Confidence};
use dark_lang_diagnostics::errors::diganostic_error::{
    ReturnArityMismatch, ReturnDeclaredHere, ReturnTypeMismatch, UnexpectedOperandCount,
    ValueTypeHere,
};
use smallvec::SmallVec;

use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::errors::diganostic_error::{
    CallArityMismatch, CallTypeMismatch, CannotInferType, ConstraintNotSatisfied, GenericArgCount,
};

use crate::parser::{
    convert::{
        Mark, Where,
        dialect::{CheckCx, ConvertResult, FinishCx, IrConverter, OpConv},
    },
    cst::{NodeId, node::NodeKind},
    ir::{
        attr::AttrValue,
        ids::{OpId, TypeId},
        loc::TokenSpanIndex,
        op::RegionKind,
        types::{Binding, Bindings, GenericVar, Type, TypeSig, subst, unify},
    },
};

use super::FuncDialect;

impl IrConverter for FuncDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "func.func" => function(cx),
            "func.call" => call(cx),
            "func.return" => ret(cx),
            "func.constant" => constant(cx),
            "func.call_indirect" => call_indirect(cx),
            "func.closure" => closure(cx),
            "func.call_closure" => call_closure(cx),
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }

    fn finish(&self, cx: &mut FinishCx<'_, '_>) {
        cx.par_check(check_calls);
    }

    fn check(&self, cx: &mut CheckCx<'_>, ops: &[OpId]) {
        check_calls(cx, ops);
    }
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::BuiltinType
            | NodeKind::Type
            | NodeKind::TypeRef
            | NodeKind::FuncType
            | NodeKind::SymbolType
    )
}

/// The signature of a function-typed attribute value.
fn signature(cx: &OpConv, ty: TypeId) -> Option<TypeSig> {
    match cx.type_of(ty)? {
        Type::Func(sig) => Some(sig),
        _ => None,
    }
}

/// `func.func [vis] @name(%a: i32, ...) -> r [attributes {..}] [{ body }]`
fn function(cx: &mut OpConv) {
    // the name
    let Some(sym) = cx.find(NodeKind::SymboldRef) else {
        return;
    };
    let Some(name_node) = cx.find_in(sym, NodeKind::Name) else {
        return;
    };
    let name = cx.name_text(name_node);
    let name_at = cx.at_node(name_node);
    cx.set_sym_name_at(&name, name_at);
    let sym_attr = cx.str_attr(&name);

    // generic parameters, in scope for the signature and the body
    let generics = match cx.find(NodeKind::GenericHeader) {
        Some(header) => declare_generics(cx, header),
        None => false,
    };

    // `where M = tensor<4xT>`: names for types, usable in the signature and the body
    let where_clause = cx.find(NodeKind::WhereClause);
    if let Some(w) = where_clause {
        cx.begin_local_types();
        for b in cx.children(w) {
            if cx.kind(b) != NodeKind::WhereBinding {
                continue;
            }
            let name = cx.find_in(b, NodeKind::Name).map(|n| cx.name_text(n));
            let ty = cx
                .children(b)
                .into_iter()
                .find(|&n| is_type_node(cx.kind(n)))
                .map(|n| cx.ty(n));
            if let (Some(name), Some(ty)) = (name, ty) {
                cx.bind_local_type(&name, ty);
            }
        }
    }

    // visibility
    let mut visibility = None;
    if let Some(vis) = cx.find(NodeKind::Visibility) {
        if let Some(&t) = cx.tokens_of(vis).first() {
            let text = cx.token_text(t);
            if text != "public" {
                visibility = Some(cx.str_attr(&text));
            }
        }
    }

    // parameters: names (definitions) and types
    let mut inputs: SmallVec<[TypeId; 1]> = SmallVec::new();
    let mut named: Vec<(String, TypeId)> = Vec::new();
    let mut unnamed = 0;
    // the first name written, to point at when a declaration has names
    let mut first_name = None;
    // the attribute dictionary of each parameter, `{}` for one without
    let mut arg_attrs: Vec<AttrValue> = Vec::new();
    let mut any_arg_attrs = false;
    if let Some(list) = cx.find(NodeKind::ParamList) {
        for item in cx.children(list) {
            if cx.kind(item) != NodeKind::ParamItem {
                continue;
            }
            let dict = cx
                .find_in(item, NodeKind::AttrDict)
                .map(|d| cx.attr(d))
                .and_then(|id| cx.ctx().get_attr(id).cloned());
            any_arg_attrs |= matches!(&dict, Some(AttrValue::Dict(items, _)) if !items.is_empty());
            arg_attrs.push(dict.unwrap_or(AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID)));
            let parts = cx.children(item);
            let ty = parts
                .iter()
                .copied()
                .find(|&n| is_type_node(cx.kind(n)))
                .map(|n| cx.ty(n))
                .unwrap_or(TypeId::POISON);
            inputs.push(ty);
            match cx.find_in(item, NodeKind::ValueDef) {
                Some(def) => {
                    let pname: String = cx
                        .tokens_of(def)
                        .iter()
                        .skip(1)
                        .map(|&t| cx.token_text(t))
                        .collect();
                    first_name.get_or_insert(def);
                    named.push((pname, ty));
                }
                None => unnamed += 1,
            }
        }
    }

    // results: a type or a parenthesised list, right after the parameters
    let mut outputs: SmallVec<[TypeId; 1]> = SmallVec::new();
    let mut results_node = None;
    for node in cx.nodes() {
        let kind = cx.kind(node);
        if kind == NodeKind::ExprList || is_type_node(kind) {
            outputs = cx.types(node).into_iter().collect();
            results_node = Some(node);
            break;
        }
    }

    let func_ty = cx.intern_type(Type::Func(TypeSig {
        inputs: inputs.clone(),
        outputs,
    }));
    let ty_attr = cx.type_attr(func_ty);
    // one dictionary for the three: they are set together, and the name is different in every function
    match visibility {
        Some(vis) => cx.set_attrs(&[
            ("sym_name", sym_attr),
            ("sym_visibility", vis),
            ("function_type", ty_attr),
        ]),
        None => cx.set_attrs(&[("sym_name", sym_attr), ("function_type", ty_attr)]),
    }

    if any_arg_attrs {
        let list = cx.intern_attr(AttrValue::List(arg_attrs, TokenSpanIndex::INVALID));
        cx.set_attr("arg_attrs", list);
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }

    match cx.find(NodeKind::Region) {
        Some(region) => {
            if unnamed > 0 {
                let at = cx.loc_of(region);
                cx.error(
                    at,
                    UnexpectedOperandCount::diag(
                        "func.func (a definition names its parameters)",
                        &named.len().to_string(),
                        named.len() + unnamed,
                    ),
                );
            }
            cx.enter_function_results(results_node);
            let body = cx.region_with(region, RegionKind::SsaCfg, &named);
            cx.leave_function_results();
            if let Some(node) = results_node {
                cx.set_results_site(body, node);
            }
        }
        None => {
            if !named.is_empty() {
                // at the first name, not at the keyword that starts the declaration
                match first_name {
                    Some(def) => {
                        let at = cx.loc_of(def);
                        cx.unsupported(at, "naming the parameters of a declaration");
                    }
                    None => {
                        let at = cx.at();
                        cx.unsupported(at, "naming the parameters of a declaration");
                    }
                }
            }
        }
    }
    if where_clause.is_some() {
        cx.end_local_types();
    }
    if generics {
        cx.end_generics();
    }
    cx.results(&[]);
}

/// `<T: integer, N: index>`: declares the parameters (and records them in the `generics`
/// attribute).
fn declare_generics(cx: &mut OpConv, header: NodeId) -> bool {
    let decls = cx.read_generics(header);
    cx.declare_generics(&decls);
    true
}

/// `%r = func.call @f(%a, %b) : (i32, i32) -> i32`
fn call(cx: &mut OpConv) {
    let sig = cx
        .find(NodeKind::TypeSign)
        .and_then(|s| cx.children(s).first().copied())
        .map(|f| cx.ty(f))
        .and_then(|t| signature(cx, t));
    let Some(sig) = sig else {
        let at = cx.at();
        cx.unsupported(at, "a call without a function type");
        return;
    };

    if let Some(callee) = cx.find(NodeKind::SymboldRef) {
        let callee = cx.attr(callee);
        cx.set_attr("callee", callee);
    }
    // `@f<i32, 16>`: kept as written; `finish` checks them against the callee
    if let Some(args) = cx.find(NodeKind::GenericArgs) {
        let mut values = Vec::new();
        for a in cx.children(args) {
            let id = cx.attr(a);
            if let Some(v) = cx.ctx().get_attr(id).cloned() {
                values.push(v);
            }
        }
        let list = cx.intern_attr(AttrValue::List(values, TokenSpanIndex::INVALID));
        cx.set_attr("bindings", list);
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }

    let mut got = 0usize;
    if let Some(list) = cx.find(NodeKind::OperandList) {
        let uses: Vec<NodeId> = cx
            .children(list)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .collect();
        for (i, u) in uses.into_iter().enumerate() {
            cx.operand(u, sig.inputs.get(i).copied());
            got += 1;
        }
    }
    if got != sig.inputs.len() {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag("func.call", &sig.inputs.len().to_string(), got),
        );
    }
    cx.results(&sig.outputs);
}

/// `func.return %a, %b : i32, i64`: checked against the enclosing function's results.
fn ret(cx: &mut OpConv) {
    let annotated = cx.colon_types();

    // the results the function declares
    let expected: Option<Vec<TypeId>> = cx.enclosing_op().and_then(|op| {
        if cx.op_name(op) != Some("func.func") {
            return None;
        }
        match cx.attr_of(op, "function_type")? {
            AttrValue::Type(ty, _) => signature(cx, ty).map(|s| s.outputs.to_vec()),
            _ => None,
        }
    });

    let uses: Vec<NodeId> = cx
        .find(NodeKind::OperandList)
        .map(|l| {
            cx.children(l)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
                .collect()
        })
        .unwrap_or_default();

    // the types written on the return, as nodes (to point at, and to offer to replace)
    let written: Vec<NodeId> = {
        let mut found = Vec::new();
        if let Some(sign) = cx.find(NodeKind::TypeSign) {
            let mut stack = vec![sign];
            while let Some(n) = stack.pop() {
                for c in cx.children(n).into_iter().rev() {
                    if is_type_node(cx.kind(c)) {
                        found.push(c);
                    } else {
                        stack.push(c);
                    }
                }
            }
            // popped from the back: restore source order
            found.sort_by_key(|&n| cx.at_node(n).value());
        }
        found
    };

    let mut values = Vec::with_capacity(uses.len());
    for (i, u) in uses.iter().enumerate() {
        // a written type that is not the function's is reported once, against the function
        let declared = expected.as_ref().and_then(|e| e.get(i).copied());
        let want = match annotated.get(i).copied() {
            Some(written) if declared.is_some_and(|d| d != written) => None,
            Some(written) => Some(written),
            None => declared,
        };
        values.push(cx.operand(*u, want));
    }

    let Some(expected) = &expected else { return };
    let declared = cx.results_site();
    // the function's result type, shown where it was written
    let declared_note = |_: &OpConv, ty: &str| {
        declared.map(|d| (d, Mark::Expected, ReturnDeclaredHere::diag(ty).message))
    };

    if uses.len() != expected.len() {
        let at = cx.at();
        let shown = expected
            .iter()
            .map(|t| cx.type_string(*t))
            .collect::<Vec<_>>()
            .join(", ");
        let notes = declared_note(cx, &shown).into_iter().collect();
        cx.error_enriched(
            at,
            ReturnArityMismatch::diag(&uses.len().to_string(), &expected.len().to_string()),
            notes,
            Vec::new(),
        );
        return;
    }

    // the `: types` written on the return must be the function's
    for (i, ty) in annotated.iter().enumerate() {
        let Some(want) = expected.get(i) else {
            continue;
        };
        if want == ty {
            continue;
        }
        // the mark spans the whole statement, `func.return %s : i32`
        let at = match written.get(i) {
            Some(&node) => Where {
                first: cx.at(),
                last: cx.loc_of(node).last,
            },
            None => Where::from(cx.at()),
        };
        let (found, wanted) = (cx.type_string(*ty), cx.type_string(*want));
        let mut notes: Vec<_> = declared_note(cx, &wanted).into_iter().collect();
        let mut fixes = Vec::new();

        // who is right? the value says: if it has the function's type, the written type is the
        // mistake; if it has the written type, the function's result is
        let actual = values
            .get(i)
            .map(|&v| cx.value_ty(v))
            .filter(|&t| t != TypeId::PENDING);
        if let Some(value) = values.get(i).copied() {
            if let Some(site) = cx.value_site(value) {
                let have = cx.type_string(cx.value_ty(value));
                notes.push((
                    site,
                    Mark::Found,
                    ValueTypeHere::diag(&cx.value_name(value), &have).message,
                ));
            }
        }
        if actual == Some(*want) {
            if let Some(&node) = written.get(i) {
                let site = cx.loc_of(node);
                fixes.push(cx.replace_fix(
                    site,
                    &wanted,
                    &format!("write {wanted}, the type the function returns"),
                ));
            }
        } else if actual == Some(*ty) && expected.len() == 1 {
            if let Some(site) = declared {
                fixes.push(
                    cx.replace_fix(site, &found, &format!("make the function return {found}"))
                        .with_confidence(Confidence::Medium)
                        .with_applicability(Applicability::MaybeIncorrect),
                );
            }
        }
        cx.error_enriched(at, ReturnTypeMismatch::diag(&found, &wanted), notes, fixes);
    }
}

// MARK: Checking calls against callees

struct GenericParamInfo {
    name: String,
    /// `Some(trait)` for a type parameter; `None` for a constant parameter.
    constraint: Option<String>,
}

fn generics_of(cx: &CheckCx, func: OpId) -> Vec<GenericParamInfo> {
    let Some(AttrValue::List(entries, _)) = cx.attr_of(func, "generics") else {
        return Vec::new();
    };
    let module = cx.module();
    let (name_key, constraint_key) = (module.keys.name, module.keys.constraint);
    entries
        .iter()
        .filter_map(|entry| {
            let AttrValue::Dict(fields, _) = entry else {
                return None;
            };
            let field = |key| {
                fields
                    .iter()
                    .find(|(k, _)| *k == key)
                    .and_then(|(_, v)| cx.ctx().get_attr(*v))
            };
            let name = match field(name_key)? {
                AttrValue::Str(s, _) => module.get_string(*s).to_owned(),
                _ => return None,
            };
            let constraint = match field(constraint_key)? {
                AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
                _ => None,
            };
            Some(GenericParamInfo { name, constraint })
        })
        .collect()
}

fn satisfies(cx: &CheckCx, constraint: &str, ty: TypeId) -> bool {
    let table = cx
        .ctx()
        .extension::<crate::parser::ir::traits::TraitTable>();
    table.holds(cx.ctx(), constraint, ty, &|var| {
        generics_of(cx, var.owner)
            .get(var.index as usize)
            .and_then(|p| p.constraint.clone())
    })
}

fn function_sig(cx: &CheckCx, func: OpId) -> Option<TypeSig> {
    match cx.attr_of(func, "function_type")? {
        AttrValue::Type(ty, _) => match cx.ctx().get_type(ty.base())? {
            Type::Func(sig) => Some(sig.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Every `func.call` against the function it names: arity and types, and for a generic callee
/// the generic arguments (given, or inferred from the call's types) and their constraints.
fn check_calls(cx: &mut CheckCx, calls: &[OpId]) {
    for &call in calls {
        if cx.module().get_string(cx.module().op(call).name) != "func.call" {
            continue;
        }
        let Some(AttrValue::SymbolRef(path, _)) = cx.attr_of(call, "callee") else {
            continue;
        };
        let Some(callee) = cx.resolve(call, &path) else {
            // a function the host provides: checked against the signature it gave, when it gave one; an unresolved name is already reported
            if let Some(sig) = cx.module().extern_signature(&path).cloned() {
                check_extern_call(cx, call, &path, &sig);
            }
            continue;
        };
        if cx.module().get_string(cx.module().op(callee).name) != "func.func" {
            continue;
        }
        let Some(sig) = function_sig(cx, callee) else {
            continue;
        };
        let callee_name: String = path
            .iter()
            .map(|&id| format!("@{}", cx.module().get_ident(id)))
            .collect::<Vec<_>>()
            .join("::");

        let (given_in, given_out): (Vec<TypeId>, Vec<TypeId>) = {
            let op = cx.module().op(call);
            (
                op.operands
                    .iter()
                    .map(|u| cx.module().value(u.value).ty)
                    .collect(),
                op.results
                    .iter()
                    .map(|(v, _)| cx.module().value(*v).ty)
                    .collect(),
            )
        };

        // arity first: a wrong count makes the type comparison meaningless
        if given_in.len() != sig.inputs.len() {
            cx.error_at_op(
                call,
                CallArityMismatch::diag(
                    &callee_name,
                    &sig.inputs.len().to_string(),
                    given_in.len(),
                ),
            );
            continue;
        }
        if given_out.len() != sig.outputs.len() {
            cx.error_at_op(
                call,
                CallTypeMismatch::diag(
                    "result count",
                    &callee_name,
                    &sig.outputs.len().to_string(),
                    &given_out.len().to_string(),
                ),
            );
            continue;
        }

        let params = generics_of(cx, callee);
        let mut bindings = Bindings::new();
        let var = |i: usize| GenericVar {
            owner: callee,
            index: i as u32,
        };

        // explicit arguments: `@f<i32, 16>`
        if let Some(AttrValue::List(args, _)) = cx.attr_of(call, "bindings") {
            if args.len() != params.len() {
                cx.error_at_op(
                    call,
                    GenericArgCount::diag(&callee_name, params.len(), args.len()),
                );
                continue;
            }
            let mut ok = true;
            for (i, (arg, param)) in args.iter().zip(&params).enumerate() {
                match (arg, param.constraint.is_some()) {
                    (AttrValue::Type(ty, _), true) => bindings.insert(var(i), Binding::Type(*ty)),
                    (AttrValue::Int(id, _), false) => {
                        let n = cx.module().buf.value_store.get_int(id).to_u64();
                        match n {
                            Some(n) => bindings.insert(var(i), Binding::Extent(n)),
                            None => {
                                cx.error_at_op(
                                    call,
                                    ConstraintNotSatisfied::diag(
                                        &format!("argument {}", i + 1),
                                        &param.name,
                                        "a non-negative extent",
                                    ),
                                );
                                ok = false;
                            }
                        }
                    }
                    _ => {
                        let what = if param.constraint.is_some() {
                            "a type"
                        } else {
                            "an integer"
                        };
                        cx.error_at_op(
                            call,
                            ConstraintNotSatisfied::diag(
                                &format!("argument {}", i + 1),
                                &param.name,
                                what,
                            ),
                        );
                        ok = false;
                    }
                }
            }
            if !ok {
                continue;
            }
        } else if params.is_empty() && cx.attr_of(call, "bindings").is_some() {
            cx.error_at_op(call, GenericArgCount::diag(&callee_name, 0, 0));
            continue;
        }

        // unify the callee's signature with the types at the call: binds what was not given and
        // checks what was
        let pairs = sig
            .inputs
            .iter()
            .zip(&given_in)
            .map(|(p, a)| ("argument", p, a))
            .chain(
                sig.outputs
                    .iter()
                    .zip(&given_out)
                    .map(|(p, a)| ("result", p, a)),
            );
        let mut failed = false;
        for (i, (what, pattern, actual)) in pairs.enumerate() {
            if !unify(cx.ctx(), *pattern, *actual, &mut bindings) {
                let expected = cx.type_string(subst(cx.ctx(), *pattern, &bindings));
                let found = cx.type_string(*actual);
                let index = if what == "argument" {
                    i
                } else {
                    i - sig.inputs.len()
                };
                cx.error_at_op(
                    call,
                    CallTypeMismatch::diag(
                        &format!("{what} {}", index + 1),
                        &callee_name,
                        &expected,
                        &found,
                    ),
                );
                failed = true;
            }
        }
        if failed {
            continue;
        }

        // every parameter bound, and each type parameter inside its constraint
        for (i, param) in params.iter().enumerate() {
            match bindings.get(var(i)) {
                None => cx.error_at_op(call, CannotInferType::diag(&param.name, &callee_name)),
                Some(Binding::Type(ty)) => {
                    if let Some(c) = &param.constraint {
                        if !satisfies(cx, c, ty) {
                            let arg = cx.type_string(ty);
                            cx.error_at_op(
                                call,
                                ConstraintNotSatisfied::diag(&arg, &param.name, c),
                            );
                        }
                    }
                }
                Some(_) => {}
            }
        }
    }
}

/// A call of a function the host provides against the C signature the host gave: how many values go in and come out, and what each is (an integer of the same
/// width, a float of the same kind, a pointer, a memref of the same rank).
fn check_extern_call(
    cx: &mut CheckCx,
    call: OpId,
    path: &[dark_lang_common::value_store::IdentifierId],
    sig: &crate::vm::ffi::Signature,
) {
    use crate::vm::ffi::Kind;
    let name = format!("@{}", cx.module().get_ident(path[0]));
    let (given_in, given_out): (Vec<TypeId>, Vec<TypeId>) = {
        let op = cx.module().op(call);
        (
            op.operands.iter().map(|u| cx.module().value(u.value).ty).collect(),
            op.results.iter().map(|(v, _)| cx.module().value(*v).ty).collect(),
        )
    };
    let arity_ok = if sig.variadic {
        given_in.len() >= sig.params.len()
    } else {
        given_in.len() == sig.params.len()
    };
    if !arity_ok {
        cx.error_at_op(
            call,
            CallArityMismatch::diag(&name, &sig.params.len().to_string(), given_in.len()),
        );
        return;
    }
    let results = usize::from(sig.ret != Kind::Void);
    if given_out.len() != results {
        cx.error_at_op(
            call,
            CallTypeMismatch::diag("result count", &name, &results.to_string(), &given_out.len().to_string()),
        );
        return;
    }
    // (a width is the same whatever the sign: C does not say which a program means; a type with no C form is not compared)
    let same = |want: Kind, got: Kind| match (want, got) {
        (Kind::Int { bits: a, .. }, Kind::Int { bits: b, .. }) => a == b,
        (a, b) => a == b,
    };
    let pairs = sig
        .params
        .iter()
        .zip(&given_in)
        .map(|(k, t)| ("argument", *k, *t))
        .chain(sig.ret_kind().zip(given_out.first()).map(|(k, t)| ("result", k, *t)));
    for (i, (what, want, ty)) in pairs.enumerate() {
        let Ok(got) = Kind::of(cx.ctx(), ty) else {
            continue;
        };
        if !same(want, got) {
            let index = if what == "argument" { i } else { 0 };
            let (expected, found) = (want.describe(), cx.type_string(ty));
            cx.error_at_op(
                call,
                CallTypeMismatch::diag(&format!("{what} {}", index + 1), &name, &expected, &found),
            );
            return;
        }
    }
}

#[allow(dead_code)]
fn _unused(_: IdentifierId) {}

/// `%f = func.constant @add : (i32, i32) -> i32`: the function as a value of its type.
fn constant(cx: &mut OpConv) {
    use dark_lang_diagnostics::errors::diganostic_error::OperandTypeMismatch;
    let Some(sym) = cx.find(NodeKind::SymboldRef) else {
        return;
    };
    let value = cx.attr(sym);
    cx.set_attr("value", value);
    let Some(ty) = cx.colon_type() else { return };
    if !matches!(cx.type_of(ty), Some(Type::Func(_))) {
        let (at, found) = (cx.at(), cx.type_string(ty));
        cx.error(
            at,
            OperandTypeMismatch::diag("the type", "func.constant", "a function type", &found),
        );
    }
    cx.results(&[ty]);
}

/// `%r = func.call_indirect %f(%a, %b) : (i32, i32) -> i32`: a call through a function value, whose type is
/// the one written.
fn call_indirect(cx: &mut OpConv) {
    use dark_lang_diagnostics::errors::diganostic_error::OperandTypeMismatch;
    let Some(ty) = cx.colon_type() else { return };
    let Some(Type::Func(sig)) = cx.type_of(ty) else {
        let (at, found) = (cx.at(), cx.type_string(ty));
        cx.error(
            at,
            OperandTypeMismatch::diag(
                "the signature",
                "func.call_indirect",
                "a function type, (A, B) -> R",
                &found,
            ),
        );
        return;
    };
    if let Some(callee) = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ValueUse)
    {
        cx.operand(callee, Some(ty));
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let list = cx.find(NodeKind::OperandList);
    let args = list
        .map(|l| {
            cx.children(l)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if args.len() != sig.inputs.len() {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                "func.call_indirect",
                &format!("{} (one per input type)", sig.inputs.len()),
                args.len(),
            ),
        );
    }
    for (u, t) in args.into_iter().zip(&sig.inputs) {
        cx.operand(u, Some(*t));
    }
    cx.results(&sig.outputs);
}

/// `%c = func.closure @body(%a, %b) : (index) -> i64`: the type after the colon is how the closure is called; the value is a struct (see `closure`).
fn closure(cx: &mut OpConv) {
    use dark_lang_diagnostics::errors::diganostic_error::OperandTypeMismatch;
    if let Some(sym) = cx.find(NodeKind::SymboldRef) {
        let callee = cx.attr(sym);
        cx.set_attr("callee", callee);
    }
    if let Some(list) = cx.find(NodeKind::OperandList) {
        let uses: Vec<NodeId> = cx
            .children(list)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .collect();
        for u in uses {
            cx.operand(u, None);
        }
    }
    let Some(ty) = cx.colon_type() else { return };
    let Some(Type::Func(sig)) = cx.type_of(ty) else {
        let (at, found) = (cx.at(), cx.type_string(ty));
        cx.error(
            at,
            OperandTypeMismatch::diag("the type", "func.closure", "a function type, (A) -> R", &found),
        );
        return;
    };
    let mut names = Vec::new();
    for n in ["fn", "env"] {
        names.push(cx.string_id(n));
    }
    let mut next = 0;
    let result = super::closure::closure_type(
        &mut |t| cx.intern_type(t),
        &mut |_| {
            next += 1;
            names[next - 1]
        },
        &sig,
    );
    cx.results(&[result]);
}

/// `%r = func.call_closure %c(%i) : (index) -> i64`.
fn call_closure(cx: &mut OpConv) {
    use dark_lang_diagnostics::errors::diganostic_error::OperandTypeMismatch;
    let Some(ty) = cx.colon_type() else { return };
    let Some(Type::Func(sig)) = cx.type_of(ty) else {
        let (at, found) = (cx.at(), cx.type_string(ty));
        cx.error(
            at,
            OperandTypeMismatch::diag("the type", "func.call_closure", "a function type, (A) -> R", &found),
        );
        return;
    };
    let mut names = Vec::new();
    for n in ["fn", "env"] {
        names.push(cx.string_id(n));
    }
    let mut next = 0;
    let closure_ty = super::closure::closure_type(
        &mut |t| cx.intern_type(t),
        &mut |_| {
            next += 1;
            names[next - 1]
        },
        &sig,
    );
    if let Some(callee) = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ValueUse)
    {
        cx.operand(callee, Some(closure_ty));
    }
    let args = cx
        .find(NodeKind::OperandList)
        .map(|l| {
            cx.children(l)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if args.len() != sig.inputs.len() {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                "func.call_closure",
                &format!("{} (one per input type)", sig.inputs.len()),
                args.len(),
            ),
        );
    }
    for (u, t) in args.into_iter().zip(&sig.inputs) {
        cx.operand(u, Some(*t));
    }
    cx.results(&sig.outputs);
}
