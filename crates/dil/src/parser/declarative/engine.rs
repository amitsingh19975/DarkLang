//! Parsing, converting and printing an op from its [`OpSpec`].
//!
//! The same format string drives all three, so they cannot disagree.

use ahash::AHashMap as HashMap;
use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{TypeMismatch, UnexpectedOperandCount};

use crate::{
    lexer::Tok,
    parser::{
        convert::dialect::{Item as CstItem, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue, context::Context, dumper::Writer, ids::TypeId, module::Module, op::Op,
            types::Type,
        },
    },
};

use super::{
    format::{Elem, Item, compile},
    shape::{bool_like, element},
    spec::{Arity, OpSpec, OperandSpec, TypeRule},
};

fn operand_spec<'s>(spec: &'s OpSpec, name: &str) -> Option<&'s OperandSpec> {
    spec.operands.iter().find(|o| o.name == name)
}

// MARK: Parsing

/// Builds the CST of the op's syntax after its name.
pub fn parse(p: &mut Parser, spec: &OpSpec) -> CstParserResult {
    let items = compile(spec.format);
    let mut i = 0;
    while i < items.len() {
        // the comma before a list of any number of operands goes with the list: none, no comma
        if matches!(items[i].elem, Elem::Punct(Tok::Comma, _))
            && let Some(Elem::Var(name)) = items.get(i + 1).map(|n| &n.elem)
            && operand_spec(spec, name).is_some_and(|o| o.arity == Arity::Variadic)
            && !p.at(Tok::Comma)
        {
            i += 2;
            continue;
        }
        match &items[i].elem {
            Elem::Var(name) => {
                match operand_spec(spec, name).map(|o| o.arity) {
                    Some(Arity::One) => {
                        p.value_use();
                    }
                    _ => {
                        p.operands();
                    }
                }
                i += 1;
            }
            Elem::AttrDict => {
                p.opt_attr_dict();
                i += 1;
            }
            // `: type(..) [keyword|, type(..)]*` is one `TypeSign`
            Elem::Punct(Tok::Colon, _)
                if matches!(items.get(i + 1).map(|n| &n.elem), Some(Elem::Type(_))) =>
            {
                let m = p.start();
                p.expect(Tok::Colon);
                i += 1;
                loop {
                    p.ty();
                    i += 1;
                    let joins =
                        matches!(
                            items.get(i).map(|n| &n.elem),
                            Some(
                                Elem::Keyword(_)
                                    | Elem::Punct(Tok::Comma | Tok::Arrow, _)
                            )
                        ) && matches!(items.get(i + 1).map(|n| &n.elem), Some(Elem::Type(_)));
                    if !joins {
                        break;
                    }
                    match &items[i].elem {
                        Elem::Keyword(k) => {
                            p.expect_kw(k);
                        }
                        Elem::Punct(kind, _) => {
                            p.expect(*kind);
                        }
                        _ => {}
                    }
                    i += 1;
                }
                m.complete(p, NodeKind::TypeSign);
            }
            Elem::Punct(kind, _) => {
                p.expect(*kind);
                i += 1;
            }
            Elem::Keyword(k) => {
                p.expect_kw(k);
                i += 1;
            }
            Elem::Type(_) => {
                p.ty();
                i += 1;
            }
        }
    }
    CstParserResult::Success
}

// MARK: Converting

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

/// Reads the CST in the order of the format, checks it against the spec and builds the op.
pub fn convert(cx: &mut OpConv, spec: &OpSpec) {
    let items = compile(spec.format);

    // what the parser produced, in source order
    let mut singles: Vec<crate::parser::cst::NodeId> = Vec::new();
    let mut groups: Vec<Vec<crate::parser::cst::NodeId>> = Vec::new();
    let mut type_nodes: Vec<crate::parser::cst::NodeId> = Vec::new();
    for item in cx.items() {
        let CstItem::Node(n) = item else { continue };
        match cx.kind(n) {
            NodeKind::ValueUse => singles.push(n),
            NodeKind::OperandList => groups.push(
                cx.children(n)
                    .into_iter()
                    .filter(|&c| cx.kind(c) == NodeKind::ValueUse)
                    .collect(),
            ),
            NodeKind::TypeSign => type_nodes.extend(
                cx.children(n)
                    .into_iter()
                    .filter(|&c| is_type_node(cx.kind(c))),
            ),
            k if is_type_node(k) => type_nodes.push(n),
            _ => {}
        }
    }

    // the types written, by the name the format gives them
    let mut written: HashMap<String, TypeId> = HashMap::new();
    let mut next_type = type_nodes.into_iter();
    for it in &items {
        if let Elem::Type(name) = &it.elem {
            if let Some(node) = next_type.next() {
                let ty = cx.ty(node);
                written.insert(name.clone(), ty);
            }
        }
    }

    // which values belong to which operand entry
    let (mut singles, mut groups) = (singles.into_iter(), groups.into_iter());
    let mut values: Vec<(&OperandSpec, Vec<crate::parser::cst::NodeId>)> = Vec::new();
    for it in &items {
        let Elem::Var(name) = &it.elem else { continue };
        let Some(o) = operand_spec(spec, name) else {
            continue;
        };
        let nodes = match o.arity {
            Arity::One => singles.next().into_iter().collect(),
            _ => groups.next().unwrap_or_default(),
        };
        values.push((o, nodes));
    }

    let resolve = |name: &str, cx: &OpConv| resolve_type(cx, spec, &written, name, 0);

    // each operand entry has one type; check it against what the entry requires, once
    let mut expected: Vec<Option<TypeId>> = Vec::new();
    for (o, _) in &values {
        let ty = match o.ty {
            TypeRule::Free => written.get(o.name).copied(),
            _ => resolve(o.name, cx),
        };
        if let Some(ty) = ty {
            if !o.constraint.holds(cx, ty) {
                let at = cx.at();
                let shown = cx.type_string(ty);
                let diag = match o.constraint.custom_diag(&shown) {
                    Some(diag) => diag,
                    None => cx.trait_mismatch(
                        spec.name,
                        o.constraint.trait_word(),
                        o.constraint.describe(),
                        ty,
                    ),
                };
                cx.error(at, diag);
            }
        }
        expected.push(ty);
    }

    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }

    // the types that belong to no value are kept in attributes
    for ta in spec.type_attrs {
        let Some(&ty) = written.get(ta.name) else {
            continue;
        };
        if !ta.constraint.holds(cx, ty) {
            let (at, shown) = (cx.at(), cx.type_string(ty));
            let diag = ta.constraint.custom_diag(&shown).unwrap_or_else(|| {
                TypeMismatch::diag("the type", spec.name, &shown, ta.constraint.describe())
            });
            cx.error(at, diag);
        }
        let attr = cx.type_attr(ty);
        cx.set_attr(ta.attr, attr);
    }

    for ((o, nodes), ty) in values.iter().zip(&expected) {
        for &n in nodes {
            cx.operand(n, *ty);
        }
        let want = match o.arity {
            Arity::One => Some(1),
            Arity::Exactly(n) => Some(n),
            Arity::Variadic => None,
        };
        if let Some(want) = want {
            if nodes.len() != want {
                let at = cx.at();
                cx.error(
                    at,
                    UnexpectedOperandCount::diag(spec.name, &want.to_string(), nodes.len()),
                );
            }
        }
    }

    // the results
    let mut tys = Vec::new();
    for r in spec.results {
        match resolve(r.name, cx) {
            Some(t) => {
                // a type the format writes must be one the result accepts
                if r.ty == TypeRule::Free && !r.constraint.holds(cx, t) {
                    let (at, shown) = (cx.at(), cx.type_string(t));
                    let diag = r.constraint.custom_diag(&shown).unwrap_or_else(|| {
                        TypeMismatch::diag("the result", spec.name, &shown, r.constraint.describe())
                    });
                    cx.error(at, diag);
                }
                tys.push(t)
            }
            None => return, // a type was missing: the parser reported it
        }
    }
    cx.results(&tys);
}

/// The type of the operand entry or result `name`.
fn resolve_type(
    cx: &OpConv,
    spec: &OpSpec,
    written: &HashMap<String, TypeId>,
    name: &str,
    depth: usize,
) -> Option<TypeId> {
    if let Some(t) = written.get(name) {
        return Some(*t);
    }
    if depth > 8 {
        return None;
    }
    let rule = operand_spec(spec, name)
        .map(|o| o.ty)
        .or_else(|| spec.results.iter().find(|r| r.name == name).map(|r| r.ty))?;
    let of = |n: &str| resolve_type(cx, spec, written, n, depth + 1);
    Some(match rule {
        TypeRule::Free => return None,
        TypeRule::Same(n) => of(n)?,
        TypeRule::BoolLike(n) => bool_like(cx, of(n)?),
        TypeRule::Element(n) => element(cx, of(n)?),
        TypeRule::Index => cx.intern_type(Type::Index),
        TypeRule::I1 => cx.intern_type(Type::Integer(1)),
        TypeRule::Ptr => cx.intern_type(Type::Ptr),
    })
}

// MARK: Printing

/// Prints the op in its format; `None` if it does not have the shape the spec describes.
pub fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    spec: &OpSpec,
) -> Option<fmt::Result> {
    if op.results.len() != spec.results.len() || !op.regions.is_empty() || !op.successors.is_empty()
    {
        return None;
    }

    // split the operands among the entries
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
        .filter(|o| o.arity == Arity::Variadic)
        .count();
    if variadic > 1 || op.operands.len() < fixed || (variadic == 0 && op.operands.len() != fixed) {
        return None;
    }
    let mut at = 0;
    let mut slices: HashMap<&str, std::ops::Range<usize>> = HashMap::new();
    for o in spec.operands {
        let n = match o.arity {
            Arity::One => 1,
            Arity::Exactly(n) => n,
            Arity::Variadic => op.operands.len() - fixed,
        };
        slices.insert(o.name, at..at + n);
        at += n;
    }

    let type_of_name = |name: &str| -> Option<TypeId> {
        if let Some(r) = slices.get(name) {
            let first = op.operands.get(r.start)?;
            return Some(module.value(first.value).ty);
        }
        if let Some(ta) = spec.type_attrs.iter().find(|t| t.name == name) {
            let key = module.attr_key(ta.attr);
            let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else {
                return None;
            };
            let (_, value) = items.iter().find(|(k, _)| *k == key)?;
            return match ctx.get_attr(*value)? {
                AttrValue::Type(ty, _) => Some(*ty),
                _ => None,
            };
        }
        let i = spec.results.iter().position(|r| r.name == name)?;
        Some(module.value(op.results[i].0).ty)
    };
    // the attributes that are part of the syntax are not shown again in the dictionary
    let hidden: Vec<&str> = spec
        .hidden
        .iter()
        .copied()
        .chain(spec.type_attrs.iter().map(|t| t.attr))
        .collect();

    let items: Vec<Item> = compile(spec.format);
    // every type the format prints must exist
    for it in &items {
        if let Elem::Type(name) = &it.elem {
            type_of_name(name)?;
        }
    }

    Some((|| {
        w.write_str(spec.name)?;
        for (i, it) in items.iter().enumerate() {
            // (no comma before an empty list)
            if matches!(it.elem, Elem::Punct(Tok::Comma, _))
                && let Some(Elem::Var(name)) = items.get(i + 1).map(|n| &n.elem)
                && slices.get(name.as_str()).is_some_and(|r| r.is_empty())
            {
                continue;
            }
            if it.space_before && it.elem != Elem::AttrDict {
                w.write_str(" ")?;
            }
            match &it.elem {
                Elem::Var(name) => {
                    let r = slices.get(name.as_str()).cloned().unwrap_or(0..0);
                    w.write_uses(module, &op.operands[r])?;
                }
                Elem::Type(name) => {
                    if let Some(t) = type_of_name(name) {
                        w.write_type(ctx, module, t)?;
                    }
                }
                Elem::AttrDict => w.write_extra_attrs(ctx, module, op.attrs, &hidden, " ")?,
                Elem::Punct(_, text) => w.write_str(text)?,
                Elem::Keyword(k) => w.write_str(k)?,
            }
        }
        Ok(())
    })())
}

/// [`dump`] for a dialect whose `IrDialect::dump` prints ops from their specs: `None` for anything
/// that is not an operation with one.
pub fn dump_item(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: crate::parser::ir::dumper::DumpItem<'_>,
    find: fn(&str) -> Option<&'static OpSpec>,
) -> Option<fmt::Result> {
    let crate::parser::ir::dumper::DumpItem::Operation(op) = item else {
        return None;
    };
    dump(w, ctx, module, op, find(module.get_string(op.name))?)
}
