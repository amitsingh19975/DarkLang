//! Checking `cf.assert` and `cf.panic` before anything runs: the message and the labels must be templates that read, the operands must be what the
//! placeholders take (the right number, of types the specs can write), and the parts of the source they name must be in the capture table the op is tagged
//! with.

use dark_lang_diagnostics::errors::diganostic_error::BadFormatString;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::OpId,
        template::{Spec, Template},
        types::Type,
    },
    verify::{DialectVerify, Severity, VerifyCx, report_diag},
};

use super::CfDialect;

impl DialectVerify for CfDialect {
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        for &op in ops {
            let name = cx.module().get_string(cx.module().op(op).name);
            if name == "cf.assert" || name == "cf.panic" {
                check(cx, op, name == "cf.assert");
            }
        }
    }
}

fn strings(cx: &VerifyCx<'_>, op: OpId, key: &str) -> Vec<String> {
    let (module, ctx) = (cx.module(), cx.ctx());
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else {
        return Vec::new();
    };
    let key = module.attr_key(key);
    let Some((_, value)) = items.iter().find(|(k, _)| *k == key) else {
        return Vec::new();
    };
    match ctx.get_attr(*value) {
        Some(AttrValue::Str(s, _)) => vec![module.get_string(*s).to_owned()],
        Some(AttrValue::List(values, _)) => values
            .iter()
            .filter_map(|v| match v {
                AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn fail(cx: &VerifyCx<'_>, op: OpId, why: &str) {
    report_diag(cx, op, Severity::Error, BadFormatString::diag(why));
}

fn check(cx: &VerifyCx<'_>, op: OpId, assert: bool) {
    let module = cx.module();
    let msg = strings(cx, op, "msg").pop().unwrap_or_default();
    let labels = strings(cx, op, "labels");
    let mut templates: Vec<(String, Template)> = Vec::new();
    for (what, text) in
        std::iter::once(("the message".to_owned(), msg)).chain(labels.chunks(2).filter_map(|p| {
            match p {
                [part, text] => Some((format!("the label `{part}`"), text.clone())),
                _ => None,
            }
        }))
    {
        match Template::parse(&text) {
            Ok(template) => templates.push((what, template)),
            Err(error) => fail(cx, op, &format!("{what}: {error}")),
        }
    }

    // the operands: the condition, then the values of each template in order
    let first = usize::from(assert);
    let wanted: usize = templates.iter().map(|(_, t)| t.operand_count()).sum();
    let have = module.op(op).operands.len().saturating_sub(first);
    if have != wanted {
        fail(
            cx,
            op,
            &format!("the placeholders take {wanted} operand(s), the op has {have}"),
        );
        return;
    }
    let mut at = first;
    for (what, template) in &templates {
        for spec in template.value_specs() {
            let operands = &module.op(op).operands[at..at + spec.operands()];
            at += spec.operands();
            if let Some(why) = misfit(cx, spec, operands.iter().map(|u| module.value(u.value).ty)) {
                fail(cx, op, &format!("{what}: {why}"));
            }
        }
    }

    // the parts of the source: in the table the op is tagged with
    let table = module.captures_of(module.op(op).loc);
    let parts: Vec<&str> = table
        .map(|t| {
            t.entries
                .iter()
                .map(|(n, _)| module.get_ident(*n))
                .collect()
        })
        .unwrap_or_default();
    let named = |part: &str| parts.contains(&part);
    let help = |part: &str| match table {
        None => format!(
            "`{part}` is a part of the source, and the op is not tagged with a capture (`~table`)"
        ),
        Some(_) => format!(
            "`{part}` is not a part of its capture table (the parts are {})",
            parts
                .iter()
                .map(|p| format!("`{p}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    for (what, template) in &templates {
        for part in template.captures() {
            if !named(part) {
                fail(cx, op, &format!("{what}: {}", help(part)));
            }
        }
    }
    for pair in labels.chunks(2) {
        if let [part, _] = pair {
            if !named(part) {
                fail(cx, op, &help(part));
            }
        }
    }
}

/// Why `types` (the operands of a placeholder) cannot be written as `spec` says, if they cannot. A struct or a vector is written part by part, so each of its
/// leaves must fit the spec.
fn misfit(
    cx: &VerifyCx<'_>,
    spec: Spec,
    mut types: impl Iterator<Item = crate::parser::ir::ids::TypeId>,
) -> Option<String> {
    let first = types.next()?;
    if spec == Spec::Str {
        let ctx = cx.ctx();
        let kind = |ty: crate::parser::ir::ids::TypeId| ctx.get_type(ty.base()).cloned();
        let length = types.next().and_then(kind);
        let integer = matches!(length, Some(Type::Integer(b)) if b <= 128)
            || matches!(length, Some(Type::Index));
        return if matches!(kind(first), Some(Type::Ptr)) && integer {
            None
        } else {
            Some("`:str` takes a pointer and a length".into())
        };
    }
    leaf_misfit(cx, spec, first, 0)
}

fn leaf_misfit(
    cx: &VerifyCx<'_>,
    spec: Spec,
    ty: crate::parser::ir::ids::TypeId,
    depth: usize,
) -> Option<String> {
    use crate::parser::ir::types::{AggKind, FloatKind, Repr, VecDim};
    let ctx = cx.ctx();
    if depth > 8 {
        return Some("a value that deep is not written".into());
    }
    let integer = |t: &Option<Type>| match t {
        Some(Type::Integer(bits)) => *bits <= 128,
        Some(Type::Index) => true,
        _ => false,
    };
    let kind = ctx.get_type(ty.base()).cloned();
    match &kind {
        Some(Type::Aggregate {
            kind: AggKind::Struct,
            fields,
            repr,
        }) if *repr != Repr::Packed => {
            return fields
                .iter()
                .find_map(|f| leaf_misfit(cx, spec, f.ty, depth + 1));
        }
        Some(Type::Aggregate { .. }) => {
            return Some("a union is written by a front end, as the integer it lowers to".into());
        }
        Some(Type::Vector { elem, dims }) => {
            if !matches!(dims[..], [VecDim::Fixed(_)]) {
                return Some("only a vector of one fixed dimension is written".into());
            }
            return leaf_misfit(cx, spec, *elem, depth + 1);
        }
        _ => {}
    }
    match spec {
        Spec::Default => match kind {
            Some(Type::Float(FloatKind::PpcF128)) => Some("`ppc_fp128` is not written".into()),
            Some(Type::Float(_) | Type::Ptr) => None,
            ref t if integer(t) => None,
            _ => Some("a value is written if it is an integer of up to 128 bits, `index`, `i1`, a float (not `ppc_fp128`), a pointer, or a struct or a vector of those; a front end formats anything else itself".into()),
        },
        Spec::Unsigned if integer(&kind) => None,
        Spec::Unsigned => Some("`:u` takes an integer".into()),
        Spec::Hex if integer(&kind) || matches!(kind, Some(Type::Ptr)) => None,
        Spec::Hex => Some("`:x` takes an integer or a pointer".into()),
        Spec::Binary | Spec::Octal if integer(&kind) => None,
        Spec::Binary | Spec::Octal => Some("`:b` and `:o` take an integer".into()),
        Spec::Exp if matches!(kind, Some(Type::Float(k)) if k != FloatKind::PpcF128) => None,
        Spec::Exp => Some("`:e` takes a float".into()),
        Spec::Str => unreachable!("handled above"),
    }
}
