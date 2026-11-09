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
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else { return Vec::new() };
    let key = module.attr_key(key);
    let Some((_, value)) = items.iter().find(|(k, _)| *k == key) else { return Vec::new() };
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
    for (what, text) in std::iter::once(("the message".to_owned(), msg)).chain(labels.chunks(2).filter_map(|p| match p {
        [part, text] => Some((format!("the label `{part}`"), text.clone())),
        _ => None,
    })) {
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
        fail(cx, op, &format!("the placeholders take {wanted} operand(s), the op has {have}"));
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
    let parts: Vec<&str> = table.map(|t| t.entries.iter().map(|(n, _)| module.get_ident(*n)).collect()).unwrap_or_default();
    let named = |part: &str| parts.contains(&part);
    let help = |part: &str| match table {
        None => format!("`{part}` is a part of the source, and the op is not tagged with a capture (`~table`)"),
        Some(_) => format!("`{part}` is not a part of its capture table (the parts are {})", parts.iter().map(|p| format!("`{p}`")).collect::<Vec<_>>().join(", ")),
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

/// Why `types` (the operands of a placeholder) cannot be written as `spec` says, if they cannot.
fn misfit(cx: &VerifyCx<'_>, spec: Spec, mut types: impl Iterator<Item = crate::parser::ir::ids::TypeId>) -> Option<String> {
    let ctx = cx.ctx();
    let kind = |ty: crate::parser::ir::ids::TypeId| ctx.get_type(ty.base()).cloned();
    let integer = |t: &Option<Type>| match t {
        Some(Type::Integer(bits) | Type::Signed(bits) | Type::Unsigned(bits)) => *bits <= 128,
        Some(Type::Index) => true,
        _ => false,
    };
    let first = kind(types.next()?);
    match spec {
        Spec::Default => match first {
            Some(Type::Float(crate::parser::ir::types::FloatKind::F32 | crate::parser::ir::types::FloatKind::F64) | Type::Ptr) => None,
            ref t if integer(t) => None,
            _ => Some("a value is written if it is an integer of up to 128 bits, `index`, `i1`, `f32`, `f64` or a pointer; a front end formats anything else itself".into()),
        },
        Spec::Unsigned if integer(&first) => None,
        Spec::Unsigned => Some("`:u` takes an integer".into()),
        Spec::Hex if integer(&first) || matches!(first, Some(Type::Ptr)) => None,
        Spec::Hex => Some("`:x` takes an integer or a pointer".into()),
        Spec::Binary | Spec::Octal if integer(&first) => None,
        Spec::Binary | Spec::Octal => Some("`:b` and `:o` take an integer".into()),
        Spec::Exp if matches!(first, Some(Type::Float(crate::parser::ir::types::FloatKind::F32 | crate::parser::ir::types::FloatKind::F64))) => None,
        Spec::Exp => Some("`:e` takes an `f32` or an `f64`".into()),
        Spec::Str => {
            let second = types.next().and_then(kind);
            if matches!(first, Some(Type::Ptr)) && integer(&second) { None } else { Some("`:str` takes a pointer and a length".into()) }
        }
    }
}
