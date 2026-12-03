//! CST-to-IR conversion for the `dyn` dialect.

use dark_lang_diagnostics::errors::diganostic_error::UnexpectedOperandCount;

use crate::{
    lexer::Tok::*,
    parser::{
        convert::dialect::{ConvertResult, IrConverter, Item, OpConv},
        cst::node::NodeKind,
        dialects::shaped::{op_uses, uses_of},
        ir::{
            attr::AttrValue,
            ids::TypeId,
            loc::TokenSpanIndex,
            types::{Type, TypeSig},
        },
    },
};

use super::DynDialect;

fn unquote_string(raw: &str) -> String {
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_trait_and_slot(cx: &mut OpConv) {
    let mut trait_name = None;
    let mut slot_val = None;
    for item in cx.items() {
        if let Item::Token(t) = item {
            match cx.token_kind(t) {
                StringLiteral if trait_name.is_none() => {
                    trait_name = Some(unquote_string(&cx.token_text(t)));
                }
                IntLiteral if slot_val.is_none() => {
                    slot_val = cx.token_text(t).replace('_', "").parse::<i128>().ok();
                }
                _ => {}
            }
        }
    }
    if let Some(tr) = trait_name {
        let attr = cx.str_attr(&tr);
        cx.set_attr("trait", attr);
    }
    if let Some(slot) = slot_val {
        let id = cx.int_id(slot);
        let attr = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        cx.set_attr("slot", attr);
    }
}

fn func_sig(cx: &OpConv, ty: TypeId) -> Option<TypeSig> {
    match cx.type_of(ty) {
        Some(Type::Func(sig)) => Some(sig),
        _ => None,
    }
}

impl IrConverter for DynDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "dyn.slot_word" => {
                parse_trait_and_slot(cx);
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                let ptr_ty = cx.intern_type(Type::Ptr);
                let uses = op_uses(cx);
                if let Some(&vt) = uses.first() {
                    cx.operand(vt, Some(ptr_ty));
                }
                let res_ty = cx.colon_type().unwrap_or_else(|| cx.intern_type(Type::Index));
                cx.results(&[res_ty]);
            }
            "dyn.call" => {
                parse_trait_and_slot(cx);
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                let ptr_ty = cx.intern_type(Type::Ptr);
                let direct = op_uses(cx);
                if let Some(&data) = direct.first() {
                    cx.operand(data, Some(ptr_ty));
                }
                if let Some(&vt) = direct.get(1) {
                    cx.operand(vt, Some(ptr_ty));
                }
                let sig = cx
                    .find(NodeKind::TypeSign)
                    .and_then(|s| cx.children(s).first().copied())
                    .map(|t| cx.ty(t))
                    .and_then(|t| func_sig(cx, t));
                let extra_uses = cx
                    .find(NodeKind::OperandList)
                    .map(|l| uses_of(cx, l))
                    .unwrap_or_default();
                let Some(sig) = sig else {
                    let at = cx.at();
                    cx.unsupported(at, "dyn.call without a function type signature");
                    for u in extra_uses {
                        cx.operand(u, None);
                    }
                    cx.results(&[]);
                    return ConvertResult::Success;
                };
                if extra_uses.len() != sig.inputs.len() {
                    let at = cx.at();
                    cx.error(
                        at,
                        UnexpectedOperandCount::diag(
                            "dyn.call",
                            &sig.inputs.len().to_string(),
                            extra_uses.len(),
                        ),
                    );
                }
                for (i, u) in extra_uses.into_iter().enumerate() {
                    cx.operand(u, sig.inputs.get(i).copied());
                }
                cx.results(&sig.outputs);
            }
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}
