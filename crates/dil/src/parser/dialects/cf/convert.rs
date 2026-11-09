//! IR for `cf.br`, `cf.cond_br` and `cf.switch`.

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, UnexpectedOperandCount,
};

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, Item, OpConv},
    cst::node::NodeKind,
    ir::{attr::AttrValue, loc::TokenSpanIndex, types::Type},
};

use super::CfDialect;

impl IrConverter for CfDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "cf.br" => {
                for s in cx.find_all(NodeKind::Successor) {
                    cx.successor(s);
                }
            }
            "cf.cond_br" => {
                let i1 = cx.intern_type(Type::Integer(1));
                if let Some(cond) = cx.find(NodeKind::ValueUse) {
                    cx.operand(cond, Some(i1));
                }
                let successors = cx.find_all(NodeKind::Successor);
                if successors.len() != 2 {
                    let at = cx.at();
                    cx.error(
                        at,
                        UnexpectedOperandCount::diag(
                            "cf.cond_br successors",
                            "2",
                            successors.len(),
                        ),
                    );
                }
                for s in successors {
                    cx.successor(s);
                }
            }
            "cf.switch" => switch(cx),
            "cf.assert" => {
                let i1 = cx.intern_type(Type::Integer(1));
                if let Some(cond) = cx.find(NodeKind::ValueUse) {
                    cx.operand(cond, Some(i1));
                }
                panic_parts(cx);
                cx.results(&[]);
            }
            "cf.panic" => {
                panic_parts(cx);
                cx.results(&[]);
            }
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}

/// `cf.switch %flag : i32, [default: ^d, 1: ^a, 2: ^b]`: the default successor first, then one
/// per case; the case values are the `case_values` attribute.
fn switch(cx: &mut OpConv) {
    let flag_ty = cx
        .nodes()
        .into_iter()
        .find(|&n| {
            matches!(
                cx.kind(n),
                NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef
            )
        })
        .map(|n| cx.ty(n));
    if let Some(ty) = flag_ty {
        if !matches!(cx.type_of(ty), Some(Type::Integer(_)) | Some(Type::Index)) {
            let (at, found) = (cx.at(), cx.type_string(ty));
            cx.error(
                at,
                OperandTypeMismatch::diag("the operand", "cf.switch", "an integer type", &found),
            );
        }
    }
    if let Some(flag) = cx.find(NodeKind::ValueUse) {
        cx.operand(flag, flag_ty);
    }

    // the cases, in the order written
    let mut default = None;
    let mut cases = Vec::new();
    for case in cx.find_all(NodeKind::SwitchCase) {
        let successor = cx
            .children(case)
            .into_iter()
            .find(|&n| cx.kind(n) == NodeKind::Successor);
        let label = cx.items_of(case).into_iter().find_map(|i| match i {
            Item::Node(n) if cx.kind(n) == NodeKind::AttrValue => Some(Some(n)),
            Item::Token(_) => None,
            _ => None,
        });
        let Some(successor) = successor else { continue };
        match label {
            Some(Some(value)) => cases.push((cx.attr(value), successor)),
            _ => {
                if default.replace(successor).is_some() {
                    let at = cx.loc_of(successor);
                    cx.unsupported(at, "two default cases");
                }
            }
        }
    }

    let Some(default) = default else {
        let at = cx.at();
        cx.unsupported(at, "a switch without a default case");
        return;
    };
    cx.successor(default);
    let mut values = Vec::new();
    for (value, successor) in cases {
        if let Some(v) = cx.ctx().get_attr(value).cloned() {
            values.push(match (v, flag_ty) {
                (v @ AttrValue::Int(..), Some(ty)) => {
                    let id = cx.intern_attr(v);
                    let at = cx.at();
                    cx.check_literal_range(id, ty, at);
                    AttrValue::Typed {
                        value: id,
                        ty,
                        span: TokenSpanIndex::INVALID,
                    }
                }
                (other, _) => other,
            });
        }
        cx.successor(successor);
    }
    let list = cx.intern_attr(AttrValue::List(values, TokenSpanIndex::INVALID));
    cx.set_attr("case_values", list);
}

/// The message of `cf.assert` and `cf.panic` (`msg`), the names its `with (…)` gives to the operands that follow the condition (`with`, in order), and the
/// labels (`labels`: a name and a text, one after the other).
fn panic_parts(cx: &mut OpConv) {
    if let Some(&token) = cx.tokens().iter().find(|&&t| cx.token_text(t).starts_with('"')) {
        let text = cx.token_text(token);
        let attr = cx.str_attr(unquote(&text));
        cx.set_attr("msg", attr);
    }
    let mut names = Vec::new();
    for binding in cx.find_all(NodeKind::PanicBinding) {
        let (name, value) = (cx.find_in(binding, NodeKind::Name), cx.find_in(binding, NodeKind::ValueUse));
        if let Some(value) = value {
            cx.operand(value, None);
        }
        if let Some(name) = name {
            names.push(string_value(cx, &cx.text_of(name)));
        }
    }
    if !names.is_empty() {
        let list = cx.intern_attr(AttrValue::List(names, TokenSpanIndex::INVALID));
        cx.set_attr("with", list);
    }
    let mut labels = Vec::new();
    for label in cx.find_all(NodeKind::PanicLabel) {
        let Some(name) = cx.find_in(label, NodeKind::Name) else { continue };
        let Some(&text) = cx.tokens_of(label).iter().find(|&&t| cx.token_text(t).starts_with('"')) else { continue };
        labels.push(string_value(cx, &cx.text_of(name)));
        labels.push(string_value(cx, unquote(&cx.token_text(text))));
    }
    if !labels.is_empty() {
        let list = cx.intern_attr(AttrValue::List(labels, TokenSpanIndex::INVALID));
        cx.set_attr("labels", list);
    }
}

fn unquote(text: &str) -> &str {
    text.strip_prefix('"').and_then(|t| t.strip_suffix('"')).unwrap_or(text)
}

fn string_value(cx: &OpConv, text: &str) -> AttrValue {
    AttrValue::Str(cx.string_id(text), TokenSpanIndex::INVALID)
}
