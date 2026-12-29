//! IR for `cf.br`, `cf.cond_br` and `cf.switch`.

use dark_lang_diagnostics::errors::diganostic_error::{
    BadFormatString, OperandTypeMismatch, UnexpectedOperandCount,
};

use crate::lexer::Tok;
use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, Item, OpConv},
    cst::node::NodeKind,
    ir::{
        attr::AttrValue,
        loc::TokenSpanIndex,
        template::{Piece, Spec, Template},
        types::Type,
    },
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
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                panic_parts(cx);
                cx.results(&[]);
            }
            "cf.panic" => {
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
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
pub(crate) fn switch(cx: &mut OpConv) {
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

/// The message of `cf.assert` and `cf.panic` (`msg`, a template in its canonical text) and the labels (`labels`: a part of the source and a template, one
/// after the other). The values the templates mention are the operands that follow the condition: the message's, then those of each label.
pub(crate) fn panic_parts(cx: &mut OpConv) {
    let message = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::FormatString);
    let template = match message {
        Some(node) => template_of(cx, node),
        None => cx
            .tokens()
            .iter()
            .find(|&&t| cx.token_text(t).starts_with('"'))
            .map(|&t| Template::new().text(unquote(&cx.token_text(t)))),
    };
    if let Some(template) = template {
        let attr = cx.str_attr(&template.to_text());
        cx.set_attr("msg", attr);
    }
    let mut labels = Vec::new();
    for label in cx.find_all(NodeKind::PanicLabel) {
        let Some(name) = cx.find_in(label, NodeKind::Name) else {
            continue;
        };
        let template = match cx
            .children(label)
            .into_iter()
            .find(|&n| cx.kind(n) == NodeKind::FormatString)
        {
            Some(node) => template_of(cx, node),
            None => cx
                .tokens_of(label)
                .iter()
                .find(|&&t| cx.token_text(t).starts_with('"'))
                .map(|&t| Template::new().text(unquote(&cx.token_text(t)))),
        };
        let Some(template) = template else { continue };
        labels.push(string_value(cx, &cx.text_of(name)));
        labels.push(string_value(cx, &template.to_text()));
    }
    if !labels.is_empty() {
        let list = cx.intern_attr(AttrValue::List(labels, TokenSpanIndex::INVALID));
        cx.set_attr("labels", list);
    }
}

/// The template a `FormatString` node is, and its values as operands of the op (in the order they are written).
fn template_of(cx: &mut OpConv, node: crate::parser::cst::NodeId) -> Option<Template> {
    let mut template = Template::new();
    for item in cx.items_of(node) {
        match item {
            Item::Token(t) => {
                if cx.token_kind(t) == Tok::FormatText {
                    template.push_text(&cx.token_text(t));
                }
            }
            Item::Node(placeholder) if cx.kind(placeholder) == NodeKind::FormatPlaceholder => {
                let values = cx
                    .children(placeholder)
                    .into_iter()
                    .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
                    .collect::<Vec<_>>();
                let part = cx
                    .find_in(placeholder, NodeKind::Name)
                    .map(|n| cx.text_of(n));
                let spec = cx
                    .find_in(placeholder, NodeKind::FormatSpec)
                    .map(|n| cx.text_of(n));
                let at = cx.at();
                let bad = |cx: &mut OpConv, why: &str| cx.error(at, BadFormatString::diag(why));
                match (values.len(), part, spec.as_deref()) {
                    (1, None, None) => template.pieces.push(Piece::Value(Spec::Default)),
                    (1, None, Some("u")) => template.pieces.push(Piece::Value(Spec::Unsigned)),
                    (1, None, Some("x")) => template.pieces.push(Piece::Value(Spec::Hex)),
                    (1, None, Some("b")) => template.pieces.push(Piece::Value(Spec::Binary)),
                    (1, None, Some("o")) => template.pieces.push(Piece::Value(Spec::Octal)),
                    (1, None, Some("e")) => template.pieces.push(Piece::Value(Spec::Exp)),
                    (2, None, Some("str")) => template.pieces.push(Piece::Value(Spec::Str)),
                    (0, Some(name), Some("src")) => template.pieces.push(Piece::Capture(name)),
                    (1, None, Some(other)) => bad(
                        cx,
                        &format!(
                            "`{other}` is not a spec of a value (the specs are `u`, `x`, `b`, `o`, `e`; a string is `(%ptr, %len):str`)"
                        ),
                    ),
                    (2, None, _) => bad(cx, "a pair of values is a string: write `:str` after it"),
                    (0, Some(_), _) => bad(
                        cx,
                        "a name in a placeholder is a part of the source: write `name:src`",
                    ),
                    _ => bad(
                        cx,
                        "a placeholder holds a value, a pair, or a name with `:src`",
                    ),
                }
                for value in values {
                    cx.operand(value, None);
                }
            }
            Item::Node(_) => {}
        }
    }
    Some(template)
}

fn unquote(text: &str) -> &str {
    text.strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .unwrap_or(text)
}

fn string_value(cx: &OpConv, text: &str) -> AttrValue {
    AttrValue::Str(cx.string_id(text), TokenSpanIndex::INVALID)
}
