//! `vector.reduction add, %v : vector<4xf32> into f32`: the lanes folded into one scalar.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, TypeMismatch, UnknownPredicate,
};

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::OpConv,
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        dialects::shaped::op_uses,
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::{DumpItem, Writer},
            module::Module,
            types::Type,
        },
    },
};

pub(super) fn parse(p: &mut Parser) -> CstParserResult {
    // `add` or MLIR's `<add>`
    if p.at(LAngle) {
        p.expect(LAngle);
        p.expect(Identifier);
        p.expect(RAngle);
    } else {
        p.expect(Identifier);
    }
    p.expect(Comma);
    p.value_use();
    let m = p.start();
    if p.expect(Colon) {
        p.ty();
        p.expect_kw("into");
        p.ty();
    }
    m.complete(p, NodeKind::CastTypeSig);
    CstParserResult::Success
}

pub(super) fn convert(cx: &mut OpConv) {
    // the first word (past the `<` of `<add>`)
    let first = cx.tokens().iter().copied().find(|&t| cx.token_text(t).chars().all(|c| c.is_ascii_alphabetic()) && !cx.token_text(t).is_empty());
    if let Some(token) = first {
        let kind = cx.token_text(token);
        if !super::REDUCTIONS.contains(&kind.as_str()) {
            cx.error(
                token,
                UnknownPredicate::diag(&kind, "vector.reduction", &super::REDUCTIONS.join(", ")),
            );
        }
        let attr = cx.str_attr(&kind);
        cx.set_attr("kind", attr);
    }
    let Some(sign) = cx.find(NodeKind::CastTypeSig) else {
        return;
    };
    let nodes = cx.children(sign);
    let [a, b] = nodes.as_slice() else { return };
    let (vector, scalar) = (cx.ty(*a), cx.ty(*b));
    if let Some(&v) = op_uses(cx).first() {
        cx.operand(v, Some(vector));
    }
    match cx.type_of(vector) {
        Some(Type::Vector { elem, .. }) if elem == scalar => {}
        Some(Type::Vector { .. }) => {
            let (at, want) = (cx.at(), cx.type_string(scalar));
            cx.error(
                at,
                TypeMismatch::diag(
                    "the result",
                    "vector.reduction",
                    &want,
                    "the element type of the vector",
                ),
            );
        }
        _ => {
            let (at, found) = (cx.at(), cx.type_string(vector));
            cx.error(
                at,
                OperandTypeMismatch::diag(
                    "the operand",
                    "vector.reduction",
                    "a vector type",
                    &found,
                ),
            );
        }
    }
    cx.results(&[scalar]);
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: DumpItem<'_>,
) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else {
        return None;
    };
    if module.get_string(op.name) != "vector.reduction"
        || op.operands.len() != 1
        || op.results.len() != 1
    {
        return None;
    }
    Some((|| {
        let kind = match ctx.get_attr(op.attrs) {
            Some(AttrValue::Dict(items, _)) => {
                let key = module.attr_key("kind");
                items
                    .iter()
                    .find(|(k, _)| *k == key)
                    .and_then(|(_, v)| match ctx.get_attr(*v) {
                        Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
                        _ => None,
                    })
            }
            _ => None,
        };
        write!(w, "vector.reduction <{}>, ", kind.as_deref().unwrap_or("?"))?;
        w.write_uses(module, &op.operands)?;
        w.write_str(" : ")?;
        w.write_type(ctx, module, module.value(op.operands[0].value).ty)?;
        w.write_str(" into ")?;
        w.write_type(ctx, module, module.value(op.results[0].0).ty)
    })())
}
