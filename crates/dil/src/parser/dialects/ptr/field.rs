//! `%q = ptr.field %p, b : struct<a: i32, b: f64>`: the address of a field of the struct (or union)
//! that `%p` points at. The type after the colon is the aggregate; the field is one of its names.
//! Lowering moves the address on by the byte offset the layout gives the field (`ir::layout`).

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::UnknownField;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        dialects::shaped::op_uses,
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::Writer,
            module::Module,
            op::Op,
            types::Type,
        },
    },
};

pub(super) const NAME: &str = "ptr.field";

pub(super) fn parse(p: &mut Parser) -> CstParserResult {
    p.value_use();
    p.expect(Comma);
    let n = p.start();
    if !p.eat(IntLiteral) {
        p.expect(Identifier);
    }
    n.complete(p, NodeKind::Name);
    p.opt_attr_dict();
    p.colon_type();
    CstParserResult::Success
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>) -> ConvertResult {
    let ptr = cx.intern_type(Type::Ptr);
    if let Some(&p) = op_uses(cx).first() {
        cx.operand(p, Some(ptr));
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if let Some(ty) = cx.colon_type() {
        let attr = cx.type_attr(ty);
        cx.set_attr("type", attr);
        if let Some(node) = cx.find_all(NodeKind::Name).last().copied() {
            let text = cx.name_text(node);
            let id = cx.string_id(&text);
            let known = matches!(cx.type_of(ty), Some(Type::Aggregate { fields, .. }) if fields.iter().any(|f| f.name == id));
            if !known {
                let (at, agg) = (cx.at(), cx.type_string(ty));
                cx.error(at, UnknownField::diag(&text, &agg));
            }
            let field = cx.str_attr(&text);
            cx.set_attr("field", field);
        }
    }
    cx.results(&[ptr]);
    ConvertResult::Success
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*v)
        }
        _ => None,
    }
}

pub(super) fn dump(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    if module.get_string(op.name) != NAME || op.operands.len() != 1 || op.results.len() != 1 {
        return None;
    }
    let AttrValue::Type(ty, _) = attr(ctx, module, op, "type")? else { return None };
    let AttrValue::Str(field, _) = attr(ctx, module, op, "field")? else { return None };
    Some((|| {
        w.write_str("ptr.field ")?;
        w.write_uses(module, &op.operands)?;
        w.write_str(", ")?;
        w.write_name(module.get_string(*field))?;
        w.write_extra_attrs(ctx, module, op.attrs, &["type", "field"], " ")?;
        w.write_str(" : ")?;
        w.write_type(ctx, module, *ty)
    })())
}
