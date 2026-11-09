//! Static memory: `ptr.global` names a block of bytes, `ptr.global_address` is the address of it.
//!
//! ```text
//! ptr.global @table {bytes = 8, constant} = dense<[1.0, 2.0]> : tensor<2xf32>
//! ptr.global @scratch {bytes = 64}
//! %p = ptr.global_address @table
//! ```
//!
//! What a `memref.global` lowers to. The bytes are laid out by the backend; `initial_value` says what they hold.

use std::fmt;

use dark_lang_common::index::Index as _;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue, context::Context, dumper::Writer, module::Module, op::Op, types::Type,
        },
    },
};

pub(super) const GLOBAL: &str = "ptr.global";
pub(super) const ADDRESS: &str = "ptr.global_address";

pub(super) fn parse_global(p: &mut Parser) -> CstParserResult {
    p.symbol_ref();
    p.opt_attr_dict();
    if p.eat(Eq) {
        let init = p.start();
        p.attr_value();
        init.complete(p, NodeKind::ExprList);
    }
    CstParserResult::Success
}

pub(super) fn parse_address(p: &mut Parser) -> CstParserResult {
    p.symbol_ref();
    CstParserResult::Success
}

pub(super) fn convert_global(cx: &mut OpConv<'_, '_>) -> ConvertResult {
    if let Some(sym) = cx.find(NodeKind::SymboldRef) {
        if let Some(name_node) = cx.find_in(sym, NodeKind::Name) {
            let text = cx.name_text(name_node);
            let at = cx.at_node(name_node);
            cx.set_sym_name_at(&text, at);
            let attr = cx.str_attr(&text);
            cx.set_attr("sym_name", attr);
        }
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let init = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ExprList)
        .and_then(|l| cx.children(l).into_iter().next());
    if let Some(init) = init {
        let value = cx.attr(init);
        cx.set_attr("initial_value", value);
    }
    cx.results(&[]);
    ConvertResult::Success
}

pub(super) fn convert_address(cx: &mut OpConv<'_, '_>) -> ConvertResult {
    let ptr = cx.intern_type(Type::Ptr);
    if let Some(sym) = cx.find(NodeKind::SymboldRef) {
        let value = cx.attr(sym);
        cx.set_attr("name", value);
    }
    cx.results(&[ptr]);
    ConvertResult::Success
}

/// The bytes a `ptr.global` holds: `initial_value` laid out (little endian) up to `bytes`, or zeros.
pub(super) fn global_data(
    ctx: &Context,
    module: &Module,
    op: crate::parser::ir::ids::OpId,
) -> Result<crate::parser::ir::mlir::MlirData, String> {
    use crate::parser::ir::attr::DenseData;
    let data = module.op(op);
    let name = module.get_ident(data.sym_name).to_owned();
    let size = match attr(ctx, module, data, "bytes") {
        Some(AttrValue::Int(id, _)) => module
            .get_int(*id)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("`bytes` is not a size")?,
        _ => return Err("a global needs `bytes`".into()),
    };
    let mut bytes = vec![0u8; size];
    match attr(ctx, module, data, "initial_value") {
        None => {}
        Some(AttrValue::Dense {
            data: DenseData::Packed { bits, blob, .. },
            ..
        }) if bits % 8 == 0 => {
            let packed = ctx.get_blob(*blob).ok_or("a dense value with no data")?;
            if packed.len() > size {
                return Err(format!(
                    "{} bytes of initial value for a global of {size}",
                    packed.len()
                ));
            }
            bytes[..packed.len()].copy_from_slice(packed);
        }
        Some(AttrValue::Dense {
            data: DenseData::Splat(v),
            ..
        }) if matches!(&**v, AttrValue::Int(id, _) if module.get_int(*id) == Some(0)) => {}
        Some(_) => return Err(
            "this initial value is not laid out yet (dense data of whole bytes, or a zero splat)"
                .into(),
        ),
    }
    let constant = attr(ctx, module, data, "constant").is_some();
    let align = if size >= 16 {
        16
    } else {
        size.next_power_of_two().max(1)
    };
    Ok(crate::parser::ir::mlir::MlirData {
        name,
        bytes,
        align,
        constant,
    })
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, value) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*value)
        }
        _ => None,
    }
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    match module.get_string(op.name) {
        GLOBAL if op.sym_name.is_valid() => Some((|| {
            w.write_str("ptr.global ")?;
            w.write_symbol_ref(module, &[op.sym_name])?;
            w.write_extra_attrs(ctx, module, op.attrs, &["sym_name", "initial_value"], " ")?;
            if let Some(value) = attr(ctx, module, op, "initial_value") {
                w.write_str(" = ")?;
                w.write_attr_value(ctx, module, value, false)?;
            }
            Ok(())
        })()),
        ADDRESS if op.results.len() == 1 => Some((|| {
            w.write_str("ptr.global_address ")?;
            if let Some(value) = attr(ctx, module, op, "name") {
                w.write_attr_value(ctx, module, value, false)?;
            }
            Ok(())
        })()),
        _ => None,
    }
}
