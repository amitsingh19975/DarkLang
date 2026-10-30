//! IR for the `memref` ops.

use dark_lang_diagnostics::errors::diganostic_error::UnexpectedOperandCount;

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    ir::types::Type,
};

use super::MemrefDialect;
use crate::parser::dialects::shaped::{
    Kind, cast_shaped, check_cast, colon_shaped, indices, op_uses,
};

impl IrConverter for MemrefDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if let Some(spec) = super::specs::find(name) {
            crate::parser::declarative::convert(cx, spec);
            return ConvertResult::Success;
        }
        match name {
            "memref.alloc" | "memref.alloca" => alloc(cx, name),
            "memref.dealloc" => {
                let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(ty));
                }
            }
            "memref.load" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(ty));
                }
                indices(cx, name, s.rank());
                attrs(cx);
                cx.results(&[s.elem]);
            }
            "memref.store" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                let uses = op_uses(cx);
                if let (Some(&v), Some(&m)) = (uses.first(), uses.get(1)) {
                    cx.operand(v, Some(s.elem));
                    cx.operand(m, Some(ty));
                }
                indices(cx, name, s.rank());
                attrs(cx);
            }
            "memref.dim" => {
                let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                let index = cx.intern_type(Type::Index);
                let uses = op_uses(cx);
                if let (Some(&m), Some(&i)) = (uses.first(), uses.get(1)) {
                    cx.operand(m, Some(ty));
                    cx.operand(i, Some(index));
                }
                cx.results(&[index]);
            }
            "memref.cast" => {
                let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(a.0));
                }
                check_cast(cx, name, (a.0, &a.1), (b.0, &b.1));
                cx.results(&[b.0]);
            }
            "memref.copy" => {
                let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                let uses = op_uses(cx);
                if let (Some(&src), Some(&dst)) = (uses.first(), uses.get(1)) {
                    cx.operand(src, Some(a.0));
                    cx.operand(dst, Some(b.0));
                }
                if a.1.elem != b.1.elem || a.1.rank() != b.1.rank() {
                    check_cast(cx, name, (a.0, &a.1), (b.0, &b.1));
                }
            }
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}

fn attrs(cx: &mut OpConv) {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
}

/// `%m = memref.alloc(%n) : memref<?x4xf32>`: one size per `?`.
fn alloc(cx: &mut OpConv, name: &str) {
    let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
        return;
    };
    let index = cx.intern_type(Type::Index);
    let list = cx.find(NodeKind::OperandList);
    let uses = list
        .map(|l| crate::parser::dialects::shaped::uses_of(cx, l))
        .unwrap_or_default();
    let got = uses.len();
    for u in uses {
        cx.operand(u, Some(index));
    }
    if got != s.dynamic() {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                name,
                &format!("{} (one per `?` dimension)", s.dynamic()),
                got,
            ),
        );
    }
    attrs(cx);
    cx.results(&[ty]);
}
