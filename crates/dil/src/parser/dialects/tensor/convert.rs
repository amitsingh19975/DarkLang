//! IR for the `tensor` ops.

use dark_lang_diagnostics::errors::diganostic_error::UnexpectedOperandCount;

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    dialects::shaped::{Kind, cast_shaped, check_cast, colon_shaped, indices, op_uses, uses_of},
    ir::types::Type,
};

use super::TensorDialect;

impl IrConverter for TensorDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "tensor.empty" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                let index = cx.intern_type(Type::Index);
                let uses = cx
                    .find(NodeKind::OperandList)
                    .map(|l| uses_of(cx, l))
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
            "tensor.extract" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                if let Some(&t) = op_uses(cx).first() {
                    cx.operand(t, Some(ty));
                }
                indices(cx, name, s.rank());
                attrs(cx);
                cx.results(&[s.elem]);
            }
            "tensor.insert" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                let uses = op_uses(cx);
                if let (Some(&v), Some(&t)) = (uses.first(), uses.get(1)) {
                    cx.operand(v, Some(s.elem));
                    cx.operand(t, Some(ty));
                }
                indices(cx, name, s.rank());
                attrs(cx);
                cx.results(&[ty]);
            }
            "tensor.splat" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                if let Some(&v) = op_uses(cx).first() {
                    cx.operand(v, Some(s.elem));
                }
                cx.results(&[ty]);
            }
            "tensor.from_elements" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                let uses = cx
                    .find(NodeKind::OperandList)
                    .map(|l| uses_of(cx, l))
                    .unwrap_or_default();
                let got = uses.len();
                for u in uses {
                    cx.operand(u, Some(s.elem));
                }
                match s.elements() {
                    Some(n) if n as usize != got => {
                        let at = cx.at();
                        cx.error(at, UnexpectedOperandCount::diag(name, &n.to_string(), got));
                    }
                    None => {
                        let at = cx.at();
                        cx.unsupported(at, "from_elements of a dynamically shaped tensor");
                    }
                    _ => {}
                }
                cx.results(&[ty]);
            }
            "tensor.dim" => {
                let Some((ty, _)) = colon_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                let index = cx.intern_type(Type::Index);
                let uses = op_uses(cx);
                if let (Some(&t), Some(&i)) = (uses.first(), uses.get(1)) {
                    cx.operand(t, Some(ty));
                    cx.operand(i, Some(index));
                }
                cx.results(&[index]);
            }
            "tensor.cast" => {
                let Some((a, b)) = cast_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                if let Some(&t) = op_uses(cx).first() {
                    cx.operand(t, Some(a.0));
                }
                check_cast(cx, name, (a.0, &a.1), (b.0, &b.1));
                cx.results(&[b.0]);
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
