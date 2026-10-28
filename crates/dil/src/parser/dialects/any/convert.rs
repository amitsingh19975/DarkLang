//! IR for the `any` ops.

use dark_lang_diagnostics::errors::diganostic_error::{NotBoxable, OperandTypeMismatch, TypeMismatch, UnexpectedOperandCount};

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    ir::{ids::TypeId, types::Type},
};

use super::AnyDialect;

impl IrConverter for AnyDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if !matches!(name, "any.make" | "any.is" | "any.extract") {
            return ConvertResult::Skip;
        }
        let Some(sign) = cx.find(NodeKind::CastTypeSig) else { return ConvertResult::Success };
        let tys: Vec<TypeId> = cx.children(sign).into_iter().map(|n| cx.ty(n)).collect();
        let [src, dst] = tys.as_slice() else { return ConvertResult::Success };
        let (src, dst) = (*src, *dst);
        let list = cx.find(NodeKind::OperandList);
        if let Some(dict) = cx.find(NodeKind::AttrDict) {
            cx.attrs_from(dict);
        }
        if let Some(list) = list {
            cx.operands(list, Some(src));
        }
        let got = list.map_or(0, |l| cx.children(l).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).count());
        if got != 1 {
            let at = cx.at();
            cx.error(at, UnexpectedOperandCount::diag(name, "1", got));
        }

        let is_any = |cx: &OpConv, ty| matches!(cx.type_of(ty), Some(Type::Any));
        match name {
            // `any.make` takes a value of any sized type and gives an `any`
            "any.make" => {
                if !is_any(cx, dst) {
                    let (at, found) = (cx.at(), cx.type_string(dst));
                    cx.error(at, TypeMismatch::diag("the result", name, &found, "any"));
                }
                if !boxable(cx, src) {
                    let (at, shown) = (cx.at(), cx.type_string(src));
                    cx.error(at, NotBoxable::diag(&shown));
                }
                cx.results(&[dst]);
            }
            // the others take an `any`, and name the type they look for
            _ => {
                if !is_any(cx, src) {
                    let (at, found) = (cx.at(), cx.type_string(src));
                    cx.error(at, OperandTypeMismatch::diag("the operand", name, "any", &found));
                }
                if !boxable(cx, dst) {
                    let (at, shown) = (cx.at(), cx.type_string(dst));
                    cx.error(at, NotBoxable::diag(&shown));
                }
                if name == "any.is" {
                    // the type asked about is an attribute; the result is an i1
                    let ty = cx.type_attr(dst);
                    cx.set_attr("type", ty);
                    let i1 = cx.intern_type(Type::Integer(1));
                    cx.results(&[i1]);
                } else {
                    cx.results(&[dst]);
                }
            }
        }
        ConvertResult::Success
    }
}

/// A type an `any` can hold: anything with a size, so not another `any`, a function, or a type that
/// is not resolved.
fn boxable(cx: &OpConv, ty: TypeId) -> bool {
    !matches!(cx.type_of(ty), Some(Type::Any | Type::Func(_) | Type::Pending | Type::Poison))
}
