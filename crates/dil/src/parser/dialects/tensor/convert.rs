//! IR for the `tensor` ops.

use dark_lang_diagnostics::errors::diganostic_error::{OperandTypeMismatch, TypeMismatch, UnexpectedOperandCount};

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    dialects::shaped::{Kind, cast_shaped, check_cast, colon_shaped, indices, op_uses, shaped, slice_lists, uses_of},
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
            "tensor.rank" => {
                let Some((ty, _)) = colon_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                let index = cx.intern_type(Type::Index);
                if let Some(&t) = op_uses(cx).first() {
                    cx.operand(t, Some(ty));
                }
                cx.results(&[index]);
            }
            "tensor.extract_slice" => {
                let Some((a, b)) = cast_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                if let Some(&t) = op_uses(cx).first() {
                    cx.operand(t, Some(a.0));
                }
                slice_lists(cx, name, a.1.rank());
                same_element_and_rank(cx, name, (a.0, &a.1), (b.0, &b.1));
                cx.results(&[b.0]);
            }
            "tensor.insert_slice" => {
                let Some((a, b)) = cast_shaped(cx, name, Kind::Tensor) else {
                    return ConvertResult::Success;
                };
                let uses = op_uses(cx);
                if let (Some(&src), Some(&dst)) = (uses.first(), uses.get(1)) {
                    cx.operand(src, Some(a.0));
                    cx.operand(dst, Some(b.0));
                }
                slice_lists(cx, name, b.1.rank());
                same_element_and_rank(cx, name, (a.0, &a.1), (b.0, &b.1));
                cx.results(&[b.0]);
            }
            "tensor.concat" => concat(cx, name),
            "tensor.collapse_shape" => crate::parser::dialects::memref::convert::regroup(cx, name, true, Kind::Tensor),
            "tensor.expand_shape" => crate::parser::dialects::memref::convert::regroup(cx, name, false, Kind::Tensor),
            "tensor.reshape" => crate::parser::dialects::memref::convert::reshape(cx, name, Kind::Tensor),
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

/// A slice keeps the element and the number of dimensions.
fn same_element_and_rank(cx: &mut OpConv, name: &str, a: (crate::parser::ir::ids::TypeId, &crate::parser::dialects::shaped::Shaped), b: (crate::parser::ir::ids::TypeId, &crate::parser::dialects::shaped::Shaped)) {
    if a.1.elem != b.1.elem || a.1.rank() != b.1.rank() {
        let (at, from, to) = (cx.at(), cx.type_string(a.0), cx.type_string(b.0));
        cx.error(
            at,
            dark_lang_diagnostics::errors::diganostic_error::TypeMismatch::diag(
                "the result",
                name,
                &to,
                &format!("a tensor of the same element and rank as {from}"),
            ),
        );
    }
}

/// `tensor.concat dim(0) %a, %b : (A, B) -> R`: the operands and the result agree but along `dim`, where the
/// result is the sum of the operands.
fn concat(cx: &mut OpConv, name: &str) {
    let Some(sig) = cx.colon_type() else { return };
    let Some(Type::Func(sig)) = cx.type_of(sig) else {
        let (at, found) = (cx.at(), cx.type_string(sig));
        cx.error(at, OperandTypeMismatch::diag("the signature", name, "a function type, (A, B) -> R", &found));
        return;
    };
    let uses = cx.find(NodeKind::OperandList).map(|l| uses_of(cx, l)).unwrap_or_default();
    if uses.len() != sig.inputs.len() {
        let at = cx.at();
        cx.error(at, UnexpectedOperandCount::diag(name, &format!("{} (one per input type)", sig.inputs.len()), uses.len()));
    }
    for (u, ty) in uses.into_iter().zip(&sig.inputs) {
        cx.operand(u, Some(*ty));
    }
    let [out] = sig.outputs.as_slice() else {
        let at = cx.at();
        cx.error(at, UnexpectedOperandCount::diag(name, "1 result", sig.outputs.len()));
        return;
    };
    // the dimension
    let dim_node = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ExprList)
        .and_then(|l| cx.children(l).into_iter().next());
    let dim_value = dim_node.and_then(|n| cx.text_of(n).trim().parse::<usize>().ok());
    if let Some(n) = dim_node {
        let d = cx.attr(n);
        cx.set_attr("dim", d);
    }
    let Some(result) = shaped(cx.ctx(), *out, Kind::Tensor) else {
        let (at, found) = (cx.at(), cx.type_string(*out));
        cx.error(at, OperandTypeMismatch::diag("the result", name, "a tensor type", &found));
        return;
    };
    let inputs: Vec<_> = sig.inputs.iter().filter_map(|t| shaped(cx.ctx(), *t, Kind::Tensor)).collect();
    let fits = dim_value.is_some_and(|d| d < result.rank())
        && inputs.len() == sig.inputs.len()
        && !inputs.is_empty()
        && inputs.iter().all(|s| s.elem == result.elem && s.rank() == result.rank())
        && inputs.iter().all(|s| {
            s.dims.iter().zip(&result.dims).enumerate().all(|(k, (a, b))| Some(k) == dim_value || matches!((a.value(), b.value()), (Some(x), Some(y)) if x == y) || a.value().is_none() || b.value().is_none())
        })
        && match (dim_value, inputs.iter().map(|s| dim_value.and_then(|d| s.dims[d].value())).sum::<Option<u64>>(), dim_value.and_then(|d| result.dims[d].value())) {
            (Some(_), Some(sum), Some(total)) => sum == total,
            _ => true,
        };
    if !fits {
        let (at, found) = (cx.at(), cx.type_string(*out));
        cx.error(at, TypeMismatch::diag("the result", name, &found, "the operands joined along dim, the other dimensions equal"));
    }
    cx.results(&[*out]);
}
