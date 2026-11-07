//! IR for the `arith` ops.

use dark_lang_diagnostics::errors::diganostic_error::{
    CannotInferType, OperandTypeMismatch, TypeMismatch, UnexpectedOperandCount, UnknownPredicate,
};
use smallvec::SmallVec;

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    ir::{
        attr::AttrValue,
        ids::{AttrId, TypeId},
        types::Type,
    },
};

use crate::parser::declarative::Declarative;

use super::{
    ArithDialect,
    ops::{Cast, FLOAT_PREDICATES, INT_PREDICATES, OpClass, classify},
};

use crate::parser::declarative::shape::{
    bool_like, element, is_float_like, is_i1_like, is_int_like,
};

/// Bit width of an integer or float element, if it has one.
fn width(cx: &OpConv, ty: TypeId) -> Option<u32> {
    use crate::parser::ir::types::FloatKind::*;
    match cx.type_of(element(cx, ty))? {
        Type::Integer(bits) | Type::Signed(bits) | Type::Unsigned(bits) => Some(bits),
        Type::Index => Some(64),
        Type::Float(kind) => Some(match kind {
            F16 | BF16 => 16,
            F32 => 32,
            F64 => 64,
            F80 => 80,
            F128 | PpcF128 => 128,
        }),
        _ => None,
    }
}

impl IrConverter for ArithDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if let Some(spec) = self.spec(name) {
            crate::parser::declarative::convert(cx, spec);
            return ConvertResult::Success;
        }
        let Some(class) = classify(name) else {
            return ConvertResult::Skip;
        };
        match class {
            OpClass::Constant => constant(cx, name),
            // described declaratively (see specs.rs)
            OpClass::IntBinary | OpClass::FloatBinary | OpClass::FloatUnary => {}
            OpClass::CmpI => compare(
                cx,
                name,
                INT_PREDICATES,
                |cx, ty| is_int_like(cx, ty),
                "an integer type",
            ),
            OpClass::CmpF => compare(
                cx,
                name,
                FLOAT_PREDICATES,
                |cx, ty| is_float_like(cx, ty),
                "a float type",
            ),
            OpClass::Select => select(cx, name),
            OpClass::Cast(kind) => cast(cx, name, kind),
        }
        ConvertResult::Success
    }
}

/// Reports a wrong number of operands; false if it is wrong.
fn arity(
    cx: &mut OpConv,
    name: &str,
    list: Option<crate::parser::cst::NodeId>,
    expected: usize,
) -> bool {
    let got = list.map_or(0, |l| {
        cx.children(l)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .count()
    });
    if got != expected {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(name, &expected.to_string(), got),
        );
        return false;
    }
    true
}

fn wrong_type(cx: &mut OpConv, name: &str, ty: TypeId, expected: &str) {
    let at = cx.at();
    let word = match expected {
        "an integer type" => Some("integer"),
        "a float type" => Some("float"),
        _ => None,
    };
    let diag = cx.trait_mismatch(name, word, expected, ty);
    cx.error(at, diag);
}

/// `%c = arith.constant 42 : i32`
fn constant(cx: &mut OpConv, name: &str) {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let Some(node) = cx.find(NodeKind::AttrValue) else {
        return;
    };
    let at = cx.at();
    let value = cx.attr(node);
    let ty = match cx.ctx().get_attr(value).cloned() {
        Some(AttrValue::Typed {
            value: inner, ty, ..
        }) => {
            let ok = match cx.ctx().get_attr(inner) {
                Some(AttrValue::Int(..)) => is_int_like(cx, ty),
                Some(AttrValue::Real(..)) => is_float_like(cx, ty),
                Some(AttrValue::Bool(..)) => is_i1_like(cx, ty),
                _ => false,
            };
            if !ok {
                let found = cx.type_string(ty);
                cx.error(
                    at,
                    OperandTypeMismatch::diag(
                        "the operand",
                        name,
                        "a type the literal fits",
                        &found,
                    ),
                );
            } else {
                cx.check_literal_range(inner, ty, at);
            }
            ty
        }
        Some(AttrValue::Dense { ty, .. }) | Some(AttrValue::DenseResource { ty, .. }) => ty,
        Some(AttrValue::Bool(..)) => cx.intern_type(Type::Integer(1)),
        Some(AttrValue::Int(..)) | Some(AttrValue::Real(..)) => {
            cx.error(at, CannotInferType::diag("the constant", name));
            return;
        }
        _ => {
            let at = cx.loc_of(node);
            cx.unsupported(at, "this kind of constant");
            return;
        }
    };
    cx.set_attr("value", value);
    cx.results(&[ty]);
}

/// `%r = arith.cmpi slt, %a, %b : i32`
fn compare(
    cx: &mut OpConv,
    name: &str,
    predicates: &[&str],
    fits: impl Fn(&OpConv, TypeId) -> bool,
    wanted: &str,
) {
    let Some(ty) = cx.colon_type() else { return };
    if let Some(&token) = cx.tokens().first() {
        let pred = cx.token_text(token);
        if !predicates.contains(&pred.as_str()) {
            cx.error(
                token,
                UnknownPredicate::diag(&pred, name, &predicates.join(", ")),
            );
        }
        let attr = cx.str_attr(&pred);
        cx.set_attr("predicate", attr);
    }
    let list = cx.find(NodeKind::OperandList);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if !fits(cx, ty) {
        wrong_type(cx, name, ty, wanted);
    }
    if let Some(list) = list {
        cx.operands(list, Some(ty));
    }
    arity(cx, name, list, 2);
    let result = bool_like(cx, ty);
    cx.results(&[result]);
}

/// `%r = arith.select %c, %a, %b : i32`
fn select(cx: &mut OpConv, name: &str) {
    let Some(ty) = cx.colon_type() else { return };
    let list = cx.find(NodeKind::OperandList);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if let Some(list) = list {
        let uses: Vec<_> = cx
            .children(list)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .collect();
        for (i, u) in uses.into_iter().enumerate() {
            if i == 0 {
                // the condition: `i1`, or an `i1` of the same shape
                let cond = cx.operand(u, None);
                let cond_ty = cx.value_ty(cond);
                if cond_ty != TypeId::PENDING && !is_i1_like(cx, cond_ty) {
                    let (at, found) = (cx.loc_of(u), cx.type_string(cond_ty));
                    cx.error(
                        at,
                        OperandTypeMismatch::diag("the operand", name, "i1", &found),
                    );
                }
            } else {
                cx.operand(u, Some(ty));
            }
        }
    }
    arity(cx, name, list, 3);
    cx.results(&[ty]);
}

/// `%r = arith.extsi %a : i32 to i64`
fn cast(cx: &mut OpConv, name: &str, kind: Cast) {
    let Some(sign) = cx.find(NodeKind::CastTypeSig) else {
        return;
    };
    let tys: SmallVec<[TypeId; 2]> = cx.children(sign).into_iter().map(|n| cx.ty(n)).collect();
    let [src, dst] = tys.as_slice() else {
        return;
    };
    let (src, dst) = (*src, *dst);
    let list = cx.find(NodeKind::OperandList);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if let Some(list) = list {
        cx.operands(list, Some(src));
    }
    arity(cx, name, list, 1);

    let (s, d) = (width(cx, src), width(cx, dst));
    let ok = match kind {
        Cast::ExtInt => is_int_like(cx, src) && is_int_like(cx, dst) && s < d,
        Cast::TruncInt => is_int_like(cx, src) && is_int_like(cx, dst) && s > d,
        Cast::ExtFloat => is_float_like(cx, src) && is_float_like(cx, dst) && s < d,
        Cast::TruncFloat => is_float_like(cx, src) && is_float_like(cx, dst) && s > d,
        Cast::IntToFloat => is_int_like(cx, src) && is_float_like(cx, dst),
        Cast::FloatToInt => is_float_like(cx, src) && is_int_like(cx, dst),
        Cast::IndexCast => {
            let index = |t| matches!(cx.type_of(element(cx, t)), Some(Type::Index));
            (index(src) && is_int_like(cx, dst) && !index(dst))
                || (index(dst) && is_int_like(cx, src) && !index(src))
        }
        Cast::Bitcast => s.is_some() && s == d,
    };
    if !ok {
        let at = cx.at();
        let (found, expected) = (cx.type_string(dst), cx.type_string(src));
        cx.error(
            at,
            TypeMismatch::diag(
                "the operand",
                name,
                &found,
                &format!("a valid result for {expected}"),
            ),
        );
    }
    cx.results(&[dst]);
}

#[allow(dead_code)]
fn _unused(_: AttrId) {}
