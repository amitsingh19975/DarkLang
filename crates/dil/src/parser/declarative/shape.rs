//! Questions about types that the constraints of a spec ask.

use crate::parser::{
    convert::dialect::OpConv,
    ir::{ids::TypeId, types::Type},
};

use super::spec::Constraint;

/// The element type of a shaped type, or the type itself.
pub fn element(cx: &OpConv, ty: TypeId) -> TypeId {
    match cx.type_of(ty) {
        Some(Type::Vector { elem, .. })
        | Some(Type::Tensor { elem, .. })
        | Some(Type::Memref { elem, .. }) => elem,
        _ => ty,
    }
}

/// A type parameter counts as what its constraint says (`T: integer` is integer-like): that is
/// what lets a generic body be checked once.
fn param_is(cx: &OpConv, ty: TypeId, wanted: &str) -> bool {
    match cx.type_of(element(cx, ty)) {
        Some(Type::Generic(var)) => cx
            .generic_constraint(var)
            .is_some_and(|have| cx.trait_implies(&have, wanted)),
        _ => false,
    }
}

pub fn is_int_like(cx: &OpConv, ty: TypeId) -> bool {
    matches!(
        cx.type_of(element(cx, ty)),
        Some(Type::Integer(_)) | Some(Type::Index)
    ) || param_is(cx, ty, "integer")
}

pub fn is_float_like(cx: &OpConv, ty: TypeId) -> bool {
    matches!(cx.type_of(element(cx, ty)), Some(Type::Float(_))) || param_is(cx, ty, "float")
}

pub fn is_i1_like(cx: &OpConv, ty: TypeId) -> bool {
    matches!(cx.type_of(element(cx, ty)), Some(Type::Integer(1)))
}

/// `i1`, or the shaped type with `i1` elements.
pub fn bool_like(cx: &OpConv, ty: TypeId) -> TypeId {
    let i1 = cx.intern_type(Type::Integer(1));
    match cx.type_of(ty) {
        Some(Type::Vector { dims, .. }) => cx.intern_type(Type::Vector { elem: i1, dims }),
        Some(Type::Tensor { dims, attrs, .. }) => cx.intern_type(Type::Tensor {
            elem: i1,
            dims,
            attrs,
        }),
        _ => i1,
    }
}

impl Constraint {
    pub fn holds(self, cx: &OpConv, ty: TypeId) -> bool {
        match self {
            Constraint::Any => true,
            Constraint::IntLike => is_int_like(cx, ty),
            Constraint::FloatLike => is_float_like(cx, ty),
            Constraint::I1Like => is_i1_like(cx, ty),
            Constraint::Index => matches!(cx.type_of(ty), Some(Type::Index)),
        }
    }

    /// The trait a parameter must have to satisfy this, for the message that says what its bound
    /// lacks; none for constraints no trait stands for.
    pub fn trait_word(self) -> Option<&'static str> {
        match self {
            Constraint::IntLike => Some("integer"),
            Constraint::FloatLike => Some("float"),
            _ => None,
        }
    }

    /// For the message that says what was expected.
    pub fn describe(self) -> &'static str {
        match self {
            Constraint::Any => "any type",
            Constraint::IntLike => "an integer type",
            Constraint::FloatLike => "a float type",
            Constraint::I1Like => "i1",
            Constraint::Index => "index",
        }
    }
}
