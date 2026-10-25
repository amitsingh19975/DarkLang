//! Shared type assignability and generic substitution for the new parser.
//!
//! The relation is directional: `actual` must fit `expected`. It implements the
//! small lattice `never <: T <: any`, binds expected-side `TypeParam`s
//! consistently, and defers on unresolved/error types instead of manufacturing
//! cascading mismatches.

use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::ir::{
    context::Context,
    ids::TypeId,
    types::{AggregateField, Type, TypeArg, TypeSig},
};

pub type TypeSubst = AHashMap<IdentifierId, TypeId>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeMatch {
    Compatible,
    Deferred,
    Mismatch,
}

impl TypeMatch {
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Mismatch, _) | (_, Self::Mismatch) => Self::Mismatch,
            (Self::Deferred, _) | (_, Self::Deferred) => Self::Deferred,
            _ => Self::Compatible,
        }
    }
}

/// Check whether `actual` is assignable to `expected`, accumulating bindings
/// for generic parameters appearing on the expected side.
pub fn assignable(
    ctx: &Context,
    actual: TypeId,
    expected: TypeId,
    subst: &mut TypeSubst,
) -> TypeMatch {
    let actual = actual.base();
    let expected = expected.base();
    if !actual.is_valid() || !expected.is_valid() {
        return TypeMatch::Deferred;
    }
    if actual == expected {
        return TypeMatch::Compatible;
    }
    let (Some(actual_ty), Some(expected_ty)) = (ctx.get_type(actual), ctx.get_type(expected))
    else {
        return TypeMatch::Deferred;
    };

    match (actual_ty, expected_ty) {
        (Type::Poison | Type::Pending, _) | (_, Type::Poison | Type::Pending) => {
            TypeMatch::Deferred
        }
        (Type::Named(_), _) | (_, Type::Named(_)) => TypeMatch::Deferred,
        (_, Type::Any) | (Type::Never, _) => TypeMatch::Compatible,
        (Type::Any, _) => TypeMatch::Mismatch,

        (_, Type::TypeParam(name)) => match subst.get(name).copied() {
            Some(bound) => assignable(ctx, actual, bound, subst),
            None => {
                subst.insert(*name, actual);
                TypeMatch::Compatible
            }
        },
        (Type::TypeParam(_), _) => TypeMatch::Deferred,

        (Type::Ptr(a), Type::Ptr(e)) | (Type::Complex(a), Type::Complex(e)) => {
            assignable(ctx, *a, *e, subst)
        }
        (Type::Array(a, ad), Type::Array(e, ed)) if ad == ed => assignable(ctx, *a, *e, subst),
        (Type::Vec(a, ad), Type::Vec(e, ed)) if ad == ed => assignable(ctx, *a, *e, subst),
        (Type::Memref(a, ad, aa), Type::Memref(e, ed, ea)) if ad == ed && aa == ea => {
            assignable(ctx, *a, *e, subst)
        }
        (Type::Tensor(a, ad), Type::Tensor(e, ed)) if ad == ed => assignable(ctx, *a, *e, subst),
        (Type::Tuple(a), Type::Tuple(e)) if a.len() == e.len() => {
            match_type_lists(ctx, a, e, subst)
        }
        (Type::FuncType(a), Type::FuncType(e))
            if a.inputs.len() == e.inputs.len() && a.outputs.len() == e.outputs.len() =>
        {
            match_type_lists(ctx, &a.inputs, &e.inputs, subst)
                .combine(match_type_lists(ctx, &a.outputs, &e.outputs, subst))
        }
        (
            Type::Aggregate {
                kind: ak,
                fields: af,
            },
            Type::Aggregate {
                kind: ek,
                fields: ef,
            },
        ) if ak == ek && af.len() == ef.len() => {
            let mut result = TypeMatch::Compatible;
            for (a, e) in af.iter().zip(ef) {
                if a.name != e.name {
                    return TypeMatch::Mismatch;
                }
                result = result.combine(assignable(ctx, a.ty, e.ty, subst));
            }
            result
        }
        (Type::Generic(an, aa), Type::Generic(en, ea)) if an == en && aa.len() == ea.len() => {
            let mut result = TypeMatch::Compatible;
            for (a, e) in aa.iter().zip(ea) {
                result = result.combine(match (a, e) {
                    (TypeArg::Type(a), TypeArg::Type(e)) => assignable(ctx, *a, *e, subst),
                    (TypeArg::Attr(a), TypeArg::Attr(e)) if a == e => TypeMatch::Compatible,
                    _ => TypeMatch::Mismatch,
                });
            }
            result
        }
        (Type::Generic(..), _) | (_, Type::Generic(..)) => TypeMatch::Deferred,
        _ => TypeMatch::Mismatch,
    }
}

fn match_type_lists(
    ctx: &Context,
    actual: &[TypeId],
    expected: &[TypeId],
    subst: &mut TypeSubst,
) -> TypeMatch {
    actual
        .iter()
        .zip(expected)
        .fold(TypeMatch::Compatible, |result, (&a, &e)| {
            result.combine(assignable(ctx, a, e, subst))
        })
}

/// Apply inferred type-parameter bindings recursively. Unbound parameters stay
/// symbolic so callers can continue inference in an enclosing generic scope.
pub fn substitute(ctx: &Context, ty: TypeId, subst: &TypeSubst) -> TypeId {
    let was_const = ty.is_const();
    let base = ty.base();
    let resolved = match ctx.get_type(base).cloned() {
        Some(Type::TypeParam(name)) => subst.get(&name).copied().unwrap_or(base),
        Some(Type::Ptr(inner)) => ctx.intern_type(Type::Ptr(substitute(ctx, inner, subst))),
        Some(Type::Array(inner, dim)) => {
            ctx.intern_type(Type::Array(substitute(ctx, inner, subst), dim))
        }
        Some(Type::Vec(inner, dim)) => {
            ctx.intern_type(Type::Vec(substitute(ctx, inner, subst), dim))
        }
        Some(Type::Memref(inner, dims, attrs)) => {
            ctx.intern_type(Type::Memref(substitute(ctx, inner, subst), dims, attrs))
        }
        Some(Type::Tensor(inner, dims)) => {
            ctx.intern_type(Type::Tensor(substitute(ctx, inner, subst), dims))
        }
        Some(Type::Tuple(types)) => ctx.intern_type(Type::Tuple(
            types
                .into_iter()
                .map(|ty| substitute(ctx, ty, subst))
                .collect(),
        )),
        Some(Type::Complex(inner)) => ctx.intern_type(Type::Complex(substitute(ctx, inner, subst))),
        Some(Type::FuncType(signature)) => ctx.intern_type(Type::FuncType(TypeSig {
            inputs: signature
                .inputs
                .into_iter()
                .map(|ty| substitute(ctx, ty, subst))
                .collect(),
            outputs: signature
                .outputs
                .into_iter()
                .map(|ty| substitute(ctx, ty, subst))
                .collect(),
        })),
        Some(Type::Aggregate { kind, fields }) => ctx.intern_type(Type::Aggregate {
            kind,
            fields: fields
                .into_iter()
                .map(|AggregateField { name, ty }| AggregateField {
                    name,
                    ty: substitute(ctx, ty, subst),
                })
                .collect(),
        }),
        Some(Type::Generic(name, args)) => ctx.intern_type(Type::Generic(
            name,
            args.into_iter()
                .map(|arg| match arg {
                    TypeArg::Type(ty) => TypeArg::Type(substitute(ctx, ty, subst)),
                    TypeArg::Attr(attr) => TypeArg::Attr(attr),
                })
                .collect(),
        )),
        _ => base,
    };
    if was_const {
        resolved.with_const()
    } else {
        resolved
    }
}

#[cfg(test)]
mod tests {
    use dark_lang_common::value_store::IdentifierId;

    use super::{TypeMatch, TypeSubst, assignable, substitute};
    use crate::parser::ir::{context::Context, types::Type};

    #[test]
    fn binds_nested_type_params_and_substitutes_outputs() {
        let ctx = Context::new();
        let i32_ty = ctx.intern_type(Type::Integer(32));
        let param = ctx.intern_type(Type::TypeParam(IdentifierId::INVALID));
        let actual = ctx.intern_type(Type::Ptr(i32_ty));
        let expected = ctx.intern_type(Type::Ptr(param));
        let mut subst = TypeSubst::default();

        assert_eq!(
            assignable(&ctx, actual, expected, &mut subst),
            TypeMatch::Compatible
        );
        assert_eq!(substitute(&ctx, expected, &subst), actual);
        assert_eq!(substitute(&ctx, param, &subst), i32_ty);
    }

    #[test]
    fn implements_any_and_never_lattice_without_narrowing_any() {
        let ctx = Context::new();
        let i32_ty = ctx.intern_type(Type::Integer(32));
        let any = ctx.intern_type(Type::Any);
        let never = ctx.intern_type(Type::Never);

        assert_eq!(
            assignable(&ctx, i32_ty, any, &mut TypeSubst::default()),
            TypeMatch::Compatible
        );
        assert_eq!(
            assignable(&ctx, never, i32_ty, &mut TypeSubst::default()),
            TypeMatch::Compatible
        );
        assert_eq!(
            assignable(&ctx, any, i32_ty, &mut TypeSubst::default()),
            TypeMatch::Mismatch
        );
    }
}
