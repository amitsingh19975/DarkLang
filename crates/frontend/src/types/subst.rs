//! Putting a generic declaration's arguments into a type that holds its parameters, checking for parameters, and
//! unifying an extension's target pattern against a concrete type.

use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::types::ty::Type;

/// Whether `t` holds a generic parameter (`Type::Param` or `CtValue::Param`) belonging to `owner`.
#[inline]
pub fn holds_param_of(s: &Session, t: TypeId, owner: EntityId) -> bool {
    if !s.types.has_param(t) {
        return false;
    }
    holds_param_of_slow(s, t, owner)
}

fn ct_holds_param_of(s: &Session, a: &CtValue, owner: EntityId) -> bool {
    match a {
        CtValue::Type(t) => holds_param_of(s, *t, owner),
        CtValue::Param { owner: o, .. } => *o == owner,
        CtValue::Array(elems) | CtValue::Tuple(elems) => {
            elems.iter().any(|e| ct_holds_param_of(s, e, owner))
        }
        _ => false,
    }
}

fn holds_param_of_slow(s: &Session, t: TypeId, owner: EntityId) -> bool {
    match s.types.get(t) {
        Type::Param { owner: o, .. } => *o == owner,
        Type::Nominal { args, .. } => args.iter().any(|a| ct_holds_param_of(s, a, owner)),
        Type::Ptr { pointee } => holds_param_of(s, *pointee, owner),
        Type::MemRef { elem, dims } => {
            holds_param_of(s, *elem, owner)
                || dims.as_ref().is_some_and(|d| ct_holds_param_of(s, d, owner))
        }
        Type::Array { elem, len } => {
            holds_param_of(s, *elem, owner) || ct_holds_param_of(s, len, owner)
        }
        Type::Within { base, lo, hi } => {
            holds_param_of(s, *base, owner)
                || ct_holds_param_of(s, lo, owner)
                || ct_holds_param_of(s, hi, owner)
        }
        Type::Tuple { elems, .. } => elems.iter().any(|&e| holds_param_of(s, e, owner)),
        Type::Fn { params, result, .. } => {
            params.iter().any(|&p| holds_param_of(s, p, owner)) || holds_param_of(s, *result, owner)
        }
        Type::SomeFn { args, params, result, .. } => {
            args.iter().any(|a| ct_holds_param_of(s, a, owner))
                || params.iter().any(|&p| holds_param_of(s, p, owner))
                || holds_param_of(s, *result, owner)
        }
        _ => false,
    }
}

/// `ty` with `owner`'s parameters given `args`: a field of `Pair(i32)` is an `i32`, a lowered instance's types concrete.
#[inline]
pub fn subst(s: &Session, ty: TypeId, owner: EntityId, args: &[CtValue]) -> TypeId {
    if args.is_empty() || !s.types.has_param(ty) {
        return ty;
    }
    subst_slow(s, ty, owner, args)
}

/// Replaces sparse compile-time value binders (`(index, CtValue)`, such as `...[$N]` inferred variadic counts)
/// belonging to `owner` inside `ty`.
#[inline]
pub fn subst_const(s: &Session, ty: TypeId, owner: EntityId, consts: &[(u16, CtValue)]) -> TypeId {
    if consts.is_empty() || !s.types.has_param(ty) {
        return ty;
    }
    subst_const_slow(s, ty, owner, consts)
}

fn subst_ct_const(s: &Session, c: &CtValue, owner: EntityId, consts: &[(u16, CtValue)]) -> CtValue {
    let lookup = |index: u16| consts.iter().find(|&&(i, _)| i == index).map(|(_, v)| v.clone());
    match c {
        CtValue::Type(t) => match s.types.get(*t) {
            Type::Param { owner: o, index } if *o == owner => {
                lookup(*index).unwrap_or_else(|| CtValue::Type(subst_const(s, *t, owner, consts)))
            }
            _ => CtValue::Type(subst_const(s, *t, owner, consts)),
        },
        CtValue::Param { owner: o, index } if *o == owner => lookup(*index).unwrap_or_else(|| c.clone()),
        CtValue::Array(elems) => {
            let mut changed = false;
            let mut out = Vec::with_capacity(elems.len());
            for e in elems.iter() {
                let next = subst_ct_const(s, e, owner, consts);
                if next != *e {
                    changed = true;
                }
                out.push(next);
            }
            if changed { CtValue::Array(std::sync::Arc::from(out)) } else { c.clone() }
        }
        CtValue::Tuple(elems) => {
            let mut changed = false;
            let mut out = Vec::with_capacity(elems.len());
            for e in elems.iter() {
                let next = subst_ct_const(s, e, owner, consts);
                if next != *e {
                    changed = true;
                }
                out.push(next);
            }
            if changed { CtValue::Tuple(std::sync::Arc::from(out)) } else { c.clone() }
        }
        other => other.clone(),
    }
}

fn subst_const_slow(s: &Session, ty: TypeId, owner: EntityId, consts: &[(u16, CtValue)]) -> TypeId {
    let types = &s.types;
    let lookup = |index: u16| consts.iter().find(|&&(i, _)| i == index).map(|(_, v)| v.clone());
    let arg = |c: &CtValue| subst_ct_const(s, c, owner, consts);
    match types.get(ty) {
        Type::Param { owner: o, index } if *o == owner => match lookup(*index) {
            Some(CtValue::Type(t)) => t,
            _ => ty,
        },
        Type::Nominal { entity, args: inner } if !inner.is_empty() => {
            let mut changed = false;
            let mut out = Vec::with_capacity(inner.len());
            for a in inner.iter() {
                let next = match a {
                    CtValue::Type(t) => match types.get(*t) {
                        Type::Param { owner: o, index } if *o == owner => lookup(*index).unwrap_or_else(|| arg(a)),
                        _ => arg(a),
                    },
                    other => arg(other),
                };
                if next != *a {
                    changed = true;
                }
                out.push(next);
            }
            if !changed {
                return ty;
            }
            types.intern(Type::Nominal { entity: *entity, args: out.into_boxed_slice() })
        }
        Type::Ptr { pointee } => {
            let next = subst_const(s, *pointee, owner, consts);
            if next == *pointee { ty } else { types.intern(Type::Ptr { pointee: next }) }
        }
        Type::MemRef { elem, dims } => {
            let next_elem = subst_const(s, *elem, owner, consts);
            let next_dims = dims.as_ref().map(arg);
            if next_elem == *elem && next_dims == *dims {
                ty
            } else {
                types.intern(Type::MemRef { elem: next_elem, dims: next_dims })
            }
        }
        Type::Array { elem, len } => {
            let next_elem = subst_const(s, *elem, owner, consts);
            let next_len = arg(len);
            if next_elem == *elem && next_len == *len {
                ty
            } else {
                types.intern(Type::Array { elem: next_elem, len: next_len })
            }
        }
        Type::Within { base, lo, hi } => {
            let next_base = subst_const(s, *base, owner, consts);
            let next_lo = arg(lo);
            let next_hi = arg(hi);
            if next_base == *base && next_lo == *lo && next_hi == *hi {
                ty
            } else {
                types.intern(Type::Within { base: next_base, lo: next_lo, hi: next_hi })
            }
        }
        Type::Tuple { elems, names } => {
            let mut changed = false;
            let mut out = Vec::with_capacity(elems.len());
            for &e in elems.iter() {
                let next = subst_const(s, e, owner, consts);
                if next != e {
                    changed = true;
                }
                out.push(next);
            }
            if !changed {
                return ty;
            }
            types.intern(Type::Tuple { elems: out.into_boxed_slice(), names: names.clone() })
        }
        Type::Fn { params, result, moves, thin, contextless, once } => {
            let mut changed = false;
            let mut out = Vec::with_capacity(params.len());
            for &p in params.iter() {
                let next = subst_const(s, p, owner, consts);
                if next != p {
                    changed = true;
                }
                out.push(next);
            }
            let next_res = subst_const(s, *result, owner, consts);
            if !changed && next_res == *result {
                return ty;
            }
            types.intern(Type::Fn { params: out.into_boxed_slice(), result: next_res, moves: *moves, thin: *thin, contextless: *contextless, once: *once })
        }
        Type::SomeFn { owner: sf_owner, args: sf_args, closure, quote_id, params, result, moves } => {
            let mut changed = false;
            let mut out_args = Vec::with_capacity(sf_args.len());
            for a in sf_args.iter() {
                let next = match a {
                    CtValue::Type(t) => CtValue::Type(subst_const(s, *t, owner, consts)),
                    CtValue::Param { owner: o, index } if *o == owner => consts
                        .iter()
                        .find(|(idx, _)| idx == index)
                        .map_or_else(|| a.clone(), |(_, v)| v.clone()),
                    other => other.clone(),
                };
                if next != *a {
                    changed = true;
                }
                out_args.push(next);
            }
            let mut out_params = Vec::with_capacity(params.len());
            for &p in params.iter() {
                let next = subst_const(s, p, owner, consts);
                if next != p {
                    changed = true;
                }
                out_params.push(next);
            }
            let next_res = subst_const(s, *result, owner, consts);
            if !changed && next_res == *result {
                return ty;
            }
            types.intern(Type::SomeFn {
                owner: *sf_owner,
                args: out_args.into_boxed_slice(),
                closure: *closure,
                moves: *moves,
                quote_id: *quote_id,
                params: out_params.into_boxed_slice(),
                result: next_res,
            })
        }
        _ => ty,
    }
}

fn subst_ct_val(s: &Session, c: &CtValue, owner: EntityId, args: &[CtValue]) -> CtValue {
    match c {
        CtValue::Type(t) => match s.types.get(*t) {
            Type::Param { owner: o, index } if *o == owner => match args.get(*index as usize) {
                Some(v) if !matches!(v, CtValue::Type(_)) => v.clone(),
                _ => CtValue::Type(subst(s, *t, owner, args)),
            },
            _ => CtValue::Type(subst(s, *t, owner, args)),
        },
        CtValue::Param { owner: o, index } if *o == owner => {
            args.get(*index as usize).cloned().unwrap_or_else(|| c.clone())
        }
        CtValue::Array(elems) => {
            let mut changed = false;
            let mut out = Vec::with_capacity(elems.len());
            for e in elems.iter() {
                let next = subst_ct_val(s, e, owner, args);
                if next != *e {
                    changed = true;
                }
                out.push(next);
            }
            if changed { CtValue::Array(std::sync::Arc::from(out)) } else { c.clone() }
        }
        CtValue::Tuple(elems) => {
            let mut changed = false;
            let mut out = Vec::with_capacity(elems.len());
            for e in elems.iter() {
                let next = subst_ct_val(s, e, owner, args);
                if next != *e {
                    changed = true;
                }
                out.push(next);
            }
            if changed { CtValue::Tuple(std::sync::Arc::from(out)) } else { c.clone() }
        }
        other => other.clone(),
    }
}

fn subst_slow(s: &Session, ty: TypeId, owner: EntityId, args: &[CtValue]) -> TypeId {
    let types = &s.types;
    let arg = |c: &CtValue| subst_ct_val(s, c, owner, args);
    match types.get(ty) {
        Type::Param { owner: o, index } if *o == owner => match args.get(*index as usize) {
            Some(CtValue::Type(t)) => *t,
            _ => ty,
        },
        Type::Nominal { entity, args: inner } if !inner.is_empty() => {
            let mut changed = false;
            let mut out = Vec::with_capacity(inner.len());
            for a in inner.iter() {
                let next = match a {
                    CtValue::Type(t) => match types.get(*t) {
                        Type::Param { owner: o, index } if *o == owner => match args.get(*index as usize) {
                            Some(v) if !matches!(v, CtValue::Type(_)) => v.clone(),
                            _ => arg(a),
                        },
                        _ => arg(a),
                    },
                    other => arg(other),
                };
                if next != *a {
                    changed = true;
                }
                out.push(next);
            }
            if !changed {
                return ty;
            }
            types.intern(Type::Nominal { entity: *entity, args: out.into_boxed_slice() })
        }
        Type::Ptr { pointee } => {
            let next = subst(s, *pointee, owner, args);
            if next == *pointee { ty } else { types.intern(Type::Ptr { pointee: next }) }
        }
        Type::MemRef { elem, dims } => {
            let next_elem = subst(s, *elem, owner, args);
            let next_dims = dims.as_ref().map(|d| match d {
                CtValue::Type(t) => match types.get(*t) {
                    Type::Param { owner: o, index } if *o == owner => match args.get(*index as usize) {
                        Some(v) if !matches!(v, CtValue::Type(_)) => v.clone(),
                        _ => arg(d),
                    },
                    _ => arg(d),
                },
                other => arg(other),
            });
            if next_elem == *elem && next_dims == *dims {
                ty
            } else {
                types.intern(Type::MemRef { elem: next_elem, dims: next_dims })
            }
        }
        Type::Array { elem, len } => {
            let next_elem = subst(s, *elem, owner, args);
            let next_len = arg(len);
            if next_elem == *elem && next_len == *len {
                ty
            } else {
                types.intern(Type::Array { elem: next_elem, len: next_len })
            }
        }
        Type::Within { base, lo, hi } => {
            let next_base = subst(s, *base, owner, args);
            let next_lo = arg(lo);
            let next_hi = arg(hi);
            if next_base == *base && next_lo == *lo && next_hi == *hi {
                ty
            } else {
                types.intern(Type::Within { base: next_base, lo: next_lo, hi: next_hi })
            }
        }
        Type::Tuple { elems, names } => {
            let mut changed = false;
            let mut out = Vec::with_capacity(elems.len());
            for &e in elems.iter() {
                let next = subst(s, e, owner, args);
                if next != e {
                    changed = true;
                }
                out.push(next);
            }
            if !changed {
                return ty;
            }
            types.intern(Type::Tuple { elems: out.into_boxed_slice(), names: names.clone() })
        }
        Type::Fn { params, result, moves, thin, contextless, once } => {
            let mut changed = false;
            let mut out = Vec::with_capacity(params.len());
            for &p in params.iter() {
                let next = subst(s, p, owner, args);
                if next != p {
                    changed = true;
                }
                out.push(next);
            }
            let next_res = subst(s, *result, owner, args);
            if !changed && next_res == *result {
                return ty;
            }
            types.intern(Type::Fn { params: out.into_boxed_slice(), result: next_res, moves: *moves, thin: *thin, contextless: *contextless, once: *once })
        }
        Type::SomeFn { owner: sf_owner, args: sf_args, closure, quote_id, params, result, moves } => {
            let mut changed = false;
            let mut out_args = Vec::with_capacity(sf_args.len());
            for a in sf_args.iter() {
                let next = arg(a);
                if next != *a {
                    changed = true;
                }
                out_args.push(next);
            }
            let mut out_params = Vec::with_capacity(params.len());
            for &p in params.iter() {
                let next = subst(s, p, owner, args);
                if next != p {
                    changed = true;
                }
                out_params.push(next);
            }
            let next_res = subst(s, *result, owner, args);
            if !changed && next_res == *result {
                return ty;
            }
            types.intern(Type::SomeFn {
                owner: *sf_owner,
                args: out_args.into_boxed_slice(),
                closure: *closure,
                moves: *moves,
                quote_id: *quote_id,
                params: out_params.into_boxed_slice(),
                result: next_res,
            })
        }
        _ => ty,
    }
}

/// Whether the type `pattern` (an extension's target, with its parameters in it) matches `ty`, binding the parameters
/// of `owner` it holds to `ty`'s parts.
pub fn unify(s: &Session, pattern: TypeId, ty: TypeId, owner: EntityId, binds: &mut [Option<CtValue>]) -> bool {
    unify_over(s, pattern, ty, &mut |o, index, v| {
        (o == owner).then(|| match binds.get_mut(index as usize) {
            Some(Some(b)) => *b == v,
            Some(slot) => {
                *slot = Some(v);
                true
            }
            None => false,
        })
    })
}

/// [`unify`] for any set of binders: `bind` takes one of the pattern's, and answers whether its value agrees, or `None`
/// for a parameter that is not the pattern's to bind.
fn unify_ct(
    s: &Session,
    p: &CtValue,
    t: &CtValue,
    bind: &mut dyn FnMut(EntityId, u16, CtValue) -> Option<bool>,
) -> bool {
    match (p, t) {
        (CtValue::Param { owner, index }, _) => bind(*owner, *index, t.clone()).unwrap_or(p == t),
        (CtValue::Type(pt), CtValue::Type(tt)) => unify_over(s, *pt, *tt, bind),
        (CtValue::Type(pt), t) => match s.types.get(*pt) {
            Type::Param { owner, index } => bind(*owner, *index, t.clone()).unwrap_or(false),
            _ => false,
        },
        (CtValue::Array(pa), CtValue::Array(ta)) if pa.len() == ta.len() => {
            pa.iter().zip(ta.iter()).all(|(pe, te)| unify_ct(s, pe, te, bind))
        }
        (CtValue::Tuple(pa), CtValue::Tuple(ta)) if pa.len() == ta.len() => {
            pa.iter().zip(ta.iter()).all(|(pe, te)| unify_ct(s, pe, te, bind))
        }
        _ => p == t,
    }
}

pub fn unify_over(
    s: &Session,
    pattern: TypeId,
    ty: TypeId,
    bind: &mut dyn FnMut(EntityId, u16, CtValue) -> Option<bool>,
) -> bool {
    if pattern == ty && !s.types.has_param(pattern) {
        return true;
    }
    let types = &s.types;
    // a part of the pattern that is a parameter takes the part of `ty` in its place; anything else is the same
    let value = |p: &CtValue, t: &CtValue, bind: &mut dyn FnMut(EntityId, u16, CtValue) -> Option<bool>| {
        unify_ct(s, p, t, bind)
    };
    if let Type::Param { owner, index } = types.get(pattern)
        && let Some(agrees) = bind(*owner, *index, CtValue::Type(ty))
    {
        return agrees;
    }
    match (types.get(pattern), types.get(ty)) {
        (Type::Param { .. }, _) => pattern == ty,
        (Type::Nominal { entity: a, args: pa }, Type::Nominal { entity: b, args: ta })
            if a == b && pa.len() == ta.len() =>
        {
            pa.iter().zip(ta.iter()).all(|(p, t)| match (p, t) {
                (CtValue::Type(p), CtValue::Type(t)) => unify_over(s, *p, *t, bind),
                // a value parameter (`FixedArray($T, $N)` and `FixedArray(u8, 3)`: `N = 3`)
                (CtValue::Type(p), t) => match types.get(*p) {
                    Type::Param { owner, index } => bind(*owner, *index, t.clone()).unwrap_or(false),
                    _ => false,
                },
                (p, t) => value(p, t, bind),
            })
        }
        (Type::Ptr { pointee: p }, Type::Ptr { pointee: t }) => unify_over(s, *p, *t, bind),
        (Type::MemRef { elem: p, dims: dp }, Type::MemRef { elem: t, dims: dt }) => {
            let dims_ok = match (dp, dt) {
                (None, None) => true,
                (Some(a), Some(b)) => value(a, b, bind),
                _ => false,
            };
            dims_ok && unify_over(s, *p, *t, bind)
        }
        (Type::Array { elem: p, len: a }, Type::Array { elem: t, len: b }) => {
            value(a, b, bind) && unify_over(s, *p, *t, bind)
        }
        (Type::Within { base: pb, lo: plo, hi: phi }, Type::Within { base: tb, lo: tlo, hi: thi }) => {
            value(plo, tlo, bind) && value(phi, thi, bind) && unify_over(s, *pb, *tb, bind)
        }
        (Type::Tuple { elems: pe, names: pn }, Type::Tuple { elems: te, names: tn })
            if pn == tn && pe.len() == te.len() =>
        {
            pe.iter().zip(te.iter()).all(|(&p, &t)| unify_over(s, p, t, bind))
        }
        _ => false,
    }
}
