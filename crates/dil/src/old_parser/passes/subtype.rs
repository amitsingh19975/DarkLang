//! Type assignability (`arg ⊑ param`) for call-checking and signature matching.
//!
//! Replaces naive `TypeId ==`. Knows the lattice (`never <: T <: any`), binds
//! generic `TypeParam`s via a substitution map (shallow unification), and treats
//! `Pending`/`Poison` permissively (defer / suppress). Shared by the symbol
//! resolution suggestion engine now; call-check and Tier-2 mono later.

use ahash::AHashMap;
use dark_lang_common::value_store::IdentifierId;

use crate::old_parser::ir::{context::Context, ids::TypeId, types::IrType};

/// Substitution accumulated while unifying generic params: `T → bound type`.
pub type Subst = AHashMap<IdentifierId, TypeId>;

// Match costs — lower = tighter/more specific. Summed across a signature to rank
// candidates. Exact beats generic beats `any` (loosest).
const COST_EXACT: u32 = 0;
const COST_BOTTOM: u32 = 1; // `never` arg into any slot
const COST_DEFER: u32 = 2; // Pending/Poison/unbound-TypeParam arg — feasible, unproven
const COST_GENERIC: u32 = 4; // binding a generic `TypeParam` param
const COST_ANY: u32 = 1000; // `any` slot swallows anything — least specific ("INF"-ish)

/// Is a value of type `arg` assignable to a slot of type `param`?
pub fn assignable(ctx: &Context, arg: TypeId, param: TypeId, subst: &mut Subst) -> bool {
    assignable_cost(ctx, arg, param, subst).is_some()
}

/// Assignability with a specificity **cost** (`None` = not assignable). Lower =
/// tighter match. Lattice: `never <: every T <: any`. Generic `param`
/// `TypeParam(T)` binds T to `arg` (consistent across the signature via
/// `subst`). No implicit narrowing: an `any` arg does NOT fit a concrete param.
/// `Pending`/`Poison` permissive (defer / suppress).
pub fn assignable_cost(
    ctx: &Context,
    arg: TypeId,
    param: TypeId,
    subst: &mut Subst,
) -> Option<u32> {
    if arg == param {
        return Some(COST_EXACT);
    }
    let (Some(a), Some(p)) = (ctx.get_type(arg), ctx.get_type(param)) else {
        return Some(COST_DEFER); // unresolved — a later tier decides
    };

    match (a, p) {
        (IrType::Poison, _) | (_, IrType::Poison) => Some(COST_DEFER),
        (IrType::Pending, _) | (_, IrType::Pending) => Some(COST_DEFER),

        // Top: anything fits `any`, but loosely.
        (_, IrType::Any) => Some(COST_ANY),
        // Bottom: `never` fits any slot.
        (IrType::Never, _) => Some(COST_BOTTOM),
        // No implicit narrowing: `any` value does NOT fit a concrete slot.
        (IrType::Any, _) => None,

        // Generic param binds to arg; must stay consistent.
        (_, IrType::TypeParam(t)) => match subst.get(t) {
            Some(&bound) => assignable_cost(ctx, arg, bound, subst),
            None => {
                subst.insert(*t, arg);
                Some(COST_GENERIC)
            }
        },
        // Unbound generic ARG meeting a concrete param — defer.
        (IrType::TypeParam(_), _) => Some(COST_DEFER),

        // Structural — inner costs sum.
        (IrType::Ptr(ai), IrType::Ptr(pi)) => assignable_cost(ctx, *ai, *pi, subst),
        (IrType::Complex(ai), IrType::Complex(pi)) => assignable_cost(ctx, *ai, *pi, subst),
        (IrType::Tuple(av), IrType::Tuple(pv)) if av.len() == pv.len() => sum_costs(
            av.iter()
                .zip(pv)
                .map(|(&x, &y)| assignable_cost(ctx, x, y, subst)),
        ),
        (
            IrType::FuncType {
                inputs: ai,
                outputs: ao,
            },
            IrType::FuncType {
                inputs: pi,
                outputs: po,
            },
        ) if ai.len() == pi.len() && ao.len() == po.len() => sum_costs(
            ai.iter()
                .zip(pi)
                .chain(ao.iter().zip(po))
                .map(|(&x, &y)| assignable_cost(ctx, x, y, subst)),
        ),
        // Same nominal generic, equal args (deep arg check = mono's job).
        (IrType::Generic(n1, a1), IrType::Generic(n2, a2)) if n1 == n2 && a1 == a2 => {
            Some(COST_EXACT)
        }

        // Nominal / scalar — exact identity only (already failed fast path).
        _ => None,
    }
}

/// Sum per-element costs; `None` if any element is unassignable.
fn sum_costs(it: impl Iterator<Item = Option<u32>>) -> Option<u32> {
    let mut total = 0u32;
    for c in it {
        total = total.saturating_add(c?);
    }
    Some(total)
}
