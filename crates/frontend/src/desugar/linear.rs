//! What must be consumed by hand (`@drop(.explicit)`): for each target a body owns, the places that have to be moved
//! before it goes out of scope. `moves` follows them.

use smallvec::SmallVec;

use super::core::{Body, DropTarget, Kind, LocalId, Root};
use super::place::{Base, Step};
use crate::ids::TypeId;
use crate::session::Session;
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::types::layout::LinearFieldKey;

pub(super) struct Linear {
    pub target: DropTarget,
    /// The places to consume: the whole value, or (of a wrapper with no consumer of its own) each linear field.
    pub parts: SmallVec<[Part; 2]>,
}

#[derive(Clone, Copy)]
pub(super) struct Part {
    pub key: Option<LinearFieldKey>,
    pub ty: TypeId,
    /// Of an enum: a bit for each variant that holds something linear; the others have nothing to consume.
    pub variants: u64,
}

impl Linear {
    pub fn path(key: Option<LinearFieldKey>) -> Option<Step> {
        key.map(|key| match key {
            LinearFieldKey::Named(name) => Step::Field(name),
            LinearFieldKey::Tuple(index) => Step::Element(index),
        })
    }
}

/// The locals a pattern binds to a payload of `receiver`, through the temporaries the lowering reads it with.
fn taken_of(body: &Body, receiver: DropTarget) -> SmallVec<[(DropTarget, TypeId); 2]> {
    let mut derived: SmallVec<[LocalId; 4]> = SmallVec::new();
    let mut taken = SmallVec::new();
    for node in &body.nodes {
        let (local, value) = match node.kind {
            Kind::Let { local, value } => (local, value),
            Kind::Assign { place, value } if place.fields.as_usize_range().is_empty() => match place.root {
                Root::Local(local) => (local, value),
                _ => continue,
            },
            _ => continue,
        };
        let Some((base, path)) = body.place_of(value) else { continue };
        let from_receiver = match base {
            Base::Local(l) => derived.contains(&l),
            Base::Param(p) => receiver == DropTarget::Param(p),
        };
        if !from_receiver {
            continue;
        }
        derived.push(local);
        let target = DropTarget::Local(local);
        if body.local(local).name.is_some()
            && path.iter().any(|s| matches!(s, Step::Payload(..)))
            && !body.owned.iter().any(|&(t, _)| t == target)
        {
            taken.push((target, body.local(local).ty));
        }
    }
    taken
}

/// The linear targets of `owned`. `consumer` is the receiver of a consuming method, whose own obligation the method
/// discharges: only its linear fields are left.
pub(super) fn linear_targets(
    s: &Session,
    stages: &crate::units::Stages,
    body: &Body,
    concrete: &dyn Fn(TypeId) -> TypeId,
    consumer: Option<(DropTarget, TypeId)>,
) -> Vec<Linear> {
    if !s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    let linear = |ty| crate::types::layout::explicit_drop_info_of_ty(s, stages, ty).is_ok_and(|info| info.is_some());
    let part = |key, ty: TypeId| {
        let mut variants = 0;
        if let Type::Nominal { entity, args } = s.types.get(ty)
            && let Some(Header::Enum(h)) = s.entities.header(*entity)
        {
            for (i, v) in h.variants.iter().enumerate().take(64) {
                if v.payload.iter().any(|&p| linear(crate::types::subst::subst(s, p, *entity, args))) {
                    variants |= 1 << i;
                }
            }
        }
        Part { key, ty, variants }
    };
    let fields = |ty| -> SmallVec<[Part; 2]> {
        let found = crate::types::layout::linear_fields_of_ty(s, stages, ty).unwrap_or_default();
        found.into_iter().map(|(key, ty)| part(Some(key), ty)).collect()
    };
    let mut targets = Vec::new();
    // what a pattern takes out of a destructor's receiver goes with it, though the lowering only views it there
    let taken = consumer.map(|(receiver, _)| taken_of(body, receiver)).unwrap_or_default();
    for (target, ty) in body.owned.iter().copied().chain(taken).map(|(target, ty)| (target, concrete(ty))) {
        if consumer.is_some_and(|(c, _)| c == target) || !linear(ty) {
            continue;
        }
        let direct = crate::types::layout::direct_explicit_droppers_of_ty(s, stages, ty).unwrap_or_default();
        let mut parts = if direct.is_empty() { fields(ty) } else { SmallVec::new() };
        if parts.is_empty() {
            parts.push(part(None, ty));
        }
        targets.push(Linear { target, parts });
    }
    if let Some((target, ty)) = consumer.map(|(target, ty)| (target, concrete(ty))) {
        let parts = fields(ty);
        if !parts.is_empty() {
            targets.push(Linear { target, parts });
        }
    }
    targets
}
