//! Static `.rodata` `TypeInfo` / `TypeDetail` emission and shared compile-time `TypeDetail` builder.
//!
//! Emits deduplicated, cycle-safe `llvm.mlir.global constant` descriptors for any type whose
//! `T.Info` / `typeInfo(T)` escapes into runtime code (`Any`, `VTable.info()`, `ptrOf(T.Info)`).
//! Under `InfoLevel::Minimal` / `InfoLevel::None`, cold `TypeDetail` globals are omitted (`detail = .none`).

use dark_lang_common::index::Index as _;
use std::sync::Arc;

use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::ir::layout::layout_for;

use crate::comptime::value::{CtPtr, CtValue, CtVisibility};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::syntax::NodeId;
use crate::types::header::{Header, Mode};
use crate::types::layout::{EnumLayout, SizeStop, Sizer, TypeFlags, TypeSummary, type_summary};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Stages, UnitId};
use crate::workspace::InfoLevel;

use super::{FnCx, Instance, Lowerer};

/// Looks up a named declaration inside `core.reflection` via `WellKnown.type_info`'s file scope.
pub(crate) fn reflection_entity(s: &Session, name: &str) -> Option<EntityId> {
    let ti_fn = s.well_known.type_info?;
    let file = s.entities.get(ti_fn).file;
    let scope = s.sources.get(file).scope.get()?;
    let id = s.stores.identifiers().intern(name);
    scope.get(id).first().copied()
}

/// Returns the `TypeId` of `core.reflection.TypeInfo`.
pub(crate) fn type_info_struct_ty(s: &Session) -> Option<TypeId> {
    let ent = reflection_entity(s, "TypeInfo")?;
    Some(s.entities.nominal_type(ent, &s.types))
}

/// Finds variant index of `variant_name` on enum entity `enum_ent`.
fn enum_variant_index(s: &Session, enum_ent: EntityId, variant_name: &str) -> Option<u32> {
    let Header::Enum(h) = s.entities.header(enum_ent)? else {
        return None;
    };
    let want = s.stores.identifiers().intern(variant_name);
    h.variants.iter().position(|v| v.name == want).map(|i| i as u32)
}

fn param_mode_variant(pm_ent: EntityId, mode: Mode) -> CtValue {
    let idx = match mode {
        Mode::Default | Mode::In => 0,
        Mode::Inout => 1,
        Mode::Out => 2,
        Mode::Move => 3,
    };
    CtValue::Variant { ty: pm_ent, index: idx }
}

/// Where an enum keeps its tag, its payload values and its niche, in bytes from the start of the enum value: the layout
/// lowering uses, told to `core.reflection` so library code can read a variant and its payload through a pointer.
struct EnumDesc {
    tag_offset: u64,
    /// Bytes of the stored tag (`0`: none stored: an enum with one variant, or one that lives in a niche).
    tag_size: u8,
    /// Per variant, the byte offset of each payload value.
    payload: Vec<Vec<u64>>,
    niche: Option<NicheDesc>,
    /// Per variant, the bit pattern that stands for it in the niche (a unit variant of a niche enum).
    niche_values: Vec<Option<u128>>,
}

struct NicheDesc {
    offset: u64,
    /// Bytes of the leaf that holds the pattern.
    size: u8,
    start: u128,
    count: u128,
    is_pointer: bool,
    data_variant: u32,
}

fn enum_desc(s: &Session, sizer: &Sizer, el: &EnumLayout, tys: &[Vec<TypeId>]) -> EnumDesc {
    let mut d = EnumDesc {
        tag_offset: 0,
        tag_size: 0,
        payload: tys.iter().map(|p| vec![0; p.len()]).collect(),
        niche: None,
        niche_values: vec![None; tys.len()],
    };
    // a variant's payload is its one value, or a tuple of them (the layout `payload_ir` lowers)
    let tuple_offsets = |p: &[TypeId]| -> Option<Vec<u64>> {
        if p.len() < 2 {
            return Some(vec![0; p.len()]);
        }
        let tup = s.types.intern(Type::Tuple { elems: p.iter().copied().collect(), names: Box::new([]) });
        sizer.tuple_offsets(tup)
    };
    let bytes = |bits: u32| bits.div_ceil(8) as u8;
    match el {
        EnumLayout::Empty { .. } => {}
        EnumLayout::SingleVariant { variant, .. } => {
            if let Some(o) = tuple_offsets(&tys[*variant as usize]) {
                d.payload[*variant as usize] = o;
            }
        }
        EnumLayout::UnitTag { tag_bits, .. } => d.tag_size = bytes(*tag_bits),
        EnumLayout::Niche { payload_ir, data_variant, niche, unit_niches, .. } => {
            let dv = *data_variant as usize;
            if let Some(o) = tuple_offsets(&tys[dv]) {
                d.payload[dv] = o;
            }
            for &(vi, pattern) in unit_niches {
                d.niche_values[vi as usize] = Some(pattern);
            }
            // the leaf: walk the path from the payload's IR value through its structs
            let ctx = s.vm.context();
            let (mut offset, mut cur) = (0u64, *payload_ir);
            for step in &niche.path {
                match step {
                    crate::types::layout::NicheStep::Field { index, .. } => {
                        let Some(offs) = sizer.ir_offsets(cur) else { return d };
                        let Some(&o) = offs.get(*index) else { return d };
                        offset += o;
                        let Some(dark_lang_dil::parser::ir::types::Type::Struct { fields, .. }) = ctx.get_type(cur) else {
                            return d;
                        };
                        let Some(f) = fields.get(*index) else { return d };
                        cur = f.ty;
                    }
                    crate::types::layout::NicheStep::ArrayElem0 => {
                        let Some(dark_lang_dil::parser::ir::types::Type::Array { elem, .. }) = ctx.get_type(cur) else {
                            return d;
                        };
                        cur = *elem;
                    }
                    crate::types::layout::NicheStep::FlatTag { tag_ir } => cur = *tag_ir,
                }
            }
            // a `memref` leaf is read through its aligned pointer, the second word of its descriptor
            if niche.is_memref {
                offset += 8;
            }
            d.niche = Some(NicheDesc {
                offset,
                size: if niche.is_ptr || niche.is_memref { 8 } else { bytes(niche.storage_bits) },
                start: niche.start,
                count: niche.count,
                is_pointer: niche.is_ptr || niche.is_memref,
                data_variant: *data_variant,
            });
        }
        EnumLayout::SingleDataTagged { ir, tag_bits, data_variant, .. } => {
            d.tag_size = bytes(*tag_bits);
            if let Some(offs) = sizer.ir_offsets(*ir) {
                d.tag_offset = offs.first().copied().unwrap_or(0);
                let dv = *data_variant as usize;
                for (f, slot) in d.payload[dv].iter_mut().enumerate() {
                    *slot = offs.get(1 + f).copied().unwrap_or(0);
                }
            }
        }
        EnumLayout::Tagged { ir, tag_bits, .. } => {
            d.tag_size = bytes(*tag_bits);
            if let Some(outer) = sizer.ir_offsets(*ir) {
                d.tag_offset = outer.first().copied().unwrap_or(0);
                let base = outer.get(1).copied().unwrap_or(0);
                for (vi, p) in tys.iter().enumerate() {
                    let inner = tuple_offsets(p).unwrap_or_else(|| vec![0; p.len()]);
                    for (f, slot) in d.payload[vi].iter_mut().enumerate() {
                        *slot = base + inner.get(f).copied().unwrap_or(0);
                    }
                }
            }
        }
        EnumLayout::TaggedFlat { tag_bits, variants, .. } => {
            d.tag_size = bytes(*tag_bits);
            for (vi, fv) in variants.iter().enumerate() {
                let Some(fv) = fv else { continue };
                let Some(offs) = sizer.ir_offsets(fv.struct_ir) else { continue };
                for (pos, &logical) in fv.field_order.iter().enumerate() {
                    if let Some(slot) = d.payload[vi].get_mut(logical) {
                        *slot = offs.get(1 + pos).copied().unwrap_or(0);
                    }
                }
            }
        }
    }
    d
}

/// Builds a `CtValue` representing `core.reflection.TypeDetail` for `target_ty` (or `None` for
/// primitives that carry no cold structural metadata).
///
/// Shared between runtime `.rodata` emission (`make_ti_ptr` emits `@ti$...` symbol relocs) and
/// compile-time folding (`make_ti_ptr` wraps `CtPtr::Value` lazily).
pub(crate) fn build_type_detail_ct<F>(
    s: &Session,
    stages: &Stages,
    target_ty: TypeId,
    mut make_ti_ptr: F,
) -> Result<Option<CtValue>, SizeStop>
where
    F: FnMut(TypeId) -> Result<CtValue, SizeStop>,
{
    let Some(detail_ent) = reflection_entity(s, "TypeDetail") else {
        return Ok(None);
    };
    let Some(pm_ent) = reflection_entity(s, "ParamMode") else {
        return Ok(None);
    };
    let Some(layout_ent) = reflection_entity(s, "EnumLayoutKind") else {
        return Ok(None);
    };
    // The reflection enums' headers must be resolved before their variants can be indexed (a program that never
    // names them would otherwise see `detail == .none` at compile time).
    for ent in [detail_ent, pm_ent, layout_ent] {
        if s.entities.header(ent).is_none() {
            let key = stages.key(UnitId::Entity(ent), EntityStage::Header);
            if stages.failed(key) {
                return Ok(None);
            }
            return Err(SizeStop::Wait(key));
        }
    }
    let ids = s.stores.identifiers();
    let intern = |name: &str| ids.intern(name);
    let wk = &s.well_known;
    let sizer = Sizer::eager(s, stages);

    let variant_of = |vname: &str, payload: CtValue| -> Option<CtValue> {
        let idx = enum_variant_index(s, detail_ent, vname)?;
        Some(CtValue::VariantOf {
            ty: detail_ent,
            index: idx,
            payload: std::sync::Arc::from([payload]),
        })
    };

    match s.types.get(target_ty).clone() {
        Type::Within { .. } => {
            if let Some((_, range, _)) = crate::types::ty::within_range(s, target_ty) {
                let rec = CtValue::Record(std::sync::Arc::from([
                    (intern("lo"), CtValue::Int(range.lo as i128)),
                    (intern("hi"), CtValue::Int(range.hi as i128)),
                ]));
                return Ok(variant_of("intRange", rec));
            }
            Ok(None)
        }
        Type::Ptr { pointee } => {
            let p = make_ti_ptr(pointee)?;
            Ok(variant_of("pointer", p))
        }
        Type::MemRef { elem, .. } => {
            let e = make_ti_ptr(elem)?;
            Ok(variant_of("slice", e))
        }
        Type::Array { elem, len } => {
            let n = match len {
                CtValue::Int(i) if i >= 0 => i,
                _ => 0,
            };
            let elem_ptr = make_ti_ptr(elem)?;
            let rec = CtValue::Record(std::sync::Arc::from([
                (intern("elem"), elem_ptr),
                (intern("len"), CtValue::Int(n)),
            ]));
            Ok(variant_of("array", rec))
        }
        Type::Tuple { elems, names } => {
            let offsets = sizer.tuple_offsets(target_ty);
            let k_name = intern("name");
            let k_type = intern("type");
            let k_offset = intern("offset");
            let k_mode = intern("mode");
            let k_is_private = intern("isPrivate");
            let k_is_pinned = intern("isPinned");
            let k_is_using = intern("isUsing");
            let k_index = intern("index");
            let mut members = Vec::with_capacity(elems.len());
            for (i, &et) in elems.iter().enumerate() {
                let off = offsets.as_ref().and_then(|o| o.get(i).copied()).unwrap_or(0);
                let fname = names
                    .get(i)
                    .map(|&id| ids.get(id).to_owned())
                    .unwrap_or_else(|| i.to_string());
                let fptr = make_ti_ptr(et)?;
                let pinned = crate::types::header::is_pinned(s, et);
                members.push(CtValue::Record(std::sync::Arc::from([
                    (k_name, CtValue::Bytes(Arc::from(fname.as_bytes()))),
                    (k_type, fptr),
                    (k_offset, CtValue::Int(i128::from(off))),
                    (k_mode, param_mode_variant(pm_ent, Mode::Move)),
                    (k_is_private, CtValue::Bool(false)),
                    (k_is_pinned, CtValue::Bool(pinned)),
                    (k_is_using, CtValue::Bool(false)),
                    (k_index, CtValue::Int(i as i128)),
                ])));
            }
            let rec = CtValue::Record(std::sync::Arc::from([
                (intern("members"), CtValue::Array(members.into())),
                (intern("isUnion"), CtValue::Bool(false)),
                (intern("isReordered"), CtValue::Bool(false)),
            ]));
            Ok(variant_of("record", rec))
        }
        Type::Fn { params, result, .. } => {
            let k_name = intern("name");
            let k_type = intern("type");
            let k_mode = intern("mode");
            let mut ps = Vec::with_capacity(params.len());
            for (i, &pt) in params.iter().enumerate() {
                let pname = format!("p{i}");
                let p_ptr = make_ti_ptr(pt)?;
                ps.push(CtValue::Record(std::sync::Arc::from([
                    (k_name, CtValue::Bytes(Arc::from(pname.as_bytes()))),
                    (k_type, p_ptr),
                    (k_mode, param_mode_variant(pm_ent, Mode::In)),
                ])));
            }
            let res_ptr = make_ti_ptr(result)?;
            let rec = CtValue::Record(std::sync::Arc::from([
                (intern("params"), CtValue::Array(ps.into())),
                (intern("result"), res_ptr),
                (intern("isUnsafe"), CtValue::Bool(false)),
                (intern("isVariadic"), CtValue::Bool(false)),
            ]));
            Ok(variant_of("function", rec))
        }
        Type::Nominal { entity, args } => {
            if Some(entity) == wk.ptr {
                if let Some(CtValue::Type(pointee)) = args.first() {
                    let p = make_ti_ptr(*pointee)?;
                    return Ok(variant_of("pointer", p));
                }
                return Ok(None);
            }
            if Some(entity) == wk.slice {
                if let Some(CtValue::Type(elem)) = args.first() {
                    let e = make_ti_ptr(*elem)?;
                    return Ok(variant_of("slice", e));
                }
                return Ok(None);
            }
            if Some(entity) == wk.fixed_array {
                if let (Some(CtValue::Type(elem)), Some(CtValue::Int(n))) = (args.first(), args.get(1)) {
                    let elem_ptr = make_ti_ptr(*elem)?;
                    let rec = CtValue::Record(std::sync::Arc::from([
                        (intern("elem"), elem_ptr),
                        (intern("len"), CtValue::Int(*n)),
                    ]));
                    return Ok(variant_of("array", rec));
                }
                return Ok(None);
            }
            if Some(entity) == wk.dyn_ty {
                let tr_name = match args.first() {
                    Some(CtValue::Type(t)) => crate::types::display::name(s, *t),
                    _ => String::new(),
                };
                return Ok(variant_of("dynTrait", CtValue::Bytes(Arc::from(tr_name.as_bytes()))));
            }
            let Some(header) = s.entities.header(entity) else {
                let key = stages.key(UnitId::Entity(entity), EntityStage::Header);
                if stages.failed(key) {
                    return Ok(None);
                }
                return Err(SizeStop::Wait(key));
            };
            let kind = s.entities.get(entity).kind;
            match (kind, header) {
                (EntityKind::Struct | EntityKind::Union, Header::Record(h)) => {
                    let c = &s.common;
                    if (!h.params.is_empty() && args.is_empty())
                        || h.variant == Some(c.comptime)
                        || h.variant == Some(c.opaque)
                    {
                        return Ok(None);
                    }
                    let resolved = match s.resolve_record_fields_cached(stages, entity, &args, h) {
                        Ok(f) => f,
                        Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                        Err(_) => return Ok(None),
                    };
                    let is_union = kind == EntityKind::Union;
                    let is_reordered = !is_union
                        && h.repr.contains(&c.reorder)
                        && !h.repr.contains(&c.c)
                        && !h.repr.contains(&c.transparent);
                    let offsets = if is_union || h.repr.contains(&c.transparent) || h.repr.contains(&c.packed) {
                        None
                    } else {
                        sizer.instance(entity, &args).ok().map(|l| l.offsets)
                    };
                    let k_name = intern("name");
                    let k_type = intern("type");
                    let k_offset = intern("offset");
                    let k_mode = intern("mode");
                    let k_is_private = intern("isPrivate");
                    let k_is_pinned = intern("isPinned");
                    let k_is_using = intern("isUsing");
                    let k_index = intern("index");
                    // (not a field of `Member`: what the compile-time methods find the declaration by)
                    let owner = crate::types::tags::fields_have_notes(s, entity)
                        .then(|| (intern(crate::types::tags::OWNER), CtValue::Int(entity.index() as i128)));
                    let mut members = Vec::with_capacity(resolved.len());
                    for (idx, f) in resolved.iter().enumerate() {
                        if f.compile_time {
                            continue;
                        }
                        let member_index = members.len() as i128;
                        let fty = crate::types::subst::subst(s, f.ty, entity, &args);
                        let off = offsets.as_ref().and_then(|o| o.get(idx).copied()).unwrap_or(0);
                        let fptr = make_ti_ptr(fty)?;
                        let is_priv = !matches!(f.visibility, CtVisibility::Public);
                        let is_pin = crate::types::header::is_pinned(s, fty);
                        let fname = ids.get(f.name);
                        let mut fields = vec![
                            (k_name, CtValue::Bytes(Arc::from(fname.as_bytes()))),
                            (k_type, fptr),
                            (k_offset, CtValue::Int(i128::from(off))),
                            (k_mode, param_mode_variant(pm_ent, f.mode)),
                            (k_is_private, CtValue::Bool(is_priv)),
                            (k_is_pinned, CtValue::Bool(is_pin)),
                            (k_is_using, CtValue::Bool(f.using)),
                            (k_index, CtValue::Int(member_index)),
                        ];
                        fields.extend(owner.clone());
                        members.push(CtValue::Record(fields.into()));
                    }
                    let rec = CtValue::Record(std::sync::Arc::from([
                        (intern("members"), CtValue::Array(members.into())),
                        (intern("isUnion"), CtValue::Bool(is_union)),
                        (intern("isReordered"), CtValue::Bool(is_reordered)),
                    ]));
                    Ok(variant_of("record", rec))
                }
                (EntityKind::Enum, Header::Enum(h)) => {
                    if !h.params.is_empty() && args.is_empty() {
                        return Ok(None);
                    }
                    let el = sizer.enum_layout(entity, &args)?;
                    let (tag_bits, has_niche) = match &el {
                        EnumLayout::Empty { .. } | EnumLayout::SingleVariant { .. } => (0u8, false),
                        EnumLayout::UnitTag { tag_bits, .. }
                        | EnumLayout::SingleDataTagged { tag_bits, .. }
                        | EnumLayout::Tagged { tag_bits, .. }
                        | EnumLayout::TaggedFlat { tag_bits, .. } => (*tag_bits as u8, false),
                        EnumLayout::Niche { .. } => (0u8, true),
                    };
                    // the order of `core.reflection.EnumLayoutKind`
                    let layout_index = match &el {
                        EnumLayout::Empty { .. } => 0,
                        EnumLayout::SingleVariant { .. } => 1,
                        EnumLayout::UnitTag { .. } => 2,
                        EnumLayout::Niche { .. } => 3,
                        EnumLayout::SingleDataTagged { .. } => 4,
                        EnumLayout::Tagged { .. } => 5,
                        EnumLayout::TaggedFlat { .. } => 6,
                    };
                    let has_payload = h.variants.iter().any(|v| !v.payload.is_empty());
                    let is_open = h.repr.contains(&s.common.open);
                    let k_name = intern("name");
                    let k_value = intern("value");
                    let k_payload = intern("payload");
                    let k_index = intern("index");
                    let k_is_unit = intern("isUnit");
                    let k_offsets = intern("payloadOffsets");
                    let k_niche_value = intern("nicheValue");
                    let k_has_niche_value = intern("hasNicheValue");
                    let payload_tys: Vec<Vec<TypeId>> = h
                        .variants
                        .iter()
                        .map(|v| v.payload.iter().map(|&pt| crate::types::subst::subst(s, pt, entity, &args)).collect())
                        .collect();
                    let desc = enum_desc(s, &sizer, &el, &payload_tys);
                    let mut vars = Vec::with_capacity(h.variants.len());
                    for (i, v) in h.variants.iter().enumerate() {
                        let disc = v.tag as i64;
                        let mut p_ptrs = Vec::with_capacity(v.payload.len());
                        for &pt in v.payload.iter() {
                            let sub_pt = crate::types::subst::subst(s, pt, entity, &args);
                            p_ptrs.push(make_ti_ptr(sub_pt)?);
                        }
                        let vname = ids.get(v.name);
                        vars.push(CtValue::Record(std::sync::Arc::from([
                            (k_name, CtValue::Bytes(Arc::from(vname.as_bytes()))),
                            (k_value, CtValue::Int(i128::from(disc))),
                            (k_payload, CtValue::Array(p_ptrs.into())),
                            (k_index, CtValue::Int(i as i128)),
                            (k_is_unit, CtValue::Bool(v.payload.is_empty())),
                            (
                                k_offsets,
                                CtValue::Array(desc.payload[i].iter().map(|&o| CtValue::Int(i128::from(o))).collect()),
                            ),
                            (k_niche_value, CtValue::Int(desc.niche_values[i].unwrap_or(0) as i128)),
                            (k_has_niche_value, CtValue::Bool(desc.niche_values[i].is_some())),
                        ])));
                    }
                    let rec = CtValue::Record(std::sync::Arc::from([
                        (intern("variants"), CtValue::Array(vars.into())),
                        (intern("tagBits"), CtValue::Int(i128::from(tag_bits))),
                        (intern("hasPayload"), CtValue::Bool(has_payload)),
                        (intern("isOpen"), CtValue::Bool(is_open)),
                        (intern("hasNiche"), CtValue::Bool(has_niche)),
                        (intern("layout"), CtValue::Variant { ty: layout_ent, index: layout_index }),
                        (intern("tag"), make_ti_ptr(crate::types::header::enum_tag_type(s, h))?),
                        (intern("raw"), make_ti_ptr(h.raw.unwrap_or_else(|| crate::types::header::enum_tag_type(s, h)))?),
                        (intern("tagOffset"), CtValue::Int(i128::from(desc.tag_offset))),
                        (intern("tagSize"), CtValue::Int(i128::from(desc.tag_size))),
                        (intern("niche"), {
                            let n = desc.niche.as_ref();
                            CtValue::Record(std::sync::Arc::from([
                                (intern("offset"), CtValue::Int(n.map_or(0, |n| i128::from(n.offset)))),
                                (intern("size"), CtValue::Int(n.map_or(0, |n| i128::from(n.size)))),
                                (intern("start"), CtValue::Int(n.map_or(0, |n| n.start as i128))),
                                (intern("count"), CtValue::Int(n.map_or(0, |n| n.count as i128))),
                                (intern("isPointer"), CtValue::Bool(n.is_some_and(|n| n.is_pointer))),
                                (intern("dataVariant"), CtValue::Int(n.map_or(0, |n| i128::from(n.data_variant)))),
                            ]))
                        }),
                    ]));
                    Ok(variant_of("variants", rec))
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Finds the automatic (non-explicit) `@drop` method entity on nominal type `entity`, if any.
/// Reads pre-indexed `Scope::drop_members` (O(1) empty bailout for >95% of files; zero CST parsing).
pub(super) fn find_drop_method(
    s: &Session,
    stages: &Stages,
    entity: EntityId,
) -> Result<Option<EntityId>, SizeStop> {
    let file = s.entities.get(entity).file;
    let Some(scope) = s.sources.get(file).scope.get() else {
        return Ok(None);
    };
    let drops = scope.drop_members();
    if drops.is_empty() {
        return Ok(None);
    }
    for &(ext, drop_fn, _, is_explicit) in drops {
        if is_explicit {
            continue;
        }
        let header = match s.entities.header(ext) {
            Some(h) => h,
            None => {
                let key = stages.key(UnitId::Entity(ext), EntityStage::Header);
                if stages.failed(key) {
                    continue;
                }
                return Err(SizeStop::Wait(key));
            }
        };
        if let Header::Extension { target, .. } = header
            && matches!(s.types.get(*target), Type::Nominal { entity: te, .. } if *te == entity)
        {
            return Ok(Some(drop_fn));
        }
    }
    Ok(None)
}

/// Builds a `CtValue::Record` representing `core.reflection.Member` for the leaf field targeted by a
/// `CtKeyPath::Field` (walking nested steps through structs/tuples to the leaf enclosing record).
pub(crate) fn build_keypath_member_ct<F>(
    s: &Session,
    stages: &Stages,
    kp: &crate::comptime::value::CtKeyPath,
    mut make_ti_ptr: F,
) -> Result<Option<CtValue>, SizeStop>
where
    F: FnMut(TypeId) -> Result<CtValue, SizeStop>,
{
    use crate::comptime::value::{CtKeyPath, KeyPathStep};

    let CtKeyPath::Field { root, steps, .. } = kp else {
        return Ok(None);
    };
    let Some((leaf, prefix)) = steps.split_last() else {
        return Ok(None);
    };
    let Some(pm_ent) = reflection_entity(s, "ParamMode") else {
        return Ok(None);
    };
    if s.entities.header(pm_ent).is_none() {
        let key = stages.key(UnitId::Entity(pm_ent), EntityStage::Header);
        if stages.failed(key) {
            return Ok(None);
        }
        return Err(SizeStop::Wait(key));
    }

    let ids = s.stores.identifiers();
    let intern = |name: &str| ids.intern(name);
    let c = &s.common;
    let sizer = Sizer::eager(s, stages);

    // Walk prefix steps from `root` to the leaf enclosing container type.
    let mut cur = *root;
    for step in prefix {
        match (s.types.get(cur).clone(), step) {
            (Type::Tuple { elems, .. }, KeyPathStep::TupleIndex(idx)) => {
                let Some(&next) = elems.get(*idx as usize) else {
                    return Ok(None);
                };
                cur = next;
            }
            (Type::Tuple { elems, names }, KeyPathStep::Field(name)) => {
                let Some(pos) = names.iter().position(|n| n == name) else {
                    return Ok(None);
                };
                let Some(&next) = elems.get(pos) else {
                    return Ok(None);
                };
                cur = next;
            }
            (Type::Nominal { entity, args }, KeyPathStep::Field(name)) => {
                let Some(Header::Record(h)) = s.entities.header(entity) else {
                    return Ok(None);
                };
                let resolved = match s.resolve_record_fields_cached(stages, entity, &args, h) {
                    Ok(f) => f,
                    Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                    Err(_) => return Ok(None),
                };
                let Some(f) = resolved.iter().find(|f| !f.compile_time && f.name == *name) else {
                    return Ok(None);
                };
                cur = crate::types::subst::subst(s, f.ty, entity, &args);
            }
            (Type::Nominal { entity, args }, KeyPathStep::TupleIndex(idx)) => {
                let Some(Header::Record(h)) = s.entities.header(entity) else {
                    return Ok(None);
                };
                let resolved = match s.resolve_record_fields_cached(stages, entity, &args, h) {
                    Ok(f) => f,
                    Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                    Err(_) => return Ok(None),
                };
                let Some(f) = resolved.iter().filter(|f| !f.compile_time).nth(*idx as usize) else {
                    return Ok(None);
                };
                cur = crate::types::subst::subst(s, f.ty, entity, &args);
            }
            _ => return Ok(None),
        }
    }

    let k_name = intern("name");
    let k_type = intern("type");
    let k_offset = intern("offset");
    let k_mode = intern("mode");
    let k_is_private = intern("isPrivate");
    let k_is_pinned = intern("isPinned");
    let k_is_using = intern("isUsing");
    let k_index = intern("index");

    match s.types.get(cur).clone() {
        Type::Tuple { elems, names } => {
            let pos = match leaf {
                KeyPathStep::TupleIndex(i) => *i as usize,
                KeyPathStep::Field(name) => {
                    let Some(p) = names.iter().position(|n| n == name) else {
                        return Ok(None);
                    };
                    p
                }
            };
            let Some(&et) = elems.get(pos) else {
                return Ok(None);
            };
            let offsets = sizer.tuple_offsets(cur);
            let off = offsets.as_ref().and_then(|o| o.get(pos).copied()).unwrap_or(0);
            let fname = names
                .get(pos)
                .map(|&id| ids.get(id).to_owned())
                .unwrap_or_else(|| pos.to_string());
            let fptr = make_ti_ptr(et)?;
            let pinned = crate::types::header::is_pinned(s, et);
            Ok(Some(CtValue::Record(Arc::from([
                (k_name, CtValue::Bytes(Arc::from(fname.as_bytes()))),
                (k_type, fptr),
                (k_offset, CtValue::Int(i128::from(off))),
                (k_mode, param_mode_variant(pm_ent, Mode::Move)),
                (k_is_private, CtValue::Bool(false)),
                (k_is_pinned, CtValue::Bool(pinned)),
                (k_is_using, CtValue::Bool(false)),
                (k_index, CtValue::Int(pos as i128)),
            ]))))
        }
        Type::Nominal { entity, args } => {
            let kind = s.entities.get(entity).kind;
            let Some(Header::Record(h)) = s.entities.header(entity) else {
                return Ok(None);
            };
            if !h.params.is_empty() && args.is_empty() {
                return Ok(None);
            }
            let resolved = match s.resolve_record_fields_cached(stages, entity, &args, h) {
                Ok(f) => f,
                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                Err(_) => return Ok(None),
            };
            let is_union = kind == EntityKind::Union;
            let offsets = if is_union || h.repr.contains(&c.transparent) || h.repr.contains(&c.packed) {
                None
            } else {
                sizer.instance(entity, &args).ok().map(|l| l.offsets)
            };
            let owner = crate::types::tags::fields_have_notes(s, entity)
                .then(|| (intern(crate::types::tags::OWNER), CtValue::Int(entity.index() as i128)));
            let mut member_index = 0i128;
            for (idx, f) in resolved.iter().enumerate() {
                if f.compile_time {
                    continue;
                }
                let matched = match leaf {
                    KeyPathStep::Field(name) => f.name == *name,
                    KeyPathStep::TupleIndex(i) => member_index == i128::from(*i),
                };
                if matched {
                    let fty = crate::types::subst::subst(s, f.ty, entity, &args);
                    let off = offsets.as_ref().and_then(|o| o.get(idx).copied()).unwrap_or(0);
                    let fptr = make_ti_ptr(fty)?;
                    let is_priv = !matches!(f.visibility, CtVisibility::Public);
                    let is_pin = crate::types::header::is_pinned(s, fty);
                    let fname = ids.get(f.name);
                    let mut fields = vec![
                        (k_name, CtValue::Bytes(Arc::from(fname.as_bytes()))),
                        (k_type, fptr),
                        (k_offset, CtValue::Int(i128::from(off))),
                        (k_mode, param_mode_variant(pm_ent, f.mode)),
                        (k_is_private, CtValue::Bool(is_priv)),
                        (k_is_pinned, CtValue::Bool(is_pin)),
                        (k_is_using, CtValue::Bool(f.using)),
                        (k_index, CtValue::Int(member_index)),
                    ];
                    fields.extend(owner);
                    return Ok(Some(CtValue::Record(fields.into())));
                }
                member_index += 1;
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Planned recursive drop-glue function `@name(%ptr: !llvm.ptr) -> ()` emitted at module end.
pub(super) struct DropGluePlan {
    pub(super) name: String,
    pub(super) kind: DropGlueKind,
}

/// Strategy for lowering a type's recursive drop glue.
pub(super) enum DropGlueKind {
    /// Calls optional nominal `@drop` first, then drops owned droppable fields (in reverse order) at byte offsets.
    Fields {
        own_drop: Option<(String, bool, Option<Ty>)>,
        fields: Vec<(u64, String)>,
    },
    /// A `fn` value: calls the drop function its environment carries, when it has one.
    Closure,
    /// A `some fn` value: drops the captures it holds by value, by their field in its environment.
    SomeFn { env_ty: Ty, fields: Vec<(usize, String)> },
    /// Drops each element `0..len` of an array or `FixedArray(T, N)`.
    Array {
        len: u64,
        elem_ir: Option<Ty>,
        elem_glue: String,
    },
    /// Calls optional nominal `@drop` first, then dispatches on active variant and drops its droppable payloads.
    Enum {
        own_drop: Option<(String, bool, Option<Ty>)>,
        enum_ty: TypeId,
        enum_ir: Option<Ty>,
        /// `(variant_index, Vec<(field_idx, field_dark_ty, field_ir, field_glue_sym)>)`
        variants: Vec<(u32, Vec<(u32, TypeId, Option<Ty>, String)>)>,
    },
}

fn emit_own_drop_call(b: &mut Builder, ptr: Value, own_drop: &(String, bool, Option<Ty>)) {
    let (sym, by_ptr, ir_ty) = own_drop;
    match ir_ty {
        None => {
            b.op("func.call").attr("callee", Attr::sym(sym)).build();
        }
        Some(_) if *by_ptr => {
            b.op("func.call").attr("callee", Attr::sym(sym)).operand(ptr).build();
        }
        Some(ty) => {
            let val = b
                .op("llvm.load")
                .operand(ptr)
                .result(*ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);
            b.op("func.call").attr("callee", Attr::sym(sym)).operand(val).build();
        }
    }
}

fn load_ptr(b: &mut Builder, from: Value) -> Value {
    let ptr_ty = b.ptr();
    b.op("llvm.load").operand(from).result(ptr_ty).build().iter().next().copied().unwrap_or(Value::POISON)
}

fn not_null(b: &mut Builder, ptr: Value) -> Value {
    let ptr_ty = b.ptr();
    let null = b.op("llvm.mlir.zero").result(ptr_ty).build().iter().next().copied().unwrap_or(Value::POISON);
    let (i1_ty, i64_ty) = (b.i1(), b.i64());
    // `LLVM ICmpPredicate` 1 = ne
    b.op("llvm.icmp")
        .operand(ptr)
        .operand(null)
        .result(i1_ty)
        .attr("predicate", dark_lang_dil::builder::prelude::Attr::TypedInt(1i64.into(), i64_ty))
        .build()
        .iter()
        .next()
        .copied()
        .unwrap_or(Value::POISON)
}

pub(super) fn emit_byte_gep_to(b: &mut Builder, base_ptr: Value, off: u64) -> Value {
    emit_byte_gep(b, base_ptr, off)
}

fn emit_byte_gep(b: &mut Builder, base_ptr: Value, off: u64) -> Value {
    if off == 0 {
        return base_ptr;
    }
    let ptr_ty = b.ptr();
    let i8_ty = b.i8();
    if let Ok(off_i32) = i32::try_from(off) {
        return b
            .op("llvm.getelementptr")
            .operand(base_ptr)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(i8_ty))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(off_i32).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(Value::POISON);
    }
    let off_val = b.const_int(b.i64(), off as i128);
    b.op("llvm.getelementptr")
        .operand(base_ptr)
        .operand(off_val)
        .result(ptr_ty)
        .attr("elem_type", Attr::ty(i8_ty))
        .attr("inbounds", Attr::unit())
        .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
        .build()
        .iter()
        .next()
        .copied()
        .unwrap_or(Value::POISON)
}

/// Emits `@sym(%v: ty)`, which puts `%v` in a place of its own and drops it there with `glue`.
pub(super) fn emit_value_drop(b: &mut Builder, sym: &str, glue: &str, ty: Ty) {
    let ptr_ty = b.ptr();
    let mut f = b.func(sym);
    f.private().args(&[("v", ty)]).returns(&[]).attr("inline", Attr::unit());
    f.define(|b, values| {
        let value = values[0];
        let one = b.const_int(b.i64(), 1);
        let place = b.op("llvm.alloca").operand(one).attr("elem_type", Attr::ty(ty)).result(ptr_ty).build();
        let place = place.iter().next().copied().unwrap_or(Value::POISON);
        b.op("llvm.store").operand(value).operand(place).build();
        b.op("func.call").attr("callee", Attr::sym(glue)).operand(place).build();
        Values::new()
    });
}

/// Emits one planned recursive drop-glue function `@plan.name(%ptr: !llvm.ptr) -> ()` into `b`.
pub(super) fn emit_drop_glue(
    s: &Session,
    stages: &Stages,
    lw: &mut Lowerer,
    b: &mut Builder,
    plan: &DropGluePlan,
) -> Result<(), String> {
    let ptr_ty = b.ptr();
    let mut failed: Option<String> = None;
    let mut f = b.func(&plan.name);
    f.private()
        .args(&[("ptr", ptr_ty)])
        .returns(&[])
        .attr("inline", Attr::unit())
        // dropping writes the value: nothing may hold a loan of it
        .attr("arg_attrs", Attr::List(vec![Attr::dict(vec![("mut", Attr::Unit)])]));
    f.define(|b, values| {
        let ptr = values[0];
        match &plan.kind {
            DropGlueKind::Fields { own_drop, fields } => {
                if let Some(od) = own_drop {
                    emit_own_drop_call(b, ptr, od);
                }
                for (off, glue_sym) in fields.iter().rev() {
                    let fptr = emit_byte_gep(b, ptr, *off);
                    b.op("func.call").attr("callee", Attr::sym(glue_sym)).operand(fptr).build();
                }
            }
            DropGlueKind::Closure => {
                // `{ fn, env }`: a captured environment starts with what drops it, null when there is nothing to do;
                // bit 0 set (`addr & 1 == 1`) means a tagged inline small capture (no heap/stack block to drop).
                let slot = emit_byte_gep(b, ptr, 8);
                let env = load_ptr(b, slot);
                let done = b.block(&[]);
                let captured = b.block(&[]);
                let i64_ty = b.i64();
                let addr = b
                    .op("llvm.ptrtoint")
                    .operand(env)
                    .result(i64_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                let zero = b.const_int(i64_ty, 0);
                let one = b.const_int(i64_ty, 1);
                let nz = b.cmpi(IntPredicate::Ne, addr, zero);
                let tag = b.andi(addr, one);
                let untagged = b.cmpi(IntPredicate::Eq, tag, zero);
                let given = b.andi(nz, untagged);
                b.cond_br(given, (captured, &[]), (done, &[]));
                b.at(captured);
                let hook = load_ptr(b, env);
                let call = b.block(&[]);
                let owns = not_null(b, hook);
                b.cond_br(owns, (call, &[]), (done, &[]));
                b.at(call);
                let hook_ty = b.func_type(&[ptr_ty], &[]);
                let callee = b
                    .op("builtin.unrealized_conversion_cast")
                    .operand(hook)
                    .result(hook_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                b.op("func.call_indirect").operand(callee).operand(env).attr("env_drop", Attr::unit()).build();
                b.br(done, &[]);
                b.at(done);
            }
            DropGlueKind::SomeFn { env_ty, fields } => {
                let offsets = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), s.vm.context(), env_ty.ir());
                for (field, glue) in fields.iter().rev() {
                    let at = offsets.as_ref().and_then(|o| o.get(*field).copied()).unwrap_or(0);
                    let held = emit_byte_gep(b, ptr, at);
                    b.op("func.call").attr("callee", Attr::sym(glue)).operand(held).build();
                }
            }
            DropGlueKind::Array { len, elem_ir, elem_glue } => {
                let lo = b.const_index(0);
                let hi = b.const_index(*len as i64);
                let step = b.const_index(1);
                let elem_ir = *elem_ir;
                b.for_loop(lo, hi, step, &[], |b, iv, _| {
                    let eptr = match elem_ir {
                        Some(et) => {
                            let i64_ty = b.i64();
                            let idx_i64 = b.index_cast(iv, i64_ty);
                            b.op("llvm.getelementptr")
                                .operand(ptr)
                                .operand(idx_i64)
                                .result(ptr_ty)
                                .attr("elem_type", Attr::ty(et))
                                .attr("inbounds", Attr::unit())
                                .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
                                .build()
                                .iter()
                                .next()
                                .copied()
                                .unwrap_or(Value::POISON)
                        }
                        None => ptr,
                    };
                    b.op("func.call").attr("callee", Attr::sym(elem_glue)).operand(eptr).build();
                    Values::new()
                });
            }
            DropGlueKind::Enum { own_drop, enum_ty, enum_ir, variants } => {
                if let Some(od) = own_drop {
                    emit_own_drop_call(b, ptr, od);
                }
                if !variants.is_empty() {
                    match *enum_ir {
                        None => {
                            for (_, pfields) in variants {
                                for (_, _, _, fg) in pfields.iter().rev() {
                                    b.op("func.call").attr("callee", Attr::sym(fg)).operand(ptr).build();
                                }
                            }
                        }
                        Some(ir_ty) => {
                            // Use a minimal `FnCx` to reuse `ensure_enum_scratch`, `is_variant`, and `payload`
                            // across all 6 `EnumLayout` strategies (`Niche`, `Tagged`, `TaggedFlat`, etc.).
                            let empty_h = crate::types::header::FnHeader::default();
                            let empty_inst = Instance {
                                f: EntityId::INVALID,
                                binders: Box::new([]),
                                const_binders: Box::new([]),
                                ext: Box::new([]),
                            };
                            let file = match s.types.get(*enum_ty) {
                                Type::Nominal { entity, .. } => s.entities.get(*entity).file,
                                _ => crate::ids::FileId::new(0),
                            };
                            let mut fx = FnCx {
                                s,
                                stages,
                                file,
                                tree: s.sources.tree(file),
                                tokens: s.sources.lexed(file),
                                h: &empty_h,
                                inst: &empty_inst,
                                me: EntityId::INVALID,
                                ext: None,
                                sym_name: &plan.name,
                                is_closure: false,
                                in_generator_step: false,
                                comptime_vm: lw.reuse,
                                dil_generic_params: smallvec::SmallVec::new(),
                                dil_value_params: smallvec::SmallVec::new(),
                                dil_unsigned_mask: 0,
                                closure_param_by_ptr: None,
                                closure_moves: 0,
                                restore: None,
                                core: &super::EMPTY,
                                params: Vec::new(),
                                slots: Vec::new(),
                                drop_flags: dark_lang_adt::map::FastMap::default(),
                                param_drop_slots: dark_lang_adt::map::FastMap::default(),
                                iter_arg_locals: smallvec::SmallVec::new(),
                                has_mem_slots: false,
                                loops: dark_lang_adt::map::FastMap::default(),
                                single_block: false,
                                top: true,
                                ivs: dark_lang_adt::map::FastMap::default(),
                                affine_ivs: dark_lang_adt::map::FastSet::default(),
                                affine_depth: 0,
                                entry_block: Some(b.current_block()),
                                affine_preheader: None,
                                top_locals: dark_lang_adt::map::FastSet::default(),
                                scratch: dark_lang_adt::map::FastMap::default(),
                                last_loc: NodeId::INVALID,
                                last_exp_loc: None,
                            };
                            if let Err(e) = fx.ensure_enum_scratch(lw, b, NodeId::INVALID, *enum_ty) {
                                failed = Some(e);
                            } else {
                                // Pre-allocate one scratch alloca per distinct payload IR type in entry block.
                                let i64_ty = b.i64();
                                let one = b.const_int(i64_ty, 1);
                                let mut field_slots: dark_lang_adt::map::FastMap<Ty, Value> =
                                    dark_lang_adt::map::FastMap::default();
                                for (_, pfields) in variants {
                                    for &(_, _, fir, _) in pfields {
                                        if let Some(ft) = fir
                                            && !field_slots.contains_key(&ft)
                                        {
                                            let slot = b
                                                .op("llvm.alloca")
                                                .operand(one)
                                                .attr("elem_type", Attr::ty(ft))
                                                .result(ptr_ty)
                                                .build()
                                                .iter()
                                                .next()
                                                .copied()
                                                .unwrap_or(Value::POISON);
                                            field_slots.insert(ft, slot);
                                        }
                                    }
                                }
                                let val = b
                                    .op("llvm.load")
                                    .operand(ptr)
                                    .result(ir_ty)
                                    .build()
                                    .iter()
                                    .next()
                                    .copied()
                                    .unwrap_or(Value::POISON);
                                for (vi, pfields) in variants {
                                    match fx.is_variant(lw, b, NodeId::INVALID, *enum_ty, val, *vi) {
                                        Ok(cond) => {
                                            let then_b = b.block(&[]);
                                            let next_b = b.block(&[]);
                                            b.cond_br(cond, (then_b, &[]), (next_b, &[]));
                                            b.at(then_b);
                                            for &(fi, fty, fir, ref fg) in pfields.iter().rev() {
                                                match fir {
                                                    Some(ft) => {
                                                        match fx.payload(lw, b, NodeId::INVALID, *enum_ty, val, *vi, fi, fty) {
                                                            Ok(Some(pv)) => {
                                                                let slot = field_slots[&ft];
                                                                b.op("llvm.store").operand(pv).operand(slot).build();
                                                                b.op("func.call")
                                                                    .attr("callee", Attr::sym(fg))
                                                                    .operand(slot)
                                                                    .build();
                                                            }
                                                            Ok(None) => {
                                                                b.op("func.call")
                                                                    .attr("callee", Attr::sym(fg))
                                                                    .operand(ptr)
                                                                    .build();
                                                            }
                                                            Err(e) => {
                                                                failed = Some(e);
                                                                break;
                                                            }
                                                        }
                                                    }
                                                    None => {
                                                        b.op("func.call")
                                                            .attr("callee", Attr::sym(fg))
                                                            .operand(ptr)
                                                            .build();
                                                    }
                                                }
                                            }
                                            if !b.is_terminated() {
                                                b.ret(&[]);
                                            }
                                            b.at(next_b);
                                        }
                                        Err(e) => {
                                            failed = Some(e);
                                            break;
                                        }
                                    }
                                    if failed.is_some() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        b.ret(&[]);
        Values::new()
    });
    if let Some(e) = failed {
        return Err(e);
    }
    Ok(())
}

impl<'a> FnCx<'a> {
    /// Resolves a nominal type's own automatic `@drop` method to `(symbol, receiver_by_ptr, concrete_ir, uses_c_abi)`.
    fn resolve_own_drop(
        &mut self,
        lw: &mut Lowerer,
        at: NodeId,
        target_ty: TypeId,
        entity: EntityId,
        args: &[CtValue],
    ) -> Result<Option<(String, bool, Option<Ty>, bool)>, String> {
        let drop_fn = match find_drop_method(self.s, self.stages, entity) {
            Ok(Some(f)) => f,
            Ok(None) => return Ok(None),
            Err(SizeStop::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
            Err(_) => return Ok(None),
        };
        let Some(Header::Function(drop_h)) = self.s.entities.header(drop_fn) else {
            let k = self.stages.key(UnitId::Entity(drop_fn), EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        };
        let receiver_mode = drop_h.params.first().map_or(Mode::Move, |p| p.mode);
        let receiver_by_ptr =
            super::types::param_mode_by_ptr(self.s, self.stages, drop_h, receiver_mode, target_ty, self.comptime_vm);
        let inst = Instance {
            f: drop_fn,
            binders: Box::new([]),
            const_binders: Box::new([]),
            ext: args.to_vec().into_boxed_slice(),
        };
        let target_symbol = lw.name(self.s, inst)?;
        lw.private_fns.insert(target_symbol.clone());
        let concrete_ir = self.ir(lw, at, target_ty)?;
        Ok(Some((target_symbol, receiver_by_ptr, concrete_ir, FnCx::uses_c_abi(drop_h))))
    }

    /// Interns (or looks up) the recursive drop-glue function `@sym(%ptr: !llvm.ptr) -> ()` for `target_ty`.
    /// Returns `Ok(None)` when `target_ty` does not need drop.
    pub(super) fn intern_drop_glue(
        &mut self,
        lw: &mut Lowerer,
        at: NodeId,
        target_ty: TypeId,
    ) -> Result<Option<String>, String> {
        let target_ty = self.concrete(target_ty);
        if let Some(cached) = lw.drop_glues.get(&target_ty) {
            return Ok(cached.clone());
        }
        match self.sizer(lw).needs_drop(target_ty) {
            Ok(false) => {
                lw.drop_glues.insert(target_ty, None);
                return Ok(None);
            }
            Ok(true) => {}
            Err(SizeStop::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
            Err(_) => {
                lw.drop_glues.insert(target_ty, None);
                return Ok(None);
            }
        }
        let alloc_sym = |lw: &mut Lowerer| {
            let id = lw.next_drop_glue;
            lw.next_drop_glue += 1;
            format!("drop_glue${}${id}", lw.module)
        };
        match self.s.types.get(target_ty).clone() {
            Type::Array { elem, len: CtValue::Int(n) } => {
                if n <= 0 {
                    lw.drop_glues.insert(target_ty, None);
                    return Ok(None);
                }
                let sym = alloc_sym(lw);
                lw.drop_glues.insert(target_ty, Some(sym.clone()));
                let elem_glue = match self.intern_drop_glue(lw, at, elem) {
                    Ok(Some(g)) => g,
                    Ok(None) => {
                        lw.drop_glues.insert(target_ty, None);
                        return Ok(None);
                    }
                    Err(e) => {
                        lw.drop_glues.remove(&target_ty);
                        return Err(e);
                    }
                };
                let elem_ir = match self.ir(lw, at, elem) {
                    Ok(ir) => ir,
                    Err(e) => {
                        lw.drop_glues.remove(&target_ty);
                        return Err(e);
                    }
                };
                lw.pending_drop_glues.push(DropGluePlan {
                    name: sym.clone(),
                    kind: DropGlueKind::Array { len: n as u64, elem_ir, elem_glue },
                });
                Ok(Some(sym))
            }
            Type::Fn { thin: false, contextless: false, .. } => {
                let sym = alloc_sym(lw);
                lw.drop_glues.insert(target_ty, Some(sym.clone()));
                lw.pending_drop_glues.push(DropGluePlan { name: sym.clone(), kind: DropGlueKind::Closure });
                Ok(Some(sym))
            }
            Type::SomeFn { .. } => {
                // the value is the environment itself: what it holds by value is dropped with it. (The fields are those of
                // the struct the closure was made as, so they are taken from where that is worked out.)
                let layout = lw.resolve_some_fn(self.s, self.stages, target_ty)?;
                let mut fields = Vec::new();
                for &(field, ty) in &layout.owned {
                    if let Some(glue) = self.intern_drop_glue(lw, at, ty)? {
                        fields.push((field, glue));
                    }
                }
                let Some(env_ty) = layout.env_ty.filter(|_| !fields.is_empty()) else {
                    lw.drop_glues.insert(target_ty, None);
                    return Ok(None);
                };
                let sym = alloc_sym(lw);
                lw.drop_glues.insert(target_ty, Some(sym.clone()));
                lw.pending_drop_glues.push(DropGluePlan { name: sym.clone(), kind: DropGlueKind::SomeFn { env_ty, fields } });
                Ok(Some(sym))
            }
            Type::Tuple { elems, .. } => {
                let sym = alloc_sym(lw);
                lw.drop_glues.insert(target_ty, Some(sym.clone()));
                let offsets = self.sizer(lw).tuple_offsets(target_ty);
                let mut fields = Vec::new();
                for (i, &ety) in elems.iter().enumerate() {
                    match self.intern_drop_glue(lw, at, ety) {
                        Ok(Some(fg)) => {
                            let off = offsets.as_ref().and_then(|o| o.get(i).copied()).unwrap_or(0);
                            fields.push((off, fg));
                        }
                        Ok(None) => {}
                        Err(e) => {
                            lw.drop_glues.remove(&target_ty);
                            return Err(e);
                        }
                    }
                }
                if fields.is_empty() {
                    lw.drop_glues.insert(target_ty, None);
                    return Ok(None);
                }
                lw.pending_drop_glues.push(DropGluePlan {
                    name: sym.clone(),
                    kind: DropGlueKind::Fields { own_drop: None, fields },
                });
                Ok(Some(sym))
            }
            Type::Nominal { entity, args } => {
                if Some(entity) == self.s.well_known.fixed_array {
                    let (Some(CtValue::Type(elem)), Some(CtValue::Int(n))) = (args.first(), args.get(1)) else {
                        lw.drop_glues.insert(target_ty, None);
                        return Ok(None);
                    };
                    if *n <= 0 {
                        lw.drop_glues.insert(target_ty, None);
                        return Ok(None);
                    }
                    let sym = alloc_sym(lw);
                    lw.drop_glues.insert(target_ty, Some(sym.clone()));
                    let elem_glue = match self.intern_drop_glue(lw, at, *elem) {
                        Ok(Some(g)) => g,
                        Ok(None) => {
                            lw.drop_glues.insert(target_ty, None);
                            return Ok(None);
                        }
                        Err(e) => {
                            lw.drop_glues.remove(&target_ty);
                            return Err(e);
                        }
                    };
                    let elem_ir = match self.ir(lw, at, *elem) {
                        Ok(ir) => ir,
                        Err(e) => {
                            lw.drop_glues.remove(&target_ty);
                            return Err(e);
                        }
                    };
                    lw.pending_drop_glues.push(DropGluePlan {
                        name: sym.clone(),
                        kind: DropGlueKind::Array { len: *n as u64, elem_ir, elem_glue },
                    });
                    return Ok(Some(sym));
                }
                let own_drop_full = self.resolve_own_drop(lw, at, target_ty, entity, &args)?;
                let kind = self.s.entities.get(entity).kind;
                let Some(header) = self.s.entities.header(entity) else {
                    let k = self.stages.key(UnitId::Entity(entity), EntityStage::Header);
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(format!("waits on {k:?}"));
                };
                match (kind, header) {
                    (EntityKind::Struct, Header::Record(h)) => {
                        let resolved = match self.s.resolve_record_fields_cached(self.stages, entity, &args, h) {
                            Ok(f) => f,
                            Err(crate::comptime::fold::Stop::Wait(k)) => {
                                if !lw.need.contains(&k) {
                                    lw.need.push(k);
                                }
                                return Err(format!("waits on {k:?}"));
                            }
                            Err(_) => {
                                lw.drop_glues.insert(target_ty, None);
                                return Ok(None);
                            }
                        };
                        let sym = alloc_sym(lw);
                        lw.drop_glues.insert(target_ty, Some(sym.clone()));
                        let c = &self.s.common;
                        let offsets = if h.repr.contains(&c.transparent) || h.repr.contains(&c.packed) {
                            None
                        } else {
                            self.sizer(lw).instance(entity, &args).ok().map(|l| l.offsets)
                        };
                        let mut fields = Vec::new();
                        for (idx, f) in resolved.iter().enumerate() {
                            if f.compile_time || f.mode != Mode::Default {
                                continue;
                            }
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                            match self.intern_drop_glue(lw, at, fty) {
                                Ok(Some(fg)) => {
                                    let off = offsets.as_ref().and_then(|o| o.get(idx).copied()).unwrap_or(0);
                                    fields.push((off, fg));
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    lw.drop_glues.remove(&target_ty);
                                    return Err(e);
                                }
                            }
                        }
                        // Direct fast path: nominal `@drop` already has `(!llvm.ptr) -> ()` ABI and no droppable fields.
                        if fields.is_empty()
                            && let Some((ref target_sym, true, Some(_), false)) = own_drop_full
                        {
                            lw.drop_glues.insert(target_ty, Some(target_sym.clone()));
                            return Ok(Some(target_sym.clone()));
                        }
                        if own_drop_full.is_none() && fields.is_empty() {
                            lw.drop_glues.insert(target_ty, None);
                            return Ok(None);
                        }
                        let own_drop = own_drop_full.map(|(s, p, ir, _)| (s, p, ir));
                        lw.pending_drop_glues.push(DropGluePlan {
                            name: sym.clone(),
                            kind: DropGlueKind::Fields { own_drop, fields },
                        });
                        Ok(Some(sym))
                    }
                    (EntityKind::Enum, Header::Enum(h)) => {
                        let sym = alloc_sym(lw);
                        lw.drop_glues.insert(target_ty, Some(sym.clone()));
                        let mut variants = Vec::new();
                        for (vi, v) in h.variants.iter().enumerate() {
                            let mut pfields = Vec::new();
                            for (fi, &pty_raw) in v.payload.iter().enumerate() {
                                let pty = crate::types::subst::subst(self.s, pty_raw, entity, &args);
                                match self.intern_drop_glue(lw, at, pty) {
                                    Ok(Some(pg)) => {
                                        let fir = match self.ir(lw, at, pty) {
                                            Ok(ir) => ir,
                                            Err(e) => {
                                                lw.drop_glues.remove(&target_ty);
                                                return Err(e);
                                            }
                                        };
                                        pfields.push((fi as u32, pty, fir, pg));
                                    }
                                    Ok(None) => {}
                                    Err(e) => {
                                        lw.drop_glues.remove(&target_ty);
                                        return Err(e);
                                    }
                                }
                            }
                            if !pfields.is_empty() {
                                variants.push((vi as u32, pfields));
                            }
                        }
                        if variants.is_empty()
                            && let Some((ref target_sym, true, Some(_), false)) = own_drop_full
                        {
                            lw.drop_glues.insert(target_ty, Some(target_sym.clone()));
                            return Ok(Some(target_sym.clone()));
                        }
                        if own_drop_full.is_none() && variants.is_empty() {
                            lw.drop_glues.insert(target_ty, None);
                            return Ok(None);
                        }
                        let enum_ir = match self.ir(lw, at, target_ty) {
                            Ok(ir) => ir,
                            Err(e) => {
                                lw.drop_glues.remove(&target_ty);
                                return Err(e);
                            }
                        };
                        let own_drop = own_drop_full.map(|(s, p, ir, _)| (s, p, ir));
                        lw.pending_drop_glues.push(DropGluePlan {
                            name: sym.clone(),
                            kind: DropGlueKind::Enum { own_drop, enum_ty: target_ty, enum_ir, variants },
                        });
                        Ok(Some(sym))
                    }
                    _ => {
                        let Some((target_sym, by_ptr, ir_ty, is_c_abi)) = own_drop_full else {
                            lw.drop_glues.insert(target_ty, None);
                            return Ok(None);
                        };
                        if by_ptr && ir_ty.is_some() && !is_c_abi {
                            lw.drop_glues.insert(target_ty, Some(target_sym.clone()));
                            return Ok(Some(target_sym));
                        }
                        let sym = alloc_sym(lw);
                        lw.drop_glues.insert(target_ty, Some(sym.clone()));
                        lw.pending_drop_glues.push(DropGluePlan {
                            name: sym.clone(),
                            kind: DropGlueKind::Fields {
                                own_drop: Some((target_sym, by_ptr, ir_ty)),
                                fields: Vec::new(),
                            },
                        });
                        Ok(Some(sym))
                    }
                }
            }
            _ => {
                lw.drop_glues.insert(target_ty, None);
                Ok(None)
            }
        }
    }

    /// Interns (or looks up) the thin type-erased drop glue (`(!llvm.ptr) -> ()`) for `target_ty`,
    /// returning `Some(symbol)` when `target_ty` needs drop (nominal `@drop` or recursive drop glue).
    pub(super) fn intern_drop_thunk(
        &mut self,
        lw: &mut Lowerer,
        at: NodeId,
        target_ty: TypeId,
    ) -> Result<Option<String>, String> {
        let target_ty = self.concrete(target_ty);
        if let Some(sym) = lw.drop_thunks.get(&target_ty) {
            return Ok(Some(sym.clone()));
        }
        let Some(glue_sym) = self.intern_drop_glue(lw, at, target_ty)? else {
            return Ok(None);
        };
        lw.drop_thunks.insert(target_ty, glue_sym.clone());
        Ok(Some(glue_sym))
    }

    /// Lowers `Kind::DropFn` (`mem.dropFn(T)` or `Witness.dropFn`).
    /// For `Option(fn.thin(Ptr(u8)) -> ())`, the representation is a single `!llvm.ptr` (null for `.none`).
    /// For `Option(fn(Ptr(u8)) -> ())`, the representation is `{ fn_ptr, env_ptr }` (with `fn_ptr == null` for `.none`).
    pub(super) fn lower_drop_fn(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ret_ty: TypeId,
        ty_node: Option<NodeId>,
        target_ty: TypeId,
    ) -> Result<Option<Value>, String> {
        let target = match ty_node {
            Some(tn) => self.fold_type(tn)?,
            None => self.concrete(target_ty),
        };
        let summary = match type_summary(self.s, self.stages, target) {
            Ok(summary) => summary,
            Err(SizeStop::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
            Err(_) => return Err(self.not_yet(at, "`dropFn` of an unsized or erroneous type")),
        };
        let has_drop = summary.flags.contains(TypeFlags::NEEDS_DROP) && !summary.flags.contains(TypeFlags::COMPTIME_ONLY);
        let glue = if has_drop { self.intern_drop_thunk(lw, at, target)? } else { None };
        let ptr_ty = b.ptr();
        let ret_concrete = self.concrete(ret_ty);
        let is_fat_fn = matches!(
            self.s.types.get(ret_concrete),
            Type::Nominal { args, .. }
                if matches!(args.first(), Some(CtValue::Type(inner)) if matches!(self.s.types.get(*inner), Type::Fn { thin: false, .. }))
        );
        if is_fat_fn {
            let fn_pair_ty = self.tuple_ir_type(&[ptr_ty, ptr_ty]);
            let null_ptr = b
                .op("llvm.mlir.zero")
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "dropFn null ptr"))?;
            let Some(glue) = glue else {
                return Ok(Some(b.struct_make(fn_pair_ty, &[null_ptr, null_ptr])));
            };
            let wrap_sym = lw.intern_fn_env_wrapper(&glue, &[ptr_ty], &[], false);
            let fn_ty = self.fn_ir_type(&[ptr_ty, ptr_ty], &[]);
            let function = b
                .op("func.constant")
                .attr("value", Attr::sym(&wrap_sym))
                .result(fn_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "dropFn wrapper constant"))?;
            let raw_ptr = b
                .op("builtin.unrealized_conversion_cast")
                .operand(function)
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "dropFn wrapper ptr cast"))?;
            return Ok(Some(b.struct_make(fn_pair_ty, &[raw_ptr, null_ptr])));
        }
        let Some(glue) = glue else {
            let zero = b.const_int(b.i64(), 0);
            return Ok(b.op("llvm.inttoptr").operand(zero).result(ptr_ty).build().iter().next().copied());
        };
        let fn_ty = self.fn_ir_type(&[ptr_ty], &[]);
        let function = b.op("func.constant").attr("value", Attr::sym(&glue)).result(fn_ty).build().iter().next().copied();
        let function = function.ok_or_else(|| self.not_yet(at, "drop function constant"))?;
        Ok(b.op("builtin.unrealized_conversion_cast").operand(function).result(ptr_ty).build().iter().next().copied())
    }

    /// Lowers `Kind::MemberDropThunk` (`Any.dropThunk($T, $drop)`): folds `drop_node` into a concrete
    /// `MemberPath(T, fn(T) -> ())`, synthesizes a thin `(!llvm.ptr) -> ()` wrapper calling that
    /// consuming method (or `intern_drop_glue` if the method is an automatic `@drop`), and returns
    /// its thin `fn.thin(Ptr(u8)) -> ()` pointer (no `%env` wrapper).
    pub(super) fn lower_member_drop_thunk(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        drop_node: NodeId,
    ) -> Result<Option<Value>, String> {
        let val = self.fold_value_expected_or_wait(lw, drop_node, None)?;
        let CtValue::KeyPath(kp) = val else {
            return Err(self.not_yet(at, "`Any.dropThunk` requires a compile-time `MemberPath`"));
        };
        let crate::comptime::value::CtKeyPath::Member { root, entity: Some(method_ent), .. } = *kp else {
            return Err(self.not_yet(at, "`Any.dropThunk` requires a resolved method `MemberPath`"));
        };
        let target_ty = self.concrete(root);
        let Some(Header::Function(mh)) = self.s.entities.header(method_ent) else {
            let k = self.stages.key(UnitId::Entity(method_ent), EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        };
        let glue_sym = if matches!(mh.drop_attr, crate::types::header::DropAttr::Auto) {
            self.intern_drop_glue(lw, at, target_ty)?
                .ok_or_else(|| self.not_yet(at, "`Any.dropThunk` on auto-drop type with no glue"))?
        } else {
            let ext_args: Box<[CtValue]> = match self.s.types.get(target_ty) {
                Type::Nominal { args, .. } => args.clone(),
                _ => Box::new([]),
            };
            let runtime_params: Vec<&crate::types::header::Param> = mh
                .params
                .iter()
                .filter(|p| {
                    !matches!(
                        p.kind,
                        crate::types::header::ParamKind::Const | crate::types::header::ParamKind::Bake
                    )
                })
                .collect();
            let receiver_mode = runtime_params.first().map_or(Mode::Default, |p| p.mode);
            if runtime_params.len() != 1
                || receiver_mode != Mode::Move
                || !mh.result.is_none_or(|r| r == self.s.types.unit())
            {
                return Err(self.not_yet(at, "`Any.dropThunk` requires a consuming `fn(move self)` method"));
            }
            let receiver_by_ptr = super::types::param_mode_by_ptr(
                self.s,
                self.stages,
                mh,
                receiver_mode,
                target_ty,
                self.comptime_vm,
            );
            let inst = Instance {
                f: method_ent,
                binders: Box::new([]),
                const_binders: Box::new([]),
                ext: ext_args,
            };
            let target_symbol = lw.name(self.s, inst)?;
            lw.private_fns.insert(target_symbol.clone());
            let concrete_ir = self.ir(lw, at, target_ty)?;
            if receiver_by_ptr && concrete_ir.is_some() && !FnCx::uses_c_abi(mh) {
                target_symbol
            } else {
                let id = lw.next_drop_glue;
                lw.next_drop_glue += 1;
                let sym = format!("drop_glue$member${}${id}", lw.module);
                lw.pending_drop_glues.push(DropGluePlan {
                    name: sym.clone(),
                    kind: DropGlueKind::Fields {
                        own_drop: Some((target_symbol, receiver_by_ptr, concrete_ir)),
                        fields: Vec::new(),
                    },
                });
                sym
            }
        };
        let ptr_ty = b.ptr();
        let fn_ty = self.fn_ir_type(&[ptr_ty], &[]);
        let fn_val = b
            .op("func.constant")
            .attr("value", Attr::sym(&glue_sym))
            .result(fn_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "member drop thunk func.constant"))?;
        let raw_ptr = b
            .op("builtin.unrealized_conversion_cast")
            .operand(fn_val)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "member drop thunk ptr cast"))?;
        Ok(Some(raw_ptr))
    }

    /// Where the record of `ty` is, as a constant. A module for the compile-time VM points at the one record kept for the
    /// type there, so a record's address means the same type in every module; a program holds its own static record.
    pub(super) fn type_info_const(&mut self, lw: &mut Lowerer, at: NodeId, ty: TypeId) -> Result<CtPtr, String> {
        use crate::comptime::run::NoRecord;
        if !lw.reuse {
            return Ok(CtPtr::Symbol { name: Arc::from(self.intern_type_info(lw, at, ty)?), offset: 0 });
        }
        match crate::comptime::run::type_record(self.s, self.stages, self.concrete(ty)) {
            Ok(record) => Ok(CtPtr::Vm(record)),
            Err(NoRecord::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                Err(format!("waits on {k:?}"))
            }
            Err(NoRecord::Failed(why)) => Err(self.not_yet(at, &why)),
        }
    }

    /// Interns (or looks up) the deduplicated static `.rodata` `TypeInfo` global for `target_ty`.
    ///
    /// Cycle-safe for self-referential types: reserves `@ti$...` in `lw.type_infos` before
    /// recursing into child types referenced by `TypeDetail`.
    pub(super) fn intern_type_info(
        &mut self,
        lw: &mut Lowerer,
        at: NodeId,
        target_ty: TypeId,
    ) -> Result<String, String> {
        let target_ty = self.concrete(target_ty);
        if let Some(sym) = lw.type_infos.get(&target_ty) {
            return Ok(sym.clone());
        }
        let ti_ent = reflection_entity(self.s, "TypeInfo")
            .ok_or_else(|| self.not_yet(at, "missing `core.reflection.TypeInfo`"))?;
        let ti_ty = self.s.entities.nominal_type(ti_ent, &self.s.types);
        let opt_ent = self
            .s
            .well_known
            .option
            .ok_or_else(|| self.not_yet(at, "missing `core.option.Option`"))?;
        let tk_ent = self
            .s
            .well_known
            .type_kind
            .ok_or_else(|| self.not_yet(at, "missing `core.reflection.TypeKind`"))?;
        let ff_ent = self
            .s
            .well_known
            .float_format
            .ok_or_else(|| self.not_yet(at, "missing `core.float.FloatFormat`"))?;
        let detail_ent = reflection_entity(self.s, "TypeDetail")
            .ok_or_else(|| self.not_yet(at, "missing `core.reflection.TypeDetail`"))?;

        // Reserve symbol BEFORE recursing so self-referential types terminate cleanly.
        let sym = format!("ti${}${}", lw.module, lw.next_type_info);
        lw.next_type_info += 1;
        lw.type_infos.insert(target_ty, sym.clone());

        let summary = match type_summary(self.s, self.stages, target_ty) {
            Ok(s) => s,
            Err(SizeStop::Wait(k)) => {
                lw.type_infos.remove(&target_ty);
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
            Err(_) => {
                lw.type_infos.remove(&target_ty);
                return Err(self.not_yet(at, "TypeInfo summary for unsized/error type"));
            }
        };

        let none_idx = enum_variant_index(self.s, opt_ent, "none").unwrap_or(0);
        let some_idx = enum_variant_index(self.s, opt_ent, "some").unwrap_or(1);

        // 2. Cold `TypeDetail` global (only under `InfoLevel::Full` and when type has structural metadata)
        let detail_ct = if self.s.build.info_level == InfoLevel::Full {
            let mut nested_err: Option<String> = None;
            let detail_opt = build_type_detail_ct(self.s, self.stages, target_ty, |child_ty| {
                match self.intern_type_info(lw, at, child_ty) {
                    Ok(child_sym) => Ok(CtValue::Ptr(CtPtr::Symbol {
                        name: Arc::from(child_sym),
                        offset: 0,
                    })),
                    Err(e) => {
                        nested_err = Some(e);
                        Err(SizeStop::Unsized(crate::types::layout::Unsized::Error, None))
                    }
                }
            });
            if let Some(e) = nested_err {
                lw.type_infos.remove(&target_ty);
                return Err(e);
            }
            match detail_opt {
                Ok(Some(detail_val)) => {
                    let dsym = if let Some(shared) = lw.type_details.get(&detail_val) {
                        shared.clone()
                    } else {
                        let detail_ty = self.s.entities.nominal_type(detail_ent, &self.s.types);
                        let detail_ir = match self.ir(lw, at, detail_ty) {
                            Ok(Some(ir)) => ir,
                            Ok(None) => {
                                lw.type_infos.remove(&target_ty);
                                return Err(self.not_yet(at, "TypeDetail has no IR layout"));
                            }
                            Err(e) => {
                                lw.type_infos.remove(&target_ty);
                                return Err(e);
                            }
                        };
                        let detail_layout = layout_for(self.s.rules, self.s.vm.context(), detail_ir.ir())
                            .ok_or_else(|| self.not_yet(at, "TypeDetail layout"))?;
                        let mut dbytes = vec![0u8; detail_layout.size as usize];
                        let mut drelocs = Vec::new();
                        if let Err(e) = self.serialize_ct_into_bytes(
                            lw,
                            at,
                            &mut dbytes,
                            &mut drelocs,
                            0,
                            detail_ty,
                            &detail_val,
                        ) {
                            lw.type_infos.remove(&target_ty);
                            return Err(e);
                        }
                        let dsym = lw.add_global(dbytes, (detail_layout.align as u32).clamp(1, 16), drelocs);
                        lw.type_details.insert(detail_val, dsym.clone());
                        dsym
                    };
                    CtValue::VariantOf {
                        ty: opt_ent,
                        index: some_idx,
                        payload: std::sync::Arc::from([CtValue::Ptr(CtPtr::Symbol {
                            name: Arc::from(dsym),
                            offset: 0,
                        })]),
                    }
                }
                Ok(None) => CtValue::Variant { ty: opt_ent, index: none_idx },
                Err(SizeStop::Wait(k)) => {
                    lw.type_infos.remove(&target_ty);
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(format!("waits on {k:?}"));
                }
                Err(_) => CtValue::Variant { ty: opt_ent, index: none_idx },
            }
        } else {
            CtValue::Variant { ty: opt_ent, index: none_idx }
        };

        // 3. Serialize the hot `TypeInfo` struct into `@ti$...`
        let ti_val = type_info_ct(self.s, target_ty, &summary, tk_ent, ff_ent, detail_ct);

        let ti_ir = match self.ir(lw, at, ti_ty) {
            Ok(Some(ir)) => ir,
            Ok(None) => {
                lw.type_infos.remove(&target_ty);
                return Err(self.not_yet(at, "TypeInfo has no IR layout"));
            }
            Err(e) => {
                lw.type_infos.remove(&target_ty);
                return Err(e);
            }
        };
        let ti_layout = layout_for(self.s.rules, self.s.vm.context(), ti_ir.ir())
            .ok_or_else(|| self.not_yet(at, "TypeInfo layout"))?;
        let mut bytes = vec![0u8; ti_layout.size as usize];
        let mut relocs = Vec::new();
        if let Err(e) = self.serialize_ct_into_bytes(lw, at, &mut bytes, &mut relocs, 0, ti_ty, &ti_val) {
            lw.type_infos.remove(&target_ty);
            return Err(e);
        }
        lw.add_named_global(sym.clone(), bytes, (ti_layout.align as u32).clamp(1, 16), relocs);
        Ok(sym)
    }
}

/// The value of `ty`'s `TypeInfo` record, from its summary and its already built `detail`.
pub(crate) fn type_info_ct(
    s: &Session,
    ty: TypeId,
    summary: &TypeSummary,
    type_kind: EntityId,
    float_format: EntityId,
    detail: CtValue,
) -> CtValue {
    let c = &s.common;
    let display = crate::types::display::name(s, ty);
    let align = CtValue::Record(std::sync::Arc::from([(c.log2, CtValue::Int(i128::from(summary.align_log2)))]));
    CtValue::Record(std::sync::Arc::from([
        (c.size, CtValue::Int(i128::from(summary.size))),
        (c.bits, CtValue::Int(i128::from(summary.bits))),
        (c.lanes, CtValue::Int(i128::from(summary.lanes))),
        (c.name, CtValue::Bytes(Arc::from(display.as_bytes()))),
        (c.detail, detail),
        (c.align, align),
        (c.kind, CtValue::Variant { ty: type_kind, index: u32::from(summary.kind as u8) }),
        (c.format, CtValue::Variant { ty: float_format, index: u32::from(summary.format) }),
        (c.flags, CtValue::Int(i128::from(summary.flags.bits()))),
    ]))
}

/// Extracts a field's `IdentifierId` from a compile-time `Member`/`Variant`/`Param` record (`{ name: Bytes(...) }`).
pub(crate) fn ident_from_named_record(s: &Session, v: &CtValue) -> Option<IdentifierId> {
    let CtValue::Record(fields) = v else {
        return None;
    };
    let (_, name_v) = fields.iter().find(|(k, _)| *k == s.common.name)?;
    let CtValue::Bytes(raw) = name_v else {
        return None;
    };
    let text = std::str::from_utf8(raw).ok()?;
    Some(s.stores.identifiers().intern(text))
}
