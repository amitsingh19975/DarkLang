//! Static `.rodata` `TypeInfo` / `TypeDetail` emission and shared compile-time `TypeDetail` builder.
//!
//! Emits deduplicated, cycle-safe `llvm.mlir.global constant` descriptors for any type whose
//! `T.Info` / `typeInfo(T)` escapes into runtime code (`Any`, `VTable.info()`, `ptrOf(T.Info)`).
//! Under `InfoLevel::Minimal` / `InfoLevel::None`, cold `TypeDetail` globals are omitted (`detail = .none`).

use std::sync::Arc;

use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::builder::prelude::Ty;
use dark_lang_dil::parser::ir::layout::layout_for;

use crate::comptime::value::{CtPtr, CtValue, CtVisibility, KeyPathStep};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::syntax::NodeId;
use crate::types::header::{Header, Mode};
use crate::types::layout::{EnumLayout, SizeStop, Sizer, TypeFlags, type_summary};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Stages, UnitId};
use crate::workspace::InfoLevel;

use super::dyn_::DynThunk;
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
    let ids = s.stores.identifiers();
    let intern = |name: &str| ids.intern(name);
    let wk = &s.well_known;
    let sizer = Sizer::eager(s, stages);

    let variant_of = |vname: &str, payload: CtValue| -> Option<CtValue> {
        let idx = enum_variant_index(s, detail_ent, vname)?;
        Some(CtValue::VariantOf {
            ty: detail_ent,
            index: idx,
            payload: Box::new([payload]),
        })
    };

    match s.types.get(target_ty).clone() {
        Type::Within { .. } => {
            if let Some((_, range, _)) = crate::types::ty::within_range(s, target_ty) {
                let rec = CtValue::Record(Box::new([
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
        Type::MemRef { elem } => {
            let e = make_ti_ptr(elem)?;
            Ok(variant_of("slice", e))
        }
        Type::Array { elem, len } => {
            let n = match len {
                CtValue::Int(i) if i >= 0 => i,
                _ => 0,
            };
            let elem_ptr = make_ti_ptr(elem)?;
            let rec = CtValue::Record(Box::new([
                (intern("elem"), elem_ptr),
                (intern("len"), CtValue::Int(n)),
            ]));
            Ok(variant_of("array", rec))
        }
        Type::Tuple { elems, names } => {
            let mut members = Vec::with_capacity(elems.len());
            for (i, &et) in elems.iter().enumerate() {
                let off = sizer
                    .keypath_byte_offset(target_ty, &[KeyPathStep::TupleIndex(i as u32)])
                    .unwrap_or(0);
                let fname = names
                    .get(i)
                    .map(|&id| ids.get(id).to_owned())
                    .unwrap_or_else(|| i.to_string());
                let fptr = make_ti_ptr(et)?;
                let pinned = crate::types::header::is_pinned(s, et);
                members.push(CtValue::Record(Box::new([
                    (intern("name"), CtValue::Bytes(Arc::from(fname.as_bytes()))),
                    (intern("type"), fptr),
                    (intern("offset"), CtValue::Int(i128::from(off))),
                    (intern("mode"), param_mode_variant(pm_ent, Mode::Move)),
                    (intern("isPrivate"), CtValue::Bool(false)),
                    (intern("isPinned"), CtValue::Bool(pinned)),
                ])));
            }
            let rec = CtValue::Record(Box::new([
                (intern("members"), CtValue::Array(members.into_boxed_slice())),
                (intern("isUnion"), CtValue::Bool(false)),
                (intern("isReordered"), CtValue::Bool(false)),
            ]));
            Ok(variant_of("record", rec))
        }
        Type::Fn { params, result } => {
            let mut ps = Vec::with_capacity(params.len());
            for (i, &pt) in params.iter().enumerate() {
                let pname = format!("p{i}");
                let p_ptr = make_ti_ptr(pt)?;
                ps.push(CtValue::Record(Box::new([
                    (intern("name"), CtValue::Bytes(Arc::from(pname.as_bytes()))),
                    (intern("type"), p_ptr),
                    (intern("mode"), param_mode_variant(pm_ent, Mode::In)),
                ])));
            }
            let res_ptr = make_ti_ptr(result)?;
            let rec = CtValue::Record(Box::new([
                (intern("params"), CtValue::Array(ps.into_boxed_slice())),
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
                    let rec = CtValue::Record(Box::new([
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
                        && !h.repr.contains(&c.c)
                        && !h.repr.contains(&c.packed)
                        && !h.repr.contains(&c.transparent);
                    let mut members = Vec::new();
                    for f in resolved.iter().filter(|f| !f.compile_time) {
                        let fty = crate::types::subst::subst(s, f.ty, entity, &args);
                        let off = if is_union {
                            0
                        } else {
                            sizer
                                .keypath_byte_offset(target_ty, &[KeyPathStep::Field(f.name)])
                                .unwrap_or(0)
                        };
                        let fptr = make_ti_ptr(fty)?;
                        let is_priv = !matches!(f.visibility, CtVisibility::Public);
                        let is_pin = crate::types::header::is_pinned(s, fty);
                        let fname = ids.get(f.name);
                        members.push(CtValue::Record(Box::new([
                            (intern("name"), CtValue::Bytes(Arc::from(fname.as_bytes()))),
                            (intern("type"), fptr),
                            (intern("offset"), CtValue::Int(i128::from(off))),
                            (intern("mode"), param_mode_variant(pm_ent, f.mode)),
                            (intern("isPrivate"), CtValue::Bool(is_priv)),
                            (intern("isPinned"), CtValue::Bool(is_pin)),
                        ])));
                    }
                    let rec = CtValue::Record(Box::new([
                        (intern("members"), CtValue::Array(members.into_boxed_slice())),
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
                    let has_payload = h.variants.iter().any(|v| !v.payload.is_empty());
                    let is_open = h.repr.contains(&s.common.open);
                    let mut vars = Vec::with_capacity(h.variants.len());
                    for (i, v) in h.variants.iter().enumerate() {
                        let disc = v.value.unwrap_or(i as i128) as i64;
                        let mut p_ptrs = Vec::with_capacity(v.payload.len());
                        for &pt in v.payload.iter() {
                            let sub_pt = crate::types::subst::subst(s, pt, entity, &args);
                            p_ptrs.push(make_ti_ptr(sub_pt)?);
                        }
                        let vname = ids.get(v.name);
                        vars.push(CtValue::Record(Box::new([
                            (intern("name"), CtValue::Bytes(Arc::from(vname.as_bytes()))),
                            (intern("value"), CtValue::Int(i128::from(disc))),
                            (intern("payload"), CtValue::Array(p_ptrs.into_boxed_slice())),
                        ])));
                    }
                    let rec = CtValue::Record(Box::new([
                        (intern("variants"), CtValue::Array(vars.into_boxed_slice())),
                        (intern("tagBits"), CtValue::Int(i128::from(tag_bits))),
                        (intern("hasPayload"), CtValue::Bool(has_payload)),
                        (intern("isOpen"), CtValue::Bool(is_open)),
                        (intern("hasNiche"), CtValue::Bool(has_niche)),
                    ]));
                    Ok(variant_of("variants", rec))
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Finds the `@drop` method entity on nominal type `entity`, if any.
fn find_drop_method(
    s: &Session,
    stages: &Stages,
    entity: EntityId,
) -> Result<Option<EntityId>, SizeStop> {
    let file = s.entities.get(entity).file;
    let Some(scope) = s.sources.get(file).scope.get() else {
        return Ok(None);
    };
    for (ext, members) in scope.extensions() {
        let drop_ent = members.iter().find_map(|&(_, e)| {
            let ent = s.entities.get(e);
            let tree = s.sources.tree(ent.file);
            tree.attr(s.sources.lexed(ent.file), tree.child(ent.node, 0), s.common.drop)
                .map(|_| e)
        });
        let Some(drop_fn) = drop_ent else {
            continue;
        };
        let header = match s.entities.header(*ext) {
            Some(h) => h,
            None => {
                let key = stages.key(UnitId::Entity(*ext), EntityStage::Header);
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

impl<'a> FnCx<'a> {
    /// Interns (or looks up) the type-erased drop closure wrapper (`(%env, %ptr) -> ()`) for `target_ty`,
    /// returning `Some(symbol)` when `target_ty` defines a `@drop` destructor.
    pub(super) fn intern_drop_thunk(
        &mut self,
        lw: &mut Lowerer,
        at: NodeId,
        target_ty: TypeId,
    ) -> Result<Option<String>, String> {
        if let Some(sym) = lw.drop_thunks.get(&target_ty) {
            return Ok(Some(sym.clone()));
        }
        let Type::Nominal { entity, args } = self.s.types.get(target_ty).clone() else {
            return Ok(None);
        };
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
            ext: args.clone(),
        };
        let target_symbol = lw.name(self.s, inst)?;
        lw.private_fns.insert(target_symbol.clone());
        let concrete_ir = self.ir(lw, at, target_ty)?;
        let ptr_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Ptr));
        let thunk_sym = if concrete_ir.is_some() && receiver_by_ptr && !FnCx::uses_c_abi(drop_h) {
            target_symbol
        } else {
            let tname = format!("drop_thunk${}${}", lw.module, lw.pending_thunks.len());
            lw.pending_thunks.push(DynThunk {
                name: tname.clone(),
                receiver_by_ptr,
                target_symbol,
                arg_tys: Vec::new(),
                ret_ty: None,
                concrete_ir,
            });
            tname
        };
        let wrap_sym = lw.intern_fn_env_wrapper(&thunk_sym, &[ptr_ty], &[]);
        lw.drop_thunks.insert(target_ty, wrap_sym.clone());
        Ok(Some(wrap_sym))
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
        let sym = format!("ti${}${}", lw.module, lw.type_infos.len());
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

        // 1. Optional type-erased drop glue thunk
        let drop_ct = if summary.flags.contains(TypeFlags::NEEDS_DROP)
            && !summary.flags.contains(TypeFlags::COMPTIME_ONLY)
        {
            match self.intern_drop_thunk(lw, at, target_ty) {
                Ok(Some(drop_sym)) => CtValue::VariantOf {
                    ty: opt_ent,
                    index: some_idx,
                    payload: Box::new([CtValue::Ptr(CtPtr::Symbol {
                        name: Arc::from(drop_sym),
                        offset: 0,
                    })]),
                },
                Ok(None) => CtValue::Variant { ty: opt_ent, index: none_idx },
                Err(e) => {
                    lw.type_infos.remove(&target_ty);
                    return Err(e);
                }
            }
        } else {
            CtValue::Variant { ty: opt_ent, index: none_idx }
        };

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
                    CtValue::VariantOf {
                        ty: opt_ent,
                        index: some_idx,
                        payload: Box::new([CtValue::Ptr(CtPtr::Symbol {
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
        let c = &self.s.common;
        let display = crate::types::display::name(self.s, target_ty);
        let align_rec = CtValue::Record(Box::new([(c.log2, CtValue::Int(i128::from(summary.align_log2)))]));
        let ti_val = CtValue::Record(Box::new([
            (c.size, CtValue::Int(i128::from(summary.size))),
            (c.bits, CtValue::Int(i128::from(summary.bits))),
            (c.lanes, CtValue::Int(i128::from(summary.lanes))),
            (c.id, CtValue::Int(i128::from(summary.id))),
            (c.name, CtValue::Bytes(Arc::from(display.as_bytes()))),
            (c.drop, drop_ct),
            (c.detail, detail_ct),
            (c.align, align_rec),
            (c.kind, CtValue::Variant { ty: tk_ent, index: u32::from(summary.kind as u8) }),
            (c.format, CtValue::Variant { ty: ff_ent, index: u32::from(summary.format) }),
            (c.flags, CtValue::Int(i128::from(summary.flags.bits()))),
        ]));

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
