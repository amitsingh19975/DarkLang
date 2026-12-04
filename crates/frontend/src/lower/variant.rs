//! Enum variant construction, tag/niche inspection, and payload extraction for [`FnCx`].
//!
//! Supports all [`EnumLayout`] strategies produced by [`crate::types::layout::Sizer`]:
//! - `Empty` / `SingleVariant` (zero tag storage)
//! - `UnitTag` (payload-less integer tag)
//! - `Niche` (Rust-style unpacked niche optimization, including nested niches & sub-byte widening)
//! - `SingleDataTagged` (`struct<reorder, tag, f0, f1, ...>`, zero punning)
//! - `Tagged` (`struct<reorder, tag, payload>` or C-order `struct<tag, payload>`)
//! - `TaggedFlat` (per-variant `tag`-at-0 flattened structs packed into union storage)

use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::ir::types::{Dim, StructLayout, Type as Ir, VecDim};
use smallvec::SmallVec;

use super::expr::tuple_field_name;
use super::{FnCx, Lowerer};
use crate::desugar::core::CoreId;
use crate::ids::TypeId;
use crate::syntax::NodeId;
use crate::types::header::Header;
use crate::types::layout::{EnumLayout, NicheStep, SizeStop, Sizer};
use crate::types::ty::Type;

impl FnCx<'_> {
    /// Computes the full [`EnumLayout`] for enum type `ty`, recording scheduler waits on `lw.need`.
    pub(super) fn enum_layout(&self, lw: &mut Lowerer, at: NodeId, ty: TypeId) -> Result<EnumLayout, String> {
        match Sizer::eager(self.s, self.stages).enum_layout_of(ty) {
            Ok(el) => Ok(el),
            Err(SizeStop::Wait(k)) => {
                lw.need.push(k);
                Err(self.not_yet(at, "an enum whose layout isn't ready yet"))
            }
            Err(SizeStop::Unsized(_, _)) => Err(self.not_yet(at, "an unsized enum")),
        }
    }

    /// Returns the IR types requiring stack scratch slots for `pun` on enum `ty` (empty for `Niche`,
    /// `SingleDataTagged`, `SingleVariant`, `UnitTag`, and `Empty`).
    pub(super) fn enum_scratch_tys(&self, lw: &mut Lowerer, at: NodeId, ty: TypeId) -> Result<SmallVec<[Ty; 2]>, String> {
        let mut out = SmallVec::new();
        match self.enum_layout(lw, at, ty)? {
            EnumLayout::Tagged { storage_ir, .. } => {
                out.push(Ty::from_ir(storage_ir));
            }
            EnumLayout::TaggedFlat { ir, variants, .. } => {
                out.push(Ty::from_ir(ir));
                for v in variants.into_iter().flatten() {
                    out.push(Ty::from_ir(v.struct_ir));
                }
            }
            _ => {}
        }
        Ok(out)
    }

    /// The tag value of variant `index` of the enum `ty`.
    pub(super) fn tag_value(&self, at: NodeId, ty: TypeId, index: u32) -> Result<i128, String> {
        let Type::Nominal { entity, .. } = self.s.types.get(ty) else {
            return Err(self.not_yet(at, "a variant of a type that is no enum"));
        };
        let Some(Header::Enum(h)) = self.s.entities.header(*entity) else {
            return Err(self.not_yet(at, "a variant of a type that is no enum"));
        };
        let mut next = 0i128;
        for (i, var) in h.variants.iter().enumerate() {
            let value = var.value.unwrap_or(next);
            if i as u32 == index {
                return Ok(value);
            }
            next = value + 1;
        }
        Err(self.not_yet(at, "a variant the enum doesn't have"))
    }

    /// Tests whether enum value `v` (of type `ety`) holds variant `index`, returning an `i1` boolean.
    pub(super) fn is_variant(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ety: TypeId,
        v: Value,
        index: u32,
    ) -> Result<Value, String> {
        match self.enum_layout(lw, at, ety)? {
            EnumLayout::Empty { .. } | EnumLayout::SingleVariant { .. } => Ok(b.const_bool(true)),
            EnumLayout::UnitTag { .. } => {
                let want = b.const_int(v.ty(), self.tag_value(at, ety, index)?);
                Ok(b.cmpi(IntPredicate::Eq, v, want))
            }
            EnumLayout::SingleDataTagged { .. } | EnumLayout::Tagged { .. } => {
                let tag = b.struct_extract(v, "tag");
                let want = b.const_int(tag.ty(), self.tag_value(at, ety, index)?);
                Ok(b.cmpi(IntPredicate::Eq, tag, want))
            }
            EnumLayout::TaggedFlat { tag_ir, .. } => {
                let tag = self.pun(b, v, Ty::from_ir(tag_ir));
                let want = b.const_int(tag.ty(), self.tag_value(at, ety, index)?);
                Ok(b.cmpi(IntPredicate::Eq, tag, want))
            }
            EnumLayout::Niche { data_variant, niche, unit_niches, .. } => {
                let leaf = self.extract_niche_leaf(b, v, &niche.path);
                if niche.is_ptr {
                    let int_ty = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(niche.storage_bits)));
                    let as_int = b
                        .op("llvm.ptrtoint")
                        .operand(leaf)
                        .result(int_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                    let zero = b.const_int(int_ty, 0);
                    let pred = if index == data_variant { IntPredicate::Ne } else { IntPredicate::Eq };
                    return Ok(b.cmpi(pred, as_int, zero));
                }
                if let Some(&(_, nv)) = unit_niches.iter().find(|&&(vi, _)| vi == index) {
                    let want = b.const_int(leaf.ty(), nv as i128);
                    Ok(b.cmpi(IntPredicate::Eq, leaf, want))
                } else if unit_niches.len() == 1 {
                    let want = b.const_int(leaf.ty(), unit_niches[0].1 as i128);
                    Ok(b.cmpi(IntPredicate::Ne, leaf, want))
                } else {
                    // Data variant with `k > 1` unit variants: `(leaf - niche.start) u>= k` (wrapping mod 2^storage_bits).
                    let start = b.const_int(leaf.ty(), niche.start as i128);
                    let diff = b.subi(leaf, start);
                    let k = b.const_int(leaf.ty(), unit_niches.len() as i128);
                    Ok(b.cmpi(IntPredicate::Uge, diff, k))
                }
            }
        }
    }

    /// The payload types of variant `index` of `ty` (in this instance).
    pub(super) fn payload_types(&self, at: NodeId, ty: TypeId, index: u32) -> Result<SmallVec<[TypeId; 2]>, String> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else {
            return Err(self.not_yet(at, "a variant of a type that is no enum"));
        };
        let Some(Header::Enum(h)) = self.s.entities.header(*entity) else {
            return Err(self.not_yet(at, "a variant of a type that is no enum"));
        };
        let v = h.variants.get(index as usize).ok_or_else(|| self.not_yet(at, "a variant the enum doesn't have"))?;
        Ok(v.payload.iter().map(|&p| crate::types::subst::subst(self.s, p, *entity, args)).collect())
    }

    /// The IR type the payload of variant `index` is stored as: its one value's, or a tuple of them.
    pub(super) fn payload_ir(&mut self, lw: &mut Lowerer, at: NodeId, ty: TypeId, index: u32) -> Result<(Option<Ty>, usize), String> {
        let tys = self.payload_types(at, ty, index)?;
        let count = tys.len();
        let ir = match tys.as_slice() {
            [] => None,
            [one] => match self.ir(lw, at, *one)? {
                Some(t) => Some(t),
                None => Some(self.empty(lw, at)?),
            },
            many => {
                let tuple = self.s.types.intern(Type::Tuple { elems: many.iter().copied().collect(), names: Box::new([]) });
                self.ir(lw, at, tuple)?
            }
        };
        Ok((ir, count))
    }

    /// Variant `index` of the enum `ty` with its runtime payload expressions.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn variant(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        index: u32,
        payload: &[CoreId],
    ) -> Result<Option<Value>, String> {
        let mut values = SmallVec::<[Value; 4]>::with_capacity(payload.len());
        for &p in payload {
            values.push(self.field_value(lw, b, source, p)?);
        }
        self.locate(b, source, at);
        self.variant_from_values(lw, b, at, ty, index, &values)
    }

    /// Constructs variant `index` of enum `ty` from already-lowered payload [`Value`]s (shared by runtime & constant lowering).
    pub(super) fn variant_from_values(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ty: TypeId,
        index: u32,
        values: &[Value],
    ) -> Result<Option<Value>, String> {
        match self.enum_layout(lw, at, ty)? {
            EnumLayout::Empty { .. } => Ok(None),
            EnumLayout::SingleVariant { ir, .. } => {
                if self.ir(lw, at, ty)?.is_none() {
                    return Ok(None);
                }
                let val = match values {
                    [one] => *one,
                    many => b.struct_make(Ty::from_ir(ir), many),
                };
                Ok(Some(val))
            }
            EnumLayout::UnitTag { ir, .. } => {
                let tag = self.tag_value(at, ty, index)?;
                Ok(Some(b.const_int(Ty::from_ir(ir), tag)))
            }
            EnumLayout::Niche { ir, payload_ir, data_variant, niche, unit_niches, .. } => {
                let enum_ty = Ty::from_ir(ir);
                if index == data_variant {
                    let p = match values {
                        [one] => *one,
                        many => b.struct_make(Ty::from_ir(payload_ir), many),
                    };
                    return Ok(Some(self.widen_niche_value(b, p, enum_ty, &niche.path)));
                }
                let nv = unit_niches
                    .iter()
                    .find(|&&(vi, _)| vi == index)
                    .map(|&(_, v)| v)
                    .ok_or_else(|| self.not_yet(at, "unit variant missing niche encoding"))?;
                let leaf = if niche.is_ptr {
                    let ptr_ty = b.ptr();
                    b.op("llvm.mlir.zero")
                        .result(ptr_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON)
                } else {
                    let leaf_ty = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(niche.storage_bits)));
                    b.const_int(leaf_ty, nv as i128)
                };
                Ok(Some(self.build_niche_struct(b, enum_ty, &niche.path, leaf)))
            }
            EnumLayout::SingleDataTagged { ir, tag_ir, data_variant, .. } => {
                let enum_ty = Ty::from_ir(ir);
                let tag = b.const_int(Ty::from_ir(tag_ir), self.tag_value(at, ty, index)?);
                let mut fields = SmallVec::<[Value; 4]>::new();
                fields.push(tag);
                if index == data_variant {
                    fields.extend_from_slice(values);
                } else {
                    let field_tys: SmallVec<[Ty; 4]> = match self.s.vm.context().get_type(ir) {
                        Some(Ir::Struct { fields: fs, .. }) => fs.iter().skip(1).map(|f| Ty::from_ir(f.ty)).collect(),
                        _ => SmallVec::new(),
                    };
                    for fty in field_tys {
                        fields.push(self.zero_value(b, fty));
                    }
                }
                Ok(Some(b.struct_make(enum_ty, &fields)))
            }
            EnumLayout::Tagged { ir, tag_ir, storage_ir, .. } => {
                let enum_ty = Ty::from_ir(ir);
                let storage = Ty::from_ir(storage_ir);
                let tag = b.const_int(Ty::from_ir(tag_ir), self.tag_value(at, ty, index)?);
                let (pty, _) = self.payload_ir(lw, at, ty, index)?;
                let stored = match pty {
                    Some(pty) => {
                        let p = match values {
                            [one] => *one,
                            many => b.struct_make(pty, many),
                        };
                        self.pun(b, p, storage)
                    }
                    None => self.zero_value(b, storage),
                };
                Ok(Some(b.struct_make(enum_ty, &[tag, stored])))
            }
            EnumLayout::TaggedFlat { ir, tag_ir, variants, .. } => {
                let enum_ty = Ty::from_ir(ir);
                let tag = b.const_int(Ty::from_ir(tag_ir), self.tag_value(at, ty, index)?);
                if let Some(fv) = variants.get(index as usize).and_then(|v| v.as_ref()) {
                    let mut fields = SmallVec::<[Value; 4]>::with_capacity(1 + fv.field_order.len());
                    fields.push(tag);
                    for &fi in &fv.field_order {
                        fields.push(values[fi]);
                    }
                    let vp = b.struct_make(Ty::from_ir(fv.struct_ir), &fields);
                    Ok(Some(self.pun(b, vp, enum_ty)))
                } else {
                    Ok(Some(self.pun(b, tag, enum_ty)))
                }
            }
        }
    }

    /// Payload value `field` of `v` (an enum of type `ety` that is its variant `index`), of type `ty`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn payload(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ety: TypeId,
        v: Value,
        index: u32,
        field: u32,
        ty: TypeId,
    ) -> Result<Option<Value>, String> {
        if self.ir(lw, at, ty)?.is_none() {
            return Ok(None);
        }
        match self.enum_layout(lw, at, ety)? {
            EnumLayout::SingleVariant { payload_tys, .. } => {
                if payload_tys.len() == 1 {
                    Ok(Some(v))
                } else {
                    Ok(Some(b.struct_extract(v, &tuple_field_name(field))))
                }
            }
            EnumLayout::Niche { payload_ir, payload_tys, niche, .. } => {
                let p = self.narrow_niche_value(b, v, Ty::from_ir(payload_ir), &niche.path);
                if payload_tys.len() == 1 {
                    Ok(Some(p))
                } else {
                    Ok(Some(b.struct_extract(p, &tuple_field_name(field))))
                }
            }
            EnumLayout::SingleDataTagged { .. } => Ok(Some(b.struct_extract(v, &format!("f{field}")))),
            EnumLayout::Tagged { .. } => {
                let (pty, count) = self.payload_ir(lw, at, ety, index)?;
                let pty = pty.ok_or_else(|| self.not_yet(at, "a payload of a variant with none"))?;
                let stored = b.struct_extract(v, "payload");
                let p = self.pun(b, stored, pty);
                if count == 1 {
                    Ok(Some(p))
                } else {
                    Ok(Some(b.struct_extract(p, &tuple_field_name(field))))
                }
            }
            EnumLayout::TaggedFlat { variants, .. } => {
                let fv = variants
                    .get(index as usize)
                    .and_then(|v| v.as_ref())
                    .ok_or_else(|| self.not_yet(at, "a payload of a variant with none"))?;
                let vp = self.pun(b, v, Ty::from_ir(fv.struct_ir));
                Ok(Some(b.struct_extract(vp, &format!("f{field}"))))
            }
            EnumLayout::Empty { .. } | EnumLayout::UnitTag { .. } => {
                Err(self.not_yet(at, "a payload of an enum with none"))
            }
        }
    }

    /// Follows `path` through nested `struct.extract`s to read the scalar niche leaf.
    fn extract_niche_leaf(&self, b: &mut Builder, mut v: Value, path: &[NicheStep]) -> Value {
        for step in path {
            v = b.struct_extract(v, &step.name);
        }
        v
    }

    /// Widens the scalar niche leaf at `path` from its original payload type (`i1`, `i31`, single-field packed struct)
    /// into `target_ty` (`i8`, `i32`, or cloned struct). Zero-cost no-op when `v.ty() == target_ty`.
    fn widen_niche_value(&self, b: &mut Builder, v: Value, target_ty: Ty, path: &[NicheStep]) -> Value {
        if v.ty() == target_ty {
            return v;
        }
        let Some((first, rest)) = path.split_first() else {
            // Leaf conversion: unwrap single-field `@repr(packed)` struct if needed, then `arith.extui`.
            let int_val = match self.s.vm.context().get_type(v.ty().ir()).cloned() {
                Some(Ir::Struct { fields, layout })
                    if layout.contains(StructLayout::PACKED) && fields.len() == 1 =>
                {
                    let fname = self.s.stores.string_literals().get(fields[0].name).to_owned();
                    b.struct_extract(v, &fname)
                }
                _ => v,
            };
            if int_val.ty() == target_ty {
                return int_val;
            }
            return b
                .op("arith.extui")
                .operand(int_val)
                .result(target_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);
        };
        let (src_fields, dst_fields): (SmallVec<[(String, Ty); 4]>, SmallVec<[Ty; 4]>) = {
            let ctx = self.s.vm.context();
            let strs = self.s.stores.string_literals();
            let sf = match ctx.get_type(v.ty().ir()) {
                Some(Ir::Struct { fields, .. }) => fields
                    .iter()
                    .map(|f| (strs.get(f.name).to_owned(), Ty::from_ir(f.ty)))
                    .collect(),
                _ => return v,
            };
            let df = match ctx.get_type(target_ty.ir()) {
                Some(Ir::Struct { fields, .. }) => fields.iter().map(|f| Ty::from_ir(f.ty)).collect(),
                _ => return v,
            };
            (sf, df)
        };
        let mut rebuilt = SmallVec::<[Value; 4]>::with_capacity(src_fields.len());
        for (i, ((fname, _), &dty)) in src_fields.iter().zip(dst_fields.iter()).enumerate() {
            let fv = b.struct_extract(v, fname);
            if i == first.index {
                rebuilt.push(self.widen_niche_value(b, fv, dty, rest));
            } else {
                rebuilt.push(fv);
            }
        }
        b.struct_make(target_ty, &rebuilt)
    }

    /// Narrows the scalar niche leaf at `path` from the enum IR type back to the original `payload_ty`.
    /// Zero-cost no-op when `v.ty() == payload_ty`.
    fn narrow_niche_value(&self, b: &mut Builder, v: Value, payload_ty: Ty, path: &[NicheStep]) -> Value {
        if v.ty() == payload_ty {
            return v;
        }
        let Some((first, rest)) = path.split_first() else {
            // Leaf conversion: `arith.trunci` (+ wrap back in single-field `@repr(packed)` struct if needed).
            let packed_inner = match self.s.vm.context().get_type(payload_ty.ir()).cloned() {
                Some(Ir::Struct { fields, layout })
                    if layout.contains(StructLayout::PACKED) && fields.len() == 1 =>
                {
                    Some(Ty::from_ir(fields[0].ty))
                }
                _ => None,
            };
            let target_int = packed_inner.unwrap_or(payload_ty);
            let narrowed = if v.ty() == target_int {
                v
            } else {
                b.op("arith.trunci")
                    .operand(v)
                    .result(target_int)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON)
            };
            if packed_inner.is_some() {
                return b.struct_make(payload_ty, &[narrowed]);
            }
            return narrowed;
        };
        let (src_fields, dst_fields): (SmallVec<[(String, Ty); 4]>, SmallVec<[Ty; 4]>) = {
            let ctx = self.s.vm.context();
            let strs = self.s.stores.string_literals();
            let sf = match ctx.get_type(v.ty().ir()) {
                Some(Ir::Struct { fields, .. }) => fields
                    .iter()
                    .map(|f| (strs.get(f.name).to_owned(), Ty::from_ir(f.ty)))
                    .collect(),
                _ => return v,
            };
            let df = match ctx.get_type(payload_ty.ir()) {
                Some(Ir::Struct { fields, .. }) => fields.iter().map(|f| Ty::from_ir(f.ty)).collect(),
                _ => return v,
            };
            (sf, df)
        };
        let mut rebuilt = SmallVec::<[Value; 4]>::with_capacity(src_fields.len());
        for (i, ((fname, _), &dty)) in src_fields.iter().zip(dst_fields.iter()).enumerate() {
            let fv = b.struct_extract(v, fname);
            if i == first.index {
                rebuilt.push(self.narrow_niche_value(b, fv, dty, rest));
            } else {
                rebuilt.push(fv);
            }
        }
        b.struct_make(payload_ty, &rebuilt)
    }

    /// Builds a unit-variant value of `cur_ty` placing `leaf` at `path` and deterministic zeros in sibling fields.
    fn build_niche_struct(&self, b: &mut Builder, cur_ty: Ty, path: &[NicheStep], leaf: Value) -> Value {
        let Some((first, rest)) = path.split_first() else {
            return leaf;
        };
        let field_tys: SmallVec<[Ty; 4]> = match self.s.vm.context().get_type(cur_ty.ir()) {
            Some(Ir::Struct { fields, .. }) => fields.iter().map(|f| Ty::from_ir(f.ty)).collect(),
            _ => return leaf,
        };
        let mut vals = SmallVec::<[Value; 4]>::with_capacity(field_tys.len());
        for (i, &fty) in field_tys.iter().enumerate() {
            if i == first.index {
                vals.push(self.build_niche_struct(b, fty, rest, leaf));
            } else {
                vals.push(self.zero_value(b, fty));
            }
        }
        b.struct_make(cur_ty, &vals)
    }

    /// Builds a deterministic zero SSA value of any concrete DIL type `ty` (for uninitialized sibling fields of unit variants).
    pub(super) fn zero_value(&self, b: &mut Builder, ty: Ty) -> Value {
        let ir_ty = match self.s.vm.context().get_type(ty.ir()).cloned() {
            Some(t) => t,
            None => return Value::POISON,
        };
        match ir_ty {
            Ir::Integer(_) | Ir::Signed(_) | Ir::Unsigned(_) | Ir::Index => b.const_int(ty, 0),
            Ir::Float(_) => b.const_float(ty, 0.0),
            Ir::Ptr => b
                .op("llvm.mlir.zero")
                .result(ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON),
            Ir::Struct { fields, .. } => {
                let vals: SmallVec<[Value; 4]> = fields.iter().map(|f| self.zero_value(b, Ty::from_ir(f.ty))).collect();
                b.struct_make(ty, &vals)
            }
            Ir::Array { elem, len: Dim::Fixed(n) } => {
                let elem_z = self.zero_value(b, Ty::from_ir(elem));
                let vals: Vec<Value> = std::iter::repeat_n(elem_z, n as usize).collect();
                b.op("array.make")
                    .operands(&vals)
                    .result(ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON)
            }
            Ir::Vector { elem, dims } => {
                let mut lanes = 1usize;
                for d in dims {
                    if let VecDim::Fixed(k) = d {
                        lanes = lanes.saturating_mul(k as usize);
                    }
                }
                let elem_z = self.zero_value(b, Ty::from_ir(elem));
                let vals: Vec<Value> = std::iter::repeat_n(elem_z, lanes).collect();
                b.op("vector.from_elements")
                    .operands(&vals)
                    .result(ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON)
            }
            _ => b
                .op("llvm.mlir.zero")
                .result(ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON),
        }
    }

    /// `v` read as `to` (the same bytes): through the scratch slot of the larger of the two.
    pub(super) fn pun(&mut self, b: &mut Builder, v: Value, to: Ty) -> Value {
        if v.ty() == to {
            return v;
        }
        let slot = self.scratch.get(&to).or_else(|| self.scratch.get(&v.ty())).copied();
        let Some(slot) = slot else { return Value::POISON };
        b.op("llvm.store").operand(v).operand(slot).build();
        b.op("llvm.load").operand(slot).result(to).build().iter().next().copied().unwrap_or(Value::POISON)
    }
}
