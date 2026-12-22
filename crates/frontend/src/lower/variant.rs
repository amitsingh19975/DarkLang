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
use dark_lang_dil::parser::ir::types::{StructLayout, Type as Ir};
use smallvec::SmallVec;

use super::expr::tuple_field_name;
use super::{FnCx, Lowerer};
use crate::desugar::core::CoreId;
use crate::ids::TypeId;
use crate::syntax::NodeId;
use crate::types::header::Header;
use crate::types::layout::{EnumLayout, NicheStep, SizeStop};
use crate::types::ty::Type;

impl FnCx<'_> {
    /// Computes (and caches) the full [`EnumLayout`] for enum type `ty`, recording scheduler waits on `lw.need`.
    pub(super) fn enum_layout(&self, lw: &mut Lowerer, at: NodeId, ty: TypeId) -> Result<EnumLayout, String> {
        if let Some(el) = lw.enum_layouts.get(&ty) {
            return Ok(el.clone());
        }
        match self.sizer(lw).enum_layout_of(ty) {
            Ok(el) => {
                lw.enum_layouts.insert(ty, el.clone());
                Ok(el)
            }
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
            EnumLayout::Niche { ir, niche, .. } => {
                let mut cur = Ty::from_ir(ir);
                for step in &niche.path {
                    match step {
                        NicheStep::Field { index, .. } => {
                            let next = match self.s.vm.context().get_type(cur.ir()) {
                                Some(Ir::Struct { fields, .. }) => fields.get(*index).map(|f| Ty::from_ir(f.ty)),
                                _ => None,
                            };
                            if let Some(n) = next {
                                cur = n;
                            } else {
                                break;
                            }
                        }
                        NicheStep::ArrayElem0 => {
                            let next = match self.s.vm.context().get_type(cur.ir()) {
                                Some(Ir::Array { elem, .. }) => Some(Ty::from_ir(*elem)),
                                _ => None,
                            };
                            if let Some(n) = next {
                                cur = n;
                            } else {
                                break;
                            }
                        }
                        NicheStep::FlatTag { tag_ir } => {
                            out.push(cur);
                            cur = Ty::from_ir(*tag_ir);
                        }
                    }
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
        h.variants.get(index as usize).map(|v| v.tag).ok_or_else(|| self.not_yet(at, "a variant the enum doesn't have"))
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
                Ok(self.test_niche_leaf(b, leaf, &niche, data_variant, &unit_niches, index))
            }
        }
    }

    /// Evaluates whether an extracted niche `leaf` matches variant `index`.
    fn test_niche_leaf(
        &self,
        b: &mut Builder,
        mut leaf: Value,
        niche: &crate::types::layout::Niche,
        data_variant: u32,
        unit_niches: &[(u32, u128)],
        index: u32,
    ) -> Value {
        if niche.is_ptr {
            let ptr_val = if niche.is_memref {
                let ptr_ty = b.ptr();
                b.op("memref.as_ptr")
                    .operand(leaf)
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON)
            } else {
                leaf
            };
            if unit_niches.len() == 1 && unit_niches[0].1 == 0 {
                let ptr_ty = b.ptr();
                let null_ptr = b
                    .op("llvm.mlir.zero")
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                // LLVM `ICmpPredicate`: 0 = eq, 1 = ne. Avoids `llvm.ptrtoint` so LLVM keeps pointer provenance.
                let pred_code: i64 = if index == data_variant { 1 } else { 0 };
                let i1_ty = b.i1();
                let i64_ty = b.i64();
                return b
                    .op("llvm.icmp")
                    .operand(ptr_val)
                    .operand(null_ptr)
                    .result(i1_ty)
                    .attr("predicate", dark_lang_dil::builder::prelude::Attr::TypedInt(pred_code.into(), i64_ty))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
            }
            // Multi-niche or non-zero alignment-derived pointer niche (`1..alignOf(T)`):
            // inspect the numeric address via `llvm.ptrtoint` and reuse the integer niche test below.
            let int_ty = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(niche.storage_bits)));
            leaf = b
                .op("llvm.ptrtoint")
                .operand(ptr_val)
                .result(int_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);
        }
        if let Some(&(_, nv)) = unit_niches.iter().find(|&&(vi, _)| vi == index) {
            let want = b.const_int(leaf.ty(), nv as i128);
            b.cmpi(IntPredicate::Eq, leaf, want)
        } else if unit_niches.len() == 1 {
            let want = b.const_int(leaf.ty(), unit_niches[0].1 as i128);
            b.cmpi(IntPredicate::Ne, leaf, want)
        } else {
            // Data variant with `k > 1` unit variants: `(leaf - niche.start) u>= k` (wrapping mod 2^storage_bits).
            let start = b.const_int(leaf.ty(), niche.start as i128);
            let diff = b.subi(leaf, start);
            let k = b.const_int(leaf.ty(), unit_niches.len() as i128);
            b.cmpi(IntPredicate::Uge, diff, k)
        }
    }

    /// Walks `path` through nested structs/arrays/flat tags to compute `(byte_offset, leaf_ir_ty)`.
    fn niche_leaf_offset_and_ty(
        &self,
        module: &dark_lang_dil::parser::ir::module::Module,
        mut cur_ty: dark_lang_dil::parser::ir::ids::TypeId,
        path: &[NicheStep],
    ) -> Option<(u64, Ty)> {
        let ctx = self.s.vm.context();
        let mut offset = 0u64;
        for step in path {
            match step {
                NicheStep::Field { index, .. } => {
                    let offsets = dark_lang_dil::parser::ir::layout::field_offsets(module, ctx, cur_ty)?;
                    offset = offset.checked_add(*offsets.get(*index)?)?;
                    let Some(Ir::Struct { fields, .. }) = ctx.get_type(cur_ty) else {
                        return None;
                    };
                    cur_ty = fields.get(*index)?.ty;
                }
                NicheStep::ArrayElem0 => {
                    let Some(Ir::Array { elem, .. }) = ctx.get_type(cur_ty) else {
                        return None;
                    };
                    cur_ty = *elem;
                }
                NicheStep::FlatTag { tag_ir } => {
                    cur_ty = *tag_ir;
                }
            }
        }
        Some((offset, Ty::from_ir(cur_ty)))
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
                let leaf = if niche.is_memref {
                    let leaf_ty = self.niche_leaf_ty(enum_ty, &niche.path);
                    let niche_ptr = self.emit_niche_ptr(b, niche.storage_bits, nv);
                    let zero_len = b.const_index(0);
                    b.op("memref.from_ptr")
                        .operand(niche_ptr)
                        .operand(zero_len)
                        .result(leaf_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON)
                } else if niche.is_ptr {
                    self.emit_niche_ptr(b, niche.storage_bits, nv)
                } else {
                    let leaf_ty = self.niche_leaf_ty(enum_ty, &niche.path);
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
                        fields.push(self.poison_value(b, fty));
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
                    None => self.poison_value(b, storage),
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

    /// Follows `path` through nested structs, fixed arrays (elem 0), and flattened enum offset-0 tags to read the scalar niche leaf.
    fn extract_niche_leaf(&mut self, b: &mut Builder, mut v: Value, path: &[NicheStep]) -> Value {
        for step in path {
            v = match step {
                NicheStep::Field { name, .. } => b.struct_extract(v, name),
                NicheStep::ArrayElem0 => {
                    let elem_ty = match self.s.vm.context().get_type(v.ty().ir()) {
                        Some(Ir::Array { elem, .. }) => Ty::from_ir(*elem),
                        _ => return v,
                    };
                    b.op("array.extract")
                        .operand(v)
                        .attr("field", dark_lang_dil::builder::prelude::Attr::str("0"))
                        .result(elem_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON)
                }
                NicheStep::FlatTag { tag_ir } => self.pun(b, v, Ty::from_ir(*tag_ir)),
            };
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
        let NicheStep::Field { index: field_index, .. } = first else {
            return v;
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
            if i == *field_index {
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
        let NicheStep::Field { index: field_index, .. } = first else {
            return v;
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
            if i == *field_index {
                rebuilt.push(self.narrow_niche_value(b, fv, dty, rest));
            } else {
                rebuilt.push(fv);
            }
        }
        b.struct_make(payload_ty, &rebuilt)
    }

    /// Builds a unit-variant value of `cur_ty` placing `leaf` at `path` and `ub.poison` in unused sibling fields/elements.
    fn build_niche_struct(&mut self, b: &mut Builder, cur_ty: Ty, path: &[NicheStep], leaf: Value) -> Value {
        let Some((first, rest)) = path.split_first() else {
            return leaf;
        };
        match first {
            NicheStep::Field { index, .. } => {
                let field_tys: SmallVec<[Ty; 4]> = match self.s.vm.context().get_type(cur_ty.ir()) {
                    Some(Ir::Struct { fields, .. }) => fields.iter().map(|f| Ty::from_ir(f.ty)).collect(),
                    _ => return leaf,
                };
                let mut vals = SmallVec::<[Value; 4]>::with_capacity(field_tys.len());
                for (i, &fty) in field_tys.iter().enumerate() {
                    if i == *index {
                        vals.push(self.build_niche_struct(b, fty, rest, leaf));
                    } else {
                        vals.push(self.poison_value(b, fty));
                    }
                }
                b.struct_make(cur_ty, &vals)
            }
            NicheStep::ArrayElem0 => {
                let (elem_ty, len) = match self.s.vm.context().get_type(cur_ty.ir()) {
                    Some(Ir::Array { elem, len: dark_lang_dil::parser::ir::types::Dim::Fixed(n) }) => {
                        (Ty::from_ir(*elem), *n as usize)
                    }
                    _ => return leaf,
                };
                let elem0 = self.build_niche_struct(b, elem_ty, rest, leaf);
                let mut elems = SmallVec::<[Value; 16]>::with_capacity(len);
                elems.push(elem0);
                for _ in 1..len {
                    elems.push(self.poison_value(b, elem_ty));
                }
                b.op("array.make")
                    .operands(&elems)
                    .result(cur_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON)
            }
            NicheStep::FlatTag { tag_ir } => {
                let inner = self.build_niche_struct(b, Ty::from_ir(*tag_ir), rest, leaf);
                self.pun(b, inner, cur_ty)
            }
        }
    }

    /// Materializes a pointer niche sentinel (`llvm.mlir.zero` for `0`, `llvm.inttoptr(nv)` for alignment-derived niches `nv > 0`).
    fn emit_niche_ptr(&self, b: &mut Builder, storage_bits: u32, nv: u128) -> Value {
        let ptr_ty = b.ptr();
        if nv == 0 {
            b.op("llvm.mlir.zero")
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON)
        } else {
            let int_ty = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(storage_bits)));
            let c = b.const_int(int_ty, nv as i128);
            b.op("llvm.inttoptr")
                .operand(c)
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON)
        }
    }

    /// The value of an inactive payload field: arbitrary, but never poison where it is a scalar.
    ///
    /// LLVM packs neighbouring small fields into one integer store (a `.none`'s payload and its tag become one `i64`). One poison
    /// field would make the whole word poison, and the store, tag included, would be deleted. `llvm.freeze` keeps the dead bytes
    /// free to hold anything while staying defined.
    pub(super) fn poison_value(&self, b: &mut Builder, ty: Ty) -> Value {
        match self.s.vm.context().get_type(ty.ir()).cloned() {
            Some(Ir::Struct { fields, .. }) => {
                let vals: SmallVec<[Value; 4]> = fields.iter().map(|f| self.poison_value(b, Ty::from_ir(f.ty))).collect();
                b.struct_make(ty, &vals)
            }
            Some(Ir::Index) => b.const_int(ty, 0),
            kind => {
                let poison = b.op("ub.poison").result(ty).build().iter().next().copied().unwrap_or(Value::POISON);
                if !matches!(kind, Some(Ir::Integer(_) | Ir::Float(_) | Ir::Vector { .. })) {
                    // pointers, arrays and buffer descriptors are not packed with their neighbours
                    return poison;
                }
                b.op("llvm.freeze").operand(poison).result(ty).build().iter().next().copied().unwrap_or(Value::POISON)
            }
        }
    }

    /// Walks `path` through nested `Ir::Struct`s, `Ir::Array`s, and `TaggedFlat` tags to recover the leaf IR type.
    fn niche_leaf_ty(&self, mut cur_ty: Ty, path: &[NicheStep]) -> Ty {
        let ctx = self.s.vm.context();
        for step in path {
            match step {
                NicheStep::Field { index, .. } => {
                    if let Some(Ir::Struct { fields, .. }) = ctx.get_type(cur_ty.ir())
                        && let Some(f) = fields.get(*index)
                    {
                        cur_ty = Ty::from_ir(f.ty);
                    } else {
                        break;
                    }
                }
                NicheStep::ArrayElem0 => {
                    if let Some(Ir::Array { elem, .. }) = ctx.get_type(cur_ty.ir()) {
                        cur_ty = Ty::from_ir(*elem);
                    } else {
                        break;
                    }
                }
                NicheStep::FlatTag { tag_ir } => {
                    cur_ty = Ty::from_ir(*tag_ir);
                }
            }
        }
        cur_ty
    }

    /// Zero-spill `Kind::Is` directly from an addressable `!llvm.ptr` pointing to an enum value.
    /// Returns `Ok(None)` when the layout is better handled by loading the SSA value (e.g. `Niche`).
    pub(super) fn is_variant_from_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ety: TypeId,
        ptr: Value,
        index: u32,
    ) -> Result<Option<Value>, String> {
        match self.enum_layout(lw, at, ety)? {
            EnumLayout::Empty { .. } | EnumLayout::SingleVariant { .. } => Ok(Some(b.const_bool(true))),
            EnumLayout::UnitTag { ir, .. } => {
                let tag = b
                    .op("llvm.load")
                    .operand(ptr)
                    .result(Ty::from_ir(ir))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                let want = b.const_int(tag.ty(), self.tag_value(at, ety, index)?);
                Ok(Some(b.cmpi(IntPredicate::Eq, tag, want)))
            }
            EnumLayout::TaggedFlat { tag_ir, .. } => {
                // In `TaggedFlat`, the tag ALWAYS lives at byte offset 0.
                let tag = b
                    .op("llvm.load")
                    .operand(ptr)
                    .result(Ty::from_ir(tag_ir))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                let want = b.const_int(tag.ty(), self.tag_value(at, ety, index)?);
                Ok(Some(b.cmpi(IntPredicate::Eq, tag, want)))
            }
            EnumLayout::SingleDataTagged { ir, tag_ir, .. } | EnumLayout::Tagged { ir, tag_ir, .. } => {
                let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir) else {
                    return Ok(None);
                };
                let tag_ptr = self.gep_byte_offset(b, at, ptr, offsets[0])?;
                let tag = b
                    .op("llvm.load")
                    .operand(tag_ptr)
                    .result(Ty::from_ir(tag_ir))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                let want = b.const_int(tag.ty(), self.tag_value(at, ety, index)?);
                Ok(Some(b.cmpi(IntPredicate::Eq, tag, want)))
            }
            EnumLayout::Niche { ir, data_variant, niche, unit_niches, .. } => {
                let Some((off, leaf_ty)) = self.niche_leaf_offset_and_ty(b.module(), ir, &niche.path) else {
                    return Ok(None);
                };
                let leaf_ptr = self.gep_byte_offset(b, at, ptr, off)?;
                let leaf = b
                    .op("llvm.load")
                    .operand(leaf_ptr)
                    .result(leaf_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                Ok(Some(self.test_niche_leaf(b, leaf, &niche, data_variant, &unit_niches, index)))
            }
        }
    }

    /// Zero-spill `Kind::Payload` directly from an addressable `!llvm.ptr` pointing to an enum value.
    /// Returns `Ok(None)` when the caller should fall back to SSA extraction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn payload_from_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ety: TypeId,
        ptr: Value,
        index: u32,
        field: u32,
        ty: TypeId,
    ) -> Result<Option<Value>, String> {
        let Some(field_ir) = self.ir(lw, at, ty)? else {
            return Ok(None);
        };
        match self.enum_layout(lw, at, ety)? {
            EnumLayout::TaggedFlat { variants, .. } => {
                let Some(fv) = variants.get(index as usize).and_then(|v| v.as_ref()) else {
                    return Ok(None);
                };
                let Some(pos) = fv.field_order.iter().position(|&fi| fi == field as usize) else {
                    return Ok(None);
                };
                let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), fv.struct_ir) else {
                    return Ok(None);
                };
                let fptr = self.gep_byte_offset(b, at, ptr, offsets[1 + pos])?;
                let loaded = b
                    .op("llvm.load")
                    .operand(fptr)
                    .result(field_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                Ok(Some(loaded))
            }
            EnumLayout::SingleDataTagged { ir, .. } => {
                let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir) else {
                    return Ok(None);
                };
                let Some(&off) = offsets.get(1 + field as usize) else {
                    return Ok(None);
                };
                let fptr = self.gep_byte_offset(b, at, ptr, off)?;
                let loaded = b
                    .op("llvm.load")
                    .operand(fptr)
                    .result(field_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                Ok(Some(loaded))
            }
            EnumLayout::Tagged { ir, .. } => {
                let (pty, count) = self.payload_ir(lw, at, ety, index)?;
                let Some(pty) = pty else {
                    return Ok(None);
                };
                let Some(outer_offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir) else {
                    return Ok(None);
                };
                let Some(&base_off) = outer_offsets.get(1) else {
                    return Ok(None);
                };
                let mut off = base_off;
                if count > 1 {
                    let Some(inner_offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), pty.ir()) else {
                        return Ok(None);
                    };
                    let Some(&field_off) = inner_offsets.get(field as usize) else {
                        return Ok(None);
                    };
                    off += field_off;
                }
                let fptr = self.gep_byte_offset(b, at, ptr, off)?;
                let loaded = b
                    .op("llvm.load")
                    .operand(fptr)
                    .result(field_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                Ok(Some(loaded))
            }
            EnumLayout::Niche { ir, payload_ir, payload_tys, .. } if ir == payload_ir => {
                // Unwidened niche layout has byte-identical memory layout to `payload_ir`.
                let fptr = if payload_tys.len() == 1 {
                    ptr
                } else {
                    let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), payload_ir) else {
                        return Ok(None);
                    };
                    let Some(&off) = offsets.get(field as usize) else {
                        return Ok(None);
                    };
                    self.gep_byte_offset(b, at, ptr, off)?
                };
                let loaded = b
                    .op("llvm.load")
                    .operand(fptr)
                    .result(field_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                Ok(Some(loaded))
            }
            EnumLayout::SingleVariant { ir, payload_tys, .. } => {
                let fptr = if payload_tys.len() == 1 {
                    ptr
                } else {
                    let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir) else {
                        return Ok(None);
                    };
                    let Some(&off) = offsets.get(field as usize) else {
                        return Ok(None);
                    };
                    self.gep_byte_offset(b, at, ptr, off)?
                };
                let loaded = b
                    .op("llvm.load")
                    .operand(fptr)
                    .result(field_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                Ok(Some(loaded))
            }
            _ => Ok(None),
        }
    }

    /// Extracts the integer discriminant of an enum local/expression for `cf.switch`, or returns `Ok(None)`
    /// if the enum layout doesn't have a single switchable integer tag (`Empty`, `SingleVariant`, `Niche`).
    pub(super) fn extract_enum_tag_for_switch(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        subject: CoreId,
        ety: TypeId,
    ) -> Result<Option<Value>, String> {
        let layout = self.enum_layout(lw, at, ety)?;
        match layout {
            EnumLayout::UnitTag { ir, tag_bits } if tag_bits <= 64 => {
                let v = if self.can_expr_ptr(subject) {
                    let ptr = self.expr_ptr(lw, b, source, subject)?;
                    b.op("llvm.load").operand(ptr).result(Ty::from_ir(ir)).build().iter().next().copied().unwrap_or(Value::POISON)
                } else {
                    self.lower(lw, b, source, subject)?.ok_or_else(|| self.not_yet(at, "enum of no value"))?
                };
                Ok(Some(v))
            }
            EnumLayout::SingleDataTagged { ir, tag_ir, tag_bits, .. }
            | EnumLayout::Tagged { ir, tag_ir, tag_bits, .. }
                if tag_bits <= 64 =>
            {
                if self.can_expr_ptr(subject)
                    && let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir)
                {
                    let ptr = self.expr_ptr(lw, b, source, subject)?;
                    let tag_ptr = self.gep_byte_offset(b, at, ptr, offsets[0])?;
                    let tag = b
                        .op("llvm.load")
                        .operand(tag_ptr)
                        .result(Ty::from_ir(tag_ir))
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                    return Ok(Some(tag));
                }
                let v = self.lower(lw, b, source, subject)?.ok_or_else(|| self.not_yet(at, "enum of no value"))?;
                Ok(Some(b.struct_extract(v, "tag")))
            }
            EnumLayout::TaggedFlat { tag_ir, tag_bits, .. } if tag_bits <= 64 => {
                if self.can_expr_ptr(subject) {
                    let ptr = self.expr_ptr(lw, b, source, subject)?;
                    let tag = b
                        .op("llvm.load")
                        .operand(ptr)
                        .result(Ty::from_ir(tag_ir))
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                    return Ok(Some(tag));
                }
                let v = self.lower(lw, b, source, subject)?.ok_or_else(|| self.not_yet(at, "enum of no value"))?;
                Ok(Some(self.pun(b, v, Ty::from_ir(tag_ir))))
            }
            _ => Ok(None),
        }
    }

    /// Result Location Semantics (RLS) for `Kind::Variant`: writes tag and lowers payload fields directly
    /// into `dst_ptr` without intermediate `struct.make` or `pun()` scratch copies.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn variant_into(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        index: u32,
        payload: &[CoreId],
        dst_ptr: Value,
    ) -> Result<(), String> {
        let layout = self.enum_layout(lw, at, ty)?;
        match layout {
            EnumLayout::SingleVariant { ir, payload_tys, .. } => {
                if self.ir(lw, at, ty)?.is_none() {
                    for &p in payload {
                        let _ = self.lower(lw, b, source, p)?;
                    }
                    return Ok(());
                }
                if payload.len() == 1 {
                    return self.lower_into(lw, b, source, payload[0], dst_ptr);
                }
                if let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir) {
                    for (fi, (&p, &pt)) in payload.iter().zip(payload_tys.iter()).enumerate() {
                        if self.ir(lw, at, pt)?.is_none() {
                            let _ = self.lower(lw, b, source, p)?;
                            continue;
                        }
                        let fptr = self.gep_byte_offset(b, at, dst_ptr, offsets[fi])?;
                        self.lower_into(lw, b, source, p, fptr)?;
                    }
                    return Ok(());
                }
            }
            EnumLayout::SingleDataTagged { ir, tag_ir, data_variant, payload_tys, .. } => {
                if let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir) {
                    let tag = b.const_int(Ty::from_ir(tag_ir), self.tag_value(at, ty, index)?);
                    let tag_ptr = self.gep_byte_offset(b, at, dst_ptr, offsets[0])?;
                    b.op("llvm.store").operand(tag).operand(tag_ptr).build();
                    if index == data_variant {
                        for (fi, (&p, &pt)) in payload.iter().zip(payload_tys.iter()).enumerate() {
                            if self.ir(lw, at, pt)?.is_none() {
                                let _ = self.lower(lw, b, source, p)?;
                                continue;
                            }
                            let fptr = self.gep_byte_offset(b, at, dst_ptr, offsets[1 + fi])?;
                            self.lower_into(lw, b, source, p, fptr)?;
                        }
                    }
                    return Ok(());
                }
            }
            EnumLayout::TaggedFlat { tag_ir, variants, .. } => {
                let tag = b.const_int(Ty::from_ir(tag_ir), self.tag_value(at, ty, index)?);
                b.op("llvm.store").operand(tag).operand(dst_ptr).build();
                if let Some(fv) = variants.get(index as usize).and_then(|v| v.as_ref())
                    && let Some(offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), fv.struct_ir)
                {
                    for (pos, &fi) in fv.field_order.iter().enumerate() {
                        let p = payload[fi];
                        let pt = fv.payload_tys[fi];
                        if self.ir(lw, at, pt)?.is_none() {
                            let _ = self.lower(lw, b, source, p)?;
                            continue;
                        }
                        let fptr = self.gep_byte_offset(b, at, dst_ptr, offsets[1 + pos])?;
                        self.lower_into(lw, b, source, p, fptr)?;
                    }
                    return Ok(());
                }
                if variants.get(index as usize).is_some_and(|v| v.is_none()) {
                    return Ok(());
                }
            }
            EnumLayout::Tagged { ir, tag_ir, .. } => {
                if let Some(outer_offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), ir) {
                    let tag = b.const_int(Ty::from_ir(tag_ir), self.tag_value(at, ty, index)?);
                    let tag_ptr = self.gep_byte_offset(b, at, dst_ptr, outer_offsets[0])?;
                    b.op("llvm.store").operand(tag).operand(tag_ptr).build();
                    let (pty, count) = self.payload_ir(lw, at, ty, index)?;
                    if let Some(pty) = pty {
                        let payload_base = self.gep_byte_offset(b, at, dst_ptr, outer_offsets[1])?;
                        if count == 1 {
                            self.lower_into(lw, b, source, payload[0], payload_base)?;
                        } else if let Some(inner_offsets) = dark_lang_dil::parser::ir::layout::field_offsets(b.module(), self.s.vm.context(), pty.ir()) {
                            let ptys = self.payload_types(at, ty, index)?;
                            for (fi, (&p, &pt)) in payload.iter().zip(ptys.iter()).enumerate() {
                                if self.ir(lw, at, pt)?.is_none() {
                                    let _ = self.lower(lw, b, source, p)?;
                                    continue;
                                }
                                let fptr = self.gep_byte_offset(b, at, payload_base, inner_offsets[fi])?;
                                self.lower_into(lw, b, source, p, fptr)?;
                            }
                        } else {
                            let v = self.variant(lw, b, source, at, ty, index, payload)?;
                            if let Some(v) = v {
                                b.op("llvm.store").operand(v).operand(dst_ptr).build();
                            }
                        }
                    }
                    return Ok(());
                }
            }
            _ => {}
        }
        if let Some(v) = self.variant(lw, b, source, at, ty, index, payload)? {
            b.op("llvm.store").operand(v).operand(dst_ptr).build();
        }
        Ok(())
    }

    /// `v` read as `to` (the same bytes): scalar fast paths (`arith.bitcast`, `arith.trunci`,
    /// `llvm.ptrtoint`/`inttoptr`) before falling back to the scratch slot for aggregates.
    pub(super) fn pun(&mut self, b: &mut Builder, v: Value, to: Ty) -> Value {
        if v.ty() == to {
            return v;
        }
        let (src_ty, dst_ty) = {
            let ctx = self.s.vm.context();
            (ctx.get_type(v.ty().ir()).cloned(), ctx.get_type(to.ir()).cloned())
        };
        let scalar_bits = |t: &Ir| -> Option<u32> {
            match *t {
                Ir::Integer(bits) => Some(bits),
                Ir::Float(fk) => match fk {
                    dark_lang_dil::parser::ir::types::FloatKind::F16
                    | dark_lang_dil::parser::ir::types::FloatKind::BF16 => Some(16),
                    dark_lang_dil::parser::ir::types::FloatKind::F32 => Some(32),
                    dark_lang_dil::parser::ir::types::FloatKind::F64 => Some(64),
                    dark_lang_dil::parser::ir::types::FloatKind::F128 => Some(128),
                    _ => None,
                },
                _ => None,
            }
        };
        let ptr_bits = self.s.rules.pointer_width;
        let little_endian = self.s.build.target.is_little_endian();
        if let (Some(st), Some(dt)) = (src_ty, dst_ty) {
            match (&st, &dt) {
                (Ir::Integer(sb), Ir::Integer(db)) if *sb > *db && little_endian => {
                    return b
                        .op("arith.trunci")
                        .operand(v)
                        .result(to)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                }
                (Ir::Integer(sb), Ir::Integer(db)) if *sb < *db && little_endian => {
                    return b
                        .op("arith.extui")
                        .operand(v)
                        .result(to)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                }
                (Ir::Index, Ir::Integer(db)) if *db == ptr_bits => {
                    return b.index_castui(v, to);
                }
                (Ir::Integer(sb), Ir::Index) if *sb == ptr_bits => {
                    return b.index_castui(v, to);
                }
                (Ir::Index, Ir::Integer(db)) if *db < ptr_bits && little_endian => {
                    let w = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(ptr_bits)));
                    let as_int = b.index_castui(v, w);
                    return b.trunci(as_int, to);
                }
                (Ir::Integer(sb), Ir::Index) if *sb < ptr_bits && little_endian => {
                    let w = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(ptr_bits)));
                    let ext = b.extui(v, w);
                    return b.index_castui(ext, to);
                }
                (Ir::Ptr, Ir::Integer(db)) if *db == ptr_bits => {
                    return b
                        .op("llvm.ptrtoint")
                        .operand(v)
                        .result(to)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                }
                (Ir::Integer(sb), Ir::Ptr) if *sb == ptr_bits => {
                    return b
                        .op("llvm.inttoptr")
                        .operand(v)
                        .result(to)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                }
                (Ir::Ptr, Ir::Index) => {
                    let w = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(ptr_bits)));
                    let as_int = b
                        .op("llvm.ptrtoint")
                        .operand(v)
                        .result(w)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                    return b.index_castui(as_int, to);
                }
                (Ir::Index, Ir::Ptr) => {
                    let w = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(ptr_bits)));
                    let as_int = b.index_castui(v, w);
                    return b
                        .op("llvm.inttoptr")
                        .operand(as_int)
                        .result(to)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                }
                (Ir::Float(_), Ir::Integer(db))
                    if little_endian && scalar_bits(&st).is_some_and(|sb| sb < *db) =>
                {
                    let sb = scalar_bits(&st).unwrap();
                    let mid = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(sb)));
                    let bits = b
                        .op("arith.bitcast")
                        .operand(v)
                        .result(mid)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                    return b.extui(bits, to);
                }
                (Ir::Integer(sb), Ir::Float(_))
                    if little_endian && scalar_bits(&dt).is_some_and(|db| *sb > db) =>
                {
                    let db = scalar_bits(&dt).unwrap();
                    let mid = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(db)));
                    let low = b.trunci(v, mid);
                    return b
                        .op("arith.bitcast")
                        .operand(low)
                        .result(to)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                }
                _ if scalar_bits(&st).is_some() && scalar_bits(&st) == scalar_bits(&dt) => {
                    return b
                        .op("arith.bitcast")
                        .operand(v)
                        .result(to)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                }
                _ => {}
            }
        }
        let slot = self.scratch.get(&to).or_else(|| self.scratch.get(&v.ty())).copied();
        let Some(slot) = slot else { return Value::POISON };
        b.op("llvm.store").operand(v).operand(slot).build();
        b.op("llvm.load").operand(slot).result(to).build().iter().next().copied().unwrap_or(Value::POISON)
    }
}
