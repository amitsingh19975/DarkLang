//! Enum variant construction, tag extraction, and payload punning for [`FnCx`].

use dark_lang_dil::builder::prelude::*;
use smallvec::SmallVec;

use super::expr::tuple_field_name;
use super::{FnCx, Lowerer};
use crate::desugar::core::CoreId;
use crate::ids::TypeId;
use crate::syntax::NodeId;
use crate::types::header::Header;
use crate::types::ty::Type;

impl FnCx<'_> {
    /// The enum `ty`'s IR: its tag's type, and its payload storage's when a variant has one.
    pub(super) fn enum_parts(&self, lw: &mut Lowerer, at: NodeId, ty: TypeId) -> Result<(Ty, Option<(Ty, Ty)>), String> {
        let ir = self.ir(lw, at, ty)?.ok_or_else(|| self.not_yet(at, "an enum of no run-time value"))?;
        let ctx = self.s.vm.context();
        match ctx.get_type(ir.ir()) {
            Some(dark_lang_dil::parser::ir::types::Type::Struct { fields, .. }) if fields.len() == 2 => {
                Ok((Ty::from_ir(fields[0].ty), Some((ir, Ty::from_ir(fields[1].ty)))))
            }
            _ => Ok((ir, None)),
        }
    }

    /// The tag value of variant `index` of the enum `ty`.
    pub(super) fn tag_value(&self, at: NodeId, ty: TypeId, index: u32) -> Result<i128, String> {
        let Type::Nominal { entity, .. } = self.s.types.get(ty) else { return Err(self.not_yet(at, "a variant of a type that is no enum")) };
        let Some(Header::Enum(h)) = self.s.entities.header(*entity) else { return Err(self.not_yet(at, "a variant of a type that is no enum")) };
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

    /// The tag of `v`, an enum of type `ty`.
    pub(super) fn tag_of(&mut self, lw: &mut Lowerer, at: NodeId, ty: TypeId, v: Value, b: &mut Builder) -> Result<Value, String> {
        let (_, storage) = self.enum_parts(lw, at, ty)?;
        Ok(if storage.is_some() { b.struct_extract(v, "tag") } else { v })
    }

    /// The payload types of variant `index` of `ty` (in this instance).
    pub(super) fn payload_types(&self, at: NodeId, ty: TypeId, index: u32) -> Result<SmallVec<[TypeId; 2]>, String> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else { return Err(self.not_yet(at, "a variant of a type that is no enum")) };
        let Some(Header::Enum(h)) = self.s.entities.header(*entity) else { return Err(self.not_yet(at, "a variant of a type that is no enum")) };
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

    /// Variant `index` of the enum `ty` with its payload: the tag, and the payload put in the storage.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn variant(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, ty: TypeId, index: u32, payload: &[CoreId]) -> Result<Option<Value>, String> {
        let (tag_ty, storage) = self.enum_parts(lw, at, ty)?;
        let tag = self.tag_value(at, ty, index)?;
        let Some((ir, storage)) = storage else {
            // no variant has a payload: the value is its tag (or nothing, for one variant)
            return Ok(self.ir(lw, at, ty)?.map(|_| b.const_int(tag_ty, tag)));
        };
        let mut values = SmallVec::<[Value; 2]>::new();
        for &p in payload {
            values.push(self.field_value(lw, b, source, p)?);
        }
        let (pty, _) = self.payload_ir(lw, at, ty, index)?;
        let stored = match pty {
            Some(pty) => {
                let p = match values.as_slice() {
                    [one] => *one,
                    many => b.struct_make(pty, many),
                };
                self.pun(b, p, storage)
            }
            // no payload: whatever the storage holds
            None => {
                let slot = self.scratch.get(&storage).copied().ok_or_else(|| self.not_yet(at, "an enum with no storage slot"))?;
                b.op("llvm.load").operand(slot).result(storage).build().iter().next().copied().unwrap_or(Value::POISON)
            }
        };
        self.locate(b, source, at);
        let tag = b.const_int(tag_ty, tag);
        Ok(Some(b.struct_make(ir, &[tag, stored])))
    }

    /// Payload value `field` of `v` (an enum of type `ety` that is its variant `index`), of type `ty`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn payload(&mut self, lw: &mut Lowerer, b: &mut Builder, at: NodeId, ety: TypeId, v: Value, index: u32, field: u32, ty: TypeId) -> Result<Option<Value>, String> {
        let (_, storage) = self.enum_parts(lw, at, ety)?;
        let (_, _) = storage.ok_or_else(|| self.not_yet(at, "a payload of an enum with none"))?;
        let (pty, count) = self.payload_ir(lw, at, ety, index)?;
        let pty = pty.ok_or_else(|| self.not_yet(at, "a payload of a variant with none"))?;
        let stored = b.struct_extract(v, "payload");
        let p = self.pun(b, stored, pty);
        if self.ir(lw, at, ty)?.is_none() {
            return Ok(None);
        }
        if count == 1 {
            return Ok(Some(p));
        }
        Ok(Some(b.struct_extract(p, &tuple_field_name(field))))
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
