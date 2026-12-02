//! Compile-time values written into code (frontend-syntax.md section 40): what `#run e` computed, and a constant read by
//! name (`answer :: #run fib(30)`, then `answer`). A value is written by its type as IR constants: an integer, a `bool`, a
//! float, `()` (nothing), a tuple, a struct field by field, a payload-less enum's tag, and bytes as a `Slice(u8)` (a
//! read-only global) or a struct of one such field (`str`).

use dark_lang_dil::builder::prelude::*;
use smallvec::SmallVec;

use super::{FnCx, Lowerer};
use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::syntax::NodeId;
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> FnCx<'a> {
    /// The compile-time value `v` of type `ty`, as IR constants; none for a type of no run-time value (`()`).
    pub(super) fn constant(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ty: TypeId, v: &CtValue) -> Result<Option<Value>, String> {
        let Some(ir) = self.ir(lw, n, ty)? else { return Ok(None) };
        let cant = |fx: &Self| fx.not_yet(n, &format!("a compile-time `{}` written into code", crate::types::display::name(fx.s, ty)));
        match (self.s.types.get(ty), v) {
            (Type::Int { lanes: 1, .. } | Type::Index { .. }, CtValue::Int(i)) => Ok(Some(b.const_int(ir, *i))),
            (Type::Mask { lanes: 1 }, CtValue::Bool(x)) => Ok(Some(b.const_bool(*x))),
            (Type::Float { lanes: 1, .. }, CtValue::Float(bits)) => Ok(Some(b.const_float(ir, f64::from_bits(*bits)))),
            (Type::Tuple { elems, .. }, CtValue::Tuple(values)) if elems.len() == values.len() => {
                let elems: &'a [TypeId] = elems;
                let mut fields = SmallVec::<[Value; 4]>::new();
                for (&t, v) in elems.iter().zip(values.iter()) {
                    fields.push(self.field(lw, b, n, t, v)?);
                }
                Ok(Some(b.struct_make(ir, &fields)))
            }
            (Type::Nominal { entity, args }, _) => {
                let (entity, args): (_, &'a [CtValue]) = (*entity, args);
                // bytes: a `Slice(u8)`, or a struct of one such field (`str`)
                if let CtValue::Bytes(bytes) = v {
                    if Some(entity) == self.s.well_known.slice {
                        return self.bytes(lw, b, n, bytes).map(Some);
                    }
                    let Some((_, h, _)) = self.record(ty) else { return Err(cant(self)) };
                    let fields: SmallVec<[_; 2]> = h.fields.iter().filter(|f| !f.compile_time).collect();
                    let [only] = fields.as_slice() else { return Err(cant(self)) };
                    let fty = crate::types::subst::subst(self.s, only.ty, entity, args);
                    let inner = self.field(lw, b, n, fty, v)?;
                    return Ok(Some(if self.transparent(h) { inner } else { b.struct_make(ir, &[inner]) }));
                }
                match (self.s.entities.get(entity).kind, self.s.entities.header(entity), v) {
                    (EntityKind::Struct, Some(Header::Record(h)), CtValue::Record(values)) => {
                        let mut fields = SmallVec::<[Value; 4]>::new();
                        for f in h.fields.iter().filter(|f| !f.compile_time) {
                            let Some((_, fv)) = values.iter().find(|(name, _)| *name == f.name) else { return Err(cant(self)) };
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, args);
                            fields.push(self.field(lw, b, n, fty, fv)?);
                        }
                        if self.transparent(h) {
                            return fields.into_iter().next().map(Some).ok_or_else(|| cant(self));
                        }
                        Ok(Some(b.struct_make(ir, &fields)))
                    }
                    // an enum variant (payload-less or payload-bearing, such as `Option(T)`)
                    (EntityKind::Enum, Some(Header::Enum(_)), CtValue::Variant { ty: e, index }) if *e == entity => {
                        self.const_variant(lw, b, n, ty, *index, &[])
                    }
                    (EntityKind::Enum, Some(Header::Enum(_)), CtValue::VariantOf { ty: e, index, payload })
                        if *e == entity =>
                    {
                        self.const_variant(lw, b, n, ty, *index, payload)
                    }
                    _ => Err(cant(self)),
                }
            }
            _ => Err(cant(self)),
        }
    }

    /// Lowers a compile-time enum variant (with optional payload values) into its DIL representation.
    fn const_variant(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        n: NodeId,
        ty: TypeId,
        index: u32,
        payload: &[CtValue],
    ) -> Result<Option<Value>, String> {
        let (tag_ty, storage) = self.enum_parts(lw, n, ty)?;
        let tag = self.tag_value(n, ty, index)?;
        let Some((enum_ir, storage_ty)) = storage else {
            return Ok(Some(b.const_int(tag_ty, tag)));
        };
        let (pty, _) = self.payload_ir(lw, n, ty, index)?;
        let stored = match pty {
            Some(pty) => {
                let ptys = self.payload_types(n, ty, index)?;
                if ptys.len() != payload.len() {
                    return Err(self.not_yet(n, "a compile-time enum variant with mismatched payload"));
                }
                let mut values = SmallVec::<[Value; 2]>::new();
                for (&pt, pv) in ptys.iter().zip(payload.iter()) {
                    values.push(self.field(lw, b, n, pt, pv)?);
                }
                let p = match values.as_slice() {
                    [one] => *one,
                    many => b.struct_make(pty, many),
                };
                self.pun(b, p, storage_ty)
            }
            None => {
                let slot = self
                    .scratch
                    .get(&storage_ty)
                    .copied()
                    .ok_or_else(|| self.not_yet(n, "an enum with no storage slot"))?;
                b.op("llvm.load")
                    .operand(slot)
                    .result(storage_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON)
            }
        };
        let tag = b.const_int(tag_ty, tag);
        Ok(Some(b.struct_make(enum_ir, &[tag, stored])))
    }

    /// A field's or an element's value: a `()` one is an empty struct in its aggregate's layout.
    fn field(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ty: TypeId, v: &CtValue) -> Result<Value, String> {
        match self.constant(lw, b, n, ty, v)? {
            Some(value) => Ok(value),
            None => Ok(b.struct_make(self.empty(lw, n)?, &[])),
        }
    }
}
