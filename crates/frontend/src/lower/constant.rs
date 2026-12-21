//! Compile-time values written into code (frontend-syntax.md section 40): what `#run e` computed, and a constant read by
//! name (`answer :: #run fib(30)`, then `answer`). A value is written by its type as IR constants: integers, `bool`,
//! floats (including `f128`), SIMD vectors, `()` (nothing), tuples, fixed arrays, structs field by field, payload-less
//! and payload-bearing enums, `str` / `Slice(T)` (as read-only relocatable globals), and pointers (`Ptr(T)` into
//! relocatable [`ConstArena`] globals).

use dark_lang_common::index::Index;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::ir::ids::TypeId as IrType;
use dark_lang_dil::parser::ir::layout::{layout_for, physical_order_for};
use dark_lang_dil::parser::ir::types::Type as Ir;
use dark_lang_dil::vm::memory::put_uint;
use smallvec::SmallVec;

use super::{FnCx, Lowerer};
use crate::comptime::value::{CtPtr, CtValue};
use crate::ids::TypeId;
use crate::session::Session;
use crate::syntax::NodeId;
use crate::types::header::Header;
use crate::types::ty::{FloatFormat, Type};
use crate::units::entity::EntityKind;

impl<'a> FnCx<'a> {
    /// Emits a deduplicated read-only `.rodata` global for a compile-time aggregate constant
    /// (`Variant`, `VariantOf`, `Record`, `Tuple`, `Array`) and returns its `!llvm.ptr` via a
    /// single `llvm.mlir.addressof` op. Returns `Ok(None)` in comptime VM mode or if the value
    /// cannot be serialized into static bytes (caller falls back to inline construction).
    pub(super) fn const_aggregate_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        n: NodeId,
        ty: TypeId,
        v: &CtValue,
    ) -> Result<Option<Value>, String> {
        if lw.reuse {
            return Ok(None);
        }
        if !matches!(
            v,
            CtValue::Variant { .. }
                | CtValue::VariantOf { .. }
                | CtValue::Record(_)
                | CtValue::Tuple(_)
                | CtValue::Array(_)
        ) {
            return Ok(None);
        }
        let Some(ir_ty) = self.ir(lw, n, ty)? else {
            return Ok(None);
        };
        let Some(layout) = layout_for(self.s.rules, self.s.vm.context(), ir_ty.ir()) else {
            return Ok(None);
        };
        let size = layout.size as usize;
        if size == 0 {
            return Ok(None);
        }
        let mut bytes = vec![0u8; size];
        let mut relocs = Vec::new();
        if self.serialize_ct_into_bytes(lw, n, &mut bytes, &mut relocs, 0, ty, v).is_err() {
            return Ok(None);
        }
        let align = layout.align.clamp(1, 16384) as u32;
        let sym = lw.intern_const_global(bytes, align, relocs);
        let ptr_ty = b.ptr();
        let ptr = b
            .op("llvm.mlir.addressof")
            .attr("global_name", Attr::sym(sym))
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(n, "constant aggregate address"))?;
        Ok(Some(ptr))
    }

    /// The compile-time value `v` of type `ty`, as IR constants; none for a type of no run-time value (`()`).
    pub(super) fn constant(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ty: TypeId, v: &CtValue) -> Result<Option<Value>, String> {
        let Some(ir) = self.ir(lw, n, ty)? else { return Ok(None) };
        if lw.reuse && crate::types::layout::is_ct_handle_type(self.s, ty) {
            let handle = self.s.vm.handles().intern(v.clone());
            return Ok(Some(b.const_int(ir, i128::from(handle))));
        }
        let cant = |fx: &Self| fx.not_yet(n, &format!("a compile-time `{}` written into code", crate::types::display::name(fx.s, ty)));
        match (self.s.types.get(ty).clone(), v) {
            (Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. }, CtValue::Int(i)) => {
                Ok(Some(b.const_int(ir, *i)))
            }
            // a whole number kept where a float is expected (`K: f32 : 3`; the checker allows only exact ones)
            (Type::Float { format, lanes: 1, scalable: false }, CtValue::Int(i)) if format != FloatFormat::F128 => {
                Ok(Some(b.const_float(ir, *i as f64)))
            }
            (Type::Int { lanes: 1, scalable: false, .. }, CtValue::WideInt(w)) => {
                Ok(Some(b.const_int(ir, (**w).clone())))
            }
            (Type::Int { bits, lanes, signed, scalable: false }, CtValue::Vector(vals)) if lanes > 1 && vals.len() == lanes as usize => {
                let elem_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                self.const_vector(lw, b, n, ir, elem_ty, vals)
            }
            (Type::Int { bits, lanes, signed, scalable: false }, CtValue::Array(vals)) if lanes > 1 && vals.len() == lanes as usize => {
                let elem_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                self.const_vector(lw, b, n, ir, elem_ty, vals)
            }
            (Type::Nominal { entity, .. }, CtValue::Loc { file, start, .. }) if Some(entity) == self.s.well_known.loc => {
                let index = self.loc_index(lw, *file, *start);
                Ok(Some(b.const_int(ir, i128::from(index))))
            }
            (Type::Mask { lanes: 1, scalable: false }, CtValue::Bool(x)) => Ok(Some(b.const_bool(*x))),
            (Type::Type, CtValue::Type(t)) => {
                let t = self.concrete(*t);
                // in the compile-time VM a type is the address of its record; a program only tells types apart
                let value = if lw.reuse { self.s.vm.type_value(t) as i64 } else { i64::from(t.value()) };
                Ok(Some(b.const_int(ir, value)))
            }
            (Type::Mask { lanes, scalable: false }, CtValue::Vector(vals)) if lanes > 1 && vals.len() == lanes as usize => {
                let elem_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
                self.const_vector(lw, b, n, ir, elem_ty, vals)
            }
            (Type::Mask { lanes, scalable: false }, CtValue::Array(vals)) if lanes > 1 && vals.len() == lanes as usize => {
                let elem_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
                self.const_vector(lw, b, n, ir, elem_ty, vals)
            }
            (Type::Float { format, lanes: 1, scalable: false }, CtValue::Float(bits)) => {
                let value = f64::from_bits(*bits);
                if value.is_finite() && !(value == 0.0 && value.is_sign_negative()) {
                    return Ok(Some(b.const_float(ir, value)));
                }
                // an infinity, a NaN or a negative zero is no number to write: its bits as an `f64`, then narrowed (which keeps what it is)
                let i64_ty = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(64)));
                let raw = b.const_int(i64_ty, i128::from(*bits as i64));
                let wide_ty = match format {
                    FloatFormat::F64 => ir,
                    _ => b.f64(),
                };
                let mut out = b.op("arith.bitcast").operand(raw).result(wide_ty).build().iter().next().copied();
                if format != FloatFormat::F64
                    && let Some(wide) = out
                {
                    let convert = if format == FloatFormat::F128 { "arith.extf" } else { "arith.truncf" };
                    out = b.op(convert).operand(wide).result(ir).build().iter().next().copied();
                }
                Ok(out)
            }
            (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, CtValue::Float128(bits)) => {
                let i128_ty = Ty::from_ir(self.s.vm.context().intern_type(Ir::Integer(128)));
                let raw = b.const_int(i128_ty, *bits as i128);
                let out = b.op("arith.bitcast").operand(raw).result(ir).build();
                Ok(out.iter().next().copied())
            }
            (Type::Float { format, lanes, scalable: false }, CtValue::Vector(vals)) if lanes > 1 && vals.len() == lanes as usize => {
                let elem_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                self.const_vector(lw, b, n, ir, elem_ty, vals)
            }
            (Type::Float { format, lanes, scalable: false }, CtValue::Array(vals)) if lanes > 1 && vals.len() == lanes as usize => {
                let elem_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                self.const_vector(lw, b, n, ir, elem_ty, vals)
            }
            (Type::Ptr { .. }, CtValue::Ptr(ptr)) => self.const_ptr(lw, b, n, ptr).map(Some),
            (Type::Fn { thin, contextless, .. }, CtValue::Function(f)) => {
                let Some(Header::Function(fh)) = self.s.entities.header(*f) else {
                    return Err(cant(self));
                };
                let sym = lw.name(self.s, super::Instance { f: *f, binders: Box::new([]), const_binders: Box::new([]), ext: Box::new([]) })?;
                let mut fn_inputs = SmallVec::<[Ty; 8]>::new();
                for p in &fh.params {
                    if p.kind != crate::types::header::ParamKind::Run {
                        continue;
                    }
                    let Some(pt) = self.ir(lw, n, p.ty)? else { continue };
                    let pt = if super::types::param_mode_by_ptr(self.s, self.stages, fh, p.mode, p.ty, self.comptime_vm) {
                        b.ptr()
                    } else {
                        pt
                    };
                    fn_inputs.push(pt);
                }
                let effective_res = if fh.result_bound.is_some() {
                    self.s.opaque_returns.get(&f).map(|r| *r)
                } else {
                    fh.result
                };
                let ret_tys: SmallVec<[Ty; 1]> = match effective_res {
                    Some(r) => match self.ir(lw, n, r)? {
                        Some(_) if super::types::result_mode_by_ptr(self.s, self.stages, fh, r, self.comptime_vm) => {
                            smallvec::smallvec![b.ptr()]
                        }
                        Some(ir) => smallvec::smallvec![ir],
                        None => SmallVec::new(),
                    },
                    None => SmallVec::new(),
                };
                let ptr_ty = b.ptr();
                if thin {
                    let fn_ty = self.fn_ir_type(&fn_inputs, &ret_tys);
                    let fc = b
                        .op("func.constant")
                        .result(fn_ty)
                        .attr("value", Attr::sym(&sym))
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| cant(self))?;
                    let fn_ptr = b
                        .op("builtin.unrealized_conversion_cast")
                        .operand(fc)
                        .result(ptr_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| cant(self))?;
                    return Ok(Some(fn_ptr));
                }
                let wrap_sym = lw.intern_fn_env_wrapper(&sym, &fn_inputs, &ret_tys, contextless);
                let mut env_inputs = SmallVec::<[Ty; 8]>::with_capacity(1 + fn_inputs.len());
                env_inputs.push(ptr_ty);
                env_inputs.extend_from_slice(&fn_inputs);
                let fn_ty = self.fn_ir_type(&env_inputs, &ret_tys);
                let fc = b
                    .op("func.constant")
                    .result(fn_ty)
                    .attr("value", Attr::sym(&wrap_sym))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| cant(self))?;
                let fn_ptr = b
                    .op("builtin.unrealized_conversion_cast")
                    .operand(fc)
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| cant(self))?;
                let null_env = b
                    .op("llvm.mlir.zero")
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| cant(self))?;
                Ok(Some(b.struct_make(ir, &[fn_ptr, null_env])))
            }
            (Type::SomeFn { owner, closure, .. }, CtValue::SomeFn { env, .. }) => {
                let Some(caps) = self.s.closure_captures.get(&(owner, closure)) else {
                    return Err(cant(self));
                };
                let cap_tys: SmallVec<[TypeId; 4]> = caps
                    .iter()
                    .filter(|c| c.by_val && !super::types::is_erased_zst(self.s, c.ty))
                    .map(|c| c.ty)
                    .collect();
                if cap_tys.len() != env.len() {
                    return Err(cant(self));
                }
                if cap_tys.is_empty() {
                    return Ok(None);
                }
                let mut fields = SmallVec::<[Value; 4]>::with_capacity(cap_tys.len());
                for (cty, cv) in cap_tys.into_iter().zip(env.iter()) {
                    if let Some(fv) = self.constant(lw, b, n, cty, cv)? {
                        fields.push(fv);
                    }
                }
                Ok(Some(b.struct_make(ir, &fields)))
            }
            (Type::Tuple { elems, .. }, CtValue::Tuple(values)) if elems.len() == values.len() => {
                let mut fields = SmallVec::<[Value; 4]>::new();
                for (&t, v) in elems.iter().zip(values.iter()) {
                    fields.push(self.field(lw, b, n, t, v)?);
                }
                Ok(Some(b.struct_make(ir, &fields)))
            }
            (Type::Array { elem, .. }, CtValue::Bytes(bytes)) => {
                let elem_ir = self.ir(lw, n, elem)?.ok_or_else(|| cant(self))?;
                let vals: Vec<Value> = bytes.iter().map(|&byte| b.const_int(elem_ir, i128::from(byte))).collect();
                let out = b.op("array.make").operands(&vals).result(ir).build();
                Ok(out.iter().next().copied())
            }
            (Type::Array { elem, .. }, CtValue::Array(values)) => {
                let mut vals = Vec::with_capacity(values.len());
                for ev in values.iter() {
                    vals.push(self.field(lw, b, n, elem, ev)?);
                }
                let out = b.op("array.make").operands(&vals).result(ir).build();
                Ok(out.iter().next().copied())
            }
            (Type::Nominal { entity, args }, _) => {
                // `Loc` (`@repr(transparent) struct { index: u32 }`) from `CtValue::Loc`
                if Some(entity) == self.s.well_known.loc
                    && matches!(v, CtValue::Loc { .. })
                {
                    return Ok(Some(b.const_int(b.i32(), 0)));
                }
                // bytes: a `Slice(u8)`, or a struct of one such field (`str`, `FixedArray(u8, N)`)
                if let CtValue::Bytes(bytes) = v {
                    if Some(entity) == self.s.well_known.slice {
                        return self.bytes(lw, b, n, bytes).map(Some);
                    }
                    let Some((_, h, _)) = self.record(ty) else { return Err(cant(self)) };
                    let resolved = self
                        .s
                        .resolve_record_fields_cached(self.stages, entity, &args, h)
                        .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                    let fields: SmallVec<[_; 2]> = resolved.iter().filter(|f| !f.compile_time).collect();
                    let [only] = fields.as_slice() else { return Err(cant(self)) };
                    let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                    let inner = self.field(lw, b, n, fty, v)?;
                    return Ok(Some(if self.transparent(h) { inner } else { b.struct_make(ir, &[inner]) }));
                }
                // `FixedArray(T, N)`: a struct of its one array
                if Some(entity) == self.s.well_known.fixed_array && matches!(v, CtValue::Array(_)) {
                    let Some((_, h, _)) = self.record(ty) else { return Err(cant(self)) };
                    let resolved = self
                        .s
                        .resolve_record_fields_cached(self.stages, entity, &args, h)
                        .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                    let fields: SmallVec<[_; 2]> = resolved.iter().filter(|f| !f.compile_time).collect();
                    let [only] = fields.as_slice() else { return Err(cant(self)) };
                    let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                    let inner = self.field(lw, b, n, fty, v)?;
                    return Ok(Some(if self.transparent(h) { inner } else { b.struct_make(ir, &[inner]) }));
                }
                // arbitrary `Slice(T)` from `CtValue::Array(elems)`
                if Some(entity) == self.s.well_known.slice
                    && let CtValue::Array(elems) = v
                {
                    let Some(CtValue::Type(elem_ty)) = args.first() else {
                        return Err(cant(self));
                    };
                    return self.const_slice(lw, b, n, ty, ir, *elem_ty, elems).map(Some);
                }
                match (self.s.entities.get(entity).kind, self.s.entities.header(entity), v) {
                    (EntityKind::Struct, Some(Header::Record(_)), CtValue::Ptr(ptr))
                        if Some(entity) == self.s.well_known.ptr =>
                    {
                        return self.const_ptr(lw, b, n, ptr).map(Some);
                    }
                    (EntityKind::Struct, Some(Header::Record(_)), CtValue::Int(code))
                        if Some(entity) == self.s.well_known.char_type =>
                    {
                        Ok(Some(b.const_int(ir, *code)))
                    }
                    (EntityKind::Struct, Some(Header::Record(h)), CtValue::Record(values)) => {
                        let resolved = self
                            .s
                            .resolve_record_fields_cached(self.stages, entity, &args, h)
                            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                        let mut fields = SmallVec::<[(dark_lang_common::value_store::IdentifierId, TypeId, Value); 4]>::new();
                        for f in resolved.iter().filter(|f| !f.compile_time) {
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                            let val = match values.iter().find(|(name, _)| *name == f.name) {
                                Some((_, fv)) => self.field(lw, b, n, fty, fv)?,
                                None => return Err(cant(self)),
                            };
                            fields.push((f.name, fty, val));
                        }
                        if self.transparent(h) {
                            let inner = fields
                                .into_iter()
                                .find(|(_, fty, _)| !self.is_zst_marker(*fty))
                                .map(|(_, _, v)| v);
                            return inner.map(Some).ok_or_else(|| cant(self));
                        }
                        let named: SmallVec<[(dark_lang_common::value_store::IdentifierId, Value); 4]> = fields.into_iter().map(|(n, _, v)| (n, v)).collect();
                        Ok(Some(self.struct_make_named(b, ir, &named)))
                    }
                    (EntityKind::Union, Some(Header::Record(_)), CtValue::Union { bytes: raw, .. }) => {
                        let layout = layout_for(self.s.rules, self.s.vm.context(), ir.ir())
                            .ok_or_else(|| cant(self))?;
                        let mut bytes = vec![0u8; layout.size as usize];
                        let ncopy = bytes.len().min(raw.len());
                        bytes[..ncopy].copy_from_slice(&raw[..ncopy]);
                        let sym = lw.add_global(bytes, (layout.align as u32).clamp(1, 16), Vec::new());
                        let ptr_ty = b.ptr();
                        let ptr = b
                            .op("llvm.mlir.addressof")
                            .attr("global_name", Attr::sym(sym))
                            .result(ptr_ty)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .ok_or_else(|| cant(self))?;
                        Ok(b.op("llvm.load").operand(ptr).result(ir).build().iter().next().copied())
                    }
                    // an enum variant (payload-less or payload-bearing, such as `Option(T)`)
                    (EntityKind::Enum, Some(Header::Enum(_)), CtValue::Variant { ty: e, index }) if *e == entity => {
                        self.const_variant(lw, b, n, ty, *index, &[])
                    }
                    (EntityKind::Enum, Some(Header::Enum(h)), CtValue::Member(name)) => {
                        let Some(idx) = h.variants.iter().position(|v| v.name == *name) else {
                            return Err(cant(self));
                        };
                        self.const_variant(lw, b, n, ty, idx as u32, &[])
                    }
                    (EntityKind::Enum, Some(Header::Enum(_)), CtValue::VariantOf { ty: e, index, payload })
                        if *e == entity =>
                    {
                        self.const_variant(lw, b, n, ty, *index, payload)
                    }
                    (EntityKind::Struct, Some(Header::Record(_)), CtValue::KeyPath(kp))
                        if Some(entity) == self.s.well_known.key_path
                            || Some(entity) == self.s.well_known.field_path
                            || Some(entity) == self.s.well_known.case_path =>
                    {
                        match kp.as_ref() {
                            crate::comptime::value::CtKeyPath::Field { root, steps, .. } => {
                                let off = self.sizer_self()
                                    .keypath_byte_offset(self.concrete(*root), steps)
                                    .map_err(|_| cant(self))?;
                                Ok(Some(b.const_int(b.index(), i128::from(off))))
                            }
                            crate::comptime::value::CtKeyPath::Case { index, .. } => {
                                Ok(Some(b.const_int(b.index(), i128::from(*index))))
                            }
                            crate::comptime::value::CtKeyPath::Member { .. } => Ok(None),
                        }
                    }
                    _ => Err(cant(self)),
                }
            }
            _ => Err(cant(self)),
        }
    }

    /// Lowers a fixed-width SIMD vector constant via `vector.from_elements`.
    fn const_vector(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        n: NodeId,
        ir: Ty,
        elem_ty: TypeId,
        vals: &[CtValue],
    ) -> Result<Option<Value>, String> {
        let mut lanes = SmallVec::<[Value; 8]>::new();
        for lv in vals {
            let v = self
                .constant(lw, b, n, elem_ty, lv)?
                .ok_or_else(|| self.not_yet(n, "a vector lane of no run-time value"))?;
            lanes.push(v);
        }
        let out = b.op("vector.from_elements").operands(&lanes).result(ir).build();
        Ok(out.iter().next().copied())
    }

    /// The pointer a constant holds at `at` when it points at a value folded while compiling: a type's record.
    fn serialize_type_record(
        &mut self,
        lw: &mut Lowerer,
        n: NodeId,
        bytes: &mut [u8],
        relocs: &mut Vec<(u32, String, i64)>,
        at: usize,
        inner: &CtValue,
    ) -> Result<(), String> {
        let CtValue::Type(ty) = inner else { return Ok(()) };
        match self.type_info_const(lw, n, *ty)? {
            CtPtr::Symbol { name, offset } => relocs.push((at as u32, name.to_string(), offset)),
            CtPtr::Vm(address) => self.serialize_record_address(lw, bytes, at, address)?,
            _ => return Err("a type record that is nowhere".into()),
        }
        Ok(())
    }

    fn serialize_record_address(&self, lw: &Lowerer, bytes: &mut [u8], at: usize, address: usize) -> Result<(), String> {
        if !lw.reuse {
            return Err("a compile-time VM address can't be part of a program's constant".into());
        }
        let width = self.s.rules.pointer_width as usize / 8;
        bytes[at..at + width].copy_from_slice(&address.to_ne_bytes()[..width]);
        Ok(())
    }

    /// Lowers a compile-time pointer (`Null` or an offset into a relocatable `ConstArena` global).
    pub(super) fn const_ptr(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ptr: &CtPtr) -> Result<Value, String> {
        let ptr_ty = b.ptr();
        match ptr {
            CtPtr::Null => {
                let zero = b.const_int(b.i64(), 0);
                let out = b.op("llvm.inttoptr").operand(zero).result(ptr_ty).build();
                out.iter().next().copied().ok_or_else(|| self.not_yet(n, "null pointer constant"))
            }
            CtPtr::Arena { arena, offset } => {
                let sym = lw.intern_arena(arena);
                let base = b
                    .op("llvm.mlir.addressof")
                    .attr("global_name", Attr::sym(sym))
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(n, "constant arena address"))?;
                if *offset == 0 {
                    return Ok(base);
                }
                let i8_ty = b.i8();
                let gep = b
                    .op("llvm.getelementptr")
                    .operand(base)
                    .result(ptr_ty)
                    .attr("elem_type", Attr::ty(i8_ty))
                    .attr("inbounds", Attr::unit())
                    .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(*offset).into())]))
                    .build();
                gep.iter().next().copied().ok_or_else(|| self.not_yet(n, "constant arena offset pointer"))
            }
            CtPtr::Symbol { name, offset } => {
                let base = b
                    .op("llvm.mlir.addressof")
                    .attr("global_name", Attr::sym(name.as_ref()))
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(n, "constant symbol address"))?;
                if *offset == 0 {
                    return Ok(base);
                }
                let i8_ty = b.i8();
                let gep = b
                    .op("llvm.getelementptr")
                    .operand(base)
                    .result(ptr_ty)
                    .attr("elem_type", Attr::ty(i8_ty))
                    .attr("inbounds", Attr::unit())
                    .attr("rawConstantIndices", Attr::List(vec![Attr::Int((*offset).into())]))
                    .build();
                gep.iter().next().copied().ok_or_else(|| self.not_yet(n, "constant symbol offset pointer"))
            }
            // a record in the compile-time VM's memory: only code that runs there refers to it by address
            CtPtr::Vm(address) if lw.reuse => {
                let address = b.const_int(b.i64(), *address as i64);
                let out = b.op("llvm.inttoptr").operand(address).result(ptr_ty).build();
                out.iter().next().copied().ok_or_else(|| self.not_yet(n, "type record address"))
            }
            CtPtr::Vm(_) => Err(self.not_yet(n, "a compile-time VM address as a constant")),
            CtPtr::Value(inner) => {
                if let CtValue::Type(target_ty) = inner.as_ref() {
                    let record = self.type_info_const(lw, n, *target_ty)?;
                    return self.const_ptr(lw, b, n, &record);
                }
                Err(self.not_yet(n, "comptime-only value pointer in runtime code"))
            }
        }
    }

    /// Lowers a compile-time `Slice(elem_ty)` of arbitrary elements as a read-only relocatable global.
    #[allow(clippy::too_many_arguments)]
    fn const_slice(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        n: NodeId,
        _slice_ty: TypeId,
        slice_ir: Ty,
        elem_ty: TypeId,
        elems: &[CtValue],
    ) -> Result<Value, String> {
        let ptr_val = if elems.is_empty() {
            self.const_ptr(lw, b, n, &CtPtr::Null)?
        } else {
            let elem_ir = self.ir(lw, n, elem_ty)?;
            let (elem_size, elem_align) = match elem_ir {
                Some(ty) => {
                    let l = layout_for(self.s.rules, self.s.vm.context(), ty.ir())
                        .ok_or_else(|| self.not_yet(n, "a slice element with no layout"))?;
                    (l.size as usize, l.align as usize)
                }
                None => (0, 1),
            };
            let total = elems.len().saturating_mul(elem_size);
            let mut bytes = vec![0u8; total];
            let mut relocs = Vec::new();
            for (i, ev) in elems.iter().enumerate() {
                self.serialize_ct_into_bytes(lw, n, &mut bytes, &mut relocs, i * elem_size, elem_ty, ev)?;
            }
            let sym = lw.add_global(bytes, elem_align.clamp(1, 16) as u32, relocs);
            let ptr_ty = b.ptr();
            b.op("llvm.mlir.addressof")
                .attr("global_name", Attr::sym(sym))
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(n, "constant slice address"))?
        };
        let len_val = b.const_index(elems.len() as i64);
        self.call_slice_from_raw(lw, b, n, elem_ty, slice_ir, ptr_val, len_val)
    }

    /// Serializes a [`CtValue`] of type `ty` into `bytes[at..]` in target layout order, recording any pointer
    /// relocations `(patch_offset, target_symbol, addend)` into `relocs`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn serialize_ct_into_bytes(
        &mut self,
        lw: &mut Lowerer,
        n: NodeId,
        bytes: &mut [u8],
        relocs: &mut Vec<(u32, String, i64)>,
        at: usize,
        ty: TypeId,
        v: &CtValue,
    ) -> Result<(), String> {
        let Some(ir_ty) = self.ir(lw, n, ty)? else {
            return Ok(());
        };
        let ctx = self.s.vm.context();
        let layout = layout_for(self.s.rules, ctx, ir_ty.ir())
            .ok_or_else(|| self.not_yet(n, "a constant element with no layout"))?;
        let size = layout.size as usize;
        if size == 0 {
            return Ok(());
        }
        let little = self.s.build.target.is_little_endian();
        match (self.s.types.get(ty).clone(), v) {
            (Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. }, CtValue::Int(i)) => {
                put_uint(&mut bytes[at..at + size], *i as u128, little);
                Ok(())
            }
            (Type::Mask { lanes: 1, scalable: false }, CtValue::Bool(x)) => {
                put_uint(&mut bytes[at..at + size], u128::from(*x), little);
                Ok(())
            }
            (Type::Int { bits, lanes: 1, scalable: false, .. }, CtValue::WideInt(w)) => {
                let raw = w
                    .to_target_bytes(u32::from(bits), size)
                    .map_err(|e| self.not_yet(n, &format!("wide integer in constant slice ({e})")))?;
                bytes[at..at + size].copy_from_slice(&raw);
                Ok(())
            }
            (Type::Float { format, lanes: 1, scalable: false }, CtValue::Float(bits)) => {
                let f = f64::from_bits(*bits);
                let raw: u128 = match format {
                    FloatFormat::F16 => u128::from(dark_lang_dil::vm::boxed::f16_bits(f)),
                    FloatFormat::BF16 => u128::from((f as f32).to_bits() >> 16),
                    FloatFormat::F32 => u128::from((f as f32).to_bits()),
                    FloatFormat::F64 => u128::from(*bits),
                    FloatFormat::F128 => {
                        let v = dark_lang_dil::vm::num::float_from_f64(
                            dark_lang_dil::parser::ir::types::FloatKind::F128,
                            f,
                        )
                        .map_err(|e| self.not_yet(n, &format!("f128 in constant slice ({e})")))?;
                        match v {
                            dark_lang_dil::vm::Value::BigFloat(ref wide) => dark_lang_dil::vm::boxed::f128_to_bits(wide),
                            _ => return Err(self.not_yet(n, "f128 in constant slice")),
                        }
                    }
                };
                put_uint(&mut bytes[at..at + size], raw, little);
                Ok(())
            }
            (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, CtValue::Float128(bits)) => {
                put_uint(&mut bytes[at..at + size], *bits, little);
                Ok(())
            }
            (Type::Int { bits, lanes, signed, scalable: false }, CtValue::Vector(vals)) if lanes > 1 => {
                let elem_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                let step = size / lanes as usize;
                for (i, lv) in vals.iter().enumerate() {
                    self.serialize_ct_into_bytes(lw, n, bytes, relocs, at + i * step, elem_ty, lv)?;
                }
                Ok(())
            }
            (Type::Float { format, lanes, scalable: false }, CtValue::Vector(vals)) if lanes > 1 => {
                let elem_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                let step = size / lanes as usize;
                for (i, lv) in vals.iter().enumerate() {
                    self.serialize_ct_into_bytes(lw, n, bytes, relocs, at + i * step, elem_ty, lv)?;
                }
                Ok(())
            }
            (Type::Mask { lanes, scalable: false }, CtValue::Vector(vals)) if lanes > 1 => {
                let elem_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
                let step = size / lanes as usize;
                for (i, lv) in vals.iter().enumerate() {
                    self.serialize_ct_into_bytes(lw, n, bytes, relocs, at + i * step, elem_ty, lv)?;
                }
                Ok(())
            }
            (Type::Ptr { .. }, CtValue::Ptr(ptr)) => {
                match ptr {
                    CtPtr::Arena { arena, offset } => {
                        let sym = lw.intern_arena(arena);
                        relocs.push((at as u32, sym, i64::from(*offset)));
                    }
                    CtPtr::Symbol { name, offset } => {
                        relocs.push((at as u32, name.to_string(), *offset));
                    }
                    CtPtr::Null => {}
                    CtPtr::Value(inner) => self.serialize_type_record(lw, n, bytes, relocs, at, inner)?,
                    CtPtr::Vm(address) => self.serialize_record_address(lw, bytes, at, *address)?,
                }
                Ok(())
            }
            (Type::Fn { .. }, CtValue::Ptr(CtPtr::Symbol { name, offset })) => {
                // Function value fat pointer: `{ fn_ptr: !llvm.ptr, env_ptr: null }`.
                relocs.push((at as u32, name.to_string(), *offset));
                Ok(())
            }
            (Type::Fn { thin: true, .. }, CtValue::Function(f)) => {
                let sym = lw.name(
                    self.s,
                    super::Instance {
                        f: *f,
                        binders: Box::new([]),
                        const_binders: Box::new([]),
                        ext: Box::new([]),
                    },
                )?;
                relocs.push((at as u32, sym, 0));
                Ok(())
            }
            (Type::Tuple { elems, .. }, CtValue::Tuple(values)) => {
                let offsets = struct_field_offsets(self.s, ir_ty.ir())?;
                for ((&et, ev), &off) in elems.iter().zip(values.iter()).zip(offsets.iter()) {
                    self.serialize_ct_into_bytes(lw, n, bytes, relocs, at + off as usize, et, ev)?;
                }
                Ok(())
            }
            (Type::Array { .. }, CtValue::Bytes(raw)) => {
                bytes[at..at + raw.len()].copy_from_slice(raw);
                Ok(())
            }
            (Type::Array { elem, .. }, CtValue::Array(values)) => {
                let elem_ir = self.ir(lw, n, elem)?;
                let step = match elem_ir {
                    Some(t) => layout_for(self.s.rules, self.s.vm.context(), t.ir()).map_or(0, |l| l.size as usize),
                    None => 0,
                };
                for (i, ev) in values.iter().enumerate() {
                    self.serialize_ct_into_bytes(lw, n, bytes, relocs, at + i * step, elem, ev)?;
                }
                Ok(())
            }
            (Type::Nominal { entity, args }, _) => {
                if let CtValue::Bytes(raw) = v {
                    if Some(entity) == self.s.well_known.slice {
                        let sym = lw.intern_string(raw);
                        return slice_header(self.s, ir_ty.ir(), bytes, relocs, at, Some(sym), raw.len());
                    }
                    let Some((_, h, _)) = self.record(ty) else {
                        return Err(self.not_yet(n, "constant bytes in slice"));
                    };
                    let resolved = self
                        .s
                        .resolve_record_fields_cached(self.stages, entity, &args, h)
                        .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                    let fields: SmallVec<[_; 2]> = resolved.iter().filter(|f| !f.compile_time).collect();
                    let [only] = fields.as_slice() else {
                        return Err(self.not_yet(n, "constant bytes in multi-field struct"));
                    };
                    let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                    return self.serialize_ct_into_bytes(lw, n, bytes, relocs, at, fty, v);
                }
                if Some(entity) == self.s.well_known.fixed_array && matches!(v, CtValue::Array(_)) {
                    let Some((_, h, _)) = self.record(ty) else {
                        return Err(self.not_yet(n, "constant fixed array"));
                    };
                    let resolved = self
                        .s
                        .resolve_record_fields_cached(self.stages, entity, &args, h)
                        .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                    let fields: SmallVec<[_; 2]> = resolved.iter().filter(|f| !f.compile_time).collect();
                    let [only] = fields.as_slice() else {
                        return Err(self.not_yet(n, "constant fixed array with != 1 field"));
                    };
                    let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                    return self.serialize_ct_into_bytes(lw, n, bytes, relocs, at, fty, v);
                }
                if Some(entity) == self.s.well_known.slice
                    && let CtValue::Array(elems) = v
                {
                    let Some(CtValue::Type(elem_ty)) = args.first() else {
                        return Err(self.not_yet(n, "slice without element type"));
                    };
                    let elem_ty = *elem_ty;
                    let sym = if elems.is_empty() {
                        None
                    } else {
                        let elem_ir = self.ir(lw, n, elem_ty)?;
                        let (esize, ealign) = match elem_ir {
                            Some(t) => {
                                let l = layout_for(self.s.rules, self.s.vm.context(), t.ir())
                                    .ok_or_else(|| self.not_yet(n, "slice element with no layout"))?;
                                (l.size as usize, l.align as usize)
                            }
                            None => (0, 1),
                        };
                        let mut inner_bytes = vec![0u8; elems.len().saturating_mul(esize)];
                        let mut inner_relocs = Vec::new();
                        for (i, ev) in elems.iter().enumerate() {
                            self.serialize_ct_into_bytes(
                                lw,
                                n,
                                &mut inner_bytes,
                                &mut inner_relocs,
                                i * esize,
                                elem_ty,
                                ev,
                            )?;
                        }
                        Some(lw.add_global(inner_bytes, ealign.clamp(1, 16) as u32, inner_relocs))
                    };
                    return slice_header(self.s, ir_ty.ir(), bytes, relocs, at, sym, elems.len());
                }
                match (self.s.entities.get(entity).kind, self.s.entities.header(entity), v) {
                    (EntityKind::Struct, Some(Header::Record(_)), CtValue::Int(code))
                        if Some(entity) == self.s.well_known.char_type =>
                    {
                        bytes[at..at + 4].copy_from_slice(&(*code as u32).to_le_bytes());
                        return Ok(());
                    }
                    (EntityKind::Struct, Some(Header::Record(_)), CtValue::Ptr(ptr))
                        if Some(entity) == self.s.well_known.ptr =>
                    {
                        match ptr {
                            CtPtr::Arena { arena, offset } => {
                                let sym = lw.intern_arena(arena);
                                relocs.push((at as u32, sym, i64::from(*offset)));
                            }
                            CtPtr::Symbol { name, offset } => {
                                relocs.push((at as u32, name.to_string(), *offset));
                            }
                            CtPtr::Null => {}
                            CtPtr::Value(inner) => self.serialize_type_record(lw, n, bytes, relocs, at, inner)?,
                            CtPtr::Vm(address) => self.serialize_record_address(lw, bytes, at, *address)?,
                        }
                        return Ok(());
                    }
                    (EntityKind::Struct, Some(Header::Record(h)), CtValue::Int(bits))
                        if h.repr.contains(&self.s.common.packed) =>
                    {
                        put_uint(&mut bytes[at..at + size], *bits as u128, little);
                        return Ok(());
                    }
                    (EntityKind::Struct, Some(Header::Record(h)), CtValue::Record(values)) => {
                        let resolved = self
                            .s
                            .resolve_record_fields_cached(self.stages, entity, &args, h)
                            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                        let rfields: SmallVec<[_; 4]> = resolved.iter().filter(|f| !f.compile_time).collect();
                        if self.transparent(h) {
                            let non_zst: SmallVec<[_; 2]> = rfields
                                .iter()
                                .copied()
                                .filter(|f| !self.is_zst_marker(crate::types::subst::subst(self.s, f.ty, entity, &args)))
                                .collect();
                            let [only] = non_zst.as_slice() else {
                                return Err(self.not_yet(n, "transparent struct with != 1 field"));
                            };
                            let Some((_, fv)) = values.iter().find(|(name, _)| *name == only.name) else {
                                return Err(self.not_yet(n, "missing struct field in constant"));
                            };
                            let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                            return self.serialize_ct_into_bytes(lw, n, bytes, relocs, at, fty, fv);
                        }
                        let offsets = struct_field_offsets(self.s, ir_ty.ir())?;
                        for (f, &off) in rfields.iter().zip(offsets.iter()) {
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                            if self.is_zst_marker(fty) {
                                continue;
                            }
                            let Some((_, fv)) = values.iter().find(|(name, _)| *name == f.name) else {
                                return Err(self.not_yet(n, "missing struct field in constant"));
                            };
                            self.serialize_ct_into_bytes(lw, n, bytes, relocs, at + off as usize, fty, fv)?;
                        }
                        Ok(())
                    }
                    (EntityKind::Union, Some(Header::Record(_)), CtValue::Union { bytes: raw, .. }) => {
                        let ncopy = (layout.size as usize).min(raw.len());
                        bytes[at..at + ncopy].copy_from_slice(&raw[..ncopy]);
                        Ok(())
                    }
                    (EntityKind::Enum, Some(Header::Enum(_)), CtValue::Variant { ty: e, index }) if *e == entity => {
                        self.serialize_enum_into_bytes(lw, n, bytes, relocs, at, ty, ir_ty.ir(), *index, &[])
                    }
                    (EntityKind::Enum, Some(Header::Enum(h)), CtValue::Member(name)) => {
                        let Some(idx) = h.variants.iter().position(|var| var.name == *name) else {
                            return Err(self.not_yet(n, "unknown enum variant in slice"));
                        };
                        self.serialize_enum_into_bytes(lw, n, bytes, relocs, at, ty, ir_ty.ir(), idx as u32, &[])
                    }
                    (EntityKind::Enum, Some(Header::Enum(_)), CtValue::VariantOf { ty: e, index, payload })
                        if *e == entity =>
                    {
                        self.serialize_enum_into_bytes(lw, n, bytes, relocs, at, ty, ir_ty.ir(), *index, payload)
                    }
                    _ => Err(self.not_yet(n, "constant element in slice")),
                }
            }
            _ => Err(self.not_yet(n, "constant element in slice")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn serialize_enum_into_bytes(
        &mut self,
        lw: &mut Lowerer,
        n: NodeId,
        bytes: &mut [u8],
        relocs: &mut Vec<(u32, String, i64)>,
        at: usize,
        ty: TypeId,
        _ir: IrType,
        index: u32,
        payload: &[CtValue],
    ) -> Result<(), String> {
        use crate::types::layout::EnumLayout;
        let little = self.s.build.target.is_little_endian();
        let ctx = self.s.vm.context();
        match self.enum_layout(lw, n, ty)? {
            EnumLayout::Empty { .. } => Ok(()),
            EnumLayout::SingleVariant { payload_tys, .. } => {
                self.serialize_enum_payload(lw, n, bytes, relocs, at, &payload_tys, payload)
            }
            EnumLayout::UnitTag { ir, .. } => {
                let tag = self.tag_value(n, ty, index)?;
                let tag_size = layout_for(self.s.rules, ctx, ir)
                    .ok_or("enum tag has no layout")?
                    .size as usize;
                put_uint(&mut bytes[at..at + tag_size], tag as u128, little);
                Ok(())
            }
            EnumLayout::Niche { ir, data_variant, payload_tys, niche, unit_niches, .. } => {
                if index == data_variant {
                    self.serialize_enum_payload(lw, n, bytes, relocs, at, &payload_tys, payload)
                } else {
                    let nv = unit_niches
                        .iter()
                        .find(|&&(vi, _)| vi == index)
                        .map(|&(_, v)| v)
                        .ok_or("unit variant missing niche encoding")?;
                    let mut cur_ir = ir;
                    let mut niche_off = 0usize;
                    for step in &niche.path {
                        match step {
                            crate::types::layout::NicheStep::Field { index, .. } => {
                                let offsets = struct_field_offsets(self.s, cur_ir)?;
                                niche_off += offsets[*index] as usize;
                                cur_ir = match ctx.get_type(cur_ir) {
                                    Some(Ir::Struct { fields, .. }) => fields[*index].ty,
                                    _ => return Err("niche path step on non-struct".into()),
                                };
                            }
                            crate::types::layout::NicheStep::ArrayElem0 => {
                                cur_ir = match ctx.get_type(cur_ir) {
                                    Some(Ir::Array { elem, .. }) => *elem,
                                    _ => return Err("array niche path step on non-array".into()),
                                };
                            }
                            crate::types::layout::NicheStep::FlatTag { tag_ir } => {
                                cur_ir = *tag_ir;
                            }
                        }
                    }
                    if niche.is_memref {
                        // A 1D memref descriptor stores `{ alloc: ptr, aligned: ptr, offset, size, stride }`.
                        // For `nv == 0`, `bytes` is already zeroed; for alignment-derived niches `nv > 0`,
                        // write `nv` to both `alloc` (offset 0) and `aligned` (offset `ptr_bytes`).
                        if nv != 0 {
                            let ptr_bytes = (niche.storage_bits / 8) as usize;
                            put_uint(&mut bytes[at + niche_off..at + niche_off + ptr_bytes], nv, little);
                            put_uint(
                                &mut bytes[at + niche_off + ptr_bytes..at + niche_off + 2 * ptr_bytes],
                                nv,
                                little,
                            );
                        }
                        return Ok(());
                    }
                    let leaf_bytes = (niche.storage_bits / 8) as usize;
                    put_uint(&mut bytes[at + niche_off..at + niche_off + leaf_bytes], nv, little);
                    Ok(())
                }
            }
            EnumLayout::SingleDataTagged { ir, tag_ir, data_variant, payload_tys, .. } => {
                let tag = self.tag_value(n, ty, index)?;
                let offsets = struct_field_offsets(self.s, ir)?;
                let tag_size = layout_for(self.s.rules, ctx, tag_ir)
                    .ok_or("enum tag has no layout")?
                    .size as usize;
                put_uint(&mut bytes[at + offsets[0] as usize..at + offsets[0] as usize + tag_size], tag as u128, little);
                if index == data_variant {
                    for (fi, (&pt, pv)) in payload_tys.iter().zip(payload.iter()).enumerate() {
                        self.serialize_ct_into_bytes(lw, n, bytes, relocs, at + offsets[1 + fi] as usize, pt, pv)?;
                    }
                }
                Ok(())
            }
            EnumLayout::Tagged { ir, tag_ir, .. } => {
                let tag = self.tag_value(n, ty, index)?;
                let offsets = struct_field_offsets(self.s, ir)?;
                let tag_size = layout_for(self.s.rules, ctx, tag_ir)
                    .ok_or("enum tag has no layout")?
                    .size as usize;
                put_uint(&mut bytes[at + offsets[0] as usize..at + offsets[0] as usize + tag_size], tag as u128, little);
                if !payload.is_empty() {
                    let ptys = self.payload_types(n, ty, index)?;
                    self.serialize_enum_payload(lw, n, bytes, relocs, at + offsets[1] as usize, &ptys, payload)?;
                }
                Ok(())
            }
            EnumLayout::TaggedFlat { tag_ir, variants, .. } => {
                let tag = self.tag_value(n, ty, index)?;
                let tag_size = layout_for(self.s.rules, ctx, tag_ir)
                    .ok_or("enum tag has no layout")?
                    .size as usize;
                put_uint(&mut bytes[at..at + tag_size], tag as u128, little);
                if let Some(fv) = variants.get(index as usize).and_then(|v| v.as_ref()) {
                    let v_offsets = struct_field_offsets(self.s, fv.struct_ir)?;
                    for (pos, &fi) in fv.field_order.iter().enumerate() {
                        self.serialize_ct_into_bytes(
                            lw,
                            n,
                            bytes,
                            relocs,
                            at + v_offsets[1 + pos] as usize,
                            fv.payload_tys[fi],
                            &payload[fi],
                        )?;
                    }
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn serialize_enum_payload(
        &mut self,
        lw: &mut Lowerer,
        n: NodeId,
        bytes: &mut [u8],
        relocs: &mut Vec<(u32, String, i64)>,
        at: usize,
        ptys: &[TypeId],
        payload: &[CtValue],
    ) -> Result<(), String> {
        if ptys.len() == 1 {
            self.serialize_ct_into_bytes(lw, n, bytes, relocs, at, ptys[0], &payload[0])
        } else {
            let tuple_ty = self.s.types.intern(Type::Tuple {
                elems: ptys.iter().copied().collect(),
                names: Box::new([]),
            });
            let tuple_val = CtValue::Tuple(payload.to_vec().into());
            self.serialize_ct_into_bytes(lw, n, bytes, relocs, at, tuple_ty, &tuple_val)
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
        let ptys = self.payload_types(n, ty, index)?;
        if ptys.len() != payload.len() {
            return Err(self.not_yet(n, "a compile-time enum variant with mismatched payload"));
        }
        let mut values = SmallVec::<[Value; 4]>::with_capacity(payload.len());
        for (&pt, pv) in ptys.iter().zip(payload.iter()) {
            values.push(self.field(lw, b, n, pt, pv)?);
        }
        self.variant_from_values(lw, b, n, ty, index, &values)
    }

    /// A field's or an element's value: a `()` one is an empty struct in its aggregate's layout.
    fn field(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ty: TypeId, v: &CtValue) -> Result<Value, String> {
        match self.constant(lw, b, n, ty, v)? {
            Some(value) => Ok(value),
            None => Ok(b.struct_make(self.empty(lw, n)?, &[])),
        }
    }
}

pub(super) fn slice_header(
    s: &Session,
    slice_ir: IrType,
    bytes: &mut [u8],
    relocs: &mut Vec<(u32, String, i64)>,
    at: usize,
    sym: Option<String>,
    len: usize,
) -> Result<(), String> {
    let little = s.build.target.is_little_endian();
    let idx_bytes = (s.rules.pointer_width / 8) as usize;
    if matches!(s.vm.context().get_type(slice_ir), Some(Ir::Memref { .. })) {
        // 1D memref descriptor layout: [alloc, aligned, offset(0), size0(len), stride0(1)]
        if let Some(ref sym) = sym {
            relocs.push((at as u32, sym.clone(), 0));
            relocs.push(((at + idx_bytes) as u32, sym.clone(), 0));
        } else {
            put_uint(&mut bytes[at..at + idx_bytes], 8, little);
            put_uint(&mut bytes[at + idx_bytes..at + 2 * idx_bytes], 8, little);
        }
        put_uint(&mut bytes[at + 2 * idx_bytes..at + 3 * idx_bytes], 0, little);
        put_uint(&mut bytes[at + 3 * idx_bytes..at + 4 * idx_bytes], len as u128, little);
        put_uint(&mut bytes[at + 4 * idx_bytes..at + 5 * idx_bytes], 1, little);
        return Ok(());
    }
    let offsets = struct_field_offsets(s, slice_ir)?;
    let slice_entity = s.well_known.slice.ok_or("no `Slice` binding")?;
    let Some(Header::Record(h)) = s.entities.header(slice_entity) else {
        return Err("`Slice` has no record header".into());
    };
    let c = &s.common;
    for (f, &off) in h.fields.iter().filter(|f| !f.compile_time).zip(offsets.iter()) {
        if f.name == c.ptr {
            if let Some(ref sym) = sym {
                relocs.push(((at + off as usize) as u32, sym.clone(), 0));
            }
        } else if f.name == c.len_field {
            put_uint(&mut bytes[at + off as usize..at + off as usize + idx_bytes], len as u128, little);
        }
    }
    Ok(())
}

fn struct_field_offsets(s: &Session, ir: IrType) -> Result<Vec<u64>, String> {
    let ctx = s.vm.context();
    let Some(Ir::Struct { fields, layout }) = ctx.get_type(ir) else {
        return Err("expected struct IR type".into());
    };
    let tys: SmallVec<[IrType; 8]> = fields.iter().map(|f| f.ty).collect();
    let mut offsets = vec![0u64; tys.len()];
    let mut at = 0u64;
    for i in physical_order_for(s.rules, ctx, &tys, *layout) {
        let f = layout_for(s.rules, ctx, tys[i]).ok_or("field has no layout")?;
        at = at.div_ceil(f.align) * f.align;
        offsets[i] = at;
        at += f.size;
    }
    Ok(offsets)
}
