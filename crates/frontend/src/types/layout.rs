//! Sizes (frontend-arch.md section 2's `Sized`; frontend-syntax.md section 4): each type as the IR type it lowers to,
//! laid out by DIL's own rules (`dil::parser::ir::layout`) for the target, so the front end and the IR agree on every
//! offset. A struct is `struct<reorder, ...>` (`@repr(c)`: C's order, `@repr(packed)`: one integer of its fields'
//! bits); a union is its storage, an integer or an array of them; an enum with no payload is its tag, and one with
//! payloads `struct<tag, payload storage>` in C's order.

use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::parser::ir::context::Context;
use dark_lang_dil::parser::ir::ids::TypeId as IrType;
use dark_lang_dil::parser::ir::layout::{Rules, bit_offsets_for, layout_for, physical_order_for};
use dark_lang_dil::parser::ir::types::{Dim, Field as IrField, FloatKind, StructLayout, Type as Ir, VecDim};
use smallvec::{SmallVec, smallvec};

use crate::comptime::value::{CtValue, KeyPathStep};

use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::types::header::Header;
use crate::types::ty::{FloatFormat, Type};
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Key, Stages, UnitId};

/// Where a type's values go in memory.
#[derive(Debug, Clone)]
pub struct Layout {
    pub size: u64,
    pub align: u64,
    /// The IR type it lowers to.
    pub ir: IrType,
    /// A struct's fields' offsets by their position as written (compile-time fields have none): bytes, or bits in a
    /// packed struct (from the least significant bit of the integer it is).
    pub offsets: Vec<u64>,
    pub packed: bool,
}

/// Why a type has no size at run time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unsized {
    /// It is generic: each instance has its own.
    Generic,
    /// An instance of a generic type: instances come with generics.
    Instance,
    /// It holds a compile-time-only value (`type`, a `.comptime` type).
    CompileTime,
    /// `struct.opaque`: used only behind a pointer.
    Opaque,
    /// `@repr(transparent)` struct with other than one field.
    NotOneField,
    /// Something it holds couldn't be made (reported already).
    Error,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SizeStop {
    Wait(Key),
    /// No size; the field (by name) that makes it so, when one does.
    Unsized(Unsized, Option<IdentifierId>),
}

pub struct Sizer<'a> {
    s: &'a Session,
    stages: &'a Stages,
    ctx: &'a Context,
    rules: Rules,
    /// Lowering's: a declaration not `Sized` yet is laid out from its header here instead of waited for (every type
    /// lowering meets is checked), as deep as `depth` allows (a struct that holds itself never ends).
    eager: bool,
    depth: std::cell::Cell<u32>,
}

impl<'a> Sizer<'a> {
    pub fn new(s: &'a Session, stages: &'a Stages) -> Self {
        Sizer {
            s,
            stages,
            ctx: s.vm.context(),
            rules: s.rules,
            eager: false,
            depth: std::cell::Cell::new(0),
        }
    }

    /// A sizer that lays out what isn't `Sized` yet from its header (lowering's, see `eager`).
    pub fn eager(s: &'a Session, stages: &'a Stages) -> Self {
        Sizer { eager: true, ..Sizer::new(s, stages) }
    }

    /// `instance`, counting how deep it is (eager sizing has no stage to catch a type that holds itself).
    fn nested(&self, e: EntityId, args: &[CtValue]) -> Result<Layout, SizeStop> {
        if self.depth.get() > 64 {
            return Err(SizeStop::Unsized(Unsized::Error, None));
        }
        self.depth.set(self.depth.get() + 1);
        let out = self.instance(e, args);
        self.depth.set(self.depth.get() - 1);
        out
    }

    /// The layout of the type declaration `e` (or of the type a constant names).
    pub fn entity(&self, e: EntityId) -> Result<Layout, SizeStop> {
        self.instance(e, &[])
    }

    /// The layout of the generic declaration `e` given `args` (`Slice(u8)`), or of `e` itself with none: its fields' and
    /// payloads' types with the arguments put in.
    pub fn instance(&self, e: EntityId, args: &[CtValue]) -> Result<Layout, SizeStop> {
        let entity = self.s.entities.get(e);
        let header = match self.s.entities.header(e) {
            Some(h) => h,
            // eager sizing (lowering's) asks for the header it needs
            None if self.eager => {
                let key = self.stages.key(UnitId::Entity(e), EntityStage::Header);
                return Err(if self.stages.failed(key) { SizeStop::Unsized(Unsized::Error, None) } else { SizeStop::Wait(key) });
            }
            None => return Err(SizeStop::Unsized(Unsized::Error, None)),
        };
        let sub = |t: TypeId| crate::types::subst::subst(self.s, t, e, args);
        let c = &self.s.common;
        let ir = match (entity.kind, header) {
            (EntityKind::Constant, Header::Constant(crate::comptime::value::CtValue::Type(t))) => {
                return self.of(self.ir(*t)?, None);
            }
            (EntityKind::Struct, Header::Record(h)) => {
                if !h.params.is_empty() && args.is_empty() {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                }
                let has = |w: IdentifierId| h.repr.contains(&w);
                if h.variant == Some(c.comptime) {
                    return Err(SizeStop::Unsized(Unsized::CompileTime, None));
                }
                if h.variant == Some(c.opaque) {
                    return Err(SizeStop::Unsized(Unsized::Opaque, None));
                }
                let resolved_fields = match self.s.resolve_record_fields_cached(self.stages, e, args, h) {
                    Ok(f) => f,
                    Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                    Err(crate::comptime::fold::Stop::Generic) => return Err(SizeStop::Unsized(Unsized::Generic, None)),
                    Err(_) => return Err(SizeStop::Unsized(Unsized::Error, None)),
                };
                let fields: SmallVec<[_; 8]> = resolved_fields.iter().filter(|f| !f.compile_time).collect();
                if has(c.transparent) {
                    // Rust-style `@repr(transparent)`: 1 non-zero-sized field plus any number of 1-aligned ZST fields
                    // (such as `Pinned` markers).
                    let mut non_zst: SmallVec<[IrType; 2]> = SmallVec::new();
                    for f in &fields {
                        let ir = self.field(sub(f.ty), f.name)?;
                        let fl = layout_for(self.rules, self.ctx, ir).ok_or(SizeStop::Unsized(Unsized::Error, None))?;
                        if fl.size == 0 && fl.align == 1 {
                            continue;
                        }
                        non_zst.push(ir);
                    }
                    let [only] = non_zst.as_slice() else {
                        return Err(SizeStop::Unsized(Unsized::NotOneField, None));
                    };
                    return self.of(*only, None);
                }
                let layout = if has(c.packed) {
                    StructLayout::PACKED
                } else if has(c.c) {
                    StructLayout::empty()
                } else {
                    StructLayout::REORDER
                };
                let ids = self.s.stores.identifiers();
                let strs = self.s.stores.string_literals();
                let mut ir_fields = SmallVec::with_capacity(fields.len());
                for f in &fields {
                    ir_fields.push(IrField {
                        name: strs.intern(ids.get(f.name)),
                        ty: self.field(sub(f.ty), f.name)?,
                    });
                }
                let ir = self.ctx.intern_type(Ir::Struct { fields: ir_fields, layout });
                // the offsets by position as written: compile-time fields have none
                let mut layout_out = self.of(ir, Some(layout))?;
                let mut by_position = Vec::with_capacity(resolved_fields.len());
                let mut runtime = layout_out.offsets.iter();
                for f in resolved_fields.iter() {
                    by_position.push(if f.compile_time { 0 } else { *runtime.next().unwrap_or(&0) });
                }
                layout_out.offsets = by_position;
                return Ok(layout_out);
            }
            (EntityKind::Union, Header::Record(h)) => {
                if !h.params.is_empty() && args.is_empty() {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                }
                let mut members = SmallVec::<[IrType; 4]>::new();
                for f in h.fields.iter().filter(|f| !f.compile_time) {
                    members.push(self.field(sub(f.ty), f.name)?);
                }
                self.storage(&members)?
            }
            (EntityKind::Enum, Header::Enum(h)) => {
                if !h.params.is_empty() && args.is_empty() {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                }
                let tag = match h.tag {
                    Some(t) => self.ir(t)?,
                    // one variant and nothing else: there is nothing to tell apart, so no tag (as Rust's)
                    None if h.variants.len() <= 1 && h.variants.iter().all(|v| v.payload.is_empty() && v.value.is_none()) => {
                        return self.of(self.tuple(&[]), None);
                    }
                    None => {
                        // the smallest integer that holds every tag
                        let mut largest = h.variants.len().saturating_sub(1) as i128;
                        let mut next = 0i128;
                        for v in &h.variants {
                            let tag = v.value.unwrap_or(next);
                            largest = largest.max(tag);
                            next = tag + 1;
                        }
                        let bits = [8u32, 16, 32, 64].into_iter().find(|&b| largest < 1i128 << b).unwrap_or(64);
                        self.ctx.intern_type(Ir::Integer(bits))
                    }
                };
                let mut payloads = SmallVec::<[IrType; 4]>::new();
                for v in h.variants.iter().filter(|v| !v.payload.is_empty()) {
                    let mut tys = SmallVec::<[IrType; 3]>::new();
                    for &t in &v.payload {
                        tys.push(self.field(sub(t), v.name)?);
                    }
                    payloads.push(match tys.as_slice() {
                        [one] => *one,
                        many => self.tuple(many),
                    });
                }
                if payloads.is_empty() {
                    tag
                } else {
                    let storage = self.storage(&payloads)?;
                    let ir = self.ctx.intern_type(Ir::Struct {
                        fields: smallvec![
                            IrField { name: c.tag_str, ty: tag },
                            IrField { name: c.payload_str, ty: storage },
                        ],
                        layout: StructLayout::empty(),
                    });
                    // the tag's offset and the payload's
                    return self.of(ir, Some(StructLayout::empty()));
                }
            }
            _ => return Err(SizeStop::Unsized(Unsized::Error, None)),
        };
        self.of(ir, None)
    }

    /// A field's IR type: what makes it unsized is named by the field.
    fn field(&self, ty: TypeId, name: IdentifierId) -> Result<IrType, SizeStop> {
        self.ir(ty).map_err(|stop| match stop {
            SizeStop::Unsized(why, None) => SizeStop::Unsized(why, Some(name)),
            other => other,
        })
    }

    /// The IR type `ty` lowers to; a declared type's comes from its own `Sized` stage.
    pub fn ir(&self, ty: TypeId) -> Result<IrType, SizeStop> {
        let ctx = self.ctx;
        let ir = match self.s.types.get(ty) {
            Type::Int { bits, lanes, .. } => self.lanes(ctx.intern_type(Ir::Integer(u32::from(*bits))), *lanes),
            Type::Index { .. } => ctx.intern_type(Ir::Index),
            Type::Within { base, .. } => self.ir(*base)?,
            Type::Mask { lanes } => self.lanes(ctx.intern_type(Ir::Integer(1)), *lanes),
            Type::Float { format, lanes } => {
                let kind = match format {
                    FloatFormat::F16 => FloatKind::F16,
                    FloatFormat::BF16 => FloatKind::BF16,
                    FloatFormat::F32 => FloatKind::F32,
                    FloatFormat::F64 => FloatKind::F64,
                    FloatFormat::F128 => FloatKind::F128,
                };
                self.lanes(ctx.intern_type(Ir::Float(kind)), *lanes)
            }
            Type::Unit | Type::Never => self.tuple(&[]),
            // a raw pointer is an address; a function/closure value is `{ fn_ptr, env_ptr }` (16 B, 2 registers)
            Type::Ptr { .. } => ctx.intern_type(Ir::Ptr),
            Type::Fn { .. } => {
                let ptr = ctx.intern_type(Ir::Ptr);
                self.tuple(&[ptr, ptr])
            }
            Type::SomeFn { .. } => {
                // Concrete value-closure layout is resolved during lowering from its owner's `ClosureBody`.
                return Err(SizeStop::Unsized(Unsized::Generic, None));
            }
            Type::Tuple { elems, .. } => {
                let mut tys = SmallVec::<[IrType; 4]>::new();
                for &e in elems.iter() {
                    tys.push(self.ir(e)?);
                }
                self.tuple(&tys)
            }
            Type::Array { elem, len } => {
                let Some(len) = (match len { CtValue::Int(n) => u64::try_from(*n).ok(), _ => None }) else {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                };
                let elem = self.ir(*elem)?;
                ctx.intern_type(Ir::Array { elem, len: Dim::Fixed(len) })
            }
            Type::Nominal { entity, args } if args.is_empty() => {
                let key = self.stages.key(UnitId::Entity(*entity), EntityStage::Sized);
                match self.stages.status(key) {
                    (true, _) => self
                        .s
                        .entities
                        .layout(*entity)
                        .ok_or(SizeStop::Unsized(Unsized::Error, None))?
                        .ir,
                    (false, true) => return Err(SizeStop::Unsized(Unsized::Error, None)),
                    (false, false) if self.eager => self.nested(*entity, &[])?.ir,
                    (false, false) => return Err(SizeStop::Wait(key)),
                }
            }
            // an instance (`Slice(u8)`): its declaration's layout with the arguments put in
            Type::Nominal { entity, args } => {
                let key = self.stages.key(UnitId::Entity(*entity), EntityStage::Header);
                match self.stages.status(key) {
                    (true, _) => self.nested(*entity, args)?.ir,
                    (false, true) => return Err(SizeStop::Unsized(Unsized::Error, None)),
                    (false, false) => return Err(SizeStop::Wait(key)),
                }
            }
            Type::Param { .. } | Type::Dependent { .. } | Type::Deferred => {
                return Err(SizeStop::Unsized(Unsized::Generic, None));
            }
            Type::Type => return Err(SizeStop::Unsized(Unsized::CompileTime, None)),
            Type::Error => return Err(SizeStop::Unsized(Unsized::Error, None)),
        };
        Ok(ir)
    }

    fn lanes(&self, elem: IrType, lanes: u32) -> IrType {
        if lanes == 1 {
            return elem;
        }
        self.ctx.intern_type(Ir::Vector { elem, dims: smallvec![VecDim::Fixed(lanes)] })
    }

    /// Positional fields, the language's layout (a tuple, a payload of several values).
    fn tuple(&self, elems: &[IrType]) -> IrType {
        let strs = self.s.stores.string_literals();
        let fields = elems
            .iter()
            .enumerate()
            .map(|(i, &ty)| IrField { name: strs.intern(i.to_string()), ty })
            .collect();
        self.ctx.intern_type(Ir::Struct { fields, layout: StructLayout::REORDER })
    }

    /// Room for any one of `members`: as large as the largest, as aligned as the most aligned. An integer when that is
    /// one of 1 to 16 bytes as wide as it is aligned, else an array of integers of the alignment (frontend-syntax.md
    /// section 4).
    fn storage(&self, members: &[IrType]) -> Result<IrType, SizeStop> {
        let (mut size, mut align) = (0u64, 1u64);
        for &m in members {
            let l = layout_for(self.rules, self.ctx, m).ok_or(SizeStop::Unsized(Unsized::Error, None))?;
            size = size.max(l.size);
            align = align.max(l.align);
        }
        let size = size.div_ceil(align) * align;
        let ctx = self.ctx;
        Ok(if size == 0 {
            self.tuple(&[])
        } else if size == align && size <= 16 {
            ctx.intern_type(Ir::Integer((size * 8) as u32))
        } else {
            let elem = ctx.intern_type(Ir::Integer((align * 8) as u32));
            ctx.intern_type(Ir::Array { elem, len: Dim::Fixed(size / align) })
        })
    }

    /// `ir`'s layout by DIL's rules, and a struct's field offsets (`layout`: how it was laid out).
    fn of(&self, ir: IrType, layout: Option<StructLayout>) -> Result<Layout, SizeStop> {
        let l = layout_for(self.rules, self.ctx, ir).ok_or(SizeStop::Unsized(Unsized::Error, None))?;
        let packed = layout.is_some_and(|l| l.contains(StructLayout::PACKED));
        let offsets = match (layout, self.ctx.get_type(ir)) {
            (Some(_), _) if packed => bit_offsets_for(self.rules, self.ctx, ir).unwrap_or_default(),
            (Some(layout), Some(Ir::Struct { fields, .. })) => {
                let tys: SmallVec<[IrType; 8]> = fields.iter().map(|f| f.ty).collect();
                let mut offsets = vec![0; tys.len()];
                let mut at = 0u64;
                for i in physical_order_for(self.rules, self.ctx, &tys, layout) {
                    let f = layout_for(self.rules, self.ctx, tys[i]).ok_or(SizeStop::Unsized(Unsized::Error, None))?;
                    at = at.div_ceil(f.align) * f.align;
                    offsets[i] = at;
                    at += f.size;
                }
                offsets
            }
            _ => Vec::new(),
        };
        Ok(Layout { size: l.size, align: l.align, ir, offsets, packed })
    }

    /// Computes size and alignment for any concrete frontend type `ty`.
    pub fn type_layout(&self, ty: TypeId) -> Result<Layout, SizeStop> {
        let ir = self.ir(ty)?;
        self.of(ir, None)
    }

    /// Computes the total physical byte offset of `steps` starting from `root` (section 47).
    /// Rejects `@repr(packed)` structs where fields live at bit offsets instead of byte offsets.
    pub fn keypath_byte_offset(&self, root: TypeId, steps: &[KeyPathStep]) -> Result<u64, KeyPathOffsetErr> {
        let c = &self.s.common;
        let mut total = 0u64;
        let mut cur = root;
        for &step in steps {
            match step {
                KeyPathStep::Field(name) => {
                    let Type::Nominal { entity, args } = self.s.types.get(cur) else {
                        return Err(KeyPathOffsetErr::Invalid);
                    };
                    let (entity, args) = (*entity, args.clone());
                    let Some(Header::Record(h)) = self.s.entities.header(entity) else {
                        return Err(KeyPathOffsetErr::Invalid);
                    };
                    let resolved_fields = self
                        .s
                        .resolve_record_fields_cached(self.stages, entity, &args, h)
                        .map_err(|_| KeyPathOffsetErr::Invalid)?;
                    let Some(idx) = resolved_fields.iter().position(|f| f.name == name) else {
                        return Err(KeyPathOffsetErr::Invalid);
                    };
                    let field_ty = crate::types::subst::subst(self.s, resolved_fields[idx].ty, entity, &args);
                    if h.repr.contains(&c.transparent) {
                        cur = field_ty;
                        continue;
                    }
                    if h.repr.contains(&c.packed) {
                        return Err(KeyPathOffsetErr::Packed { ty: cur, field: name });
                    }
                    let layout = self.instance(entity, &args)?;
                    total += *layout.offsets.get(idx).ok_or(KeyPathOffsetErr::Invalid)?;
                    cur = field_ty;
                }
                KeyPathStep::TupleIndex(idx) => {
                    let Type::Tuple { elems, .. } = self.s.types.get(cur) else {
                        return Err(KeyPathOffsetErr::Invalid);
                    };
                    let next = *elems.get(idx as usize).ok_or(KeyPathOffsetErr::Invalid)?;
                    let ir = self.ir(cur)?;
                    let layout = self.of(ir, Some(StructLayout::empty()))?;
                    total += *layout.offsets.get(idx as usize).ok_or(KeyPathOffsetErr::Invalid)?;
                    cur = next;
                }
            }
        }
        Ok(total)
    }
}

/// Why a key path's runtime byte offset couldn't be computed.
#[derive(Debug)]
pub enum KeyPathOffsetErr {
    /// A struct along the path is `@repr(packed)` (fields live at bit offsets, not byte offsets).
    Packed { ty: TypeId, field: IdentifierId },
    /// Sizing failed or waited on another unit.
    Size(SizeStop),
    /// The step didn't match the expected struct/tuple layout.
    Invalid,
}

impl From<SizeStop> for KeyPathOffsetErr {
    fn from(s: SizeStop) -> Self {
        KeyPathOffsetErr::Size(s)
    }
}
