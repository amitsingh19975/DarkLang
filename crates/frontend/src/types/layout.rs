//! Sizes (frontend-arch.md section 2's `Sized`; frontend-syntax.md section 4): each type as the IR type it lowers to,
//! laid out by DIL's own rules (`dil::parser::ir::layout`) for the target, so the front end and the IR agree on every
//! offset. A struct is `struct<reorder, ...>` (`struct(c)`: C's order, `struct(packed)`: one integer of its fields'
//! bits); a union is its storage, an integer or an array of them; an enum with no payload is its tag, and one with
//! payloads `struct<tag, payload storage>` in C's order.

use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::parser::ir::context::Context;
use dark_lang_dil::parser::ir::ids::TypeId as IrType;
use dark_lang_dil::parser::ir::layout::{Rules, bit_offsets_for, layout_for, physical_order_for};
use dark_lang_dil::parser::ir::types::{Dim, Field as IrField, FloatKind, StructLayout, Type as Ir, VecDim};
use smallvec::{SmallVec, smallvec};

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
    /// `struct(opaque)`: used only behind a pointer.
    Opaque,
    /// `struct(transparent)` with other than one field.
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
}

impl<'a> Sizer<'a> {
    pub fn new(s: &'a Session, stages: &'a Stages) -> Self {
        Sizer {
            s,
            stages,
            ctx: s.vm.context(),
            rules: s.rules,
        }
    }

    /// The layout of the type declaration `e` (or of the type a constant names).
    pub fn entity(&self, e: EntityId) -> Result<Layout, SizeStop> {
        let entity = self.s.entities.get(e);
        let header = self.s.entities.header(e).ok_or(SizeStop::Unsized(Unsized::Error, None))?;
        let ir = match (entity.kind, header) {
            (EntityKind::Constant, Header::Constant(crate::comptime::value::CtValue::Type(t))) => {
                return self.of(self.ir(*t)?, None);
            }
            (EntityKind::Struct, Header::Record(h)) => {
                if !h.params.is_empty() {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                }
                let words: Vec<String> = h.repr.iter().map(|&w| self.text(w)).collect();
                let has = |w: &str| words.iter().any(|x| x == w);
                if h.variant.is_some_and(|v| self.text(v) == "comptime") {
                    return Err(SizeStop::Unsized(Unsized::CompileTime, None));
                }
                if has("opaque") {
                    return Err(SizeStop::Unsized(Unsized::Opaque, None));
                }
                let fields: Vec<_> = h.fields.iter().filter(|f| !f.compile_time).collect();
                if has("transparent") {
                    let [only] = fields.as_slice() else {
                        return Err(SizeStop::Unsized(Unsized::NotOneField, None));
                    };
                    return self.of(self.field(only.ty, only.name)?, None);
                }
                let layout = if has("packed") {
                    StructLayout::PACKED
                } else if has("c") {
                    StructLayout::empty()
                } else {
                    StructLayout::REORDER
                };
                let mut ir_fields = SmallVec::new();
                for f in &fields {
                    ir_fields.push(IrField {
                        name: self.s.stores.string_literals().intern(self.text(f.name)),
                        ty: self.field(f.ty, f.name)?,
                    });
                }
                let ir = self.ctx.intern_type(Ir::Struct { fields: ir_fields, layout });
                // the offsets by position as written: compile-time fields have none
                let mut layout_out = self.of(ir, Some(layout))?;
                let mut by_position = Vec::with_capacity(h.fields.len());
                let mut runtime = layout_out.offsets.iter();
                for f in &h.fields {
                    by_position.push(if f.compile_time { 0 } else { *runtime.next().unwrap_or(&0) });
                }
                layout_out.offsets = by_position;
                return Ok(layout_out);
            }
            (EntityKind::Union, Header::Record(h)) => {
                if !h.params.is_empty() {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                }
                let mut members = Vec::new();
                for f in h.fields.iter().filter(|f| !f.compile_time) {
                    members.push(self.field(f.ty, f.name)?);
                }
                self.storage(&members)?
            }
            (EntityKind::Enum, Header::Enum(h)) => {
                if !h.params.is_empty() {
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
                let mut payloads = Vec::new();
                for v in h.variants.iter().filter(|v| !v.payload.is_empty()) {
                    let mut tys = SmallVec::<[IrType; 3]>::new();
                    for &t in &v.payload {
                        tys.push(self.field(t, v.name)?);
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
                    let name = |n: &str| self.s.stores.string_literals().intern(n);
                    let ir = self.ctx.intern_type(Ir::Struct {
                        fields: smallvec![
                            IrField { name: name("tag"), ty: tag },
                            IrField { name: name("payload"), ty: storage },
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
            // a function value is a function pointer
            Type::Fn { .. } => ctx.intern_type(Ir::Ptr),
            Type::Nominal { entity, args } if args.is_empty() => {
                let key = self.stages.key(UnitId::Entity(*entity), EntityStage::Sized);
                if self.stages.failed(key) {
                    return Err(SizeStop::Unsized(Unsized::Error, None));
                }
                if !self.stages.reached(key) {
                    return Err(SizeStop::Wait(key));
                }
                self.s
                    .entities
                    .layout(*entity)
                    .ok_or(SizeStop::Unsized(Unsized::Error, None))?
                    .ir
            }
            Type::Nominal { .. } => return Err(SizeStop::Unsized(Unsized::Instance, None)),
            Type::Param { .. } | Type::Dependent { .. } => return Err(SizeStop::Unsized(Unsized::Generic, None)),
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
        let fields = elems
            .iter()
            .enumerate()
            .map(|(i, &ty)| IrField { name: self.s.stores.string_literals().intern(i.to_string()), ty })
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
                let tys: Vec<IrType> = fields.iter().map(|f| f.ty).collect();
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

    fn text(&self, name: IdentifierId) -> String {
        self.s.stores.identifiers().get(name).to_string()
    }
}
