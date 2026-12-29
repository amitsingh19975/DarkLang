//! Sizes (frontend-arch.md section 2's `Sized`; frontend-syntax.md section 4): each type as the IR type it lowers to,
//! laid out by DIL's own rules (`dil::parser::ir::layout`) for the target, so the front end and the IR agree on every
//! offset.
//!
//! Layout rules use C (declaration) field order by default, with explicit `@repr(reorder)` and Zig-style `@repr(packed)`:
//! - Plain `struct` / tuple / `@repr(c)`: fixed C field order (`StructLayout::empty()`), no reordering.
//! - `@repr(reorder)` `struct`: unpacked `struct<reorder, ...>` (fields sorted by decreasing alignment).
//! - `@repr(packed)` `struct`: bit-packed integer of its fields' bits; `@repr(reorder, packed)` sorts by decreasing bit width.
//! - Plain `enum` (including `Option(T)`): unpacked default layout with Rust-style niche optimization (reusing invalid
//!   bit patterns in non-null pointers, `Slice`, `str`, `bool`, `NonZero` / `within` integers, sub-byte/packed ints,
//!   enums, and structs/tuples containing them), single-variant tag elision, and `reorder`/tag-flattened variant storage.

use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use dark_lang_dil::parser::ir::context::Context;
use dark_lang_dil::parser::ir::ids::TypeId as IrType;
use dark_lang_dil::parser::ir::layout::{Rules, bit_offsets_for, layout_for, physical_order_for};
use dark_lang_dil::parser::ir::types::{Dim, Field as IrField, FloatKind, StructLayout, Type as Ir, VecDim};
use smallvec::{SmallVec, smallvec};

use crate::comptime::value::{CtValue, KeyPathStep};

use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::syntax::NodeKind as K;
use crate::types::header::Header;
use crate::types::ty::{FloatFormat, Type};
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Key, Stages, UnitId};

/// Metadata for one `@drop(.explicit, msg?)` consuming method declared on a nominal type.
#[derive(Clone, Debug)]
pub struct ExplicitDropper {
    pub entity: EntityId,
    pub name: IdentifierId,
    pub message: Option<String>,
}

/// Identifies a single owned linear field of a wrapper struct or tuple.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LinearFieldKey {
    Named(IdentifierId),
    Tuple(u32),
}

/// Formats a `@drop(.explicit)` method call preview as a syntax-highlighted [`AnnotatedString`],
/// e.g. `.commit()` or `.deinit(inout alloc)`.
pub fn format_dropper_call_styled(s: &Session, dropper: &ExplicitDropper) -> AnnotatedString {
    let mname = s.stores.identifiers().get(dropper.name);
    let ent = s.entities.get(dropper.entity);
    let tree = s.sources.tree(ent.file);
    let tokens = s.sources.lexed(ent.file);
    let func = tree.child(ent.node, 3);
    let mut params: SmallVec<[(String, String); 4]> = SmallVec::new();
    if tree.kind(func) == K::Fn {
        let plist = tree.child(func, 1);
        for (idx, p) in tree.nodes(plist).enumerate() {
            if idx == 0 {
                // Skip `move self`.
                continue;
            }
            if !matches!(tree.kind(p), K::Param | K::VariadicParam) {
                continue;
            }
            let mode_node = tree.child(p, 1);
            let name_node = tree.child(p, 2);
            let mode_txt = if tree.kind(mode_node) != K::None {
                tree.token(mode_node)
                    .map(|tok| tokens.get_token_text(tok).into_owned())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let name_txt = tree
                .token(name_node)
                .map(|tok| tokens.get_token_text(tok).into_owned())
                .unwrap_or_else(|| "_".to_owned());
            params.push((mode_txt, name_txt));
        }
    }
    AnnotatedString::builder()
        .syntax(|mut syn| {
            syn = syn.punct(".").global(mname).punct("(");
            for (i, (mode_txt, name_txt)) in params.iter().enumerate() {
                if i > 0 {
                    syn = syn.punct(", ");
                }
                if !mode_txt.is_empty() {
                    syn = syn.keyword(mode_txt.as_str()).plain(" ");
                }
                syn = syn.value(name_txt.as_str());
            }
            syn.punct(")")
        })
        .build()
}

/// Formats a `@drop(.explicit)` method call preview from its AST declaration, e.g. `.commit()` or `.deinit(inout alloc)`.
pub fn format_dropper_call(s: &Session, dropper: &ExplicitDropper) -> String {
    format_dropper_call_styled(s, dropper).to_plain_string()
}

/// True if `dropper` is callable from `caller_file` (same file, same package for `@private`, or public).
pub fn is_dropper_visible(s: &Session, caller_file: FileId, dropper: &ExplicitDropper) -> bool {
    let ent = s.entities.get(dropper.entity);
    if ent.file == caller_file {
        return true;
    }
    let same_pkg = s.sources.get(ent.file).package == s.sources.get(caller_file).package;
    ent.visible_from(same_pkg)
}

/// Builds a rich, styled `help:` [`AnnotatedString`] for an unconsumed linear value, combining all
/// `@drop(.explicit)` methods with syntax-highlighted call previews (and hiding `@private` method names
/// while preserving their custom guidance message).
pub fn format_explicit_drop_help(
    s: &Session,
    caller_file: FileId,
    target_desc: &str,
    droppers: &[ExplicitDropper],
) -> AnnotatedString {
    let visible: SmallVec<[&ExplicitDropper; 4]> =
        droppers.iter().filter(|d| is_dropper_visible(s, caller_file, d)).collect();
    if visible.is_empty() {
        let msgs: SmallVec<[&str; 2]> =
            droppers.iter().filter_map(|d| d.message.as_deref()).collect();
        if msgs.len() == 1 {
            return crate::report::rich_text(msgs[0]);
        }
        if msgs.len() > 1 {
            let mut b = AnnotatedString::builder()
                .text("consume ")
                .identifier(target_desc)
                .text(":");
            for m in msgs {
                b = b.text("\n  ").dimmed("-").text(" ").extend(crate::report::rich_text(m));
            }
            return b.build();
        }
        return AnnotatedString::builder()
            .text("consume ")
            .identifier(target_desc)
            .text(" by passing it to a ")
            .syntax(|syn| syn.keyword("move"))
            .text(" parameter, returning it, or passing it to ")
            .code("core.mem.forget")
            .build();
    }
    if visible.len() == 1 {
        let d = visible[0];
        let mut b = AnnotatedString::builder()
            .text("consume ")
            .identifier(target_desc)
            .text(" with ")
            .extend(format_dropper_call_styled(s, d));
        if let Some(msg) = &d.message {
            b = b.text(" ").dimmed("—").text(" ").extend(crate::report::rich_text(msg));
        }
        return b.build();
    }
    let any_msg = visible.iter().any(|d| d.message.is_some());
    if !any_msg {
        let mut b = AnnotatedString::builder()
            .text("consume ")
            .identifier(target_desc)
            .text(" with ");
        let n = visible.len();
        for (i, d) in visible.iter().enumerate() {
            if i > 0 {
                if n == 2 {
                    b = b.text(" or ");
                } else if i + 1 == n {
                    b = b.text(", or ");
                } else {
                    b = b.text(", ");
                }
            }
            b = b.extend(format_dropper_call_styled(s, d));
        }
        return b.build();
    }
    let mut b = AnnotatedString::builder()
        .text("consume ")
        .identifier(target_desc)
        .text(" with one of:");
    for d in visible {
        b = b
            .text("\n  ")
            .dimmed("-")
            .text(" ")
            .extend(format_dropper_call_styled(s, d));
        if let Some(msg) = &d.message {
            b = b.text(" ").dimmed("—").text(" ").extend(crate::report::rich_text(msg));
        }
    }
    b.build()
}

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

/// One step down into an aggregate IR struct, tuple, fixed array, or flattened enum to reach a niche-bearing scalar leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NicheStep {
    Field { name: String, index: usize },
    ArrayElem0,
    FlatTag { tag_ir: IrType },
}

/// A contiguous (wrapping mod `2^storage_bits`) range of invalid bit patterns inside a scalar leaf of a type `T`
/// that an enclosing enum can borrow to encode unit variants without extra tag storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Niche {
    /// Field path from the root IR value of `T` to the niche-bearing scalar leaf.
    pub path: SmallVec<[NicheStep; 4]>,
    /// True when the leaf is a non-null aligned `!llvm.ptr` (`start = 0`, `count = alignOf(T)`).
    pub is_ptr: bool,
    /// True when the leaf is a 1D `memref<?xT>` whose aligned pointer is non-null (`start = 0`, `count = alignOf(T)`).
    pub is_memref: bool,
    /// Logical valid bit width of the leaf (`1` for `bool`, `31` for `u31`/`TypeRef`, `8`/`16`/`32`/`64` for byte-sized ints).
    pub value_bits: u32,
    /// Byte-aligned storage integer width in bits (`8`, `16`, `32`, `64`, `128`).
    pub storage_bits: u32,
    /// First invalid bit pattern (unsigned, in `0..(1 << storage_bits)`).
    pub start: u128,
    /// Number of consecutive invalid bit patterns (mod `2^storage_bits`) starting at `start`.
    pub count: u128,
}

/// One variant's flattened IR struct inside [`EnumLayout::TaggedFlat`] (`tag` always at byte offset 0).
#[derive(Debug, Clone)]
pub struct FlatVariantLayout {
    /// `Ir::Struct` with `StructLayout::empty()`: field 0 is `tag` at offset 0, followed by payload fields in greedy
    /// padding-minimizing physical order.
    pub struct_ir: IrType,
    /// Physical order of logical payload field indices (`0..payload.len()`).
    pub field_order: SmallVec<[usize; 4]>,
    /// Logical payload types of this variant.
    pub payload_tys: SmallVec<[TypeId; 4]>,
}

/// Complete physical layout strategy of an `enum` (shared across `Sizer`, lowering, constants, and `#run` VM).
#[derive(Debug, Clone)]
pub enum EnumLayout {
    /// Zero-sized singleton payload-less enum (`tuple<>`).
    Empty { ir: IrType },
    /// Single payload-bearing variant without `@repr(c)` or explicit tag: no discriminant stored (`ir == payload_ir`).
    SingleVariant {
        ir: IrType,
        variant: u32,
        payload_tys: SmallVec<[TypeId; 4]>,
    },
    /// Payload-less multi-variant enum represented directly as its tag integer.
    UnitTag {
        ir: IrType,
        tag_bits: u32,
    },
    /// Rust-style niche-optimized enum: one data-bearing variant plus `k >= 1` unit variants encoded inside
    /// unused bit patterns of the data variant's payload.
    Niche {
        /// Final IR type of the enum (equals `payload_ir`, except any sub-byte niche leaf like `i1`/`i31` is widened
        /// to its storage integer `i8`/`i32` with identical size, alignment, and offsets).
        ir: IrType,
        /// Original IR type of `data_variant`'s payload (a single value or positional tuple of its fields).
        payload_ir: IrType,
        data_variant: u32,
        payload_tys: SmallVec<[TypeId; 4]>,
        niche: Niche,
        /// `(variant_index, niche_bit_pattern)` for every unit variant (`k >= 1`).
        unit_niches: SmallVec<[(u32, u128); 4]>,
    },
    /// Single data-bearing variant plus `k >= 1` unit variants with no usable niche: `tag` and the data variant's
    /// fields live in one `struct<reorder, tag, f0, f1, ...>` (zero punning, packs small fields beside `tag`).
    SingleDataTagged {
        ir: IrType,
        tag_ir: IrType,
        tag_bits: u32,
        data_variant: u32,
        payload_tys: SmallVec<[TypeId; 4]>,
        layout: StructLayout,
    },
    /// Standard tagged union `struct<tag, payload>` (`StructLayout::REORDER` by default, C order for `@repr(c)`).
    Tagged {
        ir: IrType,
        tag_ir: IrType,
        tag_bits: u32,
        storage_ir: IrType,
        layout: StructLayout,
    },
    /// Multi-payload-variant default enum where per-variant `tag`-at-0 flattening saves space over `Tagged`
    /// (e.g. `enum E { a(u8, i32), b(u16, u8) }` -> 8 bytes instead of 12).
    TaggedFlat {
        ir: IrType,
        tag_ir: IrType,
        tag_bits: u32,
        /// Indexed by variant index (`None` for unit variants, which only store `tag` at byte offset 0).
        variants: Vec<Option<FlatVariantLayout>>,
    },
}

impl EnumLayout {
    pub fn ir(&self) -> IrType {
        match self {
            EnumLayout::Empty { ir }
            | EnumLayout::SingleVariant { ir, .. }
            | EnumLayout::UnitTag { ir, .. }
            | EnumLayout::Niche { ir, .. }
            | EnumLayout::SingleDataTagged { ir, .. }
            | EnumLayout::Tagged { ir, .. }
            | EnumLayout::TaggedFlat { ir, .. } => *ir,
        }
    }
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
    /// Holds a scalable SIMD vector whose width is only known at run time (`Simd(T)`).
    Scalable,
    /// Something it holds couldn't be made (reported already).
    Error,
}

/// Returns `true` if frontend type `ty` is or recursively contains a scalable SIMD vector.
pub fn type_contains_scalable(s: &Session, ty: TypeId) -> bool {
    type_contains_scalable_depth(s, ty, 0)
}

fn type_contains_scalable_depth(s: &Session, ty: TypeId, depth: u32) -> bool {
    if depth > 32 {
        return false;
    }
    match s.types.get(ty).clone() {
        Type::Int { scalable: true, .. }
        | Type::Float { scalable: true, .. }
        | Type::Mask { scalable: true, .. } => true,
        Type::Within { base, .. } | Type::Array { elem: base, .. } | Type::MemRef { elem: base, .. } => {
            type_contains_scalable_depth(s, base, depth + 1)
        }
        Type::Tuple { elems, .. } => {
            elems.iter().any(|&e| type_contains_scalable_depth(s, e, depth + 1))
        }
        Type::Nominal { entity, args } => match s.entities.header(entity) {
            Some(Header::Constant(CtValue::Type(t))) => {
                type_contains_scalable_depth(s, *t, depth + 1)
            }
            Some(Header::Record(h)) => {
                if !h.params.is_empty() && args.is_empty() {
                    return false;
                }
                h.fields.iter().filter(|f| !f.compile_time).any(|f| {
                    let ft = crate::types::subst::subst(s, f.ty, entity, &args);
                    type_contains_scalable_depth(s, ft, depth + 1)
                })
            }
            Some(Header::Enum(h)) => {
                if !h.params.is_empty() && args.is_empty() {
                    return false;
                }
                h.variants.iter().any(|v| {
                    v.payload.iter().any(|&pt| {
                        let st = crate::types::subst::subst(s, pt, entity, &args);
                        type_contains_scalable_depth(s, st, depth + 1)
                    })
                })
            }
            _ => false,
        },
        _ => false,
    }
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
    /// Comptime VM lowering mode (`Lowerer::reuse == true`): `Type::Type` and opaque comptime handle types
    /// (`Diag`, `Code`, `TokenStream`, `Token`, `Span`, `Loc`, `Schema`, `CtVal`, fieldless `struct.comptime`/`.opaque`)
    /// lay out as 8-byte `i64` handles, and field-bearing `struct.comptime` / `enum.comptime` are sized normally.
    comptime_vm: bool,
    depth: std::cell::Cell<u32>,
}

/// Returns `true` when nominal entity `e` is represented as an opaque `i64` handle inside the comptime DIL VM.
pub fn is_ct_handle_entity(s: &Session, e: EntityId) -> bool {
    let wk = &s.well_known;
    if [
        wk.code,
        wk.diag.diag,
        wk.token_stream.stream,
        wk.token_stream.token,
        wk.span,
        wk.loc,
        wk.schema.schema,
        wk.schema.ct_val,
    ]
    .into_iter()
    .flatten()
    .any(|id| id == e)
    {
        return true;
    }
    if s.entities.get(e).kind != EntityKind::Struct {
        return false;
    }
    let c = &s.common;
    matches!(
        s.entities.header(e),
        Some(Header::Record(h))
            if h.fields.is_empty()
                && h.splices.is_empty()
                && (h.variant == Some(c.comptime) || h.variant == Some(c.opaque))
    )
}

/// Returns `true` when `ty` is represented as an opaque `i64` handle inside the comptime DIL VM.
pub fn is_ct_handle_type(s: &Session, ty: TypeId) -> bool {
    matches!(s.types.get(ty), Type::Nominal { entity, .. } if is_ct_handle_entity(s, *entity))
}

impl<'a> Sizer<'a> {
    pub fn new(s: &'a Session, stages: &'a Stages) -> Self {
        Sizer {
            s,
            stages,
            ctx: s.vm.context(),
            rules: s.rules,
            eager: false,
            comptime_vm: false,
            depth: std::cell::Cell::new(0),
        }
    }

    /// A sizer that lays out what isn't `Sized` yet from its header (lowering's, see `eager`).
    pub fn eager(s: &'a Session, stages: &'a Stages) -> Self {
        Sizer { eager: true, ..Sizer::new(s, stages) }
    }

    /// Eager sizer for comptime DIL VM lowering (`Type::Type` and opaque comptime handle types -> `i64`).
    pub fn eager_comptime(s: &'a Session, stages: &'a Stages) -> Self {
        Sizer { eager: true, comptime_vm: true, ..Sizer::new(s, stages) }
    }

    /// Builds the DIL IR type of declared entity `e` instantiated with `args`, allowing register-only
    /// `!Sized` structs and single-data enums containing scalable SIMD vectors (while still rejecting
    /// `@repr(c)`, `@repr(packed)`, unions, and multi-payload enums with scalable fields).
    pub fn ir_instance(&self, e: EntityId, args: &[CtValue]) -> Result<IrType, SizeStop> {
        if self.depth.get() > 256 {
            return Err(SizeStop::Unsized(Unsized::Error, None));
        }
        self.depth.set(self.depth.get() + 1);
        let out = self.ir_instance_inner(e, args);
        self.depth.set(self.depth.get() - 1);
        out
    }

    fn ir_instance_inner(&self, e: EntityId, args: &[CtValue]) -> Result<IrType, SizeStop> {
        let entity = self.s.entities.get(e);
        let header = match self.s.entities.header(e) {
            Some(h) => h,
            None if self.eager => {
                let key = self.stages.key(UnitId::Entity(e), EntityStage::Header);
                return Err(if self.stages.failed(key) {
                    SizeStop::Unsized(Unsized::Error, None)
                } else {
                    SizeStop::Wait(key)
                });
            }
            None => return Err(SizeStop::Unsized(Unsized::Error, None)),
        };
        let sub = |t: TypeId| {
            if let Type::Dependent { owner, node } = *self.s.types.get(t)
                && owner == e
                && !args.is_empty()
                && let Some(Header::Record(rh)) = self.s.entities.header(owner)
            {
                let mut env = crate::comptime::fold::Env::new(self.s.entities.get(e).file);
                let self_ty = self.s.types.intern(Type::Nominal { entity: e, args: args.to_vec().into_boxed_slice() });
                env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                for (p, a) in rh.params.iter().zip(args.iter()) {
                    if p.ty == self.s.types.type_type() {
                        env.bind(p.name, a.clone());
                    } else {
                        env.bind_typed(p.name, a.clone(), p.ty);
                    }
                }
                let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                if let Ok(resolved) = folder.ty(&env, node) {
                    return resolved;
                }
            }
            crate::types::subst::subst(self.s, t, e, args)
        };
        let c = &self.s.common;
        match (entity.kind, header) {
            (EntityKind::Constant, Header::Constant(crate::comptime::value::CtValue::Type(t))) => {
                self.ir(*t)
            }
            (EntityKind::Struct, Header::Record(h)) => {
                if !h.params.is_empty() && args.is_empty() {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                }
                let has = |w: IdentifierId| h.repr.contains(&w);
                if self.comptime_vm && is_ct_handle_entity(self.s, e) {
                    return Ok(self.ctx.intern_type(Ir::Integer(64)));
                }
                if h.variant == Some(c.comptime) && !self.comptime_vm {
                    return Err(SizeStop::Unsized(Unsized::CompileTime, None));
                }
                if h.variant == Some(c.opaque) && !self.comptime_vm {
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
                    let mut non_zst: SmallVec<[IrType; 2]> = SmallVec::new();
                    for f in &fields {
                        let ir = self.field(sub(f.ty), f.name)?;
                        if let Some(fl) = layout_for(self.rules, self.ctx, ir)
                            && fl.size == 0
                            && fl.align == 1
                        {
                            continue;
                        }
                        non_zst.push(ir);
                    }
                    let [only] = non_zst.as_slice() else {
                        return Err(SizeStop::Unsized(Unsized::NotOneField, None));
                    };
                    return Ok(*only);
                }
                Ok(self.build_record_ir_and_layout(e, args, h, &resolved_fields, false)?.0)
            }
            (EntityKind::Union, Header::Record(h)) => {
                if !h.params.is_empty() && args.is_empty() {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                }
                let mut members = SmallVec::<[IrType; 4]>::new();
                for f in h.fields.iter().filter(|f| !f.compile_time) {
                    members.push(self.field(sub(f.ty), f.name)?);
                }
                self.storage(&members)
            }
            (EntityKind::Enum, Header::Enum(_)) => Ok(self.enum_layout(e, args)?.ir()),
            _ => Err(SizeStop::Unsized(Unsized::Error, None)),
        }
    }

    /// Returns `true` when `e` is a valid register-only `!Sized` declaration holding a scalable SIMD
    /// vector (a plain non-`@repr(c)`/`@repr(packed)` struct or single-data enum, or a type alias constant).
    pub fn allows_scalable_value(&self, e: EntityId) -> bool {
        let entity = self.s.entities.get(e);
        let Some(header) = self.s.entities.header(e) else {
            return false;
        };
        let c = &self.s.common;
        match (entity.kind, header) {
            (EntityKind::Constant, Header::Constant(CtValue::Type(t))) => self.ir(*t).is_ok(),
            (EntityKind::Struct, Header::Record(h)) => {
                !h.repr.contains(&c.c) && !h.repr.contains(&c.packed) && self.ir_instance(e, &[]).is_ok()
            }
            (EntityKind::Enum, Header::Enum(h)) => {
                !h.repr.contains(&c.c) && self.ir_instance(e, &[]).is_ok()
            }
            _ => false,
        }
    }

    /// The layout of the type declaration `e` (or of the type a constant names).
    pub fn entity(&self, e: EntityId) -> Result<Layout, SizeStop> {
        self.instance(e, &[])
    }

    /// The layout of the generic declaration `e` given `args` (`Slice(u8)`), or of `e` itself with none: its fields' and
    /// payloads' types with the arguments put in.
    /// The layout of the declared type `e` with `args`. Every access to a field asks for it, so it is worked out once.
    pub fn instance(&self, e: EntityId, args: &[CtValue]) -> Result<Layout, SizeStop> {
        let ty = self.s.types.intern(Type::Nominal { entity: e, args: args.to_vec().into_boxed_slice() });
        let mode = self.cache_mode();
        if let Some(cached) = self.s.layout_caches.get_instance(ty, mode) {
            return Ok(cached);
        }
        // (only an answer is kept: what stops it may be gone the next time)
        let layout = self.work_out_instance(e, args)?;
        self.s.layout_caches.insert_instance(ty, mode, layout.clone());
        Ok(layout)
    }

    fn work_out_instance(&self, e: EntityId, args: &[CtValue]) -> Result<Layout, SizeStop> {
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
        let sub = |t: TypeId| {
            if let Type::Dependent { owner, node } = *self.s.types.get(t)
                && owner == e
                && !args.is_empty()
                && let Some(Header::Record(rh)) = self.s.entities.header(owner)
            {
                let mut env = crate::comptime::fold::Env::new(self.s.entities.get(e).file);
                let self_ty = self.s.types.intern(Type::Nominal { entity: e, args: args.to_vec().into_boxed_slice() });
                env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                for (p, a) in rh.params.iter().zip(args.iter()) {
                    if p.ty == self.s.types.type_type() {
                        env.bind(p.name, a.clone());
                    } else {
                        env.bind_typed(p.name, a.clone(), p.ty);
                    }
                }
                let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                if let Ok(resolved) = folder.ty(&env, node) {
                    return resolved;
                }
            }
            crate::types::subst::subst(self.s, t, e, args)
        };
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
                if self.comptime_vm && is_ct_handle_entity(self.s, e) {
                    let i64_ir = self.ctx.intern_type(Ir::Integer(64));
                    return self.of(i64_ir, None);
                }
                if h.variant == Some(c.comptime) && !self.comptime_vm {
                    return Err(SizeStop::Unsized(Unsized::CompileTime, None));
                }
                if h.variant == Some(c.opaque) && !self.comptime_vm {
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
                        let Some(fl) = layout_for(self.rules, self.ctx, ir) else {
                            let why = if dark_lang_dil::parser::passes::has_scalable(self.ctx, ir) {
                                Unsized::Scalable
                            } else {
                                Unsized::Error
                            };
                            return Err(SizeStop::Unsized(why, Some(f.name)));
                        };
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
                let (_, layout_out) = self.build_record_ir_and_layout(e, args, h, &resolved_fields, true)?;
                return Ok(layout_out.expect("layout requested"));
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
            (EntityKind::Enum, Header::Enum(_)) => {
                let el = self.enum_layout(e, args)?;
                return match el {
                    EnumLayout::SingleDataTagged { ir, layout, .. }
                    | EnumLayout::Tagged { ir, layout, .. } => self.of(ir, Some(layout)),
                    other => self.of(other.ir(), None),
                };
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

    #[inline]
    fn cache_mode(&self) -> u8 {
        (self.comptime_vm as u8) | ((self.eager as u8) << 1)
    }

    /// The IR type `ty` lowers to; a declared type's comes from its own `Sized` stage.
    pub fn ir(&self, ty: TypeId) -> Result<IrType, SizeStop> {
        let mode = self.cache_mode();
        if let Some(cached) = self.s.layout_caches.get_ir(ty, mode) {
            return Ok(cached);
        }
        let ctx = self.ctx;
        let ir = match self.s.types.get(ty) {
            Type::Int { bits, lanes, scalable, .. } => {
                self.lanes(ctx.intern_type(Ir::Integer(u32::from(*bits))), *lanes, *scalable)
            }
            Type::Index { .. } => ctx.intern_type(Ir::Index),
            Type::Within { base, .. } => self.ir(*base)?,
            Type::Mask { lanes, scalable } => self.lanes(ctx.intern_type(Ir::Integer(1)), *lanes, *scalable),
            Type::Float { format, lanes, scalable } => {
                let kind = match format {
                    FloatFormat::F16 => FloatKind::F16,
                    FloatFormat::BF16 => FloatKind::BF16,
                    FloatFormat::F32 => FloatKind::F32,
                    FloatFormat::F64 => FloatKind::F64,
                    FloatFormat::F128 => FloatKind::F128,
                };
                self.lanes(ctx.intern_type(Ir::Float(kind)), *lanes, *scalable)
            }
            Type::Unit | Type::Never => self.tuple(&[]),
            // a raw pointer is an address; a function/closure value is `{ fn_ptr, env_ptr }` (16 B, 2 registers)
            Type::Ptr { .. } => ctx.intern_type(Ir::Ptr),
            Type::MemRef { elem, dims } => {
                let ir_dims = match dims {
                    None => smallvec![Dim::Dynamic],
                    Some(CtValue::Array(elems)) => {
                        let mut out = SmallVec::with_capacity(elems.len());
                        for e in elems.iter() {
                            match e {
                                CtValue::Int(-1) => out.push(Dim::Dynamic),
                                CtValue::Int(n) if *n >= 0 => out.push(Dim::Fixed(*n as u64)),
                                _ => return Err(SizeStop::Unsized(Unsized::Generic, None)),
                            }
                        }
                        out
                    }
                    Some(_) => return Err(SizeStop::Unsized(Unsized::Generic, None)),
                };
                let elem = if dims.is_none() && self.memref_elem_is_cyclic(*elem)? {
                    // Recursive `memref<?xSelf>` (e.g. `View` containing `Vec(View)` or `[]View`):
                    // break the structural DIL type cycle by erasing the descriptor element type to `i8`.
                    // A 1D dynamic `memref<?xT>` lowers to an element-independent `{ ptr, len }` descriptor,
                    // and indexing/slicing scales via `elem_ir` (`llvm.getelementptr[T]`).
                    ctx.intern_type(Ir::Integer(8))
                } else {
                    let e = self.ir(*elem)?;
                    if dark_lang_dil::parser::passes::has_scalable(ctx, e) {
                        return Err(SizeStop::Unsized(Unsized::Scalable, None));
                    }
                    e
                };
                ctx.intern_type(Ir::Memref {
                    elem,
                    dims: ir_dims,
                    attrs: dark_lang_dil::parser::ir::ids::AttrId::INVALID,
                })
            }
            Type::Fn { thin: true, .. } => ctx.intern_type(Ir::Ptr),
            Type::Fn { thin: false, .. } => {
                let ptr = ctx.intern_type(Ir::Ptr);
                self.tuple(&[ptr, ptr])
            }
            Type::SomeFn { owner, closure, .. } => {
                // Concrete value-closure layout: inline tuple of its captured environment fields (`()` if captureless).
                let Some(caps) = self.s.closure_captures.get(&(*owner, *closure)) else {
                    return Err(SizeStop::Unsized(Unsized::Generic, None));
                };
                let caps = caps.clone();
                if caps.is_empty() {
                    self.tuple(&[])
                } else {
                    let ptr = ctx.intern_type(Ir::Ptr);
                    let mut tys = SmallVec::<[IrType; 4]>::new();
                    for cap in caps.iter() {
                        if !cap.by_val {
                            tys.push(ptr);
                        } else {
                            let ir = self.ir(cap.ty)?;
                            if ir != self.tuple(&[]) {
                                tys.push(ir);
                            }
                        }
                    }
                    self.tuple(&tys)
                }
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
                if dark_lang_dil::parser::passes::has_scalable(ctx, elem) {
                    return Err(SizeStop::Unsized(Unsized::Scalable, None));
                }
                ctx.intern_type(Ir::Array { elem, len: Dim::Fixed(len) })
            }
            Type::Nominal { entity, args } if args.is_empty() => {
                if self.s.entities.is_anon_record(*entity) {
                    return self.ir_instance(*entity, &[]);
                }
                if self.comptime_vm {
                    if is_ct_handle_entity(self.s, *entity) {
                        return Ok(self.ctx.intern_type(Ir::Integer(64)));
                    }
                    let key = self.stages.key(UnitId::Entity(*entity), EntityStage::Header);
                    return match self.stages.status(key) {
                        (true, _) => self.ir_instance(*entity, &[]),
                        (false, true) => Err(SizeStop::Unsized(Unsized::Error, None)),
                        (false, false) => Err(SizeStop::Wait(key)),
                    };
                }
                let key = self.stages.key(UnitId::Entity(*entity), EntityStage::Sized);
                match self.stages.status(key) {
                    (true, _) => match self.s.entities.layout(*entity) {
                        Some(l) => l.ir,
                        // Register-only `!Sized` scalable struct/enum/alias: build its IR type directly.
                        None => self.ir_instance(*entity, &[])?,
                    },
                    (false, true) => return Err(SizeStop::Unsized(Unsized::Error, None)),
                    (false, false) if self.eager => self.ir_instance(*entity, &[])?,
                    (false, false) => return Err(SizeStop::Wait(key)),
                }
            }
            // an instance (`Slice(u8)`, `Option(Simd(f32))`): its declaration's IR type with the arguments put in
            Type::Nominal { entity, args } => {
                if self.comptime_vm && is_ct_handle_entity(self.s, *entity) {
                    return Ok(self.ctx.intern_type(Ir::Integer(64)));
                }
                let key = self.stages.key(UnitId::Entity(*entity), EntityStage::Header);
                match self.stages.status(key) {
                    (true, _) => self.ir_instance(*entity, args)?,
                    (false, true) => return Err(SizeStop::Unsized(Unsized::Error, None)),
                    (false, false) => return Err(SizeStop::Wait(key)),
                }
            }
            Type::Param { .. } | Type::Dependent { .. } | Type::Deferred => {
                return Err(SizeStop::Unsized(Unsized::Generic, None));
            }
            Type::Type if self.comptime_vm => self.ctx.intern_type(Ir::Integer(64)),
            Type::Type => return Err(SizeStop::Unsized(Unsized::CompileTime, None)),
            Type::Error => return Err(SizeStop::Unsized(Unsized::Error, None)),
        };
        self.s.layout_caches.insert_ir(ty, mode, ir);
        Ok(ir)
    }

    /// Returns `true` when `elem` transitively reaches itself through structural fields/variants/memrefs
    /// (e.g. `View` containing `Vec(View)` or `Node` containing `[]Node`), meaning `Ir::Memref { elem }`
    /// would form an infinite structural DIL type if lowered with `elem`'s full IR type.
    #[inline]
    fn memref_elem_is_cyclic(&self, elem: TypeId) -> Result<bool, SizeStop> {
        if !matches!(
            self.s.types.get(elem),
            Type::Nominal { .. } | Type::Tuple { .. } | Type::Array { .. } | Type::MemRef { .. } | Type::Within { .. }
        ) {
            return Ok(false);
        }
        self.memref_elem_is_cyclic_slow(elem)
    }

    #[inline(never)]
    fn memref_elem_is_cyclic_slow(&self, elem: TypeId) -> Result<bool, SizeStop> {
        let mut seen = Vec::with_capacity(8);
        let mut stack = Vec::with_capacity(8);
        stack.push(elem);
        while let Some(cur) = stack.pop() {
            if seen.len() >= 32 || seen.contains(&cur) {
                continue;
            }
            seen.push(cur);
            match self.s.types.get(cur) {
                Type::Within { base, .. } | Type::Array { elem: base, .. } => {
                    if *base == elem {
                        return Ok(true);
                    }
                    stack.push(*base);
                }
                Type::MemRef { elem: inner, .. } => {
                    if *inner == elem {
                        return Ok(true);
                    }
                    stack.push(*inner);
                }
                Type::Tuple { elems, .. } => {
                    for &e in elems.iter() {
                        if e == elem {
                            return Ok(true);
                        }
                        stack.push(e);
                    }
                }
                Type::Nominal { entity, args } => {
                    let entity = *entity;
                    if Some(entity) == self.s.well_known.ptr
                        || Some(entity) == self.s.well_known.default_string
                        || Some(entity) == self.s.well_known.key_path
                        || Some(entity) == self.s.well_known.field_path
                        || Some(entity) == self.s.well_known.case_path
                    {
                        continue;
                    }
                    let header = match self.s.entities.header(entity) {
                        Some(h) => h,
                        None if self.eager => {
                            let key = self.stages.key(UnitId::Entity(entity), EntityStage::Header);
                            if self.stages.failed(key) {
                                continue;
                            }
                            return Err(SizeStop::Wait(key));
                        }
                        None => continue,
                    };
                    let sub = |t: TypeId| {
                    if let Type::Dependent { owner, node } = *self.s.types.get(t)
                        && owner == entity
                        && !args.is_empty()
                        && let Some(Header::Record(rh)) = self.s.entities.header(owner)
                    {
                        let mut env = crate::comptime::fold::Env::new(self.s.entities.get(entity).file);
                        let self_ty = self.s.types.intern(Type::Nominal { entity, args: args.to_vec().into_boxed_slice() });
                        env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                        for (p, a) in rh.params.iter().zip(args.iter()) {
                            if p.ty == self.s.types.type_type() {
                                env.bind(p.name, a.clone());
                            } else {
                                env.bind_typed(p.name, a.clone(), p.ty);
                            }
                        }
                        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                        if let Ok(resolved) = folder.ty(&env, node) {
                            return resolved;
                        }
                    }
                    crate::types::subst::subst(self.s, t, entity, args)
                };
                    match header {
                        Header::Constant(CtValue::Type(t)) => {
                            let t = sub(*t);
                            if t == elem {
                                return Ok(true);
                            }
                            stack.push(t);
                        }
                        Header::Record(h) => {
                            for f in h.fields.iter().filter(|f| !f.compile_time) {
                                let fty = sub(f.ty);
                                if fty == elem {
                                    return Ok(true);
                                }
                                stack.push(fty);
                            }
                        }
                        Header::Enum(h) => {
                            for v in &h.variants {
                                for p in &v.payload {
                                    let pty = sub(*p);
                                    if pty == elem {
                                        return Ok(true);
                                    }
                                    stack.push(pty);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Ok(false)
    }

    fn lanes(&self, elem: IrType, lanes: u32, scalable: bool) -> IrType {
        if scalable {
            return self.ctx.intern_type(Ir::Vector { elem, dims: smallvec![VecDim::Scalable(lanes)] });
        }
        if lanes == 1 {
            return elem;
        }
        self.ctx.intern_type(Ir::Vector { elem, dims: smallvec![VecDim::Fixed(lanes)] })
    }

    /// Positional fields, declaration order (a tuple, a payload of several values).
    fn tuple(&self, elems: &[IrType]) -> IrType {
        self.tuple_with(elems, StructLayout::empty())
    }

    fn tuple_with(&self, elems: &[IrType], layout: StructLayout) -> IrType {
        let strs = self.s.stores.string_literals();
        let fields = elems
            .iter()
            .enumerate()
            .map(|(i, &ty)| IrField { name: strs.intern(i.to_string()), ty })
            .collect();
        self.ctx.intern_type(Ir::Struct { fields, layout })
    }

    /// Room for any one of `members`: as large as the largest, as aligned as the most aligned. An integer when that is
    /// one of 1 to 16 bytes as wide as it is aligned, else an array of integers of the alignment (frontend-syntax.md
    /// section 4).
    fn storage(&self, members: &[IrType]) -> Result<IrType, SizeStop> {
        let (mut size, mut align) = (0u64, 1u64);
        for &m in members {
            let Some(l) = layout_for(self.rules, self.ctx, m) else {
                let why = if dark_lang_dil::parser::passes::has_scalable(self.ctx, m) {
                    Unsized::Scalable
                } else {
                    Unsized::Error
                };
                return Err(SizeStop::Unsized(why, None));
            };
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
        let Some(l) = layout_for(self.rules, self.ctx, ir) else {
            let why = if dark_lang_dil::parser::passes::has_scalable(self.ctx, ir) {
                Unsized::Scalable
            } else {
                Unsized::Error
            };
            return Err(SizeStop::Unsized(why, None));
        };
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
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } => {
                let (e, args) = (*entity, args.clone());
                self.instance(e, &args)
            }
            Type::Within { base, .. } => self.type_layout(*base),
            Type::Array { elem, .. } => {
                let elem = *elem;
                let ir = self.ir(ty)?;
                let mut l = self.of(ir, None)?;
                if let Ok(el) = self.type_layout(elem) {
                    l.align = l.align.max(el.align);
                }
                Ok(l)
            }
            _ => {
                let ir = self.ir(ty)?;
                self.of(ir, None)
            }
        }
    }

    /// Evaluates a generic-dependent `@align(expr)` attribute for concrete `args`.
    fn eval_align_expr(
        &self,
        entity: EntityId,
        args: &[CtValue],
        h: &crate::types::header::RecordHeader,
        expr: crate::syntax::NodeId,
    ) -> Result<Option<u64>, SizeStop> {
        let entity_file = self.s.entities.get(entity).file;
        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
        let mut inner = crate::comptime::fold::Env::new(entity_file);
        for (p, v) in h.params.iter().zip(args.iter()) {
            inner.bind(p.name, v.clone());
        }
        match folder.fold(&inner, expr) {
            Ok(CtValue::Int(n)) if n >= 1 && n <= (1i128 << 29) && (n as u64).is_power_of_two() => {
                Ok(Some(n as u64))
            }
            Err(crate::comptime::fold::Stop::Wait(k)) => Err(SizeStop::Wait(k)),
            Err(crate::comptime::fold::Stop::Generic) => Err(SizeStop::Unsized(Unsized::Generic, None)),
            _ => Err(SizeStop::Unsized(Unsized::Error, None)),
        }
    }

    /// Builds the DIL `Ir::Struct` type and (when `need_layout`) the full frontend [`Layout`]
    /// for a non-transparent `struct`, handling both regular structs and `@align(...)` over-aligned
    /// structs/fields (including fields whose own type is over-aligned).
    fn build_record_ir_and_layout(
        &self,
        e: EntityId,
        args: &[CtValue],
        h: &crate::types::header::RecordHeader,
        resolved_fields: &[crate::types::header::Field],
        need_layout: bool,
    ) -> Result<(IrType, Option<Layout>), SizeStop> {
        let c = &self.s.common;
        let has = |w: IdentifierId| h.repr.contains(&w);
        let sub = |t: TypeId| {
            if let Type::Dependent { owner, node } = *self.s.types.get(t)
                && owner == e
                && !args.is_empty()
                && let Some(Header::Record(rh)) = self.s.entities.header(owner)
            {
                let mut env = crate::comptime::fold::Env::new(self.s.entities.get(e).file);
                let self_ty = self.s.types.intern(Type::Nominal { entity: e, args: args.to_vec().into_boxed_slice() });
                env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                for (p, a) in rh.params.iter().zip(args.iter()) {
                    if p.ty == self.s.types.type_type() {
                        env.bind(p.name, a.clone());
                    } else {
                        env.bind_typed(p.name, a.clone(), p.ty);
                    }
                }
                let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                if let Ok(resolved) = folder.ty(&env, node) {
                    return resolved;
                }
            }
            crate::types::subst::subst(self.s, t, e, args)
        };
        let fields: SmallVec<[&crate::types::header::Field; 8]> =
            resolved_fields.iter().filter(|f| !f.compile_time).collect();

        let struct_align = match (h.align, h.align_expr) {
            (Some(a), _) => Some(a),
            (None, Some(expr)) => self.eval_align_expr(e, args, h, expr)?,
            (None, None) => None,
        };

        let mut field_irs: SmallVec<[IrType; 8]> = SmallVec::with_capacity(fields.len());
        let mut field_explicit_aligns: SmallVec<[Option<u64>; 8]> = SmallVec::with_capacity(fields.len());
        let mut field_true_layouts: SmallVec<[Option<(u64, u64)>; 8]> = SmallVec::with_capacity(fields.len());
        let mut any_overaligned = struct_align.is_some();

        for f in &fields {
            let fty = sub(f.ty);
            let fir = self.field(fty, f.name)?;
            if (has(c.c) || has(c.packed)) && dark_lang_dil::parser::passes::has_scalable(self.ctx, fir) {
                return Err(SizeStop::Unsized(Unsized::Scalable, Some(f.name)));
            }
            let explicit_a = match (f.align, f.align_expr) {
                (Some(a), _) => Some(a),
                (None, Some(expr)) => self.eval_align_expr(e, args, h, expr)?,
                (None, None) => None,
            };
            if explicit_a.is_some() {
                any_overaligned = true;
            }
            // Check if the field's own type is over-aligned relative to its DIL IR natural alignment.
            let ir_nat_align = layout_for(self.rules, self.ctx, fir).map(|l| l.align);
            let true_la = if !has(c.packed) {
                self.type_layout(fty).ok().map(|l| (l.size, l.align))
            } else {
                None
            };
            if let (Some((_, ta)), Some(na)) = (true_la, ir_nat_align)
                && ta > na
            {
                any_overaligned = true;
            }
            field_irs.push(fir);
            field_explicit_aligns.push(explicit_a);
            field_true_layouts.push(true_la);
        }

        let ids = self.s.stores.identifiers();
        let strs = self.s.stores.string_literals();

        if !any_overaligned || has(c.packed) {
            let mut layout = StructLayout::empty();
            if has(c.packed) {
                layout |= StructLayout::PACKED;
            }
            if has(c.reorder) && !has(c.c) {
                layout |= StructLayout::REORDER;
            }
            let mut ir_fields = SmallVec::with_capacity(fields.len());
            for (f, &fir) in fields.iter().zip(&field_irs) {
                ir_fields.push(IrField {
                    name: strs.intern(ids.get(f.name)),
                    ty: fir,
                });
            }
            let ir = self.ctx.intern_type(Ir::Struct { fields: ir_fields, layout });
            if !need_layout {
                return Ok((ir, None));
            }
            let mut layout_out = self.of(ir, Some(layout))?;
            let mut by_position = Vec::with_capacity(resolved_fields.len());
            let mut runtime = layout_out.offsets.iter();
            for f in resolved_fields.iter() {
                by_position.push(if f.compile_time { 0 } else { *runtime.next().unwrap_or(&0) });
            }
            layout_out.offsets = by_position;
            return Ok((ir, Some(layout_out)));
        }

        // Over-aligned struct or field(s): compute exact physical order, effective alignments,
        // and explicit byte-padding fields so DIL, VM, MLIR, and LLVM agree on every byte offset & size.
        let n = fields.len();
        let mut sizes: SmallVec<[u64; 8]> = SmallVec::with_capacity(n);
        let mut eff_aligns: SmallVec<[u64; 8]> = SmallVec::with_capacity(n);
        for i in 0..n {
            let (sz, nat_a) = match field_true_layouts[i] {
                Some(pair) => pair,
                None => match layout_for(self.rules, self.ctx, field_irs[i]) {
                    Some(l) => (l.size, l.align),
                    None => {
                        let why = if dark_lang_dil::parser::passes::has_scalable(self.ctx, field_irs[i]) {
                            Unsized::Scalable
                        } else {
                            Unsized::Error
                        };
                        return Err(SizeStop::Unsized(why, Some(fields[i].name)));
                    }
                },
            };
            sizes.push(sz);
            eff_aligns.push(nat_a.max(field_explicit_aligns[i].unwrap_or(1)));
        }

        let mut order: SmallVec<[usize; 8]> = (0..n).collect();
        if has(c.reorder) && !has(c.c) {
            order.sort_by(|&a, &b| eff_aligns[b].cmp(&eff_aligns[a]));
        }

        let i8_ir = self.ctx.intern_type(Ir::Integer(8));
        let mut ir_fields: SmallVec<[IrField; 3]> = SmallVec::with_capacity(n * 2);
        let mut runtime_offsets: SmallVec<[u64; 8]> = smallvec::smallvec![0u64; n];
        let mut at = 0u64;
        let mut total_align = struct_align.unwrap_or(1);
        let mut pad_idx = 0usize;

        for &i in &order {
            let a = eff_aligns[i];
            total_align = total_align.max(a);
            let aligned = at.div_ceil(a) * a;
            if aligned > at {
                let pad_len = aligned - at;
                let pad_ty = self.ctx.intern_type(Ir::Array { elem: i8_ir, len: Dim::Fixed(pad_len) });
                ir_fields.push(IrField {
                    name: strs.intern(format!("__align_pad{pad_idx}")),
                    ty: pad_ty,
                });
                pad_idx += 1;
            }
            runtime_offsets[i] = aligned;
            ir_fields.push(IrField {
                name: strs.intern(ids.get(fields[i].name)),
                ty: field_irs[i],
            });
            at = aligned + sizes[i];
        }

        let total_size = at.div_ceil(total_align) * total_align;
        if total_size > at {
            let tail_len = total_size - at;
            let pad_ty = self.ctx.intern_type(Ir::Array { elem: i8_ir, len: Dim::Fixed(tail_len) });
            ir_fields.push(IrField {
                name: strs.intern("__align_tail_pad"),
                ty: pad_ty,
            });
        }

        let ir = self.ctx.intern_type(Ir::Struct { fields: ir_fields, layout: StructLayout::empty() });
        if !need_layout {
            return Ok((ir, None));
        }

        let mut by_position = Vec::with_capacity(resolved_fields.len());
        let mut runtime = runtime_offsets.iter();
        for f in resolved_fields.iter() {
            by_position.push(if f.compile_time { 0 } else { *runtime.next().unwrap_or(&0) });
        }
        Ok((
            ir,
            Some(Layout {
                size: total_size,
                align: total_align,
                ir,
                offsets: by_position,
                packed: false,
            }),
        ))
    }

    /// Computes byte offsets for every element of tuple type `ty` in one pass (O(N)).
    pub fn tuple_offsets(&self, ty: TypeId) -> Option<Vec<u64>> {
        let ir = self.ir(ty).ok()?;
        Some(self.of(ir, Some(StructLayout::empty())).ok()?.offsets)
    }

    /// Byte offsets of the fields of the IR struct or tuple type `ir`, in field order (`None` if it has no layout).
    pub fn ir_offsets(&self, ir: IrType) -> Option<Vec<u64>> {
        let layout = match self.ctx.get_type(ir) {
            Some(Ir::Struct { layout, .. }) => *layout,
            _ => StructLayout::empty(),
        };
        Some(self.of(ir, Some(layout)).ok()?.offsets)
    }

    /// Computes the full physical [`EnumLayout`] for an enum `TypeId` (`Type::Nominal`).
    pub fn enum_layout_of(&self, ty: TypeId) -> Result<EnumLayout, SizeStop> {
        let mode = self.cache_mode();
        if let Some(cached) = self.s.layout_caches.get_enum(ty, mode) {
            return Ok(cached);
        }
        let Type::Nominal { entity, args } = self.s.types.get(ty) else {
            return Err(SizeStop::Unsized(Unsized::Error, None));
        };
        let (entity, args) = (*entity, args.clone());
        let layout = self.enum_layout(entity, &args)?;
        self.s.layout_caches.insert_enum(ty, mode, layout.clone());
        Ok(layout)
    }

    /// Computes the physical [`EnumLayout`] of enum declaration `e` instantiated with `args`:
    /// Rust-style niche optimization + `reorder` / flattened variant layouts by default, or fixed
    /// C layout for `@repr(c)`.
    pub fn enum_layout(&self, e: EntityId, args: &[CtValue]) -> Result<EnumLayout, SizeStop> {
        if self.depth.get() > 256 {
            return Err(SizeStop::Unsized(Unsized::Error, None));
        }
        let header = match self.s.entities.header(e) {
            Some(Header::Enum(h)) => h,
            None if self.eager => {
                let key = self.stages.key(UnitId::Entity(e), EntityStage::Header);
                return Err(if self.stages.failed(key) {
                    SizeStop::Unsized(Unsized::Error, None)
                } else {
                    SizeStop::Wait(key)
                });
            }
            _ => return Err(SizeStop::Unsized(Unsized::Error, None)),
        };
        if !header.params.is_empty() && args.is_empty() {
            return Err(SizeStop::Unsized(Unsized::Generic, None));
        }
        let c = &self.s.common;
        let is_repr_c = header.repr.contains(&c.c);
        let has_explicit_tag = header.tag.is_some();
        let has_explicit_values = header.variants.iter().any(|v| v.explicit);
        let sub = |t: TypeId| {
            if let Type::Dependent { owner, node } = *self.s.types.get(t)
                && owner == e
                && !args.is_empty()
                && let Some(Header::Record(rh)) = self.s.entities.header(owner)
            {
                let mut env = crate::comptime::fold::Env::new(self.s.entities.get(e).file);
                let self_ty = self.s.types.intern(Type::Nominal { entity: e, args: args.to_vec().into_boxed_slice() });
                env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                for (p, a) in rh.params.iter().zip(args.iter()) {
                    if p.ty == self.s.types.type_type() {
                        env.bind(p.name, a.clone());
                    } else {
                        env.bind_typed(p.name, a.clone(), p.ty);
                    }
                }
                let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                if let Ok(resolved) = folder.ty(&env, node) {
                    return resolved;
                }
            }
            crate::types::subst::subst(self.s, t, e, args)
        };

        let (tag_ir, tag_bits) = {
            let ir = self.ir(crate::types::header::enum_tag_type(self.s, header))?;
            let bits = match self.ctx.get_type(ir) {
                Some(Ir::Integer(b) | Ir::Signed(b) | Ir::Unsigned(b)) => *b,
                Some(Ir::Index) => self.rules.pointer_width,
                _ => layout_for(self.rules, self.ctx, ir).map_or(8, |l| (l.size * 8) as u32),
            };
            (ir, bits)
        };

        let mut data_variants: SmallVec<[(u32, SmallVec<[TypeId; 4]>, SmallVec<[IrType; 4]>); 4]> = SmallVec::new();
        for (vi, v) in header.variants.iter().enumerate() {
            if v.payload.is_empty() {
                continue;
            }
            let mut ptys = SmallVec::<[TypeId; 4]>::new();
            let mut pirs = SmallVec::<[IrType; 4]>::new();
            for &t in &v.payload {
                let st = sub(t);
                ptys.push(st);
                pirs.push(self.field(st, v.name)?);
            }
            data_variants.push((vi as u32, ptys, pirs));
        }

        // 0. Payload-less enum
        if data_variants.is_empty() {
            if header.variants.len() <= 1 && !has_explicit_tag && !has_explicit_values && !is_repr_c {
                return Ok(EnumLayout::Empty { ir: self.tuple(&[]) });
            }
            return Ok(EnumLayout::UnitTag { ir: tag_ir, tag_bits });
        }

        // 1. Single payload-bearing variant with no unit variants, no `@repr(c)`, no explicit tag: no discriminant stored.
        if header.variants.len() == 1 && !is_repr_c && !has_explicit_tag && !has_explicit_values {
            let (vi, ptys, pirs) = data_variants.pop().expect("one");
            let ir = match pirs.as_slice() {
                [one] => *one,
                many => self.tuple(many),
            };
            return Ok(EnumLayout::SingleVariant { ir, variant: vi, payload_tys: ptys });
        }

        // 2. Single data-bearing variant + `k >= 1` unit variants under default layout: try Rust-style niche optimization,
        //    else `SingleDataTagged` (`struct<reorder, tag, f0, f1, ...>`).
        if !is_repr_c && !has_explicit_tag && data_variants.len() == 1 {
            let (dv, ptys, pirs) = data_variants.pop().expect("one");
            let payload_ir = match pirs.as_slice() {
                [one] => *one,
                many => self.tuple(many),
            };
            let payload_ty = match ptys.as_slice() {
                [one] => *one,
                many => self.s.types.intern(Type::Tuple {
                    elems: many.iter().copied().collect(),
                    names: Box::new([]),
                }),
            };
            let unit_count = (header.variants.len() - 1) as u128;
            self.depth.set(self.depth.get() + 1);
            let niche = self.niche_of(payload_ty);
            self.depth.set(self.depth.get() - 1);
            if let Some(niche) = niche?
                && niche.count >= unit_count
            {
                let mut unit_niches = SmallVec::<[(u32, u128); 4]>::new();
                let mut k = 0u128;
                let mask = if niche.storage_bits >= 128 {
                    u128::MAX
                } else {
                    (1u128 << niche.storage_bits) - 1
                };
                for vi in 0..header.variants.len() as u32 {
                    if vi == dv {
                        continue;
                    }
                    let bit_pat = niche.start.wrapping_add(k) & mask;
                    unit_niches.push((vi, bit_pat));
                    k += 1;
                }
                let ir = if !niche.is_ptr && niche.value_bits < niche.storage_bits {
                    let storage_leaf = self.ctx.intern_type(Ir::Integer(niche.storage_bits));
                    self.replace_niche_leaf(payload_ir, &niche.path, storage_leaf)
                        .unwrap_or(payload_ir)
                } else {
                    payload_ir
                };
                return Ok(EnumLayout::Niche {
                    ir,
                    payload_ir,
                    data_variant: dv,
                    payload_tys: ptys,
                    niche,
                    unit_niches,
                });
            }

            // No usable niche: put `tag` alongside the data variant's fields in one `struct<reorder, tag, f0, f1, ...>`.
            // This eliminates payload punning AND lets `reorder` pack small fields next to `tag` (e.g. `Pair { none, both(u8, i32) }` -> 8B).
            let strs = self.s.stores.string_literals();
            let mut fields = SmallVec::<[IrField; 3]>::with_capacity(1 + pirs.len());
            fields.push(IrField { name: c.tag_str, ty: tag_ir });
            for (fi, &fir) in pirs.iter().enumerate() {
                fields.push(IrField { name: strs.intern(format!("f{fi}")), ty: fir });
            }
            let ir = self.ctx.intern_type(Ir::Struct { fields, layout: StructLayout::REORDER });
            return Ok(EnumLayout::SingleDataTagged {
                ir,
                tag_ir,
                tag_bits,
                data_variant: dv,
                payload_tys: ptys,
                layout: StructLayout::REORDER,
            });
        }

        // 3. Multi-payload-variant enum (or `@repr(c)` / explicit tag).
        let mut payload_irs = SmallVec::<[IrType; 4]>::new();
        for (_, _, pirs) in &data_variants {
            payload_irs.push(match pirs.as_slice() {
                [one] => *one,
                many => self.tuple(many),
            });
        }
        let storage_ir = self.storage(&payload_irs)?;
        let struct_layout = if is_repr_c { StructLayout::empty() } else { StructLayout::REORDER };
        let tagged_ir = self.ctx.intern_type(Ir::Struct {
            fields: smallvec![
                IrField { name: c.tag_str, ty: tag_ir },
                IrField { name: c.payload_str, ty: storage_ir },
            ],
            layout: struct_layout,
        });

        // Under default layout, if any variant has >= 2 fields, check whether per-variant `tag`-at-0 greedy flattening
        // produces a strictly smaller enum than `struct<reorder, tag, payload_storage>` (Rust's multi-variant packing).
        if !is_repr_c && data_variants.iter().any(|(_, ptys, _)| ptys.len() >= 2) {
            let tag_size = layout_for(self.rules, self.ctx, tag_ir)
                .ok_or(SizeStop::Unsized(Unsized::Error, None))?
                .size;
            let strs = self.s.stores.string_literals();
            let mut flat_variants: Vec<Option<FlatVariantLayout>> = vec![None; header.variants.len()];
            let mut flat_members = SmallVec::<[IrType; 4]>::new();
            flat_members.push(tag_ir);
            let mut ok = true;
            for (vi, ptys, pirs) in &data_variants {
                let Some(field_order) = self.greedy_pack_after_tag(tag_size, pirs) else {
                    ok = false;
                    break;
                };
                let mut fields = SmallVec::<[IrField; 3]>::with_capacity(1 + pirs.len());
                fields.push(IrField { name: c.tag_str, ty: tag_ir });
                for &fi in &field_order {
                    fields.push(IrField { name: strs.intern(format!("f{fi}")), ty: pirs[fi] });
                }
                let struct_ir = self.ctx.intern_type(Ir::Struct { fields, layout: StructLayout::empty() });
                flat_members.push(struct_ir);
                flat_variants[*vi as usize] = Some(FlatVariantLayout {
                    struct_ir,
                    field_order,
                    payload_tys: ptys.clone(),
                });
            }
            if ok {
                let flat_ir = self.storage(&flat_members)?;
                let tagged_size = layout_for(self.rules, self.ctx, tagged_ir).map(|l| l.size);
                let flat_size = layout_for(self.rules, self.ctx, flat_ir).map(|l| l.size);
                if let (Some(ts), Some(fs)) = (tagged_size, flat_size)
                    && fs < ts
                {
                    return Ok(EnumLayout::TaggedFlat {
                        ir: flat_ir,
                        tag_ir,
                        tag_bits,
                        variants: flat_variants,
                    });
                }
            }
        }

        Ok(EnumLayout::Tagged {
            ir: tagged_ir,
            tag_ir,
            tag_bits,
            storage_ir,
            layout: struct_layout,
        })
    }

    /// Computes a deterministic, cycle-safe lower bound on `alignOf(ty)` without invoking `enum_layout` or `niche_of`.
    /// Because this never inspects pointer pointees or depends on the enclosing sizing stack, `niche_of(Ptr(T))`
    /// produces the exact same alignment-derived niche count whether queried inside `T` (recursive structs) or outside.
    fn min_guaranteed_align(&self, ty: TypeId, seen: &mut SmallVec<[EntityId; 8]>) -> Result<u32, SizeStop> {
        let ptr_align = (self.rules.pointer_width / 8).max(1);
        match self.s.types.get(ty).clone() {
            Type::Int { .. } | Type::Float { .. } | Type::Index { .. } | Type::Mask { .. } => {
                let ir = self.ir(ty)?;
                Ok(layout_for(self.rules, self.ctx, ir).map_or(1, |l| l.align as u32))
            }
            Type::Within { base, .. } => self.min_guaranteed_align(base, seen),
            Type::Ptr { .. } | Type::Fn { .. } | Type::MemRef { .. } => Ok(ptr_align),
            Type::Unit | Type::Never => Ok(1),
            Type::Array { elem, .. } => self.min_guaranteed_align(elem, seen),
            Type::Tuple { elems, .. } => {
                let mut align = 1u32;
                for &e in elems.iter() {
                    align = align.max(self.min_guaranteed_align(e, seen)?);
                }
                Ok(align)
            }
            Type::Nominal { entity, args } => {
                if seen.contains(&entity) {
                    return Ok(1);
                }
                let header = match self.s.entities.header(entity) {
                    Some(h) => h,
                    None => {
                        let key = self.stages.key(UnitId::Entity(entity), EntityStage::Header);
                        return if self.stages.failed(key) { Ok(1) } else { Err(SizeStop::Wait(key)) };
                    }
                };
                let kind = self.s.entities.get(entity).kind;
                let sub = |t: TypeId| crate::types::subst::subst(self.s, t, entity, &args);
                let c = &self.s.common;
                seen.push(entity);
                let res = match (kind, header) {
                    (EntityKind::Constant, Header::Constant(CtValue::Type(t))) => {
                        self.min_guaranteed_align(*t, seen)
                    }
                    (EntityKind::Struct, Header::Record(h)) => {
                        if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                            || h.repr.contains(&c.packed)
                        {
                            Ok(1)
                        } else {
                            match self.s.resolve_record_fields_cached(self.stages, entity, &args, h) {
                                Ok(fields) => {
                                    let mut align = h.align.unwrap_or(1) as u32;
                                    for f in fields.iter().filter(|f| !f.compile_time) {
                                        if let Some(fa) = f.align {
                                            align = align.max(fa as u32);
                                        }
                                        align = align.max(self.min_guaranteed_align(sub(f.ty), seen)?);
                                    }
                                    Ok(align)
                                }
                                Err(crate::comptime::fold::Stop::Wait(k)) => Err(SizeStop::Wait(k)),
                                Err(_) => Ok(1),
                            }
                        }
                    }
                    (EntityKind::Union, Header::Record(h)) => {
                        if (!h.params.is_empty() && args.is_empty()) || h.repr.contains(&c.packed) {
                            Ok(1)
                        } else {
                            let mut align = 1u32;
                            for f in h.fields.iter().filter(|f| !f.compile_time) {
                                align = align.max(self.min_guaranteed_align(sub(f.ty), seen)?);
                            }
                            Ok(align)
                        }
                    }
                    (EntityKind::Enum, Header::Enum(h)) => {
                        if !h.params.is_empty() && args.is_empty() {
                            Ok(1)
                        } else {
                            let mut align = 1u32;
                            if let Some(tag) = h.tag {
                                align = align.max(self.min_guaranteed_align(tag, seen)?);
                            }
                            for v in &h.variants {
                                for &p in &v.payload {
                                    align = align.max(self.min_guaranteed_align(sub(p), seen)?);
                                }
                            }
                            Ok(align)
                        }
                    }
                    _ => Ok(1),
                };
                seen.pop();
                res
            }
            _ => Ok(1),
        }
    }

    /// Finds the best (largest-count) unused bit-pattern niche inside `ty`, if any.
    /// Recursively inspects pointers, `bool`, `within` restricted integers, sub-byte/non-power-of-two integers,
    /// single-field `@repr(packed)` structs (e.g. `TypeRef`), enums (unit, tagged, and already-niched),
    /// `@repr(transparent)` wrappers, structs, and tuples.
    pub fn niche_of(&self, ty: TypeId) -> Result<Option<Niche>, SizeStop> {
        if self.depth.get() > 256 {
            return Ok(None);
        }
        match self.s.types.get(ty).clone() {
            Type::Ptr { pointee } => {
                // Every non-null aligned `Ptr(T)` (including `Ptr(T).dangling()`, whose address is `alignOf(T)`)
                // never takes addresses in `0..alignOf(T)`, giving `alignOf(T)` consecutive niche bit patterns.
                let align = self.min_guaranteed_align(pointee, &mut SmallVec::new())?;
                let count = if align.is_power_of_two() && align >= 2 {
                    u128::from(align.min(4096))
                } else {
                    1
                };
                Ok(Some(Niche {
                    path: SmallVec::new(),
                    is_ptr: true,
                    is_memref: false,
                    value_bits: self.rules.pointer_width,
                    storage_bits: self.rules.pointer_width,
                    start: 0,
                    count,
                }))
            }
            Type::MemRef { elem, .. } => {
                // Every valid `memref<?xT>` / `Slice(T)` (including `Slice(T).empty()`, which uses `Ptr(T).dangling()`)
                // has an aligned non-null base pointer, never taking addresses in `0..alignOf(T)`.
                let align = self.min_guaranteed_align(elem, &mut SmallVec::new())?;
                let count = if align.is_power_of_two() && align >= 2 {
                    u128::from(align.min(4096))
                } else {
                    1
                };
                Ok(Some(Niche {
                    path: SmallVec::new(),
                    is_ptr: true,
                    is_memref: true,
                    value_bits: self.rules.pointer_width,
                    storage_bits: self.rules.pointer_width,
                    start: 0,
                    count,
                }))
            }
            Type::Fn { thin: true, .. } => Ok(Some(Niche {
                path: SmallVec::new(),
                is_ptr: true,
                is_memref: false,
                value_bits: self.rules.pointer_width,
                storage_bits: self.rules.pointer_width,
                start: 0,
                count: 1,
            })),
            Type::Fn { thin: false, .. } => Ok(Some(Niche {
                path: smallvec![NicheStep::Field { name: "0".to_owned(), index: 0 }],
                is_ptr: true,
                is_memref: false,
                value_bits: self.rules.pointer_width,
                storage_bits: self.rules.pointer_width,
                start: 0,
                count: 1,
            })),
            Type::Mask { lanes: 1, scalable: false } => Ok(Some(Niche {
                path: SmallVec::new(),
                is_ptr: false,
                is_memref: false,
                value_bits: 1,
                storage_bits: 8,
                start: 2,
                count: 254,
            })),
            Type::Int { bits, lanes: 1, scalable: false, .. } if (1..=128).contains(&bits) => {
                let bits = u32::from(bits);
                let storage_bits = bits.div_ceil(8).next_power_of_two() * 8;
                if bits < storage_bits {
                    let valid = 1u128 << bits;
                    let total = if storage_bits >= 128 { u128::MAX } else { 1u128 << storage_bits };
                    let count = if storage_bits >= 128 {
                        (u128::MAX - valid).saturating_add(1)
                    } else {
                        total - valid
                    };
                    Ok(Some(Niche {
                        path: SmallVec::new(),
                        is_ptr: false,
                        is_memref: false,
                        value_bits: bits,
                        storage_bits,
                        start: valid,
                        count,
                    }))
                } else {
                    Ok(None)
                }
            }
            Type::Within { base, lo: CtValue::Int(lo_v), hi: CtValue::Int(hi_v) } => {
                let bits = match self.s.types.get(base) {
                    Type::Int { bits, lanes: 1, scalable: false, .. } => u32::from(*bits),
                    Type::Index { .. } => self.rules.pointer_width,
                    _ => return Ok(None),
                };
                if bits == 0 || bits > 128 {
                    return Ok(None);
                }
                let storage_bits = bits.div_ceil(8).next_power_of_two() * 8;
                let base_mask = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
                let storage_mask = if storage_bits == 128 { u128::MAX } else { (1u128 << storage_bits) - 1 };
                let lo_u = (lo_v as u128) & base_mask;
                let hi_u = (hi_v as u128) & base_mask;
                let (start, count) = if lo_u <= hi_u {
                    // Valid values in `storage_bits` are contiguous `[lo_u..=hi_u]`.
                    let valid = hi_u - lo_u; // actually valid - 1
                    let count = storage_mask - valid;
                    let start = hi_u.wrapping_add(1) & storage_mask;
                    (start, count)
                } else if bits == storage_bits {
                    // Wrapping range `[lo_u..=mask] U [0..=hi_u]`: invalid values are `(hi_u + 1)..lo_u`.
                    let start = hi_u.wrapping_add(1) & storage_mask;
                    let count = lo_u.saturating_sub(start);
                    (start, count)
                } else {
                    // Wrapping sub-storage range: values `>= (1 << bits)` are always invalid.
                    let start = 1u128 << bits;
                    let count = (storage_mask - start).saturating_add(1);
                    (start, count)
                };
                if count == 0 {
                    return Ok(None);
                }
                Ok(Some(Niche {
                    path: SmallVec::new(),
                    is_ptr: false,
                    is_memref: false,
                    value_bits: bits,
                    storage_bits,
                    start,
                    count,
                }))
            }
            Type::Tuple { elems, .. } => {
                let mut best: Option<Niche> = None;
                self.depth.set(self.depth.get() + 1);
                for (i, &e) in elems.iter().enumerate() {
                    if let Some(mut n) = self.niche_of(e)? {
                        n.path.insert(0, NicheStep::Field { name: i.to_string(), index: i });
                        if best.as_ref().is_none_or(|b| n.count > b.count) {
                            best = Some(n);
                        }
                    }
                }
                self.depth.set(self.depth.get() - 1);
                Ok(best)
            }
            Type::Array { elem, len: CtValue::Int(n) } if (1..=16).contains(&n) => {
                self.depth.set(self.depth.get() + 1);
                let inner = self.niche_of(elem);
                self.depth.set(self.depth.get() - 1);
                Ok(inner?.and_then(|mut n| {
                    // Only borrow an array element-0 niche when no storage widening is needed
                    // (widening `elem` would change every element's layout in the array).
                    if n.is_ptr || n.is_memref || n.value_bits == n.storage_bits {
                        n.path.insert(0, NicheStep::ArrayElem0);
                        Some(n)
                    } else {
                        None
                    }
                }))
            }
            Type::Nominal { entity, args } => {
                if self.comptime_vm && is_ct_handle_entity(self.s, entity) {
                    return Ok(None);
                }
                let kind = self.s.entities.get(entity).kind;
                let header = match self.s.entities.header(entity) {
                    Some(h) => h,
                    None if self.eager => {
                        let key = self.stages.key(UnitId::Entity(entity), EntityStage::Header);
                        return Err(if self.stages.failed(key) {
                            SizeStop::Unsized(Unsized::Error, None)
                        } else {
                            SizeStop::Wait(key)
                        });
                    }
                    None => return Ok(None),
                };
                let c = &self.s.common;
                let sub = |t: TypeId| crate::types::subst::subst(self.s, t, entity, &args);
                match (kind, header) {
                    (EntityKind::Struct, Header::Record(h)) => {
                        if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                        {
                            return Ok(None);
                        }
                        let resolved_fields = match self.s.resolve_record_fields_cached(self.stages, entity, &args, h) {
                            Ok(f) => f,
                            Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                            Err(_) => return Ok(None),
                        };
                        let rfields: SmallVec<[_; 8]> = resolved_fields.iter().filter(|f| !f.compile_time).collect();
                        if h.repr.contains(&c.transparent) {
                            for f in &rfields {
                                let fty = sub(f.ty);
                                let fir = self.ir(fty)?;
                                if let Some(fl) = layout_for(self.rules, self.ctx, fir)
                                    && fl.size == 0
                                    && fl.align == 1
                                {
                                    continue;
                                }
                                self.depth.set(self.depth.get() + 1);
                                let res = self.niche_of(fty);
                                self.depth.set(self.depth.get() - 1);
                                return res;
                            }
                            return Ok(None);
                        }
                        if h.repr.contains(&c.packed) {
                            // Single-field `@repr(packed)` struct with a sub-storage integer field (e.g. `TypeRef { index: u31 }`):
                            // its spare upper bits are directly usable as a scalar niche without bit-shifting.
                            if let [only] = rfields.as_slice() {
                                let fty = sub(only.ty);
                                self.depth.set(self.depth.get() + 1);
                                let inner = self.niche_of(fty);
                                self.depth.set(self.depth.get() - 1);
                                if let Some(n) = inner?
                                    && !n.is_ptr
                                    && n.path.is_empty()
                                    && n.value_bits < n.storage_bits
                                {
                                    return Ok(Some(n));
                                }
                            }
                            return Ok(None);
                        }
                        let ids = self.s.stores.identifiers();
                        let mut best: Option<Niche> = None;
                        self.depth.set(self.depth.get() + 1);
                        for (i, f) in rfields.iter().enumerate() {
                            let fty = sub(f.ty);
                            if let Some(mut n) = self.niche_of(fty)? {
                                n.path.insert(0, NicheStep::Field { name: ids.get(f.name).to_owned(), index: i });
                                if best.as_ref().is_none_or(|b| n.count > b.count) {
                                    best = Some(n);
                                }
                            }
                        }
                        self.depth.set(self.depth.get() - 1);
                        Ok(best)
                    }
                    (EntityKind::Enum, Header::Enum(h)) => {
                        if h.repr.contains(&c.open) || (!h.params.is_empty() && args.is_empty()) {
                            return Ok(None);
                        }
                        self.depth.set(self.depth.get() + 1);
                        let el = self.enum_layout(entity, &args);
                        self.depth.set(self.depth.get() - 1);
                        let el = el?;
                        match el {
                            EnumLayout::Empty { .. } => Ok(None),
                            EnumLayout::TaggedFlat { tag_ir, tag_bits, .. } => {
                                let used = enum_tag_values_unsigned(h, tag_bits);
                                let storage_bits = tag_bits.div_ceil(8).next_power_of_two() * 8;
                                if tag_bits != storage_bits {
                                    return Ok(None);
                                }
                                Ok(largest_unused_gap(&used, storage_bits).map(|(start, count)| Niche {
                                    path: smallvec![NicheStep::FlatTag { tag_ir }],
                                    is_ptr: false,
                                    is_memref: false,
                                    value_bits: tag_bits,
                                    storage_bits,
                                    start,
                                    count,
                                }))
                            }
                            EnumLayout::SingleVariant { payload_tys, .. } => {
                                let pty = match payload_tys.as_slice() {
                                    [one] => *one,
                                    many => self.s.types.intern(Type::Tuple {
                                        elems: many.iter().copied().collect(),
                                        names: Box::new([]),
                                    }),
                                };
                                self.depth.set(self.depth.get() + 1);
                                let res = self.niche_of(pty);
                                self.depth.set(self.depth.get() - 1);
                                res
                            }
                            EnumLayout::UnitTag { tag_bits, .. } => {
                                let used = enum_tag_values_unsigned(h, tag_bits);
                                let storage_bits = tag_bits.div_ceil(8).next_power_of_two() * 8;
                                Ok(largest_unused_gap(&used, storage_bits).map(|(start, count)| Niche {
                                    path: SmallVec::new(),
                                    is_ptr: false,
                                    is_memref: false,
                                    value_bits: tag_bits,
                                    storage_bits,
                                    start,
                                    count,
                                }))
                            }
                            EnumLayout::SingleDataTagged { tag_bits, .. }
                            | EnumLayout::Tagged { tag_bits, .. } => {
                                let used = enum_tag_values_unsigned(h, tag_bits);
                                let storage_bits = tag_bits.div_ceil(8).next_power_of_two() * 8;
                                Ok(largest_unused_gap(&used, storage_bits).map(|(start, count)| Niche {
                                    path: smallvec![NicheStep::Field { name: "tag".to_owned(), index: 0 }],
                                    is_ptr: false,
                                    is_memref: false,
                                    value_bits: tag_bits,
                                    storage_bits,
                                    start,
                                    count,
                                }))
                            }
                            EnumLayout::Niche { niche, unit_niches, .. } => {
                                let used_k = unit_niches.len() as u128;
                                if niche.count <= used_k {
                                    return Ok(None);
                                }
                                let mask = if niche.storage_bits >= 128 {
                                    u128::MAX
                                } else {
                                    (1u128 << niche.storage_bits) - 1
                                };
                                let new_start = niche.start.wrapping_add(used_k) & mask;
                                // Inner niched enum's IR leaf is already widened to `storage_bits`.
                                Ok(Some(Niche {
                                    path: niche.path,
                                    is_ptr: niche.is_ptr,
                                    is_memref: niche.is_memref,
                                    value_bits: niche.storage_bits,
                                    storage_bits: niche.storage_bits,
                                    start: new_start,
                                    count: niche.count - used_k,
                                }))
                            }
                        }
                    }
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    /// Rebuilds an aggregate IR type replacing the leaf at `path` with `replacement` (preserving struct layouts and field names).
    fn replace_niche_leaf(&self, ir: IrType, path: &[NicheStep], replacement: IrType) -> Option<IrType> {
        let Some((first, rest)) = path.split_first() else {
            return Some(replacement);
        };
        match first {
            NicheStep::Field { index, .. } => {
                let Ir::Struct { fields, layout } = self.ctx.get_type(ir)?.clone() else {
                    return None;
                };
                let mut new_fields = fields;
                let child = new_fields.get(*index)?.ty;
                new_fields[*index].ty = self.replace_niche_leaf(child, rest, replacement)?;
                Some(self.ctx.intern_type(Ir::Struct { fields: new_fields, layout }))
            }
            NicheStep::ArrayElem0 => {
                let Ir::Array { elem, .. } = self.ctx.get_type(ir)?.clone() else {
                    return None;
                };
                let new_elem = self.replace_niche_leaf(elem, rest, replacement)?;
                (new_elem == elem).then_some(ir)
            }
            NicheStep::FlatTag { tag_ir } => {
                let new_tag = self.replace_niche_leaf(*tag_ir, rest, replacement)?;
                (new_tag == *tag_ir).then_some(ir)
            }
        }
    }

    /// Orders a variant's payload fields after a `tag` of `tag_size` bytes at offset 0 so small fields fill alignment
    /// padding right after `tag`, minimizing total variant size.
    fn greedy_pack_after_tag(&self, tag_size: u64, pirs: &[IrType]) -> Option<SmallVec<[usize; 4]>> {
        let layouts: SmallVec<[(usize, u64, u64); 4]> = pirs
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                let l = layout_for(self.rules, self.ctx, ty)?;
                Some((i, l.size, l.align))
            })
            .collect::<Option<_>>()?;
        let mut remaining = layouts;
        let mut order = SmallVec::<[usize; 4]>::with_capacity(pirs.len());
        let mut cursor = tag_size;
        while !remaining.is_empty() {
            let max_align = remaining.iter().map(|&(_, _, a)| a).max().unwrap_or(1);
            let next_max = cursor.div_ceil(max_align) * max_align;
            let gap = next_max - cursor;
            // If `cursor` has alignment padding before `next_max`, greedily fill it with the best-fitting smaller field.
            let pick = if gap > 0 {
                remaining
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(_, sz, al))| {
                        let start = cursor.div_ceil(al) * al;
                        start + sz <= next_max
                    })
                    .max_by_key(|&(_, &(_, sz, al))| (al, sz))
                    .map(|(idx, _)| idx)
            } else {
                None
            };
            let chosen_idx = pick.unwrap_or_else(|| {
                remaining
                    .iter()
                    .enumerate()
                    .max_by(|&(ia, &(_, sza, ala)), &(ib, &(_, szb, alb))| {
                        ala.cmp(&alb).then(sza.cmp(&szb)).then(ib.cmp(&ia))
                    })
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            });
            let (orig_i, sz, al) = remaining.remove(chosen_idx);
            cursor = cursor.div_ceil(al) * al + sz;
            order.push(orig_i);
        }
        Some(order)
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
                    if h.repr.contains(&c.transparent) || self.s.entities.get(entity).kind == EntityKind::Union {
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

    /// Computes LLVM scalar metadata (`range`, `nonnull`, `noundef`) for a by-value parameter or return of frontend type `ty`
    /// lowered to DIL type `ir_ty`.
    ///
    /// Never sets `noundef` on aggregate structs/arrays or `TaggedFlat` enums that may carry `ub.poison` dead payload bytes.
    pub fn scalar_hints(&self, ty: TypeId, ir_ty: IrType) -> ScalarHints {
        let ir_kind = self.ctx.get_type(ir_ty).cloned();
        let ir_bits = match ir_kind {
            Some(Ir::Integer(b)) => b,
            Some(Ir::Index) => self.rules.pointer_width,
            _ => 0,
        };
        let niche_range = |n: &Niche| -> Option<(u128, u128, u32)> {
            if !n.path.is_empty() || n.is_ptr || n.count == 0 || n.storage_bits != ir_bits || !(1..=64).contains(&ir_bits) {
                return None;
            }
            let mask = if ir_bits == 64 { u64::MAX as u128 } else { (1u128 << ir_bits) - 1 };
            let lo = n.start.wrapping_add(n.count) & mask;
            let hi = n.start.wrapping_sub(1) & mask;
            Some((lo, hi, ir_bits))
        };
        match self.s.types.get(ty).clone() {
            Type::Within { .. } => {
                let range = crate::types::ty::within_range(self.s, ty)
                    .and_then(|(_, r, _)| (!r.is_full() && r.bits == ir_bits && (1..=64).contains(&r.bits)).then_some((r.lo, r.hi, r.bits)));
                ScalarHints { range, nonnull: false, noundef: ir_bits > 0 }
            }
            Type::Ptr { .. } => {
                let is_ptr = matches!(ir_kind, Some(Ir::Ptr));
                ScalarHints { range: None, nonnull: is_ptr, noundef: is_ptr }
            }
            Type::Int { lanes: 1, scalable: false, .. }
            | Type::Index { .. }
            | Type::Mask { lanes: 1, scalable: false } => {
                ScalarHints { range: None, nonnull: false, noundef: ir_bits > 0 }
            }
            Type::Float { lanes: 1, scalable: false, .. } => {
                ScalarHints { range: None, nonnull: false, noundef: matches!(ir_kind, Some(Ir::Float(_))) }
            }
            Type::Nominal { entity, args } => {
                if self.comptime_vm && is_ct_handle_entity(self.s, entity) {
                    return ScalarHints::default();
                }
                let kind = self.s.entities.get(entity).kind;
                let Some(header) = self.s.entities.header(entity) else {
                    return ScalarHints::default();
                };
                match (kind, header) {
                    (EntityKind::Enum, Header::Enum(_)) => {
                        let Ok(el) = self.enum_layout(entity, &args) else {
                            return ScalarHints::default();
                        };
                        match el {
                            EnumLayout::UnitTag { .. } => {
                                let range = self.niche_of(ty).ok().flatten().and_then(|n| niche_range(&n));
                                ScalarHints { range, nonnull: false, noundef: ir_bits > 0 }
                            }
                            EnumLayout::Niche { niche, .. } if niche.path.is_empty() => {
                                if niche.is_ptr {
                                    ScalarHints {
                                        range: None,
                                        nonnull: false,
                                        noundef: matches!(ir_kind, Some(Ir::Ptr)),
                                    }
                                } else {
                                    let range = self.niche_of(ty).ok().flatten().and_then(|n| niche_range(&n));
                                    ScalarHints { range, nonnull: false, noundef: ir_bits > 0 }
                                }
                            }
                            EnumLayout::SingleVariant { payload_tys, .. } if payload_tys.len() == 1 => {
                                self.scalar_hints(payload_tys[0], ir_ty)
                            }
                            _ => ScalarHints::default(),
                        }
                    }
                    (EntityKind::Struct, Header::Record(h)) if h.repr.contains(&self.s.common.transparent) => {
                        let Ok(resolved) = self.s.resolve_record_fields_cached(self.stages, entity, &args, h) else {
                            return ScalarHints::default();
                        };
                        let sub = |t: TypeId| crate::types::subst::subst(self.s, t, entity, &args);
                        for f in resolved.iter().filter(|f| !f.compile_time) {
                            let fty = sub(f.ty);
                            if let Ok(fir) = self.ir(fty)
                                && let Some(fl) = layout_for(self.rules, self.ctx, fir)
                                && !(fl.size == 0 && fl.align == 1)
                            {
                                return self.scalar_hints(fty, ir_ty);
                            }
                        }
                        ScalarHints::default()
                    }
                    _ => ScalarHints::default(),
                }
            }
            _ => ScalarHints::default(),
        }
    }

    /// Returns `true` iff `ty` contains zero uninitialized padding bytes (every byte of `sizeOf(ty)`
    /// belongs to a live, initialized field/element).
    pub fn no_padding(&self, ty: TypeId) -> Result<bool, SizeStop> {
        Ok(self.no_padding_sized(ty)?.is_some())
    }

    /// Returns `Ok(Some(size))` if `ty` has zero padding bytes, `Ok(None)` if it has padding.
    /// Returning the already-computed byte size eliminates `O(2^D)` repeated `type_layout` calls.
    fn no_padding_sized(&self, ty: TypeId) -> Result<Option<u64>, SizeStop> {
        if self.depth.get() > 256 {
            return Ok(None);
        }
        self.depth.set(self.depth.get() + 1);
        let out = self.no_padding_inner(ty);
        self.depth.set(self.depth.get() - 1);
        out
    }

    fn no_padding_inner(&self, ty: TypeId) -> Result<Option<u64>, SizeStop> {
        let total = self.type_layout(ty)?.size;
        let ok = match self.s.types.get(ty) {
            Type::Int { bits, lanes, scalable: false, .. } => {
                let total_bits = u64::from(*bits).saturating_mul(u64::from(*lanes));
                *bits % 8 == 0 && total_bits == total.saturating_mul(8)
            }
            Type::Index { .. }
            | Type::Float { scalable: false, .. }
            | Type::Ptr { .. }
            | Type::MemRef { .. }
            | Type::Fn { .. }
            | Type::Unit
            | Type::Never => true,
            Type::Mask { lanes: 1, scalable: false } => true,
            Type::Within { base, .. } => self.no_padding_sized(*base)?.is_some(),
            Type::Array { elem, len: CtValue::Int(n) } if *n >= 0 => {
                let n = *n as u64;
                if n == 0 {
                    true
                } else if let Some(elem_sz) = self.no_padding_sized(*elem)? {
                    elem_sz.checked_mul(n) == Some(total)
                } else {
                    false
                }
            }
            Type::Tuple { elems, .. } => {
                let mut sum = 0u64;
                let mut all_ok = true;
                for &e in elems.iter() {
                    let Some(esz) = self.no_padding_sized(e)? else {
                        all_ok = false;
                        break;
                    };
                    sum = sum.saturating_add(esz);
                }
                all_ok && sum == total
            }
            Type::Nominal { entity, args } => {
                let entity = *entity;
                let kind = self.s.entities.get(entity).kind;
                let header = self.header_eager(entity)?;
                let c = &self.s.common;
                let sub = |t: TypeId| {
                    if let Type::Dependent { owner, node } = *self.s.types.get(t)
                        && owner == entity
                        && !args.is_empty()
                        && let Some(Header::Record(rh)) = self.s.entities.header(owner)
                    {
                        let mut env = crate::comptime::fold::Env::new(self.s.entities.get(entity).file);
                        let self_ty = self.s.types.intern(Type::Nominal { entity, args: args.to_vec().into_boxed_slice() });
                        env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                        for (p, a) in rh.params.iter().zip(args.iter()) {
                            if p.ty == self.s.types.type_type() {
                                env.bind(p.name, a.clone());
                            } else {
                                env.bind_typed(p.name, a.clone(), p.ty);
                            }
                        }
                        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                        if let Ok(resolved) = folder.ty(&env, node) {
                            return resolved;
                        }
                    }
                    crate::types::subst::subst(self.s, t, entity, args)
                };
                match (kind, header) {
                    (EntityKind::Struct, Header::Record(h)) => {
                        if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                        {
                            false
                        } else {
                            let resolved = match self.s.resolve_record_fields_cached(self.stages, entity, args, h) {
                                Ok(f) => f,
                                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                                Err(_) => return Ok(None),
                            };
                            let mut sum = 0u64;
                            let mut all_ok = true;
                            for f in resolved.iter().filter(|f| !f.compile_time) {
                                if f.mode != crate::types::header::Mode::Default {
                                    sum = sum.saturating_add(u64::from(self.rules.pointer_width / 8));
                                    continue;
                                }
                                let Some(fsz) = self.no_padding_sized(sub(f.ty))? else {
                                    all_ok = false;
                                    break;
                                };
                                sum = sum.saturating_add(fsz);
                            }
                            all_ok && sum == total
                        }
                    }
                    (EntityKind::Union, Header::Record(h)) => {
                        if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                        {
                            false
                        } else {
                            let resolved = match self.s.resolve_record_fields_cached(self.stages, entity, args, h) {
                                Ok(f) => f,
                                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                                Err(_) => return Ok(None),
                            };
                            let mut any = false;
                            let mut all_ok = true;
                            for f in resolved.iter().filter(|f| !f.compile_time) {
                                any = true;
                                if self.no_padding_sized(sub(f.ty))? != Some(total) {
                                    all_ok = false;
                                    break;
                                }
                            }
                            any && all_ok
                        }
                    }
                    (EntityKind::Enum, Header::Enum(_)) => match self.enum_layout(entity, args)? {
                        EnumLayout::Empty { .. } => true,
                        EnumLayout::UnitTag { tag_bits, .. } => {
                            tag_bits % 8 == 0 && u64::from(tag_bits) == total.saturating_mul(8)
                        }
                        EnumLayout::SingleVariant { payload_tys, .. } => {
                            let mut sum = 0u64;
                            let mut all_ok = true;
                            for &p in &payload_tys {
                                let Some(psz) = self.no_padding_sized(p)? else {
                                    all_ok = false;
                                    break;
                                };
                                sum = sum.saturating_add(psz);
                            }
                            all_ok && sum == total
                        }
                        _ => false,
                    },
                    _ => false,
                }
            }
            _ => false,
        };
        Ok(ok.then_some(total))
    }

    /// Returns `true` iff every arbitrary byte sequence of length `sizeOf(ty)` represents a valid
    /// value of `ty` (no invalid niches/discriminants, no pointers, no padding, not pinned).
    pub fn all_bits_valid(&self, ty: TypeId) -> Result<bool, SizeStop> {
        Ok(self.all_bits_valid_sized(ty)?.is_some())
    }

    /// Returns `Ok(Some(size))` if every bit pattern is valid for `ty`, `Ok(None)` otherwise.
    /// Returning the already-computed byte size eliminates `O(2^D)` repeated `type_layout` calls.
    fn all_bits_valid_sized(&self, ty: TypeId) -> Result<Option<u64>, SizeStop> {
        if self.depth.get() > 256 {
            return Ok(None);
        }
        self.depth.set(self.depth.get() + 1);
        let out = self.all_bits_valid_inner(ty);
        self.depth.set(self.depth.get() - 1);
        out
    }

    fn all_bits_valid_inner(&self, ty: TypeId) -> Result<Option<u64>, SizeStop> {
        let total = self.type_layout(ty)?.size;
        let ok = match self.s.types.get(ty) {
            Type::Int { bits, lanes, scalable: false, .. } => {
                let total_bits = u64::from(*bits).saturating_mul(u64::from(*lanes));
                *bits % 8 == 0 && total_bits == total.saturating_mul(8)
            }
            Type::Index { .. } | Type::Float { scalable: false, .. } | Type::Unit => true,
            Type::Mask { .. }
            | Type::Within { .. }
            | Type::Ptr { .. }
            | Type::MemRef { .. }
            | Type::Fn { .. }
            | Type::Never => false,
            Type::Array { elem, len: CtValue::Int(n) } if *n >= 0 => {
                let n = *n as u64;
                if n == 0 {
                    true
                } else if let Some(elem_sz) = self.all_bits_valid_sized(*elem)? {
                    elem_sz.checked_mul(n) == Some(total)
                } else {
                    false
                }
            }
            Type::Tuple { elems, .. } => {
                let mut sum = 0u64;
                let mut all_ok = true;
                for &e in elems.iter() {
                    let Some(esz) = self.all_bits_valid_sized(e)? else {
                        all_ok = false;
                        break;
                    };
                    sum = sum.saturating_add(esz);
                }
                all_ok && sum == total
            }
            Type::Nominal { entity, args } => {
                let entity = *entity;
                if crate::types::header::is_pinned(self.s, ty) {
                    return Ok(None);
                }
                let kind = self.s.entities.get(entity).kind;
                let header = self.header_eager(entity)?;
                let c = &self.s.common;
                let sub = |t: TypeId| {
                    if let Type::Dependent { owner, node } = *self.s.types.get(t)
                        && owner == entity
                        && !args.is_empty()
                        && let Some(Header::Record(rh)) = self.s.entities.header(owner)
                    {
                        let mut env = crate::comptime::fold::Env::new(self.s.entities.get(entity).file);
                        let self_ty = self.s.types.intern(Type::Nominal { entity, args: args.to_vec().into_boxed_slice() });
                        env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                        for (p, a) in rh.params.iter().zip(args.iter()) {
                            if p.ty == self.s.types.type_type() {
                                env.bind(p.name, a.clone());
                            } else {
                                env.bind_typed(p.name, a.clone(), p.ty);
                            }
                        }
                        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                        if let Ok(resolved) = folder.ty(&env, node) {
                            return resolved;
                        }
                    }
                    crate::types::subst::subst(self.s, t, entity, args)
                };
                match (kind, header) {
                    (EntityKind::Struct, Header::Record(h)) => {
                        if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                        {
                            false
                        } else {
                            let resolved = match self.s.resolve_record_fields_cached(self.stages, entity, args, h) {
                                Ok(f) => f,
                                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                                Err(_) => return Ok(None),
                            };
                            let mut sum = 0u64;
                            let mut all_ok = true;
                            for f in resolved.iter().filter(|f| !f.compile_time) {
                                if f.mode != crate::types::header::Mode::Default {
                                    all_ok = false;
                                    break;
                                }
                                let Some(fsz) = self.all_bits_valid_sized(sub(f.ty))? else {
                                    all_ok = false;
                                    break;
                                };
                                sum = sum.saturating_add(fsz);
                            }
                            all_ok && sum == total
                        }
                    }
                    (EntityKind::Union, Header::Record(h)) => {
                        if Some(entity) == self.s.well_known.uninit {
                            true
                        } else if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                        {
                            false
                        } else {
                            let resolved = match self.s.resolve_record_fields_cached(self.stages, entity, args, h) {
                                Ok(f) => f,
                                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                                Err(_) => return Ok(None),
                            };
                            let mut any = false;
                            let mut all_ok = true;
                            for f in resolved.iter().filter(|f| !f.compile_time) {
                                any = true;
                                if f.mode != crate::types::header::Mode::Default
                                    || self.all_bits_valid_sized(sub(f.ty))? != Some(total)
                                {
                                    all_ok = false;
                                    break;
                                }
                            }
                            any && all_ok
                        }
                    }
                    (EntityKind::Enum, Header::Enum(h)) => match self.enum_layout(entity, args)? {
                        EnumLayout::Empty { .. } => true,
                        EnumLayout::UnitTag { tag_bits, .. } => {
                            if tag_bits % 8 != 0 || u64::from(tag_bits) != total.saturating_mul(8) {
                                false
                            } else if h.repr.contains(&c.open) {
                                true
                            } else {
                                let full = if tag_bits >= 128 { u128::MAX } else { 1u128 << tag_bits };
                                let mut vals = enum_tag_values_unsigned(h, tag_bits);
                                vals.sort_unstable();
                                vals.dedup();
                                (vals.len() as u128) == full
                            }
                        }
                        EnumLayout::SingleVariant { payload_tys, .. } => {
                            let mut sum = 0u64;
                            let mut all_ok = true;
                            for &p in &payload_tys {
                                let Some(psz) = self.all_bits_valid_sized(p)? else {
                                    all_ok = false;
                                    break;
                                };
                                sum = sum.saturating_add(psz);
                            }
                            all_ok && sum == total
                        }
                        _ => false,
                    },
                    _ => false,
                }
            }
            _ => false,
        };
        Ok(ok.then_some(total))
    }

    /// Returns `true` iff the all-zero byte pattern (`0u8` repeated `sizeOf(ty)` times) is a valid
    /// value of `ty`.
    pub fn zero_valid(&self, ty: TypeId) -> Result<bool, SizeStop> {
        if self.depth.get() > 256 {
            return Ok(false);
        }
        self.depth.set(self.depth.get() + 1);
        let out = self.zero_valid_inner(ty);
        self.depth.set(self.depth.get() - 1);
        out
    }

    fn zero_valid_inner(&self, ty: TypeId) -> Result<bool, SizeStop> {
        match self.s.types.get(ty) {
            Type::Int { scalable: false, .. }
            | Type::Index { .. }
            | Type::Float { scalable: false, .. }
            | Type::Mask { scalable: false, .. }
            | Type::Unit => Ok(true),
            Type::Within { base, lo: CtValue::Int(lo), hi: CtValue::Int(hi) } => {
                Ok(*lo <= 0 && 0 <= *hi && self.zero_valid(*base)?)
            }
            Type::Ptr { .. } | Type::MemRef { .. } | Type::Fn { .. } | Type::Never => Ok(false),
            Type::Array { elem, len: CtValue::Int(n) } if *n >= 0 => {
                Ok(*n == 0 || self.zero_valid(*elem)?)
            }
            Type::Tuple { elems, .. } => {
                for &e in elems.iter() {
                    if !self.zero_valid(e)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Type::Nominal { entity, args } => {
                let entity = *entity;
                if crate::types::header::is_pinned(self.s, ty) {
                    return Ok(false);
                }
                let kind = self.s.entities.get(entity).kind;
                let header = self.header_eager(entity)?;
                let c = &self.s.common;
                let sub = |t: TypeId| {
                    if let Type::Dependent { owner, node } = *self.s.types.get(t)
                        && owner == entity
                        && !args.is_empty()
                        && let Some(Header::Record(rh)) = self.s.entities.header(owner)
                    {
                        let mut env = crate::comptime::fold::Env::new(self.s.entities.get(entity).file);
                        let self_ty = self.s.types.intern(Type::Nominal { entity, args: args.to_vec().into_boxed_slice() });
                        env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                        for (p, a) in rh.params.iter().zip(args.iter()) {
                            if p.ty == self.s.types.type_type() {
                                env.bind(p.name, a.clone());
                            } else {
                                env.bind_typed(p.name, a.clone(), p.ty);
                            }
                        }
                        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                        if let Ok(resolved) = folder.ty(&env, node) {
                            return resolved;
                        }
                    }
                    crate::types::subst::subst(self.s, t, entity, args)
                };
                match (kind, header) {
                    (EntityKind::Struct, Header::Record(h)) => {
                        if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                        {
                            return Ok(false);
                        }
                        let resolved = match self.s.resolve_record_fields_cached(self.stages, entity, args, h) {
                            Ok(f) => f,
                            Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                            Err(_) => return Ok(false),
                        };
                        for f in resolved.iter().filter(|f| !f.compile_time) {
                            if f.mode != crate::types::header::Mode::Default {
                                return Ok(false);
                            }
                            if !self.zero_valid(sub(f.ty))? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    (EntityKind::Union, Header::Record(h)) => {
                        if Some(entity) == self.s.well_known.uninit {
                            return Ok(true);
                        }
                        if (!h.params.is_empty() && args.is_empty())
                            || h.variant == Some(c.comptime)
                            || h.variant == Some(c.opaque)
                        {
                            return Ok(false);
                        }
                        let resolved = match self.s.resolve_record_fields_cached(self.stages, entity, args, h) {
                            Ok(f) => f,
                            Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                            Err(_) => return Ok(false),
                        };
                        for f in resolved.iter().filter(|f| !f.compile_time) {
                            if f.mode == crate::types::header::Mode::Default && self.zero_valid(sub(f.ty))? {
                                return Ok(true);
                            }
                        }
                        Ok(false)
                    }
                    (EntityKind::Enum, Header::Enum(h)) => match self.enum_layout(entity, args)? {
                        EnumLayout::Empty { .. } => Ok(true),
                        EnumLayout::SingleVariant { payload_tys, .. } => {
                            for &p in &payload_tys {
                                if !self.zero_valid(p)? {
                                    return Ok(false);
                                }
                            }
                            Ok(true)
                        }
                        EnumLayout::UnitTag { tag_bits, .. } => {
                            if h.repr.contains(&c.open) {
                                return Ok(true);
                            }
                            Ok(enum_tag_values_unsigned(h, tag_bits).contains(&0))
                        }
                        EnumLayout::Niche { unit_niches, payload_tys, .. } => {
                            if unit_niches.iter().any(|&(_, pat)| pat == 0) {
                                return Ok(true);
                            }
                            for &p in &payload_tys {
                                if !self.zero_valid(p)? {
                                    return Ok(false);
                                }
                            }
                            Ok(true)
                        }
                        EnumLayout::SingleDataTagged { tag_bits, data_variant, payload_tys, .. } => {
                            let tags = enum_tag_values_unsigned(h, tag_bits);
                            for (vi, &tv) in tags.iter().enumerate() {
                                if tv == 0 {
                                    if vi as u32 == data_variant {
                                        for &p in &payload_tys {
                                            if !self.zero_valid(p)? {
                                                return Ok(false);
                                            }
                                        }
                                    }
                                    return Ok(true);
                                }
                            }
                            Ok(false)
                        }
                        EnumLayout::Tagged { tag_bits, .. } | EnumLayout::TaggedFlat { tag_bits, .. } => {
                            let tags = enum_tag_values_unsigned(h, tag_bits);
                            for (vi, &tv) in tags.iter().enumerate() {
                                if tv == 0 {
                                    for &p in &h.variants[vi].payload {
                                        if !self.zero_valid(sub(p))? {
                                            return Ok(false);
                                        }
                                    }
                                    return Ok(true);
                                }
                            }
                            Ok(false)
                        }
                    },
                    _ => Ok(false),
                }
            }
            _ => Ok(false),
        }
    }

    /// Returns `true` iff `ty` (or any owned field/element/variant payload transitively) has a
    /// `@drop` destructor. Delegates to the lock-free cached free function [`needs_drop_of_ty`].
    #[inline]
    pub fn needs_drop(&self, ty: TypeId) -> Result<bool, SizeStop> {
        needs_drop_of_ty(self.s, self.stages, ty)
    }

    /// Returns all `@drop(.explicit, msg?)` consuming methods declared directly on nominal type `entity`
    /// (in `entity`'s defining file). Empty if `entity` has no direct `@drop(.explicit)` methods.
    #[inline]
    pub fn entity_explicit_droppers(&self, entity: EntityId) -> Result<SmallVec<[ExplicitDropper; 2]>, SizeStop> {
        entity_explicit_droppers_of(self.s, self.stages, entity)
    }

    /// Returns `true` if nominal type `entity` has an automatic `@drop` destructor in its defining file.
    #[inline]
    pub fn entity_has_auto_drop(&self, entity: EntityId) -> Result<bool, SizeStop> {
        entity_has_drop_of(self.s, self.stages, entity)
    }

    /// Returns the direct `@drop(.explicit)` methods on `ty` itself (not transitive fields).
    #[inline]
    pub fn direct_explicit_droppers(&self, ty: TypeId) -> Result<SmallVec<[ExplicitDropper; 2]>, SizeStop> {
        direct_explicit_droppers_of_ty(self.s, self.stages, ty)
    }

    /// Returns the owned linear fields of a struct or tuple `ty` (used for field-level linear consumption
    /// and enforcing linear field consumption inside `@drop` / `@drop(.explicit)` methods).
    #[inline]
    pub fn linear_fields_of(&self, ty: TypeId) -> Result<SmallVec<[(LinearFieldKey, TypeId); 4]>, SizeStop> {
        linear_fields_of_ty(self.s, self.stages, ty)
    }

    /// Returns `Some((linear_ty, droppers))` iff `ty` has `@drop(.explicit)` methods
    /// or transitively contains a linear type without an enclosing automatic `@drop` RAII guard.
    #[inline]
    pub fn explicit_drop_info(
        &self,
        ty: TypeId,
    ) -> Result<Option<(TypeId, SmallVec<[ExplicitDropper; 2]>)>, SizeStop> {
        explicit_drop_info_of_ty(self.s, self.stages, ty)
    }
}

/// Fetches `e`'s `Header` without requiring a [`Sizer`] (so pure checking never initializes the DIL/MLIR `Context`).
#[inline]
fn header_for<'a>(s: &'a Session, stages: &Stages, e: EntityId) -> Result<&'a Header, SizeStop> {
    match s.entities.header(e) {
        Some(h) => Ok(h),
        None => {
            let key = stages.key(UnitId::Entity(e), EntityStage::Header);
            Err(if stages.failed(key) {
                SizeStop::Unsized(Unsized::Error, None)
            } else {
                SizeStop::Wait(key)
            })
        }
    }
}

/// Returns `true` iff nominal type `entity` has an automatic `@drop` destructor in its defining file.
/// Reads `Scope::drop_members` (O(1) empty bailout for >95% of files; never touches DIL `Context`).
pub fn entity_has_drop_of(s: &Session, stages: &Stages, entity: EntityId) -> Result<bool, SizeStop> {
    let file = s.entities.get(entity).file;
    let Some(scope) = s.sources.get(file).scope.get() else {
        return Ok(false);
    };
    let drops = scope.drop_members();
    if drops.is_empty() {
        return Ok(false);
    }
    let mut last_ext: Option<EntityId> = None;
    for &(ext, _, _, is_explicit) in drops {
        if is_explicit || last_ext == Some(ext) {
            continue;
        }
        last_ext = Some(ext);
        let Header::Extension { target, .. } = header_for(s, stages, ext)? else {
            continue;
        };
        if matches!(s.types.get(*target), Type::Nominal { entity: te, .. } if *te == entity) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Returns all `@drop(.explicit, msg?)` consuming methods declared directly on nominal type `entity`.
/// Uses `has_any_explicit_drop` + `Scope::drop_members` (O(1) bailout; never touches DIL `Context`).
pub fn entity_explicit_droppers_of(
    s: &Session,
    stages: &Stages,
    entity: EntityId,
) -> Result<SmallVec<[ExplicitDropper; 2]>, SizeStop> {
    let mut out = SmallVec::new();
    if !s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(out);
    }
    let file = s.entities.get(entity).file;
    let Some(scope) = s.sources.get(file).scope.get() else {
        return Ok(out);
    };
    let drops = scope.drop_members();
    if drops.is_empty() {
        return Ok(out);
    }
    for &(ext, member, mname, is_explicit) in drops {
        if !is_explicit {
            continue;
        }
        let Header::Extension { target, .. } = header_for(s, stages, ext)? else {
            continue;
        };
        if matches!(s.types.get(*target), Type::Nominal { entity: te, .. } if *te == entity) {
            let message = match s.entities.header(member) {
                Some(Header::Function(h)) => match &h.drop_attr {
                    crate::types::header::DropAttr::Explicit(msg) => msg.clone(),
                    _ => None,
                },
                _ => {
                    let ent = s.entities.get(member);
                    let tree = s.sources.tree(ent.file);
                    crate::types::header::parse_explicit_drop_attr(s, ent.file, tree.child(ent.node, 0))
                        .flatten()
                }
            };
            out.push(ExplicitDropper { entity: member, name: mname, message });
        }
    }
    Ok(out)
}

/// Returns the direct `@drop(.explicit)` methods on `ty` itself (not transitive fields).
#[inline]
pub fn direct_explicit_droppers_of_ty(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
) -> Result<SmallVec<[ExplicitDropper; 2]>, SizeStop> {
    if !s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(SmallVec::new());
    }
    match s.types.get(ty) {
        Type::Nominal { entity, .. } => entity_explicit_droppers_of(s, stages, *entity),
        _ => Ok(SmallVec::new()),
    }
}

/// Returns `true` iff `ty` (or any owned field/element/variant) has an automatic `@drop` destructor.
/// Lock-free cached per closed `TypeId` in [`TypeTable`]; never touches DIL `Context` or clones `Type`.
pub fn needs_drop_of_ty(s: &Session, stages: &Stages, ty: TypeId) -> Result<bool, SizeStop> {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_NEEDS_DROP) {
        return Ok(v);
    }
    let mut seen = SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = !s.types.has_param(ty);
    let res = needs_drop_inner_free(s, stages, ty, &mut seen, &mut cacheable)?;
    if cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_NEEDS_DROP, res);
    }
    Ok(res)
}

fn needs_drop_inner_free(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
    seen: &mut SmallVec<[EntityId; 8]>,
    cacheable: &mut bool,
) -> Result<bool, SizeStop> {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_NEEDS_DROP) {
        return Ok(v);
    }
    let mut sub_cacheable = !s.types.has_param(ty);
    let res = match s.types.get(ty) {
        // a `some fn` value is its captures: it needs drop when one it holds by value does
        Type::SomeFn { owner, closure, .. } => {
            let caps = s.closure_captures.get(&(*owner, *closure)).map(|c| c.clone()).unwrap_or_default();
            let mut any = false;
            for cap in caps.iter().filter(|c| c.by_val) {
                // (the captures of one closure are not the same for every instance of its owner)
                sub_cacheable = false;
                if needs_drop_inner_free(s, stages, cap.ty, seen, &mut sub_cacheable)? {
                    any = true;
                    break;
                }
            }
            sub_cacheable = false;
            any
        }
        // (a `@contextless fn` is called where there is no context, which a drop takes: it stays a plain view)
        Type::Fn { thin, contextless, .. } => !*thin && !*contextless,
        Type::Int { .. }
        | Type::Index { .. }
        | Type::Float { .. }
        | Type::Within { .. }
        | Type::Mask { .. }
        | Type::Ptr { .. }
        | Type::MemRef { .. }
        | Type::Unit
        | Type::Never
        | Type::Error
        | Type::Type => false,
        Type::Array { elem, len: CtValue::Int(n) } => {
            if *n <= 0 {
                false
            } else {
                needs_drop_inner_free(s, stages, *elem, seen, &mut sub_cacheable)?
            }
        }
        Type::Tuple { elems, .. } => {
            let mut any = false;
            for &e in elems.iter() {
                if needs_drop_inner_free(s, stages, e, seen, &mut sub_cacheable)? {
                    any = true;
                    break;
                }
            }
            any
        }
        Type::Nominal { entity, args } => {
            let entity = *entity;
            if Some(entity) == s.well_known.ptr
                || Some(entity) == s.well_known.slice
                || Some(entity) == s.well_known.default_string
                || Some(entity) == s.well_known.key_path
                || Some(entity) == s.well_known.field_path
                || Some(entity) == s.well_known.case_path
                || Some(entity) == s.well_known.uninit
            {
                false
            } else if Some(entity) == s.well_known.fixed_array {
                match (args.first(), args.get(1)) {
                    (Some(CtValue::Type(elem)), Some(CtValue::Int(n))) if *n > 0 => {
                        needs_drop_inner_free(s, stages, *elem, seen, &mut sub_cacheable)?
                    }
                    (Some(CtValue::Type(elem)), None) => {
                        needs_drop_inner_free(s, stages, *elem, seen, &mut sub_cacheable)?
                    }
                    _ => false,
                }
            } else if seen.contains(&entity) {
                sub_cacheable = false;
                false
            } else if entity_has_drop_of(s, stages, entity)? {
                true
            } else {
                seen.push(entity);
                let kind = s.entities.get(entity).kind;
                let header = match header_for(s, stages, entity) {
                    Ok(h) => h,
                    Err(e) => {
                        seen.pop();
                        return Err(e);
                    }
                };
                let sub = |t: TypeId| crate::types::subst::subst(s, t, entity, args);
                let r = match (kind, header) {
                    (EntityKind::Struct, Header::Record(h)) => {
                        let resolved = match s.resolve_record_fields_cached(stages, entity, args, h) {
                            Ok(f) => f,
                            Err(crate::comptime::fold::Stop::Wait(k)) => {
                                seen.pop();
                                return Err(SizeStop::Wait(k));
                            }
                            Err(_) => {
                                seen.pop();
                                *cacheable = false;
                                return Ok(false);
                            }
                        };
                        let mut any = false;
                        for f in resolved.iter().filter(|f| !f.compile_time) {
                            if f.mode != crate::types::header::Mode::Default {
                                continue;
                            }
                            if needs_drop_inner_free(s, stages, sub(f.ty), seen, &mut sub_cacheable)? {
                                any = true;
                                break;
                            }
                        }
                        any
                    }
                    (EntityKind::Enum, Header::Enum(h)) => {
                        let mut any = false;
                        'variants: for v in &h.variants {
                            for &p in &v.payload {
                                if needs_drop_inner_free(s, stages, sub(p), seen, &mut sub_cacheable)? {
                                    any = true;
                                    break 'variants;
                                }
                            }
                        }
                        any
                    }
                    _ => false,
                };
                seen.pop();
                r
            }
        }
        _ => false,
    };
    if sub_cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_NEEDS_DROP, res);
    } else {
        *cacheable = false;
    }
    Ok(res)
}

/// Returns the owned linear fields of a struct or tuple `ty`. Never touches DIL `Context`.
pub fn linear_fields_of_ty(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
) -> Result<SmallVec<[(LinearFieldKey, TypeId); 4]>, SizeStop> {
    let mut out = SmallVec::new();
    if !s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(out);
    }
    if s.types.cached_prop(ty, crate::types::ty::PROP_HAS_EXPLICIT_DROP) == Some(false) {
        return Ok(out);
    }
    match s.types.get(ty) {
        Type::Tuple { elems, .. } => {
            for (i, &e) in elems.iter().enumerate() {
                if explicit_drop_info_of_ty(s, stages, e)?.is_some() {
                    out.push((LinearFieldKey::Tuple(i as u32), e));
                }
            }
        }
        Type::Nominal { entity, args } => {
            let entity = *entity;
            let kind = s.entities.get(entity).kind;
            if kind == EntityKind::Struct
                && let Header::Record(h) = header_for(s, stages, entity)?
            {
                let resolved = match s.resolve_record_fields_cached(stages, entity, args, h) {
                    Ok(f) => f,
                    Err(crate::comptime::fold::Stop::Wait(k)) => return Err(SizeStop::Wait(k)),
                    Err(_) => return Ok(out),
                };
                let sub = |t: TypeId| crate::types::subst::subst(s, t, entity, args);
                for f in resolved.iter().filter(|f| !f.compile_time) {
                    if f.mode != crate::types::header::Mode::Default {
                        continue;
                    }
                    let fty = sub(f.ty);
                    if explicit_drop_info_of_ty(s, stages, fty)?.is_some() {
                        out.push((LinearFieldKey::Named(f.name), fty));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(out)
}

/// Fast O(1) boolean query: true iff `ty` has `@drop(.explicit)` (directly or transitively).
/// Uses `has_any_explicit_drop` + lock-free `TypeTable` cache; never touches DIL `Context`.
#[inline]
pub fn has_explicit_drop_ty(s: &Session, stages: &Stages, ty: TypeId) -> Result<bool, SizeStop> {
    if !s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(false);
    }
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_HAS_EXPLICIT_DROP) {
        return Ok(v);
    }
    Ok(explicit_drop_info_of_ty(s, stages, ty)?.is_some())
}

/// Returns `Some((linear_ty, droppers))` iff `ty` has `@drop(.explicit)` methods
/// or transitively contains a linear type without an enclosing automatic `@drop` RAII guard.
/// Uses `has_any_explicit_drop` + lock-free `TypeTable` negative cache; never touches DIL `Context`.
pub fn explicit_drop_info_of_ty(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
) -> Result<Option<(TypeId, SmallVec<[ExplicitDropper; 2]>)>, SizeStop> {
    if !s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(None);
    }
    if s.types.cached_prop(ty, crate::types::ty::PROP_HAS_EXPLICIT_DROP) == Some(false) {
        return Ok(None);
    }
    let mut seen = SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = !s.types.has_param(ty);
    let res = explicit_drop_info_inner_free(s, stages, ty, &mut seen, &mut cacheable)?;
    if cacheable {
        s.types
            .set_prop(ty, crate::types::ty::PROP_HAS_EXPLICIT_DROP, res.is_some());
    }
    Ok(res)
}

fn explicit_drop_info_inner_free(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
    seen: &mut SmallVec<[EntityId; 8]>,
    cacheable: &mut bool,
) -> Result<Option<(TypeId, SmallVec<[ExplicitDropper; 2]>)>, SizeStop> {
    if s.types.cached_prop(ty, crate::types::ty::PROP_HAS_EXPLICIT_DROP) == Some(false) {
        return Ok(None);
    }
    let mut sub_cacheable = !s.types.has_param(ty);
    let res = match s.types.get(ty) {
        Type::Int { .. }
        | Type::Index { .. }
        | Type::Float { .. }
        | Type::Within { .. }
        | Type::Mask { .. }
        | Type::Ptr { .. }
        | Type::MemRef { .. }
        | Type::Fn { .. }
        | Type::Unit
        | Type::Never
        | Type::Error
        | Type::Type => None,
        Type::Array { elem, len: CtValue::Int(n) } => {
            if *n <= 0 {
                None
            } else {
                explicit_drop_info_inner_free(s, stages, *elem, seen, &mut sub_cacheable)?
            }
        }
        Type::Tuple { elems, .. } => {
            let mut found = None;
            for &e in elems.iter() {
                if let Some(info) = explicit_drop_info_inner_free(s, stages, e, seen, &mut sub_cacheable)? {
                    found = Some(info);
                    break;
                }
            }
            found
        }
        Type::Nominal { entity, args } => {
            let entity = *entity;
            if Some(entity) == s.well_known.ptr
                || Some(entity) == s.well_known.slice
                || Some(entity) == s.well_known.default_string
                || Some(entity) == s.well_known.key_path
                || Some(entity) == s.well_known.field_path
                || Some(entity) == s.well_known.case_path
                || Some(entity) == s.well_known.uninit
            {
                None
            } else if Some(entity) == s.well_known.fixed_array {
                match (args.first(), args.get(1)) {
                    (Some(CtValue::Type(elem)), Some(CtValue::Int(n))) if *n > 0 => {
                        explicit_drop_info_inner_free(s, stages, *elem, seen, &mut sub_cacheable)?
                    }
                    (Some(CtValue::Type(elem)), None) => {
                        explicit_drop_info_inner_free(s, stages, *elem, seen, &mut sub_cacheable)?
                    }
                    _ => None,
                }
            } else if seen.contains(&entity) {
                sub_cacheable = false;
                None
            } else {
                let droppers = entity_explicit_droppers_of(s, stages, entity)?;
                if !droppers.is_empty() {
                    Some((ty, droppers))
                } else if entity_has_drop_of(s, stages, entity)? {
                    // A wrapper with an automatic `@drop` RAII destructor handles cleanup of its inner linear fields.
                    None
                } else {
                    seen.push(entity);
                    let kind = s.entities.get(entity).kind;
                    let header = match header_for(s, stages, entity) {
                        Ok(h) => h,
                        Err(e) => {
                            seen.pop();
                            return Err(e);
                        }
                    };
                    let sub = |t: TypeId| crate::types::subst::subst(s, t, entity, args);
                    let found = match (kind, header) {
                        (EntityKind::Struct, Header::Record(h)) => {
                            let resolved = match s.resolve_record_fields_cached(stages, entity, args, h) {
                                Ok(f) => f,
                                Err(crate::comptime::fold::Stop::Wait(k)) => {
                                    seen.pop();
                                    return Err(SizeStop::Wait(k));
                                }
                                Err(_) => {
                                    seen.pop();
                                    *cacheable = false;
                                    return Ok(None);
                                }
                            };
                            let mut fnd = None;
                            for f in resolved.iter().filter(|f| !f.compile_time) {
                                if f.mode != crate::types::header::Mode::Default {
                                    continue;
                                }
                                if let Some(info) =
                                    explicit_drop_info_inner_free(s, stages, sub(f.ty), seen, &mut sub_cacheable)?
                                {
                                    fnd = Some(info);
                                    break;
                                }
                            }
                            fnd
                        }
                        (EntityKind::Enum, Header::Enum(h)) => {
                            let mut fnd = None;
                            'variants: for v in &h.variants {
                                for &p in &v.payload {
                                    if let Some(info) =
                                        explicit_drop_info_inner_free(s, stages, sub(p), seen, &mut sub_cacheable)?
                                    {
                                        fnd = Some(info);
                                        break 'variants;
                                    }
                                }
                            }
                            fnd
                        }
                        _ => None,
                    };
                    seen.pop();
                    found
                }
            }
        }
        _ => None,
    };
    if sub_cacheable {
        s.types
            .set_prop(ty, crate::types::ty::PROP_HAS_EXPLICIT_DROP, res.is_some());
    } else {
        *cacheable = false;
    }
    Ok(res)
}

impl<'a> Sizer<'a> {

    fn header_eager(&self, e: EntityId) -> Result<&'a Header, SizeStop> {
        match self.s.entities.header(e) {
            Some(h) => Ok(h),
            None => {
                let key = self.stages.key(UnitId::Entity(e), EntityStage::Header);
                Err(if self.stages.failed(key) {
                    SizeStop::Unsized(Unsized::Error, None)
                } else {
                    SizeStop::Wait(key)
                })
            }
        }
    }
}

/// LLVM scalar parameter/return metadata derived from a frontend type's layout and niches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScalarHints {
    /// Tightest cyclic unsigned bit-pattern range `(lo, hi, bits)` when strictly narrower than `2^bits`.
    pub range: Option<(u128, u128, u32)>,
    /// True when the scalar value is a non-null pointer (`Ptr(T)` or transparent/single-variant wrapper).
    pub nonnull: bool,
    /// True when every bit of the scalar value is always defined (never `ub.poison` padding/dead payload).
    pub noundef: bool,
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

/// Collects all unsigned tag values of `h`'s variants masked to `bits` bits.
fn enum_tag_values_unsigned(h: &crate::types::header::EnumHeader, bits: u32) -> SmallVec<[u128; 8]> {
    let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let mut used = SmallVec::<[u128; 8]>::with_capacity(h.variants.len());
    for v in &h.variants {
        used.push((v.tag as u128) & mask);
    }
    used
}

/// Finds the largest contiguous (wrapping mod `2^bits`) unused range in `0..(1 << bits)` not in `used`.
fn largest_unused_gap(used: &[u128], bits: u32) -> Option<(u128, u128)> {
    if bits == 0 || bits > 128 {
        return None;
    }
    let mask = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
    if used.is_empty() {
        return Some((0, if bits == 128 { u128::MAX } else { 1u128 << bits }));
    }
    let mut vals: SmallVec<[u128; 16]> = used.iter().map(|&v| v & mask).collect();
    vals.sort_unstable();
    vals.dedup();
    let mut best_start = 0u128;
    let mut best_len = 0u128;
    for w in vals.windows(2) {
        let gap = w[1] - w[0] - 1;
        if gap > best_len {
            best_len = gap;
            best_start = w[0] + 1;
        }
    }
    // Wrap-around gap from `last` through `mask` to `first`.
    let first = vals[0];
    let last = *vals.last().unwrap();
    let wrap_len = (mask - last).saturating_add(first);
    if wrap_len > best_len {
        best_len = wrap_len;
        best_start = last.wrapping_add(1) & mask;
    }
    (best_len > 0).then_some((best_start, best_len))
}

/// Discriminant tags matching `core.reflection.TypeKind` in exact declaration order.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeKindTag {
    Unit = 0,
    Never = 1,
    Int = 2,
    Float = 3,
    Mask = 4,
    Pointer = 5,
    Slice = 6,
    Array = 7,
    Tuple = 8,
    Record = 9,
    Union = 10,
    Variants = 11,
    Function = 12,
    Dyn = 13,
    KeyPath = 14,
    Opaque = 15,
}

bitflags::bitflags! {
    /// Packed bitflags matching `core.reflection.TypeFlags`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct TypeFlags: u16 {
        const COPY           = 1 << 0;
        const NEEDS_DROP     = 1 << 1;
        const ZERO_VALID     = 1 << 2;
        const NO_PADDING     = 1 << 3;
        const ALL_BITS_VALID = 1 << 4;
        const SIZED          = 1 << 5;
        const PINNED         = 1 << 6;
        const SIGNED         = 1 << 7;
        const SCALABLE       = 1 << 8;
        const IS_PACKED      = 1 << 9;
        const IS_TRANSPARENT = 1 << 10;
        const COMPTIME_ONLY  = 1 << 11;
        const EXPLICIT_DROP  = 1 << 12;
    }
}

/// Lightweight, O(1)-extractable primitive metadata for `ty` (needs no `Stages` / `Sizer` and works
/// during early bootstrap and on scalable SIMD vectors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypePrimInfo {
    pub kind: TypeKindTag,
    /// `FloatFormat` variant index (`0=f16, 1=bf16, 2=f32, 3=f64, 4=f128`; `0` for non-floats).
    pub format: u8,
    pub bits: u32,
    pub lanes: u32,
    pub signed: bool,
    pub scalable: bool,
}

/// Extracts primitive `TypeInfo` fields (`kind`, `bits`, `lanes`, `format`, `signed`, `scalable`)
/// directly from `s.types.get(ty)` without invoking `Sizer` or waiting on record headers.
pub fn type_prim_info(s: &Session, ty: TypeId) -> TypePrimInfo {
    let ptr_bits = s.rules.pointer_width;
    let empty = |kind: TypeKindTag| TypePrimInfo {
        kind,
        format: 0,
        bits: 0,
        lanes: 0,
        signed: false,
        scalable: false,
    };
    match s.types.get(ty).clone() {
        Type::Unit => empty(TypeKindTag::Unit),
        Type::Never => empty(TypeKindTag::Never),
        Type::Int { bits, lanes, signed, scalable } => TypePrimInfo {
            kind: TypeKindTag::Int,
            format: 0,
            bits: u32::from(bits),
            lanes,
            signed,
            scalable,
        },
        Type::Index { signed } => TypePrimInfo {
            kind: TypeKindTag::Int,
            format: 0,
            bits: ptr_bits,
            lanes: 1,
            signed,
            scalable: false,
        },
        Type::Within { base, .. } => type_prim_info(s, base),
        Type::Float { format, lanes, scalable } => {
            let (fmt_idx, bits) = match format {
                FloatFormat::F16 => (0, 16),
                FloatFormat::BF16 => (1, 16),
                FloatFormat::F32 => (2, 32),
                FloatFormat::F64 => (3, 64),
                FloatFormat::F128 => (4, 128),
            };
            TypePrimInfo {
                kind: TypeKindTag::Float,
                format: fmt_idx,
                bits,
                lanes,
                signed: true,
                scalable,
            }
        }
        Type::Mask { lanes, scalable } => TypePrimInfo {
            kind: TypeKindTag::Mask,
            format: 0,
            bits: 1,
            lanes,
            signed: false,
            scalable,
        },
        Type::Ptr { .. } => empty(TypeKindTag::Pointer),
        Type::MemRef { .. } => empty(TypeKindTag::Slice),
        Type::Array { .. } => empty(TypeKindTag::Array),
        Type::Tuple { .. } => empty(TypeKindTag::Tuple),
        Type::Fn { .. } => empty(TypeKindTag::Function),
        Type::Nominal { entity, .. } => {
            let wk = &s.well_known;
            let kind = if Some(entity) == wk.ptr {
                TypeKindTag::Pointer
            } else if Some(entity) == wk.slice {
                TypeKindTag::Slice
            } else if Some(entity) == wk.fixed_array {
                TypeKindTag::Array
            } else if Some(entity) == wk.dyn_ty {
                TypeKindTag::Dyn
            } else if Some(entity) == wk.key_path
                || Some(entity) == wk.field_path
                || Some(entity) == wk.case_path
            {
                TypeKindTag::KeyPath
            } else {
                match s.entities.get(entity).kind {
                    EntityKind::Struct => {
                        if matches!(
                            s.entities.header(entity),
                            Some(Header::Record(h)) if h.variant == Some(s.common.opaque)
                        ) {
                            TypeKindTag::Opaque
                        } else {
                            TypeKindTag::Record
                        }
                    }
                    EntityKind::Union => TypeKindTag::Union,
                    EntityKind::Enum => TypeKindTag::Variants,
                    _ => TypeKindTag::Opaque,
                }
            };
            empty(kind)
        }
        _ => empty(TypeKindTag::Opaque),
    }
}

/// Cached hot `TypeInfo` summary for a concrete `TypeId`, computed at most once per session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeSummary {
    pub size: u64,
    pub align_log2: u8,
    pub kind: TypeKindTag,
    pub format: u8,
    pub bits: u32,
    pub lanes: u32,
    pub flags: TypeFlags,
}

/// Thread-safe per-`TypeId` cache of [`TypeSummary`] stored on [`Session`].
#[derive(Default)]
pub struct TypeSummaryCache {
    map: dark_lang_adt::map::ConcurrentMap<TypeId, TypeSummary>,
}

impl TypeSummaryCache {
    #[inline]
    pub fn get(&self, ty: TypeId) -> Option<TypeSummary> {
        self.map.get(&ty).map(|r| *r)
    }

    #[inline]
    pub fn insert(&self, ty: TypeId, summary: TypeSummary) {
        self.map.insert(ty, summary);
    }

    pub fn clear(&self) {
        self.map.clear();
    }
}

/// Cross-thread session cache for [`Sizer::ir`], [`Sizer::enum_layout_of`] and [`Sizer::instance`], keyed by
/// `(TypeId, mode)` where `mode` encodes `(comptime_vm, eager)`.
#[derive(Default)]
pub struct LayoutCaches {
    ir_types: dark_lang_adt::map::ConcurrentMap<(TypeId, u8), IrType>,
    enum_layouts: dark_lang_adt::map::ConcurrentMap<(TypeId, u8), EnumLayout>,
    instances: dark_lang_adt::map::ConcurrentMap<(TypeId, u8), Layout>,
}

impl LayoutCaches {
    #[inline]
    pub fn get_ir(&self, ty: TypeId, mode: u8) -> Option<IrType> {
        self.ir_types.get(&(ty, mode)).map(|r| *r)
    }

    #[inline]
    pub fn insert_ir(&self, ty: TypeId, mode: u8, ir: IrType) {
        self.ir_types.insert((ty, mode), ir);
    }

    #[inline]
    pub fn get_instance(&self, ty: TypeId, mode: u8) -> Option<Layout> {
        self.instances.get(&(ty, mode)).map(|r| r.clone())
    }

    #[inline]
    pub fn insert_instance(&self, ty: TypeId, mode: u8, layout: Layout) {
        self.instances.insert((ty, mode), layout);
    }

    #[inline]
    pub fn get_enum(&self, ty: TypeId, mode: u8) -> Option<EnumLayout> {
        self.enum_layouts.get(&(ty, mode)).map(|r| r.clone())
    }

    #[inline]
    pub fn insert_enum(&self, ty: TypeId, mode: u8, layout: EnumLayout) {
        self.enum_layouts.insert((ty, mode), layout);
    }

    pub fn clear(&self) {
        self.ir_types.clear();
        self.enum_layouts.clear();
    }
}

/// Computes (or returns the cached) [`TypeSummary`] for concrete type `ty`.
pub fn type_summary(s: &Session, stages: &Stages, ty: TypeId) -> Result<TypeSummary, SizeStop> {
    if let Some(hit) = s.type_summaries.get(ty) {
        return Ok(hit);
    }
    let prim = type_prim_info(s, ty);
    let sizer = Sizer::eager(s, stages);

    let mut flags = TypeFlags::empty();
    flags.set(TypeFlags::SIGNED, prim.signed);
    flags.set(TypeFlags::SCALABLE, prim.scalable);

    let (size, align_log2, sized) = match sizer.type_layout(ty) {
        Ok(l) => (l.size, l.align.max(1).trailing_zeros() as u8, true),
        Err(SizeStop::Wait(k)) => return Err(SizeStop::Wait(k)),
        Err(SizeStop::Unsized(Unsized::Scalable, _)) => (0, 0, false),
        Err(SizeStop::Unsized(_, _)) => (0, 0, false),
    };
    flags.set(TypeFlags::SIZED, sized);
    flags.set(TypeFlags::COPY, crate::types::header::is_copy(s, ty));
    flags.set(TypeFlags::PINNED, crate::types::header::is_pinned(s, ty));
    flags.set(TypeFlags::NEEDS_DROP, sizer.needs_drop(ty)?);
    flags.set(TypeFlags::EXPLICIT_DROP, has_explicit_drop_ty(s, stages, ty)?);
    if sized {
        flags.set(TypeFlags::ZERO_VALID, sizer.zero_valid(ty)?);
        flags.set(TypeFlags::NO_PADDING, sizer.no_padding(ty)?);
        flags.set(TypeFlags::ALL_BITS_VALID, sizer.all_bits_valid(ty)?);
    }
    if let Type::Nominal { entity, .. } = *s.types.get(ty) {
        let c = &s.common;
        if let Some(Header::Record(h)) = s.entities.header(entity) {
            flags.set(TypeFlags::IS_PACKED, h.repr.contains(&c.packed));
            flags.set(TypeFlags::IS_TRANSPARENT, h.repr.contains(&c.transparent));
            flags.set(TypeFlags::COMPTIME_ONLY, h.variant == Some(c.comptime));
        }
    } else if matches!(s.types.get(ty), Type::Type) {
        flags.insert(TypeFlags::COMPTIME_ONLY);
    }

    let summary = TypeSummary {
        size,
        align_log2,
        kind: prim.kind,
        format: prim.format,
        bits: prim.bits,
        lanes: prim.lanes,
        flags,
    };
    s.type_summaries.insert(ty, summary);
    Ok(summary)
}

/// Discriminant tags for `TypeInfo` scalar/flag fields shared between static lowering and VM host dispatch.
pub mod type_info_field {
    pub const SIZE: i64 = 0;
    pub const ALIGN: i64 = 1;
    pub const BITS: i64 = 2;
    pub const LANES: i64 = 3;
    pub const KIND: i64 = 4;
    pub const FORMAT: i64 = 5;
    pub const COPY: i64 = 6;
    pub const NEEDS_DROP: i64 = 7;
    pub const ZERO_VALID: i64 = 8;
    pub const NO_PADDING: i64 = 9;
    pub const ALL_BITS_VALID: i64 = 10;
    pub const SIZED: i64 = 11;
    pub const PINNED: i64 = 12;
    pub const SIGNED: i64 = 13;
    pub const SCALABLE: i64 = 14;
    pub const IS_PACKED: i64 = 15;
    pub const IS_TRANSPARENT: i64 = 16;
    pub const COMPTIME_ONLY: i64 = 17;
    pub const EXPLICIT_DROP: i64 = 18;
}

/// Maps a `TypeInfo` / `TypeFlags` field identifier to its [`type_info_field`] tag.
pub fn type_info_field_tag(c: &crate::ids::CommonIds, field: IdentifierId) -> Option<i64> {
    use type_info_field as f;
    Some(if field == c.size {
        f::SIZE
    } else if field == c.align {
        f::ALIGN
    } else if field == c.bits {
        f::BITS
    } else if field == c.lanes {
        f::LANES
    } else if field == c.kind {
        f::KIND
    } else if field == c.format {
        f::FORMAT
    } else if field == c.copy {
        f::COPY
    } else if field == c.needs_drop {
        f::NEEDS_DROP
    } else if field == c.zero_valid {
        f::ZERO_VALID
    } else if field == c.no_padding {
        f::NO_PADDING
    } else if field == c.all_bits_valid {
        f::ALL_BITS_VALID
    } else if field == c.sized {
        f::SIZED
    } else if field == c.pinned {
        f::PINNED
    } else if field == c.signed {
        f::SIGNED
    } else if field == c.scalable {
        f::SCALABLE
    } else if field == c.is_packed {
        f::IS_PACKED
    } else if field == c.is_transparent {
        f::IS_TRANSPARENT
    } else if field == c.comptime_only {
        f::COMPTIME_ONLY
    } else if field == c.explicit_drop {
        f::EXPLICIT_DROP
    } else {
        return None;
    })
}

/// Evaluates a scalar/flag `TypeInfo` field for concrete type `ty` (fast path for primitives, cached `TypeSummary` otherwise).
pub fn eval_type_info_field(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
    tag: i64,
) -> Result<i128, SizeStop> {
    use type_info_field as f;
    match tag {
        f::BITS | f::LANES | f::KIND | f::FORMAT | f::SIGNED | f::SCALABLE => {
            let p = type_prim_info(s, ty);
            Ok(match tag {
                f::BITS => i128::from(p.bits),
                f::LANES => i128::from(p.lanes),
                f::KIND => i128::from(p.kind as u8),
                f::FORMAT => i128::from(p.format),
                f::SIGNED => i128::from(p.signed),
                _ => i128::from(p.scalable),
            })
        }
        _ => {
            let summary = type_summary(s, stages, ty)?;
            if (tag == f::SIZE || tag == f::ALIGN) && !summary.flags.contains(TypeFlags::SIZED) {
                if summary.flags.contains(TypeFlags::SCALABLE) {
                    return Err(SizeStop::Unsized(Unsized::Scalable, None));
                }
                return Err(SizeStop::Unsized(Unsized::Opaque, None));
            }
            Ok(match tag {
                f::SIZE => i128::from(summary.size),
                f::ALIGN => i128::from(summary.align_log2),
                f::COPY => i128::from(summary.flags.contains(TypeFlags::COPY)),
                f::NEEDS_DROP => i128::from(summary.flags.contains(TypeFlags::NEEDS_DROP)),
                f::ZERO_VALID => i128::from(summary.flags.contains(TypeFlags::ZERO_VALID)),
                f::NO_PADDING => i128::from(summary.flags.contains(TypeFlags::NO_PADDING)),
                f::ALL_BITS_VALID => i128::from(summary.flags.contains(TypeFlags::ALL_BITS_VALID)),
                f::SIZED => i128::from(summary.flags.contains(TypeFlags::SIZED)),
                f::PINNED => i128::from(summary.flags.contains(TypeFlags::PINNED)),
                f::IS_PACKED => i128::from(summary.flags.contains(TypeFlags::IS_PACKED)),
                f::IS_TRANSPARENT => i128::from(summary.flags.contains(TypeFlags::IS_TRANSPARENT)),
                f::EXPLICIT_DROP => i128::from(summary.flags.contains(TypeFlags::EXPLICIT_DROP)),
                _ => i128::from(summary.flags.contains(TypeFlags::COMPTIME_ONLY)),
            })
        }
    }
}

/// Verifies declarative marker assertions (`: Sized`, `: Move`, `: Pod`, `: Zst`, `: ZeroValid`,
/// Ensures every header needed to evaluate `: Send` / `: Sync` assertions on `entity` is built
/// before `EntityStage::Sized` is marked complete.
pub fn ensure_send_sync_markers_ready(s: &Session, stages: &Stages, entity: EntityId) -> Result<(), Key> {
    use crate::types::header::TypeMarkerCheck as M;
    let checks: SmallVec<[(M, crate::syntax::NodeId); 2]> = match s.entities.header(entity) {
        Some(Header::Record(h)) if h.params.is_empty() && !h.marker_checks.is_empty() => h.marker_checks.clone(),
        Some(Header::Enum(h)) if h.params.is_empty() && !h.marker_checks.is_empty() => h.marker_checks.clone(),
        _ => return Ok(()),
    };
    let ty = s.entities.nominal_type(entity, &s.types);
    let ent = s.entities.get(entity);
    for &(marker, _) in &checks {
        let tr = match marker {
            M::Send => s.well_known.send_trait,
            M::Sync => s.well_known.sync_trait,
            _ => None,
        };
        if let Some(tr) = tr {
            let mut folder = crate::comptime::fold::Folder::new(s, stages);
            if let Err(crate::comptime::fold::Stop::Wait(k)) =
                crate::types::traits::satisfies_trait(&mut folder, ent.file, tr, ty)
            {
                return Err(k);
            }
        }
    }
    Ok(())
}

/// Verifies declarative type marker assertions (`: Sized`, `: Move`, `: Send`, `: Sync`, `: Pod`, `: Zst`,
/// `: ZeroValid`, `: NoPadding`, `: AllBitPatternsValid`, `: NeedsDrop`) on a concrete `struct`, `union`, or `enum`
/// once its `EntityStage::Sized` layout is available. Emits rich `E341` diagnostics on failure.
/// Returns `Err(key)` if a `Send`/`Sync` auto-trait check needs an unbuilt header `key` first.
pub fn verify_type_markers(s: &Session, stages: &Stages, entity: EntityId) -> Result<(), Key> {
    use crate::types::header::TypeMarkerCheck as M;
    use dark_lang_diagnostics::errors::diganostic_error::InvalidCopyDecl;

    let checks: SmallVec<[(M, crate::syntax::NodeId); 2]> = match s.entities.header(entity) {
        Some(Header::Record(h)) if h.params.is_empty() && !h.marker_checks.is_empty() => {
            h.marker_checks
                .iter()
                .copied()
                .filter(|&(m, _)| {
                    !(h.pinned && m == M::Move)
                        && !(h.no_send && m == M::Send)
                        && !(h.no_sync && m == M::Sync)
                })
                .collect()
        }
        Some(Header::Enum(h)) if h.params.is_empty() && !h.marker_checks.is_empty() => {
            h.marker_checks
                .iter()
                .copied()
                .filter(|&(m, _)| {
                    !(h.pinned && m == M::Move)
                        && !(h.no_send && m == M::Send)
                        && !(h.no_sync && m == M::Sync)
                })
                .collect()
        }
        _ => return Ok(()),
    };
    if checks.is_empty() {
        return Ok(());
    }

    let ty = s.entities.nominal_type(entity, &s.types);
    let ent = s.entities.get(entity);
    // Pre-check `Send` / `Sync` before emitting any diagnostics so a `Stop::Wait` never double-emits.
    let mut send_ok = true;
    let mut sync_ok = true;
    let mut need_summary = false;
    for &(marker, _) in &checks {
        if marker == M::Send
            && let Some(send_tr) = s.well_known.send_trait
        {
            let mut folder = crate::comptime::fold::Folder::new(s, stages);
            match crate::types::traits::satisfies_trait(&mut folder, ent.file, send_tr, ty) {
                Ok(b) => send_ok = b,
                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(k),
                Err(_) => send_ok = false,
            }
        } else if marker == M::Sync
            && let Some(sync_tr) = s.well_known.sync_trait
        {
            let mut folder = crate::comptime::fold::Folder::new(s, stages);
            match crate::types::traits::satisfies_trait(&mut folder, ent.file, sync_tr, ty) {
                Ok(b) => sync_ok = b,
                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(k),
                Err(_) => sync_ok = false,
            }
        } else {
            need_summary = true;
        }
    }

    let summary_opt = if need_summary {
        type_summary(s, stages, ty).ok()
    } else {
        None
    };
    let flags = summary_opt.map(|sm| sm.flags).unwrap_or_default();
    let summary_size = summary_opt.map(|sm| sm.size).unwrap_or(0);
    let name = ent
        .name
        .map(|n| s.stores.identifiers().get(n).to_owned())
        .unwrap_or_else(|| "type".to_owned());
    let tree = s.sources.tree(ent.file);
    let tokens = s.sources.lexed(ent.file);

    for (marker, node) in checks {
        let failure: Option<(String, String)> = match marker {
            M::Send => (!send_ok).then(|| {
                (
                    "is not `Send` and cannot be safely transferred across threads".to_owned(),
                    "remove `: Send`, replace non-`Send` fields, or add an explicit `extend` conformance if thread-safe".to_owned(),
                )
            }),
            M::Sync => (!sync_ok).then(|| {
                (
                    "is not `Sync` and cannot be safely shared across threads".to_owned(),
                    "remove `: Sync`, replace non-`Sync` fields, or add an explicit `extend` conformance if thread-safe".to_owned(),
                )
            }),
            _ if summary_opt.is_none() => None,
            M::Sized => (!flags.contains(TypeFlags::SIZED)).then(|| {
                (
                    "does not have a statically known size".to_owned(),
                    "remove `: Sized`, or replace scalable SIMD / opaque fields with statically sized types".to_owned(),
                )
            }),
            M::Move => flags.contains(TypeFlags::PINNED).then(|| {
                (
                    "is transitively `~Move` and cannot be moved".to_owned(),
                    "remove `: Move` or remove the `~Move` field".to_owned(),
                )
            }),
            M::Zst => (!(flags.contains(TypeFlags::SIZED) && summary_size == 0)).then(|| {
                (
                    format!("has size {} bytes, not 0", summary_size),
                    "remove `: Zst` or remove non-zero-sized runtime fields".to_owned(),
                )
            }),
            M::ZeroValid => (!flags.contains(TypeFlags::ZERO_VALID)).then(|| {
                (
                    "all-zero byte pattern is not a valid value".to_owned(),
                    "remove `: ZeroValid`, or avoid non-null pointers, slices, `str`, `NonZero`, and `~Move` fields".to_owned(),
                )
            }),
            M::NoPadding => (!flags.contains(TypeFlags::NO_PADDING)).then(|| {
                (
                    "contains uninitialized padding bytes".to_owned(),
                    "remove `: NoPadding`, reorder/pad fields explicitly, or use `@repr(packed)`".to_owned(),
                )
            }),
            M::AllBitPatternsValid => (!flags.contains(TypeFlags::ALL_BITS_VALID)).then(|| {
                (
                    "not every arbitrary byte sequence is a valid value".to_owned(),
                    "remove `: AllBitPatternsValid`, or avoid `bool`, `char`, pointers, padding, and niche enums".to_owned(),
                )
            }),
            M::NeedsDrop => (!flags.contains(TypeFlags::NEEDS_DROP)).then(|| {
                (
                    "has no automatic `@drop` destructor (directly or via fields)".to_owned(),
                    "remove `: NeedsDrop`, or declare a `@drop` destructor in `extend`".to_owned(),
                )
            }),
            M::Pod => {
                let mut missing: SmallVec<[&'static str; 5]> = SmallVec::new();
                if !flags.contains(TypeFlags::SIZED) {
                    missing.push("not `Sized`");
                }
                if !flags.contains(TypeFlags::COPY) {
                    missing.push("not `Copy`");
                }
                if !flags.contains(TypeFlags::ZERO_VALID) {
                    missing.push("not `ZeroValid`");
                }
                if !flags.contains(TypeFlags::NO_PADDING) {
                    missing.push("contains padding bytes");
                }
                if !flags.contains(TypeFlags::ALL_BITS_VALID) {
                    missing.push("not `AllBitPatternsValid`");
                }
                (!missing.is_empty()).then(|| {
                    (
                        missing.join(", "),
                        "Plain Old Data (`Pod`) requires `Sized`, `Copy`, `ZeroValid`, `NoPadding`, and `AllBitPatternsValid`".to_owned(),
                    )
                })
            }
        };

        if let Some((reason, help_txt)) = failure {
            let mname = marker.name();
            let at = tree.span(node).start_index();
            let len = crate::report::node_marker_len(tokens, Some(tree), Some(node));
            let mut diag = InvalidCopyDecl::diag("");
            diag.message = AnnotatedString::builder()
                .syntax(|sy| sy.ty(name.as_str()))
                .text(" does not satisfy ")
                .syntax(|sy| sy.ty(mname))
                .text(": ")
                .extend(crate::report::rich_text(&reason))
                .build();
            let found_label = AnnotatedString::builder()
                .syntax(|sy| sy.ty(mname))
                .text(" assertion failed")
                .build();
            let help = crate::report::rich_text(&help_txt);
            s.emit(entity, |emitter| {
                crate::report::with_primary_label(emitter.error(at, diag), at, len, found_label).help(help)
            });
        }
    }
    Ok(())
}
