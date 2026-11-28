//! The layout of a type in memory: its size, its alignment, and where the fields of an aggregate
//! are. The rules are those of C for a struct (fields in order, each at the next multiple of its
//! alignment, the whole padded to the largest alignment) and for a union (every field at 0, the size
//! of the largest padded to the largest alignment). Sizes are in bytes, for the module's target.

use super::{
    context::Context,
    ids::TypeId,
    module::Module,
    types::{AggKind, FloatKind, Repr, Type, VecDim},
};

/// How much room a type takes and how it must be aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeLayout {
    pub size: u64,
    pub align: u64,
}

fn round_up(n: u64, align: u64) -> u64 {
    n.div_ceil(align) * align
}

/// The layout of `ty`, or none for a type with no size known here (a function type, a scalable vector or one
/// whose size is not a power of two, a type that is unresolved, a generic parameter).
pub fn layout_for(pointer_width: u32, ctx: &Context, ty: TypeId) -> Option<TypeLayout> {
    let word = u64::from(pointer_width / 8);
    let scalar = |n: u64| Some(TypeLayout { size: n, align: n });
    match ctx.get_type(ty.base())?.clone() {
        Type::Mxi8 => scalar(1),
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) if (1..=128).contains(&n) => {
            scalar(u64::from(n.div_ceil(8).next_power_of_two()))
        }
        // wider than any native integer: its bytes, padded to 16 and aligned as an `i128` (what LLVM does for an
        // integer larger than the largest it has a rule for), the low byte first
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) if n > 128 => Some(TypeLayout {
            size: round_up(u64::from(n).div_ceil(8), 16),
            align: 16,
        }),
        // a fixed vector is its lanes one after the other, aligned to its whole size, which LLVM only does when that
        // size is a power of two (it pads any other to the next one, and a front end gets that wrong silently)
        Type::Vector { elem, dims } => {
            let lane = layout_for(pointer_width, ctx, elem)?;
            let mut lanes = 1u64;
            for d in &dims {
                match d {
                    VecDim::Fixed(k) => lanes = lanes.checked_mul(u64::from(*k))?,
                    _ => return None,
                }
            }
            let size = lane.size.checked_mul(lanes)?;
            size.is_power_of_two().then_some(TypeLayout { size, align: size })
        }
        Type::Float(FloatKind::F16 | FloatKind::BF16) => scalar(2),
        Type::Float(FloatKind::F32) => scalar(4),
        Type::Float(FloatKind::F64) => scalar(8),
        // the small floats: a byte (or the four of an f32 for tf32)
        Type::Float(k) if k.format().is_some() => scalar(u64::from(k.storage_bytes())),
        // a complex number: the real part and the imaginary part, one after the other
        Type::Complex(inner) => {
            let l = layout_for(pointer_width, ctx, inner)?;
            Some(TypeLayout { size: 2 * l.size, align: l.align })
        }
        Type::Index | Type::Ptr => scalar(word),
        // a memref in memory is its descriptor: two addresses, the offset, and a size and a stride a dimension
        Type::Memref { dims, .. } => Some(TypeLayout {
            size: word * (3 + 2 * dims.len() as u64),
            align: word,
        }),
        Type::Array { elem, len } => {
            let l = layout_for(pointer_width, ctx, elem)?;
            Some(TypeLayout {
                size: l.size.checked_mul(len.value()?)?,
                align: l.align,
            })
        }
        Type::Unranked { memref: true, .. } => Some(TypeLayout {
            size: word * 2,
            align: word,
        }),
        // a packed aggregate is one integer of as many bits as it holds (see `bit_size`)
        Type::Aggregate {
            repr: Repr::Packed, ..
        } => {
            let bits = bit_size_for(pointer_width, ctx, ty)?;
            match bits {
                0 => Some(TypeLayout { size: 0, align: 1 }),
                1..=128 => scalar(bits.div_ceil(8).next_power_of_two()),
                _ => None,
            }
        }
        Type::Aggregate {
            kind: AggKind::Struct,
            fields,
            repr,
        } => {
            let layouts = fields
                .iter()
                .map(|f| layout_for(pointer_width, ctx, f.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(struct_layout(&layouts, repr).0)
        }
        Type::Aggregate {
            kind: AggKind::Union,
            fields,
            ..
        } => {
            let layouts = fields
                .iter()
                .map(|f| layout_for(pointer_width, ctx, f.ty))
                .collect::<Option<Vec<_>>>()?;
            let align = layouts.iter().map(|l| l.align).max().unwrap_or(1);
            let size = layouts.iter().map(|l| l.size).max().unwrap_or(0);
            Some(TypeLayout {
                size: round_up(size, align),
                align,
            })
        }
        _ => None,
    }
}

/// The layout of a struct whose fields have `fields` layouts, and the offset of each field (by declared position).
fn struct_layout(fields: &[TypeLayout], repr: Repr) -> (TypeLayout, Vec<u64>) {
    let mut order: Vec<usize> = (0..fields.len()).collect();
    if repr == Repr::Reorder {
        // the most aligned first; fields of one alignment keep their order
        order.sort_by(|&a, &b| fields[b].align.cmp(&fields[a].align));
    }
    let mut at = 0;
    let mut align = 1;
    let mut offsets = vec![0; fields.len()];
    for i in order {
        let f = fields[i];
        at = round_up(at, f.align);
        align = align.max(f.align);
        offsets[i] = at;
        at += f.size;
    }
    (
        TypeLayout {
            size: round_up(at, align),
            align,
        },
        offsets,
    )
}

/// The bits a type takes in a packed aggregate, which has no padding: an integer or a float is as wide as it is, a pointer
/// or an `index` a word, a packed struct the sum of its fields and a packed union its widest. Nothing else can be in one.
pub fn bit_size_for(pointer_width: u32, ctx: &Context, ty: TypeId) -> Option<u64> {
    use super::types::Repr;
    let word = u64::from(pointer_width);
    match ctx.get_type(ty.base())?.clone() {
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) => Some(u64::from(n)),
        Type::Mxi8 => Some(8),
        Type::Float(FloatKind::F16 | FloatKind::BF16) => Some(16),
        Type::Float(FloatKind::F32) => Some(32),
        Type::Float(FloatKind::F64) => Some(64),
        Type::Float(k) if k.format().is_some() => Some(u64::from(k.width())),
        Type::Index | Type::Ptr => Some(word),
        Type::Aggregate {
            kind: AggKind::Struct,
            fields,
            repr: Repr::Packed,
        } => fields.iter().map(|f| bit_size_for(pointer_width, ctx, f.ty)).sum(),
        Type::Aggregate {
            kind: AggKind::Union,
            fields,
            repr: Repr::Packed,
        } => fields
            .iter()
            .map(|f| bit_size_for(pointer_width, ctx, f.ty))
            .collect::<Option<Vec<_>>>()
            .map(|all| all.into_iter().max().unwrap_or(0)),
        _ => None,
    }
}

/// Whether `ty` can be a field of a packed aggregate: an integer, a float, a pointer, `index` or another packed aggregate, or a type parameter
/// whose bound allows only integers and floats (each of its instances is one of those).
pub fn packable(ctx: &Context, ty: TypeId) -> bool {
    use super::types::Repr;
    if let Some(Type::Generic(var)) = ctx.get_type(ty.base()) {
        use super::traits::{FLOAT, INT, TraitTable};
        let kinds = var.trait_name(ctx).and_then(|bound| ctx.extension::<TraitTable>().kinds(bound));
        return kinds.is_some_and(|k| k != 0 && k & !(INT | FLOAT) == 0);
    }
    matches!(
        ctx.get_type(ty.base()),
        Some(
            Type::Integer(_)
                | Type::Signed(_)
                | Type::Unsigned(_)
                | Type::Mxi8
                | Type::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64)
                | Type::Float(FloatKind::TF32 | FloatKind::F8E3M4 | FloatKind::F8E4M3 | FloatKind::F8E4M3FN | FloatKind::F8E4M3FNUZ | FloatKind::F8E4M3B11FNUZ | FloatKind::F8E5M2 | FloatKind::F8E5M2FNUZ | FloatKind::F8E8M0FNU | FloatKind::F8E5M3FNU | FloatKind::F6E2M3FN | FloatKind::F6E3M2FN | FloatKind::F4E2M1FN)
                | Type::Index
                | Type::Ptr
        ) | Some(Type::Aggregate {
            repr: Repr::Packed,
            ..
        })
    )
}

/// Where each field of a packed struct starts, in bits from the least significant bit of the integer it is (in the order
/// the fields are declared, which is the order they fill it in). All 0 for a union. This is the same on every target: it
/// is a position in an integer, not in memory.
pub fn bit_offsets_for(pointer_width: u32, ctx: &Context, ty: TypeId) -> Option<Vec<u64>> {
    use super::types::Repr;
    match ctx.get_type(ty.base())?.clone() {
        Type::Aggregate {
            kind: AggKind::Struct,
            fields,
            repr: Repr::Packed,
        } => {
            let mut at = 0;
            let mut out = Vec::with_capacity(fields.len());
            for f in fields.iter() {
                out.push(at);
                at += bit_size_for(pointer_width, ctx, f.ty)?;
            }
            Some(out)
        }
        Type::Aggregate {
            kind: AggKind::Union,
            fields,
            repr: Repr::Packed,
        } => {
            fields
                .iter()
                .map(|f| bit_size_for(pointer_width, ctx, f.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(vec![0; fields.len()])
        }
        _ => None,
    }
}

/// The byte offset of each field of the aggregate `ty`, in the order they are declared (all 0 for
/// a union), or none when the type is not an aggregate or a field has no known size.
pub fn field_offsets(module: &Module, ctx: &Context, ty: TypeId) -> Option<Vec<u64>> {
    let pointer_width = module.target.pointer_width();
    match ctx.get_type(ty.base())?.clone() {
        // the fields of a packed aggregate are bits of one integer, at no byte offset (see `bit_offsets`)
        Type::Aggregate {
            repr: Repr::Packed,
            fields,
            ..
        } => {
            bit_size_for(pointer_width, ctx, ty)?;
            Some(vec![0; fields.len()])
        }
        Type::Aggregate {
            kind: AggKind::Struct,
            fields,
            repr,
        } => {
            let layouts = fields
                .iter()
                .map(|f| layout_for(pointer_width, ctx, f.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(struct_layout(&layouts, repr).1)
        }
        Type::Aggregate {
            kind: AggKind::Union,
            fields,
            ..
        } => {
            fields
                .iter()
                .map(|f| layout_for(pointer_width, ctx, f.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(vec![0; fields.len()])
        }
        _ => None,
    }
}

/// The order a struct's fields are laid out in, by declared position: as declared, or (`reorder`) the most aligned first (a stable sort,
/// so fields of one alignment keep their order). The one rule both the `struct` dialect's MLIR form and `gen-specialize` use.
pub fn physical_order_for(pointer_width: u32, ctx: &Context, fields: &[TypeId], repr: super::types::Repr) -> Vec<usize> {
    let mut order: Vec<usize> = (0..fields.len()).collect();
    if repr == super::types::Repr::Reorder {
        if let Some(aligns) = fields.iter().map(|&f| layout_for(pointer_width, ctx, f).map(|l| l.align)).collect::<Option<Vec<_>>>() {
            order.sort_by(|&a, &b| aligns[b].cmp(&aligns[a]));
        }
    }
    order
}

/// What a value of the union `union` is held as, as Rust holds one: its storage, as large and as aligned as the union (every field at offset 0).
/// A union as large as its alignment of 1, 2, 4, 8 or 16 bytes is that integer (`union<a: i32, b: f32>` is an `i32`); any other is that
/// many integers of its alignment (`union<a: struct<i32, i32, i32>, b: i8>` is `array<3xi32>`). A field is read and written through memory
/// (`lower-unions`), so the storage is the one form a union has, in a function, across calls, in a field and in a buffer. The one rule
/// `lower-unions` and `gen-specialize` (`crates/mlir`) both use. `None` when a field has no size.
pub fn union_storage_for(pointer_width: u32, ctx: &Context, union: TypeId) -> Option<TypeId> {
    let l = layout_for(pointer_width, ctx, union)?;
    if l.size == l.align && matches!(l.size, 1 | 2 | 4 | 8 | 16) {
        return Some(ctx.intern_type(Type::Integer(l.size as u32 * 8)));
    }
    let unit = ctx.intern_type(Type::Integer(l.align.max(1) as u32 * 8));
    Some(ctx.intern_type(Type::Array { elem: unit, len: super::types::Dim::Fixed(l.size / l.align.max(1)) }))
}

/// [`layout_for`] for the module's target.
pub fn layout_of(module: &Module, ctx: &Context, ty: TypeId) -> Option<TypeLayout> {
    layout_for(module.target.pointer_width(), ctx, ty)
}

/// [`bit_size_for`] for the module's target.
pub fn bit_size(module: &Module, ctx: &Context, ty: TypeId) -> Option<u64> {
    bit_size_for(module.target.pointer_width(), ctx, ty)
}

/// [`bit_offsets_for`] for the module's target.
pub fn bit_offsets(module: &Module, ctx: &Context, ty: TypeId) -> Option<Vec<u64>> {
    bit_offsets_for(module.target.pointer_width(), ctx, ty)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::convert::run;
    use dark_lang_common::index::Index;

    /// The layout of the first function parameter's type in `src`.
    fn of(src: &str) -> (Option<TypeLayout>, Option<Vec<u64>>) {
        let c = run(&format!("func.func private @f({src})"));
        assert!(!c.has_error, "{}", c.diagnostics);
        let f = c
            .module
            .ops
            .iter()
            .find(|(id, op)| {
                c.module.get_string(op.name) == "func.func" && c.module.op(*id).sym_name.is_valid()
            })
            .map(|(id, _)| id)
            .unwrap();
        let key = c.module.attr_key("function_type");
        let ty = match c.ctx.get_attr(c.module.op(f).attrs) {
            Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) => {
                let (_, v) = items.iter().find(|(k, _)| *k == key).unwrap();
                match c.ctx.get_attr(*v) {
                    Some(crate::parser::ir::attr::AttrValue::Type(t, _)) => *t,
                    _ => panic!("no type"),
                }
            }
            _ => panic!("no attrs"),
        };
        let Some(Type::Func(sig)) = c.ctx.get_type(ty.base()) else {
            panic!("not a function")
        };
        let p = sig.inputs[0];
        (
            layout_of(&c.module, &c.ctx, p),
            field_offsets(&c.module, &c.ctx, p),
        )
    }

    #[test]
    fn the_language_picks_the_layout_of_each_struct() {
        // the language's layout is the default: reordered by alignment, b 0, d 8, a 12, c 13, 16 in all; the order of the type is untouched
        let (layout, offsets) = of("struct<a: i8, b: i64, c: i8, d: i32>");
        assert_eq!(
            (layout.map(|l| (l.size, l.align)), offsets),
            (Some((16, 8)), Some(vec![12, 0, 13, 8]))
        );
        // `reorder` says the same
        assert_eq!(of("struct<reorder, a: i8, b: i64, c: i8, d: i32>"), of("struct<a: i8, b: i64, c: i8, d: i32>"));
        // `c` asks for C's: in the order declared, a 0, b 8, c 16, d 20, 24 in all
        let (layout, offsets) = of("struct<c, a: i8, b: i64, c: i8, d: i32>");
        assert_eq!(
            (layout.map(|l| (l.size, l.align)), offsets),
            (Some((24, 8)), Some(vec![0, 8, 16, 20]))
        );
        // a tuple is a struct, so it is the language's too, and `tuple<c, ...>` (which `!llvm.struct` is) is C's
        assert_eq!(of("tuple<i8, i64, i8, i32>"), of("struct<0: i8, 1: i64, 2: i8, 3: i32>"));
        assert_eq!(of("tuple<i8, i64, i8, i32>").0.map(|l| l.size), Some(16));
        assert_eq!(of("tuple<c, i8, i64, i8, i32>").0.map(|l| l.size), Some(24));
        assert_eq!(of("!llvm.struct<(i8, i64, i8, i32)>").0.map(|l| l.size), Some(24));
    }

    #[test]
    fn a_packed_aggregate_is_one_integer_of_the_bits_it_holds() {
        // 8 + 64 + 8 + 32 = 112 bits: an i112, 16 bytes
        let (layout, _) = of("struct<packed, a: i8, b: i64, c: i8, d: i32>");
        assert_eq!(layout.map(|l| (l.size, l.align)), Some((16, 16)));
        // three and five bits make a byte
        assert_eq!(
            of("struct<packed, a: i3, b: i5>")
                .0
                .map(|l| (l.size, l.align)),
            Some((1, 1))
        );
        // a packed struct in a packed struct is its bits too
        assert_eq!(
            of("struct<packed, a: i3, b: struct<packed, x: i5, y: i8>>")
                .0
                .map(|l| (l.size, l.align)),
            Some((2, 2))
        );
        // a union of them is as wide as the widest
        assert_eq!(
            of("union<packed, a: i8, b: i64>")
                .0
                .map(|l| (l.size, l.align)),
            Some((8, 8))
        );
        // (what has no fixed bits, and one wider than 128, are refused where they are written: see `lower-packed`'s tests)
    }

    #[test]
    fn the_fields_of_a_packed_struct_fill_it_from_the_least_significant_bit() {
        let c = run("func.func private @f(struct<packed, a: i3, b: i5, c: i8>)");
        let f = c
            .module
            .ops
            .iter()
            .find(|(id, op)| {
                c.module.get_string(op.name) == "func.func" && c.module.op(*id).sym_name.is_valid()
            })
            .map(|(id, _)| id)
            .unwrap();
        let key = c.module.attr_key("function_type");
        let Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) =
            c.ctx.get_attr(c.module.op(f).attrs)
        else {
            panic!()
        };
        let (_, v) = items.iter().find(|(k, _)| *k == key).unwrap();
        let Some(crate::parser::ir::attr::AttrValue::Type(t, _)) = c.ctx.get_attr(*v) else {
            panic!()
        };
        let Some(Type::Func(sig)) = c.ctx.get_type(t.base()) else {
            panic!()
        };
        assert_eq!(
            bit_offsets(&c.module, &c.ctx, sig.inputs[0]),
            Some(vec![0, 3, 8])
        );
        assert_eq!(bit_size(&c.module, &c.ctx, sig.inputs[0]), Some(16));
    }

    #[test]
    fn a_struct_pads_each_field_to_its_alignment_and_the_whole_to_the_largest() {
        let (l, o) = of("struct<c, a: i8, b: i32, c: i8>");
        assert_eq!(
            (l, o),
            (Some(TypeLayout { size: 12, align: 4 }), Some(vec![0, 4, 8]))
        );
        let (l, o) = of("struct<a: i32, b: i32>");
        assert_eq!(
            (l, o),
            (Some(TypeLayout { size: 8, align: 4 }), Some(vec![0, 4]))
        );
        let (l, o) = of("struct<c, a: i8, b: f64>");
        assert_eq!(
            (l, o),
            (Some(TypeLayout { size: 16, align: 8 }), Some(vec![0, 8]))
        );
    }

    #[test]
    fn a_union_puts_every_field_at_zero_and_is_as_big_as_the_largest() {
        let (l, o) = of("union<i: i8, f: f64, p: i32>");
        assert_eq!(
            (l, o),
            (Some(TypeLayout { size: 8, align: 8 }), Some(vec![0, 0, 0]))
        );
    }

    #[test]
    fn nested_aggregates_and_unsized_types() {
        let (l, _) = of("struct<a: i8, in: struct<x: i16, y: i8>>");
        assert_eq!(l, Some(TypeLayout { size: 6, align: 2 }));
        let (l, o) = of("memref<4xi32>");
        assert_eq!(
            (l, o),
            (
                Some(TypeLayout {
                    size: 8 * 5,
                    align: 8
                }),
                None
            )
        );
        assert_eq!(of("(i32) -> i32").0, None);
    }

    #[test]
    fn an_integer_wider_than_128_bits_is_its_bytes_padded_to_16_and_aligned_as_an_i128() {
        let sixteen = |size| Some(TypeLayout { size, align: 16 });
        assert_eq!(of("i128").0, sixteen(16));
        assert_eq!(of("i129").0, sixteen(32));
        assert_eq!(of("i200").0, sixteen(32));
        assert_eq!(of("i256").0, sixteen(32));
        assert_eq!(of("i4096").0, sixteen(512));
        // a field of one is placed at its alignment: a 0, b 16, c 48, 64 in all
        let (layout, offsets) = of("struct<c, a: i8, b: i256, c: i32>");
        assert_eq!(
            (layout.map(|l| l.size), offsets),
            (Some(64), Some(vec![0, 16, 48]))
        );
    }

    #[test]
    fn a_type_info_record_is_forty_bytes_with_the_same_header_in_every_variant() {
        // the compact enum layout: a union of variant structs, each starting with the tag and the common fields; a variant is `c`, so its tag stays first
        const COMMON: &str = "tag: i8, flags: i8, algn: i16, idx: i32, size: i64, name: i32, origin: i32";
        let header = vec![0, 1, 2, 4, 8, 16, 20];
        for (fields, tail, size) in [
            ("signed: i1, bits: i32, lanes: i32", vec![24, 28, 32], 40),
            ("format: i8, lanes: i32", vec![24, 28], 32),
            ("len: i64, elem: i32, form: i8", vec![24, 32, 36], 40),
            ("members_off: i32, members_len: i32, layout: i8, is_union: i1", vec![24, 28, 32, 33], 40),
        ] {
            let (layout, offsets) = of(&format!("struct<c, {COMMON}, {fields}>"));
            let want: Vec<u64> = header.iter().chain(&tail).copied().collect();
            assert_eq!((layout.map(|l| l.size), offsets), (Some(size), Some(want)), "{fields}");
        }
        let union = format!(
            "union<int: struct<c, {COMMON}, signed: i1, bits: i32, lanes: i32>, array: struct<c, {COMMON}, len: i64, elem: i32, form: i8>, \
             float: struct<c, {COMMON}, format: i8, lanes: i32>>"
        );
        assert_eq!(of(&union).0, Some(TypeLayout { size: 40, align: 8 }));
        // `reorder` moves the tag, which is why the variants of an enum are laid out in the order the front end gives them
        let (_, offsets) = of(&format!("struct<reorder, {COMMON}, signed: i1, bits: i32, lanes: i32>"));
        assert_ne!(offsets.unwrap()[0], 0);
    }

    #[test]
    fn a_fixed_vector_is_its_lanes_aligned_to_its_size_when_that_is_a_power_of_two() {
        assert_eq!(of("vector<4xi32>").0, Some(TypeLayout { size: 16, align: 16 }));
        assert_eq!(of("vector<2xi64>").0, Some(TypeLayout { size: 16, align: 16 }));
        assert_eq!(of("vector<2xi256>").0, Some(TypeLayout { size: 64, align: 64 }));
        assert_eq!(of("vector<2x4xf32>").0, Some(TypeLayout { size: 32, align: 32 }));
        // LLVM pads any other size to the next power of two, which is a layout nothing here agrees on: no layout
        assert_eq!(of("vector<3xi32>").0, None);
        assert_eq!(of("vector<3xi256>").0, None);
        // a scalable vector has no size until it runs
        assert_eq!(of("vector<[4]xi32>").0, None);
        // a vector in a struct sits at its alignment: a 0, v 16, 32 in all
        let (layout, offsets) = of("struct<c, a: i8, v: vector<4xi32>>");
        assert_eq!(
            (layout.map(|l| l.size), offsets),
            (Some(32), Some(vec![0, 16]))
        );
    }
}
