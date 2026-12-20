//! The layout of a type in memory: its size, its alignment, and where the fields of a struct are. A
//! struct is laid out as C lays one out (fields in order, each at the next multiple of its alignment, the
//! whole padded to the largest alignment) unless it says otherwise ([`StructLayout`]): `reorder` places the
//! fields by decreasing alignment first, `packed` makes it one integer of its fields' bits. Sizes are in
//! bytes, for the module's target.

use std::sync::Arc;

use dark_lang_adt::map::ConcurrentMap;

use super::{
    context::Context,
    ids::TypeId,
    module::Module,
    types::{FloatKind, StructLayout, Type, VecDim},
};

#[derive(Default)]
struct LayoutCache {
    layouts: ConcurrentMap<(u32, u64, TypeId), Option<(TypeLayout, Option<Arc<[u64]>>)>>,
}

/// How much room a type takes and how it must be aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeLayout {
    pub size: u64,
    pub align: u64,
}

/// What of a target decides where values go in memory: the width of a pointer and the largest alignment a scalar (or a 16-byte vector)
/// gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rules {
    pub pointer_width: u32,
    pub max_align: u64,
}

impl Rules {
    pub fn of(target: &dark_lang_features::target::TargetSpec) -> Rules {
        Rules { pointer_width: target.pointer_width(), max_align: target.triple.arch.max_align() }
    }
}

fn round_up(n: u64, align: u64) -> u64 {
    n.div_ceil(align) * align
}

/// The layout of `ty`, or none for a type with no size known here (a function type, a scalable vector or one
/// whose size is not a power of two, a type that is unresolved, a generic parameter).
pub fn layout_for(rules: Rules, ctx: &Context, ty: TypeId) -> Option<TypeLayout> {
    layout_and_offsets_for(rules, ctx, ty).map(|(l, _)| l)
}

fn layout_and_offsets_for(rules: Rules, ctx: &Context, ty: TypeId) -> Option<(TypeLayout, Option<Arc<[u64]>>)> {
    let base = ty.base();
    let word = u64::from(rules.pointer_width / 8);
    let scalar = |n: u64| Some((TypeLayout { size: n, align: n.min(rules.max_align) }, None));
    // Fast path for non-aggregate primitives: zero cache lookup, zero clone, zero allocation.
    match ctx.get_type(base)? {
        Type::Mxi8 => return scalar(1),
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) if (1..=128).contains(n) => {
            return scalar(u64::from(n.div_ceil(8).next_power_of_two()));
        }
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) if *n > 128 => {
            return Some((
                TypeLayout {
                    size: round_up(u64::from(*n).div_ceil(8), 16.min(rules.max_align)),
                    align: 16.min(rules.max_align),
                },
                None,
            ));
        }
        Type::Float(FloatKind::F16 | FloatKind::BF16) => return scalar(2),
        Type::Float(FloatKind::F32) => return scalar(4),
        Type::Float(FloatKind::F64) => return scalar(8),
        Type::Float(FloatKind::F128) => return scalar(16),
        Type::Float(k) if k.format().is_some() => return scalar(u64::from(k.storage_bytes())),
        Type::Index | Type::Ptr => return scalar(word),
        Type::Memref { dims, .. } => {
            return Some((
                TypeLayout {
                    size: word * (3 + 2 * dims.len() as u64),
                    align: word,
                },
                None,
            ));
        }
        Type::Unranked { memref: true, .. } => {
            return Some((TypeLayout { size: word * 2, align: word }, None));
        }
        Type::Vector { .. } | Type::Complex(_) | Type::Array { .. } | Type::Struct { .. } => {}
        _ => return None,
    }

    let cache = ctx.extension::<LayoutCache>();
    let key = (rules.pointer_width, rules.max_align, base);
    if let Some(hit) = cache.layouts.get(&key) {
        return hit.clone();
    }

    let computed = match ctx.get_type(base)?.clone() {
        Type::Vector { elem, dims } => (|| {
            let lane = layout_for(rules, ctx, elem)?;
            let mut lanes = 1u64;
            for d in &dims {
                match d {
                    VecDim::Fixed(k) => lanes = lanes.checked_mul(u64::from(*k))?,
                    _ => return None,
                }
            }
            let raw = lane.size.checked_mul(lanes)?;
            // Match LLVM DataLayout: non-power-of-two fixed vectors (e.g. `vector<3xf32>`) pad to the next power of two.
            let size = if raw == 0 { 0 } else { raw.checked_next_power_of_two()? };
            let align = if size == 16 { size.min(rules.max_align) } else { size.max(1) };
            Some((TypeLayout { size, align }, None))
        })(),
        Type::Complex(inner) => layout_for(rules, ctx, inner)
            .map(|l| (TypeLayout { size: 2 * l.size, align: l.align }, None)),
        Type::Array { elem, len } => (|| {
            let l = layout_for(rules, ctx, elem)?;
            Some((
                TypeLayout {
                    size: l.size.checked_mul(len.value()?)?,
                    align: l.align,
                },
                None,
            ))
        })(),
        Type::Struct { fields, layout } if layout.contains(StructLayout::PACKED) => (|| {
            let l = match bit_size_for(rules, ctx, base)? {
                0 => TypeLayout { size: 0, align: 1 },
                bits @ 1..=128 => {
                    let n = bits.div_ceil(8).next_power_of_two();
                    TypeLayout { size: n, align: n.min(rules.max_align) }
                }
                _ => return None,
            };
            let offsets: Arc<[u64]> = Arc::from(vec![0u64; fields.len()]);
            Some((l, Some(offsets)))
        })(),
        Type::Struct { fields, layout } => (|| {
            let layouts = fields
                .iter()
                .map(|f| layout_for(rules, ctx, f.ty))
                .collect::<Option<Vec<_>>>()?;
            let (tl, offs) = struct_layout(&layouts, &byte_order(&layouts, layout));
            Some((tl, Some(Arc::from(offs))))
        })(),
        _ => None,
    };

    cache.layouts.insert(key, computed.clone());
    computed
}

/// The order the fields of a struct of `layouts` are placed in, by position: as written, or (`reorder`) the most aligned first.
fn byte_order(layouts: &[TypeLayout], layout: StructLayout) -> Vec<usize> {
    let mut order: Vec<usize> = (0..layouts.len()).collect();
    if layout.contains(StructLayout::REORDER) {
        // a stable sort: fields of one alignment keep their order
        order.sort_by(|&a, &b| layouts[b].align.cmp(&layouts[a].align));
    }
    order
}

/// The layout of a struct whose fields have `fields` layouts, placed in `order`, and the offset of each field (by its position).
fn struct_layout(fields: &[TypeLayout], order: &[usize]) -> (TypeLayout, Vec<u64>) {
    let mut at = 0;
    let mut align = 1;
    let mut offsets = vec![0; fields.len()];
    for &i in order {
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

/// The order the fields of a struct are placed in, by position: as written; with `reorder`, the most aligned first (a packed struct's,
/// the widest first). A stable sort, so fields that tie keep their order. The one rule the `struct` dialect's MLIR form, `lower-packed`
/// and `gen-specialize` (asked, from `crates/mlir`) use. A field with no size keeps the order as written.
pub fn physical_order_for(rules: Rules, ctx: &Context, fields: &[TypeId], layout: StructLayout) -> Vec<usize> {
    let mut order: Vec<usize> = (0..fields.len()).collect();
    if !layout.contains(StructLayout::REORDER) {
        return order;
    }
    let key = |&f: &TypeId| {
        if layout.contains(StructLayout::PACKED) {
            bit_size_for(rules, ctx, f)
        } else {
            layout_for(rules, ctx, f).map(|l| l.align)
        }
    };
    if let Some(keys) = fields.iter().map(key).collect::<Option<Vec<_>>>() {
        order.sort_by(|&a, &b| keys[b].cmp(&keys[a]));
    }
    order
}

/// The bits a type takes in a packed struct, which has no padding: an integer or a float is as wide as it is, a pointer or an `index`
/// a word, a packed struct the sum of its fields. Nothing else can be in one.
pub fn bit_size_for(rules: Rules, ctx: &Context, ty: TypeId) -> Option<u64> {
    let word = u64::from(rules.pointer_width);
    match ctx.get_type(ty.base())?.clone() {
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) => Some(u64::from(n)),
        Type::Mxi8 => Some(8),
        Type::Float(FloatKind::F16 | FloatKind::BF16) => Some(16),
        Type::Float(FloatKind::F32) => Some(32),
        Type::Float(FloatKind::F64) => Some(64),
        Type::Float(k) if k.format().is_some() => Some(u64::from(k.width())),
        Type::Index | Type::Ptr => Some(word),
        Type::Struct { fields, layout } if layout.contains(StructLayout::PACKED) => {
            fields.iter().map(|f| bit_size_for(rules, ctx, f.ty)).sum()
        }
        _ => None,
    }
}

/// Whether `ty` can be a field of a packed struct: an integer, a float, a pointer, `index` or another packed struct, or a type parameter
/// whose bound allows only integers and floats (each of its instances is one of those).
pub fn packable(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Generic(var)) => {
            use super::traits::{FLOAT, INT, TraitTable};
            let kinds = var.trait_name(ctx).and_then(|bound| ctx.extension::<TraitTable>().kinds(bound));
            kinds.is_some_and(|k| k != 0 && k & !(INT | FLOAT) == 0)
        }
        Some(Type::Struct { layout, .. }) => layout.contains(StructLayout::PACKED),
        Some(Type::Integer(_) | Type::Signed(_) | Type::Unsigned(_) | Type::Mxi8 | Type::Index | Type::Ptr) => true,
        Some(Type::Float(k)) => matches!(k, FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64) || k.format().is_some(),
        _ => false,
    }
}

/// Where each field of a packed struct starts, in bits from the least significant bit of the integer it is, by the field's position (the
/// fields fill it in their physical order). This is the same on every target: it is a position in an integer, not in memory.
pub fn bit_offsets_for(rules: Rules, ctx: &Context, ty: TypeId) -> Option<Vec<u64>> {
    let Type::Struct { fields, layout } = ctx.get_type(ty.base())?.clone() else {
        return None;
    };
    if !layout.contains(StructLayout::PACKED) {
        return None;
    }
    let types: Vec<TypeId> = fields.iter().map(|f| f.ty).collect();
    let mut at = 0;
    let mut out = vec![0; fields.len()];
    for i in physical_order_for(rules, ctx, &types, layout) {
        out[i] = at;
        at += bit_size_for(rules, ctx, types[i])?;
    }
    Some(out)
}

/// Cached byte offset slice for each field of struct `ty`, by position (zero heap allocation on hit).
pub fn field_offsets_cached(module: &Module, ctx: &Context, ty: TypeId) -> Option<Arc<[u64]>> {
    layout_and_offsets_for(Rules::of(&module.target), ctx, ty)?.1
}

/// The byte offset of each field of the struct `ty`, by position, or none when the type is not a struct or a field has no known size. The
/// fields of a packed struct are bits of one integer, at no byte offset (see [`bit_offsets_for`]).
pub fn field_offsets(module: &Module, ctx: &Context, ty: TypeId) -> Option<Vec<u64>> {
    field_offsets_cached(module, ctx, ty).map(|s| s.to_vec())
}

/// [`layout_for`] for the module's target.
pub fn layout_of(module: &Module, ctx: &Context, ty: TypeId) -> Option<TypeLayout> {
    layout_for(Rules::of(&module.target), ctx, ty)
}

/// [`bit_size_for`] for the module's target.
pub fn bit_size(module: &Module, ctx: &Context, ty: TypeId) -> Option<u64> {
    bit_size_for(Rules::of(&module.target), ctx, ty)
}

/// [`bit_offsets_for`] for the module's target.
pub fn bit_offsets(module: &Module, ctx: &Context, ty: TypeId) -> Option<Vec<u64>> {
    bit_offsets_for(Rules::of(&module.target), ctx, ty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::convert::run;
    use dark_lang_common::index::Index;

    /// The layout of the first function parameter's type in `src`, for x86-64 whatever the host (SystemZ's narrower alignments are
    /// `systemz_aligns_a_wide_integer_to_8_bytes`).
    fn of(src: &str) -> (Option<TypeLayout>, Option<Vec<u64>>) {
        use dark_lang_features::{cpu::CpuArch, os::OperatingSystem, target::TargetSpec, triple::TargetTriple};
        let mut c = run(&format!("func.func private @f({src})"));
        assert!(!c.has_error, "{}", c.diagnostics);
        c.module.target = TargetSpec::new(TargetTriple::new(CpuArch::X86_64, OperatingSystem::Linux));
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
    fn a_struct_is_cs_layout_unless_it_says_reorder() {
        // no word is C's: in the order written, a 0, b 8, c 16, d 20, 24 in all
        let (layout, offsets) = of("struct<a: i8, b: i64, c: i8, d: i32>");
        assert_eq!(
            (layout.map(|l| (l.size, l.align)), offsets),
            (Some((24, 8)), Some(vec![0, 8, 16, 20]))
        );
        // `reorder` places them by alignment: b 0, d 8, a 12, c 13, 16 in all; the order of the type is untouched
        let (layout, offsets) = of("struct<reorder, a: i8, b: i64, c: i8, d: i32>");
        assert_eq!(
            (layout.map(|l| (l.size, l.align)), offsets),
            (Some((16, 8)), Some(vec![12, 0, 13, 8]))
        );
        // a tuple is a struct, `!llvm.struct` is C's, and a tuple takes the words too
        assert_eq!(of("tuple<i8, i64, i8, i32>"), of("struct<0: i8, 1: i64, 2: i8, 3: i32>"));
        assert_eq!(of("!llvm.struct<(i8, i64, i8, i32)>").0.map(|l| l.size), Some(24));
        assert_eq!(of("tuple<reorder, i8, i64, i8, i32>").0.map(|l| l.size), Some(16));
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
    fn reorder_and_packed_fill_the_integer_widest_first() {
        let c = run("func.func private @f(struct<[reorder, packed], a: i3, b: i8, c: i5>)");
        assert!(!c.has_error, "{}", c.diagnostics);
        let f = c
            .module
            .ops
            .iter()
            .find(|(id, op)| c.module.get_string(op.name) == "func.func" && c.module.op(*id).sym_name.is_valid())
            .map(|(id, _)| id)
            .unwrap();
        let key = c.module.attr_key("function_type");
        let Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) = c.ctx.get_attr(c.module.op(f).attrs) else { panic!() };
        let (_, v) = items.iter().find(|(k, _)| *k == key).unwrap();
        let Some(crate::parser::ir::attr::AttrValue::Type(t, _)) = c.ctx.get_attr(*v) else { panic!() };
        let Some(Type::Func(sig)) = c.ctx.get_type(t.base()) else { panic!() };
        // b (8 bits) first, then c (5), then a (3): b at 0, c at 8, a at 13
        assert_eq!(bit_offsets(&c.module, &c.ctx, sig.inputs[0]), Some(vec![13, 0, 8]));
        // a word twice, or one that is not a layout word, is reported
        for bad in ["struct<[reorder, reorder], a: i8>", "struct<[c], a: i8>"] {
            let c = run(&format!("func.func private @f({bad})"));
            assert!(c.has_error, "{bad}");
        }
    }

    #[test]
    fn a_struct_pads_each_field_to_its_alignment_and_the_whole_to_the_largest() {
        let (l, o) = of("struct<a: i8, b: i32, c: i8>");
        assert_eq!(
            (l, o),
            (Some(TypeLayout { size: 12, align: 4 }), Some(vec![0, 4, 8]))
        );
        let (l, o) = of("struct<a: i32, b: i32>");
        assert_eq!(
            (l, o),
            (Some(TypeLayout { size: 8, align: 4 }), Some(vec![0, 4]))
        );
        let (l, o) = of("struct<a: i8, b: f64>");
        assert_eq!(
            (l, o),
            (Some(TypeLayout { size: 16, align: 8 }), Some(vec![0, 8]))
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
        let (layout, offsets) = of("struct<a: i8, b: i256, c: i32>");
        assert_eq!(
            (layout.map(|l| l.size), offsets),
            (Some(64), Some(vec![0, 16, 48]))
        );
    }

    #[test]
    fn a_type_info_record_is_forty_bytes_with_the_same_header_in_every_variant() {
        // each variant starts with the tag and the common fields, in the order written
        const COMMON: &str = "tag: i8, flags: i8, algn: i16, idx: i32, size: i64, name: i32, origin: i32";
        let header = vec![0, 1, 2, 4, 8, 16, 20];
        for (fields, tail, size) in [
            ("signed: i1, bits: i32, lanes: i32", vec![24, 28, 32], 40),
            ("format: i8, lanes: i32", vec![24, 28], 32),
            ("len: i64, elem: i32, form: i8", vec![24, 32, 36], 40),
            ("members_off: i32, members_len: i32, layout: i8, is_union: i1", vec![24, 28, 32, 33], 40),
        ] {
            let (layout, offsets) = of(&format!("struct<{COMMON}, {fields}>"));
            let want: Vec<u64> = header.iter().chain(&tail).copied().collect();
            assert_eq!((layout.map(|l| l.size), offsets), (Some(size), Some(want)), "{fields}");
        }
        // `reorder` moves the tag, which is why the variants of an enum are written without it
        let (_, offsets) = of(&format!("struct<reorder, {COMMON}, signed: i1, bits: i32, lanes: i32>"));
        assert_ne!(offsets.unwrap()[0], 0);
    }

    #[test]
    fn systemz_aligns_a_wide_integer_to_8_bytes() {
        let ctx = Context::new();
        let (i128, i256) = (ctx.intern_type(Type::Integer(128)), ctx.intern_type(Type::Integer(256)));
        let (most, systemz) = (Rules { pointer_width: 64, max_align: 16 }, Rules { pointer_width: 64, max_align: 8 });
        assert_eq!(layout_for(most, &ctx, i128), Some(TypeLayout { size: 16, align: 16 }));
        assert_eq!(layout_for(systemz, &ctx, i128), Some(TypeLayout { size: 16, align: 8 }));
        assert_eq!(layout_for(systemz, &ctx, i256), Some(TypeLayout { size: 32, align: 8 }));
    }

    #[test]
    fn a_fixed_vector_is_its_lanes_aligned_to_its_size_when_that_is_a_power_of_two() {
        assert_eq!(of("vector<4xi32>").0, Some(TypeLayout { size: 16, align: 16 }));
        assert_eq!(of("vector<2xi64>").0, Some(TypeLayout { size: 16, align: 16 }));
        assert_eq!(of("vector<2xi256>").0, Some(TypeLayout { size: 64, align: 64 }));
        assert_eq!(of("vector<2x4xf32>").0, Some(TypeLayout { size: 32, align: 32 }));
        // LLVM pads non-power-of-two fixed vectors to the next power of two (`vector<3xi32>` -> 16 bytes, align 16)
        assert_eq!(of("vector<3xi32>").0, Some(TypeLayout { size: 16, align: 16 }));
        assert_eq!(of("vector<3xi256>").0, Some(TypeLayout { size: 128, align: 128 }));
        // a scalable vector has no size until it runs
        assert_eq!(of("vector<[4]xi32>").0, None);
        // a vector in a struct sits at its alignment: a 0, v 16, 32 in all
        let (layout, offsets) = of("struct<a: i8, v: vector<4xi32>>");
        assert_eq!(
            (layout.map(|l| l.size), offsets),
            (Some(32), Some(vec![0, 16]))
        );
    }
}
