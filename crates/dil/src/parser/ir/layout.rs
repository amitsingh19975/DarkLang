//! The layout of a type in memory: its size, its alignment, and where the fields of an aggregate
//! are. The rules are those of C for a struct (fields in order, each at the next multiple of its
//! alignment, the whole padded to the largest alignment) and for a union (every field at 0, the size
//! of the largest padded to the largest alignment). Sizes are in bytes, for the module's target.

use super::{
    context::Context,
    ids::TypeId,
    module::Module,
    types::{AggKind, FloatKind, Type},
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

/// The layout of `ty`, or none for a type with no size known here (a function type, a vector, a
/// type that is unresolved, a generic parameter).
pub fn layout_of(module: &Module, ctx: &Context, ty: TypeId) -> Option<TypeLayout> {
    let word = u64::from(module.target.pointer_width() / 8);
    let scalar = |n: u64| Some(TypeLayout { size: n, align: n });
    match ctx.get_type(ty.base())?.clone() {
        Type::Integer(n) if (1..=128).contains(&n) => scalar(u64::from(n.div_ceil(8).next_power_of_two())),
        Type::Float(FloatKind::F16 | FloatKind::BF16) => scalar(2),
        Type::Float(FloatKind::F32) => scalar(4),
        Type::Float(FloatKind::F64) => scalar(8),
        Type::Index | Type::Ptr => scalar(word),
        // a memref in memory is its descriptor: two addresses, the offset, and a size and a stride a dimension
        Type::Memref { dims, .. } => Some(TypeLayout { size: word * (3 + 2 * dims.len() as u64), align: word }),
        Type::Unranked { memref: true, .. } => Some(TypeLayout { size: word * 2, align: word }),
        Type::Tuple(items) => {
            let layouts = items.iter().map(|t| layout_of(module, ctx, *t)).collect::<Option<Vec<_>>>()?;
            Some(struct_layout(&layouts).0)
        }
        Type::Aggregate { kind: AggKind::Struct, fields } => {
            let layouts = fields.iter().map(|f| layout_of(module, ctx, f.ty)).collect::<Option<Vec<_>>>()?;
            Some(struct_layout(&layouts).0)
        }
        Type::Aggregate { kind: AggKind::Union, fields } => {
            let layouts = fields.iter().map(|f| layout_of(module, ctx, f.ty)).collect::<Option<Vec<_>>>()?;
            let align = layouts.iter().map(|l| l.align).max().unwrap_or(1);
            let size = layouts.iter().map(|l| l.size).max().unwrap_or(0);
            Some(TypeLayout { size: round_up(size, align), align })
        }
        _ => None,
    }
}

/// The layout of a struct whose fields have `fields` layouts, and the offset of each field.
fn struct_layout(fields: &[TypeLayout]) -> (TypeLayout, Vec<u64>) {
    let mut at = 0;
    let mut align = 1;
    let mut offsets = Vec::with_capacity(fields.len());
    for f in fields {
        at = round_up(at, f.align);
        offsets.push(at);
        at += f.size;
        align = align.max(f.align);
    }
    (TypeLayout { size: round_up(at, align), align }, offsets)
}

/// The byte offset of each field of the aggregate `ty`, in the order they are declared (all 0 for
/// a union), or none when the type is not an aggregate or a field has no known size.
pub fn field_offsets(module: &Module, ctx: &Context, ty: TypeId) -> Option<Vec<u64>> {
    match ctx.get_type(ty.base())?.clone() {
        Type::Aggregate { kind: AggKind::Struct, fields } => {
            let layouts = fields.iter().map(|f| layout_of(module, ctx, f.ty)).collect::<Option<Vec<_>>>()?;
            Some(struct_layout(&layouts).1)
        }
        Type::Aggregate { kind: AggKind::Union, fields } => {
            fields.iter().map(|f| layout_of(module, ctx, f.ty)).collect::<Option<Vec<_>>>()?;
            Some(vec![0; fields.len()])
        }
        _ => None,
    }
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
        let f = c.module.ops.iter().find(|(id, op)| c.module.get_string(op.name) == "func.func" && c.module.op(*id).sym_name.is_valid()).map(|(id, _)| id).unwrap();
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
        let Some(Type::Func(sig)) = c.ctx.get_type(ty.base()) else { panic!("not a function") };
        let p = sig.inputs[0];
        (layout_of(&c.module, &c.ctx, p), field_offsets(&c.module, &c.ctx, p))
    }

    #[test]
    fn a_struct_pads_each_field_to_its_alignment_and_the_whole_to_the_largest() {
        let (l, o) = of("struct<a: i8, b: i32, c: i8>");
        assert_eq!((l, o), (Some(TypeLayout { size: 12, align: 4 }), Some(vec![0, 4, 8])));
        let (l, o) = of("struct<a: i32, b: i32>");
        assert_eq!((l, o), (Some(TypeLayout { size: 8, align: 4 }), Some(vec![0, 4])));
        let (l, o) = of("struct<a: i8, b: f64>");
        assert_eq!((l, o), (Some(TypeLayout { size: 16, align: 8 }), Some(vec![0, 8])));
    }

    #[test]
    fn a_union_puts_every_field_at_zero_and_is_as_big_as_the_largest() {
        let (l, o) = of("union<i: i8, f: f64, p: i32>");
        assert_eq!((l, o), (Some(TypeLayout { size: 8, align: 8 }), Some(vec![0, 0, 0])));
    }

    #[test]
    fn nested_aggregates_and_unsized_types() {
        let (l, _) = of("struct<a: i8, in: struct<x: i16, y: i8>>");
        assert_eq!(l, Some(TypeLayout { size: 6, align: 2 }));
        let (l, o) = of("memref<4xi32>");
        assert_eq!((l, o), (Some(TypeLayout { size: 8 * 5, align: 8 }), None));
        assert_eq!(of("(i32) -> i32").0, None);
    }
}
