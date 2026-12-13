//! `lower-packed`: a packed struct is one integer, and its fields are bits of it.
//!
//! As in Zig, `struct<packed, a: i3, b: i5>` is an integer of as many bits as its fields hold (here an `i8`) with the first
//! field in the least significant bits, on every target. That is a position in an integer, not in memory, so it does not
//! change with the byte order: stored, the integer is laid out as the target lays out any integer.
//!
//! ```text
//! %s = struct.make %a, %b : struct<packed, a: i3, b: i5>       %s = (zext %a) | (zext %b << 3)
//! %x = struct.extract %s, b : struct<packed, a: i3, b: i5>     %x = trunc (%s >> 3)
//! %t = struct.insert %y into %s, a                             %t = (%s ^ (%s & mask)) | (zext %y)
//! ```
//!
//! Floats and pointers go in as their bits (`arith.bitcast`, `llvm.ptrtoint`), a field that is a packed struct as its integer,
//! and every value, parameter, result, block argument and `memref` element of the type becomes the integer. A field of one
//! is not an address, so `memref.field` and `llvm.getelementptr` of a packed struct are reported.

use ahash::AHashMap;
use dark_lang_diagnostics::errors::diganostic_error::NoLowering;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        layout::{bit_offsets, bit_size},
        loc::TokenSpanIndex,
        types::{StructLayout, Type, TypeSig},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::{OpSpec, PatternSet, Rewriter, apply_patterns_once},
};


#[derive(Clone, Copy, Default)]
pub struct LowerPackedPass;

/// A packed struct with a parameter in it has no bits until it is specialized: it is left as it is (MLIR's `gen-specialize` asks DIL's rule
/// for it then, see `doc/generics.md`).
fn is_packed(ctx: &Context, ty: TypeId) -> bool {
    !crate::parser::ir::types::is_generic(ctx, ty) && matches!(
        ctx.get_type(ty.base()),
        Some(Type::Struct { layout, .. }) if layout.contains(StructLayout::PACKED)
    )
}

fn has_packed(ctx: &Context, ty: TypeId) -> bool {
    if crate::parser::ir::types::is_generic(ctx, ty) {
        return false;
    }
    match ctx.get_type(ty.base()) {
        Some(Type::Struct { layout, .. }) if layout.contains(StructLayout::PACKED) => true,
        Some(Type::Struct { fields, .. }) => fields.iter().any(|f| has_packed(ctx, f.ty)),
        Some(Type::Func(sig)) => sig
            .inputs
            .iter()
            .chain(&sig.outputs)
            .any(|t| has_packed(ctx, *t)),
        Some(Type::Memref { elem, .. }) => has_packed(ctx, *elem),
        _ => false,
    }
}

/// Every packed struct type in `ty` (deduplicated via `seen`).
fn collect(ctx: &Context, ty: TypeId, seen: &mut ahash::AHashSet<TypeId>, out: &mut Vec<TypeId>) {
    let base = ty.base();
    if !seen.insert(base) || crate::parser::ir::types::is_generic(ctx, base) {
        return;
    }
    match ctx.get_type(base) {
        Some(Type::Struct { layout, .. }) if layout.contains(StructLayout::PACKED) => out.push(base),
        Some(Type::Struct { fields, .. }) => {
            for f in fields {
                collect(ctx, f.ty, seen, out);
            }
        }
        Some(Type::Func(sig)) => {
            for t in sig.inputs.iter().chain(&sig.outputs) {
                collect(ctx, *t, seen, out);
            }
        }
        Some(Type::Memref { elem, .. }) => collect(ctx, *elem, seen, out),
        _ => {}
    }
}

struct Conv {
    integers: AHashMap<TypeId, TypeId>,
}

impl Conv {
    fn convert(&self, ctx: &Context, ty: TypeId) -> TypeId {
        let base = ty.base();
        let new = match ctx.get_type(base).cloned() {
            Some(Type::Struct { layout, .. }) if layout.contains(StructLayout::PACKED) => self.integers.get(&base).copied().unwrap_or(base),
            Some(Type::Struct { fields, layout }) if has_packed(ctx, base) => ctx
                .intern_type(Type::Struct {
                    fields: fields
                        .iter()
                        .map(|f| crate::parser::ir::types::Field {
                            name: f.name,
                            ty: self.convert(ctx, f.ty),
                        })
                        .collect(),
                    layout,
                }),
            Some(Type::Func(sig)) if has_packed(ctx, base) => {
                ctx.intern_type(Type::Func(TypeSig {
                    inputs: sig.inputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                    outputs: sig.outputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                }))
            }
            Some(Type::Memref { elem, dims, attrs }) if has_packed(ctx, base) => {
                ctx.intern_type(Type::Memref {
                    elem: self.convert(ctx, elem),
                    dims,
                    attrs,
                })
            }
            _ => base,
        };
        if ty.is_const() { new.with_const() } else { new }
    }

    fn convert_attr(&self, ctx: &Context, value: &AttrValue) -> Option<AttrValue> {
        match value {
            AttrValue::Type(ty, span) if has_packed(ctx, *ty) => {
                Some(AttrValue::Type(self.convert(ctx, *ty), *span))
            }
            AttrValue::Typed { value, ty, span } if has_packed(ctx, *ty) => {
                Some(AttrValue::Typed {
                    value: *value,
                    ty: self.convert(ctx, *ty),
                    span: *span,
                })
            }
            AttrValue::List(items, span) => {
                let converted: Vec<Option<AttrValue>> =
                    items.iter().map(|i| self.convert_attr(ctx, i)).collect();
                if converted.iter().all(Option::is_none) {
                    return None;
                }
                Some(AttrValue::List(
                    converted
                        .into_iter()
                        .zip(items)
                        .map(|(c, old)| c.unwrap_or_else(|| old.clone()))
                        .collect(),
                    *span,
                ))
            }
            _ => None,
        }
    }
}

impl Pass for LowerPackedPass {
    fn name(&self) -> &'static str {
        "lower-packed"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        // which types, and how each field of the ops on them sits in the integer: found before the editor holds the module
        let mut seen = ahash::AHashSet::new();
        let mut found = Vec::new();
        for (_, v) in cx.module().values.iter() {
            collect(ctx, v.ty, &mut seen, &mut found);
        }
        for (_, op) in cx.module().ops.iter() {
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) {
                for (_, v) in items {
                    if let Some(AttrValue::Type(t, _)) = ctx.get_attr(*v) {
                        collect(ctx, *t, &mut seen, &mut found);
                    }
                }
            }
        }
        if found.is_empty() {
            return Ok(());
        }
        let mut conv = Conv {
            integers: AHashMap::new(),
        };
        {
            let module = cx.module();
            for &t in &found {
                // (one over 128 bits was refused where it was written)
                if let Some(bits) = bit_size(module, ctx, t).filter(|b| (1..=128).contains(b)) {
                    conv.integers
                        .insert(t, ctx.intern_type(Type::Integer(bits as u32)));
                }
            }
        }
        let mut notes: Vec<(OpId, &'static str, Vec<AttrValue>)> = Vec::new();
        let mut attr_edits: Vec<(OpId, String, AttrId)> = Vec::new();
        let mut views: Vec<OpId> = Vec::new();
        {
            let module = cx.module();
            for op in ops_under(module, target) {
                let data = module.op(op);
                let name = module.get_string(data.name);
                let int = |n: u64| {
                    AttrValue::Int(module.intern_int(i128::from(n)), TokenSpanIndex::INVALID)
                };
                // the struct the op works on
                let aggregate = match name {
                    "struct.make" | "struct.insert" => {
                        data.results.first().map(|(v, _)| module.value(*v).ty)
                    }
                    "struct.extract" | "struct.unpack" => {
                        data.operands.first().map(|u| module.value(u.value).ty)
                    }
                    "memref.field" | "llvm.getelementptr" => {
                        let ty = data.operands.first().map(|u| module.value(u.value).ty);
                        if ty.is_some_and(|t| has_packed(ctx, t)) && name == "memref.field" {
                            views.push(op);
                        }
                        None
                    }
                    _ => None,
                };
                if let Some(t) = aggregate
                    .filter(|t| is_packed(ctx, *t) && conv.integers.contains_key(&t.base()))
                {
                    let Some(Type::Struct { fields, .. }) = ctx.get_type(t.base()).cloned()
                    else {
                        continue;
                    };
                    let (Some(offsets), true) = (bit_offsets(module, ctx, t), true) else {
                        continue;
                    };
                    let widths: Vec<u64> = fields
                        .iter()
                        .map(|f| bit_size(module, ctx, f.ty).unwrap_or(0))
                        .collect();
                    let mut list = Vec::new();
                    match name {
                        "struct.make" | "struct.unpack" => {
                            for (o, w) in offsets.iter().zip(&widths) {
                                list.push(int(*o));
                                list.push(int(*w));
                            }
                        }
                        _ => {
                            let wanted = match ctx.get_attr(data.attrs) {
                                Some(AttrValue::Dict(items, _)) => {
                                    let key = module.attr_key("field");
                                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                                        match ctx.get_attr(*v) {
                                            Some(AttrValue::Str(id, _)) => {
                                                Some(module.get_string(*id).to_owned())
                                            }
                                            _ => None,
                                        }
                                    })
                                }
                                _ => None,
                            };
                            let at = wanted
                                .and_then(|w| ctx.get_type(t.base())?.field_index(module, &w));
                            if let Some(at) = at {
                                list.push(int(offsets[at]));
                                list.push(int(widths[at]));
                            }
                        }
                    }
                    notes.push((op, "packed_fields", list));
                }
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) {
                    for (key, value) in items {
                        if let Some(new) = ctx
                            .get_attr(*value)
                            .and_then(|old| conv.convert_attr(ctx, old))
                        {
                            attr_edits.push((
                                op,
                                module.get_string(*key).to_owned(),
                                ctx.intern_attr(new),
                            ));
                        }
                    }
                }
            }
        }
        let mut broken = false;
        for &view in &views {
            cx.diagnostics().error_at(
                view,
                NoLowering::diag(
                    "memref.field",
                    "an address (a field of a packed struct is bits of an integer)",
                ),
            );
            broken = true;
        }
        if broken {
            return Err(PassFailure);
        }
        {
            let mut ed = cx.edit()?;
            for (op, key, list) in notes {
                let attr = ctx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
                ed.set_attr(ctx, op, key, attr);
            }
            ed.retype_values(&mut |ty| {
                if has_packed(ctx, ty) {
                    conv.convert(ctx, ty)
                } else {
                    ty
                }
            });
            for (op, key, value) in attr_edits {
                ed.set_attr(ctx, op, &key, value);
            }
        }
        let mut set = PatternSet::new();
        patterns(&mut set);
        apply_patterns_once(cx, target, set)?;
        Ok(())
    }
}

/// The offsets and widths an op was marked with.
fn marks(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Vec<(u32, u32)>> {
    let AttrValue::List(items, _) = rw.m().attr(op, "packed_fields")?.clone() else {
        return None;
    };
    let ints: Vec<u32> = items
        .iter()
        .map(|a| match a {
            AttrValue::Int(id, _) => rw.module().get_int(*id).and_then(|n| u32::try_from(n).ok()),
            _ => None,
        })
        .collect::<Option<_>>()?;
    Some(
        ints.chunks(2)
            .filter_map(|c| match c {
                [o, w] => Some((*o, *w)),
                _ => None,
            })
            .collect(),
    )
}

fn bits_of(rw: &Rewriter<'_, '_>, v: ValueId) -> u32 {
    rw.ctx()
        .get_type(rw.module().value(v).ty.base())
        .and_then(|t| t.int_bits())
        .unwrap_or(0)
}

/// The field at `offset` of `width` bits in the integer `u`, as a value of type `ty`.
fn take(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    u: ValueId,
    offset: u32,
    width: u32,
    ty: TypeId,
) -> Option<ValueId> {
    let int_ty = rw.module().value(u).ty;
    let n = bits_of(rw, u);
    let shifted = if offset > 0 {
        let by = int_constant(rw, op, int_ty, i128::from(offset));
        let made = rw.create_before(
            op,
            OpSpec::new("arith.shrui").operands(&[u, by]).result(int_ty),
        );
        rw.results(made)[0]
    } else {
        u
    };
    let narrow = if width < n {
        let small = rw.ctx().intern_type(Type::Integer(width));
        let made = rw.create_before(
            op,
            OpSpec::new("arith.trunci").operand(shifted).result(small),
        );
        rw.results(made)[0]
    } else {
        shifted
    };
    from_bits(rw, op, narrow, ty)
}

/// `x` as bits at `offset` in an integer of type `int_ty`, the rest zero.
fn put(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    x: ValueId,
    offset: u32,
    int_ty: TypeId,
) -> Option<ValueId> {
    let (bits, width) = to_bits(rw, op, x)?;
    let n = rw.ctx().get_type(int_ty.base())?.int_bits()?;
    let wide = if width < n {
        let made = rw.create_before(op, OpSpec::new("arith.extui").operand(bits).result(int_ty));
        rw.results(made)[0]
    } else {
        bits
    };
    if offset == 0 {
        return Some(wide);
    }
    let by = int_constant(rw, op, int_ty, i128::from(offset));
    let made = rw.create_before(
        op,
        OpSpec::new("arith.shli")
            .operands(&[wide, by])
            .result(int_ty),
    );
    Some(rw.results(made)[0])
}

fn patterns(set: &mut PatternSet) {
    set.on("struct.make").named("packed-make").run(|rw, op| {
        let fields = marks(rw, op)?;
        let [result] = rw.results(op)[..] else {
            return None;
        };
        let int_ty = rw.module().value(result).ty;
        let values: Vec<ValueId> = rw
            .module()
            .op(op)
            .operands
            .iter()
            .map(|u| u.value)
            .collect();
        if values.len() != fields.len() || values.is_empty() {
            return None;
        }
        let mut acc: Option<ValueId> = None;
        for (&x, &(offset, _)) in values.iter().zip(&fields) {
            let piece = put(rw, op, x, offset, int_ty)?;
            acc = Some(match acc {
                None => piece,
                Some(all) => {
                    let made = rw.create_before(
                        op,
                        OpSpec::new("arith.ori")
                            .operands(&[all, piece])
                            .result(int_ty),
                    );
                    rw.results(made)[0]
                }
            });
        }
        rw.replace(op, &[acc?])
    });
    set.on("struct.extract")
        .named("packed-extract")
        .run(|rw, op| {
            let [(offset, width)] = marks(rw, op)?[..] else {
                return None;
            };
            let u = rw.m().operand(op, 0)?;
            let [result] = rw.results(op)[..] else {
                return None;
            };
            let ty = rw.module().value(result).ty;
            let value = take(rw, op, u, offset, width, ty)?;
            rw.replace(op, &[value])
        });
    set.on("struct.unpack")
        .named("packed-unpack")
        .run(|rw, op| {
            let fields = marks(rw, op)?;
            let u = rw.m().operand(op, 0)?;
            let results = rw.results(op);
            if results.len() != fields.len() {
                return None;
            }
            let mut out = Vec::new();
            for (&r, &(offset, width)) in results.iter().zip(&fields) {
                let ty = rw.module().value(r).ty;
                out.push(take(rw, op, u, offset, width, ty)?);
            }
            rw.replace(op, &out)
        });
    // `struct.insert %x into %s, f`: the field's bits cleared, then the new ones in
    set.on("struct.insert")
        .named("packed-insert")
        .run(|rw, op| {
            let [(offset, width)] = marks(rw, op)?[..] else {
                return None;
            };
            let [x, s] = rw.operands::<2>(op)?;
            let int_ty = rw.module().value(s).ty;
            let n = bits_of(rw, s);
            let mask = if width >= 128 {
                -1i128
            } else {
                ((1i128 << width) - 1) << offset
            };
            let _ = n;
            let m = int_constant(rw, op, int_ty, mask);
            let held = rw.create_before(
                op,
                OpSpec::new("arith.andi").operands(&[s, m]).result(int_ty),
            );
            let held = rw.results(held)[0];
            let cleared = rw.create_before(
                op,
                OpSpec::new("arith.xori")
                    .operands(&[s, held])
                    .result(int_ty),
            );
            let cleared = rw.results(cleared)[0];
            let piece = put(rw, op, x, offset, int_ty)?;
            let joined = rw.create_before(
                op,
                OpSpec::new("arith.ori")
                    .operands(&[cleared, piece])
                    .result(int_ty),
            );
            let joined = rw.results(joined)[0];
            rw.replace(op, &[joined])
        });
}

/// `x` as an integer of its own width (a float's bits, a pointer's address), made before `anchor`.
fn to_bits(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    x: ValueId,
) -> Option<(ValueId, u32)> {
    let ty = rw.module().value(x).ty;
    let (kind, width) = match rw.ctx().get_type(ty.base())? {
        Type::Integer(n) => ("", *n),
        Type::Float(
            crate::parser::ir::types::FloatKind::F16 | crate::parser::ir::types::FloatKind::BF16,
        ) => ("arith.bitcast", 16),
        Type::Float(crate::parser::ir::types::FloatKind::F32) => ("arith.bitcast", 32),
        Type::Float(crate::parser::ir::types::FloatKind::F64) => ("arith.bitcast", 64),
        Type::Ptr => ("llvm.ptrtoint", 64),
        Type::Index => ("arith.index_castui", 64),
        _ => return None,
    };
    if kind.is_empty() {
        return Some((x, width));
    }
    let int = rw.ctx().intern_type(Type::Integer(width));
    let made = rw.create_before(
        anchor,
        OpSpec::new(match kind {
            "arith.bitcast" => "arith.bitcast",
            "llvm.ptrtoint" => "llvm.ptrtoint",
            _ => "arith.index_castui",
        })
        .operand(x)
        .result(int),
    );
    Some((rw.results(made)[0], width))
}

/// An integer of `width` bits as a value of `ty`, made before `anchor`.
fn from_bits(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    bits: ValueId,
    ty: TypeId,
) -> Option<ValueId> {
    let kind = match rw.ctx().get_type(ty.base())? {
        Type::Integer(_) => return Some(bits),
        Type::Float(_) => "arith.bitcast",
        Type::Ptr => "llvm.inttoptr",
        Type::Index => "arith.index_castui",
        _ => return None,
    };
    let made = rw.create_before(anchor, OpSpec::new(kind).operand(bits).result(ty));
    Some(rw.results(made)[0])
}

/// The integer `n` in the type `ty`, made before `anchor`.
fn int_constant(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    ty: TypeId,
    n: i128,
) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw
        .ctx()
        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    rw.constant(anchor, typed, ty)
}
