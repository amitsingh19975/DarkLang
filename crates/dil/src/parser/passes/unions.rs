//! `lower-unions`: a union value is the bits of its largest field, or when they do not fit a register, its stack slot.
//!
//! The fields of a union share storage, so it has no fields to pass one by one (as a struct has). When every field is a
//! scalar (an integer, a float, `index` or a pointer) and the union is 1, 2, 4, 8 or 16 bytes, the union is the integer
//! of that many bits: it lives in a register, costs no memory, and passes through calls, returns and blocks as any
//! integer does. `union.make` widens the field's bits into it (a float is `arith.bitcast`, a pointer `llvm.ptrtoint`), and
//! `union.extract` narrows them out again (`arith.trunci` and the cast back). The fields are the low bits, as they are in
//! memory on a little endian target; on a big endian one a narrower field is the high bits (a shift away), because the
//! first bytes of the union are the most significant, so the bits read back as they would from memory.
//!
//! ```text
//! %u = union.make %x, f : union<i: i32, f: f32>   =>  %b = arith.bitcast %x : f32 to i32      (%u is %b, an i32)
//! %r = union.extract %u, i : union<i: i32, f: f32>=>  %u itself, an i32
//! ```
//!
//! A struct of scalars is a field too: each scalar goes where memory puts it. A union that does not fit (a field that is a
//! union or holds a buffer, or 3, 12 or more than 16 bytes) is a rank 0 `memref` of the union
//! instead, the stack slot that holds it (never the heap), and then everything that crosses a function or a block is a
//! `memref`, which the passes after this one already know how to pass.
//!
//! ```text
//! %u = union.make %x, i : union<i: i32, f: f32>          %s  = memref.alloca() : memref<union<i: i32, f: f32>>
//! %r = union.extract %u, f : union<i: i32, f: f32>   =>  %fi = memref.field %s, i     memref.store %x, %fi[]
//!                                                        %ff = memref.field %s, f     %r = memref.load %ff[]
//!
//! %v = llvm.load %p : !llvm.ptr -> union<…>                            a copy of the buffer at %p in a new slot (`memref.copy`)
//! llvm.store %u, %p : union<…>                            a copy of the slot to %p, !llvm.ptr
//! func.func @f(…) -> union<…>                        =>  func.func @f(%out: memref<union<…>>, …)   what it returns is
//! %u = func.call @f(…)                                   copied into %out; the caller makes the slot and passes it
//! ```
//!
//! A slot is made at the top of the function, so a loop does not grow the stack. A union value is never written once it is
//! made, so two names for one slot are safe. What this cannot do (a union value read from an array of unions, a union in a
//! struct) is reported (`E161`).

use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::errors::diganostic_error::NoLowering;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        layout::layout_of,
        loc::TokenSpanIndex,
        module::Module,
        op::Param,
        types::{AggKind, Type, TypeSig},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::{OpSpec, PatternSet, Rewriter, apply_patterns_once},
};

#[derive(Clone, Copy, Default)]
pub struct LowerUnionsPass;

/// A union with a parameter in it has no layout until it is specialized: it is left as it is (MLIR's `gen-specialize` gives it a slot, see
/// `doc/generics.md`).
fn is_union(ctx: &Context, ty: TypeId) -> bool {
    !crate::parser::ir::types::is_generic(ctx, ty) && matches!(
        ctx.get_type(ty.base()),
        Some(Type::Aggregate {
            kind: AggKind::Union,
            ..
        })
    )
}

fn has_union(ctx: &Context, ty: TypeId) -> bool {
    if crate::parser::ir::types::is_generic(ctx, ty) {
        return false;
    }
    match ctx.get_type(ty.base()) {
        Some(Type::Aggregate {
            kind: AggKind::Union,
            ..
        }) => true,
        Some(Type::Aggregate { fields, .. }) => fields.iter().any(|f| has_union(ctx, f.ty)),
        Some(Type::Memref { elem, .. }) => has_union(ctx, *elem),
        Some(Type::Func(sig)) => sig
            .inputs
            .iter()
            .chain(&sig.outputs)
            .any(|t| has_union(ctx, *t)),
        _ => false,
    }
}

/// Whether `ty` still holds a union where none can be after this pass: one that is a value, one in a struct, or in a buffer
/// of more than one. (The slot of a union, a rank 0 memref of it, is what a union became.)
fn unplaced(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Aggregate {
            kind: AggKind::Union,
            ..
        }) => true,
        Some(Type::Aggregate { fields, .. }) => fields.iter().any(|f| has_union(ctx, f.ty)),
        Some(Type::Memref { elem, dims, .. }) => {
            if is_union(ctx, *elem) {
                !dims.is_empty()
            } else {
                has_union(ctx, *elem)
            }
        }
        Some(Type::Func(sig)) => sig
            .inputs
            .iter()
            .chain(&sig.outputs)
            .any(|t| unplaced(ctx, *t)),
        _ => false,
    }
}

/// The slot type of a union: a memref of one.
fn slot(ctx: &Context, union: TypeId) -> TypeId {
    ctx.intern_type(Type::Memref {
        elem: union.base(),
        dims: Default::default(),
        attrs: AttrId::INVALID,
    })
}

/// The bits a scalar type is, when it is one a union can hold in a register.
fn scalar_bits(ctx: &Context, module: &Module, ty: TypeId) -> Option<u64> {
    match ctx.get_type(ty.base())? {
        Type::Integer(n) if (1..=128).contains(n) => Some(u64::from(*n)),
        Type::Float(
            crate::parser::ir::types::FloatKind::F16 | crate::parser::ir::types::FloatKind::BF16,
        ) => Some(16),
        Type::Float(crate::parser::ir::types::FloatKind::F32) => Some(32),
        Type::Float(crate::parser::ir::types::FloatKind::F64) => Some(64),
        Type::Index | Type::Ptr => Some(u64::from(module.target.pointer_width())),
        _ => None,
    }
}

/// The scalars `ty` is made of with the byte offset and size each has in memory: the type itself for a scalar, the leaves of
/// the fields for a struct (nested ones too). `None` for anything else (a union, a buffer).
fn leaves_of(
    ctx: &Context,
    module: &Module,
    ty: TypeId,
    base: u64,
    out: &mut Vec<(TypeId, u64, u64)>,
) -> Option<()> {
    // another union that fits a register is its integer
    if scalar_bits(ctx, module, ty).is_some() || register_form(ctx, module, ty).is_some() {
        out.push((ty, base, layout_of(module, ctx, ty)?.size));
        return Some(());
    }
    let Some(Type::Aggregate {
        kind: AggKind::Struct,
        fields,
        ..
    }) = ctx.get_type(ty.base()).cloned()
    else {
        return None;
    };
    let offsets = crate::parser::ir::layout::field_offsets(module, ctx, ty)?;
    for (f, o) in fields.iter().zip(offsets) {
        leaves_of(ctx, module, f.ty, base + o, out)?;
    }
    Some(())
}

/// Where a scalar of `size` bytes at byte `offset` sits in the integer of a union of `whole` bytes: its low bits shifted up by
/// `offset` bytes on a little endian target, and counted from the other end on a big endian one (the first byte of memory is the
/// most significant).
fn field_shift(little: bool, whole: u64, offset: u64, size: u64) -> u32 {
    (if little {
        offset
    } else {
        whole - offset - size
    } * 8) as u32
}

/// The integer a union is held as, when it fits a register: every field a scalar or a struct of them, and a size of 1, 2, 4, 8 or 16 bytes.
fn register_form(ctx: &Context, module: &Module, union: TypeId) -> Option<TypeId> {
    let Some(Type::Aggregate {
        kind: AggKind::Union,
        fields,
        ..
    }) = ctx.get_type(union.base())
    else {
        return None;
    };
    if fields.is_empty()
        || !fields
            .iter()
            .all(|f| leaves_of(ctx, module, f.ty, 0, &mut Vec::new()).is_some())
    {
        return None;
    }
    let size = layout_of(module, ctx, union)?.size;
    matches!(size, 1 | 2 | 4 | 8 | 16).then(|| ctx.intern_type(Type::Integer(size as u32 * 8)))
}

/// Every union type in `ty`.
fn collect(ctx: &Context, ty: TypeId, out: &mut Vec<TypeId>) {
    if crate::parser::ir::types::is_generic(ctx, ty) {
        return;
    }
    match ctx.get_type(ty.base()) {
        Some(Type::Aggregate {
            kind: AggKind::Union,
            fields,
            ..
        }) => {
            out.push(ty.base());
            for f in fields {
                collect(ctx, f.ty, out);
            }
        }
        Some(Type::Aggregate { fields, .. }) => {
            for f in fields {
                collect(ctx, f.ty, out);
            }
        }
        Some(Type::Memref { elem, .. }) => collect(ctx, *elem, out),
        Some(Type::Func(sig)) => {
            for t in sig.inputs.iter().chain(&sig.outputs) {
                collect(ctx, *t, out);
            }
        }
        _ => {}
    }
}

/// What each union type becomes: the integer it is held as, or its slot.
struct Conv {
    registers: AHashMap<TypeId, TypeId>,
}

impl Conv {
    fn is_slot(&self, ctx: &Context, ty: TypeId) -> bool {
        is_union(ctx, ty) && !self.registers.contains_key(&ty.base())
    }

    /// `ty` where a value sits inside something (a struct field, the element of a buffer): a union that fits a register is its
    /// integer there, which takes the room it did; one that does not stays what it is, and is reported.
    fn inside(&self, ctx: &Context, ty: TypeId) -> TypeId {
        let base = ty.base();
        let new = match ctx.get_type(base).cloned() {
            Some(Type::Aggregate {
                kind: AggKind::Union,
                ..
            }) => self.registers.get(&base).copied().unwrap_or(base),
            Some(Type::Aggregate { kind, fields, repr }) if has_union(ctx, base) => ctx
                .intern_type(Type::Aggregate {
                    kind,
                    fields: fields
                        .iter()
                        .map(|f| crate::parser::ir::types::Field {
                            name: f.name,
                            ty: self.inside(ctx, f.ty),
                        })
                        .collect(),
                    repr,
                }),
            Some(Type::Memref { elem, dims, attrs }) if has_union(ctx, base) => {
                ctx.intern_type(Type::Memref {
                    elem: self.inside(ctx, elem),
                    dims,
                    attrs,
                })
            }
            _ => base,
        };
        if ty.is_const() { new.with_const() } else { new }
    }

    fn convert(&self, ctx: &Context, ty: TypeId) -> TypeId {
        let base = ty.base();
        let new = match ctx.get_type(base).cloned() {
            Some(Type::Aggregate {
                kind: AggKind::Union,
                ..
            }) => self
                .registers
                .get(&base)
                .copied()
                .unwrap_or_else(|| slot(ctx, base)),
            Some(Type::Aggregate { .. } | Type::Memref { .. }) if has_union(ctx, base) => {
                self.inside(ctx, base)
            }
            Some(Type::Func(sig)) if has_union(ctx, base) => ctx.intern_type(Type::Func(TypeSig {
                inputs: sig.inputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                outputs: sig.outputs.iter().map(|t| self.convert(ctx, *t)).collect(),
            })),
            _ => base,
        };
        if ty.is_const() { new.with_const() } else { new }
    }

    fn convert_attr(&self, ctx: &Context, value: &AttrValue) -> Option<AttrValue> {
        match value {
            AttrValue::Type(ty, span) if has_union(ctx, *ty) => {
                Some(AttrValue::Type(self.convert(ctx, *ty), *span))
            }
            AttrValue::Typed { value, ty, span } if has_union(ctx, *ty) => Some(AttrValue::Typed {
                value: *value,
                ty: self.convert(ctx, *ty),
                span: *span,
            }),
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

/// A function that returns unions: which results are unions (they become leading parameters).
struct Plan {
    moved: Vec<usize>,
    old: TypeSig,
}

fn signature(ctx: &Context, module: &Module, f: OpId) -> Option<TypeSig> {
    let key = module.attr_key("function_type");
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(f).attrs)? else {
        return None;
    };
    let (_, v) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::Type(ty, _) = ctx.get_attr(*v)? else {
        return None;
    };
    match ctx.get_type(ty.base())? {
        Type::Func(sig) => Some(sig.clone()),
        _ => None,
    }
}

/// The first op of the entry block of the function holding `op`: where its slots are made.
fn entry_anchor(module: &Module, op: OpId) -> Option<OpId> {
    let mut block = module.op(op).parent;
    while block.is_valid() {
        let region = module.block(block).parent;
        let owner = module.region(region).parent;
        if module.get_string(module.op(owner).name) == "func.func" {
            let entry = *module.region(region).blocks.first()?;
            return module.block_ops(entry).next();
        }
        block = module.op(owner).parent;
    }
    None
}

impl Pass for LowerUnionsPass {
    fn name(&self) -> &'static str {
        "lower-unions"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        if !cx.module().values.iter().any(|(_, v)| has_union(ctx, v.ty)) {
            return Ok(());
        }
        // which unions are held as an integer
        let conv = {
            let module = cx.module();
            let mut found = Vec::new();
            for (_, v) in module.values.iter() {
                collect(ctx, v.ty, &mut found);
            }
            for (_, op) in module.ops.iter() {
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) {
                    for (_, v) in items {
                        if let Some(AttrValue::Type(t, _)) = ctx.get_attr(*v) {
                            collect(ctx, *t, &mut found);
                        }
                    }
                }
            }
            Conv {
                registers: found
                    .into_iter()
                    .filter_map(|u| register_form(ctx, module, u).map(|i| (u, i)))
                    .collect(),
            }
        };
        let (func, call, ret, generics) = {
            let m = cx.module();
            (
                m.intern_string("func.func"),
                m.intern_string("func.call"),
                m.intern_string("func.return"),
                m.keys.generics,
            )
        };
        // what changes, found before the editor holds the module
        let mut plans: AHashMap<OpId, Plan> = AHashMap::new();
        let mut by_name: AHashMap<IdentifierId, OpId> = AHashMap::new();
        let mut marked: Vec<OpId> = Vec::new();
        let mut attr_edits: Vec<(OpId, String, AttrId)> = Vec::new();
        {
            let module = cx.module();
            for op in ops_under(module, target) {
                let data = module.op(op);
                let name = module.get_string(data.name);
                if data.name == func {
                    let generic = matches!(ctx.get_attr(data.attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics));
                    if let Some(old) = signature(ctx, module, op).filter(|_| !generic) {
                        let moved: Vec<usize> = old
                            .outputs
                            .iter()
                            .enumerate()
                            .filter(|(_, t)| conv.is_slot(ctx, **t))
                            .map(|(i, _)| i)
                            .collect();
                        if !moved.is_empty() {
                            if data.sym_name.is_valid() {
                                by_name.insert(data.sym_name, op);
                            }
                            plans.insert(op, Plan { moved, old });
                        }
                    }
                }
                // a union read or written whole, in memory
                let value_ty = match name {
                    "llvm.load" | "memref.load" => {
                        data.results.first().map(|(v, _)| module.value(*v).ty)
                    }
                    "llvm.store" | "memref.store" => {
                        data.operands.first().map(|u| module.value(u.value).ty)
                    }
                    _ => None,
                };
                if value_ty.is_some_and(|t| is_union(ctx, t)) {
                    marked.push(op);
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
        {
            let mut ed = cx.edit()?;
            let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
            for &op in &marked {
                ed.set_attr(ctx, op, "union_value", unit);
            }
            ed.retype_values(&mut |ty| {
                if has_union(ctx, ty) {
                    conv.convert(ctx, ty)
                } else {
                    ty
                }
            });
            for (op, key, value) in attr_edits {
                ed.set_attr(ctx, op, &key, value);
            }

            // functions that return unions take a slot for each, in front of the other parameters
            let functions: Vec<OpId> = plans.keys().copied().collect();
            let mut slots: AHashMap<OpId, Vec<ValueId>> = AHashMap::new();
            for f in functions {
                let plan = &plans[&f];
                let sret: Vec<TypeId> = plan
                    .moved
                    .iter()
                    .map(|&i| conv.convert(ctx, plan.old.outputs[i]))
                    .collect();
                let inputs: Vec<TypeId> = sret
                    .iter()
                    .copied()
                    .chain(plan.old.inputs.iter().map(|&t| conv.convert(ctx, t)))
                    .collect();
                let outputs: Vec<TypeId> = plan
                    .old
                    .outputs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !plan.moved.contains(i))
                    .map(|(_, &t)| conv.convert(ctx, t))
                    .collect();
                let new_type = ctx.intern_type(Type::Func(TypeSig {
                    inputs: inputs.into_iter().collect(),
                    outputs: outputs.into_iter().collect(),
                }));
                let fty = ctx.intern_attr(AttrValue::Type(new_type, TokenSpanIndex::INVALID));
                ed.set_attr(ctx, f, "function_type", fty);
                if let Some(list) = list_of(ctx, ed.module(), f, "arg_attrs") {
                    let mut all =
                        vec![AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID); sret.len()];
                    all.extend(list);
                    ed.set_attr(
                        ctx,
                        f,
                        "arg_attrs",
                        ctx.intern_attr(AttrValue::List(all, TokenSpanIndex::INVALID)),
                    );
                }
                if let Some(list) = list_of(ctx, ed.module(), f, "res_attrs") {
                    let kept: Vec<AttrValue> = list
                        .into_iter()
                        .enumerate()
                        .filter(|(i, _)| !plan.moved.contains(i))
                        .map(|(_, a)| a)
                        .collect();
                    ed.set_attr(
                        ctx,
                        f,
                        "res_attrs",
                        ctx.intern_attr(AttrValue::List(kept, TokenSpanIndex::INVALID)),
                    );
                }
                let Some(&region) = ed.module().op(f).regions.first() else {
                    continue;
                };
                let Some(&entry) = ed.module().region(region).blocks.first() else {
                    continue;
                };
                let old_args: Vec<ValueId> = ed.module().block(entry).args.to_vec();
                let old_params: Vec<Param> = ed.module().region(region).params.clone();
                let mut params = Vec::new();
                let mut out_args = Vec::new();
                for &ty in &sret {
                    let arg = ed.add_block_arg(entry, ty);
                    params.push(Param {
                        value: arg,
                        value_span: TokenSpanIndex::INVALID,
                        ty,
                        ty_span: TokenSpanIndex::INVALID,
                        attrs: AttrId::INVALID,
                    });
                    out_args.push(arg);
                }
                for (i, &old) in old_args.iter().enumerate() {
                    let ty = ed.module().value(old).ty;
                    let arg = ed.add_block_arg(entry, ty);
                    ed.copy_name(old, arg);
                    ed.replace_all_uses(old, arg);
                    if let Some(p) = old_params.get(i) {
                        params.push(Param {
                            value: arg,
                            value_span: p.value_span,
                            ty,
                            ty_span: p.ty_span,
                            attrs: p.attrs,
                        });
                    }
                }
                for i in (0..old_args.len()).rev() {
                    ed.remove_block_arg(entry, i, &[]);
                }
                ed.set_region_params(region, params);
                slots.insert(f, out_args);
            }
            // what such a function returns is copied into the slots it was given
            for (&f, out_args) in &slots {
                let moved = plans[&f].moved.clone();
                let returns: Vec<OpId> = ops_under(ed.module(), f)
                    .into_iter()
                    .filter(|&o| ed.module().op(o).name == ret)
                    .collect();
                for r in returns {
                    let operands: Vec<ValueId> =
                        ed.module().op(r).operands.iter().map(|u| u.value).collect();
                    for (k, &i) in moved.iter().enumerate() {
                        if let (Some(&v), Some(&to)) = (operands.get(i), out_args.get(k)) {
                            ed.create_op_before(ctx, r, "memref.copy", &[v, to], &[], &[]);
                        }
                    }
                    let kept: Vec<ValueId> = operands
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !moved.contains(i))
                        .map(|(_, &v)| v)
                        .collect();
                    ed.set_operands(r, &kept);
                }
            }
            // and the caller makes the slots
            let calls: Vec<OpId> = ops_under(ed.module(), target)
                .into_iter()
                .filter(|&o| ed.module().op(o).name == call)
                .collect();
            for c in calls {
                let callee = match ctx.get_attr(ed.module().op(c).attrs) {
                    Some(AttrValue::Dict(items, _)) => {
                        let key = ed.module().attr_key("callee");
                        items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                            match ctx.get_attr(*v) {
                                Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
                                _ => None,
                            }
                        })
                    }
                    _ => None,
                };
                let Some(f) = callee.and_then(|n| by_name.get(&n)).copied() else {
                    continue;
                };
                let plan = &plans[&f];
                let old_results: Vec<ValueId> =
                    ed.module().op(c).results.iter().map(|(v, _)| *v).collect();
                if old_results.len() != plan.old.outputs.len() {
                    continue;
                }
                let anchor = entry_anchor(ed.module(), c).unwrap_or(c);
                let mut made: Vec<ValueId> = Vec::new();
                for &i in &plan.moved {
                    let ty = conv.convert(ctx, plan.old.outputs[i]);
                    let s = ed.create_op_before(ctx, anchor, "memref.alloca", &[], &[ty], &[]);
                    made.push(ed.module().op(s).results[0].0);
                }
                let mut operands = made.clone();
                operands.extend(ed.module().op(c).operands.iter().map(|u| u.value));
                let outputs: Vec<TypeId> = old_results
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !plan.moved.contains(i))
                    .map(|(_, &r)| ed.module().value(r).ty)
                    .collect();
                let attrs: Vec<(String, AttrId)> = match ctx.get_attr(ed.module().op(c).attrs) {
                    Some(AttrValue::Dict(items, _)) => items
                        .iter()
                        .map(|(k, v)| (ed.module().get_string(*k).to_owned(), *v))
                        .collect(),
                    _ => Vec::new(),
                };
                let attrs: Vec<(&str, AttrId)> =
                    attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
                let new = ed.create_op_before(ctx, c, "func.call", &operands, &outputs, &attrs);
                let mut fresh = ed
                    .module()
                    .op(new)
                    .results
                    .iter()
                    .map(|(v, _)| *v)
                    .collect::<Vec<_>>()
                    .into_iter();
                let mut slots_given = made.into_iter();
                for (i, &old) in old_results.iter().enumerate() {
                    let to = if plan.moved.contains(&i) {
                        slots_given.next()
                    } else {
                        fresh.next()
                    };
                    if let Some(to) = to {
                        ed.replace_all_uses(old, to);
                    }
                }
                ed.erase_op(c);
            }
        }

        let mut set = PatternSet::new();
        patterns(&mut set, cx.module().target.is_little_endian());
        apply_patterns_once(cx, target, set)?;

        // a union read whole from somewhere this does not know is left marked
        let module = cx.module();
        let key = module.attr_key("union_value");
        let left: Vec<OpId> = ops_under(module, target)
            .into_iter()
            .filter(|&o| matches!(ctx.get_attr(module.op(o).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key)))
            .collect();
        for &op in &left {
            cx.diagnostics().error_at(
                op,
                NoLowering::diag(module.get_string(module.op(op).name), "a buffer"),
            );
        }
        // a union that does not fit a register, inside a struct or a buffer: its slot cannot be a field
        let nested: Vec<OpId> = ops_under(module, target)
            .into_iter()
            .filter(|&o| {
                let d = module.op(o);
                d.operands
                    .iter()
                    .map(|u| module.value(u.value).ty)
                    .chain(d.results.iter().map(|(v, _)| module.value(*v).ty))
                    .any(|t| unplaced(ctx, t))
            })
            .collect();
        for &op in &nested {
            cx.diagnostics().error_at(op, NoLowering::diag(module.get_string(module.op(op).name), "a register or a slot (a union too big for a register cannot be inside a struct or a buffer)"));
        }
        if left.is_empty() && nested.is_empty() {
            Ok(())
        } else {
            Err(PassFailure)
        }
    }
}

fn list_of(ctx: &Context, module: &Module, f: OpId, key: &str) -> Option<Vec<AttrValue>> {
    let k = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(f).attrs)? else {
        return None;
    };
    let (_, v) = items.iter().find(|(kk, _)| *kk == k)?;
    match ctx.get_attr(*v)? {
        AttrValue::List(items, _) => Some(items.clone()),
        _ => None,
    }
}

fn field(rw: &Rewriter<'_, '_>, op: OpId) -> Option<String> {
    match rw.m().attr(op, "field")? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        _ => None,
    }
}

/// A view of the field `name` of the union slot `memref`, made before `anchor`.
fn view(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    memref: ValueId,
    name: &str,
    ty: TypeId,
) -> ValueId {
    let id = rw.module().intern_string(name);
    let attr = rw
        .ctx()
        .intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
    let result = rw.ctx().intern_type(Type::Memref {
        elem: ty,
        dims: Default::default(),
        attrs: AttrId::INVALID,
    });
    let made = rw.create_before(
        anchor,
        OpSpec::new("memref.field")
            .operand(memref)
            .result(result)
            .attr("field", attr),
    );
    rw.results(made)[0]
}

/// The address of the first element of `slot`, made before `before`.
fn address_of(rw: &mut Rewriter<'_, '_>, before: OpId, slot: ValueId) -> ValueId {
    let ptr = rw.ctx().intern_type(Type::Ptr);
    crate::parser::dialects::memref::address_of(rw, before, slot, ptr).expect("a slot is a memref")
}

/// A copy of `bytes` bytes from one address to another, made before `before`: a call of `@memcpy`, which the program declares as it does `@malloc`.
fn copy_bytes(rw: &mut Rewriter<'_, '_>, before: OpId, to: ValueId, from: ValueId, bytes: u64) {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i128::from(bytes));
    let inner = rw
        .ctx()
        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty: index,
        span: TokenSpanIndex::INVALID,
    });
    let count = rw.constant(before, typed, index);
    let name = rw.module().intern_ident("memcpy");
    let callee = rw.ctx().intern_attr(AttrValue::SymbolRef(
        smallvec::smallvec![name],
        TokenSpanIndex::INVALID,
    ));
    rw.create_before(
        before,
        OpSpec::new("func.call")
            .operands(&[to, from, count])
            .attr("callee", callee),
    );
}

/// A slot for a value of type `ty`, at the top of the function holding `op`.
fn new_slot(rw: &mut Rewriter<'_, '_>, op: OpId, ty: TypeId) -> ValueId {
    let anchor = entry_anchor(rw.module(), op).unwrap_or(op);
    let made = rw.create_before(anchor, OpSpec::new("memref.alloca").result(ty));
    rw.results(made)[0]
}

fn marked(rw: &Rewriter<'_, '_>, op: OpId) -> bool {
    rw.m().attr(op, "union_value").is_some()
}

/// `x` as an integer of its own width (a float's bits, a pointer's address), made before `anchor`.
pub(super) fn to_bits(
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
pub(super) fn from_bits(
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
pub(super) fn int_constant(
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

/// The scalar values a value of `ty` is made of, in the order of `leaves_of` (a struct is taken apart with `struct.unpack`).
fn leaf_values(rw: &mut Rewriter<'_, '_>, anchor: OpId, v: ValueId) -> Option<Vec<ValueId>> {
    let ty = rw.module().value(v).ty;
    let Some(Type::Aggregate {
        kind: AggKind::Struct,
        fields,
        ..
    }) = rw.ctx().get_type(ty.base()).cloned()
    else {
        return Some(vec![v]);
    };
    let types: Vec<TypeId> = fields.iter().map(|f| f.ty).collect();
    let unpack = types
        .iter()
        .fold(OpSpec::new("struct.unpack").operand(v), |spec, t| {
            spec.result(*t)
        });
    let unpacked = rw.create_before(anchor, unpack);
    let parts: Vec<ValueId> = rw.results(unpacked).to_vec();
    let mut out = Vec::new();
    for p in parts {
        out.extend(leaf_values(rw, anchor, p)?);
    }
    Some(out)
}

/// The field of type `ty` that starts at byte `base` of the union integer `u` of `whole` bytes: a scalar is shifted down and
/// narrowed, a struct is made of its fields taken the same way.
fn take_field(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    u: ValueId,
    whole: u64,
    little: bool,
    ty: TypeId,
    base: u64,
) -> Option<ValueId> {
    let int_ty = rw.module().value(u).ty;
    let n = rw.ctx().get_type(int_ty.base())?.int_bits()?;
    // (a field that is a union in a register is already its integer)
    if let Some(bits) = scalar_bits(rw.ctx(), rw.module(), ty) {
        let size = layout_of(rw.module(), rw.ctx(), ty)?.size;
        let by = field_shift(little, whole, base, size);
        let shifted = if by > 0 {
            let amount = int_constant(rw, op, int_ty, i128::from(by));
            let made = rw.create_before(
                op,
                OpSpec::new("arith.shrui")
                    .operands(&[u, amount])
                    .result(int_ty),
            );
            rw.results(made)[0]
        } else {
            u
        };
        let width = bits as u32;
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
        return from_bits(rw, op, narrow, ty);
    }
    let Some(Type::Aggregate {
        kind: AggKind::Struct,
        fields,
        ..
    }) = rw.ctx().get_type(ty.base()).cloned()
    else {
        return None;
    };
    let offsets = crate::parser::ir::layout::field_offsets(rw.module(), rw.ctx(), ty)?;
    let mut parts = Vec::new();
    for (f, o) in fields.iter().zip(offsets) {
        parts.push(take_field(rw, op, u, whole, little, f.ty, base + o)?);
    }
    let made = rw.create_before(op, OpSpec::new("struct.make").operands(&parts).result(ty));
    Some(rw.results(made)[0])
}

/// `little`: memory holds the least significant byte first, so a field that is narrower than the union is its low bits;
/// on a big endian target it is the high bits (the first bytes), as the same bytes read as the smaller field are.
fn patterns(set: &mut PatternSet, little: bool) {
    // %u = union.make %x, f
    set.on("union.make").named("union-make").run(move |rw, op| {
        let name = field(rw, op)?;
        let x = rw.m().operand(op, 0)?;
        let [result] = rw.results(op)[..] else {
            return None;
        };
        let ty = rw.module().value(result).ty;
        if crate::parser::ir::types::is_generic(rw.ctx(), ty) {
            return None;
        }
        // held as an integer: the bits of the field (of each scalar in it), widened and put where memory puts them
        if let Some(Type::Integer(n)) = rw.ctx().get_type(ty.base()).cloned() {
            let whole = u64::from(n / 8);
            let x_ty = rw.module().value(x).ty;
            let mut shape = Vec::new();
            leaves_of(rw.ctx(), rw.module(), x_ty, 0, &mut shape)?;
            let values = leaf_values(rw, op, x)?;
            if values.len() != shape.len() {
                return None;
            }
            let mut acc: Option<ValueId> = None;
            for (v, (_, offset, size)) in values.into_iter().zip(shape) {
                let (bits, width) = to_bits(rw, op, v)?;
                let wide = if width < n {
                    let made =
                        rw.create_before(op, OpSpec::new("arith.extui").operand(bits).result(ty));
                    rw.results(made)[0]
                } else {
                    bits
                };
                let by = field_shift(little, whole, offset, size);
                let placed = if by > 0 {
                    let amount = int_constant(rw, op, ty, i128::from(by));
                    let made = rw.create_before(
                        op,
                        OpSpec::new("arith.shli")
                            .operands(&[wide, amount])
                            .result(ty),
                    );
                    rw.results(made)[0]
                } else {
                    wide
                };
                acc = Some(match acc {
                    None => placed,
                    Some(all) => {
                        let made = rw.create_before(
                            op,
                            OpSpec::new("arith.ori").operands(&[all, placed]).result(ty),
                        );
                        rw.results(made)[0]
                    }
                });
            }
            return rw.replace(op, &[acc?]);
        }
        let s = new_slot(rw, op, ty);
        let to = view(rw, op, s, &name, rw.module().value(x).ty);
        rw.create_before(op, OpSpec::new("memref.store").operands(&[x, to]));
        rw.replace(op, &[s])
    });
    // %x = union.extract %u, f
    set.on("union.extract")
        .named("union-extract")
        .run(move |rw, op| {
            let name = field(rw, op)?;
            let u = rw.m().operand(op, 0)?;
            let [result] = rw.results(op)[..] else {
                return None;
            };
            let ty = rw.module().value(result).ty;
            if crate::parser::ir::types::is_generic(rw.ctx(), rw.module().value(u).ty) {
                return None;
            }
            if let Some(Type::Integer(n)) =
                rw.ctx().get_type(rw.module().value(u).ty.base()).cloned()
            {
                // the bits of the integer where the field is, as the field
                let value = take_field(rw, op, u, u64::from(n / 8), little, ty, 0)?;
                return rw.replace(op, &[value]);
            }
            let from = view(rw, op, u, &name, ty);
            let load = rw.create_before(op, OpSpec::new("memref.load").operand(from).result(ty));
            let value = rw.results(load)[0];
            rw.replace(op, &[value])
        });
    // a union read whole from memory: held as an integer it is an integer load; a slot gets a copy of what is there
    for name in ["llvm.load", "memref.load"] {
        set.on(name).named("union-load").run(move |rw, op| {
            if !marked(rw, op) {
                return None;
            }
            let operands: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let [result] = rw.results(op)[..] else {
                return None;
            };
            let ty = rw.module().value(result).ty;
            let in_register = matches!(rw.ctx().get_type(ty.base()), Some(Type::Integer(_)));
            if in_register {
                // the element of the buffer is the integer now: a load as it was
                return rw.modify(op, |m| m.remove_attr("union_value"));
            }
            let [from] = operands[..] else { return None };
            let is_ptr = rw.m().name(op) == "llvm.load";
            let copy = new_slot(rw, op, ty);
            if is_ptr {
                // the bytes behind the address go to the slot
                let bytes = layout_of(rw.module(), rw.ctx(), ty)?.size;
                let to = address_of(rw, op, copy);
                copy_bytes(rw, op, to, from, bytes);
            } else {
                rw.create_before(op, OpSpec::new("memref.copy").operands(&[from, copy]));
            }
            rw.replace(op, &[copy])
        });
    }
    // and one written whole
    for name in ["llvm.store", "memref.store"] {
        set.on(name).named("union-store").run(move |rw, op| {
            if !marked(rw, op) {
                return None;
            }
            let operands: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let Some(&u) = operands.first() else {
                return None;
            };
            let ty = rw.module().value(u).ty;
            let in_register = matches!(rw.ctx().get_type(ty.base()), Some(Type::Integer(_)));
            if in_register {
                return rw.modify(op, |m| m.remove_attr("union_value"));
            }
            let [_, to] = operands[..] else { return None };
            let is_ptr = rw.m().name(op) == "llvm.store";
            if is_ptr {
                // the slot's bytes go behind the address: as many as the union holds. By now `u` is the slot, a `memref`, whose own size
                // is its descriptor (24 bytes), so the union is the element of its type
                let union = match rw.ctx().get_type(ty.base()) {
                    Some(Type::Memref { elem, .. }) => *elem,
                    _ => ty,
                };
                let bytes = layout_of(rw.module(), rw.ctx(), union)?.size;
                let from = address_of(rw, op, u);
                copy_bytes(rw, op, to, from, bytes);
            } else {
                rw.create_before(op, OpSpec::new("memref.copy").operands(&[u, to]));
            }
            rw.erase(op)
        });
    }
}
