//! `lower-unions`: a union is its storage, as in Rust.
//!
//! A union has one layout (`layout_of`: as large and as aligned as its largest field, every field at offset 0) and one form, its storage
//! (`layout::union_storage_for`): an integer when it is as large as its alignment of 1, 2, 4, 8 or 16 bytes, else that many integers of its
//! alignment. Every value, parameter, result, block argument, field and buffer element of a union type becomes the storage, so a union crosses
//! a call or sits in a struct as any value does, and nothing about a function's signature changes. A field is read and written through memory,
//! as Rust does: `union.make` stores the field in a slot of the storage's size and loads the storage back, `union.extract` stores the storage
//! and loads the field. The byte order is the memory's own, so nothing here depends on it; LLVM's SROA makes the slot of a small union the bit
//! operations, and the VM runs the loads and stores.
//!
//! ```text
//! %u = union.make %x, f : union<i: i32, f: f32>      %s = llvm.alloca %one x i32       (at the entry: a loop does not grow the stack)
//!                                                =>  llvm.store %x, %s : f32           %u = llvm.load %s : !llvm.ptr -> i32
//! %r = union.extract %u, i : union<i: i32, f: f32>   llvm.store %u, %t : i32            %r = llvm.load %t : !llvm.ptr -> i32
//! ```
//!
//! A union with a parameter in it has no layout until it is specialized: it is left as it is (`gen-specialize` asks the same rule then).

use ahash::AHashMap;
use dark_lang_diagnostics::errors::diganostic_error::NoLowering;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        layout::union_storage_for,
        loc::TokenSpanIndex,
        module::Module,
        types::{AggKind, Field, Type, TypeSig},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::{OpSpec, PatternSet, Rewriter, apply_patterns_once},
};

#[derive(Clone, Copy, Default)]
pub struct LowerUnionsPass;

/// Whether `ty` holds a union this pass lowers (one with no parameter in it): is one, or has one as a field, an element or in a signature.
fn has_union(ctx: &Context, ty: TypeId) -> bool {
    if crate::parser::ir::types::is_generic(ctx, ty) {
        return false;
    }
    match ctx.get_type(ty.base()) {
        Some(Type::Aggregate { kind: AggKind::Union, .. }) => true,
        Some(Type::Aggregate { fields, .. }) => fields.iter().any(|f| has_union(ctx, f.ty)),
        Some(Type::Memref { elem, .. } | Type::Array { elem, .. } | Type::Tensor { elem, .. }) => has_union(ctx, *elem),
        Some(Type::Func(sig)) => sig.inputs.iter().chain(&sig.outputs).any(|t| has_union(ctx, *t)),
        _ => false,
    }
}

/// Every union type in `ty`.
fn collect(ctx: &Context, ty: TypeId, out: &mut Vec<TypeId>) {
    if !has_union(ctx, ty) {
        return;
    }
    match ctx.get_type(ty.base()) {
        Some(Type::Aggregate { kind, fields, .. }) => {
            if *kind == AggKind::Union && !out.contains(&ty.base()) {
                out.push(ty.base());
            }
            for f in fields.iter() {
                collect(ctx, f.ty, out);
            }
        }
        Some(Type::Memref { elem, .. } | Type::Array { elem, .. } | Type::Tensor { elem, .. }) => collect(ctx, *elem, out),
        Some(Type::Func(sig)) => {
            for t in sig.inputs.iter().chain(&sig.outputs) {
                collect(ctx, *t, out);
            }
        }
        _ => {}
    }
}

/// What each union type is held as.
struct Conv {
    storage: AHashMap<TypeId, TypeId>,
}

impl Conv {
    /// `ty` with every union in it its storage.
    fn convert(&self, ctx: &Context, ty: TypeId) -> TypeId {
        if !has_union(ctx, ty) {
            return ty;
        }
        let base = ty.base();
        let new = match ctx.get_type(base).cloned() {
            Some(Type::Aggregate { kind: AggKind::Union, .. }) => self.storage.get(&base).copied().unwrap_or(base),
            Some(Type::Aggregate { kind, fields, repr }) => ctx.intern_type(Type::Aggregate {
                kind,
                fields: fields.iter().map(|f| Field { name: f.name, ty: self.convert(ctx, f.ty) }).collect(),
                repr,
            }),
            Some(Type::Func(sig)) => ctx.intern_type(Type::Func(TypeSig {
                inputs: sig.inputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                outputs: sig.outputs.iter().map(|t| self.convert(ctx, *t)).collect(),
            })),
            Some(Type::Memref { elem, dims, attrs }) => ctx.intern_type(Type::Memref { elem: self.convert(ctx, elem), dims, attrs }),
            Some(Type::Tensor { elem, dims, attrs }) => ctx.intern_type(Type::Tensor { elem: self.convert(ctx, elem), dims, attrs }),
            Some(Type::Array { elem, len }) => ctx.intern_type(Type::Array { elem: self.convert(ctx, elem), len }),
            _ => base,
        };
        if ty.is_const() { new.with_const() } else { new }
    }

    fn convert_attr(&self, ctx: &Context, value: &AttrValue) -> Option<AttrValue> {
        match value {
            AttrValue::Type(ty, span) if has_union(ctx, *ty) => Some(AttrValue::Type(self.convert(ctx, *ty), *span)),
            AttrValue::Typed { value, ty, span } if has_union(ctx, *ty) => {
                Some(AttrValue::Typed { value: *value, ty: self.convert(ctx, *ty), span: *span })
            }
            AttrValue::List(items, span) => {
                let converted: Vec<Option<AttrValue>> = items.iter().map(|i| self.convert_attr(ctx, i)).collect();
                if converted.iter().all(Option::is_none) {
                    return None;
                }
                Some(AttrValue::List(
                    converted.into_iter().zip(items).map(|(c, old)| c.unwrap_or_else(|| old.clone())).collect(),
                    *span,
                ))
            }
            _ => None,
        }
    }
}

/// The first op of the entry block of the function `op` is in, where a slot is made.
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
        // the union types, from the values and from the types attributes hold (a signature)
        let mut found = Vec::new();
        for (_, v) in cx.module().values.iter() {
            collect(ctx, v.ty, &mut found);
        }
        for (_, op) in cx.module().ops.iter() {
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) {
                for (_, v) in items {
                    if let Some(AttrValue::Type(t, _)) = ctx.get_attr(*v) {
                        collect(ctx, *t, &mut found);
                    }
                }
            }
        }
        if found.is_empty() {
            return Ok(());
        }
        let width = cx.module().target.pointer_width();
        let conv = Conv { storage: found.iter().filter_map(|&u| Some((u, union_storage_for(width, ctx, u)?))).collect() };
        // what changes, found before the editor holds the module
        let mut attr_edits: Vec<(OpId, String, AttrId)> = Vec::new();
        let mut unsized_: Vec<OpId> = Vec::new();
        {
            let module = cx.module();
            for op in ops_under(module, target) {
                let data = module.op(op);
                // a union whose fields have no size has no storage
                let types = data.results.iter().map(|(v, _)| module.value(*v).ty).chain(data.operands.iter().map(|u| module.value(u.value).ty));
                let mut held = Vec::new();
                for t in types {
                    collect(ctx, t, &mut held);
                }
                if held.iter().any(|u| !conv.storage.contains_key(u)) {
                    unsized_.push(op);
                }
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) {
                    for (key, value) in items {
                        if let Some(new) = ctx.get_attr(*value).and_then(|old| conv.convert_attr(ctx, old)) {
                            attr_edits.push((op, module.get_string(*key).to_owned(), ctx.intern_attr(new)));
                        }
                    }
                }
            }
        }
        if !unsized_.is_empty() {
            for &op in &unsized_ {
                let name = cx.module().get_string(cx.module().op(op).name);
                cx.diagnostics().error_at(op, NoLowering::diag(name, "its storage (a union whose fields all have a size)"));
            }
            return Err(PassFailure);
        }
        {
            let mut ed = cx.edit()?;
            ed.retype_values(&mut |ty| conv.convert(ctx, ty));
            for (op, key, value) in attr_edits {
                ed.set_attr(ctx, op, &key, value);
            }
        }
        let mut set = PatternSet::new();
        patterns(&mut set);
        apply_patterns_once(cx, target, set)?;
        // what is left could not be lowered (a union with a parameter in it waits for its instance)
        let module = cx.module();
        let left: Vec<OpId> = ops_under(module, target)
            .into_iter()
            .filter(|&op| {
                let data = module.op(op);
                matches!(module.get_string(data.name), "union.make" | "union.extract")
                    && !data.operands.iter().any(|u| crate::parser::ir::types::is_generic(ctx, module.value(u.value).ty))
                    && !data.results.iter().any(|(v, _)| crate::parser::ir::types::is_generic(ctx, module.value(*v).ty))
            })
            .collect();
        for &op in &left {
            cx.diagnostics().error_at(op, NoLowering::diag(module.get_string(module.op(op).name), "its storage"));
        }
        if left.is_empty() { Ok(()) } else { Err(PassFailure) }
    }
}

/// A slot of the type `ty`, made at the entry of the function `op` is in (so a loop does not grow the stack).
fn slot(rw: &mut Rewriter<'_, '_>, op: OpId, ty: TypeId) -> ValueId {
    let anchor = entry_anchor(rw.module(), op).unwrap_or(op);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let one = {
        let id = rw.module().intern_int(1);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i64t, span: TokenSpanIndex::INVALID });
        rw.constant(anchor, typed, i64t)
    };
    let ptr = rw.ctx().intern_type(Type::Ptr);
    let elem = rw.ctx().intern_attr(AttrValue::Type(ty, TokenSpanIndex::INVALID));
    let made = rw.create_before(anchor, OpSpec::new("llvm.alloca").operand(one).result(ptr).attr("elem_type", elem));
    rw.results(made)[0]
}

/// `from` (a value) read back as a value of `to`, through a slot as large as the union (`storage`).
fn through_memory(rw: &mut Rewriter<'_, '_>, op: OpId, from: ValueId, storage: TypeId, to: TypeId) -> ValueId {
    let s = slot(rw, op, storage);
    rw.create_before(op, OpSpec::new("llvm.store").operands(&[from, s]));
    let load = rw.create_before(op, OpSpec::new("llvm.load").operand(s).result(to));
    rw.results(load)[0]
}

fn patterns(set: &mut PatternSet) {
    // %u = union.make %x, f: the field stored, the storage loaded (the result is already the storage's type)
    set.on("union.make").named("union-make").run(|rw, op| {
        let x = rw.m().operand(op, 0)?;
        let [result] = rw.results(op)[..] else {
            return None;
        };
        let storage = rw.module().value(result).ty;
        if crate::parser::ir::types::is_generic(rw.ctx(), storage) || crate::parser::ir::types::is_generic(rw.ctx(), rw.module().value(x).ty) {
            return None;
        }
        let value = through_memory(rw, op, x, storage, storage);
        rw.replace(op, &[value])
    });
    // %x = union.extract %u, f: the storage stored, the field loaded
    set.on("union.extract").named("union-extract").run(|rw, op| {
        let u = rw.m().operand(op, 0)?;
        let [result] = rw.results(op)[..] else {
            return None;
        };
        let (storage, field) = (rw.module().value(u).ty, rw.module().value(result).ty);
        if crate::parser::ir::types::is_generic(rw.ctx(), storage) || crate::parser::ir::types::is_generic(rw.ctx(), field) {
            return None;
        }
        let value = through_memory(rw, op, u, storage, field);
        rw.replace(op, &[value])
    });
}
