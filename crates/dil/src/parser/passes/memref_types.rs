//! `convert-memref-types`: every `memref` becomes its descriptor.
//!
//! After `lower` the ops that read or make a memref work on descriptor fields and are joined to
//! the memrefs by `builtin.unrealized_conversion_cast`. This gives each value, block
//! argument, function signature and type attribute that has a `memref` type the descriptor of its
//! rank instead (a `memref` inside a struct, an array or a function type too), and then removes the
//! two bridges: both sides have the same type now.
//!
//! This is MLIR's type conversion for `memref`: the one place where a type is replaced across the
//! module.

use ahash::AHashMap;

use crate::parser::{
    dialects::memref::{descriptor_type, unranked_descriptor_type},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId},
        module::Module,
        types::{Field, Type, TypeSig},
    },
    pass::{Effect, Pass, PassCx, PassResult},
    rewrite::{PatternSet, apply_patterns_once},
};

#[derive(Clone, Copy, Default)]
pub struct ConvertMemrefTypesPass;

impl Pass for ConvertMemrefTypesPass {
    fn name(&self) -> &'static str {
        "convert-memref-types"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        // most programs have no memref: check each distinct TypeId at most once
        let mut seen = ahash::AHashSet::new();
        let any_memref = module
            .values
            .iter()
            .any(|(_, v)| seen.insert(v.ty.base()) && has_memref(ctx, v.ty));
        if !any_memref {
            return Ok(());
        }

        // every type to change and its new one, and the attributes that hold a type, found before
        // anything is edited (the editor holds the module)
        let mut conv = Converter::default();
        let mut checked = ahash::AHashSet::new();
        for (_, v) in module.values.iter() {
            if checked.insert(v.ty) && has_memref(ctx, v.ty) {
                conv.convert(ctx, module, v.ty);
            }
        }
        for (_, region) in module.regions.iter() {
            for param in &region.params {
                if checked.insert(param.ty) && has_memref(ctx, param.ty) {
                    conv.convert(ctx, module, param.ty);
                }
            }
        }
        let mut attr_edits: Vec<(OpId, String, AttrId)> = Vec::new();
        for (id, op) in module.ops.iter() {
            let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) else {
                continue;
            };
            for (key, value) in items {
                let Some(old) = ctx.get_attr(*value) else {
                    continue;
                };
                if let Some(new) = convert_attr(ctx, module, &mut conv, old) {
                    attr_edits.push((id, module.get_string(*key).to_owned(), ctx.intern_attr(new)));
                }
            }
        }

        let ctx_shared = cx.ctx_shared();
        {
            let mut editor = cx.edit()?;
            editor.retype_values(&mut |ty| conv.done.get(&ty).copied().unwrap_or(ty));
            for (op, key, value) in attr_edits {
                editor.set_attr(ctx_shared, op, &key, value);
            }
        }

        // both sides of a bridge have one type now
        let mut bridges = PatternSet::new();
        bridges
            .on("builtin.unrealized_conversion_cast")
            .named("memref-bridge")
            .run(|rw, op| {
                let [from] = rw.operands::<1>(op)?;
                // a cast between types that are still different (`i8` to `ui8`) is the program's own
                let result = rw.module().op(op).results.first().map(|r| r.0);
                match result {
                    Some(r) if rw.module().value(r).ty != rw.module().value(from).ty => None,
                    _ => rw.replace(op, &[from]),
                }
            });
        apply_patterns_once(cx, target, bridges)?;
        Ok(())
    }
}

fn has_memref(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Memref { .. } | Type::Unranked { memref: true, .. }) => true,
        Some(Type::Func(sig)) => sig
            .inputs
            .iter()
            .chain(&sig.outputs)
            .any(|t| has_memref(ctx, *t)),
        Some(Type::Struct { fields, .. }) => fields.iter().any(|f| has_memref(ctx, f.ty)),
        Some(Type::Array { elem, .. }) => has_memref(ctx, *elem),
        _ => false,
    }
}

#[derive(Default)]
struct Converter {
    done: AHashMap<TypeId, TypeId>,
}

impl Converter {
    fn convert(&mut self, ctx: &Context, module: &Module, ty: TypeId) -> TypeId {
        if let Some(&done) = self.done.get(&ty) {
            return done;
        }
        let base = ty.base();
        let new = match ctx.get_type(base).cloned() {
            Some(Type::Memref { dims, .. }) => descriptor_type(ctx, module, dims.len()),
            Some(Type::Unranked { memref: true, .. }) => unranked_descriptor_type(ctx, module),
            Some(Type::Func(sig)) if has_memref(ctx, base) => {
                ctx.intern_type(Type::Func(TypeSig {
                    inputs: sig
                        .inputs
                        .iter()
                        .map(|t| self.convert(ctx, module, *t))
                        .collect(),
                    outputs: sig
                        .outputs
                        .iter()
                        .map(|t| self.convert(ctx, module, *t))
                        .collect(),
                }))
            }
            Some(Type::Struct { fields, layout }) if has_memref(ctx, base) => ctx
                .intern_type(Type::Struct {
                    fields: fields
                        .iter()
                        .map(|f| Field {
                            name: f.name,
                            ty: self.convert(ctx, module, f.ty),
                        })
                        .collect(),
                    layout,
                }),
            Some(Type::Array { elem, len }) if has_memref(ctx, base) => {
                ctx.intern_type(Type::Array { elem: self.convert(ctx, module, elem), len })
            }
            _ => base,
        };
        let new = if ty.is_const() { new.with_const() } else { new };
        self.done.insert(ty, new);
        new
    }
}

/// `value` with the types in it converted; none when it holds no `memref`.
fn convert_attr(
    ctx: &Context,
    module: &Module,
    cache: &mut Converter,
    value: &AttrValue,
) -> Option<AttrValue> {
    match value {
        AttrValue::Type(ty, span) if has_memref(ctx, *ty) => {
            Some(AttrValue::Type(cache.convert(ctx, module, *ty), *span))
        }
        AttrValue::Typed { value, ty, span } if has_memref(ctx, *ty) => Some(AttrValue::Typed {
            value: *value,
            ty: cache.convert(ctx, module, *ty),
            span: *span,
        }),
        AttrValue::List(items, span) => {
            let converted: Vec<Option<AttrValue>> = items
                .iter()
                .map(|i| convert_attr(ctx, module, cache, i))
                .collect();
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
