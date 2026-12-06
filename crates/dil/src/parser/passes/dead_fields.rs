//! `dead-fields` and `elim-empty-structs`: whole-program Dead Struct Field Elimination (DFE)
//! and Empty / Tag Struct Elimination.
//!
//! 1. **`dead-fields`**: removes fields that are never read by any `struct.extract` (or whose own
//!    type is an empty 0-field tag struct) from non-escaping compiler-laid-out
//!    (`struct<reorder, ...>`) structs across SSA values, CFG edges, structured control flow, and
//!    `private` function signatures. When all fields of a `reorder` struct become dead, it shrinks
//!    to `struct<reorder>` (0 fields) so `elim-empty-structs` deletes it completely.
//! 2. **`elim-empty-structs`**: removes zero-field tag structs (`struct<>`, `struct<reorder>`,
//!    etc.) from `private` function parameters/results and their `func.call`s, CFG block arguments
//!    (`cf.br`/`cf.cond_br`/`cf.switch`), `scf.for` `iter_args`, `scf.execute_region` results,
//!    `arith.select`, and unused `struct.make` / `ub.poison` producers — materializing a local
//!    `struct.make : E` on demand only if a remaining ABI boundary still requires a value of `E`.
//!
//! **Soundness boundaries (strictly enforced):**
//! - `dead-fields` skips any struct type `S` that lacks `StructLayout::REORDER`, is `PACKED`,
//!   appears in any non-private, bodyless (`extern`), or address-taken function signature, is
//!   nested inside another compound type, or touches any memory/layout/cast/unknown op.
//! - `elim-empty-structs` never changes the ABI signature of non-private, bodyless (`extern`),
//!   generic, or address-taken (`func.constant`, `llvm.mlir.addressof`, global `relocs`) functions.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{
    index::Index,
    value_store::{IdentifierId, StringLiteralId},
};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Field, StructLayout, Type, TypeSig},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult, Place},
};

#[derive(Clone, Copy, Default)]
pub struct DeadFieldsPass;

impl Pass for DeadFieldsPass {
    fn name(&self) -> &'static str {
        "dead-fields"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let plan = {
            let module = cx.module();
            if target != module.root {
                return Ok(());
            }
            plan_dead_fields(module, ctx)
        };
        if plan.type_remap.is_empty() {
            return Ok(());
        }

        let removed_fields = plan.removed_fields;
        let shrunk_structs = plan.type_remap.len() as u64;
        let mut ed = cx.edit()?;

        // 0. Replace `struct.extract` of empty-struct fields with a fresh `struct.make : E`.
        for (op, empty_ty) in plan.empty_extracts {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let loc = ed.module().op(op).loc;
            ed.set_loc(loc);
            let make = ed.create_op_before(ctx, op, "struct.make", &[], &[empty_ty], &[]);
            let made = ed.module().op(make).results[0].0;
            if let Some(&(res, _)) = ed.module().op(op).results.first() {
                ed.replace_all_uses(res, made);
            }
            ed.erase_op(op);
        }

        // 1. Drop dead `struct.insert` ops (replace result with base struct).
        for (op, base_val) in plan.dead_inserts {
            if !ed.module().ops.contains(op) {
                continue;
            }
            if let Some(&(res, _)) = ed.module().op(op).results.first() {
                ed.replace_all_uses(res, base_val);
            }
            ed.erase_op(op);
        }

        // 2. Shrink operands on `struct.make` ops.
        for (op, kept_operands) in plan.make_rewrites {
            if ed.module().ops.contains(op) {
                ed.set_operands(op, &kept_operands);
            }
        }

        // 3. Retype all SSA values, block arguments, and region parameters across the module.
        let remap = &plan.type_remap;
        ed.retype_values(&mut |ty| remap.get(&ty).copied().unwrap_or(ty));

        // 4. Retype `function_type` attributes on private functions whose signatures used shrunk structs.
        for (func_op, new_fn_ty) in plan.func_sig_rewrites {
            if ed.module().ops.contains(func_op) {
                let attr = ctx.intern_attr(AttrValue::Type(new_fn_ty, TokenSpanIndex::INVALID));
                ed.set_attr(ctx, func_op, "function_type", attr);
            }
        }

        cx.stat("removed_fields", removed_fields);
        cx.stat("shrunk_structs", shrunk_structs);
        Ok(())
    }
}

struct DeadFieldsPlan {
    type_remap: AHashMap<TypeId, TypeId>,
    empty_extracts: Vec<(OpId, TypeId)>,
    dead_inserts: Vec<(OpId, ValueId)>,
    make_rewrites: Vec<(OpId, SmallVec<[ValueId; 8]>)>,
    func_sig_rewrites: Vec<(OpId, TypeId)>,
    removed_fields: u64,
}

fn is_empty_struct(ctx: &Context, ty: TypeId) -> bool {
    ty == ty.base()
        && matches!(
            ctx.get_type(ty),
            Some(Type::Struct { fields, .. }) if fields.is_empty()
        )
}

/// Collects all function symbols whose address is taken (referenced by anything other than a
/// direct `func.call`'s `callee` attribute, such as `func.constant`, `llvm.mlir.addressof`, or
/// `llvm.mlir.global`'s `relocs`), so we never alter their ABI signatures.
fn address_taken_funcs(module: &Module, ctx: &Context) -> AHashSet<IdentifierId> {
    let mut taken = AHashSet::new();
    let callee_key = module.attr_key("callee");

    fn collect_refs(attr: &AttrValue, ctx: &Context, out: &mut AHashSet<IdentifierId>) {
        match attr {
            AttrValue::SymbolRef(path, _) => {
                if path.len() == 1
                    && let Some(&sym) = path.last()
                {
                    out.insert(sym);
                }
            }
            AttrValue::List(items, _) | AttrValue::DenseArray { values: items, .. } => {
                for item in items {
                    collect_refs(item, ctx, out);
                }
            }
            AttrValue::Dict(entries, _) => {
                for (_, v) in entries {
                    if let Some(inner) = ctx.get_attr(*v) {
                        collect_refs(inner, ctx, out);
                    }
                }
            }
            AttrValue::Typed { value, .. } => {
                if let Some(inner) = ctx.get_attr(*value) {
                    collect_refs(inner, ctx, out);
                }
            }
            _ => {}
        }
    }

    for (op_id, op) in module.ops.iter() {
        if !op.parent.is_valid() && op_id != module.root {
            continue;
        }
        let is_call = module.get_string(op.name) == "func.call";
        let Some(attrs) = ctx.get_attr(op.attrs) else {
            continue;
        };
        if is_call {
            if let AttrValue::Dict(entries, _) = attrs {
                for &(k, v) in entries {
                    if k != callee_key
                        && let Some(inner) = ctx.get_attr(v)
                    {
                        collect_refs(inner, ctx, &mut taken);
                    }
                }
            }
        } else {
            collect_refs(attrs, ctx, &mut taken);
        }
    }

    taken
}

fn attr_of<'c>(ctx: &'c Context, module: &Module, op: OpId, name: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(name);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, val) = items.iter().find(|(k, _)| *k == key)?;
    ctx.get_attr(*val)
}

fn is_private_func(module: &Module, ctx: &Context, op: OpId) -> bool {
    matches!(
        attr_of(ctx, module, op, "sym_visibility"),
        Some(AttrValue::Str(s, _)) if module.get_string(*s) == "private"
    )
}

/// Marks every `TypeId` nested strictly inside `ty` (or inside a `Type::Func` / compound type)
/// as pinned so we only transform top-level non-nested SSA `struct<reorder, ...>` types.
fn pin_nested(ctx: &Context, ty: TypeId, pinned: &mut AHashSet<TypeId>, include_self: bool) {
    if include_self {
        pinned.insert(ty);
    }
    let Some(kind) = ctx.get_type(ty.base()).cloned() else {
        return;
    };
    match kind {
        Type::Struct { fields, .. } => {
            for f in fields {
                pin_nested(ctx, f.ty, pinned, true);
            }
        }
        Type::Array { elem, .. }
        | Type::Memref { elem, .. }
        | Type::Tensor { elem, .. }
        | Type::Vector { elem, .. }
        | Type::Unranked { elem, .. }
        | Type::Complex(elem) => {
            pin_nested(ctx, elem, pinned, true);
        }
        Type::Func(sig) => {
            for t in sig.inputs.iter().chain(sig.outputs.iter()) {
                pin_nested(ctx, *t, pinned, true);
            }
        }
        Type::Apply { args, .. } => {
            for a in args {
                if let crate::parser::ir::types::GenericArg::Type(t) = a {
                    pin_nested(ctx, t, pinned, true);
                }
            }
        }
        _ => {}
    }
}

fn pin_types_in_attr(ctx: &Context, attr: &AttrValue, pinned: &mut AHashSet<TypeId>) {
    match attr {
        AttrValue::Type(ty, _) => pin_nested(ctx, *ty, pinned, true),
        AttrValue::List(items, _) | AttrValue::DenseArray { values: items, .. } => {
            for item in items {
                pin_types_in_attr(ctx, item, pinned);
            }
        }
        AttrValue::Dict(items, _) => {
            for (_, v) in items {
                if let Some(inner) = ctx.get_attr(*v) {
                    pin_types_in_attr(ctx, inner, pinned);
                }
            }
        }
        AttrValue::Typed { value, ty, .. } => {
            pin_nested(ctx, *ty, pinned, true);
            if let Some(inner) = ctx.get_attr(*value) {
                pin_types_in_attr(ctx, inner, pinned);
            }
        }
        AttrValue::Dense { ty, .. } | AttrValue::DenseResource { ty, .. } => {
            pin_nested(ctx, *ty, pinned, true);
        }
        _ => {}
    }
}

fn is_safe_value_op(name: &str) -> bool {
    matches!(
        name,
        "struct.make"
            | "struct.extract"
            | "struct.insert"
            | "func.func"
            | "func.call"
            | "func.return"
            | "cf.br"
            | "cf.cond_br"
            | "cf.switch"
            | "scf.if"
            | "scf.for"
            | "scf.while"
            | "scf.condition"
            | "scf.yield"
            | "scf.execute_region"
            | "arith.select"
            | "ub.poison"
    )
}

/// Collects candidate `struct<reorder, !packed>` types (recursing into nested `reorder` struct
/// fields) while pinning any structs nested inside non-reorder/packed structs or non-struct
/// compound types (arrays, memrefs, tensors, vectors, functions, etc.).
fn collect_candidates_or_pin(
    ctx: &Context,
    ty: TypeId,
    candidates: &mut AHashMap<TypeId, (SmallVec<[Field; 3]>, StructLayout)>,
    pinned: &mut AHashSet<TypeId>,
) {
    if ty != ty.base() {
        pin_nested(ctx, ty, pinned, true);
        return;
    }
    if let Some(Type::Struct { fields, layout }) = ctx.get_type(ty).cloned() {
        if layout.contains(StructLayout::REORDER)
            && !layout.contains(StructLayout::PACKED)
            && !fields.is_empty()
        {
            if candidates.contains_key(&ty) {
                return;
            }
            candidates.insert(ty, (fields.clone(), layout));
            for f in &fields {
                collect_candidates_or_pin(ctx, f.ty, candidates, pinned);
            }
        } else {
            pin_nested(ctx, ty, pinned, true);
        }
    } else {
        pin_nested(ctx, ty, pinned, false);
    }
}

/// Recursively remaps an unpinned `struct<reorder, !packed>` candidate, dropping dead/empty
/// fields and propagating inner struct type shrinks into enclosing `reorder` structs.
#[allow(clippy::too_many_arguments)]
fn remap_candidate(
    ctx: &Context,
    ty: TypeId,
    candidates: &AHashMap<TypeId, (SmallVec<[Field; 3]>, StructLayout)>,
    pinned: &AHashSet<TypeId>,
    live_fields: &AHashMap<TypeId, AHashSet<StringLiteralId>>,
    type_remap: &mut AHashMap<TypeId, TypeId>,
    kept_map: &mut AHashMap<TypeId, Vec<usize>>,
    dead_field_names: &mut AHashMap<TypeId, AHashSet<StringLiteralId>>,
    visiting: &mut AHashSet<TypeId>,
    removed_fields: &mut u64,
) -> TypeId {
    if let Some(&mapped) = type_remap.get(&ty) {
        return mapped;
    }
    if pinned.contains(&ty) || !visiting.insert(ty) {
        return ty;
    }
    let Some((fields, layout)) = candidates.get(&ty) else {
        visiting.remove(&ty);
        return ty;
    };
    let live = live_fields.get(&ty);
    let mut kept_indices = Vec::new();
    let mut kept_fields: SmallVec<[Field; 3]> = SmallVec::new();
    let mut dead_names = AHashSet::new();
    let mut any_field_retyped = false;
    for (i, f) in fields.iter().enumerate() {
        let is_live = live.is_some_and(|set| set.contains(&f.name)) && !is_empty_struct(ctx, f.ty);
        if is_live {
            let new_fty = remap_candidate(
                ctx,
                f.ty,
                candidates,
                pinned,
                live_fields,
                type_remap,
                kept_map,
                dead_field_names,
                visiting,
                removed_fields,
            );
            if new_fty != f.ty {
                any_field_retyped = true;
            }
            let mut nf = *f;
            nf.ty = new_fty;
            kept_indices.push(i);
            kept_fields.push(nf);
        } else {
            dead_names.insert(f.name);
        }
    }
    visiting.remove(&ty);
    if dead_names.is_empty() && !any_field_retyped {
        return ty;
    }
    let new_ty = ctx.intern_type(Type::Struct {
        fields: kept_fields,
        layout: *layout,
    });
    *removed_fields += dead_names.len() as u64;
    type_remap.insert(ty, new_ty);
    if !dead_names.is_empty() {
        kept_map.insert(ty, kept_indices);
        dead_field_names.insert(ty, dead_names);
    }
    new_ty
}

fn plan_dead_fields(module: &Module, ctx: &Context) -> DeadFieldsPlan {
    let empty = DeadFieldsPlan {
        type_remap: AHashMap::new(),
        empty_extracts: Vec::new(),
        dead_inserts: Vec::new(),
        make_rewrites: Vec::new(),
        func_sig_rewrites: Vec::new(),
        removed_fields: 0,
    };

    // 1. Discover candidate `struct<reorder, ...>` types with >= 1 field (including structs nested
    //    inside other non-escaping `struct<reorder, !packed>` structs).
    let mut candidates: AHashMap<TypeId, (SmallVec<[Field; 3]>, StructLayout)> = AHashMap::new();
    let mut pinned: AHashSet<TypeId> = AHashSet::new();

    for (_, val) in module.values.iter() {
        collect_candidates_or_pin(ctx, val.ty, &mut candidates, &mut pinned);
    }

    if candidates.is_empty() {
        return empty;
    }

    let addr_taken = address_taken_funcs(module, ctx);
    let generics_key = module.keys.generics;

    // Collect symbols of generic functions so concrete `func.call` sites targeting them pin
    // their instantiated operand/result struct layouts (otherwise concrete callers would shrink a
    // struct that MLIR's `gen-specialize` later materializes with all fields intact).
    let mut generic_funcs: AHashSet<IdentifierId> = AHashSet::new();
    for (op_id, op) in module.ops.iter() {
        if (!op.parent.is_valid() && op_id != module.root)
            || module.get_string(op.name) != "func.func"
            || !op.sym_name.is_valid()
        {
            continue;
        }
        let is_generic = matches!(
            ctx.get_attr(op.attrs),
            Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics_key)
        );
        if is_generic {
            generic_funcs.insert(op.sym_name);
        }
    }

    // 2. Walk every op in the module to pin structs that touch unsafe ops, public/extern/address-taken ABIs,
    //    or type attributes, and collect live fields read by `struct.extract`.
    let mut live_fields: AHashMap<TypeId, AHashSet<StringLiteralId>> = AHashMap::new();
    let mut private_funcs_with_body: Vec<(OpId, TypeSig)> = Vec::new();

    for (op_id, op) in module.ops.iter() {
        if !op.parent.is_valid() && op_id != module.root {
            continue;
        }
        let name = module.get_string(op.name);
        if name == "func.func" {
            let Some(AttrValue::Type(fn_ty, _)) = attr_of(ctx, module, op_id, "function_type")
            else {
                continue;
            };
            let Some(Type::Func(sig)) = ctx.get_type(fn_ty.base()).cloned() else {
                continue;
            };
            let is_generic = matches!(
                ctx.get_attr(op.attrs),
                Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics_key)
            );
            let is_taken = op.sym_name.is_valid() && addr_taken.contains(&op.sym_name);
            if op.regions.is_empty() || !is_private_func(module, ctx, op_id) || is_generic || is_taken {
                for &t in sig.inputs.iter().chain(sig.outputs.iter()) {
                    pin_nested(ctx, t, &mut pinned, true);
                }
            } else {
                // On a private function, allow nested `struct<reorder, !packed>` types while
                // pinning anything nested inside non-reorder structs or non-struct compounds.
                for &t in sig.inputs.iter().chain(sig.outputs.iter()) {
                    collect_candidates_or_pin(ctx, t, &mut candidates, &mut pinned);
                }
                private_funcs_with_body.push((op_id, sig));
            }
            continue;
        }

        if name == "func.call"
            && let Some(AttrValue::SymbolRef(path, _)) = attr_of(ctx, module, op_id, "callee")
            && path.last().is_some_and(|s| generic_funcs.contains(s))
        {
            for u in &op.operands {
                pin_nested(ctx, module.value(u.value).ty, &mut pinned, true);
            }
            for &(r, _) in &op.results {
                pin_nested(ctx, module.value(r).ty, &mut pinned, true);
            }
            continue;
        }

        if !is_safe_value_op(name) {
            for u in &op.operands {
                pin_nested(ctx, module.value(u.value).ty, &mut pinned, true);
            }
            for &(r, _) in &op.results {
                pin_nested(ctx, module.value(r).ty, &mut pinned, true);
            }
            if let Some(attrs) = ctx.get_attr(op.attrs) {
                pin_types_in_attr(ctx, attrs, &mut pinned);
            }
            continue;
        }

        if name == "struct.extract"
            && let Some(u) = op.operands.first()
            && let Some(AttrValue::Str(field_name, _)) = attr_of(ctx, module, op_id, "field")
        {
            let sty = module.value(u.value).ty;
            live_fields.entry(sty).or_default().insert(*field_name);
        }
    }

    // Propagate pinning downwards: any struct transitively nested inside a pinned struct is also pinned.
    let initial_pinned: Vec<TypeId> = pinned.iter().copied().collect();
    for p in initial_pinned {
        pin_nested(ctx, p, &mut pinned, false);
    }

    // 3. Build shrunk struct types bottom-up for every unpinned candidate with >= 1 dead field
    //    or a nested field whose struct type shrank.
    let mut type_remap: AHashMap<TypeId, TypeId> = AHashMap::new();
    let mut kept_map: AHashMap<TypeId, Vec<usize>> = AHashMap::new();
    let mut dead_field_names: AHashMap<TypeId, AHashSet<StringLiteralId>> = AHashMap::new();
    let mut visiting: AHashSet<TypeId> = AHashSet::new();
    let mut removed_fields = 0u64;

    let candidate_types: Vec<TypeId> = candidates.keys().copied().collect();
    for sty in candidate_types {
        remap_candidate(
            ctx,
            sty,
            &candidates,
            &pinned,
            &live_fields,
            &mut type_remap,
            &mut kept_map,
            &mut dead_field_names,
            &mut visiting,
            &mut removed_fields,
        );
    }

    if type_remap.is_empty() {
        return empty;
    }

    // 4. Plan `struct.extract` (of empty-struct fields), `struct.make`, `struct.insert`,
    //    and private `func.func` signature rewrites.
    let mut empty_extracts = Vec::new();
    let mut dead_inserts = Vec::new();
    let mut make_rewrites = Vec::new();
    for (op_id, op) in module.ops.iter() {
        if !op.parent.is_valid() {
            continue;
        }
        match module.get_string(op.name) {
            "struct.extract" => {
                let Some(base_u) = op.operands.first() else {
                    continue;
                };
                let sty = module.value(base_u.value).ty;
                let Some(dead_names) = dead_field_names.get(&sty) else {
                    continue;
                };
                if let Some(AttrValue::Str(fname, _)) = attr_of(ctx, module, op_id, "field")
                    && dead_names.contains(fname)
                    && let Some(&(res, _)) = op.results.first()
                {
                    let rty = module.value(res).ty;
                    if is_empty_struct(ctx, rty) {
                        empty_extracts.push((op_id, rty));
                    }
                }
            }
            "struct.make" => {
                let Some(&(res, _)) = op.results.first() else {
                    continue;
                };
                let sty = module.value(res).ty;
                let Some(kept) = kept_map.get(&sty) else {
                    continue;
                };
                let new_ops: SmallVec<[ValueId; 8]> = kept
                    .iter()
                    .filter_map(|&idx| op.operands.get(idx).map(|u| u.value))
                    .collect();
                if new_ops.len() == kept.len() {
                    make_rewrites.push((op_id, new_ops));
                }
            }
            "struct.insert" => {
                let Some(base_u) = op.operands.get(1) else {
                    continue;
                };
                let sty = module.value(base_u.value).ty;
                let Some(dead_names) = dead_field_names.get(&sty) else {
                    continue;
                };
                if let Some(AttrValue::Str(fname, _)) = attr_of(ctx, module, op_id, "field")
                    && dead_names.contains(fname)
                {
                    dead_inserts.push((op_id, base_u.value));
                }
            }
            _ => {}
        }
    }

    let mut func_sig_rewrites = Vec::new();
    for (fop, sig) in private_funcs_with_body {
        let mut changed = false;
        let inputs: SmallVec<[TypeId; 1]> = sig
            .inputs
            .iter()
            .map(|&t| {
                if let Some(&nt) = type_remap.get(&t) {
                    changed = true;
                    nt
                } else {
                    t
                }
            })
            .collect();
        let outputs: SmallVec<[TypeId; 1]> = sig
            .outputs
            .iter()
            .map(|&t| {
                if let Some(&nt) = type_remap.get(&t) {
                    changed = true;
                    nt
                } else {
                    t
                }
            })
            .collect();
        if changed {
            let new_fn_ty = ctx.intern_type(Type::Func(TypeSig { inputs, outputs }));
            func_sig_rewrites.push((fop, new_fn_ty));
        }
    }

    DeadFieldsPlan {
        type_remap,
        empty_extracts,
        dead_inserts,
        make_rewrites,
        func_sig_rewrites,
        removed_fields,
    }
}

// MARK: Empty / Tag Struct Elimination (`elim-empty-structs`)

#[derive(Clone, Copy, Default)]
pub struct ElimEmptyStructsPass;

impl Pass for ElimEmptyStructsPass {
    fn name(&self) -> &'static str {
        "elim-empty-structs"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        if target != cx.module().root {
            return Ok(());
        }

        // Fast exit: nothing to do if the module has no empty-struct value or signature type.
        let has_empty = cx
            .module()
            .values
            .iter()
            .any(|(_, v)| is_empty_struct(ctx, v.ty))
            || {
                let module = cx.module();
                module.block_ops(module.module_block()).into_iter().any(|fop| {
                    if module.get_string(module.op(fop).name) != "func.func" {
                        return false;
                    }
                    let Some(AttrValue::Type(fn_ty, _)) =
                        attr_of(ctx, module, fop, "function_type")
                    else {
                        return false;
                    };
                    let Some(Type::Func(sig)) = ctx.get_type(fn_ty.base()) else {
                        return false;
                    };
                    sig.inputs
                        .iter()
                        .chain(sig.outputs.iter())
                        .any(|&t| is_empty_struct(ctx, t))
                })
            };
        if !has_empty {
            return Ok(());
        }

        let mut eliminated_params = 0u64;
        let mut eliminated_results = 0u64;
        let mut eliminated_ops = 0u64;

        let addr_taken = address_taken_funcs(cx.module(), ctx);
        let generics_key = cx.module().keys.generics;

        let mut ed = cx.edit()?;

        // 1. Simplify `arith.select %c, %a, %b : E` -> `%a`.
        let empty_selects: Vec<(OpId, ValueId, ValueId)> = ed
            .module()
            .ops
            .iter()
            .filter_map(|(id, op)| {
                if !op.parent.is_valid() || ed.module().get_string(op.name) != "arith.select" {
                    return None;
                }
                let &(res, _) = op.results.first()?;
                if !is_empty_struct(ctx, ed.module().value(res).ty) {
                    return None;
                }
                let a = op.operands.get(1)?.value;
                Some((id, res, a))
            })
            .collect();
        for (op, res, a) in empty_selects {
            if ed.module().ops.contains(op) {
                ed.replace_all_uses(res, a);
                ed.erase_op(op);
                eliminated_ops += 1;
            }
        }

        // 2. Strip empty-struct parameters and results from private, non-generic, non-address-taken
        //    functions and all of their direct `func.call` sites.
        let private_fns: Vec<OpId> = ed
            .module()
            .block_ops(ed.module().module_block())
            .into_iter()
            .filter(|&fop| {
                let op = ed.module().op(fop);
                if ed.module().get_string(op.name) != "func.func"
                    || op.regions.len() != 1
                    || !op.sym_name.is_valid()
                    || !is_private_func(ed.module(), ctx, fop)
                    || addr_taken.contains(&op.sym_name)
                {
                    return false;
                }
                let is_generic = matches!(
                    ctx.get_attr(op.attrs),
                    Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics_key)
                );
                !is_generic && !ed.module().region(op.regions[0]).blocks.is_empty()
            })
            .collect();

        for fop in private_fns {
            if !ed.module().ops.contains(fop) {
                continue;
            }
            let sym = ed.module().op(fop).sym_name;
            let Some(AttrValue::Type(fn_ty, _)) = attr_of(ctx, ed.module(), fop, "function_type")
            else {
                continue;
            };
            let Some(Type::Func(sig)) = ctx.get_type(fn_ty.base()).cloned() else {
                continue;
            };
            let keep_in: SmallVec<[bool; 8]> =
                sig.inputs.iter().map(|&t| !is_empty_struct(ctx, t)).collect();
            let keep_out: SmallVec<[bool; 4]> =
                sig.outputs.iter().map(|&t| !is_empty_struct(ctx, t)).collect();
            let drop_in = keep_in.iter().filter(|&&k| !k).count();
            let drop_out = keep_out.iter().filter(|&&k| !k).count();
            if drop_in == 0 && drop_out == 0 {
                continue;
            }

            let region = ed.module().op(fop).regions[0];
            let entry = ed.module().region(region).blocks[0];
            if ed.module().block(entry).args.len() != sig.inputs.len() {
                continue;
            }

            // Collect all `func.call @sym` sites and verify every call matches `sig` arity.
            let calls: Vec<OpId> = ed
                .module()
                .ops
                .iter()
                .filter_map(|(id, op)| {
                    if !op.parent.is_valid() || ed.module().get_string(op.name) != "func.call" {
                        return None;
                    }
                    match attr_of(ctx, ed.module(), id, "callee")? {
                        AttrValue::SymbolRef(path, _)
                            if path.len() == 1 && path[0] == sym =>
                        {
                            Some(id)
                        }
                        _ => None,
                    }
                })
                .collect();
            let calls_valid = calls.iter().all(|&cid| {
                let op = ed.module().op(cid);
                op.operands.len() == sig.inputs.len() && op.results.len() == sig.outputs.len()
            });
            if !calls_valid {
                continue;
            }

            // 2a. Strip empty-struct parameters from entry block & `region.params`.
            if drop_in > 0 {
                let entry_args: Vec<ValueId> = ed.module().block(entry).args.to_vec();
                for idx in (0..entry_args.len()).rev() {
                    if keep_in[idx] {
                        continue;
                    }
                    let arg_val = entry_args[idx];
                    let arg_ty = ed.module().value(arg_val).ty;
                    if ed.uses().has_uses(arg_val) {
                        let mat = materialize_empty_at_block_start(&mut ed, ctx, entry, arg_ty);
                        ed.replace_all_uses(arg_val, mat);
                    }
                    ed.remove_block_arg(entry, idx, &[]);
                }
                let old_params = ed.module().region(region).params.clone();
                if old_params.len() == keep_in.len() {
                    let new_params: Vec<_> = old_params
                        .into_iter()
                        .zip(keep_in.iter())
                        .filter_map(|(p, &keep)| keep.then_some(p))
                        .collect();
                    ed.set_region_params(region, new_params);
                }
                eliminated_params += drop_in as u64;
            }

            // 2b. Strip empty-struct returns from every `func.return` inside `fop`.
            if drop_out > 0 {
                let returns: Vec<OpId> = ops_under(ed.module(), fop)
                    .into_iter()
                    .filter(|&oid| ed.module().get_string(ed.module().op(oid).name) == "func.return")
                    .collect();
                for ret_op in returns {
                    let kept_vals: SmallVec<[ValueId; 4]> = ed
                        .module()
                        .op(ret_op)
                        .operands
                        .iter()
                        .zip(keep_out.iter())
                        .filter_map(|(u, &keep)| keep.then_some(u.value))
                        .collect();
                    ed.set_operands(ret_op, &kept_vals);
                }
                eliminated_results += drop_out as u64;
            }

            // 2c. Update `fop`'s `function_type` attribute.
            let new_inputs: SmallVec<[TypeId; 1]> = sig
                .inputs
                .iter()
                .zip(keep_in.iter())
                .filter_map(|(&t, &keep)| keep.then_some(t))
                .collect();
            let new_outputs: SmallVec<[TypeId; 1]> = sig
                .outputs
                .iter()
                .zip(keep_out.iter())
                .filter_map(|(&t, &keep)| keep.then_some(t))
                .collect();
            let new_fn_ty = ctx.intern_type(Type::Func(TypeSig {
                inputs: new_inputs,
                outputs: new_outputs.clone(),
            }));
            let fn_ty_attr = ctx.intern_attr(AttrValue::Type(new_fn_ty, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, fop, "function_type", fn_ty_attr);

            // 2d. Rewrite every `func.call @sym(...)` site.
            for call_op in calls {
                if !ed.module().ops.contains(call_op) {
                    continue;
                }
                let kept_ops: SmallVec<[ValueId; 8]> = ed
                    .module()
                    .op(call_op)
                    .operands
                    .iter()
                    .zip(keep_in.iter())
                    .filter_map(|(u, &keep)| keep.then_some(u.value))
                    .collect();
                if drop_out == 0 {
                    ed.set_operands(call_op, &kept_ops);
                } else {
                    let loc = ed.module().op(call_op).loc;
                    let old_res: SmallVec<[ValueId; 4]> = ed
                        .module()
                        .op(call_op)
                        .results
                        .iter()
                        .map(|&(v, _)| v)
                        .collect();
                    let attr_pairs: Vec<(String, crate::parser::ir::ids::AttrId)> =
                        match ctx.get_attr(ed.module().op(call_op).attrs) {
                            Some(AttrValue::Dict(items, _)) => items
                                .iter()
                                .map(|&(k, v)| (ed.module().get_string(k).to_owned(), v))
                                .collect(),
                            _ => Vec::new(),
                        };
                    let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> = attr_pairs
                        .iter()
                        .map(|(k, v)| (k.as_str(), *v))
                        .collect();
                    ed.set_loc(loc);
                    // Materialize any dropped result that still has uses in the caller.
                    for (&r, &keep) in old_res.iter().zip(keep_out.iter()) {
                        if !keep && ed.uses().has_uses(r) {
                            let rty = ed.module().value(r).ty;
                            let mat_op = ed.create_op_before(
                                ctx,
                                call_op,
                                "struct.make",
                                &[],
                                &[rty],
                                &[],
                            );
                            let mat = ed.module().op(mat_op).results[0].0;
                            ed.replace_all_uses(r, mat);
                        }
                    }
                    let new_call = ed.create_op_before(
                        ctx,
                        call_op,
                        "func.call",
                        &kept_ops,
                        &new_outputs,
                        &attr_refs,
                    );
                    let new_res: SmallVec<[ValueId; 4]> = ed
                        .module()
                        .op(new_call)
                        .results
                        .iter()
                        .map(|&(v, _)| v)
                        .collect();
                    let mut ni = 0usize;
                    for (&r, &keep) in old_res.iter().zip(keep_out.iter()) {
                        if keep {
                            ed.replace_all_uses(r, new_res[ni]);
                            ni += 1;
                        }
                    }
                    ed.erase_op(call_op);
                }
            }
        }

        // 3. Strip empty-struct block arguments from non-entry CFG blocks (`cf.br`/`cf.cond_br`/`cf.switch`).
        let regions: Vec<_> = ed.module().regions.keys().collect();
        for rgn in regions {
            let blocks: Vec<BlockId> = ed.module().region(rgn).blocks.to_vec();
            if blocks.len() <= 1 {
                continue;
            }
            for &blk in &blocks[1..] {
                let args: Vec<ValueId> = ed.module().block(blk).args.to_vec();
                if !args.iter().any(|&a| is_empty_struct(ctx, ed.module().value(a).ty)) {
                    continue;
                }
                // Collect all incoming branch edges targeting `blk` within `rgn`.
                let mut branches: Vec<(OpId, usize)> = Vec::new();
                let mut ok = true;
                for &pred_blk in &blocks {
                    let tail = ed.module().block_tail(pred_blk);
                    if !tail.is_valid() {
                        continue;
                    }
                    for (si, succ) in ed.module().op(tail).successors.iter().enumerate() {
                        if succ.block == blk {
                            if succ.args.len() != args.len() {
                                ok = false;
                                break;
                            }
                            branches.push((tail, si));
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                for idx in (0..args.len()).rev() {
                    let arg_val = args[idx];
                    let arg_ty = ed.module().value(arg_val).ty;
                    if !is_empty_struct(ctx, arg_ty) {
                        continue;
                    }
                    if ed.uses().has_uses(arg_val) {
                        let mat = materialize_empty_at_block_start(&mut ed, ctx, blk, arg_ty);
                        ed.replace_all_uses(arg_val, mat);
                    }
                    ed.remove_block_arg(blk, idx, &branches);
                    eliminated_params += 1;
                }
            }
        }

        // 4. Strip empty-struct `iter_args` from `scf.for` and results from `scf.execute_region`.
        let scf_ops: Vec<OpId> = ed
            .module()
            .ops
            .iter()
            .filter_map(|(id, op)| {
                if !op.parent.is_valid() {
                    return None;
                }
                let n = ed.module().get_string(op.name);
                if matches!(n, "scf.for" | "scf.execute_region")
                    && op
                        .results
                        .iter()
                        .any(|&(v, _)| is_empty_struct(ctx, ed.module().value(v).ty))
                {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for scf_op in scf_ops {
            if !ed.module().ops.contains(scf_op) {
                continue;
            }
            let op_name = ed.module().get_string(ed.module().op(scf_op).name).to_owned();
            if op_name == "scf.for" {
                eliminated_results += strip_empty_scf_for(&mut ed, ctx, scf_op);
            } else if op_name == "scf.execute_region" {
                eliminated_results += strip_empty_scf_execute_region(&mut ed, ctx, scf_op);
            }
        }

        // 5. Erase dead `struct.make : E` and `ub.poison : E` ops to fixpoint.
        loop {
            let dead: Vec<OpId> = ed
                .module()
                .ops
                .iter()
                .filter_map(|(id, op)| {
                    if !op.parent.is_valid() {
                        return None;
                    }
                    let n = ed.module().get_string(op.name);
                    if n != "struct.make" && n != "ub.poison" {
                        return None;
                    }
                    let &(res, _) = op.results.first()?;
                    if is_empty_struct(ctx, ed.module().value(res).ty) && !ed.uses().has_uses(res) {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            if dead.is_empty() {
                break;
            }
            for op in dead {
                if ed.module().ops.contains(op) {
                    ed.erase_op(op);
                    eliminated_ops += 1;
                }
            }
        }

        cx.stat("eliminated_empty_params", eliminated_params);
        cx.stat("eliminated_empty_results", eliminated_results);
        cx.stat("eliminated_empty_ops", eliminated_ops);
        Ok(())
    }
}

fn materialize_empty_at_block_start(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    block: BlockId,
    ty: TypeId,
) -> ValueId {
    let head = ed.module().block(block).head;
    let place = if head.is_valid() {
        Place::Before(head)
    } else {
        Place::End(block)
    };
    let op = ed.create_op_at(ctx, place, "struct.make", &[], &[ty], &[], &[]);
    ed.module().op(op).results[0].0
}

fn strip_empty_scf_for(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    for_op: OpId,
) -> u64 {
    let old_operands: SmallVec<[ValueId; 8]> = ed
        .module()
        .op(for_op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    let old_results: SmallVec<[ValueId; 4]> = ed
        .module()
        .op(for_op)
        .results
        .iter()
        .map(|&(v, _)| v)
        .collect();
    if old_operands.len() < 3 || old_operands.len() - 3 != old_results.len() {
        return 0;
    }
    let Some(&region) = ed.module().op(for_op).regions.first() else {
        return 0;
    };
    let Some(&body) = ed.module().region(region).blocks.first() else {
        return 0;
    };
    if ed.module().block(body).args.len() != 1 + old_results.len() {
        return 0;
    }
    let keep: SmallVec<[bool; 4]> = old_results
        .iter()
        .map(|&v| !is_empty_struct(ctx, ed.module().value(v).ty))
        .collect();
    let dropped = keep.iter().filter(|&&k| !k).count();
    if dropped == 0 {
        return 0;
    }

    // 1. Update body block args (`index = 1 + k`).
    let body_args: Vec<ValueId> = ed.module().block(body).args.to_vec();
    for k in (0..old_results.len()).rev() {
        if keep[k] {
            continue;
        }
        let arg_val = body_args[1 + k];
        let arg_ty = ed.module().value(arg_val).ty;
        if ed.uses().has_uses(arg_val) {
            let mat = materialize_empty_at_block_start(ed, ctx, body, arg_ty);
            ed.replace_all_uses(arg_val, mat);
        }
        ed.remove_block_arg(body, 1 + k, &[]);
    }

    // 2. Update the body's `scf.yield`.
    let tail = ed.module().block_tail(body);
    if tail.is_valid() && ed.module().get_string(ed.module().op(tail).name) == "scf.yield" {
        let kept_yield: SmallVec<[ValueId; 4]> = ed
            .module()
            .op(tail)
            .operands
            .iter()
            .zip(keep.iter())
            .filter_map(|(u, &k)| k.then_some(u.value))
            .collect();
        ed.set_operands(tail, &kept_yield);
    }

    // 3. Build replacement `scf.for` with filtered init operands & result types and move `region` over.
    let loc = ed.module().op(for_op).loc;
    ed.set_loc(loc);
    let mut new_operands: SmallVec<[ValueId; 8]> = SmallVec::new();
    new_operands.extend_from_slice(&old_operands[..3]);
    for (&opnd, &k) in old_operands[3..].iter().zip(keep.iter()) {
        if k {
            new_operands.push(opnd);
        }
    }
    let new_res_tys: SmallVec<[TypeId; 4]> = old_results
        .iter()
        .zip(keep.iter())
        .filter_map(|(&v, &k)| k.then_some(ed.module().value(v).ty))
        .collect();
    for (&r, &k) in old_results.iter().zip(keep.iter()) {
        if !k && ed.uses().has_uses(r) {
            let rty = ed.module().value(r).ty;
            let mat_op = ed.create_op_before(ctx, for_op, "struct.make", &[], &[rty], &[]);
            let mat = ed.module().op(mat_op).results[0].0;
            ed.replace_all_uses(r, mat);
        }
    }
    let new_for = ed.create_op_before(ctx, for_op, "scf.for", &new_operands, &new_res_tys, &[]);
    {
        let (module, _, _) = ed.parts();
        module.region_mut(region).parent = new_for;
        module.op_mut(new_for).regions.push(region);
        module.op_mut(for_op).regions.clear();
    }
    let new_results: SmallVec<[ValueId; 4]> = ed
        .module()
        .op(new_for)
        .results
        .iter()
        .map(|&(v, _)| v)
        .collect();
    let mut ni = 0usize;
    for (&r, &k) in old_results.iter().zip(keep.iter()) {
        if k {
            ed.replace_all_uses(r, new_results[ni]);
            ni += 1;
        }
    }
    ed.erase_op(for_op);
    dropped as u64
}

fn strip_empty_scf_execute_region(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    exec_op: OpId,
) -> u64 {
    let old_results: SmallVec<[ValueId; 4]> = ed
        .module()
        .op(exec_op)
        .results
        .iter()
        .map(|&(v, _)| v)
        .collect();
    let Some(&region) = ed.module().op(exec_op).regions.first() else {
        return 0;
    };
    let keep: SmallVec<[bool; 4]> = old_results
        .iter()
        .map(|&v| !is_empty_struct(ctx, ed.module().value(v).ty))
        .collect();
    let dropped = keep.iter().filter(|&&k| !k).count();
    if dropped == 0 {
        return 0;
    }

    // Update every direct `scf.yield` of `region`'s blocks.
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    for blk in blocks {
        let tail = ed.module().block_tail(blk);
        if tail.is_valid() && ed.module().get_string(ed.module().op(tail).name) == "scf.yield" {
            let kept_yield: SmallVec<[ValueId; 4]> = ed
                .module()
                .op(tail)
                .operands
                .iter()
                .zip(keep.iter())
                .filter_map(|(u, &k)| k.then_some(u.value))
                .collect();
            ed.set_operands(tail, &kept_yield);
        }
    }

    let loc = ed.module().op(exec_op).loc;
    ed.set_loc(loc);
    let new_res_tys: SmallVec<[TypeId; 4]> = old_results
        .iter()
        .zip(keep.iter())
        .filter_map(|(&v, &k)| k.then_some(ed.module().value(v).ty))
        .collect();
    for (&r, &k) in old_results.iter().zip(keep.iter()) {
        if !k && ed.uses().has_uses(r) {
            let rty = ed.module().value(r).ty;
            let mat_op = ed.create_op_before(ctx, exec_op, "struct.make", &[], &[rty], &[]);
            let mat = ed.module().op(mat_op).results[0].0;
            ed.replace_all_uses(r, mat);
        }
    }
    let new_exec = ed.create_op_before(ctx, exec_op, "scf.execute_region", &[], &new_res_tys, &[]);
    {
        let (module, _, _) = ed.parts();
        module.region_mut(region).parent = new_exec;
        module.op_mut(new_exec).regions.push(region);
        module.op_mut(exec_op).regions.clear();
    }
    let new_results: SmallVec<[ValueId; 4]> = ed
        .module()
        .op(new_exec)
        .results
        .iter()
        .map(|&(v, _)| v)
        .collect();
    let mut ni = 0usize;
    for (&r, &k) in old_results.iter().zip(keep.iter()) {
        if k {
            ed.replace_all_uses(r, new_results[ni]);
            ni += 1;
        }
    }
    ed.erase_op(exec_op);
    dropped as u64
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
        vm::{Value, Vm},
    };

    fn run_passes(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "source failed to convert:\n{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("valid pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "passes failed:\n{}\n{text}", capture.take());
        text
    }

    #[test]
    fn dead_fields_shrinks_reorder_struct_across_private_functions_and_inserts() {
        let src = "\
func.func private @read_x(%p: struct<reorder, x: i64, dead_y: i64, dead_z: i32>) -> i64 {
  %x = struct.extract %p, x : struct<reorder, x: i64, dead_y: i64, dead_z: i32>
  func.return %x : i64
}
func.func @main(%a: i64, %b: i64, %c: i32) -> i64 {
  %s0 = struct.make %a, %b, %c : struct<reorder, x: i64, dead_y: i64, dead_z: i32>
  %s1 = struct.insert %a into %s0, dead_y : struct<reorder, x: i64, dead_y: i64, dead_z: i32>
  %r = func.call @read_x(%s1) : (struct<reorder, x: i64, dead_y: i64, dead_z: i32>) -> i64
  func.return %r : i64
}";
        let out = run_passes(src, "dead-fields, verify-structure, verify-types");
        assert!(out.contains("struct<reorder, x: i64>"), "{out}");
        assert!(!out.contains("dead_y") && !out.contains("dead_z"), "{out}");
        assert!(!out.contains("struct.insert"), "dead insert removed:\n{out}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap();
        assert_eq!(
            vm.call("main", &[Value::Int(42), Value::Int(99), Value::Int(7)]).unwrap(),
            Value::Int(42)
        );
    }

    #[test]
    fn c_layout_and_public_abi_structs_are_not_touched() {
        // Non-reorder (C layout) struct must NEVER lose fields.
        let c_src = "\
func.func private @read_x(%p: struct<x: i64, dead_y: i64>) -> i64 {
  %x = struct.extract %p, x : struct<x: i64, dead_y: i64>
  func.return %x : i64
}
func.func @main(%a: i64, %b: i64) -> i64 {
  %s = struct.make %a, %b : struct<x: i64, dead_y: i64>
  %r = func.call @read_x(%s) : (struct<x: i64, dead_y: i64>) -> i64
  func.return %r : i64
}";
        let c_out = run_passes(c_src, "dead-fields, verify-structure, verify-types");
        assert!(c_out.contains("dead_y"), "C-layout struct must stay intact:\n{c_out}");

        // Public function taking a `reorder` struct must keep its ABI intact.
        let pub_src = "\
func.func @pub_read(%p: struct<reorder, x: i64, dead_y: i64>) -> i64 {
  %x = struct.extract %p, x : struct<reorder, x: i64, dead_y: i64>
  func.return %x : i64
}";
        let pub_out = run_passes(pub_src, "dead-fields, verify-structure, verify-types");
        assert!(pub_out.contains("dead_y"), "public ABI struct must stay intact:\n{pub_out}");

        // Struct stored in memory (`llvm.alloca` + `llvm.store`) is conservatively pinned.
        let mem_src = "\
func.func @mem_read(%a: i64, %b: i64) -> i64 {
  %one = arith.constant 1 : i64
  %s = struct.make %a, %b : struct<reorder, x: i64, dead_y: i64>
  %slot = llvm.alloca %one x struct<reorder, x: i64, dead_y: i64> : (i64) -> !llvm.ptr
  llvm.store %s, %slot : struct<reorder, x: i64, dead_y: i64>, !llvm.ptr
  %loaded = llvm.load %slot : !llvm.ptr -> struct<reorder, x: i64, dead_y: i64>
  %x = struct.extract %loaded, x : struct<reorder, x: i64, dead_y: i64>
  func.return %x : i64
}";
        let mem_out = run_passes(mem_src, "dead-fields, verify-structure, verify-types");
        assert!(mem_out.contains("dead_y"), "memory-touched struct must stay intact:\n{mem_out}");
    }

    #[test]
    fn elim_empty_structs_removes_tag_params_results_calls_blocks_and_scf_for() {
        let src = "\
func.func private @with_tag(%tag: struct<>, %x: i64, %tag2: struct<reorder>) -> (struct<>, i64) {
  %c1 = arith.constant 1 : i64
  %r = arith.addi %x, %c1 : i64
  func.return %tag, %r : struct<>, i64
}
func.func private @consume_all_dead(%p: struct<reorder, unused: i64>, %x: i64) -> i64 {
  func.return %x : i64
}
func.func @main(%n: index, %x: i64) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %t0 = struct.make : struct<>
  %t1 = struct.make : struct<reorder>
  %dead = struct.make %x : struct<reorder, unused: i64>
  %base = func.call @consume_all_dead(%dead, %x) : (struct<reorder, unused: i64>, i64) -> i64
  %out_t, %sum = scf.for %i = %c0 to %n step %c1 iter_args(%lt = %t0, %acc = %base) -> (struct<>, i64) {
    %nt, %nv = func.call @with_tag(%lt, %acc, %t1) : (struct<>, i64, struct<reorder>) -> (struct<>, i64)
    scf.yield %nt, %nv : struct<>, i64
  }
  func.return %sum : i64
}";
        let out = run_passes(
            src,
            "dead-fields, elim-empty-structs, verify-structure, verify-types",
        );
        assert!(!out.contains("struct<>"), "all struct<> removed:\n{out}");
        assert!(!out.contains("struct<reorder"), "all-dead reorder struct removed:\n{out}");
        assert!(!out.contains("struct.make"), "all empty struct.make ops removed:\n{out}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap();
        assert_eq!(vm.call("main", &[Value::Int(4), Value::Int(10)]).unwrap(), Value::Int(14));
    }

    #[test]
    fn elim_empty_structs_preserves_public_abi_by_materializing_at_boundary() {
        let src = "\
func.func @public_sink(%t: struct<>, %x: i64) -> i64 {
  func.return %x : i64
}
func.func private @bridge(%t: struct<>, %x: i64) -> i64 {
  %r = func.call @public_sink(%t, %x) : (struct<>, i64) -> i64
  func.return %r : i64
}
func.func @main(%x: i64) -> i64 {
  %t = struct.make : struct<>
  %r = func.call @bridge(%t, %x) : (struct<>, i64) -> i64
  func.return %r : i64
}";
        let out = run_passes(src, "elim-empty-structs, verify-structure, verify-types");
        // Public function keeps its ABI; private `@bridge` drops its `struct<>` parameter and
        // materializes a local `struct.make` only for the call to `@public_sink`; `@main` has no `struct.make`!
        let pub_fn = &out[out.find("@public_sink").unwrap()..out.find("@bridge").unwrap()];
        let bridge_fn = &out[out.find("@bridge").unwrap()..out.find("@main").unwrap()];
        let main_fn = &out[out.find("@main").unwrap()..];
        assert!(pub_fn.contains("struct<>"), "public ABI preserved:\n{pub_fn}");
        assert!(bridge_fn.contains("@bridge(%x: i64) -> i64"), "bridge signature has no struct<> param:\n{bridge_fn}");
        assert!(!main_fn.contains("struct<>") && !main_fn.contains("struct.make"), "main has no tag:\n{main_fn}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap();
        assert_eq!(vm.call("main", &[Value::Int(77)]).unwrap(), Value::Int(77));
    }

    #[test]
    fn nested_reorder_struct_dead_fields_are_eliminated_while_c_outer_pins_inner() {
        // Non-escaping nested `struct<reorder>` inside `struct<reorder>`: both inner and outer
        // drop dead fields and retype the enclosing field cleanly.
        let src = "\
func.func private @read_nested(%o: struct<reorder, inner: struct<reorder, live: i64, dead_in: i64>, y: i64, dead_out: i32>) -> i64 {
  %in = struct.extract %o, inner : struct<reorder, inner: struct<reorder, live: i64, dead_in: i64>, y: i64, dead_out: i32>
  %a = struct.extract %in, live : struct<reorder, live: i64, dead_in: i64>
  %b = struct.extract %o, y : struct<reorder, inner: struct<reorder, live: i64, dead_in: i64>, y: i64, dead_out: i32>
  %sum = arith.addi %a, %b : i64
  func.return %sum : i64
}
func.func @main(%a: i64, %b: i64, %c: i64, %d: i32) -> i64 {
  %in = struct.make %a, %b : struct<reorder, live: i64, dead_in: i64>
  %o = struct.make %in, %c, %d : struct<reorder, inner: struct<reorder, live: i64, dead_in: i64>, y: i64, dead_out: i32>
  %r = func.call @read_nested(%o) : (struct<reorder, inner: struct<reorder, live: i64, dead_in: i64>, y: i64, dead_out: i32>) -> i64
  func.return %r : i64
}";
        let out = run_passes(src, "dead-fields, verify-structure, verify-types");
        assert!(!out.contains("dead_in"), "nested dead inner field removed:\n{out}");
        assert!(!out.contains("dead_out"), "outer dead field removed:\n{out}");
        assert!(
            out.contains("struct<reorder, inner: struct<reorder, live: i64>, y: i64>"),
            "outer struct retyped with shrunk inner struct:\n{out}"
        );
        let vm = Vm::new();
        vm.add_source(&out).unwrap();
        assert_eq!(
            vm.call("main", &[Value::Int(10), Value::Int(999), Value::Int(32), Value::Int(7)]).unwrap(),
            Value::Int(42)
        );

        // When the outer struct is C-layout (non-reorder), the inner `reorder` struct MUST stay pinned!
        let c_outer = "\
func.func private @read_c_outer(%o: struct<inner: struct<reorder, live: i64, dead_in: i64>, y: i64>) -> i64 {
  %in = struct.extract %o, inner : struct<inner: struct<reorder, live: i64, dead_in: i64>, y: i64>
  %a = struct.extract %in, live : struct<reorder, live: i64, dead_in: i64>
  func.return %a : i64
}
func.func @main(%a: i64, %b: i64, %c: i64) -> i64 {
  %in = struct.make %a, %b : struct<reorder, live: i64, dead_in: i64>
  %o = struct.make %in, %c : struct<inner: struct<reorder, live: i64, dead_in: i64>, y: i64>
  %r = func.call @read_c_outer(%o) : (struct<inner: struct<reorder, live: i64, dead_in: i64>, y: i64>) -> i64
  func.return %r : i64
}";
        let c_out = run_passes(c_outer, "dead-fields, verify-structure, verify-types");
        assert!(c_out.contains("dead_in"), "C-layout outer struct must pin inner struct:\n{c_out}");
    }
}
