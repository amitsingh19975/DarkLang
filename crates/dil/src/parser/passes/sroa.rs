//! `sroa`: a struct that is only taken apart becomes its fields.
//!
//! ```text
//! %s = struct.make %a, %b          %x = struct.extract %s, x     =>  %x is %a
//! %t = struct.insert %v into %s, y %x = struct.extract %t, x     =>  %x = struct.extract %s, x
//!
//! ^head(%s: struct<x: i32, y: i32>):              ^head(%x: i32):
//!   %x = struct.extract %s, x               =>      …
//!   cf.br ^head(%next)                              %nx = struct.extract %next, x
//!                                                   cf.br ^head(%nx)
//! ```
//!
//! The patterns (`add_patterns`) run in `simplify`: they forward a field through `make` and
//! `insert`. The pass splits a block argument of struct type whose every use is a `struct.extract`
//! into one argument for each field used, and each branch into the block passes the fields
//! (extracted from what it passed, which the patterns then forward). That is what makes a
//! descriptor carried around a loop disappear. Unions are never split: their fields share
//! storage. A function's own parameters stay: they are its signature.

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        layout::field_offsets,
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        types::Type,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult, ShardFactory, UseIndex, UseSlot},
    rewrite::{Matchers, OpSpec, PatternSet, Rewriter},
};

/// Forwards a field through the `struct.make` and `struct.insert` that made the struct.
pub fn add_patterns(patterns: &mut PatternSet) {
    // a struct's fields, and an array's elements (named by position)
    for (extract, make, insert) in [
        ("struct.extract", "struct.make", "struct.insert"),
        ("array.extract", "array.make", "array.insert"),
    ] {
        patterns
            .on(extract)
            .named("extract-of-make")
            .run(move |rw, op| {
                let [s] = rw.operands::<1>(op)?;
                let made = rw.m().defined_by(s, make)?;
                let name = field_of(rw, op)?;
                let at = rw
                    .ctx()
                    .get_type(rw.module().value(s).ty)?
                    .field_index(rw.module(), &name)?;
                let value = rw.m().operand(made, at)?;
                rw.replace(op, &[value])
            });
        patterns
            .on(extract)
            .named("extract-of-insert")
            .run(move |rw, op| {
                let [t] = rw.operands::<1>(op)?;
                let inserted = rw.m().defined_by(t, insert)?;
                let [value, s] = rw.operands::<2>(inserted)?;
                if field_of(rw, inserted)? == field_of(rw, op)? {
                    return rw.replace(op, &[value]);
                }
                // another field: read it from before the insert
                let attr = rw.m().attr(op, "field")?.clone();
                let attr = rw.ctx().intern_attr(attr);
                let ty = rw.module().value(rw.results(op)[0]).ty;
                let made = rw.create_before(
                    op,
                    OpSpec::new(extract)
                        .operand(s)
                        .result(ty)
                        .attr("field", attr),
                );
                let read = rw.results(made)[0];
                rw.replace(op, &[read])
            });
    }
    // every field of what was just made
    patterns
        .on("struct.unpack")
        .named("unpack-of-make")
        .run(|rw, op| {
            let [s] = rw.operands::<1>(op)?;
            let made = rw.m().defined_by(s, "struct.make")?;
            let values: Vec<ValueId> = rw
                .module()
                .op(made)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            if values.len() != rw.results(op).len() {
                return None;
            }
            rw.replace(op, &values)
        });
}

/// The op that reads a part of a value of this type: a struct's field or an array's element.
fn extract_name(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Struct {
            ..
        } => Some("struct.extract"),
        Type::Array { .. } => Some("array.extract"),
        _ => None,
    }
}

/// The type of the part of `ty` called `name`.
fn field_type(module: &Module, ty: &Type, name: &str) -> Option<TypeId> {
    match ty {
        Type::Array { elem, len } => name
            .parse::<u64>()
            .ok()
            .filter(|i| len.value().is_none_or(|n| *i < n))
            .map(|_| *elem),
        Type::Struct { fields, .. } => fields
            .iter()
            .find(|f| module.get_string(f.name) == name)
            .map(|f| f.ty),
        _ => None,
    }
}

/// The field a `struct.extract` or `struct.insert` names.
fn field_of(rw: &Rewriter<'_, '_>, op: OpId) -> Option<String> {
    match rw.m().attr(op, "field")? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        _ => None,
    }
}

#[derive(Clone, Copy, Default)]
pub struct SroaPass;

impl Pass for SroaPass {
    fn name(&self) -> &'static str {
        "sroa"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<ShardFactory> {
        Some(std::sync::Arc::new(|| Box::new(SroaPass)))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        // Fast pre-check before building UseIndex via `cx.edit()`: skip if there are no allocas,
        // no `scf.for` ops with iter_args, and no aggregate block arguments anywhere under `target`.
        let has_work = {
            let m = cx.module();
            let alloca_name = m.intern_string("llvm.alloca");
            let for_name = m.intern_string("scf.for");
            let has_op = m.ops.iter().any(|(_, op)| {
                op.name == alloca_name || (op.name == for_name && op.operands.len() > 3)
            });
            has_op
                || m.blocks.iter().any(|(_, blk)| {
                    blk.args.iter().any(|&v| {
                        matches!(
                            ctx.get_type(m.value(v).ty.base()),
                            Some(Type::Struct { .. } | Type::Array { .. })
                        )
                    })
                })
        };
        if !has_work {
            cx.stat("split", 0);
            return Ok(());
        }
        let mut editor = cx.edit()?;
        let mut split = 0u64;
        // 1. Multi-field `llvm.alloca` SROA: split non-escaping struct stack slots into scalar allocas.
        split += split_llvm_allocas(&mut editor, ctx, target);
        // 1b. Erase non-escaping store-only `llvm.alloca` slots (dead stack stores left after forwarding).
        split += erase_store_only_llvm_allocas(&mut editor, target);
        // 2. `scf.for` struct `iter_arg` SROA: split struct accumulators into flat scalar `iter_args`.
        split += split_scf_for_iter_args(&mut editor, ctx, target);
        // 3. Block-argument struct/array SROA across CFG merges & loops.
        let regions = regions_under(editor.module(), target);
        for region in regions {
            loop {
                let found = candidates(editor.module(), ctx, region)
                    .into_iter()
                    .find_map(|(block, index)| {
                        plan(editor.module(), ctx, editor.uses(), block, index)
                    });
                let Some(plan) = found else { break };
                apply(&mut editor, ctx, plan);
                split += 1;
            }
        }
        drop(editor);
        cx.stat("split", split);
        Ok(())
    }
}

fn regions_under(module: &Module, target: OpId) -> Vec<RegionId> {
    ops_under(module, target)
        .into_iter()
        .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
        .filter(|&r| {
            matches!(
                module.region(r).kind,
                RegionKind::SsaCfg | RegionKind::Callable
            )
        })
        .collect()
}

/// The arguments of struct type of the blocks of `region` that are not the first.
fn candidates(module: &Module, ctx: &Context, region: RegionId) -> Vec<(BlockId, usize)> {
    let mut out = Vec::new();
    for &block in module.region(region).blocks.iter().skip(1) {
        for (i, &arg) in module.block(block).args.iter().enumerate() {
            if matches!(
                ctx.get_type(module.value(arg).ty),
                Some(Type::Struct {
                    ..
                } | Type::Array { .. })
            ) {
                out.push((block, i));
            }
        }
    }
    out
}

struct Plan {
    block: BlockId,
    index: usize,
    arg: ValueId,
    /// The `struct.extract`s (or `array.extract`s) that read it.
    extracts: Vec<OpId>,
    /// Which of the two they are.
    extract_op: &'static str,
    /// Each field read: its name and type, in order of first use.
    fields: Vec<(String, TypeId)>,
    /// The branches into the block: the op and which of its successors.
    branches: Vec<(OpId, usize)>,
}

/// How to split argument `index` of `block`, when every use is an extract (or the argument handed
/// to the block again, by a branch that loops).
fn plan(
    module: &Module,
    ctx: &Context,
    uses: &UseIndex,
    block: BlockId,
    index: usize,
) -> Option<Plan> {
    let arg = module.block(block).args[index];
    let arg_ty = ctx.get_type(module.value(arg).ty)?;
    let extract_op = extract_name(arg_ty)?;
    let mut extracts = Vec::new();
    let mut fields: Vec<(String, TypeId)> = Vec::new();
    for site in uses.uses_of(arg) {
        match site.slot {
            UseSlot::Operand(0) if module.get_string(module.op(site.op).name) == extract_op =>
            {
                let AttrValue::Str(name, _) =
                    ctx.get_attr(module.op(site.op).attrs)
                        .and_then(|a| match a {
                            AttrValue::Dict(items, _) => {
                                let key = module.attr_key("field");
                                items
                                    .iter()
                                    .find(|(k, _)| *k == key)
                                    .and_then(|(_, v)| ctx.get_attr(*v))
                            }
                            _ => None,
                        })?
                else {
                    return None;
                };
                let name = module.get_string(*name).to_owned();
                if !fields.iter().any(|(n, _)| *n == name) {
                    fields.push((name.clone(), field_type(module, arg_ty, &name)?));
                }
                extracts.push(site.op);
            }
            // handed back to this block by a branch that loops: it passes the fields instead
            UseSlot::Successor { succ, arg: at }
                if module.op(site.op).successors[succ as usize].block == block
                    && at as usize == index => {}
            _ => return None,
        }
    }
    let region = module.block(block).parent;
    let mut branches = Vec::new();
    for &b in &module.region(region).blocks {
        let tail = module.block_tail(b);
        if !tail.is_valid() {
            continue;
        }
        for (i, succ) in module.op(tail).successors.iter().enumerate() {
            if succ.block == block {
                branches.push((tail, i));
            }
        }
    }
    // an unreachable block has nothing to take the fields from
    if branches.is_empty() {
        return None;
    }
    Some(Plan {
        block,
        index,
        arg,
        extracts,
        extract_op,
        fields,
        branches,
    })
}

fn apply(editor: &mut crate::parser::pass::Editor<'_>, ctx: &Context, plan: Plan) {
    let Plan {
        block,
        index,
        arg,
        extracts,
        extract_op,
        fields,
        branches,
    } = plan;
    let attrs: Vec<AttrId> = fields
        .iter()
        .map(|(name, _)| {
            let id = editor.module().intern_string(name);
            ctx.intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
        })
        .collect();
    let new_args: Vec<ValueId> = fields
        .iter()
        .map(|(_, ty)| editor.add_block_arg(block, *ty))
        .collect();
    for &(branch, succ) in &branches {
        let incoming = editor.module().op(branch).successors[succ].args[index].value;
        for (k, (_, ty)) in fields.iter().enumerate() {
            let value = if incoming == arg {
                new_args[k]
            } else {
                let made = editor.create_op_before(
                    ctx,
                    branch,
                    extract_op,
                    &[incoming],
                    &[*ty],
                    &[("field", attrs[k])],
                );
                editor.module().op(made).results[0].0
            };
            editor.append_successor_arg(branch, succ, value);
        }
    }
    for extract in extracts {
        let result = editor.module().op(extract).results[0].0;
        let name = match ctx.get_attr(editor.module().op(extract).attrs) {
            Some(AttrValue::Dict(items, _)) => {
                let key = editor.module().attr_key("field");
                items
                    .iter()
                    .find(|(k, _)| *k == key)
                    .and_then(|(_, v)| ctx.get_attr(*v))
                    .and_then(|a| match a {
                        AttrValue::Str(id, _) => Some(editor.module().get_string(*id).to_owned()),
                        _ => None,
                    })
            }
            _ => None,
        };
        let k = fields
            .iter()
            .position(|(n, _)| Some(n) == name.as_ref())
            .expect("planned from this extract");
        editor.replace_all_uses(result, new_args[k]);
        editor.erase_op(extract);
    }
    editor.remove_block_arg(block, index, &branches);
}

// -----------------------------------------------------------------------------
// Multi-field `llvm.alloca` SROA
// -----------------------------------------------------------------------------

enum AllocaUse {
    WholeLoad(OpId),
    WholeStore(OpId),
    FieldGep { gep: OpId, field_idx: usize },
    DirectFieldLoad { op: OpId, field_idx: usize },
    DirectFieldStore { op: OpId, field_idx: usize },
}

/// Checks if `gep` indexes a single constant field of `struct_ty` (either `[0, idx]` with
/// `elem_type = struct_ty`, 1-operand `[byte_off]` with `elem_type = i8`, or 2-operand
/// `[i32::MIN]` with `elem_type = i8` and a constant byte-offset operand matching an exact field offset).
fn gep_field_index(
    module: &Module,
    ctx: &Context,
    gep: OpId,
    struct_ty: TypeId,
    field_offsets: &[u64],
    field_tys: &[TypeId],
) -> Option<usize> {
    let data = module.op(gep);
    if !matches!(data.operands.len(), 1 | 2) || data.results.len() != 1 {
        return None;
    }
    let m = Matchers::new(module, ctx);
    let elem_ty = match m.attr(gep, "elem_type")? {
        AttrValue::Type(t, _) => *t,
        _ => return None,
    };
    let indices: Vec<i128> = match m.attr(gep, "rawConstantIndices")? {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values
            .iter()
            .map(|v| match v {
                AttrValue::Int(id, _) => module.get_int(*id),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    if data.operands.len() == 1 && elem_ty == struct_ty && indices.len() == 2 && indices[0] == 0 {
        let idx = usize::try_from(indices[1]).ok()?;
        return (idx < field_tys.len()).then_some(idx);
    }
    if matches!(ctx.get_type(elem_ty.base()), Some(Type::Integer(8))) && indices.len() == 1 {
        let raw_off = if data.operands.len() == 1 {
            indices[0]
        } else if indices[0] == i128::from(i32::MIN) {
            m.const_value(data.operands[1].value)?.to_i128()?
        } else {
            return None;
        };
        let off = u64::try_from(raw_off).ok()?;
        // Ensure unique field at `off` (rejects overlapping/zero-sized ambiguity).
        let mut found = None;
        for (i, &fo) in field_offsets.iter().enumerate() {
            if fo == off {
                if found.is_some() {
                    return None;
                }
                found = Some(i);
            }
        }
        return found;
    }
    None
}

/// Splits non-escaping multi-field `llvm.alloca %c1 x struct<...>` slots into scalar `llvm.alloca`s
/// so `mem2reg` can promote every field to SSA registers.
fn split_llvm_allocas(editor: &mut crate::parser::pass::Editor<'_>, ctx: &Context, target: OpId) -> u64 {
    let allocas: Vec<OpId> = ops_under(editor.module(), target)
        .into_iter()
        .filter(|&op| editor.module().get_string(editor.module().op(op).name) == "llvm.alloca")
        .collect();
    let mut split = 0u64;
    for alloca in allocas {
        if !editor.module().op(alloca).parent.is_valid() {
            continue;
        }
        let plan = {
            let module = editor.module();
            let data = module.op(alloca);
            if data.operands.len() != 1 || data.results.len() != 1 {
                continue;
            }
            let m = Matchers::new(module, ctx);
            if m.const_value(data.operands[0].value).and_then(|c| c.to_i128()) != Some(1) {
                continue;
            }
            let Some(AttrValue::Type(elem_ty, _)) = m.attr(alloca, "elem_type") else { continue };
            let elem_ty = *elem_ty;
            let Some(Type::Struct { fields, .. }) = ctx.get_type(elem_ty.base()) else { continue };
            if fields.is_empty() || fields.len() > 16 {
                continue;
            }
            let field_info: Vec<(String, TypeId)> = fields
                .iter()
                .map(|f| (module.get_string(f.name).to_owned(), f.ty))
                .collect();
            let field_tys: Vec<TypeId> = field_info.iter().map(|(_, t)| *t).collect();
            let Some(field_offsets) = field_offsets(module, ctx, elem_ty) else { continue };
            if field_offsets.len() != field_tys.len() {
                continue;
            }
            // Unique field sitting at byte offset 0 (for direct offset-0 loads/stores without a GEP).
            let unique_off0: Option<usize> = {
                let mut found = None;
                for (i, &fo) in field_offsets.iter().enumerate() {
                    if fo == 0 {
                        if found.is_some() {
                            found = None;
                            break;
                        }
                        found = Some(i);
                    }
                }
                found
            };

            let ptr_val = data.results[0].0;
            let mut alloca_uses = Vec::new();
            let mut has_field_access = false;
            let mut safe = true;
            for site in editor.uses().uses_of(ptr_val) {
                use crate::parser::ir::dialect::op_id::LlvmOp;
                let u_op = site.op;
                let u_id = module.op(u_op).op_id;
                match (u_id, site.slot) {
                    (LlvmOp::LOAD, UseSlot::Operand(0))
                        if module.op(u_op).results.len() == 1
                            && m.attr(u_op, "volatile").is_none() =>
                    {
                        let load_ty = module.value(module.op(u_op).results[0].0).ty;
                        if load_ty == elem_ty {
                            alloca_uses.push(AllocaUse::WholeLoad(u_op));
                        } else if let Some(f0) = unique_off0
                            && load_ty == field_tys[f0]
                        {
                            has_field_access = true;
                            alloca_uses.push(AllocaUse::DirectFieldLoad { op: u_op, field_idx: f0 });
                        } else {
                            safe = false;
                            break;
                        }
                    }
                    (LlvmOp::STORE, UseSlot::Operand(1))
                        if module.op(u_op).operands.len() == 2
                            && m.attr(u_op, "volatile").is_none() =>
                    {
                        let store_ty = module.value(module.op(u_op).operands[0].value).ty;
                        if store_ty == elem_ty {
                            alloca_uses.push(AllocaUse::WholeStore(u_op));
                        } else if let Some(f0) = unique_off0
                            && store_ty == field_tys[f0]
                        {
                            has_field_access = true;
                            alloca_uses.push(AllocaUse::DirectFieldStore { op: u_op, field_idx: f0 });
                        } else {
                            safe = false;
                            break;
                        }
                    }
                    (LlvmOp::GEP, UseSlot::Operand(0)) => {
                        let Some(fidx) = gep_field_index(module, ctx, u_op, elem_ty, &field_offsets, &field_tys) else {
                            safe = false;
                            break;
                        };
                        let fty = field_tys[fidx];
                        let gep_res = module.op(u_op).results[0].0;
                        let gep_ok = editor.uses().uses_of(gep_res).iter().all(|gs| {
                            let gid = module.op(gs.op).op_id;
                            match (gid, gs.slot) {
                                (LlvmOp::LOAD, UseSlot::Operand(0)) => {
                                    module.op(gs.op).results.len() == 1
                                        && m.attr(gs.op, "volatile").is_none()
                                        && module.value(module.op(gs.op).results[0].0).ty == fty
                                }
                                (LlvmOp::STORE, UseSlot::Operand(1)) => {
                                    module.op(gs.op).operands.len() == 2
                                        && m.attr(gs.op, "volatile").is_none()
                                        && module.value(module.op(gs.op).operands[0].value).ty == fty
                                }
                                _ => false,
                            }
                        });
                        if !gep_ok {
                            safe = false;
                            break;
                        }
                        has_field_access = true;
                        alloca_uses.push(AllocaUse::FieldGep { gep: u_op, field_idx: fidx });
                    }
                    _ => {
                        safe = false;
                        break;
                    }
                }
            }
            if !safe || !has_field_access {
                continue;
            }
            Some((elem_ty, data.operands[0].value, module.value(ptr_val).ty, field_info, alloca_uses))
        };

        let Some((struct_ty, count_val, ptr_ty, field_info, alloca_uses)) = plan else { continue };
        // Create one scalar `llvm.alloca %c1 x field_ty` per field right before `alloca`.
        let mut slots: Vec<ValueId> = Vec::with_capacity(field_info.len());
        let mut field_attrs: Vec<AttrId> = Vec::with_capacity(field_info.len());
        for (fname, fty) in &field_info {
            let ty_attr = ctx.intern_attr(AttrValue::Type(*fty, TokenSpanIndex::INVALID));
            let s_op = editor.create_op_before(
                ctx,
                alloca,
                "llvm.alloca",
                &[count_val],
                &[ptr_ty],
                &[("elem_type", ty_attr)],
            );
            editor.copy_loc(s_op, alloca);
            slots.push(editor.module().op(s_op).results[0].0);
            let sid = editor.module().intern_string(fname);
            field_attrs.push(ctx.intern_attr(AttrValue::Str(sid, TokenSpanIndex::INVALID)));
        }

        for u in alloca_uses {
            match u {
                AllocaUse::FieldGep { gep, field_idx } => {
                    let res = editor.module().op(gep).results[0].0;
                    editor.replace_all_uses(res, slots[field_idx]);
                    editor.erase_op(gep);
                }
                AllocaUse::DirectFieldLoad { op, field_idx } => {
                    editor.set_operands(op, &[slots[field_idx]]);
                }
                AllocaUse::DirectFieldStore { op, field_idx } => {
                    let val = editor.module().op(op).operands[0].value;
                    editor.set_operands(op, &[val, slots[field_idx]]);
                }
                AllocaUse::WholeStore(st) => {
                    let val = editor.module().op(st).operands[0].value;
                    for (i, (_, fty)) in field_info.iter().enumerate() {
                        let ext = editor.create_op_before(
                            ctx,
                            st,
                            "struct.extract",
                            &[val],
                            &[*fty],
                            &[("field", field_attrs[i])],
                        );
                        let fv = editor.module().op(ext).results[0].0;
                        editor.create_op_before(ctx, st, "llvm.store", &[fv, slots[i]], &[], &[]);
                    }
                    editor.erase_op(st);
                }
                AllocaUse::WholeLoad(ld) => {
                    let mut fvals = Vec::with_capacity(field_info.len());
                    for (i, (_, fty)) in field_info.iter().enumerate() {
                        let fl = editor.create_op_before(ctx, ld, "llvm.load", &[slots[i]], &[*fty], &[]);
                        fvals.push(editor.module().op(fl).results[0].0);
                    }
                    let mk = editor.create_op_before(ctx, ld, "struct.make", &fvals, &[struct_ty], &[]);
                    let mk_val = editor.module().op(mk).results[0].0;
                    let old_res = editor.module().op(ld).results[0].0;
                    editor.replace_all_uses(old_res, mk_val);
                    editor.erase_op(ld);
                }
            }
        }
        editor.erase_op(alloca);
        split += 1;
    }
    split
}

/// Erases `llvm.alloca` slots whose ONLY uses are `llvm.store %v, %slot` (zero loads, zero escapes).
fn erase_store_only_llvm_allocas(editor: &mut crate::parser::pass::Editor<'_>, target: OpId) -> u64 {
    let allocas: Vec<OpId> = ops_under(editor.module(), target)
        .into_iter()
        .filter(|&op| editor.module().get_string(editor.module().op(op).name) == "llvm.alloca")
        .collect();
    let mut erased = 0u64;
    for alloca in allocas {
        if !editor.module().op(alloca).parent.is_valid() || editor.module().op(alloca).results.len() != 1 {
            continue;
        }
        let ptr = editor.module().op(alloca).results[0].0;
        let stores: Option<Vec<OpId>> = editor
            .uses()
            .uses_of(ptr)
            .iter()
            .map(|site| {
                (site.slot == UseSlot::Operand(1)
                    && editor.module().get_string(editor.module().op(site.op).name) == "llvm.store")
                    .then_some(site.op)
            })
            .collect();
        if let Some(stores) = stores {
            for st in stores {
                editor.erase_op(st);
            }
            editor.erase_op(alloca);
            erased += 1;
        }
    }
    erased
}

// -----------------------------------------------------------------------------
// `scf.for` Struct Aggregate `iter_arg` SROA
// -----------------------------------------------------------------------------

/// Splits `scf.for` struct `iter_args` into flat scalar `iter_args` whenever the loop body only
/// extracts fields from the carried struct (like `(Acc, usize)` tuples in `FastIterator` adapters).
fn split_scf_for_iter_args(editor: &mut crate::parser::pass::Editor<'_>, ctx: &Context, target: OpId) -> u64 {
    let mut split = 0u64;
    let for_name = editor.module().intern_string("scf.for");
    let mut worklist: std::collections::VecDeque<OpId> = ops_under(editor.module(), target)
        .into_iter()
        .filter(|&op| {
            let data = editor.module().op(op);
            data.name == for_name && data.operands.len() > 3
        })
        .collect();
    while let Some(op) = worklist.pop_front() {
        let candidate = (|| {
            let module = editor.module();
            if !module.ops.contains(op) || !module.op(op).parent.is_valid() {
                return None;
            }
            if module.op(op).name != for_name {
                return None;
            }
            let data = module.op(op);
            if data.operands.len() <= 3 || data.regions.len() != 1 {
                return None;
            }
            let region = data.regions[0];
            let block = *module.region(region).blocks.first()?;
            let yield_op = module.block_tail(block);
            if !yield_op.is_valid()
                || module.op(yield_op).op_id != crate::parser::ir::dialect::op_id::ScfOp::YIELD
            {
                return None;
            }
            let iter_count = data.operands.len() - 3;
            if data.results.len() != iter_count || module.block(block).args.len() != 1 + iter_count {
                return None;
            }
            for k in 0..iter_count {
                let barg = module.block(block).args[1 + k];
                let ty = module.value(barg).ty;
                let Some(Type::Struct { fields, .. }) = ctx.get_type(ty.base()) else { continue };
                if fields.is_empty() || fields.len() > 8 {
                    continue;
                }
                // Check every use of `barg` is `struct.extract` or forwarded straight to `scf.yield` slot `k`.
                let mut extracts = Vec::new();
                let mut ok = true;
                for site in editor.uses().uses_of(barg) {
                    match site.slot {
                        UseSlot::Operand(0)
                            if module.op(site.op).op_id
                                == crate::parser::ir::dialect::op_id::AggregateOp::STRUCT_EXTRACT =>
                        {
                            extracts.push(site.op);
                        }
                        UseSlot::Operand(idx) if site.op == yield_op && idx as usize == k => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || extracts.is_empty() {
                    continue;
                }
                let field_info: Vec<(String, TypeId)> = fields
                    .iter()
                    .map(|f| (module.get_string(f.name).to_owned(), f.ty))
                    .collect();
                return Some((op, block, yield_op, k, ty, field_info, extracts));
            }
            None
        })();

        let Some((for_op, body_blk, yield_op, k, struct_ty, field_info, extracts)) = candidate else {
            continue;
        };

        let field_attrs: Vec<AttrId> = field_info
            .iter()
            .map(|(n, _)| {
                let id = editor.module().intern_string(n);
                ctx.intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
            })
            .collect();

        // Extract initial field values before `scf.for`.
        let old_operands: Vec<ValueId> = editor.module().op(for_op).operands.iter().map(|u| u.value).collect();
        let old_results: Vec<ValueId> = editor.module().op(for_op).results.iter().map(|&(v, _)| v).collect();
        let old_res_tys: Vec<TypeId> = old_results.iter().map(|&v| editor.module().value(v).ty).collect();
        let init_struct = old_operands[3 + k];

        let mut init_fields = Vec::with_capacity(field_info.len());
        for (i, (_, fty)) in field_info.iter().enumerate() {
            let ext = editor.create_op_before(
                ctx,
                for_op,
                "struct.extract",
                &[init_struct],
                &[*fty],
                &[("field", field_attrs[i])],
            );
            init_fields.push(editor.module().op(ext).results[0].0);
        }

        // Build new operand & result lists replacing slot `k` with the `N` flat fields.
        let mut new_operands = Vec::with_capacity(old_operands.len() - 1 + field_info.len());
        new_operands.extend_from_slice(&old_operands[..3 + k]);
        new_operands.extend_from_slice(&init_fields);
        new_operands.extend_from_slice(&old_operands[3 + k + 1..]);

        let mut new_res_tys = Vec::with_capacity(old_res_tys.len() - 1 + field_info.len());
        new_res_tys.extend_from_slice(&old_res_tys[..k]);
        for (_, fty) in &field_info {
            new_res_tys.push(*fty);
        }
        new_res_tys.extend_from_slice(&old_res_tys[k + 1..]);

        // Create replacement `scf.for` right before `for_op`, adopt body region.
        let new_for = editor.create_op_before(ctx, for_op, "scf.for", &new_operands, &new_res_tys, &[]);
        editor.copy_loc(new_for, for_op);
        editor.adopt_region(new_for, for_op, 0);

        // Add `N` flat block args to `body_blk` (positioned at end first, then we rebuild `body_blk` arg order).
        // Actually `scf.for` expects block args `[iv, iter_0, ..., iter_{m-1}]` in order!
        // Save the remaining block args after `1 + k`, remove `[1 + k ..]`, add the `N` new args, and re-add trailing args.
        let old_bargs: Vec<ValueId> = editor.module().block(body_blk).args.to_vec();
        let trailing_tys: Vec<TypeId> = old_bargs[1 + k + 1..]
            .iter()
            .map(|&v| editor.module().value(v).ty)
            .collect();
        let old_barg = old_bargs[1 + k];

        // Append new field block args, replace `struct.extract` uses in body.
        let new_field_bargs: Vec<ValueId> = field_info
            .iter()
            .map(|(_, fty)| editor.add_block_arg(body_blk, *fty))
            .collect();

        // Update `scf.yield` operands: extract the `N` fields from old yielded value at slot `k`.
        let old_yield_ops: Vec<ValueId> = editor.module().op(yield_op).operands.iter().map(|u| u.value).collect();
        let yielded_struct = old_yield_ops[k];
        let mut yielded_fields = Vec::with_capacity(field_info.len());
        for (i, (_, fty)) in field_info.iter().enumerate() {
            if yielded_struct == old_barg {
                yielded_fields.push(new_field_bargs[i]);
            } else {
                let ext = editor.create_op_before(
                    ctx,
                    yield_op,
                    "struct.extract",
                    &[yielded_struct],
                    &[*fty],
                    &[("field", field_attrs[i])],
                );
                yielded_fields.push(editor.module().op(ext).results[0].0);
            }
        }
        let mut new_yield_ops = Vec::with_capacity(old_yield_ops.len() - 1 + field_info.len());
        new_yield_ops.extend_from_slice(&old_yield_ops[..k]);
        new_yield_ops.extend_from_slice(&yielded_fields);
        new_yield_ops.extend_from_slice(&old_yield_ops[k + 1..]);
        editor.set_operands(yield_op, &new_yield_ops);

        // Replace every `struct.extract` of `old_barg` in the body.
        for ext in extracts {
            let res = editor.module().op(ext).results[0].0;
            let fname = match Matchers::new(editor.module(), ctx).attr(ext, "field") {
                Some(AttrValue::Str(id, _)) => editor.module().get_string(*id).to_owned(),
                _ => continue,
            };
            if let Some(pos) = field_info.iter().position(|(n, _)| *n == fname) {
                editor.replace_all_uses(res, new_field_bargs[pos]);
                editor.erase_op(ext);
            }
        }

        // Reorder `body_blk` args so `[iv, before_k..., new_fields..., trailing...]` matches `scf.for`!
        let new_trailing_bargs: Vec<ValueId> = trailing_tys
            .iter()
            .map(|&ty| editor.add_block_arg(body_blk, ty))
            .collect();
        for (&old_t, &new_t) in old_bargs[1 + k + 1..].iter().zip(&new_trailing_bargs) {
            editor.replace_all_uses(old_t, new_t);
        }
        // Remove old trailing args and `old_barg` in reverse index order.
        for idx in (1 + k..old_bargs.len()).rev() {
            editor.remove_block_arg(body_blk, idx, &[]);
        }

        // Wire `new_for` results back to users of `for_op`.
        let new_for_results: Vec<ValueId> = editor.module().op(new_for).results.iter().map(|&(v, _)| v).collect();
        for i in 0..k {
            editor.replace_all_uses(old_results[i], new_for_results[i]);
        }
        let rebuilt_fields = &new_for_results[k..k + field_info.len()];
        if !editor.uses().uses_of(old_results[k]).is_empty() {
            let mk = editor.create_op_before(ctx, for_op, "struct.make", rebuilt_fields, &[struct_ty], &[]);
            let mk_val = editor.module().op(mk).results[0].0;
            editor.replace_all_uses(old_results[k], mk_val);
        }
        for i in k + 1..old_results.len() {
            editor.replace_all_uses(old_results[i], new_for_results[i - 1 + field_info.len()]);
        }
        editor.erase_op(for_op);
        worklist.push_back(new_for);
        split += 1;
    }
    split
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
    };

    const S: &str = "struct<a: i32, b: i32>";

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    #[test]
    fn a_field_is_forwarded_through_make_and_insert() {
        let src = format!(
            "func.func @f(%x: i32, %y: i32, %z: i32) -> i32 {{\n %s = struct.make %x, %y : {S}\n \
            %t = struct.insert %z into %s, a : {S}\n %a = struct.extract %t, a : {S}\n %b = struct.extract %t, b : {S}\n \
            %r = arith.addi %a, %b : i32\n func.return %r : i32\n}}"
        );
        let text = after(&src, "simplify, verify-structure, verify-types");
        assert!(!text.contains("struct."), "{text}");
        assert!(text.contains("arith.addi %z, %y"), "{text}");
    }

    const LOOP: &str = "func.func @f(%n: i32) -> i32 {\n %z = arith.constant 0 : i32\n %s0 = struct.make %z, %z : struct<a: i32, b: i32>\n \
        cf.br ^head(%s0 : struct<a: i32, b: i32>)\n^head(%s: struct<a: i32, b: i32>):\n %a = struct.extract %s, a : struct<a: i32, b: i32>\n \
        %go = arith.cmpi slt, %a, %n : i32\n cf.cond_br %go, ^body, ^done\n^body:\n %one = arith.constant 1 : i32\n \
        %a2 = arith.addi %a, %one : i32\n %s1 = struct.make %a2, %z : struct<a: i32, b: i32>\n cf.br ^head(%s1 : struct<a: i32, b: i32>)\n\
        ^done:\n func.return %a : i32\n}";

    #[test]
    fn a_struct_carried_around_a_loop_becomes_its_used_fields() {
        let text = after(LOOP, "sroa, simplify, verify-structure, verify-types");
        assert!(!text.contains("struct."), "{text}");
        // one argument of i32 for the field that is read; `b` is never carried
        assert!(text.contains("^head(%a"), "{text}");
    }

    #[test]
    fn an_element_is_forwarded_through_array_make_and_insert() {
        let src = "func.func @f(%x: i32, %y: i32, %z: i32) -> i32 {\n %s = array.make %x, %y : array<2xi32>\n \
            %t = array.insert %z into %s, 0 : array<2xi32>\n %a = array.extract %t, 0 : array<2xi32>\n %b = array.extract %t, 1 : array<2xi32>\n \
            %r = arith.addi %a, %b : i32\n func.return %r : i32\n}";
        let text = after(src, "simplify, verify-structure, verify-types");
        assert!(!text.contains("array."), "{text}");
        assert!(text.contains("arith.addi %z, %y"), "{text}");
    }

    #[test]
    fn an_array_carried_around_a_loop_becomes_its_used_elements() {
        let src = "func.func @f(%n: i32) -> i32 {\n %z = arith.constant 0 : i32\n %s0 = array.make %z, %z : array<2xi32>\n \
            cf.br ^head(%s0 : array<2xi32>)\n^head(%s: array<2xi32>):\n %a = array.extract %s, 1 : array<2xi32>\n \
            %go = arith.cmpi slt, %a, %n : i32\n cf.cond_br %go, ^body, ^done\n^body:\n %one = arith.constant 1 : i32\n \
            %a2 = arith.addi %a, %one : i32\n %s1 = array.make %z, %a2 : array<2xi32>\n cf.br ^head(%s1 : array<2xi32>)\n\
            ^done:\n func.return %a : i32\n}";
        let text = after(src, "sroa, simplify, verify-structure, verify-types");
        assert!(!text.contains("array."), "{text}");
    }

    #[test]
    fn a_struct_that_is_passed_on_whole_stays() {
        let src = "func.func private @take(struct<a: i32, b: i32>)\n\
            func.func @f(%x: i32, %c: i1) {\n %s0 = struct.make %x, %x : struct<a: i32, b: i32>\n cf.br ^next(%s0 : struct<a: i32, b: i32>)\n\
            ^next(%s: struct<a: i32, b: i32>):\n func.call @take(%s) : (struct<a: i32, b: i32>) -> ()\n func.return\n}";
        let text = after(src, "sroa, simplify, verify-structure, verify-types");
        assert!(
            text.contains("^next(%s: struct<a: i32, b: i32>)") || text.contains("struct.make"),
            "{text}"
        );
    }

    #[test]
    fn multi_field_llvm_alloca_splits_and_promotes_to_ssa() {
        let src = r#"
func.func @pair_sum(%a: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = llvm.alloca %c1 x struct<x: i64, y: i64> : (i64) -> !llvm.ptr
    %px = llvm.getelementptr %p[0, 0] : (!llvm.ptr) -> !llvm.ptr, struct<x: i64, y: i64>
    %py = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<x: i64, y: i64>
    llvm.store %a, %px : i64, !llvm.ptr
    llvm.store %b, %py : i64, !llvm.ptr
    %vx = llvm.load %px : !llvm.ptr -> i64
    %vy = llvm.load %py : !llvm.ptr -> i64
    %sum = arith.addi %vx, %vy : i64
    func.return %sum : i64
}
"#;
        let text = after(src, "sroa, simplify, sroa, simplify, verify-structure, verify-types");
        assert!(!text.contains("llvm.alloca"), "alloca must split & promote:\n{text}");
        assert!(!text.contains("llvm.load"), "loads must forward:\n{text}");
        assert!(text.contains("arith.addi %a, %b"), "must fold directly to %a + %b:\n{text}");
    }

    #[test]
    fn scf_for_struct_iter_arg_splits_into_flat_scalars() {
        let src = r#"
func.func @sum_and_count(%n: index) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %init = struct.make %z, %z : struct<acc: i64, cnt: i64>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%st = %init) -> (struct<acc: i64, cnt: i64>) {
        %a = struct.extract %st, acc : struct<acc: i64, cnt: i64>
        %c = struct.extract %st, cnt : struct<acc: i64, cnt: i64>
        %na = arith.addi %a, %c : i64
        %nc = arith.addi %c, %one : i64
        %next = struct.make %na, %nc : struct<acc: i64, cnt: i64>
        scf.yield %next : struct<acc: i64, cnt: i64>
    }
    %out = struct.extract %res, acc : struct<acc: i64, cnt: i64>
    func.return %out : i64
}
"#;
        let text = after(src, "sroa, simplify, verify-structure, verify-types");
        assert!(!text.contains("struct.make"), "struct iter_arg must flatten completely:\n{text}");
        assert!(!text.contains("struct.extract"), "struct extracts must fold away:\n{text}");
    }

    #[test]
    fn frontend_byte_gep_and_direct_offset0_alloca_splits_and_promotes() {
        let src = r#"
func.func @pair_byte_gep(%a: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = llvm.alloca %c1 x struct<x: i64, y: i64> : (i64) -> !llvm.ptr
    llvm.store %a, %p : i64, !llvm.ptr
    %py = "llvm.getelementptr"(%p) <{elem_type = i8, rawConstantIndices = [8]}> : (!llvm.ptr) -> !llvm.ptr
    llvm.store %b, %py : i64, !llvm.ptr
    %vx = llvm.load %p : !llvm.ptr -> i64
    %vy = llvm.load %py : !llvm.ptr -> i64
    %sum = arith.addi %vx, %vy : i64
    func.return %sum : i64
}
"#;
        let text = after(src, "sroa, mem2reg, simplify, verify-structure, verify-types");
        assert!(!text.contains("llvm.alloca"), "alloca must split & promote:\n{text}");
        assert!(!text.contains("llvm.load"), "loads must promote to SSA:\n{text}");
        assert!(!text.contains("llvm.store"), "stores must promote to SSA:\n{text}");
        assert!(text.contains("arith.addi %a, %b"), "must fold directly to %a + %b:\n{text}");
    }
}
