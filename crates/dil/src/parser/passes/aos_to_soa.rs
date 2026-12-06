//! Automatic AoS -> SoA Layout Transformation & Hot/Cold Field Splitting (`aos-to-soa`).
//!
//! Dark structs default to `reorder` (`StructLayout::REORDER`, compiler-owned layout). When a
//! local, non-escaping array or buffer of `struct<reorder, f0: T0, f1: T1, ...>` is never passed
//! by pointer across an ABI boundary and never has a field address escape, this pass transposes
//! the Array-of-Structures (AoS) allocation into parallel per-field Structure-of-Arrays (SoA)
//! allocations (`[N]T0`, `[N]T1`, ...):
//!
//! 1. **Memref AoS -> SoA**: transforms `memref.alloc` / `memref.alloca` of `memref<... x S>`
//!    into parallel contiguous `memref<... x T_k>` buffers (only for fields that are actually
//!    read, automatically eliminating cold/write-only fields and dead `struct.make` ops).
//! 2. **Stack `llvm.alloca` AoS -> SoA**: transforms `llvm.alloca %n x S` accessed strictly via
//!    non-escaping `llvm.getelementptr %base[%idx, field_k]` + `llvm.load`/`llvm.store` into
//!    parallel contiguous `llvm.alloca %n x T_k` arrays with unit-stride element GEPs, unlocking
//!    4x-8x SIMD auto-vectorization and cutting cache-line traffic.
//!
//! **Soundness boundaries (strictly enforced):**
//! - Skips any struct without `StructLayout::REORDER` (e.g. `@repr(c)`) or with `StructLayout::PACKED`.
//! - Skips any buffer/alloca whose address or loaded aggregate escapes to a call, return, cast,
//!   pointer store, or unknown op.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index as _;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        layout::field_offsets,
        loc::TokenSpanIndex,
        module::Module,
        types::{Field, StructLayout, Type},
        value::ValueDef,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, UseSlot},
};

#[derive(Clone, Copy, Default)]
pub struct AosToSoaPass;

impl Pass for AosToSoaPass {
    fn name(&self) -> &'static str {
        "aos-to-soa"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let funcs: Vec<OpId> = {
            let m = cx.module();
            let Some(&reg) = m.op(target).regions.first() else {
                return Ok(());
            };
            let Some(&blk) = m.region(reg).blocks.first() else {
                return Ok(());
            };
            m.block_ops(blk)
                .filter(|&o| m.get_string(m.op(o).name) == "func.func" && !m.op(o).regions.is_empty())
                .collect()
        };

        let mut ed = cx.edit()?;
        let mut memrefs_split = 0u64;
        let mut allocas_split = 0u64;
        let mut cold_fields_dropped = 0u64;

        for func in funcs {
            let (ms, cd1) = transform_memref_aos(&mut ed, ctx, func);
            let (al, cd2) = transform_alloca_aos(&mut ed, ctx, func);
            memrefs_split += ms;
            allocas_split += al;
            cold_fields_dropped += cd1 + cd2;
        }

        drop(ed);
        cx.stat("memrefs_aos_to_soa", memrefs_split);
        cx.stat("allocas_aos_to_soa", allocas_split);
        cx.stat("cold_fields_dropped", cold_fields_dropped);
        Ok(())
    }
}

// ============================================================================
// Struct Helpers
// ============================================================================

fn reorder_struct_fields(ctx: &Context, ty: TypeId) -> Option<SmallVec<[Field; 3]>> {
    let Type::Struct { fields, layout } = ctx.get_type(ty.base())? else {
        return None;
    };
    if !layout.contains(StructLayout::REORDER)
        || layout.contains(StructLayout::PACKED)
        || fields.len() < 2
    {
        return None;
    }
    Some(fields.clone())
}

fn resolve_struct_extract_field(
    ctx: &Context,
    module: &Module,
    op: OpId,
    fields: &[Field],
) -> Option<usize> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let fk = module.attr_key("field");
    let (_, av) = items.iter().find(|(k, _)| *k == fk)?;
    match ctx.get_attr(*av)? {
        AttrValue::Int(id, _) => {
            let idx = usize::try_from(module.get_int(*id)?).ok()?;
            (idx < fields.len()).then_some(idx)
        }
        AttrValue::Str(s, _) => {
            let fname = module.get_string(*s);
            if let Ok(idx) = fname.parse::<usize>()
                && idx < fields.len()
            {
                return Some(idx);
            }
            fields
                .iter()
                .position(|f| f.name.is_valid() && module.get_string(f.name) == fname)
        }
        AttrValue::Id(id, _) => {
            let fname = module.get_ident(*id);
            fields
                .iter()
                .position(|f| f.name.is_valid() && module.get_string(f.name) == fname)
        }
        _ => None,
    }
}

// ============================================================================
// Case A: Memref AoS -> SoA (`memref.alloc` / `memref.alloca`)
// ============================================================================

struct MemrefSoaPlan {
    alloc_op: OpId,
    alloc_name: String,
    buf_val: ValueId,
    dims: SmallVec<[crate::parser::ir::types::Dim; 2]>,
    fields: SmallVec<[Field; 3]>,
    live_fields: Vec<usize>,
    loads: Vec<(OpId, Vec<(OpId, usize)>)>, // (load_op, [(extract_op, field_idx)])
    stores: Vec<OpId>,
    deallocs: Vec<OpId>,
    dim_ops: Vec<OpId>,
}

fn plan_memref_aos(ed: &Editor<'_>, ctx: &Context, alloc_op: OpId) -> Option<MemrefSoaPlan> {
    let m = ed.module();
    let d = m.op(alloc_op);
    let alloc_name = m.get_string(d.name);
    if alloc_name != "memref.alloc" && alloc_name != "memref.alloca" {
        return None;
    }
    if d.results.len() != 1 {
        return None;
    }
    let buf_val = d.results[0].0;
    let Type::Memref { elem, dims, attrs } =
        ctx.get_type(m.value(buf_val).ty.base())?.clone()
    else {
        return None;
    };
    if attrs.is_valid() {
        return None;
    }
    let fields = reorder_struct_fields(ctx, elem)?;

    let mut loads: Vec<(OpId, Vec<(OpId, usize)>)> = Vec::new();
    let mut stores: Vec<OpId> = Vec::new();
    let mut deallocs: Vec<OpId> = Vec::new();
    let mut dim_ops: Vec<OpId> = Vec::new();
    let mut read_fields: AHashSet<usize> = AHashSet::new();

    for u in ed.uses().uses_of(buf_val) {
        let uop = u.op;
        let ud = m.op(uop);
        let uname = m.get_string(ud.name);
        match uname {
            "memref.load" | "affine.load" if u.slot == UseSlot::Operand(0) && ud.results.len() == 1 => {
                let loaded_v = ud.results[0].0;
                let mut extracts = Vec::new();
                for lu in ed.uses().uses_of(loaded_v) {
                    let ld = m.op(lu.op);
                    if m.get_string(ld.name) != "struct.extract"
                        || lu.slot != UseSlot::Operand(0)
                        || ld.results.len() != 1
                    {
                        return None;
                    }
                    let fidx = resolve_struct_extract_field(ctx, m, lu.op, &fields)?;
                    read_fields.insert(fidx);
                    extracts.push((lu.op, fidx));
                }
                loads.push((uop, extracts));
            }
            "memref.store" | "affine.store" if u.slot == UseSlot::Operand(1) => {
                stores.push(uop);
            }
            "memref.dealloc" if u.slot == UseSlot::Operand(0) => {
                deallocs.push(uop);
            }
            "memref.dim" if u.slot == UseSlot::Operand(0) => {
                dim_ops.push(uop);
            }
            _ => return None,
        }
    }

    if loads.is_empty() && stores.is_empty() {
        return None;
    }

    let mut live_fields: Vec<usize> = read_fields.into_iter().collect();
    live_fields.sort_unstable();
    // If no field is read at all but `memref.dim` is used, keep field 0 for shape queries.
    if live_fields.is_empty() && !dim_ops.is_empty() {
        live_fields.push(0);
    }

    Some(MemrefSoaPlan {
        alloc_op,
        alloc_name: alloc_name.to_owned(),
        buf_val,
        dims,
        fields,
        live_fields,
        loads,
        stores,
        deallocs,
        dim_ops,
    })
}

fn transform_memref_aos(ed: &mut Editor<'_>, ctx: &Context, func: OpId) -> (u64, u64) {
    let allocs: Vec<OpId> = {
        let m = ed.module();
        let mut out = Vec::new();
        let mut stack = vec![func];
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        let name = m.get_string(m.op(op).name);
                        if name == "memref.alloc" || name == "memref.alloca" {
                            out.push(op);
                        }
                        if !m.op(op).regions.is_empty() {
                            stack.push(op);
                        }
                    }
                }
            }
        }
        out
    };

    let mut transformed = 0u64;
    let mut dropped_fields = 0u64;

    for alloc_op in allocs {
        if !ed.module().ops.contains(alloc_op) {
            continue;
        }
        let Some(plan) = plan_memref_aos(ed, ctx, alloc_op) else {
            continue;
        };

        let (alloc_loc, dyn_dims) = {
            let m = ed.module();
            let d = m.op(plan.alloc_op);
            (d.loc, d.operands.iter().map(|u| u.value).collect::<Vec<_>>())
        };
        ed.set_loc(alloc_loc);

        // 1. Allocate one contiguous `memref<dims x T_k>` per live field!
        let mut field_bufs: AHashMap<usize, (ValueId, TypeId)> = AHashMap::new();
        for &fidx in &plan.live_fields {
            let fty = plan.fields[fidx].ty;
            let mem_ty = ctx.intern_type(Type::Memref {
                elem: fty,
                dims: plan.dims.clone(),
                attrs: AttrId::INVALID,
            });
            let new_alloc = ed.create_op_before(
                ctx,
                plan.alloc_op,
                &plan.alloc_name,
                &dyn_dims,
                &[mem_ty],
                &[],
            );
            let new_buf = ed.module().op(new_alloc).results[0].0;
            field_bufs.insert(fidx, (new_buf, fty));
        }

        // 2. Rewrite `memref.dim %buf, %d` -> `memref.dim %buf_first, %d`.
        if let Some(&first_f) = plan.live_fields.first()
            && let Some(&(first_buf, _)) = field_bufs.get(&first_f)
        {
            for dim_op in &plan.dim_ops {
                if ed.module().ops.contains(*dim_op) {
                    ed.set_operand(*dim_op, 0, first_buf);
                }
            }
        }

        // 3. Rewrite each `memref.load`/`affine.load` + `struct.extract` directly to a field load.
        for (load_op, extracts) in &plan.loads {
            if !ed.module().ops.contains(*load_op) {
                continue;
            }
            let (load_loc, load_name, indices, load_attrs) = {
                let m = ed.module();
                let d = m.op(*load_op);
                let mut attrs = Vec::new();
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                    for &(ak, av) in items {
                        attrs.push((m.get_string(ak).to_owned(), av));
                    }
                }
                (
                    d.loc,
                    m.get_string(d.name).to_owned(),
                    d.operands[1..].iter().map(|u| u.value).collect::<Vec<_>>(),
                    attrs,
                )
            };
            let attr_refs: Vec<(&str, AttrId)> =
                load_attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            let mut per_field_loaded: AHashMap<usize, ValueId> = AHashMap::new();
            for &(ext_op, fidx) in extracts {
                if !ed.module().ops.contains(ext_op) {
                    continue;
                }
                let loaded_f = if let Some(&cached) = per_field_loaded.get(&fidx) {
                    cached
                } else {
                    let &(fbuf, fty) = field_bufs.get(&fidx).expect("live field buffer");
                    ed.set_loc(load_loc);
                    let mut ops = Vec::with_capacity(1 + indices.len());
                    ops.push(fbuf);
                    ops.extend_from_slice(&indices);
                    let fld = ed.create_op_before(ctx, *load_op, &load_name, &ops, &[fty], &attr_refs);
                    let fv = ed.module().op(fld).results[0].0;
                    per_field_loaded.insert(fidx, fv);
                    fv
                };
                let orig_ext_res = ed.module().op(ext_op).results[0].0;
                ed.replace_all_uses(orig_ext_res, loaded_f);
                ed.erase_op(ext_op);
            }
            ed.erase_op(*load_op);
        }

        // 4. Rewrite each `memref.store`/`affine.store` to per-live-field stores.
        let mut maybe_dead_makes: Vec<OpId> = Vec::new();
        for &store_op in &plan.stores {
            if !ed.module().ops.contains(store_op) {
                continue;
            }
            let (store_loc, store_name, val, indices, store_attrs, make_operands) = {
                let m = ed.module();
                let d = m.op(store_op);
                let val = d.operands[0].value;
                let indices: Vec<ValueId> = d.operands[2..].iter().map(|u| u.value).collect();
                let mut attrs = Vec::new();
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                    for &(ak, av) in items {
                        attrs.push((m.get_string(ak).to_owned(), av));
                    }
                }
                let make_ops = match m.value(val).def {
                    ValueDef::OpResult { op: def_op }
                        if m.get_string(m.op(def_op).name) == "struct.make"
                            && m.op(def_op).operands.len() == plan.fields.len() =>
                    {
                        Some((
                            def_op,
                            m.op(def_op).operands.iter().map(|u| u.value).collect::<Vec<_>>(),
                        ))
                    }
                    _ => None,
                };
                (d.loc, m.get_string(d.name).to_owned(), val, indices, attrs, make_ops)
            };
            let attr_refs: Vec<(&str, AttrId)> =
                store_attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            ed.set_loc(store_loc);
            for &fidx in &plan.live_fields {
                let &(fbuf, fty) = field_bufs.get(&fidx).expect("live field buffer");
                let fval = if let Some((_, ref mops)) = make_operands {
                    mops[fidx]
                } else {
                    let fattr = if plan.fields[fidx].name.is_valid() {
                        let sid = plan.fields[fidx].name;
                        ctx.intern_attr(AttrValue::Str(sid, TokenSpanIndex::INVALID))
                    } else {
                        let iid = ed.module().intern_int(fidx as i128);
                        ctx.intern_attr(AttrValue::Int(iid, TokenSpanIndex::INVALID))
                    };
                    let ext = ed.create_op_before(
                        ctx,
                        store_op,
                        "struct.extract",
                        &[val],
                        &[fty],
                        &[("field", fattr)],
                    );
                    ed.module().op(ext).results[0].0
                };
                let mut sops = Vec::with_capacity(2 + indices.len());
                sops.push(fval);
                sops.push(fbuf);
                sops.extend_from_slice(&indices);
                ed.create_op_before(ctx, store_op, &store_name, &sops, &[], &attr_refs);
            }
            if let Some((make_op, _)) = make_operands {
                maybe_dead_makes.push(make_op);
            }
            ed.erase_op(store_op);
        }

        // 5. Replicate `memref.dealloc` for each allocated live field buffer.
        for &dealloc_op in &plan.deallocs {
            if !ed.module().ops.contains(dealloc_op) {
                continue;
            }
            let dloc = ed.module().op(dealloc_op).loc;
            ed.set_loc(dloc);
            for &fidx in &plan.live_fields {
                let &(fbuf, _) = field_bufs.get(&fidx).expect("live field buffer");
                ed.create_op_before(ctx, dealloc_op, "memref.dealloc", &[fbuf], &[], &[]);
            }
            ed.erase_op(dealloc_op);
        }

        // 6. Clean up dead `struct.make` ops and the original AoS allocation.
        for make_op in maybe_dead_makes {
            if ed.module().ops.contains(make_op) {
                let res = ed.module().op(make_op).results[0].0;
                if ed.uses().uses_of(res).is_empty() {
                    ed.erase_op(make_op);
                }
            }
        }
        if ed.uses().uses_of(plan.buf_val).is_empty() {
            ed.erase_op(plan.alloc_op);
        }

        dropped_fields += (plan.fields.len() - plan.live_fields.len()) as u64;
        transformed += 1;
    }

    (transformed, dropped_fields)
}

// ============================================================================
// Case B: Stack `llvm.alloca %n x struct<reorder, ...>` AoS -> SoA
// ============================================================================

struct AllocaGepUse {
    gep_op: OpId,
    field_idx: usize,
    /// `None` if index 0 is a dynamic operand (`dyn_elem_idx`); `Some(c)` if static constant.
    static_elem_idx: Option<i32>,
    dyn_elem_idx: Option<ValueId>,
    /// Stores to erase if this field is dead/cold.
    stores: Vec<OpId>,
}

struct AllocaSoaPlan {
    alloca_op: OpId,
    count_val: ValueId,
    ptr_ty: TypeId,
    fields: SmallVec<[Field; 3]>,
    live_fields: Vec<usize>,
    geps: Vec<AllocaGepUse>,
    /// Intermediate 1-index element GEPs (`%ep = gep %arr[%k] : !S`) whose uses are byte-offset field GEPs.
    elem_geps: Vec<OpId>,
}

fn const_int_val(ctx: &Context, module: &Module, v: ValueId) -> Option<i64> {
    let ValueDef::OpResult { op } = module.value(v).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "arith.constant" {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let vk = module.attr_key("value");
    let (_, av) = items.iter().find(|(k, _)| *k == vk)?;
    match ctx.get_attr(*av)? {
        AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => None,
        },
        _ => None,
    }
}

fn parse_raw_gep_indices(ctx: &Context, module: &Module, op: OpId) -> Option<SmallVec<[i32; 4]>> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let rk = module.attr_key("rawConstantIndices");
    let (_, av) = items.iter().find(|(k, _)| *k == rk)?;
    let (AttrValue::DenseArray { values, .. } | AttrValue::List(values, _)) = ctx.get_attr(*av)? else {
        return None;
    };
    let mut out = SmallVec::new();
    for item in values {
        let AttrValue::Int(id, _) = item else {
            return None;
        };
        let n = i32::try_from(module.get_int(*id)?).ok()?;
        out.push(n);
    }
    Some(out)
}

fn get_elem_type_attr(ctx: &Context, module: &Module, op: OpId) -> Option<TypeId> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let ek = module.attr_key("elem_type");
    let (_, av) = items.iter().find(|(k, _)| *k == ek)?;
    let AttrValue::Type(ty, _) = ctx.get_attr(*av)? else {
        return None;
    };
    Some(*ty)
}

fn plan_alloca_aos(ed: &Editor<'_>, ctx: &Context, alloca_op: OpId) -> Option<AllocaSoaPlan> {
    let m = ed.module();
    let d = m.op(alloca_op);
    if m.get_string(d.name) != "llvm.alloca" || d.operands.len() != 1 || d.results.len() != 1 {
        return None;
    }
    let elem_ty = get_elem_type_attr(ctx, m, alloca_op)?;
    let fields = reorder_struct_fields(ctx, elem_ty)?;
    let base_val = d.results[0].0;
    let ptr_ty = m.value(base_val).ty;
    let count_val = d.operands[0].value;

    let mut geps: Vec<AllocaGepUse> = Vec::new();
    let mut elem_geps: Vec<OpId> = Vec::new();
    let mut read_fields: AHashSet<usize> = AHashSet::new();
    let offsets = field_offsets(m, ctx, elem_ty);

    let check_field_ptr_uses = |ptr_val: ValueId,
                                field_idx: usize,
                                fty: TypeId,
                                read_fields: &mut AHashSet<usize>|
     -> Option<Vec<OpId>> {
        let mut stores = Vec::new();
        for fu in ed.uses().uses_of(ptr_val) {
            let fop = fu.op;
            let fd = m.op(fop);
            let fname = m.get_string(fd.name);
            if fname == "llvm.load"
                && fu.slot == UseSlot::Operand(0)
                && fd.results.len() == 1
                && m.value(fd.results[0].0).ty == fty
            {
                read_fields.insert(field_idx);
            } else if fname == "llvm.store"
                && fu.slot == UseSlot::Operand(1)
                && fd.operands.len() == 2
                && m.value(fd.operands[0].value).ty == fty
            {
                stores.push(fop);
            } else {
                return None;
            }
        }
        Some(stores)
    };

    for u in ed.uses().uses_of(base_val) {
        let gep_op = u.op;
        let gd = m.op(gep_op);
        if m.get_string(gd.name) != "llvm.getelementptr"
            || u.slot != UseSlot::Operand(0)
            || gd.results.len() != 1
        {
            return None;
        }
        if get_elem_type_attr(ctx, m, gep_op) != Some(elem_ty) {
            return None;
        }
        let raw = parse_raw_gep_indices(ctx, m, gep_op)?;
        let (static_elem_idx, dyn_elem_idx) = if raw.first().copied() == Some(i32::MIN) {
            if gd.operands.len() != 2 {
                return None;
            }
            (None, Some(gd.operands[1].value))
        } else if let Some(&c) = raw.first() {
            if gd.operands.len() != 1 {
                return None;
            }
            (Some(c), None)
        } else {
            return None;
        };

        if raw.len() == 2 {
            // Classic 2-index struct GEP: `gep %arr[%k, field_idx] : !S`
            if raw[1] == i32::MIN || raw[1] < 0 {
                return None;
            }
            let field_idx = raw[1] as usize;
            if field_idx >= fields.len() {
                return None;
            }
            let stores =
                check_field_ptr_uses(gd.results[0].0, field_idx, fields[field_idx].ty, &mut read_fields)?;
            geps.push(AllocaGepUse {
                gep_op,
                field_idx,
                static_elem_idx,
                dyn_elem_idx,
                stores,
            });
        } else if raw.len() == 1 {
            // Dark 2-step GEP: `%ep = gep %arr[%k] : !S`, followed by `i8` byte-offset GEPs.
            let Some(ref offs) = offsets else {
                return None;
            };
            let elem_ptr = gd.results[0].0;
            let mut sub_any = false;
            for eu in ed.uses().uses_of(elem_ptr) {
                let sub_op = eu.op;
                let sd = m.op(sub_op);
                if m.get_string(sd.name) != "llvm.getelementptr"
                    || eu.slot != UseSlot::Operand(0)
                    || sd.results.len() != 1
                {
                    return None;
                }
                let Some(sub_elem) = get_elem_type_attr(ctx, m, sub_op) else {
                    return None;
                };
                if !matches!(ctx.get_type(sub_elem.base()), Some(Type::Integer(8))) {
                    return None;
                }
                let byte_off: u64 = if sd.operands.len() == 2 {
                    u64::try_from(const_int_val(ctx, m, sd.operands[1].value)?).ok()?
                } else if let Some(sraw) = parse_raw_gep_indices(ctx, m, sub_op)
                    && sraw.len() == 1
                    && sraw[0] != i32::MIN
                    && sraw[0] >= 0
                {
                    sraw[0] as u64
                } else {
                    return None;
                };
                // Match unique field at `byte_off`.
                let mut matched_fidx = None;
                for (fi, &foff) in offs.iter().enumerate() {
                    if foff == byte_off {
                        if matched_fidx.is_some() {
                            return None; // ambiguous (ZST sharing offset)
                        }
                        matched_fidx = Some(fi);
                    }
                }
                let field_idx = matched_fidx?;
                let stores = check_field_ptr_uses(
                    sd.results[0].0,
                    field_idx,
                    fields[field_idx].ty,
                    &mut read_fields,
                )?;
                geps.push(AllocaGepUse {
                    gep_op: sub_op,
                    field_idx,
                    static_elem_idx,
                    dyn_elem_idx,
                    stores,
                });
                sub_any = true;
            }
            if !sub_any {
                return None;
            }
            elem_geps.push(gep_op);
        } else {
            return None;
        }
    }

    if geps.is_empty() {
        return None;
    }

    let mut live_fields: Vec<usize> = read_fields.into_iter().collect();
    live_fields.sort_unstable();

    Some(AllocaSoaPlan {
        alloca_op,
        count_val,
        ptr_ty,
        fields,
        live_fields,
        geps,
        elem_geps,
    })
}

fn transform_alloca_aos(ed: &mut Editor<'_>, ctx: &Context, func: OpId) -> (u64, u64) {
    let allocas: Vec<OpId> = {
        let m = ed.module();
        let mut out = Vec::new();
        let mut stack = vec![func];
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        if m.get_string(m.op(op).name) == "llvm.alloca" {
                            out.push(op);
                        }
                        if !m.op(op).regions.is_empty() {
                            stack.push(op);
                        }
                    }
                }
            }
        }
        out
    };

    let mut transformed = 0u64;
    let mut dropped_fields = 0u64;

    for alloca_op in allocas {
        if !ed.module().ops.contains(alloca_op) {
            continue;
        }
        let Some(plan) = plan_alloca_aos(ed, ctx, alloca_op) else {
            continue;
        };

        let loc = ed.module().op(plan.alloca_op).loc;
        ed.set_loc(loc);

        // 1. Allocate one contiguous `llvm.alloca %n x T_k` per live field.
        let mut field_allocas: AHashMap<usize, (ValueId, TypeId)> = AHashMap::new();
        for &fidx in &plan.live_fields {
            let fty = plan.fields[fidx].ty;
            let elem_attr = ctx.intern_attr(AttrValue::Type(fty, TokenSpanIndex::INVALID));
            let new_a = ed.create_op_before(
                ctx,
                plan.alloca_op,
                "llvm.alloca",
                &[plan.count_val],
                &[plan.ptr_ty],
                &[("elem_type", elem_attr)],
            );
            field_allocas.insert(fidx, (ed.module().op(new_a).results[0].0, fty));
        }

        // 2. Rewrite GEPs for live fields into 1D unit-stride GEPs; erase dead/cold field stores & GEPs.
        for g in &plan.geps {
            if !ed.module().ops.contains(g.gep_op) {
                continue;
            }
            if let Some(&(fbase, fty)) = field_allocas.get(&g.field_idx) {
                let (gloc, orig_res) = {
                    let m = ed.module();
                    let gd = m.op(g.gep_op);
                    (gd.loc, gd.results[0].0)
                };
                ed.set_loc(gloc);
                let elem_attr = ctx.intern_attr(AttrValue::Type(fty, TokenSpanIndex::INVALID));
                let raw_val = match g.static_elem_idx {
                    Some(c) => i128::from(c),
                    None => i128::from(i32::MIN),
                };
                let raw_int = ed.module().intern_int(raw_val);
                let i32_ty = ctx.intern_type(Type::Integer(32));
                let raw_attr = ctx.intern_attr(AttrValue::DenseArray {
                    elem: i32_ty,
                    values: vec![AttrValue::Int(raw_int, TokenSpanIndex::INVALID)],
                    span: TokenSpanIndex::INVALID,
                });
                let mut operands = SmallVec::<[ValueId; 2]>::new();
                operands.push(fbase);
                if let Some(di) = g.dyn_elem_idx {
                    operands.push(di);
                }
                let new_gep = ed.create_op_before(
                    ctx,
                    g.gep_op,
                    "llvm.getelementptr",
                    &operands,
                    &[plan.ptr_ty],
                    &[("elem_type", elem_attr), ("rawConstantIndices", raw_attr)],
                );
                let new_res = ed.module().op(new_gep).results[0].0;
                ed.replace_all_uses(orig_res, new_res);
                ed.erase_op(g.gep_op);
            } else {
                // Cold/write-only field: erase its stores and dead GEP!
                for &st in &g.stores {
                    if ed.module().ops.contains(st) {
                        ed.erase_op(st);
                    }
                }
                ed.erase_op(g.gep_op);
            }
        }

        for &egep in &plan.elem_geps {
            if ed.module().ops.contains(egep) {
                let res = ed.module().op(egep).results[0].0;
                if ed.uses().uses_of(res).is_empty() {
                    ed.erase_op(egep);
                }
            }
        }

        if ed.uses().uses_of(ed.module().op(plan.alloca_op).results[0].0).is_empty() {
            ed.erase_op(plan.alloca_op);
        }

        dropped_fields += (plan.fields.len() - plan.live_fields.len()) as u64;
        transformed += 1;
    }

    (transformed, dropped_fields)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            ir::dumper::Writer,
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn run_pipeline(src: &str, spec: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "parse/convert error: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse(spec, &reg).expect("parse pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let res = pm.run(&c.ctx, &mut c.module, &consumer, &codes);
        assert!(res.is_ok(), "pipeline `{spec}` failed: {}", capture.take());
        let mut out = String::new();
        Writer::new(&mut out).write_module(&c.ctx, &c.module).unwrap();
        out
    }

    #[test]
    fn memref_reorder_struct_aos_splits_into_soa_and_drops_cold_field() {
        let src = r#"
!Particle = struct<reorder, x: i64, y: i64, cold_tag: i64>
func.func @sum_x(%n: index) -> i64 {
  %buf = memref.alloc(%n) : memref<?x!Particle>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %tag = arith.constant 999 : i64
  scf.for %i = %c0 to %n step %c1 {
    %v = arith.index_cast %i : index to i64
    %y = arith.addi %v, %v : i64
    %p = struct.make %v, %y, %tag : !Particle
    memref.store %p, %buf[%i] : memref<?x!Particle>
  }
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %p = memref.load %buf[%i] : memref<?x!Particle>
    %x = struct.extract %p, x : !Particle
    %next = arith.addi %acc, %x : i64
    scf.yield %next : i64
  }
  memref.dealloc %buf : memref<?x!Particle>
  func.return %sum : i64
}
"#;
        let out = run_pipeline(src, "aos-to-soa, verify-structure, verify-types");
        assert!(
            !out.contains("struct<reorder"),
            "expected AoS struct memref to be completely transposed to SoA:\n{out}"
        );
        assert!(
            out.contains("memref.alloc(%n) : memref<?xi64>"),
            "expected contiguous SoA memref<?xi64>:\n{out}"
        );
        // Only `x` is read -> only 1 SoA buffer allocated (`y` and `cold_tag` dropped!).
        assert_eq!(out.matches("memref.alloc(").count(), 1, "expected cold fields dropped:\n{out}");
        assert!(!out.contains("struct.make"), "expected dead struct.make erased:\n{out}");
        assert!(!out.contains("struct.extract"), "expected struct.extract erased:\n{out}");
    }

    #[test]
    fn stack_alloca_reorder_struct_aos_splits_into_contiguous_soa_arrays() {
        let src = r#"
func.func @sum_particles(%n: i64) -> i64 {
  %arr = llvm.alloca %n x struct<reorder, x: i64, y: i64, pad: i64> : (i64) -> !llvm.ptr
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %ni = arith.index_cast %n : i64 to index
  %z = arith.constant 0 : i64
  %p9 = arith.constant 7 : i64
  scf.for %i = %c0 to %ni step %c1 {
    %k = arith.index_cast %i : index to i64
    %px = llvm.getelementptr %arr[%k, 0] : (!llvm.ptr, i64) -> !llvm.ptr, struct<reorder, x: i64, y: i64, pad: i64>
    llvm.store %k, %px : i64, !llvm.ptr
    %py = llvm.getelementptr %arr[%k, 1] : (!llvm.ptr, i64) -> !llvm.ptr, struct<reorder, x: i64, y: i64, pad: i64>
    llvm.store %k, %py : i64, !llvm.ptr
    %pp = llvm.getelementptr %arr[%k, 2] : (!llvm.ptr, i64) -> !llvm.ptr, struct<reorder, x: i64, y: i64, pad: i64>
    llvm.store %p9, %pp : i64, !llvm.ptr
  }
  %sum = scf.for %i = %c0 to %ni step %c1 iter_args(%acc = %z) -> (i64) {
    %k = arith.index_cast %i : index to i64
    %px = llvm.getelementptr %arr[%k, 0] : (!llvm.ptr, i64) -> !llvm.ptr, struct<reorder, x: i64, y: i64, pad: i64>
    %vx = llvm.load %px : !llvm.ptr -> i64
    %py = llvm.getelementptr %arr[%k, 1] : (!llvm.ptr, i64) -> !llvm.ptr, struct<reorder, x: i64, y: i64, pad: i64>
    %vy = llvm.load %py : !llvm.ptr -> i64
    %s1 = arith.addi %vx, %vy : i64
    %next = arith.addi %acc, %s1 : i64
    scf.yield %next : i64
  }
  func.return %sum : i64
}
"#;
        let out = run_pipeline(src, "aos-to-soa, verify-structure, verify-types");
        assert!(
            !out.contains("struct<reorder"),
            "expected stack AoS struct alloca to be split into SoA:\n{out}"
        );
        // `x` and `y` are live (2 allocas), `pad` is write-only cold and dropped!
        assert_eq!(out.matches("llvm.alloca").count(), 2, "expected 2 SoA allocas (cold `pad` dropped):\n{out}");
        assert!(out.contains("x i64"), "expected contiguous i64 element alloca:\n{out}");
    }

    #[test]
    fn affine_memref_aos_and_byte_gep_alloca_split_to_soa() {
        let src = r#"
!Pt = struct<reorder, x: f32, y: f32>
func.func @affine_sum_x(%out: memref<16xf32> {mut}) {
  %buf = memref.alloca() : memref<16x!Pt>
  %k = arith.constant 2.0 : f32
  affine.for %i = 0 to 16 {
    %p = struct.make %k, %k : !Pt
    affine.store %p, %buf[%i] : memref<16x!Pt>
  }
  affine.for %j = 0 to 16 {
    %p = affine.load %buf[%j] : memref<16x!Pt>
    %x = struct.extract %p, x : !Pt
    affine.store %x, %out[%j] : memref<16xf32>
  }
  func.return
}
"#;
        let out = run_pipeline(src, "aos-to-soa, verify-structure, verify-types");
        assert!(!out.contains("struct<reorder"), "expected affine AoS transposed to SoA:\n{out}");
        assert!(out.contains("memref<16xf32>"), "{out}");
    }
}
