//! `cell-reuse`: Low-level Perceus / heap cell reuse (Koka, Lean 4).
//!
//! When a heap cell is freed on a path and a same-size cell is allocated shortly after:
//! 1. **Cell reuse**: replaces `free(%old); %new = alloc(N)` (and `memref.dealloc %old; %new = memref.alloc()`)
//!    with direct in-place reuse of `%old` — eliminating both the deallocation and the allocation.
//! 2. **Unchanged-field store elision**: if a field was loaded from `%old` before the `free` and the
//!    exact same SSA value is written back to the exact same byte offset / index on the reused cell
//!    (with no intervening aliasing mutation), both the redundant store and any now-dead load are erased.

use ahash::AHashMap;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        module::Module,
        types::{Dim, Type},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
    passes::purity::callee_name,
};

#[derive(Clone, Copy, Default)]
pub struct CellReusePass;

impl Pass for CellReusePass {
    fn name(&self) -> &'static str {
        "cell-reuse"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let has_work = {
            let m = cx.module();
            let dealloc = m.intern_string("memref.dealloc");
            let call = m.intern_string("func.call");
            m.ops.iter().any(|(_, op)| op.name == dealloc || op.name == call)
        };
        if !has_work {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut ed = cx.edit()?;

        let mut blocks = Vec::new();
        collect_blocks(ed.module(), target, &mut blocks);

        let mut cells_reused = 0u64;
        let mut stores_elided = 0u64;
        for blk in blocks {
            let (r, s) = reuse_in_block(&mut ed, ctx, blk);
            cells_reused += r;
            stores_elided += s;
        }
        cx.stat("cells_reused", cells_reused);
        cx.stat("unchanged_stores_elided", stores_elided);
        Ok(())
    }
}

fn collect_blocks(module: &Module, op: OpId, out: &mut Vec<BlockId>) {
    for &reg in &module.op(op).regions {
        for &blk in &module.region(reg).blocks {
            out.push(blk);
            for child in module.block_ops(blk) {
                if !module.op(child).regions.is_empty() {
                    collect_blocks(module, child, out);
                }
            }
        }
    }
}

fn const_int(ctx: &Context, module: &Module, v: ValueId) -> Option<i128> {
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
        AttrValue::Int(id, _) => module.get_int(*id),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id),
            _ => None,
        },
        _ => None,
    }
}

/// Resolves a pointer value into `(base_ptr, byte_offset)` across `llvm.getelementptr %base[%const_off], i8`.
fn ptr_base_and_offset(ctx: &Context, module: &Module, ptr: ValueId) -> (ValueId, Option<i128>) {
    let ValueDef::OpResult { op } = module.value(ptr).def else {
        return (ptr, Some(0));
    };
    if module.get_string(module.op(op).name) != "llvm.getelementptr" {
        return (ptr, Some(0));
    }
    let d = module.op(op);
    if d.operands.len() != 2 {
        return (ptr, None);
    }
    // Only handle i8 byte-offset GEPs (Dark's standard field GEP lowering).
    let elem_is_i8 = match ctx.get_attr(d.attrs) {
        Some(AttrValue::Dict(items, _)) => {
            let ek = module.attr_key("elem_type");
            items.iter().find(|(k, _)| *k == ek).is_some_and(|(_, v)| {
                matches!(
                    ctx.get_attr(*v),
                    Some(AttrValue::Type(t, _)) if matches!(ctx.get_type(t.base()), Some(Type::Integer(8)))
                )
            })
        }
        _ => false,
    };
    if !elem_is_i8 {
        return (ptr, None);
    }
    let base = d.operands[0].value;
    let Some(off) = const_int(ctx, module, d.operands[1].value) else {
        return (base, None);
    };
    let (root, base_off) = ptr_base_and_offset(ctx, module, base);
    (root, base_off.map(|bo| bo + off))
}

fn is_fixed_memref(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Memref { dims, attrs, .. }) => {
            !dark_lang_common::index::Index::is_valid(attrs)
                && dims.iter().all(|d| matches!(d, Dim::Fixed(_)))
        }
        _ => false,
    }
}

fn base_sym(sym: &str) -> &str {
    sym.split('$').next().unwrap_or(sym)
}

fn is_free_callee(sym: &str) -> bool {
    matches!(base_sym(sym), "free" | "dark_free" | "dealloc" | "freeBytes" | "free_bytes")
}

fn is_alloc_callee(sym: &str) -> bool {
    matches!(base_sym(sym), "malloc" | "dark_alloc" | "alloc" | "allocBytes" | "alloc_bytes")
}

/// Checks if a `func.call` is a known free returning `(freed_ptr, optional_const_size)`.
fn match_free_call(ctx: &Context, module: &Module, op: OpId) -> Option<(ValueId, Option<i128>)> {
    if module.get_string(module.op(op).name) != "func.call" {
        return None;
    }
    let cal = callee_name(module, ctx, op)?;
    if !is_free_callee(module.get_ident(cal)) {
        return None;
    }
    let ops = &module.op(op).operands;
    let ptr = ops.first()?.value;
    if !matches!(ctx.get_type(module.value(ptr).ty.base()), Some(Type::Ptr)) {
        return None;
    }
    let sz = ops.get(1).and_then(|u| const_int(ctx, module, u.value));
    Some((ptr, sz))
}

/// Checks if a `func.call` is a known alloc returning `(result_ptr, const_size)`.
fn match_alloc_call(ctx: &Context, module: &Module, op: OpId) -> Option<(ValueId, i128)> {
    if module.get_string(module.op(op).name) != "func.call" {
        return None;
    }
    let cal = callee_name(module, ctx, op)?;
    if !is_alloc_callee(module.get_ident(cal)) {
        return None;
    }
    let d = module.op(op);
    if d.results.len() != 1 {
        return None;
    }
    let res = d.results[0].0;
    if !matches!(ctx.get_type(module.value(res).ty.base()), Some(Type::Ptr)) {
        return None;
    }
    let sz = const_int(ctx, module, d.operands.first()?.value)?;
    (sz > 0).then_some((res, sz))
}

/// Returns constant index tuple for a `memref.load`/`memref.store` if all indices are constant ints.
fn const_memref_indices(ctx: &Context, module: &Module, idx_operands: &[crate::parser::ir::op::Use]) -> Option<Vec<i128>> {
    let mut out = Vec::with_capacity(idx_operands.len());
    for u in idx_operands {
        out.push(const_int(ctx, module, u.value)?);
    }
    Some(out)
}

#[derive(Clone)]
struct FreedMemref {
    dealloc_op: OpId,
    val: ValueId,
    ty: TypeId,
    /// Snapshot of constant-index loads from `val` valid right before `dealloc_op`.
    snapshot: AHashMap<Vec<i128>, (OpId, ValueId)>,
}

#[derive(Clone)]
struct FreedPtr {
    free_op: OpId,
    ptr: ValueId,
    size: i128,
    /// Snapshot of `(byte_offset, load_ty) -> (load_op, loaded_val)` valid right before `free_op`.
    snapshot: AHashMap<(i128, TypeId), (OpId, ValueId)>,
}

fn reuse_in_block(ed: &mut Editor<'_>, ctx: &Context, blk: BlockId) -> (u64, u64) {
    let ops: Vec<OpId> = ed.module().block_ops(blk).collect();
    if ops.len() < 2 {
        return (0, 0);
    }

    // Track known allocation sizes for pointers allocated in this block (supports 1-arg `free(%p)`).
    let mut known_ptr_sizes: AHashMap<ValueId, i128> = AHashMap::new();
    // Track live loads from memrefs & ptrs before free.
    let mut memref_loads: AHashMap<ValueId, AHashMap<Vec<i128>, (OpId, ValueId)>> = AHashMap::new();
    let mut ptr_loads: AHashMap<ValueId, AHashMap<(i128, TypeId), (OpId, ValueId)>> = AHashMap::new();

    // Available freed cells ready for reuse.
    let mut freed_memrefs: Vec<FreedMemref> = Vec::new();
    let mut freed_ptrs: Vec<FreedPtr> = Vec::new();

    // Active reused cells whose unchanged fields can be elided if written back identically.
    let mut reused_memrefs: AHashMap<ValueId, AHashMap<Vec<i128>, (OpId, ValueId)>> = AHashMap::new();
    let mut reused_ptrs: AHashMap<ValueId, AHashMap<(i128, TypeId), (OpId, ValueId)>> = AHashMap::new();

    let mut cells_reused = 0u64;
    let mut stores_elided = 0u64;
    let mut maybe_dead_loads: Vec<OpId> = Vec::new();

    for &op in &ops {
        if !ed.module().ops.contains(op) {
            continue;
        }
        let oname = ed.module().get_string(ed.module().op(op).name).to_owned();
        match oname.as_str() {
            "memref.load" => {
                let d = ed.module().op(op);
                if d.results.len() == 1 && !d.operands.is_empty() {
                    let mem = d.operands[0].value;
                    if let Some(idx) = const_memref_indices(ctx, ed.module(), &d.operands[1..]) {
                        memref_loads
                            .entry(mem)
                            .or_default()
                            .insert(idx, (op, d.results[0].0));
                    }
                }
            }
            "memref.store" => {
                let d = ed.module().op(op);
                if d.operands.len() >= 2 {
                    let val = d.operands[0].value;
                    let mem = d.operands[1].value;
                    let idx_opt = const_memref_indices(ctx, ed.module(), &d.operands[2..]);
                    // Check unchanged-field elision on a reused memref!
                    if let Some(idx) = &idx_opt
                        && let Some(snap) = reused_memrefs.get_mut(&mem)
                    {
                        if let Some(&(load_op, orig_val)) = snap.get(idx)
                            && orig_val == val
                        {
                            ed.erase_op(op);
                            maybe_dead_loads.push(load_op);
                            stores_elided += 1;
                            continue;
                        }
                        // Field overwritten with a new value: invalidate snapshot for this index.
                        snap.remove(idx);
                    } else if reused_memrefs.contains_key(&mem) {
                        // Dynamic store to reused memref invalidates its whole snapshot.
                        reused_memrefs.remove(&mem);
                    }
                    // Invalidate pre-free load tracking on mutation.
                    if let Some(idx) = idx_opt {
                        if let Some(m) = memref_loads.get_mut(&mem) {
                            m.remove(&idx);
                        }
                    } else {
                        memref_loads.remove(&mem);
                    }
                }
            }
            "memref.dealloc" => {
                let d = ed.module().op(op);
                if d.operands.len() == 1 {
                    let mem = d.operands[0].value;
                    let ty = ed.module().value(mem).ty;
                    if is_fixed_memref(ctx, ty) {
                        let snap = memref_loads.remove(&mem).unwrap_or_default();
                        freed_memrefs.push(FreedMemref { dealloc_op: op, val: mem, ty, snapshot: snap });
                    }
                }
            }
            "memref.alloc" => {
                let d = ed.module().op(op);
                if d.operands.is_empty() && d.results.len() == 1 {
                    let res = d.results[0].0;
                    let ty = ed.module().value(res).ty;
                    if let Some(pos) = freed_memrefs.iter().rposition(|f| f.ty == ty) {
                        let freed = freed_memrefs.remove(pos);
                        ed.replace_all_uses(res, freed.val);
                        ed.erase_op(freed.dealloc_op);
                        ed.erase_op(op);
                        if !freed.snapshot.is_empty() {
                            reused_memrefs.insert(freed.val, freed.snapshot);
                        }
                        cells_reused += 1;
                    }
                }
            }
            "llvm.load" => {
                let d = ed.module().op(op);
                if d.results.len() == 1 && d.operands.len() == 1 {
                    let res = d.results[0].0;
                    let res_ty = ed.module().value(res).ty;
                    let (base, off_opt) = ptr_base_and_offset(ctx, ed.module(), d.operands[0].value);
                    if let Some(off) = off_opt {
                        ptr_loads
                            .entry(base)
                            .or_default()
                            .insert((off, res_ty), (op, res));
                    }
                }
            }
            "llvm.store" => {
                let d = ed.module().op(op);
                if d.operands.len() == 2 {
                    let val = d.operands[0].value;
                    let val_ty = ed.module().value(val).ty;
                    let (base, off_opt) = ptr_base_and_offset(ctx, ed.module(), d.operands[1].value);
                    if let Some(off) = off_opt
                        && let Some(snap) = reused_ptrs.get_mut(&base)
                    {
                        if let Some(&(load_op, orig_val)) = snap.get(&(off, val_ty))
                            && orig_val == val
                        {
                            ed.erase_op(op);
                            maybe_dead_loads.push(load_op);
                            stores_elided += 1;
                            continue;
                        }
                        // Overwrote this offset: remove any cached field at `off`.
                        snap.retain(|&(o, _), _| o != off);
                    } else if reused_ptrs.contains_key(&base) {
                        reused_ptrs.remove(&base);
                    }
                    // Conservative aliasing: an unknown-offset pointer write could alias other tracked ptrs.
                    if let Some(off) = off_opt {
                        if let Some(m) = ptr_loads.get_mut(&base) {
                            m.retain(|&(o, _), _| o != off);
                        }
                    } else {
                        ptr_loads.clear();
                        reused_ptrs.clear();
                    }
                }
            }
            "func.call" => {
                if let Some((ptr, sz_opt)) = match_free_call(ctx, ed.module(), op) {
                    if let Some(sz) = sz_opt.or_else(|| known_ptr_sizes.get(&ptr).copied())
                        && sz > 0
                    {
                        let snap = ptr_loads.remove(&ptr).unwrap_or_default();
                        freed_ptrs.push(FreedPtr { free_op: op, ptr, size: sz, snapshot: snap });
                    } else {
                        ptr_loads.clear();
                        reused_ptrs.clear();
                    }
                } else if let Some((res, sz)) = match_alloc_call(ctx, ed.module(), op) {
                    if let Some(pos) = freed_ptrs.iter().rposition(|f| f.size == sz) {
                        let freed = freed_ptrs.remove(pos);
                        ed.replace_all_uses(res, freed.ptr);
                        ed.erase_op(freed.free_op);
                        ed.erase_op(op);
                        known_ptr_sizes.insert(freed.ptr, sz);
                        if !freed.snapshot.is_empty() {
                            reused_ptrs.insert(freed.ptr, freed.snapshot);
                        }
                        cells_reused += 1;
                    } else {
                        known_ptr_sizes.insert(res, sz);
                    }
                } else {
                    // Arbitrary call may mutate heap memory: clear snapshots (keep freed cells only if
                    // we know the call didn't touch them; conservatively clear pending snapshots).
                    memref_loads.clear();
                    ptr_loads.clear();
                    reused_memrefs.clear();
                    reused_ptrs.clear();
                }
            }
            _ => {
                // Any side-effecting op or region op invalidates pending unchanged-field snapshots.
                if !ed.module().op(op).regions.is_empty()
                    || matches!(oname.as_str(), "func.call_indirect" | "dyn.call" | "llvm.intr.memcpy" | "llvm.intr.memset")
                {
                    memref_loads.clear();
                    ptr_loads.clear();
                    reused_memrefs.clear();
                    reused_ptrs.clear();
                }
            }
        }
    }

    // Clean up any loads (and single-use GEPs) made dead by eliding unchanged-field stores.
    for load_op in maybe_dead_loads {
        if !ed.module().ops.contains(load_op) {
            continue;
        }
        let res = ed.module().op(load_op).results[0].0;
        if ed.uses().uses_of(res).is_empty() {
            let maybe_gep = ed
                .module()
                .op(load_op)
                .operands
                .first()
                .and_then(|u| match ed.module().value(u.value).def {
                    ValueDef::OpResult { op } if ed.module().get_string(ed.module().op(op).name) == "llvm.getelementptr" => {
                        Some((op, u.value))
                    }
                    _ => None,
                });
            ed.erase_op(load_op);
            if let Some((gep_op, gep_val)) = maybe_gep
                && ed.module().ops.contains(gep_op)
                && ed.uses().uses_of(gep_val).is_empty()
            {
                ed.erase_op(gep_op);
            }
        }
    }

    // Also clean up any dead GEPs whose stores were elided.
    for op in ops_under(ed.module(), ed.module().root) {
        if !ed.module().ops.contains(op) || ed.module().op(op).parent != blk {
            continue;
        }
        if ed.module().get_string(ed.module().op(op).name) == "llvm.getelementptr"
            && let Some(&(res, _)) = ed.module().op(op).results.first()
            && ed.uses().uses_of(res).is_empty()
        {
            ed.erase_op(op);
        }
    }

    (cells_reused, stores_elided)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::pass::{PassManager, PassTarget, Pipeline};
    use crate::vm::{Value, Vm};

    fn run_reuse(src: &str) -> String {
        let mut out = crate::testing::convert::run(src);
        assert!(out.diagnostics.is_empty(), "convert failed:\n{}", out.diagnostics);
        let mut pipeline = Pipeline::new(PassTarget::Module);
        pipeline.add(CellReusePass);
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = dark_lang_diagnostics::consumer::StringConsumer::new();
        let consumer: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&out.ctx, &mut out.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("cell-reuse failed:\n{}", capture.take()));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&out.ctx, &out.module)
            .unwrap();
        text
    }

    #[test]
    fn cell_reuse_reuses_freed_memref_and_elides_unchanged_field_stores() {
        let src = r#"
func.func @inc_first(%old: memref<3xi64> {own}) -> memref<3xi64> attributes {res_attrs = [{own}]} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one = arith.constant 1 : i64
  %f0 = memref.load %old[%c0] : memref<3xi64>
  %f1 = memref.load %old[%c1] : memref<3xi64>
  %f2 = memref.load %old[%c2] : memref<3xi64>
  memref.dealloc %old : memref<3xi64>
  %new = memref.alloc() : memref<3xi64>
  %f0_inc = arith.addi %f0, %one : i64
  memref.store %f0_inc, %new[%c0] : memref<3xi64>
  memref.store %f1, %new[%c1] : memref<3xi64>
  memref.store %f2, %new[%c2] : memref<3xi64>
  func.return %new : memref<3xi64>
}
func.func @main() -> i64 {
  %m = memref.alloc() : memref<3xi64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %v10 = arith.constant 10 : i64
  %v20 = arith.constant 20 : i64
  %v30 = arith.constant 30 : i64
  memref.store %v10, %m[%c0] : memref<3xi64>
  memref.store %v20, %m[%c1] : memref<3xi64>
  memref.store %v30, %m[%c2] : memref<3xi64>
  %m2 = func.call @inc_first(%m) : (memref<3xi64>) -> memref<3xi64>
  %a = memref.load %m2[%c0] : memref<3xi64>
  %b = memref.load %m2[%c1] : memref<3xi64>
  %c = memref.load %m2[%c2] : memref<3xi64>
  memref.dealloc %m2 : memref<3xi64>
  %s1 = arith.addi %a, %b : i64
  %s2 = arith.addi %s1, %c : i64
  func.return %s2 : i64
}
"#;
        let out = run_reuse(src);
        let inc = &out[out.find("func.func @inc_first").unwrap()..out.find("func.func @main").unwrap()];
        assert!(!inc.contains("memref.dealloc"), "dealloc must be eliminated:\n{inc}");
        assert!(!inc.contains("memref.alloc"), "alloc must be eliminated:\n{inc}");
        // Only field 0 changed: 1 load + 1 store remain (fields 1 and 2 elided!).
        assert_eq!(inc.matches("memref.store").count(), 1, "unchanged field stores must be elided:\n{inc}");
        assert_eq!(inc.matches("memref.load").count(), 1, "dead unchanged loads must be elided:\n{inc}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("main", &[]).unwrap(), Value::Int(61));
    }

    #[test]
    fn cell_reuse_reuses_dark_free_and_dark_alloc_pointer_cells_in_place() {
        let src = r#"
func.func private @dark_alloc(i64) -> !llvm.ptr
func.func private @dark_free(!llvm.ptr, i64)

func.func @bump_node(%old: !llvm.ptr) -> !llvm.ptr {
  %c24 = arith.constant 24 : i64
  %c8 = arith.constant 8 : i64
  %c16 = arith.constant 16 : i64
  %one = arith.constant 1 : i64
  %p1 = llvm.getelementptr %old[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %p2 = llvm.getelementptr %old[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %val = llvm.load %old : !llvm.ptr -> i64
  %left = llvm.load %p1 : !llvm.ptr -> i64
  %right = llvm.load %p2 : !llvm.ptr -> i64
  func.call @dark_free(%old, %c24) : (!llvm.ptr, i64) -> ()
  %new = func.call @dark_alloc(%c24) : (i64) -> !llvm.ptr
  %np1 = llvm.getelementptr %new[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %np2 = llvm.getelementptr %new[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %val2 = arith.addi %val, %one : i64
  llvm.store %val2, %new : i64, !llvm.ptr
  llvm.store %left, %np1 : i64, !llvm.ptr
  llvm.store %right, %np2 : i64, !llvm.ptr
  func.return %new : !llvm.ptr
}
"#;
        let out = run_reuse(src);
        let bump = &out[out.find("func.func @bump_node").unwrap()..];
        assert!(!bump.contains("func.call @dark_free"), "dark_free must be eliminated:\n{bump}");
        assert!(!bump.contains("func.call @dark_alloc"), "dark_alloc must be eliminated:\n{bump}");
        assert_eq!(bump.matches("llvm.store").count(), 1, "only changed field 0 should be stored:\n{bump}");
        assert_eq!(bump.matches("llvm.load").count(), 1, "unchanged field loads must be elided:\n{bump}");
    }
}
