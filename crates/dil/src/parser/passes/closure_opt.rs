//! Closure environment optimizations (`closure-opt`):
//!
//! 1. **Interprocedural Heap-to-Stack Closure Env Promotion**: using `place_infer` and a sound
//!    interprocedural parameter non-escape fixed-point, promotes non-escaping closure environments
//!    allocated with `memref.alloc(N) + memref.leak + memref.as_ptr` to `llvm.alloca 1 x array<Nxi8>`.
//!    - When the closure's `$drop` function only frees the env block, replaces `env[0]` with null
//!      so `drop_glue` becomes a no-op and vanishes.
//!    - When `$drop` also drops captured values (e.g. `Vec`), clones `$drop` into `$drop$stack`
//!      without the trailing `memref.from_ptr` + `memref.dealloc` and stores `@$drop$stack` at `env[0]`.
//! 2. **`{env_drop}` Header Forwarding**: forwards constant `env[0]` drop-hook stores (`llvm.mlir.zero`
//!    or `func.constant @drop`) on local `llvm.alloca` environments directly to `llvm.load %env`,
//!    exposing dead `drop_glue` checks and direct `@$drop` calls to `simplify` and `inline`.
//! 3. **Direct-Closure Lambda Lifting & Drop-Header Elision**: for private, non-address-taken `$cl`
//!    functions whose every direct `func.call @cl(%slot, ...)` passes a local `llvm.alloca` stack
//!    environment with null drop header (`env[0] == null`) and 1..=4 scalar/pointer captures, lifts
//!    the capture fields into flat SSA parameters of `@cl`, rewrites all call sites, and erases the
//!    stack environment and its 8-byte drop header.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index as _, value_store::IdentifierId};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, TypeId, ValueId},
        layout::field_offsets,
        loc::TokenSpanIndex,
        module::Module,
        op::Param,
        types::{Type, TypeSig},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place, UseSlot},
    passes::{place_infer, purity::callee_name},
    rewrite::Matchers,
};

#[derive(Debug, Default)]
pub struct ClosureOptPass;

impl Pass for ClosureOptPass {
    fn name(&self) -> &'static str {
        "closure-opt"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let inferred = place_infer::infer(cx.module(), ctx);
        let mut ed = cx.edit()?;

        let promoted = promote_heap_closure_envs(&mut ed, ctx, target, &inferred);
        let forwarded = forward_env_drop_headers(&mut ed, ctx, target);
        let lifted = lambda_lift_direct_closures(&mut ed, ctx, target);

        cx.stat("closures.heap_to_stack", promoted);
        cx.stat("closures.env_header_forwarded", forwarded);
        cx.stat("closures.lambda_lifted", lifted);
        Ok(())
    }
}

/// Looks up an attribute by name on `op`.
fn attr_of<'a>(ctx: &'a Context, m: &Module, op: OpId, name: &str) -> Option<&'a AttrValue> {
    let key = m.attr_key(name);
    match ctx.get_attr(m.op(op).attrs)? {
        AttrValue::Dict(items, _) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v)),
        _ => None,
    }
}

fn has_attr(ctx: &Context, m: &Module, op: OpId, name: &str) -> bool {
    attr_of(ctx, m, op, name).is_some()
}

fn is_private_func(m: &Module, ctx: &Context, fop: OpId) -> bool {
    match attr_of(ctx, m, fop, "sym_visibility") {
        Some(AttrValue::Str(s, _)) => m.get_string(*s) == "private",
        _ => false,
    }
}

/// Extracts the constant byte offset of an `llvm.getelementptr %base[off]` over `i8`.
fn gep_byte_offset(ctx: &Context, m: &Module, op: OpId) -> Option<(ValueId, u64)> {
    if m.get_string(m.op(op).name) != "llvm.getelementptr" || m.op(op).operands.len() != 1 {
        return None;
    }
    let Some(AttrValue::Type(elem_ty, _)) = attr_of(ctx, m, op, "elem_type") else {
        return None;
    };
    if !matches!(ctx.get_type(elem_ty.base()), Some(Type::Integer(8))) {
        return None;
    }
    let indices = match attr_of(ctx, m, op, "rawConstantIndices")? {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values,
        _ => return None,
    };
    if indices.len() != 1 {
        return None;
    }
    let idx_attr = match &indices[0] {
        AttrValue::Typed { value, .. } => ctx.get_attr(*value)?,
        other => other,
    };
    let off = match idx_attr {
        AttrValue::Int(n, _) => u64::try_from(m.get_int(*n)?).ok()?,
        _ => return None,
    };
    Some((m.op(op).operands[0].value, off))
}

/// Unwraps `builtin.unrealized_conversion_cast` to check if `v` comes from `func.constant @sym`.
fn func_constant_sym(ctx: &Context, m: &Module, mut v: ValueId) -> Option<IdentifierId> {
    for _ in 0..4 {
        let ValueDef::OpResult { op: def_op } = m.value(v).def else {
            return None;
        };
        match m.get_string(m.op(def_op).name) {
            "builtin.unrealized_conversion_cast" => {
                v = m.op(def_op).operands.first()?.value;
            }
            "func.constant" => {
                return match attr_of(ctx, m, def_op, "value") {
                    Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
                    _ => None,
                };
            }
            _ => return None,
        }
    }
    None
}

/// Computes `(func_sym, param_idx)` pairs that are provably non-escaping across all defined
/// functions in `module` (combining `place_infer::Inferred.keeps` with a sound fixed-point).
fn compute_non_escaping_params(
    ed: &Editor<'_>,
    ctx: &Context,
    inferred: &place_infer::Inferred,
) -> AHashMap<IdentifierId, Vec<bool>> {
    let m = ed.module();
    let func_sym = m.intern_string("func.func");
    let mut funcs: Vec<(IdentifierId, OpId, usize)> = Vec::new();
    let mut sym_to_op: AHashMap<IdentifierId, OpId> = AHashMap::new();
    for op in ops_under(m, m.root) {
        let d = m.op(op);
        if d.name == func_sym && d.sym_name.is_valid() && !d.regions.is_empty() {
            let entry = m.region(d.regions[0]).blocks[0];
            let nparams = m.block(entry).args.len();
            funcs.push((d.sym_name, op, nparams));
            sym_to_op.insert(d.sym_name, op);
        }
    }

    // Start optimistically (`true` = non-escaping) for defined functions, then monotonically
    // mark escaping (`false`) until fixed-point. Unknown/extern callees are always escaping.
    let mut non_esc: AHashMap<IdentifierId, Vec<bool>> = funcs
        .iter()
        .map(|&(sym, fop, n)| {
            let mut flags = vec![true; n];
            // If `place_infer` says param `from` is kept in any other param, it escapes.
            if let Some(keeps) = inferred.keeps.get(&fop) {
                for &(_, from) in keeps {
                    if from < n {
                        flags[from] = false;
                    }
                }
            }
            (sym, flags)
        })
        .collect();

    let mut changed = true;
    for _ in 0..16 {
        if !changed {
            break;
        }
        changed = false;
        for &(sym, fop, n) in &funcs {
            let entry = m.region(m.op(fop).regions[0]).blocks[0];
            for pi in 0..n {
                if !non_esc[&sym][pi] {
                    continue;
                }
                let pval = m.block(entry).args[pi];
                if !value_is_non_escaping(ed, ctx, pval, &non_esc, None) {
                    non_esc.get_mut(&sym).unwrap()[pi] = false;
                    changed = true;
                }
            }
        }
    }
    non_esc
}

/// Checks whether every transitive use of `root_val` is provably non-escaping.
/// If `allow_store_to_slot` is `Some(slot)`, `llvm.store %val, %slot` (and GEPs of `slot`) is allowed.
fn value_is_non_escaping(
    ed: &Editor<'_>,
    ctx: &Context,
    root_val: ValueId,
    non_esc: &AHashMap<IdentifierId, Vec<bool>>,
    allow_store_to_slot: Option<ValueId>,
) -> bool {
    let m = ed.module();
    let mut seen: AHashSet<ValueId> = AHashSet::new();
    let mut work: Vec<ValueId> = vec![root_val];

    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for site in ed.uses().uses_of(v) {
            let UseSlot::Operand(idx) = site.slot else {
                return false;
            };
            let op = site.op;
            let d = m.op(op);
            let name = m.get_string(d.name);
            match (name, idx) {
                // Pure reads / comparisons / address-inspection of the env pointer.
                ("llvm.load", 0)
                | ("llvm.icmp", _)
                | ("llvm.ptrtoint", 0)
                | ("arith.cmpi", _) => {}
                // Writing into the closure's own slot (only allowed for the promoted env itself).
                ("llvm.store", 1) => {
                    if allow_store_to_slot.is_none() {
                        return false;
                    }
                }
                // Projections / casts / tuple packing propagate tracking to their result.
                ("struct.extract", 0)
                | ("struct.make", _)
                | ("llvm.getelementptr", 0)
                | ("builtin.unrealized_conversion_cast", 0) => {
                    for &(r, _) in &d.results {
                        work.push(r);
                    }
                }
                // Branching with block args: follow the corresponding target block arg.
                ("cf.br", _) => {
                    let Some(succ) = d.successors.first() else {
                        return false;
                    };
                    let Some(&arg_v) = m.block(succ.block).args.get(idx as usize) else {
                        return false;
                    };
                    work.push(arg_v);
                }
                // Indirect call: calling the closure (`idx == 0` is fn_ptr, `idx == 1` is `%env`)
                // or calling its `{env_drop}` hook (`idx == 0` or `idx == 1`) does not escape `%env`.
                ("func.call_indirect", 0 | 1) => {}
                // Direct call: safe iff callee is defined in module and param `idx` is non-escaping.
                ("func.call", i) => {
                    let Some(csym) = callee_name(m, ctx, op) else {
                        return false;
                    };
                    let ok = non_esc
                        .get(&csym)
                        .and_then(|flags| flags.get(i as usize))
                        .copied()
                        .unwrap_or(false);
                    if !ok {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// Checks if a `$drop` function only frees `%env` (`arith.constant` + `memref.from_ptr` + `memref.dealloc` + `func.return`)
/// and returns the `(from_ptr_op, dealloc_op)` pair if it has a removable trailing env free.
fn analyze_env_drop_fn(m: &Module, drop_fop: OpId) -> Option<(bool, OpId, OpId)> {
    let reg = *m.op(drop_fop).regions.first()?;
    let blocks = &m.region(reg).blocks;
    let entry = *blocks.first()?;
    let env_arg = *m.block(entry).args.first()?;

    let mut from_ptr_op: Option<OpId> = None;
    let mut dealloc_op: Option<OpId> = None;
    let mut has_other_ops = false;

    for op in ops_under(m, drop_fop) {
        if op == drop_fop {
            continue;
        }
        let d = m.op(op);
        let name = m.get_string(d.name);
        match name {
            "arith.constant" | "func.return" => {}
            "memref.from_ptr" if d.operands.first().is_some_and(|u| u.value == env_arg) => {
                if from_ptr_op.is_some() {
                    return None;
                }
                from_ptr_op = Some(op);
            }
            "memref.dealloc" => {
                if dealloc_op.is_some() {
                    return None;
                }
                dealloc_op = Some(op);
            }
            _ => {
                has_other_ops = true;
            }
        }
    }

    let fp = from_ptr_op?;
    let da = dealloc_op?;
    let fp_res = m.op(fp).results.first()?.0;
    if m.op(da).operands.first()?.value != fp_res {
        return None;
    }
    let pure_free = !has_other_ops && blocks.len() == 1;
    Some((pure_free, fp, da))
}

/// Returns the set of blocks in `fop` that cannot reach themselves in the CFG (i.e. execute at most once per call).
fn non_loop_blocks(m: &Module, fop: OpId) -> AHashSet<BlockId> {
    let reg = m.op(fop).regions[0];
    let blocks = &m.region(reg).blocks;
    let mut succs: AHashMap<BlockId, SmallVec<[BlockId; 2]>> = AHashMap::new();
    for &b in blocks {
        let mut s = SmallVec::new();
        let tail = m.block(b).tail;
        if tail.is_valid() {
            for succ in &m.op(tail).successors {
                s.push(succ.block);
            }
        }
        succs.insert(b, s);
    }
    let mut acyclic = AHashSet::new();
    for &start in blocks {
        // BFS from `start`'s successors; if `start` is reachable, `start` is in a cycle.
        let mut visited = AHashSet::new();
        let mut work: Vec<BlockId> = succs.get(&start).map(|s| s.to_vec()).unwrap_or_default();
        let mut in_cycle = false;
        while let Some(cur) = work.pop() {
            if cur == start {
                in_cycle = true;
                break;
            }
            if visited.insert(cur)
                && let Some(nexts) = succs.get(&cur)
            {
                work.extend(nexts.iter().copied());
            }
        }
        if !in_cycle {
            acyclic.insert(start);
        }
    }
    acyclic
}

/// Phase 1: Interprocedural Heap-to-Stack Closure Env Promotion (#2).
fn promote_heap_closure_envs(
    ed: &mut Editor<'_>,
    ctx: &Context,
    target: OpId,
    inferred: &place_infer::Inferred,
) -> u64 {
    const MAX_STACK_BYTES: u64 = 4096;

    let non_esc = compute_non_escaping_params(ed, ctx, inferred);

    struct Plan {
        alloc_op: OpId,
        leak_op: OpId,
        as_ptr_op: OpId,
        ptr_val: ValueId,
        entry_blk: BlockId,
        size_bytes: u64,
        hdr_store_op: OpId,
        drop_sym: IdentifierId,
        drop_fop: OpId,
        pure_free: bool,
    }

    let plans: Vec<Plan> = {
        let m = ed.module();
        let matchers = Matchers::new(m, ctx);
        let func_sym = m.intern_string("func.func");
        let mut sym_to_fop: AHashMap<IdentifierId, OpId> = AHashMap::new();
        let mut funcs: Vec<OpId> = Vec::new();
        for op in ops_under(m, m.root) {
            let d = m.op(op);
            if d.name == func_sym && d.sym_name.is_valid() && !d.regions.is_empty() {
                sym_to_fop.insert(d.sym_name, op);
            }
        }
        for op in ops_under(m, target) {
            let d = m.op(op);
            if d.name == func_sym && !d.regions.is_empty() {
                funcs.push(op);
            }
        }

        let mut out = Vec::new();
        for fop in funcs {
            let reg = m.op(fop).regions[0];
            let entry_blk = m.region(reg).blocks[0];
            let acyclic = non_loop_blocks(m, fop);
            // Promote allocations in any non-loop block (the `llvm.alloca` is hoisted to `entry_blk`).
            for &blk in &m.region(reg).blocks {
                if !acyclic.contains(&blk) {
                    continue;
                }
                let mut cur = m.block(blk).head;
                while cur.is_valid() {
                    let op = cur;
                    cur = m.op(op).next;
                    if m.get_string(m.op(op).name) != "memref.alloc" || m.op(op).operands.len() != 1 {
                        continue;
                    }
                    let Some(size_i) = matchers.const_int(m.op(op).operands[0].value) else {
                        continue;
                    };
                    let Ok(size_bytes) = u64::try_from(size_i) else {
                        continue;
                    };
                    if size_bytes == 0 || size_bytes > MAX_STACK_BYTES {
                        continue;
                    }
                    let Some(&(buf_val, _)) = m.op(op).results.first() else {
                        continue;
                    };
                    // Must flow exclusively into `memref.leak` -> `memref.as_ptr`.
                    let buf_uses = ed.uses().uses_of(buf_val);
                    if buf_uses.len() != 1 {
                        continue;
                    }
                    let leak_op = buf_uses[0].op;
                    if m.get_string(m.op(leak_op).name) != "memref.leak" {
                        continue;
                    }
                    let Some(&(leaked_val, _)) = m.op(leak_op).results.first() else {
                        continue;
                    };
                    let leak_uses = ed.uses().uses_of(leaked_val);
                    if leak_uses.len() != 1 {
                        continue;
                    }
                    let as_ptr_op = leak_uses[0].op;
                    if m.get_string(m.op(as_ptr_op).name) != "memref.as_ptr" {
                        continue;
                    }
                    let Some(&(ptr_val, _)) = m.op(as_ptr_op).results.first() else {
                        continue;
                    };

                    // Find the unique offset-0 `llvm.store %hook, %ptr` in `blk` storing an `env_drop` hook.
                    let mut hdr_store: Option<(OpId, IdentifierId, OpId)> = None;
                    let mut bad_offset0 = false;
                    for site in ed.uses().uses_of(ptr_val) {
                        if m.get_string(m.op(site.op).name) == "llvm.store"
                            && matches!(site.slot, UseSlot::Operand(1))
                        {
                            if hdr_store.is_some() || m.op(site.op).parent != blk {
                                bad_offset0 = true;
                                break;
                            }
                            let stored_val = m.op(site.op).operands[0].value;
                            let Some(dsym) = func_constant_sym(ctx, m, stored_val) else {
                                bad_offset0 = true;
                                break;
                            };
                            let Some(&dfop) = sym_to_fop.get(&dsym) else {
                                bad_offset0 = true;
                                break;
                            };
                            if !has_attr(ctx, m, dfop, "env_drop") {
                                bad_offset0 = true;
                                break;
                            }
                            hdr_store = Some((site.op, dsym, dfop));
                        }
                    }
                    if bad_offset0 {
                        continue;
                    }
                    let Some((hdr_store_op, drop_sym, drop_fop)) = hdr_store else {
                        continue;
                    };
                    let Some((pure_free, _, _)) = analyze_env_drop_fn(m, drop_fop) else {
                        continue;
                    };
                    if !value_is_non_escaping(ed, ctx, ptr_val, &non_esc, Some(ptr_val)) {
                        continue;
                    }
                    out.push(Plan {
                        alloc_op: op,
                        leak_op,
                        as_ptr_op,
                        ptr_val,
                        entry_blk,
                        size_bytes,
                        hdr_store_op,
                        drop_sym,
                        drop_fop,
                        pure_free,
                    });
                }
            }
        }
        out
    };

    if plans.is_empty() {
        return 0;
    }

    let i8_ty = ctx.intern_type(Type::Integer(8));
    let i64_ty = ctx.intern_type(Type::Integer(64));
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let mut stack_drop_clones: AHashMap<IdentifierId, IdentifierId> = AHashMap::new();
    let mut promoted = 0u64;

    for p in plans {
        if !ed.module().ops.contains(p.alloc_op) || !ed.module().ops.contains(p.hdr_store_op) {
            continue;
        }
        let loc = ed.module().op(p.alloc_op).loc;
        ed.set_loc(loc);

        let entry_place = match ed.module().block(p.entry_blk).head {
            h if h.is_valid() => Place::Before(h),
            _ => Place::End(p.entry_blk),
        };

        // 1. Update `env[0]` drop header: null if pure-free, or cloned `@$drop$stack` if it drops captures.
        if p.pure_free {
            let null_op = ed.create_op_at(ctx, entry_place, "llvm.mlir.zero", &[], &[ptr_ty], &[], &[]);
            let null_val = ed.module().op(null_op).results[0].0;
            ed.set_operand(p.hdr_store_op, 0, null_val);
        } else {
            let stack_sym = if let Some(&cached) = stack_drop_clones.get(&p.drop_sym) {
                cached
            } else {
                let base_name = ed.module().get_ident(p.drop_sym).to_owned();
                let clone_name = format!("{base_name}$stack");
                let clone_sym = ed.module().intern_ident(&clone_name);
                let clone_op = {
                    let (m, uses, _) = ed.parts();
                    let Some(cloned) = crate::parser::passes::specialize::copy_detached(
                        m,
                        ctx,
                        p.drop_fop,
                        &crate::parser::ir::types::Bindings::default(),
                    ) else {
                        continue;
                    };
                    m.op_mut(cloned).sym_name = clone_sym;
                    uses.add_tree(m, cloned);
                    m.insert_op_after(p.drop_fop, cloned);
                    cloned
                };
                let name_str = ed.module().intern_string(&clone_name);
                let name_attr = ctx.intern_attr(AttrValue::Str(name_str, TokenSpanIndex::INVALID));
                ed.set_attr(ctx, clone_op, "sym_name", name_attr);
                // Strip the trailing `memref.dealloc` and `memref.from_ptr` from the stack clone.
                if let Some((_, fp_op, da_op)) = analyze_env_drop_fn(ed.module(), clone_op) {
                    ed.erase_op(da_op);
                    ed.erase_op(fp_op);
                }
                stack_drop_clones.insert(p.drop_sym, clone_sym);
                clone_sym
            };

            let hook_fn_ty = ctx.intern_type(Type::Func(TypeSig {
                inputs: SmallVec::from_slice(&[ptr_ty, ptr_ty]),
                outputs: SmallVec::new(),
            }));
            let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
                SmallVec::from_slice(&[stack_sym]),
                TokenSpanIndex::INVALID,
            ));
            let fn_const = ed.create_op_before(
                ctx,
                p.hdr_store_op,
                "func.constant",
                &[],
                &[hook_fn_ty],
                &[("value", sym_attr)],
            );
            let fn_const_val = ed.module().op(fn_const).results[0].0;
            let cast_op = ed.create_op_before(
                ctx,
                p.hdr_store_op,
                "builtin.unrealized_conversion_cast",
                &[fn_const_val],
                &[ptr_ty],
                &[],
            );
            let cast_val = ed.module().op(cast_op).results[0].0;
            ed.set_operand(p.hdr_store_op, 0, cast_val);
        }

        // 2. Replace `memref.alloc + leak + as_ptr` with `llvm.alloca 1 x array<Nxi8>` at entry block head.
        let arr_ty = ctx.intern_type(Type::Array {
            elem: i8_ty,
            len: crate::parser::ir::types::Dim::Fixed(p.size_bytes),
        });
        let elem_attr = ctx.intern_attr(AttrValue::Type(arr_ty, TokenSpanIndex::INVALID));
        let one_int = ed.module().intern_int(1i64.into());
        let one_inner = ctx.intern_attr(AttrValue::Int(one_int, TokenSpanIndex::INVALID));
        let one_attr = ctx.intern_attr(AttrValue::Typed {
            value: one_inner,
            ty: i64_ty.base(),
            span: TokenSpanIndex::INVALID,
        });
        let alloca_place = match ed.module().block(p.entry_blk).head {
            h if h.is_valid() => Place::Before(h),
            _ => Place::End(p.entry_blk),
        };
        let one_op = ed.create_op_at(
            ctx,
            alloca_place,
            "arith.constant",
            &[],
            &[i64_ty],
            &[("value", one_attr)],
            &[],
        );
        let one_val = ed.module().op(one_op).results[0].0;
        let alloca_op = ed.create_op_at(
            ctx,
            alloca_place,
            "llvm.alloca",
            &[one_val],
            &[ptr_ty],
            &[("elem_type", elem_attr)],
            &[],
        );
        let slot_val = ed.module().op(alloca_op).results[0].0;

        ed.replace_all_uses(p.ptr_val, slot_val);
        ed.erase_op(p.as_ptr_op);
        ed.erase_op(p.leak_op);
        ed.erase_op(p.alloc_op);
        promoted += 1;
    }

    promoted
}

/// Phase 2: Forward constant `env[0]` drop-hook stores and immutable entry-block capture stores
/// on local `llvm.alloca` closure environments to their `llvm.load`s (including inside nested
/// `scf.for` / `scf.execute_region` loops), exposing dead `drop_glue` branches and direct closure
/// calls to `simplify` and `inline`.
fn forward_env_drop_headers(ed: &mut Editor<'_>, ctx: &Context, target: OpId) -> u64 {
    let plans: Vec<(OpId, ValueId)> = {
        let m = ed.module();
        let func_sym = m.intern_string("func.func");
        let mut out = Vec::new();
        for fop in ops_under(m, target) {
            if m.op(fop).name != func_sym || m.op(fop).regions.is_empty() {
                continue;
            }
            let entry_blk = m.region(m.op(fop).regions[0]).blocks[0];
            let mut cur = m.block(entry_blk).head;
            while cur.is_valid() {
                let op = cur;
                cur = m.op(op).next;
                if m.get_string(m.op(op).name) != "llvm.alloca" {
                    continue;
                }
                let Some(&(slot_val, _)) = m.op(op).results.first() else {
                    continue;
                };
                // Find unique offset-0 store whose value is `llvm.mlir.zero` or `func.constant`
                // (defined in `entry_blk`), plus immutable entry-block stores at nonzero offsets.
                let mut hdr_val: Option<(ValueId, BlockId)> = None;
                let mut loads: SmallVec<[OpId; 4]> = SmallVec::new();
                let mut field_stores: AHashMap<u64, Option<ValueId>> = AHashMap::new();
                let mut field_loads: SmallVec<[(OpId, u64); 4]> = SmallVec::new();
                let mut safe = true;
                let mut fields_safe = true;
                for site in ed.uses().uses_of(slot_val) {
                    let uname = m.get_string(m.op(site.op).name);
                    match (uname, site.slot) {
                        ("llvm.store", UseSlot::Operand(1)) => {
                            if hdr_val.is_some() {
                                safe = false;
                                break;
                            }
                            let sv = m.op(site.op).operands[0].value;
                            let is_zero = matches!(
                                m.value(sv).def,
                                ValueDef::OpResult { op: def } if m.get_string(m.op(def).name) == "llvm.mlir.zero"
                            );
                            let is_fn_const = func_constant_sym(ctx, m, sv).is_some();
                            if !is_zero && !is_fn_const {
                                safe = false;
                                break;
                            }
                            // Only forward if the stored value is defined in `entry_blk` (dominates all loads).
                            let sv_in_entry = match m.value(sv).def {
                                ValueDef::OpResult { op: def } => m.op(def).parent == entry_blk,
                                _ => false,
                            };
                            if !sv_in_entry {
                                safe = false;
                                break;
                            }
                            hdr_val = Some((sv, m.op(site.op).parent));
                        }
                        ("llvm.load", UseSlot::Operand(0)) => {
                            if m.op(site.op)
                                .results
                                .first()
                                .is_some_and(|&(r, _)| ctx.get_type(m.value(r).ty.base()) == Some(&Type::Ptr))
                            {
                                loads.push(site.op);
                            }
                        }
                        // GEPs with nonzero offset cannot overwrite offset 0; track immutable capture fields.
                        ("llvm.getelementptr", UseSlot::Operand(0)) => {
                            let Some((_, off)) = gep_byte_offset(ctx, m, site.op) else {
                                safe = false;
                                break;
                            };
                            if off == 0 {
                                safe = false;
                                break;
                            }
                            let Some(&(gval, _)) = m.op(site.op).results.first() else {
                                fields_safe = false;
                                continue;
                            };
                            for gsite in ed.uses().uses_of(gval) {
                                let gname = m.get_string(m.op(gsite.op).name);
                                match (gname, gsite.slot) {
                                    ("llvm.store", UseSlot::Operand(1)) => {
                                        let sv = m.op(gsite.op).operands[0].value;
                                        let sv_dominates = match m.value(sv).def {
                                            ValueDef::OpResult { op: def } => m.op(def).parent == entry_blk,
                                            ValueDef::BlockArg { block, .. } => block == entry_blk,
                                            ValueDef::FuncParam { .. } => true,
                                            ValueDef::Undefined => false,
                                        };
                                        if m.op(gsite.op).parent == entry_blk && sv_dominates {
                                            field_stores
                                                .entry(off)
                                                .and_modify(|e| *e = None)
                                                .or_insert(Some(sv));
                                        } else {
                                            field_stores.insert(off, None);
                                        }
                                    }
                                    ("llvm.load", UseSlot::Operand(0)) => {
                                        field_loads.push((gsite.op, off));
                                    }
                                    _ => {
                                        field_stores.insert(off, None);
                                    }
                                }
                            }
                        }
                        // Pure checks do not overwrite any field.
                        ("llvm.icmp", _) | ("llvm.ptrtoint", UseSlot::Operand(0)) => {}
                        // `struct.make` or closure calls do not overwrite offset 0, but may read/mutate fields.
                        ("struct.make", _) | ("func.call_indirect", UseSlot::Operand(1)) => {
                            fields_safe = false;
                        }
                        ("func.call", UseSlot::Operand(0)) => {
                            if let Some(csym) = callee_name(m, ctx, site.op)
                                && m.get_ident(csym).contains("$cl")
                                && !m.get_ident(csym).contains("$drop")
                            {
                                fields_safe = false;
                            } else {
                                safe = false;
                                break;
                            }
                        }
                        _ => {
                            safe = false;
                            break;
                        }
                    }
                }
                if safe && let Some((hv, _)) = hdr_val {
                    for ld in loads {
                        out.push((ld, hv));
                    }
                    if fields_safe {
                        for (ld_op, off) in field_loads {
                            if let Some(&Some(sv)) = field_stores.get(&off)
                                && m.op(ld_op)
                                    .results
                                    .first()
                                    .is_some_and(|&(r, _)| m.value(r).ty == m.value(sv).ty)
                            {
                                out.push((ld_op, sv));
                            }
                        }
                    }
                }
            }
        }
        out
    };

    let mut forwarded = 0u64;
    for (ld_op, hdr_val) in plans {
        if ed.module().ops.contains(ld_op) {
            let res = ed.module().op(ld_op).results[0].0;
            ed.replace_all_uses(res, hdr_val);
            ed.erase_op(ld_op);
            forwarded += 1;
        }
    }
    forwarded
}

/// Phase 3: Direct-closure lambda lifting & drop-header elision (#6).
///
/// For private, non-address-taken `$cl` functions whose every direct `func.call @cl(%slot, ...)`
/// passes a local `llvm.alloca` stack env (`tuple<!llvm.ptr, T1, ..., Tk>` with `1 <= k <= 4`,
/// null header at `[0]`, and immutable scalar/pointer capture fields initialized in the entry block),
/// lifts those capture fields into flat SSA parameters of `@cl`, rewrites all calls, and removes
/// the dead stack env + drop header.
fn lambda_lift_direct_closures(ed: &mut Editor<'_>, ctx: &Context, target: OpId) -> u64 {
    struct CallSiteInfo {
        call_op: OpId,
        slot_op: OpId,
        cap_vals: SmallVec<[ValueId; 4]>,
    }
    struct LiftPlan {
        fop: OpId,
        sig: TypeSig,
        offsets: SmallVec<[(u64, TypeId); 4]>,
        loads: Vec<(OpId, usize)>,
        geps: Vec<OpId>,
        calls: Vec<CallSiteInfo>,
    }

    let plans: Vec<LiftPlan> = {
        let m = ed.module();
        let func_sym = m.intern_string("func.func");

        // Collect all address-taken symbols (`func.constant`) and direct `func.call` sites.
        let mut addr_taken: AHashSet<IdentifierId> = AHashSet::new();
        let mut calls_by_sym: AHashMap<IdentifierId, Vec<OpId>> = AHashMap::new();
        for op in ops_under(m, m.root) {
            match m.get_string(m.op(op).name) {
                "func.constant" => {
                    if let Some(AttrValue::SymbolRef(path, _)) = attr_of(ctx, m, op, "value")
                        && let Some(&sym) = path.last()
                    {
                        addr_taken.insert(sym);
                    }
                }
                "func.call" => {
                    if let Some(csym) = callee_name(m, ctx, op) {
                        calls_by_sym.entry(csym).or_default().push(op);
                    }
                }
                _ => {}
            }
        }

        let mut out = Vec::new();
        for fop in ops_under(m, target) {
            let d = m.op(fop);
            if d.name != func_sym || d.regions.is_empty() || !d.sym_name.is_valid() {
                continue;
            }
            if !is_private_func(m, ctx, fop) || addr_taken.contains(&d.sym_name) {
                continue;
            }
            let fname = m.get_ident(d.sym_name);
            if !fname.contains("$cl") || fname.contains("$drop") || fname.contains("$view") {
                continue;
            }
            let Some(calls) = calls_by_sym.get(&d.sym_name) else {
                continue;
            };
            if calls.is_empty() {
                continue;
            }
            let Some(AttrValue::Type(fn_ty, _)) = attr_of(ctx, m, fop, "function_type") else {
                continue;
            };
            let Some(Type::Func(sig)) = ctx.get_type(fn_ty.base()) else {
                continue;
            };
            if sig.inputs.is_empty() || ctx.get_type(sig.inputs[0].base()) != Some(&Type::Ptr) {
                continue;
            }

            // Inspect `%env` uses inside `@cl`: must ONLY be `llvm.getelementptr %env[off] -> llvm.load`
            // with `off > 0` and scalar/pointer load types.
            let entry_blk = m.region(d.regions[0]).blocks[0];
            let env_val = m.block(entry_blk).args[0];
            let mut offsets: SmallVec<[(u64, TypeId); 4]> = SmallVec::new();
            let mut loads: Vec<(OpId, usize)> = Vec::new();
            let mut geps: Vec<OpId> = Vec::new();
            let mut body_ok = true;

            for site in ed.uses().uses_of(env_val) {
                let Some((_, off)) = gep_byte_offset(ctx, m, site.op) else {
                    body_ok = false;
                    break;
                };
                if off == 0 {
                    body_ok = false;
                    break;
                }
                let Some(&(gep_val, _)) = m.op(site.op).results.first() else {
                    body_ok = false;
                    break;
                };
                geps.push(site.op);
                for gsite in ed.uses().uses_of(gep_val) {
                    if m.get_string(m.op(gsite.op).name) != "llvm.load"
                        || !matches!(gsite.slot, UseSlot::Operand(0))
                    {
                        body_ok = false;
                        break;
                    }
                    let Some(&(ld_val, _)) = m.op(gsite.op).results.first() else {
                        body_ok = false;
                        break;
                    };
                    let ld_ty = m.value(ld_val).ty;
                    if !matches!(
                        ctx.get_type(ld_ty.base()),
                        Some(Type::Integer(_) | Type::Float(_) | Type::Index | Type::Ptr)
                    ) {
                        body_ok = false;
                        break;
                    }
                    let slot = if let Some(pos) = offsets.iter().position(|&(o, _)| o == off) {
                        if offsets[pos].1 != ld_ty {
                            body_ok = false;
                            break;
                        }
                        pos
                    } else {
                        if offsets.len() >= 4 {
                            body_ok = false;
                            break;
                        }
                        offsets.push((off, ld_ty));
                        offsets.len() - 1
                    };
                    loads.push((gsite.op, slot));
                }
                if !body_ok {
                    break;
                }
            }
            if !body_ok || offsets.is_empty() {
                continue;
            }

            // Verify every `func.call @cl(%slot, ...)` passes a local `llvm.alloca` whose fields
            // at `offsets` were initialized once in the caller's entry block and never mutated.
            let mut call_infos: Vec<CallSiteInfo> = Vec::with_capacity(calls.len());
            let mut calls_ok = true;
            for &call_op in calls {
                let Some(env_arg) = m.op(call_op).operands.first().map(|u| u.value) else {
                    calls_ok = false;
                    break;
                };
                let ValueDef::OpResult { op: slot_op } = m.value(env_arg).def else {
                    calls_ok = false;
                    break;
                };
                if m.get_string(m.op(slot_op).name) != "llvm.alloca" {
                    calls_ok = false;
                    break;
                }
                let caller_entry = m.op(slot_op).parent;
                // Collect stored values at each offset (either whole-struct `struct.make` store or
                // placement-init stores via GEP).
                let mut stored_at: AHashMap<u64, ValueId> = AHashMap::new();
                let mut slot_ok = true;
                for ssite in ed.uses().uses_of(env_arg) {
                    let sname = m.get_string(m.op(ssite.op).name);
                    match (sname, ssite.slot) {
                        ("func.call", UseSlot::Operand(0))
                            if callee_name(m, ctx, ssite.op) == Some(d.sym_name) => {}
                        ("llvm.store", UseSlot::Operand(1)) => {
                            if m.op(ssite.op).parent != caller_entry {
                                slot_ok = false;
                                break;
                            }
                            let sv = m.op(ssite.op).operands[0].value;
                            // Either null header store at offset 0, or whole `struct.make` store.
                            if let ValueDef::OpResult { op: def } = m.value(sv).def {
                                match m.get_string(m.op(def).name) {
                                    "llvm.mlir.zero" => {
                                        if stored_at.insert(0, sv).is_some() {
                                            slot_ok = false;
                                            break;
                                        }
                                    }
                                    "struct.make" => {
                                        let Some(offs) = field_offsets(m, ctx, m.value(sv).ty.base()) else {
                                            slot_ok = false;
                                            break;
                                        };
                                        for (fi, &off) in offs.iter().enumerate() {
                                            if let Some(u) = m.op(def).operands.get(fi) {
                                                if stored_at.insert(off, u.value).is_some() {
                                                    slot_ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                        if !slot_ok {
                                            break;
                                        }
                                    }
                                    _ => {
                                        slot_ok = false;
                                        break;
                                    }
                                }
                            } else {
                                slot_ok = false;
                                break;
                            }
                        }
                        ("llvm.getelementptr", UseSlot::Operand(0)) => {
                            let Some((_, off)) = gep_byte_offset(ctx, m, ssite.op) else {
                                slot_ok = false;
                                break;
                            };
                            let Some(&(gval, _)) = m.op(ssite.op).results.first() else {
                                slot_ok = false;
                                break;
                            };
                            for gsite in ed.uses().uses_of(gval) {
                                if m.get_string(m.op(gsite.op).name) == "llvm.store"
                                    && matches!(gsite.slot, UseSlot::Operand(1))
                                    && m.op(gsite.op).parent == caller_entry
                                {
                                    let sv = m.op(gsite.op).operands[0].value;
                                    if stored_at.insert(off, sv).is_some() {
                                        slot_ok = false;
                                        break;
                                    }
                                } else {
                                    slot_ok = false;
                                    break;
                                }
                            }
                            if !slot_ok {
                                break;
                            }
                        }
                        _ => {
                            slot_ok = false;
                            break;
                        }
                    }
                }
                if !slot_ok {
                    calls_ok = false;
                    break;
                }
                let mut cap_vals: SmallVec<[ValueId; 4]> = SmallVec::with_capacity(offsets.len());
                for &(off, want_ty) in &offsets {
                    let Some(&v) = stored_at.get(&off) else {
                        calls_ok = false;
                        break;
                    };
                    if m.value(v).ty != want_ty {
                        calls_ok = false;
                        break;
                    }
                    cap_vals.push(v);
                }
                if !calls_ok {
                    break;
                }
                call_infos.push(CallSiteInfo { call_op, slot_op, cap_vals });
            }
            if !calls_ok {
                continue;
            }
            out.push(LiftPlan {
                fop,
                sig: sig.clone(),
                offsets,
                loads,
                geps,
                calls: call_infos,
            });
        }
        out
    };

    let mut lifted = 0u64;
    for plan in plans {
        if !ed.module().ops.contains(plan.fop) {
            continue;
        }
        let reg = ed.module().op(plan.fop).regions[0];
        let entry_blk = ed.module().region(reg).blocks[0];

        // 1. Add flat capture parameters to `@cl` and replace all env loads inside `@cl`.
        let mut new_cap_args: SmallVec<[(ValueId, TypeId); 4]> = SmallVec::with_capacity(plan.offsets.len());
        for &(_, ty) in &plan.offsets {
            let v = ed.add_block_arg(entry_blk, ty);
            new_cap_args.push((v, ty));
        }
        for (ld_op, slot) in plan.loads {
            if ed.module().ops.contains(ld_op) {
                let res = ed.module().op(ld_op).results[0].0;
                ed.replace_all_uses(res, new_cap_args[slot].0);
                ed.erase_op(ld_op);
            }
        }
        for gep_op in plan.geps.into_iter().rev() {
            if ed.module().ops.contains(gep_op) {
                let res = ed.module().op(gep_op).results[0].0;
                if ed.uses().uses_of(res).is_empty() {
                    ed.erase_op(gep_op);
                }
            }
        }

        // 2. Remove the now-dead `%env` parameter (index 0) and rebuild `region.params`, `function_type`, `arg_attrs`.
        let env_val = ed.module().block(entry_blk).args[0];
        if !ed.uses().uses_of(env_val).is_empty() {
            continue;
        }
        ed.remove_block_arg(entry_blk, 0, &[]);

        let old_region_params = ed.module().region(reg).params.clone();
        if old_region_params.len() == plan.sig.inputs.len() {
            let mut new_params: Vec<Param> = old_region_params.into_iter().skip(1).collect();
            for &(value, ty) in &new_cap_args {
                new_params.push(Param {
                    value,
                    value_span: TokenSpanIndex::INVALID,
                    ty,
                    ty_span: TokenSpanIndex::INVALID,
                    attrs: AttrId::INVALID,
                });
            }
            ed.set_region_params(reg, new_params);
        }

        let mut new_inputs: SmallVec<[TypeId; 1]> = plan.sig.inputs.iter().skip(1).copied().collect();
        for &(_, ty) in &new_cap_args {
            new_inputs.push(ty);
        }
        let new_fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: new_inputs,
            outputs: plan.sig.outputs.clone(),
        }));
        let fn_ty_attr = ctx.intern_attr(AttrValue::Type(new_fn_ty, TokenSpanIndex::INVALID));
        ed.set_attr(ctx, plan.fop, "function_type", fn_ty_attr);

        if let Some(AttrValue::List(list, _)) = attr_of(ctx, ed.module(), plan.fop, "arg_attrs").cloned()
            && list.len() == plan.sig.inputs.len()
        {
            let mut new_list: Vec<AttrValue> = list.into_iter().skip(1).collect();
            for _ in 0..new_cap_args.len() {
                new_list.push(AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID));
            }
            let list_attr = ctx.intern_attr(AttrValue::List(new_list, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, plan.fop, "arg_attrs", list_attr);
        }

        // 3. Rewrite every direct `func.call @cl(%slot, rest...)` -> `func.call @cl(rest..., cap0, ...)`
        //    and erase dead stack-env allocas + stores.
        let mut dead_slots: AHashSet<OpId> = AHashSet::new();
        for ci in plan.calls {
            if !ed.module().ops.contains(ci.call_op) {
                continue;
            }
            let mut new_ops: SmallVec<[ValueId; 8]> = ed
                .module()
                .op(ci.call_op)
                .operands
                .iter()
                .skip(1)
                .map(|u| u.value)
                .collect();
            new_ops.extend(ci.cap_vals);
            ed.set_operands(ci.call_op, &new_ops);
            dead_slots.insert(ci.slot_op);
        }

        // Clean up any stack-env alloca that now only has dead stores/GEPs.
        for slot_op in dead_slots {
            if !ed.module().ops.contains(slot_op) {
                continue;
            }
            let slot_val = ed.module().op(slot_op).results[0].0;
            let mut to_erase: Vec<OpId> = Vec::new();
            let mut all_dead = true;
            for site in ed.uses().uses_of(slot_val) {
                let sname = ed.module().get_string(ed.module().op(site.op).name);
                match (sname, site.slot) {
                    ("llvm.store", UseSlot::Operand(1)) => to_erase.push(site.op),
                    ("llvm.getelementptr", UseSlot::Operand(0)) => {
                        let gval = ed.module().op(site.op).results[0].0;
                        for gsite in ed.uses().uses_of(gval) {
                            if ed.module().get_string(ed.module().op(gsite.op).name) == "llvm.store"
                                && matches!(gsite.slot, UseSlot::Operand(1))
                            {
                                to_erase.push(gsite.op);
                            } else {
                                all_dead = false;
                                break;
                            }
                        }
                        to_erase.push(site.op);
                    }
                    _ => {
                        all_dead = false;
                        break;
                    }
                }
                if !all_dead {
                    break;
                }
            }
            if all_dead {
                for op in to_erase {
                    if ed.module().ops.contains(op) {
                        ed.erase_op(op);
                    }
                }
                if ed.module().ops.contains(slot_op) {
                    ed.erase_op(slot_op);
                }
            }
        }
        lifted += 1;
    }

    lifted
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

    fn run_pipeline(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "parse failed: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse(passes, &reg).expect("valid pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline).keep_going(true);
        let ok = pm.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out)
            .write_module(&c.ctx, &c.module)
            .unwrap();
        assert!(ok, "{}\n{out}", capture.take());
        out
    }

    #[test]
    fn interprocedural_heap_to_stack_promotes_non_escaping_closure_env() {
        let src = r#"
func.func private @apply(%f: tuple<!llvm.ptr, !llvm.ptr>, %ctx: !llvm.ptr) -> i64 attributes {noinline} {
  %code = struct.extract %f, 0 : tuple<!llvm.ptr, !llvm.ptr>
  %env = struct.extract %f, 1 : tuple<!llvm.ptr, !llvm.ptr>
  %fn = builtin.unrealized_conversion_cast %code : !llvm.ptr to (!llvm.ptr, !llvm.ptr) -> (i64)
  %r = func.call_indirect %fn(%env, %ctx) : (!llvm.ptr, !llvm.ptr) -> (i64)
  %hook = llvm.load %env : !llvm.ptr -> !llvm.ptr
  %null = llvm.mlir.zero : !llvm.ptr
  %has = "llvm.icmp"(%hook, %null) {predicate = 1 : i64} : (!llvm.ptr, !llvm.ptr) -> (i1)
  cf.cond_br %has, ^bb1, ^bb2
^bb1:
  %dfn = builtin.unrealized_conversion_cast %hook : !llvm.ptr to (!llvm.ptr, !llvm.ptr) -> ()
  func.call_indirect %dfn(%env, %ctx) {env_drop} : (!llvm.ptr, !llvm.ptr) -> ()
  cf.br ^bb2
^bb2:
  func.return %r : i64
}

func.func private @cl(%env: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
  %p = llvm.getelementptr %env[8] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
  %v = llvm.load %p : !llvm.ptr -> i64
  func.return %v : i64
}

func.func private @cl$drop(%env: !llvm.ptr, %ctx: !llvm.ptr) attributes {env_drop} {
  %c16 = arith.constant 16 : index
  %m = memref.from_ptr %env, %c16 : memref<?xi8>
  memref.dealloc %m {unchecked} : memref<?xi8>
  func.return
}

func.func @caller(%x: i64, %ctx: !llvm.ptr) -> i64 {
  %c16 = arith.constant 16 : index
  %buf = memref.alloc(%c16) : memref<?xi8>
  %leaked = memref.leak %buf : memref<?xi8>
  %ptr = memref.as_ptr %leaked : memref<?xi8>
  %df = func.constant @cl$drop : (!llvm.ptr, !llvm.ptr) -> ()
  %dp = builtin.unrealized_conversion_cast %df : (!llvm.ptr, !llvm.ptr) -> () to !llvm.ptr
  llvm.store %dp, %ptr : !llvm.ptr, !llvm.ptr
  %f1 = llvm.getelementptr %ptr[8] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %x, %f1 : i64, !llvm.ptr
  %cf = func.constant @cl : (!llvm.ptr, !llvm.ptr) -> (i64)
  %cp = builtin.unrealized_conversion_cast %cf : (!llvm.ptr, !llvm.ptr) -> (i64) to !llvm.ptr
  %pair = struct.make %cp, %ptr : tuple<!llvm.ptr, !llvm.ptr>
  %res = func.call @apply(%pair, %ctx) : (tuple<!llvm.ptr, !llvm.ptr>, !llvm.ptr) -> (i64)
  func.return %res : i64
}
"#;
        let out = run_pipeline(src, "closure-opt, simplify, simplify-cfg, symbol-dce, verify-structure, verify-types");
        assert!(!out.contains("memref.alloc"), "expected heap closure env to be promoted to stack:\n{out}");
        assert!(out.contains("llvm.alloca"), "expected stack alloca:\n{out}");
        assert!(!out.contains("@cl$drop"), "expected pure-free $drop to be replaced by null and DCEd:\n{out}");
    }

    #[test]
    fn lambda_lifts_direct_called_closure_and_elides_drop_header() {
        let src = r#"
func.func private @foo$cl0(%env: !llvm.ptr, %z: i64) -> i64 attributes {noinline} {
  %p1 = llvm.getelementptr %env[8] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
  %x = llvm.load %p1 : !llvm.ptr -> i64
  %p2 = llvm.getelementptr %env[16] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
  %y = llvm.load %p2 : !llvm.ptr -> i64
  %s1 = arith.addi %x, %y : i64
  %s2 = arith.addi %s1, %z : i64
  func.return %s2 : i64
}

func.func @caller(%x: i64, %y: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %slot = llvm.alloca %c1 x tuple<!llvm.ptr, i64, i64> : (i64) -> !llvm.ptr
  %null = llvm.mlir.zero : !llvm.ptr
  llvm.store %null, %slot : !llvm.ptr, !llvm.ptr
  %p1 = llvm.getelementptr %slot[8] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %x, %p1 : i64, !llvm.ptr
  %p2 = llvm.getelementptr %slot[16] {inbounds} : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %y, %p2 : i64, !llvm.ptr
  %k1 = arith.constant 1 : i64
  %k2 = arith.constant 2 : i64
  %r1 = func.call @foo$cl0(%slot, %k1) : (!llvm.ptr, i64) -> (i64)
  %r2 = func.call @foo$cl0(%slot, %k2) : (!llvm.ptr, i64) -> (i64)
  %sum = arith.addi %r1, %r2 : i64
  func.return %sum : i64
}
"#;
        let out = run_pipeline(src, "closure-opt, simplify, verify-structure, verify-types");
        assert!(!out.contains("llvm.alloca"), "expected stack env + drop header to be elided:\n{out}");
        assert!(!out.contains("llvm.load"), "expected env loads to be lifted into SSA params:\n{out}");
        assert!(out.contains("(i64, i64, i64) -> (i64)"), "expected lifted signature:\n{out}");
    }

    #[test]
    fn folds_null_env_drop_glue_away() {
        let src = r#"
func.func @drop_null(%ctx: !llvm.ptr) {
  %null = llvm.mlir.zero : !llvm.ptr
  %addr = llvm.ptrtoint %null : !llvm.ptr to i64
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %nz = arith.cmpi ne, %addr, %c0 : i64
  %tag = arith.andi %addr, %c1 : i64
  %untagged = arith.cmpi eq, %tag, %c0 : i64
  %given = arith.andi %nz, %untagged : i1
  cf.cond_br %given, ^bb1, ^bb2
^bb1:
  %hook = llvm.load %null : !llvm.ptr -> !llvm.ptr
  %fn = builtin.unrealized_conversion_cast %hook : !llvm.ptr to (!llvm.ptr, !llvm.ptr) -> ()
  func.call_indirect %fn(%null, %ctx) {env_drop} : (!llvm.ptr, !llvm.ptr) -> ()
  cf.br ^bb2
^bb2:
  func.return
}
"#;
        let out = run_pipeline(src, "simplify, simplify-cfg, verify-structure, verify-types");
        assert!(!out.contains("call_indirect"), "expected null-env drop_glue to fold away:\n{out}");
        assert!(!out.contains("llvm.load"), "expected dead drop_glue load to be removed:\n{out}");
    }
}
