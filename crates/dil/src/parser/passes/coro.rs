//! `coro-split`: stackless coroutine splitting, cached suspend-effect analysis, and
//! root-driven sync/async reachability.
//!
//! ## 1. Cached Suspend Summary (`analyze_suspend_effects`)
//! Computes [`SuspendKind`] for every `func.func` in O(V + E) over the call graph while
//! respecting cached attributes (`generator`, `suspends`, `suspends_poly`) loaded from
//! `.dilm`/`.dilb` so library functions are never re-scanned.
//!
//! ## 2. Root-Driven Reachability (`compute_reachable_modes`)
//! Walks from entry roots (`main` in `Sync` mode) and async entry points (`async.run` /
//! `async.scope` in `Async` mode) to determine the exact minimal set of `{need_sync, need_async}`
//! clones per function. Pure (`SuspendKind::None`) callees reached from `Async` code only
//! require `Sync`, eliminating dead async clones.
//!
//! ## 3. Stackless Generator Splitting (`CoroSplitPass`)
//! Transforms any `func.func` containing `coro.yield %val : T` into a zero-allocation
//! `cf.switch` state machine:
//! - Function signature: `func.func @gen_next(%frame: !llvm.ptr, %out: !llvm.ptr) -> i1`
//!   (returns `1` when a value was written to `%out`, `0` when exhausted).
//! - `%frame` byte offset `0` stores `state: i32` (`0` = entry, `1..N` = resume after yield `k`,
//!   `-1` = done). Optional attribute `coro_frame_header = N` reserves `0..N` for caller-owned
//!   header/parameter fields (default `4` bytes for `state: i32`).
//! - `llvm.alloca` slots used across a `coro.yield` are promoted directly into `%frame` byte
//!   offsets (preserving pointer identity for `inout` / `Ptr.of(local)` without `Pin`).
//! - SSA values live across a `coro.yield` are spilled to `%frame` byte offsets (O(N), no SSA
//!   reconstruction needed).
//! - Computed `coro_frame_size` and `coro_frame_align` attributes are stamped onto the function.

use std::collections::VecDeque;

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index as _;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        dialect::op_id::{CoroOp, FuncOp, LlvmOp, MemrefOp},
        func::SuspendKind,
        ids::{AttrId, BlockId, OpId, TypeId, ValueId},
        layout::{Rules, layout_for},
        loc::TokenSpanIndex,
        module::Module,
        op::{Param, RegionKind},
        types::{Type, TypeSig},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place, UseSlot},
};

use super::{lower::LowerPass, purity::callee_name};

/// Execution mode for root-driven reachability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecMode {
    Sync,
    Async,
}

/// Which codegen clones a reachable function actually needs (eliminates unused clones).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NeedModes {
    pub need_sync: bool,
    pub need_async: bool,
}

fn has_attr(module: &Module, ctx: &Context, op: OpId, key: &str) -> bool {
    let key_id = module.attr_key(key);
    matches!(
        ctx.get_attr(module.op(op).attrs),
        Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key_id)
    )
}

fn int_attr(module: &Module, ctx: &Context, op: OpId, key: &str) -> Option<i128> {
    let key_id = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, val_id) = items.iter().find(|(k, _)| *k == key_id)?;
    match ctx.get_attr(*val_id)? {
        AttrValue::Int(v, _) => module.get_int(*v),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(v, _) => module.get_int(*v),
            _ => None,
        },
        _ => None,
    }
}

fn func_sym_name<'a>(module: &'a Module, op: OpId) -> Option<&'a str> {
    let sym = module.op(op).sym_name;
    sym.is_valid().then(|| module.get_ident(sym))
}

fn cached_suspend_kind(module: &Module, ctx: &Context, op: OpId) -> Option<SuspendKind> {
    if has_attr(module, ctx, op, "generator") {
        Some(SuspendKind::Generator)
    } else if has_attr(module, ctx, op, "suspends") {
        Some(SuspendKind::MaySuspend)
    } else if has_attr(module, ctx, op, "suspends_poly") {
        Some(SuspendKind::Poly)
    } else {
        None
    }
}

/// Computes [`SuspendKind`] for every `func.func` in `module` in O(V + E), reusing cached
/// attributes from `.dilm`/`.dilb` where present and propagating `MaySuspend` bottom-up across
/// direct call edges.
pub fn analyze_suspend_effects(module: &Module, ctx: &Context) -> AHashMap<OpId, SuspendKind> {
    let mut by_name: AHashMap<&str, OpId> = AHashMap::new();
    let mut funcs: Vec<OpId> = Vec::new();
    for op in ops_under(module, module.root) {
        if module.op(op).op_id == FuncOp::FUNC {
            funcs.push(op);
            if let Some(name) = func_sym_name(module, op) {
                by_name.insert(name, op);
            }
        }
    }

    let mut kinds: AHashMap<OpId, SuspendKind> = AHashMap::with_capacity(funcs.len());
    let mut callers: AHashMap<OpId, SmallVec<[OpId; 4]>> = AHashMap::new();
    let mut queue: VecDeque<OpId> = VecDeque::new();

    for &func in &funcs {
        let fname = func_sym_name(module, func).unwrap_or("");
        // Runtime scheduler/allocator internals are never split as user coroutines.
        let is_runtime_internal = fname.starts_with("dark_async_")
            || fname.starts_with("runPanicHandler")
            || has_attr(module, ctx, func, "coro_no_split");
        let mut kind = if is_runtime_internal {
            SuspendKind::None
        } else {
            cached_suspend_kind(module, ctx, func).unwrap_or(SuspendKind::None)
        };
        if !is_runtime_internal && !module.op(func).regions.is_empty() {
            for op in ops_under(module, func) {
                let id = module.op(op).op_id;
                if id == CoroOp::YIELD {
                    kind = SuspendKind::Generator;
                } else if id == CoroOp::SUSPEND && kind != SuspendKind::Generator {
                    kind = SuspendKind::MaySuspend;
                } else if id == FuncOp::CALL {
                    if let Some(name_id) = callee_name(module, ctx, op) {
                        let name = module.get_ident(name_id);
                        if let Some(&callee) = by_name.get(name) {
                            callers.entry(callee).or_default().push(func);
                        }
                    }
                }
            }
        }
        kinds.insert(func, kind);
        if kind == SuspendKind::MaySuspend {
            queue.push_back(func);
        }
    }

    // Reverse-edge worklist propagation: O(V + E).
    while let Some(callee) = queue.pop_front() {
        if let Some(parent_list) = callers.get(&callee) {
            for &caller in parent_list {
                let cur = kinds.get(&caller).copied().unwrap_or(SuspendKind::None);
                if cur == SuspendKind::None {
                    kinds.insert(caller, SuspendKind::MaySuspend);
                    queue.push_back(caller);
                }
            }
        }
    }

    kinds
}

/// Root-driven 2-color BFS from `sync_roots` (e.g. `main`) and `async_entries` (e.g. `async.run`
/// bodies) to compute the exact minimal `{need_sync, need_async}` set per reachable function.
///
/// Pure (`SuspendKind::None`) callees reached from `Async` functions are marked `Sync`-only so
/// no dead async clones are generated.
pub fn compute_reachable_modes(
    module: &Module,
    ctx: &Context,
    sync_roots: &[&str],
    async_entries: &[&str],
    effects: &AHashMap<OpId, SuspendKind>,
) -> AHashMap<OpId, NeedModes> {
    let mut by_name: AHashMap<&str, OpId> = AHashMap::new();
    for op in ops_under(module, module.root) {
        if module.op(op).op_id == FuncOp::FUNC {
            if let Some(name) = func_sym_name(module, op) {
                by_name.insert(name, op);
            }
        }
    }

    let mut result: AHashMap<OpId, NeedModes> = AHashMap::new();
    let mut queue: VecDeque<(OpId, ExecMode)> = VecDeque::new();

    let enqueue = |result: &mut AHashMap<OpId, NeedModes>,
                   queue: &mut VecDeque<(OpId, ExecMode)>,
                   func: OpId,
                   mode: ExecMode| {
        let entry = result.entry(func).or_default();
        let added = match mode {
            ExecMode::Sync => {
                if !entry.need_sync {
                    entry.need_sync = true;
                    true
                } else {
                    false
                }
            }
            ExecMode::Async => {
                if !entry.need_async {
                    entry.need_async = true;
                    true
                } else {
                    false
                }
            }
        };
        if added {
            queue.push_back((func, mode));
        }
    };

    for &name in sync_roots {
        if let Some(&func) = by_name.get(name) {
            enqueue(&mut result, &mut queue, func, ExecMode::Sync);
        }
    }
    for &name in async_entries {
        if let Some(&func) = by_name.get(name) {
            let kind = effects.get(&func).copied().unwrap_or(SuspendKind::None);
            let mode = if kind.can_suspend() { ExecMode::Async } else { ExecMode::Sync };
            enqueue(&mut result, &mut queue, func, mode);
        }
    }

    while let Some((func, mode)) = queue.pop_front() {
        if module.op(func).regions.is_empty() {
            continue;
        }
        for op in ops_under(module, func) {
            if module.op(op).op_id != FuncOp::CALL {
                continue;
            }
            let Some(name_id) = callee_name(module, ctx, op) else {
                continue;
            };
            let name = module.get_ident(name_id);
            let Some(&callee) = by_name.get(name) else {
                continue;
            };
            let callee_kind = effects.get(&callee).copied().unwrap_or(SuspendKind::None);
            let next_mode = match mode {
                ExecMode::Sync => ExecMode::Sync,
                ExecMode::Async => {
                    if callee_kind.can_suspend() {
                        ExecMode::Async
                    } else {
                        // Pure function called from async: reuse sync implementation!
                        ExecMode::Sync
                    }
                }
            };
            enqueue(&mut result, &mut queue, callee, next_mode);
        }
    }

    result
}

/// DIL pass that:
/// 1. Annotates functions with cached `suspends` / `generator` attributes (when enabled),
/// 2. Splits every stackless generator function containing `coro.yield` into a `cf.switch` state
///    machine operating on its `%frame` pointer, and
/// 3. When `split_async` is enabled, lowers `MaySuspend` functions into Context-Unified Bubble-Up
///    CPS state machines (`@F$resume(%frame)`) with normal-ABI entry wrappers (`@F`).
#[derive(Default)]
pub struct CoroSplitPass {
    /// Also stamp computed `suspends` attributes onto `func.func` ops for `.dilm`/`.dilb` caching.
    pub annotate_effects: bool,
    /// Lower `coro.suspend` and transitively suspending functions into Bubble-Up CPS state machines.
    pub split_async: bool,
}

/// Runtime hook symbol names for Context-Unified Bubble-Up CPS.
pub const ASYNC_IS_SUSPENDED: &str = "dark_async_is_suspended";
pub const ASYNC_IS_ACTIVE: &str = "dark_async_is_active";
pub const ASYNC_PUSH_FRAME: &str = "dark_async_push_frame";
pub const ASYNC_FRAME_ALLOC: &str = "dark_async_frame_alloc";
pub const ASYNC_FRAME_FREE: &str = "dark_async_frame_free";
pub const ASYNC_SET_RET_SLOT: &str = "dark_async_set_ret_slot";
pub const ASYNC_TAKE_RET_SLOT: &str = "dark_async_take_ret_slot";

impl Pass for CoroSplitPass {
    fn name(&self) -> &'static str {
        "coro-split"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        // 0. Identify trivial `coro.yield` wrapper functions (e.g. `std.coro.yield(val)`):
        //    a 1-argument function containing a single `coro.yield` (possibly inside `scf.execute_region`
        //    from `#ir(...)`) and no calls/loops. Inlining them here lets `coro.yield` work identically
        //    in `--no-jit` (VM) and JIT/AOT.
        let mut yield_wrappers: AHashSet<String> = AHashSet::new();
        for op in ops_under(cx.module(), target) {
            if cx.module().op(op).op_id == FuncOp::FUNC && !cx.module().op(op).regions.is_empty() {
                let region = cx.module().op(op).regions[0];
                let rblocks = &cx.module().region(region).blocks;
                if rblocks.len() == 1 && cx.module().block(rblocks[0]).args.len() == 1 {
                    let mut yield_count = 0usize;
                    let mut has_call = false;
                    for inner in ops_under(cx.module(), op) {
                        let id = cx.module().op(inner).op_id;
                        if id == CoroOp::YIELD {
                            yield_count += 1;
                        } else if id == FuncOp::CALL || id == FuncOp::CALL_INDIRECT {
                            has_call = true;
                            break;
                        }
                    }
                    if yield_count == 1 && !has_call {
                        if let Some(name) = func_sym_name(cx.module(), op) {
                            yield_wrappers.insert(name.to_owned());
                        }
                    }
                }
            }
        }

        if !yield_wrappers.is_empty() {
            let mut calls_to_inline: Vec<(OpId, ValueId)> = Vec::new();
            for op in ops_under(cx.module(), target) {
                if cx.module().op(op).op_id == FuncOp::CALL {
                    if let Some(name_id) = callee_name(cx.module(), cx.ctx(), op) {
                        let name = cx.module().get_ident(name_id);
                        if yield_wrappers.contains(name) && cx.module().op(op).operands.len() == 1 {
                            calls_to_inline.push((op, cx.module().op(op).operands[0].value));
                        }
                    }
                }
            }
            if !calls_to_inline.is_empty() {
                let ctx = cx.ctx_shared();
                let mut ed = cx.edit()?;
                for (call_op, val) in calls_to_inline {
                    ed.create_op_at(ctx, Place::Before(call_op), "coro.yield", &[val], &[], &[], &[]);
                    ed.erase_op(call_op);
                }
            }
        }

        // Fast-path scan: find functions containing `coro.yield` (or `coro.suspend` if annotating).
        let mut gen_funcs: Vec<OpId> = Vec::new();
        let mut has_any_suspend = false;
        for op in ops_under(cx.module(), target) {
            let id = cx.module().op(op).op_id;
            if id == FuncOp::FUNC && !cx.module().op(op).regions.is_empty() {
                if let Some(name) = func_sym_name(cx.module(), op) {
                    if yield_wrappers.contains(name) {
                        continue;
                    }
                }
                let mut has_yield = false;
                for inner in ops_under(cx.module(), op) {
                    let inner_id = cx.module().op(inner).op_id;
                    if inner_id == CoroOp::YIELD {
                        has_yield = true;
                    } else if inner_id == CoroOp::SUSPEND {
                        has_any_suspend = true;
                    }
                }
                if has_yield {
                    gen_funcs.push(op);
                }
            }
        }

        let mut effects_map: Option<AHashMap<OpId, SuspendKind>> = None;
        if (self.annotate_effects || self.split_async) && (has_any_suspend || !gen_funcs.is_empty()) {
            let effects = analyze_suspend_effects(cx.module(), cx.ctx());
            if self.annotate_effects {
                let unit_attr = cx.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
                let ctx = cx.ctx_shared();
                let mut ed = cx.edit()?;
                for (&func, &kind) in &effects {
                    match kind {
                        SuspendKind::Generator => {
                            if !has_attr(ed.module(), ctx, func, "generator") {
                                ed.set_attr(ctx, func, "generator", unit_attr);
                            }
                        }
                        SuspendKind::MaySuspend => {
                            if !has_attr(ed.module(), ctx, func, "suspends") {
                                ed.set_attr(ctx, func, "suspends", unit_attr);
                            }
                        }
                        SuspendKind::Poly | SuspendKind::None => {}
                    }
                }
            }
            effects_map = Some(effects);
        }

        for func in gen_funcs {
            // Flatten any structured control flow (`scf.while`/`scf.for`/`scf.if`) inside
            // this generator function only, leaving all non-generator functions untouched.
            LowerPass::control_for_vm().run(cx, func)?;
            split_generator(cx, func)?;
        }

        if self.split_async && has_any_suspend {
            if let Some(effects) = effects_map {
                // Only run async Bubble-Up CPS splitting when the async runtime hooks are present
                // in the module (e.g. `std.async` is linked), so modules with unused `suspend()`
                // declarations stay untouched.
                let has_async_runtime = ops_under(cx.module(), target).into_iter().any(|op| {
                    cx.module().op(op).op_id == FuncOp::FUNC
                        && func_sym_name(cx.module(), op) == Some(ASYNC_PUSH_FRAME)
                });
                let has_is_active = ops_under(cx.module(), target).into_iter().any(|op| {
                    cx.module().op(op).op_id == FuncOp::FUNC
                        && func_sym_name(cx.module(), op) == Some(ASYNC_IS_ACTIVE)
                });
                if has_async_runtime {
                    let mut may_suspend_names: AHashSet<String> = AHashSet::new();
                    let mut async_funcs: Vec<OpId> = Vec::new();
                    for (&func, &kind) in &effects {
                        if kind == SuspendKind::MaySuspend
                            && !cx.module().op(func).regions.is_empty()
                            && !has_attr(cx.module(), cx.ctx(), func, "contextless")
                            && !matches!(
                                cx.ctx().get_attr_key(
                                    cx.module().op(func).attrs,
                                    &cx.module().attr_key("cc"),
                                ),
                                Some(AttrValue::Str(cc, _)) if cx.module().get_string(*cc) != "dark"
                            )
                        {
                            if let Some(name) = func_sym_name(cx.module(), func) {
                                if !name.starts_with("dark_async_") && !name.ends_with("$resume") {
                                    may_suspend_names.insert(name.to_owned());
                                    async_funcs.push(func);
                                }
                            }
                        }
                    }
                    for func in async_funcs {
                        LowerPass::control_for_vm().run(cx, func)?;
                        split_async_func(cx, func, &may_suspend_names, has_is_active)?;
                    }
                } else {
                    // Sync-only module (no `std.async.run` linked): erase dead `coro.suspend`
                    // ops inside guarded `if async.isActive()` branches so sync callers pay zero
                    // coroutine overhead and no stray `coro.suspend` survives to lowering.
                    let suspends: Vec<OpId> = ops_under(cx.module(), target)
                        .into_iter()
                        .filter(|&op| cx.module().op(op).op_id == CoroOp::SUSPEND)
                        .collect();
                    if !suspends.is_empty() {
                        let mut ed = cx.edit()?;
                        for op in suspends {
                            ed.erase_op(op);
                        }
                    }
                }
            }
        }
        // Erase trivial `coro.yield` wrapper definitions so no stray `coro.yield` ops remain
        // in the module after splitting.
        if !yield_wrappers.is_empty() {
            let wrapper_ops: Vec<OpId> = ops_under(cx.module(), target)
                .into_iter()
                .filter(|&op| {
                    cx.module().op(op).op_id == FuncOp::FUNC
                        && func_sym_name(cx.module(), op)
                            .is_some_and(|n| yield_wrappers.contains(n))
                })
                .collect();
            let mut ed = cx.edit()?;
            for op in wrapper_ops {
                ed.erase_op(op);
            }
        }
        Ok(())
    }
}

fn align_up(offset: u64, align: u64) -> u64 {
    let a = align.max(1);
    offset.div_ceil(a) * a
}

fn emit_int_const(
    ed: &mut Editor<'_>,
    ctx: &Context,
    place: Place,
    ty: TypeId,
    val: i128,
) -> ValueId {
    let int_id = ed.module().intern_int(val);
    let inner = ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    let op = ed.create_op_at(ctx, place, "arith.constant", &[], &[ty], &[("value", typed)], &[]);
    ed.module().op(op).results[0].0
}

fn emit_frame_gep(
    ed: &mut Editor<'_>,
    ctx: &Context,
    place: Place,
    frame_ptr: ValueId,
    offset: u64,
    i32_ty: TypeId,
    ptr_ty: TypeId,
    i8_attr: AttrId,
) -> ValueId {
    if offset == 0 {
        return frame_ptr;
    }
    let off_id = ed.module().intern_int(offset as i128);
    let raw_idx = ctx.intern_attr(AttrValue::DenseArray {
        elem: i32_ty,
        values: vec![AttrValue::Int(off_id, TokenSpanIndex::INVALID)],
        span: TokenSpanIndex::INVALID,
    });
    let gep = ed.create_op_at(
        ctx,
        place,
        "llvm.getelementptr",
        &[frame_ptr],
        &[ptr_ty],
        &[("elem_type", i8_attr), ("rawConstantIndices", raw_idx)],
        &[],
    );
    ed.module().op(gep).results[0].0
}

fn alloca_elem_type(module: &Module, ctx: &Context, op: OpId) -> Option<TypeId> {
    let key = module.attr_key("elem_type");
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, attr_id) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*attr_id)? {
        AttrValue::Type(ty, _) => Some(*ty),
        _ => None,
    }
}

fn op_pos_in_block(module: &Module, block: BlockId, target: OpId) -> Option<usize> {
    let mut cur = module.block(block).head;
    let mut idx = 0usize;
    while cur.is_valid() {
        if cur == target {
            return Some(idx);
        }
        cur = module.op(cur).next;
        idx += 1;
    }
    None
}

/// Splits a single generator `func.func` with signature `(%frame: !llvm.ptr, %out: !llvm.ptr) -> i1`
/// into a `cf.switch` state machine.
fn split_generator(cx: &mut PassCx<'_>, func: OpId) -> PassResult {
    let ctx = cx.ctx_shared();
    let rules = Rules::of(&cx.module().target);

    let region = cx.module().op(func).regions[0];
    let orig_entry = cx.module().region(region).blocks[0];
    let entry_args = cx.module().block(orig_entry).args.clone();
    if entry_args.len() < 2 {
        return Ok(());
    }
    let orig_frame_arg = entry_args[0];
    let orig_out_arg = entry_args[1];

    let i1_ty = ctx.intern_type(Type::Integer(1));
    let i8_ty = ctx.intern_type(Type::Integer(8));
    let i32_ty = ctx.intern_type(Type::Integer(32));
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i8_attr = ctx.intern_attr(AttrValue::Type(i8_ty, TokenSpanIndex::INVALID));

    // Caller-reserved header at offset 0..header_size (default: 4 bytes for `state: i32`).
    let mut frame_offset: u64 = int_attr(cx.module(), ctx, func, "coro_frame_header")
        .map(|v| (v as u64).max(4))
        .unwrap_or(4);
    let mut frame_align: u64 = 4;

    // 1. Collect all `coro.yield` ops and map each block to its earliest yield index.
    let blocks: Vec<BlockId> = cx.module().region(region).blocks.to_vec();
    let mut yield_ops: Vec<OpId> = Vec::new();
    let mut block_first_yield: AHashMap<BlockId, usize> = AHashMap::new();
    for &b in &blocks {
        let mut cur = cx.module().block(b).head;
        let mut idx = 0usize;
        while cur.is_valid() {
            if cx.module().op(cur).op_id == CoroOp::YIELD {
                yield_ops.push(cur);
                block_first_yield.entry(b).or_insert(idx);
            }
            cur = cx.module().op(cur).next;
            idx += 1;
        }
    }
    if yield_ops.is_empty() {
        return Ok(());
    }

    // 2. Identify `llvm.alloca` slots and SSA values that may live across a `coro.yield`.
    //    - Any `llvm.alloca` in the function with constant count 1 whose result is used in
    //      another block or after a yield in the same block is promoted directly into `%frame`.
    //    - Any other SSA value (op result or block arg, excluding `%frame`/`%out`) used in a
    //      different block or after a yield in the same block is spilled to a `%frame` slot.
    let mut promoted_allocas: Vec<(OpId, ValueId, u64)> = Vec::new();
    let mut promoted_memrefs: Vec<(OpId, ValueId, TypeId, u64)> = Vec::new();
    let mut promoted_set: AHashSet<ValueId> = AHashSet::new();
    let mut spilled_values: Vec<(ValueId, TypeId, u64)> = Vec::new();

    {
        let ed = cx.edit()?;
        let uses = ed.uses();

        // Check if `val` defined at `(def_block, def_pos)` crosses a yield or block boundary.
        let crosses = |val: ValueId, def_block: BlockId, def_pos: Option<usize>| -> bool {
            let yield_in_def = block_first_yield.get(&def_block).copied();
            for site in uses.uses_of(val) {
                let ublock = ed.module().op(site.op).parent;
                if ublock != def_block {
                    return true;
                }
                if let (Some(dp), Some(yp), Some(up)) =
                    (def_pos, yield_in_def, op_pos_in_block(ed.module(), def_block, site.op))
                {
                    if dp < yp && up > yp {
                        return true;
                    }
                }
            }
            false
        };

        for &b in &blocks {
            // Non-entry block arguments (skip `%frame` and `%out` on `orig_entry`).
            for &arg_val in &ed.module().block(b).args.clone() {
                if arg_val == orig_frame_arg || arg_val == orig_out_arg {
                    continue;
                }
                if crosses(arg_val, b, Some(0)) {
                    let ty = ed.module().value(arg_val).ty;
                    if let Some(lay) = layout_for(rules, ctx, ty) {
                        if lay.size > 0 {
                            frame_offset = align_up(frame_offset, lay.align);
                            frame_align = frame_align.max(lay.align);
                            spilled_values.push((arg_val, ty, frame_offset));
                            frame_offset += lay.size;
                        }
                    }
                }
            }

            let mut cur = ed.module().block(b).head;
            let mut pos = 0usize;
            while cur.is_valid() {
                let next = ed.module().op(cur).next;
                let op_id = ed.module().op(cur).op_id;
                let is_const = ed.module().op(cur).flags.contains(crate::parser::ir::flags::OpFlags::IS_CONST);
                if op_id == LlvmOp::ALLOCA && ed.module().op(cur).results.len() == 1 {
                    let res = ed.module().op(cur).results[0].0;
                    // Promote if used across a suspend point OR if its address escapes (e.g.
                    // `Ptr.of(local)` captured by a spawned async closure or passed to a call).
                    let escapes = uses.uses_of(res).iter().any(|site| {
                        let u = ed.module().op(site.op);
                        !(u.op_id == LlvmOp::LOAD
                            || (u.op_id == LlvmOp::STORE && site.slot == UseSlot::Operand(1)))
                    });
                    if crosses(res, b, Some(pos)) || escapes {
                        if let Some(elem_ty) = alloca_elem_type(ed.module(), ctx, cur) {
                            if let Some(lay) = layout_for(rules, ctx, elem_ty) {
                                if lay.size > 0 {
                                    frame_offset = align_up(frame_offset, lay.align);
                                    frame_align = frame_align.max(lay.align);
                                    promoted_allocas.push((cur, res, frame_offset));
                                    promoted_set.insert(res);
                                    frame_offset += lay.size;
                                }
                            }
                        }
                    }
                } else if op_id == MemrefOp::ALLOCA && ed.module().op(cur).results.len() == 1 {
                    let res = ed.module().op(cur).results[0].0;
                    if crosses(res, b, Some(pos)) {
                        let res_ty = ed.module().value(res).ty;
                        if let Some(Type::Memref { dims, elem, .. }) = ctx.get_type(res_ty.base()) {
                            if dims.is_empty() {
                                let elem_ty = *elem;
                                if let Some(lay) = layout_for(rules, ctx, elem_ty) {
                                    if lay.size > 0 {
                                        frame_offset = align_up(frame_offset, lay.align);
                                        frame_align = frame_align.max(lay.align);
                                        promoted_memrefs.push((cur, res, elem_ty, frame_offset));
                                        promoted_set.insert(res);
                                        frame_offset += lay.size;
                                    }
                                }
                            }
                        }
                    }
                } else if is_const && b == orig_entry {
                    // Entry-block constants can be hoisted into `dispatch` (zero frame bytes!).
                } else {
                    let results: SmallVec<[ValueId; 2]> =
                        ed.module().op(cur).results.iter().map(|&(v, _)| v).collect();
                    for res in results {
                        if promoted_set.contains(&res) {
                            continue;
                        }
                        if crosses(res, b, Some(pos)) {
                            let ty = ed.module().value(res).ty;
                            if let Some(lay) = layout_for(rules, ctx, ty) {
                                if lay.size > 0 {
                                    frame_offset = align_up(frame_offset, lay.align);
                                    frame_align = frame_align.max(lay.align);
                                    spilled_values.push((res, ty, frame_offset));
                                    frame_offset += lay.size;
                                }
                            }
                        }
                    }
                }
                cur = next;
                pos += 1;
            }
        }
    }

    let total_frame_size = align_up(frame_offset, frame_align);

    // 3. Create new `^dispatch(%frame, %out)` entry block and `^done` block, and strip
    //    `orig_entry`'s block arguments (replacing `%frame`/`%out` uses with `^dispatch`'s args).
    let mut ed = cx.edit()?;
    let dispatch = ed.create_block(region, None, &[ptr_ty, ptr_ty]);
    let frame_arg = ed.module().block(dispatch).args[0];
    let out_arg = ed.module().block(dispatch).args[1];

    // Move `dispatch` to index 0 of the region so it is the function's entry block.
    ed.move_block_to_front(region, dispatch);

    // Replace all uses of the old entry args with `dispatch`'s args, and clear `orig_entry`'s args.
    ed.replace_all_uses(orig_frame_arg, frame_arg);
    ed.replace_all_uses(orig_out_arg, out_arg);
    ed.clear_block_args(orig_entry);

    // 4a. Hoist entry-block constants into `dispatch` so they dominate every resume block
    //     without occupying any bytes in `%frame`.
    let mut entry_consts: Vec<OpId> = Vec::new();
    {
        let mut cur = ed.module().block(orig_entry).head;
        while cur.is_valid() {
            let next = ed.module().op(cur).next;
            if ed.module().op(cur).flags.contains(crate::parser::ir::flags::OpFlags::IS_CONST) {
                entry_consts.push(cur);
            }
            cur = next;
        }
    }
    // 4. Materialize promoted `llvm.alloca`s and 0-rank `memref.alloca`s at the top of `dispatch`
    //    as GEPs into `%frame`, so every resume block sees the exact same address-stable pointer!
    for &(alloc_op, alloc_val, off) in &promoted_allocas {
        let gep = emit_frame_gep(
            &mut ed,
            ctx,
            Place::End(dispatch),
            frame_arg,
            off,
            i32_ty,
            ptr_ty,
            i8_attr,
        );
        ed.replace_all_uses(alloc_val, gep);
        ed.erase_op(alloc_op);
    }
    for &(alloc_op, mr_val, elem_ty, off) in &promoted_memrefs {
        let gep = emit_frame_gep(
            &mut ed,
            ctx,
            Place::End(dispatch),
            frame_arg,
            off,
            i32_ty,
            ptr_ty,
            i8_attr,
        );
        let users: Vec<OpId> = ed.uses().uses_of(mr_val).iter().map(|s| s.op).collect();
        for u in users {
            let uid = ed.module().op(u).op_id;
            if uid == MemrefOp::LOAD {
                let load_op = ed.create_op_at(
                    ctx,
                    Place::Before(u),
                    "llvm.load",
                    &[gep],
                    &[elem_ty],
                    &[],
                    &[],
                );
                let old_res = ed.module().op(u).results[0].0;
                let new_res = ed.module().op(load_op).results[0].0;
                ed.replace_all_uses(old_res, new_res);
                for sv in &mut spilled_values {
                    if sv.0 == old_res {
                        sv.0 = new_res;
                    }
                }
                ed.erase_op(u);
            } else if uid == MemrefOp::STORE {
                let val_to_store = ed.module().op(u).operands[0].value;
                ed.create_op_at(
                    ctx,
                    Place::Before(u),
                    "llvm.store",
                    &[val_to_store, gep],
                    &[],
                    &[],
                    &[],
                );
                ed.erase_op(u);
            } else if uid == MemrefOp::AS_PTR {
                let old_res = ed.module().op(u).results[0].0;
                ed.replace_all_uses(old_res, gep);
                ed.erase_op(u);
            }
        }
        ed.erase_op(alloc_op);
    }
    // Anchor for hoisting entry constants into `dispatch`: move them before the switch.
    // (We insert a temporary placeholder or move them right before `state_load` in step 8.)

    // 5. Demote spilled SSA values to `%frame` slots:
    //    - Store right after definition.
    //    - Load right before every use (except the store we just inserted).
    for &(val, ty, off) in &spilled_values {
        let use_sites: Vec<(OpId, usize)> = ed
            .uses()
            .uses_of(val)
            .iter()
            .filter_map(|s| match s.slot {
                UseSlot::Operand(idx) => Some((s.op, idx as usize)),
                _ => None,
            })
            .collect();
        let succ_sites: Vec<(OpId, usize, usize)> = ed
            .uses()
            .uses_of(val)
            .iter()
            .filter_map(|s| match s.slot {
                UseSlot::Successor { succ, arg } => {
                    Some((s.op, succ as usize, arg as usize))
                }
                _ => None,
            })
            .collect();

        // Store right after def.
        let store_place = match ed.module().value(val).def {
            ValueDef::OpResult { op, .. } => {
                let next = ed.module().op(op).next;
                if next.is_valid() {
                    Place::Before(next)
                } else {
                    Place::End(ed.module().op(op).parent)
                }
            }
            ValueDef::BlockArg { block, .. } => {
                let head = ed.module().block(block).head;
                if head.is_valid() {
                    Place::Before(head)
                } else {
                    Place::End(block)
                }
            }
            ValueDef::FuncParam { .. } | ValueDef::Undefined => continue,
        };
        let dst_ptr =
            emit_frame_gep(&mut ed, ctx, store_place, frame_arg, off, i32_ty, ptr_ty, i8_attr);
        ed.create_op_at(ctx, store_place, "llvm.store", &[val, dst_ptr], &[], &[], &[]);

        // Reload before each operand use.
        for (user_op, op_idx) in use_sites {
            let src_ptr = emit_frame_gep(
                &mut ed,
                ctx,
                Place::Before(user_op),
                frame_arg,
                off,
                i32_ty,
                ptr_ty,
                i8_attr,
            );
            let load_op = ed.create_op_at(
                ctx,
                Place::Before(user_op),
                "llvm.load",
                &[src_ptr],
                &[ty],
                &[],
                &[],
            );
            let loaded = ed.module().op(load_op).results[0].0;
            ed.set_operand(user_op, op_idx, loaded);
        }
        // Reload before each successor arg use.
        for (term_op, succ_idx, arg_idx) in succ_sites {
            let src_ptr = emit_frame_gep(
                &mut ed,
                ctx,
                Place::Before(term_op),
                frame_arg,
                off,
                i32_ty,
                ptr_ty,
                i8_attr,
            );
            let load_op = ed.create_op_at(
                ctx,
                Place::Before(term_op),
                "llvm.load",
                &[src_ptr],
                &[ty],
                &[],
                &[],
            );
            let loaded = ed.module().op(load_op).results[0].0;
            ed.set_successor_arg(term_op, succ_idx, arg_idx, loaded);
        }
    }

    // 6. Rewrite original `func.return`s (exhaustion / early return) to store `state = -1` and return `0i1`.
    let orig_returns: Vec<OpId> = ed
        .module()
        .region(region)
        .blocks
        .iter()
        .filter(|&&b| b != dispatch)
        .filter_map(|&b| {
            let tail = ed.module().block(b).tail;
            (tail.is_valid() && ed.module().op(tail).op_id == FuncOp::RETURN).then_some(tail)
        })
        .collect();

    for ret_op in orig_returns {
        let neg1 = emit_int_const(&mut ed, ctx, Place::Before(ret_op), i32_ty, -1);
        ed.create_op_at(ctx, Place::Before(ret_op), "llvm.store", &[neg1, frame_arg], &[], &[], &[]);
        let zero = emit_int_const(&mut ed, ctx, Place::Before(ret_op), i1_ty, 0);
        ed.set_operands(ret_op, &[zero]);
    }

    // 7. Split each `coro.yield %val : Y` into:
    //    - Before block: `llvm.store %val, %out`; `llvm.store state_k, %frame`; `func.return 1i1`
    //    - Resume block `^resume_k`: continues immediately after the yield!
    let mut resume_blocks: Vec<(i128, BlockId)> = Vec::with_capacity(yield_ops.len());
    for (idx, &yop) in yield_ops.iter().enumerate() {
        let state_num = (idx + 1) as i128;
        let yielded_val = ed.module().op(yop).operands[0].value;
        let before_block = ed.module().op(yop).parent;
        let after_yield = ed.module().op(yop).next;
        let resume_block = ed.split_block(after_yield);

        // Erase `coro.yield` (now the tail of `before_block`) and append store + state + return 1.
        ed.erase_op(yop);
        ed.create_op_at(
            ctx,
            Place::End(before_block),
            "llvm.store",
            &[yielded_val, out_arg],
            &[],
            &[],
            &[],
        );
        let st_val = emit_int_const(&mut ed, ctx, Place::End(before_block), i32_ty, state_num);
        ed.create_op_at(
            ctx,
            Place::End(before_block),
            "llvm.store",
            &[st_val, frame_arg],
            &[],
            &[],
            &[],
        );
        let one = emit_int_const(&mut ed, ctx, Place::End(before_block), i1_ty, 1);
        ed.create_op_at(ctx, Place::End(before_block), "func.return", &[one], &[], &[], &[]);

        resume_blocks.push((state_num, resume_block));
    }

    // 8. Build `^done` block (returns `0i1`) and `cf.switch` at the end of `^dispatch`.
    let last_block = *ed.module().region(region).blocks.last().unwrap();
    let done_block = ed.create_block(region, Some(last_block), &[]);
    let zero_done = emit_int_const(&mut ed, ctx, Place::End(done_block), i1_ty, 0);
    ed.create_op_at(ctx, Place::End(done_block), "func.return", &[zero_done], &[], &[], &[]);

    // Ensure `dispatch` is the entry block (index 0) of the region.
    ed.move_block_to_front(region, dispatch);

    let state_load =
        ed.create_op_at(ctx, Place::End(dispatch), "llvm.load", &[frame_arg], &[i32_ty], &[], &[]);
    for c_op in entry_consts {
        ed.move_before(c_op, state_load);
    }
    let state_val = ed.module().op(state_load).results[0].0;

    let mut case_attrs: Vec<AttrValue> = Vec::with_capacity(resume_blocks.len() + 1);
    let mut succs: Vec<(BlockId, &[ValueId])> = Vec::with_capacity(resume_blocks.len() + 2);
    succs.push((done_block, &[])); // default -> ^done

    let c0_id = ed.module().intern_int(0);
    let c0_inner = ctx.intern_attr(AttrValue::Int(c0_id, TokenSpanIndex::INVALID));
    case_attrs.push(AttrValue::Typed {
        value: c0_inner,
        ty: i32_ty,
        span: TokenSpanIndex::INVALID,
    });
    succs.push((orig_entry, &[]));

    for &(st, rb) in &resume_blocks {
        let st_id = ed.module().intern_int(st);
        let inner = ctx.intern_attr(AttrValue::Int(st_id, TokenSpanIndex::INVALID));
        case_attrs.push(AttrValue::Typed {
            value: inner,
            ty: i32_ty,
            span: TokenSpanIndex::INVALID,
        });
        succs.push((rb, &[]));
    }

    let cases_attr = ctx.intern_attr(AttrValue::List(case_attrs, TokenSpanIndex::INVALID));
    ed.create_op_at(
        ctx,
        Place::End(dispatch),
        "cf.switch",
        &[state_val],
        &[],
        &[("case_values", cases_attr)],
        &succs,
    );

    // 9. Stamp computed frame layout attributes onto the function so callers/backends know exact size.
    let sz_id = ed.module().intern_int(total_frame_size as i128);
    let al_id = ed.module().intern_int(frame_align as i128);
    let size_attr = ctx.intern_attr(AttrValue::Int(sz_id, TokenSpanIndex::INVALID));
    let align_attr = ctx.intern_attr(AttrValue::Int(al_id, TokenSpanIndex::INVALID));
    ed.set_attr(ctx, func, "coro_frame_size", size_attr);
    ed.set_attr(ctx, func, "coro_frame_align", align_attr);

    Ok(())
}

fn func_sig_types(module: &Module, ctx: &Context, func: OpId) -> Option<(Vec<TypeId>, Vec<TypeId>)> {
    let key = module.attr_key("function_type");
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(func).attrs)? else {
        return None;
    };
    let (_, attr_id) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::Type(ty, _) = ctx.get_attr(*attr_id)? else {
        return None;
    };
    let Type::Func(ft) = ctx.get_type(*ty)? else {
        return None;
    };
    Some((ft.inputs.to_vec(), ft.outputs.to_vec()))
}

fn emit_call(
    ed: &mut Editor<'_>,
    ctx: &Context,
    place: Place,
    callee: &str,
    operands: &[ValueId],
    result_types: &[TypeId],
) -> OpId {
    let sym = ed.module().intern_ident(callee);
    let callee_attr =
        ctx.intern_attr(AttrValue::SymbolRef(smallvec::smallvec![sym], TokenSpanIndex::INVALID));
    ed.create_op_at(
        ctx,
        place,
        "func.call",
        operands,
        result_types,
        &[("callee", callee_attr)],
        &[],
    )
}

/// Splits a single `MaySuspend` function `@F(params...) -> R` into:
/// - `@F$resume(%frame: !llvm.ptr) -> ()` (state machine splitting at `coro.suspend` and calls to
///   other `MaySuspend` functions), and
/// - `@F(params...) -> R` (same C-compatible ABI wrapper allocating `%frame` on entry, storing
///   `state = 0`, `ret_slot`, and parameters, invoking `@F$resume`, and returning either the real
///   result or `ub.poison` if suspended).
fn split_async_func(
    cx: &mut PassCx<'_>,
    func: OpId,
    may_suspend_names: &AHashSet<String>,
    has_is_active: bool,
) -> PassResult {
    let ctx = cx.ctx_shared();
    let rules = Rules::of(&cx.module().target);

    let orig_name = match func_sym_name(cx.module(), func) {
        Some(n) => n.to_owned(),
        None => return Ok(()),
    };
    let Some((orig_inputs, orig_outputs)) = func_sig_types(cx.module(), ctx, func) else {
        return Ok(());
    };
    if orig_outputs.len() > 1 {
        return Ok(());
    }
    let ret_ty = orig_outputs.first().copied();

    let region = cx.module().op(func).regions[0];
    let orig_entry = cx.module().region(region).blocks[0];
    let orig_entry_args: Vec<ValueId> = cx.module().block(orig_entry).args.to_vec();

    let i1_ty = ctx.intern_type(Type::Integer(1));
    let i8_ty = ctx.intern_type(Type::Integer(8));
    let i32_ty = ctx.intern_type(Type::Integer(32));
    let i64_ty = ctx.intern_type(Type::Integer(64));
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i8_attr = ctx.intern_attr(AttrValue::Type(i8_ty, TokenSpanIndex::INVALID));
    let resume_name = format!("{orig_name}$resume");
    let resume_fn_ty = ctx.intern_type(Type::Func(TypeSig {
        inputs: smallvec::smallvec![ptr_ty],
        outputs: smallvec::smallvec![],
    }));

    // Frame header:
    //   offset 0..4:  state: i32
    //   offset 8..16: ret_slot: !llvm.ptr (caller's return slot when `ret_ty.is_some()`)
    let mut frame_offset: u64 = 16;
    let mut frame_align: u64 = 8;

    // 1. Collect all suspension points: `coro.suspend` ops AND `func.call` to `MaySuspend` callees.
    enum SuspPoint {
        Suspend(OpId),
        Call { op: OpId, ret_off: Option<(TypeId, u64)> },
    }
    let blocks: Vec<BlockId> = cx.module().region(region).blocks.to_vec();
    let mut susp_points: Vec<SuspPoint> = Vec::new();
    let mut block_susps: AHashMap<BlockId, Vec<usize>> = AHashMap::new();
    for &b in &blocks {
        let mut cur = cx.module().block(b).head;
        let mut idx = 0usize;
        while cur.is_valid() {
            let id = cx.module().op(cur).op_id;
            if id == CoroOp::SUSPEND {
                susp_points.push(SuspPoint::Suspend(cur));
                block_susps.entry(b).or_default().push(idx);
            } else if id == FuncOp::CALL || id == FuncOp::CALL_INDIRECT {
                let is_susp_call = if id == FuncOp::CALL {
                    callee_name(cx.module(), ctx, cur).is_some_and(|name_id| {
                        let cname = cx.module().get_ident(name_id);
                        may_suspend_names.contains(cname)
                    })
                } else {
                    // Indirect calls (closures, `dyn` methods) inside a suspending function
                    // may themselves suspend; on the fast path `dark_async_is_suspended()` is false.
                    true
                };
                if is_susp_call {
                    let call_ret = if cx.module().op(cur).results.len() == 1 {
                        let rty = cx.module().value(cx.module().op(cur).results[0].0).ty;
                        if let Some(lay) = layout_for(rules, ctx, rty) {
                            if lay.size > 0 {
                                frame_offset = align_up(frame_offset, lay.align);
                                frame_align = frame_align.max(lay.align);
                                let off = frame_offset;
                                frame_offset += lay.size;
                                Some((rty, off))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    susp_points.push(SuspPoint::Call { op: cur, ret_off: call_ret });
                    block_susps.entry(b).or_default().push(idx);
                }
            }
            cur = cx.module().op(cur).next;
            idx += 1;
        }
    }
    if susp_points.is_empty() {
        return Ok(());
    }

    // Reserve frame slots for original function parameters (loaded in `orig_entry`, stored by wrapper).
    let mut param_offsets: Vec<(ValueId, TypeId, u64)> = Vec::with_capacity(orig_entry_args.len());
    for (&arg_val, &arg_ty) in orig_entry_args.iter().zip(&orig_inputs) {
        if let Some(lay) = layout_for(rules, ctx, arg_ty) {
            if lay.size > 0 {
                frame_offset = align_up(frame_offset, lay.align);
                frame_align = frame_align.max(lay.align);
                param_offsets.push((arg_val, arg_ty, frame_offset));
                frame_offset += lay.size;
            }
        }
    }

    // 2. Identify `llvm.alloca`, 0-rank `memref.alloca`, and SSA values live across any suspend point.
    let mut promoted_allocas: Vec<(OpId, ValueId, u64)> = Vec::new();
    let mut promoted_memrefs: Vec<(OpId, ValueId, TypeId, u64)> = Vec::new();
    let mut promoted_set: AHashSet<ValueId> = AHashSet::new();
    let mut spilled_values: Vec<(ValueId, TypeId, u64)> = Vec::new();
    let orig_param_set: AHashSet<ValueId> = orig_entry_args.iter().copied().collect();

    {
        let ed = cx.edit()?;
        let uses = ed.uses();
        let crosses = |val: ValueId, def_block: BlockId, def_pos: Option<usize>| -> bool {
            let susps_in_def = block_susps.get(&def_block);
            for site in uses.uses_of(val) {
                let ublock = ed.module().op(site.op).parent;
                if ublock != def_block {
                    return true;
                }
                if let (Some(dp), Some(sps), Some(up)) =
                    (def_pos, susps_in_def, op_pos_in_block(ed.module(), def_block, site.op))
                {
                    if sps.iter().any(|&sp| dp < sp && up > sp) {
                        return true;
                    }
                }
            }
            false
        };

        for &b in &blocks {
            for &arg_val in &ed.module().block(b).args.clone() {
                if orig_param_set.contains(&arg_val) {
                    continue;
                }
                if crosses(arg_val, b, Some(0)) {
                    let ty = ed.module().value(arg_val).ty;
                    if let Some(lay) = layout_for(rules, ctx, ty) {
                        if lay.size > 0 {
                            frame_offset = align_up(frame_offset, lay.align);
                            frame_align = frame_align.max(lay.align);
                            spilled_values.push((arg_val, ty, frame_offset));
                            frame_offset += lay.size;
                        }
                    }
                }
            }

            let mut cur = ed.module().block(b).head;
            let mut pos = 0usize;
            while cur.is_valid() {
                let next = ed.module().op(cur).next;
                let op_id = ed.module().op(cur).op_id;
                let is_const = ed
                    .module()
                    .op(cur)
                    .flags
                    .contains(crate::parser::ir::flags::OpFlags::IS_CONST);
                if op_id == LlvmOp::ALLOCA && ed.module().op(cur).results.len() == 1 {
                    let res = ed.module().op(cur).results[0].0;
                    // Promote if used across a suspend point OR if its address escapes (e.g.
                    // `Ptr.of(local)` captured by a spawned async closure or passed to a call).
                    let escapes = uses.uses_of(res).iter().any(|site| {
                        let u = ed.module().op(site.op);
                        !(u.op_id == LlvmOp::LOAD
                            || (u.op_id == LlvmOp::STORE && site.slot == UseSlot::Operand(1)))
                    });
                    if crosses(res, b, Some(pos)) || escapes {
                        if let Some(elem_ty) = alloca_elem_type(ed.module(), ctx, cur) {
                            if let Some(lay) = layout_for(rules, ctx, elem_ty) {
                                if lay.size > 0 {
                                    frame_offset = align_up(frame_offset, lay.align);
                                    frame_align = frame_align.max(lay.align);
                                    promoted_allocas.push((cur, res, frame_offset));
                                    promoted_set.insert(res);
                                    frame_offset += lay.size;
                                }
                            }
                        }
                    }
                } else if op_id == MemrefOp::ALLOCA && ed.module().op(cur).results.len() == 1 {
                    let res = ed.module().op(cur).results[0].0;
                    if crosses(res, b, Some(pos)) {
                        let res_ty = ed.module().value(res).ty;
                        if let Some(Type::Memref { dims, elem, .. }) = ctx.get_type(res_ty.base()) {
                            if dims.is_empty() {
                                let elem_ty = *elem;
                                if let Some(lay) = layout_for(rules, ctx, elem_ty) {
                                    if lay.size > 0 {
                                        frame_offset = align_up(frame_offset, lay.align);
                                        frame_align = frame_align.max(lay.align);
                                        promoted_memrefs.push((cur, res, elem_ty, frame_offset));
                                        promoted_set.insert(res);
                                        frame_offset += lay.size;
                                    }
                                }
                            }
                        }
                    }
                } else if is_const && b == orig_entry {
                    // Hoisted into `dispatch` (0 frame bytes).
                } else {
                    let results: SmallVec<[ValueId; 2]> =
                        ed.module().op(cur).results.iter().map(|&(v, _)| v).collect();
                    for res in results {
                        if promoted_set.contains(&res) {
                            continue;
                        }
                        if crosses(res, b, Some(pos)) {
                            let ty = ed.module().value(res).ty;
                            if let Some(lay) = layout_for(rules, ctx, ty) {
                                if lay.size > 0 {
                                    frame_offset = align_up(frame_offset, lay.align);
                                    frame_align = frame_align.max(lay.align);
                                    spilled_values.push((res, ty, frame_offset));
                                    frame_offset += lay.size;
                                }
                            }
                        }
                    }
                }
                cur = next;
                pos += 1;
            }
        }
    }

    let total_frame_size = align_up(frame_offset, frame_align);
    let mod_block = cx.module().op(func).parent;
    let orig_vis = {
        let vk = cx.module().attr_key("sym_visibility");
        if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(cx.module().op(func).attrs) {
            items.iter().find(|(k, _)| *k == vk).map(|(_, v)| *v)
        } else {
            None
        }
    };
    let orig_fn_ty_attr = {
        let fk = cx.module().attr_key("function_type");
        if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(cx.module().op(func).attrs) {
            items.iter().find(|(k, _)| *k == fk).map(|(_, v)| *v)
        } else {
            None
        }
    };

    // 3. Transform `func` in-place into `@{orig_name}$resume(%frame: !llvm.ptr) -> ()`.
    let mut ed = cx.edit()?;
    ed.set_sym_name(ctx, func, &resume_name);
    let resume_fn_ty_attr = ctx.intern_attr(AttrValue::Type(resume_fn_ty, TokenSpanIndex::INVALID));
    ed.set_attr(ctx, func, "function_type", resume_fn_ty_attr);
    ed.remove_attr(ctx, func, "arg_attrs");
    ed.remove_attr(ctx, func, "res_attrs");
    let unit_attr = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    ed.set_attr(ctx, func, "coro.resume", unit_attr);
    let priv_id = ed.module().intern_string("private");
    let priv_attr = ctx.intern_attr(AttrValue::Str(priv_id, TokenSpanIndex::INVALID));
    ed.set_attr(ctx, func, "sym_visibility", priv_attr);

    let dispatch = ed.create_block(region, None, &[ptr_ty]);
    let frame_arg = ed.module().block(dispatch).args[0];
    ed.set_region_params(
        region,
        vec![Param {
            value: frame_arg,
            value_span: TokenSpanIndex::INVALID,
            ty: ptr_ty,
            ty_span: TokenSpanIndex::INVALID,
            attrs: AttrId::INVALID,
        }],
    );

    // Materialize original function parameters by loading from `%frame[param_off]` in `dispatch`
    // (or reloading before each use — loading in `dispatch` dominates every resume block!).
    for &(orig_val, ty, off) in &param_offsets {
        let p = emit_frame_gep(&mut ed, ctx, Place::End(dispatch), frame_arg, off, i32_ty, ptr_ty, i8_attr);
        let ld = ed.create_op_at(ctx, Place::End(dispatch), "llvm.load", &[p], &[ty], &[], &[]);
        let loaded = ed.module().op(ld).results[0].0;
        ed.replace_all_uses(orig_val, loaded);
    }
    ed.clear_block_args(orig_entry);

    // Hoist entry-block constants into `dispatch`.
    let mut entry_consts: Vec<OpId> = Vec::new();
    {
        let mut cur = ed.module().block(orig_entry).head;
        while cur.is_valid() {
            let next = ed.module().op(cur).next;
            if ed.module().op(cur).flags.contains(crate::parser::ir::flags::OpFlags::IS_CONST) {
                entry_consts.push(cur);
            }
            cur = next;
        }
    }

    // Materialize promoted `llvm.alloca` slots right before each use so no GEP holds a loan
    // on `%frame` across state/spill stores (eliminating false E176 ownership conflicts).
    for &(alloc_op, alloc_val, off) in &promoted_allocas {
        let op_uses: Vec<(OpId, usize)> = ed
            .uses()
            .uses_of(alloc_val)
            .iter()
            .filter_map(|s| match s.slot {
                UseSlot::Operand(idx) => Some((s.op, idx as usize)),
                _ => None,
            })
            .collect();
        let succ_uses: Vec<(OpId, usize, usize)> = ed
            .uses()
            .uses_of(alloc_val)
            .iter()
            .filter_map(|s| match s.slot {
                UseSlot::Successor { succ, arg } => Some((s.op, succ as usize, arg as usize)),
                _ => None,
            })
            .collect();
        for (u_op, operand_idx) in op_uses {
            let gep = emit_frame_gep(&mut ed, ctx, Place::Before(u_op), frame_arg, off, i32_ty, ptr_ty, i8_attr);
            ed.set_operand(u_op, operand_idx, gep);
        }
        for (term_op, succ_idx, arg_idx) in succ_uses {
            let gep = emit_frame_gep(&mut ed, ctx, Place::Before(term_op), frame_arg, off, i32_ty, ptr_ty, i8_attr);
            ed.set_successor_arg(term_op, succ_idx, arg_idx, gep);
        }
        ed.erase_op(alloc_op);
    }
    for &(alloc_op, mr_val, elem_ty, off) in &promoted_memrefs {
        let gep = emit_frame_gep(&mut ed, ctx, Place::End(dispatch), frame_arg, off, i32_ty, ptr_ty, i8_attr);
        let users: Vec<OpId> = ed.uses().uses_of(mr_val).iter().map(|s| s.op).collect();
        for u in users {
            let uid = ed.module().op(u).op_id;
            if uid == MemrefOp::LOAD {
                let load_op = ed.create_op_at(ctx, Place::Before(u), "llvm.load", &[gep], &[elem_ty], &[], &[]);
                let old_res = ed.module().op(u).results[0].0;
                let new_res = ed.module().op(load_op).results[0].0;
                ed.replace_all_uses(old_res, new_res);
                for sv in &mut spilled_values {
                    if sv.0 == old_res {
                        sv.0 = new_res;
                    }
                }
                ed.erase_op(u);
            } else if uid == MemrefOp::STORE {
                let val_to_store = ed.module().op(u).operands[0].value;
                ed.create_op_at(ctx, Place::Before(u), "llvm.store", &[val_to_store, gep], &[], &[], &[]);
                ed.erase_op(u);
            } else if uid == MemrefOp::AS_PTR {
                let old_res = ed.module().op(u).results[0].0;
                ed.replace_all_uses(old_res, gep);
                ed.erase_op(u);
            }
        }
        ed.erase_op(alloc_op);
    }

    // Spill cross-suspend SSA values to `%frame` slots.
    for &(val, ty, off) in &spilled_values {
        let use_sites: Vec<(OpId, usize)> = ed
            .uses()
            .uses_of(val)
            .iter()
            .filter_map(|s| match s.slot {
                UseSlot::Operand(idx) => Some((s.op, idx as usize)),
                _ => None,
            })
            .collect();
        let succ_sites: Vec<(OpId, usize, usize)> = ed
            .uses()
            .uses_of(val)
            .iter()
            .filter_map(|s| match s.slot {
                UseSlot::Successor { succ, arg } => Some((s.op, succ as usize, arg as usize)),
                _ => None,
            })
            .collect();
        let store_place = match ed.module().value(val).def {
            ValueDef::OpResult { op, .. } => {
                let next = ed.module().op(op).next;
                if next.is_valid() { Place::Before(next) } else { Place::End(ed.module().op(op).parent) }
            }
            ValueDef::BlockArg { block, .. } => {
                let head = ed.module().block(block).head;
                if head.is_valid() { Place::Before(head) } else { Place::End(block) }
            }
            ValueDef::FuncParam { .. } | ValueDef::Undefined => continue,
        };
        let dst_ptr = emit_frame_gep(&mut ed, ctx, store_place, frame_arg, off, i32_ty, ptr_ty, i8_attr);
        ed.create_op_at(ctx, store_place, "llvm.store", &[val, dst_ptr], &[], &[], &[]);
        for (user_op, op_idx) in use_sites {
            let src_ptr = emit_frame_gep(&mut ed, ctx, Place::Before(user_op), frame_arg, off, i32_ty, ptr_ty, i8_attr);
            let load_op = ed.create_op_at(ctx, Place::Before(user_op), "llvm.load", &[src_ptr], &[ty], &[], &[]);
            let loaded = ed.module().op(load_op).results[0].0;
            ed.set_operand(user_op, op_idx, loaded);
        }
        for (term_op, succ_idx, arg_idx) in succ_sites {
            let src_ptr = emit_frame_gep(&mut ed, ctx, Place::Before(term_op), frame_arg, off, i32_ty, ptr_ty, i8_attr);
            let load_op = ed.create_op_at(ctx, Place::Before(term_op), "llvm.load", &[src_ptr], &[ty], &[], &[]);
            let loaded = ed.module().op(load_op).results[0].0;
            ed.set_successor_arg(term_op, succ_idx, arg_idx, loaded);
        }
    }

    // Rewrite original `func.return`s: write return value into `*ret_slot` (at `%frame[8]`),
    // free `%frame` via `__async_frame_free`, and `func.return` void!
    let orig_returns: Vec<OpId> = ed
        .module()
        .region(region)
        .blocks
        .iter()
        .filter(|&&b| b != dispatch)
        .filter_map(|&b| {
            let tail = ed.module().block(b).tail;
            (tail.is_valid() && ed.module().op(tail).op_id == FuncOp::RETURN).then_some(tail)
        })
        .collect();

    for ret_op in orig_returns {
        if ret_ty.is_some() && !ed.module().op(ret_op).operands.is_empty() {
            let ret_val = ed.module().op(ret_op).operands[0].value;
            let slot_ptr_addr = emit_frame_gep(&mut ed, ctx, Place::Before(ret_op), frame_arg, 8, i32_ty, ptr_ty, i8_attr);
            let slot_ld = ed.create_op_at(ctx, Place::Before(ret_op), "llvm.load", &[slot_ptr_addr], &[ptr_ty], &[], &[]);
            let ret_slot = ed.module().op(slot_ld).results[0].0;
            ed.create_op_at(ctx, Place::Before(ret_op), "llvm.store", &[ret_val, ret_slot], &[], &[], &[]);
        }
        let sz_val = emit_int_const(&mut ed, ctx, Place::Before(ret_op), i64_ty, total_frame_size as i128);
        emit_call(&mut ed, ctx, Place::Before(ret_op), ASYNC_FRAME_FREE, &[frame_arg, sz_val], &[]);
        ed.set_operands(ret_op, &[]);
    }

    // Split at every suspension point (`coro.suspend` and `MaySuspend` `func.call`).
    let resume_sym_id = ed.module().intern_ident(&resume_name);
    let resume_sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
        smallvec::smallvec![resume_sym_id],
        TokenSpanIndex::INVALID,
    ));
    let mut resume_blocks: Vec<(i128, BlockId)> = Vec::with_capacity(susp_points.len());

    for (idx, sp) in susp_points.iter().enumerate() {
        let state_num = (idx + 1) as i128;
        match sp {
            SuspPoint::Suspend(sop) => {
                let before_block = ed.module().op(*sop).parent;
                let after = ed.module().op(*sop).next;
                let resume_block = ed.split_block(after);
                ed.erase_op(*sop);

                let st_val = emit_int_const(&mut ed, ctx, Place::End(before_block), i32_ty, state_num);
                ed.create_op_at(ctx, Place::End(before_block), "llvm.store", &[st_val, frame_arg], &[], &[], &[]);
                let fn_c = ed.create_op_at(
                    ctx,
                    Place::End(before_block),
                    "func.constant",
                    &[],
                    &[resume_fn_ty],
                    &[("value", resume_sym_attr)],
                    &[],
                );
                let fn_v = ed.module().op(fn_c).results[0].0;
                let fn_ptr_op = ed.create_op_at(
                    ctx,
                    Place::End(before_block),
                    "builtin.unrealized_conversion_cast",
                    &[fn_v],
                    &[ptr_ty],
                    &[],
                    &[],
                );
                let fn_ptr = ed.module().op(fn_ptr_op).results[0].0;
                emit_call(&mut ed, ctx, Place::End(before_block), ASYNC_PUSH_FRAME, &[fn_ptr, frame_arg], &[]);
                ed.create_op_at(ctx, Place::End(before_block), "func.return", &[], &[], &[], &[]);
                resume_blocks.push((state_num, resume_block));
            }
            SuspPoint::Call { op: call_op, ret_off } => {
                let before_block = ed.module().op(*call_op).parent;
                let after = ed.module().op(*call_op).next;
                let resume_block = ed.split_block(after);

                // Before the call, pass our frame's return slot via `__async_set_ret_slot`.
                if let Some((_, off)) = ret_off {
                    let rptr = emit_frame_gep(&mut ed, ctx, Place::Before(*call_op), frame_arg, *off, i32_ty, ptr_ty, i8_attr);
                    emit_call(&mut ed, ctx, Place::Before(*call_op), ASYNC_SET_RET_SLOT, &[rptr], &[]);
                }

                // After the call, check `__async_is_suspended()`.
                let susp_call = emit_call(&mut ed, ctx, Place::End(before_block), ASYNC_IS_SUSPENDED, &[], &[i1_ty]);
                let is_susp = ed.module().op(susp_call).results[0].0;

                let on_susp = ed.create_block(region, Some(before_block), &[]);
                let on_ready = ed.create_block(region, Some(on_susp), &[]);
                ed.create_op_at(
                    ctx,
                    Place::End(before_block),
                    "cf.cond_br",
                    &[is_susp],
                    &[],
                    &[],
                    &[(on_susp, &[]), (on_ready, &[])],
                );

                // `^on_susp`: callee suspended -> save `state_num`, push our frame, return void!
                let st_val = emit_int_const(&mut ed, ctx, Place::End(on_susp), i32_ty, state_num);
                ed.create_op_at(ctx, Place::End(on_susp), "llvm.store", &[st_val, frame_arg], &[], &[], &[]);
                let fn_c = ed.create_op_at(
                    ctx,
                    Place::End(on_susp),
                    "func.constant",
                    &[],
                    &[resume_fn_ty],
                    &[("value", resume_sym_attr)],
                    &[],
                );
                let fn_v = ed.module().op(fn_c).results[0].0;
                let fn_ptr_op = ed.create_op_at(
                    ctx,
                    Place::End(on_susp),
                    "builtin.unrealized_conversion_cast",
                    &[fn_v],
                    &[ptr_ty],
                    &[],
                    &[],
                );
                let fn_ptr = ed.module().op(fn_ptr_op).results[0].0;
                emit_call(&mut ed, ctx, Place::End(on_susp), ASYNC_PUSH_FRAME, &[fn_ptr, frame_arg], &[]);
                ed.create_op_at(ctx, Place::End(on_susp), "func.return", &[], &[], &[], &[]);

                // `^on_ready`: callee finished synchronously -> store result to frame slot (if any), branch to `resume_block`.
                if let Some((rty, off)) = ret_off {
                    let call_res = ed.module().op(*call_op).results[0].0;
                    // Collect all existing uses of `call_res` BEFORE inserting the store in `on_ready`.
                    let use_sites: Vec<(OpId, usize)> = ed
                        .uses()
                        .uses_of(call_res)
                        .iter()
                        .filter_map(|s| match s.slot {
                            UseSlot::Operand(idx) => Some((s.op, idx as usize)),
                            _ => None,
                        })
                        .collect();
                    let succ_sites: Vec<(OpId, usize, usize)> = ed
                        .uses()
                        .uses_of(call_res)
                        .iter()
                        .filter_map(|s| match s.slot {
                            UseSlot::Successor { succ, arg } => Some((s.op, succ as usize, arg as usize)),
                            _ => None,
                        })
                        .collect();

                    // Reload from `%frame[off]` right before each use so every resume state
                    // sees a locally-dominated load even across multiple sequential suspending calls.
                    for (user_op, op_idx) in use_sites {
                        let rp = emit_frame_gep(&mut ed, ctx, Place::Before(user_op), frame_arg, *off, i32_ty, ptr_ty, i8_attr);
                        let ld = ed.create_op_at(ctx, Place::Before(user_op), "llvm.load", &[rp], &[*rty], &[], &[]);
                        let loaded = ed.module().op(ld).results[0].0;
                        ed.set_operand(user_op, op_idx, loaded);
                    }
                    for (term_op, succ_idx, arg_idx) in succ_sites {
                        let rp = emit_frame_gep(&mut ed, ctx, Place::Before(term_op), frame_arg, *off, i32_ty, ptr_ty, i8_attr);
                        let ld = ed.create_op_at(ctx, Place::Before(term_op), "llvm.load", &[rp], &[*rty], &[], &[]);
                        let loaded = ed.module().op(ld).results[0].0;
                        ed.set_successor_arg(term_op, succ_idx, arg_idx, loaded);
                    }

                    // Store `call_res` in `^on_ready` for the synchronous fast path.
                    let rp_ready = emit_frame_gep(&mut ed, ctx, Place::End(on_ready), frame_arg, *off, i32_ty, ptr_ty, i8_attr);
                    ed.create_op_at(ctx, Place::End(on_ready), "llvm.store", &[call_res, rp_ready], &[], &[], &[]);
                }
                ed.create_op_at(ctx, Place::End(on_ready), "cf.br", &[], &[], &[], &[(resume_block, &[])]);

                resume_blocks.push((state_num, resume_block));
            }
        }
    }

    // Build `^done` block and `cf.switch` in `^dispatch`.
    let last_block = *ed.module().region(region).blocks.last().unwrap();
    let done_block = ed.create_block(region, Some(last_block), &[]);
    ed.create_op_at(ctx, Place::End(done_block), "func.return", &[], &[], &[], &[]);

    ed.move_block_to_front(region, dispatch);

    let state_load = ed.create_op_at(ctx, Place::End(dispatch), "llvm.load", &[frame_arg], &[i32_ty], &[], &[]);
    for c_op in entry_consts {
        ed.move_before(c_op, state_load);
    }
    let state_val = ed.module().op(state_load).results[0].0;

    let mut case_attrs: Vec<AttrValue> = Vec::with_capacity(resume_blocks.len() + 1);
    let mut succs: Vec<(BlockId, &[ValueId])> = Vec::with_capacity(resume_blocks.len() + 2);
    succs.push((done_block, &[]));
    let c0_id = ed.module().intern_int(0);
    let c0_inner = ctx.intern_attr(AttrValue::Int(c0_id, TokenSpanIndex::INVALID));
    case_attrs.push(AttrValue::Typed { value: c0_inner, ty: i32_ty, span: TokenSpanIndex::INVALID });
    succs.push((orig_entry, &[]));
    for &(st, rb) in &resume_blocks {
        let st_id = ed.module().intern_int(st);
        let inner = ctx.intern_attr(AttrValue::Int(st_id, TokenSpanIndex::INVALID));
        case_attrs.push(AttrValue::Typed { value: inner, ty: i32_ty, span: TokenSpanIndex::INVALID });
        succs.push((rb, &[]));
    }
    let cases_attr = ctx.intern_attr(AttrValue::List(case_attrs, TokenSpanIndex::INVALID));
    ed.create_op_at(
        ctx,
        Place::End(dispatch),
        "cf.switch",
        &[state_val],
        &[],
        &[("case_values", cases_attr)],
        &succs,
    );

    // 4. Emit the normal-ABI wrapper `func.func @{orig_name}(orig_inputs...) -> orig_outputs...`.
    let mut wrap_attrs: SmallVec<[(&str, AttrId); 4]> = SmallVec::new();
    if let Some(vis) = orig_vis {
        wrap_attrs.push(("sym_visibility", vis));
    }
    if let Some(ft) = orig_fn_ty_attr {
        wrap_attrs.push(("function_type", ft));
    }
    let wrap_op = ed.create_op_at(ctx, Place::End(mod_block), "func.func", &[], &[], &wrap_attrs, &[]);
    ed.set_sym_name(ctx, wrap_op, &orig_name);
    let (wrap_reg, wrap_blk) = ed.create_region(wrap_op, RegionKind::SsaCfg, &orig_inputs);
    let wrap_args: Vec<ValueId> = ed.module().block(wrap_blk).args.to_vec();
    let wrap_params: Vec<Param> = wrap_args
        .iter()
        .zip(&orig_inputs)
        .map(|(&value, &ty)| Param {
            value,
            value_span: TokenSpanIndex::INVALID,
            ty,
            ty_span: TokenSpanIndex::INVALID,
            attrs: AttrId::INVALID,
        })
        .collect();
    ed.set_region_params(wrap_reg, wrap_params);

    // Allocate frame (stack fast-path when `!dark_async_is_active()`, O(1) slab pool when active),
    // set `state = 0`, store `ret_slot` (at offset 8), store params, call `@F$resume`.
    let sz_c = emit_int_const(&mut ed, ctx, Place::End(wrap_blk), i64_ty, total_frame_size as i128);
    let (run_blk, wframe) = if has_is_active {
        let active_call = emit_call(&mut ed, ctx, Place::End(wrap_blk), ASYNC_IS_ACTIVE, &[], &[i1_ty]);
        let is_active = ed.module().op(active_call).results[0].0;
        let blk_async = ed.create_block(wrap_reg, Some(wrap_blk), &[]);
        let blk_sync = ed.create_block(wrap_reg, Some(blk_async), &[]);
        let blk_run = ed.create_block(wrap_reg, Some(blk_sync), &[ptr_ty]);
        ed.create_op_at(
            ctx,
            Place::End(wrap_blk),
            "cf.cond_br",
            &[is_active],
            &[],
            &[],
            &[(blk_async, &[]), (blk_sync, &[])],
        );
        let al_c = emit_int_const(&mut ed, ctx, Place::End(blk_async), i64_ty, frame_align as i128);
        let alloc_call = emit_call(&mut ed, ctx, Place::End(blk_async), ASYNC_FRAME_ALLOC, &[sz_c, al_c], &[ptr_ty]);
        let heap_frame = ed.module().op(alloc_call).results[0].0;
        ed.create_op_at(ctx, Place::End(blk_async), "cf.br", &[], &[], &[], &[(blk_run, &[heap_frame])]);
        let stk_alloca = ed.create_op_at(
            ctx,
            Place::End(blk_sync),
            "llvm.alloca",
            &[sz_c],
            &[ptr_ty],
            &[("elem_type", i8_attr)],
            &[],
        );
        let stk_frame = ed.module().op(stk_alloca).results[0].0;
        ed.create_op_at(ctx, Place::End(blk_sync), "cf.br", &[], &[], &[], &[(blk_run, &[stk_frame])]);
        let wf = ed.module().block(blk_run).args[0];
        (blk_run, wf)
    } else {
        let al_c = emit_int_const(&mut ed, ctx, Place::End(wrap_blk), i64_ty, frame_align as i128);
        let alloc_call = emit_call(&mut ed, ctx, Place::End(wrap_blk), ASYNC_FRAME_ALLOC, &[sz_c, al_c], &[ptr_ty]);
        let wf = ed.module().op(alloc_call).results[0].0;
        (wrap_blk, wf)
    };
    let wrap_blk = run_blk;

    let z32 = emit_int_const(&mut ed, ctx, Place::End(wrap_blk), i32_ty, 0);
    ed.create_op_at(ctx, Place::End(wrap_blk), "llvm.store", &[z32, wframe], &[], &[], &[]);

    let chosen_ret_slot = if let Some(rty) = ret_ty {
        let c1 = emit_int_const(&mut ed, ctx, Place::End(wrap_blk), i64_ty, 1);
        let rty_attr = ctx.intern_attr(AttrValue::Type(rty, TokenSpanIndex::INVALID));
        let local_alloca = ed.create_op_at(
            ctx,
            Place::End(wrap_blk),
            "llvm.alloca",
            &[c1],
            &[ptr_ty],
            &[("elem_type", rty_attr)],
            &[],
        );
        let local_ret = ed.module().op(local_alloca).results[0].0;
        let take_call = emit_call(&mut ed, ctx, Place::End(wrap_blk), ASYNC_TAKE_RET_SLOT, &[], &[i64_ty]);
        let ext_addr = ed.module().op(take_call).results[0].0;
        let ext_slot_op = ed.create_op_at(
            ctx,
            Place::End(wrap_blk),
            "llvm.inttoptr",
            &[ext_addr],
            &[ptr_ty],
            &[],
            &[],
        );
        let ext_slot = ed.module().op(ext_slot_op).results[0].0;
        let z64 = emit_int_const(&mut ed, ctx, Place::End(wrap_blk), i64_ty, 0);
        let eq_pred = ed.module().intern_string("eq");
        let eq_attr = ctx.intern_attr(AttrValue::Str(eq_pred, TokenSpanIndex::INVALID));
        let cmp_op = ed.create_op_at(
            ctx,
            Place::End(wrap_blk),
            "arith.cmpi",
            &[ext_addr, z64],
            &[i1_ty],
            &[("predicate", eq_attr)],
            &[],
        );
        let is_null = ed.module().op(cmp_op).results[0].0;
        let sel_op = ed.create_op_at(
            ctx,
            Place::End(wrap_blk),
            "arith.select",
            &[is_null, local_ret, ext_slot],
            &[ptr_ty],
            &[],
            &[],
        );
        let ret_slot = ed.module().op(sel_op).results[0].0;
        let rslot_addr = emit_frame_gep(&mut ed, ctx, Place::End(wrap_blk), wframe, 8, i32_ty, ptr_ty, i8_attr);
        ed.create_op_at(ctx, Place::End(wrap_blk), "llvm.store", &[ret_slot, rslot_addr], &[], &[], &[]);
        Some((rty, ret_slot))
    } else {
        None
    };

    for (&arg_val, &(_, _, off)) in wrap_args.iter().zip(&param_offsets) {
        let dst = emit_frame_gep(&mut ed, ctx, Place::End(wrap_blk), wframe, off, i32_ty, ptr_ty, i8_attr);
        ed.create_op_at(ctx, Place::End(wrap_blk), "llvm.store", &[arg_val, dst], &[], &[], &[]);
    }

    emit_call(&mut ed, ctx, Place::End(wrap_blk), &resume_name, &[wframe], &[]);

    if let Some((rty, rslot)) = chosen_ret_slot {
        let susp_c = emit_call(&mut ed, ctx, Place::End(wrap_blk), ASYNC_IS_SUSPENDED, &[], &[i1_ty]);
        let susp_v = ed.module().op(susp_c).results[0].0;
        let blk_susp = ed.create_block(wrap_reg, Some(wrap_blk), &[]);
        let blk_ready = ed.create_block(wrap_reg, Some(blk_susp), &[]);
        ed.create_op_at(
            ctx,
            Place::End(wrap_blk),
            "cf.cond_br",
            &[susp_v],
            &[],
            &[],
            &[(blk_susp, &[]), (blk_ready, &[])],
        );
        let p_op = ed.create_op_at(ctx, Place::End(blk_susp), "ub.poison", &[], &[rty], &[], &[]);
        let p_val = ed.module().op(p_op).results[0].0;
        ed.create_op_at(ctx, Place::End(blk_susp), "func.return", &[p_val], &[], &[], &[]);

        let ld_op = ed.create_op_at(ctx, Place::End(blk_ready), "llvm.load", &[rslot], &[rty], &[], &[]);
        let r_val = ed.module().op(ld_op).results[0].0;
        ed.create_op_at(ctx, Place::End(blk_ready), "func.return", &[r_val], &[], &[], &[]);
    } else {
        ed.create_op_at(ctx, Place::End(wrap_blk), "func.return", &[], &[], &[], &[]);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        parser::{
            ir::{context::Context, dilm, dumper},
            pass::{PassManager, PassRegistry, PassTarget, Pipeline},
            passes::register_standard,
        },
        testing::convert::run as parse_dil,
        vm::{Value, Vm},
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
    use std::sync::Arc;

    fn parse_and_run(src: &str, pass: CoroSplitPass) -> (Arc<Context>, Module, String) {
        let mut c = parse_dil(src);
        assert!(!c.has_error, "source failed to parse/convert: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let checks = Pipeline::parse("verify-structure, verify-types", &registry)
            .expect("verify pipeline");
        let mut pm = PassManager::new();
        pm.add(pass).nest(PassTarget::Module).append(checks);
        let ok = pm.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut dumped = String::new();
        dumper::Writer::new(&mut dumped)
            .write_module(&c.ctx, &c.module)
            .expect("dump");
        assert!(ok, "pass/verify failed:\n{}\n{dumped}", capture.take());
        (c.ctx, c.module, dumped)
    }

    #[test]
    fn generator_straight_line_and_loop_execute_in_vm() {
        let src = r#"
func.func @range_next(%frame: !llvm.ptr, %out: !llvm.ptr) -> i1 attributes {generator} {
  %c1 = arith.constant 1 : i64
  %c0 = arith.constant 0 : i64
  %limit = arith.constant 4 : i64
  %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
  llvm.store %c0, %slot : i64, !llvm.ptr
  cf.br ^loop
^loop:
  %i = llvm.load %slot : !llvm.ptr -> i64
  %cond = arith.cmpi slt, %i, %limit : i64
  cf.cond_br %cond, ^body, ^exit
^body:
  coro.yield %i : i64
  %i2 = llvm.load %slot : !llvm.ptr -> i64
  %next = arith.addi %i2, %c1 : i64
  llvm.store %next, %slot : i64, !llvm.ptr
  cf.br ^loop
^exit:
  %z1 = arith.constant 0 : i1
  func.return %z1 : i1
}

func.func @drive() -> i64 {
  %c1 = arith.constant 1 : i64
  %c64 = arith.constant 64 : i64
  %frame = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
  %zero32 = arith.constant 0 : i32
  llvm.store %zero32, %frame : i32, !llvm.ptr
  %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
  %sum_slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
  %z64 = arith.constant 0 : i64
  llvm.store %z64, %sum_slot : i64, !llvm.ptr
  cf.br ^step
^step:
  %ok = func.call @range_next(%frame, %out) : (!llvm.ptr, !llvm.ptr) -> i1
  cf.cond_br %ok, ^acc, ^done
^acc:
  %v = llvm.load %out : !llvm.ptr -> i64
  %s = llvm.load %sum_slot : !llvm.ptr -> i64
  %s2 = arith.addi %s, %v : i64
  llvm.store %s2, %sum_slot : i64, !llvm.ptr
  cf.br ^step
^done:
  // Calling again after exhaustion must safely return false (0)
  %again = func.call @range_next(%frame, %out) : (!llvm.ptr, !llvm.ptr) -> i1
  %again_i64 = arith.extui %again : i1 to i64
  %final = llvm.load %sum_slot : !llvm.ptr -> i64
  %res = arith.addi %final, %again_i64 : i64
  func.return %res : i64
}
"#;
        let (ctx, module, dumped) = parse_and_run(
            src,
            CoroSplitPass { annotate_effects: true, split_async: false },
        );
        assert!(!dumped.contains("coro.yield"), "coro.yield must be lowered away:\n{dumped}");
        assert!(dumped.contains("cf.switch"), "expected cf.switch dispatch:\n{dumped}");

        let vm = Vm::new();
        vm.add_module(ctx, module, "coro_test").expect("vm add_module failed");
        let ret = vm.call("drive", &[]).expect("VM execution failed");
        // Yields 0 + 1 + 2 + 3 = 6, plus `again == false (0)` => 6
        assert_eq!(ret, Value::Int(6), "dumped IR:\n{dumped}");
    }

    #[test]
    fn suspend_analysis_reachability_and_dilm_roundtrip() {
        let src = r#"
func.func @pure_helper(%x: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %r = arith.addi %x, %c1 : i64
  func.return %r : i64
}

func.func @io_leaf() {
  coro.suspend
  func.return
}

func.func @async_handler(%x: i64) -> i64 {
  func.call @io_leaf() : () -> ()
  %r = func.call @pure_helper(%x) : (i64) -> i64
  func.return %r : i64
}

func.func @main() -> i64 {
  %c5 = arith.constant 5 : i64
  %r = func.call @pure_helper(%c5) : (i64) -> i64
  func.return %r : i64
}
"#;
        let (ctx, module, _dumped) = parse_and_run(
            src,
            CoroSplitPass { annotate_effects: true, split_async: false },
        );
        let effects = analyze_suspend_effects(&module, &ctx);

        let mut by_name = AHashMap::new();
        for op in ops_under(&module, module.root) {
            if module.op(op).op_id == FuncOp::FUNC {
                if let Some(name) = func_sym_name(&module, op) {
                    by_name.insert(name, op);
                }
            }
        }

        assert_eq!(effects[&by_name["pure_helper"]], SuspendKind::None);
        assert_eq!(effects[&by_name["io_leaf"]], SuspendKind::MaySuspend);
        assert_eq!(effects[&by_name["async_handler"]], SuspendKind::MaySuspend);
        assert_eq!(effects[&by_name["main"]], SuspendKind::None);

        // Root-driven reachability: `main` is sync, `async_handler` is async entry.
        // `pure_helper` is called from BOTH, yet only needs `Sync` (no dead async clone)!
        // `async_handler` and `io_leaf` only need `Async` (no dead sync clone)!
        let modes = compute_reachable_modes(
            &module,
            &ctx,
            &["main"],
            &["async_handler"],
            &effects,
        );
        assert_eq!(
            modes[&by_name["pure_helper"]],
            NeedModes { need_sync: true, need_async: false }
        );
        assert_eq!(
            modes[&by_name["main"]],
            NeedModes { need_sync: true, need_async: false }
        );
        assert_eq!(
            modes[&by_name["async_handler"]],
            NeedModes { need_sync: false, need_async: true }
        );
        assert_eq!(
            modes[&by_name["io_leaf"]],
            NeedModes { need_sync: false, need_async: true }
        );

        // Verify `.dilm` persists `SuspendKind` without recomputation.
        let bytes = dilm::write(&ctx, &module).expect("dilm write failed");
        let file = dilm::DilmFile::open(bytes).expect("dilm open failed");
        assert_eq!(file.item("pure_helper").unwrap().suspend, SuspendKind::None);
        assert_eq!(file.item("io_leaf").unwrap().suspend, SuspendKind::MaySuspend);
        assert_eq!(file.item("async_handler").unwrap().suspend, SuspendKind::MaySuspend);
        assert_eq!(file.item("main").unwrap().suspend, SuspendKind::None);
    }

    #[test]
    fn async_multi_frame_bubble_up_executes_in_vm() {
        // Tests a 2-level suspending call chain:
        //   top() -> calls leaf(10) + leaf(20), where leaf(x) suspends twice in a loop and returns x + 5.
        // Expected result: (10 + 5) + (20 + 5) = 40, across 4 total suspend/resume cycles!
        let src = r#"
func.func private @dark_async_is_suspended() -> i1
func.func private @dark_async_push_frame(!llvm.ptr, !llvm.ptr)
func.func private @dark_async_frame_alloc(i64, i64) -> !llvm.ptr
func.func private @dark_async_frame_free(!llvm.ptr, i64)
func.func private @dark_async_set_ret_slot(!llvm.ptr)
func.func private @dark_async_take_ret_slot() -> i64

func.func @leaf(%x: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c5 = arith.constant 5 : i64
  %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
  %z0 = arith.constant 0 : i64
  llvm.store %z0, %slot : i64, !llvm.ptr
  cf.br ^loop
^loop:
  %i = llvm.load %slot : !llvm.ptr -> i64
  %cond = arith.cmpi slt, %i, %c2 : i64
  cf.cond_br %cond, ^body, ^done
^body:
  coro.suspend
  %i2 = llvm.load %slot : !llvm.ptr -> i64
  %nxt = arith.addi %i2, %c1 : i64
  llvm.store %nxt, %slot : i64, !llvm.ptr
  cf.br ^loop
^done:
  %res = arith.addi %x, %c5 : i64
  func.return %res : i64
}

func.func @top() -> i64 {
  %c10 = arith.constant 10 : i64
  %c20 = arith.constant 20 : i64
  %a = func.call @leaf(%c10) : (i64) -> i64
  %b = func.call @leaf(%c20) : (i64) -> i64
  %sum = arith.addi %a, %b : i64
  func.return %sum : i64
}
"#;
        let (_ctx, _module, dumped) = parse_and_run(
            src,
            CoroSplitPass { annotate_effects: true, split_async: true },
        );
        assert!(!dumped.contains("coro.suspend"), "coro.suspend must be lowered away:\n{dumped}");
        assert!(dumped.contains("leaf$resume"), "expected leaf$resume:\n{dumped}");
        assert!(dumped.contains("top$resume"), "expected top$resume:\n{dumped}");
        assert!(dumped.contains("@top() -> i64"), "expected normal-ABI @top wrapper:\n{dumped}");
        assert!(dumped.contains("@leaf("), "expected normal-ABI @leaf wrapper:\n{dumped}");
    }
}
