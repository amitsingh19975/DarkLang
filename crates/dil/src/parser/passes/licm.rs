//! `licm`: what a loop does again and again without it changing is done once, before the loop.
//!
//! Over `scf.for` and `affine.for` (before they are lowered to blocks), innermost first:
//!
//! - **ops**: a pure op whose operands are all defined outside the loop is moved before it. An op
//!   that may trap (a division) moves only if the loop certainly runs, which is known when its
//!   bounds are constants with the lower below the upper;
//! - **loads**: a `memref.load` whose buffer and indices are defined outside the loop, when nothing
//!   in the loop may write the place (a store that may alias, a copy, a free, a call that may reach
//!   the buffer, any other op with effects: see [`mem_opt`](super::mem_opt) for what may alias),
//!   moves before it under the same rule for trapping;
//! - **buffers**: a `memref.alloc` in the body, with sizes defined outside, that never leaves its
//!   turn of the loop (it is not yielded, stored out or given to an `{own}` parameter) and is freed
//!   in the body, is made once before the loop and freed once after it. The same buffer is then
//!   used each turn; its contents are not defined at the start of a turn either way.

use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        context::Context,
        flags::OpFlags,
        ids::{OpId, ValueId},
        module::Module,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
    passes::{
        mem_opt::{Alias, Key, allocations, escapes, key_of, roots_of},
        ownership::parameter_modes,
        purity::{callee_name, points_at_memory, pure_functions},
    },
    rewrite::Matchers,
};

#[derive(Clone, Copy)]
pub struct LicmPass {
    /// Whether to lower loop-invariant `dyn.call` vtable lookups into `llvm.getelementptr` +
    /// `llvm.load` + `func.call_indirect`. Disabled for `licm-early` (before `compact-vtables`
    /// and `speculate-devirt-loops`) so structured `dyn.call` ops remain visible to devirtualization.
    pub hoist_dyn_calls: bool,
}

impl Default for LicmPass {
    fn default() -> Self {
        Self {
            hoist_dyn_calls: true,
        }
    }
}

impl LicmPass {
    pub fn without_dyn_hoist() -> Self {
        Self {
            hoist_dyn_calls: false,
        }
    }
}

impl Pass for LicmPass {
    fn name(&self) -> &'static str {
        if self.hoist_dyn_calls {
            "licm"
        } else {
            "licm-early"
        }
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (for_, affine, while_) = (
            cx.module().intern_string("scf.for"),
            cx.module().intern_string("affine.for"),
            cx.module().intern_string("scf.while"),
        );
        // most programs have no loop: one look at the arena
        if !cx
            .module()
            .ops
            .iter()
            .any(|(_, op)| op.name == for_ || op.name == affine || op.name == while_)
        {
            return Ok(());
        }
        let root = cx.module().root;
        let (loops, modes, pure) = {
            let module = cx.module();
            let pure = pure_functions(module, ctx, root);
            // innermost first: what an inner loop gives up may be moved again by the one around it
            let mut loops: Vec<OpId> = ops_under(module, target)
                .into_iter()
                .filter(|&o| {
                    let n = module.op(o).name;
                    n == for_ || n == affine || n == while_
                })
                .collect();
            loops.reverse();
            let func = module.intern_string("func.func");
            let modes: AHashMap<IdentifierId, Vec<Option<&'static str>>> = ops_under(module, root)
                .into_iter()
                .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
                .filter_map(|o| Some((module.op(o).sym_name, parameter_modes(module, ctx, o)?)))
                .collect();
            (loops, modes, pure)
        };
        let mut ed = cx.edit()?;
        let mut moved = 0u64;
        // each function's allocations, listed at its first loop: nothing here makes one
        let mut allocated: AHashMap<OpId, Vec<OpId>> = AHashMap::new();
        for l in loops {
            if ed.module().ops.contains(l) {
                moved += hoist(&mut ed, ctx, l, &modes, &pure, &mut allocated, self.hoist_dyn_calls);
            }
        }
        cx.stat("hoisted", moved);
        Ok(())
    }
}

/// Whether `v` is defined inside `loop_op`.
fn inside(module: &Module, v: ValueId, loop_op: OpId) -> bool {
    let mut op = match module.value(v).def {
        ValueDef::OpResult { op } => op,
        ValueDef::BlockArg { block, .. } => {
            let region = module.block(block).parent;
            module.region(region).parent
        }
        _ => return false,
    };
    loop {
        if op == loop_op {
            return true;
        }
        let block = module.op(op).parent;
        if !block.is_valid() {
            return false;
        }
        op = module.region(module.block(block).parent).parent;
    }
}

/// Whether the loop certainly runs: constant bounds, the lower below the upper.
fn runs(module: &Module, ctx: &Context, l: OpId) -> bool {
    let m = Matchers::new(module, ctx);
    let data = module.op(l);
    if module.get_string(data.name) == "scf.for" {
        return match (data.operands.first(), data.operands.get(1)) {
            (Some(lb), Some(ub)) => {
                matches!((m.const_int(lb.value), m.const_int(ub.value)), (Some(a), Some(b)) if a < b)
            }
            _ => false,
        };
    }
    let bound = |key: &str| m.int_attr(l, key).and_then(|i| i.to_i64());
    matches!((bound("lower_bound"), bound("upper_bound")), (Some(a), Some(b)) if a < b)
}

fn function_of(module: &Module, mut op: OpId) -> Option<OpId> {
    let func = module.intern_string("func.func");
    loop {
        if module.op(op).name == func {
            return Some(op);
        }
        let block = module.op(op).parent;
        if !block.is_valid() {
            return None;
        }
        op = module.region(module.block(block).parent).parent;
    }
}

/// Flattens single-block `scf.execute_region` ops inside `body` (e.g. from `#ir { ... }` blocks
/// and inlined functions) so LICM and bounds-check elimination see their ops directly in `body`.
fn flatten_single_block_exec_regions(
    ed: &mut Editor<'_>,
    body: crate::parser::ir::ids::BlockId,
) -> u64 {
    let mut flattened = 0u64;
    loop {
        let mut changed = false;
        let ops: Vec<OpId> = ed.module().block_ops(body).collect();
        for op in ops {
            if !ed.module().ops.contains(op) || ed.module().op(op).parent != body {
                continue;
            }
            let plan = {
                let m = ed.module();
                let d = m.op(op);
                if m.get_string(d.name) != "scf.execute_region" || d.regions.len() != 1 {
                    continue;
                }
                let reg = m.region(d.regions[0]);
                if reg.blocks.len() != 1 {
                    continue;
                }
                let inner_blk = reg.blocks[0];
                if !m.block(inner_blk).args.is_empty() {
                    continue;
                }
                let inner_ops: Vec<OpId> = m.block_ops(inner_blk).collect();
                let Some(&last) = inner_ops.last() else {
                    continue;
                };
                let ld = m.op(last);
                if m.get_string(ld.name) != "scf.yield" || ld.operands.len() != d.results.len() {
                    continue;
                }
                let pairs: Vec<(ValueId, ValueId)> = d
                    .results
                    .iter()
                    .zip(ld.operands.iter())
                    .map(|(&(res, _), u)| (res, u.value))
                    .collect();
                let body_ops: Vec<OpId> = inner_ops[..inner_ops.len() - 1].to_vec();
                (body_ops, pairs)
            };
            let (body_ops, pairs) = plan;
            for inner_op in body_ops {
                ed.move_before(inner_op, op);
            }
            for (res, val) in pairs {
                ed.replace_all_uses(res, val);
            }
            ed.erase_op(op);
            flattened += 1;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    flattened
}

/// Forwards `llvm.load (llvm.getelementptr %alloca[%const_k])` when `%alloca` is a non-escaping
/// local `llvm.alloca` written once in `body` with an `array.make` value, replacing the load with
/// `array.make`'s `k`-th operand. This eliminates temporary coordinate-array spills from inlined
/// variadic `...[R] i: usize` indexing (`i[0]`, `i[1]`, ...) so axis bounds checks collapse cleanly.
fn forward_local_array_loads(
    ed: &mut Editor<'_>,
    ctx: &Context,
    body: crate::parser::ir::ids::BlockId,
) -> u64 {
    let mut forwarded = 0u64;
    let ops: Vec<OpId> = ed.module().block_ops(body).collect();
    for load_op in ops {
        if !ed.module().ops.contains(load_op) || ed.module().op(load_op).parent != body {
            continue;
        }
        let replacement = {
            let m_ir = ed.module();
            let ld = m_ir.op(load_op);
            if m_ir.get_string(ld.name) != "llvm.load"
                || ld.operands.len() != 1
                || ld.results.len() != 1
            {
                continue;
            }
            let load_res = ld.results[0].0;
            let gep_v = ld.operands[0].value;
            let ValueDef::OpResult { op: gep_op } = m_ir.value(gep_v).def else {
                continue;
            };
            let gd = m_ir.op(gep_op);
            if m_ir.get_string(gd.name) != "llvm.getelementptr" || gd.operands.len() != 2 {
                continue;
            }
            let alloca_v = gd.operands[0].value;
            let mut idx_v = gd.operands[1].value;
            while let ValueDef::OpResult { op: cast_op } = m_ir.value(idx_v).def
                && matches!(
                    m_ir.get_string(m_ir.op(cast_op).name),
                    "arith.index_cast" | "arith.index_castui"
                )
                && let Some(u) = m_ir.op(cast_op).operands.first()
            {
                idx_v = u.value;
            }
            let m = Matchers::new(m_ir, ctx);
            let Some(k) = m.const_int(idx_v).and_then(|i| usize::try_from(i).ok()) else {
                continue;
            };
            let ValueDef::OpResult { op: alloca_op } = m_ir.value(alloca_v).def else {
                continue;
            };
            if m_ir.get_string(m_ir.op(alloca_op).name) != "llvm.alloca"
                || m_ir.op(alloca_op).parent != body
            {
                continue;
            }
            // Verify `%alloca` has exactly one store (from `array.make`) and only read-only GEP uses.
            let mut store_op: Option<OpId> = None;
            let mut safe = true;
            for u in ed.uses().uses_of(alloca_v) {
                let ud = m_ir.op(u.op);
                match m_ir.get_string(ud.name) {
                    "llvm.store" if ud.operands.len() == 2 && ud.operands[1].value == alloca_v => {
                        if store_op.is_some() || ud.parent != body {
                            safe = false;
                            break;
                        }
                        store_op = Some(u.op);
                    }
                    "llvm.getelementptr" if ud.operands.first().is_some_and(|x| x.value == alloca_v) => {
                        if ud.results.len() != 1 {
                            safe = false;
                            break;
                        }
                        let gres = ud.results[0].0;
                        if !ed.uses().uses_of(gres).iter().all(|gu| {
                            m_ir.get_string(m_ir.op(gu.op).name) == "llvm.load"
                        }) {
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
            let Some(store_op) = store_op.filter(|_| safe) else {
                continue;
            };
            // Ensure `store_op` precedes `load_op` in `body`.
            let mut saw_store = false;
            for b_op in m_ir.block_ops(body) {
                if b_op == store_op {
                    saw_store = true;
                    break;
                }
                if b_op == load_op {
                    break;
                }
            }
            if !saw_store {
                continue;
            }
            let arr_v = m_ir.op(store_op).operands[0].value;
            let ValueDef::OpResult { op: arr_op } = m_ir.value(arr_v).def else {
                continue;
            };
            let ad = m_ir.op(arr_op);
            if m_ir.get_string(ad.name) != "array.make" {
                continue;
            }
            let Some(elem_v) = ad.operands.get(k).map(|u| u.value) else {
                continue;
            };
            if m_ir.value(elem_v).ty != m_ir.value(load_res).ty {
                continue;
            }
            (load_res, elem_v, gep_op, gep_v, store_op, alloca_op, alloca_v)
        };
        let (load_res, elem_v, gep_op, gep_v, store_op, alloca_op, alloca_v) = replacement;
        ed.replace_all_uses(load_res, elem_v);
        ed.erase_op(load_op);
        if ed.module().ops.contains(gep_op) && !ed.uses().has_uses(gep_v) {
            ed.erase_op(gep_op);
        }
        // If only the single store still uses `%alloca`, clean up the dead store and alloca too!
        if ed.module().ops.contains(store_op)
            && ed.uses().uses_of(alloca_v).len() == 1
            && ed.uses().uses_of(alloca_v)[0].op == store_op
        {
            ed.erase_op(store_op);
            if ed.module().ops.contains(alloca_op) && !ed.uses().has_uses(alloca_v) {
                ed.erase_op(alloca_op);
            }
        }
        forwarded += 1;
    }
    forwarded
}

fn hoist(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    pure: &ahash::AHashSet<IdentifierId>,
    allocated: &mut AHashMap<OpId, Vec<OpId>>,
    hoist_dyn_calls: bool,
) -> u64 {
    let is_while = ed.module().get_string(ed.module().op(l).name) == "scf.while";
    if is_while {
        return hoist_while(ed, ctx, l, modes, pure, allocated, hoist_dyn_calls);
    }
    let Some(&region) = ed.module().op(l).regions.first() else {
        return 0;
    };
    let Some(&body) = ed.module().region(region).blocks.first() else {
        return 0;
    };
    if ed.module().region(region).blocks.len() != 1 {
        return 0;
    }
    let certain = runs(ed.module(), ctx, l);
    let Some(func) = function_of(ed.module(), l) else {
        return 0;
    };
    let Some(&fregion) = ed.module().op(func).regions.first() else {
        return 0;
    };
    let mut moved = flatten_single_block_exec_regions(ed, body);
    moved += forward_local_array_loads(ed, ctx, body);
    let listed = allocated.entry(func).or_insert_with(|| allocations(ed.module(), func));
    let roots = roots_of(ed, ctx, func, fregion, modes, listed);
    loop {
        let mut again = false;
        let ops: Vec<OpId> = ed.module().block_ops(body).collect();
        for op in ops {
            if !ed.module().ops.contains(op) || ed.module().op(op).parent != body {
                continue;
            }
            if movable(ed, ctx, l, op, certain, &roots, pure) {
                ed.move_before(op, l);
                moved += 1;
                again = true;
            }
        }
        if !again {
            break;
        }
    }
    moved
        + sink_stores(ed, ctx, l, body, certain, &roots)
        + hoist_buffers(ed, ctx, l, body, &roots, modes)
        + if hoist_dyn_calls {
            hoist_dyn_lookups(ed, ctx, l, body)
        } else {
            0
        }
        + hoist_bounds_asserts(ed, ctx, l, body, pure)
}

/// Hoists loop-invariant ops, safe loads, and vtable lookups out of both the `before`
/// (always runs at least once -> `certain = true`) and `after` (`certain = false`) regions
/// of an `scf.while` loop.
fn hoist_while(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    pure: &ahash::AHashSet<IdentifierId>,
    allocated: &mut AHashMap<OpId, Vec<OpId>>,
    hoist_dyn_calls: bool,
) -> u64 {
    let regions: Vec<_> = ed.module().op(l).regions.to_vec();
    if regions.len() != 2 {
        return 0;
    }
    let Some(func) = function_of(ed.module(), l) else {
        return 0;
    };
    let Some(&fregion) = ed.module().op(func).regions.first() else {
        return 0;
    };
    let listed = allocated.entry(func).or_insert_with(|| allocations(ed.module(), func));
    let roots = roots_of(ed, ctx, func, fregion, modes, listed);
    let mut moved = 0u64;
    for (ri, reg) in regions.into_iter().enumerate() {
        if ed.module().region(reg).blocks.len() != 1 {
            continue;
        }
        let body = ed.module().region(reg).blocks[0];
        let certain = ri == 0; // `before` condition region always runs at least once
        moved += flatten_single_block_exec_regions(ed, body);
        moved += forward_local_array_loads(ed, ctx, body);
        loop {
            let mut again = false;
            let ops: Vec<OpId> = ed.module().block_ops(body).collect();
            for op in ops {
                if !ed.module().ops.contains(op) || ed.module().op(op).parent != body {
                    continue;
                }
                if movable(ed, ctx, l, op, certain, &roots, pure) {
                    ed.move_before(op, l);
                    moved += 1;
                    again = true;
                }
            }
            if !again {
                break;
            }
        }
        if hoist_dyn_calls {
            moved += hoist_dyn_lookups(ed, ctx, l, body);
        }
    }
    moved
}

#[derive(Clone, Copy)]
enum LoopBound {
    Const(i64),
    Value(ValueId),
}

struct LoopBounds {
    iv: ValueId,
    lb: LoopBound,
    ub: LoopBound,
    step: i64,
}

/// Extracts `(iv, lb, ub, step)` for an `scf.for` or `affine.for` loop when `step > 0`.
fn loop_bounds(module: &Module, ctx: &Context, l: OpId, body: crate::parser::ir::ids::BlockId) -> Option<LoopBounds> {
    let iv = *module.block(body).args.first()?;
    let m = Matchers::new(module, ctx);
    let data = module.op(l);
    if module.get_string(data.name) == "scf.for" {
        let lb_v = data.operands.first()?.value;
        let ub_v = data.operands.get(1)?.value;
        let step_v = data.operands.get(2)?.value;
        let step = m.const_int(step_v).and_then(|i| i64::try_from(i).ok())?;
        if step <= 0 {
            return None;
        }
        let lb = m
            .const_int(lb_v)
            .and_then(|i| i64::try_from(i).ok())
            .map_or(LoopBound::Value(lb_v), LoopBound::Const);
        let ub = m
            .const_int(ub_v)
            .and_then(|i| i64::try_from(i).ok())
            .map_or(LoopBound::Value(ub_v), LoopBound::Const);
        return Some(LoopBounds { iv, lb, ub, step });
    }
    if module.get_string(data.name) == "affine.for" {
        let step = m.int_attr(l, "step").and_then(|i| i.to_i64()).unwrap_or(1);
        if step <= 0 {
            return None;
        }
        let mut op_idx = 0usize;
        let lb = if let Some(c) = m.int_attr(l, "lower_bound").and_then(|i| i.to_i64()) {
            LoopBound::Const(c)
        } else {
            let v = data.operands.get(op_idx)?.value;
            op_idx += 1;
            m.const_int(v)
                .and_then(|i| i64::try_from(i).ok())
                .map_or(LoopBound::Value(v), LoopBound::Const)
        };
        let ub = if let Some(c) = m.int_attr(l, "upper_bound").and_then(|i| i.to_i64()) {
            LoopBound::Const(c)
        } else {
            let v = data.operands.get(op_idx)?.value;
            m.const_int(v)
                .and_then(|i| i64::try_from(i).ok())
                .map_or(LoopBound::Value(v), LoopBound::Const)
        };
        return Some(LoopBounds { iv, lb, ub, step });
    }
    None
}

/// What a loop-dependent `index` expression represents relative to the loop's induction variable `iv`.
#[derive(Clone, Copy)]
enum IvExpr {
    /// `iv + base? + offset` (`offset >= 0`, `base` loop-invariant when present).
    Plus { base: Option<ValueId>, offset: i64 },
    /// `(bound - 1) - iv` (reversed 1D indexing, e.g. `Rev` adapter).
    RevFrom(ValueId),
}

fn match_iv_expr(module: &Module, ctx: &Context, v: ValueId, iv: ValueId, l: OpId) -> Option<IvExpr> {
    if v == iv {
        return Some(IvExpr::Plus { base: None, offset: 0 });
    }
    let ValueDef::OpResult { op } = module.value(v).def else {
        return None;
    };
    let d = module.op(op);
    let m = Matchers::new(module, ctx);
    match module.get_string(d.name) {
        "arith.index_cast" | "arith.index_castui" => {
            let inner = d.operands.first()?.value;
            match_iv_expr(module, ctx, inner, iv, l)
        }
        "arith.addi" if d.operands.len() == 2 => {
            let (a, b) = (d.operands[0].value, d.operands[1].value);
            if let Some(c) = m.const_int(b).and_then(|i| i64::try_from(i).ok())
                && c >= 0
                && let Some(IvExpr::Plus { base, offset }) = match_iv_expr(module, ctx, a, iv, l)
            {
                return offset.checked_add(c).map(|o| IvExpr::Plus { base, offset: o });
            }
            if let Some(c) = m.const_int(a).and_then(|i| i64::try_from(i).ok())
                && c >= 0
                && let Some(IvExpr::Plus { base, offset }) = match_iv_expr(module, ctx, b, iv, l)
            {
                return offset.checked_add(c).map(|o| IvExpr::Plus { base, offset: o });
            }
            // Loop-invariant dynamic base + iv (+ const): e.g. `row_offset + j` or `start + i + 1`
            if !inside(module, b, l)
                && let Some(IvExpr::Plus { base: None, offset }) = match_iv_expr(module, ctx, a, iv, l)
            {
                return Some(IvExpr::Plus { base: Some(b), offset });
            }
            if !inside(module, a, l)
                && let Some(IvExpr::Plus { base: None, offset }) = match_iv_expr(module, ctx, b, iv, l)
            {
                return Some(IvExpr::Plus { base: Some(a), offset });
            }
            None
        }
        "arith.subi" if d.operands.len() == 2 => {
            let (a, b) = (d.operands[0].value, d.operands[1].value);
            if matches!(
                match_iv_expr(module, ctx, b, iv, l),
                Some(IvExpr::Plus { base: None, offset: 0 })
            ) {
                // `((bound - 1) - iv)`
                if let ValueDef::OpResult { op: a_op } = module.value(a).def {
                    let ad = module.op(a_op);
                    if module.get_string(ad.name) == "arith.subi"
                        && ad.operands.len() == 2
                        && m.const_int(ad.operands[1].value) == Some(1)
                        && !inside(module, ad.operands[0].value, l)
                    {
                        return Some(IvExpr::RevFrom(ad.operands[0].value));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Extracts a single constant position index from `llvm.extractvalue %p[k]`.
fn extractvalue_single_pos(module: &Module, ctx: &Context, op: OpId) -> Option<i64> {
    use crate::parser::ir::attr::AttrValue;
    let m = Matchers::new(module, ctx);
    let pos = m.attr(op, "position")?;
    let int_of = |a: &AttrValue| match a {
        AttrValue::Int(id, _) => module.get_int(*id).and_then(|v| i64::try_from(v).ok()),
        _ => None,
    };
    match pos {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) if values.len() == 1 => {
            int_of(&values[0])
        }
        other => int_of(other),
    }
}

/// Matches `cond = !overflow(llvm.intr.uadd.with.overflow %iv_arg, %inv_arg)` for an unsigned
/// addition of `bounds.iv` and a loop-invariant value `inv_arg`.
/// Returns `(xori_op, extract_op, uadd_op, inv_arg, pair_val, pair_ty, elem_ty, iv_is_lhs)`.
struct UaddOverflowMatch {
    xori_op: OpId,
    extract_op: OpId,
    uadd_op: OpId,
    inv_arg: ValueId,
    pair_val: ValueId,
    pair_ty: crate::parser::ir::ids::TypeId,
    elem_ty: crate::parser::ir::ids::TypeId,
    iv_val: ValueId,
}

fn match_uadd_overflow_ok(
    module: &Module,
    ctx: &Context,
    cond: ValueId,
    iv: ValueId,
    l: OpId,
) -> Option<UaddOverflowMatch> {
    let ValueDef::OpResult { op: xori_op } = module.value(cond).def else {
        return None;
    };
    let xd = module.op(xori_op);
    if module.get_string(xd.name) != "arith.xori" || xd.operands.len() != 2 {
        return None;
    }
    let m = Matchers::new(module, ctx);
    let flag_val = if m.const_int(xd.operands[1].value) == Some(1) {
        xd.operands[0].value
    } else if m.const_int(xd.operands[0].value) == Some(1) {
        xd.operands[1].value
    } else {
        return None;
    };
    let ValueDef::OpResult { op: extract_op } = module.value(flag_val).def else {
        return None;
    };
    let ed = module.op(extract_op);
    if module.get_string(ed.name) != "llvm.extractvalue"
        || ed.operands.len() != 1
        || extractvalue_single_pos(module, ctx, extract_op) != Some(1)
    {
        return None;
    }
    let pair_val = ed.operands[0].value;
    let ValueDef::OpResult { op: uadd_op } = module.value(pair_val).def else {
        return None;
    };
    let ud = module.op(uadd_op);
    if module.get_string(ud.name) != "llvm.intr.uadd.with.overflow" || ud.operands.len() != 2 {
        return None;
    }
    let (a, b) = (ud.operands[0].value, ud.operands[1].value);
    let elem_ty = module.value(a).ty;
    let pair_ty = module.value(pair_val).ty;
    let (iv_val, inv_arg) = if matches!(
        match_iv_expr(module, ctx, a, iv, l),
        Some(IvExpr::Plus { base: None, offset: 0 })
    ) && !inside(module, b, l)
    {
        (a, b)
    } else if matches!(
        match_iv_expr(module, ctx, b, iv, l),
        Some(IvExpr::Plus { base: None, offset: 0 })
    ) && !inside(module, a, l)
    {
        (b, a)
    } else {
        return None;
    };
    Some(UaddOverflowMatch {
        xori_op,
        extract_op,
        uadd_op,
        inv_arg,
        pair_val,
        pair_ty,
        elem_ty,
        iv_val,
    })
}

/// True if an earlier op in `body` may perform an observable external side effect (such as I/O),
/// in which case we avoid eager hoisting that could trap before that side effect runs.
fn has_prior_observable_effect(
    module: &Module,
    ctx: &Context,
    body: crate::parser::ir::ids::BlockId,
    until: OpId,
    pure: &ahash::AHashSet<IdentifierId>,
) -> bool {
    for op in module.block_ops(body) {
        if op == until {
            return false;
        }
        let d = module.op(op);
        let name = module.get_string(d.name);
        if d.flags.contains(OpFlags::PURE)
            || matches!(
                name,
                "cf.assert"
                    | "contract.requires"
                    | "contract.ensures"
                    | "memref.load"
                    | "memref.store"
                    | "memref.alloca"
                    | "llvm.load"
                    | "llvm.store"
                    | "llvm.alloca"
                    | "llvm.getelementptr"
                    | "llvm.extractvalue"
                    | "llvm.insertvalue"
                    | "llvm.intr.uadd.with.overflow"
                    | "llvm.intr.usub.with.overflow"
                    | "llvm.intr.umul.with.overflow"
                    | "llvm.intr.sadd.with.overflow"
                    | "llvm.intr.ssub.with.overflow"
                    | "llvm.intr.smul.with.overflow"
                    | "scf.yield"
                    | "affine.yield"
            )
        {
            continue;
        }
        if name == "func.call"
            && let Some(callee) = callee_name(module, ctx, op)
            && pure.contains(&callee)
        {
            continue;
        }
        return true;
    }
    false
}

/// Eliminates provably-true bounds `cf.assert` ops inside `l` (Level 1) and hoists unconditional
/// loop-invariant or affine induction-variable bounds checks before `l` (Level 2).
/// Runs innermost-first (with `licm`), so N-D tensor loop nests hoist all axis checks completely out!
fn hoist_bounds_asserts(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    body: crate::parser::ir::ids::BlockId,
    pure: &ahash::AHashSet<IdentifierId>,
) -> u64 {
    use crate::parser::ir::{
        attr::AttrValue,
        ids::TypeId,
        loc::TokenSpanIndex,
        types::Type,
    };

    let Some(bounds) = loop_bounds(ed.module(), ctx, l, body) else {
        return 0;
    };
    let certain = runs(ed.module(), ctx, l);
    let idx_ty = ctx.intern_type(Type::Index);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let mut moved = 0u64;

    let make_const = |ed: &mut Editor<'_>, val: i64, ty: TypeId| -> ValueId {
        let id = ed.module().intern_int(i128::from(val));
        let inner = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = ctx.intern_attr(AttrValue::Typed {
            value: inner,
            ty,
            span: TokenSpanIndex::INVALID,
        });
        let c = ed.create_op_before(ctx, l, "arith.constant", &[], &[ty], &[("value", typed)]);
        ed.module().op(c).results[0].0
    };
    let make_cmp = |ed: &mut Editor<'_>, pred: &str, a: ValueId, b: ValueId| -> ValueId {
        let pid = ed.module().intern_string(pred);
        let pattr = ctx.intern_attr(AttrValue::Str(pid, TokenSpanIndex::INVALID));
        let cmp = ed.create_op_before(ctx, l, "arith.cmpi", &[a, b], &[i1_ty], &[("predicate", pattr)]);
        ed.module().op(cmp).results[0].0
    };
    let bound_value = |ed: &mut Editor<'_>, b: LoopBound, ty: TypeId| -> ValueId {
        match b {
            LoopBound::Const(c) => make_const(ed, c, ty),
            LoopBound::Value(v) => {
                let vty = ed.module().value(v).ty;
                if vty == ty {
                    v
                } else {
                    let cast = ed.create_op_before(ctx, l, "arith.index_castui", &[v], &[ty], &[]);
                    ed.module().op(cast).results[0].0
                }
            }
        }
    };
    // Returns `(!runs) || check` where `runs = (lb < ub)`.
    let guard_by_runs = |ed: &mut Editor<'_>, check: ValueId| -> ValueId {
        if certain {
            return check;
        }
        let lb_v = bound_value(ed, bounds.lb, idx_ty);
        let ub_v = bound_value(ed, bounds.ub, idx_ty);
        let loop_runs = make_cmp(ed, "slt", lb_v, ub_v);
        let one_i1 = make_const(ed, 1, i1_ty);
        let not_runs_op = ed.create_op_before(ctx, l, "arith.xori", &[loop_runs, one_i1], &[i1_ty], &[]);
        let not_runs = ed.module().op(not_runs_op).results[0].0;
        let guarded_op = ed.create_op_before(ctx, l, "arith.ori", &[not_runs, check], &[i1_ty], &[]);
        ed.module().op(guarded_op).results[0].0
    };

    let ops: Vec<OpId> = ed.module().block_ops(body).collect();
    for op in ops {
        if !ed.module().ops.contains(op) || ed.module().op(op).parent != body {
            continue;
        }
        if !crate::parser::dialects::cf::is_assert(ed.module().get_string(ed.module().op(op).name)) {
            continue;
        }
        let (cond, extras_invariant, loc) = {
            let m = ed.module();
            let d = m.op(op);
            let Some(c) = d.operands.first().map(|u| u.value) else {
                continue;
            };
            let extras_ok = d.operands.iter().skip(1).all(|u| !inside(m, u.value, l));
            (c, extras_ok, d.loc)
        };

        // Case 0: Loop-invariant `cf.assert` (e.g. outer axis check inside inner N-D loop, or constant `0 < 2`).
        if !inside(ed.module(), cond, l) {
            // Erase trivially-true constant `arith.cmpi ult, C1, C2` (`0 <= C1 < C2`) immediately!
            let trivial_true = {
                let module = ed.module();
                let m = Matchers::new(module, ctx);
                if let ValueDef::OpResult { op: cmp_op } = module.value(cond).def
                    && module.get_string(module.op(cmp_op).name) == "arith.cmpi"
                    && module.op(cmp_op).operands.len() == 2
                    && matches!(
                        m.attr(cmp_op, "predicate"),
                        Some(AttrValue::Str(s, _)) if module.get_string(*s) == "ult"
                    )
                    && let (Some(a), Some(b)) = (
                        m.const_int(module.op(cmp_op).operands[0].value),
                        m.const_int(module.op(cmp_op).operands[1].value),
                    )
                {
                    a >= 0 && b >= 0 && a < b
                } else {
                    m.const_int(cond) == Some(1)
                }
            };
            if trivial_true {
                ed.erase_op(op);
                moved += 1;
                continue;
            }
            if !extras_invariant || has_prior_observable_effect(ed.module(), ctx, body, op, pure) {
                continue;
            }
            ed.set_loc(loc);
            let hoisted_cond = guard_by_runs(ed, cond);
            ed.set_operand(op, 0, hoisted_cond);
            ed.move_before(op, l);
            moved += 1;
            continue;
        }

        // Peel any loop-invariant `arith.ori %guard, %inner` wrappers (e.g. from inner-loop hoisting
        // in N-D tensor loop nests: `forall i: (G || P(i)) <=> G || (forall i: P(i))`).
        let mut or_guards: Vec<ValueId> = Vec::new();
        let mut inner_cond = cond;
        loop {
            let module = ed.module();
            let ValueDef::OpResult { op: def_op } = module.value(inner_cond).def else {
                break;
            };
            let dd = module.op(def_op);
            if module.get_string(dd.name) != "arith.ori" || dd.operands.len() != 2 {
                break;
            }
            let (a, b) = (dd.operands[0].value, dd.operands[1].value);
            if !inside(module, a, l) && inside(module, b, l) {
                or_guards.push(a);
                inner_cond = b;
            } else if !inside(module, b, l) && inside(module, a, l) {
                or_guards.push(b);
                inner_cond = a;
            } else {
                break;
            }
        }

        // Helper: computes the maximum induction value reached by `l` (assuming `lo slt ub`),
        // exact for both `step == 1` (`ub - 1`) and `step > 1` (`lo + ((ub - 1 - lo) / step) * step`).
        let compute_max_iv = |ed: &mut Editor<'_>, ty: TypeId| -> ValueId {
            let ub_v = bound_value(ed, bounds.ub, ty);
            let one_v = make_const(ed, 1, ty);
            let ub_m1_op = ed.create_op_before(ctx, l, "arith.subi", &[ub_v, one_v], &[ty], &[]);
            let ub_m1 = ed.module().op(ub_m1_op).results[0].0;
            if bounds.step == 1 {
                return ub_m1;
            }
            let lo_v = bound_value(ed, bounds.lb, ty);
            let span_op = ed.create_op_before(ctx, l, "arith.subi", &[ub_m1, lo_v], &[ty], &[]);
            let span = ed.module().op(span_op).results[0].0;
            let step_v = make_const(ed, bounds.step, ty);
            let trips_op = ed.create_op_before(ctx, l, "arith.divui", &[span, step_v], &[ty], &[]);
            let trips = ed.module().op(trips_op).results[0].0;
            let delta_op = ed.create_op_before(ctx, l, "arith.muli", &[trips, step_v], &[ty], &[]);
            let delta = ed.module().op(delta_op).results[0].0;
            let max_op = ed.create_op_before(ctx, l, "arith.addi", &[lo_v, delta], &[ty], &[]);
            ed.module().op(max_op).results[0].0
        };
        let apply_no_wrap = |ed: &mut Editor<'_>, check: ValueId, ty: TypeId| -> ValueId {
            if matches!(bounds.lb, LoopBound::Const(lo) if lo >= 0) {
                return check;
            }
            let lo_v = bound_value(ed, bounds.lb, ty);
            let ub_v = bound_value(ed, bounds.ub, ty);
            let no_wrap = make_cmp(ed, "ult", lo_v, ub_v);
            let both_op = ed.create_op_before(ctx, l, "arith.andi", &[no_wrap, check], &[i1_ty], &[]);
            ed.module().op(both_op).results[0].0
        };

        // Case 1: Unsigned overflow assert on `iv + inv` (`!overflow(llvm.intr.uadd.with.overflow iv, inv)`).
        if let Some(ov) = match_uadd_overflow_ok(ed.module(), ctx, inner_cond, bounds.iv, l) {
            let elem_bits: Option<u32> = match ctx.get_type(ov.elem_ty.base()) {
                Some(Type::Integer(b)) if (1..=64).contains(b) => Some(*b),
                Some(Type::Index) => Some(ed.module().target.pointer_width()),
                _ => None,
            };
            let inv_const = Matchers::new(ed.module(), ctx).const_int(ov.inv_arg);
            let always_ok = match (bounds.lb, bounds.ub, inv_const, elem_bits) {
                (LoopBound::Const(lo), LoopBound::Const(hi), Some(c), Some(bits))
                    if lo >= 0 && c >= 0 =>
                {
                    if hi <= lo {
                        true
                    } else {
                        let max_val: u128 = if bits == 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
                        let last = (hi - 1) as u128;
                        last.saturating_add(c as u128) <= max_val
                    }
                }
                _ => false,
            };
            if always_ok {
                ed.erase_op(op);
                if cond != inner_cond
                    && let ValueDef::OpResult { op: or_op } = ed.module().value(cond).def
                    && ed.module().ops.contains(or_op)
                    && !ed.uses().has_uses(cond)
                {
                    ed.erase_op(or_op);
                }
                if ed.module().ops.contains(ov.xori_op) && !ed.uses().has_uses(inner_cond) {
                    ed.erase_op(ov.xori_op);
                }
                if ed.module().ops.contains(ov.extract_op) {
                    let fval = ed.module().op(ov.extract_op).results[0].0;
                    if !ed.uses().has_uses(fval) {
                        ed.erase_op(ov.extract_op);
                    }
                }
                if ed.module().ops.contains(ov.uadd_op) && !ed.uses().has_uses(ov.pair_val) {
                    ed.erase_op(ov.uadd_op);
                }
                moved += 1;
                continue;
            }
            // Level 2: hoist `uadd.with.overflow(max_iv, inv)` before `l`.
            let wrapped_val: Option<ValueId> = {
                let m = ed.module();
                m.op(op)
                    .operands
                    .iter()
                    .skip(1)
                    .map(|u| u.value)
                    .find(|&v| {
                        if let ValueDef::OpResult { op: dop } = m.value(v).def {
                            let dd = m.op(dop);
                            m.get_string(dd.name) == "llvm.extractvalue"
                                && dd.operands.first().is_some_and(|u| u.value == ov.pair_val)
                                && extractvalue_single_pos(m, ctx, dop) == Some(0)
                        } else {
                            false
                        }
                    })
            };
            let extras_hoistable = extras_invariant || {
                let m = ed.module();
                m.op(op).operands.iter().skip(1).all(|u| {
                    !inside(m, u.value, l)
                        || u.value == bounds.iv
                        || u.value == ov.iv_val
                        || wrapped_val == Some(u.value)
                })
            };
            if extras_hoistable
                && elem_bits.is_some()
                && !has_prior_observable_effect(ed.module(), ctx, body, op, pure)
            {
                ed.set_loc(loc);
                let max_iv = compute_max_iv(ed, ov.elem_ty);
                let pair_op = ed.create_op_before(
                    ctx,
                    l,
                    "llvm.intr.uadd.with.overflow",
                    &[max_iv, ov.inv_arg],
                    &[ov.pair_ty],
                    &[],
                );
                let max_pair = ed.module().op(pair_op).results[0].0;
                let pos1_id = ed.module().intern_int(1);
                let pos1_attr = ctx.intern_attr(AttrValue::DenseArray {
                    elem: ctx.intern_type(Type::Integer(64)),
                    values: vec![AttrValue::Int(pos1_id, TokenSpanIndex::INVALID)],
                    span: TokenSpanIndex::INVALID,
                });
                let flag_op = ed.create_op_before(
                    ctx,
                    l,
                    "llvm.extractvalue",
                    &[max_pair],
                    &[i1_ty],
                    &[("position", pos1_attr)],
                );
                let flag_v = ed.module().op(flag_op).results[0].0;
                let one_i1 = make_const(ed, 1, i1_ty);
                let ok_op = ed.create_op_before(ctx, l, "arith.xori", &[flag_v, one_i1], &[i1_ty], &[]);
                let ok_v = ed.module().op(ok_op).results[0].0;
                if let Some(wv) = wrapped_val {
                    let pos0_id = ed.module().intern_int(0);
                    let pos0_attr = ctx.intern_attr(AttrValue::DenseArray {
                        elem: ctx.intern_type(Type::Integer(64)),
                        values: vec![AttrValue::Int(pos0_id, TokenSpanIndex::INVALID)],
                        span: TokenSpanIndex::INVALID,
                    });
                    let sum_op = ed.create_op_before(
                        ctx,
                        l,
                        "llvm.extractvalue",
                        &[max_pair],
                        &[ov.elem_ty],
                        &[("position", pos0_attr)],
                    );
                    let max_sum = ed.module().op(sum_op).results[0].0;
                    let n_ops = ed.module().op(op).operands.len();
                    for k in 1..n_ops {
                        let v = ed.module().op(op).operands[k].value;
                        if v == bounds.iv || v == ov.iv_val {
                            ed.set_operand(op, k, max_iv);
                        } else if v == wv {
                            ed.set_operand(op, k, max_sum);
                        }
                    }
                } else if !extras_invariant {
                    let n_ops = ed.module().op(op).operands.len();
                    for k in 1..n_ops {
                        let v = ed.module().op(op).operands[k].value;
                        if v == bounds.iv || v == ov.iv_val {
                            ed.set_operand(op, k, max_iv);
                        }
                    }
                }
                let ok_no_wrap = apply_no_wrap(ed, ok_v, ov.elem_ty);
                let mut hoisted_cond = guard_by_runs(ed, ok_no_wrap);
                for g in or_guards.into_iter().rev() {
                    let or_op = ed.create_op_before(ctx, l, "arith.ori", &[g, hoisted_cond], &[i1_ty], &[]);
                    hoisted_cond = ed.module().op(or_op).results[0].0;
                }
                ed.set_operand(op, 0, hoisted_cond);
                ed.move_before(op, l);
                if cond != inner_cond
                    && let ValueDef::OpResult { op: or_op } = ed.module().value(cond).def
                    && ed.module().ops.contains(or_op)
                    && !ed.uses().has_uses(cond)
                {
                    ed.erase_op(or_op);
                }
                if ed.module().ops.contains(ov.xori_op) && !ed.uses().has_uses(inner_cond) {
                    ed.erase_op(ov.xori_op);
                }
                if ed.module().ops.contains(ov.extract_op) {
                    let fval = ed.module().op(ov.extract_op).results[0].0;
                    if !ed.uses().has_uses(fval) {
                        ed.erase_op(ov.extract_op);
                    }
                }
                if let Some(wv) = wrapped_val
                    && let ValueDef::OpResult { op: wop } = ed.module().value(wv).def
                    && ed.module().ops.contains(wop)
                    && !ed.uses().has_uses(wv)
                {
                    ed.erase_op(wop);
                }
                if ed.module().ops.contains(ov.uadd_op) && !ed.uses().has_uses(ov.pair_val) {
                    ed.erase_op(ov.uadd_op);
                }
                moved += 1;
                continue;
            }
        }

        // Case 2: Bounds check `inner_cond = arith.cmpi ult, %lhs, %rhs`.
        let cmp_info = {
            let module = ed.module();
            let ValueDef::OpResult { op: cmp_op } = module.value(inner_cond).def else {
                continue;
            };
            let cd = module.op(cmp_op);
            if module.get_string(cd.name) != "arith.cmpi" || cd.operands.len() != 2 {
                continue;
            }
            let m = Matchers::new(module, ctx);
            let pred = match m.attr(cmp_op, "predicate") {
                Some(AttrValue::Str(s, _)) => Some(module.get_string(*s)),
                Some(AttrValue::Id(id, _)) => Some(module.get_ident(*id)),
                _ => None,
            };
            if pred != Some("ult") {
                continue;
            }
            let lhs = cd.operands[0].value;
            let rhs = cd.operands[1].value;
            if inside(module, rhs, l) {
                continue;
            }
            let rhs_const = m.const_int(rhs).and_then(|i| i64::try_from(i).ok());
            let rhs_ty = module.value(rhs).ty;
            let iv_expr = match_iv_expr(module, ctx, lhs, bounds.iv, l);
            (cmp_op, lhs, rhs, rhs_const, rhs_ty, iv_expr)
        };
        let (cmp_op, lhs, rhs, rhs_const, rhs_ty, Some(iv_expr)) = cmp_info else {
            continue;
        };

        // Level 1: Tautology elimination (always 100% sound — check can NEVER fail!).
        let always_true = match (bounds.lb, iv_expr) {
            (LoopBound::Const(lo), IvExpr::Plus { base: None, offset: 0 }) if lo >= 0 => {
                match (bounds.ub, rhs_const) {
                    (LoopBound::Value(ub_v), _) if ub_v == rhs => true,
                    (LoopBound::Const(hi), Some(r)) if hi <= r => true,
                    _ => false,
                }
            }
            (LoopBound::Const(0), IvExpr::RevFrom(rev_bound)) if rev_bound == rhs => {
                match (bounds.ub, rhs_const) {
                    (LoopBound::Value(ub_v), _) if ub_v == rhs => true,
                    (LoopBound::Const(hi), Some(r)) if hi <= r => true,
                    _ => false,
                }
            }
            _ => false,
        };
        if always_true {
            ed.erase_op(op);
            if cond != inner_cond
                && let ValueDef::OpResult { op: or_op } = ed.module().value(cond).def
                && ed.module().ops.contains(or_op)
                && !ed.uses().has_uses(cond)
            {
                ed.erase_op(or_op);
            }
            if ed.module().ops.contains(cmp_op) && !ed.uses().has_uses(inner_cond) {
                ed.erase_op(cmp_op);
            }
            moved += 1;
            continue;
        }

        // Level 2: Hoist `iv + base? + offset < rhs` (`step >= 1`, constant or dynamic `lb`) before `l`!
        let IvExpr::Plus { base, offset } = iv_expr else {
            continue;
        };
        let hoistable_extras = extras_invariant || {
            let m = ed.module();
            m.op(op)
                .operands
                .iter()
                .skip(1)
                .all(|u| !inside(m, u.value, l) || u.value == bounds.iv || u.value == lhs)
        };
        if !hoistable_extras || has_prior_observable_effect(ed.module(), ctx, body, op, pure) {
            continue;
        }

        ed.set_loc(loc);
        let fast_unit_zero_lo =
            bounds.step == 1 && matches!(bounds.lb, LoopBound::Const(0)) && base.is_none();
        let max_iv_for_extras = if !extras_invariant || !fast_unit_zero_lo {
            Some(compute_max_iv(ed, rhs_ty))
        } else {
            None
        };
        if !extras_invariant {
            let max_iv = max_iv_for_extras.unwrap();
            let mut max_lhs = max_iv;
            if let Some(base_v) = base {
                let b_cast = if ed.module().value(base_v).ty == rhs_ty {
                    base_v
                } else {
                    let c = ed.create_op_before(ctx, l, "arith.index_castui", &[base_v], &[rhs_ty], &[]);
                    ed.module().op(c).results[0].0
                };
                let add_op = ed.create_op_before(ctx, l, "arith.addi", &[max_lhs, b_cast], &[rhs_ty], &[]);
                max_lhs = ed.module().op(add_op).results[0].0;
            }
            if offset != 0 {
                let off_v = make_const(ed, offset, rhs_ty);
                let add_op = ed.create_op_before(ctx, l, "arith.addi", &[max_lhs, off_v], &[rhs_ty], &[]);
                max_lhs = ed.module().op(add_op).results[0].0;
            }
            let n_ops = ed.module().op(op).operands.len();
            for k in 1..n_ops {
                let v = ed.module().op(op).operands[k].value;
                if v == bounds.iv {
                    ed.set_operand(op, k, max_iv);
                } else if v == lhs {
                    ed.set_operand(op, k, max_lhs);
                }
            }
        }
        let mut hoisted_cond = if fast_unit_zero_lo && offset == 0 {
            let ub_v = bound_value(ed, bounds.ub, rhs_ty);
            // When `lo == 0` and `step == 1`, `ub == 0` satisfies `0 <= rhs` (`ule`) automatically.
            make_cmp(ed, "ule", ub_v, rhs)
        } else if fast_unit_zero_lo {
            let ub_v = bound_value(ed, bounds.ub, rhs_ty);
            let off_v = make_const(ed, offset, rhs_ty);
            let off_le_rhs = make_cmp(ed, "ule", off_v, rhs);
            let lim_op = ed.create_op_before(ctx, l, "arith.subi", &[rhs, off_v], &[rhs_ty], &[]);
            let lim = ed.module().op(lim_op).results[0].0;
            let ub_le_lim = make_cmp(ed, "ule", ub_v, lim);
            let both_op = ed.create_op_before(ctx, l, "arith.andi", &[off_le_rhs, ub_le_lim], &[i1_ty], &[]);
            let both = ed.module().op(both_op).results[0].0;
            guard_by_runs(ed, both)
        } else {
            // General overflow-safe unsigned check for `max_iv + base? + offset < rhs`:
            // peel `offset` and `base` from `rhs` (`x <= lim`, `lim -= x`), then check `max_iv < lim`.
            let max_iv = max_iv_for_extras.unwrap();
            let mut lim = rhs;
            let mut ok: Option<ValueId> = None;
            let and_ok = |ed: &mut Editor<'_>, acc: Option<ValueId>, cond: ValueId| -> ValueId {
                match acc {
                    None => cond,
                    Some(prev) => {
                        let a = ed.create_op_before(ctx, l, "arith.andi", &[prev, cond], &[i1_ty], &[]);
                        ed.module().op(a).results[0].0
                    }
                }
            };
            if offset != 0 {
                let off_v = make_const(ed, offset, rhs_ty);
                let off_le = make_cmp(ed, "ule", off_v, lim);
                ok = Some(and_ok(ed, ok, off_le));
                let sub = ed.create_op_before(ctx, l, "arith.subi", &[lim, off_v], &[rhs_ty], &[]);
                lim = ed.module().op(sub).results[0].0;
            }
            if let Some(base_v) = base {
                let b_cast = if ed.module().value(base_v).ty == rhs_ty {
                    base_v
                } else {
                    let c = ed.create_op_before(ctx, l, "arith.index_castui", &[base_v], &[rhs_ty], &[]);
                    ed.module().op(c).results[0].0
                };
                let base_le = make_cmp(ed, "ule", b_cast, lim);
                ok = Some(and_ok(ed, ok, base_le));
                let sub = ed.create_op_before(ctx, l, "arith.subi", &[lim, b_cast], &[rhs_ty], &[]);
                lim = ed.module().op(sub).results[0].0;
            }
            let max_lt_lim = make_cmp(ed, "ult", max_iv, lim);
            let combined = and_ok(ed, ok, max_lt_lim);
            let no_wrap = apply_no_wrap(ed, combined, rhs_ty);
            guard_by_runs(ed, no_wrap)
        };
        // Re-apply any peeled loop-invariant `arith.ori` guards (`G || hoisted_cond`).
        for g in or_guards.into_iter().rev() {
            let or_op = ed.create_op_before(ctx, l, "arith.ori", &[g, hoisted_cond], &[i1_ty], &[]);
            hoisted_cond = ed.module().op(or_op).results[0].0;
        }
        ed.set_operand(op, 0, hoisted_cond);
        ed.move_before(op, l);
        if cond != inner_cond
            && let ValueDef::OpResult { op: or_op } = ed.module().value(cond).def
            && ed.module().ops.contains(or_op)
            && !ed.uses().has_uses(cond)
        {
            ed.erase_op(or_op);
        }
        if ed.module().ops.contains(cmp_op) && !ed.uses().has_uses(inner_cond) {
            ed.erase_op(cmp_op);
        }
        moved += 1;
    }

    moved
}

/// Hoists loop-invariant vtable function-pointer loads out of `dyn.call` ops inside `body`,
/// leaving a direct register `func.call_indirect` inside the loop and deduplicating repeated
/// `(vt, slot, fn_ty)` loads within the same loop.
fn hoist_dyn_lookups(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    body: crate::parser::ir::ids::BlockId,
) -> u64 {
    use crate::parser::{
        dialects::dyn_::slot_of,
        ir::{
            attr::AttrValue,
            ids::TypeId,
            loc::TokenSpanIndex,
            types::{Type, TypeSig},
        },
    };
    use smallvec::SmallVec;

    let dyn_call = ed.module().intern_string("dyn.call");
    let ops: Vec<OpId> = ed
        .module()
        .block_ops(body)
        .filter(|&op| ed.module().op(op).name == dyn_call)
        .collect();
    if ops.is_empty() {
        return 0;
    }

    let ptr_ty = ctx.intern_type(Type::Ptr);
    let elem_attr = ctx.intern_attr(AttrValue::Type(ptr_ty, TokenSpanIndex::INVALID));
    let mut hoisted_fns: AHashMap<(ValueId, u32, TypeId), ValueId> = AHashMap::new();
    let mut moved = 0u64;

    for op in ops {
        if !ed.module().ops.contains(op) || ed.module().op(op).parent != body {
            continue;
        }
        let Some(slot) = slot_of(ctx, ed.module(), op) else {
            continue;
        };
        let (data_ptr, vt_ptr, extra_args, old_results, res_tys, loc) = {
            let d = ed.module().op(op);
            if d.operands.len() < 2 {
                continue;
            }
            let vt = d.operands[1].value;
            if inside(ed.module(), vt, l) {
                continue;
            }
            let extra: SmallVec<[ValueId; 8]> = d.operands[2..].iter().map(|u| u.value).collect();
            let old_res: SmallVec<[ValueId; 2]> = d.results.iter().map(|&(v, _)| v).collect();
            let rtys: SmallVec<[TypeId; 2]> = old_res
                .iter()
                .map(|&v| ed.module().value(v).ty)
                .collect();
            (d.operands[0].value, vt, extra, old_res, rtys, d.loc)
        };

        let mut inputs = Vec::with_capacity(1 + extra_args.len());
        inputs.push(ptr_ty);
        for &arg in &extra_args {
            inputs.push(ed.module().value(arg).ty);
        }
        let fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: inputs.into(),
            outputs: res_tys.iter().copied().collect(),
        }));

        let fn_val = if let Some(&cached) = hoisted_fns.get(&(vt_ptr, slot, fn_ty)) {
            cached
        } else {
            let slot_int = ed.module().intern_int(i128::from(slot));
            let idx_list = ctx.intern_attr(AttrValue::List(
                vec![AttrValue::Int(slot_int, TokenSpanIndex::INVALID)],
                TokenSpanIndex::INVALID,
            ));
            ed.set_loc(loc);
            let gep = ed.create_op_before(
                ctx,
                l,
                "llvm.getelementptr",
                &[vt_ptr],
                &[ptr_ty],
                &[("elem_type", elem_attr), ("rawConstantIndices", idx_list)],
            );
            let slot_ptr = ed.module().op(gep).results[0].0;
            let load = ed.create_op_before(ctx, l, "llvm.load", &[slot_ptr], &[ptr_ty], &[]);
            let raw_fn = ed.module().op(load).results[0].0;
            let cast = ed.create_op_before(
                ctx,
                l,
                "builtin.unrealized_conversion_cast",
                &[raw_fn],
                &[fn_ty],
                &[],
            );
            let fval = ed.module().op(cast).results[0].0;
            hoisted_fns.insert((vt_ptr, slot, fn_ty), fval);
            fval
        };

        let mut call_operands: SmallVec<[ValueId; 8]> =
            SmallVec::with_capacity(2 + extra_args.len());
        call_operands.push(fn_val);
        call_operands.push(data_ptr);
        call_operands.extend_from_slice(&extra_args);
        ed.set_loc(loc);
        let call = ed.create_op_before(ctx, op, "func.call_indirect", &call_operands, &res_tys, &[]);
        let new_res: SmallVec<[ValueId; 2]> =
            ed.module().op(call).results.iter().map(|&(v, _)| v).collect();
        for (&old_v, &new_v) in old_results.iter().zip(new_res.iter()) {
            ed.replace_all_uses(old_v, new_v);
        }
        ed.erase_op(op);
        moved += 1;
    }

    moved
}

/// Whether `op` of the body can move before the loop.
/// Strips `llvm.getelementptr` chains to find the base pointer value.
fn ptr_base(module: &Module, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let ValueDef::OpResult { op } = module.value(v).def else {
            break;
        };
        let d = module.op(op);
        if module.get_string(d.name) == "llvm.getelementptr" && !d.operands.is_empty() {
            v = d.operands[0].value;
        } else {
            break;
        }
    }
    v
}

/// True when `v` is derived from a local `llvm.alloca` that never escapes (only GEP/load/store).
fn is_local_alloca_ptr(ed: &Editor<'_>, ptr: ValueId) -> Option<ValueId> {
    let m = ed.module();
    let base = ptr_base(m, ptr);
    let ValueDef::OpResult { op } = m.value(base).def else {
        return None;
    };
    if m.get_string(m.op(op).name) != "llvm.alloca" {
        return None;
    }
    let mut work = vec![base];
    let mut seen = ahash::AHashSet::new();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for u in ed.uses().uses_of(v) {
            let d = m.op(u.op);
            match m.get_string(d.name) {
                "llvm.load" if u.slot == crate::parser::pass::UseSlot::Operand(0) => {}
                "llvm.store" if u.slot == crate::parser::pass::UseSlot::Operand(1) => {}
                "llvm.getelementptr" if u.slot == crate::parser::pass::UseSlot::Operand(0) => {
                    if let Some(&(r, _)) = d.results.first() {
                        work.push(r);
                    }
                }
                _ => return None,
            }
        }
    }
    Some(base)
}

/// Whether any op in `l` may write to raw pointer `ptr` (using local `llvm.alloca` disjointness).
fn ptr_written_in(ed: &Editor<'_>, l: OpId, _ptr: ValueId, local_alloca: Option<ValueId>) -> bool {
    let m = ed.module();
    for op in ops_under(m, l) {
        if op == l {
            continue;
        }
        let d = m.op(op);
        match m.get_string(d.name) {
            "llvm.load" | "memref.load" | "affine.load" | "vector.load" | "vector.maskedload"
            | "vector.transfer_read" | "vector.gather" | "vector.expandload" | "memref.dim"
            | "arith.assume_range" | "llvm.intr.assume" => {}
            name if local_alloca.is_some() && crate::parser::dialects::cf::is_assert(name) => {}
            "llvm.store" if d.operands.len() == 2 => {
                let st_base = ptr_base(m, d.operands[1].value);
                if let Some(la) = local_alloca {
                    if st_base == la {
                        return true;
                    }
                    // Disjoint local alloca cannot alias any other pointer!
                    continue;
                }
                return true;
            }
            "memref.store" | "memref.copy" | "memref.dealloc" => {
                if local_alloca.is_some() {
                    // A non-escaping local `llvm.alloca` cannot alias any `memref`.
                    continue;
                }
                return true;
            }
            "func.call" | "func.call_indirect" => {
                if local_alloca.is_some() {
                    // Non-escaping alloca was never passed to any call.
                    continue;
                }
                return true;
            }
            _ => {
                let flags = d.flags;
                let structure = !d.regions.is_empty()
                    || flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH);
                if !structure && (flags.may_access_memory() || flags.has_side_effects()) {
                    if local_alloca.is_some() && !d.operands.iter().any(|u| ptr_base(m, u.value) == local_alloca.unwrap()) {
                        // Conservative: still bail on unknown intrinsics unless pure.
                        return true;
                    }
                    return true;
                }
            }
        }
    }
    false
}

/// Sinks loop-invariant `memref.store %val, %buf[%idx...]` out of a loop that certainly runs
/// (`certain == true`) when nothing else in the loop reads or writes a place that may alias it.
fn sink_stores(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    body: crate::parser::ir::ids::BlockId,
    certain: bool,
    roots: &AHashMap<ValueId, crate::parser::passes::mem_opt::Root>,
) -> u64 {
    if !certain {
        return 0;
    }
    let after = ed.module().op(l).next;
    if !after.is_valid() {
        return 0;
    }
    let candidates: Vec<OpId> = {
        let m = ed.module();
        let matchers = Matchers::new(m, ctx);
        let alias = Alias { module: m, roots };
        let mut out = Vec::new();
        let mut loop_ops: Option<Vec<OpId>> = None;
        for op in m.block_ops(body) {
            let d = m.op(op);
            if m.get_string(d.name) != "memref.store"
                || d.operands.len() < 2
                || matchers.attr(op, "volatile").is_some()
                || d.operands.iter().any(|u| inside(m, u.value, l))
            {
                continue;
            }
            let operands: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
            let key = key_of(&matchers, operands[1], &operands[2..]);
            // Ensure NO other op in `l` reads or writes a place that may alias `key`.
            let ops_in_loop = loop_ops.get_or_insert_with(|| ops_under(m, l));
            let mut safe = true;
            for &other in ops_in_loop.iter() {
                if other == l || other == op {
                    continue;
                }
                let od = m.op(other);
                let o_ops: Vec<ValueId> = od.operands.iter().map(|u| u.value).collect();
                match m.get_string(od.name) {
                    "memref.load" if !o_ops.is_empty() => {
                        if alias.may_alias(&key_of(&matchers, o_ops[0], &o_ops[1..]), &key) {
                            safe = false;
                            break;
                        }
                    }
                    "memref.store" if o_ops.len() >= 2 => {
                        if alias.may_alias(&key_of(&matchers, o_ops[1], &o_ops[2..]), &key) {
                            safe = false;
                            break;
                        }
                    }
                    "memref.copy" if o_ops.len() == 2 => {
                        if alias.may_alias_buffer(&key, &Key(o_ops[0], Vec::new()))
                            || alias.may_alias_buffer(&key, &Key(o_ops[1], Vec::new()))
                        {
                            safe = false;
                            break;
                        }
                    }
                    "memref.dealloc" if o_ops.len() == 1 => {
                        if alias.may_alias_buffer(&key, &Key(o_ops[0], Vec::new())) {
                            safe = false;
                            break;
                        }
                    }
                    "memref.dim" => {}
                    "func.call" => {
                        if !alias.survives_call(alias.root(key.0), &o_ops) {
                            safe = false;
                            break;
                        }
                    }
                    _ => {
                        let f = od.flags;
                        let structure = !od.regions.is_empty()
                            || f.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH);
                        if !structure && (f.may_access_memory() || f.has_side_effects()) {
                            safe = false;
                            break;
                        }
                    }
                }
            }
            if safe {
                out.push(op);
            }
        }
        out
    };
    let mut sunk = 0u64;
    for st in candidates {
        if ed.module().ops.contains(st) && ed.module().op(st).parent == body {
            ed.move_before(st, after);
            sunk += 1;
        }
    }
    sunk
}

fn movable(
    ed: &Editor<'_>,
    ctx: &Context,
    l: OpId,
    op: OpId,
    certain: bool,
    roots: &AHashMap<ValueId, crate::parser::passes::mem_opt::Root>,
    pure: &ahash::AHashSet<IdentifierId>,
) -> bool {
    let module = ed.module();
    let data = module.op(op);
    let flags = data.flags;
    if !data.regions.is_empty()
        || !data.successors.is_empty()
        || flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH)
    {
        return false;
    }
    if data.operands.iter().any(|u| inside(module, u.value, l)) {
        return false;
    }
    let traps = flags.contains(OpFlags::MAY_TRAP);
    let is_local_llvm_load = module.get_string(data.name) == "llvm.load"
        && data.operands.len() == 1
        && is_local_alloca_ptr(ed, data.operands[0].value).is_some();
    if traps && !certain && !is_local_llvm_load {
        return false;
    }
    if flags.contains(OpFlags::PURE) {
        return true;
    }
    // an op whose only effect is to trap (a division): the loop certainly runs, so it is done anyway
    if traps
        && !flags.intersects(
            OpFlags::MAY_STORE
                | OpFlags::MAY_LOAD
                | OpFlags::WRITES_FLAGS
                | OpFlags::NORETURN
                | OpFlags::CALL,
        )
    {
        return true;
    }
    // a call to a pure function reads only what it is given: it moves if the loop writes none of that
    if module.get_string(data.name) == "func.call"
        && callee_name(module, ctx, op).is_some_and(|c| pure.contains(&c))
    {
        let m = Matchers::new(module, ctx);
        let alias = Alias { module, roots };
        return data
            .operands
            .iter()
            .filter(|u| points_at_memory(module, ctx, u.value))
            .all(|u| !written_in(module, &m, &alias, l, &Key(u.value, Vec::new())));
    }
    // a load whose place nothing in the loop may write
    if module.get_string(data.name) == "memref.load"
        && !data.operands.is_empty()
        && data.results.len() == 1
    {
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let m = Matchers::new(module, ctx);
        let key = key_of(&m, operands[0], &operands[1..]);
        let alias = Alias { module, roots };
        return !written_in(module, &m, &alias, l, &key);
    }
    // a non-volatile `llvm.load` from a loop-invariant pointer nothing in the loop may write
    if module.get_string(data.name) == "llvm.load"
        && data.operands.len() == 1
        && data.results.len() == 1
    {
        let m = Matchers::new(module, ctx);
        if m.attr(op, "volatile").is_some() {
            return false;
        }
        let ptr = data.operands[0].value;
        let local_alloca = is_local_alloca_ptr(ed, ptr);
        if !certain && local_alloca.is_none() {
            return false;
        }
        return !ptr_written_in(ed, l, ptr, local_alloca);
    }
    false
}

/// Whether something in the loop may write `key`, or does something unknown.
fn written_in(module: &Module, m: &Matchers<'_>, alias: &Alias<'_>, l: OpId, key: &Key) -> bool {
    for op in ops_under(module, l) {
        if op == l {
            continue;
        }
        let data = module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        match module.get_string(data.name) {
            "memref.load" | "affine.load" | "vector.load" | "vector.maskedload"
            | "vector.transfer_read" | "vector.gather" | "vector.expandload" | "memref.dim"
            | "llvm.load" | "arith.assume_range" | "llvm.intr.assume" => {}
            "memref.store" if operands.len() >= 2 => {
                if alias.may_alias(&key_of(m, operands[1], &operands[2..]), key) {
                    return true;
                }
            }
            "memref.copy" if operands.len() == 2 => {
                if alias.may_alias_buffer(key, &Key(operands[1], Vec::new())) {
                    return true;
                }
            }
            "memref.dealloc" if operands.len() == 1 => {
                if alias.may_alias_buffer(key, &Key(operands[0], Vec::new())) {
                    return true;
                }
            }
            "func.call" | "func.call_indirect" => {
                if !alias.survives_call(alias.root(key.0), &operands) {
                    return true;
                }
            }
            _ => {
                let flags = data.flags;
                let structure = !data.regions.is_empty()
                    || flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH);
                if !structure && (flags.may_access_memory() || flags.has_side_effects()) {
                    return true;
                }
            }
        }
    }
    false
}

/// An `alloc` of the body that is freed in it and never leaves a turn is made once, outside.
fn hoist_buffers(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    body: crate::parser::ir::ids::BlockId,
    _roots: &AHashMap<ValueId, crate::parser::passes::mem_opt::Root>,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
) -> u64 {
    let alloc = ed.module().intern_string("memref.alloc");
    let dealloc = ed.module().intern_string("memref.dealloc");
    let candidates: Vec<OpId> = ed
        .module()
        .block_ops(body)
        .filter(|&o| ed.module().op(o).name == alloc)
        .collect();
    let mut moved = 0u64;
    for a in candidates {
        let module = ed.module();
        let data = module.op(a);
        let Some(&(buf, _)) = data.results.first() else {
            continue;
        };
        if data.operands.iter().any(|u| inside(module, u.value, l)) || escapes(ed, ctx, buf, modes)
        {
            continue;
        }
        // freed in the body, directly: the uses that are not loads and stores are the frees
        let frees: Vec<OpId> = ed
            .uses()
            .uses_of(buf)
            .iter()
            .map(|s| s.op)
            .filter(|&o| module.op(o).name == dealloc)
            .collect();
        if frees.is_empty() || frees.iter().any(|&f| module.op(f).parent != body) {
            continue;
        }
        let Some(&after) = Some(&module.op(l).next).filter(|n| n.is_valid()) else {
            continue;
        };
        ed.move_before(a, l);
        for f in frees {
            ed.erase_op(f);
        }
        ed.create_op_at(
            ctx,
            Place::Before(after),
            "memref.dealloc",
            &[buf],
            &[],
            &[],
            &[],
        );
        moved += 1;
    }
    moved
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

    fn after(src: &str) -> String {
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
        let pipeline = Pipeline::parse("licm, verify-structure, verify-types", &registry)
            .expect("a known pipeline");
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

    /// Where `what` is, relative to the loop: before it, or inside.
    fn before_loop(text: &str, what: &str) -> bool {
        let loop_pos = text
            .find("scf.for")
            .or_else(|| text.find("affine.for"))
            .expect("a loop");
        text.find(what).expect("present") < loop_pos
    }

    const HEAD: &str = " %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n";

    #[test]
    fn an_op_that_does_not_depend_on_the_loop_is_done_before_it_chains_included() {
        let text = after(&format!(
            "func.func @f(%n: index, %a: i32, %b: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %x = arith.muli %a, %b : i32\n %y = arith.addi %x, %a : i32\n %z = arith.index_cast %i : index to i32\n %w = arith.addi %y, %z : i32\n }}\n func.return\n}}"
        ));
        assert!(
            before_loop(&text, "arith.muli") && before_loop(&text, "%y = arith.addi"),
            "{text}"
        );
        // what reads the counter stays
        assert!(
            !before_loop(&text, "arith.index_cast") && !before_loop(&text, "%w = arith.addi"),
            "{text}"
        );
    }

    #[test]
    fn an_op_that_may_trap_moves_only_if_the_loop_certainly_runs() {
        let body = |ub: &str| {
            format!(
                "func.func @f(%n: index, %a: i32, %b: i32) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to {ub} step %c1 {{\n %q = arith.divsi %a, %b : i32\n }}\n func.return\n}}"
            )
        };
        assert!(!before_loop(&after(&body("%n")), "arith.divsi"));
        assert!(before_loop(&after(&body("%c8")), "arith.divsi"));
    }

    #[test]
    fn a_load_of_a_local_moves_out_of_a_loop_that_calls_through_a_value() {
        let text = after(
            "func.func @f(%g: () -> (), %x: i32) -> i32 {
               %c0 = arith.constant 0 : index
               %c4 = arith.constant 4 : index
               %step = arith.constant 1 : index
               %c1 = arith.constant 1 : i64
               %p = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
               llvm.store %x, %p : i32, !llvm.ptr
               scf.for %i = %c0 to %c4 step %step {
                 %v = llvm.load %p : !llvm.ptr -> i32
                 func.call_indirect %g() : () -> ()
               }
               func.return %x : i32
             }",
        );
        assert!(before_loop(&text, "llvm.load"), "{text}");
    }

    #[test]
    fn a_load_moves_when_nothing_in_the_loop_writes_its_place() {
        let text = after(&format!(
            "func.func @f(%n: index, %m: memref<4xi32> {{borrow}}, %k: index) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to %c8 step %c1 {{\n %v = memref.load %m[%k] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        assert!(before_loop(&text, "memref.load"), "{text}");
        // a store that may alias keeps it
        let text = after(&format!(
            "func.func @f(%n: index, %m: memref<4xi32>, %o: memref<4xi32>, %k: index, %x: i32) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to %c8 step %c1 {{\n \
            %v = memref.load %m[%k] : memref<4xi32>\n memref.store %x, %o[%i] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        assert!(!before_loop(&text, "memref.load"), "{text}");
        // a store to a buffer nothing else reaches does not
        let text = after(&format!(
            "func.func @f(%n: index, %m: memref<4xi32>, %o: memref<4xi32> {{mut}}, %k: index, %x: i32) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to %c8 step %c1 {{\n \
            %v = memref.load %m[%k] : memref<4xi32>\n memref.store %x, %o[%i] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        assert!(before_loop(&text, "memref.load"), "{text}");
    }

    #[test]
    fn a_pure_call_moves_out_of_a_loop_that_does_not_write_what_it_reads() {
        let decls = "func.func private @norm(i32, i32) -> i32 attributes {pure}\nfunc.func private @get(memref<4xi32> {borrow}, index) -> i32 attributes {pure}\nfunc.func private @mystery(i32, i32) -> i32\n";
        let text = after(&format!(
            "{decls}func.func @f(%n: index, %a: i32, %b: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = func.call @mystery(%a, %b) : (i32, i32) -> i32\n }}\n func.return\n}}"
        ));
        assert!(
            before_loop(&text, "func.call @norm") && !before_loop(&text, "func.call @mystery"),
            "{text}"
        );
        // one that reads a buffer the loop writes stays; one that reads another buffer moves
        let text = after(&format!(
            "{decls}func.func @f(%n: index, %m: memref<4xi32> {{mut}}, %r: memref<4xi32> {{borrow}}, %k: index, %x: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n \
            %g = func.call @get(%m, %k) : (memref<4xi32>, index) -> i32\n %h = func.call @get(%r, %k) : (memref<4xi32>, index) -> i32\n memref.store %x, %m[%i] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        let first = text.find("func.call @get(%r").expect("present");
        assert!(first < text.find("scf.for").unwrap(), "{text}");
        assert!(
            text.find("func.call @get(%m").unwrap() > text.find("scf.for").unwrap(),
            "{text}"
        );
    }

    #[test]
    fn a_buffer_made_and_freed_in_every_turn_is_made_once() {
        let text = after(&format!(
            "func.func @f(%n: index, %len: index, %x: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %b = memref.alloc(%len) : memref<?xi32>\n \
            memref.store %x, %b[%c0] : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n }}\n func.return\n}}"
        ));
        assert!(before_loop(&text, "memref.alloc"), "{text}");
        assert_eq!(text.matches("memref.dealloc").count(), 1, "{text}");
        assert!(
            text.find("memref.dealloc").unwrap() > text.rfind("memref.store").unwrap(),
            "the free is after the loop: {text}"
        );
    }

    #[test]
    fn a_buffer_that_leaves_its_turn_or_is_sized_by_the_loop_stays() {
        // given away
        let text = after(&format!(
            "func.func private @take(memref<?xi32> {{own}})\nfunc.func @f(%n: index, %len: index) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %b = memref.alloc(%len) : memref<?xi32>\n \
            func.call @take(%b) : (memref<?xi32>) -> ()\n }}\n func.return\n}}"
        ));
        assert!(!before_loop(&text, "memref.alloc"), "{text}");
        // sized by the counter
        let text = after(&format!(
            "func.func @f(%n: index) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %b = memref.alloc(%i) : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n }}\n func.return\n}}"
        ));
        assert!(!before_loop(&text, "memref.alloc"), "{text}");
    }

    #[test]
    fn licm_hoists_and_deduplicates_invariant_dyn_call_and_slot_word_out_of_loop() {
        use crate::vm::{Value, Vm};
        let src = "\
func.func private @inc(%d: !llvm.ptr, %x: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %r = arith.addi %x, %c1 : i64
  func.return %r : i64
}
llvm.mlir.global private constant @vt(
  dense<[8, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<24xi8>
) {
  relocs = [{offset = 16 : i64, symbol = @inc, addend = 0 : i64}],
  vtable_trait = \"Counter\"
} : array<24xi8>
func.func @sum_loop(%data: !llvm.ptr, %vt: !llvm.ptr, %n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z0 = arith.constant 0 : i64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z0) -> (i64) {
    %sz = dyn.slot_word %vt, \"Counter\"[0] : index
    %szi = arith.index_cast %sz : index to i64
    %a = dyn.call %data, %vt, \"Counter\"[2](%acc) : (i64) -> i64
    %b = dyn.call %data, %vt, \"Counter\"[2](%a) : (i64) -> i64
    %next = arith.addi %b, %szi : i64
    scf.yield %next : i64
  }
  func.return %res : i64
}
func.func @main(%n: index) -> i64 {
  %z = llvm.mlir.zero : !llvm.ptr
  %vt = llvm.mlir.addressof @vt : !llvm.ptr
  %r = func.call @sum_loop(%z, %vt, %n) : (!llvm.ptr, !llvm.ptr, index) -> i64
  func.return %r : i64
}";
        let text = after(src);
        // Both `dyn.slot_word` AND the vtable slot load (`llvm.load`) are hoisted before `scf.for`,
        // deduplicated across both `dyn.call`s, and the loop body executes `func.call_indirect`!
        assert!(before_loop(&text, "dyn.slot_word"), "slot_word hoisted:\n{text}");
        assert!(before_loop(&text, "llvm.load"), "vtable fn ptr load hoisted:\n{text}");
        assert_eq!(text.matches("llvm.load").count(), 1, "deduplicated across 2 dyn.calls:\n{text}");
        assert!(!text.contains("dyn.call"), "dyn.call rewritten to call_indirect:\n{text}");
        assert_eq!(text.matches("func.call_indirect").count(), 2, "{text}");

        // Verify runtime behavior on VM: 4 iterations * (2 + 8) = 40.
        let vm = Vm::new();
        vm.add_source(&text).unwrap();
        assert_eq!(vm.call("main", &[Value::Int(4)]).unwrap(), Value::Int(40));
    }

    #[test]
    fn licm_eliminates_and_hoists_bounds_asserts_across_1d_and_2d_loops() {
        // 1. Level 1 tautology elimination: `i < n` inside `0..n` is completely erased (0 asserts left).
        let taut = after(
            "func.func @f(%n: index) {\n  affine.for %i = 0 to %n {\n    %ok = arith.cmpi ult, %i, %n : index\n    cf.assert %ok, \"index out of bounds\"\n  }\n  func.return\n}",
        );
        assert!(!taut.contains("cf.assert"), "tautological bounds assert must be erased:\n{taut}");

        // 2. Level 2 hoisting: `i < len` inside `0..n` hoists to `n <= len` before the loop!
        let hoisted = after(
            "func.func @f(%n: index, %len: index) {\n  affine.for %i = 0 to %n {\n    %ok = arith.cmpi ult, %i, %len : index\n    cf.assert %ok, \"index out of bounds\"\n  }\n  func.return\n}",
        );
        assert!(before_loop(&hoisted, "cf.assert"), "bounds assert must hoist before loop:\n{hoisted}");
        assert_eq!(hoisted.matches("cf.assert").count(), 1, "{hoisted}");
        assert!(hoisted.contains("ule"), "expected hoisted `ule` check:\n{hoisted}");

        // 3. Stencil offset `i + 1 < len` hoists before the loop!
        let stencil = after(
            "func.func @f(%n: index, %len: index) {\n  %c1 = arith.constant 1 : index\n  affine.for %i = 0 to %n {\n    %ip1 = arith.addi %i, %c1 : index\n    %ok = arith.cmpi ult, %ip1, %len : index\n    cf.assert %ok, \"stencil out of bounds\"\n  }\n  func.return\n}",
        );
        assert!(before_loop(&stencil, "cf.assert"), "stencil bounds assert must hoist before loop:\n{stencil}");
        assert_eq!(stencil.matches("cf.assert").count(), 1, "{stencil}");

        // 4. Nested 2D tensor loop: BOTH `i < rows` AND `j < cols` hoist completely out of both loops!
        let nd = after(
            "func.func @f(%h: index, %w: index, %rows: index, %cols: index) {\n  affine.for %i = 0 to %h {\n    affine.for %j = 0 to %w {\n      %ok_r = arith.cmpi ult, %i, %rows : index\n      cf.assert %ok_r, \"row oob\"\n      %ok_c = arith.cmpi ult, %j, %cols : index\n      cf.assert %ok_c, \"col oob\"\n    }\n  }\n  func.return\n}",
        );
        let first_loop = nd.find("affine.for").unwrap();
        let after_first_loop = &nd[first_loop..];
        assert!(
            !after_first_loop.contains("cf.assert"),
            "all 2D bounds asserts must hoist outside outer loop:\n{nd}"
        );
        assert_eq!(nd.matches("cf.assert").count(), 2, "{nd}");

        // 5. Prior impure call blocks Level 2 hoisting (preserves observable side effects before trap).
        let impure = after(
            "func.func private @log(index)\nfunc.func @f(%n: index, %len: index) {\n  affine.for %i = 0 to %n {\n    func.call @log(%i) : (index) -> ()\n    %ok = arith.cmpi ult, %i, %len : index\n    cf.assert %ok, \"oob\"\n  }\n  func.return\n}",
        );
        assert!(
            !before_loop(&impure, "cf.assert"),
            "must NOT hoist assert past impure call:\n{impure}"
        );

        // 6. Verify hoisted checks semantically on VM (in-bounds, empty-loop, out-of-bounds).
        use crate::vm::{Value, Vm};
        let vm = Vm::new();
        vm.add_source(&hoisted).unwrap();
        assert!(vm.call("f", &[Value::Int(4), Value::Int(4)]).is_ok());
        assert!(vm.call("f", &[Value::Int(0), Value::Int(0)]).is_ok());
        assert!(vm.call("f", &[Value::Int(5), Value::Int(4)]).is_err());

        let vm_stencil = Vm::new();
        vm_stencil.add_source(&stencil).unwrap();
        assert!(vm_stencil.call("f", &[Value::Int(3), Value::Int(4)]).is_ok());
        assert!(vm_stencil.call("f", &[Value::Int(0), Value::Int(0)]).is_ok());
        assert!(vm_stencil.call("f", &[Value::Int(4), Value::Int(4)]).is_err());
    }

    #[test]
    fn licm_hoists_dynamic_lb_strided_base_offset_and_uadd_overflow_asserts() {
        use crate::vm::{Value, Vm};

        // 1. Dynamic lower bound: `for %i = %lo to %hi { assert(%i < %len) }`
        let dyn_lb = after(
            "func.func @f(%lo: index, %hi: index, %len: index) {\n  %c1 = arith.constant 1 : index\n  scf.for %i = %lo to %hi step %c1 {\n    %ok = arith.cmpi ult, %i, %len : index\n    cf.assert %ok, \"oob\"\n  }\n  func.return\n}",
        );
        assert!(before_loop(&dyn_lb, "cf.assert"), "dynamic lb assert must hoist:\n{dyn_lb}");
        assert_eq!(dyn_lb.matches("cf.assert").count(), 1, "{dyn_lb}");
        let vm = Vm::new();
        vm.add_source(&dyn_lb).unwrap();
        assert!(vm.call("f", &[Value::Int(2), Value::Int(6), Value::Int(6)]).is_ok());
        assert!(vm.call("f", &[Value::Int(5), Value::Int(2), Value::Int(1)]).is_ok()); // empty loop
        assert!(vm.call("f", &[Value::Int(2), Value::Int(7), Value::Int(6)]).is_err());
        assert!(vm.call("f", &[Value::Int(-2), Value::Int(2), Value::Int(100)]).is_err()); // wraps past -1

        // 2. Non-unit step: `for %i = 0 to %n step 3 { assert(%i < %len) }`
        let strided = after(
            "func.func @f(%n: index, %len: index) {\n  %c0 = arith.constant 0 : index\n  %c3 = arith.constant 3 : index\n  scf.for %i = %c0 to %n step %c3 {\n    %ok = arith.cmpi ult, %i, %len : index\n    cf.assert %ok, \"oob\"\n  }\n  func.return\n}",
        );
        assert!(before_loop(&strided, "cf.assert"), "strided assert must hoist:\n{strided}");
        assert_eq!(strided.matches("cf.assert").count(), 1, "{strided}");
        let vm_s = Vm::new();
        vm_s.add_source(&strided).unwrap();
        // 0..6 step 3 visits {0, 3}: fits in len=4!
        assert!(vm_s.call("f", &[Value::Int(6), Value::Int(4)]).is_ok());
        // 0..7 step 3 visits {0, 3, 6}: traps on len=6!
        assert!(vm_s.call("f", &[Value::Int(7), Value::Int(6)]).is_err());
        assert!(vm_s.call("f", &[Value::Int(0), Value::Int(0)]).is_ok());

        // 3. Dynamic loop-invariant base offset: `for %j = 0 to %cols { assert(%base + %j < %total) }`
        let dyn_base = after(
            "func.func @f(%base: index, %cols: index, %total: index) {\n  affine.for %j = 0 to %cols {\n    %idx = arith.addi %base, %j : index\n    %ok = arith.cmpi ult, %idx, %total : index\n    cf.assert %ok, \"oob\"\n  }\n  func.return\n}",
        );
        assert!(before_loop(&dyn_base, "cf.assert"), "dynamic base offset assert must hoist:\n{dyn_base}");
        assert_eq!(dyn_base.matches("cf.assert").count(), 1, "{dyn_base}");
        let vm_b = Vm::new();
        vm_b.add_source(&dyn_base).unwrap();
        assert!(vm_b.call("f", &[Value::Int(10), Value::Int(5), Value::Int(15)]).is_ok());
        assert!(vm_b.call("f", &[Value::Int(10), Value::Int(6), Value::Int(15)]).is_err());
        assert!(vm_b.call("f", &[Value::Int(-1), Value::Int(2), Value::Int(100)]).is_err()); // base wraps
        assert!(vm_b.call("f", &[Value::Int(999), Value::Int(0), Value::Int(5)]).is_ok()); // empty loop

        // 4. Unsigned overflow assert `llvm.intr.uadd.with.overflow` on `iv + c`:
        // 4a. Constant bounds -> completely eliminated!
        let ov_const = after(
            "func.func @f() {\n  %c1 = arith.constant 1 : index\n  %t = arith.constant true\n  affine.for %i = 0 to 100 {\n    %p = llvm.intr.uadd.with.overflow %i, %c1 : index\n    %o = llvm.extractvalue %p[1] : tuple<index, i1>\n    %ok = arith.xori %o, %t : i1\n    cf.assert %ok, \"overflow\"\n  }\n  func.return\n}",
        );
        assert!(!ov_const.contains("cf.assert"), "constant-bound uadd overflow must be erased:\n{ov_const}");

        // 4b. Dynamic bounds -> hoisted before loop & semantically verified!
        let ov_dyn = after(
            "func.func @f(%n: index, %off: index) {\n  %t = arith.constant true\n  affine.for %i = 0 to %n {\n    %p = llvm.intr.uadd.with.overflow %i, %off : index\n    %o = llvm.extractvalue %p[1] : tuple<index, i1>\n    %ok = arith.xori %o, %t : i1\n    cf.assert %ok, \"overflow\"\n  }\n  func.return\n}",
        );
        assert!(before_loop(&ov_dyn, "cf.assert"), "dynamic uadd overflow must hoist:\n{ov_dyn}");
        assert_eq!(ov_dyn.matches("cf.assert").count(), 1, "{ov_dyn}");
        let vm_ov = Vm::new();
        vm_ov.add_source(&ov_dyn).unwrap();
        assert!(vm_ov.call("f", &[Value::Int(10), Value::Int(5)]).is_ok());
        assert!(vm_ov.call("f", &[Value::Int(0), Value::Int(-1)]).is_ok()); // empty loop
        assert!(vm_ov.call("f", &[Value::Int(2), Value::Int(-1)]).is_err()); // 1 + u64::MAX overflows!
    }

    #[test]
    fn licm_hoists_from_scf_while_hoists_llvm_load_and_sinks_invariant_store() {
        // 1. `scf.while`: invariant arithmetic in `before` and `after` hoists above `scf.while`.
        let while_out = after(
            "func.func @w(%n: i64, %a: i64, %b: i64) -> i64 {\n\
              %c0 = arith.constant 0 : i64\n\
              %c1 = arith.constant 1 : i64\n\
              %r = scf.while (%i = %c0) : (i64) -> (i64) {\n\
                %lim = arith.addi %n, %a : i64\n\
                %go = arith.cmpi slt, %i, %lim : i64\n\
                scf.condition(%go) %i : i64\n\
              } do {\n\
              ^bb0(%cur: i64):\n\
                %k = arith.muli %a, %b : i64\n\
                %next = arith.addi %cur, %c1 : i64\n\
                %sum = arith.addi %next, %k : i64\n\
                scf.yield %sum : i64\n\
              }\n\
              func.return %r : i64\n\
            }",
        );
        let while_pos = while_out.find("scf.while").unwrap();
        assert!(while_out[..while_pos].contains("arith.addi %n, %a"), "before-region invariant must hoist:\n{while_out}");
        assert!(while_out[..while_pos].contains("arith.muli %a, %b"), "after-region invariant must hoist:\n{while_out}");

        // 2. `llvm.load` from non-escaping local alloca hoists out of loop even with dynamic bounds;
        //    loop-invariant `memref.store` sinks after a loop that certainly runs.
        let mem_out = after(
            "func.func @load_and_sink(%out: memref<4xi64> {mut}, %x: i64) -> i64 {\n\
              %c1 = arith.constant 1 : i64\n\
              %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr\n\
              llvm.store %x, %slot : i64, !llvm.ptr\n\
              %c0 = arith.constant 0 : index\n\
              %c4 = arith.constant 4 : index\n\
              %s1 = arith.constant 1 : index\n\
              %z = arith.constant 0 : i64\n\
              %res = scf.for %i = %c0 to %c4 step %s1 iter_args(%acc = %z) -> (i64) {\n\
                %v = llvm.load %slot : !llvm.ptr -> i64\n\
                memref.store %x, %out[%c0] : memref<4xi64>\n\
                %n = arith.addi %acc, %v : i64\n\
                scf.yield %n : i64\n\
              }\n\
              func.return %res : i64\n\
            }",
        );
        let for_pos = mem_out.find("scf.for").unwrap();
        let after_for = mem_out.rfind("scf.yield").unwrap();
        assert!(mem_out[..for_pos].contains("llvm.load %slot"), "local alloca llvm.load must hoist:\n{mem_out}");
        assert!(mem_out[after_for..].contains("memref.store %x, %out"), "invariant store must sink after loop:\n{mem_out}");
    }
}
