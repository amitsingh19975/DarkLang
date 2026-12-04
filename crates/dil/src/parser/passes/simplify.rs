//! `simplify`: `target-eval` and `fold-constants` as one pass.
//!
//! Run apart each walks the whole module and reaches its own fixpoint; run together, one walk does
//! it, and a rewrite of one kind queues the ops another kind can then act on, which is what lets
//! the stages overlap. The result is the same. Both stay available by name for a pipeline that
//! wants them apart. After the patterns the e-graph (`egraph`) rewrites the integer arithmetic of each block into the cheapest equal form, and the
//! patterns run again on what it changed.

use std::sync::Arc;

use crate::parser::{
    ir::ids::OpId,
    pass::{Effect, Pass, PassCx, PassResult, ShardFactory},
};

use crate::parser::{
    passes::{const_fold::ArithFolder, egraph::{EGraphPass, FloatEGraphPass, HoistPass}, target_eval},
    rewrite::{GreedyConfig, PatternPass, PatternSet},
};

/// The patterns of [`simplify`], then the e-graph on what they leave, then the patterns again when the e-graph changed something (they fold
/// the constants it makes and drop what it left unused). The e-graph is what the patterns cannot be: it keeps every form it finds and
/// picks the cheapest, so a rewrite that only pays after another one is not lost (see `passes/egraph`).
pub struct Simplify {
    patterns: PatternPass,
    egraph: EGraphPass,
    /// The float arithmetic that says `reassoc`.
    floats: FloatEGraphPass,
    /// What every successor of a branch computes is computed above it (before the e-graph, which then sees one op).
    hoist: HoistPass,
    /// Whether the e-graph runs (`simplify-patterns` is the pass without it, to see what it costs and what it finds).
    use_egraph: bool,
}

/// Resolves `target.if` and the functions named for a target, folds constants, and rewrites the integer arithmetic of each block
/// into the cheapest form that is equal to it.
///
/// `DARK_EGRAPH=0` in the environment leaves the e-graph out (to see what it costs and what it finds in a program).
pub fn simplify() -> Simplify {
    simplify_with(std::env::var_os("DARK_EGRAPH").is_none_or(|v| v != "0"))
}

/// [`simplify`] without the e-graph.
pub fn simplify_patterns() -> Simplify {
    simplify_with(false)
}

fn simplify_with(use_egraph: bool) -> Simplify {
    let mut patterns = PatternSet::new();
    target_eval::add_patterns(&mut patterns);
    super::sroa::add_patterns(&mut patterns);
    crate::parser::dialects::aggregate::add_layout_patterns(&mut patterns);
    crate::parser::dialects::arith::algebra_patterns(&mut patterns);
    // Forward `llvm.load` from a non-escaping, single-store local `llvm.alloca` (directly or through
    // constant-offset `llvm.getelementptr` chains into `struct.make` / `array.make`). This exposes
    // closure `{ fn_ptr, env_ptr }` fields stored inside iterator adapters (`Map`, `Filter`, ...) and
    // captured closure environments directly to SROA + `direct-call-indirect` + `inline`.
    patterns
        .on("llvm.load")
        .named("forward-local-alloca-load")
        .run(|rw, op| {
            let [ptr] = rw.operands::<1>(op)?;
            let load_ty = rw.module().value(rw.results(op)[0]).ty;
            let forwarded = forward_alloca_load(rw, op, ptr, load_ty, 0)?;
            rw.replace(op, &[forwarded])
        });
    // Devirtualize `func.call_indirect` when the callee folds back to a `func.constant @sym`
    // (for example, closures & function values whose `struct.make` was forwarded by SROA).
    patterns
        .on("func.call_indirect")
        .named("direct-call-indirect")
        .run(|rw, op| {
            let callee_val = rw.m().operand(op, 0)?;
            let mut cur = callee_val;
            while let Some(cast_op) = rw.m().defined_by(cur, "builtin.unrealized_conversion_cast") {
                cur = rw.m().operand(cast_op, 0)?;
            }
            let const_op = rw.m().defined_by(cur, "func.constant")?;
            let callee_attr = rw.m().attr(const_op, "value")?.clone();
            let callee_attr = rw.ctx().intern_attr(callee_attr);
            let call_args: Vec<_> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .skip(1)
                .map(|u| u.value)
                .collect();
            let res_tys: Vec<_> = rw
                .module()
                .op(op)
                .results
                .iter()
                .map(|&(v, _)| rw.module().value(v).ty)
                .collect();
            let mut spec = crate::parser::rewrite::OpSpec::new("func.call")
                .operands(&call_args)
                .attr("callee", callee_attr);
            for ty in res_tys {
                spec = spec.result(ty);
            }
            rw.replace_with(op, spec)
        });
    Simplify {
        patterns: PatternPass::new("simplify", patterns)
            .shardable()
            .with_folder(Arc::new(ArithFolder))
            // every rewrite re-queues what it touches, so one walk reaches the fixpoint
            .with_config(GreedyConfig {
                reseed: false,
                ..GreedyConfig::default()
            }),
        egraph: EGraphPass,
        floats: FloatEGraphPass,
        hoist: HoistPass,
        use_egraph,
    }
}

impl Pass for Simplify {
    fn name(&self) -> &'static str {
        if self.use_egraph { "simplify" } else { "simplify-patterns" }
    }

    fn effect(&self) -> Effect {
        self.patterns.effect()
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        self.patterns.run(cx, target)?;
        if !self.use_egraph {
            return Ok(());
        }
        let hoisted = self.hoist.run_counting(cx, target)?;
        let replaced = self.egraph.run_counting(cx, target)? + self.floats.run_counting(cx, target)?;
        if hoisted + replaced > 0 {
            self.patterns.run(cx, target)?;
        }
        Ok(())
    }

    fn shard_factory(&mut self, module: &crate::parser::ir::module::Module) -> Option<ShardFactory> {
        let copies = self.patterns.shard_copies(module)?;
        let use_egraph = self.use_egraph;
        Some(Arc::new(move || {
            Box::new(Simplify {
                patterns: copies(),
                egraph: EGraphPass,
                floats: FloatEGraphPass,
                hoist: HoistPass,
                use_egraph,
            })
        }))
    }
}

impl Simplify {
    /// Runs on just the ops under each of `roots`, not on the module around them.
    pub fn run_on(&mut self, cx: &mut PassCx<'_>, roots: &[OpId]) -> PassResult {
        self.patterns.run_on(cx, roots)?;
        let mut replaced = 0;
        for &root in roots.iter().filter(|_| self.use_egraph) {
            replaced += self.hoist.run_counting(cx, root)?;
            replaced += self.egraph.run_counting(cx, root)?;
            replaced += self.floats.run_counting(cx, root)?;
        }
        if replaced > 0 {
            self.patterns.run_on(cx, roots)?;
        }
        Ok(())
    }
}

/// The second round of simplification: [`simplify`], but only on the functions `specialize` made
/// (the rest was optimized in the first round and has not changed since). With no generic function
/// there is nothing to do, and the module is not walked again.
pub fn simplify_instances() -> impl Pass {
    OnInstances(simplify())
}

struct OnInstances(Simplify);

impl Pass for OnInstances {
    fn name(&self) -> &'static str {
        "simplify-instances"
    }

    fn effect(&self) -> Effect {
        self.0.effect()
    }

    fn run(&mut self, cx: &mut PassCx<'_>, _target: OpId) -> PassResult {
        let roots: Vec<OpId> = {
            let module = cx.module();
            module
                .instances
                .iter()
                .copied()
                .filter(|&op| module.ops.contains(op))
                .collect()
        };
        if roots.is_empty() {
            return Ok(());
        }
        self.0.run_on(cx, &roots)?;
        // looked at: the next round of anything starts from what changed after this
        cx.edit()?.parts().0.instances.clear();
        Ok(())
    }
}

fn const_int_i128(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    v: crate::parser::ir::ids::ValueId,
) -> Option<i128> {
    let op = rw.m().defined_by(v, "arith.constant")?;
    rw.m().int_attr(op, "value")?.to_i128()
}

/// Forwards an `llvm.load` of `load_ty` from `ptr` when `ptr` is a constant-offset address into a
/// non-escaping, single-store local `llvm.alloca`.
fn forward_alloca_load(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    load_op: OpId,
    ptr: crate::parser::ir::ids::ValueId,
    load_ty: crate::parser::ir::ids::TypeId,
    depth: usize,
) -> Option<crate::parser::ir::ids::ValueId> {
    if depth >= 8 {
        return None;
    }
    let module = rw.module();
    let mut cur_ptr = ptr;
    let mut total_offset: u64 = 0;
    while let Some(gep_op) = rw.m().defined_by(cur_ptr, "llvm.getelementptr") {
        let step = gep_const_byte_offset(rw, gep_op)?;
        total_offset = total_offset.checked_add(step)?;
        cur_ptr = rw.m().operand(gep_op, 0)?;
    }
    let alloca_op = rw.m().defined_by(cur_ptr, "llvm.alloca")?;
    let count_val = rw.m().operand(alloca_op, 0)?;
    if const_int_i128(rw, count_val)? != 1 {
        return None;
    }
    let crate::parser::ir::attr::AttrValue::Type(alloc_ty, _) = rw.m().attr(alloca_op, "elem_type")? else {
        return None;
    };
    let alloc_ty = *alloc_ty;
    let (store_op, stored_val) = single_store_of_alloca(rw, cur_ptr, alloc_ty)?;
    if !op_dominates_op(module, store_op, load_op) {
        return None;
    }
    let forwarded = drill_value_at_offset(rw, stored_val, total_offset, load_ty, depth)?;
    if !value_dominates_op(module, forwarded, load_op) {
        return None;
    }
    Some(forwarded)
}

/// Computes the constant non-negative byte offset of a single-index `llvm.getelementptr`.
fn gep_const_byte_offset(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    gep_op: OpId,
) -> Option<u64> {
    let module = rw.module();
    let ctx = rw.ctx();
    let crate::parser::ir::attr::AttrValue::Type(elem_ty, _) = rw.m().attr(gep_op, "elem_type")? else {
        return None;
    };
    let elem_size = crate::parser::ir::layout::layout_of(module, ctx, *elem_ty)?.size;
    let raw_attr = rw.m().attr(gep_op, "rawConstantIndices")?;
    let (crate::parser::ir::attr::AttrValue::DenseArray { values, .. }
    | crate::parser::ir::attr::AttrValue::List(values, _)) = raw_attr
    else {
        return None;
    };
    if values.len() != 1 {
        return None;
    }
    let raw_idx = match &values[0] {
        crate::parser::ir::attr::AttrValue::Int(id, _) => module.get_int(*id)?,
        crate::parser::ir::attr::AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            crate::parser::ir::attr::AttrValue::Int(id, _) => module.get_int(*id)?,
            _ => return None,
        },
        _ => return None,
    };
    let idx: i128 = if raw_idx == i128::from(i32::MIN) {
        if module.op(gep_op).operands.len() != 2 {
            return None;
        }
        let mut idx_v = rw.m().operand(gep_op, 1)?;
        while let Some(cast_op) = rw
            .m()
            .defined_by(idx_v, "arith.index_cast")
            .or_else(|| rw.m().defined_by(idx_v, "arith.index_castui"))
        {
            idx_v = rw.m().operand(cast_op, 0)?;
        }
        const_int_i128(rw, idx_v)?
    } else {
        raw_idx
    };
    let idx = u64::try_from(idx).ok()?;
    idx.checked_mul(elem_size)
}

/// Verifies `alloca_val` never escapes and has exactly one `llvm.store` (of `alloc_ty` directly to
/// `alloca_val`), with all other transitive uses being strictly read-only (`llvm.load` / `llvm.getelementptr`).
fn single_store_of_alloca(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    alloca_val: crate::parser::ir::ids::ValueId,
    alloc_ty: crate::parser::ir::ids::TypeId,
) -> Option<(OpId, crate::parser::ir::ids::ValueId)> {
    let module = rw.module();
    let mut single_store: Option<(OpId, crate::parser::ir::ids::ValueId)> = None;
    let mut worklist = vec![(alloca_val, true)];
    let mut visited = 0usize;
    while let Some((ptr_val, is_root)) = worklist.pop() {
        visited += 1;
        if visited > 64 {
            return None;
        }
        for user in rw.user_ops(ptr_val) {
            let op_data = module.op(user);
            match module.get_string(op_data.name) {
                "llvm.load" => {
                    if op_data.operands.len() != 1 || op_data.operands[0].value != ptr_val {
                        return None;
                    }
                }
                "llvm.store" => {
                    if !is_root || op_data.operands.len() != 2 || op_data.operands[1].value != ptr_val {
                        return None;
                    }
                    // Reject storing the pointer itself as the stored value (escapes).
                    let val = op_data.operands[0].value;
                    if val == ptr_val || module.value(val).ty != alloc_ty {
                        return None;
                    }
                    if single_store.is_some() {
                        return None;
                    }
                    single_store = Some((user, val));
                }
                "llvm.getelementptr" => {
                    if op_data.operands.is_empty()
                        || op_data.operands[0].value != ptr_val
                        || op_data.operands[1..].iter().any(|u| u.value == ptr_val)
                    {
                        return None;
                    }
                    let gep_res = op_data.results.first()?.0;
                    worklist.push((gep_res, false));
                }
                _ => return None,
            }
        }
    }
    single_store
}

/// Drills through `struct.make`, `array.make`, and single-store `llvm.load` chains to extract the
/// SSA value of `load_ty` at `byte_offset`.
fn drill_value_at_offset(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    mut cur_val: crate::parser::ir::ids::ValueId,
    mut rem_offset: u64,
    load_ty: crate::parser::ir::ids::TypeId,
    depth: usize,
) -> Option<crate::parser::ir::ids::ValueId> {
    let module = rw.module();
    let ctx = rw.ctx();
    for _ in 0..16 {
        let cur_ty = module.value(cur_val).ty;
        if rem_offset == 0 && cur_ty == load_ty {
            return Some(cur_val);
        }
        if let Some(inner_load) = rw.m().defined_by(cur_val, "llvm.load") {
            let [inner_ptr] = rw.operands::<1>(inner_load)?;
            cur_val = forward_alloca_load(rw, inner_load, inner_ptr, cur_ty, depth + 1)?;
            continue;
        }
        if let Some(make_op) = rw.m().defined_by(cur_val, "struct.make") {
            let crate::parser::ir::types::Type::Struct { fields, .. } = ctx.get_type(cur_ty)? else {
                return None;
            };
            let offsets = crate::parser::ir::layout::field_offsets(module, ctx, cur_ty)?;
            if fields.len() != offsets.len() || module.op(make_op).operands.len() != fields.len() {
                return None;
            }
            // Prefer exact `(offset, type)` match first (handles zero-sized adjacent fields cleanly).
            if let Some(k) = fields
                .iter()
                .enumerate()
                .position(|(k, f)| offsets[k] == rem_offset && f.ty == load_ty)
            {
                return Some(module.op(make_op).operands[k].value);
            }
            // Otherwise drill into the containing non-empty field.
            let k = fields.iter().enumerate().position(|(k, f)| {
                let Some(fl) = crate::parser::ir::layout::layout_of(module, ctx, f.ty) else {
                    return false;
                };
                fl.size > 0 && offsets[k] <= rem_offset && rem_offset < offsets[k].saturating_add(fl.size)
            })?;
            rem_offset -= offsets[k];
            cur_val = module.op(make_op).operands[k].value;
            continue;
        }
        if let Some(arr_op) = rw.m().defined_by(cur_val, "array.make") {
            let crate::parser::ir::types::Type::Array { elem, .. } = ctx.get_type(cur_ty)? else {
                return None;
            };
            let elem_size = crate::parser::ir::layout::layout_of(module, ctx, *elem)?.size;
            if elem_size == 0 {
                return None;
            }
            let idx = usize::try_from(rem_offset / elem_size).ok()?;
            let elem_val = module.op(arr_op).operands.get(idx)?.value;
            rem_offset %= elem_size;
            cur_val = elem_val;
            continue;
        }
        return None;
    }
    None
}

/// Conservative dominance check: true when `def_op` is guaranteed to execute before `use_op`.
fn op_dominates_op(module: &crate::parser::ir::module::Module, def_op: OpId, use_op: OpId) -> bool {
    let def_block = module.op(def_op).parent;
    let def_region = module.block(def_block).parent;
    let mut cur = use_op;
    loop {
        let cur_block = module.op(cur).parent;
        if cur_block == def_block {
            for o in module.block_ops(def_block) {
                if o == def_op {
                    return true;
                }
                if o == cur {
                    return false;
                }
            }
            return false;
        }
        let cur_region = module.block(cur_block).parent;
        if cur_region == def_region {
            let entry = module.region(def_region).blocks.first().copied();
            if entry == Some(def_block) {
                let owner = module.region(def_region).parent;
                if owner != OpId::INVALID && module.get_string(module.op(owner).name) == "func.func" {
                    return true;
                }
            }
            return false;
        }
        let parent_op = module.region(cur_region).parent;
        if parent_op == OpId::INVALID {
            return false;
        }
        cur = parent_op;
    }
}

/// Conservative dominance check for an SSA value relative to `use_op`.
fn value_dominates_op(
    module: &crate::parser::ir::module::Module,
    val: crate::parser::ir::ids::ValueId,
    use_op: OpId,
) -> bool {
    match module.value(val).def {
        crate::parser::ir::value::ValueDef::OpResult { op: def_op } => op_dominates_op(module, def_op, use_op),
        crate::parser::ir::value::ValueDef::BlockArg { block: def_block, .. } => {
            let def_region = module.block(def_block).parent;
            let mut cur = use_op;
            loop {
                let cur_block = module.op(cur).parent;
                if cur_block == def_block {
                    return true;
                }
                let cur_region = module.block(cur_block).parent;
                if cur_region == def_region {
                    let entry = module.region(def_region).blocks.first().copied();
                    if entry == Some(def_block) {
                        let owner = module.region(def_region).parent;
                        if owner != OpId::INVALID && module.get_string(module.op(owner).name) == "func.func" {
                            return true;
                        }
                    }
                    return false;
                }
                let parent_op = module.region(cur_region).parent;
                if parent_op == OpId::INVALID {
                    return false;
                }
                cur = parent_op;
            }
        }
        crate::parser::ir::value::ValueDef::FuncParam { .. } => true,
        crate::parser::ir::value::ValueDef::Undefined => false,
    }
}
