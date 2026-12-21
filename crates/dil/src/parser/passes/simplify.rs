//! `simplify`: `target-eval` and `fold-constants` as one pass.
//!
//! Run apart each walks the whole module and reaches its own fixpoint; run together, one walk does
//! it, and a rewrite of one kind queues the ops another kind can then act on, which is what lets
//! the stages overlap. The result is the same. Both stay available by name for a pipeline that
//! wants them apart. After the patterns the e-graph (`egraph`) rewrites the integer arithmetic of each block into the cheapest equal form, and the
//! patterns run again on what it changed.

use std::sync::Arc;

use crate::parser::{
    ir::ids::{BlockId, OpId},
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
    crate::parser::dialects::vector::fold_patterns(&mut patterns);
    crate::parser::dialects::generic::algebra_patterns(&mut patterns);
    // Forward `llvm.load` from a non-escaping local `llvm.alloca` (directly or through
    // constant-offset `llvm.getelementptr` chains into `struct.make` / `array.make`), including
    // immutable fields of partially-mutated structs (e.g., `pred`, `f`, `base`, `end` in
    // `Filter`/`IterMap`/`IndexedIter1D` while only `pos` is mutated in the loop).
    patterns
        .on("llvm.load")
        .named("forward-local-alloca-load")
        .run(|rw, op| {
            if rw.m().attr(op, "volatile").is_some() {
                return None;
            }
            let [ptr] = rw.operands::<1>(op)?;
            let load_ty = rw.module().value(rw.results(op)[0]).ty;
            let forwarded = forward_alloca_load(rw, op, ptr, load_ty, 0)?;
            rw.replace(op, &[forwarded])
        });
    // Erase non-volatile `llvm.store` into a non-escaping, write-only local `llvm.alloca`
    // (such as dead `Map`/`Filter` adapter or closure environment slots left after inlining).
    patterns
        .on("llvm.store")
        .named("dead-local-alloca-store")
        .run(|rw, op| {
            if rw.m().attr(op, "volatile").is_some() {
                return None;
            }
            let [_val, ptr] = rw.operands::<2>(op)?;
            if is_write_only_local_alloca_ptr(rw, ptr) {
                rw.erase(op)
            } else {
                None
            }
        });
    // Erase an unused local `llvm.alloca` (after all its loads and stores have been eliminated).
    patterns
        .on("llvm.alloca")
        .named("dead-local-alloca")
        .run(|rw, op| {
            let res = *rw.results(op).first()?;
            if rw.m().is_unused(res) {
                rw.erase(op)
            } else {
                None
            }
        });
    // When a non-escaping aggregate `llvm.alloca` has a single whole-struct init store and every
    // remaining load/store accesses the exact same scalar field (e.g., an iterator's `pos: index`
    // after `base`, `end`, `pred`, and `f` were forwarded), shrink it to a scalar `memref.alloca()`
    // so `mem2reg` promotes the field directly into an SSA loop register.
    patterns
        .on("llvm.alloca")
        .named("shrink-single-field-alloca")
        .run(|rw, op| shrink_single_field_alloca(rw, op));
    // Canonicalizations for `memref.from_ptr` / `memref.as_ptr` / `memref.dim` (used heavily by
    // `Slice`, `Vec`, `String`, and `Allocator` after inlining):
    // 1. `memref.dim (memref.from_ptr %p, %n), 0` -> `%n`
    patterns
        .on("memref.dim")
        .named("dim-of-from-ptr")
        .run(|rw, op| {
            let [m, axis] = rw.operands::<2>(op)?;
            if rw.m().const_int(axis)? != 0 {
                return None;
            }
            let from_ptr = rw.m().defined_by(m, "memref.from_ptr")?;
            let len = rw.m().operand(from_ptr, 1)?;
            rw.replace(op, &[len])
        });
    // 2. `memref.as_ptr (memref.from_ptr %p, %n)` -> `%p`
    patterns
        .on("memref.as_ptr")
        .named("as-ptr-of-from-ptr")
        .run(|rw, op| {
            let [m] = rw.operands::<1>(op)?;
            let from_ptr = rw.m().defined_by(m, "memref.from_ptr")?;
            let ptr = rw.m().operand(from_ptr, 0)?;
            rw.replace(op, &[ptr])
        });
    // 3. `memref.from_ptr (memref.as_ptr %m), (memref.dim %m, 0)` (same memref type) -> `%m`
    patterns
        .on("memref.from_ptr")
        .named("from-ptr-of-as-ptr")
        .run(|rw, op| {
            let [ptr, len] = rw.operands::<2>(op)?;
            let as_ptr = rw.m().defined_by(ptr, "memref.as_ptr")?;
            let src = rw.m().operand(as_ptr, 0)?;
            let dim_op = rw.m().defined_by(len, "memref.dim")?;
            if rw.m().operand(dim_op, 0)? != src || rw.m().const_int(rw.m().operand(dim_op, 1)?)? != 0 {
                return None;
            }
            let res_ty = rw.module().value(rw.results(op)[0]).ty;
            if rw.module().value(src).ty != res_ty {
                return None;
            }
            rw.replace(op, &[src])
        });
    // 4. `memref.load (memref.from_ptr (memref.as_ptr %m), %n)[%i]` (same element type) -> `memref.load %m[%i]`
    patterns
        .on("memref.load")
        .named("load-of-from-ptr-as-ptr")
        .run(|rw, op| {
            let [m, idx] = rw.operands::<2>(op)?;
            let from_ptr = rw.m().defined_by(m, "memref.from_ptr")?;
            let ptr = rw.m().operand(from_ptr, 0)?;
            let as_ptr = rw.m().defined_by(ptr, "memref.as_ptr")?;
            let src = rw.m().operand(as_ptr, 0)?;
            let src_ty = rw.module().value(src).ty;
            let res_ty = rw.module().value(rw.results(op)[0]).ty;
            let Some(crate::parser::ir::types::Type::Memref { elem, dims, .. }) =
                rw.ctx().get_type(src_ty.base())
            else {
                return None;
            };
            if dims.len() != 1 || *elem != res_ty {
                return None;
            }
            rw.replace_with(
                op,
                crate::parser::rewrite::OpSpec::new("memref.load")
                    .operands(&[src, idx])
                    .result(res_ty),
            )
        });
    // 5. `llvm.ptrtoint (llvm.mlir.zero)` -> `arith.constant 0`
    patterns
        .on("llvm.ptrtoint")
        .named("ptrtoint-zero")
        .run(|rw, op| {
            let [ptr] = rw.operands::<1>(op)?;
            rw.m().defined_by(ptr, "llvm.mlir.zero")?;
            let res_ty = rw.module().value(rw.results(op)[0]).ty;
            let span = crate::parser::ir::loc::TokenSpanIndex::INVALID;
            let zero_id = rw.module().intern_int(0i64.into());
            let inner = rw.ctx().intern_attr(crate::parser::ir::attr::AttrValue::Int(zero_id, span));
            let zero_attr = rw.ctx().intern_attr(crate::parser::ir::attr::AttrValue::Typed {
                value: inner,
                ty: res_ty.base(),
                span,
            });
            rw.replace_with(
                op,
                crate::parser::rewrite::OpSpec::new("arith.constant")
                    .attr("value", zero_attr)
                    .result(res_ty),
            )
        });
    // 6. `llvm.ptrtoint (llvm.inttoptr %x)` -> `%x` (when types match)
    patterns
        .on("llvm.ptrtoint")
        .named("ptrtoint-inttoptr")
        .run(|rw, op| {
            let [ptr] = rw.operands::<1>(op)?;
            let itp = rw.m().defined_by(ptr, "llvm.inttoptr")?;
            let x = rw.m().operand(itp, 0)?;
            let res_ty = rw.module().value(rw.results(op)[0]).ty;
            if rw.module().value(x).ty != res_ty {
                return None;
            }
            rw.replace(op, &[x])
        });
    // 7. `llvm.icmp(%x, %x)` and `llvm.icmp(%nonnull, llvm.mlir.zero)` -> `arith.constant bool`
    patterns
        .on("llvm.icmp")
        .named("llvm-icmp-const")
        .run(|rw, op| {
            let [lhs, rhs] = rw.operands::<2>(op)?;
            let int_attr = match rw.m().attr(op, "predicate")? {
                crate::parser::ir::attr::AttrValue::Typed { value, .. } => rw.ctx().get_attr(*value)?,
                other => other,
            };
            let crate::parser::ir::attr::AttrValue::Int(int_id, _) = int_attr else {
                return None;
            };
            let pred = i64::try_from(rw.module().get_int(*int_id)?).ok()?;
            let result_bool = if lhs == rhs {
                // LLVM ICmpPredicate: 0=eq, 1=ne, 2=slt, 3=sle, 4=sgt, 5=sge, 6=ult, 7=ule, 8=ugt, 9=uge
                match pred {
                    0 | 3 | 5 | 7 | 9 => Some(true),
                    1 | 2 | 4 | 6 | 8 => Some(false),
                    _ => None,
                }
            } else {
                let is_zero = |v| rw.m().defined_by(v, "llvm.mlir.zero").is_some();
                let is_nonnull = |v| {
                    if rw.m().defined_by(v, "llvm.alloca").is_some() {
                        return true;
                    }
                    // A `memref` can carry a null base pointer as an `Option` niche
                    // (e.g. `Option(String)` / `Option(Vec(T))` / `Option(Slice(T))` using
                    // `memref.from_ptr (llvm.mlir.zero), 0` for `.none`). Only treat
                    // `memref.as_ptr` as non-null when its source memref comes directly
                    // from an allocation op.
                    if let Some(as_ptr) = rw.m().defined_by(v, "memref.as_ptr")
                        && let Some(src) = rw.m().operand(as_ptr, 0)
                    {
                        return rw.m().defined_by(src, "memref.alloc").is_some()
                            || rw.m().defined_by(src, "memref.alloca").is_some();
                    }
                    false
                };
                if (is_nonnull(lhs) && is_zero(rhs)) || (is_zero(lhs) && is_nonnull(rhs)) {
                    match pred {
                        0 => Some(false), // eq
                        1 => Some(true),  // ne
                        _ => None,
                    }
                } else {
                    None
                }
            }?;
            let res_ty = rw.module().value(rw.results(op)[0]).ty;
            let bool_attr = rw.ctx().intern_attr(crate::parser::ir::attr::AttrValue::Bool(
                result_bool,
                crate::parser::ir::loc::TokenSpanIndex::INVALID,
            ));
            rw.replace_with(
                op,
                crate::parser::rewrite::OpSpec::new("arith.constant")
                    .attr("value", bool_attr)
                    .result(res_ty),
            )
        });
    // Devirtualize `func.call_indirect` when the callee folds back to a `func.constant @sym`
    // (for example, closures & function values whose `struct.make` was forwarded by SROA or directly).
    patterns
        .on("func.call_indirect")
        .named("direct-call-indirect")
        .run(|rw, op| {
            let callee_val = rw.m().operand(op, 0)?;
            let mut cur = callee_val;
            for _ in 0..8 {
                if let Some(cast_op) = rw.m().defined_by(cur, "builtin.unrealized_conversion_cast") {
                    cur = rw.m().operand(cast_op, 0)?;
                    continue;
                }
                if let Some(ext_op) = rw.m().defined_by(cur, "struct.extract") {
                    let agg = rw.m().operand(ext_op, 0)?;
                    if let Some(make_op) = rw.m().defined_by(agg, "struct.make") {
                        let idx_attr = match rw.m().attr(ext_op, "index") {
                            Some(crate::parser::ir::attr::AttrValue::Typed { value, .. }) => {
                                rw.ctx().get_attr(*value)
                            }
                            other => other,
                        };
                        let idx = match idx_attr {
                            Some(crate::parser::ir::attr::AttrValue::Int(int_id, _)) => {
                                rw.module().get_int(*int_id).and_then(|v| usize::try_from(v).ok())
                            }
                            _ => None,
                        };
                        if let Some(i) = idx
                            && let Some(field_val) = rw.m().operand(make_op, i)
                        {
                            cur = field_val;
                            continue;
                        }
                    }
                }
                break;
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
    let load_size = crate::parser::ir::layout::layout_of(module, rw.ctx(), load_ty)?.size;
    let (store_op, stored_val) =
        immutable_slice_init_of_alloca(rw, cur_ptr, alloc_ty, total_offset, load_size)?;
    if !op_dominates_op(module, store_op, load_op) {
        return None;
    }
    let forwarded = drill_value_at_offset(rw, stored_val, total_offset, load_ty, depth)?;
    if !value_dominates_op(module, forwarded, load_op) {
        return None;
    }
    Some(forwarded)
}

/// True when `ptr` points into a non-escaping count-1 local `llvm.alloca` whose transitive uses
/// contain zero loads (only non-volatile stores into it and `llvm.getelementptr` address steps).
fn is_write_only_local_alloca_ptr(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    ptr: crate::parser::ir::ids::ValueId,
) -> bool {
    let module = rw.module();
    let mut cur_ptr = ptr;
    while let Some(gep_op) = rw.m().defined_by(cur_ptr, "llvm.getelementptr") {
        let Some(base) = rw.m().operand(gep_op, 0) else {
            return false;
        };
        cur_ptr = base;
    }
    let Some(alloca_op) = rw.m().defined_by(cur_ptr, "llvm.alloca") else {
        return false;
    };
    let Some(count_val) = rw.m().operand(alloca_op, 0) else {
        return false;
    };
    if const_int_i128(rw, count_val) != Some(1) {
        return false;
    }
    let mut worklist = vec![cur_ptr];
    let mut visited = 0usize;
    while let Some(ptr_val) = worklist.pop() {
        visited += 1;
        if visited > 64 {
            return false;
        }
        for user in rw.user_ops(ptr_val) {
            let op_data = module.op(user);
            match module.get_string(op_data.name) {
                "llvm.store" => {
                    if rw.m().attr(user, "volatile").is_some()
                        || op_data.operands.len() != 2
                        || op_data.operands[1].value != ptr_val
                        || op_data.operands[0].value == ptr_val
                    {
                        return false;
                    }
                }
                "llvm.getelementptr" => {
                    if op_data.operands.is_empty()
                        || op_data.operands[0].value != ptr_val
                        || op_data.operands[1..].iter().any(|u| u.value == ptr_val)
                    {
                        return false;
                    }
                    let Some(&(gep_res, _)) = op_data.results.first() else {
                        return false;
                    };
                    worklist.push(gep_res);
                }
                _ => return false,
            }
        }
    }
    true
}

/// Shrinks a non-escaping aggregate `llvm.alloca` whose only remaining loads and partial stores
/// touch one scalar `(offset, field_ty)` into a 0-D `memref.alloca() : memref<field_ty>`.
fn shrink_single_field_alloca(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    alloca_op: OpId,
) -> crate::parser::rewrite::Outcome {
    use crate::parser::ir::types::Type;

    let alloca_val = *rw.results(alloca_op).first()?;
    let count_val = rw.m().operand(alloca_op, 0)?;
    if const_int_i128(rw, count_val)? != 1 {
        return None;
    }
    let crate::parser::ir::attr::AttrValue::Type(alloc_ty, _) = rw.m().attr(alloca_op, "elem_type")? else {
        return None;
    };
    let alloc_ty = *alloc_ty;
    if !matches!(rw.ctx().get_type(alloc_ty), Some(Type::Struct { .. } | Type::Array { .. })) {
        return None;
    }

    let mut init_store: Option<(OpId, crate::parser::ir::ids::ValueId)> = None;
    let mut active_field: Option<(u64, crate::parser::ir::ids::TypeId)> = None;
    let mut field_loads: Vec<OpId> = Vec::new();
    let mut field_stores: Vec<(OpId, crate::parser::ir::ids::ValueId)> = Vec::new();
    let mut worklist = vec![(alloca_val, 0u64)];
    let mut visited = 0usize;

    while let Some((ptr_val, byte_off)) = worklist.pop() {
        visited += 1;
        if visited > 64 {
            return None;
        }
        for user in rw.user_ops(ptr_val) {
            let op_data = rw.module().op(user);
            match rw.module().get_string(op_data.name) {
                "llvm.load" => {
                    if rw.m().attr(user, "volatile").is_some()
                        || op_data.operands.len() != 1
                        || op_data.operands[0].value != ptr_val
                    {
                        return None;
                    }
                    let load_ty = rw.module().value(op_data.results.first()?.0).ty;
                    match active_field {
                        None => active_field = Some((byte_off, load_ty)),
                        Some(prev) if prev == (byte_off, load_ty) => {}
                        Some(_) => return None,
                    }
                    field_loads.push(user);
                }
                "llvm.store" => {
                    if rw.m().attr(user, "volatile").is_some()
                        || op_data.operands.len() != 2
                        || op_data.operands[1].value != ptr_val
                        || op_data.operands[0].value == ptr_val
                    {
                        return None;
                    }
                    let val = op_data.operands[0].value;
                    let val_ty = rw.module().value(val).ty;
                    if byte_off == 0 && val_ty == alloc_ty {
                        if init_store.is_some() {
                            return None;
                        }
                        init_store = Some((user, val));
                    } else {
                        match active_field {
                            None => active_field = Some((byte_off, val_ty)),
                            Some(prev) if prev == (byte_off, val_ty) => {}
                            Some(_) => return None,
                        }
                        field_stores.push((user, val));
                    }
                }
                "llvm.getelementptr" => {
                    if op_data.operands.is_empty()
                        || op_data.operands[0].value != ptr_val
                        || op_data.operands[1..].iter().any(|u| u.value == ptr_val)
                    {
                        return None;
                    }
                    let step = gep_const_byte_offset(rw, user)?;
                    let gep_res = op_data.results.first()?.0;
                    worklist.push((gep_res, byte_off.checked_add(step)?));
                }
                _ => return None,
            }
        }
    }

    let (init_store_op, init_val) = init_store?;
    let (field_off, field_ty) = active_field?;
    if field_loads.is_empty() {
        return None;
    }
    if !matches!(
        rw.ctx().get_type(field_ty),
        Some(Type::Integer(_) | Type::Index | Type::Float(_) | Type::Ptr)
    ) {
        return None;
    }
    let init_field = drill_value_at_offset(rw, init_val, field_off, field_ty, 0)?;
    if !value_dominates_op(rw.module(), init_field, init_store_op) {
        return None;
    }
    if !field_loads.iter().all(|&ld| op_dominates_op(rw.module(), init_store_op, ld)) {
        return None;
    }

    // When the field is never overwritten after `init_store_op`, forward `init_field` directly
    // to every dominated load instead of materializing a 0-D `memref.alloca` (which for
    // `!llvm.ptr` would also turn a raw pointer load into a read-only `{borrow}` memref load).
    if field_stores.is_empty() {
        for ld in field_loads {
            let _ = rw.replace(ld, &[init_field]);
        }
        rw.erase(init_store_op);
        return Some(());
    }

    // Do not turn a mutable `!llvm.ptr` slot into a 0-D `memref<!llvm.ptr>`: `verify-ownership`
    // treats an unannotated `memref.load` of an ownable `!llvm.ptr` as a read-only `{borrow}`,
    // whereas the original `llvm.load` from `llvm.alloca` permits writes through the loaded pointer.
    if matches!(rw.ctx().get_type(field_ty), Some(Type::Ptr)) {
        return None;
    }

    let memref_ty = rw.ctx().intern_type(Type::Memref {
        elem: field_ty,
        dims: smallvec::SmallVec::new(),
        attrs: crate::parser::ir::ids::AttrId::INVALID,
    });
    let slot_op = rw.create_before(
        alloca_op,
        crate::parser::rewrite::OpSpec::new("memref.alloca").result(memref_ty),
    );
    let slot = rw.results(slot_op)[0];
    rw.create_before(
        init_store_op,
        crate::parser::rewrite::OpSpec::new("memref.store").operands(&[init_field, slot]),
    );
    rw.erase(init_store_op);
    for ld in field_loads {
        let _ = rw.replace_with(
            ld,
            crate::parser::rewrite::OpSpec::new("memref.load")
                .operand(slot)
                .result(field_ty),
        );
    }
    for (st, val) in field_stores {
        rw.create_before(
            st,
            crate::parser::rewrite::OpSpec::new("memref.store").operands(&[val, slot]),
        );
        rw.erase(st);
    }
    Some(())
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

/// Verifies `alloca_val` never escapes, has a single whole-struct init `llvm.store` (of `alloc_ty`
/// directly to `alloca_val`), and every other `llvm.store` writes strictly outside
/// `[load_offset, load_offset + load_size)`.
fn immutable_slice_init_of_alloca(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    alloca_val: crate::parser::ir::ids::ValueId,
    alloc_ty: crate::parser::ir::ids::TypeId,
    load_offset: u64,
    load_size: u64,
) -> Option<(OpId, crate::parser::ir::ids::ValueId)> {
    let module = rw.module();
    let ctx = rw.ctx();
    let load_end = load_offset.checked_add(load_size)?;
    let mut single_store: Option<(OpId, crate::parser::ir::ids::ValueId)> = None;
    let mut worklist: Vec<(crate::parser::ir::ids::ValueId, Option<u64>)> = vec![(alloca_val, Some(0))];
    let mut visited = 0usize;
    while let Some((ptr_val, byte_off_opt)) = worklist.pop() {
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
                    if rw.m().attr(user, "volatile").is_some()
                        || op_data.operands.len() != 2
                        || op_data.operands[1].value != ptr_val
                    {
                        return None;
                    }
                    // Reject storing the pointer itself as the stored value (escapes).
                    let val = op_data.operands[0].value;
                    if val == ptr_val {
                        return None;
                    }
                    // A store through a dynamic (unknown) offset may alias any field.
                    let byte_off = byte_off_opt?;
                    let val_ty = module.value(val).ty;
                    if byte_off == 0 && val_ty == alloc_ty {
                        if single_store.is_some() {
                            return None;
                        }
                        single_store = Some((user, val));
                    } else {
                        let w_size = crate::parser::ir::layout::layout_of(module, ctx, val_ty)?.size;
                        let w_end = byte_off.checked_add(w_size)?;
                        let disjoint = if load_size == 0 || w_size == 0 {
                            byte_off != load_offset
                        } else {
                            w_end <= load_offset || load_end <= byte_off
                        };
                        if !disjoint {
                            return None;
                        }
                    }
                }
                "llvm.getelementptr" => {
                    if op_data.operands.is_empty()
                        || op_data.operands[0].value != ptr_val
                        || op_data.operands[1..].iter().any(|u| u.value == ptr_val)
                    {
                        return None;
                    }
                    let next_off = byte_off_opt
                        .and_then(|off| gep_const_byte_offset(rw, user).and_then(|step| off.checked_add(step)));
                    let gep_res = op_data.results.first()?.0;
                    worklist.push((gep_res, next_off));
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
        // past the outermost op: `def_op` sits in a region `use_op` is not inside of
        if cur_block == BlockId::INVALID {
            return false;
        }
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
                if cur_block == BlockId::INVALID {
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
        crate::parser::ir::value::ValueDef::FuncParam { .. } => true,
        crate::parser::ir::value::ValueDef::Undefined => false,
    }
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

    fn after_simplify(src: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(
            Pipeline::parse("simplify, verify-structure, verify-types", &registry).unwrap(),
        );
        manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("{}", capture.take()));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        text
    }

    #[test]
    fn memref_from_ptr_and_as_ptr_canonicalizations_fold_round_trips() {
        let src = "\
            func.func @dim_fold(%p: !llvm.ptr, %n: index) -> index {
              %m = memref.from_ptr %p, %n : memref<?xi64>
              %c0 = arith.constant 0 : index
              %d = memref.dim %m, %c0 : memref<?xi64>
              func.return %d : index
            }
            func.func @as_ptr_fold(%p: !llvm.ptr, %n: index) -> !llvm.ptr {
              %m = memref.from_ptr %p, %n : memref<?xi64>
              %q = memref.as_ptr %m : memref<?xi64>
              func.return %q : !llvm.ptr
            }
            func.func @from_ptr_roundtrip(%m: memref<?xi64>) -> memref<?xi64> {
              %p = memref.as_ptr %m : memref<?xi64>
              %c0 = arith.constant 0 : index
              %n = memref.dim %m, %c0 : memref<?xi64>
              %m2 = memref.from_ptr %p, %n : memref<?xi64>
              func.return %m2 : memref<?xi64>
            }
            func.func @load_forward(%m: memref<?xi64>, %n: index, %i: index) -> i64 {
              %p = memref.as_ptr %m : memref<?xi64>
              %m2 = memref.from_ptr %p, %n : memref<?xi64>
              %v = memref.load %m2[%i] : memref<?xi64>
              func.return %v : i64
            }";
        let out = after_simplify(src);
        assert!(
            !out.contains("memref.from_ptr") && !out.contains("memref.as_ptr"),
            "all from_ptr/as_ptr round-trips should fold away:\n{out}"
        );
    }

    #[test]
    fn memref_as_ptr_from_param_is_not_assumed_nonnull_for_option_niche() {
        let src = "\
            func.func @check_niche(%m: memref<?xi8>) -> i1 {
              %p = memref.as_ptr %m : memref<?xi8>
              %z = llvm.mlir.zero : !llvm.ptr
              %ne = \"llvm.icmp\"(%p, %z) {predicate = 1 : i64} : (!llvm.ptr, !llvm.ptr) -> (i1)
              func.return %ne : i1
            }";
        let out = after_simplify(src);
        assert!(
            out.contains("llvm.icmp"),
            "niche null check on memref.as_ptr must not be folded to constant true:\n{out}"
        );
    }

    #[test]
    fn a_store_in_a_nested_region_is_not_forwarded_to_a_load_outside_it() {
        let src = "\
            func.func @nested_store() -> i64 {
              %one = arith.constant 1 : i64
              %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
              scf.execute_region {
                llvm.store %one, %slot : i64, !llvm.ptr
                scf.yield
              }
              %v = llvm.load %slot : !llvm.ptr -> i64
              func.return %v : i64
            }";
        let out = after_simplify(src);
        assert!(out.contains("llvm.load"), "the load is not forwarded:\n{out}");
    }
}
