//! Comptime function cloning — specialize every comptime-required function for
//! the compile-time path the interpreter / JIT runs.
//!
//! There is no separate `vm.func` container op: the comptime function is just a
//! `#const func.def` whose *body* ops are the `vm` dialect. So this clones at the
//! `func.def` level and (later) a dialect pass lowers the body ops to `vm.*`.
//!
//! [`mark_comptime_functions`] says *which* top-level functions are needed at
//! compile time; this generates them. A marked `func.def @f` that coexists at
//! runtime gets a sibling clone `#const func.def @f$comptime`; original and clone
//! coexist (original = binary path, DCE'd if no runtime caller; clone = comptime
//! path). The body is copied verbatim — vm-dialect lowering is a separate pass.
//!
//! Calls *between* comptime functions are rewritten to target the clones, so the
//! comptime call graph is self-contained: `@f$comptime` calls `@g$comptime`, never
//! the runtime `@g`.
//!
//! This pass only **clones** — the body is copied verbatim (still `arith.*` /
//! `ctrl.*`). Lowering each op to the `vm` dialect is a separate concern: a
//! dialect-driven `vm`-lowering rewrite pass runs over the clones afterwards. The
//! split keeps cloning dialect-agnostic and the lowering reusable.
//!
//! The clone is a deep copy: fresh regions / blocks / values, with every SSA
//! reference remapped old→new. Two passes per region — allocate all values
//! (params, block args, op results) first, then build ops — so intra-region
//! forward references resolve.

use ahash::AHashMap;

use super::callgraph::{collect_global_refs, function_ops, top_level_functions};
use super::comptime_mark::{comptime_executed_ops, mark_comptime_functions};
use crate::old_parser::ir::{
    block::{Block, Op, OpDetail, Region},
    context::Context,
    func::{FuncFlags, FuncInfo},
    ids::{BlockId, OpId, RegionId, ValueId},
    loc::TokenSpanIndex,
    module::IrModule,
    operand::IrOperand,
    value::{IrValue, ValueDef},
};

use ahash::AHashSet;

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;

/// Per-function clone state: the old→new remaps shared across the whole function
/// body (params + every nested region).
struct Cloner<'a> {
    module: &'a mut IrModule,
    /// Symbol rename: a comptime function's original name → its `$comptime` clone
    /// name. Drives call-target rewriting so the comptime call graph is closed.
    renames: &'a AHashMap<IdentifierId, IdentifierId>,
    value_map: AHashMap<ValueId, ValueId>,
    block_map: AHashMap<BlockId, BlockId>,
}

impl<'a> Cloner<'a> {
    /// Remap one SSA value (must already be allocated in `value_map`).
    fn map_val(&self, v: ValueId) -> ValueId {
        self.value_map.get(&v).copied().unwrap_or(v)
    }

    /// Rename a symbol if it names a comptime function; else leave it.
    fn map_sym(&self, name: IdentifierId) -> IdentifierId {
        self.renames.get(&name).copied().unwrap_or(name)
    }

    /// Clone an operand, remapping SSA values + comptime symbol references.
    fn clone_operand(&self, operand: &IrOperand) -> IrOperand {
        match operand {
            IrOperand::Ssa(v) => IrOperand::Ssa(self.map_val(*v)),
            IrOperand::Global(name) => IrOperand::Global(self.map_sym(*name)),
            IrOperand::BlockRef {
                label,
                args,
                arg_spans,
            } => IrOperand::BlockRef {
                label: *label,
                args: args.iter().map(|a| self.clone_operand(a)).collect(),
                arg_spans: arg_spans.clone(),
            },
            IrOperand::MemAddr {
                base,
                imm_offset,
                reg_offset,
                reg_shift,
                ssa_offset,
                pre_index,
            } => IrOperand::MemAddr {
                base: *base,
                imm_offset: *imm_offset,
                reg_offset: *reg_offset,
                reg_shift: *reg_shift,
                ssa_offset: ssa_offset.map(|v| self.map_val(v)),
                pre_index: *pre_index,
            },
            // Literals / phys regs / dialect blobs carry no SSA or symbol — copy.
            other => other.clone(),
        }
    }

    /// Clone a region, returning the new region id. Two passes: allocate all
    /// blocks + their args + every op result (seeding `value_map`/`block_map`),
    /// then build the ops. `parent` is filled by the caller (the owning op).
    fn clone_region(&mut self, old_rid: RegionId) -> RegionId {
        let (kind, ret, old_blocks, old_params) = {
            let r = self.module.region(old_rid);
            (r.kind, r.ret.clone(), r.blocks.clone(), r.params.clone())
        };

        // Region params (closure params) — allocate + map.
        let mut new_params = Vec::with_capacity(old_params.len());
        for p in &old_params {
            let nv = self.alloc_value_like(p.value, ValueDef::FuncParam { index: 0 });
            self.value_map.insert(p.value, nv);
            let mut np = p.clone();
            np.value = nv;
            new_params.push(np);
        }

        let new_rid = self.module.add_region(Region {
            blocks: Vec::new(),
            kind,
            parent: OpId::INVALID,
            params: new_params,
            ret,
        });

        // Pass A: allocate blocks, block args, and op results.
        let mut new_blocks = Vec::with_capacity(old_blocks.len());
        for &ob in &old_blocks {
            let (label, label_token, attrs, old_args) = {
                let b = self.module.block(ob);
                (b.label, b.label_token, b.attrs, b.args.clone())
            };
            let nb = self.module.add_block(Block {
                label,
                label_token,
                args: Vec::new(),
                first: OpId::INVALID,
                last: OpId::INVALID,
                preds: Vec::new(),
                attrs,
                parent: new_rid,
            });
            self.block_map.insert(ob, nb);

            for (i, &a) in old_args.iter().enumerate() {
                let nv = self.alloc_value_like(
                    a,
                    ValueDef::BlockArg {
                        block: nb,
                        index: i as u32,
                    },
                );
                self.value_map.insert(a, nv);
                self.module.block_mut(nb).args.push(nv);
            }

            let ops: Vec<OpId> = self.module.block_ops(ob).collect();
            for oop in ops {
                let results: Vec<ValueId> = self.module.op(oop).results.clone();
                for &r in &results {
                    // def.op patched in Pass B once the new op id exists.
                    let nv = self.alloc_value_like(
                        r,
                        ValueDef::OpResult {
                            op: OpId::INVALID,
                            index: 0,
                        },
                    );
                    self.value_map.insert(r, nv);
                }
            }
            new_blocks.push(nb);
        }
        self.module.region_mut(new_rid).blocks = new_blocks;

        // Pass B: build ops.
        for &ob in &old_blocks {
            let nb = self.block_map[&ob];
            let ops: Vec<OpId> = self.module.block_ops(ob).collect();
            for oop in ops {
                let nop = self.clone_op(oop);
                self.module.append_op(nb, nop);
            }
        }

        new_rid
    }

    /// Allocate a new value mirroring `old`'s type/name/const-ness, with `def`.
    fn alloc_value_like(&mut self, old: ValueId, def: ValueDef) -> ValueId {
        let (ty, name, is_const, name_token) = {
            let v = self.module.value(old);
            (v.ty, v.name, v.is_const, v.name_token)
        };
        self.module.add_value(IrValue {
            ty,
            def,
            name,
            is_const,
            name_token,
        })
    }

    /// Clone one op: remap operands/results, recurse into regions, and lower to
    /// `vm.*` where a mapping exists.
    fn clone_op(&mut self, old_op: OpId) -> OpId {
        let (
            op_name,
            dialect,
            operands,
            operand_spans,
            results,
            old_regions,
            attrs,
            type_sig,
            loc,
            src_token,
            op_name_token,
            is_const,
            flags,
        ) = {
            let o = self.module.op(old_op);
            (
                o.op_name,
                o.dialect,
                o.operands.clone(),
                o.operand_spans.clone(),
                o.results.clone(),
                o.regions.clone(),
                o.attrs,
                o.type_sig.clone(),
                o.loc.clone(),
                o.src_token,
                o.op_name_token,
                o.is_const,
                o.flags,
            )
        };

        let new_results: Vec<ValueId> = results.iter().map(|&r| self.map_val(r)).collect();
        let new_operands: Vec<IrOperand> = operands.iter().map(|o| self.clone_operand(o)).collect();

        let mut new_op = Op::new(op_name);
        new_op.dialect = dialect;
        new_op.operands = new_operands;
        new_op.operand_spans = operand_spans;
        new_op.results = new_results.clone();
        new_op.attrs = attrs;
        new_op.type_sig = type_sig;
        new_op.loc = loc;
        new_op.src_token = src_token;
        new_op.op_name_token = op_name_token;
        new_op.is_const = is_const;
        new_op.flags = flags;
        // Body copied verbatim — op-name/dialect/detail unchanged. Lowering to the
        // `vm` dialect is a separate rewrite pass over the clones.
        new_op.detail = self.module.op(old_op).detail;

        let new_op_id = self.module.add_op(new_op);

        // Patch each result's defining-op back-reference.
        for (i, &nr) in new_results.iter().enumerate() {
            self.module.value_mut(nr).def = ValueDef::OpResult {
                op: new_op_id,
                index: i as u32,
            };
        }

        // Recurse into nested regions, parenting them at the new op.
        let mut new_regions = Vec::with_capacity(old_regions.len());
        for r in old_regions {
            let nr = self.clone_region(r);
            self.module.region_mut(nr).parent = new_op_id;
            new_regions.push(nr);
        }
        self.module.op_mut(new_op_id).regions = new_regions;

        new_op_id
    }
}

/// Clone one comptime function `func_op` into its `$comptime` sibling, returning
/// the new func.def op id.
fn clone_function(
    module: &mut IrModule,
    func_op: OpId,
    renames: &AHashMap<IdentifierId, IdentifierId>,
) -> OpId {
    // Snapshot the source FuncInfo (immutable read, cloned out).
    let (
        old_params,
        type_params,
        ret_ty,
        ret_type_tokens,
        fflags,
        visibility,
        fattrs,
        src_token,
        name_token,
        old_body,
    ) = {
        let fi = module.op_func(func_op).expect("marked op is a function");
        (
            fi.params.clone(),
            fi.type_params.clone(),
            fi.ret_ty.clone(),
            fi.ret_type_tokens.clone(),
            fi.flags,
            fi.visibility,
            fi.attrs,
            fi.src_token,
            fi.name_token,
            fi.body,
        )
    };
    let old_sym = module.op(func_op).sym_name;
    let new_sym = renames
        .get(&old_sym)
        .copied()
        .expect("rename for marked fn");
    let (op_name, op_dialect, op_flags) = {
        let o = module.op(func_op);
        (o.op_name, o.dialect, o.flags)
    };

    let mut cloner = Cloner {
        module,
        renames,
        value_map: AHashMap::new(),
        block_map: AHashMap::new(),
    };

    // Params: allocate new FuncParam values, seed the value map, then clone body.
    let mut new_params = Vec::with_capacity(old_params.len());
    for (i, p) in old_params.iter().enumerate() {
        let nv = cloner.alloc_value_like(p.value, ValueDef::FuncParam { index: i as u32 });
        cloner.value_map.insert(p.value, nv);
        let mut np = p.clone();
        np.value = nv;
        new_params.push(np);
    }

    let new_body = if old_body.is_valid() {
        cloner.clone_region(old_body)
    } else {
        RegionId::INVALID
    };

    // Build the clone's FuncInfo + op. The clone is the comptime path, so it is
    // always `#const` (comptime-only) regardless of the original's flag.
    let fid = module.add_func(FuncInfo {
        name: new_sym,
        type_params,
        params: new_params,
        ret_ty,
        ret_type_tokens,
        flags: fflags | FuncFlags::CONST_EVAL,
        visibility,
        attrs: fattrs,
        src_token,
        name_token,
        body: new_body,
        op: OpId::INVALID,
        vm: None,
    });

    let mut op = Op::new(op_name);
    op.dialect = op_dialect;
    op.flags = op_flags;
    op.sym_name = new_sym;
    op.detail = OpDetail::Func(fid);
    op.src_token = src_token;
    // The body region is owned via both FuncInfo.body and Op.regions (the latter
    // is what generic subtree walks — verify, DCE, dumper — traverse).
    if new_body.is_valid() {
        op.regions.push(new_body);
    }
    let new_op = module.add_op(op);

    module.func_mut(fid).op = new_op;
    if new_body.is_valid() {
        module.region_mut(new_body).parent = new_op;
    }

    let block = module.module_block();
    module.append_op(block, new_op);

    new_op
}

/// Is `op` a `#const func.def` (whole-function comptime)?
fn is_const_eval(module: &IrModule, op: OpId) -> bool {
    module
        .op_func(op)
        .is_some_and(|fi| fi.flags.contains(FuncFlags::CONST_EVAL))
}

/// Of the comptime-`marked` functions, which also have a **runtime** use — i.e.
/// are reachable in the call graph along non-comptime edges. Only these need a
/// clone (runtime original + comptime clone coexist); the rest are comptime-only
/// and get lowered in place.
///
/// Runtime reachability: seed with every non-marked top-level function (those run
/// only at runtime), then follow each op's symbol references — **except** ops the
/// compiler executes at compile time ([`comptime_executed_ops`]: `#const` calls +
/// producer slices), whose edges are comptime, not runtime.
fn runtime_used(module: &IrModule, ctx: &Context, marked: &AHashSet<OpId>) -> AHashSet<OpId> {
    let funcs: AHashMap<IdentifierId, OpId> = top_level_functions(module)
        .into_iter()
        .map(|(op, name)| (name, op))
        .collect();
    let comptime_ops = comptime_executed_ops(module, ctx);

    let mut runtime: AHashSet<OpId> = AHashSet::new();
    let mut work: Vec<OpId> = Vec::new();
    // Non-marked top-level functions are pure runtime — the seeds.
    for (op, _) in top_level_functions(module) {
        if !marked.contains(&op) && runtime.insert(op) {
            work.push(op);
        }
    }

    while let Some(f) = work.pop() {
        for op in function_ops(module, f) {
            // A comptime-executed op's call/ref edges are comptime, not runtime.
            if comptime_ops.contains(&op) {
                continue;
            }
            let mut refs = AHashSet::new();
            for operand in &module.op(op).operands {
                collect_global_refs(operand, &mut refs);
            }
            for name in refs {
                if let Some(&g) = funcs.get(&name) {
                    if runtime.insert(g) {
                        work.push(g);
                    }
                }
            }
        }
    }

    marked
        .iter()
        .copied()
        .filter(|m| runtime.contains(m))
        .collect()
}

/// Rewrite comptime symbol references (`@g → @g$comptime`) inside one operand,
/// in place. Recurses into block-ref args.
fn rewrite_global_in_place(
    operand: &mut IrOperand,
    renames: &AHashMap<IdentifierId, IdentifierId>,
) {
    match operand {
        IrOperand::Global(name) => {
            if let Some(&new) = renames.get(name) {
                *name = new;
            }
        }
        IrOperand::BlockRef { args, .. } => {
            for a in args {
                rewrite_global_in_place(a, renames);
            }
        }
        _ => {}
    }
}

/// Point every comptime call target inside `func_op`'s body at the `$comptime`
/// clone — used for `#const` functions, which are lowered in place rather than
/// cloned, but must still call the comptime versions of their callees.
fn rewrite_comptime_calls(
    module: &mut IrModule,
    func_op: OpId,
    renames: &AHashMap<IdentifierId, IdentifierId>,
) {
    for op in function_ops(module, func_op) {
        let n = module.op(op).operands.len();
        for i in 0..n {
            rewrite_global_in_place(&mut module.op_mut(op).operands[i], renames);
        }
    }
}

/// Specialize every comptime-required function for the compile-time path.
///
/// A function gets a `@<name>$comptime` **clone** only if it genuinely coexists —
/// reachable at **both** comptime and runtime ([`runtime_used`]). The clone is the
/// comptime path; the original stays the runtime path (DCE drops it if unused).
///
/// A comptime-**only** function — a `#const func.def`, or any function reached
/// solely through comptime edges (a `#const`'s callee, a producer feeding a
/// `#const`/`!type` param) — has no runtime version, so it is lowered **in place**
/// (kept under its own name), never cloned. This is the cloning-reduction: we
/// don't manufacture a guaranteed-dead runtime original.
///
/// Either way, calls between comptime functions are pointed at the comptime
/// targets: a clone's body is remapped during cloning; an in-place function's body
/// is remapped in place here. Returns the `(original, clone)` pairs for the cloned
/// functions, in deterministic order.
pub fn clone_comptime_functions(module: &mut IrModule, ctx: &Context) -> Vec<(OpId, OpId)> {
    let marked = mark_comptime_functions(module, ctx);
    if marked.is_empty() {
        return Vec::new();
    }
    let runtime = runtime_used(module, ctx, &marked);

    // Deterministic order (stable clones, stable dumps/tests).
    let order: Vec<OpId> = top_level_functions(module)
        .iter()
        .filter(|(op, _)| marked.contains(op))
        .map(|(op, _)| *op)
        .collect();

    // Clone only the coexisting (runtime-used, non-`#const`) functions; everything
    // else is comptime-only → lowered in place. `#const` is forced in-place even
    // if reachability were imprecise (it can have no valid runtime original).
    let cloned: Vec<OpId> = order
        .iter()
        .copied()
        .filter(|&op| runtime.contains(&op) && !is_const_eval(module, op))
        .collect();
    let in_place: Vec<OpId> = order
        .iter()
        .copied()
        .filter(|&op| !cloned.contains(&op))
        .collect();

    // Rename map covers only the CLONED functions — in-place fns keep their name.
    // Calls to a cloned fn (from a clone or an in-place fn) rewrite to the
    // `$comptime` clone; calls to an in-place fn stay (it IS the comptime version).
    let mut renames: AHashMap<IdentifierId, IdentifierId> = AHashMap::new();
    for &op in &cloned {
        let old = module.op(op).sym_name;
        if !old.is_valid() {
            continue;
        }
        let s = module.get_ident(old).to_string();
        let new = module.intern_ident(&format!("{s}$comptime"));
        renames.insert(old, new);
    }

    let mut pairs = Vec::with_capacity(cloned.len());
    for func_op in cloned {
        let clone = clone_function(module, func_op, &renames);
        pairs.push((func_op, clone));
    }
    // `#const` fns: rewrite their call targets to the clones, in place.
    for func_op in in_place {
        rewrite_comptime_calls(module, func_op, &renames);
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;
    use dark_lang_common::index::Index;

    fn func_named<'m>(module: &'m IrModule, name: &str) -> Option<OpId> {
        top_level_functions(module)
            .into_iter()
            .find(|(_, n)| module.get_ident(*n) == name)
            .map(|(op, _)| op)
    }

    fn op_names_in(module: &IrModule, func_op: OpId) -> Vec<String> {
        super::super::callgraph::function_ops(module, func_op)
            .into_iter()
            .map(|o| module.get_string(module.op(o).op_name).to_string())
            .collect()
    }

    #[test]
    fn const_fn_lowered_in_place_not_cloned() {
        // A `#const` fn is comptime-only → lowered in place, NOT cloned. No
        // `$comptime` sibling, no runtime/comptime split.
        let mut r = compile(
            r#"
            #const func.def @c(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %s = arith.addi %a, %b : !i32;
                    ctrl.ret %s : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let pairs = clone_comptime_functions(&mut r.module, &ctx);
        assert!(pairs.is_empty(), "#const fn must not be cloned");
        assert!(func_named(&r.module, "c").is_some(), "@c kept in place");
        assert!(func_named(&r.module, "c$comptime").is_none(), "no clone");
    }

    #[test]
    fn comptime_only_callee_lowered_in_place() {
        // @root is #const; @helper is reached ONLY through it (comptime-only, no
        // runtime caller) → lowered in place, NOT cloned. @root's call stays @helper.
        let mut r = compile(
            r#"
            #const func.def @root() -> !i32 {
                ^entry:
                    %v = func.call @helper() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @helper() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let pairs = clone_comptime_functions(&mut r.module, &ctx);
        assert!(pairs.is_empty(), "comptime-only fns must not be cloned");
        assert!(func_named(&r.module, "helper$comptime").is_none());
        assert!(func_named(&r.module, "root$comptime").is_none());
    }

    #[test]
    fn coexisting_callee_is_cloned() {
        // @shared is called at comptime (by #const @ct) AND at runtime (by @rt) →
        // genuine coexistence → cloned. @ct's call rewrites to @shared$comptime;
        // @rt's call keeps @shared (runtime original).
        let mut r = compile(
            r#"
            #const func.def @ct() -> !i32 {
                ^entry:
                    %v = func.call @shared() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @shared() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            func.def @rt() -> !i32 {
                ^entry:
                    %v = func.call @shared() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let pairs = clone_comptime_functions(&mut r.module, &ctx);
        assert_eq!(pairs.len(), 1, "only @shared cloned");

        let ct = func_named(&r.module, "ct").expect("@ct kept in place");
        let rt = func_named(&r.module, "rt").expect("@rt kept");
        assert!(func_named(&r.module, "shared$comptime").is_some());
        assert!(func_named(&r.module, "ct$comptime").is_none());

        let refs_in = |func| {
            let mut refs = ahash::AHashSet::new();
            for op in super::super::callgraph::function_ops(&r.module, func) {
                for operand in &r.module.op(op).operands {
                    super::super::callgraph::collect_global_refs(operand, &mut refs);
                }
            }
            refs
        };
        let shared_c = r.module.intern_ident("shared$comptime");
        let shared = r.module.intern_ident("shared");
        // @ct (comptime) → @shared$comptime; @rt (runtime) → @shared.
        assert!(
            refs_in(ct).contains(&shared_c),
            "@ct should call @shared$comptime"
        );
        assert!(
            refs_in(rt).contains(&shared),
            "@rt should still call @shared"
        );
    }

    #[test]
    fn nothing_marked_clones_nothing() {
        let mut r = compile(
            r#"
            func.def @a() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let pairs = clone_comptime_functions(&mut r.module, &ctx);
        assert!(pairs.is_empty());
        assert!(func_named(&r.module, "a$comptime").is_none());
    }
}
