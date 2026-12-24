use super::*;
use crate::parser::analysis::SymbolTableInfo;
use std::sync::atomic::Ordering::Relaxed;

/// Replaces the modes by the hints a backend can use (`noalias`, `readonly`, `writeonly`, `nocapture`;
/// see `function_hints`): the modes say what the program may do and are checked before this runs, the
/// hints say what the code can rely on. `--lower` runs it.
#[derive(Clone, Copy, Default)]
pub struct StripOwnershipPass;

impl Pass for StripOwnershipPass {
    fn name(&self) -> &'static str {
        "strip-ownership"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        use crate::parser::ir::dialect::op_id::{AggregateOp, FuncOp, MemrefOp};
        let symbols = cx.analysis::<SymbolTableInfo>(target)?;
        // most programs name no mode: nothing to look for
        let (module, ctx) = (cx.module(), cx.ctx());
        let arg_attrs_k = module.attr_key("arg_attrs");
        let res_attrs_k = module.attr_key("res_attrs");
        let ownership_keys: smallvec::SmallVec<[dark_lang_common::value_store::StringLiteralId; 12]> =
            Mode::KEYS
                .iter()
                .map(|(name, _)| module.attr_key(name))
                .chain(OWNERSHIP_META_KEYS.iter().map(|k| module.attr_key(k)))
                .collect();
        let mark_keys: smallvec::SmallVec<[dark_lang_common::value_store::StringLiteralId; 4]> =
            MARKS.iter().map(|k| module.attr_key(k)).collect();
        let list_has_ownership = |aid: crate::parser::ir::ids::AttrId| -> bool {
            let Some(AttrValue::List(items, _)) = ctx.get_attr(aid) else {
                return false;
            };
            items.iter().any(|item| {
                matches!(
                    item,
                    AttrValue::Dict(entries, _)
                        if entries.iter().any(|(k, _)| ownership_keys.contains(k))
                )
            })
        };
        use dark_lang_adt::sync_bump::ArenaVec;
        let scratch = cx.scratch();
        let mut func_ops = ArenaVec::new_in(scratch);
        let mut agg_ops = ArenaVec::new_in(scratch);
        for (id, op) in module.ops.iter() {
            if !op.attrs.is_valid() {
                continue;
            }
            if op.op_id == FuncOp::FUNC {
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs)
                    && items
                        .iter()
                        .any(|(k, v)| (*k == arg_attrs_k || *k == res_attrs_k) && list_has_ownership(*v))
                {
                    func_ops.push(id);
                }
            } else if matches!(
                op.op_id,
                AggregateOp::STRUCT_MAKE
                    | AggregateOp::STRUCT_INSERT
                    | AggregateOp::STRUCT_EXTRACT
                    | AggregateOp::STRUCT_UNPACK
                    | MemrefOp::LOAD
            ) && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs)
                && items.iter().any(|(k, _)| mark_keys.contains(k))
            {
                agg_ops.push(id);
            }
        }
        if func_ops.is_empty() && agg_ops.is_empty() {
            return Ok(());
        }
        // Compute attribute edits directly without building a full-module UseDef / PatternRewriter.
        let mut attr_edits: ArenaVec<(OpId, &'static str, Option<crate::parser::ir::ids::AttrId>)> =
            ArenaVec::new_in(scratch);
        if !func_ops.is_empty() {
            let by_symbol = callees(module);
            let shared = super::globals::shared_params(module, ctx, &symbols, module.root);
            let m = Matchers::new(module, ctx);
            for &op in func_ops.as_slice() {
                if target != module.root && !is_under(module, target, op) {
                    continue;
                }
                let mut hints = function_hints(module, ctx, &by_symbol, op);
                for (i, param) in hints.params.iter_mut().enumerate() {
                    if shared.contains(&(op, i)) {
                        param.retain(|h| *h != "noalias");
                    }
                }
                for (key, per_item) in [("arg_attrs", &hints.params), ("res_attrs", &hints.results)] {
                    let Some(list) = m.attr(op, key) else {
                        continue;
                    };
                    if let Some((new, left)) = replace_modes_with_hints(module, ctx, list, per_item) {
                        attr_edits.push((op, key, left.then(|| ctx.intern_attr(new))));
                    }
                }
            }
        }
        if !agg_ops.is_empty() {
            let m = Matchers::new(module, ctx);
            for &op in agg_ops.as_slice() {
                if target != module.root && !is_under(module, target, op) {
                    continue;
                }
                for &key in &MARKS {
                    if m.attr(op, key).is_some() {
                        attr_edits.push((op, key, None));
                    }
                }
            }
        }
        if attr_edits.is_empty() {
            return Ok(());
        }
        let ctx_shared = cx.ctx_shared();
        let mut ed = cx.edit()?;
        for &(op, key, value) in attr_edits.as_slice() {
            match value {
                Some(v) => ed.set_attr(ctx_shared, op, key, v),
                None => ed.remove_attr(ctx_shared, op, key),
            }
        }
        Ok(())
    }
}

fn is_under(module: &Module, target: OpId, mut op: OpId) -> bool {
    while op.is_valid() {
        if op == target {
            return true;
        }
        let blk = module.op(op).parent;
        if !blk.is_valid() {
            return false;
        }
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            return false;
        }
        op = module.region(reg).parent;
    }
    false
}

/// Sound backend pointer hints computed for a single `func.func` (matching the Lean 4
/// preconditions proved in `proofs/ownership/DarkOwnership/BackendHints.lean`):
///
/// * `noalias` on `{own}`/`{mut}`/`{out}` parameter `i` only when no sibling parameter `j != i` is
///   `{alias}` and no `holds`-`region` pair relates `i` and `j`.
/// * `readonly` on `{borrow}` parameter `i`.
/// * `writeonly` on `{out}` parameter `i` only when the function is an external declaration or its
///   body never reads through parameter `i` (or any handle derived from it).
/// * `nocapture` on `{borrow}`/`{mut}`/`{out}` parameter `i` only when parameter `i` is not
///   captured by any result (`from`, `holds`, or unannotated view return), by any sibling
///   parameter's `holds`, or by the function body (storing/returning/escaping the handle).
/// * On `res_attrs`, only `{own}` emits `noalias` (`readonly`/`writeonly`/`nocapture` are invalid
///   on return values).
#[derive(Clone)]
pub(in crate::parser::passes) struct FuncHints {
    pub(in crate::parser::passes) params: Vec<Vec<&'static str>>,
    pub(in crate::parser::passes) results: Vec<Vec<&'static str>>,
}

/// Ownership-only metadata keys stripped from `arg_attrs` / `res_attrs` by `strip-ownership`.
const OWNERSHIP_META_KEYS: [&str; 4] = ["region", "holds", "from", "copied"];

fn is_ownership_attr_key(key: &str) -> bool {
    Mode::KEYS.iter().any(|(name, _)| *name == key) || OWNERSHIP_META_KEYS.contains(&key)
}

fn holds_all(d: &Declared) -> impl Iterator<Item = &str> {
    d.holds
        .iter()
        .map(String::as_str)
        .chain(d.holds_paths.iter().flat_map(|(_, ns)| ns.iter().map(String::as_str)))
}

fn can_carry_pointer(module: &Module, ctx: &Context, ty: TypeId) -> bool {
    ownable(module, ctx, ty.base())
        || holds(module, ctx, ty)
        || matches!(ctx.get_type(ty.base()), Some(Type::Ptr))
}

fn dict_has_key(module: &Module, list: Option<&AttrValue>, index: usize, key: &str) -> bool {
    let Some(AttrValue::List(items, _)) = list else {
        return false;
    };
    let Some(AttrValue::Dict(entries, _)) = items.get(index) else {
        return false;
    };
    entries.iter().any(|(k, _)| module.get_string(*k) == key)
}

/// What a pass asking for the hints of many functions keeps between them: each function by its symbol, so a call's
/// callee is found without searching every op, and the hints already worked out for a callee, so a function called from
/// many places (and what it calls in turn) is analysed once. Build it once per pass ([`callees`]).
#[derive(Default)]
pub(in crate::parser::passes) struct Callees {
    by_symbol: AHashMap<dark_lang_common::value_store::IdentifierId, OpId>,
    /// Only results with no recursive call answered conservatively on the way: those depend on where the walk started.
    known: std::sync::Mutex<AHashMap<OpId, FuncHints>>,
    /// Set when a recursive call was answered conservatively since it was last cleared.
    cut: std::sync::atomic::AtomicBool,
}

pub(in crate::parser::passes) fn callees(module: &Module) -> Callees {
    let func_name = module.intern_string("func.func");
    let mut out = Callees::default();
    for (id, op) in module.ops.iter().filter(|(_, op)| op.name == func_name) {
        out.by_symbol.entry(op.sym_name).or_insert(id);
    }
    out
}

fn find_callee(module: &Module, ctx: &Context, callees: &Callees, call_op: OpId) -> Option<OpId> {
    let m = Matchers::new(module, ctx);
    let AttrValue::SymbolRef(parts, _) = m.attr(call_op, "callee")? else {
        return None;
    };
    if parts.len() != 1 {
        return None;
    }
    callees.by_symbol.get(&parts[0]).copied()
}

/// Computes the sound LLVM/MLIR hints for all parameters and results of `func`.
pub(in crate::parser::passes) fn function_hints(
    module: &Module,
    ctx: &Context,
    callees: &Callees,
    func: OpId,
) -> FuncHints {
    let mut visited = AHashSet::new();
    function_hints_inner(module, ctx, callees, func, &mut visited)
}

fn function_hints_inner(
    module: &Module,
    ctx: &Context,
    callees: &Callees,
    func: OpId,
    visited: &mut AHashSet<OpId>,
) -> FuncHints {
    let m = Matchers::new(module, ctx);
    let arg_attrs = m.attr(func, "arg_attrs");
    let res_attrs = m.attr(func, "res_attrs");

    let func_ty = match m.attr(func, "function_type") {
        Some(AttrValue::Type(ty, _)) => match ctx.get_type(ty.base()) {
            Some(Type::Func(sig)) => Some(sig),
            _ => None,
        },
        _ => None,
    };

    let n_params = func_ty.map_or_else(
        || match arg_attrs {
            Some(AttrValue::List(items, _)) => items.len(),
            _ => 0,
        },
        |sig| sig.inputs.len(),
    );
    let n_results = func_ty.map_or_else(
        || match res_attrs {
            Some(AttrValue::List(items, _)) => items.len(),
            _ => 0,
        },
        |sig| sig.outputs.len(),
    );
    let output_types = func_ty.map(|sig| sig.outputs.as_slice());

    let mut ignored = Vec::new();
    let param_decl = declared(module, ctx, arg_attrs, n_params, &mut ignored);
    let res_decl = declared(module, ctx, res_attrs, n_results, &mut ignored);
    let res_from = froms(module, ctx, res_attrs, n_results);

    let pair_declared = |i: usize, j: usize| -> bool {
        let i_holds_j = param_decl[j]
            .region
            .as_deref()
            .is_some_and(|r| holds_all(&param_decl[i]).any(|h| h == r));
        let j_holds_i = param_decl[i]
            .region
            .as_deref()
            .is_some_and(|r| holds_all(&param_decl[j]).any(|h| h == r));
        i_holds_j || j_holds_i
    };

    let may_alias_other_param = |i: usize| -> bool {
        (0..n_params)
            .any(|j| j != i && (param_decl[j].whole == Some(Mode::Alias) || pair_declared(i, j)))
    };

    let region_held_by_other_param = |i: usize| -> bool {
        param_decl[i].region.as_deref().is_some_and(|r| {
            (0..n_params).any(|j| j != i && holds_all(&param_decl[j]).any(|h| h == r))
        })
    };

    let entry_block = module
        .op(func)
        .regions
        .first()
        .and_then(|&r| module.region(r).blocks.first().copied());

    let captured_by_result = |i: usize| -> bool {
        for k in 0..n_results {
            if res_from
                .get(k)
                .and_then(|o| o.as_ref())
                .is_some_and(|v| v.contains(&i))
            {
                return true;
            }
            if param_decl[i]
                .region
                .as_deref()
                .is_some_and(|r| holds_all(&res_decl[k]).any(|h| h == r))
            {
                return true;
            }
            let has_explicit_source = res_from.get(k).and_then(|o| o.as_ref()).is_some()
                || holds_all(&res_decl[k]).next().is_some();
            if !has_explicit_source {
                let is_view_mode = matches!(
                    res_decl[k].whole,
                    Some(Mode::Borrow | Mode::Mut | Mode::Alias)
                ) || res_decl[k]
                    .paths
                    .iter()
                    .any(|(_, mode)| matches!(mode, Mode::Borrow | Mode::Mut | Mode::Alias));
                // For external declarations with no body, an unannotated pointer/memref return
                // might return any parameter; for defined functions, `analyze_param_body` checks
                // all `func.return` / escape uses directly.
                let unannotated_ptr = entry_block.is_none()
                    && res_decl[k].whole.is_none()
                    && res_decl[k].paths.is_empty()
                    && output_types
                        .and_then(|ts| ts.get(k))
                        .is_some_and(|t| can_carry_pointer(module, ctx, *t));
                if is_view_mode || unannotated_ptr {
                    return true;
                }
            }
        }
        false
    };

    // Only build the body use-map if `func` has a body and at least one parameter can emit
    // `writeonly` or `nocapture`.
    let needs_body_scan = entry_block.is_some()
        && param_decl
            .iter()
            .any(|d| matches!(d.whole, Some(Mode::Borrow | Mode::Mut | Mode::Out)));

    let users: Option<AHashMap<ValueId, Vec<OpId>>> = needs_body_scan.then(|| {
        let ops = ops_under(module, func);
        let mut map: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
        for &op in &ops {
            let d = module.op(op);
            for u in d
                .operands
                .iter()
                .chain(d.successors.iter().flat_map(|s| s.args.iter()))
            {
                let list = map.entry(u.value).or_default();
                if list.last() != Some(&op) {
                    list.push(op);
                }
            }
        }
        map
    });

    visited.insert(func);
    let mut param_hints = Vec::with_capacity(n_params);
    for i in 0..n_params {
        let Some(mode) = param_decl[i].whole else {
            // Per-field struct modes or unannotated params produce no pointer-level hints.
            param_hints.push(Vec::new());
            continue;
        };

        let (body_may_read, body_may_capture) =
            if let (Some(entry), Some(users)) = (entry_block, users.as_ref()) {
                if matches!(mode, Mode::Borrow | Mode::Mut | Mode::Out) {
                    if let Some(&arg) = module.block(entry).args.get(i) {
                        analyze_param_body(module, ctx, callees, users, arg, visited)
                    } else {
                        (false, false)
                    }
                } else {
                    (false, false)
                }
            } else {
                // External declaration (no body): rely on the declared ownership signature.
                (false, false)
            };

        let mut hints = Vec::with_capacity(3);
        if matches!(mode, Mode::Own | Mode::Mut | Mode::Out) && !may_alias_other_param(i) {
            hints.push("noalias");
        }
        if mode == Mode::Borrow {
            hints.push("readonly");
        }
        if mode == Mode::Out && !body_may_read {
            hints.push("writeonly");
        }
        if matches!(mode, Mode::Borrow | Mode::Mut | Mode::Out)
            && !region_held_by_other_param(i)
            && !captured_by_result(i)
            && !body_may_capture
        {
            hints.push("nocapture");
        }
        param_hints.push(hints);
    }
    visited.remove(&func);

    let mut result_hints = Vec::with_capacity(n_results);
    for res in &res_decl {
        if res.whole == Some(Mode::Own) {
            result_hints.push(vec!["noalias"]);
        } else {
            // `readonly`, `writeonly`, and `nocapture` are parameter-only attributes in LLVM.
            result_hints.push(Vec::new());
        }
    }

    FuncHints {
        params: param_hints,
        results: result_hints,
    }
}

/// Walks all handles derived from `arg` inside the function body and returns
/// `(may_read, may_capture)` — conservatively `true` on any unrecognized or escaping op.
fn analyze_param_body(
    module: &Module,
    ctx: &Context,
    callees: &Callees,
    users: &AHashMap<ValueId, Vec<OpId>>,
    arg: ValueId,
    visited: &mut AHashSet<OpId>,
) -> (bool, bool) {
    let mut derived: AHashSet<ValueId> = AHashSet::new();
    derived.insert(arg);
    let mut work = vec![arg];
    let mut may_read = false;
    let mut may_capture = false;

    let push_derived = |v: ValueId, derived: &mut AHashSet<ValueId>, work: &mut Vec<ValueId>| {
        if derived.insert(v) {
            work.push(v);
        }
    };

    while let Some(x) = work.pop() {
        for &op in users.get(&x).map_or(&[][..], |u| u.as_slice()) {
            let d = module.op(op);
            let name = module.get_string(d.name);

            // Propagate through block-argument edges (`cf.br`, `cf.cond_br`, etc.).
            for succ in &d.successors {
                for (b_arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                    if used.value == x {
                        push_derived(*b_arg, &mut derived, &mut work);
                    }
                }
            }

            for (pos, u) in d.operands.iter().enumerate() {
                if u.value != x {
                    continue;
                }
                match name {
                    // Pure view derivation: neither reads buffer contents nor captures.
                    "memref.subview"
                    | "memref.cast"
                    | "memref.reinterpret_cast"
                    | "memref.expand_shape"
                    | "memref.collapse_shape"
                    | "memref.transpose"
                    | "memref.view"
                    | "memref.reshape"
                    | "memref.memory_space_cast"
                    | "llvm.getelementptr"
                    | "llvm.bitcast"
                    | "llvm.addrspacecast"
                        if pos == 0 =>
                    {
                        for &(r, _) in &d.results {
                            push_derived(r, &mut derived, &mut work);
                        }
                    }
                    // Descriptor metadata only (does not read buffer memory or capture pointer).
                    "memref.dim" | "memref.rank" => {}
                    // Aggregate packing/unpacking: propagate to results; escape/store checked there.
                    "struct.make" | "struct.insert" | "struct.extract" | "struct.unpack" => {
                        for &(r, _) in &d.results {
                            push_derived(r, &mut derived, &mut work);
                        }
                    }
                    // Structured control-flow propagation.
                    "scf.yield" => {
                        let parent_block = d.parent;
                        if parent_block.is_valid() {
                            let parent_region = module.block(parent_block).parent;
                            let parent_op = module.region(parent_region).parent;
                            if parent_op.is_valid() {
                                if let Some(&(r, _)) = module.op(parent_op).results.get(pos) {
                                    push_derived(r, &mut derived, &mut work);
                                }
                                // If yielding inside `scf.for` / `scf.while`, also feed back to iter_arg.
                                let pname = module.get_string(module.op(parent_op).name);
                                if pname == "scf.for" {
                                    if let Some(&r0) = module.op(parent_op).regions.first() {
                                        if let Some(&b0) = module.region(r0).blocks.first() {
                                            if let Some(&ba) = module.block(b0).args.get(pos + 1) {
                                                push_derived(ba, &mut derived, &mut work);
                                            }
                                        }
                                    }
                                } else if pname == "scf.while" {
                                    if let Some(&r0) = module.op(parent_op).regions.first() {
                                        if let Some(&b0) = module.region(r0).blocks.first() {
                                            if let Some(&ba) = module.block(b0).args.get(pos) {
                                                push_derived(ba, &mut derived, &mut work);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "scf.condition" if pos >= 1 => {
                        let parent_block = d.parent;
                        if parent_block.is_valid() {
                            let parent_region = module.block(parent_block).parent;
                            let parent_op = module.region(parent_region).parent;
                            if parent_op.is_valid() {
                                if let Some(&(r, _)) = module.op(parent_op).results.get(pos - 1) {
                                    push_derived(r, &mut derived, &mut work);
                                }
                                if let Some(&after_r) = module.op(parent_op).regions.get(1) {
                                    if let Some(&b0) = module.region(after_r).blocks.first() {
                                        if let Some(&ba) = module.block(b0).args.get(pos - 1) {
                                            push_derived(ba, &mut derived, &mut work);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "scf.for" if pos >= 3 => {
                        let iter_idx = pos - 3;
                        if let Some(&(r, _)) = d.results.get(iter_idx) {
                            push_derived(r, &mut derived, &mut work);
                        }
                        if let Some(&r0) = d.regions.first() {
                            if let Some(&b0) = module.region(r0).blocks.first() {
                                if let Some(&ba) = module.block(b0).args.get(iter_idx + 1) {
                                    push_derived(ba, &mut derived, &mut work);
                                }
                            }
                        }
                    }
                    "scf.while" => {
                        if let Some(&r0) = d.regions.first() {
                            if let Some(&b0) = module.region(r0).blocks.first() {
                                if let Some(&ba) = module.block(b0).args.get(pos) {
                                    push_derived(ba, &mut derived, &mut work);
                                }
                            }
                        }
                    }
                    // Pure write-only memory operations on destination operand 1.
                    "memref.store" | "vector.store" | "vector.transfer_write" | "llvm.store" => {
                        if pos != 1 {
                            // Storing the pointer/handle itself into memory captures it.
                            may_read = true;
                            may_capture = true;
                        }
                    }
                    "memref.copy" => {
                        if pos == 0 {
                            may_read = true;
                        }
                    }
                    "llvm.intr.memcpy" | "llvm.intr.memmove" => {
                        if pos == 1 {
                            may_read = true;
                        } else if pos != 0 {
                            may_read = true;
                            may_capture = true;
                        }
                    }
                    "llvm.intr.memset" => {
                        if pos != 0 {
                            may_read = true;
                            may_capture = true;
                        }
                    }
                    // Pure read / RMW / free operations that do not capture the pointer.
                    "memref.load" | "vector.load" | "vector.transfer_read" | "llvm.load"
                    | "memref.generic_atomic_rmw" | "memref.dma_start" | "memref.dealloc" => {
                        may_read = true;
                    }
                    "memref.atomic_rmw" => {
                        may_read = true;
                        if pos == 0 {
                            may_capture = true;
                        }
                    }
                    // Returning a derived handle captures it.
                    "func.return" => {
                        may_read = true;
                        may_capture = true;
                    }
                    // Direct function call: inspect callee's hints (cycle-safe).
                    "func.call" => {
                        if let Some(callee) = find_callee(module, ctx, callees, op) {
                            let callee_args = Matchers::new(module, ctx).attr(callee, "arg_attrs");
                            let explicit_wo = dict_has_key(module, callee_args, pos, "writeonly");
                            let explicit_nc = dict_has_key(module, callee_args, pos, "nocapture");
                            if explicit_wo && explicit_nc {
                                // Already stripped or explicitly annotated: neither reads nor captures.
                            } else if visited.contains(&callee) {
                                // Recursive call cycle: be conservative.
                                callees.cut.store(true, Relaxed);
                                if !explicit_wo {
                                    may_read = true;
                                }
                                if !explicit_nc {
                                    may_capture = true;
                                }
                            } else {
                                let known = callees.known.lock().unwrap_or_else(|e| e.into_inner()).get(&callee).cloned();
                                let ch = known.unwrap_or_else(|| {
                                    let before = callees.cut.swap(false, Relaxed);
                                    let hints = function_hints_inner(module, ctx, callees, callee, visited);
                                    if !callees.cut.load(Relaxed) {
                                        callees.known.lock().unwrap_or_else(|e| e.into_inner()).insert(callee, hints.clone());
                                    }
                                    callees.cut.fetch_or(before, Relaxed);
                                    hints
                                });
                                let ph = ch.params.get(pos).map_or(&[][..], |v| v.as_slice());
                                if !explicit_wo && !ph.contains(&"writeonly") {
                                    may_read = true;
                                }
                                if !explicit_nc && !ph.contains(&"nocapture") {
                                    may_capture = true;
                                }
                            }
                        } else {
                            may_read = true;
                            may_capture = true;
                        }
                    }
                    // Any other op (raw pointer extraction, ptrtoint, indirect call, asm, etc.).
                    _ => {
                        may_read = true;
                        may_capture = true;
                    }
                }
            }

            if may_read && may_capture {
                return (true, true);
            }
        }
    }

    (may_read, may_capture)
}

/// Replaces ownership mode/region keys in `list` with the precomputed sound hints `per_item`,
/// returning the updated attribute list and whether any non-empty dictionary remains.
fn replace_modes_with_hints(
    module: &Module,
    ctx: &Context,
    list: &AttrValue,
    per_item: &[Vec<&'static str>],
) -> Option<(AttrValue, bool)> {
    let AttrValue::List(items, span) = list else {
        return None;
    };
    let mut changed = false;
    let mut left = false;
    let mut out = Vec::with_capacity(items.len());
    let unit = ctx.intern_attr(AttrValue::Unit(
        crate::parser::ir::loc::TokenSpanIndex::INVALID,
    ));
    for (i, item) in items.iter().enumerate() {
        match item {
            AttrValue::Dict(entries, s) => {
                let mut kept: Vec<_> = Vec::with_capacity(entries.len());
                let mut had_ownership_key = false;
                for entry in entries {
                    let key = module.get_string(entry.0);
                    if is_ownership_attr_key(key) {
                        had_ownership_key = true;
                        changed = true;
                    } else {
                        kept.push(entry.clone());
                    }
                }
                if had_ownership_key {
                    for &h in per_item.get(i).map_or(&[][..], |v| v.as_slice()) {
                        let key = module.attr_key(h);
                        if !kept.iter().any(|(k, _)| *k == key) {
                            kept.push((key, unit));
                        }
                    }
                }
                left |= !kept.is_empty();
                out.push(AttrValue::Dict(kept, *s));
            }
            other => {
                left = true;
                out.push(other.clone());
            }
        }
    }
    changed.then(|| (AttrValue::List(out, *span), left))
}

/// The attributes that say how an aggregate op holds what it is given or reads.
pub(super) const MARKS: [&str; 3] = ["own", "borrow", "mut"];
