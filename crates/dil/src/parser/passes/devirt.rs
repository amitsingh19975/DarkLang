//! Devirtualization (`devirtualize`, `devirtualize-local`) and vtable compaction (`compact-vtables`).
//!
//! Works on the `dyn` dialect (`dyn.call`, `dyn.slot_word`) and `private`/`internal` constant
//! `llvm.mlir.global` vtables tagged with `vtable_trait = "<trait>"`:
//!
//! 1. **Local SSA devirtualization**: traces `%vt` through `llvm.mlir.addressof`, `struct.make` /
//!    `struct.extract` / `struct.insert`, `llvm.extractvalue` / `llvm.insertvalue`, `arith.select`,
//!    `builtin.unrealized_conversion_cast`, local single-value `alloca`s, and CFG block arguments.
//! 2. **Whole-program single-implementor devirtualization (RTA)**: for closed-world traits with
//!    exactly one reachable vtable global in the module, devirtualizes every `dyn.call` and
//!    `dyn.slot_word` of that trait across the whole module.
//! 3. **VTable compaction (`compact-vtables`)**: for closed-world traits with surviving vtables,
//!    collects the exact set of accessed slots (`size`, `align`, field offsets, methods), compacts
//!    them densely to `0..K`, rewrites every vtable's bytes + `relocs` and every `dyn.*` op's
//!    `slot`, dropping unused relocations so `symbol-dce` eliminates dead thunks and concrete methods.

use std::collections::BTreeSet;

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};
use smallvec::SmallVec;

use crate::parser::{
    dialects::{
        dyn_::{slot_of, trait_of},
        llvm::memory::global_data,
    },
    ir::{
        attr::{AttrValue, DenseData, ElemKind},
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Region, RegionKind},
        types::{Bindings, Dim, Type},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult, Place},
    passes::specialize::copy_detached,
};

/// `devirtualize`: local SSA + whole-program single-implementor RTA devirtualization.
/// Use `DevirtualizePass::local_only()` (`devirtualize-local`) for open-world library builds.
#[derive(Clone, Copy)]
pub struct DevirtualizePass {
    pub closed_world: bool,
}

impl Default for DevirtualizePass {
    fn default() -> Self {
        Self { closed_world: true }
    }
}

impl DevirtualizePass {
    pub fn local_only() -> Self {
        Self {
            closed_world: false,
        }
    }
}

impl Pass for DevirtualizePass {
    fn name(&self) -> &'static str {
        if self.closed_world {
            "devirtualize"
        } else {
            "devirtualize-local"
        }
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (rewrites_call, rewrites_word) = {
            let module = cx.module();
            if target != module.root {
                return Ok(());
            }
            plan_devirtualization(module, ctx, self.closed_world)
        };
        if rewrites_call.is_empty() && rewrites_word.is_empty() {
            return Ok(());
        }
        let mut devirt_calls = 0u64;
        let mut folded_words = 0u64;
        let mut ed = cx.edit()?;

        for (op, rewrite) in rewrites_word {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let Some(&(res_val, _)) = ed.module().op(op).results.first() else {
                continue;
            };
            let res_ty = ed.module().value(res_val).ty;
            let loc = ed.module().op(op).loc;
            ed.set_loc(loc);
            let replacement = match rewrite {
                SlotWordRewrite::Int(value) => {
                    let int_id = ed.module().intern_int(i128::from(value));
                    let val_attr = ctx.intern_attr(AttrValue::Typed {
                        value: ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID)),
                        ty: res_ty,
                        span: TokenSpanIndex::INVALID,
                    });
                    ed.create_op_before(
                        ctx,
                        op,
                        "arith.constant",
                        &[],
                        &[res_ty],
                        &[("value", val_attr)],
                    )
                }
                SlotWordRewrite::Symbol(sym) => {
                    let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
                        smallvec::smallvec![sym],
                        TokenSpanIndex::INVALID,
                    ));
                    ed.create_op_before(
                        ctx,
                        op,
                        "llvm.mlir.addressof",
                        &[],
                        &[res_ty],
                        &[("global_name", sym_attr)],
                    )
                }
            };
            let new_val = ed.module().op(replacement).results[0].0;
            ed.replace_all_uses(res_val, new_val);
            ed.erase_op(op);
            folded_words += 1;
        }

        for (op, callee_sym) in rewrites_call {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let data = ed.module().op(op);
            if data.operands.len() < 2 {
                continue;
            }
            let loc = data.loc;
            let mut args: SmallVec<[ValueId; 8]> = SmallVec::with_capacity(data.operands.len() - 1);
            args.push(data.operands[0].value);
            for u in &data.operands[2..] {
                args.push(u.value);
            }
            let old_results: SmallVec<[ValueId; 2]> = data.results.iter().map(|&(v, _)| v).collect();
            let res_tys: SmallVec<[TypeId; 2]> = old_results
                .iter()
                .map(|&v| ed.module().value(v).ty)
                .collect();
            let callee_attr = ctx.intern_attr(AttrValue::SymbolRef(
                smallvec::smallvec![callee_sym],
                TokenSpanIndex::INVALID,
            ));
            ed.set_loc(loc);
            let call = ed.create_op_before(
                ctx,
                op,
                "func.call",
                &args,
                &res_tys,
                &[("callee", callee_attr)],
            );
            let new_results: SmallVec<[ValueId; 2]> =
                ed.module().op(call).results.iter().map(|&(v, _)| v).collect();
            for (&old_v, &new_v) in old_results.iter().zip(new_results.iter()) {
                ed.replace_all_uses(old_v, new_v);
            }
            ed.erase_op(op);
            devirt_calls += 1;
        }

        cx.stat("devirtualized_calls", devirt_calls);
        cx.stat("folded_slot_words", folded_words);
        Ok(())
    }
}

/// `compact-vtables`: shrinks closed-world trait vtables to only the slots actually accessed
/// by surviving `dyn.call` / `dyn.slot_word` ops, dropping unused method relocations, field
/// offsets, and `size`/`align` header words.
#[derive(Clone, Copy, Default)]
pub struct CompactVTablesPass;

impl Pass for CompactVTablesPass {
    fn name(&self) -> &'static str {
        "compact-vtables"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let plan = {
            let module = cx.module();
            if target != module.root {
                return Ok(());
            }
            plan_compaction(module, ctx)
        };
        if plan.vtables.is_empty() && plan.slot_updates.is_empty() {
            return Ok(());
        }
        let mut compacted_vtables = 0u64;
        let pruned_slots = plan.pruned_slots;
        let mut ed = cx.edit()?;

        let i8_ty = ctx.intern_type(Type::Integer(8));
        let i64_ty = ctx.intern_type(Type::Integer(64));

        for update in plan.vtables {
            if !ed.module().ops.contains(update.op) {
                continue;
            }
            let n = update.bytes.len();
            let array_ty = ctx.intern_type(Type::Array {
                elem: i8_ty,
                len: Dim::Fixed(n as u64),
            });
            let tensor_ty = ctx.intern_type(Type::Tensor {
                dims: smallvec::smallvec![Dim::Fixed(n as u64)],
                elem: i8_ty,
                attrs: crate::parser::ir::ids::AttrId::INVALID,
            });
            let blob = ctx.intern_blob(update.bytes);
            let value_attr = ctx.intern_attr(AttrValue::Dense {
                ty: tensor_ty,
                data: DenseData::Packed {
                    kind: ElemKind::Int,
                    bits: 8,
                    count: n as u64,
                    blob,
                },
                span: TokenSpanIndex::INVALID,
            });
            let global_type_attr =
                ctx.intern_attr(AttrValue::Type(array_ty, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, update.op, "global_type", global_type_attr);
            ed.set_attr(ctx, update.op, "value", value_attr);

            if update.relocs.is_empty() {
                ed.remove_attr(ctx, update.op, "relocs");
            } else {
                let offset_key = ed.module().attr_key("offset");
                let symbol_key = ed.module().attr_key("symbol");
                let addend_key = ed.module().attr_key("addend");
                let mut entries = Vec::with_capacity(update.relocs.len());
                for (offset, sym_name, addend) in update.relocs {
                    let off_id = ed.module().intern_int(offset as i128);
                    let off_attr = ctx.intern_attr(AttrValue::Typed {
                        value: ctx.intern_attr(AttrValue::Int(off_id, TokenSpanIndex::INVALID)),
                        ty: i64_ty,
                        span: TokenSpanIndex::INVALID,
                    });
                    let sym_id = ed.module().intern_ident(&sym_name);
                    let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
                        smallvec::smallvec![sym_id],
                        TokenSpanIndex::INVALID,
                    ));
                    let add_id = ed.module().intern_int(i128::from(addend));
                    let add_attr = ctx.intern_attr(AttrValue::Typed {
                        value: ctx.intern_attr(AttrValue::Int(add_id, TokenSpanIndex::INVALID)),
                        ty: i64_ty,
                        span: TokenSpanIndex::INVALID,
                    });
                    entries.push(AttrValue::Dict(
                        vec![
                            (offset_key, off_attr),
                            (symbol_key, sym_attr),
                            (addend_key, add_attr),
                        ],
                        TokenSpanIndex::INVALID,
                    ));
                }
                let relocs_attr =
                    ctx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
                ed.set_attr(ctx, update.op, "relocs", relocs_attr);
            }
            compacted_vtables += 1;
        }

        for (op, new_slot) in plan.slot_updates {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let int_id = ed.module().intern_int(i128::from(new_slot));
            let attr = ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, op, "slot", attr);
        }

        cx.stat("compacted_vtables", compacted_vtables);
        cx.stat("pruned_slots", pruned_slots);
        Ok(())
    }
}

// MARK: Analysis

struct VTableInfo {
    op: OpId,
    sym: IdentifierId,
    trait_name: String,
    is_private: bool,
    bytes: Vec<u8>,
    relocs: Vec<(usize, String, i64)>,
}

struct ModuleVTables {
    vtables: Vec<VTableInfo>,
    by_sym: AHashMap<IdentifierId, usize>,
    by_trait: AHashMap<String, Vec<usize>>,
    funcs_by_name: AHashMap<IdentifierId, OpId>,
    closed_world_traits: AHashSet<String>,
}

fn attr_of<'c>(ctx: &'c Context, module: &Module, op: OpId, name: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(name);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, val) = items.iter().find(|(k, _)| *k == key)?;
    ctx.get_attr(*val)
}

fn is_private_func(module: &Module, ctx: &Context, op: OpId) -> bool {
    matches!(
        attr_of(ctx, module, op, "sym_visibility"),
        Some(AttrValue::Str(s, _)) if module.get_string(*s) == "private"
    )
}

fn is_private_global(module: &Module, ctx: &Context, op: OpId) -> bool {
    matches!(
        attr_of(ctx, module, op, "linkage"),
        Some(AttrValue::Str(s, _)) if matches!(module.get_string(*s), "private" | "internal")
    ) || matches!(
        attr_of(ctx, module, op, "sym_visibility"),
        Some(AttrValue::Str(s, _)) if module.get_string(*s) == "private"
    )
}

fn collect_symbol_refs(ctx: &Context, value: &AttrValue, out: &mut Vec<IdentifierId>) {
    match value {
        AttrValue::SymbolRef(path, _) => {
            if let Some(&last) = path.last() {
                out.push(last);
            }
        }
        AttrValue::List(items, _) => items.iter().for_each(|i| collect_symbol_refs(ctx, i, out)),
        AttrValue::Dict(items, _) => {
            for (_, v) in items {
                if let Some(inner) = ctx.get_attr(*v) {
                    collect_symbol_refs(ctx, inner, out);
                }
            }
        }
        AttrValue::Typed { value, .. } => {
            if let Some(inner) = ctx.get_attr(*value) {
                collect_symbol_refs(ctx, inner, out);
            }
        }
        _ => {}
    }
}

fn analyze_vtables(module: &Module, ctx: &Context) -> ModuleVTables {
    let func_name = module.intern_string("func.func");
    let global_name = module.intern_string("llvm.mlir.global");
    let addressof_name = module.intern_string("llvm.mlir.addressof");
    let dyn_call_name = module.intern_string("dyn.call");
    let dyn_slot_name = module.intern_string("dyn.slot_word");

    let mut vtables = Vec::new();
    let mut by_sym = AHashMap::new();
    let mut by_trait: AHashMap<String, Vec<usize>> = AHashMap::new();
    let mut funcs_by_name = AHashMap::new();
    let mut extern_funcs = AHashSet::new();

    for op in module.block_ops(module.module_block()) {
        let data = module.op(op);
        if data.name == func_name && data.sym_name.is_valid() {
            funcs_by_name.insert(data.sym_name, op);
            if data.regions.is_empty() {
                extern_funcs.insert(data.sym_name);
            }
        } else if data.name == global_name && data.sym_name.is_valid() {
            let Some(AttrValue::Str(tr_str, _)) = attr_of(ctx, module, op, "vtable_trait") else {
                continue;
            };
            if attr_of(ctx, module, op, "constant").is_none() {
                continue;
            }
            let Ok(gdata) = global_data(ctx, module, op) else {
                continue;
            };
            let trait_name = module.get_string(*tr_str).to_owned();
            let idx = vtables.len();
            let is_private = is_private_global(module, ctx, op);
            vtables.push(VTableInfo {
                op,
                sym: data.sym_name,
                trait_name: trait_name.clone(),
                is_private,
                bytes: gdata.bytes,
                relocs: gdata.relocs,
            });
            by_sym.insert(data.sym_name, idx);
            by_trait.entry(trait_name).or_default().push(idx);
        }
    }

    // Determine which traits remain strictly closed-world & layout-encapsulated.
    let mut open_traits: AHashSet<String> = AHashSet::new();
    for (tr, indices) in &by_trait {
        if indices.iter().any(|&i| !vtables[i].is_private) {
            open_traits.insert(tr.clone());
        }
    }

    // Any external global relocating to a vtable exposes that trait's vtable externally.
    for op in module.block_ops(module.module_block()) {
        let data = module.op(op);
        if data.name == global_name && !is_private_global(module, ctx, op) {
            if let Some(attrs) = ctx.get_attr(data.attrs) {
                let mut refs = Vec::new();
                collect_symbol_refs(ctx, attrs, &mut refs);
                for sym in refs {
                    if let Some(&vi) = by_sym.get(&sym) {
                        open_traits.insert(vtables[vi].trait_name.clone());
                    }
                }
            }
        }
    }

    // Build quick value -> user ops map across the module for escape checks.
    let mut users: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
    for (op_id, op_data) in module.ops.iter() {
        if !op_data.parent.is_valid() {
            continue;
        }
        for u in &op_data.operands {
            users.entry(u.value).or_default().push(op_id);
        }
    }

    // Check every `llvm.mlir.addressof @vt` for raw-pointer inspection or extern FFI escape.
    for (op_id, op_data) in module.ops.iter() {
        if !op_data.parent.is_valid() {
            continue;
        }
        if op_data.name == addressof_name {
            let Some(AttrValue::SymbolRef(path, _)) = attr_of(ctx, module, op_id, "global_name")
            else {
                continue;
            };
            let Some(&sym) = path.last() else { continue };
            let Some(&vi) = by_sym.get(&sym) else {
                continue;
            };
            let tr = &vtables[vi].trait_name;
            if open_traits.contains(tr) {
                continue;
            }
            if let Some(&(res, _)) = op_data.results.first()
                && vtable_ptr_escapes(module, ctx, &extern_funcs, &users, res)
            {
                open_traits.insert(tr.clone());
            }
        } else if op_data.name == dyn_call_name || op_data.name == dyn_slot_name {
            let Some(tr) = trait_of(ctx, module, op_id) else {
                continue;
            };
            if open_traits.contains(tr) {
                continue;
            }
            let vt_idx = if op_data.name == dyn_call_name { 1 } else { 0 };
            if let Some(vt_use) = op_data.operands.get(vt_idx)
                && let ValueDef::OpResult { op: def_op, .. } = module.value(vt_use.value).def
            {
                let def_name = module.get_string(module.op(def_op).name);
                let suspicious = def_name == "llvm.inttoptr"
                    || (def_name == "func.call"
                        && matches!(
                            attr_of(ctx, module, def_op, "callee"),
                            Some(AttrValue::SymbolRef(path, _)) if path.last().is_some_and(|s| extern_funcs.contains(s))
                        ));
                if suspicious {
                    open_traits.insert(tr.to_owned());
                }
            }
        }
    }

    let closed_world_traits = by_trait
        .keys()
        .filter(|tr| !open_traits.contains(*tr))
        .cloned()
        .collect();

    ModuleVTables {
        vtables,
        by_sym,
        by_trait,
        funcs_by_name,
        closed_world_traits,
    }
}

/// Returns true if a vtable pointer value is inspected via raw pointer ops (`getelementptr`,
/// `load`, `ptrtoint`, `store`-as-address, atomics) or passed across a bodyless `extern` call.
fn vtable_ptr_escapes(
    module: &Module,
    ctx: &Context,
    extern_funcs: &AHashSet<IdentifierId>,
    users: &AHashMap<ValueId, Vec<OpId>>,
    root_val: ValueId,
) -> bool {
    let mut visited: AHashSet<ValueId> = AHashSet::new();
    let mut work: Vec<(ValueId, bool)> = vec![(root_val, true)]; // (val, is_raw_vt_ptr)
    while let Some((val, is_raw_vt)) = work.pop() {
        if !visited.insert(val) {
            continue;
        }
        let Some(op_users) = users.get(&val) else {
            continue;
        };
        for &uop in op_users {
            let data = module.op(uop);
            let name = module.get_string(data.name);
            match name {
                "dyn.call" | "dyn.slot_word" => {}
                "llvm.getelementptr"
                | "llvm.load"
                | "llvm.ptrtoint"
                | "llvm.atomicrmw"
                | "llvm.cmpxchg" => {
                    if is_raw_vt {
                        return true;
                    }
                }
                "llvm.store" => {
                    // Storing TO the vtable pointer itself is raw inspection; storing the pointer
                    // as a value into a `Dyn` slot/struct is safe.
                    if is_raw_vt && data.operands.get(1).is_some_and(|u| u.value == val) {
                        return true;
                    }
                }
                "func.call" => {
                    if let Some(AttrValue::SymbolRef(path, _)) = attr_of(ctx, module, uop, "callee")
                        && path.last().is_some_and(|s| extern_funcs.contains(s))
                    {
                        return true;
                    }
                }
                "func.call_indirect" => {
                    return true;
                }
                "struct.make" | "struct.insert" | "array.make" | "array.insert"
                | "llvm.insertvalue" => {
                    for &(r, _) in &data.results {
                        work.push((r, false));
                    }
                }
                "builtin.unrealized_conversion_cast" | "arith.select" => {
                    for &(r, _) in &data.results {
                        work.push((r, is_raw_vt));
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Computes which vtable globals are referenced in the reachable portion of the module (RTA).
fn reachable_vtables(module: &Module, ctx: &Context, info: &ModuleVTables) -> AHashSet<usize> {
    let func_name = module.intern_string("func.func");
    let global_name = module.intern_string("llvm.mlir.global");

    let mut by_name: AHashMap<IdentifierId, OpId> = AHashMap::new();
    let mut roots: Vec<OpId> = Vec::new();
    let mut globals: Vec<OpId> = Vec::new();
    let mut funcs: Vec<OpId> = Vec::new();

    for op in module.block_ops(module.module_block()) {
        let data = module.op(op);
        if !data.sym_name.is_valid() {
            continue;
        }
        if data.name == func_name {
            by_name.insert(data.sym_name, op);
            funcs.push(op);
            if !is_private_func(module, ctx, op) {
                roots.push(op);
            }
        } else if data.name == global_name {
            by_name.insert(data.sym_name, op);
            globals.push(op);
            if !is_private_global(module, ctx, op) {
                roots.push(op);
            }
        }
    }

    let mut refs_of_sym: AHashMap<OpId, Vec<IdentifierId>> = AHashMap::new();
    for &f in &funcs {
        let entry = refs_of_sym.entry(f).or_default();
        for op in ops_under(module, f) {
            if op == f {
                continue;
            }
            if let Some(attrs) = ctx.get_attr(module.op(op).attrs) {
                collect_symbol_refs(ctx, attrs, entry);
            }
        }
    }
    for &g in &globals {
        let entry = refs_of_sym.entry(g).or_default();
        if let Some(attrs) = ctx.get_attr(module.op(g).attrs) {
            collect_symbol_refs(ctx, attrs, entry);
        }
    }

    let mut live_syms: AHashSet<OpId> = AHashSet::new();
    let mut live_vts: AHashSet<usize> = AHashSet::new();
    while let Some(sym_op) = roots.pop() {
        if !live_syms.insert(sym_op) {
            continue;
        }
        let sym_id = module.op(sym_op).sym_name;
        if let Some(&vi) = info.by_sym.get(&sym_id) {
            live_vts.insert(vi);
        }
        if let Some(refs) = refs_of_sym.get(&sym_op) {
            for r in refs {
                if let Some(&target) = by_name.get(r) {
                    roots.push(target);
                }
            }
        }
    }
    live_vts
}

// MARK: Local SSA VTable Resolution

/// Per-function lookup tables built lazily during local vtable tracing.
struct FnTables {
    users: AHashMap<ValueId, Vec<OpId>>,
    preds: AHashMap<BlockId, Vec<(OpId, usize)>>,
}

impl FnTables {
    fn build(module: &Module, func_op: OpId) -> Self {
        let mut users: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
        let mut preds: AHashMap<BlockId, Vec<(OpId, usize)>> = AHashMap::new();
        for o in ops_under(module, func_op) {
            let d = module.op(o);
            for u in &d.operands {
                users.entry(u.value).or_default().push(o);
            }
            for (si, succ) in d.successors.iter().enumerate() {
                preds.entry(succ.block).or_default().push((o, si));
            }
        }
        Self { users, preds }
    }
}

/// If `callee_op` is a single-block function ending in `func.return %v`, returns `(entry_block, %v)`.
fn single_return_value(module: &Module, callee_op: OpId) -> Option<(BlockId, ValueId)> {
    let fdata = module.op(callee_op);
    if fdata.regions.len() != 1 {
        return None;
    }
    let blocks = &module.region(fdata.regions[0]).blocks;
    if blocks.len() != 1 {
        return None;
    }
    let entry = blocks[0];
    let last = module.block_ops(entry).last()?;
    if module.get_string(module.op(last).name) != "func.return" {
        return None;
    }
    let ret_val = module.op(last).operands.first()?.value;
    Some((entry, ret_val))
}

/// Call-frame context for bounded interprocedural tracing through tiny wrapper functions
/// (such as `fromDyn`, `dynVTable`, `Witness.vtable`) even before `inline` runs.
struct TraceFrame<'a> {
    tables: FnTables,
    /// When tracing inside a callee, maps its entry block args back to caller values.
    entry_block: Option<BlockId>,
    caller_args: SmallVec<[ValueId; 4]>,
    parent: Option<&'a TraceFrame<'a>>,
    depth: u8,
}

const MAX_CALL_TRACE_DEPTH: u8 = 4;

/// Traces `val` backwards through SSA ops, local `alloca` slots, CFG block arguments, and
/// trivial single-block wrapper calls (`fromDyn`, `dynVTable`) to see if it always evaluates
/// to one known vtable global.
fn resolve_local_vtable(
    module: &Module,
    ctx: &Context,
    info: &ModuleVTables,
    val: ValueId,
    frame: &TraceFrame<'_>,
    visited: &mut AHashSet<ValueId>,
) -> Option<usize> {
    if !visited.insert(val) {
        return None;
    }
    let result = match module.value(val).def {
        ValueDef::OpResult { op, .. } => {
            let data = module.op(op);
            let name = module.get_string(data.name);
            match name {
                "llvm.mlir.addressof" => {
                    let AttrValue::SymbolRef(path, _) = attr_of(ctx, module, op, "global_name")?
                    else {
                        return None;
                    };
                    info.by_sym.get(path.last()?).copied()
                }
                "builtin.unrealized_conversion_cast" => {
                    let src = data.operands.first()?.value;
                    resolve_local_vtable(module, ctx, info, src, frame, visited)
                }
                "arith.select" => {
                    let a = data.operands.get(1)?.value;
                    let b = data.operands.get(2)?.value;
                    let va = resolve_local_vtable(module, ctx, info, a, frame, visited)?;
                    let vb = resolve_local_vtable(module, ctx, info, b, frame, visited)?;
                    (va == vb).then_some(va)
                }
                "struct.extract" => {
                    let s = data.operands.first()?.value;
                    let AttrValue::Str(field_name, _) = attr_of(ctx, module, op, "field")? else {
                        return None;
                    };
                    resolve_struct_field(module, ctx, info, s, *field_name, frame, visited)
                }
                "llvm.extractvalue" => {
                    let s = data.operands.first()?.value;
                    let pos = first_dense_pos(ctx, module, op)?;
                    resolve_llvm_field(module, ctx, info, s, pos, frame, visited)
                }
                "memref.load" | "llvm.load" => {
                    let addr = data.operands.first()?.value;
                    resolve_alloca_scalar(module, ctx, info, op, addr, frame, visited)
                }
                "func.call" if frame.depth < MAX_CALL_TRACE_DEPTH => {
                    let AttrValue::SymbolRef(path, _) = attr_of(ctx, module, op, "callee")? else {
                        return None;
                    };
                    let callee_op = *info.funcs_by_name.get(path.last()?)?;
                    let (entry, ret_val) = single_return_value(module, callee_op)?;
                    let sub = TraceFrame {
                        tables: FnTables::build(module, callee_op),
                        entry_block: Some(entry),
                        caller_args: data.operands.iter().map(|u| u.value).collect(),
                        parent: Some(frame),
                        depth: frame.depth + 1,
                    };
                    resolve_local_vtable(module, ctx, info, ret_val, &sub, visited)
                }
                _ => None,
            }
        }
        ValueDef::BlockArg { block, index } => {
            if frame.entry_block == Some(block)
                && let (Some(parent), Some(&arg)) = (frame.parent, frame.caller_args.get(index as usize))
            {
                resolve_local_vtable(module, ctx, info, arg, parent, visited)
            } else {
                let preds = frame.tables.preds.get(&block)?;
                if preds.is_empty() {
                    return None;
                }
                let mut found: Option<usize> = None;
                for &(br_op, succ_idx) in preds {
                    let Some(arg) = module
                        .op(br_op)
                        .successors
                        .get(succ_idx)
                        .and_then(|s| s.args.get(index as usize))
                    else {
                        return None;
                    };
                    if arg.value == val {
                        continue;
                    }
                    let vi = resolve_local_vtable(module, ctx, info, arg.value, frame, visited)?;
                    match found {
                        None => found = Some(vi),
                        Some(prev) if prev == vi => {}
                        Some(_) => return None,
                    }
                }
                found
            }
        }
        ValueDef::FuncParam { index } => {
            if let (Some(parent), Some(&arg)) = (frame.parent, frame.caller_args.get(index as usize)) {
                resolve_local_vtable(module, ctx, info, arg, parent, visited)
            } else {
                None
            }
        }
        ValueDef::Undefined => None,
    };
    visited.remove(&val);
    result
}

fn resolve_struct_field(
    module: &Module,
    ctx: &Context,
    info: &ModuleVTables,
    agg: ValueId,
    field_name: dark_lang_common::value_store::StringLiteralId,
    frame: &TraceFrame<'_>,
    visited: &mut AHashSet<ValueId>,
) -> Option<usize> {
    match module.value(agg).def {
        ValueDef::BlockArg { block, index } => {
            if frame.entry_block == Some(block)
                && let (Some(parent), Some(&arg)) = (frame.parent, frame.caller_args.get(index as usize))
            {
                return resolve_struct_field(module, ctx, info, arg, field_name, parent, visited);
            }
            None
        }
        ValueDef::FuncParam { index } => {
            if let (Some(parent), Some(&arg)) = (frame.parent, frame.caller_args.get(index as usize)) {
                return resolve_struct_field(module, ctx, info, arg, field_name, parent, visited);
            }
            None
        }
        ValueDef::OpResult { op, .. } => {
            let data = module.op(op);
            let name = module.get_string(data.name);
            match name {
                "struct.make" => {
                    let ty = module.value(agg).ty;
                    let Type::Struct { fields, .. } = ctx.get_type(ty.base())? else {
                        return None;
                    };
                    let idx = fields.iter().position(|f| f.name == field_name)?;
                    let fv = data.operands.get(idx)?.value;
                    resolve_local_vtable(module, ctx, info, fv, frame, visited)
                }
                "struct.insert" => {
                    let AttrValue::Str(f2, _) = attr_of(ctx, module, op, "field")? else {
                        return None;
                    };
                    if *f2 == field_name {
                        let v = data.operands.first()?.value;
                        resolve_local_vtable(module, ctx, info, v, frame, visited)
                    } else {
                        let base = data.operands.get(1)?.value;
                        resolve_struct_field(module, ctx, info, base, field_name, frame, visited)
                    }
                }
                "memref.load" | "llvm.load" => {
                    // Struct loaded from a local non-escaping alloca or constant-offset field GEP.
                    let addr = data.operands.first()?.value;
                    if let Some(stored) = resolve_same_block_field_store(module, ctx, op, addr, module.value(agg).ty) {
                        return resolve_struct_field(module, ctx, info, stored, field_name, frame, visited);
                    }
                    let stores = local_alloca_field_stores(module, ctx, addr, module.value(agg).ty, &frame.tables.users)?;
                    let mut found = None;
                    for stored in stores {
                        let vi = resolve_struct_field(
                            module, ctx, info, stored, field_name, frame, visited,
                        )?;
                        match found {
                            None => found = Some(vi),
                            Some(prev) if prev == vi => {}
                            Some(_) => return None,
                        }
                    }
                    found
                }
                "func.call" if frame.depth < MAX_CALL_TRACE_DEPTH => {
                    let AttrValue::SymbolRef(path, _) = attr_of(ctx, module, op, "callee")? else {
                        return None;
                    };
                    let callee_op = *info.funcs_by_name.get(path.last()?)?;
                    let (entry, ret_val) = single_return_value(module, callee_op)?;
                    let sub = TraceFrame {
                        tables: FnTables::build(module, callee_op),
                        entry_block: Some(entry),
                        caller_args: data.operands.iter().map(|u| u.value).collect(),
                        parent: Some(frame),
                        depth: frame.depth + 1,
                    };
                    resolve_struct_field(module, ctx, info, ret_val, field_name, &sub, visited)
                }
                _ => None,
            }
        }
        ValueDef::Undefined => None,
    }
}

fn first_dense_pos(ctx: &Context, module: &Module, op: OpId) -> Option<i64> {
    let AttrValue::DenseArray { values, .. } = attr_of(ctx, module, op, "position")? else {
        return None;
    };
    if values.len() != 1 {
        return None;
    }
    match &values[0] {
        AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
        _ => None,
    }
}

fn resolve_llvm_field(
    module: &Module,
    ctx: &Context,
    info: &ModuleVTables,
    agg: ValueId,
    pos: i64,
    frame: &TraceFrame<'_>,
    visited: &mut AHashSet<ValueId>,
) -> Option<usize> {
    let ValueDef::OpResult { op, .. } = module.value(agg).def else {
        return None;
    };
    let data = module.op(op);
    if module.get_string(data.name) != "llvm.insertvalue" {
        return None;
    }
    let p2 = first_dense_pos(ctx, module, op)?;
    if p2 == pos {
        let v = data.operands.get(1)?.value;
        resolve_local_vtable(module, ctx, info, v, frame, visited)
    } else {
        let base = data.operands.first()?.value;
        resolve_llvm_field(module, ctx, info, base, pos, frame, visited)
    }
}

/// Computes the constant byte offset of a single-index `llvm.getelementptr`.
pub(in crate::parser::passes) fn gep_const_byte_offset(module: &Module, ctx: &Context, gep_op: OpId) -> Option<u64> {
    let AttrValue::Type(elem_ty, _) = attr_of(ctx, module, gep_op, "elem_type")? else {
        return None;
    };
    let elem_size = crate::parser::ir::layout::layout_of(module, ctx, *elem_ty)?.size;
    let raw_attr = attr_of(ctx, module, gep_op, "rawConstantIndices")?;
    let (AttrValue::DenseArray { values, .. } | AttrValue::List(values, _)) = raw_attr else {
        return None;
    };
    if values.len() != 1 {
        return None;
    }
    let idx: i64 = match &values[0] {
        AttrValue::Int(id, _) => i64::try_from(module.get_int(*id)?).ok()?,
        _ => return None,
    };
    // `-2147483648` (`i32::MIN`) is LLVM's sentinel for a dynamic index operand.
    if idx < 0 || idx == i64::from(i32::MIN) {
        return None;
    }
    (idx as u64).checked_mul(elem_size)
}

/// Peels constant-offset `llvm.getelementptr` chains from `ptr`, returning `(base_ptr, byte_offset)`.
fn peel_const_gep(module: &Module, ctx: &Context, mut ptr: ValueId) -> (ValueId, u64) {
    let mut off = 0u64;
    for _ in 0..8 {
        let ValueDef::OpResult { op, .. } = module.value(ptr).def else {
            break;
        };
        if module.get_string(module.op(op).name) != "llvm.getelementptr" {
            break;
        }
        let Some(step) = gep_const_byte_offset(module, ctx, op) else {
            break;
        };
        let Some(next) = off.checked_add(step) else {
            break;
        };
        let Some(base) = module.op(op).operands.first().map(|u| u.value) else {
            break;
        };
        off = next;
        ptr = base;
    }
    (ptr, off)
}

/// Scans backwards from `load_op` within the same block to find an exact dominating `llvm.store`
/// (including through `llvm.intr.memcpy` of `Context.fork`) to `(base_ptr, target_off)`.
fn resolve_same_block_field_store(
    module: &Module,
    ctx: &Context,
    load_op: OpId,
    addr: ValueId,
    load_ty: TypeId,
) -> Option<ValueId> {
    let load_size = crate::parser::ir::layout::layout_of(module, ctx, load_ty)?.size;
    let (mut base, target_off) = peel_const_gep(module, ctx, addr);
    let mut cur = module.op(load_op).prev;
    let mut steps = 0usize;
    while cur.is_valid() && steps < 64 {
        let data = module.op(cur);
        match module.get_string(data.name) {
            "llvm.store" if data.operands.len() == 2 => {
                let sv = data.operands[0].value;
                let sp = data.operands[1].value;
                let (sb, soff) = peel_const_gep(module, ctx, sp);
                if sb == base {
                    if soff == target_off && module.value(sv).ty == load_ty {
                        return Some(sv);
                    }
                    let Some(ssize) = crate::parser::ir::layout::layout_of(module, ctx, module.value(sv).ty).map(|l| l.size) else {
                        return None;
                    };
                    if soff < target_off.saturating_add(load_size) && target_off < soff.saturating_add(ssize) {
                        return None;
                    }
                }
            }
            "llvm.intr.memcpy" if data.operands.len() >= 2 => {
                let (db, doff) = peel_const_gep(module, ctx, data.operands[0].value);
                if db == base && doff == 0 {
                    let (src_b, src_off) = peel_const_gep(module, ctx, data.operands[1].value);
                    if src_off == 0 {
                        base = src_b;
                    } else {
                        return None;
                    }
                } else if db == base {
                    return None;
                }
            }
            "func.call" | "func.call_indirect" | "dyn.call" | "llvm.intr.memmove" | "llvm.intr.memset" | "asm.block" => {
                // Conservatively stop if any call could mutate `base`.
                if data.operands.iter().any(|u| peel_const_gep(module, ctx, u.value).0 == base) {
                    return None;
                }
            }
            _ => {}
        }
        cur = data.prev;
        steps += 1;
    }
    None
}

/// If `addr` is a local `memref.alloca` / `llvm.alloca` (or a constant-offset GEP into one)
/// whose address never escapes to any mutating use, returns all values stored into that exact
/// `(base_alloca, target_off)` slot.
fn local_alloca_field_stores(
    module: &Module,
    ctx: &Context,
    addr: ValueId,
    load_ty: TypeId,
    fn_users: &AHashMap<ValueId, Vec<OpId>>,
) -> Option<Vec<ValueId>> {
    let (base, target_off) = peel_const_gep(module, ctx, addr);
    if target_off == 0
        && let Some(direct) = local_alloca_stores(module, base, fn_users)
    {
        return Some(direct);
    }
    let ValueDef::OpResult { op, .. } = module.value(base).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "llvm.alloca" {
        return None;
    }
    let load_size = crate::parser::ir::layout::layout_of(module, ctx, load_ty)?.size;
    let mut stores = Vec::new();
    let mut work: Vec<(ValueId, u64)> = vec![(base, 0u64)];
    let mut seen = AHashSet::new();
    while let Some((ptr, off)) = work.pop() {
        if !seen.insert(ptr) {
            continue;
        }
        let Some(uses) = fn_users.get(&ptr) else {
            continue;
        };
        for &uop in uses {
            let udata = module.op(uop);
            match module.get_string(udata.name) {
                "llvm.load" => {
                    if udata.operands.first().is_none_or(|u| u.value != ptr) {
                        return None;
                    }
                }
                "llvm.getelementptr" => {
                    if udata.operands.first().is_none_or(|u| u.value != ptr) {
                        return None;
                    }
                    let step = gep_const_byte_offset(module, ctx, uop)?;
                    let next_off = off.checked_add(step)?;
                    let res = udata.results.first()?.0;
                    work.push((res, next_off));
                }
                "llvm.store" => {
                    if udata.operands.get(1).is_none_or(|u| u.value != ptr) {
                        return None;
                    }
                    let sv = udata.operands[0].value;
                    if off == target_off && module.value(sv).ty == load_ty {
                        stores.push(sv);
                    } else {
                        let ssize = crate::parser::ir::layout::layout_of(module, ctx, module.value(sv).ty)?.size;
                        if off < target_off.saturating_add(load_size) && target_off < off.saturating_add(ssize) {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    if stores.is_empty() { None } else { Some(stores) }
}

/// If `addr` is a local `memref.alloca` or `llvm.alloca` whose address never escapes (only direct
/// loads and stores), returns all values stored into it.
fn local_alloca_stores(
    module: &Module,
    addr: ValueId,
    fn_users: &AHashMap<ValueId, Vec<OpId>>,
) -> Option<Vec<ValueId>> {
    let ValueDef::OpResult { op, .. } = module.value(addr).def else {
        return None;
    };
    let def_name = module.get_string(module.op(op).name);
    if !matches!(def_name, "memref.alloca" | "llvm.alloca") {
        return None;
    }
    let uses = fn_users.get(&addr)?;
    let mut stores = Vec::new();
    for &uop in uses {
        let udata = module.op(uop);
        match module.get_string(udata.name) {
            "memref.load" | "llvm.load" => {
                if udata.operands.first().is_none_or(|u| u.value != addr) {
                    return None;
                }
            }
            "memref.store" | "llvm.store" => {
                if udata.operands.get(1).is_none_or(|u| u.value != addr) {
                    return None;
                }
                stores.push(udata.operands[0].value);
            }
            _ => return None,
        }
    }
    if stores.is_empty() {
        None
    } else {
        Some(stores)
    }
}

fn resolve_alloca_scalar(
    module: &Module,
    ctx: &Context,
    info: &ModuleVTables,
    load_op: OpId,
    addr: ValueId,
    frame: &TraceFrame<'_>,
    visited: &mut AHashSet<ValueId>,
) -> Option<usize> {
    let load_ty = module.op(load_op).results.first().map(|&(v, _)| module.value(v).ty)?;
    if let Some(stored) = resolve_same_block_field_store(module, ctx, load_op, addr, load_ty) {
        return resolve_local_vtable(module, ctx, info, stored, frame, visited);
    }
    let stores = local_alloca_field_stores(module, ctx, addr, load_ty, &frame.tables.users)?;
    let mut found = None;
    for stored in stores {
        let vi = resolve_local_vtable(module, ctx, info, stored, frame, visited)?;
        match found {
            None => found = Some(vi),
            Some(prev) if prev == vi => {}
            Some(_) => return None,
        }
    }
    found
}

// MARK: Planning Devirtualization

fn callee_matches_dyn_call(
    module: &Module,
    ctx: &Context,
    callee_op: OpId,
    dyn_call_op: OpId,
) -> bool {
    let Some(AttrValue::Type(fn_ty, _)) = attr_of(ctx, module, callee_op, "function_type") else {
        return false;
    };
    let Some(Type::Func(sig)) = ctx.get_type(fn_ty.base()) else {
        return false;
    };
    let data = module.op(dyn_call_op);
    if data.operands.len() < 2 {
        return false;
    }
    let expected_inputs = 1 + (data.operands.len() - 2);
    if sig.inputs.len() != expected_inputs || sig.outputs.len() != data.results.len() {
        return false;
    }
    if module.value(data.operands[0].value).ty != sig.inputs[0] {
        return false;
    }
    for (u, &in_ty) in data.operands[2..].iter().zip(sig.inputs[1..].iter()) {
        if module.value(u.value).ty != in_ty {
            return false;
        }
    }
    for (&(r, _), &out_ty) in data.results.iter().zip(sig.outputs.iter()) {
        if module.value(r).ty != out_ty {
            return false;
        }
    }
    true
}

enum SlotWordRewrite {
    Int(u64),
    Symbol(IdentifierId),
}

fn plan_devirtualization(
    module: &Module,
    ctx: &Context,
    closed_world: bool,
) -> (Vec<(OpId, IdentifierId)>, Vec<(OpId, SlotWordRewrite)>) {
    let dyn_call_name = module.intern_string("dyn.call");
    let dyn_slot_name = module.intern_string("dyn.slot_word");
    let func_name = module.intern_string("func.func");

    // Fast exit if the module contains no `dyn.*` ops at all.
    let has_dyn = module
        .ops
        .iter()
        .any(|(_, op)| op.parent.is_valid() && (op.name == dyn_call_name || op.name == dyn_slot_name));
    if !has_dyn {
        return (Vec::new(), Vec::new());
    }

    let info = analyze_vtables(module, ctx);
    if info.vtables.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Whole-program single-implementor map (RTA) for closed-world traits.
    let mut sole_vtable: AHashMap<String, usize> = AHashMap::new();
    if closed_world {
        let live = reachable_vtables(module, ctx, &info);
        for tr in &info.closed_world_traits {
            let live_for_tr: Vec<usize> = info.by_trait[tr]
                .iter()
                .copied()
                .filter(|vi| live.contains(vi))
                .collect();
            if live_for_tr.len() == 1 {
                sole_vtable.insert(tr.clone(), live_for_tr[0]);
            }
        }
    }

    let pw = module.target.pointer_width() as usize / 8;
    let le = module.target.is_little_endian();
    let mut call_rewrites = Vec::new();
    let mut word_rewrites = Vec::new();

    for f in module.block_ops(module.module_block()) {
        if module.op(f).name != func_name || module.op(f).regions.is_empty() {
            continue;
        }
        let body_ops = ops_under(module, f);
        let dyn_ops: Vec<OpId> = body_ops
            .iter()
            .copied()
            .filter(|&o| {
                let n = module.op(o).name;
                n == dyn_call_name || n == dyn_slot_name
            })
            .collect();
        if dyn_ops.is_empty() {
            continue;
        }

        // Build per-function use & predecessor maps for fast local SSA resolution.
        let frame = TraceFrame {
            tables: FnTables::build(module, f),
            entry_block: None,
            caller_args: SmallVec::new(),
            parent: None,
            depth: 0,
        };

        let mut visited = AHashSet::new();
        for op in dyn_ops {
            let Some(tr) = trait_of(ctx, module, op) else {
                continue;
            };
            let Some(slot) = slot_of(ctx, module, op) else {
                continue;
            };
            let is_call = module.op(op).name == dyn_call_name;
            let vt_val = match module.op(op).operands.get(if is_call { 1 } else { 0 }) {
                Some(u) => u.value,
                None => continue,
            };

            visited.clear();
            let resolved = resolve_local_vtable(module, ctx, &info, vt_val, &frame, &mut visited)
                .filter(|&vi| info.vtables[vi].trait_name == tr)
                .or_else(|| sole_vtable.get(tr).copied());

            let Some(vi) = resolved else {
                continue;
            };
            let vt = &info.vtables[vi];
            let Some(byte_off) = (slot as usize).checked_mul(pw) else {
                continue;
            };
            if is_call {
                let Some((_, callee_name, addend)) =
                    vt.relocs.iter().find(|(off, _, _)| *off == byte_off)
                else {
                    continue;
                };
                if *addend != 0 {
                    continue;
                }
                let callee_sym = module.intern_ident(callee_name);
                let Some(&callee_op) = info.funcs_by_name.get(&callee_sym) else {
                    continue;
                };
                if !callee_matches_dyn_call(module, ctx, callee_op, op) {
                    continue;
                }
                call_rewrites.push((op, callee_sym));
            } else {
                let Some(&(res_val, _)) = module.op(op).results.first() else {
                    continue;
                };
                match ctx.get_type(module.value(res_val).ty) {
                    Some(Type::Index) => {
                        if byte_off + pw > vt.bytes.len() {
                            continue;
                        }
                        // Do not fold a slot that holds a runtime relocation address as an integer.
                        let has_reloc = vt
                            .relocs
                            .iter()
                            .any(|(off, _, _)| *off < byte_off + pw && byte_off < *off + pw);
                        if has_reloc {
                            continue;
                        }
                        let word = crate::vm::memory::get_uint(&vt.bytes[byte_off..byte_off + pw], le);
                        if let Ok(val) = u64::try_from(word) {
                            word_rewrites.push((op, SlotWordRewrite::Int(val)));
                        }
                    }
                    Some(Type::Ptr) => {
                        // Super-trait vtable pointer slot: fold to `llvm.mlir.addressof @super_vt`
                        // when the relocation target is a zero-addend global symbol.
                        let Some((_, target_name, addend)) =
                            vt.relocs.iter().find(|(off, _, _)| *off == byte_off)
                        else {
                            continue;
                        };
                        if *addend != 0 {
                            continue;
                        }
                        let sym = module.intern_ident(target_name);
                        word_rewrites.push((op, SlotWordRewrite::Symbol(sym)));
                    }
                    _ => continue,
                }
            }
        }
    }

    (call_rewrites, word_rewrites)
}

// MARK: Planning VTable Compaction

struct VTableUpdate {
    op: OpId,
    bytes: Vec<u8>,
    relocs: Vec<(usize, String, i64)>,
}

struct CompactionPlan {
    vtables: Vec<VTableUpdate>,
    slot_updates: Vec<(OpId, u32)>,
    pruned_slots: u64,
}

fn plan_compaction(module: &Module, ctx: &Context) -> CompactionPlan {
    let mut plan = CompactionPlan {
        vtables: Vec::new(),
        slot_updates: Vec::new(),
        pruned_slots: 0,
    };

    let info = analyze_vtables(module, ctx);
    if info.closed_world_traits.is_empty() {
        return plan;
    }

    let dyn_call_name = module.intern_string("dyn.call");
    let dyn_slot_name = module.intern_string("dyn.slot_word");
    let pw = module.target.pointer_width() as usize / 8;

    // Collect every surviving `dyn.*` op and the set of logical slots accessed per trait.
    let mut used_slots: AHashMap<String, BTreeSet<u32>> = AHashMap::new();
    let mut dyn_ops_by_trait: AHashMap<String, Vec<(OpId, u32)>> = AHashMap::new();
    for (op_id, op_data) in module.ops.iter() {
        if !op_data.parent.is_valid() {
            continue;
        }
        if op_data.name != dyn_call_name && op_data.name != dyn_slot_name {
            continue;
        }
        let Some(tr) = trait_of(ctx, module, op_id) else {
            continue;
        };
        let Some(slot) = slot_of(ctx, module, op_id) else {
            continue;
        };
        used_slots.entry(tr.to_owned()).or_default().insert(slot);
        dyn_ops_by_trait
            .entry(tr.to_owned())
            .or_default()
            .push((op_id, slot));
    }

    let mut sorted_traits: Vec<&String> = info.closed_world_traits.iter().collect();
    sorted_traits.sort();

    for tr in sorted_traits {
        let Some(vt_indices) = info.by_trait.get(tr) else {
            continue;
        };
        if vt_indices.is_empty() {
            continue;
        }
        // Verify every vtable for this trait has a consistent word-aligned size.
        let first_len = info.vtables[vt_indices[0]].bytes.len();
        if first_len == 0 || first_len % pw != 0 {
            continue;
        }
        if !vt_indices
            .iter()
            .all(|&vi| info.vtables[vi].bytes.len() == first_len)
        {
            continue;
        }
        let old_slots = first_len / pw;
        let used: Vec<u32> = used_slots
            .get(tr)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        if used.iter().any(|&s| (s as usize) >= old_slots) {
            continue;
        }
        if used.len() == old_slots
            && used.iter().enumerate().all(|(i, &s)| i as u32 == s)
        {
            continue;
        }

        let mut remap: AHashMap<u32, u32> = AHashMap::with_capacity(used.len());
        for (new_idx, &old_slot) in used.iter().enumerate() {
            remap.insert(old_slot, new_idx as u32);
        }

        let new_byte_len = (used.len() * pw).max(1);
        for &vi in vt_indices {
            let vt = &info.vtables[vi];
            // Skip already-empty 1-byte vtables when 0 slots are used.
            if used.is_empty() && vt.bytes.len() <= 1 && vt.relocs.is_empty() {
                continue;
            }
            let mut new_bytes = vec![0u8; new_byte_len];
            let mut new_relocs = Vec::new();
            for (new_idx, &old_slot) in used.iter().enumerate() {
                let old_off = old_slot as usize * pw;
                let new_off = new_idx * pw;
                new_bytes[new_off..new_off + pw]
                    .copy_from_slice(&vt.bytes[old_off..old_off + pw]);
                if let Some((_, sym, addend)) = vt.relocs.iter().find(|(off, _, _)| *off == old_off)
                {
                    new_relocs.push((new_off, sym.clone(), *addend));
                }
            }
            plan.vtables.push(VTableUpdate {
                op: vt.op,
                bytes: new_bytes,
                relocs: new_relocs,
            });
            plan.pruned_slots += (old_slots - used.len()) as u64;
        }

        if let Some(ops) = dyn_ops_by_trait.get(tr) {
            for &(op_id, old_slot) in ops {
                let new_slot = remap[&old_slot];
                if new_slot != old_slot {
                    plan.slot_updates.push((op_id, new_slot));
                }
            }
        }
    }

    plan
}

// MARK: VTable & Thunk Deduplication (ICF)

/// `dedup-vtables`: merges structurally identical `private` functions referenced by closed-world
/// vtable relocations (ICF), and deduplicates byte-for-byte identical closed-world vtable globals
/// of the same trait (rewriting `llvm.mlir.addressof` references to the canonical vtable).
///
/// Running `symbol-dce` afterward removes the duplicate vtables and thunks, and a subsequent
/// `devirtualize` pass can devirtualize any trait whose live vtable set collapsed to 1.
#[derive(Clone, Copy, Default)]
pub struct DedupVTablesPass;

impl Pass for DedupVTablesPass {
    fn name(&self) -> &'static str {
        "dedup-vtables"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (reloc_updates, addressof_updates, merged_thunks, merged_vtables) = {
            let module = cx.module();
            if target != module.root {
                return Ok(());
            }
            plan_dedup(module, ctx)
        };
        if reloc_updates.is_empty() && addressof_updates.is_empty() {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        let i64_ty = ctx.intern_type(Type::Integer(64));
        for (vt_op, relocs) in reloc_updates {
            if !ed.module().ops.contains(vt_op) {
                continue;
            }
            let offset_key = ed.module().attr_key("offset");
            let symbol_key = ed.module().attr_key("symbol");
            let addend_key = ed.module().attr_key("addend");
            let mut entries = Vec::with_capacity(relocs.len());
            for (offset, sym_name, addend) in relocs {
                let off_id = ed.module().intern_int(offset as i128);
                let off_attr = ctx.intern_attr(AttrValue::Typed {
                    value: ctx.intern_attr(AttrValue::Int(off_id, TokenSpanIndex::INVALID)),
                    ty: i64_ty,
                    span: TokenSpanIndex::INVALID,
                });
                let sym_id = ed.module().intern_ident(&sym_name);
                let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
                    smallvec::smallvec![sym_id],
                    TokenSpanIndex::INVALID,
                ));
                let add_id = ed.module().intern_int(i128::from(addend));
                let add_attr = ctx.intern_attr(AttrValue::Typed {
                    value: ctx.intern_attr(AttrValue::Int(add_id, TokenSpanIndex::INVALID)),
                    ty: i64_ty,
                    span: TokenSpanIndex::INVALID,
                });
                entries.push(AttrValue::Dict(
                    vec![
                        (offset_key, off_attr),
                        (symbol_key, sym_attr),
                        (addend_key, add_attr),
                    ],
                    TokenSpanIndex::INVALID,
                ));
            }
            let relocs_attr = ctx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, vt_op, "relocs", relocs_attr);
        }
        for (op, canon_sym) in addressof_updates {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
                smallvec::smallvec![canon_sym],
                TokenSpanIndex::INVALID,
            ));
            ed.set_attr(ctx, op, "global_name", sym_attr);
        }
        cx.stat("merged_thunks", merged_thunks);
        cx.stat("merged_vtables", merged_vtables);
        Ok(())
    }
}

/// Canonical structural fingerprint of a `private` function's signature, attributes, and body.
/// Two functions with equal fingerprints are 100% semantically identical (modulo SSA/block names
/// and source locations).
fn function_fingerprint(module: &Module, ctx: &Context, func_op: OpId) -> Option<String> {
    use std::fmt::Write;
    let fdata = module.op(func_op);
    if fdata.regions.len() != 1 || !is_private_func(module, ctx, func_op) {
        return None;
    }
    let mut out = String::new();
    // Function signature & non-identity attributes
    if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(fdata.attrs) {
        let mut sorted: Vec<(&str, &AttrValue)> = items
            .iter()
            .filter_map(|&(k, v)| {
                let ks = module.get_string(k);
                if matches!(ks, "sym_name" | "sym_visibility") {
                    return None;
                }
                Some((ks, ctx.get_attr(v)?))
            })
            .collect();
        sorted.sort_by_key(|(k, _)| *k);
        for (k, v) in sorted {
            write!(out, "{k}=").ok()?;
            crate::parser::ir::dumper::Writer::new(&mut out)
                .write_attr_value(ctx, module, v, false)
                .ok()?;
            out.push(';');
        }
    }

    fn write_region(
        module: &Module,
        ctx: &Context,
        region: crate::parser::ir::ids::RegionId,
        val_ids: &mut AHashMap<ValueId, u32>,
        next_val: &mut u32,
        out: &mut String,
    ) -> Option<()> {
        use std::fmt::Write;
        let blocks = &module.region(region).blocks;
        let block_idx: AHashMap<BlockId, usize> =
            blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        out.push('{');
        for (bi, &blk) in blocks.iter().enumerate() {
            write!(out, "B{bi}(").ok()?;
            for &arg in &module.block(blk).args {
                let id = *next_val;
                *next_val += 1;
                val_ids.insert(arg, id);
                write!(out, "v{id}:{:?},", module.value(arg).ty).ok()?;
            }
            out.push_str("):");
            for op in module.block_ops(blk) {
                let d = module.op(op);
                write!(out, "{}(", module.get_string(d.name)).ok()?;
                for u in &d.operands {
                    let vid = *val_ids.get(&u.value)?;
                    write!(out, "v{vid},").ok()?;
                }
                out.push_str(")->(");
                for &(r, _) in &d.results {
                    let id = *next_val;
                    *next_val += 1;
                    val_ids.insert(r, id);
                    write!(out, "v{id}:{:?},", module.value(r).ty).ok()?;
                }
                out.push(')');
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                    let mut sorted: Vec<(&str, &AttrValue)> = items
                        .iter()
                        .filter_map(|&(k, v)| Some((module.get_string(k), ctx.get_attr(v)?)))
                        .collect();
                    sorted.sort_by_key(|(k, _)| *k);
                    out.push('[');
                    for (k, v) in sorted {
                        write!(out, "{k}=").ok()?;
                        crate::parser::ir::dumper::Writer::new(out)
                            .write_attr_value(ctx, module, v, false)
                            .ok()?;
                        out.push(',');
                    }
                    out.push(']');
                }
                if !d.successors.is_empty() {
                    out.push('<');
                    for s in &d.successors {
                        let sbi = *block_idx.get(&s.block)?;
                        write!(out, "B{sbi}(").ok()?;
                        for u in &s.args {
                            let vid = *val_ids.get(&u.value)?;
                            write!(out, "v{vid},").ok()?;
                        }
                        out.push_str("),");
                    }
                    out.push('>');
                }
                for &sub in &d.regions {
                    write_region(module, ctx, sub, val_ids, next_val, out)?;
                }
                out.push(';');
            }
        }
        out.push('}');
        Some(())
    }

    let mut val_ids = AHashMap::new();
    let mut next_val = 0u32;
    write_region(module, ctx, fdata.regions[0], &mut val_ids, &mut next_val, &mut out)?;
    Some(out)
}

#[allow(clippy::type_complexity)]
fn plan_dedup(
    module: &Module,
    ctx: &Context,
) -> (
    Vec<(OpId, Vec<(usize, String, i64)>)>,
    Vec<(OpId, IdentifierId)>,
    u64,
    u64,
) {
    let info = analyze_vtables(module, ctx);
    if info.closed_world_traits.is_empty() {
        return (Vec::new(), Vec::new(), 0, 0);
    }

    // Step 1: Thunk / private vtable-target ICF.
    let mut candidate_syms: Vec<String> = Vec::new();
    let mut seen_cand: AHashSet<String> = AHashSet::new();
    for vt in &info.vtables {
        if !info.closed_world_traits.contains(&vt.trait_name) {
            continue;
        }
        for (_, sym, _) in &vt.relocs {
            if seen_cand.insert(sym.clone()) {
                candidate_syms.push(sym.clone());
            }
        }
    }
    let mut by_fp: AHashMap<String, String> = AHashMap::new();
    let mut thunk_remap: AHashMap<String, String> = AHashMap::new();
    let mut merged_thunks = 0u64;
    for sym in candidate_syms {
        let sym_id = module.intern_ident(&sym);
        let Some(&fn_op) = info.funcs_by_name.get(&sym_id) else {
            continue;
        };
        let Some(fp) = function_fingerprint(module, ctx, fn_op) else {
            continue;
        };
        if let Some(canon) = by_fp.get(&fp) {
            if canon != &sym {
                thunk_remap.insert(sym, canon.clone());
                merged_thunks += 1;
            }
        } else {
            by_fp.insert(fp, sym);
        }
    }

    // Rewrite relocs on closed-world vtables using `thunk_remap`, and prepare effective relocs.
    let mut reloc_updates: Vec<(OpId, Vec<(usize, String, i64)>)> = Vec::new();
    let mut effective_relocs: Vec<Vec<(usize, String, i64)>> =
        Vec::with_capacity(info.vtables.len());
    for vt in &info.vtables {
        let mut changed = false;
        let updated: Vec<(usize, String, i64)> = vt
            .relocs
            .iter()
            .map(|(off, sym, add)| {
                if info.closed_world_traits.contains(&vt.trait_name)
                    && let Some(canon) = thunk_remap.get(sym)
                {
                    changed = true;
                    (*off, canon.clone(), *add)
                } else {
                    (*off, sym.clone(), *add)
                }
            })
            .collect();
        if changed {
            reloc_updates.push((vt.op, updated.clone()));
        }
        effective_relocs.push(updated);
    }

    // Step 2: VTable global deduplication within each closed-world trait.
    let mut vt_remap: AHashMap<IdentifierId, IdentifierId> = AHashMap::new();
    let mut merged_vtables = 0u64;
    let mut sorted_traits: Vec<&String> = info.closed_world_traits.iter().collect();
    sorted_traits.sort();
    for tr in sorted_traits {
        let Some(indices) = info.by_trait.get(tr) else {
            continue;
        };
        let mut by_content: AHashMap<(&[u8], &[(usize, String, i64)]), IdentifierId> =
            AHashMap::new();
        for &vi in indices {
            let vt = &info.vtables[vi];
            let key = (vt.bytes.as_slice(), effective_relocs[vi].as_slice());
            if let Some(&canon_sym) = by_content.get(&key) {
                if canon_sym != vt.sym {
                    vt_remap.insert(vt.sym, canon_sym);
                    merged_vtables += 1;
                }
            } else {
                by_content.insert(key, vt.sym);
            }
        }
    }

    let mut addressof_updates = Vec::new();
    if !vt_remap.is_empty() {
        let addressof_name = module.intern_string("llvm.mlir.addressof");
        for (op_id, op_data) in module.ops.iter() {
            if !op_data.parent.is_valid() || op_data.name != addressof_name {
                continue;
            }
            if let Some(AttrValue::SymbolRef(path, _)) = attr_of(ctx, module, op_id, "global_name")
                && let Some(&sym) = path.last()
                && let Some(&canon) = vt_remap.get(&sym)
            {
                addressof_updates.push((op_id, canon));
            }
        }
    }

    (reloc_updates, addressof_updates, merged_thunks, merged_vtables)
}

// MARK: Guarded Polymorphic Inline Cache (Speculative Devirtualization)

/// `speculate-devirt`: guarded devirtualization (polymorphic inline cache + hot-loop versioning)
/// for closed-world traits with 2..=`max_targets` (default 2) live implementors.
///
/// - **Hot-loop versioning**: when a structured loop (`scf.for`, `affine.for`, `scf.while`) calls
///   `dyn.call` on a loop-invariant `%vt`, hoists the vtable guard OUTSIDE the loop and clones the
///   loop once per live vtable with direct `func.call`s and constant `dyn.slot_word`s inside each
///   copy — zero branch checks inside the loop, letting `inline` inline the virtual callees flat
///   into the hot loop body!
/// - `dyn.slot_word`: collapses to `arith.constant` when all implementors share the same word, or
///   to a branchless `arith.select` chain comparing `%vt` against the live vtable addresses.
/// - `dyn.call`: collapses to a direct `func.call` when all implementors share the same callee, or
///   emits a guarded direct-call diamond (`cf.cond_br` in a CFG block, or wrapped in
///   `scf.execute_region` inside a single-block structured loop for loop-variant `%vt`) so `inline`
///   can inline every target directly!
/// - With `loops_only: true` (`speculate-devirt-loops`), only transforms `dyn.*` ops inside loops,
///   avoiding code-size growth on cold straight-line dispatch.
#[derive(Clone, Copy)]
pub struct SpeculateDevirtPass {
    pub max_targets: usize,
    pub loops_only: bool,
}

impl Default for SpeculateDevirtPass {
    fn default() -> Self {
        Self {
            max_targets: 2,
            loops_only: false,
        }
    }
}

impl SpeculateDevirtPass {
    pub fn loops_only() -> Self {
        Self {
            max_targets: 4,
            loops_only: true,
        }
    }

    /// Closed-world defunctionalization for traits with up to 4 live implementors across all sites.
    pub fn defunc() -> Self {
        Self {
            max_targets: 4,
            loops_only: false,
        }
    }
}

impl Pass for SpeculateDevirtPass {
    fn name(&self) -> &'static str {
        if self.loops_only {
            "speculate-devirt-loops"
        } else {
            "speculate-devirt"
        }
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        if target != cx.module().root {
            return Ok(());
        }

        let ptr_ty = ctx.intern_type(Type::Ptr);
        let word_bits = if cx.module().target.pointer_width() <= 32 {
            32
        } else {
            64
        };
        let int_ptr_ty = ctx.intern_type(Type::Integer(word_bits));
        let i1_ty = ctx.intern_type(Type::Integer(1));
        let eq_pred = ctx.intern_attr(AttrValue::Str(
            cx.module().intern_string("eq"),
            TokenSpanIndex::INVALID,
        ));

        // 0. Hot-loop versioning: hoist loop-invariant vtable guards outside structured loops
        //    and specialize each cloned loop to direct `func.call` + constant `dyn.slot_word`.
        let loop_plans = plan_loop_versioning(cx.module(), ctx, self.max_targets);
        let mut versioned_loops = 0u64;
        if !loop_plans.is_empty() {
            let mut ed = cx.edit()?;
            for plan in loop_plans {
                if !ed.module().ops.contains(plan.loop_op) {
                    continue;
                }
                if apply_loop_versioning(
                    &mut ed,
                    ctx,
                    &plan,
                    ptr_ty,
                    int_ptr_ty,
                    i1_ty,
                    eq_pred,
                ) {
                    versioned_loops += 1;
                }
            }
        }

        // 1 & 2. Plan remaining `dyn.slot_word` and `dyn.call` sites (loop-variant inside loops,
        //        or all sites when `!self.loops_only`).
        let (word_plans, call_plans) =
            plan_speculate_devirt(cx.module(), ctx, self.max_targets, self.loops_only);
        if word_plans.is_empty() && call_plans.is_empty() {
            cx.stat("versioned_loops", versioned_loops);
            return Ok(());
        }

        let mut ed = cx.edit()?;
        let mut speculated_words = 0u64;
        let mut speculated_calls = 0u64;

        // 1. Branchless `arith.constant` / `arith.select` for `dyn.slot_word`.
        for (op, entries) in word_plans {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let Some(&(res_val, _)) = ed.module().op(op).results.first() else {
                continue;
            };
            let res_ty = ed.module().value(res_val).ty;
            let vt_val = ed.module().op(op).operands[0].value;
            let loc = ed.module().op(op).loc;
            ed.set_loc(loc);

            let all_same = entries.iter().all(|(_, w)| *w == entries[0].1);
            let final_val = if all_same {
                let int_id = ed.module().intern_int(i128::from(entries[0].1));
                let val_attr = ctx.intern_attr(AttrValue::Typed {
                    value: ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID)),
                    ty: res_ty,
                    span: TokenSpanIndex::INVALID,
                });
                let c = ed.create_op_before(
                    ctx,
                    op,
                    "arith.constant",
                    &[],
                    &[res_ty],
                    &[("value", val_attr)],
                );
                ed.module().op(c).results[0].0
            } else {
                let vt_int_op = ed.create_op_before(
                    ctx,
                    op,
                    "llvm.ptrtoint",
                    &[vt_val],
                    &[int_ptr_ty],
                    &[],
                );
                let vt_int = ed.module().op(vt_int_op).results[0].0;

                // Build from the fallback (last entry) backwards.
                let last_val = {
                    let int_id = ed.module().intern_int(i128::from(entries.last().unwrap().1));
                    let val_attr = ctx.intern_attr(AttrValue::Typed {
                        value: ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID)),
                        ty: res_ty,
                        span: TokenSpanIndex::INVALID,
                    });
                    let c = ed.create_op_before(
                        ctx,
                        op,
                        "arith.constant",
                        &[],
                        &[res_ty],
                        &[("value", val_attr)],
                    );
                    ed.module().op(c).results[0].0
                };
                let mut acc = last_val;
                for &(vt_sym, word) in entries[..entries.len() - 1].iter().rev() {
                    let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
                        smallvec::smallvec![vt_sym],
                        TokenSpanIndex::INVALID,
                    ));
                    let addr_op = ed.create_op_before(
                        ctx,
                        op,
                        "llvm.mlir.addressof",
                        &[],
                        &[ptr_ty],
                        &[("global_name", sym_attr)],
                    );
                    let addr = ed.module().op(addr_op).results[0].0;
                    let addr_int_op = ed.create_op_before(
                        ctx,
                        op,
                        "llvm.ptrtoint",
                        &[addr],
                        &[int_ptr_ty],
                        &[],
                    );
                    let addr_int = ed.module().op(addr_int_op).results[0].0;
                    let cmp_op = ed.create_op_before(
                        ctx,
                        op,
                        "arith.cmpi",
                        &[vt_int, addr_int],
                        &[i1_ty],
                        &[("predicate", eq_pred)],
                    );
                    let cmp = ed.module().op(cmp_op).results[0].0;
                    let int_id = ed.module().intern_int(i128::from(word));
                    let val_attr = ctx.intern_attr(AttrValue::Typed {
                        value: ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID)),
                        ty: res_ty,
                        span: TokenSpanIndex::INVALID,
                    });
                    let c_op = ed.create_op_before(
                        ctx,
                        op,
                        "arith.constant",
                        &[],
                        &[res_ty],
                        &[("value", val_attr)],
                    );
                    let c_val = ed.module().op(c_op).results[0].0;
                    let sel_op = ed.create_op_before(
                        ctx,
                        op,
                        "arith.select",
                        &[cmp, c_val, acc],
                        &[res_ty],
                        &[],
                    );
                    acc = ed.module().op(sel_op).results[0].0;
                }
                acc
            };

            ed.replace_all_uses(res_val, final_val);
            ed.erase_op(op);
            speculated_words += 1;
        }

        // 2. Guarded direct-call CFG diamond for `dyn.call`.
        for (op, entries) in call_plans {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let data = ed.module().op(op);
            if data.operands.len() < 2 {
                continue;
            }
            let loc = data.loc;
            let data_val = data.operands[0].value;
            let vt_val = data.operands[1].value;
            let mut call_args: SmallVec<[ValueId; 8]> =
                SmallVec::with_capacity(data.operands.len() - 1);
            call_args.push(data_val);
            for u in &data.operands[2..] {
                call_args.push(u.value);
            }
            let old_results: SmallVec<[ValueId; 2]> =
                data.results.iter().map(|&(v, _)| v).collect();
            let res_tys: SmallVec<[TypeId; 2]> = old_results
                .iter()
                .map(|&v| ed.module().value(v).ty)
                .collect();

            ed.set_loc(loc);

            // Fast path: all live implementors share the exact same target function!
            if entries.iter().all(|(_, callee)| *callee == entries[0].1) {
                let callee_attr = ctx.intern_attr(AttrValue::SymbolRef(
                    smallvec::smallvec![entries[0].1],
                    TokenSpanIndex::INVALID,
                ));
                let call = ed.create_op_before(
                    ctx,
                    op,
                    "func.call",
                    &call_args,
                    &res_tys,
                    &[("callee", callee_attr)],
                );
                let new_res: SmallVec<[ValueId; 2]> =
                    ed.module().op(call).results.iter().map(|&(v, _)| v).collect();
                for (&o, &n) in old_results.iter().zip(new_res.iter()) {
                    ed.replace_all_uses(o, n);
                }
                ed.erase_op(op);
                speculated_calls += 1;
                continue;
            }

            let orig_block = ed.module().op(op).parent;
            let parent_region = ed.module().block(orig_block).parent;
            let parent_owner = ed.module().region(parent_region).parent;
            let can_split_cfg = matches!(
                ed.module().get_string(ed.module().op(parent_owner).name),
                "func.func" | "scf.execute_region"
            );

            let (region, check_entry, cont_block, use_yield) = if can_split_cfg {
                let cont = ed.split_block(op);
                for (&old_r, &rty) in old_results.iter().zip(res_tys.iter()) {
                    let barg = ed.add_block_arg(cont, rty);
                    ed.replace_all_uses(old_r, barg);
                }
                ed.erase_op(op);
                (parent_region, orig_block, Some(cont), false)
            } else {
                // Inside a single-block structured op (e.g. `scf.for` / `affine.for` / `scf.while`):
                // wrap the guarded direct-call diamond in `scf.execute_region -> (res_tys)`.
                let exec_op = ed.create_op_at(
                    ctx,
                    Place::Before(op),
                    "scf.execute_region",
                    &[],
                    &res_tys,
                    &[],
                    &[],
                );
                let exec_results: SmallVec<[ValueId; 4]> = ed
                    .module()
                    .op(exec_op)
                    .results
                    .iter()
                    .map(|&(v, _)| v)
                    .collect();
                let exec_region = {
                    let (module, _, _) = ed.parts();
                    let r = module.add_region(Region {
                        blocks: SmallVec::new(),
                        kind: RegionKind::SsaCfg,
                        parent: exec_op,
                        params: Vec::new(),
                        ret_span: TokenSpanIndex::INVALID,
                    });
                    module.op_mut(exec_op).regions.push(r);
                    r
                };
                let entry_blk = ed.create_block(exec_region, None, &[]);
                for (&old_r, &new_r) in old_results.iter().zip(exec_results.iter()) {
                    ed.replace_all_uses(old_r, new_r);
                }
                ed.erase_op(op);
                (exec_region, entry_blk, None, true)
            };

            // Compute `ptrtoint %vt` once in `check_entry`.
            let vt_int_op = ed.create_op_at(
                ctx,
                Place::End(check_entry),
                "llvm.ptrtoint",
                &[vt_val],
                &[int_ptr_ty],
                &[],
                &[],
            );
            let vt_int = ed.module().op(vt_int_op).results[0].0;

            // Create one call arm per target, plus intermediate check blocks when k > 2.
            let k = entries.len();
            let mut arms: Vec<BlockId> = Vec::with_capacity(k);
            let mut anchor = check_entry;
            for _ in 0..k {
                let arm = ed.create_block(region, Some(anchor), &[]);
                arms.push(arm);
                anchor = arm;
            }
            let mut check_blocks: Vec<BlockId> = Vec::with_capacity(k - 1);
            check_blocks.push(check_entry);
            for _ in 1..(k - 1) {
                let chk = ed.create_block(region, Some(anchor), &[]);
                check_blocks.push(chk);
                anchor = chk;
            }

            // Fill each check block: compare `%vt == @vt_i`, branch to `arms[i]` or next check / last arm.
            for i in 0..(k - 1) {
                let chk = check_blocks[i];
                let vt_sym = entries[i].0;
                let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
                    smallvec::smallvec![vt_sym],
                    TokenSpanIndex::INVALID,
                ));
                let addr_op = ed.create_op_at(
                    ctx,
                    Place::End(chk),
                    "llvm.mlir.addressof",
                    &[],
                    &[ptr_ty],
                    &[("global_name", sym_attr)],
                    &[],
                );
                let addr = ed.module().op(addr_op).results[0].0;
                let addr_int_op = ed.create_op_at(
                    ctx,
                    Place::End(chk),
                    "llvm.ptrtoint",
                    &[addr],
                    &[int_ptr_ty],
                    &[],
                    &[],
                );
                let addr_int = ed.module().op(addr_int_op).results[0].0;
                let cmp_op = ed.create_op_at(
                    ctx,
                    Place::End(chk),
                    "arith.cmpi",
                    &[vt_int, addr_int],
                    &[i1_ty],
                    &[("predicate", eq_pred)],
                    &[],
                );
                let cmp = ed.module().op(cmp_op).results[0].0;
                let else_target = if i + 1 < k - 1 {
                    check_blocks[i + 1]
                } else {
                    arms[k - 1]
                };
                ed.create_op_at(
                    ctx,
                    Place::End(chk),
                    "cf.cond_br",
                    &[cmp],
                    &[],
                    &[],
                    &[(arms[i], &[]), (else_target, &[])],
                );
            }

            // Fill each call arm: direct `func.call @callee_i`, then `cf.br ^cont` or `scf.yield`.
            for (i, &(_, callee_sym)) in entries.iter().enumerate() {
                let arm = arms[i];
                let callee_attr = ctx.intern_attr(AttrValue::SymbolRef(
                    smallvec::smallvec![callee_sym],
                    TokenSpanIndex::INVALID,
                ));
                let call = ed.create_op_at(
                    ctx,
                    Place::End(arm),
                    "func.call",
                    &call_args,
                    &res_tys,
                    &[("callee", callee_attr)],
                    &[],
                );
                let call_res: SmallVec<[ValueId; 2]> =
                    ed.module().op(call).results.iter().map(|&(v, _)| v).collect();
                if use_yield {
                    ed.create_op_at(
                        ctx,
                        Place::End(arm),
                        "scf.yield",
                        &call_res,
                        &[],
                        &[],
                        &[],
                    );
                } else if let Some(cont) = cont_block {
                    ed.create_op_at(
                        ctx,
                        Place::End(arm),
                        "cf.br",
                        &[],
                        &[],
                        &[],
                        &[(cont, &call_res)],
                    );
                }
            }
            speculated_calls += 1;
        }

        cx.stat("versioned_loops", versioned_loops);
        cx.stat("speculated_calls", speculated_calls);
        cx.stat("speculated_slot_words", speculated_words);
        Ok(())
    }
}

/// Maximum number of ops in a loop body eligible for polymorphic loop versioning.
const MAX_VERSIONED_LOOP_OPS: usize = 80;

struct LoopTargetSpec {
    vt_sym: IdentifierId,
    call_map: Vec<(u32, IdentifierId)>,
    word_map: Vec<(u32, u64)>,
}

struct LoopVersionPlan {
    loop_op: OpId,
    vt_val: ValueId,
    trait_name: String,
    targets: Vec<LoopTargetSpec>,
}

fn is_defined_inside(module: &Module, val: ValueId, container: OpId) -> bool {
    let mut blk = match module.value(val).def {
        ValueDef::OpResult { op, .. } => {
            if op == container {
                return true;
            }
            module.op(op).parent
        }
        ValueDef::BlockArg { block, .. } => block,
        ValueDef::FuncParam { .. } | ValueDef::Undefined => return false,
    };
    while blk.is_valid() {
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            break;
        }
        let owner = module.region(reg).parent;
        if !owner.is_valid() {
            break;
        }
        if owner == container {
            return true;
        }
        blk = module.op(owner).parent;
    }
    false
}

fn plan_loop_versioning(
    module: &Module,
    ctx: &Context,
    max_targets: usize,
) -> Vec<LoopVersionPlan> {
    if max_targets < 2 {
        return Vec::new();
    }
    let dyn_call_name = module.intern_string("dyn.call");
    let dyn_slot_name = module.intern_string("dyn.slot_word");
    let func_name = module.intern_string("func.func");

    let has_dyn_call = module
        .ops
        .iter()
        .any(|(_, op)| op.parent.is_valid() && op.name == dyn_call_name);
    if !has_dyn_call {
        return Vec::new();
    }

    let info = analyze_vtables(module, ctx);
    if info.closed_world_traits.is_empty() {
        return Vec::new();
    }
    let live = reachable_vtables(module, ctx, &info);
    let mut small_traits: AHashMap<String, Vec<usize>> = AHashMap::new();
    for tr in &info.closed_world_traits {
        let live_for_tr: Vec<usize> = info.by_trait[tr]
            .iter()
            .copied()
            .filter(|vi| live.contains(vi))
            .collect();
        if (2..=max_targets).contains(&live_for_tr.len()) {
            small_traits.insert(tr.clone(), live_for_tr);
        }
    }
    if small_traits.is_empty() {
        return Vec::new();
    }

    let pw = module.target.pointer_width() as usize / 8;
    let le = module.target.is_little_endian();
    let mut plans = Vec::new();
    let mut covered_ops: AHashSet<OpId> = AHashSet::new();

    for f in module.block_ops(module.module_block()) {
        if module.op(f).name != func_name || module.op(f).regions.is_empty() {
            continue;
        }
        for op in ops_under(module, f) {
            if covered_ops.contains(&op) {
                continue;
            }
            let op_name = module.get_string(module.op(op).name);
            if !matches!(op_name, "scf.for" | "affine.for" | "scf.while") {
                continue;
            }
            let body_ops = ops_under(module, op);
            if body_ops.len() > MAX_VERSIONED_LOOP_OPS {
                continue;
            }

            // Collect candidate loop-invariant (vt_val, trait_name) pairs used by a `dyn.call` inside `op`.
            let mut candidates: Vec<(ValueId, String)> = Vec::new();
            for &inner in &body_ops {
                if module.op(inner).name != dyn_call_name {
                    continue;
                }
                let Some(vt_u) = module.op(inner).operands.get(1) else {
                    continue;
                };
                if is_defined_inside(module, vt_u.value, op) {
                    continue;
                }
                let Some(tr) = trait_of(ctx, module, inner) else {
                    continue;
                };
                if !small_traits.contains_key(tr) {
                    continue;
                }
                if !candidates
                    .iter()
                    .any(|(v, t)| *v == vt_u.value && t == tr)
                {
                    candidates.push((vt_u.value, tr.to_owned()));
                }
            }

            // Pick the first candidate whose `dyn.call` & `dyn.slot_word` ops all resolve cleanly
            // across all live vtables (and actually dispatch to > 1 distinct callee).
            'cand: for (vt_val, tr) in candidates {
                let vt_indices = &small_traits[&tr];
                let mut call_slots: Vec<(u32, OpId)> = Vec::new();
                let mut word_slots: Vec<u32> = Vec::new();
                for &inner in &body_ops {
                    let n = module.op(inner).name;
                    if n == dyn_call_name
                        && module.op(inner).operands.get(1).is_some_and(|u| u.value == vt_val)
                        && trait_of(ctx, module, inner) == Some(tr.as_str())
                    {
                        let Some(slot) = slot_of(ctx, module, inner) else {
                            continue 'cand;
                        };
                        call_slots.push((slot, inner));
                    } else if n == dyn_slot_name
                        && module.op(inner).operands.first().is_some_and(|u| u.value == vt_val)
                        && trait_of(ctx, module, inner) == Some(tr.as_str())
                    {
                        let Some(&(res_val, _)) = module.op(inner).results.first() else {
                            continue 'cand;
                        };
                        if !matches!(ctx.get_type(module.value(res_val).ty), Some(Type::Index)) {
                            continue 'cand;
                        }
                        let Some(slot) = slot_of(ctx, module, inner) else {
                            continue 'cand;
                        };
                        if !word_slots.contains(&slot) {
                            word_slots.push(slot);
                        }
                    }
                }
                if call_slots.is_empty() {
                    continue;
                }

                let mut targets: Vec<LoopTargetSpec> = Vec::with_capacity(vt_indices.len());
                for &vi in vt_indices {
                    let vt = &info.vtables[vi];
                    let mut call_map: Vec<(u32, IdentifierId)> = Vec::new();
                    for &(slot, call_op) in &call_slots {
                        let Some(byte_off) = (slot as usize).checked_mul(pw) else {
                            continue 'cand;
                        };
                        let Some((_, callee_name, addend)) =
                            vt.relocs.iter().find(|(off, _, _)| *off == byte_off)
                        else {
                            continue 'cand;
                        };
                        if *addend != 0 {
                            continue 'cand;
                        }
                        let callee_sym = module.intern_ident(callee_name);
                        let Some(&callee_op) = info.funcs_by_name.get(&callee_sym) else {
                            continue 'cand;
                        };
                        if !callee_matches_dyn_call(module, ctx, callee_op, call_op) {
                            continue 'cand;
                        }
                        if !call_map.iter().any(|(s, _)| *s == slot) {
                            call_map.push((slot, callee_sym));
                        }
                    }
                    let mut word_map: Vec<(u32, u64)> = Vec::new();
                    for &slot in &word_slots {
                        let Some(byte_off) = (slot as usize).checked_mul(pw) else {
                            continue 'cand;
                        };
                        let has_reloc = vt
                            .relocs
                            .iter()
                            .any(|(off, _, _)| *off < byte_off + pw && byte_off < *off + pw);
                        if byte_off + pw > vt.bytes.len() || has_reloc {
                            continue 'cand;
                        }
                        let word =
                            crate::vm::memory::get_uint(&vt.bytes[byte_off..byte_off + pw], le);
                        let Ok(val) = u64::try_from(word) else {
                            continue 'cand;
                        };
                        word_map.push((slot, val));
                    }
                    targets.push(LoopTargetSpec {
                        vt_sym: vt.sym,
                        call_map,
                        word_map,
                    });
                }

                // Skip versioning if every call slot maps to the exact same callee across all targets
                // (Phase 1/2 folds those directly without cloning the loop).
                let all_calls_same = targets[0].call_map.iter().all(|&(slot, callee0)| {
                    targets.iter().all(|t| {
                        t.call_map
                            .iter()
                            .any(|&(s, c)| s == slot && c == callee0)
                    })
                });
                if all_calls_same {
                    continue;
                }

                for inner in body_ops {
                    covered_ops.insert(inner);
                }
                plans.push(LoopVersionPlan {
                    loop_op: op,
                    vt_val,
                    trait_name: tr,
                    targets,
                });
                break;
            }
        }
    }

    plans
}

fn apply_loop_versioning(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    plan: &LoopVersionPlan,
    ptr_ty: TypeId,
    int_ptr_ty: TypeId,
    i1_ty: TypeId,
    eq_pred: crate::parser::ir::ids::AttrId,
) -> bool {
    let loop_op = plan.loop_op;
    let loc = ed.module().op(loop_op).loc;
    let old_results: SmallVec<[ValueId; 4]> = ed
        .module()
        .op(loop_op)
        .results
        .iter()
        .map(|&(v, _)| v)
        .collect();
    let res_tys: SmallVec<[TypeId; 4]> = old_results
        .iter()
        .map(|&v| ed.module().value(v).ty)
        .collect();

    // Clone `k` detached copies of `loop_op` BEFORE mutating or erasing `loop_op`.
    let k = plan.targets.len();
    let mut clones: Vec<OpId> = Vec::with_capacity(k);
    for _ in 0..k {
        let clone = {
            let (module, _, _) = ed.parts();
            copy_detached(module, ctx, loop_op, &Bindings::default())
        };
        let Some(c) = clone else {
            return false;
        };
        clones.push(c);
    }

    ed.set_loc(loc);

    let orig_block = ed.module().op(loop_op).parent;
    let parent_region = ed.module().block(orig_block).parent;
    let parent_owner = ed.module().region(parent_region).parent;
    let can_split_cfg = matches!(
        ed.module().get_string(ed.module().op(parent_owner).name),
        "func.func" | "scf.execute_region"
    );

    let (region, check_entry, cont_block, use_yield) = if can_split_cfg {
        let cont = ed.split_block(loop_op);
        for (&old_r, &rty) in old_results.iter().zip(res_tys.iter()) {
            let barg = ed.add_block_arg(cont, rty);
            ed.replace_all_uses(old_r, barg);
        }
        ed.erase_op(loop_op);
        (parent_region, orig_block, Some(cont), false)
    } else {
        let exec_op = ed.create_op_at(
            ctx,
            Place::Before(loop_op),
            "scf.execute_region",
            &[],
            &res_tys,
            &[],
            &[],
        );
        let exec_results: SmallVec<[ValueId; 4]> = ed
            .module()
            .op(exec_op)
            .results
            .iter()
            .map(|&(v, _)| v)
            .collect();
        let exec_region = {
            let (module, _, _) = ed.parts();
            let r = module.add_region(Region {
                blocks: SmallVec::new(),
                kind: RegionKind::SsaCfg,
                parent: exec_op,
                params: Vec::new(),
                ret_span: TokenSpanIndex::INVALID,
            });
            module.op_mut(exec_op).regions.push(r);
            r
        };
        let entry_blk = ed.create_block(exec_region, None, &[]);
        for (&old_r, &new_r) in old_results.iter().zip(exec_results.iter()) {
            ed.replace_all_uses(old_r, new_r);
        }
        ed.erase_op(loop_op);
        (exec_region, entry_blk, None, true)
    };

    let vt_int_op = ed.create_op_at(
        ctx,
        Place::End(check_entry),
        "llvm.ptrtoint",
        &[plan.vt_val],
        &[int_ptr_ty],
        &[],
        &[],
    );
    let vt_int = ed.module().op(vt_int_op).results[0].0;

    let mut arms: Vec<BlockId> = Vec::with_capacity(k);
    let mut anchor = check_entry;
    for _ in 0..k {
        let arm = ed.create_block(region, Some(anchor), &[]);
        arms.push(arm);
        anchor = arm;
    }
    let mut check_blocks: Vec<BlockId> = Vec::with_capacity(k - 1);
    check_blocks.push(check_entry);
    for _ in 1..(k - 1) {
        let chk = ed.create_block(region, Some(anchor), &[]);
        check_blocks.push(chk);
        anchor = chk;
    }

    for i in 0..(k - 1) {
        let chk = check_blocks[i];
        let vt_sym = plan.targets[i].vt_sym;
        let sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
            smallvec::smallvec![vt_sym],
            TokenSpanIndex::INVALID,
        ));
        let addr_op = ed.create_op_at(
            ctx,
            Place::End(chk),
            "llvm.mlir.addressof",
            &[],
            &[ptr_ty],
            &[("global_name", sym_attr)],
            &[],
        );
        let addr = ed.module().op(addr_op).results[0].0;
        let addr_int_op = ed.create_op_at(
            ctx,
            Place::End(chk),
            "llvm.ptrtoint",
            &[addr],
            &[int_ptr_ty],
            &[],
            &[],
        );
        let addr_int = ed.module().op(addr_int_op).results[0].0;
        let cmp_op = ed.create_op_at(
            ctx,
            Place::End(chk),
            "arith.cmpi",
            &[vt_int, addr_int],
            &[i1_ty],
            &[("predicate", eq_pred)],
            &[],
        );
        let cmp = ed.module().op(cmp_op).results[0].0;
        let else_target = if i + 1 < k - 1 {
            check_blocks[i + 1]
        } else {
            arms[k - 1]
        };
        ed.create_op_at(
            ctx,
            Place::End(chk),
            "cf.cond_br",
            &[cmp],
            &[],
            &[],
            &[(arms[i], &[]), (else_target, &[])],
        );
    }

    let dyn_call_name = ed.module().intern_string("dyn.call");
    let dyn_slot_name = ed.module().intern_string("dyn.slot_word");

    for (i, clone) in clones.into_iter().enumerate() {
        let arm = arms[i];
        {
            let (module, uses, _) = ed.parts();
            module.append_op(arm, clone);
            uses.add_tree(module, clone);
        }
        super::inline::rename_values(ed, clone);

        // Specialize every `dyn.call` & `dyn.slot_word` on `plan.vt_val` inside `clone`.
        let target_spec = &plan.targets[i];
        let inner_ops = ops_under(ed.module(), clone);
        for inner in inner_ops {
            if !ed.module().ops.contains(inner) {
                continue;
            }
            let op_name = ed.module().op(inner).name;
            if op_name == dyn_call_name
                && ed
                    .module()
                    .op(inner)
                    .operands
                    .get(1)
                    .is_some_and(|u| u.value == plan.vt_val)
                && trait_of(ctx, ed.module(), inner) == Some(plan.trait_name.as_str())
                && let Some(slot) = slot_of(ctx, ed.module(), inner)
                && let Some(&(_, callee_sym)) =
                    target_spec.call_map.iter().find(|(s, _)| *s == slot)
            {
                let data = ed.module().op(inner);
                let inner_loc = data.loc;
                let mut call_args: SmallVec<[ValueId; 8]> =
                    SmallVec::with_capacity(data.operands.len() - 1);
                call_args.push(data.operands[0].value);
                for u in &data.operands[2..] {
                    call_args.push(u.value);
                }
                let inner_old_res: SmallVec<[ValueId; 2]> =
                    data.results.iter().map(|&(v, _)| v).collect();
                let inner_res_tys: SmallVec<[TypeId; 2]> = inner_old_res
                    .iter()
                    .map(|&v| ed.module().value(v).ty)
                    .collect();
                let callee_attr = ctx.intern_attr(AttrValue::SymbolRef(
                    smallvec::smallvec![callee_sym],
                    TokenSpanIndex::INVALID,
                ));
                ed.set_loc(inner_loc);
                let new_call = ed.create_op_before(
                    ctx,
                    inner,
                    "func.call",
                    &call_args,
                    &inner_res_tys,
                    &[("callee", callee_attr)],
                );
                let new_res: SmallVec<[ValueId; 2]> = ed
                    .module()
                    .op(new_call)
                    .results
                    .iter()
                    .map(|&(v, _)| v)
                    .collect();
                for (&o, &n) in inner_old_res.iter().zip(new_res.iter()) {
                    ed.replace_all_uses(o, n);
                }
                ed.erase_op(inner);
            } else if op_name == dyn_slot_name
                && ed
                    .module()
                    .op(inner)
                    .operands
                    .first()
                    .is_some_and(|u| u.value == plan.vt_val)
                && trait_of(ctx, ed.module(), inner) == Some(plan.trait_name.as_str())
                && let Some(slot) = slot_of(ctx, ed.module(), inner)
                && let Some(&(_, word)) = target_spec.word_map.iter().find(|(s, _)| *s == slot)
                && let Some(&(old_res, _)) = ed.module().op(inner).results.first()
            {
                let res_ty = ed.module().value(old_res).ty;
                let inner_loc = ed.module().op(inner).loc;
                let int_id = ed.module().intern_int(i128::from(word));
                let val_attr = ctx.intern_attr(AttrValue::Typed {
                    value: ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID)),
                    ty: res_ty,
                    span: TokenSpanIndex::INVALID,
                });
                ed.set_loc(inner_loc);
                let c_op = ed.create_op_before(
                    ctx,
                    inner,
                    "arith.constant",
                    &[],
                    &[res_ty],
                    &[("value", val_attr)],
                );
                let c_val = ed.module().op(c_op).results[0].0;
                ed.replace_all_uses(old_res, c_val);
                ed.erase_op(inner);
            }
        }

        let clone_res: SmallVec<[ValueId; 4]> = ed
            .module()
            .op(clone)
            .results
            .iter()
            .map(|&(v, _)| v)
            .collect();
        ed.set_loc(loc);
        if use_yield {
            ed.create_op_at(
                ctx,
                Place::End(arm),
                "scf.yield",
                &clone_res,
                &[],
                &[],
                &[],
            );
        } else if let Some(cont) = cont_block {
            ed.create_op_at(
                ctx,
                Place::End(arm),
                "cf.br",
                &[],
                &[],
                &[],
                &[(cont, &clone_res)],
            );
        }
    }

    true
}

fn is_op_in_loop(
    module: &Module,
    op: OpId,
    func: OpId,
    cfg_loops: &mut AHashMap<OpId, AHashSet<BlockId>>,
) -> bool {
    let mut cur = op;
    loop {
        let blk = module.op(cur).parent;
        if !blk.is_valid() {
            return false;
        }
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            return false;
        }
        let owner = module.region(reg).parent;
        if !owner.is_valid() {
            return false;
        }
        match module.get_string(module.op(owner).name) {
            "scf.for" | "affine.for" | "scf.while" | "scf.parallel" | "scf.forall" => return true,
            "func.func" => {
                if owner == func {
                    return cfg_loops
                        .entry(func)
                        .or_insert_with(|| cfg_loop_blocks(module, func))
                        .contains(&blk);
                }
                return false;
            }
            _ => cur = owner,
        }
    }
}

fn cfg_loop_blocks(module: &Module, func: OpId) -> AHashSet<BlockId> {
    let mut result = AHashSet::new();
    let Some(&region) = module.op(func).regions.first() else {
        return result;
    };
    let blocks = &module.region(region).blocks;
    let mut seen = AHashSet::new();
    let mut stack = Vec::new();
    for &start in blocks {
        seen.clear();
        stack.clear();
        let tail = module.block_tail(start);
        if !tail.is_valid() {
            continue;
        }
        for s in &module.op(tail).successors {
            if seen.insert(s.block) {
                stack.push(s.block);
            }
        }
        while let Some(b) = stack.pop() {
            if b == start {
                result.insert(start);
                break;
            }
            let t = module.block_tail(b);
            if t.is_valid() {
                for s in &module.op(t).successors {
                    if seen.insert(s.block) {
                        stack.push(s.block);
                    }
                }
            }
        }
    }
    result
}

#[allow(clippy::type_complexity)]
fn plan_speculate_devirt(
    module: &Module,
    ctx: &Context,
    max_targets: usize,
    loops_only: bool,
) -> (
    Vec<(OpId, Vec<(IdentifierId, u64)>)>,
    Vec<(OpId, Vec<(IdentifierId, IdentifierId)>)>,
) {
    if max_targets < 2 {
        return (Vec::new(), Vec::new());
    }
    let dyn_call_name = module.intern_string("dyn.call");
    let dyn_slot_name = module.intern_string("dyn.slot_word");
    let func_name = module.intern_string("func.func");

    let has_dyn = module
        .ops
        .iter()
        .any(|(_, op)| op.parent.is_valid() && (op.name == dyn_call_name || op.name == dyn_slot_name));
    if !has_dyn {
        return (Vec::new(), Vec::new());
    }

    let info = analyze_vtables(module, ctx);
    if info.closed_world_traits.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let live = reachable_vtables(module, ctx, &info);
    let mut small_traits: AHashMap<String, Vec<usize>> = AHashMap::new();
    for tr in &info.closed_world_traits {
        let live_for_tr: Vec<usize> = info.by_trait[tr]
            .iter()
            .copied()
            .filter(|vi| live.contains(vi))
            .collect();
        if (2..=max_targets).contains(&live_for_tr.len()) {
            small_traits.insert(tr.clone(), live_for_tr);
        }
    }
    if small_traits.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let pw = module.target.pointer_width() as usize / 8;
    let le = module.target.is_little_endian();
    let mut word_plans = Vec::new();
    let mut call_plans = Vec::new();
    let mut cfg_loops: AHashMap<OpId, AHashSet<BlockId>> = AHashMap::new();

    for f in module.block_ops(module.module_block()) {
        if module.op(f).name != func_name || module.op(f).regions.is_empty() {
            continue;
        }
        for op in ops_under(module, f) {
            let name = module.op(op).name;
            if name != dyn_call_name && name != dyn_slot_name {
                continue;
            }
            if loops_only && !is_op_in_loop(module, op, f, &mut cfg_loops) {
                continue;
            }
            let Some(tr) = trait_of(ctx, module, op) else {
                continue;
            };
            let Some(vt_indices) = small_traits.get(tr) else {
                continue;
            };
            let Some(slot) = slot_of(ctx, module, op) else {
                continue;
            };
            let Some(byte_off) = (slot as usize).checked_mul(pw) else {
                continue;
            };
            if name == dyn_slot_name {
                let Some(&(res_val, _)) = module.op(op).results.first() else {
                    continue;
                };
                if !matches!(ctx.get_type(module.value(res_val).ty), Some(Type::Index)) {
                    continue;
                }
                let mut entries = Vec::with_capacity(vt_indices.len());
                let mut ok = true;
                for &vi in vt_indices {
                    let vt = &info.vtables[vi];
                    let has_reloc = vt
                        .relocs
                        .iter()
                        .any(|(off, _, _)| *off < byte_off + pw && byte_off < *off + pw);
                    if byte_off + pw > vt.bytes.len() || has_reloc {
                        ok = false;
                        break;
                    }
                    let word = crate::vm::memory::get_uint(&vt.bytes[byte_off..byte_off + pw], le);
                    let Ok(val) = u64::try_from(word) else {
                        ok = false;
                        break;
                    };
                    entries.push((vt.sym, val));
                }
                if ok {
                    word_plans.push((op, entries));
                }
            } else {
                let blk = module.op(op).parent;
                let reg = module.block(blk).parent;
                let owner_name = module.get_string(module.op(module.region(reg).parent).name);
                if !matches!(
                    owner_name,
                    "func.func"
                        | "scf.execute_region"
                        | "scf.for"
                        | "affine.for"
                        | "scf.while"
                        | "scf.index_switch"
                        | "scf.parallel"
                        | "scf.forall"
                ) {
                    continue;
                }
                let mut entries = Vec::with_capacity(vt_indices.len());
                let mut ok = true;
                for &vi in vt_indices {
                    let vt = &info.vtables[vi];
                    let Some((_, callee_name, addend)) =
                        vt.relocs.iter().find(|(off, _, _)| *off == byte_off)
                    else {
                        ok = false;
                        break;
                    };
                    if *addend != 0 {
                        ok = false;
                        break;
                    }
                    let callee_sym = module.intern_ident(callee_name);
                    let Some(&callee_op) = info.funcs_by_name.get(&callee_sym) else {
                        ok = false;
                        break;
                    };
                    if !callee_matches_dyn_call(module, ctx, callee_op, op) {
                        ok = false;
                        break;
                    }
                    entries.push((vt.sym, callee_sym));
                }
                if ok {
                    call_plans.push((op, entries));
                }
            }
        }
    }

    (word_plans, call_plans)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::{OPT, register_standard},
        },
        testing::convert::run,
        vm::{Value, Vm},
    };

    fn run_passes(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "source failed to convert:\n{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("valid pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "passes failed:\n{}\n{text}", capture.take());
        text
    }

    fn vtable_bytes(words: &[u64]) -> String {
        let bytes: Vec<String> = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .map(|b| (b as i8).to_string())
            .collect();
        format!("dense<[{}]> : tensor<{}xi8>", bytes.join(", "), bytes.len())
    }

    #[test]
    fn dyn_ops_parse_dump_verify_and_run_in_vm() {
        let vt = vtable_bytes(&[16, 8, 0]);
        let src = format!(
            "func.func private @add_thunk(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %v = llvm.load %d : !llvm.ptr -> i64\n\
               %r = arith.addi %v, %x : i64\n\
               func.return %r : i64\n\
             }}\n\
             llvm.mlir.global private constant @vt({vt}) {{relocs = [{{offset = 16 : i64, symbol = @add_thunk, addend = 0 : i64}}], vtable_trait = \"Adder\"}} : array<24xi8>\n\
             func.func @main() -> i64 {{\n\
               %one = arith.constant 1 : i64\n\
               %p = llvm.alloca %one x i64 : (i64) -> !llvm.ptr\n\
               %ten = arith.constant 10 : i64\n\
               llvm.store %ten, %p : i64, !llvm.ptr\n\
               %vt = llvm.mlir.addressof @vt : !llvm.ptr\n\
               %sz = dyn.slot_word %vt, \"Adder\"[0] : index\n\
               %szi = arith.index_cast %sz : index to i64\n\
               %five = arith.constant 5 : i64\n\
               %sum = dyn.call %p, %vt, \"Adder\"[2](%five) : (i64) -> i64\n\
               %out = arith.addi %sum, %szi : i64\n\
               func.return %out : i64\n\
             }}"
        );
        // Round-trip syntax & verify
        let dumped = run_passes(&src, "verify-structure, verify-types");
        assert!(dumped.contains("dyn.slot_word"), "{dumped}");
        assert!(dumped.contains("dyn.call"), "{dumped}");
        let dumped2 = run_passes(&dumped, "verify-structure, verify-types");
        assert_eq!(dumped, dumped2);

        // Execute in VM via normal VM lowering
        let vm = Vm::new();
        vm.add_source(&src).unwrap();
        assert_eq!(vm.call("main", &[]).unwrap(), Value::Int(31));

        // Execute in VM after full OPT + lower-dyn
        let opt = run_passes(&src, &format!("{OPT}, lower-dyn, verify-structure, verify-types"));
        assert!(!opt.contains("dyn.call"), "devirtualized:\n{opt}");
        assert!(!opt.contains("dyn.slot_word"), "folded:\n{opt}");
        assert!(!opt.contains("@vt"), "dead vtable removed:\n{opt}");
        assert!(!opt.contains("@add_thunk"), "inlined & removed:\n{opt}");
        let vm2 = Vm::new();
        vm2.add_source(&opt).unwrap();
        assert_eq!(vm2.call("main", &[]).unwrap(), Value::Int(31));
    }

    #[test]
    fn local_devirt_traces_through_wrapper_functions_and_structs() {
        let vt = vtable_bytes(&[8, 8, 0]);
        let src = format!(
            "func.func private @mul2(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %r = arith.addi %x, %x : i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func private @from_dyn(%data: !llvm.ptr) -> struct<data: !llvm.ptr, vtable: !llvm.ptr> {{\n\
               %vt = llvm.mlir.addressof @vt : !llvm.ptr\n\
               %s = struct.make %data, %vt : struct<data: !llvm.ptr, vtable: !llvm.ptr>\n\
               func.return %s : struct<data: !llvm.ptr, vtable: !llvm.ptr>\n\
             }}\n\
             func.func private @dyn_vtable(%s: struct<data: !llvm.ptr, vtable: !llvm.ptr>) -> !llvm.ptr {{\n\
               %vt = struct.extract %s, vtable : struct<data: !llvm.ptr, vtable: !llvm.ptr>\n\
               func.return %vt : !llvm.ptr\n\
             }}\n\
             func.func private @dyn_data(%s: struct<data: !llvm.ptr, vtable: !llvm.ptr>) -> !llvm.ptr {{\n\
               %d = struct.extract %s, data : struct<data: !llvm.ptr, vtable: !llvm.ptr>\n\
               func.return %d : !llvm.ptr\n\
             }}\n\
             llvm.mlir.global private constant @vt({vt}) {{relocs = [{{offset = 16 : i64, symbol = @mul2, addend = 0 : i64}}], vtable_trait = \"Op\"}} : array<24xi8>\n\
             func.func @main(%x: i64) -> i64 {{\n\
               %z = llvm.mlir.zero : !llvm.ptr\n\
               %h = func.call @from_dyn(%z) : (!llvm.ptr) -> struct<data: !llvm.ptr, vtable: !llvm.ptr>\n\
               %d = func.call @dyn_data(%h) : (struct<data: !llvm.ptr, vtable: !llvm.ptr>) -> !llvm.ptr\n\
               %v = func.call @dyn_vtable(%h) : (struct<data: !llvm.ptr, vtable: !llvm.ptr>) -> !llvm.ptr\n\
               %r = dyn.call %d, %v, \"Op\"[2](%x) : (i64) -> i64\n\
               func.return %r : i64\n\
             }}"
        );
        // Even devirtualize-local (no RTA, no inline yet!) resolves through from_dyn + dyn_vtable.
        let text = run_passes(&src, "devirtualize-local, verify-structure, verify-types");
        assert!(!text.contains("dyn.call"), "{text}");
        assert!(text.contains("func.call @mul2"), "{text}");

        let vm = Vm::new();
        vm.add_source(&text).unwrap();
        assert_eq!(vm.call("main", &[Value::Int(21)]).unwrap(), Value::Int(42));
    }

    #[test]
    fn whole_program_single_implementor_rta_devirtualizes_opaque_dispatch() {
        let vt_live = vtable_bytes(&[8, 8, 0]);
        let vt_dead = vtable_bytes(&[16, 8, 0]);
        let src = format!(
            "func.func private @live_fn(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %c = arith.constant 10 : i64\n\
               %r = arith.addi %x, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func private @dead_fn(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %c = arith.constant 99 : i64\n\
               %r = arith.addi %x, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             llvm.mlir.global private constant @vt_live({vt_live}) {{relocs = [{{offset = 16 : i64, symbol = @live_fn, addend = 0 : i64}}], vtable_trait = \"Worker\"}} : array<24xi8>\n\
             llvm.mlir.global private constant @vt_dead({vt_dead}) {{relocs = [{{offset = 16 : i64, symbol = @dead_fn, addend = 0 : i64}}], vtable_trait = \"Worker\"}} : array<24xi8>\n\
             func.func @dispatch(%d: !llvm.ptr, %vt: !llvm.ptr, %x: i64) -> i64 {{\n\
               %sz = dyn.slot_word %vt, \"Worker\"[0] : index\n\
               %szi = arith.index_cast %sz : index to i64\n\
               %r = dyn.call %d, %vt, \"Worker\"[2](%x) : (i64) -> i64\n\
               %out = arith.addi %r, %szi : i64\n\
               func.return %out : i64\n\
             }}\n\
             func.func @main(%x: i64) -> i64 {{\n\
               %z = llvm.mlir.zero : !llvm.ptr\n\
               %vt = llvm.mlir.addressof @vt_live : !llvm.ptr\n\
               %r = func.call @dispatch(%z, %vt, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64\n\
               func.return %r : i64\n\
             }}"
        );
        // `devirtualize-local` leaves opaque @dispatch virtual (safe for libraries).
        let local = run_passes(&src, "devirtualize-local, verify-structure, verify-types");
        assert!(local.contains("dyn.call"), "{local}");

        // Closed-world `devirtualize` + `symbol-dce` sees only `@vt_live` is reachable,
        // devirtualizes @dispatch, folds `size = 8`, and deletes both `@vt_dead` and `@dead_fn`.
        let rta = run_passes(&src, "devirtualize, symbol-dce, verify-structure, verify-types");
        assert!(!rta.contains("dyn.call"), "{rta}");
        assert!(!rta.contains("dyn.slot_word"), "{rta}");
        assert!(rta.contains("func.call @live_fn"), "{rta}");
        assert!(!rta.contains("@vt_dead"), "{rta}");
        assert!(!rta.contains("@dead_fn"), "{rta}");

        let vm = Vm::new();
        vm.add_source(&rta).unwrap();
        assert_eq!(vm.call("main", &[Value::Int(5)]).unwrap(), Value::Int(23));
    }

    #[test]
    fn compact_vtables_prunes_unused_header_field_and_method_slots() {
        // 5 slots: [0]=size, [1]=align, [2]=used_m, [3]=unused_m, [4]=unused_field_off
        let vt_a = vtable_bytes(&[8, 8, 0, 0, 4]);
        let vt_b = vtable_bytes(&[16, 8, 0, 0, 8]);
        let src = format!(
            "func.func private @used_a(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %c = arith.constant 1 : i64\n\
               %r = arith.addi %x, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func private @unused_a(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               func.return %x : i64\n\
             }}\n\
             func.func private @used_b(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %c = arith.constant 2 : i64\n\
               %r = arith.muli %x, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func private @unused_b(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               func.return %x : i64\n\
             }}\n\
             llvm.mlir.global private constant @vt_a({vt_a}) {{relocs = [{{offset = 16 : i64, symbol = @used_a, addend = 0 : i64}}, {{offset = 24 : i64, symbol = @unused_a, addend = 0 : i64}}], vtable_trait = \"Poly\"}} : array<40xi8>\n\
             llvm.mlir.global private constant @vt_b({vt_b}) {{relocs = [{{offset = 16 : i64, symbol = @used_b, addend = 0 : i64}}, {{offset = 24 : i64, symbol = @unused_b, addend = 0 : i64}}], vtable_trait = \"Poly\"}} : array<40xi8>\n\
             func.func @call_poly(%pick: i1, %x: i64) -> i64 {{\n\
               %z = llvm.mlir.zero : !llvm.ptr\n\
               %a = llvm.mlir.addressof @vt_a : !llvm.ptr\n\
               %b = llvm.mlir.addressof @vt_b : !llvm.ptr\n\
               %vt = arith.select %pick, %a, %b : !llvm.ptr\n\
               %r = dyn.call %z, %vt, \"Poly\"[2](%x) : (i64) -> i64\n\
               func.return %r : i64\n\
             }}"
        );
        let text = run_passes(
            &src,
            "devirtualize, compact-vtables, symbol-dce, verify-structure, verify-types",
        );
        // Both vtables compacted from 40 bytes (5 slots) to 8 bytes (1 slot), slot 2 -> slot 0!
        assert!(text.contains("array<8xi8>"), "compacted to 8 bytes:\n{text}");
        assert!(!text.contains("array<40xi8>"), "{text}");
        assert!(text.contains("\"Poly\"[0]"), "remapped slot 2 -> 0:\n{text}");
        assert!(!text.contains("@unused_a"), "dead method a removed:\n{text}");
        assert!(!text.contains("@unused_b"), "dead method b removed:\n{text}");
        assert!(text.contains("@used_a") && text.contains("@used_b"), "{text}");

        // Verify compacted vtables run identically on the VM!
        let vm = Vm::new();
        vm.add_source(&text).unwrap();
        assert_eq!(vm.call("call_poly", &[Value::Int(1), Value::Int(10)]).unwrap(), Value::Int(11));
        assert_eq!(vm.call("call_poly", &[Value::Int(0), Value::Int(10)]).unwrap(), Value::Int(20));
    }

    #[test]
    fn escaping_or_external_vtable_skips_rta_and_compaction_soundly() {
        let vt = vtable_bytes(&[8, 8, 0, 0]);
        let src = format!(
            "func.func private @m0(%d: !llvm.ptr) -> i64 {{\n\
               %c = arith.constant 7 : i64\n\
               func.return %c : i64\n\
             }}\n\
             func.func private @m1(%d: !llvm.ptr) -> i64 {{\n\
               %c = arith.constant 9 : i64\n\
               func.return %c : i64\n\
             }}\n\
             llvm.mlir.global external constant @vt_ext({vt}) {{relocs = [{{offset = 16 : i64, symbol = @m0, addend = 0 : i64}}, {{offset = 24 : i64, symbol = @m1, addend = 0 : i64}}], vtable_trait = \"Open\"}} : array<32xi8>\n\
             func.func @dispatch(%d: !llvm.ptr, %vt: !llvm.ptr) -> i64 {{\n\
               %r = dyn.call %d, %vt, \"Open\"[2]() : () -> i64\n\
               func.return %r : i64\n\
             }}"
        );
        let text = run_passes(
            &src,
            "devirtualize, compact-vtables, symbol-dce, verify-structure, verify-types",
        );
        // External vtable must NOT be compacted or RTA-assumed!
        assert!(text.contains("array<32xi8>"), "{text}");
        assert!(text.contains("dyn.call"), "{text}");
        assert!(text.contains("@m1"), "{text}");
    }

    #[test]
    fn dedup_vtables_folds_identical_thunks_and_merges_vtables_enabling_devirt() {
        let vt_bytes = vtable_bytes(&[8, 8, 0]);
        let src = format!(
            "func.func private @thunk_a(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %k1 = arith.constant 5 : i64\n\
               %r1 = arith.addi %x, %k1 : i64\n\
               func.return %r1 : i64\n\
             }}\n\
             func.func private @thunk_b(%self: !llvm.ptr, %val: i64) -> i64 {{\n\
               %k2 = arith.constant 5 : i64\n\
               %r2 = arith.addi %val, %k2 : i64\n\
               func.return %r2 : i64\n\
             }}\n\
             llvm.mlir.global private constant @vt_a({vt_bytes}) {{relocs = [{{offset = 16 : i64, symbol = @thunk_a, addend = 0 : i64}}], vtable_trait = \"Same\"}} : array<24xi8>\n\
             llvm.mlir.global private constant @vt_b({vt_bytes}) {{relocs = [{{offset = 16 : i64, symbol = @thunk_b, addend = 0 : i64}}], vtable_trait = \"Same\"}} : array<24xi8>\n\
             func.func @dispatch(%pick: i1, %x: i64) -> i64 {{\n\
               %z = llvm.mlir.zero : !llvm.ptr\n\
               %a = llvm.mlir.addressof @vt_a : !llvm.ptr\n\
               %b = llvm.mlir.addressof @vt_b : !llvm.ptr\n\
               %vt = arith.select %pick, %a, %b : !llvm.ptr\n\
               %sz = dyn.slot_word %vt, \"Same\"[0] : index\n\
               %szi = arith.index_cast %sz : index to i64\n\
               %r = dyn.call %z, %vt, \"Same\"[2](%x) : (i64) -> i64\n\
               %out = arith.addi %r, %szi : i64\n\
               func.return %out : i64\n\
             }}"
        );
        // 1. dedup-vtables merges @thunk_b -> @thunk_a AND merges @vt_b -> @vt_a.
        // 2. Follow-up devirtualize sees only 1 live vtable -> eliminates dyn.call + dyn.slot_word.
        // 3. symbol-dce deletes @thunk_b, @vt_b, and even @vt_a!
        let text = run_passes(
            &src,
            "dedup-vtables, devirtualize, simplify, symbol-dce, verify-structure, verify-types",
        );
        assert!(!text.contains("dyn.call"), "{text}");
        assert!(!text.contains("dyn.slot_word"), "{text}");
        assert!(!text.contains("@thunk_b"), "duplicate thunk folded:\n{text}");
        assert!(!text.contains("@vt_b"), "duplicate vtable merged:\n{text}");
        assert!(text.contains("func.call @thunk_a"), "{text}");

        let vm = Vm::new();
        vm.add_source(&text).unwrap();
        assert_eq!(vm.call("dispatch", &[Value::Int(1), Value::Int(10)]).unwrap(), Value::Int(23));
        assert_eq!(vm.call("dispatch", &[Value::Int(0), Value::Int(10)]).unwrap(), Value::Int(23));
    }

    #[test]
    fn speculate_devirt_turns_2_and_3_target_dyn_ops_into_guarded_direct_calls_and_selects() {
        // 2-target polymorphic trait: align (slot 1) is shared (= 8), size (slot 0) differs (8 vs 16).
        let vt_a = vtable_bytes(&[8, 8, 0]);
        let vt_b = vtable_bytes(&[16, 8, 0]);
        let src2 = format!(
            "func.func private @fn_a(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %c = arith.constant 1 : i64\n\
               %r = arith.addi %x, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func private @fn_b(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
               %c = arith.constant 3 : i64\n\
               %r = arith.muli %x, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             llvm.mlir.global private constant @vt_a({vt_a}) {{relocs = [{{offset = 16 : i64, symbol = @fn_a, addend = 0 : i64}}], vtable_trait = \"Two\"}} : array<24xi8>\n\
             llvm.mlir.global private constant @vt_b({vt_b}) {{relocs = [{{offset = 16 : i64, symbol = @fn_b, addend = 0 : i64}}], vtable_trait = \"Two\"}} : array<24xi8>\n\
             func.func @run2(%pick: i1, %x: i64) -> i64 {{\n\
               %z = llvm.mlir.zero : !llvm.ptr\n\
               %a = llvm.mlir.addressof @vt_a : !llvm.ptr\n\
               %b = llvm.mlir.addressof @vt_b : !llvm.ptr\n\
               %vt = arith.select %pick, %a, %b : !llvm.ptr\n\
               %sz = dyn.slot_word %vt, \"Two\"[0] : index\n\
               %al = dyn.slot_word %vt, \"Two\"[1] : index\n\
               %meta = arith.addi %sz, %al : index\n\
               %mi = arith.index_cast %meta : index to i64\n\
               %r = dyn.call %z, %vt, \"Two\"[2](%x) : (i64) -> i64\n\
               %out = arith.addi %r, %mi : i64\n\
               func.return %out : i64\n\
             }}"
        );
        let text2 = run_passes(
            &src2,
            "speculate-devirt, verify-structure, verify-types",
        );
        assert!(!text2.contains("dyn.call"), "{text2}");
        assert!(!text2.contains("dyn.slot_word"), "{text2}");
        assert!(text2.contains("cf.cond_br"), "{text2}");
        assert!(text2.contains("func.call @fn_a") && text2.contains("func.call @fn_b"), "{text2}");

        // After inlining + cleanup, even the direct calls vanish!
        let inlined2 = run_passes(
            &src2,
            "speculate-devirt, inline, simplify-cfg, simplify, symbol-dce, verify-structure, verify-types",
        );
        assert!(!inlined2.contains("func.call @fn_a") && !inlined2.contains("func.call @fn_b"), "{inlined2}");

        let vm = Vm::new();
        vm.add_source(&inlined2).unwrap();
        // pick=1 -> fn_a(10)=11 + (8+8)=16 => 27
        assert_eq!(vm.call("run2", &[Value::Int(1), Value::Int(10)]).unwrap(), Value::Int(27));
        // pick=0 -> fn_b(10)=30 + (16+8)=24 => 54
        assert_eq!(vm.call("run2", &[Value::Int(0), Value::Int(10)]).unwrap(), Value::Int(54));

        // 3-target polymorphic trait: skipped by default `speculate-devirt` (max=2), handled by `speculate-devirt-3`.
        let vt_c = vtable_bytes(&[24, 8, 0]);
        let src3 = format!(
            "func.func private @f0(%d: !llvm.ptr, %x: i64) -> i64 {{ func.return %x : i64 }}\n\
             func.func private @f1(%d: !llvm.ptr, %x: i64) -> i64 {{ %c = arith.constant 10 : i64\n %r = arith.addi %x, %c : i64\n func.return %r : i64 }}\n\
             func.func private @f2(%d: !llvm.ptr, %x: i64) -> i64 {{ %c = arith.constant 100 : i64\n %r = arith.addi %x, %c : i64\n func.return %r : i64 }}\n\
             llvm.mlir.global private constant @vt0({vt_a}) {{relocs = [{{offset = 16 : i64, symbol = @f0, addend = 0 : i64}}], vtable_trait = \"Three\"}} : array<24xi8>\n\
             llvm.mlir.global private constant @vt1({vt_b}) {{relocs = [{{offset = 16 : i64, symbol = @f1, addend = 0 : i64}}], vtable_trait = \"Three\"}} : array<24xi8>\n\
             llvm.mlir.global private constant @vt2({vt_c}) {{relocs = [{{offset = 16 : i64, symbol = @f2, addend = 0 : i64}}], vtable_trait = \"Three\"}} : array<24xi8>\n\
             func.func @run3(%k: i64, %x: i64) -> i64 {{\n\
               %z = llvm.mlir.zero : !llvm.ptr\n\
               %v0 = llvm.mlir.addressof @vt0 : !llvm.ptr\n\
               %v1 = llvm.mlir.addressof @vt1 : !llvm.ptr\n\
               %v2 = llvm.mlir.addressof @vt2 : !llvm.ptr\n\
               %c0 = arith.constant 0 : i64\n\
               %c1 = arith.constant 1 : i64\n\
               %is0 = arith.cmpi eq, %k, %c0 : i64\n\
               %is1 = arith.cmpi eq, %k, %c1 : i64\n\
               %v12 = arith.select %is1, %v1, %v2 : !llvm.ptr\n\
               %vt = arith.select %is0, %v0, %v12 : !llvm.ptr\n\
               %sz = dyn.slot_word %vt, \"Three\"[0] : index\n\
               %szi = arith.index_cast %sz : index to i64\n\
               %r = dyn.call %z, %vt, \"Three\"[2](%x) : (i64) -> i64\n\
               %out = arith.addi %r, %szi : i64\n\
               func.return %out : i64\n\
             }}"
        );
        let skipped = run_passes(&src3, "speculate-devirt, verify-structure, verify-types");
        assert!(skipped.contains("dyn.call"), "max_targets=2 leaves 3-target trait virtual:\n{skipped}");

        let text3 = run_passes(&src3, "speculate-devirt-3, verify-structure, verify-types");
        assert!(!text3.contains("dyn.call") && !text3.contains("dyn.slot_word"), "{text3}");
        let vm3 = Vm::new();
        vm3.add_source(&text3).unwrap();
        assert_eq!(vm3.call("run3", &[Value::Int(0), Value::Int(5)]).unwrap(), Value::Int(13));
        assert_eq!(vm3.call("run3", &[Value::Int(1), Value::Int(5)]).unwrap(), Value::Int(31));
        assert_eq!(vm3.call("run3", &[Value::Int(2), Value::Int(5)]).unwrap(), Value::Int(129));
    }

    #[test]
    fn hot_loop_versions_invariant_vtable_and_inlines_virtual_calls_flat() {
        let vt_a = vtable_bytes(&[8, 8, 0]);
        let vt_b = vtable_bytes(&[16, 8, 0]);
        let src = format!(
            "func.func private @add_k(%d: !llvm.ptr, %acc: i64) -> i64 {{\n\
               %k = llvm.load %d : !llvm.ptr -> i64\n\
               %r = arith.addi %acc, %k : i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func private @add_2k(%d: !llvm.ptr, %acc: i64) -> i64 {{\n\
               %k = llvm.load %d : !llvm.ptr -> i64\n\
               %two = arith.constant 2 : i64\n\
               %k2 = arith.muli %k, %two : i64\n\
               %r = arith.addi %acc, %k2 : i64\n\
               func.return %r : i64\n\
             }}\n\
             llvm.mlir.global private constant @vt_a({vt_a}) {{relocs = [{{offset = 16 : i64, symbol = @add_k, addend = 0 : i64}}], vtable_trait = \"Acc\"}} : array<24xi8>\n\
             llvm.mlir.global private constant @vt_b({vt_b}) {{relocs = [{{offset = 16 : i64, symbol = @add_2k, addend = 0 : i64}}], vtable_trait = \"Acc\"}} : array<24xi8>\n\
             func.func @hot_sum(%d: !llvm.ptr, %vt: !llvm.ptr, %n: index) -> i64 {{\n\
               %c0 = arith.constant 0 : index\n\
               %c1 = arith.constant 1 : index\n\
               %z = arith.constant 0 : i64\n\
               %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {{\n\
                 %sz = dyn.slot_word %vt, \"Acc\"[0] : index\n\
                 %szi = arith.index_cast %sz : index to i64\n\
                 %v = dyn.call %d, %vt, \"Acc\"[2](%acc) : (i64) -> i64\n\
                 %next = arith.addi %v, %szi : i64\n\
                 scf.yield %next : i64\n\
               }}\n\
               func.return %res : i64\n\
             }}\n\
             func.func @cold_one(%d: !llvm.ptr, %vt: !llvm.ptr, %x: i64) -> i64 {{\n\
               %r = dyn.call %d, %vt, \"Acc\"[2](%x) : (i64) -> i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func @main(%pick: i1, %k: i64, %n: index) -> i64 {{\n\
               %one = arith.constant 1 : i64\n\
               %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr\n\
               llvm.store %k, %slot : i64, !llvm.ptr\n\
               %a = llvm.mlir.addressof @vt_a : !llvm.ptr\n\
               %b = llvm.mlir.addressof @vt_b : !llvm.ptr\n\
               %vt = arith.select %pick, %a, %b : !llvm.ptr\n\
               %r = func.call @hot_sum(%slot, %vt, %n) : (!llvm.ptr, !llvm.ptr, index) -> i64\n\
               func.return %r : i64\n\
             }}"
        );

        let out = run_passes(
            &src,
            "speculate-devirt-loops, inline, simplify-cfg, simplify, symbol-dce, verify-structure, verify-types",
        );
        let hot_fn = &out[out.find("@hot_sum").unwrap()..out.find("@cold_one").unwrap()];
        // Hot loop was versioned into 2 specialized `scf.for` loops with BOTH virtual callees inlined flat!
        assert_eq!(hot_fn.matches("scf.for").count(), 2, "two specialized hot loops:\n{hot_fn}");
        assert!(!hot_fn.contains("dyn.call"), "no dyn.call left in hot_sum:\n{hot_fn}");
        assert!(!hot_fn.contains("dyn.slot_word"), "no dyn.slot_word left in hot_sum:\n{hot_fn}");
        assert!(!hot_fn.contains("func.call"), "virtual callees inlined flat inside hot loops:\n{hot_fn}");
        // Cold straight-line `@cold_one` stays compact (still uses `dyn.call`).
        let cold_fn = &out[out.find("@cold_one").unwrap()..out.find("@main").unwrap()];
        assert!(cold_fn.contains("dyn.call"), "cold non-loop dispatch stays compact:\n{cold_fn}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap();
        // pick=1 (@vt_a): 5 * (3 + 8) = 55
        assert_eq!(vm.call("main", &[Value::Int(1), Value::Int(3), Value::Int(5)]).unwrap(), Value::Int(55));
        // pick=0 (@vt_b): 5 * (6 + 16) = 110
        assert_eq!(vm.call("main", &[Value::Int(0), Value::Int(3), Value::Int(5)]).unwrap(), Value::Int(110));
    }

    #[test]
    fn hot_loop_specializes_and_inlines_loop_variant_dyn_call_via_execute_region() {
        let vt_a = vtable_bytes(&[8, 8, 0]);
        let vt_b = vtable_bytes(&[16, 8, 0]);
        let src = format!(
            "func.func private @inc1(%d: !llvm.ptr, %acc: i64) -> i64 {{\n\
               %c = arith.constant 1 : i64\n\
               %r = arith.addi %acc, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             func.func private @inc10(%d: !llvm.ptr, %acc: i64) -> i64 {{\n\
               %c = arith.constant 10 : i64\n\
               %r = arith.addi %acc, %c : i64\n\
               func.return %r : i64\n\
             }}\n\
             llvm.mlir.global private constant @vt_a({vt_a}) {{relocs = [{{offset = 16 : i64, symbol = @inc1, addend = 0 : i64}}], vtable_trait = \"Step\"}} : array<24xi8>\n\
             llvm.mlir.global private constant @vt_b({vt_b}) {{relocs = [{{offset = 16 : i64, symbol = @inc10, addend = 0 : i64}}], vtable_trait = \"Step\"}} : array<24xi8>\n\
             func.func @alternating(%n: index) -> i64 {{\n\
               %c0 = arith.constant 0 : index\n\
               %c1 = arith.constant 1 : index\n\
               %c2 = arith.constant 2 : index\n\
               %z = arith.constant 0 : i64\n\
               %null = llvm.mlir.zero : !llvm.ptr\n\
               %va = llvm.mlir.addressof @vt_a : !llvm.ptr\n\
               %vb = llvm.mlir.addressof @vt_b : !llvm.ptr\n\
               %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {{\n\
                 %rem = arith.remui %i, %c2 : index\n\
                 %even = arith.cmpi eq, %rem, %c0 : index\n\
                 %vt = arith.select %even, %va, %vb : !llvm.ptr\n\
                 %next = dyn.call %null, %vt, \"Step\"[2](%acc) : (i64) -> i64\n\
                 scf.yield %next : i64\n\
               }}\n\
               func.return %res : i64\n\
             }}"
        );
        let out = run_passes(
            &src,
            "speculate-devirt-loops, inline, simplify-cfg, simplify, symbol-dce, verify-structure, verify-types",
        );
        assert!(!out.contains("dyn.call"), "loop-variant dyn.call specialized:\n{out}");
        assert!(!out.contains("func.call"), "both virtual callees inlined inside loop:\n{out}");
        assert!(out.contains("scf.execute_region"), "{out}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap();
        // 6 iterations: 3 even (+1) + 3 odd (+10) = 33
        assert_eq!(vm.call("alternating", &[Value::Int(6)]).unwrap(), Value::Int(33));
    }
}
