//! Interprocedural Constant Propagation (`IPA-CP`) and Dead Argument Elimination (`DAE`).
//!
//! Runs over `private`, non-address-taken `func.func` definitions that have at least one direct
//! call site in the module:
//!
//! 1. **IPA-CP**: if every call site to `@f` passes the exact same constant (`arith.constant`
//!    scalar or `func.constant` symbol) for parameter `i` (with self-recursive pass-through of
//!    `entry_arg[i]` allowed), materialize that constant in `@f`'s entry block and replace all
//!    uses of `entry_arg[i]`.
//! 2. **DAE**: drop any entry-block parameter of `@f` with zero remaining uses — updating
//!    `entry_blk.args`, `region.params`, `function_type`, `arg_attrs`, and every direct `func.call`.
//!
//! Runs to a small fixed point (up to 4 rounds) so dead arguments uncovered in a callee cascade
//! into its callers.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index as _, value_store::IdentifierId};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        types::{Type, TypeSig},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
    passes::purity::callee_name,
    rewrite::Matchers,
};

#[derive(Debug, Default)]
pub struct IpaPass;

impl Pass for IpaPass {
    fn name(&self) -> &'static str {
        "ipa"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        if target != cx.module().root {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        let mut consts_propagated = 0u64;
        let mut dead_args_removed = 0u64;
        let mut closures_specialized = 0u64;
        let mut ptrs_narrowed = 0u64;
        for _ in 0..4 {
            let nr = narrow_readonly_ptr_params(&mut ed, ctx);
            let sp = specialize_closure_args(&mut ed, ctx);
            let cp = propagate_constants(&mut ed, ctx);
            let dae = eliminate_dead_args(&mut ed, ctx);
            ptrs_narrowed += nr;
            closures_specialized += sp;
            consts_propagated += cp;
            dead_args_removed += dae;
            if nr == 0 && sp == 0 && cp == 0 && dae == 0 {
                break;
            }
        }
        drop(ed);
        cx.stat("ipa-consts-propagated", consts_propagated);
        cx.stat("ipa-dead-args-removed", dead_args_removed);
        cx.stat("ipa-closures-specialized", closures_specialized);
        cx.stat("ipa-ptrs-narrowed", ptrs_narrowed);
        Ok(())
    }
}

fn attr_of<'c>(ctx: &'c Context, module: &Module, op: OpId, key: &str) -> Option<&'c AttrValue> {
    let key_id = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items
            .iter()
            .find(|(k, _)| *k == key_id)
            .and_then(|(_, v)| ctx.get_attr(*v)),
        _ => None,
    }
}

fn is_private_func(ctx: &Context, module: &Module, fop: OpId) -> bool {
    matches!(
        attr_of(ctx, module, fop, "sym_visibility"),
        Some(AttrValue::Str(s, _)) if module.get_string(*s) == "private"
    )
}

fn is_abi_pinned(ctx: &Context, module: &Module, fop: OpId) -> bool {
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(fop).attrs) else {
        return false;
    };
    items.iter().any(|&(k, _)| {
        matches!(
            module.get_string(k),
            "symbol" | "cc" | "lib" | "generics" | "runtime"
        )
    })
}

fn collect_symbol_refs(ctx: &Context, val: &AttrValue, out: &mut AHashSet<IdentifierId>) {
    match val {
        AttrValue::SymbolRef(parts, _) => {
            for &p in parts {
                out.insert(p);
            }
        }
        AttrValue::List(items, _) => {
            for item in items {
                collect_symbol_refs(ctx, item, out);
            }
        }
        AttrValue::Dict(items, _) => {
            for (_, v) in items {
                if let Some(inner) = ctx.get_attr(*v) {
                    collect_symbol_refs(ctx, inner, out);
                }
            }
        }
        AttrValue::Typed { value: inner, .. } => {
            if let Some(v) = ctx.get_attr(*inner) {
                collect_symbol_refs(ctx, v, out);
            }
        }
        _ => {}
    }
}

struct ModuleIndex {
    eligible: Vec<(OpId, IdentifierId, TypeSig)>,
    calls_by_sym: AHashMap<IdentifierId, Vec<OpId>>,
}

fn index_module(ctx: &Context, module: &Module) -> ModuleIndex {
    let root = module.root;
    let mut addr_taken: AHashSet<IdentifierId> = AHashSet::new();
    let mut calls_by_sym: AHashMap<IdentifierId, Vec<OpId>> = AHashMap::new();
    let callee_key = module.attr_key("callee");

    for op in ops_under(module, root) {
        let data = module.op(op);
        let name = module.get_string(data.name);
        if name == "func.call" {
            if let Some(sym) = callee_name(module, ctx, op) {
                calls_by_sym.entry(sym).or_default().push(op);
            }
            // Any non-`callee` symbol reference on a `func.call` still marks address-taken.
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) {
                for &(k, v) in items {
                    if k != callee_key
                        && let Some(inner) = ctx.get_attr(v)
                    {
                        collect_symbol_refs(ctx, inner, &mut addr_taken);
                    }
                }
            }
            continue;
        }
        if let Some(attr) = ctx.get_attr(data.attrs) {
            collect_symbol_refs(ctx, attr, &mut addr_taken);
        }
    }

    let func_name = module.intern_string("func.func");
    let mut eligible = Vec::new();
    for fop in ops_under(module, root) {
        if module.op(fop).name != func_name {
            continue;
        }
        let sym = module.op(fop).sym_name;
        if !sym.is_valid()
            || !is_private_func(ctx, module, fop)
            || addr_taken.contains(&sym)
            || is_abi_pinned(ctx, module, fop)
        {
            continue;
        }
        let Some(&reg) = module.op(fop).regions.first() else {
            continue;
        };
        if !matches!(
            module.region(reg).kind,
            RegionKind::SsaCfg | RegionKind::Callable
        ) {
            continue;
        }
        let Some(&entry_blk) = module.region(reg).blocks.first() else {
            continue;
        };
        let Some(calls) = calls_by_sym.get(&sym) else {
            continue;
        };
        if calls.is_empty() {
            continue;
        }
        let Some(AttrValue::Type(fn_ty, _)) = attr_of(ctx, module, fop, "function_type") else {
            continue;
        };
        let Some(Type::Func(sig)) = ctx.get_type(fn_ty.base()) else {
            continue;
        };
        let entry_args = &module.block(entry_blk).args;
        if entry_args.len() != sig.inputs.len() {
            continue;
        }
        let calls_match = calls.iter().all(|&c| {
            let ops = &module.op(c).operands;
            ops.len() == sig.inputs.len()
                && ops
                    .iter()
                    .zip(&sig.inputs)
                    .all(|(u, &ty)| module.value(u.value).ty == ty)
        });
        if !calls_match {
            continue;
        }
        eligible.push((fop, sym, sig.clone()));
    }

    ModuleIndex {
        eligible,
        calls_by_sym,
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum ConstKind {
    ArithConst { value: AttrId, ty: TypeId },
    FuncConst { value: AttrId, ty: TypeId },
    FuncConstCast { value: AttrId, fn_ty: TypeId, ptr_ty: TypeId },
    LlvmZero { ty: TypeId },
    LlvmAddrOf { global_name: AttrId, ty: TypeId },
}

fn classify_constant(ctx: &Context, module: &Module, v: ValueId) -> Option<ConstKind> {
    let m = Matchers::new(module, ctx);
    let def = m.defining_op(v)?;
    let data = module.op(def);
    if data.results.len() != 1 {
        return None;
    }
    let ty = module.value(v).ty;
    let name = module.get_string(data.name);
    if name == "llvm.mlir.zero" && data.operands.is_empty() {
        return Some(ConstKind::LlvmZero { ty });
    }
    if name == "llvm.mlir.addressof" && data.operands.is_empty() {
        let gkey = module.attr_key("global_name");
        let gid = match ctx.get_attr(data.attrs)? {
            AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == gkey).map(|(_, id)| *id)?,
            _ => return None,
        };
        return matches!(ctx.get_attr(gid)?, AttrValue::SymbolRef(_, _))
            .then_some(ConstKind::LlvmAddrOf { global_name: gid, ty });
    }
    if name == "builtin.unrealized_conversion_cast" && data.operands.len() == 1 {
        if let Some(ConstKind::FuncConst { value, ty: fn_ty }) =
            classify_constant(ctx, module, data.operands[0].value)
        {
            return Some(ConstKind::FuncConstCast {
                value,
                fn_ty,
                ptr_ty: ty,
            });
        }
        return None;
    }
    let key = module.attr_key("value");
    let val_id = match ctx.get_attr(data.attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, id)| *id)?,
        _ => return None,
    };
    match name {
        "arith.constant" => {
            // Only propagate scalar constants (int/real/bool/typed-scalar); skip large dense tensors.
            let scalar = match ctx.get_attr(val_id)? {
                AttrValue::Int(_, _)
                | AttrValue::Real(_, _)
                | AttrValue::Bool(_, _)
                | AttrValue::Typed { .. } => true,
                _ => false,
            };
            scalar.then_some(ConstKind::ArithConst { value: val_id, ty })
        }
        "func.constant" => matches!(ctx.get_attr(val_id)?, AttrValue::SymbolRef(_, _))
            .then_some(ConstKind::FuncConst { value: val_id, ty }),
        _ => None,
    }
}

fn enclosing_func(module: &Module, mut op: OpId) -> Option<OpId> {
    let func_name = module.intern_string("func.func");
    while op.is_valid() {
        if module.op(op).name == func_name {
            return Some(op);
        }
        let blk = module.op(op).parent;
        if !blk.is_valid() {
            return None;
        }
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            return None;
        }
        op = module.region(reg).parent;
    }
    None
}

fn materialize_const(ed: &mut Editor<'_>, ctx: &Context, place: Place, ck: ConstKind) -> ValueId {
    match ck {
        ConstKind::ArithConst { value, ty } => {
            let op = ed.create_op_at(ctx, place, "arith.constant", &[], &[ty], &[("value", value)], &[]);
            ed.module().op(op).results[0].0
        }
        ConstKind::FuncConst { value, ty } => {
            let op = ed.create_op_at(ctx, place, "func.constant", &[], &[ty], &[("value", value)], &[]);
            ed.module().op(op).results[0].0
        }
        ConstKind::FuncConstCast { value, fn_ty, ptr_ty } => {
            let fop = ed.create_op_at(ctx, place, "func.constant", &[], &[fn_ty], &[("value", value)], &[]);
            let fv = ed.module().op(fop).results[0].0;
            let cop = ed.create_op_at(
                ctx,
                place,
                "builtin.unrealized_conversion_cast",
                &[fv],
                &[ptr_ty],
                &[],
                &[],
            );
            ed.module().op(cop).results[0].0
        }
        ConstKind::LlvmZero { ty } => {
            let op = ed.create_op_at(ctx, place, "llvm.mlir.zero", &[], &[ty], &[], &[]);
            ed.module().op(op).results[0].0
        }
        ConstKind::LlvmAddrOf { global_name, ty } => {
            let op = ed.create_op_at(
                ctx,
                place,
                "llvm.mlir.addressof",
                &[],
                &[ty],
                &[("global_name", global_name)],
                &[],
            );
            ed.module().op(op).results[0].0
        }
    }
}

/// Computes the constant non-negative byte offset of a single-index `llvm.getelementptr`.
fn gep_const_byte_offset(ctx: &Context, module: &Module, gep_op: OpId) -> Option<u64> {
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
    if idx < 0 || idx == i64::from(i32::MIN) {
        return None;
    }
    (idx as u64).checked_mul(elem_size)
}

/// Returns `Some((data_field, vtable_field, ptr_ty))` when `ty` is a 2-pointer `Dyn` struct
/// (`struct<data: !llvm.ptr, vtable: !llvm.ptr>`).
fn dyn_struct_fields(
    ctx: &Context,
    module: &Module,
    ty: TypeId,
) -> Option<(dark_lang_common::value_store::StringLiteralId, dark_lang_common::value_store::StringLiteralId, TypeId)> {
    let Type::Struct { fields, .. } = ctx.get_type(ty.base())? else {
        return None;
    };
    if fields.len() != 2 {
        return None;
    }
    let f0 = &fields[0];
    let f1 = &fields[1];
    if matches!(ctx.get_type(f0.ty.base()), Some(Type::Ptr))
        && matches!(ctx.get_type(f1.ty.base()), Some(Type::Ptr))
        && module.get_string(f0.name) == "data"
        && module.get_string(f1.name) == "vtable"
    {
        Some((f0.name, f1.name, f0.ty))
    } else {
        None
    }
}

/// True if parameter `param_idx` of `fop` has `readonly` or `borrow` in `arg_attrs`.
fn param_is_readonly(ctx: &Context, module: &Module, fop: OpId, param_idx: usize) -> bool {
    let Some(AttrValue::List(list, _)) = attr_of(ctx, module, fop, "arg_attrs") else {
        return false;
    };
    let Some(AttrValue::Dict(items, _)) = list.get(param_idx) else {
        return false;
    };
    items
        .iter()
        .any(|&(k, _)| matches!(module.get_string(k), "readonly" | "borrow"))
}

/// Narrows read-only `!llvm.ptr` parameters (such as `%ctx: !llvm.ptr`) of private,
/// non-address-taken functions when the callee ONLY reads 1–2 small constant-offset fields
/// and never passes the pointer to opaque/external callees or writes through it.
///
/// For `Dyn` fields (`struct<data: !llvm.ptr, vtable: !llvm.ptr>`), splits into `(data, vtable)`
/// so subsequent `IPA-CP`, `specialize_closure_args`, `devirt`, and `DAE` can devirtualize and
/// eliminate ZST allocators (like `HeapAllocator` / `DefaultTempAllocator`) completely.
fn narrow_readonly_ptr_params(ed: &mut Editor<'_>, ctx: &Context) -> u64 {
    struct NarrowPlan {
        fop: OpId,
        sig: TypeSig,
        param_idx: usize,
        /// Distinct `(byte_off, load_ty)` fields read from `param_idx`.
        fields: Vec<(u64, TypeId)>,
        /// `(load_op, field_slot_idx)` for every load to replace inside `fop`.
        loads: Vec<(OpId, usize)>,
        /// Dead `llvm.getelementptr` ops derived solely from `param_idx` (erased in reverse).
        geps: Vec<OpId>,
        calls: Vec<OpId>,
    }

    let plans: Vec<NarrowPlan> = {
        let m = ed.module();
        let idx = index_module(ctx, m);
        let mut out = Vec::new();
        for (fop, sym, sig) in idx.eligible {
            let calls = &idx.calls_by_sym[&sym];
            // Skip recursive functions so we don't have to rewrite self-calls with new loads.
            if calls.iter().any(|&c| enclosing_func(m, c) == Some(fop)) {
                continue;
            }
            let reg = m.op(fop).regions[0];
            let entry_blk = m.region(reg).blocks[0];
            let entry_args = &m.block(entry_blk).args;

            // Map each op in entry_blk to whether a side-effecting store/call precedes it.
            let mut safe_before_write: AHashSet<OpId> = AHashSet::new();
            for bo in m.block_ops(entry_blk) {
                let bname = m.get_string(m.op(bo).name);
                if matches!(
                    bname,
                    "llvm.store"
                        | "memref.store"
                        | "func.call"
                        | "func.call_indirect"
                        | "dyn.call"
                        | "llvm.intr.memcpy"
                        | "llvm.intr.memmove"
                        | "llvm.intr.memset"
                        | "asm.block"
                ) {
                    break;
                }
                safe_before_write.insert(bo);
            }

            for (i, &ty) in sig.inputs.iter().enumerate() {
                if !matches!(ctx.get_type(ty.base()), Some(Type::Ptr)) {
                    continue;
                }
                let arg_v = entry_args[i];
                if ed.uses().uses_of(arg_v).is_empty() {
                    continue;
                }
                let is_ro = param_is_readonly(ctx, m, fop, i);
                let mut fields: Vec<(u64, TypeId)> = Vec::new();
                let mut loads: Vec<(OpId, usize)> = Vec::new();
                let mut geps: Vec<OpId> = Vec::new();
                let mut work: Vec<(ValueId, u64)> = vec![(arg_v, 0u64)];
                let mut seen = AHashSet::new();
                let mut ok = true;

                while let Some((ptr, off)) = work.pop() {
                    if !seen.insert(ptr) {
                        continue;
                    }
                    for site in ed.uses().uses_of(ptr) {
                        let uop = site.op;
                        let udata = m.op(uop);
                        match m.get_string(udata.name) {
                            "llvm.getelementptr" => {
                                if udata.operands.first().is_none_or(|u| u.value != ptr)
                                    || udata.operands[1..].iter().any(|u| u.value == ptr)
                                {
                                    ok = false;
                                    break;
                                }
                                let Some(step) = gep_const_byte_offset(ctx, m, uop) else {
                                    ok = false;
                                    break;
                                };
                                let Some(next_off) = off.checked_add(step) else {
                                    ok = false;
                                    break;
                                };
                                let Some(&(res, _)) = udata.results.first() else {
                                    ok = false;
                                    break;
                                };
                                geps.push(uop);
                                work.push((res, next_off));
                            }
                            "llvm.load" => {
                                if udata.operands.len() != 1
                                    || udata.operands[0].value != ptr
                                    || attr_of(ctx, m, uop, "volatile").is_some()
                                {
                                    ok = false;
                                    break;
                                }
                                if !is_ro && !safe_before_write.contains(&uop) {
                                    ok = false;
                                    break;
                                }
                                let Some(&(res, _)) = udata.results.first() else {
                                    ok = false;
                                    break;
                                };
                                let lty = m.value(res).ty;
                                let Some(layout) = crate::parser::ir::layout::layout_of(m, ctx, lty) else {
                                    ok = false;
                                    break;
                                };
                                if layout.size == 0 || layout.size > 16 {
                                    ok = false;
                                    break;
                                }
                                let slot = if let Some(pos) =
                                    fields.iter().position(|&f| f == (off, lty))
                                {
                                    pos
                                } else {
                                    if fields.len() >= 2 {
                                        ok = false;
                                        break;
                                    }
                                    fields.push((off, lty));
                                    fields.len() - 1
                                };
                                loads.push((uop, slot));
                            }
                            _ => {
                                // Passed to a call (including opaque/public), stored through, etc.
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                }

                if ok && !fields.is_empty() && !loads.is_empty() {
                    out.push(NarrowPlan {
                        fop,
                        sig: sig.clone(),
                        param_idx: i,
                        fields,
                        loads,
                        geps,
                        calls: calls.clone(),
                    });
                    break; // Narrow one pointer param per function per round.
                }
            }
        }
        out
    };

    let mut narrowed = 0u64;
    let i8_ty = ctx.intern_type(Type::Integer(8));
    let ptr_ty = ctx.intern_type(Type::Ptr);
    for plan in plans {
        if !ed.module().ops.contains(plan.fop) {
            continue;
        }
        let reg = ed.module().op(plan.fop).regions[0];
        let entry_blk = ed.module().region(reg).blocks[0];

        // 1. Add new entry block args for each narrowed field (splitting `Dyn` into `(data, vtable)`).
        let mut added_args: Vec<(ValueId, TypeId)> = Vec::new();
        let mut field_vals: Vec<ValueId> = Vec::with_capacity(plan.fields.len());
        let entry_place = match ed.module().block(entry_blk).head {
            h if h.is_valid() => Place::Before(h),
            _ => Place::End(entry_blk),
        };
        for &(_, lty) in &plan.fields {
            if let Some((_, _, pty)) = dyn_struct_fields(ctx, ed.module(), lty) {
                let d_arg = ed.add_block_arg(entry_blk, pty);
                let v_arg = ed.add_block_arg(entry_blk, pty);
                added_args.push((d_arg, pty));
                added_args.push((v_arg, pty));
                let make_op = ed.create_op_at(
                    ctx,
                    entry_place,
                    "struct.make",
                    &[d_arg, v_arg],
                    &[lty],
                    &[],
                    &[],
                );
                field_vals.push(ed.module().op(make_op).results[0].0);
            } else {
                let f_arg = ed.add_block_arg(entry_blk, lty);
                added_args.push((f_arg, lty));
                field_vals.push(f_arg);
            }
        }

        // 2. Replace all loads inside `fop` with the new parameter values and erase dead loads/GEPs.
        for (ld_op, slot) in plan.loads {
            if ed.module().ops.contains(ld_op) {
                let res_v = ed.module().op(ld_op).results[0].0;
                ed.replace_all_uses(res_v, field_vals[slot]);
                ed.erase_op(ld_op);
            }
        }
        for gep_op in plan.geps.into_iter().rev() {
            if ed.module().ops.contains(gep_op) {
                let res_v = ed.module().op(gep_op).results[0].0;
                if ed.uses().uses_of(res_v).is_empty() {
                    ed.erase_op(gep_op);
                }
            }
        }

        // 3. Keep `region.params`, `function_type`, and `arg_attrs` aligned.
        let mut new_params = ed.module().region(reg).params.clone();
        if new_params.len() == plan.sig.inputs.len() {
            for &(value, ty) in &added_args {
                new_params.push(crate::parser::ir::op::Param {
                    value,
                    value_span: TokenSpanIndex::INVALID,
                    ty,
                    ty_span: TokenSpanIndex::INVALID,
                    attrs: AttrId::INVALID,
                });
            }
            ed.set_region_params(reg, new_params);
        }
        let mut new_inputs = plan.sig.inputs.clone();
        for &(_, ty) in &added_args {
            new_inputs.push(ty);
        }
        let new_fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: new_inputs,
            outputs: plan.sig.outputs.clone(),
        }));
        let fn_ty_attr = ctx.intern_attr(AttrValue::Type(new_fn_ty, TokenSpanIndex::INVALID));
        ed.set_attr(ctx, plan.fop, "function_type", fn_ty_attr);
        if let Some(AttrValue::List(mut list, _)) =
            attr_of(ctx, ed.module(), plan.fop, "arg_attrs").cloned()
        {
            if list.len() == plan.sig.inputs.len() {
                for _ in 0..added_args.len() {
                    list.push(AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID));
                }
                let list_attr = ctx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
                ed.set_attr(ctx, plan.fop, "arg_attrs", list_attr);
            }
        }

        // 4. At every direct call site, load the narrowed fields right before the call and append them.
        for call in plan.calls {
            if !ed.module().ops.contains(call) {
                continue;
            }
            let ptr_arg = ed.module().op(call).operands[plan.param_idx].value;
            let mut new_ops: Vec<ValueId> = ed
                .module()
                .op(call)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            for &(off, lty) in &plan.fields {
                let addr = if off == 0 {
                    ptr_arg
                } else {
                    let off_id = ed.module().intern_int(i128::from(off));
                    let elem_attr = ctx.intern_attr(AttrValue::Type(i8_ty, TokenSpanIndex::INVALID));
                    let idx_attr = ctx.intern_attr(AttrValue::DenseArray {
                        elem: ctx.intern_type(Type::Integer(32)),
                        values: vec![AttrValue::Int(off_id, TokenSpanIndex::INVALID)],
                        span: TokenSpanIndex::INVALID,
                    });
                    let gep = ed.create_op_at(
                        ctx,
                        Place::Before(call),
                        "llvm.getelementptr",
                        &[ptr_arg],
                        &[ptr_ty],
                        &[("elem_type", elem_attr), ("rawConstantIndices", idx_attr)],
                        &[],
                    );
                    ed.module().op(gep).results[0].0
                };
                let ld = ed.create_op_at(
                    ctx,
                    Place::Before(call),
                    "llvm.load",
                    &[addr],
                    &[lty],
                    &[],
                    &[],
                );
                let lv = ed.module().op(ld).results[0].0;
                if let Some((f0, f1, pty)) = dyn_struct_fields(ctx, ed.module(), lty) {
                    let f0_attr = ctx.intern_attr(AttrValue::Str(f0, TokenSpanIndex::INVALID));
                    let f1_attr = ctx.intern_attr(AttrValue::Str(f1, TokenSpanIndex::INVALID));
                    let ex0 = ed.create_op_at(
                        ctx,
                        Place::Before(call),
                        "struct.extract",
                        &[lv],
                        &[pty],
                        &[("field", f0_attr)],
                        &[],
                    );
                    let ex1 = ed.create_op_at(
                        ctx,
                        Place::Before(call),
                        "struct.extract",
                        &[lv],
                        &[pty],
                        &[("field", f1_attr)],
                        &[],
                    );
                    new_ops.push(ed.module().op(ex0).results[0].0);
                    new_ops.push(ed.module().op(ex1).results[0].0);
                } else {
                    new_ops.push(lv);
                }
            }
            ed.set_operands(call, &new_ops);
        }
        narrowed += 1;
    }
    narrowed
}

/// Clones small private higher-order functions that receive 2..=4 distinct constant closure
/// pointers (`func.constant` or cast-to-`!llvm.ptr`) across call sites so `func.call_indirect`
/// folds into direct `func.call` and enables subsequent inlining.
fn specialize_closure_args(ed: &mut Editor<'_>, ctx: &Context) -> u64 {
    const MAX_BODY_OPS: usize = 140;
    const MAX_CLONES_PER_FN: usize = 4;

    let plan: Vec<(OpId, IdentifierId, usize, Vec<(ConstKind, Vec<OpId>)>)> = {
        let m = ed.module();
        let idx = index_module(ctx, m);
        let mut out = Vec::new();
        for (fop, sym, sig) in idx.eligible {
            let calls = &idx.calls_by_sym[&sym];
            if calls.len() < 2 {
                continue;
            }
            // Skip recursive functions or large bodies.
            if calls.iter().any(|&c| enclosing_func(m, c) == Some(fop)) {
                continue;
            }
            if ops_under(m, fop).len() > MAX_BODY_OPS {
                continue;
            }
            // Find the first parameter that receives 2..=MAX_CLONES_PER_FN distinct closure constants.
            for i in 0..sig.inputs.len() {
                let mut groups: Vec<(ConstKind, Vec<OpId>)> = Vec::new();
                let mut all_closure_consts = true;
                for &c in calls {
                    let arg_v = m.op(c).operands[i].value;
                    let Some(ck) = classify_constant(ctx, m, arg_v) else {
                        all_closure_consts = false;
                        break;
                    };
                    if !matches!(ck, ConstKind::FuncConst { .. } | ConstKind::FuncConstCast { .. }) {
                        all_closure_consts = false;
                        break;
                    }
                    if let Some((_, list)) = groups.iter_mut().find(|(k, _)| *k == ck) {
                        list.push(c);
                    } else {
                        groups.push((ck, vec![c]));
                    }
                }
                if all_closure_consts && groups.len() >= 2 && groups.len() <= MAX_CLONES_PER_FN {
                    out.push((fop, sym, i, groups));
                    break;
                }
            }
        }
        out
    };

    let mut specialized = 0u64;
    for (fop, sym, param_idx, groups) in plan {
        if !ed.module().ops.contains(fop) {
            continue;
        }
        let base_name = ed.module().get_ident(sym).to_owned();
        for (k, (ck, call_sites)) in groups.into_iter().enumerate() {
            let clone_name = format!("{base_name}$clspec{k}");
            let clone_sym = ed.module().intern_ident(&clone_name);
            let clone_op = {
                let (m, uses, _) = ed.parts();
                let Some(cloned) = crate::parser::passes::specialize::copy_detached(
                    m,
                    ctx,
                    fop,
                    &crate::parser::ir::types::Bindings::default(),
                ) else {
                    continue;
                };
                m.op_mut(cloned).sym_name = clone_sym;
                uses.add_tree(m, cloned);
                m.insert_op_after(fop, cloned);
                cloned
            };
            // Update `sym_name` attribute on the cloned `func.func`.
            let name_str = ed.module().intern_string(&clone_name);
            let name_attr = ctx.intern_attr(AttrValue::Str(name_str, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, clone_op, "sym_name", name_attr);
            // Materialize the specialized closure constant in the clone's entry block.
            let entry_blk = ed.module().region(ed.module().op(clone_op).regions[0]).blocks[0];
            let arg_val = ed.module().block(entry_blk).args[param_idx];
            let place = match ed.module().block(entry_blk).head {
                h if h.is_valid() => Place::Before(h),
                _ => Place::End(entry_blk),
            };
            let new_val = materialize_const(ed, ctx, place, ck);
            ed.replace_all_uses(arg_val, new_val);

            // Rewrite all matching call sites to target the specialized clone.
            let callee_attr = ctx.intern_attr(AttrValue::SymbolRef(
                smallvec::smallvec![clone_sym],
                TokenSpanIndex::INVALID,
            ));
            for c in call_sites {
                if ed.module().ops.contains(c) {
                    ed.set_attr(ctx, c, "callee", callee_attr);
                }
            }
            specialized += 1;
        }
    }
    specialized
}

fn propagate_constants(ed: &mut Editor<'_>, ctx: &Context) -> u64 {
    let work: Vec<(OpId, Vec<(usize, ValueId, ConstKind)>)> = {
        let m = ed.module();
        let idx = index_module(ctx, m);
        let mut plan = Vec::new();
        for (fop, sym, _) in &idx.eligible {
            let reg = m.op(*fop).regions[0];
            let entry_blk = m.region(reg).blocks[0];
            let entry_args = &m.block(entry_blk).args;
            let calls = &idx.calls_by_sym[sym];
            let mut arg_consts = Vec::new();
            for (i, &arg_val) in entry_args.iter().enumerate() {
                if ed.uses().uses_of(arg_val).is_empty() {
                    continue;
                }
                let mut agreed: Option<ConstKind> = None;
                let mut ok = true;
                for &c in calls {
                    let passed = m.op(c).operands[i].value;
                    // Self-recursive invariant pass-through (`@f(..., %arg_i, ...)`).
                    if passed == arg_val && enclosing_func(m, c) == Some(*fop) {
                        continue;
                    }
                    let Some(ck) = classify_constant(ctx, m, passed) else {
                        ok = false;
                        break;
                    };
                    match &agreed {
                        None => agreed = Some(ck),
                        Some(prev) if *prev == ck => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && let Some(ck) = agreed {
                    arg_consts.push((i, arg_val, ck));
                }
            }
            if !arg_consts.is_empty() {
                plan.push((*fop, arg_consts));
            }
        }
        plan
    };

    let mut count = 0u64;
    for (fop, arg_consts) in work {
        if !ed.module().ops.contains(fop) {
            continue;
        }
        let entry_blk = ed.module().region(ed.module().op(fop).regions[0]).blocks[0];
        for (_, arg_val, ck) in arg_consts {
            let place = match ed.module().block(entry_blk).head {
                h if h.is_valid() => Place::Before(h),
                _ => Place::End(entry_blk),
            };
            let new_val = materialize_const(ed, ctx, place, ck);
            ed.replace_all_uses(arg_val, new_val);
            count += 1;
        }
    }
    count
}

fn eliminate_dead_args(ed: &mut Editor<'_>, ctx: &Context) -> u64 {
    let work: Vec<(OpId, IdentifierId, TypeSig, Vec<usize>, Vec<OpId>)> = {
        let m = ed.module();
        let idx = index_module(ctx, m);
        let mut plan = Vec::new();
        for (fop, sym, sig) in idx.eligible {
            let reg = m.op(fop).regions[0];
            let entry_blk = m.region(reg).blocks[0];
            let dead: Vec<usize> = m
                .block(entry_blk)
                .args
                .iter()
                .enumerate()
                .filter(|&(_, &v)| ed.uses().uses_of(v).is_empty())
                .map(|(i, _)| i)
                .collect();
            if !dead.is_empty() {
                plan.push((fop, sym, sig, dead, idx.calls_by_sym[&sym].clone()));
            }
        }
        plan
    };

    let mut removed = 0u64;
    for (fop, _, sig, dead, calls) in work {
        if !ed.module().ops.contains(fop) {
            continue;
        }
        let reg = ed.module().op(fop).regions[0];
        let entry_blk = ed.module().region(reg).blocks[0];
        // Re-verify each arg is still unused (in case an earlier edit interacted).
        let dead_set: AHashSet<usize> = dead
            .into_iter()
            .filter(|&i| {
                ed.module()
                    .block(entry_blk)
                    .args
                    .get(i)
                    .is_some_and(|&v| ed.uses().uses_of(v).is_empty())
            })
            .collect();
        if dead_set.is_empty() {
            continue;
        }

        // 1. Remove entry block args in descending order.
        let mut dead_desc: Vec<usize> = dead_set.iter().copied().collect();
        dead_desc.sort_unstable_by(|a, b| b.cmp(a));
        for &idx in &dead_desc {
            ed.remove_block_arg(entry_blk, idx, &[]);
        }

        // 2. Keep `region.params` in sync if populated.
        let old_params = ed.module().region(reg).params.clone();
        if old_params.len() == sig.inputs.len() {
            let kept_params = old_params
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !dead_set.contains(i))
                .map(|(_, p)| p)
                .collect();
            ed.set_region_params(reg, kept_params);
        }

        // 3. Update `function_type`.
        let kept_inputs: SmallVec<[TypeId; 1]> = sig
            .inputs
            .iter()
            .enumerate()
            .filter(|(i, _)| !dead_set.contains(i))
            .map(|(_, &ty)| ty)
            .collect();
        let new_fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: kept_inputs,
            outputs: sig.outputs.clone(),
        }));
        let fn_ty_attr = ctx.intern_attr(AttrValue::Type(new_fn_ty, TokenSpanIndex::INVALID));
        ed.set_attr(ctx, fop, "function_type", fn_ty_attr);

        // 4. Keep `arg_attrs` aligned if present.
        if let Some(AttrValue::List(list, _)) = attr_of(ctx, ed.module(), fop, "arg_attrs").cloned()
        {
            if list.len() == sig.inputs.len() {
                let kept: Vec<AttrValue> = list
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| !dead_set.contains(i))
                    .map(|(_, a)| a)
                    .collect();
                if kept.is_empty() {
                    ed.remove_attr(ctx, fop, "arg_attrs");
                } else {
                    let list_attr = ctx.intern_attr(AttrValue::List(kept, TokenSpanIndex::INVALID));
                    ed.set_attr(ctx, fop, "arg_attrs", list_attr);
                }
            }
        }

        // 5. Update every direct call site.
        for call in calls {
            if !ed.module().ops.contains(call) {
                continue;
            }
            let kept_ops: Vec<ValueId> = ed
                .module()
                .op(call)
                .operands
                .iter()
                .enumerate()
                .filter(|(i, _)| !dead_set.contains(i))
                .map(|(_, u)| u.value)
                .collect();
            ed.set_operands(call, &kept_ops);
        }

        removed += dead_set.len() as u64;
    }
    removed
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
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    #[test]
    fn ipa_propagates_constants_and_eliminates_dead_args() {
        let src = r#"
func.func private @scale_add(%x: i64, %factor: i64, %unused: i64) -> i64 {
  %p = arith.muli %x, %factor : i64
  func.return %p : i64
}

func.func @main(%a: i64, %b: i64) -> i64 {
  %c3 = arith.constant 3 : i64
  %c99 = arith.constant 99 : i64
  %r1 = func.call @scale_add(%a, %c3, %c99) : (i64, i64, i64) -> i64
  %r2 = func.call @scale_add(%b, %c3, %a) : (i64, i64, i64) -> i64
  %s = arith.addi %r1, %r2 : i64
  func.return %s : i64
}
"#;
        let out = run_pipeline(src, "ipa, simplify, verify-structure, verify-types");
        // Both `%factor` (propagated as 3) and `%unused` (dead) are removed from `@scale_add`!
        assert!(out.contains("func.func private @scale_add(%x: i64) -> i64"), "{out}");
        assert!(out.contains("func.call @scale_add(%a) : (i64) -> (i64)"), "{out}");
        assert!(out.contains("func.call @scale_add(%b) : (i64) -> (i64)"), "{out}");
    }

    #[test]
    fn ipa_skips_address_taken_and_public_functions() {
        let src = r#"
func.func private @taken(%x: i64, %unused: i64) -> i64 {
  func.return %x : i64
}

func.func @pub_fn(%x: i64, %unused: i64) -> i64 {
  func.return %x : i64
}

func.func @main(%a: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %fp = func.constant @taken : (i64, i64) -> i64
  %r1 = func.call_indirect %fp(%a, %c1) : (i64, i64) -> i64
  %r2 = func.call @taken(%a, %c1) : (i64, i64) -> i64
  %r3 = func.call @pub_fn(%a, %c1) : (i64, i64) -> i64
  %s = arith.addi %r1, %r2 : i64
  %t = arith.addi %s, %r3 : i64
  func.return %t : i64
}
"#;
        let out = run_pipeline(src, "ipa, verify-structure, verify-types");
        assert!(out.contains("func.func private @taken(%x: i64, %unused: i64) -> i64"), "{out}");
        assert!(out.contains("func.func @pub_fn(%x: i64, %unused: i64) -> i64"), "{out}");
    }

    #[test]
    fn ipa_handles_recursive_invariant_constant_arg() {
        let src = r#"
func.func private @rec_add(%n: i64, %step: i64, %acc: i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %done = arith.cmpi sle, %n, %c0 : i64
  cf.cond_br %done, ^ret, ^more
^ret:
  func.return %acc : i64
^more:
  %c1 = arith.constant 1 : i64
  %n1 = arith.subi %n, %c1 : i64
  %acc1 = arith.addi %acc, %step : i64
  %r = func.call @rec_add(%n1, %step, %acc1) : (i64, i64, i64) -> i64
  func.return %r : i64
}

func.func @main(%n: i64) -> i64 {
  %c5 = arith.constant 5 : i64
  %c0 = arith.constant 0 : i64
  %r = func.call @rec_add(%n, %c5, %c0) : (i64, i64, i64) -> i64
  func.return %r : i64
}
"#;
        let out = run_pipeline(src, "ipa, simplify, verify-structure, verify-types");
        // `%step` is constant 5 across initial call and self-recursive pass-through -> dropped!
        assert!(out.contains("func.func private @rec_add(%n: i64, %acc: i64) -> i64"), "{out}");
    }
}
