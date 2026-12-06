//! Scratch-Arena Loop Hoisting & Bounded Dynamic Stack Promotion (`arena-promote`).
//!
//! Complements `promote-allocs` (which only handles static fixed-size `memref.alloc()`) by
//! optimizing **dynamic** `memref.alloc(%n) : memref<?xT>` buffers:
//!
//! 1. **Loop Scratch Allocation Hoisting**: when a `scf.for` / `affine.for` loop allocates a
//!    non-escaping `memref.alloc(%n)` with loop-invariant size `%n` and frees it via
//!    `memref.dealloc` in the same loop body block on every iteration, hoists `memref.alloc(%n)`
//!    before the loop and sinks `memref.dealloc` after the loop — turning `O(N)` heap alloc/free
//!    pairs into **1**.
//! 2. **Bounded Dynamic Stack Promotion (`%n <= K`)**: when `arg_attrs {range}`, `arith.assume_range`,
//!    `arith.andi %x, mask`, `arith.remui %x, C`, or a constant proves `0 <= %n <= K` with
//!    `K * sizeof(T) <= max_bytes` (default 4096 B), promotes a non-escaping `memref.alloc(%n)`
//!    to a fixed stack buffer `memref.alloca() : memref<KxT>` + `memref.as_ptr` +
//!    `memref.from_ptr %p, %n : memref<?xT>`, eliminating heap allocation and `memref.dealloc`
//!    completely while preserving exact dynamic `memref.dim`.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index as _, value_store::IdentifierId};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, TypeId, ValueId},
        module::Module,
        types::{Dim, FloatKind, Type},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place, UseSlot},
    passes::ownership::parameter_modes,
    rewrite::Matchers,
};

#[derive(Clone, Copy)]
pub struct ArenaPromotePass {
    /// Maximum byte capacity for bounded dynamic stack promotion (`memref.alloca<KxT>`).
    pub max_bytes: u64,
    /// Maximum total bytes promoted per function.
    pub max_total: u64,
}

impl Default for ArenaPromotePass {
    fn default() -> Self {
        Self {
            max_bytes: 4096,
            max_total: 16384,
        }
    }
}

impl Pass for ArenaPromotePass {
    fn name(&self) -> &'static str {
        "arena-promote"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let alloc_sym = cx.module().intern_string("memref.alloc");
        if !cx.module().ops.iter().any(|(_, op)| op.name == alloc_sym) {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let root = cx.module().root;
        let (funcs, modes) = {
            let m = cx.module();
            let func_sym = m.intern_string("func.func");
            let funcs: Vec<OpId> = ops_under(m, target)
                .into_iter()
                .filter(|&o| m.op(o).name == func_sym && !m.op(o).regions.is_empty())
                .collect();
            let modes: AHashMap<IdentifierId, Vec<Option<&'static str>>> = ops_under(m, root)
                .into_iter()
                .filter(|&o| m.op(o).name == func_sym && m.op(o).sym_name.is_valid())
                .filter_map(|o| Some((m.op(o).sym_name, parameter_modes(m, ctx, o)?)))
                .collect();
            (funcs, modes)
        };

        let mut ed = cx.edit()?;
        let mut hoisted = 0u64;
        let mut stack_promoted = 0u64;
        for fop in funcs {
            hoisted += hoist_loop_scratch_allocs(&mut ed, ctx, fop, &modes);
            stack_promoted += promote_bounded_dynamic_allocs(
                &mut ed,
                ctx,
                fop,
                &modes,
                self.max_bytes,
                self.max_total,
            );
        }
        drop(ed);
        cx.stat("loop-allocs-hoisted", hoisted);
        cx.stat("bounded-allocs-promoted", stack_promoted);
        Ok(())
    }
}

fn elem_bytes(module: &Module, ctx: &Context, ty: TypeId) -> Option<u64> {
    let word = u64::from(module.target.pointer_width() / 8);
    match ctx.get_type(ty.base())? {
        Type::Mxi8 => Some(1),
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) if (1..=128).contains(n) => {
            Some(u64::from(n.div_ceil(8).next_power_of_two()))
        }
        Type::Float(FloatKind::F16 | FloatKind::BF16) => Some(2),
        Type::Float(FloatKind::F32) => Some(4),
        Type::Float(FloatKind::F64) => Some(8),
        Type::Index | Type::Ptr => Some(word),
        _ => None,
    }
}

fn is_defined_inside(module: &Module, v: ValueId, ancestor: OpId) -> bool {
    let mut blk = match module.value(v).def {
        ValueDef::OpResult { op } => module.op(op).parent,
        ValueDef::BlockArg { block, .. } => block,
        _ => return false,
    };
    while blk.is_valid() {
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            break;
        }
        let owner = module.region(reg).parent;
        if owner == ancestor {
            return true;
        }
        if !owner.is_valid() {
            break;
        }
        blk = module.op(owner).parent;
    }
    false
}

/// Checks if a `memref` allocation does not escape, returning all `memref.dealloc` ops on it.
fn collect_non_escaping_frees(
    ed: &Editor<'_>,
    ctx: &Context,
    buf: ValueId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    must_stay_in: Option<OpId>,
) -> Option<Vec<OpId>> {
    let m = ed.module();
    let matchers = Matchers::new(m, ctx);
    let mut frees = Vec::new();
    let mut seen: AHashSet<ValueId> = AHashSet::new();
    let mut work = vec![buf];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for site in ed.uses().uses_of(v) {
            if let Some(loop_op) = must_stay_in {
                // Every use must remain inside `loop_op` (never escape out of loop).
                let mut blk = m.op(site.op).parent;
                let mut inside = false;
                while blk.is_valid() {
                    let reg = m.block(blk).parent;
                    if !reg.is_valid() {
                        break;
                    }
                    let owner = m.region(reg).parent;
                    if owner == loop_op {
                        inside = true;
                        break;
                    }
                    if !owner.is_valid() {
                        break;
                    }
                    blk = m.op(owner).parent;
                }
                if !inside {
                    return None;
                }
            }
            let UseSlot::Operand(i) = site.slot else {
                return None;
            };
            let uname = m.get_string(m.op(site.op).name);
            match (uname, i) {
                ("memref.load" | "affine.load", 0)
                | ("memref.store" | "affine.store", 1)
                | ("memref.dim", 0)
                | ("memref.copy", _)
                | ("vector.load", 0)
                | ("vector.store", 1) => {}
                ("memref.dealloc", 0) => frees.push(site.op),
                ("memref.cast" | "memref.subview" | "memref.view" | "memref.leak", 0) => {
                    let res = m.op(site.op).results.first()?.0;
                    work.push(res);
                }
                ("func.call", idx) => {
                    let callee = match matchers.attr(site.op, "callee") {
                        Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
                        _ => None,
                    };
                    let mode = callee
                        .and_then(|c| modes.get(&c))
                        .and_then(|p| p.get(idx as usize).copied().flatten());
                    if !matches!(mode, Some("borrow" | "mut" | "out")) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }
    Some(frees)
}

/// 1. Hoist loop-invariant scratch `memref.alloc(%n)` + `memref.dealloc` out of `scf.for`/`affine.for`.
fn hoist_loop_scratch_allocs(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
) -> u64 {
    let candidates: Vec<(OpId, OpId, OpId)> = {
        let m = ed.module();
        let mut out = Vec::new();
        for op in ops_under(m, func) {
            let name = m.get_string(m.op(op).name);
            if name != "scf.for" && name != "affine.for" {
                continue;
            }
            let Some(&reg) = m.op(op).regions.first() else { continue };
            if m.region(reg).blocks.len() != 1 {
                continue;
            }
            let body = m.region(reg).blocks[0];
            for child in m.block_ops(body) {
                let cd = m.op(child);
                if m.get_string(cd.name) != "memref.alloc" || cd.results.len() != 1 {
                    continue;
                }
                // All dynamic size operands must be loop-invariant.
                if cd.operands.iter().any(|u| is_defined_inside(m, u.value, op)) {
                    continue;
                }
                let buf = cd.results[0].0;
                let Some(frees) = collect_non_escaping_frees(ed, ctx, buf, modes, Some(op)) else {
                    continue;
                };
                // Must have exactly one `memref.dealloc` directly in the loop body block.
                if frees.len() == 1 && m.op(frees[0]).parent == body {
                    out.push((op, child, frees[0]));
                }
            }
        }
        out
    };

    let mut count = 0u64;
    for (loop_op, alloc_op, dealloc_op) in candidates {
        if !ed.module().ops.contains(loop_op)
            || !ed.module().ops.contains(alloc_op)
            || !ed.module().ops.contains(dealloc_op)
        {
            continue;
        }
        // Hoist `alloc_op` before `loop_op`.
        ed.move_before(alloc_op, loop_op);
        // Sink `dealloc_op` right after `loop_op` (before `loop_op.next`, which always exists since
        // `loop_op` is not a terminator!).
        let after = ed.module().op(loop_op).next;
        if after.is_valid() {
            ed.move_before(dealloc_op, after);
            count += 1;
        }
    }
    count
}

/// Extracts a proven upper bound `0 <= v <= K` from:
/// - `arith.constant K`
/// - `arg_attrs {range = [lo, hi]}` on `func.func` parameters (`lo >= 0`)
/// - `arith.assume_range %x, [lo, hi]` (`lo >= 0`)
/// - `arith.andi %x, C` (`C >= 0`)
/// - `arith.remui %x, C` (`C > 0` -> `<= C - 1`)
/// - `arith.minui %x, C` (`C >= 0`)
fn proven_nonneg_upper_bound(ctx: &Context, module: &Module, func: OpId, v: ValueId) -> Option<u64> {
    let m = Matchers::new(module, ctx);
    if let Some(c) = m.const_int(v) {
        return u64::try_from(c).ok();
    }
    // Check function `arg_attrs {range = [lo, hi]}`.
    if let ValueDef::BlockArg { block, index } = module.value(v).def {
        let entry = module.region(module.op(func).regions[0]).blocks[0];
        if block == entry
            && let Some(AttrValue::List(list, _)) = m.attr(func, "arg_attrs")
            && let Some(AttrValue::Dict(items, _)) = list.get(index as usize)
        {
            let rk = module.attr_key("range");
            if let Some((_, rv)) = items.iter().find(|(k, _)| *k == rk)
                && let Some((lo, hi)) = parse_range_attr(ctx, module, *rv)
                && lo >= 0
                && hi >= lo
            {
                return u64::try_from(hi).ok();
            }
        }
    }
    // Check defining op patterns.
    if let ValueDef::OpResult { op } = module.value(v).def {
        let d = module.op(op);
        match module.get_string(d.name) {
            "arith.andi" if d.operands.len() == 2 => {
                for &ov in &[d.operands[0].value, d.operands[1].value] {
                    if let Some(c) = m.const_int(ov)
                        && c >= 0
                    {
                        return u64::try_from(c).ok();
                    }
                }
            }
            "arith.remui" if d.operands.len() == 2 => {
                if let Some(c) = m.const_int(d.operands[1].value)
                    && c > 0
                {
                    return u64::try_from(c - 1).ok();
                }
            }
            "arith.minui" if d.operands.len() == 2 => {
                for &ov in &[d.operands[0].value, d.operands[1].value] {
                    if let Some(c) = m.const_int(ov)
                        && c >= 0
                    {
                        return u64::try_from(c).ok();
                    }
                }
            }
            "arith.index_cast" | "arith.index_castui" if d.operands.len() == 1 => {
                return proven_nonneg_upper_bound(ctx, module, func, d.operands[0].value);
            }
            _ => {}
        }
    }
    // Check dominating `arith.assume_range` in the entry block on `v`.
    let entry = module.region(module.op(func).regions[0]).blocks[0];
    for op in module.block_ops(entry) {
        let d = module.op(op);
        if module.get_string(d.name) == "arith.assume_range"
            && d.operands.first().map(|u| u.value) == Some(v)
        {
            let rk = module.attr_key("range");
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs)
                && let Some((_, rv)) = items.iter().find(|(k, _)| *k == rk)
                && let Some((lo, hi)) = parse_range_attr(ctx, module, *rv)
                && lo >= 0
                && hi >= lo
            {
                return u64::try_from(hi).ok();
            }
        }
    }
    None
}

fn parse_range_attr(ctx: &Context, module: &Module, id: AttrId) -> Option<(i128, i128)> {
    let AttrValue::List(items, _) = ctx.get_attr(id)? else {
        return None;
    };
    if items.len() != 2 {
        return None;
    }
    let get_i = |a: &AttrValue| -> Option<i128> {
        match a {
            AttrValue::Int(i, _) => module.get_int(*i),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                AttrValue::Int(i, _) => module.get_int(*i),
                _ => None,
            },
            _ => None,
        }
    };
    Some((get_i(&items[0])?, get_i(&items[1])?))
}

/// 2. Promote bounded dynamic `memref.alloc(%n) : memref<?xT>` (`0 <= %n <= K`) to fixed stack
///    `memref.alloca() : memref<KxT>` + `memref.as_ptr` + `memref.from_ptr`.
fn promote_bounded_dynamic_allocs(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    max_bytes: u64,
    max_total: u64,
) -> u64 {
    struct DynPlan {
        alloc_op: OpId,
        buf_val: ValueId,
        n_val: ValueId,
        elem_ty: TypeId,
        mem_ty: TypeId,
        bound_k: u64,
        bytes: u64,
        entry_blk: BlockId,
        frees: Vec<OpId>,
    }

    let plans: Vec<DynPlan> = {
        let m = ed.module();
        let Some(&reg) = m.op(func).regions.first() else {
            return 0;
        };
        let Some(&entry_blk) = m.region(reg).blocks.first() else {
            return 0;
        };
        let mut out = Vec::new();
        for op in ops_under(m, func) {
            let d = m.op(op);
            if m.get_string(d.name) != "memref.alloc" || d.operands.len() != 1 || d.results.len() != 1
            {
                continue;
            }
            let buf_val = d.results[0].0;
            let mem_ty = m.value(buf_val).ty;
            let Some(Type::Memref { elem, dims, attrs }) = ctx.get_type(mem_ty.base()) else {
                continue;
            };
            if attrs.is_valid() || dims.len() != 1 || !matches!(dims[0], Dim::Dynamic) {
                continue;
            }
            let elem_ty = *elem;
            let Some(eb) = elem_bytes(m, ctx, elem_ty) else { continue };
            let n_val = d.operands[0].value;
            let Some(bound_k) = proven_nonneg_upper_bound(ctx, m, func, n_val) else {
                continue;
            };
            let cap_k = bound_k.max(1);
            let Some(bytes) = cap_k.checked_mul(eb) else { continue };
            if bytes > max_bytes {
                continue;
            }
            let Some(frees) = collect_non_escaping_frees(ed, ctx, buf_val, modes, None) else {
                continue;
            };
            out.push(DynPlan {
                alloc_op: op,
                buf_val,
                n_val,
                elem_ty,
                mem_ty,
                bound_k: cap_k,
                bytes,
                entry_blk,
                frees,
            });
        }
        out
    };

    let mut total_bytes = 0u64;
    let mut promoted = 0u64;
    let ptr_ty = ctx.intern_type(Type::Ptr);
    for p in plans {
        if !ed.module().ops.contains(p.alloc_op) || total_bytes + p.bytes > max_total {
            continue;
        }
        total_bytes += p.bytes;
        let loc = ed.module().op(p.alloc_op).loc;
        ed.set_loc(loc);

        // Allocate fixed `memref<KxT>` at entry block head (so stack frame never grows in loops).
        let stack_ty = ctx.intern_type(Type::Memref {
            elem: p.elem_ty,
            dims: SmallVec::from_slice(&[Dim::Fixed(p.bound_k)]),
            attrs: AttrId::INVALID,
        });
        let entry_place = match ed.module().block(p.entry_blk).head {
            h if h.is_valid() => Place::Before(h),
            _ => Place::End(p.entry_blk),
        };
        let alloca_op = ed.create_op_at(ctx, entry_place, "memref.alloca", &[], &[stack_ty], &[], &[]);
        let stack_val = ed.module().op(alloca_op).results[0].0;

        // Rewrap as `memref<?xT>` with exact dynamic length `%n` at the original `alloc` point!
        let as_ptr = ed.create_op_before(ctx, p.alloc_op, "memref.as_ptr", &[stack_val], &[ptr_ty], &[]);
        let ptr_val = ed.module().op(as_ptr).results[0].0;
        let from_ptr = ed.create_op_before(
            ctx,
            p.alloc_op,
            "memref.from_ptr",
            &[ptr_val, p.n_val],
            &[p.mem_ty],
            &[],
        );
        let view_val = ed.module().op(from_ptr).results[0].0;

        ed.replace_all_uses(p.buf_val, view_val);
        for free_op in p.frees {
            if ed.module().ops.contains(free_op) {
                ed.erase_op(free_op);
            }
        }
        ed.erase_op(p.alloc_op);
        promoted += 1;
    }
    promoted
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
    fn hoists_loop_invariant_scratch_alloc_and_dealloc_out_of_loop() {
        let src = r#"
func.func @repeated_scratch(%iters: index, %n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %res = scf.for %i = %c0 to %iters step %c1 iter_args(%acc = %z) -> (i64) {
    %tmp = memref.alloc(%n) : memref<?xi64>
    memref.store %acc, %tmp[%c0] : memref<?xi64>
    %v = memref.load %tmp[%c0] : memref<?xi64>
    memref.dealloc %tmp : memref<?xi64>
    %next = arith.addi %acc, %v : i64
    scf.yield %next : i64
  }
  func.return %res : i64
}
"#;
        let out = run_pipeline(src, "arena-promote, verify-structure, verify-types");
        let alloc_pos = out.find("memref.alloc(").expect("alloc");
        let for_pos = out.find("scf.for").expect("for");
        let dealloc_pos = out.find("memref.dealloc").expect("dealloc");
        let ret_pos = out.find("func.return").expect("return");
        assert!(alloc_pos < for_pos, "expected memref.alloc hoisted BEFORE scf.for:\n{out}");
        assert!(dealloc_pos > for_pos && dealloc_pos < ret_pos, "expected dealloc sunk AFTER scf.for:\n{out}");
    }

    #[test]
    fn promotes_bounded_dynamic_alloc_to_fixed_stack_alloca() {
        let src = r#"
func.func @bounded_buf(%n: index {range = [0, 64]}) -> i64 {
  %c0 = arith.constant 0 : index
  %c42 = arith.constant 42 : i64
  %tmp = memref.alloc(%n) : memref<?xi64>
  memref.store %c42, %tmp[%c0] : memref<?xi64>
  %v = memref.load %tmp[%c0] : memref<?xi64>
  memref.dealloc %tmp : memref<?xi64>
  func.return %v : i64
}
"#;
        let out = run_pipeline(src, "arena-promote, verify-structure, verify-types");
        assert!(!out.contains("memref.alloc("), "expected heap alloc eliminated:\n{out}");
        assert!(!out.contains("memref.dealloc"), "expected dealloc eliminated:\n{out}");
        assert!(out.contains("memref.alloca() : memref<64xi64>"), "expected fixed 64-elem stack alloca:\n{out}");
        assert!(out.contains("memref.from_ptr"), "{out}");
    }
}
