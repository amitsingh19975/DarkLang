//! Memory part of `gvn`: a value stored is not loaded again, and a store nobody reads is not made.
//!
//! For `memref.load` and `memref.store`. A load is forwarded from what is known on every path into its block (found
//! by dataflow over the function); a dead store is only found within a block:
//!
//! ```text
//! memref.store %x, %m[%i]          memref.store %x, %m[%i]
//! %a = memref.load %m[%i]    =>    (%a is %x)             a load of what was just stored or loaded
//! %b = memref.load %m[%i]          (%b is %x)
//!
//! memref.store %x, %m[%i]          (gone)                 a store overwritten before anything reads it
//! memref.store %y, %m[%i]          memref.store %y, %m[%i]
//! ```
//!
//! What a store may change decides what is still known after it, and that is where the ownership
//! modes pay off. Two places do not alias when they are
//! - the same buffer at indices that differ by a constant;
//! - different buffers, one of which is exclusive (an `{own}`, `{mut}` or `{out}` parameter: nothing
//!   else reaches it) or a local `alloc` / `alloca` that has not escaped, or both are local
//!   allocations, or one is a local allocation and the other a parameter.
//!
//! A call may write what it is given as `{mut}`, `{out}` or `{own}` (or with no mode), and what it can
//! reach of the rest. What survives it is what it cannot reach: a `{borrow}` parameter (read only for
//! the whole call), an exclusive parameter or a non-escaping local allocation not passed to it. An op
//! with effects this does not know ends everything.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
        types::{Dim, Type},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Place, UseSlot},
    passes::{
        ownership::parameter_modes,
        purity::{callee_name, points_at_memory, pure_functions},
    },
    rewrite::Matchers,
};

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) enum Idx {
    Const(i128),
    Val(ValueId),
}

/// A place: the memref value and the indices.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct Key(pub(super) ValueId, pub(super) Vec<Idx>);

struct CallFact {
    callee: IdentifierId,
    attrs: crate::parser::ir::ids::AttrId,
    operands: Vec<ValueId>,
    results: Vec<ValueId>,
    reads_memory: bool,
}

struct Fact {
    value: ValueId,
    /// The store that wrote it, while nothing has read it.
    store: Option<OpId>,
    read: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Root {
    /// A parameter marked `own`, `mut` or `out`: nothing else reaches it.
    Exclusive,
    /// A parameter marked `borrow`: read only.
    Borrowed,
    /// A parameter with no mode.
    Param,
    /// A `memref.alloc` or `memref.alloca` made here; whether it ever leaves.
    Local {
        escapes: bool,
    },
    Unknown,
}

/// What `forward` needs from the whole module: the functions, what the parameters of each say about aliasing, and
/// the functions that are pure. `None` when there is nothing to do (most programs touch no memref and make no call).
pub(super) struct Facts {
    functions: Vec<OpId>,
    modes: AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    pure: Purity,
}

/// The functions that are pure, and what a function that declares its effects (`@semantics(writes(a))`) may write.
pub(super) struct Purity {
    set: AHashSet<IdentifierId>,
    /// For a function with a declared effect summary: the parameters it writes or frees. It writes nothing else.
    writes: AHashMap<IdentifierId, Vec<usize>>,
}

impl Purity {
    fn contains(&self, c: &IdentifierId) -> bool {
        self.set.contains(c)
    }
}

pub(super) fn facts(module: &Module, ctx: &Context, target: OpId) -> Option<Facts> {
    let names = [
        "memref.load",
        "memref.store",
        "llvm.load",
        "llvm.store",
        "func.call",
    ]
    .map(|n| module.intern_string(n));
    if !module.ops.iter().any(|(_, op)| names.contains(&op.name)) {
        return None;
    }
    let root = module.root;
    let pure = pure_functions(module, ctx, root);
    let func = module.intern_string("func.func");
    let writes: AHashMap<IdentifierId, Vec<usize>> = ops_under(module, root)
        .into_iter()
        .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
        .filter_map(|o| Some((module.op(o).sym_name, super::purity::declared_writes(module, ctx, o)?)))
        .collect();
    let pure = Purity { set: pure, writes };
    let functions: Vec<OpId> = ops_under(module, target)
        .into_iter()
        .filter(|&o| module.op(o).name == func)
        .collect();
    let modes: AHashMap<IdentifierId, Vec<Option<&'static str>>> = ops_under(module, root)
        .into_iter()
        .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
        .filter_map(|o| Some((module.op(o).sym_name, parameter_modes(module, ctx, o)?)))
        .collect();
    Some(Facts {
        functions,
        modes,
        pure,
    })
}

/// Forwards loads, drops dead stores (intra- and cross-block), and recognizes canonical copy loops
/// (`scf.for` -> `memref.copy`): returns (loads/loops simplified, stores removed).
pub(super) fn forward(ed: &mut Editor<'_>, ctx: &Context, facts: &Facts) -> (u64, u64) {
    let (mut forwarded, mut dead) = (0u64, 0u64);
    // One DominanceInfo per round across all functions: its tables are module-sized, so allocating per function is O(F * M).
    let dom = crate::parser::analysis::DominanceInfo::default();
    for &f in &facts.functions {
        let Some(&region) = ed.module().op(f).regions.first() else {
            continue;
        };
        if !matches!(
            ed.module().region(region).kind,
            RegionKind::SsaCfg | RegionKind::Callable
        ) {
            continue;
        }
        let roots = roots_of(ed, ctx, f, region, &facts.modes, &allocations(ed.module(), f));
        forwarded += recognize_copy_loops(ed, ctx, f, &roots);
        let (fw, de) = function(ed, ctx, &dom, region, &roots, &facts.pure);
        forwarded += fw;
        dead += de;
        dead += cross_block_dse(ed, ctx, region, &roots);
    }
    (forwarded, dead)
}

#[derive(Clone, PartialEq, Eq)]
enum BufLen {
    Const(i128),
    Val(ValueId),
}

/// Returns `(elem_ty, known_len)` if `v` is a contiguous 1D `memref` whose length can be determined.
fn contiguous_1d_len(module: &Module, ctx: &Context, v: ValueId) -> Option<(crate::parser::ir::ids::TypeId, BufLen)> {
    let ty = module.value(v).ty;
    let Type::Memref { elem, dims, attrs } = ctx.get_type(ty.base())? else {
        return None;
    };
    if dims.len() != 1 || attrs.is_valid() {
        return None;
    }
    let elem = *elem;
    if let Dim::Fixed(n) = dims[0] {
        return Some((elem, BufLen::Const(n as i128)));
    }
    let m = Matchers::new(module, ctx);
    let mut cur = v;
    for _ in 0..8 {
        let def = m.defining_op(cur)?;
        let d = module.op(def);
        match module.get_string(d.name) {
            "memref.alloc" | "memref.alloca" if d.operands.len() == 1 => {
                let n = d.operands[0].value;
                return Some((
                    elem,
                    match m.const_int(n) {
                        Some(c) => BufLen::Const(c),
                        None => BufLen::Val(n),
                    },
                ));
            }
            "memref.from_ptr" if d.operands.len() == 2 => {
                let n = d.operands[1].value;
                return Some((
                    elem,
                    match m.const_int(n) {
                        Some(c) => BufLen::Const(c),
                        None => BufLen::Val(n),
                    },
                ));
            }
            "memref.cast" if d.operands.len() == 1 => {
                cur = d.operands[0].value;
            }
            _ => return None,
        }
    }
    None
}

/// Checks if `%ub` equals `buf`'s 1D length (either via `contiguous_1d_len` or `memref.dim %buf, 0`).
fn ub_matches_buf(module: &Module, ctx: &Context, ub: ValueId, buf: ValueId) -> Option<crate::parser::ir::ids::TypeId> {
    let ty = module.value(buf).ty;
    let Type::Memref { elem, dims, attrs } = ctx.get_type(ty.base())? else {
        return None;
    };
    if dims.len() != 1 || attrs.is_valid() {
        return None;
    }
    let elem = *elem;
    let m = Matchers::new(module, ctx);
    let ub_len = match m.const_int(ub) {
        Some(c) => BufLen::Const(c),
        None => BufLen::Val(ub),
    };
    if let Some((_, known)) = contiguous_1d_len(module, ctx, buf)
        && known == ub_len
    {
        return Some(elem);
    }
    // Check `ub = memref.dim %buf, 0`.
    if let Some(def) = m.defining_op(ub) {
        let d = module.op(def);
        if module.get_string(d.name) == "memref.dim"
            && d.operands.len() == 2
            && d.operands[0].value == buf
            && m.const_int(d.operands[1].value) == Some(0)
        {
            return Some(elem);
        }
    }
    None
}

/// Returns `(is_zero_or_i8_byte, elem_byte_size)` if storing `val` into a 1D contiguous memref
/// of `elem_ty` can be lowered to `llvm.intr.memset`.
fn memset_fill_info(
    module: &Module,
    ctx: &Context,
    val: ValueId,
    elem_ty: crate::parser::ir::ids::TypeId,
) -> Option<(Option<ValueId>, i128)> {
    let m = Matchers::new(module, ctx);
    match ctx.get_type(elem_ty.base())? {
        Type::Integer(8) => Some((Some(val), 1)),
        Type::Integer(bits) if matches!(bits, 16 | 32 | 64) => {
            (m.const_int(val) == Some(0)).then_some((None, (*bits / 8) as i128))
        }
        Type::Float(kind) => {
            let bytes = match kind {
                crate::parser::ir::types::FloatKind::F32 => 4,
                crate::parser::ir::types::FloatKind::F64 => 8,
                _ => return None,
            };
            let is_pos_zero = m.const_float(val).is_some_and(|f| f.to_bits() == 0);
            is_pos_zero.then_some((None, bytes))
        }
        _ => None,
    }
}

/// Loop idiom recognition: converts canonical 1D elementwise copy loops
/// `scf.for %i = 0 to %n step 1 { %v = memref.load %src[%i]; memref.store %v, %dst[%i]; scf.yield }`
/// into `memref.copy %src, %dst` (or erases them when `%src == %dst`), AND canonical 1D byte/zero
/// fill loops `scf.for %i = 0 to %n step 1 { memref.store %val, %dst[%i]; scf.yield }` into
/// `llvm.intr.memset`.
fn recognize_copy_loops(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    roots: &AHashMap<ValueId, Root>,
) -> u64 {
    enum Action {
        EraseNoop(OpId),
        ReplaceWithCopy(OpId, ValueId, ValueId),
        ReplaceWithMemset {
            op: OpId,
            dst: ValueId,
            ub: ValueId,
            byte_val: Option<ValueId>,
            elem_bytes: i128,
        },
    }

    let actions: Vec<Action> = {
        let m = ed.module();
        let matchers = Matchers::new(m, ctx);
        let alias = Alias { module: m, roots };
        let mut out = Vec::new();
        for op in ops_under(m, func) {
            let d = m.op(op);
            if m.get_string(d.name) != "scf.for"
                || !d.results.is_empty()
                || d.operands.len() != 3
                || d.regions.len() != 1
            {
                continue;
            }
            let (lb, ub, step) = (d.operands[0].value, d.operands[1].value, d.operands[2].value);
            if matchers.const_int(lb) != Some(0) || matchers.const_int(step) != Some(1) {
                continue;
            }
            let body_reg = d.regions[0];
            if m.region(body_reg).blocks.len() != 1 {
                continue;
            }
            let body_blk = m.region(body_reg).blocks[0];
            if m.block(body_blk).args.len() != 1 {
                continue;
            }
            let iv = m.block(body_blk).args[0];
            let body_ops: Vec<OpId> = m.block_ops(body_blk).collect();
            if body_ops.len() == 2 {
                // Canonical 1D fill loop: `memref.store %val, %dst[%i]; scf.yield` -> `llvm.intr.memset`
                let (store_op, yield_op) = (body_ops[0], body_ops[1]);
                let (st, yd) = (m.op(store_op), m.op(yield_op));
                if m.get_string(st.name) != "memref.store"
                    || m.get_string(yd.name) != "scf.yield"
                    || !yd.operands.is_empty()
                    || matchers.attr(store_op, "volatile").is_some()
                    || st.operands.len() != 3
                    || st.operands[2].value != iv
                {
                    continue;
                }
                let fill_val = st.operands[0].value;
                let dst = st.operands[1].value;
                // `fill_val` and `dst` must be loop-invariant (defined outside `body_blk`).
                let defined_in_body = |v: ValueId| match m.value(v).def {
                    ValueDef::OpResult { op: dop } => m.op(dop).parent == body_blk,
                    ValueDef::BlockArg { block, .. } => block == body_blk,
                    _ => false,
                };
                if defined_in_body(fill_val) || defined_in_body(dst) {
                    continue;
                }
                let Some(dst_elem) = ub_matches_buf(m, ctx, ub, dst) else {
                    continue;
                };
                if let Some((byte_val, elem_bytes)) = memset_fill_info(m, ctx, fill_val, dst_elem) {
                    out.push(Action::ReplaceWithMemset {
                        op,
                        dst,
                        ub,
                        byte_val,
                        elem_bytes,
                    });
                }
                continue;
            }
            if body_ops.len() != 3 {
                continue;
            }
            let (load_op, store_op, yield_op) = (body_ops[0], body_ops[1], body_ops[2]);
            let (ld, st, yd) = (m.op(load_op), m.op(store_op), m.op(yield_op));
            if m.get_string(ld.name) != "memref.load"
                || m.get_string(st.name) != "memref.store"
                || m.get_string(yd.name) != "scf.yield"
                || !yd.operands.is_empty()
                || matchers.attr(load_op, "volatile").is_some()
                || matchers.attr(store_op, "volatile").is_some()
                || ld.operands.len() != 2
                || ld.results.len() != 1
                || st.operands.len() != 3
            {
                continue;
            }
            let src = ld.operands[0].value;
            let dst = st.operands[1].value;
            let loaded_val = ld.results[0].0;
            if ld.operands[1].value != iv
                || st.operands[0].value != loaded_val
                || st.operands[2].value != iv
                || ed.uses().uses_of(loaded_val).len() != 1
            {
                continue;
            }
            if src == dst {
                out.push(Action::EraseNoop(op));
                continue;
            }
            let Some(src_elem) = ub_matches_buf(m, ctx, ub, src) else {
                continue;
            };
            let Some(dst_elem) = ub_matches_buf(m, ctx, ub, dst) else {
                continue;
            };
            if src_elem != dst_elem {
                continue;
            }
            let (rs, rd) = (alias.root(src), alias.root(dst));
            if rs != rd && alias.distinct(rs, rd) {
                out.push(Action::ReplaceWithCopy(op, src, dst));
            }
        }
        out
    };

    let mut count = 0u64;
    for act in actions {
        match act {
            Action::EraseNoop(op) => {
                if ed.module().ops.contains(op) {
                    ed.erase_op(op);
                    count += 1;
                }
            }
            Action::ReplaceWithCopy(op, src, dst) => {
                if ed.module().ops.contains(op) {
                    ed.create_op_at(
                        ctx,
                        Place::Before(op),
                        "memref.copy",
                        &[src, dst],
                        &[],
                        &[],
                        &[],
                    );
                    ed.erase_op(op);
                    count += 1;
                }
            }
            Action::ReplaceWithMemset { op, dst, ub, byte_val, elem_bytes } => {
                if !ed.module().ops.contains(op) {
                    continue;
                }
                let ptr_ty = ctx.intern_type(Type::Ptr);
                let i8_ty = ctx.intern_type(Type::Integer(8));
                let i64_ty = ctx.intern_type(Type::Integer(64));
                let ptr_op = ed.create_op_before(ctx, op, "memref.as_ptr", &[dst], &[ptr_ty], &[]);
                let ptr = ed.module().op(ptr_op).results[0].0;
                let byte = match byte_val {
                    Some(v) => v,
                    None => {
                        let z_id = ed.module().intern_int(0);
                        let inner = ctx.intern_attr(AttrValue::Int(
                            z_id,
                            crate::parser::ir::loc::TokenSpanIndex::INVALID,
                        ));
                        let typed = ctx.intern_attr(AttrValue::Typed {
                            value: inner,
                            ty: i8_ty,
                            span: crate::parser::ir::loc::TokenSpanIndex::INVALID,
                        });
                        let z_op = ed.create_op_before(
                            ctx,
                            op,
                            "arith.constant",
                            &[],
                            &[i8_ty],
                            &[("value", typed)],
                        );
                        ed.module().op(z_op).results[0].0
                    }
                };
                let count_i64 = if ed.module().value(ub).ty == i64_ty {
                    ub
                } else {
                    let c_op = ed.create_op_before(ctx, op, "arith.index_castui", &[ub], &[i64_ty], &[]);
                    ed.module().op(c_op).results[0].0
                };
                let total_bytes = if elem_bytes == 1 {
                    count_i64
                } else {
                    let s_id = ed.module().intern_int(elem_bytes);
                    let inner = ctx.intern_attr(AttrValue::Int(
                        s_id,
                        crate::parser::ir::loc::TokenSpanIndex::INVALID,
                    ));
                    let typed = ctx.intern_attr(AttrValue::Typed {
                        value: inner,
                        ty: i64_ty,
                        span: crate::parser::ir::loc::TokenSpanIndex::INVALID,
                    });
                    let s_op = ed.create_op_before(
                        ctx,
                        op,
                        "arith.constant",
                        &[],
                        &[i64_ty],
                        &[("value", typed)],
                    );
                    let stride = ed.module().op(s_op).results[0].0;
                    let m_op = ed.create_op_before(
                        ctx,
                        op,
                        "arith.muli",
                        &[count_i64, stride],
                        &[i64_ty],
                        &[],
                    );
                    ed.module().op(m_op).results[0].0
                };
                let false_attr = ctx.intern_attr(AttrValue::Bool(
                    false,
                    crate::parser::ir::loc::TokenSpanIndex::INVALID,
                ));
                ed.create_op_before(
                    ctx,
                    op,
                    "llvm.intr.memset",
                    &[ptr, byte, total_bytes],
                    &[],
                    &[("isVolatile", false_attr)],
                );
                ed.erase_op(op);
                count += 1;
            }
        }
    }
    count
}

/// Backward must-overwrite cross-block Dead Store Elimination.
///
/// Erases any non-volatile `memref.store` / `llvm.store` to `key` when EVERY path from that
/// store to function exit is guaranteed to overwrite `key` before any aliasing read, call that
/// may observe it, or unknown side effect.
fn cross_block_dse(
    ed: &mut Editor<'_>,
    ctx: &Context,
    region: RegionId,
    roots: &AHashMap<ValueId, Root>,
) -> u64 {
    let order = super::gvn::reverse_post_order(ed.module(), region);
    if order.len() < 2 {
        return 0;
    }
    let mut succs: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
    for &b in &order {
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            let s: Vec<BlockId> = ed
                .module()
                .op(tail)
                .successors
                .iter()
                .map(|succ| succ.block)
                .collect();
            succs.insert(b, s);
        } else {
            succs.insert(b, Vec::new());
        }
    }

    // `None` in the map represents Top (unvisited in must-analysis).
    let mut blk_in: AHashMap<BlockId, Written> = AHashMap::new();
    let mut converged = false;

    for _ in 0..ROUNDS {
        let mut changed = false;
        for &b in order.iter().rev() {
            let out_set = meet_succs(&succs[&b], &blk_in);
            let in_set = transfer_block_backward(ed.module(), ctx, b, roots, out_set, None);
            if blk_in.get(&b) != Some(&in_set) {
                blk_in.insert(b, in_set);
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return 0;
    }

    let mut dead_stores: Vec<OpId> = Vec::new();
    for &b in &order {
        let out_set = meet_succs(&succs[&b], &blk_in);
        transfer_block_backward(ed.module(), ctx, b, roots, out_set, Some(&mut dead_stores));
    }
    let mut removed = 0u64;
    for st in dead_stores {
        if ed.module().ops.contains(st) {
            ed.erase_op(st);
            removed += 1;
        }
    }
    removed
}

/// The places that are written again before anything reads them, and how many bytes from each are.
type Written = AHashMap<Key, u64>;

/// The bytes the store `op` writes. A store is made dead only by one that writes at least as many to the same place: a later store
/// of a struct's first field to the struct's address leaves the rest of an earlier store of the whole struct standing.
fn stored_size(module: &Module, ctx: &Context, op: OpId) -> Option<u64> {
    let value = module.op(op).operands.first()?.value;
    crate::parser::ir::layout::layout_of(module, ctx, module.value(value).ty).map(|l| l.size)
}

fn meet_succs(succ_list: &[BlockId], blk_in: &AHashMap<BlockId, Written>) -> Written {
    if succ_list.is_empty() {
        return Written::default();
    }
    // Only intersect visited successors; if none visited yet, return empty conservatively?
    // Wait: in a must-analysis over a loop, skipping unvisited back-edge successors corresponds
    // to Top, so a loop back-edge doesn't kill a guaranteed overwrite after a branch diamond.
    let mut iter = succ_list.iter().filter_map(|s| blk_in.get(s));
    let Some(first) = iter.next() else {
        return Written::default();
    };
    let mut res = first.clone();
    for other in iter {
        // written on every path: as much as the path that writes least
        res.retain(|k, size| match other.get(k) {
            Some(&s) => {
                *size = (*size).min(s);
                true
            }
            None => false,
        });
    }
    res
}

/// Whether a call with `operands` is guaranteed NOT to read `root`.
/// Unlike `survives_call` (which checks writes and allows `Borrowed`), a call CAN read a
/// `Borrowed` argument! Only `Exclusive` or non-escaping `Local` roots NOT passed to the call
/// are guaranteed unreadable by the call.
fn call_cannot_read(alias: &Alias<'_>, root: ValueId, operands: &[ValueId]) -> bool {
    let given = operands.iter().any(|&p| alias.root(p) == root);
    if given {
        return false;
    }
    matches!(alias.kind(root), Root::Exclusive | Root::Local { escapes: false })
}

fn transfer_block_backward(
    module: &Module,
    ctx: &Context,
    b: BlockId,
    roots: &AHashMap<ValueId, Root>,
    mut must_write: Written,
    mut dead_out: Option<&mut Vec<OpId>>,
) -> Written {
    use crate::parser::ir::flags::OpFlags;
    let alias = Alias { module, roots };
    let m = Matchers::new(module, ctx);
    let ops: Vec<OpId> = module.block_ops(b).collect();
    for &op in ops.iter().rev() {
        let d = module.op(op);
        let name = module.get_string(d.name);
        let operands: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
        match name {
            "memref.store" | "llvm.store" if operands.len() >= 2 => {
                if m.attr(op, "volatile").is_some() {
                    must_write.clear();
                    continue;
                }
                let key = key_of(&m, operands[1], &operands[2..]);
                // (a size that is not known neither is covered nor covers)
                let Some(size) = stored_size(module, ctx, op) else { continue };
                match must_write.get(&key) {
                    Some(&over) if over >= size => {
                        if let Some(dead) = dead_out.as_deref_mut() {
                            dead.push(op);
                        }
                    }
                    _ => {
                        must_write.insert(key, size);
                    }
                }
            }
            "memref.load" | "llvm.load" if !operands.is_empty() => {
                if m.attr(op, "volatile").is_some() {
                    must_write.clear();
                    continue;
                }
                let key = key_of(&m, operands[0], &operands[1..]);
                must_write.retain(|k, _| !alias.may_alias(k, &key));
            }
            "memref.copy" if operands.len() == 2 => {
                let src = Key(operands[0], Vec::new());
                must_write.retain(|k, _| !alias.may_alias_buffer(k, &src));
            }
            // through a value or by name, a call reads only what it can reach
            "func.call" | "func.call_indirect" => {
                must_write.retain(|k, _| call_cannot_read(&alias, alias.root(k.0), &operands));
            }
            _ => {
                let terminator = d.flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH);
                if !terminator && (d.flags.may_access_memory() || d.flags.has_side_effects()) {
                    must_write.clear();
                }
            }
        }
    }
    must_write
}

/// Partial redundancy of loads. A load that is the first thing a block does (nothing but pure ops and other loads
/// before it) of a place that is known at the end of all but one of the blocks that branch to it is made redundant
/// on that path too: the missing path loads it (it was going to anyway), and the block takes the value as an argument.
/// Round a loop this lifts the load out: the back edge passes the argument on, which makes it trivial, and what is left
/// is one load before the loop. Returns how many loads were replaced.
fn load_pre(
    ed: &mut Editor<'_>,
    ctx: &Context,
    dom: &crate::parser::analysis::DominanceInfo,
    region: RegionId,
    order: &[BlockId],
    outs: &AHashMap<BlockId, Known>,
) -> u64 {
    use crate::parser::ir::flags::OpFlags;
    if order.len() < 2 {
        return 0;
    }
    // every branch into each block: the op, which successor, the block it is in
    let mut edges: AHashMap<BlockId, Vec<(OpId, usize, BlockId)>> = AHashMap::new();
    let all: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    for &b in &all {
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            for (i, s) in ed.module().op(tail).successors.iter().enumerate() {
                edges.entry(s.block).or_default().push((tail, i, b));
            }
        }
    }
    let mut done = 0;
    // `outs` was found before any load here went: what it names may since have become a block argument
    let mut gone: AHashMap<ValueId, ValueId> = AHashMap::new();
    for &b in order.iter().skip(1) {
        let Some(into) = edges.get(&b).cloned() else {
            continue;
        };
        // a branch from a block nothing reaches would need an argument too, and has no value to give
        if into.len() < 2 || into.iter().any(|(_, _, p)| !outs.contains_key(p)) {
            continue;
        }
        let ops: Vec<OpId> = ed.module().block_ops(b).collect();
        for op in ops {
            let module = ed.module();
            let data = module.op(op);
            let name = module.get_string(data.name);
            let load = matches!(name, "memref.load" | "llvm.load")
                && data.results.len() == 1
                && !data.operands.is_empty();
            if !load {
                // anything but a pure op ends the stretch in which a load is certain to happen before an effect
                if data.flags.has_side_effects()
                    || data
                        .flags
                        .intersects(OpFlags::MAY_LOAD | OpFlags::MAY_STORE)
                {
                    break;
                }
                continue;
            }
            let no_attrs = match ctx.get_attr(data.attrs) {
                None => true,
                Some(AttrValue::Dict(items, _)) => items.is_empty(),
                Some(_) => false,
            };
            if !no_attrs {
                continue;
            }
            let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
            let (result, ty) = (data.results[0].0, module.value(data.results[0].0).ty);
            let key = key_of(&Matchers::new(module, ctx), operands[0], &operands[1..]);
            // what each predecessor knows about the place
            let mut value_in: AHashMap<BlockId, ValueId> = AHashMap::new();
            let mut missing: Vec<BlockId> = Vec::new();
            for &(_, _, p) in &into {
                if value_in.contains_key(&p) || missing.contains(&p) {
                    continue;
                }
                match outs.get(&p).and_then(|o| {
                    o.iter()
                        .find(|(k, v)| *k == key && module.value(*v).ty == ty)
                }) {
                    Some((_, v)) => {
                        let mut v = *v;
                        while let Some(&to) = gone.get(&v) {
                            v = to;
                        }
                        value_in.insert(p, v);
                    }
                    None => missing.push(p),
                }
            }
            let [lacking] = missing[..] else { continue };
            if value_in.is_empty() {
                continue;
            }
            // the only way out of the missing block is into this one, and the address is there to be read
            let tail = module.block_tail(lacking);
            let straight = tail.is_valid()
                && module.get_string(module.op(tail).name) == "cf.br"
                && module.op(tail).successors.len() == 1;
            if !straight
                || !operands
                    .iter()
                    .all(|&v| dom.value_dominates(module, v, tail))
            {
                continue;
            }
            let name = name.to_owned();
            let loaded = ed.create_op_before(ctx, tail, &name, &operands, &[ty], &[]);
            let new = ed.module().op(loaded).results[0].0;
            let arg = ed.add_block_arg(b, ty);
            for &(branch, succ, p) in &into {
                ed.append_successor_arg(
                    branch,
                    succ,
                    if p == lacking { new } else { value_in[&p] },
                );
            }
            ed.replace_all_uses(result, arg);
            ed.erase_op(op);
            gone.insert(result, arg);
            done += 1;
        }
    }
    done
}

/// Intersection of what is known at the end of each predecessor: a place and its value must be there on every one.
fn meet(outs: &[&Known]) -> Known {
    let Some((first, rest)) = outs.split_first() else {
        return Vec::new();
    };
    first
        .iter()
        .filter(|entry| rest.iter().all(|o| o.contains(entry)))
        .cloned()
        .collect()
}

/// Whether two sets of facts hold the same places and values (in any order).
fn same(a: &Known, b: &Known) -> bool {
    a.len() == b.len() && a.iter().all(|e| b.contains(e))
}

/// The most rounds the dataflow over a function's blocks may take before it gives up on knowledge across blocks.
const ROUNDS: usize = 12;

/// One function: what is known at the start of each block is what is known at the end of every block that branches
/// to it (found by iterating from "everything is known" down, as a must-analysis), and each block is then
/// optimized from that. Dead stores stay within a block: whether another path reads a store is not known here.
fn function(
    ed: &mut Editor<'_>,
    ctx: &Context,
    dom: &crate::parser::analysis::DominanceInfo,
    region: RegionId,
    roots: &AHashMap<ValueId, Root>,
    pure: &Purity,
) -> (u64, u64) {
    let order = super::gvn::reverse_post_order(ed.module(), region);
    let reachable: AHashSet<BlockId> = order.iter().copied().collect();
    let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
    for &b in &order {
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            for s in ed.module().op(tail).successors.iter() {
                preds.entry(s.block).or_default().push(b);
            }
        }
    }
    let mut replaced: AHashMap<ValueId, ValueId> = AHashMap::new();
    // what is known at the start and the end of each block, and whether the iteration settled
    let analyse = |ed: &mut Editor<'_>, replaced: &mut AHashMap<ValueId, ValueId>| {
        let mut outs: AHashMap<BlockId, Known> = AHashMap::new();
        let mut ins: AHashMap<BlockId, Known> = AHashMap::new();
        let mut converged = false;
        for _ in 0..ROUNDS {
            let mut changed = false;
            for (i, &b) in order.iter().enumerate() {
                let known = if i == 0 {
                    Vec::new()
                } else {
                    let seen: Vec<&Known> = preds
                        .get(&b)
                        .into_iter()
                        .flatten()
                        .filter_map(|p| outs.get(p))
                        .collect();
                    meet(&seen)
                };
                let (_, _, out) = block(ed, ctx, b, roots, pure, &known, false, replaced);
                ins.insert(b, known);
                if outs.get(&b).is_none_or(|old| !same(old, &out)) {
                    outs.insert(b, out);
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        (ins, outs, converged)
    };
    let (mut ins, mut outs, mut converged) = analyse(ed, &mut replaced);
    let mut partial = 0;
    if converged {
        partial = load_pre(ed, ctx, dom, region, &order, &outs);
        if partial > 0 {
            // the new loads and block arguments change what is known
            replaced.clear();
            (ins, outs, converged) = analyse(ed, &mut replaced);
        }
    }
    let _ = &outs;
    let (mut forwarded, mut dead) = (partial, 0);
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    // blocks in reverse post order first: a value one of them replaces is replaced in what the next ones start with
    let canon = |v: ValueId, replaced: &AHashMap<ValueId, ValueId>| {
        let mut v = v;
        while let Some(&to) = replaced.get(&v) {
            v = to;
        }
        v
    };
    for b in order
        .iter()
        .copied()
        .chain(blocks.into_iter().filter(|b| !reachable.contains(b)))
    {
        let entry: Known = match ins.get(&b).filter(|_| converged) {
            Some(known) => known
                .iter()
                .map(|(k, v)| {
                    let idx = k.1.iter().map(|i| match i {
                        Idx::Val(x) => Idx::Val(canon(*x, &replaced)),
                        c => c.clone(),
                    });
                    (
                        Key(canon(k.0, &replaced), idx.collect()),
                        canon(*v, &replaced),
                    )
                })
                .collect(),
            None => Vec::new(),
        };
        let (fw, de, _) = block(ed, ctx, b, roots, pure, &entry, true, &mut replaced);
        forwarded += fw;
        dead += de;
    }
    (forwarded, dead)
}

/// The ops of `func` that allocate: what [`roots_of`] takes, apart from it so that a pass that asks again and again in one
/// function, and makes no allocation in between, goes through the function once.
pub(super) fn allocations(module: &Module, func: OpId) -> Vec<OpId> {
    ops_under(module, func)
        .into_iter()
        .filter(|&op| matches!(module.get_string(module.op(op).name), "memref.alloc" | "memref.alloca" | "llvm.alloca"))
        .collect()
}

/// What each memref the function can name is, for the memrefs that start somewhere: the parameters
/// and the allocations.
pub(super) fn roots_of(
    ed: &Editor<'_>,
    ctx: &Context,
    func: OpId,
    region: RegionId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    allocations: &[OpId],
) -> AHashMap<ValueId, Root> {
    let module = ed.module();
    let mut roots = AHashMap::new();
    if let Some(entry) = module.region(region).blocks.first() {
        let own = parameter_modes(module, ctx, func).unwrap_or_default();
        for (i, arg) in module.block(*entry).args.iter().enumerate() {
            roots.insert(
                *arg,
                match own.get(i).copied().flatten() {
                    Some("own" | "mut" | "out") => Root::Exclusive,
                    Some("borrow") => Root::Borrowed,
                    _ => Root::Param,
                },
            );
        }
    }
    for &op in allocations {
        // (one the pass has erased since it was listed)
        if module.ops.contains(op)
            && let Some(&(v, _)) = module.op(op).results.first()
        {
            roots.insert(
                v,
                Root::Local {
                    escapes: escapes(ed, ctx, v, modes),
                },
            );
        }
    }
    roots
}

/// Whether the allocation `root` (or a view of it) is used for anything but looking at it and
/// writing into it, and lending it to a call that cannot keep it.
pub(super) fn escapes(
    ed: &Editor<'_>,
    ctx: &Context,
    root: ValueId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
) -> bool {
    let module = ed.module();
    let m = Matchers::new(module, ctx);
    let mut seen: AHashSet<ValueId> = AHashSet::new();
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for site in ed.uses().uses_of(v) {
            let UseSlot::Operand(i) = site.slot else {
                return true;
            };
            match (module.get_string(module.op(site.op).name), i) {
                ("memref.load" | "affine.load" | "vector.load" | "llvm.load", 0)
                | ("memref.store" | "affine.store" | "vector.store" | "llvm.store", 1)
                | ("memref.dim", 0)
                | ("memref.copy", _)
                | ("memref.dealloc", 0) => {}
                ("memref.cast" | "memref.subview" | "memref.view" | "memref.leak" | "llvm.getelementptr", 0) => {
                    match module.op(site.op).results.first() {
                        Some(&(view, _)) => work.push(view),
                        None => return true,
                    }
                }
                ("func.call", i) => {
                    let callee = match m.attr(site.op, "callee") {
                        Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
                        _ => None,
                    };
                    let mode = callee
                        .and_then(|c| modes.get(&c))
                        .and_then(|p| p.get(i as usize).copied().flatten());
                    if matches!(mode, None | Some("own")) {
                        return true;
                    }
                }
                _ => return true,
            }
        }
    }
    false
}

pub(super) struct Alias<'a> {
    pub(super) module: &'a Module,
    pub(super) roots: &'a AHashMap<ValueId, Root>,
}

impl Alias<'_> {
    /// The memref a view is a view of, through `cast` and `subview`.
    pub(super) fn root(&self, mut v: ValueId) -> ValueId {
        loop {
            let ValueDef::OpResult { op } = self.module.value(v).def else {
                return v;
            };
            let data = self.module.op(op);
            match (self.module.get_string(data.name), data.operands.first()) {
                ("memref.cast" | "memref.subview" | "memref.view" | "memref.leak" | "llvm.getelementptr", Some(src)) => {
                    v = src.value;
                }
                _ => return v,
            }
        }
    }

    fn kind(&self, v: ValueId) -> Root {
        self.roots.get(&v).copied().unwrap_or(Root::Unknown)
    }

    pub(super) fn may_alias(&self, a: &Key, b: &Key) -> bool {
        if a.0 == b.0 {
            // one buffer: the same place unless an index differs by a constant
            return !a
                .1
                .iter()
                .zip(&b.1)
                .any(|(x, y)| matches!((x, y), (Idx::Const(p), Idx::Const(q)) if p != q));
        }
        let (ra, rb) = (self.root(a.0), self.root(b.0));
        if ra == rb {
            return true;
        }
        !self.distinct(ra, rb)
    }

    /// Two different roots that cannot be the same memory.
    fn distinct(&self, a: ValueId, b: ValueId) -> bool {
        use Root::*;
        match (self.kind(a), self.kind(b)) {
            (Exclusive, _) | (_, Exclusive) => true,
            (Local { escapes: false }, _) | (_, Local { escapes: false }) => true,
            (Local { .. }, Local { .. }) => true,
            (Local { .. }, Param | Borrowed) | (Param | Borrowed, Local { .. }) => true,
            _ => false,
        }
    }

    /// Whether what is known of `root` is still true after a call that was given `passed`.
    pub(super) fn survives_call(&self, root: ValueId, passed: &[ValueId]) -> bool {
        let given = passed.iter().any(|&p| self.root(p) == root);
        match self.kind(root) {
            Root::Borrowed => true,
            Root::Exclusive | Root::Local { escapes: false } => !given,
            _ => false,
        }
    }
}

pub(super) fn key_of(m: &Matchers<'_>, memref: ValueId, indices: &[ValueId]) -> Key {
    Key(
        memref,
        indices
            .iter()
            .map(|&i| match m.const_int(i) {
                Some(c) => Idx::Const(c),
                None => Idx::Val(i),
            })
            .collect(),
    )
}

/// What is known of the places a block starts with: each place and the value in it.
type Known = Vec<(Key, ValueId)>;

/// One block: (loads removed, stores removed, what is known at its end). `entry` is what is known on every path in.
/// With `edit` off nothing changes: the block is only read, for what it leaves known.
fn block(
    ed: &mut Editor<'_>,
    ctx: &Context,
    b: BlockId,
    roots: &AHashMap<ValueId, Root>,
    pure: &Purity,
    entry: &[(Key, ValueId)],
    edit: bool,
    replaced: &mut AHashMap<ValueId, ValueId>,
) -> (u64, u64, Known) {
    let mut facts: Vec<(Key, Fact)> = entry
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                Fact {
                    value: *v,
                    store: None,
                    read: false,
                },
            )
        })
        .collect();
    // pure calls made, and whether they read memory (a write may change what they give)
    let mut calls: Vec<CallFact> = Vec::new();
    let (mut forwarded, mut dead) = (0u64, 0u64);
    let ops: Vec<OpId> = ed.module().block_ops(b).collect();
    for op in ops {
        let module = ed.module();
        let data = module.op(op);
        let name = module.get_string(data.name).to_owned();
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let alias = Alias { module, roots };
        let m = Matchers::new(module, ctx);
        match name.as_str() {
            // A volatile access happens as written: it is never forwarded, merged or dropped, and what it reads or writes is no fact for
            // a later access. It may read what other places hold, so their stores stay; a store may change what is known of them.
            "memref.load" | "llvm.load" | "memref.store" | "llvm.store" if m.attr(op, "volatile").is_some() => {
                for (_, f) in facts.iter_mut() {
                    f.read = true;
                }
                if name.ends_with("store") && operands.len() >= 2 {
                    let key = key_of(&m, operands[1], &operands[2..]);
                    calls.retain(|c| !c.reads_memory);
                    facts.retain(|(k, _)| !alias.may_alias(k, &key));
                }
            }
            "memref.load" | "llvm.load" if !operands.is_empty() && data.results.len() == 1 => {
                let key = key_of(&m, operands[0], &operands[1..]);
                let result = data.results[0].0;
                match facts.iter().find(|(k, _)| *k == key) {
                    Some((_, fact)) if module.value(fact.value).ty == module.value(result).ty => {
                        let value = fact.value;
                        if edit {
                            ed.replace_all_uses(result, value);
                            ed.erase_op(op);
                            replaced.insert(result, value);
                            forwarded += 1;
                        }
                    }
                    _ => {
                        // it may read what other places hold: their stores are read now
                        for (k, f) in facts.iter_mut() {
                            if alias.may_alias(k, &key) {
                                f.read = true;
                            }
                        }
                        facts.retain(|(k, _)| *k != key);
                        facts.push((
                            key,
                            Fact {
                                value: result,
                                store: None,
                                read: false,
                            },
                        ));
                    }
                }
            }
            "memref.store" | "llvm.store" if operands.len() >= 2 => {
                let key = key_of(&m, operands[1], &operands[2..]);
                calls.retain(|c| !c.reads_memory);
                let mut earlier: Option<OpId> = None;
                facts.retain(|(k, f)| {
                    if *k == key {
                        if !f.read {
                            earlier = f.store;
                        }
                        return false;
                    }
                    !alias.may_alias(k, &key)
                });
                facts.push((
                    key,
                    Fact {
                        value: operands[0],
                        store: Some(op),
                        read: false,
                    },
                ));
                let size = stored_size(ed.module(), ctx, op);
                if let Some(old) = earlier.filter(|&old| edit && size.is_some_and(|new| stored_size(ed.module(), ctx, old).is_some_and(|o| new >= o))) {
                    ed.erase_op(old);
                    dead += 1;
                }
            }
            "memref.copy" if operands.len() == 2 => {
                calls.retain(|c| !c.reads_memory);
                let (src, dst) = (Key(operands[0], Vec::new()), Key(operands[1], Vec::new()));
                // reads all of the source, writes all of the destination
                for (k, f) in facts.iter_mut() {
                    if alias.may_alias_buffer(k, &src) {
                        f.read = true;
                    }
                }
                facts.retain(|(k, _)| !alias.may_alias_buffer(k, &dst));
            }
            // an indirect call has no callee name: it is an unknown call, which still cannot reach a local nothing
            // lent or kept
            "func.call" | "func.call_indirect" => {
                let callee = callee_name(module, ctx, op);
                if let Some(c) = callee.filter(|c| pure.contains(c)) {
                    // the same call again, with nothing written in between, has the same results
                    let results: Vec<ValueId> = data.results.iter().map(|(r, _)| *r).collect();
                    let call_attrs = super::gvn::unlocated(ctx, data.attrs);
                    let same = calls.iter().find(|e| {
                        e.callee == c
                            && e.attrs == call_attrs
                            && e.operands == operands
                            && e.results.len() == results.len()
                            && e.results
                                .iter()
                                .zip(&results)
                                .all(|(a, b)| module.value(*a).ty == module.value(*b).ty)
                    });
                    if let Some(earlier) = same {
                        if edit {
                            let earlier = earlier.results.clone();
                            for (old, new) in results.iter().zip(earlier) {
                                ed.replace_all_uses(*old, new);
                                replaced.insert(*old, new);
                            }
                            ed.erase_op(op);
                            forwarded += 1;
                        }
                        continue;
                    }
                    // it reads what it is given, and writes nothing: what is known stays known
                    for (k, f) in facts.iter_mut() {
                        if !alias.survives_call(alias.root(k.0), &operands) {
                            f.read = true;
                        }
                    }
                    let reads_memory = operands.iter().any(|&v| points_at_memory(module, ctx, v));
                    calls.push(CallFact {
                        callee: c,
                        attrs: call_attrs,
                        operands: operands.clone(),
                        results,
                        reads_memory,
                    });
                } else if let Some(written) = callee.and_then(|c| pure.writes.get(&c)) {
                    // the callee declares what it writes (`@semantics(writes(a))`): only those arguments, and nothing else
                    let written: Vec<ValueId> = written.iter().filter_map(|&i| operands.get(i).copied()).collect();
                    let untouched = |root: ValueId| {
                        written.iter().all(|&p| {
                            let r = alias.root(p);
                            r != root && alias.distinct(r, root)
                        })
                    };
                    if !written.is_empty() {
                        calls.retain(|c| !c.reads_memory);
                    }
                    for (k, f) in facts.iter_mut() {
                        if !untouched(alias.root(k.0)) {
                            f.read = true;
                        }
                    }
                    facts.retain(|(k, _)| untouched(alias.root(k.0)));
                } else {
                    calls.retain(|c| !c.reads_memory);
                    for (k, f) in facts.iter_mut() {
                        if !alias.survives_call(alias.root(k.0), &operands) {
                            f.read = true;
                        }
                    }
                    facts.retain(|(k, _)| alias.survives_call(alias.root(k.0), &operands));
                }
            }
            "cf.assert" | "contract.requires" | "contract.ensures" | "arith.assume_range" | "llvm.intr.assume" => {
                // These ops may trap or guide the optimizer, but never mutate memory,
                // so known loaded/stored values stay valid across them.
                for (_, f) in facts.iter_mut() {
                    f.read = true;
                }
            }
            _ => {
                let flags = data.flags;
                let terminator = flags.intersects(
                    crate::parser::ir::flags::OpFlags::TERMINATOR
                        | crate::parser::ir::flags::OpFlags::BRANCH,
                );
                // an op with effects this does not know: nothing is known after it
                if !terminator && (flags.may_access_memory() || flags.has_side_effects()) {
                    facts.clear();
                    calls.retain(|c| !c.reads_memory);
                }
            }
        }
    }
    (
        forwarded,
        dead,
        facts.into_iter().map(|(k, f)| (k, f.value)).collect(),
    )
}

impl Alias<'_> {
    /// Whether the buffer `fact` is a place in may be (part of) the memref of `whole`.
    pub(super) fn may_alias_buffer(&self, fact: &Key, whole: &Key) -> bool {
        if fact.0 == whole.0 {
            return true;
        }
        let (ra, rb) = (self.root(fact.0), self.root(whole.0));
        ra == rb || !self.distinct(ra, rb)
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
        let pipeline = Pipeline::parse("gvn, verify-structure, verify-types", &registry)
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

    #[test]
    fn a_local_that_does_not_escape_is_known_across_an_indirect_call() {
        let text = after(
            "func.func @f(%g: () -> (), %x: i32) -> i32 {
               %c1 = arith.constant 1 : i64
               %p = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
               llvm.store %x, %p : i32, !llvm.ptr
               func.call_indirect %g() : () -> ()
               %v = llvm.load %p : !llvm.ptr -> i32
               func.return %v : i32
             }",
        );
        assert_eq!(count(&text, "llvm.load"), 0, "{text}");
    }

    #[test]
    fn a_load_taken_over_by_a_block_argument_is_not_handed_on_to_a_later_one() {
        // both `^head` and `^join` take their load as an argument; `^join` learns of the place from `^head`'s load, which
        // by then is that argument
        let text = after(
            "func.func private @write(memref<4xi32> {mut})\n\
             func.func @f(%m: memref<4xi32> {mut}, %c: i1) -> i32 {\n\
             %i = arith.constant 0 : index\n\
             cf.br ^head\n\
             ^head:\n\
             %x = memref.load %m[%i] : memref<4xi32>\n\
             cf.cond_br %c, ^straight, ^other\n\
             ^other:\n\
             func.call @write(%m) : (memref<4xi32>) -> ()\n\
             cf.br ^join\n\
             ^straight:\n\
             cf.br ^join\n\
             ^join:\n\
             %y = memref.load %m[%i] : memref<4xi32>\n\
             cf.cond_br %c, ^head, ^exit\n\
             ^exit:\n\
             func.return %y : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 2, "{text}");
    }

    const DECLS: &str = "func.func private @pure_read(memref<4xi32> {borrow}) -> i32\nfunc.func private @write(memref<4xi32> {mut})\nfunc.func private @mystery(memref<4xi32>)\n";

    fn count(text: &str, what: &str) -> usize {
        text.matches(what).count()
    }

    #[test]
    fn a_load_of_what_was_stored_or_loaded_is_the_value() {
        let text = after(
            "func.func @f(%m: memref<4xi32>, %x: i32, %i: index) -> i32 {\n memref.store %x, %m[%i] : memref<4xi32>\n \
            %a = memref.load %m[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %c = arith.addi %a, %b : i32\n func.return %c : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
        assert!(text.contains("arith.addi %x, %x"), "{text}");
        // a load with nothing before it stays, and the second of two is its value
        let text = after(
            "func.func @f(%m: memref<4xi32>, %i: index) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %c = arith.addi %a, %b : i32\n func.return %c : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 1, "{text}");
    }

    #[test]
    fn a_store_overwritten_before_it_is_read_is_not_made() {
        let text = after(
            "func.func @f(%m: memref<4xi32>, %x: i32, %y: i32, %i: index) {\n memref.store %x, %m[%i] : memref<4xi32>\n memref.store %y, %m[%i] : memref<4xi32>\n func.return\n}",
        );
        assert_eq!(count(&text, "memref.store"), 1, "{text}");
        assert!(text.contains("memref.store %y"), "{text}");
        // a call that may read it in between keeps it
        let text = after(&format!(
            "{DECLS}func.func @f(%m: memref<4xi32>, %x: i32, %y: i32, %i: index) {{\n memref.store %x, %m[%i] : memref<4xi32>\n \
            func.call @mystery(%m) : (memref<4xi32>) -> ()\n memref.store %y, %m[%i] : memref<4xi32>\n func.return\n}}"
        ));
        assert_eq!(count(&text, "memref.store"), 2, "{text}");
    }

    #[test]
    fn a_smaller_store_to_the_same_address_does_not_make_a_larger_one_dead() {
        // the second store writes the first 4 bytes of what the first wrote: the other 4 are still the first's
        let ty = "struct<a: i32, b: i32>";
        let same_block = format!(
            "func.func @f(%p: !llvm.ptr, %s: {ty}, %x: i32) {{\n llvm.store %s, %p : {ty}, !llvm.ptr\n llvm.store %x, %p : i32, !llvm.ptr\n func.return\n}}"
        );
        let text = after(&same_block);
        assert_eq!(count(&text, "llvm.store"), 2, "{text}");
        let across = format!(
            "func.func @f(%p: !llvm.ptr, %s: {ty}, %x: i32) {{\n llvm.store %s, %p : {ty}, !llvm.ptr\n cf.br ^next\n^next:\n llvm.store %x, %p : i32, !llvm.ptr\n func.return\n}}"
        );
        let text = after(&across);
        assert_eq!(count(&text, "llvm.store"), 2, "{text}");
        // the other way round the smaller one is wholly written over
        let larger = format!(
            "func.func @f(%p: !llvm.ptr, %s: {ty}, %x: i32) {{\n llvm.store %x, %p : i32, !llvm.ptr\n llvm.store %s, %p : {ty}, !llvm.ptr\n func.return\n}}"
        );
        let text = after(&larger);
        assert_eq!(count(&text, "llvm.store"), 1, "{text}");
    }

    #[test]
    fn a_store_elsewhere_ends_what_is_known_unless_it_cannot_alias() {
        // two exclusive buffers: a store to one leaves the other alone
        let text = after(&format!(
            "{DECLS}func.func @f(%a: memref<4xi32> {{mut}}, %b: memref<4xi32> {{mut}}, %x: i32, %i: index) -> i32 {{\n \
            memref.store %x, %a[%i] : memref<4xi32>\n memref.store %x, %b[%i] : memref<4xi32>\n %v = memref.load %a[%i] : memref<4xi32>\n func.return %v : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
        // two parameters that say nothing: they may be one buffer
        let text = after(
            "func.func @f(%a: memref<4xi32>, %b: memref<4xi32>, %x: i32, %y: i32, %i: index) -> i32 {\n \
            memref.store %x, %a[%i] : memref<4xi32>\n memref.store %y, %b[%i] : memref<4xi32>\n %v = memref.load %a[%i] : memref<4xi32>\n func.return %v : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 1, "{text}");
        // the same buffer at two constant indices are two places
        let text = after(
            "func.func @f(%a: memref<4xi32>, %x: i32, %y: i32) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
            memref.store %x, %a[%c0] : memref<4xi32>\n memref.store %y, %a[%c1] : memref<4xi32>\n %v = memref.load %a[%c0] : memref<4xi32>\n func.return %v : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
    }

    #[test]
    fn what_a_call_cannot_reach_survives_it() {
        // a borrowed buffer is not written by anyone during the call; an exclusive one not given to it either
        let text = after(&format!(
            "{DECLS}func.func @f(%r: memref<4xi32> {{borrow}}, %m: memref<4xi32> {{mut}}, %other: memref<4xi32> {{mut}}, %i: index) -> i32 {{\n \
            %a = memref.load %r[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n func.call @write(%other) : (memref<4xi32>) -> ()\n \
            %c = memref.load %r[%i] : memref<4xi32>\n %d = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %c, %d : i32\n %t = arith.addi %s, %a : i32\n %u = arith.addi %t, %b : i32\n func.return %u : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 2, "{text}");
        // the one given to the call is read again
        let text = after(&format!(
            "{DECLS}func.func @f(%m: memref<4xi32> {{mut}}, %i: index) -> i32 {{\n %a = memref.load %m[%i] : memref<4xi32>\n \
            func.call @write(%m) : (memref<4xi32> ) -> ()\n %b = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 2, "{text}");
    }

    const PURE: &str = "func.func private @get(memref<4xi32> {borrow}, index) -> i32 attributes {pure}\nfunc.func private @norm(i32, i32) -> i32 attributes {pure}\n";

    #[test]
    fn two_equal_pure_calls_are_one_unless_something_was_written_between() {
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %a: i32, %b: i32) -> i32 {{\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = func.call @norm(%a, %b) : (i32, i32) -> i32\n \
            %s = arith.addi %x, %y : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "func.call @norm"), 1, "{text}");
        // one that reads a buffer: a store in between changes what it gives
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %x: i32, %i: index) -> i32 {{\n %a = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n \
            memref.store %x, %m[%i] : memref<4xi32>\n %b = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "func.call @get"), 2, "{text}");
        // nothing between: one
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %i: index) -> i32 {{\n %a = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n \
            %b = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "func.call @get"), 1, "{text}");
    }

    #[test]
    fn a_pure_call_does_not_end_what_is_known_about_memory() {
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %x: i32, %i: index) -> i32 {{\n memref.store %x, %m[%i] : memref<4xi32>\n \
            %g = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n %v = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %g, %v : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
        // and it reads the store, so the store is not dead
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %x: i32, %y: i32, %i: index) -> i32 {{\n memref.store %x, %m[%i] : memref<4xi32>\n \
            %g = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n memref.store %y, %m[%i] : memref<4xi32>\n func.return %g : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.store"), 2, "{text}");
    }

    #[test]
    fn a_call_that_declares_what_it_writes_leaves_the_rest_known() {
        // `effects = "w:0"`: it writes its first argument and nothing else, so what is known of the second survives it
        let src = |attrs: &str| {
            format!(
                "func.func private @touch(memref<4xi32>, memref<4xi32>){attrs}\n\
                 func.func @f(%x: i32, %other: memref<4xi32> {{mut}}) -> i32 {{\n %z = arith.constant 0 : index\n %m = memref.alloca() : memref<4xi32>\n \
                 memref.store %x, %m[%z] : memref<4xi32>\n func.call @touch(%other, %m) : (memref<4xi32>, memref<4xi32>) -> ()\n \
                 %v = memref.load %m[%z] : memref<4xi32>\n func.return %v : i32\n}}"
            )
        };
        assert_eq!(count(&after(&src(" attributes {effects = \"w:0\"}")), "memref.load"), 0);
        // the second argument is the one written: the load stays
        assert_eq!(count(&after(&src(" attributes {effects = \"w:1\"}")), "memref.load"), 1);
        // nothing declared: the call may write both
        assert_eq!(count(&after(&src("")), "memref.load"), 1);
    }

    #[test]
    fn a_local_buffer_that_never_leaves_is_known_across_a_call() {
        let text = after(&format!(
            "{DECLS}func.func @f(%x: i32, %other: memref<4xi32> {{mut}}) -> i32 {{\n %z = arith.constant 0 : index\n %m = memref.alloca() : memref<4xi32>\n \
            memref.store %x, %m[%z] : memref<4xi32>\n func.call @write(%other) : (memref<4xi32>) -> ()\n %v = memref.load %m[%z] : memref<4xi32>\n func.return %v : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
    }

    #[test]
    fn cross_block_dse_drops_store_overwritten_on_every_exit_path() {
        let text = after(
            "func.func @f(%m: memref<4xi32> {mut}, %c: i1, %a: i32, %b: i32, %d: i32) {\n\
             %c0 = arith.constant 0 : index\n\
             memref.store %a, %m[%c0] : memref<4xi32>\n\
             cf.cond_br %c, ^left, ^right\n\
            ^left:\n\
             memref.store %b, %m[%c0] : memref<4xi32>\n\
             cf.br ^done\n\
            ^right:\n\
             memref.store %d, %m[%c0] : memref<4xi32>\n\
             cf.br ^done\n\
            ^done:\n\
             func.return\n\
            }",
        );
        // The initial store `%a` is overwritten on BOTH branches before any read -> eliminated!
        assert_eq!(count(&text, "memref.store"), 2, "{text}");
        assert!(!text.contains("memref.store %a"), "{text}");
    }

    #[test]
    fn copy_loop_idiom_becomes_memref_copy() {
        let text = after(
            "func.func @copy_static(%src: memref<16xi32> {borrow}, %dst: memref<16xi32> {mut}) {\n\
             %c0 = arith.constant 0 : index\n\
             %c16 = arith.constant 16 : index\n\
             %c1 = arith.constant 1 : index\n\
             scf.for %i = %c0 to %c16 step %c1 {\n\
               %v = memref.load %src[%i] : memref<16xi32>\n\
               memref.store %v, %dst[%i] : memref<16xi32>\n\
               scf.yield\n\
             }\n\
             func.return\n\
            }",
        );
        assert!(text.contains("memref.copy %src, %dst"), "{text}");
        assert!(!text.contains("scf.for"), "{text}");
    }

    #[test]
    fn fill_loop_idiom_becomes_llvm_memset() {
        let text = after(
            "func.func @zero_i64(%dst: memref<16xi64> {mut}) {\n\
             %c0 = arith.constant 0 : index\n\
             %c16 = arith.constant 16 : index\n\
             %c1 = arith.constant 1 : index\n\
             %z = arith.constant 0 : i64\n\
             scf.for %i = %c0 to %c16 step %c1 {\n\
               memref.store %z, %dst[%i] : memref<16xi64>\n\
               scf.yield\n\
             }\n\
             func.return\n\
            }\n\
            func.func @fill_bytes(%dst: memref<32xi8> {mut}, %b: i8) {\n\
             %c0 = arith.constant 0 : index\n\
             %c32 = arith.constant 32 : index\n\
             %c1 = arith.constant 1 : index\n\
             scf.for %i = %c0 to %c32 step %c1 {\n\
               memref.store %b, %dst[%i] : memref<32xi8>\n\
               scf.yield\n\
             }\n\
             func.return\n\
            }",
        );
        assert_eq!(count(&text, "llvm.intr.memset"), 2, "{text}");
        assert!(!text.contains("scf.for"), "{text}");
    }
}
