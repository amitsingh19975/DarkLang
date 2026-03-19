use ahash::{AHashMap, AHashSet};
use smallvec::SmallVec;

use crate::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{BinOp, BlockId, CastOp, CmpOp, HirFunc, HirId, HirNode, HirOp, InstrAttrs, UnaryOp},
        value::ConstVal,
    },
};

use super::pass::{FuncPass, PassContext, PassResult};

// =============================================================================
// MARK: InstCombinePass + ReassociatePass
//
// Architecture mirrors LLVM:
//
//   InstCombinePass  — worklist-driven peephole pass.  Constant folding is
//                      a sub-operation, not a separate pass.  Every node that
//                      can be simplified is queued; when a node is rewritten
//                      its users are re-queued so chains collapse in one run.
//
//   ReassociatePass  — rank-based expression-tree linearisation.  Collects all
//                      operands of an associative+commutative tree into a flat
//                      list, folds all constant entries together, sorts the
//                      remainder by ascending rank (constants first), then
//                      rebuilds a right-leaning binary tree.  This moves
//                      constants next to each other so InstCombine can fold
//                      them on the next run.
//
// Recommended pipeline:
//   InstCombine → Reassociate → InstCombine
//
// Transformations in InstCombinePass
// ────────────────────────────────────
//   BinOp
//     1. All-constant fold          3 + 5 → 8
//     2. Canonicalise               for commutative ops move const to RHS
//     3. Identity elements          x + 0, x * 1, x & -1, x | 0, x ^ 0, x << 0, …
//     4. Absorbing elements         x * 0 → 0, x & 0 → 0, x | -1 → -1
//     5. Idempotent / nilpotent     x & x → x, x | x → x, x ^ x → 0, x - x → 0
//     6. Strength reductions        x * 2^k → x << k
//                                   x /u 2^k → x >>l k
//                                   x %u 2^k → x & (2^k − 1)
//     7. Double negation / NOT      -(−x) → x, ~~x → x
//   UnaryOp
//     1. All-constant fold
//   Cmp
//     1. All-constant fold
//     2. x == x, x ≠ x, x ≤ x, …
//     3. x <u 0 → false, x ≥u 0 → true
//     4. Inverse of NOT(cmp)        not(x <s y) → x ≥s y  (via visit_not_of_cmp)
//   Cast
//     1. All-constant fold
//     2. Identity casts             zext i32 → i32 → nop
//     3. Cast chains                zext(trunc(x)) under dominance conditions
//   Select
//     1. Constant condition
//     2. select(c, x, x) → x
//   Branch
//     1. Constant condition → Jump
// =============================================================================

pub struct InstCombinePass;

impl FuncPass for InstCombinePass {
    fn name(&self) -> &'static str {
        "instcombine"
    }

    fn run(&mut self, fid: FuncId, analysis: &mut FuncAnalysis, ctx: &PassContext) -> PassResult {
        let mut func = {
            let mut m = ctx.module.borrow_mut();
            let attr = m.func_info(fid).attrs;
            let mut f = HirFunc::new();
            f.attrs = attr;
            std::mem::replace(m.func_info_mut(fid), f)
        };

        // Seed the worklist in RPO so def-before-use ordering gives fast convergence.
        let mut worklist: Vec<HirId> = func
            .rpo()
            .into_iter()
            .flat_map(|b| func.block(b).insts.iter().copied())
            .collect();

        let mut in_wl: AHashSet<HirId> = worklist.iter().copied().collect();
        let mut changed = false;

        while let Some(nid) = worklist.pop() {
            in_wl.remove(&nid);

            let Some(block) = func.block_of(nid) else {
                continue;
            };

            if let Some(replacement) = visit(&mut func, block, nid, ctx) {
                for u in func.users_of(nid) {
                    if in_wl.insert(u) {
                        worklist.push(u);
                    }
                }

                func.replace_uses(nid, replacement);
                func.neuter(nid);
                changed = true;
            }

            if let Some(target) = try_fold_branch(&func, nid) {
                func.node_mut(nid).op = HirOp::Jump { target };
                func.node_mut(nid).inputs.clear();
                changed = true;
            }
        }

        *ctx.module.borrow_mut().func_info_mut(fid) = func;

        if changed {
            analysis.on_node_changed();
        }
        PassResult {
            changed,
            errors: vec![],
        }
    }
}

pub struct ReassociatePass;

impl FuncPass for ReassociatePass {
    fn name(&self) -> &'static str {
        "reassociate"
    }

    fn run(&mut self, fid: FuncId, analysis: &mut FuncAnalysis, ctx: &PassContext) -> PassResult {
        let mut func = {
            let mut m = ctx.module.borrow_mut();
            let attr = m.func_info(fid).attrs;
            let mut f = HirFunc::new();
            f.attrs = attr;
            std::mem::replace(m.func_info_mut(fid), f)
        };

        let ranks = compute_ranks(&func);
        let mut changed = false;

        for bid in func.rpo() {
            let insts: Vec<HirId> = func.block(bid).insts.clone();

            for nid in insts {
                let op = match func.node(nid).op {
                    HirOp::BinOp(op)
                        if is_assoc_comm(
                            op,
                            ctx.fast_math || func.has_node_attr(nid, InstrAttrs::REASSOC),
                        ) =>
                    {
                        op
                    }
                    _ => continue,
                };

                // Only process the root of each tree — a node whose parent
                // also has the same op is not the root.
                if is_not_root(&func, nid, op) {
                    continue;
                }

                let ty = func.node(nid).ty;

                // ── Step 1: flatten the tree ───────────────────────────────────
                let mut flat: SmallVec<[FlatOp; 8]> = SmallVec::new();
                linearize(&func, nid, op, &mut flat);

                // ── Step 2: partition constants / variables ────────────────────
                let mut consts: SmallVec<[ConstVal; 4]> = SmallVec::new();
                let mut vars: SmallVec<[(HirId, u32); 8]> = SmallVec::new();

                for FlatOp { value, count } in &flat {
                    if let Some(c) = const_of(&func, *value) {
                        for _ in 0..*count {
                            consts.push(c.clone());
                        }
                    } else {
                        let r = *ranks.get(value).unwrap_or(&1);
                        for _ in 0..*count {
                            vars.push((*value, r));
                        }
                    }
                }

                // Nothing useful to do if there are fewer than 2 constants.
                if consts.len() < 2 {
                    continue;
                }
                // If every operand is a constant InstCombine handles it.
                if vars.is_empty() {
                    continue;
                }

                // ── Step 3: fold all constants to one ─────────────────────────
                let folded = match fold_const_list(op, consts, ty, ctx) {
                    Some(v) => v,
                    None => continue,
                };

                // ── Step 4: sort variables by ascending rank ───────────────────
                // Rank 0 = constants (always last after vars for locality), but
                // we append the single folded const manually so just sort vars.
                vars.sort_unstable_by_key(|&(_, r)| r);

                // ── Step 5: rebuild ────────────────────────────────────────────
                // Operand order: [var0, var1, …, folded_const]
                // Folded constant is last so it lands adjacent to the next
                // constant in a multi-tree expression, maximising further folds.
                let const_id = emit_const(&mut func, bid, ty, folded, nid);
                let operands: Vec<HirId> = vars
                    .iter()
                    .map(|&(id, _)| id)
                    .chain(std::iter::once(const_id))
                    .collect();

                rebuild_tree(&mut func, bid, nid, op, ty, &operands, nid);
                changed = true;
            }
        }

        *ctx.module.borrow_mut().func_info_mut(fid) = func;

        if changed {
            analysis.on_node_changed();
        }
        PassResult {
            changed,
            errors: vec![],
        }
    }
}

// =============================================================================
// MARK: visit — top-level dispatcher
// =============================================================================

fn visit(func: &mut HirFunc, block: BlockId, nid: HirId, ctx: &PassContext) -> Option<HirId> {
    let ty = func.node(nid).ty;
    match func.node(nid).op.clone() {
        HirOp::BinOp(op) => visit_binop(func, block, nid, op, ty, ctx),
        HirOp::UnaryOp(op) => visit_unary(func, block, nid, op, ty, ctx),
        HirOp::Cmp(op) => visit_cmp(func, block, nid, op, ctx),
        HirOp::Cast(op) => visit_cast(func, block, nid, op, ty, ctx),
        HirOp::Select => visit_select(func, nid, ctx),
        _ => None,
    }
}

// =============================================================================
// MARK: visit_binop
// =============================================================================

fn visit_binop(
    func: &mut HirFunc,
    block: BlockId,
    nid: HirId,
    op: BinOp,
    ty: TypeId,
    ctx: &PassContext,
) -> Option<HirId> {
    let (lhs, rhs) = {
        let n = func.node(nid);
        (n.inputs[0], n.inputs[1])
    };

    let lc = const_of(func, lhs);
    let rc = const_of(func, rhs);

    // ── 1. All-constant fold ──────────────────────────────────────────────────
    if let (Some(l), Some(r)) = (lc.clone(), rc.clone()) {
        if let Some(v) = fold_binop_const(op, l, r, ty, ctx) {
            return Some(emit_const(func, block, ty, v, nid));
        }
    }

    // ── 2. Canonicalise: for commutative ops move const to RHS ───────────────
    // After this point `var_id` is the non-constant operand, `c` is the const.
    let (var_id, c) = match (&lc, &rc) {
        (None, Some(c)) => (lhs, c.clone()),
        (Some(c), None) if is_commutative(op) => (rhs, c.clone()),
        _ => return visit_binop_nonconst(func, block, nid, op, ty, lhs, rhs, ctx),
    };

    // ── 3. Identity elements ──────────────────────────────────────────────────
    if is_identity_for(op, &c) {
        return Some(var_id);
    }

    // ── 4. Absorbing elements ─────────────────────────────────────────────────
    if let Some(absorb) = absorbing_result(op, &c, func, block, ty, nid) {
        return Some(absorb);
    }

    // ── 6. Strength reductions ────────────────────────────────────────────────
    if let Some(sr) = strength_reduce(func, block, op, ty, var_id, &c, nid) {
        return Some(sr);
    }

    None
}

/// Peepholes that don't need a const operand — both inputs are variables.
fn visit_binop_nonconst(
    func: &mut HirFunc,
    block: BlockId,
    nid: HirId,
    op: BinOp,
    ty: TypeId,
    lhs: HirId,
    rhs: HirId,
    _ctx: &PassContext,
) -> Option<HirId> {
    // ── 5. Idempotent / nilpotent (same operand both sides) ───────────────────
    if lhs == rhs {
        match op {
            // x & x → x,  x | x → x
            BinOp::And | BinOp::Or => return Some(lhs),
            // x ^ x → 0,  x - x → 0
            BinOp::Xor | BinOp::Sub => {
                return Some(emit_const(func, block, ty, zero_const(ty), nid));
            }
            // x /s x → 1,  x /u x → 1  (when non-zero, but we can't know here)
            // too speculative without a non-zero proof — skip
            _ => {}
        }
    }

    // ── 7. Double negation: -(−x) → x ────────────────────────────────────────
    if op == BinOp::Sub {
        // 0 - (0 - x)  →  x
        if let Some(ConstVal::Int(0) | ConstVal::UInt(0)) = const_of(func, lhs) {
            let inner = func.node(rhs);
            if inner.op == HirOp::BinOp(BinOp::Sub) {
                if let Some(ConstVal::Int(0) | ConstVal::UInt(0)) = const_of(func, inner.inputs[0])
                {
                    return Some(inner.inputs[1]);
                }
            }
        }
    }

    // ── NOT of a comparison: not(x <s y) → x ≥s y ───────────────────────────
    if op == BinOp::Xor {
        if let Some(ConstVal::Int(-1) | ConstVal::UInt(u128::MAX)) = const_of(func, rhs) {
            if let HirOp::Cmp(cmp_op) = func.node(lhs).op {
                let inv = invert_cmp(cmp_op)?;
                let cmp_node = func.node(lhs);
                let new_cmp = emit_binop(
                    func,
                    block,
                    HirOp::Cmp(inv),
                    ty,
                    cmp_node.inputs[0],
                    cmp_node.inputs[1],
                    nid,
                );
                return Some(new_cmp);
            }
        }
    }

    None
}

// =============================================================================
// MARK: visit_unary
// =============================================================================

fn visit_unary(
    func: &mut HirFunc,
    block: BlockId,
    nid: HirId,
    op: UnaryOp,
    ty: TypeId,
    ctx: &PassContext,
) -> Option<HirId> {
    let src_id = func.node(nid).inputs[0];

    // All-constant fold.
    if let Some(c) = const_of(func, src_id) {
        return fold_unary_const(op, c, ty, ctx).map(|v| emit_const(func, block, ty, v, nid));
    }

    // ~~x → x
    if op == UnaryOp::Not {
        if let HirOp::UnaryOp(UnaryOp::Not) = func.node(src_id).op {
            return Some(func.node(src_id).inputs[0]);
        }
    }

    // FNeg(FNeg(x)) → x
    if op == UnaryOp::FNeg {
        if let HirOp::UnaryOp(UnaryOp::FNeg) = func.node(src_id).op {
            return Some(func.node(src_id).inputs[0]);
        }
    }

    // Neg(Neg(x)) → x   (two's complement negation)
    if op == UnaryOp::Neg {
        if let HirOp::UnaryOp(UnaryOp::Neg) = func.node(src_id).op {
            return Some(func.node(src_id).inputs[0]);
        }
    }

    None
}

// =============================================================================
// MARK: visit_cmp
// =============================================================================

fn visit_cmp(
    func: &mut HirFunc,
    block: BlockId,
    nid: HirId,
    op: CmpOp,
    _ctx: &PassContext,
) -> Option<HirId> {
    let (lhs, rhs) = {
        let n = func.node(nid);
        (n.inputs[0], n.inputs[1])
    };
    let lc = const_of(func, lhs);
    let rc = const_of(func, rhs);

    // All-constant fold.
    if let (Some(l), Some(r)) = (lc, rc) {
        return fold_cmp_const(op, l, r)
            .map(|b| emit_const(func, block, TypeId::BOOL, ConstVal::Bool(b), nid));
    }

    // x == x, x != x, x ≤ x, x ≥ x, etc.
    if lhs == rhs {
        let result = match op {
            CmpOp::Eq
            | CmpOp::Sle
            | CmpOp::Sge
            | CmpOp::Ule
            | CmpOp::Uge
            | CmpOp::FOeq
            | CmpOp::FOle
            | CmpOp::FOge => Some(true),
            CmpOp::Ne
            | CmpOp::Slt
            | CmpOp::Sgt
            | CmpOp::Ult
            | CmpOp::Ugt
            | CmpOp::FOne
            | CmpOp::FOlt
            | CmpOp::FOgt => Some(false),
            // Unordered: can't fold without NaN knowledge.
            _ => None,
        };
        if let Some(b) = result {
            return Some(emit_const(
                func,
                block,
                TypeId::BOOL,
                ConstVal::Bool(b),
                nid,
            ));
        }
    }

    // x <u 0 → false,  x ≥u 0 → true  (unsigned value cannot be negative)
    if let Some(rc) = const_of(func, rhs) {
        if matches!(rc, ConstVal::Int(0) | ConstVal::UInt(0)) {
            match op {
                CmpOp::Ult => {
                    return Some(emit_const(
                        func,
                        block,
                        TypeId::BOOL,
                        ConstVal::Bool(false),
                        nid,
                    ));
                }
                CmpOp::Uge => {
                    return Some(emit_const(
                        func,
                        block,
                        TypeId::BOOL,
                        ConstVal::Bool(true),
                        nid,
                    ));
                }
                _ => {}
            }
        }
    }

    None
}

// =============================================================================
// MARK: visit_cast
// =============================================================================

fn visit_cast(
    func: &mut HirFunc,
    block: BlockId,
    nid: HirId,
    op: CastOp,
    ty: TypeId,
    ctx: &PassContext,
) -> Option<HirId> {
    // Cast encoding: inputs[0] = src_TypeId (as a type-tag node), inputs[1] = value.
    let src_id = func.node(nid).inputs[1];

    // All-constant fold.
    if let Some(c) = const_of(func, src_id) {
        return fold_cast_const(op, c, ty, ctx).map(|v| emit_const(func, block, ty, v, nid));
    }

    // Identity cast: same src and dst type → drop.
    let src_ty = func.node(src_id).ty;
    if src_ty == ty {
        match op {
            CastOp::Zext
            | CastOp::Sext
            | CastOp::TruncInt
            | CastOp::Bitcast
            | CastOp::FpExt
            | CastOp::FpTrunc => return Some(src_id),
            _ => {}
        }
    }

    // zext(trunc(x, narrow), wide) → x   when wide == x's original type
    // (safe only when the trunc just drops bits we were going to re-add)
    if op == CastOp::Zext {
        if let HirOp::Cast(CastOp::TruncInt) = func.node(src_id).op {
            let original = func.node(src_id).inputs[1];
            if func.node(original).ty == ty {
                return Some(original);
            }
        }
    }

    None
}

// =============================================================================
// MARK: visit_select
// =============================================================================

fn visit_select(func: &mut HirFunc, nid: HirId, _ctx: &PassContext) -> Option<HirId> {
    let node = func.node(nid);
    let (cond, a, b) = (node.inputs[0], node.inputs[1], node.inputs[2]);
    // select(true, a, b) → a,  select(false, a, b) → b
    if let Some(c) = const_of(func, cond) {
        return match c {
            ConstVal::Bool(true) => Some(a),
            ConstVal::Bool(false) => Some(b),
            _ => None,
        };
    }

    // select(cond, x, x) → x
    if a == b {
        return Some(a);
    }
    None
}

// =============================================================================
// MARK: Identity / absorbing / strength-reduce helpers
// =============================================================================

fn is_identity_for(op: BinOp, c: &ConstVal) -> bool {
    use BinOp::*;
    let is_zero = matches!(c, ConstVal::Int(0) | ConstVal::UInt(0));
    let is_one = matches!(c, ConstVal::Int(1) | ConstVal::UInt(1));
    let is_all_one = matches!(c, ConstVal::Int(-1) | ConstVal::UInt(u128::MAX));
    let is_fzero = matches!(c, ConstVal::Float(f) if *f == 0.0);
    let is_fone = matches!(c, ConstVal::Float(f) if *f == 1.0);
    match op {
        // x + 0 → x,  x - 0 → x,  x | 0 → x,  x ^ 0 → x
        Add | Sub | Or | Xor | Shl | LShr | AShr => is_zero,
        // x * 1 → x
        Mul => is_one,
        // x & -1 → x
        And => is_all_one,
        // x f+ 0 → x
        FAdd => is_fzero,
        // x f* 1 → x
        FMul => is_fone,
        _ => false,
    }
}

fn absorbing_result(
    op: BinOp,
    c: &ConstVal,
    func: &mut HirFunc,
    block: BlockId,
    ty: TypeId,
    before: HirId,
) -> Option<HirId> {
    use BinOp::*;
    let is_zero = matches!(c, ConstVal::Int(0) | ConstVal::UInt(0));
    let is_all_one = matches!(c, ConstVal::Int(-1) | ConstVal::UInt(u128::MAX));
    let is_fzero = matches!(c, ConstVal::Float(f) if *f == 0.0);
    match op {
        // x * 0 → 0,  x & 0 → 0
        Mul | And if is_zero => Some(emit_const(func, block, ty, c.clone(), before)),
        // x | -1 → -1
        Or if is_all_one => Some(emit_const(func, block, ty, c.clone(), before)),
        // x f* 0 → 0  (only for non-NaN, but constant 0.0 is not NaN)
        FMul if is_fzero => Some(emit_const(func, block, ty, c.clone(), before)),
        _ => None,
    }
}

fn strength_reduce(
    func: &mut HirFunc,
    block: BlockId,
    op: BinOp,
    ty: TypeId,
    var_id: HirId,
    c: &ConstVal,
    before: HirId,
) -> Option<HirId> {
    match op {
        // x * 2^k  →  x << k
        BinOp::Mul => {
            let k = exact_log2(c)?;
            let shift = emit_const(func, block, ty, ConstVal::Int(k as i128), before);
            Some(emit_binop(
                func,
                block,
                HirOp::BinOp(BinOp::Shl),
                ty,
                var_id,
                shift,
                before,
            ))
        }
        // x /u 2^k  →  x >>l k
        BinOp::UDiv => {
            let k = exact_log2(c)?;
            let shift = emit_const(func, block, ty, ConstVal::Int(k as i128), before);
            Some(emit_binop(
                func,
                block,
                HirOp::BinOp(BinOp::LShr),
                ty,
                var_id,
                shift,
                before,
            ))
        }
        // x %u 2^k  →  x & (2^k − 1)
        BinOp::URem => {
            let k = exact_log2(c)?;
            let mask_val = (1u128 << k) - 1;
            let mask = emit_const(func, block, ty, ConstVal::UInt(mask_val), before);
            Some(emit_binop(
                func,
                block,
                HirOp::BinOp(BinOp::And),
                ty,
                var_id,
                mask,
                before,
            ))
        }
        // x << 0 already handled by identity; x << const handled by fold.
        _ => None,
    }
}

fn try_fold_branch(func: &HirFunc, nid: HirId) -> Option<BlockId> {
    let node = func.node(nid);
    if let HirOp::Branch { t, f } = node.op {
        let cond = const_of(func, node.inputs[0])?;
        match cond {
            ConstVal::Bool(true) => Some(t),
            ConstVal::Bool(false) => Some(f),
            _ => None,
        }
    } else {
        None
    }
}

fn const_of(func: &HirFunc, id: HirId) -> Option<ConstVal> {
    match &func.node(id).op {
        HirOp::Const(v) => Some(v.clone()),
        _ => None,
    }
}

fn fold_binop_const(
    op: BinOp,
    l: ConstVal,
    r: ConstVal,
    ty: TypeId,
    ctx: &PassContext,
) -> Option<ConstVal> {
    use BinOp::*;
    use ConstVal::*;

    let ty = ctx.module.borrow().module.types.get(&ty);
    let bits = ty.bit_width as u32;

    let mask: u128 = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };

    let to_s = |v: &ConstVal| -> Option<i128> {
        match v {
            Int(i) => Some(*i),
            UInt(u) => Some(*u as i128),
            Bool(b) => Some(*b as i128),
            _ => None,
        }
    };
    let to_u = |v: &ConstVal| -> Option<u128> {
        match v {
            Int(i) => Some(*i as u128),
            UInt(u) => Some(*u),
            Bool(b) => Some(*b as u128),
            _ => None,
        }
    };
    let wrap_s = |v: i128| -> ConstVal {
        let masked = (v as u128) & mask;
        if bits < 128 {
            let sign = 1u128 << (bits - 1);
            if masked & sign != 0 {
                return Int((masked | !mask) as i128);
            }
        }
        Int(masked as i128)
    };
    let wrap_u = |v: u128| -> ConstVal { UInt(v & mask) };

    match op {
        Add => Some(wrap_s(to_s(&l)?.wrapping_add(to_s(&r)?))),
        Sub => Some(wrap_s(to_s(&l)?.wrapping_sub(to_s(&r)?))),
        Mul => Some(wrap_s(to_s(&l)?.wrapping_mul(to_s(&r)?))),
        SDiv => {
            let d = to_s(&r)?;
            if d == 0 {
                return None;
            }
            Some(wrap_s(to_s(&l)?.wrapping_div(d)))
        }
        UDiv => {
            let d = to_u(&r)?;
            if d == 0 {
                return None;
            }
            Some(wrap_u(to_u(&l)? / d))
        }
        SRem => {
            let d = to_s(&r)?;
            if d == 0 {
                return None;
            }
            Some(wrap_s(to_s(&l)?.wrapping_rem(d)))
        }
        URem => {
            let d = to_u(&r)?;
            if d == 0 {
                return None;
            }
            Some(wrap_u(to_u(&l)? % d))
        }
        Shl => {
            let s = to_u(&r)? % bits as u128;
            Some(wrap_s((to_s(&l)? as u128).wrapping_shl(s as u32) as i128))
        }
        LShr => {
            let s = to_u(&r)? % bits as u128;
            Some(wrap_u((to_u(&l)? & mask) >> s))
        }
        AShr => {
            let s = to_u(&r)? % bits as u128;
            Some(wrap_s(sign_extend_u128(to_u(&l)? & mask, bits) >> s))
        }
        And => Some(wrap_s(to_s(&l)? & to_s(&r)?)),
        Or => Some(wrap_s(to_s(&l)? | to_s(&r)?)),
        Xor => Some(wrap_s(to_s(&l)? ^ to_s(&r)?)),
        Rol => {
            let s = (to_u(&r)? % bits as u128) as u32;
            let v = to_u(&l)? & mask;
            Some(wrap_u(if s == 0 {
                v
            } else {
                (v << s | v >> (bits - s)) & mask
            }))
        }
        Ror => {
            let s = (to_u(&r)? % bits as u128) as u32;
            let v = to_u(&l)? & mask;
            Some(wrap_u(if s == 0 {
                v
            } else {
                (v >> s | v << (bits - s)) & mask
            }))
        }
        SMin => {
            let (a, b) = (to_s(&l)?, to_s(&r)?);
            Some(wrap_s(a.min(b)))
        }
        SMax => {
            let (a, b) = (to_s(&l)?, to_s(&r)?);
            Some(wrap_s(a.max(b)))
        }
        UMin => {
            let (a, b) = (to_u(&l)?, to_u(&r)?);
            Some(wrap_u(a.min(b)))
        }
        UMax => {
            let (a, b) = (to_u(&l)?, to_u(&r)?);
            Some(wrap_u(a.max(b)))
        }
        SAddSat => {
            let (a, b) = (to_s(&l)?, to_s(&r)?);
            let lo = sign_extend_u128(0, bits);
            let hi = (1i128 << (bits - 1)) - 1;
            Some(wrap_s(a.saturating_add(b).clamp(lo, hi)))
        }
        UAddSat => {
            let (a, b) = (to_u(&l)?, to_u(&r)?);
            Some(wrap_u(a.saturating_add(b).min(mask)))
        }
        SSubSat => {
            let (a, b) = (to_s(&l)?, to_s(&r)?);
            let lo = sign_extend_u128(0, bits);
            let hi = (1i128 << (bits - 1)) - 1;
            Some(wrap_s(a.saturating_sub(b).clamp(lo, hi)))
        }
        USubSat => {
            let (a, b) = (to_u(&l)?, to_u(&r)?);
            Some(wrap_u(a.saturating_sub(b)))
        }
        FAdd => Some(Float(as_f64(&l)? + as_f64(&r)?)),
        FSub => Some(Float(as_f64(&l)? - as_f64(&r)?)),
        FMul => Some(Float(as_f64(&l)? * as_f64(&r)?)),
        FDiv => Some(Float(as_f64(&l)? / as_f64(&r)?)),
        FRem => Some(Float(as_f64(&l)? % as_f64(&r)?)),
        FMin => Some(Float(as_f64(&l)?.min(as_f64(&r)?))),
        FMax => Some(Float(as_f64(&l)?.max(as_f64(&r)?))),
        FCopySign => Some(Float(as_f64(&l)?.copysign(as_f64(&r)?))),
    }
}

fn fold_unary_const(op: UnaryOp, src: ConstVal, ty: TypeId, ctx: &PassContext) -> Option<ConstVal> {
    use ConstVal::*;
    use UnaryOp::*;

    let ty = ctx.module.borrow().module.types.get(&ty);
    let bits = ty.bit_width as u32;

    let mask: u128 = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let to_u = |v: &ConstVal| -> Option<u128> {
        match v {
            Int(i) => Some(*i as u128),
            UInt(u) => Some(*u),
            _ => None,
        }
    };

    match op {
        Neg => match &src {
            Int(i) => Some(Int(i.wrapping_neg())),
            UInt(u) => Some(UInt(u.wrapping_neg())),
            _ => None,
        },
        Not => Some(UInt((!to_u(&src)?) & mask)),
        Clz => {
            let v = to_u(&src)? & mask;
            // CLZ of value masked to `bits` width: leading zeros within the field.
            let extra = 128 - bits;
            Some(Int(
                (v.leading_zeros().saturating_sub(extra)).min(bits) as i128
            ))
        }
        Ctz => {
            let v = to_u(&src)? & mask;
            // Fill upper bits so trailing_zeros only counts within the field.
            let fill: u128 = if bits < 128 { u128::MAX << bits } else { 0 };
            Some(Int((v | fill).trailing_zeros().min(bits) as i128))
        }
        Popcnt => Some(Int((to_u(&src)? & mask).count_ones() as i128)),
        Bswap => {
            let v = to_u(&src)?;
            let swapped: u128 = match bits {
                16 => ((v & 0xFF) << 8 | (v >> 8)) & 0xFFFF,
                32 => (v as u32).swap_bytes() as u128,
                64 => (v as u64).swap_bytes() as u128,
                128 => v.swap_bytes(),
                _ => return None,
            };
            Some(UInt(swapped))
        }
        Absi => match &src {
            Int(i) => Some(Int(i.wrapping_abs())),
            _ => None,
        },
        FNeg => Some(Float(-as_f64(&src)?)),
        FAbs => Some(Float(as_f64(&src)?.abs())),
        FSqrt => Some(Float(as_f64(&src)?.sqrt())),
        FFloor => Some(Float(as_f64(&src)?.floor())),
        FCeil => Some(Float(as_f64(&src)?.ceil())),
        FTrunc => Some(Float(as_f64(&src)?.trunc())),
        FRound => Some(Float(as_f64(&src)?.round())),
        FIsNan => Some(Bool(as_f64(&src)?.is_nan())),
        FIsInf => Some(Bool(as_f64(&src)?.is_infinite())),
        FIsFinite => Some(Bool(as_f64(&src)?.is_finite())),
    }
}

fn fold_cmp_const(op: CmpOp, l: ConstVal, r: ConstVal) -> Option<bool> {
    use CmpOp::*;
    use ConstVal::*;

    let to_s = |v: &ConstVal| -> Option<i128> {
        match v {
            Int(i) => Some(*i),
            UInt(u) => Some(*u as i128),
            Bool(b) => Some(*b as i128),
            _ => None,
        }
    };
    let to_u = |v: &ConstVal| -> Option<u128> {
        match v {
            Int(i) => Some(*i as u128),
            UInt(u) => Some(*u),
            Bool(b) => Some(*b as u128),
            _ => None,
        }
    };

    match op {
        Eq => Some(l == r),
        Ne => Some(l != r),
        Slt => Some(to_s(&l)? < to_s(&r)?),
        Sle => Some(to_s(&l)? <= to_s(&r)?),
        Sgt => Some(to_s(&l)? > to_s(&r)?),
        Sge => Some(to_s(&l)? >= to_s(&r)?),
        Ult => Some(to_u(&l)? < to_u(&r)?),
        Ule => Some(to_u(&l)? <= to_u(&r)?),
        Ugt => Some(to_u(&l)? > to_u(&r)?),
        Uge => Some(to_u(&l)? >= to_u(&r)?),
        // Ordered: false if either NaN
        FOeq => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(!a.is_nan() && !b.is_nan() && a == b)
        }
        FOne => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(!a.is_nan() && !b.is_nan() && a != b)
        }
        FOlt => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(!a.is_nan() && !b.is_nan() && a < b)
        }
        FOle => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(!a.is_nan() && !b.is_nan() && a <= b)
        }
        FOgt => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(!a.is_nan() && !b.is_nan() && a > b)
        }
        FOge => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(!a.is_nan() && !b.is_nan() && a >= b)
        }
        // Unordered: true if either NaN
        FUeq => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(a.is_nan() || b.is_nan() || a == b)
        }
        FUne => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(a.is_nan() || b.is_nan() || a != b)
        }
        FUlt => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(a.is_nan() || b.is_nan() || a < b)
        }
        FUle => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(a.is_nan() || b.is_nan() || a <= b)
        }
        FUgt => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(a.is_nan() || b.is_nan() || a > b)
        }
        FUge => {
            let (a, b) = (as_f64(&l)?, as_f64(&r)?);
            Some(a.is_nan() || b.is_nan() || a >= b)
        }
    }
}

fn fold_cast_const(
    op: CastOp,
    src: ConstVal,
    dst_ty: TypeId,
    ctx: &PassContext,
) -> Option<ConstVal> {
    use CastOp::*;
    use ConstVal::*;

    let dst_ty = ctx.module.borrow().module.types.get(&dst_ty);

    let bits = dst_ty.bit_width as u32;
    let mask: u128 = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };

    match op {
        Zext => {
            let v = match &src {
                Int(i) => *i as u128,
                UInt(u) => *u,
                Bool(b) => *b as u128,
                _ => return None,
            };
            Some(UInt(v & mask))
        }
        Sext => {
            let v = match &src {
                Int(i) => *i,
                UInt(u) => *u as i128,
                Bool(b) => *b as i128,
                _ => return None,
            };
            Some(Int(sign_extend_u128(v as u128, bits)))
        }
        TruncInt => {
            let v = match &src {
                Int(i) => *i as u128,
                UInt(u) => *u,
                _ => return None,
            };
            Some(UInt(v & mask))
        }
        SiToFp => Some(Float(match &src {
            Int(i) => *i as f64,
            UInt(u) => *u as i128 as f64,
            _ => return None,
        })),
        UiToFp => Some(Float(match &src {
            Int(i) => *i as u128 as f64,
            UInt(u) => *u as f64,
            _ => return None,
        })),
        FpToSi => {
            let f = as_f64(&src)?;
            if f.is_nan() || f.is_infinite() {
                return None;
            }
            Some(Int(f as i128))
        }
        FpToUi => {
            let f = as_f64(&src)?;
            if f.is_nan() || f.is_infinite() || f < 0.0 {
                return None;
            }
            Some(UInt(f as u128))
        }
        FpExt => Some(Float(as_f64(&src)?)),
        FpTrunc => Some(Float(as_f64(&src)? as f32 as f64)),
        Bitcast => {
            // Only fold same-width int↔float.
            match (&src, bits) {
                (Float(f), 64) => Some(UInt(f.to_bits() as u128)),
                (Float(f), 32) => Some(UInt((*f as f32).to_bits() as u128)),
                (Int(i), 64) => Some(Float(f64::from_bits(*i as u64))),
                (UInt(u), 64) => Some(Float(f64::from_bits(*u as u64))),
                (UInt(u), 32) => Some(Float(f32::from_bits(*u as u32) as f64)),
                _ => None,
            }
        }
        PtrToInt | IntToPtr => None,
    }
}

// =============================================================================
// MARK: Reassociation helpers
// =============================================================================

struct FlatOp {
    value: HirId,
    count: u32,
}

fn compute_ranks(func: &HirFunc) -> AHashMap<HirId, u32> {
    let mut ranks: AHashMap<HirId, u32> = AHashMap::new();

    for bid in func.rpo() {
        for &nid in &func.block(bid).insts {
            let rank = match &func.node(nid).op {
                HirOp::Const(_) => 0,
                HirOp::Param(_) => 1,
                _ => {
                    func.node(nid)
                        .inputs
                        .iter()
                        .map(|i| *ranks.get(i).unwrap_or(&1))
                        .max()
                        .unwrap_or(0)
                        + 1
                }
            };
            ranks.insert(nid, rank);
        }
    }

    ranks
}

/// Recursively flatten an expression tree rooted at `nid` into `out`.
/// A child node is inlined (its subtree visited) only when:
///   • it has the same op as the root, AND
///   • it has exactly one use (not shared).
fn linearize(func: &HirFunc, nid: HirId, op: BinOp, out: &mut SmallVec<[FlatOp; 8]>) {
    let len = func.node(nid).inputs.len();
    for i in 0..len {
        let inp = func.node(nid).inputs[i];
        let inline =
            matches!(func.node(inp).op, HirOp::BinOp(iop) if iop == op) && func.use_count(inp) == 1;

        if inline {
            linearize(func, inp, op, out);
        } else if let Some(e) = out.iter_mut().find(|o| o.value == inp) {
            e.count += 1;
        } else {
            out.push(FlatOp {
                value: inp,
                count: 1,
            });
        }
    }
}

fn fold_const_list(
    op: BinOp,
    consts: SmallVec<[ConstVal; 4]>,
    ty: TypeId,
    ctx: &PassContext,
) -> Option<ConstVal> {
    let mut it = consts.into_iter();
    let mut acc = it.next()?;
    for c in it {
        acc = fold_binop_const(op, acc, c, ty, ctx)?;
    }
    Some(acc)
}

/// Rewrite `root` in-place as the top of a right-leaning binary chain over
/// `operands`.  New intermediate nodes are emitted into `block`.
fn rebuild_tree(
    func: &mut HirFunc,
    block: BlockId,
    root: HirId,
    op: BinOp,
    ty: TypeId,
    operands: &[HirId],
    before: HirId,
) {
    debug_assert!(operands.len() >= 2);
    let mut lhs = operands[0];
    for &rhs in &operands[1..operands.len() - 1] {
        let node = HirNode::with_inputs_static(HirOp::BinOp(op), ty, [lhs, rhs]);
        let id = func.push_node(node);
        func.insert_before_node(before, block, id);
        lhs = id;
    }

    let node = func.node_mut(root);
    node.inputs[0] = lhs;
    node.inputs[1] = *operands.last().unwrap();
}

fn is_not_root(func: &HirFunc, nid: HirId, op: BinOp) -> bool {
    func.users_of(nid)
        .any(|u| matches!(func.node(u).op, HirOp::BinOp(uop) if uop == op))
}

fn is_assoc_comm(op: BinOp, fast_math: bool) -> bool {
    matches!(
        op,
        BinOp::Add | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
    ) || (fast_math && matches!(op, BinOp::FAdd | BinOp::FMul))
}

// =============================================================================
// MARK: Small utilities
// =============================================================================

#[inline]
fn is_commutative(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add
            | BinOp::Mul
            | BinOp::And
            | BinOp::Or
            | BinOp::Xor
            | BinOp::FAdd
            | BinOp::FMul
            | BinOp::SMin
            | BinOp::SMax
            | BinOp::UMin
            | BinOp::UMax
            | BinOp::FMin
            | BinOp::FMax
    )
}

fn invert_cmp(op: CmpOp) -> Option<CmpOp> {
    use CmpOp::*;
    Some(match op {
        Eq => Ne,
        Ne => Eq,
        Slt => Sge,
        Sle => Sgt,
        Sgt => Sle,
        Sge => Slt,
        Ult => Uge,
        Ule => Ugt,
        Ugt => Ule,
        Uge => Ult,
        // Float ordered ↔ unordered inversion
        FOeq => FUne,
        FOne => FUeq,
        FOlt => FUge,
        FOle => FUgt,
        FOgt => FUle,
        FOge => FUlt,
        FUeq => FOne,
        FUne => FOeq,
        FUlt => FOge,
        FUle => FOgt,
        FUgt => FOle,
        FUge => FOlt,
    })
}

fn exact_log2(c: &ConstVal) -> Option<u32> {
    let v = match c {
        ConstVal::Int(i) if *i > 0 => *i as u128,
        ConstVal::UInt(u) if *u > 0 => *u,
        _ => return None,
    };
    if v.is_power_of_two() {
        Some(v.trailing_zeros())
    } else {
        None
    }
}

fn zero_const(_ty: TypeId) -> ConstVal {
    // Use signed zero so wrap_s doesn't sign-extend to -1.
    ConstVal::Int(0)
}

#[inline]
fn mask_for(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

#[inline]
fn emit_const(
    func: &mut HirFunc,
    block: BlockId,
    ty: TypeId,
    val: ConstVal,
    before: HirId,
) -> HirId {
    // Allocate the node in the arena without appending it to any block.
    let nid = func.push_node(HirNode::new(HirOp::Const(val), ty));
    // Insert before the terminator if one exists, otherwise append.
    func.insert_before_node(before, block, nid);
    nid
}

#[inline]
fn emit_binop(
    func: &mut HirFunc,
    block: BlockId,
    op: HirOp,
    ty: TypeId,
    l: HirId,
    r: HirId,
    before: HirId,
) -> HirId {
    let nid = func.push_node(HirNode::with_inputs_static(op, ty, [l, r]));
    func.insert_before_node(before, block, nid);
    nid
}

/// Sign-extend a value of `bits` width in the low bits of `v` to i128.
#[inline]
fn sign_extend_u128(v: u128, bits: u32) -> i128 {
    if bits == 0 || bits >= 128 {
        return v as i128;
    }
    let sign = 1u128 << (bits - 1);
    if v & sign != 0 {
        (v | (!0u128 << bits)) as i128
    } else {
        v as i128
    }
}

#[inline]
fn as_f64(v: &ConstVal) -> Option<f64> {
    match v {
        ConstVal::Float(f) => Some(*f),
        ConstVal::Int(i) => Some(*i as f64),
        ConstVal::UInt(u) => Some(*u as f64),
        _ => None,
    }
}
