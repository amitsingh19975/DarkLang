//! Sparse Conditional Value-Range Propagation (`vrp`).
//!
//! Propagates integer & `index` value intervals (`[s_lo, s_hi]` and `[u_lo, u_hi]`) plus
//! relational `<` bounds (e.g. `scf.for` / `affine.for` induction variables `iv < ub`) across
//! blocks and structured regions (`scf.if`, `scf.for`, `affine.for`, `cf.cond_br`).
//!
//! Sources of range facts:
//! - `arith.constant`
//! - Function parameter `arg_attrs` `{range = [lo, hi]}` (from Dark `within` / `NonZero`)
//! - `arith.assume_range`
//! - `memref.dim` (`>= 0`)
//! - `scf.for` / `affine.for` induction variables (`lb <= iv < ub` when `step > 0`)
//! - Dominating `scf.if` / `cf.cond_br` / `cf.assert` comparisons
//!
//! Transformations:
//! - Constant-folds comparisons (`arith.cmpi`), overflow-flag extractions (`llvm.intr.*add/sub/mul.with.overflow`
//!   -> `llvm.extractvalue[1]`), and pure integer ops whose interval collapses to a singleton `[c, c]`
//! - Eliminates proven-true `cf.assert` traps (bounds, overflow, shift, div-by-zero checks),
//!   unlocking `purity` inference and loop vectorization
//! - Stamps `overflowFlags = "nsw"` / `"nuw"` on proven non-wrapping `arith.addi`/`subi`/`muli`
//! - Folds `arith.select` and `cf.cond_br` on proven-constant conditions

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};
use rug::Integer;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        types::Type,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
    passes::int_constant,
    rewrite::Matchers,
};

#[derive(Debug, Default)]
pub struct VrpPass;

impl Pass for VrpPass {
    fn name(&self) -> &'static str {
        "vrp"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (funcs, callee_res_ranges) = {
            let module = cx.module();
            let mut funcs = Vec::new();
            let mut res_ranges: AHashMap<IdentifierId, Vec<Option<(i128, i128)>>> =
                AHashMap::new();
            for op in ops_under(module, target) {
                let data = module.op(op);
                if !data.flags.contains(OpFlags::SYMBOL) {
                    continue;
                }
                if data.sym_name.is_valid()
                    && let Some(ranges) = extract_res_ranges(ctx, module, op)
                {
                    res_ranges.insert(data.sym_name, ranges);
                }
                if data.flags.contains(OpFlags::ISOLATED_FROM_ABOVE) && !data.regions.is_empty() {
                    funcs.push(op);
                }
            }
            (funcs, res_ranges)
        };

        let mut ed = cx.edit()?;
        let mut stats = Stats::default();
        for func in funcs {
            run_on_func(&mut ed, ctx, func, &callee_res_ranges, &mut stats);
        }
        drop(ed);
        cx.stat("folded", stats.folded);
        cx.stat("asserts-removed", stats.asserts_removed);
        cx.stat("overflow-flags", stats.overflow_flags);
        cx.stat("branches-folded", stats.branches_folded);
        Ok(())
    }
}

#[derive(Default)]
struct Stats {
    folded: u64,
    asserts_removed: u64,
    overflow_flags: u64,
    branches_folded: u64,
}

/// Signed and unsigned closed value intervals for a `bits`-wide integer (`1 <= bits <= 128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntRange {
    bits: u32,
    s_lo: i128,
    s_hi: i128,
    u_lo: u128,
    u_hi: u128,
}

fn smin(bits: u32) -> i128 {
    if bits >= 128 {
        i128::MIN
    } else if bits == 1 {
        -1
    } else {
        -(1i128 << (bits - 1))
    }
}

fn smax(bits: u32) -> i128 {
    if bits >= 128 {
        i128::MAX
    } else if bits == 1 {
        0
    } else {
        (1i128 << (bits - 1)) - 1
    }
}

fn umax(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn trunc_u(v: i128, bits: u32) -> u128 {
    (v as u128) & umax(bits)
}

fn sext_i(v: u128, bits: u32) -> i128 {
    let m = v & umax(bits);
    if bits >= 128 {
        m as i128
    } else if (m & (1u128 << (bits - 1))) != 0 {
        (m | !umax(bits)) as i128
    } else {
        m as i128
    }
}

impl IntRange {
    fn top(bits: u32) -> Self {
        Self {
            bits,
            s_lo: smin(bits),
            s_hi: smax(bits),
            u_lo: 0,
            u_hi: umax(bits),
        }
    }

    fn constant(raw: i128, bits: u32) -> Self {
        let u = trunc_u(raw, bits);
        let s = if bits == 1 { u as i128 } else { sext_i(u, bits) };
        Self {
            bits,
            s_lo: s,
            s_hi: s,
            u_lo: u,
            u_hi: u,
        }
    }

    fn bool_val(b: bool) -> Self {
        let v = u128::from(b);
        Self {
            bits: 1,
            s_lo: v as i128,
            s_hi: v as i128,
            u_lo: v,
            u_hi: v,
        }
    }

    fn from_signed(lo: i128, hi: i128, bits: u32) -> Self {
        let lo = lo.clamp(smin(bits), smax(bits));
        let hi = hi.clamp(smin(bits), smax(bits));
        if lo > hi {
            return Self::top(bits);
        }
        let (u_lo, u_hi) = if lo >= 0 {
            (lo as u128, hi as u128)
        } else if hi < 0 {
            (trunc_u(lo, bits), trunc_u(hi, bits))
        } else {
            (0, umax(bits))
        };
        Self { bits, s_lo: lo, s_hi: hi, u_lo, u_hi }
    }

    fn from_unsigned(lo: u128, hi: u128, bits: u32) -> Self {
        let hi = hi.min(umax(bits));
        if lo > hi {
            return Self::top(bits);
        }
        let sign_bit = if bits >= 128 { 1u128 << 127 } else { 1u128 << (bits - 1) };
        let (s_lo, s_hi) = if bits == 1 {
            (lo as i128, hi as i128)
        } else if hi < sign_bit {
            (lo as i128, hi as i128)
        } else if lo >= sign_bit {
            (sext_i(lo, bits), sext_i(hi, bits))
        } else {
            (smin(bits), smax(bits))
        };
        Self { bits, s_lo, s_hi, u_lo: lo, u_hi: hi }
    }

    fn intersect(self, other: Self) -> Self {
        debug_assert_eq!(self.bits, other.bits);
        let mut r = Self {
            bits: self.bits,
            s_lo: self.s_lo.max(other.s_lo),
            s_hi: self.s_hi.min(other.s_hi),
            u_lo: self.u_lo.max(other.u_lo),
            u_hi: self.u_hi.min(other.u_hi),
        };
        if r.s_lo > r.s_hi {
            r.s_lo = smin(r.bits);
            r.s_hi = smax(r.bits);
        }
        if r.u_lo > r.u_hi {
            r.u_lo = 0;
            r.u_hi = umax(r.bits);
        }
        // Tighten cross-signed/unsigned bounds when non-negative.
        if r.s_lo >= 0 {
            r.u_lo = r.u_lo.max(r.s_lo as u128);
            r.u_hi = r.u_hi.min(r.s_hi as u128);
        }
        let max_s = smax(r.bits) as u128;
        if r.bits > 1 && r.u_hi <= max_s {
            r.s_lo = r.s_lo.max(r.u_lo as i128);
            r.s_hi = r.s_hi.min(r.u_hi as i128);
        }
        r
    }

    fn union(self, other: Self) -> Self {
        debug_assert_eq!(self.bits, other.bits);
        Self {
            bits: self.bits,
            s_lo: self.s_lo.min(other.s_lo),
            s_hi: self.s_hi.max(other.s_hi),
            u_lo: self.u_lo.min(other.u_lo),
            u_hi: self.u_hi.max(other.u_hi),
        }
    }

    fn singleton(self) -> Option<i128> {
        if self.u_lo == self.u_hi {
            if self.bits == 1 {
                Some(self.u_lo as i128)
            } else {
                Some(sext_i(self.u_lo, self.bits))
            }
        } else if self.s_lo == self.s_hi {
            Some(self.s_lo)
        } else {
            None
        }
    }

    fn bool_const(self) -> Option<bool> {
        (self.bits == 1).then(|| self.singleton().map(|v| (v & 1) != 0)).flatten()
    }
}

/// Returns bit width of scalar `Type::Integer(1..=128)` or `Type::Index`.
fn int_width(ctx: &Context, module: &Module, ty: TypeId) -> Option<u32> {
    if ty != ty.base() {
        return None;
    }
    match ctx.get_type(ty)? {
        Type::Integer(bits) if (1..=128).contains(bits) => Some(*bits),
        Type::Index => Some(module.target.pointer_width()),
        _ => None,
    }
}

/// Scoped environment of value ranges + relational facts (`(a, b)` meaning `a < b` unsigned & non-neg signed).
#[derive(Clone, Default)]
struct Env {
    ranges: AHashMap<ValueId, IntRange>,
    /// Pairs `(a, b)` known to satisfy `0 <= a < b` (e.g., `scf.for` / `affine.for` IV `< ub`, `(n - 1) < n`).
    ult_pairs: AHashSet<(ValueId, ValueId)>,
    /// Pairs `(a, b)` known to satisfy `0 <= a <= b` (e.g., from `ule` / `llvm.intr.assume` struct invariants).
    ule_pairs: AHashSet<(ValueId, ValueId)>,
    /// Overflow-pair provenance: `result_of_with_overflow -> (op_name, a, b, bits)`.
    ovf_pairs: AHashMap<ValueId, (OvfKind, ValueId, ValueId, u32)>,
    /// Maps `%flag = llvm.extractvalue %pair[1]` back to `%pair` so `cf.assert(!%flag)` refines `%pair[0]`.
    ovf_flag_to_pair: AHashMap<ValueId, ValueId>,
    /// Maps `%pair` to its extracted value `%val = llvm.extractvalue %pair[0]`.
    ovf_val_result: AHashMap<ValueId, ValueId>,
    /// Overflow pairs proven not to overflow along the current path.
    ovf_no_overflow: AHashSet<ValueId>,
    /// Known dim-0 length range for a `memref` SSA value (enables automatic empty / non-empty detection).
    memref_dim0: AHashMap<ValueId, IntRange>,
    /// Maps `%d = memref.dim %m, 0` back to `%m` so branch refinements on `%d` refine `%m`'s dim-0 too.
    memref_dim0_source: AHashMap<ValueId, ValueId>,
}

#[derive(Clone, Copy, Debug)]
enum OvfKind {
    UAdd,
    SAdd,
    USub,
    SSub,
    UMul,
    SMul,
}

impl Env {
    fn get(&self, ctx: &Context, module: &Module, v: ValueId) -> Option<IntRange> {
        if let Some(&r) = self.ranges.get(&v) {
            return Some(r);
        }
        let bits = int_width(ctx, module, module.value(v).ty)?;
        if let Some(c) = Matchers::new(module, ctx).const_value(v).and_then(|val| val.to_i128()) {
            return Some(IntRange::constant(c, bits));
        }
        Some(IntRange::top(bits))
    }

    fn refine(&mut self, v: ValueId, r: IntRange) {
        self.ranges
            .entry(v)
            .and_modify(|cur| *cur = cur.intersect(r))
            .or_insert(r);
        if let Some(&mem) = self.memref_dim0_source.get(&v) {
            self.memref_dim0
                .entry(mem)
                .and_modify(|cur| *cur = cur.intersect(r))
                .or_insert(r);
        }
    }

    fn refine_memref_dim0(&mut self, mem: ValueId, r: IntRange) {
        self.memref_dim0
            .entry(mem)
            .and_modify(|cur| *cur = cur.intersect(r))
            .or_insert(r);
    }
}

/// Computes the exact non-overflowing value range of `kind(a, b)` when overflow is proven false.
fn non_overflow_value_range(kind: OvfKind, a: IntRange, b: IntRange, bits: u32) -> Option<IntRange> {
    let max_u = umax(bits);
    let min_s = smin(bits);
    let max_s = smax(bits);
    match kind {
        OvfKind::UAdd => {
            let lo = a.u_lo.saturating_add(b.u_lo).min(max_u);
            let hi = a.u_hi.saturating_add(b.u_hi).min(max_u);
            Some(IntRange::from_unsigned(lo, hi, bits))
        }
        OvfKind::SAdd => {
            let lo = a.s_lo.saturating_add(b.s_lo).clamp(min_s, max_s);
            let hi = a.s_hi.saturating_add(b.s_hi).clamp(min_s, max_s);
            Some(IntRange::from_signed(lo, hi, bits))
        }
        OvfKind::USub => {
            let lo = a.u_lo.saturating_sub(b.u_hi);
            let hi = a.u_hi.saturating_sub(b.u_lo);
            Some(IntRange::from_unsigned(lo, hi, bits))
        }
        OvfKind::SSub => {
            let lo = a.s_lo.saturating_sub(b.s_hi).clamp(min_s, max_s);
            let hi = a.s_hi.saturating_sub(b.s_lo).clamp(min_s, max_s);
            Some(IntRange::from_signed(lo, hi, bits))
        }
        OvfKind::UMul => {
            let lo = a.u_lo.saturating_mul(b.u_lo).min(max_u);
            let hi = a.u_hi.saturating_mul(b.u_hi).min(max_u);
            Some(IntRange::from_unsigned(lo, hi, bits))
        }
        OvfKind::SMul => None,
    }
}

/// Checks whether an op carries `overflowFlags` containing `flag` (`"nuw"` or `"nsw"`).
fn has_overflow_flag(ctx: &Context, module: &Module, op: OpId, flag: &str) -> bool {
    let m = Matchers::new(module, ctx);
    match m.attr(op, "overflowFlags") {
        Some(AttrValue::Str(s, _)) => module.get_string(*s).split(',').any(|part| part.trim() == flag),
        _ => false,
    }
}

/// Infers the dim-0 length range of `mem` from static shape, tracked `env.memref_dim0`, or its producer op.
fn memref_dim0_range(ctx: &Context, module: &Module, env: &Env, mem: ValueId, bits: u32) -> IntRange {
    let mut r = IntRange::from_signed(0, smax(bits), bits);
    if let Some(Type::Memref { dims, .. }) = ctx.get_type(module.value(mem).ty.base())
        && let Some(crate::parser::ir::types::Dim::Fixed(k)) = dims.first()
    {
        return IntRange::constant(*k as i128, bits);
    }
    if let Some(&known) = env.memref_dim0.get(&mem) {
        r = r.intersect(known);
    }
    let m = Matchers::new(module, ctx);
    if let Some(def) = m.defining_op(mem) {
        let d = module.op(def);
        let dname = module.get_string(d.name);
        match dname {
            "memref.from_ptr" if d.operands.len() == 2 => {
                if let Some(nr) = env.get(ctx, module, d.operands[1].value) {
                    r = r.intersect(nr);
                }
            }
            "memref.alloc" | "memref.alloca" if d.operands.len() == 1 => {
                if let Some(nr) = env.get(ctx, module, d.operands[0].value) {
                    r = r.intersect(nr);
                }
            }
            "memref.cast" if d.operands.len() == 1 => {
                let src_r = memref_dim0_range(ctx, module, env, d.operands[0].value, bits);
                r = r.intersect(src_r);
            }
            _ => {}
        }
    }
    r
}

/// Parses `[lo, hi]` from an `AttrValue::List` / `DenseArray` of 2 ints.
fn attr_pair(ctx: &Context, module: &Module, attr: &AttrValue) -> Option<(i128, i128)> {
    let items = match attr {
        AttrValue::List(v, _) | AttrValue::DenseArray { values: v, .. } => v,
        _ => return None,
    };
    if items.len() != 2 {
        return None;
    }
    let get = |a: &AttrValue| match a {
        AttrValue::Int(id, _) => module.get_int(*id),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id),
            _ => None,
        },
        _ => None,
    };
    Some((get(&items[0])?, get(&items[1])?))
}

/// Extracts a closed `(lo, hi)` integer range from an `arg_attrs`/`res_attrs` dictionary,
/// accepting both `{range = [lo, hi]}` and Dark's `{lo = ..., hi = ...}` format.
fn dict_range_pair(
    ctx: &Context,
    module: &Module,
    dict: &[(dark_lang_common::value_store::StringLiteralId, crate::parser::ir::ids::AttrId)],
) -> Option<(i128, i128)> {
    let range_key = module.attr_key("range");
    if let Some((_, r_id)) = dict.iter().find(|(k, _)| *k == range_key)
        && let Some(r_attr) = ctx.get_attr(*r_id)
        && let Some((lo, hi)) = attr_pair(ctx, module, r_attr)
        && lo <= hi
    {
        return Some((lo, hi));
    }
    let lo_key = module.attr_key("lo");
    let hi_key = module.attr_key("hi");
    let (_, lo_id) = dict.iter().find(|(k, _)| *k == lo_key)?;
    let (_, hi_id) = dict.iter().find(|(k, _)| *k == hi_key)?;
    let read_int = |id: crate::parser::ir::ids::AttrId| -> Option<i128> {
        let a = ctx.get_attr(id)?;
        let inner = match a {
            AttrValue::Typed { value, .. } => ctx.get_attr(*value)?,
            other => other,
        };
        match inner {
            AttrValue::Int(int_id, _) => module.get_int(*int_id),
            _ => None,
        }
    };
    let lo = read_int(*lo_id)?;
    let hi = read_int(*hi_id)?;
    (lo <= hi).then_some((lo, hi))
}

/// Extracts per-result `(lo, hi)` range metadata from `func`'s `res_attrs`, if any.
fn extract_res_ranges(ctx: &Context, module: &Module, func: OpId) -> Option<Vec<Option<(i128, i128)>>> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(func).attrs)? else {
        return None;
    };
    let key = module.attr_key("res_attrs");
    let (_, res_attrs_id) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(res_list, _) = ctx.get_attr(*res_attrs_id)? else {
        return None;
    };
    let mut out = Vec::with_capacity(res_list.len());
    let mut any = false;
    for attr in res_list {
        let pair = match attr {
            AttrValue::Dict(dict, _) => dict_range_pair(ctx, module, dict),
            _ => None,
        };
        if pair.is_some() {
            any = true;
        }
        out.push(pair);
    }
    any.then_some(out)
}

/// Seeds `env` with `arg_attrs` (`{range = [lo, hi]}` or `{lo = ..., hi = ...}`) on `func`'s entry block arguments.
fn seed_arg_ranges(ctx: &Context, module: &Module, func: OpId, env: &mut Env) {
    let data = module.op(func);
    let Some(&region) = data.regions.first() else { return };
    let Some(&entry) = module.region(region).blocks.first() else { return };
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) else { return };
    let key = module.attr_key("arg_attrs");
    let Some((_, arg_attrs_id)) = items.iter().find(|(k, _)| *k == key) else { return };
    let Some(AttrValue::List(arg_list, _)) = ctx.get_attr(*arg_attrs_id) else { return };
    let args = &module.block(entry).args;
    for (i, attr) in arg_list.iter().enumerate() {
        let Some(&arg) = args.get(i) else { break };
        let Some(bits) = int_width(ctx, module, module.value(arg).ty) else { continue };
        let AttrValue::Dict(dict, _) = attr else { continue };
        let Some((lo, hi)) = dict_range_pair(ctx, module, dict) else { continue };
        if lo >= 0 && (hi as u128) <= umax(bits) {
            env.refine(arg, IntRange::from_unsigned(lo as u128, hi as u128, bits));
        } else {
            env.refine(arg, IntRange::from_signed(lo, hi, bits));
        }
    }
}

/// Refines operands of `arith.cmpi` (and checked overflow flags) when `cond` is known to be `truth`.
fn refine_from_cond(ctx: &Context, module: &Module, env: &mut Env, cond: ValueId, truth: bool) {
    env.refine(cond, IntRange::bool_val(truth));
    // If `!ovf` is proven (e.g. `cf.assert(!%ovf)` after checked `len += 1`), refine `%pair[0]`!
    if !truth && let Some(&pair) = env.ovf_flag_to_pair.get(&cond) {
        env.ovf_no_overflow.insert(pair);
        if let Some(&(kind, a, b, bits)) = env.ovf_pairs.get(&pair)
            && let (Some(ar), Some(br)) = (env.get(ctx, module, a), env.get(ctx, module, b))
            && let Some(&val_res) = env.ovf_val_result.get(&pair)
        {
            if let Some(nr) = non_overflow_value_range(kind, ar, br, bits) {
                env.refine(val_res, nr);
            }
            if matches!(kind, OvfKind::USub) && br.u_lo >= 1 {
                env.ult_pairs.insert((val_res, a));
            }
            if matches!(kind, OvfKind::UAdd) && br.u_lo >= 1 {
                env.ult_pairs.insert((a, val_res));
            }
        }
    }
    let m = Matchers::new(module, ctx);
    let Some(def) = m.defining_op(cond) else { return };
    let name = module.get_string(module.op(def).name);
    if name == "arith.xori" && module.op(def).operands.len() == 2 {
        let a = module.op(def).operands[0].value;
        let b = module.op(def).operands[1].value;
        if let Some(c) = m.const_value(b).and_then(|v| v.to_i128())
            && (c & 1) == 1
        {
            refine_from_cond(ctx, module, env, a, !truth);
            return;
        }
        if let Some(c) = m.const_value(a).and_then(|v| v.to_i128())
            && (c & 1) == 1
        {
            refine_from_cond(ctx, module, env, b, !truth);
            return;
        }
    }
    if name == "arith.andi" && truth && module.op(def).operands.len() == 2 {
        let a = module.op(def).operands[0].value;
        let b = module.op(def).operands[1].value;
        refine_from_cond(ctx, module, env, a, true);
        refine_from_cond(ctx, module, env, b, true);
        return;
    }
    if name != "arith.cmpi" || module.op(def).operands.len() != 2 {
        return;
    }
    let Some(AttrValue::Str(p, _)) = m.attr(def, "predicate") else { return };
    let pred = module.get_string(*p);
    let eff = if truth {
        pred
    } else {
        match pred {
            "eq" => "ne",
            "ne" => "eq",
            "slt" => "sge",
            "sle" => "sgt",
            "sgt" => "sle",
            "sge" => "slt",
            "ult" => "uge",
            "ule" => "ugt",
            "ugt" => "ule",
            "uge" => "ult",
            _ => return,
        }
    };
    let lhs = module.op(def).operands[0].value;
    let rhs = module.op(def).operands[1].value;
    let (Some(lr), Some(rr)) = (env.get(ctx, module, lhs), env.get(ctx, module, rhs)) else { return };
    let bits = lr.bits;
    match eff {
        "eq" => {
            let both = lr.intersect(rr);
            env.refine(lhs, both);
            env.refine(rhs, both);
        }
        "ne" => {
            if let Some(c) = rr.singleton() {
                if lr.s_lo == c && c < smax(bits) {
                    env.refine(lhs, IntRange::from_signed(c + 1, lr.s_hi, bits));
                } else if lr.s_hi == c && c > smin(bits) {
                    env.refine(lhs, IntRange::from_signed(lr.s_lo, c - 1, bits));
                }
                let cu = trunc_u(c, bits);
                if lr.u_lo == cu && cu < umax(bits) {
                    env.refine(lhs, IntRange::from_unsigned(cu + 1, lr.u_hi, bits));
                } else if lr.u_hi == cu && cu > 0 {
                    env.refine(lhs, IntRange::from_unsigned(lr.u_lo, cu - 1, bits));
                }
            }
            if let Some(c) = lr.singleton() {
                if rr.s_lo == c && c < smax(bits) {
                    env.refine(rhs, IntRange::from_signed(c + 1, rr.s_hi, bits));
                } else if rr.s_hi == c && c > smin(bits) {
                    env.refine(rhs, IntRange::from_signed(rr.s_lo, c - 1, bits));
                }
                let cu = trunc_u(c, bits);
                if rr.u_lo == cu && cu < umax(bits) {
                    env.refine(rhs, IntRange::from_unsigned(cu + 1, rr.u_hi, bits));
                } else if rr.u_hi == cu && cu > 0 {
                    env.refine(rhs, IntRange::from_unsigned(rr.u_lo, cu - 1, bits));
                }
            }
        }
        "slt" => {
            if rr.s_hi > smin(bits) {
                env.refine(lhs, IntRange::from_signed(lr.s_lo, rr.s_hi - 1, bits));
            }
            if lr.s_lo < smax(bits) {
                env.refine(rhs, IntRange::from_signed(lr.s_lo + 1, rr.s_hi, bits));
            }
            if lr.s_lo >= 0 {
                env.ult_pairs.insert((lhs, rhs));
            }
        }
        "sle" => {
            env.refine(lhs, IntRange::from_signed(lr.s_lo, rr.s_hi, bits));
            env.refine(rhs, IntRange::from_signed(lr.s_lo, rr.s_hi, bits));
            if lr.s_lo >= 0 && rr.s_lo >= 0 {
                env.ule_pairs.insert((lhs, rhs));
            }
        }
        "sgt" => {
            if rr.s_lo < smax(bits) {
                env.refine(lhs, IntRange::from_signed(rr.s_lo + 1, lr.s_hi, bits));
            }
            if lr.s_hi > smin(bits) {
                env.refine(rhs, IntRange::from_signed(rr.s_lo, lr.s_hi - 1, bits));
            }
            if rr.s_lo >= 0 {
                env.ult_pairs.insert((rhs, lhs));
            }
        }
        "sge" => {
            env.refine(lhs, IntRange::from_signed(rr.s_lo, lr.s_hi, bits));
            env.refine(rhs, IntRange::from_signed(rr.s_lo, lr.s_hi, bits));
            if lr.s_lo >= 0 && rr.s_lo >= 0 {
                env.ule_pairs.insert((rhs, lhs));
            }
        }
        "ult" => {
            env.ult_pairs.insert((lhs, rhs));
            if rr.u_hi > 0 {
                env.refine(lhs, IntRange::from_unsigned(lr.u_lo, rr.u_hi - 1, bits));
            }
            if lr.u_lo < umax(bits) {
                env.refine(rhs, IntRange::from_unsigned(lr.u_lo + 1, rr.u_hi, bits));
            }
        }
        "ule" => {
            env.ule_pairs.insert((lhs, rhs));
            env.refine(lhs, IntRange::from_unsigned(lr.u_lo, rr.u_hi, bits));
            env.refine(rhs, IntRange::from_unsigned(lr.u_lo, rr.u_hi, bits));
        }
        "ugt" => {
            env.ult_pairs.insert((rhs, lhs));
            if rr.u_lo < umax(bits) {
                env.refine(lhs, IntRange::from_unsigned(rr.u_lo + 1, lr.u_hi, bits));
            }
            if lr.u_hi > 0 {
                env.refine(rhs, IntRange::from_unsigned(rr.u_lo, lr.u_hi - 1, bits));
            }
        }
        "uge" => {
            env.ule_pairs.insert((rhs, lhs));
            env.refine(lhs, IntRange::from_unsigned(rr.u_lo, lr.u_hi, bits));
            env.refine(rhs, IntRange::from_unsigned(rr.u_lo, lr.u_hi, bits));
        }
        _ => {}
    }
}

fn eval_cmpi(pred: &str, lhs: ValueId, rhs: ValueId, a: IntRange, b: IntRange, env: &Env) -> Option<bool> {
    if lhs == rhs {
        return Some(matches!(pred, "eq" | "sle" | "sge" | "ule" | "uge"));
    }
    let is_ult = env.ult_pairs.contains(&(lhs, rhs))
        || env.ult_pairs.iter().any(|&(x, mid)| x == lhs && env.ule_pairs.contains(&(mid, rhs)))
        || env.ule_pairs.iter().any(|&(x, mid)| x == lhs && env.ult_pairs.contains(&(mid, rhs)));
    if is_ult {
        match pred {
            "ult" | "ule" | "ne" => return Some(true),
            "uge" | "ugt" | "eq" => return Some(false),
            "slt" | "sle" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(true),
            "sge" | "sgt" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(false),
            _ => {}
        }
    }
    let is_ugt = env.ult_pairs.contains(&(rhs, lhs))
        || env.ult_pairs.iter().any(|&(x, mid)| x == rhs && env.ule_pairs.contains(&(mid, lhs)))
        || env.ule_pairs.iter().any(|&(x, mid)| x == rhs && env.ult_pairs.contains(&(mid, lhs)));
    if is_ugt {
        match pred {
            "ugt" | "uge" | "ne" => return Some(true),
            "ule" | "ult" | "eq" => return Some(false),
            "sgt" | "sge" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(true),
            "sle" | "slt" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(false),
            _ => {}
        }
    }
    if env.ule_pairs.contains(&(lhs, rhs)) {
        match pred {
            "ule" => return Some(true),
            "ugt" => return Some(false),
            "sle" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(true),
            "sgt" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(false),
            _ => {}
        }
    }
    if env.ule_pairs.contains(&(rhs, lhs)) {
        match pred {
            "uge" => return Some(true),
            "ult" => return Some(false),
            "sge" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(true),
            "slt" if a.s_lo >= 0 && b.s_lo >= 0 => return Some(false),
            _ => {}
        }
    }
    match pred {
        "eq" => {
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                return Some(x == y);
            }
            if a.s_hi < b.s_lo || b.s_hi < a.s_lo || a.u_hi < b.u_lo || b.u_hi < a.u_lo {
                return Some(false);
            }
        }
        "ne" => {
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                return Some(x != y);
            }
            if a.s_hi < b.s_lo || b.s_hi < a.s_lo || a.u_hi < b.u_lo || b.u_hi < a.u_lo {
                return Some(true);
            }
        }
        "slt" => {
            if a.s_hi < b.s_lo { return Some(true); }
            if a.s_lo >= b.s_hi { return Some(false); }
        }
        "sle" => {
            if a.s_hi <= b.s_lo { return Some(true); }
            if a.s_lo > b.s_hi { return Some(false); }
        }
        "sgt" => {
            if a.s_lo > b.s_hi { return Some(true); }
            if a.s_hi <= b.s_lo { return Some(false); }
        }
        "sge" => {
            if a.s_lo >= b.s_hi { return Some(true); }
            if a.s_hi < b.s_lo { return Some(false); }
        }
        "ult" => {
            if a.u_hi < b.u_lo { return Some(true); }
            if a.u_lo >= b.u_hi { return Some(false); }
        }
        "ule" => {
            if a.u_hi <= b.u_lo { return Some(true); }
            if a.u_lo > b.u_hi { return Some(false); }
        }
        "ugt" => {
            if a.u_lo > b.u_hi { return Some(true); }
            if a.u_hi <= b.u_lo { return Some(false); }
        }
        "uge" => {
            if a.u_lo >= b.u_hi { return Some(true); }
            if a.u_hi < b.u_lo { return Some(false); }
        }
        _ => {}
    }
    None
}

/// Evaluates whether `kind(a, b)` can overflow (`Some(false)` = provably never overflows, `Some(true)` = always overflows).
fn eval_overflow_flag(kind: OvfKind, a: IntRange, b: IntRange, bits: u32) -> Option<bool> {
    let max_u = umax(bits);
    let min_s = smin(bits);
    let max_s = smax(bits);
    match kind {
        OvfKind::UAdd => {
            if a.u_hi.checked_add(b.u_hi).is_some_and(|s| s <= max_u) {
                return Some(false);
            }
            if a.u_lo.checked_add(b.u_lo).is_none_or(|s| s > max_u) {
                return Some(true);
            }
        }
        OvfKind::SAdd => {
            let lo = a.s_lo.checked_add(b.s_lo);
            let hi = a.s_hi.checked_add(b.s_hi);
            if lo.is_some_and(|l| l >= min_s) && hi.is_some_and(|h| h <= max_s) {
                return Some(false);
            }
        }
        OvfKind::USub => {
            if a.u_lo >= b.u_hi {
                return Some(false);
            }
            if a.u_hi < b.u_lo {
                return Some(true);
            }
        }
        OvfKind::SSub => {
            let lo = a.s_lo.checked_sub(b.s_hi);
            let hi = a.s_hi.checked_sub(b.s_lo);
            if lo.is_some_and(|l| l >= min_s) && hi.is_some_and(|h| h <= max_s) {
                return Some(false);
            }
        }
        OvfKind::UMul => {
            if a.u_hi.checked_mul(b.u_hi).is_some_and(|p| p <= max_u) {
                return Some(false);
            }
        }
        OvfKind::SMul => {
            let c1 = a.s_lo.checked_mul(b.s_lo);
            let c2 = a.s_lo.checked_mul(b.s_hi);
            let c3 = a.s_hi.checked_mul(b.s_lo);
            let c4 = a.s_hi.checked_mul(b.s_hi);
            if let (Some(p1), Some(p2), Some(p3), Some(p4)) = (c1, c2, c3, c4) {
                let lo = p1.min(p2).min(p3).min(p4);
                let hi = p1.max(p2).max(p3).max(p4);
                if lo >= min_s && hi <= max_s {
                    return Some(false);
                }
            }
        }
    }
    None
}

/// Transfers an op's result range and returns `(optional_result_range, optional_overflow_flags_to_stamp)`.
fn transfer_op(
    ctx: &Context,
    module: &Module,
    op: OpId,
    env: &mut Env,
) -> (Option<IntRange>, Option<&'static str>) {
    let data = module.op(op);
    let name = module.get_string(data.name);

    // Record `llvm.intr.*add/sub/mul.with.overflow` pair provenance for `llvm.extractvalue[1]`.
    if data.results.len() == 1 && data.operands.len() == 2 {
        let ovf_kind = match name {
            "llvm.intr.uadd.with.overflow" => Some(OvfKind::UAdd),
            "llvm.intr.sadd.with.overflow" => Some(OvfKind::SAdd),
            "llvm.intr.usub.with.overflow" => Some(OvfKind::USub),
            "llvm.intr.ssub.with.overflow" => Some(OvfKind::SSub),
            "llvm.intr.umul.with.overflow" => Some(OvfKind::UMul),
            "llvm.intr.smul.with.overflow" => Some(OvfKind::SMul),
            _ => None,
        };
        if let Some(kind) = ovf_kind {
            let a = data.operands[0].value;
            let b = data.operands[1].value;
            if let Some(bits) = int_width(ctx, module, module.value(a).ty) {
                env.ovf_pairs.insert(data.results[0].0, (kind, a, b, bits));
            }
            return (None, None);
        }
    }

    // `llvm.extractvalue %p[0|1]` -> value or overflow flag of a tracked `*.with.overflow` intrinsic!
    if name == "llvm.extractvalue" && data.results.len() == 1 && data.operands.len() == 1 {
        let src = data.operands[0].value;
        let res = data.results[0].0;
        if let Some(&(kind, a, b, bits)) = env.ovf_pairs.get(&src) {
            let m = Matchers::new(module, ctx);
            let pos = match m.attr(op, "position") {
                Some(AttrValue::Int(id, _)) => module.get_int(*id),
                Some(AttrValue::DenseArray { values, .. } | AttrValue::List(values, _))
                    if values.len() == 1 =>
                {
                    match &values[0] {
                        AttrValue::Int(id, _) => module.get_int(*id),
                        _ => None,
                    }
                }
                _ => None,
            };
            if pos == Some(1) {
                env.ovf_flag_to_pair.insert(res, src);
                if let (Some(ar), Some(br)) = (env.get(ctx, module, a), env.get(ctx, module, b))
                    && let Some(ovf) = eval_overflow_flag(kind, ar, br, bits)
                {
                    if !ovf {
                        env.ovf_no_overflow.insert(src);
                    }
                    return (Some(IntRange::bool_val(ovf)), None);
                }
            } else if pos == Some(0) {
                env.ovf_val_result.insert(src, res);
                if let (Some(ar), Some(br)) = (env.get(ctx, module, a), env.get(ctx, module, b)) {
                    let no_ovf = env.ovf_no_overflow.contains(&src)
                        || eval_overflow_flag(kind, ar, br, bits) == Some(false);
                    if no_ovf {
                        if matches!(kind, OvfKind::USub) && br.u_lo >= 1 {
                            env.ult_pairs.insert((res, a));
                        }
                        if matches!(kind, OvfKind::UAdd) && br.u_lo >= 1 {
                            env.ult_pairs.insert((a, res));
                        }
                        return (non_overflow_value_range(kind, ar, br, bits), None);
                    }
                }
            }
        }
        return (None, None);
    }

    // Track `memref` producers' dim-0 length range so subsequent `memref.dim %m, 0` knows emptiness/non-emptiness.
    if data.results.len() == 1 {
        let res = data.results[0].0;
        if let Some(Type::Memref { dims, .. }) = ctx.get_type(module.value(res).ty.base()) {
            let idx_bits = module.target.pointer_width();
            if let Some(crate::parser::ir::types::Dim::Fixed(k)) = dims.first() {
                env.refine_memref_dim0(res, IntRange::constant(*k as i128, idx_bits));
            } else if name == "memref.from_ptr" && data.operands.len() == 2 {
                if let Some(nr) = env.get(ctx, module, data.operands[1].value) {
                    env.refine_memref_dim0(res, nr);
                }
            } else if matches!(name, "memref.alloc" | "memref.alloca") && data.operands.len() == 1 {
                if let Some(nr) = env.get(ctx, module, data.operands[0].value) {
                    env.refine_memref_dim0(res, nr);
                }
            } else if name == "memref.cast" && data.operands.len() == 1 {
                let src_r = memref_dim0_range(ctx, module, env, data.operands[0].value, idx_bits);
                env.refine_memref_dim0(res, src_r);
            }
        }
    }

    if data.results.len() != 1 {
        return (None, None);
    }
    let res = data.results[0].0;
    let Some(bits) = int_width(ctx, module, module.value(res).ty) else {
        return (None, None);
    };
    let m = Matchers::new(module, ctx);

    if name == "arith.constant" {
        if let Some(c) = m.const_value(res).and_then(|v| v.to_i128()) {
            return (Some(IntRange::constant(c, bits)), None);
        }
        return (None, None);
    }
    if name == "memref.dim" {
        if data.operands.len() == 2
            && m.const_value(data.operands[1].value).and_then(|v| v.to_i128()) == Some(0)
        {
            let mem = data.operands[0].value;
            let r = memref_dim0_range(ctx, module, env, mem, bits);
            env.memref_dim0_source.insert(res, mem);
            return (Some(r), None);
        }
        return (Some(IntRange::from_signed(0, smax(bits), bits)), None);
    }
    if name == "arith.assume_range" && data.operands.len() == 1 {
        let int_of_attr = |a: &AttrValue| -> Option<i128> {
            match a {
                AttrValue::Int(id, _) => module.get_int(*id),
                AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                    AttrValue::Int(id, _) => module.get_int(*id),
                    _ => None,
                },
                _ => None,
            }
        };
        if let (Some(lo_a), Some(hi_a)) = (m.attr(op, "lo"), m.attr(op, "hi"))
            && let (Some(lo_raw), Some(hi_raw)) = (int_of_attr(lo_a), int_of_attr(hi_a))
        {
            // `{lo, hi}` are unsigned bit patterns; `lo_u <= hi_u` is non-wrapping unsigned,
            // while `lo_u > hi_u` wraps across 0 (e.g. signed `-10..=10`).
            let lo_u = trunc_u(lo_raw, bits);
            let hi_u = trunc_u(hi_raw, bits);
            let r = if lo_u <= hi_u {
                IntRange::from_unsigned(lo_u, hi_u, bits)
            } else {
                let lo_s = sext_i(lo_u, bits);
                let hi_s = sext_i(hi_u, bits);
                if lo_s <= hi_s {
                    IntRange::from_signed(lo_s, hi_s, bits)
                } else {
                    IntRange::top(bits)
                }
            };
            env.refine(data.operands[0].value, r);
            return (Some(r), None);
        }
        if let Some(r_attr) = m.attr(op, "range")
            && let Some((lo, hi)) = attr_pair(ctx, module, r_attr)
            && lo <= hi
        {
            let r = if lo >= 0 && (hi as u128) <= umax(bits) {
                IntRange::from_unsigned(lo as u128, hi as u128, bits)
            } else {
                IntRange::from_signed(lo, hi, bits)
            };
            env.refine(data.operands[0].value, r);
            return (Some(r), None);
        }
        return (env.get(ctx, module, data.operands[0].value), None);
    }

    let op0 = data.operands.first().map(|u| u.value);
    let op1 = data.operands.get(1).map(|u| u.value);
    let op2 = data.operands.get(2).map(|u| u.value);

    match name {
        "arith.addi" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            let proven_nuw = a.u_hi.checked_add(b.u_hi).is_some_and(|s| s <= umax(bits));
            let proven_nsw = a.s_lo.checked_add(b.s_lo).is_some_and(|l| l >= smin(bits))
                && a.s_hi.checked_add(b.s_hi).is_some_and(|h| h <= smax(bits));
            let nuw = proven_nuw || has_overflow_flag(ctx, module, op, "nuw");
            let nsw = proven_nsw || has_overflow_flag(ctx, module, op, "nsw");
            let mut r = IntRange::top(bits);
            if nuw {
                let lo = a.u_lo.saturating_add(b.u_lo).min(umax(bits));
                let hi = a.u_hi.saturating_add(b.u_hi).min(umax(bits));
                r = r.intersect(IntRange::from_unsigned(lo, hi, bits));
                if b.u_lo >= 1 && let Some(lhs) = op0 {
                    env.ult_pairs.insert((lhs, res));
                }
            }
            if nsw {
                let lo = a.s_lo.saturating_add(b.s_lo).clamp(smin(bits), smax(bits));
                let hi = a.s_hi.saturating_add(b.s_hi).clamp(smin(bits), smax(bits));
                r = r.intersect(IntRange::from_signed(lo, hi, bits));
            }
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                r = IntRange::constant(x.wrapping_add(y), bits);
            }
            let flag = match (proven_nsw, proven_nuw) {
                (true, true) => Some("nsw,nuw"),
                (true, false) => Some("nsw"),
                (false, true) => Some("nuw"),
                (false, false) => None,
            };
            (Some(r), flag)
        }
        "arith.subi" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            let proven_nuw = a.u_lo >= b.u_hi;
            let proven_nsw = a.s_lo.checked_sub(b.s_hi).is_some_and(|l| l >= smin(bits))
                && a.s_hi.checked_sub(b.s_lo).is_some_and(|h| h <= smax(bits));
            let nuw = proven_nuw || has_overflow_flag(ctx, module, op, "nuw");
            let nsw = proven_nsw || has_overflow_flag(ctx, module, op, "nsw");
            let mut r = IntRange::top(bits);
            if nuw {
                let lo = a.u_lo.saturating_sub(b.u_hi);
                let hi = a.u_hi.saturating_sub(b.u_lo);
                r = r.intersect(IntRange::from_unsigned(lo, hi, bits));
                // Non-underflowing subtraction by >= 1 strictly decreases: `0 <= a - b < a`!
                if b.u_lo >= 1 && let Some(lhs) = op0 {
                    env.ult_pairs.insert((res, lhs));
                }
            }
            if nsw {
                let lo = a.s_lo.saturating_sub(b.s_hi).clamp(smin(bits), smax(bits));
                let hi = a.s_hi.saturating_sub(b.s_lo).clamp(smin(bits), smax(bits));
                r = r.intersect(IntRange::from_signed(lo, hi, bits));
            }
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                r = IntRange::constant(x.wrapping_sub(y), bits);
            }
            let flag = match (proven_nsw, proven_nuw) {
                (true, true) => Some("nsw,nuw"),
                (true, false) => Some("nsw"),
                (false, true) => Some("nuw"),
                (false, false) => None,
            };
            (Some(r), flag)
        }
        "arith.muli" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            let nuw = a.u_hi.checked_mul(b.u_hi).is_some_and(|p| p <= umax(bits));
            let smul = (
                a.s_lo.checked_mul(b.s_lo),
                a.s_lo.checked_mul(b.s_hi),
                a.s_hi.checked_mul(b.s_lo),
                a.s_hi.checked_mul(b.s_hi),
            );
            let nsw_bounds = match smul {
                (Some(p1), Some(p2), Some(p3), Some(p4)) => {
                    let lo = p1.min(p2).min(p3).min(p4);
                    let hi = p1.max(p2).max(p3).max(p4);
                    (lo >= smin(bits) && hi <= smax(bits)).then_some((lo, hi))
                }
                _ => None,
            };
            let mut r = IntRange::top(bits);
            if nuw {
                r = r.intersect(IntRange::from_unsigned(a.u_lo * b.u_lo, a.u_hi * b.u_hi, bits));
            }
            if let Some((lo, hi)) = nsw_bounds {
                r = r.intersect(IntRange::from_signed(lo, hi, bits));
            }
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                r = IntRange::constant(x.wrapping_mul(y), bits);
            }
            let flag = match (nsw_bounds.is_some(), nuw) {
                (true, true) => Some("nsw,nuw"),
                (true, false) => Some("nsw"),
                (false, true) => Some("nuw"),
                (false, false) => None,
            };
            (Some(r), flag)
        }
        "arith.divui" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            if b.u_lo > 0 {
                return (Some(IntRange::from_unsigned(a.u_lo / b.u_hi, a.u_hi / b.u_lo, bits)), None);
            }
            (None, None)
        }
        "arith.remui" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            if b.u_lo > 0 {
                let hi = a.u_hi.min(b.u_hi - 1);
                return (Some(IntRange::from_unsigned(0, hi, bits)), None);
            }
            (None, None)
        }
        "arith.andi" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                return (Some(IntRange::constant((trunc_u(x, bits) & trunc_u(y, bits)) as i128, bits)), None);
            }
            (Some(IntRange::from_unsigned(0, a.u_hi.min(b.u_hi), bits)), None)
        }
        "arith.ori" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                return (Some(IntRange::constant((trunc_u(x, bits) | trunc_u(y, bits)) as i128, bits)), None);
            }
            (Some(IntRange::from_unsigned(a.u_lo.max(b.u_lo), umax(bits), bits)), None)
        }
        "arith.xori" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                return (Some(IntRange::constant((trunc_u(x, bits) ^ trunc_u(y, bits)) as i128, bits)), None);
            }
            (None, None)
        }
        "arith.shrui" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            if b.u_hi < u128::from(bits) {
                let lo = a.u_lo >> (b.u_hi as u32);
                let hi = a.u_hi >> (b.u_lo as u32);
                return (Some(IntRange::from_unsigned(lo, hi, bits)), None);
            }
            (None, None)
        }
        "arith.shli" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            if let (Some(x), Some(y)) = (a.singleton(), b.singleton())
                && trunc_u(y, bits) < u128::from(bits)
            {
                let sh = trunc_u(y, bits) as u32;
                return (Some(IntRange::constant((trunc_u(x, bits).wrapping_shl(sh)) as i128, bits)), None);
            }
            (None, None)
        }
        "arith.extui" => {
            let Some(a) = op0.and_then(|v| env.get(ctx, module, v)) else { return (None, None) };
            (Some(IntRange::from_unsigned(a.u_lo, a.u_hi, bits)), None)
        }
        "arith.extsi" => {
            let Some(a) = op0.and_then(|v| env.get(ctx, module, v)) else { return (None, None) };
            (Some(IntRange::from_signed(a.s_lo, a.s_hi, bits)), None)
        }
        "arith.trunci" => {
            let Some(a) = op0.and_then(|v| env.get(ctx, module, v)) else { return (None, None) };
            if a.u_hi <= umax(bits) {
                return (Some(IntRange::from_unsigned(a.u_lo, a.u_hi, bits)), None);
            }
            if let Some(x) = a.singleton() {
                return (Some(IntRange::constant(x, bits)), None);
            }
            (None, None)
        }
        "arith.index_cast" | "arith.index_castui" | "gen.cast" => {
            let Some(src_v) = op0 else { return (None, None) };
            let Some(a) = env.get(ctx, module, src_v) else { return (None, None) };
            let is_unsigned = name == "arith.index_castui"
                || (name == "gen.cast" && m.attr(op, "unsigned").is_some());
            if a.bits == bits {
                // Lossless same-width cast (`index <-> i64`): preserve relational `ult`/`ule` facts!
                let res_v = module.op(op).results[0].0;
                let extra_ult: Vec<(ValueId, ValueId)> = env
                    .ult_pairs
                    .iter()
                    .filter_map(|&(x, y)| {
                        if x == src_v {
                            Some((res_v, y))
                        } else if y == src_v {
                            Some((x, res_v))
                        } else {
                            None
                        }
                    })
                    .collect();
                env.ult_pairs.extend(extra_ult);
                let extra_ule: Vec<(ValueId, ValueId)> = env
                    .ule_pairs
                    .iter()
                    .filter_map(|&(x, y)| {
                        if x == src_v {
                            Some((res_v, y))
                        } else if y == src_v {
                            Some((x, res_v))
                        } else {
                            None
                        }
                    })
                    .collect();
                env.ule_pairs.extend(extra_ule);
                return (Some(a), None);
            }
            if is_unsigned && a.bits < bits {
                return (Some(IntRange::from_unsigned(a.u_lo, a.u_hi, bits)), None);
            }
            if a.bits < bits {
                return (Some(IntRange::from_signed(a.s_lo, a.s_hi, bits)), None);
            }
            if a.u_hi <= umax(bits) {
                return (Some(IntRange::from_unsigned(a.u_lo, a.u_hi, bits)), None);
            }
            if let Some(x) = a.singleton() {
                return (Some(IntRange::constant(x, bits)), None);
            }
            (None, None)
        }
        "arith.minsi" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            (Some(IntRange::from_signed(a.s_lo.min(b.s_lo), a.s_hi.min(b.s_hi), bits)), None)
        }
        "arith.maxsi" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            (Some(IntRange::from_signed(a.s_lo.max(b.s_lo), a.s_hi.max(b.s_hi), bits)), None)
        }
        "arith.minui" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            (Some(IntRange::from_unsigned(a.u_lo.min(b.u_lo), a.u_hi.min(b.u_hi), bits)), None)
        }
        "arith.maxui" => {
            let (Some(a), Some(b)) = (op0.and_then(|v| env.get(ctx, module, v)), op1.and_then(|v| env.get(ctx, module, v))) else {
                return (None, None);
            };
            (Some(IntRange::from_unsigned(a.u_lo.max(b.u_lo), a.u_hi.max(b.u_hi), bits)), None)
        }
        "arith.select" => {
            let (Some(c), Some(a), Some(b)) = (
                op0.and_then(|v| env.get(ctx, module, v)),
                op1.and_then(|v| env.get(ctx, module, v)),
                op2.and_then(|v| env.get(ctx, module, v)),
            ) else {
                return (None, None);
            };
            match c.bool_const() {
                Some(true) => (Some(a), None),
                Some(false) => (Some(b), None),
                None => (Some(a.union(b)), None),
            }
        }
        "arith.cmpi" => {
            let (Some(lhs), Some(rhs)) = (op0, op1) else { return (None, None) };
            let (Some(a), Some(b)) = (env.get(ctx, module, lhs), env.get(ctx, module, rhs)) else {
                return (None, None);
            };
            let Some(AttrValue::Str(p, _)) = m.attr(op, "predicate") else { return (None, None) };
            let pred = module.get_string(*p);
            if let Some(res_b) = eval_cmpi(pred, lhs, rhs, a, b, env) {
                return (Some(IntRange::bool_val(res_b)), None);
            }
            (None, None)
        }
        _ => (None, None),
    }
}

/// Counts CFG predecessors of each block in `region`.
fn predecessor_counts(module: &Module, region: crate::parser::ir::ids::RegionId) -> AHashMap<BlockId, usize> {
    let mut counts: AHashMap<BlockId, usize> = AHashMap::new();
    for &b in &module.region(region).blocks {
        let term = module.block(b).tail;
        if term.is_valid() {
            for succ in &module.op(term).successors {
                *counts.entry(succ.block).or_default() += 1;
            }
        }
    }
    counts
}

/// Computes immediate dominators (`idom[b]`) for reachable blocks in `region` (excluding entry).
fn compute_idoms(
    module: &Module,
    region: crate::parser::ir::ids::RegionId,
) -> AHashMap<BlockId, BlockId> {
    let blocks = &module.region(region).blocks;
    let n = blocks.len();
    if n <= 1 {
        return AHashMap::new();
    }
    let mut idx_of: AHashMap<BlockId, usize> = AHashMap::with_capacity(n);
    for (i, &b) in blocks.iter().enumerate() {
        idx_of.insert(b, i);
    }
    let mut pred_lists: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &b) in blocks.iter().enumerate() {
        let term = module.block(b).tail;
        if term.is_valid() {
            for succ in &module.op(term).successors {
                if let Some(&j) = idx_of.get(&succ.block) {
                    pred_lists[j].push(i);
                }
            }
        }
    }
    // Simple RPO order from entry (0) for fast Cooper-Harvey-Kennedy convergence.
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, next_s)) = stack.last_mut() {
        let b = blocks[*u];
        let term = module.block(b).tail;
        let succ_len = if term.is_valid() { module.op(term).successors.len() } else { 0 };
        if *next_s < succ_len {
            let sblk = module.op(term).successors[*next_s].block;
            *next_s += 1;
            if let Some(&v) = idx_of.get(&sblk)
                && !visited[v]
            {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(*u);
            stack.pop();
        }
    }
    post.reverse();
    let mut rpo_num = vec![usize::MAX; n];
    for (pos, &b_idx) in post.iter().enumerate() {
        rpo_num[b_idx] = pos;
    }
    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[0] = Some(0);
    let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>], rpo_num: &[usize]| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a].unwrap_or(0);
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b].unwrap_or(0);
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b_idx in post.iter().skip(1) {
            let mut new_idom: Option<usize> = None;
            for &p in &pred_lists[b_idx] {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom, &rpo_num),
                    });
                }
            }
            if new_idom != idom[b_idx] {
                idom[b_idx] = new_idom;
                changed = true;
            }
        }
    }
    let mut out = AHashMap::with_capacity(n);
    for (i, &b) in blocks.iter().enumerate().skip(1) {
        if let Some(d) = idom[i] {
            out.insert(b, blocks[d]);
        }
    }
    out
}

fn run_on_func(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    callee_res_ranges: &AHashMap<IdentifierId, Vec<Option<(i128, i128)>>>,
    stats: &mut Stats,
) {
    let region = match ed.module().op(func).regions.first().copied() {
        Some(r) if matches!(ed.module().region(r).kind, RegionKind::SsaCfg | RegionKind::Callable) => r,
        _ => return,
    };
    let mut root_env = Env::default();
    seed_arg_ranges(ctx, ed.module(), func, &mut root_env);
    process_region(ed, ctx, region, &root_env, callee_res_ranges, stats);
}

fn process_region(
    ed: &mut Editor<'_>,
    ctx: &Context,
    region: crate::parser::ir::ids::RegionId,
    incoming: &Env,
    callee_res_ranges: &AHashMap<IdentifierId, Vec<Option<(i128, i128)>>>,
    stats: &mut Stats,
) {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    if blocks.is_empty() {
        return;
    }
    let preds = predecessor_counts(ed.module(), region);
    let idoms = compute_idoms(ed.module(), region);
    let mut block_envs: AHashMap<BlockId, Env> = AHashMap::new();
    let mut exit_envs: AHashMap<BlockId, Env> = AHashMap::new();
    block_envs.insert(blocks[0], incoming.clone());

    for block in blocks {
        let mut env = block_envs
            .remove(&block)
            .or_else(|| idoms.get(&block).and_then(|d| exit_envs.get(d)).cloned())
            .unwrap_or_else(|| incoming.clone());
        // Flatten any single-block `scf.execute_region` (e.g. from Dark `#ir { ... }`) in this block
        // so VRP sees `memref.dim`, `arith.cmpi`, `arith.addi`/`subi`, and `cf.assert` directly.
        loop {
            let mut flattened_any = false;
            let scan: Vec<OpId> = ed.module().block_ops(block).collect();
            for op in scan {
                if !ed.module().ops.contains(op) || ed.module().op(op).parent != block {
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
                    let Some(&last) = inner_ops.last() else { continue };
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
                    (inner_ops[..inner_ops.len() - 1].to_vec(), pairs)
                };
                for inner_op in plan.0 {
                    ed.move_before(inner_op, op);
                }
                for (res, val) in plan.1 {
                    ed.replace_all_uses(res, val);
                }
                ed.erase_op(op);
                flattened_any = true;
            }
            if !flattened_any {
                break;
            }
        }
        let ops: Vec<OpId> = ed.module().block_ops(block).collect();
        for op in ops {
            if !ed.module().op(op).parent.is_valid() {
                continue;
            }
            let name = ed.module().get_string(ed.module().op(op).name).to_owned();

            // 1. Structured control flow regions (`scf.if`, `scf.for`, `affine.for`, `scf.while`).
            if name == "scf.if" {
                let cond = ed.module().op(op).operands.first().map(|u| u.value);
                let regions: Vec<_> = ed.module().op(op).regions.to_vec();
                if let Some(c) = cond {
                    // Branch-local constant condition folding: if `c` is proven `true`/`false` in this branch's
                    // `env` (even if `c` was defined outside the branch), materialize a local constant so
                    // `simplify` immediately collapses the `scf.if` to the live branch.
                    if let Some(taken) = env.get(ctx, ed.module(), c).and_then(|r| r.bool_const()) {
                        let already_const = Matchers::new(ed.module(), ctx).const_value(c).is_some();
                        if !already_const {
                            let ty = ed.module().value(c).ty;
                            let attr = {
                                let m = Matchers::new(ed.module(), ctx);
                                int_constant(&m, ty, 1, &Integer::from(u8::from(taken))).0
                            };
                            let made = ed.create_op_before(ctx, op, "arith.constant", &[], &[ty], &[("value", attr)]);
                            let new_c = ed.module().op(made).results[0].0;
                            ed.set_operand(op, 0, new_c);
                            stats.branches_folded += 1;
                        }
                        if let Some(&live_r) = regions.get(if taken { 0 } else { 1 }) {
                            process_region(ed, ctx, live_r, &env, callee_res_ranges, stats);
                        }
                        continue;
                    }
                    if let Some(&then_r) = regions.first() {
                        let mut then_env = env.clone();
                        refine_from_cond(ctx, ed.module(), &mut then_env, c, true);
                        process_region(ed, ctx, then_r, &then_env, callee_res_ranges, stats);
                    }
                    if let Some(&else_r) = regions.get(1) {
                        let mut else_env = env.clone();
                        refine_from_cond(ctx, ed.module(), &mut else_env, c, false);
                        process_region(ed, ctx, else_r, &else_env, callee_res_ranges, stats);
                    }
                }
                continue;
            }
            if name == "scf.for" {
                let data = ed.module().op(op);
                let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
                let results: Vec<ValueId> = data.results.iter().map(|&(v, _)| v).collect();
                let body_r = data.regions.first().copied();
                if let (Some(&lb), Some(&ub), Some(&step), Some(r)) =
                    (operands.first(), operands.get(1), operands.get(2), body_r)
                {
                    let lbr = env.get(ctx, ed.module(), lb);
                    let ubr = env.get(ctx, ed.module(), ub);
                    let stepr = env.get(ctx, ed.module(), step);
                    // Zero-trip loop elimination (e.g. `for x in xs` on a statically empty Slice/Vec!):
                    if stepr.is_some_and(|s| s.s_lo > 0)
                        && let (Some(lr), Some(ur)) = (lbr, ubr)
                        && (lr.s_lo >= ur.s_hi || (lr.s_lo >= 0 && ur.s_lo >= 0 && lr.u_lo >= ur.u_hi))
                        && operands.len() == 3 + results.len()
                    {
                        for (k, &res) in results.iter().enumerate() {
                            ed.replace_all_uses(res, operands[3 + k]);
                        }
                        ed.erase_op(op);
                        stats.folded += 1;
                        continue;
                    }
                    let mut body_env = env.clone();
                    if let Some(&blk) = ed.module().region(r).blocks.first()
                        && let Some(&iv) = ed.module().block(blk).args.first()
                        && let Some(bits) = int_width(ctx, ed.module(), ed.module().value(iv).ty)
                    {
                        if stepr.is_some_and(|s| s.s_lo > 0) {
                            body_env.ult_pairs.insert((iv, ub));
                            let lo = lbr.map_or(smin(bits), |r| r.s_lo);
                            let hi = ubr.map_or(smax(bits), |r| r.s_hi.saturating_sub(1));
                            if lo <= hi {
                                body_env.refine(iv, IntRange::from_signed(lo, hi, bits));
                            }
                            if let (Some(lr), Some(ur)) = (lbr, ubr)
                                && ur.u_hi > 0
                                && lr.u_lo <= ur.u_hi - 1
                            {
                                body_env.refine(iv, IntRange::from_unsigned(lr.u_lo, ur.u_hi - 1, bits));
                            }
                        }
                    }
                    process_region(ed, ctx, r, &body_env, callee_res_ranges, stats);
                }
                continue;
            }
            if name == "affine.for" {
                let regions: Vec<_> = ed.module().op(op).regions.to_vec();
                let operands: Vec<ValueId> = ed.module().op(op).operands.iter().map(|u| u.value).collect();
                let results: Vec<ValueId> = ed.module().op(op).results.iter().map(|&(v, _)| v).collect();
                let (static_lb, static_ub) = {
                    let m = Matchers::new(ed.module(), ctx);
                    let int_attr = |k: &str| {
                        let a = m.attr(op, k)?;
                        let inner = match a {
                            AttrValue::Typed { value, .. } => ctx.get_attr(*value)?,
                            other => other,
                        };
                        match inner {
                            AttrValue::Int(id, _) => ed.module().get_int(*id),
                            _ => None,
                        }
                    };
                    (int_attr("lower_bound"), int_attr("upper_bound"))
                };
                let value_bounds = usize::from(static_lb.is_none()) + usize::from(static_ub.is_none());
                let idx_bits = ed.module().target.pointer_width();
                let lbr = match static_lb {
                    Some(c) => Some(IntRange::constant(c, idx_bits)),
                    None => operands.first().and_then(|&v| env.get(ctx, ed.module(), v)),
                };
                let ub_val = if static_ub.is_none() {
                    operands.get(usize::from(static_lb.is_none())).copied()
                } else {
                    None
                };
                let ubr = match static_ub {
                    Some(c) => Some(IntRange::constant(c, idx_bits)),
                    None => ub_val.and_then(|v| env.get(ctx, ed.module(), v)),
                };
                // Zero-trip `affine.for` elimination when `lb >= ub` (e.g. statically empty Slice/Vec):
                if let (Some(lr), Some(ur)) = (lbr, ubr)
                    && (lr.s_lo >= ur.s_hi || (lr.s_lo >= 0 && ur.s_lo >= 0 && lr.u_lo >= ur.u_hi))
                    && operands.len() == value_bounds + results.len()
                {
                    for (k, &res) in results.iter().enumerate() {
                        ed.replace_all_uses(res, operands[value_bounds + k]);
                    }
                    ed.erase_op(op);
                    stats.folded += 1;
                    continue;
                }
                if let Some(&r) = regions.first() {
                    let mut body_env = env.clone();
                    if let Some(&blk) = ed.module().region(r).blocks.first()
                        && let Some(&iv) = ed.module().block(blk).args.first()
                        && let Some(bits) = int_width(ctx, ed.module(), ed.module().value(iv).ty)
                    {
                        let lo = lbr.map_or(0, |r| r.s_lo.max(0));
                        let hi = ubr.map_or(smax(bits), |r| r.s_hi.saturating_sub(1));
                        if lo <= hi {
                            body_env.refine(iv, IntRange::from_signed(lo, hi, bits));
                        } else {
                            body_env.refine(iv, IntRange::from_signed(0, smax(bits), bits));
                        }
                        if let Some(ubv) = ub_val {
                            body_env.ult_pairs.insert((iv, ubv));
                        }
                        if let Some(ur) = ubr
                            && ur.u_hi > 0
                        {
                            let ulo = lbr.map_or(0, |r| r.u_lo);
                            if ulo <= ur.u_hi - 1 {
                                body_env.refine(iv, IntRange::from_unsigned(ulo, ur.u_hi - 1, bits));
                            }
                        }
                    }
                    process_region(ed, ctx, r, &body_env, callee_res_ranges, stats);
                }
                continue;
            }
            if !ed.module().op(op).regions.is_empty() {
                let regions: Vec<_> = ed.module().op(op).regions.to_vec();
                for r in regions {
                    if matches!(ed.module().region(r).kind, RegionKind::SsaCfg | RegionKind::Callable) {
                        process_region(ed, ctx, r, &env, callee_res_ranges, stats);
                    }
                }
                continue;
            }

            // 2. Proven-true `cf.assert` elimination & post-assert/assume refinement!
            if name == "llvm.intr.assume" {
                if let Some(cond) = ed.module().op(op).operands.first().map(|u| u.value) {
                    refine_from_cond(ctx, ed.module(), &mut env, cond, true);
                }
                continue;
            }
            if crate::parser::dialects::cf::is_assert(&name) {
                if let Some(cond) = ed.module().op(op).operands.first().map(|u| u.value) {
                    if env.get(ctx, ed.module(), cond).and_then(|r| r.bool_const()) == Some(true) {
                        ed.erase_op(op);
                        stats.asserts_removed += 1;
                        continue;
                    }
                    refine_from_cond(ctx, ed.module(), &mut env, cond, true);
                }
                continue;
            }

            // 3. `cf.cond_br` constant folding + single-predecessor branch refinement.
            if name == "cf.cond_br" {
                let cond = ed.module().op(op).operands.first().map(|u| u.value);
                let succs: Vec<(BlockId, Vec<ValueId>)> = ed
                    .module()
                    .op(op)
                    .successors
                    .iter()
                    .map(|s| (s.block, s.args.iter().map(|u| u.value).collect()))
                    .collect();
                if let (Some(c), true) = (cond, succs.len() == 2) {
                    if let Some(taken) = env.get(ctx, ed.module(), c).and_then(|r| r.bool_const()) {
                        let (tgt_blk, tgt_args) = if taken { &succs[0] } else { &succs[1] };
                        ed.create_op_at(ctx, Place::Before(op), "cf.br", &[], &[], &[], &[(*tgt_blk, tgt_args.as_slice())]);
                        ed.erase_op(op);
                        stats.branches_folded += 1;
                        if preds.get(tgt_blk).copied() == Some(1) {
                            block_envs.insert(*tgt_blk, env.clone());
                        }
                        continue;
                    }
                    if preds.get(&succs[0].0).copied() == Some(1) {
                        let mut t_env = env.clone();
                        refine_from_cond(ctx, ed.module(), &mut t_env, c, true);
                        block_envs.insert(succs[0].0, t_env);
                    }
                    if preds.get(&succs[1].0).copied() == Some(1) {
                        let mut f_env = env.clone();
                        refine_from_cond(ctx, ed.module(), &mut f_env, c, false);
                        block_envs.insert(succs[1].0, f_env);
                    }
                }
                continue;
            }

            // 4. `cf.br` single-predecessor propagation.
            if name == "cf.br" {
                if let Some(s0) = ed.module().op(op).successors.first()
                    && preds.get(&s0.block).copied() == Some(1)
                {
                    block_envs.insert(s0.block, env.clone());
                }
                continue;
            }

            // Seed `func.call` results from callee `res_attrs` range metadata (`{lo, hi}` / `{range = [lo, hi]}`).
            if name == "func.call" {
                let callee = match Matchers::new(ed.module(), ctx).attr(op, "callee") {
                    Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
                    _ => None,
                };
                if let Some(sym) = callee
                    && let Some(ranges) = callee_res_ranges.get(&sym)
                {
                    let results: Vec<ValueId> = ed.module().op(op).results.iter().map(|&(v, _)| v).collect();
                    for (res, opt_pair) in results.into_iter().zip(ranges.iter()) {
                        let Some(&(lo, hi)) = opt_pair.as_ref() else { continue };
                        let Some(bits) = int_width(ctx, ed.module(), ed.module().value(res).ty) else { continue };
                        if lo >= 0 && (hi as u128) <= umax(bits) {
                            env.refine(res, IntRange::from_unsigned(lo as u128, hi as u128, bits));
                        } else {
                            env.refine(res, IntRange::from_signed(lo, hi, bits));
                        }
                    }
                }
                continue;
            }

            // 5. Evaluate transfer function for arithmetic/comparison/overflow/assume ops.
            let (res_range, ovf_flag) = transfer_op(ctx, ed.module(), op, &mut env);

            // Fold `arith.select` on constant condition even for non-integer results.
            if name == "arith.select" && ed.module().op(op).operands.len() == 3 {
                let c = ed.module().op(op).operands[0].value;
                if let Some(b) = env.get(ctx, ed.module(), c).and_then(|r| r.bool_const()) {
                    let chosen = ed.module().op(op).operands[if b { 1 } else { 2 }].value;
                    let res = ed.module().op(op).results[0].0;
                    ed.replace_all_uses(res, chosen);
                    ed.erase_op(op);
                    stats.folded += 1;
                    continue;
                }
            }

            if let Some(r) = res_range {
                let res = ed.module().op(op).results[0].0;
                env.refine(res, r);
                // Constant-fold any pure non-constant op whose interval collapsed to a singleton!
                let can_fold = name != "arith.constant"
                    && name != "arith.assume_range"
                    && ed.module().op(op).flags.contains(OpFlags::PURE)
                    && !ed.module().op(op).flags.has_side_effects();
                if can_fold && let Some(cval) = r.singleton() {
                    let ty = ed.module().value(res).ty;
                    let attr = {
                        let m = Matchers::new(ed.module(), ctx);
                        let val_int = if r.bits == 1 {
                            Integer::from(cval & 1)
                        } else {
                            Integer::from(cval)
                        };
                        int_constant(&m, ty, r.bits, &val_int).0
                    };
                    let made = ed.create_op_before(ctx, op, "arith.constant", &[], &[ty], &[("value", attr)]);
                    let new_v = ed.module().op(made).results[0].0;
                    env.refine(new_v, r);
                    ed.replace_all_uses(res, new_v);
                    ed.erase_op(op);
                    stats.folded += 1;
                    continue;
                }
            }

            // Stamp `overflowFlags` (`nsw`/`nuw`) on proven non-wrapping `arith.addi`/`subi`/`muli`.
            if let Some(flag_str) = ovf_flag
                && matches!(name.as_str(), "arith.addi" | "arith.subi" | "arith.muli")
            {
                let has_flag = Matchers::new(ed.module(), ctx).attr(op, "overflowFlags").is_some();
                if !has_flag {
                    let sid = ed.module().intern_string(flag_str);
                    let attr = ctx.intern_attr(AttrValue::Str(sid, TokenSpanIndex::INVALID));
                    ed.set_attr(ctx, op, "overflowFlags", attr);
                    stats.overflow_flags += 1;
                }
            }
        }
        exit_envs.insert(block, env);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            ir::dumper::Writer,
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run as parse_ir,
    };

    fn run(src: &str, pipe: &str) -> String {
        let mut c = parse_ir(src);
        assert!(!c.has_error, "source parse error:\n{}", c.diagnostics);
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse(pipe, &reg).expect("pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("failed:\n{}", capture.take()));
        let mut text = String::new();
        Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        text
    }

    #[test]
    fn vrp_eliminates_within_overflow_assert_and_unlocks_purity() {
        let src = r#"
func.func @add_small(%a: i64 {range = [0, 100]}, %b: i64 {range = [0, 200]}) -> i64 {
    %t = arith.constant 1 : i1
    %p = llvm.intr.sadd.with.overflow %a, %b : i64
    %o = llvm.extractvalue %p[1] : !llvm.struct<(i64, i1)>
    %ok = arith.xori %o, %t : i1
    cf.assert %ok, "integer overflow"
    %r = arith.addi %a, %b : i64
    func.return %r : i64
}
"#;
        let out = run(src, "vrp, simplify, export-facts");
        assert!(!out.contains("cf.assert"), "overflow assert must be eliminated:\n{out}");
        assert!(!out.contains("with.overflow"), "dead overflow intrinsic must be DCEd:\n{out}");
        assert!(out.contains("nsw"), "addi must receive nsw/nuw flags:\n{out}");
        assert!(out.contains("memory = \"none\""), "eliminating trap must unlock automatic purity:\n{out}");
    }

    #[test]
    fn vrp_eliminates_loop_bounds_assert_and_folds_branch_predicate() {
        let src = r#"
func.func @sum_checked(%m: memref<?xi64>) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %n = memref.dim %m, %c0 : memref<?xi64>
    %z = arith.constant 0 : i64
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
        %ok = arith.cmpi ult, %i, %n : index
        cf.assert %ok, "bounds"
        %v = memref.load %m[%i] : memref<?xi64>
        %next = arith.addi %acc, %v : i64
        scf.yield %next : i64
    }
    func.return %res : i64
}
"#;
        let out = run(src, "vrp, simplify");
        assert!(!out.contains("cf.assert"), "loop IV < dim assert must be eliminated:\n{out}");
    }

    #[test]
    fn vrp_refines_across_cond_br_and_folds_impossible_check() {
        let src = r#"
func.func @guarded(%x: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c0 = arith.constant 0 : i64
    %lt = arith.cmpi slt, %x, %c10 : i64
    cf.cond_br %lt, ^small, ^big
^small:
    %c20 = arith.constant 20 : i64
    %always = arith.cmpi slt, %x, %c20 : i64
    cf.assert %always, "impossible"
    func.return %x : i64
^big:
    func.return %c0 : i64
}
"#;
        let out = run(src, "vrp, simplify");
        assert!(!out.contains("cf.assert"), "dominated x < 10 => x < 20 must eliminate assert:\n{out}");
    }

    #[test]
    fn vrp_reads_dark_lo_hi_arg_and_res_attrs_and_preserves_dom_facts_across_joins() {
        let src = r#"
func.func private @small_res() -> i64 attributes {res_attrs = [{lo = 0 : i64, hi = 50 : i64}]}
func.func @check(%x: i64 {lo = 0 : i64, hi = 100 : i64}, %c: i1) -> i64 {
    %r = func.call @small_res() : () -> i64
    %sum = arith.addi %x, %r : i64
    cf.cond_br %c, ^left, ^right
^left:
    cf.br ^join
^right:
    cf.br ^join
^join:
    %c200 = arith.constant 200 : i64
    %ok = arith.cmpi slt, %sum, %c200 : i64
    cf.assert %ok, "must hold via dominating lo/hi"
    func.return %sum : i64
}
"#;
        let out = run(src, "vrp, simplify");
        assert!(!out.contains("cf.assert"), "lo/hi + res_attrs + dominator join must eliminate assert:\n{out}");
    }
}
