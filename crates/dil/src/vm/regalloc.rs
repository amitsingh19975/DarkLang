//! Stage B — liveness-based linear-scan slot allocation (replaces Stage A's
//! one-slot-per-value). Reuses the generic `LivenessInfo` over a region's CFG;
//! `phi_uses` carries the block args. Produces a `ValueId → Slot` map with reuse.

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::dom_tree::{Cfg, NodeIndex};
use dark_lang_common::analysis::liveness::{BlockDefs, LiveDefs, LivenessInfo};
use dark_lang_common::value_store::IdentifierId;

use crate::old_parser::ir::{
    ids::{BlockId, OpId, ValueId},
    module::IrModule,
    operand::IrOperand,
};
use crate::old_parser::pass::dominance::{CfgNode, RegionCfg};
use crate::old_parser::pass::use_def::for_each_ssa_use;

use super::insn::Slot;

/// Dense value index for the generic liveness (`ValueId` is a generational arena
/// key, not a usable `NodeIndex`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct ValIdx(u32);

impl NodeIndex for ValIdx {
    fn entry() -> Self {
        ValIdx(0)
    }
    fn index(self) -> usize {
        self.0 as usize
    }
    fn from_index(i: usize) -> Self {
        ValIdx(i as u32)
    }
}

/// CFG + per-block use/def/phi info for the liveness pass.
struct LivenessCfg<'a> {
    cfg: RegionCfg,
    module: &'a IrModule,
    block_ids: &'a [BlockId],
    v2i: &'a AHashMap<ValueId, ValIdx>,
    label_to_idx: &'a AHashMap<IdentifierId, usize>,
}

impl Cfg for LivenessCfg<'_> {
    type Node = CfgNode;
    fn node_count(&self) -> usize {
        self.cfg.node_count()
    }
    fn preds(&self, b: CfgNode) -> &[CfgNode] {
        self.cfg.preds(b)
    }
    fn succs(&self, b: CfgNode) -> &[CfgNode] {
        self.cfg.succs(b)
    }
    fn rpo(&self) -> Vec<CfgNode> {
        self.cfg.rpo()
    }
}

impl LiveDefs for LivenessCfg<'_> {
    type Block = CfgNode;
    type Value = ValIdx;

    fn block_defs(&self, b: CfgNode) -> BlockDefs<CfgNode, ValIdx> {
        let bid = self.block_ids[b.0 as usize];
        let m = self.module;
        let mut defs = AHashSet::new();
        let mut upward = AHashSet::new();
        let mut defined: AHashSet<ValueId> = AHashSet::new();

        // Block args are defs of this block.
        for &a in &m.block(bid).args {
            defs.insert(self.v2i[&a]);
            defined.insert(a);
        }
        // Ops: a use before a local def is upward; results are defs. Branch-arg
        // (`BlockRef`) operands are NOT counted here — they're phi-uses of the
        // successor (handled below from the predecessor side).
        let ops: Vec<OpId> = m.block_ops(bid).collect();
        for oid in &ops {
            for operand in &m.op(*oid).operands {
                if matches!(operand, IrOperand::BlockRef { .. }) {
                    continue;
                }
                for_each_ssa_use(operand, &mut |v| {
                    if !defined.contains(&v) {
                        upward.insert(self.v2i[&v]);
                    }
                });
            }
            for &r in &m.op(*oid).results {
                defs.insert(self.v2i[&r]);
                defined.insert(r);
            }
        }

        // phi_uses[pred] = the BlockRef args each predecessor's terminator passes
        // to THIS block (≡ phi operands) → injected into live_out[pred].
        let mut phi_uses: AHashMap<CfgNode, AHashSet<ValIdx>> = AHashMap::new();
        for &pred in self.cfg.preds(b) {
            let pbid = self.block_ids[pred.0 as usize];
            let term = m.block_last(pbid);
            if !term.is_valid() {
                continue;
            }
            for operand in &m.op(term).operands {
                if let IrOperand::BlockRef { label, args, .. } = operand {
                    if self.label_to_idx.get(label) == Some(&(b.0 as usize)) {
                        for arg in args {
                            for_each_ssa_use(arg, &mut |v| {
                                phi_uses.entry(pred).or_default().insert(self.v2i[&v]);
                            });
                        }
                    }
                }
            }
        }

        BlockDefs {
            upward_uses: upward,
            defs,
            phi_uses,
        }
    }
}

/// Linear-scan slot allocation for a function body. Returns `(ValueId→Slot,
/// num_slots)`. Conservative single live interval per value (no holes) →
/// never reuses a slot for an overlapping value.
pub fn allocate(
    module: &IrModule,
    block_ids: &[BlockId],
    params: &[ValueId],
) -> (AHashMap<ValueId, Slot>, u16) {
    // ── Collect values → dense ValIdx (params, block args, op results) ────────
    let mut rev: Vec<ValueId> = Vec::new();
    let mut v2i: AHashMap<ValueId, ValIdx> = AHashMap::new();
    let mut intern = |v: ValueId, rev: &mut Vec<ValueId>, v2i: &mut AHashMap<ValueId, ValIdx>| {
        if !v2i.contains_key(&v) {
            v2i.insert(v, ValIdx(rev.len() as u32));
            rev.push(v);
        }
    };
    for &p in params {
        intern(p, &mut rev, &mut v2i);
    }
    for &bid in block_ids {
        for &a in &module.block(bid).args {
            intern(a, &mut rev, &mut v2i);
        }
        let ops: Vec<OpId> = module.block_ops(bid).collect();
        for oid in ops {
            for &r in &module.op(oid).results {
                intern(r, &mut rev, &mut v2i);
            }
        }
    }
    let n = rev.len();
    if n == 0 {
        return (AHashMap::new(), 0);
    }

    // ── Liveness ──────────────────────────────────────────────────────────────
    let cfg = RegionCfg::build(module, block_ids);
    let order: Vec<usize> = cfg.rpo().iter().map(|nd| nd.0 as usize).collect();
    let label_to_idx: AHashMap<IdentifierId, usize> = block_ids
        .iter()
        .enumerate()
        .map(|(i, &bid)| (module.block(bid).label, i))
        .collect();
    let live = {
        let lcfg = LivenessCfg {
            cfg: RegionCfg::build(module, block_ids),
            module,
            block_ids,
            v2i: &v2i,
            label_to_idx: &label_to_idx,
        };
        LivenessInfo::compute(&lcfg)
    };

    // ── Program-point numbering (linearized order) ────────────────────────────
    let mut point_of_op: AHashMap<OpId, usize> = AHashMap::new();
    let mut blk_first = vec![0usize; block_ids.len()];
    let mut blk_last = vec![0usize; block_ids.len()];
    let mut counter = 0usize;
    for &bidx in &order {
        blk_first[bidx] = counter;
        let ops: Vec<OpId> = module.block_ops(block_ids[bidx]).collect();
        for oid in &ops {
            point_of_op.insert(*oid, counter);
            counter += 1;
        }
        blk_last[bidx] = counter.saturating_sub(1).max(blk_first[bidx]);
    }

    // ── Conservative intervals [min-live-point, max-live-point] ───────────────
    let mut start = vec![usize::MAX; n];
    let mut end = vec![0usize; n];
    let mut set_start = |vi: ValIdx, p: usize, start: &mut [usize]| {
        start[vi.0 as usize] = start[vi.0 as usize].min(p);
    };
    let mut set_end = |vi: ValIdx, p: usize, end: &mut [usize]| {
        end[vi.0 as usize] = end[vi.0 as usize].max(p);
    };
    // Params defined at entry (point 0).
    for &p in params {
        let vi = v2i[&p];
        set_start(vi, 0, &mut start);
    }
    for &bidx in &order {
        let bf = blk_first[bidx];
        let bl = blk_last[bidx];
        let bid = block_ids[bidx];
        let cn = CfgNode(bidx as u32);
        for vi in live.live_in.get(&cn).into_iter().flatten() {
            set_start(*vi, bf, &mut start);
            set_end(*vi, bf, &mut end);
        }
        for vi in live.live_out.get(&cn).into_iter().flatten() {
            set_end(*vi, bl, &mut end);
        }
        for &a in &module.block(bid).args {
            set_start(v2i[&a], bf, &mut start);
            set_end(v2i[&a], bf, &mut end);
        }
        let ops: Vec<OpId> = module.block_ops(bid).collect();
        for oid in ops {
            let p = point_of_op[&oid];
            for &r in &module.op(oid).results {
                let vi = v2i[&r];
                set_start(vi, p, &mut start);
                set_end(vi, p, &mut end);
            }
            for operand in &module.op(oid).operands {
                for_each_ssa_use(operand, &mut |v| {
                    set_end(v2i[&v], p, &mut end);
                });
            }
        }
    }
    for s in &mut start {
        if *s == usize::MAX {
            *s = 0;
        }
    }

    // ── Coalescing: merge each block arg with its incoming value(s) when their
    // live intervals don't overlap, so the out-of-SSA edge move becomes a no-op
    // (`slot N ← slot N`) and is dropped at emission. Union-find over groups; a
    // group's interval is the span-union of its members (conservative). ─────────
    let mut parent: Vec<usize> = (0..n).collect();
    let mut g_start = start.clone();
    let mut g_end = end.clone();
    fn find(parent: &mut [usize], x: usize) -> usize {
        let mut r = x;
        while parent[r] != r {
            r = parent[r];
        }
        let mut c = x;
        while parent[c] != r {
            let next = parent[c];
            parent[c] = r;
            c = next;
        }
        r
    }

    // Move pairs: (block arg, incoming value) for every predecessor edge.
    let mut pairs: Vec<(ValIdx, ValIdx)> = Vec::new();
    for &bid in block_ids {
        let args = &module.block(bid).args;
        if args.is_empty() {
            continue;
        }
        let this_idx = label_to_idx[&module.block(bid).label];
        let cn = CfgNode(this_idx as u32);
        for &pred in cfg.preds(cn) {
            let pbid = block_ids[pred.0 as usize];
            let term = module.block_last(pbid);
            if !term.is_valid() {
                continue;
            }
            for operand in &module.op(term).operands {
                if let IrOperand::BlockRef {
                    label,
                    args: br_args,
                    ..
                } = operand
                {
                    if label_to_idx.get(label) != Some(&this_idx) {
                        continue;
                    }
                    for (i, arg) in br_args.iter().enumerate() {
                        if let (Some(&dst), IrOperand::Ssa(src)) = (args.get(i), arg) {
                            pairs.push((v2i[&dst], v2i[src]));
                        }
                    }
                }
            }
        }
    }
    for (a, b) in pairs {
        let ra = find(&mut parent, a.0 as usize);
        let rb = find(&mut parent, b.0 as usize);
        if ra == rb {
            continue;
        }
        // Coalesce only if the two groups' intervals are disjoint.
        let disjoint = g_end[ra] < g_start[rb] || g_end[rb] < g_start[ra];
        if disjoint {
            parent[rb] = ra;
            g_start[ra] = g_start[ra].min(g_start[rb]);
            g_end[ra] = g_end[ra].max(g_end[rb]);
        }
    }

    // ── Linear scan over coalesce-group representatives ───────────────────────
    let mut reps: Vec<usize> = (0..n).filter(|&i| find(&mut parent, i) == i).collect();
    reps.sort_by_key(|&r| g_start[r]);

    let mut rep_slot: AHashMap<usize, Slot> = AHashMap::new();
    let mut active: Vec<(usize, Slot)> = Vec::new(); // (group end, slot)
    let mut free: Vec<Slot> = Vec::new();
    let mut next_slot: u16 = 0;

    for r in reps {
        let s = g_start[r];
        active.retain(|&(e, slot)| {
            if e < s {
                free.push(slot);
                false
            } else {
                true
            }
        });
        let slot = free.pop().unwrap_or_else(|| {
            let s = Slot(next_slot);
            next_slot += 1;
            s
        });
        rep_slot.insert(r, slot);
        active.push((g_end[r], slot));
    }

    let mut slot_of: AHashMap<ValueId, Slot> = AHashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        slot_of.insert(rev[i], rep_slot[&r]);
    }

    (slot_of, next_slot)
}
