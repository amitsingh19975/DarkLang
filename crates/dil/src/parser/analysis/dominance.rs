//! Dominance between blocks, ops and values.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

use dark_lang_adt::dom_tree::KeyedDomTree;

use crate::parser::{
    analysis::{Analysis, AnalysisCx},
    ir::{
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
        value::ValueDef,
    },
    pass::{ChangeSet, PassResult},
};

/// Dominance for the regions under an op, built lazily: a tree per region on its first query (most
/// passes ask about one region of one function), and the order of the ops of a block on the first
/// query that needs it.
///
/// Every query takes the module, because both halves are computed from it on demand: the tree from
/// the region's blocks and the terminators' successors, the order from the block's op list. The
/// module must be the one the analysis was computed for, unchanged since (the manager drops this
/// analysis on any `STRUCTURE` or `CFG` change).
///
/// What counts as dominating:
/// - `SsaCfg` and `Callable` regions: the usual rule. A block dominates itself; a block that
///   cannot be reached from the entry is dominated by everything (nothing there runs) and
///   dominates nothing.
/// - `Graph` and `Asm` regions have no dominance requirement: everything dominates everything in
///   the same region.
/// - Across regions: what is defined in a region is visible in the regions nested in it, so a
///   block dominates a nested block when it dominates the block holding the op that owns it.
///
/// `dominates` on the tree is two integer compares, so checking every operand of every op of a
/// function (what the verifier does) is linear in its size.
#[derive(Default)]
pub struct DominanceInfo {
    /// The tree of each region, by region slot: built once by whichever thread asks first, and
    /// read without a lock after.
    trees: OnceLock<Box<[OnceLock<Option<Arc<KeyedDomTree<BlockId>>>>]>>,
    order: Order,
}

/// Position of each op in its block, filled a block at a time.
///
/// Dense tables by arena slot, so a query is two loads: no hashing, and no lock for the threads of
/// a parallel verifier to queue on. A block is filled by whichever thread asks first; two threads
/// filling the same block write the same numbers, so the race is harmless.
#[derive(Default)]
struct Order {
    /// Position in its block of the op in each op slot.
    position: OnceLock<Box<[AtomicU32]>>,
    /// Whether the block in each block slot has its positions written.
    done: OnceLock<Box<[AtomicBool]>>,
}

const NO_POSITION: u32 = u32::MAX;

impl DominanceInfo {
    /// Whether block `a` dominates block `b`.
    pub fn block_dominates(&self, module: &Module, a: BlockId, b: BlockId) -> bool {
        let Some(b) = lift_to_region(module, b, module.block(a).parent) else {
            return false; // `b` is not inside `a`'s region at all
        };
        let region = module.block(a).parent;
        match self.tree(module, region) {
            // no dominance requirement
            None => true,
            Some(tree) => {
                if !tree.contains(b) {
                    return true; // unreachable: dominated by everything
                }
                tree.dominates(a, b)
            }
        }
    }

    /// Whether `a` dominates `b` and they are different blocks.
    pub fn block_strictly_dominates(&self, module: &Module, a: BlockId, b: BlockId) -> bool {
        a != b && self.block_dominates(module, a, b)
    }

    /// Whether the results of `def` are visible at `user`: `user` (or the op that holds it, at
    /// the level of `def`) comes after `def` in the same block, or is in a block that `def`'s block
    /// strictly dominates. An op is not visible to itself.
    pub fn properly_dominates(&self, module: &Module, def: OpId, user: OpId) -> bool {
        let def_block = module.op(def).parent;
        let Some(user) = lift_op_to_block_region(module, user, def_block) else {
            return false;
        };
        let user_block = module.op(user).parent;
        if user_block == def_block {
            return match module.region(module.block(def_block).parent).kind {
                RegionKind::Graph | RegionKind::Asm => user != def,
                _ => self.before(module, def_block, def, user),
            };
        }
        self.block_strictly_dominates(module, def_block, user_block)
    }

    /// Whether `value` is visible at `user`: for a result, the op that made it properly dominates
    /// `user`; for a block argument, `user` is in that block or in one it dominates.
    pub fn value_dominates(&self, module: &Module, value: ValueId, user: OpId) -> bool {
        match module.value(value).def {
            ValueDef::OpResult { op } => self.properly_dominates(module, op, user),
            ValueDef::BlockArg { block, .. } => {
                let Some(user) = lift_op_to_block_region(module, user, block) else {
                    return false;
                };
                self.block_dominates(module, block, module.op(user).parent)
            }
            // parameters of the function and names that were never defined: visible everywhere
            // below the function (an undefined name is reported elsewhere)
            ValueDef::FuncParam { .. } | ValueDef::Undefined => true,
        }
    }

    /// The tree of `region`, or `None` for a region with no dominance.
    fn tree(&self, module: &Module, region: RegionId) -> Option<Arc<KeyedDomTree<BlockId>>> {
        use dark_lang_adt::arena::ArenaKey;
        let build = || match module.region(region).kind {
            RegionKind::Graph | RegionKind::Asm => None,
            RegionKind::SsaCfg | RegionKind::Callable => {
                module.region(region).blocks.first().map(|&entry| {
                    Arc::new(KeyedDomTree::build(entry, |block, out| {
                        let tail = module.block_tail(block);
                        if tail.is_valid() {
                            out.extend(module.op(tail).successors.iter().map(|s| s.block));
                        }
                    }))
                })
            }
        };
        let slots = self.trees.get_or_init(|| {
            (0..module.regions.slots())
                .map(|_| OnceLock::new())
                .collect()
        });
        match slots.get(region.index() as usize) {
            Some(slot) => slot.get_or_init(build).clone(),
            // the module grew since the table was sized: build without keeping it
            None => build(),
        }
    }

    /// Whether `a` comes before `b` in `block` (they are not the same op).
    fn before(&self, module: &Module, block: BlockId, a: OpId, b: OpId) -> bool {
        use dark_lang_adt::arena::ArenaKey;
        let position = self.order.position.get_or_init(|| {
            (0..module.ops.slots())
                .map(|_| AtomicU32::new(NO_POSITION))
                .collect()
        });
        let done = self.order.done.get_or_init(|| {
            (0..module.blocks.slots())
                .map(|_| AtomicBool::new(false))
                .collect()
        });
        let (block_slot, a_slot, b_slot) = (
            block.index() as usize,
            a.index() as usize,
            b.index() as usize,
        );
        if block_slot >= done.len() || a_slot >= position.len() || b_slot >= position.len() {
            // the module grew since the tables were sized: walk the block
            let mut seen_a = false;
            for op in module.block_ops(block) {
                if op == b {
                    return seen_a;
                }
                seen_a |= op == a;
            }
            return false;
        }
        if !done[block_slot].load(Ordering::Acquire) {
            for (i, op) in module.block_ops(block).enumerate() {
                position[op.index() as usize].store(i as u32, Ordering::Relaxed);
            }
            done[block_slot].store(true, Ordering::Release);
        }
        let (a, b) = (
            position[a_slot].load(Ordering::Relaxed),
            position[b_slot].load(Ordering::Relaxed),
        );
        a != NO_POSITION && b != NO_POSITION && a < b
    }
}

/// `block`, or the block that holds the op owning `block`'s region, and so on outward, until it
/// is a block of `region`. `None` if `region` does not contain it.
fn lift_to_region(module: &Module, mut block: BlockId, region: RegionId) -> Option<BlockId> {
    loop {
        let here = module.block(block).parent;
        if here == region {
            return Some(block);
        }
        block = module.op(module.region(here).parent).parent;
        if !block.is_valid() {
            return None;
        }
    }
}

/// `op`, or the op holding it outward, until it is in the region of `block`.
fn lift_op_to_block_region(module: &Module, mut op: OpId, block: BlockId) -> Option<OpId> {
    let region = module.block(block).parent;
    loop {
        let here = module.op(op).parent;
        if !here.is_valid() {
            return None;
        }
        let there = module.block(here).parent;
        if there == region {
            return Some(op);
        }
        op = module.region(there).parent;
    }
}

impl Analysis for DominanceInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::STRUCTURE.union(ChangeSet::CFG);

    fn name() -> &'static str {
        "dominance"
    }

    /// Nothing is built up front: trees and orders are made by the queries that need them.
    fn compute(_cx: &mut AnalysisCx<'_>, _op: OpId) -> PassResult<Self> {
        Ok(Self::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::prelude::*;

    /// entry -> (then | other) -> join, and a dead block.
    struct Diamond {
        built: crate::builder::Built,
        entry: BlockId,
        then: BlockId,
        other: BlockId,
        join: BlockId,
        dead: BlockId,
        defined: [ValueId; 3], // in entry, in then, in join
    }

    fn diamond() -> Diamond {
        let mut b = Builder::new();
        let (i1, i32) = (b.i1(), b.i32());
        let mut blocks = None;
        let mut defined = None;
        b.func("f").arg("c", i1).arg("x", i32).define(|b, a| {
            let (then, other, join, dead) =
                (b.block(&[]), b.block(&[]), b.block(&[]), b.block(&[]));
            let in_entry = b.addi(a[1], a[1]);
            b.cond_br(a[0], (then, &[]), (other, &[]));
            b.at(then);
            let in_then = b.addi(in_entry, in_entry);
            b.br(join, &[]);
            b.at(other);
            b.br(join, &[]);
            b.at(join);
            let in_join = b.addi(in_entry, in_entry);
            b.ret(&[]);
            b.at(dead);
            b.ret(&[]);
            blocks = Some((then, other, join, dead));
            defined = Some([in_entry.id, in_then.id, in_join.id]);
        });
        let built = b.finish_lenient().0;
        let func = built.module.body_ops(built.module.root).next().unwrap();
        let region = built.module.op(func).regions[0];
        let entry = built.module.region(region).blocks[0];
        let (then, other, join, dead) = blocks.unwrap();
        Diamond {
            entry,
            then: then.0,
            other: other.0,
            join: join.0,
            dead: dead.0,
            defined: defined.unwrap(),
            built,
        }
    }

    #[test]
    fn blocks_dominate_along_the_diamond() {
        let d = diamond();
        let (m, dom) = (&d.built.module, DominanceInfo::default());
        assert!(dom.block_dominates(m, d.entry, d.join));
        assert!(dom.block_dominates(m, d.entry, d.then));
        assert!(
            dom.block_dominates(m, d.join, d.join),
            "a block dominates itself"
        );
        assert!(!dom.block_strictly_dominates(m, d.join, d.join));
        assert!(
            !dom.block_dominates(m, d.then, d.join),
            "the other branch can reach it"
        );
        assert!(!dom.block_dominates(m, d.then, d.other));
        assert!(!dom.block_dominates(m, d.join, d.entry));
    }

    #[test]
    fn an_unreachable_block_is_dominated_by_everything_and_dominates_nothing() {
        let d = diamond();
        let (m, dom) = (&d.built.module, DominanceInfo::default());
        assert!(dom.block_dominates(m, d.then, d.dead));
        assert!(!dom.block_dominates(m, d.dead, d.join));
    }

    #[test]
    fn a_value_is_visible_where_its_definition_dominates() {
        let d = diamond();
        let m = &d.built.module;
        let dom = DominanceInfo::default();
        let user_in = |block: BlockId| m.block_head(block);
        let [in_entry, in_then, _] = d.defined;
        assert!(dom.value_dominates(m, in_entry, user_in(d.join)));
        assert!(dom.value_dominates(m, in_entry, user_in(d.then)));
        // defined in `then`, used in `join`: not on every path
        assert!(!dom.value_dominates(m, in_then, user_in(d.join)));
        // ... but fine for the op after it in the same block
        let after = m.op(user_in(d.then)).next;
        assert!(dom.value_dominates(m, in_then, after));
    }

    #[test]
    fn order_within_a_block_decides() {
        let d = diamond();
        let m = &d.built.module;
        let dom = DominanceInfo::default();
        let first = m.block_head(d.join);
        let second = m.op(first).next;
        assert!(dom.properly_dominates(m, first, second));
        assert!(!dom.properly_dominates(m, second, first));
        assert!(
            !dom.properly_dominates(m, first, first),
            "an op is not visible to itself"
        );
    }

    #[test]
    fn what_is_defined_outside_is_visible_inside_a_nested_region() {
        let mut b = Builder::new();
        let (i1, i32) = (b.i1(), b.i32());
        let mut ids = None;
        b.func("f").arg("c", i1).arg("x", i32).define(|b, a| {
            let outside = b.addi(a[1], a[1]);
            let mut inner = None;
            let (zero, one) = (b.const_index(0), b.const_index(1));
            b.for_loop(zero, one, one, &[], |b, _, _| {
                inner = Some(b.addi(outside, outside));
            });
            let after = b.addi(outside, outside);
            ids = Some((outside, inner.unwrap(), after));
        });
        let built = b.finish().expect("builds");
        let m = &built.module;
        let (outside, inner, after) = ids.unwrap();
        let def_op = |v: Value| match m.value(v.id).def {
            ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        let dom = DominanceInfo::default();
        assert!(
            dom.properly_dominates(m, def_op(outside), def_op(inner)),
            "nested sees outer"
        );
        assert!(
            !dom.properly_dominates(m, def_op(inner), def_op(after)),
            "outer does not see nested"
        );
    }

    #[test]
    fn graph_regions_have_no_dominance_requirement() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.op("test.graph")
            .region(crate::builder::Kind::Graph, &[], |b, _| {
                b.op("test.a").result(i32).build();
                b.op("test.b").result(i32).build();
            })
            .build();
        let built = b.finish_lenient().0;
        let m = &built.module;
        let find = |name: &str| {
            m.ops
                .iter()
                .find(|(_, o)| m.get_string(o.name) == name)
                .map(|(id, _)| id)
                .unwrap()
        };
        let (a, b_op) = (find("test.a"), find("test.b"));
        let dom = DominanceInfo::default();
        assert!(dom.properly_dominates(m, a, b_op));
        assert!(
            dom.properly_dominates(m, b_op, a),
            "a graph region has no order"
        );
        assert!(!dom.properly_dominates(m, a, a));
    }

    #[test]
    fn it_is_an_analysis_the_manager_can_cache() {
        use crate::{instrument::InstrumentManager, parser::analysis::AnalysisManager};
        let d = diamond();
        let m = &d.built.module;
        let func = m.body_ops(m.root).next().unwrap();
        let mut manager = AnalysisManager::new();
        let info = manager
            .get::<DominanceInfo>(m, &d.built.ctx, &InstrumentManager::new(), func)
            .unwrap();
        assert!(info.block_dominates(m, d.entry, d.join));
    }
}
