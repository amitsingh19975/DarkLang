//! Who uses a value. Operands only point from user to value, so "every use of `v`" needs this.

use dark_lang_adt::arena::ArenaKey;
use smallvec::SmallVec;

use crate::parser::{
    analysis::{Analysis, AnalysisCx},
    ir::{
        ids::{OpId, ValueId},
        module::Module,
    },
    pass::{ChangeSet, PassResult, UseIndex, UseSite, UseSlot},
};

/// For every value used under an op: its uses, in program order. An immutable snapshot, for passes
/// that read. A pass that rewrites owns a mutable [`UseIndex`] instead (made from this with
/// [`to_index`](Self::to_index) when it is already computed).
///
/// Stored as one flat array: the uses of the value in arena slot `v` are
/// `uses[starts[v]..starts[v + 1]]`. No `Vec` per value, so building it is three linear passes
/// and two allocations however many values there are.
///
/// Operands of the op the analysis was asked about count; so do the values passed to successor
/// blocks. Values defined outside the subtree and used inside are included.
#[derive(Debug, Default)]
pub struct UseDefInfo {
    starts: Vec<u32>,
    uses: Vec<UseSite>,
}

impl UseDefInfo {
    pub fn uses_of(&self, v: ValueId) -> &[UseSite] {
        let slot = ArenaKey::index(v) as usize;
        match (self.starts.get(slot), self.starts.get(slot + 1)) {
            (Some(&start), Some(&end)) => &self.uses[start as usize..end as usize],
            _ => &[],
        }
    }

    pub fn has_uses(&self, v: ValueId) -> bool {
        !self.uses_of(v).is_empty()
    }

    /// No use under the op the analysis covers.
    pub fn is_dead(&self, v: ValueId) -> bool {
        !self.has_uses(v)
    }

    pub fn use_count(&self, v: ValueId) -> usize {
        self.uses_of(v).len()
    }

    /// The only use of `v`, if it has exactly one.
    pub fn single_use(&self, v: ValueId) -> Option<UseSite> {
        match self.uses_of(v) {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// The ops that use `v`, each once, in the order of their first use.
    pub fn users(&self, v: ValueId) -> Vec<OpId> {
        let mut seen: SmallVec<[OpId; 4]> = SmallVec::new();
        for site in self.uses_of(v) {
            if !seen.contains(&site.op) {
                seen.push(site.op);
            }
        }
        seen.into_vec()
    }

    /// A mutable copy for a pass that is about to edit, without walking the IR again.
    pub fn to_index(&self) -> UseIndex {
        let slots = self.starts.len().saturating_sub(1);
        let lists = (0..slots)
            .map(|slot| {
                let (s, e) = (self.starts[slot] as usize, self.starts[slot + 1] as usize);
                self.uses[s..e].iter().copied().collect()
            })
            .collect();
        UseIndex::from_lists(lists)
    }

    fn build(module: &Module, root: OpId) -> Self {
        // 1. every use with the arena slot of the value it reads, in program order
        let mut pairs: Vec<(u32, UseSite)> = Vec::new();
        let mut pending = vec![root];
        while let Some(op) = pending.pop() {
            let o = module.op(op);
            for (i, used) in o.operands.iter().enumerate() {
                pairs.push((
                    ArenaKey::index(used.value),
                    UseSite {
                        op,
                        slot: UseSlot::Operand(i as u32),
                    },
                ));
            }
            for (s, successor) in o.successors.iter().enumerate() {
                for (a, used) in successor.args.iter().enumerate() {
                    pairs.push((
                        ArenaKey::index(used.value),
                        UseSite {
                            op,
                            slot: UseSlot::Successor {
                                succ: s as u32,
                                arg: a as u32,
                            },
                        },
                    ));
                }
            }
            for &region in o.regions.iter().rev() {
                for &block in module.region(region).blocks.iter().rev() {
                    let ops: Vec<OpId> = module.block_ops(block).collect();
                    pending.extend(ops.into_iter().rev());
                }
            }
        }

        // 2. count per slot, prefix-sum into starts
        let slots = pairs
            .iter()
            .map(|&(slot, _)| slot as usize + 1)
            .max()
            .unwrap_or(0);
        let mut starts = vec![0u32; slots + 1];
        for &(slot, _) in &pairs {
            starts[slot as usize + 1] += 1;
        }
        for i in 0..slots {
            starts[i + 1] += starts[i];
        }

        // 3. place each use, keeping program order within a value
        let mut next = starts.clone();
        let mut uses = vec![
            UseSite {
                op: root,
                slot: UseSlot::Operand(0)
            };
            pairs.len()
        ];
        for (slot, site) in pairs {
            uses[next[slot as usize] as usize] = site;
            next[slot as usize] += 1;
        }
        UseDefInfo { starts, uses }
    }
}

impl Analysis for UseDefInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::STRUCTURE.union(ChangeSet::SSA);

    fn name() -> &'static str {
        "use-def"
    }

    fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self> {
        Ok(UseDefInfo::build(cx.module(), op))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::prelude::*, instrument::InstrumentManager, parser::analysis::AnalysisManager,
    };

    fn info(built: &crate::builder::Built, op: OpId) -> std::sync::Arc<UseDefInfo> {
        AnalysisManager::new()
            .get::<UseDefInfo>(&built.module, &built.ctx, &InstrumentManager::new(), op)
            .expect("computes")
    }

    #[test]
    fn uses_are_listed_in_program_order() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut ids = None;
        b.func("f")
            .arg("x", i32)
            .arg("y", i32)
            .returns(&[i32])
            .define(|b, a| {
                let first = b.addi(a[0], a[0]);
                let second = b.addi(first, a[0]);
                ids = Some((a[0], a[1], first, second));
                second
            });
        let built = b.finish().expect("builds");
        let (x, y, first, second) = ids.unwrap();
        let info = info(&built, built.module.root);

        assert_eq!(info.use_count(x.id), 3);
        assert_eq!(info.users(x.id).len(), 2, "two ops, one of them twice");
        assert!(info.is_dead(y.id));
        assert_eq!(info.use_count(first.id), 1);
        assert_eq!(info.use_count(second.id), 1, "the return");
        let site = info.single_use(first.id).unwrap();
        assert_eq!(site.slot, UseSlot::Operand(0));
        // the order of x's uses is the order of the ops
        let sites = info.uses_of(x.id);
        assert_eq!(
            sites.iter().map(|s| s.slot).collect::<Vec<_>>(),
            [
                UseSlot::Operand(0),
                UseSlot::Operand(1),
                UseSlot::Operand(1)
            ]
        );
    }

    #[test]
    fn values_passed_to_successors_and_into_nested_regions_count() {
        let mut b = Builder::new();
        let (i1, i32) = (b.i1(), b.i32());
        let mut ids = None;
        b.func("f").arg("c", i1).arg("x", i32).define(|b, a| {
            let join = b.block(&[i32]);
            let (zero, one) = (b.const_index(0), b.const_index(1));
            b.for_loop(zero, one, one, &[], |b, _, _| {
                b.addi(a[1], a[1]);
            });
            b.br(join, &[a[1]]);
            b.at(join);
            b.ret(&[]);
            ids = Some(a[1]);
        });
        let built = b.finish().expect("builds");
        let x = ids.unwrap();
        let info = info(&built, built.module.root);
        let sites = info.uses_of(x.id);
        assert_eq!(
            sites.len(),
            3,
            "two in the nested addi, one as a branch argument"
        );
        assert!(
            sites
                .iter()
                .any(|s| matches!(s.slot, UseSlot::Successor { succ: 0, arg: 0 }))
        );
    }

    #[test]
    fn only_the_subtree_is_covered() {
        let mut b = Builder::new();
        let i32 = b.i32();
        for name in ["f", "g"] {
            b.func(name).arg("a", i32).define(|b, a| {
                b.addi(a[0], a[0]);
            });
        }
        let built = b.finish().expect("builds");
        let f = built.module.body_ops(built.module.root).next().unwrap();
        let (whole, one) = (info(&built, built.module.root), info(&built, f));
        let total = |i: &UseDefInfo| {
            built
                .module
                .values
                .iter()
                .map(|(v, _)| i.use_count(v))
                .sum::<usize>()
        };
        assert_eq!(total(&one) * 2, total(&whole));
    }

    #[test]
    fn it_agrees_with_the_mutable_index_and_converts_to_it() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).define(|b, a| {
            let s = b.addi(a[0], a[0]);
            b.addi(s, a[0]);
        });
        let built = b.finish().expect("builds");
        let root = built.module.root;
        let info = info(&built, root);
        let fresh = UseIndex::build(&built.module, root);
        let converted = info.to_index();
        for (v, _) in built.module.values.iter() {
            assert_eq!(info.use_count(v), fresh.use_count(v));
            assert_eq!(converted.uses_of(v), info.uses_of(v));
        }
    }

    #[test]
    fn a_value_nobody_mentions_has_no_uses() {
        let info = UseDefInfo::default();
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut v = None;
        b.func("f").arg("x", i32).define(|_, a| v = Some(a[0]));
        let _built = b.finish().expect("builds");
        assert!(info.is_dead(v.unwrap().id));
        assert!(info.single_use(v.unwrap().id).is_none());
    }
}
