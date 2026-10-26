//! Native SSA use index maintained by the rewriter.

use ahash::AHashMap;
use smallvec::SmallVec;

use crate::parser::ir::{
    ids::{OpId, ValueId},
    module::Module,
    op::Op,
    operand::Operand,
};

pub(crate) fn for_each_ssa_use(operand: &Operand, f: &mut impl FnMut(ValueId)) {
    match operand {
        Operand::Ssa(value) => f(*value),
        Operand::MemAddr {
            ssa_offset: Some(value),
            ..
        } => f(*value),
        Operand::BlockRef { args, .. } => {
            for argument in args {
                for_each_ssa_use(argument, f);
            }
        }
        _ => {}
    }
}

pub(crate) fn for_each_ssa_use_mut(operand: &mut Operand, f: &mut impl FnMut(&mut ValueId)) {
    match operand {
        Operand::Ssa(value) => f(value),
        Operand::MemAddr {
            ssa_offset: Some(value),
            ..
        } => f(value),
        Operand::BlockRef { args, .. } => {
            for argument in args {
                for_each_ssa_use_mut(argument, f);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Default)]
pub struct UseDefInfo {
    users: AHashMap<ValueId, SmallVec<[OpId; 4]>>,
}

impl UseDefInfo {
    pub fn users(&self, value: ValueId) -> &[OpId] {
        self.users.get(&value).map_or(&[], SmallVec::as_slice)
    }

    pub fn is_used(&self, value: ValueId) -> bool {
        self.users.contains_key(&value)
    }

    pub fn use_count(&self, value: ValueId) -> usize {
        self.users(value).len()
    }

    pub fn add_use(&mut self, value: ValueId, user: OpId) {
        let users = self.users.entry(value).or_default();
        if !users.contains(&user) {
            users.push(user);
        }
    }

    pub fn remove_use(&mut self, value: ValueId, user: OpId) {
        let Some(users) = self.users.get_mut(&value) else {
            return;
        };
        if let Some(index) = users.iter().position(|&candidate| candidate == user) {
            users.swap_remove(index);
        }
        if users.is_empty() {
            self.users.remove(&value);
        }
    }

    pub fn merge_uses(&mut self, old: ValueId, new: ValueId) {
        if old == new {
            return;
        }
        let Some(moved) = self.users.remove(&old) else {
            return;
        };
        for user in moved {
            self.add_use(new, user);
        }
    }

    pub fn is_trivially_dead(&self, module: &Module, op: OpId) -> bool {
        let op = module.op(op);
        !op.results.is_empty()
            && op.regions.is_empty()
            && !op.has_side_effects()
            && op.results.iter().all(|&result| !self.is_used(result))
    }

    pub fn build(module: &Module, target: OpId) -> Self {
        let mut info = Self::default();
        if module.ops.contains(target) {
            info.index_subtree(module, target);
        }
        info
    }

    fn index_subtree(&mut self, module: &Module, op_id: OpId) {
        self.index_op(op_id, module.op(op_id));
        for &region in &module.op(op_id).regions {
            for &block in &module.region(region).blocks {
                for child in module.block_ops(block) {
                    self.index_subtree(module, child);
                }
            }
        }
    }

    fn index_op(&mut self, op_id: OpId, op: &Op) {
        for operand in &op.operands {
            for_each_ssa_use(operand, &mut |value| self.add_use(value, op_id));
        }
    }

    pub(crate) fn remove_user(&mut self, op_id: OpId) {
        self.users.retain(|_, users| {
            users.retain(|user| *user != op_id);
            !users.is_empty()
        });
    }
}

#[cfg(test)]
mod tests {
    use dark_lang_adt::arena::ArenaKey;

    use super::{for_each_ssa_use, for_each_ssa_use_mut};
    use crate::parser::ir::{ids::ValueId, operand::Operand};

    #[test]
    fn visits_and_rewrites_nested_branch_uses() {
        let old = ValueId::new(1, 0);
        let new = ValueId::new(2, 0);
        let mut operand = Operand::BlockRef {
            label: Default::default(),
            args: vec![Operand::Ssa(old), Operand::Ssa(old)],
            arg_spans: vec![],
        };
        let mut uses = Vec::new();
        for_each_ssa_use(&operand, &mut |value| uses.push(value));
        assert_eq!(uses, vec![old, old]);
        for_each_ssa_use_mut(&mut operand, &mut |value| {
            if *value == old {
                *value = new;
            }
        });
        uses.clear();
        for_each_ssa_use(&operand, &mut |value| uses.push(value));
        assert_eq!(uses, vec![new, new]);
    }
}
