//! Who uses a value. Operands only point from user to value, so "all uses of v" needs this.

use crate::parser::{
    analysis::{Analysis, AnalysisCx},
    ir::ids::{OpId, ValueId},
    pass::{ChangeSet, PassResult},
};

/// For every value defined under the op: its users (op and operand index), in program order.
///
/// Successor arguments count as uses. Block arguments are values like results.
pub struct UseDefInfo {
    // CSR-style: `starts[v]..starts[v + 1]` indexes `uses`, so one allocation and no Vec per value.
    starts: Vec<u32>,
    uses: Vec<(OpId, u32)>,
}

impl UseDefInfo {
    pub fn uses_of(&self, _v: ValueId) -> &[(OpId, u32)] {
        todo!()
    }

    pub fn has_uses(&self, v: ValueId) -> bool {
        !self.uses_of(v).is_empty()
    }

    pub fn use_count(&self, v: ValueId) -> usize {
        self.uses_of(v).len()
    }
}

impl Analysis for UseDefInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::STRUCTURE.union(ChangeSet::SSA);

    fn name() -> &'static str {
        "use-def"
    }

    fn compute(_cx: &mut AnalysisCx<'_>, _op: OpId) -> PassResult<Self> {
        todo!("count, prefix-sum, fill; parallelise over the ops of isolated children above a size threshold")
    }
}
