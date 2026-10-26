use crate::parser::{
    ir::{ids::OpId, module::Module},
    pass::{Analysis, AnalysisManager, PassResult},
    rewrite::{ChangeSet, UseDefInfo},
};

impl Analysis for UseDefInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::SSA.union(ChangeSet::STRUCTURE);

    fn name() -> &'static str {
        "use-def-info"
    }

    fn compute(module: &Module, target: OpId, _analyses: &mut AnalysisManager) -> PassResult<Self> {
        Ok(Self::build(module, target))
    }
}
