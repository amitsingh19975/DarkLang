use std::{
    any::{Any, TypeId},
    sync::Arc,
};

use smallvec::SmallVec;

use crate::{
    instrument::InstrumentManager,
    parser::{
        analysis::manager::AnalysisManager,
        ir::{context::Context, ids::OpId, module::Module},
        pass::{ChangeSet, PassResult},
    },
};

pub trait Analysis: Any + Send + Sync + Sized {
    const INVALIDATED_BY: ChangeSet;

    fn name() -> &'static str;

    fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self>;
}

pub struct AnalysisCx<'a> {
    pub(crate) module: &'a Module,
    pub(crate) ctx: &'a Context,
    pub(crate) manager: &'a mut AnalysisManager,
    pub(crate) instrument: &'a InstrumentManager,
}

impl<'a> AnalysisCx<'a> {
    pub fn module(&self) -> &Module {
        self.module
    }

    pub fn ctx(&self) -> &Context {
        self.ctx
    }

    /// Another analysis, of the same op or another. A cycle between analyses panics with their
    /// names: it is a bug in the analyses, not in the user's IR.
    pub fn get<B: Analysis>(&mut self, op: OpId) -> PassResult<Arc<B>> {
        self.manager
            .get::<B>(self.module, self.ctx, self.instrument, op)
    }
}

/// A set of analysis types, for `Preserved::Only`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnalysisSet(SmallVec<[TypeId; 4]>);

impl AnalysisSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with<A: Analysis>(mut self) -> Self {
        let id = TypeId::of::<A>();
        if !self.0.contains(&id) {
            self.0.push(id);
        }
        self
    }

    pub fn contains(&self, id: TypeId) -> bool {
        self.0.contains(&id)
    }
}
