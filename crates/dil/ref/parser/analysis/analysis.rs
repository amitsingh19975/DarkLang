//! The `Analysis` trait.

use std::any::{Any, TypeId};

use smallvec::SmallVec;

use crate::{
    instrument::InstrumentManager,
    parser::{
        analysis::manager::AnalysisManager,
        ir::{context::Context, ids::OpId, module::Module},
        pass::{ChangeSet, PassResult},
    },
};

/// A fact about the IR below one op.
///
/// `compute` is pure in the module (`&Module`): an analysis never edits. It may ask for other
/// analyses through the [`AnalysisCx`]; a cycle between analyses is a bug in the analyses and
/// panics with their names instead of failing a pass.
pub trait Analysis: Any + Send + Sync + Sized {
    /// Edits that make a cached result wrong. `ChangeSet::empty()` means never.
    const INVALIDATED_BY: ChangeSet;

    fn name() -> &'static str;

    /// Computes the analysis for the subtree of `op`.
    fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self>;
}

/// What `compute` can see: the module, the context, and the other analyses.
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

    /// Another analysis, of the same op or another.
    pub fn get<B: Analysis>(&mut self, _op: OpId) -> PassResult<std::sync::Arc<B>> {
        todo!("manager.get::<B>(module, ctx, instrument, op)")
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
