use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use super::{
    analysis::AnalysisManager,
    anchor::OpAnchor,
    context::PassContext,
    op_ref::{OpRef, OpRefMut},
    preservation::AnalysisPreservation,
    result::PassResult,
};

pub trait Pass: 'static {
    fn name(&self) -> &'static str;

    /// Return the anchor used by the default `matches()` impl.
    fn anchor(&self) -> OpAnchor;

    /// Determines which IR nodes this pass runs on.
    /// Override for custom matching logic beyond simple anchor types.
    fn matches(&self, op: OpRef<'_>) -> bool {
        self.anchor().matches(op)
    }

    fn run(
        &mut self,
        op: OpRefMut<'_>,
        am: &mut AnalysisManager,
        ctx: &mut PassContext,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult;

    /// Declare which analyses survive this pass (default: none — invalidate all).
    fn preserved_analyses(&self) -> AnalysisPreservation {
        AnalysisPreservation::none()
    }
}
