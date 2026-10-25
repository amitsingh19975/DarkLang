use crate::parser::{ir::ids::OpId, pass::session::PassSession};

/// Stops pipeline execution after the pass has emitted its diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassFailure;

impl From<crate::parser::rewrite::RewriteFailure> for PassFailure {
    fn from(_: crate::parser::rewrite::RewriteFailure) -> Self {
        Self
    }
}

pub type PassResult<T = ()> = Result<T, PassFailure>;

/// One transformation or verification stage.
///
/// Target selection belongs to the containing pipeline. This keeps a pass
/// reusable at different nesting levels without embedding traversal policy in
/// the pass itself.
pub trait Pass: Send + 'static {
    fn name(&self) -> &'static str;

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult;
}
