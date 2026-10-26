//! Reporting from a pass: at the op's source span when it has one, otherwise at a snippet of the
//! generated IR (a built or rewritten op has no tokens).

use std::sync::Arc;

use dark_lang_diagnostics::{code_registry::DiagnosticCodeRegistry, consumer::Consumer};

use crate::parser::ir::{context::Context, ids::OpId, module::Module};

/// A buffer of diagnostics for one target. A read-only pass running in parallel writes into its
/// own buffer; the manager flushes the buffers to the consumer in target order.
pub struct PassDiagnostics<'a> {
    pub(crate) module: &'a Module,
    pub(crate) ctx: &'a Context,
    pub(crate) codes: &'a Arc<DiagnosticCodeRegistry>,
    pub(crate) sink: Sink<'a>,
}

pub(crate) enum Sink<'a> {
    /// Straight to the consumer (sequential passes).
    Consumer(&'a Arc<dyn Consumer>),
    /// Held until the manager merges (parallel passes).
    Buffer(&'a std::sync::Mutex<Vec<dark_lang_diagnostics::basic::Diagnostic>>),
}

impl PassDiagnostics<'_> {
    /// Reports an error anchored at `op`. `build` is given a diagnostic builder already
    /// positioned at the op's span (or snippet).
    pub fn error_at(&self, _op: OpId, _code: &str, _message: String) {
        todo!("look the span up through Op.name_span / the token buffer; fall back to render_op_snippet")
    }

    pub fn warning_at(&self, _op: OpId, _code: &str, _message: String) {
        todo!()
    }

    /// How many errors were reported through this handle.
    pub fn error_count(&self) -> usize {
        todo!()
    }
}
