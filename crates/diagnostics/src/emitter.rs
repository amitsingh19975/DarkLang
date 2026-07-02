use std::sync::Arc;

use crate::{
    annotated_string::AnnotatedString,
    basic::{Diagnostic, DiagnosticBuilder, Level},
    code_registry::DiagnosticCodeRegistry,
    consumer::Consumer,
    converter::LocationConverter,
};

#[derive(Clone)]
pub struct Emitter<'a, L> {
    pub(crate) converter: &'a dyn LocationConverter<LocT = L>,
    pub(crate) consumer: Arc<dyn Consumer>,
    pub(crate) registry: Option<Arc<DiagnosticCodeRegistry>>,
}

impl<'a, L> Emitter<'a, L> {
    pub fn new(
        consumer: &Arc<dyn Consumer>,
        converter: &'a dyn LocationConverter<LocT = L>,
    ) -> Self {
        Self {
            converter,
            consumer: consumer.clone(),
            registry: None,
        }
    }

    /// Create an emitter that validates diagnostic codes against `registry`
    /// when [`DiagnosticBuilder::try_build`]/`emit` runs.
    pub fn with_registry(
        consumer: &Arc<dyn Consumer>,
        converter: &'a dyn LocationConverter<LocT = L>,
        registry: Arc<DiagnosticCodeRegistry>,
    ) -> Self {
        Self {
            converter,
            consumer: consumer.clone(),
            registry: Some(registry),
        }
    }

    pub(crate) fn registry(&self) -> Option<&DiagnosticCodeRegistry> {
        self.registry.as_deref()
    }

    pub fn fatal(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(self, loc, Level::Fatal, message)
    }

    pub fn error(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(self, loc, Level::Error, message)
    }

    pub fn warn(&'a self, loc: L, message: impl Into<AnnotatedString>) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(self, loc, Level::Warning, message)
    }

    pub fn note(&'a self, loc: L, message: impl Into<AnnotatedString>) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(self, loc, Level::Note, message)
    }
}
