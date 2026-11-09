use std::sync::Arc;

use crate::{
    basic::{Diagnostic, DiagnosticBuilder, Level},
    code_registry::DiagnosticCodeRegistry,
    consumer::Consumer,
    converter::LocationConverter,
    errors::IntoDiag,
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

    pub fn fatal(&'a self, loc: L, diag: impl IntoDiag) -> DiagnosticBuilder<'a, L> {
        self.build(loc, Level::Fatal, diag)
    }

    /// A program that ended in a panic (`panic: message`, with the source its parts are in).
    pub fn panic(&'a self, loc: L, diag: impl IntoDiag) -> DiagnosticBuilder<'a, L> {
        self.build(loc, Level::Panic, diag)
    }

    pub fn error(&'a self, loc: L, diag: impl IntoDiag) -> DiagnosticBuilder<'a, L> {
        self.build(loc, Level::Error, diag)
    }

    pub fn warn(&'a self, loc: L, diag: impl IntoDiag) -> DiagnosticBuilder<'a, L> {
        self.build(loc, Level::Warning, diag)
    }

    pub fn note(&'a self, loc: L, diag: impl IntoDiag) -> DiagnosticBuilder<'a, L> {
        self.build(loc, Level::Note, diag)
    }

    /// Open a builder at `level` from anything [`IntoDiag`] — a bare message or
    /// a catalogued [`Diag`] (message + code + help + notes pre-filled). Add
    /// site-specific labels/annotations/fixes, then `emit()`.
    fn build(&'a self, loc: L, level: Level, diag: impl IntoDiag) -> DiagnosticBuilder<'a, L> {
        let diag = diag.into_diag();
        let mut builder = Diagnostic::builder(self, loc, level, diag.message);
        if !diag.code.is_empty() {
            builder = builder.code(diag.code);
        }
        for note in diag.notes {
            builder = builder.note(note);
        }
        if let Some(help) = diag.help {
            builder = builder.help(help);
        }
        builder
    }
}
