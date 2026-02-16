use std::sync::{Arc, Mutex};

use crate::{
    annotated_string::AnnotatedString,
    basic::{Diagnostic, DiagnosticBuilder, Level},
    consumer::Consumer,
    converter::LocationConverter,
};

#[derive(Clone)]
pub struct Emitter<'a, L> {
    pub(crate) converter: &'a dyn LocationConverter<LocT = L>,
    pub(crate) consumer: Arc<Mutex<dyn Consumer>>,
}

impl<'a, L> Emitter<'a, L> {
    pub fn new(
        consumer: &Arc<Mutex<dyn Consumer>>,
        converter: &'a dyn LocationConverter<LocT = L>,
    ) -> Self {
        Self {
            converter,
            consumer: consumer.clone(),
        }
    }
    pub fn fatal(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Fatal, message)
    }

    pub fn error(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Error, message)
    }

    pub fn warn(&'a self, loc: L, message: impl Into<AnnotatedString>) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Warning, message)
    }

    pub fn note(&'a self, loc: L, message: impl Into<AnnotatedString>) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Note, message)
    }
}
