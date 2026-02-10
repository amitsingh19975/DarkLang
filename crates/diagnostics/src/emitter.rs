use std::sync::{Arc, Mutex};

use crate::{
    annotated_string::AnnotatedString,
    basic::{Diagnostic, DiagnosticBuilder, Level},
    consumer::Consumer,
    converter::LocationConverter,
};

pub struct Emitter<L> {
    pub(crate) converter: Box<dyn LocationConverter<LocT = L>>,
    pub(crate) consumer: Arc<Mutex<dyn Consumer>>,
}

impl<L> Emitter<L> {
    pub fn new(
        consumer: &Arc<Mutex<dyn Consumer>>,
        converter: Box<dyn LocationConverter<LocT = L>>,
    ) -> Self {
        Self {
            converter,
            consumer: consumer.clone(),
        }
    }
    pub fn fatal<'a>(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Fatal, message)
    }

    pub fn error<'a>(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Error, message)
    }

    pub fn warn<'a>(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Warning, message)
    }

    pub fn note<'a>(
        &'a self,
        loc: L,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        Diagnostic::builder(&self, loc, Level::Note, message)
    }
}
