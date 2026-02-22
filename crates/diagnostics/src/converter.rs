use crate::{basic::DiagnosticBuilderContext, span::Span};

pub trait LocationConverter {
    type LocT;
    fn convert(
        &self,
        loc: Self::LocT,
        context: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span /*marker*/>;
}
