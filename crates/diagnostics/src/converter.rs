use crate::{basic::DiagnosticBuilder, location::Location, span::Span};

pub trait LocationConverter {
    type LocT;

    fn convert(
        &self,
        loc: Self::LocT,
        builder: &mut DiagnosticBuilder<Self::LocT>,
    ) -> Option<Span /*marker*/>;
}
