use std::sync::Arc;

use dark_lang_diagnostics::{
    basic::{DiagnosticBuilderContext, Fix},
    consumer::{Consumer, StringConsumer},
    converter::LocationConverter,
    emitter::Emitter,
    location::Location,
    span::Span,
};

struct Source<'a>(&'a str);

impl LocationConverter for Source<'_> {
    type LocT = Span;

    fn convert(&self, span: Span, context: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        context.add_line(Location::plain("t.dl", 1, 0, self.0, 0));
        Some(span)
    }
}

#[test]
fn replacement_snapshot() {
    let source = Source("%mask = 0q;");
    let output = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = output.clone();
    let emitter = Emitter::new(&consumer, &source);
    emitter
        .error(Span::from_size(9, 1), "unknown base")
        .fixit(Fix::replace(Span::from_size(9, 1), "b", Some("binary")))
        .emit()
        .unwrap();
    assert_eq!(output.take(), include_str!("snapshots/replacement.txt"));
}
