#![no_main]

use std::sync::Arc;

use dark_lang_diagnostics::{
    basic::DiagnosticBuilderContext,
    consumer::{Consumer, StringConsumer},
    converter::LocationConverter,
    emitter::Emitter,
    location::Location,
    span::Span,
};
use libfuzzer_sys::fuzz_target;

struct Source<'a>(&'a str);

impl LocationConverter for Source<'_> {
    type LocT = Span;

    fn convert(&self, span: Span, context: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        context.add_line(Location::plain("fuzz.dl", 1, 0, self.0, 0));
        Some(span)
    }
}

fuzz_target!(|data: &[u8]| {
    let source = String::from_utf8_lossy(data);
    if source.is_empty() {
        return;
    }
    let end = source
        .char_indices()
        .nth(1)
        .map(|(index, _)| index)
        .unwrap_or(source.len());
    let output = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = output.clone();
    let converter = Source(&source);
    let emitter = Emitter::new(&consumer, &converter);
    let _ = emitter.error(Span::new(0, end), "fuzz diagnostic").emit();
    let _ = output.take();
});
