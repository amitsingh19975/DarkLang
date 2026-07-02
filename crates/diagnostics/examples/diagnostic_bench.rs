use std::{sync::Arc, time::Instant};

use dark_lang_diagnostics::{
    basic::DiagnosticBuilderContext,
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
        context.add_line(Location::plain("bench.dl", 1, 0, self.0, 0));
        Some(span)
    }
}

fn main() {
    const ITERATIONS: usize = 10_000;
    let source = Source("%value = operation.with_a_long_name %lhs, %rhs : !i32;");
    let output = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = output.clone();
    let emitter = Emitter::new(&consumer, &source);
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        emitter
            .error(Span::from_size(9, 26), "invalid operation")
            .emit()
            .unwrap();
        output.take();
    }
    let elapsed = start.elapsed();
    println!(
        "rendered {ITERATIONS} diagnostics in {elapsed:?} ({:?}/diagnostic)",
        elapsed / ITERATIONS as u32
    );
}
