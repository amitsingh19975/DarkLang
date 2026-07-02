//! Visual regression playground for the diagnostics renderer.

use std::sync::Arc;

use dark_lang_diagnostics::{
    basic::{Confidence, DiagnosticBuilderContext, Edit, Fix},
    config::RendererConfig,
    consumer::{ColorChoice, Consumer, StreamConsumer},
    converter::LocationConverter,
    emitter::Emitter,
    location::Location,
    span::Span,
};

struct Source<'a> {
    name: &'a str,
    text: &'a str,
}

impl LocationConverter for Source<'_> {
    type LocT = Span;

    fn convert(&self, span: Span, context: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        let mut offset = 0;
        for (index, line) in self.text.lines().enumerate() {
            let line_span = Span::from_size(offset, line.len());
            if line_span.intersects(&span)
                || (span.is_empty()
                    && line_span.start() <= span.start()
                    && span.start() <= line_span.end())
            {
                context.add_line(Location::plain(self.name, index + 1, offset, line, offset));
            }
            offset += line.len() + 1;
        }
        Some(span)
    }
}

fn span_of(source: &str, needle: &str) -> Span {
    let start = source.find(needle).expect("showcase needle must exist");
    Span::from_size(start, needle.len())
}

fn with_emitter<'a, R>(
    output: &Arc<dyn Consumer>,
    source: &'a Source<'a>,
    f: impl FnOnce(&Emitter<'a, Span>) -> R,
) -> R {
    let emitter = Emitter::new(output, source);
    f(&emitter)
}

fn main() {
    let output =
        StreamConsumer::stdout_with_config(ColorChoice::AlwaysAnsi, RendererConfig::default());

    println!("\n=== 1. parser error + insertion ===\n");
    let text = "func.def @add(%a: !i32 {\n^entry:\n    ctrl.ret %a : !i32;\n}";
    let source = Source {
        name: "src/main.dil",
        text,
    };
    let marker = span_of(text, "{");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(marker, "expected `)`, found `{`")
            .code("E044")
            .help("close the parameter list before the function body")
            .fixit(Fix::insert(
                marker.start_u32(),
                ")",
                Some("insert the missing delimiter"),
            ))
            .emit()
    })
    .unwrap();

    println!("\n=== 2. two related definitions ===\n");
    let text = "%result = arith.addi %a, %b : !i32;\n%result = arith.muli %a, %b : !i32;";
    let source = Source {
        name: "src/math.dil",
        text,
    };
    let first = span_of(text, "%result");
    let second_start = text.rfind("%result").unwrap();
    let second = Span::from_size(second_start, "%result".len());
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(second, "duplicate SSA definition `%result`")
            .code("E053")
            .begin_annotation()
            .note(Some(first), "first defined here")
            .end_annotation()
            .help("rename one of the definitions")
            .emit()
    })
    .unwrap();

    println!("\n=== 3. warning + replacement ===\n");
    let text = "%x = arith.constant 42 : !i32;";
    let source = Source {
        name: "src/legacy.dil",
        text,
    };
    let old = span_of(text, "arith.constant");
    with_emitter(&output, &source, |emitter| {
        emitter
            .warn(old, "deprecated operation `arith.constant`")
            .code("W012")
            .note("the old spelling will be removed in a future version")
            .fixit(
                Fix::replace(old, "arith.const", Some("use the canonical spelling"))
                    .with_confidence(Confidence::VeryHigh),
            )
            .emit()
    })
    .unwrap();

    println!("\n=== 4. overlapping labels ===\n");
    let text = "%r = arith.select %cond, %left, %right : !i32;";
    let source = Source {
        name: "src/select.dil",
        text,
    };
    let whole = span_of(text, "arith.select %cond, %left, %right");
    let cond = span_of(text, "%cond");
    let left = span_of(text, "%left");
    let right = span_of(text, "%right");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(whole, "operands have incompatible types")
            .code("E059")
            .begin_annotation()
            .note(Some(cond), "condition is `!bool`")
            .warn(Some(left), "left value is `!i32`")
            .error(Some(right), "right value is `!f32`")
            .end_annotation()
            .emit()
    })
    .unwrap();

    println!("\n=== 5. multiline source + long message ===\n");
    let text = "scf.if %condition {\n^then:\n    scf.yield %very_long_value_name : !i32;\n";
    let source = Source {
        name: "src/control.dil",
        text,
    };
    let region = span_of(text, "scf.if %condition {");
    with_emitter(&output, &source, |emitter| emitter
        .error(region, "unterminated conditional region whose closing delimiter was not found before the end of the input")
        .code("E047")
        .note("the region begins here and contains a block, so the missing delimiter may be several lines after this operation")
        .help("add `}` after the final block in the conditional region")
        .emit())
        .unwrap();

    println!("\n=== 6. Unicode source ===\n");
    let text = "%résultat = custom.op \"λ-value\" : !str;";
    let source = Source {
        name: "src/unicode.dil",
        text,
    };
    let value = span_of(text, "λ-value");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(value, "Unicode value is not accepted by this operation")
            .code("E900")
            .help("use an ASCII-only symbolic value")
            .emit()
    })
    .unwrap();

    println!("\n=== 7. multiple fix alternatives ===\n");
    let text = "%mask = 0q1010;";
    let source = Source {
        name: "src/numbers.dil",
        text,
    };
    let base = span_of(text, "q");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(base, "unknown numeric base specifier `q`")
            .code("E005")
            .fixit(
                Fix::replace(base, "b", Some("write the value in binary"))
                    .with_confidence(Confidence::VeryHigh),
            )
            .fixit(
                Fix::replace(
                    span_of(text, "0q1010"),
                    "10",
                    Some("write the value in decimal"),
                )
                .with_confidence(Confidence::Medium),
            )
            .emit()
    })
    .unwrap();

    println!("\n=== 8. grouped argument annotations ===\n");
    let text = "func.def @add(\n    %lhs: !i32,\n    %rhs: !i32,\n    %carry: !i1\n)";
    let source = Source {
        name: "src/functions.dil",
        text,
    };
    let function = span_of(text, "@add");
    let lhs = span_of(text, "%lhs");
    let rhs = span_of(text, "%rhs");
    let carry = span_of(text, "%carry");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(function, "`@add` expects 2 arguments, but 3 were declared")
            .code("E061")
            .begin_group()
            .note(lhs, "first argument")
            .note(rhs, "second argument")
            .error(carry, "unexpected third argument")
            .end_group()
            .emit()
    })
    .unwrap();

    println!("\n=== 9. multiline replacement diff ===\n");
    let text = "%value = old.op(\n    %lhs,\n    %rhs\n) : !i32;";
    let source = Source {
        name: "src/rewrite.dil",
        text,
    };
    let operation = span_of(text, "old.op");
    let replacement_end = text.find(") : !i32").unwrap() + 1;
    let replacement = Span::new(operation.start(), replacement_end);
    let line_2 = text.find("    %lhs,").unwrap();
    let line_3 = text.find("    %rhs").unwrap();
    let line_4 = text.find(") : !i32").unwrap();
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(operation, "deprecated multiline operation form")
            .code("E072")
            .with_line(Location::plain("", 2, line_2, "    %lhs,", line_2))
            .with_line(Location::plain("", 3, line_3, "    %rhs", line_3))
            .with_line(Location::plain("", 4, line_4, ") : !i32;", line_4))
            .fixit(
                Fix::replace(
                    replacement,
                    "new.op %lhs, %rhs",
                    Some("use the compact operation form"),
                )
                .with_confidence(Confidence::VeryHigh),
            )
            .emit()
    })
    .unwrap();

    println!("\n=== 10. atomic multi-file rename ===\n");
    let text = "func.def @old();";
    let source = Source {
        name: "src/definition.dil",
        text,
    };
    let definition = span_of(text, "@old");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(definition, "symbol `@old` has been renamed")
            .code("E081")
            .with_line(Location::plain(
                "src/callsite.dil",
                7,
                0,
                "%value = func.call @old();",
                0,
            ))
            .fixit(
                Fix::new(
                    Some("rename the definition and every use"),
                    Confidence::VeryHigh,
                )
                .with_edit_in(
                    "src/definition.dil",
                    Edit::Replace {
                        span: definition,
                        text: "@new".into(),
                        relative: false,
                    },
                )
                .with_edit_in(
                    "src/callsite.dil",
                    Edit::Replace {
                        span: Span::new(19, 23),
                        text: "@new".into(),
                        relative: false,
                    },
                ),
            )
            .emit()
    })
    .unwrap();
    output.flush().unwrap();
}
