//! Visual regression playground for the diagnostics renderer.

use std::sync::Arc;

use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::{Confidence, DiagnosticBuilderContext, Edit, Fix},
    config::{Layout, RendererConfig},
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
            .fix(Fix::insert(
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
            .sequence(|steps| {
                steps
                    .step(first, "first defined here")
                    .step(second, "redefined here")
            })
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
            .fix(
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
            .annotations(|labels| {
                labels
                    .note_at_loc(cond, "condition is `!bool`")
                    .warning_at_loc(left, "left value is `!i32`")
                    .error_at_loc(right, "right value is `!f32`")
            })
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
            .fix(
                Fix::replace(base, "b", Some("write the value in binary"))
                    .with_confidence(Confidence::VeryHigh),
            )
            .fix(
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
            .group(|group| {
                group
                    .note_at_loc(lhs, "first argument")
                    .note_at_loc(rhs, "second argument")
                    .error_at_loc(carry, "unexpected third argument")
            })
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
            .fix(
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
            .fix(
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

    println!("\n=== 11. semantic annotated message ===\n");
    let text = "%sum = arith.addf %a, %b : !i32;";
    let source = Source {
        name: "src/types.dil",
        text,
    };
    let operation = span_of(text, "arith.addf");
    let result_ty = span_of(text, "!i32");
    // The message carries *semantic* roles (Expected / Found / Code / Identifier)
    // instead of baked-in colors; the renderer's Theme resolves them to styles,
    // while structured output keeps the meaning intact.
    let message = AnnotatedString::builder()
        .identifier("arith.addf")
        .text(" produces ")
        .expected("!f32")
        .text(", but the result is annotated ")
        .found("!i32")
        .build();
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(operation, message)
            .code("E062")
            .annotations(|labels| {
                labels.note_at_loc(
                    result_ty,
                    AnnotatedString::builder()
                        .text("change this to ")
                        .code("!f32")
                        .build(),
                )
            })
            .help(
                AnnotatedString::builder()
                    .text("floating-point ops like ")
                    .code("arith.addf")
                    .text(" yield floating-point results")
                    .build(),
            )
            .emit()
    })
    .unwrap();

    // ── Adaptive layout ─────────────────────────────────────────────────────────
    //
    // When several message-bearing labels land on one line, inline connectors
    // would cross. Adaptive detects this and switches to the numbered *figure*:
    // badges over the code + an aligned legend, no crossing leader lines.

    println!("\n=== 12. adaptive picks the figure for dense labels ===\n");
    let text = "%r = op.mix %a, %b, %c, %d : !i32;";
    let source = Source {
        name: "src/mix.dil",
        text,
    };
    let whole = span_of(text, "op.mix %a, %b, %c, %d");
    let a = span_of(text, "%a");
    let b = span_of(text, "%b");
    let c = span_of(text, "%c");
    let dd = span_of(text, "%d");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(whole, "operand types disagree")
            .code("E101")
            .annotations(|labels| {
                labels
                    .note_at(a, "first is `!i32`")
                    .note_at(b, "second is `!i32`")
                    .warning_at(c, "third is `!f32`")
                    .error_at(dd, "fourth is `!str`")
            })
            .emit()
    })
    .unwrap();

    println!("\n=== 13. the same diagnostic pinned to Classic (for contrast) ===\n");
    let classic: Arc<dyn Consumer> = StreamConsumer::stdout_with_config(
        ColorChoice::AlwaysAnsi,
        RendererConfig {
            layout: Layout::Classic,
            ..RendererConfig::default()
        },
    );
    with_emitter(&classic, &source, |emitter| {
        emitter
            .error(whole, "operand types disagree")
            .code("E101")
            .annotations(|labels| {
                labels
                    .note_at(a, "first is `!i32`")
                    .note_at(b, "second is `!i32`")
                    .warning_at(c, "third is `!f32`")
                    .error_at(dd, "fourth is `!str`")
            })
            .emit()
    })
    .unwrap();
    classic.flush().unwrap();

    println!("\n=== 18. adjacent 1-char badges use a right-ladder ===\n");
    let text = "%m = 0b1101;";
    let source = Source {
        name: "src/bits.dil",
        text,
    };
    let bits = span_of(text, "1101").start();
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(span_of(text, "0b1101"), "reserved bit pattern")
            .code("E220")
            .annotations(|labels| {
                labels
                    .note_at(Span::from_size(bits, 1), "sign bit")
                    .warning_at(Span::from_size(bits + 1, 1), "reserved")
                    .error_at(Span::from_size(bits + 2, 1), "must be 0")
            })
            .emit()
    })
    .unwrap();

    println!("\n=== 14. wide diff windows around the edit ===\n");
    let text =
        "%out = target.dispatch(%ctx, %arg0, %arg1, deprecated_slow_operation_name, %arg2, %arg3);";
    let source = Source {
        name: "src/dispatch.dil",
        text,
    };
    let old_op = span_of(text, "deprecated_slow_operation_name");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(old_op, "operation has been superseded")
            .code("E140")
            .fix(
                Fix::replace(old_op, "fast_operation", Some("use the fast operation"))
                    .with_confidence(Confidence::VeryHigh),
            )
            .emit()
    })
    .unwrap();

    println!("\n=== 15. multi-line primary span (gutter bracket) ===\n");
    let text = "%r = graph.region {\n    %a = op.load;\n    %b = op.heavy;\n    %c = op.store;\n};";
    let source = Source {
        name: "src/region.dil",
        text,
    };
    let region = Span::new(
        span_of(text, "graph.region").start(),
        span_of(text, "};").end(),
    );
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(region, "region exceeds the inlining size limit")
            .code("E410")
            .annotations(|labels| {
                labels.note_at(span_of(text, "op.heavy"), "this op dominates the cost")
            })
            .help("mark the region `#[noinline]` or split it")
            .emit()
    })
    .unwrap();

    println!("\n=== 16. expected / found role glyphs ===\n");
    let text = "%y = cast.bit %x : !f64 -> !i32;";
    let source = Source {
        name: "src/cast.dil",
        text,
    };
    let cast = span_of(text, "cast.bit");
    let f64_ty = span_of(text, "!f64");
    let i32_ty = span_of(text, "!i32");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(cast, "invalid bitcast between differently-sized types")
            .code("E301")
            .annotations(|labels| {
                labels
                    .expected_at(f64_ty, "source type `!f64` (64 bits)")
                    .found_at(i32_ty, "target type `!i32` (32 bits)")
            })
            .emit()
    })
    .unwrap();

    println!("\n=== 17. timeline: use-after-move ===\n");
    let text = "%buf = mem.alloc : !ptr;\nown.move %buf, %dst;\nmem.store %buf, 0;";
    let source = Source {
        name: "src/lifetime.dil",
        text,
    };
    let def = span_of(text, "mem.alloc");
    let moved = span_of(text, "own.move");
    let used = span_of(text, "mem.store");
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(used, "use of `%buf` after it was moved")
            .code("E211")
            .sequence(|steps| {
                steps
                    .step(def, "`%buf` allocated here")
                    .step(moved, "moved into `%dst` here")
                    .step(used, "used here after the move")
            })
            .help("clone `%buf` before the move, or reorder the operations")
            .emit()
    })
    .unwrap();

    println!("\n=== 19. fix that inserts a line ===\n");
    let text = "func.def @f {\n    ctrl.ret;\n}";
    let source = Source {
        name: "src/insert.dil",
        text,
    };
    let ret = span_of(text, "    ctrl.ret;").start();
    with_emitter(&output, &source, |emitter| {
        emitter
            .error(span_of(text, "ctrl.ret"), "missing epilogue before return")
            .code("E230")
            .fix(
                Fix::insert(
                    ret as u32,
                    "    vm.teardown;\n",
                    Some("insert the teardown"),
                )
                .with_confidence(Confidence::VeryHigh),
            )
            .emit()
    })
    .unwrap();

    println!("\n=== 20. fix that removes a line ===\n");
    let text = "%a = op.a;\n%dead = op.unused;\n%b = op.b;";
    let source = Source {
        name: "src/remove.dil",
        text,
    };
    let dead_start = span_of(text, "%dead").start();
    let dead_end = span_of(text, "%b").start();
    with_emitter(&output, &source, |emitter| {
        emitter
            .warn(span_of(text, "%dead = op.unused"), "value is never used")
            .code("W031")
            .fix(
                Fix::delete(
                    Span::new(dead_start, dead_end),
                    Some("remove the dead binding"),
                )
                .with_confidence(Confidence::VeryHigh),
            )
            .emit()
    })
    .unwrap();

    println!("\n=== 21. fix that replaces one line with several ===\n");
    let text = "%r = math.pow %x, 3 : !f64;";
    let source = Source {
        name: "src/expand.dil",
        text,
    };
    let pow = span_of(text, "%r = math.pow %x, 3 : !f64;");
    with_emitter(&output, &source, |emitter| {
        emitter
            .warn(
                span_of(text, "math.pow"),
                "integer power is expanded to multiplies",
            )
            .code("W040")
            .fix(
                Fix::replace(
                    pow,
                    "%t = arith.mul %x, %x : !f64;\n%r = arith.mul %t, %x : !f64;",
                    Some("expand into repeated multiplies"),
                )
                .with_confidence(Confidence::Medium),
            )
            .emit()
    })
    .unwrap();

    println!("\n=== 22. fix that removes multiple lines ===\n");
    let text = "%a = op.a;\n%t1 = op.tmp;\n%t2 = op.tmp2;\n%b = op.b;";
    let source = Source {
        name: "src/removeblock.dil",
        text,
    };
    let block_start = span_of(text, "%t1").start();
    let block_end = span_of(text, "%b").start();
    with_emitter(&output, &source, |emitter| {
        emitter
            .warn(
                Span::new(block_start, span_of(text, "%t2 = op.tmp2;").end()),
                "temporaries are never read",
            )
            .code("W032")
            .fix(
                Fix::delete(
                    Span::new(block_start, block_end),
                    Some("drop the dead temporaries"),
                )
                .with_confidence(Confidence::VeryHigh),
            )
            .emit()
    })
    .unwrap();

    output.flush().unwrap();
}
