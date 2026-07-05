//! Visual playground for the stacktrace renderer.
//!
//! Run: `COLORTERM=truecolor cargo run -p dark-lang-diagnostics --example stacktrace_showcase`

use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    config::{CharacterSet, RendererConfig},
    location::Location,
    span::Span,
    stacktrace::{
        Frame, FrameOrder, FrameVar, StackTrace, StackTraceOptions, Thread, ThreadInfo, write_dump,
        write_thread,
    },
};
use termcolor::{ColorChoice, StandardStream};

fn loc(file: &str, line: usize, col: usize) -> Location {
    // `caret` drives the reported column.
    Location::plain(file, line, 0, "", col)
}

fn var(name: &str, ty: &str, value: &str) -> FrameVar {
    FrameVar::typed(name, AnnotatedString::builder().code(ty).build(), value)
}

fn main() {
    let mut out = StandardStream::stdout(ColorChoice::Always);
    let cfg = RendererConfig::default();
    let opts = StackTraceOptions::default();

    println!("\n=== 1. single-thread panic (adaptive frames + inline values) ===\n");
    let trace = StackTrace::new("index out of bounds — len 3, index 7")
        .frame(
            Frame::new("slice_get")
                .at(loc("src/vec.dil", 88, 18))
                .snippet("%v = mem.load %buf[%idx] : !i32;")
                .call_span(Span::from_size(14, 10)) // %buf[%idx] region
                .note("index 7 ≥ len 3")
                .var(var("%buf", "![]i32", "[10, 20, 30]"))
                .var(var("%idx", "!usize", "7")),
        )
        .frame(
            Frame::new("lookup_entry")
                .at(loc("src/table.dil", 40, 9))
                .snippet("slice_get(%data, %key)"),
        )
        .frame(
            Frame::new("resolve")
                .at(loc("src/table.dil", 15, 3))
                .snippet("lookup_entry(%tbl, \"name\")"),
        )
        .frame(Frame::new("std::index_impl").hidden())
        .frame(Frame::new("std::ops::index").hidden().note("std"))
        .frame(
            Frame::new("main")
                .at(loc("src/main.dil", 9, 1))
                .snippet("resolve(%config)"),
        );
    let thread = Thread::new(ThreadInfo::named("main").id(1).state("panicked"), trace);
    write_thread(&mut out, &thread, &opts, &cfg).unwrap();

    println!("\n=== 2. cause chain ===\n");
    let cause = StackTrace::new("key \"name\" not found in fallback table").frame(
        Frame::new("fallback_lookup")
            .at(loc("src/table.dil", 71, 5))
            .snippet("ctrl.trap \"missing key\";")
            .call_span(Span::from_size(0, 24)),
    );
    let trace = StackTrace::new("failed to resolve configuration")
        .frame(
            Frame::new("resolve")
                .at(loc("src/table.dil", 15, 3))
                .snippet("lookup_entry(%tbl, \"name\")")
                .call_span(Span::from_size(0, 12))
                .note("propagated from here"),
        )
        .frame(
            Frame::new("main")
                .at(loc("src/main.dil", 9, 1))
                .snippet("resolve(%config)"),
        )
        .caused_by(cause);
    let thread = Thread::new(ThreadInfo::named("main").id(1).state("errored"), trace);
    write_thread(&mut out, &thread, &opts, &cfg).unwrap();

    println!("\n=== 3. rich frame with a value table (many/long values) ===\n");
    let trace = StackTrace::new("assertion failed: stride divides length").frame(
        Frame::new("reshape")
            .at(loc("src/tensor.dil", 51, 7))
            .snippet("%out = tensor.reshape %in, %shape : !tensor;")
            .call_span(Span::from_size(7, 14))
            .note("120 not divisible by 7")
            .var(var("%in", "!tensor<f32>", "[[…], […], …]  (120 elems)"))
            .var(var("%shape", "![]usize", "[7, 0]"))
            .var(var("%stride", "!usize", "7"))
            .var(var("%base", "!ptr", "0x7ffe_c40a_1180")),
    );
    let thread = Thread::new(ThreadInfo::named("worker-3").id(9).state("panicked"), trace);
    write_thread(&mut out, &thread, &opts, &cfg).unwrap();

    println!("\n=== 4. multi-thread deadlock dump (crashed first) ===\n");
    let t_main = Thread::new(
        ThreadInfo::named("main")
            .id(1)
            .state("blocked on mutex M1")
            .crashed(),
        StackTrace::new("deadlock").frame(
            Frame::new("lock")
                .at(loc("src/sync.dil", 20, 3))
                .snippet("mutex.acquire(%m1)")
                .call_span(Span::from_size(0, 18))
                .note("waits for M1, held by worker-2"),
        ),
    );
    let t_worker = Thread::new(
        ThreadInfo::named("worker-2")
            .id(7)
            .state("blocked on mutex M2")
            .crashed(),
        StackTrace::new("deadlock").frame(
            Frame::new("lock")
                .at(loc("src/sync.dil", 20, 3))
                .snippet("mutex.acquire(%m2)")
                .call_span(Span::from_size(0, 18))
                .note("waits for M2, held by main"),
        ),
    );
    let t_gc = Thread::new(
        ThreadInfo::named("gc").id(3).state("running"),
        StackTrace::new("").frame(
            Frame::new("collect")
                .at(loc("src/gc.dil", 80, 1))
                .snippet("gc.mark_sweep()"),
        ),
    );
    write_dump(&mut out, &[t_gc, t_main, t_worker], &opts, &cfg).unwrap();

    println!("\n=== 5. ASCII fallback (character_set = Ascii) ===\n");
    let ascii_cfg = RendererConfig {
        character_set: CharacterSet::Ascii,
        ..RendererConfig::default()
    };
    let trace = StackTrace::new("index out of bounds")
        .frame(
            Frame::new("slice_get")
                .at(loc("src/vec.dil", 88, 18))
                .snippet("%v = mem.load %buf[%idx] : !i32;")
                .call_span(Span::from_size(14, 10))
                .note("index 7 >= len 3")
                .var(FrameVar::new("%idx", "7")),
        )
        .frame(Frame::new("std::index").hidden().note("std"))
        .frame(Frame::new("std::slice").hidden())
        .frame(Frame::new("main").at(loc("src/main.dil", 9, 1)));
    let thread = Thread::new(ThreadInfo::named("main").id(1).state("panicked"), trace);
    write_thread(&mut out, &thread, &opts, &ascii_cfg).unwrap();

    println!("\n=== 6. long value gets truncated ===\n");
    let trace = StackTrace::new("hash mismatch").frame(
        Frame::new("verify")
            .at(loc("src/crypto.dil", 30, 5))
            .snippet("assert.eq %digest, %expected;")
            .var(FrameVar::typed(
                "%digest",
                AnnotatedString::builder().code("!bytes").build(),
                "3f9a1c07b2e4d8560af13c9928be74105 da22ff0198cabd7e6613a45f0c9d281b7 (64 bytes)",
            ))
            .var(FrameVar::new("%expected", "0000…dead")),
    );
    let thread = Thread::new(ThreadInfo::named("main").id(1).state("panicked"), trace);
    write_thread(&mut out, &thread, &opts, &cfg).unwrap();

    println!("\n=== 7. outermost-first order ===\n");
    let outermost = StackTraceOptions {
        order: FrameOrder::OutermostFirst,
        ..StackTraceOptions::default()
    };
    let trace = StackTrace::new("division by zero")
        .frame(
            Frame::new("divide")
                .at(loc("src/math.dil", 12, 5))
                .snippet("%r = arith.div %a, %b : !i32;")
                .call_span(Span::from_size(5, 14))
                .note("%b = 0")
                .expanded(),
        )
        .frame(Frame::new("compute_ratio").at(loc("src/math.dil", 20, 9)))
        .frame(Frame::new("main").at(loc("src/main.dil", 4, 1)));
    let thread = Thread::new(ThreadInfo::named("main").id(1).state("panicked"), trace);
    write_thread(&mut out, &thread, &outermost, &cfg).unwrap();

    println!("\n=== 8. long snippet windows around the call site ===\n");
    let snippet = "%out = target.dispatch(%ctx, %arg0, %arg1, deprecated_slow_operation, %arg2, %arg3, %arg4) : !i32;";
    let call_at = snippet.find("deprecated_slow_operation").unwrap();
    let trace = StackTrace::new("operation has been superseded").frame(
        Frame::new("dispatch")
            .at(loc("src/vm.dil", 214, 44))
            .snippet(snippet)
            .call_span(Span::from_size(call_at, "deprecated_slow_operation".len()))
            .note("removed in v2"),
    );
    let thread = Thread::new(ThreadInfo::named("main").id(1).state("panicked"), trace);
    write_thread(&mut out, &thread, &opts, &cfg).unwrap();
}
