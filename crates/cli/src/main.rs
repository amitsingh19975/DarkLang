use clap::Parser;
use dark_lang_common::{
    lexer::{
        source_manager::SourceManager,
        token_buffer::{SourceBufferDiagnosticConverter, TokenizedBuffer},
    },
    value_store::SharedValueStores,
};
use dark_lang_diagnostics::{
    consumer::{ColorChoice, Consumer, StreamConsumer},
    converter::LocationConverter,
    span::Span,
};
use dark_lang_dil::{
    lexer::{lex::lex, tokens::IrTokenKind},
    parser::{
        self,
        ir::{context::Context, dumper::IrModuleDisplay},
        ops::register_all_dialects,
        pass::{context::PassContext, manager::PassManager, result::PassResult},
        passes::{
            AsmClobbersPass, FoldConstScfIfPass, PrimitiveConstFoldPass, ResolveAliasPass,
            SymbolResolutionPass, TargetEvalPass, TypeInferencePass, VerifyPass, VerifyReturnsPass,
            lower_to_vm,
        },
        rewrite::{DeadCodeEliminationPass, clone_comptime_functions},
    },
};
use dark_lang_tlayout::{
    Color,
    layout::Length,
    view::{ScrollState, lazy_vstack},
};
use std::{
    path::PathBuf,
    sync::{Arc, RwLock},
};

// ── Converter ─────────────────────────────────────────────────────────────────
//
// Wraps TokenizedBuffer and delegates to SourceBufferDiagnosticConverter,
// which already knows how to map byte offsets → line/col using line_infos.
// We add IR-aware syntax highlighting on top.

struct IrConverter<'a> {
    inner: SourceBufferDiagnosticConverter<'a, IrTokenKind>,
    buf: &'a TokenizedBuffer<IrTokenKind>,
}

impl<'a> IrConverter<'a> {
    fn new(buf: &'a TokenizedBuffer<IrTokenKind>) -> Self {
        Self {
            inner: SourceBufferDiagnosticConverter::new(buf),
            buf,
        }
    }
}

impl<'a> LocationConverter for IrConverter<'a> {
    // Location key = raw pointer + length, same as SourceBufferDiagnosticConverter.
    type LocT = (*const u8, usize);

    fn convert(
        &self,
        loc: Self::LocT,
        context: &mut dyn dark_lang_diagnostics::basic::DiagnosticBuilderContext,
    ) -> Option<Span> {
        // Delegate line-splitting and offset math to the existing converter.
        // It calls context.add_line for every source line covered by loc.
        // We intercept by wrapping context so we can re-tokenize each line
        // with IR-aware highlighting.
        self.inner.convert(loc, context)
        // For full IR syntax highlighting, replace the above with a custom
        // line-walk that calls tokenize_ir_line (see below) instead of
        // add_plain. For now the base converter gives correct positions;
        // highlighting can be layered in incrementally.
    }
}

impl<'a> IrConverter<'a> {
    /// Tokenize one IR source line with syntax highlighting.
    /// Called per-line if you want to override the base converter's plain output.
    fn tokenize_ir_line(
        &self,
        line: &str,
        line_start: usize,
        loc_builder: &mut dark_lang_diagnostics::location::LocationBuilder,
    ) {
        let mut pos = 0;
        let bytes = line.as_bytes();

        while pos < bytes.len() {
            let offset = line_start + pos;
            let b = bytes[pos];

            // Whitespace — skip, no token emitted
            if matches!(b, b' ' | b'\t') {
                pos += 1;
                continue;
            }

            // Line comment — rest of line is a comment
            if b == b'/' && bytes.get(pos + 1) == Some(&b'/') {
                loc_builder.add_comment(line[pos..].to_string(), offset);
                break;
            }

            // String literal
            if b == b'"' {
                let start = pos;
                pos += 1;
                while pos < bytes.len() {
                    if bytes[pos] == b'\\' {
                        pos += 2;
                        continue;
                    }
                    if bytes[pos] == b'"' {
                        pos += 1;
                        break;
                    }
                    pos += 1;
                }
                loc_builder.add_string(line[start..pos].to_string(), line_start + start);
                continue;
            }

            // Number literal
            if b.is_ascii_digit()
                || (b == b'-'
                    && bytes
                        .get(pos + 1)
                        .map(|x| x.is_ascii_digit())
                        .unwrap_or(false))
            {
                let start = pos;
                if b == b'-' {
                    pos += 1;
                }
                while pos < bytes.len()
                    && (bytes[pos].is_ascii_alphanumeric()
                        || bytes[pos] == b'.'
                        || bytes[pos] == b'_')
                {
                    pos += 1;
                }
                loc_builder.add_number(line[start..pos].to_string(), line_start + start);
                continue;
            }

            // Sigils + identifier → ident/op-name
            if b.is_ascii_alphabetic()
                || b == b'_'
                || matches!(b, b'%' | b'^' | b'@' | b'!' | b'#' | b'$')
                || b >= 0x80
            {
                let start = pos;
                // Consume the sigil byte(s)
                if matches!(b, b'%' | b'^' | b'@' | b'#' | b'$') {
                    pos += 1;
                }
                // Consume ident chars + dots (for op names like arith.add.i64)
                while pos < bytes.len() {
                    let c = bytes[pos];
                    if c.is_ascii_alphanumeric() || c == b'_' {
                        pos += 1;
                    } else if c == b'.'
                        && bytes
                            .get(pos + 1)
                            .map(|x| x.is_ascii_alphabetic() || *x == b'_')
                            .unwrap_or(false)
                    {
                        pos += 1; // consume dot as part of op name
                    } else {
                        break;
                    }
                }
                let text = &line[start..pos];

                // Classify for highlighting
                match text {
                    "true" | "false" => {
                        loc_builder.add_keyword(text.to_string(), line_start + start);
                    }
                    t if t.starts_with('%') => {
                        loc_builder.add_identifier(t.to_string(), line_start + start);
                    }
                    t if t.starts_with('@') => {
                        loc_builder.add_function(t.to_string(), line_start + start);
                    }
                    t if t.starts_with('^') => {
                        loc_builder.add_identifier(t.to_string(), line_start + start);
                    }
                    t if t.starts_with('#') || t.starts_with('!') => {
                        loc_builder.add_keyword(t.to_string(), line_start + start);
                    }
                    t if t.contains('.') => {
                        loc_builder.add_function(t.to_string(), line_start + start);
                    } // op name
                    t if matches!(
                        t,
                        "func.def"
                            | "struct.def"
                            | "global"
                            | "fn.generic"
                            | "affine.for"
                            | "ctrl.ret"
                            | "ctrl.br"
                            | "own.move"
                            | "mem.load"
                            | "mem.store"
                            | "arith.add"
                            | "omp.parallel"
                    ) =>
                    {
                        loc_builder.add_keyword(t.to_string(), line_start + start);
                    }
                    _ => {
                        loc_builder.add_identifier(text.to_string(), line_start + start);
                    }
                }
                continue;
            }

            // Punctuation — single char
            loc_builder.add_punctuation((b as char).to_string(), offset);
            pos += 1;
        }
    }
}

// ── CLI ───────────────────────────────────────────────────────────────────────

#[derive(Parser)]
#[command(name = "regir")]
#[command(about = "RegIR — lex an IR source file and print the token buffer")]
struct Args {
    /// IR source file to lex (.ri)
    input: PathBuf,

    /// Print token buffer table (default: true)
    #[arg(long, default_value_t = true)]
    tokens: bool,

    /// Print interned identifiers
    #[arg(long)]
    idents: bool,

    /// Lower `#const` functions to register bytecode and print the disassembly
    /// (also enabled per-function by a `#{ show_vm_bytecode }` attr).
    #[arg(long)]
    show_vm_bytecode: bool,

    /// Print interned integers
    #[arg(long)]
    ints: bool,

    /// Print interned strings
    #[arg(long)]
    strings: bool,
}

/// Build `UseDefInfo` over the module and print a per-value use report:
/// definition kind, use count, and a `[DEAD]` marker for trivially-dead ops.
/// Report which functions must run at comptime (need a `vm.func` clone) and any
/// E074-style blockers (a comptime-required fn that can't be evaluated).
fn print_comptime(
    module: &dark_lang_dil::parser::ir::module::IrModule,
    ctx: &dark_lang_dil::parser::ir::context::Context,
) {
    use dark_lang_dil::parser::rewrite::{find_comptime_blockers, mark_comptime_functions};
    use dark_lang_features::cpu::CpuArch;

    let marked = mark_comptime_functions(module, ctx);
    println!("== comptime functions ==");
    let mut names: Vec<&str> = marked
        .iter()
        .map(|&op| module.get_ident(module.op(op).sym_name))
        .collect();
    names.sort();
    for n in &names {
        println!("  @{n}");
    }
    if names.is_empty() {
        println!("  (none)");
    }

    let blockers = find_comptime_blockers(module, &marked, CpuArch::current());
    if !blockers.is_empty() {
        println!("== comptime blockers (host {}) ==", CpuArch::current());
        for b in &blockers {
            let fname = module.get_ident(module.op(b.func).sym_name);
            println!("  @{fname}: {}", b.blocker.reason());
        }
    }
}

/// For each `asm.block`, print the detected clobber set (regs the body writes —
/// what register allocation must keep free across the block).
fn print_asm_clobbers(
    module: &dark_lang_dil::parser::ir::module::IrModule,
    ctx: &dark_lang_dil::parser::ir::context::Context,
) {
    use dark_lang_dil::parser::ir::attr::{IrAttrKey, IrAttrValue};
    let blocks: Vec<_> = module
        .ops
        .iter()
        .filter(|(_, o)| module.get_string(o.op_name) == "asm.block")
        .map(|(id, _)| id)
        .collect();
    if blocks.is_empty() {
        return;
    }
    // Read the `clobbers` attr the AsmClobbersPass materialized (detected ∪ user).
    let key = module.intern_ident("clobbers");
    println!("== asm.block clobbers ==");
    for blk in blocks {
        let regs: Vec<String> = ctx
            .get_attr(module.op(blk).attrs)
            .and_then(|dict| {
                dict.iter().find_map(|(k, v)| match (k, v) {
                    (IrAttrKey::Ident(id, _), IrAttrValue::List(items, _)) if *id == key => {
                        Some(items)
                    }
                    _ => None,
                })
            })
            .map(|items| {
                items
                    .iter()
                    .filter_map(|i| match i {
                        IrAttrValue::Id(name, _) => Some(module.get_ident(*name).to_string()),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        println!("  clobbers = [{}]", regs.join(", "));
    }
}

fn print_use_def(module: &dark_lang_dil::parser::ir::module::IrModule) {
    use dark_lang_common::index::Index;
    use dark_lang_dil::parser::ir::value::ValueDef;
    use dark_lang_dil::parser::pass::use_def::UseDefInfo;

    let ud = UseDefInfo::build(module);
    println!("== use-def ==");
    for (vid, v) in module.values.iter() {
        if !v.name.is_valid() {
            continue;
        }
        let name = module.get_ident(v.name);
        let uses = ud.use_count(vid);
        let def = match v.def {
            ValueDef::OpResult { .. } => "op-result",
            ValueDef::BlockArg { .. } => "block-arg",
            ValueDef::FuncParam { .. } => "func-param",
            ValueDef::Undefined => "undefined",
        };
        let dead = matches!(
            v.def,
            ValueDef::OpResult { op, .. } if ud.is_trivially_dead(module, op)
        );
        println!(
            "  %{name:<6} {def:<10} uses={uses}{}",
            if dead { "  [DEAD]" } else { "" }
        );
    }
}

/// Render a horizontal bar of (fractional) width `w` cells with SUB-CELL precision: full blocks
/// plus one trailing 1/8-block for the fraction. Smooth even on the discrete cell grid.
fn bar(w: f32) -> String {
    const EIGHTHS: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
    let w = w.max(0.0);
    let full = w.floor() as usize;
    let frac = ((w - w.floor()) * 8.0).round() as usize;
    let mut s = "█".repeat(full);
    if frac >= 8 {
        s.push('█');
    } else if frac > 0 {
        s.push_str(EIGHTHS[frac]);
    }
    s
}

fn main() -> std::io::Result<()> {
    use dark_lang_tlayout::anim::{self, Easing};
    use dark_lang_tlayout::events::{Event, KeyCode, Mods};
    use dark_lang_tlayout::layout::{
        Border, BorderKind, BorderStyle, ScrollbarStyle, StackLayout, ThumbStyle,
    };
    use dark_lang_tlayout::live;
    use dark_lang_tlayout::reactive::create_signal;
    use dark_lang_tlayout::text_style::Align;
    use dark_lang_tlayout::view::{
        App, View, button, dyn_children, dyn_if, dyn_text, hstack, rx, stack, text,
    };

    // Live reactive TUI: a counter that drives a conditional message + a reactive list.
    // Tab to focus a button, Enter/click to change `count`; `q` / Ctrl-C quit.
    let count = create_signal(0i32);
    let scroll = ScrollState::new();
    let (top, mid, bot, down) = (
        scroll.clone(),
        scroll.clone(),
        scroll.clone(),
        scroll.clone(),
    );
    // Text-alignment showcase: the same wrapping sentence in a fixed-width bordered box, one
    // box per `Align`. Justify stretches inter-word gaps to fill the width (last line ragged).
    let demo = "the quick brown fox jumps over the lazy dog";
    let aligned = |label: &str, a: Align| -> View {
        stack(
            StackLayout::vertical(),
            vec![
                text(label.to_string()),
                text(demo)
                    .align(a)
                    .width(Length::Cells(20))
                    .border(Border::new(BorderStyle::Plain(BorderKind::Light), 1)),
            ],
        )
        // Fixed column width — else the label text auto-fills the row and pushes the next
        // column off-screen (block text fills available width by default).
        .width(Length::Cells(22))
    };
    let align_row = stack(
        StackLayout::horizontal().gap(2),
        vec![
            aligned("Start", Align::Start),
            aligned("Center", Align::Center),
            aligned("End", Align::End),
            aligned("Justify", Align::Justify),
        ],
    );

    // Animation: a colored bar whose FRACTIONAL width is animated. `w` is an f32 signal; the bar
    // renders sub-cell (1/8-block glyphs) so spring overshoot looks smooth, not 1-cell jittery.
    let w = create_signal(10f32);
    let (wg, ws, wsp) = (w, w, w);
    let anim_row = stack(
        StackLayout::vertical(),
        vec![
            text("animation — grow / shrink (tween) · spring (bounce)"),
            hstack(vec![
                button("grow", move |_| anim::animate(wg, 40.0, 400, Easing::EaseOut)),
                button("shrink", move |_| anim::animate(ws, 6.0, 400, Easing::EaseInOut)),
                button("spring", move |_| anim::spring_to(wsp, 40.0)),
            ]),
            // Sub-cell bar: full blocks + a fractional trailing block → smooth width.
            text(rx(move || bar(w.get()))).fg(Color::Ansi(4)),
        ],
    );

    let mut app = App::new(stack(
        StackLayout::vertical().gap(1),
        vec![
            anim_row,
            text("text alignment ↓"),
            align_row,
            text("lazy list — 1000 rows · wheel to scroll · q quit"),
            hstack(vec![
                button("top", move |_| top.scroll_to_item(0)),
                button("middle", move |_| mid.scroll_to_item(500)),
                button("bottom", move |_| bot.scroll_to_item(999)),
                button("+10", move |_| down.scroll_by(10)),
            ]),
            lazy_vstack(1000, 1, |i| text(format!("line {i} asdf asdfads")))
                .focusable() // Tab to focus the list, then arrows / PageUp-Down / Home-End scroll
                .scroll_state(scroll.clone())
            .height(Length::Cells(12))
            .width(Length::Cells(24))
            .border(dark_lang_tlayout::layout::Border::new(
                dark_lang_tlayout::layout::BorderStyle::Plain(
                    dark_lang_tlayout::layout::BorderKind::Light,
                ),
                1,
            ))
            .scroll_padding(1, 1),
        ],
    ));

    app.set_scrollbar_style(ScrollbarStyle {
        thumb: ThumbStyle::Smooth,
        ..Default::default()
    });

    // No auto-focus: nothing is focused on load (no ring), like a browser. Tab to focus
    // (ring appears), or just click the button.
    live::run(&app, |ev| {
        matches!(
            ev,
            Event::Key(k)
                if k.code == KeyCode::Char('q')
                    || (k.code == KeyCode::Char('c') && k.mods.contains(Mods::CTRL))
        )
    })
}

fn main2() {
    let args = Args::parse();

    let store_arc = Arc::new(RwLock::new(SharedValueStores::new()));
    let consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);

    let source = Arc::new(
        SourceManager::from_file(&args.input, consumer.clone())
            .unwrap_or_else(|| std::process::exit(1)),
    );

    let buf = lex(store_arc.clone(), source, consumer.clone());
    if buf.has_error() {
        return;
    }

    let context = Arc::new(Context::new());
    register_all_dialects(&context);

    let result = parser::parse(context.clone(), buf, consumer.clone());
    if let Some(buf) = result.buf {
        // println!("{}", result.cst.display(&buf));
    } else {
        let mut module = result.module.unwrap();

        let pass_ctx = PassContext::new(context.clone(), consumer.clone());
        let mut pm = PassManager::new(pass_ctx);
        pm.add_pass(ResolveAliasPass);
        // Type inference first: call-check (inside symbol resolution) + verify
        // need committed types.
        pm.add_pass(TypeInferencePass);
        pm.add_pass(SymbolResolutionPass);
        pm.add_pass(VerifyPass);
        // Check `ctrl.ret` value types against each function's return type (E057/
        // E058) — catches unannotated returns the operand/sig check misses.
        pm.add_pass(VerifyReturnsPass);
        // Materialize each asm.block's full clobber set (detected ∪ user) into its
        // `clobbers` attr — after verify (so bad regs/arity are already reported).
        pm.add_pass(AsmClobbersPass);
        // Conditional compilation: fold target/triplet predicates to constants,
        // then resolve the compile-time `scf.if`s they drive — before comptime
        // marking, so pruned branches never reach it.
        pm.add_pass(TargetEvalPass);
        // Combine the resulting constants (e.g. `has_feature(a) and has_feature(b)`)
        // before selecting branches.
        pm.add_pass(PrimitiveConstFoldPass);
        pm.add_pass(FoldConstScfIfPass);
        // Sweep values left unused by the folds above (and any other dead code).
        pm.add_pass(DeadCodeEliminationPass);
        let pass_result = pm.run(&mut module);

        if pass_result == PassResult::Failure {
            std::process::exit(1);
        }

        // Specialize comptime-required functions: a coexisting fn gets a
        // `#const func.def @<name>$comptime` clone (verbatim copy; vm-dialect body
        // lowering is a later pass). Original and clone coexist in the dump below.
        let clones = clone_comptime_functions(&mut module, &context);
        if !clones.is_empty() {
            eprintln!("== comptime func clones ==");
            for (orig, clone) in &clones {
                eprintln!(
                    "  @{} → @{}",
                    module.get_ident(module.op(*orig).sym_name),
                    module.get_ident(module.op(*clone).sym_name),
                );
            }
        }

        // Lower comptime (`#const`) function bodies to the `vm` dialect (in-place
        // op→vm.* swap where the owning dialect provides a mapping).
        let lowered = lower_to_vm(&mut module, &context);
        if lowered > 0 {
            eprintln!("== vm-lowered {lowered} op(s) in comptime bodies ==");
        }

        // Build register bytecode (VmFunction) for each concrete `#const` fn so
        // the dumper can show its disassembly (`--show-vm-bytecode` /
        // `#{ show_vm_bytecode }`). Skip generic fns (need monomorphization) and
        // any body not fully `vm.*`/`ctrl`-branch (the naive lowerer can't emit it).
        {
            use dark_lang_dil::parser::ir::block::OpDetail;
            use dark_lang_dil::parser::ir::func::FuncFlags;
            use dark_lang_dil::parser::op::OpFlags;
            use dark_lang_dil::parser::rewrite::callgraph::top_level_functions;
            use dark_lang_dil::vm::lower_and_attach;

            let mut targets = Vec::new();
            for (op, _) in top_level_functions(&module) {
                let Some(f) = module.op_func(op) else {
                    continue;
                };
                if !f.flags.contains(FuncFlags::CONST_EVAL)
                    || !f.type_params.is_empty()
                    || !f.body.is_valid()
                {
                    continue;
                }
                let body = f.body;
                let ok = module.region(body).blocks.iter().all(|&bid| {
                    module.block_ops(bid).all(|oid| {
                        let o = module.op(oid);
                        matches!(o.detail, OpDetail::Vm(_))
                            || (o.flags.contains(OpFlags::IS_TERMINATOR)
                                && matches!(
                                    module.get_string(o.op_name),
                                    "ctrl.br" | "ctrl.cond_br"
                                ))
                    })
                });
                if ok {
                    targets.push(op);
                }
            }
            for op in targets {
                lower_and_attach(&mut module, &context, op);
            }
        }

        // println!("{}", result.cst.display(&module.buf));
        let tmp = IrModuleDisplay {
            module: &module,
            ctx: &context,
            show_types: true,
            show_vm_bytecode: args.show_vm_bytecode,
        };
        println!("{}", tmp);

        let stats = pm.stats();
        if !stats.is_empty() {
            eprintln!("== pass timings ==");
            for (name, dur) in stats.report() {
                eprintln!("  {name:<22} {dur:>12?}");
            }
            eprintln!("  ({} pass runs)", stats.total_runs());
        }

        print_use_def(&module);
        print_comptime(&module, &context);
        print_asm_clobbers(&module, &context);
    }
    // dbg!(&cst);
    return;

    // IrConverter uses both source (for stable pointer) and buf (for line_infos).
    // let _converter = IrConverter::new(&buf);

    if args.tokens {
        println!("{}", buf);
    }

    if args.idents || args.ints || args.strings {
        let store = store_arc.read().expect("read lock");
        if args.idents {
            println!("\n── identifiers ──");
            store
                .identifiers_ref()
                .iter()
                .enumerate()
                .for_each(|(i, s)| println!("  [{i:>4}] {s}"));
        }
        if args.ints {
            println!("\n── integers ──");
            store
                .get_ints()
                .iter()
                .enumerate()
                .for_each(|(i, n)| println!("  [{i:>4}] {n:?}"));
        }
        if args.strings {
            println!("\n── string literals ──");
            store
                .string_literals_ref()
                .iter()
                .enumerate()
                .for_each(|(i, s)| println!("  [{i:>4}] {:?}", s));
        }
    }

    if buf.has_errors {
        eprintln!("\nlex failed with errors");
        std::process::exit(1);
    }
}
