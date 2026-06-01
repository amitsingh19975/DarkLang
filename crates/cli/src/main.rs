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
        passes::{ResolveAliasPass, TypeInferencePass},
    },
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

    /// Print interned integers
    #[arg(long)]
    ints: bool,

    /// Print interned strings
    #[arg(long)]
    strings: bool,
}

fn main() {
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
        println!("{}", result.cst.display(&buf));
    } else {
        let mut module = result.module.unwrap();

        let pass_ctx = PassContext::new(context.clone(), consumer.clone());
        let mut pm = PassManager::new(pass_ctx);
        pm.add_pass(ResolveAliasPass);
        pm.add_pass(TypeInferencePass);
        let pass_result = pm.run(&mut module);

        if pass_result == PassResult::Failure {
            std::process::exit(1);
        }

        println!("{}", result.cst.display(&module.buf));
        let tmp = IrModuleDisplay {
            module: &module,
            ctx: &context,
            show_types: true,
        };
        println!("{}", tmp);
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
