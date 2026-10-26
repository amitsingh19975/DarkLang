//! `dark` CLI — drives the new event-based parser: lex → CST (IR lowering pending).
//!
//! The previous pipeline (old parser + passes) is preserved in `old_main.rs`
//! (an orphan reference file, not built).

use std::{path::Path, sync::Arc};

use clap::Parser;
use dark_lang_common::{
    lexer::source_manager::SourceManager,
    value_store::SharedValueStores,
};
use dark_lang_diagnostics::consumer::{ColorChoice, Consumer, StreamConsumer};
use dark_lang_dil::{
    instrument::Instrument,
    lexer::lex::lex_with,
    parser::{
        convert::convert_with,
        cst::{parallel::ParallelConfig, parse_cst_with},
        ir::{context::Context, dumper::Writer},
    },
};

/// The front end allocates many small nodes from several threads; mimalloc keeps that cheap.
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(name = "dark", about = "Dark IR compiler")]
struct Args {
    /// Path to a `.dil` source file.
    input: String,

    /// Print the CST.
    #[arg(long, default_value_t = false)]
    dump_cst: bool,

    /// Convert the CST to IR and print it.
    #[arg(long, default_value_t = false)]
    dump_ir: bool,

    /// Worker threads for parsing and conversion: 0 uses every core, 1 runs sequentially.
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Print per-phase timing and counters for lex → CST → IR.
    #[arg(long, default_value_t = false)]
    trace: bool,
}

fn main() {
    let args = Args::parse();

    let store = Arc::new(SharedValueStores::new());
    let consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);

    let source = Arc::new(
        SourceManager::from_file(Path::new(&args.input), consumer.clone())
            .unwrap_or_else(|| std::process::exit(1)),
    );

    let codes = dark_lang_diagnostics::code_registry();
    let cfg = ParallelConfig {
        threads: args.threads,
        // `--threads 1` means one: a pool of one is not worth building
        min_tokens: if args.threads == 1 { usize::MAX } else { ParallelConfig::default().min_tokens },
        min_bytes: if args.threads == 1 { usize::MAX } else { ParallelConfig::default().min_bytes },
        ..ParallelConfig::default()
    };
    let mut instr = Instrument::new(args.trace);

    // 1. Lex.
    let buf = instr.phase(
        "lex",
        || lex_with(store, source, consumer.clone(), codes.clone(), &cfg),
        |buf| vec![("tokens", buf.size() as u64)],
    );
    if buf.has_error() {
        std::process::exit(1);
    }

    // 2. Parse: tokens → flat events → CST. Recovery keeps the tree complete on errors, so
    //    the CST is always printable. Emitter locations ARE token indices
    //    (TokenDiagnosticConverter); a bump arena backs transient parse strings.
    let ctx = Arc::new(Context::new());
    let bump = dark_lang_adt::sync_bump::SyncBump::new();

    let out = instr.phase(
        "cst",
        || parse_cst_with(ctx.clone(), &buf, &consumer, codes.clone(), &bump, &cfg),
        |out| vec![("nodes", out.cst.nodes.len() as u64)],
    );

    // CST → IR lowering is not wired up in the new parser yet, so the CST is the output.
    if args.dump_cst {
        println!("{}", out.cst.display(&buf));
    }

    // 3. Convert: CST → IR (aliases expanded, types and attributes interned, SSA resolved).
    let mut has_error = out.has_error;
    if !has_error {
        let converted = instr.phase(
            "ir",
            || convert_with(&ctx, Arc::new(buf), &out.cst, out.registry, &consumer, codes.clone(), &cfg),
            |c| vec![("ops", c.module.ops.len() as u64)],
        );
        has_error = converted.has_error;
        if args.dump_ir && !has_error {
            let mut text = String::new();
            Writer::new(&mut text)
                .write_module(&ctx, &converted.module)
                .expect("writing to a String cannot fail");
            print!("{text}");
        }
    }

    instr.report();
    std::process::exit(has_error as i32);
}
