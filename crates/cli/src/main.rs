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
    lexer::lex::lex,
    parser::{cst::parse_cst, ir::context::Context},
};

#[derive(Parser)]
#[command(name = "dark", about = "Dark IR compiler")]
struct Args {
    /// Path to a `.dil` source file.
    input: String,

    /// Print the CST.
    #[arg(long, default_value_t = false)]
    dump_cst: bool,

    /// Print per-phase timing and counters for lex → CST.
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
    let mut instr = Instrument::new(args.trace);

    // 1. Lex.
    let buf = instr.phase(
        "lex",
        || lex(store, source, consumer.clone(), codes.clone()),
        |buf| vec![("tokens", buf.size() as u64)],
    );
    if buf.has_error() {
        std::process::exit(1);
    }

    // 2. Parse: tokens → flat events → CST. Recovery keeps the tree complete on errors, so
    //    the CST is always printable. Emitter locations ARE token indices
    //    (TokenDiagnosticConverter); a bump arena backs transient parse strings.
    let ctx = Arc::new(Context::new());
    let bump = bumpalo::Bump::new();

    let out = instr.phase(
        "cst",
        || parse_cst(ctx, &buf, &consumer, codes.clone(), &bump),
        |out| vec![("nodes", out.cst.nodes.len() as u64)],
    );

    // CST → IR lowering is not wired up in the new parser yet, so the CST is the output.
    if args.dump_cst {
        println!("{}", out.cst.display(&buf));
    }

    std::process::exit(out.has_error as i32);
}
