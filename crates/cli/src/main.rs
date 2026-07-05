//! `dark` CLI — drives the new event-based parser: lex → CST → IR.
//!
//! The previous pipeline (old parser + passes) is preserved in `old_main.rs`
//! (an orphan reference file, not built).

use std::{
    path::Path,
    sync::{Arc, RwLock},
};

use clap::Parser;
use dark_lang_common::{lexer::source_manager::SourceManager, value_store::SharedValueStores};
use dark_lang_diagnostics::consumer::{ColorChoice, Consumer, StreamConsumer};
use dark_lang_dil::{
    lexer::lex::lex,
    parser::{
        cst::{parse_cst, parse_module},
        ir::context::Context,
    },
};

#[derive(Parser)]
#[command(name = "dark", about = "Dark IR compiler")]
struct Args {
    /// Path to a `.dil` source file.
    input: String,

    /// Print the CST instead of lowering to IR.
    #[arg(long, default_value_t = false)]
    dump_cst: bool,

    /// Print the IR module after lowering (`--dump-ir=false` to silence).
    #[arg(long, action = clap::ArgAction::Set, default_value_t = true)]
    dump_ir: bool,
}

fn main() {
    let args = Args::parse();

    let store = Arc::new(RwLock::new(SharedValueStores::new()));
    let consumer: Arc<dyn Consumer> = StreamConsumer::stderr(ColorChoice::Auto);

    let source = Arc::new(
        SourceManager::from_file(Path::new(&args.input), consumer.clone())
            .unwrap_or_else(|| std::process::exit(1)),
    );

    let codes = dark_lang_diagnostics::code_registry();

    // 1. Lex.
    let buf = lex(store, source, consumer.clone(), codes.clone());
    if buf.has_error() {
        std::process::exit(1);
    }

    // 2. Parse (new parser): tokens → flat events → CST, then lower CST → IR.
    //    The emitter's locations ARE token indices (TokenDiagnosticConverter); a
    //    bump arena backs transient parse strings (op names).
    let ctx = Arc::new(Context::new());
    let bump = bumpalo::Bump::new();

    // CST dump is a lower-level debug view — parse only that far and stop.
    if args.dump_cst {
        let (cst, had_error) = parse_cst(ctx, &buf, &consumer, codes.clone(), &bump);
        println!("{}", cst.display(&buf));
        std::process::exit(had_error as i32);
    }

    // 3. Lower to IR and dump it with the generic (dialect-overridable) dumper.
    let (module, had_error) = parse_module(ctx.clone(), buf, &consumer, codes.clone(), &bump);
    if args.dump_ir {
        println!("{}", module.display(&ctx));
    }

    if had_error {
        std::process::exit(1);
    }
}
