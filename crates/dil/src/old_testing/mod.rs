//! OLD round-trip harness (old parser pipeline). Not compiled; kept for reference.
//! The live test harness for the new parser is `crate::testing`.

//! Test harness for the new parser: compile a DIL source string all the way to
//! an IR [`Module`] and render it back with the generic dumper.
//!
//! ```ignore
//! use dark_lang_dil::testing::round_trip;
//! round_trip("%r = arith.add %a, %b : !i32");
//! ```

use std::sync::Arc;

use dark_lang_common::{lexer::source_manager::SourceManager, value_store::SharedValueStores};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::{
    lexer::lex::lex,
    parser::{cst::parse_module, ir::context::Context, ir::module::Module},
};

/// The result of compiling one source string: the IR module, the context that
/// owns its interned types, and any rendered diagnostics.
pub struct Compiled {
    pub module: Module,
    pub ctx: Arc<Context>,
    pub diagnostics: String,
}

impl Compiled {
    /// The module rendered by the generic (dialect-overridable) dumper.
    pub fn dump(&self) -> String {
        self.module.dump(&self.ctx)
    }

    /// Whether compilation produced no diagnostics.
    pub fn is_clean(&self) -> bool {
        self.diagnostics.is_empty()
    }
}

/// Lex → parse → lower `src` to IR.
pub fn compile(src: &str) -> Compiled {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let store = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<test>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();

    let buf = lex(store, source, consumer.clone(), codes.clone());
    let ctx = Arc::new(Context::new());
    let bump = bumpalo::Bump::new();
    let mut instr = crate::instrument::Instrument::disabled();
    let (module, _had_error) = parse_module(ctx.clone(), buf, &consumer, codes, &bump, &mut instr);

    Compiled {
        module,
        ctx,
        diagnostics: capture.take(),
    }
}

/// Assert that `src` lowers cleanly and its dump is a fixed point of the
/// parse→lower→dump pipeline: dumping, re-parsing, and dumping again yields an
/// identical string. This is the round-trip property — the printed IR parses
/// back to the same IR.
pub fn round_trip(src: &str) {
    let first = compile(src);
    assert!(
        first.is_clean(),
        "source produced diagnostics:\n{}\n--- dump ---\n{}",
        first.diagnostics,
        first.dump(),
    );
    let printed = first.dump();

    let again = compile(&printed);
    assert!(
        again.is_clean(),
        "re-parsing the dumped IR produced diagnostics:\n{}\n--- dump ---\n{printed}",
        again.diagnostics,
    );

    assert_eq!(
        printed,
        again.dump(),
        "dump is not idempotent\n=== first ===\n{printed}\n=== second ===\n{}",
        again.dump(),
    );
}
