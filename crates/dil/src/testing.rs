/// Test harness — compile DIL source strings into IR.
///
/// # Usage
/// ```rust
/// use dark_lang_dil::testing::{compile, compile_errors};
///
/// let (module, ctx) = compile("
///     %c0 = arith.const 0 : !i32;
/// ").expect("parse ok");
///
/// let errors = compile_errors("bad source %%%");
/// assert!(errors.contains("unexpected token"));
/// ```
use std::sync::{Arc, RwLock};

use dark_lang_common::{
    lexer::source_manager::SourceManager, value_store::SharedValueStores,
};
use dark_lang_diagnostics::consumer::StringConsumer;

use crate::{
    lexer::lex::lex,
    parser::{
        self,
        ir::{context::Context, dumper::IrModuleDisplay, module::IrModule},
        ops::register_all_dialects,
    },
};

// == Core result type

pub struct CompileResult {
    pub module: IrModule,
    pub ctx: Arc<Context>,
    pub diagnostics: String,
}

impl CompileResult {
    /// Dump IR to string (same as binary output).
    pub fn dump(&self) -> String {
        format!(
            "{}",
            IrModuleDisplay {
                module: &self.module,
                ctx: &self.ctx,
            }
        )
    }
}

// == Helpers

fn make_context() -> Arc<Context> {
    let ctx = Arc::new(Context::new());
    register_all_dialects(&ctx);
    ctx
}

/// Compile DIL source. Returns `Ok(CompileResult)` on success.
/// Diagnostics (warnings) may still be present even on `Ok`.
/// Returns `Err(diagnostics)` if parse or conversion fails.
pub fn compile(src: &str) -> Result<CompileResult, String> {
    let store = Arc::new(RwLock::new(SharedValueStores::new()));
    let consumer = StringConsumer::new();
    let ctx = make_context();

    let source = Arc::new(SourceManager::from_string("<test>", src.to_string()));
    let buf = lex(store, source, consumer.clone());

    let result = parser::parse(ctx.clone(), buf, consumer.clone());
    let diagnostics = consumer.take();

    match result.module {
        Some(module) => Ok(CompileResult { module, ctx, diagnostics }),
        None => Err(diagnostics),
    }
}

/// Compile DIL source and return collected diagnostics as plain text.
/// Never panics — use for testing invalid input.
pub fn compile_errors(src: &str) -> String {
    match compile(src) {
        Ok(r) => r.diagnostics,
        Err(diags) => diags,
    }
}

/// Compile and dump IR. Panics if parse fails — use for valid inputs only.
pub fn compile_dump(src: &str) -> String {
    compile(src)
        .unwrap_or_else(|e| panic!("compile failed:\n{e}"))
        .dump()
}

/// Round-trip: parse → dump → re-parse → dump again. Both dumps must match.
/// Returns the IR string on success, panics with a diff on mismatch.
pub fn round_trip(src: &str) -> String {
    let first = compile_dump(src);
    let second = compile_dump(&first);
    if first.trim() != second.trim() {
        panic!(
            "Round-trip mismatch!\n\
             == First dump ==\n{first}\n\
             == Second dump ==\n{second}"
        );
    }
    first
}
