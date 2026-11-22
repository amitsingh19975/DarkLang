//! Document analysis pipeline: lex → lossless CST → IR conversion → fast verification passes.

use std::sync::{Arc, OnceLock};

use dark_lang_adt::sync_bump::SyncBump;
use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_dil::{
    lexer::lex::{TokenizedBuffer, lex},
    parser::{
        convert::convert,
        cst::{Cst, parse_cst},
        ir::{
            context::Context,
            dumper::{DumpOptions, Writer},
            ids::{AttrId, OpId, TypeId},
            module::Module,
        },
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{STANDARD, register_standard},
    },
};
use lsp_types::{Diagnostic as LspDiagnostic, Uri};

use crate::{
    diagnostics::{LspDiagnosticConsumer, QuickFix, convert_diagnostics},
    document::LineIndex,
    index::DocumentIndex,
};

/// Fast live-editing verification pipeline: checks structure, types, target ops, ownership, purity,
/// and dialect rules while skipping heavy optimization/e-graph/lowering passes.
pub const FAST_CHECKS: &str =
    "verify-structure, verify-types, verify-target-ops, verify-ownership, verify-purity, verify-dialects";

/// Variant of [`FAST_CHECKS`] used when the file contains `target.if` or `target = { ... }`
/// attributes so dead target arms are erased before `verify-dialects` checks target-specific ops.
pub const FAST_CHECKS_WITH_TARGET: &str =
    "verify-structure, verify-types, verify-target-ops, verify-ownership, verify-purity, target-eval, verify-dialects";

/// Configurable options controlling document analysis.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnalysisConfig {
    /// When true, runs the full `STANDARD` pipeline instead of `FAST_CHECKS`.
    pub full_checks: bool,
}

/// Complete immutable snapshot of an analyzed `.dil` document.
pub struct Analysis {
    pub uri: Uri,
    pub source: Arc<str>,
    pub line_index: LineIndex,
    pub ctx: Arc<Context>,
    pub buf: Arc<TokenizedBuffer>,
    pub cst: Cst,
    pub module: Module,
    pub diagnostics: Vec<LspDiagnostic>,
    pub quick_fixes: Vec<QuickFix>,
    pub index: DocumentIndex,
}

/// Process-wide shared compiler [`Context`] (50+ dialects initialized once).
pub fn shared_context() -> Arc<Context> {
    static CTX: OnceLock<Arc<Context>> = OnceLock::new();
    CTX.get_or_init(|| Arc::new(Context::new())).clone()
}

/// Process-wide cached standard [`PassRegistry`] (initialized once).
fn standard_registry() -> &'static PassRegistry {
    static REG: OnceLock<PassRegistry> = OnceLock::new();
    REG.get_or_init(|| {
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        reg
    })
}

impl Analysis {
    /// Analyzes `text` for `uri` using the shared process-wide compiler [`Context`].
    pub fn analyze(uri: Uri, text: &str, config: AnalysisConfig) -> Self {
        Self::analyze_with_context(uri, text, shared_context(), config)
    }

    /// Analyzes `text` for `uri` using caller-provided `ctx` (e.g. with custom dialects registered).
    pub fn analyze_with_context(
        uri: Uri,
        text: &str,
        ctx: Arc<Context>,
        config: AnalysisConfig,
    ) -> Self {
        let source: Arc<str> = Arc::from(text);
        let line_index = LineIndex::new(&source);

        let parse_collector = Arc::new(LspDiagnosticConsumer::new());
        let parse_consumer: Arc<dyn Consumer> = parse_collector.clone();
        let sem_collector = Arc::new(LspDiagnosticConsumer::new());
        let sem_consumer: Arc<dyn Consumer> = sem_collector.clone();
        let codes = dark_lang_diagnostics::code_registry();

        let store = ctx.value_store().clone();
        let src_mgr = Arc::new(SourceManager::from_string(uri.as_str(), text.to_owned()));

        let buf = lex(store, src_mgr, parse_consumer.clone(), codes.clone());
        let bump = SyncBump::new();
        let parsed = parse_cst(ctx.clone(), &buf, &parse_consumer, codes.clone(), &bump);
        let buf = Arc::new(buf);

        let has_parse_errors = parse_collector.has_errors();

        // Always convert so hover, completion, goto-def, and semantic tokens stay live even
        // while the user is mid-edit with a syntax error.
        let converted = convert(
            &ctx,
            buf.clone(),
            &parsed.cst,
            parsed.registry,
            &sem_consumer,
            codes.clone(),
        );
        let mut module = converted.module;
        // Export host runtime symbols (e.g. malloc/free) so references resolve cleanly in the editor.
        module.export_symbols(dark_lang_dil::vm::runtime_symbols());

        // Build the semantic index BEFORE any mutating pass runs.
        let index = DocumentIndex::build(&buf, &parsed.cst, &ctx, &module);

        // Skip downstream verification passes when syntax errors exist — running structural/type
        // verifiers over a partially recovered CST floods the buffer with cascading noise.
        if !has_parse_errors {
            let registry = standard_registry();
            let has_target_guards = !config.full_checks && source.contains("target");
            let spec = if config.full_checks {
                STANDARD
            } else if has_target_guards {
                FAST_CHECKS_WITH_TARGET
            } else {
                FAST_CHECKS
            };
            if let Ok(pipeline) = Pipeline::parse(spec, registry) {
                let mut pm = PassManager::new();
                pm.set_pipeline(pipeline).keep_going(true);
                if config.full_checks || has_target_guards {
                    let mut copy = module.clone();
                    let _ = pm.run(&ctx, &mut copy, &sem_consumer, &codes);
                } else {
                    let _ = pm.run(&ctx, &mut module, &sem_consumer, &codes);
                }
            }
        }

        let mut raw_diagnostics = parse_collector.take_all();
        if !has_parse_errors {
            raw_diagnostics.extend(sem_collector.take_all());
        }

        let (diagnostics, quick_fixes) =
            convert_diagnostics(&uri, &line_index, &source, raw_diagnostics);

        Self {
            uri,
            source,
            line_index,
            ctx,
            buf,
            cst: parsed.cst,
            module,
            diagnostics,
            quick_fixes,
            index,
        }
    }

    /// Runs a single named pass (e.g. `"explain-ownership"`, `"audit-ownership"`) on a fresh clone
    /// of this module and captures its formatted diagnostic/report output.
    pub fn run_report_pass(&self, pass_name: &str) -> Result<String, String> {
        let capture = dark_lang_diagnostics::consumer::StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let pipeline = Pipeline::parse(pass_name, standard_registry()).map_err(|e| e.to_string())?;
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline).keep_going(true);
        let mut copy = self.module.clone();
        let _ = pm.run(&self.ctx, &mut copy, &consumer, &codes);
        Ok(capture.take())
    }

    /// Formats the IR module canonically via DIL's dumper.
    pub fn dump_canonical(&self) -> String {
        let mut out = String::new();
        let _ = Writer::with_options(&mut out, DumpOptions::default())
            .write_module(&self.ctx, &self.module);
        out
    }

    /// Returns a read-only [`LspContext`] for calling dialect [`DialectLsp`] hooks.
    pub fn lsp_context(&self) -> dark_lang_dil::parser::ir::dialect::lsp::LspContext<'_> {
        dark_lang_dil::parser::ir::dialect::lsp::LspContext {
            ctx: &self.ctx,
            module: &self.module,
            cst: &self.cst,
            source: &self.source,
        }
    }
}

/// Formats an interned IR type to DIL syntax.
pub fn format_type(ctx: &Context, module: &Module, ty: TypeId) -> String {
    let mut out = String::new();
    let _ = Writer::new(&mut out).write_type(ctx, module, ty);
    out
}

/// Formats an interned IR attribute dictionary to DIL syntax.
pub fn format_attrs(ctx: &Context, module: &Module, attrs: AttrId) -> String {
    let mut out = String::new();
    let _ = Writer::new(&mut out).write_attrs(ctx, module, attrs);
    out
}

/// Formats a single IR op (truncated if multi-line) for hover previews.
pub fn format_op_header(ctx: &Context, module: &Module, op: OpId) -> String {
    let mut out = String::new();
    let _ = Writer::new(&mut out).write_op(ctx, module, op);
    let first = out.lines().next().unwrap_or(&out).trim();
    if out.contains('\n') {
        format!("{first} ...")
    } else {
        first.to_owned()
    }
}
