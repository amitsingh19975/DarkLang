//! Documentation model and lazy extraction (`crates/dil/src/doc/frontend-docs.md`).
//!
//! Comments stay side-channel in `TokenizedBuffer.comments` during normal compilation; this module
//! extracts normalized Markdown, `LineMap` source mappings, per-parameter and return docs, and doc
//! diagnostics only on demand (LSP, `dark doc`, `dark test --doc`, `dark check --doc`).

use std::sync::Arc;

use dark_lang_adt::map::ConcurrentMap;
use dark_lang_common::lexer::token_buffer::SourceBufferDiagnosticConverter;
use dark_lang_diagnostics::basic::Fix;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    BrokenDocLink, DetachedDocComment, DuplicateReturnDoc, InvalidDocAttr, MisplacedInnerDoc,
    MissingSafetyDoc,
};
use dark_lang_diagnostics::span::Span;

use crate::ids::{EntityId, FileId};
use crate::syntax::Tokens;

mod book;
mod ir;
pub mod extract;
pub mod facts;
pub mod links;
pub mod markdown;
pub mod model;
pub mod render;
pub mod test;

pub use extract::{check_file_docs, extract_file_doc, extract_fn_doc, extract_node_doc};
pub use facts::{CompilerFacts, check_safety_docs, extract_facts};
pub use links::{ResolvedLink, check_file_links, resolve_link};
pub use markdown::{parse_fence_info, scan_markdown};
pub use model::{
    CalloutKind, DocBlock, DocCallout, DocCodeBlock, DocDiagnostic, DocLink, FenceModifier, FnDoc,
    LineMap, LineMapEntry,
};
pub use render::{
    DocFormat, ItemDocData, MemberEntry, ModuleDocData, collect_docs, render_html, render_json,
    render_markdown, write_docs,
};
pub use test::{
    Doctest, DoctestOptions, DoctestResult, DoctestStatus, DoctestSummary, collect_file_doctests,
    rewrite_inline_assertions, run_doctests, synthesize_doctest_source,
};

/// Lazy per-session cache for extracted documentation (empty and unallocated on normal compiles).
#[derive(Default)]
pub struct DocCache {
    pub files: ConcurrentMap<FileId, Option<Arc<DocBlock>>>,
    pub entities: ConcurrentMap<EntityId, Option<Arc<DocBlock>>>,
    pub fns: ConcurrentMap<EntityId, Option<Arc<FnDoc>>>,
}

/// Emits [`DocDiagnostic`]s for a file through `consumer` at their exact source byte spans.
pub fn report_diagnostics(
    tokens: &Tokens,
    diagnostics: &[DocDiagnostic],
    consumer: &Arc<dyn Consumer>,
    codes: &Arc<DiagnosticCodeRegistry>,
) {
    if diagnostics.is_empty() {
        return;
    }
    let bytes = tokens.source.as_bytes();
    let converter = SourceBufferDiagnosticConverter::new(tokens);
    let emitter = Emitter::with_registry(consumer, &converter, codes.clone());

    let loc_of = |span: Span| -> (*const u8, usize) {
        let start = span.start().min(bytes.len());
        let len = span.size().min(bytes.len().saturating_sub(start)).max(1.min(bytes.len().saturating_sub(start)));
        (unsafe { bytes.as_ptr().add(start) }, len)
    };

    for diag in diagnostics {
        match diag {
            DocDiagnostic::DetachedDocComment { span } => {
                // Highlight the first line of the detached `///` block and suggest switching to `//`.
                let first_line_end = bytes[span.start()..span.end().min(bytes.len())]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(span.end(), |i| span.start() + i);
                let loc = loc_of(Span::new(span.start(), first_line_end));
                let mut builder = emitter
                    .warn(loc, DetachedDocComment::diag())
                    .found_at_loc(loc, diag_msg!("doc comment is not attached to any declaration"));
                if bytes.get(span.start()..span.start() + 3) == Some(b"///") {
                    builder = builder.fix(Fix::replace(
                        Span::new(span.start(), span.start() + 3),
                        "//".to_owned(),
                        Some("change `///` to a plain `//` comment".to_owned()),
                    ));
                }
                builder.emit().expect("emits");
            }
            DocDiagnostic::MisplacedInnerDoc { span } => {
                let first_line_end = bytes[span.start()..span.end().min(bytes.len())]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(span.end(), |i| span.start() + i);
                let loc = loc_of(Span::new(span.start(), first_line_end));
                emitter
                    .warn(loc, MisplacedInnerDoc::diag())
                    .found_at_loc(loc, diag_msg!(code("//!") " module docs must appear before the first declaration"))
                    .emit()
                    .expect("emits");
            }
            DocDiagnostic::DuplicateReturnDoc { inline, callout } => {
                let loc = loc_of(*inline);
                let other = loc_of(*callout);
                emitter
                    .warn(loc, DuplicateReturnDoc::diag())
                    .found_at_loc(loc, diag_msg!("inline return doc conflicts with " code("> [!RETURNS]")))
                    .note_at_loc(other, diag_msg!("return value also documented here with " code("> [!RETURNS]")))
                    .emit()
                    .expect("emits");
            }
            DocDiagnostic::InvalidDocAttr { span, what } => {
                let loc = loc_of(*span);
                emitter
                    .error(loc, InvalidDocAttr::diag(what))
                    .found_at_loc(loc, diag_msg!("invalid " code("@doc") " attribute: " val(what)))
                    .help(diag_msg!("valid forms include " code("@doc(hidden)") " and " code("@doc(alias = \"...\")")))
                    .emit()
                    .expect("emits");
            }
            DocDiagnostic::BrokenDocLink {
                target,
                span,
                suggestion,
            } => {
                let loc = loc_of(*span);
                let label = match suggestion {
                    Some(s) => diag_msg!("link target " found(target) " not found (did you mean " expected(s) "?)"),
                    None => diag_msg!("could not resolve intra-doc link " found(target)),
                };
                let mut builder = emitter
                    .warn(loc, BrokenDocLink::diag(target))
                    .found_at_loc(loc, label);
                if let Some(s) = suggestion {
                    builder = builder.fix(Fix::replace(
                        *span,
                        s.clone(),
                        Some(format!("did you mean `{s}`?")),
                    ));
                } else {
                    builder = builder.help(diag_msg!(
                        "check the spelling or qualify the item path relative to this module"
                    ));
                }
                builder.emit().expect("emits");
            }
            DocDiagnostic::MissingSafetyDoc { name, span } => {
                let loc = loc_of(*span);
                emitter
                    .warn(loc, MissingSafetyDoc::diag(name))
                    .found_at_loc(loc, diag_msg!("public " code("@unsafe") " item " found(name) " lacks a safety contract"))
                    .help(diag_msg!(
                        "add a " code("/// > [!SAFETY]") " callout explaining the invariants callers must uphold"
                    ))
                    .emit()
                    .expect("emits");
            }
        }
    }
}

