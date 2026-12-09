//! Bridge from `dark-lang-diagnostics` to LSP diagnostics and quick-fix code actions.

use std::sync::atomic::{AtomicBool, Ordering};

use dark_lang_adt::{atomic_stack::AtomicStack, map::FastMap};
use dark_lang_diagnostics::{
    basic::{Applicability, Diagnostic, Edit, Level},
    consumer::Consumer,
    span::Span,
};
use lsp_types::{
    Diagnostic as LspDiagnostic, DiagnosticRelatedInformation, DiagnosticSeverity, Location,
    NumberOrString, Range, TextEdit, Uri,
};

use crate::document::LineIndex;

/// Maximum diagnostics published for a single file so broken/in-progress edits stay readable.
pub const MAX_DIAGNOSTICS_PER_FILE: usize = 20;

/// Maximum diagnostics published on the same source line.
pub const MAX_DIAGNOSTICS_PER_LINE: usize = 1;

/// Lock-free diagnostic consumer that captures raw `Diagnostic` records for LSP conversion.
#[derive(Default)]
pub struct LspDiagnosticConsumer {
    items: AtomicStack<Diagnostic>,
    has_error: AtomicBool,
}

impl LspDiagnosticConsumer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_errors(&self) -> bool {
        self.has_error.load(Ordering::Relaxed)
    }

    pub fn take_all(&self) -> Vec<Diagnostic> {
        self.items.take_all()
    }
}

impl Consumer for LspDiagnosticConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        if d.primary_label().is_some_and(|l| {
            matches!(l.level(), Level::Error | Level::Fatal | Level::Panic)
        }) {
            self.has_error.store(true, Ordering::Relaxed);
        }
        self.items.push(d);
        Ok(())
    }
}

/// A compiler-suggested quick fix extracted from `Diagnostic::fixes()`.
#[derive(Debug, Clone)]
pub struct QuickFix {
    pub title: String,
    pub diagnostic_range: Range,
    pub edits: Vec<TextEdit>,
    pub is_preferred: bool,
}

/// Converts raw compiler diagnostics into LSP diagnostics and quick fixes (tagged `"dark-ir"`).
pub fn convert_diagnostics(
    uri: &Uri,
    line_index: &LineIndex,
    source: &str,
    diagnostics: Vec<Diagnostic>,
) -> (Vec<LspDiagnostic>, Vec<QuickFix>) {
    convert_diagnostics_with_source(uri, line_index, source, diagnostics, "dark-ir")
}

/// Converts raw compiler diagnostics into LSP diagnostics and quick fixes with an explicit LSP
/// `diagnostic.source` tag (e.g. `"dark"` for `.dk` frontend or `"dark-ir"` for `.dil` IR).
pub fn convert_diagnostics_with_source(
    uri: &Uri,
    line_index: &LineIndex,
    source: &str,
    diagnostics: Vec<Diagnostic>,
    diag_source: &str,
) -> (Vec<LspDiagnostic>, Vec<QuickFix>) {
    let mut lsp_diags = Vec::with_capacity(diagnostics.len());
    let mut quick_fixes = Vec::new();

    for diag in diagnostics {
        let Some(primary) = diag.primary_label() else {
            continue;
        };

        let primary_span = primary.span().unwrap_or(Span::new(0, 0));
        let range = line_index.range(source, primary_span);
        let severity = Some(level_to_severity(primary.level()));
        let code = diag
            .code()
            .map(|c| NumberOrString::String(c.to_plain_string()));

        let mut message = primary.message().to_plain_string();
        // Keep editor diagnostics concise: append at most one short single-line suggestion
        // (e.g. `did you mean ...?`) and omit verbose multi-line grammar dumps (`syntax: ...`).
        if let Some(short_help) = diag
            .help()
            .iter()
            .map(|h| h.to_plain_string())
            .find(|text| is_concise_hint(text))
        {
            message.push_str(" (");
            message.push_str(short_help.trim());
            message.push(')');
        }

        let related: Vec<DiagnosticRelatedInformation> = diag
            .labels()
            .iter()
            .filter(|l| !l.is_primary())
            .filter_map(|l| {
                let span = l.span()?;
                let text = l.message().to_plain_string();
                Some(DiagnosticRelatedInformation {
                    location: Location {
                        uri: uri.clone(),
                        range: line_index.range(source, span),
                    },
                    message: if text.is_empty() {
                        "related location".to_owned()
                    } else {
                        text
                    },
                })
            })
            .collect();

        for fix in diag.fixes() {
            let mut edits = Vec::new();
            let mut valid = true;
            for src_edit in fix.source_edits() {
                // Multi-file fixes targeting another source are skipped for single-file quick fix.
                if src_edit.source().is_some() {
                    valid = false;
                    break;
                }
                match resolve_edit(src_edit.edit(), primary.span(), source, line_index) {
                    Some(te) => edits.push(te),
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid && !edits.is_empty() {
                let title = fix
                    .description()
                    .map(|d| d.to_plain_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "Apply compiler suggestion".to_owned());
                quick_fixes.push(QuickFix {
                    title,
                    diagnostic_range: range,
                    edits,
                    is_preferred: fix.applicability() == Applicability::MachineApplicable,
                });
            }
        }

        lsp_diags.push(LspDiagnostic {
            range,
            severity,
            code,
            code_description: None,
            source: Some(diag_source.to_owned()),
            message,
            related_information: (!related.is_empty()).then_some(related),
            tags: None,
            data: None,
        });
    }

    // Order deterministically by source position and severity, deduplicate, and bound volume
    // per line and per file so in-progress edits don't flood the editor.
    lsp_diags.sort_by(|a, b| {
        a.range
            .start
            .line
            .cmp(&b.range.start.line)
            .then_with(|| a.range.start.character.cmp(&b.range.start.character))
            .then_with(|| severity_rank(a.severity).cmp(&severity_rank(b.severity)))
            .then_with(|| a.message.cmp(&b.message))
    });

    let mut per_line: FastMap<u32, usize> = FastMap::default();
    let mut filtered = Vec::with_capacity(lsp_diags.len().min(MAX_DIAGNOSTICS_PER_FILE));
    let mut prev_key: Option<(Range, String)> = None;
    for diag in lsp_diags {
        if filtered.len() >= MAX_DIAGNOSTICS_PER_FILE {
            break;
        }
        let key = (diag.range, diag.message.clone());
        if prev_key.as_ref() == Some(&key) {
            continue;
        }
        let line_count = per_line.entry(diag.range.start.line).or_insert(0);
        if *line_count >= MAX_DIAGNOSTICS_PER_LINE {
            continue;
        }
        *line_count += 1;
        prev_key = Some(key);
        filtered.push(diag);
    }

    (filtered, quick_fixes)
}

fn is_concise_hint(text: &str) -> bool {
    let trimmed = text.trim();
    !trimmed.is_empty()
        && !trimmed.contains('\n')
        && trimmed.len() <= 96
        && !trimmed.starts_with("syntax:")
        && !trimmed.starts_with("valid ")
        && !trimmed.starts_with("an operation is written")
        && !trimmed.starts_with("generic form")
        && !trimmed.starts_with("a region is")
        && !trimmed.starts_with("a location is")
}

fn severity_rank(severity: Option<DiagnosticSeverity>) -> u8 {
    match severity {
        Some(DiagnosticSeverity::ERROR) => 0,
        Some(DiagnosticSeverity::WARNING) => 1,
        Some(DiagnosticSeverity::INFORMATION) => 2,
        Some(DiagnosticSeverity::HINT) => 3,
        _ => 4,
    }
}

fn level_to_severity(level: Level) -> DiagnosticSeverity {
    match level {
        Level::Error | Level::Fatal | Level::Panic => DiagnosticSeverity::ERROR,
        Level::Warning => DiagnosticSeverity::WARNING,
        Level::Note => DiagnosticSeverity::INFORMATION,
        Level::Help => DiagnosticSeverity::HINT,
    }
}

fn resolve_edit(
    edit: &Edit,
    primary: Option<Span>,
    source: &str,
    line_index: &LineIndex,
) -> Option<TextEdit> {
    match edit {
        Edit::Insert {
            at,
            text,
            padding,
            relative,
        } => {
            let offset = if *relative {
                primary?.start().checked_add(*at as usize)?
            } else {
                *at as usize
            };
            if offset > source.len() {
                return None;
            }
            let pos = line_index.position(source, offset);
            let mut new_text = String::with_capacity(
                padding.0 as usize + text.len() + padding.1 as usize,
            );
            for _ in 0..padding.0 {
                new_text.push(' ');
            }
            new_text.push_str(text.as_str());
            for _ in 0..padding.1 {
                new_text.push(' ');
            }
            Some(TextEdit {
                range: Range::new(pos, pos),
                new_text,
            })
        }
        Edit::Replace {
            span,
            text,
            relative,
        } => {
            let resolved = if *relative {
                span.resolve_relative(primary?.start())
            } else {
                *span
            };
            if resolved.end() > source.len() {
                return None;
            }
            Some(TextEdit {
                range: line_index.range(source, resolved),
                new_text: text.as_str().to_owned(),
            })
        }
        Edit::Delete { span, relative } => {
            let resolved = if *relative {
                span.resolve_relative(primary?.start())
            } else {
                *span
            };
            if resolved.end() > source.len() {
                return None;
            }
            Some(TextEdit {
                range: line_index.range(source, resolved),
                new_text: String::new(),
            })
        }
    }
}
