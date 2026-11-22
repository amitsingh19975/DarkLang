//! Safe identifier rename (`textDocument/prepareRename` + `textDocument/rename`) for SSA values,
//! block labels, `@symbols`, and `#`/`!` aliases.

use std::collections::HashMap;

use dark_lang_diagnostics::span::Span;
use lsp_types::{
    Position, PrepareRenameResponse, TextEdit, WorkspaceEdit,
};

use crate::{
    analysis::Analysis,
    index::TargetKind,
};

pub fn prepare(analysis: &Analysis, pos: Position) -> Option<PrepareRenameResponse> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let hit = analysis.index.target_at(offset)?;

    let placeholder = match &hit.target {
        TargetKind::Value(vid) => format!("%{}", analysis.index.values.get(vid)?.name),
        TargetKind::Block(bid) => format!("^{}", analysis.index.blocks.get(bid)?.label),
        TargetKind::Symbol(op_id) => format!("@{}", analysis.index.symbols.get(op_id)?.name),
        TargetKind::Alias(kind, name) => format!("{}{name}", kind.sigil()),
        TargetKind::Op(_) => return None,
    };

    let range = analysis.line_index.range(&analysis.source, hit.span);
    Some(PrepareRenameResponse::RangeWithPlaceholder { range, placeholder })
}

pub fn rename(
    analysis: &Analysis,
    pos: Position,
    new_name: &str,
) -> Result<Option<WorkspaceEdit>, String> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let Some(hit) = analysis.index.target_at(offset) else {
        return Ok(None);
    };

    let (sigil, spans) = match &hit.target {
        TargetKind::Value(vid) => {
            let Some(entry) = analysis.index.values.get(vid) else {
                return Ok(None);
            };
            let mut spans = Vec::with_capacity(entry.use_spans.len() + 1);
            if let Some(s) = entry.def_span {
                spans.push(s);
            }
            spans.extend_from_slice(&entry.use_spans);
            ('%', spans)
        }
        TargetKind::Block(bid) => {
            let Some(entry) = analysis.index.blocks.get(bid) else {
                return Ok(None);
            };
            let mut spans = Vec::with_capacity(entry.use_spans.len() + 1);
            if let Some(s) = entry.header_span {
                spans.push(s);
            }
            spans.extend_from_slice(&entry.use_spans);
            ('^', spans)
        }
        TargetKind::Symbol(op_id) => {
            let Some(entry) = analysis.index.symbols.get(op_id) else {
                return Ok(None);
            };
            let mut spans = Vec::with_capacity(entry.use_spans.len() + 1);
            if let Some(s) = entry.def_span {
                spans.push(s);
            }
            spans.extend_from_slice(&entry.use_spans);
            ('@', spans)
        }
        TargetKind::Alias(kind, name) => {
            let Some(entry) = analysis.index.aliases.get(&(*kind, name.clone())) else {
                return Ok(None);
            };
            let mut spans = Vec::with_capacity(entry.use_spans.len() + 1);
            spans.push(entry.def_span);
            spans.extend_from_slice(&entry.use_spans);
            (kind.sigil(), spans)
        }
        TargetKind::Op(_) => return Err("cannot rename an operation name".into()),
    };

    let bare = new_name.strip_prefix(sigil).unwrap_or(new_name).trim();
    if !is_valid_dil_ident(bare, sigil) {
        return Err(format!("invalid DIL identifier `{new_name}`"));
    }

    let mut deduped = spans;
    deduped.sort_by_key(|s| (s.start(), s.end()));
    deduped.dedup();
    if deduped.is_empty() {
        return Ok(None);
    }

    let edits: Vec<TextEdit> = deduped
        .into_iter()
        .map(|span| {
            let replacement = format_replacement(&analysis.source, span, sigil, bare);
            TextEdit {
                range: analysis.line_index.range(&analysis.source, span),
                new_text: replacement,
            }
        })
        .collect();

    let mut changes = HashMap::new();
    changes.insert(analysis.uri.clone(), edits);
    Ok(Some(WorkspaceEdit {
        changes: Some(changes),
        ..Default::default()
    }))
}

fn format_replacement(source: &str, span: Span, sigil: char, bare: &str) -> String {
    let existing = source.get(span.start()..span.end()).unwrap_or("");
    if existing.starts_with(sigil) {
        format!("{sigil}{bare}")
    } else {
        bare.to_owned()
    }
}

fn is_valid_dil_ident(s: &str, sigil: char) -> bool {
    if s.is_empty() {
        return false;
    }
    // SSA values (`%0`, `%x`) and blocks (`^0`, `^bb1`) may start with digits; symbols/aliases
    // must start with a letter or `_`.
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    let first_ok = match sigil {
        '%' | '^' => first.is_ascii_alphanumeric() || first == '_',
        _ => first.is_ascii_alphabetic() || first == '_',
    };
    first_ok && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '$'))
}
