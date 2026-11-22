//! Go-to-definition, go-to-type-definition, find-references, and document-highlight handlers.

use dark_lang_dil::parser::ir::types::Type;
use lsp_types::{
    DocumentHighlight, DocumentHighlightKind, GotoDefinitionResponse, Location, Position,
};

use crate::{
    analysis::Analysis,
    index::TargetKind,
    workspace::WorkspaceIndex,
};

pub fn definition(
    analysis: &Analysis,
    workspace: &WorkspaceIndex,
    pos: Position,
) -> Option<GotoDefinitionResponse> {
    let offset = analysis.line_index.offset(&analysis.source, pos);

    if let Some(hit) = analysis.index.target_at(offset) {
        let span = match &hit.target {
            TargetKind::Value(vid) => analysis.index.values.get(vid).and_then(|v| v.def_span),
            TargetKind::Block(bid) => analysis.index.blocks.get(bid).and_then(|b| b.header_span),
            TargetKind::Symbol(op_id) => analysis.index.symbols.get(op_id).and_then(|s| s.def_span),
            TargetKind::Alias(kind, name) => analysis
                .index
                .aliases
                .get(&(*kind, name.clone()))
                .map(|a| a.def_span),
            TargetKind::Op(_) => None,
        };

        if let Some(span) = span {
            return Some(GotoDefinitionResponse::Scalar(Location {
                uri: analysis.uri.clone(),
                range: analysis.line_index.range(&analysis.source, span),
            }));
        }
    }

    // Cross-file fallback: if cursor is on an unresolved `@sym`, search workspace definitions.
    if let Some(sym_name) = symbol_name_at_offset(&analysis.source, offset) {
        let locs = workspace.find_symbol_locations(&sym_name);
        if !locs.is_empty() {
            return Some(GotoDefinitionResponse::Array(locs));
        }
    }
    None
}

pub fn type_definition(analysis: &Analysis, pos: Position) -> Option<GotoDefinitionResponse> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let hit = analysis.index.target_at(offset)?;
    let TargetKind::Value(vid) = hit.target else {
        return None;
    };
    let entry = analysis.index.values.get(&vid)?;
    let ty = analysis.ctx.get_type(entry.ty.base())?;
    if let Type::Apply { def, .. } = ty {
        let sym = analysis.index.symbols.get(def)?;
        let span = sym.def_span?;
        return Some(GotoDefinitionResponse::Scalar(Location {
            uri: analysis.uri.clone(),
            range: analysis.line_index.range(&analysis.source, span),
        }));
    }
    None
}

pub fn references(
    analysis: &Analysis,
    pos: Position,
    include_declaration: bool,
) -> Option<Vec<Location>> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let hit = analysis.index.target_at(offset)?;

    let mut spans = Vec::new();
    match &hit.target {
        TargetKind::Value(vid) => {
            let entry = analysis.index.values.get(vid)?;
            if include_declaration {
                if let Some(s) = entry.def_span {
                    spans.push(s);
                }
            }
            spans.extend_from_slice(&entry.use_spans);
        }
        TargetKind::Block(bid) => {
            let entry = analysis.index.blocks.get(bid)?;
            if include_declaration {
                if let Some(s) = entry.header_span {
                    spans.push(s);
                }
            }
            spans.extend_from_slice(&entry.use_spans);
        }
        TargetKind::Symbol(op_id) => {
            let entry = analysis.index.symbols.get(op_id)?;
            if include_declaration {
                if let Some(s) = entry.def_span {
                    spans.push(s);
                }
            }
            spans.extend_from_slice(&entry.use_spans);
        }
        TargetKind::Alias(kind, name) => {
            let entry = analysis.index.aliases.get(&(*kind, name.clone()))?;
            if include_declaration {
                spans.push(entry.def_span);
            }
            spans.extend_from_slice(&entry.use_spans);
        }
        TargetKind::Op(_) => return None,
    }

    spans.sort_by_key(|s| (s.start(), s.end()));
    spans.dedup();
    Some(
        spans
            .into_iter()
            .map(|s| Location {
                uri: analysis.uri.clone(),
                range: analysis.line_index.range(&analysis.source, s),
            })
            .collect(),
    )
}

pub fn document_highlight(analysis: &Analysis, pos: Position) -> Option<Vec<DocumentHighlight>> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let hit = analysis.index.target_at(offset)?;

    let mut out = Vec::new();
    let mut push = |span, kind| {
        out.push(DocumentHighlight {
            range: analysis.line_index.range(&analysis.source, span),
            kind: Some(kind),
        });
    };

    match &hit.target {
        TargetKind::Value(vid) => {
            let entry = analysis.index.values.get(vid)?;
            if let Some(s) = entry.def_span {
                push(s, DocumentHighlightKind::WRITE);
            }
            for &s in &entry.use_spans {
                push(s, DocumentHighlightKind::READ);
            }
        }
        TargetKind::Block(bid) => {
            let entry = analysis.index.blocks.get(bid)?;
            if let Some(s) = entry.header_span {
                push(s, DocumentHighlightKind::WRITE);
            }
            for &s in &entry.use_spans {
                push(s, DocumentHighlightKind::READ);
            }
        }
        TargetKind::Symbol(op_id) => {
            let entry = analysis.index.symbols.get(op_id)?;
            if let Some(s) = entry.def_span {
                push(s, DocumentHighlightKind::WRITE);
            }
            for &s in &entry.use_spans {
                push(s, DocumentHighlightKind::READ);
            }
        }
        TargetKind::Alias(kind, name) => {
            let entry = analysis.index.aliases.get(&(*kind, name.clone()))?;
            push(entry.def_span, DocumentHighlightKind::WRITE);
            for &s in &entry.use_spans {
                push(s, DocumentHighlightKind::READ);
            }
        }
        TargetKind::Op(_) => return None,
    }

    (!out.is_empty()).then_some(out)
}

/// Extracts an `@name` identifier around `offset` for cross-file symbol lookup.
fn symbol_name_at_offset(source: &str, offset: usize) -> Option<String> {
    let bytes = source.as_bytes();
    let mut start = offset.min(bytes.len());
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    if start == 0 || bytes[start - 1] != b'@' {
        return None;
    }
    let mut end = offset.min(bytes.len());
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    (end > start).then(|| source[start..end].to_owned())
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b == b'.'
}
