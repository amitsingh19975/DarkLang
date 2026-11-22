//! Inline type annotations (`textDocument/inlayHint`) for SSA definitions and block-arg calls.

use dark_lang_dil::parser::ir::value::ValueDef;
use lsp_types::{InlayHint, InlayHintKind, InlayHintLabel, Range};

use crate::analysis::Analysis;

pub fn handle(analysis: &Analysis, range: Range) -> Vec<InlayHint> {
    let start_off = analysis.line_index.offset(&analysis.source, range.start);
    let end_off = analysis.line_index.offset(&analysis.source, range.end);
    let mut hints = Vec::new();

    // 1. Resolved result types on SSA value definitions (`%x = ...` where type isn't immediately
    //    written right after `%x`, e.g. `%x: i32` block args are skipped).
    for v in analysis.index.values.values() {
        if !matches!(v.def, ValueDef::OpResult { .. }) {
            continue;
        }
        let Some(def_span) = v.def_span else {
            continue;
        };
        if def_span.end() < start_off || def_span.start() > end_off {
            continue;
        }
        if v.ty_text.is_empty() {
            continue;
        }

        // Don't clutter if the immediate text after `%name` already has `: <type>`.
        let after = analysis.source.get(def_span.end()..).unwrap_or("");
        if after.trim_start().starts_with(':') {
            continue;
        }

        let position = analysis.line_index.position(&analysis.source, def_span.end());
        hints.push(InlayHint {
            position,
            label: InlayHintLabel::String(format!(": {}", v.ty_text)),
            kind: Some(InlayHintKind::TYPE),
            text_edits: None,
            tooltip: None,
            padding_left: Some(false),
            padding_right: Some(true),
            data: None,
        });
    }

    // 2. Parameter-name hints on successor arguments (`^bb1(%x, %y)` -> shows target block arg names).
    for sarg in &analysis.index.successor_arg_spans {
        if sarg.span.end() < start_off || sarg.span.start() > end_off {
            continue;
        }
        let Some(target_blk) = analysis.index.blocks.get(&sarg.target_block) else {
            continue;
        };
        let Some((param_name, _)) = target_blk.args.get(sarg.arg_index) else {
            continue;
        };
        if let Some(val) = analysis.index.values.get(&sarg.value) {
            if format!("%{}", val.name) == *param_name {
                continue;
            }
        }
        let position = analysis.line_index.position(&analysis.source, sarg.span.start());
        hints.push(InlayHint {
            position,
            label: InlayHintLabel::String(format!("{param_name}:")),
            kind: Some(InlayHintKind::PARAMETER),
            text_edits: None,
            tooltip: None,
            padding_left: Some(false),
            padding_right: Some(true),
            data: None,
        });
    }

    // 3. Dialect-supplied inlay hints via `DialectLsp`.
    let lsp_ctx = analysis.lsp_context();
    let mut extra = Vec::new();
    for entry in &analysis.index.ops {
        let span = entry.full_span.unwrap_or(entry.name_span);
        if span.end() < start_off || span.start() > end_off {
            continue;
        }
        let op_dialect = analysis.module.op(entry.op).dialect;
        if let Some(d) = analysis.module.resolve_dialect(&analysis.ctx, op_dialect) {
            if let Some(ext) = d.as_lsp() {
                ext.inlay_hints(&lsp_ctx, entry.op, &entry.name, &mut extra);
            }
        }
    }
    for h in extra {
        if h.offset < start_off || h.offset > end_off {
            continue;
        }
        let kind = match h.kind {
            dark_lang_dil::parser::ir::dialect::lsp::LspInlayKind::Type => InlayHintKind::TYPE,
            dark_lang_dil::parser::ir::dialect::lsp::LspInlayKind::Parameter => {
                InlayHintKind::PARAMETER
            }
        };
        hints.push(InlayHint {
            position: analysis.line_index.position(&analysis.source, h.offset),
            label: InlayHintLabel::String(h.label),
            kind: Some(kind),
            text_edits: None,
            tooltip: h.tooltip.map(lsp_types::InlayHintTooltip::String),
            padding_left: Some(false),
            padding_right: Some(true),
            data: None,
        });
    }

    hints.sort_by_key(|h| (h.position.line, h.position.character));
    hints
}
