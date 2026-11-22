//! Code actions (`textDocument/codeAction`): compiler `QuickFix` suggestions + diagnostic/analysis
//! commands (`dark.explainOwnership`, `dark.auditOwnership`, `dark.formatCanonical`).

use std::collections::HashMap;

use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, Command, Range, WorkspaceEdit,
};

use crate::analysis::Analysis;

pub const CMD_EXPLAIN_OWNERSHIP: &str = "dark.explainOwnership";
pub const CMD_AUDIT_OWNERSHIP: &str = "dark.auditOwnership";
pub const CMD_FORMAT_CANONICAL: &str = "dark.formatCanonical";

pub fn handle(analysis: &Analysis, range: Range) -> Vec<CodeActionOrCommand> {
    let mut actions = Vec::new();

    // 1. Compiler quick fixes whose edits intersect the requested range.
    for qf in &analysis.quick_fixes {
        let overlaps = qf.edits.iter().any(|e| ranges_overlap(e.range, range));
        if !overlaps {
            continue;
        }
        let mut changes = HashMap::new();
        changes.insert(analysis.uri.clone(), qf.edits.clone());
        actions.push(CodeActionOrCommand::CodeAction(CodeAction {
            title: qf.title.clone(),
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: None,
            edit: Some(WorkspaceEdit {
                changes: Some(changes),
                ..Default::default()
            }),
            is_preferred: Some(qf.is_preferred),
            ..Default::default()
        }));
    }

    // 2. Dialect-supplied code actions via `DialectLsp`.
    let req_span = dark_lang_diagnostics::span::Span::new(
        analysis.line_index.offset(&analysis.source, range.start),
        analysis.line_index.offset(&analysis.source, range.end),
    );
    let lsp_ctx = analysis.lsp_context();
    let mut dialect_actions = Vec::new();
    for entry in &analysis.index.ops {
        let op_span = entry.full_span.unwrap_or(entry.name_span);
        if op_span.end() < req_span.start() || op_span.start() > req_span.end() {
            continue;
        }
        let op_dialect = analysis.module.op(entry.op).dialect;
        if let Some(d) = analysis.module.resolve_dialect(&analysis.ctx, op_dialect) {
            if let Some(ext) = d.as_lsp() {
                ext.code_actions(&lsp_ctx, entry.op, &entry.name, req_span, &mut dialect_actions);
            }
        }
    }
    for da in dialect_actions {
        let edits: Vec<lsp_types::TextEdit> = da
            .edits
            .into_iter()
            .map(|e| lsp_types::TextEdit {
                range: analysis.line_index.range(&analysis.source, e.span),
                new_text: e.new_text,
            })
            .collect();
        let mut changes = HashMap::new();
        changes.insert(analysis.uri.clone(), edits);
        actions.push(CodeActionOrCommand::CodeAction(CodeAction {
            title: da.title,
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: None,
            edit: Some(WorkspaceEdit {
                changes: Some(changes),
                ..Default::default()
            }),
            is_preferred: Some(da.is_preferred),
            ..Default::default()
        }));
    }

    // 3. Source-level DIL compiler actions (ownership reports & canonical IR dump).
    let uri_arg = serde_json::Value::String(analysis.uri.as_str().to_owned());
    actions.push(CodeActionOrCommand::CodeAction(CodeAction {
        title: "DIL: Explain ownership for this file".to_owned(),
        kind: Some(CodeActionKind::SOURCE),
        command: Some(Command {
            title: "Explain ownership".to_owned(),
            command: CMD_EXPLAIN_OWNERSHIP.to_owned(),
            arguments: Some(vec![uri_arg.clone()]),
        }),
        ..Default::default()
    }));
    actions.push(CodeActionOrCommand::CodeAction(CodeAction {
        title: "DIL: Audit ownership for this file".to_owned(),
        kind: Some(CodeActionKind::SOURCE),
        command: Some(Command {
            title: "Audit ownership".to_owned(),
            command: CMD_AUDIT_OWNERSHIP.to_owned(),
            arguments: Some(vec![uri_arg.clone()]),
        }),
        ..Default::default()
    }));
    actions.push(CodeActionOrCommand::CodeAction(CodeAction {
        title: "DIL: Format canonically via compiler dumper (strips comments/aliases)".to_owned(),
        kind: Some(CodeActionKind::SOURCE),
        command: Some(Command {
            title: "Canonical format".to_owned(),
            command: CMD_FORMAT_CANONICAL.to_owned(),
            arguments: Some(vec![uri_arg]),
        }),
        ..Default::default()
    }));

    actions
}

fn ranges_overlap(a: Range, b: Range) -> bool {
    !(a.end < b.start || b.end < a.start)
}
