//! Showing compile-time `Code` expansions (`assert`, user `Code` macros, `#insert`) in the editor.
//!
//! The compiler records every expansion with its call site (`session.expansions`). The LSP surfaces it in
//! three ways: the hover of a call shows what it expanded to, a code action ("Show expansion") opens the
//! generated `.dark/expansions.dk` at that expansion, and `dark.showExpansion` does the same by command.
//! Plain go-to-definition keeps going to the macro itself.

use std::path::PathBuf;

use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::comptime::expansion::ExpansionEntry;
use lsp_types::{CodeAction, CodeActionKind, CodeActionOrCommand, Command, Position, Range};
use serde_json::json;

use crate::frontend_doc::{DkAnalysis, word_at_offset};

/// `workspace/executeCommand` id; arguments: `[document uri, call-site line, call-site column]` (1-based).
pub const CMD_SHOW_EXPANSION: &str = "dark.showExpansion";

/// Longest expansion (in lines) inlined into a hover.
const HOVER_MAX_LINES: usize = 24;

impl DkAnalysis {
    /// Byte offset of a 1-based `(line, col)` of this document.
    fn offset_of_line_col(&self, line: u32, col: u32) -> Option<usize> {
        let mut start = 0usize;
        for (i, l) in self.text.split_inclusive('\n').enumerate() {
            if i as u32 + 1 == line {
                return Some(start + (col as usize).saturating_sub(1)).filter(|o| *o <= self.text.len());
            }
            start += l.len();
        }
        None
    }

    /// Expansions of this document whose call-site name overlaps `[from, to]`, one per call site.
    fn expansions_overlapping(&self, from: usize, to: usize) -> Vec<(&ExpansionEntry, Span)> {
        let mut out: Vec<(&ExpansionEntry, Span)> = Vec::new();
        for e in self.frontend.session.expansions.entries() {
            if e.caller_file != self.file {
                continue;
            }
            let Some(at) = self.offset_of_line_col(e.caller_line, e.caller_col) else { continue };
            let name = word_at_offset(&self.text, at).map_or(Span::new(at, at), |(_, sp)| sp);
            let name = Span::new(at.min(name.start()), name.end().max(at));
            if from <= name.end()
                && to >= name.start()
                && !out.iter().any(|(o, _)| o.caller_line == e.caller_line && o.caller_col == e.caller_col)
            {
                out.push((e, name));
            }
        }
        out
    }

    fn expansion_body(&self, e: &ExpansionEntry) -> &str {
        let text = self.frontend.session.expansions.text();
        text.get(e.loc.byte_start as usize..e.loc.byte_end as usize).unwrap_or("")
    }

    /// Markdown appended to the hover of a call that expanded a `Code` macro.
    pub(crate) fn expansion_hover_section(&self, offset: usize) -> Option<String> {
        let hits = self.expansions_overlapping(offset, offset);
        let (e, _) = hits.first()?;
        let body = self.expansion_body(e);
        let lines: Vec<&str> = body.lines().collect();
        let shown = lines.len().min(HOVER_MAX_LINES);
        let mut code = lines[..shown].join("\n");
        if lines.len() > shown {
            code.push_str(&format!("\n// … {} more lines", lines.len() - shown));
        }
        Some(format!(
            "---\n**Expands to** (`{}`)\n```dark\n{code}\n```\n*Code action “Show expansion” (or `:DarkExpand`) opens the full generated code.*",
            e.macro_name
        ))
    }

    /// “Show expansion” actions for the call sites under `range`.
    pub(crate) fn expansion_code_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let from = self.line_index.offset(&self.text, range.start);
        let to = self.line_index.offset(&self.text, range.end);
        self.expansions_overlapping(from, to)
            .into_iter()
            .map(|(e, _)| {
                CodeActionOrCommand::CodeAction(CodeAction {
                    title: format!("Show expansion of `{}`", e.macro_name),
                    kind: Some(CodeActionKind::new("source.showExpansion")),
                    command: Some(Command {
                        title: "Show expansion".to_owned(),
                        command: CMD_SHOW_EXPANSION.to_owned(),
                        arguments: Some(vec![
                            json!(self.uri.as_str()),
                            json!(e.caller_line),
                            json!(e.caller_col),
                        ]),
                    }),
                    ..Default::default()
                })
            })
            .collect()
    }

    /// `<project>/.dark/expansions/<document>.dk`: the LSP's own copy, so the compiler's `.dark/expansions.dk`
    /// (which DIL locations point into) is never overwritten and documents do not clobber each other.
    fn expansion_view_path(&self) -> Option<PathBuf> {
        let stem = crate::workspace::uri_to_path(&self.uri)?.file_stem()?.to_string_lossy().into_owned();
        Some(self.project_dark_dir()?.join("expansions").join(format!("{stem}.dk")))
    }

    /// Writes the expansion view file and returns its path with the expansion's range there.
    pub(crate) fn write_expansion_file(&self, line: u32, col: u32) -> Result<(PathBuf, Range), String> {
        let ex = &self.frontend.session.expansions;
        let entry = ex
            .entries()
            .iter()
            .find(|e| e.caller_file == self.file && e.caller_line == line && e.caller_col == col)
            .ok_or("no expansion recorded for that call (is the file analyzed?)")?;
        let path = self.expansion_view_path().ok_or("cannot locate a project folder")?;
        std::fs::create_dir_all(path.parent().expect("has parent")).map_err(|e| e.to_string())?;
        let ignore = path.parent().expect("has parent").join(".gitignore");
        if !ignore.exists() {
            let _ = std::fs::write(&ignore, "*\n");
        }
        if std::fs::read_to_string(&path).ok().as_deref() != Some(ex.text()) {
            std::fs::write(&path, ex.text()).map_err(|e| e.to_string())?;
        }
        let range = Range {
            start: Position::new(entry.loc.start_line - 1, entry.loc.start_col - 1),
            end: Position::new(entry.loc.end_line - 1, entry.loc.end_col - 1),
        };
        Ok((path, range))
    }
}
