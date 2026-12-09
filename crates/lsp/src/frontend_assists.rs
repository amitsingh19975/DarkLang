//! Code assists in the spirit of rust-analyzer: fixes and refactorings computed from the analysis and the
//! source text (no compiler changes needed).

use std::collections::HashSet;

use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::syntax::NodeKind as K;
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, Diagnostic, DiagnosticSeverity, DiagnosticTag, NumberOrString,
    Range, TextEdit, WorkspaceEdit,
};

use crate::frontend_doc::DkAnalysis;

/// Body of a generated match arm.
const ARM_BODY: &str = "panic(\"not yet handled\")";

impl DkAnalysis {
    pub(crate) fn quickfix(
        &self,
        title: impl Into<String>,
        d: Option<&Diagnostic>,
        edits: Vec<TextEdit>,
        preferred: bool,
    ) -> CodeActionOrCommand {
        let mut changes = std::collections::HashMap::new();
        changes.insert(self.uri.clone(), edits);
        CodeActionOrCommand::CodeAction(CodeAction {
            title: title.into(),
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: d.map(|d| vec![d.clone()]),
            edit: Some(WorkspaceEdit { changes: Some(changes), ..Default::default() }),
            is_preferred: Some(preferred),
            ..Default::default()
        })
    }

    /// "Add missing match arms" / "Add wildcard arm" for a non-exhaustive `match` diagnostic.
    pub(crate) fn match_arm_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let overlaps = |a: Range, b: Range| !(a.end < b.start || b.end < a.start);
        let mut out = Vec::new();
        for d in self.diagnostics.iter().filter(|d| overlaps(d.range, range)) {
            let Some(list) = d.message.strip_prefix("the match leaves out ") else { continue };
            let missing: Vec<&str> = list.split('`').skip(1).step_by(2).collect();
            if missing.is_empty() {
                continue;
            }
            let from = self.line_index.offset(&self.text, d.range.start);
            let Some((open, close)) = self.brace_block_after(from) else { continue };
            let arms: Vec<String> = missing.iter().map(|m| format!("{m} => {ARM_BODY},")).collect();
            let title = if missing.len() > 1 { "Add missing match arms" } else { "Add missing match arm" };
            out.push(self.quickfix(title, Some(d), self.insert_arms(open, close, &arms), true));
            let wildcard = self.insert_arms(open, close, &[format!("_ => {ARM_BODY},")]);
            out.push(self.quickfix("Add wildcard arm `_ => …`", Some(d), wildcard, false));
        }
        out
    }

    /// Byte offsets of the first `{` at or after `from` and its matching `}` (strings and comments skipped).
    fn brace_block_after(&self, from: usize) -> Option<(usize, usize)> {
        let bytes = self.text.as_bytes();
        let open = from + self.text.get(from..)?.find('{')?;
        let (mut depth, mut i, mut in_str) = (0i32, open, false);
        while i < bytes.len() {
            match bytes[i] {
                b'\\' if in_str => i += 1,
                b'"' => in_str = !in_str,
                b'/' if !in_str && bytes.get(i + 1) == Some(&b'/') => {
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                b'{' if !in_str => depth += 1,
                b'}' if !in_str => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((open, i));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    /// Edits appending `arms` (one per line, matching the existing arms' indentation) before the closing `}`.
    fn insert_arms(&self, open: usize, close: usize, arms: &[String]) -> Vec<TextEdit> {
        let text = &self.text;
        let body = &text[open + 1..close];
        let close_line_start = text[..close].rfind('\n').map_or(0, |i| i + 1);
        let close_indent: String = text[close_line_start..close].chars().take_while(|c| c.is_whitespace()).collect();
        let own_line = text[close_line_start..close].trim().is_empty();
        // Indentation of the last existing arm, else one level inside the brace.
        let arm_indent = body
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .map(|l| l.chars().take_while(|c| c.is_whitespace()).collect::<String>())
            .filter(|ind| ind.len() > close_indent.len())
            .unwrap_or_else(|| format!("{close_indent}    "));
        let mut edits = Vec::new();
        // The previous last arm needs a trailing comma before ours.
        let trimmed = body.trim_end();
        if let Some(last) = trimmed.chars().last()
            && !matches!(last, ',' | '}' | '{')
        {
            let p = self.line_index.position(text, open + 1 + trimmed.len());
            edits.push(TextEdit { range: Range::new(p, p), new_text: ",".to_owned() });
        }
        if own_line {
            let p = self.line_index.position(text, close_line_start);
            let new_text: String = arms.iter().map(|a| format!("{arm_indent}{a}\n")).collect();
            edits.push(TextEdit { range: Range::new(p, p), new_text });
        } else {
            let p = self.line_index.position(text, close);
            edits.push(TextEdit { range: Range::new(p, p), new_text: format!(" {} ", arms.join(" ")) });
        }
        edits
    }

    /// Warnings for local variables that are never read. Deliberately conservative: a variable counts as used if
    /// its name appears anywhere later in the function (string interpolations, `Code` quotes, shadowing), so
    /// this never flags something the compiler would consider used.
    pub(crate) fn unused_variable_diagnostics(&self) -> Vec<Diagnostic> {
        let Some((tree, tokens)) = self.tree_tokens_pub() else { return Vec::new() };
        let session = &self.frontend.session;
        let used: HashSet<_> = self
            .name_resolutions()
            .into_iter()
            .filter_map(|r| if let Resolution::Local(d) = r.res { Some(d) } else { None })
            .collect();
        let mut out = Vec::new();
        for d in &tree.decls {
            if !matches!(tree.kind(d.node), K::Var | K::PatBind) || used.contains(&d.node) {
                continue;
            }
            let Some(sp) = Self::decl_name_span(tokens, tree, d.node) else { continue };
            let Some(name) = self.text.get(sp.start()..sp.end()) else { continue };
            if name.is_empty() || name.starts_with('_') {
                continue;
            }
            let Some(owner) = self.enclosing_entity_at_offset(sp.start()) else { continue };
            let ent = session.entities.get(owner);
            if !matches!(ent.kind, EntityKind::Function(_)) {
                continue;
            }
            let end = crate::frontend_doc::node_span(tokens, tree, ent.node).end().min(self.text.len());
            let rest = self.text.get(sp.end()..end).unwrap_or("");
            if contains_word(rest, name) {
                continue;
            }
            out.push(Diagnostic {
                range: self.line_index.range(&self.text, sp),
                severity: Some(DiagnosticSeverity::WARNING),
                code: Some(NumberOrString::String("unused-variable".to_owned())),
                source: Some("dark".to_owned()),
                message: format!("unused variable `{name}`"),
                tags: Some(vec![DiagnosticTag::UNNECESSARY]),
                ..Default::default()
            });
        }
        out
    }

    /// "Prefix with `_`" for unused-variable warnings under `range`.
    pub(crate) fn unused_fix_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let overlaps = |a: Range, b: Range| !(a.end < b.start || b.end < a.start);
        self.diagnostics
            .iter()
            .filter(|d| overlaps(d.range, range) && d.code == Some(NumberOrString::String("unused-variable".to_owned())))
            .filter_map(|d| {
                let name = d.message.strip_prefix("unused variable `")?.strip_suffix('`')?;
                let edit = TextEdit { range: d.range, new_text: format!("_{name}") };
                Some(self.quickfix(format!("Prefix `{name}` with an underscore"), Some(d), vec![edit], true))
            })
            .collect()
    }
}

/// Whether `word` occurs in `text` delimited by non-identifier characters.
fn contains_word(text: &str, word: &str) -> bool {
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(i) = text[from..].find(word) {
        let (s, e) = (from + i, from + i + word.len());
        if (s == 0 || !is_id(bytes[s - 1])) && (e >= bytes.len() || !is_id(bytes[e])) {
            return true;
        }
        from = e;
    }
    false
}

impl DkAnalysis {
    /// Nested ranges around `pos` for expand/shrink selection: the word, then each enclosing syntax node.
    pub fn selection_range(&self, pos: lsp_types::Position) -> Option<lsp_types::SelectionRange> {
        use dark_lang_diagnostics::span::Span;
        let (tree, tokens) = self.tree_tokens_pub()?;
        let offset = self.line_index.offset(&self.text, pos);
        let mut spans: Vec<Span> = Vec::new();
        if let Some((_, w)) = crate::frontend_doc::word_at_offset(&self.text, offset) {
            spans.push(w);
        }
        for i in 0..tree.len() {
            let sp = crate::frontend_doc::node_span(tokens, tree, dark_lang_frontend::syntax::NodeId::new(i as i32));
            if !sp.is_empty() && sp.start() <= offset && offset <= sp.end() {
                spans.push(sp);
            }
        }
        // Smallest first; drop duplicates so every step actually grows the selection.
        spans.sort_by_key(|s| (s.end() - s.start(), s.start()));
        spans.dedup();
        let mut chain: Option<lsp_types::SelectionRange> = None;
        for sp in spans.into_iter().rev() {
            chain = Some(lsp_types::SelectionRange {
                range: self.line_index.range(&self.text, sp),
                parent: chain.map(Box::new),
            });
        }
        chain
    }
}

impl DkAnalysis {
    /// Hover on a literal (its type) or an operator (the operator function it resolved to, and the result type).
    pub(crate) fn literal_operator_hover(&self, offset: usize) -> Option<lsp_types::Hover> {
        use dark_lang_diagnostics::span::Span;
        let (tree, tokens) = self.tree_tokens_pub()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        // Smallest literal under the cursor, or the operator token of a binary / prefix / postfix expression.
        let mut best: Option<(usize, Span, dark_lang_frontend::syntax::NodeId, bool)> = None;
        for i in 0..tree.len() {
            let n = dark_lang_frontend::syntax::NodeId::new(i as i32);
            if !side.contains(n) {
                continue;
            }
            let (span, is_op) = match tree.kind(n) {
                K::Int | K::Real | K::Str | K::Char | K::Bool => (crate::frontend_doc::node_span(tokens, tree, n), false),
                K::Binary | K::Prefix | K::Postfix => {
                    let Some(tok) = tree.token(n) else { continue };
                    let s = tokens.get_token_offset(tok) as usize;
                    (Span::new(s, s + tokens.get_token_text(tok).len()), true)
                }
                _ => continue,
            };
            if span.is_empty() || offset < span.start() || offset > span.end() {
                continue;
            }
            let len = span.end() - span.start();
            if best.is_none_or(|(l, ..)| len < l) {
                best = Some((len, span, n, is_op));
            }
        }
        let (_, span, n, is_op) = best?;
        let ty = side.ty(n).and_then(|t| self.type_name(t));
        let mut md = String::new();
        if is_op {
            let expr = crate::frontend_doc::node_text(tokens, tree, n);
            let one_line: String = expr.split_whitespace().collect::<Vec<_>>().join(" ");
            let shown = if one_line.chars().count() > 80 { format!("{}…", one_line.chars().take(80).collect::<String>()) } else { one_line };
            if let Resolution::Entity(e) = side.res(n) {
                md.push_str(&self.render_entity_hover(e));
                md.push_str("\n\n---\n");
            }
            md.push_str(&format!("```dark\n{shown}\n```"));
        } else {
            md.push_str(&format!("```dark\n{}\n```", &self.text[span.start()..span.end()]));
        }
        if let Some(t) = ty {
            md.push_str(&format!("\n\nType: `{t}`"));
        } else if !is_op {
            // The checker left it untyped (e.g. inside an anonymous literal): say what kind of literal it is.
            let kind = match tree.kind(n) {
                K::Int => "integer literal (type from context, `isize` by default)",
                K::Real => "real literal (type from context)",
                K::Str => "`str`",
                // an untyped `b'a'` is still a byte
                K::Char if self.text.get(span.start()..).is_some_and(|s| s.starts_with('b')) => "`u8`",
                K::Char => "`char`",
                _ => "`bool`",
            };
            md.push_str(&format!("\n\nType: {kind}"));
        }
        Some(lsp_types::Hover {
            contents: lsp_types::HoverContents::Markup(lsp_types::MarkupContent {
                kind: lsp_types::MarkupKind::Markdown,
                value: md,
            }),
            range: Some(self.line_index.range(&self.text, span)),
        })
    }
}
