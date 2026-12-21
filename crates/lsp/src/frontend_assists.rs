//! Code assists in the spirit of rust-analyzer: fixes and refactorings computed from the analysis and the
//! source text (no compiler changes needed).

use std::collections::HashSet;

use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::syntax::{NodeId, NodeKind as K};
use dark_lang_frontend::types::{header::Header, ty::Type};
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, Diagnostic, DiagnosticSeverity, DiagnosticTag, NumberOrString,
    Range, TextEdit, WorkspaceEdit,
};

use crate::frontend_doc::{DkAnalysis, node_span};

/// Body of a generated match arm.
const ARM_BODY: &str = "panic(\"not yet handled\")";
/// Body of a generated trait method.
const METHOD_BODY: &str = "panic(\"not yet implemented\")";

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

    /// "Implement missing members of `Trait`" for an `extend T: Trait { ... }` block under `range`.
    pub(crate) fn trait_member_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let session = &self.frontend.session;
        let Some((tree, tokens)) = self.tree_tokens_pub() else { return Vec::new() };
        let req_start = self.line_index.offset(&self.text, range.start);
        let req_end = self.line_index.offset(&self.text, range.end);
        let overlaps = |a: Range, b: Range| !(a.end < b.start || b.end < a.start);

        // Find the innermost `extend ...` entity in this file overlapping `range`.
        let mut best: Option<(EntityId, usize, usize)> = None;
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let ent = *session.entities.get(eid);
            if ent.file != self.file || ent.kind != EntityKind::Extension {
                continue;
            }
            let sp = node_span(tokens, tree, ent.node);
            if sp.is_empty() || sp.end() < req_start || req_end < sp.start() {
                continue;
            }
            if best.is_none_or(|(_, bs, be)| (sp.end() - sp.start()) < (be - bs)) {
                best = Some((eid, sp.start(), sp.end()));
            }
        }
        let Some((ext, ext_start, _)) = best else { return Vec::new() };
        let Some(Header::Extension { traits, .. }) = session.entities.header(ext) else { return Vec::new() };
        if traits.is_empty() {
            return Vec::new();
        }
        let Some((open, close)) = self.brace_block_after(ext_start) else { return Vec::new() };

        let written: Vec<_> = (0..session.entities.len())
            .map(|i| session.entities.get(EntityId::new(i as i32)))
            .filter(|e| e.owner == Some(ext))
            .filter_map(|e| e.name)
            .collect();

        let (close_line_start, close_indent, member_indent, own_line) = self.block_indent(open, close);
        let mut missing: Vec<(String, String)> = Vec::new();
        let mut trait_names: Vec<String> = Vec::new();
        for &of in traits {
            let Type::Nominal { entity, .. } = session.types.get(of) else { continue };
            let Some(Header::Trait(header)) = session.entities.header(*entity) else { continue };
            let trait_name = session
                .entities
                .get(*entity)
                .name
                .map(|n| session.stores.identifiers().get(n).to_owned())
                .unwrap_or_default();
            let mut added_for_trait = false;
            for requirement in &header.required {
                let name = session.stores.identifiers().get(requirement.name).to_owned();
                if written.contains(&requirement.name) || missing.iter().any(|(n, _)| *n == name) {
                    continue;
                }
                let stub = dark_lang_frontend::types::traits::stub(session, requirement);
                let body = match requirement.kind {
                    dark_lang_frontend::types::traits::ReqKind::AssocType => {
                        format!("{member_indent}{}", stub.replace("<a type>", "_"))
                    }
                    _ => format!(
                        "{member_indent}{} {{\n{member_indent}    {METHOD_BODY}\n{member_indent}}}",
                        stub.trim_end()
                    ),
                };
                missing.push((name, body));
                added_for_trait = true;
            }
            if added_for_trait && !trait_name.is_empty() && !trait_names.contains(&trait_name) {
                trait_names.push(trait_name);
            }
        }
        if missing.is_empty() {
            return Vec::new();
        }

        let body_text = &self.text[open + 1..close];
        let joined = missing.iter().map(|(_, b)| b.as_str()).collect::<Vec<_>>().join("\n\n");
        let edits = if own_line {
            let prefix = if body_text.trim().is_empty() { "" } else { "\n" };
            let p = self.line_index.position(&self.text, close_line_start);
            vec![TextEdit { range: Range::new(p, p), new_text: format!("{prefix}{joined}\n") }]
        } else if body_text.trim().is_empty() {
            // Single-line empty `extend Foo: Bar {}`: expand cleanly across lines.
            let r = Range::new(
                self.line_index.position(&self.text, open + 1),
                self.line_index.position(&self.text, close),
            );
            vec![TextEdit { range: r, new_text: format!("\n{joined}\n{close_indent}") }]
        } else {
            let p = self.line_index.position(&self.text, close);
            vec![TextEdit { range: Range::new(p, p), new_text: format!("\n{joined}\n{close_indent}") }]
        };

        let diag = self.diagnostics.iter().find(|d| {
            overlaps(d.range, range)
                && d.code == Some(NumberOrString::String("E310".to_owned()))
        });
        let title = match trait_names.as_slice() {
            [tr] if missing.len() == 1 => format!("Implement missing member `{}` of `{tr}`", missing[0].0),
            [tr] => format!("Implement missing members of `{tr}`"),
            _ => "Implement all missing trait members".to_owned(),
        };
        vec![self.quickfix(title, diag, edits, true)]
    }

    /// "Add missing match arms" / "Add wildcard arm" for a non-exhaustive `match` (both from `E284` diagnostics
    /// and directly from the enclosing `match` CST node when the scrutinee's enum/bool type is known).
    pub(crate) fn match_arm_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let req_start = self.line_index.offset(&self.text, range.start);
        let req_end = self.line_index.offset(&self.text, range.end);
        let mut out = Vec::new();
        let mut seen_blocks: HashSet<(usize, usize)> = HashSet::new();

        // 1. From any `E284` / "the match leaves out ..." diagnostic whose full `match ... { ... }` block
        //    overlaps the cursor range (the diagnostic span itself only covers the `match` keyword).
        for d in &self.diagnostics {
            let Some(rest) = d.message.strip_prefix("the match leaves out ") else { continue };
            let from = self.line_index.offset(&self.text, d.range.start);
            let Some((open, close)) = self.brace_block_after(from) else { continue };
            if close < req_start || req_end < from {
                continue;
            }
            // Strip any appended concise help suffix ` (...)` so backticks inside help text (e.g. `_`)
            // are never mistaken for missing patterns.
            let list = rest.split(" (").next().unwrap_or(rest);
            let raw_missing: Vec<&str> = list.split('`').skip(1).step_by(2).collect();
            if raw_missing.is_empty() || !seen_blocks.insert((open, close)) {
                continue;
            }
            // Prefer payload-aware patterns from the scrutinee's enum header when available.
            let patterns: Vec<String> = self
                .missing_match_patterns_at(from, from)
                .map(|(pats, _, _)| pats)
                .filter(|pats| !pats.is_empty())
                .unwrap_or_else(|| raw_missing.iter().map(|m| (*m).to_owned()).collect());
            let arms: Vec<String> = patterns.iter().map(|m| format!("{m} => {ARM_BODY},")).collect();
            let title = if patterns.len() > 1 { "Add missing match arms" } else { "Add missing match arm" };
            out.push(self.quickfix(title, Some(d), self.insert_arms(open, close, &arms), true));
            let wildcard = self.insert_arms(open, close, &[format!("_ => {ARM_BODY},")]);
            out.push(self.quickfix("Add wildcard arm `_ => …`", Some(d), wildcard, false));
        }

        // 2. Directly from the enclosing `match` CST node (works even when the diagnostic was capped,
        //    suppressed by another error on the same line, or the cursor is inside a match arm).
        if let Some((patterns, open, close)) = self.missing_match_patterns_at(req_start, req_end)
            && !patterns.is_empty()
            && seen_blocks.insert((open, close))
        {
            let arms: Vec<String> = patterns.iter().map(|m| format!("{m} => {ARM_BODY},")).collect();
            let title = if patterns.len() > 1 { "Add missing match arms" } else { "Add missing match arm" };
            out.push(self.quickfix(title, None, self.insert_arms(open, close, &arms), true));
            let wildcard = self.insert_arms(open, close, &[format!("_ => {ARM_BODY},")]);
            out.push(self.quickfix("Add wildcard arm `_ => …`", None, wildcard, false));
        }

        out
    }

    /// Computes uncovered patterns for the innermost `match` `K::Form` covering `[req_start, req_end]`,
    /// returning `(missing_patterns, open_brace, close_brace)`.
    fn missing_match_patterns_at(&self, req_start: usize, req_end: usize) -> Option<(Vec<String>, usize, usize)> {
        let (tree, tokens) = self.tree_tokens_pub()?;
        let session = &self.frontend.session;
        let side = session.sides.get(&self.file)?;

        // Find the innermost `match` form node covering `[req_start, req_end]`.
        let mut best: Option<(NodeId, usize, usize)> = None;
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::Form {
                continue;
            }
            let sp = node_span(tokens, tree, n);
            if sp.is_empty() || sp.end() < req_start || req_end < sp.start() {
                continue;
            }
            if !self.text.get(sp.start()..sp.end()).is_some_and(|s| s.starts_with("match")) {
                continue;
            }
            if best.is_none_or(|(_, bs, be)| (sp.end() - sp.start()) < (be - bs)) {
                best = Some((n, sp.start(), sp.end()));
            }
        }
        let (match_node, match_start, _) = best?;
        let mut children = tree.nodes(match_node);
        let subject = children.next()?;
        let arms_node = children.next()?;
        let subject_span = node_span(tokens, tree, subject);
        let ty = side
            .contains(subject)
            .then(|| side.ty(subject))
            .flatten()
            .or_else(|| self.expr_type_ending_at(subject_span.end()))?;
        let (open, close) = self.brace_block_after(subject_span.end().max(match_start))?;

        // Collect covered patterns from unguarded arms.
        let mut has_wild = false;
        let mut covered_variants: HashSet<String> = HashSet::new();
        let mut covered_bools = (false, false);
        for arm in tree.nodes(arms_node) {
            let mut ac = tree.nodes(arm);
            let (Some(pat), Some(guard)) = (ac.next(), ac.next()) else { continue };
            if tree.kind(guard) != K::None {
                continue;
            }
            collect_pat_coverage(tree, tokens, pat, &mut has_wild, &mut covered_variants, &mut covered_bools);
        }
        if has_wild {
            return None;
        }

        let missing = match session.types.get(ty) {
            Type::Nominal { entity, .. } => {
                let Header::Enum(h) = session.entities.header(*entity)? else { return None };
                h.variants
                    .iter()
                    .filter_map(|v| {
                        let name = session.stores.identifiers().get(v.name).to_owned();
                        if covered_variants.contains(&name) {
                            return None;
                        }
                        if v.payload.is_empty() {
                            Some(format!(".{name}"))
                        } else {
                            let wilds = vec!["_"; v.payload.len()].join(", ");
                            Some(format!(".{name}({wilds})"))
                        }
                    })
                    .collect()
            }
            Type::Mask { lanes: 1, scalable: false } => {
                let mut m = Vec::new();
                if !covered_bools.0 {
                    m.push("true".to_owned());
                }
                if !covered_bools.1 {
                    m.push("false".to_owned());
                }
                m
            }
            _ => return None,
        };
        Some((missing, open, close))
    }

    /// Computes indentation geometry `(close_line_start, close_indent, inner_indent, close_on_own_line)`
    /// for a `{ ... }` block spanning `(open, close)`.
    fn block_indent(&self, open: usize, close: usize) -> (usize, String, String, bool) {
        let text = &self.text;
        let body = &text[open + 1..close];
        let open_line_start = text[..open].rfind('\n').map_or(0, |i| i + 1);
        let open_indent: String = text[open_line_start..open].chars().take_while(|c| c.is_whitespace()).collect();
        let close_line_start = text[..close].rfind('\n').map_or(0, |i| i + 1);
        let close_indent: String = text[close_line_start..close].chars().take_while(|c| c.is_whitespace()).collect();
        let own_line = text[close_line_start..close].trim().is_empty();
        let base_indent = if own_line { &close_indent } else { &open_indent };
        let inner_indent = body
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .map(|l| l.chars().take_while(|c| c.is_whitespace()).collect::<String>())
            .filter(|ind| ind.len() > base_indent.len())
            .unwrap_or_else(|| format!("{base_indent}    "));
        (close_line_start, base_indent.clone(), inner_indent, own_line)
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
        let (close_line_start, close_indent, arm_indent, own_line) = self.block_indent(open, close);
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
        } else if trimmed.trim().is_empty() {
            // Empty single-line `match x {}`: expand into a clean multi-line block.
            let r = Range::new(
                self.line_index.position(text, open + 1),
                self.line_index.position(text, close),
            );
            let lines: String = arms.iter().map(|a| format!("{arm_indent}{a}\n")).collect();
            edits.push(TextEdit { range: r, new_text: format!("\n{lines}{close_indent}") });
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

/// Walks a match arm's pattern CST node to record wildcards, covered enum variant names, and booleans.
fn collect_pat_coverage(
    tree: &dark_lang_frontend::syntax::Tree,
    tokens: &dark_lang_frontend::syntax::Tokens,
    pat: NodeId,
    has_wild: &mut bool,
    variants: &mut HashSet<String>,
    bools: &mut (bool, bool),
) {
    match tree.kind(pat) {
        K::Wildcard | K::PatBind => {
            *has_wild = true;
        }
        K::Paren => {
            if let Some(inner) = tree.nodes(pat).next() {
                collect_pat_coverage(tree, tokens, inner, has_wild, variants, bools);
            }
        }
        K::PatOr => {
            for alt in tree.nodes(pat) {
                collect_pat_coverage(tree, tokens, alt, has_wild, variants, bools);
            }
        }
        K::PatVariant => {
            let mut nodes = tree.nodes(pat);
            let Some(path) = nodes.next() else { return };
            let name = match tree.kind(path) {
                K::ImplicitMember => tree
                    .tokens(path)
                    .find(|&t| {
                        matches!(
                            tokens.get_kind(t),
                            dark_lang_common::lexer::token::Tok::Identifier
                                | dark_lang_common::lexer::token::Tok::RawIdentifier
                        )
                    })
                    .map(|t| tokens.get_token_text(t).into_owned()),
                K::Member => tree
                    .nodes(path)
                    .nth(1)
                    .and_then(|n| tree.token(n))
                    .map(|t| tokens.get_token_text(t).into_owned()),
                _ => None,
            };
            if let Some(n) = name {
                variants.insert(n);
            }
        }
        K::Bool => {
            if let Some(tok) = tree.token(pat) {
                match tokens.get_token_text(tok).as_ref() {
                    "true" => bools.0 = true,
                    "false" => bools.1 = true,
                    _ => {}
                }
            }
        }
        _ => {}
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
