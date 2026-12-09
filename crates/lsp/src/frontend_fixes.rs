//! Quick fixes for common call and type errors, derived from the compiler's diagnostics and the syntax tree:
//! a missing argument, a misspelled method, a numeric literal of the wrong type, a private member.

use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::syntax::{NodeId, NodeKind as K};
use lsp_types::{CodeAction, CodeActionKind, CodeActionOrCommand, Diagnostic, Range, TextEdit, WorkspaceEdit};

use crate::frontend_doc::{DkAnalysis, node_span};

const INT_TYPES: [&str; 12] = ["i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize"];

fn is_numeric(ty: &str) -> bool {
    INT_TYPES.contains(&ty) || matches!(ty, "f32" | "f64")
}

/// Splits `a: i32, b: Vec(i32) = x` at the commas outside brackets.
fn split_top_level(params: &str) -> Vec<&str> {
    let (mut depth, mut start, mut out) = (0i32, 0usize, Vec::new());
    for (i, c) in params.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(params[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = params[start..].trim();
    if !last.is_empty() {
        out.push(last);
    }
    out
}

/// The written type of parameter `name` in a signature like `add :: fn(a: i32, b: f64) -> i32`.
fn param_type_in_signature<'a>(sig: &'a str, name: &str) -> Option<&'a str> {
    let open = sig.find("fn(")? + 2;
    let mut depth = 0i32;
    let mut close = None;
    for (i, c) in sig[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let params = &sig[open + 1..close?];
    split_top_level(params).into_iter().find_map(|p| {
        let (n, ty) = p.split_once(':')?;
        let n = n.trim().rsplit(' ').next()?;
        (n == name).then(|| ty.split('=').next().unwrap_or(ty).trim())
    })
}

impl DkAnalysis {
    /// The innermost node of `kind` whose span contains `[from, to]`.
    fn node_covering(&self, kind: K, from: usize, to: usize) -> Option<(NodeId, Span)> {
        let (tree, tokens) = self.tree_tokens_pub()?;
        let mut best: Option<(NodeId, Span)> = None;
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != kind {
                continue;
            }
            let sp = node_span(tokens, tree, n);
            if sp.start() <= from
                && to <= sp.end()
                && best.is_none_or(|(_, b)| sp.end() - sp.start() < b.end() - b.start())
            {
                best = Some((n, sp));
            }
        }
        best
    }

    fn diagnostics_in(&self, range: Range) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics
            .iter()
            .filter(move |d| !(d.range.end < range.start || range.end < d.range.start))
    }

    /// All the fixes of this module for the diagnostics under `range`.
    pub(crate) fn call_and_type_fix_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let mut out = Vec::new();
        for d in self.diagnostics_in(range) {
            out.extend(self.missing_argument_fix(d));
            out.extend(self.misspelled_method_fix(d));
            out.extend(self.numeric_literal_fix(d));
            out.extend(self.private_member_fix(d));
        }
        out
    }

    /// `the call expects an argument for `b` (it is declared `add :: fn(a: i32, b: i32) -> i32`)`: append one.
    fn missing_argument_fix(&self, d: &Diagnostic) -> Option<CodeActionOrCommand> {
        let rest = d.message.strip_prefix("the call expects an argument for `")?;
        let (param, rest) = rest.split_once('`')?;
        let sig = rest.split('`').nth(1)?;
        let from = self.line_index.offset(&self.text, d.range.start);
        let to = self.line_index.offset(&self.text, d.range.end);
        let (_, call) = self.node_covering(K::Call, from, to)?;
        let close = call.end().checked_sub(1).filter(|&c| self.text.as_bytes().get(c) == Some(&b')'))?;
        // Text between the call's `(` and `)`: decides whether a separator is needed.
        let open = call.start() + self.text[call.start()..close].find('(')?;
        let has_args = !self.text[open + 1..close].trim().is_empty();
        let in_scope = self.names_in_scope_pub(from).iter().any(|n| n == param);
        let ty = param_type_in_signature(sig, param).unwrap_or("");
        let placeholder = if in_scope {
            param.to_owned()
        } else if INT_TYPES.contains(&ty) {
            "0".to_owned()
        } else if matches!(ty, "f32" | "f64") {
            "0.0".to_owned()
        } else if ty == "bool" {
            "false".to_owned()
        } else if ty == "str" {
            "\"\"".to_owned()
        } else {
            param.to_owned()
        };
        let at = self.line_index.position(&self.text, close);
        let text = if has_args { format!(", {placeholder}") } else { placeholder };
        Some(self.quickfix(format!("Add missing argument `{param}`"), Some(d), vec![TextEdit { range: Range::new(at, at), new_text: text }], true))
    }

    /// `no `.sizee` takes Box ..`: a method of the receiver's type with a similar name.
    fn misspelled_method_fix(&self, d: &Diagnostic) -> Vec<CodeActionOrCommand> {
        let Some(name) = d.message.strip_prefix("no `.").and_then(|r| r.split('`').next()) else { return Vec::new() };
        let from = self.line_index.offset(&self.text, d.range.start);
        let to = self.line_index.offset(&self.text, d.range.end);
        let Some((tree, tokens)) = self.tree_tokens_pub() else { return Vec::new() };
        let Some(side) = self.frontend.session.sides.get(&self.file) else { return Vec::new() };
        // The `recv.name` inside the diagnostic's range.
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::Member {
                continue;
            }
            let (Some(recv), Some(nm)) = (tree.nodes(n).next(), tree.nodes(n).nth(1)) else { continue };
            let Some(tok) = tree.token(nm) else { continue };
            let start = tokens.get_token_offset(tok) as usize;
            if tokens.get_token_text(tok) != name || start < from || start > to {
                continue;
            }
            let recv_end = node_span(tokens, tree, recv).end();
            let ty = match side.contains(recv).then(|| side.res(recv)) {
                Some(Resolution::Local(decl)) => self.decl_type_for_members(decl),
                _ => None,
            }
            .or_else(|| self.expr_type_ending_at(recv_end));
            let Some(ty) = ty else { return Vec::new() };
            let limit = if name.chars().count() >= 4 { 2 } else { 1 };
            let mut near: Vec<(usize, String)> = self
                .extension_members_for(ty)
                .into_iter()
                .filter(|(n, m)| n != name && self.takes_self(*m))
                .filter_map(|(n, _)| {
                    let dist = crate::frontend_import::edit_distance(name, &n);
                    (dist <= limit).then_some((dist, n))
                })
                .collect();
            near.sort();
            near.dedup();
            let span = Span::new(start, start + name.len());
            return near
                .into_iter()
                .take(3)
                .map(|(_, cand)| {
                    let edit = TextEdit { range: self.line_index.range(&self.text, span), new_text: cand.clone() };
                    self.quickfix(format!("Change to `.{cand}`"), Some(d), vec![edit], true)
                })
                .collect();
        }
        Vec::new()
    }

    /// `expected i32, found i64` on a suffixed literal, or `found isize` on a local initialized with an
    /// unsuffixed one: give the literal the expected numeric type.
    fn numeric_literal_fix(&self, d: &Diagnostic) -> Vec<CodeActionOrCommand> {
        let Some(rest) = d.message.strip_prefix("expected ") else { return Vec::new() };
        let Some((expected, found)) = rest.split_once(", found ") else { return Vec::new() };
        let (expected, found) = (expected.trim(), found.trim());
        if !is_numeric(expected) || !is_numeric(found) || expected == found {
            return Vec::new();
        }
        let from = self.line_index.offset(&self.text, d.range.start);
        let to = self.line_index.offset(&self.text, d.range.end);
        let Some(shown) = self.text.get(from..to) else { return Vec::new() };
        let is_float = |t: &str| t.starts_with('f');
        let compatible = is_float(expected) == is_float(found);
        let edit = |range: Range, text: String| {
            self.quickfix(format!("Make the literal `{expected}`"), Some(d), vec![TextEdit { range, new_text: text }], true)
        };
        // `5i64` where an `i32` is expected: swap the suffix.
        if let Some(digits) = shown.strip_suffix(found)
            && !digits.is_empty()
            && digits.chars().all(|c| c.is_ascii_digit() || c == '_' || c == '.')
            && compatible
        {
            return vec![edit(d.range, format!("{digits}{expected}"))];
        }
        // `cnt := 2` (a default `isize`) used where an `i32` is expected: suffix the declaration's literal.
        let Some((tree, tokens)) = self.tree_tokens_pub() else { return Vec::new() };
        let Some(side) = self.frontend.session.sides.get(&self.file) else { return Vec::new() };
        if found != "isize" && found != "f64" || !shown.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Vec::new();
        }
        let Some((name_node, _)) = self.node_covering(K::Name, from, to) else { return Vec::new() };
        let Resolution::Local(decl) = side.res(name_node) else { return Vec::new() };
        let Some(init) = (tree.kind(decl) == K::Var).then(|| tree.nodes(decl).nth(3)).flatten() else {
            return Vec::new();
        };
        let lit = node_span(tokens, tree, init);
        let Some(lit_text) = self.text.get(lit.start()..lit.end()) else { return Vec::new() };
        let plain_int = tree.kind(init) == K::Int && lit_text.bytes().all(|b| b.is_ascii_digit() || b == b'_');
        let plain_real = tree.kind(init) == K::Real && !lit_text.bytes().any(|b| b.is_ascii_alphabetic());
        if !((plain_int && !is_float(expected)) || (plain_real && is_float(expected))) {
            return Vec::new();
        }
        let at = self.line_index.position(&self.text, lit.end());
        vec![self.quickfix(
            format!("Make `{shown}`'s literal `{expected}`"),
            Some(d),
            vec![TextEdit { range: Range::new(at, at), new_text: expected.to_owned() }],
            true,
        )]
    }

    /// `field `secret` of `Box` is private to its file`: offer to drop the `@private(..)` on its declaration,
    /// which may be in another file.
    fn private_member_fix(&self, d: &Diagnostic) -> Option<CodeActionOrCommand> {
        let rest = d.message.strip_prefix("field `").or_else(|| d.message.strip_prefix("method `"))?;
        let (name, rest) = rest.split_once('`')?;
        if !rest.contains("is private") {
            return None;
        }
        let from = self.line_index.offset(&self.text, d.range.start);
        let (link, _) = self.field_link_at(from)?;
        let dark_lang_frontend::doc::ResolvedLink::Field { owner, index } = link else { return None };
        let session = &self.frontend.session;
        let ent = *session.entities.get(owner);
        let src = session.sources.get(ent.file);
        let (tree, tokens) = (src.tree.get()?, src.lexed.get()?);
        let body = tree.nodes(ent.node).nth(3)?;
        let decl = tree
            .nodes(body)
            .filter(|&c| matches!(tree.kind(c), K::Field | K::CtField | K::UsingField))
            .nth(index)?;
        let decl_sp = node_span(tokens, tree, decl);
        let name_sp = Self::decl_name_span(tokens, tree, decl)?;
        let source = src.text.source();
        let head = source.get(decl_sp.start()..name_sp.start())?;
        let at = head.find("@private(")?;
        let close = at + head[at..].find(')')? + 1;
        // Remove the attribute and the whitespace after it.
        let after = head[close..].len() - head[close..].trim_start().len();
        let span = Span::new(decl_sp.start() + at, decl_sp.start() + close + after);
        let loc = self.location_for_file_span(ent.file, span)?;
        let mut changes = std::collections::HashMap::new();
        changes.insert(loc.uri, vec![TextEdit { range: loc.range, new_text: String::new() }]);
        Some(CodeActionOrCommand::CodeAction(CodeAction {
            title: format!("Make `{name}` public (remove its `@private(..)`)"),
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: Some(vec![d.clone()]),
            edit: Some(WorkspaceEdit { changes: Some(changes), ..Default::default() }),
            is_preferred: Some(false),
            ..Default::default()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{param_type_in_signature, split_top_level};

    #[test]
    fn reads_parameter_types_from_a_signature() {
        let sig = "add :: fn(a: i32, b: Vec(i32), c: f64 = 1.0) -> i32";
        assert_eq!(param_type_in_signature(sig, "b"), Some("Vec(i32)"));
        assert_eq!(param_type_in_signature(sig, "c"), Some("f64"));
        assert_eq!(param_type_in_signature(sig, "z"), None);
        assert_eq!(split_top_level("a: (i32, i32), b: i32"), ["a: (i32, i32)", "b: i32"]);
    }
}
