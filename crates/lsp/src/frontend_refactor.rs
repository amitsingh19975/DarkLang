//! Refactorings offered as code actions: extract variable, inline variable, extract function.
//!
//! Each one only appears when the move is provably safe: expressions are never hoisted out of a short-circuit
//! operand, a loop condition, a match arm, a closure or a `Code` argument; a variable is only inlined when it is
//! never assigned and moving its initializer cannot change evaluation order; a function is only extracted when every
//! captured variable has a known type and nothing escapes the selection (no `return`, no assignment to a capture).

use dark_lang_common::index::Index;
use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{CodeAction, CodeActionKind, CodeActionOrCommand, Position, Range, TextEdit, WorkspaceEdit};

use crate::frontend_doc::{DkAnalysis, node_span};

const EXPR_KINDS: [K; 14] = [
    K::Binary,
    K::Call,
    K::Member,
    K::Index,
    K::Paren,
    K::Prefix,
    K::Postfix,
    K::Int,
    K::Real,
    K::Str,
    K::Char,
    K::Bool,
    K::Array,
    K::StructLit,
];

/// Each node's parent, from one scan of the tree.
fn parents(tree: &Tree) -> Vec<Option<NodeId>> {
    let mut p = vec![None; tree.len()];
    for i in 0..tree.len() {
        let n = NodeId::new(i as i32);
        for c in tree.nodes(n) {
            if let Some(slot) = p.get_mut(c.value() as usize) {
                *slot = Some(n);
            }
        }
    }
    p
}

fn parent_of(parents: &[Option<NodeId>], n: NodeId) -> Option<NodeId> {
    parents.get(n.value() as usize).copied().flatten()
}

/// Leading whitespace of the line holding byte `at`.
fn indent_at(text: &str, at: usize) -> &str {
    let start = text[..at].rfind('\n').map_or(0, |i| i + 1);
    let rest = &text[start..];
    &rest[..rest.len() - rest.trim_start_matches([' ', '\t']).len()]
}

/// Start of the line holding byte `at`, when only whitespace precedes `at` on it.
fn own_line_start(text: &str, at: usize) -> Option<usize> {
    let start = text[..at].rfind('\n').map_or(0, |i| i + 1);
    text[start..at].trim().is_empty().then_some(start)
}

fn is_untyped_literal_expr(tree: &Tree, n: NodeId) -> bool {
    match tree.kind(n) {
        K::Int | K::Real => true,
        K::Paren | K::Prefix | K::Postfix => tree.nodes(n).any(|c| tree.kind(c) != K::None) && tree.nodes(n).all(|c| tree.kind(c) == K::None || is_untyped_literal_expr(tree, c)),
        K::Binary => tree.nodes(n).all(|c| is_untyped_literal_expr(tree, c)),
        _ => false,
    }
}

impl DkAnalysis {
    fn refactor_action(&self, title: String, kind: CodeActionKind, edits: Vec<TextEdit>) -> CodeActionOrCommand {
        let mut changes = std::collections::HashMap::new();
        changes.insert(self.uri.clone(), edits);
        CodeActionOrCommand::CodeAction(CodeAction {
            title,
            kind: Some(kind),
            edit: Some(WorkspaceEdit { changes: Some(changes), ..Default::default() }),
            ..Default::default()
        })
    }

    fn pos(&self, offset: usize) -> Position {
        self.line_index.position(&self.text, offset)
    }

    /// The code actions of this module for the selection (or cursor) `range`.
    pub(crate) fn refactor_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let from = self.line_index.offset(&self.text, range.start);
        let to = self.line_index.offset(&self.text, range.end);
        let mut out = Vec::new();
        if from < to {
            out.extend(self.extract_variable(from, to));
            out.extend(self.extract_function(from, to));
        }
        out.extend(self.inline_variable(from));
        out
    }

    /// `[from, to]` without surrounding whitespace.
    fn trimmed(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let s = self.text.get(from..to)?;
        let lead = s.len() - s.trim_start().len();
        let trail = s.len() - s.trim_end().len();
        (lead + trail < s.len()).then_some((from + lead, to - trail))
    }

    /// The outermost expression node whose span is exactly `[from, to]`.
    fn expression_exactly(&self, tree: &Tree, tokens: &Tokens, parents: &[Option<NodeId>], from: usize, to: usize) -> Option<NodeId> {
        let mut found: Option<NodeId> = None;
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if !EXPR_KINDS.contains(&tree.kind(n)) {
                continue;
            }
            let sp = node_span(tokens, tree, n);
            if sp.start() != from || sp.end() != to {
                continue;
            }
            // Keep the outermost of nodes sharing the span.
            let same_as_parent = parent_of(parents, n)
                .is_some_and(|p| node_span(tokens, tree, p) == sp && EXPR_KINDS.contains(&tree.kind(p)));
            if !same_as_parent {
                found = Some(n);
            }
        }
        found
    }

    /// Whether the call `n` hands (some of) its arguments to a function that takes them as unevaluated `Code`.
    fn call_takes_code(&self, n: NodeId) -> bool {
        let session = &self.frontend.session;
        let Some(side) = session.sides.get(&self.file) else { return true };
        let Resolution::Entity(f) = side.res(n) else { return false };
        match session.entities.header(f) {
            Some(Header::Function(h)) => h.params.iter().any(|p| self.type_name(p.ty).as_deref() == Some("Code")),
            _ => false,
        }
    }

    /// The statement (a direct child of a block) holding `n`, when hoisting `n` before it keeps evaluation the same.
    fn hoist_target(&self, tree: &Tree, tokens: &Tokens, parents: &[Option<NodeId>], n: NodeId) -> Option<NodeId> {
        let mut child = n;
        let mut cur = parent_of(parents, n)?;
        loop {
            let kind = tree.kind(cur);
            if kind == K::Block {
                // `child` is the statement.
                return Some(child);
            }
            match kind {
                K::Binary => {
                    // A right operand of `&&` / `||` is evaluated conditionally.
                    let op = tree.token(cur).map(|t| tokens.get_token_text(t).to_string()).unwrap_or_default();
                    if matches!(op.as_str(), "&&" | "||") && tree.nodes(cur).next() != Some(child) {
                        return None;
                    }
                }
                K::Call => {
                    if self.call_takes_code(cur) {
                        return None;
                    }
                }
                K::Member | K::Index | K::Paren | K::Prefix | K::Postfix | K::Array | K::StructLit | K::FieldInit | K::NamedArg
                | K::Var | K::Assign | K::Return => {}
                K::Form => {
                    // `if cond` / `match scrutinee` evaluate their first operand unconditionally; arms and loops do not.
                    let sp = node_span(tokens, tree, cur);
                    let head = self.text.get(sp.start()..sp.end())?;
                    let first = tree.nodes(cur).next()?;
                    let is_first = first == child;
                    if !(is_first && (head.starts_with("if") || head.starts_with("match"))) {
                        return None;
                    }
                }
                _ => return None,
            }
            child = cur;
            cur = parent_of(parents, cur)?;
        }
    }

    /// A short readable name for the value an expression computes, unique in scope at `at`.
    fn suggest_name(&self, tree: &Tree, tokens: &Tokens, n: NodeId, at: usize) -> String {
        let last_ident = |m: NodeId| -> Option<String> {
            let t = tree.token(m)?;
            let s = tokens.get_token_text(t).to_string();
            s.chars().next().is_some_and(|c| c.is_alphabetic()).then_some(s)
        };
        let base = match tree.kind(n) {
            K::Call => tree.nodes(n).next().and_then(|c| match tree.kind(c) {
                K::Member => tree.nodes(c).nth(1).and_then(last_ident),
                _ => last_ident(c),
            }),
            K::Member => tree.nodes(n).nth(1).and_then(last_ident),
            _ => None,
        }
        .filter(|s| !s.starts_with(char::is_uppercase))
        .unwrap_or_else(|| "value".to_owned());
        let taken = self.names_in_scope_pub(at);
        if !taken.contains(&base) {
            return base;
        }
        (2..)
            .map(|i| format!("{base}{i}"))
            .find(|c| !taken.contains(c))
            .expect("an unused name exists")
    }

    /// Extract variable: `name := <selection>` before the statement, the selection replaced by `name`.
    fn extract_variable(&self, from: usize, to: usize) -> Option<CodeActionOrCommand> {
        let (from, to) = self.trimmed(from, to)?;
        let (tree, tokens) = self.tree_tokens_pub()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        let parents = parents(tree);
        let n = self.expression_exactly(tree, tokens, &parents, from, to)?;
        let stmt = self.hoist_target(tree, tokens, &parents, n)?;
        let stmt_sp = node_span(tokens, tree, stmt);
        // A statement that *is* the expression gains nothing; one sharing its line cannot take a line above it.
        if stmt_sp.start() == from && stmt_sp.end() == to {
            return None;
        }
        let line = own_line_start(&self.text, stmt_sp.start())?;
        let indent = indent_at(&self.text, stmt_sp.start());
        let name = self.suggest_name(tree, tokens, n, from);
        // An all-literal expression would default to `isize`: keep the type it has here.
        let annotation = (is_untyped_literal_expr(tree, n))
            .then(|| side.ty(n).filter(|t| !self.frontend.session.types.is_open(*t)).and_then(|t| self.type_name(t)))
            .flatten()
            .map(|t| format!(": {t} ="))
            .unwrap_or_else(|| " :=".to_owned());
        let expr = &self.text[from..to];
        let insert = TextEdit {
            range: Range::new(self.pos(line), self.pos(line)),
            new_text: format!("{indent}{name}{annotation} {expr}\n"),
        };
        let replace = TextEdit { range: Range::new(self.pos(from), self.pos(to)), new_text: name.clone() };
        Some(self.refactor_action(format!("Extract into variable `{name}`"), CodeActionKind::REFACTOR_EXTRACT, vec![insert, replace]))
    }

    /// Inline variable: replace the uses of `name := init` with `init` and drop the declaration.
    fn inline_variable(&self, at: usize) -> Option<CodeActionOrCommand> {
        let (tree, tokens) = self.tree_tokens_pub()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        let Resolution::Local(decl) = self.resolution_at(at)?.res else { return None };
        if tree.kind(decl) != K::Var {
            return None;
        }
        let kids: Vec<NodeId> = tree.nodes(decl).collect();
        let (name_node, annotation, init) = (*kids.get(1)?, *kids.get(2)?, *kids.get(3)?);
        if tree.kind(name_node) != K::Name || tree.kind(init) == K::None {
            return None;
        }
        let parents = parents(tree);
        let decl_sp = node_span(tokens, tree, decl);
        let init_sp = node_span(tokens, tree, init);
        let init_text = self.text.get(init_sp.start()..init_sp.end())?;
        // A typed declaration whose literal takes its type from the annotation would change type when inlined.
        if tree.kind(annotation) != K::None && is_untyped_literal_expr(tree, init) {
            return None;
        }
        // The uses, and whether any is a write.
        let mut uses: Vec<NodeId> = Vec::new();
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) == K::Name && side.contains(n) && side.res(n) == Resolution::Local(decl) && n != name_node {
                let sp = node_span(tokens, tree, n);
                if sp.start() == node_span(tokens, tree, name_node).start() {
                    continue;
                }
                let p = parent_of(&parents, n)?;
                let writes = (tree.kind(p) == K::Assign && tree.nodes(p).next() == Some(n)) || tree.kind(p) == K::Prefix;
                if writes {
                    return None;
                }
                uses.push(n);
            }
        }
        if uses.is_empty() {
            return None;
        }
        // Moving the initializer must not change what it computes or when.
        let simple = self.is_simple_pure(tree, tokens, init, &parents);
        if !simple {
            if uses.len() != 1 {
                return None;
            }
            // Only into the very next statement of the same block.
            let block = parent_of(&parents, decl)?;
            let siblings: Vec<NodeId> = tree.nodes(block).collect();
            let next = *siblings.get(siblings.iter().position(|s| *s == decl)? + 1)?;
            let next_sp = node_span(tokens, tree, next);
            let use_sp = node_span(tokens, tree, uses[0]);
            if use_sp.start() < next_sp.start() || use_sp.end() > next_sp.end() {
                return None;
            }
        }
        let needs_parens = matches!(tree.kind(init), K::Binary | K::Prefix | K::Postfix | K::Form | K::Closure);
        let mut edits: Vec<TextEdit> = Vec::new();
        for &u in &uses {
            let usp = node_span(tokens, tree, u);
            let parent = parent_of(&parents, u)?;
            let safe_context = matches!(tree.kind(parent), K::Var | K::Return | K::Paren | K::Assign | K::NamedArg | K::Block)
                || (tree.kind(parent) == K::Call && tree.nodes(parent).next() != Some(u));
            let text = if needs_parens && !safe_context { format!("({init_text})") } else { init_text.to_owned() };
            edits.push(TextEdit { range: Range::new(self.pos(usp.start()), self.pos(usp.end())), new_text: text });
        }
        // Drop the declaration with its line.
        let line = own_line_start(&self.text, decl_sp.start())?;
        let after = self.text[decl_sp.end()..].find('\n').map_or(self.text.len(), |i| decl_sp.end() + i + 1);
        if !self.text[decl_sp.end()..after].trim().is_empty() {
            return None;
        }
        edits.push(TextEdit { range: Range::new(self.pos(line), self.pos(after)), new_text: String::new() });
        let name = &self.text[node_span(tokens, tree, name_node).start()..node_span(tokens, tree, name_node).end()];
        let title = if uses.len() == 1 { format!("Inline variable `{name}`") } else { format!("Inline variable `{name}` ({} uses)", uses.len()) };
        Some(self.refactor_action(title, CodeActionKind::REFACTOR_INLINE, edits))
    }

    /// A literal, or a chain of names/fields of variables that are never assigned: free to evaluate anywhere,
    /// any number of times.
    fn is_simple_pure(&self, tree: &Tree, tokens: &Tokens, n: NodeId, parents: &[Option<NodeId>]) -> bool {
        let Some(side) = self.frontend.session.sides.get(&self.file) else { return false };
        match tree.kind(n) {
            K::Int | K::Real | K::Str | K::Char | K::Bool => true,
            K::Paren => tree.nodes(n).all(|c| tree.kind(c) == K::None || self.is_simple_pure(tree, tokens, c, parents)),
            K::Member => tree.nodes(n).next().is_some_and(|b| self.is_simple_pure(tree, tokens, b, parents)),
            K::Name => match side.res(n) {
                Resolution::Local(d) => !self.is_assigned(tree, tokens, d, parents),
                Resolution::Param(_) | Resolution::Entity(_) => true,
                Resolution::None => false,
            },
            _ => false,
        }
    }

    /// Whether the local `decl` is the target of an assignment (or taken by `&`) anywhere.
    fn is_assigned(&self, tree: &Tree, _tokens: &Tokens, decl: NodeId, parents: &[Option<NodeId>]) -> bool {
        let Some(side) = self.frontend.session.sides.get(&self.file) else { return true };
        (0..tree.len()).any(|i| {
            let n = NodeId::new(i as i32);
            tree.kind(n) == K::Name
                && side.contains(n)
                && side.res(n) == Resolution::Local(decl)
                && parent_of(parents, n)
                    .is_some_and(|p| (tree.kind(p) == K::Assign && tree.nodes(p).next() == Some(n)) || tree.kind(p) == K::Prefix)
        })
    }

    /// Extract function: the selected expression, or whole consecutive statements, become a new function that
    /// takes the variables they use as parameters. Offered only when the captures' types are known and nothing
    /// escapes (no `return`/`break`/`continue`, no assignment to a capture, no local used after the selection).
    fn extract_function(&self, from: usize, to: usize) -> Option<CodeActionOrCommand> {
        let (from, to) = self.trimmed(from, to)?;
        let (tree, tokens) = self.tree_tokens_pub()?;
        let session = &self.frontend.session;
        let side = session.sides.get(&self.file)?;
        let parents = parents(tree);
        let owner = self.enclosing_entity_at_offset(from)?;
        let oent = *session.entities.get(owner);
        // Free functions only: a new member of an `extend` would need a receiver.
        if !matches!(oent.kind, EntityKind::Function(_)) || oent.owner.is_some() {
            return None;
        }
        let Some(Header::Function(header)) = session.entities.header(owner) else { return None };
        let owner_sp = node_span(tokens, tree, oent.node);

        // What is selected: one expression, or a run of whole statements of one block.
        let expr = self.expression_exactly(tree, tokens, &parents, from, to);
        let stmts: Option<(Vec<NodeId>, Span)> = if expr.is_some() {
            None
        } else {
            (0..tree.len()).find_map(|i| {
                let b = NodeId::new(i as i32);
                if tree.kind(b) != K::Block {
                    return None;
                }
                let kids: Vec<NodeId> = tree.nodes(b).filter(|k| tree.kind(*k) != K::None).collect();
                let first = kids.iter().position(|k| node_span(tokens, tree, *k).start() == from)?;
                let last = kids.iter().position(|k| node_span(tokens, tree, *k).end() == to)?;
                (first <= last).then(|| (kids[first..=last].to_vec(), Span::new(from, to)))
            })
        };
        if expr.is_none() && stmts.is_none() {
            return None;
        }
        if let Some(e) = expr {
            // Not out of a short-circuit operand or a `Code` argument; it must lie in a function body.
            self.hoist_target(tree, tokens, &parents, e)?;
        }
        let inside = |sp: Span| sp.start() >= from && sp.end() <= to;

        // Walk the selection: captures, escapes, declarations.
        let mut captures: Vec<(String, String)> = Vec::new(); // (name, type)
        let mut declared_inside: Vec<NodeId> = Vec::new();
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            let sp = node_span(tokens, tree, n);
            if sp.is_empty() || !inside(sp) {
                continue;
            }
            match tree.kind(n) {
                K::Return | K::Break | K::Continue | K::Defer | K::Closure | K::MoveClosure | K::Fn => return None,
                K::Postfix if tree.token(n).is_some_and(|t| tokens.get_token_text(t) == "?") => return None,
                K::Var | K::PatBind => declared_inside.push(n),
                K::Name if side.contains(n) => {
                    let name = self.text.get(sp.start()..sp.end())?.to_owned();
                    let (decl_outside, ty) = match side.res(n) {
                        Resolution::Local(d) => {
                            if tree.kind(d) != K::Var && tree.kind(d) != K::PatBind && !matches!(tree.kind(d), K::Param | K::VariadicParam) {
                                continue;
                            }
                            let dsp = Self::decl_name_span(tokens, tree, d)?;
                            (!inside(dsp), self.decl_type_for_members(d).and_then(|t| self.type_name(t)))
                        }
                        Resolution::Param(i) => (true, header.params.get(i as usize).and_then(|p| self.type_name(p.ty))),
                        _ => continue,
                    };
                    if !decl_outside {
                        continue;
                    }
                    // Written to, or taken by reference: the new function would need `inout`.
                    let p = parent_of(&parents, n)?;
                    if (tree.kind(p) == K::Assign && tree.nodes(p).next() == Some(n)) || tree.kind(p) == K::Prefix {
                        return None;
                    }
                    let ty = ty?;
                    if !captures.iter().any(|(c, _)| *c == name) {
                        captures.push((name, ty));
                    }
                }
                _ => {}
            }
        }
        // A local declared in the selection must not be used after it.
        for d in &declared_inside {
            for i in 0..tree.len() {
                let n = NodeId::new(i as i32);
                if tree.kind(n) == K::Name
                    && side.contains(n)
                    && side.res(n) == Resolution::Local(*d)
                    && !inside(node_span(tokens, tree, n))
                {
                    return None;
                }
            }
        }

        // Result type: an expression's own type; statements produce nothing.
        let result = match expr {
            Some(e) => {
                let t = side.ty(e).filter(|t| !session.types.is_open(*t))?;
                Some(self.type_name(t)?)
            }
            None => None,
        };
        let taken: Vec<String> = (0..session.entities.len())
            .filter_map(|r| {
                let e = *session.entities.get(dark_lang_frontend::ids::EntityId::new(r as i32));
                (e.file == self.file).then(|| e.name.map(|n| session.stores.identifiers().get(n).to_owned())).flatten()
            })
            .collect();
        let name = (1..)
            .map(|i| if i == 1 { "extracted".to_owned() } else { format!("extracted{i}") })
            .find(|c| !taken.contains(c))
            .expect("an unused name exists");
        let params = captures.iter().map(|(n, t)| format!("{n}: {t}")).collect::<Vec<_>>().join(", ");
        let args = captures.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ");
        let ret = result.as_ref().map(|r| format!(" -> {r}")).unwrap_or_default();
        let selected = &self.text[from..to];
        let function = match expr {
            Some(_) => format!("{name} :: fn({params}){ret} = {selected}\n"),
            None => {
                // Re-indent the statements into a block body.
                let base = indent_at(&self.text, from).to_owned();
                let body: String = selected
                    .lines()
                    .map(|l| {
                        let l = l.strip_prefix(base.as_str()).unwrap_or(l.trim_start());
                        if l.trim().is_empty() { "\n".to_owned() } else { format!("    {l}\n") }
                    })
                    .collect();
                format!("{name} :: fn({params}) {{\n{body}}}\n")
            }
        };
        let call = format!("{name}({args})");
        let end_of_owner = owner_sp.end();
        let after = self.text[end_of_owner..].find('\n').map_or(self.text.len(), |i| end_of_owner + i + 1);
        let insert = TextEdit {
            range: Range::new(self.pos(after), self.pos(after)),
            new_text: format!("\n{function}"),
        };
        let replace = TextEdit { range: Range::new(self.pos(from), self.pos(to)), new_text: call };
        Some(self.refactor_action(format!("Extract into function `{name}`"), CodeActionKind::REFACTOR_EXTRACT, vec![replace, insert]))
    }
}
