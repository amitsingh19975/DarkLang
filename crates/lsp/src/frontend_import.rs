//! Fixes that bring a missing name into scope: "did you mean" for misspelled names, and "add `use`" /
//! auto-import for items of the standard library that the file has not imported yet.

use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::units::entity::{EntityKind, Visibility};
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, CompletionItem, CompletionItemKind, Diagnostic, Range, TextEdit,
    WorkspaceEdit,
};

use crate::frontend_doc::DkAnalysis;

/// A public item of a library module that this file could import.
pub(crate) struct ImportCandidate {
    pub name: String,
    pub entity: EntityId,
    /// Full module path, e.g. `std.core.option`.
    pub module: String,
}

/// Edit distance counting a swapped pair of neighbours as one edit (`coutn` -> `count`).
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut rows: Vec<Vec<usize>> = vec![(0..=b.len()).collect()];
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let mut d = (rows[i][j] + usize::from(ca != cb)).min(rows[i][j + 1] + 1).min(cur[j] + 1);
            if i > 0 && j > 0 && *ca == b[j - 1] && a[i - 1] == *cb {
                d = d.min(rows[i - 1][j - 1] + 1);
            }
            cur.push(d);
        }
        rows.push(cur);
    }
    rows[a.len()][b.len()]
}

impl DkAnalysis {
    /// Public top-level items of the `std` modules that are not already nameable in this file.
    pub(crate) fn import_candidates(&self) -> Vec<ImportCandidate> {
        let session = &self.frontend.session;
        let mut out = Vec::new();
        let uses = use_statements(&self.text);
        // The prelude is imported into every file by the compiler: never suggest importing its names.
        let prelude_names: std::collections::HashSet<_> = session
            .sources
            .package_named("std")
            .and_then(|pkg| session.sources.module(pkg, "prelude"))
            .and_then(|f| session.sources.get(f).scope.get())
            .map(|sc| sc.names().collect())
            .unwrap_or_default();
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            let Some(name_id) = e.name else { continue };
            if e.owner.is_some()
                || e.file == self.file
                || e.visibility != Visibility::Public
                || !matches!(
                    e.kind,
                    EntityKind::Function(_)
                        | EntityKind::Struct
                        | EntityKind::Enum
                        | EntityKind::Union
                        | EntityKind::Trait
                        | EntityKind::Constant
                )
            {
                continue;
            }
            let sf = session.sources.get(e.file);
            let pkg = session.sources.package_name(sf.package);
            if pkg != "std" || sf.module.is_empty() || sf.module.contains("raw") {
                continue;
            }
            let name = session.stores.identifiers().get(name_id);
            // Already nameable under that name (imported, declared, prelude): nothing to add.
            if name.starts_with('_')
                || prelude_names.contains(&name_id)
                || uses.iter().any(|u| u.names.iter().any(|n| *n == name))
                || !self.lookup_visible_entities(name_id).is_empty()
            {
                continue;
            }
            out.push(ImportCandidate { name: name.to_owned(), entity: eid, module: format!("{pkg}.{}", sf.module) });
        }
        out
    }

    /// The edit that makes `module.name` nameable: extends an existing `use module.{ .. }` (on one line or several) or
    /// adds a line after the last top-level `use` (or after the file's `//!` header). Read from the text as it is now, so
    /// that an analysis a keystroke behind never writes the same import twice: none when the file already imports `name`.
    pub(crate) fn import_edit(&self, module: &str, name: &str) -> Option<TextEdit> {
        let uses = use_statements(&self.text);
        if uses.iter().any(|u| u.names.iter().any(|n| *n == name)) {
            return None;
        }
        if let Some(close) = uses.iter().find(|u| u.module == module).and_then(|u| u.close) {
            // after the last item (or the `{`), before the white space that leads to the `}`
            let at = self.text[..close].trim_end().len();
            let new_text = match self.text[..at].chars().next_back() {
                Some('{') | Some(',') => format!(" {name}"),
                _ => format!(", {name}"),
            };
            let position = self.line_index.position(&self.text, at);
            return Some(TextEdit { range: Range::new(position, position), new_text });
        }
        let lines: Vec<&str> = self.text.split('\n').collect();
        // Anchor: after the last top-level `use` of the leading import block, else after the `//!` header.
        let (mut last_use, mut header_end) = (None, 0usize);
        for (i, l) in lines.iter().enumerate() {
            let t = l.trim_start();
            if t.starts_with("use ") {
                last_use = Some(i);
            } else if t.starts_with("//!") {
                if last_use.is_none() {
                    header_end = i + 1;
                }
            } else if !(t.is_empty() || t.starts_with("//")) {
                break;
            }
        }
        let (line, text) = match last_use {
            Some(i) => (i + 1, format!("use {module}.{{ {name} }}\n")),
            None => {
                let mut at = header_end;
                while lines.get(at).is_some_and(|l| l.trim().is_empty()) {
                    at += 1;
                }
                (at, format!("use {module}.{{ {name} }}\n\n"))
            }
        };
        Some(TextEdit {
            range: Range::new(lsp_types::Position::new(line as u32, 0), lsp_types::Position::new(line as u32, 0)),
            new_text: text,
        })
    }

    /// Names visible at `offset` (locals of the enclosing function, this file's items, imports) for "did you mean".
    pub(crate) fn names_in_scope_pub(&self, offset: usize) -> Vec<String> {
        self.names_in_scope(offset)
    }

    fn names_in_scope(&self, offset: usize) -> Vec<String> {
        let session = &self.frontend.session;
        let ids = session.stores.identifiers();
        let mut names: Vec<String> = Vec::new();
        // Locals and parameters declared inside the enclosing function.
        if let Some((tree, tokens)) = self.tree_tokens_pub()
            && let Some(owner) = self.enclosing_entity_at_offset(offset)
        {
            let osp = crate::frontend_doc::node_span(tokens, tree, session.entities.get(owner).node);
            for d in &tree.decls {
                let sp = crate::frontend_doc::node_span(tokens, tree, d.node);
                if sp.start() >= osp.start() && sp.end() <= osp.end() {
                    names.push(ids.get(d.name).to_owned());
                }
            }
        }
        // This file's items and imports, then the preludes.
        if let Some(scope) = session.sources.get(self.file).scope.get() {
            names.extend(scope.names().map(|id| ids.get(id).to_owned()));
            for &p in scope.preludes() {
                if let Some(ps) = session.sources.get(p).scope.get() {
                    names.extend(ps.names().map(|id| ids.get(id).to_owned()));
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }

    /// Code actions for unresolved-name diagnostics (`no <name> here`) overlapping `range`.
    pub(crate) fn name_fix_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let overlaps = |a: Range, b: Range| !(a.end < b.start || b.end < a.start);
        let mut out = Vec::new();
        for d in self.diagnostics.iter().filter(|d| overlaps(d.range, range)) {
            let Some(name) = unresolved_name(d) else { continue };
            let from = self.line_index.offset(&self.text, d.range.start);
            let to = self.line_index.offset(&self.text, d.range.end);
            if self.text.get(from..to) != Some(name) {
                continue;
            }
            // 1. Misspelling of something in scope.
            let limit = if name.chars().count() >= 4 { 2 } else { 1 };
            let mut near: Vec<(usize, String)> = self
                .names_in_scope(from)
                .into_iter()
                .filter(|c| c != name)
                .filter_map(|c| {
                    let dist = edit_distance(name, &c);
                    (dist <= limit).then_some((dist, c))
                })
                .collect();
            near.sort();
            for (_, cand) in near.into_iter().take(3) {
                out.push(self.fix_action(
                    format!("Change to `{cand}`"),
                    d,
                    vec![TextEdit { range: d.range, new_text: cand }],
                    true,
                ));
            }
            // 2. A library item of that name that is not imported yet.
            let mut imports: Vec<ImportCandidate> =
                self.import_candidates().into_iter().filter(|c| c.name == name).collect();
            imports.sort_by(|a, b| a.module.len().cmp(&b.module.len()).then(a.module.cmp(&b.module)));
            for c in imports.into_iter().take(4) {
                let title = format!("Import `{}` from `{}`", c.name, c.module);
                // a name used twice is two diagnostics and one import
                if out.iter().any(|a| matches!(a, CodeActionOrCommand::CodeAction(a) if a.title == title)) {
                    continue;
                }
                let Some(edit) = self.import_edit(&c.module, &c.name) else { continue };
                out.push(self.fix_action(title, d, vec![edit], false));
            }
        }
        out
    }

    fn fix_action(&self, title: String, d: &Diagnostic, edits: Vec<TextEdit>, preferred: bool) -> CodeActionOrCommand {
        let mut changes = std::collections::HashMap::new();
        changes.insert(self.uri.clone(), edits);
        CodeActionOrCommand::CodeAction(CodeAction {
            title,
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: Some(vec![d.clone()]),
            edit: Some(WorkspaceEdit { changes: Some(changes), ..Default::default() }),
            is_preferred: Some(preferred),
            ..Default::default()
        })
    }

    /// Completion items for not-yet-imported library names matching `prefix`, each carrying its `use` edit.
    pub(crate) fn auto_import_items(&self, prefix: &str) -> Vec<CompletionItem> {
        if prefix.is_empty() {
            return Vec::new();
        }
        let lower = prefix.to_lowercase();
        let mut seen = std::collections::HashSet::new();
        self.import_candidates()
            .into_iter()
            .filter(|c| c.name.to_lowercase().starts_with(&lower) && seen.insert((c.name.clone(), c.module.clone())))
            .filter_map(|c| Some((self.import_edit(&c.module, &c.name)?, c)))
            .map(|(edit, c)| CompletionItem {
                label: c.name.clone(),
                kind: Some(match self.frontend.session.entities.get(c.entity).kind {
                    EntityKind::Function(_) => CompletionItemKind::FUNCTION,
                    EntityKind::Constant => CompletionItemKind::CONSTANT,
                    EntityKind::Enum => CompletionItemKind::ENUM,
                    EntityKind::Trait => CompletionItemKind::INTERFACE,
                    _ => CompletionItemKind::STRUCT,
                }),
                detail: Some(format!("auto-import {}", c.module)),
                sort_text: Some(format!("~{}", c.name)),
                additional_text_edits: Some(vec![edit]),
                ..Default::default()
            })
            .collect()
    }
}

/// A `use` statement as written: its module path, the names in its braces, and where the braces close.
struct UseStatement<'a> {
    module: &'a str,
    names: Vec<&'a str>,
    close: Option<usize>,
}

/// The `use` statements of `text` (`use m.{ a, b }`, over any number of lines; `use.export`, `x :: use m`).
fn use_statements(text: &str) -> Vec<UseStatement<'_>> {
    let is_path = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    let mut out = Vec::new();
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let start = at;
        at += line.len();
        let trimmed = line.trim_start();
        let keyword = if trimmed.starts_with("use ") || trimmed.starts_with("use.") {
            start + (line.len() - trimmed.len())
        } else if !trimmed.starts_with("//")
            && let Some(i) = line.find(":: use ")
        {
            start + i + 3
        } else {
            continue;
        };
        // past `use`, or `use.export`
        let after = &text[keyword + 3..];
        let after = after.trim_start_matches(|c: char| !c.is_whitespace()).trim_start();
        let path_len = after.find(|c: char| !is_path(c)).unwrap_or(after.len());
        let module = after[..path_len].trim_end_matches('.');
        let rest = &after[path_len..];
        let mut statement = UseStatement { module, names: Vec::new(), close: None };
        if rest.starts_with('{')
            && let Some(end) = rest.find('}')
        {
            statement.close = Some(text.len() - rest.len() + end);
            statement.names = rest[1..end]
                .split(',')
                // `a as b` is known by `b`
                .filter_map(|item| item.split_whitespace().last())
                .collect();
        }
        out.push(statement);
    }
    out
}

/// `no <name> here` → `<name>`.
fn unresolved_name(d: &Diagnostic) -> Option<&str> {
    d.message.strip_prefix("no ")?.strip_suffix(" here").filter(|n| !n.is_empty() && !n.contains(' '))
}

#[cfg(test)]
mod tests {
    use super::use_statements;

    #[test]
    fn use_statements_reads_single_and_multi_line_imports() {
        let src = "use std.core.mem.{ sizeOf }\nuse std.core.option.{\n    Option,\n    Result as R,\n}\nm :: use std.core.build\n// use not.this.{ x }\n";
        let uses = use_statements(src);
        assert_eq!(uses.iter().map(|u| u.module).collect::<Vec<_>>(), ["std.core.mem", "std.core.option", "std.core.build"]);
        assert_eq!(uses[1].names, ["Option", "R"]);
        assert_eq!(&src[uses[1].close.unwrap()..][..1], "}");
    }
}
