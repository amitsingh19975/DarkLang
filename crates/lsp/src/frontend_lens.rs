//! Code lenses above declarations of a `.dk` file:
//!
//! - `▶ Run` above `main`, and `▶ Run examples` above items whose docs hold runnable ```` ```dark ```` blocks:
//!   the client runs them (`dark.run`, `dark.doctest`), so the server does not advertise those commands;
//! - `N references` above top-level items and `N implementations` above traits, counted lazily on
//!   `codeLens/resolve` so only lenses the editor shows pay for the (cross-file) count.

use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{CodeLens, Command, Position};
use serde_json::{Value, json};

use crate::frontend_doc::{DkAnalysis, entity_name_span};

pub const CMD_RUN: &str = "dark.run";
pub const CMD_DOCTEST: &str = "dark.doctest";
pub const CMD_SHOW_REFERENCES: &str = "dark.showReferences";
pub const CMD_SHOW_IMPLEMENTATIONS: &str = "dark.showImplementations";

/// Whether a doc comment holds a ```` ```dark ```` block that `--doctest` would run (not marked `ignore`).
fn has_runnable_example(markdown: &str) -> bool {
    markdown.lines().any(|l| {
        let t = l.trim_start();
        t.starts_with("```dark") && !t.contains("ignore") && !t.contains("no_run")
    })
}

fn plural(n: usize, one: &str) -> String {
    format!("{n} {one}{}", if n == 1 { "" } else { "s" })
}

impl DkAnalysis {
    /// The doc markdown of an entity (functions keep theirs in the function doc).
    fn doc_markdown(&self, eid: EntityId) -> Option<String> {
        let session = &self.frontend.session;
        session
            .fn_doc(eid)
            .and_then(|f| f.item.as_ref().map(|i| i.raw_markdown.to_string()))
            .or_else(|| session.entity_doc(eid).map(|d| d.raw_markdown.to_string()))
    }

    /// Lenses for the top-level items of this file; counts are filled in by [`Self::resolve_lens`].
    pub fn code_lenses(&self) -> Vec<CodeLens> {
        let session = &self.frontend.session;
        let Some(tree) = session.sources.get(self.file).tree.get() else { return Vec::new() };
        let Some(tokens) = session.sources.get(self.file).lexed.get() else { return Vec::new() };
        let mut lenses = Vec::new();
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file || e.owner.is_some() {
                continue;
            }
            let Some(name_id) = e.name else { continue };
            let name = session.stores.identifiers().get(name_id);
            let kind = e.kind;
            let item = matches!(
                kind,
                EntityKind::Function(_)
                    | EntityKind::Struct
                    | EntityKind::Enum
                    | EntityKind::Union
                    | EntityKind::Trait
                    | EntityKind::Constant
            );
            if !item || name.starts_with('_') {
                continue;
            }
            let span = entity_name_span(tokens, tree, e.node);
            if span.is_empty() {
                continue;
            }
            let range = self.line_index.range(&self.text, span);
            let lens = |command: Option<Command>, data: Option<Value>| CodeLens { range, command, data };
            if name == "main" && matches!(kind, EntityKind::Function(_)) {
                // `name: type` of each parameter: the client asks for matching `--arg` values.
                let params: Vec<String> = match session.entities.header(eid) {
                    Some(dark_lang_frontend::types::header::Header::Function(h)) => h
                        .params
                        .iter()
                        .map(|p| {
                            let n = session.stores.identifiers().get(p.name);
                            self.type_name(p.ty).map_or_else(|| n.to_owned(), |t| format!("{n}: {t}"))
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                lenses.push(lens(
                    Some(Command {
                        title: "▶ Run".to_owned(),
                        command: CMD_RUN.to_owned(),
                        arguments: Some(vec![json!(self.uri.as_str()), json!("main"), json!(params)]),
                    }),
                    None,
                ));
            }
            if self.doc_markdown(eid).is_some_and(|m| has_runnable_example(&m)) {
                lenses.push(lens(
                    Some(Command {
                        title: "▶ Run examples".to_owned(),
                        command: CMD_DOCTEST.to_owned(),
                        arguments: Some(vec![json!(self.uri.as_str()), json!(name)]),
                    }),
                    None,
                ));
            }
            let data = |what: &str| json!({ "kind": what, "uri": self.uri.as_str(), "position": range.start });
            lenses.push(lens(None, Some(data("references"))));
            if kind == EntityKind::Trait {
                lenses.push(lens(None, Some(data("implementations"))));
            }
        }
        lenses.sort_by_key(|l| (l.range.start.line, l.range.start.character));
        lenses
    }

    /// The position a lazily resolved lens refers to.
    pub fn lens_position(lens: &CodeLens) -> Option<(String, Position)> {
        let data = lens.data.as_ref()?;
        let kind = data.get("kind")?.as_str()?.to_owned();
        let pos: Position = serde_json::from_value(data.get("position")?.clone()).ok()?;
        Some((kind, pos))
    }

    /// Fills a lens with its title and command once its `count` is known.
    pub fn finish_lens(&self, mut lens: CodeLens, kind: &str, count: usize, pos: Position) -> CodeLens {
        let (title, command) = match kind {
            "implementations" => (plural(count, "implementation"), CMD_SHOW_IMPLEMENTATIONS),
            _ => (plural(count, "reference"), CMD_SHOW_REFERENCES),
        };
        lens.command = Some(Command {
            title,
            command: command.to_owned(),
            arguments: Some(vec![json!(self.uri.as_str()), json!(pos)]),
        });
        lens
    }
}

#[cfg(test)]
mod tests {
    use super::{has_runnable_example, plural};

    #[test]
    fn runnable_examples_are_dark_blocks_not_marked_ignore() {
        assert!(has_runnable_example("Doc\n\n```dark\nassert(true)\n```\n"));
        assert!(has_runnable_example("```dark check\nx := 1\n```"));
        assert!(!has_runnable_example("```dark ignore\nx := 1\n```"));
        assert!(!has_runnable_example("```rust\nfn main() {}\n```"));
        assert_eq!(plural(1, "reference"), "1 reference");
        assert_eq!(plural(0, "reference"), "0 references");
    }

    #[test]
    fn code_lenses_on_core_num_dk_are_only_on_declaration_lines() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/src/stdlib/std/core/num.dk");
        let text = std::fs::read_to_string(&path).unwrap();
        let uri = crate::workspace::path_to_uri(&path).unwrap();
        let a = crate::frontend_doc::DkAnalysis::analyze(uri, &text);
        let lines: Vec<&str> = text.lines().collect();
        let lenses = a.code_lenses();
        assert!(!lenses.is_empty());
        for l in lenses {
            let ln = l.range.start.line as usize;
            let line_text = lines.get(ln).copied().unwrap_or("");
            assert!(
                line_text.contains("::"),
                "lens placed on non-declaration line {}: {line_text:?}",
                ln + 1
            );
        }
    }
}
