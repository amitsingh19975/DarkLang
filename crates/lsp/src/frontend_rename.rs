//! Rename of top-level symbols (functions, types, constants) across the files of a project.
//!
//! One analysis only resolves names in its own file, so a symbol is identified by a [`RenameKey`]
//! (declaring document + name) that survives across analyses; the server asks an analysis of every
//! other project file for its occurrences of that key and merges the edits.

use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::doc::ResolvedLink;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{Position, TextEdit, Uri};

use crate::frontend_doc::DkAnalysis;
use dark_lang_frontend::check::side::Resolution;

/// A top-level symbol, independent of any one analysis session.
#[derive(Clone, Debug)]
pub struct RenameKey {
    pub decl_uri: Uri,
    /// The symbol, or the type owning `member`.
    pub name: String,
    /// A field or variant of the type `name`.
    pub member: Option<String>,
}

fn renamable(kind: EntityKind) -> bool {
    matches!(
        kind,
        EntityKind::Function(_)
            | EntityKind::Struct
            | EntityKind::Enum
            | EntityKind::Union
            | EntityKind::Trait
            | EntityKind::Constant
            | EntityKind::Variable
    )
}

impl DkAnalysis {
    /// The project symbol under `pos`, or `None` (locals, params, fields, std symbols, keywords).
    pub fn rename_key_at(&self, pos: Position) -> Option<RenameKey> {
        let offset = self.line_index.offset(&self.text, pos);
        if self.link_at_offset(offset).is_some() {
            return None;
        }
        // A field or variant: keyed by its owning type plus its name.
        if let Some((ResolvedLink::Field { owner, .. } | ResolvedLink::Variant { owner, .. }, sp)) =
            self.field_link_at(offset)
        {
            let mut key = self.key_of_entity(owner)?;
            key.member = Some(self.text.get(sp.start()..sp.end())?.to_owned());
            return Some(key);
        }
        let Resolution::Entity(e) = self.resolution_at(offset)?.res else {
            return None;
        };
        self.key_of_entity(e)
    }

    fn key_of_entity(&self, e: EntityId) -> Option<RenameKey> {
        let session = &self.frontend.session;
        let ent = *session.entities.get(e);
        if !renamable(ent.kind) || ent.owner.is_some() {
            return None;
        }
        let sf = session.sources.get(ent.file);
        if session.sources.package_name(sf.package) == "std" {
            return None;
        }
        let name = session.stores.identifiers().get(ent.name?).to_owned();
        Some(RenameKey { decl_uri: self.file_uris.get(&ent.file)?.clone(), name, member: None })
    }

    /// Entities of this session that `key` denotes (overloads rename together).
    fn entities_of_key(&self, key: &RenameKey) -> Vec<EntityId> {
        let session = &self.frontend.session;
        (0..session.entities.len())
            .map(|raw| EntityId::new(raw as i32))
            .filter(|&e| {
                let ent = *session.entities.get(e);
                ent.name.is_some_and(|n| session.stores.identifiers().get(n) == key.name)
                    && self.key_of_entity(e).is_some_and(|k| k.decl_uri == key.decl_uri)
            })
            .collect()
    }

    /// Edits renaming `key` to `new_name` within this document: code occurrences and `` [`name`] `` doc links.
    pub fn rename_edits_by_key(&self, key: &RenameKey, new_name: &str) -> Vec<TextEdit> {
        let session = &self.frontend.session;
        let mut spans: Vec<Span> = Vec::new();
        if let Some(member) = &key.member {
            for e in self.entities_of_key(key) {
                if let Some(link) = self.member_link(e, member) {
                    for (sp, _) in self.member_occurrences(&link) {
                        if !spans.contains(&sp) {
                            spans.push(sp);
                        }
                    }
                }
            }
            spans.sort_by_key(|s| s.start());
            return spans
                .into_iter()
                .map(|sp| TextEdit { range: self.line_index.range(&self.text, sp), new_text: new_name.to_owned() })
                .collect();
        }
        for e in self.entities_of_key(key) {
            for (sp, _) in self.entity_occurrences(e) {
                if !spans.contains(&sp) {
                    spans.push(sp);
                }
            }
            for (owner, link) in self.all_doc_links() {
                if session.resolve_doc_link(self.file, owner, &link.raw_target) != ResolvedLink::Entity(e) {
                    continue;
                }
                if let Some(sub) = self.text.get(link.span.start()..link.span.end())
                    && let Some(rel) = crate::frontend_doc::find_ident_in_target(sub, &key.name)
                {
                    let sp = Span::new(link.span.start() + rel, link.span.start() + rel + key.name.len());
                    if !spans.contains(&sp) {
                        spans.push(sp);
                    }
                }
            }
        }
        spans.sort_by_key(|s| s.start());
        spans
            .into_iter()
            .map(|sp| TextEdit { range: self.line_index.range(&self.text, sp), new_text: new_name.to_owned() })
            .collect()
    }
}
