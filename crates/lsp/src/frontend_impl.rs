//! `textDocument/implementation`: from a trait to the `extend T: Trait` blocks that conform to it, and from a
//! type to its `extend T { .. }` blocks.

use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{Location, Position};

use crate::frontend_doc::{DkAnalysis, node_span, node_text, word_at_offset};

/// Leading identifier of `s` (`Vec($T)` -> `Vec`, `std.cmp.Eq` -> `Eq`).
fn head_ident(s: &str) -> &str {
    let s = s.trim();
    let end = s.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).unwrap_or(s.len());
    s[..end].rsplit('.').next().unwrap_or("")
}

/// `(target type name, conforming trait names)` of an `extend ...` header.
fn parse_extend_header(text: &str) -> Option<(String, Vec<String>)> {
    let header = text.split('{').next()?;
    let header = header.split(" where ").next()?.trim();
    let rest = header.strip_prefix("extend")?.trim_start();
    // The first `:` outside parentheses separates the target from its traits.
    let (mut depth, mut colon) = (0i32, None);
    for (i, c) in rest.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ':' if depth == 0 => {
                colon = Some(i);
                break;
            }
            _ => {}
        }
    }
    let (target, traits) = match colon {
        Some(i) => (&rest[..i], &rest[i + 1..]),
        None => (rest, ""),
    };
    let mut names = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    for (i, c) in traits.char_indices().chain(std::iter::once((traits.len(), ','))) {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                let n = head_ident(&traits[start..i]);
                if !n.is_empty() {
                    names.push(n.to_owned());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    Some((head_ident(target).to_owned(), names))
}

impl DkAnalysis {
    /// Implementations of the trait or type under `pos`.
    pub fn implementations(&self, pos: Position) -> Option<Vec<Location>> {
        let offset = self.line_index.offset(&self.text, pos);
        let session = &self.frontend.session;
        let target: EntityId = match self.resolution_at(offset).map(|r| r.res) {
            Some(Resolution::Entity(e)) => e,
            _ => {
                let (word, _) = word_at_offset(&self.text, offset)?;
                let owner = self.enclosing_entity_at_offset(offset);
                match session.resolve_doc_link(self.file, owner, &word) {
                    dark_lang_frontend::doc::ResolvedLink::Entity(e) => e,
                    _ => return None,
                }
            }
        };
        let ent = *session.entities.get(target);
        let is_trait = match ent.kind {
            EntityKind::Trait => true,
            EntityKind::Struct | EntityKind::Enum | EntityKind::Union => false,
            _ => return None,
        };
        let name = session.stores.identifiers().get(ent.name?).to_owned();
        let mut out = Vec::new();
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let ext = *session.entities.get(eid);
            if ext.kind != EntityKind::Extension {
                continue;
            }
            let sf = session.sources.get(ext.file);
            let (Some(tree), Some(tokens)) = (sf.tree.get(), sf.lexed.get()) else { continue };
            let Some((ty, traits)) = parse_extend_header(&node_text(tokens, tree, ext.node)) else { continue };
            let hit = if is_trait { traits.iter().any(|t| *t == name) } else { ty == name };
            if hit
                && let Some(loc) = self.location_for_file_span(ext.file, node_span(tokens, tree, ext.node))
            {
                out.push(loc);
            }
        }
        (!out.is_empty()).then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::parse_extend_header;

    #[test]
    fn parses_extend_headers() {
        assert_eq!(parse_extend_header("extend Point: Eq, Ord {\n}"), Some(("Point".into(), vec!["Eq".into(), "Ord".into()])));
        assert_eq!(
            parse_extend_header("extend Vec($T): Display where T: Display { x }"),
            Some(("Vec".into(), vec!["Display".into()]))
        );
        assert_eq!(parse_extend_header("extend Log { }"), Some(("Log".into(), vec![])));
    }
}
