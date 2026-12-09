//! Call hierarchy: who calls a function (incoming) and what a function calls (outgoing).
//!
//! A function is identified across analyses by an [`FnKey`] (declaring document, owning type, name), since each
//! analysis resolves names in its own file only; the server merges the incoming calls of every project file.

use std::collections::HashSet;

use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::syntax::{NodeId, NodeKind as K};
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{
    CallHierarchyIncomingCall, CallHierarchyItem, CallHierarchyOutgoingCall, Position, Range, SymbolKind, Uri,
};
use serde_json::{Value, json};

use crate::frontend_doc::{DkAnalysis, node_span};

/// A function independent of any one analysis session.
#[derive(Clone, Debug, PartialEq)]
pub struct FnKey {
    pub decl_uri: Uri,
    /// The type of the `extend T { .. }` it belongs to, for methods.
    pub owner: Option<String>,
    pub name: String,
}

impl DkAnalysis {
    fn is_function(&self, e: EntityId) -> bool {
        matches!(self.frontend.session.entities.get(e).kind, EntityKind::Function(_))
    }

    /// The name of the type a method's `extend` block targets.
    fn method_owner_name(&self, e: EntityId) -> Option<String> {
        let session = &self.frontend.session;
        let ext = session.entities.get(e).owner?;
        let Some(Header::Extension { target, .. }) = session.entities.header(ext) else { return None };
        let ty = self.nominal_entity(*target)?;
        Some(session.stores.identifiers().get(session.entities.get(ty).name?).to_owned())
    }

    pub(crate) fn fn_key_of(&self, e: EntityId) -> Option<FnKey> {
        let session = &self.frontend.session;
        let ent = *session.entities.get(e);
        if !self.is_function(e) {
            return None;
        }
        Some(FnKey {
            decl_uri: self.file_uris.get(&ent.file)?.clone(),
            owner: ent.owner.and_then(|_| self.method_owner_name(e)),
            name: session.stores.identifiers().get(ent.name?).to_owned(),
        })
    }

    /// The functions of this session that `key` names (overloads included).
    fn functions_of_key(&self, key: &FnKey) -> Vec<EntityId> {
        let session = &self.frontend.session;
        (0..session.entities.len())
            .map(|r| EntityId::new(r as i32))
            .filter(|&e| self.is_function(e) && self.fn_key_of(e).as_ref() == Some(key))
            .collect()
    }

    /// The hierarchy item of function `e`; `origin` is the document the hierarchy was started from (it decides which
    /// project files incoming calls are searched in).
    fn call_item(&self, e: EntityId, origin: &Uri) -> Option<CallHierarchyItem> {
        let session = &self.frontend.session;
        let ent = *session.entities.get(e);
        let loc = self.location_for_entity(e)?;
        let name = session.stores.identifiers().get(ent.name?);
        let owner = ent.owner.and_then(|_| self.method_owner_name(e));
        let (label, kind) = match &owner {
            Some(o) => (format!("{o}.{name}"), SymbolKind::METHOD),
            None => (name.to_owned(), SymbolKind::FUNCTION),
        };
        // The whole declaration, when it lives in a file we can measure; else just the name.
        let range = {
            let sf = session.sources.get(ent.file);
            match (sf.tree.get(), sf.lexed.get()) {
                (Some(tree), Some(tokens)) if self.file_uris.contains_key(&ent.file) => {
                    self.location_for_file_span(ent.file, node_span(tokens, tree, ent.node)).map_or(loc.range, |l| l.range)
                }
                _ => loc.range,
            }
        };
        let detail = self.entity_prototype(e).map(|(_, p)| p).or_else(|| Some(session.sources.get(ent.file).module.clone()));
        let data: Value = json!({ "origin": origin.as_str(), "key": self.fn_key_of(e).map(|k| json!({
            "uri": k.decl_uri.as_str(), "owner": k.owner, "name": k.name,
        })) });
        Some(CallHierarchyItem {
            name: label,
            kind,
            tags: None,
            detail,
            uri: loc.uri,
            range,
            selection_range: loc.range,
            data: Some(data),
        })
    }

    /// The function under `pos` (a declaration, or a call), as the hierarchy's root item.
    pub fn prepare_call_hierarchy(&self, pos: Position) -> Option<Vec<CallHierarchyItem>> {
        let offset = self.line_index.offset(&self.text, pos);
        let e = match self.resolution_at(offset).map(|r| r.res) {
            Some(Resolution::Entity(e)) if self.is_function(e) => e,
            _ => self.method_at(offset).map(|(m, _)| m)?,
        };
        Some(vec![self.call_item(e, &self.uri)?])
    }

    /// Spans of the names called at call sites: `f` in `f(..)`, `m` in `a.m(..)`.
    fn callee_name_spans(&self) -> HashSet<(usize, usize)> {
        let mut out = HashSet::new();
        let Some((tree, tokens)) = self.tree_tokens_pub() else { return out };
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::Call {
                continue;
            }
            let Some(callee) = tree.nodes(n).next() else { continue };
            let name = match tree.kind(callee) {
                K::Name => Some(callee),
                K::Member => tree.nodes(callee).nth(1),
                _ => None,
            };
            if let Some(sp) = name.map(|m| node_span(tokens, tree, m)) {
                out.insert((sp.start(), sp.end()));
            }
        }
        out
    }

    /// The calls to `key`'s function made in this file, grouped by calling function.
    pub fn incoming_calls_in_file(&self, key: &FnKey, origin: &Uri) -> Vec<CallHierarchyIncomingCall> {
        let call_sites = self.callee_name_spans();
        let mut by_caller: Vec<(EntityId, Vec<Range>)> = Vec::new();
        let mut seen: Vec<Span> = Vec::new();
        for target in self.functions_of_key(key) {
            for (span, _) in self.entity_occurrences(target) {
                if !call_sites.contains(&(span.start(), span.end())) || seen.contains(&span) {
                    continue;
                }
                seen.push(span);
                let Some(caller) = self.enclosing_entity_at_offset(span.start()).filter(|c| self.is_function(*c)) else {
                    continue;
                };
                let range = self.line_index.range(&self.text, span);
                match by_caller.iter_mut().find(|(c, _)| *c == caller) {
                    Some((_, ranges)) => ranges.push(range),
                    None => by_caller.push((caller, vec![range])),
                }
            }
        }
        by_caller
            .into_iter()
            .filter_map(|(caller, from_ranges)| {
                Some(CallHierarchyIncomingCall { from: self.call_item(caller, origin)?, from_ranges })
            })
            .collect()
    }

    /// The functions called inside the function whose name is at `pos`, grouped by callee.
    pub fn outgoing_calls_at(&self, pos: Position, origin: &Uri) -> Vec<CallHierarchyOutgoingCall> {
        let offset = self.line_index.offset(&self.text, pos);
        let session = &self.frontend.session;
        let Some(owner) = self.enclosing_entity_at_offset(offset).filter(|e| self.is_function(*e)) else {
            return Vec::new();
        };
        let Some((tree, tokens)) = self.tree_tokens_pub() else { return Vec::new() };
        let Some(side) = session.sides.get(&self.file) else { return Vec::new() };
        let body = node_span(tokens, tree, session.entities.get(owner).node);
        let mut by_callee: Vec<(EntityId, Vec<Range>)> = Vec::new();
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::Call {
                continue;
            }
            let sp = node_span(tokens, tree, n);
            if sp.start() < body.start() || sp.end() > body.end() {
                continue;
            }
            let Some(callee) = tree.nodes(n).next() else { continue };
            let name_node = match tree.kind(callee) {
                K::Member => tree.nodes(callee).nth(1),
                _ => Some(callee),
            };
            let resolved = match side.res(n) {
                Resolution::Entity(f) => Some(f),
                _ => match name_node.filter(|m| side.contains(*m)).map(|m| side.res(m)) {
                    Some(Resolution::Entity(f)) => Some(f),
                    // calls on receivers the checker left "decided per instance"
                    _ => self.callee_entity_of_init(n),
                },
            };
            let (Some(f), Some(name_node)) = (resolved.filter(|f| self.is_function(*f)), name_node) else { continue };
            let range = self.line_index.range(&self.text, node_span(tokens, tree, name_node));
            match by_callee.iter_mut().find(|(c, _)| *c == f) {
                Some((_, ranges)) => ranges.push(range),
                None => by_callee.push((f, vec![range])),
            }
        }
        by_callee
            .into_iter()
            .filter_map(|(f, from_ranges)| Some(CallHierarchyOutgoingCall { to: self.call_item(f, origin)?, from_ranges }))
            .collect()
    }
}

/// The key stored in an item's `data`.
pub fn key_from_item(item: &CallHierarchyItem) -> Option<(Uri, FnKey)> {
    let data = item.data.as_ref()?;
    let origin: Uri = data.get("origin")?.as_str()?.parse().ok()?;
    let k = data.get("key")?;
    Some((
        origin,
        FnKey {
            decl_uri: k.get("uri")?.as_str()?.parse().ok()?,
            owner: k.get("owner").and_then(|o| o.as_str()).map(str::to_owned),
            name: k.get("name")?.as_str()?.to_owned(),
        },
    ))
}

/// The origin document an item was created from.
pub fn origin_of_item(item: &CallHierarchyItem) -> Option<Uri> {
    item.data.as_ref()?.get("origin")?.as_str()?.parse().ok()
}
