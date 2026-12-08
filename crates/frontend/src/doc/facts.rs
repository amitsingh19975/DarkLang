//! Auto-surfaced compiler facts for documented items (`frontend-docs.md` §4).
//!
//! Combines structural metadata the compiler already knows (visibility, `@pure`, `@noexit`,
//! `@export`, `@extern`, calling conventions, `Layout` size/alignment, trait conformances, and
//! `fn.syntax` usage lines) so documentation never drifts from the actual code.

use crate::ids::EntityId;
use crate::session::Session;
use crate::syntax::{NodeKind as K, Tok};
use crate::types::header::Header;
use crate::units::entity::{EntityKind, Flavour, Visibility};

use super::model::{CalloutKind, DocDiagnostic};

/// Structured facts automatically derived by the compiler for an [`EntityId`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompilerFacts {
    pub visibility: Option<Visibility>,
    pub pure: bool,
    pub noexit: bool,
    pub unsafe_item: bool,
    pub calling_convention: Option<String>,
    pub export_symbol: Option<String>,
    pub extern_symbol: Option<String>,
    pub flavour: Option<Flavour>,
    /// Concrete byte size and alignment when `EntityStage::Sized` has run.
    pub size_bytes: Option<u64>,
    pub align_bytes: Option<u64>,
    /// Trait names this type explicitly conforms to (`extend T: Tr`).
    pub conformances: Vec<String>,
    /// True if this type declares an automatic `@drop` destructor (or this method is `@drop`).
    pub has_auto_drop: bool,
    /// Explicit `@drop(.explicit)` consumers on a type (formatted as `(call_signature, optional_message)`),
    /// or present on an `@drop(.explicit)` method itself.
    pub explicit_droppers: Vec<(String, Option<String>)>,
    /// Generated usage line for `fn.syntax` forms.
    pub syntax_usage: Option<String>,
}

impl CompilerFacts {
    /// Short human-readable badge labels (e.g. `["pure", "noexit", "cc = .c", "16 bytes, align 8"]`)
    /// for LSP hover headers and `dark doc`.
    pub fn badges(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(vis) = self.visibility {
            match vis {
                Visibility::Public => {}
                Visibility::Package => out.push("@private".to_owned()),
                Visibility::File => out.push("@private(file)".to_owned()),
            }
        }
        if self.unsafe_item {
            out.push("@unsafe".to_owned());
        }
        if self.pure {
            out.push("pure".to_owned());
        }
        if self.noexit {
            out.push("noexit".to_owned());
        }
        if let Some(cc) = &self.calling_convention {
            out.push(format!("cc = .{cc}"));
        }
        if let Some(sym) = &self.export_symbol {
            out.push(format!("@export(\"{sym}\")"));
        }
        if let Some(sym) = &self.extern_symbol {
            out.push(format!("@extern(\"{sym}\")"));
        }
        if self.has_auto_drop {
            out.push("@drop".to_owned());
        }
        if !self.explicit_droppers.is_empty() {
            out.push("@drop(.explicit)".to_owned());
        }
        if let (Some(size), Some(align)) = (self.size_bytes, self.align_bytes) {
            out.push(format!("size {size}, align {align}"));
        }
        out
    }
}

/// Extracts [`CompilerFacts`] for `entity` from its declaration, folded [`Header`] (if available),
/// [`Layout`] (if sized), trait conformances, and `fn.syntax` form table.
pub fn extract_facts(session: &Session, entity: EntityId) -> CompilerFacts {
    let e = *session.entities.get(entity);
    let mut facts = CompilerFacts {
        visibility: Some(e.visibility),
        ..CompilerFacts::default()
    };

    if let EntityKind::Function(flavour) = e.kind {
        facts.flavour = Some(flavour);
        if flavour == Flavour::Syntax
            && let Some(name_id) = e.name
        {
            let name = session.stores.identifiers().get(name_id);
            let tree = session.sources.tree(e.file);
            facts.syntax_usage = tree.forms.plain(name);
        }
    }

    // Check surface attributes directly on the CST so facts work even before `Header` stage.
    let tokens = session.sources.lexed(e.file);
    let tree = session.sources.tree(e.file);
    if matches!(tree.kind(e.node), K::Const | K::Var) {
        let attrs = tree.child(e.node, 0);
        if tree.kind(attrs) == K::Attrs {
            if tree.attr(tokens, attrs, session.common.unsafe_).is_some() {
                facts.unsafe_item = true;
            }
            if tree.attr(tokens, attrs, session.common.noexit).is_some() {
                facts.noexit = true;
            }
            if tree.attr(tokens, attrs, session.common.pure).is_some() {
                facts.pure = true;
                facts.noexit = true;
            }
            if matches!(e.kind, EntityKind::Function(_))
                && let Some(drop_node) = tree.attr_node(tokens, attrs, session.common.drop)
            {
                if let Some(msg) = crate::types::header::parse_explicit_drop_attr(session, e.file, attrs) {
                    if let Some(mname) = e.name {
                        let d = crate::types::layout::ExplicitDropper {
                            entity,
                            name: mname,
                            message: msg.clone(),
                        };
                        facts
                            .explicit_droppers
                            .push((crate::types::layout::format_dropper_call(session, &d), msg));
                    }
                } else if tree.nodes(drop_node).count() <= 1 {
                    facts.has_auto_drop = true;
                }
            }
        }
    }

    // Enrich with folded `Header` if `EntityStage::Header` has completed.
    if let Some(Header::Function(fn_hdr)) = session.entities.header(entity) {
        if fn_hdr.pure {
            facts.pure = true;
            facts.noexit = true;
        }
        if fn_hdr.noexit {
            facts.noexit = true;
        }
        if let Some(exp) = &fn_hdr.export {
            facts.export_symbol = Some(exp.symbol.clone());
            if exp.cc != "dark" {
                facts.calling_convention = Some(exp.cc.clone());
            }
        }
        if let Some(ext) = &fn_hdr.extern_ {
            facts.extern_symbol = Some(ext.symbol.clone());
            if ext.pure {
                facts.pure = true;
                facts.noexit = true;
            }
            if ext.cc != "dark" {
                facts.calling_convention = Some(ext.cc.clone());
            }
        }
    }

    // Enrich with `Layout` if `EntityStage::Sized` has completed.
    if let Some(layout) = session.entities.layout(entity) {
        facts.size_bytes = Some(layout.size);
        facts.align_bytes = Some(layout.align);
    }

    // Collect explicit trait conformances (`extend Type: Trait`) visible in `e.file`.
    if let Some(type_name) = e.name
        && matches!(e.kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
        && let Some(scope) = session.sources.get(e.file).scope.get()
    {
        for (ext_id, members) in scope.extensions() {
            let ext_node = session.entities.get(*ext_id).node;
            if tree.kind(ext_node) != K::Extend {
                continue;
            }
            let target = tree.child(ext_node, 0);
            let target_matches = match tree.kind(target) {
                K::Name => tree.token(target).is_some_and(|t| {
                    tokens.get_kind(t) == Tok::Identifier && tokens.get_identifier(t) == type_name
                }),
                K::Call => {
                    let head = tree.child(target, 0);
                    tree.kind(head) == K::Name
                        && tree.token(head).is_some_and(|t| {
                            tokens.get_kind(t) == Tok::Identifier
                                && tokens.get_identifier(t) == type_name
                        })
                }
                _ => false,
            };
            if !target_matches {
                continue;
            }
            for &(mname, m_id) in members {
                let ment = session.entities.get(m_id);
                let mtree = session.sources.tree(ment.file);
                let mtoks = session.sources.lexed(ment.file);
                let mattrs = mtree.child(ment.node, 0);
                if let Some(drop_node) = mtree.attr_node(mtoks, mattrs, session.common.drop) {
                    if let Some(msg) = crate::types::header::parse_explicit_drop_attr(session, ment.file, mattrs) {
                        let d = crate::types::layout::ExplicitDropper {
                            entity: m_id,
                            name: mname,
                            message: msg.clone(),
                        };
                        facts
                            .explicit_droppers
                            .push((crate::types::layout::format_dropper_call(session, &d), msg));
                    } else if mtree.nodes(drop_node).count() <= 1 {
                        facts.has_auto_drop = true;
                    }
                }
            }
            let supers = tree.child(ext_node, 1);
            if tree.kind(supers) == K::Supers {
                for s in tree.nodes(supers) {
                    let cn = tree.cst.node(s);
                    if !cn.children.is_empty() && cn.token.is_valid() {
                        let start = tokens.get_token_offset(cn.token.start_index()) as usize;
                        let last = cn.token.end_index();
                        let end = tokens.get_token_offset(last) as usize
                            + tokens.get_token_text(last).len();
                        if let Some(text) = tokens.source.as_str().get(start..end) {
                            let t = text.trim().to_owned();
                            if !t.is_empty() && !facts.conformances.contains(&t) {
                                facts.conformances.push(t);
                            }
                        }
                    }
                }
            }
        }
    }

    facts
}

/// Optional lint: returns [`DocDiagnostic::MissingSafetyDoc`] for any public `@unsafe` item in
/// `file` that lacks a `> [!SAFETY]` callout.
pub fn check_safety_docs(session: &Session, file: crate::ids::FileId) -> Vec<DocDiagnostic> {
    let mut diags = Vec::new();
    let tokens = session.sources.lexed(file);
    let tree = session.sources.tree(file);

    for raw in 0..session.entities.len() {
        let eid = EntityId::new(raw as i32);
        let e = *session.entities.get(eid);
        if e.file != file || e.visibility != Visibility::Public {
            continue;
        }
        let facts = extract_facts(session, eid);
        if !facts.unsafe_item {
            continue;
        }
        let has_safety = session
            .entity_doc(eid)
            .is_some_and(|d| d.callout(CalloutKind::Safety).is_some());
        if !has_safety {
            let cn = tree.cst.node(e.node);
            let span = if !cn.children.is_empty() && cn.token.is_valid() {
                let s = tokens.get_token_offset(cn.token.start_index()) as usize;
                let last = cn.token.end_index();
                let end = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
                dark_lang_diagnostics::span::Span::new(s, end)
            } else {
                dark_lang_diagnostics::span::Span::new(0, 0)
            };
            let name = e
                .name
                .map(|id| session.stores.identifiers().get(id).to_owned())
                .unwrap_or_else(|| "<item>".to_owned());
            diags.push(DocDiagnostic::MissingSafetyDoc { name, span });
        }
    }
    diags
}
