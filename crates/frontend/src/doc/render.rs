//! Documentation generator (`dark doc` / `--doc`): renders HTML (with client-side search index),
//! Markdown, and machine-readable JSON from the shared [`crate::doc`] model.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;

use crate::ids::{EntityId, FileId};
use crate::names::scope::{Lookup, lookup};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use crate::units::entity::{EntityKind, Flavour, Visibility};

use super::facts::{CompilerFacts, extract_facts};
use super::links::{ResolvedLink, resolve_link};
use super::model::{DocBlock, FenceModifier};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocFormat {
    Html,
    Markdown,
    Json,
}

#[derive(Clone, Debug)]
pub struct MemberEntry {
    pub name: String,
    pub ty: String,
    pub doc: Option<String>,
    pub badge: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct ItemDocData {
    pub entity: EntityId,
    pub anchor: String,
    pub name: String,
    pub kind: &'static str,
    pub signature: String,
    pub facts: CompilerFacts,
    pub summary: Option<String>,
    /// Visible Markdown (excluding `dark setup` hidden blocks).
    pub markdown: String,
    pub params: Vec<MemberEntry>,
    pub return_type: Option<String>,
    pub return_doc: Option<String>,
    pub return_fields: Vec<MemberEntry>,
    pub fields: Vec<MemberEntry>,
    pub variants: Vec<MemberEntry>,
    pub trait_methods: Vec<MemberEntry>,
    /// `(raw_target, resolved_href)` for intra-doc links inside this item's docs.
    pub resolved_links: Vec<(String, String)>,
    /// 1-based inclusive `(start_line, end_line)` in the owning source file.
    pub line_range: Option<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct ExtensionDocData {
    pub anchor: String,
    pub header: String,
    pub markdown: String,
    pub resolved_links: Vec<(String, String)>,
    pub methods: Vec<ItemDocData>,
    /// 1-based inclusive `(start_line, end_line)` in the owning source file.
    pub line_range: Option<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct ModuleDocData {
    pub file: FileId,
    pub module_path: String,
    pub slug: String,
    pub source_name: String,
    pub source_text: String,
    pub summary: Option<String>,
    pub markdown: String,
    pub resolved_links: Vec<(String, String)>,
    pub items: Vec<ItemDocData>,
    pub extensions: Vec<ExtensionDocData>,
}

/// Collects structured documentation for all requested `files` (omitting `@doc(hidden)` and
/// private-file imports).
pub fn collect_docs(session: &Session, files: &[FileId]) -> Vec<ModuleDocData> {
    let pkg_names = session.sources.package_names();
    let mut modules = Vec::with_capacity(files.len());

    // First pass: build module slugs so cross-module intra-doc links resolve to `<slug>.html#<anchor>`.
    let slug_of = |file: FileId| -> (String, String) {
        let sf = session.sources.get(file);
        let pkg = pkg_names
            .get(sf.package.index())
            .cloned()
            .unwrap_or_else(|| "app".to_owned());
        let path = format!("{pkg}.{}", sf.module);
        let slug = path.replace('.', "_");
        (path, slug)
    };

    for &file in files {
        let (module_path, slug) = slug_of(file);
        let fdoc = session.file_doc(file);
        if fdoc.as_ref().is_some_and(|d| d.hidden) {
            continue;
        }
        let summary = fdoc.as_ref().and_then(|d| d.summary.clone());
        let markdown = fdoc
            .as_ref()
            .map(|d| strip_setup_fences(&d.raw_markdown))
            .unwrap_or_default();
        let mut module_links = Vec::new();
        if let Some(d) = &fdoc {
            collect_resolved_links(session, file, None, d, &slug_of, &mut module_links);
        }

        let tokens = session.sources.lexed(file);
        let tree = session.sources.tree(file);

        let mut items = Vec::new();
        let mut extensions = Vec::new();

        let build_item = |eid: EntityId| -> Option<ItemDocData> {
            let e = *session.entities.get(eid);
            if e.visibility != Visibility::Public {
                return None;
            }
            let name_id = e.name?;
            let name = session.stores.identifiers().get(name_id).to_owned();

            let item_doc = session.entity_doc(eid);
            if item_doc.as_ref().is_some_and(|d| d.hidden) {
                return None;
            }
            let item_opaque = item_doc.as_ref().is_some_and(|d| d.opaque);

            let kind = match e.kind {
                EntityKind::Function(_) => "fn",
                EntityKind::Struct => "struct",
                EntityKind::Enum => "enum",
                EntityKind::Union => "union",
                EntityKind::Trait => "trait",
                EntityKind::Constant => "const",
                EntityKind::Variable => "var",
                EntityKind::Operator => "operator",
                EntityKind::Library => "library",
                _ => "item",
            };
            let anchor = format!("{kind}-{}-{}", sanitize_id(&name), eid.index());
            let signature = decl_signature(session, file, tokens, tree, e.node, item_opaque);
            let mut facts = extract_facts(session, eid);
            facts
                .conformances
                .retain(|tr| !is_name_private_in_file(session, file, tr));

            let mut params = Vec::new();
            let mut return_type = None;
            let mut return_doc = None;
            let mut return_fields = Vec::new();
            let mut fields = Vec::new();
            let mut variants = Vec::new();
            let mut trait_methods = Vec::new();
            let mut resolved_links = Vec::new();

            if let Some(d) = &item_doc {
                collect_resolved_links(session, file, Some(eid), d, &slug_of, &mut resolved_links);
            }

            if matches!(e.kind, EntityKind::Function(_)) {
                let fdoc = session.fn_doc(eid);
                if let Some(fd) = &fdoc {
                    return_doc = fd
                        .return_doc
                        .as_ref()
                        .map(|d| strip_setup_fences(&d.raw_markdown));
                }
                if tree.kind(e.node) == K::Const {
                    let fn_node = tree.child(e.node, 3);
                    if tree.kind(fn_node) == K::Fn {
                        let params_node = tree.child(fn_node, 1);
                        if matches!(tree.kind(params_node), K::Params | K::SyntaxItems) {
                            let mut idx = 0usize;
                            for p in tree.nodes(params_node) {
                                if matches!(
                                    tree.kind(p),
                                    K::Param | K::VariadicParam | K::IrParam | K::SyntaxItem
                                ) {
                                    let (pname, pty) = param_name_and_type(tokens, tree, p);
                                    let pdoc = fdoc
                                        .as_ref()
                                        .and_then(|fd| fd.params.get(idx))
                                        .and_then(|o| o.as_ref())
                                        .map(|d| strip_setup_fences(&d.raw_markdown));
                                    params.push(MemberEntry {
                                        name: pname,
                                        ty: pty,
                                        doc: pdoc,
                                        badge: None,
                                    });
                                    idx += 1;
                                }
                            }
                        }
                        let res_node = tree.child(fn_node, 2);
                        if tree.kind(res_node) != K::None {
                            let rt = node_text(tokens, tree, res_node).trim().to_owned();
                            if !rt.is_empty() {
                                return_type = Some(rt);
                            }
                        }
                        if tree.kind(res_node) == K::Tuple {
                            let mut idx = 0usize;
                            for elem in tree.nodes(res_node) {
                                if tree.kind(elem) == K::TupleField {
                                    let fname = node_text(tokens, tree, tree.child(elem, 0));
                                    let fty = node_text(tokens, tree, tree.child(elem, 1));
                                    let rdoc = fdoc
                                        .as_ref()
                                        .and_then(|fd| fd.return_field_docs.get(idx))
                                        .and_then(|o| o.as_ref())
                                        .map(|d| strip_setup_fences(&d.raw_markdown));
                                    return_fields.push(MemberEntry {
                                        name: fname,
                                        ty: fty,
                                        doc: rdoc,
                                        badge: None,
                                    });
                                    idx += 1;
                                }
                            }
                        }
                    }
                }
            } else if tree.kind(e.node) == K::Const {
                let val = tree.child(e.node, 3);
                match tree.kind(val) {
                    K::Struct | K::Union if !item_opaque => {
                        for c in tree.nodes(val) {
                            if matches!(tree.kind(c), K::Field | K::CtField | K::UsingField) {
                                if is_member_hidden(session, file, tokens, tree, c) {
                                    continue;
                                }
                                let mdoc = session.member_doc(file, c);
                                let fname = node_text(tokens, tree, tree.child(c, 1));
                                let fty = redact_builtin_exprs(&node_text(tokens, tree, tree.child(c, 2)));
                                let fdoc = mdoc.map(|d| strip_setup_fences(&d.raw_markdown));
                                fields.push(MemberEntry {
                                    name: fname,
                                    ty: fty,
                                    doc: fdoc,
                                    badge: None,
                                });
                            }
                        }
                    }
                    K::Enum if !item_opaque => {
                        for c in tree.nodes(val) {
                            if tree.kind(c) == K::Variant {
                                if is_member_hidden(session, file, tokens, tree, c) {
                                    continue;
                                }
                                let mdoc = session.member_doc(file, c);
                                let vname = node_text(tokens, tree, tree.child(c, 1));
                                let payload = tree.child(c, 2);
                                let vty = if tree.kind(payload) != K::None {
                                    node_text(tokens, tree, payload)
                                } else {
                                    String::new()
                                };
                                let vdoc = mdoc.map(|d| strip_setup_fences(&d.raw_markdown));
                                variants.push(MemberEntry {
                                    name: vname,
                                    ty: vty,
                                    doc: vdoc,
                                    badge: None,
                                });
                            }
                        }
                    }
                    K::Trait if !item_opaque => {
                        for c in tree.nodes(val) {
                            let is_assoc_var = tree.kind(c) == K::Var
                                && tree.kind(tree.child(c, 2)) != K::None
                                && tree.kind(tree.child(c, 3)) == K::None;
                            if tree.kind(c) == K::Const || is_assoc_var {
                                if is_member_hidden(session, file, tokens, tree, c) {
                                    continue;
                                }
                                let mname = node_text(tokens, tree, tree.child(c, 1));
                                let msig = if is_assoc_var {
                                    let m_indent = node_base_indent(tokens, tree, c);
                                    let raw = node_text(tokens, tree, c);
                                    strip_internal_attrs(&strip_doc_comment_lines(&raw, m_indent))
                                        .trim()
                                        .to_owned()
                                } else {
                                    decl_signature(session, file, tokens, tree, c, false)
                                };
                                let mdoc = session
                                    .member_doc(file, c)
                                    .map(|d| strip_setup_fences(&d.raw_markdown));
                                let badge = if is_assoc_var {
                                    Some("required")
                                } else {
                                    let mval = tree.child(c, 3);
                                    if tree.kind(mval) == K::Fn
                                        && tree.kind(tree.child(mval, 4)) != K::None
                                    {
                                        Some("provided")
                                    } else {
                                        Some("required")
                                    }
                                };
                                trait_methods.push(MemberEntry {
                                    name: mname,
                                    ty: msig,
                                    doc: mdoc,
                                    badge,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }

            Some(ItemDocData {
                entity: eid,
                anchor,
                name,
                kind,
                signature,
                facts,
                summary: item_doc.as_ref().and_then(|d| d.summary.clone()),
                markdown: item_doc
                    .as_ref()
                    .map(|d| strip_setup_fences(&d.raw_markdown))
                    .unwrap_or_default(),
                params,
                return_type,
                return_doc,
                return_fields,
                fields,
                variants,
                trait_methods,
                resolved_links,
                line_range: node_line_range(tokens, tree, e.node),
            })
        };

        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != file || e.owner.is_some() {
                continue;
            }
            if e.kind == EntityKind::Extension {
                if is_extension_private(session, file, tokens, tree, eid) {
                    continue;
                }
                let ext_doc = session.entity_doc(eid);
                let mut methods = Vec::new();
                for mraw in 0..session.entities.len() {
                    let meid = EntityId::new(mraw as i32);
                    let me = *session.entities.get(meid);
                    if me.file == file
                        && me.owner == Some(eid)
                        && let Some(item) = build_item(meid)
                    {
                        methods.push(item);
                    }
                }
                if methods.is_empty() && ext_doc.is_none() {
                    continue;
                }
                let header = extend_header(tokens, tree, e.node);
                let mut ext_links = Vec::new();
                if let Some(d) = &ext_doc {
                    collect_resolved_links(session, file, None, d, &slug_of, &mut ext_links);
                }
                extensions.push(ExtensionDocData {
                    anchor: format!("extend-{}", eid.index()),
                    header,
                    markdown: ext_doc
                        .as_ref()
                        .map(|d| strip_setup_fences(&d.raw_markdown))
                        .unwrap_or_default(),
                    resolved_links: ext_links,
                    methods,
                    line_range: node_line_range(tokens, tree, e.node),
                });
                continue;
            }
            if matches!(
                e.kind,
                EntityKind::Import(_) | EntityKind::Comptime | EntityKind::Instance
            ) {
                continue;
            }
            if let Some(item) = build_item(eid) {
                items.push(item);
            }
        }

        let source_name = format!("{}.dk", module_path.replace('.', "/"));
        let source_text = tokens.source.as_str().to_owned();
        modules.push(ModuleDocData {
            file,
            module_path,
            slug,
            source_name,
            source_text,
            summary,
            markdown,
            resolved_links: module_links,
            items,
            extensions,
        });
    }

    modules.sort_by(|a, b| a.module_path.cmp(&b.module_path));
    modules
}

fn is_node_private(session: &Session, tokens: &Tokens, tree: &Tree, node: NodeId) -> bool {
    let attrs = tree.child(node, 0);
    tree.kind(attrs) == K::Attrs && tree.attr(tokens, attrs, session.common.private).is_some()
}

fn is_member_hidden(
    session: &Session,
    file: FileId,
    tokens: &Tokens,
    tree: &Tree,
    node: NodeId,
) -> bool {
    is_node_private(session, tokens, tree, node)
        || session.member_doc(file, node).is_some_and(|d| d.hidden)
}

fn is_entity_public(session: &Session, eid: EntityId) -> bool {
    let e = session.entities.get(eid);
    e.visibility == Visibility::Public && !session.entity_doc(eid).is_some_and(|d| d.hidden)
}

fn is_id_private_in_file(session: &Session, file: FileId, id: IdentifierId) -> bool {
    match lookup(&session.sources, &session.entities, file, id) {
        Lookup::Found(list) if !list.is_empty() => {
            list.iter().all(|&eid| !is_entity_public(session, eid))
        }
        _ => false,
    }
}

fn is_name_private_in_file(session: &Session, file: FileId, name: &str) -> bool {
    let id = session.stores.identifiers().intern(name);
    is_id_private_in_file(session, file, id)
}

fn head_type_id(tokens: &Tokens, tree: &Tree, node: NodeId) -> Option<IdentifierId> {
    let name_node = match tree.kind(node) {
        K::Name => node,
        K::Call => tree.child(node, 0),
        _ => return None,
    };
    if tree.kind(name_node) != K::Name {
        return None;
    }
    let tok = tree.token(name_node)?;
    (tokens.get_kind(tok) == Tok::Identifier).then(|| tokens.get_identifier(tok))
}

fn is_extension_private(
    session: &Session,
    file: FileId,
    tokens: &Tokens,
    tree: &Tree,
    ext_eid: EntityId,
) -> bool {
    let e = session.entities.get(ext_eid);
    if e.visibility != Visibility::Public || session.entity_doc(ext_eid).is_some_and(|d| d.hidden) {
        return true;
    }
    if tree.kind(e.node) != K::Extend {
        return false;
    }
    // Hide extensions targeting a private or `@doc(hidden)` type.
    let target = tree.child(e.node, 0);
    if let Some(tid) = head_type_id(tokens, tree, target)
        && is_id_private_in_file(session, file, tid)
    {
        return true;
    }
    // Hide trait conformance extensions (`extend PublicType: PrivateTrait`) when every trait in `: ...` is private/hidden.
    let supers = tree.child(e.node, 1);
    if tree.kind(supers) == K::Supers {
        let mut saw_trait = false;
        let mut all_private = true;
        for tr in tree.nodes(supers) {
            if let Some(tr_id) = head_type_id(tokens, tree, tr) {
                saw_trait = true;
                if !is_id_private_in_file(session, file, tr_id) {
                    all_private = false;
                    break;
                }
            }
        }
        if saw_trait && all_private {
            return true;
        }
    }
    false
}

fn collect_resolved_links(
    session: &Session,
    file: FileId,
    owner: Option<EntityId>,
    block: &DocBlock,
    slug_of: &impl Fn(FileId) -> (String, String),
    out: &mut Vec<(String, String)>,
) {
    for link in &block.links {
        let href = match resolve_link(session, file, owner, &link.raw_target) {
            ResolvedLink::Entity(target) => {
                if !is_entity_public(session, target) {
                    continue;
                }
                let te = session.entities.get(target);
                let (_, tslug) = slug_of(te.file);
                let tname = te
                    .name
                    .map(|id| session.stores.identifiers().get(id).to_owned())
                    .unwrap_or_default();
                let kind = match te.kind {
                    EntityKind::Function(_) => "fn",
                    EntityKind::Struct => "struct",
                    EntityKind::Enum => "enum",
                    EntityKind::Union => "union",
                    EntityKind::Trait => "trait",
                    EntityKind::Constant => "const",
                    EntityKind::Variable => "var",
                    _ => "item",
                };
                if te.file == file {
                    format!("#{kind}-{}-{}", sanitize_id(&tname), target.index())
                } else {
                    format!("{tslug}.html#{kind}-{}-{}", sanitize_id(&tname), target.index())
                }
            }
            ResolvedLink::Module(m) => {
                if session.file_doc(m).is_some_and(|d| d.hidden) {
                    continue;
                }
                let (_, tslug) = slug_of(m);
                format!("{tslug}.html")
            }
            ResolvedLink::Field { owner: o, .. } | ResolvedLink::Variant { owner: o, .. } => {
                if !is_entity_public(session, o) {
                    continue;
                }
                let te = session.entities.get(o);
                let (_, tslug) = slug_of(te.file);
                let tname = te
                    .name
                    .map(|id| session.stores.identifiers().get(id).to_owned())
                    .unwrap_or_default();
                let kind = if te.kind == EntityKind::Enum {
                    "enum"
                } else {
                    "struct"
                };
                if te.file == file {
                    format!("#{kind}-{}-{}", sanitize_id(&tname), o.index())
                } else {
                    format!("{tslug}.html#{kind}-{}-{}", sanitize_id(&tname), o.index())
                }
            }
            _ => continue,
        };
        if !out.iter().any(|(k, _)| k == &link.raw_target) {
            out.push((link.raw_target.clone(), href));
        }
    }
}

/// Renders Markdown files (`index.md` + `<slug>.md` per module).
pub fn render_markdown(modules: &[ModuleDocData]) -> Vec<(String, String)> {
    let mut files = Vec::with_capacity(modules.len() + 1);

    let mut index = String::from("# Documentation Index\n\n");
    for m in modules {
        let _ = write!(index, "- [`{}`]({}.md)", m.module_path, m.slug);
        if let Some(s) = &m.summary {
            let _ = write!(index, " — {s}");
        }
        index.push('\n');
    }
    files.push(("index.md".to_owned(), index));

    for m in modules {
        let mut out = format!("# Module `{}`\n\n", m.module_path);
        if !m.markdown.is_empty() {
            out.push_str(&m.markdown);
            out.push_str("\n\n");
        }
        for item in &m.items {
            let _ = writeln!(out, "## `{}` (`{}`)\n", item.name, item.kind);
            let badges = item.facts.badges();
            if !badges.is_empty() {
                let _ = writeln!(
                    out,
                    "{}\n",
                    badges
                        .iter()
                        .map(|b| format!("`{b}`"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            let _ = writeln!(out, "```dark\n{}\n```\n", item.signature);
            if let Some(usage) = &item.facts.syntax_usage {
                let _ = writeln!(out, "Syntax: `{usage}`\n");
            }
            if !item.markdown.is_empty() {
                out.push_str(&item.markdown);
                out.push_str("\n\n");
            }
            if !item.params.is_empty() {
                out.push_str("### Parameters\n\n| Parameter | Type | Description |\n|---|---|---|\n");
                for p in &item.params {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | {} |",
                        p.name,
                        p.ty,
                        p.doc.as_deref().unwrap_or("").replace('\n', " ")
                    );
                }
                out.push('\n');
            }
            if let Some(ret) = &item.return_doc {
                let _ = writeln!(out, "### Returns\n\n{ret}\n");
            }
            if !item.return_fields.is_empty() {
                out.push_str("### Return Fields\n\n| Field | Type | Description |\n|---|---|---|\n");
                for rf in &item.return_fields {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | {} |",
                        rf.name,
                        rf.ty,
                        rf.doc.as_deref().unwrap_or("").replace('\n', " ")
                    );
                }
                out.push('\n');
            }
            if !item.fields.is_empty() {
                out.push_str("### Fields\n\n| Field | Type | Description |\n|---|---|---|\n");
                for f in &item.fields {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | {} |",
                        f.name,
                        f.ty,
                        f.doc.as_deref().unwrap_or("").replace('\n', " ")
                    );
                }
                out.push('\n');
            }
            if !item.variants.is_empty() {
                out.push_str("### Variants\n\n| Variant | Payload | Description |\n|---|---|---|\n");
                for v in &item.variants {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | {} |",
                        v.name,
                        v.ty,
                        v.doc.as_deref().unwrap_or("").replace('\n', " ")
                    );
                }
                out.push('\n');
            }
            if !item.facts.conformances.is_empty() {
                let _ = writeln!(
                    out,
                    "Implements: {}\n",
                    item.facts
                        .conformances
                        .iter()
                        .map(|c| format!("`{c}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
        }
        files.push((format!("{}.md", m.slug), out));
    }

    files
}

/// Renders machine-readable JSON for external tools, IDEs, and `core/meta` doc tooling.
pub fn render_json(modules: &[ModuleDocData]) -> String {
    let mut out = String::from("{\n  \"modules\": [\n");
    for (mi, m) in modules.iter().enumerate() {
        if mi > 0 {
            out.push_str(",\n");
        }
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "      \"path\": {},", json_str(&m.module_path));
        let _ = writeln!(out, "      \"slug\": {},", json_str(&m.slug));
        let _ = writeln!(
            out,
            "      \"summary\": {},",
            m.summary.as_deref().map_or_else(|| "null".to_owned(), json_str)
        );
        let _ = writeln!(out, "      \"markdown\": {},", json_str(&m.markdown));
        out.push_str("      \"items\": [\n");
        for (ii, item) in m.items.iter().enumerate() {
            if ii > 0 {
                out.push_str(",\n");
            }
            let _ = writeln!(out, "        {{");
            let _ = writeln!(out, "          \"name\": {},", json_str(&item.name));
            let _ = writeln!(out, "          \"kind\": {},", json_str(item.kind));
            let _ = writeln!(out, "          \"anchor\": {},", json_str(&item.anchor));
            let _ = writeln!(out, "          \"signature\": {},", json_str(&item.signature));
            let _ = writeln!(
                out,
                "          \"badges\": [{}],",
                item.facts
                    .badges()
                    .iter()
                    .map(|b| json_str(b))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let _ = writeln!(
                out,
                "          \"summary\": {},",
                item.summary
                    .as_deref()
                    .map_or_else(|| "null".to_owned(), json_str)
            );
            let _ = writeln!(out, "          \"markdown\": {},", json_str(&item.markdown));
            let _ = writeln!(
                out,
                "          \"return_doc\": {},",
                item.return_doc
                    .as_deref()
                    .map_or_else(|| "null".to_owned(), json_str)
            );
            let _ = writeln!(
                out,
                "          \"params\": [{}],",
                item.params
                    .iter()
                    .map(member_json)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let _ = writeln!(
                out,
                "          \"return_fields\": [{}],",
                item.return_fields
                    .iter()
                    .map(member_json)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let _ = writeln!(
                out,
                "          \"fields\": [{}],",
                item.fields
                    .iter()
                    .map(member_json)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let _ = writeln!(
                out,
                "          \"variants\": [{}]",
                item.variants
                    .iter()
                    .map(member_json)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            out.push_str("        }");
        }
        out.push_str("\n      ]\n    }");
    }
    out.push_str("\n  ]\n}\n");
    out
}

fn member_json(m: &MemberEntry) -> String {
    format!(
        "{{\"name\": {}, \"type\": {}, \"doc\": {}}}",
        json_str(&m.name),
        json_str(&m.ty),
        m.doc.as_deref().map_or_else(|| "null".to_owned(), json_str)
    )
}

const LAYOUT_HTML: &str = include_str!("site/layout.html");
const SRC_LAYOUT_HTML: &str = include_str!("site/src-layout.html");
const STYLE_CSS: &str = include_str!("site/style.css");
const APP_JS: &str = include_str!("site/app.js");
const SRC_VIEWER_JS: &str = include_str!("site/src-viewer.js");

fn is_dedicated_page_kind(kind: &str) -> bool {
    matches!(kind, "struct" | "enum" | "union" | "trait")
}

#[derive(Clone, Debug)]
struct TraitImplRef {
    trait_name: String,
    trait_page: Option<String>,
    ext_mod: usize,
    ext_idx: usize,
}

#[derive(Clone, Debug)]
struct ImplementorRef {
    type_mod: usize,
    type_item: usize,
    type_page: String,
    ext_mod: usize,
    ext_idx: usize,
}

#[derive(Clone, Debug)]
struct RelatedFnRef {
    fn_mod: usize,
    fn_item: usize,
    relation: &'static str, // "ucs" | "operator" | "constructor"
}

struct SiteIndex {
    /// `(mod_idx, item_idx)` -> dedicated page filename (`<slug>.<kind>.<name>.html`).
    type_pages: HashMap<(usize, usize), String>,
    /// `(mod_slug, anchor)` -> canonical href (e.g. `core_option.enum.Option.html` or `...html#fn-isSome-5`).
    anchor_to_href: HashMap<(String, String), String>,
    /// `(ext_mod_idx, ext_idx)` attached to a documented type page (omitted from module blanket section).
    attached_exts: HashSet<(usize, usize)>,
    /// Inherent `extend T` blocks per `(type_mod, type_item)` across all modules.
    inherent_exts: HashMap<(usize, usize), Vec<(usize, usize)>>,
    /// Trait `extend T: Trait` blocks per `(type_mod, type_item)` across all modules.
    trait_impls: HashMap<(usize, usize), Vec<TraitImplRef>>,
    /// Implementing types per `(trait_mod, trait_item)` across all modules.
    implementors: HashMap<(usize, usize), Vec<ImplementorRef>>,
    /// Universal-call-syntax (1st param `T`) and constructor/operator functions per `(type_mod, type_item)`.
    related_fns: HashMap<(usize, usize), Vec<RelatedFnRef>>,
    /// Linkable type/trait/primitive-alias names (`name -> [(mod_idx, href)]`) for clickable code tokens.
    linkable_types: HashMap<String, Vec<(usize, String)>>,
}

/// Extracts `(target_name, trait_names)` from an extension header such as
/// `extend Option($T)`, `extend str: FromStringLiteral`, or `extend Point: Eq, Display where ...`.
fn parse_extend_header(header: &str) -> (String, Vec<String>) {
    let rest = header.strip_prefix("extend ").unwrap_or(header).trim();
    // Strip trailing `where ...` clause outside parentheses.
    let before_where = strip_top_level_keyword(rest, "where").trim();
    let (target_part, traits_part) = split_top_level_colon(before_where);
    let target = extract_head_ident(target_part);
    let mut traits = Vec::new();
    if let Some(tr_str) = traits_part {
        for seg in split_top_level_commas(tr_str) {
            let name = extract_head_ident(seg);
            if !name.is_empty() && !name.starts_with('$') {
                traits.push(name);
            }
        }
    }
    (target, traits)
}

fn strip_top_level_keyword<'a>(s: &'a str, kw: &str) -> &'a str {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            _ if depth == 0 && s[i..].starts_with(kw) => {
                let before_ok =
                    i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let after = i + kw.len();
                let after_ok = after >= bytes.len()
                    || !(bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_');
                if before_ok && after_ok {
                    return &s[..i];
                }
            }
            _ => {}
        }
        i += 1;
    }
    s
}

fn split_top_level_colon(s: &str) -> (&str, Option<&str>) {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b':' if depth == 0 => {
                if bytes.get(i + 1) == Some(&b':') {
                    i += 2;
                    continue;
                }
                return (&s[..i], Some(&s[i + 1..]));
            }
            _ => {}
        }
        i += 1;
    }
    (s, None)
}

/// Extracts the leading type identifier from a type expression, stripping passing modes
/// (`in`, `inout`, `out`, `move`), leading `$`, and generic argument lists `(...)`.
fn extract_head_ident(ty: &str) -> String {
    let mut s = ty.trim();
    loop {
        if let Some(rest) = s.strip_prefix("inout ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("in ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("out ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("move ") {
            s = rest.trim_start();
        } else {
            break;
        }
    }
    if s.starts_with('$') || s.starts_with('(') || s.starts_with("fn") {
        return String::new();
    }
    let head: String = s
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    // If qualified (`foo.Bar`), take the trailing segment.
    if s[head.len()..].starts_with('.') {
        let mut rest = &s[head.len() + 1..];
        let mut last = head;
        while !rest.is_empty() {
            let seg: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if seg.is_empty() {
                break;
            }
            let after = &rest[seg.len()..];
            last = seg;
            if let Some(next) = after.strip_prefix('.') {
                rest = next;
            } else {
                break;
            }
        }
        return last;
    }
    head
}

impl SiteIndex {
    fn build(modules: &[ModuleDocData]) -> Self {
        let mut type_pages = HashMap::new();
        let mut name_to_targets: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        let mut anchor_to_href = HashMap::new();
        let mut linkable_types: HashMap<String, Vec<(usize, String)>> = HashMap::new();
        let mut used_filenames: HashSet<String> = HashSet::new();

        for (mi, m) in modules.iter().enumerate() {
            for (ii, item) in m.items.iter().enumerate() {
                if is_dedicated_page_kind(item.kind) {
                    let base = format!("{}.{}.{}.html", m.slug, item.kind, sanitize_id(&item.name));
                    let page = if used_filenames.insert(base.clone()) {
                        base
                    } else {
                        let disambig = format!(
                            "{}.{}.{}_{}.html",
                            m.slug,
                            item.kind,
                            sanitize_id(&item.name),
                            item.entity.index()
                        );
                        used_filenames.insert(disambig.clone());
                        disambig
                    };
                    type_pages.insert((mi, ii), page.clone());
                    name_to_targets
                        .entry(item.name.clone())
                        .or_default()
                        .push((mi, ii));
                    linkable_types
                        .entry(item.name.clone())
                        .or_default()
                        .push((mi, page.clone()));
                    anchor_to_href.insert((m.slug.clone(), item.anchor.clone()), page);
                } else if matches!(item.kind, "const" | "fn")
                    && (is_dark_prim_type(&item.name)
                        || item
                            .name
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_uppercase()))
                {
                    let href = format!("{}.html#{}", m.slug, item.anchor);
                    let list = linkable_types.entry(item.name.clone()).or_default();
                    if !list.iter().any(|(m_i, _)| *m_i == mi) {
                        list.push((mi, href));
                    }
                }
            }
        }

        let resolve_target = |name: &str, prefer_mod: usize, only_trait: bool| -> Option<(usize, usize)> {
            if name.is_empty() {
                return None;
            }
            let cands = name_to_targets.get(name)?;
            let matching: Vec<(usize, usize)> = cands
                .iter()
                .copied()
                .filter(|&(mi, ii)| !only_trait || modules[mi].items[ii].kind == "trait")
                .collect();
            if matching.is_empty() {
                return None;
            }
            if let Some(&same) = matching.iter().find(|&&(mi, _)| mi == prefer_mod) {
                return Some(same);
            }
            if matching.len() == 1 {
                return Some(matching[0]);
            }
            None
        };

        let mut attached_exts = HashSet::new();
        let mut inherent_exts: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
        let mut trait_impls: HashMap<(usize, usize), Vec<TraitImplRef>> = HashMap::new();
        let mut implementors: HashMap<(usize, usize), Vec<ImplementorRef>> = HashMap::new();

        for (mi, m) in modules.iter().enumerate() {
            for (ei, ext) in m.extensions.iter().enumerate() {
                let (target_name, trait_names) = parse_extend_header(&ext.header);
                let target = resolve_target(&target_name, mi, false);
                if let Some((tmi, tii)) = target {
                    attached_exts.insert((mi, ei));
                    let target_page = type_pages[&(tmi, tii)].clone();
                    for method in &ext.methods {
                        anchor_to_href.insert(
                            (m.slug.clone(), method.anchor.clone()),
                            format!("{target_page}#{}", method.anchor),
                        );
                    }
                    if trait_names.is_empty() {
                        inherent_exts.entry((tmi, tii)).or_default().push((mi, ei));
                    } else {
                        for tr_name in trait_names {
                            let tr_target = resolve_target(&tr_name, mi, true);
                            let tr_page = tr_target.and_then(|k| type_pages.get(&k).cloned());
                            trait_impls
                                .entry((tmi, tii))
                                .or_default()
                                .push(TraitImplRef {
                                    trait_name: tr_name,
                                    trait_page: tr_page,
                                    ext_mod: mi,
                                    ext_idx: ei,
                                });
                            if let Some((tr_mi, tr_ii)) = tr_target {
                                implementors
                                    .entry((tr_mi, tr_ii))
                                    .or_default()
                                    .push(ImplementorRef {
                                        type_mod: tmi,
                                        type_item: tii,
                                        type_page: target_page.clone(),
                                        ext_mod: mi,
                                        ext_idx: ei,
                                    });
                            }
                        }
                    }
                }
            }
        }

        // Universal Call Syntax (first parameter) + related constructors/operators (return type).
        const GENERIC_RETURN_SKIP: &[&str] = &["Option", "Result", "Code", "Slice"];
        let mut related_fns: HashMap<(usize, usize), Vec<RelatedFnRef>> = HashMap::new();

        for (mi, m) in modules.iter().enumerate() {
            for (ii, item) in m.items.iter().enumerate() {
                if item.kind != "fn" {
                    continue;
                }
                if item.facts.flavour == Some(Flavour::Syntax) {
                    continue;
                }
                // 1. Universal Call Syntax: 1st parameter has concrete type `T`.
                let mut ucs_target = None;
                if let Some(first_param) = item.params.first() {
                    let head = extract_head_ident(&first_param.ty);
                    if let Some(target) = resolve_target(&head, mi, false) {
                        ucs_target = Some(target);
                        let list = related_fns.entry(target).or_default();
                        if !list.iter().any(|r| r.fn_mod == mi && r.fn_item == ii) {
                            list.push(RelatedFnRef {
                                fn_mod: mi,
                                fn_item: ii,
                                relation: "ucs",
                            });
                        }
                    }
                }
                // 2. Constructor / operator returning `T`.
                if let Some(ret_ty) = &item.return_type {
                    let head = extract_head_ident(ret_ty);
                    if !GENERIC_RETURN_SKIP.contains(&head.as_str())
                        && let Some(target) = resolve_target(&head, mi, false)
                        && Some(target) != ucs_target
                    {
                        let rel = if item.facts.flavour == Some(Flavour::Op) {
                            "operator"
                        } else {
                            "constructor"
                        };
                        let list = related_fns.entry(target).or_default();
                        if !list.iter().any(|r| r.fn_mod == mi && r.fn_item == ii) {
                            list.push(RelatedFnRef {
                                fn_mod: mi,
                                fn_item: ii,
                                relation: rel,
                            });
                        }
                    }
                }
            }
        }

        SiteIndex {
            type_pages,
            anchor_to_href,
            attached_exts,
            inherent_exts,
            trait_impls,
            implementors,
            related_fns,
            linkable_types,
        }
    }

    /// Builds a per-page map of type identifier -> relative href for clickable types inside code blocks.
    fn type_links_for(&self, mod_idx: usize, current_page: &str) -> HashMap<String, String> {
        let mut map = HashMap::with_capacity(self.linkable_types.len());
        let page_prefix = format!("{current_page}#");
        for (name, candidates) in &self.linkable_types {
            let chosen = candidates
                .iter()
                .find(|(mi, _)| *mi == mod_idx)
                .or_else(|| (candidates.len() == 1).then(|| &candidates[0]));
            if let Some((_, href)) = chosen {
                if href == current_page {
                    continue;
                }
                let rel = href
                    .strip_prefix(&page_prefix)
                    .map(|frag| format!("#{frag}"))
                    .unwrap_or_else(|| href.clone());
                map.insert(name.clone(), rel);
            }
        }
        map
    }

    fn rebase_links(
        &self,
        links: &[(String, String)],
        current_page: &str,
        owner_slug: &str,
    ) -> Vec<(String, String)> {
        links
            .iter()
            .map(|(raw, href)| {
                let resolved = if let Some(anchor) = href.strip_prefix('#') {
                    self.resolve_anchor_href(raw, owner_slug, anchor, current_page)
                } else if let Some((slug, anchor)) = href.split_once(".html#") {
                    self.resolve_anchor_href(raw, slug, anchor, current_page)
                } else {
                    href.clone()
                };
                (raw.clone(), resolved)
            })
            .collect()
    }

    fn resolve_anchor_href(
        &self,
        raw: &str,
        slug: &str,
        anchor: &str,
        current_page: &str,
    ) -> String {
        if let Some(canonical) = self
            .anchor_to_href
            .get(&(slug.to_owned(), anchor.to_owned()))
        {
            // If linking to a specific field or variant (`Type.member`), target its row anchor directly.
            let member_frag = if !canonical.contains('#')
                && let Some((_, member)) = raw.rsplit_once('.')
                && !member.is_empty()
                // `std.thread.ThreadLocal` is a type written with its path, not a member of it
                && !canonical.ends_with(&format!(".{member}.html"))
            {
                let prefix = if canonical.contains(".enum.") {
                    "variant-"
                } else if canonical.contains(".struct.") || canonical.contains(".union.") {
                    "field-"
                } else if canonical.contains(".trait.") {
                    "member-"
                } else {
                    ""
                };
                if !prefix.is_empty() {
                    Some(format!("{prefix}{}", sanitize_id(member)))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(frag) = member_frag {
                if canonical == current_page {
                    return format!("#{frag}");
                }
                return format!("{canonical}#{frag}");
            }

            if canonical == current_page {
                return "#main-content".to_owned();
            }
            if let Some(frag) = canonical.strip_prefix(&format!("{current_page}#")) {
                return format!("#{frag}");
            }
            return canonical.clone();
        }
        let mod_page = format!("{slug}.html");
        if current_page == mod_page {
            format!("#{anchor}")
        } else {
            format!("{mod_page}#{anchor}")
        }
    }
}

/// Renders a scaffolded Rustdoc-style static HTML documentation site:
/// - `assets/style.css`, `assets/app.js`, `assets/src-viewer.js`, `assets/search-index.js`
/// - `search-index.json`
/// - `index.html` (package overview & module directory)
/// - `<slug>.html` per module (categorized Rustdoc overview + free functions, operators, constants)
/// - `<slug>.<kind>.<name>.html` per struct / enum / union / trait (dedicated Rustdoc page with
///   type side-panel listing Fields/Variants, Methods, Trait Implementations, and UCS Functions)
/// - `src/<slug>.html` + `src/<slug>.js` per module (virtualized line-by-line source viewer)
pub fn render_html(modules: &[ModuleDocData]) -> Vec<(String, String)> {
    let index = SiteIndex::build(modules);
    let mut files = Vec::with_capacity(modules.len() * 3 + index.type_pages.len() + 6);

    // 1. Static site assets (written once, shared by every page).
    files.push(("assets/style.css".to_owned(), STYLE_CSS.to_owned()));
    files.push(("assets/app.js".to_owned(), APP_JS.to_owned()));
    files.push(("assets/src-viewer.js".to_owned(), SRC_VIEWER_JS.to_owned()));

    // 2. Search index (`search-index.json` + `assets/search-index.js` so `file://` works too).
    let mut search_entries = Vec::new();
    for (mi, m) in modules.iter().enumerate() {
        search_entries.push(format!(
            "{{\"name\": {}, \"kind\": \"module\", \"href\": {}, \"summary\": {}}}",
            json_str(&m.module_path),
            json_str(&format!("{}.html", m.slug)),
            json_str(&plain_summary(m.summary.as_deref().unwrap_or("")))
        ));
        for (ii, item) in m.items.iter().enumerate() {
            let href = index
                .type_pages
                .get(&(mi, ii))
                .cloned()
                .unwrap_or_else(|| format!("{}.html#{}", m.slug, item.anchor));
            search_entries.push(format!(
                "{{\"name\": {}, \"kind\": {}, \"href\": {}, \"summary\": {}}}",
                json_str(&format!("{}.{}", m.module_path, item.name)),
                json_str(item.kind),
                json_str(&href),
                json_str(&plain_summary(item.summary.as_deref().unwrap_or("")))
            ));
        }
        for ext in &m.extensions {
            let (target_short, _) = parse_extend_header(&ext.header);
            for method in &ext.methods {
                let qname = if target_short.is_empty() || target_short.starts_with('$') {
                    format!("{}.{}", m.module_path, method.name)
                } else {
                    format!("{}.{target_short}.{}", m.module_path, method.name)
                };
                let href = index
                    .anchor_to_href
                    .get(&(m.slug.clone(), method.anchor.clone()))
                    .cloned()
                    .unwrap_or_else(|| format!("{}.html#{}", m.slug, method.anchor));
                search_entries.push(format!(
                    "{{\"name\": {}, \"kind\": {}, \"href\": {}, \"summary\": {}}}",
                    json_str(&qname),
                    json_str("method"),
                    json_str(&href),
                    json_str(&plain_summary(method.summary.as_deref().unwrap_or("")))
                ));
            }
        }
    }
    for (name, href) in super::book::search_entries() {
        search_entries.push(format!(
            "{{\"name\": {}, \"kind\": \"guide\", \"href\": {}, \"summary\": \"\"}}",
            json_str(&name),
            json_str(&href)
        ));
    }
    let search_json = format!("[\n  {}\n]\n", search_entries.join(",\n  "));
    files.push(("search-index.json".to_owned(), search_json.clone()));
    files.push((
        "assets/search-index.js".to_owned(),
        format!("window.DARK_DOC_INDEX = {search_json};\n"),
    ));

    // Group modules by package prefix (e.g. `std`, `app`).
    let packages = group_by_package(modules);
    let site_name = if packages.iter().any(|(p, _)| *p == "std") {
        "Dark Stdlib"
    } else {
        "Dark Docs"
    };

    // 3. `index.html` — Hero + package overview cards.
    let total_items: usize = modules.iter().map(|m| m.items.len()).sum();
    let total_methods: usize = modules
        .iter()
        .flat_map(|m| &m.extensions)
        .map(|e| e.methods.len())
        .sum();

    let mut index_body = String::new();
    index_body.push_str("<section class=\"hero\">\n");
    index_body.push_str("  <div class=\"page-eyebrow\">API Reference</div>\n");
    let _ = writeln!(index_body, "  <h1>{site_name} Documentation</h1>");
    index_body.push_str(
        "  <div class=\"lead\"><p>Browse every package, module, type, trait, operator, and extension method. Click any struct, enum, union, or trait to explore its fields, methods, trait implementations, and universal-call functions. Use <kbd>⌘K</kbd> or <kbd>/</kbd> anywhere to jump straight to a symbol.</p></div>\n",
    );
    let _ = writeln!(
        index_body,
        "  <div class=\"hero-stats\">\
         <div class=\"stat-pill\"><strong>{}</strong> packages</div>\
         <div class=\"stat-pill\"><strong>{}</strong> modules</div>\
         <div class=\"stat-pill\"><strong>{}</strong> declarations</div>\
         <div class=\"stat-pill\"><strong>{}</strong> extension methods</div>\
         </div>",
        packages.len(),
        modules.len(),
        total_items,
        total_methods
    );
    index_body.push_str("</section>\n");
    index_body.push_str(&super::book::index_cards());

    for (pkg, pkg_mods) in &packages {
        let pkg_desc = match *pkg {
            "std" => "Core primitives, arithmetic, control-flow forms, reflection, metaprogramming, allocators, collections, and standard I/O.",
            _ => "Package modules and public declarations.",
        };
        index_body.push_str("<section class=\"pkg-section\">\n");
        let _ = writeln!(
            index_body,
            "  <div class=\"pkg-section-head\"><h2><code>{}</code></h2><p class=\"pkg-section-desc\">{}</p></div>",
            html_escape(pkg),
            html_escape(pkg_desc)
        );
        index_body.push_str("  <div class=\"module-grid\">\n");
        for m in pkg_mods {
            let short = m
                .module_path
                .strip_prefix(&format!("{pkg}."))
                .unwrap_or(&m.module_path);
            let sym_count = m.items.len()
                + m.extensions.iter().map(|e| e.methods.len()).sum::<usize>();
            let sym_word = if sym_count == 1 { "symbol" } else { "symbols" };
            let _ = writeln!(index_body, "    <div class=\"module-card\">");
            let _ = writeln!(
                index_body,
                "      <div class=\"module-card-head\"><a class=\"module-card-title\" href=\"{}.html\">{}</a><span class=\"module-card-meta\">{sym_count} {sym_word}</span></div>",
                html_escape(&m.slug),
                html_escape(short),
            );
            if let Some(s) = &m.summary {
                let index_links = index.rebase_links(&m.resolved_links, "index.html", &m.slug);
                let _ = writeln!(
                    index_body,
                    "      <p class=\"module-card-summary\">{}</p>",
                    inline_md_to_html(s, &index_links)
                );
            }
            index_body.push_str("    </div>\n");
        }
        index_body.push_str("  </div>\n</section>\n");
    }

    let index_sidebar = build_sidebar_html(&packages, None);
    let index_crumb = "<span class=\"crumb-current\">Overview</span>";
    files.push((
        "index.html".to_owned(),
        render_layout(
            &format!("{site_name} — Dark Documentation"),
            site_name,
            "is-index",
            index_crumb,
            &index_sidebar,
            &index_body,
            "",
            "",
        ),
    ));

    files.extend(super::book::pages(site_name));

    // 4. Per-module HTML pages (categorized Rustdoc overview) + dedicated per-type/trait pages
    for (mi, m) in modules.iter().enumerate() {
        let (pkg, short) = m
            .module_path
            .split_once('.')
            .unwrap_or(("module", &m.module_path));
        let mod_page = format!("{}.html", m.slug);
        let src_page = format!("src/{}.html", m.slug);
        let mod_type_links = index.type_links_for(mi, &mod_page);

        let mut body = String::new();
        let _ = writeln!(
            body,
            "<div class=\"page-eyebrow\">Package {}</div>\n<div class=\"module-head-row\"><h1><code>{}</code></h1><a class=\"src-link\" href=\"{}\" title=\"View full source file\">source</a></div>",
            html_escape(pkg),
            html_escape(&m.module_path),
            html_escape(&src_page),
        );
        if !m.markdown.is_empty() {
            let mod_links = index.rebase_links(&m.resolved_links, &mod_page, &m.slug);
            body.push_str("<div class=\"lead\">\n");
            body.push_str(&markdown_to_html(&m.markdown, &mod_links, &mod_type_links));
            body.push_str("</div>\n");
        }

        // Partition items by category for Rustdoc-style grouping.
        let mut structs = Vec::new();
        let mut enums = Vec::new();
        let mut unions = Vec::new();
        let mut traits = Vec::new();
        let mut functions = Vec::new();
        let mut operators = Vec::new();
        let mut constants = Vec::new();

        for (ii, item) in m.items.iter().enumerate() {
            match item.kind {
                "struct" => structs.push((ii, item)),
                "enum" => enums.push((ii, item)),
                "union" => unions.push((ii, item)),
                "trait" => traits.push((ii, item)),
                "fn" => functions.push((ii, item)),
                "operator" => operators.push((ii, item)),
                _ => constants.push((ii, item)),
            }
        }

        let mut toc = Vec::new();

        // Render dedicated-page categories (Structs, Enums, Unions, Traits) as clean Rustdoc directories.
        let type_groups: &[(&str, &str, &[(usize, &ItemDocData)])] = &[
            ("sec-structs", "Structs", &structs),
            ("sec-enums", "Enums", &enums),
            ("sec-unions", "Unions", &unions),
            ("sec-traits", "Traits", &traits),
        ];
        for &(sec_id, title, group) in type_groups {
            if group.is_empty() {
                continue;
            }
            toc.push((sec_id.to_owned(), title.to_owned(), false));
            let _ = writeln!(
                body,
                "<section class=\"dir-section\" id=\"{sec_id}\">\n  <div class=\"section-divider\">{title}</div>\n  <div class=\"item-dir\">"
            );
            for &(ii, item) in group {
                let page = &index.type_pages[&(mi, ii)];
                let meta_pills = item_directory_meta_pills(modules, &index, mi, ii, item);
                let item_links = index.rebase_links(&item.resolved_links, &mod_page, &m.slug);
                let summary_html = item
                    .summary
                    .as_deref()
                    .map(|s| inline_md_to_html(s, &item_links))
                    .unwrap_or_default();
                let _ = writeln!(
                    body,
                    "    <div class=\"item-dir-row\">\n      <div class=\"item-dir-head\"><span class=\"item-dir-left\"><span class=\"kind\" data-kind=\"{}\">{}</span><a class=\"item-dir-name\" href=\"{}\">{}</a></span>{meta_pills}</div>\n      {}</div>",
                    html_escape(item.kind),
                    html_escape(item.kind),
                    html_escape(page),
                    html_escape(&item.name),
                    if summary_html.is_empty() {
                        String::new()
                    } else {
                        format!("<div class=\"item-dir-summary\">{summary_html}</div>\n    ")
                    },
                );
            }
            body.push_str("  </div>\n</section>\n");
        }

        // Render inline categories (Functions, Operators, Constants & Type Aliases).
        let inline_groups: &[(&str, &str, &[(usize, &ItemDocData)])] = &[
            ("sec-functions", "Functions", &functions),
            ("sec-operators", "Operators", &operators),
            ("sec-constants", "Constants &amp; Types", &constants),
        ];
        for &(sec_id, title, group) in inline_groups {
            if group.is_empty() {
                continue;
            }
            let plain_title = title.replace("&amp;", "&");
            toc.push((sec_id.to_owned(), plain_title, false));
            let _ = writeln!(
                body,
                "<div class=\"section-divider\" id=\"{sec_id}\">{title}</div>"
            );
            for &(_, item) in group {
                toc.push((item.anchor.clone(), item.name.clone(), true));
                let item_links = index.rebase_links(&item.resolved_links, &mod_page, &m.slug);
                render_item_html(
                    &mut body,
                    item,
                    false,
                    &src_page,
                    &item_links,
                    &mod_type_links,
                );
            }
        }

        // Blanket & primitive extensions (extensions NOT already attached to a dedicated type page).
        let unattached: Vec<(usize, &ExtensionDocData)> = m
            .extensions
            .iter()
            .enumerate()
            .filter(|&(ei, _)| !index.attached_exts.contains(&(mi, ei)))
            .collect();
        if !unattached.is_empty() {
            toc.push((
                "sec-implementations".to_owned(),
                "Blanket & Primitive Implementations".to_owned(),
                false,
            ));
            body.push_str("<div class=\"section-divider\" id=\"sec-implementations\">Blanket &amp; Primitive Implementations</div>\n");
            for (_, ext) in unattached {
                let short_hdr = ext
                    .header
                    .strip_prefix("extend ")
                    .unwrap_or(&ext.header)
                    .to_owned();
                toc.push((ext.anchor.clone(), format!("extend {short_hdr}"), false));
                let ext_src_link = if ext.methods.is_empty() {
                    src_link_html(&src_page, ext.line_range)
                } else {
                    String::new()
                };
                let _ = writeln!(
                    body,
                    "<section class=\"ext-block\" id=\"{}\">\n  <h3 class=\"ext-header\"><span class=\"ext-header-left\"><code>{}</code><a class=\"anchor-link\" href=\"#{}\" aria-label=\"Link to extension\">#</a></span>{ext_src_link}</h3>",
                    html_escape(&ext.anchor),
                    highlight_dark_linked(&ext.header, Some(&mod_type_links)),
                    html_escape(&ext.anchor),
                );
                if !ext.markdown.is_empty() {
                    let ext_links = index.rebase_links(&ext.resolved_links, &mod_page, &m.slug);
                    body.push_str("<div class=\"item-doc\">\n");
                    body.push_str(&markdown_to_html(&ext.markdown, &ext_links, &mod_type_links));
                    body.push_str("</div>\n");
                }
                for method in &ext.methods {
                    toc.push((method.anchor.clone(), method.name.clone(), true));
                    let m_links = index.rebase_links(&method.resolved_links, &mod_page, &m.slug);
                    render_item_html(
                        &mut body,
                        method,
                        true,
                        &src_page,
                        &m_links,
                        &mod_type_links,
                    );
                }
                body.push_str("</section>\n");
            }
        }

        let sidebar = build_sidebar_html(&packages, Some(&m.slug));
        let crumb = format!(
            "<a href=\"index.html\">{}</a><span class=\"crumb-sep\">/</span><span class=\"crumb-current\">{}</span>",
            html_escape(pkg),
            html_escape(short)
        );
        let toc_html = build_toc_html(&toc);
        let prev_next = build_prev_next_html(
            mi.checked_sub(1).and_then(|i| modules.get(i)),
            modules.get(mi + 1),
        );

        files.push((
            mod_page,
            render_layout(
                &format!("{} — {site_name}", m.module_path),
                site_name,
                "is-module",
                &crumb,
                &sidebar,
                &body,
                &toc_html,
                &prev_next,
            ),
        ));

        // 5. Dedicated Rustdoc-style pages for every struct, enum, union, and trait in this module.
        for (ii, item) in m.items.iter().enumerate() {
            if !is_dedicated_page_kind(item.kind) {
                continue;
            }
            let page_file = index.type_pages[&(mi, ii)].clone();
            let page_html = render_type_page_html(
                modules,
                &index,
                site_name,
                mi,
                ii,
                item,
                &page_file,
            );
            files.push((page_file, page_html));
        }

        // 6. Virtualized source viewer page (`src/<slug>.html`) + pre-highlighted line data (`src/<slug>.js`).
        let src_data_js = format!("{}.js", m.slug);
        let src_crumb = format!(
            "<a href=\"../index.html\">{}</a><span class=\"crumb-sep\">/</span><a href=\"../{}.html\">{}</a><span class=\"crumb-sep\">/</span><span class=\"crumb-current\">source</span>",
            html_escape(pkg),
            html_escape(&m.slug),
            html_escape(short),
        );
        files.push((
            format!("src/{src_data_js}"),
            render_source_data_js(m),
        ));
        files.push((
            src_page,
            SRC_LAYOUT_HTML
                .replace("{{TITLE}}", &html_escape(&format!("{} (source) — {site_name}", m.source_name)))
                .replace("{{SITE_NAME}}", &html_escape(site_name))
                .replace("{{BREADCRUMB}}", &src_crumb)
                .replace("{{DOC_HREF}}", &html_escape(&format!("{}.html", m.slug)))
                .replace("{{FILE_PATH}}", &html_escape(&m.source_name))
                .replace("{{SRC_DATA_JS}}", &html_escape(&src_data_js)),
        ));
    }

    files
}

fn item_directory_meta_pills(
    modules: &[ModuleDocData],
    index: &SiteIndex,
    mi: usize,
    ii: usize,
    item: &ItemDocData,
) -> String {
    let mut parts = Vec::new();
    if !item.fields.is_empty() {
        let n = item.fields.len();
        parts.push(format!("{n} {}", if n == 1 { "field" } else { "fields" }));
    }
    if !item.variants.is_empty() {
        let n = item.variants.len();
        parts.push(format!("{n} {}", if n == 1 { "variant" } else { "variants" }));
    }
    if !item.trait_methods.is_empty() {
        let n = item.trait_methods.len();
        parts.push(format!("{n} {}", if n == 1 { "member" } else { "members" }));
    }
    let method_count: usize = index
        .inherent_exts
        .get(&(mi, ii))
        .map(|exts| {
            exts.iter()
                .map(|&(emi, ei)| modules[emi].extensions[ei].methods.len())
                .sum()
        })
        .unwrap_or(0);
    if method_count > 0 {
        parts.push(format!(
            "{method_count} {}",
            if method_count == 1 { "method" } else { "methods" }
        ));
    }
    if let Some(tr_impls) = index.trait_impls.get(&(mi, ii))
        && !tr_impls.is_empty()
    {
        let n = tr_impls.len();
        parts.push(format!("{n} {}", if n == 1 { "trait" } else { "traits" }));
    }
    if let Some(fns) = index.related_fns.get(&(mi, ii))
        && !fns.is_empty()
    {
        let n = fns.len();
        parts.push(format!("{n} {}", if n == 1 { "fn" } else { "fns" }));
    }
    if let Some(impls) = index.implementors.get(&(mi, ii))
        && !impls.is_empty()
    {
        let n = impls.len();
        parts.push(format!(
            "{n} {}",
            if n == 1 { "implementor" } else { "implementors" }
        ));
    }
    if parts.is_empty() {
        return String::new();
    }
    format!(
        "<span class=\"item-dir-meta\">{}</span>",
        html_escape(&parts.join(" · "))
    )
}

#[allow(clippy::too_many_arguments)]
fn render_type_page_html(
    modules: &[ModuleDocData],
    index: &SiteIndex,
    site_name: &str,
    mi: usize,
    ii: usize,
    item: &ItemDocData,
    page_file: &str,
) -> String {
    let m = &modules[mi];
    let (pkg, short) = m
        .module_path
        .split_once('.')
        .unwrap_or(("module", &m.module_path));
    let mod_page = format!("{}.html", m.slug);
    let src_page = format!("src/{}.html", m.slug);
    let item_links = index.rebase_links(&item.resolved_links, page_file, &m.slug);
    let page_type_links = index.type_links_for(mi, page_file);

    let kind_title = match item.kind {
        "struct" => "Struct",
        "enum" => "Enum",
        "union" => "Union",
        "trait" => "Trait",
        _ => "Item",
    };

    let inherent = index
        .inherent_exts
        .get(&(mi, ii))
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let trait_impls = index
        .trait_impls
        .get(&(mi, ii))
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let related_fns = index
        .related_fns
        .get(&(mi, ii))
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let implementors = index
        .implementors
        .get(&(mi, ii))
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    // ---- Main Content ----
    let mut body = String::new();
    let _ = writeln!(
        body,
        "<div class=\"page-eyebrow\">{kind_title} <a href=\"{}\">{}</a></div>",
        html_escape(&mod_page),
        html_escape(&m.module_path),
    );
    let _ = write!(
        body,
        "<div class=\"module-head-row\"><h1 class=\"type-title\"><span class=\"kind\" data-kind=\"{}\">{}</span><code>{}</code>",
        html_escape(item.kind),
        html_escape(item.kind),
        html_escape(&item.name),
    );
    for b in item.facts.badges() {
        let bk = badge_kind_attr(&b);
        let _ = write!(
            body,
            " <span class=\"badge\" data-badge=\"{bk}\">{}</span>",
            html_escape(&b)
        );
    }
    let src_btn = src_link_html(&src_page, item.line_range);
    let _ = writeln!(body, "</h1>{src_btn}</div>");

    // Signature
    let _ = writeln!(
        body,
        "<div class=\"code-wrap\"><pre class=\"sig\"><code>{}</code></pre><button class=\"copy-btn\" type=\"button\">Copy</button></div>",
        highlight_dark_linked(&item.signature, Some(&page_type_links)),
    );

    // Docs & Examples
    if !item.markdown.is_empty() {
        body.push_str("<div class=\"item-doc\">\n");
        body.push_str(&markdown_to_html(&item.markdown, &item_links, &page_type_links));
        body.push_str("</div>\n");
    }

    // Fields / Variants / Trait Members
    if !item.fields.is_empty() {
        body.push_str("<section id=\"fields\">\n");
        body.push_str(&render_member_table_html(
            "Fields",
            "Type",
            &item.fields,
            &item_links,
            &page_type_links,
            Some("field-"),
        ));
        body.push_str("</section>\n");
    }
    if !item.variants.is_empty() {
        body.push_str("<section id=\"variants\">\n");
        body.push_str(&render_member_table_html(
            "Variants",
            "Payload",
            &item.variants,
            &item_links,
            &page_type_links,
            Some("variant-"),
        ));
        body.push_str("</section>\n");
    }
    if !item.trait_methods.is_empty() {
        body.push_str("<section id=\"trait-members\">\n");
        body.push_str(&render_member_table_html(
            "Trait Members",
            "Signature",
            &item.trait_methods,
            &item_links,
            &page_type_links,
            Some("member-"),
        ));
        body.push_str("</section>\n");
    }

    // Inherent Implementations (Methods across all modules!)
    if !inherent.is_empty() {
        body.push_str("<div class=\"section-divider\" id=\"methods\">Implementations</div>\n");
        for &(emi, ei) in inherent {
            let em = &modules[emi];
            let ext = &em.extensions[ei];
            let ext_src_page = format!("src/{}.html", em.slug);
            let ext_type_links = if emi == mi {
                page_type_links.clone()
            } else {
                index.type_links_for(emi, page_file)
            };
            let ext_src_link = if ext.methods.is_empty() {
                src_link_html(&ext_src_page, ext.line_range)
            } else {
                String::new()
            };
            let origin_badge = if emi != mi {
                format!(
                    " <a class=\"origin-pill\" href=\"{}.html\">from {}</a>",
                    html_escape(&em.slug),
                    html_escape(&em.module_path),
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                body,
                "<section class=\"ext-block\" id=\"{}\">\n  <h3 class=\"ext-header\"><span class=\"ext-header-left\"><code>{}</code>{origin_badge}<a class=\"anchor-link\" href=\"#{}\" aria-label=\"Link to implementation\">#</a></span>{ext_src_link}</h3>",
                html_escape(&ext.anchor),
                highlight_dark_linked(&ext.header, Some(&ext_type_links)),
                html_escape(&ext.anchor),
            );
            if !ext.markdown.is_empty() {
                let ext_links = index.rebase_links(&ext.resolved_links, page_file, &em.slug);
                body.push_str("<div class=\"item-doc\">\n");
                body.push_str(&markdown_to_html(&ext.markdown, &ext_links, &ext_type_links));
                body.push_str("</div>\n");
            }
            for method in &ext.methods {
                let m_links = index.rebase_links(&method.resolved_links, page_file, &em.slug);
                render_item_html(
                    &mut body,
                    method,
                    true,
                    &ext_src_page,
                    &m_links,
                    &ext_type_links,
                );
            }
            body.push_str("</section>\n");
        }
    }

    // Trait Implementations (`extend T: Trait` across all modules!)
    if !trait_impls.is_empty() {
        body.push_str("<div class=\"section-divider\" id=\"trait-impls\">Trait Implementations</div>\n");
        for ti in trait_impls {
            let em = &modules[ti.ext_mod];
            let ext = &em.extensions[ti.ext_idx];
            let ext_src_page = format!("src/{}.html", em.slug);
            let ext_type_links = if ti.ext_mod == mi {
                page_type_links.clone()
            } else {
                index.type_links_for(ti.ext_mod, page_file)
            };
            let ext_src_link = if ext.methods.is_empty() {
                src_link_html(&ext_src_page, ext.line_range)
            } else {
                String::new()
            };
            let trait_link_html = if let Some(tp) = &ti.trait_page {
                format!(
                    " <a class=\"origin-pill is-trait\" href=\"{}\">trait {}</a>",
                    html_escape(tp),
                    html_escape(&ti.trait_name),
                )
            } else {
                String::new()
            };
            let origin_badge = if ti.ext_mod != mi {
                format!(
                    " <a class=\"origin-pill\" href=\"{}.html\">in {}</a>",
                    html_escape(&em.slug),
                    html_escape(&em.module_path),
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                body,
                "<section class=\"ext-block\" id=\"{}\">\n  <h3 class=\"ext-header\"><span class=\"ext-header-left\"><code>{}</code>{trait_link_html}{origin_badge}<a class=\"anchor-link\" href=\"#{}\" aria-label=\"Link to trait implementation\">#</a></span>{ext_src_link}</h3>",
                html_escape(&ext.anchor),
                highlight_dark_linked(&ext.header, Some(&ext_type_links)),
                html_escape(&ext.anchor),
            );
            if !ext.markdown.is_empty() {
                let ext_links = index.rebase_links(&ext.resolved_links, page_file, &em.slug);
                body.push_str("<div class=\"item-doc\">\n");
                body.push_str(&markdown_to_html(&ext.markdown, &ext_links, &ext_type_links));
                body.push_str("</div>\n");
            }
            for method in &ext.methods {
                let m_links = index.rebase_links(&method.resolved_links, page_file, &em.slug);
                render_item_html(
                    &mut body,
                    method,
                    true,
                    &ext_src_page,
                    &m_links,
                    &ext_type_links,
                );
            }
            body.push_str("</section>\n");
        }
    }

    // Universal Call Syntax Functions & Related Constructors / Operators
    if !related_fns.is_empty() {
        body.push_str("<div class=\"section-divider\" id=\"ucs-functions\">Functions (Universal Call &amp; Related)</div>\n");
        body.push_str("<div class=\"ext-block ucs-block\">\n");
        for rf in related_fns {
            let fm = &modules[rf.fn_mod];
            let fitem = &fm.items[rf.fn_item];
            let fn_src_page = format!("src/{}.html", fm.slug);
            let fn_src_link = src_link_html(&fn_src_page, fitem.line_range);
            let fn_links = index.rebase_links(&fitem.resolved_links, page_file, &fm.slug);
            let fn_type_links = if rf.fn_mod == mi {
                page_type_links.clone()
            } else {
                index.type_links_for(rf.fn_mod, page_file)
            };
            let ucs_id = format!("ucs-{}", fitem.anchor);
            let rel_label = match rf.relation {
                "ucs" => "UCS",
                "operator" => "operator",
                _ => "constructor",
            };
            let mod_badge = format!(
                "<a class=\"origin-pill\" href=\"{}.html#{}\">{}</a>",
                html_escape(&fm.slug),
                html_escape(&fitem.anchor),
                html_escape(&fm.module_path),
            );
            let _ = writeln!(body, "<section class=\"item method-item ucs-item\" id=\"{}\">", html_escape(&ucs_id));
            let _ = write!(
                body,
                "  <div class=\"item-head\"><h4><span class=\"kind\" data-kind=\"fn\">fn</span><code>{}</code> <span class=\"badge\" data-badge=\"pure\">{rel_label}</span> {mod_badge}",
                html_escape(&fitem.name),
            );
            for b in fitem.facts.badges() {
                let bk = badge_kind_attr(&b);
                let _ = write!(
                    body,
                    " <span class=\"badge\" data-badge=\"{bk}\">{}</span>",
                    html_escape(&b)
                );
            }
            let _ = writeln!(
                body,
                "<a class=\"anchor-link\" href=\"#{}\" aria-label=\"Link to {}\">#</a></h4>{fn_src_link}</div>",
                html_escape(&ucs_id),
                html_escape(&fitem.name),
            );
            let _ = writeln!(
                body,
                "  <div class=\"code-wrap\"><pre class=\"sig\"><code>{}</code></pre><button class=\"copy-btn\" type=\"button\">Copy</button></div>",
                highlight_dark_linked(&fitem.signature, Some(&fn_type_links)),
            );
            if !fitem.markdown.is_empty() {
                body.push_str("  <div class=\"item-doc\">\n");
                body.push_str(&markdown_to_html(&fitem.markdown, &fn_links, &fn_type_links));
                body.push_str("  </div>\n");
            }
            if fitem
                .params
                .iter()
                .any(|p| p.doc.as_deref().is_some_and(|d| !d.trim().is_empty()))
            {
                body.push_str(&render_member_table_html(
                    "Parameters",
                    "Type",
                    &fitem.params,
                    &fn_links,
                    &fn_type_links,
                    None,
                ));
            }
            if let Some(ret) = &fitem.return_doc {
                body.push_str("  <h3 class=\"sub-heading\">Returns</h3>\n  <div class=\"item-doc\">\n");
                body.push_str(&markdown_to_html(ret, &fn_links, &fn_type_links));
                body.push_str("  </div>\n");
            }
            body.push_str("</section>\n");
        }
        body.push_str("</div>\n");
    }

    // Trait Implementors (on Trait pages)
    if !implementors.is_empty() {
        body.push_str("<div class=\"section-divider\" id=\"implementors\">Implementors</div>\n");
        body.push_str("<div class=\"item-dir\">\n");
        for imp in implementors {
            let tm = &modules[imp.type_mod];
            let titem = &tm.items[imp.type_item];
            let em = &modules[imp.ext_mod];
            let ext = &em.extensions[imp.ext_idx];
            let _ = writeln!(
                body,
                "  <div class=\"item-dir-row\">\n    <div class=\"item-dir-head\"><span class=\"item-dir-left\"><span class=\"kind\" data-kind=\"{}\">{}</span><a class=\"item-dir-name\" href=\"{}\">{}.{}</a></span><span class=\"item-dir-meta\">{}</span></div>\n  </div>",
                html_escape(titem.kind),
                html_escape(titem.kind),
                html_escape(&imp.type_page),
                html_escape(&tm.module_path),
                html_escape(&titem.name),
                html_escape(&ext.header),
            );
        }
        body.push_str("</div>\n");
    }

    // ---- Rustdoc-style Type/Trait Left Sidebar ----
    let sidebar = build_type_sidebar_html(
        modules,
        index,
        mi,
        ii,
        item,
        inherent,
        trait_impls,
        related_fns,
        implementors,
    );

    let crumb = format!(
        "<a href=\"index.html\">{}</a><span class=\"crumb-sep\">/</span><a href=\"{}\">{}</a><span class=\"crumb-sep\">/</span><span class=\"crumb-current\">{}</span>",
        html_escape(pkg),
        html_escape(&mod_page),
        html_escape(short),
        html_escape(&item.name),
    );

    render_layout(
        &format!("{}.{} — {site_name}", m.module_path, item.name),
        site_name,
        "is-item",
        &crumb,
        &sidebar,
        &body,
        "",
        "",
    )
}

#[allow(clippy::too_many_arguments)]
fn build_type_sidebar_html(
    modules: &[ModuleDocData],
    index: &SiteIndex,
    mi: usize,
    ii: usize,
    item: &ItemDocData,
    inherent: &[(usize, usize)],
    trait_impls: &[TraitImplRef],
    related_fns: &[RelatedFnRef],
    implementors: &[ImplementorRef],
) -> String {
    let m = &modules[mi];
    let mod_page = format!("{}.html", m.slug);
    let mut out = String::new();

    // Header card: back to module + current type identity
    let _ = writeln!(
        out,
        "<div class=\"type-sidebar-head\">\n  <a class=\"type-back-link\" href=\"{}\">← {}</a>\n  <div class=\"type-sidebar-name\"><span class=\"kind\" data-kind=\"{}\">{}</span><code>{}</code></div>\n</div>",
        html_escape(&mod_page),
        html_escape(&m.module_path),
        html_escape(item.kind),
        html_escape(item.kind),
        html_escape(&item.name),
    );

    // Fields
    if !item.fields.is_empty() {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><span>Fields</span><span class=\"nav-group-count\">{}</span></div>\n  <ul class=\"nav-list\">",
            item.fields.len(),
        );
        for f in &item.fields {
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link type-nav-link\" href=\"#field-{}\"><span class=\"nav-link-name\">{}</span></a></li>",
                html_escape(&sanitize_id(&f.name)),
                html_escape(&f.name),
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }

    // Variants
    if !item.variants.is_empty() {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><span>Variants</span><span class=\"nav-group-count\">{}</span></div>\n  <ul class=\"nav-list\">",
            item.variants.len(),
        );
        for v in &item.variants {
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link type-nav-link\" href=\"#variant-{}\"><span class=\"nav-link-name\">{}</span></a></li>",
                html_escape(&sanitize_id(&v.name)),
                html_escape(&v.name),
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }

    // Trait Members (Required / Provided)
    if !item.trait_methods.is_empty() {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><span>Trait Members</span><span class=\"nav-group-count\">{}</span></div>\n  <ul class=\"nav-list\">",
            item.trait_methods.len(),
        );
        for tm in &item.trait_methods {
            let tag = tm
                .badge
                .map(|b| format!("<span class=\"nav-link-count\">{b}</span>"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link type-nav-link\" href=\"#member-{}\"><span class=\"nav-link-name\">{}</span>{tag}</a></li>",
                html_escape(&sanitize_id(&tm.name)),
                html_escape(&tm.name),
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }

    // Inherent Methods
    let total_methods: usize = inherent
        .iter()
        .map(|&(emi, ei)| modules[emi].extensions[ei].methods.len())
        .sum();
    if total_methods > 0 {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><span>Methods</span><span class=\"nav-group-count\">{total_methods}</span></div>\n  <ul class=\"nav-list\">",
        );
        for &(emi, ei) in inherent {
            let em = &modules[emi];
            for method in &em.extensions[ei].methods {
                let ext_hint = if emi != mi {
                    let short_mod = em
                        .module_path
                        .split('.')
                        .next_back()
                        .unwrap_or(&em.module_path);
                    format!(
                        "<span class=\"nav-link-count\">{}</span>",
                        html_escape(short_mod)
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "    <li><a class=\"nav-link type-nav-link\" href=\"#{}\"><span class=\"nav-link-name\">{}</span>{ext_hint}</a></li>",
                    html_escape(&method.anchor),
                    html_escape(&method.name),
                );
            }
        }
        out.push_str("  </ul>\n</div>\n");
    }

    // Trait Implementations
    if !trait_impls.is_empty() {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><span>Trait Impls</span><span class=\"nav-group-count\">{}</span></div>\n  <ul class=\"nav-list\">",
            trait_impls.len(),
        );
        for ti in trait_impls {
            let ext = &modules[ti.ext_mod].extensions[ti.ext_idx];
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link type-nav-link\" href=\"#{}\"><span class=\"nav-link-name\">{}</span></a></li>",
                html_escape(&ext.anchor),
                html_escape(&ti.trait_name),
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }

    // Universal Call Functions & Related Functions/Operators
    if !related_fns.is_empty() {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><span>Functions (UCS)</span><span class=\"nav-group-count\">{}</span></div>\n  <ul class=\"nav-list\">",
            related_fns.len(),
        );
        for rf in related_fns {
            let fitem = &modules[rf.fn_mod].items[rf.fn_item];
            let tag = match rf.relation {
                "ucs" => "ucs",
                "operator" => "op",
                _ => "fn",
            };
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link type-nav-link\" href=\"#ucs-{}\"><span class=\"nav-link-name\">{}</span><span class=\"nav-link-count\">{tag}</span></a></li>",
                html_escape(&fitem.anchor),
                html_escape(&fitem.name),
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }

    // Implementors (for Traits)
    if !implementors.is_empty() {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><span>Implementors</span><span class=\"nav-group-count\">{}</span></div>\n  <ul class=\"nav-list\">",
            implementors.len(),
        );
        for imp in implementors {
            let titem = &modules[imp.type_mod].items[imp.type_item];
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link\" href=\"{}\"><span class=\"nav-link-name\">{}</span></a></li>",
                html_escape(&imp.type_page),
                html_escape(&titem.name),
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }

    // Sibling items in the same module (Rustdoc "In <module>" section)
    if m.items.len() > 1 {
        let _ = writeln!(
            out,
            "<div class=\"nav-group nav-group-siblings\">\n  <div class=\"nav-group-title\"><span>In {}</span><span class=\"nav-group-count\">{}</span></div>\n  <ul class=\"nav-list\">",
            html_escape(&m.module_path),
            m.items.len(),
        );
        for (sii, sitem) in m.items.iter().enumerate() {
            let current = if sii == ii { " is-current" } else { "" };
            let href = index
                .type_pages
                .get(&(mi, sii))
                .cloned()
                .unwrap_or_else(|| format!("{mod_page}#{}", sitem.anchor));
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link{current}\" href=\"{}\"><span class=\"nav-link-name\">{}</span><span class=\"nav-link-count\">{}</span></a></li>",
                html_escape(&href),
                html_escape(&sitem.name),
                html_escape(sitem.kind),
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }

    out
}

fn src_link_html(src_page: &str, range: Option<(u32, u32)>) -> String {
    let Some((start, end)) = range else {
        return String::new();
    };
    let frag = if end > start {
        format!("#L{start}-L{end}")
    } else {
        format!("#L{start}")
    };
    format!(
        "<a class=\"src-link\" href=\"{}{frag}\" title=\"Jump to source (L{start})\">source</a>",
        html_escape(src_page),
    )
}

fn render_source_data_js(m: &ModuleDocData) -> String {
    let highlighted = highlight_dark_lines(&m.source_text);
    let mut out = String::with_capacity(m.source_text.len() * 2 + 128);
    let _ = write!(
        out,
        "window.DARK_SRC_FILE = {{\n  \"module\": {},\n  \"file\": {},\n  \"docHref\": {},\n  \"lines\": [\n",
        json_str(&m.module_path),
        json_str(&m.source_name),
        json_str(&format!("{}.html", m.slug)),
    );
    for (i, line_html) in highlighted.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str("    ");
        out.push_str(&json_str(line_html));
    }
    out.push_str("\n  ]\n};\n");
    out
}

fn group_by_package<'a>(modules: &'a [ModuleDocData]) -> Vec<(&'a str, Vec<&'a ModuleDocData>)> {
    let mut groups: Vec<(&'a str, Vec<&'a ModuleDocData>)> = Vec::new();
    for m in modules {
        let pkg = m.module_path.split('.').next().unwrap_or("app");
        if let Some((_, list)) = groups.iter_mut().find(|(p, _)| *p == pkg) {
            list.push(m);
        } else {
            groups.push((pkg, vec![m]));
        }
    }
    groups
}

fn badge_kind_attr(b: &str) -> &'static str {
    if b == "@unsafe" {
        "unsafe"
    } else if b.contains("pure") {
        "pure"
    } else if b.contains("noexit") {
        "noexit"
    } else {
        "info"
    }
}

fn render_item_html(
    body: &mut String,
    item: &ItemDocData,
    is_method: bool,
    src_page: &str,
    links: &[(String, String)],
    type_links: &HashMap<String, String>,
) {
    let cls = if is_method { "item method-item" } else { "item" };
    let h = if is_method { "h4" } else { "h2" };
    let _ = writeln!(
        body,
        "<section class=\"{cls}\" id=\"{}\">",
        html_escape(&item.anchor)
    );
    let _ = write!(
        body,
        "  <div class=\"item-head\"><{h}><span class=\"kind\" data-kind=\"{}\">{}</span><code>{}</code>",
        html_escape(item.kind),
        html_escape(item.kind),
        html_escape(&item.name)
    );
    for b in item.facts.badges() {
        let bk = badge_kind_attr(&b);
        let _ = write!(
            body,
            " <span class=\"badge\" data-badge=\"{bk}\">{}</span>",
            html_escape(&b)
        );
    }
    let src_btn = src_link_html(src_page, item.line_range);
    let _ = writeln!(
        body,
        "<a class=\"anchor-link\" href=\"#{}\" aria-label=\"Link to {}\">#</a></{h}>{src_btn}</div>",
        html_escape(&item.anchor),
        html_escape(&item.name)
    );
    let _ = writeln!(
        body,
        "  <div class=\"code-wrap\"><pre class=\"sig\"><code>{}</code></pre><button class=\"copy-btn\" type=\"button\">Copy</button></div>",
        highlight_dark_linked(&item.signature, Some(type_links))
    );
    if let Some(usage) = &item.facts.syntax_usage {
        let _ = writeln!(
            body,
            "  <p class=\"usage\"><strong>Syntax:</strong> <code>{}</code></p>",
            html_escape(usage)
        );
    }
    if !item.markdown.is_empty() {
        body.push_str("  <div class=\"item-doc\">\n");
        body.push_str(&markdown_to_html(&item.markdown, links, type_links));
        body.push_str("  </div>\n");
    }
    if item
        .params
        .iter()
        .any(|p| p.doc.as_deref().is_some_and(|d| !d.trim().is_empty()))
    {
        body.push_str(&render_member_table_html(
            "Parameters",
            "Type",
            &item.params,
            links,
            type_links,
            None,
        ));
    }
    if let Some(ret) = &item.return_doc {
        body.push_str("  <h3 class=\"sub-heading\">Returns</h3>\n  <div class=\"item-doc\">\n");
        body.push_str(&markdown_to_html(ret, links, type_links));
        body.push_str("  </div>\n");
    }
    if !item.return_fields.is_empty() {
        body.push_str(&render_member_table_html(
            "Return Fields",
            "Type",
            &item.return_fields,
            links,
            type_links,
            None,
        ));
    }
    if !item.fields.is_empty() {
        body.push_str(&render_member_table_html(
            "Fields",
            "Type",
            &item.fields,
            links,
            type_links,
            Some("field-"),
        ));
    }
    if !item.variants.is_empty() {
        body.push_str(&render_member_table_html(
            "Variants",
            "Payload",
            &item.variants,
            links,
            type_links,
            Some("variant-"),
        ));
    }
    if !item.trait_methods.is_empty() {
        body.push_str(&render_member_table_html(
            "Trait Members",
            "Signature",
            &item.trait_methods,
            links,
            type_links,
            Some("member-"),
        ));
    }
    if !item.facts.conformances.is_empty() {
        let _ = writeln!(
            body,
            "  <p class=\"conformances\"><strong>Implements:</strong> {}</p>",
            item.facts
                .conformances
                .iter()
                .map(|c| format!("<code>{}</code>", html_escape(c)))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    body.push_str("</section>\n");
}

/// Writes generated docs in `format` to `out_dir`, returning the paths written.
pub fn write_docs(
    session: &Session,
    files: &[FileId],
    out_dir: &Path,
    format: DocFormat,
) -> io::Result<Vec<PathBuf>> {
    fs::create_dir_all(out_dir)?;
    let modules = collect_docs(session, files);
    let rendered: Vec<(String, String)> = match format {
        DocFormat::Html => render_html(&modules),
        DocFormat::Markdown => render_markdown(&modules),
        DocFormat::Json => vec![("docs.json".to_owned(), render_json(&modules))],
    };
    let mut written = Vec::with_capacity(rendered.len());
    for (rel, content) in rendered {
        let path = out_dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, content)?;
        written.push(path);
    }
    Ok(written)
}

fn render_member_table_html(
    heading: &str,
    type_col_label: &str,
    members: &[MemberEntry],
    links: &[(String, String)],
    type_links: &HashMap<String, String>,
    row_id_prefix: Option<&str>,
) -> String {
    let has_type = members.iter().any(|m| !m.ty.trim().is_empty());
    let has_desc = members
        .iter()
        .any(|m| m.doc.as_deref().is_some_and(|d| !d.trim().is_empty()));
    if !has_type && !has_desc && row_id_prefix.is_none() {
        return String::new();
    }

    let mut out = format!(
        "  <h3 class=\"sub-heading\">{}</h3>\n  <div class=\"table-wrap\"><table><thead><tr><th class=\"col-name\">Name</th>",
        html_escape(heading)
    );
    if has_type {
        let _ = write!(
            out,
            "<th class=\"col-type\">{}</th>",
            html_escape(type_col_label)
        );
    }
    if has_desc {
        out.push_str("<th class=\"col-desc\">Description</th>");
    }
    out.push_str("</tr></thead><tbody>\n");

    for m in members {
        let badge_html = match m.badge {
            Some("provided") => "<span class=\"trait-tag is-provided\">provided</span>",
            Some(other) => {
                // Static known trait tag (`required`)
                if other == "required" {
                    "<span class=\"trait-tag\">required</span>"
                } else {
                    ""
                }
            }
            None => "",
        };
        let row_id = row_id_prefix
            .map(|p| format!(" id=\"{}{}\"", p, html_escape(&sanitize_id(&m.name))))
            .unwrap_or_default();
        let _ = write!(
            out,
            "    <tr{row_id}><td class=\"col-name\"><code>{}</code>{badge_html}</td>",
            html_escape(&m.name)
        );
        if has_type {
            if m.ty.trim().is_empty() {
                out.push_str("<td class=\"col-type\"><span class=\"muted-dash\">—</span></td>");
            } else {
                let _ = write!(
                    out,
                    "<td class=\"col-type\"><code>{}</code></td>",
                    highlight_dark_linked(&m.ty, Some(type_links))
                );
            }
        }
        if has_desc {
            let desc = m.doc.as_deref().unwrap_or("").trim();
            if desc.is_empty() {
                out.push_str("<td class=\"col-desc\"><span class=\"muted-dash\">—</span></td>");
            } else {
                let _ = write!(
                    out,
                    "<td class=\"col-desc\">{}</td>",
                    inline_md_to_html(desc, links)
                );
            }
        }
        out.push_str("</tr>\n");
    }
    out.push_str("  </tbody></table></div>\n");
    out
}

fn build_sidebar_html(
    packages: &[(&str, Vec<&ModuleDocData>)],
    active_slug: Option<&str>,
) -> String {
    let mut out = String::new();
    for (pkg, pkg_mods) in packages {
        out.push_str("<div class=\"nav-group\">\n");
        let _ = writeln!(
            out,
            "  <div class=\"nav-group-title\"><span>{}</span><span class=\"nav-group-count\">{}</span></div>",
            html_escape(pkg),
            pkg_mods.len()
        );
        out.push_str("  <ul class=\"nav-list\">\n");
        for m in pkg_mods {
            let short = m
                .module_path
                .strip_prefix(&format!("{pkg}."))
                .unwrap_or(&m.module_path);
            let active = if active_slug == Some(m.slug.as_str()) {
                " is-active"
            } else {
                ""
            };
            let count = m.items.len()
                + m.extensions.iter().map(|e| e.methods.len()).sum::<usize>();
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link{active}\" href=\"{}.html\"><span class=\"nav-link-name\">{}</span><span class=\"nav-link-count\">{count}</span></a></li>",
                html_escape(&m.slug),
                html_escape(short)
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }
    out
}

fn build_toc_html(entries: &[(String, String, bool)]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut out = String::from("<aside class=\"toc\" aria-label=\"On this page\">\n  <div class=\"toc-title\">On this page</div>\n  <ul class=\"toc-list\">\n");
    for (anchor, label, is_sub) in entries {
        let cls = if *is_sub { "toc-link is-sub" } else { "toc-link" };
        let _ = writeln!(
            out,
            "    <li><a class=\"{cls}\" href=\"#{}\">{}</a></li>",
            html_escape(anchor),
            html_escape(label)
        );
    }
    out.push_str("  </ul>\n</aside>\n");
    out
}

fn build_prev_next_html(
    prev: Option<&ModuleDocData>,
    next: Option<&ModuleDocData>,
) -> String {
    if prev.is_none() && next.is_none() {
        return String::new();
    }
    let mut out = String::from("<nav class=\"prev-next\" aria-label=\"Module pagination\">\n");
    if let Some(p) = prev {
        let _ = writeln!(
            out,
            "  <a class=\"pager-card\" href=\"{}.html\"><span class=\"pager-dir\">← Previous</span><span class=\"pager-label\">{}</span></a>",
            html_escape(&p.slug),
            html_escape(&p.module_path)
        );
    }
    if let Some(n) = next {
        let _ = writeln!(
            out,
            "  <a class=\"pager-card is-next\" href=\"{}.html\"><span class=\"pager-dir\">Next →</span><span class=\"pager-label\">{}</span></a>",
            html_escape(&n.slug),
            html_escape(&n.module_path)
        );
    }
    out.push_str("</nav>\n");
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_layout(
    title: &str,
    site_name: &str,
    body_class: &str,
    breadcrumb: &str,
    sidebar_nav: &str,
    content: &str,
    on_this_page: &str,
    prev_next: &str,
) -> String {
    LAYOUT_HTML
        .replace("{{TITLE}}", &html_escape(title))
        .replace("{{SITE_NAME}}", &html_escape(site_name))
        .replace("{{BODY_CLASS}}", body_class)
        .replace("{{BREADCRUMB}}", breadcrumb)
        .replace("{{SIDEBAR_NAV}}", sidebar_nav)
        .replace("{{CONTENT}}", content)
        .replace("{{ON_THIS_PAGE}}", on_this_page)
        .replace("{{PREV_NEXT}}", prev_next)
}

/// Highlights every line of a Dark source file for the virtualized source viewer,
/// tracking `/* ... */` nested block comments across line boundaries.
fn highlight_dark_lines(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut block_comment_depth = 0usize;
    for line in source.lines() {
        if block_comment_depth > 0 {
            let bytes = line.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() && block_comment_depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    block_comment_depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    block_comment_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if block_comment_depth > 0 || i == bytes.len() {
                out.push(format!("<span class=\"tok-cmt\">{}</span>", html_escape(line)));
            } else {
                let mut html = format!("<span class=\"tok-cmt\">{}</span>", html_escape(&line[..i]));
                html.push_str(&highlight_dark(&line[i..]));
                out.push(html);
            }
            continue;
        }
        // Check if this line opens an unclosed `/*` block comment (outside strings / `//` comments).
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_quote: Option<u8> = None;
        let mut open_at: Option<usize> = None;
        while i < bytes.len() {
            let b = bytes[i];
            if let Some(q) = in_quote {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == q {
                    in_quote = None;
                }
                i += 1;
                continue;
            }
            if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                break;
            }
            if b == b'"' || b == b'\'' {
                in_quote = Some(b);
                i += 1;
                continue;
            }
            if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                if block_comment_depth == 0 {
                    open_at = Some(i);
                }
                block_comment_depth += 1;
                i += 2;
                continue;
            }
            if b == b'*' && bytes.get(i + 1) == Some(&b'/') && block_comment_depth > 0 {
                block_comment_depth -= 1;
                if block_comment_depth == 0 {
                    open_at = None;
                }
                i += 2;
                continue;
            }
            i += 1;
        }
        if block_comment_depth > 0
            && let Some(pos) = open_at
        {
            let mut html = highlight_dark(&line[..pos]);
            let _ = write!(
                html,
                "<span class=\"tok-cmt\">{}</span>",
                html_escape(&line[pos..])
            );
            out.push(html);
        } else {
            out.push(highlight_dark(line));
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

fn is_dark_prim_type(w: &str) -> bool {
    let pos_digits = |s: &str| {
        !s.is_empty() && s.as_bytes()[0] != b'0' && s.bytes().all(|b| b.is_ascii_digit())
    };
    if matches!(w, "bool" | "str" | "char" | "usize" | "isize" | "bf16" | "never") {
        return true;
    }
    match w.as_bytes().first() {
        Some(b'i' | b'u') if pos_digits(&w[1..]) => return true,
        Some(b'f') if matches!(&w[1..], "16" | "32" | "64" | "128") => return true,
        _ => {}
    }
    if let Some((elem, lanes)) = w.split_once('x')
        && pos_digits(lanes)
    {
        return matches!(elem, "bool" | "f16" | "bf16" | "f32" | "f64" | "f128")
            || (matches!(elem.as_bytes().first(), Some(b'i' | b'u')) && pos_digits(&elem[1..]));
    }
    false
}

/// Lightweight build-time Dark syntax highlighter for signatures and fenced `dark` code blocks.
fn highlight_dark(src: &str) -> String {
    highlight_dark_linked(src, None)
}

/// Highlights DIL: `%values`, `@symbols`, `^blocks`, `!types` and `#attributes`, operation names, builtin types,
/// numbers, strings and comments.
fn highlight_dil(src: &str) -> String {
    let word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$');
    let scalar = |w: &str| {
        matches!(w, "index" | "none" | "bf16" | "tf32" | "memref" | "tensor" | "vector" | "tuple" | "complex")
            || w.strip_prefix(['i', 'f']).is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()))
    };
    let mut out = String::with_capacity(src.len() * 2);
    let mut rest = src;
    while let Some(first) = rest.chars().next() {
        let run = |from: usize, keep: &dyn Fn(char) -> bool| rest[from..].find(|c: char| !keep(c)).map_or(rest.len(), |n| from + n);
        let (len, class) = if rest.starts_with("//") {
            (rest.find('\n').unwrap_or(rest.len()), "tok-cmt")
        } else if first == '"' {
            let mut escaped = false;
            let close = rest[1..].find(|c| {
                let close = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                close
            });
            (close.map_or(rest.len(), |n| n + 2), "tok-str")
        } else if matches!(first, '%' | '@' | '^' | '!' | '#') {
            let class = match first {
                '@' => "tok-fn",
                '!' => "tok-type",
                '#' => "tok-attr",
                '^' => "tok-kw",
                _ => "",
            };
            (run(1, &word), class)
        } else if first.is_ascii_digit() {
            // a number, or a shape such as `2x3xi32`
            (run(0, &|c| c.is_ascii_alphanumeric() || c == '.' || c == '_'), "tok-num")
        } else if first.is_ascii_alphabetic() || first == '_' {
            let len = run(0, &word);
            let w = &rest[..len];
            let class = if w.contains('.') {
                "tok-kw"
            } else if scalar(w) {
                "tok-type"
            } else {
                ""
            };
            (len, class)
        } else {
            (first.len_utf8(), "")
        };
        let text = html_escape(&rest[..len]);
        if class.is_empty() {
            out.push_str(&text);
        } else {
            let _ = write!(out, "<span class=\"{class}\">{text}</span>");
        }
        rest = &rest[len..];
    }
    out
}

/// Highlights Dark code and wraps recognized type identifiers in clickable `<a>` links when
/// `type_links` maps the type name to its documentation href.
fn highlight_dark_linked(src: &str, type_links: Option<&HashMap<String, String>>) -> String {
    const KEYWORDS: &[&str] = &[
        "fn", "struct", "enum", "union", "trait", "extend", "where", "within", "use", "return",
        "if", "else", "match", "for", "while", "in", "inout", "out", "move", "using", "unsafe",
        "is", "true", "false", "type", "self", "Self", "comptime", "opaque", "packed",
        "transparent", "with", "break", "continue", "defer", "and", "or", "not",
    ];

    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 64);
    let mut i = 0usize;
    while i < bytes.len() {
        // Inline block comment `/* ... */`
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            let start = i;
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let _ = write!(out, "<span class=\"tok-cmt\">{}</span>", html_escape(&src[start..i]));
            continue;
        }
        // Line comment `//...` (highlight inline doctest assertions `// => ...` distinctly)
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let raw = &src[start..i];
            let after_slashes = &raw[2..];
            let ws_len = after_slashes
                .bytes()
                .take_while(|b| b.is_ascii_whitespace())
                .count();
            if after_slashes[ws_len..].starts_with("=>") {
                let prefix = &raw[..2 + ws_len];
                let assertion = &raw[2 + ws_len..];
                let _ = write!(
                    out,
                    "<span class=\"tok-cmt\">{}</span><span class=\"tok-assert\">{}</span>",
                    html_escape(prefix),
                    html_escape(assertion),
                );
            } else {
                let _ = write!(out, "<span class=\"tok-cmt\">{}</span>", html_escape(raw));
            }
            continue;
        }
        // String or char literal
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if bytes[i] == quote {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            let _ = write!(out, "<span class=\"tok-str\">{}</span>", html_escape(&src[start..i]));
            continue;
        }
        // `@attr` or `#directive`
        if (bytes[i] == b'@' || bytes[i] == b'#')
            && bytes.get(i + 1).is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            let _ = write!(out, "<span class=\"tok-attr\">{}</span>", html_escape(&src[start..i]));
            continue;
        }
        // Compile-time `$T`
        if bytes[i] == b'$'
            && bytes.get(i + 1).is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let _ = write!(out, "<span class=\"tok-type\">{}</span>", html_escape(&src[start..i]));
            continue;
        }
        // Number literal
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            let _ = write!(out, "<span class=\"tok-num\">{}</span>", html_escape(&src[start..i]));
            continue;
        }
        // Identifier / keyword / type
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            let preceded_by_dot = start > 0 && bytes[start - 1] == b'.';
            let followed_by_decl = src[i..].trim_start().starts_with("::");
            if KEYWORDS.contains(&word) {
                let _ = write!(out, "<span class=\"tok-kw\">{}</span>", html_escape(word));
            } else if is_dark_prim_type(word)
                || word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            {
                if !preceded_by_dot
                    && !followed_by_decl
                    && let Some(href) = type_links.and_then(|m| m.get(word))
                {
                    let _ = write!(
                        out,
                        "<a class=\"tok-type tok-link\" href=\"{}\">{}</a>",
                        html_escape(href),
                        html_escape(word),
                    );
                } else {
                    let _ = write!(out, "<span class=\"tok-type\">{}</span>", html_escape(word));
                }
            } else if followed_by_decl {
                let _ = write!(out, "<span class=\"tok-fn\">{}</span>", html_escape(word));
            } else {
                out.push_str(&html_escape(word));
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        match ch {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
        i += ch.len_utf8();
    }
    out
}

fn callout_icon_svg(kind: &str) -> &'static str {
    match kind {
        "safety" | "panics" | "warning" => {
            "<svg class=\"callout-icon\" width=\"18\" height=\"18\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z\"/><path d=\"M12 8v4M12 16h.01\"/></svg>"
        }
        "errors" | "caution" => {
            "<svg class=\"callout-icon\" width=\"18\" height=\"18\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><circle cx=\"12\" cy=\"12\" r=\"10\"/><path d=\"m15 9-6 6M9 9l6 6\"/></svg>"
        }
        "returns" | "tip" => {
            "<svg class=\"callout-icon\" width=\"18\" height=\"18\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M20 6 9 17l-5-5\"/></svg>"
        }
        _ => {
            "<svg class=\"callout-icon\" width=\"18\" height=\"18\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><circle cx=\"12\" cy=\"12\" r=\"10\"/><path d=\"M12 16v-4M12 8h.01\"/></svg>"
        }
    }
}

/// Minimal CommonMark + GFM callout + intra-doc link HTML renderer.
pub(super) fn markdown_to_html(
    md: &str,
    links: &[(String, String)],
    type_links: &HashMap<String, String>,
) -> String {
    let mut out = String::new();
    let lines: Vec<&str> = md.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        // Fenced code block
        if trimmed.starts_with("```") {
            let info = trimmed.trim_start_matches('`').trim();
            i += 1;
            let mut code = String::new();
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                if !code.is_empty() {
                    code.push('\n');
                }
                code.push_str(lines[i]);
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            let (parsed_lang, modifiers) = super::markdown::parse_fence_info(info);
            let is_dark = parsed_lang.is_empty() || parsed_lang == "dark";
            let rendered_code = if is_dark {
                highlight_dark_linked(&code, Some(type_links))
            } else if parsed_lang == "dil" {
                highlight_dil(&code)
            } else {
                html_escape(&code)
            };
            let mod_badge = modifiers.iter().find_map(|m| match m {
                FenceModifier::Error(_) => Some(("error", "compile-fail")),
                FenceModifier::Panic(_) => Some(("panic", "panics")),
                FenceModifier::Abort => Some(("panic", "aborts")),
                FenceModifier::Exit(_) => Some(("info", "exits")),
                _ => None,
            });
            let badge_html = if let Some((kind, label)) = mod_badge {
                format!("<span class=\"code-badge\" data-kind=\"{kind}\">{label}</span>")
            } else {
                String::new()
            };
            let code_cls = if parsed_lang.is_empty() {
                "dark"
            } else {
                parsed_lang.as_str()
            };
            // what the sample above it prints
            let wrap_cls = if parsed_lang == "output" { "code-wrap is-output" } else { "code-wrap" };
            let _ = writeln!(
                out,
                "<div class=\"{wrap_cls}\">{badge_html}<pre><code class=\"lang-{}\">{rendered_code}</code></pre><button class=\"copy-btn\" type=\"button\">Copy</button></div>",
                html_escape(code_cls),
            );
            continue;
        }
        // GFM callout `> [!KIND]`
        if let Some(rest) = trimmed.strip_prefix('>') {
            let rest = rest.trim_start();
            if let Some(inner) = rest.strip_prefix("[!")
                && let Some(end) = inner.find(']')
            {
                let kind = inner[..end].to_ascii_lowercase();
                let title = inner[..end].to_ascii_uppercase();
                i += 1;
                let mut body = Vec::new();
                while i < lines.len() {
                    if let Some(after) = lines[i].trim_start().strip_prefix('>') {
                        body.push(after.strip_prefix(' ').unwrap_or(after));
                        i += 1;
                    } else {
                        break;
                    }
                }
                let icon = callout_icon_svg(&kind);
                let _ = writeln!(
                    out,
                    "<div class=\"callout callout-{kind}\">{icon}<strong>{title}</strong><p>{}</p></div>",
                    inline_md_to_html(&body.join("\n"), links)
                );
                continue;
            }
        }
        // Block quote
        if trimmed.starts_with('>') {
            let mut body = Vec::new();
            while i < lines.len()
                && let Some(after) = lines[i].trim_start().strip_prefix('>')
            {
                body.push(after.trim());
                i += 1;
            }
            let _ = writeln!(out, "<blockquote><p>{}</p></blockquote>", inline_md_to_html(&body.join(" "), links));
            continue;
        }
        // Headings (demoted inside doc prose so `# Examples` renders as semantic `<h3>`)
        if trimmed.starts_with('#') {
            let level = trimmed.bytes().take_while(|&b| b == b'#').count();
            let html_level = (level + 2).min(6);
            let text = trimmed[level..].trim();
            let _ = writeln!(
                out,
                "<h{html_level} class=\"sub-heading\">{}</h{html_level}>",
                inline_md_to_html(text, links)
            );
            i += 1;
            continue;
        }
        // Unordered list (`- item` or `* item`)
        if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
            out.push_str("<ul>\n");
            while i < lines.len() {
                let t = lines[i].trim();
                let Some(item_text) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) else {
                    break;
                };
                let _ = writeln!(out, "  <li>{}</li>", inline_md_to_html(item_text, links));
                i += 1;
            }
            out.push_str("</ul>\n");
            continue;
        }
        // GFM table: a row of `|` cells with a `|---|` row under it
        if starts_table(&lines[i..]) {
            out.push_str("<div class=\"table-wrap\"><table><thead><tr>");
            for cell in table_cells(trimmed) {
                let _ = write!(out, "<th>{}</th>", inline_md_to_html(&cell, links));
            }
            out.push_str("</tr></thead><tbody>\n");
            i += 2;
            while i < lines.len() && lines[i].trim().starts_with('|') {
                out.push_str("<tr>");
                for cell in table_cells(lines[i].trim()) {
                    let _ = write!(out, "<td>{}</td>", inline_md_to_html(&cell, links));
                }
                out.push_str("</tr>\n");
                i += 1;
            }
            out.push_str("</tbody></table></div>\n");
            continue;
        }
        // Paragraph
        let mut para = Vec::new();
        while i < lines.len() {
            let t = lines[i].trim();
            if t.is_empty()
                || t.starts_with("```")
                || t.starts_with('#')
                || t.starts_with('>')
                || t.starts_with("- ")
                || t.starts_with("* ")
                || starts_table(&lines[i..])
            {
                break;
            }
            para.push(t);
            i += 1;
        }
        let _ = writeln!(out, "<p>{}</p>", inline_md_to_html(&para.join(" "), links));
    }
    out
}

/// Whether `lines` opens a table: a row of cells and the `|---|` row that separates the header.
fn starts_table(lines: &[&str]) -> bool {
    let [head, rule, ..] = lines else { return false };
    let (head, rule) = (head.trim(), rule.trim());
    head.starts_with('|') && rule.starts_with('|') && rule.contains('-') && rule.chars().all(|c| "|-: ".contains(c))
}

/// The cells of a table row. A `|` written `\|`, or inside backticks, is part of its cell.
fn table_cells(row: &str) -> Vec<String> {
    let row = row.strip_prefix('|').unwrap_or(row);
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut code = false;
    let mut chars = row.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => cell.extend(chars.next()),
            '|' if !code => cells.push(std::mem::take(&mut cell).trim().to_owned()),
            _ => {
                code ^= c == '`';
                cell.push(c);
            }
        }
    }
    if !cell.trim().is_empty() {
        cells.push(cell.trim().to_owned());
    }
    cells
}

/// Strips Markdown intra-doc link syntax (`[`Target`]`, `[label][`Target`]`) and backticks
/// into clean plain text for search-index summaries.
fn plain_summary(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // `[label][`target`]` -> `label`
        if bytes[i] == b'[' && bytes.get(i + 1) != Some(&b'`') {
            if let Some(mid) = text[i + 1..].find("][`") {
                let label = &text[i + 1..i + 1 + mid];
                let after = i + 1 + mid + 3;
                if let Some(end_tick) = text[after..].find("`]") {
                    out.push_str(&plain_summary(label));
                    i = after + end_tick + 2;
                    continue;
                }
            }
        }
        // `[`target`]` -> `target`
        if bytes[i] == b'[' && bytes.get(i + 1) == Some(&b'`') {
            if let Some(end_tick) = text[i + 2..].find('`') {
                let end = i + 2 + end_tick;
                if bytes.get(end + 1) == Some(&b']') {
                    out.push_str(text[i + 2..end].trim());
                    i = end + 2;
                    continue;
                }
            }
        }
        // `` `code` `` -> `code`
        if bytes[i] == b'`' {
            if let Some(end_tick) = text[i + 1..].find('`') {
                out.push_str(&text[i + 1..i + 1 + end_tick]);
                i = i + 2 + end_tick;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub(super) fn inline_md_to_html(text: &str, links: &[(String, String)]) -> String {
    let mut out = String::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // `[label][`target`]` intra-doc link
        if bytes[i] == b'[' && bytes.get(i + 1) != Some(&b'`') {
            if let Some(mid) = text[i + 1..].find("][`") {
                let label = &text[i + 1..i + 1 + mid];
                let after = i + 1 + mid + 3;
                if let Some(end_tick) = text[after..].find("`]") {
                    let target = text[after..after + end_tick].trim();
                    let label_html = inline_md_to_html(label, &[]);
                    if let Some((_, href)) = links.iter().find(|(k, _)| k == target) {
                        let _ = write!(
                            out,
                            "<a href=\"{}\">{label_html}</a>",
                            html_escape(href),
                        );
                    } else {
                        out.push_str(&label_html);
                    }
                    i = after + end_tick + 2;
                    continue;
                }
            }
        }
        // `[`target`]` intra-doc link
        if bytes[i] == b'[' && bytes.get(i + 1) == Some(&b'`') {
            if let Some(end_tick) = text[i + 2..].find('`') {
                let end = i + 2 + end_tick;
                // followed by `(`, it is a Markdown link whose label is code
                if bytes.get(end + 1) == Some(&b']') && bytes.get(end + 2) != Some(&b'(') {
                    let target = text[i + 2..end].trim();
                    if let Some((_, href)) = links.iter().find(|(k, _)| k == target) {
                        let _ = write!(
                            out,
                            "<a href=\"{}\"><code>{}</code></a>",
                            html_escape(href),
                            html_escape(target)
                        );
                    } else {
                        let _ = write!(out, "<code>{}</code>", html_escape(target));
                    }
                    i = end + 2;
                    continue;
                }
            }
        }
        // `[label](url)` link
        if bytes[i] == b'['
            && let Some(mid) = text[i + 1..].find("](")
            && !text[i + 1..i + 1 + mid].contains('[')
            && let Some(end) = text[i + 3 + mid..].find(')')
        {
            let label = inline_md_to_html(&text[i + 1..i + 1 + mid], &[]);
            let target = &text[i + 3 + mid..i + 3 + mid + end];
            // an item's name (`Self.raw`) in place of an address: its page if it is a known link, else no link
            let is_address = target.contains('/') || target.contains('#') || target.ends_with(".html");
            let href = links.iter().find(|(k, _)| k == target).map(|(_, href)| href.as_str()).or(is_address.then_some(target));
            match href {
                Some(href) => {
                    let _ = write!(out, "<a href=\"{}\">{label}</a>", html_escape(href));
                }
                None => out.push_str(&label),
            }
            i += 4 + mid + end;
            continue;
        }
        // `**bold**`
        if text[i..].starts_with("**")
            && let Some(end) = text[i + 2..].find("**")
            && end > 0
        {
            let _ = write!(out, "<strong>{}</strong>", inline_md_to_html(&text[i + 2..i + 2 + end], links));
            i += end + 4;
            continue;
        }
        // Inline `code`
        if bytes[i] == b'`' {
            if let Some(end_tick) = text[i + 1..].find('`') {
                let code = &text[i + 1..i + 1 + end_tick];
                let _ = write!(out, "<code>{}</code>", html_escape(code));
                i = i + 2 + end_tick;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        match ch {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
        i += ch.len_utf8();
    }
    out
}

/// Removes hidden ```` ```dark setup ```` fenced blocks from Markdown before rendering to users.
fn strip_setup_fences(md: &str) -> String {
    let mut out = String::new();
    let lines: Vec<&str> = md.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if trimmed.starts_with("```") {
            let info = trimmed.trim_start_matches('`').trim();
            let (_, mods) = super::markdown::parse_fence_info(info);
            if mods.contains(&FenceModifier::Setup) {
                i += 1;
                while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                    i += 1;
                }
                if i < lines.len() {
                    i += 1;
                }
                continue;
            }
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(lines[i]);
        i += 1;
    }
    out.trim().to_owned()
}

fn extend_header(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    let full = node_text(tokens, tree, node);
    full.split('{')
        .next()
        .unwrap_or(&full)
        .trim()
        .to_owned()
}

fn node_line_range(tokens: &Tokens, tree: &Tree, node: NodeId) -> Option<(u32, u32)> {
    let cn = tree.cst.node(node);
    if cn.children.is_empty() || !cn.token.is_valid() {
        return None;
    }
    let s = tokens.get_token_offset(cn.token.start_index()) as usize;
    let last = cn.token.end_index();
    let e = tokens.get_token_offset(last) as usize;
    let src = tokens.source.as_str().as_bytes();
    let start_line = src
        .get(..s)
        .map(|b| b.iter().filter(|&&c| c == b'\n').count() as u32 + 1)
        .unwrap_or(1);
    let end_line = src
        .get(..e)
        .map(|b| b.iter().filter(|&&c| c == b'\n').count() as u32 + 1)
        .unwrap_or(start_line);
    Some((start_line, end_line.max(start_line)))
}

/// Strips compiler-internal attributes (`@compiler(...)`, `@inline`, `@doc(...)`) from a rendered
/// signature while preserving user-facing attributes (`@unsafe`, `@export`, `@import`, `@drop`,
/// `@copy`, `@noexit`, `@operator`, `@fn.flavour`).
fn strip_internal_attrs(src: &str) -> String {
    const INTERNAL_ATTRS: &[&str] = &["compiler", "inline", "doc"];

    let mut out_lines: Vec<String> = Vec::new();
    for line in src.lines() {
        let indent_len = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
        let indent = &line[..indent_len];
        let rest = &line[indent_len..];
        let bytes = rest.as_bytes();

        let mut cleaned = String::with_capacity(rest.len());
        let mut i = 0usize;
        let mut in_quote: Option<u8> = None;
        let mut removed_any = false;
        while i < bytes.len() {
            let b = bytes[i];
            if let Some(q) = in_quote {
                cleaned.push(b as char);
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    cleaned.push(bytes[i] as char);
                } else if b == q {
                    in_quote = None;
                }
                i += 1;
                continue;
            }
            if b == b'"' || b == b'\'' {
                in_quote = Some(b);
                cleaned.push(b as char);
                i += 1;
                continue;
            }
            if b == b'@' && bytes.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic()) {
                let name_start = i + 1;
                let mut j = name_start;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_')
                {
                    j += 1;
                }
                let attr_name = &rest[name_start..j];
                if INTERNAL_ATTRS.contains(&attr_name) {
                    // Skip optional balanced `(...)` argument list.
                    if bytes.get(j) == Some(&b'(') {
                        let mut depth = 0usize;
                        while j < bytes.len() {
                            match bytes[j] {
                                b'(' => depth += 1,
                                b')' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        j += 1;
                                        break;
                                    }
                                }
                                b'"' => {
                                    j += 1;
                                    while j < bytes.len() {
                                        if bytes[j] == b'\\' {
                                            j += 2;
                                        } else if bytes[j] == b'"' {
                                            break;
                                        } else {
                                            j += 1;
                                        }
                                    }
                                }
                                _ => {}
                            }
                            j += 1;
                        }
                    }
                    // Consume trailing horizontal spaces after the removed attribute.
                    while j < bytes.len() && bytes[j] == b' ' {
                        j += 1;
                    }
                    removed_any = true;
                    i = j;
                    continue;
                }
            }
            let ch = rest[i..].chars().next().unwrap();
            cleaned.push(ch);
            i += ch.len_utf8();
        }
        let cleaned_trimmed = cleaned.trim_end();
        if removed_any && cleaned_trimmed.is_empty() {
            // Whole line was an internal attribute; drop it cleanly.
            continue;
        }
        out_lines.push(format!("{indent}{cleaned_trimmed}"));
    }
    out_lines.join("\n")
}

fn node_base_indent(tokens: &Tokens, tree: &Tree, node: NodeId) -> usize {
    let cn = tree.cst.node(node);
    if cn.children.is_empty() || !cn.token.is_valid() {
        return 0;
    }
    let s = tokens.get_token_offset(cn.token.start_index()) as usize;
    let src = tokens.source.as_str().as_bytes();
    let line_start = src[..s]
        .iter()
        .rposition(|&b| b == b'\n')
        .map(|p| p + 1)
        .unwrap_or(0);
    src[line_start..s]
        .iter()
        .take_while(|&&b| b == b' ' || b == b'\t')
        .count()
}

fn strip_doc_comment_lines(src: &str, base_indent: usize) -> String {
    let mut out = String::new();
    let mut first = true;
    for raw_line in src.lines() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("///") || trimmed.starts_with("//!") {
            continue;
        }
        let cleaned = if first {
            first = false;
            raw_line.trim_start().trim_end()
        } else {
            // Strip at most `base_indent` outer indentation bytes while preserving all inner indentation.
            let mut cut = 0usize;
            for &b in raw_line.as_bytes() {
                if cut >= base_indent || (b != b' ' && b != b'\t') {
                    break;
                }
                cut += 1;
            }
            raw_line[cut..].trim_end()
        };
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(cleaned);
    }
    out.trim_end().to_owned()
}

/// Replaces compiler-internal `builtin.<path>(...)` expressions in rendered doc signatures
/// with `/* internal */` so public API docs never expose private compiler hooks.
fn redact_builtin_exprs(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        let at_word_start = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if at_word_start && src[i..].starts_with("builtin.") {
            let mut j = i + "builtin.".len();
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'.')
            {
                j += 1;
            }
            if bytes.get(j) == Some(&b'(') {
                let mut depth = 0usize;
                while j < bytes.len() {
                    match bytes[j] {
                        b'(' => depth += 1,
                        b')' => {
                            depth -= 1;
                            if depth == 0 {
                                j += 1;
                                break;
                            }
                        }
                        b'"' | b'\'' => {
                            let q = bytes[j];
                            j += 1;
                            while j < bytes.len() {
                                if bytes[j] == b'\\' {
                                    j += 2;
                                } else if bytes[j] == q {
                                    break;
                                } else {
                                    j += 1;
                                }
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
            }
            out.push_str("/* internal */");
            i = j;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn decl_signature(
    session: &Session,
    file: FileId,
    tokens: &Tokens,
    tree: &Tree,
    node: NodeId,
    opaque: bool,
) -> String {
    let base_indent = node_base_indent(tokens, tree, node);
    let full = node_text(tokens, tree, node);

    // Handle `struct` / `union` / `enum` / `trait` with `@doc(opaque)`, `@private`, or `@doc(hidden)` members.
    if tree.kind(node) == K::Const {
        let val = tree.child(node, 3);
        let is_agg = matches!(tree.kind(val), K::Struct | K::Union | K::Enum | K::Trait);
        if is_agg && full.contains('{') {
            let is_trait = tree.kind(val) == K::Trait;
            let members: Vec<NodeId> = tree
                .nodes(val)
                .filter(|&c| {
                    if is_trait {
                        tree.kind(c) == K::Const
                            || (tree.kind(c) == K::Var
                                && tree.kind(tree.child(c, 2)) != K::None
                                && tree.kind(tree.child(c, 3)) == K::None)
                    } else {
                        matches!(
                            tree.kind(c),
                            K::Field | K::CtField | K::UsingField | K::Variant
                        )
                    }
                })
                .collect();
            let any_hidden = opaque
                || members
                    .iter()
                    .any(|&c| is_member_hidden(session, file, tokens, tree, c));
            if any_hidden {
                let header_raw = full.split('{').next().unwrap_or(&full);
                let header = strip_internal_attrs(&strip_doc_comment_lines(header_raw, base_indent));
                let header = header.trim();
                let visible: Vec<String> = if opaque {
                    Vec::new()
                } else {
                    members
                        .iter()
                        .copied()
                        .filter(|&c| !is_member_hidden(session, file, tokens, tree, c))
                        .map(|c| {
                            if is_trait && tree.kind(c) == K::Const {
                                decl_signature(session, file, tokens, tree, c, false)
                            } else {
                                let m_indent = node_base_indent(tokens, tree, c);
                                let raw = node_text(tokens, tree, c);
                                let clean =
                                    strip_internal_attrs(&strip_doc_comment_lines(&raw, m_indent));
                                redact_builtin_exprs(clean.trim().trim_end_matches(','))
                            }
                        })
                        .filter(|s| !s.is_empty())
                        .collect()
                };
                if visible.is_empty() {
                    return format_dark_signature(&format!("{header} {{ /* internal */ }}"));
                }
                let mut rebuilt = format!("{header} {{\n");
                for m in visible {
                    for (li, line) in m.lines().enumerate() {
                        if li > 0 {
                            rebuilt.push('\n');
                        }
                        rebuilt.push_str("    ");
                        rebuilt.push_str(line);
                    }
                    if is_trait {
                        rebuilt.push('\n');
                    } else {
                        rebuilt.push_str(",\n");
                    }
                }
                rebuilt.push_str("    /* ... */\n}");
                return format_dark_signature(&rebuilt);
            }
        }
    }

    // Trim body (`{ ... }` or `= expr`) from function signatures, and hide struct-literal initializers
    // on constants (`heap :: Allocator { ... }` -> `heap :: Allocator`).
    let cleaned = if tree.kind(node) == K::Const && tree.kind(tree.child(node, 3)) == K::Fn {
        let fn_node = tree.child(node, 3);
        let body = tree.child(fn_node, 4);
        if tree.kind(body) != K::None {
            let b_cn = tree.cst.node(body);
            let n_cn = tree.cst.node(node);
            if !b_cn.children.is_empty() && b_cn.token.is_valid() && n_cn.token.is_valid() {
                let s = tokens.get_token_offset(n_cn.token.start_index()) as usize;
                let e = tokens.get_token_offset(b_cn.token.start_index()) as usize;
                if e > s {
                    let raw = tokens.source.as_str()[s..e].trim();
                    let trimmed = raw.strip_suffix('=').unwrap_or(raw).trim();
                    strip_doc_comment_lines(trimmed, base_indent)
                } else {
                    strip_doc_comment_lines(&full, base_indent)
                }
            } else {
                strip_doc_comment_lines(&full, base_indent)
            }
        } else {
            strip_doc_comment_lines(&full, base_indent)
        }
    } else if tree.kind(node) == K::Const && tree.kind(tree.child(node, 3)) == K::StructLit {
        let lit = tree.child(node, 3);
        let ty = tree.child(lit, 0);
        let name = node_text(tokens, tree, tree.child(node, 1));
        let ty_text = node_text(tokens, tree, ty);
        if !ty_text.is_empty() {
            format!("{name} :: {ty_text}")
        } else {
            strip_doc_comment_lines(&full, base_indent)
        }
    } else {
        strip_doc_comment_lines(&full, base_indent)
    };
    let no_internal = strip_internal_attrs(&cleaned);
    let redacted = redact_builtin_exprs(&no_internal);
    format_dark_signature(&redacted)
}

/// Canonically formats a Dark declaration signature for docs:
/// - Places stacked `@attr(...)` on their own lines above the declaration
/// - Collapses column-alignment runs of spaces outside string literals
/// - Wraps long single-line `{ a, b, ... }` enum/struct/union bodies onto 4-space-indented lines
/// - Wraps long `fn(a: T, b: U, ...)` parameter lists onto 4-space-indented lines
fn format_dark_signature(sig: &str) -> String {
    const MAX_LINE: usize = 78;

    // 1. Normalize each line's internal alignment padding (keeping leading indentation intact)
    //    and break inline `@attr(...) name :: ...` onto separate lines when long.
    let mut norm_lines: Vec<String> = Vec::new();
    for line in sig.lines() {
        let indent_len = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
        let indent = &line[..indent_len];
        let body = collapse_inner_spaces(&line[indent_len..]);
        if indent_len == 0 && body.starts_with('@') {
            if let Some((attrs, rest)) = split_leading_attrs(&body)
                && !rest.is_empty()
                && (body.len() > MAX_LINE || rest.contains('{'))
            {
                norm_lines.push(attrs);
                norm_lines.push(rest);
                continue;
            }
        }
        norm_lines.push(format!("{indent}{body}"));
    }

    // 2. Wrap long single-line `{ ... }` bodies and `fn(...)` parameter lists.
    let mut out: Vec<String> = Vec::new();
    for line in norm_lines {
        if line.len() > MAX_LINE {
            if let Some(wrapped) = try_wrap_braced_line(&line) {
                out.extend(wrapped);
                continue;
            }
            if let Some(wrapped) = try_wrap_fn_params(&line) {
                out.extend(wrapped);
                continue;
            }
        }
        out.push(line);
    }
    out.join("\n")
}

/// Collapses runs of multiple ASCII spaces outside string/char literals into a single space.
fn collapse_inner_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut prev_space = false;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == q {
                in_quote = None;
            }
            prev_space = false;
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quote = Some(b);
            out.push(b as char);
            prev_space = false;
            i += 1;
            continue;
        }
        if b == b' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
            i += 1;
            continue;
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        prev_space = false;
        i += ch.len_utf8();
    }
    out.trim_end().to_owned()
}

/// Splits leading `@attr` / `@attr(...)` prefixes from the remainder of a single line.
fn split_leading_attrs(line: &str) -> Option<(String, String)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut last_attr_end = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        if bytes.get(i) != Some(&b'@') {
            break;
        }
        i += 1;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
        {
            i += 1;
        }
        if bytes.get(i) == Some(&b'(') {
            let mut depth = 0usize;
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    b'"' => {
                        i += 1;
                        while i < bytes.len() {
                            if bytes[i] == b'\\' {
                                i += 2;
                            } else if bytes[i] == b'"' {
                                break;
                            } else {
                                i += 1;
                            }
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        last_attr_end = i;
    }
    if last_attr_end == 0 {
        return None;
    }
    let attrs = line[..last_attr_end].trim().to_owned();
    let rest = line[last_attr_end..].trim().to_owned();
    Some((attrs, rest))
}

/// Splits `s` on top-level commas (depth 0 for `()`, `[]`, `{}` and outside strings).
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_quote: Option<u8> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => in_quote = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                let item = s[start..i].trim();
                if !item.is_empty() {
                    parts.push(item);
                }
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Expands a single-line `... { item1, item2, ... }` into a multi-line 4-space-indented block.
fn try_wrap_braced_line(line: &str) -> Option<Vec<String>> {
    let open = line.find('{')?;
    let close = line.rfind('}')?;
    if close <= open {
        return None;
    }
    let prefix = line[..open].trim_end();
    let inner = line[open + 1..close].trim();
    let suffix = line[close + 1..].trim();
    let items = split_top_level_commas(inner);
    if items.len() < 2 {
        return None;
    }
    let indent_len = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
    let base = &line[..indent_len];
    let mut out = Vec::with_capacity(items.len() + 2);
    out.push(format!("{prefix} {{"));
    for item in items {
        out.push(format!("{base}    {item},"));
    }
    if suffix.is_empty() {
        out.push(format!("{base}}}"));
    } else {
        out.push(format!("{base}}} {suffix}"));
    }
    Some(out)
}

/// Expands a long single-line `... fn(p1: T1, p2: T2, ...) -> R` parameter list across lines.
fn try_wrap_fn_params(line: &str) -> Option<Vec<String>> {
    let fn_pos = line.find("fn")?;
    let after_fn = &line[fn_pos..];
    let rel_open = after_fn.find('(')?;
    let open = fn_pos + rel_open;

    // Find matching `)` for `open`.
    let bytes = line.as_bytes();
    let mut depth = 0usize;
    let mut close = None;
    let mut in_quote: Option<u8> = None;
    let mut i = open;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => in_quote = Some(b),
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let close = close?;
    let inner = line[open + 1..close].trim();
    let params = split_top_level_commas(inner);
    if params.len() < 2 {
        return None;
    }
    let indent_len = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
    let base = &line[..indent_len];
    let mut out = Vec::with_capacity(params.len() + 2);
    out.push(format!("{}(", &line[..open]));
    for p in params {
        out.push(format!("{base}    {p},"));
    }
    let tail = line[close + 1..].trim_end();
    out.push(format!("{base}){tail}"));
    Some(out)
}

fn param_name_and_type(tokens: &Tokens, tree: &Tree, node: NodeId) -> (String, String) {
    match tree.kind(node) {
        K::Param => (
            node_text(tokens, tree, tree.child(node, 2)),
            node_text(tokens, tree, tree.child(node, 3)),
        ),
        K::SyntaxItem => (
            node_text(tokens, tree, tree.child(node, 0)),
            node_text(tokens, tree, tree.child(node, 1)),
        ),
        _ => (node_text(tokens, tree, node), String::new()),
    }
}

pub(crate) fn node_text(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    let cn = tree.cst.node(node);
    if cn.children.is_empty() || !cn.token.is_valid() {
        return String::new();
    }
    let s = tokens.get_token_offset(cn.token.start_index()) as usize;
    let last = cn.token.end_index();
    let e = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
    tokens.source.as_str().get(s..e).unwrap_or("").trim().to_owned()
}

fn sanitize_id(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

pub(super) fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_and_bold_become_html() {
        let md = "Intro:\n| A | `x | y` |\n|---|---|\n| **b** | c \\| d |\n\nAfter.";
        let html = markdown_to_html(md, &[], &HashMap::new());
        assert!(html.contains("<p>Intro:</p>"), "{html}");
        assert!(html.contains("<th>A</th><th><code>x | y</code></th>"), "{html}");
        assert!(html.contains("<td><strong>b</strong></td><td>c | d</td>"), "{html}");
        assert!(html.contains("<p>After.</p>"), "{html}");
    }
}

#[cfg(test)]
mod quote_tests {
    #[test]
    fn a_plain_quote_is_a_block_quote() {
        let html = super::markdown_to_html("before\n> a\n> b\n\nafter", &[], &Default::default());
        assert_eq!(html, "<p>before</p>\n<blockquote><p>a b</p></blockquote>\n<p>after</p>\n");
    }
}
