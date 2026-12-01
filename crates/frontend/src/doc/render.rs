//! Documentation generator (`dark doc` / `--doc`): renders HTML (with client-side search index),
//! Markdown, and machine-readable JSON from the shared [`crate::doc`] model.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use dark_lang_common::index::Index;

use crate::ids::{EntityId, FileId};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::units::entity::{EntityKind, Visibility};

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
            let signature = decl_signature(tokens, tree, e.node);
            let facts = extract_facts(session, eid);

            let mut params = Vec::new();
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
                if let Some(fdoc) = session.fn_doc(eid) {
                    return_doc = fdoc
                        .return_doc
                        .as_ref()
                        .map(|d| strip_setup_fences(&d.raw_markdown));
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
                                            .params
                                            .get(idx)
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
                            if tree.kind(res_node) == K::Tuple {
                                let mut idx = 0usize;
                                for elem in tree.nodes(res_node) {
                                    if tree.kind(elem) == K::TupleField {
                                        let fname = node_text(tokens, tree, tree.child(elem, 0));
                                        let fty = node_text(tokens, tree, tree.child(elem, 1));
                                        let rdoc = fdoc
                                            .return_field_docs
                                            .get(idx)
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
                }
            } else if tree.kind(e.node) == K::Const {
                let val = tree.child(e.node, 3);
                match tree.kind(val) {
                    K::Struct | K::Union => {
                        for c in tree.nodes(val) {
                            if matches!(tree.kind(c), K::Field | K::CtField | K::UsingField) {
                                let fname = node_text(tokens, tree, tree.child(c, 1));
                                let fty = redact_builtin_exprs(&node_text(tokens, tree, tree.child(c, 2)));
                                let fdoc = session
                                    .member_doc(file, c)
                                    .map(|d| strip_setup_fences(&d.raw_markdown));
                                fields.push(MemberEntry {
                                    name: fname,
                                    ty: fty,
                                    doc: fdoc,
                                    badge: None,
                                });
                            }
                        }
                    }
                    K::Enum => {
                        for c in tree.nodes(val) {
                            if tree.kind(c) == K::Variant {
                                let vname = node_text(tokens, tree, tree.child(c, 1));
                                let payload = tree.child(c, 2);
                                let vty = if tree.kind(payload) != K::None {
                                    node_text(tokens, tree, payload)
                                } else {
                                    String::new()
                                };
                                let vdoc = session
                                    .member_doc(file, c)
                                    .map(|d| strip_setup_fences(&d.raw_markdown));
                                variants.push(MemberEntry {
                                    name: vname,
                                    ty: vty,
                                    doc: vdoc,
                                    badge: None,
                                });
                            }
                        }
                    }
                    K::Trait => {
                        for c in tree.nodes(val) {
                            if tree.kind(c) == K::Const {
                                let mname = node_text(tokens, tree, tree.child(c, 1));
                                let msig = decl_signature(tokens, tree, c);
                                let mdoc = session
                                    .member_doc(file, c)
                                    .map(|d| strip_setup_fences(&d.raw_markdown));
                                let mval = tree.child(c, 3);
                                let badge = if tree.kind(mval) == K::Fn
                                    && tree.kind(tree.child(mval, 4)) != K::None
                                {
                                    Some("provided")
                                } else {
                                    Some("required")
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
                let ext_doc = session.entity_doc(eid);
                if ext_doc.as_ref().is_some_and(|d| d.hidden) {
                    continue;
                }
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
                let (_, tslug) = slug_of(m);
                format!("{tslug}.html")
            }
            ResolvedLink::Field { owner: o, .. } | ResolvedLink::Variant { owner: o, .. } => {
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

/// Renders a scaffolded static HTML documentation site:
/// - `assets/style.css`, `assets/app.js`, `assets/src-viewer.js`, `assets/search-index.js`
/// - `search-index.json`
/// - `index.html` (package overview & module directory)
/// - `<slug>.html` per module (3-column layout, syntax highlighting, scroll-spy TOC, prev/next)
/// - `src/<slug>.html` + `src/<slug>.js` per module (virtualized line-by-line source viewer)
pub fn render_html(modules: &[ModuleDocData]) -> Vec<(String, String)> {
    let mut files = Vec::with_capacity(modules.len() * 3 + 6);

    // 1. Static site assets (written once, shared by every page).
    files.push(("assets/style.css".to_owned(), STYLE_CSS.to_owned()));
    files.push(("assets/app.js".to_owned(), APP_JS.to_owned()));
    files.push(("assets/src-viewer.js".to_owned(), SRC_VIEWER_JS.to_owned()));

    // 2. Search index (`search-index.json` + `assets/search-index.js` so `file://` works too).
    let mut search_entries = Vec::new();
    for m in modules {
        search_entries.push(format!(
            "{{\"name\": {}, \"kind\": \"module\", \"href\": {}, \"summary\": {}}}",
            json_str(&m.module_path),
            json_str(&format!("{}.html", m.slug)),
            json_str(&plain_summary(m.summary.as_deref().unwrap_or("")))
        ));
        for item in &m.items {
            search_entries.push(format!(
                "{{\"name\": {}, \"kind\": {}, \"href\": {}, \"summary\": {}}}",
                json_str(&format!("{}.{}", m.module_path, item.name)),
                json_str(item.kind),
                json_str(&format!("{}.html#{}", m.slug, item.anchor)),
                json_str(&plain_summary(item.summary.as_deref().unwrap_or("")))
            ));
        }
        for ext in &m.extensions {
            let target_short = ext
                .header
                .strip_prefix("extend ")
                .unwrap_or(&ext.header)
                .split(['(', ':', ' '])
                .next()
                .unwrap_or("")
                .trim();
            for method in &ext.methods {
                let qname = if target_short.is_empty() || target_short.starts_with('$') {
                    format!("{}.{}", m.module_path, method.name)
                } else {
                    format!("{}.{target_short}.{}", m.module_path, method.name)
                };
                search_entries.push(format!(
                    "{{\"name\": {}, \"kind\": {}, \"href\": {}, \"summary\": {}}}",
                    json_str(&qname),
                    json_str("method"),
                    json_str(&format!("{}.html#{}", m.slug, method.anchor)),
                    json_str(&plain_summary(method.summary.as_deref().unwrap_or("")))
                ));
            }
        }
    }
    let search_json = format!("[\n  {}\n]\n", search_entries.join(",\n  "));
    files.push(("search-index.json".to_owned(), search_json.clone()));
    files.push((
        "assets/search-index.js".to_owned(),
        format!("window.DARK_DOC_INDEX = {search_json};\n"),
    ));

    // Group modules by package prefix (e.g. `core`, `std`, `app`).
    let packages = group_by_package(modules);
    let site_name = if packages.iter().any(|(p, _)| *p == "core")
        && packages.iter().any(|(p, _)| *p == "std")
    {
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
        "  <div class=\"lead\"><p>Browse every package, module, type, trait, operator, and extension method. Use <kbd>⌘K</kbd> or <kbd>/</kbd> anywhere to jump straight to a symbol.</p></div>\n",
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

    for (pkg, pkg_mods) in &packages {
        let pkg_desc = match *pkg {
            "core" => "Zero-dependency primitives, arithmetic, control-flow forms, reflection, and metaprogramming.",
            "std" => "Allocators, implicit context, dynamic values, growable strings, and standard I/O.",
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
                let index_links: Vec<(String, String)> = m
                    .resolved_links
                    .iter()
                    .map(|(k, href)| {
                        let rebased = if href.starts_with('#') {
                            format!("{}.html{href}", m.slug)
                        } else {
                            href.clone()
                        };
                        (k.clone(), rebased)
                    })
                    .collect();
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

    // 4. Per-module HTML pages
    for (mi, m) in modules.iter().enumerate() {
        let (pkg, short) = m
            .module_path
            .split_once('.')
            .unwrap_or(("module", &m.module_path));

        let mut body = String::new();
        let src_page = format!("src/{}.html", m.slug);
        let _ = writeln!(
            body,
            "<div class=\"page-eyebrow\">Package {}</div>\n<div class=\"module-head-row\"><h1><code>{}</code></h1><a class=\"src-link\" href=\"{}\" title=\"View full source file\">source</a></div>",
            html_escape(pkg),
            html_escape(&m.module_path),
            html_escape(&src_page),
        );
        if !m.markdown.is_empty() {
            body.push_str("<div class=\"lead\">\n");
            body.push_str(&markdown_to_html(&m.markdown, &m.resolved_links));
            body.push_str("</div>\n");
        }

        // Quick symbol index strip when module has multiple declarations.
        if m.items.len() >= 2 {
            body.push_str("<div class=\"symbol-summary-bar\" aria-label=\"Module symbols\">\n");
            for item in &m.items {
                let _ = writeln!(
                    body,
                    "  <a class=\"symbol-chip\" href=\"#{}\"><span class=\"symbol-chip-dot\" data-kind=\"{}\"></span>{}</a>",
                    html_escape(&item.anchor),
                    html_escape(item.kind),
                    html_escape(&item.name)
                );
            }
            body.push_str("</div>\n");
        }

        let mut toc = Vec::new();
        if !m.items.is_empty() {
            body.push_str("<div class=\"section-divider\">Declarations</div>\n");
            for item in &m.items {
                toc.push((item.anchor.clone(), item.name.clone(), false));
                render_item_html(&mut body, item, false, &src_page);
            }
        }
        if !m.extensions.is_empty() {
            body.push_str("<div class=\"section-divider\">Implementations &amp; Extensions</div>\n");
            for ext in &m.extensions {
                let short_hdr = ext
                    .header
                    .strip_prefix("extend ")
                    .unwrap_or(&ext.header)
                    .to_owned();
                toc.push((ext.anchor.clone(), format!("extend {short_hdr}"), false));
                let ext_src_link = src_link_html(&src_page, ext.line_range);
                let _ = writeln!(
                    body,
                    "<section class=\"ext-block\" id=\"{}\">\n  <h3 class=\"ext-header\"><span class=\"ext-header-left\"><code>{}</code><a class=\"anchor-link\" href=\"#{}\" aria-label=\"Link to extension\">#</a></span>{ext_src_link}</h3>",
                    html_escape(&ext.anchor),
                    highlight_dark(&ext.header),
                    html_escape(&ext.anchor),
                );
                if !ext.markdown.is_empty() {
                    body.push_str("<div class=\"item-doc\">\n");
                    body.push_str(&markdown_to_html(&ext.markdown, &ext.resolved_links));
                    body.push_str("</div>\n");
                }
                for method in &ext.methods {
                    toc.push((method.anchor.clone(), method.name.clone(), true));
                    render_item_html(&mut body, method, true, &src_page);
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
            format!("{}.html", m.slug),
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

        // 5. Virtualized source viewer page (`src/<slug>.html`) + pre-highlighted line data (`src/<slug>.js`).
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

fn render_item_html(body: &mut String, item: &ItemDocData, is_method: bool, src_page: &str) {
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
        highlight_dark(&item.signature)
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
        body.push_str(&markdown_to_html(&item.markdown, &item.resolved_links));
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
            &item.resolved_links,
        ));
    }
    if let Some(ret) = &item.return_doc {
        body.push_str("  <h3 class=\"sub-heading\">Returns</h3>\n  <div class=\"item-doc\">\n");
        body.push_str(&markdown_to_html(ret, &item.resolved_links));
        body.push_str("  </div>\n");
    }
    if !item.return_fields.is_empty() {
        body.push_str(&render_member_table_html(
            "Return Fields",
            "Type",
            &item.return_fields,
            &item.resolved_links,
        ));
    }
    if !item.fields.is_empty() {
        body.push_str(&render_member_table_html(
            "Fields",
            "Type",
            &item.fields,
            &item.resolved_links,
        ));
    }
    if !item.variants.is_empty() {
        body.push_str(&render_member_table_html(
            "Variants",
            "Payload",
            &item.variants,
            &item.resolved_links,
        ));
    }
    if !item.trait_methods.is_empty() {
        body.push_str(&render_member_table_html(
            "Trait Members",
            "Signature",
            &item.trait_methods,
            &item.resolved_links,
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
) -> String {
    let has_type = members.iter().any(|m| !m.ty.trim().is_empty());
    let has_desc = members
        .iter()
        .any(|m| m.doc.as_deref().is_some_and(|d| !d.trim().is_empty()));
    if !has_type && !has_desc {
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
        let _ = write!(
            out,
            "    <tr><td class=\"col-name\"><code>{}</code>{badge_html}</td>",
            html_escape(&m.name)
        );
        if has_type {
            if m.ty.trim().is_empty() {
                out.push_str("<td class=\"col-type\"><span class=\"muted-dash\">—</span></td>");
            } else {
                let _ = write!(
                    out,
                    "<td class=\"col-type\"><code>{}</code></td>",
                    highlight_dark(&m.ty)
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
fn render_layout(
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

/// Lightweight build-time Dark syntax highlighter for signatures and fenced `dark` code blocks.
fn highlight_dark(src: &str) -> String {
    const KEYWORDS: &[&str] = &[
        "fn", "struct", "enum", "union", "trait", "extend", "where", "within", "use", "return",
        "if", "else", "match", "for", "while", "in", "inout", "out", "move", "using", "unsafe",
        "is", "true", "false", "type", "self", "Self", "comptime", "opaque", "packed",
        "transparent",
    ];
    const PRIM_TYPES: &[&str] = &[
        "i8", "i16", "i32", "i64", "i128", "isize", "u2", "u8", "u16", "u31", "u32", "u64",
        "u128", "usize", "f16", "bf16", "f32", "f64", "f128", "bool", "str", "never", "i32x4",
        "u8x16", "f32x8",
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
        // Line comment `//...`
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let _ = write!(out, "<span class=\"tok-cmt\">{}</span>", html_escape(&src[start..i]));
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
            if KEYWORDS.contains(&word) {
                let _ = write!(out, "<span class=\"tok-kw\">{}</span>", html_escape(word));
            } else if PRIM_TYPES.contains(&word)
                || word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            {
                let _ = write!(out, "<span class=\"tok-type\">{}</span>", html_escape(word));
            } else if src[i..].trim_start().starts_with("::") {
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
fn markdown_to_html(md: &str, links: &[(String, String)]) -> String {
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
            let lang = trimmed.trim_start_matches('`').trim();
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
            let is_dark = lang.is_empty() || lang.starts_with("dark");
            let rendered_code = if is_dark {
                highlight_dark(&code)
            } else {
                html_escape(&code)
            };
            let _ = writeln!(
                out,
                "<div class=\"code-wrap\"><pre><code class=\"lang-{}\">{rendered_code}</code></pre><button class=\"copy-btn\" type=\"button\">Copy</button></div>",
                html_escape(lang),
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
        // Headings
        if trimmed.starts_with('#') {
            let level = trimmed.bytes().take_while(|&b| b == b'#').count().min(6);
            let text = trimmed[level..].trim();
            let _ = writeln!(out, "<h{level}>{}</h{level}>", inline_md_to_html(text, links));
            i += 1;
            continue;
        }
        // Paragraph
        let mut para = Vec::new();
        while i < lines.len() {
            let t = lines[i].trim();
            if t.is_empty() || t.starts_with("```") || t.starts_with('#') || t.starts_with('>') {
                break;
            }
            para.push(t);
            i += 1;
        }
        let _ = writeln!(out, "<p>{}</p>", inline_md_to_html(&para.join(" "), links));
    }
    out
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

fn inline_md_to_html(text: &str, links: &[(String, String)]) -> String {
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
                if bytes.get(end + 1) == Some(&b']') {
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
/// signature while preserving user-facing attributes (`@unsafe`, `@export`, `@extern`, `@drop`,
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

fn decl_signature(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    let base_indent = node_base_indent(tokens, tree, node);
    let full = node_text(tokens, tree, node);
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

fn node_text(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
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

fn html_escape(s: &str) -> String {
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
