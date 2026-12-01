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
    /// `(raw_target, resolved_href)` for intra-doc links inside this item's docs.
    pub resolved_links: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct ModuleDocData {
    pub file: FileId,
    pub module_path: String,
    pub slug: String,
    pub summary: Option<String>,
    pub markdown: String,
    pub resolved_links: Vec<(String, String)>,
    pub items: Vec<ItemDocData>,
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
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != file
                || e.owner.is_some()
                || matches!(
                    e.kind,
                    EntityKind::Import(_)
                        | EntityKind::Comptime
                        | EntityKind::Instance
                        | EntityKind::Extension
                )
            {
                continue;
            }
            if e.visibility == Visibility::File {
                continue;
            }
            let Some(name_id) = e.name else { continue };
            let name = session.stores.identifiers().get(name_id).to_owned();

            let item_doc = session.entity_doc(eid);
            if item_doc.as_ref().is_some_and(|d| d.hidden) {
                continue;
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
                                let fty = node_text(tokens, tree, tree.child(c, 2));
                                let fdoc = session
                                    .member_doc(file, c)
                                    .map(|d| strip_setup_fences(&d.raw_markdown));
                                fields.push(MemberEntry {
                                    name: fname,
                                    ty: fty,
                                    doc: fdoc,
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
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }

            items.push(ItemDocData {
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
                resolved_links,
            });
        }

        modules.push(ModuleDocData {
            file,
            module_path,
            slug,
            summary,
            markdown,
            resolved_links: module_links,
            items,
        });
    }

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

/// Renders a self-contained static HTML site (`index.html`, `<slug>.html` per module, and
/// `search-index.json` powering live client-side search).
pub fn render_html(modules: &[ModuleDocData]) -> Vec<(String, String)> {
    let mut files = Vec::with_capacity(modules.len() + 2);

    // 1. Search index JSON.
    let mut search_entries = Vec::new();
    for m in modules {
        search_entries.push(format!(
            "{{\"name\": {}, \"kind\": \"module\", \"href\": {}, \"summary\": {}}}",
            json_str(&m.module_path),
            json_str(&format!("{}.html", m.slug)),
            json_str(m.summary.as_deref().unwrap_or(""))
        ));
        for item in &m.items {
            search_entries.push(format!(
                "{{\"name\": {}, \"kind\": {}, \"href\": {}, \"summary\": {}}}",
                json_str(&format!("{}.{}", m.module_path, item.name)),
                json_str(item.kind),
                json_str(&format!("{}.html#{}", m.slug, item.anchor)),
                json_str(item.summary.as_deref().unwrap_or(""))
            ));
        }
    }
    let search_json = format!("[\n  {}\n]\n", search_entries.join(",\n  "));
    files.push(("search-index.json".to_owned(), search_json.clone()));

    let sidebar = build_sidebar_html(modules);

    // 2. index.html
    let mut index_body = String::from("<h1>Modules</h1>\n<ul class=\"module-list\">\n");
    for m in modules {
        let _ = write!(
            index_body,
            "  <li><a href=\"{}.html\"><code>{}</code></a>",
            html_escape(&m.slug),
            html_escape(&m.module_path)
        );
        if let Some(s) = &m.summary {
            let _ = write!(index_body, " — {}", html_escape(s));
        }
        index_body.push_str("</li>\n");
    }
    index_body.push_str("</ul>\n");
    files.push((
        "index.html".to_owned(),
        html_shell("Dark Documentation", &sidebar, &index_body, &search_json),
    ));

    // 3. Per-module HTML pages
    for m in modules {
        let mut body = format!("<h1>Module <code>{}</code></h1>\n", html_escape(&m.module_path));
        if !m.markdown.is_empty() {
            body.push_str(&markdown_to_html(&m.markdown, &m.resolved_links));
        }
        for item in &m.items {
            let _ = writeln!(body, "<section class=\"item\" id=\"{}\">", html_escape(&item.anchor));
            let _ = write!(
                body,
                "  <h2><span class=\"kind\">{}</span> <code>{}</code>",
                html_escape(item.kind),
                html_escape(&item.name)
            );
            for b in item.facts.badges() {
                let _ = write!(body, " <span class=\"badge\">{}</span>", html_escape(&b));
            }
            body.push_str("</h2>\n");
            let _ = writeln!(
                body,
                "  <pre class=\"sig\"><code>{}</code></pre>",
                html_escape(&item.signature)
            );
            if let Some(usage) = &item.facts.syntax_usage {
                let _ = writeln!(
                    body,
                    "  <p class=\"usage\"><strong>Syntax:</strong> <code>{}</code></p>",
                    html_escape(usage)
                );
            }
            if !item.markdown.is_empty() {
                body.push_str(&markdown_to_html(&item.markdown, &item.resolved_links));
            }
            if !item.params.is_empty() {
                body.push_str(&render_member_table_html("Parameters", &item.params));
            }
            if let Some(ret) = &item.return_doc {
                body.push_str("  <h3>Returns</h3>\n");
                body.push_str(&markdown_to_html(ret, &item.resolved_links));
            }
            if !item.return_fields.is_empty() {
                body.push_str(&render_member_table_html("Return Fields", &item.return_fields));
            }
            if !item.fields.is_empty() {
                body.push_str(&render_member_table_html("Fields", &item.fields));
            }
            if !item.variants.is_empty() {
                body.push_str(&render_member_table_html("Variants", &item.variants));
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
        files.push((
            format!("{}.html", m.slug),
            html_shell(
                &format!("{} — Dark Docs", m.module_path),
                &sidebar,
                &body,
                &search_json,
            ),
        ));
    }

    files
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
        fs::write(&path, content)?;
        written.push(path);
    }
    Ok(written)
}

fn render_member_table_html(heading: &str, members: &[MemberEntry]) -> String {
    let mut out = format!(
        "  <h3>{}</h3>\n  <table><thead><tr><th>Name</th><th>Type</th><th>Description</th></tr></thead><tbody>\n",
        html_escape(heading)
    );
    for m in members {
        let _ = writeln!(
            out,
            "    <tr><td><code>{}</code></td><td><code>{}</code></td><td>{}</td></tr>",
            html_escape(&m.name),
            html_escape(&m.ty),
            html_escape(m.doc.as_deref().unwrap_or(""))
        );
    }
    out.push_str("  </tbody></table>\n");
    out
}

fn build_sidebar_html(modules: &[ModuleDocData]) -> String {
    let mut out = String::from("<nav class=\"sidebar\"><a class=\"brand\" href=\"index.html\">Dark Docs</a>\n<input id=\"search\" type=\"search\" placeholder=\"Search symbols...\" autocomplete=\"off\" />\n<ul id=\"search-results\"></ul>\n<ul>\n");
    for m in modules {
        let _ = writeln!(
            out,
            "  <li><a href=\"{}.html\">{}</a></li>",
            html_escape(&m.slug),
            html_escape(&m.module_path)
        );
    }
    out.push_str("</ul></nav>\n");
    out
}

fn html_shell(title: &str, sidebar: &str, body: &str, search_json: &str) -> String {
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{title}</title>\n<style>{CSS}</style></head>\n<body>\n{sidebar}<main>\n{body}</main>\n<script>const INDEX = {search_json};\nconst input = document.getElementById('search');\nconst list = document.getElementById('search-results');\ninput.addEventListener('input', () => {{\n  const q = input.value.trim().toLowerCase();\n  list.innerHTML = '';\n  if (!q) return;\n  for (const item of INDEX.filter(x => x.name.toLowerCase().includes(q)).slice(0, 20)) {{\n    const li = document.createElement('li');\n    const a = document.createElement('a');\n    a.href = item.href; a.textContent = item.kind + ' ' + item.name;\n    li.appendChild(a); list.appendChild(li);\n  }}\n}});\n</script></body></html>\n",
        title = html_escape(title),
        CSS = DOC_CSS,
    )
}

const DOC_CSS: &str = "\
:root { color-scheme: light dark; --bg: #0f1117; --fg: #e6e8ee; --card: #171a22; --border: #2a2f3d; --accent: #7aa2f7; --muted: #8b93a7; }
@media (prefers-color-scheme: light) { :root { --bg: #ffffff; --fg: #1b1f29; --card: #f6f8fa; --border: #d8dee9; --accent: #2563eb; --muted: #5c6578; } }
body { margin: 0; font: 15px/1.6 system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); display: flex; min-height: 100vh; }
.sidebar { width: 250px; padding: 18px; border-right: 1px solid var(--border); background: var(--card); flex-shrink: 0; }
.sidebar .brand { font-weight: 700; font-size: 18px; color: var(--fg); text-decoration: none; display: block; margin-bottom: 12px; }
.sidebar input { width: 100%; box-sizing: border-box; padding: 6px 8px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); color: var(--fg); margin-bottom: 10px; }
.sidebar ul { list-style: none; padding: 0; margin: 0; }
.sidebar li { margin: 4px 0; }
.sidebar a { color: var(--accent); text-decoration: none; }
main { flex: 1; max-width: 880px; padding: 28px 36px; }
.item { border-top: 1px solid var(--border); padding-top: 18px; margin-top: 24px; }
.kind { font-size: 13px; color: var(--muted); font-weight: 600; text-transform: uppercase; }
.badge { font-size: 12px; padding: 2px 7px; border-radius: 99px; background: var(--card); border: 1px solid var(--border); color: var(--accent); vertical-align: middle; }
pre { background: var(--card); border: 1px solid var(--border); border-radius: 6px; padding: 12px; overflow-x: auto; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92em; }
table { width: 100%; border-collapse: collapse; margin: 10px 0; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--border); }
.callout { border-left: 4px solid var(--accent); background: var(--card); padding: 10px 14px; border-radius: 4px; margin: 12px 0; }
.callout-safety, .callout-panics, .callout-warning { border-left-color: #f59e0b; }
.callout-errors, .callout-caution { border-left-color: #ef4444; }
.callout-returns, .callout-tip { border-left-color: #10b981; }
";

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
            let _ = writeln!(
                out,
                "<pre><code class=\"lang-{}\">{}</code></pre>",
                html_escape(lang),
                html_escape(&code)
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
                let _ = writeln!(
                    out,
                    "<div class=\"callout callout-{kind}\"><strong>{title}</strong><p>{}</p></div>",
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

fn inline_md_to_html(text: &str, links: &[(String, String)]) -> String {
    let mut out = String::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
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

fn decl_signature(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    let full = node_text(tokens, tree, node);
    // Trim body (`{ ... }` or `= expr`) from function signatures for clean doc headings.
    if tree.kind(node) == K::Const && tree.kind(tree.child(node, 3)) == K::Fn {
        let fn_node = tree.child(node, 3);
        let body = tree.child(fn_node, 4);
        if tree.kind(body) != K::None {
            let b_cn = tree.cst.node(body);
            let n_cn = tree.cst.node(node);
            if !b_cn.children.is_empty() && b_cn.token.is_valid() && n_cn.token.is_valid() {
                let s = tokens.get_token_offset(n_cn.token.start_index()) as usize;
                let e = tokens.get_token_offset(b_cn.token.start_index()) as usize;
                if e > s {
                    return tokens.source.as_str()[s..e].trim().to_owned();
                }
            }
        }
    }
    full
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
