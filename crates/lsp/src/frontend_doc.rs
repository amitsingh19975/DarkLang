//! Phase 4 LSP support for Dark (`.dk`) files powered by `dark_lang_frontend::doc`:
//! - Live doc diagnostics (`DetachedDocComment`, `MisplacedInnerDoc`, `DuplicateReturnDoc`,
//!   `InvalidDocAttr`, `BrokenDocLink`)
//! - Hover (signature + compiler-fact badges + `DocBlock` Markdown + `return_doc`, works both on
//!   code identifiers and inside `` [`...`] `` intra-doc links)
//! - Completion (visible declarations with `DocBlock.summary`)
//! - Signature help (active parameter highlight + inline `///` parameter docs + `return_doc`)
//! - Go-to-definition (code identifiers AND `` [`...`] `` intra-doc links)
//! - Rename (updates symbol/parameter occurrences AND matching `` [`...`] `` intra-doc links)

use std::collections::HashMap;
use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::doc::{DocDiagnostic, ResolvedLink};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use lsp_types::{
    CompletionItem, CompletionItemKind, Diagnostic, DiagnosticSeverity, Documentation,
    GotoDefinitionResponse, Hover, HoverContents, Location, MarkupContent, MarkupKind,
    NumberOrString, ParameterInformation, ParameterLabel, Position, SignatureHelp,
    SignatureInformation, TextEdit, Uri, WorkspaceEdit,
};

use crate::document::LineIndex;

pub fn is_dk_uri(uri: &Uri) -> bool {
    uri.as_str().ends_with(".dk")
}

/// Analyzed `.dk` document snapshot holding the parsed/declared [`Frontend`] session and LSP index.
pub struct DkAnalysis {
    pub uri: Uri,
    pub text: String,
    pub line_index: LineIndex,
    pub frontend: Frontend,
    pub file: FileId,
    pub diagnostics: Vec<Diagnostic>,
}

impl DkAnalysis {
    pub fn analyze(uri: Uri, text: &str) -> Self {
        let line_index = LineIndex::new(text);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture;
        let mut frontend = Frontend::new(consumer);
        let pkg = frontend.add_package("app");
        let name = uri
            .as_str()
            .rsplit('/')
            .next()
            .unwrap_or("file.dk");
        let file = frontend.add_file(pkg, name, text.to_owned());
        let key = frontend.key(UnitId::File(file), FileStage::Imported);
        let _ = frontend.run(&[key]);

        let mut doc_diags = frontend.session.check_file_docs(file);
        doc_diags.extend(frontend.session.check_file_doc_links(file));

        let diagnostics = doc_diags
            .into_iter()
            .map(|d| to_lsp_diagnostic(&line_index, text, d))
            .collect();

        Self {
            uri,
            text: text.to_owned(),
            line_index,
            frontend,
            file,
            diagnostics,
        }
    }

    /// Hover at `pos`: checks intra-doc links first, then code identifiers/declarations.
    pub fn hover(&self, pos: Position) -> Option<Hover> {
        let offset = self.line_index.offset(&self.text, pos);

        // 1. Cursor inside a `[`target`]` intra-doc link?
        if let Some((owner, link)) = self.link_at_offset(offset) {
            let resolved = self
                .frontend
                .session
                .resolve_doc_link(self.file, owner, &link.raw_target);
            let md = self.render_resolved_hover(&resolved)?;
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: md,
                }),
                range: Some(self.line_index.range(&self.text, link.span)),
            });
        }

        // 2. Cursor on an identifier in code?
        let (word, span) = word_at_offset(&self.text, offset)?;
        if let Some(md) = builtin_dk_keyword_hover(&word) {
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: md.to_owned(),
                }),
                range: Some(self.line_index.range(&self.text, span)),
            });
        }
        let owner = self.enclosing_entity_at_offset(offset);
        let resolved = self
            .frontend
            .session
            .resolve_doc_link(self.file, owner, &word);
        let md = self.render_resolved_hover(&resolved)?;
        Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: md,
            }),
            range: Some(self.line_index.range(&self.text, span)),
        })
    }

    /// Completion items for all visible declarations in this `.dk` file, with `DocBlock.summary`.
    pub fn completion(&self, _pos: Position) -> Vec<CompletionItem> {
        let mut items = Vec::new();
        let session = &self.frontend.session;
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file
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
            let Some(name_id) = e.name else { continue };
            let name = session.stores.identifiers().get(name_id).to_owned();
            let kind = match e.kind {
                EntityKind::Function(_) => CompletionItemKind::FUNCTION,
                EntityKind::Struct | EntityKind::Union => CompletionItemKind::STRUCT,
                EntityKind::Enum => CompletionItemKind::ENUM,
                EntityKind::Trait => CompletionItemKind::INTERFACE,
                EntityKind::Constant => CompletionItemKind::CONSTANT,
                EntityKind::Variable => CompletionItemKind::VARIABLE,
                _ => CompletionItemKind::TEXT,
            };
            let doc = session.entity_doc(eid);
            let detail = doc.as_ref().and_then(|d| d.summary.clone());
            let documentation = doc.as_ref().map(|d| {
                Documentation::MarkupContent(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: d.raw_markdown.clone(),
                })
            });
            items.push(CompletionItem {
                label: name,
                kind: Some(kind),
                detail,
                documentation,
                ..Default::default()
            });
        }
        // Built-in rewrite / optimization language constructs (`rewrite`, `@fact`, `@cost`, built-in facts).
        for &(label, kind, detail, doc) in BUILTIN_DK_COMPLETIONS {
            items.push(CompletionItem {
                label: label.to_owned(),
                kind: Some(kind),
                detail: Some(detail.to_owned()),
                documentation: Some(Documentation::MarkupContent(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: doc.to_owned(),
                })),
                ..Default::default()
            });
        }
        items
    }

    /// Signature help at `callee(arg0, |)` showing inline `///` parameter docs and `return_doc`.
    pub fn signature_help(&self, pos: Position) -> Option<SignatureHelp> {
        let offset = self.line_index.offset(&self.text, pos);
        let (callee, active_param) = enclosing_call(&self.text, offset)?;
        let session = &self.frontend.session;
        let resolved = session.resolve_doc_link(self.file, None, &callee);
        let candidates: Vec<EntityId> = match resolved {
            ResolvedLink::Entity(e) => vec![e],
            ResolvedLink::OverloadSet(v) => v,
            _ => return None,
        };

        let mut signatures = Vec::new();
        for eid in candidates {
            let e = *session.entities.get(eid);
            if !matches!(e.kind, EntityKind::Function(_)) {
                continue;
            }
            let tokens = session.sources.lexed(e.file);
            let tree = session.sources.tree(e.file);
            let sig_label = fn_signature_line(tokens, tree, e.node);
            let fdoc = session.fn_doc(eid);

            let mut param_infos = Vec::new();
            if tree.kind(e.node) == K::Const {
                let fn_node = tree.child(e.node, 3);
                if tree.kind(fn_node) == K::Fn {
                    let params_node = tree.child(fn_node, 1);
                    if tree.kind(params_node) == K::Params {
                        let mut pi = 0usize;
                        for p in tree.nodes(params_node) {
                            if matches!(tree.kind(p), K::Param | K::VariadicParam | K::IrParam) {
                                let label = node_text(tokens, tree, p);
                                let pdoc = fdoc
                                    .as_ref()
                                    .and_then(|fd| fd.params.get(pi))
                                    .and_then(|o| o.as_ref())
                                    .map(|d| {
                                        Documentation::MarkupContent(MarkupContent {
                                            kind: MarkupKind::Markdown,
                                            value: d.raw_markdown.clone(),
                                        })
                                    });
                                param_infos.push(ParameterInformation {
                                    label: ParameterLabel::Simple(label),
                                    documentation: pdoc,
                                });
                                pi += 1;
                            }
                        }
                    }
                }
            }

            let mut footer = String::new();
            if let Some(fd) = &fdoc {
                if let Some(item) = &fd.item
                    && let Some(sum) = &item.summary
                {
                    footer.push_str(sum);
                }
                if let Some(ret) = &fd.return_doc {
                    if !footer.is_empty() {
                        footer.push_str("\n\n");
                    }
                    footer.push_str("**Returns:** ");
                    footer.push_str(&ret.raw_markdown);
                }
            }
            let documentation = (!footer.is_empty()).then(|| {
                Documentation::MarkupContent(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: footer,
                })
            });

            signatures.push(SignatureInformation {
                label: sig_label,
                documentation,
                parameters: Some(param_infos),
                active_parameter: Some(active_param as u32),
            });
        }

        if signatures.is_empty() {
            return None;
        }
        Some(SignatureHelp {
            signatures,
            active_signature: Some(0),
            active_parameter: Some(active_param as u32),
        })
    }

    /// Go-to-definition at `pos`: works on `` [`...`] `` intra-doc links AND code identifiers.
    pub fn goto_definition(&self, pos: Position) -> Option<GotoDefinitionResponse> {
        let offset = self.line_index.offset(&self.text, pos);
        let resolved = if let Some((owner, link)) = self.link_at_offset(offset) {
            self.frontend
                .session
                .resolve_doc_link(self.file, owner, &link.raw_target)
        } else {
            let (word, _) = word_at_offset(&self.text, offset)?;
            let owner = self.enclosing_entity_at_offset(offset);
            self.frontend
                .session
                .resolve_doc_link(self.file, owner, &word)
        };

        let target_span = self.definition_span(&resolved)?;
        let range = self.line_index.range(&self.text, target_span);
        Some(GotoDefinitionResponse::Scalar(Location {
            uri: self.uri.clone(),
            range,
        }))
    }

    /// Prepare rename at `pos`: returns the identifier range if cursor is on a renameable symbol
    /// or intra-doc link.
    pub fn prepare_rename(&self, pos: Position) -> Option<lsp_types::PrepareRenameResponse> {
        let offset = self.line_index.offset(&self.text, pos);
        if let Some((owner, link)) = self.link_at_offset(offset) {
            let res = self
                .frontend
                .session
                .resolve_doc_link(self.file, owner, &link.raw_target);
            if res.is_resolved() {
                return Some(lsp_types::PrepareRenameResponse::Range(
                    self.line_index.range(&self.text, link.span),
                ));
            }
            return None;
        }
        let (word, span) = word_at_offset(&self.text, offset)?;
        let owner = self.enclosing_entity_at_offset(offset);
        let res = self
            .frontend
            .session
            .resolve_doc_link(self.file, owner, &word);
        res.is_resolved()
            .then(|| lsp_types::PrepareRenameResponse::Range(self.line_index.range(&self.text, span)))
    }

    /// Rename symbol or function parameter at `pos`, updating code occurrences AND matching
    /// `` [`...`] `` intra-doc links in doc comments.
    pub fn rename(&self, pos: Position, new_name: &str) -> Option<WorkspaceEdit> {
        let offset = self.line_index.offset(&self.text, pos);
        let (target_name, target_resolved) = if let Some((owner, link)) = self.link_at_offset(offset)
        {
            let res = self
                .frontend
                .session
                .resolve_doc_link(self.file, owner, &link.raw_target);
            if !res.is_resolved() {
                return None;
            }
            let short = link
                .raw_target
                .split('.')
                .next_back()
                .unwrap_or(&link.raw_target)
                .split('(')
                .next()
                .unwrap_or(&link.raw_target)
                .to_owned();
            (short, res)
        } else {
            let (word, _) = word_at_offset(&self.text, offset)?;
            let owner = self.enclosing_entity_at_offset(offset);
            let res = self
                .frontend
                .session
                .resolve_doc_link(self.file, owner, &word);
            if !res.is_resolved() {
                return None;
            }
            (word, res)
        };

        let mut spans: Vec<Span> = Vec::new();
        let session = &self.frontend.session;
        let tokens = session.sources.lexed(self.file);

        // 1. Matching identifier tokens in code (scoped to the owning function for parameters).
        let restrict_range: Option<Span> = match target_resolved {
            ResolvedLink::Param { owner, .. } | ResolvedLink::GenericParam { owner, .. } => {
                let node = session.entities.get(owner).node;
                Some(node_span(tokens, session.sources.tree(self.file), node))
            }
            _ => None,
        };
        for i in 0..tokens.size() {
            let tok = dark_lang_common::lexer::token_buffer::TokenIndex::new(i as i32);
            if tokens.get_kind(tok) == dark_lang_frontend::syntax::Tok::Identifier
                && tokens.get_token_text(tok) == target_name
            {
                let s = tokens.get_token_offset(tok) as usize;
                let sp = Span::new(s, s + target_name.len());
                if restrict_range.is_none_or(|r| sp.start() >= r.start() && sp.end() <= r.end()) {
                    spans.push(sp);
                }
            }
        }

        // 2. Matching intra-doc link targets (`[`name`]`, `[`Owner.name`]`, `[`name(...)`]`).
        for (owner, link) in self.all_doc_links() {
            let res = session.resolve_doc_link(self.file, owner, &link.raw_target);
            if res == target_resolved {
                // Find the identifier occurrence inside `link.span`.
                if let Some(sub) = self.text.get(link.span.start()..link.span.end())
                    && let Some(rel) = find_ident_in_target(sub, &target_name)
                {
                    let sp = Span::new(link.span.start() + rel, link.span.start() + rel + target_name.len());
                    if !spans.contains(&sp) {
                        spans.push(sp);
                    }
                }
            }
        }

        if spans.is_empty() {
            return None;
        }
        spans.sort_by_key(|s| s.start());
        let edits: Vec<TextEdit> = spans
            .into_iter()
            .map(|sp| TextEdit {
                range: self.line_index.range(&self.text, sp),
                new_text: new_name.to_owned(),
            })
            .collect();
        let mut changes = HashMap::new();
        changes.insert(self.uri.clone(), edits);
        Some(WorkspaceEdit {
            changes: Some(changes),
            ..Default::default()
        })
    }

    fn all_doc_links(&self) -> Vec<(Option<EntityId>, dark_lang_frontend::doc::DocLink)> {
        let mut out = Vec::new();
        let session = &self.frontend.session;
        if let Some(fdoc) = session.file_doc(self.file) {
            for l in &fdoc.links {
                out.push((None, l.clone()));
            }
        }
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file {
                continue;
            }
            if matches!(e.kind, EntityKind::Function(_)) {
                if let Some(fdoc) = session.fn_doc(eid) {
                    if let Some(item) = &fdoc.item {
                        for l in &item.links {
                            out.push((Some(eid), l.clone()));
                        }
                    }
                    for p in fdoc.params.iter().flatten() {
                        for l in &p.links {
                            out.push((Some(eid), l.clone()));
                        }
                    }
                    if let Some(ret) = &fdoc.return_doc {
                        for l in &ret.links {
                            out.push((Some(eid), l.clone()));
                        }
                    }
                    for rf in fdoc.return_field_docs.iter().flatten() {
                        for l in &rf.links {
                            out.push((Some(eid), l.clone()));
                        }
                    }
                }
            } else if let Some(doc) = session.entity_doc(eid) {
                for l in &doc.links {
                    out.push((Some(eid), l.clone()));
                }
            }
        }
        out
    }

    fn link_at_offset(
        &self,
        offset: usize,
    ) -> Option<(Option<EntityId>, dark_lang_frontend::doc::DocLink)> {
        self.all_doc_links()
            .into_iter()
            .find(|(_, l)| offset >= l.span.start() && offset <= l.span.end())
    }

    fn enclosing_entity_at_offset(&self, offset: usize) -> Option<EntityId> {
        let session = &self.frontend.session;
        let tokens = session.sources.lexed(self.file);
        let tree = session.sources.tree(self.file);
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file {
                continue;
            }
            let sp = node_span(tokens, tree, e.node);
            if offset >= sp.start() && offset <= sp.end() {
                return Some(eid);
            }
        }
        None
    }

    fn definition_span(&self, resolved: &ResolvedLink) -> Option<Span> {
        let session = &self.frontend.session;
        let tokens = session.sources.lexed(self.file);
        let tree = session.sources.tree(self.file);
        match resolved {
            ResolvedLink::Entity(e) => {
                let ent = session.entities.get(*e);
                (ent.file == self.file).then(|| node_span(tokens, tree, ent.node))
            }
            ResolvedLink::OverloadSet(v) => v.first().and_then(|e| {
                let ent = session.entities.get(*e);
                (ent.file == self.file).then(|| node_span(tokens, tree, ent.node))
            }),
            ResolvedLink::Param { owner, index } | ResolvedLink::GenericParam { owner, index } => {
                let ent = session.entities.get(*owner);
                if ent.file != self.file || tree.kind(ent.node) != K::Const {
                    return None;
                }
                let fn_node = tree.child(ent.node, 3);
                if tree.kind(fn_node) != K::Fn {
                    return None;
                }
                let params = tree.child(fn_node, 1);
                let p = tree
                    .nodes(params)
                    .filter(|&c| matches!(tree.kind(c), K::Param | K::VariadicParam | K::IrParam))
                    .nth(*index)?;
                Some(node_span(tokens, tree, p))
            }
            ResolvedLink::Field { owner, index } => {
                let ent = session.entities.get(*owner);
                if ent.file != self.file || tree.kind(ent.node) != K::Const {
                    return None;
                }
                let val = tree.child(ent.node, 3);
                let f = tree
                    .nodes(val)
                    .filter(|&c| matches!(tree.kind(c), K::Field | K::CtField | K::UsingField))
                    .nth(*index)?;
                Some(node_span(tokens, tree, f))
            }
            ResolvedLink::Variant { owner, index } => {
                let ent = session.entities.get(*owner);
                if ent.file != self.file || tree.kind(ent.node) != K::Const {
                    return None;
                }
                let val = tree.child(ent.node, 3);
                let v = tree
                    .nodes(val)
                    .filter(|&c| tree.kind(c) == K::Variant)
                    .nth(*index)?;
                Some(node_span(tokens, tree, v))
            }
            ResolvedLink::Conformance { ext, .. } => {
                let ent = session.entities.get(*ext);
                (ent.file == self.file).then(|| node_span(tokens, tree, ent.node))
            }
            _ => None,
        }
    }

    fn render_resolved_hover(&self, resolved: &ResolvedLink) -> Option<String> {
        let session = &self.frontend.session;
        let tokens = session.sources.lexed(self.file);
        let tree = session.sources.tree(self.file);
        match resolved {
            ResolvedLink::Entity(eid) => Some(self.render_entity_hover(*eid)),
            ResolvedLink::OverloadSet(v) => v.first().map(|&e| self.render_entity_hover(e)),
            ResolvedLink::Param { owner, index } => {
                let fdoc = session.fn_doc(*owner);
                let pdoc = fdoc
                    .as_ref()
                    .and_then(|fd| fd.params.get(*index))
                    .and_then(|o| o.as_ref());
                let ent = session.entities.get(*owner);
                let fn_node = tree.child(ent.node, 3);
                let params = tree.child(fn_node, 1);
                let p = tree
                    .nodes(params)
                    .filter(|&c| matches!(tree.kind(c), K::Param | K::VariadicParam | K::IrParam))
                    .nth(*index)?;
                let mut md = format!("```dark\n{}\n```", node_text(tokens, tree, p));
                if let Some(d) = pdoc {
                    md.push_str("\n\n");
                    md.push_str(&d.raw_markdown);
                }
                Some(md)
            }
            ResolvedLink::Field { owner, index } => {
                let ent = session.entities.get(*owner);
                let val = tree.child(ent.node, 3);
                let f = tree
                    .nodes(val)
                    .filter(|&c| matches!(tree.kind(c), K::Field | K::CtField | K::UsingField))
                    .nth(*index)?;
                let mut md = format!("```dark\n{}\n```", node_text(tokens, tree, f));
                if let Some(d) = session.member_doc(ent.file, f) {
                    md.push_str("\n\n");
                    md.push_str(&d.raw_markdown);
                }
                Some(md)
            }
            ResolvedLink::Variant { owner, index } => {
                let ent = session.entities.get(*owner);
                let val = tree.child(ent.node, 3);
                let v = tree
                    .nodes(val)
                    .filter(|&c| tree.kind(c) == K::Variant)
                    .nth(*index)?;
                let mut md = format!("```dark\n{}\n```", node_text(tokens, tree, v));
                if let Some(d) = session.member_doc(ent.file, v) {
                    md.push_str("\n\n");
                    md.push_str(&d.raw_markdown);
                }
                Some(md)
            }
            _ => None,
        }
    }

    fn render_entity_hover(&self, eid: EntityId) -> String {
        let session = &self.frontend.session;
        let e = *session.entities.get(eid);
        let tokens = session.sources.lexed(e.file);
        let tree = session.sources.tree(e.file);
        let sig = fn_signature_line(tokens, tree, e.node);
        let facts = session.entity_facts(eid);
        let mut md = format!("```dark\n{sig}\n```");
        let badges = facts.badges();
        if !badges.is_empty() {
            md.push_str("\n\n");
            md.push_str(
                &badges
                    .iter()
                    .map(|b| format!("`{b}`"))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
        if let Some(usage) = &facts.syntax_usage {
            md.push_str(&format!("\n\n**Syntax:** `{usage}`"));
        }
        if !facts.explicit_droppers.is_empty() && matches!(e.kind, EntityKind::Struct | EntityKind::Enum) {
            let items: Vec<String> = facts
                .explicit_droppers
                .iter()
                .map(|(call, msg)| match msg {
                    Some(m) => format!("- `{call}` — {m}"),
                    None => format!("- `{call}`"),
                })
                .collect();
            md.push_str(&format!("\n\n**Explicit drop:**\n{}", items.join("\n")));
        }
        if matches!(e.kind, EntityKind::Function(_)) {
            if let Some(fdoc) = session.fn_doc(eid) {
                if let Some(item) = &fdoc.item {
                    md.push_str("\n\n");
                    md.push_str(&item.raw_markdown);
                }
                if let Some(ret) = &fdoc.return_doc {
                    md.push_str("\n\n**Returns:** ");
                    md.push_str(&ret.raw_markdown);
                }
            }
        } else if let Some(doc) = session.entity_doc(eid) {
            md.push_str("\n\n");
            md.push_str(&doc.raw_markdown);
        }
        md
    }
}

fn to_lsp_diagnostic(line_index: &LineIndex, text: &str, diag: DocDiagnostic) -> Diagnostic {
    match diag {
        DocDiagnostic::DetachedDocComment { span } => Diagnostic {
            range: line_index.range(text, span),
            severity: Some(DiagnosticSeverity::WARNING),
            code: Some(NumberOrString::String("E316".to_owned())),
            source: Some("dark-doc".to_owned()),
            message: "detached `///` doc comment does not attach to any declaration".to_owned(),
            ..Default::default()
        },
        DocDiagnostic::MisplacedInnerDoc { span } => Diagnostic {
            range: line_index.range(text, span),
            severity: Some(DiagnosticSeverity::WARNING),
            code: Some(NumberOrString::String("E317".to_owned())),
            source: Some("dark-doc".to_owned()),
            message: "inner `//!` doc comment must appear at the top of the file".to_owned(),
            ..Default::default()
        },
        DocDiagnostic::DuplicateReturnDoc { inline, .. } => Diagnostic {
            range: line_index.range(text, inline),
            severity: Some(DiagnosticSeverity::WARNING),
            code: Some(NumberOrString::String("E318".to_owned())),
            source: Some("dark-doc".to_owned()),
            message: "return value is documented both inline before `->` and in `> [!RETURNS]`"
                .to_owned(),
            ..Default::default()
        },
        DocDiagnostic::InvalidDocAttr { span, what } => Diagnostic {
            range: line_index.range(text, span),
            severity: Some(DiagnosticSeverity::ERROR),
            code: Some(NumberOrString::String("E319".to_owned())),
            source: Some("dark-doc".to_owned()),
            message: format!("@doc {what}"),
            ..Default::default()
        },
        DocDiagnostic::BrokenDocLink {
            target,
            span,
            suggestion,
        } => {
            let mut msg = format!("unresolved intra-doc link `{target}`");
            if let Some(s) = suggestion {
                msg.push_str(&format!(" (did you mean `{s}`?)"));
            }
            Diagnostic {
                range: line_index.range(text, span),
                severity: Some(DiagnosticSeverity::WARNING),
                code: Some(NumberOrString::String("E320".to_owned())),
                source: Some("dark-doc".to_owned()),
                message: msg,
                ..Default::default()
            }
        }
        DocDiagnostic::MissingSafetyDoc { name, span } => Diagnostic {
            range: line_index.range(text, span),
            severity: Some(DiagnosticSeverity::WARNING),
            code: Some(NumberOrString::String("E321".to_owned())),
            source: Some("dark-doc".to_owned()),
            message: format!("public `@unsafe` item `{name}` is missing a `> [!SAFETY]` callout"),
            ..Default::default()
        },
    }
}

fn word_at_offset(text: &str, offset: usize) -> Option<(String, Span)> {
    let bytes = text.as_bytes();
    let mut pos = offset.min(bytes.len());
    if pos == bytes.len() && pos > 0 {
        pos -= 1;
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    if !is_id(bytes[pos]) && pos > 0 && is_id(bytes[pos - 1]) {
        pos -= 1;
    }
    if !is_id(bytes[pos]) {
        return None;
    }
    let mut start = pos;
    while start > 0 && is_id(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_id(bytes[end]) {
        end += 1;
    }
    Some((text[start..end].to_owned(), Span::new(start, end)))
}

/// Finds the enclosing call `(callee_name, active_param_index)` for a cursor at `offset`.
fn enclosing_call(text: &str, offset: usize) -> Option<(String, usize)> {
    let bytes = text.as_bytes();
    let mut i = offset.min(bytes.len());
    let mut depth = 0i32;
    let mut commas = 0usize;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b')' => depth += 1,
            b'(' => {
                if depth == 0 {
                    // Read identifier immediately before `(`.
                    let mut end = i;
                    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
                        end -= 1;
                    }
                    let mut start = end;
                    while start > 0
                        && (bytes[start - 1].is_ascii_alphanumeric()
                            || bytes[start - 1] == b'_'
                            || bytes[start - 1] == b'.')
                    {
                        start -= 1;
                    }
                    let callee = text[start..end].trim();
                    if !callee.is_empty() {
                        return Some((callee.to_owned(), commas));
                    }
                    return None;
                }
                depth -= 1;
            }
            b',' if depth == 0 => commas += 1,
            _ => {}
        }
    }
    None
}

fn find_ident_in_target(target: &str, ident: &str) -> Option<usize> {
    let bytes = target.as_bytes();
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut search = 0usize;
    while let Some(pos) = target[search..].find(ident) {
        let abs = search + pos;
        let left_ok = abs == 0 || !is_id(bytes[abs - 1]);
        let right_ok = abs + ident.len() == bytes.len() || !is_id(bytes[abs + ident.len()]);
        if left_ok && right_ok {
            return Some(abs);
        }
        search = abs + 1;
    }
    None
}

fn node_span(tokens: &Tokens, tree: &Tree, node: NodeId) -> Span {
    let cn = tree.cst.node(node);
    if cn.children.is_empty() || !cn.token.is_valid() {
        return Span::new(0, 0);
    }
    let s = tokens.get_token_offset(cn.token.start_index()) as usize;
    let last = cn.token.end_index();
    let e = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
    Span::new(s, e)
}

fn node_text(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    let sp = node_span(tokens, tree, node);
    tokens
        .source
        .as_str()
        .get(sp.start()..sp.end())
        .unwrap_or("")
        .trim()
        .to_owned()
}

fn fn_signature_line(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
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
    node_text(tokens, tree, node)
}

const BUILTIN_DK_COMPLETIONS: &[(&str, CompletionItemKind, &str, &str)] = &[
    (
        "rewrite",
        CompletionItemKind::KEYWORD,
        "Algebraic rewrite block (`hl-egraph`)",
        "Declares directed (`=>`), bidirectional (`<=>`), `@fact` propagation, or multi-pattern join rewrite rules optimized by Stage 1 `hl-egraph` with DAG-aware `@cost` extraction.",
    ),
    (
        "@pure",
        CompletionItemKind::KEYWORD,
        "Mark function or operator as pure (`pure` in IR)",
        "Promises the function or operator (`fn`, `fn.op.*`, `@extern`) has no observable external side effects. Verified on bodies by `verify-purity` and implies `@noexit`.",
    ),
    (
        "@inline",
        CompletionItemKind::PROPERTY,
        "Function inlining hint (`inlinehint`)",
        "Hints the DIL/MLIR/LLVM inliner to prefer inlining this function (`@inline` / `@inline(hint)` → `inlinehint`). Use `@inline(always)` to force inlining (`alwaysinline`) or `@inline(never)` to forbid it (`noinline`).",
    ),
    (
        "@inline(always)",
        CompletionItemKind::PROPERTY,
        "Force function inlining (`alwaysinline`)",
        "Forces inlining of this function in DIL, MLIR tiering, and LLVM regardless of cost heuristics (`alwaysinline`).",
    ),
    (
        "@inline(never)",
        CompletionItemKind::PROPERTY,
        "Forbid function inlining (`noinline`)",
        "Prevents this function from being inlined in DIL, MLIR tiering, and LLVM (`noinline`).",
    ),
    (
        "@fact",
        CompletionItemKind::PROPERTY,
        "E-class lattice fact attribute",
        "Marks a compile-time predicate function as a lattice fact (`@fact` or `@fact(join = .or | .and | .agree | .intersect)`) propagated across e-classes by `hl-egraph`.",
    ),
    (
        "@cost",
        CompletionItemKind::PROPERTY,
        "Lexicographic cost model attribute",
        "Annotates a function's `(alloc, work, cycles)` cost (`@cost(alloc = 0, work = .logN, cycles = 18)`) used by Stage 1 `hl-egraph` DAG extraction.",
    ),
    (
        "Unique",
        CompletionItemKind::FUNCTION,
        "Built-in linearity fact (unique ownership)",
        "Built-in `rewrite` guard fact: true when the matched value has a single linear use in the extracted DAG and zero external uses (enables safe in-place buffer donation).",
    ),
    (
        "Pure",
        CompletionItemKind::FUNCTION,
        "Built-in purity fact",
        "Built-in `rewrite` guard fact: true when the matched expression has no observable side effects.",
    ),
    (
        "Const",
        CompletionItemKind::FUNCTION,
        "Built-in compile-time constant fact",
        "Built-in `rewrite` guard fact: true when the matched e-class contains a compile-time integer or boolean constant.",
    ),
    (
        "Range",
        CompletionItemKind::FUNCTION,
        "Built-in value range fact (`Range(x).lo` / `Range(x).hi`)",
        "Built-in `rewrite` guard fact exposing inclusive `[lo, hi]` integer bounds inferred from `T within lo..=hi` types, constants, and return ranges.",
    ),
];

fn builtin_dk_keyword_hover(word: &str) -> Option<&'static str> {
    match word {
        "rewrite" => Some(
            "```dark\nrewrite(params) [where ...] {\n    lhs => rhs [if guard]\n    lhs <=> rhs\n    a := f(x), b := g(x) => { p := fg(x); a => p.0; b => p.1 }\n}\n```\n\nDeclares high-level algebraic rewrites, `@fact` propagation rules, and multi-pattern joins lowered to DIL `rewrite.rule` / `rewrite.fact` for the Stage 1 `hl-egraph` pass.",
        ),
        "pure" => Some(
            "```dark\n@pure f :: fn(x: i64) -> i64 = x * 2\n@pure + :: fn.op(a: Vec2, b: Vec2) -> Vec2 = ...\n@pure @extern(libm, cc = .c) sqrt :: fn(x: f64) -> f64\n```\n\nMarks a function, operator, or `@extern` declaration as pure (`pure` in DIL). Verified on bodies (forbids mutating external state, trapping, or calling impure functions), enables CSE/LICM/comptime caching, and implies `@noexit`.",
        ),
        "inline" => Some(
            "```dark\n@inline         f :: fn(...) -> R   // inline hint (inlinehint)\n@inline(always) g :: fn(...) -> R   // force inlining (alwaysinline)\n@inline(never)  h :: fn(...) -> R   // forbid inlining (noinline)\n```\n\nControls DIL `inline`, MLIR tiering, and LLVM inlining (`inlinehint`, `alwaysinline`, `noinline`).",
        ),
        "fact" => Some(
            "```dark\n@fact Sorted :: fn(xs: i64) -> bool\n@fact(join = .intersect) Bound :: fn(x: i64) -> bool\n```\n\nDeclares an e-class lattice fact (`join = .or | .and | .agree | .intersect`) propagated during `hl-egraph` saturation.",
        ),
        "cost" => Some(
            "```dark\n@cost(alloc = 0, work = .logN, cycles = 18)\n```\n\nSets a function's lexicographic `(alloc, work, cycles)` cost for Stage 1 `hl-egraph` DAG extraction (`work`: `.const`, `.logN`, `.linear`, `.nLogN`, `.quad`).",
        ),
        "Unique" => Some(
            "`Unique(x)` — built-in `rewrite` linearity guard. Holds only when `x` is consumed once in the extracted DAG and has zero external uses (enabling safe buffer donation such as `mapInPlace`).",
        ),
        "Pure" => Some(
            "`Pure(x)` — built-in `rewrite` guard. Holds when `x` is pure (free of observable side effects).",
        ),
        "Const" => Some(
            "`Const(x)` — built-in `rewrite` guard. Holds when `x` evaluates to a compile-time constant.",
        ),
        "Range" => Some(
            "`Range(x).lo` / `Range(x).hi` — built-in `rewrite` interval fact exposing inclusive integer bounds seeded from `T within lo..=hi` types, constants, and function parameter/return range attributes.",
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    fn analyze(src: &str) -> DkAnalysis {
        let uri = Uri::from_str("file:///test.dk").unwrap();
        DkAnalysis::analyze(uri, src)
    }

    #[test]
    fn hover_signature_help_goto_rename_and_diagnostics_work_for_dk() {
        let src = "\
/// Copies bytes from [`src`] to [`dst`].
@pure
copy :: fn(
    /// Destination buffer.
    dst: i64,
    /// Source buffer.
    src: i64,
)
/// Number of bytes copied.
-> i64 = dst + src

main :: fn() -> i64 {
    return copy(1, 2)
}
";
        let a = analyze(src);
        assert!(a.diagnostics.is_empty(), "{:?}", a.diagnostics);

        // 1. Hover on `copy` call shows signature, `pure` badge, doc, and return doc.
        let call_off = src.find("copy(1, 2)").unwrap();
        let hover = a.hover(a.line_index.position(src, call_off)).expect("hover");
        let HoverContents::Markup(m) = hover.contents else {
            panic!("expected markdown hover");
        };
        assert!(m.value.contains("pure"), "{}", m.value);
        assert!(m.value.contains("Copies bytes"), "{}", m.value);
        assert!(m.value.contains("Number of bytes copied."), "{}", m.value);

        // 2. Signature help on 2nd arg shows `Source buffer.` and return footer.
        let arg2_off = src.find("2)").unwrap();
        let sig = a
            .signature_help(a.line_index.position(src, arg2_off))
            .expect("signature help");
        assert_eq!(sig.active_parameter, Some(1));
        let params = sig.signatures[0].parameters.as_ref().unwrap();
        assert_eq!(params.len(), 2);
        let Some(Documentation::MarkupContent(p2)) = &params[1].documentation else {
            panic!("expected param 2 doc");
        };
        assert_eq!(p2.value, "Source buffer.");

        // 3. Go-to-definition inside `[`dst`]` jumps to the `dst` parameter!
        let link_off = src.find("`dst`").unwrap() + 2;
        let def = a
            .goto_definition(a.line_index.position(src, link_off))
            .expect("goto def on param link");
        let GotoDefinitionResponse::Scalar(loc) = def else {
            panic!("expected scalar location");
        };
        assert_eq!(loc.range.start.line, 4);

        // 4. Rename `dst` updates parameter, body use, AND `[`dst`]` in the doc comment!
        let param_off = src.find("dst: i64").unwrap();
        let edit = a
            .rename(a.line_index.position(src, param_off), "target")
            .expect("rename");
        let edits = edit.changes.unwrap().remove(&a.uri).unwrap();
        assert_eq!(edits.len(), 3, "expected doc link + param + body use: {edits:?}");

        // 5. Completion includes `copy` with its summary.
        let comp = a.completion(Position::new(10, 0));
        let copy_item = comp.iter().find(|c| c.label == "copy").expect("copy completion");
        assert_eq!(
            copy_item.detail.as_deref(),
            Some("Copies bytes from [`src`] to [`dst`].")
        );
    }

    #[test]
    fn hover_surfaces_auto_drop_and_explicit_drop_consumers() {
        let src = "\
Tx :: struct { id: i64 }

extend Tx {
    @drop(.explicit, \"commit pending changes\")
    commit :: fn(move self) {}

    @drop(.explicit, \"discard pending changes\")
    rollback :: fn(move self) {}
}

File :: struct { fd: i64 }

extend File {
    @drop
    close :: fn(move self) {}
}

useTypes :: fn(t: in Tx, f: in File) {}
";
        let a = analyze(src);
        assert!(a.diagnostics.is_empty(), "{:?}", a.diagnostics);

        let tx_off = src.find("in Tx").unwrap() + 3;
        let tx_hover = a.hover(a.line_index.position(src, tx_off)).expect("hover on Tx");
        let HoverContents::Markup(tx_md) = tx_hover.contents else {
            panic!("expected markdown hover on Tx");
        };
        assert!(
            tx_md.value.contains("`@drop(.explicit)`")
                && tx_md.value.contains("**Explicit drop:**")
                && tx_md.value.contains("`.commit()` — commit pending changes")
                && tx_md.value.contains("`.rollback()` — discard pending changes"),
            "unexpected Tx hover:\n{}",
            tx_md.value
        );

        let file_off = src.find("in File").unwrap() + 3;
        let file_hover = a.hover(a.line_index.position(src, file_off)).expect("hover on File");
        let HoverContents::Markup(file_md) = file_hover.contents else {
            panic!("expected markdown hover on File");
        };
        assert!(
            file_md.value.contains("`@drop`") && !file_md.value.contains("@drop(.explicit)"),
            "unexpected File hover:\n{}",
            file_md.value
        );
    }
}
