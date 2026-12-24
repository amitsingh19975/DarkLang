//! Full LSP analysis for Dark (`.dk`) frontend files backed by `dark_lang_frontend`:
//! - Full compiler pipeline (`std` + sibling modules, `FileStage::Imported`, type decl checks,
//!   `EntityStage::Header` & `EntityStage::Body`) with filtered live diagnostics & quick fixes
//! - Live doc diagnostics (`DetachedDocComment`, `MisplacedInnerDoc`, `DuplicateReturnDoc`,
//!   `InvalidDocAttr`, `BrokenDocLink`, `MissingSafetyDoc`)
//! - Type-aware hover, go-to-definition (same-file & cross-file), go-to-type-definition,
//!   references, document highlights, document symbols, workspace symbols, semantic tokens,
//!   context-aware & dot-member completion, signature help (free & method calls), folding ranges,
//!   inlay hints, code actions, formatting, and scoped rename.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::basic::Level;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::doc::{DocDiagnostic, ResolvedLink};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use dark_lang_frontend::types::display as ty_display;
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::types::ty::Type;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;
use lsp_types::{
    CompletionItem, Diagnostic, DiagnosticSeverity, Documentation, GotoDefinitionResponse, Hover, HoverContents,
    Location, MarkupContent, MarkupKind, NumberOrString, ParameterInformation, ParameterLabel,
    Position, SignatureHelp, SignatureInformation, TextEdit, Uri, WorkspaceEdit,
};

use crate::diagnostics::{
    LspDiagnosticConsumer, QuickFix, convert_diagnostics_with_source,
};
use crate::document::LineIndex;
use crate::workspace::{path_to_uri, uri_to_path};

pub fn is_dk_uri(uri: &Uri) -> bool {
    uri.as_str().ends_with(".dk")
}

/// Analyzed `.dk` document snapshot holding the type-checked [`Frontend`] session, cross-file URI
/// map, diagnostics, and quick fixes.
pub struct DkAnalysis {
    pub uri: Uri,
    pub text: String,
    pub line_index: LineIndex,
    pub frontend: Frontend,
    pub file: FileId,
    pub file_uris: FastMap<FileId, Uri>,
    pub diagnostics: Vec<Diagnostic>,
    pub quick_fixes: Vec<QuickFix>,
    /// Built without the foreign imports (they are still loading): answers nothing it could get wrong.
    pub provisional: bool,
    /// Analysis of a copy of the text with a placeholder name after each dangling `expr.` (the
    /// half-typed member access that otherwise breaks parsing); powers member completion.
    pub patched: Option<Box<DkAnalysis>>,
}

impl DkAnalysis {
    /// Analyzes a single `.dk` buffer with automatic `stdlib` discovery and sibling-file loading.
    pub fn analyze(uri: Uri, text: &str) -> Self {
        Self::analyze_with_options(uri, text, None, &FastMap::default())
    }

    /// Analyzes a `.dk` buffer with an optional explicit `lib_dir` and live open-buffer overrides.
    pub fn analyze_with_options(
        uri: Uri,
        text: &str,
        lib_dir: Option<&Path>,
        open_buffers: &FastMap<Uri, String>,
    ) -> Self {
        // A bug in the front end on some half-typed program must not take the editor's server down: the buffer is
        // then analysed as empty (no diagnostics, no answers) until the next edit changes the program.
        let run = |text: &str| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::analyze_impl(uri.clone(), text, lib_dir, open_buffers, true)
            }))
        };
        match run(text) {
            Ok(a) => a,
            Err(payload) => {
                eprintln!("dark-lsp: the front end panicked analysing {}: {}", uri.as_str(), panic_message(&payload));
                run("").unwrap_or_else(|p| std::panic::resume_unwind(p))
            }
        }
    }

    fn analyze_impl(
        uri: Uri,
        text: &str,
        lib_dir: Option<&Path>,
        open_buffers: &FastMap<Uri, String>,
        allow_patch: bool,
    ) -> Self {
        let line_index = LineIndex::new(text);
        let consumer = Arc::new(LspDiagnosticConsumer::new());
        let dyn_consumer: Arc<dyn Consumer> = consumer.clone();
        let mut frontend = Frontend::new(dyn_consumer);
        frontend.set_threads(1);

        let file_path = uri_to_path(&uri);
        let canonical_file = file_path.as_deref().and_then(|p| std::fs::canonicalize(p).ok());
        let resolved_lib_dir = locate_stdlib(lib_dir, file_path.as_deref());

        let mut file_uris: FastMap<FileId, Uri> = FastMap::default();
        let mut self_file: Option<FileId> = None;

        // 1. Mount `std` library when available.
        if let Some(ref root) = resolved_lib_dir {
            let std_dir = root.join("std");
            if std_dir.is_dir() {
                let std_pkg = frontend.add_package("std");
                let canonical_std = std::fs::canonicalize(&std_dir).unwrap_or_else(|_| std_dir.clone());
                let editing_in_std = canonical_file
                    .as_ref()
                    .is_some_and(|cf| cf.starts_with(&canonical_std))
                    || open_buffers.keys().any(|u| {
                        uri_to_path(u)
                            .and_then(|p| std::fs::canonicalize(p).ok())
                            .is_some_and(|cp| cp.starts_with(&canonical_std))
                    });

                if editing_in_std {
                    // Mount `std` manually so live in-memory buffers override disk copies.
                    let mut std_paths = Vec::new();
                    collect_dk_files_recursive(&canonical_std, "", &mut std_paths);
                    for (rel_name, abs_path) in std_paths {
                        let candidate_uri = path_to_uri(&abs_path);
                        let is_self = canonical_file.as_ref().is_some_and(|cf| cf == &abs_path)
                            || candidate_uri.as_ref() == Some(&uri);
                        let content = if is_self {
                            text.to_owned()
                        } else if let Some(u) = &candidate_uri
                            && let Some(buf) = open_buffers.get(u)
                        {
                            buf.clone()
                        } else if let Ok(s) = std::fs::read_to_string(&abs_path) {
                            s
                        } else {
                            continue;
                        };
                        let fid = frontend.add_file(std_pkg, &rel_name, content);
                        if is_self {
                            self_file = Some(fid);
                            file_uris.insert(fid, uri.clone());
                        } else if let Some(u) = candidate_uri {
                            file_uris.insert(fid, u);
                        }
                    }
                    // If the user opened an unsaved file path inside `std` not yet on disk:
                    if self_file.is_none()
                        && let Some(ref fp) = file_path
                        && let Ok(rel) = fp.strip_prefix(&std_dir)
                    {
                        let rel_name = rel.to_string_lossy().replace('\\', "/");
                        let fid = frontend.add_file(std_pkg, &rel_name, text.to_owned());
                        self_file = Some(fid);
                        file_uris.insert(fid, uri.clone());
                    }
                } else if let Ok(std_ids) = frontend.add_dir(std_pkg, &std_dir) {
                    for fid in std_ids {
                        let rel = frontend.session.sources.get(fid).text.id().to_owned();
                        let abs = std_dir.join(&rel);
                        if let Some(u) = path_to_uri(&abs) {
                            file_uris.insert(fid, u);
                        }
                    }
                }
                frontend.set_workspace(Workspace::std(std_pkg));
            }
        }

        // 2. Mount the open file and the project around it in `app`, the way the compiler mounts a package folder:
        //    every `.dk` file under the project root, named by its relative path (`util/strings.dk` is module
        //    `util.strings`), so `use .util.strings` and `use .sibling` resolve without eager parsing.
        let (file, app_pkg) = if let Some(fid) = self_file {
            (fid, None)
        } else {
            let app = frontend.add_package("app");
            let basename = file_path
                .as_deref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .or_else(|| uri.as_str().rsplit('/').next())
                .unwrap_or("file.dk")
                .to_owned();
            let stdlib_skip: Vec<PathBuf> = resolved_lib_dir
                .iter()
                .filter_map(|d| std::fs::canonicalize(d).ok())
                .collect();
            let project = file_path
                .as_deref()
                .and_then(|fp| crate::project::project_files(fp, &stdlib_skip));
            // The open file's name relative to the project root.
            let name = project
                .as_ref()
                .zip(file_path.as_deref().map(crate::project::canonical_path))
                .and_then(|((root, _), cf)| cf.strip_prefix(root).ok().map(Path::to_path_buf))
                .map_or_else(|| basename.clone(), |rel| rel.to_string_lossy().replace('\\', "/"));
            let fid = frontend.add_file(app, &name, text.to_owned());
            file_uris.insert(fid, uri.clone());
            // The project root as the editor spells it (not symlink-resolved), so every file's URI matches the
            // path its buffer would be opened by: the open file's path minus its name relative to the root.
            let display_root = file_path.as_deref().and_then(|fp| {
                let mut p = fp.to_path_buf();
                for _ in Path::new(&name).components() {
                    p = p.parent()?.to_path_buf();
                }
                Some(p)
            });
            if let Some((_, files)) = project {
                for pf in files {
                    if pf.rel == name {
                        continue;
                    }
                    let pf_uri = display_root
                        .as_ref()
                        .map_or_else(|| path_to_uri(&pf.path), |r| path_to_uri(&r.join(&pf.rel)));
                    if pf_uri.as_ref() == Some(&uri) {
                        continue;
                    }
                    let content = pf_uri
                        .as_ref()
                        .and_then(|u| open_buffers.get(u).cloned())
                        .or_else(|| std::fs::read_to_string(&pf.path).ok());
                    if let Some(content) = content {
                        let sfid = frontend.add_file(app, &pf.rel, content);
                        if let Some(u) = pf_uri {
                            file_uris.insert(sfid, u);
                        }
                    }
                }
            }
            (fid, Some(app))
        };

        // 2b. If this file lives inside a project with `build.dk` or `pkg.dk`, mount its resolved
        //     dependencies, `addSyntax` files, preludes, defines, and C include dirs (cached by manifest mtime).
        if let (Some(app), Some(fp), Some(lib_dir)) = (app_pkg, file_path.as_deref(), resolved_lib_dir.as_deref()) {
            let is_manifest = fp
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| matches!(n, "build.dk" | "pkg.dk"));
            if !is_manifest
                && let Ok(Some(snap)) =
                    dark_lang_driver::inspect_workspace_for_file(fp, &lib_dir.to_string_lossy())
            {
                apply_workspace_snapshot(&mut frontend, app, &snap, open_buffers, &mut file_uris);
            }
        }

        // Foreign imports (`use @c("local.h")`) search the open file's folder for headers.
        if let Some(parent) = file_path.as_deref().and_then(Path::parent) {
            dark_lang_clang_import::add_default_search_dir(parent);
        }

        // 3. Compile any registered `addSyntax(...)` files to Grammar first (blocking), then run
        //    Imported -> type decls -> headers -> bodies for this file.
        let t0 = std::time::Instant::now();
        let trace = std::env::var_os("DARK_LSP_TRACE").is_some();
        let syntax_files = frontend.session.workspace.syntax_files.clone();
        for (sf, _) in syntax_files {
            let gkey = frontend.key(UnitId::File(sf), FileStage::Grammar);
            let _ = frontend.run(&[gkey]);
        }
        let import_key = frontend.key(UnitId::File(file), FileStage::Imported);
        let _ = frontend.run(&[import_key]);
        if trace {
            eprintln!("TRACE imported {:?}", t0.elapsed());
        }

        // Only proceed with semantic stages if the file was lexed & parsed successfully.
        if frontend.session.sources.get(file).tree.get().is_some() {
            frontend.check_type_decls(&[file]);
            if trace {
                eprintln!("TRACE type_decls {:?}", t0.elapsed());
            }

            let mut header_keys = Vec::new();
            let mut body_keys = Vec::new();
            // the free functions of what this file sees: `x.f(...)` can name any of them, so completion needs their
            // first parameters
            let visible = dark_lang_frontend::names::scope::visible_modules(&frontend.session.sources, file);
            for raw in 0..frontend.session.entities.len() {
                let eid = EntityId::new(raw as i32);
                let ent = *frontend.session.entities.get(eid);
                if ent.file != file
                    && ent.owner.is_none()
                    && matches!(
                        ent.kind,
                        EntityKind::Function(
                            dark_lang_frontend::units::entity::Flavour::Plain
                                | dark_lang_frontend::units::entity::Flavour::Gpu
                        )
                    )
                    && visible.contains(&ent.file)
                {
                    header_keys.push(frontend.key(UnitId::Entity(eid), EntityStage::Header));
                    continue;
                }
                if ent.kind == EntityKind::Extension && ent.file != file {
                    // Extension headers (their target types) power member completion.
                    header_keys.push(frontend.key(UnitId::Entity(eid), EntityStage::Header));
                    continue;
                }
                if ent.file != file {
                    continue;
                }
                match ent.kind {
                    EntityKind::Function(_) | EntityKind::Extension => {
                        header_keys.push(frontend.key(UnitId::Entity(eid), EntityStage::Header));
                        body_keys.push(frontend.key(UnitId::Entity(eid), EntityStage::Body));
                    }
                    // (grammar written as values: computing it would report names that mean themselves)
                    EntityKind::Constant if is_written_form(&frontend, file, ent.node) => {}
                    EntityKind::Constant
                    | EntityKind::Variable
                    | EntityKind::Struct
                    | EntityKind::Enum
                    | EntityKind::Union
                    | EntityKind::Trait => {
                        header_keys.push(frontend.key(UnitId::Entity(eid), EntityStage::Header));
                    }
                    _ => {}
                }
            }
            // the reflection records, which `.Info` members are completed from before anything has read one
            if let Some(info) = frontend.session.well_known.type_info {
                let reflection = frontend.session.entities.get(info).file;
                for raw in 0..frontend.session.entities.len() {
                    let eid = EntityId::new(raw as i32);
                    let ent = *frontend.session.entities.get(eid);
                    if ent.file == reflection && (eid == info || matches!(ent.kind, EntityKind::Struct | EntityKind::Enum)) {
                        header_keys.push(frontend.key(UnitId::Entity(eid), EntityStage::Header));
                    }
                }
            }
            if !header_keys.is_empty() {
                let _ = frontend.run(&header_keys);
            }
            if trace {
                eprintln!("TRACE headers({}) {:?}", header_keys.len(), t0.elapsed());
            }
            if !body_keys.is_empty() {
                let _ = frontend.run(&body_keys);
            }
            if trace {
                eprintln!("TRACE bodies {:?}", t0.elapsed());
            }
        }

        // 4. Filter compiler diagnostics strictly to `file` so unrelated stdlib/sibling issues
        //    never pollute the active editor buffer.
        let self_source_id = frontend.session.sources.get(file).text.id().to_owned();
        let mut all_diags = consumer.take_all();
        // a use of the context where there is none shows up only when the code is lowered: look once the rest is clean
        let clean = !all_diags.iter().any(|d| {
            d.primary_label().is_some_and(|l| l.level() == Level::Error && l.source().is_none_or(|src| src == self_source_id))
        });
        if clean {
            let _ = dark_lang_frontend::lower::check_context_use(&mut frontend, file);
            all_diags.extend(consumer.take_all());
        }
        let raw_diags: Vec<_> = all_diags
            .into_iter()
            .filter(|d| {
                d.primary_label()
                    .and_then(|l| l.source())
                    .is_none_or(|src| src == self_source_id)
            })
            .collect();

        let (mut diagnostics, quick_fixes) =
            convert_diagnostics_with_source(&uri, &line_index, text, raw_diags, "dark");

        // 5. Merge live documentation diagnostics (`dark-doc`).
        let mut doc_diags = frontend.session.check_file_docs(file);
        doc_diags.extend(frontend.session.check_file_doc_links(file));
        for d in doc_diags {
            diagnostics.push(to_lsp_diagnostic(&line_index, text, d));
        }

        let patched = if allow_patch {
            patch_dangling_dots(text).map(|p| {
                Box::new(Self::analyze_impl(uri.clone(), &p, lib_dir, open_buffers, false))
            })
        } else {
            None
        };

        let mut analysis = Self {
            uri,
            text: text.to_owned(),
            line_index,
            frontend,
            file,
            file_uris,
            diagnostics,
            quick_fixes,
            provisional: false,
            patched,
        };
        let unused = analysis.unused_variable_diagnostics();
        analysis.diagnostics.extend(unused);
        analysis
    }

    /// Hover at `pos`: intra-doc links, keywords/attributes, type-checked locals/params/calls/fields,
    /// declarations, and expression types.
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

        // 1b. Foreign-language import (`@c("vec2.h", strip = ...)`): language, headers, option keys.
        if let Some(h) = self.interop_hover(offset) {
            return Some(h);
        }

        // 2. Built-in Dark `@attribute`, `#directive`, and keyword / rewrite fact hover.
        let word_hit = word_at_offset(&self.text, offset).or_else(|| {
            matches!(self.text.as_bytes().get(offset), Some(b'@' | b'#'))
                .then(|| word_at_offset(&self.text, offset + 1))
                .flatten()
        });
        if let Some((word, span)) = word_hit {
            let prev = span
                .start()
                .checked_sub(1)
                .and_then(|i| self.text.as_bytes().get(i).copied());
            let (md, range_span) = match prev {
                Some(b'@') => (
                    builtin_dk_attr_hover(&word),
                    Span::new(span.start().saturating_sub(1), span.end()),
                ),
                Some(b'#') => (
                    builtin_dk_hash_hover(&word),
                    Span::new(span.start().saturating_sub(1), span.end()),
                ),
                _ => (builtin_dk_keyword_hover(&word), span),
            };
            if let Some(md) = md {
                return Some(Hover {
                    contents: HoverContents::Markup(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value: md.to_owned(),
                    }),
                    range: Some(self.line_index.range(&self.text, range_span)),
                });
            }
            if word == "Self"
                && let Some(tr) = self.enclosing_trait_entity(offset)
                && let Some(name) = self.frontend.session.entities.get(tr).name
            {
                let tname = self.frontend.session.stores.identifiers().get(name);
                return Some(Hover {
                    contents: HoverContents::Markup(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value: format!("```dark\nSelf\n```\nImplementing type of trait `{tname}`."),
                    }),
                    range: Some(self.line_index.range(&self.text, span)),
                });
            }
        }

        // 2b. A trait's parameter (`Rhs`), in the trait or in an `extend` of it.
        if let Some(h) = self.trait_param_hover(offset) {
            return Some(h);
        }

        // 3. Semantic CST + type-checker hover (locals, params, fields, calls, methods, expressions).
        if let Some(hover) = self.semantic_hover(offset) {
            return Some(hover);
        }

        // 3b. Literals (their type) and operators (the function they resolved to).
        if let Some(h) = self.literal_operator_hover(offset) {
            return Some(h);
        }

        // 4. Fallback to doc-link resolution on identifier at cursor (covers declarations, type headers).
        let (word, span) = word_at_offset(&self.text, offset)?;
        let owner = self.enclosing_entity_at_offset(offset);
        // 4a. Dotted path ending at the cursor (`cio.IoError`, `use std.core.io`): module-alias members
        // in type position and `use` paths carry no checker resolution.
        if let Some(path) = dotted_path_to_offset(&self.text, span)
            && path != word
        {
            let resolved = self.frontend.session.resolve_doc_link(self.file, owner, &path);
            if let Some(md) = self.render_resolved_hover(&resolved) {
                return Some(Hover {
                    contents: HoverContents::Markup(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value: md,
                    }),
                    range: Some(self.line_index.range(&self.text, span)),
                });
            }
        }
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

    /// Hover on the name of a trait's parameter: inside the trait, how it is declared; inside an `extend` conforming to
    /// the trait, what it stands for there.
    fn trait_param_hover(&self, offset: usize) -> Option<Hover> {
        use dark_lang_frontend::types::header::Header;
        use dark_lang_frontend::comptime::value::CtValue;
        use dark_lang_frontend::types::ty::Type;
        let (word, span) = word_at_offset(&self.text, offset)?;
        let session = &self.frontend.session;
        let name = session.stores.identifiers().find(&word);
        let mut at = self.enclosing_entity_at_offset(offset)?;
        if !matches!(session.entities.get(at).kind, EntityKind::Trait | EntityKind::Extension) {
            at = session.entities.get(at).owner?;
        }
        // the traits in view, with the arguments each is given
        let traits: Vec<(EntityId, Vec<Option<String>>)> = match session.entities.header(at)? {
            Header::Trait(_) => vec![(at, Vec::new())],
            Header::Extension { traits, .. } => traits
                .iter()
                .filter_map(|&written| match session.types.get(written) {
                    Type::Nominal { entity, args } => {
                        let given = args.iter().map(|a| match a {
                            CtValue::Type(t) if *t != session.types.deferred() => Some(dark_lang_frontend::types::display::name(session, *t)),
                            _ => None,
                        });
                        Some((*entity, given.collect()))
                    }
                    _ => None,
                })
                .collect(),
            _ => return None,
        };
        let me = match session.entities.header(at)? {
            Header::Extension { target, .. } => Some(dark_lang_frontend::types::display::name(session, *target)),
            _ => None,
        };
        for (tr, given) in traits {
            let Some(Header::Trait(of)) = session.entities.header(tr) else { continue };
            let Some((index, param)) = of.params.iter().enumerate().find(|(_, p)| p.name == name) else { continue };
            let entity = *session.entities.get(tr);
            let source = session.sources.get(entity.file);
            let (tokens, tree) = (source.lexed.get()?, source.tree.get()?);
            let default = param.default.map(|d| node_text(tokens, tree, d));
            let trait_name = session.stores.identifiers().get(entity.name?);
            let declared = match &default {
                Some(d) => format!("${word}: type = {d}"),
                None => format!("${word}: type"),
            };
            let mut md = format!("```dark\n{declared}\n```\nParameter of trait `{trait_name}`.");
            if let Some(me) = &me {
                // the argument written, else the default, where `Self` is the type extended
                let stands_for = match given.get(index).cloned().flatten() {
                    Some(written) => Some(written),
                    None => default.as_deref().map(|d| if d == "Self" { me.clone() } else { d.to_owned() }),
                };
                if let Some(stands_for) = stands_for {
                    md.push_str(&format!("\n\nHere `{word}` is `{stands_for}`."));
                }
            }
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent { kind: MarkupKind::Markdown, value: md }),
                range: Some(self.line_index.range(&self.text, span)),
            });
        }
        None
    }

    /// Completion items (convenience wrapper with `snippet_support = false`).
    pub fn completion(&self, pos: Position) -> Vec<CompletionItem> {
        self.completion_with_options(pos, false)
    }

    /// Signature help at `callee(arg0, |)` or `obj.method(arg0, |)` showing parameter docs & return doc.
    pub fn signature_help(&self, pos: Position) -> Option<SignatureHelp> {
        let offset = self.line_index.offset(&self.text, pos);
        let (callee_raw, active_param, is_method_syntax) = enclosing_call_info(&self.text, offset)?;
        let session = &self.frontend.session;

        // First try resolving via the checked CST `K::Call` enclosing `offset` (handles methods,
        // overloads, and stdlib imports accurately).
        let mut candidates: Vec<EntityId> = Vec::new();
        let mut skip_self = false;

        if let Some((call_eid, is_method)) = self.call_entity_at_offset(offset) {
            candidates.push(call_eid);
            skip_self = is_method;
        }

        if candidates.is_empty() && is_method_syntax {
            // Try dot-receiver method resolution (e.g. while user is still typing `obj.method(`).
            if let Some((recv_expr, method_name)) = callee_raw.rsplit_once('.') {
                let methods = self.resolve_receiver_methods(recv_expr.trim(), method_name, offset);
                if !methods.is_empty() {
                    candidates = methods;
                    skip_self = true;
                }
            }
        }

        if candidates.is_empty() {
            let resolved = session.resolve_doc_link(self.file, None, &callee_raw);
            match resolved {
                ResolvedLink::Entity(e) => candidates.push(e),
                ResolvedLink::OverloadSet(v) => candidates.extend(v),
                _ => {
                    // Try lookup across file scope, globs, and preludes.
                    let id = session.stores.identifiers().find(&callee_raw);
                    if id.is_valid() {
                        candidates.extend(self.lookup_visible_entities(id));
                    }
                }
            }
        }

        // `x.f(...)` naming a free function: `x` is its first argument
        let receiver_is_value = is_method_syntax
            && callee_raw.rsplit_once('.').is_some_and(|(recv, _)| {
                self.text
                    .get(..offset)
                    .and_then(|t| t.rfind(&callee_raw))
                    .and_then(|at| self.expr_type_ending_at(at + recv.len()))
                    .is_some_and(|t| !matches!(session.types.get(t), Type::Unit))
            });

        let mut signatures = Vec::new();
        for eid in candidates {
            let e = *session.entities.get(eid);
            let universal = receiver_is_value && e.owner.is_none();
            if !matches!(e.kind, EntityKind::Function(_)) {
                continue;
            }
            let Some(tokens) = session.sources.get(e.file).lexed.get() else {
                continue;
            };
            let Some(tree) = session.sources.get(e.file).tree.get() else {
                continue;
            };
            let sig_label = fn_signature_line(tokens, tree, e.node);
            let fdoc = session.fn_doc(eid);

            let mut param_infos = Vec::new();
            let mut has_self_first = false;
            if tree.kind(e.node) == K::Const
                && let Some(fn_node) = tree.nodes(e.node).nth(3)
                && tree.kind(fn_node) == K::Fn
                && let Some(params_node) = tree.nodes(fn_node).nth(1)
                && tree.kind(params_node) == K::Params
            {
                let mut pi = 0usize;
                for p in tree.nodes(params_node) {
                    if matches!(tree.kind(p), K::Param | K::VariadicParam | K::IrParam) {
                        let label = node_text(tokens, tree, p);
                        if pi == 0 && is_self_param_label(&label) {
                            has_self_first = true;
                        }
                        if !(pi == 0 && (skip_self && has_self_first || universal)) {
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
                        }
                        pi += 1;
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

    /// Go-to-definition at `pos`: works on `` [`...`] `` intra-doc links, locals, parameters,
    /// fields, methods, and top-level entities (same-file and cross-file into siblings & `std`).
    pub fn goto_definition(&self, pos: Position) -> Option<GotoDefinitionResponse> {
        let offset = self.line_index.offset(&self.text, pos);

        // 1. Intra-doc link?
        if let Some((owner, link)) = self.link_at_offset(offset) {
            let resolved = self
                .frontend
                .session
                .resolve_doc_link(self.file, owner, &link.raw_target);
            let loc = self.definition_location(&resolved)?;
            return Some(GotoDefinitionResponse::Scalar(loc));
        }

        // 1b. Header string of an interop import.
        if let Some(loc) = self.interop_definition(offset) {
            return Some(GotoDefinitionResponse::Scalar(loc));
        }

        // 2. Semantic CST resolution (locals, params, fields, method calls, cross-file entities).
        if let Some(loc) = self.semantic_goto_definition(offset) {
            return Some(GotoDefinitionResponse::Scalar(loc));
        }

        // 3. Fallback to doc-link resolution on word under cursor.
        let (word, span) = word_at_offset(&self.text, offset)?;
        let owner = self.enclosing_entity_at_offset(offset);
        if let Some(path) = dotted_path_to_offset(&self.text, span)
            && let Some(loc) = self.definition_location(
                &self.frontend.session.resolve_doc_link(self.file, owner, &path),
            )
        {
            return Some(GotoDefinitionResponse::Scalar(loc));
        }
        let resolved = self
            .frontend
            .session
            .resolve_doc_link(self.file, owner, &word);
        let loc = self.definition_location(&resolved)?;
        Some(GotoDefinitionResponse::Scalar(loc))
    }

    /// Prepare rename at `pos`: returns the identifier range if cursor is on a renameable local,
    /// parameter, top-level symbol, or intra-doc link.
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
        if is_dk_keyword(&word) {
            return None;
        }
        if self.rename_key_at(pos).is_some() {
            return Some(lsp_types::PrepareRenameResponse::Range(self.line_index.range(&self.text, span)));
        }
        if self.resolve_local_or_param_at(offset).is_some() {
            return Some(lsp_types::PrepareRenameResponse::Range(
                self.line_index.range(&self.text, span),
            ));
        }
        let owner = self.enclosing_entity_at_offset(offset);
        let res = self
            .frontend
            .session
            .resolve_doc_link(self.file, owner, &word);
        res.is_resolved().then(|| {
            lsp_types::PrepareRenameResponse::Range(self.line_index.range(&self.text, span))
        })
    }

    /// Rename local variable, function parameter, or top-level symbol at `pos`, updating code
    /// occurrences AND matching `` [`...`] `` intra-doc links in doc comments.
    pub fn rename(&self, pos: Position, new_name: &str) -> Option<WorkspaceEdit> {
        let offset = self.line_index.offset(&self.text, pos);

        // Check local variable rename first (strictly scoped via Side resolution).
        if self.link_at_offset(offset).is_none()
            && let Some(Resolution::Local(decl_node)) = self.resolve_local_or_param_at(offset)
            && !self
                .frontend
                .session
                .sources
                .get(self.file)
                .tree
                .get()
                .is_some_and(|t| matches!(t.kind(decl_node), K::Param | K::VariadicParam))
        {
            let spans = self.local_occurrence_spans(decl_node);
            if !spans.is_empty() {
                let edits: Vec<TextEdit> = spans
                    .into_iter()
                    .map(|sp| TextEdit {
                        range: self.line_index.range(&self.text, sp),
                        new_text: new_name.to_owned(),
                    })
                    .collect();
                let mut changes = HashMap::new();
                changes.insert(self.uri.clone(), edits);
                return Some(WorkspaceEdit {
                    changes: Some(changes),
                    ..Default::default()
                });
            }
        }

        // Top-level symbols: precise occurrences (not every identifier with the same text).
        if let Some(key) = self.rename_key_at(pos) {
            let edits = self.rename_edits_by_key(&key, new_name);
            if !edits.is_empty() {
                let mut changes = HashMap::new();
                changes.insert(self.uri.clone(), edits);
                return Some(WorkspaceEdit { changes: Some(changes), ..Default::default() });
            }
        }

        let (target_name, target_resolved) =
            if let Some((owner, link)) = self.link_at_offset(offset) {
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
            let tok = TokenIndex::new(i as i32);
            if tokens.get_kind(tok) == Tok::Identifier && tokens.get_token_text(tok) == target_name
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
                if let Some(sub) = self.text.get(link.span.start()..link.span.end())
                    && let Some(rel) = find_ident_in_target(sub, &target_name)
                {
                    let sp = Span::new(
                        link.span.start() + rel,
                        link.span.start() + rel + target_name.len(),
                    );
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

    pub(crate) fn location_for_file_span(&self, fid: FileId, span: Span) -> Option<Location> {
        let uri = self.file_uris.get(&fid)?.clone();
        let range = if fid == self.file {
            self.line_index.range(&self.text, span)
        } else {
            let src = self.frontend.session.sources.get(fid).text.source();
            let li = LineIndex::new(src);
            li.range(src, span)
        };
        Some(Location { uri, range })
    }

    pub(crate) fn location_for_entity(&self, eid: EntityId) -> Option<Location> {
        let session = &self.frontend.session;
        let ent = *session.entities.get(eid);
        if !self.file_uris.contains_key(&ent.file) {
            return self.interop_location_for_entity(eid);
        }
        let tokens = session.sources.get(ent.file).lexed.get()?;
        let tree = session.sources.get(ent.file).tree.get()?;
        let span = entity_name_span(tokens, tree, ent.node);
        self.location_for_file_span(ent.file, span)
    }

    pub(crate) fn all_doc_links(&self) -> Vec<(Option<EntityId>, dark_lang_frontend::doc::DocLink)> {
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

    pub(crate) fn link_at_offset(
        &self,
        offset: usize,
    ) -> Option<(Option<EntityId>, dark_lang_frontend::doc::DocLink)> {
        self.all_doc_links()
            .into_iter()
            .find(|(_, l)| offset >= l.span.start() && offset <= l.span.end())
    }

    pub(crate) fn enclosing_entity_at_offset(&self, offset: usize) -> Option<EntityId> {
        let session = &self.frontend.session;
        let tokens = session.sources.get(self.file).lexed.get()?;
        let tree = session.sources.get(self.file).tree.get()?;
        let mut best: Option<(EntityId, usize)> = None;
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file {
                continue;
            }
            let sp = node_span(tokens, tree, e.node);
            if offset >= sp.start() && offset <= sp.end() {
                let len = sp.end().saturating_sub(sp.start());
                if best.is_none_or(|(_, blen)| len < blen) {
                    best = Some((eid, len));
                }
            }
        }
        best.map(|(eid, _)| eid)
    }

    pub(crate) fn definition_location(&self, resolved: &ResolvedLink) -> Option<Location> {
        let session = &self.frontend.session;
        match resolved {
            ResolvedLink::Entity(e) => self.location_for_entity(*e),
            ResolvedLink::OverloadSet(v) => v.first().and_then(|e| self.location_for_entity(*e)),
            ResolvedLink::Param { owner, index } | ResolvedLink::GenericParam { owner, index } => {
                let ent = session.entities.get(*owner);
                let tokens = session.sources.get(ent.file).lexed.get()?;
                let tree = session.sources.get(ent.file).tree.get()?;
                let p = param_node_of_fn(tree, ent.node, *index)?;
                self.location_for_file_span(ent.file, node_span(tokens, tree, p))
            }
            ResolvedLink::Field { owner, index } => {
                let ent = session.entities.get(*owner);
                let tokens = session.sources.get(ent.file).lexed.get()?;
                let tree = session.sources.get(ent.file).tree.get()?;
                if tree.kind(ent.node) != K::Const {
                    return None;
                }
                let val = tree.nodes(ent.node).nth(3)?;
                let f = tree
                    .nodes(val)
                    .filter(|&c| matches!(tree.kind(c), K::Field | K::CtField | K::UsingField))
                    .nth(*index)?;
                self.location_for_file_span(ent.file, node_span(tokens, tree, f))
            }
            ResolvedLink::Variant { owner, index } => {
                let ent = session.entities.get(*owner);
                let tokens = session.sources.get(ent.file).lexed.get()?;
                let tree = session.sources.get(ent.file).tree.get()?;
                if tree.kind(ent.node) != K::Const {
                    return None;
                }
                let val = tree.nodes(ent.node).nth(3)?;
                let v = tree
                    .nodes(val)
                    .filter(|&c| tree.kind(c) == K::Variant)
                    .nth(*index)?;
                self.location_for_file_span(ent.file, node_span(tokens, tree, v))
            }
            ResolvedLink::Conformance { ext, .. } => self.location_for_entity(*ext),
            ResolvedLink::Module(fid) => self
                .interop_module_location(*fid)
                .or_else(|| self.location_for_file_span(*fid, Span::new(0, 0))),
            _ => None,
        }
    }

    pub(crate) fn render_resolved_hover(&self, resolved: &ResolvedLink) -> Option<String> {
        let session = &self.frontend.session;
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
                let tokens = session.sources.get(ent.file).lexed.get()?;
                let tree = session.sources.get(ent.file).tree.get()?;
                let p = param_node_of_fn(tree, ent.node, *index)?;
                let mut md = format!("```dark\n{}\n```", node_text(tokens, tree, p));
                if let Some(d) = pdoc {
                    md.push_str("\n\n");
                    md.push_str(&d.raw_markdown);
                }
                Some(md)
            }
            ResolvedLink::Field { owner, index } => {
                let ent = session.entities.get(*owner);
                let tokens = session.sources.get(ent.file).lexed.get()?;
                let tree = session.sources.get(ent.file).tree.get()?;
                let val = tree.nodes(ent.node).nth(3)?;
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
                let tokens = session.sources.get(ent.file).lexed.get()?;
                let tree = session.sources.get(ent.file).tree.get()?;
                let val = tree.nodes(ent.node).nth(3)?;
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
            ResolvedLink::Module(fid) => {
                if let Some(md) = self.render_interop_module(*fid) {
                    return Some(md);
                }
                let sf = session.sources.get(*fid);
                let mut md = format!(
                    "```dark\nmodule {}.{}\n```",
                    session.sources.package_name(sf.package),
                    sf.module
                );
                if let Some(d) = session.file_doc(*fid) {
                    md.push_str("\n\n");
                    md.push_str(&d.raw_markdown);
                }
                Some(md)
            }
            _ => None,
        }
    }

    pub(crate) fn render_entity_hover(&self, eid: EntityId) -> String {
        let session = &self.frontend.session;
        let e = *session.entities.get(eid);
        let tokens = session.sources.lexed(e.file);
        let tree = session.sources.tree(e.file);
        let sig = fn_signature_line(tokens, tree, e.node);
        let facts = session.entity_facts(eid);
        let mut md = match self.entity_prototype(eid) {
            Some((attrs, proto)) if !attrs.is_empty() => format!("```dark\n{attrs}\n{proto}\n```"),
            Some((_, proto)) => format!("```dark\n{proto}\n```"),
            None => format!("```dark\n{sig}\n```"),
        };

        // Include resolved type summary for constants/globals/type-aliases when available.
        if let Some(hdr) = session.entities.header(eid) {
            match hdr {
                Header::Constant(dark_lang_frontend::comptime::value::CtValue::Type(tid)) => {
                    if !matches!(session.types.get(*tid), Type::Error) {
                        md.push_str(&format!("\n\nType alias: `{}`", ty_display::name(session, *tid)));
                    }
                }
                Header::Variable(vh) => {
                    if !matches!(session.types.get(vh.ty), Type::Error) {
                        md.push_str(&format!("\n\nType: `{}`", ty_display::name(session, vh.ty)));
                    }
                }
                _ => {}
            }
        }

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
        if !facts.explicit_droppers.is_empty()
            && matches!(e.kind, EntityKind::Struct | EntityKind::Enum)
        {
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
            md.push_str(&self.params_markdown(eid));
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
        if e.file != self.file {
            let mod_name = &session.sources.get(e.file).module;
            if let Some(line) = self.interop_defined_in(e.file) {
                md.push_str(&format!("\n\n{line}"));
            } else if !mod_name.is_empty() {
                md.push_str(&format!("\n\n*Defined in `{mod_name}`*"));
            }
        }
        md
    }
}

/// Locates the `stdlib` root containing `std/core/base.dk`.
pub(crate) fn locate_stdlib(explicit: Option<&Path>, file_path: Option<&Path>) -> Option<PathBuf> {
    let is_valid = |p: &Path| p.join("std").join("core").is_dir();

    if let Some(p) = explicit {
        if is_valid(p) {
            return Some(p.to_path_buf());
        }
        if p.file_name().and_then(|n| n.to_str()) == Some("std")
            && let Some(parent) = p.parent()
            && is_valid(parent)
        {
            return Some(parent.to_path_buf());
        }
    }

    if let Ok(env_dir) = std::env::var("DARK_LIB_DIR") {
        let p = PathBuf::from(env_dir);
        if is_valid(&p) {
            return Some(p);
        }
    }

    // Walk upward from the edited file (or cwd) to find `crates/frontend/src/stdlib` or `stdlib`.
    let start = file_path
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok());
    if let Some(mut cur) = start {
        for _ in 0..10 {
            let cand1 = cur.join("crates/frontend/src/stdlib");
            if is_valid(&cand1) {
                return Some(cand1);
            }
            let cand2 = cur.join("stdlib");
            if is_valid(&cand2) {
                return Some(cand2);
            }
            if is_valid(&cur) {
                return Some(cur);
            }
            if !cur.pop() {
                break;
            }
        }
    }

    let manifest_fallback = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../frontend/src/stdlib"
    ));
    if is_valid(manifest_fallback) {
        return Some(manifest_fallback.to_path_buf());
    }

    None
}

fn collect_dk_files_recursive(dir: &Path, rel_prefix: &str, out: &mut Vec<(String, PathBuf)>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            let Some(sub) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let next = if rel_prefix.is_empty() {
                sub.to_owned()
            } else {
                format!("{rel_prefix}/{sub}")
            };
            collect_dk_files_recursive(&p, &next, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("dk") {
            let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let rel = if rel_prefix.is_empty() {
                fname.to_owned()
            } else {
                format!("{rel_prefix}/{fname}")
            };
            out.push((rel, p));
        }
    }
}

/// Inserts `_` after every dangling member-access dot (`expr.` with no name after it: at a line's end, or before a
/// closing bracket, `,` or `;`; not `..`), and closes unclosed `(` on a line ending in an incomplete member access
/// (`f(a.` or `f(a.le`), returning the patched text only if something changed. Line numbers are preserved and only
/// columns after the cursor move, so cursor positions stay valid.
fn patch_dangling_dots(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len() + 16);
    let mut changed = false;
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with("//") {
            out.push_str(line);
            continue;
        }
        let line_no_nl = line.trim_end_matches(['\r', '\n']);
        let nl = &line[line_no_nl.len()..];
        let bytes = line_no_nl.as_bytes();
        let mut from = 0;
        let mut patched_line = String::with_capacity(line_no_nl.len() + 4);
        let mut line_had_dot = false;
        for (i, _) in line_no_nl.match_indices('.') {
            let before = line_no_nl[..i].chars().next_back();
            let after = bytes[i + 1..].iter().find(|b| !matches!(b, b' ' | b'\t'));
            let dangling = before.is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | ')' | ']' | '"' | '}'))
                && matches!(after, None | Some(b',' | b')' | b']' | b';' | b'}'));
            if dangling {
                patched_line.push_str(&line_no_nl[from..=i]);
                patched_line.push('_');
                from = i + 1;
                changed = true;
                line_had_dot = true;
            }
        }
        patched_line.push_str(&line_no_nl[from..]);
        // If the line ends with an incomplete member access inside an unclosed call (`f(a.` or `f(a.le`),
        // close the unmatched `(` at the end of the line so the enclosing function parses and typechecks cleanly.
        let trimmed = patched_line.trim_end();
        let ends_member_access = line_had_dot
            || trimmed
                .trim_end_matches(|c: char| c.is_alphanumeric() || c == '_')
                .strip_suffix('.')
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | ')' | ']' | '"' | '}'));
        if ends_member_access {
            let mut open_parens = 0usize;
            let mut in_str = false;
            let mut prev = 0u8;
            for &b in patched_line.as_bytes() {
                if b == b'"' && prev != b'\\' {
                    in_str = !in_str;
                } else if !in_str {
                    if b == b'(' {
                        open_parens += 1;
                    } else if b == b')' {
                        open_parens = open_parens.saturating_sub(1);
                    }
                }
                prev = b;
            }
            if open_parens > 0 {
                for _ in 0..open_parens {
                    patched_line.push(')');
                }
                changed = true;
            }
        }
        out.push_str(&patched_line);
        out.push_str(nl);
    }
    changed.then_some(out)
}

pub(crate) fn param_node_of_fn(tree: &Tree, decl_node: NodeId, index: usize) -> Option<NodeId> {
    if tree.kind(decl_node) != K::Const {
        return None;
    }
    let fn_node = tree.nodes(decl_node).nth(3)?;
    if tree.kind(fn_node) != K::Fn {
        return None;
    }
    let params = tree.nodes(fn_node).nth(1)?;
    if tree.kind(params) != K::Params {
        return None;
    }
    tree.nodes(params)
        .filter(|&c| matches!(tree.kind(c), K::Param | K::VariadicParam | K::IrParam))
        .nth(index)
}

pub(crate) fn entity_name_span(tokens: &Tokens, tree: &Tree, node: NodeId) -> Span {
    if matches!(tree.kind(node), K::Const | K::Var)
        && let Some(name_node) = tree.nodes(node).nth(1)
    {
        let sp = node_span(tokens, tree, name_node);
        if !sp.is_empty() {
            return sp;
        }
    }
    node_span(tokens, tree, node)
}

fn is_self_param_label(label: &str) -> bool {
    let trimmed = label.trim();
    trimmed == "self"
        || trimmed.ends_with(" self")
        || trimmed.starts_with("self:")
        || trimmed.contains(" self:")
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

pub(crate) fn word_at_offset(text: &str, offset: usize) -> Option<(String, Span)> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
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

/// The `a.b.c` identifier chain that ends with the word `span` (no spaces or calls in between).
fn dotted_path_to_offset(text: &str, span: Span) -> Option<String> {
    let bytes = text.as_bytes();
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = span.start();
    while start > 0 && bytes[start - 1] == b'.' {
        let mut s = start - 1;
        while s > 0 && is_id(bytes[s - 1]) {
            s -= 1;
        }
        if s == start - 1 {
            break;
        }
        start = s;
    }
    (start < span.start()).then(|| text[start..span.end()].to_owned())
}

/// Finds the enclosing call `(callee_text, active_param_index, is_method_syntax)` for a cursor at `offset`.
pub(crate) fn enclosing_call_info(text: &str, offset: usize) -> Option<(String, usize, bool)> {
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
                        let is_method = callee.contains('.');
                        return Some((callee.to_owned(), commas, is_method));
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

pub(crate) fn find_ident_in_target(target: &str, ident: &str) -> Option<usize> {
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

pub(crate) fn node_span(tokens: &Tokens, tree: &Tree, node: NodeId) -> Span {
    let cn = tree.cst.node(node);
    if cn.children.is_empty() || !cn.token.is_valid() {
        return Span::new(0, 0);
    }
    let s = tokens.get_token_offset(cn.token.start_index()) as usize;
    let last = cn.token.end_index();
    let e = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
    Span::new(s, e)
}

pub(crate) fn node_text(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    let sp = node_span(tokens, tree, node);
    tokens
        .source
        .as_str()
        .get(sp.start()..sp.end())
        .unwrap_or("")
        .trim()
        .to_owned()
}

pub(crate) fn fn_signature_line(tokens: &Tokens, tree: &Tree, node: NodeId) -> String {
    if tree.kind(node) == K::Const
        && let Some(fn_node) = tree.nodes(node).nth(3)
        && tree.kind(fn_node) == K::Fn
        && let Some(body) = tree.nodes(fn_node).nth(4)
        && tree.kind(body) != K::None
    {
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
    let text = node_text(tokens, tree, node);
    if let Some(first_brace) = text.find('{') {
        let head = text[..first_brace].trim();
        if !head.is_empty() && text.lines().count() > 6 {
            return format!("{head} {{ ... }}");
        }
    }
    text
}

pub(crate) fn is_dk_keyword(word: &str) -> bool {
    matches!(
        word,
        "fn" | "struct"
            | "enum"
            | "union"
            | "trait"
            | "extend"
            | "use"
            | "return"
            | "break"
            | "continue"
            | "defer"
            | "if"
            | "else"
            | "for"
            | "while"
            | "loop"
            | "match"
            | "in"
            | "inout"
            | "out"
            | "move"
            | "where"
            | "unsafe"
            | "using"
            | "some"
            | "is"
            | "within"
            | "from"
            | "and"
            | "or"
            | "not"
            | "true"
            | "false"
            | "rewrite"
    )
}

/// Built-in `@...` compiler attributes: `(name_without_at, detail, markdown_doc)`.
pub(crate) const BUILTIN_DK_ATTRS: &[(&str, &str, &str)] = &[
    (
        "private",
        "Restrict visibility to package or file (`@private` / `@private(file)`)",
        "```dark\n@private       helper :: fn() { ... }   // visible within the declaring package\n@private(file) secret :: fn() { ... }   // visible only within this file\n```\n\nRestricts declaration or field visibility. Without an argument, visible across the declaring package; `@private(file)` restricts visibility to the current file.",
    ),
    (
        "pure",
        "Mark function or operator as pure (`pure` in IR)",
        "```dark\n@pure f :: fn(x: i64) -> i64 = x * 2\n@pure + :: fn.op(a: Vec2, b: Vec2) -> Vec2 = ...\n@pure @extern(libm, cc = .c) sqrt :: fn(x: f64) -> f64\n```\n\nPromises the function, operator, or `@extern` declaration has no observable external side effects. Verified on bodies, enables CSE/LICM/comptime caching, and implies `@noexit`.",
    ),
    (
        "inline",
        "Function inlining hint (`@inline` / `@inline(always)` / `@inline(never)` / `@inline(hint)`)",
        "```dark\n@inline         f :: fn(...) -> R   // inline hint (inlinehint)\n@inline(always) g :: fn(...) -> R   // force inlining (alwaysinline)\n@inline(never)  h :: fn(...) -> R   // forbid inlining (noinline)\n@inline(hint)   k :: fn(...) -> R   // explicit inline hint\n```\n\nControls DIL `inline`, MLIR tiering, and LLVM inlining (`inlinehint`, `alwaysinline`, `noinline`).",
    ),
    (
        "tailcall",
        "Tail-call optimization hint (`@tailcall` / `@tailcall(must)` / `@tailcall(always)` / `@tailcall(never)`)",
        "```dark\n@tailcall       f :: fn(n: i64, acc: i64) -> i64 { ... } // enable TCO & LLVM `tail call`\n@tailcall(must) g :: fn(...) -> R { return @tailcall(must) h(...) } // LLVM `musttail call`\n@tailcall(never) k :: fn(...) -> R { ... }               // disable TCO (`notail`)\n```\n\nControls DIL `tco`/`tco-annotated` self-tail-recursion elimination, `func.call`/`func.call_indirect` tail marking, and LLVM `tail`/`musttail` call lowering.",
    ),
    (
        "inline(always)",
        "Force function inlining (`alwaysinline`)",
        "```dark\n@inline(always) f :: fn(...) -> R\n```\n\nForces inlining of this function in DIL, MLIR tiering, and LLVM regardless of cost heuristics (`alwaysinline`).",
    ),
    (
        "inline(never)",
        "Forbid function inlining (`noinline`)",
        "```dark\n@inline(never) f :: fn(...) -> R\n```\n\nPrevents this function from being inlined in DIL, MLIR tiering, and LLVM (`noinline`).",
    ),
    (
        "inline(hint)",
        "Hint function inlining (`inlinehint`)",
        "```dark\n@inline(hint) f :: fn(...) -> R\n```\n\nHints to the inliner that this function is a good candidate for inlining (`inlinehint`).",
    ),
    (
        "repr",
        "Control memory layout (`@repr(c)` / `@repr(packed)` / `@repr(transparent)`)",
        "```dark\n@repr(c)           CVertex :: struct { x: f32, y: f32 }\n@repr(packed)      Flags   :: struct { a: u3, b: u5 }\n@repr(transparent) Handle  :: struct { raw: usize }\n```\n\nControls physical struct/enum representation:\n- `c`: C ABI field order, no field reordering, no enum niche optimization\n- `packed`: bit-packed integer layout\n- `transparent`: identical ABI representation to its single non-zero-sized field",
    ),
    (
        "align",
        "Set minimum byte alignment (`@align(64)` / `@align(.cacheline)` / `@align(N)`)",
        "```dark\n@align(.cacheline)\nCachePadded :: struct($T: type) { value: T }\n\nRing :: struct {\n    @align(.cacheline) tail: Atomic(usize),\n    @align(.cacheline) head: Atomic(usize),\n}\n\n@align(64)\nHeader :: struct { magic: u32 }\n```\n\nSets the minimum byte alignment (like C++ `alignas`) on a `struct` declaration or an individual `struct` field.\n\nAccepts a compile-time power-of-two integer expression (`@align(64)`, `@align(N)`, `@align(target().cacheLineSize)`) or a target preset:\n- `.cacheline` / `.cacheLine`: target data cache line size (64 on x86-64, 128 on Apple Silicon)\n- `.falseSharing`: target destructive-interference separation size\n- `.simd`: target SIMD vector register width in bytes\n- `.page`: target OS memory page size\n- `.pointer` / `.word`: target pointer width in bytes",
    ),
    (
        "align(.cacheline)",
        "Align to target data cache line size",
        "```dark\n@align(.cacheline)\n```\n\nAligns a `struct` or `struct` field to `target().cacheLineSize` (e.g. 64 bytes on x86-64, 128 bytes on Apple Silicon) to isolate hot concurrent fields on separate cache lines.",
    ),
    (
        "align(.falseSharing)",
        "Align to target false-sharing separation size",
        "```dark\n@align(.falseSharing)\n```\n\nAligns a `struct` or `struct` field to the target's destructive interference size (at least the data cache line size; equivalent to C++ `std::hardware_destructive_interference_size`).",
    ),
    (
        "align(.simd)",
        "Align to target SIMD vector width",
        "```dark\n@align(.simd)\n```\n\nAligns a `struct` or `struct` field to the target's SIMD vector register width in bytes (16 on NEON/SSE, 32 on AVX2, 64 on AVX-512).",
    ),
    (
        "align(.page)",
        "Align to target OS page size",
        "```dark\n@align(.page)\n```\n\nAligns a `struct` or `struct` field to the target OS memory page size (16384 bytes on Apple Silicon, 4096 bytes elsewhere).",
    ),
    (
        "align(.pointer)",
        "Align to target pointer width",
        "```dark\n@align(.pointer)\n```\n\nAligns a `struct` or `struct` field to `target().pointerWidth / 8` bytes.",
    ),
    (
        "drop",
        "Destructor or explicit linear consumer (`@drop` / `@drop(.explicit, msg?)`)",
        "```dark\n@drop\ndrop :: fn(inout self) { ... }\n\n@drop(.explicit, \"call .commit() or .rollback()\")\ncommit :: fn(move self) { ... }\n```\n\nMarks a type's automatic destructor (`@drop`) or an explicit linear-type consumer (`@drop(.explicit)`). Linear types must be consumed before leaving scope.",
    ),
    (
        "copy",
        "Explicit-copy policy (`@copy(.explicit)`)",
        "```dark\n@copy(.explicit)\nBuffer :: struct { ... }\n```\n\nMarks a struct/enum as non-implicitly-copyable: copying requires an explicit copy/clone call rather than silent bitwise duplication.",
    ),
    (
        "explicit",
        "Require explicit `extend T: Trait` conformance",
        "```dark\n@explicit\nSend :: trait { }\n```\n\nMarks a trait so types only satisfy it via an explicit `extend T: Trait` declaration rather than structural member matching.",
    ),
    (
        "export",
        "Export function symbol (`@export`, `@export(\"name\", cc = .c | .naked)`)",
        "```dark\n@export\n@export(\"my_entry\", cc = .c)\n@export(\"__start\", cc = .naked)\n```\n\nExports a function with an unmangled symbol name and optional calling convention (`cc = .c`, `.dark`, `.naked`).",
    ),
    (
        "extern",
        "External FFI declaration (`@extern` / `@extern(lib, cc = .c)`)",
        "```dark\n@extern(\"puts\", cc = .c)\nputs :: fn(s: Ptr(u8)) -> i32\n```\n\nDeclares an external symbol resolved from a linked C/system library or runtime.",
    ),
    (
        "library",
        "Declare an external native library for `@extern`",
        "```dark\n@library(\"m\")\nlibm :: struct {}\n```\n\nAssociates a library handle with a native library name passed to the linker.",
    ),
    (
        "contextless",
        "Function does not receive or read ambient `context`",
        "```dark\n@contextless\nfast :: fn(x: i64) -> i64 = x + 1\n\ntake :: fn(cb: @contextless fn(i64) -> i64) -> i64 = cb(1)\n```\n\nMarks a function or function type as not taking the implicit thread `context` parameter. Reading `context` inside one without establishing a local `context = ...` is reported as `E357`.",
    ),
    (
        "unsafe",
        "Mark function as requiring an `unsafe { ... }` block to call",
        "```dark\n@unsafe\nfromRaw :: fn(p: Ptr(u8), len: usize) -> Slice(u8) { ... }\n```\n\nCallers must invoke this function inside an `unsafe { ... }` block.",
    ),
    (
        "verified",
        "Prove the function's checks and `post` while compiling",
        "```dark\n@verified\nclampIndex :: fn(i: usize, n: usize) -> usize\npre n > 0\npost result < n\n= if i < n { i } else { n - 1 }\n```\n\nEvery check (overflow, division, assert, conversion) and each `post` is proved from the `pre` clauses, in every build; a failure is a compile error with a counterexample. Straight-line code and branches over integers and `bool` so far. `verify` and `verifyUnused` in `workspace.dk` say what is proved.",
    ),
    (
        "noexit",
        "Promise function does not terminate the process",
        "```dark\n@noexit\ncompute :: fn(x: i64) -> i64 = x * 2\n```\n\nPromises the function will not call `exit`/`abort` or trap unconditionally. Implied by `@pure`.",
    ),
    (
        "cold",
        "Mark function as unlikely to execute (`cold`)",
        "```dark\n@cold\nonError :: fn(msg: str) { ... }\n```\n\nHints to the optimizer and code layout passes that this function is rarely executed (enables cold outlining and branch probability hints).",
    ),
    (
        "hot",
        "Mark function as frequently executed (`hot`)",
        "```dark\n@hot\ninnerLoop :: fn(...) { ... }\n```\n\nHints to the optimizer that this function is on a hot execution path.",
    ),
    (
        "test",
        "Mark function as a runnable test case (`dark test`)",
        "```dark\n@test\nadditionWorks :: fn() {\n    assert(1 + 1 == 2)\n}\n```\n\nRegisters a zero-argument function for discovery and execution by `dark test`.",
    ),
    (
        "operator",
        "Declare operator precedence and associativity",
        "```dark\n@operator(precedence = 10, assoc = .left)\n+ :: fn.op(a: i64, b: i64) -> i64\n```\n\nConfigures custom or standard operator precedence and associativity in the parser.",
    ),
    (
        "fact",
        "E-class lattice fact attribute (`hl-egraph`)",
        "```dark\n@fact Sorted :: fn(xs: i64) -> bool\n@fact(join = .intersect) Bound :: fn(x: i64) -> bool\n```\n\nDeclares an e-class lattice fact (`join = .or | .and | .agree | .intersect`) propagated during `hl-egraph` saturation.",
    ),
    (
        "cost",
        "Lexicographic cost model attribute (`hl-egraph`)",
        "```dark\n@cost(alloc = 0, work = .logN, cycles = 18)\n```\n\nSets a function's lexicographic `(alloc, work, cycles)` cost for Stage 1 `hl-egraph` DAG extraction (`work`: `.const`, `.logN`, `.linear`, `.nLogN`, `.quad`).",
    ),
    (
        "compiler",
        "Bind declaration to a well-known compiler hook (`@compiler(...)`)",
        "```dark\n@compiler(Literal.default.int)\n```\n\nBinds a trusted stdlib declaration to a compiler hook (such as default literal types, `Context`, `Option`, `Result`, or `TypeInfo`).",
    ),
    (
        "doc",
        "Documentation metadata (`@doc(hidden)` / `@doc(include = \"...\")`)",
        "```dark\n@doc(hidden)\ninternalHelper :: fn() {}\n```\n\nControls generated documentation visibility or includes external markdown.",
    ),
    (
        "caller",
        "Capture call-site source location (`Loc`)",
        "```dark\ncheck :: fn(cond: bool, @caller loc: Loc = Loc.here()) { ... }\n```\n\nInjects the caller's source location into a defaulted `Loc` parameter.",
    ),
    (
        "invariant",
        "Attach a type or loop invariant predicate",
        "```dark\n@invariant(self.len <= self.cap)\n```\n\nDeclares a checked or assumed invariant for verification and range propagation.",
    ),
    (
        "c",
        "Import C header (`use @c(\"header.h\", ...)`)",
        "```dark\nuse @c(\"math.h\") as cmath\n```\n\nImports C declarations via Clang directly as a Dark module.",
    ),
    (
        "cpp",
        "Import C++ header (`use @cpp(\"header.hpp\", ...)`)",
        "```dark\nuse @cpp(\"vec.hpp\") as cpp_vec\n```\n\nImports C++ declarations via Clang.",
    ),
    (
        "objc",
        "Import Objective-C framework/header (`use @objc(...)`)",
        "```dark\nuse @objc(\"Foundation/Foundation.h\") as foundation\n```\n\nImports Objective-C declarations.",
    ),
    (
        "swift",
        "Import Swift module (`use @swift(...)`)",
        "```dark\nuse @swift(\"MyKit\") as kit\n```\n\nImports a Swift module via the Swift interop bridge.",
    ),
    (
        "python",
        "Import Python module (`use @python(\"module\")`)",
        "```dark\nuse @python(\"math\") as pymath\n```\n\nImports a Python module through the Python interop bridge.",
    ),
];

/// Built-in `#...` compile-time directives: `(name_without_hash, detail, optional_snippet, markdown_doc)`.
pub(crate) const BUILTIN_DK_DIRECTIVES: &[(&str, &str, Option<&str>, &str)] = &[
    (
        "run",
        "Evaluate expression or block at compile time",
        Some("run ${1:expr}"),
        "```dark\nTABLE :: #run buildTable()\nx := #run { compute() }\n```\n\nExecutes the expression or block at compile time on the DIL VM and splices its resulting constant value into the program.",
    ),
    (
        "if",
        "Compile-time conditional branch",
        Some("if ${1:cond} {\n\t$0\n}"),
        "```dark\n#if Target.os == .macos {\n    ...\n} else {\n    ...\n}\n```\n\nEvaluates the condition at compile time and only typechecks and lowers the selected branch.",
    ),
    (
        "for",
        "Compile-time unrolled loop",
        Some("for ${1:item} in ${2:items} {\n\t$0\n}"),
        "```dark\n#for field in fieldsOf(T) {\n    ...\n}\n```\n\nUnrolls a loop at compile time over a compile-time sequence (such as struct fields or variants).",
    ),
    (
        "match",
        "Compile-time pattern match",
        Some("match ${1:val} {\n\t$0\n}"),
        "```dark\n#match T.Info.kind {\n    .int => ...,\n    _ => ...,\n}\n```\n\nSelects and typechecks only the matching arm at compile time.",
    ),
    (
        "code",
        "Quote Dark syntax as a compile-time `Code` value",
        Some("code {\n\t$0\n}"),
        "```dark\n#code {\n    #insert(expr) + 1\n}\n```\n\nConstructs a hygienic compile-time `Code` quote that can be returned from compile-time functions and spliced with `#insert(...)`.",
    ),
    (
        "tokens",
        "Quote raw balanced tokens as a `TokenStream`",
        Some("tokens {\n\t$0\n}"),
        "```dark\n#tokens {\n    #insert(toks)\n}\n```\n\nCaptures raw balanced tokens into a compile-time `TokenStream` (used by custom syntax/macro forms).",
    ),
    (
        "insert",
        "Splice a compile-time `Code` / `TokenStream` / identifier",
        Some("insert(${1:expr})"),
        "```dark\n#insert(codeExpr)\nval.#insert(fieldName)\n```\n\nSplices a compile-time `Code` quote, `TokenStream`, or computed member name into the surrounding code or quote.",
    ),
    (
        "ir",
        "Inline DIL IR snippet (`#ir { ... }` / `#ir.strict { ... }`)",
        Some("ir {\n\t$0\n}"),
        "```dark\n#ir {\n    %r = arith.addi %a, %b : i64\n    scf.yield %r : i64\n}\n```\n\nEmbeds raw DIL IR directly inside a Dark function body. Use `#ir.strict` to forbid implicit captures from surrounding build state.",
    ),
    (
        "loc",
        "Current source location (`Loc`)",
        None,
        "```dark\nhere := #loc\n```\n\nEvaluates to the current file/line/column `Loc` record at compile time.",
    ),
    (
        "known",
        "Test whether a value is known at compile time",
        Some("known(${1:x})"),
        "```dark\n#if #known(n) { fastPath(n) } else { generalPath(n) }\n```\n\nReturns `true` if the expression or `$$` parameter has a compile-time-known value in the current instantiation.",
    ),
    (
        "assert",
        "Compile-time assertion",
        Some("assert(${1:cond}, \"${2:message}\")"),
        "```dark\n#assert(T.Info.size <= 64, \"type too large\")\n```\n\nFails compilation with a diagnostic if the compile-time boolean condition evaluates to `false`.",
    ),
];

pub(crate) const BUILTIN_DK_COMPLETIONS: &[(&str, lsp_types::CompletionItemKind, &str, &str)] = &[
    (
        "rewrite",
        lsp_types::CompletionItemKind::KEYWORD,
        "Algebraic rewrite block (`hl-egraph`)",
        "Declares directed (`=>`), bidirectional (`<=>`), `@fact` propagation, or multi-pattern join rewrite rules optimized by Stage 1 `hl-egraph` with DAG-aware `@cost` extraction.",
    ),
    (
        "Unique",
        lsp_types::CompletionItemKind::FUNCTION,
        "Built-in linearity fact (unique ownership)",
        "Built-in `rewrite` guard fact: true when the matched value has a single linear use in the extracted DAG and zero external uses (enables safe in-place buffer donation).",
    ),
    (
        "Pure",
        lsp_types::CompletionItemKind::FUNCTION,
        "Built-in purity fact",
        "Built-in `rewrite` guard fact: true when the matched expression has no observable side effects.",
    ),
    (
        "Const",
        lsp_types::CompletionItemKind::FUNCTION,
        "Built-in compile-time constant fact",
        "Built-in `rewrite` guard fact: true when the matched e-class contains a compile-time integer or boolean constant.",
    ),
    (
        "Range",
        lsp_types::CompletionItemKind::FUNCTION,
        "Built-in value range fact (`Range(x).lo` / `Range(x).hi`)",
        "Built-in `rewrite` guard fact exposing inclusive `[lo, hi]` integer bounds inferred from `T within lo..=hi` types, constants, and return ranges.",
    ),
];

fn builtin_dk_attr_hover(word: &str) -> Option<&'static str> {
    BUILTIN_DK_ATTRS
        .iter()
        .find(|&&(name, _, _)| name == word)
        .map(|&(_, _, doc)| doc)
}

fn builtin_dk_hash_hover(word: &str) -> Option<&'static str> {
    BUILTIN_DK_DIRECTIVES
        .iter()
        .find(|&&(name, _, _, _)| name == word)
        .map(|&(_, _, _, doc)| doc)
}

fn builtin_dk_keyword_hover(word: &str) -> Option<&'static str> {
    match word {
        "rewrite" => Some(
            "```dark\nrewrite(params) [where ...] {\n    lhs => rhs [if guard]\n    lhs <=> rhs\n    a := f(x), b := g(x) => { p := fg(x); a => p.0; b => p.1 }\n}\n```\n\nDeclares high-level algebraic rewrites, `@fact` propagation rules, and multi-pattern joins lowered to DIL `rewrite.rule` / `rewrite.fact` for the Stage 1 `hl-egraph` pass.",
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

/// Whether the declaration at `node` of `file` is grammar written as a value (a hand-written `Syntax(R).{ ... }` form).
fn is_written_form(frontend: &Frontend, file: FileId, node: NodeId) -> bool {
    let source = frontend.session.sources.get(file);
    match (source.tree.get(), source.lexed.get()) {
        (Some(tree), Some(tokens)) => dark_lang_frontend::syntax::forms::is_written_form(tree, tokens, node),
        _ => false,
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
    fn attr_and_directive_hover_docs_and_non_collision_with_locals() {
        let src = "\
@private
@pure
@inline(always)
@contextless
@cold
helper :: fn(x: i64) -> i64 = x + 1

@repr(c)
CBox :: struct {
    pure: i64,
    inline: i64,
}

@align(.cacheline)
AlignedBox :: struct {
    @align(64)
    val: i64,
}

main :: fn() -> i64 {
    cost := 42i64
    fact := 7i64
    #assert(true, \"ok\")
    #if true {
        return cost + fact
    }
    return 0
}
";
        let a = analyze(src);
        let hover_text = |needle: &str, delta: usize| -> String {
            let off = src.find(needle).unwrap_or_else(|| panic!("missing `{needle}`")) + delta;
            let h = a
                .hover(a.line_index.position(src, off))
                .unwrap_or_else(|| panic!("expected hover at `{needle}`+{delta}"));
            let HoverContents::Markup(m) = h.contents else {
                panic!("expected markup hover");
            };
            m.value
        };

        // `@attribute` hover works on both `@` and the attribute name.
        assert!(hover_text("@private", 0).contains("visibility"), "got: {}", hover_text("@private", 0));
        assert!(hover_text("@private", 2).contains("visibility"));
        assert!(hover_text("@pure", 1).contains("side effects"));
        assert!(hover_text("@inline(always)", 2).contains("alwaysinline"));
        assert!(hover_text("@contextless", 2).contains("context"));
        assert!(hover_text("@cold", 1).contains("rarely"));
        assert!(hover_text("@repr(c)", 2).contains("C ABI"));
        assert!(hover_text("@align(.cacheline)", 2).contains("cache line"));
        assert!(hover_text("@align(64)", 2).contains("alignas"));

        // `#directive` hover works on both `#` and the directive name.
        assert!(hover_text("#assert(", 0).contains("compile-time"));
        assert!(hover_text("#assert(", 2).contains("compile-time"));
        assert!(hover_text("#if true", 0).contains("compile time"));
        assert!(hover_text("#if true", 1).contains("compile time"));

        // Ordinary locals/fields named `cost`, `fact`, `pure`, `inline` must NOT be hijacked by `@attr` docs!
        let cost_hover = hover_text("return cost", 8);
        assert!(
            cost_hover.contains("i64") && !cost_hover.contains("lexicographic"),
            "variable `cost` hover was hijacked: {cost_hover}"
        );
        let fact_hover = hover_text("+ fact", 3);
        assert!(
            fact_hover.contains("i64") && !fact_hover.contains("e-class"),
            "variable `fact` hover was hijacked: {fact_hover}"
        );
        let pure_field_hover = hover_text("pure: i64", 1);
        assert!(
            !pure_field_hover.contains("@pure"),
            "field `pure` hover was hijacked: {pure_field_hover}"
        );
    }

    #[test]
    fn trait_self_hover_and_attr_directive_completions_have_docs() {
        let src = "\
Greeter :: trait {
    Output: type
    greet :: fn(self) -> Self
}
";
        let a = analyze(src);
        let self_off = src.find("-> Self").unwrap() + 4;
        let h = a
            .hover(a.line_index.position(src, self_off))
            .expect("hover on Self inside trait");
        let HoverContents::Markup(m) = h.contents else {
            panic!("expected markup");
        };
        assert!(m.value.contains("Greeter"), "got: {}", m.value);

        // Every `@` attribute completion has non-empty detail and documentation.
        let attr_src = "@\nf :: fn() -> i64 = 1\n";
        let attr_a = analyze(attr_src);
        let attr_items = attr_a.completion_with_options(Position::new(0, 1), true);
        assert!(attr_items.len() >= 25, "expected full attribute list, got {}", attr_items.len());
        for item in &attr_items {
            assert!(
                item.detail.as_deref().is_some_and(|d| !d.is_empty()),
                "missing detail for @{}",
                item.label
            );
            assert!(
                item.documentation.is_some(),
                "missing documentation for @{}",
                item.label
            );
        }

        // Every `#` directive completion has non-empty detail & docs, and `#if` offers a snippet.
        let hash_src = "main :: fn() -> i64 {\n    #\n    return 0\n}\n";
        let hash_a = analyze(hash_src);
        let hash_items = hash_a.completion_with_options(Position::new(1, 5), true);
        assert!(hash_items.len() >= 10, "expected full directive list, got {}", hash_items.len());
        for item in &hash_items {
            assert!(
                item.detail.as_deref().is_some_and(|d| !d.is_empty()),
                "missing detail for #{}",
                item.label
            );
            assert!(
                item.documentation.is_some(),
                "missing documentation for #{}",
                item.label
            );
        }
        let hash_if = hash_items.iter().find(|i| i.label == "if").expect("#if item");
        assert_eq!(hash_if.insert_text_format, Some(lsp_types::InsertTextFormat::SNIPPET));

        // Inside `use mod.{ ... }`, accepting a completion must NOT carry `additional_text_edits` (no double import).
        let use_src = "use std.core.option.{ Opt\n";
        let use_a = analyze(use_src);
        let use_items = use_a.completion(Position::new(0, 25));
        let opt = use_items.iter().find(|i| i.label == "Option").expect("Option in use brace");
        assert!(
            opt.additional_text_edits.is_none(),
            "use-brace completion must not emit additional_text_edits: {:?}",
            opt.additional_text_edits
        );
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

        // 5. Completion includes `copy` with its prototype and a full doc (params + summary).
        let comp = a.completion(Position::new(10, 0));
        let copy_item = comp.iter().find(|c| c.label == "copy").expect("copy completion");
        assert_eq!(
            copy_item.detail.as_deref(),
            Some("copy :: fn(dst: i64, src: i64) -> i64")
        );
        let Some(Documentation::MarkupContent(doc)) = &copy_item.documentation else {
            panic!("expected documentation");
        };
        assert!(doc.value.contains("@pure"), "{}", doc.value);
        assert!(doc.value.contains("**Parameters**"), "{}", doc.value);
        assert!(doc.value.contains("`dst: i64` — Destination buffer."), "{}", doc.value);
        assert!(doc.value.contains("Copies bytes from"), "{}", doc.value);
    }

    #[test]
    fn context_leads_to_its_declaration_in_the_library() {
        let src = "use std.context.{ Context }\n\nmain :: fn() {\n    a := context.allocator\n    context.allocator = a\n}\n";
        let a = analyze(src);
        assert!(a.diagnostics.is_empty(), "{:?}", a.diagnostics);
        for at in [src.find("context.allocator").unwrap(), src.rfind("context.allocator").unwrap()] {
            let def = a.goto_definition(a.line_index.position(src, at)).expect("goto def on `context`");
            let GotoDefinitionResponse::Scalar(loc) = def else { panic!("expected scalar location") };
            assert!(loc.uri.as_str().ends_with("std/context.dk"), "{}", loc.uri.as_str());
            let hover = a.hover(a.line_index.position(src, at)).expect("hover on `context`");
            let HoverContents::Markup(m) = hover.contents else { panic!("expected markdown hover") };
            assert!(m.value.contains("context"), "{}", m.value);
        }
    }

    #[test]
    fn a_context_used_where_there_is_none_is_shown_on_its_line() {
        let head = "use std.context.{ Context }\nuse std.collections.{ Vec }\n\nwork :: fn() {\n    v := Vec(i64).new()\n    v.push(1)\n}\n\n@contextless\nf :: fn() {\n";
        let wrong = analyze(&format!("{head}    work()\n}}\n"));
        let [d] = wrong.diagnostics.as_slice() else { panic!("{:?}", wrong.diagnostics) };
        assert_eq!(d.code, Some(lsp_types::NumberOrString::String("E357".into())), "{d:?}");
        assert_eq!(d.range.start.line, 10, "{d:?}");
        let right = analyze(&format!("{head}    context = Context.default()\n    work()\n}}\n"));
        assert!(right.diagnostics.is_empty(), "{:?}", right.diagnostics);
    }

    #[test]
    fn tensor_indices_pattern_rank_mismatch_reports_lsp_diagnostic() {
        let src = "\
gpu :: use std.gpu
use std.core.iter.{ Shaped }

main :: fn() {
    t2: [?, ?, ?]f32 = ([?, ?, ?]f32).filled(2.0, 3, 1, 5)
    gpu.run {
        for [i, j] in t2.indices() {
            _ = i + j
        }
    }
    mat: [2, 3]i32 = ([2, 3]i32).filled(1)
    for [a, b, c] in mat.indices() {
        _ = a + b + c
    }
}
";
        let a = analyze(src);
        assert!(
            a.diagnostics.iter().any(|d| d.severity == Some(DiagnosticSeverity::ERROR) && d.range.start.line == 6),
            "expected error on line 6 (`for [i, j] in t2.indices()` inside `gpu.run`): {:?}",
            a.diagnostics
        );
        assert!(
            a.diagnostics.iter().any(|d| d.severity == Some(DiagnosticSeverity::ERROR) && d.range.start.line == 11),
            "expected error on line 11 (`for [a, b, c] in mat.indices()`): {:?}",
            a.diagnostics
        );
    }

    #[test]
    fn formatting_keeps_contextless_in_a_type() {
        let src = "take :: fn(f:   @contextless fn(i64)->i64) -> i64 = 1\n";
        let a = analyze(src);
        assert!(a.diagnostics.is_empty(), "{:?}", a.diagnostics);
        let options = lsp_types::FormattingOptions { tab_size: 4, insert_spaces: true, ..Default::default() };
        let edits = a.format(&options).unwrap_or_default();
        let text: String = edits.iter().map(|e| e.new_text.as_str()).collect();
        assert!(text.is_empty() || text.contains("@contextless fn"), "{text:?}");
    }

    #[test]
    fn a_tag_declaration_is_no_error_in_the_editor() {
        let src = "use std.core.meta.{ tag }\nuse std.core.schema.{ fieldsOf }\n\nA :: struct { n: i64 = 1 }\n\nplain :: tag()\ntyped :: tag(A)\nspread :: tag(..fieldsOf(A))\n\n#[spread(n = 2), plain]\nf :: fn() {}\n";
        let a = analyze(src);
        assert!(a.diagnostics.is_empty(), "{:?}", a.diagnostics);
    }

    #[test]
    fn the_librarys_own_grammar_has_no_diagnostics() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/src/stdlib/std/core/syntax.dk");
        let path = path.canonicalize().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let a = DkAnalysis::analyze(path_to_uri(&path).unwrap(), &text);
        assert!(a.diagnostics.is_empty(), "{:?}", a.diagnostics);
    }

    #[test]
    fn geom_vec_has_no_diagnostics() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/src/stdlib/std/core/geom/vec.dk");
        let path = path.canonicalize().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let a = DkAnalysis::analyze(path_to_uri(&path).unwrap(), &text);
        assert!(a.diagnostics.is_empty(), "{:#?}", a.diagnostics);
    }

    #[test]
    fn geom_mat_has_no_diagnostics() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/src/stdlib/std/core/geom/mat.dk");
        let path = path.canonicalize().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let a = DkAnalysis::analyze(path_to_uri(&path).unwrap(), &text);
        assert!(a.diagnostics.is_empty(), "{:#?}", a.diagnostics);
    }

    #[test]
    fn code_expansion_shows_in_hover_and_code_action() {
        let src = "use std.core.assert.{ assert }\n\nmain :: fn() -> i32 {\n    x := 2\n    assert(x == 2, \"two\")\n    return x\n}\n";
        let a = analyze(src);
        let off = src.find("assert(x").unwrap() + 2;
        let h = a.hover(a.line_index.position(src, off)).expect("hover");
        let HoverContents::Markup(m) = h.contents else { panic!() };
        // (a comparison expands to the check that also says both sides)
        assert!(m.value.contains("Expands to") && m.value.contains("assertEq("), "{}", m.value);
        // A code action on the call opens the expansion; elsewhere there is none.
        let pos = a.line_index.position(src, off);
        let acts = a.code_actions(lsp_types::Range::new(pos, pos));
        assert!(acts.iter().any(|x| matches!(x, lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.contains("Show expansion"))));
        let other = a.line_index.position(src, src.find("return").unwrap());
        assert!(a.code_actions(lsp_types::Range::new(other, other)).is_empty());
    }

    #[test]
    fn rename_of_a_symbol_skips_shadowing_params_and_doc_links_are_included() {
        let dir = std::env::temp_dir().join(format!("dark_lsp_rename_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = "/// Doubles; see [`double`].\ndouble :: fn(x: i32) -> i32 = x * 2\n\ntriple :: fn(double: i32) -> i32 = double * 3\n";
        let a = DkAnalysis::analyze(path_to_uri(&dir.join("a.dk")).unwrap(), src);
        let pos = a.line_index.position(src, src.find("double ::").unwrap() + 1);
        let key = a.rename_key_at(pos).expect("project symbol");
        let edits = a.rename_edits_by_key(&key, "twice");
        // The doc link and the declaration; the parameter named `double` is a different symbol.
        assert_eq!(edits.len(), 2, "{edits:?}");
        assert!(edits.iter().all(|e| e.range.start.line < 2));
        // A parameter is not a project symbol.
        let param = a.line_index.position(src, src.find("(double:").unwrap() + 1);
        assert!(a.rename_key_at(param).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn misspelled_name_offers_did_you_mean_and_unimported_std_offers_import() {
        let src = "//! Demo.\n\nuse std.core.option.{ Option }\n\nmain :: fn() -> i32 {\n    count := 2i32\n    return coutn\n}\n";
        let a = analyze(src);
        let off = src.find("coutn").unwrap();
        let pos = a.line_index.position(src, off);
        let acts = a.code_actions(lsp_types::Range::new(pos, pos));
        let titles: Vec<String> = acts
            .iter()
            .filter_map(|x| match x { lsp_types::CodeActionOrCommand::CodeAction(c) => Some(c.title.clone()), _ => None })
            .collect();
        assert!(titles.iter().any(|t| t == "Change to `count`"), "{titles:?} diags={:?}", a.diagnostics.iter().map(|d| d.message.clone()).collect::<Vec<_>>());
        // An unimported library function (`info`): offered as an import that extends the use block.
        let src = "//! Demo.\n\nuse std.core.option.{ Option }\n\nmain :: fn() -> i32 {\n    x := info()\n    return 1i32\n}\n";
        let a = analyze(src);
        let pos = a.line_index.position(src, src.find("info()").unwrap());
        let acts = a.code_actions(lsp_types::Range::new(pos, pos));
        let import = acts.iter().find_map(|x| match x {
            lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.starts_with("Import `info`") => Some(c),
            _ => None,
        });
        let c = import.unwrap_or_else(|| panic!("no import fix; diags={:?}", a.diagnostics.iter().map(|d| d.message.clone()).collect::<Vec<_>>()));
        let edit = c.edit.as_ref().unwrap().changes.as_ref().unwrap().values().next().unwrap()[0].clone();
        assert_eq!(edit.new_text, "use std.core.compiler.{ info }\n");
        assert_eq!(edit.range.start.line, 3);
    }

    #[test]
    fn an_import_is_never_written_twice() {
        // a list over several lines gets the name inside it, not a second `use`
        let src = "use std.core.compiler.{\n    target,\n}\n\nmain :: fn() -> i32 {\n    x := info()\n    y := info()\n    return 1i32\n}\n";
        let a = analyze(src);
        let (from, to) = (src.find("info()").unwrap(), src.rfind("info()").unwrap());
        let acts = a.code_actions(lsp_types::Range::new(a.line_index.position(src, from), a.line_index.position(src, to)));
        let imports: Vec<_> = acts
            .iter()
            .filter_map(|x| match x {
                lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.starts_with("Import `info`") => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(imports.len(), 1, "one fix for the two uses");
        let edit = imports[0].edit.as_ref().unwrap().changes.as_ref().unwrap().values().next().unwrap()[0].clone();
        assert_eq!((edit.new_text.as_str(), edit.range.start.line), (" info", 1));
        // already imported in the text: nothing to write, whatever the analysis knows
        let a = analyze("use std.core.compiler.{ info }\n\nmain :: fn() -> i32 = 1i32\n");
        assert!(a.import_edit("std.core.compiler", "info").is_none());
        assert!(a.import_edit("std.core.other", "info").is_none());
        assert!(a.auto_import_items("info").iter().all(|i| i.label != "info"));
    }

    #[test]
    fn hover_says_what_a_trait_parameter_stands_for() {
        let src = "Test :: struct { a: i32 }\nOther :: struct { a: i32 }\n\n\
            Joins :: trait($With: type = Self) {\n    join :: fn(self, other: With) -> i32\n}\n\n\
            extend Test: Joins {\n    join :: fn(self, other: With) -> i32 = 1i32\n}\n\n\
            extend Other: Joins(i64) {\n    join :: fn(self, other: With) -> i32 = 2i32\n}\n";
        let a = analyze(src);
        let hover = |nth: usize| -> String {
            let at = src.match_indices("other: With").nth(nth).expect("a use").0 + "other: ".len();
            match a.hover(a.line_index.position(src, at)).expect("a hover").contents {
                lsp_types::HoverContents::Markup(m) => m.value,
                other => panic!("{other:?}"),
            }
        };
        assert!(hover(0).contains("$With: type = Self") && hover(0).contains("trait `Joins`"), "{}", hover(0));
        assert!(!hover(0).contains("Here"), "{}", hover(0));
        assert!(hover(1).contains("Here `With` is `Test`"), "{}", hover(1));
        assert!(hover(2).contains("Here `With` is `i64`"), "{}", hover(2));
    }

    #[test]
    fn completion_inside_an_extend_writes_the_missing_members() {
        let src = "Test :: struct { a: i32 }\n\nShape :: trait($Unit: type = i32) {\n    area :: fn(self) -> Unit\n    sides :: fn(self) -> i32\n    name :: fn(self) -> i32\n}\n\nextend Test: Shape {\n    name :: fn(self) -> i32 {\n        return 1i32\n    }\n    \n}\n";
        let a = analyze(src);
        let at = src.rfind("    \n}").unwrap() + 4;
        let items = a.completion(a.line_index.position(src, at));
        let get = |label: &str| items.iter().find(|i| i.label == label).and_then(|i| i.insert_text.clone());
        assert_eq!(get("area").as_deref(), Some("area :: fn(self) -> Unit {\n\t\n}"));
        assert!(get("sides").is_some() && get("name").is_none_or(|t| !t.contains("::")), "what is written isn't offered again");
        let all = get("implement all missing members").expect("all at once");
        assert!(all.contains("area ::") && all.contains("sides ::") && !all.contains("name ::"), "{all}");
        // a library trait: its parameter's name is written as the trait writes it, which an `extend` can use
        let std = "Test :: struct { a: i32 }\n\nextend Test: PartialEq {\n    \n}\n";
        let s = analyze(std);
        let items = s.completion(s.line_index.position(std, std.rfind("    \n}").unwrap() + 4));
        let eq = items.iter().find(|i| i.label == "eq").and_then(|i| i.insert_text.clone()).unwrap_or_default();
        assert!(eq.starts_with("eq :: fn(in self, other: in Rhs) -> bool {"), "{eq:?}");
        // not inside a member's body
        let inside = src.find("return 1i32").unwrap();
        assert!(a.completion(a.line_index.position(src, inside)).iter().all(|i| i.label != "implement all missing members"));
    }

    #[test]
    fn completion_offers_info_after_a_type_and_the_records_members_after_it() {
        let at = |line: &str| -> Vec<String> {
            let src = format!("Point :: struct {{ x: i32 }}\nf :: fn($T: type) -> i32 {{\n    a := {line}\n    return 1i32\n}}\n");
            let a = analyze(&src);
            let offset = src.find("\n    return").unwrap();
            a.completion(a.line_index.position(&src, offset)).into_iter().map(|i| i.label).collect()
        };
        for receiver in ["Point.", "Point.In", "T.", "i32."] {
            assert!(at(receiver).iter().any(|l| l == "Info"), "{receiver}: {:?}", at(receiver));
        }
        for receiver in ["Point.Info.", "T.Info."] {
            let members = at(receiver);
            assert!(["size", "kind", "flags", "satisfies"].iter().all(|m| members.iter().any(|l| l == m)), "{receiver}: {members:?}");
        }
        assert!(at("i32.Info.flags.").iter().any(|l| l == "needsDrop"));
    }

    /// The completion labels at `<|>` in `src`.
    fn labels_at(src: &str) -> Vec<String> {
        let offset = src.find("<|>").expect("a cursor");
        let src = src.replace("<|>", "");
        let a = analyze(&src);
        a.completion(a.line_index.position(&src, offset)).into_iter().map(|i| i.label).collect()
    }

    fn offers(src: &str, wanted: &[&str], unwanted: &[&str]) {
        let got = labels_at(src);
        let missing: Vec<_> = wanted.iter().filter(|w| !got.iter().any(|g| g == *w)).collect();
        let extra: Vec<_> = unwanted.iter().filter(|w| got.iter().any(|g| g == *w)).collect();
        assert!(missing.is_empty() && extra.is_empty(), "{src}\nmissing {missing:?}, unwanted {extra:?}, of {got:?}");
    }

    #[test]
    fn completion_after_a_value_offers_the_functions_that_take_it_first() {
        const H: &str = "P :: struct { x: i32 }\nadd :: fn(a: i32, b: i32) -> i32 = a + b\n\
            shift :: fn(p: P, d: i32) -> P = .{ x = p.x + d }\nnone :: fn() -> i32 = 0\n";
        let body = |line: &str| format!("{H}main :: fn() {{\n    n: i32 = 1\n    p := P.{{ x = 1 }}\n    {line}\n}}\n");
        // its own methods too (`to` is a general `extend`), and not what takes something else or nothing
        offers(&body("n.<|>"), &["add", "to"], &["shift", "none"]);
        offers(&body("p.<|>"), &["x", "shift"], &["add"]);
        offers(&body("p.shift(1).<|>"), &["x", "shift"], &[]);
        offers(&body("p.x.<|>"), &["add"], &["shift"]);
        offers(&body("add(n.<|>, 1)"), &["add"], &[]);
        // `x` is the first argument of the signature shown
        let src = body("r := n.add(<|>)");
        let offset = src.find("<|>").unwrap();
        let src = src.replace("<|>", "");
        let a = analyze(&src);
        let help = a.signature_help(a.line_index.position(&src, offset)).expect("signature help");
        assert_eq!(help.signatures[0].parameters.as_ref().map(Vec::len), Some(1), "{help:?}");
    }

    #[test]
    fn completion_where_a_type_is_written_offers_types() {
        const H: &str = "P :: struct { x: i32 }\nhelper :: fn() -> i32 = 1\n";
        for line in ["f :: fn(a: <|>) {}\n", "f :: fn() -> <|>\n", "Q :: struct {\n    f: <|>\n}\n", "f :: fn(a: Option(<|>)) {}\n"] {
            offers(&format!("{H}{line}"), &["P", "i32"], &["helper", "return"]);
        }
        offers(&format!("{H}main :: fn() {{\n    x := <|>\n}}\n"), &["helper", "P"], &[]);
        offers("f :: fn(a: std.core.<|>) {}\n", &["option"], &[]);
    }

    #[test]
    fn completion_knows_the_types_in_code_that_is_checked_only_when_expanded() {
        let reflect = |inner: &str| {
            format!(
                "f :: fn($T: type) {{\n    #match T.Info.detail {{\n        .some(d) => {{\n            #match d.* {{\n                \
                 .record(r) => {{\n                    {inner}\n                }}\n                _ => {{}}\n            }}\n        }}\n        \
                 .none => {{}}\n    }}\n}}\n"
            )
        };
        offers(&reflect("r.<|>"), &["members"], &[]);
        offers(&reflect("#for m in r.members {\n    m.<|>\n}"), &["name", "offset", "ident"], &[]);
        offers(
            "use std.core.syntax.{ Code }\nP :: struct { x: i32 }\nm :: fn() -> Code {\n    return #code {\n        p := P.{ x = 1 }\n        p.<|>\n    }\n}\n",
            &["x"],
            &[],
        );
    }

    #[test]
    fn completion_names_the_compilers_own_things() {
        offers("@compiler(<|>)\nf :: fn() -> i32\n", &["Fmt.Writer", "Target.buildInfo"], &["return"]);
        offers("@compiler(Fmt.<|>)\nf :: fn() -> i32\n", &["Writer", "debugFields"], &[]);
        offers("builtin :: use @compiler(builtin)\nf :: fn() -> i32 = builtin.<|>\n", &["integer", "node"], &[]);
        offers("builtin :: use @compiler(builtin)\nf :: fn() -> i32 = builtin.integer.<|>\n", &["make"], &["node"]);
        offers("main :: fn() {\n    #ir.<|>\n}\n", &["strict"], &["wrap"]);
        offers("main :: fn() {\n    #<|>\n}\n", &["match", "for", "ir"], &[]);
    }

    #[test]
    fn non_exhaustive_match_offers_missing_arms_and_wildcard() {
        let src = "Color :: enum { red, green, blue }\n\nname :: fn(c: Color) -> i32 {\n    return match c {\n        .red => 1\n    }\n}\n";
        let a = analyze(src);
        let pos = a.line_index.position(src, src.find("match c").unwrap());
        let acts = a.code_actions(lsp_types::Range::new(pos, pos));
        let edits = |title: &str| -> Vec<lsp_types::TextEdit> {
            acts.iter()
                .find_map(|x| match x {
                    lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.starts_with(title) => {
                        c.edit.as_ref().unwrap().changes.as_ref().unwrap().values().next().cloned()
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing action {title}; diags={:?}", a.diagnostics.iter().map(|d| d.message.clone()).collect::<Vec<_>>()))
        };
        let e = edits("Add missing match arms");
        // Comma after the previous last arm, then one arm per missing variant, indented like `.red`.
        assert_eq!(e[0].new_text, ",");
        assert!(e[1].new_text.contains("        .green => panic(") && e[1].new_text.contains("        .blue => panic("), "{e:?}");
        assert!(!e[1].new_text.contains("_ =>"), "help text wildcard must not leak into missing arms: {e:?}");
        assert_eq!(e[1].range.start.line, 5);
        assert!(edits("Add wildcard arm")[1].new_text.contains("_ => panic("));

        // Payload variants get `(_, ...)` wildcards, and cursor inside an arm still triggers the action.
        let src_payload = "Shape :: enum { circle(f32), rect(f32, f32), empty }\n\narea :: fn(s: Shape) -> f32 {\n    return match s {\n        .empty => 0.0\n    }\n}\n";
        let ap = analyze(src_payload);
        let inside_arm = ap.line_index.position(src_payload, src_payload.find(".empty").unwrap());
        let acts_p = ap.code_actions(lsp_types::Range::new(inside_arm, inside_arm));
        let add_p = acts_p
            .iter()
            .find_map(|x| match x {
                lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.starts_with("Add missing match arm") => {
                    c.edit.as_ref().unwrap().changes.as_ref().unwrap().values().next().cloned()
                }
                _ => None,
            })
            .expect("match action from inside arm");
        let inserted: String = add_p.iter().map(|e| e.new_text.as_str()).collect();
        assert!(inserted.contains(".circle(_) => panic(") && inserted.contains(".rect(_, _) => panic("), "{add_p:?}");
    }

    #[test]
    fn trait_extend_offers_implement_missing_members_code_action() {
        let src = "Greeter :: trait {\n    greet :: fn(in self) -> i32\n    tag :: fn(in self, n: i32) -> i32\n}\n\nPerson :: struct { id: i32 }\n\nextend Person: Greeter {\n}\n";
        let a = analyze(src);
        let pos = a.line_index.position(src, src.find("Greeter {").unwrap());
        let acts = a.code_actions(lsp_types::Range::new(pos, pos));
        let action = acts
            .iter()
            .find_map(|x| match x {
                lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.contains("Implement missing") => Some(c),
                _ => None,
            })
            .unwrap_or_else(|| panic!("expected trait code action, got: {acts:?}"));
        let edits = action.edit.as_ref().unwrap().changes.as_ref().unwrap().values().next().unwrap();
        let text: String = edits.iter().map(|e| e.new_text.as_str()).collect();
        assert!(text.contains("greet :: fn(") && text.contains("tag :: fn("), "{text}");
        assert!(text.contains("panic(\"not yet implemented\")"), "{text}");

        // Single-line empty `extend Person: Greeter {}` expands cleanly across lines.
        let src2 = "Greeter :: trait {\n    greet :: fn(in self) -> i32\n}\n\nPerson :: struct { id: i32 }\n\nextend Person: Greeter {}\n";
        let a2 = analyze(src2);
        let pos2 = a2.line_index.position(src2, src2.find("extend Person").unwrap());
        let acts2 = a2.code_actions(lsp_types::Range::new(pos2, pos2));
        let action2 = acts2
            .iter()
            .find_map(|x| match x {
                lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.contains("Implement missing") => Some(c),
                _ => None,
            })
            .expect("single-line trait code action");
        let edits2 = action2.edit.as_ref().unwrap().changes.as_ref().unwrap().values().next().unwrap();
        assert!(edits2[0].new_text.contains("\n    greet :: fn("), "{edits2:?}");
    }

    #[test]
    fn unused_variables_warn_conservatively_and_offer_an_underscore_fix() {
        let src = "main :: fn() -> i32 {\n    unused := 1i32\n    _kept := 2i32\n    used := 3i32\n    return used\n}\n";
        let a = analyze(src);
        let warns: Vec<_> = a.diagnostics.iter().filter(|d| d.message.starts_with("unused variable")).collect();
        assert_eq!(warns.len(), 1, "{:?}", a.diagnostics);
        assert!(warns[0].message.contains("`unused`"));
        assert_eq!(warns[0].severity, Some(lsp_types::DiagnosticSeverity::WARNING));
        let acts = a.code_actions(warns[0].range);
        assert!(acts.iter().any(|x| matches!(x, lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.contains("underscore"))));
        // A name used only inside a string interpolation counts as used.
        let src = "main :: fn() -> i32 {\n    n := 1i32\n    s := \"v={n}\"\n    return 0i32\n}\n";
        let a = analyze(src);
        assert!(!a.diagnostics.iter().any(|d| d.message.contains("`n`")), "{:?}", a.diagnostics);
    }

    /// Typing leaves the file broken at every keystroke: no feature may panic on any prefix of a real program.
    #[test]
    fn features_survive_every_prefix_of_a_program() {
        let full = include_str!("../tests/fixtures/prefix_program.dk");
        let mut panics = Vec::new();
        for end in (1..=full.len()).step_by(7).chain([full.len()]) {
            if !full.is_char_boundary(end) {
                continue;
            }
            let src = &full[..end];
            let r = std::panic::catch_unwind(|| {
                let a = analyze(src);
                let pos = a.line_index.position(src, src.len());
                let _ = a.hover(pos);
                let _ = a.completion(pos);
                let _ = a.signature_help(pos);
                let _ = a.goto_definition(pos);
                let _ = a.references(pos, true);
                let _ = a.implementations(pos);
                let _ = a.selection_range(pos);
                let _ = a.code_actions(lsp_types::Range::new(pos, pos));
                // a selection of the last few characters exercises the refactorings on half-written code
                let mut sel = src.len().saturating_sub(12);
                while !src.is_char_boundary(sel) {
                    sel += 1;
                }
                let _ = a.code_actions(lsp_types::Range::new(a.line_index.position(src, sel), pos));
                let _ = a.rename(pos, "renamed");
            });
            if r.is_err() {
                panics.push(end);
            }
        }
        assert!(panics.is_empty(), "panicked on prefixes ending at bytes {panics:?}");
    }

    #[test]
    fn references_and_rename_work_for_fields_and_variants() {
        let dir = std::env::temp_dir().join(format!("dark_lsp_member_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = "Color :: enum { red, green }\n\nP :: struct {\n    x: i64,\n    y: i64,\n}\n\nextend P {\n    sum :: fn(self) -> i64 = self.x + self.y\n}\n\nmain :: fn() -> i64 {\n    p := P.{ x = 1, y = 2 }\n    c: Color = .red\n    if c == .green { return 0 }\n    return p.x + p.sum()\n}\n";
        let a = DkAnalysis::analyze(path_to_uri(&dir.join("m.dk")).unwrap(), src);
        let at = |needle: &str, d: usize| a.line_index.position(src, src.find(needle).unwrap() + d);
        // Field `x`: declaration, `self.x`, the literal's `x =`, and `p.x`.
        let refs = a.references(at("x: i64", 0), true).expect("field references");
        assert_eq!(refs.len(), 4, "{refs:?}");
        let key = a.rename_key_at(at("p.x", 2)).expect("field is renamable");
        assert_eq!(key.member.as_deref(), Some("x"));
        assert_eq!(a.rename_edits_by_key(&key, "px").len(), 4);
        // `y` is a different field and stays out of `x`'s occurrences.
        assert_eq!(a.references(at("y: i64", 0), true).unwrap().len(), 3);
        // Variant `red`: declaration and `.red`.
        assert_eq!(a.references(at("red,", 0), true).expect("variant references").len(), 2);
        let key = a.rename_key_at(at(".red", 1)).expect("variant is renamable");
        assert_eq!(a.rename_edits_by_key(&key, "crimson").len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_local_decided_per_instance_shows_its_written_type_not_the_internal_placeholder() {
        let src = "Holder :: struct($T: type) {\n    len: i64,\n}\n\nextend Holder($T) {\n    new :: fn() -> Self = .{ len = 0 }\n\n    make :: fn(n: i64) -> Self {\n        v := Self.new()\n        v.len = n\n        return v\n    }\n}\n";
        let a = analyze(src);
        assert!(
            !a.diagnostics.iter().any(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR)),
            "{:?}",
            a.diagnostics
        );
        let all = lsp_types::Range::new(lsp_types::Position::new(0, 0), a.line_index.position(src, src.len()));
        let hints: Vec<String> = a
            .inlay_hints(all)
            .into_iter()
            .map(|h| match h.label { lsp_types::InlayHintLabel::String(s) => s, _ => String::new() })
            .collect();
        assert!(hints.iter().any(|h| h == ": Self"), "{hints:?}");
        assert!(!hints.iter().any(|h| h.contains("known per instance")), "{hints:?}");
        let off = src.find("v := Self.new()").unwrap();
        let h = a.hover(a.line_index.position(src, off)).expect("hover on v");
        let lsp_types::HoverContents::Markup(m) = h.contents else { panic!() };
        assert!(m.value.contains("(local) v: Self") && !m.value.contains("known per instance"), "{}", m.value);
    }

    #[test]
    fn members_of_a_local_decided_per_instance_complete_and_navigate() {
        let src = "Holder :: struct($T: type) {\n    len: i32,\n}\n\nextend Holder($T) {\n    new :: fn() -> Self = .{ len = 0 }\n    bump :: fn(inout self) {\n        self.len += 1\n    }\n\n    make :: fn(n: i32) -> Self {\n        v := Self.new()\n        v.len = n\n        v.bump()\n        return v\n    }\n}\n";
        let a = analyze(src);
        // go to definition on `len` / `bump` lands on the field / method declaration
        let def_line = |needle: &str, d: usize| -> u32 {
            let off = src.find(needle).unwrap() + d;
            match a.goto_definition(a.line_index.position(src, off)) {
                Some(lsp_types::GotoDefinitionResponse::Scalar(l)) => l.range.start.line,
                other => panic!("no definition for {needle}: {other:?}"),
            }
        };
        assert_eq!(def_line("v.len = n", 2), 1, "field `len` is declared on line 2");
        assert_eq!(def_line("v.bump()", 2), 6, "method `bump` is declared on line 7");
        // completion after `v.` lists the field and the methods
        let src2 = src.replace("v.len = n\n", "v.\n");
        let b = analyze(&src2);
        let off = src2.find("v.\n").unwrap() + 2;
        let labels: Vec<String> = b.completion(b.line_index.position(&src2, off)).into_iter().map(|i| i.label).collect();
        assert!(labels.iter().any(|l| l == "len") && labels.iter().any(|l| l == "bump"), "{labels:?}");
        // hover shows the field's declaration
        let off = src.find("v.len = n").unwrap() + 2;
        let h = a.hover(a.line_index.position(src, off)).expect("hover on v.len");
        let lsp_types::HoverContents::Markup(m) = h.contents else { panic!() };
        assert!(m.value.contains("len: i32"), "{}", m.value);
    }

    #[test]
    fn deferred_locals_keep_their_members_through_aliases_literals_and_fields() {
        let src = "Holder :: struct($T: type) {\n    len: i32,\n}\n\nextend Holder($T) {\n    new :: fn() -> Self = .{ len = 0 }\n    bump :: fn(inout self) {\n        self.len += 1\n    }\n\n    make :: fn(n: i32) -> Self {\n        a := Self.new()\n        b := a\n        c := (b)\n        c.len = n\n        d := Self.{ len = 1 }\n        d.bump()\n        e := d\n        e.len = n\n        return c\n    }\n}\n";
        let a = analyze(src);
        assert!(!a.diagnostics.iter().any(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR)), "{:?}", a.diagnostics);
        let def_line = |needle: &str, d: usize| -> u32 {
            let off = src.find(needle).unwrap() + d;
            match a.goto_definition(a.line_index.position(src, off)) {
                Some(lsp_types::GotoDefinitionResponse::Scalar(l)) => l.range.start.line,
                other => panic!("no definition for {needle}: {other:?}"),
            }
        };
        // `c` is an alias of an alias of `Self.new()`; `d` a `Self.{ .. }` literal; `e` an alias of `d`.
        assert_eq!(def_line("c.len = n", 2), 1);
        assert_eq!(def_line("d.bump()", 2), 6);
        assert_eq!(def_line("e.len = n", 2), 1);
        // completion through an alias lists the members, and hints show the written type
        let src2 = src.replace("c.len = n\n", "c.\n");
        let b = analyze(&src2);
        let off = src2.find("c.\n").unwrap() + 2;
        let labels: Vec<String> = b.completion(b.line_index.position(&src2, off)).into_iter().map(|i| i.label).collect();
        assert!(labels.iter().any(|l| l == "len") && labels.iter().any(|l| l == "bump"), "{labels:?}");
        let all = lsp_types::Range::new(lsp_types::Position::new(0, 0), a.line_index.position(src, src.len()));
        let hints: Vec<String> = a
            .inlay_hints(all)
            .into_iter()
            .map(|h| match h.label { lsp_types::InlayHintLabel::String(s) => s, _ => String::new() })
            .collect();
        assert_eq!(hints.iter().filter(|h| *h == ": Self").count(), 5, "{hints:?}");
        // an initializer that mentions its own name must not recurse forever
        let weird = "Holder :: struct($T: type) { len: i32 }\nextend Holder($T) {\n    f :: fn() -> Self {\n        v := Self.new()\n        v := v.len\n        return v\n    }\n}\n";
        let w = analyze(weird);
        let _ = w.completion(w.line_index.position(weird, weird.find("v.len").unwrap() + 2));
    }

    /// Applies the first quick fix titled `title` under `d` to `text` (the edits for `uri`), returning the new text.
    fn apply_fix(a: &DkAnalysis, text: &str, uri: &lsp_types::Uri, title_prefix: &str) -> String {
        let err = a
            .diagnostics
            .iter()
            .find(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR) && {
                a.code_actions(d.range).iter().any(|x| matches!(x, lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.starts_with(title_prefix)))
            })
            .unwrap_or_else(|| panic!("no diagnostic offers `{title_prefix}`: {:?}", a.diagnostics.iter().map(|d| d.message.clone()).collect::<Vec<_>>()));
        let action = a
            .code_actions(err.range)
            .into_iter()
            .find_map(|x| match x {
                lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.starts_with(title_prefix) => Some(c),
                _ => None,
            })
            .unwrap();
        let mut edits = action.edit.unwrap().changes.unwrap().remove(uri).expect("edit for the file");
        edits.sort_by_key(|e| std::cmp::Reverse((e.range.start.line, e.range.start.character)));
        let li = LineIndex::new(text);
        let mut out = text.to_owned();
        for e in edits {
            let (s, en) = (li.offset(text, e.range.start), li.offset(text, e.range.end));
            out.replace_range(s..en, &e.new_text);
        }
        out
    }

    #[test]
    fn quick_fixes_for_missing_argument_method_typo_literal_type_and_private_member() {
        let dir = std::env::temp_dir().join(format!("dark_lsp_fixes_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lib = "Box :: struct {\n    shown: i32,\n    @private(file)\n    secret: i32,\n}\n\nextend Box {\n    new :: fn() -> Box = .{ shown = 1, secret = 2 }\n    size :: fn(self) -> i32 = self.shown\n}\n";
        std::fs::write(dir.join("lib.dk"), lib).unwrap();
        let uri = path_to_uri(&dir.join("main.dk")).unwrap();
        let errors = |a: &DkAnalysis| -> Vec<String> {
            a.diagnostics
                .iter()
                .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
                .map(|d| d.message.clone())
                .collect()
        };
        let head = "use .lib.{ Box }\n\nadd :: fn(a: i32, b: i32, scale: f64) -> i32 = a + b\n\nmain :: fn() -> i32 {\n";

        // missing arguments: one fix per missing parameter, typed placeholders
        let mut src = format!("{head}    x := add(1)\n    return 0\n}}\n");
        for _ in 0..2 {
            let a = DkAnalysis::analyze(uri.clone(), &src);
            src = apply_fix(&a, &src, &uri, "Add missing argument");
        }
        assert!(src.contains("add(1, 0, 0.0)"), "{src}");
        assert!(errors(&DkAnalysis::analyze(uri.clone(), &src)).is_empty(), "{src}");

        // misspelled method
        let src = format!("{head}    p := Box.new()\n    z := p.sizee()\n    return z\n}}\n");
        let fixed = apply_fix(&DkAnalysis::analyze(uri.clone(), &src), &src, &uri, "Change to `.size`");
        assert!(fixed.contains("p.size()"), "{fixed}");
        assert!(errors(&DkAnalysis::analyze(uri.clone(), &fixed)).is_empty(), "{fixed}");

        // a local initialised with an unsuffixed literal where `i32` is expected
        let src = format!("{head}    cnt := 2\n    return add(cnt, 1, 1.0)\n}}\n");
        let fixed = apply_fix(&DkAnalysis::analyze(uri.clone(), &src), &src, &uri, "Make `cnt`");
        assert!(fixed.contains("cnt := 2i32"), "{fixed}");
        assert!(errors(&DkAnalysis::analyze(uri.clone(), &fixed)).is_empty(), "{fixed}");

        // a private field: the edit removes the attribute in the declaring file
        let src = format!("{head}    p := Box.new()\n    return p.secret\n}}\n");
        let a = DkAnalysis::analyze(uri.clone(), &src);
        let lib_uri = path_to_uri(&dir.join("lib.dk")).unwrap();
        let fixed_lib = apply_fix(&a, lib, &lib_uri, "Make `secret` public");
        assert!(!fixed_lib.contains("@private"), "{fixed_lib}");
        std::fs::write(dir.join("lib.dk"), &fixed_lib).unwrap();
        assert!(errors(&DkAnalysis::analyze(uri.clone(), &src)).is_empty(), "private error remains");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn code_lenses_run_main_run_examples_and_count_references() {
        let src = "/// Adds.\n///\n/// ```dark\n/// assert(add(1, 2) == 3)\n/// ```\nadd :: fn(a: i32, b: i32) -> i32 = a + b\n\nShape :: trait {\n    area :: fn(self) -> i32\n}\n\n_hidden :: fn() = ()\n\nmain :: fn() -> i32 {\n    return add(1, 2)\n}\n";
        let a = analyze(src);
        let lenses = a.code_lenses();
        let titled = |line: u32| -> Vec<String> {
            lenses
                .iter()
                .filter(|l| l.range.start.line == line)
                .map(|l| l.command.as_ref().map_or_else(|| format!("lazy:{}", l.data.as_ref().unwrap()["kind"].as_str().unwrap()), |c| c.title.clone()))
                .collect()
        };
        // `add` (line 6): examples to run, and a lazily counted reference lens.
        assert_eq!(titled(5), ["▶ Run examples", "lazy:references"]);
        // the trait gets references and implementations; `_hidden` gets nothing.
        assert_eq!(titled(7), ["lazy:references", "lazy:implementations"]);
        assert!(titled(11).is_empty());
        // `main` can be run.
        assert_eq!(titled(13), ["▶ Run", "lazy:references"]);
        let run = lenses.iter().find_map(|l| l.command.as_ref().filter(|c| c.command == "dark.run")).unwrap();
        assert_eq!(run.arguments.as_ref().unwrap()[1], "main");
        // a `main` that takes parameters tells the client what to ask for
        let with_params = analyze("main :: fn(x: i64, y: i64) -> i64 = x + y\n");
        let run = with_params
            .code_lenses()
            .into_iter()
            .find_map(|l| l.command.filter(|c| c.command == "dark.run"))
            .unwrap();
        assert_eq!(run.arguments.as_ref().unwrap()[2], serde_json::json!(["x: i64", "y: i64"]));
        // finishing a lazy lens gives it a count title and the command that shows them
        let lazy = lenses.iter().find(|l| l.command.is_none()).unwrap().clone();
        let (kind, pos) = DkAnalysis::lens_position(&lazy).unwrap();
        let done = a.finish_lens(lazy, &kind, 2, pos);
        assert_eq!(done.command.as_ref().unwrap().title, "2 references");
        assert_eq!(done.command.as_ref().unwrap().command, "dark.showReferences");
    }

    /// The `title_prefix` refactoring offered for `selection` (a substring of `src`), if any, applied to `src`.
    fn refactor(src: &str, selection: &str, title_prefix: &str) -> Option<String> {
        let a = analyze(src);
        let start = src.find(selection).unwrap_or_else(|| panic!("`{selection}` not in source"));
        let range = lsp_types::Range::new(a.line_index.position(src, start), a.line_index.position(src, start + selection.len()));
        let action = a.code_actions(range).into_iter().find_map(|x| match x {
            lsp_types::CodeActionOrCommand::CodeAction(c) if c.title.starts_with(title_prefix) => Some(c),
            _ => None,
        })?;
        let mut edits = action.edit?.changes?.remove(&a.uri)?;
        edits.sort_by_key(|e| std::cmp::Reverse((e.range.start.line, e.range.start.character)));
        let li = LineIndex::new(src);
        let mut out = src.to_owned();
        for e in edits {
            out.replace_range(li.offset(src, e.range.start)..li.offset(src, e.range.end), &e.new_text);
        }
        Some(out)
    }

    fn error_count(src: &str) -> usize {
        analyze(src).diagnostics.iter().filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR)).count()
    }

    #[test]
    fn extract_variable_hoists_the_selection_only_where_that_is_safe() {
        let head = "add :: fn(a: i64, b: i64) -> i64 = a + b\n\nmain :: fn(x: i64) -> i64 {\n";
        // a call inside a larger expression
        let src = format!("{head}    y := add(x, 2) * 3\n    return y\n}}\n");
        let out = refactor(&src, "add(x, 2)", "Extract into variable").expect("offered");
        assert!(out.contains("    add2 := add(x, 2)\n    y := add2 * 3\n"), "{out}");
        assert_eq!(error_count(&out), 0, "{out}");
        // an all-literal expression keeps the type it has in context (it would default to isize alone)
        let src = format!("{head}    return 2 * 3 + x\n}}\n");
        let out = refactor(&src, "2 * 3", "Extract into variable").expect("offered");
        assert!(out.contains("value: i64 = 2 * 3\n    return value + x"), "{out}");
        assert_eq!(error_count(&out), 0, "{out}");
        // never out of the right side of `&&` (conditionally evaluated), a `while` condition, or a match arm
        let src = format!("{head}    if x > 0 && add(x, 1) > 2 {{\n        return 1\n    }}\n    return 0\n}}\n");
        assert!(refactor(&src, "add(x, 1) > 2", "Extract into variable").is_none());
        let src = format!("{head}    while add(x, 1) > 2 {{\n        return 1\n    }}\n    return 0\n}}\n");
        assert!(refactor(&src, "add(x, 1) > 2", "Extract into variable").is_none());
        // the left side of `&&` is always evaluated: fine
        let src = format!("{head}    if add(x, 1) > 2 && x > 0 {{\n        return 1\n    }}\n    return 0\n}}\n");
        assert!(refactor(&src, "add(x, 1) > 2", "Extract into variable").is_some());
    }

    #[test]
    fn inline_variable_replaces_uses_and_refuses_when_it_could_change_behaviour() {
        let head = "add :: fn(a: i64, b: i64) -> i64 = a + b\n\nmain :: fn(x: i64) -> i64 {\n";
        // a call used once, in the next statement
        let src = format!("{head}    y := add(x, 2)\n    return y * 3\n}}\n");
        let out = refactor(&src, "y * 3", "Inline variable").expect("offered");
        assert!(out.contains("    return add(x, 2) * 3\n") && !out.contains("y :="), "{out}");
        assert_eq!(error_count(&out), 0, "{out}");
        // a binary initializer is parenthesized where precedence matters
        let src = format!("{head}    y := x + 2\n    return y * 3\n}}\n");
        let out = refactor(&src, "y * 3", "Inline variable").expect("offered");
        assert!(out.contains("return (x + 2) * 3"), "{out}");
        assert_eq!(error_count(&out), 0, "{out}");
        // a pure initializer can be inlined into several uses
        let src = format!("{head}    y := x\n    return y * y\n}}\n");
        let out = refactor(&src, "y * y", "Inline variable").expect("offered");
        assert!(out.contains("return x * x"), "{out}");
        // never when the variable is assigned, or a call would be evaluated twice
        let src = format!("{head}    y := 1\n    y = 2\n    return y\n}}\n");
        assert!(refactor(&src, "return y", "Inline variable").is_none());
        let src = format!("{head}    y := add(x, 1)\n    return y * y\n}}\n");
        assert!(refactor(&src, "y * y", "Inline variable").is_none());
    }

    #[test]
    fn extract_function_takes_captures_as_parameters_and_refuses_what_escapes() {
        let head = "add :: fn(a: i64, b: i64) -> i64 = a + b\n\nemit :: fn(v: i64) {\n}\n\nmain :: fn(x: i64) -> i64 {\n";
        // an expression: captures `x`, returns what it computes
        let src = format!("{head}    return add(x, 2) * 3\n}}\n");
        let out = refactor(&src, "add(x, 2) * 3", "Extract into function").expect("offered");
        assert!(out.contains("return extracted(x)") && out.contains("extracted :: fn(x: i64) -> i64 = add(x, 2) * 3"), "{out}");
        assert_eq!(error_count(&out), 0, "{out}");
        // whole statements that leave nothing behind
        let src = format!("{head}    emit(x)\n    emit(x + 1)\n    return x\n}}\n");
        let out = refactor(&src, "emit(x)\n    emit(x + 1)", "Extract into function").expect("offered");
        assert!(out.contains("    extracted(x)\n    return x") && out.contains("extracted :: fn(x: i64) {\n    emit(x)\n    emit(x + 1)\n}"), "{out}");
        assert_eq!(error_count(&out), 0, "{out}");
        // a local used after the selection, a `return` inside it, and assignment to a capture all refuse
        let src = format!("{head}    a := x + 1\n    b := a * 2\n    return b\n}}\n");
        assert!(refactor(&src, "a := x + 1\n    b := a * 2", "Extract into function").is_none());
        let src = format!("{head}    if x > 0 {{\n        return 1\n    }}\n    return 0\n}}\n");
        assert!(refactor(&src, "if x > 0 {\n        return 1\n    }", "Extract into function").is_none());
        let src = format!("{head}    n := 1\n    n = n + 1\n    return n\n}}\n");
        assert!(refactor(&src, "n = n + 1", "Extract into function").is_none());
    }

    #[test]
    fn call_hierarchy_lists_callers_and_callees_including_methods() {
        let dir = std::env::temp_dir().join(format!("dark_lsp_calls_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = "helper :: fn(x: i64) -> i64 = x + 1\n\ntwice :: fn(x: i64) -> i64 {\n    return helper(helper(x))\n}\n\nCounter :: struct { n: i64 }\n\nextend Counter {\n    bump :: fn(self) -> i64 = helper(self.n)\n    both :: fn(self) -> i64 = self.bump() + twice(self.n)\n}\n";
        let uri = path_to_uri(&dir.join("a.dk")).unwrap();
        let a = DkAnalysis::analyze(uri.clone(), src);
        let at = |needle: &str, d: usize| a.line_index.position(src, src.find(needle).unwrap() + d);
        let names = |calls: Vec<lsp_types::CallHierarchyIncomingCall>| -> Vec<(String, usize)> {
            let mut v: Vec<_> = calls.into_iter().map(|c| (c.from.name, c.from_ranges.len())).collect();
            v.sort();
            v
        };
        // prepare on the declaration and on a method call
        let root = a.prepare_call_hierarchy(at("helper ::", 1)).expect("prepare")[0].clone();
        assert_eq!(root.name, "helper");
        let key = crate::frontend_calls::key_from_item(&root).expect("key").1;
        // `twice` calls it twice, `bump` once; `both` does not call it directly
        assert_eq!(names(a.incoming_calls_in_file(&key, &uri)), [("Counter.bump".to_owned(), 1), ("twice".to_owned(), 2)]);
        let method = a.prepare_call_hierarchy(at("self.bump()", 6)).expect("method")[0].clone();
        assert_eq!((method.name.as_str(), method.kind), ("Counter.bump", lsp_types::SymbolKind::METHOD));
        // outgoing: what `both` calls, grouped by callee
        let both = a.prepare_call_hierarchy(at("both ::", 1)).expect("prepare both")[0].clone();
        let mut out: Vec<String> = a.outgoing_calls_at(both.selection_range.start, &uri).into_iter().map(|c| c.to.name).collect();
        out.sort();
        assert_eq!(out, ["Counter.bump", "twice"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn project_files_resolve_nested_modules_and_the_workspace_root() {
        let _lock = crate::project::ROOTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!("dark_lsp_proj_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        };
        write("helper.dk", "help :: fn() -> i64 = 1\n");
        write("util/strings.dk", "shout :: fn(x: i64) -> i64 = x * 2\n");
        write("util/math.dk", "use .strings.{ shout }\n\nloud :: fn(x: i64) -> i64 = shout(shout(x))\n");
        write("util/uses_root.dk", "use app.helper.{ help }\nuse .strings.{ shout }\n\nboth :: fn() -> i64 = help() + shout(1)\n");
        let main = "use .util.strings.{ shout }\nuse .util.math.{ loud }\nuse .helper.{ help }\n\nmain :: fn() -> i64 {\n    return shout(1) + loud(2) + help()\n}\n";
        write("main.dk", main);
        let errors = |rel: &str| -> Vec<String> {
            let path = root.join(rel);
            let text = std::fs::read_to_string(&path).unwrap();
            let a = DkAnalysis::analyze(path_to_uri(&path).unwrap(), &text);
            a.diagnostics
                .iter()
                .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
                .map(|d| d.message.clone())
                .collect()
        };
        crate::project::set_workspace_roots(Vec::new());
        crate::project::invalidate_scan();
        // modules in subfolders resolve from the project's top, and a sibling in the same folder from inside it
        assert!(errors("main.dk").is_empty(), "{:?}", errors("main.dk"));
        assert!(errors("util/math.dk").is_empty());
        // reaching the root from a subfolder needs to know the root: the package-qualified form works once it does
        assert!(!errors("util/uses_root.dk").is_empty(), "without a workspace the root is unknown");
        crate::project::set_workspace_roots(vec![root.clone()]);
        crate::project::invalidate_scan();
        assert!(errors("util/uses_root.dk").is_empty(), "{:?}", errors("util/uses_root.dk"));
        crate::project::set_workspace_roots(Vec::new());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn analysis_is_send_so_it_can_run_off_the_main_loop() {
        fn assert_send<T: Send>() {}
        assert_send::<DkAnalysis>();
    }

    #[test]
    fn c_interop_import_hover_definition_and_completion() {
        let dir = std::env::temp_dir().join(format!("dark_lsp_interop_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("calc.h"), "#pragma once\n/* adds */\nint calc_add(int a, int b);\n").unwrap();
        let src = "k :: use @c(\"calc.h\", strip = [\"calc_\"])\n\nmain :: fn() -> i32 {\n    return unsafe { k.add(1, 2) }\n}\n";
        let uri = path_to_uri(&dir.join("main.dk")).unwrap();
        let a = DkAnalysis::analyze(uri, src);
        let hover_md = |needle: &str, delta: usize| -> String {
            let off = src.find(needle).unwrap() + delta;
            let h = a.hover(a.line_index.position(src, off)).expect(needle);
            let HoverContents::Markup(m) = h.contents else { panic!() };
            m.value
        };
        // Alias, header string, option key and imported function all explain the import.
        assert!(hover_md("k ::", 0).contains("C import"));
        assert!(hover_md("\"calc.h\"", 2).contains("calc.h"));
        assert!(hover_md("strip", 0).contains("prefixes"));
        let f = hover_md("k.add", 2);
        assert!(f.contains("Imported from `calc.h`"), "{f}");
        assert!(!f.contains("__c_import"), "{f}");
        // Go-to-definition lands in the real header, on the C declaration.
        let off = src.find("k.add").unwrap() + 2;
        let Some(GotoDefinitionResponse::Scalar(loc)) = a.goto_definition(a.line_index.position(src, off)) else {
            panic!("definition");
        };
        assert!(loc.uri.as_str().ends_with("calc.h"));
        assert_eq!(loc.range.start.line, 2);
        // Member completion on the alias lists the stripped names.
        let off = src.find("k.add").unwrap() + 2;
        let items = a.completion(a.line_index.position(src, off));
        assert!(items.iter().any(|i| i.label == "add"), "{:?}", items.iter().map(|i| &i.label).collect::<Vec<_>>());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hover_resolves_fields_variants_and_params() {
        let src = "\
/// A point.
Point :: struct {
    /// x coord
    x: i32,
    y: i32,
}

Color :: enum { red, green }

add :: fn(a: i32, b: i32) -> i32 = a + b

main :: fn() {
    p := Point.{ x = 1, y = 2 }
    q := p.x
    c: Color = .red
}
";
        let a = analyze(src);
        assert!(a.diagnostics.iter().all(|d| d.severity != Some(lsp_types::DiagnosticSeverity::ERROR)), "{:?}", a.diagnostics);
        let hover_md = |needle: &str, delta: usize| -> String {
            let off = src.find(needle).unwrap() + delta;
            let h = a.hover(a.line_index.position(src, off)).expect(needle);
            let HoverContents::Markup(m) = h.contents else { panic!() };
            m.value
        };
        // Field use, field init, and field declaration all show the documented field.
        for (needle, d) in [("p.x", 2), ("x = 1", 0), ("x: i32", 0)] {
            let md = hover_md(needle, d);
            assert!(md.contains("x: i32") && md.contains("x coord"), "{needle}: {md}");
        }
        // Implicit variant.
        assert!(hover_md(".red", 1).contains("red"));
        // Annotated params show no bogus `Type:` line; type names show no `Type:` line.
        assert!(!hover_md("a + b", 0).contains("Type:"));
        assert!(!hover_md("Color = ", 0).contains("Type:"));
        // Go-to-definition on a field use lands on the declaration.
        let off = src.find("p.x").unwrap() + 2;
        let Some(GotoDefinitionResponse::Scalar(loc)) =
            a.goto_definition(a.line_index.position(src, off))
        else {
            panic!("definition");
        };
        assert_eq!(loc.range.start.line, 3);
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

    #[test]
    fn lsp_reads_build_dk_dependencies_and_add_syntax_preludes() {
        let base = std::env::temp_dir().join(format!("dark_lsp_pkg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dsl = base.join("dsl");
        let app = base.join("app");
        std::fs::create_dir_all(&dsl).unwrap();
        std::fs::create_dir_all(&app).unwrap();

        std::fs::write(
            dsl.join("pkg.dk"),
            r#"
b :: use std.build
setup :: fn(p: inout b.Package) {
    p.addSyntax("syntax.dk", prelude = true)
    p.addDir(".")
}
"#,
        )
        .unwrap();
        std::fs::write(
            dsl.join("syntax.dk"),
            r#"
unless :: fn.syntax(unless, c: .expr, body: .block) -> stmt {
    return #code {
        if !(#insert(c)) {
            #insert(body)
        }
    }
}
"#,
        )
        .unwrap();
        std::fs::write(
            dsl.join("lib.dk"),
            r#"
/// Computes the answer.
compute :: fn(x: i64) -> i64 = x + 1
"#,
        )
        .unwrap();
        std::fs::write(
            app.join("build.dk"),
            r#"
b :: use std.build
build :: fn(w: inout b.Workspace) {
    w.package(path = ".", entry = "main.dk")
    _ = w.dependency("dsl", .path("../dsl"))
    w.plugin(b.plugin.check)
}
"#,
        )
        .unwrap();
        let main_src = r#"use dsl.{ compute }

main :: fn() {
    v := compute(41)
    unless v != 42 {
        _ = v
    }
}
"#;
        let main_path = app.join("main.dk");
        std::fs::write(&main_path, main_src).unwrap();

        let uri = path_to_uri(&main_path).unwrap();
        let lib_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../frontend/src/stdlib");
        let snap = dark_lang_driver::inspect_workspace_for_file(&main_path, &lib_dir.to_string_lossy())
            .expect("inspect_workspace_for_file failed")
            .expect("expected workspace snapshot");
        assert_eq!(snap.deps.len(), 1, "expected 1 dep in snapshot, got: {snap:?}");
        let analysis = DkAnalysis::analyze_with_options(
            uri,
            main_src,
            Some(&lib_dir),
            &FastMap::default(),
        );
        assert!(
            analysis.diagnostics.is_empty(),
            "expected zero LSP diagnostics with build.dk dep + addSyntax prelude, got: {:?}",
            analysis.diagnostics
        );

        // Hover on `compute` inside `v := compute(41)` resolves across package boundary
        let call_off = main_src.find("compute(41)").unwrap() + 2;
        let hover = analysis
            .hover(analysis.line_index.position(main_src, call_off))
            .expect("expected hover on imported dep function `compute`");
        let HoverContents::Markup(md) = hover.contents else {
            panic!("expected markdown hover");
        };
        assert!(
            md.value.contains("compute") && md.value.contains("i64"),
            "unexpected hover on dep function:\n{}",
            md.value
        );

        // Go-to-definition jumps into `dsl/lib.dk`
        let def = analysis
            .goto_definition(analysis.line_index.position(main_src, call_off))
            .expect("expected goto-definition on `compute`");
        let def_uri = match def {
            GotoDefinitionResponse::Scalar(loc) => loc.uri,
            GotoDefinitionResponse::Array(locs) => locs[0].uri.clone(),
            GotoDefinitionResponse::Link(links) => links[0].target_uri.clone(),
        };
        assert!(
            def_uri.as_str().ends_with("dsl/lib.dk"),
            "expected goto-definition to jump to dsl/lib.dk, got: {}",
            def_uri.as_str()
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}

/// Mounts a project's `build.dk` / `pkg.dk` snapshot (dependencies, `addSyntax` files, preludes,
/// defines, and C include dirs) into `frontend` for LSP semantic analysis.
fn apply_workspace_snapshot(
    frontend: &mut Frontend,
    app_pkg: dark_lang_frontend::ids::PackageId,
    snap: &dark_lang_driver::WorkspaceSnapshot,
    open_buffers: &FastMap<Uri, String>,
    file_uris: &mut FastMap<FileId, Uri>,
) {
    use dark_lang_frontend::comptime::value::CtValue;

    for (k, v) in &snap.defines {
        frontend.define(k, CtValue::Bytes(v.as_bytes().into()));
    }
    for inc in &snap.c_include_dirs {
        if inc.is_dir() {
            dark_lang_clang_import::add_default_search_dir(inc);
        }
    }

    let read_live_or_disk = |path: &Path| -> Option<(String, Option<Uri>)> {
        let u = path_to_uri(path);
        let content = u
            .as_ref()
            .and_then(|uri| open_buffers.get(uri).cloned())
            .or_else(|| std::fs::read_to_string(path).ok())?;
        Some((content, u))
    };

    // Register root `addSyntax` files.
    for (file_rel, mod_name, prelude) in &snap.syntax_files {
        let full = snap.root.join(file_rel);
        let virtual_rel = if mod_name.is_empty() {
            file_rel.replace('\\', "/")
        } else {
            let mut p = mod_name.replace('.', "/");
            if !p.ends_with(".dk") {
                p.push_str(".dk");
            }
            p
        };
        let existing = frontend
            .session
            .sources
            .files_of(app_pkg)
            .find(|&f| frontend.session.sources.get(f).text.id() == virtual_rel);
        if let Some(fid) = existing {
            frontend.add_syntax_file(fid, *prelude);
        } else if let Some((content, u)) = read_live_or_disk(&full) {
            let fid = frontend.add_file(app_pkg, &virtual_rel, content);
            frontend.add_syntax_file(fid, *prelude);
            if let Some(u) = u {
                file_uris.insert(fid, u);
            }
        }
    }

    // Mount root `addFile` and `addModule` entries if not already present.
    for (file_rel, mod_name) in &snap.extra_files {
        let full = snap.root.join(file_rel);
        let virtual_rel = if mod_name.is_empty() {
            file_rel.replace('\\', "/")
        } else {
            let mut p = mod_name.replace('.', "/");
            if !p.ends_with(".dk") {
                p.push_str(".dk");
            }
            p
        };
        let already = frontend
            .session
            .sources
            .files_of(app_pkg)
            .any(|f| frontend.session.sources.get(f).text.id() == virtual_rel);
        if !already && let Some((content, u)) = read_live_or_disk(&full) {
            let fid = frontend.add_file(app_pkg, &virtual_rel, content);
            if let Some(u) = u {
                file_uris.insert(fid, u);
            }
        }
    }

    let mut dep_preludes: Vec<String> = Vec::new();
    for dep in &snap.deps {
        let dep_pkg = frontend.add_package(&dep.name);
        for p in &dep.preludes {
            if !dep_preludes.contains(p) {
                dep_preludes.push(p.clone());
            }
        }
        for (k, v) in &dep.defines {
            frontend.define(k, CtValue::Bytes(v.as_bytes().into()));
        }
        for inc in &dep.c_include_dirs {
            if inc.is_dir() {
                dark_lang_clang_import::add_default_search_dir(inc);
            }
        }

        let mut mounted_syntax = std::collections::HashSet::new();
        for (file_rel, mod_name, prelude) in &dep.syntax_files {
            let full = dep.dir.join(file_rel);
            let virtual_rel = if mod_name.is_empty() {
                file_rel.replace('\\', "/")
            } else {
                let mut p = mod_name.replace('.', "/");
                if !p.ends_with(".dk") {
                    p.push_str(".dk");
                }
                p
            };
            if let Some((content, u)) = read_live_or_disk(&full) {
                let fid = frontend.add_file(dep_pkg, &virtual_rel, content);
                frontend.add_syntax_file(fid, *prelude && dep.trusted);
                if let Some(u) = u {
                    file_uris.insert(fid, u);
                }
                mounted_syntax.insert(virtual_rel);
            }
        }

        let has_explicit = !dep.dirs.is_empty() || !dep.files.is_empty() || !dep.sources.is_empty();
        if has_explicit {
            for (dir_rel, mount_name) in &dep.dirs {
                let dir_path = if dir_rel == "." || dir_rel.is_empty() {
                    dep.dir.clone()
                } else {
                    dep.dir.join(dir_rel)
                };
                let mut found = Vec::new();
                collect_dk_files_recursive(&dir_path, "", &mut found);
                for (rel, abs) in found {
                    if matches!(rel.as_str(), "build.dk" | "pkg.dk") {
                        continue;
                    }
                    let virtual_rel = if mount_name.is_empty() {
                        rel
                    } else {
                        format!("{}/{rel}", mount_name.replace('.', "/"))
                    };
                    if mounted_syntax.contains(&virtual_rel) {
                        continue;
                    }
                    if let Some((content, u)) = read_live_or_disk(&abs) {
                        let fid = frontend.add_file(dep_pkg, &virtual_rel, content);
                        if let Some(u) = u {
                            file_uris.insert(fid, u);
                        }
                    }
                }
            }
            for (file_rel, mod_name) in &dep.files {
                let full = dep.dir.join(file_rel);
                let virtual_rel = if mod_name.is_empty() {
                    file_rel.replace('\\', "/")
                } else {
                    let mut p = mod_name.replace('.', "/");
                    if !p.ends_with(".dk") {
                        p.push_str(".dk");
                    }
                    p
                };
                if mounted_syntax.contains(&virtual_rel) {
                    continue;
                }
                if let Some((content, u)) = read_live_or_disk(&full) {
                    let fid = frontend.add_file(dep_pkg, &virtual_rel, content);
                    if let Some(u) = u {
                        file_uris.insert(fid, u);
                    }
                }
            }
            for (mod_name, src_text) in &dep.sources {
                let mut virtual_rel = mod_name.replace('.', "/");
                if !virtual_rel.ends_with(".dk") {
                    virtual_rel.push_str(".dk");
                }
                let _ = frontend.add_file(dep_pkg, &virtual_rel, src_text.clone());
            }
        } else {
            let has_root_dk = std::fs::read_dir(&dep.dir)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .any(|ent| {
                    let name = ent.file_name().to_string_lossy().into_owned();
                    ent.path().is_file()
                        && name.ends_with(".dk")
                        && !matches!(name.as_str(), "build.dk" | "pkg.dk")
                });
            let src_root = if !has_root_dk && dep.dir.join("src").is_dir() {
                dep.dir.join("src")
            } else {
                dep.dir.clone()
            };
            let mut found = Vec::new();
            collect_dk_files_recursive(&src_root, "", &mut found);
            for (rel, abs) in found {
                if matches!(rel.as_str(), "build.dk" | "pkg.dk") || mounted_syntax.contains(&rel) {
                    continue;
                }
                if let Some((content, u)) = read_live_or_disk(&abs) {
                    let fid = frontend.add_file(dep_pkg, &rel, content);
                    if let Some(u) = u {
                        file_uris.insert(fid, u);
                    }
                }
            }
        }
    }

    // Apply effective preludes (`std` + deps + root overrides).
    let mut effective: Vec<String> = Vec::new();
    let mut push_unique = |p: &str| {
        if !effective.iter().any(|e| e == p) {
            effective.push(p.to_owned());
        }
    };
    if !snap.preludes_cleared {
        for p in &snap.std_preludes {
            push_unique(p);
        }
        for p in &dep_preludes {
            push_unique(p);
        }
    }
    for p in &snap.added_preludes {
        push_unique(p);
    }
    effective.retain(|p| !snap.removed_preludes.contains(p));
    frontend.session.workspace.preludes = Some(effective);
}


/// The text of a caught panic.
pub(crate) fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic".to_owned())
}
