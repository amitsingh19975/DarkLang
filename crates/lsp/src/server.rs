//! Main synchronous LSP event loop over `lsp_server::Connection`.

use std::{
    collections::VecDeque,
    error::Error,
    str::FromStr,
    sync::Arc,
};

use dark_lang_adt::map::{FastMap, FastSet};

use lsp_server::{Connection, ErrorCode, Message, Notification, Request, RequestId, Response};
use lsp_types::{
    ApplyWorkspaceEditParams, CodeActionProviderCapability, CompletionOptions,
    ExecuteCommandOptions, FoldingRangeProviderCapability, HoverProviderCapability,
    InitializeParams, MessageType, OneOf, PublishDiagnosticsParams, Range, RenameOptions,
    SemanticTokensFullOptions, SemanticTokensOptions, SemanticTokensResult,
    SemanticTokensServerCapabilities, ServerCapabilities, ShowMessageParams, SignatureHelpOptions,
    TextDocumentSyncCapability, TextDocumentSyncKind, TextDocumentSyncOptions,
    TextDocumentSyncSaveOptions, TextEdit, TypeDefinitionProviderCapability, Uri, WorkspaceEdit,
    WorkspaceSymbolResponse,
    notification::{
        DidChangeConfiguration, DidChangeTextDocument, DidCloseTextDocument, DidOpenTextDocument,
        DidSaveTextDocument, Notification as _, PublishDiagnostics, ShowMessage,
    },
    request::{
        ApplyWorkspaceEdit, CodeActionRequest, Completion, DocumentHighlightRequest,
        DocumentSymbolRequest, ExecuteCommand, FoldingRangeRequest, Formatting, GotoDefinition,
        GotoTypeDefinition, HoverRequest, InlayHintRequest, PrepareRenameRequest, References,
        Rename, Request as _, ResolveCompletionItem, SemanticTokensFullRequest,
        SignatureHelpRequest, WillSaveWaitUntil, WorkspaceSymbolRequest,
    },
};
use serde_json::Value;

use crate::{
    analysis::{Analysis, AnalysisConfig, shared_context},
    document::{DocumentStore, apply_content_changes},
    frontend_doc::{DkAnalysis, is_dk_uri},
    handlers::{
        self,
        code_actions::{CMD_AUDIT_OWNERSHIP, CMD_EXPLAIN_OWNERSHIP, CMD_FORMAT_CANONICAL},
    },
    workspace::{WorkspaceIndex, uri_to_path},
};

/// Returns the LSP [`ServerCapabilities`] advertised by `dark-lsp`.
pub fn server_capabilities() -> ServerCapabilities {
    ServerCapabilities {
        text_document_sync: Some(TextDocumentSyncCapability::Options(
            TextDocumentSyncOptions {
                open_close: Some(true),
                change: Some(TextDocumentSyncKind::INCREMENTAL),
                will_save_wait_until: Some(true),
                save: Some(TextDocumentSyncSaveOptions::Supported(true)),
                ..Default::default()
            },
        )),
        hover_provider: Some(HoverProviderCapability::Simple(true)),
        definition_provider: Some(OneOf::Left(true)),
        type_definition_provider: Some(TypeDefinitionProviderCapability::Simple(true)),
        implementation_provider: Some(lsp_types::ImplementationProviderCapability::Simple(true)),
        code_lens_provider: Some(lsp_types::CodeLensOptions { resolve_provider: Some(true) }),
        call_hierarchy_provider: Some(lsp_types::CallHierarchyServerCapability::Simple(true)),
        selection_range_provider: Some(lsp_types::SelectionRangeProviderCapability::Simple(true)),
        references_provider: Some(OneOf::Left(true)),
        document_highlight_provider: Some(OneOf::Left(true)),
        document_symbol_provider: Some(OneOf::Left(true)),
        workspace_symbol_provider: Some(OneOf::Left(true)),
        semantic_tokens_provider: Some(
            SemanticTokensServerCapabilities::SemanticTokensOptions(SemanticTokensOptions {
                legend: handlers::semantic_tokens::legend(),
                full: Some(SemanticTokensFullOptions::Bool(true)),
                ..Default::default()
            }),
        ),
        folding_range_provider: Some(FoldingRangeProviderCapability::Simple(true)),
        completion_provider: Some(CompletionOptions {
            resolve_provider: Some(true),
            trigger_characters: Some(vec![
                ".".into(),
                "%".into(),
                "^".into(),
                "@".into(),
                "#".into(),
                "!".into(),
                "$".into(),
                ":".into(),
                "{".into(),
                ",".into(),
            ]),
            ..Default::default()
        }),
        rename_provider: Some(OneOf::Right(RenameOptions {
            prepare_provider: Some(true),
            work_done_progress_options: Default::default(),
        })),
        inlay_hint_provider: Some(OneOf::Left(true)),
        signature_help_provider: Some(SignatureHelpOptions {
            trigger_characters: Some(vec!["(".into(), ",".into(), "<".into()]),
            ..Default::default()
        }),
        code_action_provider: Some(CodeActionProviderCapability::Simple(true)),
        document_formatting_provider: Some(OneOf::Left(true)),
        execute_command_provider: Some(ExecuteCommandOptions {
            commands: vec![
                CMD_EXPLAIN_OWNERSHIP.to_owned(),
                CMD_AUDIT_OWNERSHIP.to_owned(),
                CMD_FORMAT_CANONICAL.to_owned(),
                crate::frontend_expand::CMD_SHOW_EXPANSION.to_owned(),
            ],
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Runs the LSP server over an established `lsp_server::Connection` (stdio or in-memory for tests).
pub fn run_connection(conn: &Connection) -> Result<(), Box<dyn Error + Send + Sync>> {
    let caps = serde_json::to_value(server_capabilities())?;
    let init_params_val = conn.initialize(caps)?;
    let init_params: InitializeParams = serde_json::from_value(init_params_val)?;

    let mut server = Server::new(init_params);
    server.register_watchers(conn);
    server.main_loop(conn)
}

struct DkDocState {
    version: i32,
    text: String,
    analysis: Arc<DkAnalysis>,
}

/// A finished background analysis of a `.dk` document (see [`Server::spawn_dk_analysis`]).
struct DkAnalysisDone {
    uri: Uri,
    version: i32,
    analysis: Arc<DkAnalysis>,
}

/// Whether `text` pulls in a foreign language through `use @c(...)` / `@cpp` / `@objc` / `@swift` /
/// `@python`. Those run clang (seconds for system headers), so they analyze off the main loop.
fn has_interop_import(text: &str) -> bool {
    ["@c(", "@cpp(", "@objc(", "@swift(", "@python(", "@py("]
        .iter()
        .any(|p| text.contains(p))
}

/// `text` with every interop import attribute renamed to an unknown one of the same length, so a
/// placeholder analysis (positions intact) can be built without invoking clang.
fn neutralize_interop_imports(text: &str) -> String {
    let mut out = text.to_owned();
    for name in ["cpp", "objc", "swift", "python", "py", "c"] {
        out = out.replace(&format!("@{name}("), &format!("@{}(", "x".repeat(name.len())));
    }
    out
}

pub struct Server {
    ctx: Arc<dark_lang_dil::parser::ir::context::Context>,
    docs: DocumentStore,
    dk_docs: FastMap<Uri, DkDocState>,
    workspace: Arc<WorkspaceIndex>,
    config: AnalysisConfig,
    dk_lib_dir: Option<std::path::PathBuf>,
    snippet_support: bool,
    pending: VecDeque<Message>,
    next_server_req_id: i32,
    /// Document versions whose background analysis has not landed yet.
    inflight: FastMap<Uri, i32>,
    done_tx: crossbeam_channel::Sender<DkAnalysisDone>,
    done_rx: crossbeam_channel::Receiver<DkAnalysisDone>,
    /// Requests the client cancelled (`$/cancelRequest`) before the server got to them.
    cancelled: FastSet<RequestId>,
    /// The client can watch files for us (`workspace/didChangeWatchedFiles` via dynamic registration).
    watch_files: bool,
    /// The client supports `workspace/codeLens/refresh` server-to-client requests.
    code_lens_refresh: bool,
    /// The client shows `$/progress` for tokens the server creates.
    progress_supported: bool,
    progress_active: bool,
    /// Automatically format `.dk` / `.dil` documents on save via `textDocument/willSaveWaitUntil` (default `true`).
    format_on_save: bool,
    /// Optional server-configured max column width for formatting (`maxCols` / `maxWidth`).
    format_max_width: Option<usize>,
}

impl Server {
    #[allow(deprecated)]
    fn new(init: InitializeParams) -> Self {
        let ctx = shared_context();
        let workspace = Arc::new(WorkspaceIndex::new());

        // Collect workspace roots and index `.dil` / `.dilm` files in the background using the
        // shared `Context` so startup is instantaneous and zero dialect setup is duplicated.
        let mut roots = Vec::new();
        if let Some(folders) = init.workspace_folders {
            for f in folders {
                if let Some(p) = uri_to_path(&f.uri) {
                    roots.push(p);
                }
            }
        } else if let Some(uri) = init.root_uri {
            if let Some(p) = uri_to_path(&uri) {
                roots.push(p);
            }
        }

        // Project files are discovered under the workspace folder that contains each open document.
        crate::project::set_workspace_roots(roots.clone());

        if !roots.is_empty() {
            let ws = workspace.clone();
            let bg_ctx = ctx.clone();
            std::thread::spawn(move || {
                for root in roots {
                    ws.scan_root_with_context(&root, bg_ctx.clone());
                }
            });
        }

        let mut config = AnalysisConfig::default();
        let mut dk_lib_dir: Option<std::path::PathBuf> = None;
        let mut format_on_save = true;
        let mut format_max_width: Option<usize> = None;
        if let Some(opts) = init.initialization_options {
            apply_config_json(&mut config, &opts);
            dk_lib_dir = lib_dir_from_json(&opts);
            if let Some(fos) = format_on_save_from_json(&opts) {
                format_on_save = fos;
            }
            if let Some(mw) = format_max_width_from_json(&opts) {
                format_max_width = Some(mw);
            }
        }

        let snippet_support = init
            .capabilities
            .text_document
            .as_ref()
            .and_then(|td| td.completion.as_ref())
            .and_then(|c| c.completion_item.as_ref())
            .and_then(|ci| ci.snippet_support)
            .unwrap_or(false);

        let watch_files = init
            .capabilities
            .workspace
            .as_ref()
            .and_then(|w| w.did_change_watched_files.as_ref())
            .and_then(|d| d.dynamic_registration)
            .unwrap_or(false);
        let code_lens_refresh = init
            .capabilities
            .workspace
            .as_ref()
            .and_then(|w| w.code_lens.as_ref())
            .and_then(|c| c.refresh_support)
            .unwrap_or(false);
        let progress_supported = init
            .capabilities
            .window
            .as_ref()
            .and_then(|w| w.work_done_progress)
            .unwrap_or(false);
        let (done_tx, done_rx) = crossbeam_channel::unbounded();
        Self {
            cancelled: FastSet::default(),
            watch_files,
            code_lens_refresh,
            progress_supported,
            progress_active: false,
            format_on_save,
            format_max_width,
            inflight: FastMap::default(),
            done_tx,
            done_rx,
            ctx,
            docs: DocumentStore::new(),
            dk_docs: FastMap::default(),
            workspace,
            config,
            dk_lib_dir,
            snippet_support,
            pending: VecDeque::new(),
            next_server_req_id: 1,
        }
    }

    fn analyze_dk(&self, uri: &Uri, text: &str) -> Arc<DkAnalysis> {
        let mut buffers: FastMap<Uri, String> = FastMap::default();
        for (u, s) in &self.dk_docs {
            if u != uri {
                buffers.insert(u.clone(), s.text.clone());
            }
        }
        Arc::new(DkAnalysis::analyze_with_options(
            uri.clone(),
            text,
            self.dk_lib_dir.as_deref(),
            &buffers,
        ))
    }

    /// Edits renaming `key` in every other project file (open buffer or disk text), each file analyzed on its
    /// own because name resolution is per file. Library (`std`) files are never touched.
    fn rename_in_other_files(
        &self,
        analysis: &DkAnalysis,
        current: &Uri,
        key: &crate::frontend_rename::RenameKey,
        new_name: &str,
    ) -> Vec<(Uri, Vec<TextEdit>)> {
        let session = &analysis.frontend.session;
        let mut out = Vec::new();
        for (fid, other) in &analysis.file_uris {
            let sf = session.sources.get(*fid);
            if other == current || session.sources.package_name(sf.package) == "std" {
                continue;
            }
            let Some(text) = self
                .dk_docs
                .get(other)
                .map(|d| d.text.clone())
                .or_else(|| uri_to_path(other).and_then(|p| std::fs::read_to_string(p).ok()))
            else {
                continue;
            };
            // Cheap pre-filter: a file that never mentions the name cannot use it.
            if !text.contains(key.member.as_deref().unwrap_or(&key.name)) {
                continue;
            }
            let mut buffers: FastMap<Uri, String> = FastMap::default();
            for (u, d) in &self.dk_docs {
                if u != other {
                    buffers.insert(u.clone(), d.text.clone());
                }
            }
            let a = DkAnalysis::analyze_with_options(other.clone(), &text, self.dk_lib_dir.as_deref(), &buffers);
            let edits = a.rename_edits_by_key(key, new_name);
            if !edits.is_empty() {
                out.push((other.clone(), edits));
            }
        }
        out
    }

    /// The analysis of `uri`: the open document's, or one built from its text on disk.
    fn analysis_for(&self, uri: &Uri) -> Option<Arc<DkAnalysis>> {
        if let Some(d) = self.dk_docs.get(uri) {
            return Some(d.analysis.clone());
        }
        let text = uri_to_path(uri).and_then(|p| std::fs::read_to_string(p).ok())?;
        let buffers: FastMap<Uri, String> = self.dk_docs.iter().map(|(u, d)| (u.clone(), d.text.clone())).collect();
        Some(Arc::new(DkAnalysis::analyze_with_options(uri.clone(), &text, self.dk_lib_dir.as_deref(), &buffers)))
    }

    /// Who calls the item's function: this project's files, each analyzed on its own (as rename does).
    fn incoming_calls(&self, item: &lsp_types::CallHierarchyItem) -> Option<Vec<lsp_types::CallHierarchyIncomingCall>> {
        let (origin, key) = crate::frontend_calls::key_from_item(item)?;
        let analysis = self.analysis_for(&origin)?;
        let mut out = analysis.incoming_calls_in_file(&key, &origin);
        let session = &analysis.frontend.session;
        for (fid, other) in &analysis.file_uris {
            let sf = session.sources.get(*fid);
            if *other == origin || session.sources.package_name(sf.package) == "std" {
                continue;
            }
            let Some(text) = self
                .dk_docs
                .get(other)
                .map(|d| d.text.clone())
                .or_else(|| uri_to_path(other).and_then(|p| std::fs::read_to_string(p).ok()))
            else {
                continue;
            };
            // A file that never mentions the name cannot call it.
            if !text.contains(&key.name) {
                continue;
            }
            if let Some(a) = self.analysis_for(other) {
                out.extend(a.incoming_calls_in_file(&key, &origin));
            }
        }
        Some(out)
    }

    /// What the item's function calls, read from the file that declares it.
    fn outgoing_calls(&self, item: &lsp_types::CallHierarchyItem) -> Option<Vec<lsp_types::CallHierarchyOutgoingCall>> {
        let origin = crate::frontend_calls::origin_of_item(item)?;
        let analysis = self.analysis_for(&item.uri)?;
        Some(analysis.outgoing_calls_at(item.selection_range.start, &origin))
    }

    /// Counts the references / implementations a lens stands for. References are counted across the project's
    /// other files too (each analyzed only if it mentions the name), as rename does.
    fn resolve_code_lens(&self, lens: lsp_types::CodeLens) -> Option<lsp_types::CodeLens> {
        let (kind, pos) = DkAnalysis::lens_position(&lens)?;
        let uri: Uri = lens.data.as_ref()?.get("uri")?.as_str()?.parse().ok()?;
        let analysis = self.dk_docs.get(&uri)?.analysis.clone();
        let count = if kind == "implementations" {
            analysis.implementations(pos).map_or(0, |v| v.len())
        } else if let Some(key) = analysis.rename_key_at(pos) {
            // Every occurrence in this file and the others, minus the declaration itself.
            let here = analysis.rename_edits_by_key(&key, "_").len();
            let elsewhere: usize = self
                .rename_in_other_files(&analysis, &uri, &key, "_")
                .iter()
                .map(|(_, e)| e.len())
                .sum();
            (here + elsewhere).saturating_sub(1)
        } else {
            analysis.references(pos, false).map_or(0, |v| v.len())
        };
        Some(analysis.finish_lens(lens, &kind, count, pos))
    }

    /// Asks the client to tell us when any `.dk` file changes on disk (created, deleted, saved elsewhere).
    fn register_watchers(&mut self, conn: &Connection) {
        if !self.watch_files {
            return;
        }
        let params = lsp_types::RegistrationParams {
            registrations: vec![lsp_types::Registration {
                id: "dark-watch-dk".to_owned(),
                method: "workspace/didChangeWatchedFiles".to_owned(),
                register_options: Some(serde_json::json!({ "watchers": [{ "globPattern": "**/*.dk" }] })),
            }],
        };
        let id = RequestId::from(self.next_server_req_id);
        self.next_server_req_id += 1;
        let _ = conn.sender.send(Message::Request(Request::new(
            id,
            "client/registerCapability".to_owned(),
            serde_json::to_value(params).unwrap_or(Value::Null),
        )));
    }

    /// Asks the client to re-fetch code lenses so positions never go stale after edits or reloads.
    fn request_code_lens_refresh(&mut self, conn: &Connection) {
        if !self.code_lens_refresh {
            return;
        }
        let id = RequestId::from(self.next_server_req_id);
        self.next_server_req_id += 1;
        let _ = conn.sender.send(Message::Request(Request::new(
            id,
            "workspace/codeLens/refresh".to_owned(),
            Value::Null,
        )));
    }

    /// Re-analyzes every open `.dk` document except `except` and republishes its diagnostics: another project
    /// file changed, and what an open file imports from it may have changed with it.
    fn refresh_open_docs(&mut self, conn: &Connection, except: Option<&Uri>) {
        let uris: Vec<Uri> = self.dk_docs.keys().filter(|u| Some(*u) != except).cloned().collect();
        let mut updated = false;
        for uri in uris {
            let Some((text, version)) = self.dk_docs.get(&uri).map(|s| (s.text.clone(), s.version)) else { continue };
            if has_interop_import(&text) {
                self.spawn_dk_analysis(conn, uri, text, version);
                continue;
            }
            let analysis = self.analyze_dk(&uri, &text);
            let diags = analysis.diagnostics.clone();
            if let Some(state) = self.dk_docs.get_mut(&uri) {
                state.analysis = analysis;
                updated = true;
            }
            let _ = publish_diagnostics(conn, uri, Some(version), diags);
        }
        if updated {
            self.request_code_lens_refresh(conn);
        }
    }

    /// Shows "Dark: importing foreign headers" in the editor while background analyses run.
    fn begin_progress(&mut self, conn: &Connection) {
        if !self.progress_supported || self.progress_active {
            return;
        }
        self.progress_active = true;
        let token = lsp_types::NumberOrString::String("dark-analysis".to_owned());
        let id = RequestId::from(self.next_server_req_id);
        self.next_server_req_id += 1;
        let _ = conn.sender.send(Message::Request(Request::new(
            id,
            "window/workDoneProgress/create".to_owned(),
            serde_json::to_value(lsp_types::WorkDoneProgressCreateParams { token: token.clone() }).unwrap_or(Value::Null),
        )));
        let begin = lsp_types::ProgressParams {
            token,
            value: lsp_types::ProgressParamsValue::WorkDone(lsp_types::WorkDoneProgress::Begin(
                lsp_types::WorkDoneProgressBegin {
                    title: "Dark".to_owned(),
                    message: Some("importing foreign headers".to_owned()),
                    cancellable: Some(false),
                    percentage: None,
                },
            )),
        };
        let _ = conn.sender.send(Message::Notification(Notification::new(
            "$/progress".to_owned(),
            serde_json::to_value(begin).unwrap_or(Value::Null),
        )));
    }

    fn end_progress(&mut self, conn: &Connection) {
        if !self.progress_active {
            return;
        }
        self.progress_active = false;
        let end = lsp_types::ProgressParams {
            token: lsp_types::NumberOrString::String("dark-analysis".to_owned()),
            value: lsp_types::ProgressParamsValue::WorkDone(lsp_types::WorkDoneProgress::End(
                lsp_types::WorkDoneProgressEnd { message: None },
            )),
        };
        let _ = conn.sender.send(Message::Notification(Notification::new(
            "$/progress".to_owned(),
            serde_json::to_value(end).unwrap_or(Value::Null),
        )));
    }

    /// Notes a `$/cancelRequest` so the request it names is answered with `RequestCancelled` instead of being run.
    fn note_cancel(&mut self, params: Value) {
        let Ok(p) = serde_json::from_value::<lsp_types::CancelParams>(params) else { return };
        let id = match p.id {
            lsp_types::NumberOrString::Number(n) => RequestId::from(n),
            lsp_types::NumberOrString::String(s) => RequestId::from(s),
        };
        if self.cancelled.len() > 1024 {
            self.cancelled.clear();
        }
        self.cancelled.insert(id);
    }

    /// Placeholder analysis for a document whose foreign imports are still loading: built from the text
    /// with the imports neutralized (fast, no clang) but reporting the real text, so the editor can
    /// start working immediately.
    fn placeholder_dk(&self, uri: &Uri, text: &str) -> Arc<DkAnalysis> {
        let mut a = Arc::into_inner(self.analyze_dk(uri, &neutralize_interop_imports(text)))
            .expect("fresh analysis is uniquely owned");
        a.text = text.to_owned();
        a.provisional = true;
        Arc::new(a)
    }

    /// Analyzes `text` on a worker thread (clang import included) and hands the result back through
    /// `done_rx`; the main loop keeps answering requests from the previous analysis meanwhile.
    fn spawn_dk_analysis(&mut self, conn: &Connection, uri: Uri, text: String, version: i32) {
        self.inflight.insert(uri.clone(), version);
        self.begin_progress(conn);
        let mut buffers: FastMap<Uri, String> = FastMap::default();
        for (u, s) in &self.dk_docs {
            if *u != uri {
                buffers.insert(u.clone(), s.text.clone());
            }
        }
        let lib_dir = self.dk_lib_dir.clone();
        let tx = self.done_tx.clone();
        let spawned = std::thread::Builder::new()
            .name("dark-lsp-analysis".into())
            .stack_size(64 << 20)
            .spawn(move || {
                let analysis = Arc::new(DkAnalysis::analyze_with_options(
                    uri.clone(),
                    &text,
                    lib_dir.as_deref(),
                    &buffers,
                ));
                let _ = tx.send(DkAnalysisDone { uri, version, analysis });
            });
        if let Err(e) = spawned {
            eprintln!("dark-lsp: cannot start analysis thread: {e}");
        }
    }

    /// Installs a finished background analysis if its document has not changed since.
    fn install_done(&mut self, conn: &Connection, done: DkAnalysisDone) {
        if self.inflight.get(&done.uri) == Some(&done.version) {
            self.inflight.remove(&done.uri);
        }
        if self.inflight.is_empty() {
            self.end_progress(conn);
        }
        let Some(state) = self.dk_docs.get_mut(&done.uri) else {
            return;
        };
        if state.version != done.version {
            return;
        }
        let diags = done.analysis.diagnostics.clone();
        state.analysis = done.analysis;
        let (text, version) = (state.text.clone(), state.version);
        self.workspace.index_dk_text(&done.uri, &text);
        let _ = publish_diagnostics(conn, done.uri, Some(version), diags);
        self.request_code_lens_refresh(conn);
    }

    /// Blocks (bounded) until the in-flight analysis of the document's current text lands. Completion
    /// needs the analysis of what was just typed (`c.`), not the previous snapshot, so it waits for clang.
    fn await_current_analysis(&mut self, conn: &Connection, uri: &Uri) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while let Some(&v) = self.inflight.get(uri) {
            if self.dk_docs.get(uri).map(|s| s.version) != Some(v) {
                self.inflight.remove(uri);
                break;
            }
            match self.done_rx.recv_deadline(deadline) {
                Ok(done) => self.install_done(conn, done),
                Err(_) => break,
            }
        }
    }

    fn next_message(&mut self, conn: &Connection) -> Option<Message> {
        if let Some(msg) = self.pending.pop_front() {
            return Some(msg);
        }
        let done_rx = self.done_rx.clone();
        loop {
            crossbeam_channel::select! {
                recv(conn.receiver) -> msg => {
                    let msg = msg.ok()?;
                    // Look at what is already queued behind it: a cancel for a queued request is noticed before
                    // that request runs, so superseded hovers and completions are dropped, not computed.
                    while let Ok(next) = conn.receiver.try_recv() {
                        match next {
                            Message::Notification(n) if n.method == "$/cancelRequest" => self.note_cancel(n.params),
                            other => self.pending.push_back(other),
                        }
                    }
                    return Some(msg);
                }
                recv(done_rx) -> done => {
                    if let Ok(done) = done {
                        self.install_done(conn, done);
                    }
                }
            }
        }
    }

    fn main_loop(&mut self, conn: &Connection) -> Result<(), Box<dyn Error + Send + Sync>> {
        while let Some(msg) = self.next_message(conn) {
            match msg {
                Message::Request(req) => {
                    if conn.handle_shutdown(&req)? {
                        return Ok(());
                    }
                    if self.cancelled.remove(&req.id) {
                        conn.sender.send(Message::Response(Response::new_err(
                            req.id,
                            ErrorCode::RequestCanceled as i32,
                            "request cancelled by the client".to_owned(),
                        )))?;
                        continue;
                    }
                    let resp = self.handle_request(conn, req);
                    conn.sender.send(Message::Response(resp))?;
                }
                Message::Notification(notif) if notif.method == "$/cancelRequest" => self.note_cancel(notif.params),
                Message::Notification(notif) => {
                    let method = notif.method.clone();
                    let outcome =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.handle_notification(conn, notif)));
                    match outcome {
                        Ok(r) => r?,
                        Err(payload) => {
                            eprintln!("dark-lsp: `{method}` panicked: {}", crate::frontend_doc::panic_message(&payload));
                        }
                    }
                }
                Message::Response(_) => {
                    // Responses to server-initiated requests (e.g. `workspace/applyEdit`).
                }
            }
        }
        Ok(())
    }

    fn handle_notification(
        &mut self,
        conn: &Connection,
        notif: Notification,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        match notif.method.as_str() {
            DidOpenTextDocument::METHOD => {
                let params: lsp_types::DidOpenTextDocumentParams =
                    serde_json::from_value(notif.params)?;
                let uri = params.text_document.uri;
                let version = params.text_document.version;
                let text = params.text_document.text;
                if is_dk_uri(&uri) {
                    let background = has_interop_import(&text);
                    let analysis = if background {
                        self.placeholder_dk(&uri, &text)
                    } else {
                        self.analyze_dk(&uri, &text)
                    };
                    self.workspace.index_dk_text(&uri, &text);
                    // Placeholder diagnostics would be cascades of the missing import: wait for the real ones.
                    let diags = if background { Vec::new() } else { analysis.diagnostics.clone() };
                    if background {
                        self.spawn_dk_analysis(conn, uri.clone(), text.clone(), version);
                    }
                    self.dk_docs.insert(
                        uri.clone(),
                        DkDocState {
                            version,
                            text,
                            analysis,
                        },
                    );
                    publish_diagnostics(conn, uri, Some(version), diags)?;
                } else {
                    let analysis = Arc::new(Analysis::analyze_with_context(
                        uri.clone(),
                        &text,
                        self.ctx.clone(),
                        self.config,
                    ));
                    self.workspace.index_analysis(&analysis);
                    self.docs.open(uri.clone(), version, text, analysis.clone());
                    publish_diagnostics(conn, uri, Some(version), analysis.diagnostics.clone())?;
                }
            }
            DidChangeTextDocument::METHOD => {
                // Coalesce any immediately queued `didChange` notifications so rapid typing bursts
                // only pay for ONE analysis pass instead of N redundant passes.
                let mut dirty: Vec<Uri> = Vec::new();
                let mut dirty_set: FastSet<Uri> = FastSet::default();

                let mut apply_one = |params: lsp_types::DidChangeTextDocumentParams| {
                    let uri = params.text_document.uri;
                    let version = params.text_document.version;
                    if is_dk_uri(&uri) {
                        if let Some(state) = self.dk_docs.get_mut(&uri) {
                            apply_content_changes(&mut state.text, &params.content_changes);
                            state.version = version;
                            if dirty_set.insert(uri.clone()) {
                                dirty.push(uri);
                            }
                        }
                    } else if self
                        .docs
                        .apply_changes(&uri, version, &params.content_changes)
                        .is_some()
                        && dirty_set.insert(uri.clone())
                    {
                        dirty.push(uri);
                    }
                };

                let first: lsp_types::DidChangeTextDocumentParams =
                    serde_json::from_value(notif.params)?;
                apply_one(first);

                while let Ok(next_msg) = conn.receiver.try_recv() {
                    match next_msg {
                        Message::Notification(n) if n.method == DidChangeTextDocument::METHOD => {
                            if let Ok(p) = serde_json::from_value(n.params) {
                                apply_one(p);
                            }
                        }
                        other => {
                            self.pending.push_back(other);
                            break;
                        }
                    }
                }

                let mut dk_updated = false;
                for uri in dirty {
                    if is_dk_uri(&uri) {
                        if let Some(text) = self.dk_docs.get(&uri).map(|s| s.text.clone()) {
                            if has_interop_import(&text) {
                                // Clang may be slow: keep serving the last analysis, install the new one when ready.
                                let version = self.dk_docs.get(&uri).map_or(0, |s| s.version);
                                self.spawn_dk_analysis(conn, uri, text, version);
                                continue;
                            }
                            let analysis = self.analyze_dk(&uri, &text);
                            self.workspace.index_dk_text(&uri, &text);
                            let diags = analysis.diagnostics.clone();
                            if let Some(state) = self.dk_docs.get_mut(&uri) {
                                let version = Some(state.version);
                                state.analysis = analysis;
                                dk_updated = true;
                                publish_diagnostics(conn, uri, version, diags)?;
                            }
                        }
                    } else if let Some(new_text) = self.docs.get_text(&uri) {
                        let version = self.docs.get_version(&uri);
                        let analysis = Arc::new(Analysis::analyze_with_context(
                            uri.clone(),
                            &new_text,
                            self.ctx.clone(),
                            self.config,
                        ));
                        self.workspace.index_analysis(&analysis);
                        self.docs.set_analysis(&uri, analysis.clone());
                        publish_diagnostics(conn, uri, version, analysis.diagnostics.clone())?;
                    }
                }
                if dk_updated {
                    self.request_code_lens_refresh(conn);
                }
            }
            DidSaveTextDocument::METHOD => {
                let params: lsp_types::DidSaveTextDocumentParams =
                    serde_json::from_value(notif.params)?;
                let uri = params.text_document.uri;
                if is_dk_uri(&uri) {
                    if let Some(text) = params.text {
                        if let Some(state) = self.dk_docs.get_mut(&uri) {
                            state.text = text;
                        }
                    }
                    if let Some(text) = self.dk_docs.get(&uri).map(|s| s.text.clone()) {
                        if has_interop_import(&text) {
                            // A header may have changed on disk: forget memoized imports, re-import off-thread.
                            dark_lang_clang_import::clear_import_cache();
                            let version = self.dk_docs.get(&uri).map_or(0, |s| s.version);
                            self.spawn_dk_analysis(conn, uri.clone(), text, version);
                        } else {
                            let analysis = self.analyze_dk(&uri, &text);
                            self.workspace.index_dk_text(&uri, &text);
                            let diags = analysis.diagnostics.clone();
                            if let Some(state) = self.dk_docs.get_mut(&uri) {
                                let version = Some(state.version);
                                state.analysis = analysis;
                                publish_diagnostics(conn, uri.clone(), version, diags)?;
                            }
                            self.request_code_lens_refresh(conn);
                        }
                        // The saved file may be imported by the other open ones.
                        crate::project::invalidate_scan();
                        self.refresh_open_docs(conn, Some(&uri));
                    }
                } else {
                    let text_opt = params.text.or_else(|| self.docs.get_text(&uri));
                    if let Some(text) = text_opt {
                        let version = self.docs.get_version(&uri);
                        let analysis = Arc::new(Analysis::analyze_with_context(
                            uri.clone(),
                            &text,
                            self.ctx.clone(),
                            self.config,
                        ));
                        self.workspace.index_analysis(&analysis);
                        self.docs.set_analysis(&uri, analysis.clone());
                        publish_diagnostics(conn, uri, version, analysis.diagnostics.clone())?;
                    }
                }
            }
            lsp_types::notification::DidChangeWatchedFiles::METHOD => {
                // A `.dk` file was created, deleted or changed on disk (git checkout, another editor, a formatter).
                crate::project::invalidate_scan();
                self.refresh_open_docs(conn, None);
            }
            DidCloseTextDocument::METHOD => {
                let params: lsp_types::DidCloseTextDocumentParams =
                    serde_json::from_value(notif.params)?;
                let uri = params.text_document.uri;
                if is_dk_uri(&uri) {
                    self.dk_docs.remove(&uri);
                } else {
                    self.docs.close(&uri);
                }
                publish_diagnostics(conn, uri, None, Vec::new())?;
            }
            DidChangeConfiguration::METHOD => {
                let params: lsp_types::DidChangeConfigurationParams =
                    serde_json::from_value(notif.params)?;
                let old_full = self.config.full_checks;
                apply_config_json(&mut self.config, &params.settings);
                if let Some(d) = lib_dir_from_json(&params.settings) {
                    self.dk_lib_dir = Some(d);
                }
                if let Some(fos) = format_on_save_from_json(&params.settings) {
                    self.format_on_save = fos;
                }
                if let Some(mw) = format_max_width_from_json(&params.settings) {
                    self.format_max_width = Some(mw);
                }
                if self.config.full_checks != old_full {
                    // Re-analyze all open documents with the updated pipeline setting.
                    for uri in self.docs.uris() {
                        if let Some(text) = self.docs.get_text(&uri) {
                            let version = self.docs.get_version(&uri);
                            let analysis = Arc::new(Analysis::analyze_with_context(
                                uri.clone(),
                                &text,
                                self.ctx.clone(),
                                self.config,
                            ));
                            self.workspace.index_analysis(&analysis);
                            self.docs.set_analysis(&uri, analysis.clone());
                            publish_diagnostics(
                                conn,
                                uri,
                                version,
                                analysis.diagnostics.clone(),
                            )?;
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_request(&mut self, conn: &Connection, req: Request) -> Response {
        let id = req.id.clone();
        let method = req.method.clone();
        // a panic in one request answers that request with an error; the server and its documents live on
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.dispatch_request(conn, req)));
        match outcome {
            Ok(Ok(result)) => Response::new_ok(id, result),
            Ok(Err((code, msg))) => Response::new_err(id, code as i32, msg),
            Err(payload) => {
                let msg = crate::frontend_doc::panic_message(&payload);
                eprintln!("dark-lsp: `{method}` panicked: {msg}");
                Response::new_err(id, ErrorCode::InternalError as i32, format!("internal error in `{method}`: {msg}"))
            }
        }
    }

    fn dispatch_request(
        &mut self,
        conn: &Connection,
        req: Request,
    ) -> Result<Value, (ErrorCode, String)> {
        match req.method.as_str() {
            HoverRequest::METHOD => {
                let p: lsp_types::HoverParams = parse_params(req.params)?;
                let uri = &p.text_document_position_params.text_document.uri;
                let pos = p.text_document_position_params.position;
                let res = if is_dk_uri(uri) {
                    self.dk_docs.get(uri).and_then(|d| d.analysis.hover(pos))
                } else {
                    self.docs
                        .get_analysis(uri)
                        .and_then(|a| handlers::hover::handle(&a, pos))
                };
                to_json(res)
            }
            GotoDefinition::METHOD => {
                let p: lsp_types::GotoDefinitionParams = parse_params(req.params)?;
                let uri = &p.text_document_position_params.text_document.uri;
                let pos = p.text_document_position_params.position;
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .and_then(|d| d.analysis.goto_definition(pos))
                } else {
                    self.docs
                        .get_analysis(uri)
                        .and_then(|a| handlers::goto::definition(&a, &self.workspace, pos))
                };
                to_json(res)
            }
            GotoTypeDefinition::METHOD => {
                let p: lsp_types::request::GotoTypeDefinitionParams = parse_params(req.params)?;
                let uri = &p.text_document_position_params.text_document.uri;
                let pos = p.text_document_position_params.position;
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .and_then(|d| d.analysis.goto_type_definition(pos))
                } else {
                    self.docs
                        .get_analysis(uri)
                        .and_then(|a| handlers::goto::type_definition(&a, pos))
                };
                to_json(res)
            }
            References::METHOD => {
                let p: lsp_types::ReferenceParams = parse_params(req.params)?;
                let uri = &p.text_document_position.text_document.uri;
                let pos = p.text_document_position.position;
                let include_decl = p.context.include_declaration;
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .and_then(|d| d.analysis.references(pos, include_decl))
                } else {
                    self.docs
                        .get_analysis(uri)
                        .and_then(|a| handlers::goto::references(&a, pos, include_decl))
                };
                to_json(res)
            }
            DocumentHighlightRequest::METHOD => {
                let p: lsp_types::DocumentHighlightParams = parse_params(req.params)?;
                let uri = &p.text_document_position_params.text_document.uri;
                let pos = p.text_document_position_params.position;
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .and_then(|d| d.analysis.document_highlight(pos))
                } else {
                    self.docs
                        .get_analysis(uri)
                        .and_then(|a| handlers::goto::document_highlight(&a, pos))
                };
                to_json(res)
            }
            DocumentSymbolRequest::METHOD => {
                let p: lsp_types::DocumentSymbolParams = parse_params(req.params)?;
                if is_dk_uri(&p.text_document.uri) {
                    let res = self.dk_docs.get(&p.text_document.uri).map(|d| {
                        lsp_types::DocumentSymbolResponse::Nested(d.analysis.document_symbols())
                    });
                    return to_json(res);
                }
                let res = self
                    .docs
                    .get_analysis(&p.text_document.uri)
                    .map(|a| handlers::symbols::document_symbols(&a));
                to_json(res)
            }
            WorkspaceSymbolRequest::METHOD => {
                let p: lsp_types::WorkspaceSymbolParams = parse_params(req.params)?;
                let list = handlers::symbols::workspace_symbols(&self.workspace, &p.query);
                to_json(Some(WorkspaceSymbolResponse::Flat(list)))
            }
            SemanticTokensFullRequest::METHOD => {
                let p: lsp_types::SemanticTokensParams = parse_params(req.params)?;
                if is_dk_uri(&p.text_document.uri) {
                    let res = self
                        .dk_docs
                        .get(&p.text_document.uri)
                        .map(|d| SemanticTokensResult::Tokens(d.analysis.semantic_tokens()));
                    return to_json(res);
                }
                let res = self
                    .docs
                    .get_analysis(&p.text_document.uri)
                    .map(|a| SemanticTokensResult::Tokens(handlers::semantic_tokens::handle(&a)));
                to_json(res)
            }
            FoldingRangeRequest::METHOD => {
                let p: lsp_types::FoldingRangeParams = parse_params(req.params)?;
                if is_dk_uri(&p.text_document.uri) {
                    let res = self
                        .dk_docs
                        .get(&p.text_document.uri)
                        .map(|d| d.analysis.folding_ranges());
                    return to_json(res);
                }
                let res = self
                    .docs
                    .get_analysis(&p.text_document.uri)
                    .map(|a| handlers::folding::handle(&a));
                to_json(res)
            }
            Completion::METHOD => {
                let p: lsp_types::CompletionParams = parse_params(req.params)?;
                let uri = &p.text_document_position.text_document.uri;
                let pos = p.text_document_position.position;
                let snippets = self.snippet_support;
                if is_dk_uri(uri) {
                    let uri = uri.clone();
                    self.await_current_analysis(conn, &uri);
                }
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .map(|d| lsp_types::CompletionResponse::Array(
                            d.analysis.completion_with_options(pos, snippets),
                        ))
                } else {
                    self.docs.get_analysis(uri).and_then(|a| {
                        handlers::completion::handle_with_options(
                            &a,
                            &self.workspace,
                            pos,
                            snippets,
                        )
                    })
                };
                to_json(res)
            }
            ResolveCompletionItem::METHOD => {
                let item: lsp_types::CompletionItem = parse_params(req.params.clone())?;
                let uri = item
                    .data
                    .as_ref()
                    .and_then(|d| d.get("uri"))
                    .and_then(Value::as_str)
                    .and_then(|s| Uri::from_str(s).ok());
                let resolved = match uri.and_then(|u| self.dk_docs.get(&u)) {
                    Some(d) => d.analysis.resolve_completion(item),
                    None => item,
                };
                to_json(resolved)
            }
            lsp_types::request::CodeLensRequest::METHOD => {
                let p: lsp_types::CodeLensParams = parse_params(req.params)?;
                let res = if is_dk_uri(&p.text_document.uri) {
                    self.await_current_analysis(conn, &p.text_document.uri);
                    self.dk_docs.get(&p.text_document.uri).map(|d| d.analysis.code_lenses())
                } else {
                    None
                };
                to_json(res)
            }
            lsp_types::request::CodeLensResolve::METHOD => {
                let lens: lsp_types::CodeLens = parse_params(req.params)?;
                let resolved = self.resolve_code_lens(lens.clone()).unwrap_or(lens);
                to_json(resolved)
            }
            lsp_types::request::CallHierarchyPrepare::METHOD => {
                let p: lsp_types::CallHierarchyPrepareParams = parse_params(req.params)?;
                let uri = p.text_document_position_params.text_document.uri.clone();
                let pos = p.text_document_position_params.position;
                let res = if is_dk_uri(&uri) {
                    self.await_current_analysis(conn, &uri);
                    self.dk_docs.get(&uri).and_then(|d| d.analysis.prepare_call_hierarchy(pos))
                } else {
                    None
                };
                to_json(res)
            }
            lsp_types::request::CallHierarchyIncomingCalls::METHOD => {
                let p: lsp_types::CallHierarchyIncomingCallsParams = parse_params(req.params)?;
                to_json(self.incoming_calls(&p.item))
            }
            lsp_types::request::CallHierarchyOutgoingCalls::METHOD => {
                let p: lsp_types::CallHierarchyOutgoingCallsParams = parse_params(req.params)?;
                to_json(self.outgoing_calls(&p.item))
            }
            lsp_types::request::SelectionRangeRequest::METHOD => {
                let p: lsp_types::SelectionRangeParams = parse_params(req.params)?;
                let res = if is_dk_uri(&p.text_document.uri) {
                    self.dk_docs.get(&p.text_document.uri).map(|d| {
                        p.positions
                            .iter()
                            .map(|pos| {
                                d.analysis.selection_range(*pos).unwrap_or(lsp_types::SelectionRange {
                                    range: lsp_types::Range::new(*pos, *pos),
                                    parent: None,
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                } else {
                    None
                };
                to_json(res)
            }
            lsp_types::request::GotoImplementation::METHOD => {
                let p: lsp_types::request::GotoImplementationParams = parse_params(req.params)?;
                let uri = &p.text_document_position_params.text_document.uri;
                let pos = p.text_document_position_params.position;
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .and_then(|d| d.analysis.implementations(pos))
                        .map(lsp_types::GotoDefinitionResponse::Array)
                } else {
                    None
                };
                to_json(res)
            }
            PrepareRenameRequest::METHOD => {
                let p: lsp_types::TextDocumentPositionParams = parse_params(req.params)?;
                let uri = &p.text_document.uri;
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .and_then(|d| d.analysis.prepare_rename(p.position))
                } else {
                    self.docs
                        .get_analysis(uri)
                        .and_then(|a| handlers::rename::prepare(&a, p.position))
                };
                to_json(res)
            }
            Rename::METHOD => {
                let p: lsp_types::RenameParams = parse_params(req.params)?;
                let uri = &p.text_document_position.text_document.uri;
                let pos = p.text_document_position.position;
                if is_dk_uri(uri) {
                    let uri = uri.clone();
                    self.await_current_analysis(conn, &uri);
                    let Some(analysis) = self.dk_docs.get(&uri).map(|d| d.analysis.clone()) else {
                        return to_json(Option::<WorkspaceEdit>::None);
                    };
                    let mut edit = analysis.rename(pos, &p.new_name);
                    // A project symbol is used in other files too: merge their edits.
                    if let Some(key) = analysis.rename_key_at(pos) {
                        let mut changes = edit.take().and_then(|e| e.changes).unwrap_or_default();
                        for (other, edits) in self.rename_in_other_files(&analysis, &uri, &key, &p.new_name) {
                            changes.insert(other, edits);
                        }
                        edit = (!changes.is_empty()).then(|| WorkspaceEdit {
                            changes: Some(changes),
                            ..Default::default()
                        });
                    }
                    return to_json(edit);
                }
                let Some(analysis) = self.docs.get_analysis(uri) else {
                    return to_json(Option::<WorkspaceEdit>::None);
                };
                match handlers::rename::rename(&analysis, pos, &p.new_name) {
                    Ok(edit) => to_json(edit),
                    Err(msg) => Err((ErrorCode::InvalidParams, msg)),
                }
            }
            InlayHintRequest::METHOD => {
                let p: lsp_types::InlayHintParams = parse_params(req.params)?;
                if is_dk_uri(&p.text_document.uri) {
                    let res = self
                        .dk_docs
                        .get(&p.text_document.uri)
                        .map(|d| d.analysis.inlay_hints(p.range));
                    return to_json(res);
                }
                let res = self
                    .docs
                    .get_analysis(&p.text_document.uri)
                    .map(|a| handlers::inlay_hints::handle(&a, p.range));
                to_json(res)
            }
            SignatureHelpRequest::METHOD => {
                let p: lsp_types::SignatureHelpParams = parse_params(req.params)?;
                let uri = &p.text_document_position_params.text_document.uri;
                let pos = p.text_document_position_params.position;
                let res = if is_dk_uri(uri) {
                    self.dk_docs
                        .get(uri)
                        .and_then(|d| d.analysis.signature_help(pos))
                } else {
                    self.docs
                        .get_analysis(uri)
                        .and_then(|a| handlers::signature_help::handle(&a, pos))
                };
                to_json(res)
            }
            CodeActionRequest::METHOD => {
                let p: lsp_types::CodeActionParams = parse_params(req.params)?;
                if is_dk_uri(&p.text_document.uri) {
                    let res = self
                        .dk_docs
                        .get(&p.text_document.uri)
                        .map(|d| d.analysis.code_actions(p.range));
                    return to_json(res);
                }
                let res = self
                    .docs
                    .get_analysis(&p.text_document.uri)
                    .map(|a| handlers::code_actions::handle(&a, p.range));
                to_json(res)
            }
            Formatting::METHOD => {
                let p: lsp_types::DocumentFormattingParams = parse_params(req.params)?;
                let res = self.format_document(&p.text_document.uri, &p.options);
                to_json(res)
            }
            WillSaveWaitUntil::METHOD => {
                let p: lsp_types::WillSaveTextDocumentParams = parse_params(req.params)?;
                if !self.format_on_save {
                    return to_json(None::<Vec<TextEdit>>);
                }
                let opts = lsp_types::FormattingOptions {
                    tab_size: 4,
                    insert_spaces: true,
                    ..Default::default()
                };
                let res = self.format_document(&p.text_document.uri, &opts);
                to_json(res)
            }
            ExecuteCommand::METHOD => {
                let p: lsp_types::ExecuteCommandParams = parse_params(req.params)?;
                self.execute_command(conn, &p.command, &p.arguments)
            }
            other => Err((
                ErrorCode::MethodNotFound,
                format!("unsupported LSP method `{other}`"),
            )),
        }
    }

    fn format_document(
        &self,
        uri: &Uri,
        options: &lsp_types::FormattingOptions,
    ) -> Option<Vec<TextEdit>> {
        if is_dk_uri(uri) {
            let file_path = uri_to_path(uri);
            return self.dk_docs.get(uri).map(|d| {
                crate::frontend_sem::format_dk_edits_with_config(
                    &d.text,
                    options,
                    file_path.as_deref(),
                    self.format_max_width,
                )
            });
        }
        self.docs
            .get_analysis(uri)
            .and_then(|a| handlers::format::handle(&a, options))
    }

    fn execute_command(
        &mut self,
        conn: &Connection,
        command: &str,
        arguments: &[Value],
    ) -> Result<Value, (ErrorCode, String)> {
        let uri_str = arguments
            .first()
            .and_then(Value::as_str)
            .ok_or_else(|| (ErrorCode::InvalidParams, "missing document URI argument".into()))?;
        let uri = Uri::from_str(uri_str)
            .map_err(|e| (ErrorCode::InvalidParams, format!("invalid URI: {e}")))?;
        if command == crate::frontend_expand::CMD_SHOW_EXPANSION {
            let arg = |i: usize| arguments.get(i).and_then(Value::as_u64).map(|n| n as u32);
            let (Some(line), Some(col)) = (arg(1), arg(2)) else {
                return Err((ErrorCode::InvalidParams, "expected [uri, line, column]".into()));
            };
            self.await_current_analysis(conn, &uri);
            let analysis = self
                .dk_docs
                .get(&uri)
                .map(|d| d.analysis.clone())
                .ok_or_else(|| (ErrorCode::InvalidParams, format!("document not open: {uri_str}")))?;
            let (path, range) = analysis
                .write_expansion_file(line, col)
                .map_err(|e| (ErrorCode::InternalError, e))?;
            let target = crate::workspace::path_to_uri(&path)
                .ok_or_else(|| (ErrorCode::InternalError, "bad expansion path".to_owned()))?;
            let req_id = RequestId::from(self.next_server_req_id);
            self.next_server_req_id += 1;
            let show = lsp_types::ShowDocumentParams {
                uri: target,
                external: None,
                take_focus: Some(true),
                selection: Some(range),
            };
            let _ = conn.sender.send(Message::Request(Request::new(
                req_id,
                lsp_types::request::ShowDocument::METHOD.to_owned(),
                serde_json::to_value(show).unwrap_or(Value::Null),
            )));
            return Ok(Value::String(path.display().to_string()));
        }
        let analysis = self
            .docs
            .get_analysis(&uri)
            .ok_or_else(|| (ErrorCode::InvalidParams, format!("document not open: {uri_str}")))?;

        match command {
            CMD_EXPLAIN_OWNERSHIP => {
                let report = analysis
                    .run_report_pass("explain-ownership")
                    .map_err(|e| (ErrorCode::InternalError, e))?;
                let message = if report.trim().is_empty() {
                    "explain-ownership: no ownership notes for this file.".to_owned()
                } else {
                    report
                };
                let _ = show_message(conn, MessageType::INFO, message.clone());
                Ok(Value::String(message))
            }
            CMD_AUDIT_OWNERSHIP => {
                let report = analysis
                    .run_report_pass("audit-ownership")
                    .map_err(|e| (ErrorCode::InternalError, e))?;
                let message = if report.trim().is_empty() {
                    "audit-ownership: no ownership findings.".to_owned()
                } else {
                    report
                };
                let _ = show_message(conn, MessageType::INFO, message.clone());
                Ok(Value::String(message))
            }
            CMD_FORMAT_CANONICAL => {
                let canonical = analysis.dump_canonical();
                let end = analysis
                    .line_index
                    .position(&analysis.source, analysis.source.len());
                let mut changes = std::collections::HashMap::new();
                changes.insert(
                    uri,
                    vec![TextEdit {
                        range: Range::new(lsp_types::Position::new(0, 0), end),
                        new_text: canonical.clone(),
                    }],
                );
                let req_id = RequestId::from(self.next_server_req_id);
                self.next_server_req_id += 1;
                let params = ApplyWorkspaceEditParams {
                    label: Some("DIL canonical format".to_owned()),
                    edit: WorkspaceEdit {
                        changes: Some(changes),
                        ..Default::default()
                    },
                };
                let apply_req = Request::new(
                    req_id,
                    ApplyWorkspaceEdit::METHOD.to_owned(),
                    serde_json::to_value(params).unwrap_or(Value::Null),
                );
                let _ = conn.sender.send(Message::Request(apply_req));
                Ok(Value::String(canonical))
            }
            other => Err((
                ErrorCode::InvalidParams,
                format!("unknown command `{other}`"),
            )),
        }
    }
}

fn lib_dir_from_json(val: &Value) -> Option<std::path::PathBuf> {
    let obj = val.get("dark").unwrap_or(val);
    obj.get("libDir")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

fn apply_config_json(cfg: &mut AnalysisConfig, val: &Value) {
    // Accepts either `{ "fullChecks": true }` or `{ "dark": { "fullChecks": true } }`.
    let obj = val.get("dark").or(val.get("dil")).unwrap_or(val);
    if let Some(full) = obj.get("fullChecks").and_then(Value::as_bool) {
        cfg.full_checks = full;
    }
}

fn format_on_save_from_json(val: &Value) -> Option<bool> {
    let obj = val.get("dark").or(val.get("dil")).unwrap_or(val);
    obj.get("formatOnSave").and_then(Value::as_bool)
}

fn format_max_width_from_json(val: &Value) -> Option<usize> {
    let obj = val.get("dark").or(val.get("dil")).unwrap_or(val);
    let sources = [obj.get("format"), Some(obj)];
    for src in sources.into_iter().flatten() {
        for key in ["maxCols", "maxWidth", "max_cols", "max_width", "printWidth", "lineWidth"] {
            if let Some(n) = src.get(key).and_then(Value::as_u64)
                && n > 0
            {
                return Some((n as usize).max(20));
            }
        }
    }
    None
}

fn parse_params<T: serde::de::DeserializeOwned>(val: Value) -> Result<T, (ErrorCode, String)> {
    serde_json::from_value(val).map_err(|e| (ErrorCode::InvalidParams, e.to_string()))
}

fn to_json<T: serde::Serialize>(val: T) -> Result<Value, (ErrorCode, String)> {
    serde_json::to_value(val).map_err(|e| (ErrorCode::InternalError, e.to_string()))
}

fn publish_diagnostics(
    conn: &Connection,
    uri: Uri,
    version: Option<i32>,
    diagnostics: Vec<lsp_types::Diagnostic>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let params = PublishDiagnosticsParams {
        uri,
        diagnostics,
        version,
    };
    let notif = Notification::new(
        PublishDiagnostics::METHOD.to_owned(),
        serde_json::to_value(params)?,
    );
    conn.sender.send(Message::Notification(notif))?;
    Ok(())
}

fn show_message(
    conn: &Connection,
    typ: MessageType,
    message: String,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let notif = Notification::new(
        ShowMessage::METHOD.to_owned(),
        serde_json::to_value(ShowMessageParams { typ, message })?,
    );
    conn.sender.send(Message::Notification(notif))?;
    Ok(())
}
