//! End-to-end LSP protocol integration tests over `lsp_server::Connection::memory()`,
//! `DialectLsp` participation tests, and a smoke test over `examples/dil/*.dil`.

use std::{
    path::PathBuf,
    str::FromStr,
    thread,
};

use dark_lang_lsp::{
    analysis::{Analysis, AnalysisConfig},
    handlers,
    run_connection,
    workspace::WorkspaceIndex,
};
use lsp_server::{Connection, Message, Notification, Request, RequestId, Response};
use lsp_types::{
    CodeActionContext, CodeActionOrCommand, CodeActionParams, CompletionParams,
    CompletionResponse, DidChangeTextDocumentParams, DidOpenTextDocumentParams,
    DocumentFormattingParams, DocumentHighlightParams, DocumentSymbolParams,
    DocumentSymbolResponse, ExecuteCommandParams, FoldingRangeParams, FormattingOptions,
    GotoDefinitionParams, GotoDefinitionResponse, HoverContents, HoverParams, InlayHintParams,
    InitializeParams, InitializedParams, Location, Position, PrepareRenameResponse,
    PublishDiagnosticsParams, Range, ReferenceContext, ReferenceParams, RenameParams,
    SemanticTokensParams, SemanticTokensResult,
    TextDocumentContentChangeEvent, TextDocumentIdentifier, TextDocumentItem,
    TextDocumentPositionParams, Uri, VersionedTextDocumentIdentifier, WorkspaceSymbolParams,
    WorkspaceSymbolResponse,
    notification::{
        DidChangeTextDocument, DidOpenTextDocument, Exit, Initialized, Notification as _,
        PublishDiagnostics,
    },
    request::{
        CodeActionRequest, Completion, DocumentHighlightRequest, DocumentSymbolRequest,
        ExecuteCommand, FoldingRangeRequest, Formatting, GotoDefinition, HoverRequest,
        InlayHintRequest, Initialize, PrepareRenameRequest, References, Rename,
        SemanticTokensFullRequest, Shutdown, WorkspaceSymbolRequest,
    },
};
use serde::Serialize;
use serde::de::DeserializeOwned;

struct TestClient {
    conn: Connection,
    next_id: i32,
    server_thread: Option<thread::JoinHandle<()>>,
}

impl TestClient {
    fn start() -> Self {
        Self::start_with(InitializeParams::default())
    }

    /// Starts the server for a client that advertises `params`' capabilities.
    fn start_with(params: InitializeParams) -> Self {
        let (client_conn, server_conn) = Connection::memory();
        let handle = thread::spawn(move || {
            run_connection(&server_conn).expect("server exited cleanly");
        });
        let mut client = Self {
            conn: client_conn,
            next_id: 1,
            server_thread: Some(handle),
        };
        let init: lsp_types::InitializeResult = client.request::<Initialize>(params);
        assert!(init.capabilities.hover_provider.is_some());
        assert!(init.capabilities.completion_provider.is_some());
        assert!(init.capabilities.semantic_tokens_provider.is_some());
        client.notify::<Initialized>(InitializedParams {});
        client
    }

    fn request<R>(&mut self, params: R::Params) -> R::Result
    where
        R: lsp_types::request::Request,
        R::Params: Serialize,
        R::Result: DeserializeOwned,
    {
        let id = RequestId::from(self.next_id);
        self.next_id += 1;
        let req = Request::new(
            id.clone(),
            R::METHOD.to_owned(),
            serde_json::to_value(params).unwrap(),
        );
        self.conn.sender.send(Message::Request(req)).unwrap();

        loop {
            match self.conn.receiver.recv().expect("server channel open") {
                Message::Response(Response {
                    id: resp_id,
                    result,
                    error,
                }) if resp_id == id => {
                    if let Some(err) = error {
                        panic!("LSP request {} failed: {:?}", R::METHOD, err);
                    }
                    return serde_json::from_value(result.unwrap_or(serde_json::Value::Null))
                        .unwrap();
                }
                Message::Notification(_) | Message::Request(_) | Message::Response(_) => {
                    // Drain unrelated notifications (e.g. `window/showMessage`) while awaiting response.
                }
            }
        }
    }

    fn notify<N>(&self, params: N::Params)
    where
        N: lsp_types::notification::Notification,
        N::Params: Serialize,
    {
        let notif = Notification::new(
            N::METHOD.to_owned(),
            serde_json::to_value(params).unwrap(),
        );
        self.conn.sender.send(Message::Notification(notif)).unwrap();
    }

    fn recv_diagnostics(&self) -> PublishDiagnosticsParams {
        loop {
            match self.conn.receiver.recv().expect("server channel open") {
                Message::Notification(n) if n.method == PublishDiagnostics::METHOD => {
                    return serde_json::from_value(n.params).unwrap();
                }
                _ => {}
            }
        }
    }

    fn shutdown(mut self) {
        let _: () = self.request::<Shutdown>(());
        self.notify::<Exit>(());
        if let Some(handle) = self.server_thread.take() {
            handle.join().expect("server thread joined cleanly");
        }
    }
}

fn test_uri(name: &str) -> Uri {
    Uri::from_str(&format!("file:///tmp/dark_lsp_test/{name}")).unwrap()
}

fn completion_items(resp: CompletionResponse) -> Vec<lsp_types::CompletionItem> {
    match resp {
        CompletionResponse::Array(items) => items,
        CompletionResponse::List(list) => list.items,
    }
}

fn find_pos(src: &str, needle: &str) -> Position {
    let off = src
        .find(needle)
        .unwrap_or_else(|| panic!("needle `{needle}` not found in:\n{src}"));
    let idx = dark_lang_lsp::document::LineIndex::new(src);
    idx.position(src, off)
}

#[test]
fn full_lsp_protocol_lifecycle_and_features() {
    let mut client = TestClient::start();
    let uri = test_uri("sample.dil");

    // 1. Open a file with a type mismatch error so diagnostics fire.
    let broken = "\
#tag = 42 : i32
!word = i64

func.func @helper(%a: i64, %b: i64) -> i64 {
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}

func.func @main(%x: i64) -> i64 {
  %bad = arith.constant 1 : i32
  %sum = arith.addi %x, %bad : i64
  func.return %sum : i64
}
";
    client.notify::<DidOpenTextDocument>(DidOpenTextDocumentParams {
        text_document: TextDocumentItem {
            uri: uri.clone(),
            language_id: "dil".into(),
            version: 1,
            text: broken.into(),
        },
    });
    let diags = client.recv_diagnostics();
    assert_eq!(diags.uri, uri);
    assert!(
        !diags.diagnostics.is_empty(),
        "expected type mismatch diagnostic for i32 vs i64"
    );

    // 2. Apply an incremental edit replacing `: i32` with `: i64` on `%bad` -> diagnostics clear!
    let fix_pos = find_pos(broken, "1 : i32");
    client.notify::<DidChangeTextDocument>(DidChangeTextDocumentParams {
        text_document: VersionedTextDocumentIdentifier {
            uri: uri.clone(),
            version: 2,
        },
        content_changes: vec![TextDocumentContentChangeEvent {
            range: Some(Range::new(
                Position::new(fix_pos.line, fix_pos.character + 4),
                Position::new(fix_pos.line, fix_pos.character + 7),
            )),
            range_length: None,
            text: "i64".into(),
        }],
    });
    let diags_after = client.recv_diagnostics();
    assert!(
        diags_after.diagnostics.is_empty(),
        "expected 0 diagnostics after fix, got: {:?}",
        diags_after.diagnostics
    );

    let clean = broken.replace("1 : i32", "1 : i64");

    // 3. Hover on SSA value `%sum` and op `arith.addi`.
    let sum_pos = find_pos(&clean, "%sum : i64");
    let hover = client
        .request::<HoverRequest>(HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(sum_pos.line, sum_pos.character + 1),
            },
            work_done_progress_params: Default::default(),
        })
        .expect("hover on %sum");
    let HoverContents::Markup(m) = hover.contents else {
        panic!("expected markdown hover");
    };
    assert!(m.value.contains("%sum: i64"), "hover was: {}", m.value);

    let addi_pos = find_pos(&clean, "arith.addi %a");
    let op_hover = client
        .request::<HoverRequest>(HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(addi_pos.line, addi_pos.character + 2),
            },
            work_done_progress_params: Default::default(),
        })
        .expect("hover on arith.addi");
    let HoverContents::Markup(op_md) = op_hover.contents else {
        panic!("expected markdown hover");
    };
    assert!(op_md.value.contains("arith.addi"), "op hover: {}", op_md.value);

    // 4. Go-to-definition from use `%sum` to def `%sum = arith.addi`.
    let def_resp = client
        .request::<GotoDefinition>(GotoDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(sum_pos.line, sum_pos.character + 1),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("definition for %sum");
    let GotoDefinitionResponse::Scalar(Location { range, .. }) = def_resp else {
        panic!("expected scalar location");
    };
    assert_eq!(range.start.line, find_pos(&clean, "%sum = arith.addi").line);

    // 5. References + document highlights for `%x`.
    let x_pos = find_pos(&clean, "%x, %bad");
    let refs = client
        .request::<References>(ReferenceParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(x_pos.line, x_pos.character + 1),
            },
            context: ReferenceContext {
                include_declaration: true,
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("references for %x");
    assert_eq!(refs.len(), 2, "expected def + 1 use for %x, got: {refs:?}");

    let highlights = client
        .request::<DocumentHighlightRequest>(DocumentHighlightParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(x_pos.line, x_pos.character + 1),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("highlights for %x");
    assert_eq!(highlights.len(), 2);

    // 6. Document symbols + workspace symbols.
    let doc_syms = client
        .request::<DocumentSymbolRequest>(DocumentSymbolParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("document symbols");
    let DocumentSymbolResponse::Nested(syms) = doc_syms else {
        panic!("expected nested document symbols");
    };
    let names: Vec<&str> = syms.iter().map(|s| s.name.as_str()).collect();
    assert!(names.contains(&"@helper"), "got: {names:?}");
    assert!(names.contains(&"@main"), "got: {names:?}");
    assert!(names.contains(&"#tag"), "got: {names:?}");
    assert!(names.contains(&"!word"), "got: {names:?}");

    let ws_syms = client
        .request::<WorkspaceSymbolRequest>(WorkspaceSymbolParams {
            query: "helper".into(),
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("workspace symbols");
    let WorkspaceSymbolResponse::Flat(flat) = ws_syms else {
        panic!("expected flat workspace symbols");
    };
    assert!(flat.iter().any(|s| s.name == "@helper"));

    // 7. Semantic tokens + folding ranges + inlay hints.
    let sem = client
        .request::<SemanticTokensFullRequest>(SemanticTokensParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("semantic tokens");
    let SemanticTokensResult::Tokens(tokens) = sem else {
        panic!("expected full semantic tokens");
    };
    assert!(!tokens.data.is_empty());

    let folds = client
        .request::<FoldingRangeRequest>(FoldingRangeParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("folding ranges");
    assert!(folds.len() >= 2, "expected folds for both functions");

    let hints = client
        .request::<InlayHintRequest>(InlayHintParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            range: Range::new(Position::new(0, 0), Position::new(20, 0)),
            work_done_progress_params: Default::default(),
        })
        .expect("inlay hints");
    assert!(!hints.is_empty(), "expected SSA type inlay hints");

    // 8. Prepare rename + rename `%sum` -> `%total`.
    let prep = client
        .request::<PrepareRenameRequest>(TextDocumentPositionParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            position: Position::new(sum_pos.line, sum_pos.character + 1),
        })
        .expect("prepareRename on %sum");
    assert!(matches!(
        prep,
        PrepareRenameResponse::RangeWithPlaceholder { ref placeholder, .. } if placeholder == "%sum"
    ));

    let edit = client
        .request::<Rename>(RenameParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(sum_pos.line, sum_pos.character + 1),
            },
            new_name: "total".into(),
            work_done_progress_params: Default::default(),
        })
        .expect("rename edit");
    let edits = &edit.changes.unwrap()[&uri];
    assert_eq!(edits.len(), 2);
    assert!(edits.iter().all(|e| e.new_text == "%total"));

    // 9. Code actions & executeCommand (`dark.explainOwnership`).
    let actions = client
        .request::<CodeActionRequest>(CodeActionParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            range: Range::new(Position::new(0, 0), Position::new(0, 0)),
            context: CodeActionContext::default(),
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("code actions");
    assert!(actions.iter().any(|a| matches!(
        a,
        CodeActionOrCommand::CodeAction(ca) if ca.title.contains("Explain ownership")
    )));

    let report = client.request::<ExecuteCommand>(ExecuteCommandParams {
        command: "dark.explainOwnership".into(),
        arguments: vec![serde_json::Value::String(uri.as_str().to_owned())],
        work_done_progress_params: Default::default(),
    });
    assert!(report.is_some());

    // 10. Formatting returns cleanly (already well-formatted -> empty edit list).
    let fmt = client
        .request::<Formatting>(DocumentFormattingParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            options: FormattingOptions {
                tab_size: 2,
                insert_spaces: true,
                ..Default::default()
            },
            work_done_progress_params: Default::default(),
        })
        .expect("formatting");
    assert!(fmt.is_empty());

    // 11. Completion inside `arith.` completes dialect ops via live registry.
    let comp = client
        .request::<Completion>(CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(addi_pos.line, addi_pos.character + 6), // right after `arith.`
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: None,
        })
        .expect("arith. completion");
    let items = completion_items(comp);
    assert!(items.iter().any(|i| i.label == "arith.addi"));

    client.shutdown();
}

#[test]
fn dialect_lsp_trait_hooks_work_for_arith_and_asm() {
    let ws = WorkspaceIndex::new();

    // 1. `ArithDialect` implements `DialectLsp`: predicate completion, hover, and signature help.
    let arith_src = "\
func.func @cmp(%a: i64, %b: i64) -> i1 {
  %c = arith.cmpi slt, %a, %b : i64
  func.return %c : i1
}
";
    let analysis = Analysis::analyze(test_uri("arith.dil"), arith_src, AnalysisConfig::default());

    // Hover on `arith.cmpi` includes the dialect's predicate explanation.
    let cmpi_pos = find_pos(arith_src, "arith.cmpi");
    let hover = handlers::hover::handle(&analysis, Position::new(cmpi_pos.line, cmpi_pos.character + 3))
        .expect("hover on arith.cmpi");
    let HoverContents::Markup(m) = hover.contents else {
        panic!("expected markup");
    };
    assert!(
        m.value.contains("signed less than"),
        "expected ArithDialect::hover_op predicate doc, got:\n{}",
        m.value
    );

    // Completion right after `arith.cmpi ` suggests integer comparison predicates via `DialectLsp`.
    let pred_pos = find_pos(arith_src, "slt");
    let comp = handlers::completion::handle(&analysis, &ws, pred_pos).expect("cmpi completion");
    let items = completion_items(comp);
    assert!(
        items.iter().any(|i| i.label == "slt" && i.detail.as_deref() == Some("signed less than")),
        "expected ArithDialect predicate completions, got: {:?}",
        items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // Signature help inside `arith.cmpi slt, %a, %b` comes from `ArithDialect::signature_help`.
    let rhs_pos = find_pos(arith_src, "%b :");
    let sig = handlers::signature_help::handle(&analysis, rhs_pos).expect("cmpi signature help");
    assert_eq!(sig.active_parameter, Some(2));
    assert!(sig.signatures[0].label.contains("arith.cmpi"));

    // 2. `AsmDialect` implements `DialectLsp`: registered arch + clause completion.
    let asm_src = "\
func.func @f(%a: i64) -> i64 {
  %r = asm.block aarch64
  func.return %a : i64
}
";
    let asm_analysis = Analysis::analyze(test_uri("asm.dil"), asm_src, AnalysisConfig::default());
    let arch_pos = find_pos(asm_src, "aarch64");
    let asm_comp =
        handlers::completion::handle(&asm_analysis, &ws, arch_pos).expect("asm.block completion");
    let asm_items = completion_items(asm_comp);
    assert!(asm_items.iter().any(|i| i.label == "aarch64"));
    assert!(asm_items.iter().any(|i| i.label == "ins"));
    assert!(asm_items.iter().any(|i| i.label == "volatile"));
}

/// `gen.cast`'s hover says what it becomes, and its attributes complete `unsigned`.
#[test]
fn gen_cast_hover_and_unsigned_completion() {
    let ws = WorkspaceIndex::new();
    let src = "\
func.func @f(%a: !gen.t<0: number>) -> i64 {
  %w = gen.cast %a {unsigned} : !gen.t<0: number> to i64
  func.return %w : i64
}
";
    let analysis = Analysis::analyze(test_uri("gen.dil"), src, AnalysisConfig::default());
    let at = find_pos(src, "gen.cast");
    let hover = handlers::hover::handle(&analysis, Position::new(at.line, at.character + 4)).expect("hover on gen.cast");
    let HoverContents::Markup(m) = hover.contents else {
        panic!("expected markup");
    };
    assert!(m.value.contains("arith.extui"), "hover was:\n{}", m.value);
    let in_attrs = find_pos(src, "unsigned}");
    let comp = handlers::completion::handle(&analysis, &ws, in_attrs).expect("gen.cast completion");
    let items = completion_items(comp);
    assert!(items.iter().any(|i| i.label == "unsigned"), "got: {:?}", items.iter().map(|i| &i.label).collect::<Vec<_>>());
}

#[test]
fn custom_dialect_can_participate_in_all_lsp_hooks() {
    use std::sync::Arc;
    use dark_lang_diagnostics::span::Span;
    use dark_lang_dil::parser::ir::{
        context::Context,
        dialect::{
            dialect::IrDialect,
            lsp::{
                DialectLsp, LspCodeAction, LspCompletionItem, LspCompletionKind, LspContext,
                LspInlayHint, LspInlayKind, LspSemanticToken, LspSignature, LspTextEdit,
                LspTokenKind,
            },
            match_rule::MatchRule,
        },
        ids::OpId,
    };

    #[derive(Debug)]
    struct ToyDialect;

    impl IrDialect for ToyDialect {
        fn name(&self) -> &'static str {
            "toy"
        }
        fn match_rules(&self) -> &'static [MatchRule] {
            &[MatchRule::Prefix("toy.")]
        }
        fn valid_ops(&self) -> &'static [&'static str] {
            &["toy.magic"]
        }
        fn as_lsp(&self) -> Option<&dyn DialectLsp> {
            Some(self)
        }
    }

    impl DialectLsp for ToyDialect {
        fn hover_op(&self, _lsp: &LspContext<'_>, _op: OpId, op_name: &str) -> Option<String> {
            (op_name == "toy.magic").then(|| "Custom ToyDialect magic operation.".to_owned())
        }

        fn completions(
            &self,
            _lsp: &LspContext<'_>,
            _offset: usize,
            line_prefix: &str,
            _token: &str,
            out: &mut Vec<LspCompletionItem>,
        ) {
            if line_prefix.contains("toy.magic") {
                out.push(
                    LspCompletionItem::new("sparkle", LspCompletionKind::EnumMember)
                        .with_detail("toy sparkle mode"),
                );
            }
        }

        fn signature_help(
            &self,
            _lsp: &LspContext<'_>,
            _offset: usize,
            line_prefix: &str,
        ) -> Option<LspSignature> {
            line_prefix.contains("toy.magic").then(|| LspSignature {
                label: "toy.magic(%val) -> i64".to_owned(),
                documentation: Some("Performs toy magic.".to_owned()),
                parameters: vec!["%val".to_owned()],
                active_parameter: Some(0),
            })
        }

        fn inlay_hints(
            &self,
            lsp: &LspContext<'_>,
            _op: OpId,
            op_name: &str,
            out: &mut Vec<LspInlayHint>,
        ) {
            if op_name == "toy.magic" {
                if let Some(off) = lsp.source.find("toy.magic") {
                    out.push(LspInlayHint {
                        offset: off + "toy.magic".len(),
                        label: "/*toy*/".to_owned(),
                        kind: LspInlayKind::Parameter,
                        tooltip: None,
                    });
                }
            }
        }

        fn code_actions(
            &self,
            lsp: &LspContext<'_>,
            _op: OpId,
            op_name: &str,
            _range: Span,
            out: &mut Vec<LspCodeAction>,
        ) {
            if op_name == "toy.magic" {
                if let Some(off) = lsp.source.find("toy.magic") {
                    out.push(LspCodeAction {
                        title: "Upgrade toy.magic".to_owned(),
                        edits: vec![LspTextEdit {
                            span: Span::new(off, off + "toy.magic".len()),
                            new_text: "toy.super_magic".to_owned(),
                        }],
                        is_preferred: true,
                    });
                }
            }
        }

        fn semantic_tokens(
            &self,
            lsp: &LspContext<'_>,
            _op: OpId,
            op_name: &str,
            out: &mut Vec<LspSemanticToken>,
        ) {
            if op_name == "toy.magic" {
                if let Some(off) = lsp.source.find("toy.magic") {
                    out.push(LspSemanticToken {
                        span: Span::new(off, off + "toy.magic".len()),
                        kind: LspTokenKind::Macro,
                    });
                }
            }
        }
    }

    let ctx = Arc::new(Context::new());
    ctx.registry.write().register(Arc::new(ToyDialect));

    let src = "\
func.func @demo(%x: i64) -> i64 {
  %y = \"toy.magic\"(%x) : (i64) -> i64
  func.return %y : i64
}
";
    let analysis = Analysis::analyze_with_context(
        test_uri("toy.dil"),
        src,
        ctx,
        AnalysisConfig::default(),
    );
    let ws = WorkspaceIndex::new();
    let op_pos = find_pos(src, "toy.magic");

    // Hover
    let hover = handlers::hover::handle(&analysis, Position::new(op_pos.line, op_pos.character + 2))
        .expect("hover on toy.magic");
    let HoverContents::Markup(md) = hover.contents else {
        panic!("expected markup");
    };
    assert!(md.value.contains("Custom ToyDialect magic operation."), "got: {}", md.value);

    // Completions
    let comp = handlers::completion::handle(
        &analysis,
        &ws,
        Position::new(op_pos.line, op_pos.character + "toy.magic".len() as u32),
    )
    .expect("toy completion");
    let items = completion_items(comp);
    assert!(items.iter().any(|i| i.label == "sparkle"));

    // Signature help
    let sig = handlers::signature_help::handle(
        &analysis,
        Position::new(op_pos.line, op_pos.character + "toy.magic".len() as u32),
    )
    .expect("toy signature help");
    assert_eq!(sig.signatures[0].label, "toy.magic(%val) -> i64");

    // Inlay hints
    let hints = handlers::inlay_hints::handle(
        &analysis,
        Range::new(Position::new(0, 0), Position::new(10, 0)),
    );
    assert!(hints.iter().any(|h| matches!(
        &h.label,
        lsp_types::InlayHintLabel::String(s) if s == "/*toy*/"
    )));

    // Code actions
    let actions = handlers::code_actions::handle(
        &analysis,
        Range::new(op_pos, Position::new(op_pos.line, op_pos.character + 5)),
    );
    assert!(actions.iter().any(|a| matches!(
        a,
        CodeActionOrCommand::CodeAction(ca) if ca.title == "Upgrade toy.magic"
    )));

    // Semantic tokens
    let sem = handlers::semantic_tokens::handle(&analysis);
    assert!(!sem.data.is_empty());
}

#[test]
fn block_navigation_rename_and_cross_file_definition() {
    let ws = WorkspaceIndex::new();

    let lib_src = "\
func.func @shared_add(%a: i64, %b: i64) -> i64 {
  %r = arith.addi %a, %b : i64
  func.return %r : i64
}
";
    let lib_uri = test_uri("lib.dil");
    let lib_analysis = Analysis::analyze(lib_uri.clone(), lib_src, AnalysisConfig::default());
    ws.index_analysis(&lib_analysis);

    let caller_src = "\
func.func @caller(%x: i64) -> i64 {
  cf.br ^loop(%x : i64)
^loop(%acc: i64):
  %res = func.call @shared_add(%acc, %x) : (i64, i64) -> i64
  func.return %res : i64
}
";
    let caller_uri = test_uri("caller.dil");
    let caller_analysis = Analysis::analyze(caller_uri.clone(), caller_src, AnalysisConfig::default());
    ws.index_analysis(&caller_analysis);

    // Go-to-definition on `^loop` branch jumps to `^loop(%acc: i64):`.
    let br_loop = find_pos(caller_src, "^loop(%x");
    let def = handlers::goto::definition(
        &caller_analysis,
        &ws,
        Position::new(br_loop.line, br_loop.character + 1),
    )
    .expect("definition for ^loop");
    let GotoDefinitionResponse::Scalar(loc) = def else {
        panic!("expected scalar loc");
    };
    assert_eq!(loc.range.start.line, find_pos(caller_src, "^loop(%acc").line);

    // Rename `^loop` -> `^step` updates both header and branch target.
    let edit = handlers::rename::rename(
        &caller_analysis,
        Position::new(br_loop.line, br_loop.character + 1),
        "step",
    )
    .expect("valid rename")
    .expect("rename edit");
    let edits = &edit.changes.unwrap()[&caller_uri];
    assert_eq!(edits.len(), 2);
    assert!(edits.iter().all(|e| e.new_text == "^step"));

    // Cross-file go-to-definition from `@shared_add` in caller.dil -> lib.dil!
    let call_sym = find_pos(caller_src, "@shared_add");
    let cross = handlers::goto::definition(
        &caller_analysis,
        &ws,
        Position::new(call_sym.line, call_sym.character + 2),
    )
    .expect("cross-file definition for @shared_add");
    let GotoDefinitionResponse::Array(locs) = cross else {
        panic!("expected workspace locations array, got: {cross:?}");
    };
    assert!(locs.iter().any(|l| l.uri == lib_uri));
}

#[test]
fn every_registered_builtin_dialect_implements_dialect_lsp() {
    let ctx = dark_lang_dil::parser::ir::context::Context::new();
    let reg = ctx.registry.read();
    let dialects = reg.dialects();
    assert!(
        dialects.len() >= 45,
        "expected all core + table dialects registered, got {}",
        dialects.len()
    );
    for d in dialects {
        assert!(
            d.as_lsp().is_some(),
            "dialect `{}` does not implement DialectLsp",
            d.name()
        );
    }

    // Exercise completions & hover across several newly wired dialects (`memref`, `vector`,
    // `aggregate`, `target`, `index`, `scf`, `gpu`, and a table dialect `tosa`).
    let ws = WorkspaceIndex::new();
    let src = "\
func.func @multi(%a: i64, %b: index, %m: memref<4xf32>, %v: vector<4xf32>) -> i64 {
  %p = struct.make %a : struct<x: i64>
  %x = struct.extract %p, x : struct<x: i64>
  %r = vector.reduction add, %v : vector<4xf32> into f32
  %z = ub.poison : i64
  func.return %x : i64
}
";
    let analysis = Analysis::analyze(test_uri("multi.dil"), src, AnalysisConfig::default());

    // `AggregateDialect` hover shows field name.
    let ext_pos = find_pos(src, "struct.extract");
    let h = handlers::hover::handle(&analysis, Position::new(ext_pos.line, ext_pos.character + 2))
        .expect("hover on struct.extract");
    let HoverContents::Markup(m) = h.contents else { panic!("markup") };
    assert!(m.value.contains("Field: `x`"), "got: {}", m.value);

    // `VectorDialect` hover shows reduction kind.
    let red_pos = find_pos(src, "vector.reduction");
    let vh = handlers::hover::handle(&analysis, Position::new(red_pos.line, red_pos.character + 2))
        .expect("hover on vector.reduction");
    let HoverContents::Markup(vm) = vh.contents else { panic!("markup") };
    assert!(vm.value.contains("sum of all lanes"), "got: {}", vm.value);

    // `UbDialect` hover shows poison semantics.
    let ub_pos = find_pos(src, "ub.poison");
    let uh = handlers::hover::handle(&analysis, Position::new(ub_pos.line, ub_pos.character + 2))
        .expect("hover on ub.poison");
    let HoverContents::Markup(um) = uh.contents else { panic!("markup") };
    assert!(um.value.contains("poison"), "got: {}", um.value);

    // `VectorDialect` completion after `vector.reduction ` offers reduction kinds.
    let kind_pos = find_pos(src, "add, %v");
    let vc = handlers::completion::handle(&analysis, &ws, kind_pos).expect("vector.reduction comp");
    let vitems = completion_items(vc);
    assert!(vitems.iter().any(|i| i.label == "minnumf"));

    // `VectorDialect` hover, completion, and signature help cover `vector.swizzle`.
    let swz_src = "\
func.func @swz(%t: vector<16xi8>, %i: vector<16xi8>) -> vector<16xi8> {
  %r = vector.swizzle %t, %i : vector<16xi8>
  func.return %r : vector<16xi8>
}
";
    let swz_analysis = Analysis::analyze(test_uri("swz.dil"), swz_src, AnalysisConfig::default());
    let swz_pos = find_pos(swz_src, "vector.swizzle");
    let sh = handlers::hover::handle(&swz_analysis, Position::new(swz_pos.line, swz_pos.character + 2))
        .expect("hover on vector.swizzle");
    let HoverContents::Markup(sm) = sh.contents else { panic!("markup") };
    assert!(sm.value.contains("Dynamic table lookup"), "got: {}", sm.value);
    let vdot = handlers::completion::handle(
        &swz_analysis,
        &ws,
        Position::new(swz_pos.line, swz_pos.character + "vector.".len() as u32),
    )
    .expect("vector. completion");
    assert!(completion_items(vdot).iter().any(|i| i.label == "vector.swizzle"));
    let swz_arg2 = find_pos(swz_src, "%i : vector<16xi8>");
    let sig = handlers::signature_help::handle(&swz_analysis, swz_arg2)
        .expect("signature help for vector.swizzle");
    assert_eq!(sig.active_parameter, Some(1));
    assert!(sig.signatures[0].label.contains("vector.swizzle"));

    // `struct.` dot completion resolves `AggregateDialect` via match rules.
    let sdot = handlers::completion::handle(
        &analysis,
        &ws,
        Position::new(ext_pos.line, ext_pos.character + "struct.".len() as u32),
    )
    .expect("struct. completion");
    let sitems = completion_items(sdot);
    assert!(sitems.iter().any(|i| i.label == "struct.extract"));

    // Partial dialect op prefix `arith.c` and multi-dot `llvm.mlir.` return exact `text_edit`s.
    let partial_src = "func.func @p() {\n  %0 = arith.c\n  llvm.mlir.\n}\n";
    let partial = Analysis::analyze(test_uri("partial.dil"), partial_src, AnalysisConfig::default());
    let arith_c_pos = find_pos(partial_src, "arith.c");
    let arith_c_end = Position::new(arith_c_pos.line, arith_c_pos.character + "arith.c".len() as u32);
    let ac = completion_items(
        handlers::completion::handle(&partial, &ws, arith_c_end).expect("arith.c completion"),
    );
    let constant_item = ac
        .iter()
        .find(|i| i.label == "arith.constant")
        .expect("arith.constant in arith.c completions");
    assert_eq!(constant_item.filter_text.as_deref(), Some("arith.constant"));
    let Some(lsp_types::CompletionTextEdit::Edit(edit)) = &constant_item.text_edit else {
        panic!("expected text_edit on arith.constant");
    };
    assert_eq!(edit.range, Range::new(arith_c_pos, arith_c_end));
    assert!(edit.new_text.starts_with("arith.constant"), "got: {}", edit.new_text);

    let llvm_dot_pos = find_pos(partial_src, "llvm.mlir.");
    let llvm_dot_end = Position::new(llvm_dot_pos.line, llvm_dot_pos.character + "llvm.mlir.".len() as u32);
    let ld = completion_items(
        handlers::completion::handle(&partial, &ws, llvm_dot_end).expect("llvm.mlir. completion"),
    );
    assert!(ld.iter().any(|i| i.label == "llvm.mlir.global"));
    assert!(ld.iter().any(|i| i.label == "llvm.mlir.addressof"));

    // `TableDialect` (`tosa`) signature help works straight from table rows.
    let tosa_src = "func.func @t(%x: tensor<4xf32>) {\n  \"tosa.negate\"(%x, \n}\n";
    let tosa_analysis = Analysis::analyze(test_uri("tosa.dil"), tosa_src, AnalysisConfig::default());
    let tosa_pos = find_pos(tosa_src, "\n}");
    let tsig = handlers::signature_help::handle(&tosa_analysis, tosa_pos)
        .expect("TableDialect signature help for tosa.negate");
    assert!(tsig.signatures[0].label.contains("tosa.negate"));
}

#[test]
fn known_attribute_key_and_value_completions() {
    let ws = WorkspaceIndex::new();
    let src = "\
#a = { align
func.func @f(%m: memref<8xf32> {bo}, %a: f32, %b: f32, %x: i32, %p: !llvm.ptr) attributes {noi} {
  %s = arith.addf %a, %b {fa} : f32
  %t = arith.addf %a, %b {fastmath = \"re\"} : f32
  %y = arith.addi %x, %x {over} : i32
  %z = arith.addi %x, %x {overflowFlags = \"ns\"} : i32
  %v = llvm.load %p {vol} : !llvm.ptr -> i64
  %w = llvm.load %p {ordering = \"ac\"} : !llvm.ptr -> i64
  func.return
}
";
    let analysis = Analysis::analyze(test_uri("attrs.dil"), src, AnalysisConfig::default());

    let comp_after = |needle: &str| -> Vec<String> {
        let p = find_pos(src, needle);
        let end = Position::new(p.line, p.character + needle.len() as u32);
        let resp = handlers::completion::handle(&analysis, &ws, end)
            .unwrap_or_else(|| panic!("expected completion after `{needle}`"));
        completion_items(resp).into_iter().map(|i| i.label).collect()
    };

    assert!(comp_after("#a = { align").iter().any(|l| l == "alignment"));
    assert!(comp_after("{bo").iter().any(|l| l == "borrow"));
    assert!(comp_after("attributes {noi").iter().any(|l| l == "noinline"));
    assert!(comp_after("arith.addf %a, %b {fa").iter().any(|l| l == "fastmath"));
    assert!(comp_after("fastmath = \"re").iter().any(|l| l == "reassoc"));
    assert!(comp_after("arith.addi %x, %x {over").iter().any(|l| l == "overflowFlags"));
    assert!(comp_after("overflowFlags = \"ns").iter().any(|l| l == "nsw"));
    assert!(comp_after("llvm.load %p {vol").iter().any(|l| l == "volatile"));
    assert!(comp_after("ordering = \"ac").iter().any(|l| l == "acquire"));

    // Direct MLIR / LLVM pass-through attributes (dotted `llvm.*`, unmapped MLIR attrs, `#dialect.attr`).
    let mlir_src = "\
#link = #llvm.link
func.func @g(%p: !llvm.ptr {llvm.noa}) attributes {llvm.emit, sec} {
  %v = llvm.load %p {llvm.tb, tailCall} : !llvm.ptr -> i64
  func.return
}
";
    let mlir_analysis = Analysis::analyze(test_uri("mlir_attrs.dil"), mlir_src, AnalysisConfig::default());
    let comp_mlir = |needle: &str| -> Vec<String> {
        let p = find_pos(mlir_src, needle);
        let end = Position::new(p.line, p.character + needle.len() as u32);
        let resp = handlers::completion::handle(&mlir_analysis, &ws, end)
            .unwrap_or_else(|| panic!("expected completion after `{needle}`"));
        completion_items(resp).into_iter().map(|i| i.label).collect()
    };
    assert!(comp_mlir("#llvm.link").iter().any(|l| l == "#llvm.linkage"));
    assert!(comp_mlir("{llvm.noa").iter().any(|l| l == "llvm.noalias"));
    assert!(comp_mlir("{llvm.emit").iter().any(|l| l == "llvm.emit_c_interface"));
    assert!(comp_mlir(", sec").iter().any(|l| l == "section"));
    assert!(comp_mlir("{llvm.tb").iter().any(|l| l == "llvm.tbaa"));
    assert!(comp_mlir(", tailCall").iter().any(|l| l == "tailCallKind"));

    // Small float & microscaling types (`f8*`, `f6*`, `f4*`, `tf32`, `f80`, `f128`, `mxi8`).
    let ty_src = "\
func.func @floats(%a: f8, %b: f8e4, %c: f6, %d: f4, %e: tf3, %f: mxi) {
  func.return
}
";
    let ty_analysis = Analysis::analyze(test_uri("float_types.dil"), ty_src, AnalysisConfig::default());
    let comp_ty = |needle: &str| -> Vec<String> {
        let p = find_pos(ty_src, needle);
        let end = Position::new(p.line, p.character + needle.len() as u32);
        let resp = handlers::completion::handle(&ty_analysis, &ws, end)
            .unwrap_or_else(|| panic!("expected type completion after `{needle}`"));
        completion_items(resp).into_iter().map(|i| i.label).collect()
    };
    let f8s = comp_ty(": f8");
    assert!(f8s.iter().any(|l| l == "f8E4M3FN"));
    assert!(f8s.iter().any(|l| l == "f8E5M2"));
    assert!(f8s.iter().any(|l| l == "f8E8M0FNU"));
    assert!(f8s.iter().any(|l| l == "f80"));
    assert!(comp_ty(": f8e4").iter().any(|l| l == "f8E4M3FNUZ"));
    let f6s = comp_ty(": f6");
    assert!(f6s.iter().any(|l| l == "f6E2M3FN"));
    assert!(f6s.iter().any(|l| l == "f6E3M2FN"));
    assert!(comp_ty(": f4").iter().any(|l| l == "f4E2M1FN"));
    assert!(comp_ty(": tf3").iter().any(|l| l == "tf32"));
    assert!(comp_ty(": mxi").iter().any(|l| l == "mxi8"));
}

#[test]
fn misplaced_attr_recovery_does_not_cascade_and_diagnostics_are_capped() {
    // 1. Canonical placement (`arith.constant {attrs} 6 : i64`) produces 0 diagnostics.
    let valid_src = "\
func.func @run(%x: i64) -> i64 {
  %zero = arith.constant 0 : i64
  cf.br ^head(%zero, %x : i64, i64)
^head(%i: i64, %acc: i64):
  %six = arith.constant {fastmath = \"fast\"} 6 : i64
  %done = arith.cmpi sge, %i, %six : i64
  cf.cond_br %done, ^exit(%acc : i64), ^step(%i, %acc : i64, i64)
^step(%j: i64, %a: i64):
  %one = arith.constant 1 : i64
  %next = arith.addi %j, %one : i64
  cf.br ^head(%next, %a : i64, i64)
^exit(%r: i64):
  func.return %r : i64
}
";
    let valid = Analysis::analyze(test_uri("valid_attr.dil"), valid_src, AnalysisConfig::default());
    assert!(
        valid.diagnostics.is_empty(),
        "expected 0 diagnostics for valid attr before value, got: {:?}",
        valid.diagnostics
    );

    // 2. Misplaced `{fastmath = "fast"}`, `#{fastmath = "fast"}`, `{llvm.noalias}`, or `(1, 2)`
    //    after `6 : i64` must stay localized to line 4 and NOT break out of `func.func @run`.
    for bad_tail in [
        "{fastmath = \"fast\"}",
        "#{fastmath = \"fast\"}",
        "{llvm.noalias}",
        "(1, 2)",
    ] {
        let broken_src = format!(
            "\
func.func @run(%x: i64) -> i64 {{
  %zero = arith.constant 0 : i64
  cf.br ^head(%zero, %x : i64, i64)
^head(%i: i64, %acc: i64):
  %six = arith.constant 6 : i64 {bad_tail}
  %done = arith.cmpi sge, %i, %six : i64
  cf.cond_br %done, ^exit(%acc : i64), ^step(%i, %acc : i64, i64)
^step(%j: i64, %a: i64):
  %one = arith.constant 1 : i64
  %next = arith.addi %j, %one : i64
  cf.br ^head(%next, %a : i64, i64)
^exit(%r: i64):
  func.return %r : i64
}}
"
        );
        let analysis = Analysis::analyze(
            test_uri("misplaced_attr.dil"),
            &broken_src,
            AnalysisConfig::default(),
        );
        assert_eq!(
            analysis.diagnostics.len(),
            1,
            "expected exactly 1 localized diagnostic for `{bad_tail}`, got: {:?}",
            analysis.diagnostics
        );
        assert_eq!(
            analysis.diagnostics[0].range.start.line, 4,
            "expected diagnostic on line 4 for `{bad_tail}`, got: {:?}",
            analysis.diagnostics[0]
        );
        assert!(
            !analysis.diagnostics[0].message.contains("syntax:"),
            "diagnostic message should be concise without multi-line syntax dump: {}",
            analysis.diagnostics[0].message
        );
        // Subsequent blocks inside `@run` were still parsed & indexed cleanly.
        assert!(
            analysis.index.blocks.values().any(|b| b.label == "step"),
            "expected ^step block to remain inside @run after recovering `{bad_tail}`"
        );
        assert!(
            analysis.index.blocks.values().any(|b| b.label == "exit"),
            "expected ^exit block to remain inside @run after recovering `{bad_tail}`"
        );
    }

    // 3. Large numbers of errors in one file are capped at `MAX_DIAGNOSTICS_PER_FILE`.
    let mut noisy = String::from("func.func @noisy() {\n");
    for i in 0..40 {
        noisy.push_str(&format!("  %v{i} = bogus.op_{i} : i64\n"));
    }
    noisy.push_str("  func.return\n}\n");
    let capped = Analysis::analyze(test_uri("noisy.dil"), &noisy, AnalysisConfig::default());
    assert_eq!(
        capped.diagnostics.len(),
        dark_lang_lsp::diagnostics::MAX_DIAGNOSTICS_PER_FILE
    );
}

#[test]
fn asm_block_body_completions_and_hover_use_isa_tables() {
    let ws = WorkspaceIndex::new();

    // 1. AArch64 asm.block: mnemonics, labels, virtual & physical regs, shifts, directives, clauses, hover.
    let arm_src = "\
func.func @arm(%a: i64, %b: i64) -> i64 {
  %r = asm.block aarch64
    ins(gp64 $a = %a, x1 = %b)
    outs(x0 : i64)
    clobbers(memory)
  {
    adds x0, $a, x1
    loop: sub x0, x0, x1, lsl #1
    .align 4
  }
  func.return %r : i64
}
";
    let arm = Analysis::analyze(test_uri("arm_asm.dil"), arm_src, AnalysisConfig::default());
    let comp_arm = |needle: &str, prefix_len: usize| -> Vec<lsp_types::CompletionItem> {
        let p = find_pos(arm_src, needle);
        let pos = Position::new(p.line, p.character + prefix_len as u32);
        let resp = handlers::completion::handle(&arm, &ws, pos)
            .unwrap_or_else(|| panic!("expected completion at `{needle}` + {prefix_len}"));
        completion_items(resp)
    };

    // Mnemonic completion (`add` -> `add`, `adds` with ISA form detail)
    let add_items = comp_arm("adds x0", 3);
    let adds_item = add_items
        .iter()
        .find(|i| i.label == "adds")
        .expect("expected `adds` mnemonic in aarch64 asm.block");
    assert!(
        adds_item
            .detail
            .as_deref()
            .is_some_and(|d| d.contains("adds")),
        "expected ISA form detail for adds, got: {:?}",
        adds_item.detail
    );

    // Label + mnemonic (`loop: su` -> `sub`, NOT scalar types like `i64`)
    let sub_items = comp_arm("sub x0", 2);
    assert!(sub_items.iter().any(|i| i.label == "sub"));
    assert!(!sub_items.iter().any(|i| i.label == "i64"));

    // Virtual register (`$a`)
    let vreg_items = comp_arm("$a, x1", 1);
    assert!(
        vreg_items.iter().any(|i| i.label == "$a"),
        "expected virtual reg $a, got: {:?}",
        vreg_items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // Physical register (`x` -> `x0`, `x1`, `xzr`)
    let reg_items = comp_arm("x1\n", 1);
    assert!(reg_items.iter().any(|i| i.label == "x0"));
    assert!(reg_items.iter().any(|i| i.label == "xzr"));

    // Shift keyword (`ls` -> `lsl`, `lsr`)
    let shift_items = comp_arm("lsl #1", 2);
    assert!(shift_items.iter().any(|i| i.label == "lsl"));

    // Assembler directive (`.al` -> `.align`)
    let dir_items = comp_arm(".align 4", 3);
    assert!(dir_items.iter().any(|i| i.label == ".align"));

    // Header clause completions (`ins(gp` -> `gp64`, `clobbers(mem` -> `memory`)
    let ins_items = comp_arm("gp64 $a", 2);
    assert!(ins_items.iter().any(|i| i.label == "gp64"));
    let clob_items = comp_arm("memory)", 3);
    assert!(clob_items.iter().any(|i| i.label == "memory"));

    // Hover on `adds` instruction inside asm.block body
    let adds_pos = find_pos(arm_src, "adds x0");
    let hover = handlers::hover::handle(&arm, Position::new(adds_pos.line, adds_pos.character + 1))
        .expect("expected hover on `adds` inside asm.block");
    let HoverContents::Markup(md) = hover.contents else {
        panic!("expected markdown hover");
    };
    assert!(
        md.value.contains("adds") && md.value.contains("aarch64"),
        "unexpected asm.inst hover: {}",
        md.value
    );

    // 2. x86_64 asm.block: prefixes (`lock`) + mnemonics (`mov`) + regs (`rax`)
    let x86_src = "\
func.func @x86(%a: i64) -> i64 {
  %r = asm.block x86_64 ins(rax = %a) outs(rax : i64) {
    lock add rax, rax
    mov rax, rbx
  }
  func.return %r : i64
}
";
    let x86 = Analysis::analyze(test_uri("x86_asm.dil"), x86_src, AnalysisConfig::default());
    let p_lock = find_pos(x86_src, "lock add");
    let lock_items = completion_items(
        handlers::completion::handle(&x86, &ws, Position::new(p_lock.line, p_lock.character + 2))
            .expect("x86 prefix completion"),
    );
    assert!(lock_items.iter().any(|i| i.label == "lock"));

    let p_mov = find_pos(x86_src, "mov rax");
    let mov_items = completion_items(
        handlers::completion::handle(&x86, &ws, Position::new(p_mov.line, p_mov.character + 2))
            .expect("x86 mnemonic completion"),
    );
    assert!(mov_items.iter().any(|i| i.label == "mov"));

    let p_rbx = find_pos(x86_src, "rbx");
    let rbx_items = completion_items(
        handlers::completion::handle(&x86, &ws, Position::new(p_rbx.line, p_rbx.character + 2))
            .expect("x86 register completion"),
    );
    assert!(rbx_items.iter().any(|i| i.label == "rbx"));

    // 3. SPIR-V asm.block: result-first opcode completion (`%r = OpIA` -> `OpIAdd`)
    let spv_src = "\
func.func @spv() {
  asm.block spirv {
    %r = OpIAdd %int %a %b
  }
  func.return
}
";
    let spv = Analysis::analyze(test_uri("spv_asm.dil"), spv_src, AnalysisConfig::default());
    let p_op = find_pos(spv_src, "OpIAdd");
    let spv_items = completion_items(
        handlers::completion::handle(&spv, &ws, Position::new(p_op.line, p_op.character + 4))
            .expect("spirv opcode completion"),
    );
    assert!(spv_items.iter().any(|i| i.label == "OpIAdd"));

    // 4. Lazy async ISA preloading: `try_get_or_preload` never blocks while loading and runs the
    //    loader at most once in the background.
    let archs = dark_lang_dil::parser::cst::asm::AsmArchs::default();
    let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
    let gate_rx = std::sync::Mutex::new(gate_rx);
    let load_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let load_count_bg = load_count.clone();
    archs.register_lazy("slow_isa", move || {
        load_count_bg.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let _ = gate_rx.lock().unwrap().recv();
        std::sync::Arc::new(dark_lang_dil::parser::cst::asm::NoArch)
    });

    assert!(!archs.is_loaded("slow_isa"));
    assert!(archs.try_get_or_preload("slow_isa").is_none());
    assert!(archs.try_get_or_preload("slow_isa").is_none());
    // Release background loader and confirm it loads once and becomes immediately available.
    gate_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !archs.is_loaded("slow_isa") && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(archs.try_get_or_preload("slow_isa").is_some());
    assert_eq!(load_count.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
fn smoke_test_all_example_dil_files_without_panicking() {
    let examples_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/dil");
    assert!(examples_dir.is_dir(), "examples/dil not found at {examples_dir:?}");

    let mut files = Vec::new();
    let mut stack = vec![examples_dir];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()) == Some("dil") {
                files.push(p);
            }
        }
    }
    assert!(!files.is_empty(), "expected sample .dil files in examples/dil");

    let ws = WorkspaceIndex::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        let uri = dark_lang_lsp::workspace::path_to_uri(path).unwrap();
        let analysis = Analysis::analyze(uri, &text, AnalysisConfig::default());
        if path.file_name().and_then(|n| n.to_str()) == Some("asm.dil") {
            assert!(
                analysis.diagnostics.is_empty(),
                "expected 0 diagnostics in examples/dil/asm.dil, got: {:?}",
                analysis.diagnostics
            );
        }
        ws.index_analysis(&analysis);

        // Exercise core read-only handlers on every real-world example file.
        let _ = handlers::symbols::document_symbols(&analysis);
        let _ = handlers::semantic_tokens::handle(&analysis);
        let _ = handlers::folding::handle(&analysis);
        let _ = handlers::inlay_hints::handle(
            &analysis,
            Range::new(Position::new(0, 0), Position::new(u32::MAX, 0)),
        );
    }
}

#[test]
fn dk_frontend_doc_lsp_protocol_features() {
    let mut client = TestClient::start();
    let uri = test_uri("math.dk");

    let src = "\
//! Math helpers.

/// A 2D point.
Point :: struct {
    /// Horizontal coordinate.
    x: i32,
}

/// Adds [`a`] and [`b`]. Broken ref: [`Piont`].
add :: fn(
    /// Left operand.
    a: i32,
    /// Right operand.
    b: i32,
)
/// The sum of [`a`] and [`b`].
-> i32 = a + b

main :: fn() {
    res: i32 = add(1, 2)
}
";
    client.notify::<DidOpenTextDocument>(DidOpenTextDocumentParams {
        text_document: TextDocumentItem {
            uri: uri.clone(),
            language_id: "dark".into(),
            version: 1,
            text: src.into(),
        },
    });

    // 1. Live doc diagnostics publish `E320` for broken intra-doc link `[`Piont`]`.
    let diags = client.recv_diagnostics();
    assert_eq!(diags.uri, uri);
    assert!(
        diags.diagnostics.iter().any(|d| d.message.contains("Piont")),
        "expected broken link diagnostic, got: {:?}",
        diags.diagnostics
    );

    // 2. Hover on `add` call includes doc summary and return doc.
    let call_pos = find_pos(src, "add(1, 2)");
    let hover = client
        .request::<HoverRequest>(HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(call_pos.line, call_pos.character + 1),
            },
            work_done_progress_params: Default::default(),
        })
        .expect("hover on add");
    let HoverContents::Markup(markup) = hover.contents else {
        panic!("expected markdown hover");
    };
    assert!(markup.value.contains("Adds [`a`] and [`b`]"), "{}", markup.value);
    assert!(markup.value.contains("**Returns:** The sum of"), "{}", markup.value);

    // 3. Signature help inside `add(1, 2)` highlights 2nd param `b` with its `///` doc.
    let second_arg_pos = find_pos(src, "2)");
    let sig = client
        .request::<lsp_types::request::SignatureHelpRequest>(lsp_types::SignatureHelpParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: second_arg_pos,
            },
            work_done_progress_params: Default::default(),
            context: None,
        })
        .expect("signature help on add");
    assert_eq!(sig.active_parameter, Some(1));
    let b_param = &sig.signatures[0].parameters.as_ref().unwrap()[1];
    assert!(format!("{:?}", b_param.documentation).contains("Right operand."));

    // 4. Go-to-definition from intra-doc link `[`a`]` jumps to parameter `a`.
    let link_a_pos = find_pos(src, "[`a`]");
    let goto = client
        .request::<GotoDefinition>(GotoDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(link_a_pos.line, link_a_pos.character + 2),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("goto definition on [`a`]");
    let GotoDefinitionResponse::Scalar(Location { range, .. }) = goto else {
        panic!("expected scalar location");
    };
    assert_eq!(range.start.line, find_pos(src, "a: i32").line);

    // 5. Completion lists `add` and `Point` with their doc summaries.
    let comp = client
        .request::<Completion>(CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: Position::new(0, 0),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: None,
        })
        .expect("completion");
    let items = completion_items(comp);
    assert!(items.iter().any(|i| {
        i.label == "Point"
            && i.detail.as_deref() == Some("Point :: struct")
            && format!("{:?}", i.documentation).contains("A 2D point.")
    }));

    // 6. PrepareRename + Rename `a` updates parameter + body + intra-doc links `[`a`]`.
    let param_a_pos = find_pos(src, "a: i32");
    let prep = client.request::<PrepareRenameRequest>(TextDocumentPositionParams {
        text_document: TextDocumentIdentifier { uri: uri.clone() },
        position: param_a_pos,
    });
    assert!(prep.is_some());
    let edit = client
        .request::<Rename>(RenameParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: param_a_pos,
            },
            new_name: "lhs".into(),
            work_done_progress_params: Default::default(),
        })
        .expect("rename a -> lhs");
    let edits = &edit.changes.unwrap()[&uri];
    assert_eq!(edits.len(), 4, "expected param, body, and 2 doc-link edits: {edits:?}");

    // 7. Incremental didChange fixing `[`Piont`]` -> `[`Point`]` clears diagnostics.
    let fixed = src.replace("Piont", "Point");
    client.notify::<DidChangeTextDocument>(DidChangeTextDocumentParams {
        text_document: VersionedTextDocumentIdentifier {
            uri: uri.clone(),
            version: 2,
        },
        content_changes: vec![TextDocumentContentChangeEvent {
            range: None,
            range_length: None,
            text: fixed,
        }],
    });
    let diags2 = client.recv_diagnostics();
    let errors: Vec<_> = diags2
        .diagnostics
        .iter()
        .filter(|d| d.severity != Some(lsp_types::DiagnosticSeverity::WARNING))
        .collect();
    assert!(errors.is_empty(), "expected 0 errors after fix: {:?}", diags2.diagnostics);

    client.shutdown();
}

#[test]
fn dyn_dialect_lsp_hover_completion_signature_help_and_inlay_hints() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/dyn.dil");
    let src = std::fs::read_to_string(&path).expect("examples/dil/dyn.dil exists");
    let ws = WorkspaceIndex::new();
    let analysis = Analysis::analyze(test_uri("dyn.dil"), &src, AnalysisConfig::default());
    assert!(
        analysis.diagnostics.is_empty(),
        "examples/dil/dyn.dil should have 0 LSP diagnostics, got: {:?}",
        analysis.diagnostics
    );

    // 1. Hover on `dyn.slot_word` shows trait, slot, and `(size)` role.
    let sw_pos = find_pos(&src, "dyn.slot_word %vt, \"Shape\"[0]");
    let sh = handlers::hover::handle(&analysis, Position::new(sw_pos.line, sw_pos.character + 4))
        .expect("hover on dyn.slot_word");
    let HoverContents::Markup(sm) = sh.contents else { panic!("markup") };
    assert!(sm.value.contains("Trait: `Shape`"), "got: {}", sm.value);
    assert!(sm.value.contains("Slot: `0` (`size`)"), "got: {}", sm.value);

    // 2. Hover on `dyn.call` shows trait, slot, and known vtable targets (`@square_area`, `@rect_area`).
    let call_pos = find_pos(&src, "dyn.call %data, %vt, \"Shape\"[2]");
    let ch = handlers::hover::handle(&analysis, Position::new(call_pos.line, call_pos.character + 4))
        .expect("hover on dyn.call");
    let HoverContents::Markup(cm) = ch.contents else { panic!("markup") };
    assert!(cm.value.contains("Trait: `Shape`"), "got: {}", cm.value);
    assert!(cm.value.contains("Slot: `2`"), "got: {}", cm.value);
    assert!(
        cm.value.contains("`@square_area`") && cm.value.contains("`@rect_area`"),
        "expected known targets in hover, got: {}",
        cm.value
    );

    // 3. `dyn.` completion suggests `dyn.call` and `dyn.slot_word`.
    let ddot = handlers::completion::handle(
        &analysis,
        &ws,
        Position::new(call_pos.line, call_pos.character + "dyn.".len() as u32),
    )
    .expect("dyn. completion");
    let ditems = completion_items(ddot);
    assert!(ditems.iter().any(|i| i.label == "dyn.call"));
    assert!(ditems.iter().any(|i| i.label == "dyn.slot_word"));

    // 4. Trait completion inside `dyn.call %data, %vt, ` offers `"Shape"` and `"Bias"`.
    let trait_pos = find_pos(&src, "\"Shape\"[2]");
    let tc = handlers::completion::handle(&analysis, &ws, trait_pos).expect("dyn trait completion");
    let titems = completion_items(tc);
    assert!(titems.iter().any(|i| i.label == "\"Shape\""), "{titems:?}");
    assert!(titems.iter().any(|i| i.label == "\"Bias\""), "{titems:?}");

    // 5. Signature help on `dyn.call` and `dyn.slot_word`.
    let sig = handlers::signature_help::handle(
        &analysis,
        Position::new(call_pos.line, call_pos.character + "dyn.call %data, %vt, ".len() as u32),
    )
    .expect("signature help on dyn.call");
    assert!(sig.signatures[0].label.contains("dyn.call %data, %vt"));
    assert_eq!(sig.active_parameter, Some(2));

    // 6. Inlay hints annotate `/*size*/` on `dyn.slot_word` and target symbols on `dyn.call`.
    let last_line = src.lines().count() as u32;
    let hints = handlers::inlay_hints::handle(
        &analysis,
        Range::new(Position::new(0, 0), Position::new(last_line, 0)),
    );
    let labels: Vec<String> = hints
        .iter()
        .map(|h| match &h.label {
            lsp_types::InlayHintLabel::String(s) => s.clone(),
            lsp_types::InlayHintLabel::LabelParts(parts) => {
                parts.iter().map(|p| p.value.as_str()).collect()
            }
        })
        .collect();
    assert!(labels.iter().any(|l| l == "/*size*/"), "expected /*size*/ hint in {labels:?}");
    assert!(
        labels.iter().any(|l| l.contains("@square_area") && l.contains("@rect_area")),
        "expected Shape targets hint in {labels:?}"
    );
    assert!(
        labels.iter().any(|l| l.contains("@add_bias")),
        "expected Bias target hint in {labels:?}"
    );
}

#[test]
fn rewrite_dialect_lsp_hover_completion_signature_help_and_inlay_hints() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/rewrite.dil");
    let src = std::fs::read_to_string(&path).expect("examples/dil/rewrite.dil exists");
    let ws = WorkspaceIndex::new();
    let analysis = Analysis::analyze(test_uri("rewrite.dil"), &src, AnalysisConfig::default());
    assert!(
        analysis.diagnostics.is_empty(),
        "examples/dil/rewrite.dil should have 0 LSP diagnostics, got: {:?}",
        analysis.diagnostics
    );

    // 1. Hover on `rewrite.fact` shows fact name and join lattice.
    let fact_pos = find_pos(&src, "\"rewrite.fact\"() {name = \"Sorted\"");
    let fh = handlers::hover::handle(&analysis, Position::new(fact_pos.line, fact_pos.character + 2))
        .expect("hover on rewrite.fact");
    let HoverContents::Markup(fm) = fh.contents else { panic!("markup") };
    assert!(fm.value.contains("Fact: `Sorted`"), "got: {}", fm.value);
    assert!(fm.value.contains("Join: `or`"), "got: {}", fm.value);

    // 2. Hover on `rewrite.rule` shows rule name, direction, LHS, RHS, and guard.
    let rule_pos = find_pos(&src, "\"rewrite.rule\"() {name = \"contains_sorted\"");
    let rh = handlers::hover::handle(&analysis, Position::new(rule_pos.line, rule_pos.character + 2))
        .expect("hover on rewrite.rule");
    let HoverContents::Markup(rm) = rh.contents else { panic!("markup") };
    assert!(rm.value.contains("Rule: `contains_sorted`"), "got: {}", rm.value);
    assert!(rm.value.contains("Guard: `(Sorted ?xs)`"), "got: {}", rm.value);

    // 3. `rewrite.` completion suggests `rewrite.fact` and `rewrite.rule`.
    let rdot = handlers::completion::handle(
        &analysis,
        &ws,
        Position::new(rule_pos.line, rule_pos.character + "\"rewrite.".len() as u32),
    )
    .expect("rewrite. completion");
    let ritems = completion_items(rdot);
    assert!(ritems.iter().any(|i| i.label == "rewrite.fact"), "{ritems:?}");
    assert!(ritems.iter().any(|i| i.label == "rewrite.rule"), "{ritems:?}");

    // 4. Signature help on `rewrite.rule`.
    let sig = handlers::signature_help::handle(
        &analysis,
        Position::new(rule_pos.line, rule_pos.character + "\"rewrite.rule\"() {name = \"contains_sorted\", lhs = ".len() as u32),
    )
    .expect("signature help on rewrite.rule");
    assert!(sig.signatures[0].label.contains("rewrite.rule"));
    assert_eq!(sig.active_parameter, Some(1));

    // 5. Inlay hints annotate lattice mode, fact rules, bidirectional rules, and multi-pattern joins.
    let last_line = src.lines().count() as u32;
    let hints = handlers::inlay_hints::handle(
        &analysis,
        Range::new(Position::new(0, 0), Position::new(last_line, 0)),
    );
    let labels: Vec<String> = hints
        .iter()
        .map(|h| match &h.label {
            lsp_types::InlayHintLabel::String(s) => s.clone(),
            lsp_types::InlayHintLabel::LabelParts(parts) => {
                parts.iter().map(|p| p.value.as_str()).collect()
            }
        })
        .collect();
    assert!(labels.iter().any(|l| l.contains("/*lattice: or*/")), "got {labels:?}");
    assert!(labels.iter().any(|l| l.contains("/*fact: Sorted*/")), "got {labels:?}");
    assert!(labels.iter().any(|l| l.contains("/*<->*/")), "got {labels:?}");
    assert!(labels.iter().any(|l| l.contains("/*join: 2 patterns*/")), "got {labels:?}");
}

#[test]
fn dk_rewrite_examples_lsp_hover_and_completion() {
    use dark_lang_lsp::frontend_doc::DkAnalysis;

    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../frontend/examples/rewrite_unique_and_join.dk");
    let src = std::fs::read_to_string(&path).expect("crates/frontend/examples/rewrite_unique_and_join.dk exists");
    let dk = DkAnalysis::analyze(test_uri("rewrite_unique_and_join.dk"), &src);
    assert!(
        dk.diagnostics.is_empty(),
        "crates/frontend/examples/rewrite_unique_and_join.dk should have 0 doc diagnostics, got: {:?}",
        dk.diagnostics
    );

    // Hover on `rewrite`, `cost`, `Unique`, `Range`.
    for (needle, expected) in [
        ("rewrite(xs: i64", "hl-egraph"),
        ("cost(alloc = 1", "lexicographic"),
        ("Unique(xs)", "linearity"),
        ("Range(x).lo", "within"),
    ] {
        let pos = find_pos(&src, needle);
        let h = dk.hover(Position::new(pos.line, pos.character + 1)).unwrap_or_else(|| {
            panic!("expected hover on `{needle}`")
        });
        let HoverContents::Markup(m) = h.contents else { panic!("markup") };
        assert!(m.value.contains(expected), "hover for `{needle}` missing `{expected}`:\n{}", m.value);
    }

    // Completion includes `rewrite`, `@fact`, `@cost`, `@inline`, `@inline(always)`, `Unique`, `Range`, and user functions.
    let items = dk.completion(Position::new(0, 0));
    for label in [
        "rewrite",
        "@fact",
        "@cost",
        "@inline",
        "@inline(always)",
        "@inline(never)",
        "Unique",
        "Range",
        "mapInPlace",
        "mySinCos",
    ] {
        assert!(items.iter().any(|i| i.label == label), "missing completion `{label}`");
    }

    // Hover on `@inline` and `@inline(always)` in a `.dk` file.
    let inline_src = "@inline\nf :: fn(x: i64) -> i64 = x\n@inline(always)\ng :: fn(x: i64) -> i64 = x\n";
    let inline_dk = DkAnalysis::analyze(test_uri("inline_attr.dk"), inline_src);
    assert!(inline_dk.diagnostics.is_empty(), "got: {:?}", inline_dk.diagnostics);
    let pos = find_pos(inline_src, "inline(always)");
    let h = inline_dk.hover(Position::new(pos.line, pos.character + 2)).expect("hover on @inline");
    let HoverContents::Markup(m) = h.contents else { panic!("markup") };
    assert!(m.value.contains("alwaysinline") && m.value.contains("inlinehint"), "got: {}", m.value);
}

#[test]
fn memref_from_ptr_as_ptr_and_realloc_lsp_support() {
    let ws = WorkspaceIndex::new();
    let src = "\
func.func @slice_bridge(%p: !llvm.ptr, %n: index) -> !llvm.ptr {
  %m = memref.from_ptr %p, %n : memref<?xi64>
  %q = memref.as_ptr %m : memref<?xi64>
  %a = memref.alloc(%n) : memref<?xi64>
  %r = memref.realloc %a(%n) {unchecked} : memref<?xi64> to memref<?xi64>
  memref.dealloc %r {unchecked} : memref<?xi64>
  func.return %q : !llvm.ptr
}
";
    let analysis = Analysis::analyze(test_uri("slice_bridge.dil"), src, AnalysisConfig::default());
    assert!(
        analysis.diagnostics.is_empty(),
        "expected 0 diagnostics, got: {:?}",
        analysis.diagnostics
    );

    // Hover on `memref.from_ptr` and `memref.as_ptr`.
    let fp_pos = find_pos(src, "memref.from_ptr");
    let fp_hover = handlers::hover::handle(&analysis, Position::new(fp_pos.line, fp_pos.character + 8))
        .expect("hover on memref.from_ptr");
    let HoverContents::Markup(fp_md) = fp_hover.contents else { panic!("markup") };
    assert!(fp_md.value.contains("memref<?xT>"), "got: {}", fp_md.value);

    let ap_pos = find_pos(src, "memref.as_ptr");
    let ap_hover = handlers::hover::handle(&analysis, Position::new(ap_pos.line, ap_pos.character + 8))
        .expect("hover on memref.as_ptr");
    let HoverContents::Markup(ap_md) = ap_hover.contents else { panic!("markup") };
    assert!(ap_md.value.contains("!llvm.ptr"), "got: {}", ap_md.value);

    // Signature help for `memref.from_ptr` (second parameter after comma) and `memref.as_ptr`.
    let len_arg = find_pos(src, "%n : memref<?xi64>");
    let fp_sig = handlers::signature_help::handle(&analysis, len_arg).expect("sig help for memref.from_ptr");
    assert!(fp_sig.signatures[0].label.contains("memref.from_ptr"), "got: {:?}", fp_sig.signatures);
    assert_eq!(fp_sig.active_parameter, Some(1));

    let ap_arg = find_pos(src, "%m : memref<?xi64>");
    let ap_sig = handlers::signature_help::handle(&analysis, ap_arg).expect("sig help for memref.as_ptr");
    assert!(ap_sig.signatures[0].label.contains("memref.as_ptr"), "got: {:?}", ap_sig.signatures);
    assert_eq!(ap_sig.active_parameter, Some(0));

    // Dialect op completion (`memref.`) lists `memref.from_ptr` and `memref.as_ptr`.
    let dot_src = "func.func @c() {\n  %0 = memref.\n}\n";
    let dot_analysis = Analysis::analyze(test_uri("dot.dil"), dot_src, AnalysisConfig::default());
    let dot_pos = find_pos(dot_src, "memref.");
    let dot_items = completion_items(
        handlers::completion::handle(
            &dot_analysis,
            &ws,
            Position::new(dot_pos.line, dot_pos.character + "memref.".len() as u32),
        )
        .expect("memref. completion"),
    );
    assert!(dot_items.iter().any(|i| i.label == "memref.from_ptr"));
    assert!(dot_items.iter().any(|i| i.label == "memref.as_ptr"));

    // `{...}` attribute completion on `memref.realloc` and `memref.dealloc` suggests `unchecked`.
    let attr_src = "func.func @u(%m: memref<?xi64>, %n: index) {\n  %r = memref.realloc %m(%n) {un\n  memref.dealloc %m {un\n}\n";
    let attr_analysis = Analysis::analyze(test_uri("attr.dil"), attr_src, AnalysisConfig::default());
    for needle in ["memref.realloc %m(%n) {un", "memref.dealloc %m {un"] {
        let p = find_pos(attr_src, needle);
        let items = completion_items(
            handlers::completion::handle(
                &attr_analysis,
                &ws,
                Position::new(p.line, p.character + needle.len() as u32),
            )
            .expect("attr completion"),
        );
        assert!(items.iter().any(|i| i.label == "unchecked"), "missing `unchecked` for `{needle}`");
    }
}

// ---------------------------------------------------------------------------------------------
// Dark (`.dk`) frontend LSP: full compiler-backed features.
// ---------------------------------------------------------------------------------------------

const DK_SEM_SRC: &str = "\
Point :: struct {
    x: i32,
    y: i32,
}

Color :: enum {
    red,
    green,
}

add :: fn(a: i32, b: i32) -> i32 {
    total := a + b
    return total
}

main :: fn() -> i32 {
    p := Point.{ x = 1, y = 2 }
    sum := add(p.x, 2)
    return sum
}
";

fn dk_analyze(name: &str, src: &str) -> dark_lang_lsp::frontend_doc::DkAnalysis {
    dark_lang_lsp::frontend_doc::DkAnalysis::analyze(test_uri(name), src)
}

fn dk_label(h: &lsp_types::Hover) -> String {
    let HoverContents::Markup(m) = &h.contents else { panic!("markup") };
    m.value.clone()
}

#[test]
fn dk_compiler_type_errors_are_reported_and_clean_code_is_not() {
    let clean = dk_analyze("sem_clean.dk", DK_SEM_SRC);
    assert!(clean.diagnostics.is_empty(), "{:?}", clean.diagnostics);

    let bad_src = "main :: fn() -> i32 {\n    x: i32 = \"hello\"\n    return x\n}\n";
    let bad = dk_analyze("sem_bad.dk", bad_src);
    assert!(
        bad.diagnostics.iter().any(|d| d.source.as_deref() == Some("dark")
            && d.severity == Some(lsp_types::DiagnosticSeverity::ERROR)),
        "expected a compiler type error, got {:?}",
        bad.diagnostics
    );
}

#[test]
fn dk_semantic_hover_goto_references_and_rename_for_locals() {
    let a = dk_analyze("sem_locals.dk", DK_SEM_SRC);
    let src = DK_SEM_SRC;

    // Hover on a local use shows its inferred type.
    let use_pos = find_pos(src, "return total");
    let h = a
        .hover(Position::new(use_pos.line, use_pos.character + "return ".len() as u32 + 1))
        .expect("hover on local");
    assert!(dk_label(&h).contains("total") && dk_label(&h).contains("i32"), "{}", dk_label(&h));

    // Go-to-definition from the use jumps to `total := ...`.
    let def = a
        .goto_definition(Position::new(use_pos.line, use_pos.character + "return ".len() as u32 + 1))
        .expect("goto def local");
    let GotoDefinitionResponse::Scalar(loc) = def else { panic!("scalar") };
    assert_eq!(loc.range.start.line, find_pos(src, "total := a").line);

    // References + highlights for `total` (decl + use).
    let decl_pos = find_pos(src, "total := a");
    let refs = a.references(decl_pos, true).expect("refs");
    assert_eq!(refs.len(), 2, "{refs:?}");
    let hl = a.document_highlight(decl_pos).expect("highlights");
    assert_eq!(hl.len(), 2);

    // Rename the local.
    let edit = a.rename(decl_pos, "acc").expect("rename local");
    let edits = edit.changes.unwrap().into_values().next().unwrap();
    assert_eq!(edits.len(), 2);
    assert!(edits.iter().all(|e| e.new_text == "acc"));
}

#[test]
fn dk_cross_entity_navigation_and_type_definition() {
    let a = dk_analyze("sem_nav.dk", DK_SEM_SRC);
    let src = DK_SEM_SRC;

    // `add(...)` call -> definition of `add`.
    let call = find_pos(src, "add(p.x");
    let def = a.goto_definition(Position::new(call.line, call.character + 1)).expect("goto add");
    let GotoDefinitionResponse::Scalar(loc) = def else { panic!("scalar") };
    assert_eq!(loc.range.start.line, find_pos(src, "add :: fn").line);

    // Type definition of `p` -> `Point` struct.
    let p_use = find_pos(src, "p.x");
    let td = a
        .goto_type_definition(Position::new(p_use.line, p_use.character))
        .expect("type definition of p");
    let GotoDefinitionResponse::Scalar(tloc) = td else { panic!("scalar") };
    assert_eq!(tloc.range.start.line, find_pos(src, "Point :: struct").line);

    // References to `add` include its declaration and the call.
    let refs = a
        .references(find_pos(src, "add :: fn"), true)
        .expect("refs to add");
    assert!(refs.len() >= 2, "{refs:?}");
}

#[test]
fn dk_document_symbols_folding_tokens_and_workspace_index() {
    let a = dk_analyze("sem_syms.dk", DK_SEM_SRC);

    let syms = a.document_symbols();
    let names: Vec<_> = syms.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["Point", "Color", "add", "main"], "{names:?}");
    let point = &syms[0];
    let fields: Vec<_> = point.children.as_ref().unwrap().iter().map(|c| c.name.as_str()).collect();
    assert_eq!(fields, ["x", "y"]);
    let variants: Vec<_> = syms[1].children.as_ref().unwrap().iter().map(|c| c.name.as_str()).collect();
    assert_eq!(variants, ["red", "green"]);

    let folds = a.folding_ranges();
    assert!(folds.iter().any(|f| f.start_line == 0 && f.end_line >= 2), "{folds:?}");

    let toks = a.semantic_tokens();
    assert!(!toks.data.is_empty());
    // Token types stay inside the shared legend.
    let max = dark_lang_lsp::handlers::semantic_tokens::TOKEN_TYPES.len() as u32;
    assert!(toks.data.iter().all(|t| t.token_type < max));
    // `fn` keyword and function declarations are classified.
    assert!(toks.data.iter().any(|t| t.token_type == 1));
    assert!(toks.data.iter().any(|t| t.token_type == 3));
    assert!(toks.data.iter().any(|t| t.token_type == 5));

    let ws = WorkspaceIndex::new();
    ws.index_dk_text(&a.uri, &a.text);
    let all = ws.all_symbols();
    for n in ["Point", "Color", "add", "main"] {
        assert!(all.iter().any(|s| s.name == n), "missing {n}");
    }
}

#[test]
fn dk_completion_signature_inlay_format_and_code_actions() {
    let src = "\
Point :: struct { x: i32, y: i32 }

add :: fn(a: i32, b: i32) -> i32 = a + b

main :: fn() -> i32 {
    p := Point.{ x = 1, y = 2 }
    n := add(p.x, 2)
    return n
}
";
    let a = dk_analyze("sem_comp.dk", src);
    assert!(a.diagnostics.is_empty(), "{:?}", a.diagnostics);

    // Attribute / directive completion.
    let at_src = "@\nf :: fn() {}\n";
    let at = dk_analyze("sem_at.dk", at_src);
    let items = at.completion(Position::new(0, 1));
    assert!(items.iter().any(|i| i.label == "inline"), "{:?}", items.iter().map(|i| &i.label).collect::<Vec<_>>());

    // Identifier completion offers locals, functions, types, and keywords.
    let ident_pos = find_pos(src, "return n");
    let items = a.completion(Position::new(ident_pos.line, ident_pos.character + "return ".len() as u32));
    for l in ["p", "n", "add", "Point", "i32", "fn"] {
        assert!(items.iter().any(|i| i.label == l), "missing `{l}`");
    }

    // Signature help on a call.
    let arg2 = find_pos(src, " 2)");
    let arg2 = Position::new(arg2.line, arg2.character + 1);
    let sig = a.signature_help(arg2).expect("sig help");
    assert_eq!(sig.active_parameter, Some(1));
    assert!(sig.signatures[0].label.contains("add"));

    // Inlay hints: inferred local types + call parameter names.
    let hints = a.inlay_hints(Range::new(Position::new(0, 0), Position::new(100, 0)));
    let labels: Vec<String> = hints
        .iter()
        .map(|h| match &h.label {
            lsp_types::InlayHintLabel::String(s) => s.clone(),
            _ => String::new(),
        })
        .collect();
    assert!(labels.iter().any(|l| l == ": Point"), "{labels:?}");
    assert!(labels.iter().any(|l| l == ": i32"), "{labels:?}");
    assert!(labels.iter().any(|l| l == "b:") || labels.iter().any(|l| l == "a:"), "{labels:?}");

    // Formatting re-indents and is idempotent.
    let messy = "main :: fn() -> i32 {\nreturn 1   \n      }\n";
    let opts = lsp_types::FormattingOptions {
        tab_size: 4,
        insert_spaces: true,
        ..Default::default()
    };
    let formatted = dark_lang_lsp::frontend_sem::format_dk(messy, &opts);
    assert_eq!(formatted, "main :: fn() -> i32 {\n    return 1\n}\n");
    assert_eq!(dark_lang_lsp::frontend_sem::format_dk(&formatted, &opts), formatted);

    // Code actions never fail on clean code.
    assert!(a.code_actions(Range::new(Position::new(0, 0), Position::new(1, 0))).is_empty());
}

#[test]
fn dk_lsp_protocol_semantic_tokens_symbols_and_type_definition() {
    let mut client = TestClient::start();
    let uri = test_uri("proto_sem.dk");
    client.notify::<DidOpenTextDocument>(DidOpenTextDocumentParams {
        text_document: TextDocumentItem {
            uri: uri.clone(),
            language_id: "dark".into(),
            version: 1,
            text: DK_SEM_SRC.into(),
        },
    });
    let diags = client.recv_diagnostics();
    assert!(diags.diagnostics.is_empty(), "{:?}", diags.diagnostics);

    let toks = client
        .request::<lsp_types::request::SemanticTokensFullRequest>(lsp_types::SemanticTokensParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("semantic tokens");
    let lsp_types::SemanticTokensResult::Tokens(t) = toks else { panic!("tokens") };
    assert!(!t.data.is_empty());

    let syms = client
        .request::<lsp_types::request::DocumentSymbolRequest>(lsp_types::DocumentSymbolParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("document symbols");
    let lsp_types::DocumentSymbolResponse::Nested(n) = syms else { panic!("nested") };
    assert_eq!(n.len(), 4);

    let p_use = find_pos(DK_SEM_SRC, "p.x");
    let td = client
        .request::<lsp_types::request::GotoTypeDefinition>(lsp_types::request::GotoTypeDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: p_use,
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        })
        .expect("type definition");
    let GotoDefinitionResponse::Scalar(loc) = td else { panic!("scalar") };
    assert_eq!(loc.range.start.line, 0);

    let refs = client
        .request::<lsp_types::request::References>(lsp_types::ReferenceParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                position: find_pos(DK_SEM_SRC, "total := a"),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: lsp_types::ReferenceContext { include_declaration: true },
        })
        .expect("references");
    assert_eq!(refs.len(), 2);
}

#[test]
fn dk_dot_member_completion_lists_fields_and_extension_methods() {
    let src = "\
Point :: struct { x: i32, y: i32 }

extend Point {
    norm :: fn(self) -> i32 = self.x + self.y
}

main :: fn() -> i32 {
    p := Point.{ x = 1, y = 2 }
    q := p.
    return 0
}
";
    let a = dk_analyze("sem_dot.dk", src);
    let at = find_pos(src, "p.\n");
    let items = a.completion(Position::new(at.line, at.character + 2));
    let labels: Vec<_> = items.iter().map(|i| i.label.as_str()).collect();
    assert!(labels.contains(&"x") && labels.contains(&"y"), "fields missing: {labels:?}");
    assert!(labels.contains(&"norm"), "method missing: {labels:?}");

    // Tag completion after a bare dot.
    let tag_src = "f :: fn() {\n    x := .\n}\n";
    let t = dk_analyze("sem_tag.dk", tag_src);
    let p = find_pos(tag_src, ".\n");
    let items = t.completion(Position::new(p.line, p.character + 1));
    assert!(items.iter().any(|i| i.label == "wrap") && items.iter().any(|i| i.label == "some"));
}

#[test]
fn dk_std_method_completion_resolves_prototype_and_docs() {
    let src = "f :: fn(dst: Slice(u8)) {\n    n := dst.\n}\n";
    let a = dk_analyze("sem_std_dot.dk", src);
    let at = find_pos(src, "dst.\n");
    let items = a.completion(Position::new(at.line, at.character + 4));
    let len = items.iter().find(|i| i.label == "len").expect("`len` method on Slice");
    // Prototype is the declaration (not the attribute line like `@inline(.always)`).
    let sig = len.detail.clone().expect("prototype detail");
    assert!(sig.starts_with("len ::") && sig.contains("fn("), "{sig}");
    assert!(!sig.contains('@'), "{sig}");
    // Docs resolve lazily with the prototype in a code block.
    let resolved = a.resolve_completion(len.clone());
    let Some(lsp_types::Documentation::MarkupContent(m)) = resolved.documentation else {
        panic!("expected resolved docs");
    };
    assert!(m.value.starts_with("```dark"), "{}", m.value);
    assert!(m.value.contains("len ::"), "{}", m.value);
}

#[test]
fn dk_completion_hides_inaccessible_private_members() {
    let dir = std::env::temp_dir().join(format!("dark_lsp_vis_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("lib.dk"),
        "Secret :: struct {\n    @private(file) hidden: i32,\n    @private pkg: i32,\n    shown: i32,\n}\n\nextend Secret {\n    @private(file) hid :: fn(self) -> i32 = self.hidden\n    @private pk :: fn(self) -> i32 = self.pkg\n    pub :: fn(self) -> i32 = self.shown\n}\n\nmake :: fn() -> Secret = Secret.{ hidden = 1, pkg = 2, shown = 3 }\n\n@private(file) fileOnly :: fn() {}\n",
    )
    .unwrap();
    let main_src = "use .lib\n\nmain :: fn() {\n    s := make()\n    n := s.\n}\n";
    let main_path = dir.join("main.dk");
    std::fs::write(&main_path, main_src).unwrap();
    let uri = dark_lang_lsp::workspace::path_to_uri(&main_path).unwrap();
    let a = dark_lang_lsp::frontend_doc::DkAnalysis::analyze(uri, main_src);

    let at = find_pos(main_src, "s.\n");
    let items = a.completion(Position::new(at.line, at.character + 2));
    let labels: Vec<&str> = items.iter().map(|i| i.label.as_str()).collect();
    assert!(labels.contains(&"shown") && labels.contains(&"pub"), "{labels:?}");
    assert!(labels.contains(&"pkg") && labels.contains(&"pk"), "package-visible hidden: {labels:?}");
    assert!(!labels.contains(&"hidden"), "file-private field leaked: {labels:?}");
    assert!(!labels.contains(&"hid"), "file-private method leaked: {labels:?}");

    let ids = a.completion(Position::new(3, 4));
    assert!(!ids.iter().any(|i| i.label == "fileOnly"), "file-private fn leaked");
    let _ = std::fs::remove_dir_all(&dir);
}

fn open_dk(client: &TestClient, uri: &Uri, version: i32, text: &str) {
    client.notify::<DidOpenTextDocument>(lsp_types::DidOpenTextDocumentParams {
        text_document: lsp_types::TextDocumentItem {
            uri: uri.clone(),
            language_id: "dark".to_owned(),
            version,
            text: text.to_owned(),
        },
    });
}

#[test]
fn a_request_cancelled_while_queued_is_answered_without_running() {
    let client = TestClient::start();
    let uri = test_uri("cancel.dk");
    // The server is busy analysing this while the next three messages arrive and queue up behind it.
    open_dk(&client, &uri, 1, "add :: fn(a: i32, b: i32) -> i32 = a + b\n");
    let hover = |id: i32| {
        Message::Request(Request::new(
            RequestId::from(id),
            "textDocument/hover".to_owned(),
            serde_json::json!({
                "textDocument": { "uri": uri.as_str() },
                "position": { "line": 0, "character": 1 }
            }),
        ))
    };
    client.conn.sender.send(hover(100)).unwrap();
    client
        .conn
        .sender
        .send(Message::Notification(Notification::new(
            "$/cancelRequest".to_owned(),
            serde_json::json!({ "id": 100 }),
        )))
        .unwrap();
    client.conn.sender.send(hover(101)).unwrap();
    let mut answers = std::collections::HashMap::new();
    while answers.len() < 2 {
        if let Message::Response(r) = client.conn.receiver.recv().expect("server channel open") {
            answers.insert(r.id.to_string(), r.error.map(|e| e.code));
        }
    }
    // -32800 is LSP's RequestCancelled; the other request is answered normally.
    assert_eq!(answers["100"], Some(-32800), "{answers:?}");
    assert_eq!(answers["101"], None, "{answers:?}");
    client.shutdown();
}

#[test]
fn saving_a_file_refreshes_the_diagnostics_of_other_open_files() {
    let dir = std::env::temp_dir().join(format!("dark_lsp_it_refresh_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib_src = "helper :: fn() -> i32 = 1\n";
    let main_src = "use .lib.{ helper }\n\nmain :: fn() -> i32 = helper()\n";
    std::fs::write(dir.join("lib.dk"), lib_src).unwrap();
    std::fs::write(dir.join("main.dk"), main_src).unwrap();
    let lib = Uri::from_str(&format!("file://{}", dir.join("lib.dk").display())).unwrap();
    let main = Uri::from_str(&format!("file://{}", dir.join("main.dk").display())).unwrap();

    let client = TestClient::start();
    open_dk(&client, &lib, 1, lib_src);
    let _ = client.recv_diagnostics();
    open_dk(&client, &main, 1, main_src);
    let first = client.recv_diagnostics();
    assert!(first.diagnostics.iter().all(|d| d.severity != Some(lsp_types::DiagnosticSeverity::ERROR)), "{first:?}");

    // `lib.dk` loses `helper`, and is saved: `main.dk` must now report the broken import.
    let broken = "other :: fn() -> i32 = 2\n";
    client.notify::<DidChangeTextDocument>(lsp_types::DidChangeTextDocumentParams {
        text_document: lsp_types::VersionedTextDocumentIdentifier { uri: lib.clone(), version: 2 },
        content_changes: vec![TextDocumentContentChangeEvent { range: None, range_length: None, text: broken.to_owned() }],
    });
    client.notify::<lsp_types::notification::DidSaveTextDocument>(lsp_types::DidSaveTextDocumentParams {
        text_document: lsp_types::TextDocumentIdentifier { uri: lib.clone() },
        text: Some(broken.to_owned()),
    });
    // Wait for it, but never forever: a missing refresh must fail the test, not hang it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut main_errors = None;
    while main_errors.is_none() {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        match client.conn.receiver.recv_timeout(left) {
            Ok(Message::Notification(n)) if n.method == PublishDiagnostics::METHOD => {
                let d: PublishDiagnosticsParams = serde_json::from_value(n.params).unwrap();
                if d.uri == main {
                    main_errors = Some(d.diagnostics);
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    let main_errors = main_errors.expect("main.dk was re-analysed after lib.dk was saved");
    assert!(
        main_errors.iter().any(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR)),
        "{main_errors:?}"
    );
    client.shutdown();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_server_asks_the_client_to_watch_dk_files_when_it_can() {
    let mut params = InitializeParams::default();
    params.capabilities.workspace = Some(lsp_types::WorkspaceClientCapabilities {
        did_change_watched_files: Some(lsp_types::DidChangeWatchedFilesClientCapabilities {
            dynamic_registration: Some(true),
            relative_pattern_support: None,
        }),
        ..Default::default()
    });
    let client = TestClient::start_with(params);
    let registration = loop {
        if let Message::Request(r) = client.conn.receiver.recv().expect("server channel open") {
            break r;
        }
    };
    assert_eq!(registration.method, "client/registerCapability");
    let text = registration.params.to_string();
    assert!(text.contains("workspace/didChangeWatchedFiles") && text.contains("**/*.dk"), "{text}");
    client.shutdown();
}

#[test]
fn a_foreign_import_reports_progress_to_clients_that_show_it() {
    let mut params = InitializeParams::default();
    params.capabilities.window = Some(lsp_types::WindowClientCapabilities {
        work_done_progress: Some(true),
        ..Default::default()
    });
    let client = TestClient::start_with(params);
    let uri = test_uri("progress.dk");
    open_dk(&client, &uri, 1, "c :: use @c(\"stdio.h\")\n\nmain :: fn() -> i32 = 0\n");
    let (mut created, mut began, mut ended) = (false, false, false);
    while !ended {
        match client.conn.receiver.recv().expect("server channel open") {
            Message::Request(r) if r.method == "window/workDoneProgress/create" => created = true,
            Message::Notification(n) if n.method == "$/progress" => {
                let kind = n.params["value"]["kind"].as_str().unwrap_or_default().to_owned();
                match kind.as_str() {
                    "begin" => began = true,
                    "end" => ended = true,
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert!(created && began && ended);
    client.shutdown();
}

#[test]
fn will_save_wait_until_formats_dk_on_save_and_respects_config() {
    let mut client = TestClient::start();
    let uri = test_uri("fmt_on_save.dk");
    open_dk(&client, &uri, 1, "add::fn(a:i64,b:i64)->i64{\nreturn a+b\n}\n");
    let _ = client.recv_diagnostics();

    // 1. By default (`formatOnSave = true`), `textDocument/willSaveWaitUntil` returns formatted edits.
    let edits = client
        .request::<lsp_types::request::WillSaveWaitUntil>(lsp_types::WillSaveTextDocumentParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            reason: lsp_types::TextDocumentSaveReason::MANUAL,
        })
        .expect("willSaveWaitUntil edits");
    assert_eq!(edits.len(), 1);
    assert_eq!(
        edits[0].new_text,
        "add :: fn(a: i64, b: i64) -> i64 {\n    return a + b\n}\n"
    );

    // 2. Disabling `formatOnSave` via `workspace/didChangeConfiguration` suppresses save edits.
    client.notify::<lsp_types::notification::DidChangeConfiguration>(
        lsp_types::DidChangeConfigurationParams {
            settings: serde_json::json!({ "dark": { "formatOnSave": false } }),
        },
    );
    let disabled = client.request::<lsp_types::request::WillSaveWaitUntil>(
        lsp_types::WillSaveTextDocumentParams {
            text_document: TextDocumentIdentifier { uri: uri.clone() },
            reason: lsp_types::TextDocumentSaveReason::MANUAL,
        },
    );
    assert!(disabled.is_none(), "expected no edits when formatOnSave is false, got {disabled:?}");

    client.shutdown();
}

#[test]
fn stdlib_build_workspace_has_zero_lsp_errors() {
    let ws_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../frontend/src/stdlib/std/build/workspace.dk")
        .canonicalize()
        .unwrap();
    let uri = lsp_types::Uri::from_str(&format!("file://{}", ws_path.display())).unwrap();
    let text = std::fs::read_to_string(&ws_path).unwrap();
    let analysis = dark_lang_lsp::frontend_doc::DkAnalysis::analyze(uri, &text);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
        .collect();
    assert!(
        errors.is_empty(),
        "expected 0 LSP errors in std/build/workspace.dk, got {}:\n{:#?}",
        errors.len(),
        errors
    );
}

#[test]
fn stdlib_core_algo_has_zero_lsp_errors() {
    let algo_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../frontend/src/stdlib/std/core/algo.dk")
        .canonicalize()
        .unwrap();
    let uri = lsp_types::Uri::from_str(&format!("file://{}", algo_path.display())).unwrap();
    let text = std::fs::read_to_string(&algo_path).unwrap();
    let analysis = dark_lang_lsp::frontend_doc::DkAnalysis::analyze(uri, &text);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
        .collect();
    assert!(
        errors.is_empty(),
        "expected 0 LSP errors in std/core/algo.dk, got {}:\n{:#?}",
        errors.len(),
        errors
    );
}



#[test]
fn dk_semantic_tokens_colour_interpolation_holes_as_code() {
    let src = "main :: fn() {\n    count := 7\n    s := f\"n = {count} done\"\n}\n";
    let a = dk_analyze("sem_interp.dk", src);
    let toks = a.semantic_tokens();
    // absolute (line, col, len, type) of every token
    let (mut line, mut col) = (0u32, 0u32);
    let mut found = Vec::new();
    for t in &toks.data {
        if t.delta_line > 0 {
            line += t.delta_line;
            col = t.delta_start;
        } else {
            col += t.delta_start;
        }
        found.push((line, col, t.length, t.token_type));
    }
    let row = 2u32; // `s := f"n = {count} done"`
    let text = src.lines().nth(row as usize).unwrap();
    let count_col = text.find("{count}").unwrap() as u32 + 1;
    let on_row: Vec<_> = found.iter().filter(|t| t.0 == row).collect();
    // `count` inside the hole is a variable (4), not covered by a string token (9)
    assert!(
        on_row.iter().any(|t| t.1 == count_col && t.2 == 5 && t.3 == 4),
        "hole not coloured as a variable: {on_row:?}"
    );
    assert!(
        !on_row.iter().any(|t| t.3 == 9 && t.1 <= count_col && count_col < t.1 + t.2),
        "string token covers the hole: {on_row:?}"
    );
    // the text on both sides of the hole is still a string
    let n_col = text.find("f\"n = ").unwrap() as u32;
    assert!(on_row.iter().any(|t| t.3 == 9 && t.1 <= n_col + 2 && n_col + 2 < t.1 + t.2), "{on_row:?}");
    let done_col = text.find(" done").unwrap() as u32 + 1;
    assert!(on_row.iter().any(|t| t.3 == 9 && t.1 <= done_col && done_col < t.1 + t.2), "{on_row:?}");
}

#[test]
fn contract_ops_have_hover_and_completion() {
    let ws = WorkspaceIndex::new();
    let src = "\
func.func @f(%ok: i1) {
  contract.requires %ok, \"what the caller owes\"
  contract.ensures %ok, \"what the function owes\"
  func.return
}
";
    let analysis = Analysis::analyze(test_uri("contract.dil"), src, AnalysisConfig::default());
    for (op, word) in [("contract.requires", "`pre`"), ("contract.ensures", "`post`")] {
        let at = find_pos(src, op);
        let hover = handlers::hover::handle(&analysis, Position::new(at.line, at.character + 2)).expect(op);
        let HoverContents::Markup(m) = hover.contents else { panic!("markup") };
        assert!(m.value.contains(word), "{op}: {}", m.value);
    }
    let at = find_pos(src, "requires %ok");
    let items = completion_items(handlers::completion::handle(&analysis, &ws, at).expect("completion after `contract.`"));
    for op in ["contract.requires", "contract.ensures"] {
        assert!(items.iter().any(|i| i.label == op), "{op} in {:?}", items.iter().map(|i| &i.label).collect::<Vec<_>>());
    }
}
