//! Workspace-wide symbol index for `.dil` source files and `.dilm` compiled module interfaces.
//!
//! Backed by `dark_lang_adt::map::ConcurrentMap` for lock-free concurrent reads and per-URI updates.

use std::{
    path::Path,
    str::FromStr,
    sync::Arc,
};

use dark_lang_adt::{map::ConcurrentMap, sync_bump::SyncBump};
use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_diagnostics::{basic::Diagnostic, consumer::Consumer};

struct DiscardConsumer;

impl Consumer for DiscardConsumer {
    fn consume(&self, _d: Diagnostic) -> std::io::Result<()> {
        Ok(())
    }
}
use dark_lang_dil::{
    lexer::lex::lex,
    parser::{
        convert::convert,
        cst::parse_cst,
        ir::{context::Context, dilm::DilmFile},
    },
};
use lsp_types::{Location, Position, Range, Uri};

use crate::{
    analysis::{Analysis, shared_context},
    document::LineIndex,
    index::{DocumentIndex, SymbolKindTag},
};

/// A single exported or top-level symbol in the workspace.
#[derive(Debug, Clone)]
pub struct WorkspaceSymbol {
    pub name: String,
    pub qualified: String,
    pub kind: SymbolKindTag,
    pub uri: Uri,
    pub range: Range,
    pub container: Option<String>,
    pub signature: String,
}

/// Workspace index storing symbols keyed by document [`Uri`] plus a reverse symbol-name index
/// for `O(1)` cross-file definition lookup.
#[derive(Default)]
pub struct WorkspaceIndex {
    by_uri: ConcurrentMap<Uri, Vec<WorkspaceSymbol>>,
    by_name: ConcurrentMap<String, Vec<Location>>,
}

impl WorkspaceIndex {
    pub fn new() -> Self {
        Self::default()
    }

    fn replace_uri_symbols(&self, uri: Uri, syms: Vec<WorkspaceSymbol>) {
        // Remove stale entries from reverse index first.
        if let Some((_, old)) = self.by_uri.remove(&uri) {
            for sym in old {
                self.remove_from_reverse(&sym.name, &uri);
                if sym.qualified != sym.name {
                    self.remove_from_reverse(&sym.qualified, &uri);
                }
            }
        }
        // Insert new entries into reverse index.
        for sym in &syms {
            let loc = Location {
                uri: sym.uri.clone(),
                range: sym.range,
            };
            self.by_name
                .entry(sym.name.clone())
                .or_default()
                .push(loc.clone());
            if sym.qualified != sym.name {
                self.by_name
                    .entry(sym.qualified.clone())
                    .or_default()
                    .push(loc);
            }
        }
        self.by_uri.insert(uri, syms);
    }

    fn remove_from_reverse(&self, key: &str, uri: &Uri) {
        let mut should_remove = false;
        if let Some(mut list) = self.by_name.get_mut(key) {
            list.retain(|loc| &loc.uri != uri);
            should_remove = list.is_empty();
        }
        if should_remove {
            self.by_name.remove(key);
        }
    }

    /// Replaces the indexed symbols for `analysis.uri` from an up-to-date [`Analysis`].
    pub fn index_analysis(&self, analysis: &Analysis) {
        let mut syms = Vec::with_capacity(analysis.index.symbols.len());
        for entry in analysis.index.symbols.values() {
            let Some(span) = entry.def_span.or(entry.op_span) else {
                continue;
            };
            let range = analysis.line_index.range(&analysis.source, span);
            let container = entry
                .qualified
                .rsplit_once("::")
                .map(|(prefix, _)| prefix.to_owned());
            syms.push(WorkspaceSymbol {
                name: entry.name.clone(),
                qualified: entry.qualified.clone(),
                kind: entry.kind,
                uri: analysis.uri.clone(),
                range,
                container,
                signature: entry.signature.clone(),
            });
        }
        syms.sort_by(|a, b| a.qualified.cmp(&b.qualified));
        self.replace_uri_symbols(analysis.uri.clone(), syms);
    }

    /// Removes all symbols belonging to `uri` (e.g. if a file is deleted).
    pub fn remove_uri(&self, uri: &Uri) {
        if let Some((_, old)) = self.by_uri.remove(uri) {
            for sym in old {
                self.remove_from_reverse(&sym.name, uri);
                if sym.qualified != sym.name {
                    self.remove_from_reverse(&sym.qualified, uri);
                }
            }
        }
    }

    /// Returns all locations across the workspace defining a symbol matching `name` (either bare or
    /// qualified) in `O(1)` via the reverse index.
    pub fn find_symbol_locations(&self, name: &str) -> Vec<Location> {
        self.by_name
            .get(name)
            .map(|entry| entry.value().clone())
            .unwrap_or_default()
    }

    /// Returns a snapshot of all indexed workspace symbols.
    pub fn all_symbols(&self) -> Vec<WorkspaceSymbol> {
        let mut out = Vec::new();
        for entry in self.by_uri.iter() {
            out.extend(entry.value().iter().cloned());
        }
        out.sort_by(|a, b| {
            a.qualified
                .cmp(&b.qualified)
                .then_with(|| a.uri.as_str().cmp(b.uri.as_str()))
        });
        out
    }

    /// Recursively scans `root` for `.dil` and `.dilm` files, skipping `target/` and `.git/`.
    /// Reuses the shared compiler [`Context`] so dialects are never re-initialized per file.
    pub fn scan_root(&self, root: &Path) {
        self.scan_root_with_context(root, shared_context());
    }

    /// Recursively scans `root` using caller-provided shared `ctx`.
    pub fn scan_root_with_context(&self, root: &Path, ctx: Arc<Context>) {
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if matches!(name, "target" | ".git" | "node_modules") {
                        continue;
                    }
                }
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                match path.extension().and_then(|e| e.to_str()) {
                    Some("dil") => self.index_dil_file(&path, &ctx),
                    Some("dilm") => self.index_dilm_file(&path),
                    Some("dk") => self.index_dk_file(&path),
                    _ => {}
                }
            }
        }
    }

    fn index_dil_file(&self, path: &Path, ctx: &Arc<Context>) {
        let Some(uri) = path_to_uri(path) else {
            return;
        };
        if self.by_uri.contains_key(&uri) {
            return;
        }
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        // Fast parse-only indexing (no verification passes needed for workspace symbol discovery).
        let line_index = LineIndex::new(&text);
        let consumer: Arc<dyn Consumer> = Arc::new(DiscardConsumer);
        let codes = dark_lang_diagnostics::code_registry();
        let src_mgr = Arc::new(SourceManager::from_string(uri.as_str(), text.clone()));
        let buf = lex(ctx.value_store().clone(), src_mgr, consumer.clone(), codes.clone());
        let bump = SyncBump::new();
        let parsed = parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);
        let buf = Arc::new(buf);
        let converted = convert(ctx, buf.clone(), &parsed.cst, parsed.registry, &consumer, codes);
        let doc_index = DocumentIndex::build(&buf, &parsed.cst, ctx, &converted.module);

        let mut syms = Vec::with_capacity(doc_index.symbols.len());
        for entry in doc_index.symbols.values() {
            let Some(span) = entry.def_span.or(entry.op_span) else {
                continue;
            };
            let container = entry
                .qualified
                .rsplit_once("::")
                .map(|(prefix, _)| prefix.to_owned());
            syms.push(WorkspaceSymbol {
                name: entry.name.clone(),
                qualified: entry.qualified.clone(),
                kind: entry.kind,
                uri: uri.clone(),
                range: line_index.range(&text, span),
                container,
                signature: entry.signature.clone(),
            });
        }
        self.replace_uri_symbols(uri, syms);
    }

    /// Indexes top-level declarations of Dark (`.dk`) source `text` for `uri` with a fast
    /// parse-free line scan (no compiler session needed for workspace symbol discovery).
    pub fn index_dk_text(&self, uri: &Uri, text: &str) {
        let line_index = LineIndex::new(text);
        let mut syms = Vec::new();
        let mut offset = 0usize;
        for line in text.split_inclusive('\n') {
            let start = offset;
            offset += line.len();
            let b = line.as_bytes();
            if b.is_empty() || !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
                continue;
            }
            let end = b
                .iter()
                .position(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
                .unwrap_or(b.len());
            let name = &line[..end];
            let rest = line[end..].trim_start();
            let (kind, rhs) = if let Some(r) = rest.strip_prefix("::") {
                let r = r.trim_start();
                let kind = if r.starts_with("fn") {
                    SymbolKindTag::Function
                } else if r.starts_with("struct")
                    || r.starts_with("enum")
                    || r.starts_with("union")
                    || r.starts_with("trait")
                {
                    SymbolKindTag::TypeDef
                } else if r.starts_with("use") {
                    continue;
                } else {
                    SymbolKindTag::Global
                };
                (kind, r)
            } else if rest.starts_with(":=") || rest.starts_with(':') {
                (SymbolKindTag::Global, rest)
            } else {
                continue;
            };
            let sp = dark_lang_diagnostics::span::Span::new(start, start + end);
            syms.push(WorkspaceSymbol {
                name: name.to_owned(),
                qualified: name.to_owned(),
                kind,
                uri: uri.clone(),
                range: line_index.range(text, sp),
                container: None,
                signature: format!("{name} :: {}", rhs.trim_end().chars().take(60).collect::<String>()),
            });
        }
        self.replace_uri_symbols(uri.clone(), syms);
    }

    fn index_dk_file(&self, path: &Path) {
        let Some(uri) = path_to_uri(path) else {
            return;
        };
        if self.by_uri.contains_key(&uri) {
            return;
        }
        if let Ok(text) = std::fs::read_to_string(path) {
            self.index_dk_text(&uri, &text);
        }
    }

    fn index_dilm_file(&self, path: &Path) {
        let Some(uri) = path_to_uri(path) else {
            return;
        };
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let Ok(dilm) = DilmFile::open(bytes) else {
            return;
        };
        let container = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(ToOwned::to_owned);
        let syms: Vec<WorkspaceSymbol> = dilm
            .items()
            .iter()
            .map(|item| {
                let kind = match item.op.as_str() {
                    "func.func" => SymbolKindTag::Function,
                    "type.def" => SymbolKindTag::TypeDef,
                    "builtin.module" => SymbolKindTag::Module,
                    op if op.ends_with(".global") => SymbolKindTag::Global,
                    _ => SymbolKindTag::Other,
                };
                let (sym_uri, range) = match &item.source {
                    Some(src) => {
                        let target_uri = path_to_uri(Path::new(&src.file))
                            .unwrap_or_else(|| uri.clone());
                        let r = Range::new(
                            Position::new(src.line.saturating_sub(1), src.col.saturating_sub(1)),
                            Position::new(
                                src.end_line.saturating_sub(1),
                                src.end_col.saturating_sub(1),
                            ),
                        );
                        (target_uri, r)
                    }
                    None => (uri.clone(), Range::new(Position::new(0, 0), Position::new(0, 0))),
                };
                WorkspaceSymbol {
                    name: item.name.clone(),
                    qualified: item.name.clone(),
                    kind,
                    uri: sym_uri,
                    range,
                    container: container.clone(),
                    signature: format!("{} @{} (.dilm)", item.op, item.name),
                }
            })
            .collect();
        self.replace_uri_symbols(uri, syms);
    }
}

/// Converts a filesystem path into a `file://` [`Uri`].
pub fn path_to_uri(path: &Path) -> Option<Uri> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let s = abs.to_str()?;
    let encoded = s.replace(' ', "%20");
    let raw = if encoded.starts_with('/') {
        format!("file://{encoded}")
    } else {
        format!("file:///{encoded}")
    };
    Uri::from_str(&raw).ok()
}

/// Converts a `file://` [`Uri`] back to a filesystem path when possible.
pub fn uri_to_path(uri: &Uri) -> Option<std::path::PathBuf> {
    let rest = uri.as_str().strip_prefix("file://")?;
    let decoded = rest.replace("%20", " ");
    Some(std::path::PathBuf::from(decoded))
}
