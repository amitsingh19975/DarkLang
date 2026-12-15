//! Lazy side-channel doc extraction from `TokenizedBuffer.comments` + CST nodes + `@doc(...)`.
//!
//! Zero cost during normal compilation: nothing here runs unless docs or doc diagnostics are
//! explicitly requested (LSP, `dark doc`, `dark test --doc`, `dark check --doc`, or `core/meta`).

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{CommentEntry, CommentKind, TokenIndex};
use dark_lang_diagnostics::span::Span;

use crate::ids::CommonIds;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};

use super::model::{CalloutKind, DocBlock, DocCallout, DocDiagnostic, FnDoc, LineMap};

/// Returns true iff there are zero newlines between `comment_end` and `target_start`
/// (only horizontal whitespace may sit between a doc comment and the item it documents).
fn is_adjacent_before(source: &str, comment_end: u32, target_start: u32) -> bool {
    let start = comment_end as usize;
    let end = target_start as usize;
    if start > end || end > source.len() {
        return false;
    }
    let between = &source.as_bytes()[start..end];
    between.iter().all(|&b| matches!(b, b' ' | b'\t'))
}

/// Returns the index in `tokens.comments` of the single `OuterDoc` comment immediately preceding
/// `target_start` with no blank line or intervening comment, if any.
fn adjacent_outer_doc_index(tokens: &Tokens, target_start: u32) -> Option<usize> {
    let before = tokens.comments_before(target_start);
    let idx = before.len().checked_sub(1)?;
    let entry = before[idx];
    if entry.kind != CommentKind::OuterDoc || !entry.own_line {
        return None;
    }
    if is_adjacent_before(tokens.source.as_str(), entry.span.end_u32(), target_start) {
        Some(idx)
    } else {
        None
    }
}

/// First token byte offset of a CST node, if it has any tokens.
fn node_start_offset(tokens: &Tokens, tree: &Tree, node: NodeId) -> Option<u32> {
    let n = tree.cst.node(node);
    if n.children.is_empty() || !n.token.is_valid() {
        return None;
    }
    Some(tokens.get_token_offset(n.token.start_index()))
}

/// Collects all `OuterDoc` comment indices attached to a declaration or member node `node`:
/// - any `OuterDoc` immediately before the node's start (before `@attrs` if present, else before the item),
/// - any `OuterDoc` stacked between `@attr` / `#[...]` children in the node's `Attrs` slot,
/// - any `OuterDoc` immediately after the last `@attr` before the item's own first token.
fn collect_attached_outer_docs(
    tokens: &Tokens,
    tree: &Tree,
    node: NodeId,
    out: &mut Vec<usize>,
) {
    let Some(start) = node_start_offset(tokens, tree, node) else {
        return;
    };
    let kind = tree.kind(node);
    // Nodes whose slot 0 is `Attrs | None`: Const, Var, Param, Field, CtField, UsingField, Variant.
    let attrs_slot = matches!(
        kind,
        K::Const | K::Var | K::Param | K::Field | K::CtField | K::UsingField | K::Variant
    )
    .then(|| tree.child(node, 0))
    .filter(|&a| tree.kind(a) == K::Attrs);

    if let Some(attrs) = attrs_slot {
        // 0. Doc immediately before the node / `Attrs` block itself (covers grouped `@(a, b)` where
        //    the first `Attr` child starts after `@(` rather than at `@`).
        if let Some(idx) = adjacent_outer_doc_index(tokens, start)
            && !out.contains(&idx)
        {
            out.push(idx);
        }
        // 1. Doc before each individual attribute in `Attrs`.
        for a in tree.nodes(attrs) {
            if let Some(a_start) = node_start_offset(tokens, tree, a)
                && let Some(idx) = adjacent_outer_doc_index(tokens, a_start)
                && !out.contains(&idx)
            {
                out.push(idx);
            }
        }
        // 2. Doc between the last attribute and the declaration's own first token (e.g. name / mode / `using`).
        let attrs_span = tree.cst.node(attrs).token;
        let next_tok_idx = attrs_span.end_index().value() + 1;
        let node_span = tree.cst.node(node).token;
        if next_tok_idx <= node_span.end_index().value() {
            let after_attrs = tokens.get_token_offset(TokenIndex::new(next_tok_idx));
            if let Some(idx) = adjacent_outer_doc_index(tokens, after_attrs)
                && !out.contains(&idx)
            {
                out.push(idx);
            }
        }
    } else if let Some(idx) = adjacent_outer_doc_index(tokens, start) {
        out.push(idx);
    }
}

/// Parsed `@doc(...)` attributes on a declaration's `Attrs` node.
#[derive(Default)]
struct DocAttrData {
    texts: Vec<(String, Span)>,
    hidden: bool,
    opaque: bool,
    diagnostics: Vec<DocDiagnostic>,
}

fn extract_doc_attrs(
    tokens: &Tokens,
    tree: &Tree,
    common: &CommonIds,
    source_path: Option<&Path>,
    node: NodeId,
) -> DocAttrData {
    let mut data = DocAttrData::default();
    if !matches!(
        tree.kind(node),
        K::Const | K::Var | K::Param | K::Field | K::CtField | K::UsingField | K::Variant
    ) {
        return data;
    }
    let attrs = tree.child(node, 0);
    if tree.kind(attrs) != K::Attrs {
        return data;
    }
    let source = tokens.source.as_str();
    let span_of = |n: NodeId| -> Span {
        let cn = tree.cst.node(n);
        if cn.children.is_empty() || !cn.token.is_valid() {
            return Span::new(0, 0);
        }
        let s = tokens.get_token_offset(cn.token.start_index()) as usize;
        let last = cn.token.end_index();
        let e = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
        Span::new(s, e)
    };

    for attr in tree.nodes(attrs) {
        if tree.kind(attr) != K::Attr {
            continue;
        }
        let mut children = tree.nodes(attr);
        let Some(name_node) = children.next() else {
            continue;
        };
        let is_doc = tree.kind(name_node) == K::Name
            && tree.token(name_node).is_some_and(|at| {
                tokens.get_kind(at) == Tok::Identifier && tokens.get_identifier(at) == common.doc
            });
        if !is_doc {
            continue;
        }
        let args: Vec<NodeId> = children.collect();
        if args.is_empty() {
            data.diagnostics.push(DocDiagnostic::InvalidDocAttr {
                span: span_of(attr),
                what: "requires a string, `hidden`, or `include = \"path\"`".to_owned(),
            });
            continue;
        }
        for arg in args {
            match tree.kind(arg) {
                K::Str => {
                    if let Some(tok) = tree.token(arg)
                        && tokens.get_kind(tok) == Tok::StringLiteral
                    {
                        let id = tokens.get_string_literal(tok);
                        let text = tokens.value_store.string_literals().get(id);
                        data.texts.push((text.to_owned(), span_of(arg)));
                    }
                }
                K::Name => {
                    let ident = tree
                        .token(arg)
                        .filter(|&at| tokens.get_kind(at) == Tok::Identifier)
                        .map(|at| tokens.get_identifier(at));
                    if ident == Some(common.hidden) {
                        data.hidden = true;
                    } else if ident == Some(common.opaque) {
                        data.opaque = true;
                    } else {
                        data.diagnostics.push(DocDiagnostic::InvalidDocAttr {
                            span: span_of(arg),
                            what: format!(
                                "unknown option `{}`; expected `hidden`, `opaque`, a string, or `include = \"path\"`",
                                source
                                    .get(span_of(arg).start()..span_of(arg).end())
                                    .unwrap_or("")
                            ),
                        });
                    }
                }
                K::NamedArg => {
                    let key_node = tree.child(arg, 0);
                    let val_node = tree.child(arg, 1);
                    let is_include = tree.kind(key_node) == K::Name
                        && tree.token(key_node).is_some_and(|at| {
                            tokens.get_kind(at) == Tok::Identifier
                                && tokens.get_identifier(at) == common.include
                        });
                    if !is_include {
                        data.diagnostics.push(DocDiagnostic::InvalidDocAttr {
                            span: span_of(arg),
                            what: "only `include = \"path\"` is supported as a named argument"
                                .to_owned(),
                        });
                        continue;
                    }
                    if tree.kind(val_node) != K::Str {
                        data.diagnostics.push(DocDiagnostic::InvalidDocAttr {
                            span: span_of(val_node),
                            what: "`include` expects a string file path".to_owned(),
                        });
                        continue;
                    }
                    let Some(tok) = tree.token(val_node) else {
                        continue;
                    };
                    if tokens.get_kind(tok) != Tok::StringLiteral {
                        continue;
                    }
                    let rel = tokens
                        .value_store
                        .string_literals()
                        .get(tokens.get_string_literal(tok))
                        .to_owned();
                    let resolved = match source_path.and_then(|p| p.parent()) {
                        Some(dir) => dir.join(&rel),
                        None => Path::new(&rel).to_path_buf(),
                    };
                    match std::fs::read_to_string(&resolved) {
                        Ok(contents) => data.texts.push((contents, span_of(val_node))),
                        Err(err) => data.diagnostics.push(DocDiagnostic::InvalidDocAttr {
                            span: span_of(val_node),
                            what: format!("cannot include `{rel}`: {err}"),
                        }),
                    }
                }
                _ => {
                    data.diagnostics.push(DocDiagnostic::InvalidDocAttr {
                        span: span_of(arg),
                        what: "expects a string literal, `hidden`, or `include = \"path\"`"
                            .to_owned(),
                    });
                }
            }
        }
    }
    data
}

/// Normalizes one or more raw comment entries (plus optional `@doc(...)` texts) into a [`DocBlock`]
/// with common-indent dedenting, `LineMap`, summary paragraph, and structured GFM callouts.
fn build_doc_block(
    source: &str,
    entries: &[CommentEntry],
    extra_texts: &[(String, Span)],
    hidden: bool,
    opaque: bool,
) -> Option<DocBlock> {
    if entries.is_empty() && extra_texts.is_empty() && !hidden && !opaque {
        return None;
    }

    let mut raw_markdown = String::new();
    let mut line_map = LineMap::default();
    let mut source_spans = Vec::with_capacity(entries.len() + extra_texts.len());

    // Helper: append one comment entry, stripping `///` / `//!` and dedenting common leading spaces.
    for (ei, entry) in entries.iter().enumerate() {
        source_spans.push(entry.span);
        if ei > 0 && !raw_markdown.is_empty() {
            raw_markdown.push('\n');
        }
        let chunk = source.get(entry.span.start()..entry.span.end()).unwrap_or("");
        let mut raw_lines: Vec<(usize, &str)> = Vec::new();
        let mut cursor = entry.span.start();
        for piece in chunk.split_inclusive('\n') {
            let line_no_nl = piece.trim_end_matches(['\r', '\n']);
            // Skip leading horizontal whitespace to reach `///` or `//!`.
            let ws = line_no_nl
                .bytes()
                .take_while(|&b| matches!(b, b' ' | b'\t'))
                .count();
            let after_ws = &line_no_nl[ws..];
            let prefix_len = if after_ws.starts_with("///") || after_ws.starts_with("//!") {
                3
            } else if after_ws.starts_with("//") {
                2
            } else {
                0
            };
            let content_start = cursor + ws + prefix_len;
            let content = &after_ws[prefix_len..];
            raw_lines.push((content_start, content));
            cursor += piece.len();
        }
        // Common leading spaces across all non-empty lines (standard Rust/CommonMark doc dedent).
        let min_indent = raw_lines
            .iter()
            .filter(|(_, l)| !l.trim().is_empty())
            .map(|(_, l)| l.bytes().take_while(|&b| b == b' ').count())
            .min()
            .unwrap_or(0);

        for (li, (content_start, content)) in raw_lines.iter().enumerate() {
            if li > 0 {
                raw_markdown.push('\n');
            }
            let trim_ws = if content.trim().is_empty() {
                content.len()
            } else {
                min_indent.min(content.len())
            };
            let stripped = &content[trim_ws..];
            let md_start = raw_markdown.len();
            raw_markdown.push_str(stripped);
            let md_end = raw_markdown.len();
            let src_start = content_start + trim_ws;
            let src_end = src_start + stripped.len();
            line_map.push(md_start, md_end, Span::new(src_start, src_end));
        }
    }

    for (text, span) in extra_texts {
        source_spans.push(*span);
        if !raw_markdown.is_empty() && !text.is_empty() {
            raw_markdown.push_str("\n\n");
        }
        let md_start = raw_markdown.len();
        raw_markdown.push_str(text.trim_end_matches(['\r', '\n']));
        let md_end = raw_markdown.len();
        line_map.push(md_start, md_end, *span);
    }

    let summary = extract_summary(&raw_markdown);
    let callouts = extract_callouts(&raw_markdown, &line_map);
    let (links, code_blocks) = super::markdown::scan_markdown(&raw_markdown, &line_map);

    Some(DocBlock {
        raw_markdown,
        line_map,
        summary,
        callouts,
        links,
        code_blocks,
        hidden,
        opaque,
        source_spans,
    })
}

/// Extracts the first paragraph (up to the first blank line, heading, callout, or code fence).
fn extract_summary(md: &str) -> Option<String> {
    let mut lines = Vec::new();
    for line in md.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !lines.is_empty() {
                break;
            }
            continue;
        }
        if trimmed.starts_with('#')
            || trimmed.starts_with("```")
            || trimmed.starts_with("~~~")
            || parse_callout_header(trimmed).is_some()
        {
            break;
        }
        lines.push(trimmed);
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join(" "))
    }
}

/// Parses `> [!KIND]` on a trimmed line and returns the [`CalloutKind`].
fn parse_callout_header(trimmed: &str) -> Option<CalloutKind> {
    let rest = trimmed.strip_prefix('>')?.trim_start();
    let inner = rest.strip_prefix("[!")?;
    let end = inner.find(']')?;
    let kind = CalloutKind::parse(&inner[..end])?;
    if inner[end + 1..].trim().is_empty() {
        Some(kind)
    } else {
        None
    }
}

/// Extracts all `> [!KIND]` callout blocks from normalized Markdown with exact source spans.
fn extract_callouts(md: &str, line_map: &LineMap) -> Vec<DocCallout> {
    let mut callouts = Vec::new();
    let lines: Vec<(usize, &str)> = {
        let mut out = Vec::new();
        let mut off = 0usize;
        for piece in md.split_inclusive('\n') {
            out.push((off, piece.trim_end_matches(['\r', '\n'])));
            off += piece.len();
        }
        out
    };

    let mut i = 0usize;
    let mut in_fence = false;
    while i < lines.len() {
        let (start_off, line) = lines[i];
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            i += 1;
            continue;
        }
        if !in_fence && let Some(kind) = parse_callout_header(trimmed) {
            let mut body_lines = Vec::new();
            let mut end_off = start_off + line.len();
            i += 1;
            while i < lines.len() {
                let (lo, l) = lines[i];
                let lt = l.trim_start();
                if let Some(after_gt) = lt.strip_prefix('>') {
                    let content = after_gt.strip_prefix(' ').unwrap_or(after_gt);
                    body_lines.push(content);
                    end_off = lo + l.len();
                    i += 1;
                } else {
                    break;
                }
            }
            let span = line_map
                .source_span(start_off..end_off)
                .unwrap_or(Span::new(0, 0));
            callouts.push(DocCallout {
                kind,
                body: body_lines.join("\n").trim().to_owned(),
                span,
            });
            continue;
        }
        i += 1;
    }
    callouts
}

/// Extracts the file/module-level `//!` doc comment appearing before the first declaration.
pub fn extract_file_doc(tokens: &Tokens, tree: &Tree) -> Option<DocBlock> {
    let first_decl = first_declaration_offset(tokens, tree);
    let entries: Vec<CommentEntry> = tokens
        .comments
        .iter()
        .copied()
        .filter(|c| c.kind == CommentKind::InnerDoc && c.span.end_u32() <= first_decl)
        .collect();
    build_doc_block(tokens.source.as_str(), &entries, &[], false, false)
}

/// Byte offset of the first non-empty item in `File` (or EOF when the file has no items).
fn first_declaration_offset(tokens: &Tokens, tree: &Tree) -> u32 {
    let root = tree.cst.root;
    for child in tree.nodes(root) {
        if let Some(start) = node_start_offset(tokens, tree, child) {
            return start;
        }
    }
    tokens.source.as_str().len() as u32
}

/// Extracts the [`DocBlock`] attached to any declaration or member CST node (`Const`, `Var`,
/// `Extend`, `Param`, `VariadicParam`, `IrParam`, `Field`, `CtField`, `UsingField`, `Variant`,
/// `TupleField`, `SyntaxItem`).
pub fn extract_node_doc(
    tokens: &Tokens,
    tree: &Tree,
    common: &CommonIds,
    source_path: Option<&Path>,
    node: NodeId,
) -> Option<DocBlock> {
    let mut indices = Vec::new();
    collect_attached_outer_docs(tokens, tree, node, &mut indices);
    let entries: Vec<CommentEntry> = indices.iter().map(|&i| tokens.comments[i]).collect();
    let attrs = extract_doc_attrs(tokens, tree, common, source_path, node);
    build_doc_block(
        tokens.source.as_str(),
        &entries,
        &attrs.texts,
        attrs.hidden,
        attrs.opaque,
    )
}

/// Finds the `Tok::Arrow` token immediately preceding a `Fn` node's return type `result_node`.
fn return_arrow_offset(tokens: &Tokens, tree: &Tree, result_node: NodeId) -> Option<u32> {
    let cn = tree.cst.node(result_node);
    if cn.children.is_empty() || !cn.token.is_valid() || cn.token.start_index().value() <= 0 {
        return None;
    }
    let prev = TokenIndex::new(cn.token.start_index().value() - 1);
    if tokens.get_kind(prev) == Tok::Arrow {
        Some(tokens.get_token_offset(prev))
    } else {
        None
    }
}

/// Extracts complete [`FnDoc`] (item doc, parameter docs, return doc, named tuple return field docs)
/// for a function declaration CST node (`Const` whose value is `K::Fn`).
pub fn extract_fn_doc(
    tokens: &Tokens,
    tree: &Tree,
    common: &CommonIds,
    source_path: Option<&Path>,
    decl_node: NodeId,
) -> Option<FnDoc> {
    let fn_node = if tree.kind(decl_node) == K::Fn {
        decl_node
    } else if tree.kind(decl_node) == K::Const {
        let val = tree.child(decl_node, 3);
        if tree.kind(val) == K::Fn {
            val
        } else {
            return None;
        }
    } else {
        return None;
    };

    let item = extract_node_doc(tokens, tree, common, source_path, decl_node).map(Arc::new);

    // Slot 1 of `Fn`: `Params` (or `SyntaxItems`).
    let params_node = tree.child(fn_node, 1);
    let mut params = Vec::new();
    if matches!(tree.kind(params_node), K::Params | K::SyntaxItems) {
        for p in tree.nodes(params_node) {
            if matches!(
                tree.kind(p),
                K::Param | K::VariadicParam | K::IrParam | K::SyntaxItem
            ) {
                params.push(extract_node_doc(tokens, tree, common, source_path, p).map(Arc::new));
            }
        }
    }

    // Slot 2 of `Fn`: return type (`result | None`).
    let result_node = tree.child(fn_node, 2);
    let mut inline_return: Option<(Arc<DocBlock>, Span)> = None;
    let mut return_field_docs = Vec::new();
    if tree.kind(result_node) != K::None {
        if let Some(arrow_off) = return_arrow_offset(tokens, tree, result_node)
            && let Some(idx) = adjacent_outer_doc_index(tokens, arrow_off)
        {
            let entry = tokens.comments[idx];
            if let Some(block) = build_doc_block(tokens.source.as_str(), &[entry], &[], false, false) {
                inline_return = Some((Arc::new(block), entry.span));
            }
        }
        if tree.kind(result_node) == K::Tuple {
            for elem in tree.nodes(result_node) {
                if tree.kind(elem) == K::TupleField {
                    return_field_docs.push(
                        extract_node_doc(tokens, tree, common, source_path, elem).map(Arc::new),
                    );
                }
            }
        }
    }

    // Check `> [!RETURNS]` callout in the function's top doc block.
    let callout_return = item
        .as_ref()
        .and_then(|d| d.callout(CalloutKind::Returns))
        .cloned();

    let (return_doc, duplicate_return_doc) = match (inline_return, callout_return) {
        (Some((inline_doc, inline_span)), Some(callout)) => {
            (Some(inline_doc), Some((inline_span, callout.span)))
        }
        (Some((inline_doc, _)), None) => (Some(inline_doc), None),
        (None, Some(callout)) => {
            let mut lm = LineMap::default();
            lm.push(0, callout.body.len(), callout.span);
            let summary = extract_summary(&callout.body);
            let block = DocBlock {
                raw_markdown: callout.body,
                line_map: lm,
                summary,
                callouts: Vec::new(),
                links: Vec::new(),
                code_blocks: Vec::new(),
                hidden: false,
                opaque: false,
                source_spans: vec![callout.span],
            };
            (Some(Arc::new(block)), None)
        }
        (None, None) => (None, None),
    };

    Some(FnDoc {
        item,
        params,
        return_doc,
        return_field_docs,
        duplicate_return_doc,
    })
}

/// Linear scan of a file's CST and comments to report doc diagnostics:
/// - `DetachedDocComment`: `///` not attached to any declaration/member/parameter/return type
/// - `MisplacedInnerDoc`: `//!` appearing after declarations have started
/// - `DuplicateReturnDoc`: both inline `/// -> R` and `> [!RETURNS]` on the same function
/// - `InvalidDocAttr`: malformed `@doc(...)` or unreadable `@doc(include = "...")`
pub fn check_file_docs(
    tokens: &Tokens,
    tree: &Tree,
    common: &CommonIds,
    source_path: Option<&Path>,
) -> Vec<DocDiagnostic> {
    let mut diags = Vec::new();
    let mut claimed: HashSet<usize> = HashSet::new();

    // 1. Claim leading `//!` inner doc comments before the first declaration.
    let first_decl = first_declaration_offset(tokens, tree);
    for (i, c) in tokens.comments.iter().enumerate() {
        if c.kind == CommentKind::InnerDoc && c.span.end_u32() <= first_decl {
            claimed.insert(i);
        }
    }

    // 2. Walk every CST node to claim attached `///` docs and validate `@doc` & duplicate return docs.
    for raw_id in 0..tree.len() {
        let node = NodeId::new(raw_id as i32);
        let kind = tree.kind(node);
        let attachable = matches!(
            kind,
            K::Const
                | K::Var
                | K::Extend
                | K::Param
                | K::VariadicParam
                | K::IrParam
                | K::Field
                | K::CtField
                | K::UsingField
                | K::Variant
                | K::TupleField
                | K::SyntaxItem
        );
        if attachable {
            let mut indices = Vec::new();
            collect_attached_outer_docs(tokens, tree, node, &mut indices);
            for idx in indices {
                claimed.insert(idx);
            }
            let attrs = extract_doc_attrs(tokens, tree, common, source_path, node);
            diags.extend(attrs.diagnostics);
        }
        // Inline `/// -> R` on functions and duplicate return doc check.
        if kind == K::Fn {
            let result_node = tree.child(node, 2);
            if tree.kind(result_node) != K::None
                && let Some(arrow_off) = return_arrow_offset(tokens, tree, result_node)
                && let Some(idx) = adjacent_outer_doc_index(tokens, arrow_off)
            {
                claimed.insert(idx);
            }
        }
        if kind == K::Const
            && tree.kind(tree.child(node, 3)) == K::Fn
            && let Some(fdoc) = extract_fn_doc(tokens, tree, common, source_path, node)
            && let Some((inline, callout)) = fdoc.duplicate_return_doc
        {
            diags.push(DocDiagnostic::DuplicateReturnDoc { inline, callout });
        }
    }

    // 3. Report any unclaimed `OuterDoc` / `InnerDoc` entries in source order.
    for (i, c) in tokens.comments.iter().enumerate() {
        if claimed.contains(&i) {
            continue;
        }
        match c.kind {
            CommentKind::OuterDoc => diags.push(DocDiagnostic::DetachedDocComment { span: c.span }),
            CommentKind::InnerDoc => diags.push(DocDiagnostic::MisplacedInnerDoc { span: c.span }),
            CommentKind::Plain => {}
        }
    }

    diags
}
