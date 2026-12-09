//! Semantic (type-checker backed) LSP features for Dark (`.dk`) files: resolution lookup, hover,
//! go-to-definition/type-definition, references, highlights, symbols, semantic tokens, completion,
//! folding, inlay hints, code actions and formatting.

use dark_lang_adt::map::FastMap;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::check::side::Resolution;
use dark_lang_frontend::ids::{EntityId, TypeId};
use dark_lang_frontend::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use dark_lang_frontend::types::display as ty_display;
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::types::ty::Type;
use dark_lang_frontend::units::entity::{EntityKind, Import};
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, CompletionItem, CompletionItemKind,
    Documentation, DocumentHighlight, DocumentHighlightKind, DocumentSymbol, FoldingRange,
    FoldingRangeKind, FormattingOptions, Hover, HoverContents, InlayHint, InlayHintKind,
    InlayHintLabel, InsertTextFormat, Location, MarkupContent, MarkupKind, Position, Range,
    SemanticToken, SemanticTokens, SymbolKind, TextEdit, WorkspaceEdit,
};

use crate::frontend_doc::{
    BUILTIN_DK_COMPLETIONS, DkAnalysis, entity_name_span, fn_signature_line, is_dk_keyword,
    node_span, node_text, param_node_of_fn, word_at_offset,
};

const TT_COMMENT: u32 = 0;
const TT_KEYWORD: u32 = 1;
const TT_NAMESPACE: u32 = 2;
const TT_FUNCTION: u32 = 3;
const TT_VARIABLE: u32 = 4;
const TT_TYPE: u32 = 5;
const TT_DECORATOR: u32 = 7;
const TT_NUMBER: u32 = 8;
const TT_STRING: u32 = 9;
const TT_OPERATOR: u32 = 10;
const TT_MACRO: u32 = 11;
const TT_PARAMETER: u32 = 12;
const TT_PROPERTY: u32 = 13;
const TT_ENUM_MEMBER: u32 = 14;

const MOD_DECLARATION: u32 = 1 << 0;
const MOD_READONLY: u32 = 1 << 1;
const MOD_STATIC: u32 = 1 << 2;
const MOD_DEFAULT_LIBRARY: u32 = 1 << 3;

/// A resolved name occurrence in the open file.
#[derive(Clone, Copy)]
pub(crate) struct ResolvedName {
    pub res: Resolution,
    pub span: Span,
}

impl DkAnalysis {
    fn tree_tokens(&self) -> Option<(&Tree, &Tokens)> {
        let src = self.frontend.session.sources.get(self.file);
        Some((src.tree.get()?, src.lexed.get()?))
    }

    fn name_token_span(tokens: &Tokens, tree: &Tree, n: NodeId) -> Option<Span> {
        let tok = tree.token(n)?;
        let s = tokens.get_token_offset(tok) as usize;
        Some(Span::new(s, s + tokens.get_token_text(tok).len()))
    }

    /// The span of the name a declaration node introduces.
    fn decl_name_span(tokens: &Tokens, tree: &Tree, decl: NodeId) -> Option<Span> {
        let idx = match tree.kind(decl) {
            K::Param | K::VariadicParam => 2,
            K::Var | K::Const | K::PatBind | K::Field | K::CtField | K::UsingField | K::Variant => 1,
            _ => return None,
        };
        let kids: Vec<NodeId> = tree.nodes(decl).collect();
        let name = *kids.get(idx)?;
        if tree.kind(name) == K::Name {
            Self::name_token_span(tokens, tree, name)
        } else {
            let sp = node_span(tokens, tree, name);
            (!sp.is_empty()).then_some(sp)
        }
    }

    /// Every `Name` node with a checker resolution (callee names and member names included).
    pub(crate) fn name_resolutions(&self) -> Vec<ResolvedName> {
        let Some((tree, tokens)) = self.tree_tokens() else {
            return Vec::new();
        };
        let Some(side) = self.frontend.session.sides.get(&self.file) else {
            return Vec::new();
        };
        let mut out: Vec<ResolvedName> = Vec::new();
        let mut push = |n: NodeId, res: Resolution| {
            if res == Resolution::None {
                return;
            }
            if let Some(span) = Self::name_token_span(tokens, tree, n)
                && !out.iter().any(|r| r.span == span)
            {
                out.push(ResolvedName { res, span });
            }
        };
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if !side.contains(n) {
                continue;
            }
            match tree.kind(n) {
                K::Name => push(n, side.res(n)),
                K::Call => {
                    if let Some(c) = tree.nodes(n).next()
                        && tree.kind(c) == K::Name
                    {
                        push(c, side.res(n));
                    } else if let Some(c) = tree.nodes(n).next()
                        && tree.kind(c) == K::Member
                        && let Some(mn) = tree.nodes(c).nth(1)
                    {
                        push(mn, side.res(n));
                    }
                }
                K::Member => {
                    if let Some(mn) = tree.nodes(n).nth(1) {
                        push(mn, side.res(n));
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// The resolution of the name under `offset` (declarations count as `Local`).
    pub(crate) fn resolution_at(&self, offset: usize) -> Option<ResolvedName> {
        let (tree, tokens) = self.tree_tokens()?;
        for d in &tree.decls {
            if let Some(sp) = Self::decl_name_span(tokens, tree, d.node)
                && offset >= sp.start()
                && offset <= sp.end()
            {
                return Some(ResolvedName {
                    res: Resolution::Local(d.node),
                    span: sp,
                });
            }
        }
        if let Some(r) = self
            .name_resolutions()
            .into_iter()
            .find(|r| offset >= r.span.start() && offset <= r.span.end())
        {
            return Some(r);
        }
        // Declaration names of this file's entities.
        let session = &self.frontend.session;
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file
                || e.name.is_none()
                || matches!(e.kind, EntityKind::Import(_) | EntityKind::Extension | EntityKind::Comptime)
            {
                continue;
            }
            let sp = entity_name_span(tokens, tree, e.node);
            if !sp.is_empty() && offset >= sp.start() && offset <= sp.end() {
                return Some(ResolvedName {
                    res: Resolution::Entity(eid),
                    span: sp,
                });
            }
        }
        None
    }

    pub(crate) fn resolve_local_or_param_at(&self, offset: usize) -> Option<Resolution> {
        let r = self.resolution_at(offset)?;
        matches!(r.res, Resolution::Local(_) | Resolution::Param(_)).then_some(r.res)
    }

    /// Declaration names as pseudo-resolutions (so a declared name can be a receiver).
    fn local_decl_names(&self) -> Vec<ResolvedName> {
        let Some((tree, tokens)) = self.tree_tokens() else {
            return Vec::new();
        };
        tree.decls
            .iter()
            .filter_map(|d| {
                Self::decl_name_span(tokens, tree, d.node).map(|span| ResolvedName {
                    res: Resolution::Local(d.node),
                    span,
                })
            })
            .collect()
    }

    fn type_name(&self, t: TypeId) -> Option<String> {
        let session = &self.frontend.session;
        if matches!(session.types.get(t), Type::Error) {
            return None;
        }
        Some(ty_display::name(session, t))
    }

    fn node_type_at(&self, offset: usize) -> Option<TypeId> {
        let (tree, tokens) = self.tree_tokens()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        let mut best: Option<(TypeId, usize)> = None;
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if !side.contains(n) || tree.kind(n) != K::Name {
                continue;
            }
            let Some(sp) = Self::name_token_span(tokens, tree, n) else {
                continue;
            };
            if offset >= sp.start()
                && offset <= sp.end()
                && let Some(t) = side.ty(n)
            {
                best = Some((t, sp.end() - sp.start()));
            }
        }
        best.map(|(t, _)| t)
    }

    fn decl_type(&self, decl: NodeId) -> Option<TypeId> {
        let (tree, _) = self.tree_tokens()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        if !side.contains(decl) {
            return None;
        }
        if tree.kind(decl) == K::Var {
            let kids: Vec<NodeId> = tree.nodes(decl).collect();
            for idx in [3usize, 1] {
                if let Some(&c) = kids.get(idx)
                    && tree.kind(c) != K::None
                    && side.contains(c)
                    && let Some(t) = side.ty(c)
                    && !matches!(self.frontend.session.types.get(t), Type::Unit | Type::Error)
                {
                    return Some(t);
                }
            }
        }
        if let Some(t) = side.ty(decl) {
            return Some(t);
        }
        for c in tree.nodes(decl) {
            if side.contains(c)
                && let Some(t) = side.ty(c)
                && tree.kind(c) != K::None
            {
                // prefer the value / name types
                return Some(t);
            }
        }
        None
    }

    fn hover_md(md: String, range: Range) -> Hover {
        Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: md,
            }),
            range: Some(range),
        }
    }

    pub(crate) fn semantic_hover(&self, offset: usize) -> Option<Hover> {
        let (tree, tokens) = self.tree_tokens()?;
        let session = &self.frontend.session;
        let r = self.resolution_at(offset)?;
        let range = self.line_index.range(&self.text, r.span);
        let name = self.text.get(r.span.start()..r.span.end())?.to_owned();
        match r.res {
            Resolution::Local(decl) => {
                let ty = self.decl_type(decl).and_then(|t| self.type_name(t));
                let kind = tree.kind(decl);
                if matches!(kind, K::Param | K::VariadicParam) {
                    let mut md = format!("```dark\n{}\n```", node_text(tokens, tree, decl));
                    if let Some(t) = ty {
                        md.push_str(&format!("\n\nType: `{t}`"));
                    }
                    return Some(Self::hover_md(md, range));
                }
                let body = match ty {
                    Some(t) => format!("{name}: {t}"),
                    None => name,
                };
                Some(Self::hover_md(format!("```dark\n(local) {body}\n```"), range))
            }
            Resolution::Param(i) => {
                let owner = self.enclosing_entity_at_offset(offset)?;
                let ent = session.entities.get(owner);
                let p = param_node_of_fn(tree, ent.node, i as usize)?;
                let mut md = format!("```dark\n{}\n```", node_text(tokens, tree, p));
                if let Some(t) = self.node_type_at(offset).and_then(|t| self.type_name(t)) {
                    md.push_str(&format!("\n\nType: `{t}`"));
                }
                if let Some(d) = session
                    .fn_doc(owner)
                    .and_then(|fd| fd.params.get(i as usize).cloned().flatten())
                {
                    md.push_str("\n\n");
                    md.push_str(&d.raw_markdown);
                }
                Some(Self::hover_md(md, range))
            }
            Resolution::Entity(e) => {
                let mut md = self.render_entity_hover(e);
                if let Some(t) = self.node_type_at(offset).and_then(|t| self.type_name(t))
                    && !matches!(session.entities.get(e).kind, EntityKind::Function(_))
                {
                    md.push_str(&format!("\n\nType: `{t}`"));
                }
                Some(Self::hover_md(md, range))
            }
            Resolution::None => None,
        }
    }

    fn param_decl_location(&self, owner: EntityId, index: usize) -> Option<Location> {
        let session = &self.frontend.session;
        let ent = *session.entities.get(owner);
        let tokens = session.sources.get(ent.file).lexed.get()?;
        let tree = session.sources.get(ent.file).tree.get()?;
        let p = param_node_of_fn(tree, ent.node, index)?;
        let span = Self::decl_name_span(tokens, tree, p).unwrap_or_else(|| node_span(tokens, tree, p));
        self.location_for_file_span(ent.file, span)
    }

    pub(crate) fn semantic_goto_definition(&self, offset: usize) -> Option<Location> {
        let (tree, tokens) = self.tree_tokens()?;
        let r = self.resolution_at(offset)?;
        match r.res {
            Resolution::Local(decl) => {
                let span = Self::decl_name_span(tokens, tree, decl)?;
                self.location_for_file_span(self.file, span)
            }
            Resolution::Param(i) => {
                let owner = self.enclosing_entity_at_offset(offset)?;
                self.param_decl_location(owner, i as usize)
            }
            Resolution::Entity(e) => self.location_for_entity(e),
            Resolution::None => None,
        }
    }

    fn type_entity(&self, t: TypeId, depth: u8) -> Option<EntityId> {
        let session = &self.frontend.session;
        match session.types.get(t) {
            Type::Nominal { entity, args } => {
                // `Option(T)`, `Slice(T)`, ...: prefer the user's inner type when present.
                if depth < 3
                    && let Some(dark_lang_frontend::comptime::value::CtValue::Type(inner)) =
                        args.first()
                    && let Some(e) = self.type_entity(*inner, depth + 1)
                    && session.entities.get(e).file == self.file
                {
                    return Some(e);
                }
                Some(*entity)
            }
            Type::Ptr { pointee } => self.type_entity(*pointee, depth + 1),
            Type::MemRef { elem } => self.type_entity(*elem, depth + 1),
            Type::Array { elem, .. } => self.type_entity(*elem, depth + 1),
            Type::Within { base, .. } => self.type_entity(*base, depth + 1),
            _ => None,
        }
    }

    pub fn goto_type_definition(&self, pos: Position) -> Option<lsp_types::GotoDefinitionResponse> {
        let offset = self.line_index.offset(&self.text, pos);
        let r = self.resolution_at(offset)?;
        let ty = match r.res {
            Resolution::Entity(e) => {
                // A type name itself: jump to its declaration.
                if matches!(
                    self.frontend.session.entities.get(e).kind,
                    EntityKind::Struct | EntityKind::Enum | EntityKind::Union | EntityKind::Trait
                ) {
                    let loc = self.location_for_entity(e)?;
                    return Some(lsp_types::GotoDefinitionResponse::Scalar(loc));
                }
                self.node_type_at(offset)?
            }
            Resolution::Local(d) => self.decl_type(d).or_else(|| self.node_type_at(offset))?,
            _ => self.node_type_at(offset)?,
        };
        let e = self.type_entity(ty, 0)?;
        let loc = self.location_for_entity(e)?;
        Some(lsp_types::GotoDefinitionResponse::Scalar(loc))
    }

    /// Occurrence spans (declaration first) of the symbol under the cursor.
    fn symbol_occurrences(&self, offset: usize) -> Option<(Vec<(Span, bool)>, Option<EntityId>)> {
        let (tree, tokens) = self.tree_tokens()?;
        let session = &self.frontend.session;
        let r = self.resolution_at(offset)?;
        let names = self.name_resolutions();
        let mut out: Vec<(Span, bool)> = Vec::new();
        let mut ent = None;
        match r.res {
            Resolution::Local(decl) => {
                if let Some(sp) = Self::decl_name_span(tokens, tree, decl) {
                    out.push((sp, true));
                }
                for n in &names {
                    if n.res == Resolution::Local(decl) && !out.iter().any(|(s, _)| *s == n.span) {
                        out.push((n.span, false));
                    }
                }
                if matches!(tree.kind(decl), K::Param | K::VariadicParam) {
                    // Param uses resolve as `Param(i)`; find the index in the owning function.
                    let owner = self.enclosing_entity_at_offset(r.span.start())?;
                    let oent = session.entities.get(owner);
                    let idx = (0..64).find(|&i| {
                        param_node_of_fn(tree, oent.node, i) == Some(decl)
                    })?;
                    for n in &names {
                        if n.res == Resolution::Param(idx as u16)
                            && self.enclosing_entity_at_offset(n.span.start()) == Some(owner)
                            && !out.iter().any(|(s, _)| *s == n.span)
                        {
                            out.push((n.span, false));
                        }
                    }
                }
            }
            Resolution::Param(i) => {
                let owner = self.enclosing_entity_at_offset(offset)?;
                let oent = session.entities.get(owner);
                if let Some(p) = param_node_of_fn(tree, oent.node, i as usize)
                    && let Some(sp) = Self::decl_name_span(tokens, tree, p)
                {
                    out.push((sp, true));
                }
                for n in &names {
                    if n.res == Resolution::Param(i)
                        && self.enclosing_entity_at_offset(n.span.start()) == Some(owner)
                        && !out.iter().any(|(s, _)| *s == n.span)
                    {
                        out.push((n.span, false));
                    }
                }
            }
            Resolution::Entity(e) => {
                ent = Some(e);
                let en = *session.entities.get(e);
                if en.file == self.file {
                    out.push((entity_name_span(tokens, tree, en.node), true));
                }
                for n in &names {
                    if n.res == Resolution::Entity(e) && !out.iter().any(|(s, _)| *s == n.span) {
                        out.push((n.span, false));
                    }
                }
                // Type-position uses carry no resolution: match identifier tokens by resolved name.
                if let Some(nm) = en.name {
                    let text = session.stores.identifiers().get(nm);
                    let target = dark_lang_frontend::doc::ResolvedLink::Entity(e);
                    for i in 0..tokens.size() {
                        let tok = TokenIndex::new(i as i32);
                        if tokens.get_kind(tok) != Tok::Identifier
                            || tokens.get_token_text(tok) != text
                        {
                            continue;
                        }
                        let s = tokens.get_token_offset(tok) as usize;
                        let sp = Span::new(s, s + text.len());
                        if out.iter().any(|(x, _)| *x == sp) {
                            continue;
                        }
                        if i > 0 && tokens.get_kind(TokenIndex::new(i as i32 - 1)) == Tok::Dot {
                            continue;
                        }
                        let owner = self.enclosing_entity_at_offset(s);
                        if session.resolve_doc_link(self.file, owner, text) == target {
                            out.push((sp, false));
                        }
                    }
                }
            }
            Resolution::None => return None,
        }
        out.sort_by_key(|(s, _)| s.start());
        Some((out, ent))
    }

    pub fn references(&self, pos: Position, include_decl: bool) -> Option<Vec<Location>> {
        let offset = self.line_index.offset(&self.text, pos);
        let (occ, ent) = self.symbol_occurrences(offset)?;
        let mut locs: Vec<Location> = occ
            .into_iter()
            .filter(|(_, is_decl)| include_decl || !*is_decl)
            .map(|(sp, _)| Location {
                uri: self.uri.clone(),
                range: self.line_index.range(&self.text, sp),
            })
            .collect();
        if include_decl
            && let Some(e) = ent
            && self.frontend.session.entities.get(e).file != self.file
            && let Some(l) = self.location_for_entity(e)
        {
            locs.push(l);
        }
        Some(locs)
    }

    pub fn document_highlight(&self, pos: Position) -> Option<Vec<DocumentHighlight>> {
        let offset = self.line_index.offset(&self.text, pos);
        let (occ, _) = self.symbol_occurrences(offset)?;
        Some(
            occ.into_iter()
                .map(|(sp, decl)| DocumentHighlight {
                    range: self.line_index.range(&self.text, sp),
                    kind: Some(if decl {
                        DocumentHighlightKind::WRITE
                    } else {
                        DocumentHighlightKind::READ
                    }),
                })
                .collect(),
        )
    }

    pub(crate) fn local_occurrence_spans(&self, decl: NodeId) -> Vec<Span> {
        let Some((tree, tokens)) = self.tree_tokens() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        if let Some(sp) = Self::decl_name_span(tokens, tree, decl) {
            out.push(sp);
        }
        for n in self.name_resolutions() {
            if n.res == Resolution::Local(decl) && !out.contains(&n.span) {
                out.push(n.span);
            }
        }
        out.sort_by_key(|s| s.start());
        out
    }

    // ---------------------------------------------------------------- calls

    /// The innermost checked call whose callee resolved to a function and that encloses `offset`.
    pub(crate) fn call_entity_at_offset(&self, offset: usize) -> Option<(EntityId, bool)> {
        let (tree, tokens) = self.tree_tokens()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        let mut best: Option<(EntityId, bool, usize)> = None;
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::Call || !side.contains(n) {
                continue;
            }
            let Resolution::Entity(e) = side.res(n) else {
                continue;
            };
            let sp = node_span(tokens, tree, n);
            if sp.is_empty() || offset < sp.start() || offset > sp.end() {
                continue;
            }
            let callee = tree.nodes(n).next()?;
            let ce = node_span(tokens, tree, callee).end();
            if offset <= ce {
                continue;
            }
            let is_method = tree.kind(callee) == K::Member;
            let len = sp.end() - sp.start();
            if best.is_none_or(|(_, _, l)| len < l) {
                best = Some((e, is_method, len));
            }
        }
        best.map(|(e, m, _)| (e, m))
    }

    pub(crate) fn lookup_visible_entities(
        &self,
        id: dark_lang_common::value_store::IdentifierId,
    ) -> Vec<EntityId> {
        let session = &self.frontend.session;
        let mut out = Vec::new();
        let Some(scope) = session.sources.get(self.file).scope.get() else {
            return out;
        };
        out.extend_from_slice(scope.get(id));
        for &p in scope.preludes() {
            if let Some(ps) = session.sources.get(p).scope.get() {
                out.extend_from_slice(ps.get(id));
                for &m in ps.globs() {
                    if let Some(ms) = session.sources.get(m).scope.get() {
                        out.extend_from_slice(ms.get(id));
                    }
                }
            }
        }
        for &g in scope.globs() {
            if let Some(ms) = session.sources.get(g).scope.get() {
                out.extend_from_slice(ms.get(id));
            }
        }
        out.retain(|&e| matches!(session.entities.get(e).kind, EntityKind::Function(_)));
        out
    }

    /// Type of the receiver expression ending right before `end` (an identifier or member chain).
    fn receiver_type_before(&self, end: usize) -> Option<TypeId> {
        let (tree, tokens) = self.tree_tokens()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        let session = &self.frontend.session;
        let trimmed_end = self.text.get(..end)?.trim_end().len();
        // 1. A resolved local / parameter ending right here.
        if let Some(r) = self
            .name_resolutions()
            .into_iter()
            .chain(self.local_decl_names())
            .find(|r| r.span.end() == trimmed_end)
        {
            match r.res {
                Resolution::Local(d) => {
                    if let Some(t) = self.decl_type(d).filter(|t| !matches!(session.types.get(*t), Type::Error)) {
                        return Some(t);
                    }
                }
                Resolution::Param(i) => {
                    if let Some(owner) = self.enclosing_entity_at_offset(r.span.start())
                        && let Some(Header::Function(h)) = session.entities.header(owner)
                        && let Some(p) = h.params.get(i as usize)
                    {
                        return Some(p.ty);
                    }
                }
                _ => {}
            }
        }
        let mut exact: Option<TypeId> = None;
        let mut text_match: Option<(usize, TypeId)> = None;
        let ident = self.text.get(..end)?.trim_end();
        let tail: String = ident
            .chars()
            .rev()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if tail.is_empty() {
            return None;
        }
        let rend = ident.len();
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::Name || !side.contains(n) {
                continue;
            }
            let Some(sp) = Self::name_token_span(tokens, tree, n) else {
                continue;
            };
            let Some(t) = side.ty(n) else { continue };
            if side.state(n) != dark_lang_frontend::check::side::NodeState::Done {
                continue;
            }
            if matches!(self.frontend.session.types.get(t), Type::Error) {
                continue;
            }
            if sp.end() == rend {
                exact = Some(t);
            } else if sp.end() <= rend && self.text.get(sp.start()..sp.end()) == Some(tail.as_str()) {
                if text_match.is_none_or(|(e, _)| sp.end() >= e) {
                    text_match = Some((sp.end(), t));
                }
            }
        }
        exact.or(text_match.map(|(_, t)| t))
    }

    /// `(name, entity)` of every extension member whose extension targets `ty`.
    fn extension_members_for(&self, ty: TypeId) -> Vec<(String, EntityId)> {
        let session = &self.frontend.session;
        let mut out = Vec::new();
        let ty_ent = match session.types.get(ty) {
            Type::Nominal { entity, .. } => Some(*entity),
            _ => None,
        };
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let ent = *session.entities.get(eid);
            let (Some(owner), Some(name)) = (ent.owner, ent.name) else {
                continue;
            };
            if !matches!(ent.kind, EntityKind::Function(_)) {
                continue;
            }
            if session.entities.get(owner).kind != EntityKind::Extension {
                continue;
            }
            let Some(Header::Extension { target, .. }) = session.entities.header(owner) else {
                continue;
            };
            let matches_ty = *target == ty
                || match (session.types.get(*target), ty_ent) {
                    (Type::Nominal { entity, .. }, Some(te)) => *entity == te,
                    _ => false,
                };
            if matches_ty {
                out.push((session.stores.identifiers().get(name).to_owned(), eid));
            }
        }
        out
    }

    pub(crate) fn resolve_receiver_methods(
        &self,
        recv_expr: &str,
        method: &str,
        offset: usize,
    ) -> Vec<EntityId> {
        let Some(rstart) = self.text.get(..offset).and_then(|t| t.rfind(recv_expr)) else {
            return Vec::new();
        };
        let Some(ty) = self.receiver_type_before(rstart + recv_expr.len()) else {
            return Vec::new();
        };
        self.extension_members_for(ty)
            .into_iter()
            .filter(|(n, _)| n == method)
            .map(|(_, e)| e)
            .collect()
    }

    // ------------------------------------------------------------ completion

    fn function_item(&self, label: String, eid: EntityId, kind: CompletionItemKind) -> CompletionItem {
        let session = &self.frontend.session;
        let e = *session.entities.get(eid);
        let detail = session
            .sources
            .get(e.file)
            .lexed
            .get()
            .zip(session.sources.get(e.file).tree.get())
            .map(|(tk, tr)| {
                fn_signature_line(tk, tr, e.node)
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_owned()
            });
        let documentation = session
            .fn_doc(eid)
            .and_then(|fd| fd.item.clone())
            .map(|d| {
                Documentation::MarkupContent(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: d.raw_markdown.clone(),
                })
            });
        CompletionItem {
            label,
            kind: Some(kind),
            detail,
            documentation,
            ..Default::default()
        }
    }

    pub fn completion_with_options(&self, pos: Position, snippets: bool) -> Vec<CompletionItem> {
        let offset = self.line_index.offset(&self.text, pos);
        let before = &self.text[..offset.min(self.text.len())];
        let bytes = before.as_bytes();
        let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let mut ws = bytes.len();
        while ws > 0 && is_id(bytes[ws - 1]) {
            ws -= 1;
        }
        let prefix_start = ws;
        let prev = if ws > 0 { Some(bytes[ws - 1]) } else { None };
        let mut items: Vec<CompletionItem> = Vec::new();

        // Attribute completion `@...`.
        if prev == Some(b'@') {
            for &(label, kind, detail, doc) in BUILTIN_DK_COMPLETIONS {
                if let Some(rest) = label.strip_prefix('@') {
                    items.push(builtin_item(rest, kind, detail, doc));
                }
            }
            for a in [
                "private", "export", "extern", "unsafe", "noexit", "cold", "hot", "drop", "doc",
                "compiler", "library", "operator", "caller", "invariant", "test",
            ] {
                if !items.iter().any(|i| i.label == a) {
                    items.push(CompletionItem {
                        label: a.to_owned(),
                        kind: Some(CompletionItemKind::PROPERTY),
                        ..Default::default()
                    });
                }
            }
            return items;
        }
        // Comptime directives `#...`.
        if prev == Some(b'#') {
            for d in ["run", "insert", "code", "tokens", "if", "ir", "loc", "known", "assert"] {
                items.push(CompletionItem {
                    label: d.to_owned(),
                    kind: Some(CompletionItemKind::KEYWORD),
                    ..Default::default()
                });
            }
            return items;
        }
        // Member / tag completion `expr.|`.
        if prev == Some(b'.') && !before[..ws - 1].ends_with('.') {
            let dot = ws - 1;
            let recv_end = before[..dot].trim_end().len();
            let has_receiver = recv_end > 0
                && before.as_bytes()[recv_end - 1] != b'('
                && before.as_bytes()[recv_end - 1] != b','
                && before.as_bytes()[recv_end - 1] != b'='
                && dot == recv_end;
            if has_receiver {
                let mut found = false;
                if let Some(ty) = self.receiver_type_before(recv_end) {
                    found = true;
                    let session = &self.frontend.session;
                    let mut tys = vec![ty];
                    if let Type::Ptr { pointee } = session.types.get(ty) {
                        tys.push(*pointee);
                    }
                    for t in tys {
                        if let Type::Nominal { entity, .. } = session.types.get(t)
                            && let Some(Header::Record(h)) = session.entities.header(*entity)
                        {
                            for f in &h.fields {
                                items.push(CompletionItem {
                                    label: session.stores.identifiers().get(f.name).to_owned(),
                                    kind: Some(CompletionItemKind::FIELD),
                                    detail: self.type_name(f.ty),
                                    ..Default::default()
                                });
                            }
                        }
                        for (name, eid) in self.extension_members_for(t) {
                            items.push(self.function_item(name, eid, CompletionItemKind::METHOD));
                        }
                    }
                }
                if let Some(rs) = self.resolution_before(recv_end)
                    && let Resolution::Entity(e) = rs
                {
                    found = true;
                    let session = &self.frontend.session;
                    let ent = *session.entities.get(e);
                    match ent.kind {
                        EntityKind::Import(Import::Module(f)) => {
                            if let Some(sc) = session.sources.get(f).scope.get() {
                                for id in sc.names() {
                                    for &m in sc.get(id) {
                                        let me = session.entities.get(m);
                                        if me.visible_from(false) {
                                            items.push(item_for_entity(
                                                self,
                                                session.stores.identifiers().get(id),
                                                m,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        EntityKind::Enum => {
                            if let Some(Header::Enum(h)) = session.entities.header(e) {
                                for v in &h.variants {
                                    items.push(CompletionItem {
                                        label: session.stores.identifiers().get(v.name).to_owned(),
                                        kind: Some(CompletionItemKind::ENUM_MEMBER),
                                        ..Default::default()
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if found {
                    dedup_items(&mut items);
                    return items;
                }
            }
            // Implicit member / tag literal (`.wrap`, `.some(...)`).
            for t in ["wrap", "clamp", "try", "some", "none", "ok", "err", "explicit", "static"] {
                items.push(CompletionItem {
                    label: t.to_owned(),
                    kind: Some(CompletionItemKind::ENUM_MEMBER),
                    ..Default::default()
                });
            }
            return items;
        }

        // Identifier completion.
        // 1. Locals in scope.
        if let Some(owner) = self.enclosing_entity_at_offset(offset)
            && let Some((tree, tokens)) = self.tree_tokens()
        {
            let session = &self.frontend.session;
            let osp = node_span(tokens, tree, session.entities.get(owner).node);
            for d in &tree.decls {
                let Some(sp) = Self::decl_name_span(tokens, tree, d.node) else {
                    continue;
                };
                if sp.start() < osp.start() || sp.end() > osp.end() || sp.start() >= prefix_start {
                    continue;
                }
                let ty = self.decl_type(d.node).and_then(|t| self.type_name(t));
                items.push(CompletionItem {
                    label: session.stores.identifiers().get(d.name).to_owned(),
                    kind: Some(if matches!(tree.kind(d.node), K::Param | K::VariadicParam) {
                        CompletionItemKind::VARIABLE
                    } else {
                        CompletionItemKind::VARIABLE
                    }),
                    detail: ty,
                    ..Default::default()
                });
            }
        }
        // 2. Declarations of this file with doc summaries.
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
        // 3. Prelude / imported names.
        if let Some(scope) = session.sources.get(self.file).scope.get() {
            let mut mods: Vec<_> = scope.preludes().to_vec();
            mods.extend_from_slice(scope.globs());
            let mut seen_mod: Vec<_> = Vec::new();
            while let Some(m) = mods.pop() {
                if seen_mod.contains(&m) {
                    continue;
                }
                seen_mod.push(m);
                let Some(ms) = session.sources.get(m).scope.get() else {
                    continue;
                };
                mods.extend_from_slice(ms.globs());
                for id in ms.names() {
                    for &ent in ms.get(id) {
                        let en = session.entities.get(ent);
                        if en.visible_from(false)
                            && !matches!(en.kind, EntityKind::Import(_) | EntityKind::Instance)
                        {
                            items.push(item_for_entity(
                                self,
                                session.stores.identifiers().get(id),
                                ent,
                            ));
                        }
                    }
                }
                if items.len() > 4000 {
                    break;
                }
            }
        }
        // 4. Primitive types.
        for p in [
            "i8", "i16", "i32", "i64", "i128", "u8", "u16", "u32", "u64", "u128", "usize",
            "isize", "f32", "f64", "bool", "str", "char", "type",
        ] {
            items.push(CompletionItem {
                label: p.to_owned(),
                kind: Some(CompletionItemKind::KEYWORD),
                detail: Some("primitive type".to_owned()),
                ..Default::default()
            });
        }
        // 5. Keywords + snippets.
        for kw in [
            "fn", "struct", "enum", "union", "trait", "extend", "use", "return", "break",
            "continue", "defer", "if", "else", "for", "while", "loop", "match", "in", "inout",
            "out", "move", "where", "unsafe", "using", "some", "is", "within", "from", "true",
            "false",
        ] {
            items.push(CompletionItem {
                label: kw.to_owned(),
                kind: Some(CompletionItemKind::KEYWORD),
                ..Default::default()
            });
        }
        if snippets {
            for (label, body) in [
                ("fn (snippet)", "${1:name} :: fn(${2}) -> ${3:()} {\n\t$0\n}"),
                ("struct (snippet)", "${1:Name} :: struct {\n\t${2:field}: ${3:i32},\n}"),
                ("enum (snippet)", "${1:Name} :: enum {\n\t${2:variant},\n}"),
                ("extend (snippet)", "extend ${1:Type} {\n\t$0\n}"),
            ] {
                items.push(CompletionItem {
                    label: label.to_owned(),
                    kind: Some(CompletionItemKind::SNIPPET),
                    insert_text: Some(body.to_owned()),
                    insert_text_format: Some(InsertTextFormat::SNIPPET),
                    ..Default::default()
                });
            }
        }
        for &(label, kind, detail, doc) in BUILTIN_DK_COMPLETIONS {
            items.push(builtin_item(label, kind, detail, doc));
        }
        dedup_items(&mut items);
        items
    }

    fn resolution_before(&self, end: usize) -> Option<Resolution> {
        self.name_resolutions()
            .into_iter()
            .find(|r| r.span.end() == end)
            .map(|r| r.res)
    }

    // --------------------------------------------------------------- symbols

    #[allow(deprecated)]
    pub fn document_symbols(&self) -> Vec<DocumentSymbol> {
        let Some((tree, tokens)) = self.tree_tokens() else {
            return Vec::new();
        };
        let session = &self.frontend.session;
        let mk = |name: String, detail: Option<String>, kind: SymbolKind, full: Span, sel: Span, children: Vec<DocumentSymbol>| {
            let full_r = self.line_index.range(&self.text, full);
            let sel_r = self.line_index.range(&self.text, sel);
            DocumentSymbol {
                name,
                detail,
                kind,
                tags: None,
                deprecated: None,
                range: full_r,
                selection_range: if sel_r.start >= full_r.start && sel_r.end <= full_r.end {
                    sel_r
                } else {
                    full_r
                },
                children: (!children.is_empty()).then_some(children),
            }
        };
        let mut top = Vec::new();
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file || e.owner.is_some() {
                continue;
            }
            let full = node_span(tokens, tree, e.node);
            if full.is_empty() {
                continue;
            }
            let sel = entity_name_span(tokens, tree, e.node);
            let name = e
                .name
                .map(|n| session.stores.identifiers().get(n).to_owned());
            match e.kind {
                EntityKind::Import(_) | EntityKind::Comptime | EntityKind::Instance => {}
                EntityKind::Extension => {
                    let target_text = tree
                        .nodes(e.node)
                        .next()
                        .map(|t| node_text(tokens, tree, t))
                        .unwrap_or_default();
                    let mut children = Vec::new();
                    for r2 in 0..session.entities.len() {
                        let mid = EntityId::new(r2 as i32);
                        let m = *session.entities.get(mid);
                        if m.owner != Some(eid) || m.file != self.file {
                            continue;
                        }
                        let Some(mn) = m.name else { continue };
                        children.push(mk(
                            session.stores.identifiers().get(mn).to_owned(),
                            None,
                            SymbolKind::METHOD,
                            node_span(tokens, tree, m.node),
                            entity_name_span(tokens, tree, m.node),
                            Vec::new(),
                        ));
                    }
                    top.push(mk(
                        format!("extend {target_text}"),
                        None,
                        SymbolKind::NAMESPACE,
                        full,
                        full,
                        children,
                    ));
                }
                kind => {
                    let Some(name) = name else { continue };
                    let (sk, member_kind) = match kind {
                        EntityKind::Function(_) | EntityKind::Operator => (SymbolKind::FUNCTION, None),
                        EntityKind::Struct => (SymbolKind::STRUCT, Some(SymbolKind::FIELD)),
                        EntityKind::Union => (SymbolKind::STRUCT, Some(SymbolKind::FIELD)),
                        EntityKind::Enum => (SymbolKind::ENUM, Some(SymbolKind::ENUM_MEMBER)),
                        EntityKind::Trait => (SymbolKind::INTERFACE, Some(SymbolKind::METHOD)),
                        EntityKind::Constant => (SymbolKind::CONSTANT, None),
                        EntityKind::Variable => (SymbolKind::VARIABLE, None),
                        _ => (SymbolKind::OBJECT, None),
                    };
                    let mut children = Vec::new();
                    if let Some(mk_kind) = member_kind
                        && tree.kind(e.node) == K::Const
                        && let Some(val) = tree.nodes(e.node).nth(3)
                    {
                        for c in tree.nodes(val) {
                            if matches!(
                                tree.kind(c),
                                K::Field | K::CtField | K::UsingField | K::Variant
                            ) && let Some(sp) = Self::decl_name_span(tokens, tree, c)
                                && let Some(t) = self.text.get(sp.start()..sp.end())
                            {
                                children.push(mk(
                                    t.to_owned(),
                                    None,
                                    mk_kind,
                                    node_span(tokens, tree, c),
                                    sp,
                                    Vec::new(),
                                ));
                            }
                        }
                    }
                    let detail = matches!(kind, EntityKind::Function(_)).then(|| {
                        fn_signature_line(tokens, tree, e.node)
                            .lines()
                            .next()
                            .unwrap_or("")
                            .to_owned()
                    });
                    top.push(mk(name, detail, sk, full, sel, children));
                }
            }
        }
        top.sort_by_key(|s| (s.range.start.line, s.range.start.character));
        top
    }

    // ------------------------------------------------------- semantic tokens

    pub fn semantic_tokens(&self) -> SemanticTokens {
        let Some((tree, tokens)) = self.tree_tokens() else {
            return SemanticTokens { result_id: None, data: Vec::new() };
        };
        let session = &self.frontend.session;
        let text = self.text.as_str();
        // offset -> (type, modifiers) for resolved/declared names.
        let mut sem: FastMap<usize, (u32, u32)> = FastMap::default();
        for r in self.name_resolutions() {
            let v = match r.res {
                Resolution::Local(d) => {
                    if matches!(tree.kind(d), K::Param | K::VariadicParam) {
                        (TT_PARAMETER, 0)
                    } else {
                        (TT_VARIABLE, 0)
                    }
                }
                Resolution::Param(_) => (TT_PARAMETER, 0),
                Resolution::Entity(e) => entity_token(session, e, false),
                Resolution::None => continue,
            };
            sem.insert(r.span.start(), v);
        }
        for d in &tree.decls {
            if let Some(sp) = Self::decl_name_span(tokens, tree, d.node) {
                let tt = if matches!(tree.kind(d.node), K::Param | K::VariadicParam) {
                    TT_PARAMETER
                } else {
                    TT_VARIABLE
                };
                sem.insert(sp.start(), (tt, MOD_DECLARATION));
            }
        }
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file
                || matches!(e.kind, EntityKind::Import(_) | EntityKind::Extension | EntityKind::Comptime)
            {
                continue;
            }
            let sp = entity_name_span(tokens, tree, e.node);
            if !sp.is_empty() {
                let (t, m) = entity_token(session, eid, true);
                sem.insert(sp.start(), (t, m));
            }
        }
        // Fields and variants.
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            match tree.kind(n) {
                K::Field | K::CtField | K::UsingField => {
                    if let Some(sp) = Self::decl_name_span(tokens, tree, n) {
                        sem.insert(sp.start(), (TT_PROPERTY, MOD_DECLARATION));
                    }
                }
                K::Variant => {
                    if let Some(sp) = Self::decl_name_span(tokens, tree, n) {
                        sem.insert(sp.start(), (TT_ENUM_MEMBER, MOD_DECLARATION));
                    }
                }
                _ => {}
            }
        }

        let mut raw: Vec<(usize, usize, u32, u32)> = Vec::new();
        for c in &tokens.comments {
            if !c.span.is_empty() {
                raw.push((c.span.start(), c.span.end(), TT_COMMENT, 0));
            }
        }
        let n = tokens.size();
        let mut i = 0usize;
        let kind_at = |k: usize| tokens.get_kind(TokenIndex::new(k as i32));
        let off_at = |k: usize| tokens.get_token_offset(TokenIndex::new(k as i32)) as usize;
        while i < n {
            let kind = kind_at(i);
            let start = off_at(i);
            match kind {
                Tok::FileStart | Tok::FileEnd | Tok::Error => {}
                Tok::FormatBegin => {
                    let mut depth = 0i32;
                    let mut j = i;
                    while j < n {
                        match kind_at(j) {
                            Tok::FormatBegin => depth += 1,
                            Tok::FormatEnd => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    let end = if j < n { off_at(j) + 1 } else { text.len() };
                    raw.push((start, end.min(text.len()), TT_STRING, 0));
                    i = j;
                }
                Tok::StringLiteral | Tok::CharLiteral => {
                    raw.push((start, scan_quoted_end(text, start), TT_STRING, 0));
                }
                Tok::IntLiteral | Tok::RealLiteral => {
                    raw.push((start, scan_number_end(text, start), TT_NUMBER, 0));
                }
                Tok::TrueLiteral | Tok::FalseLiteral => {
                    let len = if kind == Tok::TrueLiteral { 4 } else { 5 };
                    raw.push((start, start + len, TT_KEYWORD, 0));
                }
                Tok::Arrow | Tok::FatArrow | Tok::Eq | Tok::Plus | Tok::Minus | Tok::Star | Tok::Divide => {
                    raw.push((start, start + kind.fixed_spelling().len(), TT_OPERATOR, 0));
                }
                Tok::Operator => {
                    let len = tokens.get_token_text(TokenIndex::new(i as i32)).len();
                    if len > 0 {
                        raw.push((start, start + len, TT_OPERATOR, 0));
                    }
                }
                Tok::At | Tok::Hash if i + 1 < n && kind_at(i + 1) == Tok::Identifier => {
                    let end = off_at(i + 1)
                        + tokens.get_token_text(TokenIndex::new(i as i32 + 1)).len();
                    let tt = if kind == Tok::At { TT_DECORATOR } else { TT_MACRO };
                    raw.push((start, end, tt, 0));
                    i += 1;
                }
                Tok::Identifier | Tok::RawIdentifier => {
                    let word = tokens.get_token_text(TokenIndex::new(i as i32)).into_owned();
                    let end = if kind == Tok::RawIdentifier {
                        scan_raw_ident_end(text, start)
                    } else {
                        start + word.len()
                    };
                    let after_dot = i > 0 && kind_at(i - 1) == Tok::Dot;
                    let implicit = after_dot
                        && (i < 2
                            || !matches!(
                                kind_at(i - 2),
                                Tok::Identifier
                                    | Tok::RawIdentifier
                                    | Tok::RParen
                                    | Tok::RBracket
                                    | Tok::StringLiteral
                            ));
                    if let Some(&(t, m)) = sem.get(&start) {
                        raw.push((start, end, t, m));
                    } else if is_primitive(&word) {
                        raw.push((start, end, TT_TYPE, MOD_DEFAULT_LIBRARY));
                    } else if after_dot {
                        let tt = if implicit { TT_ENUM_MEMBER } else { TT_PROPERTY };
                        raw.push((start, end, tt, 0));
                    } else if is_dk_keyword(&word) {
                        raw.push((start, end, TT_KEYWORD, 0));
                    } else if word.chars().next().is_some_and(|c| c.is_uppercase()) {
                        raw.push((start, end, TT_TYPE, 0));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        raw.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        let mut data = Vec::with_capacity(raw.len());
        let (mut pl, mut pc, mut last_end) = (0u32, 0u32, 0usize);
        for (s, e, ty, mods) in raw {
            if s < last_end || e <= s || e > text.len() {
                continue;
            }
            last_end = e;
            let mut cur = s;
            while cur < e {
                let le = text[cur..e].find('\n').map(|r| cur + r).unwrap_or(e);
                if le > cur {
                    let sp = self.line_index.position(text, cur);
                    let ep = self.line_index.position(text, le);
                    let length = ep.character.saturating_sub(sp.character);
                    if length > 0 {
                        let dl = sp.line - pl;
                        let ds = if dl == 0 { sp.character - pc } else { sp.character };
                        data.push(SemanticToken {
                            delta_line: dl,
                            delta_start: ds,
                            length,
                            token_type: ty,
                            token_modifiers_bitset: mods,
                        });
                        pl = sp.line;
                        pc = sp.character;
                    }
                }
                cur = (le + 1).min(e);
            }
        }
        SemanticTokens { result_id: None, data }
    }

    // --------------------------------------------------------------- folding

    pub fn folding_ranges(&self) -> Vec<FoldingRange> {
        let mut out = Vec::new();
        let mut push = |s: u32, e: u32, k: FoldingRangeKind| {
            if e > s {
                out.push(FoldingRange {
                    start_line: s,
                    start_character: None,
                    end_line: e,
                    end_character: None,
                    kind: Some(k),
                    collapsed_text: None,
                });
            }
        };
        if let Some((_, tokens)) = self.tree_tokens() {
            let mut stack: Vec<usize> = Vec::new();
            for i in 0..tokens.size() {
                let tok = TokenIndex::new(i as i32);
                let off = tokens.get_token_offset(tok) as usize;
                match tokens.get_kind(tok) {
                    Tok::LBrace => stack.push(off),
                    Tok::RBrace => {
                        if let Some(s) = stack.pop() {
                            let sl = self.line_index.position(&self.text, s).line;
                            let el = self.line_index.position(&self.text, off).line;
                            push(sl, el.saturating_sub(1).max(sl), FoldingRangeKind::Region);
                        }
                    }
                    _ => {}
                }
            }
            for c in &tokens.comments {
                let sl = self.line_index.position(&self.text, c.span.start()).line;
                let el = self
                    .line_index
                    .position(&self.text, c.span.end().saturating_sub(1))
                    .line;
                push(sl, el, FoldingRangeKind::Comment);
            }
        }
        // Consecutive `use` lines.
        let mut run: Option<(u32, u32)> = None;
        for (ln, line) in self.text.lines().enumerate() {
            let ln = ln as u32;
            let t = line.trim_start();
            let is_use = t.starts_with("use ") || t.starts_with("use.");
            match (&mut run, is_use) {
                (Some((_, e)), true) => *e = ln,
                (None, true) => run = Some((ln, ln)),
                (Some((s, e)), false) => {
                    push(*s, *e, FoldingRangeKind::Imports);
                    run = None;
                }
                _ => {}
            }
        }
        if let Some((s, e)) = run {
            push(s, e, FoldingRangeKind::Imports);
        }
        out.sort_by_key(|r| (r.start_line, r.end_line));
        out.dedup_by_key(|r| (r.start_line, r.end_line));
        out
    }

    // ----------------------------------------------------------- inlay hints

    pub fn inlay_hints(&self, range: Range) -> Vec<InlayHint> {
        let mut hints = Vec::new();
        let Some((tree, tokens)) = self.tree_tokens() else {
            return hints;
        };
        let session = &self.frontend.session;
        let Some(side) = session.sides.get(&self.file) else {
            return hints;
        };
        let lo = self.line_index.offset(&self.text, range.start);
        let hi = self.line_index.offset(&self.text, range.end);
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if !side.contains(n) {
                continue;
            }
            match tree.kind(n) {
                K::Var => {
                    let kids: Vec<NodeId> = tree.nodes(n).collect();
                    if kids.len() < 4
                        || tree.kind(kids[1]) != K::Name
                        || tree.kind(kids[2]) != K::None
                        || tree.kind(kids[3]) == K::None
                        || matches!(tree.kind(kids[3]), K::Str | K::Bool | K::Char | K::Interp)
                    {
                        continue;
                    }
                    // Only locals (globals have entities with `Header::Variable`).
                    let Some(sp) = Self::name_token_span(tokens, tree, kids[1]) else {
                        continue;
                    };
                    if sp.end() < lo || sp.end() > hi {
                        continue;
                    }
                    let ty = [n, kids[1], kids[3]]
                        .into_iter()
                        .filter(|k| side.contains(*k))
                        .find_map(|k| side.ty(k));
                    let Some(name) = ty.and_then(|t| self.type_name(t)) else {
                        continue;
                    };
                    hints.push(InlayHint {
                        position: self.line_index.position(&self.text, sp.end()),
                        label: InlayHintLabel::String(format!(": {name}")),
                        kind: Some(InlayHintKind::TYPE),
                        text_edits: None,
                        tooltip: None,
                        padding_left: Some(false),
                        padding_right: Some(false),
                        data: None,
                    });
                }
                K::Call => {
                    let first = tree.nodes(n).next();
                    let res = match side.res(n) {
                        Resolution::None => first
                            .filter(|c| side.contains(*c))
                            .map(|c| side.res(c))
                            .unwrap_or(Resolution::None),
                        r => r,
                    };
                    let Resolution::Entity(e) = res else {
                        continue;
                    };
                    let Some(Header::Function(h)) = session.entities.header(e) else {
                        continue;
                    };
                    let kids: Vec<NodeId> = tree.nodes(n).collect();
                    if kids.len() < 3 {
                        continue; // zero or one argument: hints are noise
                    }
                    let skip = usize::from(
                        tree.kind(kids[0]) == K::Member
                            && h.params.first().is_some_and(|p| p.name == session.common.self_),
                    );
                    for (ai, &arg) in kids[1..].iter().enumerate() {
                        if matches!(
                            tree.kind(arg),
                            K::NamedArg | K::Hole | K::Rest | K::Spread | K::ArgSplice
                        ) {
                            continue;
                        }
                        let Some(p) = h.params.get(ai + skip) else { break };
                        let pname = session.stores.identifiers().get(p.name);
                        if pname == "self" || pname.is_empty() {
                            continue;
                        }
                        let asp = node_span(tokens, tree, arg);
                        if asp.is_empty() || asp.start() < lo || asp.start() > hi {
                            continue;
                        }
                        if self.text.get(asp.start()..asp.end()) == Some(pname) {
                            continue;
                        }
                        hints.push(InlayHint {
                            position: self.line_index.position(&self.text, asp.start()),
                            label: InlayHintLabel::String(format!("{pname}:")),
                            kind: Some(InlayHintKind::PARAMETER),
                            text_edits: None,
                            tooltip: None,
                            padding_left: Some(false),
                            padding_right: Some(true),
                            data: None,
                        });
                    }
                }
                _ => {}
            }
        }
        hints.sort_by_key(|h| (h.position.line, h.position.character));
        hints
    }

    // ----------------------------------------------------------- code actions

    pub fn code_actions(&self, range: Range) -> Vec<CodeActionOrCommand> {
        let overlaps = |a: Range, b: Range| !(a.end < b.start || b.end < a.start);
        self.quick_fixes
            .iter()
            .filter(|qf| qf.edits.iter().any(|e| overlaps(e.range, range)) || overlaps(qf.diagnostic_range, range))
            .map(|qf| {
                let mut changes = std::collections::HashMap::new();
                changes.insert(self.uri.clone(), qf.edits.clone());
                CodeActionOrCommand::CodeAction(CodeAction {
                    title: qf.title.clone(),
                    kind: Some(CodeActionKind::QUICKFIX),
                    edit: Some(WorkspaceEdit {
                        changes: Some(changes),
                        ..Default::default()
                    }),
                    is_preferred: Some(qf.is_preferred),
                    ..Default::default()
                })
            })
            .collect()
    }

    // ------------------------------------------------------------ formatting

    pub fn format(&self, options: &FormattingOptions) -> Option<Vec<TextEdit>> {
        let formatted = format_dk(&self.text, options);
        if formatted == self.text {
            return Some(Vec::new());
        }
        let end = self.line_index.position(&self.text, self.text.len());
        Some(vec![TextEdit {
            range: Range::new(Position::new(0, 0), end),
            new_text: formatted,
        }])
    }

    /// Hover helper for tests / callers: word under cursor.
    #[allow(dead_code)]
    pub(crate) fn word_at(&self, pos: Position) -> Option<String> {
        let o = self.line_index.offset(&self.text, pos);
        word_at_offset(&self.text, o).map(|(w, _)| w)
    }
}

fn builtin_item(label: &str, kind: CompletionItemKind, detail: &str, doc: &str) -> CompletionItem {
    CompletionItem {
        label: label.to_owned(),
        kind: Some(kind),
        detail: Some(detail.to_owned()),
        documentation: Some(Documentation::MarkupContent(MarkupContent {
            kind: MarkupKind::Markdown,
            value: doc.to_owned(),
        })),
        ..Default::default()
    }
}

fn item_for_entity(a: &DkAnalysis, name: &str, e: EntityId) -> CompletionItem {
    let session = &a.frontend.session;
    let kind = match session.entities.get(e).kind {
        EntityKind::Function(_) => CompletionItemKind::FUNCTION,
        EntityKind::Struct | EntityKind::Union => CompletionItemKind::STRUCT,
        EntityKind::Enum => CompletionItemKind::ENUM,
        EntityKind::Trait => CompletionItemKind::INTERFACE,
        EntityKind::Constant => CompletionItemKind::CONSTANT,
        EntityKind::Variable => CompletionItemKind::VARIABLE,
        _ => CompletionItemKind::TEXT,
    };
    CompletionItem {
        label: name.to_owned(),
        kind: Some(kind),
        ..Default::default()
    }
}

fn dedup_items(items: &mut Vec<CompletionItem>) {
    let mut seen = dark_lang_adt::map::FastSet::default();
    items.retain(|i| seen.insert(i.label.clone()));
}

fn entity_token(
    session: &dark_lang_frontend::session::Session,
    e: EntityId,
    decl: bool,
) -> (u32, u32) {
    let d = if decl { MOD_DECLARATION } else { 0 };
    match session.entities.get(e).kind {
        EntityKind::Function(_) | EntityKind::Operator => (TT_FUNCTION, d),
        EntityKind::Struct | EntityKind::Enum | EntityKind::Union | EntityKind::Trait => (TT_TYPE, d),
        EntityKind::Constant => {
            if matches!(
                session.entities.header(e),
                Some(Header::Constant(dark_lang_frontend::comptime::value::CtValue::Type(_)))
            ) {
                (TT_TYPE, d)
            } else {
                (TT_VARIABLE, d | MOD_STATIC | MOD_READONLY)
            }
        }
        EntityKind::Variable => (TT_VARIABLE, d | MOD_STATIC),
        EntityKind::Import(Import::Module(_)) | EntityKind::Library => (TT_NAMESPACE, d),
        EntityKind::Import(_) => (TT_VARIABLE, d),
        _ => (TT_VARIABLE, d),
    }
}

fn is_primitive(w: &str) -> bool {
    if matches!(w, "bool" | "str" | "char" | "usize" | "isize" | "type") {
        return true;
    }
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    match w.as_bytes().first() {
        Some(b'i') | Some(b'u') => digits(&w[1..]),
        Some(b'f') => matches!(&w[1..], "16" | "32" | "64" | "128"),
        _ => false,
    }
}

fn scan_quoted_end(text: &str, start: usize) -> usize {
    let b = text.as_bytes();
    let Some(&q) = b.get(start) else { return start };
    if q != b'"' && q != b'\'' {
        return start + 1;
    }
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            c if c == q => return i + 1,
            b'\n' if q == b'\'' => return i,
            _ => i += 1,
        }
    }
    b.len()
}

fn scan_number_end(text: &str, start: usize) -> usize {
    let b = text.as_bytes();
    let mut i = start;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphanumeric() || c == b'_' {
            i += 1;
        } else if c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit() {
            i += 1;
        } else {
            break;
        }
    }
    i.max(start + 1)
}

fn scan_raw_ident_end(text: &str, start: usize) -> usize {
    let b = text.as_bytes();
    if b.get(start) != Some(&b'`') {
        return start + 1;
    }
    let mut i = start + 1;
    while i < b.len() && b[i] != b'`' && b[i] != b'\n' {
        i += 1;
    }
    (i + 1).min(b.len())
}

/// Indentation-only formatter for `.dk`: re-indents by bracket depth, trims trailing whitespace,
/// leaves multi-line string continuations untouched, and ends the file with one newline.
pub fn format_dk(source: &str, options: &FormattingOptions) -> String {
    if source.is_empty() {
        return String::new();
    }
    let unit = if options.insert_spaces {
        " ".repeat(options.tab_size.max(1) as usize)
    } else {
        "\t".to_owned()
    };
    let mut out = String::with_capacity(source.len());
    let mut depth: isize = 0;
    let mut in_string = false;
    for raw in source.lines() {
        if in_string {
            // Continuation of a multi-line string: keep verbatim.
            out.push_str(raw);
            out.push('\n');
            in_string = scan_line(raw, true, &mut 0, &mut 0);
            continue;
        }
        let t = raw.trim();
        if t.is_empty() {
            out.push('\n');
            continue;
        }
        let mut leading = 0isize;
        let mut net = 0isize;
        let ends_in_string = scan_line(t, false, &mut leading, &mut net);
        let level = (depth - leading).max(0);
        for _ in 0..level {
            out.push_str(&unit);
        }
        out.push_str(t);
        out.push('\n');
        depth = (depth + net).max(0);
        in_string = ends_in_string;
    }
    out
}

/// Scans a line for bracket balance; returns whether a string is still open at the line end.
fn scan_line(line: &str, mut in_string: bool, leading_closes: &mut isize, net: &mut isize) -> bool {
    let b = line.as_bytes();
    let mut i = 0;
    let mut seen = false;
    while i < b.len() {
        let c = b[i];
        if in_string {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            break;
        }
        match c {
            b'"' => {
                in_string = true;
                seen = true;
            }
            b'{' | b'(' | b'[' => {
                *net += 1;
                seen = true;
            }
            b'}' | b')' | b']' => {
                *net -= 1;
                if !seen {
                    *leading_closes += 1;
                }
            }
            b' ' | b'\t' => {}
            _ => seen = true,
        }
        i += 1;
    }
    in_string
}
