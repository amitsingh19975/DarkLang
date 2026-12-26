//! Semantic (type-checker backed) LSP features for Dark (`.dk`) files: resolution lookup, hover,
//! go-to-definition/type-definition, references, highlights, symbols, semantic tokens, completion,
//! folding, inlay hints, code actions and formatting.

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::comptime::fold::Folder;
use dark_lang_frontend::types::traits::{callable_as_method, members_of};
use dark_lang_frontend::check::side::{Resolution, CONTEXT_PARAM};
use dark_lang_frontend::doc::ResolvedLink;
use dark_lang_frontend::ids::{EntityId, TypeId};
use dark_lang_frontend::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use dark_lang_frontend::types::display as ty_display;
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::types::ty::Type;
use dark_lang_frontend::units::entity::{EntityKind, Import, Visibility};
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, CompletionItem, CompletionItemKind,
    Documentation, DocumentHighlight, DocumentHighlightKind, DocumentSymbol, FoldingRange,
    FoldingRangeKind, FormattingOptions, Hover, HoverContents, InlayHint, InlayHintKind,
    InlayHintLabel, InsertTextFormat, Location, MarkupContent, MarkupKind, Position, Range,
    SemanticToken, SemanticTokens, SymbolKind, TextEdit, WorkspaceEdit,
};

use crate::frontend_doc::{
    BUILTIN_DK_ATTRS, BUILTIN_DK_COMPLETIONS, BUILTIN_DK_DIRECTIVES, DkAnalysis, entity_name_span,
    fn_signature_line, is_dk_keyword, node_span, node_text, param_node_of_fn, word_at_offset,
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
    pub(crate) fn tree_tokens_pub(&self) -> Option<(&Tree, &Tokens)> {
        self.tree_tokens()
    }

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
    pub(crate) fn decl_name_span(tokens: &Tokens, tree: &Tree, decl: NodeId) -> Option<Span> {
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

    /// How to show a local's type: the checker's name, except when it is unknown or still holds a generic body's
    /// binders (`Holder($0)`, "decided per instance"), where what the initializer writes (`Self`) reads better.
    pub(crate) fn local_type_label(&self, ty: Option<TypeId>, init: NodeId) -> Option<String> {
        let open = ty.is_some_and(|t| self.frontend.session.types.is_open(t));
        match ty {
            Some(t) if !open => self.type_name(t).or_else(|| self.declared_type_text_of_init(init)),
            Some(t) => self.declared_type_text_of_init(init).or_else(|| self.type_name(t)),
            None => self.declared_type_text_of_init(init),
        }
    }

    pub(crate) fn type_name(&self, t: TypeId) -> Option<String> {
        let session = &self.frontend.session;
        // `Error` and `Deferred` ("known per instance") are the checker's, not something to show.
        if matches!(session.types.get(t), Type::Error | Type::Deferred) {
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

    pub(crate) fn decl_type(&self, decl: NodeId) -> Option<TypeId> {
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

    /// The field / variant under `offset`: its declaration name inside a type body, or the member
    /// name of `recv.name` / `.name` whose receiver (or expected) type is a user type.
    pub(crate) fn field_link_at(&self, offset: usize) -> Option<(ResolvedLink, Span)> {
        let (tree, tokens) = self.tree_tokens()?;
        let session = &self.frontend.session;
        let member_index = |owner: EntityId, name: &str| self.member_link(owner, name);
        // Declaration inside a type body of this file.
        for raw in 0..session.entities.len() {
            let eid = EntityId::new(raw as i32);
            let e = *session.entities.get(eid);
            if e.file != self.file || !matches!(e.kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union) {
                continue;
            }
            let Some(body) = tree.nodes(e.node).nth(3) else { continue };
            for c in tree.nodes(body) {
                if !matches!(tree.kind(c), K::Field | K::CtField | K::UsingField | K::Variant) {
                    continue;
                }
                if let Some(sp) = Self::decl_name_span(tokens, tree, c)
                    && offset >= sp.start()
                    && offset <= sp.end()
                    && let Some(l) = member_index(eid, &self.text[sp.start()..sp.end()])
                {
                    return Some((l, sp));
                }
            }
        }
        // Match-arm patterns `.green => ..`: the scrutinee's type owns the variant.
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::PatVariant {
                continue;
            }
            let all = node_span(tokens, tree, n);
            let Some(text) = self.text.get(all.start()..all.end()) else { continue };
            let Some(rest) = text.strip_prefix('.') else { continue };
            let len = rest.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(rest.len());
            let sp = Span::new(all.start() + 1, all.start() + 1 + len);
            if len > 0
                && offset >= sp.start()
                && offset <= sp.end()
                && let Some(owner) = self.expected_entity_for_dot(all.start())
                && let Some(l) = member_index(owner, &self.text[sp.start()..sp.end()])
            {
                return Some((l, sp));
            }
        }
        // Use: `recv.name` / `.name`.
        let side = session.sides.get(&self.file)?;
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            match tree.kind(n) {
                // `.red`: the expected type is the node's own type.
                K::ImplicitMember if side.contains(n) => {
                    let all = node_span(tokens, tree, n);
                    let sp = Span::new(all.start() + 1, all.end());
                    // A variant constructor call `.some(x)`: the call's result type is the enum.
                    let call_ty = (0..tree.len())
                        .map(|k| NodeId::new(k as i32))
                        .find(|&c| {
                            tree.kind(c) == K::Call && tree.nodes(c).next() == Some(n)
                        })
                        .and_then(|c| side.ty(c));
                    if offset >= sp.start()
                        && offset <= sp.end()
                        && let Some(owner) = side
                            .ty(n)
                            .and_then(|t| self.type_entity(t, 0))
                            .or_else(|| call_ty.and_then(|t| self.type_entity(t, 0)))
                        && let Some(l) = member_index(owner, &self.text[sp.start()..sp.end()])
                    {
                        return Some((l, sp));
                    }
                    continue;
                }
                // `Type.{ field = value }`: the literal's type owns the field.
                K::StructLit if side.contains(n) => {
                    let all = node_span(tokens, tree, n);
                    let owner = side.ty(n).and_then(|t| self.type_entity(t, 0)).or_else(|| {
                        // Anonymous `.{ .. }`: the type the position expects.
                        self.text[all.start()..].starts_with(".{").then(|| self.expected_entity_for_dot(all.start())).flatten()
                    });
                    for f in tree.nodes(n).filter(|&f| tree.kind(f) == K::FieldInit) {
                        if let Some(name) = tree.nodes(f).next()
                            && let Some(sp) = Self::name_token_span(tokens, tree, name)
                            && offset >= sp.start()
                            && offset <= sp.end()
                            && let Some(owner) = owner
                            && let Some(l) = member_index(owner, &self.text[sp.start()..sp.end()])
                        {
                            return Some((l, sp));
                        }
                    }
                    continue;
                }
                _ => {}
            }
            if tree.kind(n) != K::Member {
                continue;
            }
            let mut kids = tree.nodes(n);
            let (recv, name) = (kids.next(), kids.next());
            let Some(name) = name else { continue };
            let Some(sp) = Self::name_token_span(tokens, tree, name) else { continue };
            if offset < sp.start() || offset > sp.end() {
                continue;
            }
            let ty = recv
                .filter(|&r| tree.kind(r) != K::None && side.contains(r))
                .and_then(|r| match side.res(r) {
                    Resolution::Local(d) => self.decl_type_for_members(d),
                    _ => side.ty(r),
                })
                .filter(|&t| self.type_entity(t, 0).is_some())
                // `self.x`, chains and other receivers the checker left untyped: type the written expression.
                .or_else(|| {
                    recv.and_then(|r| self.expr_type_ending_at(node_span(tokens, tree, r).end()))
                        .filter(|&t| self.type_entity(t, 0).is_some())
                })
                .or_else(|| side.ty(n));
            let Some(owner) = ty.and_then(|t| self.type_entity(t, 0)) else { continue };
            if let Some(l) = member_index(owner, &self.text[sp.start()..sp.end()]) {
                return Some((l, sp));
            }
        }
        None
    }

    pub(crate) fn semantic_hover(&self, offset: usize) -> Option<Hover> {
        let (tree, tokens) = self.tree_tokens()?;
        let session = &self.frontend.session;
        if let Some((link, sp)) = self.field_link_at(offset)
            && let Some(md) = self.render_resolved_hover(&link)
        {
            return Some(Self::hover_md(md, self.line_index.range(&self.text, sp)));
        }
        let Some(r) = self.resolution_at(offset) else {
            let (m, sp) = self.method_at(offset)?;
            return Some(Self::hover_md(self.render_entity_hover(m), self.line_index.range(&self.text, sp)));
        };
        let range = self.line_index.range(&self.text, r.span);
        let name = self.text.get(r.span.start()..r.span.end())?.to_owned();
        match self.declared(r.res) {
            Resolution::Local(decl) => {
                let ty = match (tree.kind(decl) == K::Var).then(|| tree.nodes(decl).nth(3)).flatten() {
                    Some(init) => self.local_type_label(self.decl_type(decl), init),
                    None => self.decl_type(decl).and_then(|t| self.type_name(t)),
                };
                let kind = tree.kind(decl);
                if matches!(kind, K::Param | K::VariadicParam) {
                    let text = node_text(tokens, tree, decl);
                    let mut md = format!("```dark\n{text}\n```");
                    // An annotated parameter already shows its type; only `self` needs the resolved one.
                    if !text.contains(':')
                        && let Some(t) = ty
                    {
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
                let text = node_text(tokens, tree, p);
                let mut md = format!("```dark\n{text}\n```");
                if !text.contains(':')
                    && let Some(t) = self.node_type_at(offset).and_then(|t| self.type_name(t))
                {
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
                if let Some(section) = self.expansion_hover_section(offset) {
                    md.push_str("\n\n");
                    md.push_str(&section);
                }
                if let Some(t) = self.node_type_at(offset).and_then(|t| self.type_name(t))
                    && t != "()"
                    && !matches!(
                        session.entities.get(e).kind,
                        EntityKind::Function(_)
                            | EntityKind::Struct
                            | EntityKind::Enum
                            | EntityKind::Union
                            | EntityKind::Trait
                    )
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

    /// `res`, with `context` as the library's declaration of it, which is where it is explained.
    fn declared(&self, res: Resolution) -> Resolution {
        match res {
            Resolution::Param(CONTEXT_PARAM) => {
                let declaration = self.frontend.session.well_known.context_variable;
                declaration.map_or(res, Resolution::Entity)
            }
            other => other,
        }
    }

    pub(crate) fn semantic_goto_definition(&self, offset: usize) -> Option<Location> {
        let (tree, tokens) = self.tree_tokens()?;
        if let Some((link, _)) = self.field_link_at(offset)
            && let Some(loc) = self.definition_location(&link)
        {
            return Some(loc);
        }
        let Some(r) = self.resolution_at(offset) else {
            // A method on a receiver the checker left "decided per instance".
            return self.method_at(offset).and_then(|(m, _)| self.location_for_entity(m));
        };
        match self.declared(r.res) {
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
            Type::MemRef { elem, .. } => self.type_entity(*elem, depth + 1),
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

    /// The field or variant `name` of the type `owner` (declared in any file), as a doc link.
    pub(crate) fn member_link(&self, owner: EntityId, name: &str) -> Option<ResolvedLink> {
        let session = &self.frontend.session;
            let ent = *session.entities.get(owner);
            let src = session.sources.get(ent.file);
            let (t2, tk2) = (src.tree.get()?, src.lexed.get()?);
            let body = t2.nodes(ent.node).nth(3)?;
            let (mut fi, mut vi) = (0, 0);
            for c in t2.nodes(body) {
                let is_field = matches!(t2.kind(c), K::Field | K::CtField | K::UsingField);
                if !is_field && t2.kind(c) != K::Variant {
                    continue;
                }
                let matches_name = t2
                    .nodes(c)
                    .nth(1)
                    .and_then(|n| t2.token(n))
                    .is_some_and(|tok| tk2.get_token_text(tok) == name);
                let link = if is_field {
                    ResolvedLink::Field { owner, index: fi }
                } else {
                    ResolvedLink::Variant { owner, index: vi }
                };
                if matches_name {
                    return Some(link);
                }
                if is_field {
                    fi += 1;
                } else {
                    vi += 1;
                }
            }
            None
    }

    /// Every occurrence in this file of the field / variant `link` denotes (declaration flagged).
    pub(crate) fn member_occurrences(&self, link: &ResolvedLink) -> Vec<(Span, bool)> {
        let Some((_, tokens)) = self.tree_tokens() else { return Vec::new() };
        let session = &self.frontend.session;
        let (ResolvedLink::Field { owner, index } | ResolvedLink::Variant { owner, index }) = link else {
            return Vec::new();
        };
        let ent = *session.entities.get(*owner);
        // Declaration name span (when the owner is declared in this file) and the member's name.
        let src = session.sources.get(ent.file);
        let (Some(otree), Some(otokens)) = (src.tree.get(), src.lexed.get()) else { return Vec::new() };
        let Some(body) = otree.nodes(ent.node).nth(3) else { return Vec::new() };
        let is_field = matches!(link, ResolvedLink::Field { .. });
        let Some(decl) = otree
            .nodes(body)
            .filter(|&c| {
                if is_field {
                    matches!(otree.kind(c), K::Field | K::CtField | K::UsingField)
                } else {
                    otree.kind(c) == K::Variant
                }
            })
            .nth(*index)
        else {
            return Vec::new();
        };
        let Some(name) = otree
            .nodes(decl)
            .nth(1)
            .and_then(|n| otree.token(n))
            .map(|tok| otokens.get_token_text(tok).to_string())
        else {
            return Vec::new();
        };
        let decl_span = (ent.file == self.file)
            .then(|| Self::decl_name_span(otokens, otree, decl))
            .flatten();
        let mut out: Vec<(Span, bool)> = Vec::new();
        for i in 0..tokens.size() {
            let tok = TokenIndex::new(i as i32);
            if tokens.get_kind(tok) != Tok::Identifier || tokens.get_token_text(tok) != name.as_str() {
                continue;
            }
            let s = tokens.get_token_offset(tok) as usize;
            let sp = Span::new(s, s + name.len());
            if self.field_link_at(s).is_some_and(|(l, _)| l == *link) {
                out.push((sp, decl_span == Some(sp)));
            }
        }
        out
    }

    /// Every occurrence (declaration first) of entity `e` in this file: resolved names plus type-position
    /// identifiers that resolve to it.
    pub(crate) fn entity_occurrences(&self, e: EntityId) -> Vec<(Span, bool)> {
        let mut out: Vec<(Span, bool)> = Vec::new();
        let Some((tree, tokens)) = self.tree_tokens() else { return out };
        let session = &self.frontend.session;
        let names = self.name_resolutions();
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
        out.sort_by_key(|(s, _)| s.start());
        out
    }

    /// Occurrence spans (declaration first) of the symbol under the cursor.
    fn symbol_occurrences(&self, offset: usize) -> Option<(Vec<(Span, bool)>, Option<EntityId>)> {
        let (tree, tokens) = self.tree_tokens()?;
        let session = &self.frontend.session;
        // Fields and variants carry no checker resolution: resolve them structurally.
        if let Some((link, _)) = self.field_link_at(offset) {
            let mut occ = self.member_occurrences(&link);
            occ.sort_by_key(|(s, _)| s.start());
            if !occ.is_empty() {
                return Some((occ, None));
            }
        }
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
                out = self.entity_occurrences(e);
                return Some((out, ent));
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
    pub(crate) fn receiver_type_before(&self, end: usize) -> Option<TypeId> {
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
                    if let Some(t) = self.decl_type_for_members(d) {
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
        // 2. Unchecked body (`x.` parses badly): match the identifier against the enclosing
        //    function's parameters, then its locals, by name.
        if let Some(owner) = self.enclosing_entity_at_offset(trimmed_end.saturating_sub(1)) {
            let oent = *session.entities.get(owner);
            let tail: String = self.text[..trimmed_end]
                .chars()
                .rev()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            if !tail.is_empty() {
                for i in 0..64 {
                    let Some(p) = param_node_of_fn(tree, oent.node, i) else { break };
                    if Self::decl_name_span(tokens, tree, p)
                        .and_then(|sp| self.text.get(sp.start()..sp.end()))
                        == Some(tail.as_str())
                        && let Some(Header::Function(h)) = session.entities.header(owner)
                        && let Some(par) = h.params.get(i)
                        && !matches!(session.types.get(par.ty), Type::Error)
                    {
                        return Some(par.ty);
                    }
                }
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
    /// The members of the extensions that apply to `ty` here, general ones (`extend $T where Integer(T)`) included: what
    /// the checker's method lookup would find.
    pub(crate) fn extension_members_for(&self, ty: TypeId) -> Vec<(String, EntityId)> {
        let session = &self.frontend.session;
        let mut folder = Folder::new(session, self.frontend.sched.stages());
        let mut members: Vec<EntityId> =
            members_of(&mut folder, self.file, ty, None).unwrap_or_default().into_iter().map(|(e, _)| e).collect();
        // a generic type with its arguments not known (named bare, `Vec.`, or inside its own generic declaration) can't
        // be matched against an extension's target: those of the same struct or enum are offered
        if let Type::Nominal { entity, args } = session.types.get(ty)
            && (args.is_empty() || session.types.is_open(ty) || session.types.has_param(ty))
        {
            for raw in 0..session.entities.len() {
                let eid = EntityId::new(raw as i32);
                let Some(owner) = session.entities.get(eid).owner else { continue };
                if matches!(session.entities.header(owner), Some(Header::Extension { target, .. })
                    if matches!(session.types.get(*target), Type::Nominal { entity: t, .. } if t == entity))
                    && !members.contains(&eid)
                {
                    members.push(eid);
                }
            }
        }
        members
            .into_iter()
            .filter_map(|eid| {
                let ent = *session.entities.get(eid);
                let name = ent.name?;
                (matches!(ent.kind, EntityKind::Function(_)) && self.accessible(ent.file, ent.visibility))
                    .then(|| (session.stores.identifiers().get(name).to_owned(), eid))
            })
            .collect()
    }

    /// The free functions `x.f(...)` can name for a value of type `ty` (universal call syntax).
    pub(crate) fn free_methods_for(&self, ty: TypeId) -> Vec<(String, EntityId)> {
        let session = &self.frontend.session;
        let mut folder = Folder::new(session, self.frontend.sched.stages());
        callable_as_method(&mut folder, self.file, ty)
            .into_iter()
            .filter_map(|eid| {
                let ent = *session.entities.get(eid);
                let name = session.stores.identifiers().get(ent.name?);
                (self.accessible(ent.file, ent.visibility) && name.starts_with(|c: char| c.is_alphabetic() || c == '_'))
                    .then(|| (name.to_owned(), eid))
            })
            .collect()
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
        let end = rstart + recv_expr.len();
        let Some(ty) = self.expr_type_ending_at(end).or_else(|| self.receiver_type_before(end)) else {
            return Vec::new();
        };
        let named = |all: Vec<(String, EntityId)>| -> Vec<EntityId> {
            all.into_iter().filter(|(n, _)| n == method).map(|(_, e)| e).collect()
        };
        // the type's own member wins over a free function of the name
        let members = named(self.extension_members_for(ty));
        if members.is_empty() { named(self.free_methods_for(ty)) } else { members }
    }

    // ------------------------------------------------------------ completion

    /// `(attributes, prototype)` of a declaration: attributes (`@pure @inline`) split from the
    /// one-line prototype (`name :: fn(a: i32, b: i32) -> i32`), so docs lead with the signature.
    pub(crate) fn entity_prototype(&self, eid: EntityId) -> Option<(String, String)> {
        let session = &self.frontend.session;
        let e = *session.entities.get(eid);
        let tokens = session.sources.get(e.file).lexed.get()?;
        let tree = session.sources.get(e.file).tree.get()?;
        let node_sp = node_span(tokens, tree, e.node);
        let name_sp = entity_name_span(tokens, tree, e.node);
        if node_sp.is_empty() || name_sp.is_empty() || name_sp.start() < node_sp.start() {
            return None;
        }
        let src = tokens.source.as_str();
        let attrs = strip_noise_attrs(&collapse_ws(src.get(node_sp.start()..name_sp.start())?));
        let mut end = node_sp.end();
        if tree.kind(e.node) == K::Const
            && let Some(val) = tree.nodes(e.node).nth(3)
        {
            if tree.kind(val) == K::Fn {
                if let Some(body) = tree.nodes(val).nth(4)
                    && tree.kind(body) != K::None
                {
                    let bn = tree.cst.node(body);
                    if bn.token.is_valid() {
                        end = tokens.get_token_offset(bn.token.start_index()) as usize;
                    }
                }
            } else if matches!(tree.kind(val), K::Struct | K::Enum | K::Union | K::Trait)
                && let Some(rel) = src.get(name_sp.start()..end)?.find('{')
            {
                end = name_sp.start() + rel;
            }
        }
        if end <= name_sp.start() {
            end = node_sp.end();
        }
        let mut sig = collapse_ws(src.get(name_sp.start()..end.min(src.len()))?);
        if let Some(stripped) = sig.strip_suffix(" =") {
            sig = stripped.to_owned();
        }
        if sig.chars().count() > 240 {
            sig = sig.chars().take(240).collect::<String>() + "…";
        }
        Some((attrs, sig))
    }

    /// `**Parameters**` markdown list (`- `name: T` — doc`) of a function, empty when none.
    pub(crate) fn params_markdown(&self, eid: EntityId) -> String {
        let session = &self.frontend.session;
        let e = *session.entities.get(eid);
        let fdoc = session.fn_doc(eid);
        let (Some(tokens), Some(tree)) = (
            session.sources.get(e.file).lexed.get(),
            session.sources.get(e.file).tree.get(),
        ) else {
            return String::new();
        };
        let mut lines = Vec::new();
        for i in 0..64 {
            let Some(p) = param_node_of_fn(tree, e.node, i) else { break };
            let text = collapse_ws(&node_text(tokens, tree, p));
            let doc = fdoc
                .as_ref()
                .and_then(|fd| fd.params.get(i))
                .and_then(|o| o.as_ref())
                .map(|d| collapse_ws(&d.raw_markdown));
            lines.push(match doc {
                Some(d) if !d.is_empty() => format!("- `{text}` — {d}"),
                _ => format!("- `{text}`"),
            });
        }
        if lines.is_empty() || (lines.len() == 1 && lines[0] == "- `self`") {
            String::new()
        } else {
            format!("\n\n**Parameters**\n{}", lines.join("\n"))
        }
    }

    /// Full markdown for a declaration: prototype block, parameter list with docs, summary, returns.
    pub(crate) fn entity_markdown(&self, eid: EntityId) -> String {
        let session = &self.frontend.session;
        let e = *session.entities.get(eid);
        let mut md = String::new();
        if let Some((attrs, sig)) = self.entity_prototype(eid) {
            md.push_str("```dark\n");
            if !attrs.is_empty() {
                md.push_str(&attrs);
                md.push('\n');
            }
            md.push_str(&sig);
            md.push_str("\n```");
        }
        if matches!(e.kind, EntityKind::Function(_)) {
            md.push_str(&self.params_markdown(eid));
            if let Some(fd) = session.fn_doc(eid) {
                if let Some(item) = &fd.item {
                    md.push_str("\n\n");
                    md.push_str(&item.raw_markdown);
                }
                if let Some(ret) = &fd.return_doc {
                    md.push_str("\n\n**Returns:** ");
                    md.push_str(&ret.raw_markdown);
                }
            }
        } else if let Some(doc) = session.entity_doc(eid) {
            md.push_str("\n\n");
            md.push_str(&doc.raw_markdown);
        }
        if e.file != self.file {
            let m = &session.sources.get(e.file).module;
            if let Some(line) = self.interop_defined_in(e.file) {
                md.push_str(&format!("\n\n{line}"));
            } else if !m.is_empty() {
                md.push_str(&format!("\n\n*Defined in `{m}`*"));
            }
        }
        md
    }

    fn entity_data(&self, eid: EntityId) -> serde_json::Value {
        serde_json::json!({ "uri": self.uri.as_str(), "e": eid.value() })
    }

    /// `completionItem/resolve`: fills prototype `detail` and full markdown `documentation` lazily.
    pub fn resolve_completion(&self, mut item: CompletionItem) -> CompletionItem {
        let Some(raw) = item.data.as_ref().and_then(|d| d.get("e")).and_then(|v| v.as_i64()) else {
            return item;
        };
        let eid = EntityId::new(raw as i32);
        if (raw as usize) >= self.frontend.session.entities.len() {
            return item;
        }
        if let Some((_, sig)) = self.entity_prototype(eid) {
            // The prototype lives in the docs code block; clients (e.g. Neovim) render `detail`
            // above the docs, so keeping it too would show the signature twice.
            let _ = sig;
            item.detail = None;
        }
        let md = self.entity_markdown(eid);
        if !md.is_empty() {
            item.documentation = Some(Documentation::MarkupContent(MarkupContent {
                kind: MarkupKind::Markdown,
                value: md,
            }));
        }
        item
    }

    /// Whether a declaration in `file` with visibility `vis` may be named from the open file:
    /// same file always, `@private` (package) within the same package, public everywhere.
    pub(crate) fn accessible(&self, file: dark_lang_frontend::ids::FileId, vis: Visibility) -> bool {
        if file == self.file {
            return true;
        }
        match vis {
            Visibility::Public => true,
            Visibility::Package => {
                let s = &self.frontend.session.sources;
                s.get(file).package == s.get(self.file).package
            }
            Visibility::File => false,
        }
    }

    /// Whether the function's first parameter is `self` (an instance method, callable as `x.f()`).
    pub(crate) fn takes_self(&self, eid: EntityId) -> bool {
        let session = &self.frontend.session;
        match session.entities.header(eid) {
            Some(Header::Function(h)) => h
                .params
                .first()
                .is_some_and(|p| p.name == session.common.self_),
            // Header not computed yet (nothing called it): read the first parameter from the syntax.
            _ => {
                let ent = *session.entities.get(eid);
                let sf = session.sources.get(ent.file);
                let (Some(tree), Some(tokens)) = (sf.tree.get(), sf.lexed.get()) else { return true };
                param_node_of_fn(tree, ent.node, 0)
                    .and_then(|p| Self::decl_name_span(tokens, tree, p))
                    .and_then(|sp| tokens.source.as_str().get(sp.start()..sp.end()))
                    .is_some_and(|name| name == "self")
            }
        }
    }

    pub(crate) fn function_item(&self, label: String, eid: EntityId, kind: CompletionItemKind) -> CompletionItem {
        CompletionItem {
            label,
            kind: Some(kind),
            detail: self.entity_prototype(eid).map(|(_, s)| s),
            data: Some(self.entity_data(eid)),
            ..Default::default()
        }
    }

    /// Whether a completion item can be written where a type goes: a type, a trait, a module on the way to one, a
    /// function or constant that gives a type (`UInt(8)`, `str`), or a `$T` in scope.
    fn names_a_type(&self, item: &CompletionItem) -> bool {
        let detail = item.detail.as_deref().unwrap_or("");
        match item.kind {
            Some(
                CompletionItemKind::STRUCT
                | CompletionItemKind::ENUM
                | CompletionItemKind::INTERFACE
                | CompletionItemKind::MODULE
                | CompletionItemKind::TYPE_PARAMETER,
            ) => true,
            Some(CompletionItemKind::KEYWORD) => {
                detail == "primitive type" || matches!(item.label.as_str(), "fn" | "some" | "dyn")
            }
            Some(CompletionItemKind::FUNCTION) => detail.ends_with("-> type") || detail.contains("-> type "),
            Some(CompletionItemKind::VARIABLE) => detail == "type",
            Some(CompletionItemKind::CONSTANT) => {
                is_primitive(&item.label)
                    || (item.label.starts_with(|c: char| c.is_uppercase())
                        && !item
                            .label
                            .chars()
                            .all(|c| c.is_uppercase() || c == '_' || c.is_ascii_digit()))
                    || detail == "type"
            }
            _ => item.label == "Self",
        }
    }

    pub fn completion_with_options(&self, pos: Position, snippets: bool) -> Vec<CompletionItem> {
        if self.provisional {
            return Vec::new();
        }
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

        // A dangling `expr.` breaks parsing: complete against the placeholder-patched analysis.
        if prev == Some(b'.')
            && let Some(p) = &self.patched
        {
            return p.completion_with_options(pos, snippets);
        }

        // Nothing to complete inside comments and string text (interpolations `{x.|}` still complete).
        if self.in_comment_or_string(offset) {
            return Vec::new();
        }

        // `use std.core.|`: module paths; `use std.core.option.{ | }`: module members.
        if let Some(items) = self.use_path_items(offset) {
            return items;
        }
        if let Some(items) = self.use_brace_items(offset) {
            return items;
        }

        // `@compiler(|)`, `builtin.|`, `#ir.|`: the compiler's names.
        if let Some(items) = self.compiler_name_items(offset) {
            return items;
        }

        // Attribute argument completion (`@inline(|)`, `@repr(|)`, `@private(|)`, `@drop(|)`, etc.).
        if let Some(items) = attr_arg_items(before) {
            return items;
        }

        // Inside a foreign import `@c(...)`: header names / option keys.
        if let Some(items) = self.interop_completion(offset) {
            return items;
        }

        // Attribute completion `@...`.
        if prev == Some(b'@') {
            for &(name, detail, doc) in BUILTIN_DK_ATTRS {
                items.push(builtin_item(name, CompletionItemKind::PROPERTY, detail, doc));
            }
            return items;
        }
        // Comptime directives `#...`.
        if prev == Some(b'#') {
            for &(name, detail, snippet, doc) in BUILTIN_DK_DIRECTIVES {
                let mut item = builtin_item(name, CompletionItemKind::KEYWORD, detail, doc);
                if snippets && let Some(snip) = snippet {
                    item.insert_text = Some(snip.to_owned());
                    item.insert_text_format = Some(InsertTextFormat::SNIPPET);
                }
                items.push(item);
            }
            return items;
        }
        // Member / tag / flavour completion `expr.|`.
        if prev == Some(b'.') && !before[..ws - 1].ends_with('.') {
            let dot = ws - 1;
            let recv_end = before[..dot].trim_end().len();
            let has_receiver = recv_end > 0
                && before.as_bytes()[recv_end - 1] != b'('
                && before.as_bytes()[recv_end - 1] != b','
                && before.as_bytes()[recv_end - 1] != b'='
                && dot == recv_end;
            // Keyword flavour completion: `fn.|`, `struct.|`, `enum.|`, `use.|`.
            if has_receiver && let Some(items) = keyword_flavour_items(&before[..recv_end]) {
                return items;
            }
            // `T.Info.|`, `T.Info.flags.|`: the members of the reflection record.
            if has_receiver && let Some(items) = self.type_info_member_items(recv_end) {
                return items;
            }
            // `Color.|` / `P.|`: variants and associated functions, never instance members.
            if has_receiver && let Some(e) = self.type_named_by_receiver(recv_end) {
                let mut items = self.type_member_items(e);
                items.extend(self.info_item());
                dedup_items(&mut items);
                return items;
            }
            // `T.|`, `i32.|`: `Info` beside whatever else the type has.
            if has_receiver && self.receiver_is_type(recv_end, offset) {
                items.extend(self.info_item());
            }
            // `self.` inside a defaulted method of a `trait { ... }`: offer the trait's own & supertrait methods.
            // `Self.` inside a `trait { ... }`: offer associated types and static trait functions.
            if has_receiver {
                match self.dotted_path_ending_at(recv_end).as_deref() {
                    Some("self") => {
                        let trait_methods = self.trait_self_member_items(offset);
                        if !trait_methods.is_empty() {
                            items.extend(trait_methods);
                        }
                    }
                    Some("Self") => {
                        let trait_static = self.trait_self_type_member_items(offset);
                        if !trait_static.is_empty() {
                            items.extend(trait_static);
                        }
                    }
                    _ => {}
                }
            }
            if has_receiver {
                let mut found = !items.is_empty();
                if let Some(ty) = self.expr_type_ending_at(recv_end).or_else(|| self.receiver_type_before(recv_end)) {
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
                            for f in h.fields.iter().filter(|f| {
                                self.accessible(
                                    session.entities.get(*entity).file,
                                    match f.visibility {
                                        dark_lang_frontend::comptime::value::CtVisibility::Public => Visibility::Public,
                                        dark_lang_frontend::comptime::value::CtVisibility::Package => Visibility::Package,
                                        dark_lang_frontend::comptime::value::CtVisibility::File => Visibility::File,
                                    },
                                )
                            }) {
                                items.push(CompletionItem {
                                    label: session.stores.identifiers().get(f.name).to_owned(),
                                    kind: Some(CompletionItemKind::FIELD),
                                    detail: self.type_name(f.ty),
                                    ..Default::default()
                                });
                            }
                        }
                        // a module alias has the placeholder type `()`: its members are the module's, not `()`'s (which has `eq`)
                        if matches!(session.types.get(t), Type::Unit) {
                            continue;
                        }
                        for (name, eid) in self.extension_members_for(t) {
                            if self.takes_self(eid) {
                                items.push(self.function_item(name, eid, CompletionItemKind::METHOD));
                            }
                        }
                    }
                    // universal call syntax: free functions that take the value first, after its own members (which win)
                    if !matches!(session.types.get(ty), Type::Unit) {
                        let own: Vec<String> = items.iter().map(|i| i.label.clone()).collect();
                        for (name, eid) in self.free_methods_for(ty) {
                            if own.contains(&name) {
                                continue;
                            }
                            let mut item = self.function_item(name.clone(), eid, CompletionItemKind::FUNCTION);
                            item.sort_text = Some(format!("~{name}"));
                            items.push(item);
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
                        EntityKind::Import(Import::Module(f)) => self.push_module_members(f, &mut items),
                        EntityKind::Enum => {
                            let nt = session.entities.nominal_type(e, &session.types);
                            for (name, m) in self.extension_members_for(nt) {
                                if !self.takes_self(m) {
                                    items.push(self.function_item(name, m, CompletionItemKind::FUNCTION));
                                }
                            }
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
                if items.is_empty() && let Some(path) = self.dotted_path_ending_at(recv_end) {
                    // Module aliases / paths carry no checker resolution: resolve the written path.
                    let session = &self.frontend.session;
                    match session.resolve_doc_link(self.file, self.enclosing_entity_at_offset(offset), &path) {
                        ResolvedLink::Module(f) => {
                            found = true;
                            self.push_module_members(f, &mut items);
                        }
                        ResolvedLink::Entity(e)
                            if matches!(
                                session.entities.get(e).kind,
                                EntityKind::Struct | EntityKind::Enum | EntityKind::Union
                            ) =>
                        {
                            found = true;
                            let nt = session.entities.nominal_type(e, &session.types);
                            for (name, m) in self.extension_members_for(nt) {
                                if !self.takes_self(m) {
                                    items.push(self.function_item(name, m, CompletionItemKind::FUNCTION));
                                }
                            }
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
            // `a: Color = .|`, `paint(.|)`, `return .|`, `match c { .| }`: members of the expected type.
            if !has_receiver && let Some(items) = self.implicit_member_items(dot) {
                return items;
            }
            // nothing is known of the receiver: it may be a module path written out (`std.core.|`), else say nothing
            // rather than offer unrelated tags
            if has_receiver {
                if let Some(path) = self.dotted_path_ending_at(recv_end)
                    && let Some(modules) = self.module_path_items(&format!("{path}."))
                {
                    items.extend(modules);
                }
                return items;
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

        // where a type is written, only types (and what leads to one) are offered
        let types_only = in_type_position(&self.text[..prefix_start]);

        // `P.{ | }` / `.{ x = 1, | }`: the literal's remaining field names.
        if let Some(items) = self.struct_literal_field_items(prefix_start) {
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
            let documentation = {
                let md = self.entity_markdown(eid);
                (!md.is_empty()).then(|| {
                    Documentation::MarkupContent(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value: md,
                    })
                })
            };
            let detail = self.entity_prototype(eid).map(|(_, s)| s);
            items.push(CompletionItem {
                label: name,
                kind: Some(kind),
                detail,
                documentation,
                data: Some(self.entity_data(eid)),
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
                        if self.accessible(en.file, en.visibility)
                            && !matches!(en.kind, EntityKind::Import(_))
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
            "isize", "f16", "bf16", "f32", "f64", "f128", "bool", "str", "char", "type", "never",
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
        if !types_only {
            for &(name, detail, doc) in BUILTIN_DK_ATTRS {
                let mut item = builtin_item(
                    &format!("@{name}"),
                    CompletionItemKind::PROPERTY,
                    detail,
                    doc,
                );
                item.sort_text = Some(format!("~@{name}"));
                items.push(item);
            }
        }
        items.extend(self.self_type_item(offset));
        items.extend(self.trait_scope_items(offset));
        items.extend(self.trait_member_items(offset, prefix_start, snippets));
        items.extend(self.auto_import_items(&self.text[prefix_start..offset.min(self.text.len())]));
        dedup_items(&mut items);
        if types_only {
            items.retain(|item| self.names_a_type(item));
        }
        items
    }

    /// The public items of module `f` as completion items (including `use.export` re-exports).
    pub(crate) fn push_module_members(&self, f: dark_lang_frontend::ids::FileId, items: &mut Vec<CompletionItem>) {
        let session = &self.frontend.session;
        let Some(sc) = session.sources.get(f).scope.get() else { return };
        for id in sc.names() {
            for &m in sc.get(id) {
                let me = session.entities.get(m);
                let name = session.stores.identifiers().get(id);
                if self.accessible(me.file, me.visibility)
                    && !matches!(me.kind, EntityKind::Import(Import::Module(_)))
                    && !name.starts_with("__")
                {
                    let target = match me.kind {
                        EntityKind::Import(Import::Item { from, item }) => session
                            .sources
                            .get(from)
                            .scope
                            .get()
                            .and_then(|s| s.get(item).first().copied())
                            .unwrap_or(m),
                        _ => m,
                    };
                    items.push(item_for_entity(self, name, target));
                }
            }
        }
    }

    /// The `a.b.c` identifier chain ending at byte `end`.
    /// The record type `T.Info` gives (`core.reflection.TypeInfo`).
    pub(crate) fn type_info_type(&self) -> Option<TypeId> {
        let session = &self.frontend.session;
        match session.entities.header(session.well_known.type_info?)? {
            Header::Function(h) => h.result,
            _ => None,
        }
    }

    fn info_item(&self) -> Option<CompletionItem> {
        // (nothing here needs the record's header, which is only made once something reads `.Info`)
        self.frontend.session.well_known.type_info?;
        Some(CompletionItem {
            label: "Info".to_owned(),
            kind: Some(CompletionItemKind::PROPERTY),
            detail: Some("TypeInfo".to_owned()),
            documentation: Some(lsp_types::Documentation::String("The type's reflection record: size, alignment, kind, flags, members.".to_owned())),
            ..Default::default()
        })
    }

    /// Whether the name before the dot at `end` is a type: a built-in one, or a type parameter of what surrounds it.
    fn receiver_is_type(&self, end: usize, offset: usize) -> bool {
        let Some(path) = self.dotted_path_ending_at(end) else { return false };
        let sized = |p: &str| path.strip_prefix(p).is_some_and(|bits| !bits.is_empty() && bits.bytes().all(|b| b.is_ascii_digit()));
        if matches!(path.as_str(), "usize" | "isize" | "bool" | "str" | "char") || sized("i") || sized("u") || sized("f") {
            return true;
        }
        let owner = self.enclosing_entity_at_offset(offset);
        matches!(self.frontend.session.resolve_doc_link(self.file, owner, &path), ResolvedLink::GenericParam { .. })
    }

    /// The members after `.Info` at `end`: of the record, or of the field of it that was named.
    fn type_info_member_items(&self, end: usize) -> Option<Vec<CompletionItem>> {
        let path = self.dotted_path_ending_at(end)?;
        let mut segments = path.split('.').skip_while(|s| *s != "Info");
        segments.next()?;
        let session = &self.frontend.session;
        let mut ty = self.type_info_type()?;
        for field in segments {
            let Type::Nominal { entity, .. } = session.types.get(ty) else { return None };
            let Some(Header::Record(h)) = session.entities.header(*entity) else { return None };
            ty = h.fields.iter().find(|f| session.stores.identifiers().get(f.name) == field)?.ty;
        }
        let Type::Nominal { entity, .. } = session.types.get(ty) else { return None };
        let mut items = Vec::new();
        if let Some(Header::Record(h)) = session.entities.header(*entity) {
            for field in &h.fields {
                let name = session.stores.identifiers().get(field.name).to_owned();
                let documentation = self
                    .member_link(*entity, &name)
                    .and_then(|link| self.render_resolved_hover(&link))
                    .map(|value| lsp_types::Documentation::MarkupContent(lsp_types::MarkupContent { kind: lsp_types::MarkupKind::Markdown, value }));
                items.push(CompletionItem {
                    label: name,
                    kind: Some(CompletionItemKind::FIELD),
                    detail: self.type_name(field.ty),
                    documentation,
                    ..Default::default()
                });
            }
        }
        for (name, member) in self.extension_members_for(ty) {
            if self.takes_self(member) {
                items.push(self.function_item(name, member, CompletionItemKind::METHOD));
            }
        }
        dedup_items(&mut items);
        Some(items)
    }

    fn dotted_path_ending_at(&self, end: usize) -> Option<String> {
        let bytes = self.text.as_bytes();
        let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let mut start = end;
        while start > 0 && (is_id(bytes[start - 1]) || bytes[start - 1] == b'.') {
            start -= 1;
        }
        let path = &self.text[start..end];
        (!path.is_empty() && !path.starts_with('.') && !path.ends_with('.')).then(|| path.to_owned())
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
                    // the text pieces are strings; each `{...}` hole is code, whose own tokens the loop
                    // goes on to classify (so `f"{count(7)}"` colours `count` and `7` as code)
                    for (ps, pe) in string_pieces(text, start, end.min(text.len())) {
                        raw.push((ps, pe, TT_STRING, 0));
                    }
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
                    let Some(name) = self.local_type_label(ty, kids[3]) else {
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
        let mut actions = self.expansion_code_actions(range);
        actions.extend(self.name_fix_actions(range));
        actions.extend(self.trait_member_actions(range));
        actions.extend(self.match_arm_actions(range));
        actions.extend(self.unused_fix_actions(range));
        actions.extend(self.call_and_type_fix_actions(range));
        actions.extend(self.refactor_actions(range));
        actions.extend(self.quick_fixes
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
            }));
        actions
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

/// Argument completions inside `@attr(...)` such as `@inline(|)`, `@repr(|)`, `@private(|)`, `@drop(|)`.
fn attr_arg_items(before: &str) -> Option<Vec<CompletionItem>> {
    let line = &before[before.rfind('\n').map_or(0, |i| i + 1)..];
    let open = line.rfind('(')?;
    // Must not have closed the paren before the cursor.
    if line[open + 1..].contains(')') {
        return None;
    }
    let head = line[..open].trim_end();
    let at = head.rfind('@')?;
    let attr = &head[at + 1..];
    if attr.is_empty() || !attr.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let inside = line[open + 1..].trim_start();
    let after_dot = inside.ends_with('.')
        || inside
            .trim_end_matches(|c: char| c.is_ascii_alphanumeric() || c == '_')
            .ends_with('.');
    let entries: &[(&str, CompletionItemKind, &str, &str)] = match attr {
        "inline" => &[
            ("always", CompletionItemKind::ENUM_MEMBER, "Force inlining (`alwaysinline`)", "Force the inliner to inline this function regardless of cost."),
            ("never", CompletionItemKind::ENUM_MEMBER, "Forbid inlining (`noinline`)", "Prevent this function from ever being inlined."),
            ("hint", CompletionItemKind::ENUM_MEMBER, "Hint inlining (`inlinehint`)", "Prefer inlining this function when profitable."),
        ],
        "tailcall" => &[
            ("must", CompletionItemKind::ENUM_MEMBER, "Guaranteed tail call (`musttail`)", "Require LLVM `musttail` / O(1)-stack tail-call optimization."),
            ("always", CompletionItemKind::ENUM_MEMBER, "Guaranteed tail call (`musttail`)", "Alias for `must`: require guaranteed tail-call optimization."),
            ("hint", CompletionItemKind::ENUM_MEMBER, "Hint tail-call optimization (`tail`)", "Request tail-call optimization on eligible tail calls."),
            ("never", CompletionItemKind::ENUM_MEMBER, "Disable tail-call optimization (`notail`)", "Prevent TCO and tail-call marking on this function or call."),
        ],
        "repr" => &[
            ("c", CompletionItemKind::ENUM_MEMBER, "C ABI layout", "Fixed C field order, no field reordering, and no enum niche optimization."),
            ("packed", CompletionItemKind::ENUM_MEMBER, "Bit-packed layout", "Pack fields tightly into a bit-packed integer."),
            ("transparent", CompletionItemKind::ENUM_MEMBER, "Transparent wrapper layout", "Use the exact ABI representation of the single non-zero-sized field."),
        ],
        "align" => {
            if after_dot {
                &[
                    ("cacheline", CompletionItemKind::ENUM_MEMBER, "Target data cache line size", "Align to the target's data cache line size (e.g. 64 on x86-64, 128 on Apple Silicon)."),
                    ("falseSharing", CompletionItemKind::ENUM_MEMBER, "Destructive interference size", "Align to the target's false-sharing separation size (at least the cache line size)."),
                    ("simd", CompletionItemKind::ENUM_MEMBER, "Target SIMD vector width", "Align to the target's SIMD vector register width in bytes (16 on NEON/SSE, 32 on AVX2, 64 on AVX-512)."),
                    ("page", CompletionItemKind::ENUM_MEMBER, "Target OS memory page size", "Align to the target OS page size (16384 on Apple Silicon, 4096 elsewhere)."),
                    ("pointer", CompletionItemKind::ENUM_MEMBER, "Target pointer width", "Align to the target's pointer width in bytes (4 or 8)."),
                ]
            } else {
                &[
                    (".cacheline", CompletionItemKind::ENUM_MEMBER, "Target data cache line size", "Align to the target's data cache line size (e.g. 64 on x86-64, 128 on Apple Silicon)."),
                    (".falseSharing", CompletionItemKind::ENUM_MEMBER, "Destructive interference size", "Align to the target's false-sharing separation size (at least the cache line size)."),
                    (".simd", CompletionItemKind::ENUM_MEMBER, "Target SIMD vector width", "Align to the target's SIMD vector register width in bytes (16 on NEON/SSE, 32 on AVX2, 64 on AVX-512)."),
                    (".page", CompletionItemKind::ENUM_MEMBER, "Target OS memory page size", "Align to the target OS page size (16384 on Apple Silicon, 4096 elsewhere)."),
                    (".pointer", CompletionItemKind::ENUM_MEMBER, "Target pointer width", "Align to the target's pointer width in bytes (4 or 8)."),
                    ("64", CompletionItemKind::CONSTANT, "64-byte alignment", "Explicit 64-byte minimum alignment (any power-of-two comptime integer expression is valid)."),
                    ("128", CompletionItemKind::CONSTANT, "128-byte alignment", "Explicit 128-byte minimum alignment (any power-of-two comptime integer expression is valid)."),
                ]
            }
        }
        "private" => &[
            ("file", CompletionItemKind::ENUM_MEMBER, "File-private visibility", "Restrict visibility to the declaring file only (instead of the whole package)."),
        ],
        "drop" => {
            if after_dot {
                &[("explicit", CompletionItemKind::ENUM_MEMBER, "Explicit linear consumer", "Require callers to consume values explicitly via a `@drop(.explicit)` method.")]
            } else {
                &[(".explicit", CompletionItemKind::ENUM_MEMBER, "Explicit linear consumer", "Require callers to consume values explicitly via a `@drop(.explicit)` method.")]
            }
        }
        "copy" => {
            if after_dot {
                &[("explicit", CompletionItemKind::ENUM_MEMBER, "Explicit copy only", "Disable implicit bitwise copying; copying must be explicit.")]
            } else {
                &[(".explicit", CompletionItemKind::ENUM_MEMBER, "Explicit copy only", "Disable implicit bitwise copying; copying must be explicit.")]
            }
        }
        "doc" => &[
            ("hidden", CompletionItemKind::PROPERTY, "Hide from generated docs", "Omit this declaration from `dark doc` output."),
            ("include", CompletionItemKind::PROPERTY, "Include external doc file", "Include documentation from an external Markdown file (`@doc(include = \"...\")`)."),
        ],
        "fact" => &[
            ("join = .or", CompletionItemKind::PROPERTY, "Disjunctive lattice join", "E-class fact holds if any node in the class establishes it."),
            ("join = .and", CompletionItemKind::PROPERTY, "Conjunctive lattice join", "E-class fact holds only if all nodes agree."),
            ("join = .agree", CompletionItemKind::PROPERTY, "Agreement lattice join", "E-class fact joins by agreement."),
            ("join = .intersect", CompletionItemKind::PROPERTY, "Intersection lattice join", "E-class fact joins by interval/set intersection."),
        ],
        "cost" => &[
            ("alloc", CompletionItemKind::PROPERTY, "Allocation cost tier", "Allocation count/cost in the lexicographic `(alloc, work, cycles)` cost model."),
            ("work", CompletionItemKind::PROPERTY, "Asymptotic work tier", "Asymptotic complexity: `.const`, `.logN`, `.linear`, `.nLogN`, or `.quad`."),
            ("cycles", CompletionItemKind::PROPERTY, "Estimated cycle count", "Fine-grained cycle estimate for tie-breaking."),
        ],
        "export" => &[
            (".c", CompletionItemKind::PROPERTY, "C calling convention", "Short for `cc = .c`."),
            (".naked", CompletionItemKind::PROPERTY, "Naked function", "Short for `cc = .naked`."),
            ("cc = .c", CompletionItemKind::PROPERTY, "C calling convention", "Export with the platform C ABI calling convention."),
            ("cc = .dark", CompletionItemKind::PROPERTY, "Dark calling convention", "Export with Dark's default calling convention."),
            ("cc = .naked", CompletionItemKind::PROPERTY, "Naked function (no prologue/epilogue)", "Emit no prologue or epilogue (for assembly entry points)."),
        ],
        "import" => &[
            ("naming = .snake", CompletionItemKind::PROPERTY, "snake_case symbols", "A function with no `name` imports its name in snake_case: `fdRead` is `fd_read`."),
            (".c", CompletionItemKind::PROPERTY, "C calling convention", "Short for `cc = .c`."),
            ("cc = .c", CompletionItemKind::PROPERTY, "C calling convention", "Call using the platform C ABI calling convention."),
            ("cc = .dark", CompletionItemKind::PROPERTY, "Dark calling convention", "Call using Dark's default calling convention."),
        ],
        "operator" => &[
            ("precedence", CompletionItemKind::PROPERTY, "Operator precedence level", "Numeric precedence (higher binds tighter)."),
            ("assoc", CompletionItemKind::PROPERTY, "Operator associativity", "Associativity: `.left`, `.right`, or `.none`."),
        ],
        _ => return None,
    };
    Some(
        entries
            .iter()
            .map(|&(label, kind, detail, doc)| builtin_item(label, kind, detail, doc))
            .collect(),
    )
}

/// Flavour completions after `fn.`, `struct.`, `enum.`, `use.`.
fn keyword_flavour_items(recv: &str) -> Option<Vec<CompletionItem>> {
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = recv.as_bytes();
    let mut start = bytes.len();
    while start > 0 && is_id(bytes[start - 1]) {
        start -= 1;
    }
    // Must not be part of a dotted chain like `foo.fn.`
    if start > 0 && bytes[start - 1] == b'.' {
        return None;
    }
    let kw = &recv[start..];
    let entries: &[(&str, &str, &str)] = match kw {
        "fn" => &[
            ("gpu", "GPU-only function (`fn.gpu(...)`)", "Declares a GPU-only function callable inside `fn.gpu` or `gpu.launch` that may call `gpu.*` device intrinsics."),
            ("op", "Operator function (`+ :: fn.op(...)`)", "Declares an infix or prefix operator overload."),
            ("trait", "Compile-time trait function (`Name :: fn.trait(...)`)", "Declares a procedural trait registering requirements via `Requires($T)`."),
            ("ident", "Identifier resolver (`fn.ident`)", "Declares a compile-time custom identifier resolver."),
            ("suffix", "Literal suffix function (`fn.suffix`)", "Declares a custom numeric/string literal suffix."),
            ("prefix", "Literal prefix function (`fn.prefix`)", "Declares a custom literal prefix."),
        ],
        "struct" => &[
            ("comptime", "Compile-time-only struct (`struct.comptime`)", "Declares a struct that exists only at compile time (erased at runtime)."),
            ("opaque", "Opaque handle struct (`struct.opaque`)", "Declares an opaque struct whose fields are not exposed."),
        ],
        "enum" => &[
            ("comptime", "Compile-time-only enum (`enum.comptime`)", "Declares an enum that exists only at compile time."),
        ],
        "use" => &[
            ("export", "Re-export imported items (`use.export ...`)", "Imports and re-exports items as part of this module's public API."),
            ("syntax", "Import custom syntax forms (`use.syntax ...`)", "Imports custom syntax forms into this file's parser."),
        ],
        _ => return None,
    };
    Some(
        entries
            .iter()
            .map(|&(label, detail, doc)| builtin_item(label, CompletionItemKind::KEYWORD, detail, doc))
            .collect(),
    )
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
    let detail = match session.entities.get(e).kind {
        EntityKind::Function(_) => a.entity_prototype(e).map(|(_, s)| s),
        EntityKind::Constant
            if matches!(
                session.entities.header(e),
                Some(Header::Constant(dark_lang_frontend::comptime::value::CtValue::Type(_)))
            ) =>
        {
            Some("type".to_owned())
        }
        _ => None,
    };
    CompletionItem {
        label: name.to_owned(),
        kind: Some(kind),
        detail,
        data: Some(a.entity_data(e)),
        ..Default::default()
    }
}

/// Drops compiler-internal attributes (`@compiler(...)`) from a displayed attribute list.
fn strip_noise_attrs(attrs: &str) -> String {
    let mut chunks: Vec<String> = Vec::new();
    let mut depth = 0i32;
    for c in attrs.chars() {
        match c {
            '@' if depth == 0 => chunks.push(String::from("@")),
            _ => {
                if let Some(last) = chunks.last_mut() {
                    last.push(c);
                }
                match c {
                    '(' | '[' | '{' => depth += 1,
                    ')' | ']' | '}' => depth -= 1,
                    _ => {}
                }
            }
        }
    }
    chunks
        .into_iter()
        .map(|c| c.trim().to_owned())
        .filter(|c| !c.starts_with("@compiler"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Collapses a possibly multi-line source snippet into one line, dropping `//` comment lines.
fn collapse_ws(s: &str) -> String {
    let joined = s
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("//"))
        .collect::<Vec<_>>()
        .join(" ");
    joined
        .replace("( ", "(")
        .replace(" )", ")")
        .replace(",)", ")")
        .replace(", )", ")")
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
        EntityKind::Function(dark_lang_frontend::units::entity::Flavour::Ident) if !decl => {
            let returns_type = matches!(
                session.entities.header(e),
                Some(Header::Function(h)) if h.result == Some(session.types.type_type())
            );
            if returns_type {
                (TT_TYPE, MOD_DEFAULT_LIBRARY)
            } else {
                (TT_FUNCTION, d)
            }
        }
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
    let pos_digits = |s: &str| {
        !s.is_empty() && s.as_bytes()[0] != b'0' && s.bytes().all(|b| b.is_ascii_digit())
    };
    if matches!(w, "bool" | "str" | "char" | "usize" | "isize" | "type" | "bf16" | "never") {
        return true;
    }
    match w.as_bytes().first() {
        Some(b'i') | Some(b'u') if pos_digits(&w[1..]) => return true,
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

/// The string-text byte ranges of an interpolated string literal `text[start..end]`: everything except the
/// `{...}` placeholder holes (`{{` is a literal brace). A string with no complete hole is one piece.
fn string_pieces(text: &str, start: usize, end: usize) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let end = end.min(b.len());
    let mut out = Vec::new();
    let (mut i, mut piece) = (start, start);
    while i < end {
        match b[i] {
            b'\\' => i += 2,
            b'{' if b.get(i + 1) == Some(&b'{') => i += 2,
            b'{' => {
                let (mut depth, mut j, mut close) = (0usize, i, None);
                while j < end {
                    match b[j] {
                        b'{' => depth += 1,
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                close = Some(j);
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                match close {
                    Some(j) => {
                        if i > piece {
                            out.push((piece, i));
                        }
                        piece = j + 1;
                        i = j + 1;
                    }
                    None => i += 1,
                }
            }
            _ => i += 1,
        }
    }
    if end > piece {
        out.push((piece, end));
    }
    out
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

/// Extracts an optional max column width from LSP `FormattingOptions.properties`.
fn max_width_from_formatting_options(options: &FormattingOptions) -> Option<usize> {
    for key in [
        "maxCols",
        "maxWidth",
        "max_cols",
        "max_width",
        "printWidth",
        "maxLineLength",
        "lineWidth",
    ] {
        if let Some(prop) = options.properties.get(key) {
            match prop {
                lsp_types::FormattingProperty::Number(n) if *n > 0 => {
                    return Some((*n as usize).max(20));
                }
                lsp_types::FormattingProperty::String(s) => {
                    if let Ok(n) = s.trim().parse::<usize>() {
                        return Some(n.max(20));
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Formats a `.dk` file using the shared `dark-lang-frontend` token-aware formatter.
pub fn format_dk(source: &str, options: &FormattingOptions) -> String {
    format_dk_with_config(source, options, None, None)
}

/// Formats a `.dk` file, resolving `max_width` from per-request LSP `FormattingOptions.properties`,
/// server configuration (`server_max_width`), or project `.darkfmt.toml` / `.editorconfig` near `file_path`.
pub fn format_dk_with_config(
    source: &str,
    options: &FormattingOptions,
    file_path: Option<&std::path::Path>,
    server_max_width: Option<usize>,
) -> String {
    let mut opts = file_path
        .map(dark_lang_frontend::fmt::FormatOptions::for_path)
        .unwrap_or_default();
    opts.indent = options.tab_size.max(1) as usize;
    opts.use_tabs = !options.insert_spaces;
    if let Some(w) = max_width_from_formatting_options(options).or(server_max_width) {
        opts.max_width = w.max(20);
    }
    dark_lang_frontend::fmt::format_source(source, &opts)
}

/// Computes LSP whole-document formatting edits for a `.dk` buffer.
pub fn format_dk_edits(source: &str, options: &FormattingOptions) -> Vec<TextEdit> {
    format_dk_edits_with_config(source, options, None, None)
}

/// Computes LSP whole-document formatting edits for a `.dk` buffer with optional file path and
/// server-configured `max_width`.
pub fn format_dk_edits_with_config(
    source: &str,
    options: &FormattingOptions,
    file_path: Option<&std::path::Path>,
    server_max_width: Option<usize>,
) -> Vec<TextEdit> {
    let formatted = format_dk_with_config(source, options, file_path, server_max_width);
    if formatted == source {
        return Vec::new();
    }
    let line_index = crate::document::LineIndex::new(source);
    let end = line_index.position(source, source.len());
    vec![TextEdit {
        range: Range::new(Position::new(0, 0), end),
        new_text: formatted,
    }]
}

/// Whether what follows `before` (the text up to the name being typed) is where a type is written: after `x:`, `->` or
/// `extend`, or among the arguments of a type written there (`Option(|)`, a variant's payload).
fn in_type_position(before: &str) -> bool {
    let text = before.trim_end();
    if text.ends_with("->") || text.ends_with(" extend") || text == "extend" || text.ends_with("\nextend") {
        return true;
    }
    // `x: |`, `enum: |` (not `x :: |`, and a `:` inside brackets of a value is not written in Dark)
    if let Some(head) = text.strip_suffix(':') {
        return !head.ends_with(':') && head.ends_with(|c: char| c.is_alphanumeric() || c == '_' || c == ')');
    }
    // `T(|`, `T(a, |`: as the bracket's callee is
    if let Some(head) = text.strip_suffix('(') {
        return callee_names_type(head);
    }
    let Some(head) = text.strip_suffix(',') else { return false };
    let mut depth = 0i32;
    for (i, c) in head.char_indices().rev().take(400) {
        match c {
            ')' | ']' => depth += 1,
            '(' | '[' if depth > 0 => depth -= 1,
            '(' => return callee_names_type(&head[..i]),
            '{' | '}' | '\n' => break,
            _ => {}
        }
    }
    false
}

/// Whether the arguments of the call or application of `head`'s last name are types: it is written where a type is, or
/// it is a variant of an enum's body.
fn callee_names_type(head: &str) -> bool {
    let name_start = head.trim_end_matches(|c: char| c.is_alphanumeric() || c == '_').len();
    if name_start == head.len() {
        return false;
    }
    let before = &head[..name_start];
    let line = before.rsplit('\n').next().unwrap_or("");
    line.contains(":: enum") && line.trim_end().ends_with(['{', ',']) || in_type_position(before)
}
