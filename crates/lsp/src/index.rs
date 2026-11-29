//! Per-document semantic index mapping byte offsets to IR/CST entities for `O(log N)` LSP queries.

use dark_lang_dil::parser::cst::CstOps;
use dark_lang_adt::{arena::ArenaKey, map::FastMap};
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::span::Span;
use dark_lang_dil::{
    lexer::{lex::TokenizedBuffer, tokens::IrTokenKind},
    parser::{
        cst::{Cst, CstChild, NodeId, node::NodeKind},
        ir::{
            attr::AttrValue,
            context::Context,
            flags::OpFlags,
            ids::{BlockId, OpId, RegionId, TypeId, ValueId},
            loc::{TokenSpan, TokenSpanIndex},
            mlir::{MlirAttr, ir_attr},
            module::Module,
            value::ValueDef,
        },
    },
};
use smallvec::SmallVec;

use crate::analysis::{format_op_header, format_type};

/// Converts a single valid token to its byte [`Span`] in the source buffer.
pub fn token_byte_span(buf: &TokenizedBuffer, tok: TokenIndex) -> Option<Span> {
    if !tok.is_valid() {
        return None;
    }
    let info = buf.try_get_token_info(tok)?;
    if matches!(info.kind, IrTokenKind::FileStart | IrTokenKind::FileEnd) {
        return None;
    }
    let start = info.offset as usize;
    let src_len = buf.source.source().len();
    if start > src_len {
        return None;
    }
    let len = if info.kind == IrTokenKind::FormatText {
        // Format text payload is unescaped, so compute raw length up to next token.
        let next = TokenIndex::new(tok.value() + 1);
        buf.try_get_token_info(next)
            .map(|n| (n.offset as usize).saturating_sub(start))
            .unwrap_or(0)
    } else {
        buf.get_token_text(tok).len()
    };
    let end = (start + len).min(src_len);
    Some(Span::new(start, end))
}

/// Converts a [`TokenSpan`] to its byte [`Span`] in the source buffer.
pub fn token_span_bytes(buf: &TokenizedBuffer, ts: TokenSpan) -> Option<Span> {
    if !ts.is_valid() {
        return None;
    }
    let start = token_byte_span(buf, ts.start_index())?;
    let end = token_byte_span(buf, ts.end_index()).unwrap_or(start);
    Some(Span::new(start.start(), end.end().max(start.end())))
}

/// Resolves a `Module` [`TokenSpanIndex`] to a byte [`Span`].
pub fn module_span_bytes(buf: &TokenizedBuffer, module: &Module, idx: TokenSpanIndex) -> Option<Span> {
    if !idx.is_valid() {
        return None;
    }
    let ts = *module.spans.try_get(&idx)?;
    token_span_bytes(buf, ts)
}

#[inline]
fn span_len(s: Span) -> usize {
    s.end().saturating_sub(s.start())
}

fn cached_type_text(
    ctx: &Context,
    module: &Module,
    ty: TypeId,
    cache: &mut FastMap<TypeId, String>,
) -> String {
    if let Some(existing) = cache.get(&ty) {
        return existing.clone();
    }
    let text = format_type(ctx, module, ty);
    cache.insert(ty, text.clone());
    text
}

/// Computes the byte [`Span`] of a CST node from its token range.
pub fn node_byte_span(buf: &TokenizedBuffer, cst: &Cst, node: NodeId) -> Option<Span> {
    let ts = cst.node(node).token;
    if let Some(span) = token_span_bytes(buf, ts) {
        return Some(span);
    }
    // Fallback: compute from first and last descendant tokens.
    let mut first: Option<Span> = None;
    let mut last: Option<Span> = None;
    for child in cst.children_of(node) {
        let s = match child {
            CstChild::Token(t) => token_byte_span(buf, t),
            CstChild::Node(n) => node_byte_span(buf, cst, n),
        };
        if let Some(s) = s {
            if first.is_none() {
                first = Some(s);
            }
            last = Some(s);
        }
    }
    match (first, last) {
        (Some(a), Some(b)) => Some(Span::new(a.start(), b.end().max(a.end()))),
        _ => None,
    }
}

/// Expands a symbol token (`@` or identifier) to cover `@name`.
fn symbol_token_span(buf: &TokenizedBuffer, tok: TokenIndex) -> Option<Span> {
    if !tok.is_valid() {
        return None;
    }
    let kind = buf.try_get_kind(tok)?;
    if kind == IrTokenKind::At {
        let next = TokenIndex::new(tok.value() + 1);
        let a = token_byte_span(buf, tok)?;
        let b = token_byte_span(buf, next).unwrap_or(a);
        return Some(Span::new(a.start(), b.end().max(a.end())));
    }
    let span = token_byte_span(buf, tok)?;
    if tok.value() > 0 {
        let prev = TokenIndex::new(tok.value() - 1);
        if buf.try_get_kind(prev) == Some(IrTokenKind::At) {
            if let Some(at_span) = token_byte_span(buf, prev) {
                if at_span.end() == span.start() {
                    return Some(Span::new(at_span.start(), span.end()));
                }
            }
        }
    }
    Some(span)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AliasKind {
    Attr,
    Type,
}

impl AliasKind {
    pub fn sigil(self) -> char {
        match self {
            AliasKind::Attr => '#',
            AliasKind::Type => '!',
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKindTag {
    Module,
    Function,
    TypeDef,
    Global,
    Other,
}

#[derive(Debug, Clone)]
pub struct ValueEntry {
    pub id: ValueId,
    pub name: String,
    pub ty: TypeId,
    pub ty_text: String,
    pub def: ValueDef,
    pub def_span: Option<Span>,
    pub use_spans: SmallVec<[Span; 4]>,
    pub owning_op: OpId,
}

#[derive(Debug, Clone)]
pub struct BlockEntry {
    pub id: BlockId,
    pub label: String,
    pub header_span: Option<Span>,
    pub parent_region: RegionId,
    pub args: Vec<(String, String)>,
    pub use_spans: SmallVec<[Span; 4]>,
}

#[derive(Debug, Clone)]
pub struct SymbolEntry {
    pub op: OpId,
    pub table: OpId,
    pub name: String,
    pub qualified: String,
    pub kind: SymbolKindTag,
    pub def_span: Option<Span>,
    pub op_span: Option<Span>,
    pub use_spans: SmallVec<[Span; 4]>,
    pub signature: String,
}

#[derive(Debug, Clone)]
pub struct AliasEntry {
    pub kind: AliasKind,
    pub name: String,
    pub def_span: Span,
    pub full_span: Span,
    pub rhs_text: String,
    pub use_spans: SmallVec<[Span; 4]>,
}

#[derive(Debug, Clone)]
pub struct OpEntry {
    pub op: OpId,
    pub name: String,
    pub dialect: String,
    pub name_span: Span,
    pub full_span: Option<Span>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetKind {
    Value(ValueId),
    Block(BlockId),
    Symbol(OpId),
    Alias(AliasKind, String),
    Op(OpId),
}

#[derive(Debug, Clone)]
pub struct IndexedSpan {
    pub span: Span,
    pub target: TargetKind,
}

#[derive(Debug, Clone)]
pub struct SuccessorArgSpan {
    pub target_block: BlockId,
    pub arg_index: usize,
    pub value: ValueId,
    pub span: Span,
}

/// Fast semantic index built once per document analysis snapshot.
#[derive(Default)]
pub struct DocumentIndex {
    pub values: FastMap<ValueId, ValueEntry>,
    pub blocks: FastMap<BlockId, BlockEntry>,
    pub symbols: FastMap<OpId, SymbolEntry>,
    pub aliases: FastMap<(AliasKind, String), AliasEntry>,
    pub ops: Vec<OpEntry>,
    pub successor_arg_spans: Vec<SuccessorArgSpan>,
    /// Sorted by `(span.start(), span.len())` so cursor lookup picks the innermost span.
    pub targets: Vec<IndexedSpan>,
}

impl DocumentIndex {
    pub fn build(buf: &TokenizedBuffer, cst: &Cst, ctx: &Context, module: &Module) -> Self {
        let mut idx = Self::default();
        let mut ty_cache: FastMap<TypeId, String> = FastMap::default();
        idx.index_values_and_ops(buf, ctx, module, &mut ty_cache);
        idx.index_blocks(buf, ctx, module, &mut ty_cache);
        idx.index_cst_spans(buf, cst, module);
        idx.index_symbols(buf, ctx, module);
        idx.index_aliases(buf, cst);
        idx.targets.sort_by(|a, b| {
            a.span
                .start()
                .cmp(&b.span.start())
                .then_with(|| span_len(a.span).cmp(&span_len(b.span)))
        });
        idx
    }

    /// Finds the tightest semantic entity covering byte `offset`.
    pub fn target_at(&self, offset: usize) -> Option<&IndexedSpan> {
        // Because spans can nest (e.g., an op span around an operand), scan all spans starting
        // at or before `offset` and pick the narrowest containing one.
        let upper = self.targets.partition_point(|s| s.span.start() <= offset);
        let mut best: Option<&IndexedSpan> = None;
        for entry in self.targets[..upper].iter().rev() {
            let contains = if entry.span.is_empty() {
                entry.span.start() == offset
            } else {
                offset >= entry.span.start() && offset <= entry.span.end()
            };
            if contains {
                match best {
                    None => best = Some(entry),
                    Some(prev) => {
                        if span_len(entry.span) < span_len(prev.span)
                            || (span_len(entry.span) == span_len(prev.span)
                                && target_priority(&entry.target) > target_priority(&prev.target))
                        {
                            best = Some(entry);
                        }
                    }
                }
            }
            // Early break once spans are very far behind (heuristic; ops are bounded).
            if best.is_some() && offset.saturating_sub(entry.span.start()) > 4096 {
                break;
            }
        }
        best
    }

    fn index_values_and_ops(
        &mut self,
        buf: &TokenizedBuffer,
        ctx: &Context,
        module: &Module,
        ty_cache: &mut FastMap<TypeId, String>,
    ) {
        // 1. Index all SSA value definitions.
        for (vid, val) in module.values.iter() {
            let name = if val.name.is_valid() {
                module.get_ident(val.name).to_owned()
            } else {
                format!("v{}", vid.index())
            };
            let ty_text = cached_type_text(ctx, module, val.ty, ty_cache);
            let def_span = module_span_bytes(buf, module, val.name_span).and_then(|s| {
                let raw = buf.source.source().get(s.start()..s.end())?;
                if !raw.starts_with('%') {
                    return None;
                }
                let end = raw
                    .find(|c: char| matches!(c, ':' | ' ' | '\t' | ',' | ')' | '{'))
                    .map(|rel| s.start() + rel)
                    .unwrap_or(s.end());
                (end > s.start()).then(|| Span::new(s.start(), end))
            });
            let owning_op = match val.def {
                ValueDef::OpResult { op } => op,
                ValueDef::BlockArg { block, .. } => module
                    .blocks
                    .get(block)
                    .and_then(|b| module.regions.get(b.parent))
                    .map(|r| r.parent)
                    .unwrap_or(OpId::INVALID),
                ValueDef::FuncParam { .. } | ValueDef::Undefined => OpId::INVALID,
            };
            if let Some(span) = def_span {
                self.targets.push(IndexedSpan {
                    span,
                    target: TargetKind::Value(vid),
                });
            }
            self.values.insert(
                vid,
                ValueEntry {
                    id: vid,
                    name,
                    ty: val.ty,
                    ty_text,
                    def: val.def,
                    def_span,
                    use_spans: SmallVec::new(),
                    owning_op,
                },
            );
        }

        // 2. Index ops, operand uses, and successor branch-arg uses.
        for (op_id, op) in module.ops.iter() {
            if op_id == module.root {
                continue;
            }
            let op_name = module.get_string(op.name).to_owned();
            let dialect = op_name
                .split_once('.')
                .map(|(d, _)| d.to_owned())
                .unwrap_or_else(|| "builtin".to_owned());

            if let Some(name_span) = module_span_bytes(buf, module, op.name_span) {
                self.ops.push(OpEntry {
                    op: op_id,
                    name: op_name,
                    dialect,
                    name_span,
                    full_span: None,
                });
                self.targets.push(IndexedSpan {
                    span: name_span,
                    target: TargetKind::Op(op_id),
                });
            }

            // Record result spans too when distinct from value.name_span.
            for &(vid, rspan) in &op.results {
                if let Some(span) = module_span_bytes(buf, module, rspan) {
                    if let Some(entry) = self.values.get_mut(&vid) {
                        if entry.def_span.is_none() {
                            entry.def_span = Some(span);
                            self.targets.push(IndexedSpan {
                                span,
                                target: TargetKind::Value(vid),
                            });
                        }
                    }
                }
            }

            for u in &op.operands {
                if let Some(span) = module_span_bytes(buf, module, u.span) {
                    if let Some(entry) = self.values.get_mut(&u.value) {
                        entry.use_spans.push(span);
                    }
                    self.targets.push(IndexedSpan {
                        span,
                        target: TargetKind::Value(u.value),
                    });
                }
            }

            for succ in &op.successors {
                for u in &succ.args {
                    if let Some(span) = module_span_bytes(buf, module, u.span) {
                        if let Some(entry) = self.values.get_mut(&u.value) {
                            entry.use_spans.push(span);
                        }
                        self.targets.push(IndexedSpan {
                            span,
                            target: TargetKind::Value(u.value),
                        });
                    }
                }
            }
        }
    }

    fn index_blocks(
        &mut self,
        buf: &TokenizedBuffer,
        ctx: &Context,
        module: &Module,
        ty_cache: &mut FastMap<TypeId, String>,
    ) {
        for (bid, blk) in module.blocks.iter() {
            let label = if blk.label.is_valid() {
                module.get_ident(blk.label).to_owned()
            } else {
                continue;
            };
            if label == "<module>" {
                continue;
            }
            let header_span = module_span_bytes(buf, module, blk.label_span);
            if let Some(span) = header_span {
                self.targets.push(IndexedSpan {
                    span,
                    target: TargetKind::Block(bid),
                });
            }
            let args = blk
                .args
                .iter()
                .map(|&v| {
                    let val = module.value(v);
                    let n = if val.name.is_valid() {
                        format!("%{}", module.get_ident(val.name))
                    } else {
                        format!("%v{}", v.index())
                    };
                    (n, cached_type_text(ctx, module, val.ty, ty_cache))
                })
                .collect();
            self.blocks.insert(
                bid,
                BlockEntry {
                    id: bid,
                    label,
                    header_span,
                    parent_region: blk.parent,
                    args,
                    use_spans: SmallVec::new(),
                },
            );
        }

        // Index successor references to blocks.
        for (_, op) in module.ops.iter() {
            for succ in &op.successors {
                if let Some(span) = module_span_bytes(buf, module, succ.span) {
                    if let Some(entry) = self.blocks.get_mut(&succ.block) {
                        entry.use_spans.push(span);
                    }
                    self.targets.push(IndexedSpan {
                        span,
                        target: TargetKind::Block(succ.block),
                    });
                }
            }
        }
    }

    fn index_symbols(&mut self, buf: &TokenizedBuffer, ctx: &Context, module: &Module) {
        for (table, ident, op_id, def_tok) in module.symbols.all_defs() {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            let name = module.get_ident(ident).to_owned();
            let op_name = module.get_string(op.name);
            let kind = classify_symbol(op_name, op.flags);
            let def_span = symbol_token_span(buf, def_tok)
                .or_else(|| module_span_bytes(buf, module, op.name_span));
            let op_span = module_span_bytes(buf, module, op.name_span);
            let qualified = qualified_symbol_name(module, table, &name);
            let signature = build_symbol_signature(ctx, module, op_id, &name, kind);

            if let Some(span) = def_span {
                self.targets.push(IndexedSpan {
                    span,
                    target: TargetKind::Symbol(op_id),
                });
            }
            self.symbols.insert(
                op_id,
                SymbolEntry {
                    op: op_id,
                    table,
                    name,
                    qualified,
                    kind,
                    def_span,
                    op_span,
                    use_spans: SmallVec::new(),
                    signature,
                },
            );
        }

        // Record every resolved `@sym` / `@a::@b` reference.
        for (sym_use, target_op) in module.symbols.resolved() {
            let Some(target) = *target_op else {
                continue;
            };
            let end_tok = sym_use.ends.last().copied().unwrap_or(sym_use.at);
            let span = token_span_bytes(buf, TokenSpan::from_toks(sym_use.at, end_tok))
                .or_else(|| symbol_token_span(buf, sym_use.at));
            if let Some(span) = span {
                if let Some(entry) = self.symbols.get_mut(&target) {
                    entry.use_spans.push(span);
                }
                self.targets.push(IndexedSpan {
                    span,
                    target: TargetKind::Symbol(target),
                });
            }
        }
    }

    fn index_aliases(&mut self, buf: &TokenizedBuffer, cst: &Cst) {
        let src = buf.source.source();
        // 1. Collect `#alias = ...` and `!alias = ...` definitions from CST.
        for i in 0..cst.nodes.len() {
            let id = NodeId::new(i as i32);
            let kind = match cst.node(id).kind {
                NodeKind::AttrAlias => AliasKind::Attr,
                NodeKind::TypeAlias => AliasKind::Type,
                _ => continue,
            };
            let Some(full_span) = node_byte_span(buf, cst, id) else {
                continue;
            };
            // Children of AttrAlias/TypeAlias: `#`/`!`, Name, `=`, AliasValue/Type...
            let mut sigil_tok: Option<TokenIndex> = None;
            let mut name_span: Option<Span> = None;
            let mut name_text: Option<String> = None;
            let mut rhs_span: Option<Span> = None;

            for child in cst.children_of(id) {
                match child {
                    CstChild::Token(t) => {
                        let tk = buf.try_get_kind(t);
                        if matches!(tk, Some(IrTokenKind::Hash | IrTokenKind::Bang))
                            && sigil_tok.is_none()
                        {
                            sigil_tok = Some(t);
                        } else if tk == Some(IrTokenKind::Identifier) && name_text.is_none() {
                            name_text = Some(buf.get_token_text(t).into_owned());
                            name_span = token_byte_span(buf, t);
                        }
                    }
                    CstChild::Node(n) => {
                        let nk = cst.node(n).kind;
                        if nk == NodeKind::Name && name_text.is_none() {
                            if let Some(s) = node_byte_span(buf, cst, n) {
                                name_span = Some(s);
                                name_text = Some(src[s.start()..s.end()].trim().to_owned());
                            }
                        } else if rhs_span.is_none() && name_text.is_some() {
                            rhs_span = node_byte_span(buf, cst, n);
                        }
                    }
                }
            }

            let Some(name) = name_text else { continue };
            let def_span = match (sigil_tok.and_then(|t| token_byte_span(buf, t)), name_span) {
                (Some(s), Some(n)) => Span::new(s.start(), n.end()),
                (_, Some(n)) => n,
                _ => full_span,
            };
            let rhs_text = rhs_span
                .map(|s| src[s.start()..s.end()].trim().to_owned())
                .unwrap_or_else(|| src[full_span.start()..full_span.end()].trim().to_owned());

            self.targets.push(IndexedSpan {
                span: def_span,
                target: TargetKind::Alias(kind, name.clone()),
            });
            self.aliases.insert(
                (kind, name.clone()),
                AliasEntry {
                    kind,
                    name,
                    def_span,
                    full_span,
                    rhs_text,
                    use_spans: SmallVec::new(),
                },
            );
        }

        if self.aliases.is_empty() {
            return;
        }

        // 2. Scan token stream for `#alias` and `!alias` references (excluding the definition itself).
        let tokens = &buf.token_infos;
        for i in 0..tokens.len().saturating_sub(1) {
            let kind = match tokens[i].kind {
                IrTokenKind::Hash => AliasKind::Attr,
                IrTokenKind::Bang => AliasKind::Type,
                _ => continue,
            };
            if tokens[i + 1].kind != IrTokenKind::Identifier {
                continue;
            }
            let t0 = TokenIndex::new(i as i32);
            let t1 = TokenIndex::new((i + 1) as i32);
            let Some(s0) = token_byte_span(buf, t0) else {
                continue;
            };
            let Some(s1) = token_byte_span(buf, t1) else {
                continue;
            };
            if s0.end() != s1.start() {
                continue;
            }
            // Skip dialect attrs/types like `#affine.map` or `!llvm.ptr`.
            if tokens
                .get(i + 2)
                .is_some_and(|n| n.kind == IrTokenKind::Dot)
            {
                continue;
            }
            let name = buf.get_token_text(t1);
            let use_span = Span::new(s0.start(), s1.end());
            if let Some(entry) = self.aliases.get_mut(&(kind, name.into_owned())) {
                if entry.def_span != use_span {
                    entry.use_spans.push(use_span);
                    self.targets.push(IndexedSpan {
                        span: use_span,
                        target: TargetKind::Alias(kind, entry.name.clone()),
                    });
                }
            }
        }
    }

    /// Walks the lossless CST in source order with lexical SSA/block scopes to attach exact byte
    /// spans to values (`def_span`, `use_spans`), blocks (`header_span`, `use_spans`), ops
    /// (`full_span`), and successor branch arguments. This avoids any span-tracking overhead in
    /// the compiler's batch IR converter.
    fn index_cst_spans(&mut self, buf: &TokenizedBuffer, cst: &Cst, module: &Module) {
        let mut op_by_name_start: FastMap<usize, usize> = FastMap::default();
        for (i, entry) in self.ops.iter().enumerate() {
            op_by_name_start.insert(entry.name_span.start(), i);
        }

        let mut scopes = vec![ScopeFrame::default()];
        self.walk_cst_node(buf, cst, module, cst.root, &op_by_name_start, &mut scopes);
    }

    fn walk_cst_node(
        &mut self,
        buf: &TokenizedBuffer,
        cst: &Cst,
        module: &Module,
        node: NodeId,
        op_by_name_start: &FastMap<usize, usize>,
        scopes: &mut Vec<ScopeFrame>,
    ) {
        let kind = cst.node(node).kind;
        match kind {
            NodeKind::Op => {
                self.walk_op_node(buf, cst, module, node, op_by_name_start, scopes);
                return;
            }
            NodeKind::ValueUse => {
                if let Some(span) = node_byte_span(buf, cst, node) {
                    let raw = buf.source.source().get(span.start()..span.end()).unwrap_or("");
                    if let Some(name) = raw.strip_prefix('%') {
                        if let Some(vid) = lookup_scoped_value(scopes, name) {
                            if let Some(entry) = self.values.get_mut(&vid) {
                                entry.use_spans.push(span);
                            }
                            self.targets.push(IndexedSpan {
                                span,
                                target: TargetKind::Value(vid),
                            });
                        }
                    }
                }
                return;
            }
            NodeKind::BlockRef => {
                if let Some(span) = node_byte_span(buf, cst, node) {
                    let raw = buf.source.source().get(span.start()..span.end()).unwrap_or("");
                    if let Some(label) = raw.strip_prefix('^') {
                        if let Some(bid) = lookup_scoped_block(scopes, label) {
                            if let Some(entry) = self.blocks.get_mut(&bid) {
                                entry.use_spans.push(span);
                            }
                            self.targets.push(IndexedSpan {
                                span,
                                target: TargetKind::Block(bid),
                            });
                        }
                    }
                }
                return;
            }
            NodeKind::Successor => {
                self.walk_successor_node(buf, cst, module, node, op_by_name_start, scopes);
                return;
            }
            _ => {}
        }

        for child in cst.children_of(node) {
            if let CstChild::Node(n) = child {
                self.walk_cst_node(buf, cst, module, n, op_by_name_start, scopes);
            }
        }
    }

    fn walk_successor_node(
        &mut self,
        buf: &TokenizedBuffer,
        cst: &Cst,
        module: &Module,
        node: NodeId,
        op_by_name_start: &FastMap<usize, usize>,
        scopes: &mut Vec<ScopeFrame>,
    ) {
        let mut target_block: Option<BlockId> = None;
        let mut arg_idx = 0usize;

        for child in cst.children_of(node) {
            let CstChild::Node(n) = child else { continue };
            match cst.node(n).kind {
                NodeKind::BlockRef => {
                    if let Some(span) = node_byte_span(buf, cst, n) {
                        let raw = buf.source.source().get(span.start()..span.end()).unwrap_or("");
                        if let Some(label) = raw.strip_prefix('^') {
                            if let Some(bid) = lookup_scoped_block(scopes, label) {
                                target_block = Some(bid);
                                if let Some(entry) = self.blocks.get_mut(&bid) {
                                    entry.use_spans.push(span);
                                }
                                self.targets.push(IndexedSpan {
                                    span,
                                    target: TargetKind::Block(bid),
                                });
                            }
                        }
                    }
                }
                NodeKind::OperandList => {
                    for sub in cst.children_of(n) {
                        let CstChild::Node(u) = sub else { continue };
                        if cst.node(u).kind == NodeKind::ValueUse {
                            if let Some(span) = node_byte_span(buf, cst, u) {
                                let raw =
                                    buf.source.source().get(span.start()..span.end()).unwrap_or("");
                                if let Some(name) = raw.strip_prefix('%') {
                                    if let Some(vid) = lookup_scoped_value(scopes, name) {
                                        if let Some(entry) = self.values.get_mut(&vid) {
                                            entry.use_spans.push(span);
                                        }
                                        self.targets.push(IndexedSpan {
                                            span,
                                            target: TargetKind::Value(vid),
                                        });
                                        if let Some(bid) = target_block {
                                            self.successor_arg_spans.push(SuccessorArgSpan {
                                                target_block: bid,
                                                arg_index: arg_idx,
                                                value: vid,
                                                span,
                                            });
                                        }
                                    }
                                }
                            }
                            arg_idx += 1;
                        } else {
                            self.walk_cst_node(buf, cst, module, u, op_by_name_start, scopes);
                        }
                    }
                }
                _ => self.walk_cst_node(buf, cst, module, n, op_by_name_start, scopes),
            }
        }
    }

    fn walk_op_node(
        &mut self,
        buf: &TokenizedBuffer,
        cst: &Cst,
        module: &Module,
        node: NodeId,
        op_by_name_start: &FastMap<usize, usize>,
        scopes: &mut Vec<ScopeFrame>,
    ) {
        let op_entry_idx = cst
            .op_info(node)
            .and_then(|info| token_span_bytes(buf, info.name))
            .and_then(|span| op_by_name_start.get(&span.start()).copied());

        let op_id = op_entry_idx.map(|i| self.ops[i].op);
        if let Some(idx) = op_entry_idx {
            self.ops[idx].full_span = node_byte_span(buf, cst, node);
        }

        let mut result_defs: SmallVec<[NodeId; 4]> = SmallVec::new();
        let mut param_list: Option<NodeId> = None;
        let mut region_nodes: SmallVec<[NodeId; 2]> = SmallVec::new();
        let mut other_children: SmallVec<[NodeId; 8]> = SmallVec::new();

        for child in cst.children_of(node) {
            let CstChild::Node(n) = child else { continue };
            match cst.node(n).kind {
                NodeKind::ResultBindList => {
                    for sub in cst.children_of(n) {
                        if let CstChild::Node(d) = sub {
                            if cst.node(d).kind == NodeKind::ValueDef {
                                result_defs.push(d);
                            }
                        }
                    }
                }
                NodeKind::ParamList => {
                    param_list = Some(n);
                }
                NodeKind::Region => {
                    region_nodes.push(n);
                }
                NodeKind::RegionList => {
                    for sub in cst.children_of(n) {
                        if let CstChild::Node(r) = sub {
                            if cst.node(r).kind == NodeKind::Region {
                                region_nodes.push(r);
                            }
                        }
                    }
                }
                _ => other_children.push(n),
            }
        }

        for child in other_children {
            self.walk_cst_node(buf, cst, module, child, op_by_name_start, scopes);
        }

        if let Some(op_id) = op_id {
            let op = module.op(op_id);
            for (def_node, &(vid, _)) in result_defs.iter().zip(op.results.iter()) {
                if let Some(span) = value_def_name_span(buf, cst, *def_node) {
                    self.record_value_def(vid, span, scopes);
                }
            }

            let isolated = op.flags.contains(OpFlags::ISOLATED_FROM_ABOVE);
            let region_ids: SmallVec<[RegionId; 2]> = op.regions.iter().copied().collect();

            for (r_idx, (&r_node, &r_id)) in
                region_nodes.iter().zip(region_ids.iter()).enumerate()
            {
                let mut frame = ScopeFrame {
                    isolated,
                    ..Default::default()
                };

                let reg = module.region(r_id);
                for &bid in &reg.blocks {
                    if let Some(blk_entry) = self.blocks.get(&bid) {
                        frame.blocks.insert(blk_entry.label.clone(), bid);
                    }
                }

                if r_idx == 0 {
                    if let (Some(plist), Some(&entry_bid)) = (param_list, reg.blocks.first()) {
                        let entry_args: SmallVec<[ValueId; 4]> =
                            module.block(entry_bid).args.iter().copied().collect();
                        let mut param_nodes: SmallVec<[NodeId; 4]> = SmallVec::new();
                        for sub in cst.children_of(plist) {
                            if let CstChild::Node(p) = sub {
                                if cst.node(p).kind == NodeKind::ParamItem {
                                    param_nodes.push(p);
                                }
                            }
                        }
                        for (p_node, &vid) in param_nodes.iter().zip(entry_args.iter()) {
                            if let Some(span) = param_item_name_span(buf, cst, *p_node) {
                                if let Some(entry) = self.values.get_mut(&vid) {
                                    if entry.def_span.is_none() {
                                        entry.def_span = Some(span);
                                        self.targets.push(IndexedSpan {
                                            span,
                                            target: TargetKind::Value(vid),
                                        });
                                    }
                                    frame.values.insert(entry.name.clone(), vid);
                                }
                            }
                        }
                    }
                }

                scopes.push(frame);
                self.walk_region_node(buf, cst, module, r_node, r_id, op_by_name_start, scopes);
                scopes.pop();
            }
        } else {
            for r_node in region_nodes {
                scopes.push(ScopeFrame::default());
                for child in cst.children_of(r_node) {
                    if let CstChild::Node(n) = child {
                        self.walk_cst_node(buf, cst, module, n, op_by_name_start, scopes);
                    }
                }
                scopes.pop();
            }
        }
    }

    fn walk_region_node(
        &mut self,
        buf: &TokenizedBuffer,
        cst: &Cst,
        module: &Module,
        region_node: NodeId,
        region_id: RegionId,
        op_by_name_start: &FastMap<usize, usize>,
        scopes: &mut Vec<ScopeFrame>,
    ) {
        let reg_blocks: SmallVec<[BlockId; 4]> =
            module.region(region_id).blocks.iter().copied().collect();
        let mut block_cursor = 0usize;

        for child in cst.children_of(region_node) {
            let CstChild::Node(n) = child else { continue };
            if cst.node(n).kind == NodeKind::Block {
                let mut block_label_node: Option<NodeId> = None;
                let mut block_arg_list: Option<NodeId> = None;
                for bchild in cst.children_of(n) {
                    if let CstChild::Node(bn) = bchild {
                        match cst.node(bn).kind {
                            NodeKind::BlockLabel => block_label_node = Some(bn),
                            NodeKind::BlockArgList => block_arg_list = Some(bn),
                            _ => {}
                        }
                    }
                }

                let bid = if let Some(lbl_node) = block_label_node {
                    if let Some(span) = node_byte_span(buf, cst, lbl_node) {
                        let raw = buf.source.source().get(span.start()..span.end()).unwrap_or("");
                        let lbl = raw.strip_prefix('^').unwrap_or(raw);
                        let found = lookup_scoped_block(scopes, lbl);
                        if let Some(b) = found {
                            if let Some(entry) = self.blocks.get_mut(&b) {
                                if entry.header_span.is_none() {
                                    entry.header_span = Some(span);
                                    self.targets.push(IndexedSpan {
                                        span,
                                        target: TargetKind::Block(b),
                                    });
                                }
                            }
                        }
                        found
                    } else {
                        None
                    }
                } else {
                    let b = reg_blocks.get(block_cursor).copied();
                    block_cursor += 1;
                    b
                };

                if let (Some(bid), Some(arg_list)) = (bid, block_arg_list) {
                    let arg_ids: SmallVec<[ValueId; 4]> =
                        module.block(bid).args.iter().copied().collect();
                    let mut arg_nodes: SmallVec<[NodeId; 4]> = SmallVec::new();
                    for sub in cst.children_of(arg_list) {
                        if let CstChild::Node(a) = sub {
                            if cst.node(a).kind == NodeKind::BlockArg {
                                arg_nodes.push(a);
                            }
                        }
                    }
                    for (a_node, &vid) in arg_nodes.iter().zip(arg_ids.iter()) {
                        if let Some(span) = param_item_name_span(buf, cst, *a_node) {
                            self.record_value_def(vid, span, scopes);
                        }
                    }
                }

                for bchild in cst.children_of(n) {
                    if let CstChild::Node(bn) = bchild {
                        if !matches!(
                            cst.node(bn).kind,
                            NodeKind::BlockLabel | NodeKind::BlockArgList
                        ) {
                            self.walk_cst_node(buf, cst, module, bn, op_by_name_start, scopes);
                        }
                    }
                }
            } else {
                self.walk_cst_node(buf, cst, module, n, op_by_name_start, scopes);
            }
        }
    }

    fn record_value_def(&mut self, vid: ValueId, span: Span, scopes: &mut [ScopeFrame]) {
        if let Some(entry) = self.values.get_mut(&vid) {
            if entry.def_span.is_none() {
                entry.def_span = Some(span);
                self.targets.push(IndexedSpan {
                    span,
                    target: TargetKind::Value(vid),
                });
            }
            if let Some(frame) = scopes.last_mut() {
                frame.values.insert(entry.name.clone(), vid);
            }
        }
    }
}

#[derive(Default)]
struct ScopeFrame {
    isolated: bool,
    values: FastMap<String, ValueId>,
    blocks: FastMap<String, BlockId>,
}

fn lookup_scoped_value(scopes: &[ScopeFrame], name: &str) -> Option<ValueId> {
    for frame in scopes.iter().rev() {
        if let Some(&vid) = frame.values.get(name) {
            return Some(vid);
        }
        if !name.contains('#') {
            if let Some(&vid) = frame.values.get(&format!("{name}#0")) {
                return Some(vid);
            }
        }
        if frame.isolated {
            break;
        }
    }
    None
}

fn lookup_scoped_block(scopes: &[ScopeFrame], label: &str) -> Option<BlockId> {
    scopes.last()?.blocks.get(label).copied()
}

/// Extracts the `%name` span of a `ValueDef` node (stripping any `:N` result-group count).
fn value_def_name_span(buf: &TokenizedBuffer, cst: &Cst, node: NodeId) -> Option<Span> {
    let full = node_byte_span(buf, cst, node)?;
    let raw = buf.source.source().get(full.start()..full.end())?;
    if let Some(colon) = raw.find(':') {
        Some(Span::new(full.start(), full.start() + colon))
    } else {
        Some(full)
    }
}

/// Extracts the `%name` span from a `ParamItem` or `BlockArg` (`%a: i64`).
fn param_item_name_span(buf: &TokenizedBuffer, cst: &Cst, node: NodeId) -> Option<Span> {
    for child in cst.children_of(node) {
        if let CstChild::Node(n) = child {
            if cst.node(n).kind == NodeKind::ValueDef {
                return value_def_name_span(buf, cst, n);
            }
        }
    }
    let mut pct: Option<Span> = None;
    for child in cst.children_of(node) {
        if let CstChild::Token(t) = child {
            let tk = buf.try_get_kind(t);
            if tk == Some(IrTokenKind::Percentage) {
                pct = token_byte_span(buf, t);
            } else if let Some(p) = pct {
                if let Some(id_span) = token_byte_span(buf, t) {
                    return Some(Span::new(p.start(), id_span.end()));
                }
            }
        }
    }
    None
}

fn target_priority(target: &TargetKind) -> u8 {
    match target {
        TargetKind::Value(_) => 5,
        TargetKind::Block(_) => 4,
        TargetKind::Symbol(_) => 4,
        TargetKind::Alias(_, _) => 4,
        TargetKind::Op(_) => 2,
    }
}

fn classify_symbol(op_name: &str, flags: OpFlags) -> SymbolKindTag {
    if op_name == "type.def" {
        SymbolKindTag::TypeDef
    } else if op_name.ends_with(".func") || op_name == "func" {
        SymbolKindTag::Function
    } else if op_name.contains("global") {
        SymbolKindTag::Global
    } else if flags.contains(OpFlags::SYMBOL_TABLE) {
        SymbolKindTag::Module
    } else {
        SymbolKindTag::Other
    }
}

fn qualified_symbol_name(module: &Module, table: OpId, name: &str) -> String {
    let mut parts = vec![name.to_owned()];
    let mut cur = table;
    for _ in 0..32 {
        if !cur.is_valid() || cur == module.root {
            break;
        }
        let Some(op) = module.ops.get(cur) else {
            break;
        };
        if op.sym_name.is_valid() {
            parts.push(module.get_ident(op.sym_name).to_owned());
        }
        cur = module
            .enclosing_table(op.parent)
            .unwrap_or(OpId::INVALID);
    }
    parts.reverse();
    parts.join("::")
}

fn build_symbol_signature(
    ctx: &Context,
    module: &Module,
    op_id: OpId,
    name: &str,
    kind: SymbolKindTag,
) -> String {
    match kind {
        SymbolKindTag::Function => {
            if let Some(MlirAttr::Ir(AttrValue::Type(ft, _))) =
                ir_attr(ctx, module, op_id, "function_type")
            {
                let sig = format_type(ctx, module, ft);
                let op_name = module.get_string(module.op(op_id).name);
                return format!("{op_name} @{name}{sig}");
            }
            format_op_header(ctx, module, op_id)
        }
        SymbolKindTag::TypeDef => {
            if let Some(MlirAttr::Ir(AttrValue::Type(body, _))) =
                ir_attr(ctx, module, op_id, "body")
            {
                return format!("type.def @{name} = {}", format_type(ctx, module, body));
            }
            format_op_header(ctx, module, op_id)
        }
        SymbolKindTag::Module => format!("module @{name}"),
        SymbolKindTag::Global | SymbolKindTag::Other => format_op_header(ctx, module, op_id),
    }
}
