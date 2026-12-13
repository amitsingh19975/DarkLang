//! CST -> IR conversion.
//!
//! Walks the lossless tree and builds a [`Module`]: interned types and attributes in the
//! [`Context`], ops, regions, blocks and values in the module. Aliases (`#a`, `!t`) are expanded
//! here and never stored; the module holds only what they stand for.
//!
//! Conversion never panics on a tree the parser produced, errors included: a node that cannot be
//! converted is reported (once) and replaced by a poison type or skipped, so one mistake does not
//! hide the rest.
//!
//! Split by concern: `alias` (lazy alias expansion), `types`, `attrs` (including `dense`
//! packing), `ops` (ops, regions, blocks, values) and `loc`.

use ahash::AHashMap as HashMap;
use std::{borrow::Cow, sync::Arc};

use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex},
};
use dark_lang_diagnostics::{
    code_registry::DiagnosticCodeRegistry,
    consumer::Consumer,
    emitter::Emitter,
    errors::{IntoDiag, diganostic_error::Unsupported},
};
use dark_lang_features::triple::TargetTriple;

use crate::{
    lexer::{lex::TokenizedBuffer, Tok},
    parser::{
        cst::{Cst, CstChild, NodeId, node::NodeKind},
        ir::{
            context::Context,
            dialect::reg::DialectRegistry,
            ids::{AttrId, BlockId, TypeId},
            module::Module,
        },
    },
};

mod alias;
pub(crate) mod attrs;
mod captures;
pub mod dialect;
pub mod generics;
mod loc;
mod ops;
pub mod parallel;
pub use crate::parser::cst::parallel::ParallelConfig;
mod symbols;
mod typedef;
mod types;

/// Where a diagnostic points: a run of tokens on one line, marked from the start of `first` to
/// the end of `last`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Where {
    pub first: TokenIndex,
    pub last: TokenIndex,
}

impl From<TokenIndex> for Where {
    fn from(t: TokenIndex) -> Self {
        Where { first: t, last: t }
    }
}

/// What a label on another token says about it: the thing the mistake is measured against
/// (`Expected`), the thing that does not match (`Found`), or an aside (`Note`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    Note,
    Expected,
    Found,
}

pub struct ConvertOutput {
    pub module: Module,
    pub has_error: bool,
}

/// Converts a parsed file. `registry` is the dialect set the source declared (from
/// `CstOutput::registry`).
pub fn convert(
    ctx: &Context,
    buf: Arc<TokenizedBuffer>,
    cst: &Cst,
    registry: Arc<DialectRegistry>,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
) -> ConvertOutput {
    convert_with(
        ctx,
        buf,
        cst,
        registry,
        consumer,
        codes,
        &ParallelConfig::default(),
    )
}

/// [`convert`] with control over when to convert on several threads. The module and the
/// diagnostics are the same either way.
pub fn convert_with(
    ctx: &Context,
    buf: Arc<TokenizedBuffer>,
    cst: &Cst,
    registry: Arc<DialectRegistry>,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    cfg: &ParallelConfig,
) -> ConvertOutput {
    if let Some(out) = parallel::convert_parallel(ctx, &buf, cst, &registry, &codes, cfg) {
        return out;
    }
    let diag_buf = buf.clone();
    let conv = TokenDiagnosticConverter::new(&diag_buf);
    let emitter = Emitter::with_registry(consumer, &conv, codes);
    let module = Module::new(buf.clone(), registry, TargetTriple::default());

    let mut c = Converter::new(ctx, buf, cst, &emitter, module);
    c.par = cfg.thread_count() >= 2 && c.buf.size() >= cfg.min_tokens;
    c.run();
    ConvertOutput {
        has_error: c.has_error,
        module: c.module,
    }
}

/// An IR section of a front end's file: an `#ir` snippet or an `fn.ir` body, parsed where it is with
/// [`crate::parser::cst::parse_region_cst`].
pub struct Section<'a> {
    /// The front end's buffer the section's tokens are in.
    pub buf: Arc<TokenizedBuffer>,
    /// The section's tree: a `Module` holding its `Region`.
    pub cst: &'a Cst,
    /// The buffer in the context's `SourceRegistry`: the converted ops' locations name its tokens.
    pub source: u32,
}

/// What the host of an IR section gives it by name.
pub struct Given<'a> {
    pub values: &'a [(dark_lang_common::value_store::IdentifierId, crate::parser::ir::ids::ValueId)],
    pub types: &'a [(&'a str, TypeId)],
    pub attrs: &'a [(&'a str, crate::parser::ir::ids::AttrId)],
}

/// Converts `section`'s region into `module` as a region of `parent`, which must be in it. The section names the values and
/// types the front end gives it: `values` by their names (`%a` is the identifier `a`), `types` by the bare names its types use
/// (`: T`, as a `where` clause names them). Returns the module, the region (none for a section with no region) and whether it
/// had errors (reported to `consumer`, at the front end's tokens).
pub fn convert_region_into(
    ctx: &Context,
    module: Module,
    parent: crate::parser::ir::ids::OpId,
    section: Section<'_>,
    given: Given<'_>,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
) -> (Module, Option<crate::parser::ir::ids::RegionId>, bool) {
    let diag_buf = section.buf.clone();
    let conv = TokenDiagnosticConverter::new(&diag_buf);
    let emitter = Emitter::with_registry(consumer, &conv, codes);
    let mut c = Converter::new(ctx, section.buf, section.cst, &emitter, module);
    c.foreign = Some(section.source);
    c.prepare();
    // what the front end gives the section: an outer scope of values, and names for types and attributes
    c.scopes.push(ops::Scope::with_values(given.values.iter().copied()));
    c.local_types.push(given.types.iter().map(|&(n, t)| (n.to_owned(), t)).collect());
    for &(name, attr) in given.attrs {
        c.give_attr_alias(name, attr);
    }
    c.cur_block = c.module.op(parent).parent;
    let region_node = c
        .child_nodes(section.cst.root)
        .into_iter()
        .find(|&n| c.kind(n) == NodeKind::Region);
    let was_isolated = c
        .module
        .op(parent)
        .flags
        .contains(crate::parser::ir::flags::OpFlags::ISOLATED_FROM_ABOVE);
    if was_isolated {
        c.module
            .op_mut(parent)
            .flags
            .remove(crate::parser::ir::flags::OpFlags::ISOLATED_FROM_ABOVE);
    }
    let region = region_node.map(|node| {
        let r = c.region(node, parent);
        c.module.op_mut(parent).regions.push(r);
        r
    });
    if was_isolated {
        c.module
            .op_mut(parent)
            .flags
            .insert(crate::parser::ir::flags::OpFlags::ISOLATED_FROM_ABOVE);
    }
    c.local_types.pop();
    c.scopes.pop();
    c.scope_region = region;
    c.resolve_symbols();
    c.finish_dialects();
    (c.module, region, c.has_error)
}

/// The body of a region left unconverted (see `Converter::shell_regions`).
pub(crate) struct Deferred {
    /// The op and region the body belongs to.
    pub op: crate::parser::ir::ids::OpId,
    pub region: crate::parser::ir::ids::RegionId,
    /// Whether names outside the region are out of reach inside it.
    pub isolated: bool,
    /// Each block with the ops written in it.
    pub blocks: Vec<(BlockId, Vec<NodeId>)>,
}

pub(crate) struct Converter<'a> {
    ctx: &'a Context,
    buf: Arc<TokenizedBuffer>,
    cst: &'a Cst,
    emitter: &'a Emitter<'a, TokenIndex>,
    module: Module,
    has_error: bool,

    type_aliases: HashMap<String, alias::Entry<TypeId>>,
    attr_aliases: HashMap<String, alias::Entry<AttrId>>,
    capture_tables: HashMap<String, captures::TableDef>,

    /// SSA scopes, one per region being converted.
    scopes: Vec<ops::Scope>,
    /// Blocks by label, one map per region being converted.
    regions: Vec<HashMap<String, BlockId>>,

    /// Ops that define a symbol, and references to symbols: resolved once everything is
    /// converted (`symbols.rs`).
    symbol_defs: Vec<crate::parser::ir::symbols::SymbolDef>,
    symbol_uses: Vec<crate::parser::ir::symbols::SymbolUse>,
    /// While an alias is converted, the symbols its value mentions; each use of the alias
    /// replays them where it is used.
    alias_syms: Vec<
        Vec<(
            smallvec::SmallVec<[dark_lang_common::value_store::IdentifierId; 2]>,
            smallvec::SmallVec<[TokenIndex; 2]>,
        )>,
    >,
    /// The block of the op being converted: where its symbol references are made from.
    cur_block: BlockId,

    /// Generic parameters in scope (`func.func @f`), innermost last.
    /// Dialects with at least one converted op, for their `finish` hook.
    used_dialects: Vec<crate::parser::ir::dialect::reg::DialectId>,

    /// Names bound by a function's `where` clause, innermost scope last.
    local_types: Vec<HashMap<String, TypeId>>,
    /// Where the result types of the function being converted were written, innermost last.
    result_sites: Vec<Where>,

    /// Diagnostics reported so far; past `MAX_REPORTED` the rest are not built (the consumer
    /// shows no more, and building them is the expensive part).
    reported: u32,

    /// How deep location aliases are being followed.
    loc_alias_depth: u32,

    /// Converting a section of a front end's buffer into a module of its own (`convert_region_into`): the section's source in the
    /// `SourceRegistry`, which its ops' locations name.
    foreign: Option<u32>,

    /// `type.def` symbols by the path of the module around them and their name.
    type_defs: HashMap<Vec<String>, typedef::TypeDef>,
    type_def_keys: HashMap<NodeId, Vec<String>>,
    /// Ops created ahead of conversion (a `type.def` that is used before it is written).
    predeclared: HashMap<NodeId, crate::parser::ir::ids::OpId>,
    /// The ahead-of-time ops that conversion filled in (they keep their ids).
    adopted: Vec<crate::parser::ir::ids::OpId>,
    /// Regions whose ops are not converted when the region is (a big module's body, converted
    /// by the parallel path instead); where they were left is in `deferred`.
    shell_regions: std::collections::HashSet<NodeId>,
    deferred: Vec<Deferred>,
    /// Whether checks over many ops may use several threads (the diagnostics are the same).
    par: bool,
    /// Answers of `lookup_dialect` by parse context: the global registry is behind a lock that
    /// every token type would otherwise take.
    dialect_lookups:
        [std::cell::RefCell<HashMap<String, crate::parser::ir::dialect::reg::DialectId>>; 4],
    /// Interned identifiers, so the shared pool is asked once per distinct name, not per use.
    idents: std::cell::RefCell<HashMap<String, dark_lang_common::value_store::IdentifierId>>,
    /// When set (by `convert_region_into`), `FinishCx::ops()` only walks ops inside this region
    /// rather than rescanning the entire module arena (`O(N^2)`).
    pub(super) scope_region: Option<crate::parser::ir::ids::RegionId>,
}

impl<'a> Converter<'a> {
    fn new(
        ctx: &'a Context,
        buf: Arc<TokenizedBuffer>,
        cst: &'a Cst,
        emitter: &'a Emitter<'a, TokenIndex>,
        module: Module,
    ) -> Self {
        Converter {
            ctx,
            buf,
            cst,
            emitter,
            module,
            has_error: false,
            type_aliases: HashMap::new(),
            attr_aliases: HashMap::new(),
            capture_tables: HashMap::new(),
            scopes: Vec::new(),
            regions: Vec::new(),
            symbol_defs: Vec::new(),
            symbol_uses: Vec::new(),
            alias_syms: Vec::new(),
            cur_block: BlockId::INVALID,
            used_dialects: Vec::new(),
            scope_region: None,
            loc_alias_depth: 0,
            reported: 0,
            local_types: Vec::new(),
            result_sites: Vec::new(),
            type_defs: HashMap::new(),
            type_def_keys: HashMap::new(),
            predeclared: HashMap::new(),
            adopted: Vec::new(),
            par: false,
            foreign: None,
            shell_regions: Default::default(),
            deferred: Vec::new(),
            dialect_lookups: Default::default(),
            idents: Default::default(),
        }
    }
}

impl Converter<'_> {
    fn run(&mut self) {
        self.prepare();
        let items: Vec<NodeId> = self.child_nodes(self.cst.root).into_iter().collect();
        self.convert_items(&items);
        self.resolve_symbols();
        self.finish_dialects();
    }

    /// What every item may need that comes from the rest of the file: aliases, `type.def`s and
    /// the ops that own generic parameters, all of which may be used before they are written.
    fn prepare(&mut self) {
        self.collect_aliases();
        self.collect_capture_tables();
        let mut table = Vec::new();
        self.collect_type_defs(self.cst.root, &mut table);
    }

    /// Converts top-level `items` into the module block. Returns the names of the SSA values
    /// they defined at the top level.
    fn convert_items(
        &mut self,
        items: &[NodeId],
    ) -> Vec<dark_lang_common::value_store::IdentifierId> {
        let block = self.module.module_block();
        self.cur_block = block;
        self.scopes.push(ops::Scope::default());
        self.regions.push(HashMap::new());
        for &item in items {
            match self.kind(item) {
                NodeKind::Op => {
                    self.op(item, block);
                }
                // aliases were collected up front; errors were reported by the parser
                _ => {}
            }
        }
        let defined = self
            .scopes
            .last()
            .map(|s| s.value_names())
            .unwrap_or_default();
        self.finish_scope();
        self.regions.pop();
        defined
    }

    // MARK: Locations

    /// The module's index of the tokens `span`, or none for a section of another module's buffer (`convert_region_into`): its
    /// tokens are not the module's, and its ops say where they are with a `Loc::Source` instead.
    pub(crate) fn token_span(&mut self, span: crate::parser::ir::loc::TokenSpan) -> crate::parser::ir::loc::TokenSpanIndex {
        if self.foreign.is_some() {
            return crate::parser::ir::loc::TokenSpanIndex::INVALID;
        }
        self.module.intern_token_span(span)
    }

    /// Where an op converted from a section of a front end's buffer is: its tokens there.
    fn foreign_loc(&mut self, at: Where) -> crate::parser::ir::loc::LocId {
        match self.foreign {
            Some(source) if at.first.is_valid() => self.module.add_location(crate::parser::ir::loc::Loc::Source {
                source,
                first: at.first.value() as u32,
                last: at.last.value().max(at.first.value()) as u32,
            }),
            _ => crate::parser::ir::loc::LocId::INVALID,
        }
    }

    // MARK: Tree access

    /// The interned identifier for `name`.
    fn ident_of(&self, name: &str) -> dark_lang_common::value_store::IdentifierId {
        if let Some(&id) = self.idents.borrow().get(name) {
            return id;
        }
        let id = self.module.intern_ident(name);
        self.idents.borrow_mut().insert(name.to_owned(), id);
        id
    }

    fn ident(&mut self, name: &str) -> dark_lang_common::value_store::IdentifierId {
        self.ident_of(name)
    }

    fn kind(&self, node: NodeId) -> NodeKind {
        self.cst.node(node).kind
    }

    fn children(&self, node: NodeId) -> crate::parser::cst::Children<'_> {
        self.cst.children_of(node)
    }

    fn child_nodes(&self, node: NodeId) -> smallvec::SmallVec<[NodeId; 8]> {
        self.children(node)
            .iter()
            .filter_map(|c| match c {
                CstChild::Node(n) => Some(n),
                CstChild::Token(_) => None,
            })
            .collect()
    }

    fn child_tokens(&self, node: NodeId) -> smallvec::SmallVec<[TokenIndex; 8]> {
        self.children(node)
            .iter()
            .filter_map(|c| match c {
                CstChild::Token(t) => Some(t),
                CstChild::Node(_) => None,
            })
            .collect()
    }

    fn find(&self, node: NodeId, kind: NodeKind) -> Option<NodeId> {
        self.children(node).iter().find_map(|c| match c {
            CstChild::Node(n) if self.kind(n) == kind => Some(n),
            _ => None,
        })
    }

    fn token_kind(&self, t: TokenIndex) -> Tok {
        self.buf.get_kind(t)
    }

    fn tok_str(&self, t: TokenIndex) -> Cow<'_, str> {
        self.buf.get_token_text(t)
    }

    /// The first token of a node, for diagnostics. Falls back to the root's.
    fn at(&self, node: NodeId) -> TokenIndex {
        let start = self.cst.node(node).token.start_index();
        if start.is_valid() {
            return start;
        }
        for c in self.children(node) {
            match c {
                CstChild::Token(t) => return t,
                CstChild::Node(n) => {
                    let t = self.at(n);
                    if t.is_valid() {
                        return t;
                    }
                }
            }
        }
        TokenIndex::new(0)
    }

    /// The text of a `Name` node: its tokens joined (`d . t` -> `d.t`); a string literal is its
    /// unescaped content.
    fn name_text(&self, name: NodeId) -> String {
        self.name_cow(name).into_owned()
    }

    /// Like [`name_text`](Self::name_text), borrowing when the name is one plain token.
    fn name_cow(&self, name: NodeId) -> Cow<'_, str> {
        let mut tokens = self.children(name).iter().filter_map(|c| match c {
            CstChild::Token(t) => Some(t),
            CstChild::Node(_) => None,
        });
        if let (Some(t), None) = (tokens.next(), tokens.clone().next()) {
            return if self.token_kind(t) == Tok::StringLiteral {
                Cow::Borrowed(self.string_content(t))
            } else {
                self.tok_str(t)
            };
        }
        let mut out = String::new();
        for t in self.child_tokens(name) {
            if self.token_kind(t) == Tok::StringLiteral {
                out.push_str(self.string_content(t));
            } else {
                out.push_str(&self.tok_str(t));
            }
        }
        Cow::Owned(out)
    }

    fn string_content(&self, t: TokenIndex) -> &'static str {
        let id = self.buf.get_string_literal(t);
        self.buf.value_store.string_literals().get(id)
    }

    // MARK: Diagnostics

    /// The tokens of `node`, first to last, as the place a diagnostic marks.
    fn loc(&self, node: NodeId) -> Where {
        let first = self.at(node);
        let last = self.cst.node(node).token.end_index();
        Where {
            first,
            last: if last.is_valid() && last.value() >= first.value() {
                last
            } else {
                first
            },
        }
    }

    fn error(&mut self, at: impl Into<Where>, diag: impl IntoDiag) {
        let at = at.into();
        self.has_error = true;
        if self.over_report_cap() {
            return;
        }
        let mut builder = self.emitter.error(at.first, diag);
        if let Some(len) = self.marker_len(at) {
            builder = builder.set_primary_marker_len(len);
        }
        builder.emit().ok();
    }

    /// [`Self::error`] with labels on other tokens and suggested edits.
    fn error_enriched(
        &mut self,
        at: impl Into<Where>,
        diag: impl IntoDiag,
        notes: Vec<(
            Where,
            Mark,
            dark_lang_diagnostics::annotated_string::AnnotatedString,
        )>,
        fixes: Vec<dark_lang_diagnostics::basic::Fix>,
    ) {
        let at = at.into();
        self.has_error = true;
        if self.over_report_cap() {
            return;
        }
        let mut builder = self.emitter.error(at.first, diag);
        if let Some(len) = self.marker_len(at) {
            builder = builder.set_primary_marker_len(len);
        }
        for (site, mark, message) in notes {
            builder = match mark {
                Mark::Note => builder.note_at_loc(site.first, message),
                Mark::Expected => builder.expected_at_loc(site.first, message),
                Mark::Found => builder.found_at_loc(site.first, message),
            };
            // underline all of it, not just its first token
            if let Some(len) = self.marker_len(site) {
                builder = builder.set_label_marker_len(len);
            }
        }
        builder.fixes(fixes).emit().ok();
    }

    /// An edit that replaces the source text from the first token of `at` to the end of its last
    /// with `text`.
    fn replace_fix(
        &self,
        at: Where,
        text: &str,
        description: &str,
    ) -> dark_lang_diagnostics::basic::Fix {
        let start = self.buf.get_token_offset(at.first) as usize;
        let end =
            self.buf.get_token_offset(at.last) as usize + self.buf.get_token_text(at.last).len();
        dark_lang_diagnostics::basic::Fix::replace(
            dark_lang_diagnostics::span::Span::new(start, end),
            text.to_owned(),
            Some(description.to_owned()),
        )
    }

    /// Counts one more diagnostic; whether it is past the cap and so not worth building.
    fn over_report_cap(&mut self) -> bool {
        const MAX_REPORTED: u32 = 100;
        self.reported = self.reported.saturating_add(1);
        self.reported > MAX_REPORTED
    }

    fn unsupported(&mut self, at: impl Into<Where>, what: &str) {
        self.error(at, Unsupported::diag(what));
    }

    /// How many columns the marker of a diagnostic at `at` covers: the text from the first
    /// token to the end of the last. `None` for one token (the default marker is right) or a
    /// place that spans lines.
    fn marker_len(&self, at: Where) -> Option<usize> {
        if at.first == at.last || !at.first.is_valid() || !at.last.is_valid() {
            return None;
        }
        if self.buf.get_line(at.first) != self.buf.get_line(at.last) {
            return None;
        }
        let start = self.buf.get_token_offset(at.first) as usize;
        let end =
            self.buf.get_token_offset(at.last) as usize + self.buf.get_token_text(at.last).len();
        end.checked_sub(start).filter(|&n| n > 0)
    }
}
