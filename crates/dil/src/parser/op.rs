use std::{cell::RefCell, sync::Arc};

use ahash::{AHashMap, HashSet, HashSetExt};
use dark_lang_adt::radix_trie::RadixTrie;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{emitter::Emitter, span::Span};
use smallvec::SmallVec;

use crate::lexer::tokens::IrTokenKind;

use super::{
    ir::{block::IrOp, context::Context, dumper::Writer, func::IrFunction, module::IrModule},
    ir_op_conv::IrDialectConverter,
    state::{Parser, State},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchRule {
    /// Exact match — only "ctrl.ret" matches Ctrl::Ret.
    Exact(&'static str),

    /// Prefix match — "arith." matches all arith.* ops.
    /// The handler receives the full name and dispatches internally.
    Prefix(&'static str),

    /// Match any of multiple prefixes — one handler owns all of them
    /// e.g. ["omp.", "omp_rt."] for the OMP dialect
    Prefixes(&'static [&'static str]),

    /// Match any of multiple exact names
    /// e.g. ["call", "call.tail", "call.indirect"]
    Exacts(&'static [&'static str]),
}

impl MatchRule {
    pub fn keys(&self) -> &[&'static str] {
        match self {
            Self::Exact(k) => std::slice::from_ref(k),
            Self::Prefix(k) => std::slice::from_ref(k),
            Self::Exacts(ks) => ks,
            Self::Prefixes(ks) => ks,
        }
    }
    pub fn is_prefix(&self) -> bool {
        matches!(self, Self::Prefix(_) | Self::Prefixes(_))
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct OpFlags: u32 {
        /// Op has one or more regions: { ^entry: ... }
        const HAS_REGION    = 1 << 0;
        /// Op has a type signature: : (!T, !U) -> !V
        const HAS_TYPE_SIG  = 1 << 1;
        /// Op has an attr dict: { key = val }
        const HAS_ATTR_DICT = 1 << 2;
        /// Op is a block terminator — must be last in its block
        const IS_TERMINATOR = 1 << 3;
        /// Op has no side effects — may be reordered/eliminated
        const PURE          = 1 << 4;
        /// Op takes variadic operands
        const VARIADIC      = 1 << 5;
        /// Op is a phi node
        const PHI           = 1 << 6;
        /// Op never returns
        const NORETURN      = 1 << 7;
    }
}

impl std::fmt::Display for OpFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }

        const NAMES: &[(OpFlags, &str)] = &[
            (OpFlags::HAS_REGION, "has_region"),
            (OpFlags::HAS_TYPE_SIG, "has_type_sig"),
            (OpFlags::HAS_ATTR_DICT, "has_attr_dict"),
            (OpFlags::IS_TERMINATOR, "is_terminator"),
            (OpFlags::PURE, "pure"),
            (OpFlags::VARIADIC, "variadic"),
        ];

        let mut first = true;
        for &(flag, name) in NAMES {
            if self.contains(flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        Ok(())
    }
}

pub trait IrDialect: std::fmt::Debug + Send + Sync + 'static {
    fn name(&self) -> &'static str;

    fn match_rules(&self) -> &'static [MatchRule];

    fn matches(&self, op_name: &str) -> bool {
        self.match_rules().iter().any(|rule| {
            rule.keys()
                .iter()
                .any(|k| op_name.starts_with(k) || op_name == *k)
        })
    }

    /// All valid op names this dialect exposes — used in error suggestions.
    /// Default: empty (no suggestions).
    fn valid_ops(&self) -> &'static [&'static str] {
        &[]
    }

    /// Structural hints — lets the state machine optimise without
    /// calling parse_batch at all in some contexts.
    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::empty()
    }

    // Dotted keyword pairs this dialect adds to the module dispatch table.
    // Format: &[("prefix", "suffix")] — e.g. &[("omp", "declare_reduction")]
    //
    // The parser's DOTTED table is extended at registry time.
    // Each pair maps to State::DialectModuleItem which calls
    // parse_module_item on the owning dialect.
    fn module_items(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        None
    }

    fn get_ir_converter(&self) -> Option<&dyn IrDialectConverter> {
        None
    }

    fn dump_alias(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        writer.write_generic_alias_value(ctx, module, kind, payload)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &IrFunction,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op, func)
    }

    fn dump_ty(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        writer.write_generic_type_inner(ctx, module, kind, payload)
    }

    fn dump_attr_value(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        writer.write_generic_alias_value(ctx, module, kind, payload)
    }
}

pub trait IrCstParser: IrDialect {
    /// Batch mode — may call parse_native (blocking)
    fn parse_op(
        &self,
        p: &mut Parser,
        name: &str,
        name_span: Span,
        e: &Emitter<'_, TokenIndex>,
    ) -> bool;

    fn parse_tail(
        &self,
        p: &mut Parser,
        has_attr: bool,
        has_type_sig: bool,
        has_regions: bool,
        e: &Emitter<'_, TokenIndex>,
    ) {
        let mut has_parsed = HashSet::new();
        if !has_attr {
            has_parsed.insert(State::AttrDict);
        }

        if !has_type_sig {
            has_parsed.insert(State::GenericOpTypeSig);
        }

        loop {
            let mut has_changed = false;

            // 1. Attr dict
            if !has_parsed.contains(&State::AttrDict)
                && p.at(IrTokenKind::LBrace)
                && p.looks_like_attr_dict()
            {
                p.parse_native(State::AttrDict, e);
                has_parsed.insert(State::AttrDict);
                has_changed = true;
            }

            // 2. Type sig
            if has_type_sig && p.at(IrTokenKind::Colon) {
                p.parse_native(State::GenericOpTypeSig, e);
                has_parsed.insert(State::GenericOpTypeSig);
                has_changed = true;
            }

            // 3. !meta
            if p.at(IrTokenKind::Bang) && p.peek_text_at(1) == "meta" {
                p.parse_native(State::MetaAnnot, e);
                has_parsed.insert(State::MetaAnnot);
                has_changed = true;
            }

            // 4. #loc
            if p.at(IrTokenKind::Hash) && p.peek_text_at(1) == "loc" {
                p.parse_native(State::LocAnnot, e);
                has_parsed.insert(State::LocAnnot);
                has_changed = true;
            }

            // 5. Regions
            if has_regions && p.at(IrTokenKind::LBrace) && !p.looks_like_attr_dict() {
                p.parse_native(State::GenericOpRegions, e);
                has_parsed.insert(State::GenericOpRegions);
                has_changed = true;
            }

            if !has_changed {
                break;
            }
        }

        p.eat_semi();
        p.close_op_body();
    }

    // == Alias parser

    fn can_parse_alias_rhs(&self, _p: &Parser) -> bool {
        false
    }

    fn parse_alias_rhs(&self, _p: &mut Parser, _e: &Emitter<'_, TokenIndex>) {
        // Default: no-op — only called when can_parse_alias_rhs returned true
    }

    // == Type parser

    fn can_parse_type(&self, _p: &Parser) -> bool {
        false
    }

    fn parse_type(&self, _p: &mut Parser, _e: &Emitter<'_, TokenIndex>) {
        // Default: no-op
    }

    // == custome attribute parser

    fn can_parse_attr_value(&self, _p: &Parser) -> bool {
        false
    }

    fn parse_attr_value(&self, _p: &mut Parser, _e: &Emitter<'_, TokenIndex>) {
        // Default: no-op
    }

    // == Module level items

    fn parse_module_item(&self, p: &mut Parser, _item: &str, _e: &Emitter<'_, TokenIndex>) -> bool {
        // Default: treat as generic — skip to next module boundary
        p.recover_to_module_boundary();
        false
    }

    /// Called after the full op CST node is built.
    /// Returns error messages to emit.  Default: no checks.
    fn verify(&self, _op_name: &str, _e: &Emitter<'_, TokenIndex>) -> bool {
        true
    }
}

const TAIL_ATTR: u8 = 0;
const TAIL_TYPE_SIG: u8 = 1;
const TAIL_META: u8 = 2;
const TAIL_LOC: u8 = 3;
const TAIL_REGION: u8 = 4;

pub type ArcDialect = Arc<dyn IrDialect + Send + Sync>;

#[derive(Debug)]
pub struct DialectRegistry {
    /// All registered dialects in insertion order.
    dialects: Vec<ArcDialect>,

    /// RadixTrie for O(prefix-length) cold lookup.
    op_trie: RadixTrie<usize>,

    /// Cache: interned op name string → handler index.
    /// Populated on first lookup — O(1) on subsequent calls.
    /// Uses the raw string as key since IdentifierId varies per file.
    op_cache: RefCell<AHashMap<String, Option<usize>>>,

    /// Module item dispatch: (prefix, suffix) → dialect index
    /// e.g. ("omp", "declare_reduction") → OmpDialect
    module_items: AHashMap<(&'static str, &'static str), usize>,
}

impl DialectRegistry {
    pub fn new() -> Self {
        Self {
            dialects: Vec::new(),
            op_trie: RadixTrie::new(),
            op_cache: Default::default(),
            module_items: AHashMap::new(),
        }
    }

    pub fn register(&mut self, handler: ArcDialect) {
        let idx = self.dialects.len();

        for rule in handler.match_rules() {
            for &key in rule.keys() {
                self.op_trie.insert_str(key, idx);
            }
        }

        for &(prefix, suffix) in handler.module_items() {
            self.module_items.insert((prefix, suffix), idx);
        }

        self.dialects.push(handler);
        self.op_cache.borrow_mut().clear();
    }

    pub fn register_all(&mut self, handlers: Vec<ArcDialect>) {
        for h in handlers {
            self.register(h);
        }
    }

    pub fn drain(&mut self) -> Vec<ArcDialect> {
        self.op_trie = RadixTrie::new();
        self.module_items.clear();
        self.op_cache.borrow_mut().clear();
        std::mem::take(&mut self.dialects)
    }

    pub fn lookup(&self, op_name: &str) -> Option<ArcDialect> {
        {
            if let Some(&idx) = self.op_cache.borrow().get(op_name) {
                return idx.map(|i| self.dialects[i].clone());
            }
        }

        let mut buf = SmallVec::new();
        for &id in self.op_trie.longest_prefix_str(op_name, &mut buf) {
            let handler = self.dialects[id as usize].clone();
            if handler.matches(op_name) {
                self.op_cache
                    .borrow_mut()
                    .insert(op_name.to_string(), Some(id));
                return Some(handler);
            }
        }

        None
    }

    pub fn find_dialect(&self, dialect_name: &str) -> Option<ArcDialect> {
        self.dialects
            .iter()
            .find(|d| d.name() == dialect_name)
            .cloned()
    }

    // == Extension point lookups
    // Since dialects are small, linear scan makes sense here.

    /// Find the first dialect that can parse an alias rhs at the current position.
    pub fn find_alias_handler(&self, p: &Parser) -> Option<ArcDialect> {
        self.dialects
            .iter()
            .find(|d| {
                d.get_cst_parser()
                    .map(|d| d.can_parse_alias_rhs(p))
                    .unwrap_or(false)
            })
            .map(Arc::clone)
    }

    /// Find the first dialect that can parse a custom type at the current position.
    pub fn find_type_handler(&self, p: &Parser) -> Option<ArcDialect> {
        self.dialects
            .iter()
            .find(|d| {
                d.get_cst_parser()
                    .map(|d| d.can_parse_type(p))
                    .unwrap_or(false)
            })
            .map(Arc::clone)
    }

    /// Find the first dialect that can parse a custom attr value at the current position.
    pub fn find_attr_handler(&self, p: &Parser) -> Option<ArcDialect> {
        self.dialects
            .iter()
            .find(|d| {
                d.get_cst_parser()
                    .map(|d| d.can_parse_attr_value(p))
                    .unwrap_or(false)
            })
            .map(Arc::clone)
    }

    /// Look up a module-level item by (prefix, suffix).
    /// e.g. ("omp", "declare_reduction") → OmpDialect
    pub fn find_module_item(&self, prefix: &str, suffix: &str) -> Option<ArcDialect> {
        self.module_items
            .get(&(prefix, suffix))
            .map(|&i| Arc::clone(&self.dialects[i]))
    }

    // == Converter
    pub fn find_converter(&self, dialect_name: &str) -> Option<&dyn IrDialectConverter> {
        self.dialects
            .iter()
            .find(|d| d.name() == dialect_name)
            .and_then(|d| d.get_ir_converter())
    }

    pub fn find_converter_for_module_item(
        &self,
        prefix: &str,
        suffix: &str,
    ) -> Option<&dyn IrDialectConverter> {
        self.module_items
            .get(&(prefix, suffix))
            .and_then(|&i| self.dialects[i].get_ir_converter())
    }

    pub fn all_converters(&self) -> impl Iterator<Item = &dyn IrDialectConverter> {
        self.dialects.iter().filter_map(|d| d.get_ir_converter())
    }

    /// All (prefix, suffix) pairs registered as module items.
    /// Used by handle_module to extend the DOTTED dispatch table.
    pub fn all_module_items(&self) -> impl Iterator<Item = (&str, &str)> {
        self.module_items.keys().map(|&(p, s)| (p, s))
    }

    pub fn len(&self) -> usize {
        self.dialects.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dialects.is_empty()
    }
}

impl Default for DialectRegistry {
    fn default() -> Self {
        Self::new()
    }
}
