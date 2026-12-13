//! What a dialect supplies to the converter: the IR for its custom-syntax ops.
//!
//! The CST parser (`IrCstParser`) decides the shape of the tree; the converter hook reads that
//! tree back. A dialect that wrote `parse_op` knows exactly which nodes it produced, and
//! [`OpConv`] gives it the same building blocks the generic form uses: operands resolved against
//! the SSA scopes, types and attributes interned, regions and successors, result values.
//!
//! ```text
//! fn convert_op(&self, cx: &mut OpConv, name: &str) -> ConvertResult {
//!     match name {
//!         "test.binary" => {
//!             let ty = cx.colon_type()?;                      // `: i32`
//!             if let Some(list) = cx.find(NodeKind::OperandList) {
//!                 cx.operands(list, Some(ty));                // `%a, %b`
//!             }
//!             cx.results(&[ty]);                              // `%r =`
//!             ConvertResult::Success
//!         }
//!         _ => ConvertResult::Skip,
//!     }
//! }
//! ```

use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::errors::IntoDiag;

use super::*;
use crate::parser::cst::CstOps;
use crate::parser::{
    cst::node::OpKind,
    ir::{
        attr::AttrValue,
        dialect::dialect::IrDialect,
        flags::OpFlags,
        ids::{AttrId, OpId, ValueId},
        loc::{TokenSpan, TokenSpanIndex},
        op::{Op, RegionKind},
        types::Type,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertResult {
    /// The op was built (problems are reported through [`OpConv::error`]).
    Success,
    /// Not an op this dialect converts: the core reports it as unsupported.
    Skip,
}

pub trait IrConverter: IrDialect {
    /// Builds the custom-syntax op `name` from its CST node, which `cx` gives access to.
    /// The core appends the finished op to its block, parses `loc(...)` and defines no results
    /// the dialect did not (an op with a result list but no [`OpConv::results`] call gets the
    /// arity error).
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult;

    /// The attribute `#name<…>` (`node` is its `AttrValue` node) when this dialect interprets it:
    /// `Some` replaces the generic list-of-parameters form. Report problems through `cx` and
    /// return a poison attribute (`cx.poison()`) rather than `None`, which means "not mine".
    fn convert_attr(
        &self,
        _cx: &mut AttrConv<'_, '_>,
        _name: &str,
        _node: NodeId,
    ) -> Option<AttrId> {
        None
    }

    /// Called once after the whole file is converted and symbols are resolved, if any op of
    /// this dialect was converted. For checks that need other ops: a call against its callee.
    fn finish(&self, _cx: &mut FinishCx<'_, '_>) {}

    /// Checks `ops` (ops of this dialect) against the rest of the module: what can only be told
    /// once everything is converted (a call against its callee, a yield against its op). It
    /// only reads, which lets slices of the ops be checked at the same time; what it finds goes
    /// in `cx`. The converter runs it from `finish`; code that builds IR some other way runs it
    /// on the finished module.
    fn check(&self, _cx: &mut CheckCx<'_>, _ops: &[OpId]) {}
}

/// What a dialect gets to convert one of its attributes.
pub struct AttrConv<'c, 'a> {
    conv: &'c mut Converter<'a>,
    dialect: crate::parser::ir::dialect::reg::DialectId,
}

impl AttrConv<'_, '_> {
    pub fn ctx(&self) -> &Context {
        self.conv.ctx
    }

    pub fn cst(&self) -> &crate::parser::cst::Cst {
        self.conv.cst
    }

    pub fn buf(&self) -> &crate::lexer::lex::TokenizedBuffer {
        &self.conv.buf
    }

    pub fn error(&mut self, at: TokenIndex, diag: impl IntoDiag) {
        self.conv.error(at, diag);
    }

    pub fn at(&self, node: NodeId) -> TokenIndex {
        self.conv.at(node)
    }

    /// An attribute that stands for "something went wrong" (already reported).
    pub fn poison(&self) -> AttrId {
        self.conv.poison_attr()
    }

    pub fn module(&self) -> &crate::parser::ir::module::Module {
        &self.conv.module
    }

    pub fn intern_attr(&self, value: AttrValue) -> AttrId {
        self.conv.ctx.intern_attr(value)
    }

    /// A dialect attribute named `name` whose body is `body` (a native attribute the dialect reads).
    pub fn attr_with_body(&mut self, name: &str, body: AttrId) -> AttrId {
        let name = self.conv.module.intern_ident(name);
        self.conv.ctx.intern_attr(AttrValue::Dialect {
            name,
            id: self.dialect,
            body,
            payload: crate::parser::ir::dialect::ids::DialectPayload::INVALID,
        })
    }

    /// A dialect attribute named `name` carrying `payload`, with no body.
    pub fn attr(
        &mut self,
        name: &str,
        payload: crate::parser::ir::dialect::ids::DialectPayload,
    ) -> AttrId {
        let name = self.conv.module.intern_ident(name);
        self.conv.ctx.intern_attr(AttrValue::Dialect {
            name,
            id: self.dialect,
            body: AttrId::INVALID,
            payload,
        })
    }
}

/// The converted module, for a dialect's [`IrConverter::finish`].
pub struct FinishCx<'c, 'a> {
    conv: &'c mut Converter<'a>,
    dialect: crate::parser::ir::dialect::reg::DialectId,
}

impl FinishCx<'_, '_> {
    pub fn module(&self) -> &crate::parser::ir::module::Module {
        &self.conv.module
    }

    pub fn ctx(&self) -> &Context {
        self.conv.ctx
    }

    /// Every converted op of this dialect (scoped to the region converted by `convert_region_into` when applicable).
    pub fn ops(&self) -> Vec<OpId> {
        if let Some(root_region) = self.conv.scope_region {
            fn walk_region(
                module: &crate::parser::ir::module::Module,
                region: crate::parser::ir::ids::RegionId,
                dialect: crate::parser::ir::dialect::reg::DialectId,
                out: &mut Vec<OpId>,
            ) {
                for &block in &module.region(region).blocks {
                    for op_id in module.block_ops(block) {
                        let op = module.op(op_id);
                        if op.dialect == dialect {
                            out.push(op_id);
                        }
                        for &inner in &op.regions {
                            walk_region(module, inner, dialect, out);
                        }
                    }
                }
            }
            let mut out = Vec::new();
            walk_region(&self.conv.module, root_region, self.dialect, &mut out);
            return out;
        }
        self.conv
            .module
            .ops
            .iter()
            .filter(|(_, op)| op.dialect == self.dialect)
            .map(|(id, _)| id)
            .collect()
    }

    /// The first token of an op, for diagnostics.
    pub fn op_token(&self, op: OpId) -> TokenIndex {
        op_token(&self.conv.module, op)
    }

    /// The name of an op as written, for diagnostics.
    pub fn op_loc(&self, op: OpId) -> Where {
        op_loc(&self.conv.module, op)
    }

    /// A type as text, for diagnostics.
    pub fn type_string(&self, ty: TypeId) -> String {
        self.conv.type_str(ty)
    }

    pub fn error(&mut self, at: impl Into<Where>, diag: impl IntoDiag) {
        self.conv.error(at, diag);
    }

    /// A copy of the attribute `key` of `op`.
    pub fn attr_of(&self, op: OpId, key: &str) -> Option<AttrValue> {
        attr_of(&self.conv.module, self.conv.ctx, op, key)
    }

    /// The op a reference made from `op` names (resolving `path` as symbol resolution did).
    pub fn resolve(
        &self,
        op: OpId,
        path: &[dark_lang_common::value_store::IdentifierId],
    ) -> Option<OpId> {
        resolve(&self.conv.module, op, path)
    }

    /// Runs `check` over this dialect's ops, in slices on several threads when there are many,
    /// and then reports what the slices found, in op order, as if one thread had.
    ///
    /// `check` only reads the module (it has a [`CheckCx`], not a `FinishCx`), which is what
    /// makes the slices independent.
    pub fn par_check(&mut self, check: impl Fn(&mut CheckCx<'_>, &[OpId]) + Sync) {
        /// Fewer ops than this are checked on the calling thread.
        const PAR_MIN: usize = 16 * 1024;
        const SLICE: usize = 8 * 1024;

        let ops = self.ops();
        let problems: Vec<Problem> = {
            let (module, ctx) = (&self.conv.module, self.conv.ctx);
            let run = |slice: &[OpId]| {
                let mut cx = CheckCx {
                    module,
                    ctx,
                    problems: Vec::new(),
                };
                check(&mut cx, slice);
                cx.problems
            };
            if self.conv.par && ops.len() >= PAR_MIN {
                use rayon::prelude::*;
                let found: Vec<Vec<Problem>> = ops.par_chunks(SLICE).map(run).collect();
                found.into_iter().flatten().collect()
            } else {
                run(&ops)
            }
        };
        for p in problems {
            self.conv.error(p.at, p.diag);
        }
    }
}

/// A diagnostic a check found, to be reported in order afterwards.
pub struct Problem {
    at: Where,
    /// The op the problem is about, when the check says (checks run on IR that was built, not
    /// parsed, have no tokens to point at).
    op: Option<OpId>,
    diag: dark_lang_diagnostics::errors::Diag,
}

/// The converted module, read-only, for checks that run on several threads. It answers the
/// same questions as [`FinishCx`]; what it finds it collects instead of reporting.
pub struct CheckCx<'m> {
    module: &'m crate::parser::ir::module::Module,
    ctx: &'m Context,
    problems: Vec<Problem>,
}

impl<'m> CheckCx<'m> {
    /// A view of `module` to check ops of it with ([`IrConverter::check`]).
    pub fn new(module: &'m crate::parser::ir::module::Module, ctx: &'m Context) -> Self {
        CheckCx {
            module,
            ctx,
            problems: Vec::new(),
        }
    }

    /// What was found, with the op each finding is about when the check named it.
    pub fn into_findings(self) -> Vec<(Option<OpId>, dark_lang_diagnostics::errors::Diag)> {
        self.problems.into_iter().map(|p| (p.op, p.diag)).collect()
    }

    /// What was found, as `(first token, message)`: the message is the plain text of the
    /// diagnostic.
    pub fn into_problems(self) -> Vec<(Where, String)> {
        self.problems
            .into_iter()
            .map(|p| (p.at, p.diag.message.to_plain_string()))
            .collect()
    }
}

impl CheckCx<'_> {
    pub fn module(&self) -> &crate::parser::ir::module::Module {
        self.module
    }

    pub fn ctx(&self) -> &Context {
        self.ctx
    }

    pub fn op_token(&self, op: OpId) -> TokenIndex {
        op_token(self.module, op)
    }

    pub fn op_loc(&self, op: OpId) -> Where {
        op_loc(self.module, op)
    }

    pub fn type_string(&self, ty: TypeId) -> String {
        let mut out = String::new();
        let _ =
            crate::parser::ir::dumper::Writer::new(&mut out).write_type(self.ctx, self.module, ty);
        out
    }

    pub fn error(&mut self, at: impl Into<Where>, diag: impl IntoDiag) {
        self.problems.push(Problem {
            at: at.into(),
            op: None,
            diag: diag.into_diag(),
        });
    }

    /// A problem with `op`: at its tokens when it has them, at the op itself otherwise.
    pub fn error_at_op(&mut self, op: OpId, diag: impl IntoDiag) {
        self.problems.push(Problem {
            at: op_loc(self.module, op),
            op: Some(op),
            diag: diag.into_diag(),
        });
    }

    pub fn attr_of(&self, op: OpId, key: &str) -> Option<AttrValue> {
        attr_of(self.module, self.ctx, op, key)
    }

    pub fn resolve(
        &self,
        op: OpId,
        path: &[dark_lang_common::value_store::IdentifierId],
    ) -> Option<OpId> {
        resolve(self.module, op, path)
    }
}

fn op_token(module: &crate::parser::ir::module::Module, op: OpId) -> TokenIndex {
    let span = module.op(op).name_span;
    if span.is_valid() {
        module.get_token_span(span).start_index()
    } else {
        TokenIndex::new(0)
    }
}

fn op_loc(module: &crate::parser::ir::module::Module, op: OpId) -> Where {
    let span = module.op(op).name_span;
    if span.is_valid() {
        let s = module.get_token_span(span);
        Where {
            first: s.start_index(),
            last: s.end_index(),
        }
    } else {
        Where::from(TokenIndex::new(0))
    }
}

fn attr_of(
    module: &crate::parser::ir::module::Module,
    ctx: &Context,
    op: OpId,
    key: &str,
) -> Option<AttrValue> {
    let key = module.attr_key(key);
    let dict = module.ops.get(op)?.attrs;
    match ctx.get_attr(dict)? {
        AttrValue::Dict(items, _) => {
            let (_, value) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*value).cloned()
        }
        _ => None,
    }
}

fn resolve(
    module: &crate::parser::ir::module::Module,
    op: OpId,
    path: &[dark_lang_common::value_store::IdentifierId],
) -> Option<OpId> {
    let use_ = crate::parser::ir::symbols::SymbolUse {
        block: module.op(op).parent,
        op,
        path: path.iter().copied().collect(),
        at: TokenIndex::new(0),
        ends: Default::default(),
    };
    module.symbols.resolve(module, &use_).ok()
}

impl Converter<'_> {
    /// Asks the dialect that owns `#name<…>` to convert it.
    pub(super) fn dialect_convert_attr(&mut self, name: &str, node: NodeId) -> Option<AttrId> {
        let id = self.lookup_dialect(
            name.trim_start_matches('#'),
            crate::parser::ir::dialect::dialect::ParseContext::AttrValue,
        );
        if !id.is_valid() {
            return None;
        }
        let dialect = self.module.resolve_dialect(self.ctx, id)?;
        let converter = dialect.as_converter()?;
        converter.convert_attr(
            &mut AttrConv {
                conv: self,
                dialect: id,
            },
            name.trim_start_matches('#'),
            node,
        )
    }

    /// Runs each used dialect's `finish` hook.
    pub(super) fn finish_dialects(&mut self) {
        for dialect_id in std::mem::take(&mut self.used_dialects) {
            let Some(dialect) = self.module.resolve_dialect(self.ctx, dialect_id) else {
                continue;
            };
            if let Some(converter) = dialect.as_converter() {
                converter.finish(&mut FinishCx {
                    conv: self,
                    dialect: dialect_id,
                });
            }
        }
    }

    pub(super) fn note_dialect_used(&mut self, id: crate::parser::ir::dialect::reg::DialectId) {
        if id.is_valid() && !self.used_dialects.contains(&id) {
            self.used_dialects.push(id);
        }
    }
}

/// A token or a node child of a CST node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Item {
    Token(TokenIndex),
    Node(NodeId),
}

/// An op under construction. Everything added goes straight into the module.
pub struct OpConv<'c, 'a> {
    conv: &'c mut Converter<'a>,
    node: NodeId,
    id: OpId,
    at: TokenIndex,
    /// The op's name as written, what op-level diagnostics mark.
    loc: Where,
    name: dark_lang_common::value_store::StringLiteralId,
    results_done: bool,
}

impl Converter<'_> {
    /// Converts an op written in a dialect's custom syntax, if its dialect has a converter.
    pub(super) fn custom_op(
        &mut self,
        node: NodeId,
        name_id: dark_lang_common::value_store::StringLiteralId,
        name: &str,
        block: BlockId,
        at: Where,
    ) -> Option<OpId> {
        let dialect_id = match self.cst.op_info(node).map(|info| info.kind) {
            // a section of another module's buffer was parsed with a registry of its own: its dialect, by name, in this module's
            Some(OpKind::Known { .. }) if self.foreign.is_some() => self.lookup_dialect(name, crate::parser::ir::dialect::dialect::ParseContext::OpBody),
            Some(OpKind::Known { dialect, .. }) => dialect,
            // unknown to every dialect: the parser reported it
            _ => return None,
        };
        let dialect = self.module.resolve_dialect(self.ctx, dialect_id);
        let Some(converter) = dialect.as_ref().and_then(|d| d.as_converter()) else {
            self.unsupported(at, &format!("the custom syntax of `{name}`"));
            return None;
        };

        let mut op = Op::new(name_id);
        op.op_id = crate::parser::ir::dialect::op_id::DialectOpId::from_name(name);
        op.dialect = dialect_id;
        op.parent = block;
        if let Some(d) = &dialect {
            op.flags |= d.op_flags(name);
        }
        // the span covers the whole name, so post-passes can mark it
        let name_len = (at.last.value() - at.first.value()).max(0) as usize;
        op.name_span = self.token_span(TokenSpan::new(at.first, name_len));
        if self.foreign.is_some() {
            op.loc = self.foreign_loc(at);
        }
        self.note_dialect_used(dialect_id);
        // an op created ahead of time (a `type.def`) keeps its identity
        let id = match self.predeclared.remove(&node) {
            Some(id) => {
                *self.module.op_mut(id) = op;
                self.adopted.push(id);
                id
            }
            None => self.module.add_op(op),
        };

        let mut cx = OpConv {
            conv: self,
            node,
            id,
            at: at.first,
            loc: at,
            name: name_id,
            results_done: false,
        };
        if converter.convert_op(&mut cx, name) == ConvertResult::Skip {
            self.unsupported(at, &format!("the custom syntax of `{name}`"));
            self.module.remove_op(id);
            return None;
        }
        if !cx.results_done {
            cx.results(&[]);
        }
        if let Some(loc) = cx.conv.find(node, NodeKind::Loc) {
            let loc = cx.conv.location(loc);
            cx.conv.module.op_mut(id).loc = loc;
        }
        if let Some(tag) = cx.conv.find(node, NodeKind::CaptureTag) {
            let base = cx.conv.module.op(id).loc;
            let tagged = cx.conv.tagged_location(base, tag);
            cx.conv.module.op_mut(id).loc = tagged;
        }
        self.module.append_op(block, id);
        Some(id)
    }
}

impl<'a> OpConv<'_, 'a> {
    /// A dialect attribute of the op's own dialect, named `name` and carrying `payload` (an affine map the op's text wrote
    /// out as subscripts, say, instead of as `#affine.map<…>`).
    pub fn dialect_attr(
        &mut self,
        name: &str,
        payload: crate::parser::ir::dialect::ids::DialectPayload,
    ) -> AttrId {
        let dialect = self.conv.module.op(self.id).dialect;
        let name = self.conv.module.intern_ident(name);
        self.conv.ctx.intern_attr(AttrValue::Dialect {
            name,
            id: dialect,
            body: AttrId::INVALID,
            payload,
        })
    }

    // MARK: The tree

    /// The `Op` node.
    pub fn node(&self) -> NodeId {
        self.node
    }

    /// The first token of the op, for diagnostics.
    pub fn at(&self) -> TokenIndex {
        self.at
    }

    pub fn name(&self) -> &str {
        self.conv.module.get_string(self.name)
    }

    pub fn kind(&self, node: NodeId) -> NodeKind {
        self.conv.kind(node)
    }

    /// Everything directly under the op node in source order: tokens and nodes interleaved,
    /// for syntax where the order between them matters (`default: ^bb1, 1: ^bb2`).
    pub fn items(&self) -> Vec<Item> {
        self.conv
            .children(self.node)
            .iter()
            .map(|c| match c {
                crate::parser::cst::CstChild::Token(t) => Item::Token(t),
                crate::parser::cst::CstChild::Node(n) => Item::Node(n),
            })
            .collect()
    }

    /// Like [`Self::items`], for the children of `node`.
    pub fn items_of(&self, node: NodeId) -> Vec<Item> {
        self.conv
            .children(node)
            .iter()
            .map(|c| match c {
                crate::parser::cst::CstChild::Token(t) => Item::Token(t),
                crate::parser::cst::CstChild::Node(n) => Item::Node(n),
            })
            .collect()
    }

    /// Child nodes of the op node, in order.
    pub fn nodes(&self) -> smallvec::SmallVec<[NodeId; 8]> {
        self.conv.child_nodes(self.node)
    }

    /// Child nodes of `node`.
    pub fn children(&self, node: NodeId) -> smallvec::SmallVec<[NodeId; 8]> {
        self.conv.child_nodes(node)
    }

    /// Tokens that are direct children of `node`.
    pub fn tokens_of(&self, node: NodeId) -> smallvec::SmallVec<[TokenIndex; 8]> {
        self.conv.child_tokens(node)
    }

    /// Tokens that are direct children of the op node (keywords, separators).
    pub fn tokens(&self) -> smallvec::SmallVec<[TokenIndex; 8]> {
        self.conv.child_tokens(self.node)
    }

    pub fn find(&self, kind: NodeKind) -> Option<NodeId> {
        self.conv.find(self.node, kind)
    }

    pub fn find_in(&self, node: NodeId, kind: NodeKind) -> Option<NodeId> {
        self.conv.find(node, kind)
    }

    pub fn find_all(&self, kind: NodeKind) -> Vec<NodeId> {
        self.nodes()
            .into_iter()
            .filter(|&n| self.conv.kind(n) == kind)
            .collect()
    }

    /// Every token under `node`, source order, concatenated without spaces (`v0.4s`, `{k1}`,
    /// `@%p1`): the spelling of a construct that is one word to the dialect.
    pub fn text_of(&self, node: NodeId) -> String {
        let mut out = String::new();
        self.collect_text(node, &mut out);
        out
    }

    fn collect_text(&self, node: NodeId, out: &mut String) {
        for c in self.conv.children(node) {
            match c {
                crate::parser::cst::CstChild::Token(t) => out.push_str(&self.conv.tok_str(t)),
                crate::parser::cst::CstChild::Node(n) => self.collect_text(n, out),
            }
        }
    }

    /// The string of a `StringLiteral` token.
    pub fn string_literal(
        &self,
        token: TokenIndex,
    ) -> dark_lang_common::value_store::StringLiteralId {
        self.conv.buf.get_string_literal(token)
    }

    pub fn token_text(&self, token: TokenIndex) -> String {
        self.conv.tok_str(token).into_owned()
    }

    /// The text of a `Name` node (`d . t` is `d.t`; a string is its content).
    pub fn name_text(&self, node: NodeId) -> String {
        self.conv.name_text(node)
    }

    // MARK: Types and attributes

    pub fn ctx(&self) -> &Context {
        self.conv.ctx
    }

    /// A copy of the type behind `ty` (without its `const` qualifier), if it is valid.
    pub fn type_of(&self, ty: TypeId) -> Option<Type> {
        self.conv.ctx.get_type(ty.base()).cloned()
    }

    pub fn intern_type(&self, ty: Type) -> TypeId {
        self.conv.intern(ty)
    }

    /// Converts a type node.
    pub fn ty(&mut self, node: NodeId) -> TypeId {
        self.conv.type_node(node)
    }

    /// The types of an `ExprList`, or the one type of a single type node.
    pub fn types(&mut self, node: NodeId) -> Vec<TypeId> {
        self.conv.type_list(node).to_vec()
    }

    /// `: type` of a `TypeSign` child: its first node as a type.
    pub fn colon_type(&mut self) -> Option<TypeId> {
        let sign = self.find(NodeKind::TypeSign)?;
        let first = self.conv.child_nodes(sign).first().copied()?;
        Some(self.conv.type_node(first))
    }

    /// `: type, type` / `: (a, b) -> c` of a `TypeSign` child: its first node as a list of types
    /// (an `ExprList` gives each, anything else one).
    pub fn colon_types(&mut self) -> Vec<TypeId> {
        let Some(sign) = self.find(NodeKind::TypeSign) else {
            return Vec::new();
        };
        match self.conv.child_nodes(sign).first().copied() {
            Some(first) => self.conv.type_list(first).to_vec(),
            None => Vec::new(),
        }
    }

    /// Converts an attribute node.
    pub fn attr(&mut self, node: NodeId) -> AttrId {
        self.conv.attr_node(node)
    }

    /// An attribute value with a type: `42 : i32`.
    pub fn typed_attr(&mut self, value: AttrId, ty: TypeId) -> AttrId {
        self.conv.ctx.intern_attr(AttrValue::Typed {
            value,
            ty,
            span: TokenSpanIndex::INVALID,
        })
    }

    /// Interns an attribute value built by hand.
    pub fn intern_attr(&self, value: AttrValue) -> AttrId {
        self.conv.ctx.intern_attr(value)
    }

    /// An attribute dictionary key.
    pub fn key(&self, name: &str) -> dark_lang_common::value_store::StringLiteralId {
        self.conv.module.attr_key(name)
    }

    /// A type as an attribute value (`function_type = (i32) -> i32`).
    pub fn type_attr(&mut self, ty: TypeId) -> AttrId {
        self.conv
            .ctx
            .intern_attr(AttrValue::Type(ty, TokenSpanIndex::INVALID))
    }

    /// An interned string.
    pub fn string_id(&self, text: &str) -> dark_lang_common::value_store::StringLiteralId {
        self.conv.module.intern_string(text)
    }

    /// An interned integer, for building integer attributes by hand.
    pub fn int_id(&self, value: i128) -> dark_lang_common::value_store::IntId {
        self.conv.module.intern_int(value)
    }

    /// A string attribute: how a keyword such as a predicate (`slt`) is kept, because a bare
    /// identifier in attribute position reads as a type.
    pub fn str_attr(&mut self, text: &str) -> AttrId {
        let id = self.conv.module.intern_string(text);
        self.conv
            .ctx
            .intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
    }

    /// The op whose region this op is in, if any.
    pub fn enclosing_op(&self) -> Option<OpId> {
        let block = self.conv.module.op(self.id).parent;
        let region = self.conv.module.blocks.get(block)?.parent;
        let owner = self.conv.module.regions.get(region)?.parent;
        self.conv.module.ops.contains(owner).then_some(owner)
    }

    /// A copy of the attribute `key` of `op` (set earlier, such as a function's type).
    pub fn attr_of(&self, op: OpId, key: &str) -> Option<AttrValue> {
        let key = self.conv.module.attr_key(key);
        let dict = self.conv.module.ops.get(op)?.attrs;
        match self.conv.ctx.get_attr(dict)? {
            AttrValue::Dict(items, _) => {
                let (_, value) = items.iter().find(|(k, _)| *k == key)?;
                self.conv.ctx.get_attr(*value).cloned()
            }
            _ => None,
        }
    }

    /// The type of an SSA value (an operand just added, a block argument).
    pub fn value_ty(&self, value: ValueId) -> TypeId {
        self.conv.module.value(value).ty
    }

    /// A type as text, for diagnostics.
    pub fn type_string(&self, ty: TypeId) -> String {
        self.conv.type_str(ty)
    }

    /// The name of an op already in the module.
    pub fn op_name(&self, op: OpId) -> Option<&'static str> {
        self.conv
            .module
            .ops
            .get(op)
            .map(|o| self.conv.module.get_string(o.name))
    }

    /// Checks that `value` fits `ty` when `ty` is an integer type (`E089` otherwise).
    pub fn check_literal_range(&mut self, value: AttrId, ty: TypeId, at: TokenIndex) {
        if let Some(v) = self.conv.ctx.get_attr(value).cloned() {
            self.conv.check_literal_range(&v, ty, at.into());
        }
    }

    // MARK: Generics

    /// For a `type.def`: its parameters and body, converted once (it may have been converted
    /// already by a use before the definition).
    pub fn type_def(&mut self) -> Option<super::typedef::TypeDefInfo> {
        self.conv.type_def_info(self.node)
    }

    /// Records the parameters `types` use as the op's `generics` attribute (a generic function's signature, a `type.def`'s body): what
    /// makes the op a generic symbol. Nothing when they use none.
    pub fn derive_generics(&mut self, types: &[TypeId]) {
        let node = self.node;
        let params = self.conv.params_used(types, |conv| conv.loc(node));
        if !params.is_empty() {
            let attr = self.conv.generics_attr(&params);
            self.set_attr("generics", attr);
        }
    }

    /// Records `params` as the op's `generics` attribute.
    pub fn record_generics(&mut self, params: &[crate::parser::ir::types::GenericVar]) {
        let attr = self.conv.generics_attr(params);
        self.set_attr("generics", attr);
    }

    /// The generic symbol the parameters used by this op belong to: the op itself or the nearest one around it.
    pub fn generic_owner(&self) -> Option<crate::parser::ir::ids::OpId> {
        self.conv.module.enclosing_generic(self.conv.ctx, self.id)
    }

    /// Starts a scope of names for types (a `where` clause), ended by [`Self::end_local_types`].
    pub fn begin_local_types(&mut self) {
        self.conv.local_types.push(Default::default());
    }

    /// Gives `name` to `ty` in the scope opened by [`Self::begin_local_types`].
    pub fn bind_local_type(&mut self, name: &str, ty: TypeId) {
        if let Some(scope) = self.conv.local_types.last_mut() {
            scope.insert(name.to_owned(), ty);
        }
    }

    pub fn end_local_types(&mut self) {
        self.conv.local_types.pop();
    }

    /// The finding for `ty` where `trait_word` (`integer`, `float`) is needed: when `ty` is a
    /// parameter whose bound does not promise it, what the bound lacks; otherwise what was
    /// expected. `expected` describes it for the second case.
    pub fn trait_mismatch(
        &self,
        op: &str,
        trait_word: Option<&str>,
        expected: &str,
        ty: TypeId,
    ) -> dark_lang_diagnostics::errors::Diag {
        use dark_lang_diagnostics::errors::diganostic_error::{
            OperandTypeMismatch,
        };
        let elem = crate::parser::declarative::shape::element(self, ty);
        if let (Some(_), Some(Type::Generic(var))) = (trait_word, self.type_of(elem)) {
            let name = self.conv.param_str(var);
            let instead = crate::parser::dialects::generic::gen_for(op).unwrap_or("a gen op");
            return dark_lang_diagnostics::errors::diganostic_error::ConcreteOpOnParam::diag(op, &name, instead);
        }
        OperandTypeMismatch::diag("the operand", op, expected, &self.type_string(ty))
    }

    /// Whether something declared with trait `have` may be used where `need` is required.
    pub fn trait_implies(&self, have: &str, need: &str) -> bool {
        self.conv
            .ctx
            .extension::<crate::parser::ir::traits::TraitTable>()
            .implies(have, need)
    }

    // MARK: Building the op

    pub fn id(&self) -> OpId {
        self.id
    }

    /// Replaces the op's name (the builtin `module` is `builtin.module`).
    pub fn rename(&mut self, name: &str) {
        let dialect = self.conv.lookup_dialect(name, crate::parser::ir::dialect::dialect::ParseContext::OpBody);
        let op_id = self.conv.module.loc_reg.lookup_op_id(dialect, name);
        let name = self.conv.module.intern_string(name);
        let op = self.conv.module.op_mut(self.id);
        op.name = name;
        op.op_id = op_id;
        // the dialect the new name belongs to runs it
        if dialect.is_valid() {
            op.dialect = dialect;
        }
    }

    pub fn add_flags(&mut self, flags: OpFlags) {
        self.conv.module.op_mut(self.id).flags |= flags;
    }

    /// Gives dialect converters read/write access to the finished op and its module (e.g. to
    /// derive and stamp per-instruction/block `OpFlags` once at conversion time).
    pub(crate) fn with_module_mut<R>(
        &mut self,
        f: impl FnOnce(&Context, &mut crate::parser::ir::module::Module, OpId) -> R,
    ) -> R {
        f(self.conv.ctx, &mut self.conv.module, self.id)
    }

    /// The symbol this op defines (reported at the op if another symbol of the same table has
    /// the name).
    pub fn set_sym_name(&mut self, name: &str) {
        let at = self.at;
        self.set_sym_name_at(name, at);
    }

    /// Like [`Self::set_sym_name`], pointing diagnostics at `at` (the name's token).
    pub fn set_sym_name_at(&mut self, name: &str, at: TokenIndex) {
        let name = self.conv.module.intern_ident(name);
        let op = self.conv.module.op_mut(self.id);
        op.sym_name = name;
        op.flags |= OpFlags::SYMBOL;
        self.conv.record_symbol_def(self.id, name, at);
    }

    /// Dialect-owned data for the op.
    pub fn set_payload(&mut self, payload: crate::parser::ir::dialect::ids::DialectPayload) {
        self.conv.module.op_mut(self.id).payload = payload;
    }

    /// Resolves a `ValueUse` node and adds it as the next operand. `expected` is the type this
    /// operand must have; an operand not yet defined takes it as its type.
    pub fn operand(&mut self, node: NodeId, expected: Option<TypeId>) -> ValueId {
        let index = self.conv.module.op(self.id).operands.len();
        let name = self.conv.module.get_string(self.name);
        let used = self.conv.use_value(node, name, index, expected);
        self.conv.module.op_mut(self.id).operands.push(used);
        used.value
    }

    /// Every `ValueUse` in `list` (an `OperandList`), as operands.
    pub fn operands(&mut self, list: NodeId, expected: Option<TypeId>) -> Vec<ValueId> {
        let uses: smallvec::SmallVec<[NodeId; 4]> = self
            .conv
            .child_nodes(list)
            .into_iter()
            .filter(|&n| self.conv.kind(n) == NodeKind::ValueUse)
            .collect();
        uses.into_iter()
            .map(|n| self.operand(n, expected))
            .collect()
    }

    /// A `Successor` node (`^bb1(%x : i32)`) as the next successor. False if its block is
    /// unknown (reported).
    pub fn successor(&mut self, node: NodeId) -> bool {
        let name = self.conv.module.get_string(self.name);
        match self.conv.successor(node, name) {
            Some(s) => {
                self.conv.module.op_mut(self.id).successors.push(s);
                true
            }
            None => false,
        }
    }

    /// A `Region` node as the next region.
    pub fn region(&mut self, node: NodeId) -> crate::parser::ir::ids::RegionId {
        self.region_with(node, RegionKind::SsaCfg, &[])
    }

    /// A `Region` node of `kind`, whose entry block starts with `entry_args` (name, type), such
    /// as an induction variable.
    pub fn region_with(
        &mut self,
        node: NodeId,
        kind: RegionKind,
        entry_args: &[(String, TypeId)],
    ) -> crate::parser::ir::ids::RegionId {
        let region = self.conv.region_with(node, self.id, kind, entry_args);
        self.conv.module.op_mut(self.id).regions.push(region);
        region
    }

    /// Makes sure every block of `region` ends in a terminator, adding an operand-less op called
    /// `terminator` (of this op's dialect) to a block that does not: `scf.for` regions that omit
    /// their `scf.yield`. An empty region gets a block first.
    pub fn ensure_terminator(
        &mut self,
        region: crate::parser::ir::ids::RegionId,
        terminator: &str,
    ) {
        use crate::parser::ir::{flags::OpFlags, ids::BlockId, op::Block};
        let module = &mut self.conv.module;
        if module.region(region).blocks.is_empty() {
            let label = module.intern_ident("bb0");
            let block = module.add_block(Block {
                label,
                label_span: TokenSpanIndex::INVALID,
                args: Default::default(),
                head: OpId::INVALID,
                tail: OpId::INVALID,
                preds: vec![],
                attrs: AttrId::INVALID,
                parent: region,
            });
            module.region_mut(region).blocks.push(block);
        }
        let dialect_id = module.op(self.id).dialect;
        let flags = module
            .resolve_dialect(self.conv.ctx, dialect_id)
            .map(|d| d.op_flags(terminator))
            .unwrap_or_default();
        let blocks: Vec<BlockId> = module.region(region).blocks.to_vec();
        for block in blocks {
            let tail = module.block_tail(block);
            let terminated = tail.is_valid() && module.op(tail).flags.contains(OpFlags::TERMINATOR);
            if terminated {
                continue;
            }
            let mut op = Op::new(module.intern_string(terminator));
            op.op_id = crate::parser::ir::dialect::op_id::DialectOpId::from_name(terminator);
            op.dialect = dialect_id;
            op.flags = flags;
            op.parent = block;
            op.name_span = module.op(self.id).name_span;
            let id = module.add_op(op);
            module.append_op(block, id);
            // the end of a forall holds the slices its iterations write: none here, but MLIR wants the (empty) region
            if terminator == "scf.forall.in_parallel" {
                use crate::parser::ir::op::{Region, RegionKind};
                let inner = module.add_region(Region {
                    blocks: Default::default(),
                    // (no terminator: the ops it holds write slices)
                    kind: RegionKind::Graph,
                    parent: id,
                    params: Vec::new(),
                    ret_span: TokenSpanIndex::INVALID,
                });
                let label = module.intern_ident("bb0");
                let empty = module.add_block(Block {
                    label,
                    label_span: TokenSpanIndex::INVALID,
                    args: Default::default(),
                    head: OpId::INVALID,
                    tail: OpId::INVALID,
                    preds: vec![],
                    attrs: AttrId::INVALID,
                    parent: inner,
                });
                module.region_mut(inner).blocks.push(empty);
                module.op_mut(id).regions.push(inner);
            }
        }
    }

    /// The attribute a `{ … }`, `[ … ]` or value node stands for.
    /// [`Self::ensure_terminator`] for a region whose end, when written without a terminator, gives what its last op gives (`vector.mask`): the `terminator`
    /// that is added takes the results of the op before it as its operands.
    pub fn ensure_terminator_yielding_last(&mut self, region: crate::parser::ir::ids::RegionId, terminator: &str) {
        use crate::parser::ir::{flags::OpFlags, ids::BlockId, op::Use};
        let blocks: Vec<BlockId> = self.conv.module.region(region).blocks.to_vec();
        let had: Vec<bool> = blocks
            .iter()
            .map(|&b| {
                let tail = self.conv.module.block_tail(b);
                tail.is_valid() && self.conv.module.op(tail).flags.contains(OpFlags::TERMINATOR)
            })
            .collect();
        self.ensure_terminator(region, terminator);
        let blocks: Vec<BlockId> = self.conv.module.region(region).blocks.to_vec();
        for (block, terminated) in blocks.into_iter().zip(had) {
            if terminated {
                continue;
            }
            let end = self.conv.module.block_tail(block);
            let before = self.conv.module.op(end).prev;
            if !before.is_valid() {
                continue;
            }
            let values: Vec<_> = self.conv.module.op(before).results.iter().map(|(v, _)| *v).collect();
            self.conv.module.op_mut(end).operands = values.into_iter().map(|value| Use { value, span: TokenSpanIndex::INVALID }).collect();
        }
    }

    pub fn attr_node_id(&mut self, node: NodeId) -> AttrId {
        self.conv.attr_node(node)
    }

    /// Merges the entries of an `AttrDict` node into the op's attributes (later wins).
    pub fn attrs_from(&mut self, dict: NodeId) {
        let id = self.conv.attr_node(dict);
        if let Some(AttrValue::Dict(items, _)) = self.conv.ctx.get_attr(id) {
            if !items.is_empty() {
                let current = self.conv.module.op(self.id).attrs;
                let merged = self.conv.ctx.attr_dict_with(current, items);
                self.conv.module.op_mut(self.id).attrs = merged;
            }
        }
    }

    /// Sets one attribute of the op.
    pub fn set_attr(&mut self, key: &str, value: AttrId) {
        let key = self.conv.module.attr_key(key);
        self.set_attr_key(key, value);
    }

    fn set_attr_key(&mut self, key: dark_lang_common::value_store::StringLiteralId, value: AttrId) {
        self.set_attr_key_on(self.id, key, value);
    }

    /// Sets several attributes of the op being converted in one step: one dictionary is made, not
    /// one per attribute.
    pub fn set_attrs(&mut self, set: &[(&str, AttrId)]) {
        let keys: smallvec::SmallVec<[_; 4]> = set
            .iter()
            .map(|&(name, value)| (self.conv.module.attr_key(name), value))
            .collect();
        let current = self.conv.module.op(self.id).attrs;
        let dict = self.conv.ctx.attr_dict_with(current, &keys);
        self.conv.module.op_mut(self.id).attrs = dict;
    }

    fn set_attr_key_on(
        &mut self,
        op: OpId,
        key: dark_lang_common::value_store::StringLiteralId,
        value: AttrId,
    ) {
        let current = self.conv.module.op(op).attrs;
        let mut entries = match self.conv.ctx.get_attr(current).cloned() {
            Some(AttrValue::Dict(items, _)) => items,
            _ => Vec::new(),
        };
        match entries.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => entries.push((key, value)),
        }
        let dict = self
            .conv
            .ctx
            .intern_attr(AttrValue::Dict(entries, TokenSpanIndex::INVALID));
        self.conv.module.op_mut(op).attrs = dict;
    }

    // MARK: Bodies that are not `Region` nodes (an asm body)

    /// A region of `kind` with one empty block, for syntax that is not a `Region` node. Ops are
    /// added to the block with [`Self::child_op`].
    pub fn new_block_region(&mut self, kind: RegionKind) -> crate::parser::ir::ids::BlockId {
        use crate::parser::ir::op::{Block, Region};
        let module = &mut self.conv.module;
        let region = module.add_region(Region {
            blocks: Default::default(),
            kind,
            parent: self.id,
            params: vec![],
            ret_span: TokenSpanIndex::INVALID,
        });
        let label = module.intern_ident("bb0");
        let block = module.add_block(Block {
            label,
            label_span: TokenSpanIndex::INVALID,
            args: Default::default(),
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: vec![],
            attrs: AttrId::INVALID,
            parent: region,
        });
        module.region_mut(region).blocks.push(block);
        module.op_mut(self.id).regions.push(region);
        block
    }

    /// A new op called `name`, of this op's dialect, at the end of `block`; `at` is the token
    /// diagnostics point at.
    pub fn child_op(
        &mut self,
        block: crate::parser::ir::ids::BlockId,
        name: &str,
        at: TokenIndex,
    ) -> OpId {
        let module = &mut self.conv.module;
        let dialect_id = module.op(self.id).dialect;
        let flags = module
            .resolve_dialect(self.conv.ctx, dialect_id)
            .map(|d| d.op_flags(name))
            .unwrap_or_default();
        let mut op = Op::new(module.intern_string(name));
        op.op_id = crate::parser::ir::dialect::op_id::DialectOpId::from_name(name);
        op.dialect = dialect_id;
        op.flags = flags;
        op.parent = block;
        op.name_span = if self.conv.foreign.is_some() {
            crate::parser::ir::loc::TokenSpanIndex::INVALID
        } else {
            module.intern_token_span(TokenSpan::new(at, 1))
        };
        let id = module.add_op(op);
        module.append_op(block, id);
        id
    }

    /// Sets attribute `key` of `op` (an op made with [`Self::child_op`]).
    pub fn set_attr_on(&mut self, op: OpId, key: &str, value: AttrId) {
        let key = self.conv.module.attr_key(key);
        self.set_attr_key_on(op, key, value);
    }

    /// Dialect-owned data for `op`.
    pub fn set_payload_on(
        &mut self,
        op: OpId,
        payload: crate::parser::ir::dialect::ids::DialectPayload,
    ) {
        self.conv.module.op_mut(op).payload = payload;
    }

    /// Stores the operand list of an asm instruction beside the module and returns the payload
    /// that refers to it (see `Module::asm_operands`).
    pub fn store_asm_operands(
        &mut self,
        operands: Vec<crate::parser::ir::operands::AsmOperand>,
    ) -> crate::parser::ir::dialect::ids::DialectPayload {
        let id = self.conv.module.add_asm_operands(operands);
        crate::parser::ir::dialect::ids::DialectPayload::from_u32s(id.value() as u32, 0)
    }

    /// An identifier for a source spelling (a register, a mnemonic).
    pub fn ident(&self, text: &str) -> dark_lang_common::value_store::IdentifierId {
        self.conv.module.intern_ident(text)
    }

    /// The integer of an `IntLiteral` token.
    pub fn int_literal(&self, token: TokenIndex) -> dark_lang_common::value_store::IntId {
        self.conv.buf.get_int_literal(token)
    }

    /// The float of a `RealLiteral` token.
    pub fn real_literal(&self, token: TokenIndex) -> dark_lang_common::value_store::RealId {
        self.conv.buf.get_real_literal(token)
    }

    pub fn token_kind(&self, token: TokenIndex) -> crate::lexer::Tok {
        self.conv.buf.get_kind(token)
    }

    /// Defines the op's results from its `ResultBindList` (`%r =`, `%a, %b =`, `%r:2 =`), with
    /// `types` in order. Call once, after operands and regions: the results are not visible
    /// inside the op's own regions. A mismatch between names and types is reported.
    pub fn results(&mut self, types: &[TypeId]) {
        self.results_done = true;
        let name = self.conv.module.get_string(self.name);
        self.conv
            .define_results_for(self.node, self.id, name, types, true, self.loc);
    }

    // MARK: Diagnostics

    /// Reports `diag` at `at`. A report at the op's own position (`cx.at()`) marks the whole
    /// name of the op.
    pub fn error(&mut self, at: impl Into<Where>, diag: impl IntoDiag) {
        let at = self.widen(at.into());
        self.conv.error(at, diag);
    }

    pub fn unsupported(&mut self, at: impl Into<Where>, what: &str) {
        let at = self.widen(at.into());
        self.conv.unsupported(at, what);
    }

    /// [`Self::error`] with notes on other tokens (`(token, message)`) and suggested edits.
    pub fn error_enriched(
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
        let at = self.widen(at.into());
        self.conv.error_enriched(at, diag, notes, fixes);
    }

    /// An edit replacing the source text of `at` with `text`; `description` says what it does.
    pub fn replace_fix(
        &self,
        at: Where,
        text: &str,
        description: &str,
    ) -> dark_lang_diagnostics::basic::Fix {
        self.conv.replace_fix(at, text, description)
    }

    /// Remembers that the result types of the function whose body is `region` were written at
    /// `node`, so a mistake about them can point there (and offer to change them).
    pub fn set_results_site(&mut self, region: crate::parser::ir::ids::RegionId, node: NodeId) {
        let at = self.conv.loc(node);
        let span = self.conv.token_span(TokenSpan::from_toks(at.first, at.last));
        self.conv.module.region_mut(region).ret_span = span;
    }

    /// While the body of a function is converted, where its result types were written (`node`).
    pub fn enter_function_results(&mut self, node: Option<NodeId>) {
        let at = node.map(|n| self.conv.loc(n)).unwrap_or(Where {
            first: TokenIndex::INVALID,
            last: TokenIndex::INVALID,
        });
        self.conv.result_sites.push(at);
    }

    pub fn leave_function_results(&mut self) {
        self.conv.result_sites.pop();
    }

    /// Where the enclosing function's result types were written, if the source says.
    pub fn results_site(&self) -> Option<Where> {
        self.conv
            .result_sites
            .last()
            .copied()
            .filter(|w| w.first.is_valid())
    }

    /// The token a value was named at (`%s` where it is defined), if it was written.
    pub fn value_site(&self, value: ValueId) -> Option<Where> {
        let module = &self.conv.module;
        let v = module.value(value);
        let span = match v.def {
            _ if v.name_span.is_valid() => v.name_span,
            crate::parser::ir::value::ValueDef::OpResult { op } => module.ops.get(op)?.name_span,
            _ => return None,
        };
        if !span.is_valid() {
            return None;
        }
        let tokens = module.get_token_span(span);
        Some(Where {
            first: tokens.start_index(),
            last: tokens.end_index(),
        })
    }

    /// The name of a value as written (`%s`), or `this value`.
    pub fn value_name(&self, value: ValueId) -> String {
        let v = self.conv.module.value(value);
        if v.name.is_valid() {
            format!("%{}", self.conv.module.get_ident(v.name))
        } else {
            "this value".to_owned()
        }
    }

    /// Reports `diag` on all the tokens of `node`.
    pub fn error_node(&mut self, node: NodeId, diag: impl IntoDiag) {
        let at = self.conv.loc(node);
        self.conv.error(at, diag);
    }

    fn widen(&self, at: Where) -> Where {
        if at.first == self.at && at.last == self.at {
            self.loc
        } else {
            at
        }
    }

    /// All the tokens of a node, for a diagnostic that marks the whole construct.
    pub fn loc_of(&self, node: NodeId) -> Where {
        self.conv.loc(node)
    }

    /// The first token of any node.
    pub fn at_node(&self, node: NodeId) -> TokenIndex {
        self.conv.at(node)
    }

    #[doc(hidden)]
    pub fn _lifetime(&self) -> std::marker::PhantomData<&'a ()> {
        std::marker::PhantomData
    }
}
