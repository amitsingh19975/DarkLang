//! CST → IR.
//!
//! One structural walk of the lossless `Cst` that fills the `Module` arenas. It
//! is deliberately shallow: names are *not* resolved here. An operand becomes an
//! `Ssa` pointing at a name-keyed `Value` whose `def` may still be `Undefined`;
//! type/attr aliases stay `Named`/`Generic` candidates. A later resolution pass
//! links defs (E054), applies alias-high priority, and infers types. The only
//! diagnostic we own is the one that is a pure structural fact — a value bound
//! twice in the same region (E053).

use std::borrow::Cow;

use std::sync::Arc;

use ahash::AHashMap;
use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex},
    value_store::{IdentifierId, Radix, StringLiteralId},
};
use dark_lang_diagnostics::{
    code_registry::DiagnosticCodeRegistry,
    consumer::Consumer,
    diag_msg,
    emitter::Emitter,
    errors::diganostic_error::{
        ConstQualifierPosition, DuplicateAggregateField, DuplicateSsaDefinition,
    },
};
use smallvec::SmallVec;

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        dialect::ParseContext,
        dialect_reg::{ArcDialect, DialectId, DialectRegistry},
        ir::{
            alias::{Alias, AliasKind, AliasValue},
            attr::{AttrKey, AttrValue},
            context::Context,
            func::{FuncFlags, FuncInfo, Visibility},
            ids::{AttrId, BlockId, FuncId, OpId, RegionId, TypeId, ValueId},
            loc::{Loc, TokenSpan, TokenSpanIndex},
            module::Module,
            op::{Block, Op, OpDetail, Param, Region, RegionKind},
            operand::Operand,
            types::{
                AggregateField, AggregateKind, Dim, FloatKind, Type, TypeArg, TypeParam,
                TypeParamKind, TypeSig, VecDim,
            },
            value::{Value, ValueDef},
        },
        op_flags::OpFlags,
    },
};

use super::{
    Cst, CstChild, CstNode, NodeId, TokenizedBuffer,
    kind::{NodeKind, OpKind},
};

/// What a dialect [`IrLowering`] produced for a node — the variant matches the
/// `ParseContext` it was called with.
pub enum Lowered {
    /// An op, fully lowered into the pre-allocated slot `cx.op()`.
    Op,
    Type(TypeId),
    Attr(AttrValue),
    Alias(AliasValue),
}

/// A dialect's own CST→IR lowering, overriding the generic converter for the
/// nodes it owns. Reached through
/// [`IrDialect::as_ir_lowering`](crate::parser::dialect::IrDialect::as_ir_lowering) —
/// the IR-side twin of [`IrCstParser`](super::dialect::IrCstParser), and like it a
/// single `ctx`-keyed entry point.
pub trait IrLowering {
    /// Lower one dialect-owned node. `ctx` says what is being lowered — and hence
    /// which [`Lowered`] variant to return:
    ///
    /// - `ModuleItem` / `Op` → fill the pre-allocated op at [`cx.op()`](Converter::op),
    ///   return [`Lowered::Op`].
    /// - `TypeInner` → [`Lowered::Type`].
    /// - `AttrValue` → [`Lowered::Attr`].
    /// - `TypeAlias` / `AttrAlias` → [`Lowered::Alias`].
    ///
    /// `None` (or a mismatched variant) falls back to the generic conversion, as
    /// if the hook were absent.
    fn to_ir(&self, cx: &mut Converter<'_>, node: NodeId, ctx: ParseContext) -> Option<Lowered>;
}

pub struct Converter<'a> {
    ctx: &'a Context,
    cst: &'a Cst,
    module: Module,

    /// SSA names in scope. One frame per *isolated* region (the module root, a
    /// `func.def` body, a nested `module`); ordinary regions and blocks share
    /// their enclosing frame, since SSA names are unique function-wide.
    scope: Vec<AHashMap<IdentifierId, ValueId>>,
    alias_owner: Vec<OpId>,

    /// The op slot a lowering hook fills, in op context (`cx.op()`).
    cur_op: OpId,

    /// Diagnostics against the owned `module.buf`. A raw pointer because the
    /// emitter borrows the buffer the module also owns; set once in `convert`
    /// and never reassigned. Read through [`Self::emitter`].
    emitter: *const Emitter<'a, TokenIndex>,

    /// One-shot flag set immediately before converting a *parameter's* declared
    /// type, so `convert_type` knows a top-level `!const` qualifier is legal
    /// there. `convert_type` takes it on entry, so it never leaks into nested
    /// type args or any non-parameter position.
    param_type_root: bool,
}

pub fn convert(
    cst: &Cst,
    buf: TokenizedBuffer,
    ctx: &Context,
    reg: DialectRegistry,
    consumer: &Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
) -> Module {
    let module = Module::new(buf, reg);
    let root = module.root;
    let mut c = Converter {
        ctx,
        cst,
        module,
        scope: vec![AHashMap::new()],
        alias_owner: vec![root],
        cur_op: OpId::INVALID,
        emitter: std::ptr::null(),
        param_type_root: false,
    };

    // The emitter borrows `module.buf`, which the module owns. This is sound:
    // `buf` is never mutated during conversion and its token data has a stable
    // address, so the shared borrow never aliases a live `&mut`.
    let conv = TokenDiagnosticConverter::new(unsafe { &*std::ptr::addr_of!(c.module.buf) });
    let emitter = Emitter::with_registry(consumer, &conv, codes);
    c.emitter = &emitter;

    c.convert_module(cst.root);
    c.module
}

// MARK: Lowering API — the surface an `IrLowering` hook drives through `cx`.
impl<'a> Converter<'a> {
    pub fn module(&self) -> &Module {
        &self.module
    }
    pub fn module_mut(&mut self) -> &mut Module {
        &mut self.module
    }
    pub fn ctx(&self) -> &Context {
        self.ctx
    }

    /// The diagnostics emitter — available to `IrLowering` hooks that report.
    pub fn emitter(&self) -> &Emitter<'a, TokenIndex> {
        // Set once in `convert` before any conversion runs; never null in use.
        unsafe { &*self.emitter }
    }

    /// The pre-allocated op an `IrLowering` fills in op context. Only meaningful
    /// while a `to_ir(.., Op | ModuleItem)` call is in flight.
    pub fn op(&self) -> OpId {
        self.cur_op
    }

    /// Kind of a CST node.
    pub fn node_kind(&self, node: NodeId) -> NodeKind {
        self.kind(node)
    }
    /// The node children of `node` (tokens skipped).
    pub fn child_node_ids(&self, node: NodeId) -> Vec<NodeId> {
        self.child_nodes(node).collect()
    }
    /// Lower one operand node (`%v` / `@g` / `!T` / literal / `^bb`).
    pub fn lower_operand(&mut self, node: NodeId) -> Operand {
        self.convert_operand(node)
    }
    /// Intern the type of a type node.
    pub fn lower_type(&mut self, node: NodeId) -> TypeId {
        self.convert_type(node)
    }
    /// Convert an attribute-dictionary node.
    pub fn lower_attrs(&mut self, node: NodeId) -> AttrId {
        self.convert_attr(node)
    }
    /// Convert a `: ...` type-signature node.
    pub fn lower_type_sig(&mut self, node: NodeId) -> TypeSig {
        let token = self.node_span(node);
        let outputs = self.type_sig_output_spans(node);
        if self.cur_op.is_valid() {
            self.record_output_type_spans(self.cur_op, &outputs);
            let op = self.module.op_mut(self.cur_op);
            op.type_sig_token = token;
            op.output_type_tokens = outputs;
        }
        self.convert_type_sig(node)
    }
    /// Convert a region node under `parent_op`.
    pub fn lower_region(&mut self, node: NodeId, parent_op: OpId, kind: RegionKind) -> RegionId {
        self.convert_region(node, parent_op, kind)
    }
}

// MARK: Module / items
impl<'a> Converter<'a> {
    fn convert_module(&mut self, root: NodeId) {
        let block = self.module.module_block();
        self.convert_items(root, block);
    }

    /// Convert the direct children of a module-like node into `block`.
    fn convert_items(&mut self, node: NodeId, block: BlockId) {
        for c in self.child_nodes(node).collect::<Vec<_>>() {
            match self.kind(c) {
                NodeKind::AttrAlias | NodeKind::TypeAlias => self.convert_alias(c),
                NodeKind::Moduel => self.convert_nested_module(c, block),
                NodeKind::Op => {
                    let op = self.convert_op(c, block, ParseContext::ModuleItem);
                    self.module.append_op(block, op);
                }
                _ => {} // error nodes — the parser already reported them
            }
        }
    }

    /// `module @name { ... }` — a real op with its own symbol table and Graph
    /// body block. Items go into that block, in a fresh isolated scope.
    fn convert_nested_module(&mut self, node: NodeId, parent: BlockId) {
        let sym = self
            .child_of_kind(node, NodeKind::GlobalRef)
            .map(|n| self.global_name(n))
            .unwrap_or(IdentifierId::INVALID);

        let op_name = self.module.intern_string("builtin.module");
        let op_id = self.module.add_op(Op::new(op_name));
        let src = self.node_span(node);
        {
            let op = self.module.op_mut(op_id);
            op.flags = OpFlags::ISOLATED_FROM_ABOVE | OpFlags::SYMBOL_TABLE | OpFlags::SYMBOL;
            op.sym_name = sym;
            op.parent = parent;
            op.src_token = src;
        }

        let region = self.module.add_region(Region {
            blocks: Vec::new(),
            kind: RegionKind::Graph,
            parent: op_id,
            params: Vec::new(),
            ret: Vec::new(),
        });
        let label = self.module.intern_ident("<module>");
        let block = self.module.add_block(Block {
            label,
            label_token: TokenSpanIndex::INVALID,
            args: Vec::new(),
            first: OpId::INVALID,
            last: OpId::INVALID,
            preds: Vec::new(),
            attrs: AttrId::INVALID,
            parent: region,
        });
        self.module.region_mut(region).blocks.push(block);
        self.module.op_mut(op_id).regions.push(region);
        self.module.append_op(parent, op_id);

        self.scope.push(AHashMap::new());
        self.alias_owner.push(op_id);
        self.convert_items(node, block);
        self.alias_owner.pop();
        self.scope.pop();
    }
}

// MARK: Op
impl<'a> Converter<'a> {
    fn convert_op(&mut self, node: NodeId, parent: BlockId, ctx: ParseContext) -> OpId {
        let name = op_name_of(self.cst.node(node));
        let dialect = self.dialect_id_of(node);
        let flags = self.cst.node(node).op_flags;

        let op_id = self.module.add_op(Op::new(name));
        let src = self.node_span(node);
        let op_name_token = {
            let node = self.cst.node(node);
            self.span(node.op_name_token, node.op_name_last_token)
        };
        {
            let op = self.module.op_mut(op_id);
            op.dialect = dialect;
            op.flags = flags;
            op.parent = parent;
            op.src_token = src;
            op.op_name_token = op_name_token;
        }

        // A dialect may lower its own ops — if the hook is present and claims it,
        // we're done. Otherwise fall through to the built-in paths below.
        self.cur_op = op_id;
        if let Some(d) = self.dialect_for(node) {
            if let Some(Lowered::Op) = d
                .as_ir_lowering()
                .and_then(|low| low.to_ir(self, node, ctx))
            {
                return op_id;
            }
        }

        // `func.def` isn't a generic op: its `@name` is a symbol (not an operand)
        // and it carries params + a body. Lower it on its own path.
        if self.is_func_def(name) {
            let fid = self.convert_func(node, op_id);
            let sym = self.module.func(fid).name;
            let op = self.module.op_mut(op_id);
            op.detail = OpDetail::Func(fid);
            op.sym_name = sym;
            return op_id;
        }

        // `func.closure (%p: !T) -> !R { body }` — params and the return type
        // belong to its `Callable` region, not the operand list.
        if self.region_kind(name) == RegionKind::Callable {
            self.convert_closure(node, op_id);
            return op_id;
        }

        let region_kind = self.region_kind(name);
        let mut operands = Vec::new();
        let mut operand_spans = Vec::new();
        let mut results = Vec::new();
        let mut regions = Vec::new();

        for c in self.child_nodes(node).collect::<Vec<_>>() {
            match self.kind(c) {
                NodeKind::ResultBindList => {
                    for (i, r) in self
                        .child_nodes(c)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .enumerate()
                    {
                        let vid = self.new_value(
                            r,
                            ValueDef::OpResult {
                                op: op_id,
                                index: i as u32,
                            },
                        );
                        results.push(vid);
                    }
                }
                NodeKind::ValueId
                | NodeKind::GlobalRef
                | NodeKind::Literal
                | NodeKind::BlockRef
                | NodeKind::Type
                | NodeKind::ArithPredicate => {
                    let span = self.node_span(c);
                    operands.push(self.convert_operand(c));
                    operand_spans.push(span);
                }
                NodeKind::OperandList => {
                    for item in self.child_nodes(c).collect::<Vec<_>>() {
                        let span = self.node_span(item);
                        operands.push(self.convert_operand(item));
                        operand_spans.push(span);
                    }
                }
                NodeKind::TypeSign | NodeKind::CastTypeSig => {
                    let sig = self.convert_type_sig(c);
                    let token = self.node_span(c);
                    let outputs = self.type_sig_output_spans(c);
                    self.record_output_type_spans(op_id, &outputs);
                    let op = self.module.op_mut(op_id);
                    op.type_sig = Some(sig);
                    op.type_sig_token = token;
                    op.output_type_tokens = outputs;
                }
                NodeKind::AttrDict => {
                    let attrs = self.convert_attr(c);
                    self.module.op_mut(op_id).attrs = attrs;
                }
                NodeKind::LocAnnot => {
                    let loc = self.convert_loc(c);
                    self.module.op_mut(op_id).loc = Some(loc);
                }
                NodeKind::Region => {
                    let r = self.convert_region(c, op_id, region_kind);
                    regions.push(r);
                }
                _ => {}
            }
        }

        let op = self.module.op_mut(op_id);
        op.operands = operands;
        op.operand_spans = operand_spans;
        op.results = results;
        op.regions = regions;
        op_id
    }

    fn convert_operand(&mut self, node: NodeId) -> Operand {
        match self.kind(node) {
            NodeKind::ValueId => Operand::Ssa(self.use_value(node)),
            NodeKind::GlobalRef => Operand::Global(self.global_path(node)),
            NodeKind::Literal => self.convert_literal(node),
            NodeKind::BlockRef => self.convert_block_ref(node),
            NodeKind::Type => Operand::TypeVal(self.convert_type(node)),
            NodeKind::ArithPredicate => Operand::SymImm(self.ident(self.first_tok(node))),
            _ => Operand::Ssa(ValueId::INVALID), // parser already reported the error
        }
    }

    fn convert_literal(&self, node: NodeId) -> Operand {
        // A `Literal` is `[sign]? value`; the value is the last token.
        let tok = self.last_tok(node);
        let neg = self.tok_kind(self.first_tok(node)) == IrTokenKind::Minus;
        let buf = &self.module.buf;
        match self.tok_kind(tok) {
            IrTokenKind::IntLiteral => Operand::IntLit {
                id: buf.get_int_literal(tok),
                ty: TypeId::INVALID,
                radix: match buf.get_token_text(tok).as_ref() {
                    text if text.starts_with("0x") || text.starts_with("0X") => Radix::Hexadecimal,
                    text if text.starts_with("0b") || text.starts_with("0B") => Radix::Binary,
                    text if text.starts_with("0o") || text.starts_with("0O") => Radix::Octal,
                    _ => Radix::Decimal,
                },
                neg,
            },
            IrTokenKind::FloatLiteral => Operand::RealLit {
                id: buf.get_real_literal(tok),
                ty: TypeId::INVALID,
                neg,
            },
            IrTokenKind::TrueBoolLiteral => Operand::BoolLit(true),
            IrTokenKind::FalseBoolLiteral => Operand::BoolLit(false),
            _ => Operand::StrLit(buf.get_string_literal(tok)),
        }
    }

    fn convert_block_ref(&mut self, node: NodeId) -> Operand {
        let label = self.ident(TokenIndex::new(self.first_tok(node).value() + 1)); // after `^`
        let arg_nodes: Vec<NodeId> = self
            .child_nodes(node)
            .filter(|&c| self.kind(c) == NodeKind::ValueId)
            .collect();

        let mut args = Vec::with_capacity(arg_nodes.len());
        let mut arg_spans = Vec::with_capacity(arg_nodes.len());
        for v in arg_nodes {
            let span = self.node_span(v);
            args.push(Operand::Ssa(self.use_value(v)));
            arg_spans.push(span);
        }
        Operand::BlockRef {
            label,
            args,
            arg_spans,
        }
    }
}

// MARK: Values (name-dedup only; resolution is a later pass)
impl<'a> Converter<'a> {
    /// A definition site (`%r =`, block arg, param). If a use in this frame got
    /// there first it left an `Undefined` placeholder — patch that in place so
    /// operands already pointing at it stay valid. A second *real* def of the
    /// same name is a duplicate (E053).
    fn new_value(&mut self, vnode: NodeId, def: ValueDef) -> ValueId {
        let name = self.value_name(vnode);
        let def_span = self.node_span(vnode);

        if let Some(&existing) = self.scope.last().unwrap().get(&name) {
            if matches!(self.module.value(existing).def, ValueDef::Undefined) {
                let v = self.module.value_mut(existing);
                v.def = def;
                v.name_token = def_span;
                return existing;
            }
            let first = self.def_token(existing);
            self.emit_duplicate_ssa(name, self.first_tok(vnode), first);
        }

        let vid = self.module.add_value(Value {
            ty: TypeId::INVALID,
            def,
            name,
            name_token: def_span,
            ty_token: TokenSpanIndex::INVALID,
        });
        self.scope.last_mut().unwrap().insert(name, vid);
        vid
    }

    /// A use site. Deduped by name into one `Value`; an as-yet-unseen name gets
    /// an `Undefined` placeholder for the resolution pass to fill (or verify to
    /// report as E054).
    fn use_value(&mut self, vnode: NodeId) -> ValueId {
        let name = self.value_name(vnode);
        if let Some(&vid) = self.scope.last().unwrap().get(&name) {
            return vid;
        }
        let span = self.node_span(vnode);
        let vid = self.module.add_value(Value {
            ty: TypeId::INVALID,
            def: ValueDef::Undefined,
            name,
            name_token: span,
            ty_token: TokenSpanIndex::INVALID,
        });
        self.scope.last_mut().unwrap().insert(name, vid);
        vid
    }

    /// `%x` bound twice in one region → E053, with a "first defined here" note
    /// and a rename hint.
    fn emit_duplicate_ssa(&self, name: IdentifierId, redef: TokenIndex, first: TokenIndex) {
        let text = self.module.get_ident(name);
        self.emitter()
            .error(redef, DuplicateSsaDefinition::diag(text))
            .set_primary_marker_len(1 + text.len()) // cover the `%`
            .group(|g| {
                g.note_at_loc(
                    first,
                    diag_msg!("first definition of " ident(format!("%{text}")) " is here"),
                )
            })
            .help(diag_msg!(
                "SSA names are unique within a region; rename one binding (e.g. "
                code(format!("%{text}1")) ")"
            ))
            .emit()
            .ok();
    }

    fn def_token(&self, v: ValueId) -> TokenIndex {
        self.module
            .get_token_span(self.module.value(v).name_token)
            .start_index()
    }
}

// MARK: Regions / blocks
impl<'a> Converter<'a> {
    fn convert_region(&mut self, node: NodeId, parent_op: OpId, kind: RegionKind) -> RegionId {
        let rid = self.module.add_region(Region {
            blocks: Vec::new(),
            kind,
            parent: parent_op,
            params: Vec::new(),
            ret: Vec::new(),
        });
        for b in self
            .child_nodes(node)
            .filter(|&c| self.kind(c) == NodeKind::Block)
            .collect::<Vec<_>>()
        {
            let bid = self.convert_block(b, rid);
            self.module.region_mut(rid).blocks.push(bid);
        }
        rid
    }

    fn convert_block(&mut self, node: NodeId, region: RegionId) -> BlockId {
        let bid = self.module.add_block(Block {
            label: IdentifierId::INVALID,
            label_token: TokenSpanIndex::INVALID,
            args: Vec::new(),
            first: OpId::INVALID,
            last: OpId::INVALID,
            preds: Vec::new(),
            attrs: AttrId::INVALID,
            parent: region,
        });

        for c in self.child_nodes(node).collect::<Vec<_>>() {
            match self.kind(c) {
                NodeKind::BlockLabel => {
                    let label = self.ident(TokenIndex::new(self.first_tok(c).value() + 1));
                    let lt = self.node_span(c);
                    let b = self.module.block_mut(bid);
                    b.label = label;
                    b.label_token = lt;
                }
                NodeKind::BlockArgList => {
                    let args = self.convert_block_args(c, bid);
                    self.module.block_mut(bid).args = args;
                }
                NodeKind::Op => {
                    let op = self.convert_op(c, bid, ParseContext::Op);
                    self.module.append_op(bid, op);
                }
                _ => {}
            }
        }
        bid
    }

    fn convert_block_args(&mut self, list: NodeId, block: BlockId) -> Vec<ValueId> {
        let args: Vec<NodeId> = self
            .child_nodes(list)
            .filter(|&c| self.kind(c) == NodeKind::BlockArg)
            .collect();

        args.into_iter()
            .enumerate()
            .map(|(i, arg)| {
                let ty_node = self.type_child(arg);
                let ty = ty_node
                    .map(|t| self.convert_type(t))
                    .unwrap_or(TypeId::INVALID);
                let ty_token = ty_node
                    .map(|node| self.node_span(node))
                    .unwrap_or(TokenSpanIndex::INVALID);
                let vid = match self.child_of_kind(arg, NodeKind::ValueId) {
                    Some(v) => self.new_value(
                        v,
                        ValueDef::BlockArg {
                            block,
                            index: i as u32,
                        },
                    ),
                    None => ValueId::INVALID,
                };
                if vid.is_valid() {
                    let value = self.module.value_mut(vid);
                    value.ty = ty;
                    value.ty_token = ty_token;
                }
                vid
            })
            .collect()
    }
}

// MARK: Functions
impl<'a> Converter<'a> {
    fn convert_func(&mut self, node: NodeId, op_id: OpId) -> FuncId {
        self.scope.push(AHashMap::new()); // isolated from the enclosing module

        let name_node = self.child_of_kind(node, NodeKind::GlobalRef);
        let name = name_node
            .map(|n| self.global_name(n))
            .unwrap_or_else(|| self.module.intern_ident("<unnamed>"));
        let name_token = name_node
            .map(|n| self.node_span(n))
            .unwrap_or(TokenSpanIndex::INVALID);
        let src_token = self.node_span(node);
        let visibility = self.func_visibility(node);
        let (attrs, flags) = self
            .child_of_kind(node, NodeKind::AttrDict)
            .map(|a| self.convert_func_attrs(a))
            .unwrap_or((AttrId::INVALID, FuncFlags::empty()));

        // Bare type children (outside the param list / body) are the `-> !Ret`s.
        let mut ret_ty = Vec::new();
        let mut ret_type_tokens = Vec::new();
        for c in self.child_nodes(node).collect::<Vec<_>>() {
            if self.kind(c).is_type() {
                let tok = self.node_span(c);
                ret_type_tokens.push(tok);
                ret_ty.push(self.convert_type(c));
            }
        }

        let mut info = FuncInfo::new_empty(name, attrs);
        info.flags = flags;
        info.visibility = visibility;
        info.src_token = src_token;
        info.name_token = name_token;
        info.ret_ty = ret_ty;
        info.ret_type_tokens = ret_type_tokens;
        let fid = self.module.add_func(info);
        self.module.func_mut(fid).op = op_id;

        let params = self.convert_params(node);
        self.module.func_mut(fid).params = params;

        if let Some(region) = self.child_of_kind(node, NodeKind::Region) {
            let body = self.convert_region(region, op_id, RegionKind::SsaCfg);
            self.module.func_mut(fid).body = body;
            self.module.op_mut(op_id).regions.push(body);
        }

        self.scope.pop();
        fid
    }

    /// A function's attribute dict, with a bare `const` flag pulled out into
    /// `FuncFlags::CONST_EVAL` (there is no `#const` prefix syntax — const-eval
    /// rides the attribute list).
    fn convert_func_attrs(&mut self, dict: NodeId) -> (AttrId, FuncFlags) {
        let const_key = self.module.intern_ident("const");
        let mut flags = FuncFlags::empty();
        let mut entries: Vec<(AttrKey, AttrValue)> = Vec::new();

        for entry in self
            .child_nodes(dict)
            .filter(|&c| self.kind(c) == NodeKind::AttrEntry)
            .collect::<Vec<_>>()
        {
            let key = self.attr_key(entry);
            let value = self.child_of_kind(entry, NodeKind::AttrValue);
            if value.is_none() && matches!(key, AttrKey::Ident(id, _) if id == const_key) {
                flags |= FuncFlags::CONST_EVAL;
                continue;
            }
            let val = match value {
                Some(v) => self.convert_attr_value(v),
                None => AttrValue::Bool(true, self.node_span(entry)),
            };
            entries.push((key, val));
        }

        (self.ctx.intern_attr(entries.into_boxed_slice()), flags)
    }

    /// `%f = func.closure (%p: !T) -> !R { body }`. The result `%f` binds in the
    /// enclosing scope; the params, return type, and body live in the op's
    /// `Callable` region.
    fn convert_closure(&mut self, node: NodeId, op_id: OpId) {
        // Result / attrs / loc — enclosing scope.
        let mut results = Vec::new();
        for c in self.child_nodes(node).collect::<Vec<_>>() {
            match self.kind(c) {
                NodeKind::ResultBindList => {
                    for (i, r) in self
                        .child_nodes(c)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .enumerate()
                    {
                        results.push(self.new_value(
                            r,
                            ValueDef::OpResult {
                                op: op_id,
                                index: i as u32,
                            },
                        ));
                    }
                }
                NodeKind::AttrDict => {
                    let attrs = self.convert_attr(c);
                    self.module.op_mut(op_id).attrs = attrs;
                }
                NodeKind::LocAnnot => {
                    let loc = self.convert_loc(c);
                    self.module.op_mut(op_id).loc = Some(loc);
                }
                _ => {}
            }
        }
        self.module.op_mut(op_id).results = results;

        // Params + return + body — the region's own scope.
        self.scope.push(AHashMap::new());
        let params = self.convert_params(node);
        let ret: Vec<TypeId> = self
            .child_nodes(node)
            .filter(|&c| self.kind(c).is_type())
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| self.convert_type(t))
            .collect();
        if let Some(region) = self.child_of_kind(node, NodeKind::Region) {
            let rid = self.convert_region(region, op_id, RegionKind::Callable);
            {
                let r = self.module.region_mut(rid);
                r.params = params;
                r.ret = ret;
            }
            self.module.op_mut(op_id).regions.push(rid);
        }
        self.scope.pop();
    }

    fn convert_params(&mut self, func_node: NodeId) -> Vec<Param> {
        let Some(list) = self.child_of_kind(func_node, NodeKind::ParamList) else {
            return Vec::new();
        };
        let items: Vec<NodeId> = self
            .child_nodes(list)
            .filter(|&c| self.kind(c) == NodeKind::ParamItem)
            .collect();
        items
            .into_iter()
            .enumerate()
            .map(|(i, p)| self.convert_param(p, i))
            .collect()
    }

    fn convert_param(&mut self, node: NodeId, index: usize) -> Param {
        let vnode = self.child_of_kind(node, NodeKind::ValueId);
        let ty_node = self.type_child(node);

        let name = vnode
            .map(|v| self.value_name(v))
            .unwrap_or(IdentifierId::INVALID);
        let name_token = vnode
            .map(|v| self.node_span(v))
            .unwrap_or(TokenSpanIndex::INVALID);
        let ty_token = ty_node
            .map(|t| self.node_span(t))
            .unwrap_or(TokenSpanIndex::INVALID);
        let ty = ty_node
            .map(|t| {
                self.param_type_root = true;
                self.convert_type(t)
            })
            .unwrap_or(TypeId::INVALID);
        let attrs = self
            .child_of_kind(node, NodeKind::AttrDict)
            .map(|a| self.convert_attr(a))
            .unwrap_or(AttrId::INVALID);

        let value = match vnode {
            Some(v) => self.new_value(
                v,
                ValueDef::FuncParam {
                    index: index as u32,
                },
            ),
            None => ValueId::INVALID,
        };
        if value.is_valid() {
            let value = self.module.value_mut(value);
            value.ty = ty;
            value.ty_token = ty_token;
        }

        Param {
            value,
            ty,
            name,
            attrs,
            name_token,
            ty_token,
        }
    }

    fn func_visibility(&self, node: NodeId) -> Visibility {
        match self.child_of_kind(node, NodeKind::Visibility) {
            Some(v) => match self.tok_text(self.first_tok(v)).as_ref() {
                "private" => Visibility::Private,
                "nested" => Visibility::Nested,
                _ => Visibility::Public,
            },
            None => Visibility::Public,
        }
    }
}

// MARK: Types
impl<'a> Converter<'a> {
    fn convert_type(&mut self, node: NodeId) -> TypeId {
        // Consume the parameter-root flag up front so a top-level `!const` is
        // permitted only on this node; nested `convert_type` calls see `false`.
        let const_ok = std::mem::take(&mut self.param_type_root);
        if self.kind(node) == NodeKind::Type {
            let name = self.type_name(node);

            // A dialect that owns this type lowers it itself.
            if let Some(d) = self.dialect_by_name(&name, ParseContext::TypeInner) {
                if let Some(Lowered::Type(tid)) = d
                    .as_ir_lowering()
                    .and_then(|low| low.to_ir(self, node, ParseContext::TypeInner))
                {
                    return tid;
                }
            }

            // `struct.def { … }` / `union.def { … }` — the aggregate dialect
            // parses the field block; the core builds the structural type.
            if name == "struct.def" || name == "union.def" {
                return self.convert_aggregate(node, &name);
            }

            // `!const(T)` is a transparent, parameter-only qualifier — a bit on
            // the base type's id, not an interned type.
            if name == "const" {
                return self.convert_const_type(node, const_ok);
            }

            // Structural builtins (`!ptr`, `!array`, `!tuple`, etc.).
            if let Some(ty) = self.structural_type(node, &name) {
                return self.ctx.intern_type(ty);
            }

            let args = self.generic_args(node);
            let ty = match builtin_type(&name) {
                Some(t) => t,
                // A nominal / parametric type. Left un-canonicalised (e.g.
                // `!ptr<T>` stays `Generic("ptr", ..)`); the resolution pass
                // interns aliases and folds these into their structured form.
                None if args.is_empty() => Type::Named(self.module.intern_ident(&name)),
                None => Type::Generic(self.module.intern_ident(&name), args),
            };
            return self.ctx.intern_type(ty);
        }

        let ty = match self.kind(node) {
            NodeKind::FuncType => Type::FuncType(self.convert_fn_type(node)),
            NodeKind::ValueId => Type::TypeParam(self.value_name(node)), // `%N` as a type
            NodeKind::TypeCall => Type::Pending, // `!@Func(..)` — resolved later
            _ => Type::Poison,
        };
        self.ctx.intern_type(ty)
    }

    /// Build a `Type::Aggregate` from a `struct.def`/`union.def` field block (a
    /// `ParamList` of `ParamItem`s, each a field `Name` + type). Duplicate field
    /// names are reported (E061) with their source span.
    fn convert_aggregate(&mut self, node: NodeId, name: &str) -> TypeId {
        let kind = if name == "union.def" {
            AggregateKind::Union
        } else {
            AggregateKind::Struct
        };

        let mut fields = Vec::new();
        if let Some(list) = self.child_of_kind(node, NodeKind::ParamList) {
            let items: Vec<NodeId> = self
                .child_nodes(list)
                .filter(|&c| self.kind(c) == NodeKind::ParamItem)
                .collect();
            let mut seen: AHashMap<IdentifierId, TokenIndex> = AHashMap::new();
            for item in items {
                let name_node = self.child_of_kind(item, NodeKind::Name);
                let name_tok = name_node.map(|n| self.first_tok(n));
                let field_name = name_node
                    .map(|n| self.join_ident(self.first_tok(n), self.last_tok(n)))
                    .unwrap_or(IdentifierId::INVALID);
                let ty = self
                    .type_child(item)
                    .map(|t| self.convert_type(t))
                    .unwrap_or(TypeId::INVALID);

                if let (true, Some(redef)) = (field_name.is_valid(), name_tok) {
                    match seen.get(&field_name) {
                        Some(&first) => self.emit_duplicate_field(field_name, name, redef, first),
                        None => {
                            seen.insert(field_name, redef);
                        }
                    }
                }

                fields.push(AggregateField {
                    name: field_name,
                    ty,
                });
            }
        }

        self.ctx.intern_type(Type::Aggregate { kind, fields })
    }

    /// A field name declared twice in one aggregate → E061, with a note at the
    /// first declaration.
    fn emit_duplicate_field(
        &self,
        name: IdentifierId,
        agg: &str,
        redef: TokenIndex,
        first: TokenIndex,
    ) {
        let text = self.module.get_ident(name);
        self.emitter()
            .error(redef, DuplicateAggregateField::diag(text, agg))
            .set_primary_marker_len(text.len())
            .group(|g| {
                g.note_at_loc(
                    first,
                    diag_msg!("first declaration of " ident(text) " is here"),
                )
            })
            .emit()
            .ok();
    }

    /// Structural builtin type constructors. For shaped types, the first generic
    /// arg is the element type and the rest are extents (`int` → `Fixed`, `?` →
    /// `Dynamic`). Symbolic `%N` dims are not accepted — a dynamic extent's size
    /// comes from an op operand (MLIR route). Returns `None` for any other name
    /// (falls back to `builtin`/`Named`/`Generic`).
    /// `!const(T)` — a parameter-only qualifier encoded as a bit on the base
    /// type id ([`TypeId::with_const`]). Rejected (E093) anywhere but a
    /// parameter-root position; idempotent, so `const(const(x))` == `const(x)`.
    fn convert_const_type(&mut self, node: NodeId, allow_const: bool) -> TypeId {
        let Some(list) = self.child_of_kind(node, NodeKind::GenericArgList) else {
            return self.ctx.intern_type(Type::Poison);
        };
        let args = self.child_node_ids(list);
        let Some(&inner_node) = args.first() else {
            return self.ctx.intern_type(Type::Poison);
        };
        if !allow_const {
            let inner = self.convert_type(inner_node);
            let tok = self.first_tok(node);
            self.emitter()
                .error(tok, ConstQualifierPosition::diag())
                .emit()
                .ok();
            // Recover by dropping the transparent qualifier.
            return inner.base();
        }
        // A directly-nested `const` is still a parameter-root position, so
        // re-arm the flag before recursing; `with_const` is idempotent.
        self.param_type_root = true;
        self.convert_type(inner_node).with_const()
    }

    fn structural_type(&mut self, node: NodeId, name: &str) -> Option<Type> {
        if !matches!(
            name,
            "ptr" | "array" | "vec" | "memref" | "tensor" | "tuple" | "complex" | "opaque"
        ) {
            return None;
        }
        let Some(list) = self.child_of_kind(node, NodeKind::GenericArgList) else {
            return Some(Type::Poison);
        };
        let args = self.child_node_ids(list);
        if name == "ptr" || name == "complex" {
            let Some(&inner) = args.first() else {
                return Some(Type::Poison);
            };
            let inner = self.convert_type(inner);
            return Some(if name == "ptr" {
                Type::Ptr(inner)
            } else {
                Type::Complex(inner)
            });
        }

        if name == "tuple" {
            return Some(Type::Tuple(
                args.iter().map(|&arg| self.convert_type(arg)).collect(),
            ));
        }
        if name == "opaque" {
            let [namespace, data] = args.as_slice() else {
                return Some(Type::Poison);
            };
            let namespace = self.string_literal_type_arg(*namespace)?;
            let data = self.string_literal_type_arg(*data)?;
            return Some(Type::Opaque { namespace, data });
        }

        let Some((&elem_node, dim_nodes)) = args.split_first() else {
            return Some(Type::Poison);
        };
        let elem = self.convert_type(elem_node);

        Some(match name {
            "array" => {
                let dim = dim_nodes
                    .first()
                    .map_or(Dim::Dynamic, |&d| self.convert_dim(d));
                Type::Array(elem, dim)
            }
            "vec" => {
                let dim = dim_nodes
                    .first()
                    .map_or(VecDim::Fixed(0), |&d| self.convert_vec_dim(d));
                Type::Vec(elem, dim)
            }
            // Memory space attribute (`#{ ... }`) is not carried yet — dims only.
            "memref" => Type::Memref(elem, self.convert_dims(dim_nodes), AttrId::INVALID),
            _ => Type::Tensor(elem, self.convert_dims(dim_nodes)),
        })
    }

    fn string_literal_type_arg(&self, node: NodeId) -> Option<StringLiteralId> {
        let token = self.last_tok(node);
        (self.tok_kind(token) == IrTokenKind::StringLiteral)
            .then(|| self.module.buf.get_string_literal(token))
    }

    fn convert_dims(&self, nodes: &[NodeId]) -> Vec<Dim> {
        nodes
            .iter()
            .filter(|&&d| self.kind(d) != NodeKind::AttrValue) // skip memory-space attr
            .map(|&d| self.convert_dim(d))
            .collect()
    }

    /// A shape extent: an int literal → `Fixed`, a `%N` value → a symbolic
    /// `Param` (bound to a const alias parameter), `?` or anything else →
    /// `Dynamic`.
    fn convert_dim(&self, node: NodeId) -> Dim {
        if self.kind(node) == NodeKind::ValueId {
            return Dim::Param(self.value_name(node));
        }
        let tok = self.last_tok(node);
        if self.tok_kind(tok) == IrTokenKind::IntLiteral {
            let id = self.module.buf.get_int_literal(tok);
            Dim::Fixed(self.module.get_int(id).unwrap_or(0).max(0) as u64)
        } else {
            Dim::Dynamic
        }
    }

    fn convert_vec_dim(&self, node: NodeId) -> VecDim {
        // Scalable `[N]` needs its own grammar; only fixed extents for now.
        let tok = self.last_tok(node);
        if self.tok_kind(tok) == IrTokenKind::IntLiteral {
            let id = self.module.buf.get_int_literal(tok);
            VecDim::Fixed(self.module.get_int(id).unwrap_or(0).max(0) as u32)
        } else {
            VecDim::Fixed(0)
        }
    }

    /// The dotted head of a `Type` node: skip an optional `!`, then collect the
    /// name tokens up to the first `<`/`(` argument bracket.
    fn type_name(&self, node: NodeId) -> String {
        let mut i = self.first_tok(node).value();
        let last = self.last_tok(node).value();
        if self.tok_kind(TokenIndex::new(i)) == IrTokenKind::Bang {
            i += 1;
        }
        let mut s = String::new();
        while i <= last {
            let t = TokenIndex::new(i);
            match self.tok_kind(t) {
                IrTokenKind::Identifier | IrTokenKind::StringLiteral => {
                    s.push_str(&self.tok_text(t))
                }
                IrTokenKind::Dot => s.push('.'),
                _ => break,
            }
            i += 1;
        }
        s
    }

    fn generic_args(&mut self, node: NodeId) -> Vec<TypeArg> {
        let Some(list) = self.child_of_kind(node, NodeKind::GenericArgList) else {
            return Vec::new();
        };
        self.child_nodes(list)
            .collect::<Vec<_>>()
            .into_iter()
            .map(|c| match self.kind(c) {
                NodeKind::Literal => TypeArg::Attr(self.literal_attr(c)),
                NodeKind::ValueId => {
                    let span = self.node_span(c);
                    TypeArg::Attr(AttrValue::Id(self.value_name(c), span))
                }
                // A `#`-led type-level attribute (encoding).
                NodeKind::AttrValue => TypeArg::Attr(self.convert_attr_value(c)),
                _ => TypeArg::Type(self.convert_type(c)),
            })
            .collect()
    }

    /// `(!A, !B) -> !R`: the trailing type is the result, the rest are inputs.
    fn convert_fn_type(&mut self, node: NodeId) -> TypeSig {
        let mut tys: Vec<NodeId> = self
            .child_nodes(node)
            .filter(|&c| self.kind(c).is_type())
            .collect();
        let out = tys.pop();
        let inputs = tys.into_iter().map(|t| self.convert_type(t)).collect();
        let outputs = out.map(|t| vec![self.convert_type(t)]).unwrap_or_default();
        TypeSig { inputs, outputs }
    }

    /// `: (!In) -> !Out` — types left of `->` are inputs, the rest outputs. With
    /// no `->` (`: !T`) every type is an output (a result type). A `CastTypeSig`
    /// (`: !src to !dst`) maps `src → inputs`, `dst → outputs`.
    fn convert_type_sig(&mut self, node: NodeId) -> TypeSig {
        let types: Vec<NodeId> = self
            .child_nodes(node)
            .filter(|&c| self.kind(c).is_type())
            .collect();

        if self.kind(node) == NodeKind::CastTypeSig {
            let mut it = types.into_iter();
            let inputs = it
                .next()
                .map(|t| self.convert_type(t))
                .into_iter()
                .collect();
            let outputs = it
                .next()
                .map(|t| self.convert_type(t))
                .into_iter()
                .collect();
            return TypeSig { inputs, outputs };
        }

        let arrow = self.find_token(node, IrTokenKind::Arrow);
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for c in types {
            let ty = self.convert_type(c);
            match arrow {
                Some(a) if self.first_tok(c).value() < a => inputs.push(ty),
                _ => outputs.push(ty),
            }
        }
        TypeSig { inputs, outputs }
    }

    fn type_sig_output_spans(&mut self, node: NodeId) -> Vec<TokenSpanIndex> {
        let types: Vec<NodeId> = self
            .child_nodes(node)
            .filter(|&child| self.kind(child).is_type())
            .collect();
        if self.kind(node) == NodeKind::CastTypeSig {
            return types
                .get(1)
                .map(|&ty| vec![self.node_span(ty)])
                .unwrap_or_default();
        }
        let arrow = self.find_token(node, IrTokenKind::Arrow);
        let mut spans = Vec::new();
        for ty in types {
            if arrow.is_none_or(|arrow| self.first_tok(ty).value() >= arrow) {
                spans.push(self.node_span(ty));
            }
        }
        spans
    }

    fn record_output_type_spans(&mut self, op_id: OpId, spans: &[TokenSpanIndex]) {
        let results = self.module.op(op_id).results.clone();
        for (result, &span) in results.into_iter().zip(spans) {
            if let Some(value) = self.module.values.get_mut(result) {
                value.ty_token = span;
            }
        }
    }
}

// MARK: Attributes
impl<'a> Converter<'a> {
    fn convert_attr(&mut self, node: NodeId) -> AttrId {
        let mut entries: Vec<(AttrKey, AttrValue)> = Vec::new();
        for entry in self
            .child_nodes(node)
            .filter(|&c| self.kind(c) == NodeKind::AttrEntry)
            .collect::<Vec<_>>()
        {
            let key = self.attr_key(entry);
            let val = match self.child_of_kind(entry, NodeKind::AttrValue) {
                Some(v) => self.convert_attr_value(v),
                None => AttrValue::Bool(true, self.node_span(entry)), // bare flag ≡ true
            };
            entries.push((key, val));
        }
        self.ctx.intern_attr(entries.into_boxed_slice())
    }

    fn attr_key(&mut self, entry: NodeId) -> AttrKey {
        let knode = self
            .child_of_kind(entry, NodeKind::AttrKey)
            .unwrap_or(entry);
        let (first, last) = (self.first_tok(knode), self.last_tok(knode));
        let span = self.span(first, last);
        if first.value() == last.value() && self.tok_kind(first) == IrTokenKind::StringLiteral {
            AttrKey::Str(self.module.buf.get_string_literal(first), span)
        } else {
            AttrKey::Ident(self.join_ident(first, last), span)
        }
    }

    fn convert_attr_value(&mut self, node: NodeId) -> AttrValue {
        let span = self.node_span(node);

        // `[..]` / `(..)` collection — recurse the element `AttrValue`s.
        if matches!(
            self.tok_kind(self.first_tok(node)),
            IrTokenKind::LBracket | IrTokenKind::LParen
        ) {
            let items = self
                .child_nodes(node)
                .collect::<Vec<_>>()
                .into_iter()
                .map(|c| self.convert_attr_value(c))
                .collect();
            return AttrValue::List(items, span);
        }

        let Some(inner) = self.child_nodes(node).next() else {
            return self.literal_attr(node);
        };
        match self.kind(inner) {
            NodeKind::Literal => self.literal_attr(inner),
            NodeKind::ValueId => AttrValue::Id(self.value_name(inner), span),
            NodeKind::Type | NodeKind::FuncType | NodeKind::TypeCall => {
                AttrValue::Type(self.convert_type(inner), span)
            }
            NodeKind::AttrDict => AttrValue::Dict(self.convert_attr(inner), span),
            NodeKind::AttrRef => {
                let name = self.name_after_sigil(inner);
                AttrValue::Alias(self.module.intern_ident(&name), span)
            }
            NodeKind::GlobalRef => AttrValue::Global(self.global_name(inner), span),
            // `#dialect.attr { .. }` — let the owning dialect lower it.
            NodeKind::DialectAttr => self.dialect_attr(inner).unwrap_or(AttrValue::Unit(span)),
            // Anything else — the resolution pass owns these.
            _ => AttrValue::Unit(span),
        }
    }

    fn dialect_attr(&mut self, node: NodeId) -> Option<AttrValue> {
        let name = self.name_after_sigil(node);
        let d = self.dialect_by_name(&name, ParseContext::AttrValue)?;
        match d
            .as_ir_lowering()?
            .to_ir(self, node, ParseContext::AttrValue)?
        {
            Lowered::Attr(a) => Some(a),
            _ => None,
        }
    }

    fn literal_attr(&mut self, node: NodeId) -> AttrValue {
        let span = self.node_span(node);
        let tok = self.last_tok(node);
        let buf = &self.module.buf;
        match self.tok_kind(tok) {
            IrTokenKind::IntLiteral => AttrValue::Int(buf.get_int_literal(tok), span),
            IrTokenKind::FloatLiteral => AttrValue::Real(buf.get_real_literal(tok), span),
            IrTokenKind::TrueBoolLiteral => AttrValue::Bool(true, span),
            IrTokenKind::FalseBoolLiteral => AttrValue::Bool(false, span),
            IrTokenKind::StringLiteral => AttrValue::Str(buf.get_string_literal(tok), span),
            _ => AttrValue::Unit(span), // e.g. `?` dynamic dim in a generic arg
        }
    }
}

// MARK: Aliases
impl<'a> Converter<'a> {
    fn convert_alias(&mut self, node: NodeId) {
        let kind = self.kind(node);
        let (name, name_token) = self.alias_name(node);

        let alias_ctx = if kind == NodeKind::TypeAlias {
            ParseContext::TypeAlias
        } else {
            ParseContext::AttrAlias
        };
        let alias_kind = if kind == NodeKind::TypeAlias {
            AliasKind::Type
        } else {
            AliasKind::Attr
        };
        if let Some(value) = self.dialect_alias(node, alias_ctx) {
            self.module.aliases.push(Alias {
                name,
                kind: alias_kind,
                owner: *self.alias_owner.last().unwrap_or(&self.module.root),
                value,
                name_token,
                params: Vec::new(),
            });
            return;
        }

        let value = match kind {
            NodeKind::TypeAlias => {
                let Some(t) = self.child_nodes(node).find(|&c| self.kind(c).is_type()) else {
                    return;
                };
                let span = self.node_span(t);
                AliasValue::Type(self.convert_type(t), span)
            }
            NodeKind::AttrAlias => {
                let Some(v) = self.child_of_kind(node, NodeKind::AttrValue) else {
                    return;
                };
                let span = self.node_span(v);
                AliasValue::AttrValue(self.convert_attr_value(v), span)
            }
            _ => return,
        };

        // Parametric aliases (`!Pair(!T, !U)`, `!Array(!T, %N: const(i32))`) keep
        // their params; the resolution pass substitutes them at each use site.
        let params = self.alias_type_params(node);
        self.module.aliases.push(Alias {
            name,
            kind: alias_kind,
            owner: *self.alias_owner.last().unwrap_or(&self.module.root),
            value,
            name_token,
            params,
        });
    }

    /// Lower a parametric alias's parameter list. A `!T` item is a type
    /// parameter; a `%N: <type>` item is a const/value parameter.
    fn alias_type_params(&mut self, node: NodeId) -> Vec<TypeParam> {
        let Some(list) = self.child_of_kind(node, NodeKind::ParamList) else {
            return Vec::new();
        };
        let items: Vec<NodeId> = self
            .child_nodes(list)
            .filter(|&c| self.kind(c) == NodeKind::ParamItem)
            .collect();
        items
            .into_iter()
            .map(|item| self.alias_type_param(item))
            .collect()
    }

    fn alias_type_param(&mut self, item: NodeId) -> TypeParam {
        if let Some(vnode) = self.child_of_kind(item, NodeKind::ValueId) {
            let name = self.value_name(vnode);
            // A `%N: <type>` alias parameter is a parameter position, so a
            // top-level `!const` qualifier is legal on its type.
            let ty = self
                .type_child(item)
                .map(|t| {
                    self.param_type_root = true;
                    self.convert_type(t)
                })
                .unwrap_or(TypeId::INVALID);
            // `%X: !type` is a type parameter written the long way — the
            // canonical form is `!X`, but accept both.
            if matches!(self.ctx.get_type(ty), Some(Type::TypeVal)) {
                return TypeParam {
                    name,
                    kind: TypeParamKind::Type { default: None },
                };
            }
            // The `Const` kind already conveys const-ness; store the base type so
            // the dumper's own `!const(...)` wrapper doesn't double it up.
            TypeParam {
                name,
                kind: TypeParamKind::Const {
                    ty: ty.base(),
                    default: None,
                },
            }
        } else {
            let name = self
                .type_child(item)
                .map(|t| self.module.intern_ident(&self.type_name(t)))
                .unwrap_or(IdentifierId::INVALID);
            TypeParam {
                name,
                kind: TypeParamKind::Type { default: None },
            }
        }
    }

    /// Name + span from `#name = ..` / `!name = ..`: the tokens after the sigil,
    /// up to (but not including) `=`.
    fn alias_name(&mut self, node: NodeId) -> (IdentifierId, TokenSpanIndex) {
        let start = TokenIndex::new(self.first_tok(node).value() + 1);
        let last = self.last_tok(node).value();
        let mut end = start;
        let mut s = String::new();
        let mut i = start.value();
        while i <= last {
            let t = TokenIndex::new(i);
            match self.tok_kind(t) {
                IrTokenKind::Identifier => s.push_str(&self.tok_text(t)),
                IrTokenKind::StringLiteral => s.push_str(
                    self.module
                        .get_string(self.module.buf.get_string_literal(t)),
                ),
                IrTokenKind::Dot => s.push('.'),
                IrTokenKind::ColonColon => s.push_str("::"),
                _ => break,
            }
            end = t;
            i += 1;
        }
        (self.module.intern_ident(&s), self.span(start, end))
    }
}

// MARK: Locations
impl<'a> Converter<'a> {
    fn convert_loc(&mut self, node: NodeId) -> Loc {
        match self.child_nodes(node).next() {
            Some(inner) => self.convert_loc_inner(inner),
            None => Loc::Unknown,
        }
    }

    fn convert_loc_inner(&self, node: NodeId) -> Loc {
        match self.kind(node) {
            NodeKind::LocName => {
                Loc::Name(self.module.buf.get_string_literal(self.first_tok(node)))
            }
            NodeKind::LocFile => {
                let ints = self.loc_ints(node);
                Loc::File {
                    file: self.module.buf.get_string_literal(self.first_tok(node)),
                    line: ints.first().copied().unwrap_or(0),
                    col: ints.get(1).copied().unwrap_or(0),
                }
            }
            NodeKind::LocCallsite => {
                let locs: Vec<NodeId> = self.child_nodes(node).collect();
                Loc::Callsite {
                    callee: Box::new(
                        locs.first()
                            .map_or(Loc::Unknown, |&c| self.convert_loc_inner(c)),
                    ),
                    caller: Box::new(
                        locs.get(1)
                            .map_or(Loc::Unknown, |&c| self.convert_loc_inner(c)),
                    ),
                }
            }
            NodeKind::LocFused => Loc::Fused {
                locs: self
                    .child_nodes(node)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|c| self.convert_loc_inner(c))
                    .collect(),
                metadata: None,
            },
            _ => Loc::Unknown,
        }
    }

    fn loc_ints(&self, node: NodeId) -> Vec<u32> {
        let (first, last) = (self.first_tok(node).value(), self.last_tok(node).value());
        (first..=last)
            .filter(|&i| self.tok_kind(TokenIndex::new(i)) == IrTokenKind::IntLiteral)
            .map(|i| {
                let id = self.module.buf.get_int_literal(TokenIndex::new(i));
                self.module.get_int(id).unwrap_or(0) as u32
            })
            .collect()
    }
}

// MARK: Small accessors
impl<'a> Converter<'a> {
    fn children(&self, node: NodeId) -> impl Iterator<Item = &CstChild> {
        debug_assert!(node.is_valid());
        self.cst
            .node(node)
            .children_span
            .as_range()
            .map(|i| &self.cst.children[i])
    }

    fn child_nodes(&self, node: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        self.children(node).filter_map(|c| match c {
            CstChild::Node(id) => Some(*id),
            CstChild::Token(_) => None,
        })
    }

    fn child_of_kind(&self, node: NodeId, kind: NodeKind) -> Option<NodeId> {
        self.child_nodes(node).find(|&c| self.kind(c) == kind)
    }

    fn type_child(&self, node: NodeId) -> Option<NodeId> {
        self.child_nodes(node).find(|&c| self.kind(c).is_type())
    }

    fn kind(&self, node: NodeId) -> NodeKind {
        self.cst.node(node).kind
    }

    fn first_tok(&self, node: NodeId) -> TokenIndex {
        self.cst.node(node).first_token
    }

    fn last_tok(&self, node: NodeId) -> TokenIndex {
        self.cst.node(node).last_token
    }

    fn tok_kind(&self, t: TokenIndex) -> IrTokenKind {
        self.module.buf.get_kind(t)
    }

    fn tok_text(&self, t: TokenIndex) -> Cow<'_, str> {
        self.module.buf.get_token_text(t)
    }

    fn find_token(&self, node: NodeId, kind: IrTokenKind) -> Option<i32> {
        let (first, last) = (self.first_tok(node).value(), self.last_tok(node).value());
        (first..=last).find(|&i| self.tok_kind(TokenIndex::new(i)) == kind)
    }

    /// Intern a single token's text as an identifier.
    fn ident(&self, tok: TokenIndex) -> IdentifierId {
        self.module.intern_ident(&self.tok_text(tok))
    }

    /// The name of a `%value` node (the tokens after `%`, joined for dotted names).
    fn value_name(&self, vnode: NodeId) -> IdentifierId {
        let first = TokenIndex::new(self.first_tok(vnode).value() + 1);
        self.join_ident(first, self.last_tok(vnode))
    }

    /// The whole `@path` as one identifier — used as a symbol name.
    fn global_name(&self, node: NodeId) -> IdentifierId {
        self.child_of_kind(node, NodeKind::Name)
            .map(|n| self.join_ident(self.first_tok(n), self.last_tok(n)))
            .unwrap_or(IdentifierId::INVALID)
    }

    /// `@a::b::c` split into its `::`-separated segments.
    fn global_path(&self, node: NodeId) -> SmallVec<[IdentifierId; 1]> {
        self.child_nodes(node)
            .filter(|&c| self.kind(c) == NodeKind::Name)
            .map(|c| self.join_ident(self.first_tok(c), self.last_tok(c)))
            .collect()
    }

    fn join_ident(&self, first: TokenIndex, last: TokenIndex) -> IdentifierId {
        if first.value() == last.value() {
            return self.module.intern_ident(&self.name_segment_text(first));
        }
        let mut s = String::new();
        for i in first.value()..=last.value() {
            s.push_str(&self.name_segment_text(TokenIndex::new(i)));
        }
        self.module.intern_ident(&s)
    }

    fn name_segment_text(&self, token: TokenIndex) -> Cow<'_, str> {
        match self.tok_kind(token) {
            IrTokenKind::StringLiteral => Cow::Borrowed(
                self.module
                    .get_string(self.module.buf.get_string_literal(token)),
            ),
            _ => self.tok_text(token),
        }
    }

    fn span(&mut self, first: TokenIndex, last: TokenIndex) -> TokenSpanIndex {
        if !first.is_valid() {
            return TokenSpanIndex::INVALID;
        }
        let len = (last.value() - first.value() + 1).max(1) as usize;
        self.module.intern_token_span(TokenSpan::new(first, len))
    }

    fn node_span(&mut self, node: NodeId) -> TokenSpanIndex {
        let (first, last) = (self.first_tok(node), self.last_tok(node));
        self.span(first, last)
    }

    fn is_func_def(&self, name: StringLiteralId) -> bool {
        self.module.get_string(name) == "func.def"
    }

    /// The dialect that owns `node`'s op, if any — local registry first, then the
    /// context's. Plugin ops carry their `DialectId`; resolved (builtin) ops are
    /// looked up by name.
    fn dialect_for(&self, node: NodeId) -> Option<ArcDialect> {
        match self.cst.node(node).op_kind {
            OpKind::Plugin { dialect, .. } => self.module.resolve_dialect(self.ctx, dialect),
            OpKind::Resolved(op) => {
                let name = self.module.get_string(op);
                self.dialect_by_name(name, ParseContext::Op)
            }
            OpKind::Unknown => None,
        }
    }

    /// The `DialectId` owning `node`'s op — recorded on `Op.dialect` so the
    /// dumper can dispatch to a dialect's custom `dump`. Plugin ops carry it;
    /// resolved (builtin) ops are looked up by name in the same registry the
    /// module keeps, so the id stays valid at dump time.
    fn dialect_id_of(&self, node: NodeId) -> DialectId {
        match self.cst.node(node).op_kind {
            OpKind::Plugin { dialect, .. } => dialect,
            OpKind::Resolved(op) => {
                let name = self.module.get_string(op);
                let local = self.module.local_dialects.lookup(name, ParseContext::Op);
                if local.is_valid() {
                    local
                } else {
                    self.ctx.dialects.read().lookup(name, ParseContext::Op)
                }
            }
            OpKind::Unknown => DialectId::INVALID,
        }
    }

    /// The dialect that claims `name` in `ctx` — local registry first, then the
    /// context's.
    fn dialect_by_name(&self, name: &str, ctx: ParseContext) -> Option<ArcDialect> {
        let local = self.module.local_dialects.lookup(name, ctx);
        if local.is_valid() {
            return self.module.local_dialects.get_dialect(local);
        }
        let global = self.ctx.dialects.read();
        let id = global.lookup(name, ctx);
        id.is_valid().then(|| global.get_dialect(id)).flatten()
    }

    /// Try to lower an alias body through its owning dialect. The RHS dialect is
    /// read from a `#dialect.attr` or dotted `Type` child.
    fn dialect_alias(&mut self, node: NodeId, ctx: ParseContext) -> Option<AliasValue> {
        for c in self.child_node_ids(node) {
            let name = match self.kind(c) {
                NodeKind::DialectAttr => self.name_after_sigil(c),
                NodeKind::Type => self.type_name(c),
                _ => continue,
            };
            if let Some(d) = self.dialect_by_name(&name, ctx) {
                if let Some(Lowered::Alias(value)) = d
                    .as_ir_lowering()
                    .and_then(|low| low.to_ir(self, node, ctx))
                {
                    return Some(value);
                }
            }
        }
        None
    }

    /// Dotted name after a leading sigil token (`#name.sub`, `!name`).
    fn name_after_sigil(&self, node: NodeId) -> String {
        let start = self.first_tok(node).value() + 1;
        let last = self.last_tok(node).value();
        let mut s = String::new();
        let mut i = start;
        while i <= last {
            let t = TokenIndex::new(i);
            match self.tok_kind(t) {
                IrTokenKind::Identifier => s.push_str(&self.tok_text(t)),
                IrTokenKind::StringLiteral => s.push_str(
                    self.module
                        .get_string(self.module.buf.get_string_literal(t)),
                ),
                IrTokenKind::Dot => s.push('.'),
                IrTokenKind::ColonColon => s.push_str("::"),
                _ => break,
            }
            i += 1;
        }
        s
    }

    /// Region kind for an op's body, keyed by op name (the new op-flag set has no
    /// region markers): `func.graph` → Graph, `func.closure` → Callable, else CFG.
    fn region_kind(&self, name: StringLiteralId) -> RegionKind {
        match self.module.get_string(name) {
            "func.graph" => RegionKind::Graph,
            "func.closure" => RegionKind::Callable,
            _ => RegionKind::SsaCfg,
        }
    }
}

/// Builtin scalar type names. Parametric builtins (`ptr`, `array`, …) are left as
/// `Named`/`Generic` for the resolution pass — see `convert_type`.
fn builtin_type(name: &str) -> Option<Type> {
    Some(match name {
        "bool" => Type::Bool,
        "unit" => Type::Unit,
        "never" => Type::Never,
        "index" => Type::Index,
        "none" => Type::None,
        "any" => Type::Any,
        "type" => Type::TypeVal,
        _ => {
            // Float names come from `FloatKind` itself so printing and parsing
            // cannot drift apart; anything else may still be `iN`.
            return FloatKind::parse(name).map(Type::Float).or_else(|| {
                name.strip_prefix('i')
                    .and_then(|d| d.parse().ok())
                    .map(Type::Integer)
            });
        }
    })
}

fn op_name_of(node: &CstNode) -> StringLiteralId {
    match node.op_kind {
        OpKind::Resolved(op) | OpKind::Plugin { op, .. } => op,
        OpKind::Unknown => unreachable!("op_name_of: unresolved op reached the converter"),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_common::{
        lexer::{source_manager::SourceManager, token_buffer::TokenDiagnosticConverter},
        value_store::SharedValueStores,
    };
    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
        emitter::Emitter,
    };

    use crate::{
        lexer::lex::lex,
        parser::{
            cst::{NodeId, builder, grammar, kind::NodeKind, parse_module, parser::Parser},
            dialect::{IrDialect, MatchRule, ParseContext},
            dialect_reg::ArcDialect,
            dialects::register_builtins,
            ir::{
                context::Context, func::Visibility, ids::OpId, module::Module, operand::Operand,
                types::Type,
            },
        },
    };

    use super::{Converter, IrLowering, Lowered, convert};

    /// Parse `src` as a module (builtins only) and lower it. Returns the module,
    /// the context that owns interned types, and any captured diagnostics.
    fn lower(src: &str) -> (Module, Arc<Context>, String) {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let store = Arc::new(SharedValueStores::new());
        let source = Arc::new(SourceManager::from_string("<conv-test>", src.to_owned()));
        let buf = lex(store, source, consumer.clone(), code_registry());
        let ctx = Arc::new(Context::new());
        let alloc = bumpalo::Bump::new();
        // `parse_module` now runs the full parse → IR pipeline.
        let mut instr = crate::instrument::Instrument::disabled();
        let (module, _) = parse_module(
            ctx.clone(),
            buf,
            &consumer,
            code_registry(),
            &alloc,
            &mut instr,
        );
        (module, ctx, capture.take())
    }

    /// Parse with an extra dialect registered (so its ops resolve to `Plugin`),
    /// then lower with that same registry visible to the converter.
    fn lower_with(src: &str, dialect: ArcDialect) -> Module {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let store = Arc::new(SharedValueStores::new());
        let source = Arc::new(SourceManager::from_string("<conv-test>", src.to_owned()));
        let buf = lex(store, source, consumer.clone(), code_registry());
        let ctx = Arc::new(Context::new());
        let alloc = bumpalo::Bump::new();

        // Parse in a scope so the parse-time emitter's borrow of `buf` ends
        // before `buf` is moved into the converter.
        let (cst, reg) = {
            let conv = TokenDiagnosticConverter::new(&buf);
            let emitter = Emitter::with_registry(&consumer, &conv, code_registry());
            let mut p = Parser::new(ctx.clone(), &buf, &emitter, &alloc);
            register_builtins(&mut p.registry);
            p.registry.register(dialect);
            grammar::parse(&mut p);
            let reg = std::mem::take(&mut p.registry);
            (builder::build(p.finish()), reg)
        };
        convert(&cst, buf, &ctx, reg, &consumer, code_registry())
    }

    fn first_op(m: &Module) -> OpId {
        m.block_ops(m.module_block())
            .next()
            .expect("module has at least one op")
    }

    #[test]
    fn arith_op_lowers_results_operands_and_sig() {
        let (m, ctx, diag) = lower("%r = arith.add %a, %b : !i32");
        assert!(diag.is_empty(), "unexpected diagnostics: {diag}");

        let op = m.op(first_op(&m));
        assert_eq!(op.results.len(), 1, "one result `%r`");
        assert_eq!(op.operands.len(), 2, "two operands `%a`, `%b`");
        assert!(matches!(op.operands[0], Operand::Ssa(_)));

        let sig = op.type_sig.as_ref().expect("`: !i32` sig");
        assert_eq!(sig.outputs.len(), 1);
        assert!(matches!(
            ctx.get_type(sig.outputs[0]),
            Some(Type::Integer(32))
        ));
    }

    #[test]
    fn const_qualifier_collapses_and_stays_on_param() {
        // `!const` is legal on a parameter, and `const(const(x))` is idempotent.
        let (m, ctx, diag) =
            lower("func.def @f(%x: !const(!const(!i32))) -> !unit { ^e: ctrl.ret }");
        assert!(
            !diag.contains("E093"),
            "const on a param is allowed: {diag}"
        );
        let dumped = m.dump(&ctx);
        assert!(dumped.contains("!const(!i32)"), "collapsed form: {dumped}");
        assert!(
            !dumped.contains("!const(!const"),
            "no nested const: {dumped}"
        );
    }

    #[test]
    fn const_qualifier_rejected_off_param() {
        // A `!const` in a return type is not a parameter position → E093.
        let (_m, _ctx, diag) =
            lower("func.def @g(%p: !i32) -> !const(!i32) { ^e: ctrl.unreachable }");
        assert!(
            diag.contains("E093"),
            "const off a param is rejected: {diag}"
        );
    }

    #[test]
    fn const_qualifier_rejected_under_pointer_on_param() {
        // `!const` only qualifies the parameter itself, not a nested pointee.
        let (_m, _ctx, diag) =
            lower("func.def @k(%p: !ptr(!const(!i32))) -> !unit { ^e: ctrl.ret }");
        assert!(
            diag.contains("E093"),
            "nested const under ptr is rejected: {diag}"
        );
    }

    #[test]
    fn func_def_lowers_symbol_params_and_body() {
        let (m, ctx, diag) =
            lower("func.def public @f(%a: !i32, %b: !i32) -> !i32 { ^entry: ctrl.ret %a : !i32 }");
        assert!(diag.is_empty(), "unexpected diagnostics: {diag}");

        let f = m.op_func(first_op(&m)).expect("func detail");
        assert_eq!(m.get_ident(f.name), "f");
        assert_eq!(f.params.len(), 2);
        assert_eq!(f.ret_ty.len(), 1);
        assert!(matches!(ctx.get_type(f.ret_ty[0]), Some(Type::Integer(32))));
        assert_eq!(f.visibility, Visibility::Public);
        assert!(f.body.is_valid(), "body region present");
    }

    #[test]
    fn forward_referenced_use_resolves_to_later_def() {
        // `%y` is used before it is bound; the placeholder must be patched into
        // the real def (one value, not two) with no duplicate-def error.
        let (m, _ctx, diag) = lower(
            "func.def @f() { ^e: %x = arith.add %y, %y : !i32  %y = arith.add %x, %x : !i32 }",
        );
        assert!(diag.is_empty(), "unexpected diagnostics: {diag}");
        // %x and %y — exactly two distinct values in the body.
        let names: std::collections::HashSet<_> = m.values.iter().map(|(_, v)| v.name).collect();
        assert_eq!(names.len(), 2, "%x and %y deduped to two values");
    }

    #[test]
    fn duplicate_ssa_reports_e053() {
        // Redefinition on the second line — also exercises a diagnostic whose
        // primary and "first defined here" note sit on different source lines.
        let (_m, _ctx, diag) = lower("%x = arith.add %a, %b : !i32\n%x = arith.add %a, %b : !i32");
        assert!(
            diag.contains("E053"),
            "expected duplicate-SSA error: {diag}"
        );
    }

    // ── dialect override via `to_ir` ────────────────────────────────────────────

    #[derive(Debug)]
    struct MarkDialect;

    impl IrDialect for MarkDialect {
        fn name(&self) -> &'static str {
            "test"
        }
        fn match_rules(&self) -> &'static [MatchRule] {
            &[MatchRule::Prefix("test.")]
        }
        fn as_ir_lowering(&self) -> Option<&dyn IrLowering> {
            Some(self)
        }
    }

    impl IrLowering for MarkDialect {
        fn to_ir(
            &self,
            cx: &mut Converter<'_>,
            node: NodeId,
            ctx: ParseContext,
        ) -> Option<Lowered> {
            match ctx {
                ParseContext::ModuleItem | ParseContext::Op => {
                    let op_id = cx.op();
                    // Prove `cx` drives the shared helpers: lower the operands...
                    let mut operands = Vec::new();
                    for c in cx.child_node_ids(node) {
                        if cx.node_kind(c) == NodeKind::OperandList {
                            for it in cx.child_node_ids(c) {
                                operands.push(cx.lower_operand(it));
                            }
                        }
                    }
                    // ...then set operands directly; the generic path is skipped
                    // (no type signature is built), which the test asserts.
                    let op = cx.module_mut().op_mut(op_id);
                    op.operands = operands;
                    Some(Lowered::Op)
                }
                _ => None,
            }
        }
    }

    #[test]
    fn dialect_to_ir_overrides_generic() {
        let m = lower_with("test.foo %a, %b : !i32", Arc::new(MarkDialect));
        let op = m.op(first_op(&m));
        assert_eq!(op.operands.len(), 2, "cx.lower_operand worked");
        assert!(
            op.type_sig.is_none(),
            "override ran: generic path was skipped (no sig built)"
        );
    }
}
