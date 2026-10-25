use std::{borrow::Borrow, cell::RefCell, sync::Arc};

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex},
    value_store::{IdentifierId, IntId, RealId, StringLiteralId},
};
use dark_lang_diagnostics::{
    consumer::Consumer,
    emitter::Emitter,
    errors::diganostic_error::{DuplicateAggregateField, DuplicateSsaDefinition},
    span::Span,
};
use smallvec::SmallVec;

use crate::lexer::tokens::IrTokenKind;

use super::{
    TokenizedBuffer,
    cst::{Cst, IrNodeIndex, NodeKind, OpKind},
    ir::{
        attr::{IrAttrKey, IrAttrValue},
        block::{
            AggregateKind, Block, IrAggregateDef, IrAggregateField, IrParam, Op, OpDetail, Region,
            RegionKind,
        },
        context::Context,
        dialect::IrDialectDecl,
        func::{FuncFlags, FuncInfo, Visibility},
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::{IrLoc, TokenSpan, TokenSpanIndex},
        module::{IrAlias, IrAliasValue, IrModule},
        operand::IrOperand,
        types::{
            ArrayDim, FloatKind, IrType, IrTypeArg, IrTypeParam, IrTypeSig, MemrefDim, TensorDim,
            VecDim,
        },
        value::{IrValue, ValueDef},
    },
    ir_op_conv::IrDialectConverter,
    op::{DialectRegistry, OpFlags},
    utils::pack_ids,
};

pub struct IrConverter<'buf> {
    ctx: Arc<Context>,
    cst: &'buf Cst,
    module: RefCell<IrModule>,
    local_registry: DialectRegistry,

    arena: bumpalo::Bump,

    ssa_map: AHashMap<IdentifierId, ValueId>,
    block_map: AHashMap<IdentifierId, BlockId>,
    /// Nesting depth of graph regions currently being converted.
    /// When > 0, `convert_op` skips re-allocating result ValueIds that were
    /// pre-allocated by `prealloc_graph_results`.
    graph_depth: usize,
    /// Block that module-level items (funcs, nested modules, ops) are inserted
    /// into. Root module block by default; a nested `module` op swaps it to its
    /// own block while converting its body, then restores.
    cur_block: BlockId,
}

impl<'buf> IrConverter<'buf> {
    pub fn convert(
        ctx: Arc<Context>,
        cst: &'buf Cst,
        registry: DialectRegistry,
        buf: TokenizedBuffer,
        consumer: &Arc<dyn Consumer>,
    ) -> IrModule {
        let module = IrModule::new(buf, DialectRegistry::new()); // initalize registry after convertion.
        let mut c = Self {
            ctx,
            cst,
            module: RefCell::new(module),
            local_registry: registry,
            arena: bumpalo::Bump::new(),
            ssa_map: Default::default(),
            block_map: Default::default(),
            graph_depth: 0,
            cur_block: BlockId::INVALID,
        };

        {
            // SAFETY: Module address is stable.
            let buf: &'static TokenizedBuffer =
                unsafe { std::mem::transmute(&c.module.borrow().buf) };
            let converter = TokenDiagnosticConverter::new(buf);
            let emitter = Emitter::new(&consumer, &converter);
            let root_block = c.module.borrow().module_block();
            c.convert_module(cst.root, root_block, &emitter);
        }

        c.module.borrow_mut().dialects = std::mem::take(&mut c.local_registry);
        c.module.into_inner()
    }
}

// MARK: Helpers
impl<'buf> IrConverter<'buf> {
    fn buf(&self) -> &TokenizedBuffer {
        // SAFETY: IrConverter owns the RefCell — the allocation is stable for
        // its lifetime. buf is never mutated after construction so no aliasing
        // with a mutable borrow can occur while this reference is alive.
        unsafe {
            let ptr = self.module.as_ptr();
            &*std::ptr::addr_of!((*ptr).buf)
        }
    }

    fn find_converter(&self, dialect: &str) -> Option<&'static dyn IrDialectConverter> {
        if let Some(c) = self.local_registry.find_converter(dialect) {
            // SAFETY: local_registry is &'buf DialectRegistry. Dialects registered
            // locally are held alive for at least the duration of this compilation
            // unit. Extending to 'static is safe for our usage pattern.
            return Some(unsafe {
                std::mem::transmute::<&dyn IrDialectConverter, &'static dyn IrDialectConverter>(c)
            });
        }

        // SAFETY: `find_converter` returns a `&dyn IrDialectConverter` whose
        // underlying data is an `Arc<dyn IrDialect>` stored inside
        // `self.ctx.dialects` (the `DialectRegistry::dialects` Vec).
        //
        // Three invariants make extending to `'static` sound:
        //
        // 1. The Arc keeps the dialect alive independently of the RwLockReadGuard.
        //    The guard is a temporary borrow of the registry, not the owner of the
        //    dialect. Dropping the guard does not drop or move the Arc.
        //
        // 2. `DialectRegistry::dialects` is append-only — dialects are pushed in
        //    but never removed or reallocated away. Once a dialect is registered its
        //    Arc pointer is stable for the lifetime of the registry.
        //
        // 3. `self.ctx` is `Arc<Context>`, held for the entire parse/convert session.
        //    The Context (and therefore the registry and all Arc<dyn IrDialect> inside
        //    it) lives at least as long as any `IrConverter` or `Parser` that holds
        //    this Arc. All uses of the returned `&'static dyn IrDialectConverter`
        //    are scoped to this converter, which cannot outlive `self.ctx`.
        //
        // Violation conditions (must never happen):
        //   - Removing a dialect from the registry while a converter is running.
        //   - Dropping `Context` while a `&'static dyn IrDialectConverter` derived
        //     from it is still reachable.
        self.ctx
            .dialects
            .read()
            .find_converter(dialect)
            .map(|c| unsafe {
                std::mem::transmute::<&dyn IrDialectConverter, &'static dyn IrDialectConverter>(c)
            })
    }

    fn alloc_value(
        &mut self,
        ty: TypeId,
        def: ValueDef,
        name: IdentifierId,
        is_const: bool,
        name_token: TokenSpanIndex,
    ) -> ValueId {
        self.module.borrow_mut().add_value(IrValue {
            ty,
            def,
            name,
            is_const,
            name_token,
        })
    }

    fn alloc_op(&mut self, op: Op) -> OpId {
        self.module.borrow_mut().add_op(op)
    }

    /// Allocate a blank block in `region` (arena), append it to the region's
    /// block list, and return its `BlockId`.
    fn alloc_block(
        &mut self,
        region: RegionId,
        label: IdentifierId,
        label_token: TokenSpanIndex,
    ) -> BlockId {
        let mut m = self.module.borrow_mut();
        let id = m.add_block(Block {
            label,
            label_token,
            args: Vec::new(),
            first: OpId::INVALID,
            last: OpId::INVALID,
            preds: Vec::new(),
            attrs: AttrId::INVALID,
            parent: region,
        });
        m.region_mut(region).blocks.push(id);
        id
    }

    /// Intern a single source token as a length-1 `TokenSpan`, returning its
    /// `TokenSpanIndex`. Maps `TokenIndex::INVALID` → `TokenSpanIndex::INVALID`
    /// without interning.
    fn span(&self, tok: TokenIndex) -> TokenSpanIndex {
        if !tok.is_valid() {
            return TokenSpanIndex::INVALID;
        }
        self.module
            .borrow_mut()
            .intern_token_span(TokenSpan::new(tok, 1))
    }

    /// Intern a `[start, len]` token span.
    fn span_len(&self, tok: TokenIndex, len: usize) -> TokenSpanIndex {
        if !tok.is_valid() {
            return TokenSpanIndex::INVALID;
        }
        self.module
            .borrow_mut()
            .intern_token_span(TokenSpan::new(tok, len))
    }

    /// Intern a span covering a whole CST node, starting at its `first_token`
    /// with a byte length equal to the summed source width of every token in
    /// `first_token..=last_token`. Exact (whitespace-free) — a value `%x`
    /// yields `%`+`x` = 2 bytes, `%foo` yields 4.
    fn node_text_span(&self, node: IrNodeIndex) -> TokenSpanIndex {
        let n = self.cst.node(node);
        let first = n.first_token;
        if !first.is_valid() {
            return TokenSpanIndex::INVALID;
        }
        let width: usize = (first.value()..=n.last_token.value())
            .map(|i| self.buf().get_token_text(TokenIndex::new(i)).len())
            .sum();
        self.span_len(first, width.max(1))
    }

    fn intern_ident(&self, s: &str) -> IdentifierId {
        self.module.borrow().intern_ident(s)
    }

    fn intern_string_lit(&self, s: &str) -> StringLiteralId {
        self.module.borrow().intern_string(s)
    }

    fn get_ident(&self, id: IdentifierId) -> &str {
        &self.module.borrow().get_ident(id)
    }

    pub fn alloc_str(&self, s: &str) -> &'buf str {
        // SAFETY: the bump allocator lives as long as Parser ('buf).
        // The returned reference is valid for the parser's lifetime.
        unsafe {
            let allocated = self.arena.alloc_str(s);
            std::mem::transmute::<&str, &'buf str>(allocated)
        }
    }

    pub fn normalize_ident(&self, start: TokenIndex, end: TokenIndex) -> (&'buf str, Span) {
        let mut s = bumpalo::collections::String::new_in(&self.arena);
        let span_offset_start = self.buf().get_token_info(start).offset();
        let span_offset_end = self.buf().get_token_info(end).offset().saturating_sub(1);
        for i in start.value()..end.value() {
            let id = TokenIndex::new(i);
            s.push_str(self.buf().get_token_text(id).borrow());
        }

        let mut start_offset = 0usize;
        while s[start_offset..].starts_with('"') {
            start_offset += 1;
        }

        (
            self.alloc_str(&s[start_offset..(s.len() - start_offset)]),
            Span::new_u32(span_offset_start, span_offset_end),
        )
    }

    fn define_ssa(
        &mut self,
        name: IdentifierId,
        id: ValueId,
        span: (TokenIndex, usize), // start token and length
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        // Overwriting a use-before-def placeholder (`ValueDef::Undefined`,
        // inserted by `use_ssa`) is NOT a redefinition — only a real prior def is.
        let prev_is_real = self
            .ssa_map
            .get(&name)
            .copied()
            .is_some_and(|p| !matches!(self.module.borrow().value(p).def, ValueDef::Undefined));
        self.ssa_map.insert(name, id);
        if prev_is_real {
            let s = self.get_ident(name).to_string();
            emitter
                .error(span.0, DuplicateSsaDefinition::message(&s))
                .code(DuplicateSsaDefinition::CODE)
                .set_primary_marker_len(span.1)
                .begin_annotation()
                .help(
                    None,
                    "Each SSA value may only be defined once per function.",
                )
                .end_annotation()
                .emit()
                .ok();
        }
    }

    /// Resolve `%name` to its `ValueId`. The converter does NOT enforce use-def:
    /// an unknown name yields a `ValueDef::Undefined` placeholder (registered so
    /// repeated uses share it) instead of an error. The verify pass owns
    /// undefined-SSA (E054) and dominance (E070), where the CFG is available.
    fn use_ssa(
        &mut self,
        name: IdentifierId,
        span: (TokenIndex, usize), // start token and length
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<ValueId> {
        if let Some(id) = self.ssa_map.get(&name).copied() {
            return Some(id);
        }
        let name_token = self.span_len(span.0, span.1);
        let id = self.alloc_value(
            TypeId::INVALID,
            ValueDef::Undefined,
            name,
            false,
            name_token,
        );
        self.ssa_map.insert(name, id);
        Some(id)
    }

    /// Walk a type CST subtree and record every type-param use (`%T` in type
    /// position) as an SSA use. A type param is a value of `!type`; using it in
    /// a type is a use of that value. Undeclared uses get a `ValueDef::Undefined`
    /// placeholder — the verify pass reports them (E054), not the converter.
    fn record_type_uses(&mut self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) {
        if self.cst.node(node).kind == NodeKind::TypeParam {
            let pct = self.cst.node(node).first_token; // `%`
            let ident_tok = TokenIndex::new(pct.value() + 1);
            let text = self.token_text(ident_tok);
            let name = self.intern_ident(&text);
            // `%T` spans sigil + ident → marker length 2.
            self.use_ssa(name, (pct, 2), emitter);
            return;
        }

        // Const-generic dim refs (`!array(!f32, %N)`) are raw `%name` tokens
        // directly inside this type node — not their own sub-node. Scan the
        // node's own tokens (skipping any covered by child nodes, which are
        // recursed below) and record each `%name` as a use.
        let children: Vec<IrNodeIndex> = self.children_of(node).collect();
        let child_ranges: Vec<(i32, i32)> = children
            .iter()
            .map(|&c| {
                let cn = self.cst.node(c);
                (cn.first_token.value(), cn.last_token.value())
            })
            .collect();
        let n = self.cst.node(node);
        let (first, last) = (n.first_token.value(), n.last_token.value());
        let mut i = first;
        while i <= last {
            if let Some(&(_, end)) = child_ranges.iter().find(|&&(s, e)| i >= s && i <= e) {
                i = end + 1;
                continue;
            }
            let t = TokenIndex::new(i);
            if self.token_kind(t) == IrTokenKind::Percentage
                && i + 1 <= last
                && self.token_kind(TokenIndex::new(i + 1)) == IrTokenKind::Identifier
            {
                let name = self.intern_ident(&self.token_text(TokenIndex::new(i + 1)));
                self.use_ssa(name, (t, 2), emitter);
            }
            i += 1;
        }

        for c in children {
            self.record_type_uses(c, emitter);
        }
    }

    /// Define `params` as type-param values (`%T : !type`) in a fresh SSA scope,
    /// returning the saved scope to restore afterwards. Used for aggregate/alias
    /// bodies, where the params are declared on the alias LHS and referenced in
    /// the fields / RHS. Each param gets a real `ValueId` (a value of `!type`).
    fn push_type_param_scope(&mut self, params: &[IrTypeParam]) -> AHashMap<IdentifierId, ValueId> {
        let saved = self.ssa_map.clone();
        let tv = self.ctx.intern_type(IrType::TypeVal);
        for (i, p) in params.iter().enumerate() {
            let id = self.alloc_value(
                tv,
                ValueDef::FuncParam { index: i as u32 },
                p.name,
                true,
                TokenSpanIndex::INVALID,
            );
            // Insert directly (not define_ssa): params come from already-parsed
            // IrTypeParams without per-param tokens for duplicate diagnostics.
            self.ssa_map.insert(p.name, id);
        }
        saved
    }

    fn token_text(&self, t: TokenIndex) -> String {
        self.buf().get_token_text(t).to_string()
    }

    fn token_kind(&self, t: TokenIndex) -> IrTokenKind {
        self.buf().get_token_info(t).kind
    }

    fn token_info_payload(&self, t: TokenIndex) -> i32 {
        self.buf().get_token_info(t).payload
    }

    /// Extract the alias name from raw tokens.
    ///
    /// Layout inside an `AttrAlias` / `TypeAlias` / `DialectAttr` node:
    ///   `#`  name_part [`.` name_part]*  `=`  ...
    /// or for type aliases:
    ///   `!`  name  `=`  ...
    ///
    /// Scans forward from `first_token + 1` (skip sigil), collecting
    /// `Identifier` and `Dot` tokens until `Eq` or end of node.
    fn alias_name_from_tokens(&self, node: IrNodeIndex) -> IdentifierId {
        let cn = self.cst.node(node);
        let mut name = String::new();
        for i in (cn.first_token.value() + 1)..=cn.last_token.value() {
            let t = TokenIndex::new(i);
            match self.token_kind(t) {
                IrTokenKind::Eq => break,
                IrTokenKind::Identifier => name.push_str(&self.token_text(t)),
                IrTokenKind::Dot => name.push('.'),
                _ => break,
            }
        }
        if name.is_empty() {
            self.intern_ident("<alias>")
        } else {
            self.intern_ident(&name)
        }
    }

    fn assemble_ident(&self, start: TokenIndex, end: TokenIndex) -> (IdentifierId, usize) {
        let (s, span) = self.normalize_ident(start, end);
        (self.intern_ident(&s), span.size())
    }

    fn value_id_name(&self, node: IrNodeIndex) -> (IdentifierId, usize) {
        let n = self.cst.node(node);
        let start = TokenIndex::new(n.first_token.value() + 1);
        let end = TokenIndex::new(n.last_token.value() + 1);
        self.assemble_ident(start, end)
    }

    fn global_ref_name(&self, node: IrNodeIndex) -> (IdentifierId, usize) {
        let n = self.cst.node(node);
        let start = TokenIndex::new(n.first_token.value() + 1);
        let end = TokenIndex::new(n.last_token.value() + 1);

        let (s, span) = self.normalize_ident(start, end);
        (self.intern_ident(s), span.size())
    }

    fn block_label_name(&self, node: IrNodeIndex) -> IdentifierId {
        let n = self.cst.node(node);
        let label = TokenIndex::new(n.first_token.value() + 1);
        let text = self.token_text(label);
        self.intern_ident(&text)
    }

    fn children_of(&self, node: IrNodeIndex) -> impl Iterator<Item = IrNodeIndex> + '_ {
        self.cst.children_of(node).iter().filter_map(|c| match c {
            super::cst::CstChild::Token(_) => None,
            super::cst::CstChild::Node(id) => Some(*id),
        })
    }

    fn first_child_of_kind(&self, node: IrNodeIndex, kind: NodeKind) -> Option<IrNodeIndex> {
        self.children_of(node)
            .find(|&c| self.cst.node(c).kind == kind)
    }

    fn has_child_of_kind(&self, node: IrNodeIndex, kind: NodeKind) -> bool {
        self.first_child_of_kind(node, kind).is_some()
    }

    fn is_type_node(&self, node: IrNodeIndex) -> bool {
        matches!(
            self.cst.node(node).kind,
            NodeKind::Type
                | NodeKind::UnitType
                | NodeKind::BoolType
                | NodeKind::NeverType
                | NodeKind::AnyType
                | NodeKind::IntegerType
                | NodeKind::FloatType
                | NodeKind::PtrType
                | NodeKind::ArrayType
                | NodeKind::MemrefType
                | NodeKind::TensorType
                | NodeKind::VecType
                | NodeKind::RegType
                | NodeKind::TupleType
                | NodeKind::ComplexType
                | NodeKind::IndexType
                | NodeKind::NoneType
                | NodeKind::OpaqueType
                | NodeKind::FuncType
                | NodeKind::NamedType
                | NodeKind::GenericType
                | NodeKind::TypeVal
                | NodeKind::TypeParam
        )
    }

    fn first_type_child(&self, node: IrNodeIndex) -> Option<IrNodeIndex> {
        self.children_of(node).find(|&c| self.is_type_node(c))
    }

    fn has_token_kind(&self, node: IrNodeIndex, kind: IrTokenKind) -> bool {
        let n = self.cst.node(node);
        (n.first_token.value()..=n.last_token.value())
            .any(|i| self.buf().get_kind(TokenIndex::new(i)) == kind)
    }

    fn find_token_pos(&self, node: IrNodeIndex, kind: IrTokenKind) -> Option<i32> {
        let n = self.cst.node(node);
        (n.first_token.value()..=n.last_token.value())
            .find(|&i| self.buf().get_kind(TokenIndex::new(i)) == kind)
    }

    fn find_arrow_pos(&self, node: IrNodeIndex) -> Option<i32> {
        let n = self.cst.node(node);
        (n.first_token.value()..=n.last_token.value())
            .find(|&i| self.token_kind(TokenIndex::new(i)) == IrTokenKind::Arrow)
    }

    fn derive_dialect_name(&self, token: TokenIndex) -> &'static str {
        // Dialect names are always 'static — look up from the registered dialect
        // whose name is a prefix of the token text.
        // Fall back to a leaked string only if no dialect claims it.
        let raw = self.token_text(token);
        // Strip leading '#' (attr sigil) or '!' (type sigil) — always trimmed
        // before dialect lookup regardless of context.
        let text = raw.trim_start_matches(['#', '!']);
        let prefix = if let Some(dot) = text.find('.') {
            &text[..dot]
        } else if let Some(under) = text.find('_') {
            &text[..under]
        } else {
            &text
        };

        self.find_converter(prefix)
            .map(|c| c.name())
            .unwrap_or_else(|| {
                let s = self.arena.alloc_str(prefix);
                unsafe { std::mem::transmute::<&str, &'static str>(s) }
            })
    }

    fn dialect_from_node(&self, node: IrNodeIndex) -> &'static str {
        let cn = self.cst.node(node);
        match cn.op_kind {
            OpKind::Plugin { dialect, .. } => dialect,
            OpKind::Unknown => self.derive_dialect_name(cn.first_token),
            OpKind::Resolved(_) => "",
        }
    }
}

// MARK: Converters
impl<'buf> IrConverter<'buf> {
    fn convert_module(
        &mut self,
        node: IrNodeIndex,
        block: BlockId,
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        let prev_block = self.cur_block;
        self.cur_block = block;
        let children: Vec<IrNodeIndex> = self.children_of(node).collect();

        // Module-level executable ops live directly in the enclosing module op's
        // block (a Graph region). Pass 1 pre-allocates their SSA results so
        // forward references between module-level ops resolve.
        let module_block = block;
        let module_ops: Vec<IrNodeIndex> = children
            .iter()
            .copied()
            .filter(|&c| self.cst.node(c).kind == NodeKind::Op)
            .collect();

        if !module_ops.is_empty() {
            self.graph_depth += 1;
            self.prealloc_graph_results(&module_ops, emitter);
            // graph_depth stays elevated for Pass 2 so convert_op reuses the
            // pre-allocated ValueIds.
        }

        // Pass 2 — convert all module items in declaration order. A top-level
        // `#const` parses as a `ConstAnnot` sibling *before* the `func.def` it
        // qualifies, so carry it forward to the next FuncDef.
        let mut pending_const = false;
        for child in children {
            match self.cst.node(child).kind {
                NodeKind::FuncDef => {
                    let is_const =
                        pending_const || self.has_child_of_kind(child, NodeKind::ConstAnnot);
                    pending_const = false;
                    let mut flags = FuncFlags::empty();
                    if is_const {
                        flags |= FuncFlags::CONST_EVAL;
                    }
                    self.convert_function(child, flags, emitter);
                }
                NodeKind::AttrAlias | NodeKind::TypeAlias => {
                    self.convert_alias(child, emitter);
                }
                NodeKind::DialectAttr => {
                    self.convert_dialect_alias(child, emitter);
                }
                // Nested `module @name { ... }` — a real op with its own symbol
                // table. Body items go into the nested module's block, not root.
                NodeKind::Module => {
                    let nested_block = self.build_nested_module(child, module_block);
                    self.convert_module(child, nested_block, emitter);
                }
                // Module-level ops — appended to the root module op's block.
                NodeKind::Op => {
                    if let Some(op_id) = self.convert_op(child, module_block, emitter) {
                        self.module.borrow_mut().append_op(module_block, op_id);
                    }
                }
                NodeKind::Error => {}
                NodeKind::ConstAnnot => pending_const = true,
                NodeKind::GlobalRef | NodeKind::AttrDict => {}
                _ => {
                    self.convert_dialect_module_item(child, emitter);
                }
            }
        }

        if !module_ops.is_empty() {
            self.graph_depth -= 1;
        }

        self.cur_block = prev_block;
    }

    /// Build a nested `module` op (own Graph region + block) under `parent_block`,
    /// flag it as a symbol table + symbol, and return its body block. The caller
    /// recurses into the returned block to convert the nested items.
    fn build_nested_module(&mut self, node: IrNodeIndex, parent_block: BlockId) -> BlockId {
        use crate::old_parser::op::OpFlags;

        let name_ref = self.first_child_of_kind(node, NodeKind::GlobalRef);
        let (name, name_token) = match name_ref {
            Some(n) => (self.global_ref_name(n).0, self.cst.node(n).first_token),
            None => (IdentifierId::INVALID, TokenIndex::INVALID),
        };

        let op_name = self.intern_string_lit("module");
        let mut op = Op::new(op_name);
        op.flags = OpFlags::ISOLATED_FROM_ABOVE
            | OpFlags::IS_SYMBOL_TABLE
            | OpFlags::IS_SYMBOL
            | OpFlags::HAS_GRAPH_REGION;
        op.sym_name = name;
        op.parent = parent_block;
        op.src_token = self.span(self.cst.node(node).first_token);
        op.op_name_token = self.span(name_token);
        let op_id = self.alloc_op(op);

        // Own Graph region + entry block — items insert here, not the root block.
        let region = self.module.borrow_mut().add_region(Region {
            blocks: Vec::new(),
            kind: RegionKind::Graph,
            parent: op_id,
            params: Vec::new(),
            ret: Vec::new(),
        });
        let label = self.intern_ident("<module>");
        let block = self.module.borrow_mut().add_block(Block {
            label,
            label_token: TokenSpanIndex::INVALID,
            args: Vec::new(),
            first: OpId::INVALID,
            last: OpId::INVALID,
            preds: Vec::new(),
            attrs: AttrId::INVALID,
            parent: region,
        });
        {
            let mut m = self.module.borrow_mut();
            m.region_mut(region).blocks.push(block);
            m.op_mut(op_id).regions.push(region);
            m.append_op(parent_block, op_id);
        }
        block
    }

    fn convert_dialect_module_item(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        let cn = self.cst.node(node);

        let dialect: &'static str = match cn.op_kind {
            OpKind::Plugin { dialect, .. } => dialect,
            OpKind::Resolved(_) => return,
            OpKind::Unknown => {
                // Only for ops that bypassed dialect registration
                // derive_dialect_name still needed here
                self.derive_dialect_name(cn.first_token)
            }
        };

        if let Some(c) = self.find_converter(dialect) {
            if c.convert_module_item(
                node,
                self.cst,
                &self.ctx,
                &mut self.module.borrow_mut(),
                emitter,
            ) {
                return;
            }
        }

        let kind = self.intern_string_lit(&format!("{}.decl", dialect));
        let name = self.intern_ident("<unknown>");
        self.module
            .borrow_mut()
            .dialect_decls
            .push(IrDialectDecl::unresolved(
                kind,
                dialect,
                name,
                cn.first_token.value(),
                cn.last_token.value(),
            ));
    }

    fn convert_function(
        &mut self,
        node: IrNodeIndex,
        flags: FuncFlags,
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        // Fresh, isolated scope — module-level SSA values are NOT visible inside
        // a function body (IsolatedFromAbove). This is what prevents module
        // value-ids leaking into functions.
        self.ssa_map.clear();
        self.block_map.clear();

        let name_ref = self.first_child_of_kind(node, NodeKind::GlobalRef);
        let name = name_ref
            .map(|n| self.global_ref_name(n).0)
            .unwrap_or_else(|| self.intern_ident("<unnamed>"));
        let name_token = name_ref
            .map(|n| self.cst.node(n).first_token)
            .unwrap_or(TokenIndex::INVALID);

        let (ret_ty, ret_type_tokens) = self.extract_return_types(node, emitter);
        let attrs = self.extract_attrs(node, emitter);
        let visibility = self.extract_func_visibility(node);

        // Build the FuncInfo detail record. Type params (`$T`) are NOT stored
        // separately — they're sugar for `%T : !type` params and live in
        // `params` (in source order). `type_params` stays empty for functions.
        let mut info = FuncInfo::new_empty(name, attrs);
        info.ret_ty = ret_ty;
        info.ret_type_tokens = ret_type_tokens;
        info.flags = flags;
        info.visibility = visibility;
        info.src_token = self.span(self.cst.node(node).first_token);
        info.name_token = self.span(name_token);
        let fid = self.module.borrow_mut().add_func(info);

        // Build the func op, register its symbol, append to the module block.
        // Flags (incl. ISOLATED_FROM_ABOVE) come from the func dialect, not
        // hardcoded here — same source as every other op's flags.
        let op_name = self.intern_string_lit("func.def");
        let op_flags = self
            .local_registry
            .find_dialect("func")
            .or_else(|| self.ctx.dialects.read().find_dialect("func"))
            .map(|d| d.flags("func.def"))
            .unwrap_or(OpFlags::empty());
        // Insert into the enclosing module's block (root or a nested `module`).
        let module_block = self.cur_block;
        let mut op = Op::new(op_name);
        op.detail = OpDetail::Func(fid);
        op.flags = op_flags;
        op.sym_name = name;
        op.parent = module_block;
        op.src_token = self.span(self.cst.node(node).first_token);
        // Point diagnostics (e.g. duplicate-symbol) at the full `@name`, not just
        // the leading `@` token.
        op.op_name_token = name_ref
            .map(|n| self.node_text_span(n))
            .unwrap_or_else(|| self.span(name_token));
        let op_id = self.alloc_op(op);
        {
            let mut m = self.module.borrow_mut();
            m.func_mut(fid).op = op_id;
            m.append_op(module_block, op_id);
        }

        let params = self.convert_params(node, emitter);
        // Trailing `...` in the param list → variadic signature.
        let variadic = self
            .first_child_of_kind(node, NodeKind::ParamList)
            .is_some_and(|list| self.has_child_of_kind(list, NodeKind::VariadicMarker));
        {
            let mut m = self.module.borrow_mut();
            let f = m.func_mut(fid);
            f.params = params;
            if variadic {
                f.flags |= FuncFlags::VARIADIC;
            }
        }

        if let Some(region) = self.first_child_of_kind(node, NodeKind::Region) {
            let body = self.convert_region(region, RegionKind::SsaCfg, op_id, emitter);
            let mut m = self.module.borrow_mut();
            m.func_mut(fid).body = body;
            m.op_mut(op_id).regions.push(body);
        }

        // Record type-param uses across the whole function (param types, return
        // types, body op type sigs). Done last so every `%T : !type` param and
        // body SSA def is already registered — `%T` in type position resolves
        // as a use, and an undeclared `%T` is reported.
        self.record_type_uses(node, emitter);
    }

    fn extract_return_types(
        &mut self,
        func_node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> (Vec<TypeId>, Vec<TokenSpanIndex>) {
        let mut types = Vec::new();
        let mut spans = Vec::new();
        for child in self.children_of(func_node).collect::<Vec<_>>() {
            match self.cst.node(child).kind {
                NodeKind::ParamList
                | NodeKind::Region
                | NodeKind::AttrDict
                | NodeKind::LocAnnot
                | NodeKind::GlobalRef
                | NodeKind::Visibility
                | NodeKind::FuncAttrs
                | NodeKind::ConstAnnot => continue,
                _ if self.is_type_node(child) => {
                    let span = self.span(self.cst.node(child).first_token);
                    spans.push(span);
                    types.push(self.convert_type(child, emitter));
                }
                _ => continue,
            }
        }
        (types, spans)
    }

    // == Params
    fn convert_params(
        &mut self,
        func_node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Vec<IrParam> {
        let Some(list) = self.first_child_of_kind(func_node, NodeKind::ParamList) else {
            return Vec::new();
        };

        // One ordered list. Every param is `%name : !ty`. A param typed `!type`
        // is a type param (identified later by `ty == TypeVal`); order is
        // preserved so `(%T: !type, %x: %T)` (dependent) works.
        self.children_of(list)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Param)
            .collect::<Vec<_>>()
            .into_iter()
            .enumerate()
            .map(|(i, p)| self.convert_param(p, i, emitter))
            .collect()
    }

    fn convert_param(
        &mut self,
        node: IrNodeIndex,
        index: usize,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrParam {
        let is_const = self.has_child_of_kind(node, NodeKind::ConstAnnot);

        let name_node = self.first_child_of_kind(node, NodeKind::ValueId);
        let (name, size) = name_node
            .map(|v| self.value_id_name(v))
            .unwrap_or_else(|| (self.intern_ident(&format!("param.{index}")), 0));
        // SSA-def diagnostic points at `%name` (the ValueId), not a leading
        // `#const`; fall back to the param node's first token if name absent.
        let name_first = name_node
            .map(|v| self.cst.node(v).first_token)
            .unwrap_or_else(|| self.cst.node(node).first_token);
        let name_token = name_node
            .map(|v| self.node_text_span(v))
            .unwrap_or(TokenSpanIndex::INVALID);

        let ty_node = self.first_type_child(node);
        let ty_token = self.span(
            ty_node
                .map(|t| self.cst.node(t).first_token)
                .unwrap_or(TokenIndex::INVALID),
        );
        let ty = ty_node
            .map(|t| self.convert_type(t, emitter))
            .unwrap_or(TypeId::INVALID);

        let id = self.alloc_value(
            ty,
            ValueDef::FuncParam {
                index: index as u32,
            },
            name,
            is_const,
            name_token,
        );
        self.define_ssa(name, id, (name_first, size), emitter);

        IrParam {
            value: id,
            ty,
            name,
            is_const,
            name_token,
            ty_token,
        }
    }

    // == Struct
    /// Build an `IrAggregateDef` from a `StructDef` CST node. `name`/`name_token`
    /// and generic `type_params` come from the alias LHS
    /// (`!Node(%T: !type) = struct.def {...}`).
    fn build_aggregate_def(
        &mut self,
        node: IrNodeIndex,
        name: IdentifierId,
        name_token: TokenSpanIndex,
        type_params: Vec<IrTypeParam>,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrAggregateDef {
        let attrs = self.extract_attrs(node, emitter);

        // Kind comes from the owning dialect (`struct`/`union`/…), keyed off the
        // def's keyword token — no hardcoded mapping here.
        let kw = self.token_text(self.cst.node(node).first_token);
        let op = format!("{kw}.def");
        let kind = self
            .local_registry
            .find_dialect(&kw)
            .or_else(|| self.ctx.dialects.read().find_dialect(&kw))
            .and_then(|d| d.aggregate_kind(&op))
            .unwrap_or(AggregateKind::Struct);

        // Field types reference the generic params (`%T`) declared on the LHS —
        // define them in a temporary scope so field-type `%T` uses resolve, then
        // restore (params don't leak past the aggregate body).
        let saved = self.push_type_param_scope(&type_params);
        let field_nodes: Vec<IrNodeIndex> = self
            .children_of(node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::AggregateField)
            .collect();
        let fields: Vec<IrAggregateField> = field_nodes
            .iter()
            .map(|&f| {
                if let Some(ty_node) = self.first_type_child(f) {
                    self.record_type_uses(ty_node, emitter);
                }
                self.convert_aggregate_field(f, emitter)
            })
            .collect();
        self.ssa_map = saved;

        // Member names must be unique — `union.def`/`struct.def` access is by
        // name, so a duplicate is ambiguous. (Repeated member *types* are fine,
        // e.g. two `!i32` views of a union.)
        let agg_name = self.get_ident(name).to_string();
        let mut seen: AHashSet<IdentifierId> = AHashSet::with_capacity(fields.len());
        for &fnode in &field_nodes {
            let tok = self.cst.node(fnode).first_token;
            let text = self.token_text(tok);
            let fname = self.intern_ident(&text);
            if !seen.insert(fname) {
                emitter
                    .error(tok, DuplicateAggregateField::message(&text, &agg_name))
                    .code(DuplicateAggregateField::CODE)
                    .set_primary_marker_len(text.len())
                    .emit()
                    .ok();
            }
        }

        IrAggregateDef {
            name,
            kind,
            type_params,
            fields,
            attrs,
            name_token,
        }
    }

    fn convert_aggregate_field(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrAggregateField {
        let n = self.cst.node(node);
        let name_tok = n.first_token;
        let text = self.token_text(name_tok);
        let name = self.intern_ident(&text);
        let name_token = self.span(name_tok);

        let ty_node = self.first_type_child(node);
        // Span the whole type (`!Node(%T)`), not just its first token, so
        // diagnostics underline the full type reference.
        let ty_token = ty_node
            .map(|t| self.node_text_span(t))
            .unwrap_or(TokenSpanIndex::INVALID);
        let ty = ty_node
            .map(|t| self.convert_type(t, emitter))
            .unwrap_or(TypeId::INVALID);

        IrAggregateField {
            name,
            ty,
            attrs: AttrId::INVALID,
            name_token,
            ty_token,
        }
    }

    // == Region
    fn convert_region(
        &mut self,
        node: IrNodeIndex,
        kind: RegionKind,
        parent_op: OpId,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> RegionId {
        let block_nodes: Vec<IrNodeIndex> = self
            .children_of(node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Block)
            .collect();

        let region = self.module.borrow_mut().add_region(Region {
            blocks: Vec::new(),
            kind,
            parent: parent_op,
            params: Vec::new(),
            ret: Vec::new(),
        });

        // Pass 1: allocate blocks (arena) and register labels → forward refs work.
        let mut block_ids: Vec<BlockId> = Vec::with_capacity(block_nodes.len());
        for &b in &block_nodes {
            let (label, label_tok) = self
                .first_child_of_kind(b, NodeKind::BlockLabel)
                .map(|l| (self.block_label_name(l), self.cst.node(l).first_token))
                .unwrap_or_else(|| (self.intern_ident("<block>"), TokenIndex::INVALID));
            let label_token = self.span(label_tok);
            let id = self.alloc_block(region, label, label_token);
            self.block_map.insert(label, id);
            block_ids.push(id);
        }

        // Graph regions: pre-pass registers every result-bind in ssa_map before
        // any block is processed, so forward references across blocks resolve.
        if kind == RegionKind::Graph {
            self.graph_depth += 1;
            self.prealloc_graph_results(&block_nodes, emitter);
        }

        // Pass 2: fill block contents.
        for (i, &block_node) in block_nodes.iter().enumerate() {
            self.convert_block_into(block_ids[i], block_node, emitter);
        }

        if kind == RegionKind::Graph {
            self.graph_depth -= 1;
        }

        region
    }

    /// Pre-pass for graph regions: walk every direct-child op of every block,
    /// allocate a `ValueId` for each result bind, and register it in `ssa_map`.
    ///
    /// Only processes ops at the top level of each block — nested region ops
    /// (e.g. a `func.closure` inside a graph block) have their own scope and
    /// are handled when that inner region is converted.
    fn prealloc_graph_results(
        &mut self,
        block_nodes: &[IrNodeIndex],
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        for &block_node in block_nodes {
            let op_nodes: Vec<IrNodeIndex> = self
                .children_of(block_node)
                .filter(|&c| self.cst.node(c).kind == NodeKind::Op)
                .collect();
            for op_node in op_nodes {
                let binds = self.extract_result_binds(op_node);
                for (i, ((name, size), token, vnode)) in binds.into_iter().enumerate() {
                    let name_token = self.node_text_span(vnode);
                    let id = self.alloc_value(
                        TypeId::INVALID,
                        ValueDef::OpResult {
                            op: OpId::INVALID,
                            index: i as u32,
                        },
                        name,
                        false,
                        name_token,
                    );
                    self.define_ssa(name, id, (token, size), emitter);
                }
            }
        }
    }

    // == Block
    fn convert_block_into(
        &mut self,
        block_id: BlockId,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        debug_assert!(block_id.is_valid());

        // Block args
        if let Some(args_node) = self.first_child_of_kind(node, NodeKind::BlockArgs) {
            let args = self.convert_block_args(args_node, block_id, emitter);
            self.module.borrow_mut().block_mut(block_id).args = args;
        }

        // Ops — collect first (convert_op needs &mut self), then append.
        let op_nodes: Vec<IrNodeIndex> = self
            .children_of(node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Op)
            .collect();
        for op_node in op_nodes {
            if let Some(op_id) = self.convert_op(op_node, block_id, emitter) {
                self.module.borrow_mut().append_op(block_id, op_id);
            }
        }
    }

    fn convert_block_args(
        &mut self,
        node: IrNodeIndex,
        block_id: BlockId,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Vec<ValueId> {
        self.children_of(node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::BlockArg)
            .collect::<Vec<_>>()
            .into_iter()
            .enumerate()
            .map(|(i, arg)| {
                let first_token = self.cst.node(arg).first_token;
                let value_node = self.first_child_of_kind(arg, NodeKind::ValueId);
                let (name, size) = value_node
                    .map(|v| self.value_id_name(v))
                    .unwrap_or_else(|| (self.intern_ident(&format!("arg.{i}")), 0));

                let ty = self
                    .first_type_child(arg)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);

                let name_token = value_node
                    .map(|v| self.node_text_span(v))
                    .unwrap_or(TokenSpanIndex::INVALID);
                let id = self.alloc_value(
                    ty,
                    ValueDef::BlockArg {
                        block: block_id,
                        index: i as u32,
                    },
                    name,
                    false,
                    name_token,
                );
                self.define_ssa(name, id, (first_token, size), emitter);
                id
            })
            .collect()
    }

    // == Op
    fn convert_op(
        &mut self,
        node: IrNodeIndex,
        block_id: BlockId,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<OpId> {
        let body = self.first_child_of_kind(node, NodeKind::OpBody)?;

        let is_const = self.has_child_of_kind(node, NodeKind::ConstAnnot);

        let (op_name, dialect_opt): (StringLiteralId, Option<&'static str>) =
            match self.cst.node(body).op_kind {
                OpKind::Plugin { op: name, dialect } => (name, Some(dialect)),
                OpKind::Resolved(id) => (StringLiteralId::new(id.value()), None),
                OpKind::Unknown => (self.reconstruct_op_name(body), None),
            };

        // Allocate the op id up front so result values and child regions can
        // reference it (no post-hoc fixup of OpResult.op needed for fresh values).
        let op_id = self.alloc_op(Op::new(op_name));

        let result_binds = self.extract_result_binds(node);
        let results: Vec<ValueId> = result_binds
            .into_iter()
            .enumerate()
            .map(|(i, ((name, size), token, vnode))| {
                // Inside a graph region the pre-pass already allocated this
                // ValueId and registered it in ssa_map — reuse it.
                if self.graph_depth > 0 {
                    if let Some(&id) = self.ssa_map.get(&name) {
                        return id;
                    }
                }
                let name_token = self.node_text_span(vnode);
                let id = self.alloc_value(
                    TypeId::INVALID, // filled by type inference pass
                    ValueDef::OpResult {
                        op: op_id,
                        index: i as u32,
                    },
                    name,
                    false,
                    name_token,
                );
                self.define_ssa(name, id, (token, size), emitter);
                id
            })
            .collect();

        // Point every result value at this op (covers graph-region reuse where
        // the pre-pass left `op = INVALID`).
        for &val_id in &results {
            if let ValueDef::OpResult { op, .. } =
                &mut self.module.borrow_mut().value_mut(val_id).def
            {
                *op = op_id;
            }
        }

        let operands_with_spans = self.convert_operands(body, dialect_opt, emitter);
        let operand_spans: Vec<TokenSpanIndex> =
            operands_with_spans.iter().map(|(_, s)| *s).collect();
        let operands: Vec<IrOperand> = operands_with_spans.into_iter().map(|(op, _)| op).collect();
        let attrs = self.extract_attrs_with_predicate(body, emitter);
        let type_sig = self.convert_type_sig(body, emitter);
        let loc = self.extract_loc(node);
        let op_name_str = self.module.borrow().get_string(op_name).to_owned();
        // `type.const !i32` carries its type ARGUMENT (not a result type) after the
        // op name, which the generic sig builder places in `outputs`. Move it to
        // `inputs` so Pass-1 inference doesn't mistake it for the result type — the
        // type dialect's infer hook types the result as `!type`.
        let type_sig = if op_name_str == "type.const" {
            type_sig.map(|sig| crate::old_parser::ir::types::IrTypeSig {
                inputs: sig.outputs,
                outputs: Vec::new(),
            })
        } else {
            type_sig
        };
        // Structural/semantic flags for this op, from its dialect.
        let op_flags = dialect_opt
            .and_then(|d| {
                self.local_registry
                    .find_dialect(d)
                    .or_else(|| self.ctx.dialects.read().find_dialect(d))
            })
            .map(|d| d.flags(&op_name_str))
            .unwrap_or(OpFlags::empty());
        let region_kind = if op_flags.contains(OpFlags::HAS_ASM_REGION) {
            RegionKind::Asm
        } else if op_flags.contains(OpFlags::HAS_GRAPH_REGION) {
            RegionKind::Graph
        } else if op_flags.contains(OpFlags::HAS_CALLABLE_REGION) {
            RegionKind::Callable
        } else {
            RegionKind::SsaCfg
        };
        let regions: Vec<RegionId> = self
            .children_of(body)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Region)
            .collect::<Vec<_>>()
            .into_iter()
            .map(|r| {
                let saved_blocks = std::mem::take(&mut self.block_map);
                // For callable regions: extract closure params from the OpBody's
                // ParamList, register them in ssa_map so inner ops can resolve them,
                // then restore ssa_map after the region so params don't leak out.
                let (params, ret, saved_ssa) = if region_kind == RegionKind::Callable {
                    let saved = self.ssa_map.clone();
                    let p = self.convert_params(body, emitter);
                    // The bare `-> !Ret` type node(s) under OpBody = the region's
                    // declared return signature.
                    let ret: Vec<TypeId> = self
                        .children_of(body)
                        .filter(|&c| self.is_type_node(c))
                        .map(|c| self.convert_type(c, emitter))
                        .collect();
                    (p, ret, Some(saved))
                } else {
                    (Vec::new(), Vec::new(), None)
                };
                let rid = self.convert_region(r, region_kind, op_id, emitter);
                {
                    let mut m = self.module.borrow_mut();
                    let region = m.region_mut(rid);
                    region.params = params;
                    region.ret = ret;
                }
                self.block_map = saved_blocks;
                if let Some(s) = saved_ssa {
                    self.ssa_map = s;
                }
                rid
            })
            .collect();

        let src_token = self.span(self.cst.node(body).first_token);
        {
            let mut m = self.module.borrow_mut();
            let op = m.op_mut(op_id);
            op.dialect = dialect_opt;
            op.operands = operands;
            op.operand_spans = operand_spans;
            op.results = results;
            op.regions = regions;
            op.attrs = attrs;
            op.type_sig = type_sig;
            op.loc = loc;
            op.src_token = src_token;
            op.op_name_token = src_token;
            op.parent = block_id;
            op.is_const = is_const;
            op.flags = op_flags;
        }

        Some(op_id)
    }

    fn reconstruct_op_name(&self, body: IrNodeIndex) -> StringLiteralId {
        let n = self.cst.node(body);
        let (s, _) = self.normalize_ident(n.first_token, TokenIndex::new(n.last_token.value()));
        self.intern_string_lit(s)
    }

    fn extract_result_binds(
        &self,
        op_node: IrNodeIndex,
    ) -> Vec<((IdentifierId, usize), TokenIndex, IrNodeIndex)> {
        let Some(bind) = self.first_child_of_kind(op_node, NodeKind::ResultBind) else {
            return Vec::new();
        };
        self.children_of(bind)
            .filter(|&c| self.cst.node(c).kind == NodeKind::ValueId)
            .map(|c| (self.value_id_name(c), self.cst.node(c).first_token, c))
            .collect()
    }

    // == Operands

    fn convert_operands(
        &mut self,
        body: IrNodeIndex,
        parent_dialect: Option<&'static str>,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Vec<(IrOperand, TokenSpanIndex)> {
        self.children_of(body)
            .collect::<Vec<_>>()
            .into_iter()
            .filter_map(|c| {
                let first_token = self.cst.node(c).first_token;
                let operand = match self.cst.node(c).kind {
                NodeKind::ValueId => {
                    let (name, size) = self.value_id_name(c);
                    self.use_ssa(name, (first_token, size), emitter)
                        .map(IrOperand::Ssa)
                }
                NodeKind::GlobalRef => Some(IrOperand::Global(self.global_ref_name(c).0)),
                // Physical register name — arm64.from_ir x0, arm64.add x0 x1 …
                //
                // RegName has one Identifier token (no prefix).  normalize_ident
                // iterates start..end exclusive, so end must be last_token + 1.
                NodeKind::RegName => {
                    let cn = self.cst.node(c);
                    let end = TokenIndex::new(cn.last_token.value() + 1);
                    let (id, _) = self.assemble_ident(cn.first_token, end);
                    Some(IrOperand::PhysReg(id))
                }
                // Register list operand — `{v0.2d, v1.2d, v2.2d}`
                NodeKind::AsmRegList => {
                    let regs: SmallVec<[IdentifierId; 4]> = self
                        .children_of(c)
                        .filter_map(|rc| {
                            if self.cst.node(rc).kind != NodeKind::RegName {
                                return None;
                            }
                            let rn = self.cst.node(rc);
                            let end = TokenIndex::new(rn.last_token.value() + 1);
                            let (id, _) = self.assemble_ident(rn.first_token, end);
                            Some(id)
                        })
                        .collect();
                    Some(IrOperand::RegList(regs))
                }
                // Symbolic immediate — condition code (`eq`, `ne`, …) or barrier
                // option (`ish`, `sy`, …).  Carries a single Identifier token;
                // intern it and store as `IrOperand::SymImm`.
                NodeKind::AsmSymImm => {
                    let cn = self.cst.node(c);
                    let end = TokenIndex::new(cn.last_token.value() + 1);
                    let (id, _) = self.assemble_ident(cn.first_token, end);
                    Some(IrOperand::SymImm(id))
                }
                // Memory address operand — `[Rn]`, `[Rn, #imm]`, `[Rn, Rm]`, `[Rn, #imm]!`
                NodeKind::AsmMemAddr => {
                    self.convert_mem_addr(c, emitter)
                }
                NodeKind::Literal => self.convert_literal_node(c, emitter),
                NodeKind::NegLiteral => self.convert_neg_literal(c, emitter),
                // BlockRef: `^label` or `^label(%args...)` or `^label: val` (phi).
                // The BlockLabel child holds the name; remaining children are args.
                NodeKind::BlockRef => {
                    let label_node = self.first_child_of_kind(c, NodeKind::BlockLabel)?;
                    let label = self.block_label_name(label_node);

                    let mut args: Vec<IrOperand> = Vec::new();
                    let mut arg_spans: Vec<TokenSpanIndex> = Vec::new();
                    for cc in self.children_of(c).collect::<Vec<_>>() {
                        let operand = match self.cst.node(cc).kind {
                            NodeKind::ValueId => {
                                let (name, size) = self.value_id_name(cc);
                                let token = self.cst.node(cc).first_token;
                                self.use_ssa(name, (token, size), emitter).map(IrOperand::Ssa)
                            }
                            NodeKind::GlobalRef => {
                                Some(IrOperand::Global(self.global_ref_name(cc).0))
                            }
                            NodeKind::Literal => self.convert_literal_node(cc, emitter),
                            NodeKind::NegLiteral => self.convert_neg_literal(cc, emitter),
                            _ => None, // BlockLabel itself and syntax tokens
                        };
                        if let Some(operand) = operand {
                            args.push(operand);
                            arg_spans.push(self.node_text_span(cc));
                        }
                    }

                    Some(IrOperand::BlockRef { label, args, arg_spans })
                }
                // Inline dialect attr used as an operand — e.g. `#affine.map(...) -> expr`
                // appearing inside `affine.apply`, loop bounds, etc.
                NodeKind::DialectAttr => {
                    // first_token is '#'; skip it to get "affine" from "affine.map"
                    let cn_first = self.cst.node(c).first_token;
                    let name_token = TokenIndex::new(cn_first.value() + 1);
                    let dialect = self.derive_dialect_name(name_token);
                    let converter = self.find_converter(dialect)?;
                    let attr = {
                        let mut module = self.module.borrow_mut();
                        converter.convert_attr_value(c, &self.cst, &self.ctx, &mut *module)
                    }?;
                    match attr {
                        IrAttrValue::Dialect { name, dialect: d, payload, .. } => {
                            let cn = self.cst.node(c);
                            Some(IrOperand::Dialect {
                                kind: name,
                                dialect: d,
                                first_token: cn.first_token.value(),
                                last_token: cn.last_token.value(),
                                payload,
                                resolved: true,
                            })
                        }
                        _ => None,
                    }
                }
                NodeKind::AttrDict
                | NodeKind::TypeSig
                | NodeKind::CastTypeSig
                | NodeKind::ArithPredicate  // extracted separately into attrs
                | NodeKind::Region
                | NodeKind::ParamList       // closure params — stored in Region::params
                | NodeKind::ConstAnnot
                | NodeKind::LocAnnot => None,
                k if k.is_type() => None, // bare type nodes (e.g. `-> !i32` return annotation on func.closure)
                _ => {
                    let cn = self.cst.node(c);

                    let dialect: &'static str = match cn.op_kind {
                        OpKind::Plugin { dialect, .. } => dialect,
                        OpKind::Unknown => parent_dialect
                            .unwrap_or_else(|| self.derive_dialect_name(cn.first_token)),
                        OpKind::Resolved(_) => return None,
                    };

                    let kind = self.intern_string_lit(&format!("{}.operand", dialect));

                    Some(IrOperand::Dialect {
                        kind,
                        dialect,
                        first_token: cn.first_token.value(),
                        last_token: cn.last_token.value(),
                        payload: pack_ids(-1, -1),
                        resolved: false,
                    })
                }
                }; // end match on node kind
                let _ = first_token;
                operand.map(|op| (op, self.node_text_span(c)))
            })
            .collect()
    }

    // == Literals

    /// Convert an `AsmMemAddr` CST node to `IrOperand::MemAddr`.
    ///
    /// Children (in order):
    ///   - `RegName`   — base register (required)
    ///   - `Literal` / `NegLiteral`  — immediate offset (optional)
    ///   - `RegName`   — register offset (optional)
    ///   - `ValueId`   — SSA value offset, IR form `[x0 + %val]` (optional)
    ///   - `AsmShift`  — shift/extend on reg_offset, e.g. `LSL #2` (optional)
    ///   - `AsmPreIndex` — `!` writeback marker (optional)
    fn convert_mem_addr(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<IrOperand> {
        let mut children = self.children_of(node).collect::<Vec<_>>();
        let mut iter = children.drain(..);

        // Base register — first RegName child.
        let base_node = iter.next()?;
        if self.cst.node(base_node).kind != NodeKind::RegName {
            return None;
        }
        let cn = self.cst.node(base_node);
        let end = TokenIndex::new(cn.last_token.value() + 1);
        let (base, _) = self.assemble_ident(cn.first_token, end);

        let mut imm_offset: Option<(IntId, bool)> = None;
        let mut reg_offset: Option<IdentifierId> = None;
        let mut reg_shift: Option<(IdentifierId, IntId)> = None;
        let mut ssa_offset: Option<ValueId> = None;
        let mut pre_index = false;

        for child in iter {
            match self.cst.node(child).kind {
                NodeKind::Literal | NodeKind::NegLiteral => {
                    if let Some(op) = self.convert_literal_node(child, emitter) {
                        if let IrOperand::IntLit { id, neg, .. } = op {
                            imm_offset = Some((id, neg));
                        }
                    }
                }
                NodeKind::RegName => {
                    let cn = self.cst.node(child);
                    let end = TokenIndex::new(cn.last_token.value() + 1);
                    let (id, _) = self.assemble_ident(cn.first_token, end);
                    reg_offset = Some(id);
                }
                NodeKind::ValueId => {
                    let (name, size) = self.value_id_name(child);
                    let token = self.cst.node(child).first_token;
                    ssa_offset = self.use_ssa(name, (token, size), emitter);
                }
                NodeKind::AsmShift => {
                    // Tokens inside the node: <keyword> [#] <int_literal>
                    // first_token = shift keyword identifier
                    // last_token  = integer literal (shift amount)
                    let cn = self.cst.node(child);
                    let kw_tok = cn.first_token;
                    let (kind_id, _) =
                        self.assemble_ident(kw_tok, TokenIndex::new(kw_tok.value() + 1));
                    let amt_payload = self.token_info_payload(cn.last_token);
                    let amount_id = IntId::new(amt_payload);
                    reg_shift = Some((kind_id, amount_id));
                }
                NodeKind::AsmPreIndex => {
                    pre_index = true;
                }
                _ => {}
            }
        }

        Some(IrOperand::MemAddr {
            base,
            imm_offset,
            reg_offset,
            reg_shift,
            ssa_offset,
            pre_index,
        })
    }

    fn convert_literal_node(
        &self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<IrOperand> {
        let n = self.cst.node(node);

        let ty = self
            .first_type_child(node)
            .map(|t| self.convert_type(t, emitter))
            .unwrap_or(TypeId::INVALID);

        // `eat_literal` embeds negative literals as Literal nodes where
        // first_token == Minus and first_token+1 == the actual number.
        // Delegate to convert_neg_literal for this case.
        if self.token_kind(n.first_token) == IrTokenKind::Minus {
            return self.convert_neg_literal(node, emitter);
        }

        let payload = self.token_info_payload(n.first_token);
        match self.token_kind(n.first_token) {
            IrTokenKind::IntLiteral => Some(IrOperand::IntLit {
                id: IntId::new(payload),
                ty,
                neg: false,
            }),
            IrTokenKind::FloatLiteral => Some(IrOperand::RealLit {
                id: RealId::new(payload),
                ty,
                neg: false,
            }),
            IrTokenKind::TrueBoolLiteral => Some(IrOperand::BoolLit(true)),
            IrTokenKind::FalseBoolLiteral => Some(IrOperand::BoolLit(false)),
            IrTokenKind::StringLiteral => Some(IrOperand::StrLit(StringLiteralId::new(payload))),
            _ => None,
        }
    }

    fn convert_neg_literal(
        &self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<IrOperand> {
        let n = self.cst.node(node);
        let num_token = TokenIndex::new(n.first_token.value() + 1);

        let ty = self
            .first_type_child(node)
            .map(|t| self.convert_type(t, emitter))
            .unwrap_or(TypeId::INVALID);

        let payload = self.token_info_payload(num_token);
        match self.token_kind(num_token) {
            IrTokenKind::IntLiteral => Some(IrOperand::IntLit {
                id: IntId::new(payload),
                ty,
                neg: true,
            }),
            IrTokenKind::FloatLiteral => Some(IrOperand::RealLit {
                id: RealId::new(payload),
                ty,
                neg: true,
            }),
            _ => None,
        }
    }

    // == Types

    fn convert_type(&self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) -> TypeId {
        if let Some(ty) = self.build_ir_type(node, emitter) {
            self.ctx.intern_type(ty)
        } else {
            TypeId::INVALID
        }
    }

    fn build_ir_type(
        &self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<IrType> {
        let kind = self.cst.node(node).kind;

        Some(match kind {
            NodeKind::UnitType => IrType::Unit,
            NodeKind::BoolType => IrType::Bool,
            NodeKind::NeverType => IrType::Never,
            NodeKind::AnyType => IrType::Any,
            NodeKind::TypeVal => IrType::TypeVal,

            // `%T` — type-param reference (value of `!type` in type position).
            // first_token is `%`; ident at +1.
            NodeKind::TypeParam => {
                let n = self.cst.node(node);
                let ident_tok = TokenIndex::new(n.first_token.value() + 1);
                let text = self.token_text(ident_tok);
                IrType::TypeParam(self.intern_ident(&text))
            }

            NodeKind::IntegerType => {
                // first_token is '!' (Bang); the type name identifier is at first_token + 1.
                let n = self.cst.node(node);
                let name_tok = TokenIndex::new(n.first_token.value() + 1);
                let text = self.token_text(name_tok);
                let bits = text.trim_start_matches('i').parse::<u32>().unwrap_or(32);
                IrType::Integer(bits)
            }
            NodeKind::FloatType => {
                // first_token is '!' (Bang); the type name identifier is at first_token + 1.
                let n = self.cst.node(node);
                let name_tok = TokenIndex::new(n.first_token.value() + 1);
                let text = self.token_text(name_tok);
                let fk = match text.as_str() {
                    "f16" => FloatKind::F16,
                    "bf16" => FloatKind::BF16,
                    "f32" => FloatKind::F32,
                    "f64" => FloatKind::F64,
                    "f80" => FloatKind::F80,
                    "f128" => FloatKind::F128,
                    "ppc_f128" => FloatKind::PpcF128,
                    _ => FloatKind::F64,
                };
                IrType::Float(fk)
            }
            NodeKind::PtrType => {
                let inner = self
                    .first_type_child(node)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);
                IrType::Ptr(inner)
            }
            NodeKind::ArrayType => {
                let elem = self
                    .first_type_child(node)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);
                let dim = self.scan_array_dim(node);
                IrType::Array(elem, dim)
            }
            NodeKind::VecType => {
                let elem = self
                    .first_type_child(node)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);
                let dim = self.scan_vec_dim(node);
                IrType::Vec(elem, dim)
            }
            NodeKind::TupleType => {
                let elems: Vec<TypeId> = self
                    .children_of(node)
                    .filter(|&c| self.is_type_node(c))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|c| self.convert_type(c, emitter))
                    .collect();
                IrType::Tuple(elems)
            }
            NodeKind::ComplexType => {
                let inner = self
                    .first_type_child(node)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);
                IrType::Complex(inner)
            }
            NodeKind::IndexType => IrType::Index,
            NodeKind::NoneType => IrType::None,
            NodeKind::OpaqueType => {
                // Token layout: opaque < "namespace" , "data" >
                // Scan tokens for the two string literals.
                let n = self.cst.node(node);
                let mut strings: Vec<StringLiteralId> = Vec::new();
                for i in n.first_token.value()..=n.last_token.value() {
                    let t = TokenIndex::new(i);
                    if self.token_kind(t) == IrTokenKind::StringLiteral {
                        let payload = self.token_info_payload(t);
                        strings.push(StringLiteralId::new(payload));
                    }
                }
                let namespace = strings
                    .first()
                    .copied()
                    .unwrap_or_else(|| self.intern_string_lit(""));
                let data = strings
                    .get(1)
                    .copied()
                    .unwrap_or_else(|| self.intern_string_lit(""));
                IrType::Opaque { namespace, data }
            }

            NodeKind::FuncType => {
                // !fn<(!T, !U) -> !V>
                // All type children before Arrow = inputs, after Arrow = outputs
                let arrow_pos = self.find_arrow_pos(node).unwrap_or(i32::MAX);

                let type_nodes: Vec<_> = self
                    .children_of(node)
                    .filter(|&c| self.is_type_node(c))
                    .collect();

                let (ins, outs): (Vec<_>, Vec<_>) = type_nodes
                    .iter()
                    .partition(|&&t| self.cst.node(t).first_token.value() < arrow_pos);

                let inputs: Vec<TypeId> = ins
                    .iter()
                    .map(|&&t| self.convert_type(t, emitter))
                    .collect();
                let outputs: Vec<TypeId> = outs
                    .iter()
                    .map(|&&t| self.convert_type(t, emitter))
                    .collect();

                IrType::FuncType { inputs, outputs }
            }

            NodeKind::RegType => {
                // !reg<ClassName> — ClassName stored as Named
                let n = self.cst.node(node);
                let class_tok = TokenIndex::new(n.first_token.value() + 1); // skip reg
                let text = self.token_text(class_tok);
                let name = self.intern_ident(&text);
                // Store as Generic with the class name — no special IrType variant needed
                let class_ty = self.ctx.intern_type(IrType::Named(name));
                IrType::Generic(self.intern_ident("reg"), vec![IrTypeArg::Type(class_ty)])
            }
            NodeKind::MemrefType => {
                let elem = self
                    .first_type_child(node)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);
                let dims = self.scan_memref_dims(node);
                let attrs = self
                    .first_child_of_kind(node, NodeKind::AttrDict)
                    .map(|dict| self.extract_attrs_from_dict(dict, emitter))
                    .unwrap_or(AttrId::INVALID);
                IrType::Memref(elem, dims, attrs)
            }
            NodeKind::TensorType => {
                let elem = self
                    .first_type_child(node)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);
                let dims = self.scan_tensor_dims(node);
                IrType::Tensor(elem, dims)
            }
            NodeKind::NamedType => {
                let n = self.cst.node(node);
                // first_token is `!` (Bang); name is the next token
                let name_tok = TokenIndex::new(n.first_token.value() + 1);
                let text = self.token_text(name_tok);
                let name = self.intern_ident(&text);
                IrType::Named(name)
            }
            NodeKind::GenericType => {
                // !Name<arg, ...> — first token is `!` (Bang), name is first_token + 1
                let n = self.cst.node(node);
                let name_tok = TokenIndex::new(n.first_token.value() + 1);
                let name_text = self.token_text(name_tok);
                let name = self.intern_ident(&name_text);
                let children: Vec<_> = self.children_of(node).collect();
                let args: Vec<IrTypeArg> = children
                    .into_iter()
                    .filter_map(|c| {
                        let ck = self.cst.node(c).kind;
                        if self.is_type_node(c) {
                            Some(IrTypeArg::Type(self.convert_type(c, emitter)))
                        } else if matches!(ck, NodeKind::AttrEntry | NodeKind::DialectAttr) {
                            Some(IrTypeArg::Attr(self.convert_attr_value(c, emitter)))
                        } else {
                            None
                        }
                    })
                    .collect();
                IrType::Generic(name, args)
            }
            NodeKind::Type => {
                return self
                    .first_type_child(node)
                    .and_then(|t| self.build_ir_type(t, emitter));
            }
            _ => {
                let dialect = self.dialect_from_node(node);

                if !dialect.is_empty() {
                    if let Some(c) = self.find_converter(dialect) {
                        if let Some(ty_id) =
                            c.convert_type(node, self.cst, &self.ctx, &mut self.module.borrow_mut())
                        {
                            // Already interned by the dialect converter
                            return self.ctx.get_type(ty_id).cloned();
                        }
                    }
                }

                let kind = self.intern_string_lit(&format!("{}.type", dialect));
                IrType::Dialect {
                    kind,
                    dialect,
                    payload: pack_ids(-1, -1),
                }
            }
        })
    }

    fn scan_array_dim(&self, node: IrNodeIndex) -> ArrayDim {
        let n = self.cst.node(node);
        for i in n.first_token.value()..=n.last_token.value() {
            let t = TokenIndex::new(i);
            match self.token_kind(t) {
                IrTokenKind::IntLiteral => {
                    let v = self.token_text(t).parse::<u64>().unwrap_or(0);
                    return ArrayDim::Fixed(v);
                }
                IrTokenKind::Question => return ArrayDim::Dynamic,
                // `%N` const-generic dim — ident follows the sigil.
                IrTokenKind::Percentage => {
                    let name = self.intern_ident(&self.token_text(TokenIndex::new(i + 1)));
                    return ArrayDim::Param(name);
                }
                _ => {}
            }
        }
        ArrayDim::Dynamic
    }

    fn scan_vec_dim(&self, node: IrNodeIndex) -> VecDim {
        let n = self.cst.node(node);
        let mut scalable = false;
        for i in n.first_token.value()..=n.last_token.value() {
            let t = TokenIndex::new(i);
            match self.token_kind(t) {
                IrTokenKind::LBracket => {
                    scalable = true;
                }
                IrTokenKind::IntLiteral => {
                    let v = self.token_text(t).parse::<u32>().unwrap_or(0);
                    if scalable {
                        return VecDim::Scalable(v);
                    } else {
                        return VecDim::Fixed(v);
                    }
                }
                IrTokenKind::Percentage => {
                    let name = self.intern_ident(&self.token_text(TokenIndex::new(i + 1)));
                    return VecDim::Param(name);
                }
                _ => {}
            }
        }
        VecDim::Fixed(0)
    }

    fn scan_memref_dims(&self, node: IrNodeIndex) -> Vec<MemrefDim> {
        let mut dims = Vec::new();
        let n = self.cst.node(node);
        // Stop before AttrDict child so `space = 1` doesn't become a Fixed dim.
        let stop = self
            .first_child_of_kind(node, NodeKind::AttrDict)
            .map(|c| self.cst.node(c).first_token.value())
            .unwrap_or(n.last_token.value() + 1);
        for i in n.first_token.value()..stop {
            let t = TokenIndex::new(i);
            match self.token_kind(t) {
                IrTokenKind::IntLiteral => {
                    let v = self.token_text(t).parse::<u64>().unwrap_or(0);
                    dims.push(MemrefDim::Fixed(v));
                }
                IrTokenKind::Question => {
                    dims.push(MemrefDim::Dynamic);
                }
                _ => {}
            }
        }
        dims
    }

    fn scan_tensor_dims(&self, node: IrNodeIndex) -> Vec<TensorDim> {
        let mut dims = Vec::new();
        let n = self.cst.node(node);
        for i in n.first_token.value()..=n.last_token.value() {
            let t = TokenIndex::new(i);
            match self.token_kind(t) {
                IrTokenKind::IntLiteral => {
                    let v = self.token_text(t).parse::<u64>().unwrap_or(0);
                    dims.push(TensorDim::Fixed(v));
                }
                IrTokenKind::Question => {
                    dims.push(TensorDim::Dynamic);
                }
                IrTokenKind::Percentage => {
                    let name = self.intern_ident(&self.token_text(TokenIndex::new(i + 1)));
                    dims.push(TensorDim::Param(name));
                }
                _ => {}
            }
        }
        dims
    }

    // == Type signature
    fn convert_type_sig(
        &mut self,
        body: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<IrTypeSig> {
        // CastTypeSig: `: !src to !dst` — first Type = input, second = output.
        if let Some(cast_node) = self.first_child_of_kind(body, NodeKind::CastTypeSig) {
            return self.build_cast_type_sig(cast_node, emitter);
        }
        if let Some(sig_node) = self.first_child_of_kind(body, NodeKind::TypeSig) {
            return self.build_type_sig_from_node(sig_node, emitter);
        }

        // Callable ops (e.g. `func.closure`) carry their params in `ParamList`
        // (→ `Region::params`) and a bare `-> !Ret` type node under OpBody. That
        // return type is recorded on the region (`Region::ret`), NOT as a
        // type-sig — a closure op's *result* is the `!fn(...)` value, not its
        // return type, so it must not flow through the generic result-typing path.
        if self
            .first_child_of_kind(body, NodeKind::ParamList)
            .is_some()
        {
            return None;
        }

        let type_nodes: Vec<IrNodeIndex> = self
            .children_of(body)
            .filter(|&c| self.is_type_node(c))
            .collect();

        if type_nodes.is_empty() {
            return None;
        }

        if self.has_token_kind(body, IrTokenKind::Arrow) && type_nodes.len() >= 2 {
            let arrow_pos = self.find_arrow_pos(body).unwrap_or(i32::MAX);

            let (before, after): (Vec<_>, Vec<_>) = type_nodes
                .iter()
                .partition(|&&t| self.cst.node(t).first_token.value() < arrow_pos);

            Some(IrTypeSig {
                inputs: before
                    .iter()
                    .map(|&&t| self.convert_type(t, emitter))
                    .collect(),
                outputs: after
                    .iter()
                    .map(|&&t| self.convert_type(t, emitter))
                    .collect(),
            })
        } else {
            Some(IrTypeSig {
                inputs: Vec::new(),
                outputs: type_nodes
                    .iter()
                    .map(|&t| self.convert_type(t, emitter))
                    .collect(),
            })
        }
    }

    fn build_type_sig_from_node(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<IrTypeSig> {
        let arrow_pos = self.find_arrow_pos(node).unwrap_or(i32::MAX);

        let type_nodes: Vec<_> = self
            .children_of(node)
            .filter(|&c| self.is_type_node(c))
            .collect();

        if type_nodes.is_empty() {
            return None;
        }

        let (before, after): (Vec<_>, Vec<_>) = type_nodes
            .iter()
            .partition(|&&t| self.cst.node(t).first_token.value() < arrow_pos);

        Some(IrTypeSig {
            inputs: before
                .iter()
                .map(|&&t| self.convert_type(t, emitter))
                .collect(),
            outputs: after
                .iter()
                .map(|&&t| self.convert_type(t, emitter))
                .collect(),
        })
    }

    /// Build a type sig from a `CastTypeSig` node (`: !src to !dst`).
    /// First child Type = input (src), second child Type = output (dst).
    fn build_cast_type_sig(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<IrTypeSig> {
        let type_nodes: Vec<_> = self
            .children_of(node)
            .filter(|&c| self.is_type_node(c))
            .collect();

        match type_nodes.as_slice() {
            [src, dst] => Some(IrTypeSig {
                inputs: vec![self.convert_type(*src, emitter)],
                outputs: vec![self.convert_type(*dst, emitter)],
            }),
            [single] => Some(IrTypeSig {
                inputs: Vec::new(),
                outputs: vec![self.convert_type(*single, emitter)],
            }),
            _ => None,
        }
    }

    // == Attr / Meta / Loc
    fn extract_attrs(&self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) -> AttrId {
        let Some(dict) = self.first_child_of_kind(node, NodeKind::AttrDict) else {
            return AttrId::INVALID;
        };
        self.extract_attrs_from_dict(dict, emitter)
    }

    /// Like `extract_attrs` but also folds an `ArithPredicate` child node
    /// into the attr dict as `predicate = "<keyword>"`.
    fn extract_attrs_with_predicate(
        &self,
        body: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> AttrId {
        // Collect base attrs from AttrDict (may be none).
        let mut entries: Vec<(IrAttrKey, IrAttrValue)> =
            if let Some(dict) = self.first_child_of_kind(body, NodeKind::AttrDict) {
                let base = self.extract_attrs_from_dict(dict, emitter);
                if base.is_valid() {
                    self.ctx
                        .get_attr(base)
                        .map(|d| d.iter().cloned().collect())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

        // If there is an ArithPredicate child, add "predicate" = Str(keyword).
        if let Some(pred_node) = self.first_child_of_kind(body, NodeKind::ArithPredicate) {
            let cn = self.cst.node(pred_node);
            let span = self.span(cn.first_token);
            let text = self.token_text(cn.first_token);
            let key = IrAttrKey::Ident(self.intern_ident("predicate"), span);
            let val = IrAttrValue::Str(self.intern_string_lit(&text), span);
            entries.push((key, val));
        }

        if entries.is_empty() {
            AttrId::INVALID
        } else {
            self.ctx.intern_attr(entries.into_boxed_slice())
        }
    }

    /// Walk an `AttrDict` node directly, pairing key siblings with their
    /// following `AttrEntry` / `DialectAttr` siblings.
    ///
    /// CST layout inside `AttrDict`:
    /// ```text
    ///   Name "cc"  AttrEntry { Literal "sysv_amd64" }
    ///   Name "pure" AttrEntry { Literal "true" }
    ///   DialectAttr { ... }   ← standalone (key derived from name inside)
    /// ```
    fn extract_attrs_from_dict(
        &self,
        dict: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> AttrId {
        let dict_children: Vec<_> = self.children_of(dict).collect();
        let mut entries: Vec<(IrAttrKey, IrAttrValue)> = Vec::new();
        let mut i = 0;
        while i < dict_children.len() {
            let child = dict_children[i];
            let ck = self.cst.node(child).kind;
            match ck {
                // Key node — next sibling should be the AttrEntry value.
                NodeKind::Name | NodeKind::Literal | NodeKind::GlobalRef => {
                    let key = self.node_as_attr_key(child);
                    let value = if i + 1 < dict_children.len() {
                        let next = dict_children[i + 1];
                        let nk = self.cst.node(next).kind;
                        if matches!(nk, NodeKind::AttrEntry | NodeKind::DialectAttr) {
                            i += 1; // consume value node
                            self.convert_attr_value(next, emitter)
                        } else {
                            IrAttrValue::Unit(self.span(self.cst.node(next).first_token))
                        }
                    } else {
                        IrAttrValue::Unit(TokenSpanIndex::INVALID)
                    };
                    entries.push((key, value));
                }
                // Standalone DialectAttr without a separate key — derive key from name.
                NodeKind::DialectAttr => {
                    let cn = self.cst.node(child);
                    // Token after `#` is the dotted name.
                    let name_start = TokenIndex::new(cn.first_token.value() + 1);
                    let name_end = self
                        .first_child_of_kind(child, NodeKind::AttrDict)
                        .map(|c| self.cst.node(c).first_token)
                        .unwrap_or(TokenIndex::new(cn.last_token.value() + 1));
                    let (name_str, _) = self.normalize_ident(name_start, name_end);
                    let key =
                        IrAttrKey::Str(self.intern_string_lit(name_str), self.span(name_start));
                    let value = self.convert_attr_value(child, emitter);
                    entries.push((key, value));
                }
                _ => {} // tokens (commas, braces) — skip
            }
            i += 1;
        }

        if entries.is_empty() {
            return AttrId::INVALID;
        }
        self.ctx.intern_attr(entries.into_boxed_slice())
    }

    /// Convert a key node (Name / Literal / GlobalRef) into an `IrAttrKey`.
    fn node_as_attr_key(&self, node: IrNodeIndex) -> IrAttrKey {
        let cn = self.cst.node(node);
        let span = self.span(cn.first_token);
        match cn.kind {
            NodeKind::Name => {
                let id = self
                    .assemble_ident(cn.first_token, TokenIndex::new(cn.last_token.value() + 1))
                    .0;
                IrAttrKey::Ident(id, span)
            }
            NodeKind::Literal => {
                let text = self.token_text(cn.first_token);
                let trimmed = text.trim_matches('"');
                IrAttrKey::Str(self.intern_string_lit(trimmed), span)
            }
            NodeKind::GlobalRef => IrAttrKey::Global(self.global_ref_name(node).0, span),
            _ => {
                let text = self.token_text(cn.first_token);
                IrAttrKey::Ident(self.intern_ident(&text), span)
            }
        }
    }

    fn convert_attr_value(
        &self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrAttrValue {
        let kind = self.cst.node(node).kind;
        let span = self.span(self.cst.node(node).first_token);
        match kind {
            NodeKind::Literal => match self.convert_literal_node(node, emitter) {
                Some(IrOperand::IntLit { id, .. }) => IrAttrValue::Int(id, span),
                Some(IrOperand::RealLit { id, .. }) => IrAttrValue::Real(id, span),
                Some(IrOperand::BoolLit(v)) => IrAttrValue::Bool(v, span),
                Some(IrOperand::StrLit(id)) => IrAttrValue::Str(id, span),
                _ => IrAttrValue::Unit(span),
            },
            NodeKind::NegLiteral => match self.convert_neg_literal(node, emitter) {
                Some(IrOperand::IntLit { id, .. }) => IrAttrValue::Int(id, span),
                Some(IrOperand::RealLit { id, .. }) => IrAttrValue::Real(id, span),
                _ => IrAttrValue::Unit(span),
            },
            NodeKind::GlobalRef => IrAttrValue::Global(self.global_ref_name(node).0, span),
            NodeKind::Name => {
                let n = self.cst.node(node);
                let name = self
                    .assemble_ident(n.first_token, TokenIndex::new(n.last_token.value() + 1))
                    .0;
                IrAttrValue::Id(name, span)
            }
            NodeKind::ValueId => {
                let name = self.value_id_name(node).0;
                IrAttrValue::Id(name, span)
            }

            NodeKind::DialectAttr => {
                let cn = self.cst.node(node);
                let dialect = self.dialect_from_node(node);

                // Try dialect converter first.
                if !dialect.is_empty() {
                    if let Some(c) = self.find_converter(dialect) {
                        if let Some(val) = c.convert_attr_value(
                            node,
                            self.cst,
                            &self.ctx,
                            &mut self.module.borrow_mut(),
                        ) {
                            return val;
                        }
                    }
                }

                // Fallback: reconstruct "#dialect.name" from tokens after `#`.
                // Tokens: first_token=#  then dotted ident  then optional AttrDict child.
                let name_start = TokenIndex::new(cn.first_token.value() + 1); // skip #
                let name_end = self
                    .first_child_of_kind(node, NodeKind::AttrDict)
                    .map(|child| self.cst.node(child).first_token)
                    .unwrap_or(TokenIndex::new(cn.last_token.value() + 1));
                let (name_str, _) = self.normalize_ident(name_start, name_end);
                let name = self.intern_string_lit(name_str);

                let body = self.extract_attrs(node, emitter);

                return IrAttrValue::Dialect {
                    name,
                    dialect,
                    body,
                    payload: IrAttrValue::INVALID_PAYLOAD,
                };
            }

            NodeKind::AttrDict => {
                let id = self.extract_attrs_from_dict(node, emitter);
                IrAttrValue::Dict(id, span)
            }
            NodeKind::AttrEntry => {
                let children: Vec<_> = self.children_of(node).collect();
                if children.len() == 1 {
                    self.convert_attr_value(children[0], emitter)
                } else {
                    let items: Vec<IrAttrValue> = children
                        .into_iter()
                        .map(|c| self.convert_attr_value(c, emitter))
                        .collect();
                    IrAttrValue::List(items, span)
                }
            }
            _ if self.is_type_node(node) => {
                let ty = self.convert_type(node, emitter);
                IrAttrValue::Type(ty, span)
            }
            _ => {
                let dialect = self.dialect_from_node(node);
                if !dialect.is_empty() {
                    if let Some(c) = self.find_converter(dialect) {
                        if let Some(val) = c.convert_attr_value(
                            node,
                            self.cst,
                            &self.ctx,
                            &mut self.module.borrow_mut(),
                        ) {
                            return val;
                        }
                    }
                }
                let name = self.intern_string_lit(&format!("{}.attr", dialect));
                IrAttrValue::Dialect {
                    name,
                    dialect,
                    body: AttrId::INVALID,
                    payload: IrAttrValue::INVALID_PAYLOAD,
                }
            }
        }
    }

    fn extract_loc(&self, node: IrNodeIndex) -> Option<IrLoc> {
        // Return an Unknown loc as placeholder — full loc parsing happens in a later pass.
        self.first_child_of_kind(node, NodeKind::LocAnnot)?;
        Some(IrLoc::Unknown)
    }

    fn extract_func_visibility(&self, node: IrNodeIndex) -> Visibility {
        if let Some(vis) = self.first_child_of_kind(node, NodeKind::Visibility) {
            let vn = self.cst.node(vis);
            match self.token_text(vn.first_token).as_ref() {
                "private" => return Visibility::Private,
                "nested" => return Visibility::Nested,
                _ => {}
            }
        }
        Visibility::Public
    }

    // == Aliases

    fn convert_alias(&mut self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) {
        let name = self.alias_name_from_tokens(node);
        let name_token = self.span(TokenIndex::new(self.cst.node(node).first_token.value() + 1));

        // Parameterized type params live on the alias LHS for both aggregate and
        // plain aliases: `!Node(%T: !type) = struct.def {...}`,
        // `!Pair(%T: !type, %U: !type) = !tuple(%T, %U)`.
        let params = self.convert_alias_params(node);

        // `!Name(...) = struct.def { ... }` — a nominal aggregate *type* bound to a
        // name, with the generic params from the LHS.
        if let Some(struct_node) = self.first_child_of_kind(node, NodeKind::AggregateDef) {
            let def = self.build_aggregate_def(struct_node, name, name_token, params, emitter);
            let sid = self.module.borrow_mut().add_aggregate(def);
            let tid = self.ctx.intern_type(IrType::Aggregate(sid));
            self.module.borrow_mut().aliases.push(IrAlias {
                name,
                value: IrAliasValue::Type(tid, name_token),
                name_token,
                // Struct params live on the IrAggregateDef; the alias stays
                // un-parameterized (aggregate is nominal — never inlined).
                params: Vec::new(),
            });
            return;
        }

        // Define the params in a temporary scope so RHS `%T` uses resolve
        // (`!Pair(%T: !type, %U: !type) = !tuple(%T, %U)`), record uses, restore.
        let saved = self.push_type_param_scope(&params);
        if let Some(ty_node) = self.first_type_child(node) {
            self.record_type_uses(ty_node, emitter);
        }
        let value = self.convert_alias_rhs(node, emitter);
        self.ssa_map = saved;

        self.module.borrow_mut().aliases.push(IrAlias {
            name,
            value,
            name_token,
            params,
        });
    }

    /// Read `(%T: !type, %U: !type)` from a `TypeAlias` node's `AliasParams`
    /// child into `IrTypeParam`s. Empty if the alias is not parameterized.
    fn convert_alias_params(&mut self, alias_node: IrNodeIndex) -> Vec<IrTypeParam> {
        use crate::old_parser::ir::types::TypeParamKind;
        let Some(params_node) = self.first_child_of_kind(alias_node, NodeKind::AliasParams) else {
            return Vec::new();
        };
        self.children_of(params_node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Param)
            .collect::<Vec<_>>()
            .into_iter()
            .filter_map(|p| {
                let name_node = self.first_child_of_kind(p, NodeKind::ValueId)?;
                let (name, _) = self.value_id_name(name_node);
                Some(IrTypeParam {
                    name,
                    kind: TypeParamKind::Type { default: None },
                })
            })
            .collect()
    }

    fn convert_dialect_alias(&mut self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) {
        let name = self.alias_name_from_tokens(node);
        let name_token = self.span(TokenIndex::new(self.cst.node(node).first_token.value() + 1));

        let value = self.convert_attr_value(node, emitter);
        self.module.borrow_mut().aliases.push(IrAlias {
            name,
            value: IrAliasValue::AttrValue(value, name_token),
            name_token,
            params: Vec::new(),
        });
    }

    fn convert_alias_rhs(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrAliasValue {
        let span = self.span(self.cst.node(node).first_token);

        // Type rhs — `!Vec3 = !array(!f32, 3)`
        if let Some(ty_node) = self.first_type_child(node) {
            return IrAliasValue::Type(self.convert_type(ty_node, emitter), span);
        }

        // Walk children in order; first matching arm wins.
        for child in self.children_of(node).collect::<Vec<_>>() {
            let ck = self.cst.node(child).kind;

            match ck {
                // Skip structural / name nodes that are part of alias syntax.
                NodeKind::Name | NodeKind::ConstAnnot | NodeKind::Error => continue,

                // Literal rhs — `#Pi = 3.14`, `#MaxSize = 1024`, `#Msg = "hello"`.
                // Produces AttrValue so Int/Real/Str/Bool are all unified under one variant.
                NodeKind::Literal => {
                    let span = self.span(self.cst.node(child).first_token);
                    if let Some(op) = self.convert_literal_node(child, emitter) {
                        let val = match op {
                            IrOperand::IntLit { id, .. } => IrAttrValue::Int(id, span),
                            IrOperand::RealLit { id, .. } => IrAttrValue::Real(id, span),
                            IrOperand::StrLit(id) => IrAttrValue::Str(id, span),
                            IrOperand::BoolLit(v) => IrAttrValue::Bool(v, span),
                            _ => continue,
                        };
                        return IrAliasValue::AttrValue(val, span);
                    }
                }

                NodeKind::NegLiteral => {
                    let span = self.span(self.cst.node(child).first_token);
                    if let Some(op) = self.convert_neg_literal(child, emitter) {
                        let val = match op {
                            IrOperand::IntLit { id, .. } => IrAttrValue::Int(id, span),
                            IrOperand::RealLit { id, .. } => IrAttrValue::Real(id, span),
                            _ => continue,
                        };
                        return IrAliasValue::AttrValue(val, span);
                    }
                }

                // AttrEntry — `State::AttrValue` wraps literals in AttrEntry.
                // Unwrap via convert_attr_value which already handles this node kind.
                NodeKind::AttrEntry => {
                    let val = self.convert_attr_value(child, emitter);
                    return IrAliasValue::AttrValue(val, span);
                }

                // Global ref rhs — `@Main = @main`
                NodeKind::GlobalRef => {
                    return IrAliasValue::Global(self.global_ref_name(child).0, span);
                }

                // DialectAttr rhs — `#id_map = #affine.map<...>`.
                // Try the dialect converter first; produces AttrValue wrapping the
                // structured dialect attr (e.g. IrAttrValue::Dialect { payload: <map_id> }).
                NodeKind::DialectAttr => {
                    let dialect = self.dialect_from_node(child);
                    if !dialect.is_empty() {
                        if let Some(c) = self.find_converter(dialect) {
                            if let Some(val) = c.convert_attr_value(
                                child,
                                self.cst,
                                &self.ctx,
                                &mut self.module.borrow_mut(),
                            ) {
                                return IrAliasValue::AttrValue(val, span);
                            }
                        }
                    }
                    // Fallback: opaque dialect alias (unresolved token range).
                    let cn = self.cst.node(child);
                    let kind = self.intern_string_lit(&format!("{}.alias", dialect));
                    return IrAliasValue::Dialect {
                        kind,
                        dialect,
                        token: self.span(cn.first_token),
                        payload: pack_ids(-1, -1),
                        resolved: false,
                    };
                }

                // Any other dialect node — use child's dialect, not parent's.
                _ => {
                    let cn = self.cst.node(child);
                    let dialect = self.dialect_from_node(child);
                    if dialect.is_empty() {
                        continue;
                    }
                    let kind = self.intern_string_lit(&format!("{}.alias", dialect));
                    return IrAliasValue::Dialect {
                        kind,
                        dialect,
                        token: self.span(cn.first_token),
                        payload: pack_ids(-1, -1),
                        resolved: false,
                    };
                }
            }
        }

        let n = self.cst.node(node);
        let unknown = self.intern_string_lit("<unknown>.alias");
        IrAliasValue::Dialect {
            kind: unknown,
            dialect: "<unknown>",
            token: self.span(n.first_token),
            payload: pack_ids(-1, -1),
            resolved: false,
        }
    }
}
