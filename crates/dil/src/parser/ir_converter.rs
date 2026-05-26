use std::{borrow::Borrow, cell::RefCell, sync::Arc};

use ahash::AHashMap;
use smallvec::SmallVec;
use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex},
    value_store::{IdentifierId, IntId, RealId, StringLiteralId},
};
use dark_lang_diagnostics::{
    consumer::Consumer,
    emitter::Emitter,
    errors::diganostic_error::{DuplicateSsaDefinition, UndefinedSsaValue},
    span::Span,
};

use crate::lexer::tokens::IrTokenKind;

use super::{
    TokenizedBuffer,
    cst::{Cst, IrNodeIndex, NodeKind, OpKind},
    ir::{
        attr::{IrAttrKey, IrAttrValue},
        block::{
            IrBlock, IrOp, IrParam, IrRegion, IrStructDef, IrStructField, RegionKind,
        },
        context::Context,
        dialect::IrDialectDecl,
        func::{FuncFlags, IrFunction, Visibility},
        ids::{AttrId, BlockId, OpId, TypeId, ValueId},
        loc::IrLoc,
        module::{IrAlias, IrAliasValue, IrModule, IrSubModule},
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

    func_idx: usize,
    ssa_map: AHashMap<IdentifierId, ValueId>,
    block_map: AHashMap<IdentifierId, BlockId>,
    /// Nesting depth of graph regions currently being converted.
    /// When > 0, `convert_op` skips re-allocating result ValueIds that were
    /// pre-allocated by `prealloc_graph_results`.
    graph_depth: usize,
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
            func_idx: 0,
            ssa_map: Default::default(),
            block_map: Default::default(),
            graph_depth: 0,
        };

        {
            // SAFETY: Module address is stable.
            let buf: &'static TokenizedBuffer =
                unsafe { std::mem::transmute(&c.module.borrow().buf) };
            let converter = TokenDiagnosticConverter::new(buf);
            let emitter = Emitter::new(&consumer, &converter);
            c.convert_module(cst.root, &emitter);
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

    fn func(&self) -> &IrFunction {
        // SAFETY: func_idx is always a valid index — set to functions.len()
        // before the function is pushed. &self prevents concurrent mutation.
        unsafe {
            let ptr = self.module.as_ptr();
            let functions = &*std::ptr::addr_of!((*ptr).functions);
            &functions[self.func_idx]
        }
    }

    fn func_mut(&mut self) -> &mut IrFunction {
        // SAFETY: &mut self guarantees exclusive access — no other borrow of
        // self.module can exist while this reference is alive.
        unsafe {
            let ptr = self.module.as_ptr();
            let functions = &mut *std::ptr::addr_of_mut!((*ptr).functions);
            &mut functions[self.func_idx]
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
    ) -> ValueId {
        let id = ValueId::new(self.func().values.len() as i32);
        self.func_mut().values.push(IrValue {
            ty,
            def,
            name,
            is_const,
        });
        id
    }

    fn alloc_op(&mut self, op: IrOp) -> OpId {
        let id = OpId::new(self.func().ops.len() as i32);
        self.func_mut().ops.push(op);
        id
    }

    /// Append a blank block to `region_blocks` and return its region-local `BlockId`.
    fn alloc_block_in(
        region_blocks: &mut Vec<IrBlock>,
        label: IdentifierId,
        label_token: TokenIndex,
    ) -> BlockId {
        let id = BlockId::new(region_blocks.len() as i32);
        region_blocks.push(IrBlock {
            label,
            label_token,
            args: Vec::new(),
            ops: Vec::new(),
            preds: Vec::new(),
            attrs: AttrId::INVALID,
        });
        id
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
        if self.ssa_map.insert(name, id).is_some() {
            let s = self.get_ident(name).to_string();
            emitter
                .error(span.0, DuplicateSsaDefinition::message(&s))
                .code(DuplicateSsaDefinition::CODE)
                .set_primary_marker_len(span.1)
                .begin_annotation()
                .help(None, "Each SSA value may only be defined once per function.")
                .end_annotation()
                .emit()
                .ok();
        }
    }

    fn use_ssa(
        &mut self,
        name: IdentifierId,
        span: (TokenIndex, usize), // start token and length
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Option<ValueId> {
        match self.ssa_map.get(&name).copied() {
            Some(id) => Some(id),
            None => {
                let s = self.get_ident(name).to_string();
                emitter
                    .error(span.0, UndefinedSsaValue::message(&s))
                    .code(UndefinedSsaValue::CODE)
                    .set_primary_marker_len(span.1)
                    .begin_annotation()
                    .help(
                        None,
                        "SSA values must be defined before use. \
                         Check for a missing result bind or a misspelled name.",
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                None
            }
        }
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
    fn convert_module(&mut self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) {
        self.module.borrow_mut().src_token = self.cst.node(node).first_token;
        let children: Vec<IrNodeIndex> = self.children_of(node).collect();

        // Module is a graph region (like MLIR's builtin.module).
        // Pass 1 — pre-allocate SSA results for every module-level op so that
        // forward references between module-level ops resolve correctly.
        let module_ops: Vec<IrNodeIndex> = children
            .iter()
            .copied()
            .filter(|&c| self.cst.node(c).kind == NodeKind::Op)
            .collect();

        if !module_ops.is_empty() {
            let body_func = self.get_or_create_module_body();
            let saved_func = self.func_idx;
            self.func_idx = body_func;
            // Treat the module body block as a single-element "block list"
            // for the pre-alloc helper.
            self.graph_depth += 1;
            self.prealloc_graph_results(&module_ops, emitter);
            self.func_idx = saved_func;
            // graph_depth stays elevated for Pass 2 so convert_op reuses the
            // pre-allocated ValueIds.
        }

        // Pass 2 — convert all module items in declaration order.
        for child in children {
            match self.cst.node(child).kind {
                NodeKind::FuncDef => {
                    // No body = extern declaration; body = definition.
                    // GENERIC/CONST_EVAL flags derived from attributes after lowering.
                    let is_const = self.has_child_of_kind(child, NodeKind::ConstAnnot);
                    let mut flags = FuncFlags::empty();
                    if is_const {
                        flags |= FuncFlags::CONST_EVAL;
                    }
                    self.convert_function(child, flags, emitter);
                }
                NodeKind::StructDef => {
                    self.convert_struct(child, emitter);
                }
                NodeKind::AttrAlias | NodeKind::TypeAlias => {
                    self.convert_alias(child, emitter);
                }
                NodeKind::DialectAttr => {
                    self.convert_dialect_alias(child, emitter);
                }
                // Nested `module @name #{ attrs } { items }` — recurse and record ranges.
                NodeKind::Module => {
                    self.convert_sub_module(child, emitter);
                }
                // Module-level ops — routed into the `@<module_body>` sentinel.
                NodeKind::Op => {
                    let body_func = self.get_or_create_module_body();
                    let saved_func = self.func_idx;
                    self.func_idx = body_func;
                    let block_id = BlockId::new(0);
                    if let Some(op_id) = self.convert_op(child, block_id, emitter) {
                        self.func_mut().body.blocks[0].ops.push(op_id);
                    }
                    self.func_idx = saved_func;
                }
                NodeKind::Error => {}
                // Module metadata nodes (name @ref, attr dict) — consumed by
                // convert_sub_module; skip here.
                NodeKind::GlobalRef | NodeKind::AttrDict | NodeKind::ConstAnnot => {}
                _ => {
                    self.convert_dialect_module_item(child, emitter);
                }
            }
        }

        if !module_ops.is_empty() {
            self.graph_depth -= 1;
        }

        // Tag the module body sentinel as a graph region so any later pass
        // knows the semantics of its single block.
        if let Some(body_idx) = self.find_module_body_idx() {
            let saved = self.func_idx;
            self.func_idx = body_idx;
            self.func_mut().body.kind = RegionKind::Graph;
            self.func_idx = saved;
        }
    }

    /// Returns the index of the `@<module_body>` sentinel if it exists.
    fn find_module_body_idx(&self) -> Option<usize> {
        let name = self.intern_ident("<module_body>");
        self.module
            .borrow()
            .functions
            .iter()
            .position(|f| f.name == name)
    }

    /// Get the index of the implicit `@<module_body>` sentinel function,
    /// creating it (with one entry block) on first call.
    fn get_or_create_module_body(&mut self) -> usize {
        // Sentinel is always the last function — check if it already exists.
        {
            let m = self.module.borrow();
            if let Some(f) = m.functions.last() {
                let name = self.intern_ident("<module_body>");
                if f.name == name {
                    return m.functions.len() - 1;
                }
            }
        }

        let name = self.intern_ident("<module_body>");
        let entry_label = self.intern_ident("<entry>");
        let saved = self.func_idx;
        self.func_idx = self.module.borrow().functions.len();

        let mut func = IrFunction::new_empty(name, AttrId::INVALID);
        func.visibility = super::ir::func::Visibility::Private;
        // Pre-allocate the single entry block.
        Self::alloc_block_in(&mut func.body.blocks, entry_label, TokenIndex::INVALID);
        self.module.borrow_mut().functions.push(func);

        let idx = self.func_idx;
        self.func_idx = saved;
        idx
    }

    fn convert_sub_module(&mut self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) {
        // Snapshot flat-vec lengths before recursing.
        let func_start = self.module.borrow().functions.len();
        let struct_start = self.module.borrow().structs.len();
        let global_start = self.module.borrow().globals.len();

        // Optional @name.
        let (name, name_token) = self
            .first_child_of_kind(node, NodeKind::GlobalRef)
            .map(|n| (self.global_ref_name(n).0, self.cst.node(n).first_token))
            .unwrap_or((IdentifierId::INVALID, TokenIndex::INVALID));

        // Optional inherited attr dict (first AttrDict child of this Module node).
        let attrs = self.extract_attrs(node, emitter);

        // Recurse — fills functions/structs/globals in order.
        self.convert_module(node, emitter);

        let func_end = self.module.borrow().functions.len();
        let struct_end = self.module.borrow().structs.len();
        let global_end = self.module.borrow().globals.len();

        self.module.borrow_mut().sub_modules.push(IrSubModule {
            name,
            attrs,
            func_range: func_start..func_end,
            struct_range: struct_start..struct_end,
            global_range: global_start..global_end,
            src_token: self.cst.node(node).first_token,
            name_token,
        });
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

    fn convert_type_params(
        &mut self,
        _node: IrNodeIndex,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> Vec<IrTypeParam> {
        // Type params removed — compile-time types use %T: !type #const params instead.
        Vec::new()
    }

    fn convert_function(
        &mut self,
        node: IrNodeIndex,
        flags: FuncFlags,
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        self.ssa_map.clear();
        self.block_map.clear();

        let name_ref = self.first_child_of_kind(node, NodeKind::GlobalRef);
        let name = name_ref
            .map(|n| self.global_ref_name(n).0)
            .unwrap_or_else(|| self.intern_ident("<unnamed>"));
        let name_token = name_ref
            .map(|n| self.cst.node(n).first_token)
            .unwrap_or(TokenIndex::INVALID);

        let type_params = self.convert_type_params(node, emitter);
        let (ret_ty, ret_type_tokens) = self.extract_return_types(node, emitter);
        let attrs = self.extract_attrs(node, emitter);

        let visibility = self.extract_func_visibility(node);

        self.func_idx = self.module.borrow().functions.len();
        let mut func = IrFunction::new_empty(name, attrs);
        func.type_params = type_params;
        func.ret_ty = ret_ty;
        func.ret_type_tokens = ret_type_tokens;
        func.flags = flags;
        func.visibility = visibility;
        func.src_token = self.cst.node(node).first_token;
        func.name_token = name_token;
        self.module.borrow_mut().functions.push(func);

        let params = self.convert_params(node, emitter);
        self.func_mut().params = params;

        if let Some(region) = self.first_child_of_kind(node, NodeKind::Region) {
            let ir_region = self.convert_region(region, RegionKind::SsaCfg, emitter);
            self.func_mut().body = ir_region;
        }
    }

    fn extract_return_types(
        &mut self,
        func_node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> (Vec<TypeId>, Vec<TokenIndex>) {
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
                    spans.push(self.cst.node(child).first_token);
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
        let first_token = self.cst.node(node).first_token;
        let is_const = self.has_child_of_kind(node, NodeKind::ConstAnnot);

        let name_node = self.first_child_of_kind(node, NodeKind::ValueId);
        let name_token = name_node
            .map(|v| self.cst.node(v).first_token)
            .unwrap_or(TokenIndex::INVALID);
        let (name, size) = name_node
            .map(|v| self.value_id_name(v))
            .unwrap_or_else(|| (self.intern_ident(&format!("param.{index}")), 0));

        let ty_node = self.first_type_child(node);
        let ty_token = ty_node
            .map(|t| self.cst.node(t).first_token)
            .unwrap_or(TokenIndex::INVALID);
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
        );
        self.define_ssa(name, id, (first_token, size), emitter);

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
    fn convert_struct(&mut self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) {
        let name_ref = self.first_child_of_kind(node, NodeKind::GlobalRef);
        let (name, _) = name_ref
            .map(|n| self.global_ref_name(n))
            .unwrap_or_else(|| (self.intern_ident("<struct>"), 0));
        let name_token = name_ref
            .map(|n| self.cst.node(n).first_token)
            .unwrap_or(TokenIndex::INVALID);

        let type_params = self.convert_type_params(node, emitter);
        let attrs = self.extract_attrs(node, emitter);

        let fields: Vec<IrStructField> = self
            .children_of(node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::StructField)
            .collect::<Vec<_>>()
            .into_iter()
            .map(|f| self.convert_struct_field(f, emitter))
            .collect();

        self.module.borrow_mut().structs.push(IrStructDef {
            name,
            type_params,
            fields,
            attrs,
            name_token,
        });
    }

    fn convert_struct_field(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrStructField {
        let n = self.cst.node(node);
        let name_token = n.first_token;
        let text = self.token_text(name_token);
        let name = self.intern_ident(&text);

        let ty_node = self.first_type_child(node);
        let ty_token = ty_node
            .map(|t| self.cst.node(t).first_token)
            .unwrap_or(TokenIndex::INVALID);
        let ty = ty_node
            .map(|t| self.convert_type(t, emitter))
            .unwrap_or(TypeId::INVALID);

        IrStructField {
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
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrRegion {
        let block_nodes: Vec<IrNodeIndex> = self
            .children_of(node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Block)
            .collect();

        // Pass 1: allocate IrBlocks and register labels → forward refs work.
        let mut blocks: Vec<IrBlock> = Vec::with_capacity(block_nodes.len());
        for &b in &block_nodes {
            let (label, label_token) = self
                .first_child_of_kind(b, NodeKind::BlockLabel)
                .map(|l| (self.block_label_name(l), self.cst.node(l).first_token))
                .unwrap_or_else(|| (self.intern_ident("<block>"), TokenIndex::INVALID));
            let id = Self::alloc_block_in(&mut blocks, label, label_token);
            self.block_map.insert(label, id);
        }

        // Graph regions: pre-pass registers every result-bind in ssa_map before
        // any block is processed, so forward references across blocks resolve.
        if kind == RegionKind::Graph {
            self.graph_depth += 1;
            self.prealloc_graph_results(&block_nodes, emitter);
        }

        // Pass 2: fill block contents.
        for (i, &block_node) in block_nodes.iter().enumerate() {
            let block_id = BlockId::new(i as i32);
            self.convert_block_into(&mut blocks, block_node, block_id, emitter);
        }

        if kind == RegionKind::Graph {
            self.graph_depth -= 1;
        }

        IrRegion { blocks, kind, params: Vec::new() }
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
                for (i, ((name, size), token)) in binds.into_iter().enumerate() {
                    let id = self.alloc_value(
                        TypeId::INVALID,
                        ValueDef::OpResult { op: OpId::INVALID, index: i as u32 },
                        name,
                        false,
                    );
                    self.define_ssa(name, id, (token, size), emitter);
                }
            }
        }
    }

    // == Block
    fn convert_block_into(
        &mut self,
        region_blocks: &mut Vec<IrBlock>, // region being built — NOT part of self
        node: IrNodeIndex,
        block_id: BlockId,
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        debug_assert!(block_id.is_valid());

        // Block args
        if let Some(args_node) = self.first_child_of_kind(node, NodeKind::BlockArgs) {
            let args = self.convert_block_args(args_node, block_id, emitter);
            region_blocks[block_id.value() as usize].args = args;
        }

        // Ops — collect first (convert_op needs &mut self), then assign.
        let op_nodes: Vec<IrNodeIndex> = self
            .children_of(node)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Op)
            .collect();
        let mut op_ids: Vec<OpId> = Vec::new();
        for op_node in op_nodes {
            if let Some(op_id) = self.convert_op(op_node, block_id, emitter) {
                op_ids.push(op_id);
            }
        }
        region_blocks[block_id.value() as usize].ops = op_ids;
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
                let (name, size) = self
                    .first_child_of_kind(arg, NodeKind::ValueId)
                    .map(|v| self.value_id_name(v))
                    .unwrap_or_else(|| (self.intern_ident(&format!("arg.{i}")), 0));

                let ty = self
                    .first_type_child(arg)
                    .map(|t| self.convert_type(t, emitter))
                    .unwrap_or(TypeId::INVALID);

                let id = self.alloc_value(
                    ty,
                    ValueDef::BlockArg {
                        block: block_id,
                        index: i as u32,
                    },
                    name,
                    false,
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

        let result_binds = self.extract_result_binds(node);
        let results: Vec<ValueId> = result_binds
            .into_iter()
            .enumerate()
            .map(|(i, ((name, size), token))| {
                // Inside a graph region the pre-pass already allocated this
                // ValueId and registered it in ssa_map — reuse it so the
                // index stays stable and the op-fixup below works correctly.
                if self.graph_depth > 0 {
                    if let Some(&id) = self.ssa_map.get(&name) {
                        return id;
                    }
                }
                let id = self.alloc_value(
                    TypeId::INVALID, // filled by type inference pass
                    ValueDef::OpResult {
                        op: OpId::INVALID,
                        index: i as u32,
                    },
                    name,
                    false,
                );
                self.define_ssa(name, id, (token, size), emitter);
                id
            })
            .collect();

        let operands_with_spans = self.convert_operands(body, dialect_opt, emitter);
        let operand_spans: Vec<TokenIndex> = operands_with_spans.iter().map(|(_, s)| *s).collect();
        let operands: Vec<IrOperand> = operands_with_spans.into_iter().map(|(op, _)| op).collect();
        let attrs = self.extract_attrs_with_predicate(body, emitter);
        let type_sig = self.convert_type_sig(body, emitter);
        let loc = self.extract_loc(node);
        let op_name_str = self.module.borrow().get_string(op_name).to_owned();
        let region_kind = dialect_opt
            .and_then(|d| {
                self.local_registry
                    .find_dialect(d)
                    .or_else(|| self.ctx.dialects.read().find_dialect(d))
            })
            .map(|d| {
                let flags = d.flags(&op_name_str);
                if flags.contains(OpFlags::HAS_GRAPH_REGION) {
                    RegionKind::Graph
                } else if flags.contains(OpFlags::HAS_CALLABLE_REGION) {
                    RegionKind::Callable
                } else {
                    RegionKind::SsaCfg
                }
            })
            .unwrap_or(RegionKind::SsaCfg);
        let regions: Vec<IrRegion> = self
            .children_of(body)
            .filter(|&c| self.cst.node(c).kind == NodeKind::Region)
            .collect::<Vec<_>>()
            .into_iter()
            .map(|r| {
                let saved_blocks = std::mem::take(&mut self.block_map);
                // For callable regions: extract closure params from the OpBody's
                // ParamList, register them in ssa_map so inner ops can resolve them,
                // then restore ssa_map after the region so params don't leak out.
                let (params, saved_ssa) = if region_kind == RegionKind::Callable {
                    let saved = self.ssa_map.clone();
                    let p = self.convert_params(body, emitter);
                    (p, Some(saved))
                } else {
                    (Vec::new(), None)
                };
                let mut region = self.convert_region(r, region_kind, emitter);
                region.params = params;
                self.block_map = saved_blocks;
                if let Some(s) = saved_ssa {
                    self.ssa_map = s;
                }
                region
            })
            .collect();

        let src_token = self.cst.node(body).first_token;
        let op = IrOp {
            block: block_id,
            results: results.clone(),
            op_name,
            dialect: dialect_opt,
            operands,
            operand_spans,
            attrs,
            type_sig,
            regions,
            loc,
            src_token,
            is_const,
        };
        let op_id = self.alloc_op(op);

        for &val_id in &results {
            if let ValueDef::OpResult { op, .. } =
                &mut self.func_mut().values[val_id.value() as usize].def
            {
                *op = op_id;
            }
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
    ) -> Vec<((IdentifierId, usize), TokenIndex)> {
        let Some(bind) = self.first_child_of_kind(op_node, NodeKind::ResultBind) else {
            return Vec::new();
        };
        self.children_of(bind)
            .filter(|&c| self.cst.node(c).kind == NodeKind::ValueId)
            .map(|c| (self.value_id_name(c), self.cst.node(c).first_token))
            .collect()
    }

    // == Operands

    fn convert_operands(
        &mut self,
        body: IrNodeIndex,
        parent_dialect: Option<&'static str>,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> Vec<(IrOperand, TokenIndex)> {
        self.children_of(body)
            .collect::<Vec<_>>()
            .into_iter()
            .filter_map(|c| {
                let span = self.cst.node(c).first_token;
                let operand = match self.cst.node(c).kind {
                NodeKind::ValueId => {
                    let (name, size) = self.value_id_name(c);
                    let token = self.cst.node(c).first_token;
                    self.use_ssa(name, (token, size), emitter)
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

                    let args: Vec<IrOperand> = self
                        .children_of(c)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .filter_map(|cc| match self.cst.node(cc).kind {
                            NodeKind::ValueId => {
                                let (name, size) = self.value_id_name(cc);
                                let token = self.cst.node(cc).first_token;
                                self.use_ssa(name, (token, size), emitter)
                                    .map(IrOperand::Ssa)
                            }
                            NodeKind::GlobalRef => {
                                Some(IrOperand::Global(self.global_ref_name(cc).0))
                            }
                            NodeKind::Literal => self.convert_literal_node(cc, emitter),
                            NodeKind::NegLiteral => self.convert_neg_literal(cc, emitter),
                            _ => None, // BlockLabel itself and syntax tokens
                        })
                        .collect();

                    Some(IrOperand::BlockRef { label, args })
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
                | NodeKind::ParamList       // closure params — stored in IrRegion::params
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
                operand.map(|op| (op, span))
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

        Some(IrOperand::MemAddr { base, imm_offset, reg_offset, reg_shift, ssa_offset, pre_index })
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
            NodeKind::TypeVal => IrType::TypeVal,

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

        // Callable ops (e.g. `func.closure`) have a `ParamList` child and a bare
        // return-type annotation node directly under OpBody.  That node is NOT a
        // type-sig — it belongs to the callable region signature.  Skip the
        // fallback inference to avoid producing a spurious `: () -> !T` type-sig.
        if self.first_child_of_kind(body, NodeKind::ParamList).is_some() {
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
                inputs:  vec![self.convert_type(*src, emitter)],
                outputs: vec![self.convert_type(*dst, emitter)],
            }),
            [single] => Some(IrTypeSig {
                inputs:  Vec::new(),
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
            let text = self.token_text(cn.first_token);
            let key = IrAttrKey::Ident(self.intern_ident("predicate"));
            let val = IrAttrValue::Str(self.intern_string_lit(&text));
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
                            IrAttrValue::Unit
                        }
                    } else {
                        IrAttrValue::Unit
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
                    let key = IrAttrKey::Str(self.intern_string_lit(name_str));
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
        match cn.kind {
            NodeKind::Name => {
                let id = self
                    .assemble_ident(cn.first_token, TokenIndex::new(cn.last_token.value() + 1))
                    .0;
                IrAttrKey::Ident(id)
            }
            NodeKind::Literal => {
                let text = self.token_text(cn.first_token);
                let trimmed = text.trim_matches('"');
                IrAttrKey::Str(self.intern_string_lit(trimmed))
            }
            NodeKind::GlobalRef => IrAttrKey::Global(self.global_ref_name(node).0),
            _ => {
                let text = self.token_text(cn.first_token);
                IrAttrKey::Ident(self.intern_ident(&text))
            }
        }
    }

    fn convert_attr_value(
        &self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrAttrValue {
        let kind = self.cst.node(node).kind;
        match kind {
            NodeKind::Literal => match self.convert_literal_node(node, emitter) {
                Some(IrOperand::IntLit { id, .. }) => IrAttrValue::Int(id),
                Some(IrOperand::RealLit { id, .. }) => IrAttrValue::Real(id),
                Some(IrOperand::BoolLit(v)) => IrAttrValue::Bool(v),
                Some(IrOperand::StrLit(id)) => IrAttrValue::Str(id),
                _ => IrAttrValue::Unit,
            },
            NodeKind::NegLiteral => match self.convert_neg_literal(node, emitter) {
                Some(IrOperand::IntLit { id, .. }) => IrAttrValue::Int(id),
                Some(IrOperand::RealLit { id, .. }) => IrAttrValue::Real(id),
                _ => IrAttrValue::Unit,
            },
            NodeKind::GlobalRef => IrAttrValue::Global(self.global_ref_name(node).0),
            NodeKind::Name => {
                let n = self.cst.node(node);
                let name = self
                    .assemble_ident(n.first_token, TokenIndex::new(n.last_token.value() + 1))
                    .0;
                IrAttrValue::Id(name)
            }
            NodeKind::ValueId => {
                let name = self.value_id_name(node).0;
                IrAttrValue::Id(name)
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
                IrAttrValue::Dict(id)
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
                    IrAttrValue::List(items)
                }
            }
            _ if self.is_type_node(node) => {
                let ty = self.convert_type(node, emitter);
                IrAttrValue::Type(ty)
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
        let name_token = TokenIndex::new(self.cst.node(node).first_token.value() + 1);

        let value = self.convert_alias_rhs(node, emitter);
        self.module
            .borrow_mut()
            .aliases
            .push(IrAlias { name, value, name_token });
    }

    fn convert_dialect_alias(&mut self, node: IrNodeIndex, emitter: &Emitter<'_, TokenIndex>) {
        let name = self.alias_name_from_tokens(node);
        let name_token = TokenIndex::new(self.cst.node(node).first_token.value() + 1);

        let value = self.convert_attr_value(node, emitter);
        self.module.borrow_mut().aliases.push(IrAlias {
            name,
            value: IrAliasValue::AttrValue(value),
            name_token,
        });
    }

    fn convert_alias_rhs(
        &mut self,
        node: IrNodeIndex,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> IrAliasValue {
        // Type rhs — `!Vec3 = !array<!f32, 3>`
        if let Some(ty_node) = self.first_type_child(node) {
            return IrAliasValue::Type(self.convert_type(ty_node, emitter));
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
                    if let Some(op) = self.convert_literal_node(child, emitter) {
                        let val = match op {
                            IrOperand::IntLit { id, .. } => IrAttrValue::Int(id),
                            IrOperand::RealLit { id, .. } => IrAttrValue::Real(id),
                            IrOperand::StrLit(id) => IrAttrValue::Str(id),
                            IrOperand::BoolLit(v) => IrAttrValue::Bool(v),
                            _ => continue,
                        };
                        return IrAliasValue::AttrValue(val);
                    }
                }

                NodeKind::NegLiteral => {
                    if let Some(op) = self.convert_neg_literal(child, emitter) {
                        let val = match op {
                            IrOperand::IntLit { id, .. } => IrAttrValue::Int(id),
                            IrOperand::RealLit { id, .. } => IrAttrValue::Real(id),
                            _ => continue,
                        };
                        return IrAliasValue::AttrValue(val);
                    }
                }

                // AttrEntry — `State::AttrValue` wraps literals in AttrEntry.
                // Unwrap via convert_attr_value which already handles this node kind.
                NodeKind::AttrEntry => {
                    let val = self.convert_attr_value(child, emitter);
                    return IrAliasValue::AttrValue(val);
                }

                // Global ref rhs — `@Main = @main`
                NodeKind::GlobalRef => {
                    return IrAliasValue::Global(self.global_ref_name(child).0);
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
                                return IrAliasValue::AttrValue(val);
                            }
                        }
                    }
                    // Fallback: opaque dialect alias (unresolved token range).
                    let cn = self.cst.node(child);
                    let kind = self.intern_string_lit(&format!("{}.alias", dialect));
                    return IrAliasValue::Dialect {
                        kind,
                        dialect,
                        first_token: cn.first_token.value(),
                        last_token: cn.last_token.value(),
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
                        first_token: cn.first_token.value(),
                        last_token: cn.last_token.value(),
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
            first_token: n.first_token.value(),
            last_token: n.last_token.value(),
            payload: pack_ids(-1, -1),
            resolved: false,
        }
    }
}
