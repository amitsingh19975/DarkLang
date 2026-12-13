//! Operations (generic form and the builtin `module`), regions, blocks and SSA values.
//!
//! Values are resolved in one pass. A use before its definition (graph regions, forward
//! branches) gets a placeholder value; the later definition adopts it, and the op's type
//! signature gives it its type. A name never defined is reported when its scope ends.

use ahash::AHashMap as HashMap;

use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::errors::diganostic_error::{
    BranchArgArity, BranchArgType, DuplicateBlockLabel, DuplicateSsaDefinition,
    OperandTypeMismatch, ResultArityMismatch, UndefinedSsaValue, UnexpectedOperandCount,
    UnknownBlockLabel, UseTypeMismatch,
};
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::parser::cst::CstOps;
use crate::parser::ir::{
    attr::{AttrKey, AttrValue},
    dialect::{dialect::ParseContext, ids::DialectPayload},
    dumper::Writer,
    flags::OpFlags,
    ids::{OpId, RegionId, ValueId},
    loc::TokenSpanIndex,
    op::{Block, Op, Region, RegionKind, Successor, Use},
    types::Type,
    value::{Value, ValueDef},
};

const NO_SPAN: TokenSpanIndex = TokenSpanIndex::INVALID;

/// The SSA names visible in one region.
#[derive(Default)]
pub(super) struct Scope {
    /// The region belongs to an op isolated from above: names outside are not visible.
    barrier: bool,
    values: ahash::AHashMap<IdentifierId, ValueId>,
    /// Used before defined: placeholder value and the first use.
    forward: ahash::AHashMap<IdentifierId, (ValueId, Where)>,
}

impl Scope {
    /// A scope of values made outside the IR (a front end's, for a section it converts).
    pub(super) fn with_values(values: impl IntoIterator<Item = (IdentifierId, ValueId)>) -> Self {
        Scope {
            barrier: false,
            values: values.into_iter().collect(),
            forward: Default::default(),
        }
    }

    /// The names defined in this scope.
    pub(super) fn value_names(&self) -> Vec<IdentifierId> {
        self.values.keys().copied().collect()
    }
}

impl Converter<'_> {
    // MARK: Values

    pub(super) fn new_value(&mut self, name: &str, ty: TypeId, def: ValueDef) -> ValueId {
        let name = if name.is_empty() {
            IdentifierId::INVALID
        } else {
            self.ident(name)
        };
        self.new_value_id(name, ty, def)
    }

    fn new_value_id(&mut self, name: IdentifierId, ty: TypeId, def: ValueDef) -> ValueId {
        self.module.add_value(Value {
            ty,
            ty_span: NO_SPAN,
            def,
            name,
            name_span: NO_SPAN,
            loc: crate::parser::ir::loc::LocId::INVALID,
        })
    }

    fn lookup_value(&self, key: IdentifierId) -> Option<ValueId> {
        for scope in self.scopes.iter().rev() {
            if let Some(&v) = scope.values.get(&key) {
                return Some(v);
            }
            if scope.barrier {
                break;
            }
        }
        None
    }

    /// Defines `name` in the innermost scope, adopting a placeholder from an earlier use.
    fn define_value(&mut self, name: &str, ty: TypeId, def: ValueDef, at: Where) -> ValueId {
        let key = self.ident(name);
        self.define_value_id(key, ty, def, at)
    }

    fn define_value_id(
        &mut self,
        key: IdentifierId,
        ty: TypeId,
        def: ValueDef,
        at: Where,
    ) -> ValueId {
        if self
            .scopes
            .last()
            .is_some_and(|s| s.values.contains_key(&key))
        {
            let name = self.module.get_ident(key);
            self.error(at, DuplicateSsaDefinition::diag(name));
            return self.new_value("", ty, def);
        }
        let placeholder = self
            .scopes
            .last_mut()
            .and_then(|s| s.forward.remove(&key))
            .map(|(id, _)| id);
        let id = match placeholder {
            Some(id) => {
                let used_as = self.module.value(id).ty;
                if used_as != TypeId::PENDING && ty != TypeId::PENDING && used_as != ty {
                    let (defined, used) = (self.type_str(ty), self.type_str(used_as));
                    let name = self.module.get_ident(key);
                    self.error(
                        at,
                        UseTypeMismatch::diag(&format!("%{name}"), &used, &defined),
                    );
                }
                let value = self.module.value_mut(id);
                if ty != TypeId::PENDING {
                    value.ty = ty;
                }
                value.def = def;
                id
            }
            None => self.new_value_id(key, ty, def),
        };
        if let Some(scope) = self.scopes.last_mut() {
            scope.values.insert(key, id);
        }
        // where it is named, so a message can point at the `%s` that defines it
        if at.first.is_valid() {
            let span = self.token_span(crate::parser::ir::loc::TokenSpan::from_toks(at.first, at.last));
            self.module.value_mut(id).name_span = span;
        }
        id
    }

    /// Resolves a `ValueUse` node. `expected` is the type the op's signature gives this operand.
    pub(super) fn use_value(
        &mut self,
        node: NodeId,
        op: &str,
        index: usize,
        expected: Option<TypeId>,
    ) -> Use {
        let at = self.loc(node);
        let children = self.children(node);
        let mut seen_hash = false;
        let key = if children.len() == 2
            && let Some(CstChild::Token(t)) = children.iter().nth(1)
            && self.token_kind(t) == Tok::Identifier
        {
            self.buf.get_identifier(t)
        } else {
            // `%` name [# index]: the name is one token unless it carries a `#index`, so it is
            // borrowed from the buffer and only interned
            let mut text: Cow<'_, str> = Cow::Borrowed("");
            for c in children.iter().skip(1) {
                let CstChild::Token(t) = c else { continue };
                if self.token_kind(t) == Tok::Hash {
                    seen_hash = true;
                }
                let piece = self.tok_str(t);
                text = if text.is_empty() {
                    piece
                } else {
                    Cow::Owned(text.into_owned() + &piece)
                };
            }
            self.ident_of(&text)
        };
        let found = self
            .lookup_value(key)
            // `%r` alone names the first result of a group
            .or_else(|| {
                if seen_hash {
                    return None;
                }
                let group = self.ident_of(&format!("{}#0", self.module.get_ident(key)));
                self.lookup_value(group)
            });

        let id = match found {
            Some(id) => id,
            None => {
                let existing = self
                    .scopes
                    .last()
                    .and_then(|s| s.forward.get(&key).map(|f| f.0));
                match existing {
                    Some(id) => id,
                    None => {
                        let id = self.new_value_id(key, TypeId::PENDING, ValueDef::Undefined);
                        if let Some(scope) = self.scopes.last_mut() {
                            scope.forward.insert(key, (id, at));
                        }
                        id
                    }
                }
            }
        };

        if let Some(expected) = expected {
            let actual = self.module.value(id).ty;
            if actual == TypeId::PENDING {
                self.module.value_mut(id).ty = expected;
            } else if actual != expected {
                let (e, f) = (self.type_str(expected), self.type_str(actual));
                let label = crate::parser::utils::operand_label(&self.module, id, index);
                self.error(at, OperandTypeMismatch::diag(&label, op, &e, &f));
            }
        }
        Use {
            value: id,
            span: NO_SPAN,
        }
    }

    pub(super) fn type_str(&self, ty: TypeId) -> String {
        let mut out = String::new();
        let _ = Writer::new(&mut out).write_type(self.ctx, &self.module, ty);
        out
    }

    /// Leaves a region's scope. Names still unresolved move out to the enclosing scope (they may
    /// be defined later there); at the outermost scope they are errors.
    pub(super) fn finish_scope(&mut self) {
        let Some(scope) = self.scopes.pop() else {
            return;
        };
        let barrier = scope.barrier;
        let mut pending: Vec<_> = scope.forward.into_iter().collect();
        pending.sort_by_key(|(_, (_, at))| at.first.value());
        for (key, (id, at)) in pending {
            match self.scopes.last_mut() {
                // an isolated region cannot be completed from outside: the name is undefined
                Some(parent) if !barrier => {
                    parent.forward.entry(key).or_insert((id, at));
                }
                _ => {
                    let name = self.module.get_ident(key);
                    self.error(at, UndefinedSsaValue::diag(name))
                }
            }
        }
    }

    // MARK: Ops

    /// Converts an `Op` node and appends the result to `block`.
    pub(super) fn op(&mut self, node: NodeId, block: BlockId) -> Option<OpId> {
        // symbol references inside the op are made from its block
        let outer = std::mem::replace(&mut self.cur_block, block);
        let result = self.op_inner(node, block);
        self.cur_block = outer;
        result
    }

    fn op_inner(&mut self, node: NodeId, block: BlockId) -> Option<OpId> {
        let name_node = self.find(node, NodeKind::Name)?;
        let generic = self
            .child_tokens(name_node)
            .first()
            .is_some_and(|&t| self.token_kind(t) == Tok::StringLiteral);
        if generic {
            return self.generic_op(node, name_node, block);
        }
        // the parser interned the name when it read the op (same pool), so it is not built from the
        // tokens again; interned: the pool hands back a `'static` spelling, so no `String` per op
        let id = match self.cst.op_info(node) {
            Some(info) => info.kind.name(),
            None => self.module.intern_string(&self.name_cow(name_node)),
        };
        let name = self.module.get_string(id);
        let at = self.loc(name_node);
        self.custom_op(node, id, name, block, at)
    }

    fn generic_op(&mut self, node: NodeId, name_node: NodeId, block: BlockId) -> Option<OpId> {
        let name = self.name_text(name_node);
        let at = self.loc(name_node);

        // the signature: operand types and result types
        let (in_tys, out_tys): (Vec<TypeId>, Vec<TypeId>) =
            match self.find(node, NodeKind::TypeSign) {
                Some(sign) => match self.child_nodes(sign).first().copied() {
                    Some(fty) => match self.type_node(fty) {
                        ty => match self.ctx.get_type(ty.base()) {
                            Some(Type::Func(sig)) => (sig.inputs.to_vec(), sig.outputs.to_vec()),
                            _ => (Vec::new(), Vec::new()),
                        },
                    },
                    None => (Vec::new(), Vec::new()),
                },
                None => (Vec::new(), Vec::new()),
            };

        let mut op = Op::new(self.module.intern_string(&name));
        op.op_id = crate::parser::ir::dialect::op_id::DialectOpId::from_name(&name);
        op.dialect = self.lookup_dialect(&name, ParseContext::OpBody);
        op.payload = DialectPayload::INVALID;
        if let Some(dialect) = self.module.resolve_dialect(self.ctx, op.dialect) {
            op.flags |= dialect.op_flags(&name);
        }
        op.name_span = self.token_span(crate::parser::ir::loc::TokenSpan::new(
            at.first,
            (at.last.value() - at.first.value()).max(0) as usize,
        ));
        if self.foreign.is_some() {
            op.loc = self.foreign_loc(at);
        }
        self.note_dialect_used(op.dialect);

        // operands
        let uses: Vec<NodeId> = self
            .find(node, NodeKind::OperandList)
            .map(|list| {
                self.child_nodes(list)
                    .into_iter()
                    .filter(|&n| self.kind(n) == NodeKind::ValueUse)
                    .collect()
            })
            .unwrap_or_default();
        if self.find(node, NodeKind::TypeSign).is_some() && uses.len() != in_tys.len() {
            self.error(
                at,
                UnexpectedOperandCount::diag(&name, &in_tys.len().to_string(), uses.len()),
            );
        }
        for (i, u) in uses.iter().enumerate() {
            let used = self.use_value(*u, &name, i, in_tys.get(i).copied());
            op.operands.push(used);
        }

        // successors
        if let Some(list) = self.find(node, NodeKind::SuccessorList) {
            for succ in self.child_nodes(list) {
                if let Some(s) = self.successor(succ, &name) {
                    op.successors.push(s);
                }
            }
        }

        // attributes: properties first, the attribute dictionary on top
        op.attrs = self.op_attrs(node);
        if let Some(loc) = self.find(node, NodeKind::Loc) {
            op.loc = self.location(loc);
        }
        if let Some(tag) = self.find(node, NodeKind::CaptureTag) {
            op.loc = self.tagged_location(op.loc, tag);
        }
        op.parent = block;

        // the `sym_name` attribute names the symbol an op defines
        let defines = self.symbol_name_attr(op.attrs);
        if defines.is_some() {
            op.flags |= OpFlags::SYMBOL;
        }
        let id = self.module.add_op(op);
        if let Some(sym) = defines {
            self.module.op_mut(id).sym_name = sym;
            self.record_symbol_def(id, sym, at.first);
        }

        // regions (their values are not visible outside, and the op's results not inside)
        if let Some(list) = self.find(node, NodeKind::RegionList) {
            for region in self.child_nodes(list) {
                if self.kind(region) != NodeKind::Region {
                    continue;
                }
                let r = self.region(region, id);
                self.module.op_mut(id).regions.push(r);
            }
        }

        // results
        self.define_results(node, id, &name, &out_tys, at);

        self.module.append_op(block, id);
        Some(id)
    }

    /// The symbol named by a `sym_name = "f"` attribute.
    fn symbol_name_attr(
        &mut self,
        attrs: AttrId,
    ) -> Option<dark_lang_common::value_store::IdentifierId> {
        let Some(AttrValue::Dict(items, _)) = self.ctx.get_attr(attrs).cloned() else {
            return None;
        };
        let key = self.module.keys.sym_name;
        let (_, value) = items.into_iter().find(|(k, _)| *k == key)?;
        match self.ctx.get_attr(value)? {
            AttrValue::Str(s, _) => {
                let text = self.module.get_string(*s);
                Some(self.module.intern_ident(text))
            }
            _ => None,
        }
    }

    pub(super) fn define_results(
        &mut self,
        node: NodeId,
        op: OpId,
        name: &str,
        out_tys: &[TypeId],
        at: Where,
    ) {
        let has_sign = self.find(node, NodeKind::TypeSign).is_some();
        self.define_results_for(node, op, name, out_tys, has_sign, at);
    }

    /// `types_are_authoritative`: the result types came from a signature, so a different number
    /// of names is an arity error; otherwise the dialect's own types count and so do the names.
    pub(super) fn define_results_for(
        &mut self,
        node: NodeId,
        op: OpId,
        name: &str,
        out_tys: &[TypeId],
        types_are_authoritative: bool,
        at: Where,
    ) {
        let mut binds: SmallVec<[(IdentifierId, usize, Where); 2]> = SmallVec::new();
        if let Some(list) = self.find(node, NodeKind::ResultBindList) {
            for def in self.child_nodes(list) {
                if self.kind(def) != NodeKind::ValueDef {
                    continue;
                }
                let def_children = self.children(def);
                let (base, count) = if def_children.len() == 2
                    && let Some(CstChild::Token(t)) = def_children.iter().nth(1)
                    && self.token_kind(t) == Tok::Identifier
                {
                    (self.buf.get_identifier(t), 1usize)
                } else {
                    let mut base: Cow<'_, str> = Cow::Borrowed("");
                    let mut count = 1usize;
                    let mut after_colon = false;
                    for c in def_children.iter().skip(1) {
                        let CstChild::Token(t) = c else { continue };
                        if self.token_kind(t) == Tok::Colon {
                            after_colon = true;
                        } else if after_colon {
                            count = self
                                .buf
                                .value_store
                                .get_int(&self.buf.get_int_literal(t))
                                .to_usize()
                                .unwrap_or(1);
                        } else {
                            let piece = self.tok_str(t);
                            base = if base.is_empty() {
                                piece
                            } else {
                                Cow::Owned(base.into_owned() + &piece)
                            };
                        }
                    }
                    (self.ident_of(&base), count.max(1))
                };
                binds.push((base, count, self.loc(def)));
            }
        }

        let bound: usize = binds.iter().map(|b| b.1).sum();
        let expected = if types_are_authoritative {
            out_tys.len()
        } else {
            bound
        };
        if !binds.is_empty() && bound != expected {
            self.error(at, ResultArityMismatch::diag(name, bound, expected));
        }

        let mut results: thin_vec::ThinVec<(ValueId, TokenSpanIndex)> =
            thin_vec::ThinVec::with_capacity(bound.max(out_tys.len()));
        let mut index = 0usize;
        for (base, count, def_at) in &binds {
            let grouped = *count > 1;
            for i in 0..*count {
                let ty = out_tys.get(index).copied().unwrap_or(TypeId::PENDING);
                let key = if grouped {
                    let name = format!("{}#{i}", self.module.get_ident(*base));
                    self.ident_of(&name)
                } else {
                    *base
                };
                let v = self.define_value_id(key, ty, ValueDef::OpResult { op }, *def_at);
                results.push((v, NO_SPAN));
                index += 1;
            }
            if grouped {
                // `%r` alone is the first result of a group
                if let Some(first) = results.get(index - *count).map(|r| r.0) {
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.values.entry(*base).or_insert(first);
                    }
                }
            }
        }
        // results nobody names (anonymous)
        while index < out_tys.len() {
            let v = self.new_value("", out_tys[index], ValueDef::OpResult { op });
            results.push((v, NO_SPAN));
            index += 1;
        }
        self.module.op_mut(op).results = results;
    }

    pub(super) fn successor(&mut self, node: NodeId, op: &str) -> Option<Successor> {
        let label_node = self.find(node, NodeKind::BlockRef)?;
        let at = self.loc(label_node);
        let label = self.label_text(label_node);
        let block = self.regions.last().and_then(|m| m.get(&label)).copied();

        let tys: Vec<TypeId> = self
            .find(node, NodeKind::ExprList)
            .map(|l| self.type_list(l).to_vec())
            .unwrap_or_default();
        let mut args = Vec::new();
        if let Some(list) = self.find(node, NodeKind::OperandList) {
            for (i, u) in self.child_nodes(list).into_iter().enumerate() {
                if self.kind(u) == NodeKind::ValueUse {
                    args.push(self.use_value(u, op, i, tys.get(i).copied()));
                }
            }
        }

        let Some(block) = block else {
            self.error(at, UnknownBlockLabel::diag(&label));
            return None;
        };

        // the values passed must be what the target block takes
        let wanted: Vec<TypeId> = self
            .module
            .block(block)
            .args
            .iter()
            .map(|&a| self.module.value(a).ty)
            .collect();
        if args.len() != wanted.len() {
            self.error(at, BranchArgArity::diag(&label, args.len(), wanted.len()));
        } else {
            for (arg, want) in args.iter().zip(&wanted) {
                let have = self.module.value(arg.value).ty;
                if have == TypeId::PENDING {
                    self.module.value_mut(arg.value).ty = *want;
                } else if have != *want {
                    let name = {
                        let n = self.module.value(arg.value).name;
                        if n.is_valid() {
                            self.module.get_ident(n)
                        } else {
                            "_"
                        }
                    };
                    let (expected, found) = (self.type_str(*want), self.type_str(have));
                    self.error(at, BranchArgType::diag(name, &label, &expected, &found));
                }
            }
        }
        Some(Successor {
            block,
            args,
            span: NO_SPAN,
        })
    }

    /// `^bb1` -> `bb1`
    fn label_text(&self, node: NodeId) -> String {
        self.child_tokens(node)
            .iter()
            .skip(1)
            .map(|&t| self.tok_str(t).into_owned())
            .collect()
    }

    /// Properties (`<{…}>`) and the attribute dictionary, merged into one.
    pub(super) fn op_attrs(&mut self, node: NodeId) -> AttrId {
        let mut entries: Vec<(AttrKey, AttrId)> = Vec::new();
        let mut dicts = Vec::new();
        if let Some(props) = self.find(node, NodeKind::Properties) {
            dicts.extend(self.find(props, NodeKind::AttrDict));
        }
        dicts.extend(self.find(node, NodeKind::AttrDict));
        for d in dicts {
            let id = self.attr_node(d);
            if let Some(AttrValue::Dict(items, _)) = self.ctx.get_attr(id).cloned() {
                for (k, v) in items {
                    match entries.iter_mut().find(|(ek, _)| *ek == k) {
                        Some(slot) => slot.1 = v,
                        None => entries.push((k, v)),
                    }
                }
            }
        }
        if entries.is_empty() {
            AttrId::INVALID
        } else {
            self.ctx.intern_attr(AttrValue::Dict(entries, NO_SPAN))
        }
    }

    // MARK: Regions and blocks

    pub(super) fn region(&mut self, node: NodeId, parent: OpId) -> RegionId {
        self.region_with(node, parent, RegionKind::SsaCfg, &[])
    }

    /// A region of `kind`. `entry_args` are defined first as arguments of its entry block (an
    /// induction variable, say), before any the entry block declares itself.
    pub(super) fn region_with(
        &mut self,
        node: NodeId,
        parent: OpId,
        kind: RegionKind,
        entry_args: &[(String, TypeId)],
    ) -> RegionId {
        let region = self.module.add_region(Region {
            blocks: smallvec![],
            kind,
            parent,
            params: vec![],
            ret_span: crate::parser::ir::loc::TokenSpanIndex::INVALID,
        });
        let isolated = self
            .module
            .op(parent)
            .flags
            .contains(OpFlags::ISOLATED_FROM_ABOVE);
        self.scopes.push(Scope {
            barrier: isolated,
            ..Scope::default()
        });
        self.regions.push(HashMap::new());

        // create every block first so successors can refer forward
        let block_nodes: Vec<NodeId> = self
            .child_nodes(node)
            .into_iter()
            .filter(|&n| self.kind(n) == NodeKind::Block)
            .collect();
        let mut blocks: Vec<(NodeId, BlockId)> = Vec::new();
        for (i, &b) in block_nodes.iter().enumerate() {
            let label_node = self.find(b, NodeKind::BlockLabel);
            let label = match label_node {
                Some(l) => self.label_text(l),
                None => format!("bb{i}"),
            };
            let at = label_node.map_or_else(|| Where::from(self.at(b)), |l| self.loc(l));
            let duplicate =
                label_node.is_some() && self.regions.last().is_some_and(|m| m.contains_key(&label));
            if duplicate {
                self.error(at, DuplicateBlockLabel::diag(&label));
            }
            let label_id = self.module.intern_ident(&label);
            let id = self.module.add_block(Block {
                label: label_id,
                label_span: NO_SPAN,
                args: smallvec![],
                head: OpId::INVALID,
                tail: OpId::INVALID,
                preds: vec![],
                attrs: AttrId::INVALID,
                parent: region,
            });
            self.module.region_mut(region).blocks.push(id);
            if !duplicate {
                if let Some(map) = self.regions.last_mut() {
                    map.insert(label, id);
                }
            }
            blocks.push((b, id));
        }

        // an empty region still needs an entry block to hold the extra arguments
        if blocks.is_empty() && !entry_args.is_empty() {
            let label = self.module.intern_ident("bb0");
            let id = self.module.add_block(Block {
                label,
                label_span: NO_SPAN,
                args: smallvec![],
                head: OpId::INVALID,
                tail: OpId::INVALID,
                preds: vec![],
                attrs: AttrId::INVALID,
                parent: region,
            });
            self.module.region_mut(region).blocks.push(id);
            self.declare_args(id, entry_args, Where::from(self.at(node)));
        } else if let Some(&(_, first)) = blocks.first() {
            self.declare_args(first, entry_args, Where::from(self.at(node)));
        }

        // every block's arguments first, so a branch knows what its target takes
        for &(b, id) in &blocks {
            self.block_args(b, id);
        }
        if self.shell_regions.contains(&node) {
            // left for the parallel path: remembered with where it goes
            let blocks = blocks
                .into_iter()
                .map(|(b, id)| {
                    let items = self
                        .child_nodes(b)
                        .into_iter()
                        .filter(|&n| self.kind(n) == NodeKind::Op)
                        .collect();
                    (id, items)
                })
                .collect();
            self.deferred.push(Deferred {
                op: parent,
                region,
                isolated,
                blocks,
            });
        } else {
            for (b, id) in blocks {
                for item in self.child_nodes(b) {
                    if self.kind(item) == NodeKind::Op {
                        self.op(item, id);
                    }
                }
            }
        }

        self.regions.pop();
        self.finish_scope();
        region
    }

    /// Converts `items`, written in `block` of the deferred region `d`, as `region_with` would
    /// have: the region's scope (names outside are out of reach if it is isolated) and its
    /// blocks' labels. Returns the names the items defined.
    pub(super) fn convert_deferred(
        &mut self,
        d: &Deferred,
        block: BlockId,
        items: &[NodeId],
    ) -> Vec<IdentifierId> {
        self.cur_block = block;
        self.scopes.push(Scope::default());
        self.regions.push(HashMap::new());
        self.scopes.push(Scope {
            barrier: d.isolated,
            ..Scope::default()
        });
        let labels: HashMap<String, BlockId> = self
            .module
            .region(d.region)
            .blocks
            .iter()
            .map(|&b| {
                (
                    self.module.get_ident(self.module.block(b).label).to_owned(),
                    b,
                )
            })
            .collect();
        self.regions.push(labels);
        for &item in items {
            self.op(item, block);
        }
        let defined = self
            .scopes
            .last()
            .map(|s| s.value_names())
            .unwrap_or_default();
        self.regions.pop();
        self.finish_scope();
        self.regions.pop();
        self.scopes.pop();
        defined
    }

    /// Defines `args` as the next arguments of `block`.
    fn declare_args(&mut self, block: BlockId, args: &[(String, TypeId)], at: Where) {
        for (name, ty) in args {
            let index = self.module.block(block).args.len() as u32;
            let v = self.define_value(name, *ty, ValueDef::BlockArg { block, index }, at);
            self.module.block_mut(block).args.push(v);
        }
    }

    fn block_args(&mut self, node: NodeId, block: BlockId) {
        let Some(list) = self.find(node, NodeKind::BlockArgList) else {
            return;
        };
        let mut index = self.module.block(block).args.len() as u32;
        for arg in self.child_nodes(list) {
            if self.kind(arg) != NodeKind::BlockArg {
                continue;
            }
            let at = self.loc(arg);
            let name = self
                .find(arg, NodeKind::ValueDef)
                .map(|d| {
                    self.child_tokens(d)
                        .iter()
                        .skip(1)
                        .map(|&t| self.tok_str(t).into_owned())
                        .collect::<String>()
                })
                .unwrap_or_default();
            let ty = self
                .child_nodes(arg)
                .into_iter()
                .find(|&n| !matches!(self.kind(n), NodeKind::ValueDef | NodeKind::Loc))
                .map(|n| self.type_node(n))
                .unwrap_or(TypeId::POISON);
            let v = self.define_value(&name, ty, ValueDef::BlockArg { block, index }, at);
            self.module.block_mut(block).args.push(v);
            index += 1;
        }
    }
}

fn _assert_small(_: SmallVec<[u8; 1]>) {}
