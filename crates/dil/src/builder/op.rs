//! Building one op, piece by piece.

use std::panic::Location;

use dark_lang_common::value_store::StringLiteralId;
use smallvec::SmallVec;

use super::{Attr, Block, Builder, NameScope, Op, Ty, Value, Values};
use crate::parser::ir::{
    flags::OpFlags,
    ids::{AttrId, OpId},
    loc::TokenSpanIndex,
    op::{RegionKind, Use},
    value::ValueDef,
};

/// An op being built: operands, result types, attributes, successors, regions. Made by
/// [`Builder::op`] and finished with [`build`](Self::build), which returns its results.
///
/// The op is in its block from the start, so ops built inside its regions come after it; its
/// results are made before the first region is built, so they number before what is inside.
#[must_use = "an op is only complete once `build` has been called"]
pub struct OpBuilder<'b> {
    b: &'b mut Builder,
    op: OpId,
    at: &'static Location<'static>,
    poisoned: bool,
    result_tys: SmallVec<[Ty; 2]>,
    results: Option<Values>,
    /// Buffered attributes flushed in a single `AttrValue::Dict` intern on region entry / `build()`.
    pending_attrs: SmallVec<[(StringLiteralId, AttrId); 4]>,
}

impl<'b> OpBuilder<'b> {
    pub(crate) fn start(b: &'b mut Builder, name: &str, at: &'static Location<'static>) -> Self {
        let op = b.create_op(name, at);
        OpBuilder {
            b,
            op,
            at,
            poisoned: false,
            result_tys: SmallVec::new(),
            results: None,
            pending_attrs: SmallVec::new(),
        }
    }

    /// Records a mistake in this op and makes it not be built.
    pub(crate) fn error(&mut self, message: impl Into<String>) {
        self.poisoned = true;
        let name = self.b.module.get_string(self.b.module.op(self.op).name).to_owned();
        self.b.fail(Some(&name), message, self.at);
    }

    #[inline]
    fn flush_attrs(&mut self) {
        if !self.pending_attrs.is_empty() {
            self.b.set_attrs_batch(self.op, &self.pending_attrs);
            self.pending_attrs.clear();
        }
    }

    /// Sets an attribute that is already an attribute of the context.
    pub(crate) fn attr_by_id(mut self, key: &str, id: AttrId) -> Self {
        let key_id = self.b.attr_key_id(key);
        self.pending_attrs.push((key_id, id));
        self
    }

    /// Gives this op `loc`, instead of the builder's current location.
    pub fn loc(self, loc: super::Loc) -> Self {
        self.b.module.op_mut(self.op).loc = loc.0;
        self
    }

    /// Sets the dialect payload of the op (the operand list of an asm instruction, say).
    pub(crate) fn payload(self, payload: crate::parser::ir::dialect::ids::DialectPayload) -> Self {
        self.b.module.op_mut(self.op).payload = payload;
        self
    }

    /// Records that the op refers to the symbol at `path`, from where it is.
    pub(crate) fn uses_symbol(self, path: &[dark_lang_common::value_store::IdentifierId]) -> Self {
        let from = self.b.block;
        self.b.use_symbol(from, path);
        self
    }

    /// The op's id, to refer to it before it is finished (a branch back to a loop, say).
    pub fn id(&self) -> Op {
        Op(self.op)
    }

    /// The builder, to make types or values while the op is open.
    pub fn builder(&mut self) -> &mut Builder {
        self.b
    }

    // MARK: Operands, results

    /// Adds an operand.
    pub fn operand(mut self, v: Value) -> Self {
        self.push_operand(v);
        self
    }

    /// Adds operands.
    pub fn operands(mut self, vs: &[Value]) -> Self {
        for &v in vs {
            self.push_operand(v);
        }
        self
    }

    pub(crate) fn push_operand(&mut self, v: Value) {
        if v.is_poison() {
            // already reported where it was made
            self.poisoned = true;
            return;
        }
        self.b.module.op_mut(self.op).operands.push(Use {
            value: v.id,
            span: TokenSpanIndex::INVALID,
        });
    }

    /// Adds a result of type `ty`.
    pub fn result(mut self, ty: Ty) -> Self {
        self.result_tys.push(ty);
        self
    }

    /// Adds results.
    pub fn results(mut self, tys: &[Ty]) -> Self {
        self.result_tys.extend(tys.iter().copied());
        self
    }

    // MARK: Attributes, symbols, flags

    /// Sets an attribute.
    pub fn attr(mut self, key: &str, value: impl Into<Attr>) -> Self {
        let id = self.b.attr_id(&value.into(), self.at);
        if dark_lang_common::index::Index::is_valid(&id) {
            let key_id = self.b.attr_key_id(key);
            self.pending_attrs.push((key_id, id));
        } else {
            self.poisoned = true;
        }
        self
    }

    /// Sets attributes.
    pub fn attrs<K: AsRef<str>>(mut self, items: impl IntoIterator<Item = (K, Attr)>) -> Self {
        for (k, v) in items {
            self = self.attr(k.as_ref(), v);
        }
        self
    }

    /// Makes the op define the symbol `name` (`@name`) in the nearest symbol table.
    pub fn symbol(self, name: &str) -> Self {
        self.b.define_symbol(self.op, name);
        self
    }

    /// Adds flags to the op (`OpFlags::TERMINATOR`, …), for ops of dialects that do not say.
    pub fn flags(self, flags: OpFlags) -> Self {
        self.b.module.op_mut(self.op).flags |= flags;
        self
    }

    // MARK: Successors, regions

    /// Adds a branch target and the values passed to the block's arguments.
    pub fn successor(mut self, block: Block, args: &[Value]) -> Self {
        if args.iter().any(|a| a.is_poison()) {
            self.poisoned = true;
            return self;
        }
        let s = self.b.successor(block, args);
        self.b.module.op_mut(self.op).successors.push(s);
        self
    }

    /// Builds a region of the op: a closure that builds into its entry block, given the
    /// entry block's arguments (of types `args`). The op's results exist already.
    pub fn region<R>(
        mut self,
        kind: RegionKind,
        args: &[Ty],
        body: impl FnOnce(&mut Builder, &Values) -> R,
    ) -> Self {
        let named: SmallVec<[(Option<&str>, Ty); 4]> = args.iter().map(|&t| (None, t)).collect();
        self.with_region(kind, &named, body);
        self
    }

    /// Builds a region and returns what the closure returned (for ops that make the region's
    /// end from it, like `scf.yield`).
    pub fn with_region<R>(
        &mut self,
        kind: RegionKind,
        args: &[(Option<&str>, Ty)],
        body: impl FnOnce(&mut Builder, &Values) -> R,
    ) -> R {
        self.flush_attrs();
        self.ensure_results();
        let region = self.b.new_region(self.op, kind);
        let block = self.b.new_block(region, None, args);
        let isolated = self
            .b
            .module
            .op(self.op)
            .flags
            .contains(OpFlags::ISOLATED_FROM_ABOVE);
        if isolated {
            self.b.scopes.push(NameScope::default());
        }
        let values = self.b.block_args(block);
        let out = self.b.in_block(block, |b| body(b, &values));
        if isolated {
            self.b.scopes.pop();
        }
        out
    }

    // MARK: Finishing

    /// Makes the results once, storing them in `self.results`.
    fn ensure_results(&mut self) {
        if self.results.is_some() {
            return;
        }
        let mut out = Values::new();
        for i in 0..self.result_tys.len() {
            let ty = self.result_tys[i];
            let v = self.b.new_value(ty, ValueDef::OpResult { op: self.op });
            self.b
                .module
                .op_mut(self.op)
                .results
                .push((v.id, TokenSpanIndex::INVALID));
            out.0.push(v);
        }
        self.results = Some(out);
    }

    pub(crate) fn op_id(&self) -> OpId {
        self.op
    }

    /// Finishes the op and returns its results. If something was wrong with the op, it is not
    /// built (an error is recorded) and the results are poison.
    pub fn build(mut self) -> Values {
        if self.poisoned {
            self.b.module.remove_op(self.op);
            return self.result_tys.iter().map(|_| Value::POISON).collect();
        }
        self.flush_attrs();
        self.ensure_results();
        self.results.unwrap_or_else(Values::new)
    }
}
