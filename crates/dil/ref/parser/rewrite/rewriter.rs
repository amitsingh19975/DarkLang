//! `Rewriter`: the handle a pattern edits through.
//!
//! Easy on the surface — `replace`, `erase`, `create`, `modify` — and each call keeps four things
//! consistent that a pattern author should never have to think about: the use index, the worklist,
//! the mutation log, and (via the log) the analyses.

use smallvec::SmallVec;

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
    },
    pass::Editor,
    rewrite::{matchers::Matchers, pattern::Outcome, use_index::UseIndex, worklist::Worklist},
};

/// A description of an op to create. Plain data, no borrow of the module, so it can be built
/// while looking at the IR and handed to `create`.
#[derive(Debug, Clone)]
pub struct OpSpec {
    pub name: &'static str,
    pub operands: SmallVec<[ValueId; 3]>,
    pub result_types: SmallVec<[TypeId; 2]>,
    /// `(key, attribute)`; attributes are interned ids, so copying a spec is cheap.
    pub attrs: SmallVec<[(&'static str, crate::parser::ir::ids::AttrId); 2]>,
}

impl OpSpec {
    pub fn new(name: &'static str) -> Self {
        OpSpec { name, operands: SmallVec::new(), result_types: SmallVec::new(), attrs: SmallVec::new() }
    }

    pub fn operand(mut self, v: ValueId) -> Self {
        self.operands.push(v);
        self
    }

    pub fn operands(mut self, vs: &[ValueId]) -> Self {
        self.operands.extend_from_slice(vs);
        self
    }

    pub fn result(mut self, ty: TypeId) -> Self {
        self.result_types.push(ty);
        self
    }

    pub fn attr(mut self, key: &'static str, value: crate::parser::ir::ids::AttrId) -> Self {
        self.attrs.push((key, value));
        self
    }
}

/// `'e` is the editor's borrow of the module, `'d` the driver's scratch state.
pub struct Rewriter<'e, 'd> {
    pub(crate) editor: Editor<'e>,
    pub(crate) uses: &'d mut UseIndex,
    pub(crate) worklist: &'d mut Worklist,
    /// Ops touched by the pattern being applied; flushed to the worklist when it finishes, so an
    /// op touched five times is queued once and a pattern that fails queues nothing.
    pub(crate) touched: &'d mut Vec<OpId>,
    /// Edits so far by the pattern being applied, logged as one event when it finishes.
    pub(crate) pending: crate::parser::pass::ChangeSet,
}

impl<'e, 'd> Rewriter<'e, 'd> {
    // MARK: Reading — cheap, no mutation

    pub fn module(&self) -> &Module {
        self.editor.module()
    }

    /// Matching helpers: `operands`, `const_int`, `defining_op`, `has_one_use`, …
    pub fn m(&self) -> Matchers<'_> {
        todo!("Matchers {{ module: self.module(), uses: self.uses }}")
    }

    /// The operands of `op` as a fixed-size array, or `None` (so `?` is "no match") when the arity
    /// differs.
    pub fn operands<const N: usize>(&self, _op: OpId) -> Option<[ValueId; N]> {
        todo!()
    }

    pub fn const_int(&self, _v: ValueId) -> Option<i128> {
        todo!("through Matchers; i128 is enough for patterns, use `m().const_integer(v)` for wider")
    }

    pub fn has_one_use(&self, v: ValueId) -> bool {
        self.uses.uses_of(v).len() == 1
    }

    // MARK: Editing — each keeps the index, the worklist and the log right

    /// Replaces the results of `op` with `values` (one per result) and erases `op`. Every user of
    /// a replaced value is re-queued, and so are the definers of `op`'s operands (they may have
    /// become dead). The common way for a pattern to finish.
    pub fn replace(&mut self, _op: OpId, _values: &[ValueId]) -> Outcome {
        todo!("for each result: uses.replace_all_uses; then erase_op; pending |= SSA | STRUCTURE")
    }

    /// Replaces `op` by a new op built from `spec`; its results replace the old results.
    pub fn replace_with(&mut self, op: OpId, spec: OpSpec) -> Outcome {
        let new = self.create_before(op, spec);
        let results: SmallVec<[ValueId; 2]> = self.results(new);
        self.replace(op, &results)
    }

    /// Creates an op before `anchor` and returns it. The op is queued, so patterns see it next.
    pub fn create_before(&mut self, _anchor: OpId, _spec: OpSpec) -> OpId {
        todo!("allocate op + result values (module.add_op/add_value), insert_before, uses.add_op, touched.push")
    }

    pub fn results(&self, _op: OpId) -> SmallVec<[ValueId; 2]> {
        todo!()
    }

    /// Erases an op whose results have no uses. Reports a pattern bug (debug assert) if they do.
    pub fn erase(&mut self, _op: OpId) -> Outcome {
        todo!("debug_assert no uses; uses.remove_op; editor.erase_op; re-queue the defs of its operands")
    }

    /// Changes `op` in place — operands, attributes — with the use index kept right:
    /// `rw.modify(op, |m| { m.set_operand(1, v); m.set_attr("overflow", a); })`.
    pub fn modify(&mut self, _op: OpId, _edit: impl FnOnce(&mut OpMut<'_, 'e, 'd>)) -> Outcome {
        todo!("run the closure with an OpMut that logs SSA / EFFECTS; queue op and its users")
    }

    pub fn replace_all_uses(&mut self, _from: ValueId, _to: ValueId) {
        todo!("uses.replace_all_uses collecting `touched`")
    }

    /// Moves `op` before `anchor` (hoisting).
    pub fn move_before(&mut self, _op: OpId, _anchor: OpId) -> Outcome {
        todo!("pending |= STRUCTURE (| CFG if terminator)")
    }

    pub fn split_block(&mut self, _at: OpId) -> BlockId {
        todo!()
    }

    pub fn erase_region(&mut self, _region: RegionId) {
        todo!()
    }

    // MARK: Driver side

    /// Ends one pattern application: logs `pending` as a single event on the nearest op above the
    /// edits, queues `touched` (deduplicated by the worklist).
    pub(crate) fn finish_pattern(&mut self) {
        todo!()
    }
}

/// In-place edits of one op, from `Rewriter::modify`.
pub struct OpMut<'r, 'e, 'd> {
    _rw: &'r mut Rewriter<'e, 'd>,
    _op: OpId,
}

impl OpMut<'_, '_, '_> {
    pub fn set_operand(&mut self, _index: usize, _value: ValueId) {
        todo!("uses.set_operand + editor.set_operand")
    }

    pub fn set_attr(&mut self, _key: &str, _value: crate::parser::ir::ids::AttrId) {
        todo!()
    }
}
