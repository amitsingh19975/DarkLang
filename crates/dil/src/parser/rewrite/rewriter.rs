//! `Rewriter`: the handle a pattern edits through.
//!
//! Easy on the surface (`replace`, `erase`, `create_before`, `modify`), and each call keeps what a
//! pattern author should never have to think about consistent: the use index and the mutation log
//! (through the `Editor` underneath) and the worklist (which ops to look at again).

use crate::parser::ir::attr::AttrValue;
use dark_lang_adt::sync_bump::SyncBump;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
        value::ValueDef,
    },
    pass::{Editor, Place},
    rewrite::{matchers::Matchers, pattern::Outcome, worklist::Worklist},
};

/// A description of an op to create. Plain data, no borrow of the module, so it can be built
/// while looking at the IR and handed to `create_before`.
#[derive(Debug, Clone)]
pub struct OpSpec {
    pub name: &'static str,
    pub operands: SmallVec<[ValueId; 3]>,
    pub result_types: SmallVec<[TypeId; 2]>,
    /// `(key, attribute)`; attributes are interned ids, so copying a spec is cheap.
    pub attrs: SmallVec<[(&'static str, AttrId); 2]>,
    /// Branch targets with the values passed to each (a terminator's successors).
    pub successors: SmallVec<[(BlockId, SmallVec<[ValueId; 4]>); 2]>,
}

impl OpSpec {
    pub fn new(name: &'static str) -> Self {
        OpSpec {
            name,
            operands: SmallVec::new(),
            result_types: SmallVec::new(),
            attrs: SmallVec::new(),
            successors: SmallVec::new(),
        }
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

    pub fn attr(mut self, key: &'static str, value: AttrId) -> Self {
        self.attrs.push((key, value));
        self
    }

    /// A branch target and the values it takes as arguments.
    pub fn successor(mut self, block: BlockId, args: &[ValueId]) -> Self {
        self.successors.push((block, SmallVec::from_slice(args)));
        self
    }
}

/// `'e` is the editor's borrow of the module, `'d` the driver's scratch state.
pub struct Rewriter<'e, 'd> {
    pub(crate) editor: Editor<'e>,
    pub(crate) ctx: &'d Context,
    pub(crate) worklist: &'d mut Worklist,
    /// Ops the pattern being applied touched. Queued when it finishes, so an op touched five times
    /// is queued once and a pattern that does not apply queues nothing.
    pub(crate) touched: &'d mut Vec<OpId>,
    scratch: &'d SyncBump,
}

impl<'e, 'd> Rewriter<'e, 'd> {
    /// Ops made until the next call get this location.
    pub(crate) fn set_loc(&mut self, loc: crate::parser::ir::loc::LocId) {
        self.editor.set_loc(loc);
    }

    pub(crate) fn new(
        editor: Editor<'e>,
        ctx: &'d Context,
        worklist: &'d mut Worklist,
        touched: &'d mut Vec<OpId>,
        scratch: &'d SyncBump,
    ) -> Self {
        Rewriter {
            editor,
            ctx,
            worklist,
            touched,
            scratch,
        }
    }

    /// Memory for a pattern's temporaries (`ArenaVec::new_in(rw.scratch())`): freed with the pass,
    /// not one by one. The reference does not borrow the rewriter, so such a list can be built
    /// and then used while the pattern edits.
    pub fn scratch(&self) -> &'d SyncBump {
        self.scratch
    }

    // MARK: Reading

    pub fn module(&self) -> &Module {
        self.editor.module()
    }

    pub fn ctx(&self) -> &Context {
        self.ctx
    }

    /// Matching helpers: `operands`, `const_int`, `defined_by`, `has_one_use`, …
    pub fn m(&self) -> Matchers<'_> {
        Matchers::new(self.editor.module(), self.ctx).with_uses(self.editor.uses())
    }

    /// The operands of `op` as an array, or `None` (no match) when the count differs.
    pub fn operands<const N: usize>(&self, op: OpId) -> Option<[ValueId; N]> {
        self.m().operands(op)
    }

    /// The value of an integer constant, when `v` is one and it fits an `i128`.
    pub fn const_int(&self, v: ValueId) -> Option<i128> {
        self.m().const_int(v)
    }

    /// The value of a float constant, when `v` is one.
    pub fn const_float(&self, v: ValueId) -> Option<f64> {
        self.m().const_float(v)
    }

    /// The ops that read `v`.
    pub fn user_ops(&self, v: ValueId) -> Vec<OpId> {
        self.editor
            .uses()
            .uses_of(v)
            .iter()
            .map(|site| site.op)
            .collect()
    }

    pub fn has_one_use(&self, v: ValueId) -> bool {
        self.m().has_one_use(v)
    }

    pub fn results(&self, op: OpId) -> SmallVec<[ValueId; 2]> {
        self.m().results(op)
    }

    // MARK: Editing

    /// Replaces the results of `op` with `values` (one per result) and erases `op`. Every user of a
    /// replaced value is queued again, and so are the definers of `op`'s operands (they may have
    /// become dead). The usual way for a pattern to finish.
    pub fn replace(&mut self, op: OpId, values: &[ValueId]) -> Outcome {
        let results = self.results(op);
        debug_assert_eq!(results.len(), values.len(), "replace: one value per result");
        for (&result, &value) in results.iter().zip(values) {
            let users = self.editor.replace_all_uses(result, value);
            self.touched.extend(users);
        }
        self.erase_queueing_definers(op);
        Some(())
    }

    /// Replaces `op` by a new op built from `spec`; its results take the place of the old ones.
    pub fn replace_with(&mut self, op: OpId, spec: OpSpec) -> Outcome {
        let new = self.create_before(op, spec);
        let results = self.results(new);
        self.replace(op, &results)
    }

    /// Makes an op before `anchor` and returns it. It is queued, so patterns see it next.
    pub fn create_before(&mut self, anchor: OpId, spec: OpSpec) -> OpId {
        self.create_at(Place::Before(anchor), spec)
    }

    /// A copy of `op` (its name, attributes and regions, which move to the copy) before it, with these operands and result types. `op` is left as it is, with
    /// no region: replace or erase it.
    pub fn clone_op(&mut self, op: OpId, operands: &[ValueId], result_types: &[TypeId]) -> OpId {
        let (name, attrs) = {
            let m = self.editor.module();
            let data = m.op(op);
            let attrs: Vec<(String, AttrId)> = match self.ctx.get_attr(data.attrs) {
                Some(AttrValue::Dict(items, _)) => items.iter().map(|(k, v)| (m.get_string(*k).to_owned(), *v)).collect(),
                _ => Vec::new(),
            };
            (m.get_string(data.name).to_owned(), attrs)
        };
        let refs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let new = self.editor.create_op_at(self.ctx, Place::Before(op), &name, operands, result_types, &refs, &[]);
        self.touched.push(new);
        while !self.editor.module().op(op).regions.is_empty() {
            if self.editor.adopt_region(new, op, 0).is_none() {
                break;
            }
        }
        new
    }

    /// Makes an op right after `anchor` (which must not end its block) and returns it. It stands where `anchor` was written.
    pub fn create_after(&mut self, anchor: OpId, spec: OpSpec) -> OpId {
        let next = self.editor.module().op(anchor).next;
        let new = self.create_before(next, spec);
        self.editor.copy_name_span(new, anchor);
        new
    }

    /// Makes an op at the end of `block` (after its last op) and returns it.
    pub fn create_at_end(&mut self, block: BlockId, spec: OpSpec) -> OpId {
        self.create_at(Place::End(block), spec)
    }

    fn create_at(&mut self, place: Place, spec: OpSpec) -> OpId {
        let successors: SmallVec<[(BlockId, &[ValueId]); 2]> = spec
            .successors
            .iter()
            .map(|(b, args)| (*b, args.as_slice()))
            .collect();
        let new = self.editor.create_op_at(
            self.ctx,
            place,
            spec.name,
            &spec.operands,
            &spec.result_types,
            &spec.attrs,
            &successors,
        );
        self.touched.push(new);
        new
    }

    /// Erases an op whose results have no uses (checked in debug builds).
    pub fn erase(&mut self, op: OpId) -> Outcome {
        self.erase_queueing_definers(op);
        Some(())
    }

    /// Changes `op` in place: `rw.modify(op, |m| { m.set_operand(1, v); m.set_attr("k", a); })`.
    /// The op and the users of its results are queued again.
    pub fn modify(&mut self, op: OpId, edit: impl FnOnce(&mut OpMut<'_, 'e, 'd>)) -> Outcome {
        edit(&mut OpMut { rw: self, op });
        self.touched.push(op);
        let results = self.results(op);
        for result in results {
            let users: SmallVec<[OpId; 4]> = self
                .editor
                .uses()
                .uses_of(result)
                .iter()
                .map(|u| u.op)
                .collect();
            self.touched.extend(users);
        }
        Some(())
    }

    /// The constant `value` (an attribute with its type, as `arith.constant` keeps it) of type `ty`, as a value that is
    /// there before `anchor`: one made earlier in the same block (looking back a little way), else a new one before the
    /// anchor. Two requests for one constant are one value.
    pub fn constant(&mut self, anchor: OpId, value: AttrId, ty: TypeId) -> ValueId {
        let key = self.editor.module().attr_key("value");
        let mut at = self.editor.module().op(anchor).prev;
        for _ in 0..128 {
            if !at.is_valid() {
                break;
            }
            let data = self.editor.module().op(at);
            if self.editor.module().get_string(data.name) == "arith.constant" {
                let same = matches!(self.ctx.get_attr(data.attrs), Some(AttrValue::Dict(items, _))
                    if items.iter().any(|(k, v)| *k == key && *v == value));
                if same {
                    if let Some(&(r, _)) = data.results.first() {
                        if self.editor.module().value(r).ty == ty {
                            return r;
                        }
                    }
                }
            }
            at = data.prev;
        }
        let made = self.create_before(
            anchor,
            OpSpec::new("arith.constant")
                .result(ty)
                .attr("value", value),
        );
        self.results(made)[0]
    }

    /// A new region for `op` (made without one) with a block that has an argument of each type.
    pub fn create_region(&mut self, op: OpId, arg_types: &[TypeId]) -> (RegionId, BlockId) {
        let made =
            self.editor
                .create_region(op, crate::parser::ir::op::RegionKind::SsaCfg, arg_types);
        self.touched.push(op);
        made
    }

    /// A new region for `op` with one empty block, of the kind that has no terminators (the body of `scf.forall.in_parallel`).
    pub fn create_graph_region(&mut self, op: OpId) -> (RegionId, BlockId) {
        let made =
            self.editor
                .create_region(op, crate::parser::ir::op::RegionKind::Graph, &[]);
        self.touched.push(op);
        made
    }

    /// Moves region `index` of `from` into `to`, an op made without one; `from` can then be replaced.
    pub fn adopt_region(&mut self, to: OpId, from: OpId, index: usize) -> Option<RegionId> {
        let region = self.editor.adopt_region(to, from, index)?;
        self.touched.push(to);
        Some(region)
    }

    pub fn replace_all_uses(&mut self, from: ValueId, to: ValueId) {
        let users = self.editor.replace_all_uses(from, to);
        self.touched.extend(users);
    }

    /// Moves `op` to just before `anchor` (hoisting).
    pub fn move_before(&mut self, op: OpId, anchor: OpId) -> Outcome {
        self.editor.move_before(op, anchor);
        self.touched.push(op);
        Some(())
    }

    /// Splits the block holding `at` there (see `Editor::split_block`).
    pub fn split_block(&mut self, at: OpId) -> BlockId {
        self.editor.split_block(at)
    }

    // MARK: Blocks and regions

    /// Makes an empty block in `region`, after `after` (first when `None`), with one argument per
    /// type in `arg_types`; read them with [`Self::block_args`].
    pub fn create_block(
        &mut self,
        region: RegionId,
        after: Option<BlockId>,
        arg_types: &[TypeId],
    ) -> BlockId {
        self.editor.create_block(region, after, arg_types)
    }

    /// Adds an argument to `block`. Every branch to it must pass a value for it.
    pub fn add_block_arg(&mut self, block: BlockId, ty: TypeId) -> ValueId {
        self.editor.add_block_arg(block, ty)
    }

    pub fn block_args(&self, block: BlockId) -> SmallVec<[ValueId; 4]> {
        self.module().block(block).args.iter().copied().collect()
    }

    /// The blocks of `region`, first to last.
    pub fn blocks_of(&self, region: RegionId) -> SmallVec<[BlockId; 4]> {
        self.module()
            .region(region)
            .blocks
            .iter()
            .copied()
            .collect()
    }

    /// The last op of `block`, its terminator once it is finished.
    pub fn terminator(&self, block: BlockId) -> Option<OpId> {
        let tail = self.module().block_tail(block);
        tail.is_valid().then_some(tail)
    }

    /// Moves the blocks of `from` into the region of `after`, right after it. Returns the first
    /// block moved (the entry of `from`). The ops inside are queued.
    pub fn inline_region_after(&mut self, from: RegionId, after: BlockId) -> Option<BlockId> {
        let ops: SmallVec<[OpId; 8]> = self
            .blocks_of(from)
            .into_iter()
            .flat_map(|b| self.module().block_ops(b).collect::<SmallVec<[OpId; 8]>>())
            .collect();
        let first = self.editor.inline_region_after(from, after);
        self.touched.extend(ops);
        first
    }

    // MARK: Driver side

    /// Ends one pattern application: queues what it touched.
    pub(crate) fn finish_pattern(&mut self) {
        for op in self.touched.drain(..) {
            self.worklist.push(op);
        }
    }

    /// Drops what a pattern touched without queueing it (it did not apply).
    pub(crate) fn abandon_pattern(&mut self) {
        self.touched.clear();
    }

    fn erase_queueing_definers(&mut self, op: OpId) {
        // whatever defined the operands may have no use left: look at it again
        let definers: SmallVec<[OpId; 4]> = self
            .module()
            .op(op)
            .operands
            .iter()
            .filter_map(|u| match self.module().value(u.value).def {
                ValueDef::OpResult { op } => Some(op),
                _ => None,
            })
            .collect();
        self.touched.extend(definers);
        self.editor.erase_op(op);
    }
}

/// In-place edits of one op, from [`Rewriter::modify`].
pub struct OpMut<'r, 'e, 'd> {
    rw: &'r mut Rewriter<'e, 'd>,
    op: OpId,
}

impl OpMut<'_, '_, '_> {
    /// Makes operand `index` read `value`. What it read before may have lost its last use, so its
    /// definer is queued.
    pub fn set_operand(&mut self, index: usize, value: ValueId) {
        let old = self.rw.module().op(self.op).operands[index].value;
        if let ValueDef::OpResult { op } = self.rw.module().value(old).def {
            self.rw.touched.push(op);
        }
        self.rw.editor.set_operand(self.op, index, value);
    }

    pub fn set_attr(&mut self, key: &str, value: AttrId) {
        let ctx = self.rw.ctx;
        self.rw.editor.set_attr(ctx, self.op, key, value);
    }

    pub fn remove_attr(&mut self, key: &str) {
        let ctx = self.rw.ctx;
        self.rw.editor.remove_attr(ctx, self.op, key);
    }

    /// Makes the op another one (`affine.for` into `scf.for`), keeping what it holds; set the
    /// operands and attributes the new one expects.
    pub fn rename(&mut self, name: &str) {
        let ctx = self.rw.ctx;
        self.rw.editor.rename_op(ctx, self.op, name);
    }

    /// Makes the operands exactly `values`; what it read before may have lost its last use, so
    /// its definers are queued.
    pub fn set_operands(&mut self, values: &[ValueId]) {
        let old: SmallVec<[OpId; 4]> = self
            .rw
            .module()
            .op(self.op)
            .operands
            .iter()
            .filter_map(|u| match self.rw.module().value(u.value).def {
                ValueDef::OpResult { op } => Some(op),
                _ => None,
            })
            .collect();
        self.rw.touched.extend(old);
        self.rw.editor.set_operands(self.op, values);
    }
}
