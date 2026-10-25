use std::collections::VecDeque;

use ahash::AHashSet;

use dark_lang_common::value_store::IdentifierId;

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Block, Op, Region},
        operand::Operand,
        types::TypeSig,
        value::{Value, ValueDef},
    },
    op_flags::OpFlags,
};

use super::{
    editor::Editor,
    mutation::{ChangeSet, MutationSummary},
    use_def::{UseDefInfo, for_each_ssa_use, for_each_ssa_use_mut},
};

/// The mutation handle used by transformation passes and rewrite patterns.
///
/// It layers SSA bookkeeping and a deduplicated worklist over the policy-free
/// editor. All public mutations pass through here so use-def information cannot
/// silently drift away from the IR.
///
/// In practice this is the transform-facing handle for "change the IR, but keep
/// all the bookkeeping honest". It updates SSA uses, records invalidation
/// domains for the pass layer, and remembers which ops should be revisited by a
/// greedy driver.
///
/// ```ignore
/// let rw = session.rewriter();
///
/// let new_op = rw.add_op(make_constant(...));
/// rw.insert_op_before(target, new_op);
///
/// let new_value = rw.op(new_op).unwrap().results[0];
/// let old_value = rw.op(target).unwrap().results[0];
/// rw.replace_all_uses(old_value, new_value);
/// rw.erase_op(target);
/// ```
pub struct Rewriter<'m> {
    editor: Editor<'m>,
    uses: Option<UseDefInfo>,
    queue: VecDeque<OpId>,
    queued: AHashSet<OpId>,
    erased: usize,
}

impl<'m> Rewriter<'m> {
    pub(crate) fn new(module: &'m mut Module) -> Self {
        Self {
            editor: Editor::new(module),
            uses: None,
            queue: VecDeque::new(),
            queued: AHashSet::new(),
            erased: 0,
        }
    }

    /// Borrow the current module snapshot.
    ///
    /// ```ignore
    /// let root = rewriter.module().root;
    /// let root_op = rewriter.module().op(root);
    /// ```
    pub fn module(&self) -> &Module {
        self.editor.module()
    }

    /// Look up a live operation by id.
    ///
    /// Returns `None` when the id is stale because the op was already erased.
    ///
    /// ```ignore
    /// if let Some(op) = rewriter.op(candidate) {
    ///     let name = rewriter.module().get_string(op.op_name);
    /// }
    /// ```
    pub fn op(&self, op: OpId) -> Option<&Op> {
        self.module().ops.get(op)
    }

    /// Get the lazily-built SSA use index for the current module.
    ///
    /// The first call builds the index. After that, as long as mutations keep
    /// going through the rewriter, the index is patched in place.
    ///
    /// ```ignore
    /// let result = rewriter.op(op).unwrap().results[0];
    /// let users = rewriter.uses().users(result);
    /// ```
    pub fn uses(&mut self) -> &UseDefInfo {
        self.ensure_uses();
        self.uses.as_ref().unwrap()
    }

    /// Check whether an op id still points at a live arena slot.
    ///
    /// This is useful when consuming a worklist that may still hold ids for ops
    /// erased by an earlier rewrite.
    ///
    /// ```ignore
    /// if rewriter.is_live(op) {
    ///     try_rewrite(op, rewriter)?;
    /// }
    /// ```
    pub fn is_live(&self, op: OpId) -> bool {
        self.module().ops.contains(op)
    }

    /// Read the accumulated mutation summary for this rewrite session.
    ///
    /// Pass infrastructure uses this for analysis invalidation, and tests can
    /// also inspect it to see what kind of edit just happened.
    ///
    /// ```ignore
    /// let summary = rewriter.mutation_summary();
    /// assert!(summary.changes().contains(ChangeSet::SSA));
    /// ```
    pub fn mutation_summary(&self) -> &MutationSummary {
        self.editor.summary()
    }

    /// Allocate a detached op in the arena and return its id.
    ///
    /// This only creates the op. It does not place it into a block.
    ///
    /// ```ignore
    /// let new_op = rewriter.add_op(make_add(lhs, rhs));
    /// rewriter.insert_op_before(anchor, new_op);
    /// ```
    pub fn add_op(&mut self, op: Op) -> OpId {
        let id = self.editor.add_op(op);
        if self.uses.is_some() {
            self.reindex(id);
        }
        id
    }

    /// Allocate a detached region in the arena and return its id.
    ///
    /// ```ignore
    /// let region = rewriter.add_region(Region::default());
    /// rewriter.append_region(parent_op, region);
    /// ```
    pub fn add_region(&mut self, region: Region) -> RegionId {
        self.editor.add_region(region)
    }

    /// Allocate a detached block in the arena and return its id.
    ///
    /// ```ignore
    /// let block = rewriter.add_block(Block::new(region));
    /// rewriter.append_block(region, block);
    /// ```
    pub fn add_block(&mut self, block: Block) -> BlockId {
        self.editor.add_block(block)
    }

    /// Allocate a value in the arena and return its id.
    ///
    /// This is mostly for manual IR construction such as block arguments or
    /// custom value definitions.
    ///
    /// ```ignore
    /// let value = rewriter.add_value(make_block_arg(...));
    /// ```
    pub fn add_value(&mut self, value: Value) -> ValueId {
        self.editor.add_value(value)
    }

    /// Set an SSA value's printable name. Cosmetic only — names do not affect
    /// use-def or any analysis, so this needs no invalidation.
    pub fn set_value_name(&mut self, value: ValueId, name: IdentifierId) {
        self.editor.module_mut_untracked().value_mut(value).name = name;
    }

    /// Append a new argument to `block` and return its SSA value.
    ///
    /// This IR uses block arguments where a classical SSA form uses phi nodes,
    /// so this is the "insert a phi" primitive. It adds **only** the parameter:
    /// every predecessor branching here must be given a matching incoming value
    /// with [`Self::append_branch_arg`], or the block's arity no longer matches
    /// its edges. The two are separate because a caller such as mem2reg inserts
    /// all the arguments first and only then knows what each edge should pass.
    ///
    /// ```ignore
    /// let arg = rewriter.append_block_arg(join, i32_ty, name);
    /// rewriter.append_branch_arg(pred_terminator, join_label, Operand::Ssa(v));
    /// ```
    pub fn append_block_arg(
        &mut self,
        block: BlockId,
        ty: TypeId,
        name: IdentifierId,
    ) -> ValueId {
        let index = self.module().block(block).args.len() as u32;
        let value = self.add_value(Value {
            ty,
            def: ValueDef::BlockArg { block, index },
            name,
            name_token: TokenSpanIndex::INVALID,
            ty_token: TokenSpanIndex::INVALID,
        });
        let module = self.editor.module_mut_untracked();
        module.block_mut(block).args.push(value);
        self.editor
            .record(ChangeSet::SSA | ChangeSet::CFG | ChangeSet::TYPES, None);
        value
    }

    /// Append a result to `op` and return its SSA value.
    ///
    /// The operation's type signature grows an output to match, so the op still
    /// round-trips. Callers that add a result to a region-carrying op are
    /// responsible for giving every yielding terminator inside it a matching
    /// operand — see [`Self::append_operand`].
    pub fn append_op_result(&mut self, op: OpId, ty: TypeId) -> ValueId {
        let index = self.module().op(op).results.len() as u32;
        let value = self.add_value(Value {
            ty,
            def: ValueDef::OpResult { op, index },
            name: IdentifierId::INVALID,
            name_token: TokenSpanIndex::INVALID,
            ty_token: TokenSpanIndex::INVALID,
        });
        self.editor
            .module_mut_untracked()
            .op_mut(op)
            .results
            .push(value);
        self.append_output_type(op, ty);
        self.editor
            .record(ChangeSet::SSA | ChangeSet::TYPES, Some(op));
        self.enqueue(op);
        value
    }

    /// Add `ty` to `op`'s signature outputs, creating the signature if the op
    /// had none.
    ///
    /// Outputs are where this IR records both an op's results and the values a
    /// terminator hands to its consumer, so this serves a yield as well as a
    /// value-producing op.
    pub fn append_output_type(&mut self, op: OpId, ty: TypeId) {
        let data = self.editor.module_mut_untracked().op_mut(op);
        match &mut data.type_sig {
            Some(signature) => signature.outputs.push(ty),
            none => {
                *none = Some(TypeSig {
                    inputs: Vec::new(),
                    outputs: vec![ty],
                })
            }
        }
        self.editor.record(ChangeSet::TYPES, Some(op));
    }

    /// Append `operand` to the end of `op`'s operand list.
    pub fn append_operand(&mut self, op: OpId, operand: Operand) {
        if !self.is_live(op) {
            return;
        }
        self.editor
            .module_mut_untracked()
            .op_mut(op)
            .operands
            .push(operand);
        if self.uses.is_some() {
            self.reindex(op);
        }
        self.editor
            .record(ChangeSet::SSA | ChangeSet::TYPES, Some(op));
        self.enqueue(op);
    }

    /// Append `arg` to every `^label(...)` reference in `terminator` that targets
    /// `label` — the incoming half of a block argument.
    ///
    /// Returns how many references were extended. A terminator can name the same
    /// block more than once (`ctrl.cond_br %c, ^x, ^x`), and each of those is a
    /// separate CFG edge, so every match must be extended — not just the first.
    /// Zero means the terminator does not branch there at all.
    pub fn append_branch_arg(
        &mut self,
        terminator: OpId,
        label: IdentifierId,
        arg: Operand,
    ) -> usize {
        if !self.is_live(terminator) {
            return 0;
        }
        let mut extended = 0;
        for operand in &mut self.editor.module_mut_untracked().op_mut(terminator).operands {
            if let Operand::BlockRef {
                label: target,
                args,
                arg_spans,
            } = operand
                && *target == label
            {
                args.push(arg.clone());
                arg_spans.push(TokenSpanIndex::INVALID);
                extended += 1;
            }
        }
        if extended != 0 {
            if self.uses.is_some() {
                self.reindex(terminator);
            }
            self.editor
                .record(ChangeSet::SSA | ChangeSet::CFG, Some(terminator));
            self.enqueue(terminator);
        }
        extended
    }

    /// Build a detached op with one fresh result value per `result_types`, each
    /// wired back to the op via `ValueDef::OpResult`. Any existing `op.results`
    /// is ignored. The op is NOT linked into a block — insert it afterwards with
    /// `insert_op_before` / `append_op`.
    ///
    /// ```ignore
    /// let cst = rewriter.create_op(make_const(...), &[i32_ty]);
    /// rewriter.insert_op_before(anchor, cst);
    /// let value = rewriter.op(cst).unwrap().results[0];
    /// ```
    pub fn create_op(&mut self, mut op: Op, result_types: &[TypeId]) -> OpId {
        op.results.clear();
        let op_id = self.add_op(op);
        let results: Vec<ValueId> = result_types
            .iter()
            .enumerate()
            .map(|(index, &ty)| {
                self.add_value(Value {
                    ty,
                    def: ValueDef::OpResult {
                        op: op_id,
                        index: index as u32,
                    },
                    name: IdentifierId::INVALID,
                    name_token: TokenSpanIndex::INVALID,
                    ty_token: TokenSpanIndex::INVALID,
                })
            })
            .collect();
        self.editor.module_mut_untracked().op_mut(op_id).results = results;
        op_id
    }

    /// Append a detached op to the end of `block`.
    ///
    /// The op must not already be linked into another block.
    ///
    /// ```ignore
    /// let yield_op = rewriter.add_op(make_yield(...));
    /// rewriter.append_op(block, yield_op);
    /// ```
    pub fn append_op(&mut self, block: BlockId, op: OpId) {
        self.editor.append_op(block, op);
        self.enqueue(op);
    }

    /// Insert a detached op immediately before `anchor`.
    ///
    /// ```ignore
    /// let folded = rewriter.add_op(make_constant(...));
    /// rewriter.insert_op_before(anchor, folded);
    /// ```
    pub fn insert_op_before(&mut self, anchor: OpId, op: OpId) {
        self.editor.insert_before(anchor, op);
        self.enqueue(anchor);
        self.enqueue(op);
    }

    /// Insert a detached op immediately after `anchor`.
    ///
    /// ```ignore
    /// let marker = rewriter.add_op(make_trace(...));
    /// rewriter.insert_op_after(anchor, marker);
    /// ```
    pub fn insert_op_after(&mut self, anchor: OpId, op: OpId) {
        self.editor.insert_after(anchor, op);
        self.enqueue(anchor);
        self.enqueue(op);
    }

    /// Detach `op` from its parent block without erasing it.
    ///
    /// This is the "unlink" half of a move. The op stays live in the arena and
    /// can be inserted somewhere else later.
    ///
    /// ```ignore
    /// if rewriter.unlink_op(op) {
    ///     rewriter.insert_op_before(new_anchor, op);
    /// }
    /// ```
    pub fn unlink_op(&mut self, op: OpId) -> bool {
        let changed = self.editor.unlink(op);
        if changed {
            self.enqueue(op);
        }
        changed
    }

    /// Move `op` so it appears immediately before `anchor`.
    ///
    /// Passing the same id for both arguments is a no-op.
    ///
    /// ```ignore
    /// rewriter.move_op_before(producer, user);
    /// ```
    pub fn move_op_before(&mut self, op: OpId, anchor: OpId) {
        if op != anchor {
            self.unlink_op(op);
            self.insert_op_before(anchor, op);
        }
    }

    /// Move `op` so it appears immediately after `anchor`.
    ///
    /// ```ignore
    /// rewriter.move_op_after(producer, anchor);
    /// ```
    pub fn move_op_after(&mut self, op: OpId, anchor: OpId) {
        if op != anchor {
            self.unlink_op(op);
            self.insert_op_after(anchor, op);
        }
    }

    /// Attach an existing detached region to the end of `op`'s region list.
    ///
    /// ```ignore
    /// let region = rewriter.add_region(build_then_region(...));
    /// rewriter.append_region(if_op, region);
    /// ```
    pub fn append_region(&mut self, op: OpId, region: RegionId) {
        let module = self.editor.module_mut_untracked();
        assert!(!module.op(op).regions.contains(&region));
        module.region_mut(region).parent = op;
        module.op_mut(op).regions.push(region);
        self.editor.record(ChangeSet::ALL, Some(op));
    }

    /// Attach an existing detached block to the end of `region`.
    ///
    /// ```ignore
    /// let block = rewriter.add_block(Block::new(region));
    /// rewriter.append_block(region, block);
    /// ```
    pub fn append_block(&mut self, region: RegionId, block: BlockId) {
        let module = self.editor.module_mut_untracked();
        assert!(!module.region(region).blocks.contains(&block));
        module.block_mut(block).parent = region;
        module.region_mut(region).blocks.push(block);
        let parent = module.region(region).parent;
        self.editor.record(
            ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            Some(parent),
        );
    }

    /// Replace operand `index` on `op` and return the previous operand.
    ///
    /// If the operand carries SSA values, the use-def index is updated too.
    ///
    /// ```ignore
    /// let old = rewriter.replace_operand(op, 0, Operand::Ssa(new_value));
    /// assert!(old.is_some());
    /// ```
    pub fn replace_operand(
        &mut self,
        op: OpId,
        index: usize,
        replacement: Operand,
    ) -> Option<Operand> {
        let old = self.editor.replace_operand(op, index, replacement)?;
        if self.uses.is_some() {
            self.reindex(op);
        }
        self.enqueue(op);
        Some(old)
    }

    /// Rewrite every SSA use of `old` so it points at `new`.
    ///
    /// Returns the number of rewritten SSA references.
    ///
    /// ```ignore
    /// let changed = rewriter.replace_all_uses(old_result, new_result);
    /// if changed != 0 {
    ///     rewriter.erase_op(old_producer);
    /// }
    /// ```
    pub fn replace_all_uses(&mut self, old: ValueId, new: ValueId) -> usize {
        if old == new {
            return 0;
        }
        assert!(
            self.module().values.contains(old),
            "old SSA value is not live"
        );
        assert!(
            self.module().values.contains(new),
            "new SSA value is not live"
        );

        self.ensure_uses();
        let users: Vec<_> = self.uses.as_ref().unwrap().users(old).to_vec();
        let mut replaced = 0;
        for user in users {
            if !self.is_live(user) {
                continue;
            }
            for operand in &mut self.editor.module_mut_untracked().op_mut(user).operands {
                for_each_ssa_use_mut(operand, &mut |value| {
                    if *value == old {
                        *value = new;
                        replaced += 1;
                    }
                });
            }
            self.editor
                .record(ChangeSet::SSA | ChangeSet::TYPES, Some(user));
            self.enqueue(user);
        }
        self.uses.as_mut().unwrap().merge_uses(old, new);
        replaced
    }

    /// Replace `op` by forwarding each of its results to `replacements`, then
    /// erase the original op.
    ///
    /// `replacements` must match the original result arity.
    ///
    /// ```ignore
    /// let const_op = rewriter.add_op(make_constant(...));
    /// rewriter.insert_op_before(old_op, const_op);
    /// let value = rewriter.op(const_op).unwrap().results[0];
    /// rewriter.replace_op(old_op, &[value]);
    /// ```
    pub fn replace_op(&mut self, op: OpId, replacements: &[ValueId]) -> bool {
        let Some(current) = self.op(op) else {
            return false;
        };
        let results = current.results.clone();
        assert_eq!(results.len(), replacements.len(), "result arity mismatch");
        for (old, new) in results.into_iter().zip(replacements.iter().copied()) {
            self.replace_all_uses(old, new);
        }
        self.erase_op(op)
    }

    /// Erase `root` and everything structurally owned below it.
    ///
    /// The erase fails if any SSA value owned by the subtree still has users
    /// outside the subtree.
    ///
    /// ```ignore
    /// if rewriter.is_trivially_dead(op) {
    ///     rewriter.erase_op(op);
    /// }
    /// ```
    pub fn erase_op(&mut self, root: OpId) -> bool {
        if !self.is_live(root) {
            return false;
        }
        assert_ne!(root, self.module().root, "the module root cannot be erased");
        self.ensure_uses();

        let mut subtree = Subtree::default();
        collect_op(self.module(), root, &mut subtree);
        for &value in &subtree.values {
            assert!(
                self.uses
                    .as_ref()
                    .unwrap()
                    .users(value)
                    .iter()
                    .all(|user| subtree.ops.contains(user)),
                "cannot erase an SSA value with external users"
            );
        }

        let mut revisit = AHashSet::new();
        for &op in &subtree.ops {
            let operands = self.module().op(op).operands.clone();
            for operand in &operands {
                for_each_ssa_use(operand, &mut |value| {
                    if let Some(value) = self.module().values.get(value)
                        && let ValueDef::OpResult { op, .. } = value.def
                    {
                        revisit.insert(op);
                    }
                });
            }
            for operand in &operands {
                for_each_ssa_use(operand, &mut |value| {
                    self.uses.as_mut().unwrap().remove_use(value, op)
                });
            }
        }

        let neighbours = [self.module().op(root).prev, self.module().op(root).next];
        self.editor.record(ChangeSet::ALL, Some(root));
        self.editor.module_mut_untracked().remove_op(root);
        for value in subtree.values {
            self.editor.module_mut_untracked().values.remove(value);
        }
        self.erased += subtree.ops.len();

        for op in revisit.into_iter().chain(neighbours) {
            if self.is_live(op) {
                self.enqueue(op);
            }
        }
        true
    }

    /// Erase a block and all nested IR it owns.
    ///
    /// Block arguments are removed along with the block.
    ///
    /// ```ignore
    /// let removed = rewriter.erase_block(dead_block);
    /// assert!(removed);
    /// ```
    pub fn erase_block(&mut self, block: BlockId) -> bool {
        let Some(current) = self.module().blocks.get(block) else {
            return false;
        };
        let parent = self.module().region(current.parent).parent;
        let mut subtree = Subtree::default();
        subtree.values.extend(current.args.iter().copied());
        for op in self.module().block_ops(block) {
            collect_op(self.module(), op, &mut subtree);
        }
        self.prepare_erase(&subtree);
        self.editor.record(ChangeSet::ALL, Some(parent));
        self.editor.module_mut_untracked().remove_block(block);
        for value in subtree.values {
            self.editor.module_mut_untracked().values.remove(value);
        }
        self.erased += subtree.ops.len();
        true
    }

    /// Erase a region and all of its blocks, ops, and owned values.
    ///
    /// ```ignore
    /// rewriter.erase_region(unreachable_region);
    /// ```
    pub fn erase_region(&mut self, region: RegionId) -> bool {
        let Some(current) = self.module().regions.get(region) else {
            return false;
        };
        let parent = current.parent;
        let mut subtree = Subtree::default();
        collect_region(self.module(), region, &mut subtree);
        self.prepare_erase(&subtree);
        self.editor.record(ChangeSet::ALL, Some(parent));
        self.editor.module_mut_untracked().remove_region(region);
        for value in subtree.values {
            self.editor.module_mut_untracked().values.remove(value);
        }
        self.erased += subtree.ops.len();
        true
    }

    /// Inline a single-block region before `anchor` and return the yielded SSA
    /// values captured from the region terminator.
    ///
    /// Non-terminator ops are moved into the anchor block in order. The region
    /// terminator itself is erased after its yielded operands are collected.
    ///
    /// ```ignore
    /// let yielded = rewriter.inline_region_before(region, if_op).unwrap();
    /// rewriter.replace_op(if_op, &yielded);
    /// ```
    pub fn inline_region_before(&mut self, region: RegionId, anchor: OpId) -> Option<Vec<ValueId>> {
        let blocks = self.module().regions.get(region)?.blocks.clone();
        if blocks.len() != 1 || !self.is_live(anchor) {
            return None;
        }
        let ops: Vec<_> = self.module().block_ops(blocks[0]).collect();
        let mut yielded = Vec::new();
        for op in ops {
            if self.module().op(op).flags.contains(OpFlags::TERMINATOR) {
                for operand in &self.module().op(op).operands {
                    for_each_ssa_use(operand, &mut |value| yielded.push(value));
                }
                self.erase_op(op);
            } else {
                self.move_op_before(op, anchor);
            }
        }
        Some(yielded)
    }

    /// Check whether `op` is an obvious dead-code candidate.
    ///
    /// Today that means the op has results, owns no nested regions, has no side
    /// effects, and none of its results are used.
    ///
    /// ```ignore
    /// if rewriter.is_trivially_dead(op) {
    ///     rewriter.erase_op(op);
    /// }
    /// ```
    pub fn is_trivially_dead(&mut self, op: OpId) -> bool {
        if !self.is_live(op) {
            return false;
        }
        self.ensure_uses();
        self.uses
            .as_ref()
            .unwrap()
            .is_trivially_dead(self.module(), op)
    }

    /// Seed the worklist with every currently live op in the module.
    ///
    /// ```ignore
    /// rewriter.enqueue_all();
    /// while let Some(op) = rewriter.next() {
    ///     if rewriter.is_live(op) {
    ///         try_rewrite(op, rewriter)?;
    ///     }
    /// }
    /// ```
    pub fn enqueue_all(&mut self) {
        let ops: Vec<_> = self.module().ops.iter().map(|(op, _)| op).collect();
        for op in ops {
            self.enqueue(op);
        }
    }

    /// Seed the worklist with every op in `root`'s subtree, in pre-order (source
    /// order). Use this to drive a greedy transform over a single op/function
    /// subtree without touching siblings — the order is deterministic and the
    /// scope stays within the pass target.
    ///
    /// ```ignore
    /// rewriter.enqueue_subtree(target);
    /// while let Some(op) = rewriter.next() {
    ///     if rewriter.is_live(op) {
    ///         try_rewrite(op, rewriter)?;
    ///     }
    /// }
    /// ```
    pub fn enqueue_subtree(&mut self, root: OpId) {
        let mut ops = Vec::new();
        collect_subtree_ops(self.module(), root, &mut ops);
        for op in ops {
            self.enqueue(op);
        }
    }

    /// Add one op to the deduplicated worklist.
    ///
    /// Re-enqueuing the same id before it is popped is cheap and still yields a
    /// single queue entry.
    ///
    /// ```ignore
    /// rewriter.enqueue(user);
    /// ```
    pub fn enqueue(&mut self, op: OpId) {
        if self.queued.insert(op) {
            self.queue.push_back(op);
        }
    }

    /// Pop the next op id queued for re-examination.
    ///
    /// Callers should usually pair this with [`is_live`](Self::is_live), since
    /// an op may have been erased after it was queued.
    ///
    /// ```ignore
    /// while let Some(op) = rewriter.next() {
    ///     if !rewriter.is_live(op) {
    ///         continue;
    ///     }
    /// }
    /// ```
    pub fn next(&mut self) -> Option<OpId> {
        let op = self.queue.pop_front()?;
        self.queued.remove(&op);
        Some(op)
    }

    /// Count how many ops were erased through this rewriter.
    ///
    /// ```ignore
    /// let removed = rewriter.erased_count();
    /// ```
    pub fn erased_count(&self) -> usize {
        self.erased
    }

    /// Escape hatch for bulk whole-module edits.
    ///
    /// This drops the cached use-def index and marks every invalidation domain
    /// dirty, so prefer the structured helpers above whenever possible.
    ///
    /// ```ignore
    /// let module = rewriter.module_mut();
    /// // perform a wide edit the fine-grained helpers do not model well
    /// ```
    pub fn module_mut(&mut self) -> &mut Module {
        self.uses = None;
        self.editor.record_global(ChangeSet::ALL);
        self.editor.module_mut_untracked()
    }

    fn reindex(&mut self, op: OpId) {
        if !self.is_live(op) || self.uses.is_none() {
            return;
        }
        self.uses.as_mut().unwrap().remove_user(op);
        let operands = self.module().op(op).operands.clone();
        for operand in &operands {
            for_each_ssa_use(operand, &mut |value| {
                self.uses.as_mut().unwrap().add_use(value, op)
            });
        }
    }

    fn ensure_uses(&mut self) {
        if self.uses.is_none() {
            let root = self.module().root;
            self.uses = Some(UseDefInfo::build(self.module(), root));
        }
    }

    fn prepare_erase(&mut self, subtree: &Subtree) {
        self.ensure_uses();
        for &value in &subtree.values {
            assert!(
                self.uses
                    .as_ref()
                    .unwrap()
                    .users(value)
                    .iter()
                    .all(|user| subtree.ops.contains(user)),
                "cannot erase an SSA value with external users"
            );
        }
        for &op in &subtree.ops {
            let operands = self.module().op(op).operands.clone();
            for operand in &operands {
                for_each_ssa_use(operand, &mut |value| {
                    self.uses.as_mut().unwrap().remove_use(value, op)
                });
            }
        }
    }
}

#[derive(Default)]
struct Subtree {
    ops: AHashSet<OpId>,
    values: AHashSet<ValueId>,
}

fn collect_op(module: &Module, op: OpId, subtree: &mut Subtree) {
    if !subtree.ops.insert(op) {
        return;
    }
    subtree.values.extend(module.op(op).results.iter().copied());
    for &region in &module.op(op).regions {
        collect_region(module, region, subtree);
    }
}

fn collect_region(module: &Module, region: RegionId, subtree: &mut Subtree) {
    let region = module.region(region);
    subtree
        .values
        .extend(region.params.iter().map(|param| param.value));
    for &block in &region.blocks {
        subtree
            .values
            .extend(module.block(block).args.iter().copied());
        for child in module.block_ops(block) {
            collect_op(module, child, subtree);
        }
    }
}

/// Pre-order (source-order) list of every op in `root`'s subtree. Ordered — used
/// by [`Rewriter::enqueue_subtree`] to seed a deterministic worklist.
fn collect_subtree_ops(module: &Module, root: OpId, out: &mut Vec<OpId>) {
    out.push(root);
    for &region in &module.op(root).regions {
        for &block in &module.region(region).blocks {
            for child in module.block_ops(block) {
                collect_subtree_ops(module, child, out);
            }
        }
    }
}
