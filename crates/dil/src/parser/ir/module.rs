use dark_lang_adt::arena::{Arena, ArenaKey};
use dark_lang_common::{
    index::Index,
    value_store::{IdentifierId, IntId, Real, RealId, StringLiteralId, ValueStore},
};
use dark_lang_features::triple::TargetTriple;
use smallvec::smallvec;
use std::sync::Arc;

use crate::{lexer::lex::TokenizedBuffer, parser::ir::flags::OpFlags};

use super::{
    dialect::{ids::DialectPayload, reg::DialectRegistry},
    func::FuncInfo,
    ids::{AsmOperandsId, AttrId, BlockId, FuncId, OpId, RegionId, ValueId},
    loc::{Loc, LocId, TokenSpan, TokenSpanIndex},
    op::{Block, Op, Region},
    operands::AsmOperand,
    value::Value,
};

#[derive(Debug, Clone)]
pub struct Module {
    pub buf: Arc<TokenizedBuffer>,
    pub loc_reg: Arc<DialectRegistry>,
    pub ops: Arena<Op, OpId>,
    pub regions: Arena<Region, RegionId>,
    pub blocks: Arena<Block, BlockId>,
    pub values: Arena<Value, ValueId>,
    pub funcs: Arena<FuncInfo, FuncId>,
    /// Operand lists of asm instructions, indexed by `AsmOperandsId` (kept out of `Op`).
    pub asm_operands: Vec<Box<[AsmOperand]>>,
    /// Shared with the shards of this module while a pass runs on them (see `shard`); a shard only
    /// reads them, so a location or span made there is `INVALID`.
    pub locations: Arc<ValueStore<Loc, LocId>>,
    pub spans: Arc<ValueStore<TokenSpan, TokenSpanIndex>>,
    /// The named spans that `Loc::Tagged` points at (shared like `locations`).
    pub capture_tables: Arc<ValueStore<super::loc::CaptureTable, super::loc::CaptureTableId>>,
    pub root: OpId,
    /// What the module is compiled for: the triple, and the core and vector extension. Target
    /// queries and per-target code are answered against it.
    pub target: dark_lang_features::target::TargetSpec,
    /// Symbol tables and resolved references; filled in by the converter.
    pub symbols: super::symbols::SymbolTables,
    /// The names the host provides (the VM's own functions, the runtime's), with the C signature when it has one: a reference to one resolves although the
    /// module does not define it, and a call of one with a signature is checked against it. They are not ops of the module, so nothing is added to the program; a definition of the same name in the module shadows the host's.
    pub externs: ahash::AHashMap<IdentifierId, Option<crate::vm::ffi::Signature>>,
    /// The functions `specialize` made and no pass has looked at since: the second round of
    /// optimization visits just these. Empty for a module with no generic function.
    pub instances: Vec<OpId>,
    /// The attribute keys passes read all the time, interned once (see [`super::keys`]).
    pub keys: super::keys::Keys,
    /// How the module splits into shards, worked out ahead (see `ShardHints`).
    pub shard_hints: Option<super::shard::ShardHints>,
    /// The ownership of the functions as written has been checked, by whoever built the module: what a later pass
    /// splits or threads out of them is not checked again (`verify-ownership` has nothing to do).
    pub ownership_checked: bool,
    /// Whoever built the module wants the checks that cannot fail deleted (`check-elim`), or with `true` marked instead.
    pub check_elim: Option<bool>,
    /// `check-elim` reports each [`USER_ASSERT`](crate::parser::passes::USER_ASSERT) it cannot show: a warning, or with
    /// `true` an error.
    pub unproven: Option<bool>,
}

impl Module {
    pub fn new(
        buf: Arc<TokenizedBuffer>,
        reg: Arc<DialectRegistry>,
        target_triple: TargetTriple,
    ) -> Self {
        let keys = super::keys::Keys::intern(|text| buf.value_store.string_literals().intern(text));
        let mut m = Self {
            buf,
            loc_reg: reg,
            ops: Arena::new(),
            regions: Arena::new(),
            blocks: Arena::new(),
            values: Arena::new(),
            funcs: Arena::new(),
            asm_operands: Vec::new(),
            locations: Arc::new(ValueStore::new()),
            spans: Arc::new(ValueStore::new()),
            capture_tables: Arc::new(ValueStore::new()),
            root: OpId::INVALID,
            target: dark_lang_features::target::TargetSpec::new(target_triple),
            symbols: Default::default(),
            externs: Default::default(),
            instances: Vec::new(),
            keys,
            shard_hints: None,
            ownership_checked: false,
            check_elim: None,
            unproven: None,
        };

        m.init_root();
        m
    }

    pub(super) fn init_root(&mut self) {
        let name = self.intern_string("builtin.module");
        let mut op = Op::new(name);
        op.op_id = super::dialect::op_id::BuiltinOp::MODULE;
        op.flags |= OpFlags::ISOLATED_FROM_ABOVE | OpFlags::SYMBOL_TABLE;

        let root = self.ops.insert(op);
        self.root = root;

        let region = self.regions.insert(Region {
            blocks: smallvec![],
            kind: super::op::RegionKind::Graph,
            parent: root,
            params: vec![],
            ret_span: TokenSpanIndex::INVALID,
        });

        let label = self.intern_ident("<module>");
        let block = self.blocks.insert(Block {
            label,
            label_span: TokenSpanIndex::INVALID,
            args: smallvec![],
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: vec![],
            attrs: AttrId::INVALID,
            parent: region,
        });

        self.regions[region].blocks.push(block);
        self.ops[root].regions.push(region);
    }

    /// Returns the block that contains the module's top-level operations.
    pub fn module_block(&self) -> BlockId {
        let region = self.ops[self.root].regions[0];
        self.regions[region].blocks[0]
    }

    /// Returns the operation's full name (`"arith.addi"`, etc.), using the O(1) static `DialectOpId`
    /// table for known builtin ops and falling back to `get_string(op.name)` for custom ops.
    #[inline]
    pub fn op_name(&self, op: OpId) -> &'static str {
        let o = &self.ops[op];
        if let Some(s) = o.op_id.as_str() {
            return s;
        }
        if let Some(s) = self.loc_reg.op_name(o.op_id) {
            return s;
        }
        self.get_string(o.name)
    }

    pub fn resolve_dialect(
        &self,
        ctx: &super::context::Context,
        id: super::dialect::reg::DialectId,
    ) -> Option<super::dialect::reg::ArcDialect> {
        self.loc_reg
            .get_dialect(id)
            .or_else(|| ctx.registry.read().get_dialect(id))
    }
}

// MARK: Operation lists
impl Module {
    /// Iterates the immediate children of a module-like operation.
    pub fn body_ops(&self, op: OpId) -> BlockOps<'_> {
        let block = self.ops[op]
            .regions
            .first()
            .and_then(|&r| self.regions[r].blocks.first().copied());
        BlockOps {
            module: self,
            current: block.map_or(OpId::INVALID, |b| self.blocks[b].head),
        }
    }

    /// The top-level op that defines the symbol `name`. From the symbol tables, so asking once for every call of a
    /// module stays linear; a module whose tables lack it (built without them) is scanned.
    pub fn top_level_symbol(&self, name: IdentifierId) -> Option<OpId> {
        let block = self.module_block();
        let defines = |op: OpId| self.ops.get(op).is_some_and(|o| o.sym_name == name && o.parent == block);
        self.symbols
            .lookup(self.root, name)
            .filter(|&op| defines(op))
            .or_else(|| self.block_ops(block).find(|&op| defines(op)))
    }

    pub fn block_ops(&self, block: BlockId) -> BlockOps<'_> {
        BlockOps {
            module: self,
            current: self.blocks[block].head,
        }
    }

    pub fn block_head(&self, block: BlockId) -> OpId {
        self.blocks[block].head
    }

    pub fn block_tail(&self, block: BlockId) -> OpId {
        self.blocks[block].tail
    }

    pub fn block_is_empty(&self, block: BlockId) -> bool {
        !self.blocks[block].head.is_valid()
    }

    /// Appends an operation to a block and updates both sibling links.
    pub fn append_op(&mut self, block: BlockId, op: OpId) {
        let tail = self.block_tail(block);
        let new_op = &mut self.ops[op];
        new_op.parent = block;
        new_op.prev = tail;
        new_op.next = OpId::INVALID;

        if tail.is_valid() {
            self.ops[tail].next = op;
        } else {
            self.blocks[block].head = op;
        }

        self.blocks[block].tail = op;
    }

    /// Inserts an operation immediately after another operation in the same block.
    pub fn insert_op_after(&mut self, anchor: OpId, op: OpId) {
        let block = self.ops[anchor].parent;
        let next = self.ops[anchor].next;

        let new_op = &mut self.ops[op];
        new_op.parent = block;
        new_op.prev = anchor;
        new_op.next = next;
        self.ops[anchor].next = op;

        if next.is_valid() {
            self.ops[next].prev = op;
        } else {
            self.blocks[block].tail = op;
        }
    }

    /// Inserts an operation immediately before another operation in the same block.
    pub fn insert_op_before(&mut self, anchor: OpId, op: OpId) {
        let block = self.ops[anchor].parent;
        let prev = self.ops[anchor].prev;

        let new_op = &mut self.ops[op];
        new_op.parent = block;
        new_op.prev = prev;
        new_op.next = anchor;
        self.ops[anchor].prev = op;

        if prev.is_valid() {
            self.ops[prev].next = op;
        } else {
            self.blocks[block].head = op;
        }
    }

    /// Detaches an operation without removing its arena slot.
    pub fn unlink_op(&mut self, op: OpId) {
        let prev = self.ops[op].prev;
        let next = self.ops[op].next;
        let block = self.ops[op].parent;

        if prev.is_valid() {
            self.ops[prev].next = next;
        } else if block.is_valid() {
            self.blocks[block].head = next;
        }

        if next.is_valid() {
            self.ops[next].prev = prev;
        } else if block.is_valid() {
            self.blocks[block].tail = prev;
        }

        let detached = &mut self.ops[op];
        detached.parent = BlockId::INVALID;
        detached.prev = OpId::INVALID;
        detached.next = OpId::INVALID;
    }

    /// Removes an operation and all regions nested inside it.
    pub fn remove_op(&mut self, op: OpId) -> Option<Op> {
        if let Some(o) = self
            .ops
            .get(op)
            .filter(|o| o.flags.intersects(OpFlags::SYMBOL | OpFlags::SYMBOL_TABLE))
        {
            let (name, parent) = (o.sym_name, o.parent);
            let table = self.enclosing_table(parent);
            self.symbols.forget(op, table, name);
        }
        let regions = std::mem::take(&mut self.ops.get_mut(op)?.regions);
        self.unlink_op(op);

        for r in regions {
            self.remove_region(r);
        }

        self.ops.remove(op)
    }

    /// Removes `blocks` and everything in them. Each region's list is gone through once, however many of its blocks go.
    pub fn remove_blocks(&mut self, blocks: &[BlockId]) {
        let removed: ahash::AHashSet<BlockId> = blocks.iter().copied().collect();
        let mut regions: ahash::AHashSet<RegionId> = ahash::AHashSet::new();
        for &block in blocks {
            if let Some(data) = self.blocks.get(block) {
                regions.insert(data.parent);
            }
        }
        for region in regions {
            if let Some(region) = self.regions.get_mut(region) {
                region.blocks.retain(|b| !removed.contains(b));
            }
        }
        // (no list names them now, so removing one at a time costs nothing more)
        for &block in blocks {
            if let Some(data) = self.blocks.get_mut(block) {
                data.parent = RegionId::INVALID;
                self.remove_block(block);
            }
        }
    }

    /// Removes a block and the complete operation tree contained in it.
    pub fn remove_block(&mut self, block: BlockId) -> Option<Block> {
        let parent = self.blocks.get(block)?.parent;
        if let Some(region) = self.regions.get_mut(parent) {
            region.blocks.retain(|c| *c != block);
        }

        // remove op will update the head
        while let Some(head) = self
            .blocks
            .get(block)
            .map(|c| c.head)
            .filter(|h| h.is_valid())
        {
            self.remove_op(head);
        }

        self.blocks.remove(block)
    }

    /// Removes a region, including every block and operation below it.
    pub fn remove_region(&mut self, region: RegionId) -> Option<Region> {
        let current = self.regions.get_mut(region)?;
        let parent = current.parent;
        let blocks = std::mem::take(&mut current.blocks);

        if let Some(op) = self.ops.get_mut(parent) {
            op.regions.retain(|c| *c != region);
        }

        for b in blocks {
            self.remove_block(b);
        }

        self.regions.remove(region)
    }
}

// MARK: Helpers
impl Module {
    pub fn add_location(&mut self, loc: Loc) -> LocId {
        match Arc::get_mut(&mut self.locations) {
            Some(store) => store.add(loc),
            None => LocId::INVALID,
        }
    }

    /// Makes a capture table (see `CaptureTable`); `INVALID` when the module is shared (a pass running on shards cannot add).
    pub fn add_capture_table(
        &mut self,
        table: super::loc::CaptureTable,
    ) -> super::loc::CaptureTableId {
        match Arc::get_mut(&mut self.capture_tables) {
            Some(store) => store.add(table),
            None => super::loc::CaptureTableId::INVALID,
        }
    }

    pub fn capture_table(&self, id: super::loc::CaptureTableId) -> &super::loc::CaptureTable {
        self.capture_tables.get(&id)
    }

    /// The capture table a location carries (`~name` on the op it belongs to), if any: through a call site's callee and the first fused location.
    pub fn captures_of(&self, loc: LocId) -> Option<&super::loc::CaptureTable> {
        if !loc.is_valid() {
            return None;
        }
        match self.location(loc) {
            Loc::Tagged { table, .. } => Some(self.capture_table(*table)),
            Loc::Callsite { callee, .. } => self.captures_of(*callee),
            Loc::Fused { locs, .. } => locs.iter().find_map(|l| self.captures_of(*l)),
            _ => None,
        }
    }

    /// The location captured under `name` in the table `loc` carries.
    pub fn capture_span(&self, loc: LocId, name: &str) -> Option<LocId> {
        let table = self.captures_of(loc)?;
        table
            .entries
            .iter()
            .find(|(n, _)| self.get_ident(*n) == name)
            .map(|(_, l)| *l)
    }

    pub fn location(&self, loc: LocId) -> &Loc {
        self.locations.get(&loc)
    }

    pub fn add_op(&mut self, op: Op) -> OpId {
        self.ops.insert(op)
    }

    pub fn add_region(&mut self, region: Region) -> RegionId {
        self.regions.insert(region)
    }

    pub fn add_block(&mut self, block: Block) -> BlockId {
        self.blocks.insert(block)
    }

    pub fn add_value(&mut self, value: Value) -> ValueId {
        self.values.insert(value)
    }

    pub fn add_func(&mut self, info: FuncInfo) -> FuncId {
        self.funcs.insert(info)
    }

    pub fn op(&self, id: OpId) -> &Op {
        &self.ops[id]
    }

    pub fn op_mut(&mut self, id: OpId) -> &mut Op {
        &mut self.ops[id]
    }

    pub fn region(&self, id: RegionId) -> &Region {
        &self.regions[id]
    }

    pub fn region_mut(&mut self, id: RegionId) -> &mut Region {
        &mut self.regions[id]
    }

    pub fn block(&self, id: BlockId) -> &Block {
        &self.blocks[id]
    }

    pub fn block_mut(&mut self, id: BlockId) -> &mut Block {
        &mut self.blocks[id]
    }

    pub fn value(&self, id: ValueId) -> &Value {
        &self.values[id]
    }

    pub fn value_mut(&mut self, id: ValueId) -> &mut Value {
        &mut self.values[id]
    }

    pub fn add_asm_operands(&mut self, operands: impl Into<Box<[AsmOperand]>>) -> AsmOperandsId {
        let id = AsmOperandsId::new(dark_lang_common::index::checked_index(
            self.asm_operands.len(),
        ));
        self.asm_operands.push(operands.into());
        id
    }

    pub fn asm_operands(&self, id: AsmOperandsId) -> &[AsmOperand] {
        &self.asm_operands[id.index()]
    }

    pub fn func(&self, id: FuncId) -> &FuncInfo {
        &self.funcs[id]
    }

    pub fn func_mut(&mut self, id: FuncId) -> &mut FuncInfo {
        &mut self.funcs[id]
    }

    pub fn op_func(&self, id: OpId) -> Option<&FuncInfo> {
        let payload = self.ops[id].payload;
        if !payload.is_valid() || !self.ops[id].flags.contains(OpFlags::SYMBOL) {
            return None;
        }
        let (index, generation) = payload.to_u32s();
        self.funcs.get(FuncId::new(index, generation))
    }

    /// Links a function op to its `FuncInfo` (the op's payload carries the arena key).
    pub fn set_op_func(&mut self, op: OpId, func: FuncId) {
        self.ops[op].payload = DialectPayload::from_u32s(func.index(), func.generation());
    }
}

// MARK: Interning
impl Module {
    /// Says the host provides `name`, with its signature when it has one (see [`Module::externs`]).
    pub fn export_symbol(&mut self, name: &str, sig: Option<crate::vm::ffi::Signature>) {
        let id = self.intern_ident(name);
        self.externs.insert(id, sig);
    }

    /// Says the host provides every function of `symbols`.
    pub fn export_symbols<'a>(
        &mut self,
        symbols: impl IntoIterator<Item = (&'a str, Option<crate::vm::ffi::Signature>)>,
    ) {
        for (name, sig) in symbols {
            self.export_symbol(name, sig);
        }
    }

    /// Whether a one-name reference names something the host provides (and the module does not define).
    pub fn is_extern(&self, path: &[IdentifierId]) -> bool {
        matches!(path, [only] if self.externs.contains_key(only))
    }

    /// The signature the host gave the function a one-name reference names.
    pub fn extern_signature(&self, path: &[IdentifierId]) -> Option<&crate::vm::ffi::Signature> {
        match path {
            [only] => self.externs.get(only)?.as_ref(),
            _ => None,
        }
    }

    pub fn intern_ident(&self, name: &str) -> IdentifierId {
        self.buf.value_store.identifiers().intern(name)
    }

    pub fn intern_string(&self, s: &str) -> StringLiteralId {
        self.buf.value_store.string_literals().intern(s)
    }

    /// The key of attribute `text`: a field read for the common ones, an interning otherwise.
    pub fn attr_key(&self, text: &str) -> StringLiteralId {
        self.keys
            .get(text)
            .unwrap_or_else(|| self.intern_string(text))
    }

    pub fn intern_int(&self, n: i128) -> IntId {
        self.buf.value_store.intern_int(rug::Integer::from(n))
    }

    pub fn get_int(&self, id: IntId) -> Option<i128> {
        self.buf
            .value_store
            .try_get_int(&id)
            .and_then(|i| i.to_i128())
    }

    pub fn integer(&self, id: IntId) -> Option<&rug::Integer> {
        self.buf.value_store.try_get_int(&id)
    }

    pub fn real(&self, id: RealId) -> Option<&Real> {
        self.buf.value_store.try_get_real(&id)
    }

    pub fn intern_token_span(&mut self, span: TokenSpan) -> TokenSpanIndex {
        match Arc::get_mut(&mut self.spans) {
            Some(store) => store.add(span),
            None => TokenSpanIndex::INVALID,
        }
    }

    pub fn get_ident(&self, id: IdentifierId) -> &'static str {
        self.buf.value_store.identifiers_ref().get(id)
    }

    pub fn get_string(&self, id: StringLiteralId) -> &'static str {
        self.buf.value_store.string_literals_ref().get(id)
    }

    pub fn get_token_span(&self, index: TokenSpanIndex) -> TokenSpan {
        *self.spans.get(&index)
    }
}

/// A forward iterator over the intrusive operation list in a block.
pub struct BlockOps<'m> {
    module: &'m Module,
    current: OpId,
}

impl Iterator for BlockOps<'_> {
    type Item = OpId;

    fn next(&mut self) -> Option<Self::Item> {
        if !self.current.is_valid() {
            return None;
        }

        let op = self.current;
        self.current = self.module.ops[op].next;
        Some(op)
    }
}

#[cfg(test)]
mod symbol_lookup_tests {
    use crate::testing::convert::run;

    #[test]
    fn top_level_symbol_finds_each_function_with_or_without_the_tables() {
        let mut c = run("func.func private @a()\nfunc.func private @b()\n");
        assert!(!c.has_error, "{}", c.diagnostics);
        let names: Vec<_> = c.module.block_ops(c.module.module_block()).map(|op| (c.module.op(op).sym_name, op)).collect();
        assert_eq!(names.len(), 2);
        for &(name, op) in &names {
            assert_eq!(c.module.top_level_symbol(name), Some(op));
        }
        // an erased function is not found, and a module whose tables are empty is scanned
        c.module.remove_op(names[0].1);
        assert_eq!(c.module.top_level_symbol(names[0].0), None);
        c.module.symbols = Default::default();
        assert_eq!(c.module.top_level_symbol(names[1].0), Some(names[1].1));
    }
}
