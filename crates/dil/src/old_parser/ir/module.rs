use dark_lang_adt::arena::Arena;
use dark_lang_common::value_store::{IdentifierId, StringLiteralId, ValueStore};

use crate::{
    lexer::lex::TokenizedBuffer,
    parser_v2::{
        dialect_reg::{ArcDialect, DialectId, DialectRegistry},
        op_flags::OpFlags,
    },
};

use super::{
    alias::Alias,
    dialect::DialectDecl,
    func::FuncInfo,
    ids::{AttrId, BlockId, FuncId, OpId, RegionId, ValueId},
    loc::{TokenSpan, TokenSpanIndex},
    op::{Block, Op, Region},
    value::Value,
};

/// Owns the IR produced for one source buffer.
///
/// Operations, regions, blocks, and values live in arenas and refer to each
/// other by stable IDs. The root is itself an operation; its first block is the
/// top-level symbol scope where functions and globals are placed.
#[derive(Debug)]
pub struct Module {
    pub buf: TokenizedBuffer,
    pub local_dialects: DialectRegistry,
    pub ops: Arena<Op, OpId>,
    pub regions: Arena<Region, RegionId>,
    pub blocks: Arena<Block, BlockId>,
    pub values: Arena<Value, ValueId>,

    /// Function-specific data kept out of the generic operation representation.
    pub funcs: ValueStore<FuncInfo, FuncId>,

    /// Source spans shared by IR nodes.
    pub token_spans: ValueStore<TokenSpan, TokenSpanIndex>,

    /// The synthetic `builtin.module` operation at the top of the IR tree.
    pub root: OpId,

    /// The target used by conditional compilation and code generation. It
    /// defaults to the current machine, but callers may replace it when cross
    /// compiling. This is separate from the host running compile-time code.
    pub target: dark_lang_features::triple::TargetTriple,

    // MARK: Module-level side declarations
    pub aliases: Vec<Alias>,
    pub dialect_decls: Vec<DialectDecl>,
    // !MARK
}

impl Module {
    pub fn new(buf: TokenizedBuffer, reg: DialectRegistry) -> Self {
        let mut m = Self {
            buf,
            local_dialects: reg,
            ops: Arena::new(),
            regions: Arena::new(),
            blocks: Arena::new(),
            values: Arena::new(),
            funcs: ValueStore::new(),
            token_spans: ValueStore::new(),
            root: OpId::INVALID,
            target: dark_lang_features::triple::TargetTriple::current(),
            // aggregates: ValueStore::new(),
            aliases: Vec::new(),
            dialect_decls: Vec::new(),
        };
        m.init_root();
        m
    }

    /// Resolves a dialect ID in the registries visible to this module.
    ///
    /// Module-local dialects take precedence over dialects registered on the
    /// shared context. A local registry uses a distinct registry ID, so an ID
    /// can only resolve in the scope that created it.
    pub fn resolve_dialect(
        &self,
        ctx: &super::context::Context,
        id: DialectId,
    ) -> Option<ArcDialect> {
        self.local_dialects
            .get_dialect(id)
            .or_else(|| ctx.dialects.read().get_dialect(id))
    }

    /// Builds the synthetic root and its single top-level block.
    fn init_root(&mut self) {
        let name = self.intern_string("builtin.module");
        let mut op = Op::new(name);
        op.flags |= OpFlags::ISOLATED_FROM_ABOVE | OpFlags::SYMBOL_TABLE;

        let root = self.ops.insert(op);
        self.root = root;

        let region = self.regions.insert(Region {
            blocks: vec![],
            kind: super::op::RegionKind::Graph,
            parent: root,
            params: vec![],
            ret: vec![],
        });

        let label = self.intern_ident("<module>");
        let block = self.blocks.insert(Block {
            label,
            label_token: TokenSpanIndex::INVALID,
            args: vec![],
            first: OpId::INVALID,
            last: OpId::INVALID,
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

    /// Iterates the immediate children of a module-like operation.
    ///
    /// An operation without a region or block simply produces an empty
    /// iterator, which makes this convenient for generic tree walks.
    pub fn body_ops(&self, op: OpId) -> BlockOps<'_> {
        let block = self.ops[op]
            .regions
            .first()
            .and_then(|&region| self.regions[region].blocks.first().copied());

        BlockOps {
            module: self,
            current: block.map_or(OpId::INVALID, |block| self.blocks[block].first),
        }
    }

    // MARK: Operation lists

    /// Iterates over a block's operations in source order.
    pub fn block_ops(&self, block: BlockId) -> BlockOps<'_> {
        BlockOps {
            module: self,
            current: self.blocks[block].first,
        }
    }

    pub fn block_first(&self, block: BlockId) -> OpId {
        self.blocks[block].first
    }

    pub fn block_last(&self, block: BlockId) -> OpId {
        self.blocks[block].last
    }

    pub fn block_is_empty(&self, block: BlockId) -> bool {
        !self.blocks[block].first.is_valid()
    }

    /// Appends an operation to a block and updates both sibling links.
    pub fn append_op(&mut self, block: BlockId, op: OpId) {
        let last = self.blocks[block].last;
        let new_op = &mut self.ops[op];
        new_op.parent = block;
        new_op.prev = last;
        new_op.next = OpId::INVALID;

        if last.is_valid() {
            self.ops[last].next = op;
        } else {
            self.blocks[block].first = op;
        }
        self.blocks[block].last = op;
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
            self.blocks[block].last = op;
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
            self.blocks[block].first = op;
        }
    }

    /// Detaches an operation without removing its arena slot.
    ///
    /// The operation can be inserted elsewhere afterwards. Its parent and
    /// sibling links are cleared before this method returns.
    pub fn unlink_op(&mut self, op: OpId) {
        let prev = self.ops[op].prev;
        let next = self.ops[op].next;
        let block = self.ops[op].parent;

        if prev.is_valid() {
            self.ops[prev].next = next;
        } else if block.is_valid() {
            self.blocks[block].first = next;
        }
        if next.is_valid() {
            self.ops[next].prev = prev;
        } else if block.is_valid() {
            self.blocks[block].last = prev;
        }

        let detached = &mut self.ops[op];
        detached.parent = BlockId::INVALID;
        detached.prev = OpId::INVALID;
        detached.next = OpId::INVALID;
    }

    /// Removes an operation and all regions nested inside it.
    ///
    /// The operation is unlinked from its block before its arena slot is
    /// released. Result values are deliberately left alone: removing those
    /// safely requires the use-def information maintained by the rewriter.
    pub fn remove_op(&mut self, op: OpId) -> Option<Op> {
        let regions = self.ops.get(op)?.regions.clone();
        self.unlink_op(op);

        for region in regions {
            self.remove_region(region);
        }

        self.ops.remove(op)
    }

    /// Removes a block and the complete operation tree contained in it.
    pub fn remove_block(&mut self, block: BlockId) -> Option<Block> {
        let parent = self.blocks.get(block)?.parent;

        if let Some(region) = self.regions.get_mut(parent) {
            region.blocks.retain(|&candidate| candidate != block);
        }

        while let Some(first) = self
            .blocks
            .get(block)
            .map(|current| current.first)
            .filter(|first| first.is_valid())
        {
            self.remove_op(first);
        }

        self.blocks.remove(block)
    }

    /// Removes a region, including every block and operation below it.
    pub fn remove_region(&mut self, region: RegionId) -> Option<Region> {
        let current = self.regions.get(region)?;
        let parent = current.parent;
        let blocks = current.blocks.clone();

        if let Some(op) = self.ops.get_mut(parent) {
            op.regions.retain(|&candidate| candidate != region);
        }

        for block in blocks {
            self.remove_block(block);
        }

        self.regions.remove(region)
    }

    // MARK: Arena helpers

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
        self.funcs.add(info)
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

    pub fn func(&self, id: FuncId) -> &FuncInfo {
        self.funcs.get(&id)
    }

    pub fn func_mut(&mut self, id: FuncId) -> &mut FuncInfo {
        self.funcs.get_mut(&id)
    }

    /// Returns the function metadata attached to an operation, if it has any.
    pub fn op_func(&self, id: OpId) -> Option<&FuncInfo> {
        match self.ops[id].detail {
            super::op::OpDetail::Func(func) => Some(self.funcs.get(&func)),
            super::op::OpDetail::None => None,
        }
    }

    // MARK: Interning
    pub fn intern_ident(&self, name: &str) -> IdentifierId {
        self.buf.value_store.identifiers().intern(name)
    }

    pub fn intern_string(&self, s: &str) -> StringLiteralId {
        self.buf.value_store.string_literals().intern(s)
    }

    /// Intern an integer literal into the shared store, returning its `IntId`.
    /// Used to synthesize `arith.const` integer operands (e.g. target-op folding).
    pub fn intern_int(&self, n: i64) -> dark_lang_common::value_store::IntId {
        self.buf.value_store.intern_int(rug::Integer::from(n))
    }

    /// Read an interned integer literal as `i64` (`None` if absent or it doesn't
    /// fit). Used by constant folding.
    pub fn get_int(&self, id: dark_lang_common::value_store::IntId) -> Option<i64> {
        self.buf
            .value_store
            .try_get_int(&id)
            .and_then(|i| i.to_i64())
    }

    /// Full-precision numeric access for semantic validation and folding.
    pub fn integer(&self, id: dark_lang_common::value_store::IntId) -> Option<&rug::Integer> {
        self.buf.value_store.try_get_int(&id)
    }

    pub fn real(
        &self,
        id: dark_lang_common::value_store::RealId,
    ) -> Option<&dark_lang_common::value_store::Real> {
        self.buf.value_store.try_get_real(&id)
    }

    pub fn intern_token_span(&mut self, span: TokenSpan) -> TokenSpanIndex {
        self.token_spans.add(span)
    }

    pub fn get_ident(&self, id: IdentifierId) -> &'static str {
        self.buf.value_store.identifiers_ref().get(id)
    }

    pub fn get_string(&self, id: StringLiteralId) -> &'static str {
        self.buf.value_store.string_literals_ref().get(id)
    }

    /// Render a type to its surface string. Delegates to the generic dumper, so
    /// names (via this module's value store) and dialect-owned type syntax (via
    /// `ctx`'s dialect registry) are resolved. Use in diagnostics instead of
    /// `Debug`.
    pub fn type_to_string(&self, ctx: &super::context::Context, id: super::ids::TypeId) -> String {
        let mut out = String::new();
        let _ = super::dumper::Writer::new(&mut out).write_type(ctx, self, id);
        out
    }

    pub fn get_token_span(&self, index: TokenSpanIndex) -> TokenSpan {
        *self.token_spans.get(&index)
    }
    // !MARK
}

/// A forward iterator over the intrusive operation list in a block.
///
/// It borrows the module for the duration of the walk. If the walk needs to
/// mutate the module, collect the IDs first and then perform the edits.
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
