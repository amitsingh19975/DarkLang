use dark_lang_adt::arena::Arena;
use dark_lang_common::value_store::{IdentifierId, StringLiteralId, ValueStore};

use crate::old_parser::{TokenizedBuffer, op::DialectRegistry};

use super::{
    attr::IrAttrValue,
    block::{Block, IrAggregateDef, Op, OpDetail, Region, RegionKind},
    dialect::IrDialectDecl,
    func::FuncInfo,
    ids::{AggregateId, AttrId, BlockId, FuncId, OpId, RegionId, TypeId, ValueId},
    loc::{TokenSpan, TokenSpanIndex},
    types::IrTypeParam,
    value::IrValue,
};

#[derive(Debug, Clone)]
pub enum IrAliasValue {
    /// !Vec3 = !array(!f32, 3)
    Type(TypeId, TokenSpanIndex),
    /// @Main = @main
    Global(IdentifierId, TokenSpanIndex),
    /// #Message = "Hello"
    StrLit(StringLiteralId, TokenSpanIndex),
    /// #attr = { cpu = "x86" }
    AttrValue(IrAttrValue, TokenSpanIndex),
    /// A dialect-defined value whose structure the native IR does not interpret.
    Dialect {
        kind: StringLiteralId,
        dialect: &'static str,
        token: TokenSpanIndex,
        payload: u64,
        resolved: bool,
    },
}

impl IrAliasValue {
    pub fn resolve_dialect(&mut self, p: u64) {
        if let Self::Dialect {
            payload, resolved, ..
        } = self
        {
            *payload = p;
            *resolved = true;
        }
    }
}

#[derive(Debug)]
pub struct IrAlias {
    pub name: IdentifierId,
    pub value: IrAliasValue,
    /// Source token of the alias name (first identifier token after the sigil).
    pub name_token: TokenSpanIndex,
    /// Parameters of a parameterized type alias (`!Pair(%T: !type, %U: !type)`).
    /// Empty for plain aliases. The `value` body references these by
    /// `IrType::TypeParam(name)`; they are substituted at resolve time.
    pub params: Vec<IrTypeParam>,
}

/// The IR module - an arena of ops, regions, blocks, and values, plus a symbol
/// table. Module / functions / globals are all `Op`s; the module op is `root`.
#[derive(Debug)]
pub struct IrModule {
    pub buf: TokenizedBuffer,
    pub dialects: DialectRegistry,

    pub ops: Arena<Op, OpId>,
    pub regions: Arena<Region, RegionId>,
    pub blocks: Arena<Block, BlockId>,
    pub values: Arena<IrValue, ValueId>,
    /// Dense typed detail for func-like ops, referenced by `OpDetail::Func`.
    pub funcs: ValueStore<FuncInfo, FuncId>,
    /// Interned source spans.
    pub token_spans: ValueStore<TokenSpan, TokenSpanIndex>,

    /// The root module op.
    pub root: OpId,

    /// The triple this module is compiled for. Drives `cfg` evaluation
    /// (conditional compilation) + codegen. Defaults to the host; set when
    /// cross-compiling. Distinct from the comptime VM's *host* arch.
    pub target: dark_lang_features::triple::TargetTriple,

    /// Dense nominal-aggregate detail (struct/union bodies), keyed by `AggregateId`.
    pub aggregates: ValueStore<IrAggregateDef, AggregateId>,

    // MARK: Module-level side declarations
    pub aliases: Vec<IrAlias>,
    pub dialect_decls: Vec<IrDialectDecl>,
}

impl IrModule {
    pub fn new(buf: TokenizedBuffer, reg: DialectRegistry) -> Self {
        let mut m = Self {
            buf,
            dialects: reg,
            ops: Arena::new(),
            regions: Arena::new(),
            blocks: Arena::new(),
            values: Arena::new(),
            funcs: ValueStore::new(),
            token_spans: ValueStore::new(),
            root: OpId::INVALID,
            target: dark_lang_features::triple::TargetTriple::current(),
            aggregates: ValueStore::new(),
            aliases: Vec::new(),
            dialect_decls: Vec::new(),
        };
        m.init_root();
        m
    }

    /// Create the root module op with one SsaCfg-free graph region + entry block.
    fn init_root(&mut self) {
        let name = self.intern_string("builtin.module");
        let mut op = Op::new(name);
        // module is isolated-from-above (nothing above it) and the root symbol
        // scope (holds top-level `@`-named symbols).
        op.flags |= crate::old_parser::op::OpFlags::ISOLATED_FROM_ABOVE
            | crate::old_parser::op::OpFlags::IS_SYMBOL_TABLE;
        let root = self.ops.insert(op);
        self.root = root;

        let region = self.regions.insert(Region {
            blocks: Vec::new(),
            kind: RegionKind::Graph,
            parent: root,
            params: Vec::new(),
            ret: Vec::new(),
        });
        let label = self.intern_ident("<module>");
        let block = self.blocks.insert(Block {
            label,
            label_token: TokenSpanIndex::INVALID,
            args: Vec::new(),
            first: OpId::INVALID,
            last: OpId::INVALID,
            preds: Vec::new(),
            attrs: AttrId::INVALID,
            parent: region,
        });
        self.regions[region].blocks.push(block);
        self.ops[root].regions.push(region);
    }

    /// The single block of the root module op - where top-level ops live.
    pub fn module_block(&self) -> BlockId {
        let region = self.ops[self.root].regions[0];
        self.regions[region].blocks[0]
    }

    /// Direct child ops of a single-region, single-block module-like op (root or
    /// a nested `module`). Returns the ops of its first region's first block;
    /// empty if the op has no region/block. Used to walk a symbol scope's
    /// immediate members.
    pub fn body_ops(&self, op: OpId) -> BlockOps<'_> {
        let block = self.ops[op]
            .regions
            .first()
            .and_then(|&r| self.regions[r].blocks.first().copied());
        match block {
            Some(b) => self.block_ops(b),
            None => BlockOps {
                module: self,
                cur: OpId::INVALID,
            },
        }
    }

    //  MARK: Intrusive op-list surgery
    /// Iterate a block's ops in order (walks `Op::next`). Borrows the module
    /// immutably for the walk; collect first if the body mutates the module.
    pub fn block_ops(&self, block: BlockId) -> BlockOps<'_> {
        BlockOps {
            module: self,
            cur: self.blocks[block].first,
        }
    }

    /// First op of a block (`INVALID` if empty).
    pub fn block_first(&self, block: BlockId) -> OpId {
        self.blocks[block].first
    }

    /// Last op of a block (`INVALID` if empty) — the terminator slot.
    pub fn block_last(&self, block: BlockId) -> OpId {
        self.blocks[block].last
    }

    /// True if a block has no ops.
    pub fn block_is_empty(&self, block: BlockId) -> bool {
        !self.blocks[block].first.is_valid()
    }

    /// Append `op` to the tail of `block`'s op list. Sets `op.parent`. O(1).
    pub fn append_op(&mut self, block: BlockId, op: OpId) {
        let last = self.blocks[block].last;
        {
            let o = &mut self.ops[op];
            o.parent = block;
            o.prev = last;
            o.next = OpId::INVALID;
        }
        if last.is_valid() {
            self.ops[last].next = op;
        } else {
            self.blocks[block].first = op;
        }
        self.blocks[block].last = op;
    }

    /// Splice `op` in immediately after `anchor` (same block). O(1).
    pub fn insert_op_after(&mut self, anchor: OpId, op: OpId) {
        let (block, next) = {
            let a = &self.ops[anchor];
            (a.parent, a.next)
        };
        {
            let o = &mut self.ops[op];
            o.parent = block;
            o.prev = anchor;
            o.next = next;
        }
        self.ops[anchor].next = op;
        if next.is_valid() {
            self.ops[next].prev = op;
        } else {
            self.blocks[block].last = op;
        }
    }

    /// Splice `op` in immediately before `anchor` (same block). O(1).
    pub fn insert_op_before(&mut self, anchor: OpId, op: OpId) {
        let (block, prev) = {
            let a = &self.ops[anchor];
            (a.parent, a.prev)
        };
        {
            let o = &mut self.ops[op];
            o.parent = block;
            o.prev = prev;
            o.next = anchor;
        }
        self.ops[anchor].prev = op;
        if prev.is_valid() {
            self.ops[prev].next = op;
        } else {
            self.blocks[block].first = op;
        }
    }

    /// Unlink `op` from its block's list (does not free the arena slot). Clears
    /// the op's links and parent. O(1). Pair with `ops.remove(op)` to erase.
    pub fn unlink_op(&mut self, op: OpId) {
        let (prev, next, block) = {
            let o = &self.ops[op];
            (o.prev, o.next, o.parent)
        };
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
        let o = &mut self.ops[op];
        o.prev = OpId::INVALID;
        o.next = OpId::INVALID;
        o.parent = BlockId::INVALID;
    }

    //  MARK: Arena builders
    pub fn add_op(&mut self, op: Op) -> OpId {
        self.ops.insert(op)
    }
    pub fn add_region(&mut self, region: Region) -> RegionId {
        self.regions.insert(region)
    }
    pub fn add_block(&mut self, block: Block) -> BlockId {
        self.blocks.insert(block)
    }
    pub fn add_value(&mut self, value: IrValue) -> ValueId {
        self.values.insert(value)
    }
    pub fn add_func(&mut self, info: FuncInfo) -> FuncId {
        self.funcs.add(info)
    }
    pub fn add_aggregate(&mut self, def: IrAggregateDef) -> AggregateId {
        self.aggregates.add(def)
    }
    pub fn aggregate_info(&self, id: AggregateId) -> &IrAggregateDef {
        self.aggregates.get(&id)
    }

    //  MARK: Arena accessors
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
    pub fn value(&self, id: ValueId) -> &IrValue {
        &self.values[id]
    }
    pub fn value_mut(&mut self, id: ValueId) -> &mut IrValue {
        &mut self.values[id]
    }
    pub fn func(&self, id: FuncId) -> &FuncInfo {
        self.funcs.get(&id)
    }
    pub fn func_mut(&mut self, id: FuncId) -> &mut FuncInfo {
        self.funcs.get_mut(&id)
    }

    /// Resolve an op's `Func` detail, if any.
    pub fn op_func(&self, id: OpId) -> Option<&FuncInfo> {
        match self.ops[id].detail {
            OpDetail::Func(fid) => Some(self.funcs.get(&fid)),
            OpDetail::None | OpDetail::Vm(_) => None,
        }
    }

    /// The integer opcode of a `vm.*` op, if this op is one. Hot-path dispatch
    /// (interpreter / encoder / lowering) reads this instead of the op-name.
    pub fn op_vm(&self, id: OpId) -> Option<crate::old_parser::ops::vm::VmOp> {
        match self.ops[id].detail {
            OpDetail::Vm(code) => Some(code),
            _ => None,
        }
    }

    //  MARK: Interning passthroughs
    pub fn intern_ident(&self, name: &str) -> IdentifierId {
        self.buf
            .value_store
            .write()
            .expect("write lock")
            .identifiers()
            .intern(name)
    }

    pub fn intern_string(&self, s: &str) -> StringLiteralId {
        self.buf
            .value_store
            .write()
            .expect("write lock")
            .string_literals()
            .intern(s)
    }

    /// Intern an integer literal into the shared store, returning its `IntId`.
    /// Used to synthesize `arith.const` integer operands (e.g. target-op folding).
    pub fn intern_int(&self, n: i64) -> dark_lang_common::value_store::IntId {
        self.buf
            .value_store
            .write()
            .expect("write lock")
            .get_ints_mut()
            .add(rug::Integer::from(n))
    }

    /// Read an interned integer literal as `i64` (`None` if absent or it doesn't
    /// fit). Used by constant folding.
    pub fn get_int(&self, id: dark_lang_common::value_store::IntId) -> Option<i64> {
        let guard = self.buf.value_store.read().expect("read lock");
        guard.get_ints().try_get(&id).and_then(|i| i.to_i64())
    }

    pub fn intern_token_span(&mut self, span: TokenSpan) -> TokenSpanIndex {
        self.token_spans.add(span)
    }

    pub fn get_ident(&self, id: IdentifierId) -> &'static str {
        self.buf
            .value_store
            .write()
            .expect("read lock")
            .identifiers_ref()
            .get(id)
    }

    pub fn get_string(&self, id: StringLiteralId) -> &'static str {
        self.buf
            .value_store
            .write()
            .expect("read lock")
            .string_literals_ref()
            .get(id)
    }

    pub fn get_token_span(&self, index: TokenSpanIndex) -> TokenSpan {
        *self.token_spans.get(&index)
    }
}

/// Forward iterator over a block's ops, walking the intrusive `Op::next` links.
/// Yields `OpId`s; resolve with `module.op(id)`. Holds an immutable borrow of
/// the module — collect into a `Vec` before mutating during a walk.
pub struct BlockOps<'m> {
    module: &'m IrModule,
    cur: OpId,
}

impl Iterator for BlockOps<'_> {
    type Item = OpId;

    fn next(&mut self) -> Option<OpId> {
        if !self.cur.is_valid() {
            return None;
        }
        let id = self.cur;
        self.cur = self.module.op(id).next;
        Some(id)
    }
}
