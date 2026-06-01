use ahash::AHashMap;
use dark_lang_common::value_store::{IdentifierId, StringLiteralId, ValueStore};

use crate::parser::{TokenizedBuffer, op::DialectRegistry};

use super::{
    attr::IrAttrValue,
    block::{Block, IrAggregateDef, Op, OpDetail, Region, RegionKind},
    dialect::IrDialectDecl,
    func::FuncInfo,
    ids::{AttrId, BlockId, FuncId, OpId, RegionId, AggregateId, TypeId, ValueId},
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

    pub ops: ValueStore<Op, OpId>,
    pub regions: ValueStore<Region, RegionId>,
    pub blocks: ValueStore<Block, BlockId>,
    pub values: ValueStore<IrValue, ValueId>,
    /// Dense typed detail for func-like ops, referenced by `OpDetail::Func`.
    pub funcs: ValueStore<FuncInfo, FuncId>,
    /// Interned source spans.
    pub token_spans: ValueStore<TokenSpan, TokenSpanIndex>,

    /// Symbol table: `@name` → defining op.
    pub symbols: AHashMap<IdentifierId, OpId>,
    /// The root module op.
    pub root: OpId,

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
            ops: ValueStore::new(),
            regions: ValueStore::new(),
            blocks: ValueStore::new(),
            values: ValueStore::new(),
            funcs: ValueStore::new(),
            token_spans: ValueStore::new(),
            symbols: AHashMap::new(),
            root: OpId::INVALID,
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
        // module is isolated-from-above (nothing above it).
        op.flags |= crate::parser::op::OpFlags::ISOLATED_FROM_ABOVE;
        let root = self.ops.add(op);
        self.root = root;

        let region = self.regions.add(Region {
            blocks: Vec::new(),
            kind: RegionKind::Graph,
            parent: root,
            params: Vec::new(),
        });
        let label = self.intern_ident("<module>");
        let block = self.blocks.add(Block {
            label,
            label_token: TokenSpanIndex::INVALID,
            args: Vec::new(),
            ops: Vec::new(),
            preds: Vec::new(),
            attrs: AttrId::INVALID,
            parent: region,
        });
        self.regions.get_mut(&region).blocks.push(block);
        self.ops.get_mut(&root).regions.push(region);
    }

    /// The single block of the root module op - where top-level ops live.
    pub fn module_block(&self) -> BlockId {
        let region = self.ops.get(&self.root).regions[0];
        self.regions.get(&region).blocks[0]
    }

    //  MARK: Arena builders
    pub fn add_op(&mut self, op: Op) -> OpId {
        self.ops.add(op)
    }
    pub fn add_region(&mut self, region: Region) -> RegionId {
        self.regions.add(region)
    }
    pub fn add_block(&mut self, block: Block) -> BlockId {
        self.blocks.add(block)
    }
    pub fn add_value(&mut self, value: IrValue) -> ValueId {
        self.values.add(value)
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
        self.ops.get(&id)
    }
    pub fn op_mut(&mut self, id: OpId) -> &mut Op {
        self.ops.get_mut(&id)
    }
    pub fn region(&self, id: RegionId) -> &Region {
        self.regions.get(&id)
    }
    pub fn region_mut(&mut self, id: RegionId) -> &mut Region {
        self.regions.get_mut(&id)
    }
    pub fn block(&self, id: BlockId) -> &Block {
        self.blocks.get(&id)
    }
    pub fn block_mut(&mut self, id: BlockId) -> &mut Block {
        self.blocks.get_mut(&id)
    }
    pub fn value(&self, id: ValueId) -> &IrValue {
        self.values.get(&id)
    }
    pub fn value_mut(&mut self, id: ValueId) -> &mut IrValue {
        self.values.get_mut(&id)
    }
    pub fn func(&self, id: FuncId) -> &FuncInfo {
        self.funcs.get(&id)
    }
    pub fn func_mut(&mut self, id: FuncId) -> &mut FuncInfo {
        self.funcs.get_mut(&id)
    }

    /// Resolve an op's `Func` detail, if any.
    pub fn op_func(&self, id: OpId) -> Option<&FuncInfo> {
        match self.ops.get(&id).detail {
            OpDetail::Func(fid) => Some(self.funcs.get(&fid)),
            OpDetail::None => None,
        }
    }

    //  MARK: Symbol table
    pub fn define_symbol(&mut self, name: IdentifierId, op: OpId) {
        self.symbols.insert(name, op);
    }
    pub fn lookup_symbol(&self, name: IdentifierId) -> Option<OpId> {
        self.symbols.get(&name).copied()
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
