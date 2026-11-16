//! Absorbing a module: the ops of one module become a nested module of another.
//!
//! This is the link step of a unit (see `ir-units-and-versioning`): the program is one [`Module`], and a module made apart (another file, later a
//! precompiled one) joins it as `module @alias { … }`, which is how MLIR spells a nested module. After it, nothing tells the absorbed ops from the
//! ones that were always there: a pass sees one module, with a module inside it.
//!
//! What it has to settle, because the two modules were made apart:
//!
//! * **Ids of the arenas** (ops, regions, blocks, values) are those of the other module. Every item is inserted into this one and the ids it holds are
//!   rewritten from a map, so a module with holes in its arenas takes a module as well as a fresh one.
//! * **Names and numbers** (identifiers, strings, integers) are ids of the value store of the module's token buffer, and attributes (shared in the
//!   [`Context`]) and dialect payloads hold them. Both modules must have been lexed with the store of the context (`Context::value_store`), so that no
//!   id means two things; absorbing a module of another store is an error.
//! * **Positions** are tokens of the other module's own buffer, which this one does not have. Spans are dropped (from the ops, the values and the
//!   attributes) and each op that had one gets a `Loc::Source` of the other buffer instead, which the context's `SourceRegistry` keeps: a message about
//!   the op still shows the other file's text.
//! * **Locations** the other module made (`loc(…)`, a front end's tokens) are copied over.
//! * **Symbols** are defined in this module's tables, in the tables of the absorbed modules.
//!
//! * **Data of a dialect that sits beside an op** (`Op::payload`) is either an index into this module's own tables, which are copied over and indexed from
//!   where the module's end was (assembly operand lists, `Module::asm_operands`; the functions of `Module::add_func`), or it is not an index of the
//!   module at all. The payload of an interned type or attribute (`!llvm.struct`, `#affine.map`) names an entry of a store the [`Context`] owns, so it
//!   means the same in every module of the context and moves as it is. A payload of an op that is neither of those is refused.

use std::sync::Arc;

use ahash::AHashMap;
use dark_lang_adt::arena::ArenaKey;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};

use super::{
    attr::AttrValue,
    context::Context,
    dialect::reg::DialectId,
    flags::OpFlags,
    ids::{AttrId, BlockId, FuncId, OpId, RegionId, TypeId, ValueId},
    loc::{CaptureTable, CaptureTableId, Loc, LocId, TokenSpanIndex},
    module::Module,
    op::{Op, Param, Successor, Use},
    operands::{AsmMem, AsmMemTerm, AsmOperand},
    dialect::ids::DialectPayload,
    source::{SourceRegistry, TokenSource},
    types::{Dim, Field, GenericArg, GenericVar, Type, TypeSig, VecDim},
    value::ValueDef,
};

/// Why a module could not be absorbed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbsorbError {
    /// The modules were lexed with different value stores, so an identifier id of one means another name in the other.
    OtherValueStore,
    /// The locations of this module are shared with a shard that is still running.
    Shared,
    /// A symbol of that name is already defined in the module.
    Duplicate(String),
    /// An op holds data its dialect keeps for it (`Op::payload`) that is not an assembly operand list or a function of the module, so nothing says where to
    /// move it. The name of the op.
    Payload(String),
}

impl std::fmt::Display for AbsorbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AbsorbError::OtherValueStore => write!(
                f,
                "the module was not lexed with the value store of this module's context (use `Context::value_store`)"
            ),
            AbsorbError::Shared => write!(f, "the locations of the module are shared with a running shard"),
            AbsorbError::Duplicate(name) => write!(f, "`{name}` is already defined"),
            AbsorbError::Payload(name) => {
                write!(f, "`{name}` holds data of its dialect that is not an assembly operand list or a function, so it cannot be moved to another module")
            }
        }
    }
}

impl std::error::Error for AbsorbError {}

/// What the payload of an op of the absorbed module indexes.
enum PayloadKind {
    Asm { index: u32, extra: u32 },
    Func(FuncId),
}

/// Where each item of the absorbed module went.
#[derive(Default)]
struct Maps {
    ops: AHashMap<OpId, OpId>,
    regions: AHashMap<RegionId, RegionId>,
    blocks: AHashMap<BlockId, BlockId>,
    values: AHashMap<ValueId, ValueId>,
    funcs: AHashMap<FuncId, FuncId>,
}

impl Maps {
    fn op(&self, id: OpId) -> OpId {
        self.ops.get(&id).copied().unwrap_or(id)
    }

    fn region(&self, id: RegionId) -> RegionId {
        self.regions.get(&id).copied().unwrap_or(id)
    }

    fn block(&self, id: BlockId) -> BlockId {
        self.blocks.get(&id).copied().unwrap_or(id)
    }

    fn value(&self, id: ValueId) -> ValueId {
        self.values.get(&id).copied().unwrap_or(id)
    }

    fn uses(&self, uses: &mut [Use]) {
        for u in uses {
            u.value = self.value(u.value);
            u.span = TokenSpanIndex::INVALID;
        }
    }
}

/// Copies the locations of the module that is absorbed, one at a time, remembering where each went.
struct Locs<'a> {
    from: &'a Module,
    locations: &'a mut dark_lang_common::value_store::ValueStore<Loc, LocId>,
    tables: &'a mut dark_lang_common::value_store::ValueStore<CaptureTable, CaptureTableId>,
    moved: AHashMap<LocId, LocId>,
    moved_tables: AHashMap<CaptureTableId, CaptureTableId>,
    /// The id the buffer of the absorbed module has in the context's `SourceRegistry`.
    source: u32,
}

impl Locs<'_> {
    fn copy(&mut self, id: LocId) -> LocId {
        if !id.is_valid() {
            return id;
        }
        if let Some(&done) = self.moved.get(&id) {
            return done;
        }
        let Some(loc) = self.from.locations.try_get(&id) else {
            return LocId::INVALID;
        };
        let new = match loc {
            Loc::File { file, line, col } => Loc::File { file: *file, line: *line, col: *col },
            Loc::FileRange { file, line, col, end_line, end_col } => {
                Loc::FileRange { file: *file, line: *line, col: *col, end_line: *end_line, end_col: *end_col }
            }
            Loc::Tagged { base, table } => {
                let (base, table) = (*base, *table);
                Loc::Tagged { base: self.copy(base), table: self.table(table) }
            }
            Loc::Unknown => Loc::Unknown,
            Loc::Source { source, first, last } => Loc::Source { source: *source, first: *first, last: *last },
            Loc::Name(name) => Loc::Name(*name),
            Loc::Callsite { callee, caller } => {
                let (callee, caller) = (*callee, *caller);
                Loc::Callsite { callee: self.copy(callee), caller: self.copy(caller) }
            }
            Loc::Fused { locs, metadata } => {
                let (locs, metadata) = (locs.clone(), *metadata);
                Loc::Fused { locs: locs.into_iter().map(|l| self.copy(l)).collect(), metadata }
            }
        };
        let new = self.locations.add(new);
        self.moved.insert(id, new);
        new
    }

    fn table(&mut self, id: CaptureTableId) -> CaptureTableId {
        if let Some(&done) = self.moved_tables.get(&id) {
            return done;
        }
        let Some(table) = self.from.capture_tables.try_get(&id) else {
            return id;
        };
        let (name, entries) = (table.name, table.entries.clone());
        let entries = entries.into_iter().map(|(n, l)| (n, self.copy(l))).collect();
        let new = self.tables.add(CaptureTable { name, entries });
        self.moved_tables.insert(id, new);
        new
    }

    /// The location of an op that had none: the tokens of its name, in the buffer that was absorbed.
    fn of_tokens(&mut self, span: TokenSpanIndex) -> LocId {
        if !span.is_valid() {
            return LocId::INVALID;
        }
        let Some(span) = self.from.spans.try_get(&span) else {
            return LocId::INVALID;
        };
        if !span.is_valid() {
            return LocId::INVALID;
        }
        let first = span.start_index().value().max(0) as u32;
        let last = (span.end_index().value().max(0) as u32).max(first);
        self.locations.add(Loc::Source { source: self.source, first, last })
    }
}

/// Rewrites what the interned types and attributes of the absorbed module hold that means something only there: the ops that generic parameters
/// and applied definitions name (`GenericVar::owner`, `Type::Apply::def`), the ids of its dialects, and the token spans of its buffer.
struct Rewriter<'a> {
    ctx: &'a Context,
    ops: &'a AHashMap<OpId, OpId>,
    dialects: &'a AHashMap<DialectId, DialectId>,
    types: AHashMap<TypeId, TypeId>,
    attrs: AHashMap<AttrId, AttrId>,
}

impl Rewriter<'_> {
    fn var(&self, var: GenericVar) -> GenericVar {
        GenericVar { owner: self.ops.get(&var.owner).copied().unwrap_or(var.owner), index: var.index }
    }

    fn dialect(&self, id: DialectId) -> DialectId {
        self.dialects.get(&id).copied().unwrap_or(id)
    }

    fn dim(&self, dim: Dim) -> Dim {
        match dim {
            Dim::Param(var) => Dim::Param(self.var(var)),
            other => other,
        }
    }

    fn ty(&mut self, id: TypeId) -> TypeId {
        if !id.is_valid() {
            return id;
        }
        let (base, constant) = (id.base(), id.is_const());
        let new = match self.types.get(&base) {
            Some(&done) => done,
            None => {
                let new = match self.ctx.get_type(base) {
                    Some(ty) => {
                        let ty = (*ty).clone();
                        let rewritten = self.rewrite_type(ty);
                        self.ctx.intern_type(rewritten)
                    }
                    None => base,
                };
                self.types.insert(base, new);
                new
            }
        };
        if constant { new.with_const() } else { new }
    }

    fn rewrite_type(&mut self, ty: Type) -> Type {
        match ty {
            Type::Vector { elem, dims } => Type::Vector {
                elem: self.ty(elem),
                dims: dims
                    .into_iter()
                    .map(|d| match d {
                        VecDim::Param(var) => VecDim::Param(self.var(var)),
                        other => other,
                    })
                    .collect(),
            },
            Type::Tensor { elem, dims, attrs } => Type::Tensor {
                elem: self.ty(elem),
                dims: dims.into_iter().map(|d| self.dim(d)).collect(),
                attrs: self.attr(attrs),
            },
            Type::Memref { elem, dims, attrs } => Type::Memref {
                elem: self.ty(elem),
                dims: dims.into_iter().map(|d| self.dim(d)).collect(),
                attrs: self.attr(attrs),
            },
            Type::Unranked { memref, elem } => Type::Unranked { memref, elem: self.ty(elem) },
            Type::Complex(elem) => Type::Complex(self.ty(elem)),
            Type::Array { elem, len } => Type::Array { elem: self.ty(elem), len: self.dim(len) },
            Type::Aggregate { kind, fields, repr } => Type::Aggregate {
                kind,
                fields: fields.into_iter().map(|f| Field { name: f.name, ty: self.ty(f.ty) }).collect(),
                repr,
            },
            Type::Func(sig) => Type::Func(TypeSig {
                inputs: sig.inputs.into_iter().map(|t| self.ty(t)).collect(),
                outputs: sig.outputs.into_iter().map(|t| self.ty(t)).collect(),
            }),
            Type::Dialect { kind, dialect, payload } => Type::Dialect { kind, dialect: self.dialect(dialect), payload },
            Type::Generic(var) => Type::Generic(self.var(var)),
            Type::Apply { def, args } => Type::Apply {
                def: self.ops.get(&def).copied().unwrap_or(def),
                args: args
                    .into_iter()
                    .map(|a| match a {
                        GenericArg::Type(t) => GenericArg::Type(self.ty(t)),
                        GenericArg::Const(c) => GenericArg::Const(self.attr(c)),
                        GenericArg::Param(var) => GenericArg::Param(self.var(var)),
                    })
                    .collect(),
            },
            other => other,
        }
    }

    fn param(&mut self, p: &Param, values: &AHashMap<ValueId, ValueId>) -> Param {
        Param {
            value: values.get(&p.value).copied().unwrap_or(p.value),
            value_span: TokenSpanIndex::INVALID,
            ty: self.ty(p.ty),
            ty_span: TokenSpanIndex::INVALID,
            attrs: self.attr(p.attrs),
        }
    }

    /// An assembly operand without the spans it holds and with its types rewritten (registers, labels and numbers are ids of the shared store).
    fn operand(&mut self, operand: AsmOperand) -> AsmOperand {
        let none = TokenSpanIndex::INVALID;
        match operand {
            AsmOperand::Reg(name, _) => AsmOperand::Reg(name, none),
            AsmOperand::RegList(items) => AsmOperand::RegList(items.into_iter().map(|(n, _)| (n, none)).collect()),
            AsmOperand::Mem(mem) => {
                let AsmMem { ty, terms, writeback, disp_form, .. } = *mem;
                let terms = terms
                    .into_iter()
                    .map(|t| match t {
                        AsmMemTerm::Reg { name, neg, comma, .. } => AsmMemTerm::Reg { name, neg, comma, span: none },
                        AsmMemTerm::Imm { value, neg, hash, comma, .. } => AsmMemTerm::Imm { value, neg, hash, comma, span: none },
                        AsmMemTerm::Scaled { reg, scale, comma, .. } => AsmMemTerm::Scaled { reg, scale, comma, span: none },
                        AsmMemTerm::Shift { kind, amount, hash, .. } => AsmMemTerm::Shift { kind, amount, hash, span: none },
                        AsmMemTerm::Symbol { name, comma, .. } => AsmMemTerm::Symbol { name, comma, span: none },
                    })
                    .collect();
                AsmOperand::Mem(Box::new(AsmMem { ty: self.ty(ty), terms, writeback, disp_form, span: none }))
            }
            AsmOperand::Shift { kind, amount, hash, .. } => AsmOperand::Shift { kind, amount, hash, span: none },
            AsmOperand::Imm { id, ty, radix, neg, hash, .. } => AsmOperand::Imm { id, ty: self.ty(ty), radix, neg, hash, span: none },
            AsmOperand::Real { id, ty, neg, hash, .. } => AsmOperand::Real { id, ty: self.ty(ty), neg, hash, span: none },
            AsmOperand::Str(s, _) => AsmOperand::Str(s, none),
            AsmOperand::SymbolRef(path) => AsmOperand::SymbolRef(path.into_iter().map(|(n, _)| (n, none)).collect()),
            AsmOperand::Label(name, _) => AsmOperand::Label(name, none),
            AsmOperand::SymbolicImm(name) => AsmOperand::SymbolicImm(name),
        }
    }

    /// `attr` without the token spans it holds (they index the token buffer of the module it was made in), and with the types in it rewritten.
    fn attr(&mut self, attr: AttrId) -> AttrId {
        if !attr.is_valid() {
            return attr;
        }
        if let Some(&done) = self.attrs.get(&attr) {
            return done;
        }
        let Some(value) = self.ctx.get_attr(attr) else {
            return attr;
        };
        let rewritten = self.value((*value).clone());
        let new = self.ctx.intern_attr(rewritten);
        self.attrs.insert(attr, new);
        new
    }

    fn value(&mut self, value: AttrValue) -> AttrValue {
        let none = TokenSpanIndex::INVALID;
        match value {
            AttrValue::Int(v, _) => AttrValue::Int(v, none),
            AttrValue::Real(v, _) => AttrValue::Real(v, none),
            AttrValue::Bool(v, _) => AttrValue::Bool(v, none),
            AttrValue::Unit(_) => AttrValue::Unit(none),
            AttrValue::Typed { value, ty, .. } => AttrValue::Typed { value: self.attr(value), ty: self.ty(ty), span: none },
            AttrValue::Str(v, _) => AttrValue::Str(v, none),
            AttrValue::Id(v, _) => AttrValue::Id(v, none),
            AttrValue::Type(v, _) => AttrValue::Type(self.ty(v), none),
            AttrValue::SymbolRef(path, _) => AttrValue::SymbolRef(path, none),
            AttrValue::List(items, _) => AttrValue::List(items.into_iter().map(|v| self.value(v)).collect(), none),
            AttrValue::Dict(items, _) => AttrValue::Dict(items.into_iter().map(|(k, v)| (k, self.attr(v))).collect(), none),
            AttrValue::Dense { ty, data, .. } => AttrValue::Dense { ty: self.ty(ty), data, span: none },
            AttrValue::Sparse { ty, indices, values, .. } => {
                AttrValue::Sparse { ty: self.ty(ty), indices: self.attr(indices), values: self.attr(values), span: none }
            }
            AttrValue::DenseResource { name, ty, .. } => AttrValue::DenseResource { name, ty: self.ty(ty), span: none },
            AttrValue::DenseArray { elem, values, .. } => {
                AttrValue::DenseArray { elem: self.ty(elem), values: values.into_iter().map(|v| self.value(v)).collect(), span: none }
            }
            AttrValue::Distinct { id, value, .. } => AttrValue::Distinct { id, value: self.attr(value), span: none },
            AttrValue::Opaque { dialect, text, .. } => AttrValue::Opaque { dialect, text, span: none },
            AttrValue::Dialect { name, id, body, payload } => {
                AttrValue::Dialect { name, id: self.dialect(id), body: self.attr(body), payload }
            }
        }
    }
}

impl Module {
    /// Makes the ops of `other` a nested module of this one, named `alias` (`module @alias { … }`, appended to the top level), and returns the op of that
    /// module. Both must have been lexed with the value store of `ctx`.
    ///
    /// Every symbol of the absorbed module is defined in the tables, so references from either side resolve; the symbols are not hoisted, so a pass that
    /// runs after this sees the nesting as written (`flatten-symbols` removes it for what runs the program).
    pub fn absorb_module(&mut self, ctx: &Context, other: Module, alias: &str) -> Result<OpId, AbsorbError> {
        if !Arc::ptr_eq(&self.buf.value_store, &other.buf.value_store) {
            return Err(AbsorbError::OtherValueStore);
        }
        // what an op's payload is, by the op: a list of assembly operands, or the function of a symbol; anything else has nowhere to go
        let asm_names: Vec<_> = ["asm.inst", "asm.label", "asm.directive", "asm.raw", "asm.block"].iter().map(|n| other.intern_string(n)).collect();
        let mut kinds: AHashMap<OpId, PayloadKind> = AHashMap::new();
        for (id, op) in other.ops.iter() {
            if !op.payload.is_valid() {
                continue;
            }
            let (index, extra) = op.payload.to_u32s();
            if asm_names.contains(&op.name) && (index as usize) < other.asm_operands.len() {
                kinds.insert(id, PayloadKind::Asm { index, extra });
            } else if op.flags.contains(OpFlags::SYMBOL) && other.funcs.get(FuncId::new(index, extra)).is_some() {
                kinds.insert(id, PayloadKind::Func(FuncId::new(index, extra)));
            } else {
                return Err(AbsorbError::Payload(other.get_string(op.name).to_owned()));
            }
        }
        // every way to fail is behind us before anything of this module is changed: the stores of locations must be ours to add to
        if Arc::get_mut(&mut self.locations).is_none() || Arc::get_mut(&mut self.capture_tables).is_none() {
            return Err(AbsorbError::Shared);
        }
        let alias_name = self.intern_ident(alias);
        if self.symbols.lookup(self.root, alias_name).is_some_and(|op| self.ops.get(op).is_some()) {
            return Err(AbsorbError::Duplicate(alias.to_owned()));
        }
        // the dialects of the other module (its ids name dialects of its own registry) are found, or added, in this one
        let missing: Vec<_> = other
            .loc_reg
            .dialects()
            .iter()
            .filter(|d| self.loc_reg.id_of(d.name()).is_none())
            .cloned()
            .collect();
        if !missing.is_empty() {
            self.loc_reg = Arc::new(self.loc_reg.extended(missing));
        }
        let mut dialects: AHashMap<DialectId, DialectId> = AHashMap::new();
        for d in other.loc_reg.dialects() {
            if let (Some(old), Some(new)) = (other.loc_reg.id_of(d.name()), self.loc_reg.id_of(d.name())) {
                dialects.insert(old, new);
            }
        }
        let source: Arc<dyn TokenSource> = other.buf.clone();
        let source = ctx.extension::<SourceRegistry>().add(source);
        let Self { locations, capture_tables, .. } = self;
        let (Some(locations), Some(tables)) = (Arc::get_mut(locations), Arc::get_mut(capture_tables)) else {
            unreachable!("checked above")
        };
        let mut locs = Locs { from: &other, locations, tables, moved: AHashMap::new(), moved_tables: AHashMap::new(), source };
        // the items come in first, still holding the ids of the other module; the maps say where each went
        let mut maps = Maps::default();
        for (id, op) in other.ops.iter() {
            maps.ops.insert(id, self.ops.insert(op.clone()));
        }
        for (id, region) in other.regions.iter() {
            maps.regions.insert(id, self.regions.insert(region.clone()));
        }
        for (id, block) in other.blocks.iter() {
            maps.blocks.insert(id, self.blocks.insert(block.clone()));
        }
        for (id, value) in other.values.iter() {
            maps.values.insert(id, self.values.insert(value.clone()));
        }

        // the assembly operand lists and the functions are copied the same way, and fixed with the rest
        let asm_base = self.asm_operands.len() as u32;
        self.asm_operands.extend(other.asm_operands.iter().cloned());
        for (id, func) in other.funcs.iter() {
            maps.funcs.insert(id, self.funcs.insert(func.clone()));
        }

        // then every id they hold is replaced
        let mut rewriter = Rewriter { ctx, ops: &maps.ops, dialects: &dialects, types: AHashMap::new(), attrs: AHashMap::new() };
        for (old, &new) in &maps.ops {
            let op: &mut Op = &mut self.ops[new];
            let loc = if op.loc.is_valid() { locs.copy(op.loc) } else { locs.of_tokens(op.name_span) };
            op.loc = loc;
            op.operand_locs = std::mem::take(&mut op.operand_locs).into_iter().map(|l| locs.copy(l)).collect();
            op.name_span = TokenSpanIndex::INVALID;
            op.dialect = dialects.get(&op.dialect).copied().unwrap_or(op.dialect);
            maps.uses(&mut op.operands);
            for (v, s) in &mut op.results {
                *v = maps.value(*v);
                *s = TokenSpanIndex::INVALID;
            }
            for succ in &mut op.successors {
                let Successor { block, args, span } = succ;
                *block = maps.block(*block);
                maps.uses(args);
                *span = TokenSpanIndex::INVALID;
            }
            for r in &mut op.regions {
                *r = maps.region(*r);
            }
            op.parent = maps.block(op.parent);
            op.prev = maps.op(op.prev);
            op.next = maps.op(op.next);
            op.attrs = rewriter.attr(op.attrs);
            match kinds.get(old) {
                Some(&PayloadKind::Asm { index, extra }) => op.payload = DialectPayload::from_u32s(asm_base + index, extra),
                Some(&PayloadKind::Func(func)) => {
                    let new = maps.funcs[&func];
                    op.payload = DialectPayload::from_u32s(new.index(), new.generation());
                }
                None => {}
            }
        }
        for list in &mut self.asm_operands[asm_base as usize..] {
            for operand in list.iter_mut() {
                *operand = rewriter.operand(std::mem::replace(operand, AsmOperand::SymbolicImm(Default::default())));
            }
        }
        for &new in maps.funcs.values() {
            let func = &mut self.funcs[new];
            func.name_span = TokenSpanIndex::INVALID;
            func.params = func.params.iter().map(|p| rewriter.param(p, &maps.values)).collect();
            for (ty, span) in &mut func.ret_ty {
                *ty = rewriter.ty(*ty);
                *span = TokenSpanIndex::INVALID;
            }
            func.attrs = rewriter.attr(func.attrs);
            func.body = maps.region(func.body);
            func.parent = maps.op(func.parent);
        }
        for &new in maps.regions.values() {
            let region = &mut self.regions[new];
            for b in &mut region.blocks {
                *b = maps.block(*b);
            }
            region.parent = maps.op(region.parent);
            region.ret_span = TokenSpanIndex::INVALID;
            for p in &mut region.params {
                p.value = maps.value(p.value);
                p.value_span = TokenSpanIndex::INVALID;
                p.ty_span = TokenSpanIndex::INVALID;
                p.ty = rewriter.ty(p.ty);
                p.attrs = rewriter.attr(p.attrs);
            }
        }
        for &new in maps.blocks.values() {
            let block = &mut self.blocks[new];
            block.label_span = TokenSpanIndex::INVALID;
            for a in &mut block.args {
                *a = maps.value(*a);
            }
            block.head = maps.op(block.head);
            block.tail = maps.op(block.tail);
            for p in &mut block.preds {
                *p = maps.block(*p);
            }
            block.attrs = rewriter.attr(block.attrs);
            block.parent = maps.region(block.parent);
        }
        for &new in maps.values.values() {
            let value = &mut self.values[new];
            value.ty = rewriter.ty(value.ty);
            value.ty_span = TokenSpanIndex::INVALID;
            value.name_span = TokenSpanIndex::INVALID;
            value.loc = locs.copy(value.loc);
            value.def = match value.def {
                ValueDef::BlockArg { block, index } => ValueDef::BlockArg { block: maps.block(block), index },
                ValueDef::OpResult { op } => ValueDef::OpResult { op: maps.op(op) },
                other => other,
            };
        }

        // the root of the other module is now a module like any other, named for what the importer calls it
        let root = maps.op(other.root);
        self.name_symbol(ctx, root, alias, alias_name);
        self.ops[root].flags |= OpFlags::SYMBOL | OpFlags::SYMBOL_TABLE | OpFlags::ISOLATED_FROM_ABOVE;
        self.append_op(self.module_block(), root);

        // every symbol it defines is in the tables of the module it is in
        for &new in maps.ops.values() {
            let name = self.ops[new].sym_name;
            if !name.is_valid() {
                continue;
            }
            if let Some(table) = self.enclosing_table(self.ops[new].parent) {
                self.symbols.define(table, name, new, TokenIndex::INVALID);
            }
        }
        Ok(root)
    }

    /// Gives `op` the symbol name `name`, as its `sym_name` field and the attribute that carries it.
    pub(crate) fn name_symbol(&mut self, ctx: &Context, op: OpId, name: &str, ident: dark_lang_common::value_store::IdentifierId) {
        let key = self.keys.sym_name;
        let text = self.intern_string(name);
        let value = ctx.intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        let mut items = match ctx.get_attr(self.ops[op].attrs).map(|a| (*a).clone()) {
            Some(AttrValue::Dict(items, _)) => items,
            _ => Vec::new(),
        };
        match items.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = value,
            None => items.push((key, value)),
        }
        self.ops[op].attrs = ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        self.ops[op].sym_name = ident;
    }
}
