//! Reading one item back into a module: the ops, regions, blocks and values are made in the module that loads them (its ids, its value store), so
//! nothing of another module has to be rewritten.

use dark_lang_common::value_store::{IdentifierId, Real};
use rug::Integer;
use smallvec::SmallVec;

use super::{
    DilmError,
    bytes::Reader,
    encode,
};
use crate::parser::{
    ir::{
        attr::{AttrValue, DenseData, ElemKind},
        context::Context,
        dialect::{dialect::ParseContext, reg::DialectId},
        flags::OpFlags,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::{LocId, TokenSpanIndex},
        module::Module,
        op::{Block, Op, Param, Region, RegionKind, Successor, Use},
        types::{AggKind, Dim, Field, GenericArg, GenericVar, Repr, Type, TypeSig, VecDim},
        value::{Value, ValueDef},
    },
};

/// What a load is given besides the bytes of the item.
pub(super) struct LoadCx<'a> {
    /// Where the ops that the source map does not place were written.
    pub loc: LocId,
    /// The place of each op the source map names (sorted by number).
    pub op_locs: &'a [(u32, LocId)],
    /// The module whose table the symbols that types name outside the item are looked up in.
    pub scope: OpId,
    /// What to change in the ops of dialects that were upgraded.
    pub upgrades: &'a super::upgrade::Plan,
}

/// The tables of an item, decoded as they are asked for (a type can name an attribute and an attribute a type, so no one order serves).
struct Tables<'a> {
    ctx: &'a Context,
    module: &'a Module,
    strings: Vec<&'a str>,
    type_raw: Vec<&'a [u8]>,
    attr_raw: Vec<&'a [u8]>,
    types: Vec<Option<TypeId>>,
    attrs: Vec<Option<AttrId>>,
    ops: &'a [OpId],
    /// The top-level symbol of that name where the item goes, for a type that names one outside the item.
    resolve: &'a dyn Fn(&str) -> Option<OpId>,
}

impl<'a> Tables<'a> {
    fn s(&self, n: u64) -> Result<&'a str, DilmError> {
        self.strings.get(n as usize).copied().ok_or_else(|| DilmError::Corrupt("a string that is not in the table".into()))
    }

    fn opt_s(&self, n: u64) -> Result<Option<&'a str>, DilmError> {
        if n == 0 { Ok(None) } else { self.s(n - 1).map(Some) }
    }

    fn ident(&self, n: u64) -> Result<IdentifierId, DilmError> {
        Ok(self.module.intern_ident(self.s(n)?))
    }

    fn dialect(&self, name: &str) -> DialectId {
        self.module
            .loc_reg
            .id_of(name)
            .or_else(|| self.ctx.registry.read().id_of(name))
            .unwrap_or(DialectId::INVALID)
    }

    fn op(&self, n: u64) -> Result<OpId, DilmError> {
        self.ops.get(n as usize).copied().ok_or_else(|| DilmError::Corrupt("an op that is not in the item".into()))
    }

    /// An op named by a type (see `Encoder::op_ref`).
    fn op_ref(&self, n: u64) -> Result<OpId, DilmError> {
        if n & 1 == 0 {
            return self.op(n >> 1);
        }
        let name = self.s(n >> 1)?;
        (self.resolve)(name).ok_or_else(|| DilmError::Corrupt(format!("the item names `{name}`, which is not defined before it")))
    }

    /// A parameter: its position, then its bound (0 and a trait's name, or 1 and the type of a value).
    fn var(&mut self, r: &mut Reader) -> Result<GenericVar, DilmError> {
        let index = r.var()? as u32;
        Ok(match r.u8()? {
            0 => GenericVar::of_trait(self.ctx, index, self.s(r.var()?)?),
            1 => {
                let ty = self.ty(r.var()?)?;
                GenericVar::of_value(index, ty)
            }
            _ => return Err(DilmError::Corrupt("a parameter bound of a kind that is not known".into())),
        })
    }

    fn dim(&mut self, r: &mut Reader) -> Result<Dim, DilmError> {
        Ok(match r.u8()? {
            0 => Dim::Fixed(r.var()?),
            1 => Dim::Dynamic,
            2 => Dim::Param(self.var(r)?),
            _ => return Err(DilmError::Corrupt("a dimension of a kind that is not known".into())),
        })
    }

    /// A reference to a type (see `Encoder::ty`).
    fn ty(&mut self, reference: u64) -> Result<TypeId, DilmError> {
        if reference == 0 {
            return Ok(TypeId::INVALID);
        }
        let reference = reference - 1;
        let (n, constant) = ((reference >> 1) as usize, reference & 1 == 1);
        let id = match self.types.get(n).copied().ok_or_else(|| DilmError::Corrupt("a type that is not in the table".into()))? {
            Some(id) => id,
            None => {
                let raw = self.type_raw[n];
                let mut r = Reader::new(raw);
                let ty = self.read_type(&mut r)?;
                let id = self.ctx.intern_type(ty);
                self.types[n] = Some(id);
                id
            }
        };
        Ok(if constant { id.with_const() } else { id })
    }

    fn read_type(&mut self, r: &mut Reader) -> Result<Type, DilmError> {
        use encode::*;
        Ok(match r.u8()? {
            INTEGER => Type::Integer(r.var()? as u32),
            SIGNED => Type::Signed(r.var()? as u32),
            UNSIGNED => Type::Unsigned(r.var()? as u32),
            MXI8 => Type::Mxi8,
            TOKEN => Type::Token,
            OPAQUE => {
                let (dialect, text) = (self.s(r.var()?)?, self.s(r.var()?)?);
                Type::Opaque { dialect: self.module.intern_string(dialect), text: self.module.intern_string(text) }
            }
            FLOAT => Type::Float(*FLOATS.get(r.u8()? as usize).ok_or_else(|| DilmError::Corrupt("a float type that is not known".into()))?),
            INDEX => Type::Index,
            PTR => Type::Ptr,
            VECTOR => {
                let elem = self.ty(r.var()?)?;
                let n = r.count()?;
                let mut dims = SmallVec::new();
                for _ in 0..n {
                    dims.push(match r.u8()? {
                        0 => VecDim::Fixed(r.var()? as u32),
                        1 => VecDim::Scalable(r.var()? as u32),
                        2 => VecDim::Param(self.var(r)?),
                        _ => return Err(DilmError::Corrupt("a vector dimension of a kind that is not known".into())),
                    });
                }
                Type::Vector { elem, dims }
            }
            kind @ (TENSOR | MEMREF) => {
                let elem = self.ty(r.var()?)?;
                let n = r.count()?;
                let mut dims = SmallVec::new();
                for _ in 0..n {
                    dims.push(self.dim(r)?);
                }
                let attrs = self.attr(r.var()?)?;
                if kind == TENSOR { Type::Tensor { elem, dims, attrs } } else { Type::Memref { elem, dims, attrs } }
            }
            UNRANKED => {
                let memref = r.u8()? == 1;
                Type::Unranked { memref, elem: self.ty(r.var()?)? }
            }
            COMPLEX => Type::Complex(self.ty(r.var()?)?),
            ARRAY => {
                let elem = self.ty(r.var()?)?;
                Type::Array { elem, len: self.dim(r)? }
            }
            AGGREGATE => {
                let kind = if r.u8()? == 0 { AggKind::Struct } else { AggKind::Union };
                let repr = match r.u8()? {
                    0 => Repr::C,
                    1 => Repr::Reorder,
                    _ => Repr::Packed,
                };
                let n = r.count()?;
                let mut fields = SmallVec::new();
                for _ in 0..n {
                    let name = self.module.intern_string(self.s(r.var()?)?);
                    fields.push(Field { name, ty: self.ty(r.var()?)? });
                }
                Type::Aggregate { kind, fields, repr }
            }
            FUNC => {
                let mut sig = TypeSig { inputs: SmallVec::new(), outputs: SmallVec::new() };
                for _ in 0..r.count()? {
                    sig.inputs.push(self.ty(r.var()?)?);
                }
                for _ in 0..r.count()? {
                    sig.outputs.push(self.ty(r.var()?)?);
                }
                Type::Func(sig)
            }
            DIALECT => {
                let kind = self.module.intern_string(self.s(r.var()?)?);
                let dialect = self.dialect(self.s(r.var()?)?);
                Type::Dialect { kind, dialect, payload: crate::parser::ir::dialect::ids::DialectPayload::INVALID }
            }
            GENERIC => Type::Generic(self.var(r)?),
            APPLY => {
                let def = self.op_ref(r.var()?)?;
                let n = r.count()?;
                let mut args = SmallVec::new();
                for _ in 0..n {
                    args.push(match r.u8()? {
                        0 => GenericArg::Type(self.ty(r.var()?)?),
                        1 => GenericArg::Const(self.attr(r.var()?)?),
                        2 => GenericArg::Param(self.var(r)?),
                        _ => return Err(DilmError::Corrupt("a type argument of a kind that is not known".into())),
                    });
                }
                Type::Apply { def, args }
            }
            PENDING => Type::Pending,
            POISON => Type::Poison,
            _ => return Err(DilmError::Corrupt("a type of a kind that is not known".into())),
        })
    }

    /// A reference to an attribute: `0` for none, else one more than its number.
    fn attr(&mut self, reference: u64) -> Result<AttrId, DilmError> {
        if reference == 0 {
            return Ok(AttrId::INVALID);
        }
        let n = (reference - 1) as usize;
        match self.attrs.get(n).copied().ok_or_else(|| DilmError::Corrupt("an attribute that is not in the table".into()))? {
            Some(id) => Ok(id),
            None => {
                let mut r = Reader::new(self.attr_raw[n]);
                let value = self.read_attr(&mut r)?;
                let id = self.ctx.intern_attr(value);
                self.attrs[n] = Some(id);
                Ok(id)
            }
        }
    }

    fn integer(&self, r: &mut Reader) -> Result<Integer, DilmError> {
        Integer::from_str_radix(r.str()?, 16).map_err(|_| DilmError::Corrupt("an integer that does not parse".into()))
    }

    fn read_attr(&mut self, r: &mut Reader) -> Result<AttrValue, DilmError> {
        use encode::*;
        let none = TokenSpanIndex::INVALID;
        Ok(match r.u8()? {
            A_INT => {
                let n = self.integer(r)?;
                AttrValue::Int(self.module.buf.value_store.intern_int(n), none)
            }
            A_REAL => {
                let (mantissa, exponent) = (self.integer(r)?, self.integer(r)?);
                let real = Real::new(mantissa, exponent, r.u8()? == 1);
                AttrValue::Real(self.module.buf.value_store.intern_real(real), none)
            }
            A_BOOL => AttrValue::Bool(r.u8()? == 1, none),
            A_UNIT => AttrValue::Unit(none),
            A_TYPED => {
                let value = self.attr(r.var()?)?;
                AttrValue::Typed { value, ty: self.ty(r.var()?)?, span: none }
            }
            A_STR => AttrValue::Str(self.module.intern_string(self.s(r.var()?)?), none),
            A_ID => AttrValue::Id(self.ident(r.var()?)?, none),
            A_TYPE => AttrValue::Type(self.ty(r.var()?)?, none),
            A_SYMBOL => {
                let n = r.count()?;
                let mut path = SmallVec::new();
                for _ in 0..n {
                    path.push(self.ident(r.var()?)?);
                }
                AttrValue::SymbolRef(path, none)
            }
            A_LIST => {
                let n = r.count()?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.read_attr(r)?);
                }
                AttrValue::List(items, none)
            }
            A_DICT => {
                let n = r.count()?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    let key = self.module.intern_string(self.s(r.var()?)?);
                    items.push((key, self.attr(r.var()?)?));
                }
                AttrValue::Dict(items, none)
            }
            A_DENSE => {
                let ty = self.ty(r.var()?)?;
                AttrValue::Dense { ty, data: self.read_dense(r)?, span: none }
            }
            A_SPARSE => {
                let ty = self.ty(r.var()?)?;
                let indices = self.attr(r.var()?)?;
                AttrValue::Sparse { ty, indices, values: self.attr(r.var()?)?, span: none }
            }
            A_RESOURCE => {
                let name = self.module.intern_string(self.s(r.var()?)?);
                AttrValue::DenseResource { name, ty: self.ty(r.var()?)?, span: none }
            }
            A_ARRAY => {
                let elem = self.ty(r.var()?)?;
                let n = r.count()?;
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    values.push(self.read_attr(r)?);
                }
                AttrValue::DenseArray { elem, values, span: none }
            }
            A_DISTINCT => {
                let id = r.var()? as u32;
                AttrValue::Distinct { id, value: self.attr(r.var()?)?, span: none }
            }
            A_OPAQUE => {
                let dialect = self.module.intern_string(self.s(r.var()?)?);
                AttrValue::Opaque { dialect, text: self.module.intern_string(self.s(r.var()?)?), span: none }
            }
            A_DIALECT => {
                let text = self.s(r.var()?)?;
                let name = self.module.intern_ident(text);
                AttrValue::Dialect {
                    name,
                    id: self.dialect(text),
                    body: self.attr(r.var()?)?,
                    payload: crate::parser::ir::dialect::ids::DialectPayload::INVALID,
                }
            }
            _ => return Err(DilmError::Corrupt("an attribute of a kind that is not known".into())),
        })
    }

    fn read_dense(&mut self, r: &mut Reader) -> Result<DenseData, DilmError> {
        use encode::*;
        Ok(match r.u8()? {
            D_SPLAT => DenseData::Splat(Box::new(self.read_attr(r)?)),
            D_FLOATS => {
                let n = r.count()?;
                let mut bits = Vec::with_capacity(n);
                for _ in 0..n {
                    bits.push(r.var()?);
                }
                DenseData::Floats(bits)
            }
            D_INTS => {
                let n = r.count()?;
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    values.push(r.u128_le()? as i128);
                }
                DenseData::Ints(values)
            }
            D_STRINGS => {
                let n = r.count()?;
                let mut ids = Vec::with_capacity(n);
                for _ in 0..n {
                    ids.push(self.module.intern_string(self.s(r.var()?)?));
                }
                DenseData::Strings(ids)
            }
            D_PACKED => {
                let kind = if r.u8()? == 0 { ElemKind::Int } else { ElemKind::Float };
                let bits = r.var()? as u32;
                let count = r.var()?;
                DenseData::Packed { kind, bits, count, blob: self.ctx.intern_blob(r.raw()?.to_vec()) }
            }
            _ => return Err(DilmError::Corrupt("dense data of a kind that is not known".into())),
        })
    }
}

impl Module {
    /// Reads the item `bytes` (see `encode`) into this module as the last op of `into`, every op of it located at `loc`. Returns the root op. Nothing is
    /// left in the module when it fails.
    pub(super) fn load_item(&mut self, ctx: &Context, bytes: &[u8], into: BlockId, cx: &LoadCx) -> Result<OpId, DilmError> {
        let mut r = Reader::new(bytes);
        let (n_ops, n_regions, n_blocks, n_values) = (r.count()?, r.count()?, r.count()?, r.count()?);
        if n_ops == 0 {
            return Err(DilmError::Corrupt("an item with no op".into()));
        }
        let placeholder = self.intern_string("dilm.placeholder");
        let ops: Vec<OpId> = (0..n_ops).map(|_| self.ops.insert(Op::new(placeholder))).collect();
        let regions: Vec<RegionId> = (0..n_regions)
            .map(|_| {
                self.regions.insert(Region {
                    blocks: SmallVec::new(),
                    kind: RegionKind::SsaCfg,
                    parent: OpId::INVALID,
                    params: vec![],
                    ret_span: TokenSpanIndex::INVALID,
                })
            })
            .collect();
        let label = self.intern_ident("bb");
        let blocks: Vec<BlockId> = (0..n_blocks)
            .map(|_| {
                self.blocks.insert(Block {
                    label,
                    label_span: TokenSpanIndex::INVALID,
                    args: SmallVec::new(),
                    head: OpId::INVALID,
                    tail: OpId::INVALID,
                    preds: vec![],
                    attrs: AttrId::INVALID,
                    parent: RegionId::INVALID,
                })
            })
            .collect();
        let values: Vec<ValueId> = (0..n_values)
            .map(|_| {
                self.values.insert(Value {
                    ty: TypeId::INVALID,
                    ty_span: TokenSpanIndex::INVALID,
                    def: ValueDef::Undefined,
                    name: IdentifierId::INVALID,
                    name_span: TokenSpanIndex::INVALID,
                    loc: LocId::INVALID,
                })
            })
            .collect();

        match self.decode_item(ctx, &mut r, &ops, &regions, &blocks, &values, into, cx) {
            Ok(()) => Ok(ops[0]),
            Err(error) => {
                for id in ops {
                    self.ops.remove(id);
                }
                for id in regions {
                    self.regions.remove(id);
                }
                for id in blocks {
                    self.blocks.remove(id);
                }
                for id in values {
                    self.values.remove(id);
                }
                Err(error)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_item(
        &mut self,
        ctx: &Context,
        r: &mut Reader,
        ops: &[OpId],
        regions: &[RegionId],
        blocks: &[BlockId],
        values: &[ValueId],
        into: BlockId,
        cx: &LoadCx,
    ) -> Result<(), DilmError> {
        let (loc, op_locs, scope) = (cx.loc, cx.op_locs, cx.scope);
        let (new_ops, new_regions, new_blocks, new_values) = {
            let module: &Module = self;
            let mut strings = Vec::new();
            for _ in 0..r.count()? {
                strings.push(r.str()?);
            }
            let mut type_raw = Vec::new();
            for _ in 0..r.count()? {
                type_raw.push(r.raw()?);
            }
            let mut attr_raw = Vec::new();
            for _ in 0..r.count()? {
                attr_raw.push(r.raw()?);
            }
            let resolve = |name: &str| {
                let ident = module.intern_ident(name);
                module.symbols.lookup(scope, ident).filter(|&op| module.ops.get(op).is_some())
            };
            let mut t = Tables {
                ctx,
                module,
                strings,
                types: vec![None; type_raw.len()],
                attrs: vec![None; attr_raw.len()],
                type_raw,
                attr_raw,
                ops,
                resolve: &resolve,
            };
            let get = |list: &[ValueId], n: u64| -> Result<ValueId, DilmError> {
                list.get(n as usize).copied().ok_or_else(|| DilmError::Corrupt("a value that is not in the item".into()))
            };
            let block_at = |n: u64| -> Result<BlockId, DilmError> {
                blocks.get(n as usize).copied().ok_or_else(|| DilmError::Corrupt("a block that is not in the item".into()))
            };

            let mut new_values = Vec::with_capacity(values.len());
            for _ in values {
                let ty = t.ty(r.var()?)?;
                let name = match t.opt_s(r.var()?)? {
                    Some(text) => module.intern_ident(text),
                    None => IdentifierId::INVALID,
                };
                let def = match r.u8()? {
                    0 => {
                        let block = block_at(r.var()?)?;
                        ValueDef::BlockArg { block, index: r.var()? as u32 }
                    }
                    1 => ValueDef::OpResult { op: t.op(r.var()?)? },
                    2 => ValueDef::FuncParam { index: r.var()? as u32 },
                    _ => ValueDef::Undefined,
                };
                new_values.push(Value { ty, ty_span: TokenSpanIndex::INVALID, def, name, name_span: TokenSpanIndex::INVALID, loc: LocId::INVALID });
            }

            let mut new_ops = Vec::with_capacity(ops.len());
            for at in 0..ops.len() {
                let name_text = t.s(r.var()?)?;
                let flags = r.var()? as u32;
                let sym = t.opt_s(r.var()?)?;
                let attrs = t.attr(r.var()?)?;
                let mut operands: Vec<Use> = Vec::new();
                for _ in 0..r.count()? {
                    operands.push(Use { value: get(values, r.var()?)?, span: TokenSpanIndex::INVALID });
                }
                let mut results = Vec::new();
                for _ in 0..r.count()? {
                    results.push((get(values, r.var()?)?, TokenSpanIndex::INVALID));
                }
                let mut successors = Vec::new();
                for _ in 0..r.count()? {
                    let block = block_at(r.var()?)?;
                    let mut args = Vec::new();
                    for _ in 0..r.count()? {
                        args.push(Use { value: get(values, r.var()?)?, span: TokenSpanIndex::INVALID });
                    }
                    successors.push(Successor { block, args, span: TokenSpanIndex::INVALID });
                }
                let mut held = Vec::new();
                for _ in 0..r.count()? {
                    let n = r.index()?;
                    held.push(*regions.get(n).ok_or_else(|| DilmError::Corrupt("a region that is not in the item".into()))?);
                }
                // an op of a dialect that is older in the file than here is made what the dialect has now
                let upgraded = if cx.upgrades.is_empty() { None } else { cx.upgrades.upgrade(ctx, module, name_text, attrs, &mut operands) };
                let (name_text, attrs) = match &upgraded {
                    Some((name, attrs)) => (name.as_str(), *attrs),
                    None => (name_text, attrs),
                };
                let mut op = Op::new(module.intern_string(name_text));
                op.dialect = {
                    let local = module.loc_reg.lookup(name_text, ParseContext::OpBody);
                    if local.is_valid() { local } else { ctx.registry.read().lookup(name_text, ParseContext::OpBody) }
                };
                op.flags = OpFlags::from_bits_truncate(flags);
                if let Some(sym) = sym {
                    op.sym_name = module.intern_ident(sym);
                }
                op.attrs = attrs;
                op.operands = operands.into();
                op.results = results.into();
                op.successors = successors.into();
                op.regions = held.into();
                op.loc = match op_locs.binary_search_by_key(&(at as u32), |&(n, _)| n) {
                    Ok(found) => op_locs[found].1,
                    Err(_) => loc,
                };
                new_ops.push(op);
            }

            let mut new_regions = Vec::with_capacity(regions.len());
            for _ in regions {
                let kind = match r.u8()? {
                    0 => RegionKind::SsaCfg,
                    1 => RegionKind::Graph,
                    2 => RegionKind::Callable,
                    _ => return Err(DilmError::Corrupt("a region of a kind that is not known".into())),
                };
                let mut region = Region { blocks: SmallVec::new(), kind, parent: OpId::INVALID, params: vec![], ret_span: TokenSpanIndex::INVALID };
                for _ in 0..r.count()? {
                    region.blocks.push(block_at(r.var()?)?);
                }
                for _ in 0..r.count()? {
                    let value = get(values, r.var()?)?;
                    let ty = t.ty(r.var()?)?;
                    region.params.push(Param { value, value_span: TokenSpanIndex::INVALID, ty, ty_span: TokenSpanIndex::INVALID, attrs: t.attr(r.var()?)? });
                }
                new_regions.push(region);
            }

            let mut new_blocks = Vec::with_capacity(blocks.len());
            let mut block_ops: Vec<Vec<OpId>> = Vec::with_capacity(blocks.len());
            for _ in blocks {
                let label = match t.opt_s(r.var()?)? {
                    Some(text) => module.intern_ident(text),
                    None => module.intern_ident("bb"),
                };
                let mut block = Block {
                    label,
                    label_span: TokenSpanIndex::INVALID,
                    args: SmallVec::new(),
                    head: OpId::INVALID,
                    tail: OpId::INVALID,
                    preds: vec![],
                    attrs: AttrId::INVALID,
                    parent: RegionId::INVALID,
                };
                for _ in 0..r.count()? {
                    block.args.push(get(values, r.var()?)?);
                }
                let mut inside = Vec::new();
                for _ in 0..r.count()? {
                    inside.push(t.op(r.var()?)?);
                }
                block.attrs = t.attr(r.var()?)?;
                new_blocks.push(block);
                block_ops.push(inside);
            }
            if !r.at_end() {
                return Err(DilmError::Corrupt("bytes after the item".into()));
            }
            (new_ops, new_regions, new_blocks.into_iter().zip(block_ops).collect::<Vec<_>>(), new_values)
        };

        for (&id, value) in values.iter().zip(new_values) {
            self.values[id] = value;
        }
        for (&id, mut op) in ops.iter().zip(new_ops) {
            op.parent = BlockId::INVALID;
            self.ops[id] = op;
        }
        for (&id, region) in regions.iter().zip(new_regions) {
            self.regions[id] = region;
        }
        let mut contents = Vec::new();
        for (&id, (block, inside)) in blocks.iter().zip(new_blocks) {
            self.blocks[id] = block;
            contents.push((id, inside));
        }
        // who holds whom
        for &op in ops {
            let held: Vec<RegionId> = self.ops[op].regions.iter().copied().collect();
            for region in held {
                self.regions[region].parent = op;
            }
        }
        for &region in regions {
            let held: Vec<BlockId> = self.regions[region].blocks.iter().copied().collect();
            for block in held {
                self.blocks[block].parent = region;
            }
        }
        for (block, inside) in contents {
            for op in inside {
                self.append_op(block, op);
            }
        }
        self.append_op(into, ops[0]);
        // the blocks that can reach each block
        for &op in ops {
            let from = self.ops[op].parent;
            let targets: Vec<BlockId> = self.ops[op].successors.iter().map(|s| s.block).collect();
            for to in targets {
                if from.is_valid() && !self.blocks[to].preds.contains(&from) {
                    self.blocks[to].preds.push(from);
                }
            }
        }
        // every value of the item says where it was made: where its op is, else where the item is
        for &value in values {
            let at = match self.values[value].def {
                ValueDef::OpResult { op } => self.ops[op].loc,
                _ => loc,
            };
            self.values[value].loc = at;
        }
        Ok(())
    }
}
