//! Writing one top-level item (a symbol op and everything under it) as bytes, and the hash of its content.
//!
//! The encoding names nothing by id of the module it came from: strings, types and attributes go in tables local to the item, and ops, regions, blocks and
//! values are numbered in the order a walk meets them (the root is op 0). So the same item written from two modules, or from the same one twice, is the same
//! bytes. The *content hash* is the hash of the encoding made without what is only for people: the names of values, the labels of blocks, the name of the
//! root symbol, and the order of the keys of an attribute dictionary. Two functions that differ in those alone have one hash.
//!
//! What cannot be written is refused, not guessed: data a dialect keeps for an op (`Op::payload`), a value or type that names something outside the item,
//! assembly regions.

use ahash::AHashMap;
use dark_lang_common::index::Index;
use siphasher::sip128::{Hasher128, SipHasher13};
use std::hash::Hasher;

use super::{DilmError, bytes::Writer};
use crate::parser::ir::{
    attr::{AttrValue, DenseData, ElemKind},
    context::Context,
    dialect::op_id::CoroOp,
    func::SuspendKind,
    ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
    module::Module,
    op::RegionKind,
    types::{Dim, GenericArg, GenericVar, Type, VecDim},
    value::ValueDef,
};

/// What the item came to.
pub(super) struct ItemData {
    pub body: Vec<u8>,
    pub hash: u128,
    /// The symbol references in the item, as the names they are written with.
    pub refs: Vec<Vec<String>>,
    /// The declaration of a function that has a body, encoded the same way.
    pub interface: Option<Interface>,
    /// The function is marked `inline`: a program that calls it needs the body.
    pub inline: bool,
    /// The function is marked `noexit` or `pure` (`pure` implies `noexit`): promises not to terminate the host process.
    pub noexit: bool,
    /// Cached coroutine/suspension summary (`SuspendKind`), stored in `.dilm` index flags bits 5..6.
    pub suspend: SuspendKind,
    /// The other top-level items that types of the item name (the `type.def` of a type it applies): they must be loaded before it.
    pub needs: Vec<String>,
}

/// What a program that does not need the body of a function reads: the function without its body.
pub(super) struct Interface {
    pub bytes: Vec<u8>,
    pub refs: Vec<Vec<String>>,
    pub needs: Vec<String>,
}

pub(super) fn encode(ctx: &Context, module: &Module, root: OpId) -> Result<ItemData, DilmError> {
    let shape = Shape::of(module, root);
    let (body, needs) = Encoder::new(ctx, module, &shape, true).run_all()?;
    let canonical = Encoder::new(ctx, module, &shape, false).run()?;
    let mut refs = Vec::new();
    for &op in &shape.ops {
        collect_refs(ctx, module, module.op(op).attrs, &mut refs);
    }
    let data = module.op(root);
    let is_function = module.get_string(data.name) == "func.func" && !data.regions.is_empty();
    // (a generic function has one too: its declaration is what a program that has it as MLIR reads, see `Bodies::None`)
    let interface = if is_function {
        let decl = Shape::declaration(module, root);
        let (bytes, needs) = Encoder::new(ctx, module, &decl, true).run_all()?;
        let mut refs = Vec::new();
        collect_refs(ctx, module, data.attrs, &mut refs);
        Some(Interface { bytes, refs, needs })
    } else {
        None
    };
    let inline = has_attr(ctx, module, data.attrs, "inline");
    let noexit = has_attr(ctx, module, data.attrs, "noexit") || has_attr(ctx, module, data.attrs, "pure");
    let suspend = if has_attr(ctx, module, data.attrs, "generator")
        || shape.ops.iter().any(|&op| module.op(op).op_id == CoroOp::YIELD)
    {
        SuspendKind::Generator
    } else if has_attr(ctx, module, data.attrs, "suspends")
        || shape.ops.iter().any(|&op| module.op(op).op_id == CoroOp::SUSPEND)
    {
        SuspendKind::MaySuspend
    } else if has_attr(ctx, module, data.attrs, "suspends_poly") {
        SuspendKind::Poly
    } else {
        SuspendKind::None
    };
    Ok(ItemData { body, hash: hash128(&canonical), refs, interface, inline, noexit, suspend, needs })
}

/// Whether the attribute dictionary has the key `key`.
pub(super) fn has_attr(ctx: &Context, module: &Module, attrs: AttrId, key: &str) -> bool {
    matches!(ctx.get_attr(attrs).as_deref(), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| module.get_string(*k) == key))
}

/// The bytes the content hash is made of (for tests that look for why two items hash differently).
pub fn canonical_bytes(ctx: &Context, module: &Module, root: OpId) -> Result<Vec<u8>, DilmError> {
    let shape = Shape::of(module, root);
    Encoder::new(ctx, module, &shape, false).run()
}

pub(super) fn hash128(bytes: &[u8]) -> u128 {
    let mut hasher = SipHasher13::new_with_keys(0x646c_6d00_0000_0001, 0x6469_6c5f_6861_7368);
    hasher.write(bytes);
    hasher.finish128().as_u128()
}

/// The paths of the symbol references in an attribute.
pub(super) fn collect_refs(ctx: &Context, module: &Module, attr: AttrId, out: &mut Vec<Vec<String>>) {
    let Some(value) = ctx.get_attr(attr) else { return };
    refs_in(ctx, module, &value, out);
}

fn refs_in(ctx: &Context, module: &Module, value: &AttrValue, out: &mut Vec<Vec<String>>) {
    match value {
        AttrValue::SymbolRef(path, _) => out.push(path.iter().map(|&id| module.get_ident(id).to_owned()).collect()),
        AttrValue::Typed { value, .. } | AttrValue::Distinct { value, .. } => collect_refs(ctx, module, *value, out),
        AttrValue::List(items, _) | AttrValue::DenseArray { values: items, .. } => {
            for item in items {
                refs_in(ctx, module, item, out);
            }
        }
        AttrValue::Dict(items, _) => {
            for (_, v) in items {
                collect_refs(ctx, module, *v, out);
            }
        }
        AttrValue::Dialect { body, .. } => collect_refs(ctx, module, *body, out),
        _ => {}
    }
}

/// The ops, regions, blocks and values of an item in the order of the walk, with their numbers.
pub(super) struct Shape {
    pub ops: Vec<OpId>,
    regions: Vec<RegionId>,
    blocks: Vec<BlockId>,
    values: Vec<ValueId>,
    op_no: AHashMap<OpId, u32>,
    region_no: AHashMap<RegionId, u32>,
    block_no: AHashMap<BlockId, u32>,
    value_no: AHashMap<ValueId, u32>,
    /// Only the root, with none of its regions: what a declaration is.
    declaration: bool,
}

impl Shape {
    pub(super) fn of(module: &Module, root: OpId) -> Shape {
        Shape::build(module, root, false)
    }

    /// The root alone, as a declaration: no region, so nothing of its body.
    pub(super) fn declaration(module: &Module, root: OpId) -> Shape {
        Shape::build(module, root, true)
    }

    fn build(module: &Module, root: OpId, declaration: bool) -> Shape {
        let mut shape = Shape {
            declaration,
            ops: vec![],
            regions: vec![],
            blocks: vec![],
            values: vec![],
            op_no: AHashMap::new(),
            region_no: AHashMap::new(),
            block_no: AHashMap::new(),
            value_no: AHashMap::new(),
        };
        shape.walk(module, root);
        shape
    }

    fn value(&mut self, id: ValueId) {
        if !self.value_no.contains_key(&id) {
            self.value_no.insert(id, self.values.len() as u32);
            self.values.push(id);
        }
    }

    fn walk(&mut self, module: &Module, op: OpId) {
        self.op_no.insert(op, self.ops.len() as u32);
        self.ops.push(op);
        let data = module.op(op);
        for &(result, _) in &data.results {
            self.value(result);
        }
        if self.declaration {
            return;
        }
        for &region in &data.regions {
            self.region_no.insert(region, self.regions.len() as u32);
            self.regions.push(region);
            for param in &module.region(region).params {
                self.value(param.value);
            }
            for &block in &module.region(region).blocks {
                self.block_no.insert(block, self.blocks.len() as u32);
                self.blocks.push(block);
                for &arg in &module.block(block).args {
                    self.value(arg);
                }
            }
            for &block in &module.region(region).blocks {
                for inner in module.block_ops(block).collect::<Vec<_>>() {
                    self.walk(module, inner);
                }
            }
        }
    }
}

/// The tags of the types, attributes and dense data in the file.
mod tag {
    pub const INTEGER: u8 = 0;
    pub const SIGNED: u8 = 1;
    pub const UNSIGNED: u8 = 2;
    pub const MXI8: u8 = 3;
    pub const TOKEN: u8 = 4;
    pub const OPAQUE: u8 = 5;
    pub const FLOAT: u8 = 6;
    pub const INDEX: u8 = 7;
    pub const PTR: u8 = 8;
    pub const VECTOR: u8 = 9;
    pub const TENSOR: u8 = 10;
    pub const MEMREF: u8 = 11;
    pub const UNRANKED: u8 = 12;
    pub const COMPLEX: u8 = 13;
    pub const ARRAY: u8 = 14;
    pub const STRUCT: u8 = 15;
    pub const FUNC: u8 = 16;
    pub const DIALECT: u8 = 17;
    pub const GENERIC: u8 = 18;
    pub const APPLY: u8 = 19;
    pub const PENDING: u8 = 20;
    pub const POISON: u8 = 21;

    pub const A_INT: u8 = 0;
    pub const A_REAL: u8 = 1;
    pub const A_BOOL: u8 = 2;
    pub const A_UNIT: u8 = 3;
    pub const A_TYPED: u8 = 4;
    pub const A_STR: u8 = 5;
    pub const A_ID: u8 = 6;
    pub const A_TYPE: u8 = 7;
    pub const A_SYMBOL: u8 = 8;
    pub const A_LIST: u8 = 9;
    pub const A_DICT: u8 = 10;
    pub const A_DENSE: u8 = 11;
    pub const A_SPARSE: u8 = 12;
    pub const A_RESOURCE: u8 = 13;
    pub const A_ARRAY: u8 = 14;
    pub const A_DISTINCT: u8 = 15;
    pub const A_OPAQUE: u8 = 16;
    pub const A_DIALECT: u8 = 17;

    pub const D_SPLAT: u8 = 0;
    pub const D_FLOATS: u8 = 1;
    pub const D_INTS: u8 = 2;
    pub const D_STRINGS: u8 = 3;
    pub const D_PACKED: u8 = 4;
}

pub(super) use tag::*;

pub(super) const FLOATS: &[crate::parser::ir::types::FloatKind] = {
    use crate::parser::ir::types::FloatKind::*;
    &[
        F16, BF16, F32, F64, F80, F128, PpcF128, TF32, F8E3M4, F8E4M3, F8E4M3FN, F8E4M3FNUZ, F8E4M3B11FNUZ, F8E5M2, F8E5M2FNUZ, F8E8M0FNU,
        F8E5M3FNU, F6E2M3FN, F6E3M2FN, F4E2M1FN,
    ]
};

struct Encoder<'a> {
    ctx: &'a Context,
    module: &'a Module,
    shape: &'a Shape,
    /// Whether what is only for people (names, labels, the order of keys) is written.
    names: bool,
    strings: Vec<String>,
    string_no: AHashMap<String, u32>,
    types: Vec<Writer>,
    type_no: AHashMap<TypeId, u32>,
    attrs: Vec<Writer>,
    attr_no: AHashMap<AttrId, u32>,
    /// Attributes that differ only in the spans they were written with are one entry.
    attr_content: AHashMap<Vec<u8>, u32>,
    /// The top-level items outside this one that its types name.
    needs: Vec<String>,
}

impl<'a> Encoder<'a> {
    fn new(ctx: &'a Context, module: &'a Module, shape: &'a Shape, names: bool) -> Self {
        Encoder {
            ctx,
            module,
            shape,
            names,
            strings: vec![],
            string_no: AHashMap::new(),
            types: vec![],
            type_no: AHashMap::new(),
            attrs: vec![],
            attr_no: AHashMap::new(),
            attr_content: AHashMap::new(),
            needs: vec![],
        }
    }

    fn s(&mut self, text: &str) -> u64 {
        if let Some(&n) = self.string_no.get(text) {
            return u64::from(n);
        }
        let n = self.strings.len() as u32;
        self.strings.push(text.to_owned());
        self.string_no.insert(text.to_owned(), n);
        u64::from(n)
    }

    /// `0` for none, else one more than the number of the string.
    fn opt_s(&mut self, text: Option<&str>) -> u64 {
        match text {
            Some(text) => self.s(text) + 1,
            None => 0,
        }
    }

    fn ident(&mut self, id: dark_lang_common::value_store::IdentifierId) -> u64 {
        let text = self.module.get_ident(id);
        self.s(text)
    }

    fn string(&mut self, id: dark_lang_common::value_store::StringLiteralId) -> u64 {
        let text = self.module.get_string(id);
        self.s(text)
    }

    fn op_no(&self, op: OpId, what: &str) -> Result<u64, DilmError> {
        self.shape
            .op_no
            .get(&op)
            .map(|&n| u64::from(n))
            .ok_or_else(|| DilmError::Unsupported(format!("{what} names an op outside the item")))
    }

    /// A reference to an op from a type: `number << 1` for one of the item, else `(string << 1) | 1` for the top-level symbol of that name, which the
    /// loader looks up where the item goes (so the item that defines it is loaded first).
    fn op_ref(&mut self, op: OpId, what: &str) -> Result<u64, DilmError> {
        if let Some(&n) = self.shape.op_no.get(&op) {
            return Ok(u64::from(n) << 1);
        }
        let module = self.module;
        let data = module.op(op);
        // a sibling of the root: a symbol of the table the item is in
        if !data.sym_name.is_valid() || data.parent != module.op(self.shape.ops[0]).parent {
            return Err(DilmError::Unsupported(format!("{what} names an op that is neither in the item nor a symbol beside it")));
        }
        let name = module.get_ident(data.sym_name).to_owned();
        if !self.needs.contains(&name) {
            self.needs.push(name.clone());
        }
        Ok((self.s(&name) << 1) | 1)
    }

    fn var(&mut self, w: &mut Writer, var: GenericVar) -> Result<(), DilmError> {
        // a position among the parameters of the generic symbol around the use, and its bound
        w.var(u64::from(var.index));
        match var.bound {
            crate::parser::ir::types::Bound::Trait(name) => {
                w.u8(0);
                w.var(self.string(name));
            }
            crate::parser::ir::types::Bound::Value(ty) => {
                w.u8(1);
                let ty = self.ty(ty)?;
                w.var(ty);
            }
        }
        Ok(())
    }

    fn dim(&mut self, w: &mut Writer, dim: Dim) -> Result<(), DilmError> {
        match dim {
            Dim::Fixed(n) => {
                w.u8(0);
                w.var(n);
            }
            Dim::Dynamic => w.u8(1),
            Dim::Param(var) => {
                w.u8(2);
                self.var(w, var)?;
            }
        }
        Ok(())
    }

    /// A reference to a type: `0` for none, else `(number << 1 | const) + 1`.
    fn ty(&mut self, id: TypeId) -> Result<u64, DilmError> {
        if !id.is_valid() {
            return Ok(0);
        }
        let (base, constant) = (id.base(), id.is_const());
        let n = match self.type_no.get(&base) {
            Some(&n) => n,
            None => {
                let ty = self.ctx.get_type(base).ok_or_else(|| DilmError::Corrupt("a type that is not in the context".into()))?;
                let mut w = Writer::default();
                self.write_type(&mut w, &ty)?;
                let n = self.types.len() as u32;
                self.types.push(w);
                self.type_no.insert(base, n);
                n
            }
        };
        Ok(((u64::from(n) << 1) | u64::from(constant)) + 1)
    }

    fn write_type(&mut self, w: &mut Writer, ty: &Type) -> Result<(), DilmError> {
        match ty {
            Type::Integer(n) => {
                w.u8(INTEGER);
                w.var(u64::from(*n));
            }
            Type::Signed(n) => {
                w.u8(SIGNED);
                w.var(u64::from(*n));
            }
            Type::Unsigned(n) => {
                w.u8(UNSIGNED);
                w.var(u64::from(*n));
            }
            Type::Mxi8 => w.u8(MXI8),
            Type::Token => w.u8(TOKEN),
            Type::Opaque { dialect, text } => {
                w.u8(OPAQUE);
                w.var(self.string(*dialect));
                w.var(self.string(*text));
            }
            Type::Float(kind) => {
                w.u8(FLOAT);
                let code = FLOATS.iter().position(|k| k == kind).ok_or_else(|| DilmError::Unsupported(format!("the float type {kind:?}")))?;
                w.u8(code as u8);
            }
            Type::Index => w.u8(INDEX),
            Type::Ptr => w.u8(PTR),
            Type::Vector { elem, dims } => {
                w.u8(VECTOR);
                w.var(self.ty(*elem)?);
                w.len(dims.len());
                for dim in dims {
                    match dim {
                        VecDim::Fixed(n) => {
                            w.u8(0);
                            w.var(u64::from(*n));
                        }
                        VecDim::Scalable(n) => {
                            w.u8(1);
                            w.var(u64::from(*n));
                        }
                        VecDim::Param(var) => {
                            w.u8(2);
                            self.var(w, *var)?;
                        }
                    }
                }
            }
            Type::Tensor { elem, dims, attrs } | Type::Memref { elem, dims, attrs } => {
                w.u8(if matches!(ty, Type::Tensor { .. }) { TENSOR } else { MEMREF });
                w.var(self.ty(*elem)?);
                w.len(dims.len());
                for dim in dims {
                    self.dim(w, *dim)?;
                }
                w.var(self.attr(*attrs)?);
            }
            Type::Unranked { memref, elem } => {
                w.u8(UNRANKED);
                w.u8(u8::from(*memref));
                w.var(self.ty(*elem)?);
            }
            Type::Complex(elem) => {
                w.u8(COMPLEX);
                w.var(self.ty(*elem)?);
            }
            Type::Array { elem, len } => {
                w.u8(ARRAY);
                w.var(self.ty(*elem)?);
                self.dim(w, *len)?;
            }
            Type::Struct { fields, layout } => {
                w.u8(STRUCT);
                w.u8(layout.bits());
                w.len(fields.len());
                for field in fields {
                    w.var(self.string(field.name));
                    w.var(self.ty(field.ty)?);
                }
            }
            Type::Func(sig) => {
                w.u8(FUNC);
                w.len(sig.inputs.len());
                for &t in &sig.inputs {
                    w.var(self.ty(t)?);
                }
                w.len(sig.outputs.len());
                for &t in &sig.outputs {
                    w.var(self.ty(t)?);
                }
            }
            Type::Dialect { kind, dialect, payload } => {
                if payload.is_valid() {
                    return Err(DilmError::Unsupported("a type that holds data of its dialect".into()));
                }
                let name = self
                    .module
                    .resolve_dialect(self.ctx, *dialect)
                    .map(|d| d.name().to_owned())
                    .ok_or_else(|| DilmError::Unsupported("a type of a dialect that is not registered".into()))?;
                w.u8(DIALECT);
                w.var(self.string(*kind));
                w.var(self.s(&name));
            }
            Type::Generic(var) => {
                w.u8(GENERIC);
                self.var(w, *var)?;
            }
            Type::Apply { def, args } => {
                w.u8(APPLY);
                w.var(self.op_ref(*def, "a type application")?);
                w.len(args.len());
                for arg in args {
                    match arg {
                        GenericArg::Type(t) => {
                            w.u8(0);
                            w.var(self.ty(*t)?);
                        }
                        GenericArg::Const(a) => {
                            w.u8(1);
                            w.var(self.attr(*a)?);
                        }
                        GenericArg::Param(var) => {
                            w.u8(2);
                            self.var(w, *var)?;
                        }
                    }
                }
            }
            Type::Pending => w.u8(PENDING),
            Type::Poison => w.u8(POISON),
        }
        Ok(())
    }

    /// A reference to an attribute: `0` for none, else one more than its number.
    fn attr(&mut self, id: AttrId) -> Result<u64, DilmError> {
        if !id.is_valid() {
            return Ok(0);
        }
        if let Some(&n) = self.attr_no.get(&id) {
            return Ok(u64::from(n) + 1);
        }
        let Some(value) = self.ctx.get_attr(id) else { return Ok(0) };
        let mut w = Writer::default();
        self.write_attr(&mut w, &value)?;
        let n = match self.attr_content.get(&w.bytes) {
            Some(&n) => n,
            None => {
                let n = self.attrs.len() as u32;
                self.attr_content.insert(w.bytes.clone(), n);
                self.attrs.push(w);
                n
            }
        };
        self.attr_no.insert(id, n);
        Ok(u64::from(n) + 1)
    }

    fn integer(&self, w: &mut Writer, id: dark_lang_common::value_store::IntId) {
        w.str(&self.module.buf.value_store.get_int(&id).to_string_radix(16));
    }

    fn write_attr(&mut self, w: &mut Writer, value: &AttrValue) -> Result<(), DilmError> {
        match value {
            AttrValue::Int(id, _) => {
                w.u8(A_INT);
                self.integer(w, *id);
            }
            AttrValue::Real(id, _) => {
                w.u8(A_REAL);
                let real = self.module.buf.value_store.get_real(id).clone();
                w.str(&real.mantissa.to_string_radix(16));
                w.str(&real.exponent.to_string_radix(16));
                w.u8(u8::from(real.is_decimal));
            }
            AttrValue::Bool(b, _) => {
                w.u8(A_BOOL);
                w.u8(u8::from(*b));
            }
            AttrValue::Unit(_) => w.u8(A_UNIT),
            AttrValue::Typed { value, ty, .. } => {
                w.u8(A_TYPED);
                w.var(self.attr(*value)?);
                w.var(self.ty(*ty)?);
            }
            AttrValue::Str(id, _) => {
                w.u8(A_STR);
                w.var(self.string(*id));
            }
            AttrValue::Id(id, _) => {
                w.u8(A_ID);
                w.var(self.ident(*id));
            }
            AttrValue::Type(ty, _) => {
                w.u8(A_TYPE);
                w.var(self.ty(*ty)?);
            }
            AttrValue::SymbolRef(path, _) => {
                w.u8(A_SYMBOL);
                w.len(path.len());
                for &segment in path {
                    w.var(self.ident(segment));
                }
            }
            AttrValue::List(items, _) => {
                w.u8(A_LIST);
                w.len(items.len());
                for item in items {
                    self.write_attr(w, item)?;
                }
            }
            AttrValue::Dict(items, _) => {
                w.u8(A_DICT);
                let mut entries: Vec<(&str, AttrId)> = items.iter().map(|(k, v)| (self.module.get_string(*k), *v)).collect();
                if !self.names {
                    entries.sort_by(|a, b| a.0.cmp(b.0));
                }
                w.len(entries.len());
                for (key, value) in entries {
                    w.var(self.s(key));
                    w.var(self.attr(value)?);
                }
            }
            AttrValue::Dense { ty, data, .. } => {
                w.u8(A_DENSE);
                w.var(self.ty(*ty)?);
                self.write_dense(w, data)?;
            }
            AttrValue::Sparse { ty, indices, values, .. } => {
                w.u8(A_SPARSE);
                w.var(self.ty(*ty)?);
                w.var(self.attr(*indices)?);
                w.var(self.attr(*values)?);
            }
            AttrValue::DenseResource { name, ty, .. } => {
                w.u8(A_RESOURCE);
                w.var(self.string(*name));
                w.var(self.ty(*ty)?);
            }
            AttrValue::DenseArray { elem, values, .. } => {
                w.u8(A_ARRAY);
                w.var(self.ty(*elem)?);
                w.len(values.len());
                for v in values {
                    self.write_attr(w, v)?;
                }
            }
            AttrValue::Distinct { id, value, .. } => {
                w.u8(A_DISTINCT);
                w.var(u64::from(*id));
                w.var(self.attr(*value)?);
            }
            AttrValue::Opaque { dialect, text, .. } => {
                w.u8(A_OPAQUE);
                w.var(self.string(*dialect));
                w.var(self.string(*text));
            }
            AttrValue::Dialect { name, body, payload, .. } => {
                if payload.is_valid() {
                    return Err(DilmError::Unsupported("an attribute that holds data of its dialect".into()));
                }
                w.u8(A_DIALECT);
                w.var(self.ident(*name));
                w.var(self.attr(*body)?);
            }
        }
        Ok(())
    }

    fn write_dense(&mut self, w: &mut Writer, data: &DenseData) -> Result<(), DilmError> {
        match data {
            DenseData::Splat(value) => {
                w.u8(D_SPLAT);
                self.write_attr(w, value)?;
            }
            DenseData::Floats(bits) => {
                w.u8(D_FLOATS);
                w.len(bits.len());
                for &b in bits {
                    w.var(b);
                }
            }
            DenseData::Ints(values) => {
                w.u8(D_INTS);
                w.len(values.len());
                for &v in values {
                    w.u128_le(v as u128);
                }
            }
            DenseData::Strings(ids) => {
                w.u8(D_STRINGS);
                w.len(ids.len());
                for &id in ids {
                    w.var(self.string(id));
                }
            }
            DenseData::Packed { kind, bits, count, blob } => {
                w.u8(D_PACKED);
                w.u8(match kind {
                    ElemKind::Int => 0,
                    ElemKind::Float => 1,
                });
                w.var(u64::from(*bits));
                w.var(*count);
                w.raw(self.ctx.get_blob(*blob).ok_or_else(|| DilmError::Corrupt("a blob that is not in the context".into()))?);
            }
        }
        Ok(())
    }

    fn value_no(&self, id: ValueId) -> Result<u64, DilmError> {
        self.shape
            .value_no
            .get(&id)
            .map(|&n| u64::from(n))
            .ok_or_else(|| DilmError::Unsupported("an op uses a value that is defined outside the item".into()))
    }

    fn block_no(&self, id: BlockId) -> Result<u64, DilmError> {
        self.shape
            .block_no
            .get(&id)
            .map(|&n| u64::from(n))
            .ok_or_else(|| DilmError::Unsupported("a branch to a block outside the item".into()))
    }

    fn run(self) -> Result<Vec<u8>, DilmError> {
        self.run_all().map(|(bytes, _)| bytes)
    }

    /// The bytes, and the names of the top-level items outside the item that its types name.
    fn run_all(mut self) -> Result<(Vec<u8>, Vec<String>), DilmError> {
        let (module, shape) = (self.module, self.shape);
        let mut records = Writer::default();
        // values
        for &id in &shape.values {
            let v = module.value(id);
            records.var(self.ty(v.ty)?);
            let name = if self.names && v.name.is_valid() { Some(module.get_ident(v.name)) } else { None };
            records.var(self.opt_s(name));
            match v.def {
                ValueDef::BlockArg { block, index } => {
                    records.u8(0);
                    records.var(self.block_no(block)?);
                    records.var(u64::from(index));
                }
                ValueDef::OpResult { op } => {
                    records.u8(1);
                    records.var(self.op_no(op, "a result")?);
                }
                ValueDef::FuncParam { index } => {
                    records.u8(2);
                    records.var(u64::from(index));
                }
                ValueDef::Undefined => records.u8(3),
            }
        }
        // ops
        for (at, &id) in shape.ops.iter().enumerate() {
            let op = module.op(id);
            if op.payload.is_valid() {
                return Err(DilmError::Unsupported(format!("`{}` holds data of its dialect", module.get_string(op.name))));
            }
            records.var(self.string(op.name));
            records.var(u64::from(op.flags.bits()));
            let root = at == 0;
            let sym = if op.sym_name.is_valid() && (self.names || !root) { Some(module.get_ident(op.sym_name)) } else { None };
            records.var(self.opt_s(sym));
            let attrs = if root && !self.names { self.without_symbol_name(op.attrs) } else { op.attrs };
            let attrs = if root && shape.declaration { self.private(attrs) } else { attrs };
            records.var(self.attr(attrs)?);
            records.len(op.operands.len());
            for u in &op.operands {
                records.var(self.value_no(u.value)?);
            }
            records.len(op.results.len());
            for &(r, _) in &op.results {
                records.var(self.value_no(r)?);
            }
            records.len(op.successors.len());
            for s in &op.successors {
                records.var(self.block_no(s.block)?);
                records.len(s.args.len());
                for u in &s.args {
                    records.var(self.value_no(u.value)?);
                }
            }
            if shape.declaration {
                records.len(0);
            } else {
                records.len(op.regions.len());
                for &r in &op.regions {
                    records.var(u64::from(shape.region_no[&r]));
                }
            }
        }
        // regions
        for &id in &shape.regions {
            let region = module.region(id);
            records.u8(match region.kind {
                RegionKind::SsaCfg => 0,
                RegionKind::Graph => 1,
                RegionKind::Callable => 2,
                RegionKind::Asm => return Err(DilmError::Unsupported("an assembly region".into())),
            });
            records.len(region.blocks.len());
            for &b in &region.blocks {
                records.var(self.block_no(b)?);
            }
            records.len(region.params.len());
            for p in &region.params {
                records.var(self.value_no(p.value)?);
                records.var(self.ty(p.ty)?);
                records.var(self.attr(p.attrs)?);
            }
        }
        // blocks
        for &id in &shape.blocks {
            let block = module.block(id);
            let label = if self.names { Some(module.get_ident(block.label)) } else { None };
            records.var(self.opt_s(label));
            records.len(block.args.len());
            for &a in &block.args {
                records.var(self.value_no(a)?);
            }
            let ops: Vec<OpId> = module.block_ops(id).collect();
            records.len(ops.len());
            for op in ops {
                records.var(self.op_no(op, "a block")?);
            }
            records.var(self.attr(block.attrs)?);
        }

        let mut out = Writer::default();
        out.len(shape.ops.len());
        out.len(shape.regions.len());
        out.len(shape.blocks.len());
        out.len(shape.values.len());
        out.len(self.strings.len());
        for s in &self.strings {
            out.str(s);
        }
        out.len(self.types.len());
        for t in &self.types {
            out.raw(&t.bytes);
        }
        out.len(self.attrs.len());
        for a in &self.attrs {
            out.raw(&a.bytes);
        }
        out.append(&records);
        Ok((out.bytes, self.needs))
    }

    /// The attribute dictionary with `sym_visibility = "private"`: what a declaration is, whatever the definition was.
    fn private(&self, attrs: AttrId) -> AttrId {
        let Some(AttrValue::Dict(items, span)) = self.ctx.get_attr(attrs).map(|a| (*a).clone()) else {
            return attrs;
        };
        let key = self.module.keys.sym_visibility;
        let mut items: Vec<(_, _)> = items.into_iter().filter(|(k, _)| *k != key).collect();
        let private = self.ctx.intern_attr(AttrValue::Str(self.module.intern_string("private"), span));
        items.push((key, private));
        self.ctx.intern_attr(AttrValue::Dict(items, span))
    }

    /// The attribute dictionary of the root without the name of the symbol, which is not part of what the item is.
    fn without_symbol_name(&self, attrs: AttrId) -> AttrId {
        let Some(AttrValue::Dict(items, span)) = self.ctx.get_attr(attrs).map(|a| (*a).clone()) else {
            return attrs;
        };
        let key = self.module.keys.sym_name;
        let items = items.into_iter().filter(|(k, _)| *k != key).collect();
        self.ctx.intern_attr(AttrValue::Dict(items, span))
    }
}
