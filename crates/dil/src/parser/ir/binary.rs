//! Compact binary serializer/deserializer for lowered DIL [`Module`]s (`.dilb`).
//!
//! Encodes all live reachable ops, regions, blocks, values, types, attributes, and value-store
//! tables into a dense varint-encoded byte stream so cached build runners load in milliseconds
//! without re-lexing or re-parsing megabytes of textual DIL.

use std::sync::Arc;

use ahash::AHashMap;
use dark_lang_adt::arena::ArenaKey;
use dark_lang_common::{
    index::Index,
    lexer::source_manager::SourceManager,
    value_store::{IdentifierId, IntId, Real, RealId, StringLiteralId},
};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_features::triple::TargetTriple;
use rug::Integer;
use smallvec::SmallVec;

use crate::{
    lexer::lex::lex,
    parser::ir::{
        attr::{AttrValue, DenseData, ElemKind},
        context::Context,
        dialect::{
            builtin_registry,
            dialect::ParseContext,
            ids::DialectPayload,
            op_id::DialectOpId,
            reg::DialectId,
        },
        flags::OpFlags,
        ids::{AttrId, BlobId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Block, Op, Param, Region, RegionKind, Successor, Use},
        symbols::{SymbolDef, SymbolTables},
        types::{Bound, Dim, Field, FloatKind, GenericVar, StructLayout, Type, TypeSig, VecDim},
        value::{Value, ValueDef},
    },
};

const MAGIC: &[u8; 4] = b"DILB";
const VERSION: u32 = 2;

// -------------------------------------------------------------------------------------------------
// Low-level varint reader / writer
// -------------------------------------------------------------------------------------------------

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(64 * 1024),
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn u32_fixed(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64_fixed(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn i128_fixed(&mut self, v: i128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn var_u32(&mut self, mut v: u32) {
        while v >= 0x80 {
            self.buf.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        self.buf.push(v as u8);
    }

    #[inline]
    fn var_u64(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.buf.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        self.buf.push(v as u8);
    }

    #[inline]
    fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            None => self.var_u32(0),
            Some(x) => self.var_u32(x + 1),
        }
    }

    #[inline]
    fn bytes(&mut self, b: &[u8]) {
        self.var_u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    #[inline]
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn u8(&mut self) -> Result<u8, String> {
        let b = *self.buf.get(self.pos).ok_or("unexpected EOF in DILB")?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn u32_fixed(&mut self) -> Result<u32, String> {
        let slice = self
            .buf
            .get(self.pos..self.pos + 4)
            .ok_or("unexpected EOF reading u32")?;
        self.pos += 4;
        Ok(u32::from_le_bytes(slice.try_into().unwrap()))
    }

    #[inline]
    fn u64_fixed(&mut self) -> Result<u64, String> {
        let slice = self
            .buf
            .get(self.pos..self.pos + 8)
            .ok_or("unexpected EOF reading u64")?;
        self.pos += 8;
        Ok(u64::from_le_bytes(slice.try_into().unwrap()))
    }

    #[inline]
    fn i128_fixed(&mut self) -> Result<i128, String> {
        let slice = self
            .buf
            .get(self.pos..self.pos + 16)
            .ok_or("unexpected EOF reading i128")?;
        self.pos += 16;
        Ok(i128::from_le_bytes(slice.try_into().unwrap()))
    }

    #[inline]
    fn var_u32(&mut self) -> Result<u32, String> {
        let mut res = 0u32;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            res |= u32::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(res);
            }
            shift += 7;
            if shift >= 35 {
                return Err("malformed var_u32 in DILB".into());
            }
        }
    }

    #[inline]
    fn var_u64(&mut self) -> Result<u64, String> {
        let mut res = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.u8()?;
            res |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(res);
            }
            shift += 7;
            if shift >= 70 {
                return Err("malformed var_u64 in DILB".into());
            }
        }
    }

    #[inline]
    fn opt_u32(&mut self) -> Result<Option<u32>, String> {
        let v = self.var_u32()?;
        Ok(if v == 0 { None } else { Some(v - 1) })
    }

    #[inline]
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.var_u32()? as usize;
        let end = self.pos.checked_add(len).ok_or("length overflow in DILB")?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or("unexpected EOF reading bytes")?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn str(&mut self) -> Result<&'a str, String> {
        std::str::from_utf8(self.bytes()?).map_err(|e| format!("invalid UTF-8 in DILB: {e}"))
    }
}

// -------------------------------------------------------------------------------------------------
// Encoder
// -------------------------------------------------------------------------------------------------

struct Encoder<'a> {
    ctx: &'a Context,
    module: &'a Module,
    str_map: AHashMap<StringLiteralId, u32>,
    strings: Vec<StringLiteralId>,
    id_map: AHashMap<IdentifierId, u32>,
    idents: Vec<IdentifierId>,
    int_map: AHashMap<IntId, u32>,
    ints: Vec<IntId>,
    real_map: AHashMap<RealId, u32>,
    reals: Vec<RealId>,
    blob_map: AHashMap<BlobId, u32>,
    blobs: Vec<BlobId>,
    ty_map: AHashMap<TypeId, u32>,
    types: Vec<TypeId>,
    attr_map: AHashMap<AttrId, u32>,
    attrs: Vec<AttrId>,

    op_map: AHashMap<OpId, u32>,
    ops: Vec<OpId>,
    region_map: AHashMap<RegionId, u32>,
    regions: Vec<RegionId>,
    block_map: AHashMap<BlockId, u32>,
    blocks: Vec<BlockId>,
    val_map: AHashMap<ValueId, u32>,
    values: Vec<ValueId>,
}

impl<'a> Encoder<'a> {
    fn new(ctx: &'a Context, module: &'a Module) -> Self {
        Self {
            ctx,
            module,
            str_map: AHashMap::new(),
            strings: Vec::new(),
            id_map: AHashMap::new(),
            idents: Vec::new(),
            int_map: AHashMap::new(),
            ints: Vec::new(),
            real_map: AHashMap::new(),
            reals: Vec::new(),
            blob_map: AHashMap::new(),
            blobs: Vec::new(),
            ty_map: AHashMap::new(),
            types: Vec::new(),
            attr_map: AHashMap::new(),
            attrs: Vec::new(),
            op_map: AHashMap::new(),
            ops: Vec::new(),
            region_map: AHashMap::new(),
            regions: Vec::new(),
            block_map: AHashMap::new(),
            blocks: Vec::new(),
            val_map: AHashMap::new(),
            values: Vec::new(),
        }
    }

    fn intern_str(&mut self, id: StringLiteralId) -> u32 {
        if let Some(&idx) = self.str_map.get(&id) {
            return idx;
        }
        let idx = self.strings.len() as u32;
        self.str_map.insert(id, idx);
        self.strings.push(id);
        idx
    }

    fn intern_ident(&mut self, id: IdentifierId) -> u32 {
        if let Some(&idx) = self.id_map.get(&id) {
            return idx;
        }
        let idx = self.idents.len() as u32;
        self.id_map.insert(id, idx);
        self.idents.push(id);
        idx
    }

    fn intern_int(&mut self, id: IntId) -> u32 {
        if let Some(&idx) = self.int_map.get(&id) {
            return idx;
        }
        let idx = self.ints.len() as u32;
        self.int_map.insert(id, idx);
        self.ints.push(id);
        idx
    }

    fn intern_real(&mut self, id: RealId) -> u32 {
        if let Some(&idx) = self.real_map.get(&id) {
            return idx;
        }
        let idx = self.reals.len() as u32;
        self.real_map.insert(id, idx);
        self.reals.push(id);
        idx
    }

    fn intern_blob(&mut self, id: BlobId) -> u32 {
        if let Some(&idx) = self.blob_map.get(&id) {
            return idx;
        }
        let idx = self.blobs.len() as u32;
        self.blob_map.insert(id, idx);
        self.blobs.push(id);
        idx
    }

    fn intern_type(&mut self, id: TypeId) -> Result<u32, String> {
        if let Some(&idx) = self.ty_map.get(&id) {
            return Ok(idx);
        }
        let ty = self.ctx.get_type(id).ok_or("dangling TypeId")?.clone();
        match &ty {
            Type::Integer(_)
            | Type::Signed(_)
            | Type::Unsigned(_)
            | Type::Mxi8
            | Type::Token
            | Type::Float(_)
            | Type::Index
            | Type::Ptr
            | Type::Pending
            | Type::Poison => {}
            Type::Opaque { dialect, text } => {
                self.intern_str(*dialect);
                self.intern_str(*text);
            }
            Type::Vector { elem, dims } => {
                self.intern_type(*elem)?;
                for d in dims {
                    if let VecDim::Param(g) = d {
                        self.intern_generic_var(*g)?;
                    }
                }
            }
            Type::Tensor { elem, dims, attrs } | Type::Memref { elem, dims, attrs } => {
                self.intern_type(*elem)?;
                for d in dims {
                    if let Dim::Param(g) = d {
                        self.intern_generic_var(*g)?;
                    }
                }
                if attrs.is_valid() {
                    self.intern_attr(*attrs)?;
                }
            }
            Type::Unranked { elem, .. } | Type::Complex(elem) => {
                self.intern_type(*elem)?;
            }
            Type::Array { elem, len } => {
                self.intern_type(*elem)?;
                if let Dim::Param(g) = len {
                    self.intern_generic_var(*g)?;
                }
            }
            Type::Struct { fields, .. } => {
                for f in fields {
                    if f.name.is_valid() {
                        self.intern_str(f.name);
                    }
                    self.intern_type(f.ty)?;
                }
            }
            Type::Func(sig) => {
                for &t in &sig.inputs {
                    self.intern_type(t)?;
                }
                for &t in &sig.outputs {
                    self.intern_type(t)?;
                }
            }
            Type::Generic(g) => {
                self.intern_generic_var(*g)?;
            }
            Type::Dialect { .. } | Type::Apply { .. } => {
                return Err("DILB does not support dialect/apply types".into());
            }
        }
        let idx = self.types.len() as u32;
        self.ty_map.insert(id, idx);
        self.types.push(id);
        Ok(idx)
    }

    fn intern_generic_var(&mut self, g: GenericVar) -> Result<(), String> {
        match g.bound {
            Bound::Trait(s) => {
                self.intern_str(s);
            }
            Bound::Value(t) => {
                self.intern_type(t)?;
            }
        }
        Ok(())
    }

    fn intern_attr(&mut self, id: AttrId) -> Result<u32, String> {
        if let Some(&idx) = self.attr_map.get(&id) {
            return Ok(idx);
        }
        let val = self.ctx.get_attr(id).ok_or("dangling AttrId")?.clone();
        self.intern_attr_val(&val)?;
        let idx = self.attrs.len() as u32;
        self.attr_map.insert(id, idx);
        self.attrs.push(id);
        Ok(idx)
    }

    fn intern_attr_val(&mut self, val: &AttrValue) -> Result<(), String> {
        match val {
            AttrValue::Int(i, _) => {
                self.intern_int(*i);
            }
            AttrValue::Real(r, _) => {
                self.intern_real(*r);
            }
            AttrValue::Bool(_, _) | AttrValue::Unit(_) => {}
            AttrValue::Typed { value, ty, .. } => {
                self.intern_attr(*value)?;
                self.intern_type(*ty)?;
            }
            AttrValue::Str(s, _) => {
                self.intern_str(*s);
            }
            AttrValue::Id(id, _) => {
                self.intern_ident(*id);
            }
            AttrValue::Type(t, _) => {
                self.intern_type(*t)?;
            }
            AttrValue::SymbolRef(parts, _) => {
                for &p in parts {
                    self.intern_ident(p);
                }
            }
            AttrValue::List(items, _) => {
                for item in items {
                    self.intern_attr_val(item)?;
                }
            }
            AttrValue::Dict(entries, _) => {
                for &(k, v) in entries {
                    self.intern_str(k);
                    self.intern_attr(v)?;
                }
            }
            AttrValue::Dense { ty, data, .. } => {
                self.intern_type(*ty)?;
                match data {
                    DenseData::Splat(inner) => self.intern_attr_val(inner)?,
                    DenseData::Floats(_) | DenseData::Ints(_) => {}
                    DenseData::Strings(ss) => {
                        for &s in ss {
                            self.intern_str(s);
                        }
                    }
                    DenseData::Packed { blob, .. } => {
                        self.intern_blob(*blob);
                    }
                }
            }
            AttrValue::Sparse {
                ty,
                indices,
                values,
                ..
            } => {
                self.intern_type(*ty)?;
                self.intern_attr(*indices)?;
                self.intern_attr(*values)?;
            }
            AttrValue::DenseResource { name, ty, .. } => {
                self.intern_str(*name);
                self.intern_type(*ty)?;
            }
            AttrValue::DenseArray { elem, values, .. } => {
                self.intern_type(*elem)?;
                for v in values {
                    self.intern_attr_val(v)?;
                }
            }
            AttrValue::Distinct { value, .. } => {
                self.intern_attr(*value)?;
            }
            AttrValue::Opaque { dialect, text, .. } => {
                self.intern_str(*dialect);
                self.intern_str(*text);
            }
            AttrValue::Dialect { .. } => {
                return Err("DILB does not support dialect attrs".into());
            }
        }
        Ok(())
    }

    fn collect_value(&mut self, vid: ValueId) -> Result<u32, String> {
        if let Some(&idx) = self.val_map.get(&vid) {
            return Ok(idx);
        }
        let v = self.module.values.get(vid).ok_or("dangling ValueId")?;
        if v.ty.is_valid() {
            self.intern_type(v.ty)?;
        }
        if v.name.is_valid() {
            self.intern_ident(v.name);
        }
        let idx = self.values.len() as u32;
        self.val_map.insert(vid, idx);
        self.values.push(vid);
        Ok(idx)
    }

    fn collect_op(&mut self, op_id: OpId) -> Result<(), String> {
        if self.op_map.contains_key(&op_id) {
            return Ok(());
        }
        let op = self.module.ops.get(op_id).ok_or("dangling OpId")?;
        if op.payload != DialectPayload::INVALID {
            return Err("DILB does not support dialect op payloads".into());
        }
        let idx = self.ops.len() as u32;
        self.op_map.insert(op_id, idx);
        self.ops.push(op_id);

        if !op.op_id.is_known() {
            self.intern_str(op.name);
        }
        if op.sym_name.is_valid() {
            self.intern_ident(op.sym_name);
        }
        if op.attrs.is_valid() {
            self.intern_attr(op.attrs)?;
        }
        for &(res, _) in &op.results {
            self.collect_value(res)?;
        }
        for &rid in &op.regions {
            self.collect_region(rid)?;
        }
        Ok(())
    }

    fn collect_region(&mut self, rid: RegionId) -> Result<(), String> {
        if self.region_map.contains_key(&rid) {
            return Ok(());
        }
        let region = self.module.regions.get(rid).ok_or("dangling RegionId")?;
        let idx = self.regions.len() as u32;
        self.region_map.insert(rid, idx);
        self.regions.push(rid);

        for p in &region.params {
            self.collect_value(p.value)?;
            if p.ty.is_valid() {
                self.intern_type(p.ty)?;
            }
            if p.attrs.is_valid() {
                self.intern_attr(p.attrs)?;
            }
        }
        for &bid in &region.blocks {
            self.collect_block(bid)?;
        }
        Ok(())
    }

    fn collect_block(&mut self, bid: BlockId) -> Result<(), String> {
        if self.block_map.contains_key(&bid) {
            return Ok(());
        }
        let block = self.module.blocks.get(bid).ok_or("dangling BlockId")?;
        let idx = self.blocks.len() as u32;
        self.block_map.insert(bid, idx);
        self.blocks.push(bid);

        if block.label.is_valid() {
            self.intern_ident(block.label);
        }
        if block.attrs.is_valid() {
            self.intern_attr(block.attrs)?;
        }
        for &arg in &block.args {
            self.collect_value(arg)?;
        }
        let mut cur = block.head;
        while cur.is_valid() {
            self.collect_op(cur)?;
            cur = self.module.ops[cur].next;
        }
        Ok(())
    }

    fn write_type(&self, w: &mut BinWriter, ty: &Type) {
        match ty {
            Type::Integer(bits) => {
                w.u8(0);
                w.var_u32(*bits);
            }
            Type::Signed(bits) => {
                w.u8(1);
                w.var_u32(*bits);
            }
            Type::Unsigned(bits) => {
                w.u8(2);
                w.var_u32(*bits);
            }
            Type::Mxi8 => w.u8(3),
            Type::Token => w.u8(4),
            Type::Opaque { dialect, text } => {
                w.u8(5);
                w.var_u32(self.str_map[dialect]);
                w.var_u32(self.str_map[text]);
            }
            Type::Float(fk) => {
                w.u8(6);
                w.u8(float_kind_to_u8(*fk));
            }
            Type::Index => w.u8(7),
            Type::Ptr => w.u8(8),
            Type::Vector { elem, dims } => {
                w.u8(9);
                w.var_u32(self.ty_map[elem]);
                w.var_u32(dims.len() as u32);
                for d in dims {
                    match d {
                        VecDim::Fixed(n) => {
                            w.u8(0);
                            w.var_u32(*n);
                        }
                        VecDim::Scalable(n) => {
                            w.u8(1);
                            w.var_u32(*n);
                        }
                        VecDim::Param(g) => {
                            w.u8(2);
                            self.write_generic_var(w, *g);
                        }
                    }
                }
            }
            Type::Tensor { elem, dims, attrs } => {
                w.u8(10);
                w.var_u32(self.ty_map[elem]);
                self.write_dims(w, dims);
                w.opt_u32(attrs.is_valid().then(|| self.attr_map[attrs]));
            }
            Type::Memref { elem, dims, attrs } => {
                w.u8(11);
                w.var_u32(self.ty_map[elem]);
                self.write_dims(w, dims);
                w.opt_u32(attrs.is_valid().then(|| self.attr_map[attrs]));
            }
            Type::Unranked { memref, elem } => {
                w.u8(12);
                w.u8(u8::from(*memref));
                w.var_u32(self.ty_map[elem]);
            }
            Type::Complex(elem) => {
                w.u8(13);
                w.var_u32(self.ty_map[elem]);
            }
            Type::Array { elem, len } => {
                w.u8(14);
                w.var_u32(self.ty_map[elem]);
                self.write_dim(w, *len);
            }
            Type::Struct { fields, layout } => {
                w.u8(15);
                w.u8(layout.bits());
                w.var_u32(fields.len() as u32);
                for f in fields {
                    w.opt_u32(f.name.is_valid().then(|| self.str_map[&f.name]));
                    w.var_u32(self.ty_map[&f.ty]);
                }
            }
            Type::Func(sig) => {
                w.u8(16);
                w.var_u32(sig.inputs.len() as u32);
                for t in &sig.inputs {
                    w.var_u32(self.ty_map[t]);
                }
                w.var_u32(sig.outputs.len() as u32);
                for t in &sig.outputs {
                    w.var_u32(self.ty_map[t]);
                }
            }
            Type::Generic(g) => {
                w.u8(17);
                self.write_generic_var(w, *g);
            }
            Type::Pending => w.u8(18),
            Type::Poison => w.u8(19),
            Type::Dialect { .. } | Type::Apply { .. } => unreachable!(),
        }
    }

    fn write_dim(&self, w: &mut BinWriter, d: Dim) {
        match d {
            Dim::Fixed(n) => {
                w.u8(0);
                w.var_u64(n);
            }
            Dim::Dynamic => w.u8(1),
            Dim::Param(g) => {
                w.u8(2);
                self.write_generic_var(w, g);
            }
        }
    }

    fn write_dims(&self, w: &mut BinWriter, dims: &[Dim]) {
        w.var_u32(dims.len() as u32);
        for &d in dims {
            self.write_dim(w, d);
        }
    }

    fn write_generic_var(&self, w: &mut BinWriter, g: GenericVar) {
        w.var_u32(g.index);
        match g.bound {
            Bound::Trait(s) => {
                w.u8(0);
                w.var_u32(self.str_map[&s]);
            }
            Bound::Value(t) => {
                w.u8(1);
                w.var_u32(self.ty_map[&t]);
            }
        }
    }

    fn write_attr_val(&self, w: &mut BinWriter, val: &AttrValue) {
        match val {
            AttrValue::Int(i, _) => {
                w.u8(0);
                w.var_u32(self.int_map[i]);
            }
            AttrValue::Real(r, _) => {
                w.u8(1);
                w.var_u32(self.real_map[r]);
            }
            AttrValue::Bool(b, _) => {
                w.u8(2);
                w.u8(u8::from(*b));
            }
            AttrValue::Unit(_) => w.u8(3),
            AttrValue::Typed { value, ty, .. } => {
                w.u8(4);
                w.var_u32(self.attr_map[value]);
                w.var_u32(self.ty_map[ty]);
            }
            AttrValue::Str(s, _) => {
                w.u8(5);
                w.var_u32(self.str_map[s]);
            }
            AttrValue::Id(id, _) => {
                w.u8(6);
                w.var_u32(self.id_map[id]);
            }
            AttrValue::Type(t, _) => {
                w.u8(7);
                w.var_u32(self.ty_map[t]);
            }
            AttrValue::SymbolRef(parts, _) => {
                w.u8(8);
                w.var_u32(parts.len() as u32);
                for p in parts {
                    w.var_u32(self.id_map[p]);
                }
            }
            AttrValue::List(items, _) => {
                w.u8(9);
                w.var_u32(items.len() as u32);
                for item in items {
                    self.write_attr_val(w, item);
                }
            }
            AttrValue::Dict(entries, _) => {
                w.u8(10);
                w.var_u32(entries.len() as u32);
                for (k, v) in entries {
                    w.var_u32(self.str_map[k]);
                    w.var_u32(self.attr_map[v]);
                }
            }
            AttrValue::Dense { ty, data, .. } => {
                w.u8(11);
                w.var_u32(self.ty_map[ty]);
                match data {
                    DenseData::Splat(inner) => {
                        w.u8(0);
                        self.write_attr_val(w, inner);
                    }
                    DenseData::Floats(fs) => {
                        w.u8(1);
                        w.var_u32(fs.len() as u32);
                        for &f in fs {
                            w.u64_fixed(f);
                        }
                    }
                    DenseData::Ints(is) => {
                        w.u8(2);
                        w.var_u32(is.len() as u32);
                        for &n in is {
                            w.i128_fixed(n);
                        }
                    }
                    DenseData::Strings(ss) => {
                        w.u8(3);
                        w.var_u32(ss.len() as u32);
                        for s in ss {
                            w.var_u32(self.str_map[s]);
                        }
                    }
                    DenseData::Packed {
                        kind,
                        bits,
                        count,
                        blob,
                    } => {
                        w.u8(4);
                        w.u8(match kind {
                            ElemKind::Int => 0,
                            ElemKind::Float => 1,
                        });
                        w.var_u32(*bits);
                        w.var_u64(*count);
                        w.var_u32(self.blob_map[blob]);
                    }
                }
            }
            AttrValue::Sparse {
                ty,
                indices,
                values,
                ..
            } => {
                w.u8(12);
                w.var_u32(self.ty_map[ty]);
                w.var_u32(self.attr_map[indices]);
                w.var_u32(self.attr_map[values]);
            }
            AttrValue::DenseResource { name, ty, .. } => {
                w.u8(13);
                w.var_u32(self.str_map[name]);
                w.var_u32(self.ty_map[ty]);
            }
            AttrValue::DenseArray { elem, values, .. } => {
                w.u8(14);
                w.var_u32(self.ty_map[elem]);
                w.var_u32(values.len() as u32);
                for v in values {
                    self.write_attr_val(w, v);
                }
            }
            AttrValue::Distinct { id, value, .. } => {
                w.u8(15);
                w.var_u32(*id);
                w.var_u32(self.attr_map[value]);
            }
            AttrValue::Opaque { dialect, text, .. } => {
                w.u8(16);
                w.var_u32(self.str_map[dialect]);
                w.var_u32(self.str_map[text]);
            }
            AttrValue::Dialect { .. } => unreachable!(),
        }
    }
}

/// Encodes `module` into a compact binary `DILB` buffer.
pub fn encode_module(ctx: &Context, module: &Module) -> Result<Vec<u8>, String> {
    if !module.asm_operands.is_empty() {
        return Err("DILB does not support asm_operands".into());
    }
    let mut enc = Encoder::new(ctx, module);
    enc.collect_op(module.root)?;

    let mut w = BinWriter::new();
    w.buf.extend_from_slice(MAGIC);
    w.u32_fixed(VERSION);

    let stores = &module.buf.value_store;
    // 1. Strings
    w.var_u32(enc.strings.len() as u32);
    let str_store = stores.string_literals();
    for &sid in &enc.strings {
        w.str(str_store.get(sid));
    }
    // 2. Identifiers
    w.var_u32(enc.idents.len() as u32);
    let id_store = stores.identifiers();
    for &iid in &enc.idents {
        w.str(id_store.get(iid));
    }
    // 3. Ints
    w.var_u32(enc.ints.len() as u32);
    for &iid in &enc.ints {
        let n = stores.get_int(&iid);
        if let Some(small) = n.to_i64() {
            w.u8(0);
            w.u64_fixed(small as u64);
        } else {
            w.u8(1);
            let hex = n.to_string_radix(16);
            w.str(&hex);
        }
    }
    // 4. Reals
    w.var_u32(enc.reals.len() as u32);
    for &rid in &enc.reals {
        let r = stores.get_real(&rid);
        w.str(&r.mantissa.to_string_radix(16));
        w.str(&r.exponent.to_string_radix(16));
        w.u8(u8::from(r.is_decimal));
    }
    // 5. Blobs
    w.var_u32(enc.blobs.len() as u32);
    for &bid in &enc.blobs {
        let b = ctx.get_blob(bid).ok_or("dangling BlobId")?;
        w.bytes(b);
    }
    // 6. Types (topological order)
    w.var_u32(enc.types.len() as u32);
    for &tid in &enc.types {
        let ty = ctx.get_type(tid).ok_or("dangling TypeId")?;
        enc.write_type(&mut w, ty);
    }
    // 7. Attrs (topological order)
    w.var_u32(enc.attrs.len() as u32);
    for &aid in &enc.attrs {
        let av = ctx.get_attr(aid).ok_or("dangling AttrId")?;
        enc.write_attr_val(&mut w, av);
    }

    // 8. Values
    w.var_u32(enc.values.len() as u32);
    for &vid in &enc.values {
        let v = &module.values[vid];
        w.opt_u32(v.ty.is_valid().then(|| enc.ty_map[&v.ty]));
        w.opt_u32(v.name.is_valid().then(|| enc.id_map[&v.name]));
        match v.def {
            ValueDef::BlockArg { block, index } => {
                w.u8(0);
                w.var_u32(enc.block_map[&block]);
                w.var_u32(index);
            }
            ValueDef::OpResult { op } => {
                w.u8(1);
                w.var_u32(enc.op_map[&op]);
            }
            ValueDef::FuncParam { index } => {
                w.u8(2);
                w.var_u32(index);
            }
            ValueDef::Undefined => w.u8(3),
        }
    }

    // 9. Regions
    w.var_u32(enc.regions.len() as u32);
    for &rid in &enc.regions {
        let r = &module.regions[rid];
        w.u8(match r.kind {
            RegionKind::SsaCfg => 0,
            RegionKind::Graph => 1,
            RegionKind::Callable => 2,
            RegionKind::Asm => 3,
        });
        w.var_u32(enc.op_map[&r.parent]);
        w.var_u32(r.blocks.len() as u32);
        for &bid in &r.blocks {
            w.var_u32(enc.block_map[&bid]);
        }
        w.var_u32(r.params.len() as u32);
        for p in &r.params {
            w.var_u32(enc.val_map[&p.value]);
            w.opt_u32(p.ty.is_valid().then(|| enc.ty_map[&p.ty]));
            w.opt_u32(p.attrs.is_valid().then(|| enc.attr_map[&p.attrs]));
        }
    }

    // 10. Blocks
    w.var_u32(enc.blocks.len() as u32);
    for &bid in &enc.blocks {
        let b = &module.blocks[bid];
        w.opt_u32(b.label.is_valid().then(|| enc.id_map[&b.label]));
        w.var_u32(enc.region_map[&b.parent]);
        w.opt_u32(b.attrs.is_valid().then(|| enc.attr_map[&b.attrs]));
        w.opt_u32(b.head.is_valid().then(|| enc.op_map[&b.head]));
        w.opt_u32(b.tail.is_valid().then(|| enc.op_map[&b.tail]));
        w.var_u32(b.args.len() as u32);
        for &a in &b.args {
            w.var_u32(enc.val_map[&a]);
        }
        w.var_u32(b.preds.len() as u32);
        for &p in &b.preds {
            w.var_u32(enc.block_map[&p]);
        }
    }

    // 11. Ops
    w.var_u32(enc.ops.len() as u32);
    for &oid in &enc.ops {
        let op = &module.ops[oid];
        w.var_u32(op.op_id.raw());
        if !op.op_id.is_known() {
            w.var_u32(enc.str_map[&op.name]);
        }
        w.opt_u32(op.sym_name.is_valid().then(|| enc.id_map[&op.sym_name]));
        w.opt_u32(op.attrs.is_valid().then(|| enc.attr_map[&op.attrs]));
        w.opt_u32(op.parent.is_valid().then(|| enc.block_map[&op.parent]));
        w.opt_u32(op.prev.is_valid().then(|| enc.op_map[&op.prev]));
        w.opt_u32(op.next.is_valid().then(|| enc.op_map[&op.next]));
        w.u32_fixed(op.flags.bits());

        w.var_u32(op.operands.len() as u32);
        for u in &op.operands {
            let idx = *enc.val_map.get(&u.value).ok_or("dangling operand ValueId")?;
            w.var_u32(idx);
        }
        w.var_u32(op.results.len() as u32);
        for &(res, _) in &op.results {
            w.var_u32(enc.val_map[&res]);
        }
        w.var_u32(op.successors.len() as u32);
        for s in &op.successors {
            w.var_u32(enc.block_map[&s.block]);
            w.var_u32(s.args.len() as u32);
            for a in &s.args {
                let idx = *enc.val_map.get(&a.value).ok_or("dangling succ arg ValueId")?;
                w.var_u32(idx);
            }
        }
        w.var_u32(op.regions.len() as u32);
        for &rid in &op.regions {
            w.var_u32(enc.region_map[&rid]);
        }
    }

    Ok(w.buf)
}

// -------------------------------------------------------------------------------------------------
// Decoder
// -------------------------------------------------------------------------------------------------

struct DecoderTables {
    strings: Vec<StringLiteralId>,
    idents: Vec<IdentifierId>,
    ints: Vec<IntId>,
    reals: Vec<RealId>,
    blobs: Vec<BlobId>,
    types: Vec<TypeId>,
    attrs: Vec<AttrId>,
}

impl DecoderTables {
    fn read_generic_var(&self, r: &mut BinReader<'_>) -> Result<GenericVar, String> {
        let index = r.var_u32()?;
        let bound = match r.u8()? {
            0 => Bound::Trait(self.strings[r.var_u32()? as usize]),
            1 => Bound::Value(self.types[r.var_u32()? as usize]),
            tag => return Err(format!("invalid Bound tag {tag}")),
        };
        Ok(GenericVar { index, bound })
    }

    fn read_dim(&self, r: &mut BinReader<'_>) -> Result<Dim, String> {
        Ok(match r.u8()? {
            0 => Dim::Fixed(r.var_u64()?),
            1 => Dim::Dynamic,
            2 => Dim::Param(self.read_generic_var(r)?),
            tag => return Err(format!("invalid Dim tag {tag}")),
        })
    }

    fn read_dims(&self, r: &mut BinReader<'_>) -> Result<SmallVec<[Dim; 2]>, String> {
        let len = r.var_u32()? as usize;
        let mut dims = SmallVec::with_capacity(len);
        for _ in 0..len {
            dims.push(self.read_dim(r)?);
        }
        Ok(dims)
    }

    fn read_type(&self, r: &mut BinReader<'_>) -> Result<Type, String> {
        Ok(match r.u8()? {
            0 => Type::Integer(r.var_u32()?),
            1 => Type::Signed(r.var_u32()?),
            2 => Type::Unsigned(r.var_u32()?),
            3 => Type::Mxi8,
            4 => Type::Token,
            5 => Type::Opaque {
                dialect: self.strings[r.var_u32()? as usize],
                text: self.strings[r.var_u32()? as usize],
            },
            6 => Type::Float(u8_to_float_kind(r.u8()?)?),
            7 => Type::Index,
            8 => Type::Ptr,
            9 => {
                let elem = self.types[r.var_u32()? as usize];
                let len = r.var_u32()? as usize;
                let mut dims = SmallVec::with_capacity(len);
                for _ in 0..len {
                    dims.push(match r.u8()? {
                        0 => VecDim::Fixed(r.var_u32()?),
                        1 => VecDim::Scalable(r.var_u32()?),
                        2 => VecDim::Param(self.read_generic_var(r)?),
                        tag => return Err(format!("invalid VecDim tag {tag}")),
                    });
                }
                Type::Vector { elem, dims }
            }
            10 => Type::Tensor {
                elem: self.types[r.var_u32()? as usize],
                dims: self.read_dims(r)?,
                attrs: r
                    .opt_u32()?
                    .map_or(AttrId::INVALID, |i| self.attrs[i as usize]),
            },
            11 => Type::Memref {
                elem: self.types[r.var_u32()? as usize],
                dims: self.read_dims(r)?,
                attrs: r
                    .opt_u32()?
                    .map_or(AttrId::INVALID, |i| self.attrs[i as usize]),
            },
            12 => Type::Unranked {
                memref: r.u8()? != 0,
                elem: self.types[r.var_u32()? as usize],
            },
            13 => Type::Complex(self.types[r.var_u32()? as usize]),
            14 => Type::Array {
                elem: self.types[r.var_u32()? as usize],
                len: self.read_dim(r)?,
            },
            15 => {
                let layout = StructLayout::from_bits_truncate(r.u8()?);
                let len = r.var_u32()? as usize;
                let mut fields = SmallVec::with_capacity(len);
                for _ in 0..len {
                    let name = r
                        .opt_u32()?
                        .map_or(StringLiteralId::INVALID, |i| self.strings[i as usize]);
                    let ty = self.types[r.var_u32()? as usize];
                    fields.push(Field { name, ty });
                }
                Type::Struct { fields, layout }
            }
            16 => {
                let ilen = r.var_u32()? as usize;
                let mut inputs = SmallVec::with_capacity(ilen);
                for _ in 0..ilen {
                    inputs.push(self.types[r.var_u32()? as usize]);
                }
                let olen = r.var_u32()? as usize;
                let mut outputs = SmallVec::with_capacity(olen);
                for _ in 0..olen {
                    outputs.push(self.types[r.var_u32()? as usize]);
                }
                Type::Func(TypeSig { inputs, outputs })
            }
            17 => Type::Generic(self.read_generic_var(r)?),
            18 => Type::Pending,
            19 => Type::Poison,
            tag => return Err(format!("invalid Type tag {tag}")),
        })
    }

    fn read_attr_val(&self, r: &mut BinReader<'_>) -> Result<AttrValue, String> {
        let inv = TokenSpanIndex::INVALID;
        Ok(match r.u8()? {
            0 => AttrValue::Int(self.ints[r.var_u32()? as usize], inv),
            1 => AttrValue::Real(self.reals[r.var_u32()? as usize], inv),
            2 => AttrValue::Bool(r.u8()? != 0, inv),
            3 => AttrValue::Unit(inv),
            4 => AttrValue::Typed {
                value: self.attrs[r.var_u32()? as usize],
                ty: self.types[r.var_u32()? as usize],
                span: inv,
            },
            5 => AttrValue::Str(self.strings[r.var_u32()? as usize], inv),
            6 => AttrValue::Id(self.idents[r.var_u32()? as usize], inv),
            7 => AttrValue::Type(self.types[r.var_u32()? as usize], inv),
            8 => {
                let len = r.var_u32()? as usize;
                let mut parts = SmallVec::with_capacity(len);
                for _ in 0..len {
                    parts.push(self.idents[r.var_u32()? as usize]);
                }
                AttrValue::SymbolRef(parts, inv)
            }
            9 => {
                let len = r.var_u32()? as usize;
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(self.read_attr_val(r)?);
                }
                AttrValue::List(items, inv)
            }
            10 => {
                let len = r.var_u32()? as usize;
                let mut entries = Vec::with_capacity(len);
                for _ in 0..len {
                    let k = self.strings[r.var_u32()? as usize];
                    let v = self.attrs[r.var_u32()? as usize];
                    entries.push((k, v));
                }
                AttrValue::Dict(entries, inv)
            }
            11 => {
                let ty = self.types[r.var_u32()? as usize];
                let data = match r.u8()? {
                    0 => DenseData::Splat(Box::new(self.read_attr_val(r)?)),
                    1 => {
                        let len = r.var_u32()? as usize;
                        let mut fs = Vec::with_capacity(len);
                        for _ in 0..len {
                            fs.push(r.u64_fixed()?);
                        }
                        DenseData::Floats(fs)
                    }
                    2 => {
                        let len = r.var_u32()? as usize;
                        let mut is = Vec::with_capacity(len);
                        for _ in 0..len {
                            is.push(r.i128_fixed()?);
                        }
                        DenseData::Ints(is)
                    }
                    3 => {
                        let len = r.var_u32()? as usize;
                        let mut ss = Vec::with_capacity(len);
                        for _ in 0..len {
                            ss.push(self.strings[r.var_u32()? as usize]);
                        }
                        DenseData::Strings(ss)
                    }
                    4 => {
                        let kind = match r.u8()? {
                            0 => ElemKind::Int,
                            1 => ElemKind::Float,
                            t => return Err(format!("invalid ElemKind tag {t}")),
                        };
                        let bits = r.var_u32()?;
                        let count = r.var_u64()?;
                        let blob = self.blobs[r.var_u32()? as usize];
                        DenseData::Packed {
                            kind,
                            bits,
                            count,
                            blob,
                        }
                    }
                    t => return Err(format!("invalid DenseData tag {t}")),
                };
                AttrValue::Dense { ty, data, span: inv }
            }
            12 => AttrValue::Sparse {
                ty: self.types[r.var_u32()? as usize],
                indices: self.attrs[r.var_u32()? as usize],
                values: self.attrs[r.var_u32()? as usize],
                span: inv,
            },
            13 => AttrValue::DenseResource {
                name: self.strings[r.var_u32()? as usize],
                ty: self.types[r.var_u32()? as usize],
                span: inv,
            },
            14 => {
                let elem = self.types[r.var_u32()? as usize];
                let len = r.var_u32()? as usize;
                let mut values = Vec::with_capacity(len);
                for _ in 0..len {
                    values.push(self.read_attr_val(r)?);
                }
                AttrValue::DenseArray {
                    elem,
                    values,
                    span: inv,
                }
            }
            15 => AttrValue::Distinct {
                id: r.var_u32()?,
                value: self.attrs[r.var_u32()? as usize],
                span: inv,
            },
            16 => AttrValue::Opaque {
                dialect: self.strings[r.var_u32()? as usize],
                text: self.strings[r.var_u32()? as usize],
                span: inv,
            },
            tag => return Err(format!("invalid AttrValue tag {tag}")),
        })
    }
}

/// Decodes a binary `DILB` buffer directly into a ready-to-execute [`Module`] with zero text parsing.
pub fn decode_module(ctx: &Arc<Context>, bytes: &[u8]) -> Result<Module, String> {
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return Err("invalid DILB magic".into());
    }
    let mut r = BinReader::new(&bytes[4..]);
    let ver = r.u32_fixed()?;
    if ver != VERSION {
        return Err(format!("unsupported DILB version {ver}"));
    }

    let store = ctx.value_store().clone();
    let source = Arc::new(SourceManager::from_string("<dilb>", String::new()));
    let consumer: Arc<dyn Consumer> = StringConsumer::new();
    let buf = Arc::new(lex(
        store.clone(),
        source,
        consumer,
        dark_lang_diagnostics::code_registry(),
    ));
    let reg = Arc::new(builtin_registry(ctx));

    // 1. Strings
    let str_len = r.var_u32()? as usize;
    let mut strings = Vec::with_capacity(str_len);
    let mut str_texts: Vec<&str> = Vec::with_capacity(str_len);
    let str_store = store.string_literals();
    for _ in 0..str_len {
        let s = r.str()?;
        str_texts.push(s);
        strings.push(str_store.intern(s));
    }
    // 2. Identifiers
    let id_len = r.var_u32()? as usize;
    let mut idents = Vec::with_capacity(id_len);
    let id_store = store.identifiers();
    for _ in 0..id_len {
        idents.push(id_store.intern(r.str()?));
    }
    // 3. Ints
    let int_len = r.var_u32()? as usize;
    let mut ints = Vec::with_capacity(int_len);
    for _ in 0..int_len {
        let id = match r.u8()? {
            0 => store.intern_int_i64(r.u64_fixed()? as i64),
            1 => {
                let n = Integer::from_str_radix(r.str()?, 16)
                    .map_err(|e| format!("invalid hex int in DILB: {e}"))?;
                store.intern_int(n)
            }
            t => return Err(format!("invalid int tag {t}")),
        };
        ints.push(id);
    }
    // 4. Reals
    let real_len = r.var_u32()? as usize;
    let mut reals = Vec::with_capacity(real_len);
    for _ in 0..real_len {
        let mantissa = Integer::from_str_radix(r.str()?, 16)
            .map_err(|e| format!("invalid real mantissa: {e}"))?;
        let exponent = Integer::from_str_radix(r.str()?, 16)
            .map_err(|e| format!("invalid real exponent: {e}"))?;
        let is_decimal = r.u8()? != 0;
        reals.push(store.intern_real(Real::new(mantissa, exponent, is_decimal)));
    }
    // 5. Blobs
    let blob_len = r.var_u32()? as usize;
    let mut blobs = Vec::with_capacity(blob_len);
    for _ in 0..blob_len {
        let b = r.bytes()?;
        blobs.push(ctx.intern_blob(b.to_vec()));
    }

    let mut tables = DecoderTables {
        strings,
        idents,
        ints,
        reals,
        blobs,
        types: Vec::new(),
        attrs: Vec::new(),
    };
    // 6. Types
    let ty_len = r.var_u32()? as usize;
    tables.types.reserve(ty_len);
    for _ in 0..ty_len {
        let ty = tables.read_type(&mut r)?;
        tables.types.push(ctx.intern_type(ty));
    }
    // 7. Attrs
    let attr_len = r.var_u32()? as usize;
    tables.attrs.reserve(attr_len);
    for _ in 0..attr_len {
        let av = tables.read_attr_val(&mut r)?;
        tables.attrs.push(ctx.intern_attr(av));
    }

    // Build empty module shell (we overwrite its arenas directly).
    let mut module = Module::new(buf, reg.clone(), TargetTriple::default());
    module.ops = dark_lang_adt::arena::Arena::new();
    module.regions = dark_lang_adt::arena::Arena::new();
    module.blocks = dark_lang_adt::arena::Arena::new();
    module.values = dark_lang_adt::arena::Arena::new();

    // 8. Values
    let val_len = r.var_u32()? as usize;
    let mut val_ids = Vec::with_capacity(val_len);
    for _ in 0..val_len {
        let ty = r
            .opt_u32()?
            .map_or(TypeId::INVALID, |i| tables.types[i as usize]);
        let name = r
            .opt_u32()?
            .map_or(IdentifierId::INVALID, |i| tables.idents[i as usize]);
        let def = match r.u8()? {
            0 => ValueDef::BlockArg {
                block: BlockId::new(r.var_u32()?, 0),
                index: r.var_u32()?,
            },
            1 => ValueDef::OpResult {
                op: OpId::new(r.var_u32()?, 0),
            },
            2 => ValueDef::FuncParam {
                index: r.var_u32()?,
            },
            3 => ValueDef::Undefined,
            t => return Err(format!("invalid ValueDef tag {t}")),
        };
        let vid = module.values.insert(Value {
            ty,
            ty_span: TokenSpanIndex::INVALID,
            def,
            name,
            name_span: TokenSpanIndex::INVALID,
            loc: super::loc::LocId::INVALID,
        });
        val_ids.push(vid);
    }

    // 9. Regions
    let reg_len = r.var_u32()? as usize;
    for _ in 0..reg_len {
        let kind = match r.u8()? {
            0 => RegionKind::SsaCfg,
            1 => RegionKind::Graph,
            2 => RegionKind::Callable,
            3 => RegionKind::Asm,
            t => return Err(format!("invalid RegionKind tag {t}")),
        };
        let parent = OpId::new(r.var_u32()?, 0);
        let blen = r.var_u32()? as usize;
        let mut blocks = SmallVec::with_capacity(blen);
        for _ in 0..blen {
            blocks.push(BlockId::new(r.var_u32()?, 0));
        }
        let plen = r.var_u32()? as usize;
        let mut params = Vec::with_capacity(plen);
        for _ in 0..plen {
            let value = val_ids[r.var_u32()? as usize];
            let ty = r
                .opt_u32()?
                .map_or(TypeId::INVALID, |i| tables.types[i as usize]);
            let attrs = r
                .opt_u32()?
                .map_or(AttrId::INVALID, |i| tables.attrs[i as usize]);
            params.push(Param {
                value,
                value_span: TokenSpanIndex::INVALID,
                ty,
                ty_span: TokenSpanIndex::INVALID,
                attrs,
            });
        }
        module.regions.insert(Region {
            blocks,
            kind,
            parent,
            params,
            ret_span: TokenSpanIndex::INVALID,
        });
    }

    // 10. Blocks
    let blk_len = r.var_u32()? as usize;
    for _ in 0..blk_len {
        let label = r
            .opt_u32()?
            .map_or(IdentifierId::INVALID, |i| tables.idents[i as usize]);
        let parent = RegionId::new(r.var_u32()?, 0);
        let attrs = r
            .opt_u32()?
            .map_or(AttrId::INVALID, |i| tables.attrs[i as usize]);
        let head = r.opt_u32()?.map_or(OpId::INVALID, |i| OpId::new(i, 0));
        let tail = r.opt_u32()?.map_or(OpId::INVALID, |i| OpId::new(i, 0));
        let alen = r.var_u32()? as usize;
        let mut args = SmallVec::with_capacity(alen);
        for _ in 0..alen {
            args.push(val_ids[r.var_u32()? as usize]);
        }
        let plen = r.var_u32()? as usize;
        let mut preds = Vec::with_capacity(plen);
        for _ in 0..plen {
            preds.push(BlockId::new(r.var_u32()?, 0));
        }
        module.blocks.insert(Block {
            label,
            label_span: TokenSpanIndex::INVALID,
            args,
            head,
            tail,
            preds,
            attrs,
            parent,
        });
    }

    // 11. Ops (cache `DialectOpId -> (StringLiteralId, DialectId)` and `str_idx -> DialectId`)
    let mut known_op_cache: AHashMap<DialectOpId, (StringLiteralId, DialectId)> = AHashMap::new();
    let mut dialect_cache: Vec<Option<DialectId>> = vec![None; str_texts.len()];
    let op_len = r.var_u32()? as usize;
    let mut sym_defs: Vec<SymbolDef> = Vec::new();
    for _ in 0..op_len {
        let op_id = DialectOpId::from_raw(r.var_u32()?);
        let (name, dialect) = if op_id.is_known() {
            if let Some(&pair) = known_op_cache.get(&op_id) {
                pair
            } else {
                let s = op_id
                    .as_str()
                    .ok_or_else(|| format!("unknown DialectOpId {op_id:?} in DILB"))?;
                let pair = (str_store.intern(s), reg.lookup(s, ParseContext::OpBody));
                known_op_cache.insert(op_id, pair);
                pair
            }
        } else {
            let name_idx = r.var_u32()? as usize;
            let name = tables.strings[name_idx];
            let dialect = if let Some(d) = dialect_cache[name_idx] {
                d
            } else {
                let d = reg.lookup(str_texts[name_idx], ParseContext::OpBody);
                dialect_cache[name_idx] = Some(d);
                d
            };
            (name, dialect)
        };
        let sym_name = r
            .opt_u32()?
            .map_or(IdentifierId::INVALID, |i| tables.idents[i as usize]);
        let attrs = r
            .opt_u32()?
            .map_or(AttrId::INVALID, |i| tables.attrs[i as usize]);
        let parent = r.opt_u32()?.map_or(BlockId::INVALID, |i| BlockId::new(i, 0));
        let prev = r.opt_u32()?.map_or(OpId::INVALID, |i| OpId::new(i, 0));
        let next = r.opt_u32()?.map_or(OpId::INVALID, |i| OpId::new(i, 0));
        let flags = OpFlags::from_bits_truncate(r.u32_fixed()?);

        let olen = r.var_u32()? as usize;
        let mut operands = thin_vec::ThinVec::with_capacity(olen);
        for _ in 0..olen {
            operands.push(Use {
                value: val_ids[r.var_u32()? as usize],
                span: TokenSpanIndex::INVALID,
            });
        }
        let rlen = r.var_u32()? as usize;
        let mut results = thin_vec::ThinVec::with_capacity(rlen);
        for _ in 0..rlen {
            results.push((val_ids[r.var_u32()? as usize], TokenSpanIndex::INVALID));
        }
        let slen = r.var_u32()? as usize;
        let mut successors = thin_vec::ThinVec::with_capacity(slen);
        for _ in 0..slen {
            let block = BlockId::new(r.var_u32()?, 0);
            let salen = r.var_u32()? as usize;
            let mut args = Vec::with_capacity(salen);
            for _ in 0..salen {
                args.push(Use {
                    value: val_ids[r.var_u32()? as usize],
                    span: TokenSpanIndex::INVALID,
                });
            }
            successors.push(Successor {
                block,
                args,
                span: TokenSpanIndex::INVALID,
            });
        }
        let reglen = r.var_u32()? as usize;
        let mut regions = thin_vec::ThinVec::with_capacity(reglen);
        for _ in 0..reglen {
            regions.push(RegionId::new(r.var_u32()?, 0));
        }

        let op_id = module.ops.insert(Op {
            name,
            op_id,
            name_span: TokenSpanIndex::INVALID,
            dialect,
            operands,
            results,
            successors,
            regions,
            attrs,
            loc: super::loc::LocId::INVALID,
            operand_locs: thin_vec::ThinVec::new(),
            parent,
            sym_name,
            payload: DialectPayload::INVALID,
            prev,
            next,
            flags,
        });
        if sym_name.is_valid() && parent.is_valid() {
            sym_defs.push(SymbolDef {
                block: parent,
                name: sym_name,
                op: op_id,
                at: dark_lang_common::lexer::token_buffer::TokenIndex::new(0),
            });
        }
    }

    module.root = OpId::new(0, 0);
    let (symbols, _) = SymbolTables::build(&module, &sym_defs, false);
    module.symbols = symbols;
    Ok(module)
}

fn float_kind_to_u8(fk: FloatKind) -> u8 {
    match fk {
        FloatKind::F16 => 0,
        FloatKind::BF16 => 1,
        FloatKind::F32 => 2,
        FloatKind::F64 => 3,
        FloatKind::F80 => 4,
        FloatKind::F128 => 5,
        FloatKind::PpcF128 => 6,
        FloatKind::TF32 => 7,
        FloatKind::F8E3M4 => 8,
        FloatKind::F8E4M3 => 9,
        FloatKind::F8E4M3FN => 10,
        FloatKind::F8E4M3FNUZ => 11,
        FloatKind::F8E4M3B11FNUZ => 12,
        FloatKind::F8E5M2 => 13,
        FloatKind::F8E5M2FNUZ => 14,
        FloatKind::F8E8M0FNU => 15,
        FloatKind::F8E5M3FNU => 16,
        FloatKind::F6E2M3FN => 17,
        FloatKind::F6E3M2FN => 18,
        FloatKind::F4E2M1FN => 19,
    }
}

fn u8_to_float_kind(v: u8) -> Result<FloatKind, String> {
    Ok(match v {
        0 => FloatKind::F16,
        1 => FloatKind::BF16,
        2 => FloatKind::F32,
        3 => FloatKind::F64,
        4 => FloatKind::F80,
        5 => FloatKind::F128,
        6 => FloatKind::PpcF128,
        7 => FloatKind::TF32,
        8 => FloatKind::F8E3M4,
        9 => FloatKind::F8E4M3,
        10 => FloatKind::F8E4M3FN,
        11 => FloatKind::F8E4M3FNUZ,
        12 => FloatKind::F8E4M3B11FNUZ,
        13 => FloatKind::F8E5M2,
        14 => FloatKind::F8E5M2FNUZ,
        15 => FloatKind::F8E8M0FNU,
        16 => FloatKind::F8E5M3FNU,
        17 => FloatKind::F6E2M3FN,
        18 => FloatKind::F6E3M2FN,
        19 => FloatKind::F4E2M1FN,
        _ => return Err(format!("invalid FloatKind tag {v}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{Built, prelude::*};

    #[test]
    fn binary_dil_round_trip_matches_text_dump() {
        let mut b = Builder::new();
        let i64_ty = b.i64();
        let mut f = b.func("add");
        f.args(&[("a", i64_ty), ("b", i64_ty)]).returns(&[i64_ty]);
        f.define(|b, vals| {
            let c = b.const_int(i64_ty, 42);
            let s = b.op("arith.addi").operands(&[vals[0], vals[1]]).results(&[i64_ty]).build()[0];
            let r = b.op("arith.addi").operands(&[s, c]).results(&[i64_ty]).build()[0];
            b.ret(&[r]);
            Values::new()
        });
        let built = b.finish().expect("valid module");
        let before = built.text();

        let encoded = encode_module(&built.ctx, &built.module).expect("encode DILB");
        let fresh_ctx = Arc::new(Context::new());
        let decoded = decode_module(&fresh_ctx, &encoded).expect("decode DILB");
        let after = Built {
            ctx: fresh_ctx,
            module: decoded,
        }
        .text();
        assert_eq!(before, after);
    }
}
