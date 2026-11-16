//! The code `sparse_tensor` is lowered to: a small builder over the rewriter, and the generators that read and write a sparse tensor's storage.
//!
//! # How a sparse tensor is carried
//!
//! A `tensor<3x4xf32, #CSR>` is carried as a dense tensor with one more dimension, `tensor<3x4x2xf32>`: channel 0 is the value, channel 1 is `1` where an
//! element is stored and `0` where it is not. That keeps an explicit zero (stored, value 0, mark 1) apart from an absent element (value 0, mark 0), for any
//! tensor, so a function can take and give one, a loop can carry one, and the ops that expose the storage work on all of them.
//!
//! The storage the encoding says (positions, coordinates and values per level) is made from the carried tensor by [`pack`] when an op asks for it, and
//! [`walk`] visits a storage the way its levels say: the loops of `foreach`, and of `assemble`, which writes a carried tensor from storage arrays.

use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::{OpSpec, Rewriter},
};

use super::sparse_storage::{Encoding, Expr, Format};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Scalar {
    I(i64),
    F(f64),
}

/// Where the next op goes, and the helpers that make them.
pub(super) struct G<'a, 'r, 'd> {
    pub rw: &'a mut Rewriter<'r, 'd>,
    at: OpId,
    pub index: TypeId,
    pub i1: TypeId,
}

impl<'a, 'r, 'd> G<'a, 'r, 'd> {
    pub fn before(rw: &'a mut Rewriter<'r, 'd>, anchor: OpId) -> Self {
        let index = rw.ctx().intern_type(Type::Index);
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        G { rw, at: anchor, index, i1 }
    }

    pub fn emit(&mut self, spec: OpSpec) -> OpId {
        self.rw.create_before(self.at, spec)
    }

    pub fn val(&mut self, spec: OpSpec) -> ValueId {
        let op = self.emit(spec);
        self.rw.results(op)[0]
    }

    pub fn ty_of(&self, v: ValueId) -> TypeId {
        self.rw.module().value(v).ty
    }

    /// The element type of a tensor or memref value.
    pub fn elem_of(&self, v: ValueId) -> TypeId {
        match self.rw.ctx().get_type(self.ty_of(v).base()) {
            Some(Type::Tensor { elem, .. } | Type::Memref { elem, .. }) => *elem,
            _ => self.ty_of(v),
        }
    }

    pub fn is_float_ty(&self, ty: TypeId) -> bool {
        matches!(self.rw.ctx().get_type(ty.base()), Some(Type::Float(_)))
    }

    pub fn scalar(&mut self, s: Scalar, ty: TypeId) -> ValueId {
        let attr = match s {
            Scalar::I(n) => AttrValue::Int(self.rw.module().intern_int(i128::from(n)), TokenSpanIndex::INVALID),
            Scalar::F(f) => {
                let text = format!("{f:.6}");
                let (whole, frac) = text.split_once('.').unwrap_or((&text, ""));
                let negative = whole.starts_with('-');
                let digits: rug::Integer = format!("{}{frac}", whole.trim_start_matches('-')).parse().unwrap_or_else(|_| rug::Integer::from(0));
                let digits = if negative { -digits } else { digits };
                let real = dark_lang_common::value_store::Real::new(digits, rug::Integer::from(-(frac.len() as i64)), true);
                AttrValue::Real(self.rw.module().buf.value_store.intern_real(real), TokenSpanIndex::INVALID)
            }
        };
        let inner = self.rw.ctx().intern_attr(attr);
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        self.val(OpSpec::new("arith.constant").result(ty).attr("value", typed))
    }

    pub fn c(&mut self, n: i64) -> ValueId {
        self.scalar(Scalar::I(n), self.index)
    }

    /// The zero and the one of an element type.
    pub fn zero_one(&mut self, elem: TypeId) -> (ValueId, ValueId) {
        if self.is_float_ty(elem) {
            (self.scalar(Scalar::F(0.0), elem), self.scalar(Scalar::F(1.0), elem))
        } else {
            (self.scalar(Scalar::I(0), elem), self.scalar(Scalar::I(1), elem))
        }
    }

    pub fn bin(&mut self, name: &'static str, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.ty_of(a);
        self.val(OpSpec::new(name).operands(&[a, b]).result(ty))
    }

    pub fn add(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.bin("arith.addi", a, b)
    }

    pub fn sub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.bin("arith.subi", a, b)
    }

    pub fn mul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.bin("arith.muli", a, b)
    }

    pub fn divu(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.bin("arith.divui", a, b)
    }

    pub fn remu(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.bin("arith.remui", a, b)
    }

    fn predicate(&mut self, p: &str) -> AttrId {
        let s = self.rw.module().intern_string(p);
        self.rw.ctx().intern_attr(AttrValue::Str(s, TokenSpanIndex::INVALID))
    }

    pub fn cmp(&mut self, p: &str, a: ValueId, b: ValueId) -> ValueId {
        let p = self.predicate(p);
        let i1 = self.i1;
        self.val(OpSpec::new("arith.cmpi").operands(&[a, b]).result(i1).attr("predicate", p))
    }

    /// `a != b` for any element type.
    pub fn differs(&mut self, a: ValueId, b: ValueId) -> ValueId {
        if self.is_float_ty(self.elem_of(a)) {
            let p = self.predicate("une");
            let i1 = self.i1;
            self.val(OpSpec::new("arith.cmpf").operands(&[a, b]).result(i1).attr("predicate", p))
        } else {
            self.cmp("ne", a, b)
        }
    }

    pub fn and(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.bin("arith.andi", a, b)
    }

    pub fn or(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.bin("arith.ori", a, b)
    }

    pub fn select(&mut self, c: ValueId, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.ty_of(a);
        self.val(OpSpec::new("arith.select").operands(&[c, a, b]).result(ty))
    }

    /// `1` or `0` (an index) for a condition.
    pub fn flag(&mut self, cond: ValueId) -> ValueId {
        let (one, zero) = (self.c(1), self.c(0));
        self.select(cond, one, zero)
    }

    /// An integer of another width, or the index, as an index; an index as the integer type `to`.
    pub fn cast(&mut self, v: ValueId, to: TypeId) -> ValueId {
        if self.ty_of(v) == to {
            return v;
        }
        self.val(OpSpec::new("arith.index_cast").operand(v).result(to))
    }

    pub fn memref_ty(&self, elem: TypeId) -> TypeId {
        self.rw.ctx().intern_type(Type::Memref { elem, dims: smallvec![Dim::Dynamic], attrs: AttrId::INVALID })
    }

    pub fn load(&mut self, m: ValueId, at: &[ValueId]) -> ValueId {
        let elem = self.elem_of(m);
        let mut ops = vec![m];
        ops.extend(at);
        self.val(OpSpec::new("memref.load").operands(&ops).result(elem))
    }

    pub fn store(&mut self, v: ValueId, m: ValueId, at: &[ValueId]) {
        let mut ops = vec![v, m];
        ops.extend(at);
        self.emit(OpSpec::new("memref.store").operands(&ops));
    }

    pub fn alloc(&mut self, elem: TypeId, n: ValueId) -> ValueId {
        let ty = self.memref_ty(elem);
        self.val(OpSpec::new("memref.alloc").operand(n).result(ty))
    }

    /// A buffer of `n` elements, every one `fill`.
    pub fn alloc_filled(&mut self, elem: TypeId, n: ValueId, fill: ValueId) -> ValueId {
        let m = self.alloc(elem, n);
        let (zero, one) = (self.c(0), self.c(1));
        self.forloop(zero, n, one, &[], |g, i, _| {
            g.store(fill, m, &[i]);
            Vec::new()
        });
        m
    }

    pub fn free(&mut self, m: ValueId) {
        self.emit(OpSpec::new("memref.dealloc").operand(m));
    }

    pub fn mdim(&mut self, m: ValueId, d: usize) -> ValueId {
        let at = self.c(d as i64);
        let index = self.index;
        self.val(OpSpec::new("memref.dim").operands(&[m, at]).result(index))
    }

    pub fn alloc_zero(&mut self, elem: TypeId, n: ValueId) -> ValueId {
        let (zero, _) = self.zero_one(elem);
        self.alloc_filled(elem, n, zero)
    }

    pub fn extract(&mut self, t: ValueId, at: &[ValueId]) -> ValueId {
        let elem = self.elem_of(t);
        let mut ops = vec![t];
        ops.extend(at);
        self.val(OpSpec::new("tensor.extract").operands(&ops).result(elem))
    }

    pub fn insert(&mut self, v: ValueId, t: ValueId, at: &[ValueId]) -> ValueId {
        let ty = self.ty_of(t);
        let mut ops = vec![v, t];
        ops.extend(at);
        self.val(OpSpec::new("tensor.insert").operands(&ops).result(ty))
    }

    pub fn dim(&mut self, t: ValueId, d: usize) -> ValueId {
        let at = self.c(d as i64);
        let index = self.index;
        self.val(OpSpec::new("tensor.dim").operands(&[t, at]).result(index))
    }

    /// `for iv in lb..ub step`, carrying `inits`; `body` gets the induction variable and the carried values and gives the next ones.
    pub fn forloop(&mut self, lb: ValueId, ub: ValueId, step: ValueId, inits: &[ValueId], body: impl FnOnce(&mut Self, ValueId, &[ValueId]) -> Vec<ValueId>) -> Vec<ValueId> {
        let types: Vec<TypeId> = inits.iter().map(|&v| self.ty_of(v)).collect();
        let mut all = vec![lb, ub, step];
        all.extend(inits);
        let mut spec = OpSpec::new("scf.for").operands(&all);
        for &t in &types {
            spec = spec.result(t);
        }
        let op = self.emit(spec);
        let mut arg_types = vec![self.index];
        arg_types.extend(&types);
        let (_, block) = self.rw.create_region(op, &arg_types);
        let args = self.rw.block_args(block);
        let end = self.rw.create_at_end(block, OpSpec::new("scf.yield"));
        let saved = self.at;
        self.at = end;
        let out = body(self, args[0], &args[1..]);
        self.at = saved;
        self.rw.modify(end, |m| m.set_operands(&out));
        self.rw.results(op).to_vec()
    }

    /// The op the code being made goes before (inside a loop body, its `scf.yield`).
    pub fn anchor(&self) -> OpId {
        self.at
    }

    /// `for iv in 0..n`.
    pub fn count(&mut self, n: ValueId, inits: &[ValueId], body: impl FnOnce(&mut Self, ValueId, &[ValueId]) -> Vec<ValueId>) -> Vec<ValueId> {
        let (zero, one) = (self.c(0), self.c(1));
        self.forloop(zero, n, one, inits, body)
    }

    /// The product of some indices.
    pub fn product(&mut self, vs: &[ValueId]) -> ValueId {
        let mut acc = self.c(1);
        for &v in vs {
            acc = self.mul(acc, v);
        }
        acc
    }

    /// The coordinates a linear position stands for in a row-major shape.
    pub fn delinearize(&mut self, t: ValueId, shape: &[ValueId]) -> Vec<ValueId> {
        let mut rest = t;
        let mut out = vec![t; shape.len()];
        for d in (0..shape.len()).rev() {
            out[d] = self.remu(rest, shape[d]);
            rest = self.divu(rest, shape[d]);
        }
        out
    }
}

// ---- what a tensor type says ----

/// The facts about a sparse tensor value: its encoding, the sizes of its dimensions and its element.
#[derive(Clone)]
pub(super) struct Info {
    pub enc: Encoding,
    pub dims: Vec<Option<i64>>,
    pub elem: TypeId,
    pub attr: AttrId,
}

/// The type a sparse tensor is carried as: the dimensions and a last one of 2, with the encoding kept (the last step of the lowering takes it off).
pub(super) fn carry_type(g: &G<'_, '_, '_>, info: &Info) -> TypeId {
    let mut dims: smallvec::SmallVec<[Dim; 4]> = info.dims.iter().map(|d| d.map_or(Dim::Dynamic, |n| Dim::Fixed(n as u64))).collect();
    dims.push(Dim::Fixed(2));
    g.rw.ctx().intern_type(Type::Tensor { elem: info.elem, dims: dims.into_iter().collect(), attrs: info.attr })
}

pub(super) fn dense_type(g: &G<'_, '_, '_>, info: &Info) -> TypeId {
    let dims = info.dims.iter().map(|d| d.map_or(Dim::Dynamic, |n| Dim::Fixed(n as u64))).collect();
    g.rw.ctx().intern_type(Type::Tensor { elem: info.elem, dims, attrs: AttrId::INVALID })
}

/// The sizes of the dimensions as indices: the static ones are constants, the others are read from `carry`.
pub(super) fn dim_values(g: &mut G<'_, '_, '_>, carry: ValueId, info: &Info) -> Vec<ValueId> {
    (0..info.dims.len())
        .map(|d| match info.dims[d] {
            Some(n) => g.c(n),
            None => g.dim(carry, d),
        })
        .collect()
}

/// How the coordinate of a dimension is made from the coordinates of the levels.
#[derive(Clone, Copy)]
enum DimSrc {
    Level(usize),
    Block { q: usize, r: usize, k: i64 },
}

pub(super) struct Plan {
    pub enc: Encoding,
    pub elem: TypeId,
    pub dims: Vec<ValueId>,
    pub lvl: Vec<ValueId>,
    src: Vec<DimSrc>,
}

impl Plan {
    pub fn new(g: &mut G<'_, '_, '_>, enc: &Encoding, elem: TypeId, dims: Vec<ValueId>) -> Option<Plan> {
        if dims.len() != enc.dim_rank {
            return None;
        }
        let mut src: Vec<Option<DimSrc>> = vec![None; enc.dim_rank];
        let (mut q, mut r): (Vec<Option<(usize, i64)>>, Vec<Option<usize>>) = (vec![None; enc.dim_rank], vec![None; enc.dim_rank]);
        for (l, e) in enc.map.iter().enumerate() {
            match *e {
                Expr::Dim(i) => src[i] = Some(DimSrc::Level(l)),
                Expr::FloorDiv(i, k) => q[i] = Some((l, k)),
                Expr::Mod(i, _) => r[i] = Some(l),
            }
        }
        for d in 0..enc.dim_rank {
            if src[d].is_none() {
                let ((ql, k), rl) = (q[d]?, r[d]?);
                src[d] = Some(DimSrc::Block { q: ql, r: rl, k });
            }
        }
        let mut lvl = Vec::new();
        for e in &enc.map {
            lvl.push(match *e {
                Expr::Dim(i) => dims[i],
                Expr::FloorDiv(i, k) => {
                    let (add, kk) = (g.c(k - 1), g.c(k));
                    let up = g.add(dims[i], add);
                    g.divu(up, kk)
                }
                Expr::Mod(_, k) => g.c(k),
            });
        }
        Some(Plan { enc: enc.clone(), elem, dims, lvl, src: src.into_iter().map(|s| s.unwrap()).collect() })
    }

    /// The dimension coordinates of the element at some level coordinates.
    pub fn to_dim(&self, g: &mut G<'_, '_, '_>, lc: &[ValueId]) -> Vec<ValueId> {
        self.src
            .iter()
            .map(|s| match *s {
                DimSrc::Level(l) => lc[l],
                DimSrc::Block { q, r, k } => {
                    let kk = g.c(k);
                    let base = g.mul(lc[q], kk);
                    g.add(base, lc[r])
                }
            })
            .collect()
    }

    /// The level coordinates of the element at some dimension coordinates.
    pub fn to_level(&self, g: &mut G<'_, '_, '_>, dc: &[ValueId]) -> Vec<ValueId> {
        self.enc
            .map
            .iter()
            .map(|e| match *e {
                Expr::Dim(i) => dc[i],
                Expr::FloorDiv(i, k) => {
                    let kk = g.c(k);
                    g.divu(dc[i], kk)
                }
                Expr::Mod(i, k) => {
                    let kk = g.c(k);
                    g.remu(dc[i], kk)
                }
            })
            .collect()
    }

    /// Whether dimension coordinates are inside the tensor (the padding of a block is not).
    pub fn inside(&self, g: &mut G<'_, '_, '_>, dc: &[ValueId]) -> ValueId {
        let mut all: Option<ValueId> = None;
        for (c, size) in dc.iter().zip(&self.dims) {
            let below = g.cmp("ult", *c, *size);
            all = Some(match all {
                None => below,
                Some(a) => g.and(a, below),
            });
        }
        all.expect("a tensor has a dimension")
    }

    /// The coordinates, or zero where they are out of the tensor, so that they can always be read.
    pub fn clamped(&self, g: &mut G<'_, '_, '_>, dc: &[ValueId], inside: ValueId) -> Vec<ValueId> {
        let zero = g.c(0);
        dc.iter().map(|&c| g.select(inside, c, zero)).collect()
    }

    pub fn total(&self, g: &mut G<'_, '_, '_>) -> ValueId {
        g.product(&self.lvl.clone())
    }
}

pub(super) fn with_channel(g: &mut G<'_, '_, '_>, at: &[ValueId], channel: i64) -> Vec<ValueId> {
    let mut v = at.to_vec();
    v.push(g.c(channel));
    v
}

/// A carried tensor with nothing stored.
pub(super) fn empty_carry(g: &mut G<'_, '_, '_>, info: &Info, dims: &[ValueId]) -> ValueId {
    let ty = carry_type(g, info);
    let (zero, _) = g.zero_one(info.elem);
    let mut ops = vec![zero];
    for (d, v) in info.dims.iter().zip(dims) {
        if d.is_none() {
            ops.push(*v);
        }
    }
    g.val(OpSpec::new("tensor.splat").operands(&ops).result(ty))
}

/// The carried tensor of a dense one: every element that is not zero is stored.
pub(super) fn carry_of_dense(g: &mut G<'_, '_, '_>, dense: ValueId, info: &Info) -> ValueId {
    let dims = dim_values(g, dense, info);
    let init = empty_carry(g, info, &dims);
    let total = g.product(&dims);
    let (zero, one) = g.zero_one(info.elem);
    let out = g.count(total, &[init], |g, t, st| {
        let at = g.delinearize(t, &dims);
        let v = g.extract(dense, &at);
        let m = g.differs(v, zero);
        let mark = g.select(m, one, zero);
        let (c0, c1) = (with_channel(g, &at, 0), with_channel(g, &at, 1));
        let a = g.insert(v, st[0], &c0);
        vec![g.insert(mark, a, &c1)]
    });
    out[0]
}

/// `carry` with the element at the dimension coordinates `dc` stored with value `v`; nothing when `dc` is outside the tensor (the padding of a block).
pub(super) fn put(g: &mut G<'_, '_, '_>, plan: &Plan, carry: ValueId, dc: &[ValueId], v: ValueId) -> ValueId {
    let inside = plan.inside(g, dc);
    let safe = plan.clamped(g, dc, inside);
    let (c0, c1) = (with_channel(g, &safe, 0), with_channel(g, &safe, 1));
    let (old_v, old_m) = (g.extract(carry, &c0), g.extract(carry, &c1));
    let (_, one) = g.zero_one(plan.elem);
    let v = g.select(inside, v, old_v);
    let m = g.select(inside, one, old_m);
    let a = g.insert(v, carry, &c0);
    g.insert(m, a, &c1)
}

/// The elements of a carried tensor in a carried tensor of another type (another encoding, or sizes known where they were not).
pub(super) fn copy_carry(g: &mut G<'_, '_, '_>, src: ValueId, from: &Info, to: &Info) -> ValueId {
    let dims = dim_values(g, src, from);
    let init = empty_carry(g, to, &dims);
    let total = g.product(&dims);
    let out = g.count(total, &[init], |g, t, st| {
        let at = g.delinearize(t, &dims);
        let (c0, c1) = (with_channel(g, &at, 0), with_channel(g, &at, 1));
        let (v, m) = (g.extract(src, &c0), g.extract(src, &c1));
        let a = g.insert(v, st[0], &c0);
        vec![g.insert(m, a, &c1)]
    });
    out[0]
}

/// The dense tensor of a carried one: zero where nothing is stored.
pub(super) fn dense_of_carry(g: &mut G<'_, '_, '_>, carry: ValueId, info: &Info) -> ValueId {
    let dims = dim_values(g, carry, info);
    let ty = dense_type(g, info);
    let sizes: Vec<ValueId> = info.dims.iter().zip(&dims).filter(|(d, _)| d.is_none()).map(|(_, v)| *v).collect();
    let init = g.val(OpSpec::new("tensor.empty").operands(&sizes).result(ty));
    let total = g.product(&dims);
    let out = g.count(total, &[init], |g, t, st| {
        let at = g.delinearize(t, &dims);
        let c0 = with_channel(g, &at, 0);
        let v = g.extract(carry, &c0);
        vec![g.insert(v, st[0], &at)]
    });
    out[0]
}

// ---- storage ----

/// An array of the storage: a buffer, and how many of its elements are used.
#[derive(Clone, Copy)]
pub(super) struct Arr {
    pub buf: ValueId,
    pub len: ValueId,
}

/// The storage of a sparse tensor.
pub(super) struct Packed {
    pub pos: Vec<Option<Arr>>,
    pub crd: Vec<Option<Arr>>,
    pub vals: Option<Arr>,
}

/// The storage the encoding says, made from a carried tensor, up to level `upto` (and the values when that is the last one). `None` for a level format that
/// is not made here (`structured[n, m]`).
pub(super) fn pack(g: &mut G<'_, '_, '_>, carry: ValueId, plan: &Plan, upto: usize) -> Option<Packed> {
    let enc = plan.enc.clone();
    let levels = enc.levels.len();
    if enc.levels[..=upto].iter().any(|l| matches!(l.format, Format::Structured { .. })) {
        return None;
    }
    let index = g.index;
    let total = plan.total(g);
    // the entries stored, in the order of the levels: their level coordinates and values
    let lcrd: Vec<ValueId> = (0..levels).map(|_| g.alloc(index, total)).collect();
    let evals = g.alloc(plan.elem, total);
    let zero = g.c(0);
    let counted = g.count(total, &[zero], |g, t, st| {
        let lc = g.delinearize(t, &plan.lvl);
        let dc = plan.to_dim(g, &lc);
        let inside = plan.inside(g, &dc);
        let safe = plan.clamped(g, &dc, inside);
        let (c0, c1) = (with_channel(g, &safe, 0), with_channel(g, &safe, 1));
        let v = g.extract(carry, &c0);
        let mark = g.extract(carry, &c1);
        let (z, _) = g.zero_one(plan.elem);
        let marked = g.differs(mark, z);
        let here = g.and(inside, marked);
        for l in 0..levels {
            g.store(lc[l], lcrd[l], &[st[0]]);
        }
        g.store(v, evals, &[st[0]]);
        let step = g.flag(here);
        vec![g.add(st[0], step)]
    });
    let n = counted[0];
    let one = g.c(1);
    let par = g.alloc_zero(index, n);
    let mut nprev = one;
    let mut out = Packed { pos: vec![None; levels], crd: vec![None; levels], vals: None };
    for l in 0..=upto {
        let level = enc.levels[l];
        match level.format {
            Format::Dense => {
                let size = plan.lvl[l];
                g.count(n, &[], |g, e, _| {
                    let p = g.load(par, &[e]);
                    let c = g.load(lcrd[l], &[e]);
                    let base = g.mul(p, size);
                    let next = g.add(base, c);
                    g.store(next, par, &[e]);
                    Vec::new()
                });
                nprev = g.mul(nprev, size);
            }
            Format::Compressed | Format::LooseCompressed => {
                let crd = g.alloc(index, n);
                let np1 = g.add(nprev, one);
                let cnt = g.alloc_zero(index, np1);
                let unique = level.unique;
                let init = [zero, nprev, nprev];
                let res = g.count(n, &init, |g, e, st| {
                    let p = g.load(par, &[e]);
                    let c = g.load(lcrd[l], &[e]);
                    let fresh = if unique {
                        let a = g.cmp("ne", p, st[1]);
                        let b = g.cmp("ne", c, st[2]);
                        g.or(a, b)
                    } else {
                        g.cmp("eq", p, p)
                    };
                    let f = g.flag(fresh);
                    let count = g.add(st[0], f);
                    let one = g.c(1);
                    let node = g.sub(count, one);
                    g.store(c, crd, &[node]);
                    let at = g.add(p, one);
                    let old = g.load(cnt, &[at]);
                    let new = g.add(old, f);
                    g.store(new, cnt, &[at]);
                    g.store(node, par, &[e]);
                    vec![count, p, c]
                });
                let nl = res[0];
                // the positions: the running sum of the number of nodes each parent has
                let sums = g.forloop(one, np1, one, &[zero], |g, i, st| {
                    let here = g.load(cnt, &[i]);
                    let sum = g.add(st[0], here);
                    g.store(sum, cnt, &[i]);
                    vec![sum]
                });
                let _ = sums;
                if level.format == Format::Compressed {
                    out.pos[l] = Some(Arr { buf: cnt, len: np1 });
                } else {
                    let two = g.c(2);
                    let len = g.mul(nprev, two);
                    let both = g.alloc(index, len);
                    g.count(nprev, &[], |g, p, _| {
                        let lo = g.load(cnt, &[p]);
                        let one = g.c(1);
                        let at = g.add(p, one);
                        let hi = g.load(cnt, &[at]);
                        let two = g.c(2);
                        let first = g.mul(p, two);
                        let second = g.add(first, one);
                        g.store(lo, both, &[first]);
                        g.store(hi, both, &[second]);
                        Vec::new()
                    });
                    g.free(cnt);
                    out.pos[l] = Some(Arr { buf: both, len });
                }
                out.crd[l] = Some(Arr { buf: crd, len: nl });
                nprev = nl;
            }
            Format::Singleton => {
                let crd = g.alloc_zero(index, nprev);
                g.count(n, &[], |g, e, _| {
                    let p = g.load(par, &[e]);
                    let c = g.load(lcrd[l], &[e]);
                    g.store(c, crd, &[p]);
                    Vec::new()
                });
                out.crd[l] = Some(Arr { buf: crd, len: nprev });
            }
            Format::Structured { .. } => return None,
        }
    }
    if upto + 1 == levels {
        let vals = g.alloc_zero(plan.elem, nprev);
        g.count(n, &[], |g, e, _| {
            let p = g.load(par, &[e]);
            let v = g.load(evals, &[e]);
            g.store(v, vals, &[p]);
            Vec::new()
        });
        out.vals = Some(Arr { buf: vals, len: nprev });
    }
    for &b in &lcrd {
        g.free(b);
    }
    g.free(evals);
    g.free(par);
    Some(out)
}

/// Where an array of the storage is read from: a buffer, or a tensor given to `assemble` (whose coordinates of a COO region are one array of `width` per entry).
#[derive(Clone, Copy)]
pub(super) enum Src {
    Buf(ValueId),
    Tensor { t: ValueId, width: usize, col: usize },
}

impl Src {
    /// The element at `i`, as an index when `as_index` (the arrays of positions and coordinates are of some integer type).
    pub fn load(&self, g: &mut G<'_, '_, '_>, i: ValueId, as_index: bool) -> ValueId {
        let v = match *self {
            Src::Buf(m) => g.load(m, &[i]),
            Src::Tensor { t, width, col } => {
                let rank = match g.rw.ctx().get_type(g.ty_of(t).base()) {
                    Some(Type::Tensor { dims, .. }) => dims.len(),
                    _ => 1,
                };
                if rank == 2 && width > 0 {
                    let c = g.c(col as i64);
                    g.extract(t, &[i, c])
                } else {
                    g.extract(t, &[i])
                }
            }
        };
        if as_index {
            let index = g.index;
            g.cast(v, index)
        } else {
            v
        }
    }
}

/// The arrays of a storage, as `walk` reads them.
pub(super) struct Arrays {
    pub pos: Vec<Option<Src>>,
    pub crd: Vec<Option<Src>>,
    pub vals: Src,
}

impl Packed {
    /// Frees the arrays, when what they gave has been used.
    pub fn free(&self, g: &mut G<'_, '_, '_>) {
        for a in self.pos.iter().chain(&self.crd).flatten().chain(self.vals.iter()) {
            g.free(a.buf);
        }
    }

    pub fn arrays(&self) -> Option<Arrays> {
        Some(Arrays {
            pos: self.pos.iter().map(|p| p.map(|a| Src::Buf(a.buf))).collect(),
            crd: self.crd.iter().map(|p| p.map(|a| Src::Buf(a.buf))).collect(),
            vals: Src::Buf(self.vals?.buf),
        })
    }
}

/// What a leaf gets: the level coordinates of the entry, its node (the index of its value), and the carried state.
pub(super) type Leaf<'a, 'g, 'r, 'd> = &'a mut dyn FnMut(&mut G<'g, 'r, 'd>, &[ValueId], ValueId, Vec<ValueId>) -> Vec<ValueId>;

/// Visits every stored entry in the order of the storage, as loops over the levels; `leaf` is called once, at the innermost.
pub(super) fn walk<'g, 'r, 'd>(g: &mut G<'g, 'r, 'd>, plan: &Plan, arrays: &Arrays, state: Vec<ValueId>, leaf: Leaf<'_, 'g, 'r, 'd>) -> Vec<ValueId> {
    let mut coords = Vec::new();
    let root = g.c(0);
    walk_level(g, plan, arrays, 0, root, &mut coords, state, leaf)
}

#[allow(clippy::too_many_arguments)]
fn walk_level<'g, 'r, 'd>(g: &mut G<'g, 'r, 'd>, plan: &Plan, arrays: &Arrays, l: usize, node: ValueId, coords: &mut Vec<ValueId>, state: Vec<ValueId>, leaf: Leaf<'_, 'g, 'r, 'd>) -> Vec<ValueId> {
    if l == plan.enc.levels.len() {
        return leaf(g, coords, node, state);
    }
    let one = g.c(1);
    match plan.enc.levels[l].format {
        Format::Dense => {
            let size = plan.lvl[l];
            g.count(size, &state, |g, c, st| {
                let base = g.mul(node, size);
                let next = g.add(base, c);
                coords.push(c);
                let r = walk_level(g, plan, arrays, l + 1, next, coords, st.to_vec(), leaf);
                coords.pop();
                r
            })
        }
        Format::Compressed | Format::LooseCompressed => {
            let loose = plan.enc.levels[l].format == Format::LooseCompressed;
            let pos = arrays.pos[l].expect("a compressed level has positions");
            let crd = arrays.crd[l].expect("a compressed level has coordinates");
            let (lo, hi) = if loose {
                let two = g.c(2);
                let first = g.mul(node, two);
                let second = g.add(first, one);
                (pos.load(g, first, true), pos.load(g, second, true))
            } else {
                let next = g.add(node, one);
                (pos.load(g, node, true), pos.load(g, next, true))
            };
            g.forloop(lo, hi, one, &state, |g, p, st| {
                let c = crd.load(g, p, true);
                coords.push(c);
                let r = walk_level(g, plan, arrays, l + 1, p, coords, st.to_vec(), leaf);
                coords.pop();
                r
            })
        }
        Format::Singleton => {
            let crd = arrays.crd[l].expect("a singleton level has coordinates");
            let c = crd.load(g, node, true);
            coords.push(c);
            let r = walk_level(g, plan, arrays, l + 1, node, coords, state, leaf);
            coords.pop();
            r
        }
        Format::Structured { .. } => unreachable!("not made"),
    }
}

/// A buffer of exactly `len` elements holding the first of `a`, as the element type `elem` (positions and coordinates are indices here).
pub(super) fn exact(g: &mut G<'_, '_, '_>, a: Arr, elem: TypeId) -> ValueId {
    let out = g.alloc(elem, a.len);
    g.count(a.len, &[], |g, i, _| {
        let v = g.load(a.buf, &[i]);
        let v = if g.ty_of(v) == elem { v } else { g.cast(v, elem) };
        g.store(v, out, &[i]);
        Vec::new()
    });
    out
}
