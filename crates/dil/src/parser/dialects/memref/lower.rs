//! `memref` to `ptr`: the layout arithmetic is done here once, so a front end writes `memref`.
//!
//! ```text
//! %v = memref.load %m[%i, %j] : memref<4x8xf32>
//!   => %b = ptr.from_memref %m : memref<4x8xf32> to ptr
//!      %n = (%i * 8) + %j                          (row major; a `?` is a `memref.dim`)
//!      %p = ptr.offset %b, %n : f32
//!      %v = ptr.load %p : f32
//!
//! %m = memref.alloc(%n) : memref<?x4xf32>
//!   => %p = func.call @alloc(%bytes) : (index) -> ptr
//!      %m = ptr.to_memref %p, %n : ptr to memref<?x4xf32>
//!
//! memref.dealloc %m   => func.call @free(%p)
//! memref.copy %a, %b  => func.call @memcpy(%dst, %src, %bytes)
//! ```
//!
//! `@alloc : (index) -> ptr`, `@free : (ptr) -> ()` and `@memcpy : (ptr, ptr, index) -> ()` are
//! symbols the program declares: which allocator backs a `memref` is its choice, not the IR's.
//! `alloca`, `dim` and `cast` are left to a backend (see `backend_ops`). A memref with a layout, or
//! an element whose size is not known here, is left as it is.

use dark_lang_common::index::Index;
use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, FloatKind, Type},
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("memref.load").named("memref-load-to-ptr").run(lower_load);
    set.on("memref.store").named("memref-store-to-ptr").run(lower_store);
    set.on("memref.alloc").named("memref-alloc-to-ptr").run(lower_alloc);
    set.on("memref.dealloc").named("memref-dealloc-to-ptr").run(lower_dealloc);
    set.on("memref.copy").named("memref-copy-to-ptr").run(lower_copy);
}

/// A memref without a layout: its element, dimensions.
struct Shape {
    elem: TypeId,
    dims: Vec<Dim>,
}

fn shape_of(rw: &Rewriter<'_, '_>, value: ValueId) -> Option<Shape> {
    let ty = rw.module().value(value).ty;
    match rw.ctx().get_type(ty) {
        Some(Type::Memref { elem, dims, attrs }) if !Index::is_valid(attrs) => {
            Some(Shape { elem: elem.clone(), dims: dims.to_vec() })
        }
        _ => None,
    }
}

/// The bytes one value of `ty` takes in memory.
fn bytes_of(rw: &Rewriter<'_, '_>, ty: TypeId) -> Option<i64> {
    let word = i64::from(rw.module().target.pointer_width() / 8);
    match rw.ctx().get_type(ty)?.clone() {
        Type::Integer(n) if (1..=128).contains(&n) => Some(i64::from(n.div_ceil(8).next_power_of_two())),
        Type::Float(FloatKind::F16 | FloatKind::BF16) => Some(2),
        Type::Float(FloatKind::F32) => Some(4),
        Type::Float(FloatKind::F64) => Some(8),
        Type::Index | Type::Ptr => Some(word),
        _ => None,
    }
}

fn operands(rw: &Rewriter<'_, '_>, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

/// Makes the ops of one lowering before `anchor`, remembering the constants it made.
struct Emit<'a, 'e, 'd> {
    rw: &'a mut Rewriter<'e, 'd>,
    anchor: OpId,
    index: TypeId,
    ptr: TypeId,
    constants: Vec<(i64, ValueId)>,
}

impl<'a, 'e, 'd> Emit<'a, 'e, 'd> {
    fn new(rw: &'a mut Rewriter<'e, 'd>, anchor: OpId) -> Self {
        let index = rw.ctx().intern_type(Type::Index);
        let ptr = rw.ctx().intern_type(Type::Ptr);
        Emit { rw, anchor, index, ptr, constants: Vec::new() }
    }

    fn constant(&mut self, n: i64) -> ValueId {
        if let Some(&(_, v)) = self.constants.iter().find(|(c, _)| *c == n) {
            return v;
        }
        let id = self.rw.module().intern_int(i128::from(n));
        let inner = self.rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: self.index, span: TokenSpanIndex::INVALID });
        let made = self.rw.create_before(self.anchor, OpSpec::new("arith.constant").result(self.index).attr("value", typed));
        let value = self.rw.results(made)[0];
        self.constants.push((n, value));
        value
    }

    fn binary(&mut self, name: &'static str, lhs: ValueId, rhs: ValueId) -> ValueId {
        let made = self.rw.create_before(self.anchor, OpSpec::new(name).operands(&[lhs, rhs]).result(self.index));
        self.rw.results(made)[0]
    }

    fn make(&mut self, spec: OpSpec) -> ValueId {
        let made = self.rw.create_before(self.anchor, spec);
        self.rw.results(made)[0]
    }

    /// The size of dimension `k` of `memref`.
    fn extent(&mut self, memref: ValueId, shape: &Shape, k: usize) -> Option<ValueId> {
        match shape.dims[k] {
            Dim::Fixed(n) => Some(self.constant(i64::try_from(n).ok()?)),
            Dim::Dynamic => {
                let at = self.constant(i64::try_from(k).ok()?);
                Some(self.make(OpSpec::new("memref.dim").operands(&[memref, at]).result(self.index)))
            }
            Dim::Param(_) => None,
        }
    }

    /// The address of the first element.
    fn base(&mut self, memref: ValueId) -> ValueId {
        let spec = OpSpec::new("ptr.from_memref").operand(memref).result(self.ptr);
        self.make(spec)
    }

    /// The address of the element at `indices`, row major.
    fn element(&mut self, memref: ValueId, shape: &Shape, indices: &[ValueId]) -> Option<ValueId> {
        let base = self.base(memref);
        let Some((&first, rest)) = indices.split_first() else {
            return Some(base);
        };
        let mut linear = first;
        for (k, &i) in rest.iter().enumerate() {
            let extent = self.extent(memref, shape, k + 1)?;
            let scaled = self.binary("arith.muli", linear, extent);
            linear = self.binary("arith.addi", scaled, i);
        }
        let elem = self.rw.ctx().intern_attr(AttrValue::Type(shape.elem, TokenSpanIndex::INVALID));
        Some(self.make(OpSpec::new("ptr.offset").operands(&[base, linear]).result(self.ptr).attr("elem", elem)))
    }

    /// The number of bytes of the whole buffer.
    fn total_bytes(&mut self, memref: ValueId, shape: &Shape, elem_bytes: i64) -> Option<ValueId> {
        let mut total = self.constant(elem_bytes);
        for k in 0..shape.dims.len() {
            let extent = self.extent(memref, shape, k)?;
            total = self.binary("arith.muli", total, extent);
        }
        Some(total)
    }

    fn call(&mut self, callee: &str, args: &[ValueId], result: Option<TypeId>) -> OpId {
        let name = self.rw.module().intern_ident(callee);
        let sym = self.rw.ctx().intern_attr(AttrValue::SymbolRef(smallvec![name], TokenSpanIndex::INVALID));
        let mut spec = OpSpec::new("func.call").operands(args).attr("callee", sym);
        if let Some(ty) = result {
            spec = spec.result(ty);
        }
        self.rw.create_before(self.anchor, spec)
    }
}

fn lower_load(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&m, indices) = given.split_first()?;
    let shape = shape_of(rw, m)?;
    if indices.len() != shape.dims.len() || rw.results(op).len() != 1 {
        return None;
    }
    let result = rw.module().value(rw.results(op)[0]).ty;
    let mut emit = Emit::new(rw, op);
    let at = emit.element(m, &shape, indices)?;
    rw.replace_with(op, OpSpec::new("ptr.load").operand(at).result(result))
}

fn lower_store(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let [value, m, indices @ ..] = given.as_slice() else { return None };
    let shape = shape_of(rw, *m)?;
    if indices.len() != shape.dims.len() {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let at = emit.element(*m, &shape, indices)?;
    rw.replace_with(op, OpSpec::new("ptr.store").operands(&[*value, at]))
}

fn lower_alloc(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let sizes = operands(rw, op);
    let [result] = rw.results(op)[..] else { return None };
    let ty = rw.module().value(result).ty;
    let Some(Type::Memref { elem, dims, attrs }) = rw.ctx().get_type(ty).cloned() else { return None };
    if Index::is_valid(&attrs) {
        return None;
    }
    let elem_bytes = bytes_of(rw, elem)?;
    // the size of each dimension: a literal, or the next operand
    let mut dynamic = sizes.iter().copied();
    let mut emit = Emit::new(rw, op);
    let mut total = emit.constant(elem_bytes);
    for d in &dims {
        let extent = match d {
            Dim::Fixed(n) => emit.constant(i64::try_from(*n).ok()?),
            Dim::Dynamic => dynamic.next()?,
            Dim::Param(_) => return None,
        };
        total = emit.binary("arith.muli", total, extent);
    }
    let (ptr, index) = (emit.ptr, emit.index);
    let call = emit.call("alloc", &[total], Some(ptr));
    let address = emit.rw.results(call)[0];
    let _ = index;
    let mut args = vec![address];
    args.extend(sizes);
    rw.replace_with(op, OpSpec::new("ptr.to_memref").operands(&args).result(ty))
}

fn lower_dealloc(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else { return None };
    shape_of(rw, m)?;
    let mut emit = Emit::new(rw, op);
    let base = emit.base(m);
    emit.call("free", &[base], None);
    rw.erase(op)
}

fn lower_copy(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [src, dst] = operands(rw, op)[..] else { return None };
    let (from, to) = (shape_of(rw, src)?, shape_of(rw, dst)?);
    if from.elem != to.elem || from.dims.len() != to.dims.len() {
        return None;
    }
    let elem_bytes = bytes_of(rw, from.elem)?;
    let mut emit = Emit::new(rw, op);
    let bytes = emit.total_bytes(src, &from, elem_bytes)?;
    let (s, d) = (emit.base(src), emit.base(dst));
    emit.call("memcpy", &[d, s, bytes], None);
    rw.erase(op)
}

