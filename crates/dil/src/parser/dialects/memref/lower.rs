//! `memref` to `ptr`, the way MLIR does it: a `memref` becomes a descriptor, and the ops that use
//! one work on its fields.
//!
//! ```text
//! memref<?x4xf32>  =>  struct<alloc: ptr, aligned: ptr, offset: index,
//!                             size0: index, size1: index, stride0: index, stride1: index>
//! ```
//!
//! The descriptor depends on the rank only, so `memref.cast` is the same descriptor. A `memref` that
//! is made or read by the ops below is bridged with `memref.descriptor` / `memref.from_descriptor`
//! (MLIR's unrealized casts) until the type conversion (`convert-memref-types`) gives every
//! `memref` value the descriptor type and the bridges vanish.
//!
//! ```text
//! %v = memref.load %m[%i, %j] : memref<4x8xf32>
//!   => %d = memref.descriptor %m     %a = struct.extract %d, aligned
//!      %n = %i * stride0 + %j * stride1      (a static stride is a constant, a `?` one is read)
//!      %p = ptr.offset %a, %n : f32          %v = ptr.load %p : f32
//!
//! %m = memref.alloc(%n) : memref<?xi32>
//!   => %p = func.call @alloc(%bytes)  %d = struct.make %p, %p, 0, %n, 1  %m = memref.from_descriptor %d
//! memref.dealloc %m   => func.call @free(alloc field)
//! memref.copy %a, %b  => func.call @memcpy(dst aligned, src aligned, %bytes)
//! memref.alloca       => ptr.alloca %bytes, then the same descriptor
//! memref.dim %m, 0    => a constant, or the size field
//! ptr.from_memref     => the aligned field        ptr.to_memref %p, … => a descriptor round %p
//! ```
//!
//! `@alloc : (index) -> ptr`, `@free : (ptr) -> ()` and `@memcpy : (ptr, ptr, index) -> ()` are
//! symbols the program declares: which allocator backs a `memref` is its choice, not the IR's.
//! A memref with a layout, an unranked one, an element whose size is not known here, or a `dim`
//! with an index that is not a constant is left as it is.

use dark_lang_common::index::Index;
use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{AggKind, Dim, Field, FloatKind, Type},
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("memref.load").named("memref-load-to-ptr").run(lower_load);
    set.on("memref.store").named("memref-store-to-ptr").run(lower_store);
    set.on("memref.alloc").named("memref-alloc-to-ptr").run(|rw, op| lower_alloc(rw, op, false));
    set.on("memref.alloca").named("memref-alloca-to-ptr").run(|rw, op| lower_alloc(rw, op, true));
    set.on("memref.dealloc").named("memref-dealloc-to-ptr").run(lower_dealloc);
    set.on("memref.copy").named("memref-copy-to-ptr").run(lower_copy);
    set.on("memref.dim").named("memref-dim-to-ptr").run(lower_dim);
    set.on("memref.cast").named("memref-cast-to-ptr").run(lower_cast);
}

/// The two `ptr` ops that name a `memref`.
pub(crate) fn lower_ptr_bridges(set: &mut PatternSet) {
    set.on("ptr.from_memref").named("ptr-from-memref").run(lower_from_memref);
    set.on("ptr.to_memref").named("ptr-to-memref").run(lower_to_memref);
}

const ALLOC: &str = "alloc";
const ALIGNED: &str = "aligned";
const OFFSET: &str = "offset";

/// The descriptor of a `memref` of `rank` dimensions.
pub(crate) fn descriptor_type(ctx: &Context, module: &Module, rank: usize) -> TypeId {
    let (ptr, index) = (ctx.intern_type(Type::Ptr), ctx.intern_type(Type::Index));
    let field = |name: &str, ty| Field { name: module.intern_string(name), ty };
    let mut fields = smallvec![field(ALLOC, ptr), field(ALIGNED, ptr), field(OFFSET, index)];
    fields.extend((0..rank).map(|k| field(&format!("size{k}"), index)));
    fields.extend((0..rank).map(|k| field(&format!("stride{k}"), index)));
    ctx.intern_type(Type::Aggregate { kind: AggKind::Struct, fields })
}

/// A memref without a layout: its element, dimensions.
struct Shape {
    elem: TypeId,
    dims: Vec<Dim>,
}

fn shape_of_type(rw: &Rewriter<'_, '_>, ty: TypeId) -> Option<Shape> {
    match rw.ctx().get_type(ty) {
        Some(Type::Memref { elem, dims, attrs }) if !Index::is_valid(attrs) && !dims.iter().any(|d| matches!(d, Dim::Param(_))) => {
            Some(Shape { elem: elem.clone(), dims: dims.to_vec() })
        }
        _ => None,
    }
}

fn shape_of(rw: &Rewriter<'_, '_>, value: ValueId) -> Option<Shape> {
    shape_of_type(rw, rw.module().value(value).ty)
}

/// The bytes one value of `ty` takes in memory.
fn bytes_of(rw: &Rewriter<'_, '_>, ty: TypeId) -> Option<i64> {
    let word = i64::from(rw.module().target.pointer_width() / 8);
    match rw.ctx().get_type(ty)?.clone() {
        Type::Integer(n) if (1..=128).contains(&n) => Some(i64::from(n.div_ceil(8).next_power_of_two())),
        Type::Float(FloatKind::F16 | FloatKind::BF16) => Some(2),
        Type::Float(FloatKind::F32) => Some(4),
        Type::Float(FloatKind::F64) => Some(8),
        // a memref in memory is its descriptor: two addresses, the offset, and a size and a stride a dimension
        Type::Memref { dims, .. } => Some(word * (3 + 2 * dims.len() as i64)),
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
    /// The descriptor of each memref read, once.
    descriptors: Vec<(ValueId, ValueId)>,
}

impl<'a, 'e, 'd> Emit<'a, 'e, 'd> {
    fn new(rw: &'a mut Rewriter<'e, 'd>, anchor: OpId) -> Self {
        let index = rw.ctx().intern_type(Type::Index);
        let ptr = rw.ctx().intern_type(Type::Ptr);
        Emit { rw, anchor, index, ptr, constants: Vec::new(), descriptors: Vec::new() }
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

    fn call(&mut self, callee: &str, args: &[ValueId], result: Option<TypeId>) -> OpId {
        let name = self.rw.module().intern_ident(callee);
        let sym = self.rw.ctx().intern_attr(AttrValue::SymbolRef(smallvec![name], TokenSpanIndex::INVALID));
        let mut spec = OpSpec::new("func.call").operands(args).attr("callee", sym);
        if let Some(ty) = result {
            spec = spec.result(ty);
        }
        self.rw.create_before(self.anchor, spec)
    }

    fn descriptor_ty(&self, rank: usize) -> TypeId {
        descriptor_type(self.rw.ctx(), self.rw.module(), rank)
    }

    /// The descriptor of `memref`, as a value of the descriptor type.
    fn descriptor(&mut self, memref: ValueId, rank: usize) -> ValueId {
        if let Some(&(_, d)) = self.descriptors.iter().find(|(m, _)| *m == memref) {
            return d;
        }
        let ty = self.descriptor_ty(rank);
        let d = self.make(OpSpec::new("memref.descriptor").operand(memref).result(ty));
        self.descriptors.push((memref, d));
        d
    }

    fn field(&mut self, descriptor: ValueId, rank: usize, name: &str) -> ValueId {
        let ty = if name == ALLOC || name == ALIGNED { self.ptr } else { self.index };
        let _ = rank;
        let attr = self.rw.ctx().intern_attr(AttrValue::Str(self.rw.module().intern_string(name), TokenSpanIndex::INVALID));
        self.make(OpSpec::new("struct.extract").operand(descriptor).result(ty).attr("field", attr))
    }

    /// The size of dimension `k`: a constant, or the field.
    fn size(&mut self, d: ValueId, shape: &Shape, k: usize) -> Option<ValueId> {
        match shape.dims[k] {
            Dim::Fixed(n) => Some(self.constant(i64::try_from(n).ok()?)),
            Dim::Dynamic => Some(self.field(d, shape.dims.len(), &format!("size{k}"))),
            Dim::Param(_) => None,
        }
    }

    /// The stride of dimension `k`: a constant when every later dimension is fixed, else the field.
    fn stride(&mut self, d: ValueId, shape: &Shape, k: usize) -> Option<ValueId> {
        let mut product: i64 = 1;
        for dim in &shape.dims[k + 1..] {
            match dim {
                Dim::Fixed(n) => product = product.checked_mul(i64::try_from(*n).ok()?)?,
                Dim::Dynamic => return Some(self.field(d, shape.dims.len(), &format!("stride{k}"))),
                Dim::Param(_) => return None,
            }
        }
        Some(self.constant(product))
    }

    /// The address of the element at `indices`: `aligned + Σ index · stride` (the offset of a
    /// memref without a layout is zero).
    fn element(&mut self, memref: ValueId, shape: &Shape, indices: &[ValueId]) -> Option<ValueId> {
        let rank = shape.dims.len();
        let d = self.descriptor(memref, rank);
        let aligned = self.field(d, rank, ALIGNED);
        let mut linear: Option<ValueId> = None;
        for (k, &i) in indices.iter().enumerate() {
            let stride = self.stride(d, shape, k)?;
            let scaled = self.binary("arith.muli", i, stride);
            linear = Some(match linear {
                Some(sum) => self.binary("arith.addi", sum, scaled),
                None => scaled,
            });
        }
        let Some(linear) = linear else { return Some(aligned) };
        let elem = self.rw.ctx().intern_attr(AttrValue::Type(shape.elem, TokenSpanIndex::INVALID));
        Some(self.make(OpSpec::new("ptr.offset").operands(&[aligned, linear]).result(self.ptr).attr("elem", elem)))
    }

    /// The sizes of a memref being made: a constant, or the next of `dynamic`.
    fn sizes_from(&mut self, dims: &[Dim], dynamic: &mut impl Iterator<Item = ValueId>) -> Option<Vec<ValueId>> {
        dims.iter()
            .map(|d| match d {
                Dim::Fixed(n) => Some(self.constant(i64::try_from(*n).ok()?)),
                Dim::Dynamic => dynamic.next(),
                Dim::Param(_) => None,
            })
            .collect()
    }

    /// The strides of a row-major memref of these sizes.
    fn strides_of(&mut self, dims: &[Dim], sizes: &[ValueId]) -> Option<Vec<ValueId>> {
        let mut out = vec![ValueId::INVALID; dims.len()];
        let mut known: Option<i64> = Some(1);
        let mut acc = self.constant(1);
        for k in (0..dims.len()).rev() {
            out[k] = acc;
            known = match (known, &dims[k]) {
                (Some(s), Dim::Fixed(n)) => s.checked_mul(i64::try_from(*n).ok()?),
                _ => None,
            };
            acc = match known {
                Some(s) => self.constant(s),
                None => self.binary("arith.muli", acc, sizes[k]),
            };
        }
        Some(out)
    }

    /// `struct.make` of a descriptor for `address` and these sizes.
    fn build(&mut self, address: ValueId, dims: &[Dim], sizes: &[ValueId]) -> Option<ValueId> {
        let strides = self.strides_of(dims, sizes)?;
        let zero = self.constant(0);
        let mut fields = vec![address, address, zero];
        fields.extend_from_slice(sizes);
        fields.extend(strides);
        let ty = self.descriptor_ty(dims.len());
        Some(self.make(OpSpec::new("struct.make").operands(&fields).result(ty)))
    }

    fn total_bytes(&mut self, sizes: &[ValueId], elem_bytes: i64) -> ValueId {
        let mut total = self.constant(elem_bytes);
        for &s in sizes {
            total = self.binary("arith.muli", total, s);
        }
        total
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

fn lower_alloc(rw: &mut Rewriter<'_, '_>, op: OpId, on_stack: bool) -> Outcome {
    let dynamic = operands(rw, op);
    let [result] = rw.results(op)[..] else { return None };
    let ty = rw.module().value(result).ty;
    let shape = shape_of_type(rw, ty)?;
    let elem_bytes = bytes_of(rw, shape.elem)?;
    let mut emit = Emit::new(rw, op);
    let sizes = emit.sizes_from(&shape.dims, &mut dynamic.into_iter())?;
    let bytes = emit.total_bytes(&sizes, elem_bytes);
    let address = if on_stack {
        let ptr = emit.ptr;
        emit.make(OpSpec::new("ptr.alloca").operand(bytes).result(ptr))
    } else {
        let ptr = emit.ptr;
        let call = emit.call("alloc", &[bytes], Some(ptr));
        emit.rw.results(call)[0]
    };
    let d = emit.build(address, &shape.dims, &sizes)?;
    let m = emit.make(OpSpec::new("memref.from_descriptor").operand(d).result(ty));
    rw.replace(op, &[m])
}

fn lower_dealloc(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else { return None };
    let shape = shape_of(rw, m)?;
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, shape.dims.len());
    let address = emit.field(d, shape.dims.len(), ALLOC);
    emit.call("free", &[address], None);
    rw.erase(op)
}

fn lower_copy(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [src, dst] = operands(rw, op)[..] else { return None };
    let (from, to) = (shape_of(rw, src)?, shape_of(rw, dst)?);
    if from.elem != to.elem || from.dims.len() != to.dims.len() {
        return None;
    }
    let elem_bytes = bytes_of(rw, from.elem)?;
    let rank = from.dims.len();
    let mut emit = Emit::new(rw, op);
    let sd = emit.descriptor(src, rank);
    let sizes = (0..rank).map(|k| emit.size(sd, &from, k)).collect::<Option<Vec<_>>>()?;
    let bytes = emit.total_bytes(&sizes, elem_bytes);
    let dd = emit.descriptor(dst, rank);
    let (s, d) = (emit.field(sd, rank, ALIGNED), emit.field(dd, rank, ALIGNED));
    emit.call("memcpy", &[d, s, bytes], None);
    rw.erase(op)
}

fn lower_dim(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m, at] = operands(rw, op)[..] else { return None };
    let shape = shape_of(rw, m)?;
    let k = usize::try_from(rw.const_int(at)?).ok().filter(|&k| k < shape.dims.len())?;
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, shape.dims.len());
    let size = emit.size(d, &shape, k)?;
    rw.replace(op, &[size])
}

fn lower_cast(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else { return None };
    let [result] = rw.results(op)[..] else { return None };
    let (from, to) = (shape_of(rw, m)?, shape_of(rw, result)?);
    if from.dims.len() != to.dims.len() {
        return None;
    }
    let ty = rw.module().value(result).ty;
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, from.dims.len());
    let cast = emit.make(OpSpec::new("memref.from_descriptor").operand(d).result(ty));
    rw.replace(op, &[cast])
}

fn lower_from_memref(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else { return None };
    let shape = shape_of(rw, m)?;
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, shape.dims.len());
    let address = emit.field(d, shape.dims.len(), ALIGNED);
    rw.replace(op, &[address])
}

fn lower_to_memref(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&address, dynamic) = given.split_first()?;
    let [result] = rw.results(op)[..] else { return None };
    let ty = rw.module().value(result).ty;
    let shape = shape_of_type(rw, ty)?;
    let mut emit = Emit::new(rw, op);
    let sizes = emit.sizes_from(&shape.dims, &mut dynamic.iter().copied())?;
    let d = emit.build(address, &shape.dims, &sizes)?;
    let m = emit.make(OpSpec::new("memref.from_descriptor").operand(d).result(ty));
    rw.replace(op, &[m])
}
