//! `memref` to `ptr`, the way MLIR does it: a `memref` becomes a descriptor, and the ops that use
//! one work on its fields.
//!
//! ```text
//! memref<?x4xf32>  =>  struct<alloc: !llvm.ptr, aligned: !llvm.ptr, offset: index,
//!                             size0: index, size1: index, stride0: index, stride1: index>
//! ```
//!
//! The descriptor depends on the rank only, so `memref.cast` is the same descriptor. A `memref` that
//! is made or read by the ops below is bridged with `builtin.unrealized_conversion_cast`
//! (MLIR's unrealized casts) until the type conversion (`convert-memref-types`) gives every
//! `memref` value the descriptor type and the bridges vanish.
//!
//! ```text
//! %v = memref.load %m[%i, %j] : memref<4x8xf32>
//!   => %d = builtin.unrealized_conversion_cast %m     %a = struct.extract %d, aligned
//!      %n = %i * stride0 + %j * stride1      (a static stride is a constant, a `?` one is read)
//!      %p = llvm.getelementptr %a[%n] : (!llvm.ptr, index) -> !llvm.ptr, f32          %v = llvm.load %p : !llvm.ptr -> f32
//!
//! %m = memref.alloc(%n) : memref<?xi32>
//!   => %p = func.call @malloc(%bytes)  %d = struct.make %p, %p, 0, %n, 1  %m = builtin.unrealized_conversion_cast %d
//! memref.dealloc %m   => func.call @free(alloc field)
//! memref.copy %a, %b  => func.call @memcpy(dst aligned, src aligned, %bytes)
//! memref.alloca       => llvm.alloca %bytes x i8 : (index) -> !llvm.ptr, then the same descriptor
//! memref.dim %m, 0    => a constant, or the size field
//! ```
//!
//! `@malloc : (index) -> ptr`, `@free : (!llvm.ptr) -> ()` and `@memcpy : (!llvm.ptr, !llvm.ptr, index) -> ()` are
//! symbols the program declares: which allocator backs a `memref` is its choice, not the IR's.
//! `@realloc : (!llvm.ptr, index) -> ptr` is declared too when `memref.realloc` is used. A copy between memrefs that are not
//! both contiguous is a loop over the elements. `rank`, `assume_alignment` and `prefetch` leave nothing behind but a
//! constant; the views that change the shape (`transpose`, `collapse_shape`, `expand_shape`, `reshape`, `reinterpret_cast`,
//! `view`) are descriptors of their own over the same buffer. a `dma_start` is a `@memcpy` of the elements from where its indices say (the copy is done when it returns, so `dma_wait` is
//! nothing). `global` becomes an `llvm.mlir.global` of the bytes it takes, `get_global` the address of it under a descriptor, and
//! `atomic_rmw` an `llvm.atomicrmw` on the address of the element.
//! A memref with a layout, an unranked one, an element whose size is not known here, or a `dim`
//! with an index that is not a constant is left as it is.

use dark_lang_common::index::Index;
use smallvec::smallvec;

use super::layout::Layout;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Dim, Field, FloatKind, Type},
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("memref.load")
        .named("memref-load-to-ptr")
        .run(lower_load);
    set.on("memref.store")
        .named("memref-store-to-ptr")
        .run(lower_store);
    set.on("memref.alloc")
        .named("memref-alloc-to-ptr")
        .run(|rw, op| lower_alloc(rw, op, false));
    set.on("memref.alloca")
        .named("memref-alloca-to-ptr")
        .run(|rw, op| lower_alloc(rw, op, true));
    set.on("memref.dealloc")
        .named("memref-dealloc-to-ptr")
        .run(lower_dealloc);
    set.on("memref.copy")
        .named("memref-copy-to-ptr")
        .run(lower_copy);
    set.on("memref.dim")
        .named("memref-dim-to-ptr")
        .run(lower_dim);
    set.on("memref.cast")
        .named("memref-cast-to-ptr")
        .run(lower_cast);
    set.on("memref.subview")
        .named("memref-subview-to-ptr")
        .run(lower_subview);
    set.on("memref.global")
        .named("memref-global-to-ptr")
        .run(lower_global);
    set.on("memref.get_global")
        .named("memref-get-global-to-ptr")
        .run(lower_get_global);
    set.on("memref.atomic_rmw")
        .named("memref-atomic-to-ptr")
        .run(lower_atomic_rmw);
    set.on("memref.generic_atomic_rmw")
        .named("memref-generic-atomic-to-cas")
        .run(lower_generic_atomic_rmw);
    set.on("memref.extract_aligned_pointer_as_index")
        .named("memref-aligned-pointer")
        .run(lower_aligned_pointer);
    set.on("memref.extract_strided_metadata")
        .named("memref-strided-metadata")
        .run(lower_strided_metadata);
    set.on("memref.dma_start")
        .named("memref-dma-to-memcpy")
        .run(lower_dma_start);
    set.on("memref.dma_wait")
        .named("memref-dma-wait")
        .run(|rw, op| rw.erase(op));
    set.on("memref.rank")
        .named("memref-rank-to-constant")
        .run(lower_rank);
    set.on("memref.assume_alignment")
        .named("memref-assume-alignment")
        .run(|rw, op| {
            let [m] = operands(rw, op)[..] else {
                return None;
            };
            rw.replace(op, &[m])
        });
    set.on("memref.prefetch")
        .named("memref-prefetch")
        .run(|rw, op| rw.erase(op));
    set.on("memref.realloc")
        .named("memref-realloc-to-ptr")
        .run(lower_realloc);
    set.on("memref.transpose")
        .named("memref-transpose-to-ptr")
        .run(lower_transpose);
    set.on("memref.collapse_shape")
        .named("memref-collapse-to-ptr")
        .run(lower_collapse);
    set.on("memref.expand_shape")
        .named("memref-expand-to-ptr")
        .run(lower_expand);
    set.on("memref.reshape")
        .named("memref-reshape-to-ptr")
        .run(lower_reshape);
    set.on("memref.reinterpret_cast")
        .named("memref-reinterpret-to-ptr")
        .run(lower_reinterpret_cast);
    set.on("memref.view")
        .named("memref-view-to-ptr")
        .run(lower_view);
    set.on("memref.from_ptr")
        .named("memref-from-ptr")
        .run(lower_from_ptr);
    set.on("memref.as_ptr")
        .named("memref-as-ptr")
        .run(lower_as_ptr);
    set.on("memref.field")
        .named("memref-field-to-ptr")
        .run(lower_field);
    set.on("memref.leak").named("memref-leak").run(|rw, op| {
        let [m] = operands(rw, op)[..] else {
            return None;
        };
        // the lifetime was only for the checker: what is left is the buffer itself
        if rw.results(op).is_empty() {
            rw.erase(op)
        } else {
            rw.replace(op, &[m])
        }
    });
}

/// The address of the first element of the memref `buffer`: the aligned pointer, moved on by the offset (`memref.extract_aligned_pointer_as_index`
/// with `memref.extract_strided_metadata`, as MLIR does it), made before `before`.
pub(crate) fn address_of(rw: &mut Rewriter<'_, '_>, before: OpId, buffer: ValueId, ptr: TypeId) -> Option<ValueId> {
    let ty = rw.module().value(buffer).ty;
    let Some(Type::Memref { elem, dims, attrs }) = rw.ctx().get_type(ty.base()).cloned() else {
        return None;
    };
    let index = rw.ctx().intern_type(Type::Index);
    let aligned = rw.create_before(before, OpSpec::new("memref.extract_aligned_pointer_as_index").operand(buffer).result(index));
    let aligned = rw.results(aligned)[0];
    let made = rw.create_before(before, OpSpec::new("llvm.inttoptr").operand(aligned).result(ptr));
    let mut address = rw.results(made)[0];
    if attrs.is_valid() {
        let base = rw.ctx().intern_type(Type::Memref { elem, dims: Default::default(), attrs: crate::parser::ir::ids::AttrId::INVALID });
        let mut spec = OpSpec::new("memref.extract_strided_metadata").operand(buffer).result(base).result(index);
        for _ in 0..2 * dims.len() {
            spec = spec.result(index);
        }
        let meta = rw.create_before(before, spec);
        let offset = rw.results(meta)[1];
        let step = rw.ctx().intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
        let marker = crate::parser::dialects::llvm::build::dynamic_index(rw.ctx(), rw.module());
        let moved = rw.create_before(
            before,
            OpSpec::new("llvm.getelementptr")
                .operands(&[address, offset])
                .result(ptr)
                .attr("elem_type", step)
                .attr("rawConstantIndices", marker),
        );
        address = rw.results(moved)[0];
    }
    Some(address)
}

/// An unranked memref: its rank, and the address of the descriptor of a ranked one.
pub(crate) fn unranked_descriptor_type(ctx: &Context, module: &Module) -> TypeId {
    let (ptr, index) = (ctx.intern_type(Type::Ptr), ctx.intern_type(Type::Index));
    let field = |name: &str, ty| Field {
        name: module.intern_string(name),
        ty,
    };
    ctx.intern_type(Type::Struct {
        fields: smallvec![field("rank", index), field("descriptor", ptr)],
        layout: crate::parser::ir::types::StructLayout::empty(),
    })
}

const ALLOC: &str = "alloc";
const ALIGNED: &str = "aligned";
const OFFSET: &str = "offset";
const SIZES: &str = "sizes";
const STRIDES: &str = "strides";

/// The descriptor of a `memref` of `rank` dimensions.
pub(crate) fn descriptor_type(ctx: &Context, module: &Module, rank: usize) -> TypeId {
    let (ptr, index) = (ctx.intern_type(Type::Ptr), ctx.intern_type(Type::Index));
    let field = |name: &str, ty| Field {
        name: module.intern_string(name),
        ty,
    };
    let mut fields = smallvec![field(ALLOC, ptr), field(ALIGNED, ptr), field(OFFSET, index)];
    // as in MLIR: the sizes and the strides are an array each (a memref of rank 0 has neither)
    if rank > 0 {
        let array = ctx.intern_type(Type::Array { elem: index, len: Dim::Fixed(rank as u64) });
        fields.push(field(SIZES, array));
        fields.push(field(STRIDES, array));
    }
    ctx.intern_type(Type::Struct { fields, layout: crate::parser::ir::types::StructLayout::empty() })
}

/// A ranked memref: its element, dimensions and layout (none is the identity).
struct Shape {
    elem: TypeId,
    dims: Vec<Dim>,
    layout: Option<Layout>,
}

fn shape_of_type(rw: &Rewriter<'_, '_>, ty: TypeId) -> Option<Shape> {
    match rw.ctx().get_type(ty) {
        Some(Type::Memref { elem, dims, attrs })
            if !dims.iter().any(|d| matches!(d, Dim::Param(_))) =>
        {
            // a layout this does not read (an attribute of another kind) is left alone
            let layout = if Index::is_valid(attrs) {
                let layout = Layout::of(rw.ctx(), rw.module(), *attrs)?;
                if layout.strides.len() != dims.len() {
                    return None;
                }
                Some(layout)
            } else {
                None
            };
            Some(Shape {
                elem: elem.clone(),
                dims: dims.to_vec(),
                layout,
            })
        }
        _ => None,
    }
}

/// A shape that has no layout: what a buffer being made or copied wholesale must be.
fn plain(shape: Shape) -> Option<Shape> {
    shape.layout.is_none().then_some(shape)
}

fn shape_of(rw: &Rewriter<'_, '_>, value: ValueId) -> Option<Shape> {
    shape_of_type(rw, rw.module().value(value).ty)
}

/// The bytes one value of `ty` takes in memory.
fn bytes_of(rw: &Rewriter<'_, '_>, ty: TypeId) -> Option<i64> {
    let word = i64::from(rw.module().target.pointer_width() / 8);
    match rw.ctx().get_type(ty)?.clone() {
        Type::Mxi8 => Some(1),
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) if (1..=128).contains(&n) => {
            Some(i64::from(n.div_ceil(8).next_power_of_two()))
        }
        Type::Float(FloatKind::F16 | FloatKind::BF16) => Some(2),
        Type::Float(FloatKind::F32) => Some(4),
        Type::Float(FloatKind::F64) => Some(8),
        Type::Float(k) if k.format().is_some() => Some(i64::from(k.storage_bytes())),
        // a memref in memory is its descriptor: two addresses, the offset, and a size and a stride a dimension
        Type::Memref { dims, .. } => Some(word * (3 + 2 * dims.len() as i64)),
        Type::Unranked { memref: true, .. } => Some(word * 2),
        Type::Index | Type::Ptr => Some(word),
        // a struct, a union, a tuple: the layout says
        _ => crate::parser::ir::layout::layout_of(rw.module(), rw.ctx(), ty)
            .and_then(|l| i64::try_from(l.size).ok()),
    }
}

fn operands(rw: &Rewriter<'_, '_>, op: OpId) -> Vec<ValueId> {
    rw.module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect()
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
        Emit {
            rw,
            anchor,
            index,
            ptr,
            constants: Vec::new(),
            descriptors: Vec::new(),
        }
    }

    fn constant(&mut self, n: i64) -> ValueId {
        if let Some(&(_, v)) = self.constants.iter().find(|(c, _)| *c == n) {
            return v;
        }
        let id = self.rw.module().intern_int(i128::from(n));
        let inner = self
            .rw
            .ctx()
            .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed {
            value: inner,
            ty: self.index,
            span: TokenSpanIndex::INVALID,
        });
        let value = self.rw.constant(self.anchor, typed, self.index);
        self.constants.push((n, value));
        value
    }

    fn binary(&mut self, name: &'static str, lhs: ValueId, rhs: ValueId) -> ValueId {
        let made = self.rw.create_before(
            self.anchor,
            OpSpec::new(name).operands(&[lhs, rhs]).result(self.index),
        );
        self.rw.results(made)[0]
    }

    fn make(&mut self, spec: OpSpec) -> ValueId {
        let made = self.rw.create_before(self.anchor, spec);
        self.rw.results(made)[0]
    }

    fn make_store(&mut self, value: ValueId, address: ValueId) {
        self.rw.create_before(
            self.anchor,
            OpSpec::new("llvm.store").operands(&[value, address]),
        );
    }

    fn call(&mut self, callee: &str, args: &[ValueId], result: Option<TypeId>) -> OpId {
        let name = self.rw.module().intern_ident(callee);
        let sym = self.rw.ctx().intern_attr(AttrValue::SymbolRef(
            smallvec![name],
            TokenSpanIndex::INVALID,
        ));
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
        let d = self.make(OpSpec::new("builtin.unrealized_conversion_cast").operand(memref).result(ty));
        self.descriptors.push((memref, d));
        d
    }

    fn field(&mut self, descriptor: ValueId, rank: usize, name: &str) -> ValueId {
        let ty = if name == ALLOC || name == ALIGNED {
            self.ptr
        } else {
            self.index
        };
        let _ = rank;
        let attr = self.rw.ctx().intern_attr(AttrValue::Str(
            self.rw.module().intern_string(name),
            TokenSpanIndex::INVALID,
        ));
        self.make(
            OpSpec::new("struct.extract")
                .operand(descriptor)
                .result(ty)
                .attr("field", attr),
        )
    }

    /// Entry `k` of the `sizes` or `strides` array of a descriptor.
    fn dim_field(&mut self, descriptor: ValueId, rank: usize, which: &str, k: usize) -> ValueId {
        let array_ty = self.rw.ctx().intern_type(Type::Array {
            elem: self.index,
            len: Dim::Fixed(rank as u64),
        });
        let attr = self.rw.ctx().intern_attr(AttrValue::Str(
            self.rw.module().intern_string(which),
            TokenSpanIndex::INVALID,
        ));
        let array = self.make(
            OpSpec::new("struct.extract")
                .operand(descriptor)
                .result(array_ty)
                .attr("field", attr),
        );
        let at = self.rw.ctx().intern_attr(AttrValue::Str(
            self.rw.module().intern_string(&k.to_string()),
            TokenSpanIndex::INVALID,
        ));
        let index = self.index;
        self.make(
            OpSpec::new("array.extract")
                .operand(array)
                .result(index)
                .attr("field", at),
        )
    }

    /// A descriptor of the given parts: `struct.make` of the addresses, the offset and the `sizes` and `strides` arrays.
    fn make_descriptor(
        &mut self,
        alloc: ValueId,
        aligned: ValueId,
        offset: ValueId,
        sizes: &[ValueId],
        strides: &[ValueId],
    ) -> ValueId {
        let mut fields = vec![alloc, aligned, offset];
        if !sizes.is_empty() {
            let array_ty = self.rw.ctx().intern_type(Type::Array {
                elem: self.index,
                len: Dim::Fixed(sizes.len() as u64),
            });
            for parts in [sizes, strides] {
                fields.push(self.make(OpSpec::new("array.make").operands(parts).result(array_ty)));
            }
        }
        let ty = self.descriptor_ty(sizes.len());
        self.make(OpSpec::new("struct.make").operands(&fields).result(ty))
    }

    /// The size of dimension `k`: a constant, or the field.
    fn size(&mut self, d: ValueId, shape: &Shape, k: usize) -> Option<ValueId> {
        match shape.dims[k] {
            Dim::Fixed(n) => Some(self.constant(i64::try_from(n).ok()?)),
            Dim::Dynamic => Some(self.dim_field(d, shape.dims.len(), SIZES, k)),
            Dim::Param(_) => None,
        }
    }

    /// The stride of dimension `k`: a constant when every later dimension is fixed, else the field.
    fn stride(&mut self, d: ValueId, shape: &Shape, k: usize) -> Option<ValueId> {
        if let Some(layout) = &shape.layout {
            return Some(match layout.strides[k] {
                Some(n) => self.constant(n),
                None => self.dim_field(d, shape.dims.len(), STRIDES, k),
            });
        }
        let mut product: i64 = 1;
        for dim in &shape.dims[k + 1..] {
            match dim {
                Dim::Fixed(n) => product = product.checked_mul(i64::try_from(*n).ok()?)?,
                Dim::Dynamic => {
                    return Some(self.dim_field(d, shape.dims.len(), STRIDES, k));
                }
                Dim::Param(_) => return None,
            }
        }
        Some(self.constant(product))
    }

    /// The offset of the layout in elements: a constant, or the field; none when it is zero.
    fn offset(&mut self, d: ValueId, shape: &Shape) -> Option<ValueId> {
        match shape.layout.as_ref()?.offset {
            Some(0) => None,
            Some(n) => Some(self.constant(n)),
            None => Some(self.field(d, shape.dims.len(), OFFSET)),
        }
    }

    /// The address of the element at `indices`: `aligned + offset + Σ index · stride` (the offset
    /// of a memref without a layout is zero).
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
        if let Some(offset) = self.offset(d, shape) {
            linear = Some(match linear {
                Some(sum) => self.binary("arith.addi", sum, offset),
                None => offset,
            });
        }
        let Some(linear) = linear else {
            return Some(aligned);
        };
        let elem = self
            .rw
            .ctx()
            .intern_attr(AttrValue::Type(shape.elem, TokenSpanIndex::INVALID));
        Some(
            self.make(
                OpSpec::new("llvm.getelementptr")
                    .operands(&[aligned, linear])
                    .result(self.ptr)
                    .attr("elem_type", elem)
                    .attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(self.rw.ctx(), self.rw.module())),
            ),
        )
    }

    /// The sizes of a memref being made: a constant, or the next of `dynamic`.
    fn sizes_from(
        &mut self,
        dims: &[Dim],
        dynamic: &mut impl Iterator<Item = ValueId>,
    ) -> Option<Vec<ValueId>> {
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
    fn build(
        &mut self,
        address: ValueId,
        dims: &[Dim],
        sizes: &[ValueId],
        layout: Option<&Layout>,
    ) -> Option<ValueId> {
        // a layout must be fully known to be built from nothing: nothing says what a `?` is
        let (strides, offset) = match layout {
            Some(layout) => {
                let strides = layout
                    .strides
                    .iter()
                    .map(|s| s.map(|n| self.constant(n)))
                    .collect::<Option<Vec<_>>>()?;
                (strides, self.constant(layout.offset?))
            }
            None => (self.strides_of(dims, sizes)?, self.constant(0)),
        };
        Some(self.make_descriptor(address, address, offset, sizes, &strides))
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
    let align = rw
        .m()
        .attr(op, "align")
        .cloned()
        .map(|a| rw.ctx().intern_attr(a));
    let readonly = rw
        .m()
        .attr(op, "readonly")
        .cloned()
        .map(|a| rw.ctx().intern_attr(a));
    let mut emit = Emit::new(rw, op);
    let at = emit.element(m, &shape, indices)?;
    let mut load = OpSpec::new("llvm.load").operand(at).result(result);
    if let Some(a) = align {
        load = load.attr("alignment", a);
    }
    if let Some(a) = readonly {
        load = load.attr("readonly", a);
    }
    rw.replace_with(op, load)
}

fn lower_store(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let [value, m, indices @ ..] = given.as_slice() else {
        return None;
    };
    let shape = shape_of(rw, *m)?;
    if indices.len() != shape.dims.len() {
        return None;
    }
    let align = rw
        .m()
        .attr(op, "align")
        .cloned()
        .map(|a| rw.ctx().intern_attr(a));
    let mut emit = Emit::new(rw, op);
    let at = emit.element(*m, &shape, indices)?;
    let mut store = OpSpec::new("llvm.store").operands(&[*value, at]);
    if let Some(a) = align {
        store = store.attr("alignment", a);
    }
    rw.replace_with(op, store)
}

fn lower_alloc(rw: &mut Rewriter<'_, '_>, op: OpId, on_stack: bool) -> Outcome {
    let dynamic = operands(rw, op);
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = plain(shape_of_type(rw, ty)?)?;
    let elem_bytes = bytes_of(rw, shape.elem)?;
    let mut emit = Emit::new(rw, op);
    let sizes = emit.sizes_from(&shape.dims, &mut dynamic.into_iter())?;
    let bytes = emit.total_bytes(&sizes, elem_bytes);
    let address = if on_stack {
        let ptr = emit.ptr;
        emit.make(crate::parser::dialects::llvm::build::alloca_bytes(emit.rw.ctx(), bytes, ptr))
    } else {
        let ptr = emit.ptr;
        let call = emit.call("malloc", &[bytes], Some(ptr));
        emit.rw.results(call)[0]
    };
    let d = emit.build(address, &shape.dims, &sizes, None)?;
    let m = emit.make(OpSpec::new("builtin.unrealized_conversion_cast").operand(d).result(ty));
    rw.replace(op, &[m])
}

fn lower_dealloc(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else {
        return None;
    };
    let shape = shape_of(rw, m)?;
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, shape.dims.len());
    let address = emit.field(d, shape.dims.len(), ALLOC);
    emit.call("free", &[address], None);
    rw.erase(op)
}

fn lower_copy(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [src, dst] = operands(rw, op)[..] else {
        return None;
    };
    // a copy of memrefs that are not both contiguous goes element by element
    if plain(shape_of(rw, src)?).is_none() || plain(shape_of(rw, dst)?).is_none() {
        return lower_copy_loop(rw, op);
    }
    let (from, to) = (plain(shape_of(rw, src)?)?, plain(shape_of(rw, dst)?)?);
    if from.elem != to.elem || from.dims.len() != to.dims.len() {
        return None;
    }
    let elem_bytes = bytes_of(rw, from.elem)?;
    let rank = from.dims.len();
    let mut emit = Emit::new(rw, op);
    let sd = emit.descriptor(src, rank);
    let sizes = (0..rank)
        .map(|k| emit.size(sd, &from, k))
        .collect::<Option<Vec<_>>>()?;
    let bytes = emit.total_bytes(&sizes, elem_bytes);
    let dd = emit.descriptor(dst, rank);
    let (s, d) = (emit.field(sd, rank, ALIGNED), emit.field(dd, rank, ALIGNED));
    emit.call("memcpy", &[d, s, bytes], None);
    rw.erase(op)
}

fn lower_dim(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m, at] = operands(rw, op)[..] else {
        return None;
    };
    let shape = shape_of(rw, m)?;
    let rank = shape.dims.len();
    let known = rw.const_int(at);
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, rank);
    let size = match known {
        Some(k) => emit.size(d, &shape, usize::try_from(k).ok().filter(|&k| k < rank)?)?,
        // an index known only when the program runs: the size of the dimension it names, the last
        // one for an index that names none (which has no meaning)
        None => {
            let i1 = emit.rw.ctx().intern_type(Type::Integer(1));
            let eq = emit.rw.ctx().intern_attr(AttrValue::Str(
                emit.rw.module().intern_string("eq"),
                TokenSpanIndex::INVALID,
            ));
            let mut chosen = emit.size(d, &shape, rank.checked_sub(1)?)?;
            for k in (0..rank - 1).rev() {
                let here = emit.constant(k as i64);
                let is = emit.make(
                    OpSpec::new("arith.cmpi")
                        .operands(&[at, here])
                        .result(i1)
                        .attr("predicate", eq),
                );
                let size = emit.size(d, &shape, k)?;
                let index = emit.index;
                chosen = emit.make(
                    OpSpec::new("arith.select")
                        .operands(&[is, size, chosen])
                        .result(index),
                );
            }
            chosen
        }
    };
    rw.replace(op, &[size])
}

fn lower_cast(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else {
        return None;
    };
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let (from_ty, to_ty) = (rw.module().value(m).ty, rw.module().value(result).ty);
    let unranked = |rw: &Rewriter<'_, '_>, t| {
        matches!(
            rw.ctx().get_type(t),
            Some(Type::Unranked { memref: true, .. })
        )
    };
    match (unranked(rw, from_ty), unranked(rw, to_ty)) {
        // the descriptor of a ranked memref goes in the frame, and the unranked one points at it
        (false, true) => {
            let shape = shape_of(rw, m)?;
            let rank = shape.dims.len();
            let bytes = bytes_of(rw, from_ty)?;
            let mut emit = Emit::new(rw, op);
            let d = emit.descriptor(m, rank);
            let size = emit.constant(bytes);
            let ptr = emit.ptr;
            let slot = emit.make(crate::parser::dialects::llvm::build::alloca_bytes(emit.rw.ctx(), size, ptr));
            emit.make_store(d, slot);
            let count = emit.constant(rank as i64);
            let ty = unranked_descriptor_type(emit.rw.ctx(), emit.rw.module());
            let made = emit.make(
                OpSpec::new("struct.make")
                    .operands(&[count, slot])
                    .result(ty),
            );
            let cast = emit.make(
                OpSpec::new("builtin.unrealized_conversion_cast")
                    .operand(made)
                    .result(to_ty),
            );
            rw.replace(op, &[cast])
        }
        // read the descriptor back from where the unranked one points
        (true, false) => {
            let shape = shape_of_type(rw, to_ty)?;
            let rank = shape.dims.len();
            let mut emit = Emit::new(rw, op);
            let ty = unranked_descriptor_type(emit.rw.ctx(), emit.rw.module());
            let u = emit.make(OpSpec::new("builtin.unrealized_conversion_cast").operand(m).result(ty));
            let attr = emit.rw.ctx().intern_attr(AttrValue::Str(
                emit.rw.module().intern_string("descriptor"),
                TokenSpanIndex::INVALID,
            ));
            let ptr = emit.ptr;
            let address = emit.make(
                OpSpec::new("struct.extract")
                    .operand(u)
                    .result(ptr)
                    .attr("field", attr),
            );
            let desc_ty = emit.descriptor_ty(rank);
            let d = emit.make(OpSpec::new("llvm.load").operand(address).result(desc_ty));
            let cast = emit.make(
                OpSpec::new("builtin.unrealized_conversion_cast")
                    .operand(d)
                    .result(to_ty),
            );
            rw.replace(op, &[cast])
        }
        (true, true) => rw.replace(op, &[m]),
        (false, false) => {
            let (from, to) = (shape_of(rw, m)?, shape_of(rw, result)?);
            if from.dims.len() != to.dims.len() {
                return None;
            }
            let mut emit = Emit::new(rw, op);
            let d = emit.descriptor(m, from.dims.len());
            let cast = emit.make(
                OpSpec::new("builtin.unrealized_conversion_cast")
                    .operand(d)
                    .result(to_ty),
            );
            rw.replace(op, &[cast])
        }
    }
}

/// The window of a memref: the same buffer, a new offset, sizes and strides.
///
/// ```text
/// offset' = offset + Σ off[k] · stride[k]      size'[k] = size[k]      stride'[k] = stride[k] · step[k]
/// ```
fn lower_subview(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&src, dynamic) = given.split_first()?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = shape_of(rw, src)?;
    let rank = shape.dims.len();
    let to_shape = shape_of_type(rw, ty).filter(|to| to.dims.len() == rank)?;
    let lists: Vec<Vec<Option<i64>>> = ["static_offsets", "static_sizes", "static_strides"]
        .iter()
        .map(|key| match rw.m().attr(op, key)? {
            AttrValue::List(entries, _) => entries
                .iter()
                .map(|e| match e {
                    AttrValue::Int(id, _) => {
                        Some(rw.module().get_int(*id).and_then(|n| i64::try_from(n).ok()))
                    }
                    _ => Some(None),
                })
                .collect::<Option<Vec<_>>>(),
            _ => None,
        })
        .collect::<Option<_>>()?;
    if lists.iter().any(|l| l.len() != rank) {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(src, rank);
    let mut dynamic = dynamic.iter().copied();
    // each entry: its constant, or the next operand
    let mut values: Vec<Vec<ValueId>> = Vec::new();
    for list in &lists {
        let mut row = Vec::new();
        for entry in list {
            row.push(match entry {
                Some(n) => emit.constant(*n),
                None => dynamic.next()?,
            });
        }
        values.push(row);
    }
    let (offsets, sizes, steps) = (&values[0], &values[1], &values[2]);
    let mut offset = emit.offset(d, &shape);
    let mut strides = Vec::new();
    for k in 0..rank {
        let stride = emit.stride(d, &shape, k)?;
        let shift = emit.binary("arith.muli", offsets[k], stride);
        offset = Some(match offset {
            Some(sum) => emit.binary("arith.addi", sum, shift),
            None => shift,
        });
        strides.push(emit.binary("arith.muli", stride, steps[k]));
    }
    let offset = match offset {
        Some(o) => o,
        None => emit.constant(0),
    };
    let (alloc, mut aligned) = (emit.field(d, rank, ALLOC), emit.field(d, rank, ALIGNED));
    let desc_offset = if to_shape.layout.is_none() {
        // Identity-layout result (`memref<?xT>` without `strided<...>`): bake non-zero element offset into `aligned`
        // so subsequent `memref.load`/`memref.store`/`memref.as_ptr` (which assume offset == 0) address the subview.
        if emit.rw.const_int(offset) != Some(0) {
            let elem = emit
                .rw
                .ctx()
                .intern_attr(AttrValue::Type(shape.elem, TokenSpanIndex::INVALID));
            let ptr = emit.ptr;
            aligned = emit.make(
                OpSpec::new("llvm.getelementptr")
                    .operands(&[aligned, offset])
                    .result(ptr)
                    .attr("elem_type", elem)
                    .attr(
                        "rawConstantIndices",
                        crate::parser::dialects::llvm::build::dynamic_index(
                            emit.rw.ctx(),
                            emit.rw.module(),
                        ),
                    ),
            );
        }
        emit.constant(0)
    } else {
        offset
    };
    let made = emit.make_descriptor(alloc, aligned, desc_offset, sizes, &strides);
    let view = emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(ty),
    );
    rw.replace(op, &[view])
}

/// A view of a field of the struct in a rank-0 memref: the same buffer, the address moved on by
/// the byte offset the layout gives the field.
fn lower_field(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    use crate::parser::ir::layout::field_offsets;
    let [m] = operands(rw, op)[..] else {
        return None;
    };
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let shape = shape_of(rw, m)?;
    if !shape.dims.is_empty() || shape.layout.is_some() {
        return None;
    }
    let ty = rw.module().value(result).ty;
    shape_of_type(rw, ty).filter(|to| to.dims.is_empty())?;
    let name = match rw.m().attr(op, "field")? {
        AttrValue::Str(s, _) => rw.module().get_string(*s).to_owned(),
        _ => return None,
    };
    let aggregate = rw.ctx().get_type(shape.elem)?.clone();
    let at = aggregate.field_index(rw.module(), &name)?;
    let offset = i64::try_from(*field_offsets(rw.module(), rw.ctx(), shape.elem)?.get(at)?).ok()?;
    let byte = rw.ctx().intern_type(Type::Integer(8));
    let step = rw
        .ctx()
        .intern_attr(AttrValue::Type(byte, TokenSpanIndex::INVALID));
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, 0);
    let (alloc, aligned) = (emit.field(d, 0, ALLOC), emit.field(d, 0, ALIGNED));
    let moved = if offset == 0 {
        aligned
    } else {
        let k = emit.constant(offset);
        let ptr = emit.ptr;
        emit.make(
            OpSpec::new("llvm.getelementptr")
                .operands(&[aligned, k])
                .result(ptr)
                .attr("elem_type", step)
                .attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(emit.rw.ctx(), emit.rw.module())),
        )
    };
    let zero = emit.constant(0);
    let desc_ty = emit.descriptor_ty(0);
    let made = emit.make(
        OpSpec::new("struct.make")
            .operands(&[alloc, moved, zero])
            .result(desc_ty),
    );
    let view = emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(ty),
    );
    rw.replace(op, &[view])
}

// MARK: ranks, hints, and views that change the shape

fn int_list(rw: &Rewriter<'_, '_>, op: OpId, key: &str) -> Option<Vec<i64>> {
    match rw.m().attr(op, key)? {
        AttrValue::List(items, _) => items
            .iter()
            .map(|e| match e {
                AttrValue::Int(id, _) => {
                    rw.module().get_int(*id).and_then(|n| i64::try_from(n).ok())
                }
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Entries of a list attribute: the constant, or `None` for an entry that is a value.
fn entry_list(rw: &Rewriter<'_, '_>, op: OpId, key: &str) -> Option<Vec<Option<i64>>> {
    match rw.m().attr(op, key)? {
        AttrValue::List(items, _) => items
            .iter()
            .map(|e| match e {
                AttrValue::Int(id, _) => {
                    Some(rw.module().get_int(*id).and_then(|n| i64::try_from(n).ok()))
                }
                _ => Some(None),
            })
            .collect(),
        _ => None,
    }
}

/// A view over the buffer of the memref with descriptor `d`, with an offset, sizes and strides of its own.
fn view_over(
    emit: &mut Emit<'_, '_, '_>,
    d: ValueId,
    source_rank: usize,
    offset: ValueId,
    sizes: &[ValueId],
    strides: &[ValueId],
    ty: TypeId,
) -> ValueId {
    let (alloc, aligned) = (
        emit.field(d, source_rank, ALLOC),
        emit.field(d, source_rank, ALIGNED),
    );
    let made = emit.make_descriptor(alloc, aligned, offset, sizes, strides);
    emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(ty),
    )
}

fn lower_rank(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else {
        return None;
    };
    let rank = shape_of(rw, m)?.dims.len();
    let c = Emit::new(rw, op).constant(rank as i64);
    rw.replace(op, &[c])
}

/// `memref.realloc %m(%n)`: `@realloc(aligned, bytes)`, a descriptor of the new size over what it returns.
fn lower_realloc(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&src, dynamic) = given.split_first()?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let from = plain(shape_of(rw, src)?)?;
    let to = plain(shape_of_type(rw, ty)?)?;
    if from.dims.len() != 1 || to.dims.len() != 1 {
        return None;
    }
    let elem_bytes = bytes_of(rw, to.elem)?;
    let mut emit = Emit::new(rw, op);
    let sizes = emit.sizes_from(&to.dims, &mut dynamic.iter().copied())?;
    let bytes = emit.total_bytes(&sizes, elem_bytes);
    let d = emit.descriptor(src, 1);
    let old = emit.field(d, 1, ALLOC);
    let ptr = emit.ptr;
    let call = emit.call("realloc", &[old, bytes], Some(ptr));
    let address = emit.rw.results(call)[0];
    let made = emit.build(address, &to.dims, &sizes, None)?;
    let m = emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(ty),
    );
    rw.replace(op, &[m])
}

fn lower_transpose(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [src] = operands(rw, op)[..] else {
        return None;
    };
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = shape_of(rw, src)?;
    let rank = shape.dims.len();
    let perm = int_list(rw, op, "permutation")?;
    if perm.len() != rank || perm.iter().any(|&p| p < 0 || p as usize >= rank) {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(src, rank);
    let offset = match emit.offset(d, &shape) {
        Some(o) => o,
        None => emit.constant(0),
    };
    let mut sizes = Vec::new();
    let mut strides = Vec::new();
    for &p in &perm {
        sizes.push(emit.size(d, &shape, p as usize)?);
        strides.push(emit.stride(d, &shape, p as usize)?);
    }
    let view = view_over(&mut emit, d, rank, offset, &sizes, &strides, ty);
    rw.replace(op, &[view])
}

fn groups_of(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Vec<Vec<usize>>> {
    match rw.m().attr(op, "reassociation")? {
        AttrValue::List(groups, _) => groups
            .iter()
            .map(|g| match g {
                AttrValue::List(items, _) => items
                    .iter()
                    .map(|e| match e {
                        AttrValue::Int(id, _) => rw
                            .module()
                            .get_int(*id)
                            .and_then(|n| usize::try_from(n).ok()),
                        _ => None,
                    })
                    .collect(),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// `memref.collapse_shape`: a group of dimensions is one, as large as they are together, stepping as the last of them does.
fn lower_collapse(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [src] = operands(rw, op)[..] else {
        return None;
    };
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = shape_of(rw, src)?;
    let rank = shape.dims.len();
    let groups = groups_of(rw, op)?;
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(src, rank);
    let offset = match emit.offset(d, &shape) {
        Some(o) => o,
        None => emit.constant(0),
    };
    let (mut sizes, mut strides) = (Vec::new(), Vec::new());
    for g in &groups {
        let mut size = emit.size(d, &shape, *g.first()?)?;
        for &k in &g[1..] {
            let next = emit.size(d, &shape, k)?;
            size = emit.binary("arith.muli", size, next);
        }
        sizes.push(size);
        strides.push(emit.stride(d, &shape, *g.last()?)?);
    }
    let view = view_over(&mut emit, d, rank, offset, &sizes, &strides, ty);
    rw.replace(op, &[view])
}

/// `memref.expand_shape`: a dimension is several, the last stepping as it did and each before it by the sizes after.
fn lower_expand(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&src, dynamic) = given.split_first()?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = shape_of(rw, src)?;
    let to = shape_of_type(rw, ty)?;
    let rank = shape.dims.len();
    let groups = groups_of(rw, op)?;
    let entries = entry_list(rw, op, "static_output_shape");
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(src, rank);
    let offset = match emit.offset(d, &shape) {
        Some(o) => o,
        None => emit.constant(0),
    };
    // the sizes of the result: the ones written, or the next value
    let mut values = dynamic.iter().copied();
    let mut sizes: Vec<ValueId> = Vec::new();
    for k in 0..to.dims.len() {
        let written = entries.as_ref().and_then(|e| e.get(k)).copied().flatten();
        sizes.push(match (written, &to.dims[k]) {
            (Some(n), _) => emit.constant(n),
            (None, Dim::Fixed(n)) => emit.constant(i64::try_from(*n).ok()?),
            (None, _) => values.next()?,
        });
    }
    let mut strides = vec![ValueId::INVALID; to.dims.len()];
    for (g, group) in groups.iter().enumerate() {
        let mut stride = emit.stride(d, &shape, g)?;
        for &k in group.iter().rev() {
            strides[k] = stride;
            stride = emit.binary("arith.muli", stride, sizes[k]);
        }
    }
    if strides.iter().any(|s| *s == ValueId::INVALID) {
        return None;
    }
    let view = view_over(&mut emit, d, rank, offset, &sizes, &strides, ty);
    rw.replace(op, &[view])
}

/// `memref.reshape %src(%shape)`: the sizes are read from the shape memref, the strides are those of a row-major buffer.
fn lower_reshape(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [src, shape_m] = operands(rw, op)[..] else {
        return None;
    };
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = plain(shape_of(rw, src)?)?;
    let to = plain(shape_of_type(rw, ty)?)?;
    let shape_shape = shape_of(rw, shape_m)?;
    let rank = shape.dims.len();
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(src, rank);
    let offset = emit.constant(0);
    let mut sizes = Vec::new();
    for k in 0..to.dims.len() {
        let at = emit.constant(k as i64);
        let address = emit.element(shape_m, &shape_shape, &[at])?;
        let index = emit.index;
        sizes.push(emit.make(OpSpec::new("llvm.load").operand(address).result(index)));
    }
    let strides = emit.strides_of(&to.dims, &sizes)?;
    let view = view_over(&mut emit, d, rank, offset, &sizes, &strides, ty);
    rw.replace(op, &[view])
}

/// `memref.reinterpret_cast`: the buffer of the source with the offset, sizes and strides written.
fn lower_reinterpret_cast(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&src, dynamic) = given.split_first()?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = shape_of(rw, src)?;
    let rank = shape.dims.len();
    let lists = [
        entry_list(rw, op, "static_offsets")?,
        entry_list(rw, op, "static_sizes")?,
        entry_list(rw, op, "static_strides")?,
    ];
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(src, rank);
    let mut values = dynamic.iter().copied();
    let mut rows: Vec<Vec<ValueId>> = Vec::new();
    for list in &lists {
        let mut row = Vec::new();
        for entry in list {
            row.push(match entry {
                Some(n) => emit.constant(*n),
                None => values.next()?,
            });
        }
        rows.push(row);
    }
    let offset = *rows[0].first()?;
    let view = view_over(&mut emit, d, rank, offset, &rows[1], &rows[2], ty);
    rw.replace(op, &[view])
}

/// `memref.view %bytes[%shift][sizes]`: the buffer moved on by the shift, seen as the elements of the result.
fn lower_view(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&src, dynamic) = given.split_first()?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let from = plain(shape_of(rw, src)?)?;
    let to = plain(shape_of_type(rw, ty)?)?;
    let shift_entries = entry_list(rw, op, "static_byte_shift")?;
    let mut emit = Emit::new(rw, op);
    let mut values = dynamic.iter().copied();
    let shift = match shift_entries.first()? {
        Some(n) => emit.constant(*n),
        None => values.next()?,
    };
    let sizes = emit.sizes_from(&to.dims, &mut values)?;
    let d = emit.descriptor(src, 1);
    let aligned = emit.field(d, 1, ALIGNED);
    let bytes_elem = emit
        .rw
        .ctx()
        .intern_attr(AttrValue::Type(from.elem, TokenSpanIndex::INVALID));
    let ptr = emit.ptr;
    let address = emit.make(
        OpSpec::new("llvm.getelementptr")
            .operands(&[aligned, shift])
            .result(ptr)
            .attr("elem_type", bytes_elem)
            .attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(emit.rw.ctx(), emit.rw.module())),
    );
    let made = emit.build(address, &to.dims, &sizes, None)?;
    let m = emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(ty),
    );
    rw.replace(op, &[m])
}

/// `memref.from_ptr %ptr, %len : memref<?xT>`: wraps a raw pointer and element count as a contiguous 1D descriptor.
fn lower_from_ptr(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [ptr, len] = operands(rw, op)[..] else {
        return None;
    };
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let to = plain(shape_of_type(rw, ty)?)?;
    if to.dims.len() != 1 {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let made = emit.build(ptr, &to.dims, &[len], None)?;
    let m = emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(ty),
    );
    rw.replace(op, &[m])
}

/// `memref.as_ptr %m : memref<?xT>`: extracts the aligned `!llvm.ptr` directly without `ptrtoint`/`inttoptr`.
fn lower_as_ptr(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else {
        return None;
    };
    let rank = shape_of(rw, m)?.dims.len();
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, rank);
    let aligned = emit.field(d, rank, ALIGNED);
    rw.replace(op, &[aligned])
}

/// `memref.copy` between views: one loop over `0 .. size₀·size₁·…`, the position worked out from the counter, the
/// element read through one memref and written through the other.
fn lower_copy_loop(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [src, dst] = operands(rw, op)[..] else {
        return None;
    };
    let (from, to) = (shape_of(rw, src)?, shape_of(rw, dst)?);
    let rank = from.dims.len();
    if rank != to.dims.len() || from.elem != to.elem {
        return None;
    }
    let (block, next) = (rw.module().op(op).parent, rw.module().op(op).next);
    if !block.is_valid() || !next.is_valid() {
        return None;
    }
    let region = rw.module().block(block).parent;
    let index = rw.ctx().intern_type(Type::Index);
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let end = rw.split_block(next);
    let cond = rw.create_block(region, Some(block), &[index]);
    let body = rw.create_block(region, Some(cond), &[]);
    let counter = rw.block_args(cond)[0];

    // how many elements there are, and the first counter
    let (zero, total) = {
        let mut emit = Emit::new(rw, op);
        let d = emit.descriptor(src, rank);
        let mut total = emit.constant(1);
        for k in 0..rank {
            let size = emit.size(d, &from, k)?;
            total = emit.binary("arith.muli", total, size);
        }
        (emit.constant(0), total)
    };
    let slt = rw.module().intern_string("slt");
    let predicate = rw
        .ctx()
        .intern_attr(AttrValue::Str(slt, TokenSpanIndex::INVALID));
    let test = rw.create_at_end(
        cond,
        OpSpec::new("arith.cmpi")
            .operands(&[counter, total])
            .result(i1)
            .attr("predicate", predicate),
    );
    let go = rw.results(test)[0];
    rw.create_at_end(
        cond,
        OpSpec::new("cf.cond_br")
            .operand(go)
            .successor(body, &[])
            .successor(end, &[]),
    );

    // the body: where the counter is, the element there copied, the counter moved on
    let marker = rw.create_at_end(
        body,
        OpSpec::new("arith.constant").result(index).attr("value", {
            let id = rw.module().intern_int(0);
            let inner = rw
                .ctx()
                .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            rw.ctx().intern_attr(AttrValue::Typed {
                value: inner,
                ty: index,
                span: TokenSpanIndex::INVALID,
            })
        }),
    );
    let advanced = {
        let mut emit = Emit::new(rw, marker);
        let d = emit.descriptor(src, rank);
        let mut remaining = counter;
        let mut at = vec![counter; rank];
        for k in (0..rank).rev() {
            let size = emit.size(d, &from, k)?;
            at[k] = emit.binary("arith.remsi", remaining, size);
            remaining = emit.binary("arith.divsi", remaining, size);
        }
        let read = emit.element(src, &from, &at)?;
        let write = emit.element(dst, &to, &at)?;
        let value = emit.make(OpSpec::new("llvm.load").operand(read).result(from.elem));
        emit.make_store(value, write);
        let one = emit.constant(1);
        emit.binary("arith.addi", counter, one)
    };
    rw.create_at_end(body, OpSpec::new("cf.br").successor(cond, &[advanced]));
    rw.erase(marker);
    rw.create_at_end(block, OpSpec::new("cf.br").successor(cond, &[zero]));
    rw.erase(op)
}

/// `memref.global`: the same symbol, as the bytes it takes.
fn lower_global(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let ty = match rw.m().attr(op, "type")? {
        AttrValue::Type(ty, _) => *ty,
        _ => return None,
    };
    let shape = shape_of_type(rw, ty)?;
    bytes_of(rw, shape.elem)?;
    let count = shape
        .dims
        .iter()
        .try_fold(1i64, |n, d| n.checked_mul(i64::try_from(d.value()?).ok()?))?;
    let held = rw.ctx().intern_type(Type::Array { elem: shape.elem, len: Dim::Fixed(u64::try_from(count).ok()?) });
    let held = rw.ctx().intern_attr(AttrValue::Type(held, TokenSpanIndex::INVALID));
    let initial = rw.m().attr(op, "initial_value").cloned().map(|a| rw.ctx().intern_attr(a));
    rw.modify(op, |m| {
        m.rename("llvm.mlir.global");
        m.set_attr("global_type", held);
        if let Some(v) = initial {
            m.set_attr("value", v);
            m.remove_attr("initial_value");
        }
        m.remove_attr("type");
    })
}

/// `memref.get_global @t`: a descriptor over the address of the bytes.
fn lower_get_global(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let shape = plain(shape_of_type(rw, ty)?)?;
    let name = rw.m().attr(op, "name")?.clone();
    let name = rw.ctx().intern_attr(name);
    let mut emit = Emit::new(rw, op);
    let ptr = emit.ptr;
    let address = emit.make(
        OpSpec::new("llvm.mlir.addressof")
            .result(ptr)
            .attr("global_name", name),
    );
    let sizes = emit.sizes_from(&shape.dims, &mut std::iter::empty())?;
    let made = emit.build(address, &shape.dims, &sizes, None)?;
    let m = emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(ty),
    );
    rw.replace(op, &[m])
}

/// `memref.atomic_rmw kind %v, %m[idx]`: `llvm.atomicrmw` on the address of the element.
fn lower_atomic_rmw(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let [value, m, indices @ ..] = given.as_slice() else {
        return None;
    };
    let shape = shape_of(rw, *m)?;
    if indices.len() != shape.dims.len() {
        return None;
    }
    let ty = rw.module().value(*value).ty;
    let kind = match rw.m().attr(op, "kind")? {
        AttrValue::Str(s, _) => rw.module().get_string(*s).to_owned(),
        AttrValue::Id(i, _) => rw.module().get_ident(*i).to_owned(),
        _ => return None,
    };
    // LLVM has no `atomicrmw` of a product: read, multiply and swap in with `llvm.cmpxchg`, until nobody got in between
    let Some(code) = crate::parser::dialects::llvm::build::atomic_bin_op(&kind) else {
        let mut emit = Emit::new(rw, op);
        let at = emit.element(*m, &shape, indices)?;
        return atomic_cas_loop(rw, op, &kind, *value, at, ty);
    };
    let [(k0, v0), (k1, v1)] = crate::parser::dialects::llvm::build::atomic_attrs(rw.ctx(), rw.module(), code);
    let mut emit = Emit::new(rw, op);
    let at = emit.element(*m, &shape, indices)?;
    rw.replace_with(
        op,
        OpSpec::new("llvm.atomicrmw")
            .operands(&[at, *value])
            .result(ty)
            .attr(k0, v0)
            .attr(k1, v1),
    )
}

/// An integer attribute `n` of the integer type `ty` (`1 : i1`).
fn typed_int(rw: &Rewriter<'_, '_>, n: i64, ty: TypeId) -> crate::parser::ir::ids::AttrId {
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID })
}

/// `%old = memref.atomic_rmw muli %v, %m[%i]` where LLVM has no operation for the kind: the address is read once, and then
///
/// ```text
/// %old = scf.while (%cur = %first) : (iN) -> iN {
///   %new = arith.muli %cur, %v
///   %pair = llvm.cmpxchg %at, %cur, %new seq_cst seq_cst
///   %seen, %swapped = the two parts of %pair
///   scf.condition(!%swapped) (%swapped ? %cur : %seen)      // left with the value that was there when the swap worked
/// } do { ^bb(%next): scf.yield %next }
/// ```
///
/// `cmpxchg` takes integers, so a float (`mulf`) goes through its bits (`llvm.bitcast` there and back).
fn atomic_cas_loop(rw: &mut Rewriter<'_, '_>, op: OpId, kind: &str, value: ValueId, at: ValueId, ty: TypeId) -> Outcome {
    let (mul, float) = match kind {
        "muli" => ("arith.muli", false),
        "mulf" => ("arith.mulf", true),
        _ => return None,
    };
    let width = match rw.ctx().get_type(ty.base())? {
        Type::Integer(n) if !float => *n,
        Type::Float(k) if float => k.width(),
        _ => return None,
    };
    let bits = rw.ctx().intern_type(Type::Integer(width));
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let pair = {
        let fields = [bits, i1]
            .iter()
            .enumerate()
            .map(|(i, &t)| Field { name: rw.module().intern_string(&i.to_string()), ty: t })
            .collect();
        rw.ctx().intern_type(Type::Struct { fields, layout: crate::parser::ir::types::StructLayout::empty() })
    };
    let first = rw.create_before(op, OpSpec::new("llvm.load").operand(at).result(bits));
    let first = rw.results(first)[0];
    let looped = rw.create_before(op, OpSpec::new("scf.while").operand(first).result(bits));
    let (_, before) = rw.create_region(looped, &[bits]);
    let cur = rw.block_args(before)[0];
    let make = |rw: &mut Rewriter<'_, '_>, spec: OpSpec| {
        let made = rw.create_at_end(before, spec);
        rw.results(made)[0]
    };
    let current = if float { make(rw, OpSpec::new("llvm.bitcast").operand(cur).result(ty)) } else { cur };
    let product = make(rw, OpSpec::new(mul).operands(&[current, value]).result(ty));
    let new = if float { make(rw, OpSpec::new("llvm.bitcast").operand(product).result(bits)) } else { product };
    let seven = crate::parser::dialects::llvm::build::i64_attr(rw.ctx(), rw.module(), 7);
    let cas = make(
        rw,
        OpSpec::new("llvm.cmpxchg").operands(&[at, cur, new]).result(pair).attr("success_ordering", seven).attr("failure_ordering", seven),
    );
    let part = |rw: &mut Rewriter<'_, '_>, i: i64, t: TypeId| {
        let id = rw.module().intern_int(i128::from(i));
        let list = rw.ctx().intern_attr(AttrValue::DenseArray { elem: i64t, values: vec![AttrValue::Int(id, TokenSpanIndex::INVALID)], span: TokenSpanIndex::INVALID });
        make(rw, OpSpec::new("llvm.extractvalue").operand(cas).result(t).attr("position", list))
    };
    let (seen, swapped) = (part(rw, 0, bits), part(rw, 1, i1));
    let next = make(rw, OpSpec::new("arith.select").operands(&[swapped, cur, seen]).result(bits));
    let one = typed_int(rw, 1, i1);
    let one = make(rw, OpSpec::new("arith.constant").result(i1).attr("value", one));
    let again = make(rw, OpSpec::new("arith.xori").operands(&[swapped, one]).result(i1));
    rw.create_at_end(before, OpSpec::new("scf.condition").operands(&[again, next]));
    let (_, after) = rw.create_region(looped, &[bits]);
    let carried = rw.block_args(after)[0];
    rw.create_at_end(after, OpSpec::new("scf.yield").operand(carried));
    let old = rw.results(looped)[0];
    let old = if float {
        let back = rw.create_before(op, OpSpec::new("llvm.bitcast").operand(old).result(ty));
        rw.results(back)[0]
    } else {
        old
    };
    rw.replace(op, &[old])
}

/// `memref.generic_atomic_rmw %m[idx] { ^bb(%cur): … atomic_yield %new }`: read the element, run the body on it, and
/// try to swap the result in with `llvm.cmpxchg`; if another thread got there first, go round again with what it left.
fn lower_generic_atomic_rmw(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let (&m, indices) = given.split_first()?;
    let shape = shape_of(rw, m)?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    if indices.len() != shape.dims.len() {
        return None;
    }
    let elem = rw.module().value(result).ty;
    let body = *rw.module().op(op).regions.first()?;
    let entry = *rw.module().region(body).blocks.first()?;
    let body_blocks = rw.blocks_of(body);
    let (block, next) = (rw.module().op(op).parent, rw.module().op(op).next);
    if !block.is_valid() || !next.is_valid() {
        return None;
    }
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let end = rw.split_block(next);
    let done = rw.add_block_arg(end, elem);
    let at = Emit::new(rw, op).element(m, &shape, indices)?;
    let first = rw.create_before(op, OpSpec::new("llvm.load").operand(at).result(elem));
    let first = rw.results(first)[0];
    rw.inline_region_after(body, block);
    for b in body_blocks {
        let Some(term) = rw.terminator(b).filter(|&t| {
            let n = rw.module().op(t).name;
            rw.module().get_string(n) == "memref.atomic_yield"
        }) else {
            continue;
        };
        let new = operands(rw, term)[0];
        let current = rw.block_args(entry)[0];
        let pair = {
            let fields = [elem, i1]
                .iter()
                .enumerate()
                .map(|(i, &ty)| Field { name: rw.module().intern_string(&i.to_string()), ty })
                .collect();
            rw.ctx().intern_type(Type::Struct { fields, layout: crate::parser::ir::types::StructLayout::empty() })
        };
        let seven = crate::parser::dialects::llvm::build::i64_attr(rw.ctx(), rw.module(), 7);
        let cas = rw.create_before(
            term,
            OpSpec::new("llvm.cmpxchg")
                .operands(&[at, current, new])
                .result(pair)
                .attr("success_ordering", seven)
                .attr("failure_ordering", seven),
        );
        let pair_value = rw.results(cas)[0];
        let i64t = rw.ctx().intern_type(Type::Integer(64));
        let part = |rw: &mut Rewriter<'_, '_>, i: i64, ty: TypeId| {
            let id = rw.module().intern_int(i128::from(i));
            let list = rw.ctx().intern_attr(AttrValue::DenseArray { elem: i64t, values: vec![AttrValue::Int(id, TokenSpanIndex::INVALID)], span: TokenSpanIndex::INVALID });
            let e = rw.create_before(term, OpSpec::new("llvm.extractvalue").operand(pair_value).result(ty).attr("position", list));
            rw.results(e)[0]
        };
        let (seen, ok) = (part(rw, 0, elem), part(rw, 1, i1));
        rw.create_before(
            term,
            OpSpec::new("cf.cond_br")
                .operand(ok)
                .successor(end, &[new])
                .successor(entry, &[seen]),
        );
        rw.erase(term);
    }
    rw.create_at_end(block, OpSpec::new("cf.br").successor(entry, &[first]));
    rw.replace(op, &[done])
}

/// `memref.extract_aligned_pointer_as_index`: the aligned field as an integer.
fn lower_aligned_pointer(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else {
        return None;
    };
    let rank = shape_of(rw, m)?.dims.len();
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, rank);
    let aligned = emit.field(d, rank, ALIGNED);
    let index = emit.index;
    let address = emit.make(OpSpec::new("llvm.ptrtoint").operand(aligned).result(index));
    rw.replace(op, &[address])
}

/// `memref.extract_strided_metadata`: the buffer as a rank 0 memref, and the offset, sizes and strides as values.
fn lower_strided_metadata(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let [m] = operands(rw, op)[..] else {
        return None;
    };
    let results = rw.results(op);
    let base_ty = rw.module().value(*results.first()?).ty;
    let shape = shape_of(rw, m)?;
    let rank = shape.dims.len();
    let mut emit = Emit::new(rw, op);
    let d = emit.descriptor(m, rank);
    let offset = match emit.offset(d, &shape) {
        Some(o) => o,
        None => emit.constant(0),
    };
    let (alloc, aligned) = (emit.field(d, rank, ALLOC), emit.field(d, rank, ALIGNED));
    let zero = emit.constant(0);
    let desc_ty = emit.descriptor_ty(0);
    let made = emit.make(
        OpSpec::new("struct.make")
            .operands(&[alloc, aligned, zero])
            .result(desc_ty),
    );
    let base = emit.make(
        OpSpec::new("builtin.unrealized_conversion_cast")
            .operand(made)
            .result(base_ty),
    );
    let mut values = vec![base, offset];
    for k in 0..rank {
        values.push(emit.size(d, &shape, k)?);
    }
    for k in 0..rank {
        values.push(emit.stride(d, &shape, k)?);
    }
    rw.replace(op, &values)
}

/// `memref.dma_start %src[i…], %dst[j…], %n, %tag[k…]`: the `n` elements from the element at `i` to the element at `j`,
/// the bytes copied at once.
fn lower_dma_start(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let src = *given.first()?;
    let src_shape = shape_of(rw, src)?;
    let dst_at = 1 + src_shape.dims.len();
    let dst = *given.get(dst_at)?;
    let dst_shape = shape_of(rw, dst)?;
    let count = *given.get(dst_at + 1 + dst_shape.dims.len())?;
    if src_shape.elem != dst_shape.elem {
        return None;
    }
    let elem_bytes = bytes_of(rw, src_shape.elem)?;
    let (src_indices, dst_indices) = (
        given[1..dst_at].to_vec(),
        given[dst_at + 1..dst_at + 1 + dst_shape.dims.len()].to_vec(),
    );
    let mut emit = Emit::new(rw, op);
    let from = emit.element(src, &src_shape, &src_indices)?;
    let to = emit.element(dst, &dst_shape, &dst_indices)?;
    let width = emit.constant(elem_bytes);
    let bytes = emit.binary("arith.muli", count, width);
    emit.call("memcpy", &[to, from, bytes], None);
    rw.erase(op)
}

// MARK: For MLIR

/// What MLIR gets in place of the DMA ops (it cannot lower them itself): a copy between windows of the two memrefs, which MLIR has. The VM's lowering is a
/// `memcpy` of the pointers the descriptors hold, which MLIR has no descriptors for. Only a memref of one dimension is lowered; a DMA is synchronous here, so
/// the wait has nothing to wait for.
pub(super) fn mlir_patterns(set: &mut PatternSet) {
    set.on("memref.dma_start")
        .named("memref-dma-to-copy")
        .run(lower_dma_to_copy);
    set.on("memref.dma_wait")
        .named("memref-dma-wait-erased")
        .run(|rw, op| rw.erase(op));
    // MLIR has no atomic product either (its lowering of `atomic_rmw` fails on `mulf` and `muli`): a loop of `cmpxchg`
    set.on("memref.atomic_rmw")
        .named("memref-atomic-product-to-cas")
        .run(lower_atomic_product_for_mlir);
}

/// `memref.atomic_rmw muli %v, %m[%i]` for MLIR, which has no atomic product and whose `generic_atomic_rmw` cannot swap a float: the address of the
/// element is made from the pieces MLIR has (`extract_aligned_pointer_as_index` and `extract_strided_metadata`), and the loop is [`atomic_cas_loop`].
fn lower_atomic_product_for_mlir(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let kind = match rw.m().attr(op, "kind")? {
        AttrValue::Str(s, _) => rw.module().get_string(*s).to_owned(),
        AttrValue::Id(i, _) => rw.module().get_ident(*i).to_owned(),
        _ => return None,
    };
    if !matches!(kind.as_str(), "mulf" | "muli") {
        return None;
    }
    let given = operands(rw, op);
    let [value, m, indices @ ..] = given.as_slice() else {
        return None;
    };
    let shape = shape_of(rw, *m)?;
    if indices.len() != shape.dims.len() {
        return None;
    }
    let bytes = bytes_of(rw, shape.elem)?;
    let ty = rw.module().value(*value).ty;
    let index = rw.ctx().intern_type(Type::Index);
    let ptr = rw.ctx().intern_type(Type::Ptr);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let base_ty = rw.ctx().intern_type(Type::Memref { elem: shape.elem, dims: smallvec![], attrs: crate::parser::ir::ids::AttrId::INVALID });
    let mut meta = OpSpec::new("memref.extract_strided_metadata").operand(*m).result(base_ty).result(index);
    for _ in 0..shape.dims.len() * 2 {
        meta = meta.result(index);
    }
    let meta = rw.create_before(op, meta);
    let parts = rw.results(meta);
    let (offset, strides) = (parts[1], &parts[2 + shape.dims.len()..]);
    let aligned = rw.create_before(op, OpSpec::new("memref.extract_aligned_pointer_as_index").operand(*m).result(index));
    let aligned = rw.results(aligned)[0];
    let mut make = |rw: &mut Rewriter<'_, '_>, name: &'static str, operands: &[ValueId], ty: TypeId| {
        let made = rw.create_before(op, OpSpec::new(name).operands(operands).result(ty));
        rw.results(made)[0]
    };
    let mut linear = offset;
    for (&i, &stride) in indices.iter().zip(strides) {
        let step = make(rw, "arith.muli", &[i, stride], index);
        linear = make(rw, "arith.addi", &[linear, step], index);
    }
    let width = typed_int(rw, bytes, index);
    let width = rw.constant(op, width, index);
    let offset_bytes = make(rw, "arith.muli", &[linear, width], index);
    let address = make(rw, "arith.addi", &[aligned, offset_bytes], index);
    let address = make(rw, "arith.index_cast", &[address], i64t);
    let at = make(rw, "llvm.inttoptr", &[address], ptr);
    let _ = &mut make;
    atomic_cas_loop(rw, op, &kind, *value, at, ty)
}

/// `memref.dma_start %src[%i], %dst[%j], %n, %tag[%k]`: `%n` elements from `%i` to `%j`, as `memref.copy` of two `memref.subview`s.
fn lower_dma_to_copy(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands(rw, op);
    let [src, i, dst, j, n, _tag, _k] = given[..] else {
        return None;
    };
    let (src_shape, dst_shape) = (shape_of(rw, src)?, shape_of(rw, dst)?);
    if src_shape.dims.len() != 1 || dst_shape.dims.len() != 1 || src_shape.elem != dst_shape.elem {
        return None;
    }
    let elem = src_shape.elem;
    let window = |rw: &mut Rewriter<'_, '_>, of: ValueId, at: ValueId| {
        let unit = |rw: &Rewriter<'_, '_>| rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        let one = {
            let id = rw.module().intern_int(1);
            rw.ctx()
                .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID))
        };
        let (offsets, sizes, strides) = (
            rw.ctx().intern_attr(AttrValue::List(
                vec![rw.ctx().get_attr(unit(rw)).cloned().unwrap_or(AttrValue::Unit(TokenSpanIndex::INVALID))],
                TokenSpanIndex::INVALID,
            )),
            rw.ctx().intern_attr(AttrValue::List(
                vec![rw.ctx().get_attr(unit(rw)).cloned().unwrap_or(AttrValue::Unit(TokenSpanIndex::INVALID))],
                TokenSpanIndex::INVALID,
            )),
            rw.ctx().intern_attr(AttrValue::List(
                vec![rw.ctx().get_attr(one).cloned().unwrap_or(AttrValue::Unit(TokenSpanIndex::INVALID))],
                TokenSpanIndex::INVALID,
            )),
        );
        // `memref<?xT, strided<[1], offset: ?>>`: what a window of a one dimensional memref is
        let ty = crate::parser::dialects::memref::strided_memref(
            rw.ctx(),
            rw.module(),
            elem,
            smallvec![Dim::Dynamic],
            vec![Some(1)],
            None,
        );
        let view = rw.create_before(
            op,
            OpSpec::new("memref.subview")
                .operands(&[of, at, n])
                .result(ty)
                .attr("static_offsets", offsets)
                .attr("static_sizes", sizes)
                .attr("static_strides", strides),
        );
        rw.results(view)[0]
    };
    let from = window(rw, src, i);
    let to = window(rw, dst, j);
    rw.create_before(op, OpSpec::new("memref.copy").operands(&[from, to]));
    rw.erase(op)
}
