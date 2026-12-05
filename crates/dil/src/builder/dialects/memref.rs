//! `memref`: memory of a shape.

use std::panic::Location;

use super::super::{Attr, Builder, OpBuilder, Ty, Value};

/// The `memref` dialect.
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let f32 = b.f32();
/// let (buf, index) = (b.memref(&[-1], f32), b.index());
/// b.func("fill").arg("m", buf).arg("n", index).define(|b, a| {
///     let zero = b.const_float(f32, 0.0);
///     let i = b.const_index(0);
///     b.store(zero, a[0], &[i]);
/// });
/// ```
pub trait MemrefOps {
    /// `memref.alloc(%sizes) : T`: one size per `?` dimension.
    fn alloc(&mut self, ty: Ty, sizes: &[Value]) -> Value;
    /// `memref.alloca(%sizes) : T`: freed when the function returns.
    fn alloca(&mut self, ty: Ty, sizes: &[Value]) -> Value;
    fn dealloc(&mut self, m: Value);
    /// `memref.load %m[%i, …]`
    fn load(&mut self, m: Value, indices: &[Value]) -> Value;
    /// `memref.store %v, %m[%i, …]`
    fn store(&mut self, v: Value, m: Value, indices: &[Value]);
    /// `memref.dim %m, %i`: the size of dimension `i`, as an `index`.
    fn dim(&mut self, m: Value, dimension: Value) -> Value;
    /// `memref.cast %m : S to D`
    fn memref_cast(&mut self, m: Value, to: Ty) -> Value;
    /// `memref.copy %src, %dst`
    fn copy(&mut self, src: Value, dst: Value);
    /// `memref.rank %m`.
    fn rank(&mut self, m: Value) -> Value;
    /// `memref.transpose %m [perm] : S to D`.
    fn transpose(&mut self, m: Value, permutation: &[i64], to: Ty) -> Value;
    /// `memref.collapse_shape %m [[0, 1], [2]] : S into D`.
    fn collapse_shape(&mut self, m: Value, groups: &[&[i64]], to: Ty) -> Value;
    /// `memref.expand_shape %m [[0, 1], [2]] [sizes] : S into D`; the sizes are the result's, a value for a `?`.
    fn expand_shape(&mut self, m: Value, groups: &[&[i64]], sizes: &[IntOrValue], to: Ty) -> Value;
    /// `memref.realloc %m(%size) : S to D`: the old buffer is consumed.
    fn realloc(&mut self, m: Value, size: Option<Value>, to: Ty) -> Value;
    /// `memref.atomic_rmw kind %v, %m[idx]`: the old value comes back.
    fn atomic_rmw(&mut self, kind: &str, v: Value, m: Value, indices: &[Value]) -> Value;
    /// `memref.from_ptr %ptr, %len : memref<?xT>`: wraps a raw pointer and element count as a contiguous 1D memref.
    fn from_ptr(&mut self, ptr: Value, len: Value, to: Ty) -> Value;
    /// `memref.as_ptr %m : memref<...>`: extracts the aligned base pointer as `!llvm.ptr`.
    fn as_ptr(&mut self, m: Value) -> Value;
}

impl Builder {
    fn allocation(
        &mut self,
        name: &'static str,
        ty: Ty,
        sizes: &[Value],
        at: &'static Location<'static>,
    ) -> Value {
        if sizes.iter().any(|s| s.is_poison()) {
            return Value::POISON;
        }
        let Some(shape) = self.shape_of(ty, true) else {
            let found = self.type_string(ty);
            self.fail(
                Some(name),
                format!("expected a memref type, found {found}"),
                at,
            );
            return Value::POISON;
        };
        if !self.check_sizes(name, sizes, &shape, at) {
            return Value::POISON;
        }
        OpBuilder::start(self, name, at)
            .operands(sizes)
            .result(ty)
            .build()
            .one()
    }
}

impl MemrefOps for Builder {
    #[track_caller]
    fn alloc(&mut self, ty: Ty, sizes: &[Value]) -> Value {
        let at = Location::caller();
        self.allocation("memref.alloc", ty, sizes, at)
    }

    #[track_caller]
    fn alloca(&mut self, ty: Ty, sizes: &[Value]) -> Value {
        let at = Location::caller();
        self.allocation("memref.alloca", ty, sizes, at)
    }

    #[track_caller]
    fn dealloc(&mut self, m: Value) {
        let at = Location::caller();
        if m.is_poison() || self.expect_shaped("memref.dealloc", m, true, at).is_none() {
            return;
        }
        OpBuilder::start(self, "memref.dealloc", at)
            .operand(m)
            .build();
    }

    #[track_caller]
    fn load(&mut self, m: Value, indices: &[Value]) -> Value {
        let at = Location::caller();
        if m.is_poison() || indices.iter().any(|i| i.is_poison()) {
            return Value::POISON;
        }
        let Some(shape) = self.expect_shaped("memref.load", m, true, at) else {
            return Value::POISON;
        };
        if !self.check_indices("memref.load", indices, shape.rank(), at) {
            return Value::POISON;
        }
        OpBuilder::start(self, "memref.load", at)
            .operand(m)
            .operands(indices)
            .result(shape.elem)
            .build()
            .one()
    }

    #[track_caller]
    fn store(&mut self, v: Value, m: Value, indices: &[Value]) {
        let at = Location::caller();
        if v.is_poison() || m.is_poison() || indices.iter().any(|i| i.is_poison()) {
            return;
        }
        let Some(shape) = self.expect_shaped("memref.store", m, true, at) else {
            return;
        };
        if v.ty != shape.elem {
            let (have, want) = (self.type_string(v.ty), self.type_string(shape.elem));
            self.fail(
                Some("memref.store"),
                format!("the value is {have}, the memref holds {want}"),
                at,
            );
            return;
        }
        if !self.check_indices("memref.store", indices, shape.rank(), at) {
            return;
        }
        OpBuilder::start(self, "memref.store", at)
            .operand(v)
            .operand(m)
            .operands(indices)
            .build();
    }

    #[track_caller]
    fn dim(&mut self, m: Value, dimension: Value) -> Value {
        let at = Location::caller();
        if m.is_poison() || dimension.is_poison() {
            return Value::POISON;
        }
        if self.expect_shaped("memref.dim", m, true, at).is_none() {
            return Value::POISON;
        }
        if !self.is_index(dimension.ty) {
            let found = self.type_string(dimension.ty);
            self.fail(
                Some("memref.dim"),
                format!("the dimension must be an `index`, found {found}"),
                at,
            );
            return Value::POISON;
        }
        let index = self.index();
        OpBuilder::start(self, "memref.dim", at)
            .operand(m)
            .operand(dimension)
            .result(index)
            .build()
            .one()
    }

    #[track_caller]
    fn memref_cast(&mut self, m: Value, to: Ty) -> Value {
        let at = Location::caller();
        if m.is_poison() {
            return Value::POISON;
        }
        let Some(from) = self.expect_shaped("memref.cast", m, true, at) else {
            return Value::POISON;
        };
        let Some(dest) = self.shape_of(to, true) else {
            let found = self.type_string(to);
            self.fail(
                Some("memref.cast"),
                format!("expected a memref type, found {found}"),
                at,
            );
            return Value::POISON;
        };
        if !self.check_cast("memref.cast", &from, &dest, at) {
            return Value::POISON;
        }
        OpBuilder::start(self, "memref.cast", at)
            .operand(m)
            .result(to)
            .build()
            .one()
    }

    #[track_caller]
    fn copy(&mut self, src: Value, dst: Value) {
        let at = Location::caller();
        if src.is_poison() || dst.is_poison() {
            return;
        }
        let (Some(a), Some(b)) = (
            self.expect_shaped("memref.copy", src, true, at),
            self.expect_shaped("memref.copy", dst, true, at),
        ) else {
            return;
        };
        if (a.elem != b.elem || a.rank() != b.rank()) && !self.check_cast("memref.copy", &a, &b, at)
        {
            return;
        }
        OpBuilder::start(self, "memref.copy", at)
            .operand(src)
            .operand(dst)
            .build();
    }

    #[track_caller]
    fn rank(&mut self, m: Value) -> Value {
        let at = Location::caller();
        if m.is_poison() {
            return Value::POISON;
        }
        if self.expect_shaped("memref.rank", m, true, at).is_none() {
            return Value::POISON;
        }
        let index = self.index();
        OpBuilder::start(self, "memref.rank", at)
            .operand(m)
            .result(index)
            .build()
            .one()
    }

    #[track_caller]
    fn transpose(&mut self, m: Value, permutation: &[i64], to: Ty) -> Value {
        let at = Location::caller();
        if m.is_poison() {
            return Value::POISON;
        }
        let Some(from) = self.expect_shaped("memref.transpose", m, true, at) else {
            return Value::POISON;
        };
        let mut sorted = permutation.to_vec();
        sorted.sort_unstable();
        if !sorted.iter().copied().eq(0..from.rank() as i64) {
            self.fail(
                Some("memref.transpose"),
                format!(
                    "{permutation:?} is not a permutation of 0 to {}",
                    from.rank().saturating_sub(1)
                ),
                at,
            );
            return Value::POISON;
        }
        OpBuilder::start(self, "memref.transpose", at)
            .operand(m)
            .attr(
                "permutation",
                Attr::list(permutation.iter().map(|&p| Attr::int(p))),
            )
            .result(to)
            .build()
            .one()
    }

    #[track_caller]
    fn collapse_shape(&mut self, m: Value, groups: &[&[i64]], to: Ty) -> Value {
        let at = Location::caller();
        if m.is_poison() {
            return Value::POISON;
        }
        if self
            .expect_shaped("memref.collapse_shape", m, true, at)
            .is_none()
        {
            return Value::POISON;
        }
        OpBuilder::start(self, "memref.collapse_shape", at)
            .operand(m)
            .attr("reassociation", reassociation(groups))
            .result(to)
            .build()
            .one()
    }

    #[track_caller]
    fn expand_shape(&mut self, m: Value, groups: &[&[i64]], sizes: &[IntOrValue], to: Ty) -> Value {
        let at = Location::caller();
        if m.is_poison() {
            return Value::POISON;
        }
        if self
            .expect_shaped("memref.expand_shape", m, true, at)
            .is_none()
        {
            return Value::POISON;
        }
        let mut op = OpBuilder::start(self, "memref.expand_shape", at).operand(m);
        let mut entries = Vec::new();
        for size in sizes {
            match size {
                IntOrValue::Int(n) => entries.push(Attr::int(*n)),
                IntOrValue::Value(v) => {
                    op = op.operand(*v);
                    entries.push(Attr::unit());
                }
            }
        }
        op.attr("reassociation", reassociation(groups))
            .attr("static_output_shape", Attr::list(entries))
            .result(to)
            .build()
            .one()
    }

    #[track_caller]
    fn realloc(&mut self, m: Value, size: Option<Value>, to: Ty) -> Value {
        let at = Location::caller();
        if m.is_poison() || size.is_some_and(|s| s.is_poison()) {
            return Value::POISON;
        }
        if self.expect_shaped("memref.realloc", m, true, at).is_none() {
            return Value::POISON;
        }
        let mut op = OpBuilder::start(self, "memref.realloc", at).operand(m);
        if let Some(size) = size {
            op = op.operand(size);
        }
        op.result(to).build().one()
    }

    #[track_caller]
    fn atomic_rmw(&mut self, kind: &str, v: Value, m: Value, indices: &[Value]) -> Value {
        let at = Location::caller();
        if v.is_poison() || m.is_poison() || indices.iter().any(|i| i.is_poison()) {
            return Value::POISON;
        }
        if self
            .expect_shaped("memref.atomic_rmw", m, true, at)
            .is_none()
        {
            return Value::POISON;
        }
        OpBuilder::start(self, "memref.atomic_rmw", at)
            .operand(v)
            .operand(m)
            .operands(indices)
            .attr("kind", Attr::str(kind))
            .result(v.ty)
            .build()
            .one()
    }

    #[track_caller]
    fn from_ptr(&mut self, ptr: Value, len: Value, to: Ty) -> Value {
        let at = Location::caller();
        if ptr.is_poison() || len.is_poison() {
            return Value::POISON;
        }
        if !self.is_index(len.ty) {
            let found = self.type_string(len.ty);
            self.fail(
                Some("memref.from_ptr"),
                format!("the length must be an `index`, found {found}"),
                at,
            );
            return Value::POISON;
        }
        let Some(shape) = self.shape_of(to, true) else {
            let found = self.type_string(to);
            self.fail(
                Some("memref.from_ptr"),
                format!("expected a 1D memref type, found {found}"),
                at,
            );
            return Value::POISON;
        };
        if shape.rank() != 1 {
            self.fail(
                Some("memref.from_ptr"),
                format!("expected a 1D memref type, found rank {}", shape.rank()),
                at,
            );
            return Value::POISON;
        }
        OpBuilder::start(self, "memref.from_ptr", at)
            .operand(ptr)
            .operand(len)
            .result(to)
            .build()
            .one()
    }

    #[track_caller]
    fn as_ptr(&mut self, m: Value) -> Value {
        let at = Location::caller();
        if m.is_poison() {
            return Value::POISON;
        }
        if self.expect_shaped("memref.as_ptr", m, true, at).is_none() {
            return Value::POISON;
        }
        let ptr = self.ptr();
        OpBuilder::start(self, "memref.as_ptr", at)
            .operand(m)
            .result(ptr)
            .build()
            .one()
    }
}

/// A size in a shape: a number written, or a value known when the program runs.
#[derive(Debug, Clone, Copy)]
pub enum IntOrValue {
    Int(i64),
    Value(Value),
}

fn reassociation(groups: &[&[i64]]) -> Attr {
    Attr::list(
        groups
            .iter()
            .map(|g| Attr::list(g.iter().map(|&d| Attr::int(d)))),
    )
}
