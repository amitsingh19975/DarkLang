//! `memref`: memory of a shape.

use std::panic::Location;

use super::super::{Builder, OpBuilder, Ty, Value};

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
}
