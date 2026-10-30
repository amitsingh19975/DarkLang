//! `tensor`: immutable values of a shape.

use std::panic::Location;

use super::super::{Builder, OpBuilder, Ty, Value};

/// The `tensor` dialect.
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let f32 = b.f32();
/// let t = b.tensor(&[4], f32);
/// b.func("first").arg("t", t).returns(&[f32]).define(|b, a| {
///     let zero = b.const_index(0);
///     b.extract(a[0], &[zero])
/// });
/// ```
pub trait TensorOps {
    /// `tensor.empty(%sizes) : T`: one size per `?` dimension.
    fn empty(&mut self, ty: Ty, sizes: &[Value]) -> Value;
    /// `tensor.extract %t[%i, …]`
    fn extract(&mut self, t: Value, indices: &[Value]) -> Value;
    /// `tensor.insert %v into %t[%i, …]`: the tensor with that element replaced.
    fn insert(&mut self, v: Value, t: Value, indices: &[Value]) -> Value;
    /// `tensor.splat %v : T`
    fn splat(&mut self, v: Value, ty: Ty) -> Value;
    /// `tensor.from_elements %a, %b : T`: as many values as the type holds.
    fn from_elements(&mut self, elements: &[Value], ty: Ty) -> Value;
    /// `tensor.dim %t, %i`
    fn tensor_dim(&mut self, t: Value, dimension: Value) -> Value;
    /// `tensor.cast %t : S to D`
    fn tensor_cast(&mut self, t: Value, to: Ty) -> Value;
}

impl TensorOps for Builder {
    #[track_caller]
    fn empty(&mut self, ty: Ty, sizes: &[Value]) -> Value {
        let at = Location::caller();
        if sizes.iter().any(|s| s.is_poison()) {
            return Value::POISON;
        }
        let Some(shape) = self.shape_of(ty, false) else {
            let found = self.type_string(ty);
            self.fail(
                Some("tensor.empty"),
                format!("expected a tensor type, found {found}"),
                at,
            );
            return Value::POISON;
        };
        if !self.check_sizes("tensor.empty", sizes, &shape, at) {
            return Value::POISON;
        }
        OpBuilder::start(self, "tensor.empty", at)
            .operands(sizes)
            .result(ty)
            .build()
            .one()
    }

    #[track_caller]
    fn extract(&mut self, t: Value, indices: &[Value]) -> Value {
        let at = Location::caller();
        if t.is_poison() || indices.iter().any(|i| i.is_poison()) {
            return Value::POISON;
        }
        let Some(shape) = self.expect_shaped("tensor.extract", t, false, at) else {
            return Value::POISON;
        };
        if !self.check_indices("tensor.extract", indices, shape.rank(), at) {
            return Value::POISON;
        }
        OpBuilder::start(self, "tensor.extract", at)
            .operand(t)
            .operands(indices)
            .result(shape.elem)
            .build()
            .one()
    }

    #[track_caller]
    fn insert(&mut self, v: Value, t: Value, indices: &[Value]) -> Value {
        let at = Location::caller();
        if v.is_poison() || t.is_poison() || indices.iter().any(|i| i.is_poison()) {
            return Value::POISON;
        }
        let Some(shape) = self.expect_shaped("tensor.insert", t, false, at) else {
            return Value::POISON;
        };
        if v.ty != shape.elem {
            let (have, want) = (self.type_string(v.ty), self.type_string(shape.elem));
            self.fail(
                Some("tensor.insert"),
                format!("the value is {have}, the tensor holds {want}"),
                at,
            );
            return Value::POISON;
        }
        if !self.check_indices("tensor.insert", indices, shape.rank(), at) {
            return Value::POISON;
        }
        OpBuilder::start(self, "tensor.insert", at)
            .operand(v)
            .operand(t)
            .operands(indices)
            .result(t.ty)
            .build()
            .one()
    }

    #[track_caller]
    fn splat(&mut self, v: Value, ty: Ty) -> Value {
        let at = Location::caller();
        if v.is_poison() {
            return Value::POISON;
        }
        let Some(shape) = self.shape_of(ty, false) else {
            let found = self.type_string(ty);
            self.fail(
                Some("tensor.splat"),
                format!("expected a tensor type, found {found}"),
                at,
            );
            return Value::POISON;
        };
        if v.ty != shape.elem {
            let (have, want) = (self.type_string(v.ty), self.type_string(shape.elem));
            self.fail(
                Some("tensor.splat"),
                format!("the value is {have}, the tensor holds {want}"),
                at,
            );
            return Value::POISON;
        }
        OpBuilder::start(self, "tensor.splat", at)
            .operand(v)
            .result(ty)
            .build()
            .one()
    }

    #[track_caller]
    fn from_elements(&mut self, elements: &[Value], ty: Ty) -> Value {
        let at = Location::caller();
        if elements.iter().any(|e| e.is_poison()) {
            return Value::POISON;
        }
        let Some(shape) = self.shape_of(ty, false) else {
            let found = self.type_string(ty);
            self.fail(
                Some("tensor.from_elements"),
                format!("expected a tensor type, found {found}"),
                at,
            );
            return Value::POISON;
        };
        match shape.elements() {
            Some(n) if n as usize != elements.len() => {
                self.fail(
                    Some("tensor.from_elements"),
                    format!("the type holds {n} element(s), {} given", elements.len()),
                    at,
                );
                return Value::POISON;
            }
            None => {
                self.fail(
                    Some("tensor.from_elements"),
                    "a tensor with a `?` dimension cannot be made from elements",
                    at,
                );
                return Value::POISON;
            }
            _ => {}
        }
        if let Some(bad) = elements.iter().position(|e| e.ty != shape.elem) {
            let (have, want) = (
                self.type_string(elements[bad].ty),
                self.type_string(shape.elem),
            );
            self.fail(
                Some("tensor.from_elements"),
                format!("element {} is {have}, the tensor holds {want}", bad + 1),
                at,
            );
            return Value::POISON;
        }
        OpBuilder::start(self, "tensor.from_elements", at)
            .operands(elements)
            .result(ty)
            .build()
            .one()
    }

    #[track_caller]
    fn tensor_dim(&mut self, t: Value, dimension: Value) -> Value {
        let at = Location::caller();
        if t.is_poison() || dimension.is_poison() {
            return Value::POISON;
        }
        if self.expect_shaped("tensor.dim", t, false, at).is_none() {
            return Value::POISON;
        }
        if !self.is_index(dimension.ty) {
            let found = self.type_string(dimension.ty);
            self.fail(
                Some("tensor.dim"),
                format!("the dimension must be an `index`, found {found}"),
                at,
            );
            return Value::POISON;
        }
        let index = self.index();
        OpBuilder::start(self, "tensor.dim", at)
            .operand(t)
            .operand(dimension)
            .result(index)
            .build()
            .one()
    }

    #[track_caller]
    fn tensor_cast(&mut self, t: Value, to: Ty) -> Value {
        let at = Location::caller();
        if t.is_poison() {
            return Value::POISON;
        }
        let Some(from) = self.expect_shaped("tensor.cast", t, false, at) else {
            return Value::POISON;
        };
        let Some(dest) = self.shape_of(to, false) else {
            let found = self.type_string(to);
            self.fail(
                Some("tensor.cast"),
                format!("expected a tensor type, found {found}"),
                at,
            );
            return Value::POISON;
        };
        if !self.check_cast("tensor.cast", &from, &dest, at) {
            return Value::POISON;
        }
        OpBuilder::start(self, "tensor.cast", at)
            .operand(t)
            .result(to)
            .build()
            .one()
    }
}
