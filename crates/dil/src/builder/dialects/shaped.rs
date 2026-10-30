//! What `memref` and `tensor` ops share: shapes, indices, casts.

use std::panic::Location;

use super::super::{Builder, Ty, TyKind, Value};
use crate::parser::ir::types::Dim;

/// A tensor or memref type taken apart.
pub(super) struct Shape {
    pub elem: Ty,
    pub dims: Vec<Dim>,
}

impl Shape {
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// How many dimensions are `?`: one size each is needed to make a value of this type.
    pub fn dynamic(&self) -> usize {
        self.dims
            .iter()
            .filter(|d| matches!(d, Dim::Dynamic))
            .count()
    }

    /// The number of elements, if every dimension is fixed.
    pub fn elements(&self) -> Option<u64> {
        self.dims.iter().try_fold(1u64, |n, d| match d {
            Dim::Fixed(k) => n.checked_mul(*k),
            _ => None,
        })
    }
}

impl Builder {
    /// `ty` as a memref (`memref == true`) or tensor shape.
    pub(super) fn shape_of(&self, ty: Ty, memref: bool) -> Option<Shape> {
        match (self.kind(ty), memref) {
            (TyKind::Memref { elem, dims }, true) | (TyKind::Tensor { elem, dims }, false) => {
                Some(Shape { elem, dims })
            }
            _ => None,
        }
    }

    /// The shape of `v`, or an error if `v` is not a value of that kind of type.
    pub(super) fn expect_shaped(
        &mut self,
        op: &str,
        v: Value,
        memref: bool,
        at: &'static Location<'static>,
    ) -> Option<Shape> {
        let shape = self.shape_of(v.ty, memref);
        if shape.is_none() {
            let found = self.type_string(v.ty);
            self.fail(
                Some(op),
                format!(
                    "expected {}, found {found}",
                    if memref { "a memref" } else { "a tensor" }
                ),
                at,
            );
        }
        shape
    }

    /// `indices`: `index` values, one per dimension.
    pub(super) fn check_indices(
        &mut self,
        op: &str,
        indices: &[Value],
        rank: usize,
        at: &'static Location<'static>,
    ) -> bool {
        if indices.len() != rank {
            self.fail(
                Some(op),
                format!(
                    "{rank} index value(s) are needed (one per dimension), {} given",
                    indices.len()
                ),
                at,
            );
            return false;
        }
        for (i, v) in indices.iter().enumerate() {
            if !self.is_index(v.ty) {
                let found = self.type_string(v.ty);
                self.fail(
                    Some(op),
                    format!("index {} must be `index`, found {found}", i + 1),
                    at,
                );
                return false;
            }
        }
        true
    }

    /// One size per `?` in the type.
    pub(super) fn check_sizes(
        &mut self,
        op: &str,
        sizes: &[Value],
        shape: &Shape,
        at: &'static Location<'static>,
    ) -> bool {
        if sizes.len() != shape.dynamic() {
            self.fail(
                Some(op),
                format!(
                    "{} size(s) are needed (one per `?` dimension), {} given",
                    shape.dynamic(),
                    sizes.len()
                ),
                at,
            );
            return false;
        }
        for (i, v) in sizes.iter().enumerate() {
            if !self.is_index(v.ty) {
                let found = self.type_string(v.ty);
                self.fail(
                    Some(op),
                    format!("size {} must be `index`, found {found}", i + 1),
                    at,
                );
                return false;
            }
        }
        true
    }

    /// A cast only forgets or fixes dimensions: same element, same rank, each dimension equal or
    /// `?` on one side.
    pub(super) fn check_cast(
        &mut self,
        op: &str,
        from: &Shape,
        to: &Shape,
        at: &'static Location<'static>,
    ) -> bool {
        let compatible = from.elem == to.elem
            && from.rank() == to.rank()
            && from.dims.iter().zip(&to.dims).all(|(x, y)| match (x, y) {
                (Dim::Fixed(m), Dim::Fixed(n)) => m == n,
                _ => true,
            });
        if !compatible {
            self.fail(Some(op), "a cast only forgets or fixes dimensions: same element type, same rank, equal fixed sizes", at);
        }
        compatible
    }
}
