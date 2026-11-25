//! Making and looking at types.

use std::sync::Arc;

use super::{Builder, Ty};
use crate::parser::ir::{
    ids::AttrId,
    types::{AggKind, Field, FloatKind, Type, TypeSig},
};
use crate::{lexer::lex::TokenizedBuffer, parser::ir::context::Context};

pub use crate::parser::ir::types::{Dim, VecDim};

/// Something that is a dimension: a number (`-1` is `?`, any other negative number is refused by
/// the type that takes it), or a [`Dim`].
pub trait IntoDim {
    fn into_dim(self) -> Dim;
}

impl IntoDim for Dim {
    fn into_dim(self) -> Dim {
        self
    }
}

impl IntoDim for i64 {
    fn into_dim(self) -> Dim {
        if self < 0 {
            Dim::Dynamic
        } else {
            Dim::Fixed(self as u64)
        }
    }
}

impl IntoDim for i32 {
    fn into_dim(self) -> Dim {
        (self as i64).into_dim()
    }
}

impl IntoDim for u64 {
    fn into_dim(self) -> Dim {
        Dim::Fixed(self)
    }
}

impl IntoDim for usize {
    fn into_dim(self) -> Dim {
        Dim::Fixed(self as u64)
    }
}

/// What a type is, to look at.
#[derive(Debug, Clone, PartialEq)]
pub enum TyKind {
    Int(u32),
    Float(FloatKind),
    Index,
    Vector {
        elem: Ty,
        dims: Vec<VecDim>,
    },
    Tensor {
        elem: Ty,
        dims: Vec<Dim>,
    },
    Memref {
        elem: Ty,
        dims: Vec<Dim>,
    },
    Unranked {
        memref: bool,
        elem: Ty,
    },
    Complex(Ty),
    Tuple(Vec<Ty>),
    Func {
        inputs: Vec<Ty>,
        outputs: Vec<Ty>,
    },
    Struct(Vec<(String, Ty)>),
    Union(Vec<(String, Ty)>),
    /// A parameter of a generic function.
    Generic,
    /// Anything else (a dialect's own type, a named `type.def` that stays named).
    Other,
}

/// Makes and looks at types, without borrowing the builder: take one with [`Builder::types`]
/// and keep it while the builder is busy (`b.func("f").arg("n", t.index())`). The builder
/// derefs to it, so `b.i32()` works where nothing else is borrowed.
#[derive(Clone)]
pub struct Types {
    pub(super) ctx: Arc<Context>,
    pub(super) buf: Arc<TokenizedBuffer>,
}

impl Types {
    fn intern(&self, ty: Type) -> Ty {
        Ty(self.ctx.intern_type(ty))
    }

    // MARK: Scalars

    /// `iN`, N bits wide. There is no signedness: operations decide.
    pub fn i(&self, bits: u32) -> Ty {
        self.intern(Type::Integer(bits))
    }

    pub fn i1(&self) -> Ty {
        self.i(1)
    }

    pub fn i8(&self) -> Ty {
        self.i(8)
    }

    pub fn i16(&self) -> Ty {
        self.i(16)
    }

    pub fn i32(&self) -> Ty {
        self.i(32)
    }

    pub fn i64(&self) -> Ty {
        self.i(64)
    }

    pub fn i128(&self) -> Ty {
        self.i(128)
    }

    pub fn index(&self) -> Ty {
        self.intern(Type::Index)
    }

    /// `ptr`
    pub fn ptr(&self) -> Ty {
        self.intern(Type::Ptr)
    }

    pub fn float(&self, kind: FloatKind) -> Ty {
        self.intern(Type::Float(kind))
    }

    pub fn f16(&self) -> Ty {
        self.float(FloatKind::F16)
    }

    pub fn bf16(&self) -> Ty {
        self.float(FloatKind::BF16)
    }

    pub fn f32(&self) -> Ty {
        self.float(FloatKind::F32)
    }

    pub fn f64(&self) -> Ty {
        self.float(FloatKind::F64)
    }

    // MARK: Shaped

    /// `vector<4x[8]xf32>`
    pub fn vector(&self, dims: &[VecDim], elem: Ty) -> Ty {
        self.intern(Type::Vector {
            elem: elem.0,
            dims: dims.iter().copied().collect(),
        })
    }

    /// `tensor<4x?xf32>`: `b.tensor(&[4, -1], f32)`.
    pub fn tensor<D: IntoDim + Copy>(&self, dims: &[D], elem: Ty) -> Ty {
        self.intern(Type::Tensor {
            elem: elem.0,
            dims: dims.iter().map(|d| d.into_dim()).collect(),
            attrs: AttrId::INVALID,
        })
    }

    /// `memref<4x?xf32>`: `b.memref(&[4, -1], f32)`.
    pub fn memref<D: IntoDim + Copy>(&self, dims: &[D], elem: Ty) -> Ty {
        self.intern(Type::Memref {
            elem: elem.0,
            dims: dims.iter().map(|d| d.into_dim()).collect(),
            attrs: AttrId::INVALID,
        })
    }

    /// `tensor<*xf32>`
    pub fn unranked_tensor(&self, elem: Ty) -> Ty {
        self.intern(Type::Unranked {
            memref: false,
            elem: elem.0,
        })
    }

    /// `memref<*xf32>`
    pub fn unranked_memref(&self, elem: Ty) -> Ty {
        self.intern(Type::Unranked {
            memref: true,
            elem: elem.0,
        })
    }

    // MARK: Compound

    pub fn complex(&self, elem: Ty) -> Ty {
        self.intern(Type::Complex(elem.0))
    }

    /// `tuple<i32, f32>`
    pub fn tuple(&self, elems: &[Ty]) -> Ty {
        let fields = elems
            .iter()
            .enumerate()
            .map(|(i, t)| crate::parser::ir::types::Field {
                name: self
                    .buf
                    .value_store
                    .string_literals()
                    .intern(&i.to_string()),
                ty: t.0,
            })
            .collect();
        self.intern(Type::Aggregate {
            kind: crate::parser::ir::types::AggKind::Struct,
            fields,
            repr: crate::parser::ir::types::Repr::default(),
        })
    }

    /// `(i32, f32) -> i64`
    pub fn func_type(&self, inputs: &[Ty], outputs: &[Ty]) -> Ty {
        self.intern(Type::Func(TypeSig {
            inputs: inputs.iter().map(|t| t.0).collect(),
            outputs: outputs.iter().map(|t| t.0).collect(),
        }))
    }

    // MARK: Looking

    /// What `ty` is.
    pub fn kind(&self, ty: Ty) -> TyKind {
        let wrap = |t: crate::parser::ir::ids::TypeId| Ty(t);
        let Some(t) = self.ctx.get_type(ty.0.base()) else {
            return TyKind::Other;
        };
        match t {
            Type::Integer(bits) => TyKind::Int(*bits),
            Type::Float(kind) => TyKind::Float(*kind),
            Type::Index => TyKind::Index,
            Type::Vector { elem, dims } => TyKind::Vector {
                elem: wrap(*elem),
                dims: dims.to_vec(),
            },
            Type::Tensor { elem, dims, .. } => TyKind::Tensor {
                elem: wrap(*elem),
                dims: dims.to_vec(),
            },
            Type::Memref { elem, dims, .. } => TyKind::Memref {
                elem: wrap(*elem),
                dims: dims.to_vec(),
            },
            Type::Unranked { memref, elem } => TyKind::Unranked {
                memref: *memref,
                elem: wrap(*elem),
            },
            Type::Complex(elem) => TyKind::Complex(wrap(*elem)),
            Type::Func(sig) => TyKind::Func {
                inputs: sig.inputs.iter().map(|t| wrap(*t)).collect(),
                outputs: sig.outputs.iter().map(|t| wrap(*t)).collect(),
            },
            Type::Aggregate { kind, fields, .. } => {
                let fields = fields
                    .iter()
                    .map(|f| {
                        (
                            self.buf
                                .value_store
                                .string_literals_ref()
                                .get(f.name)
                                .to_owned(),
                            wrap(f.ty),
                        )
                    })
                    .collect();
                match kind {
                    AggKind::Struct => TyKind::Struct(fields),
                    AggKind::Union => TyKind::Union(fields),
                }
            }
            Type::Generic(_) => TyKind::Generic,
            _ => TyKind::Other,
        }
    }

    /// The element type of a vector, tensor, memref or complex type; `ty` itself for a scalar.
    pub fn element(&self, ty: Ty) -> Ty {
        match self.kind(ty) {
            TyKind::Vector { elem, .. }
            | TyKind::Tensor { elem, .. }
            | TyKind::Memref { elem, .. }
            | TyKind::Unranked { elem, .. }
            | TyKind::Complex(elem) => elem,
            _ => ty,
        }
    }

    /// An integer, or a vector or tensor of integers (the `index` type counts).
    pub fn is_int_like(&self, ty: Ty) -> bool {
        matches!(self.kind(self.element(ty)), TyKind::Int(_) | TyKind::Index)
    }

    pub fn is_float_like(&self, ty: Ty) -> bool {
        matches!(self.kind(self.element(ty)), TyKind::Float(_))
    }

    /// `i1`, or a vector or tensor of it.
    pub fn is_bool_like(&self, ty: Ty) -> bool {
        matches!(self.kind(self.element(ty)), TyKind::Int(1))
    }

    pub fn is_index(&self, ty: Ty) -> bool {
        self.kind(ty) == TyKind::Index
    }

    /// The same shape as `ty`, with element type `elem` (`vector<4xi32>` and `i1` give
    /// `vector<4xi1>`): what a comparison of shaped values produces.
    pub fn with_element(&self, ty: Ty, elem: Ty) -> Ty {
        match self.kind(ty) {
            TyKind::Vector { dims, .. } => self.vector(&dims, elem),
            TyKind::Tensor { dims, .. } => self.tensor(&dims, elem),
            _ => elem,
        }
    }

    /// The type of a value.
    pub fn type_of(&self, v: super::Value) -> Ty {
        v.ty
    }
}

impl Builder {
    /// `struct<x: f32, y: f32>`: every field present. Two with the same fields are the same type.
    #[track_caller]
    pub fn struct_type(&mut self, fields: &[(&str, Ty)]) -> Ty {
        self.aggregate(AggKind::Struct, fields, std::panic::Location::caller())
    }

    /// `union<i: i32, f: f32>`: fields that share storage.
    #[track_caller]
    pub fn union_type(&mut self, fields: &[(&str, Ty)]) -> Ty {
        self.aggregate(AggKind::Union, fields, std::panic::Location::caller())
    }

    fn aggregate(
        &mut self,
        kind: AggKind,
        fields: &[(&str, Ty)],
        at: &'static std::panic::Location<'static>,
    ) -> Ty {
        let mut out: smallvec::SmallVec<[Field; 3]> = smallvec::SmallVec::new();
        for &(name, ty) in fields {
            let name = self.module.intern_string(name);
            if out.iter().any(|f| f.name == name) {
                self.fail(
                    None,
                    format!("field `{}` is declared twice", self.module.get_string(name)),
                    at,
                );
                continue;
            }
            out.push(Field { name, ty: ty.0 });
        }
        self.types.intern(Type::Aggregate {
            kind,
            fields: out,
            repr: crate::parser::ir::types::Repr::default(),
        })
    }
}
