//! Runtime values of the reference interpreter.

use std::{cell::RefCell, fmt, rc::Rc};

use crate::parser::ir::{
    context::Context,
    ids::TypeId,
    types::{Dim, FloatKind, Type, VecDim},
};

use super::Trap;

/// A runtime value. Integers are two's complement of a fixed width (the interpreter does not
/// know signedness: the op decides), kept masked to their width.
#[derive(Debug, Clone)]
pub enum Value {
    Int { bits: u32, value: u128 },
    F32(f32),
    F64(f64),
    /// A `tensor` or `vector`: a value, copied when changed.
    Aggregate(Rc<Aggregate>),
    /// A `memref`: a view of a shared buffer.
    Memref(MemrefValue),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Aggregate {
    pub dims: Vec<usize>,
    pub elems: Vec<Value>,
}

#[derive(Debug)]
pub struct Buffer {
    pub elems: Vec<Value>,
    pub freed: bool,
}

#[derive(Debug, Clone)]
pub struct MemrefValue {
    pub buf: Rc<RefCell<Buffer>>,
    pub dims: Vec<usize>,
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Value::Int { bits: a, value: x }, Value::Int { bits: b, value: y }) => a == b && x == y,
            (Value::F32(a), Value::F32(b)) => a.to_bits() == b.to_bits(),
            (Value::F64(a), Value::F64(b)) => a.to_bits() == b.to_bits(),
            (Value::Aggregate(a), Value::Aggregate(b)) => a == b,
            (Value::Memref(a), Value::Memref(b)) => Rc::ptr_eq(&a.buf, &b.buf) && a.dims == b.dims,
            _ => false,
        }
    }
}

pub const MAX_BITS: u32 = 128;

fn mask(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 }
}

impl Value {
    /// An integer of `bits` bits holding `value` modulo 2^bits.
    pub fn int(bits: u32, value: i128) -> Value {
        Value::Int {
            bits,
            value: (value as u128) & mask(bits),
        }
    }

    pub fn uint(bits: u32, value: u128) -> Value {
        Value::Int {
            bits,
            value: value & mask(bits),
        }
    }

    pub fn boolean(b: bool) -> Value {
        Value::Int {
            bits: 1,
            value: b as u128,
        }
    }

    /// `index` values are 64 bit.
    pub fn index(v: i64) -> Value {
        Value::int(64, v as i128)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Int { bits: 1, value } => Some(*value != 0),
            _ => None,
        }
    }

    /// The value read as an unsigned integer.
    pub fn as_u128(&self) -> Option<u128> {
        match self {
            Value::Int { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// The value read as a signed integer (sign extended from its width).
    pub fn as_i128(&self) -> Option<i128> {
        match self {
            Value::Int { bits, value } => Some(sign_extend(*bits, *value)),
            _ => None,
        }
    }

    /// An `index` as a size or position.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Value::Int { bits: 64, value } => usize::try_from(*value).ok(),
            _ => None,
        }
    }

    pub fn bits(&self) -> Option<u32> {
        match self {
            Value::Int { bits, .. } => Some(*bits),
            _ => None,
        }
    }
}

pub fn sign_extend(bits: u32, value: u128) -> i128 {
    if bits >= 128 {
        return value as i128;
    }
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // an i1 reads as a boolean, the rest as signed numbers
            Value::Int { bits: 1, value } => write!(f, "{} : i1", *value != 0),
            Value::Int { bits, value } => write!(f, "{} : i{bits}", sign_extend(*bits, *value)),
            Value::F32(v) => write!(f, "{v:?} : f32"),
            Value::F64(v) => write!(f, "{v:?} : f64"),
            Value::Aggregate(a) => {
                write!(f, "[")?;
                for (i, e) in a.elems.iter().enumerate() {
                    if i != 0 {
                        write!(f, ", ")?;
                    }
                    match e {
                        Value::Int { bits, value } => write!(f, "{}", sign_extend(*bits, *value))?,
                        Value::F32(v) => write!(f, "{v:?}")?,
                        Value::F64(v) => write!(f, "{v:?}")?,
                        other => write!(f, "{other}")?,
                    }
                }
                write!(f, "] : {:?}", a.dims)
            }
            Value::Memref(m) => write!(f, "memref{:?}", m.dims),
        }
    }
}

/// The zero of a scalar type.
pub fn scalar_zero(ctx: &Context, ty: TypeId) -> Result<Value, Trap> {
    match ctx.get_type(ty.base()) {
        Some(Type::Integer(bits)) if *bits <= MAX_BITS => Ok(Value::int(*bits, 0)),
        Some(Type::Index) => Ok(Value::index(0)),
        Some(Type::Float(FloatKind::F32)) => Ok(Value::F32(0.0)),
        Some(Type::Float(FloatKind::F64)) => Ok(Value::F64(0.0)),
        _ => Err(Trap::Unsupported("a value of this element type".into())),
    }
}

/// The element type of a shaped type, or the type itself.
pub fn element_type(ctx: &Context, ty: TypeId) -> TypeId {
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { elem, .. })
        | Some(Type::Tensor { elem, .. })
        | Some(Type::Memref { elem, .. }) => *elem,
        _ => ty,
    }
}

/// The fixed dimensions of a type, `None` for a scalar and an error for a dynamic or scalable
/// one (the caller supplies those).
pub fn static_dims(ctx: &Context, ty: TypeId) -> Option<Vec<Option<usize>>> {
    match ctx.get_type(ty.base())? {
        Type::Tensor { dims, .. } | Type::Memref { dims, .. } => Some(
            dims.iter()
                .map(|d| match d {
                    Dim::Fixed(n) => Some(*n as usize),
                    _ => None,
                })
                .collect(),
        ),
        Type::Vector { dims, .. } => Some(
            dims.iter()
                .map(|d| match d {
                    VecDim::Fixed(n) => Some(*n as usize),
                    _ => None,
                })
                .collect(),
        ),
        _ => None,
    }
}

/// A shaped value of `dims` filled with `fill`.
pub fn filled(dims: Vec<usize>, fill: Value) -> Result<Value, Trap> {
    let n = checked_len(&dims)?;
    Ok(Value::Aggregate(Rc::new(Aggregate {
        elems: vec![fill; n],
        dims,
    })))
}

/// The number of elements of a shape, refusing absurd sizes.
pub fn checked_len(dims: &[usize]) -> Result<usize, Trap> {
    const LIMIT: usize = 1 << 28;
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n <= LIMIT)
        .ok_or_else(|| Trap::Unsupported("a shape this large".into()))
}

/// Row-major position of `idx` in `dims`, checked.
pub fn offset(dims: &[usize], idx: &[usize]) -> Result<usize, Trap> {
    if dims.len() != idx.len() {
        return Err(Trap::Type("wrong number of indices".into()));
    }
    let mut at = 0usize;
    for (&i, &d) in idx.iter().zip(dims) {
        if i >= d {
            return Err(Trap::OutOfBounds { index: i, size: d });
        }
        at = at * d + i;
    }
    Ok(at)
}
