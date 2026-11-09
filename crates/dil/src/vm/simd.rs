//! Vectors of the common shapes held as native SIMD registers (`wide`), so an elementwise op or a reduction is one vector instruction instead of
//! a loop over boxed values.
//!
//! The shapes are the one-dimensional fixed vectors of `i8`, `i16`, `i32`, `i64`, `f32` and `f64` that fill a 128, 256 or 512 bit register
//! (`vector<4xf32>`, `vector<16xi8>`, `vector<8xi64>`, ...). Every other vector (`f16`, `i3`, `i128`, rank two, ...) stays `Value::Vector`, boxed lanes, which handles every
//! element type exactly; both are the same value to the rest of the VM (they compare equal when their lanes do, and any op can read either
//! through [`Value::lanes`](super::Value::lanes)), and the lanes of a `Simd` are what the generic path would compute: integer ops wrap at
//! the lane's width, float ops are the hardware's `f32`/`f64` ops (which round exactly like the generic path's rounded `f64`).
//! Float `min`/`max` are left to the generic path: their NaN rules differ between instruction sets.

use wide::{
    f32x4, f32x8, f32x16, f64x2, f64x4, f64x8, i8x16, i8x32, i16x8, i16x16, i32x4, i32x8, i32x16,
    i64x2, i64x4, i64x8,
};

use super::Value;
use crate::parser::ir::{
    context::Context,
    ids::TypeId,
    types::{FloatKind, Type, VecDim},
};

/// The element type of a `Simd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

#[derive(Clone, Copy, Debug)]
pub enum Simd {
    F32x4(f32x4),
    F32x8(f32x8),
    F32x16(f32x16),
    F64x2(f64x2),
    F64x4(f64x4),
    F64x8(f64x8),
    I8x16(i8x16),
    I8x32(i8x32),
    I16x8(i16x8),
    I16x16(i16x16),
    I32x4(i32x4),
    I32x8(i32x8),
    I32x16(i32x16),
    I64x2(i64x2),
    I64x4(i64x4),
    I64x8(i64x8),
}

/// The element kind and lane count of a vector type that has a native register, or none.
pub fn shape(ctx: &Context, ty: TypeId) -> Option<(Elem, usize)> {
    let Some(Type::Vector { elem, dims }) = ctx.get_type(ty.base()) else {
        return None;
    };
    let [VecDim::Fixed(n)] = dims.as_slice() else {
        return None;
    };
    let element = match ctx.get_type(elem.base())? {
        Type::Integer(8) => Elem::I8,
        Type::Integer(16) => Elem::I16,
        Type::Integer(32) => Elem::I32,
        Type::Integer(64) => Elem::I64,
        Type::Float(FloatKind::F32) => Elem::F32,
        Type::Float(FloatKind::F64) => Elem::F64,
        _ => return None,
    };
    let fits = matches!(
        (element, *n),
        (Elem::I8, 16 | 32)
            | (Elem::I16, 8 | 16)
            | (Elem::I32 | Elem::F32, 4 | 8 | 16)
            | (Elem::I64 | Elem::F64, 2 | 4 | 8)
    );
    fits.then_some((element, *n as usize))
}

fn ints<const N: usize, T: Copy + Default>(
    values: &[Value],
    f: impl Fn(i64) -> T,
) -> Option<[T; N]> {
    if values.len() != N {
        return None;
    }
    let mut out = [T::default(); N];
    for (slot, v) in out.iter_mut().zip(values) {
        *slot = f(v.int().ok()?);
    }
    Some(out)
}

fn floats<const N: usize, T: Copy + Default>(
    values: &[Value],
    f: impl Fn(f64) -> T,
) -> Option<[T; N]> {
    if values.len() != N {
        return None;
    }
    let mut out = [T::default(); N];
    for (slot, v) in out.iter_mut().zip(values) {
        *slot = f(v.float().ok()?);
    }
    Some(out)
}

impl Simd {
    /// The lanes of `values` in a register of element type `elem`, or none if the count is not one the element has a register for.
    pub fn pack(elem: Elem, values: &[Value]) -> Option<Simd> {
        Some(match (elem, values.len()) {
            (Elem::F32, 4) => Simd::F32x4(f32x4::new(floats(values, |f| f as f32)?)),
            (Elem::F32, 8) => Simd::F32x8(f32x8::new(floats(values, |f| f as f32)?)),
            (Elem::F32, 16) => Simd::F32x16(f32x16::new(floats(values, |f| f as f32)?)),
            (Elem::F64, 2) => Simd::F64x2(f64x2::new(floats(values, |f| f)?)),
            (Elem::F64, 4) => Simd::F64x4(f64x4::new(floats(values, |f| f)?)),
            (Elem::F64, 8) => Simd::F64x8(f64x8::new(floats(values, |f| f)?)),
            (Elem::I8, 16) => Simd::I8x16(i8x16::new(ints(values, |n| n as i8)?)),
            (Elem::I8, 32) => Simd::I8x32(i8x32::new(ints(values, |n| n as i8)?)),
            (Elem::I16, 8) => Simd::I16x8(i16x8::new(ints(values, |n| n as i16)?)),
            (Elem::I16, 16) => Simd::I16x16(i16x16::new(ints(values, |n| n as i16)?)),
            (Elem::I32, 16) => Simd::I32x16(i32x16::new(ints(values, |n| n as i32)?)),
            (Elem::I64, 8) => Simd::I64x8(i64x8::new(ints(values, |n| n)?)),
            (Elem::I32, 4) => Simd::I32x4(i32x4::new(ints(values, |n| n as i32)?)),
            (Elem::I32, 8) => Simd::I32x8(i32x8::new(ints(values, |n| n as i32)?)),
            (Elem::I64, 2) => Simd::I64x2(i64x2::new(ints(values, |n| n)?)),
            (Elem::I64, 4) => Simd::I64x4(i64x4::new(ints(values, |n| n)?)),
            _ => return None,
        })
    }

    pub fn elem(&self) -> Elem {
        match self {
            Simd::F32x4(_) | Simd::F32x8(_) | Simd::F32x16(_) => Elem::F32,
            Simd::F64x2(_) | Simd::F64x4(_) | Simd::F64x8(_) => Elem::F64,
            Simd::I8x16(_) | Simd::I8x32(_) => Elem::I8,
            Simd::I16x8(_) | Simd::I16x16(_) => Elem::I16,
            Simd::I32x4(_) | Simd::I32x8(_) | Simd::I32x16(_) => Elem::I32,
            Simd::I64x2(_) | Simd::I64x4(_) | Simd::I64x8(_) => Elem::I64,
        }
    }

    /// The lanes as values (an integer lane is its low bits, zero above, like every VM integer).
    pub fn to_values(&self) -> Vec<Value> {
        let float32 = |a: &[f32]| a.iter().map(|x| Value::Float(*x as f64)).collect();
        let float64 = |a: &[f64]| a.iter().map(|x| Value::Float(*x)).collect();
        let int8 = |a: &[i8]| a.iter().map(|x| Value::Int(*x as u8 as i64)).collect();
        let int16 = |a: &[i16]| a.iter().map(|x| Value::Int(*x as u16 as i64)).collect();
        let int32 = |a: &[i32]| a.iter().map(|x| Value::Int(*x as u32 as i64)).collect();
        let int64 = |a: &[i64]| a.iter().map(|x| Value::Int(*x)).collect();
        match self {
            Simd::F32x4(v) => float32(&v.to_array()),
            Simd::F32x8(v) => float32(&v.to_array()),
            Simd::F32x16(v) => float32(&v.to_array()),
            Simd::F64x2(v) => float64(&v.to_array()),
            Simd::F64x4(v) => float64(&v.to_array()),
            Simd::F64x8(v) => float64(&v.to_array()),
            Simd::I8x16(v) => int8(&v.to_array()),
            Simd::I8x32(v) => int8(&v.to_array()),
            Simd::I16x8(v) => int16(&v.to_array()),
            Simd::I16x16(v) => int16(&v.to_array()),
            Simd::I32x4(v) => int32(&v.to_array()),
            Simd::I32x8(v) => int32(&v.to_array()),
            Simd::I32x16(v) => int32(&v.to_array()),
            Simd::I64x2(v) => int64(&v.to_array()),
            Simd::I64x4(v) => int64(&v.to_array()),
            Simd::I64x8(v) => int64(&v.to_array()),
        }
    }

    /// An elementwise `arith` op on two registers of the same type, or none when the op is not one with a native form here.
    pub fn binary(name: &str, a: &Simd, b: &Simd) -> Option<Simd> {
        macro_rules! float_op {
            ($variant:ident, $x:expr, $y:expr) => {
                match name {
                    "arith.addf" => Simd::$variant($x + $y),
                    "arith.subf" => Simd::$variant($x - $y),
                    "arith.mulf" => Simd::$variant($x * $y),
                    "arith.divf" => Simd::$variant($x / $y),
                    _ => return None,
                }
            };
        }
        macro_rules! int_op {
            ($variant:ident, $x:expr, $y:expr) => {
                match name {
                    "arith.addi" => Simd::$variant($x + $y),
                    "arith.subi" => Simd::$variant($x - $y),
                    "arith.muli" => Simd::$variant($x * $y),
                    "arith.andi" => Simd::$variant($x & $y),
                    "arith.ori" => Simd::$variant($x | $y),
                    "arith.xori" => Simd::$variant($x ^ $y),
                    "arith.minsi" => Simd::$variant($x.min($y)),
                    "arith.maxsi" => Simd::$variant($x.max($y)),
                    _ => return None,
                }
            };
        }
        // the byte vectors have no multiplication
        macro_rules! byte_op {
            ($variant:ident, $x:expr, $y:expr) => {
                match name {
                    "arith.addi" => Simd::$variant($x + $y),
                    "arith.subi" => Simd::$variant($x - $y),
                    "arith.andi" => Simd::$variant($x & $y),
                    "arith.ori" => Simd::$variant($x | $y),
                    "arith.xori" => Simd::$variant($x ^ $y),
                    "arith.minsi" => Simd::$variant($x.min($y)),
                    "arith.maxsi" => Simd::$variant($x.max($y)),
                    _ => return None,
                }
            };
        }
        Some(match (a, b) {
            (Simd::F32x4(x), Simd::F32x4(y)) => float_op!(F32x4, *x, *y),
            (Simd::F32x8(x), Simd::F32x8(y)) => float_op!(F32x8, *x, *y),
            (Simd::F32x16(x), Simd::F32x16(y)) => float_op!(F32x16, *x, *y),
            (Simd::F64x2(x), Simd::F64x2(y)) => float_op!(F64x2, *x, *y),
            (Simd::F64x4(x), Simd::F64x4(y)) => float_op!(F64x4, *x, *y),
            (Simd::F64x8(x), Simd::F64x8(y)) => float_op!(F64x8, *x, *y),
            (Simd::I8x16(x), Simd::I8x16(y)) => byte_op!(I8x16, *x, *y),
            (Simd::I8x32(x), Simd::I8x32(y)) => byte_op!(I8x32, *x, *y),
            (Simd::I16x8(x), Simd::I16x8(y)) => int_op!(I16x8, *x, *y),
            (Simd::I16x16(x), Simd::I16x16(y)) => int_op!(I16x16, *x, *y),
            (Simd::I32x4(x), Simd::I32x4(y)) => int_op!(I32x4, *x, *y),
            (Simd::I32x8(x), Simd::I32x8(y)) => int_op!(I32x8, *x, *y),
            (Simd::I32x16(x), Simd::I32x16(y)) => int_op!(I32x16, *x, *y),
            (Simd::I64x2(x), Simd::I64x2(y)) => int_op!(I64x2, *x, *y),
            (Simd::I64x4(x), Simd::I64x4(y)) => int_op!(I64x4, *x, *y),
            (Simd::I64x8(x), Simd::I64x8(y)) => int_op!(I64x8, *x, *y),
            _ => return None,
        })
    }

    /// `vector.reduction` of this register by `kind` (`add`, `mul`, `and`, `or`, `xor`, `minsi`, `maxsi`), folded from the first lane in order.
    /// Float `add` and `mul` are folded in lane order, which is what the generic path does. None for another kind.
    pub fn reduce(&self, kind: &str) -> Option<Value> {
        fn fold<T: Copy>(lanes: &[T], f: impl Fn(T, T) -> T) -> T {
            lanes[1..].iter().fold(lanes[0], |acc, x| f(acc, *x))
        }
        let ints32 = |lanes: &[i32]| -> Option<Value> {
            let r = match kind {
                "add" => fold(lanes, i32::wrapping_add),
                "mul" => fold(lanes, i32::wrapping_mul),
                "and" => fold(lanes, |a, b| a & b),
                "or" => fold(lanes, |a, b| a | b),
                "xor" => fold(lanes, |a, b| a ^ b),
                "minsi" => fold(lanes, i32::min),
                "maxsi" => fold(lanes, i32::max),
                _ => return None,
            };
            Some(Value::Int(r as u32 as i64))
        };
        let ints16 = |lanes: &[i16]| -> Option<Value> {
            let r = match kind {
                "add" => fold(lanes, i16::wrapping_add),
                "mul" => fold(lanes, i16::wrapping_mul),
                "and" => fold(lanes, |a, b| a & b),
                "or" => fold(lanes, |a, b| a | b),
                "xor" => fold(lanes, |a, b| a ^ b),
                "minsi" => fold(lanes, i16::min),
                "maxsi" => fold(lanes, i16::max),
                _ => return None,
            };
            Some(Value::Int(r as u16 as i64))
        };
        let ints8 = |lanes: &[i8]| -> Option<Value> {
            let r = match kind {
                "add" => fold(lanes, i8::wrapping_add),
                "mul" => fold(lanes, i8::wrapping_mul),
                "and" => fold(lanes, |a, b| a & b),
                "or" => fold(lanes, |a, b| a | b),
                "xor" => fold(lanes, |a, b| a ^ b),
                "minsi" => fold(lanes, i8::min),
                "maxsi" => fold(lanes, i8::max),
                _ => return None,
            };
            Some(Value::Int(r as u8 as i64))
        };
        let ints64 = |lanes: &[i64]| -> Option<Value> {
            let r = match kind {
                "add" => fold(lanes, i64::wrapping_add),
                "mul" => fold(lanes, i64::wrapping_mul),
                "and" => fold(lanes, |a, b| a & b),
                "or" => fold(lanes, |a, b| a | b),
                "xor" => fold(lanes, |a, b| a ^ b),
                "minsi" => fold(lanes, i64::min),
                "maxsi" => fold(lanes, i64::max),
                _ => return None,
            };
            Some(Value::Int(r))
        };
        let floats32 = |lanes: &[f32]| -> Option<Value> {
            match kind {
                "add" => Some(Value::Float(fold(lanes, |a, b| a + b) as f64)),
                "mul" => Some(Value::Float(fold(lanes, |a, b| a * b) as f64)),
                _ => None,
            }
        };
        let floats64 = |lanes: &[f64]| -> Option<Value> {
            match kind {
                "add" => Some(Value::Float(fold(lanes, |a, b| a + b))),
                "mul" => Some(Value::Float(fold(lanes, |a, b| a * b))),
                _ => None,
            }
        };
        match self {
            Simd::I8x16(v) => ints8(&v.to_array()),
            Simd::I8x32(v) => ints8(&v.to_array()),
            Simd::I16x8(v) => ints16(&v.to_array()),
            Simd::I16x16(v) => ints16(&v.to_array()),
            Simd::I32x4(v) => ints32(&v.to_array()),
            Simd::I32x8(v) => ints32(&v.to_array()),
            Simd::I32x16(v) => ints32(&v.to_array()),
            Simd::I64x2(v) => ints64(&v.to_array()),
            Simd::I64x4(v) => ints64(&v.to_array()),
            Simd::I64x8(v) => ints64(&v.to_array()),
            Simd::F32x4(v) => floats32(&v.to_array()),
            Simd::F32x8(v) => floats32(&v.to_array()),
            Simd::F32x16(v) => floats32(&v.to_array()),
            Simd::F64x2(v) => floats64(&v.to_array()),
            Simd::F64x4(v) => floats64(&v.to_array()),
            Simd::F64x8(v) => floats64(&v.to_array()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ints(v: &[i64]) -> Vec<Value> {
        v.iter().map(|n| Value::Int(*n)).collect()
    }

    #[test]
    fn registers_round_trip_and_wrap_like_their_lane_type() {
        let a = Simd::pack(Elem::I32, &ints(&[i32::MAX as i64, 1, 2, 3])).unwrap();
        let b = Simd::pack(Elem::I32, &ints(&[1, 1, 1, 1])).unwrap();
        let sum = Simd::binary("arith.addi", &a, &b).unwrap();
        assert_eq!(
            sum.to_values(),
            ints(&[0x8000_0000, 2, 3, 4]),
            "i32 lanes wrap at 32 bits"
        );
        assert_eq!(
            Simd::binary("arith.maxsi", &a, &b).unwrap().to_values(),
            ints(&[i32::MAX as i64, 1, 2, 3])
        );
        assert!(
            Simd::binary("arith.divsi", &a, &b).is_none(),
            "an op with no native form falls back"
        );
        assert!(
            Simd::pack(Elem::I32, &ints(&[1, 2, 3])).is_none(),
            "three lanes have no register"
        );
        let f = Simd::pack(Elem::F32, &vec![Value::Float(0.1f32 as f64); 4]).unwrap();
        let g = Simd::binary("arith.mulf", &f, &f).unwrap();
        assert_eq!(
            g.to_values()[0],
            Value::Float((0.1f32 * 0.1f32) as f64),
            "f32 arithmetic rounds to f32"
        );
    }

    #[test]
    fn reductions_fold_in_lane_order() {
        let i = Simd::pack(Elem::I64, &ints(&[i64::MAX, 1])).unwrap();
        assert_eq!(i.reduce("add"), Some(Value::Int(i64::MIN)));
        let f = Simd::pack(
            Elem::F64,
            &[
                Value::Float(1e100),
                Value::Float(1.0),
                Value::Float(-1e100),
                Value::Float(1.0),
            ],
        )
        .unwrap();
        assert_eq!(
            f.reduce("add"),
            Some(Value::Float(1.0)),
            "(((1e100 + 1) - 1e100) + 1), in order"
        );
        assert!(f.reduce("minnumf").is_none());
    }

    #[test]
    fn byte_halfword_and_wide_registers_wrap_like_their_lanes() {
        let lanes = |n: usize, f: &dyn Fn(usize) -> i64| -> Vec<Value> {
            (0..n).map(|i| Value::Int(f(i))).collect()
        };
        // i8x16: 200 + 100 wraps to 44 in every lane; the byte vectors have no multiplication (the generic path does it)
        let a = Simd::pack(Elem::I8, &lanes(16, &|_| 200)).unwrap();
        let b = Simd::pack(Elem::I8, &lanes(16, &|_| 100)).unwrap();
        assert_eq!(
            Simd::binary("arith.addi", &a, &b).unwrap().to_values(),
            lanes(16, &|_| 44)
        );
        assert!(Simd::binary("arith.muli", &a, &b).is_none());
        assert_eq!(
            Simd::binary("arith.minsi", &a, &b).unwrap().to_values(),
            lanes(16, &|_| 200),
            "200 is -56 as a signed byte: the smaller"
        );
        assert_eq!(
            a.reduce("add"),
            Some(Value::Int((200u32 * 16 % 256) as i64))
        );
        // i16x8: 40000 * 3 wraps at 16 bits
        let c = Simd::pack(Elem::I16, &lanes(8, &|_| 40000)).unwrap();
        let d = Simd::pack(Elem::I16, &lanes(8, &|_| 3)).unwrap();
        assert_eq!(
            Simd::binary("arith.muli", &c, &d).unwrap().to_values(),
            lanes(8, &|_| (40000 * 3) % 65536)
        );
        // 512 bits: i64x8, f32x16
        let e = Simd::pack(Elem::I64, &lanes(8, &|i| i as i64 - 3)).unwrap();
        assert_eq!(
            Simd::binary("arith.muli", &e, &e).unwrap().to_values(),
            lanes(8, &|i| (i as i64 - 3) * (i as i64 - 3))
        );
        let f = Simd::pack(Elem::F32, &vec![Value::Float(0.5); 16]).unwrap();
        assert_eq!(
            Simd::binary("arith.addf", &f, &f).unwrap().to_values(),
            vec![Value::Float(1.0); 16]
        );
        assert_eq!(f.reduce("add"), Some(Value::Float(8.0)));
    }
}
