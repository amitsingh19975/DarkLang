//! `math`: elementwise functions on floats, and a few on integers.

use std::panic::Location;

use super::super::{Builder, OpBuilder, Ty, Value};

macro_rules! same_type_ops {
    ($arity:ident; $($method:ident => $name:literal),* $(,)?) => {$(
        same_type_ops!(@one $arity, $method, $name);
    )*};
    (@one one, $method:ident, $name:literal) => {
        #[track_caller]
        fn $method(&mut self, a: Value) -> Value {
            let at = Location::caller();
            if a.is_poison() {
                return Value::POISON;
            }
            OpBuilder::start(self, $name, at).operand(a).result(a.ty).build().one()
        }
    };
    (@one two, $method:ident, $name:literal) => {
        #[track_caller]
        fn $method(&mut self, a: Value, b: Value) -> Value {
            let at = Location::caller();
            if a.is_poison() || b.is_poison() {
                return Value::POISON;
            }
            OpBuilder::start(self, $name, at).operand(a).operand(b).result(a.ty).build().one()
        }
    };
}

macro_rules! test_ops {
    ($($method:ident => $name:literal),* $(,)?) => {$(
        #[track_caller]
        fn $method(&mut self, a: Value) -> Value {
            let at = Location::caller();
            if a.is_poison() {
                return Value::POISON;
            }
            let i1 = self.i1();
            OpBuilder::start(self, $name, at).operand(a).result(i1).build().one()
        }
    )*};
}

/// The `math` dialect: `sqrt`, `exp`, `sin`, `fma`, `powf`, `ctpop`, ... Each takes values of one type and gives
/// a value of it (the tests, `isnan` and its kin, give an `i1`).
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let f32 = b.f32();
/// b.func("norm").arg("x", f32).arg("y", f32).returns(&[f32]).define(|b, a| {
///     let (xx, yy) = (b.mulf(a[0], a[0]), b.mulf(a[1], a[1]));
///     let sum = b.addf(xx, yy);
///     let root = b.sqrt(sum);
///     b.ret(&[root]);
/// });
/// ```
pub trait MathOps {
    fn absf(&mut self, a: Value) -> Value;
    fn acos(&mut self, a: Value) -> Value;
    fn acosh(&mut self, a: Value) -> Value;
    fn asin(&mut self, a: Value) -> Value;
    fn asinh(&mut self, a: Value) -> Value;
    fn atan(&mut self, a: Value) -> Value;
    fn atanh(&mut self, a: Value) -> Value;
    fn cbrt(&mut self, a: Value) -> Value;
    fn ceil(&mut self, a: Value) -> Value;
    fn cos(&mut self, a: Value) -> Value;
    fn cosh(&mut self, a: Value) -> Value;
    fn erf(&mut self, a: Value) -> Value;
    fn erfc(&mut self, a: Value) -> Value;
    fn exp(&mut self, a: Value) -> Value;
    fn exp2(&mut self, a: Value) -> Value;
    fn expm1(&mut self, a: Value) -> Value;
    fn floor(&mut self, a: Value) -> Value;
    fn log(&mut self, a: Value) -> Value;
    fn log10(&mut self, a: Value) -> Value;
    fn log1p(&mut self, a: Value) -> Value;
    fn log2(&mut self, a: Value) -> Value;
    fn round(&mut self, a: Value) -> Value;
    fn roundeven(&mut self, a: Value) -> Value;
    fn rsqrt(&mut self, a: Value) -> Value;
    fn sin(&mut self, a: Value) -> Value;
    fn sinh(&mut self, a: Value) -> Value;
    fn sqrt(&mut self, a: Value) -> Value;
    fn tan(&mut self, a: Value) -> Value;
    fn tanh(&mut self, a: Value) -> Value;
    fn trunc(&mut self, a: Value) -> Value;
    fn absi(&mut self, a: Value) -> Value;
    fn ctlz(&mut self, a: Value) -> Value;
    fn cttz(&mut self, a: Value) -> Value;
    fn ctpop(&mut self, a: Value) -> Value;
    fn atan2(&mut self, a: Value, b: Value) -> Value;
    fn copysign(&mut self, a: Value, b: Value) -> Value;
    fn powf(&mut self, a: Value, b: Value) -> Value;
    fn ipowi(&mut self, a: Value, b: Value) -> Value;
    /// `a * b + c`, rounded once.
    fn fma(&mut self, a: Value, b: Value, c: Value) -> Value;
    /// A float to an integer power.
    fn fpowi(&mut self, base: Value, power: Value) -> Value;
    fn isfinite(&mut self, a: Value) -> Value;
    fn isinf(&mut self, a: Value) -> Value;
    fn isnan(&mut self, a: Value) -> Value;
    fn isnormal(&mut self, a: Value) -> Value;
}

impl MathOps for Builder {
    same_type_ops! { one;
        absf => "math.absf", acos => "math.acos", acosh => "math.acosh", asin => "math.asin", asinh => "math.asinh",
        atan => "math.atan", atanh => "math.atanh", cbrt => "math.cbrt", ceil => "math.ceil", cos => "math.cos",
        cosh => "math.cosh", erf => "math.erf", erfc => "math.erfc", exp => "math.exp", exp2 => "math.exp2",
        expm1 => "math.expm1", floor => "math.floor", log => "math.log", log10 => "math.log10", log1p => "math.log1p",
        log2 => "math.log2", round => "math.round", roundeven => "math.roundeven", rsqrt => "math.rsqrt",
        sin => "math.sin", sinh => "math.sinh", sqrt => "math.sqrt", tan => "math.tan", tanh => "math.tanh",
        trunc => "math.trunc", absi => "math.absi", ctlz => "math.ctlz", cttz => "math.cttz", ctpop => "math.ctpop",
    }
    same_type_ops! { two;
        atan2 => "math.atan2", copysign => "math.copysign", powf => "math.powf", ipowi => "math.ipowi",
    }
    test_ops! {
        isfinite => "math.isfinite", isinf => "math.isinf", isnan => "math.isnan", isnormal => "math.isnormal",
    }

    #[track_caller]
    fn fma(&mut self, a: Value, b: Value, c: Value) -> Value {
        let at = Location::caller();
        if a.is_poison() || b.is_poison() || c.is_poison() {
            return Value::POISON;
        }
        OpBuilder::start(self, "math.fma", at)
            .operand(a)
            .operand(b)
            .operand(c)
            .result(a.ty)
            .build()
            .one()
    }

    #[track_caller]
    fn fpowi(&mut self, base: Value, power: Value) -> Value {
        let at = Location::caller();
        if base.is_poison() || power.is_poison() {
            return Value::POISON;
        }
        OpBuilder::start(self, "math.fpowi", at)
            .operand(base)
            .operand(power)
            .result(base.ty)
            .build()
            .one()
    }
}

#[allow(unused)]
fn _uses(_: Ty) {}
