//! `arith`: constants, integer and float arithmetic, comparisons, selects and casts.

use std::panic::Location;

use super::super::{Attr, Builder, IntValue, OpBuilder, Ty, TyKind, Value};
use crate::parser::ir::types::FloatKind;

/// An integer comparison: `arith.cmpi slt, %a, %b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Predicate {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl Predicate {
    fn name(self) -> &'static str {
        match self {
            Predicate::Eq => "eq",
            Predicate::Ne => "ne",
            Predicate::Slt => "slt",
            Predicate::Sle => "sle",
            Predicate::Sgt => "sgt",
            Predicate::Sge => "sge",
            Predicate::Ult => "ult",
            Predicate::Ule => "ule",
            Predicate::Ugt => "ugt",
            Predicate::Uge => "uge",
        }
    }
}

/// A float comparison: `arith.cmpf olt, %a, %b` (`o` ordered, `u` unordered).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatPredicate {
    Oeq,
    Ogt,
    Oge,
    Olt,
    Ole,
    One,
    Ord,
    Ueq,
    Ugt,
    Uge,
    Ult,
    Ule,
    Une,
    Uno,
}

impl FloatPredicate {
    fn name(self) -> &'static str {
        use FloatPredicate::*;
        match self {
            Oeq => "oeq",
            Ogt => "ogt",
            Oge => "oge",
            Olt => "olt",
            Ole => "ole",
            One => "one",
            Ord => "ord",
            Ueq => "ueq",
            Ugt => "ugt",
            Uge => "uge",
            Ult => "ult",
            Ule => "ule",
            Une => "une",
            Uno => "uno",
        }
    }
}

/// The bit width of an integer or float element (`index` counts as 64).
fn width(b: &Builder, ty: Ty) -> Option<u32> {
    match b.kind(b.element(ty)) {
        TyKind::Int(bits) => Some(bits),
        TyKind::Index => Some(64),
        TyKind::Float(kind) => Some(match kind {
            FloatKind::F16 | FloatKind::BF16 => 16,
            FloatKind::F32 => 32,
            FloatKind::F64 => 64,
            FloatKind::F80 => 80,
            FloatKind::F128 | FloatKind::PpcF128 => 128,
        }),
        _ => None,
    }
}

/// How a cast must change the type.
#[derive(Clone, Copy)]
enum Cast {
    ExtInt,
    TruncInt,
    ExtFloat,
    TruncFloat,
    IntToFloat,
    FloatToInt,
    IndexCast,
    Bitcast,
}

impl Builder {
    fn binary(
        &mut self,
        name: &'static str,
        float: bool,
        a: Value,
        b: Value,
        at: &'static Location<'static>,
    ) -> Value {
        if a.is_poison() || b.is_poison() {
            return Value::POISON;
        }
        let (fits, wanted) = if float {
            (self.is_float_like(a.ty), "a float")
        } else {
            (self.is_int_like(a.ty), "an integer")
        };
        let problem = if !fits {
            Some(format!(
                "operands must be {wanted} (or a vector or tensor of them), found {}",
                self.type_string(a.ty)
            ))
        } else if a.ty != b.ty {
            Some(format!(
                "operands have different types: {} and {}",
                self.type_string(a.ty),
                self.type_string(b.ty)
            ))
        } else {
            None
        };
        let mut op = OpBuilder::start(self, name, at);
        if let Some(p) = problem {
            op.error(p);
            return op.build().one();
        }
        op.operand(a).operand(b).result(a.ty).build().one()
    }

    fn unary_float(
        &mut self,
        name: &'static str,
        a: Value,
        at: &'static Location<'static>,
    ) -> Value {
        if a.is_poison() {
            return Value::POISON;
        }
        let problem = (!self.is_float_like(a.ty))
            .then(|| format!("operand must be a float, found {}", self.type_string(a.ty)));
        let mut op = OpBuilder::start(self, name, at);
        if let Some(p) = problem {
            op.error(p);
            return op.build().one();
        }
        op.operand(a).result(a.ty).build().one()
    }

    fn cast(
        &mut self,
        name: &'static str,
        kind: Cast,
        v: Value,
        to: Ty,
        at: &'static Location<'static>,
    ) -> Value {
        if v.is_poison() {
            return Value::POISON;
        }
        let (from_w, to_w) = (width(self, v.ty), width(self, to));
        let (from_int, to_int) = (self.is_int_like(v.ty), self.is_int_like(to));
        let (from_float, to_float) = (self.is_float_like(v.ty), self.is_float_like(to));
        let same_shape = self.with_element(v.ty, self.element(to)) == to;
        let problem = match kind {
            Cast::ExtInt
                if !(from_int
                    && to_int
                    && !self.is_index(self.element(v.ty))
                    && !self.is_index(self.element(to))) =>
            {
                Some("an extension is from an integer to a wider integer")
            }
            Cast::TruncInt
                if !(from_int
                    && to_int
                    && !self.is_index(self.element(v.ty))
                    && !self.is_index(self.element(to))) =>
            {
                Some("a truncation is from an integer to a narrower integer")
            }
            Cast::ExtFloat | Cast::TruncFloat if !(from_float && to_float) => {
                Some("this cast is between floats")
            }
            Cast::IntToFloat if !(from_int && to_float) => {
                Some("this cast is from an integer to a float")
            }
            Cast::FloatToInt if !(from_float && to_int) => {
                Some("this cast is from a float to an integer")
            }
            Cast::IndexCast
                if !((self.is_index(self.element(v.ty)) && to_int)
                    || (from_int && self.is_index(self.element(to)))) =>
            {
                Some("an index cast is between `index` and an integer")
            }
            Cast::Bitcast if from_w != to_w => Some("a bitcast keeps the width"),
            _ if !same_shape => Some("the cast keeps the shape and changes the element type"),
            Cast::ExtInt | Cast::ExtFloat if from_w >= to_w => {
                Some("the result must be wider than the operand")
            }
            Cast::TruncInt | Cast::TruncFloat if from_w <= to_w => {
                Some("the result must be narrower than the operand")
            }
            _ => None,
        };
        let mut op = OpBuilder::start(self, name, at);
        if let Some(p) = problem {
            op.error(p);
            return op.build().one();
        }
        op.operand(v).result(to).build().one()
    }
}

/// Defines the methods that make an op from two operands of one type.
macro_rules! binary_ops {
    ($float:expr; $($method:ident => $name:literal),* $(,)?) => {$(
        #[track_caller]
        fn $method(&mut self, a: Value, b: Value) -> Value {
            let at = Location::caller();
            self.binary($name, $float, a, b, at)
        }
    )*};
}

macro_rules! cast_ops {
    ($($method:ident => $name:literal, $kind:expr),* $(,)?) => {$(
        #[track_caller]
        fn $method(&mut self, v: Value, to: Ty) -> Value {
            let at = Location::caller();
            self.cast($name, $kind, v, to, at)
        }
    )*};
}

/// The `arith` dialect.
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let i32 = b.i32();
/// b.func("f").arg("x", i32).returns(&[i32]).define(|b, a| {
///     let one = b.const_int(i32, 1);
///     let sum = b.addi(a[0], one);
///     b.named("double").muli(sum, sum)
/// });
/// ```
pub trait ArithOps {
    /// `arith.constant 42 : i32` (an integer type, or `index`). The value must fit the type.
    fn const_int(&mut self, ty: Ty, value: impl Into<IntValue>) -> Value;
    /// `arith.constant 1.5 : f32`
    fn const_float(&mut self, ty: Ty, value: f64) -> Value;
    /// `arith.constant true`
    fn const_bool(&mut self, value: bool) -> Value;
    /// `arith.constant 3 : index`
    fn const_index(&mut self, value: i64) -> Value;
    /// A constant of any attribute that has a type: `Attr::DenseFloats(tensor_ty, ..)`, …
    fn const_attr(&mut self, value: Attr) -> Value;

    fn addi(&mut self, a: Value, b: Value) -> Value;
    fn subi(&mut self, a: Value, b: Value) -> Value;
    fn muli(&mut self, a: Value, b: Value) -> Value;
    fn divsi(&mut self, a: Value, b: Value) -> Value;
    fn divui(&mut self, a: Value, b: Value) -> Value;
    fn remsi(&mut self, a: Value, b: Value) -> Value;
    fn remui(&mut self, a: Value, b: Value) -> Value;
    fn ceildivsi(&mut self, a: Value, b: Value) -> Value;
    fn ceildivui(&mut self, a: Value, b: Value) -> Value;
    fn floordivsi(&mut self, a: Value, b: Value) -> Value;
    fn andi(&mut self, a: Value, b: Value) -> Value;
    fn ori(&mut self, a: Value, b: Value) -> Value;
    fn xori(&mut self, a: Value, b: Value) -> Value;
    fn shli(&mut self, a: Value, b: Value) -> Value;
    fn shrsi(&mut self, a: Value, b: Value) -> Value;
    fn shrui(&mut self, a: Value, b: Value) -> Value;
    fn maxsi(&mut self, a: Value, b: Value) -> Value;
    fn maxui(&mut self, a: Value, b: Value) -> Value;
    fn minsi(&mut self, a: Value, b: Value) -> Value;
    fn minui(&mut self, a: Value, b: Value) -> Value;

    fn addf(&mut self, a: Value, b: Value) -> Value;
    fn subf(&mut self, a: Value, b: Value) -> Value;
    fn mulf(&mut self, a: Value, b: Value) -> Value;
    fn divf(&mut self, a: Value, b: Value) -> Value;
    fn remf(&mut self, a: Value, b: Value) -> Value;
    fn maximumf(&mut self, a: Value, b: Value) -> Value;
    fn minimumf(&mut self, a: Value, b: Value) -> Value;
    fn maxnumf(&mut self, a: Value, b: Value) -> Value;
    fn minnumf(&mut self, a: Value, b: Value) -> Value;
    fn negf(&mut self, a: Value) -> Value;

    /// `arith.cmpi pred, %a, %b`: an `i1` (or a vector or tensor of them, shaped like the operands).
    fn cmpi(&mut self, pred: Predicate, a: Value, b: Value) -> Value;
    fn cmpf(&mut self, pred: FloatPredicate, a: Value, b: Value) -> Value;
    /// `arith.select %cond, %a, %b`
    fn select(&mut self, cond: Value, a: Value, b: Value) -> Value;

    /// Casts to type `to`, with the checks of the converter: widths, kinds and shape.
    fn extsi(&mut self, v: Value, to: Ty) -> Value;
    fn extui(&mut self, v: Value, to: Ty) -> Value;
    fn trunci(&mut self, v: Value, to: Ty) -> Value;
    fn extf(&mut self, v: Value, to: Ty) -> Value;
    fn truncf(&mut self, v: Value, to: Ty) -> Value;
    fn sitofp(&mut self, v: Value, to: Ty) -> Value;
    fn uitofp(&mut self, v: Value, to: Ty) -> Value;
    fn fptosi(&mut self, v: Value, to: Ty) -> Value;
    fn fptoui(&mut self, v: Value, to: Ty) -> Value;
    fn index_cast(&mut self, v: Value, to: Ty) -> Value;
    fn index_castui(&mut self, v: Value, to: Ty) -> Value;
    fn bitcast(&mut self, v: Value, to: Ty) -> Value;
}

impl ArithOps for Builder {
    #[track_caller]
    fn const_int(&mut self, ty: Ty, value: impl Into<IntValue>) -> Value {
        let value = value.into();
        let at = Location::caller();
        let mut op = OpBuilder::start(self, "arith.constant", at);
        let bits = match op.builder().kind(ty) {
            TyKind::Int(bits) => Some(bits),
            TyKind::Index => None,
            _ => {
                let found = op.builder().type_string(ty);
                op.error(format!(
                    "an integer constant needs an integer type or `index`, found {found}"
                ));
                return op.build().one();
            }
        };
        if let Some(bits) = bits {
            // as many bits as the type: signed or unsigned reading both fit
            if !value.fits_bits(bits) {
                op.error(format!("{value} does not fit in i{bits}"));
                return op.build().one();
            }
        }
        op.result(ty)
            .attr("value", Attr::TypedInt(value, ty))
            .build()
            .one()
    }

    #[track_caller]
    fn const_float(&mut self, ty: Ty, value: f64) -> Value {
        let at = Location::caller();
        let mut op = OpBuilder::start(self, "arith.constant", at);
        if !op.builder().is_float_like(ty) {
            let found = op.builder().type_string(ty);
            op.error(format!(
                "a float constant needs a float type, found {found}"
            ));
            return op.build().one();
        }
        op.result(ty)
            .attr("value", Attr::Float(value, ty))
            .build()
            .one()
    }

    #[track_caller]
    fn const_bool(&mut self, value: bool) -> Value {
        let at = Location::caller();
        let i1 = self.i1();
        OpBuilder::start(self, "arith.constant", at)
            .result(i1)
            .attr("value", Attr::Bool(value))
            .build()
            .one()
    }

    #[track_caller]
    fn const_index(&mut self, value: i64) -> Value {
        let at = Location::caller();
        let ty = self.index();
        OpBuilder::start(self, "arith.constant", at)
            .result(ty)
            .attr("value", Attr::int_of(ty, value))
            .build()
            .one()
    }

    #[track_caller]
    fn const_attr(&mut self, value: Attr) -> Value {
        let at = Location::caller();
        let ty = match &value {
            Attr::DenseInts(ty, _)
            | Attr::DenseFloats(ty, _)
            | Attr::SplatInt(ty, _)
            | Attr::SplatFloat(ty, _) => Some(*ty),
            _ => None,
        };
        let mut op = OpBuilder::start(self, "arith.constant", at);
        match ty {
            Some(ty) => op.result(ty).attr("value", value).build().one(),
            None => {
                op.error("`const_attr` is for dense constants; use `const_int`, `const_float`, `const_bool` or `const_index`");
                op.build().one()
            }
        }
    }

    binary_ops! { false;
        addi => "arith.addi", subi => "arith.subi", muli => "arith.muli", divsi => "arith.divsi",
        divui => "arith.divui", remsi => "arith.remsi", remui => "arith.remui",
        ceildivsi => "arith.ceildivsi", ceildivui => "arith.ceildivui", floordivsi => "arith.floordivsi", andi => "arith.andi",
        ori => "arith.ori", xori => "arith.xori", shli => "arith.shli", shrsi => "arith.shrsi",
        shrui => "arith.shrui", maxsi => "arith.maxsi", maxui => "arith.maxui",
        minsi => "arith.minsi", minui => "arith.minui",
    }

    binary_ops! { true;
        addf => "arith.addf", subf => "arith.subf", mulf => "arith.mulf", divf => "arith.divf",
        remf => "arith.remf", maximumf => "arith.maximumf", minimumf => "arith.minimumf",
        maxnumf => "arith.maxnumf", minnumf => "arith.minnumf",
    }

    #[track_caller]
    fn negf(&mut self, a: Value) -> Value {
        let at = Location::caller();
        self.unary_float("arith.negf", a, at)
    }

    #[track_caller]
    fn cmpi(&mut self, pred: Predicate, a: Value, b: Value) -> Value {
        let at = Location::caller();
        self.compare("arith.cmpi", pred.name(), false, a, b, at)
    }

    #[track_caller]
    fn cmpf(&mut self, pred: FloatPredicate, a: Value, b: Value) -> Value {
        let at = Location::caller();
        self.compare("arith.cmpf", pred.name(), true, a, b, at)
    }

    #[track_caller]
    fn select(&mut self, cond: Value, a: Value, b: Value) -> Value {
        let at = Location::caller();
        if cond.is_poison() || a.is_poison() || b.is_poison() {
            return Value::POISON;
        }
        let problem = if !self.is_bool_like(cond.ty) {
            Some(format!(
                "the condition must be i1, found {}",
                self.type_string(cond.ty)
            ))
        } else if a.ty != b.ty {
            Some(format!(
                "the two choices have different types: {} and {}",
                self.type_string(a.ty),
                self.type_string(b.ty)
            ))
        } else {
            None
        };
        let mut op = OpBuilder::start(self, "arith.select", at);
        if let Some(p) = problem {
            op.error(p);
            return op.build().one();
        }
        op.operand(cond)
            .operand(a)
            .operand(b)
            .result(a.ty)
            .build()
            .one()
    }

    cast_ops! {
        extsi => "arith.extsi", Cast::ExtInt,
        extui => "arith.extui", Cast::ExtInt,
        trunci => "arith.trunci", Cast::TruncInt,
        extf => "arith.extf", Cast::ExtFloat,
        truncf => "arith.truncf", Cast::TruncFloat,
        sitofp => "arith.sitofp", Cast::IntToFloat,
        uitofp => "arith.uitofp", Cast::IntToFloat,
        fptosi => "arith.fptosi", Cast::FloatToInt,
        fptoui => "arith.fptoui", Cast::FloatToInt,
        index_cast => "arith.index_cast", Cast::IndexCast,
        index_castui => "arith.index_castui", Cast::IndexCast,
        bitcast => "arith.bitcast", Cast::Bitcast,
    }
}

impl Builder {
    fn compare(
        &mut self,
        name: &'static str,
        predicate: &'static str,
        float: bool,
        a: Value,
        b: Value,
        at: &'static Location<'static>,
    ) -> Value {
        if a.is_poison() || b.is_poison() {
            return Value::POISON;
        }
        let fits = if float {
            self.is_float_like(a.ty)
        } else {
            self.is_int_like(a.ty)
        };
        let problem = if !fits {
            Some(format!(
                "operands must be {} , found {}",
                if float { "floats" } else { "integers" },
                self.type_string(a.ty)
            ))
        } else if a.ty != b.ty {
            Some(format!(
                "operands have different types: {} and {}",
                self.type_string(a.ty),
                self.type_string(b.ty)
            ))
        } else {
            None
        };
        let i1 = self.i1();
        let result = self.with_element(a.ty, i1);
        let mut op = OpBuilder::start(self, name, at);
        if let Some(p) = problem {
            op.error(p);
            return op.build().one();
        }
        op.operand(a)
            .operand(b)
            .result(result)
            .attr("predicate", Attr::Str(predicate.to_owned()))
            .build()
            .one()
    }
}
