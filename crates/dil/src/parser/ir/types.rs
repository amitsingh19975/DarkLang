//! The type model.
//!
//! Types are uniqued in `Context::types`, so equal types have equal ids. Builtin types are
//! written bare (`i32`, `tensor<4xf32>`), dialect types with `!` (`!ns.name<…>`).
//!
//! Generic code adds three things:
//! - [`Type::Generic`], a type parameter `!gen.t<0: number>`;
//! - [`Dim::Param`] / [`VecDim::Param`], a value parameter `#gen.v<1>` used as a dimension;
//! - [`Type::Apply`], a `type.def` symbol applied to arguments that cannot be reduced (a
//!   recursive definition).
//!
//! [`subst`] replaces parameters by their bindings. It is the only mechanism specialization uses.

use std::{collections::HashMap, fmt::Display};

use smallvec::SmallVec;

use super::{
    context::Context,
    dialect::{ids::DialectPayload, reg::DialectId},
    ids::{AttrId, OpId, TypeId},
};
use dark_lang_common::value_store::StringLiteralId;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    /// `iN`: a signless integer. Whether it is signed is up to the operation (`divsi`, `divui`), as in MLIR.
    Integer(u32),
    /// `siN`: a signed integer; storage only (`arith` works on `iN`), as in MLIR.
    Signed(u32),
    /// `uiN`: an unsigned integer; storage only.
    Unsigned(u32),
    /// `mxi8`: the INT8 element of OCP MXINT8: two's complement with six fractional bits (a multiple of 1/64 in [-2, 127/64]). Storage only; it is a byte
    /// in memory and its value is the byte.
    Mxi8,
    /// `token`: names an operation or a region, carries no data and takes no space.
    Token,
    /// `opaque<"dialect", "text">`: a type of a dialect that is not registered, kept as its text; equal only to the same text.
    Opaque {
        dialect: StringLiteralId,
        text: StringLiteralId,
    },
    Float(FloatKind),
    /// Target-sized integer; its width is chosen by the `target` preprocessor.
    Index,
    /// `ptr`: an address; what it leads to is written on the ops that use it (see the memory ops of the `llvm` dialect); written `!llvm.ptr`.
    Ptr,

    /// `vector<4x[4]xf32>`
    Vector {
        elem: TypeId,
        dims: SmallVec<[VecDim; 2]>,
    },
    /// `tensor<4x?x1xf32>`
    Tensor {
        elem: TypeId,
        dims: SmallVec<[Dim; 2]>,
        attrs: AttrId,
    },
    /// `memref<4x?xf32>`
    Memref {
        elem: TypeId,
        dims: SmallVec<[Dim; 2]>,
        attrs: AttrId,
    },
    /// `tensor<*xf32>` / `memref<*xf32>`: the rank is not known.
    Unranked {
        memref: bool,
        elem: TypeId,
    },
    Complex(TypeId),
    /// `array<4xf32>`: `len` values of one type, one after the other (MLIR's `!llvm.array`).
    Array {
        elem: TypeId,
        /// Fixed, or a constant parameter `N` of the enclosing generic symbol (never `?`).
        len: Dim,
    },
    /// `struct<x: f32, y: f32>` / `union<i: i32, f: f32>`: named fields, structural (two equal
    /// field lists are the same type; a `type.def` gives one a name).
    Aggregate {
        kind: AggKind,
        fields: SmallVec<[Field; 3]>,
        /// How it is laid out in memory (see [`Repr`]).
        repr: Repr,
    },
    /// `(A, B) -> (C)`
    Func(TypeSig),

    /// `!ns.name<…>`, owned by a dialect; the payload is the dialect's own.
    Dialect {
        kind: StringLiteralId,
        dialect: DialectId,
        payload: DialectPayload,
    },

    /// A type parameter `T` of a generic symbol.
    Generic(GenericVar),
    /// `@list<T>`: a `type.def` symbol applied to arguments, kept when the definition is
    /// recursive and so cannot be expanded.
    Apply {
        def: OpId,
        args: SmallVec<[GenericArg; 2]>,
    },

    /// Type has been referenced but not yet resolved.
    Pending,
    /// Type could not be resolved due to lack of context or a semantic error.
    Poison,
}

/// Whether the fields of an [`Type::Aggregate`] are all present (`Struct`) or share storage
/// (`Union`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggKind {
    Struct,
    Union,
}

impl AggKind {
    pub fn name(self) -> &'static str {
        match self {
            AggKind::Struct => "struct",
            AggKind::Union => "union",
        }
    }
}

/// How an aggregate is laid out in memory: the language decides, per type, as C's `repr` and `packed` do.
///
/// The default is the language's own layout, `Reorder`: compact, and not the order of the declaration. C's layout is asked for (`struct<c, ...>`), and is what
/// everything that is shared with C or LLVM is: the tuple `!llvm.struct<(i32, f32)>`, a memref's descriptor, the type-information records, a struct that crosses
/// an `extern` call. A union has all its fields at offset 0 whichever it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Repr {
    /// The fields in the order they are declared, each at a multiple of its alignment: what C does. Written `c`.
    C,
    /// The fields placed by decreasing alignment, so no padding lies between them: the smallest the struct can be, at
    /// the cost of an offset that is not the order of the declaration. The default, so it has no keyword (`reorder` still reads as it).
    #[default]
    Reorder,
    /// As Zig's `packed struct`: one integer of as many bits as the fields hold, the first field in its least significant
    /// bits, whatever the target (so a field of 3 bits and one of 5 make a byte). It holds integers, floats, pointers
    /// and other packed aggregates only. In memory the integer is stored as the target stores any integer.
    Packed,
}

impl Repr {
    pub fn keyword(self) -> Option<&'static str> {
        match self {
            Repr::C => Some("c"),
            Repr::Reorder => None,
            Repr::Packed => Some("packed"),
        }
    }
}

/// A named field of an aggregate type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Field {
    pub name: StringLiteralId,
    pub ty: TypeId,
}

impl Type {
    /// The width of an integer of any signedness.
    pub fn int_bits(&self) -> Option<u32> {
        match self {
            Type::Integer(n) => Some(*n),
            _ => None,
        }
    }

    /// Whether this is an integer of any signedness (not `index`).
    pub fn is_int(&self) -> bool {
        self.int_bits().is_some()
    }

    /// The index of the field called `name` in an aggregate.
    pub fn field_index(&self, module: &super::module::Module, name: &str) -> Option<usize> {
        // an array's elements are named by position
        if let Type::Array { len, .. } = self {
            return name
                .parse::<usize>()
                .ok()
                .filter(|&i| len.value().is_none_or(|n| (i as u64) < n));
        }
        let Type::Aggregate { fields, .. } = self else {
            return None;
        };
        fields
            .iter()
            .position(|f| module.get_string(f.name) == name)
    }

    /// A type that stands for something of unbounded size or identity behind a reference, so a
    /// type may contain itself through it.
    pub fn is_indirection(&self) -> bool {
        match self {
            Type::Func(_) | Type::Memref { .. } | Type::Unranked { memref: true, .. } => true,
            Type::Tensor { dims, .. } => dims.iter().any(|d| !d.is_fixed()),
            _ => false,
        }
    }
}

/// A parameter of a generic symbol, written where it is used: `!gen.t<0: number>` (a type parameter) or `#gen.v<1>` (a value parameter).
/// `index` is its position among the parameters of the **nearest enclosing generic symbol** (a function or a `type.def`), and `bound` is
/// what it was written with, which every use of the position repeats (an alias keeps that short: `!T = !gen.t<0: number>`). It names no
/// op, so cloning, inlining and moving a body need no remapping, and instantiating is replacing position `i` by the `i`th argument (bindings
/// are by position). Which symbol a parameter belongs to is where the type is used: [`Module::enclosing_generic`] finds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GenericVar {
    pub index: u32,
    pub bound: Bound,
}

/// What a parameter is bounded by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bound {
    /// A type parameter and the trait it must satisfy (`type` when none is written).
    Trait(StringLiteralId),
    /// A value parameter and the type of its value (`index` when none is written).
    Value(TypeId),
}

impl GenericVar {
    /// The type parameter at `index` bounded by the trait `bound`.
    pub fn of_trait(ctx: &Context, index: u32, bound: &str) -> Self {
        Self { index, bound: Bound::Trait(ctx.value_store().string_literals().intern(bound)) }
    }

    /// The value parameter at `index` whose value has type `ty`.
    pub fn of_value(index: u32, ty: TypeId) -> Self {
        Self { index, bound: Bound::Value(ty) }
    }

    /// The trait of a type parameter.
    pub fn trait_name(&self, ctx: &Context) -> Option<&'static str> {
        match self.bound {
            Bound::Trait(s) => Some(ctx.value_store().string_literals_ref().get(s)),
            Bound::Value(_) => None,
        }
    }

    pub fn is_value(&self) -> bool {
        matches!(self.bound, Bound::Value(_))
    }
}

/// An argument of a symbol application or a binding: a type, or a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GenericArg {
    Type(TypeId),
    /// A constant value (an attribute, such as an integer).
    Const(AttrId),
    /// A parameter of the enclosing generic symbol passed through (`@matrix<T, N>`).
    Param(GenericVar),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TypeSig {
    pub inputs: SmallVec<[TypeId; 1]>,
    pub outputs: SmallVec<[TypeId; 1]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatKind {
    F16,     // half
    BF16,    // bfloat
    F32,     // float
    F64,     // double
    F80,     // x86_fp80
    F128,    // fp128
    PpcF128, // ppc_fp128
    /// NVIDIA's TensorFloat-32: 8 exponent bits and 10 of mantissa, kept in the 32 bits of an `f32` with the low bits zero.
    TF32,
    // The 8-bit floats (OCP and the ones that came before them): `E5M2` is IEEE-like, `FN` has no infinity (NaN is all ones), `FNUZ` has no
    // infinity and no negative zero (NaN is the pattern with only the sign bit), `B11` biases the exponent by 11; `E8M0FNU` is an exponent alone.
    F8E3M4,
    F8E4M3,
    F8E4M3FN,
    F8E4M3FNUZ,
    F8E4M3B11FNUZ,
    F8E5M2,
    F8E5M2FNUZ,
    F8E8M0FNU,
    /// 5 exponent and 3 mantissa bits, no sign: a negative number is NaN.
    F8E5M3FNU,
    // The 6 and 4-bit floats of the OCP microscaling formats: finite only.
    F6E2M3FN,
    F6E3M2FN,
    F4E2M1FN,
}

/// How a small float treats the patterns that are not numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanMode {
    /// IEEE: an exponent of all ones is infinity (mantissa 0) or NaN.
    Ieee,
    /// No infinity; NaN is the pattern of all ones (exponent and mantissa), signed or not.
    AllOnes,
    /// No infinity and no negative zero; NaN is the pattern that would be negative zero.
    NegZero,
    /// Finite only: every pattern is a number.
    Finite,
    /// `f8E8M0FNU`: an unsigned exponent alone, no zero; NaN is all ones.
    Scale,
    /// `f8E5M3FNU`: like `AllOnes` with no sign bit; a negative number is NaN.
    Unsigned,
}

/// The layout of a float that is a few bits wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    /// The bits of the type (4, 6, 8, 16, 19).
    pub bits: u32,
    pub exp: u32,
    pub man: u32,
    pub bias: i32,
    pub nan: NanMode,
    /// The bytes one takes in memory (a type of fewer than 8 bits has a byte of its own; a `tf32` the four of an `f32`).
    pub storage: u32,
}

impl Format {
    pub fn precision(&self) -> u32 {
        self.man + 1
    }

    /// The exponent of the smallest normal number (below it the numbers are subnormal).
    pub fn emin(&self) -> i32 {
        1 - self.bias
    }

    /// Whether the type has a sign bit.
    pub fn signed(&self) -> bool {
        !matches!(self.nan, NanMode::Scale | NanMode::Unsigned)
    }

    pub fn has_inf(&self) -> bool {
        self.nan == NanMode::Ieee
    }

    pub fn has_nan(&self) -> bool {
        self.nan != NanMode::Finite
    }

    /// The largest finite value.
    pub fn max(&self) -> f64 {
        if self.nan == NanMode::Scale {
            return 2f64.powi(127);
        }
        let all = (1i32 << self.exp) - 1;
        let (top, last_mantissa) = match self.nan {
            NanMode::Ieee => (all - 1, (1u64 << self.man) - 1),
            NanMode::AllOnes | NanMode::Unsigned => (all, (1u64 << self.man) - 2),
            _ => (all, (1u64 << self.man) - 1),
        };
        (1.0 + last_mantissa as f64 / (1u64 << self.man) as f64) * 2f64.powi(top - self.bias)
    }

    /// `x` rounded to this format (nearest, ties to even), still in an `f64`: an overflow is infinity where the format has one, else NaN where it has
    /// that, else the largest value.
    pub fn round(&self, x: f64) -> f64 {
        if x.is_nan() {
            return if self.has_nan() { f64::NAN } else { 0.0 };
        }
        if self.nan == NanMode::Scale {
            if x <= 0.0 {
                return f64::NAN;
            }
            if x.is_infinite() {
                return f64::NAN;
            }
            // the nearest power of two in the logarithm, ties to the even exponent
            let e = x.log2();
            let r = e.round_ties_even().clamp(-127.0, 127.0);
            return 2f64.powf(r);
        }
        if self.nan == NanMode::Unsigned && (x < 0.0 || (x.is_infinite() && x < 0.0)) {
            return f64::NAN;
        }
        let overflow = |sign: f64| {
            if self.has_inf() {
                f64::INFINITY.copysign(sign)
            } else if self.has_nan() {
                f64::NAN
            } else {
                self.max().copysign(sign)
            }
        };
        if x.is_infinite() {
            return overflow(x);
        }
        if x == 0.0 {
            return if self.nan == NanMode::NegZero { 0.0 } else { x };
        }
        let exponent = (x.abs().log2().floor() as i32).max(self.emin());
        let quantum = 2f64.powi(exponent - self.man as i32);
        let rounded = (x / quantum).round_ties_even() * quantum;
        if rounded.abs() > self.max() {
            return overflow(x);
        }
        if rounded == 0.0 && self.nan == NanMode::NegZero {
            return 0.0;
        }
        rounded
    }

    /// The bits of a value of this format (`x` is one: see [`Self::round`]).
    pub fn to_bits(&self, x: f64) -> u64 {
        let sign_bit = if self.signed() { 1u64 << (self.bits - 1) } else { 0 };
        if self.nan == NanMode::Scale {
            return if x.is_nan() { 0xFF } else { (x.log2().round() as i64 + 127) as u64 };
        }
        if x.is_nan() {
            return match self.nan {
                NanMode::Ieee => (((1u64 << self.exp) - 1) << self.man) | (1u64 << (self.man - 1)),
                NanMode::AllOnes => (1u64 << (self.bits - 1)) - 1,
                NanMode::Unsigned => (1u64 << self.bits) - 1,
                NanMode::NegZero => sign_bit,
                _ => 0,
            };
        }
        let sign = if x.is_sign_negative() && !(x == 0.0 && self.nan == NanMode::NegZero) { sign_bit } else { 0 };
        if x.is_infinite() {
            return sign | (((1u64 << self.exp) - 1) << self.man);
        }
        let a = x.abs();
        if a == 0.0 {
            return sign;
        }
        let e = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023;
        if e < self.emin() {
            // subnormal: a multiple of the smallest step
            return sign | (a / 2f64.powi(self.emin() - self.man as i32)) as u64;
        }
        let mantissa = ((a / 2f64.powi(e) - 1.0) * (1u64 << self.man) as f64) as u64;
        sign | (((e + self.bias) as u64) << self.man) | mantissa
    }

    /// The value the bits of this format are.
    pub fn from_bits(&self, bits: u64) -> f64 {
        if self.nan == NanMode::Scale {
            return if bits & 0xFF == 0xFF { f64::NAN } else { 2f64.powi((bits & 0xFF) as i32 - 127) };
        }
        let sign_bit = 1u64 << (self.bits - 1);
        let negative = self.signed() && bits & sign_bit != 0;
        let e = ((bits >> self.man) & ((1u64 << self.exp) - 1)) as i32;
        let m = bits & ((1u64 << self.man) - 1);
        let all = (1i32 << self.exp) - 1;
        let special = match self.nan {
            NanMode::Ieee if e == all => Some(if m == 0 { f64::INFINITY } else { f64::NAN }),
            NanMode::AllOnes | NanMode::Unsigned if e == all && m == (1u64 << self.man) - 1 => Some(f64::NAN),
            NanMode::NegZero if bits & ((1u64 << self.bits) - 1) == sign_bit => Some(f64::NAN),
            _ => None,
        };
        let magnitude = match special {
            Some(v) if v.is_nan() => return f64::NAN,
            Some(v) => v,
            None if e == 0 => m as f64 * 2f64.powi(self.emin() - self.man as i32),
            None => (1.0 + m as f64 / (1u64 << self.man) as f64) * 2f64.powi(e - self.bias),
        };
        if negative { -magnitude } else { magnitude }
    }
}

impl FloatKind {
    pub fn name(self) -> &'static str {
        match self {
            FloatKind::F16 => "f16",
            FloatKind::BF16 => "bf16",
            FloatKind::F32 => "f32",
            FloatKind::F64 => "f64",
            FloatKind::F80 => "f80",
            FloatKind::F128 => "f128",
            FloatKind::PpcF128 => "ppcf128",
            FloatKind::TF32 => "tf32",
            FloatKind::F8E3M4 => "f8E3M4",
            FloatKind::F8E4M3 => "f8E4M3",
            FloatKind::F8E4M3FN => "f8E4M3FN",
            FloatKind::F8E4M3FNUZ => "f8E4M3FNUZ",
            FloatKind::F8E4M3B11FNUZ => "f8E4M3B11FNUZ",
            FloatKind::F8E5M2 => "f8E5M2",
            FloatKind::F8E5M2FNUZ => "f8E5M2FNUZ",
            FloatKind::F8E8M0FNU => "f8E8M0FNU",
            FloatKind::F8E5M3FNU => "f8E5M3FNU",
            FloatKind::F6E2M3FN => "f6E2M3FN",
            FloatKind::F6E3M2FN => "f6E3M2FN",
            FloatKind::F4E2M1FN => "f4E2M1FN",
        }
    }

    pub const ALL: [FloatKind; 20] = [
        FloatKind::F16,
        FloatKind::BF16,
        FloatKind::F32,
        FloatKind::F64,
        FloatKind::F80,
        FloatKind::F128,
        FloatKind::PpcF128,
        FloatKind::TF32,
        FloatKind::F8E3M4,
        FloatKind::F8E4M3,
        FloatKind::F8E4M3FN,
        FloatKind::F8E4M3FNUZ,
        FloatKind::F8E4M3B11FNUZ,
        FloatKind::F8E5M2,
        FloatKind::F8E5M2FNUZ,
        FloatKind::F8E8M0FNU,
        FloatKind::F8E5M3FNU,
        FloatKind::F6E2M3FN,
        FloatKind::F6E3M2FN,
        FloatKind::F4E2M1FN,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// The layout of the floats that are only a few bits wide (`f8E5M2`, `tf32`, …), `None` for the IEEE ones the VM has other code for.
    pub fn format(self) -> Option<Format> {
        let f = |bits, exp, man, bias, nan, storage| Some(Format { bits, exp, man, bias, nan, storage });
        match self {
            FloatKind::TF32 => f(19, 8, 10, 127, NanMode::Ieee, 4),
            FloatKind::F8E3M4 => f(8, 3, 4, 3, NanMode::Ieee, 1),
            FloatKind::F8E4M3 => f(8, 4, 3, 7, NanMode::Ieee, 1),
            FloatKind::F8E4M3FN => f(8, 4, 3, 7, NanMode::AllOnes, 1),
            FloatKind::F8E4M3FNUZ => f(8, 4, 3, 8, NanMode::NegZero, 1),
            FloatKind::F8E4M3B11FNUZ => f(8, 4, 3, 11, NanMode::NegZero, 1),
            FloatKind::F8E5M2 => f(8, 5, 2, 15, NanMode::Ieee, 1),
            FloatKind::F8E5M2FNUZ => f(8, 5, 2, 16, NanMode::NegZero, 1),
            FloatKind::F8E8M0FNU => f(8, 8, 0, 127, NanMode::Scale, 1),
            FloatKind::F8E5M3FNU => f(8, 5, 3, 15, NanMode::Unsigned, 1),
            FloatKind::F6E2M3FN => f(6, 2, 3, 1, NanMode::Finite, 1),
            FloatKind::F6E3M2FN => f(6, 3, 2, 3, NanMode::Finite, 1),
            FloatKind::F4E2M1FN => f(4, 2, 1, 1, NanMode::Finite, 1),
            _ => None,
        }
    }

    /// The bits of the type.
    pub fn width(self) -> u32 {
        match self {
            FloatKind::F16 | FloatKind::BF16 => 16,
            FloatKind::F32 => 32,
            FloatKind::F64 => 64,
            FloatKind::F80 => 80,
            FloatKind::F128 | FloatKind::PpcF128 => 128,
            other => other.format().map_or(0, |f| f.bits),
        }
    }

    /// The bits a value of the type is in memory (the low `width` bits of a byte, or for `tf32` the bits of an `f32`), from the value.
    pub fn to_storage_bits(self, x: f64) -> u64 {
        match (self, self.format()) {
            (FloatKind::TF32, _) => u64::from((x as f32).to_bits()),
            (_, Some(f)) => f.to_bits(x),
            _ => x.to_bits(),
        }
    }

    /// The value of bits of memory.
    pub fn from_storage_bits(self, bits: u64) -> f64 {
        match (self, self.format()) {
            (FloatKind::TF32, _) => f64::from(f32::from_bits(bits as u32)),
            (_, Some(f)) => f.from_bits(bits),
            _ => f64::from_bits(bits),
        }
    }

    /// The bytes one takes in memory.
    pub fn storage_bytes(self) -> u32 {
        match self {
            FloatKind::F80 => 16,
            FloatKind::PpcF128 | FloatKind::F128 => 16,
            other => other.format().map_or_else(|| other.width() / 8, |f| f.storage),
        }
    }
}

impl Display for FloatKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One dimension of a vector type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecDim {
    Fixed(u32),
    /// `[4]`: a multiple of the hardware vector length.
    Scalable(u32),
    Param(GenericVar),
}

impl VecDim {
    pub fn is_fixed(&self) -> bool {
        matches!(self, VecDim::Fixed(_))
    }

    pub fn is_scalable(&self) -> bool {
        matches!(self, VecDim::Scalable(_))
    }

    /// The extent, when known.
    pub fn value(&self) -> Option<u32> {
        match self {
            VecDim::Fixed(n) | VecDim::Scalable(n) => Some(*n),
            VecDim::Param(_) => None,
        }
    }
}

/// One dimension of a tensor or memref type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dim {
    Fixed(u64),
    /// `?`
    Dynamic,
    /// A constant parameter `N` of the enclosing generic symbol.
    Param(GenericVar),
}

impl Dim {
    pub fn is_fixed(&self) -> bool {
        matches!(self, Dim::Fixed(_))
    }

    /// The extent, when known.
    pub fn value(&self) -> Option<u64> {
        match self {
            Dim::Fixed(n) => Some(*n),
            _ => None,
        }
    }
}

// MARK: Unification

/// Matches `pattern` (which may mention parameters) against the concrete `actual`, recording
/// what each parameter must be. False if they cannot match or a parameter would need two
/// different values. Structure is compared as `subst` would rebuild it, so
/// `subst(pattern, bindings) == actual` afterwards when this returns true and every parameter
/// of the pattern got bound.
pub fn unify(ctx: &Context, pattern: TypeId, actual: TypeId, bindings: &mut Bindings) -> bool {
    // A parameter is a position, so the callee's `T` and a caller's own `T` are the same type: equal types still bind what the pattern names
    // (to the caller's parameter), and only a pattern with no parameter in it is done when it equals what it is matched against.
    if pattern == actual && !is_generic(ctx, pattern) {
        return true;
    }
    let (p, a) = (pattern.base(), actual.base());
    let (Some(pt), Some(at)) = (ctx.get_type(p), ctx.get_type(a)) else {
        return false;
    };

    fn bind(bindings: &mut Bindings, var: GenericVar, value: Binding) -> bool {
        match bindings.get(var) {
            Some(existing) => existing == value,
            None => {
                bindings.insert(var, value);
                true
            }
        }
    }

    match (pt, at) {
        (Type::Generic(var), _) => bind(bindings, *var, Binding::Type(a)),
        (Type::Vector { elem: pe, dims: pd }, Type::Vector { elem: ae, dims: ad }) => {
            pd.len() == ad.len()
                && pd.iter().zip(ad).all(|(p, a)| match (p, a) {
                    (VecDim::Param(var), VecDim::Fixed(n)) => {
                        bind(bindings, *var, Binding::Extent(*n as u64))
                    }
                    (p, a) => p == a,
                })
                && unify(ctx, *pe, *ae, bindings)
        }
        (
            Type::Tensor {
                elem: pe,
                dims: pd,
                attrs: pa,
            },
            Type::Tensor {
                elem: ae,
                dims: ad,
                attrs: aa,
            },
        )
        | (
            Type::Memref {
                elem: pe,
                dims: pd,
                attrs: pa,
            },
            Type::Memref {
                elem: ae,
                dims: ad,
                attrs: aa,
            },
        ) => {
            pa == aa
                && pd.len() == ad.len()
                && pd.iter().zip(ad).all(|(p, a)| match (p, a) {
                    (Dim::Param(var), Dim::Fixed(n)) => bind(bindings, *var, Binding::Extent(*n)),
                    (Dim::Param(var), Dim::Dynamic) => bind(bindings, *var, Binding::Dynamic),
                    (p, a) => p == a,
                })
                && unify(ctx, *pe, *ae, bindings)
        }
        (Type::Complex(p), Type::Complex(a)) => unify(ctx, *p, *a, bindings),
        (Type::Array { elem: pe, len: pl }, Type::Array { elem: ae, len: al }) => {
            (match (pl, al) {
                (Dim::Param(var), Dim::Fixed(n)) => bind(bindings, *var, Binding::Extent(*n)),
                (p, a) => p == a,
            }) && unify(ctx, *pe, *ae, bindings)
        }
        (
            Type::Unranked {
                memref: pm,
                elem: pe,
            },
            Type::Unranked {
                memref: am,
                elem: ae,
            },
        ) => pm == am && unify(ctx, *pe, *ae, bindings),
        (
            Type::Aggregate {
                kind: pk,
                fields: pf,
                ..
            },
            Type::Aggregate {
                kind: ak,
                fields: af,
                ..
            },
        ) => {
            pk == ak
                && pf.len() == af.len()
                && pf
                    .iter()
                    .zip(af)
                    .all(|(p, a)| p.name == a.name && unify(ctx, p.ty, a.ty, bindings))
        }
        (Type::Func(ps), Type::Func(as_)) => {
            ps.inputs.len() == as_.inputs.len()
                && ps.outputs.len() == as_.outputs.len()
                && ps
                    .inputs
                    .iter()
                    .zip(&as_.inputs)
                    .chain(ps.outputs.iter().zip(&as_.outputs))
                    .all(|(p, a)| unify(ctx, *p, *a, bindings))
        }
        (Type::Apply { def: pd, args: pa }, Type::Apply { def: ad, args: aa }) => {
            pd == ad
                && pa.len() == aa.len()
                && pa.iter().zip(aa).all(|(p, a)| match (p, a) {
                    (GenericArg::Type(p), GenericArg::Type(a)) => unify(ctx, *p, *a, bindings),
                    (GenericArg::Param(var), GenericArg::Type(t)) => {
                        bind(bindings, *var, Binding::Type(*t))
                    }
                    (GenericArg::Param(var), GenericArg::Const(c)) => {
                        bind(bindings, *var, Binding::Const(*c))
                    }
                    (p, a) => p == a,
                })
        }
        (p, a) => p == a,
    }
}

// MARK: Substitution

/// What a parameter is replaced with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Binding {
    Type(TypeId),
    /// A constant extent: replaces a dimension parameter.
    Extent(u64),
    /// Replaces a dimension parameter with `?`.
    Dynamic,
    /// A constant that is not an extent (passed through to `Apply` arguments).
    Const(AttrId),
    /// Another generic symbol's parameter, passed in its place (`@m<N>` inside a function that
    /// has `N`): a dimension parameter becomes that parameter.
    Param(GenericVar),
}

/// Parameter -> value, by position. Small and linearly searched: a symbol has few parameters. Equal binding
/// sets hash equal, which is what the specialization cache keys on (keep entries sorted by
/// `index` when building a key).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Bindings(SmallVec<[(u32, Binding); 4]>);

impl Bindings {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, var: GenericVar, binding: Binding) -> Self {
        self.insert(var, binding);
        self
    }

    /// Binds `var`, replacing an earlier binding of the same parameter.
    pub fn insert(&mut self, var: GenericVar, binding: Binding) {
        self.insert_at(var.index, binding);
    }

    /// Binds the parameter at `index`, replacing an earlier binding of it.
    pub fn insert_at(&mut self, index: u32, binding: Binding) {
        match self.0.iter_mut().find(|(i, _)| *i == index) {
            Some(slot) => slot.1 = binding,
            None => self.0.push((index, binding)),
        }
    }

    pub fn get(&self, var: GenericVar) -> Option<Binding> {
        self.at(var.index)
    }

    /// The binding of the parameter at `index`.
    pub fn at(&self, index: u32) -> Option<Binding> {
        self.0.iter().find(|(i, _)| *i == index).map(|(_, b)| *b)
    }

    /// The positions bound, with what each is bound to.
    pub fn iter(&self) -> impl Iterator<Item = (u32, Binding)> + '_ {
        self.0.iter().copied()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// Replaces every bound parameter in `ty`. Unbound parameters stay, so partial specialization
/// works. The `const` qualifier of `ty` is kept. Returns `ty` itself (same id) when nothing
/// changed, because types are uniqued.
///
/// Attributes inside types (`tensor` encodings) and dialect payloads are not looked into.
pub fn subst(ctx: &Context, ty: TypeId, bindings: &Bindings) -> TypeId {
    if bindings.is_empty() {
        return ty;
    }
    Subst {
        ctx,
        bindings,
        memo: HashMap::new(),
    }
    .ty(ty)
}

/// Whether `ty` mentions any parameter or applies a `type.def`. Generic-free types need no
/// substitution, so passes can skip them.
pub fn is_generic(ctx: &Context, ty: TypeId) -> bool {
    fn go(ctx: &Context, ty: TypeId, memo: &mut HashMap<TypeId, bool>) -> bool {
        let base = ty.base();
        if let Some(&known) = memo.get(&base) {
            return known;
        }
        let result = match ctx.get_type(base) {
            None => false,
            Some(t) => match t {
                Type::Generic(_) | Type::Apply { .. } => true,
                Type::Vector { elem, dims } => {
                    dims.iter().any(|d| matches!(d, VecDim::Param(_))) || go(ctx, *elem, memo)
                }
                Type::Tensor { elem, dims, .. } | Type::Memref { elem, dims, .. } => {
                    dims.iter().any(|d| matches!(d, Dim::Param(_))) || go(ctx, *elem, memo)
                }
                Type::Complex(inner) => go(ctx, *inner, memo),
                Type::Array { elem, len } => {
                    matches!(len, Dim::Param(_)) || go(ctx, *elem, memo)
                }
                Type::Unranked { elem, .. } => go(ctx, *elem, memo),
                Type::Aggregate { fields, .. } => fields.iter().any(|f| go(ctx, f.ty, memo)),
                Type::Func(sig) => sig
                    .inputs
                    .iter()
                    .chain(&sig.outputs)
                    .any(|t| go(ctx, *t, memo)),
                _ => false,
            },
        };
        memo.insert(base, result);
        result
    }
    go(ctx, ty, &mut HashMap::new())
}

/// Calls `found` with every parameter `ty` mentions (a type parameter, a dimension, an argument of an application), once per distinct
/// type visited. `seen` is shared between calls, so walking many types visits each shared subtree once.
pub fn params_of(ctx: &Context, ty: TypeId, seen: &mut std::collections::HashSet<TypeId>, found: &mut dyn FnMut(GenericVar)) {
    let base = ty.base();
    if !seen.insert(base) {
        return;
    }
    let Some(t) = ctx.get_type(base) else {
        return;
    };
    let dim = |d: &Dim, found: &mut dyn FnMut(GenericVar)| {
        if let Dim::Param(v) = d {
            found(*v);
        }
    };
    match t {
        Type::Generic(var) => found(*var),
        Type::Vector { elem, dims } => {
            for d in dims {
                if let VecDim::Param(v) = d {
                    found(*v);
                }
            }
            params_of(ctx, *elem, seen, found);
        }
        Type::Tensor { elem, dims, .. } | Type::Memref { elem, dims, .. } => {
            for d in dims {
                dim(d, found);
            }
            params_of(ctx, *elem, seen, found);
        }
        Type::Array { elem, len } => {
            dim(len, found);
            params_of(ctx, *elem, seen, found);
        }
        Type::Complex(inner) | Type::Unranked { elem: inner, .. } => params_of(ctx, *inner, seen, found),
        Type::Aggregate { fields, .. } => {
            for f in fields.iter() {
                params_of(ctx, f.ty, seen, found);
            }
        }
        Type::Func(sig) => {
            for t in sig.inputs.iter().chain(&sig.outputs) {
                params_of(ctx, *t, seen, found);
            }
        }
        Type::Apply { args, .. } => {
            for a in args.iter() {
                match a {
                    GenericArg::Type(t) => params_of(ctx, *t, seen, found),
                    GenericArg::Param(v) => found(*v),
                    GenericArg::Const(_) => {}
                }
            }
        }
        _ => {}
    }
}

struct Subst<'a> {
    ctx: &'a Context,
    bindings: &'a Bindings,
    /// Shared subtrees (a type used many times) are rewritten once per call.
    memo: HashMap<TypeId, TypeId>,
}

impl Subst<'_> {
    fn ty(&mut self, id: TypeId) -> TypeId {
        let base = id.base();
        let constness = id.is_const();
        let out = match self.memo.get(&base) {
            Some(&done) => done,
            None => {
                let done = self.base(base);
                self.memo.insert(base, done);
                done
            }
        };
        if constness { out.with_const() } else { out }
    }

    fn base(&mut self, id: TypeId) -> TypeId {
        let Some(t) = self.ctx.get_type(id) else {
            return id;
        };
        let new = match t {
            Type::Generic(var) => {
                return match self.bindings.get(*var) {
                    Some(Binding::Type(bound)) => bound,
                    // a type parameter bound to a non-type is a caller bug; keep it visible
                    _ => id,
                };
            }
            Type::Vector { elem, dims } => Type::Vector {
                elem: self.ty(*elem),
                dims: dims.iter().map(|d| self.vec_dim(*d)).collect(),
            },
            Type::Tensor { elem, dims, attrs } => Type::Tensor {
                elem: self.ty(*elem),
                dims: dims.iter().map(|d| self.dim(*d)).collect(),
                attrs: *attrs,
            },
            Type::Memref { elem, dims, attrs } => Type::Memref {
                elem: self.ty(*elem),
                dims: dims.iter().map(|d| self.dim(*d)).collect(),
                attrs: *attrs,
            },
            Type::Complex(inner) => Type::Complex(self.ty(*inner)),
            Type::Array { elem, len } => Type::Array {
                elem: self.ty(*elem),
                len: self.dim(*len),
            },
            Type::Unranked { memref, elem } => Type::Unranked {
                memref: *memref,
                elem: self.ty(*elem),
            },
            Type::Aggregate { kind, fields, repr } => Type::Aggregate {
                kind: *kind,
                fields: fields
                    .iter()
                    .map(|f| Field {
                        name: f.name,
                        ty: self.ty(f.ty),
                    })
                    .collect(),
                repr: *repr,
            },
            Type::Func(sig) => Type::Func(TypeSig {
                inputs: sig.inputs.iter().map(|t| self.ty(*t)).collect(),
                outputs: sig.outputs.iter().map(|t| self.ty(*t)).collect(),
            }),
            Type::Apply { def, args } => Type::Apply {
                def: *def,
                args: args.iter().map(|a| self.arg(*a)).collect(),
            },
            // leaves and dialect-owned types
            _ => return id,
        };
        if &new == t {
            id
        } else {
            self.ctx.intern_type(new)
        }
    }

    fn dim(&self, d: Dim) -> Dim {
        match d {
            Dim::Param(var) => match self.bindings.get(var) {
                Some(Binding::Extent(n)) => Dim::Fixed(n),
                Some(Binding::Dynamic) => Dim::Dynamic,
                Some(Binding::Param(other)) => Dim::Param(other),
                _ => d,
            },
            other => other,
        }
    }

    fn vec_dim(&self, d: VecDim) -> VecDim {
        match d {
            VecDim::Param(var) => match self.bindings.get(var) {
                Some(Binding::Extent(n)) if n <= u32::MAX as u64 => VecDim::Fixed(n as u32),
                Some(Binding::Param(other)) => VecDim::Param(other),
                _ => d,
            },
            other => other,
        }
    }

    fn arg(&mut self, a: GenericArg) -> GenericArg {
        match a {
            GenericArg::Type(t) => GenericArg::Type(self.ty(t)),
            GenericArg::Const(_) => a,
            GenericArg::Param(var) => match self.bindings.get(var) {
                Some(Binding::Type(t)) => GenericArg::Type(t),
                Some(Binding::Const(c)) => GenericArg::Const(c),
                Some(Binding::Param(other)) => GenericArg::Param(other),
                _ => a,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dark_lang_adt::arena::Arena;
    use smallvec::smallvec;

    /// Real `OpId`s need an arena; the value stored is irrelevant.
    fn owner() -> OpId {
        let mut a: Arena<u8, OpId> = Arena::new();
        a.insert(0)
    }

    /// A parameter at `index`; these tests never read its bound.
    fn var(_owner: OpId, index: u32) -> GenericVar {
        GenericVar { index, bound: Bound::Value(TypeId::POISON) }
    }

    #[test]
    fn small_floats_round_to_their_grid() {
        let f = |k: FloatKind| k.format().expect("a small float");
        // e4m3fn: max 448, no infinity, overflow is NaN
        let e4m3fn = f(FloatKind::F8E4M3FN);
        assert_eq!(e4m3fn.max(), 448.0);
        assert_eq!(e4m3fn.round(1.0), 1.0);
        assert_eq!(e4m3fn.round(1.06), 1.0);
        assert_eq!(e4m3fn.round(1.07), 1.125);
        assert!(e4m3fn.round(1000.0).is_nan());
        // e5m2 is IEEE-like: max 57344, overflow is infinity
        let e5m2 = f(FloatKind::F8E5M2);
        assert_eq!(e5m2.max(), 57344.0);
        assert_eq!(e5m2.round(1e9), f64::INFINITY);
        // e5m3fnu: unsigned, max 114688, a negative is NaN
        let e5m3 = f(FloatKind::F8E5M3FNU);
        assert_eq!(e5m3.max(), 114688.0);
        assert!(e5m3.round(-1.0).is_nan());
        assert_eq!(e5m3.round(1.07), 1.125);
        // e2m1: 0, .5, 1, 1.5, 2, 3, 4, 6
        let e2m1 = f(FloatKind::F4E2M1FN);
        assert_eq!(e2m1.max(), 6.0);
        for (x, y) in [(0.7, 0.5), (0.8, 1.0), (2.4, 2.0), (2.6, 3.0), (5.1, 6.0)] {
            assert_eq!(e2m1.round(x), y, "{x}");
        }
    }

    #[test]
    fn small_floats_survive_their_bits() {
        for k in FloatKind::ALL {
            let Some(f) = k.format() else { continue };
            if f.bits > 8 {
                continue;
            }
            for bits in 0..(1u64 << f.bits) {
                let x = f.from_bits(bits);
                if x.is_nan() {
                    continue;
                }
                assert_eq!(f.to_bits(x), bits, "{} {bits:#x} = {x}", k.name());
            }
        }
    }

    #[test]
    fn equal_types_are_one_id_and_different_ones_are_not() {
        let ctx = Context::new();
        let index = ctx.intern_type(Type::Index);
        let array = |len| {
            ctx.intern_type(Type::Array {
                elem: index,
                len: Dim::Fixed(len),
            })
        };
        assert_eq!(array(3), array(3));
        assert_ne!(array(3), array(4));
        assert_eq!(ctx.intern_type(Type::Ptr), ctx.intern_type(Type::Ptr));
    }

    /// `tuple<…>`: a struct whose fields are named by position.
    fn tuple_of(ctx: &Context, items: &[TypeId]) -> TypeId {
        let store = dark_lang_common::value_store::SharedValueStores::new();
        ctx.intern_type(Type::Aggregate {
            kind: AggKind::Struct,
            fields: items
                .iter()
                .enumerate()
                .map(|(i, t)| Field {
                    name: store.string_literals().intern(&i.to_string()),
                    ty: *t,
                })
                .collect(),
            repr: Repr::default(),
        })
    }

    fn i32_(ctx: &Context) -> TypeId {
        ctx.intern_type(Type::Integer(32))
    }

    fn tensor(ctx: &Context, elem: TypeId, dims: &[Dim]) -> TypeId {
        ctx.intern_type(Type::Tensor {
            elem,
            dims: dims.iter().copied().collect(),
            attrs: AttrId::INVALID,
        })
    }

    #[test]
    fn type_parameter_is_replaced() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        assert_eq!(subst(&ctx, gt, &b), i32_(&ctx));
    }

    #[test]
    fn nested_parameters_in_shapes() {
        let ctx = Context::new();
        let o = owner();
        let (t, n) = (var(o, 0), var(o, 1));
        let gt = ctx.intern_type(Type::Generic(t));
        let generic = tensor(&ctx, gt, &[Dim::Param(n), Dim::Fixed(4)]);
        assert!(is_generic(&ctx, generic));

        let b = Bindings::new()
            .with(t, Binding::Type(i32_(&ctx)))
            .with(n, Binding::Extent(16));
        let concrete = subst(&ctx, generic, &b);
        assert_eq!(
            concrete,
            tensor(&ctx, i32_(&ctx), &[Dim::Fixed(16), Dim::Fixed(4)])
        );
        assert!(!is_generic(&ctx, concrete));
    }

    #[test]
    fn dynamic_binding() {
        let ctx = Context::new();
        let o = owner();
        let n = var(o, 0);
        let g = tensor(&ctx, i32_(&ctx), &[Dim::Param(n)]);
        let b = Bindings::new().with(n, Binding::Dynamic);
        assert_eq!(
            subst(&ctx, g, &b),
            tensor(&ctx, i32_(&ctx), &[Dim::Dynamic])
        );
    }

    #[test]
    fn partial_specialization_keeps_unbound_parameters() {
        let ctx = Context::new();
        let o = owner();
        let (t, u) = (var(o, 0), var(o, 1));
        let (gt, gu) = (
            ctx.intern_type(Type::Generic(t)),
            ctx.intern_type(Type::Generic(u)),
        );
        let tup = tuple_of(&ctx, &[gt, gu]);
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        let out = subst(&ctx, tup, &b);
        let expect = tuple_of(&ctx, &[i32_(&ctx), gu]);
        assert_eq!(out, expect);
        assert!(is_generic(&ctx, out));
    }

    #[test]
    fn function_types_and_vectors() {
        let ctx = Context::new();
        let o = owner();
        let (t, n) = (var(o, 0), var(o, 1));
        let gt = ctx.intern_type(Type::Generic(t));
        let vec = ctx.intern_type(Type::Vector {
            elem: gt,
            dims: smallvec![VecDim::Param(n), VecDim::Scalable(4)],
        });
        let f = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![vec],
            outputs: smallvec![gt],
        }));
        let b = Bindings::new()
            .with(
                t,
                Binding::Type(ctx.intern_type(Type::Float(FloatKind::F32))),
            )
            .with(n, Binding::Extent(8));
        let out = subst(&ctx, f, &b);
        assert!(!is_generic(&ctx, out));
        let f32_ = ctx.intern_type(Type::Float(FloatKind::F32));
        let want_vec = ctx.intern_type(Type::Vector {
            elem: f32_,
            dims: smallvec![VecDim::Fixed(8), VecDim::Scalable(4)],
        });
        let want = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![want_vec],
            outputs: smallvec![f32_],
        }));
        assert_eq!(out, want);
    }

    #[test]
    fn unchanged_types_keep_their_id() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let plain = tensor(&ctx, i32_(&ctx), &[Dim::Fixed(3)]);
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        assert_eq!(subst(&ctx, plain, &b), plain);
        assert_eq!(subst(&ctx, plain, &Bindings::new()), plain);
    }

    #[test]
    fn const_qualifier_survives() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t)).with_const();
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        let out = subst(&ctx, gt, &b);
        assert!(out.is_const());
        assert_eq!(out.base(), i32_(&ctx));
    }

    #[test]
    fn a_callee_parameter_matched_against_the_callers_own_binds_to_it() {
        // `f<T>` calls `g<T>` with its own `T`: both are position 0, the same type, and the callee's still gets bound (to the caller's)
        let ctx = Context::new();
        let t = ctx.intern_type(Type::Generic(var(owner(), 0)));
        let mut binds = Bindings::new();
        assert!(unify(&ctx, t, t, &mut binds));
        assert_eq!(binds.get(var(owner(), 0)), Some(Binding::Type(t)));
        assert_eq!(subst(&ctx, t, &binds), t);
        // and a concrete type still binds as before
        let mut binds = Bindings::new();
        assert!(unify(&ctx, t, i32_(&ctx), &mut binds));
        assert_eq!(subst(&ctx, t, &binds), i32_(&ctx));
    }

    #[test]
    fn apply_arguments_are_substituted() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let app = ctx.intern_type(Type::Apply {
            def: o,
            args: smallvec![GenericArg::Type(gt), GenericArg::Param(var(o, 1))],
        });
        assert!(is_generic(&ctx, app));
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        let out = subst(&ctx, app, &b);
        let want = ctx.intern_type(Type::Apply {
            def: o,
            args: smallvec![GenericArg::Type(i32_(&ctx)), GenericArg::Param(var(o, 1))],
        });
        assert_eq!(out, want);
    }

    #[test]
    fn unify_binds_parameters() {
        let ctx = Context::new();
        let o = owner();
        let (t, n) = (var(o, 0), var(o, 1));
        let gt = ctx.intern_type(Type::Generic(t));
        let pattern = tensor(&ctx, gt, &[Dim::Param(n), Dim::Fixed(4)]);
        let actual = tensor(&ctx, i32_(&ctx), &[Dim::Fixed(16), Dim::Fixed(4)]);
        let mut b = Bindings::new();
        assert!(unify(&ctx, pattern, actual, &mut b));
        assert_eq!(b.get(t), Some(Binding::Type(i32_(&ctx))));
        assert_eq!(b.get(n), Some(Binding::Extent(16)));
        assert_eq!(subst(&ctx, pattern, &b), actual);
    }

    #[test]
    fn unify_rejects_conflicts_and_shape_mismatches() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let f32_ = ctx.intern_type(Type::Float(FloatKind::F32));
        // T used twice must bind one type
        let pair = tuple_of(&ctx, &[gt, gt]);
        let mixed = tuple_of(&ctx, &[i32_(&ctx), f32_]);
        assert!(!unify(&ctx, pair, mixed, &mut Bindings::new()));
        let same = tuple_of(&ctx, &[f32_, f32_]);
        assert!(unify(&ctx, pair, same, &mut Bindings::new()));
        // different structure
        let tensor_ = tensor(&ctx, gt, &[Dim::Fixed(2)]);
        assert!(!unify(&ctx, tensor_, i32_(&ctx), &mut Bindings::new()));
        let wrong_rank = tensor(&ctx, i32_(&ctx), &[Dim::Fixed(2), Dim::Fixed(2)]);
        assert!(!unify(&ctx, tensor_, wrong_rank, &mut Bindings::new()));
    }

    #[test]
    fn unify_function_types() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let pat = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![gt, gt],
            outputs: smallvec![gt],
        }));
        let act = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![i32_(&ctx), i32_(&ctx)],
            outputs: smallvec![i32_(&ctx)],
        }));
        let mut b = Bindings::new();
        assert!(unify(&ctx, pat, act, &mut b));
        assert_eq!(b.get(t), Some(Binding::Type(i32_(&ctx))));
    }

    #[test]
    fn bindings_replace_and_hash_equal() {
        let o = owner();
        let v = var(o, 0);
        let mut a = Bindings::new();
        a.insert(v, Binding::Extent(1));
        a.insert(v, Binding::Extent(2));
        assert_eq!(a.len(), 1);
        assert_eq!(a.get(v), Some(Binding::Extent(2)));
        let b = Bindings::new().with(v, Binding::Extent(2));
        assert_eq!(a, b);
    }
}
