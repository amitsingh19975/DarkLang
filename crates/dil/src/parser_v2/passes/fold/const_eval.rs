//! Arithmetic for the shared constant representation.
//!
//! Dialect hooks decide which operation is being folded and which algebraic
//! identities are legal. This module supplies the common arithmetic semantics:
//! fixed-width integer wrapping, undefined-operation checks, IEEE special-value
//! handling, and policy-controlled floating-point rounding.

use dark_lang_common::value_store::Real;
use rug::{float::Round, ops::Pow, Integer, Rational};
use smallvec::SmallVec;

use crate::parser::{ir::types::FloatKind, passes::fold::float_policy::RoundMode};

use super::{
    const_value::{
        as_signed, normalize, ConstId, ConstInt, ConstStore, ConstValue, IntWidth, VecCount,
    },
    float_policy::FloatPolicy,
};

// ===========================================================================
// Integer
// ===========================================================================

/// A binary operation on signless integer bit patterns.
///
/// Signedness belongs to operations such as [`IntBinOp::DivS`], rather than to
/// [`ConstInt`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IntBinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    /// Signed / unsigned division (truncating toward zero).
    DivS,
    DivU,
    /// Signed / unsigned remainder.
    RemS,
    RemU,
    /// Shift left.
    Shl,
    /// Arithmetic (signed) / logical (unsigned) shift right.
    ShrS,
    ShrU,
}

/// Evaluates a binary integer operation at `width`.
///
/// The result is normalized to the range `[0, 2^N)`. `None` indicates an
/// operation the folder must leave for runtime evaluation, currently division
/// or remainder by zero and shifts greater than or equal to the bit width.
/// Compact operands up to 128 bits use native arithmetic; wider values use
/// arbitrary-precision arithmetic.
pub fn eval_int_binary(
    op: IntBinOp,
    width: IntWidth,
    lhs: &ConstInt,
    rhs: &ConstInt,
) -> Option<ConstInt> {
    match (lhs, rhs) {
        (ConstInt::Small(a), ConstInt::Small(b)) if width.fold_bits() <= 128 => {
            eval_fast(op, width.fold_bits(), *a, *b).map(ConstInt::Small)
        }
        _ => eval_slow(op, width, lhs, rhs),
    }
}

/// Low `n` bits set (`n <= 128`).
fn mask_u128(n: u32) -> u128 {
    if n >= 128 {
        u128::MAX
    } else {
        (1u128 << n) - 1
    }
}

/// Sign-extend the `n`-bit residue `v` to a full `i128` (bit `n-1` is the sign).
fn sext_i128(v: u128, n: u32) -> i128 {
    if n >= 128 || (v >> (n - 1)) & 1 == 0 {
        v as i128
    } else {
        (v | !mask_u128(n)) as i128 // set the bits above N -> negative i128
    }
}

/// Native `u128`/`i128` fast path (`n <= 128`). Returns the raw N-bit residue.
fn eval_fast(op: IntBinOp, n: u32, a: u128, b: u128) -> Option<u128> {
    let m = mask_u128(n);
    let out = match op {
        IntBinOp::Add => a.wrapping_add(b) & m,
        IntBinOp::Sub => a.wrapping_sub(b) & m,
        IntBinOp::Mul => a.wrapping_mul(b) & m,
        IntBinOp::And => a & b,
        IntBinOp::Or => a | b,
        IntBinOp::Xor => a ^ b,
        IntBinOp::DivU => {
            if b == 0 {
                return None;
            }
            a / b
        }
        IntBinOp::RemU => {
            if b == 0 {
                return None;
            }
            a % b
        }
        IntBinOp::DivS => {
            if b == 0 {
                return None;
            }
            // wrapping_div covers the sdiv(MIN, -1) overflow: it yields MIN,
            // whose masked residue equals rug's exact 2^(N-1).
            (sext_i128(a, n).wrapping_div(sext_i128(b, n)) as u128) & m
        }
        IntBinOp::RemS => {
            if b == 0 {
                return None;
            }
            (sext_i128(a, n).wrapping_rem(sext_i128(b, n)) as u128) & m
        }
        // Shift amount >= width is poison (LLVM) → decline the fold.
        IntBinOp::Shl => {
            if b >= n as u128 {
                return None;
            }
            (a << b) & m
        }
        IntBinOp::ShrU => {
            if b >= n as u128 {
                return None;
            }
            a >> b
        }
        IntBinOp::ShrS => {
            if b >= n as u128 {
                return None;
            }
            (sext_i128(a, n) >> b) as u128 & m
        }
    };
    Some(out)
}

/// Arbitrary-precision `rug` slow path (a `Big` operand or `N > 128`).
fn eval_slow(op: IntBinOp, width: IntWidth, lhs: &ConstInt, rhs: &ConstInt) -> Option<ConstInt> {
    let n = width.fold_bits();
    // Sign-agnostic ops widen unsigned; DivS/RemS/ShrS use the signed view.
    let out = match op {
        IntBinOp::Add => lhs.to_integer() + rhs.to_integer(),
        IntBinOp::Sub => lhs.to_integer() - rhs.to_integer(),
        IntBinOp::Mul => lhs.to_integer() * rhs.to_integer(),
        IntBinOp::And => lhs.to_integer() & rhs.to_integer(),
        IntBinOp::Or => lhs.to_integer() | rhs.to_integer(),
        IntBinOp::Xor => lhs.to_integer() ^ rhs.to_integer(),
        IntBinOp::DivU => {
            let d = rhs.to_integer();
            if d == 0 {
                return None;
            }
            lhs.to_integer() / d
        }
        IntBinOp::RemU => {
            let d = rhs.to_integer();
            if d == 0 {
                return None;
            }
            lhs.to_integer() % d
        }
        IntBinOp::DivS => {
            let d = as_signed(rhs, width);
            if d == 0 {
                return None;
            }
            // rug `/` truncates toward zero (matches i128 sdiv).
            as_signed(lhs, width) / d
        }
        IntBinOp::RemS => {
            let d = as_signed(rhs, width);
            if d == 0 {
                return None;
            }
            as_signed(lhs, width) % d
        }
        IntBinOp::Shl | IntBinOp::ShrU | IntBinOp::ShrS => {
            let sh = match rhs.to_integer().to_u32() {
                Some(sh) if sh < n => sh,
                _ => return None,
            };
            match op {
                IntBinOp::Shl => lhs.to_integer() << sh,
                IntBinOp::ShrU => lhs.to_integer() >> sh, // unsigned -> logical
                _ => as_signed(lhs, width) >> sh,         // signed -> arithmetic
            }
        }
    };
    Some(normalize(out, width))
}

// ===========================================================================
// Vector
// ===========================================================================

/// Elementwise integer op on vector constants. Interns each lane result through
/// `consts`. Shapes:
/// - `splat op splat` → `splat` (shape-independent — works for scalable vectors)
/// - dense `vector op vector` → `vector`
/// - `splat op vector` / `vector op splat` → `vector` (splat expanded over the
///   fixed lane count; operand order is preserved for non-commutative ops)
///
/// Returns `None` on a shape mismatch or a non-integer lane. `elem` is the lane
/// width.
pub fn eval_vector_binary(
    op: IntBinOp,
    elem: IntWidth,
    lhs: &ConstValue,
    rhs: &ConstValue,
    consts: &ConstStore,
) -> Option<ConstValue> {
    match (lhs, rhs) {
        (
            ConstValue::Splat { lane: a, count: ca },
            ConstValue::Splat { lane: b, count: cb },
        ) => {
            if ca != cb {
                return None;
            }
            Some(ConstValue::Splat {
                lane: eval_lane(op, elem, *a, *b, consts)?,
                count: *ca,
            })
        }
        (ConstValue::Vector(a), ConstValue::Vector(b)) => {
            if a.len() != b.len() {
                return None;
            }
            let lanes: SmallVec<[ConstId; 8]> = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| eval_lane(op, elem, x, y, consts))
                .collect::<Option<_>>()?;
            Some(ConstValue::Vector(lanes))
        }
        (ConstValue::Splat { lane, count: VecCount::Fixed(n) }, ConstValue::Vector(v))
            if v.len() as u32 == *n =>
        {
            let lanes: SmallVec<[ConstId; 8]> = v
                .iter()
                .map(|&e| eval_lane(op, elem, *lane, e, consts))
                .collect::<Option<_>>()?;
            Some(ConstValue::Vector(lanes))
        }
        (ConstValue::Vector(v), ConstValue::Splat { lane, count: VecCount::Fixed(n) })
            if v.len() as u32 == *n =>
        {
            let lanes: SmallVec<[ConstId; 8]> = v
                .iter()
                .map(|&e| eval_lane(op, elem, e, *lane, consts))
                .collect::<Option<_>>()?;
            Some(ConstValue::Vector(lanes))
        }
        _ => None,
    }
}

/// Evaluate one integer lane `a op b` and intern the result.
fn eval_lane(
    op: IntBinOp,
    elem: IntWidth,
    a: ConstId,
    b: ConstId,
    consts: &ConstStore,
) -> Option<ConstId> {
    let bits = eval_int_binary(op, elem, &lane_int(a, consts)?, &lane_int(b, consts)?)?;
    Some(consts.intern(ConstValue::Int { width: elem, bits }))
}

/// The integer bits of a scalar-integer lane constant.
fn lane_int(id: ConstId, consts: &ConstStore) -> Option<ConstInt> {
    match consts.get(id) {
        ConstValue::Int { bits, .. } => Some(bits),
        _ => None,
    }
}

// Floating-point values are decoded from their storage bits, special values
// are handled explicitly, and general arithmetic is performed with MPFR. A
// native f32/f64 path is used for safe nearest-even finite operations.

/// A supported binary floating-point operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FloatBinOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
}

/// How a format's stored bits map onto a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatLayout {
    /// IEEE interchange: `sign | exponent | fraction`, leading significand bit
    /// implicit.
    IeeeHidden,
    /// x87 80-bit extended: the significand's leading integer bit is *stored*,
    /// so the significand field is complete on its own.
    X87Explicit,
    /// PowerPC double-double: two `f64`s whose exact sum is the value. Not a
    /// field layout — decoded and encoded as a pair.
    DoubleDouble,
}

/// Storage layout for a `FloatKind`.
#[derive(Clone, Copy, Debug)]
pub struct FloatFormat {
    /// Total number of storage bits, including the sign bit.
    pub total: u32,
    /// Number of exponent-field bits.
    pub exp_bits: u32,
    /// Number of explicitly stored significand bits.
    pub mant_bits: u32,
    /// Bias applied to a normal value's stored exponent.
    pub bias: i32,
    /// Significand precision including the implicit leading bit.
    pub prec: u32,
    /// Largest unbiased exponent representable as a finite normal value.
    pub emax: i32,
    /// How the stored bits map onto a value.
    pub layout: FloatLayout,
}

/// Working precision for double-double arithmetic: two `f64` significands plus
/// guard bits, so the exact sum is held before the pair is re-rounded.
const DOUBLE_DOUBLE_PREC: u32 = 2 * 53 + 16;

impl FloatFormat {
    /// Returns the storage layout for `kind`.
    pub fn of(kind: FloatKind) -> Option<Self> {
        let ieee = |exp_bits: u32, mant_bits: u32| {
            let bias = (1i32 << (exp_bits - 1)) - 1;
            FloatFormat {
                total: 1 + exp_bits + mant_bits,
                exp_bits,
                mant_bits,
                bias,
                prec: mant_bits + 1,
                emax: bias,
                layout: FloatLayout::IeeeHidden,
            }
        };
        Some(match kind {
            FloatKind::F16 => ieee(5, 10),
            FloatKind::BF16 => ieee(8, 7),
            FloatKind::F32 => ieee(8, 23),
            FloatKind::F64 => ieee(11, 52),
            FloatKind::F128 => ieee(15, 112),
            // x87 extended: 1 + 15 + 64, the significand's integer bit stored.
            FloatKind::F80 => FloatFormat {
                total: 80,
                exp_bits: 15,
                mant_bits: 64,
                bias: 16383,
                prec: 64,
                emax: 16383,
                layout: FloatLayout::X87Explicit,
            },
            // Double-double: the fields describe the *head* `f64`.
            FloatKind::PpcF128 => FloatFormat {
                total: 128,
                exp_bits: 11,
                mant_bits: 52,
                bias: 1023,
                prec: DOUBLE_DOUBLE_PREC,
                emax: 1023,
                layout: FloatLayout::DoubleDouble,
            },
        })
    }

    /// Fraction bits stored *below* the leading significand bit. IEEE stores the
    /// whole fraction; x87 stores the leading bit inside `mant_bits`.
    pub fn frac_bits(self) -> u32 {
        match self.layout {
            FloatLayout::IeeeHidden => self.mant_bits,
            FloatLayout::X87Explicit => self.mant_bits - 1,
            FloatLayout::DoubleDouble => self.mant_bits,
        }
    }

    /// The `f64` head format of a double-double.
    fn head(self) -> FloatFormat {
        FloatFormat::of(FloatKind::F64).expect("f64 is always available")
    }

    /// The exponent field of a NaN or infinity (all ones).
    fn special_exp(self) -> u128 {
        mask_u128(self.exp_bits)
    }

    /// The quiet-NaN flag: the most significant *fraction* bit. On x87 this sits
    /// below the stored integer bit, not at the top of the significand field.
    fn quiet_bit(self) -> u128 {
        1u128 << (self.frac_bits() - 1)
    }

    /// The significand field for a special value carrying `frac`. x87 also sets
    /// the stored integer bit, which infinities and NaNs must have.
    fn special_significand(self, frac: u128) -> u128 {
        let frac = frac & mask_u128(self.frac_bits());
        match self.layout {
            FloatLayout::X87Explicit => (1u128 << self.frac_bits()) | frac,
            _ => frac,
        }
    }
}

/// A decoded IEEE value. Special values are kept separate so the arithmetic
/// never routes NaN payloads / infinities through MPFR (which would drop them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpClass {
    /// `sign` only.
    Zero { neg: bool },
    /// `sign` only.
    Inf { neg: bool },
    /// Quiet/signaling NaN with its raw payload preserved.
    Nan { neg: bool, payload: u128 },
    /// A finite non-zero value handed to MPFR (normal or subnormal).
    Finite { neg: bool, exp: i32, mant: u128 },
}

impl FpClass {
    /// Returns whether this is a quiet NaN for the given payload width.
    pub fn is_qnan(&self, mant_bits: u32) -> bool {
        match *self {
            FpClass::Nan { payload, .. } => {
                if mant_bits == 0 {
                    false
                } else {
                    let msb_mask = 1u128 << (mant_bits - 1);
                    (payload & msb_mask) != 0
                }
            }
            _ => false,
        }
    }

    /// Returns whether this is a signaling NaN for the given payload width.
    pub fn is_snan(&self, mant_bits: u32) -> bool {
        match *self {
            FpClass::Nan { payload, .. } => {
                if mant_bits == 0 {
                    false
                } else {
                    let msb_mask = 1u128 << (mant_bits - 1);
                    (payload & msb_mask) == 0 && payload != 0
                }
            }
            _ => false,
        }
    }

    /// Returns whether this value is a NaN.
    pub fn is_nan(&self) -> bool {
        matches!(self, FpClass::Nan { .. })
    }

    /// Returns whether this value is positive or negative infinity.
    pub fn is_infinite(&self) -> bool {
        matches!(self, FpClass::Inf { .. })
    }

    /// Returns whether this is a finite, non-zero value.
    pub fn is_finite(&self) -> bool {
        matches!(self, FpClass::Finite { .. })
    }

    /// Returns whether this is positive or negative zero.
    pub fn is_zero(&self) -> bool {
        matches!(self, FpClass::Zero { .. })
    }

    /// Returns the stored sign bit.
    pub fn is_negative(&self) -> bool {
        match *self {
            FpClass::Zero { neg } => neg,
            FpClass::Inf { neg } => neg,
            FpClass::Nan { neg, .. } => neg,
            FpClass::Finite { neg, .. } => neg,
        }
    }
}

/// Decodes and classifies an IEEE interchange-format bit pattern.
///
/// Finite values retain the stored exponent and significand fields; conversion
/// to an arithmetic value happens later, after special cases have been handled.
pub fn decode(fmt: FloatFormat, bits: &ConstInt) -> FpClass {
    let ConstInt::Small(bits) = bits.clone() else {
        unreachable!("supported floating-point formats use at most 128 bits");
    };
    let bits = bits & mask_u128(fmt.total);

    match fmt.layout {
        // Classify from the head; a non-zero tail keeps the value finite even
        // when the head is zero.
        FloatLayout::DoubleDouble => {
            let head = decode(fmt.head(), &ConstInt::Small(bits >> 64));
            let tail = bits & mask_u128(64);
            match head {
                FpClass::Zero { neg } if tail != 0 => FpClass::Finite {
                    neg,
                    exp: 0,
                    mant: 0,
                },
                other => other,
            }
        }
        // The integer bit is stored, so `exp == all-ones` splits on it, and
        // pseudo-infinities / unnormals (integer bit clear) are treated as NaN.
        FloatLayout::X87Explicit => {
            let sign = (bits >> (fmt.total - 1)) & 1 == 1;
            let exp = ((bits >> fmt.mant_bits) & mask_u128(fmt.exp_bits)) as i32;
            let sig = bits & mask_u128(fmt.mant_bits);
            let integer_bit = (sig >> fmt.frac_bits()) & 1 == 1;
            let frac = sig & mask_u128(fmt.frac_bits());

            if exp == mask_u128(fmt.exp_bits) as i32 {
                // Pseudo-infinity / pseudo-NaN (integer bit clear) are invalid,
                // so only a set integer bit with no fraction is an infinity.
                if integer_bit && frac == 0 {
                    FpClass::Inf { neg: sign }
                } else {
                    FpClass::Nan {
                        neg: sign,
                        payload: frac,
                    }
                }
            } else if exp == 0 {
                // Zero needs a zero significand; otherwise this is a subnormal
                // (a set integer bit here is a pseudo-denormal, still finite).
                if sig == 0 {
                    FpClass::Zero { neg: sign }
                } else {
                    FpClass::Finite {
                        neg: sign,
                        exp,
                        mant: sig,
                    }
                }
            } else if integer_bit {
                FpClass::Finite {
                    neg: sign,
                    exp,
                    mant: sig,
                }
            } else {
                // Unnormal: a live exponent with the integer bit clear. Modern
                // x87 rejects these, so treat them as not-a-number.
                FpClass::Nan {
                    neg: sign,
                    payload: frac,
                }
            }
        }
        FloatLayout::IeeeHidden => {
            let exp_mask = mask_u128(fmt.exp_bits);
            let sign = (bits >> (fmt.total - 1)) & 1 == 1;
            let exp = ((bits >> fmt.mant_bits) & exp_mask) as i32;
            let mant = bits & mask_u128(fmt.mant_bits);

            if exp == exp_mask as i32 {
                if mant == 0 {
                    FpClass::Inf { neg: sign }
                } else {
                    FpClass::Nan {
                        neg: sign,
                        payload: mant,
                    }
                }
            } else if exp == 0 && mant == 0 {
                FpClass::Zero { neg: sign }
            } else {
                FpClass::Finite {
                    neg: sign,
                    exp,
                    mant,
                }
            }
        }
    }
}

fn pack_bits(fmt: FloatFormat, sign: bool, exp_bits: u128, mant_bits: u128) -> ConstInt {
    let mut bits = 0u128;

    // Position the sign bit
    if sign {
        bits |= 1u128 << (fmt.total - 1);
    }

    // Position the exponent bits
    bits |= (exp_bits & ((1u128 << fmt.exp_bits) - 1)) << fmt.mant_bits;

    // Position the mantissa bits
    bits |= mant_bits & ((1u128 << fmt.mant_bits) - 1);

    ConstInt::Small(bits)
}

/// The exact value of `bits` as an MPFR float with `prec` bits.
///
/// Only meaningful for finite values — callers handle NaN/infinity/zero first.
fn to_rug(fmt: FloatFormat, bits: &ConstInt, prec: u32) -> rug::Float {
    let ConstInt::Small(raw) = bits.clone() else {
        return rug::Float::with_val(prec, 0);
    };
    let raw = raw & mask_u128(fmt.total);

    // A double-double's value is the exact sum of its two halves.
    if fmt.layout == FloatLayout::DoubleDouble {
        let head = to_rug(fmt.head(), &ConstInt::Small(raw >> 64), prec);
        let tail = to_rug(fmt.head(), &ConstInt::Small(raw & mask_u128(64)), prec);
        return rug::Float::with_val(prec, head + tail);
    }

    let FpClass::Finite { neg, exp, mant } = decode(fmt, bits) else {
        return rug::Float::with_val(prec, 0);
    };

    let frac = fmt.frac_bits();
    // A subnormal has no leading bit; a normal IEEE value gains the implicit
    // one, while x87 already stores it inside the significand.
    let (sig, unbiased) = if exp == 0 {
        (mant, 1 - fmt.bias - frac as i32)
    } else if fmt.layout == FloatLayout::IeeeHidden {
        (mant + (1u128 << frac), exp - fmt.bias - frac as i32)
    } else {
        (mant, exp - fmt.bias - frac as i32)
    };

    let mut f = rug::Float::with_val(prec, sig);
    f <<= unbiased;
    if neg {
        f = -f;
    }
    f
}

/// Packs a double-double from its head and tail `f64` bit patterns.
fn pack_pair(hi: ConstInt, lo: ConstInt) -> ConstInt {
    let (ConstInt::Small(hi), ConstInt::Small(lo)) = (hi, lo) else {
        return ConstInt::Small(0);
    };
    ConstInt::Small(((hi & mask_u128(64)) << 64) | (lo & mask_u128(64)))
}

/// Encodes a value as a double-double: the head is the value rounded to `f64`,
/// the tail is the remaining error rounded to `f64`.
fn encode_double_double(
    fmt: FloatFormat,
    value: &rug::Float,
    round: rug::float::Round,
) -> ConstInt {
    let head = fmt.head();
    // Specials live entirely in the head; the tail is zero.
    if value.is_nan() || value.is_infinite() {
        return pack_pair(encode(head, value, round), ConstInt::Small(0));
    }
    let (hi, _) = rug::Float::with_val_round(head.prec, value, round);
    let remainder = rug::Float::with_val(DOUBLE_DOUBLE_PREC, value - &hi);
    let (lo, _) = rug::Float::with_val_round(head.prec, &remainder, round);
    pack_pair(encode(head, &hi, round), encode(head, &lo, round))
}

/// Encodes an MPFR value in the supplied interchange format.
///
/// The value is rounded to the format precision using `round`. Values outside
/// the normal exponent range are encoded as an infinity, subnormal, or signed
/// zero as appropriate.
pub fn encode(fmt: FloatFormat, value: &rug::Float, round: rug::float::Round) -> ConstInt {
    if fmt.layout == FloatLayout::DoubleDouble {
        return encode_double_double(fmt, value, round);
    }
    let (mut val, _dir) = rug::Float::with_val_round(fmt.prec, value, round);
    let sign = val.is_sign_negative();

    // MPFR does not carry an IEEE payload, so generated NaNs are canonicalized.
    if val.is_nan() {
        return pack_bits(
            fmt,
            sign,
            fmt.special_exp(),
            fmt.special_significand(fmt.quiet_bit()),
        );
    }

    if val.is_infinite() {
        return pack_bits(fmt, sign, fmt.special_exp(), fmt.special_significand(0));
    }

    if val.is_zero() {
        return pack_bits(fmt, sign, 0, 0);
    }

    let min_normal_exp = 1 - fmt.bias;
    let mut exp = val.get_exp().unwrap() as i32 - 1;

    if exp > fmt.emax {
        // Clamp to Infinity according to IEEE rules
        return pack_bits(fmt, sign, (1u128 << fmt.exp_bits) - 1, 0);
    }

    let mant_bits;

    // Handle Subnormals and Underflow
    if exp < min_normal_exp {
        // Check if it underflows past the subnormal range entirely
        let min_subnormal_exp = min_normal_exp - fmt.frac_bits() as i32;

        if exp < min_subnormal_exp {
            // Flush to Zero
            return pack_bits(fmt, sign, 0, 0);
        }

        // It's a subnormal number!
        // Shift the value to align with the subnormal exponent scale
        let shift = min_normal_exp - exp;
        val <<= shift;

        let (digits, _) = val.to_integer_exp().expect("value is finite");
        mant_bits = digits.to_u128().unwrap_or(0) & ((1u128 << fmt.mant_bits) - 1);
        exp = 0;
    } else {
        // Handle Normal Numbers
        let (digits, _) = val.to_integer_exp().expect("value is finite");
        let raw_bits = digits.to_u128().unwrap_or(0);

        // IEEE normal numbers drop the hidden bit (the MSB)
        mant_bits = raw_bits & ((1u128 << fmt.mant_bits) - 1);
        exp += fmt.bias;
    }

    pack_bits(fmt, sign, exp as u128, mant_bits)
}

/// Decodes a source real literal into the storage bits of `kind`.
///
/// A [`Real`] denotes `mantissa * base^exponent` exactly, with `base` 10 for a
/// decimal literal and 2 for a binary/hexadecimal one. The literal is built as
/// an exact rational and rounded **once**, directly at the target precision, so
/// no intermediate value introduces a double-rounding error. `neg` is the
/// literal's written sign and combines with the mantissa's own sign, which
/// keeps `-0.0` distinct from `0.0`.
pub fn real_to_bits(kind: FloatKind, real: &Real, neg: bool, round: Round) -> Option<ConstInt> {
    let fmt = FloatFormat::of(kind)?;

    let base = if real.is_decimal { 10u32 } else { 2u32 };
    let exp = real.exponent.to_i32()?;

    // mantissa * base^exp as an exact rational: a positive exponent scales the
    // numerator, a negative one the denominator.
    let scale = Integer::from(base).pow(exp.unsigned_abs());
    let mut value = if exp >= 0 {
        Rational::from((real.mantissa.clone() * scale, Integer::from(1)))
    } else {
        Rational::from((real.mantissa.clone(), scale))
    };
    if neg {
        value = -value;
    }

    // MPFR rounds a rational correctly, so rounding straight to the format
    // precision is the only rounding that happens.
    let (mut rounded, _) = rug::Float::with_val_round(fmt.prec, &value, round);
    // A rational has no signed zero; recover the literal's written sign.
    if rounded.is_zero() && (neg ^ real.mantissa.is_negative()) {
        rounded = -rounded;
    }
    Some(encode(fmt, &rounded, round))
}

/// Evaluates finite `f32` and `f64` operands using native nearest-even arithmetic.
fn eval_float_binary_native(
    op: FloatBinOp,
    kind: FloatKind,
    lhs: &ConstInt,
    rhs: &ConstInt,
) -> Option<ConstInt> {
    let lhs = lhs.to_u128()?;
    let rhs = rhs.to_u128()?;
    let bits = match kind {
        FloatKind::F32 => {
            let a = f32::from_bits(lhs as u32);
            let b = f32::from_bits(rhs as u32);
            match op {
                FloatBinOp::Add => a + b,
                FloatBinOp::Sub => a - b,
                FloatBinOp::Mul => a * b,
                FloatBinOp::Div => a / b,
            }
            .to_bits() as u128
        }
        FloatKind::F64 => {
            let a = f64::from_bits(lhs as u64);
            let b = f64::from_bits(rhs as u64);
            match op {
                FloatBinOp::Add => a + b,
                FloatBinOp::Sub => a - b,
                FloatBinOp::Mul => a * b,
                FloatBinOp::Div => a / b,
            }
            .to_bits() as u128
        }
        _ => return None,
    };
    Some(ConstInt::Small(bits))
}

/// Evaluates `lhs op rhs` using the semantics of `kind` and `policy`.
///
/// The returned integer contains the raw storage bits of the floating-point
/// result. The function returns `None` when folding would suppress observable
/// strict exceptions, when the requested rounding mode is not implemented, or
/// when the floating-point format needs a dedicated representation.
///
/// NaNs are quieted while preserving the first NaN operand's sign and payload.
/// Invalid operations produce a canonical quiet NaN. Other special values are
/// handled according to IEEE 754 before finite operands enter MPFR.
pub fn eval_float_binary(
    op: FloatBinOp,
    kind: FloatKind,
    policy: FloatPolicy,
    lhs: &ConstInt,
    rhs: &ConstInt,
) -> Option<ConstInt> {
    if !policy.except.allows_fold() {
        return None; // strict FP: leave exceptions to the runtime
    }

    if matches!(policy.round, RoundMode::NearestAway) {
        return None;
    }

    let fmt = FloatFormat::of(kind)?; // F80/PpcF128 deferred

    let a = decode(fmt, lhs);
    let b = decode(fmt, rhs);

    // Native arithmetic is a useful fast path for the host's IEEE f32/f64
    // formats under round-to-nearest-even. Keep special operands on the shared
    // path below so NaN payload propagation and signed-zero rules remain fully
    // deterministic rather than depending on the host instruction selected.
    if matches!(policy.round, RoundMode::Nearest)
        && matches!(a, FpClass::Finite { .. })
        && matches!(b, FpClass::Finite { .. })
    {
        if let Some(result) = eval_float_binary_native(op, kind, lhs, rhs) {
            return Some(result);
        }
    }

    if a.is_nan() || b.is_nan() {
        let qnan_bit = fmt.quiet_bit();
        let sign = if a.is_nan() {
            a.is_negative()
        } else {
            b.is_negative()
        };

        let payload = match (a, b) {
            (FpClass::Nan { payload, .. }, _) => payload | qnan_bit,
            (_, FpClass::Nan { payload, .. }) => payload | qnan_bit,
            _ => qnan_bit,
        };

        return Some(pack_bits(
            fmt,
            sign,
            fmt.special_exp(),
            fmt.special_significand(payload),
        ));
    }

    let make_qnan = || {
        pack_bits(
            fmt,
            false,
            fmt.special_exp(),
            fmt.special_significand(fmt.quiet_bit()),
        )
    };

    let make_inf =
        |neg: bool| pack_bits(fmt, neg, fmt.special_exp(), fmt.special_significand(0));
    let make_zero = |neg: bool| pack_bits(fmt, neg, 0, 0);

    let short_circuit = match op {
        FloatBinOp::Add => match (a, b) {
            (FpClass::Inf { neg: n1 }, FpClass::Inf { neg: n2 }) => {
                if n1 == n2 {
                    Some(make_inf(n1))
                } else {
                    Some(make_qnan())
                }
            }
            (FpClass::Inf { neg }, _) | (_, FpClass::Inf { neg }) => Some(make_inf(neg)),
            (FpClass::Zero { neg: n1 }, FpClass::Zero { neg: n2 }) => {
                Some(make_zero(if n1 == n2 {
                    n1
                } else {
                    matches!(policy.round, RoundMode::Down)
                }))
            }
            _ => None,
        },
        FloatBinOp::Sub => match (a, b) {
            (FpClass::Inf { neg: n1 }, FpClass::Inf { neg: n2 }) => {
                if n1 != n2 {
                    Some(make_inf(n1))
                } else {
                    Some(make_qnan())
                }
            }
            (FpClass::Inf { neg }, _) => Some(make_inf(neg)),
            (_, FpClass::Inf { neg }) => Some(make_inf(!neg)),
            (FpClass::Zero { neg: n1 }, FpClass::Zero { neg: n2 }) => {
                let rhs_negated = !n2;
                Some(make_zero(if n1 == rhs_negated {
                    n1
                } else {
                    matches!(policy.round, RoundMode::Down)
                }))
            }
            _ => None,
        },
        FloatBinOp::Mul => {
            let res_neg = a.is_negative() ^ b.is_negative();
            match (a, b) {
                (FpClass::Inf { .. }, FpClass::Zero { .. })
                | (FpClass::Zero { .. }, FpClass::Inf { .. }) => Some(make_qnan()),
                (FpClass::Inf { .. }, _) | (_, FpClass::Inf { .. }) => Some(make_inf(res_neg)),
                (FpClass::Zero { .. }, _) | (_, FpClass::Zero { .. }) => Some(make_zero(res_neg)),
                _ => None,
            }
        }
        FloatBinOp::Div => {
            let res_neg = a.is_negative() ^ b.is_negative();
            match (a, b) {
                (FpClass::Inf { .. }, FpClass::Inf { .. })
                | (FpClass::Zero { .. }, FpClass::Zero { .. }) => Some(make_qnan()),
                (FpClass::Inf { .. }, _) => Some(make_inf(res_neg)),
                (_, FpClass::Inf { .. }) => Some(make_zero(res_neg)),
                (_, FpClass::Zero { .. }) => Some(make_inf(res_neg)),
                _ => None,
            }
        }
    };

    if let Some(res) = short_circuit {
        return Some(res);
    }

    let mpfr_round = policy.round.mpfr_round();

    // IEEE and x87 round exactly once, at the destination precision, so no
    // double rounding occurs. A double-double sets `prec` wide enough to hold
    // the exact sum; `encode` then re-rounds it into the head/tail pair.
    let rf_a = to_rug(fmt, lhs, fmt.prec);
    let rf_b = to_rug(fmt, rhs, fmt.prec);

    // Keep the arithmetic as an incomplete expression until MPFR applies the
    // destination format's precision and requested rounding mode. Computing a
    // `Float` first would round using the left operand's default mode.
    let (result, _) = match op {
        FloatBinOp::Add => rug::Float::with_val_round(fmt.prec, &rf_a + &rf_b, mpfr_round),
        FloatBinOp::Sub => rug::Float::with_val_round(fmt.prec, &rf_a - &rf_b, mpfr_round),
        FloatBinOp::Mul => rug::Float::with_val_round(fmt.prec, &rf_a * &rf_b, mpfr_round),
        FloatBinOp::Div => rug::Float::with_val_round(fmt.prec, &rf_a / &rf_b, mpfr_round),
    };

    Some(encode(fmt, &result, mpfr_round))
}

#[cfg(test)]
mod tests {
    use rug::Integer;

    use crate::parser::ir::types::FloatKind;

    use super::super::const_value::{ConstInt, IntWidth};
    use super::super::float_policy::{ExceptionBehavior, FloatPolicy, RoundMode};
    use super::{
        decode, eval_fast, eval_float_binary, eval_int_binary, eval_slow, mask_u128, FloatBinOp,
        FloatFormat, FpClass, IntBinOp,
    };

    const OPS: &[IntBinOp] = &[
        IntBinOp::Add,
        IntBinOp::Sub,
        IntBinOp::Mul,
        IntBinOp::And,
        IntBinOp::Or,
        IntBinOp::Xor,
        IntBinOp::DivS,
        IntBinOp::DivU,
        IntBinOp::RemS,
        IntBinOp::RemU,
        IntBinOp::Shl,
        IntBinOp::ShrS,
        IntBinOp::ShrU,
    ];

    fn ci(v: u128) -> ConstInt {
        ConstInt::Small(v)
    }

    fn eval_f32(op: FloatBinOp, lhs: u32, rhs: u32) -> Option<u32> {
        eval_float_binary(
            op,
            FloatKind::F32,
            FloatPolicy::default(),
            &ci(lhs as u128),
            &ci(rhs as u128),
        )
        .map(|bits| bits.to_u128().unwrap() as u32)
    }

    #[test]
    fn float_binary_uses_both_operands() {
        let one = 1.0f32.to_bits();
        let two = 2.0f32.to_bits();
        let four = 4.0f32.to_bits();

        assert_eq!(eval_f32(FloatBinOp::Add, one, two), Some(3.0f32.to_bits()));
        assert_eq!(
            eval_f32(FloatBinOp::Sub, one, two),
            Some((-1.0f32).to_bits())
        );
        assert_eq!(eval_f32(FloatBinOp::Mul, two, four), Some(8.0f32.to_bits()));
        assert_eq!(eval_f32(FloatBinOp::Div, four, two), Some(2.0f32.to_bits()));

        let f64_result = eval_float_binary(
            FloatBinOp::Sub,
            FloatKind::F64,
            FloatPolicy::default(),
            &ci(9.0f64.to_bits() as u128),
            &ci(4.0f64.to_bits() as u128),
        );
        assert_eq!(f64_result, Some(ci(5.0f64.to_bits() as u128)));
    }

    #[test]
    fn nearest_native_fast_path_matches_soft_path_for_exact_results() {
        let cases = [
            (FloatBinOp::Add, 1.0f32, 2.0f32),
            (FloatBinOp::Sub, 1.0f32, 2.0f32),
            (FloatBinOp::Mul, 2.0f32, 4.0f32),
            (FloatBinOp::Div, 4.0f32, 2.0f32),
        ];
        for (op, lhs, rhs) in cases {
            let lhs = ci(lhs.to_bits() as u128);
            let rhs = ci(rhs.to_bits() as u128);
            let native = eval_float_binary(op, FloatKind::F32, FloatPolicy::default(), &lhs, &rhs);
            let soft = eval_float_binary(
                op,
                FloatKind::F32,
                FloatPolicy {
                    round: RoundMode::Zero,
                    ..FloatPolicy::default()
                },
                &lhs,
                &rhs,
            );
            assert_eq!(native, soft, "fast/soft mismatch for {op:?}");
        }
    }

    #[test]
    fn float_binary_handles_ieee_special_values() {
        let pos_zero = 0.0f32.to_bits();
        let neg_zero = (-0.0f32).to_bits();
        let pos_inf = f32::INFINITY.to_bits();
        let neg_inf = f32::NEG_INFINITY.to_bits();

        assert_eq!(
            eval_f32(FloatBinOp::Add, pos_inf, neg_inf),
            Some(0x7fc0_0000)
        );
        assert_eq!(
            eval_f32(FloatBinOp::Mul, pos_inf, pos_zero),
            Some(0x7fc0_0000)
        );
        assert_eq!(
            eval_f32(FloatBinOp::Div, pos_zero, pos_zero),
            Some(0x7fc0_0000)
        );
        assert_eq!(
            eval_f32(FloatBinOp::Mul, neg_zero, pos_inf),
            Some(0x7fc0_0000)
        );
        assert_eq!(
            eval_f32(FloatBinOp::Div, 1.0f32.to_bits(), neg_zero),
            Some(neg_inf)
        );

        // The first NaN wins, its sign/payload are preserved, and sNaN is quieted.
        assert_eq!(
            eval_f32(FloatBinOp::Add, 0xff80_0123, 0x7fc0_0456),
            Some(0xffc0_0123)
        );
    }

    #[test]
    fn float_binary_obeys_rounding_and_signed_zero_rules() {
        let one = ci(1.0f32.to_bits() as u128);
        let half_ulp = ci((2.0f32.powi(-24)).to_bits() as u128);
        let eval = |round| {
            eval_float_binary(
                FloatBinOp::Add,
                FloatKind::F32,
                FloatPolicy {
                    round,
                    ..FloatPolicy::default()
                },
                &one,
                &half_ulp,
            )
        };
        assert_eq!(eval(RoundMode::Nearest), Some(one.clone()));
        assert_eq!(eval(RoundMode::Zero), Some(one.clone()));
        assert_eq!(eval(RoundMode::Down), Some(one.clone()));
        assert_eq!(
            eval(RoundMode::Up),
            Some(ci(1.0000001f32.to_bits() as u128))
        );

        let down = FloatPolicy {
            round: RoundMode::Down,
            ..FloatPolicy::default()
        };
        assert_eq!(
            eval_float_binary(FloatBinOp::Add, FloatKind::F32, down, &ci(0), &ci(1 << 31)),
            Some(ci(1 << 31))
        );
    }

    #[test]
    fn float_binary_declines_unsupported_policies_and_formats() {
        let strict = FloatPolicy {
            except: ExceptionBehavior::Strict,
            ..FloatPolicy::default()
        };
        assert_eq!(
            eval_float_binary(FloatBinOp::Add, FloatKind::F32, strict, &ci(0), &ci(0)),
            None
        );
        let nearest_away = FloatPolicy {
            round: RoundMode::NearestAway,
            ..FloatPolicy::default()
        };
        assert_eq!(
            eval_float_binary(
                FloatBinOp::Add,
                FloatKind::F32,
                nearest_away,
                &ci(0),
                &ci(0)
            ),
            None
        );
    }

    /// `sign | exponent | significand` for x87 extended. Unlike IEEE, the
    /// significand's leading integer bit is stored.
    fn f80(neg: bool, exp: u32, significand: u64) -> u128 {
        ((neg as u128) << 79) | ((exp as u128) << 64) | significand as u128
    }

    /// A double-double from its head and tail `f64` bit patterns.
    fn ppc(hi: u64, lo: u64) -> u128 {
        ((hi as u128) << 64) | lo as u128
    }

    fn eval_bits(op: FloatBinOp, kind: FloatKind, lhs: u128, rhs: u128) -> Option<u128> {
        eval_float_binary(op, kind, FloatPolicy::default(), &ci(lhs), &ci(rhs))
            .and_then(|bits| bits.to_u128())
    }

    #[test]
    fn f80_arithmetic_keeps_the_explicit_integer_bit() {
        let lead = 0x8000_0000_0000_0000u64; // integer bit set, zero fraction
        let one = f80(false, 0x3FFF, lead);
        let two = f80(false, 0x4000, lead);
        let four = f80(false, 0x4001, lead);

        assert_eq!(eval_bits(FloatBinOp::Add, FloatKind::F80, one, one), Some(two));
        assert_eq!(eval_bits(FloatBinOp::Mul, FloatKind::F80, two, two), Some(four));
        assert_eq!(eval_bits(FloatBinOp::Sub, FloatKind::F80, two, one), Some(one));
        assert_eq!(eval_bits(FloatBinOp::Div, FloatKind::F80, four, two), Some(two));
    }

    #[test]
    fn f80_special_values() {
        let lead = 0x8000_0000_0000_0000u64;
        let one = f80(false, 0x3FFF, lead);
        let inf = f80(false, 0x7FFF, lead); // integer bit set, zero fraction
        let fmt = FloatFormat::of(FloatKind::F80).unwrap();

        assert_eq!(eval_bits(FloatBinOp::Add, FloatKind::F80, inf, one), Some(inf));

        // inf - inf is invalid → quiet NaN.
        let nan = eval_bits(FloatBinOp::Sub, FloatKind::F80, inf, inf).unwrap();
        assert!(matches!(
            decode(fmt, &ci(nan)),
            FpClass::Nan { .. }
        ));

        // An "unnormal" (integer bit clear at a live exponent) is invalid, not a
        // zero — modern x87 rejects it, so it decodes as NaN.
        let unnormal = f80(false, 0x4000, 0);
        assert!(matches!(decode(fmt, &ci(unnormal)), FpClass::Nan { .. }));

        // Zero still requires a zero exponent *and* significand.
        assert!(matches!(
            decode(fmt, &ci(f80(false, 0, 0))),
            FpClass::Zero { neg: false }
        ));
    }

    #[test]
    fn ppc_double_double_arithmetic() {
        let one = ppc(1.0f64.to_bits(), 0);
        let two = ppc(2.0f64.to_bits(), 0);
        let four = ppc(4.0f64.to_bits(), 0);

        assert_eq!(eval_bits(FloatBinOp::Add, FloatKind::PpcF128, one, one), Some(two));
        assert_eq!(eval_bits(FloatBinOp::Mul, FloatKind::PpcF128, two, two), Some(four));
    }

    /// The tail carries precision a single `f64` cannot hold, so a value with a
    /// non-zero tail must survive a round trip through the evaluator.
    #[test]
    fn ppc_double_double_preserves_the_tail() {
        let tiny = (2.0f64).powi(-60);
        let value = ppc(1.0f64.to_bits(), tiny.to_bits());
        let zero = ppc(0, 0);
        assert_eq!(
            eval_bits(FloatBinOp::Add, FloatKind::PpcF128, value, zero),
            Some(value)
        );
    }

    /// The fast path (`eval_fast`) must agree bit-for-bit with the `rug` slow
    /// path for every op and width, across the operand corners.
    #[test]
    fn fast_path_matches_rug_slow_path() {
        let widths = [1u32, 7, 8, 16, 32, 63, 64, 127, 128];
        for &n in &widths {
            let m = mask_u128(n);
            let corners: Vec<u128> = [
                0u128,
                1,
                2,
                3,
                m,            // all ones (== -1 signed)
                m >> 1,       // 2^(N-1)-1  (signed max)
                (m >> 1) + 1, // 2^(N-1)    (signed min)
                m.wrapping_sub(1),
                (m / 3) & m,
                (m / 7) & m,
            ]
            .into_iter()
            .map(|v| v & m)
            .collect();

            for &op in OPS {
                for &a in &corners {
                    for &b in &corners {
                        let width = IntWidth::Bits(n);
                        let fast = eval_fast(op, n, a, b).map(ConstInt::Small);
                        let slow = eval_slow(op, width, &ci(a), &ci(b));
                        assert_eq!(
                            fast, slow,
                            "mismatch {op:?} n={n} a={a} b={b}: fast={fast:?} slow={slow:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn known_values() {
        let i8 = IntWidth::Bits(8);
        // add/sub/mul wrap
        assert_eq!(
            eval_int_binary(IntBinOp::Add, i8, &ci(255), &ci(1)),
            Some(ci(0))
        );
        assert_eq!(
            eval_int_binary(IntBinOp::Sub, i8, &ci(0), &ci(1)),
            Some(ci(255))
        );
        assert_eq!(
            eval_int_binary(IntBinOp::Mul, i8, &ci(16), &ci(16)),
            Some(ci(0))
        );
        // signed vs unsigned div: -1 / 1  vs  255 / 1
        assert_eq!(
            eval_int_binary(IntBinOp::DivS, i8, &ci(255), &ci(1)),
            Some(ci(255))
        ); // -1
        assert_eq!(
            eval_int_binary(IntBinOp::DivU, i8, &ci(255), &ci(1)),
            Some(ci(255))
        );
        assert_eq!(
            eval_int_binary(IntBinOp::DivU, i8, &ci(255), &ci(2)),
            Some(ci(127))
        );
        assert_eq!(
            eval_int_binary(IntBinOp::DivS, i8, &ci(254), &ci(255)),
            Some(ci(2))
        ); // -2 / -1 = 2
        // logical vs arithmetic shift right of 0b11001000
        assert_eq!(
            eval_int_binary(IntBinOp::ShrU, i8, &ci(200), &ci(1)),
            Some(ci(100))
        );
        assert_eq!(
            eval_int_binary(IntBinOp::ShrS, i8, &ci(200), &ci(1)),
            Some(ci(228))
        ); // -56 >> 1 = -28
        // div/rem by zero and over-wide shift decline
        assert_eq!(eval_int_binary(IntBinOp::DivU, i8, &ci(1), &ci(0)), None);
        assert_eq!(eval_int_binary(IntBinOp::Shl, i8, &ci(1), &ci(8)), None);
    }

    /// `N > 128` exercises the slow path directly (a `Big` result).
    #[test]
    fn wide_width_uses_slow_path() {
        let w = IntWidth::Bits(200);
        // 2^199 * 2 = 2^200 -> wraps to 0 at width 200
        let big = ConstInt::from_signed(Integer::from(1) << 199, 200);
        assert_eq!(eval_int_binary(IntBinOp::Mul, w, &big, &ci(2)), Some(ci(0)));
        // 2^199 + 2^199 = 2^200 -> 0
        assert_eq!(eval_int_binary(IntBinOp::Add, w, &big, &big), Some(ci(0)));
    }
}

#[cfg(test)]
mod vector_tests {
    use smallvec::smallvec;

    use super::super::const_value::{
        ConstId, ConstInt, ConstStore, ConstValue, IntWidth, VecCount,
    };
    use super::{eval_vector_binary, IntBinOp};

    const W: IntWidth = IntWidth::Bits(32);

    fn i32c(store: &ConstStore, v: u128) -> ConstId {
        store.intern(ConstValue::Int {
            width: W,
            bits: ConstInt::Small(v),
        })
    }

    fn lane_of(store: &ConstStore, id: ConstId) -> u128 {
        match store.get(id) {
            ConstValue::Int { bits: ConstInt::Small(v), .. } => v,
            _ => panic!("expected a small-int lane"),
        }
    }

    fn vec_of(store: &ConstStore, out: &ConstValue) -> Vec<u128> {
        match out {
            ConstValue::Vector(lanes) => lanes.iter().map(|&l| lane_of(store, l)).collect(),
            _ => panic!("expected a dense vector"),
        }
    }

    #[test]
    fn splat_op_splat_is_splat() {
        let s = ConstStore::new();
        let a = ConstValue::Splat { lane: i32c(&s, 2), count: VecCount::Fixed(4) };
        let b = ConstValue::Splat { lane: i32c(&s, 3), count: VecCount::Fixed(4) };
        let out = eval_vector_binary(IntBinOp::Add, W, &a, &b, &s).unwrap();
        match out {
            ConstValue::Splat { lane, count } => {
                assert_eq!(lane_of(&s, lane), 5);
                assert_eq!(count, VecCount::Fixed(4));
            }
            _ => panic!("expected a splat"),
        }
    }

    #[test]
    fn scalable_splat_is_shape_independent() {
        let s = ConstStore::new();
        let a = ConstValue::Splat { lane: i32c(&s, 2), count: VecCount::Scalable(2) };
        let b = ConstValue::Splat { lane: i32c(&s, 3), count: VecCount::Scalable(2) };
        let out = eval_vector_binary(IntBinOp::Add, W, &a, &b, &s).unwrap();
        match out {
            ConstValue::Splat { lane, count } => {
                assert_eq!(lane_of(&s, lane), 5);
                assert_eq!(count, VecCount::Scalable(2));
            }
            _ => panic!("expected a splat"),
        }
    }

    #[test]
    fn dense_vector_elementwise() {
        let s = ConstStore::new();
        let a = ConstValue::Vector(smallvec![i32c(&s, 1), i32c(&s, 2), i32c(&s, 3)]);
        let b = ConstValue::Vector(smallvec![i32c(&s, 4), i32c(&s, 5), i32c(&s, 6)]);
        let out = eval_vector_binary(IntBinOp::Mul, W, &a, &b, &s).unwrap();
        assert_eq!(vec_of(&s, &out), vec![4, 10, 18]);
    }

    #[test]
    fn splat_over_vector_preserves_order() {
        let s = ConstStore::new();
        let splat = ConstValue::Splat { lane: i32c(&s, 10), count: VecCount::Fixed(3) };
        let v = ConstValue::Vector(smallvec![i32c(&s, 1), i32c(&s, 2), i32c(&s, 3)]);
        // 10 - [1,2,3] = [9,8,7]  (splat on the left)
        let out = eval_vector_binary(IntBinOp::Sub, W, &splat, &v, &s).unwrap();
        assert_eq!(vec_of(&s, &out), vec![9, 8, 7]);
    }

    #[test]
    fn shape_mismatch_declines() {
        let s = ConstStore::new();
        let a = ConstValue::Splat { lane: i32c(&s, 1), count: VecCount::Fixed(4) };
        let b = ConstValue::Splat { lane: i32c(&s, 1), count: VecCount::Fixed(2) };
        assert!(eval_vector_binary(IntBinOp::Add, W, &a, &b, &s).is_none());

        let va = ConstValue::Vector(smallvec![i32c(&s, 1), i32c(&s, 2)]);
        let vb = ConstValue::Vector(smallvec![i32c(&s, 1)]);
        assert!(eval_vector_binary(IntBinOp::Add, W, &va, &vb, &s).is_none());
    }
}
