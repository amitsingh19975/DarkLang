//! Dialect-independent values used while constant folding.
//!
//! Integer constants are stored as normalized, signless bit patterns. The
//! operation being folded supplies signedness, which avoids representing the
//! same bits twice. Floating-point constants likewise retain their raw storage
//! bits so signed zero and NaN payloads survive a fold. Aggregate and splat
//! values refer to other interned constants through [`ConstId`].

use dark_lang_common::define_index;
use rug::Integer;
use smallvec::SmallVec;

use crate::parser::ir::types::{FloatKind, VecDim};

define_index!(ConstId {});

/// Integer storage optimized for values that fit in 128 bits.
///
/// Both variants contain a non-negative residue. [`ConstInt::Big`] is used only
/// when the residue cannot be represented by `u128`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstInt {
    /// A residue that fits in `u128`.
    Small(u128),
    /// An arbitrary-precision residue.
    Big(Integer),
}

impl ConstInt {
    /// Stores an already-normalized, non-negative residue canonically.
    ///
    /// The width is carried by [`ConstValue::Int`], not by this value. Callers
    /// must reduce the input to the appropriate bit width first; use
    /// [`Self::from_signed`] when the source value may be negative.
    pub fn from_residue(value: Integer) -> Self {
        debug_assert!(
            !value.is_negative(),
            "from_residue expects a normalized residue in [0, 2^N)"
        );
        match value.to_u128() {
            // N <= 128 always fits; only > u128::MAX (N > 128) spills to Big.
            Some(v) => Self::Small(v),
            None => Self::Big(value),
        }
    }

    /// Creates a `bits`-wide residue from a possibly negative integer.
    ///
    /// The value is reduced modulo `2^bits`. For example, `-1` at eight bits
    /// is stored as `255`.
    pub fn from_signed(value: Integer, bits: u32) -> Self {
        // `keep_bits` interprets the value as two's-complement and returns the
        // low `bits` bits as a non-negative residue — exactly the wrap we want.
        Self::from_residue(value.keep_bits(bits))
    }

    /// Returns the residue as a non-negative arbitrary-precision integer.
    pub fn to_integer(&self) -> Integer {
        match self {
            ConstInt::Small(v) => Integer::from(*v),
            ConstInt::Big(v) => v.clone(),
        }
    }

    /// Returns the residue as `u128`, or `None` when it uses wide storage.
    pub fn to_u128(&self) -> Option<u128> {
        match self {
            ConstInt::Small(v) => Some(*v),
            ConstInt::Big(_) => None,
        }
    }
}

/// Integer type width relevant to constant evaluation.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntWidth {
    /// An integer with an explicit number of bits.
    Bits(u32),
    /// The target-dependent index type.
    Index,
}

/// Conservative evaluation width for target-dependent index values.
///
/// Current targets use at most 64 bits and define index overflow as undefined,
/// so evaluating at 128 bits cannot incorrectly wrap a valid expression. This
/// should eventually come from the module's data layout.
const INDEX_FOLD_BITS: u32 = 128;

impl IntWidth {
    /// The bit width to normalize / sign-extend at. `Index` keeps its type
    /// marker (materializes as `!index`) but folds at [`INDEX_FOLD_BITS`].
    pub fn fold_bits(self) -> u32 {
        match self {
            IntWidth::Bits(n) => n,
            IntWidth::Index => INDEX_FOLD_BITS,
        }
    }
}

/// Number of lanes represented by a splat constant.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VecCount {
    /// A vector with a fixed lane count.
    Fixed(u32),
    /// A scalable vector whose runtime lane count is a multiple of this value.
    Scalable(u32),
}

impl From<VecDim> for VecCount {
    fn from(dim: VecDim) -> Self {
        match dim {
            VecDim::Fixed(n) => VecCount::Fixed(n),
            VecDim::Scalable(n) => VecCount::Scalable(n),
        }
    }
}

/// A constant value shared by all folding dialects.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum ConstValue {
    /// A Boolean value.
    Bool(bool),
    /// Signless N-bit bitvector, normalized to `[0, 2^N)`. Signedness is per-op.
    Int { width: IntWidth, bits: ConstInt },
    /// Raw floating-point storage bits, including signed zero and NaN payloads.
    Float { kind: FloatKind, bits: ConstInt },

    /// A repeated lane value without expanding every lane.
    Splat { lane: ConstId, count: VecCount },

    /// A dense fixed-length vector: one interned constant per lane.
    Vector(SmallVec<[ConstId; 8]>),

    /// Positional fields of a tuple, structure, or union constant.
    Aggregate(SmallVec<[ConstId; 4]>),
    // Complex, unit, and dense array/tensor constants are not represented yet.
}

/// Pass-local interner for [`ConstValue`]s.
///
/// A `ConstId` is transient folding currency — the IR stores materialized
/// constant operations (e.g. `arith.const`), never a `ConstId` — so this store
/// is owned by one `ConstantFoldPass` run and dropped when it ends. It is
/// single-threaded: interior mutability via `RefCell`, no locks. Interning moves
/// the value in (no clone) and dedupes; `get` clones out since a `Ref` cannot
/// escape and a hook may intern while reading.
#[derive(Default)]
pub struct ConstStore {
    inner: std::cell::RefCell<dark_lang_common::value_store::UniqueValueStore<ConstValue, ConstId>>,
}

impl ConstStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Intern `value`, returning its stable, deduped id.
    pub fn intern(&self, value: ConstValue) -> ConstId {
        self.inner.borrow_mut().add(value)
    }

    /// The interned value for `id`.
    pub fn get(&self, id: ConstId) -> ConstValue {
        self.inner.borrow().get(&id).clone()
    }
}

/// Reduce `value` modulo `2^N` into the canonical two's-complement residue
/// `[0, 2^N)`, where `N = width.fold_bits()`. `Index` folds at a fixed 128-bit
/// width (overflow is UB), so there is no unbounded / negative-residue case.
pub fn normalize(value: Integer, width: IntWidth) -> ConstInt {
    ConstInt::from_signed(value, width.fold_bits())
}

/// Interprets a residue as a signed two's-complement integer of `width`.
///
/// The returned arbitrary-precision integer may be negative. This works for
/// both compact and wide residues.
pub fn as_signed(bits: &ConstInt, width: IntWidth) -> Integer {
    let residue = match bits {
        ConstInt::Small(val) => Integer::from(*val),
        ConstInt::Big(val) => val.clone(),
    };
    // Sign-extends bit `N-1`: 255,i8 -> -1 ; 200,i8 -> -56.
    residue.keep_signed_bits(width.fold_bits())
}
