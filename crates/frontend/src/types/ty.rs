//! The language's types, interned: one id per type, so two spellings of one type (`i32` and `SInt(32)`) are one id.
//! The library makes the scalars with the compiler's builders (`builtin.integer.make`, frontend-syntax.md section 24),
//! so nothing here knows their names.

use dark_lang_adt::map::{AppendVec, ConcurrentMap};
use dark_lang_common::index::{Index, checked_index};
use dark_lang_common::value_store::IdentifierId;

use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::NodeId;
use crate::types::header::Mode;

/// How a function type passes each of its first 64 arguments, two bits for each. A function value is called without
/// its header, so this is all a call through it has to go by.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
pub struct FnModes(u128);

impl FnModes {
    /// `In` is the plain mode here.
    const ORDER: [Mode; 4] = [Mode::Default, Mode::Move, Mode::Inout, Mode::Out];

    pub fn get(self, i: usize) -> Mode {
        if i < 64 { Self::ORDER[(self.0 >> (2 * i)) as usize & 3] } else { Mode::Default }
    }

    pub fn set(&mut self, i: usize, mode: Mode) {
        if i < 64 {
            let bits = Self::ORDER.iter().position(|&m| m == mode).unwrap_or(0) as u128;
            self.0 = self.0 & !(3 << (2 * i)) | bits << (2 * i);
        }
    }

    pub fn is_plain(self) -> bool {
        self.0 == 0
    }

    /// These, with `over` in place of each one it says something about.
    pub fn with(mut self, over: FnModes) -> FnModes {
        for i in 0..64 {
            if over.get(i) != Mode::Default {
                self.set(i, over.get(i));
            }
        }
        self
    }
}

impl FromIterator<Mode> for FnModes {
    fn from_iter<T: IntoIterator<Item = Mode>>(modes: T) -> Self {
        let mut all = FnModes::default();
        for (i, mode) in modes.into_iter().take(64).enumerate() {
            all.set(i, mode);
        }
        all
    }
}

/// A float's format (the library's `FloatFormat`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FloatFormat {
    F16,
    BF16,
    F32,
    F64,
    F128,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Type {
    /// A type that couldn't be made: its error was reported, and nothing about it is reported again.
    Error,
    /// `type`: the type of types.
    Type,
    Unit,
    Never,
    /// In a generic body, what its binders decide and its bounds don't (`a + 1` with `a: T where Integer(T)`): known, and
    /// checked, per instance (section 19). Any value fits it, and it fits anything.
    Deferred,
    /// `builtin.integer.make(bits, lanes, sign[, scalable])`: `SInt(32)` is `i32`, `SInt(32, 4)` four lanes of it.
    Int { bits: u16, lanes: u32, signed: bool, scalable: bool },
    /// `builtin.index.make(sign)`: the target's index width (`usize`, `isize`; the IR's `index`).
    Index { signed: bool },
    /// `T within lo..=hi`: a restricted scalar integer holding only values in the cyclic bit-pattern range `lo..=hi`.
    /// Concrete `lo`/`hi` are canonical `CtValue::Int` values in `base`'s signedness (`1..=-1` for `NonZero(i32)`,
    /// `1..=4294967295` for `NonZero(u32)`); open patterns (`extend $T within $Lo..=$Hi`) hold `CtValue::Param`.
    Within { base: TypeId, lo: CtValue, hi: CtValue },
    /// `builtin.mask.make(lanes[, scalable])`: one bit per lane (`bool` is one lane).
    Mask { lanes: u32, scalable: bool },
    Float { format: FloatFormat, lanes: u32, scalable: bool },
    /// `(A, B)`, `(x: A, y: B)`: the elements' types, and their names in a named tuple (none in a positional one).
    Tuple { elems: Box<[TypeId]>, names: Box<[IdentifierId]> },
    /// `builtin.array.make(T, N)`: `N` values of `T` stored inline (what the library's `FixedArray(T, N)` holds). The
    /// length is a number, or a parameter inside a generic declaration (`FixedArray`'s own field is `array(T, N)`).
    Array { elem: TypeId, len: CtValue },
    /// `builtin.ptr.make(T)`: a raw, non-null address of a `T`, with no ownership (what the library's `Ptr(T)` holds).
    Ptr { pointee: TypeId },
    /// `builtin.memref.make(T)` (1D dynamic `memref<?xT>`) or `builtin.memref.make(T, Dims)` (N-D `memref<...xT>`).
    /// `dims = None` is 1D dynamic (`Slice(T)`); `dims = Some(d)` holds a `CtValue::Array` of `isize` (`-1` = dynamic `?`, `>= 0` = fixed)
    /// or `CtValue::Param` inside generic `Tensor($T, $Dims)`.
    MemRef { elem: TypeId, dims: Option<CtValue> },
    /// `fn(A, B) -> R` (`thin: false`, 16B `{ fn_ptr, env_ptr }`), `fn.thin(A, B) -> R` (`thin: true`, 8B `!llvm.ptr`),
    /// or `fn.once(A, B) -> R` (`once: true`, 16B `{ fn_ptr, env_ptr }`, consumed on call).
    /// `modes` says how each argument is passed (`fn(move String)`, `fn(inout i64)`, `fn(out Buf)`).
    Fn { params: Box<[TypeId]>, result: TypeId, modes: FnModes, thin: bool, contextless: bool, once: bool },
    /// `some fn(A, B) -> R`: concrete value-closure opaque return/parameter type owned by `owner`.
    /// Stored inline by value (0 bytes if captureless, inline env struct if capturing); escapes safely by value
    /// and coerces to a non-escaping 16-byte `Type::Fn` view.
    /// `closure` is `None` for `-> some fn(...)` return types and `Some(node)` for an inline closure passed to a `some fn(...)` parameter.
    SomeFn { owner: EntityId, args: Box<[CtValue]>, closure: Option<NodeId>, quote_id: u32, params: Box<[TypeId]>, result: TypeId, modes: FnModes },
    /// A declared struct, enum, union or trait, with its parameters' arguments (none for one with no parameters).
    Nominal { entity: EntityId, args: Box<[CtValue]> },
    /// The `index`-th parameter of the generic declaration `owner` (`$T`), inside its own declaration: a function's
    /// binder is the parameter whose type it is (`x: $T`, or `a: Integer`, an anonymous binder).
    Param { owner: EntityId, index: u16 },
    /// A type of `owner`'s signature that its binders decide (`b: Base(a.Type)`): the expression `node`, folded at
    /// each call once they are known.
    Dependent { owner: EntityId, node: NodeId },
}

const ERROR_ID: TypeId = TypeId::new(0);
const TYPE_ID: TypeId = TypeId::new(1);
const UNIT_ID: TypeId = TypeId::new(2);
const NEVER_ID: TypeId = TypeId::new(3);
const DEFERRED_ID: TypeId = TypeId::new(4);

use std::sync::atomic::{AtomicU32, Ordering};

/// Bitflags stored per interned `TypeId` so `is_open` and `has_param` are O(1) without recursion.
const FLAG_HAS_PARAM: u8 = 1 << 0;
const FLAG_IS_OPEN: u8 = 1 << 1;

/// Lazy lock-free `(known, value)` property bit slots stored per `TypeId` in [`TypeEntry::prop_bits`].
/// Bit `2*k` = known, bit `2*k + 1` = cached boolean value. Only written for closed, header-complete types.
pub const PROP_COPY: u32 = 0;
pub const PROP_PINNED: u32 = 2;
pub const PROP_NO_COPY: u32 = 4;
pub const PROP_NEEDS_DROP: u32 = 6;
pub const PROP_HAS_EXPLICIT_DROP: u32 = 8;
pub const PROP_HAS_MEMREF: u32 = 10;
pub const PROP_HAS_MEMREF_OR_PTR: u32 = 12;

/// One interned type and its precomputed `FLAG_*` bits + lazy lock-free property cache, stored together
/// in one `AppendVec` so concurrent interning assigns a single atomic index with single-cache-line access.
struct TypeEntry {
    ty: Type,
    flags: u8,
    prop_bits: AtomicU32,
}

/// Every type of the session, interned.
pub struct TypeTable {
    entries: AppendVec<TypeEntry>,
    ids: ConcurrentMap<Type, TypeId>,
}

impl Default for TypeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeTable {
    pub fn new() -> Self {
        let table = TypeTable {
            entries: AppendVec::new(),
            ids: ConcurrentMap::default(),
        };
        // Pre-intern the five constant singleton types at fixed ids so hot paths never hash or touch the map.
        for (ty, expected, flags) in [
            (Type::Error, ERROR_ID, 0),
            (Type::Type, TYPE_ID, 0),
            (Type::Unit, UNIT_ID, 0),
            (Type::Never, NEVER_ID, 0),
            (Type::Deferred, DEFERRED_ID, FLAG_IS_OPEN),
        ] {
            let id = TypeId::new(checked_index(table.entries.push(TypeEntry {
                ty: ty.clone(),
                flags,
                prop_bits: AtomicU32::new(0),
            })));
            debug_assert_eq!(id, expected);
            table.ids.insert(ty, id);
        }
        table
    }

    fn ct_flags(&self, a: &CtValue) -> u8 {
        match a {
            CtValue::Type(t) => self.flags_of(*t),
            CtValue::Param { .. } => FLAG_HAS_PARAM | FLAG_IS_OPEN,
            CtValue::Array(elems) | CtValue::Tuple(elems) => {
                elems.iter().fold(0u8, |acc, e| acc | self.ct_flags(e))
            }
            _ => 0,
        }
    }

    fn compute_flags(&self, ty: &Type) -> u8 {
        match ty {
            Type::Param { .. } => FLAG_HAS_PARAM | FLAG_IS_OPEN,
            Type::Dependent { .. } | Type::Deferred => FLAG_IS_OPEN,
            Type::Nominal { args, .. } => args.iter().fold(0u8, |acc, a| acc | self.ct_flags(a)),
            Type::Ptr { pointee } => self.flags_of(*pointee),
            Type::MemRef { elem, dims } => self.flags_of(*elem) | dims.as_ref().map_or(0, |d| self.ct_flags(d)),
            Type::Array { elem, len } => self.flags_of(*elem) | self.ct_flags(len),
            Type::Within { base, lo, hi } => self.flags_of(*base) | self.ct_flags(lo) | self.ct_flags(hi),
            Type::Tuple { elems, .. } => elems.iter().fold(0u8, |acc, &e| acc | self.flags_of(e)),
            Type::Fn { params, result, .. } => {
                params.iter().fold(self.flags_of(*result), |acc, &p| acc | self.flags_of(p))
            }
            Type::SomeFn { args, params, result, .. } => {
                let f = args.iter().fold(self.flags_of(*result), |acc, a| acc | self.ct_flags(a));
                params.iter().fold(f, |acc, &p| acc | self.flags_of(p))
            }
            _ => 0,
        }
    }

    pub fn intern(&self, ty: Type) -> TypeId {
        match ty {
            Type::Error => return ERROR_ID,
            Type::Type => return TYPE_ID,
            Type::Unit => return UNIT_ID,
            Type::Never => return NEVER_ID,
            Type::Deferred => return DEFERRED_ID,
            _ => {}
        }
        if let Some(id) = self.ids.get(&ty) {
            return *id;
        }
        let flags = self.compute_flags(&ty);
        *self.ids.entry(ty.clone()).or_insert_with(|| {
            let idx = self.entries.push(TypeEntry {
                ty,
                flags,
                prop_bits: AtomicU32::new(0),
            });
            TypeId::new(checked_index(idx))
        })
    }

    #[inline]
    fn flags_of(&self, id: TypeId) -> u8 {
        self.entries.get(id.index()).map_or(0, |e| e.flags)
    }

    /// Whether `id` holds any generic parameter (`Type::Param` or `CtValue::Param`). O(1).
    #[inline]
    pub fn has_param(&self, id: TypeId) -> bool {
        self.flags_of(id) & FLAG_HAS_PARAM != 0
    }

    /// Reads a cached lazy boolean property (`PROP_*`) for `id` in one `Relaxed` atomic load.
    #[inline(always)]
    pub fn cached_prop(&self, id: TypeId, prop: u32) -> Option<bool> {
        let bits = self.entries.get(id.index())?.prop_bits.load(Ordering::Relaxed);
        let known = 1u32 << prop;
        if bits & known != 0 {
            Some((bits & (known << 1)) != 0)
        } else {
            None
        }
    }

    /// Stores a cached lazy boolean property (`PROP_*`) for `id` (monotonic: only call for closed,
    /// header-complete types).
    #[inline(always)]
    pub fn set_prop(&self, id: TypeId, prop: u32, val: bool) {
        if let Some(entry) = self.entries.get(id.index()) {
            let known = 1u32 << prop;
            let mask = if val { known | (known << 1) } else { known };
            entry.prop_bits.fetch_or(mask, Ordering::Relaxed);
        }
    }

    /// Whether `id` holds anything a generic body doesn't know yet (`Param`, `Dependent`, or `Deferred`). O(1).
    #[inline]
    pub fn is_open(&self, id: TypeId) -> bool {
        self.flags_of(id) & FLAG_IS_OPEN != 0
    }

    #[inline]
    pub fn get(&self, id: TypeId) -> &Type {
        &self
            .entries
            .get(id.index())
            .unwrap_or_else(|| panic!("type {id} was never made"))
            .ty
    }

    /// The type of types (`type`).
    #[inline(always)]
    pub const fn type_type(&self) -> TypeId {
        TYPE_ID
    }

    #[inline(always)]
    pub const fn error(&self) -> TypeId {
        ERROR_ID
    }

    #[inline(always)]
    pub const fn unit(&self) -> TypeId {
        UNIT_ID
    }

    #[inline(always)]
    pub const fn never(&self) -> TypeId {
        NEVER_ID
    }

    #[inline(always)]
    pub const fn deferred(&self) -> TypeId {
        DEFERRED_ID
    }
}

/// Checks whether a non-negative arbitrary-precision integer magnitude (optionally negated by `neg`) fits
/// in a scalar integer of `bits` bits (`bits >= 1`) with signedness `signed`.
///
/// `mag_bits` is `mag.significant_bits()` (0 iff `mag == 0`), and `is_pow2` is `mag.count_ones() == Some(1)`.
#[inline]
pub fn big_int_fits(mag_bits: u32, is_pow2: bool, neg: bool, bits: u32, signed: bool) -> bool {
    if bits == 0 {
        return false;
    }
    if mag_bits == 0 {
        return true;
    }
    if !signed {
        !neg && mag_bits <= bits
    } else if !neg {
        mag_bits < bits
    } else {
        mag_bits < bits || (mag_bits == bits && is_pow2)
    }
}

/// Minimum bit width (`>= 1`) needed to represent `v` as a `signed` (two's complement) or unsigned integer.
#[inline]
pub fn int_required_bits_i128(v: i128, signed: bool) -> u32 {
    if signed {
        if v >= 0 {
            let mag_bits = 128 - (v as u128).leading_zeros();
            (mag_bits + 1).max(1)
        } else {
            let inv = (!v) as u128;
            let inv_bits = 128 - inv.leading_zeros();
            (inv_bits + 1).max(1)
        }
    } else {
        let mag_bits = 128 - (v as u128).leading_zeros();
        mag_bits.max(1)
    }
}

/// Minimum bit width (`>= 1`) needed to represent a non-negative `mag` (negated iff `neg`) in `signed`/unsigned form.
#[inline]
pub fn int_required_bits_big(mag_bits: u32, is_pow2: bool, neg: bool, signed: bool) -> u32 {
    if mag_bits == 0 {
        return 1;
    }
    if !signed {
        mag_bits
    } else if !neg {
        mag_bits + 1
    } else if is_pow2 {
        mag_bits
    } else {
        mag_bits + 1
    }
}

/// Converts an unsigned `bits`-wide bit pattern (`0..=(2^bits - 1)`) into a canonical `i128`
/// in `signed` or unsigned representation.
#[inline]
pub fn pattern_to_i128(pattern: u128, bits: u32, signed: bool) -> i128 {
    if !signed || bits >= 128 {
        return pattern as i128;
    }
    let shift = 128 - bits;
    ((pattern as i128) << shift) >> shift
}

/// Checks whether integer literal `val` fits in a scalar integer of width `bits` and signedness `signed`,
/// returning its unsigned bit pattern `0..=(2^bits - 1)` when it fits.
#[inline]
pub fn i128_to_pattern(val: i128, bits: u32, signed: bool) -> Option<u128> {
    if bits == 0 || bits > 128 {
        return None;
    }
    if bits == 128 {
        return if signed || val >= 0 { Some(val as u128) } else { None };
    }
    let fits = if signed {
        let lo = -(1i128 << (bits - 1));
        let hi = (1i128 << (bits - 1)) - 1;
        lo <= val && val <= hi
    } else {
        let hi = if bits == 127 { i128::MAX } else { (1i128 << bits) - 1 };
        0 <= val && val <= hi
    };
    fits.then(|| val as u128 & ((1u128 << bits) - 1))
}

/// Unwraps any `Type::Within` wrapper on a scalar integer type, returning `(base_ty, bits, signed)`.
pub fn int_base_info(s: &crate::session::Session, ty: TypeId) -> Option<(TypeId, u32, bool)> {
    let base = match s.types.get(ty) {
        Type::Within { base, .. } => *base,
        _ => ty,
    };
    match s.types.get(base) {
        Type::Int { bits, lanes: 1, signed, scalable: false } => Some((base, u32::from(*bits), *signed)),
        Type::Index { signed } => Some((base, s.rules.pointer_width, *signed)),
        _ => None,
    }
}

/// For a concrete `Type::Within { base, lo, hi }`, returns `(base, IntRange, signed)`.
pub fn within_range(
    s: &crate::session::Session,
    ty: TypeId,
) -> Option<(TypeId, dark_lang_dil::parser::ir::range::IntRange, bool)> {
    let Type::Within { base, lo: CtValue::Int(lo), hi: CtValue::Int(hi) } = s.types.get(ty) else {
        return None;
    };
    let (base, lo, hi) = (*base, *lo, *hi);
    let (_, bits, signed) = int_base_info(s, base)?;
    let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let range = dark_lang_dil::parser::ir::range::IntRange {
        bits,
        lo: lo as u128 & mask,
        hi: hi as u128 & mask,
    };
    Some((base, range, signed))
}

/// Full inclusive bounds `(lo, hi)` of a scalar integer type (restricted or unrestricted) in its own signedness.
pub fn int_bounds(s: &crate::session::Session, ty: TypeId) -> Option<(i128, i128)> {
    if let Some((_, range, signed)) = within_range(s, ty) {
        return Some((
            pattern_to_i128(range.lo, range.bits, signed),
            pattern_to_i128(range.hi, range.bits, signed),
        ));
    }
    let (_, bits, signed) = int_base_info(s, ty)?;
    if signed {
        let lo = if bits >= 128 { i128::MIN } else { -(1i128 << (bits - 1)) };
        let hi = if bits >= 128 { i128::MAX } else { (1i128 << (bits - 1)) - 1 };
        Some((lo, hi))
    } else {
        let hi = if bits >= 128 { -1i128 } else if bits == 127 { i128::MAX } else { (1i128 << bits) - 1 };
        Some((0, hi))
    }
}

/// Constructs or intersects a concrete `Type::Within`, rejecting invalid widths, out-of-range bounds,
/// empty ranges, or splitting intersections.
pub fn make_within(
    s: &crate::session::Session,
    base_ty: TypeId,
    lo: i128,
    hi: i128,
    exclusive: bool,
) -> Result<TypeId, dark_lang_dil::parser::ir::range::RangeError> {
    use dark_lang_dil::parser::ir::range::{IntRange, RangeError};
    let existing = within_range(s, base_ty);
    let (unwrapped_base, bits, signed) = match existing {
        Some((b, r, signed)) => (b, r.bits, signed),
        None => int_base_info(s, base_ty).ok_or(RangeError::Width)?,
    };
    let hi_incl = if exclusive {
        if lo == hi {
            return Err(RangeError::Empty);
        }
        hi.checked_sub(1).ok_or(RangeError::Bound)?
    } else {
        hi
    };
    let range = IntRange::new(bits, lo, hi_incl)?;
    let final_range = match existing {
        Some((_, old, _)) => old.intersect(range)?,
        None => range,
    };
    let lo_ct = CtValue::Int(pattern_to_i128(final_range.lo, bits, signed));
    let hi_ct = CtValue::Int(pattern_to_i128(final_range.hi, bits, signed));
    Ok(s.types.intern(Type::Within { base: unwrapped_base, lo: lo_ct, hi: hi_ct }))
}
