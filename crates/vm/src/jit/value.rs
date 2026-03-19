// =============================================================================
// MARK: Constant values
// =============================================================================

use dark_lang_features::simd::native;

#[derive(Debug, Clone, Default)]
pub enum ConstVal {
    /// Signed integer constant, covers i8 through i128.
    /// For values that fit in i64 this is the canonical form.
    Int(i128),
    /// Unsigned integer constant for values that do not fit in i128 when
    /// interpreted as signed (i.e. values > i128::MAX). u128::MAX round-trips
    /// correctly; u64 and narrower values may use either variant.
    UInt(u128),
    Float(f64),
    Bool(bool),
    Char(char),
    Bytes([u8; native::ALIGN]),
    Null,
    #[default]
    Undef,
}

impl PartialEq for ConstVal {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::UInt(a), Self::UInt(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.total_cmp(b).is_eq(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Char(a), Self::Char(b)) => a == b,
            (Self::Bytes(a), Self::Bytes(b)) => a == b,
            (Self::Null, Self::Null) => true,
            (Self::Undef, Self::Undef) => true,
            _ => false,
        }
    }
}

impl Eq for ConstVal {}

impl std::hash::Hash for ConstVal {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Int(v) => v.hash(state),
            Self::UInt(v) => v.hash(state),
            // Hash the bits directly so the Hash/Eq contract holds:
            // a == b  →  hash(a) == hash(b).
            // total_cmp(-0.0, +0.0) returns Equal, so they must hash the same.
            // Normalise: treat -0.0 as +0.0 before hashing.
            Self::Float(v) => {
                let bits = if *v == 0.0 { 0u64 } else { v.to_bits() };
                bits.hash(state);
            }
            Self::Bool(v) => v.hash(state),
            Self::Char(v) => v.hash(state),
            Self::Bytes(b) => b.hash(state),
            Self::Null => {}
            Self::Undef => {}
        }
    }
}
