// =============================================================================
// MARK: Constant values
// =============================================================================

#[derive(Debug, Clone, PartialEq, Default)]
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
    Null,
    #[default]
    Undef,
}
