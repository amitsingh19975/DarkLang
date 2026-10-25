use smallvec::SmallVec;

use super::expr::AffineExprId;

/// `(d0, ..., dN)[s0, ..., sM] -> (e0, ..., eK)`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AffineMap {
    pub dims: u32,
    pub symbols: u32,
    pub results: SmallVec<[AffineExprId; 4]>,
}

/// `(d0, ..., dN)[s0, ..., sM] : (c0 >= 0, c1 == 0, ...)`
///
/// `eq_flags[i]` says constraint `i` is `== 0` (`true`) or `>= 0` (`false`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AffineSet {
    pub dims: u32,
    pub symbols: u32,
    pub constraints: SmallVec<[AffineExprId; 4]>,
    pub eq_flags: SmallVec<[bool; 4]>,
}
