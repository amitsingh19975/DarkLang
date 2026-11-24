//! Integer ranges: what an integer type that holds fewer values than its width allows is made of, and what that makes of `?T`, of packing and of the checks.
//!
//! An [`IntRange`] is `lo ..= hi` as bit patterns of a width, in the order the patterns count up and wrapping at the top: `lo` up to the largest pattern and on from
//! 0 up to `hi` when `lo > hi`. It is the same set as the range in the integer's own order (`Range(i32, 1, -1)`, from 1 up to the largest and on from the smallest to -1, is
//! the patterns `1 ..= 0xFFFFFFFF`: every value but 0), so the operations here work on patterns and need not know the sign. It is what `arith.assume_range` says.
//!
//! This is the front end's side of ranges, as plain functions the compiler's builders call (`within` is [`IntRange::intersect`], `niche_of` is [`IntRange::free`],
//! the sentinel of `?T` is [`optional_sentinel`], the width a packed field takes is [`packed_field`]):
//!
//! * [`IntRange::intersect`]: restricting a restricted type. The result must be one run.
//! * [`IntRange::free`]: the run of patterns a range leaves free, from the one after `hi`.
//! * [`optional_sentinel`]: where `?T` keeps its none without a tag: a type with a range uses the first free pattern after `hi`; a type with no range and a width that does
//!   not fill its storage (`u7`, `u24`, `u31`) uses the largest pattern of the storage; a full-width integer has none.
//! * [`packed_field`] and [`optional_packed_field`]: a field of a `packed` struct takes only the bits the range needs and holds `x - lo`; `?` of it keeps none in the pattern
//!   after the last value, or the all-ones pattern when the type had no range.

/// The patterns of an integer of `bits` bits that a type holds: `lo` up to `hi` (inclusive), wrapping when `lo > hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IntRange {
    pub bits: u32,
    pub lo: u128,
    pub hi: u128,
}

/// What can go wrong with a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeError {
    /// A width of 0 or more than 128 bits.
    Width,
    /// A bound that is not a value of the width, in either reading (`-129` or `256` for 8 bits).
    Bound,
    /// Two ranges that have no value in common.
    Empty,
    /// Two ranges whose common values are two separate runs (a type holds one run).
    NotOneRun,
}

impl std::fmt::Display for RangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RangeError::Width => "an integer of 1 to 128 bits",
            RangeError::Bound => "a bound that is a value of the width (signed or unsigned)",
            RangeError::Empty => "ranges that have a value in common",
            RangeError::NotOneRun => "ranges whose common values are one run",
        })
    }
}

/// The largest pattern of `bits` bits.
fn all_ones(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 }
}

/// The bits an integer of `bits` bits is stored in: whole bytes, a power of two of them (`layout_of`'s rule).
pub fn storage_bits(bits: u32) -> u32 {
    bits.div_ceil(8).next_power_of_two() * 8
}

impl IntRange {
    /// Every value of the width.
    pub fn full(bits: u32) -> IntRange {
        IntRange { bits, lo: 0, hi: all_ones(bits) }
    }

    /// `lo ..= hi` written as integers: each is read as an unsigned pattern, or as a signed value that is the same pattern (`-1` is the largest pattern). A range with
    /// `lo` above `hi` in the order of the integer's own sign wraps, which is the same cyclic run of patterns.
    pub fn new(bits: u32, lo: i128, hi: i128) -> Result<IntRange, RangeError> {
        if !(1..=128).contains(&bits) {
            return Err(RangeError::Width);
        }
        let pattern = |n: i128| -> Result<u128, RangeError> {
            if bits == 128 {
                return Ok(n as u128);
            }
            // a value of the width as unsigned (0 ..= 2^bits - 1) or as signed (-2^(bits-1) ..= 2^(bits-1) - 1)
            let (low, high) = (-(1i128 << (bits - 1)), (1i128 << bits) - 1);
            if n < low || n > high {
                return Err(RangeError::Bound);
            }
            Ok(n as u128 & all_ones(bits))
        };
        Ok(IntRange { bits, lo: pattern(lo)?, hi: pattern(hi)? })
    }

    fn mask(self) -> u128 {
        all_ones(self.bits)
    }

    /// How far above `lo` the pattern `x` is, counting up and wrapping.
    fn offset(self, x: u128) -> u128 {
        x.wrapping_sub(self.lo) & self.mask()
    }

    /// The length of the run less one: `hi` is this far above `lo`.
    fn span(self) -> u128 {
        self.offset(self.hi)
    }

    pub fn is_full(self) -> bool {
        self.span() == self.mask()
    }

    /// Whether the pattern `x` is one of the values.
    pub fn holds(self, x: u128) -> bool {
        x <= self.mask() && self.offset(x) <= self.span()
    }

    /// How many values (none for every value of 128 bits, which does not fit).
    pub fn count(self) -> Option<u128> {
        self.span().checked_add(1)
    }

    /// The values both ranges hold, which must be one run.
    pub fn intersect(self, other: IntRange) -> Result<IntRange, RangeError> {
        if self.bits != other.bits {
            return Err(RangeError::Width);
        }
        // every value of one: the other (its ends meet around the circle, which the frame below cuts)
        if self.is_full() {
            return Ok(other);
        }
        if other.is_full() {
            return Ok(self);
        }
        let (m, a_span) = (self.mask(), self.span());
        // `other`, seen from `self.lo`: it starts at `s` and runs `len` further, which may go past the top and on from 0
        let s = self.offset(other.lo);
        let len = other.span();
        // the pieces of `other` in that frame, as linear intervals of offsets in 0 ..= m
        let mut pieces: Vec<(u128, u128)> = Vec::new();
        match s.checked_add(len) {
            Some(end) if end <= m => pieces.push((s, end)),
            _ => {
                pieces.push((s, m));
                // the part that wrapped: from 0 up to `s + len - 2^bits`
                pieces.push((0, s.wrapping_add(len) & m));
            }
        }
        // the part of each that `self` holds (offsets 0 ..= a_span)
        let mut common: Vec<(u128, u128)> = pieces.into_iter().filter_map(|(a, b)| (a <= a_span).then(|| (a, b.min(a_span)))).collect();
        common.sort_unstable();
        // pieces that touch are one
        let mut merged: Vec<(u128, u128)> = Vec::new();
        for (a, b) in common {
            match merged.last_mut() {
                Some(last) if a <= last.1.saturating_add(1) => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        // (the ends of the frame are not one run: `self` is not every value, so it ends at `a_span` below the top)
        match merged[..] {
            [] => Err(RangeError::Empty),
            [(a, b)] => Ok(IntRange { bits: self.bits, lo: self.lo.wrapping_add(a) & m, hi: self.lo.wrapping_add(b) & m }),
            _ => Err(RangeError::NotOneRun),
        }
    }

    /// The patterns this range leaves free in a storage of `storage` bits (at least the width): the run that starts at the pattern after `hi`, and goes on up to the
    /// first value the range holds (the top of the storage and on from 0 if the range starts above 0). None when nothing is free.
    pub fn free(self, storage: u32) -> Option<Niche> {
        let storage = storage.max(self.bits);
        let m = all_ones(storage);
        let first = self.hi.wrapping_add(1) & m;
        // the values are patterns of the width; the storage's other patterns (above the width) are free too
        let free_start = |x: u128| x > self.mask() || !self.holds(x);
        if !free_start(first) {
            return None;
        }
        // the run goes up until the first pattern the range holds (`lo`), cyclically in the storage; a range that fills the width up to its top has no `lo` above
        let len = self.lo.wrapping_sub(first) & m;
        (len > 0).then_some(Niche { first, len })
    }
}

/// A run of free patterns: `len` of them from `first`, counting up (and wrapping at the top of the storage). `len` is 0 for none, and fits whenever the storage is under 128 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Niche {
    pub first: u128,
    pub len: u128,
}

/// Where `?T` keeps its none: the pattern, the storage it is in, and the free patterns left for another `?` (`??T`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sentinel {
    pub storage: u32,
    pub none: u128,
    pub rest: Option<Niche>,
}

/// The sentinel of `?T` for an integer of `bits` bits with `range` (None when the type has no range): a range uses the first free pattern after `hi`; with no range,
/// a width that does not fill its storage uses the largest pattern of the storage (all ones); a full-width integer, or a range with nothing free, has none (the
/// optional needs a tag of its own).
pub fn optional_sentinel(bits: u32, range: Option<IntRange>) -> Option<Sentinel> {
    let storage = storage_bits(bits);
    match range {
        Some(range) => {
            let run = range.free(storage)?;
            Some(Sentinel { storage, none: run.first, rest: (run.len > 1).then(|| Niche { first: run.first.wrapping_add(1) & all_ones(storage), len: run.len - 1 }) })
        }
        None => {
            if storage == bits {
                return None;
            }
            let run = IntRange::full(bits).free(storage)?;
            let last = run.first.wrapping_add(run.len - 1) & all_ones(storage);
            Some(Sentinel { storage, none: last, rest: (run.len > 1).then(|| Niche { first: run.first, len: run.len - 1 }) })
        }
    }
}

/// A field of a `packed` struct that holds a range: the bits it takes, and `offset`, what is taken off a value to store it (`x - lo`, so the first value is 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedField {
    pub bits: u32,
    pub offset: u128,
}

/// The bits needed for `n` different numbers `0 .. n` (at least 1: an integer type has no width 0).
fn bits_for(n: u128) -> u32 {
    if n <= 2 { 1 } else { 128 - (n - 1).leading_zeros() }
}

/// A packed field of the values of `range`: only the bits `count` needs (`Range(u32, 0, 100)` takes 7), holding `x - lo`.
pub fn packed_field(range: IntRange) -> PackedField {
    PackedField { bits: range.count().map_or(128, bits_for), offset: range.lo }
}

impl PackedField {
    /// The stored form of a value (a pattern of the type's width).
    pub fn encode(self, range: IntRange, x: u128) -> u128 {
        x.wrapping_sub(self.offset) & range.mask()
    }

    /// The value of a stored form.
    pub fn decode(self, range: IntRange, stored: u128) -> u128 {
        stored.wrapping_add(self.offset) & range.mask()
    }
}

/// A packed field of `?T`: the bits, the stored pattern of none, and the offset as for [`packed_field`]. With a range, none is the stored pattern after the last value, in the
/// bits the values and none need together (no tag bit unless the count fills the bits exactly, `Range(u32, 0, 127)` and its none take 8); with no range, the bits of the
/// integer plus the one it needs, and none is all ones.
pub fn optional_packed_field(bits: u32, range: Option<IntRange>) -> Option<(PackedField, u128)> {
    match range {
        Some(r) => {
            let n = r.count()?;
            let width = bits_for(n.checked_add(1)?);
            Some((PackedField { bits: width, offset: r.lo }, n))
        }
        None => {
            let width = bits.checked_add(1).filter(|w| *w <= 128)?;
            Some((PackedField { bits: width, offset: 0 }, all_ones(width)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every range of a width, as (lo, hi) patterns.
    fn all_ranges(bits: u32) -> impl Iterator<Item = IntRange> {
        let m = all_ones(bits);
        (0..=m).flat_map(move |lo| (0..=m).map(move |hi| IntRange { bits, lo, hi }))
    }

    fn set(r: IntRange) -> Vec<u128> {
        (0..=all_ones(r.bits)).filter(|&x| r.holds(x)).collect()
    }

    #[test]
    fn a_range_holds_a_run_that_wraps_when_lo_is_above_hi() {
        let nonzero = IntRange::new(8, 1, -1).unwrap();
        assert_eq!((nonzero.lo, nonzero.hi), (1, 255));
        assert!(!nonzero.holds(0) && nonzero.holds(1) && nonzero.holds(255));
        // -5 ..= 5 of an i8, as patterns: 251 up and on to 5
        let around = IntRange::new(8, -5, 5).unwrap();
        assert_eq!(set(around), [0, 1, 2, 3, 4, 5, 251, 252, 253, 254, 255]);
        assert_eq!(around.count(), Some(11));
        assert!(IntRange::full(8).is_full() && IntRange::new(8, 6, 5).unwrap().is_full());
        assert_eq!(IntRange::full(128).count(), None);
        assert_eq!(IntRange::new(8, 0, 256), Err(RangeError::Bound));
        assert_eq!(IntRange::new(8, -129, 0), Err(RangeError::Bound));
        assert_eq!(IntRange::new(0, 0, 0), Err(RangeError::Width));
    }

    #[test]
    fn restricting_matches_the_values_in_common_for_every_pair_of_small_ranges() {
        for bits in 1..=4 {
            for a in all_ranges(bits) {
                for b in all_ranges(bits) {
                    let common: Vec<u128> = set(a).into_iter().filter(|x| b.holds(*x)).collect();
                    match a.intersect(b) {
                        Ok(r) => assert_eq!(set(r), common, "{a:?} and {b:?}"),
                        Err(RangeError::Empty) => assert!(common.is_empty(), "{a:?} and {b:?}"),
                        Err(RangeError::NotOneRun) => {
                            // the common values are not one run of the circle
                            let runs = (0..=all_ones(bits)).filter(|&x| common.contains(&x) && !common.contains(&(x.wrapping_sub(1) & all_ones(bits)))).count();
                            assert!(runs > 1, "{a:?} and {b:?}: {common:?}");
                        }
                        Err(e) => panic!("{e:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn the_free_run_is_what_is_not_held_from_the_pattern_after_hi() {
        for bits in 1..=6u32 {
            for storage in [bits, storage_bits(bits)] {
                let m = all_ones(storage);
                for r in all_ranges(bits) {
                    match r.free(storage) {
                        None => {
                            // nothing is free after `hi`: the pattern after it is held (or the range is everything)
                            let after = r.hi.wrapping_add(1) & m;
                            assert!(r.holds(after) && after <= all_ones(bits), "{r:?}");
                        }
                        Some(n) => {
                            assert_eq!(n.first, r.hi.wrapping_add(1) & m);
                            for k in 0..n.len {
                                let x = n.first.wrapping_add(k) & m;
                                assert!(x > all_ones(bits) || !r.holds(x), "{r:?} {n:?} at {x}");
                            }
                            // the pattern after the run is held
                            let next = n.first.wrapping_add(n.len) & m;
                            assert!(next <= all_ones(bits) && r.holds(next), "{r:?} {n:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_sentinel_of_an_optional_follows_the_rule() {
        // a range: the first free pattern after hi
        let r = IntRange::new(32, 0, 100).unwrap();
        let s = optional_sentinel(32, Some(r)).unwrap();
        assert_eq!((s.storage, s.none), (32, 101));
        assert_eq!(s.rest.map(|n| n.first), Some(102));
        // non-zero: the pattern 0, and the next `?` has none left (everything else is held)
        let s = optional_sentinel(32, Some(IntRange::new(32, 1, -1).unwrap())).unwrap();
        assert_eq!((s.none, s.rest), (0, None));
        let s = optional_sentinel(32, Some(IntRange::new(32, 1, 0xFFFF_FFFF).unwrap())).unwrap();
        assert_eq!(s.none, 0);
        // a width that does not fill its storage and no range: all ones of the storage
        let s = optional_sentinel(31, None).unwrap();
        assert_eq!((s.storage, s.none), (32, 0xFFFF_FFFF));
        assert_eq!(s.rest, Some(Niche { first: 1 << 31, len: (1 << 31) - 1 }));
        let s = optional_sentinel(7, None).unwrap();
        assert_eq!((s.storage, s.none), (8, 255));
        let s = optional_sentinel(24, None).unwrap();
        assert_eq!((s.storage, s.none), (32, 0xFFFF_FFFF));
        // a full-width integer, or a range that fills its width, has none
        assert_eq!(optional_sentinel(32, None), None);
        assert_eq!(optional_sentinel(8, Some(IntRange::full(8))), None);
        // `bool` is `Range(u8, 0, 1)`: none at 2, and 253 more
        let s = optional_sentinel(8, Some(IntRange::new(8, 0, 1).unwrap())).unwrap();
        assert_eq!((s.none, s.rest), (2, Some(Niche { first: 3, len: 253 })));
    }

    #[test]
    fn the_sentinel_is_never_a_value_and_nests_without_meeting_one() {
        for bits in 1..=6u32 {
            for r in std::iter::once(None).chain(all_ranges(bits).map(Some)) {
                let Some(s) = optional_sentinel(bits, r) else { continue };
                let m = all_ones(s.storage);
                let held = |x: u128| match r {
                    Some(r) => x <= all_ones(bits) && r.holds(x),
                    None => x <= all_ones(bits),
                };
                assert!(!held(s.none) && s.none <= m, "{bits} {r:?}: none {}", s.none);
                if let Some(n) = s.rest {
                    for k in 0..n.len {
                        let x = n.first.wrapping_add(k) & m;
                        assert!(!held(x) && x != s.none, "{bits} {r:?}: rest {x}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_packed_field_takes_the_bits_the_range_needs() {
        let r = IntRange::new(32, 0, 100).unwrap();
        let f = packed_field(r);
        assert_eq!((f.bits, f.offset), (7, 0));
        let r = IntRange::new(32, 1000, 1100).unwrap();
        let f = packed_field(r);
        assert_eq!((f.bits, f.offset), (7, 1000));
        assert_eq!((f.encode(r, 1000), f.encode(r, 1100)), (0, 100));
        assert_eq!(f.decode(r, f.encode(r, 1042)), 1042);
        // one value takes one bit (a field has no width 0), a power of two exactly its bits
        assert_eq!(packed_field(IntRange::new(8, 5, 5).unwrap()).bits, 1);
        assert_eq!(packed_field(IntRange::new(8, 0, 15).unwrap()).bits, 4);
        assert_eq!(packed_field(IntRange::new(8, 0, 16).unwrap()).bits, 5);
        assert_eq!(packed_field(IntRange::full(32)).bits, 32);
        // the encoding round-trips for every value of every small range, wrapping ones too
        for bits in 1..=5 {
            for r in all_ranges(bits) {
                let f = packed_field(r);
                for x in set(r) {
                    let stored = f.encode(r, x);
                    assert!(stored < (1u128 << f.bits), "{r:?} {x}");
                    assert_eq!(f.decode(r, stored), x, "{r:?} {x}");
                }
            }
        }
    }

    #[test]
    fn an_optional_in_a_packed_field_keeps_none_after_the_last_value() {
        // 0 ..= 100 is 101 values: with none 102 numbers, 7 bits, none stored as 101
        let (f, none) = optional_packed_field(32, Some(IntRange::new(32, 0, 100).unwrap())).unwrap();
        assert_eq!((f.bits, none), (7, 101));
        // 0 ..= 127 fills 7 bits: none needs an 8th
        let (f, none) = optional_packed_field(32, Some(IntRange::new(32, 0, 127).unwrap())).unwrap();
        assert_eq!((f.bits, none), (8, 128));
        // no range: the bits of the integer and one more, none all ones
        let (f, none) = optional_packed_field(31, None).unwrap();
        assert_eq!((f.bits, none), (32, 0xFFFF_FFFF));
        for bits in 1..=5 {
            for r in all_ranges(bits) {
                let Some((f, none)) = optional_packed_field(bits, Some(r)) else { continue };
                for x in set(r) {
                    assert_ne!(f.encode(r, x), none, "{r:?} {x}");
                }
                assert!(none < (1u128 << f.bits), "{r:?}");
            }
        }
    }
}
