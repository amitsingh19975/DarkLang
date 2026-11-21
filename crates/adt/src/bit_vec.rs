#[derive(Clone)]
pub struct BitVector {
    bits: Vec<u64>,
    len: usize, // logical length in bits
}

const BITS: usize = u64::BITS as usize;

#[inline(always)]
fn word(idx: usize) -> usize {
    idx / BITS
}
#[inline(always)]
fn mask(idx: usize) -> u64 {
    1u64 << (idx % BITS)
}
#[inline(always)]
fn words_for(n: usize) -> usize {
    n.div_ceil(BITS)
}

impl BitVector {
    pub fn new() -> Self {
        Self {
            bits: vec![],
            len: 0,
        }
    }

    pub fn with_size(size: usize) -> Self {
        Self {
            bits: vec![0; words_for(size)],
            len: size,
        }
    }

    pub fn with_size_set(size: usize) -> Self {
        let mut res = Self::with_size(size);
        res.set_all();
        res
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn resize(&mut self, new_len: usize) {
        let new_words = words_for(new_len);
        self.bits.resize(new_words, 0);
        let old_len = self.len;
        self.len = new_len;
        if new_len < old_len {
            self.clear_unused_bits();
        }
    }

    pub fn reserve(&mut self, size: usize) {
        let needed = words_for(size);
        if needed > self.bits.len() {
            self.bits.reserve(needed - self.bits.len());
        }
    }

    #[inline]
    pub fn test(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len, "index {idx} out of range {}", self.len);
        self.bits[word(idx)] & mask(idx) != 0
    }

    /// Tests bit `idx`, returning `false` if `idx >= self.len()`.
    #[inline]
    pub fn test_or_false(&self, idx: usize) -> bool {
        idx < self.len && (self.bits[word(idx)] & mask(idx) != 0)
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len, "index {idx} out of range {}", self.len);
        self.bits[word(idx)] |= mask(idx);
    }

    /// Sets bit `idx`, growing the bit vector if needed.
    /// Returns `true` if the bit was previously unset.
    #[inline]
    pub fn set_growing(&mut self, idx: usize) -> bool {
        if idx >= self.len {
            let new_words = words_for(idx + 1);
            if new_words > self.bits.len() {
                self.bits.resize(new_words, 0);
            }
            self.len = idx + 1;
        }
        let w = &mut self.bits[word(idx)];
        let m = mask(idx);
        let was_unset = *w & m == 0;
        *w |= m;
        was_unset
    }

    #[inline]
    pub fn reset(&mut self, idx: usize) {
        debug_assert!(idx < self.len, "index {idx} out of range {}", self.len);
        self.bits[word(idx)] &= !mask(idx);
    }

    /// Clears bit `idx` if it is within bounds. Returns `true` if it was set.
    #[inline]
    pub fn reset_if_set(&mut self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        let w = &mut self.bits[word(idx)];
        let m = mask(idx);
        let was_set = *w & m != 0;
        *w &= !m;
        was_set
    }

    #[inline]
    pub fn flip(&mut self, idx: usize) {
        debug_assert!(idx < self.len, "index {idx} out of range {}", self.len);
        self.bits[word(idx)] ^= mask(idx);
    }

    pub fn set_all(&mut self) {
        for w in &mut self.bits {
            *w = !0u64;
        }
        self.clear_unused_bits();
    }

    pub fn reset_all(&mut self) {
        for w in &mut self.bits {
            *w = 0;
        }
    }

    pub fn flip_all(&mut self) {
        for w in &mut self.bits {
            *w = !*w;
        }
        self.clear_unused_bits();
    }

    pub fn any(&self) -> bool {
        self.bits.iter().any(|&w| w != 0)
    }

    pub fn none(&self) -> bool {
        !self.any()
    }

    pub fn all(&self) -> bool {
        let full_words = self.len / BITS;
        // All complete words must be all-ones.
        if self.bits[..full_words].iter().any(|&w| w != !0u64) {
            return false;
        }
        // The last partial word (if any) must have the right bits set.
        let rem = self.len % BITS;
        if rem != 0 {
            let last_mask = (1u64 << rem) - 1;
            return self.bits[full_words] & last_mask == last_mask;
        }
        true
    }

    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn find_first(&self) -> Option<usize> {
        for (wi, &w) in self.bits.iter().enumerate() {
            if w != 0 {
                let bit = wi * BITS + w.trailing_zeros() as usize;
                return if bit < self.len { Some(bit) } else { None };
            }
        }
        None
    }

    pub fn find_last(&self) -> Option<usize> {
        for (wi, &w) in self.bits.iter().enumerate().rev() {
            if w != 0 {
                let bit = wi * BITS + (BITS - 1 - w.leading_zeros() as usize);
                return if bit < self.len { Some(bit) } else { None };
            }
        }
        None
    }

    pub fn find_next(&self, prev: usize) -> Option<usize> {
        let start = prev + 1;
        if start >= self.len {
            return None;
        }
        let wi = word(start);
        // Mask off bits at or before `prev` in the first word.
        let first_word = self.bits[wi] & (!0u64 << (start % BITS));
        if first_word != 0 {
            let bit = wi * BITS + first_word.trailing_zeros() as usize;
            if bit < self.len {
                return Some(bit);
            }
        }
        for (i, &w) in self.bits[wi + 1..].iter().enumerate() {
            if w != 0 {
                let bit = (wi + 1 + i) * BITS + w.trailing_zeros() as usize;
                if bit < self.len {
                    return Some(bit);
                }
            }
        }
        None
    }

    pub fn or_assign(&mut self, rhs: &Self) {
        self.extend_to(rhs.len);
        for (a, &b) in self.bits.iter_mut().zip(rhs.bits.iter()) {
            *a |= b;
        }
    }

    pub fn and_assign(&mut self, rhs: &Self) {
        let min_words = self.bits.len().min(rhs.bits.len());
        for (a, &b) in self.bits[..min_words].iter_mut().zip(rhs.bits.iter()) {
            *a &= b;
        }
        // Words beyond rhs are zeroed (and-with-zero).
        for w in &mut self.bits[min_words..] {
            *w = 0;
        }
    }

    pub fn xor_assign(&mut self, rhs: &Self) {
        self.extend_to(rhs.len);
        for (a, &b) in self.bits.iter_mut().zip(rhs.bits.iter()) {
            *a ^= b;
        }
    }

    pub fn difference_assign(&mut self, rhs: &Self) {
        let min_words = self.bits.len().min(rhs.bits.len());
        for (a, &b) in self.bits[..min_words].iter_mut().zip(rhs.bits.iter()) {
            *a &= !b;
        }
    }

    pub fn disjoint(&self, rhs: &Self) -> bool {
        let min_words = self.bits.len().min(rhs.bits.len());
        self.bits[..min_words]
            .iter()
            .zip(rhs.bits.iter())
            .all(|(&a, &b)| a & b == 0)
    }

    pub fn is_superset_of(&self, rhs: &Self) -> bool {
        let min_words = self.bits.len().min(rhs.bits.len());
        // All bits in rhs within common range must be covered.
        if !self.bits[..min_words]
            .iter()
            .zip(rhs.bits.iter())
            .all(|(&a, &b)| a & b == b)
        {
            return false;
        }
        // rhs must have no bits set beyond self's range.
        rhs.bits[min_words..].iter().all(|&w| w == 0)
    }

    pub fn iter_set(&self) -> SetBitsIter<'_> {
        SetBitsIter {
            bv: self,
            next: self.find_first(),
        }
    }

    fn clear_unused_bits(&mut self) {
        let rem = self.len % BITS;
        if rem != 0 {
            if let Some(last) = self.bits.last_mut() {
                *last &= (1u64 << rem) - 1;
            }
        }
    }

    fn extend_to(&mut self, new_len: usize) {
        if new_len > self.len {
            self.resize(new_len);
        }
    }
}

use std::ops::{BitAnd, BitOr, BitXor, Sub};
use std::ops::{BitAndAssign, BitOrAssign, BitXorAssign, SubAssign};

impl BitOrAssign<&BitVector> for BitVector {
    fn bitor_assign(&mut self, rhs: &BitVector) {
        self.or_assign(rhs);
    }
}
impl BitAndAssign<&BitVector> for BitVector {
    fn bitand_assign(&mut self, rhs: &BitVector) {
        self.and_assign(rhs);
    }
}
impl BitXorAssign<&BitVector> for BitVector {
    fn bitxor_assign(&mut self, rhs: &BitVector) {
        self.xor_assign(rhs);
    }
}
/// `self -= rhs`  ≡  `self.difference_assign(rhs)`  ≡  LLVM `reset(rhs)`.
impl SubAssign<&BitVector> for BitVector {
    fn sub_assign(&mut self, rhs: &BitVector) {
        self.difference_assign(rhs);
    }
}

impl BitOr for BitVector {
    type Output = Self;
    fn bitor(mut self, rhs: Self) -> Self {
        self |= &rhs;
        self
    }
}
impl BitAnd for BitVector {
    type Output = Self;
    fn bitand(mut self, rhs: Self) -> Self {
        self &= &rhs;
        self
    }
}
impl BitXor for BitVector {
    type Output = Self;
    fn bitxor(mut self, rhs: Self) -> Self {
        self ^= &rhs;
        self
    }
}
impl Sub for BitVector {
    type Output = Self;
    fn sub(mut self, rhs: Self) -> Self {
        self -= &rhs;
        self
    }
}

impl PartialEq for BitVector {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        self.bits == other.bits
    }
}
impl Eq for BitVector {}

impl std::fmt::Debug for BitVector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BitVector({}) {{ ", self.len)?;
        for i in 0..self.len {
            write!(f, "{}", if self.test(i) { '1' } else { '0' })?;
        }
        write!(f, " }}")
    }
}

pub struct SetBitsIter<'a> {
    bv: &'a BitVector,
    next: Option<usize>,
}

impl<'a> Iterator for SetBitsIter<'a> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let cur = self.next?;
        self.next = self.bv.find_next(cur);
        Some(cur)
    }
}

impl Default for BitVector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_test_reset() {
        let mut bv = BitVector::with_size(64);
        bv.set(0);
        bv.set(63);
        assert!(bv.test(0));
        assert!(bv.test(63));
        assert!(!bv.test(32));
        bv.reset(0);
        assert!(!bv.test(0));
    }

    #[test]
    fn set_all_all_none_any() {
        let mut bv = BitVector::with_size(10);
        assert!(bv.none());
        assert!(!bv.any());
        bv.set_all();
        assert!(bv.all());
        assert!(bv.any());
        assert!(!bv.none());
    }

    #[test]
    fn count() {
        let mut bv = BitVector::with_size(128);
        bv.set(1);
        bv.set(7);
        bv.set(64);
        bv.set(127);
        assert_eq!(bv.count(), 4);
    }

    #[test]
    fn find_first_last_next() {
        let mut bv = BitVector::with_size(200);
        assert_eq!(bv.find_first(), None);
        bv.set(5);
        bv.set(66);
        bv.set(199);
        assert_eq!(bv.find_first(), Some(5));
        assert_eq!(bv.find_last(), Some(199));
        assert_eq!(bv.find_next(5), Some(66));
        assert_eq!(bv.find_next(66), Some(199));
        assert_eq!(bv.find_next(199), None);
    }

    #[test]
    fn iter_set() {
        let mut bv = BitVector::with_size(100);
        let expected = [0, 3, 63, 64, 99];
        for &i in &expected {
            bv.set(i);
        }
        let got: Vec<usize> = bv.iter_set().collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn or_and_xor_sub() {
        let mut a = BitVector::with_size(8);
        let mut b = BitVector::with_size(8);
        a.set(0);
        a.set(1);
        a.set(2);
        b.set(1);
        b.set(2);
        b.set(3);

        let union = a.clone() | b.clone();
        assert_eq!(union.iter_set().collect::<Vec<_>>(), [0, 1, 2, 3]);

        let inter = a.clone() & b.clone();
        assert_eq!(inter.iter_set().collect::<Vec<_>>(), [1, 2]);

        let xor = a.clone() ^ b.clone();
        assert_eq!(xor.iter_set().collect::<Vec<_>>(), [0, 3]);

        let diff = a.clone() - b.clone(); // a &= !b
        assert_eq!(diff.iter_set().collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn disjoint_superset() {
        let mut a = BitVector::with_size(8);
        let mut b = BitVector::with_size(8);
        a.set(0);
        a.set(1);
        b.set(2);
        b.set(3);
        assert!(a.disjoint(&b));

        a.set(2);
        assert!(!a.disjoint(&b));
        assert!(!a.is_superset_of(&b)); // b has bit 3, a doesn't
        a.set(3);
        assert!(a.is_superset_of(&b));
    }

    #[test]
    fn resize_clears_new_bits() {
        let mut bv = BitVector::with_size(10);
        bv.set_all();
        bv.resize(5);
        assert_eq!(bv.count(), 5);
        bv.resize(10);
        assert_eq!(bv.count(), 5); // new bits start cleared
    }

    #[test]
    fn flip() {
        let mut bv = BitVector::with_size(4);
        bv.set_all();
        bv.flip_all();
        assert!(bv.none());
        bv.flip(2);
        assert!(bv.test(2));
        assert!(!bv.test(0));
    }

    #[test]
    fn partial_word_boundary() {
        // Regression: a 65-bit vector has one bit in its second word.
        let mut bv = BitVector::with_size(65);
        bv.set(64);
        assert_eq!(bv.count(), 1);
        bv.set_all();
        assert_eq!(bv.count(), 65);
        bv.flip_all();
        assert!(bv.none());
    }

    #[test]
    fn eq() {
        let mut a = BitVector::with_size(8);
        let mut b = BitVector::with_size(8);
        assert_eq!(a, b);
        a.set(3);
        assert_ne!(a, b);
        b.set(3);
        assert_eq!(a, b);
    }
}
