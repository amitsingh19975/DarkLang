use std::ops::Range;

/// Expected range in character len
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Span {
    start: u32,
    end: u32,
}

impl Span {
    #[inline]
    pub fn new(start: usize, end: usize) -> Self {
        Self {
            start: start.min(end) as u32,
            end: end.max(start) as u32,
        }
    }

    #[inline]
    pub fn new_u32(start: u32, end: u32) -> Self {
        Self {
            start: start.min(end),
            end: end.max(start),
        }
    }

    #[inline]
    pub fn from_size(start: usize, size: usize) -> Self {
        Self::new(start, start + size)
    }

    #[inline]
    pub fn from_size_u32(start: u32, size: u32) -> Self {
        Self::new_u32(start, start + size)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.end() - self.start()
    }

    #[inline]
    pub fn start(&self) -> usize {
        self.start as usize
    }

    #[inline]
    pub fn start_u32(&self) -> u32 {
        self.start
    }

    #[inline]
    pub fn end(&self) -> usize {
        self.end as usize
    }

    #[inline]
    pub fn end_u32(&self) -> u32 {
        self.end
    }

    pub fn intersects(&self, other: &Span) -> bool {
        // Case 1:
        // |-------------|
        //          |--------|
        //
        // Case 2:
        //          |-------------|
        // |----------|
        //
        // Case 3:
        // |---------------|
        //   |----------|

        let mut lhs = self;
        let mut rhs = other;

        if lhs.start() > rhs.start() {
            std::mem::swap(&mut lhs, &mut rhs);
        }

        return lhs.end() > rhs.start();
    }

    pub fn contains(&self, other: &Span) -> bool {
        // |---------------|
        //    |---------|
        return self.start() <= other.start() && other.end() <= self.end();
    }

    pub fn as_range(&self) -> Range<usize> {
        self.start()..self.end()
    }

    pub fn to_relative(&self, start: usize) -> Span {
        if self.is_empty() {
            return Self::default();
        }
        let rel_start = self.start().saturating_sub(start);
        let rel_end = self.end().saturating_sub(start);
        Self::new(rel_start, rel_end)
    }

    pub fn resolve_relative(&self, start: usize) -> Span {
        Self::from_size(start + self.start(), self.size())
    }
}

impl From<Span> for Range<usize> {
    fn from(value: Span) -> Self {
        value.start()..value.end()
    }
}
