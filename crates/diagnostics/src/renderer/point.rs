use std::ops::{Add, AddAssign, Sub, SubAssign};

/// A 2D point in terminal space (column, row)
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Point {
    x: u16,
    y: u16,
}

impl Point {
    pub(super) const MAX: usize = u16::MAX as usize;
    pub(super) const ZERO: Point = Point::new(0, 0);

    /// Create a new point at (x, y)
    pub(super) const fn new(x: usize, y: usize) -> Self {
        Self {
            x: x as u16,
            y: y as u16,
        }
    }

    /// Create a point at origin (0, 0)
    pub(super) fn origin() -> Self {
        Self { x: 0, y: 0 }
    }

    /// Get x coordinate (column)
    pub(super) fn x(self) -> usize {
        self.x as usize
    }

    /// Get y coordinate (row)
    pub(super) fn y(self) -> usize {
        self.y as usize
    }

    /// Get raw x as u16
    pub(super) fn x_u16(self) -> u16 {
        self.x
    }

    /// Get raw y as u16
    pub(super) fn y_u16(self) -> u16 {
        self.y
    }

    /// Set x coordinate
    pub(super) fn set_x(&mut self, x: usize) {
        self.x = x as u16;
    }

    /// Set y coordinate
    pub(super) fn set_y(&mut self, y: usize) {
        self.y = y as u16;
    }

    /// Create a new point with updated x
    pub(super) fn with_x(mut self, x: usize) -> Self {
        self.x = x as u16;
        self
    }

    /// Create a new point with updated y
    pub(super) fn with_y(mut self, y: usize) -> Self {
        self.y = y as u16;
        self
    }

    /// Move point right by dx
    pub(super) fn right(self, dx: usize) -> Self {
        Self {
            x: self.x.saturating_add(dx as u16),
            y: self.y,
        }
    }

    /// Move point left by dx
    pub(super) fn left(self, dx: usize) -> Self {
        Self {
            x: self.x.saturating_sub(dx as u16),
            y: self.y,
        }
    }

    /// Move point down by dy
    pub(super) fn down(self, dy: usize) -> Self {
        Self {
            x: self.x,
            y: self.y.saturating_add(dy as u16),
        }
    }

    /// Move point up by dy
    pub(super) fn up(self, dy: usize) -> Self {
        Self {
            x: self.x,
            y: self.y.saturating_sub(dy as u16),
        }
    }

    /// Move point by offset (dx, dy)
    pub(super) fn offset(self, dx: isize, dy: isize) -> Self {
        let x = if dx >= 0 {
            self.x.saturating_add(dx as u16)
        } else {
            self.x.saturating_sub(dx.unsigned_abs() as u16)
        };
        let y = if dy >= 0 {
            self.y.saturating_add(dy as u16)
        } else {
            self.y.saturating_sub(dy.unsigned_abs() as u16)
        };
        Self { x, y }
    }

    /// Check if point is within bounds (exclusive end)
    pub(super) fn in_bounds(self, width: usize, height: usize) -> bool {
        self.x() < width && self.y() < height
    }

    /// Clamp point to bounds (exclusive end)
    pub(super) fn clamp(self, width: usize, height: usize) -> Self {
        Self {
            x: self.x.min(width.saturating_sub(1) as u16),
            y: self.y.min(height.saturating_sub(1) as u16),
        }
    }

    /// Manhattan distance to another point
    pub(super) fn manhattan_distance(self, other: Point) -> usize {
        let dx = (self.x as isize - other.x as isize).unsigned_abs();
        let dy = (self.y as isize - other.y as isize).unsigned_abs();
        dx + dy
    }

    /// Euclidean distance squared (avoids sqrt for performance)
    pub(super) fn distance_squared(self, other: Point) -> usize {
        let dx = (self.x as isize - other.x as isize).unsigned_abs();
        let dy = (self.y as isize - other.y as isize).unsigned_abs();
        dx * dx + dy * dy
    }

    /// Convert to tuple (x, y)
    pub(super) fn to_tuple(self) -> (usize, usize) {
        (self.x(), self.y())
    }

    /// Convert to tuple (col, row) - alias for clarity
    pub(super) fn col_row(self) -> (usize, usize) {
        (self.x(), self.y())
    }
}

// ============================================================================
// Arithmetic trait implementations
// ============================================================================

impl Add for Point {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            x: self.x.saturating_add(other.x),
            y: self.y.saturating_add(other.y),
        }
    }
}

impl AddAssign for Point {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Point {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self {
            x: self.x.saturating_sub(other.x),
            y: self.y.saturating_sub(other.y),
        }
    }
}

impl SubAssign for Point {
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

// ============================================================================
// Conversion implementations
// ============================================================================

impl From<(usize, usize)> for Point {
    fn from((x, y): (usize, usize)) -> Self {
        Self::new(x, y)
    }
}

impl From<(u16, u16)> for Point {
    fn from((x, y): (u16, u16)) -> Self {
        Self { x, y }
    }
}

impl From<Point> for (usize, usize) {
    fn from(p: Point) -> Self {
        p.to_tuple()
    }
}

impl From<Point> for (u16, u16) {
    fn from(p: Point) -> Self {
        (p.x, p.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let p = Point::new(10, 20);
        assert_eq!(p.x(), 10);
        assert_eq!(p.y(), 20);
    }

    #[test]
    fn test_origin() {
        let p = Point::origin();
        assert_eq!(p.x(), 0);
        assert_eq!(p.y(), 0);
    }

    #[test]
    fn test_movement() {
        let p = Point::new(5, 5);

        assert_eq!(p.right(2), Point::new(7, 5));
        assert_eq!(p.left(2), Point::new(3, 5));
        assert_eq!(p.down(2), Point::new(5, 7));
        assert_eq!(p.up(2), Point::new(5, 3));
    }

    #[test]
    fn test_saturating() {
        let p = Point::new(0, 0);

        // Should not underflow
        assert_eq!(p.left(10), Point::new(0, 0));
        assert_eq!(p.up(10), Point::new(0, 0));

        // Should not overflow u16
        let p2 = Point::new(65535, 65535);
        assert_eq!(p2.right(10), Point::new(65535, 65535));
        assert_eq!(p2.down(10), Point::new(65535, 65535));
    }

    #[test]
    fn test_offset() {
        let p = Point::new(10, 10);

        assert_eq!(p.offset(5, 3), Point::new(15, 13));
        assert_eq!(p.offset(-5, -3), Point::new(5, 7));
        assert_eq!(p.offset(-20, -20), Point::new(0, 0)); // Saturating
    }

    #[test]
    fn test_arithmetic() {
        let p1 = Point::new(10, 20);
        let p2 = Point::new(5, 10);

        assert_eq!(p1 + p2, Point::new(15, 30));
        assert_eq!(p1 - p2, Point::new(5, 10));

        let mut p3 = Point::new(10, 10);
        p3 += Point::new(5, 5);
        assert_eq!(p3, Point::new(15, 15));

        p3 -= Point::new(3, 3);
        assert_eq!(p3, Point::new(12, 12));
    }

    #[test]
    fn test_in_bounds() {
        let p = Point::new(5, 5);

        assert!(p.in_bounds(10, 10));
        assert!(!p.in_bounds(5, 5)); // Exclusive end
        assert!(!p.in_bounds(5, 10));
        assert!(!p.in_bounds(10, 5));
    }

    #[test]
    fn test_clamp() {
        let p = Point::new(100, 100);

        let clamped = p.clamp(80, 50);
        assert_eq!(clamped, Point::new(79, 49));

        let p2 = Point::new(5, 5);
        assert_eq!(p2.clamp(80, 50), Point::new(5, 5));
    }

    #[test]
    fn test_manhattan_distance() {
        let p1 = Point::new(0, 0);
        let p2 = Point::new(3, 4);

        assert_eq!(p1.manhattan_distance(p2), 7);
        assert_eq!(p2.manhattan_distance(p1), 7);
    }

    #[test]
    fn test_distance_squared() {
        let p1 = Point::new(0, 0);
        let p2 = Point::new(3, 4);

        // 3^2 + 4^2 = 9 + 16 = 25
        assert_eq!(p1.distance_squared(p2), 25);
    }

    #[test]
    fn test_conversions() {
        let p = Point::new(10, 20);

        assert_eq!(p.to_tuple(), (10, 20));
        assert_eq!(p.col_row(), (10, 20));

        let p2: Point = (15u16, 25u16).into();
        assert_eq!(p2, Point::new(15, 25));

        let tuple: (usize, usize) = p.into();
        assert_eq!(tuple, (10, 20));
    }

    #[test]
    fn test_with_methods() {
        let p = Point::new(10, 20);

        assert_eq!(p.with_x(15), Point::new(15, 20));
        assert_eq!(p.with_y(25), Point::new(10, 25));
    }
}
