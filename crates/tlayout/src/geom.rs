//! Cell-grid geometry. Integer cells only — no sub-cell positions.

/// A size in terminal cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Size {
    pub w: u16,
    pub h: u16,
}

impl Size {
    pub const fn new(w: u16, h: u16) -> Self {
        Self { w, h }
    }
}

/// A point in the cell grid (column, row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Point {
    pub x: u16,
    pub y: u16,
}

impl Point {
    pub const fn new(x: u16, y: u16) -> Self {
        Self { x, y }
    }
}

/// An axis-aligned rectangle of cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rect {
    pub origin: Point,
    pub size: Size,
}

impl Rect {
    pub const fn new(origin: Point, size: Size) -> Self {
        Self { origin, size }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctors_and_default() {
        assert_eq!(Size::new(3, 4), Size { w: 3, h: 4 });
        assert_eq!(Point::new(1, 2), Point { x: 1, y: 2 });
        assert_eq!(Size::default(), Size { w: 0, h: 0 });
        let r = Rect::new(Point::new(1, 1), Size::new(2, 2));
        assert_eq!(r.origin.x, 1);
        assert_eq!(r.size.w, 2);
    }
}
