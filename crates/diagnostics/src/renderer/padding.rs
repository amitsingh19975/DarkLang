use super::{bbox::BBox, point::Point};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct PaddingValue {
    top: u16,
    right: u16,
    bottom: u16,
    left: u16,
}

impl PaddingValue {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn all(value: usize) -> Self {
        let v = value as u16;
        Self {
            top: v,
            right: v,
            bottom: v,
            left: v,
        }
    }

    pub(super) fn axes(vertical: usize, horizontal: usize) -> Self {
        Self {
            top: vertical as u16,
            bottom: vertical as u16,
            left: horizontal as u16,
            right: horizontal as u16,
        }
    }

    pub(super) fn sides(top: usize, right: usize, bottom: usize, left: usize) -> Self {
        Self {
            top: top as u16,
            right: right as u16,
            bottom: bottom as u16,
            left: left as u16,
        }
    }

    pub(super) fn with_top(mut self, top: usize) -> Self {
        self.top = top as u16;
        self
    }

    pub(super) fn with_right(mut self, right: usize) -> Self {
        self.right = right as u16;
        self
    }

    pub(super) fn with_bottom(mut self, bottom: usize) -> Self {
        self.bottom = bottom as u16;
        self
    }

    pub(super) fn with_left(mut self, left: usize) -> Self {
        self.left = left as u16;
        self
    }

    pub(super) fn top(&self) -> usize {
        self.top as usize
    }
    pub(super) fn right(&self) -> usize {
        self.right as usize
    }
    pub(super) fn bottom(&self) -> usize {
        self.bottom as usize
    }
    pub(super) fn left(&self) -> usize {
        self.left as usize
    }

    pub(super) fn horizontal(&self) -> usize {
        self.left as usize + self.right as usize
    }
    pub(super) fn vertical(&self) -> usize {
        self.top as usize + self.bottom as usize
    }
}

impl BBox {
    pub(super) fn pad(self, p: PaddingValue) -> BBox {
        let min = Point::new(self.min.x() + p.left(), self.min.y() + p.top());
        let max = Point::new(
            self.max.x().saturating_sub(p.right()),
            self.max.y().saturating_sub(p.bottom()),
        );
        BBox::new(
            min,
            // Ensure max never goes below min after padding
            Point::new(max.x().max(min.x()), max.y().max(min.y())),
        )
    }

    pub(super) fn unpad(self, p: PaddingValue) -> BBox {
        let min = Point::new(
            self.min.x().saturating_sub(p.left()),
            self.min.y().saturating_sub(p.top()),
        );
        let max = Point::new(
            self.max.x().saturating_add(p.right()),
            self.max.y().saturating_add(p.bottom()),
        );
        BBox::new(min, Point::new(max.x().max(min.x()), max.y().max(min.y())))
    }
}
