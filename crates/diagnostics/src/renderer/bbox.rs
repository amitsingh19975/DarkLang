use super::point::Point;

/// Axis-aligned bounding box defined by top-left and bottom-right points
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct BBox {
    pub(super) min: Point, // Top-left corner (inclusive)
    pub(super) max: Point, // Bottom-right corner (exclusive)
}

impl BBox {
    /// Create a new bounding box from top-left and bottom-right points
    ///
    /// Note: br is exclusive (one past the last valid point)
    pub(super) fn new(min: Point, max: Point) -> Self {
        Self {
            min: Point::new(min.x().min(max.x()), min.y().min(max.y())),
            max: Point::new(min.x().max(max.x()), min.y().max(max.y())),
        }
    }

    /// Create a bounding box from coordinates
    ///
    /// (x1, y1) is top-left (inclusive), (x2, y2) is bottom-right (exclusive)
    pub(super) fn from_coords(x1: usize, y1: usize, x2: usize, y2: usize) -> Self {
        Self::new(Point::new(x1, y1), Point::new(x2, y2))
    }

    /// Create a bounding box from top-left point and dimensions
    pub(super) fn from_point_and_size(tl: Point, width: usize, height: usize) -> Self {
        Self::new(tl, Point::new(tl.x() + width, tl.y() + height))
    }

    /// Create a bounding box from origin with width and height
    pub(super) fn from_size(width: usize, height: usize) -> Self {
        Self {
            min: Point::origin(),
            max: Point::new(width, height),
        }
    }

    /// Get top-left corner (inclusive)
    pub(super) fn top_left(self) -> Point {
        self.min
    }

    /// Get bottom-right corner (exclusive)
    pub(super) fn bottom_right(self) -> Point {
        self.max
    }

    /// Get top-right corner
    pub(super) fn top_right(self) -> Point {
        Point::new(self.max.x().saturating_sub(1), self.min.y())
    }

    /// Get bottom-left corner
    pub(super) fn bottom_left(self) -> Point {
        Point::new(self.min.x(), self.max.y().saturating_sub(1))
    }

    /// Get width of bounding box
    pub(super) fn width(self) -> usize {
        self.max.x().saturating_sub(self.min.x())
    }

    /// Get height of bounding box
    pub(super) fn height(self) -> usize {
        self.max.y().saturating_sub(self.min.y())
    }

    /// Get dimensions as (width, height)
    pub(super) fn size(self) -> (usize, usize) {
        (self.width(), self.height())
    }

    /// Get area of bounding box
    pub(super) fn area(self) -> usize {
        self.width() * self.height()
    }

    /// Get center point of bounding box
    pub(super) fn center(self) -> Point {
        Point::new(
            self.min.x() + self.width() / 2,
            self.min.y() + self.height() / 2,
        )
    }

    /// Check if bounding box is empty (zero area)
    pub(super) fn is_empty(self) -> bool {
        self.width() == 0 || self.height() == 0
    }

    /// Check if bounding box is valid (br >= tl)
    pub(super) fn is_valid(self) -> bool {
        self.max.x() >= self.min.x() && self.max.y() >= self.min.y()
    }

    /// Check if point is contained within bounding box
    pub(super) fn contains_point(self, p: Point) -> bool {
        p.x() >= self.min.x()
            && p.x() < self.max.x()
            && p.y() >= self.min.y()
            && p.y() < self.max.y()
    }

    /// Check if another bounding box is completely contained within this one
    pub(super) fn contains_bbox(self, other: BBox) -> bool {
        self.contains_point(other.min)
            && other.max.x() <= self.max.x()
            && other.max.y() <= self.max.y()
    }

    /// Check if this bounding box intersects with another
    pub(super) fn intersects(self, other: BBox) -> bool {
        self.min.x() < other.max.x()
            && self.max.x() > other.min.x()
            && self.min.y() < other.max.y()
            && self.max.y() > other.min.y()
    }

    /// Get the intersection of two bounding boxes
    ///
    /// Returns None if they don't intersect
    pub(super) fn intersection(self, other: BBox) -> Option<BBox> {
        if !self.intersects(other) {
            return None;
        }

        let tl = Point::new(
            self.min.x().max(other.min.x()),
            self.min.y().max(other.min.y()),
        );
        let br = Point::new(
            self.max.x().min(other.max.x()),
            self.max.y().min(other.max.y()),
        );

        Some(BBox::new(tl, br))
    }

    /// Get the union of two bounding boxes (smallest box containing both)
    pub(super) fn union(self, other: BBox) -> BBox {
        let tl = Point::new(
            self.min.x().min(other.min.x()),
            self.min.y().min(other.min.y()),
        );
        let br = Point::new(
            self.max.x().max(other.max.x()),
            self.max.y().max(other.max.y()),
        );

        BBox::new(tl, br)
    }

    /// Expand bounding box by amount in all directions
    pub(super) fn expand(self, amount: usize) -> BBox {
        BBox::new(
            Point::new(
                self.min.x().saturating_sub(amount),
                self.min.y().saturating_sub(amount),
            ),
            Point::new(
                self.max.x().saturating_add(amount),
                self.max.y().saturating_add(amount),
            ),
        )
    }

    /// Shrink bounding box by amount in all directions
    pub(super) fn shrink(self, amount: usize) -> BBox {
        let new_tl = Point::new(
            self.min.x().saturating_add(amount),
            self.min.y().saturating_add(amount),
        );
        let new_br = Point::new(
            self.max.x().saturating_sub(amount),
            self.max.y().saturating_sub(amount),
        );

        // Ensure br >= tl
        BBox::new(
            new_tl,
            Point::new(new_br.x().max(new_tl.x()), new_br.y().max(new_tl.y())),
        )
    }

    /// Translate bounding box by offset
    pub(super) fn translate(self, dx: isize, dy: isize) -> BBox {
        BBox::new(self.min.offset(dx, dy), self.max.offset(dx, dy))
    }

    /// Clamp bounding box to fit within bounds
    pub(super) fn clamp(self, width: usize, height: usize) -> BBox {
        let tl = self.min.clamp(width, height);
        let br = Point::new(self.max.x().min(width), self.max.y().min(height));

        BBox::new(tl, br)
    }

    /// Iterate over all points in the bounding box (row by row)
    pub(super) fn iter_points(self) -> BBoxIter {
        BBoxIter {
            bbox: self,
            current: self.min,
        }
    }

    /// Iterate over all rows in the bounding box
    pub(super) fn iter_rows(self) -> impl Iterator<Item = usize> {
        self.min.y()..self.max.y()
    }

    /// Iterate over all columns in the bounding box
    pub(super) fn iter_cols(self) -> impl Iterator<Item = usize> {
        self.min.x()..self.max.x()
    }

    pub(super) fn expand_down(&mut self, dy: usize) {
        self.max.set_y(self.max.y() + dy);
    }
}

impl Default for BBox {
    fn default() -> Self {
        Self {
            min: Point::origin(),
            max: Point::origin(),
        }
    }
}

// ============================================================================
// Iterator over points in bounding box
// ============================================================================

/// Iterator over all points in a bounding box (left-to-right, top-to-bottom)
#[derive(Debug, Clone)]
pub(super) struct BBoxIter {
    bbox: BBox,
    current: Point,
}

impl Iterator for BBoxIter {
    type Item = Point;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current.y() >= self.bbox.max.y() {
            return None;
        }

        let result = self.current;

        // Move to next column
        self.current = self.current.right(1);

        // If we've gone past the right edge, move to next row
        if self.current.x() >= self.bbox.max.x() {
            self.current = Point::new(self.bbox.min.x(), self.current.y() + 1);
        }

        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let bbox = BBox::new(Point::new(10, 20), Point::new(30, 40));
        assert_eq!(bbox.top_left(), Point::new(10, 20));
        assert_eq!(bbox.bottom_right(), Point::new(30, 40));
    }

    #[test]
    fn test_from_coords() {
        let bbox = BBox::from_coords(5, 10, 15, 20);
        assert_eq!(bbox.top_left(), Point::new(5, 10));
        assert_eq!(bbox.bottom_right(), Point::new(15, 20));
    }

    #[test]
    fn test_from_size() {
        let bbox = BBox::from_size(80, 24);
        assert_eq!(bbox.top_left(), Point::origin());
        assert_eq!(bbox.bottom_right(), Point::new(80, 24));
    }

    #[test]
    fn test_dimensions() {
        let bbox = BBox::from_coords(10, 20, 30, 50);
        assert_eq!(bbox.width(), 20);
        assert_eq!(bbox.height(), 30);
        assert_eq!(bbox.size(), (20, 30));
        assert_eq!(bbox.area(), 600);
    }

    #[test]
    fn test_corners() {
        let bbox = BBox::from_coords(10, 20, 30, 40);
        assert_eq!(bbox.top_left(), Point::new(10, 20));
        assert_eq!(bbox.top_right(), Point::new(29, 20));
        assert_eq!(bbox.bottom_left(), Point::new(10, 39));
        assert_eq!(bbox.bottom_right(), Point::new(30, 40));
    }

    #[test]
    fn test_center() {
        let bbox = BBox::from_coords(10, 20, 30, 40);
        assert_eq!(bbox.center(), Point::new(20, 30));
    }

    #[test]
    fn test_is_empty() {
        assert!(BBox::from_size(0, 10).is_empty());
        assert!(BBox::from_size(10, 0).is_empty());
        assert!(!BBox::from_size(10, 10).is_empty());
    }

    #[test]
    fn test_contains_point() {
        let bbox = BBox::from_coords(10, 20, 30, 40);

        assert!(bbox.contains_point(Point::new(10, 20))); // Top-left (inclusive)
        assert!(bbox.contains_point(Point::new(20, 30))); // Center
        assert!(bbox.contains_point(Point::new(29, 39))); // Inside

        assert!(!bbox.contains_point(Point::new(30, 40))); // Bottom-right (exclusive)
        assert!(!bbox.contains_point(Point::new(5, 25))); // Outside left
        assert!(!bbox.contains_point(Point::new(35, 25))); // Outside right
    }

    #[test]
    fn test_contains_bbox() {
        let outer = BBox::from_coords(10, 10, 50, 50);
        let inner = BBox::from_coords(20, 20, 30, 30);
        let overlapping = BBox::from_coords(5, 5, 25, 25);

        assert!(outer.contains_bbox(inner));
        assert!(!outer.contains_bbox(overlapping));
        assert!(!inner.contains_bbox(outer));
    }

    #[test]
    fn test_intersects() {
        let bbox1 = BBox::from_coords(10, 10, 30, 30);
        let bbox2 = BBox::from_coords(20, 20, 40, 40);
        let bbox3 = BBox::from_coords(40, 40, 50, 50);

        assert!(bbox1.intersects(bbox2));
        assert!(bbox2.intersects(bbox1));
        assert!(!bbox1.intersects(bbox3));
        assert!(!bbox3.intersects(bbox1));
    }

    #[test]
    fn test_intersection() {
        let bbox1 = BBox::from_coords(10, 10, 30, 30);
        let bbox2 = BBox::from_coords(20, 20, 40, 40);

        let intersection = bbox1.intersection(bbox2).unwrap();
        assert_eq!(intersection, BBox::from_coords(20, 20, 30, 30));

        let bbox3 = BBox::from_coords(40, 40, 50, 50);
        assert!(bbox1.intersection(bbox3).is_none());
    }

    #[test]
    fn test_union() {
        let bbox1 = BBox::from_coords(10, 10, 30, 30);
        let bbox2 = BBox::from_coords(20, 20, 40, 40);

        let union = bbox1.union(bbox2);
        assert_eq!(union, BBox::from_coords(10, 10, 40, 40));
    }

    #[test]
    fn test_expand_shrink() {
        let bbox = BBox::from_coords(10, 10, 30, 30);

        let expanded = bbox.expand(5);
        assert_eq!(expanded, BBox::from_coords(5, 5, 35, 35));

        let shrunk = bbox.shrink(5);
        assert_eq!(shrunk, BBox::from_coords(15, 15, 25, 25));
    }

    #[test]
    fn test_translate() {
        let bbox = BBox::from_coords(10, 10, 30, 30);

        let translated = bbox.translate(5, -5);
        assert_eq!(translated, BBox::from_coords(15, 5, 35, 25));
    }

    #[test]
    fn test_clamp() {
        let bbox = BBox::from_coords(70, 20, 100, 50);

        let clamped = bbox.clamp(80, 40);
        assert_eq!(clamped.bottom_right(), Point::new(80, 40));
    }

    #[test]
    fn test_iter_points() {
        let bbox = BBox::from_coords(0, 0, 3, 2);
        let points: Vec<Point> = bbox.iter_points().collect();

        assert_eq!(
            points,
            vec![
                Point::new(0, 0),
                Point::new(1, 0),
                Point::new(2, 0),
                Point::new(0, 1),
                Point::new(1, 1),
                Point::new(2, 1),
            ]
        );
    }

    #[test]
    fn test_iter_rows_cols() {
        let bbox = BBox::from_coords(5, 10, 10, 15);

        let rows: Vec<usize> = bbox.iter_rows().collect();
        assert_eq!(rows, vec![10, 11, 12, 13, 14]);

        let cols: Vec<usize> = bbox.iter_cols().collect();
        assert_eq!(cols, vec![5, 6, 7, 8, 9]);
    }
}
