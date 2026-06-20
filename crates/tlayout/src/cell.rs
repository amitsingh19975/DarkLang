use compact_str::CompactString;

use crate::{Style, geom::Size};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cell {
    /// The grapheme cluster. Empty = blank (renders as a space) or wide-char continuation.
    pub symbol: CompactString,
    /// Display width in columns: 0 (continuation), 1 (normal/blank), or 2 (wide).
    pub width: u8,
    pub style: Style,
}

impl Default for Cell {
    /// A blank cell: one empty column. Width 1 — distinct from a width-0 continuation.
    fn default() -> Self {
        Self {
            symbol: CompactString::default(),
            width: 1,
            style: Style::default(),
        }
    }
}

impl Cell {
    /// The trailing cell of a width-2 cluster: empty, width 0, carrying the head's style
    /// (so a background color spans both halves). Skipped on render.
    pub fn continuation(style: Style) -> Self {
        Self {
            symbol: CompactString::default(),
            width: 0,
            style,
        }
    }

    /// Whether this is the trailing half of a wide cluster (width 0).
    pub fn is_continuation(&self) -> bool {
        self.width == 0
    }
}

#[derive(Debug, Clone)]
pub struct Buffer {
    cells: Vec<Cell>,
    cols: u16,
    rows: u16,
}

impl Buffer {
    pub fn new(cols: u16, rows: u16) -> Self {
        Self {
            cells: vec![Cell::default(); cols as usize * rows as usize],
            cols,
            rows,
        }
    }

    pub fn size(&self) -> Size {
        Size::new(self.cols, self.rows)
    }

    #[inline]
    fn idx(&self, x: u16, y: u16) -> usize {
        y as usize * self.cols as usize + x as usize
    }

    /// Write a grapheme at `(x, y)`, maintaining the wide-char invariant.
    pub fn set_grapheme(&mut self, x: u16, y: u16, symbol: &str, width: u8, style: Style) {
        if x >= self.cols || y >= self.rows {
            return; // off-grid — ignore, like `get`
        }
        let i = self.idx(x, y);

        // Clear any wide glyph this write tears in half:
        // (a) overwriting a wide head → orphan its continuation
        if self.cells[i].width == 2 && x + 1 < self.cols {
            let c = self.idx(x + 1, y);
            self.cells[c] = Cell::default();
        }
        // (b) a wide head sits to our left → we're clobbering its continuation
        if x > 0 {
            let l = self.idx(x - 1, y);
            if self.cells[l].width == 2 {
                self.cells[l] = Cell::default();
            }
        }

        // A wide glyph at the last column can't fit: draw a blank, not a half glyph.
        if width == 2 && x + 1 >= self.cols {
            self.cells[i] = Cell::default();
            return;
        }

        // Composite the incoming colors over the existing cell (alpha blend, stored opaque).
        // bg blends over the old bg; the glyph fg blends over the resulting bg.
        let bg = style.bg.over(self.cells[i].style.bg);
        let fg = style.fg.over(bg);
        let style = Style {
            fg,
            bg,
            attrs: style.attrs,
        };

        self.cells[i] = Cell {
            symbol: symbol.into(),
            width,
            style,
        };
        if width == 2 {
            let c = self.idx(x + 1, y);
            self.cells[c] = Cell::continuation(style);
        }
    }

    pub fn get(&self, x: u16, y: u16) -> Option<&Cell> {
        self.cells.get(self.idx(x, y))
    }

    pub fn resize(&mut self, cols: u16, rows: u16) {
        self.cols = cols;
        self.rows = rows;
        self.cells.clear();
        self.cells
            .resize(cols as usize * rows as usize, Cell::default());
    }

    /// The cells of row `y` as a slice (row-major). Read access for backends.
    pub fn row(&self, y: u16) -> &[Cell] {
        let start = y as usize * self.cols as usize;
        &self.cells[start..start + self.cols as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Color, Style};

    #[test]
    fn default_is_blank_not_continuation() {
        let c = Cell::default();
        assert_eq!(c.width, 1);
        assert!(c.symbol.is_empty());
        assert!(!c.is_continuation());
    }

    #[test]
    fn continuation_is_width0() {
        assert!(Cell::continuation(Style::default()).is_continuation());
    }

    #[test]
    fn write_and_get() {
        let mut b = Buffer::new(3, 2);
        b.set_grapheme(1, 0, "h", 1, Style::default());
        assert_eq!(b.get(1, 0).unwrap().symbol.as_str(), "h");
    }

    #[test]
    fn second_row_indexing() {
        let mut b = Buffer::new(3, 2);
        b.set_grapheme(0, 1, "x", 1, Style::default());
        assert_eq!(b.get(0, 1).unwrap().symbol.as_str(), "x");
        assert!(b.get(0, 0).unwrap().symbol.is_empty()); // row 0 untouched
    }

    #[test]
    fn wide_writes_continuation() {
        let mut b = Buffer::new(4, 1);
        b.set_grapheme(0, 0, "世", 2, Style::default());
        assert_eq!(b.get(0, 0).unwrap().width, 2);
        assert!(b.get(1, 0).unwrap().is_continuation());
    }

    #[test]
    fn wide_at_last_column_blanks() {
        let mut b = Buffer::new(2, 1);
        b.set_grapheme(1, 0, "世", 2, Style::default()); // x+1 == cols → cannot fit
        let c = b.get(1, 0).unwrap();
        assert_eq!(c.width, 1);
        assert!(c.symbol.is_empty());
    }

    #[test]
    fn overwriting_wide_head_clears_orphan() {
        let mut b = Buffer::new(4, 1);
        b.set_grapheme(0, 0, "世", 2, Style::default());
        b.set_grapheme(0, 0, "a", 1, Style::default()); // overwrite the head
        assert_eq!(b.get(0, 0).unwrap().symbol.as_str(), "a");
        assert!(!b.get(1, 0).unwrap().is_continuation()); // orphan cleared → blank
    }

    #[test]
    fn writing_over_continuation_clears_head() {
        let mut b = Buffer::new(4, 1);
        b.set_grapheme(0, 0, "世", 2, Style::default());
        b.set_grapheme(1, 0, "b", 1, Style::default()); // clobber the continuation
        assert_eq!(b.get(1, 0).unwrap().symbol.as_str(), "b");
        assert!(b.get(0, 0).unwrap().symbol.is_empty()); // broken head → blank
    }

    #[test]
    fn off_grid_write_ignored() {
        let mut b = Buffer::new(2, 2);
        b.set_grapheme(5, 5, "z", 1, Style::default()); // must not panic
        assert!(b.get(5, 5).is_none());
    }

    #[test]
    fn alpha_blends_bg_over_existing() {
        let mut b = Buffer::new(2, 1);
        let black = Style { bg: Color::Rgb(0, 0, 0), ..Style::default() };
        b.set_grapheme(0, 0, "x", 1, black);
        let half_white = Style { bg: Color::Rgba(255, 255, 255, 128), ..Style::default() };
        b.set_grapheme(0, 0, "y", 1, half_white);
        // 255·(128/255) + 0·(127/255) ≈ 128
        assert_eq!(b.get(0, 0).unwrap().style.bg, Color::Rgb(128, 128, 128));
    }

    #[test]
    fn opaque_color_overwrites() {
        let mut b = Buffer::new(2, 1);
        b.set_grapheme(0, 0, "x", 1, Style { bg: Color::Rgb(255, 0, 0), ..Style::default() });
        b.set_grapheme(0, 0, "y", 1, Style { bg: Color::Rgb(0, 0, 255), ..Style::default() });
        assert_eq!(b.get(0, 0).unwrap().style.bg, Color::Rgb(0, 0, 255)); // overwrite, no blend
    }

    #[test]
    fn row_slice() {
        let mut b = Buffer::new(3, 2);
        b.set_grapheme(2, 1, "q", 1, Style::default());
        assert_eq!(b.row(1).len(), 3);
        assert_eq!(b.row(1)[2].symbol.as_str(), "q");
    }
}
