use super::style::Style;
use termcolor::{ColorSpec, WriteColor};
use terminal_size::{Width, terminal_size};

/// Terminal buffer for rendering diagnostics with layered content
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Terminal {
    buf: Vec<Cell>,
    cols: u16,
    rows: u16,
}

/// A single cell in the terminal buffer
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cell {
    pub(crate) c: char,
    pub(crate) z_index: u8,
    pub(crate) style: ColorSpec,
}

/// Z-index layers for rendering priority
pub(crate) mod layer {
    /// Background layer (lowest priority)
    pub(crate) const BACKGROUND: u8 = 0;
    /// Normal text layer
    pub(crate) const TEXT: u8 = 10;
    /// Syntax highlighting layer
    pub(crate) const SYNTAX: u8 = 20;
    /// Gutter and line numbers
    pub(crate) const GUTTER: u8 = 30;
    /// Diagnostic markers (carets, underlines)
    pub(crate) const MARKER: u8 = 40;
    /// Line layer
    pub(crate) const LINE: u8 = 50;
    // Connector
    pub(crate) const CONNECTOR: u8 = 60;
    /// Messages
    pub(crate) const MESSAGE: u8 = 70;
    /// Diagnostic header
    pub(crate) const HEADER: u8 = 80;
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            c: 0 as char,
            z_index: 0,
            style: ColorSpec::default(),
        }
    }
}

impl Cell {
    fn new(c: char, z_index: u8, style: Style) -> Self {
        Self {
            c,
            z_index,
            style: style.into(),
        }
    }

    /// Update cell only if new z_index is higher or equal
    fn update(&mut self, c: char, z_index: u8, style: Style) {
        if z_index >= self.z_index {
            *self = Self::new(c, z_index, style);
        }
    }

    /// Check if this cell is empty (default/space)
    pub(crate) fn is_empty(&self) -> bool {
        self.c == 0 as char
    }
}

impl Terminal {
    /// Minimum terminal width
    const MIN_COLS: u16 = 40;
    /// Maximum terminal width (prevent excessive memory)
    const MAX_COLS: u16 = 200;
    /// Default terminal width if detection fails
    const DEFAULT_COLS: u16 = 80;
    /// Initial row capacity
    const INITIAL_ROWS: u16 = 50;

    /// Create a new terminal buffer with detected or default width
    pub(crate) fn new() -> Self {
        let cols = Self::detect_width();
        let capacity = (Self::INITIAL_ROWS as usize) * (cols as usize);

        Self {
            buf: vec![Cell::default(); capacity],
            cols,
            rows: 0,
        }
    }

    /// Create terminal buffer with specific width (for testing)
    pub(crate) fn with_width(cols: u16) -> Self {
        let cols = cols.clamp(Self::MIN_COLS, Self::MAX_COLS);
        let capacity = (Self::INITIAL_ROWS as usize) * (cols as usize);

        Self {
            buf: vec![Cell::default(); capacity],
            cols,
            rows: 0,
        }
    }

    /// Detect terminal width, clamped to reasonable limits
    fn detect_width() -> u16 {
        terminal_size()
            .map(|(Width(w), _)| w.clamp(Self::MIN_COLS, Self::MAX_COLS))
            .unwrap_or(Self::DEFAULT_COLS)
    }

    /// Get current row count (actual used rows)
    pub(crate) fn rows(&self) -> usize {
        self.rows as usize
    }

    /// Get column width
    pub(crate) fn cols(&self) -> usize {
        self.cols as usize
    }

    /// Get buffer capacity in rows
    fn capacity_rows(&self) -> usize {
        self.buf.len() / self.cols()
    }

    /// Ensure buffer has capacity for at least `rows` rows
    fn ensure_capacity(&mut self, rows: usize) {
        if self.capacity_rows() >= rows {
            self.rows = self.rows.max(rows as u16);
            return;
        }

        // Grow by 2x or to required size, whichever is larger
        let new_capacity = (self.capacity_rows() * 2).max(rows);
        self.buf
            .resize_with(new_capacity * self.cols(), Cell::default);
        self.rows = rows as u16;
    }

    /// Put a single character at (col, row) with z-index priority
    pub(crate) fn put(&mut self, col: usize, row: usize, c: char, z_index: u8, style: Style) {
        if col >= self.cols() {
            return; // Out of bounds
        }

        self.ensure_capacity(row + 1);
        let idx = row * self.cols() + col;
        self.buf[idx].update(c, z_index, style);
    }

    /// Write a string at (col, row) with z-index priority
    /// Returns the ending column position
    pub(crate) fn put_str(
        &mut self,
        col: usize,
        row: usize,
        s: &str,
        z_index: u8,
        style: Style,
    ) -> usize {
        let mut current_col = col;

        for c in s.chars() {
            if c == '\n' {
                // Skip newlines - caller should handle multi-line text
                continue;
            }

            if current_col >= self.cols() {
                break; // Don't overflow line
            }

            self.put(current_col, row, c, z_index, style.clone());
            current_col += 1;
        }

        current_col
    }

    /// Fill a range with a character (useful for lines, underlines, etc.)
    pub(crate) fn fill_range(
        &mut self,
        col_start: usize,
        col_end: usize,
        row: usize,
        c: char,
        z_index: u8,
        style: Style,
    ) {
        let end = col_end.min(self.cols());
        for col in col_start..end {
            self.put(col, row, c, z_index, style.clone());
        }
    }

    /// Clear a specific row
    pub(crate) fn clear_row(&mut self, row: usize) {
        if row >= self.rows() {
            return;
        }

        let start = row * self.cols();
        let end = start + self.cols();
        for cell in &mut self.buf[start..end] {
            *cell = Cell::default();
        }
    }

    /// Clear the entire buffer
    pub(crate) fn clear(&mut self) {
        for cell in &mut self.buf {
            *cell = Cell::default();
        }
        self.rows = 0;
    }

    /// Find the last non-empty column in a row
    fn find_max_col(&self, row: usize) -> usize {
        let cols = self.cols();
        let row_start = row * cols;

        let mut max_col = -1isize;

        // Scan backwards to find last non-empty cell
        for col in (0..cols).rev() {
            if !self.buf[row_start + col].is_empty() {
                max_col = max_col.max(col as isize);
            }
        }

        (max_col + 1) as usize
    }

    /// Flush the buffer to output, only rendering up to max column per row
    pub(crate) fn flush(self, w: &mut impl WriteColor) -> std::io::Result<()> {
        let rows = self.rows();

        for row in 0..rows {
            // Calculate actual content width for this row
            let max_col = self.find_max_col(row);

            if max_col == 0 {
                // Empty row - just newline
                if row < rows - 1 {
                    writeln!(w)?;
                }
                continue;
            }

            let row_start = row * self.cols();

            // Render only up to max_col (don't render trailing spaces)
            for col in 0..max_col {
                let cell = &self.buf[row_start + col];
                if cell.is_empty() {
                    w.reset()?;
                    write!(w, " ")?;
                    continue;
                }

                w.set_color(&cell.style)?;
                write!(w, "{}", cell.c)?;
            }

            // Newline after each row (except last)
            if row < rows - 1 {
                writeln!(w)?;
            }
        }

        w.reset()?;
        Ok(())
    }

    pub(crate) fn get(&self, col: usize, row: usize) -> Option<&Cell> {
        if row >= self.rows() || col >= self.cols() {
            return None;
        }
        let idx = row * self.cols() + col;
        Some(&self.buf[idx])
    }
}

impl Default for Terminal {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_find_max_col() {
        let mut term = Terminal::with_width(80);
        term.put(0, 0, 'H', layer::TEXT, Style::default());
        term.put(4, 0, 'o', layer::TEXT, Style::default());

        // Max col should be 5 (last char at index 4, exclusive end is 5)
        assert_eq!(term.find_max_col(0), 5);
    }

    #[test]
    fn test_find_max_col_empty_row() {
        let mut term = Terminal::with_width(80);
        term.ensure_capacity(1);

        // Empty row should return 0
        assert_eq!(term.find_max_col(0), 0);
    }

    #[test]
    fn test_find_max_col_with_spaces() {
        let mut term = Terminal::with_width(80);
        term.put(0, 0, 'H', layer::TEXT, Style::default());
        term.put(1, 0, 'i', layer::TEXT, Style::default());
        // Columns 2-79 are default spaces

        // Should find max at column 2 (exclusive end after 'i')
        assert_eq!(term.find_max_col(0), 2);
    }

    #[test]
    fn test_terminal_put() {
        let mut term = Terminal::with_width(80);
        term.put(0, 0, 'H', layer::TEXT, Style::default());
        term.put(1, 0, 'i', layer::TEXT, Style::default());

        assert_eq!(term.rows(), 1);
        assert_eq!(term.buf[0].c, 'H');
        assert_eq!(term.buf[1].c, 'i');
    }

    #[test]
    fn test_terminal_put_str() {
        let mut term = Terminal::with_width(80);
        let end = term.put_str(0, 0, "Hello", layer::TEXT, Style::default());

        assert_eq!(end, 5);
        assert_eq!(term.buf[0].c, 'H');
        assert_eq!(term.buf[4].c, 'o');
    }

    #[test]
    fn test_z_index_priority() {
        let mut term = Terminal::with_width(80);

        // Lower z-index
        term.put(0, 0, 'L', layer::TEXT, Style::default());

        // Higher z-index should override
        term.put(0, 0, 'H', layer::MARKER, Style::default());

        assert_eq!(term.buf[0].c, 'H');
    }

    #[test]
    fn test_bounds_checking() {
        let mut term = Terminal::with_width(80);

        // Should not panic
        term.put(1000, 0, 'X', layer::TEXT, Style::default());
        term.put_str(75, 0, "Hello World!", layer::TEXT, Style::default());
    }
}
