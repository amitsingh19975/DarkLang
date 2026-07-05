use super::{display::DEFAULT_TAB_WIDTH, style::Style};
use termcolor::{ColorSpec, WriteColor};
use terminal_size::{Width, terminal_size};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::config::{CharacterSet, ColorScheme, DiffStyle, Layout, RendererConfig};
use crate::theme::Theme;

/// Terminal buffer for rendering diagnostics with layered content
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Terminal {
    buf: Vec<Cell>,
    cols: u16,
    rows: u16,
    tab_width: u8,
    max_message_width: u16,
    context_lines: u8,
    character_set: CharacterSet,
    diff_style: DiffStyle,
    layout: Layout,
    truecolor: bool,
    light_theme: bool,
    pub(crate) theme: Theme,
}

/// Whether the terminal advertises 24-bit color (`COLORTERM=truecolor|24bit`).
fn detect_truecolor() -> bool {
    std::env::var("COLORTERM")
        .map(|value| {
            let value = value.to_ascii_lowercase();
            value.contains("truecolor") || value.contains("24bit")
        })
        .unwrap_or(false)
}

/// Query the terminal background once (via `termbg`: OSC 11 + `COLORFGBG`),
/// cached. Skipped entirely when stdout isn't a TTY, so tests and pipes never
/// emit a query escape or block — they resolve to dark.
fn detect_light_background() -> bool {
    use std::io::IsTerminal;
    use std::sync::OnceLock;
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        if !std::io::stdout().is_terminal() {
            return false;
        }
        matches!(
            termbg::theme(std::time::Duration::from_millis(100)),
            Ok(termbg::Theme::Light)
        )
    })
}

/// Resolve the configured (or auto-detected) scheme to a light-background flag.
fn resolve_light_theme(scheme: ColorScheme) -> bool {
    match scheme {
        ColorScheme::Light => true,
        ColorScheme::Dark => false,
        ColorScheme::Auto => detect_light_background(),
    }
}

/// A single cell in the terminal buffer
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cell {
    pub(crate) c: char,
    suffix: String,
    continuation: bool,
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
            suffix: String::new(),
            continuation: false,
            z_index: 0,
            style: ColorSpec::default(),
        }
    }
}

impl Cell {
    fn new(c: char, z_index: u8, style: Style) -> Self {
        Self {
            c,
            suffix: String::new(),
            continuation: false,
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
        self.c == 0 as char && !self.continuation
    }
}

impl Terminal {
    fn output_char(&self, character: char) -> char {
        if self.character_set == CharacterSet::Unicode {
            return character;
        }
        match character {
            '│' | '┃' | '┆' => '|',
            '─' | '−' => '-',
            '╭' | '╮' | '╯' | '╰' | '├' | '┤' | '┬' | '┴' | '┽' | '╳' => '+',
            '▲' => '^',
            '▼' => 'v',
            '◀' => '<',
            '▶' => '>',
            '●' | '◼' => '*',
            other => other,
        }
    }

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
        Self::with_config(&RendererConfig::default())
    }

    pub(crate) fn with_config(config: &RendererConfig) -> Self {
        let config = config.clone().normalized();
        let cols = config.width.unwrap_or_else(Self::detect_width);
        let capacity = (Self::INITIAL_ROWS as usize) * (cols as usize);

        Self {
            buf: vec![Cell::default(); capacity],
            cols,
            rows: 0,
            tab_width: config.tab_width,
            max_message_width: config.max_message_width,
            context_lines: config.context_lines,
            character_set: config.character_set,
            diff_style: config.diff_style,
            layout: config.layout,
            truecolor: detect_truecolor(),
            light_theme: resolve_light_theme(config.color_scheme),
            theme: Theme::default(),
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
            tab_width: DEFAULT_TAB_WIDTH as u8,
            max_message_width: 80,
            context_lines: 2,
            character_set: CharacterSet::Unicode,
            diff_style: DiffStyle::Auto,
            layout: Layout::default(),
            truecolor: false,
            light_theme: false,
            theme: Theme::default(),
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

    pub(crate) fn tab_width(&self) -> usize {
        self.tab_width as usize
    }

    pub(crate) fn set_tab_width(&mut self, tab_width: usize) {
        self.tab_width = tab_width.clamp(1, u8::MAX as usize) as u8;
    }

    pub(crate) fn max_message_width(&self) -> usize {
        self.max_message_width as usize
    }

    pub(crate) fn context_lines(&self) -> u32 {
        self.context_lines as u32
    }

    pub(crate) fn diff_style(&self) -> DiffStyle {
        self.diff_style
    }

    pub(crate) fn character_set(&self) -> CharacterSet {
        self.character_set
    }

    pub(crate) fn layout(&self) -> Layout {
        self.layout
    }

    pub(crate) fn truecolor(&self) -> bool {
        self.truecolor
    }

    pub(crate) fn light_theme(&self) -> bool {
        self.light_theme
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
        self.put_str_at_column(col, row, s, z_index, style, col)
    }

    pub(crate) fn put_str_at_column(
        &mut self,
        col: usize,
        row: usize,
        s: &str,
        z_index: u8,
        style: Style,
        source_column: usize,
    ) -> usize {
        let mut current_col = col;
        let mut visual_column = source_column;

        for grapheme in UnicodeSegmentation::graphemes(s, true) {
            if grapheme == "\n" || grapheme == "\r\n" {
                // Skip newlines - caller should handle multi-line text
                continue;
            }

            if current_col >= self.cols() {
                break; // Don't overflow line
            }

            let width = if grapheme == "\t" {
                self.tab_width() - (visual_column % self.tab_width())
            } else {
                UnicodeWidthStr::width(grapheme).max(1)
            };
            if current_col + width > self.cols() {
                break;
            }
            if grapheme == "\t" {
                self.fill_range(
                    current_col,
                    current_col + width,
                    row,
                    ' ',
                    z_index,
                    style.clone(),
                );
                current_col += width;
            } else {
                current_col =
                    self.put_grapheme(current_col, row, grapheme, width, z_index, style.clone());
            }
            visual_column += width;
        }

        current_col
    }

    /// Put one grapheme cluster at a terminal-cell position. Combining code
    /// points are retained in the leading cell; wide graphemes reserve their
    /// continuation cells without emitting extra spaces when flushed.
    pub(crate) fn put_grapheme(
        &mut self,
        col: usize,
        row: usize,
        grapheme: &str,
        width: usize,
        z_index: u8,
        style: Style,
    ) -> usize {
        if col >= self.cols() || grapheme.is_empty() {
            return col;
        }
        let mut chars = grapheme.chars();
        let Some(first) = chars.next() else {
            return col;
        };
        self.put(col, row, first, z_index, style.clone());
        let index = row * self.cols() + col;
        self.buf[index].suffix.extend(chars);

        let width = width.max(1).min(self.cols() - col);
        for offset in 1..width {
            self.ensure_capacity(row + 1);
            let index = row * self.cols() + col + offset;
            if z_index >= self.buf[index].z_index {
                self.buf[index] = Cell {
                    c: 0 as char,
                    suffix: String::new(),
                    continuation: true,
                    z_index,
                    style: style.clone().into(),
                };
            }
        }
        col + width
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
        let default_style = ColorSpec::default();
        let mut active_style = default_style.clone();

        for row in 0..rows {
            // Calculate actual content width for this row
            let mut max_col = self.find_max_col(row);
            // Background-tinted diff rows intentionally fill the terminal in
            // color mode. Plain logs should not acquire trailing whitespace.
            if !w.supports_color() {
                let row_start = row * self.cols();
                while max_col > 0 && self.buf[row_start + max_col - 1].c == ' ' {
                    max_col -= 1;
                }
            }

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
                if cell.continuation {
                    continue;
                }
                if cell.is_empty() {
                    if active_style != default_style {
                        w.reset()?;
                        active_style = default_style.clone();
                    }
                    write!(w, " ")?;
                    continue;
                }

                if active_style != cell.style {
                    w.set_color(&cell.style)?;
                    active_style = cell.style.clone();
                }
                write!(w, "{}{}", self.output_char(cell.c), cell.suffix)?;
            }

            // Newline after each row (except last)
            if row < rows - 1 {
                // Never carry foreground/background state across a newline.
                // Some terminals extend an active background to the edge of
                // the viewport, which turns compact diff rows into banners.
                if active_style != default_style {
                    w.reset()?;
                    active_style = default_style.clone();
                }
                writeln!(w)?;
            }
        }

        if active_style != default_style {
            w.reset()?;
        }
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
    fn color_scheme_override_sets_the_light_flag() {
        let light = Terminal::with_config(&RendererConfig {
            color_scheme: ColorScheme::Light,
            ..RendererConfig::default()
        });
        assert!(
            light.light_theme(),
            "Light scheme must force the light palette"
        );

        let dark = Terminal::with_config(&RendererConfig {
            color_scheme: ColorScheme::Dark,
            ..RendererConfig::default()
        });
        assert!(
            !dark.light_theme(),
            "Dark scheme must force the dark palette"
        );
    }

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
    fn colored_rows_reset_before_newline() {
        let mut term = Terminal::with_width(40);
        term.put(
            0,
            0,
            'x',
            layer::TEXT,
            Style::default().with_bg(Some(super::super::style::Color::Red)),
        );
        term.put(0, 1, 'y', layer::TEXT, Style::default());

        let mut output = termcolor::Buffer::ansi();
        term.flush(&mut output).unwrap();
        let output = String::from_utf8(output.into_inner()).unwrap();
        assert!(output.contains("\x1b[0m\n"), "{output:?}");
    }

    #[test]
    fn adjacent_cells_with_same_style_share_one_ansi_transition() {
        let mut term = Terminal::with_width(40);
        let style = Style::default().with_fg(Some(super::super::style::Color::Red));
        term.put(0, 0, 'a', layer::TEXT, style.clone());
        term.put(1, 0, 'b', layer::TEXT, style);

        let mut output = termcolor::Buffer::ansi();
        term.flush(&mut output).unwrap();
        let output = String::from_utf8(output.into_inner()).unwrap();
        assert_eq!(output.matches("[31m").count(), 1, "{output:?}");
    }

    #[test]
    fn ascii_configuration_transliterates_ui_glyphs() {
        let mut terminal = Terminal::with_config(&RendererConfig {
            character_set: CharacterSet::Ascii,
            ..RendererConfig::default()
        });
        terminal.put(0, 0, '╭', layer::TEXT, Style::default());
        terminal.put(1, 0, '─', layer::TEXT, Style::default());
        terminal.put(2, 0, '│', layer::TEXT, Style::default());
        let mut output = termcolor::Buffer::no_color();
        terminal.flush(&mut output).unwrap();
        assert_eq!(String::from_utf8(output.into_inner()).unwrap(), "+-|");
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
