//! A cell grid drawn to the terminal in one write: the debugger redraws everything on each key, so there is no diffing.

use std::io::{self, Write};

use crossterm::{
    cursor::MoveTo,
    queue,
    style::{Attribute, Color, Print, ResetColor, SetAttribute, SetBackgroundColor, SetForegroundColor},
};

#[derive(Clone, Copy, PartialEq)]
pub struct Style {
    pub fg: Color,
    pub bg: Color,
    pub bold: bool,
}

impl Style {
    pub const PLAIN: Style = Style { fg: Color::Reset, bg: Color::Reset, bold: false };
    pub const DIM: Style = Style { fg: Color::DarkGrey, bg: Color::Reset, bold: false };
    pub const CURRENT: Style = Style { fg: Color::Black, bg: Color::Yellow, bold: true };
    pub const CURSOR: Style = Style { fg: Color::Reset, bg: Color::DarkBlue, bold: false };
    pub const TITLE: Style = Style { fg: Color::Black, bg: Color::Cyan, bold: true };
    pub const BREAK: Style = Style { fg: Color::Red, bg: Color::Reset, bold: true };
    pub const HINT: Style = Style { fg: Color::Green, bg: Color::Reset, bold: false };
    pub const BLOCK: Style = Style { fg: Color::Magenta, bg: Color::Reset, bold: true };
}

pub struct Screen {
    pub width: usize,
    pub height: usize,
    cells: Vec<(char, Style)>,
}

impl Screen {
    pub fn new(width: usize, height: usize) -> Screen {
        Screen { width, height, cells: vec![(' ', Style::PLAIN); width * height] }
    }

    /// Writes `text` at (x, y), cut at `limit` columns (and at the screen's edge).
    pub fn put(&mut self, x: usize, y: usize, limit: usize, text: &str, style: Style) {
        if y >= self.height {
            return;
        }
        for (i, c) in text.chars().take(limit).enumerate() {
            if x + i >= self.width {
                break;
            }
            self.cells[y * self.width + x + i] = (if c.is_control() { ' ' } else { c }, style);
        }
    }

    /// Fills a row segment with the style (a highlighted line).
    pub fn paint(&mut self, x: usize, y: usize, len: usize, style: Style) {
        if y >= self.height {
            return;
        }
        for i in 0..len {
            if x + i < self.width {
                self.cells[y * self.width + x + i].1 = style;
            }
        }
    }

    pub fn draw(&self, out: &mut impl Write) -> io::Result<()> {
        let mut last = None;
        for y in 0..self.height {
            queue!(out, MoveTo(0, y as u16))?;
            for x in 0..self.width {
                let (c, style) = self.cells[y * self.width + x];
                if last != Some(style) {
                    queue!(out, ResetColor, SetAttribute(Attribute::Reset), SetForegroundColor(style.fg), SetBackgroundColor(style.bg))?;
                    if style.bold {
                        queue!(out, SetAttribute(Attribute::Bold))?;
                    }
                    last = Some(style);
                }
                queue!(out, Print(c))?;
            }
        }
        queue!(out, ResetColor, SetAttribute(Attribute::Reset))?;
        out.flush()
    }
}
