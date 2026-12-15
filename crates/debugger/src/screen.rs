//! A cell grid drawn to the terminal in one write: the debugger redraws everything on each key, so there is no diffing.

use std::io::{self, Write};

use crossterm::{
    cursor::{Hide, MoveTo},
    queue,
    style::{
        Attribute, Color, Print, ResetColor, SetAttribute, SetBackgroundColor, SetForegroundColor,
    },
    terminal::{BeginSynchronizedUpdate, Clear, ClearType},
};

#[derive(Clone, Copy, PartialEq)]
pub struct Style {
    pub fg: Color,
    pub bg: Color,
    pub bold: bool,
}

impl Style {
    pub const PLAIN: Style = Style {
        fg: Color::Reset,
        bg: Color::Reset,
        bold: false,
    };
    pub const DIM: Style = Style {
        fg: Color::DarkGrey,
        bg: Color::Reset,
        bold: false,
    };
    pub const CURRENT: Style = Style {
        fg: Color::Black,
        bg: Color::Yellow,
        bold: true,
    };
    pub const CURSOR: Style = Style {
        fg: Color::Reset,
        bg: Color::DarkBlue,
        bold: false,
    };
    pub const BREAK: Style = Style {
        fg: Color::Red,
        bg: Color::Reset,
        bold: true,
    };
    pub const HINT: Style = Style {
        fg: Color::Green,
        bg: Color::Reset,
        bold: false,
    };
    pub const GOOD: Style = Style {
        fg: Color::Green,
        bg: Color::Reset,
        bold: false,
    };
    pub const CHANGED: Style = Style {
        fg: Color::Yellow,
        bg: Color::Reset,
        bold: true,
    };
    pub const ERROR: Style = Style {
        fg: Color::Red,
        bg: Color::Reset,
        bold: false,
    };
    pub const SYN_KEYWORD: Style = Style {
        fg: Color::Magenta,
        bg: Color::Reset,
        bold: true,
    };
    pub const SYN_TYPE: Style = Style {
        fg: Color::Cyan,
        bg: Color::Reset,
        bold: false,
    };
    pub const SYN_STRING: Style = Style {
        fg: Color::Green,
        bg: Color::Reset,
        bold: false,
    };
    pub const SYN_NUMBER: Style = Style {
        fg: Color::Yellow,
        bg: Color::Reset,
        bold: false,
    };
    pub const SYN_ATTR: Style = Style {
        fg: Color::Blue,
        bg: Color::Reset,
        bold: false,
    };
    pub const INLINE_VAL: Style = Style {
        fg: Color::DarkCyan,
        bg: Color::Reset,
        bold: false,
    };
    pub const INPUT: Style = Style {
        fg: Color::Cyan,
        bg: Color::Reset,
        bold: false,
    };
    pub const TAB: Style = Style {
        fg: Color::Black,
        bg: Color::Grey,
        bold: true,
    };
    pub const BAR: Style = Style {
        fg: Color::White,
        bg: Color::DarkGrey,
        bold: false,
    };
    pub const BLOCK: Style = Style {
        fg: Color::Magenta,
        bg: Color::Reset,
        bold: true,
    };
}

pub struct Screen {
    pub width: usize,
    pub height: usize,
    cells: Vec<(char, Style)>,
}

impl Screen {
    pub fn new(width: usize, height: usize) -> Screen {
        Screen {
            width,
            height,
            cells: vec![(' ', Style::PLAIN); width * height],
        }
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

    /// Draws only what differs from `front` (what the terminal shows now) and updates it; everything when `front` has another size or is empty. The
    /// cursor is hidden while drawing, and the terminal applies the update at once (synchronized output), so nothing flickers or jumps.
    pub fn draw(&self, out: &mut impl Write, front: &mut Vec<(char, Style)>) -> io::Result<()> {
        let full = front.len() != self.cells.len();
        queue!(out, BeginSynchronizedUpdate, Hide)?;
        if full {
            queue!(
                out,
                ResetColor,
                SetAttribute(Attribute::Reset),
                Clear(ClearType::All)
            )?;
            *front = vec![('\0', Style::PLAIN); self.cells.len()];
        }
        let mut style: Option<Style> = None;
        // where the terminal's cursor is after the last write (to skip a move between neighbouring changes)
        let mut at: Option<(usize, usize)> = None;
        for y in 0..self.height {
            for x in 0..self.width {
                let i = y * self.width + x;
                if front[i] == self.cells[i] {
                    continue;
                }
                front[i] = self.cells[i];
                let (c, st) = self.cells[i];
                if at != Some((x, y)) {
                    queue!(out, MoveTo(x as u16, y as u16))?;
                }
                if style != Some(st) {
                    queue!(
                        out,
                        ResetColor,
                        SetAttribute(Attribute::Reset),
                        SetForegroundColor(st.fg),
                        SetBackgroundColor(st.bg)
                    )?;
                    if st.bold {
                        queue!(out, SetAttribute(Attribute::Bold))?;
                    }
                    style = Some(st);
                }
                queue!(out, Print(c))?;
                at = Some((x + 1, y));
            }
        }
        queue!(out, ResetColor, SetAttribute(Attribute::Reset))?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub fn contains(&self, x: usize, y: usize) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
}

impl Screen {
    /// A frame with a title (and tabs) in its top border; returns the room inside.
    pub fn frame(&mut self, r: Rect, title: &str, focus: bool) -> Rect {
        if r.w < 3 || r.h < 3 {
            return Rect::default();
        }
        let style = if focus { Style::HINT } else { Style::DIM };
        self.put(r.x, r.y, r.w, &format!("┌{}┐", "─".repeat(r.w - 2)), style);
        for y in 1..r.h - 1 {
            self.put(r.x, r.y + y, 1, "│", style);
            self.put(r.x + r.w - 1, r.y + y, 1, "│", style);
        }
        self.put(
            r.x,
            r.y + r.h - 1,
            r.w,
            &format!("└{}┘", "─".repeat(r.w - 2)),
            style,
        );
        if !title.is_empty() {
            self.put(
                r.x + 2,
                r.y,
                r.w.saturating_sub(4),
                &format!(" {title} "),
                Style {
                    bold: true,
                    ..Style::PLAIN
                },
            );
        }
        Rect {
            x: r.x + 1,
            y: r.y + 1,
            w: r.w - 2,
            h: r.h - 2,
        }
    }

    /// Tabs on the top border of `r`, starting after the left corner; returns each tab's rectangle.
    pub fn tabs(&mut self, r: Rect, labels: &[&str], selected: usize) -> Vec<Rect> {
        let mut x = r.x + 2;
        let mut rects = Vec::new();
        for (i, label) in labels.iter().enumerate() {
            let text = format!(" {label} ");
            let w = text.chars().count();
            if x + w + 1 >= r.x + r.w {
                break;
            }
            self.put(
                x,
                r.y,
                w,
                &text,
                if i == selected {
                    Style::TAB
                } else {
                    Style::DIM
                },
            );
            rects.push(Rect { x, y: r.y, w, h: 1 });
            x += w + 1;
        }
        rects
    }
}
