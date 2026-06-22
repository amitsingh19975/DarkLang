//! Backends turn a [`Buffer`] (a pure cell grid) into output for some target —
//! an ANSI terminal string, a plain-text snapshot, etc.
//!
//! The `Buffer` knows nothing about escape sequences; all *presentation* lives here.
//! This is also where double-buffer **diffing** + minimal-ANSI emission will live
//! later (a future `present(prev, next)` that emits only changed cells), per the
//! perf design.

use crate::cell::Buffer;
use crate::style::{Attrs, Color, Style};
use std::fmt::Write;

/// Renders a buffer to some target representation.
pub trait Backend {
    fn render(&mut self, buf: &Buffer) -> String;
}

/// Plain text, no escapes — for snapshot tests and the diagnostic string path.
///
/// Per cell: continuation (width 0) → emit nothing; blank (empty symbol) → ' ';
/// otherwise → the grapheme. One `\n` per row.
#[derive(Debug, Default)]
pub struct PlainBackend;

impl Backend for PlainBackend {
    fn render(&mut self, buf: &Buffer) -> String {
        let mut out = String::new();
        for y in 0..buf.size().h {
            for cell in buf.row(y) {
                if cell.is_continuation() {
                    continue; // wide glyph already emitted its 2-wide string
                } else if cell.symbol.is_empty() {
                    out.push(' '); // blank cell
                } else {
                    out.push_str(&cell.symbol);
                }
            }
            out.push('\n');
        }
        out
    }
}

/// ANSI: SGR styling (coalesced — one escape per style run) over the grapheme cells.
#[derive(Debug, Default)]
pub struct AnsiBackend;

impl Backend for AnsiBackend {
    fn render(&mut self, buf: &Buffer) -> String {
        let mut out = String::new();
        for y in 0..buf.size().h {
            let mut cur: Option<Style> = None; // currently-applied SGR on this line
            for cell in buf.row(y) {
                if cell.is_continuation() {
                    continue; // wide glyph already emitted its 2-wide string
                }
                // Coalesce: emit a new escape only when the style changes.
                if cur != Some(cell.style) {
                    let _ = write!(out, "{}{}", anstyle::Reset.render(), to_anstyle(&cell.style).render());
                    cur = Some(cell.style);
                }
                if cell.symbol.is_empty() {
                    out.push(' ');
                } else {
                    out.push_str(&cell.symbol);
                }
            }
            let _ = write!(out, "{}", anstyle::Reset.render()); // don't bleed style past the line
            out.push('\n');
        }
        out
    }
}

/// SGR sequence that switches the terminal to `style` (resets first, so no prior state bleeds).
/// Used by the live diff renderer.
pub fn sgr(style: &Style) -> String {
    format!("{}{}", anstyle::Reset.render(), to_anstyle(style).render())
}

/// SGR reset (clears all attributes).
pub fn sgr_reset() -> String {
    anstyle::Reset.render().to_string()
}

/// Map a tlayout [`Style`] to an `anstyle::Style` (colors + effects → SGR).
fn to_anstyle(s: &Style) -> anstyle::Style {
    let mut e = anstyle::Effects::new();
    if s.attrs.contains(Attrs::BOLD) {
        e |= anstyle::Effects::BOLD;
    }
    if s.attrs.contains(Attrs::DIM) {
        e |= anstyle::Effects::DIMMED;
    }
    if s.attrs.contains(Attrs::ITALIC) {
        e |= anstyle::Effects::ITALIC;
    }
    if s.attrs.contains(Attrs::UNDERLINE) {
        e |= anstyle::Effects::UNDERLINE;
    }
    if s.attrs.contains(Attrs::STRIKE) {
        e |= anstyle::Effects::STRIKETHROUGH;
    }
    if s.attrs.contains(Attrs::REVERSE) {
        e |= anstyle::Effects::INVERT;
    }
    if s.attrs.contains(Attrs::BLINK) {
        e |= anstyle::Effects::BLINK;
    }
    anstyle::Style::new()
        .fg_color(to_anstyle_color(s.fg))
        .bg_color(to_anstyle_color(s.bg))
        .effects(e)
}

fn to_anstyle_color(c: Color) -> Option<anstyle::Color> {
    match c {
        // CurrentFg/CurrentBg are resolved away in the cascade; if one reaches here it had
        // no concrete inherited value → treat as terminal default.
        Color::Default | Color::CurrentFg | Color::CurrentBg => None,
        // 0..16 are valid 256-palette indices too — keeps the mapping simple.
        Color::Ansi(n) | Color::Indexed(n) => Some(anstyle::Ansi256Color(n).into()),
        Color::Rgba(r, g, b, _) => Some(anstyle::RgbColor(r, g, b).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Style;
    use crate::cell::Buffer;

    #[test]
    fn plain_renders_glyphs_and_wide() {
        let mut b = Buffer::new(4, 1);
        b.set_grapheme(0, 0, "世", 2, Style::default());
        b.set_grapheme(2, 0, "x", 1, Style::default());
        let mut be = PlainBackend;
        assert_eq!(be.render(&b).trim_end(), "世x");
    }

    #[test]
    fn end_to_end_wrapped() {
        use crate::config::RenderConfig;
        use crate::geom::{Point, Rect, Size};
        use crate::measure::measure;
        use crate::render::render;
        use crate::source::StaticText;
        use crate::text_style::TextStyle;
        use crate::wrap::wrap;

        // text → measure → wrap → render → buffer → string
        let m = measure(&StaticText::new("hello world"), &RenderConfig::default());
        let ll = wrap(&m, &TextStyle::default(), 7, None, 1);
        let mut buf = Buffer::new(7, 2);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            Rect::new(Point::new(0, 0), Size::new(7, 2)),
            Point::new(0, 0),
            1,
            crate::text_style::Align::Start,
            7,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );

        let mut be = PlainBackend;
        assert_eq!(be.render(&buf), "hello  \nworld  \n");
    }

    #[test]
    fn ansi_emits_color_and_reset() {
        let mut b = Buffer::new(2, 1);
        b.set_grapheme(0, 0, "x", 1, Style { fg: Color::rgb(255, 0, 0), ..Style::default() });
        let mut be = AnsiBackend;
        let out = be.render(&b);
        assert!(out.contains("38;2;255;0;0")); // red fg SGR
        assert!(out.contains('x'));
        assert!(out.contains("\u{1b}[0m")); // reset
    }
}
