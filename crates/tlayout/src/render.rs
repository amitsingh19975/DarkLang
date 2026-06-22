//! Pass 5 - write a laid-out paragraph into the cell buffer.

use crate::cell::Buffer;
use crate::geom::{Point, Rect};
use crate::measure::Measured;
use crate::style::Style;
use crate::text_style::Align;
use crate::wrap::LineLayout;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Per-line whitespace stretch for `Align::Justify`: add `extra` cells at each gap, plus 1 more
/// at the first `rem` gaps (so the slack divides evenly). `(0, 0)` = no stretch.
#[derive(Clone, Copy, Default)]
struct Justify {
    extra: u16,
    rem: u16,
}

/// Render `layout` into `buf` at `origin`, clipped to `clip`, translated by `scroll`. `align`
/// positions each line within `avail` columns (the text box's content width): Start/Center/End
/// shift x; Justify stretches the inter-word gaps (last line + hard-break lines stay ragged).
/// `scroll`/`clip` come from the enclosing box; standalone callers pass `(0,0)` + the buffer rect.
pub(crate) fn render(
    layout: &LineLayout,
    measured: &Measured,
    buf: &mut Buffer,
    origin: Point,
    clip: Rect,
    scroll: Point,
    line_height: u16,
    align: Align,
    avail: u16,
    in_fg: crate::style::Color,
    in_bg: crate::style::Color,
) {
    let last_row = layout.lines.len().saturating_sub(1);
    for (row, line) in layout.lines.iter().enumerate() {
        let y = origin.y as i32 + row as i32 * line_height as i32 - scroll.y as i32;
        if y < 0 {
            continue;
        }

        let y = y as u16;
        if y < clip.origin.y || y >= clip.origin.y.saturating_add(clip.size.h) {
            continue; // line outside the vertical clip band
        }

        let (start, end) = (line.clusters.start, line.clusters.end);
        let slack = avail.saturating_sub(line.width);

        // Justify everything but the last line and paragraph-final (hard-break) lines, which stay
        // ragged — and never an ellipsized line. Else fall back to a positional x-offset.
        let justify_line = align == Align::Justify
            && line.ellipsis.is_none()
            && !line.hard_break
            && row != last_row;
        let mut jx = Justify::default();
        let mut x_off = 0i32;
        if justify_line {
            let gaps = count_gaps(measured, start, end);
            if gaps > 0 {
                jx = Justify { extra: slack / gaps, rem: slack % gaps };
            }
        } else {
            x_off = match align {
                Align::Center => (slack / 2) as i32,
                Align::End => slack as i32,
                Align::Start | Align::Justify => 0,
            };
        }

        let mut x = origin.x as i32 - scroll.x as i32 + x_off;

        // The ellipsis cut splits the line into head + marker + tail (tail empty for End,
        // head empty for Start). No ellipsis → the whole line is the head.
        let (head_end, tail_start) = match line.ellipsis {
            Some(c) => (c.head_end, c.tail_start),
            None => (end, end),
        };

        x = draw_clusters(measured, start, head_end, x, y, clip, buf, jx, in_fg, in_bg);
        if line.ellipsis.is_some() {
            if let Some((_, marker)) = &layout.ellipsis {
                x = draw_marker(marker, x, y, clip, buf, in_fg, in_bg);
            }
        }
        draw_clusters(measured, tail_start, end, x, y, clip, buf, Justify::default(), in_fg, in_bg);
    }
}

/// Count inter-word gaps (whitespace clusters) in `flat[from..to]` — the stretch points for
/// justification.
fn count_gaps(measured: &Measured, from: u32, to: u32) -> u16 {
    measured.clusters[from as usize..to as usize]
        .iter()
        .filter(|c| c.is_whitespace())
        .count() as u16
}

/// Draw `flat[from..to]` left-to-right starting at column `x`; returns the next `x`. When `jx`
/// is set, each whitespace cluster is widened to distribute justification slack.
fn draw_clusters(
    measured: &Measured,
    from: u32,
    to: u32,
    mut x: i32,
    y: u16,
    clip: Rect,
    buf: &mut Buffer,
    jx: Justify,
    in_fg: crate::style::Color,
    in_bg: crate::style::Color,
) -> i32 {
    let mut gap = 0u16;
    for c in &measured.clusters[from as usize..to as usize] {
        let w = c.width();
        if w == 0 {
            continue; // zero-width (break / combining-only) — nothing to place
        }
        if x >= 0 && in_clip_x(x as u16, clip) {
            buf.set_grapheme(x as u16, y, c.symbol(), w, resolve(measured.styles[c.style()], in_fg, in_bg));
        }
        x += w as i32;
        // Justify: pad after each gap (whitespace), the remainder spread over the first gaps.
        if (jx.extra > 0 || jx.rem > 0) && c.is_whitespace() {
            x += jx.extra as i32 + if gap < jx.rem { 1 } else { 0 };
            gap += 1;
        }
    }
    x
}

/// Replace a run style's inheritance placeholders with the inherited colors.
fn resolve(mut s: Style, in_fg: crate::style::Color, in_bg: crate::style::Color) -> Style {
    s.fg = s.fg.resolve_fg(in_fg, in_bg);
    s.bg = s.bg.resolve_bg(in_fg, in_bg);
    s
}

/// Draw the ellipsis marker grapheme-by-grapheme; returns the next `x`.
fn draw_marker(
    marker: &str,
    mut x: i32,
    y: u16,
    clip: Rect,
    buf: &mut Buffer,
    in_fg: crate::style::Color,
    in_bg: crate::style::Color,
) -> i32 {
    let style = resolve(Style::default(), in_fg, in_bg);
    for g in marker.graphemes(true) {
        let w = UnicodeWidthStr::width(g).min(2) as u8;
        if w > 0 && x >= 0 && in_clip_x(x as u16, clip) {
            buf.set_grapheme(x as u16, y, g, w, style);
        }
        x += w as i32;
    }
    x
}

fn in_clip_x(x: u16, clip: Rect) -> bool {
    x >= clip.origin.x && x < clip.origin.x.saturating_add(clip.size.w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RenderConfig;
    use crate::geom::Size;
    use crate::measure::measure;
    use crate::source::StaticText;
    use crate::text_style::{EllipsisPos, TextOverflow, TextStyle};
    use crate::wrap::wrap;

    fn full(cols: u16, rows: u16) -> Rect {
        Rect::new(Point::new(0, 0), Size::new(cols, rows))
    }

    #[test]
    fn renders_glyphs() {
        let m = measure(&StaticText::new("hi"), &RenderConfig::default());
        let ll = wrap(&m, &TextStyle::default(), 10, None, 1);
        let mut buf = Buffer::new(10, 1);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            full(10, 1),
            Point::new(0, 0),
            1,
            Align::Start,
            10,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "h");
        assert_eq!(buf.get(1, 0).unwrap().symbol.as_str(), "i");
    }

    #[test]
    fn renders_wrapped_lines() {
        let m = measure(&StaticText::new("hello world"), &RenderConfig::default());
        let ll = wrap(&m, &TextStyle::default(), 7, None, 1);
        let mut buf = Buffer::new(7, 2);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            full(7, 2),
            Point::new(0, 0),
            1,
            Align::Start,
            7,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "h"); // "hello" row 0
        assert_eq!(buf.get(0, 1).unwrap().symbol.as_str(), "w"); // "world" row 1
    }

    #[test]
    fn renders_ellipsis_marker() {
        let style = TextStyle {
            max_lines: Some(1),
            overflow: TextOverflow::Ellipsis {
                pos: EllipsisPos::End,
                marker: "…".into(),
            },
            ..TextStyle::default()
        };
        let m = measure(&StaticText::new("hellothere"), &RenderConfig::default());
        let ll = wrap(&m, &style, 5, None, 1); // "hell" + …
        let mut buf = Buffer::new(5, 1);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            full(5, 1),
            Point::new(0, 0),
            1,
            Align::Start,
            5,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "h");
        assert_eq!(buf.get(4, 0).unwrap().symbol.as_str(), "…"); // marker at col 4
    }

    #[test]
    fn justify_spreads_gaps() {
        use crate::text_style::{Align, Wrap};
        // "a b cc" @4 wraps to ["a b"(3), "cc"]. The FIRST line (non-last) justifies to 4: slack
        // 1 over 1 gap → the space widens by 1, pushing "b" flush to the right edge (col 3).
        let style = TextStyle { align: Align::Justify, wrap: Wrap::Wrap, ..TextStyle::default() };
        let m = measure(&StaticText::new("a b cc"), &RenderConfig::default());
        let ll = wrap(&m, &style, 4, None, 1);
        let mut buf = Buffer::new(4, 2);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            full(4, 2),
            Point::new(0, 0),
            1,
            Align::Justify,
            4,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "a");
        assert_eq!(buf.get(3, 0).unwrap().symbol.as_str(), "b"); // gap widened by 1 → flush right
        assert_eq!(buf.get(0, 1).unwrap().symbol.as_str(), "c"); // last line ragged-left
    }

    #[test]
    fn justify_skips_last_line() {
        use crate::text_style::{Align, Wrap};
        // Two lines; the LAST stays ragged (left). "aa bb cc" @5 → ["aa bb","cc"]; line 2 = "cc"
        // at col 0, not stretched.
        let style = TextStyle { align: Align::Justify, wrap: Wrap::Wrap, ..TextStyle::default() };
        let m = measure(&StaticText::new("aa bb cc"), &RenderConfig::default());
        let ll = wrap(&m, &style, 5, None, 1);
        let mut buf = Buffer::new(5, 2);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            full(5, 2),
            Point::new(0, 0),
            1,
            Align::Justify,
            5,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );
        assert_eq!(buf.get(0, 1).unwrap().symbol.as_str(), "c"); // last line ragged-left
    }

    #[test]
    fn align_end_right_aligns() {
        use crate::text_style::Align;
        let m = measure(&StaticText::new("hi"), &RenderConfig::default());
        let ll = wrap(&m, &TextStyle::default(), 5, None, 1);
        let mut buf = Buffer::new(5, 1);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            full(5, 1),
            Point::new(0, 0),
            1,
            Align::End,
            5,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );
        assert_eq!(buf.get(3, 0).unwrap().symbol.as_str(), "h"); // pushed right (slack 3)
        assert_eq!(buf.get(4, 0).unwrap().symbol.as_str(), "i");
    }

    #[test]
    fn scroll_shifts_left() {
        let m = measure(&StaticText::new("abcdef"), &RenderConfig::default());
        let ll = wrap(&m, &TextStyle::default(), 100, None, 1); // one line, no wrap
        let mut buf = Buffer::new(6, 1);
        render(
            &ll,
            &m,
            &mut buf,
            Point::new(0, 0),
            full(6, 1),
            Point::new(2, 0),
            1,
            Align::Start,
            6,
            crate::style::Color::Default,
            crate::style::Color::Default,
        );
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "c"); // scrolled past "ab"
    }
}
