//! Pass 5 - write a laid-out paragraph into the cell buffer.

use crate::cell::Buffer;
use crate::geom::{Point, Rect};
use crate::measure::Measured;
use crate::style::Style;
use crate::wrap::LineLayout;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Render `layout` into `buf` at `origin`, clipped to `clip`, translated by `scroll`.
///
/// Left-aligned for now (alignment, once added, is computed in `wrap` as a per-line x).
/// `scroll`/`clip` come from the enclosing box; standalone callers pass `(0,0)` + the
/// buffer rect.
pub(crate) fn render(
    layout: &LineLayout,
    measured: &Measured,
    buf: &mut Buffer,
    origin: Point,
    clip: Rect,
    scroll: Point,
    line_height: u16,
) {
    for (row, line) in layout.lines.iter().enumerate() {
        let y = origin.y as i32 + row as i32 * line_height as i32 - scroll.y as i32;
        if y < 0 {
            continue;
        }

        let y = y as u16;
        if y < clip.origin.y || y >= clip.origin.y.saturating_add(clip.size.h) {
            continue; // line outside the vertical clip band
        }

        let mut x = origin.x as i32 - scroll.x as i32;
        let (start, end) = (line.clusters.start, line.clusters.end);

        // The ellipsis cut splits the line into head + marker + tail (tail empty for End,
        // head empty for Start). No ellipsis → the whole line is the head.
        let (head_end, tail_start) = match line.ellipsis {
            Some(c) => (c.head_end, c.tail_start),
            None => (end, end),
        };

        x = draw_clusters(measured, start, head_end, x, y, clip, buf);
        if line.ellipsis.is_some() {
            if let Some((_, marker)) = &layout.ellipsis {
                x = draw_marker(marker, x, y, clip, buf);
            }
        }
        draw_clusters(measured, tail_start, end, x, y, clip, buf);
    }
}

/// Draw `flat[from..to]` left-to-right starting at column `x`; returns the next `x`.
fn draw_clusters(
    measured: &Measured,
    from: u32,
    to: u32,
    mut x: i32,
    y: u16,
    clip: Rect,
    buf: &mut Buffer,
) -> i32 {
    for c in &measured.clusters[from as usize..to as usize] {
        let w = c.width();
        if w == 0 {
            continue; // zero-width (break / combining-only) — nothing to place
        }
        if x >= 0 && in_clip_x(x as u16, clip) {
            buf.set_grapheme(x as u16, y, c.symbol(), w, measured.styles[c.style()]);
        }
        x += w as i32;
    }
    x
}

/// Draw the ellipsis marker grapheme-by-grapheme; returns the next `x`.
fn draw_marker(marker: &str, mut x: i32, y: u16, clip: Rect, buf: &mut Buffer) -> i32 {
    for g in marker.graphemes(true) {
        let w = UnicodeWidthStr::width(g).min(2) as u8;
        if w > 0 && x >= 0 && in_clip_x(x as u16, clip) {
            buf.set_grapheme(x as u16, y, g, w, Style::default());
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
        );
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "h");
        assert_eq!(buf.get(4, 0).unwrap().symbol.as_str(), "…"); // marker at col 4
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
        );
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "c"); // scrolled past "ab"
    }
}
