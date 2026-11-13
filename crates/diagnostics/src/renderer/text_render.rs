use compact_str::CompactString;

use crate::annotated_string::AnnotatedString;

use super::{
    bbox::BBox,
    character_set::box_charset,
    padding::PaddingValue,
    point::Point,
    style::Style,
    terminal::Terminal,
    text_layout::{self, BreakRule, LayoutOptions},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TextStyle {
    word_break: bool,
    max_line: usize,
    trim_prefix: bool,
    min_width: usize,
    start_offset: usize,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            word_break: false,
            max_line: usize::MAX,
            trim_prefix: false,
            min_width: 20,
            start_offset: 0,
        }
    }
}

impl TextStyle {
    pub(crate) fn with_trim_prefix(mut self, trim_prefix: bool) -> Self {
        self.trim_prefix = trim_prefix;
        self
    }

    pub(crate) fn with_start_offset(mut self, start_offset: usize) -> Self {
        self.start_offset = start_offset;
        self
    }
}

impl Terminal {
    pub(super) fn render_text(
        &mut self,
        s: &AnnotatedString,
        bounds: BBox,
        text_style: TextStyle,
        z_index: u8,
        style: Style,
    ) -> BBox {
        let width = bounds.width().max(1);
        let measured = text_layout::measure(s, &self.theme);
        let lines = text_layout::layout(
            &measured,
            LayoutOptions {
                width,
                first_line_offset: text_style.start_offset,
                max_lines: text_style.max_line.max(1).min(bounds.height().max(1)),
                break_rule: if text_style.word_break {
                    BreakRule::Anywhere
                } else {
                    BreakRule::WordBoundary
                },
                trim_line_start: text_style.trim_prefix,
            },
        );
        let start_y = bounds.min.y();
        let mut max_x = bounds.min.x();

        for (i, line) in lines.iter().enumerate() {
            let y = start_y + i;
            if y >= bounds.max.y() {
                break;
            }
            let mut x = bounds.min.x();
            for cluster in &line.clusters {
                x = self.put_grapheme(
                    x,
                    y,
                    &cluster.text,
                    cluster.width,
                    z_index,
                    cluster.style.clone().unwrap_or_else(|| style.clone()),
                );
            }
            max_x = max_x.max(x.max(1) - 1);
        }
        let rendered_lines = lines.len().min(bounds.height());
        BBox::new(
            Point::new(bounds.min.x(), start_y),
            Point::new(
                max_x.max(text_style.min_width),
                start_y + rendered_lines.max(1) - 1,
            ),
        )
    }

    /// Returns the dimensions (width, height) the text would naturally occupy
    /// at a given width limit, without rendering anything.
    pub(super) fn measure_text(
        a: &AnnotatedString,
        max_width: usize,
        text_style: TextStyle,
    ) -> (usize, usize) {
        let lines = text_layout::layout(
            // Styles are irrelevant to measurement; only widths are computed.
            &text_layout::measure(a, &crate::theme::Theme::default()),
            LayoutOptions {
                width: max_width.max(1),
                first_line_offset: text_style.start_offset,
                max_lines: text_style.max_line.max(1),
                break_rule: if text_style.word_break {
                    BreakRule::Anywhere
                } else {
                    BreakRule::WordBoundary
                },
                trim_line_start: text_style.trim_prefix,
            },
        );
        (
            lines.iter().map(|line| line.width).max().unwrap_or(0),
            lines.len().max(1),
        )
    }

    pub(super) fn fit_position(
        position: Point,
        natural_width: usize,
        natural_height: usize,
        container: BBox,
    ) -> Point {
        // Shift left if overflowing right edge
        let x = if position.x() + natural_width > container.max.x() {
            container
                .max
                .x()
                .saturating_sub(natural_width)
                .max(container.min.x())
        } else {
            position.x()
        };

        // Shift up if overflowing bottom edge
        let y = if position.y() + natural_height > container.max.y() {
            container
                .max
                .y()
                .saturating_sub(natural_height)
                .max(container.min.y())
        } else {
            position.y()
        };

        Point::new(x, y)
    }

    pub(super) fn render_text_with_box(
        &mut self,
        title: Option<CompactString>,
        s: &AnnotatedString,
        bounds: BBox,
        mut text_style: TextStyle,
        z_index: u8,
        padding: PaddingValue,
        title_style: Style,
        content_style: Style,
        border_style: Option<Style>,
    ) -> BBox {
        let title = title.unwrap_or(CompactString::default());

        let max_width = if title.is_empty() {
            0usize
        } else {
            title.len() + 4
        };

        text_style.min_width = text_style.min_width.max(max_width);

        let content_bbox = bounds.pad(padding);
        let bbox = self.render_text(s, content_bbox, text_style, z_index, content_style.clone());
        let content_bbox = bbox.unpad(padding);

        let border_style = border_style.unwrap_or(content_style.clone());

        // Render top
        for x in content_bbox.min.x()..content_bbox.max.x() {
            self.put(
                x,
                content_bbox.min.y(),
                box_charset::HORIZONTAL,
                z_index,
                border_style.clone(),
            );
        }

        // Render right
        for y in content_bbox.min.y()..content_bbox.max.y() {
            self.put(
                content_bbox.min.x(),
                y,
                box_charset::VERTICAL,
                z_index,
                border_style.clone(),
            );
        }

        // Render bottom
        for x in content_bbox.min.x()..content_bbox.max.x() {
            self.put(
                x,
                content_bbox.max.y(),
                box_charset::HORIZONTAL,
                z_index,
                border_style.clone(),
            );
        }

        // Render left
        for y in content_bbox.min.y()..content_bbox.max.y() {
            self.put(
                content_bbox.max.x(),
                y,
                box_charset::VERTICAL,
                z_index,
                border_style.clone(),
            );
        }

        // render corners
        self.put(
            content_bbox.min.x(),
            content_bbox.min.y(),
            box_charset::TOP_LEFT_CORNER,
            z_index,
            border_style.clone(),
        );
        self.put(
            content_bbox.max.x(),
            content_bbox.min.y(),
            box_charset::TOP_RIGHT_CORNER,
            z_index,
            border_style.clone(),
        );
        self.put(
            content_bbox.max.x(),
            content_bbox.max.y(),
            box_charset::BOTTOM_RIGHT_CORNER,
            z_index,
            border_style.clone(),
        );
        self.put(
            content_bbox.min.x(),
            content_bbox.max.y(),
            box_charset::BOTTOM_LEFT_CORNER,
            z_index,
            border_style.clone(),
        );

        if !title.is_empty() {
            // ---TILE---
            let x = content_bbox.min.x() + 2;
            let y = content_bbox.min.y();
            self.put_str(x, y, " ", z_index, Style::default());
            let x = self.put_str(x + 1, y, title.as_str(), z_index, title_style);
            self.put_str(x, y, " ", z_index, Style::default());
        }
        return content_bbox;
    }
}
