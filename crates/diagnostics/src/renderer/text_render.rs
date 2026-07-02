use compact_str::CompactString;

use crate::annotated_string::AnnotatedString;

use super::{
    bbox::BBox,
    character_set::box_charset,
    padding::PaddingValue,
    point::Point,
    style::Style,
    terminal::Terminal,
    text_layout::{self, BreakRule, Cluster, LayoutOptions},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Overflow {
    /// Truncate from the start: "...ello world"
    Start,
    /// Truncate from the middle: "hel...orld"
    Middle,
    /// Truncate from the end: "hello wor..."
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(crate) enum TextAlignment {
    #[default]
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TextStyle {
    overflow: Option<Overflow>,
    alignment: TextAlignment,
    word_break: bool,
    max_line: usize,
    trim_prefix: bool,
    min_width: usize,
    start_offset: usize,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            overflow: None,
            alignment: Default::default(),
            word_break: false,
            max_line: usize::MAX,
            trim_prefix: false,
            min_width: 20,
            start_offset: 0,
        }
    }
}

impl TextStyle {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_overflow(mut self, overflow: Overflow) -> Self {
        self.overflow = Some(overflow);
        self
    }

    pub(crate) fn with_alignment(mut self, alignment: TextAlignment) -> Self {
        self.alignment = alignment;
        self
    }

    pub(crate) fn with_word_break(mut self, word_break: bool) -> Self {
        self.word_break = word_break;
        self
    }

    pub(crate) fn with_max_line(mut self, max_line: usize) -> Self {
        self.max_line = max_line;
        self
    }

    pub(crate) fn with_trim_prefix(mut self, trim_prefix: bool) -> Self {
        self.trim_prefix = trim_prefix;
        self
    }

    pub(crate) fn with_min_width(mut self, min_width: usize) -> Self {
        self.min_width = min_width;
        self
    }

    pub(crate) fn with_start_offset(mut self, start_offset: usize) -> Self {
        self.start_offset = start_offset;
        self
    }
}

fn ellipsize(lines: &mut [text_layout::Line], width: usize, overflow: Overflow, style: Style) {
    let Some(line) = lines.last_mut() else { return };
    let marker_width = 3;
    let budget = width.saturating_sub(marker_width);
    match overflow {
        Overflow::End => {
            while line.width > budget {
                let Some(cluster) = line.clusters.pop() else {
                    break;
                };
                line.width = line.width.saturating_sub(cluster.width);
            }
            line.clusters.push(ellipsis_cluster(style));
        }
        Overflow::Start => {
            while line.width > budget && !line.clusters.is_empty() {
                let cluster = line.clusters.remove(0);
                line.width = line.width.saturating_sub(cluster.width);
            }
            line.clusters.insert(0, ellipsis_cluster(style));
        }
        Overflow::Middle => {
            let mut left = Vec::new();
            let mut right = Vec::new();
            let (left_budget, right_budget) = (budget / 2, budget - budget / 2);
            let mut used = 0;
            for cluster in &line.clusters {
                if used + cluster.width > left_budget {
                    break;
                }
                used += cluster.width;
                left.push(cluster.clone());
            }
            used = 0;
            for cluster in line.clusters.iter().rev() {
                if used + cluster.width > right_budget {
                    break;
                }
                used += cluster.width;
                right.push(cluster.clone());
            }
            right.reverse();
            left.push(ellipsis_cluster(style));
            left.extend(right);
            line.clusters = left;
        }
    }
    line.width = line.clusters.iter().map(|cluster| cluster.width).sum();
}

fn ellipsis_cluster(style: Style) -> Cluster {
    Cluster {
        text: "...".to_owned(),
        byte_range: 0..0,
        width: 3,
        style: Some(style),
        whitespace: false,
        hard_break: false,
        break_after: false,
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
        let mut lines = text_layout::layout(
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
        let rendered_clusters: usize = lines.iter().map(|line| line.clusters.len()).sum();
        let source_clusters = measured
            .clusters
            .iter()
            .filter(|cluster| !cluster.hard_break)
            .count();
        if rendered_clusters < source_clusters && text_style.overflow.is_some() {
            ellipsize(
                &mut lines,
                width,
                text_style.overflow.unwrap(),
                style.clone(),
            );
        }

        let start_y = bounds.min.y();
        let mut max_x = bounds.min.x();

        for (i, line) in lines.iter().enumerate() {
            let y = start_y + i;
            if y >= bounds.max.y() {
                break;
            }
            let x_offset = match text_style.alignment {
                TextAlignment::Left => 0,
                TextAlignment::Right => width.saturating_sub(line.width),
                TextAlignment::Center => width.saturating_sub(line.width) / 2,
            };
            let mut x = bounds.min.x() + x_offset;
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
