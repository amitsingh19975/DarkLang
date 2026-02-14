use compact_str::CompactString;

use crate::annotated_string::AnnotatedString;

use super::{
    bbox::BBox,
    character_set::box_charset,
    padding::PaddingValue,
    point::Point,
    style::{Color, Style},
    terminal::Terminal,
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

impl Terminal {
    pub(crate) fn render_text(
        &mut self,
        s: &AnnotatedString,
        bounds: BBox,
        text_style: TextStyle,
        z_index: u8,
        style: Style,
    ) -> BBox {
        let width = bounds.width().max(text_style.min_width);

        // Pass 1: collect all segments into a flat list of (text, style)
        // with total length known
        let runs: Vec<_> = s
            .iter()
            .map(|(s, style)| (s.to_string(), style.clone()))
            .collect();
        let total_len: usize = runs.iter().map(|(t, _)| t.len()).sum();

        // Pass 2: overflow / truncation
        let lines = if total_len + text_style.start_offset <= width {
            vec![runs]
        } else {
            overflow_pass(
                runs,
                text_style.overflow,
                width,
                text_style.max_line.max(1),
                text_style.word_break,
                text_style.trim_prefix,
                text_style.start_offset,
            )
        };

        // Pass 3 + 4: align and write each line
        let start_y = bounds.min.y();
        let mut max_x = bounds.min.x();

        for (i, line_runs) in lines.iter().enumerate() {
            let y = start_y + i;
            if y >= bounds.max.y() {
                break;
            }

            let line_len: usize = line_runs.iter().map(|(t, _)| t.len()).sum();

            let x_offset = match text_style.alignment {
                TextAlignment::Left => 0,
                TextAlignment::Right => width.saturating_sub(line_len),
                TextAlignment::Center => width.saturating_sub(line_len) / 2,
            };

            let mut x = bounds.min.x() + x_offset;
            for (text, t_style) in line_runs {
                if text.is_empty() {
                    continue;
                }
                x = self.put_str(
                    x,
                    y,
                    text,
                    z_index,
                    t_style.clone().unwrap_or(style.clone()),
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
        Self::measure_text_helper(
            a,
            max_width,
            text_style.word_break,
            text_style.trim_prefix,
            text_style.max_line,
            text_style.start_offset,
        )
    }

    fn measure_text_helper(
        a: &AnnotatedString,
        max_width: usize,
        word_break: bool,
        trim_prefix: bool,
        max_line: usize,
        start_offset: usize,
    ) -> (usize, usize) {
        let mut current_line_len = start_offset;
        let mut max_line_len = 0usize;
        let mut lines = 1usize;
        let mut last_space: Option<usize> = None;
        let mut at_line_start = true;

        let new_line = |current_line_len: &mut usize,
                        max_line_len: &mut usize,
                        lines: &mut usize,
                        last_space: &mut Option<usize>,
                        at_line_start: &mut bool| {
            *max_line_len = (*max_line_len).max(*current_line_len);
            *current_line_len = 0;
            *lines += 1;
            *last_space = None;
            *at_line_start = true;
        };

        'outer: for (_, (text, _)) in a.iter().enumerate() {
            for c in text.chars() {
                if lines > max_line {
                    break 'outer;
                }

                if c == '\n' {
                    new_line(
                        &mut current_line_len,
                        &mut max_line_len,
                        &mut lines,
                        &mut last_space,
                        &mut at_line_start,
                    );
                    continue;
                }

                if trim_prefix && at_line_start && (c == ' ' || c == '\t') {
                    continue;
                }
                at_line_start = false;

                if c == ' ' || c == '\t' {
                    last_space = Some(current_line_len);
                }

                if current_line_len >= max_width {
                    if !word_break {
                        // wrap at last word boundary
                        let carry = current_line_len - last_space.unwrap_or(current_line_len);
                        new_line(
                            &mut current_line_len,
                            &mut max_line_len,
                            &mut lines,
                            &mut last_space,
                            &mut at_line_start,
                        );
                        current_line_len = carry;
                    } else {
                        // hard wrap
                        new_line(
                            &mut current_line_len,
                            &mut max_line_len,
                            &mut lines,
                            &mut last_space,
                            &mut at_line_start,
                        );
                    }
                }

                current_line_len += 1;
            }
        }

        max_line_len = max_line_len.max(current_line_len);
        (max_line_len, lines)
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

    pub(crate) fn render_text_with_box(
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

fn flush_line(
    new_runs: &mut Vec<Vec<(String, Option<Style>)>>,
    x: &mut usize,
    buffer: &mut [(char, u16)],
    runs: &[(String, Option<Style>)],
) {
    let mut line: Vec<(String, Option<Style>)> = vec![];
    if *x == 0 {
        new_runs.push(line);
        return;
    }
    let mut s = String::new();
    let mut last_idx = buffer[0].1;
    for (c, idx) in &buffer[..*x] {
        if last_idx != *idx {
            let tmp = std::mem::replace(&mut s, String::new());
            let style = if last_idx as usize >= runs.len() {
                None
            } else {
                runs[last_idx as usize].1.clone()
            };
            line.push((tmp, style));
            last_idx = *idx;
        }
        s.push(*c);
    }
    if !s.is_empty() {
        let style = if last_idx as usize >= runs.len() {
            None
        } else {
            runs[last_idx as usize].1.clone()
        };
        line.push((s, style));
    }
    new_runs.push(line);
    // Clear consumed portion of buffer
    buffer[..*x].fill((0 as char, 0));
    *x = 0;
}

fn apply_overflow_to_line(
    line: &[(char, u16)],
    len: usize,
    overflow: Overflow,
    max_width: usize,
    runs: &[(String, Option<Style>)],
) -> Vec<(String, Option<Style>)> {
    if len <= max_width {
        // Re-flush as-is
        let mut s = String::new();
        let mut result = vec![];
        if len == 0 {
            return result;
        }
        let mut last_idx = line[0].1;
        for (c, idx) in &line[..len] {
            if last_idx != *idx {
                let tmp = std::mem::replace(&mut s, String::new());
                result.push((tmp, runs[last_idx as usize].1.clone()));
                last_idx = *idx;
            }
            s.push(*c);
        }
        if !s.is_empty() {
            result.push((s, runs[last_idx as usize].1.clone()));
        }
        return result;
    }

    const ELLIPSIS: &str = "...";
    const E_LEN: usize = 3;

    if max_width <= E_LEN {
        // Not enough room for ellipsis — hard truncate
        let mut s = String::new();
        for (c, _) in &line[..max_width] {
            s.push(*c);
        }
        return vec![(s, None)];
    }

    let room = max_width - E_LEN;

    // Build the truncated sequence of (char, run_idx)
    let truncated: Vec<(char, u16)> = match overflow {
        Overflow::End => {
            let mut v: Vec<(char, u16)> = line[..room].to_vec();
            for c in ELLIPSIS.chars() {
                v.push((c, u16::MAX));
            }
            v
        }
        Overflow::Start => {
            let mut v: Vec<(char, u16)> = vec![];
            for c in ELLIPSIS.chars() {
                v.push((c, u16::MAX));
            }
            v.extend_from_slice(&line[len - room..len]);
            v
        }
        Overflow::Middle => {
            let left = room / 2;
            let right = room - left;
            let mut v: Vec<(char, u16)> = line[..left].to_vec();
            for c in ELLIPSIS.chars() {
                v.push((c, u16::MAX));
            }
            v.extend_from_slice(&line[len - right..len]);
            v
        }
    };

    // Convert truncated (char, run_idx) sequence back into styled runs
    let mut result: Vec<(String, Option<Style>)> = vec![];
    let mut s = String::new();
    let mut last_idx = truncated[0].1;
    for (c, idx) in &truncated {
        if last_idx != *idx {
            let style = if last_idx == u16::MAX {
                None
            } else {
                runs[last_idx as usize].1.clone()
            };
            result.push((std::mem::take(&mut s), style));
            last_idx = *idx;
        }
        s.push(*c);
    }
    if !s.is_empty() {
        let style = if last_idx == u16::MAX {
            None
        } else {
            runs[last_idx as usize].1.clone()
        };
        result.push((s, style));
    }
    result
}

fn overflow_pass(
    runs: Vec<(String, Option<Style>)>,
    overflow: Option<Overflow>,
    max_width: usize,
    max_line: usize,
    word_break: bool,
    trim_prefix: bool,
    start_offset: usize,
) -> Vec<Vec<(String, Option<Style>)>> {
    let mut buffer: Vec<(char, u16)> = vec![('\0', 0); max_width + 1];
    buffer[..start_offset].fill((' ', u16::MAX));
    let mut new_runs: Vec<Vec<(String, Option<Style>)>> = vec![];
    let mut x = start_offset;
    let mut last_space: Option<usize> = None;
    let mut pending_carry: Vec<(char, u16)> = vec![];
    let mut at_line_start = true;
    // When Some, we've hit max_line and are just collecting remaining chars
    // so overflow can be applied to the last line.
    let mut overflow_collect: Option<Vec<(char, u16)>> = None;

    macro_rules! push_char {
        ($c:expr, $rid:expr) => {{
            if let Some(ref mut col) = overflow_collect {
                col.push(($c, $rid as u16));
            } else if trim_prefix && at_line_start && ($c == ' ' || $c == '\t') {
                // skip leading whitespace
            } else {
                at_line_start = false;
                if $c == ' ' || $c == '\t' {
                    last_space = Some(x);
                }
                buffer[x] = ($c, $rid as u16);
                x += 1;
            }
        }};
    }

    macro_rules! do_flush {
        () => {{
            flush_line(&mut new_runs, &mut x, &mut buffer, &runs);
            last_space = None;
            at_line_start = true;
            if overflow_collect.is_none() && new_runs.len() >= max_line {
                overflow_collect = Some(vec![]);
            }
        }};
    }

    for (rid, (str, _)) in runs.iter().enumerate() {
        if !pending_carry.is_empty() {
            for (c, orig_rid) in pending_carry.drain(..) {
                if overflow_collect.is_none() && x >= max_width {
                    if !word_break {
                        let carry_start = last_space.map(|sp| sp + 1).unwrap_or(x);
                        let mut tmp_carry: Vec<(char, u16)> = buffer[carry_start..x].to_vec();
                        x = last_space.unwrap_or(x);
                        do_flush!();
                        for (cc, cr) in tmp_carry.drain(..) {
                            push_char!(cc, cr);
                        }
                    } else {
                        do_flush!();
                    }
                }
                push_char!(c, orig_rid);
            }
        }

        for c in str.chars() {
            if c == '\n' {
                if overflow_collect.is_none() {
                    do_flush!();
                }
                continue;
            }

            if overflow_collect.is_none() && x >= max_width {
                if !word_break {
                    let carry_start = last_space.map(|sp| sp + 1).unwrap_or(x);
                    pending_carry.extend_from_slice(&buffer[carry_start..x]);
                    x = last_space.unwrap_or(x);
                    do_flush!();
                    for (cc, cr) in pending_carry.drain(..) {
                        if overflow_collect.is_none() && x >= max_width {
                            do_flush!();
                        }
                        push_char!(cc, cr);
                    }
                } else {
                    do_flush!();
                }
            }

            push_char!(c, rid);
        }
    }

    // Flush any remaining buffer content
    if x > 0 {
        if overflow_collect.is_none() && new_runs.len() < max_line {
            flush_line(&mut new_runs, &mut x, &mut buffer, &runs);
        } else {
            // The buffer content is the overflow remainder
            if overflow_collect.is_none() {
                overflow_collect = Some(vec![]);
            }
            if let Some(ref mut col) = overflow_collect {
                col.extend_from_slice(&buffer[..x]);
            }
        }
    }

    // Apply overflow to the last line using the collected remainder
    if let (Some(overflow), Some(col)) = (overflow, overflow_collect) {
        if let Some(last) = new_runs.last_mut() {
            // Reconstruct last line as (char, run_idx) then append remainder
            let mut full: Vec<(char, u16)> = vec![];
            for (text, style) in last.iter() {
                let rid = runs
                    .iter()
                    .enumerate()
                    .find(|(_, (_, s))| s == style)
                    .map(|(i, _)| i)
                    .unwrap_or(0) as u16;
                for c in text.chars() {
                    full.push((c, rid));
                }
            }
            // Append all the chars that didn't fit
            full.extend(col);
            *last = apply_overflow_to_line(&full, full.len(), overflow, max_width, &runs);
        }
    }

    new_runs
}
