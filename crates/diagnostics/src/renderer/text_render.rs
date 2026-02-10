use crate::annotated_string::AnnotatedString;

use super::{bbox::BBox, point::Point, style::Style, terminal::Terminal};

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
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            overflow: None,
            alignment: Default::default(),
            word_break: false,
            max_line: usize::MAX,
            trim_prefix: false,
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
}

impl Terminal {
    pub(crate) fn render_text(
        &mut self,
        s: AnnotatedString,
        bounds: BBox,
        text_style: TextStyle,
        z_index: u8,
    ) -> BBox {
        let width = bounds.width();

        // Pass 1: collect all segments into a flat list of (text, style)
        // with total length known
        let runs: Vec<_> = s
            .into_iter()
            .map(|(s, style)| (s.to_string(), style))
            .collect();
        let total_len: usize = runs.iter().map(|(t, _)| t.len()).sum();

        // Pass 2: overflow / truncation
        let lines = if total_len <= width {
            vec![runs]
        } else {
            overflow_pass(
                runs,
                text_style.overflow,
                width,
                text_style.max_line.max(1),
                text_style.word_break,
                text_style.trim_prefix,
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
            for (text, style) in line_runs {
                if text.is_empty() {
                    continue;
                }
                x = self.put_str(x, y, text, z_index, style.clone().unwrap_or_default());
            }
            max_x = max_x.max(x);
        }

        let rendered_lines = lines.len().min(bounds.height());
        BBox::new(
            Point::new(bounds.min.x(), start_y),
            Point::new(max_x, start_y + rendered_lines),
        )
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
            line.push((tmp, runs[last_idx as usize].1.clone()));
            last_idx = *idx;
        }
        s.push(*c);
    }
    if !s.is_empty() {
        line.push((s, runs[last_idx as usize].1.clone()));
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
) -> Vec<Vec<(String, Option<Style>)>> {
    let mut buffer: Vec<(char, u16)> = vec![('\0', 0); max_width + 1];
    let mut new_runs: Vec<Vec<(String, Option<Style>)>> = vec![];
    let mut x = 0usize;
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
