//! Unicode-aware terminal text measurement and line breaking.
//!
//! Source offsets remain UTF-8 byte offsets; layout positions are terminal
//! cells. Grapheme segmentation prevents markers and styles from splitting a
//! user-perceived character.

use std::{collections::HashMap, ops::Range};

use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::style::Style;
use crate::annotated_string::AnnotatedString;
use crate::theme::Theme;

#[derive(Debug, Clone)]
pub(crate) struct Cluster {
    pub(crate) text: String,
    pub(crate) byte_range: Range<usize>,
    pub(crate) width: usize,
    pub(crate) style: Option<Style>,
    pub(crate) whitespace: bool,
    pub(crate) hard_break: bool,
    pub(crate) break_after: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct MeasuredText {
    pub(crate) clusters: Vec<Cluster>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Line {
    pub(crate) clusters: Vec<Cluster>,
    pub(crate) width: usize,
    pub(crate) hard_break: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BreakRule {
    WordBoundary,
    Anywhere,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LayoutOptions {
    pub(crate) width: usize,
    pub(crate) first_line_offset: usize,
    pub(crate) max_lines: usize,
    pub(crate) break_rule: BreakRule,
    pub(crate) trim_line_start: bool,
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            width: 80,
            first_line_offset: 0,
            max_lines: usize::MAX,
            break_rule: BreakRule::WordBoundary,
            trim_line_start: false,
        }
    }
}

pub(crate) fn measure(text: &AnnotatedString, theme: &Theme) -> MeasuredText {
    let mut plain = String::new();
    let mut spans = Vec::new();
    for segment in text {
        let start = plain.len();
        plain.push_str(segment.text);
        spans.push((start..plain.len(), theme.resolve(segment.annotation)));
    }

    let breaks: HashMap<usize, unicode_linebreak::BreakOpportunity> =
        unicode_linebreak::linebreaks(&plain).collect();
    let mut clusters = Vec::new();
    for (start, grapheme) in plain.grapheme_indices(true) {
        let end = start + grapheme.len();
        let hard_break = matches!(
            grapheme,
            "\n" | "\r" | "\r\n" | "\u{000B}" | "\u{000C}" | "\u{0085}" | "\u{2028}" | "\u{2029}"
        );
        let style = spans
            .iter()
            .find(|(range, _)| range.start <= start && start < range.end)
            .and_then(|(_, style)| style.clone());
        clusters.push(Cluster {
            text: grapheme.to_owned(),
            byte_range: start..end,
            width: if hard_break {
                0
            } else {
                UnicodeWidthStr::width(grapheme)
            },
            style,
            whitespace: !hard_break && grapheme.chars().all(char::is_whitespace),
            hard_break,
            break_after: matches!(
                breaks.get(&end),
                Some(unicode_linebreak::BreakOpportunity::Allowed)
                    | Some(unicode_linebreak::BreakOpportunity::Mandatory)
            ),
        });
    }
    MeasuredText { clusters }
}

pub(crate) fn layout(measured: &MeasuredText, options: LayoutOptions) -> Vec<Line> {
    let max_width = options.width.max(1);
    let mut lines = Vec::new();
    let mut current = Vec::new();
    let mut width = options.first_line_offset.min(max_width);
    let mut last_break: Option<usize> = None;

    let push_line =
        |lines: &mut Vec<Line>, clusters: &mut Vec<Cluster>, width: &mut usize, hard| {
            while clusters.last().is_some_and(|cluster| cluster.whitespace) {
                clusters.pop();
            }
            let content_width = clusters.iter().map(|cluster| cluster.width).sum();
            lines.push(Line {
                clusters: std::mem::take(clusters),
                width: content_width,
                hard_break: hard,
            });
            *width = 0;
        };

    for cluster in &measured.clusters {
        if lines.len() >= options.max_lines {
            break;
        }
        if cluster.hard_break {
            push_line(&mut lines, &mut current, &mut width, true);
            last_break = None;
            continue;
        }
        if options.trim_line_start && current.is_empty() && cluster.whitespace {
            continue;
        }

        if width + cluster.width > max_width && !current.is_empty() {
            if options.break_rule == BreakRule::WordBoundary {
                if let Some(split) = last_break.take() {
                    let mut carry = current.split_off(split + 1);
                    push_line(&mut lines, &mut current, &mut width, false);
                    while carry.first().is_some_and(|cluster| cluster.whitespace) {
                        carry.remove(0);
                    }
                    width = carry.iter().map(|cluster| cluster.width).sum();
                    current = carry;
                } else {
                    push_line(&mut lines, &mut current, &mut width, false);
                }
            } else {
                push_line(&mut lines, &mut current, &mut width, false);
            }
            if lines.len() >= options.max_lines {
                break;
            }
        }

        current.push(cluster.clone());
        width += cluster.width;
        if cluster.whitespace || (options.break_rule == BreakRule::Anywhere && cluster.break_after)
        {
            last_break = Some(current.len() - 1);
        }

        // Emergency-break a single grapheme wider than the available line.
        if width > max_width && current.len() == 1 {
            push_line(&mut lines, &mut current, &mut width, false);
            last_break = None;
        }
    }

    if lines.len() < options.max_lines && (!current.is_empty() || lines.is_empty()) {
        push_line(&mut lines, &mut current, &mut width, false);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &str, width: usize) -> Vec<String> {
        layout(
            &measure(&AnnotatedString::from(text), &Theme::default()),
            LayoutOptions {
                width,
                ..LayoutOptions::default()
            },
        )
        .into_iter()
        .map(|line| {
            line.clusters
                .into_iter()
                .map(|cluster| cluster.text)
                .collect()
        })
        .collect()
    }

    #[test]
    fn wraps_on_word_boundaries() {
        assert_eq!(lines("alpha beta gamma", 10), ["alpha", "beta gamma"]);
    }

    #[test]
    fn preserves_explicit_and_blank_lines() {
        assert_eq!(lines("one\n\nthree", 80), ["one", "", "three"]);
    }

    #[test]
    fn uses_terminal_width_for_wide_graphemes() {
        let measured = measure(&AnnotatedString::from("世a"), &Theme::default());
        assert_eq!(measured.clusters[0].width, 2);
        assert_eq!(lines("世a", 2), ["世", "a"]);
    }

    #[test]
    fn does_not_split_combining_graphemes() {
        let measured = measure(&AnnotatedString::from("e\u{301}x"), &Theme::default());
        assert_eq!(measured.clusters.len(), 2);
        assert_eq!(measured.clusters[0].text, "e\u{301}");
    }

    #[test]
    fn long_words_always_make_progress() {
        assert_eq!(lines("abcdefghij", 4), ["abcd", "efgh", "ij"]);
    }
}
