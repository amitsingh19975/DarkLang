//! De-warted text layout policy (pass ③ input).
//!
//! Orthogonal axes, correct defaults. Notably there is **no `newlines` property** —
//! `\n` is always a hard break (CSS's "newline → space" is dropped as a wart).

use compact_str::CompactString;

/// Whether text wraps to fit its box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Wrap {
    /// Greedy: each line takes as much as fits (fast, streaming).
    #[default]
    Wrap,
    /// Optimal (Knuth-Plass, ragged-right): minimize total raggedness across lines so no line
    /// is left awkwardly short. Slower (DP over break points).
    Balanced,
    NoWrap,
}

/// Where soft breaks are allowed. Both modes emergency-break over-long words
/// (text never overflows its box by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BreakRule {
    #[default]
    WordBoundary,
    Anywhere,
}

/// Whitespace handling. Collapses runs of spaces/tabs only — never line breaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Whitespace {
    #[default]
    Collapse,
    Preserve,
}

/// Inline alignment within the wrapped box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Align {
    #[default]
    Start,
    Center,
    End,
    Justify,
}

/// Where the ellipsis marker is placed when truncating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EllipsisPos {
    Start,
    Middle,
    #[default]
    End,
}

/// What happens to content that exceeds the box / `max_lines`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum TextOverflow {
    #[default]
    Clip,
    Ellipsis {
        pos: EllipsisPos,
        marker: CompactString,
    },
}

/// The full text layout policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextStyle {
    pub wrap: Wrap,
    pub break_rule: BreakRule,
    pub whitespace: Whitespace,
    pub align: Align,
    pub overflow: TextOverflow,
    pub max_lines: Option<u16>,
    pub indent: u16,
    pub tab_size: u16,
    pub word_spacing: i16,
    pub letter_spacing: i16,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            wrap: Wrap::default(),
            break_rule: BreakRule::default(),
            whitespace: Whitespace::default(),
            align: Align::default(),
            overflow: TextOverflow::default(),
            max_lines: None,
            indent: 0,
            tab_size: 4,
            word_spacing: 0,
            letter_spacing: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dewarted_defaults() {
        let t = TextStyle::default();
        assert_eq!(t.wrap, Wrap::Wrap);
        assert_eq!(t.break_rule, BreakRule::WordBoundary);
        assert_eq!(t.whitespace, Whitespace::Collapse);
        assert_eq!(t.align, Align::Start);
        assert_eq!(t.overflow, TextOverflow::Clip);
        assert_eq!(t.max_lines, None);
        assert_eq!(t.tab_size, 4);
    }

    #[test]
    fn ellipsis_defaults_to_end() {
        assert_eq!(EllipsisPos::default(), EllipsisPos::End);
    }
}
