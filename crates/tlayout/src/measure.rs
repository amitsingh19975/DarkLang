//! Passes 1, 2 - itemize + measure. Width-independent; cacheable by (content, render-config).

use crate::config::RenderConfig;
use crate::source::TextSource;
use crate::style::Style;
use compact_str::CompactString;
use std::collections::HashMap;
use std::ops::Range;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Bidi embedding level. 0 = LTR. Wired now; computed when bidi lands.
pub type BidiLevel = u8;

/// UAX#14 SOFT break opportunity after a glyph. Mandatory breaks are `Cluster::Break`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakAfter {
    Prohibited,
    Allowed,
}

/// One unit of the measured stream: a rendered glyph cluster, or a mandatory line break.
///
/// Breaks are first-class (not an attribute) so leading / consecutive / blank lines are
/// representable. A `Break` carries its source bytes (provenance) but is never rendered.
#[derive(Debug, Clone)]
pub enum Cluster {
    Glyph {
        byte_range: Range<usize>,
        width: u8,
        break_after: BreakAfter,
        /// Whitespace (space, tab, …) — becomes Glue at wrap, hangs at line ends.
        whitespace: bool,
        /// The grapheme string, for rendering (kept alongside `byte_range`).
        symbol: CompactString,
        /// Interned style — indexes into `Measured::styles`.
        style: StyleId,
        /// Bidi embedding level (UAX#9): even = LTR, odd = RTL. 0 until bidi lands.
        level: BidiLevel,
    },
    Break {
        byte_range: Range<usize>,
    },
}

impl Cluster {
    /// Display width in columns; a break is zero-width.
    pub fn width(&self) -> u8 {
        match self {
            Cluster::Glyph { width, .. } => *width,
            Cluster::Break { .. } => 0,
        }
    }

    /// The source byte range this unit covers.
    pub fn byte_range(&self) -> Range<usize> {
        match self {
            Cluster::Glyph { byte_range, .. } | Cluster::Break { byte_range } => byte_range.clone(),
        }
    }

    /// The soft break opportunity after this unit (a `Break` is not a soft opportunity).
    pub fn break_after(&self) -> BreakAfter {
        match self {
            Cluster::Glyph { break_after, .. } => *break_after,
            Cluster::Break { .. } => BreakAfter::Prohibited,
        }
    }

    /// Whether this is a mandatory line break.
    pub fn is_break(&self) -> bool {
        matches!(self, Cluster::Break { .. })
    }

    /// Whether this is a whitespace glyph. Breaks are not whitespace.
    pub fn is_whitespace(&self) -> bool {
        matches!(
            self,
            Cluster::Glyph {
                whitespace: true,
                ..
            }
        )
    }

    /// The grapheme string (empty for a break).
    pub fn symbol(&self) -> &str {
        match self {
            Cluster::Glyph { symbol, .. } => symbol,
            Cluster::Break { .. } => "",
        }
    }

    /// Interned style id (0 = default, used for breaks too — they aren't rendered).
    pub fn style(&self) -> StyleId {
        match self {
            Cluster::Glyph { style, .. } => *style,
            Cluster::Break { .. } => 0,
        }
    }

    /// Bidi embedding level (even = LTR, odd = RTL). Breaks take the base level 0.
    pub fn level(&self) -> BidiLevel {
        match self {
            Cluster::Glyph { level, .. } => *level,
            Cluster::Break { .. } => 0,
        }
    }
}

pub type StyleId = usize;

/// Output of passes 1, 2 — a FLAT cluster stream + an interned style palette
/// (`Cluster::style()` indexes into `styles`). Runs aren't stored: a terminal has no
/// per-run shaping, and style/level runs are derivable from the flat stream.
#[derive(Debug, Clone, Default)]
pub struct Measured {
    pub styles: Vec<Style>,
    pub clusters: Vec<Cluster>,
}

/// Resolve the visual style at a byte `offset`: the first span containing it, or
/// the default style for gaps. Spans are assumed sorted + non-overlapping; a linear
/// scan is fine at terminal scale.
fn style_at(spans: &[(Range<usize>, Style)], offset: usize) -> Style {
    for (range, style) in spans {
        if range.start <= offset && offset < range.end {
            return *style;
        }
    }
    Style::default()
}

/// Line-break control graphemes (UAX#14 mandatory breaks). These never become
/// clusters — they end a line. CRLF is a single grapheme cluster (UAX#29).
fn is_line_break(g: &str) -> bool {
    matches!(
        g,
        "\n" | "\r" | "\r\n" | "\u{000B}" | "\u{000C}" | "\u{0085}" | "\u{2028}" | "\u{2029}"
    )
}

/// Itemize the source into style/level runs, then segment + measure each cluster.
///
/// Style policy (wrap/break/whitespace) is *not* consulted here — that is the wrap
/// pass — so this output is cacheable independent of `TextStyle`.
pub(crate) fn measure(source: &dyn TextSource, config: &RenderConfig) -> Measured {
    let _ = config; // ControlPolicy applied in a later layer
    let text = source.text();

    // Break opportunities (UAX#14) computed over the WHOLE text — line breaking is
    // context-sensitive across grapheme/run boundaries, so never compute per-slice.
    // Keyed by the byte index *after* the break (i.e. a cluster's `end`).
    let mut break_lines: HashMap<usize, unicode_linebreak::BreakOpportunity> = HashMap::new();

    for (index, op) in unicode_linebreak::linebreaks(&text) {
        // Skip the trailing (text.len(), Mandatory) end-of-text sentinel.
        if index == text.len() {
            continue;
        }

        break_lines.insert(index, op);
    }

    // Segment the whole text once: offsets stay absolute (correct provenance) and a
    // span boundary can never split a grapheme. Each cluster takes the style at its
    // START offset; consecutive same-style clusters group into one run.
    let mut styles: Vec<Style> = vec![Style::default()]; // id 0 = the default style
    let mut clusters: Vec<Cluster> = Vec::new();

    for (offset, g) in text.grapheme_indices(true) {
        let end = offset + g.len();

        // Hard line break? Interior breaks are crate-classified (UAX#14 Mandatory); the
        // trailing edge falls back to a grapheme check, since the end-of-text Mandatory
        // sentinel was skipped when building the map.
        let is_hard_break = matches!(
            break_lines.get(&end),
            Some(unicode_linebreak::BreakOpportunity::Mandatory)
        ) || (end == text.len() && is_line_break(g));

        if is_hard_break {
            // Mandatory break = a first-class entry (no glyph, width 0) so leading /
            // consecutive / blank lines survive.
            clusters.push(Cluster::Break {
                byte_range: offset..end,
            });
            continue;
        }

        // Cluster display width: combining marks → 0, wide (CJK/emoji) → 2, else 1.
        // (NOTE: ZWJ-emoji sequences can mis-sum here — revisited with a width override hook.)
        let width = UnicodeWidthStr::width(g).min(2) as u8;
        let style = style_at(source.spans(), offset);

        // Only SOFT opportunities live on glyphs; mandatory breaks are `Cluster::Break`.
        let break_after = match break_lines.get(&end) {
            Some(unicode_linebreak::BreakOpportunity::Allowed) => BreakAfter::Allowed,
            _ => BreakAfter::Prohibited,
        };

        clusters.push(Cluster::Glyph {
            byte_range: offset..end,
            width,
            break_after,
            whitespace: g.chars().all(char::is_whitespace),
            symbol: g.into(),
            style: intern(&mut styles, style),
            level: 0, // LTR until the bidi layer (unicode-bidi) assigns real levels
        });
    }

    Measured { styles, clusters }
}

/// Intern a style, returning its id (linear scan — terminal text has few distinct styles).
fn intern(styles: &mut Vec<Style>, s: Style) -> StyleId {
    match styles.iter().position(|x| *x == s) {
        Some(i) => i,
        None => {
            styles.push(s);
            styles.len() - 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Color;
    use crate::config::RenderConfig;
    use crate::source::StaticText;

    #[test]
    fn measure_graphemes_and_width() {
        let src = StaticText::new("a世b\u{0301}"); // 'a', '世'(wide), 'b'+combining accent
        let m = measure(&src, &RenderConfig::default());
        let cl = &m.clusters;
        assert_eq!(cl.len(), 3); // 'b' + accent = ONE cluster
        assert_eq!(
            cl.iter().map(|c| c.width()).collect::<Vec<_>>(),
            vec![1, 2, 1]
        );
        assert_eq!(cl[1].byte_range(), 1..4); // '世' = 3 bytes
    }

    #[test]
    fn splits_into_style_runs() {
        let red = Style {
            fg: Color::Ansi(1),
            ..Style::default()
        };
        let src = StaticText::new("abcd").with_span(0..2, red); // "ab" red, "cd" default
        let m = measure(&src, &RenderConfig::default());
        assert_eq!(m.clusters.len(), 4);
        assert_eq!(m.styles[m.clusters[0].style()], red); // 'a' styled
        assert_eq!(m.styles[m.clusters[2].style()], Style::default()); // 'c' default
        assert_eq!(m.styles.len(), 2); // default + red interned
    }

    #[test]
    fn provenance_stays_absolute_across_runs() {
        let red = Style {
            fg: Color::Ansi(1),
            ..Style::default()
        };
        let src = StaticText::new("abcd").with_span(0..2, red);
        let m = measure(&src, &RenderConfig::default());
        assert_eq!(m.clusters[2].byte_range(), 2..3); // 'c' at absolute byte 2
    }

    #[test]
    fn no_spans_is_single_default_run() {
        let m = measure(&StaticText::new("ab"), &RenderConfig::default());
        assert_eq!(m.styles, vec![Style::default()]); // only the default interned
        assert!(m.clusters.iter().all(|c| c.style() == 0)); // all default
    }

    #[test]
    fn break_after_space_is_allowed() {
        let m = measure(&StaticText::new("ab cd"), &RenderConfig::default());
        let cl = &m.clusters; // a b ' ' c d
        assert_eq!(cl[2].break_after(), BreakAfter::Allowed); // after the space
        assert_eq!(cl[0].break_after(), BreakAfter::Prohibited); // mid-word
        assert_eq!(cl[4].break_after(), BreakAfter::Prohibited); // last cluster: sentinel skipped
    }

    #[test]
    fn newline_is_a_break_entry() {
        let m = measure(&StaticText::new("a\nb"), &RenderConfig::default());
        let cl = &m.clusters;
        assert_eq!(cl.len(), 3); // a, Break, b
        assert!(cl[1].is_break());
        assert_eq!(cl[0].byte_range(), 0..1);
        assert_eq!(cl[2].byte_range(), 2..3); // 'b' at absolute byte 2
    }

    #[test]
    fn crlf_is_one_break() {
        let m = measure(&StaticText::new("a\r\nb"), &RenderConfig::default());
        let cl = &m.clusters;
        assert_eq!(cl.len(), 3); // a, Break(\r\n), b
        assert!(cl[1].is_break());
        assert_eq!(cl[1].byte_range(), 1..3); // \r\n = 2 bytes
    }

    #[test]
    fn consecutive_newlines_kept() {
        let m = measure(&StaticText::new("a\n\nb"), &RenderConfig::default());
        let breaks = m.clusters.iter().filter(|c| c.is_break()).count();
        assert_eq!(breaks, 2); // blank line preserved
    }

    #[test]
    fn leading_newline_kept() {
        let m = measure(&StaticText::new("\nb"), &RenderConfig::default());
        assert!(m.clusters[0].is_break()); // empty first line preserved
    }
}
