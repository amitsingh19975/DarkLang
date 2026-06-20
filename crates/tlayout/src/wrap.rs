//! Passes 3, 4 — itemize into a box/glue stream, then greedy line-break + align.
//! Width-dependent; cacheable by (paragraph, available-width, style-hash).

use compact_str::CompactString;
use unicode_width::UnicodeWidthStr;

use crate::geom::Size;
use crate::measure::{BreakAfter, Cluster, Measured};
use crate::text_style::{BreakRule, EllipsisPos, TextOverflow, TextStyle, Whitespace, Wrap};
use std::ops::Range;

/// Minimum/maximum intrinsic content width, in cells. Width-independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MinMax {
    pub min: u16,
    pub max: u16,
}

/// A soft break opportunity before an item. Mandatory breaks are `Item::HardBreak`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakKind {
    None,
    Allowed,
    Hyphen,
}

/// A Knuth-model line item.
#[derive(Debug, Clone)]
pub enum Item {
    /// An unbreakable run of clusters (a word, or one CJK char).
    Box {
        clusters: Range<u32>,
        width: u16,
        break_before: BreakKind,
    },
    /// Whitespace: a break opportunity that hangs (is dropped) at a line end.
    Glue {
        clusters: Range<u32>,
        width: u16,
        collapsible: bool,
        /// Tab glue — width is resolved contextually (next tab stop) during the break loop.
        tab: bool,
    },
    /// A mandatory line break (`\n` etc). Width 0; `clusters` is its flat span.
    HardBreak { clusters: Range<u32> },
}

/// A run-segment placed on a line.
#[derive(Debug, Clone)]
pub struct Segment {
    pub run: u32,
    pub clusters: Range<u32>,
    pub x: u16,
    pub width: u16,
}

/// One laid-out visual line.
#[derive(Debug, Clone)]
pub struct Line {
    /// The line's clusters, as a range into the source `Measured::clusters`.
    pub clusters: Range<u32>,
    pub width: u16,
    /// Ended by a mandatory break (vs a soft wrap). Survives reflow.
    pub hard_break: bool,
    /// When set, render draws `clusters[start..head_end]` + marker + `clusters[tail_start..end]`.
    pub ellipsis: Option<EllipsisCut>,
}

/// How an ellipsized line renders. `End` → tail empty; `Start` → head empty; `Middle` → both partial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EllipsisCut {
    pub head_end: u32,
    pub tail_start: u32,
}

/// Output of passes ③④. The `size` is the content shape consumed by the layout protocol.
#[derive(Debug, Clone, Default)]
pub struct LineLayout {
    pub lines: Vec<Line>,
    pub size: Size,
    pub truncated: bool,
    pub ellipsis: Option<(EllipsisPos, CompactString)>,
}

/// Itemize a flat cluster slice into a box/glue/hard-break stream under the given policy.
/// Reads `Measured::clusters` directly — no resolved-style copy (render resolves StyleId).
pub(crate) fn itemize(clusters: &[Cluster], style: &TextStyle) -> Vec<Item> {
    let mut items = vec![];

    let mut box_start: Option<usize> = None;
    let mut box_width: usize = 0;
    let mut box_break_before = BreakKind::None;
    let mut pending = BreakKind::None;

    let flush = |end: usize,
                 items: &mut Vec<Item>,
                 box_start: &mut Option<usize>,
                 box_width: &mut usize,
                 box_break_before: BreakKind| {
        if let Some(s) = box_start {
            items.push(Item::Box {
                clusters: *s as u32..end as u32,
                width: *box_width as u16,
                break_before: box_break_before,
            });
            *box_start = None;
            *box_width = 0;
        }
    };

    let mut len = 0usize;
    for (i, fc) in clusters.iter().enumerate() {
        len += 1;

        if fc.is_break() {
            flush(
                i,
                &mut items,
                &mut box_start,
                &mut box_width,
                box_break_before,
            );
            items.push(Item::HardBreak {
                clusters: i as u32..(i + 1) as u32,
            });
            pending = BreakKind::None;
        } else if fc.is_whitespace() {
            flush(
                i,
                &mut items,
                &mut box_start,
                &mut box_width,
                box_break_before,
            );
            items.push(Item::Glue {
                clusters: i as u32..(i + 1) as u32,
                width: fc.width() as u16,
                collapsible: style.whitespace == Whitespace::Collapse,
                tab: false,
            });
            pending = BreakKind::None;
        } else {
            if box_start.is_none() {
                box_start = Some(i);
                box_break_before = pending;
                pending = BreakKind::None;
            }

            box_width += fc.width() as usize;
            let breakable =
                style.break_rule == BreakRule::Anywhere || fc.break_after() == BreakAfter::Allowed;

            if breakable {
                flush(
                    i + 1,
                    &mut items,
                    &mut box_start,
                    &mut box_width,
                    box_break_before,
                );
                pending = BreakKind::Allowed;
            }
        }
    }

    flush(
        len,
        &mut items,
        &mut box_start,
        &mut box_width,
        box_break_before,
    );

    return items;
}

/// Intrinsic content widths — an O(n) scan of the item stream, no wrapping.
pub(crate) fn intrinsic(measured: &Measured, style: &TextStyle) -> MinMax {
    let items = itemize(&measured.clusters, style);
    let mut min = 0u16;
    let mut max = 0u16;
    let mut seg = 0u16;
    let mut trailing_glue = 0u16;

    for item in items {
        match item {
            Item::Box { width, .. } => {
                seg += width;
                trailing_glue = 0;
                min = min.max(width);
            }
            Item::Glue { width, .. } => {
                seg += width;
                trailing_glue += width;
            }
            Item::HardBreak { .. } => {
                max = max.max(seg - trailing_glue);
                seg = 0;
                trailing_glue = 0;
            }
        }
    }

    max = max.max(seg - trailing_glue);
    MinMax { min, max }
}

fn fit_count(clusters: &[Cluster], budget: u16) -> (u32, u16) {
    let (mut count, mut w) = (0, 0u16);
    for c in clusters {
        if w + c.width() as u16 > budget {
            break;
        }

        w += c.width() as u16;
        count += 1;
    }

    (count, w)
}

/// Like [`fit_count`] but keeps the *last* clusters (for `Start`/`Middle` ellipsis).
fn fit_count_rev(clusters: &[Cluster], budget: u16) -> (u32, u16) {
    let (mut count, mut w) = (0, 0u16);
    for c in clusters.iter().rev() {
        if w + c.width() as u16 > budget {
            break;
        }

        w += c.width() as u16;
        count += 1;
    }

    (count, w)
}

/// A recorded break opportunity: where to end the line and where the next resumes.
struct BreakAt {
    width: u16,    // line width at the break (trailing glue excluded)
    line_end: u32, // flat index the line ends at (exclusive)
    resume: u32,   // flat index the next line resumes at (dropped glue is skipped over)
}

/// Greedy wrap to `avail` columns at the given line height.
pub(crate) fn wrap(
    measured: &Measured,
    style: &TextStyle,
    avail: u16,
    avail_h: Option<u16>,
    line_height: u16,
) -> LineLayout {
    let items = itemize(&measured.clusters, style);
    let mut lines = vec![];
    let mut width = 0u16;
    let mut trailing_glue = 0u16;
    let mut last_break: Option<BreakAt> = None;
    let mut i = 0usize;
    let soft_wrap = style.wrap == Wrap::Wrap;
    let mut box_offset: u32 = 0;
    let mut line_start: u32 = 0; // flat index where the current line begins

    while i < items.len() {
        match items[i] {
            Item::Box {
                width: _,
                ref clusters,
                break_before,
            } => {
                let start = clusters.start + box_offset;
                let remaining = &measured.clusters[start as usize..clusters.end as usize];
                let rem_w: u16 = remaining.iter().map(|c| c.width() as u16).sum();

                if soft_wrap && break_before == BreakKind::Allowed && box_offset == 0 {
                    // May break right before this box (no glue to drop).
                    last_break = Some(BreakAt {
                        width,
                        line_end: start,
                        resume: start,
                    });
                }

                if !soft_wrap || width + rem_w <= avail {
                    width += rem_w;
                    trailing_glue = 0;
                    box_offset = 0;
                    i += 1;
                } else if let Some(bp) = last_break.take().filter(|b| b.width > 0) {
                    // Break at the last opportunity. width == 0 there would mean an empty
                    // line (no progress) → fall through to emergency-split instead.
                    lines.push(Line {
                        clusters: line_start..bp.line_end,
                        width: bp.width,
                        hard_break: false,
                        ellipsis: None,
                    });
                    line_start = bp.resume;
                    width = 0;
                    trailing_glue = 0;
                } else {
                    // Emergency split: place the clusters that fit, carry the rest.
                    let budget = avail.saturating_sub(width);
                    let (mut n, mut w) = fit_count(remaining, budget);
                    if n == 0 {
                        n = 1; // force ≥1 cluster → guarantees progress (overflow by ≤1)
                        w = remaining[0].width() as u16;
                    }

                    width += w;
                    let placed_end = start + n;
                    lines.push(Line {
                        clusters: line_start..placed_end,
                        width,
                        hard_break: false,
                        ellipsis: None,
                    });

                    line_start = placed_end;
                    box_offset += n;
                    width = 0;
                    trailing_glue = 0;
                    last_break = None;

                    if box_offset as usize == clusters.len() {
                        box_offset = 0;
                        i += 1;
                    }
                }
            }
            Item::Glue {
                ref clusters,
                width: gw,
                ..
            } => {
                width += gw;
                trailing_glue += gw;
                // Breaking here drops the glue: line ends before it, resumes after it.
                last_break = Some(BreakAt {
                    width: width - trailing_glue,
                    line_end: clusters.start,
                    resume: clusters.end,
                });
                i += 1;
            }
            Item::HardBreak { ref clusters } => {
                lines.push(Line {
                    clusters: line_start..clusters.start,
                    width: width - trailing_glue,
                    hard_break: true,
                    ellipsis: None,
                });
                line_start = clusters.end; // skip over the break cluster
                width = 0;
                trailing_glue = 0;
                last_break = None;
                i += 1;
            }
        }
    }

    // Final line — only if it has content (a trailing '\n' is a terminator, not a blank line).
    if width - trailing_glue > 0 {
        lines.push(Line {
            clusters: line_start..measured.clusters.len() as u32,
            width: width - trailing_glue,
            hard_break: false,
            ellipsis: None,
        });
    }

    // Effective line limit = the tighter of explicit `max_lines` and the available height.
    let from_height = avail_h.map(|h| (h / line_height.max(1)).max(1));
    let limit = match (style.max_lines, from_height) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, None) => a,
        (None, b) => b,
    };

    let mut truncated = false;
    if let Some(n) = limit {
        if lines.len() > n as usize {
            lines.truncate(n as usize);
            truncated = true;
        }
    }

    // On truncation, ellipsize the last kept line (grapheme/wide-char safe via fit_count*).
    let mut ellipsis = None;
    if truncated {
        if let TextOverflow::Ellipsis { pos, marker } = &style.overflow {
            let marker_w = UnicodeWidthStr::width(marker.as_str()) as u16;

            if let Some(last) = lines.last_mut() {
                let (start, end) = (last.clusters.start, last.clusters.end);
                let cs = &measured.clusters[start as usize..end as usize];
                let budget = avail.saturating_sub(marker_w);

                let (cut, w) = match pos {
                    EllipsisPos::End => {
                        let (n, w) = fit_count(cs, budget);
                        (
                            EllipsisCut {
                                head_end: start + n,
                                tail_start: end,
                            },
                            w + marker_w,
                        )
                    }
                    EllipsisPos::Start => {
                        let (n, w) = fit_count_rev(cs, budget);
                        (
                            EllipsisCut {
                                head_end: start,
                                tail_start: end - n,
                            },
                            marker_w + w,
                        )
                    }
                    EllipsisPos::Middle => {
                        let (l, r) = (budget / 2, budget - budget / 2);
                        let (nl, wl) = fit_count(cs, l);
                        // tail from the clusters *after* the head → head/tail never overlap
                        let (nr, wr) = fit_count_rev(&cs[nl as usize..], r);
                        (
                            EllipsisCut {
                                head_end: start + nl,
                                tail_start: end - nr,
                            },
                            wl + marker_w + wr,
                        )
                    }
                };

                last.ellipsis = Some(cut);
                last.width = w;
            }

            ellipsis = Some((*pos, marker.clone()));
        }
    }

    let lines_len = lines.len();
    let max_w = lines.iter().map(|l| l.width).max().unwrap_or(0);
    LineLayout {
        lines,
        size: Size::new(max_w, (lines_len as u16) * line_height),
        truncated,
        ellipsis,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RenderConfig;
    use crate::measure::{Measured, measure};
    use crate::source::StaticText;
    use crate::text_style::{EllipsisPos, TextOverflow, TextStyle};

    #[test]
    fn intrinsic_of_empty_is_zero() {
        let mm = intrinsic(&Measured::default(), &TextStyle::default());
        assert_eq!(mm, MinMax { min: 0, max: 0 });
    }

    #[test]
    fn line_cluster_ranges() {
        // "hello world": clusters 0..10 ; space at index 5 dropped at the break.
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &TextStyle::default(),
            7,
            None,
            1,
        );
        assert_eq!(ll.lines[0].clusters, 0..5); // "hello"
        assert_eq!(ll.lines[1].clusters, 6..11); // "world" (space @5 skipped)
    }

    #[test]
    fn itemize_word_glue_word() {
        let m = measure(&StaticText::new("ab cd"), &RenderConfig::default());
        let items = itemize(&m.clusters, &TextStyle::default());
        // Box(ab), Glue, Box(cd)
        assert_eq!(items.len(), 3);
        assert!(matches!(items[0], Item::Box { width: 2, .. }));
        assert!(matches!(items[1], Item::Glue { .. }));
        assert!(matches!(items[2], Item::Box { width: 2, .. }));
    }

    #[test]
    fn intrinsic_word_and_space() {
        let m = measure(&StaticText::new("hello world"), &RenderConfig::default());
        let mm = intrinsic(&m, &TextStyle::default());
        assert_eq!(mm, MinMax { min: 5, max: 11 }); // longest word 5 ; "hello world" = 11
    }

    #[test]
    fn intrinsic_trailing_space_hangs() {
        let m = measure(&StaticText::new("ab "), &RenderConfig::default());
        let mm = intrinsic(&m, &TextStyle::default());
        assert_eq!(mm, MinMax { min: 2, max: 2 }); // trailing space trimmed from max
    }

    #[test]
    fn intrinsic_max_is_widest_segment() {
        let m = measure(&StaticText::new("ab\ncde"), &RenderConfig::default());
        let mm = intrinsic(&m, &TextStyle::default());
        assert_eq!(mm, MinMax { min: 3, max: 3 }); // segments "ab"(2) & "cde"(3) → max 3, min 3
    }

    #[test]
    fn wrap_breaks_at_space() {
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &TextStyle::default(),
            7,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 2);
        assert_eq!(ll.lines[0].width, 5); // "hello"
        assert_eq!(ll.lines[1].width, 5); // "world"
    }

    #[test]
    fn wrap_fits_one_line() {
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &TextStyle::default(),
            11,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 1);
        assert_eq!(ll.lines[0].width, 11);
    }

    #[test]
    fn wrap_blank_line_kept() {
        let ll = wrap(
            &measure(&StaticText::new("a\n\nb"), &RenderConfig::default()),
            &TextStyle::default(),
            80,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 3);
        assert_eq!(ll.lines[1].width, 0); // blank line survives
        assert!(ll.lines[0].hard_break);
    }

    #[test]
    fn wrap_size_is_maxwidth_by_linecount() {
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &TextStyle::default(),
            7,
            None,
            1,
        );
        assert_eq!(ll.size, Size::new(5, 2));
    }

    #[test]
    fn nowrap_one_line() {
        let style = TextStyle {
            wrap: crate::text_style::Wrap::NoWrap,
            ..TextStyle::default()
        };
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &style,
            5,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 1);
        assert_eq!(ll.lines[0].width, 11); // ignores avail=5
    }

    #[test]
    fn nowrap_still_breaks_on_newline() {
        let style = TextStyle {
            wrap: crate::text_style::Wrap::NoWrap,
            ..TextStyle::default()
        };
        let ll = wrap(
            &measure(&StaticText::new("a\nb"), &RenderConfig::default()),
            &style,
            80,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 2);
    }

    #[test]
    fn max_lines_truncates() {
        let style = TextStyle {
            max_lines: Some(1),
            ..TextStyle::default()
        };
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &style,
            5,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 1);
        assert!(ll.truncated);
    }

    #[test]
    fn max_lines_keeps_all_when_fits() {
        let style = TextStyle {
            max_lines: Some(3),
            ..TextStyle::default()
        };
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &style,
            5,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 2);
        assert!(!ll.truncated);
    }

    #[test]
    fn emergency_split_long_word() {
        let ll = wrap(
            &measure(&StaticText::new("abcdef"), &RenderConfig::default()),
            &TextStyle::default(),
            3,
            None,
            1,
        );
        assert_eq!(
            ll.lines.iter().map(|l| l.width).collect::<Vec<_>>(),
            vec![3, 3]
        );
    }

    #[test]
    fn emergency_split_after_space() {
        let ll = wrap(
            &measure(&StaticText::new("hi abcdefgh"), &RenderConfig::default()),
            &TextStyle::default(),
            4,
            None,
            1,
        );
        assert_eq!(
            ll.lines.iter().map(|l| l.width).collect::<Vec<_>>(),
            vec![2, 4, 4]
        );
    }

    #[test]
    fn never_overflows_avail() {
        let ll = wrap(
            &measure(
                &StaticText::new("abcdefghij klmno"),
                &RenderConfig::default(),
            ),
            &TextStyle::default(),
            4,
            None,
            1,
        );
        assert!(ll.lines.iter().all(|l| l.width <= 4)); // contained-by-default
    }

    #[test]
    fn ellipsis_marks_last_line() {
        let style = TextStyle {
            max_lines: Some(1),
            overflow: TextOverflow::Ellipsis {
                pos: EllipsisPos::End,
                marker: "…".into(),
            },
            ..TextStyle::default()
        };
        let ll = wrap(
            &measure(&StaticText::new("hello world"), &RenderConfig::default()),
            &style,
            7,
            None,
            1,
        );
        assert_eq!(ll.lines.len(), 1);
        assert!(ll.truncated);
        assert!(ll.lines[0].ellipsis.is_some());
        assert_eq!(ll.lines[0].clusters, 0..5); // "hello" fit in budget 6
        assert_eq!(ll.lines[0].width, 6); // 5 content + 1 marker
    }

    #[test]
    fn ellipsis_trims_content_for_marker() {
        let style = TextStyle {
            max_lines: Some(1),
            overflow: TextOverflow::Ellipsis {
                pos: EllipsisPos::End,
                marker: "…".into(),
            },
            ..TextStyle::default()
        };
        // "hellothere" (no spaces) emergency-splits at 5 → ["hello","there"], chop to 1, ellipsize
        let ll = wrap(
            &measure(&StaticText::new("hellothere"), &RenderConfig::default()),
            &style,
            5,
            None,
            1,
        );
        // clusters stays the full line; the cut records what render draws.
        assert_eq!(ll.lines[0].clusters, 0..5);
        assert_eq!(
            ll.lines[0].ellipsis,
            Some(EllipsisCut {
                head_end: 4,
                tail_start: 5
            }) // "hell" + … , tail empty
        );
        assert_eq!(ll.lines[0].width, 5); // 4 content + 1 marker
    }

    #[test]
    fn ellipsis_start_keeps_tail() {
        let style = TextStyle {
            max_lines: Some(1),
            overflow: TextOverflow::Ellipsis {
                pos: EllipsisPos::Start,
                marker: "…".into(),
            },
            ..TextStyle::default()
        };
        let ll = wrap(
            &measure(&StaticText::new("hellothere"), &RenderConfig::default()),
            &style,
            5,
            None,
            1,
        );
        // budget 4 → keep last 4 ("hell o"→"here"? line is "hello", tail "ello")
        assert_eq!(
            ll.lines[0].ellipsis,
            Some(EllipsisCut {
                head_end: 0,
                tail_start: 1
            }) // … + "ello"
        );
        assert_eq!(ll.lines[0].width, 5);
    }

    #[test]
    fn ellipsis_middle_keeps_both_ends() {
        let style = TextStyle {
            max_lines: Some(1),
            overflow: TextOverflow::Ellipsis {
                pos: EllipsisPos::Middle,
                marker: "…".into(),
            },
            ..TextStyle::default()
        };
        let ll = wrap(
            &measure(&StaticText::new("hellothere"), &RenderConfig::default()),
            &style,
            5,
            None,
            1,
        );
        // budget 4 → left 2 ("he"), right 2 ("lo") of the "hello" line
        assert_eq!(
            ll.lines[0].ellipsis,
            Some(EllipsisCut {
                head_end: 2,
                tail_start: 3
            }) // "he" + … + "lo"
        );
        assert_eq!(ll.lines[0].width, 5);
    }
}
