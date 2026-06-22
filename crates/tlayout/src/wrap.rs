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

/// Wrap to `avail` columns at the given line height. Dispatches to the greedy or optimal
/// line-breaker per `style.wrap`, then applies the shared post-processing (height/`max_lines`
/// limit, ellipsis, size).
pub(crate) fn wrap(
    measured: &Measured,
    style: &TextStyle,
    avail: u16,
    avail_h: Option<u16>,
    line_height: u16,
) -> LineLayout {
    let mut lines = match style.wrap {
        Wrap::Balanced => optimal_lines(measured, style, avail),
        _ => greedy_lines(measured, style, avail),
    };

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

/// OPTIMAL (Knuth-Plass, ragged-right) line breaking — minimizes total raggedness
/// `Σ (avail − line_width)²` over every line except the last (the last line is free, so we
/// don't penalize a short final line). Produces the same `Line` shape as [`greedy_lines`].
///
/// Pipeline to implement (the DP is yours — say "write it" and I'll fill it):
///  1. `itemize(&measured.clusters, style)` → box / glue / hard-break stream (done).
///  2. Collect BREAK POINTS `b_0..b_n`: positions a line may end — after each `Glue` (the glue
///     is dropped at the break), before a `Box` with `break_before == Allowed`, mandatory at
///     each `HardBreak`, and the paragraph end. Record each point's flat cluster index +
///     resume index (glue skipped).
///  3. `width(i, j)` = content width between break points `i` and `j` with trailing glue
///     dropped. Precompute prefix sums of box+glue widths for O(1) lookup.
///  4. DP: `best[j] = min over feasible i<j of best[i] + cost(i, j)`, where
///     `cost(i, j) = ∞` if `width(i,j) > avail` (infeasible — unless a single over-long box
///     forces an emergency split), `0` if `j == n` (last line), else `(avail − width)²`.
///     Track `prev[j] = argmin` to reconstruct.
///  5. Walk `prev[]` back from `n` → the chosen break points → emit `Line`s (mind `hard_break`
///     on mandatory breaks; mirror greedy's cluster ranges).
///  6. Over-long boxes (`width > avail`): pre-split into `avail`-wide chunks with forced breaks,
///     exactly like greedy's emergency split, so the DP always has a feasible path.
///
fn optimal_lines(measured: &Measured, style: &TextStyle, avail: u16) -> Vec<Line> {
    let items = itemize(&measured.clusters, style);
    let avail = avail.max(1);
    let soft = style.wrap != Wrap::NoWrap; // Balanced is a soft-wrap mode
    let mut out: Vec<Line> = Vec::new();

    // Break each paragraph (run of items between hard breaks) independently — a hard break is a
    // forced line end, and the line before it carries no raggedness penalty.
    let mut para: Vec<Item> = Vec::new();
    let mut i = 0usize;
    loop {
        let at_end = i == items.len();
        let hb_at = match items.get(i) {
            Some(Item::HardBreak { clusters }) => Some(clusters.start),
            _ => None,
        };

        if at_end || hb_at.is_some() {
            if para.is_empty() {
                // A hard break with no preceding content → a blank line (survives reflow).
                if let Some(at) = hb_at {
                    out.push(Line { clusters: at..at, width: 0, hard_break: true, ellipsis: None });
                }
            } else {
                let pls = break_paragraph(&para, avail);
                let n = pls.len();
                for (k, (clusters, width)) in pls.into_iter().enumerate() {
                    out.push(Line {
                        clusters,
                        width,
                        hard_break: hb_at.is_some() && k + 1 == n, // last line ends the paragraph
                        ellipsis: None,
                    });
                }
                para.clear();
            }
            if at_end {
                break;
            }
            i += 1; // skip the hard-break cluster
            continue;
        }

        // Accumulate the item, pre-splitting an over-long box into ≤avail chunks (forced breaks)
        // so the DP always has a feasible path — mirrors greedy's emergency split.
        match &items[i] {
            Item::Box { clusters, width, break_before } if soft && *width > avail => {
                let cs = &measured.clusters[clusters.start as usize..clusters.end as usize];
                let (mut off, mut idx, mut first) = (clusters.start, 0usize, true);
                while idx < cs.len() {
                    let (mut n, mut w) = fit_count(&cs[idx..], avail);
                    if n == 0 {
                        n = 1; // force ≥1 cluster (a single cluster wider than avail overflows by ≤1)
                        w = cs[idx].width() as u16;
                    }
                    para.push(Item::Box {
                        clusters: off..off + n,
                        width: w,
                        break_before: if first { *break_before } else { BreakKind::Allowed },
                    });
                    off += n;
                    idx += n as usize;
                    first = false;
                }
            }
            other => para.push(other.clone()),
        }
        i += 1;
    }

    out
}

/// Optimal break of ONE paragraph (Box/Glue items, no hard breaks). Returns each line's flat
/// cluster range + width. Minimizes `Σ (avail − width)²` over all lines but the last via DP.
fn break_paragraph(items: &[Item], avail: u16) -> Vec<(Range<u32>, u16)> {
    const INF: u64 = u64::MAX / 4;
    let m = items.len();

    // Per-item width + glue flag + prefix sum of widths (for O(1) line width).
    let item_w = |it: &Item| -> u16 {
        match it {
            Item::Box { width, .. } | Item::Glue { width, .. } => *width,
            Item::HardBreak { .. } => 0,
        }
    };
    let is_glue = |it: &Item| matches!(it, Item::Glue { .. });
    let mut prefix = vec![0u32; m + 1]; // prefix[k] = Σ widths items[0..k]
    for k in 0..m {
        prefix[k + 1] = prefix[k] + item_w(&items[k]) as u32;
    }

    // Legal break points b in 0..=m: a line may END before item `b`.
    //   b == 0 / b == m always; after a Glue (items[b-1] is glue → glue hangs);
    //   before a Box flagged `break_before == Allowed`.
    let legal = |b: usize| -> bool {
        b == 0
            || b == m
            || is_glue(&items[b - 1])
            || matches!(items[b], Item::Box { break_before: BreakKind::Allowed, .. })
    };
    let pos: Vec<usize> = (0..=m).filter(|&b| legal(b)).collect();

    // Line content [s..e): width drops a trailing glue; clusters span the kept items.
    let line_width = |s: usize, e: usize| -> u32 {
        let mut w = prefix[e] - prefix[s];
        if e > s && is_glue(&items[e - 1]) {
            w -= item_w(&items[e - 1]) as u32;
        }
        w
    };
    let line_clusters = |s: usize, e: usize| -> Range<u32> {
        let start = match &items[s] {
            Item::Box { clusters, .. } | Item::Glue { clusters, .. } | Item::HardBreak { clusters } => clusters.start,
        };
        let end = match &items[e - 1] {
            // Drop a trailing glue from the cluster range too (resume after it next line).
            Item::Glue { clusters, .. } => clusters.start,
            Item::Box { clusters, .. } | Item::HardBreak { clusters } => clusters.end,
        };
        start..end
    };

    // cost(s,e): ∞ if it can't fit (unless a lone over-wide item, which must overflow); the
    // last line (e==m) is free; otherwise squared slack.
    let cost = |s: usize, e: usize| -> u64 {
        let w = line_width(s, e);
        if w <= avail as u32 {
            if e == m {
                0
            } else {
                let slack = avail as u64 - w as u64;
                slack * slack
            }
        } else if e - s == 1 {
            INF / 2 + (w as u64 - avail as u64) // unbreakable & over-wide: allow, big penalty
        } else {
            INF
        }
    };

    // DP over break points. best[j] = min cost to reach pos[j]; prev[j] = chosen predecessor.
    let k = pos.len();
    let mut best = vec![INF; k];
    let mut prev = vec![0usize; k];
    best[0] = 0;
    for j in 1..k {
        for p in 0..j {
            let c = best[p].saturating_add(cost(pos[p], pos[j]));
            if c < best[j] {
                best[j] = c;
                prev[j] = p;
            }
        }
    }

    // Walk predecessors back from the end → ordered line segments.
    let mut segs: Vec<(Range<u32>, u16)> = Vec::new();
    let mut j = k - 1;
    while j > 0 {
        let p = prev[j];
        let (s, e) = (pos[p], pos[j]);
        segs.push((line_clusters(s, e), line_width(s, e).min(u16::MAX as u32) as u16));
        j = p;
    }
    segs.reverse();
    segs
}

/// GREEDY line breaking: each line takes as many items as fit, breaking at the last opportunity
/// (or emergency-splitting an over-long box). Fast, single pass.
fn greedy_lines(measured: &Measured, style: &TextStyle, avail: u16) -> Vec<Line> {
    let items = itemize(&measured.clusters, style);
    let mut lines = vec![];
    let mut width = 0u16;
    let mut trailing_glue = 0u16;
    let mut last_break: Option<BreakAt> = None;
    let mut i = 0usize;
    let soft_wrap = style.wrap != Wrap::NoWrap;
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

    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RenderConfig;
    use crate::measure::{Measured, measure};
    use crate::source::StaticText;
    use crate::text_style::{EllipsisPos, TextOverflow, TextStyle};

    use crate::text_style::Wrap;

    fn balanced(text: &str, avail: u16) -> LineLayout {
        let style = TextStyle { wrap: Wrap::Balanced, ..TextStyle::default() };
        wrap(&measure(&StaticText::new(text), &RenderConfig::default()), &style, avail, None, 1)
    }

    /// Total raggedness = Σ (avail − width)² over every line but the last (matches the DP cost).
    fn raggedness(ll: &LineLayout, avail: u16) -> u64 {
        let n = ll.lines.len();
        ll.lines
            .iter()
            .take(n.saturating_sub(1))
            .map(|l| {
                let s = avail.saturating_sub(l.width) as u64;
                s * s
            })
            .sum()
    }

    #[test]
    fn balanced_simple_matches_greedy() {
        let ll = balanced("hello world", 7);
        assert_eq!(ll.lines.iter().map(|l| l.width).collect::<Vec<_>>(), vec![5, 5]);
    }

    #[test]
    fn balanced_never_overflows_and_covers_text() {
        let ll = balanced("the quick brown fox jumps over", 10);
        assert!(ll.lines.iter().all(|l| l.width <= 10), "a line overflowed avail");
        // Lines partition the clusters left-to-right (gaps = dropped break glue, never overlap).
        for w in ll.lines.windows(2) {
            assert!(w[0].clusters.end <= w[1].clusters.start);
        }
    }

    #[test]
    fn balanced_never_worse_than_greedy() {
        // The DP is optimal → its raggedness must be ≤ greedy's on any input.
        for text in ["aa bb cc dd", "aaaa b cccc dd", "x yy zzz wwww v", "ab cd ef gh ij kl"] {
            for avail in [5u16, 6, 7, 8, 9] {
                let g = wrap(
                    &measure(&StaticText::new(text), &RenderConfig::default()),
                    &TextStyle::default(),
                    avail,
                    None,
                    1,
                );
                let b = balanced(text, avail);
                assert!(
                    raggedness(&b, avail) <= raggedness(&g, avail),
                    "balanced worse than greedy for {text:?}@{avail}: {} > {}",
                    raggedness(&b, avail),
                    raggedness(&g, avail)
                );
            }
        }
    }

    #[test]
    fn balanced_emergency_splits_long_word() {
        let ll = balanced("abcdef", 3);
        assert_eq!(ll.lines.iter().map(|l| l.width).collect::<Vec<_>>(), vec![3, 3]);
    }

    #[test]
    fn balanced_keeps_hard_breaks_and_blank_lines() {
        let ll = balanced("a\n\nb", 80);
        assert_eq!(ll.lines.len(), 3);
        assert_eq!(ll.lines[1].width, 0); // blank line survives
        assert!(ll.lines[0].hard_break);
    }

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
