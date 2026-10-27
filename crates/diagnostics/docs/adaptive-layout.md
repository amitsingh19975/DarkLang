# Adaptive diagnostic layout — locked spec

Status: **locked** (2026-07-02). Governs the diagnostics renderer's presentation.

## Principle

Keep the familiar **chrome**; innovate only in the **body**. The engine picks a
presentation per diagnostic from its *shape*, so simple diagnostics stay light
and familiar while heavy machinery fires only when the shape demands it.

## Chrome (unchanged from current renderer)

- Header: `severity[CODE]: message`
- Location: `   ├─[file:line:col]`
- Gutter: `   │` (structural) / `   ┆` (marker/annotation rows)
- Code row: ` N | code`
- Closers / trailers: `   ╰─ …`
- `character_set: Ascii` swaps box/arrow glyphs (`┃│└┐◀⋮…→` → `| + \ < : ... ->`).

## Two orthogonal axes

A diagnostic picks one **body** and (if it has a fix) one **fix** mode; they compose.

### Body — how labels attach to code

Decision (deterministic, per diagnostic):
```
has .sequence() hint & fits   → Timeline
else ≥2 labels share a line   → Figure
else ≥2 messages, each label alone on its line, and each message fits beside its underline → Tagged
else label_count ≤ 1          → Inline (compact tag)
else crossings == 0           → Inline (connectors)
else                          → Figure
```
- **Inline**: current marker/connector style, drawn per *visual row*.
- **Figure**: badges on the code (`└─ n ─┘`) + aligned legend. No crossing connectors; scales to N labels.
- **Tagged**: every label is alone on its source line (the primary counts), so each message sits right
  after its own underline on the row below the code (`═══ the function returns i64, declared here`),
  followed by a blank gutter row for breathing space. No boxes, no connectors, no legend. Decided
  before the code is laid out, from the real column where each marked token ends; when a message would
  not fit it is a Figure instead.
- **Timeline**: opt-in only (`.sequence(|s| s.step(span, msg)…)`). Numbered steps in source-line order. Degrades to Figure when it doesn't fit.

Crossings are counted on the **post-wrap** layout (wrapping often removes them).

### Fix — how an edit renders (independent of body)

```
no fix                          → none
1 edit, single-line, ≤K wide    → InlineDiff   (before → after)
else                            → BlockDiff     (current ┃− / ┃+ rows)
```
Multi-file fix → transform list / per-file BlockDiff.

## Long lines

Every long line keeps its **region of interest (ROI)** visible — never scrolls
the marker/edit off.

- **Marked code line (no diff)** → wrap + `max_lines` + ellipsis (reuse tlayout
  `LayoutOptions`). If the ROI lands past `max_lines`, scroll rows to include it.
- **Diff `−`/`+` rows** → `focus_window(line, view, roi)`: window centered on the
  edit's center-of-mass, clamped to line bounds; cut sides get `…` (snapped to
  grapheme boundaries). `−`/`+` **share one window** so columns align. If the edit
  is wider than the view, stay centered on center-of-mass, ellipsize both ends.
- **Tall diff block** → context cap + `⋮  (N unchanged lines)`.

`focus_window` is one shared helper; `Overflow::Focus(roi)` joins the existing
`Overflow::{Start,Middle,End}`.

## Badge placement (Figure / numbered)

Degrades by span width:
- span ≥ 3 cols → centered bracket `└── n ──┘`
- span 1–2 cols → bare digit under the caret (guaranteed 1 cell; not circled `①`, which is ambiguous-width)
- adjacent 1-char markers / multi-digit collision → short ordered **right-ladder**
  (column-ordered ⇒ provably non-crossing).

## Config

`RendererConfig.layout: Layout` — `Adaptive` (default), `Classic`, `Figure`, …
(pin a mode for tests/screenshots). Semantic underline glyphs (primary `^`,
secondary `~`, expected `═`, found `╍`) are an orthogonal flag.

## Glyph vocabulary

primary `^^^` · secondary `~~~` · Figure badge `└─ n ─┘` · transform `→` ·
grouping brace `◀─┐` · fail `✗` · context-collapse `⋮` · ellipsis `…`.

## Build order

1. **Body core** — Inline (keep) + Figure + crossing-detector + badge ladder + width fallback → `Adaptive` selects Inline↔Figure.
2. **Fix core** — InlineDiff vs BlockDiff selector + `focus_window` (also upgrades body long-line handling).
3. **Timeline** — `.sequence()` builder API + Timeline body + degrade path.
4. **Semantic underline glyphs** — orthogonal flag.

Ship 1+2 first (covers most diagnostics, all automatic), then 3, then 4.

## Worked reference (from ui_showcase)

Decision spread over the 11 examples: 7 Inline (incl. compact tags, wrapped
message, multi-file), 1 Figure (#4 — the only real crossing), 1 Timeline (#2,
hinted); fixes: 5 InlineDiff, 1 BlockDiff, 1 multi-file transform list.
