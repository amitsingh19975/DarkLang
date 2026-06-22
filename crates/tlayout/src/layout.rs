//! The layout engine — a CSS-style `compute()` protocol over a flat node tree.
//!
//! L1: block (vertical-stack) layout with the box model. The text engine plugs in
//! later as a `NodeKind::Text` measure-leaf; flex/grid are further algorithms over the
//! same `compute()` contract.

use dark_lang_adt::arena::Arena;
use dark_lang_adt::new_arena_key;
use smallvec::{SmallVec, smallvec};

use crate::cell::Buffer;
use crate::events::{
    Event, EventCtx, EventHandler, FocusReq, Handled, KeyCode, Mods, MouseEvent, MouseKind,
};
use crate::geom::{Point, Rect, Size};
use crate::measure::Measured;
use crate::style::{Attrs, Color, Style};
use crate::text_style::TextStyle;
use crate::wrap::{LineLayout, wrap};

/// A length value. The unit ladder grows here (Fr, MinContent keywords… later).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Length {
    /// Absolute terminal cells (the "px").
    Cells(u16),
    /// Fraction of the containing block on that axis (`0.5` = 50%).
    Percent(f32),
    /// Intrinsic / fill (block boxes fill the inline axis; auto height = content).
    Auto,
    /// Shrink-to-content, capped at the available space: `min(max-content, available)`.
    /// Unlike `Auto` it does NOT fill — it hugs the content (so cross-max becomes visible).
    FitContent,
}

impl Default for Length {
    fn default() -> Self {
        Length::Auto
    }
}

/// Per-side amounts (padding / border / margin), in cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Edges {
    pub top: u16,
    pub right: u16,
    pub bottom: u16,
    pub left: u16,
}

impl Edges {
    pub const fn all(n: u16) -> Self {
        Self {
            top: n,
            right: n,
            bottom: n,
            left: n,
        }
    }
    pub const fn xy(x: u16, y: u16) -> Self {
        Self {
            top: y,
            right: x,
            bottom: y,
            left: x,
        }
    }
    fn horizontal(self) -> u16 {
        self.left + self.right
    }
    fn vertical(self) -> u16 {
        self.top + self.bottom
    }
    /// Per-side sum (e.g. padding + border → the content inset).
    fn plus(self, o: Edges) -> Edges {
        Edges {
            top: self.top + o.top,
            right: self.right + o.right,
            bottom: self.bottom + o.bottom,
            left: self.left + o.left,
        }
    }
}

/// The box-model + sizing inputs for a node.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LayoutStyle {
    pub width: Length,
    pub height: Length,
    pub padding: Edges,
    /// Border: glyphs + thickness + colors in one struct. `compute` reads only its
    /// thickness; the renderer paints the glyphs. Default = no border (all widths 0).
    pub border: Border,

    /// How content exceeding this box is handled, per axis (clip / scroll / spill).
    pub overflow_x: Overflow,
    pub overflow_y: Overflow,

    /// Can this node receive keyboard focus (Tab navigation + key events)?
    pub focusable: bool,

    /// Inheritable foreground / background (CSS `color` cascade). `Default` = inherit;
    /// set a concrete color to override it for this node and its descendants.
    pub fg: Color,
    pub bg: Color,

    /// Sizing clamps (`None` = unconstrained).
    pub min_width: Option<Length>,
    pub max_width: Option<Length>,
    pub min_height: Option<Length>,
    pub max_height: Option<Length>,

    /// Flex item: share of free main-axis space (0 = don't grow).
    pub grow: u16,
    /// Flex item: shrink weight when space is short (0 = don't shrink). (v2)
    pub shrink: u16,
    /// Flex item: starting main size before grow/shrink (`None` = content). (v2)
    pub basis: Option<Length>,
    /// Flex item: cross-axis alignment, overriding the container's `cross_align`. (v2)
    pub align_self: Option<Align>,

    /// Grid item: explicit 0-based start cell (`None` = auto-place). Both must be set to
    /// pin a position; otherwise the item flows into the next free cell.
    pub grid_col: Option<u16>,
    pub grid_row: Option<u16>,
    /// Grid item: how many tracks it spans (0 is treated as 1).
    pub col_span: u16,
    pub row_span: u16,
}

impl LayoutStyle {
    /// Attach a border (glyphs + thickness + colors, all in one).
    pub fn with_border(mut self, border: Border) -> Self {
        self.border = border;
        self
    }
}

/// A pluggable layout algorithm — Compose `MeasurePolicy` / SwiftUI `Layout`. Built-ins
/// are concrete types (static dispatch); user layouts go through `NodeKind::Custom` (dyn).
/// Coordinates passed to the scope are CONTENT-box relative (padding is added on place).
pub trait LayoutAlgorithm {
    /// Measure + place children via `scope`; return this node's CONTENT size.
    fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size;
}

/// Mediates child measurement + placement for a [`LayoutAlgorithm`] (Compose Measurables /
/// SwiftUI Subviews). Placement is CONTENT-box relative — the scope adds the node's padding.
pub struct LayoutScope<'a> {
    tree: &'a mut LayoutTree,
    node: NodeId,
    /// Content-box inset from the node's top-left (padding + border).
    inset: Edges,
    /// Flattened children — only allocated when the node actually has `Fragment` children.
    /// `None` = no fragments → index the node's own child list live (no allocation).
    flat: Option<Vec<NodeId>>,
}

impl LayoutScope<'_> {
    /// Number of children (fragments flattened into their children).
    pub fn child_count(&self) -> usize {
        match &self.flat {
            Some(v) => v.len(),
            None => self.tree.nodes.get(self.node).unwrap().children.len(),
        }
    }

    /// The id of child `i` (a `Copy`, so no borrow is held across `measure_child`).
    pub fn child_id(&self, i: usize) -> NodeId {
        match &self.flat {
            Some(v) => v[i],
            None => self.tree.nodes.get(self.node).unwrap().children[i],
        }
    }

    /// A node's box-model style (for flex-grow etc).
    pub fn child_style(&self, child: NodeId) -> &LayoutStyle {
        &self.tree.nodes.get(child).unwrap().style
    }

    /// Measure `child` under `c`; returns its border-box size.
    pub fn measure_child(&mut self, child: NodeId, c: Constraints) -> Size {
        compute(self.tree, child, c).size
    }

    /// Place `child` at content-relative `at` (the node's padding is added).
    pub fn place_child(&mut self, child: NodeId, at: Point) {
        self.tree.nodes.get_mut(child).unwrap().layout.location =
            Point::new(self.inset.left + at.x, self.inset.top + at.y);
    }

    /// Stash a leaf's wrapped text for render (used by `TextNode`).
    pub fn stash_text(&mut self, ll: LineLayout) {
        self.tree.nodes.get_mut(self.node).unwrap().text = Some(ll);
    }

    /// This node's own scroll offset (used by a lazy stack to pick the visible window).
    pub fn self_scroll(&self) -> Point {
        self.tree.nodes.get(self.node).unwrap().scroll
    }

    /// Write back this node's clamped scroll on the main axis (lazy self-correction).
    pub fn set_self_scroll_main(&mut self, v: u16, vertical: bool) {
        let s = &mut self.tree.nodes.get_mut(self.node).unwrap().scroll;
        if vertical {
            s.y = v;
        } else {
            s.x = v;
        }
    }

    /// Record the lazy stack's total content extent (the scroll range, for the scrollbar).
    pub fn set_lazy_total(&mut self, total: u16) {
        self.tree.nodes.get_mut(self.node).unwrap().lazy_total = Some(total);
    }

    /// Detach (but DON'T free) this node's child list, returning it — for a lazy stack that
    /// re-derives its window and re-attaches the rows it's reusing.
    pub fn take_children(&mut self) -> Vec<NodeId> {
        std::mem::take(&mut self.tree.nodes.get_mut(self.node).unwrap().children)
    }

    /// Append an already-built child (set its parent). Pairs with [`take_children`].
    pub fn attach_child(&mut self, child: NodeId) {
        self.tree.nodes.get_mut(self.node).unwrap().children.push(child);
        self.tree.nodes.get_mut(child).unwrap().parent = Some(self.node);
    }

    /// Build a child subtree for index `i` WITHOUT attaching it (caller attaches in window
    /// order via [`attach_child`]).
    pub fn build_child(
        &mut self,
        build: &dyn Fn(usize, &mut LayoutTree) -> NodeId,
        i: usize,
    ) -> NodeId {
        build(i, self.tree)
    }

    /// Free a single child subtree (disposes its row scope) — a lazy row that scrolled out.
    pub fn free_child(&mut self, child: NodeId) {
        self.tree.remove_subtree(child);
    }

    /// Is `node` still live in the arena? (Guards reuse of a stale handle.)
    pub fn is_live(&self, node: NodeId) -> bool {
        self.tree.nodes.contains(node)
    }
}

/// What kind of box a node is — each variant holds a [`LayoutAlgorithm`].
pub enum NodeKind {
    Noop,
    /// Transparent to layout/render/hit-test/focus — its children are spliced into its
    /// parent's flow (like a DOM fragment / SwiftUI `ForEach`). Carries no box. Used by the
    /// reactive list/conditional regions so their rows become direct items of the real parent.
    Fragment,
    Stack(StackLayout),
    Flex(FlexLayout),
    Z(ZStack),
    Grid(GridLayout),
    Text(TextNode),
    /// A user-defined layout (dynamic dispatch — the extension point).
    Custom(Box<dyn LayoutAlgorithm>),
}

/// Stack axis. `Vertical` = VStack / Compose Column; `Horizontal` = HStack / Row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    Vertical,
    Horizontal,
}

/// Cross-axis alignment of items (CSS `align-items` / `align-self`, de-named).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Align {
    #[default]
    Start,
    Center,
    End,
    Stretch,
}

/// What happens to content that exceeds the box. De-warted: `Clip` is the DEFAULT (CSS
/// spills with `visible` by default — a footgun). `Scroll` allows a scroll offset; `Visible`
/// opts back into spilling (rare; tooltips/popovers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Overflow {
    #[default]
    Clip,
    Scroll,
    Visible,
}

impl Overflow {
    /// Does this overflow mode confine painting to the box?
    pub fn clips(self) -> bool {
        matches!(self, Overflow::Clip | Overflow::Scroll)
    }
}

/// Main-axis distribution of items (CSS `justify-content`, de-named).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Distribute {
    #[default]
    Start,
    Center,
    End,
    SpaceBetween,
    SpaceAround,
    SpaceEvenly,
}

/// The stack algorithm: children laid end-to-end along `axis`, cross axis = max child.
/// (Compose Row/Column and SwiftUI HStack/VStack share one rotated impl — so do we.)
/// Where a stack's children come from. `Static` = pre-added via `add_child` (eager).
/// `Lazy` = produced on demand from a builder, with only the visible window built/measured
/// each pass (virtualization). Lazy needs a definite main size (it IS the scroll viewport).
enum StackContent {
    Static,
    Lazy {
        count: usize,
        /// Builds the subtree for index `i` into the tree, returning its root.
        build: Box<dyn Fn(usize, &mut LayoutTree) -> NodeId>,
        /// Estimated main-size per unmeasured item (seeds the scroll range).
        est: u16,
        /// Extra items built beyond the viewport edges for smooth scroll.
        overscan: u16,
    },
}

pub struct StackLayout {
    pub axis: Axis,
    /// Spacing between adjacent children along the main axis (not before/after).
    pub gap: u16,
    content: StackContent,
    /// Lazy only: per-index measured main size (0 = not yet measured → use `est`). Persists
    /// across layout passes, so scrolling refines the scroll range over time.
    cache: Vec<u16>,
    /// Lazy only: extra main-axis space before the first row / after the last (UIScrollView-
    /// style `contentInset`). The scroll range grows by both, so content starts/ends inset.
    pad_start: u16,
    pad_end: u16,
    /// Lazy only: the currently-built window as `(index, node)`, persisted across passes so a
    /// scroll REUSES rows that stay visible (only newly-entered indices are built, exited ones
    /// freed) — reused rows hit the layout cache, so no per-tick rebuild/re-wrap. Kept sorted by
    /// index (the render/hit-test order).
    rows: Vec<(usize, NodeId)>,
}

impl StackLayout {
    pub fn vertical() -> Self {
        Self::new(Axis::Vertical)
    }
    pub fn horizontal() -> Self {
        Self::new(Axis::Horizontal)
    }
    fn new(axis: Axis) -> Self {
        Self {
            axis,
            gap: 0,
            content: StackContent::Static,
            cache: Vec::new(),
            pad_start: 0,
            pad_end: 0,
            rows: Vec::new(),
        }
    }

    /// Builder (lazy only): main-axis padding before the first row and after the last — the
    /// scroll content starts `start` cells in and can scroll `end` cells past the last row.
    pub fn scroll_padding(mut self, start: u16, end: u16) -> Self {
        self.set_scroll_padding(start, end);
        self
    }

    /// In-place variant of [`scroll_padding`](Self::scroll_padding) (for the view layer, which
    /// holds a `&mut StackLayout`).
    pub fn set_scroll_padding(&mut self, start: u16, end: u16) {
        self.pad_start = start;
        self.pad_end = end;
    }
    /// Builder: set the inter-child gap.
    pub fn gap(mut self, gap: u16) -> Self {
        self.gap = gap;
        self
    }
    /// Builder: make this a LAZY stack of `count` items, each built on demand by `build`.
    /// `est` is the assumed main-size of unmeasured items. The stack must be given a definite
    /// main size (it acts as the scroll viewport); set its scroll offset via `set_scroll`.
    pub fn lazy(
        mut self,
        count: usize,
        est: u16,
        build: impl Fn(usize, &mut LayoutTree) -> NodeId + 'static,
    ) -> Self {
        self.content = StackContent::Lazy {
            count,
            build: Box::new(build),
            est,
            overscan: 2,
        };
        self
    }

    /// Whether this is a virtualized (lazy) stack.
    pub fn is_lazy(&self) -> bool {
        matches!(self.content, StackContent::Lazy { .. })
    }

    /// Update the row count of a lazy stack (resizing its height cache). Returns whether the
    /// count actually changed; `false` (no-op) for a non-lazy stack or an unchanged count.
    pub fn set_lazy_count(&mut self, new: usize) -> bool {
        if let StackContent::Lazy { count, .. } = &mut self.content {
            if *count != new {
                *count = new;
                self.cache.resize(new, 0);
                return true;
            }
        }
        false
    }

    /// Main-axis content offset of lazy item `i` (Σ heights before it, cache|est, + gaps) —
    /// for `scroll_to_item`. 0 for a non-lazy stack.
    pub fn offset_of(&self, i: usize) -> u16 {
        if let StackContent::Lazy { est, .. } = self.content {
            let gap = self.gap as u32;
            let mut pos = self.pad_start as u32;
            for j in 0..i.min(self.cache.len()) {
                let h = if self.cache[j] > 0 {
                    self.cache[j] as u32
                } else {
                    est as u32
                };
                pos += h + gap;
            }
            pos.min(u16::MAX as u32) as u16
        } else {
            0
        }
    }
}

impl LayoutAlgorithm for StackLayout {
    fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
        if matches!(self.content, StackContent::Lazy { .. }) {
            return self.measure_lazy(scope, c);
        }
        // (main, cross): main = the stacking direction (Vertical → height).
        let split = |size: Size| match self.axis {
            Axis::Vertical => (size.h, size.w),
            Axis::Horizontal => (size.w, size.h),
        };

        let join = |main: u16, cross: u16| match self.axis {
            Axis::Vertical => Size::new(cross, main),
            Axis::Horizontal => Size::new(main, cross),
        };

        let get_at = |main: u16| match self.axis {
            Axis::Vertical => Point::new(0, main),
            Axis::Horizontal => Point::new(main, 0),
        };

        let mut main = 0u16;
        let mut cross = 0u16;
        for i in 0..scope.child_count() {
            if i > 0 {
                main += self.gap; // gap *between* children only
            }
            let child = scope.child_id(i);

            let size = scope.measure_child(child, c);

            let (m, cr) = split(size);
            let at = get_at(main);

            scope.place_child(child, at);
            main += m;
            cross = cross.max(cr);
        }

        join(main, cross)
    }
}

impl StackLayout {
    /// Virtualized measure: build + measure ONLY the items in the scroll window, place them
    /// at viewport-relative coordinates, and report the viewport as the content size (so the
    /// generic render-scroll doesn't double-shift — the lazy stack consumes its own scroll).
    /// Unmeasured items use `est`; measured heights are cached for the next pass.
    fn measure_lazy(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
        let vertical = self.axis == Axis::Vertical;
        let (count, est, overscan) = match &self.content {
            StackContent::Lazy {
                count,
                est,
                overscan,
                ..
            } => (*count, *est, *overscan),
            _ => unreachable!(),
        };
        self.cache.resize(count, 0);

        // Viewport on the main axis (the window). Indefinite (probe) → 0 → build nothing.
        let viewport = if vertical { c.available_h } else { c.available_w }
            .definite()
            .unwrap_or(0);
        // Scroll padding only adjusts the scroll BOUNDS — it does NOT shrink the visible window
        // (the whole viewport still renders rows). `pad_start` = leading gap before the first
        // row (scroll 0 shows it); `pad_end` = how far you can scroll past the last row. Total
        // content extent (Σ rows cache|est + gaps + both pads) → the scroll range.
        let total: u32 = (0..count)
            .map(|i| if self.cache[i] > 0 { self.cache[i] as u32 } else { est as u32 })
            .sum::<u32>()
            + (self.gap as u32) * (count.saturating_sub(1) as u32)
            + self.pad_start as u32
            + self.pad_end as u32;
        // Clamp the node's own scroll to `[0, total − viewport]` and write it back, so a wheel
        // over-scroll self-corrects and scrolling back works.
        let max_scroll = total.saturating_sub(viewport as u32);
        let raw = if vertical {
            scope.self_scroll().y
        } else {
            scope.self_scroll().x
        } as u32;
        let scroll_main = raw.min(max_scroll);
        if scroll_main != raw {
            scope.set_self_scroll_main(scroll_main as u16, vertical);
        }
        scope.set_lazy_total(total.min(u16::MAX as u32) as u16);
        // Children get the container's cross, but UNBOUNDED main (natural item size).
        let cross_c = if vertical {
            Constraints {
                available_w: c.available_w,
                available_h: AvailableSpace::MaxContent,
            }
        } else {
            Constraints {
                available_w: AvailableSpace::MaxContent,
                available_h: c.available_h,
            }
        };

        // Detach last pass's rows (kept alive in the arena) so we can REUSE the ones that are
        // still visible instead of rebuilding the whole window every scroll tick.
        let mut prev: Vec<(usize, NodeId)> = std::mem::take(&mut self.rows);
        scope.take_children(); // drop the stale child list; we re-attach the new window below
        let gap = self.gap as u32;
        let est = est as u32;

        // First visible index: walk content positions (cache|est) until one's bottom passes
        // the scroll top. `pos` ends at the content-position of `first`.
        let size_of = |i: usize, cache: &[u16]| {
            if cache[i] > 0 {
                cache[i] as u32
            } else {
                est
            }
        };
        // Content positions start after the leading pad (so the first row sits `pad_start` cells
        // down from the content top; at scroll 0 that gap is visible).
        let mut pos = self.pad_start as u32;
        let mut first = count;
        for i in 0..count {
            let s = size_of(i, &self.cache);
            if pos + s > scroll_main {
                first = i;
                break;
            }
            pos += s + gap;
        }
        // Scrolled into the trailing pad (past the last row) → no item passed the test → pin to
        // the LAST item so the window never empties (an empty window frees every row and forces
        // a full rebuild on the next scroll — the jank). `pos` ← that item's content position.
        if count > 0 && first >= count {
            first = count - 1;
            pos = self.pad_start as u32;
            for i in 0..first {
                pos += size_of(i, &self.cache) + gap;
            }
        }

        // Build + measure the window [first .. while still inside the viewport + overscan].
        let limit = scroll_main + viewport as u32 + overscan as u32;
        let build_ref: &dyn Fn(usize, &mut LayoutTree) -> NodeId = match &self.content {
            StackContent::Lazy { build, .. } => &**build,
            _ => unreachable!(),
        };
        let mut idx = first;
        let mut start = pos;
        let pos0 = pos; // content position of `first`, to measure how much we've built
        let mut cross_max = 0u16;
        let mut new_rows: Vec<(usize, NodeId)> = Vec::new();
        // Keep a FULL viewport (+overscan) of rows warm even when the viewport currently shows
        // only the pad/gap — so crossing the gap↔list boundary REUSES them instead of building a
        // whole viewport in one tick (the spike). `start < limit` covers the normal case; the
        // extent check keeps the warm set from collapsing while scrolled into the gap.
        let warm = viewport as u32 + overscan as u32;
        while idx < count && (start < limit || (start - pos0) < warm) {
            // Reuse the row if it was built last pass and is still live (its subtree is clean →
            // `measure_child` hits the layout cache, no rebuild/re-wrap); else build it fresh.
            let reused = prev
                .iter()
                .position(|(i, _)| *i == idx)
                .map(|p| prev.swap_remove(p).1)
                .filter(|&n| scope.is_live(n));
            let child = match reused {
                Some(n) => n,
                None => scope.build_child(build_ref, idx),
            };
            scope.attach_child(child);
            let size = scope.measure_child(child, cross_c);
            let m = if vertical { size.h } else { size.w };
            self.cache[idx] = m;
            // Viewport-relative placement; partial top item clamps to 0 (whole-line scroll for a
            // log lands on exact boundaries, so no mid-item cut in practice).
            let screen = (start as i64 - scroll_main as i64).max(0) as u16;
            let at = if vertical {
                Point::new(0, screen)
            } else {
                Point::new(screen, 0)
            };
            scope.place_child(child, at);
            cross_max = cross_max.max(if vertical { size.w } else { size.h });
            start += m as u32 + gap;
            idx += 1;
            new_rows.push((idx - 1, child));
        }
        // Free rows that scrolled out of the window (disposes their reactive scopes).
        for (_, n) in prev {
            scope.free_child(n);
        }
        self.rows = new_rows;

        // Report the viewport as content size → render's scroll range is 0 (no double shift).
        if vertical {
            Size::new(cross_max, viewport)
        } else {
            Size::new(viewport, cross_max)
        }
    }
}

/// The overlap layout (SwiftUI `ZStack`): children stacked at the same spot, each aligned
/// within the union box. Size = max child on each axis; paint order = child order.
#[derive(Debug, Clone, Copy)]
pub struct ZStack {
    pub h: Align,
    pub v: Align,
}

impl Default for ZStack {
    fn default() -> Self {
        Self::new()
    }
}

impl ZStack {
    pub fn new() -> Self {
        Self {
            h: Align::Start,
            v: Align::Start,
        }
    }
    /// Builder: horizontal + vertical alignment of each child within the union box.
    pub fn align(mut self, h: Align, v: Align) -> Self {
        self.h = h;
        self.v = v;
        self
    }
}

impl LayoutAlgorithm for ZStack {
    fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
        let n = scope.child_count();
        // Pass 1: measure every child, take the per-axis max as the union size.
        let mut sizes = vec![Size::default(); n];
        let mut union = Size::default();
        for i in 0..n {
            let child = scope.child_id(i);
            let s = scope.measure_child(child, c);
            sizes[i] = s;
            union.w = union.w.max(s.w);
            union.h = union.h.max(s.h);
        }
        // Pass 2: place each child aligned within the union box (independent axes).
        for i in 0..n {
            let child = scope.child_id(i);
            let x = align_cross(self.h, union.w, sizes[i].w);
            let y = align_cross(self.v, union.h, sizes[i].h);
            scope.place_child(child, Point::new(x, y));
        }
        union
    }
}

/// The flexbox algorithm (grow-based, single line). `row()` = main axis horizontal.
#[derive(Debug, Clone, Copy)]
pub struct FlexLayout {
    pub axis: Axis,
    /// Gap between adjacent items along the main axis.
    pub gap: Size,
    /// Wrap items onto multiple lines when they overflow the main axis. (algo: v2)
    pub wrap: bool,
    /// Distribution of items along the main axis. (algo: v2)
    pub main_align: Distribute,
    /// Alignment of items on the cross axis. (algo: v2)
    pub cross_align: Align,
}

impl Default for FlexLayout {
    fn default() -> Self {
        Self::row()
    }
}

impl FlexLayout {
    pub fn row() -> Self {
        Self::new(Axis::Horizontal)
    }
    pub fn column() -> Self {
        Self::new(Axis::Vertical)
    }
    fn new(axis: Axis) -> Self {
        Self {
            axis,
            gap: Default::default(),
            wrap: false,
            main_align: Distribute::Start,
            cross_align: Align::Start,
        }
    }
    /// Gap on both axes.
    pub fn gap(mut self, gap: u16) -> Self {
        self.gap = Size::new(gap, gap);
        self
    }
    /// Physical horizontal (x) gap.
    pub fn gap_x(mut self, gap: u16) -> Self {
        self.gap.w = gap;
        self
    }
    /// Physical vertical (y) gap.
    pub fn gap_y(mut self, gap: u16) -> Self {
        self.gap.h = gap;
        self
    }
    /// Gap between items along the MAIN axis (maps to the right physical component).
    pub fn gap_main(mut self, gap: u16) -> Self {
        match self.axis {
            Axis::Horizontal => self.gap.w = gap,
            Axis::Vertical => self.gap.h = gap,
        }
        self
    }
    /// Gap between lines along the CROSS axis (wrap spacing).
    pub fn gap_cross(mut self, gap: u16) -> Self {
        match self.axis {
            Axis::Horizontal => self.gap.h = gap,
            Axis::Vertical => self.gap.w = gap,
        }
        self
    }
    pub fn wrap(mut self, on: bool) -> Self {
        self.wrap = on;
        self
    }
    pub fn main_align(mut self, d: Distribute) -> Self {
        self.main_align = d;
        self
    }
    pub fn cross_align(mut self, a: Align) -> Self {
        self.cross_align = a;
        self
    }
}

/// Main-axis (leading offset, inter-item spacing) for `count` items sharing `leftover`.
fn distribute(d: Distribute, leftover: u16, count: usize) -> (u16, u16) {
    let n = count as u16;
    match d {
        Distribute::Start => (0, 0),
        Distribute::End => (leftover, 0),
        Distribute::Center => (leftover / 2, 0),
        Distribute::SpaceBetween if n > 1 => (0, leftover / (n - 1)),
        Distribute::SpaceBetween => (0, 0),
        Distribute::SpaceAround => {
            let s = leftover / n.max(1);
            (s / 2, s)
        }
        Distribute::SpaceEvenly => {
            let s = leftover / (n + 1);
            (s, s)
        }
    }
}

/// Cross-axis offset of one item within a line of extent `line_cross`.
fn align_cross(a: Align, line_cross: u16, item_cross: u16) -> u16 {
    match a {
        Align::Start | Align::Stretch => 0,
        Align::Center => line_cross.saturating_sub(item_cross) / 2,
        Align::End => line_cross.saturating_sub(item_cross),
    }
}

impl LayoutAlgorithm for FlexLayout {
    fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
        // Keep the AvailableSpace (don't unwrap): a definite container distributes free
        // space by grow; a probe container (Min/MaxContent) is an intrinsic query — no
        // free space, items keep their basis.
        let main_space = match self.axis {
            Axis::Horizontal => c.available_w,
            Axis::Vertical => c.available_h,
        };

        let main_of = |size: Size| match self.axis {
            Axis::Horizontal => size.w,
            Axis::Vertical => size.h,
        };
        let cross_of = |size: Size| match self.axis {
            Axis::Horizontal => size.h,
            Axis::Vertical => size.w,
        };
        // Child Constraints with a chosen MAIN-axis available (cross keeps the container's).
        let with_main = |main: AvailableSpace| match self.axis {
            Axis::Horizontal => Constraints {
                available_w: main,
                available_h: c.available_h,
            },
            Axis::Vertical => Constraints {
                available_w: c.available_w,
                available_h: main,
            },
        };
        let size_from = |main: u16, cross: u16| match self.axis {
            Axis::Horizontal => Size::new(main, cross),
            Axis::Vertical => Size::new(cross, main),
        };
        let point = |main: u16, cross: u16| match self.axis {
            Axis::Horizontal => Point::new(main, cross),
            Axis::Vertical => Point::new(cross, main),
        };
        // Both axes definite — used to STRETCH an item to its line's cross size.
        let both = |main: u16, cross: u16| match self.axis {
            Axis::Horizontal => Constraints {
                available_w: AvailableSpace::Definite(main),
                available_h: AvailableSpace::Definite(cross),
            },
            Axis::Vertical => Constraints {
                available_w: AvailableSpace::Definite(cross),
                available_h: AvailableSpace::Definite(main),
            },
        };

        // Gap is stored physically (w=x, h=y); pick the component per axis role.
        let (main_gap, cross_gap) = match self.axis {
            Axis::Horizontal => (self.gap.w, self.gap.h),
            Axis::Vertical => (self.gap.h, self.gap.w),
        };

        let n = scope.child_count();
        if n == 0 {
            return Size::default();
        }

        // PASS 1 — basis + grow/shrink weights. Definite container → content-min basis
        // (grow/shrink resolve the slack); probe container → the queried intrinsic flows
        // straight through (so the flex reports Σ basis + gaps = its own min/max-content).
        let basis_mode = match main_space {
            AvailableSpace::Definite(_) => AvailableSpace::MinContent,
            probe => probe,
        };
        let mut basis: SmallVec<[u16; 8]> = smallvec![0u16; n];
        let mut grow: SmallVec<[u32; 8]> = smallvec![0u32; n];
        let mut shrink: SmallVec<[u32; 8]> = smallvec![0u32; n];
        for i in 0..n {
            let child = scope.child_id(i);
            let st = scope.child_style(child);
            grow[i] = st.grow as u32;
            shrink[i] = st.shrink as u32;
            let explicit = st.basis; // Copy; drop the borrow before measuring
            // An explicit `basis` wins (Cells, or % of a definite main); otherwise the
            // item's content size via the basis probe (flex-basis: content).
            basis[i] = match explicit {
                Some(Length::Cells(c)) => c,
                Some(Length::Percent(p)) => match main_space.definite() {
                    Some(m) => (p.clamp(0.0, 1.0) * m as f32).round() as u16,
                    None => main_of(scope.measure_child(child, with_main(basis_mode))),
                },
                _ => main_of(scope.measure_child(child, with_main(basis_mode))),
            };
        }

        // Break items into lines. Wrap only under a definite main; otherwise one line.
        let main_avail = main_space.definite();
        let mut lines: SmallVec<[std::ops::Range<usize>; 8]> = SmallVec::new();
        match (self.wrap, main_avail) {
            (true, Some(cap)) => {
                let mut start = 0;
                let mut run = 0u16;
                for i in 0..n {
                    let add = if i > start {
                        main_gap + basis[i]
                    } else {
                        basis[i]
                    };
                    if i > start && run + add > cap {
                        lines.push(start..i); // close current line
                        start = i;
                        run = basis[i];
                    } else {
                        run += add;
                    }
                }
                lines.push(start..n);
            }
            _ => lines.push(0..n),
        }

        // PASS 2 — per line: resolve main sizes (grow/shrink), place with main/cross align.
        let mut resolved = vec![0u16; n];
        let mut item_cross = vec![0u16; n];
        let mut cross_cursor = 0u16; // running cross offset across lines
        let mut container_main = 0u16; // widest line's main extent
        for (li, line) in lines.into_iter().enumerate() {
            if li > 0 {
                cross_cursor += cross_gap; // gap between wrapped lines (cross axis)
            }
            let items: Vec<usize> = line.collect();
            let count = items.len();
            let gaps = main_gap * (count.saturating_sub(1) as u16);
            let line_basis: u16 = items.iter().map(|&i| basis[i]).sum();

            // Resolve each item's main size. Seed with basis; under a definite container,
            // distribute free space by grow (slack) or scaled-shrink (overflow), FREEZING
            // any item the box-model clamps (min/max) and redistributing among the rest —
            // CSS §9.7 "resolve flexible lengths". Probe/indefinite container → keep basis.
            let _ = line_basis;
            for &i in &items {
                resolved[i] = basis[i];
            }
            if let Some(cap) = main_avail {
                let mut frozen = vec![false; n];
                loop {
                    let used: u16 = items.iter().map(|&i| resolved[i]).sum::<u16>() + gaps;
                    let free = cap as i32 - used as i32;
                    if free == 0 {
                        break;
                    }
                    let growing = free > 0;
                    let weight = |i: usize| -> u32 {
                        if growing {
                            grow[i]
                        } else {
                            shrink[i] * basis[i] as u32
                        }
                    };
                    let tw: i32 = items
                        .iter()
                        .filter(|&&i| !frozen[i])
                        .map(|&i| weight(i) as i32)
                        .sum();
                    if tw == 0 {
                        break; // nothing flexible left → leave the rest at basis
                    }
                    // Largest-remainder (Hamilton) split of `free` ∝ weight so the integer
                    // deltas sum EXACTLY to `free` — no truncated cells lost. `div_euclid`
                    // floors toward −∞ (works for shrink's negative `free`), leaving a
                    // non-negative leftover count handed to the largest fractional remainders.
                    let mut deltas: SmallVec<[(usize, i32, i32); 8]> = items
                        .iter()
                        .filter(|&&i| !frozen[i] && weight(i) > 0)
                        .map(|&i| {
                            let raw = free * weight(i) as i32;
                            (i, raw.div_euclid(tw), raw.rem_euclid(tw))
                        })
                        .collect();
                    let leftover = free - deltas.iter().map(|d| d.1).sum::<i32>();
                    deltas.sort_by(|a, b| b.2.cmp(&a.2));
                    for d in deltas.iter_mut().take(leftover.max(0) as usize) {
                        d.1 += 1;
                    }

                    let mut changed = false;
                    for (i, delta, _) in deltas {
                        let want = (resolved[i] as i32 + delta).max(0) as u16;
                        let id = scope.child_id(i);
                        let got = main_of(
                            scope.measure_child(id, with_main(AvailableSpace::Definite(want))),
                        );
                        if got != want {
                            frozen[i] = true; // box-model clamped it → freeze + redistribute
                            changed = true;
                        }
                        resolved[i] = got;
                    }
                    if !changed {
                        break; // a clean distribution with no clamps → done
                    }
                }
            }

            // Force each item to its resolved main, read back cross. min/max clamps live in
            // compute(), so re-read the actual main too.
            let mut line_cross = 0u16;
            for &i in &items {
                let child = scope.child_id(i);
                let size =
                    scope.measure_child(child, with_main(AvailableSpace::Definite(resolved[i])));
                resolved[i] = main_of(size);
                item_cross[i] = cross_of(size);
                line_cross = line_cross.max(item_cross[i]);
            }

            // Main-axis placement: distribute leftover per `main_align`.
            let line_main: u16 = items.iter().map(|&i| resolved[i]).sum::<u16>() + gaps;
            let leftover = main_avail.map_or(0, |cap| cap.saturating_sub(line_main));
            let (offset, spacing) = distribute(self.main_align, leftover, count);

            let mut pos = offset;
            for (k, &i) in items.iter().enumerate() {
                if k > 0 {
                    pos += main_gap + spacing;
                }
                let child = scope.child_id(i);
                // align_self overrides the container's cross_align.
                let ca = scope
                    .child_style(child)
                    .align_self
                    .unwrap_or(self.cross_align);
                // Stretch: grow the item's cross size to fill the line (auto-cross items only).
                if ca == Align::Stretch && item_cross[i] < line_cross {
                    let size = scope.measure_child(child, both(resolved[i], line_cross));
                    item_cross[i] = cross_of(size);
                }
                let cross_off = align_cross(ca, line_cross, item_cross[i]);
                scope.place_child(child, point(pos, cross_cursor + cross_off));
                pos += resolved[i];
            }

            container_main = container_main.max(line_main);
            cross_cursor += line_cross;
        }
        size_from(container_main, cross_cursor)
    }
}

/// One grid track (column or row) sizing function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Track {
    /// Fixed size in cells.
    Fixed(u16),
    /// Sized to the largest item in the track (max-content).
    Auto,
    /// A share of the leftover space (CSS `fr`). Needs a definite container on that axis.
    Fr(u16),
    /// Content-sized, clamped to `[min, max]` (CSS `minmax`).
    MinMax(u16, u16),
}

impl Track {
    /// `n` copies of a track (CSS `repeat(n, track)`).
    pub fn repeat(n: usize, track: Track) -> Vec<Track> {
        vec![track; n]
    }
}

/// CSS-grid layout: explicit columns, explicit-or-implicit rows, items auto-placed row-major
/// (1×1). De-warted subset — no span/explicit-placement yet; tracks size by Fixed/Auto/Fr.
#[derive(Debug, Clone)]
pub struct GridLayout {
    pub cols: Vec<Track>,
    /// Explicit rows; any beyond these are implicit `Auto` rows (the common "auto-rows" case).
    pub rows: Vec<Track>,
    pub col_gap: u16,
    pub row_gap: u16,
    /// In-cell alignment of each item (horizontal `justify`, vertical `align`).
    pub justify: Align,
    pub align: Align,
}

impl GridLayout {
    /// A grid with the given column tracks; rows implicit-`Auto`, no gaps, Start-aligned.
    pub fn columns(cols: Vec<Track>) -> Self {
        Self {
            cols,
            rows: Vec::new(),
            col_gap: 0,
            row_gap: 0,
            justify: Align::Start,
            align: Align::Start,
        }
    }
    pub fn rows(mut self, rows: Vec<Track>) -> Self {
        self.rows = rows;
        self
    }
    pub fn gap(mut self, col: u16, row: u16) -> Self {
        self.col_gap = col;
        self.row_gap = row;
        self
    }
    pub fn justify(mut self, a: Align) -> Self {
        self.justify = a;
        self
    }
    pub fn align(mut self, a: Align) -> Self {
        self.align = a;
        self
    }
}

/// Resolve a track list to concrete cell sizes: Fixed → value, Auto → max content in track,
/// Fr → a largest-remainder share of the leftover (needs a definite `avail`).
fn resolve_tracks(tracks: &[Track], avail: Option<u16>, gap: u16, content: &[u16]) -> Vec<u16> {
    let mut sizes = vec![0u16; tracks.len()];
    let mut fr_total = 0u32;
    for (i, tr) in tracks.iter().enumerate() {
        match tr {
            Track::Fixed(v) => sizes[i] = *v,
            Track::Auto => sizes[i] = content[i],
            Track::MinMax(lo, hi) => sizes[i] = content[i].clamp(*lo, *hi),
            Track::Fr(f) => fr_total += *f as u32,
        }
    }
    if fr_total > 0 {
        if let Some(av) = avail {
            let gaps = gap * (tracks.len().saturating_sub(1) as u16);
            let used: u16 = sizes.iter().sum::<u16>() + gaps;
            let free = av.saturating_sub(used) as i32;
            // Largest-remainder split of `free` ∝ fr so the columns sum exactly.
            let mut rema: Vec<(usize, i32)> = Vec::new();
            for (i, tr) in tracks.iter().enumerate() {
                if let Track::Fr(f) = tr {
                    let raw = free * *f as i32;
                    sizes[i] = (raw / fr_total as i32) as u16;
                    rema.push((i, raw % fr_total as i32));
                }
            }
            let leftover = free - rema.iter().map(|(i, _)| sizes[*i] as i32).sum::<i32>();
            rema.sort_by(|a, b| b.1.cmp(&a.1));
            for (i, _) in rema.iter().take(leftover.max(0) as usize) {
                sizes[*i] += 1;
            }
        }
    }
    sizes
}

impl LayoutAlgorithm for GridLayout {
    fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
        let n = scope.child_count();
        if n == 0 {
            return Size::default();
        }
        let ncols = self.cols.len().max(1);

        // 1. PLACEMENT. Walk an occupancy grid: explicit (grid_col+grid_row) pins a cell;
        //    everything else auto-places into the first free `cs×rs` block from the cursor.
        //    Rows grow implicitly as needed.
        let mut occ: Vec<Vec<bool>> = Vec::new();
        let ensure = |occ: &mut Vec<Vec<bool>>, upto: usize| {
            while occ.len() < upto {
                occ.push(vec![false; ncols]);
            }
        };
        let fits = |occ: &[Vec<bool>], col: usize, row: usize, cs: usize, rs: usize| -> bool {
            for r in row..row + rs {
                if r >= occ.len() {
                    continue; // unallocated rows are free
                }
                for c in col..col + cs {
                    if occ[r][c] {
                        return false;
                    }
                }
            }
            true
        };

        let mut cells: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n); // col,row,cs,rs
        let mut cursor = (0usize, 0usize);
        for i in 0..n {
            let st = scope.child_style(scope.child_id(i));
            let cs = (st.col_span.max(1) as usize).min(ncols);
            let rs = st.row_span.max(1) as usize;
            let explicit = st.grid_col.zip(st.grid_row);

            let (col, row) = if let Some((gc, gr)) = explicit {
                ((gc as usize).min(ncols - cs), gr as usize)
            } else {
                let (mut col, mut row) = cursor;
                loop {
                    if col + cs > ncols {
                        col = 0;
                        row += 1;
                    }
                    if fits(&occ, col, row, cs, rs) {
                        break;
                    }
                    col += 1;
                }
                (col, row)
            };
            ensure(&mut occ, row + rs);
            for r in row..row + rs {
                for c in col..col + cs {
                    occ[r][c] = true;
                }
            }
            cells.push((col, row, cs, rs));
            if explicit.is_none() {
                cursor = (col + cs, row); // explicit placement does NOT move the auto cursor
            }
        }
        let nrows = occ.len().max(1);
        let rows: Vec<Track> = (0..nrows)
            .map(|r| self.rows.get(r).copied().unwrap_or(Track::Auto))
            .collect();

        // 2. Natural (max-content) item sizes, for Auto/MinMax track content.
        let mut nat = vec![Size::default(); n];
        for i in 0..n {
            let id = scope.child_id(i);
            nat[i] = scope.measure_child(
                id,
                Constraints {
                    available_w: AvailableSpace::MaxContent,
                    available_h: AvailableSpace::MaxContent,
                },
            );
        }

        // 3. Per-track content max — only single-span items contribute (CSS sizes multi-span
        //    items against the tracks they land in; v1 doesn't redistribute their content).
        let mut col_content = vec![0u16; ncols];
        let mut row_content = vec![0u16; nrows];
        for i in 0..n {
            let (col, row, cs, rs) = cells[i];
            if cs == 1 {
                col_content[col] = col_content[col].max(nat[i].w);
            }
            if rs == 1 {
                row_content[row] = row_content[row].max(nat[i].h);
            }
        }
        let col_w = resolve_tracks(&self.cols, c.available_w.definite(), self.col_gap, &col_content);
        let row_h = resolve_tracks(&rows, c.available_h.definite(), self.row_gap, &row_content);
        let col_x = offsets(&col_w, self.col_gap);
        let row_y = offsets(&row_h, self.row_gap);

        // 4. Place each item in its (possibly multi-track) cell, aligned. The cell spans the
        //    summed tracks plus the interior gaps.
        for i in 0..n {
            let (col, row, cs, rs) = cells[i];
            let cw = col_w[col..col + cs].iter().sum::<u16>() + self.col_gap * (cs as u16 - 1);
            let ch = row_h[row..row + rs].iter().sum::<u16>() + self.row_gap * (rs as u16 - 1);
            let id = scope.child_id(i);
            let size = scope.measure_child(
                id,
                Constraints {
                    available_w: AvailableSpace::Definite(cw),
                    available_h: AvailableSpace::Definite(ch),
                },
            );
            let ox = align_cross(self.justify, cw, size.w);
            let oy = align_cross(self.align, ch, size.h);
            scope.place_child(id, Point::new(col_x[col] + ox, row_y[row] + oy));
        }

        // 5. Grid content size = tracks + gaps.
        let w = col_w.iter().sum::<u16>() + self.col_gap * (ncols.saturating_sub(1) as u16);
        let h = row_h.iter().sum::<u16>() + self.row_gap * (nrows.saturating_sub(1) as u16);
        Size::new(w, h)
    }
}

/// Cumulative start offset of each track (`gap` between adjacent tracks).
fn offsets(sizes: &[u16], gap: u16) -> Vec<u16> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut pos = 0u16;
    for (i, &s) in sizes.iter().enumerate() {
        if i > 0 {
            pos += gap;
        }
        out.push(pos);
        pos += s;
    }
    out
}

/// A text measure-leaf: wraps `measured` to the content width via the text engine.
#[derive(Clone)]
pub struct TextNode {
    pub measured: Measured,
    pub style: TextStyle,
    pub line_height: u16,
}

impl LayoutAlgorithm for TextNode {
    fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
        let avail = match c.available_w {
            AvailableSpace::Definite(w) => w,
            AvailableSpace::MinContent => crate::wrap::intrinsic(&self.measured, &self.style).min,
            AvailableSpace::MaxContent => crate::wrap::intrinsic(&self.measured, &self.style).max,
        };
        // Respect a definite height cap: wrap clips lines to fit (and ellipsizes). A probe
        // height (Min/MaxContent) is unbounded → `None`, so text reports its full height.
        let ll = wrap(
            &self.measured,
            &self.style,
            avail,
            c.available_h.definite(),
            self.line_height,
        );
        let size = ll.size;
        scope.stash_text(ll);
        size
    }
}

struct Node {
    style: LayoutStyle,
    kind: NodeKind,
    children: Vec<NodeId>,
    /// Parent link (root = `None`), so event dispatch can bubble target → ancestors.
    parent: Option<NodeId>,
    /// Computed result (filled by `compute`). Carried inline so a single generational
    /// arena owns everything per node — no parallel vecs to keep aligned.
    layout: Layout,
    /// Wrapped text (Text nodes only; consumed by render).
    text: Option<LineLayout>,
    /// Scroll offset (user/event-set; clamped to the scroll range at render).
    scroll: Point,
    /// Layout cache: `compute` short-circuits when clean and re-measured with a constraint
    /// it has already seen. Multi-slot so a node's intrinsic probes (Min/MaxContent) AND its
    /// final Definite size all cache — a dirty flex/grid parent re-probing CLEAN children
    /// hits the cache instead of re-measuring them. New/changed nodes are dirty.
    dirty: bool,
    cache: SmallVec<[(Constraints, Size); 4]>,
    /// Reactive scope owning this node's per-row effects (lazy/virtualized rows). Disposed
    /// when the node is freed (`remove_subtree`) — so recycling a lazy row tears down its
    /// `dyn_text`/effects automatically.
    row_scope: Option<crate::reactive::Scope>,
    /// Lazy stack's total content extent on the main axis (Σ all rows) — the scroll range,
    /// written by `measure_lazy` (which keeps `layout.size` = viewport). Drives the scrollbar.
    lazy_total: Option<u16>,
}

/// The computed result for a node, filled by [`compute_layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Layout {
    /// Top-left, relative to the parent's content box.
    pub location: Point,
    /// Border-box size (what the box actually occupies).
    pub size: Size,
    /// Natural extent of the content (children union + insets). May exceed `size` when
    /// content overflows — the scroll range is `content − size`.
    pub content: Size,
}

new_arena_key! {
    /// Handle into a [`LayoutTree`]'s node arena (generational — stale handles read `None`).
    pub struct NodeId;
}

/// A generational arena of nodes (adt `Arena`): stable, ABA-safe handles with O(1)
/// insert/remove + free-list reuse — so lazy containers can recycle node slots without
/// the backing storage growing unboundedly.
#[derive(Default)]
pub struct LayoutTree {
    nodes: Arena<Node, NodeId>,
    /// Per-node event handlers (side-table — most nodes have none; keeps `Node` lean and
    /// survives recycling via the generational key).
    handlers: std::collections::HashMap<NodeId, EventHandler>,
    /// Currently focused node (keyboard target). A stale key resolves to `None` safely.
    focused: Option<NodeId>,
    /// Node currently under the pointer (drives synthetic Enter/Exit).
    hovered: Option<NodeId>,
    /// Whether the current focus arrived via the KEYBOARD — the focus ring only paints when
    /// true (browser `:focus-visible`: mouse-click focus shows no ring).
    focus_visible: bool,
    /// Set by `dispatch` when an event actually changed visible state (focus/hover/ring or a
    /// handler `mark_dirty`) → the driver redraws. Avoids re-rendering on no-op input.
    redraw: bool,
    /// Set when a handler requested quit via `EventCtx::quit`.
    quit_requested: bool,
    /// Optional focus scope: when set, Tab navigation is confined to this subtree.
    focus_scope: Option<NodeId>,
    /// Overlay ring drawn around the focused node (render-only; `None` = no ring).
    focus_ring: Option<FocusRing>,
    /// Tree-level "needs re-layout" flag (set by `mark_dirty`). When clear, a change was
    /// paint-only (focus/hover/ring) → the driver can repaint without `compute_layout`.
    layout_dirty: bool,
    /// Are scrollbars currently shown? Set true on wheel; the (time-owning) driver clears it
    /// after an idle timeout → macOS-style auto-hide overlay scrollbars.
    scrollbars_active: bool,
    /// Appearance of the overlay scrollbar (glyph, thumb mode, colors). Tree-global.
    scrollbar: ScrollbarStyle,
    /// Root inherited colors (seed the render cascade). `Default` → the terminal's own default;
    /// the live backend overwrites these with the queried terminal fg/bg (via `termbg`) so
    /// `CurrentFg`/`CurrentBg` and alpha compositing resolve against the real colors.
    root_fg: Color,
    root_bg: Color,
}

/// How the scrollbar thumb is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThumbStyle {
    /// Solid whole-cell blocks — coarse, snaps the thumb to cell boundaries.
    #[default]
    Block,
    /// Sub-cell smooth: thumb position + end caps in 1/8-cell steps via partial block glyphs
    /// (`▁▂▃▄▅▆▇`), so the thumb glides instead of jumping a whole row at a time.
    Smooth,
}

/// Appearance of the overlay scrollbar. Set tree-global via [`LayoutTree::set_scrollbar_style`].
#[derive(Debug, Clone, Copy)]
pub struct ScrollbarStyle {
    pub thumb: ThumbStyle,
    /// Solid fill glyph for whole thumb cells (default `'█'`). Use e.g. `'▌'`/`'│'` for a thin
    /// bar. (Sub-cell caps in [`ThumbStyle::Smooth`] always use the eighth blocks.)
    pub glyph: char,
    /// Minimum thumb length in cells (so a huge list still shows a grabbable thumb).
    pub min_len: u16,
    /// Thumb color.
    pub fg: Color,
    /// Optional track glyph drawn behind the whole scrollable extent (e.g. `'│'`). `None` = a
    /// pure overlay (thumb only, no track).
    pub track: Option<char>,
    /// Track color — also the blend color behind a Smooth bottom cap (set it to your page
    /// background for a seamless cap).
    pub track_fg: Color,
}

impl Default for ScrollbarStyle {
    fn default() -> Self {
        Self {
            thumb: ThumbStyle::Block,
            glyph: '█',
            min_len: 1,
            fg: Color::Ansi(8), // dim gray
            track: None,
            track_fg: Color::Ansi(8),
        }
    }
}

impl LayoutTree {
    pub fn new() -> Self {
        Self {
            focus_ring: Some(FocusRing::default()),
            layout_dirty: true, // first frame must lay out
            ..Default::default()
        }
    }

    /// Set (or disable) the focus ring overlay.
    pub fn set_focus_ring(&mut self, ring: Option<FocusRing>) {
        self.focus_ring = ring;
    }

    pub fn new_node(&mut self, style: LayoutStyle, kind: NodeKind) -> NodeId {
        self.nodes.insert(Node {
            style,
            kind,
            children: Vec::new(),
            parent: None,
            layout: Layout::default(),
            text: None,
            scroll: Point::new(0, 0),
            dirty: true,
            cache: SmallVec::new(),
            row_scope: None,
            lazy_total: None,
        })
    }

    /// Attach a reactive scope to a node — disposed when the node is freed. Used by lazy
    /// list rows so their effects are torn down on recycle.
    pub fn set_row_scope(&mut self, node: NodeId, scope: crate::reactive::Scope) {
        if let Some(n) = self.nodes.get_mut(node) {
            n.row_scope = Some(scope);
        }
    }

    /// Update a lazy stack's row count (e.g. a reactive `count` param changed). Resizes the
    /// per-index height cache and marks the node dirty so it re-virtualizes. No-op if the node
    /// isn't a lazy stack.
    pub fn set_lazy_count(&mut self, node: NodeId, count: usize) {
        let changed = match self.nodes.get_mut(node).map(|n| &mut n.kind) {
            Some(NodeKind::Stack(s)) => s.set_lazy_count(count),
            _ => false,
        };
        if changed {
            self.mark_dirty(node);
        }
    }

    /// Mark a node and its ancestors dirty (clearing their layout caches) — they must
    /// re-`compute` next layout. Clean siblings/subtrees still short-circuit. Stops early once
    /// an already-dirty node is hit (its ancestors were marked by the prior call). Also flags
    /// the tree as layout-dirty so the driver re-lays-out (vs paint-only).
    pub fn mark_dirty(&mut self, mut node: NodeId) {
        self.layout_dirty = true;
        while let Some(n) = self.nodes.get_mut(node) {
            let was = n.dirty;
            let is_fragment = matches!(n.kind, NodeKind::Fragment);
            n.dirty = true;
            n.cache.clear(); // stale entries would mis-hit after a size change
            // Stop at an already-dirty ancestor (its chain was marked before) — but NOT at a
            // fragment: it's never `compute`d so its dirty flag never clears, and would wrongly
            // halt propagation to the real parent.
            if was && !is_fragment {
                break;
            }
            match n.parent {
                Some(p) => node = p,
                None => break,
            }
        }
    }

    /// Take the tree-level "needs re-layout" flag (set by `mark_dirty`). When false, only a
    /// repaint is needed (focus/hover/ring changed) — the driver can skip `compute_layout`.
    pub fn take_layout_dirty(&mut self) -> bool {
        std::mem::take(&mut self.layout_dirty)
    }

    /// Are scrollbars currently shown (recently scrolled)?
    pub fn scrollbars_active(&self) -> bool {
        self.scrollbars_active
    }

    /// Show/hide scrollbars. The driver hides them after an idle timeout (auto-hide).
    /// Set the overlay scrollbar's appearance (glyph, thumb mode, colors). Tree-global.
    pub fn set_scrollbar_style(&mut self, style: ScrollbarStyle) {
        self.scrollbar = style;
    }

    /// Set the root inherited fg/bg that seed the render cascade (e.g. the terminal's actual
    /// colors). `Color::Default` keeps the terminal's own default for that channel.
    pub fn set_root_colors(&mut self, fg: Color, bg: Color) {
        self.root_fg = fg;
        self.root_bg = bg;
    }

    pub fn set_scrollbars_active(&mut self, on: bool) {
        self.scrollbars_active = on;
    }

    /// Recursively free a node and its subtree, returning the slots to the arena and
    /// dropping any handlers / focus pointing into it.
    pub fn remove_subtree(&mut self, node: NodeId) {
        if let Some(p) = self.nodes.get(node).and_then(|n| n.parent) {
            self.mark_dirty(p); // child set changed → parent re-lays-out
        }
        if let Some(n) = self.nodes.remove(node) {
            self.handlers.remove(&node);
            if self.focused == Some(node) {
                // Redirect focus to the surviving parent (e.g. the lazy list) so keyboard scroll
                // survives a focused row being recycled out; else clear. (Can't test scrollable
                // here — during a lazy re-measure the container's kind is temporarily taken out.)
                self.focused = n.parent.filter(|&p| self.nodes.contains(p));
            }
            if self.hovered == Some(node) {
                self.hovered = None;
            }
            if let Some(scope) = n.row_scope {
                scope.dispose(); // tear down this row's reactive effects
            }
            for child in n.children {
                self.remove_subtree(child);
            }
        }
    }

    /// Convenience: a vertical stack (VStack / Column).
    pub fn new_vstack(&mut self, style: LayoutStyle) -> NodeId {
        self.new_node(style, NodeKind::Stack(StackLayout::vertical()))
    }

    /// Convenience: a horizontal stack (HStack / Row).
    pub fn new_hstack(&mut self, style: LayoutStyle) -> NodeId {
        self.new_node(style, NodeKind::Stack(StackLayout::horizontal()))
    }

    /// Convenience: an overlap stack (ZStack).
    pub fn new_zstack(&mut self, style: LayoutStyle) -> NodeId {
        self.new_node(style, NodeKind::Z(ZStack::new()))
    }

    /// Convenience: a grid with the given column tracks.
    pub fn new_grid(&mut self, style: LayoutStyle, grid: GridLayout) -> NodeId {
        self.new_node(style, NodeKind::Grid(grid))
    }

    /// Convenience: a text leaf node.
    pub fn new_text(&mut self, style: LayoutStyle, text: TextNode) -> NodeId {
        self.new_node(style, NodeKind::Text(text))
    }

    pub fn add_child(&mut self, parent: NodeId, child: NodeId) {
        self.nodes.get_mut(parent).unwrap().children.push(child);
        self.nodes.get_mut(child).unwrap().parent = Some(parent);
        self.mark_dirty(parent); // child set changed → parent re-lays-out
    }

    /// The computed layout of `node` (valid after [`compute_layout`]).
    pub fn layout(&self, node: NodeId) -> Layout {
        self.nodes.get(node).unwrap().layout
    }

    /// The wrapped text of a `Text` node (valid after [`compute_layout`]).
    pub fn text_layout(&self, node: NodeId) -> Option<&LineLayout> {
        self.nodes.get(node).unwrap().text.as_ref()
    }

    /// Current scroll offset of a node (before render-time clamping).
    pub fn scroll_of(&self, node: NodeId) -> Point {
        self.nodes.get(node).unwrap().scroll
    }

    /// Set a node's scroll offset (clamped when rendered). Marks dirty so a lazy stack
    /// re-measures its window (normal scroll re-layouts cheaply — its subtree stays clean).
    pub fn set_scroll(&mut self, node: NodeId, offset: Point) {
        self.nodes.get_mut(node).unwrap().scroll = offset;
        self.mark_dirty(node);
    }

    /// Scroll a lazy stack so item `i` lands at the top (clamped on next layout).
    pub fn scroll_to_item(&mut self, node: NodeId, i: usize) {
        let off = match &self.nodes.get(node).map(|n| &n.kind) {
            Some(NodeKind::Stack(s)) if s.is_lazy() => s.offset_of(i),
            _ => return,
        };
        self.scrollbars_active = true;
        self.set_scroll(node, Point::new(0, off));
    }

    /// Scroll a node by `dy` rows (positive = down). Floored at 0; further clamping happens
    /// at render (generic) / measure (lazy).
    pub fn scroll_by(&mut self, node: NodeId, dy: i32) {
        let cur = self.nodes.get(node).map(|n| n.scroll.y).unwrap_or(0) as i32;
        self.scrollbars_active = true;
        self.set_scroll(node, Point::new(0, (cur + dy).max(0) as u16));
    }

    /// Does `node` have any direct `Fragment` child? (Cheap O(children) check — gates whether
    /// flattening needs to allocate.)
    fn has_fragment_child(&self, node: NodeId) -> bool {
        self.nodes.get(node).is_some_and(|n| {
            n.children
                .iter()
                .any(|&c| matches!(self.nodes.get(c).map(|cn| &cn.kind), Some(NodeKind::Fragment)))
        })
    }

    /// `node`'s children with any `Fragment` children expanded (recursively) into THEIR
    /// children — the flat list layout/render/hit-test/focus operate on.
    fn flat_children(&self, node: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        if let Some(n) = self.nodes.get(node) {
            for &c in &n.children {
                if matches!(self.nodes.get(c).map(|cn| &cn.kind), Some(NodeKind::Fragment)) {
                    out.extend(self.flat_children(c));
                } else {
                    out.push(c);
                }
            }
        }
        out
    }

    /// Replace `node`'s children with `kids` (already-existing nodes), re-parenting them and
    /// preserving the given order. Used by keyed `for_each` to reorder/reuse rows.
    pub fn set_children(&mut self, node: NodeId, kids: &[NodeId]) {
        for &k in kids {
            if let Some(n) = self.nodes.get_mut(k) {
                n.parent = Some(node);
            }
        }
        if let Some(n) = self.nodes.get_mut(node) {
            n.children = kids.to_vec();
        }
        self.mark_dirty(node);
    }

    /// Free all children of `node` (used by the view layer's dynamic regions before a rebuild).
    pub fn clear_children_of(&mut self, node: NodeId) {
        let kids = self
            .nodes
            .get_mut(node)
            .map(|n| std::mem::take(&mut n.children))
            .unwrap_or_default();
        for k in kids {
            self.remove_subtree(k);
        }
        self.mark_dirty(node);
    }

    /// A node's current style (clone) — for reactive prop patches that change one field.
    pub fn style_of(&self, node: NodeId) -> LayoutStyle {
        self.nodes.get(node).map(|n| n.style.clone()).unwrap_or_default()
    }

    /// Replace a node's box-model style (used by the view layer's reactive `dyn_style`).
    pub fn set_style(&mut self, node: NodeId, style: LayoutStyle) {
        if let Some(n) = self.nodes.get_mut(node) {
            n.style = style;
        }
        self.mark_dirty(node);
    }

    /// Replace a `Text` node's content (used by the view layer's reactive text binding).
    pub fn set_text(&mut self, node: NodeId, mut text: TextNode) {
        if let Some(n) = self.nodes.get(node) {
            // Preserve the node's text alignment across reactive content swaps (dyn_text builds
            // a fresh TextNode with default style each update).
            if let NodeKind::Text(old) = &n.kind {
                text.style.align = old.style.align;
            }
            self.nodes.get_mut(node).unwrap().kind = NodeKind::Text(text);
            self.mark_dirty(node);
        }
    }
}

// ── events / focus ────────────────────────────────────────────────────────────

impl LayoutTree {
    /// Attach (or replace) an event handler on a node.
    pub fn set_handler(&mut self, node: NodeId, handler: EventHandler) {
        self.handlers.insert(node, handler);
    }

    /// The currently focused node, if any.
    pub fn focused(&self) -> Option<NodeId> {
        self.focused
    }

    /// Set focus directly (no validation that the node is focusable). Treated as programmatic
    /// (no focus ring) unless followed by [`set_focus_visible(true)`](Self::set_focus_visible).
    pub fn focus(&mut self, node: NodeId) {
        self.focused = Some(node);
    }

    /// Force whether the focus ring is shown (browser `:focus-visible`). Dispatch sets this
    /// automatically — true for keyboard focus, false for mouse — so this is only for tests /
    /// apps that focus programmatically.
    pub fn set_focus_visible(&mut self, v: bool) {
        self.focus_visible = v;
    }

    /// Confine Tab navigation to `scope`'s subtree (`None` = whole tree).
    pub fn set_focus_scope(&mut self, scope: Option<NodeId>) {
        self.focus_scope = scope;
    }

    /// Dispatch an event. `root` is the laid-out subtree's root (the one rendered):
    /// keys go to the focused node and bubble to ancestors; mouse hit-tests `(x, y)`,
    /// focuses-on-press, then bubbles. Unhandled Tab / Shift-Tab moves focus. Returns
    /// whether anything consumed it.
    pub fn dispatch(&mut self, root: NodeId, ev: Event) -> Handled {
        let (f0, h0, ring0) = (self.focused, self.hovered, self.focus_visible);
        let ld0 = self.layout_dirty;
        let mut ctx = EventCtx::default();
        let handled = match &ev {
            Event::Key(k) => {
                let h = self.bubble(self.focused, &ev, &mut ctx);
                if h == Handled::No {
                    match k.code {
                        KeyCode::Tab => {
                            ctx.focus = Some(FocusReq::Next);
                            Handled::Yes
                        }
                        KeyCode::BackTab => {
                            ctx.focus = Some(FocusReq::Prev);
                            Handled::Yes
                        }
                        // Arrows / PageUp-Down / Home-End scroll the focused scrollable
                        // (Left/Right = horizontal).
                        KeyCode::Up
                        | KeyCode::Down
                        | KeyCode::Left
                        | KeyCode::Right
                        | KeyCode::PageUp
                        | KeyCode::PageDown
                        | KeyCode::Home
                        | KeyCode::End => self.keyboard_scroll(k.code),
                        _ => Handled::No,
                    }
                } else {
                    h
                }
            }
            Event::Mouse(m) => {
                let target = self.hit_test(root, m.x, m.y);
                if let MouseKind::Down(_) = m.kind {
                    // Focus the nearest focusable ancestor of the hit node (the hit is often a
                    // non-focusable child, e.g. a button's text label); clicking a non-focusable
                    // area blurs (clears focus), like a browser.
                    ctx.focus = Some(match target.and_then(|t| self.focusable_ancestor(t)) {
                        Some(f) => FocusReq::Node(f),
                        None => FocusReq::Clear,
                    });
                }
                let h = self.bubble(target, &ev, &mut ctx);
                // Default wheel handling if no handler consumed it: scroll the nearest
                // scrollable ancestor under the pointer.
                if h == Handled::No {
                    let step: i32 = 3;
                    match m.kind {
                        MouseKind::ScrollUp => self.wheel_scroll(root, m.x, m.y, -step),
                        MouseKind::ScrollDown => self.wheel_scroll(root, m.x, m.y, step),
                        _ => {}
                    }
                }
                h
            }
            _ => self.bubble(self.focused, &ev, &mut ctx),
        };
        if let Some(req) = ctx.focus {
            self.apply_focus(root, req);
            // Ring is visible only for keyboard-driven focus (Tab/arrows), not mouse clicks.
            self.focus_visible = matches!(&ev, Event::Key(_));
        }
        // Any mouse event also updates hover state → synthetic Enter/Exit.
        if let Event::Mouse(m) = &ev {
            self.update_hover(root, m.x, m.y);
        }
        // Redraw only if something visible actually changed (focus/hover/ring) or a handler
        // asked for it — not on every no-op input.
        // `self.redraw` may already be set (e.g. a scroll during handling sets it directly —
        // robust against the `layout_dirty && !ld0` heuristic missing repeats), so OR it in.
        self.redraw = self.redraw
            || ctx.dirty
            || self.focused != f0
            || self.hovered != h0
            || self.focus_visible != ring0
            || (self.layout_dirty && !ld0); // wheel/handler caused a re-layout
        self.quit_requested |= ctx.quit;
        handled
    }

    /// Take the "needs redraw" flag set by the last `dispatch` (clears it).
    pub fn take_redraw(&mut self) -> bool {
        std::mem::take(&mut self.redraw)
    }

    /// Whether a handler requested quit (via `EventCtx::quit`).
    pub fn should_quit(&self) -> bool {
        self.quit_requested
    }

    /// The node currently under the pointer, if any.
    pub fn hovered(&self) -> Option<NodeId> {
        self.hovered
    }

    /// Recompute the hovered node for pointer `(x, y)`; on change, deliver `Exit` to the old
    /// node and `Enter` to the new (single target each — hover does NOT bubble, like CSS
    /// mouseenter/mouseleave).
    fn update_hover(&mut self, root: NodeId, x: u16, y: u16) {
        let new = self.hit_test(root, x, y);
        if new == self.hovered {
            return;
        }
        let old = self.hovered;
        self.hovered = new;
        let mut ctx = EventCtx::default();
        if let Some(o) = old {
            let ev = Event::Mouse(MouseEvent {
                kind: MouseKind::Exit,
                x,
                y,
                mods: Mods::empty(),
            });
            self.deliver(o, &ev, &mut ctx);
        }
        if let Some(n) = new {
            let ev = Event::Mouse(MouseEvent {
                kind: MouseKind::Enter,
                x,
                y,
                mods: Mods::empty(),
            });
            self.deliver(n, &ev, &mut ctx);
        }
        if let Some(req) = ctx.focus {
            self.apply_focus(root, req);
        }
    }

    /// Invoke a single node's handler (no bubbling).
    fn deliver(&mut self, node: NodeId, ev: &Event, ctx: &mut EventCtx) {
        if let Some(h) = self.handlers.get_mut(&node) {
            h(ev, ctx);
        }
    }

    /// Topmost node under `(x, y)` (deepest, last-painted wins), mirroring the render walk's
    /// origin/scroll accumulation. `None` if the point misses `root`.
    pub fn hit_test(&self, root: NodeId, x: u16, y: u16) -> Option<NodeId> {
        self.hit(root, Point::new(0, 0), x, y)
    }

    fn hit(&self, node: NodeId, origin: Point, x: u16, y: u16) -> Option<NodeId> {
        let n = self.nodes.get(node)?;
        // A fragment has no box: test its (flattened) rows at the SAME origin.
        if matches!(n.kind, NodeKind::Fragment) {
            for c in self.flat_children(node).into_iter().rev() {
                if let Some(hit) = self.hit(c, origin, x, y) {
                    return Some(hit);
                }
            }
            return None;
        }
        let abs = Point::new(origin.x + n.layout.location.x, origin.y + n.layout.location.y);
        if !Rect::new(abs, n.layout.size).contains(x, y) {
            return None; // outside this box → its children are clipped to it anyway
        }
        // Children paint after the parent, last on top → test in reverse for the topmost.
        let sx = n.scroll.x.min(n.layout.content.w.saturating_sub(n.layout.size.w));
        let sy = n.scroll.y.min(n.layout.content.h.saturating_sub(n.layout.size.h));
        let child_origin = Point::new(abs.x.saturating_sub(sx), abs.y.saturating_sub(sy));
        for c in self.flat_children(node).into_iter().rev() {
            if let Some(hit) = self.hit(c, child_origin, x, y) {
                return Some(hit);
            }
        }
        Some(node)
    }

    /// Is this node a virtualized (lazy) stack?
    fn is_lazy_node(&self, node: NodeId) -> bool {
        matches!(self.nodes.get(node).map(|n| &n.kind), Some(NodeKind::Stack(s)) if s.is_lazy())
    }

    /// Can this node be wheel-scrolled? (`overflow_y: Scroll`, or a lazy stack.)
    fn is_scrollable(&self, node: NodeId) -> bool {
        self.nodes.get(node).is_some_and(|n| {
            n.style.overflow_y == Overflow::Scroll || matches!(&n.kind, NodeKind::Stack(s) if s.is_lazy())
        })
    }

    /// Adjust the scroll of the nearest scrollable ancestor under `(x, y)` by `delta` rows.
    /// Generic overflow nodes clamp to `[0, content − size]`; a lazy stack clamps itself in
    /// `measure_lazy` (it owns the total), so we only floor at 0 here.
    fn wheel_scroll(&mut self, root: NodeId, x: u16, y: u16, delta: i32) {
        let Some(hit) = self.hit_test(root, x, y) else {
            return;
        };
        let mut cur = Some(hit);
        while let Some(node) = cur {
            if self.is_scrollable(node) {
                self.apply_scroll_y(node, delta);
                return;
            }
            cur = self.nodes.get(node).and_then(|n| n.parent);
        }
    }

    /// Apply a vertical scroll delta to one node (floored at 0; generic nodes clamp to their
    /// content extent, a lazy stack self-clamps in `measure_lazy`). Reveals the scrollbar +
    /// marks dirty. Shared by wheel + keyboard scrolling.
    fn apply_scroll_y(&mut self, node: NodeId, delta: i32) {
        let l = self.nodes.get(node).unwrap().layout;
        let lazy = self.is_lazy_node(node);
        let n = self.nodes.get_mut(node).unwrap();
        let mut next = (n.scroll.y as i32).saturating_add(delta).max(0);
        if !lazy {
            next = next.min(l.content.h.saturating_sub(l.size.h) as i32);
        }
        n.scroll.y = next as u16;
        self.scrollbars_active = true; // reveal the bar; driver hides it when idle
        self.redraw = true; // a scroll is always a visible change → guarantee a repaint
        self.mark_dirty(node);
    }

    /// Horizontal sibling of [`apply_scroll_y`] — scrolls the x axis (generic clamp; lazy stacks
    /// are vertical-only so always generic here).
    fn apply_scroll_x(&mut self, node: NodeId, delta: i32) {
        let l = self.nodes.get(node).unwrap().layout;
        let n = self.nodes.get_mut(node).unwrap();
        let next = (n.scroll.x as i32)
            .saturating_add(delta)
            .max(0)
            .min(l.content.w.saturating_sub(l.size.w) as i32);
        n.scroll.x = next as u16;
        self.scrollbars_active = true;
        self.redraw = true;
        self.mark_dirty(node);
    }

    /// `node` itself if vertically scrollable, else its nearest such ancestor.
    fn scrollable_self_or_ancestor(&self, node: NodeId) -> Option<NodeId> {
        self.scrollable_ancestor_on(node, false)
    }

    /// Walk `node` → ancestors for the first node scrollable on the given axis. `horizontal` →
    /// `overflow_x: Scroll`; else `overflow_y: Scroll` or a lazy stack.
    fn scrollable_ancestor_on(&self, node: NodeId, horizontal: bool) -> Option<NodeId> {
        let mut cur = Some(node);
        while let Some(c) = cur {
            let ok = self.nodes.get(c).is_some_and(|n| {
                if horizontal {
                    n.style.overflow_x == Overflow::Scroll
                } else {
                    n.style.overflow_y == Overflow::Scroll
                        || matches!(&n.kind, NodeKind::Stack(s) if s.is_lazy())
                }
            });
            if ok {
                return Some(c);
            }
            cur = self.nodes.get(c).and_then(|n| n.parent);
        }
        None
    }

    /// Handle a scroll key (arrows, PageUp/Down, Home/End) on the focused node's scrollable
    /// ancestor — vertical for Up/Down/Page/Home/End, horizontal for Left/Right. Focus-gated.
    fn keyboard_scroll(&mut self, code: KeyCode) -> Handled {
        let focused = match self.focused {
            Some(f) => f,
            None => return Handled::No,
        };
        let horizontal = matches!(code, KeyCode::Left | KeyCode::Right);
        let Some(target) = self.scrollable_ancestor_on(focused, horizontal) else {
            return Handled::No;
        };
        let Some(n) = self.nodes.get(target) else {
            return Handled::No;
        };
        // A page = the CONTENT viewport (box minus border + padding), not the full box — else a
        // bordered list pages past a viewport and skips rows.
        let inset = n.style.padding.plus(n.style.border.edges());
        let page = n.layout.size.h.saturating_sub(inset.top + inset.bottom) as i32;
        match code {
            KeyCode::Left => self.apply_scroll_x(target, -1),
            KeyCode::Right => self.apply_scroll_x(target, 1),
            KeyCode::Up => self.apply_scroll_y(target, -1),
            KeyCode::Down => self.apply_scroll_y(target, 1),
            KeyCode::PageUp => self.apply_scroll_y(target, -page),
            KeyCode::PageDown => self.apply_scroll_y(target, page),
            KeyCode::Home => self.apply_scroll_y(target, i32::MIN / 2), // floored to 0
            KeyCode::End => self.apply_scroll_y(target, i32::MAX / 2),  // clamped to the bottom
            _ => return Handled::No,
        }
        Handled::Yes
    }

    /// The hit node itself if focusable, else its nearest focusable ancestor.
    fn focusable_ancestor(&self, mut node: NodeId) -> Option<NodeId> {
        loop {
            let n = self.nodes.get(node)?;
            if n.style.focusable {
                return Some(node);
            }
            node = n.parent?;
        }
    }

    /// Walk target → ancestors, invoking handlers until one consumes the event.
    fn bubble(&mut self, target: Option<NodeId>, ev: &Event, ctx: &mut EventCtx) -> Handled {
        let mut cur = target;
        while let Some(node) = cur {
            if let Some(h) = self.handlers.get_mut(&node) {
                if h(ev, ctx) == Handled::Yes {
                    return Handled::Yes;
                }
            }
            cur = self.nodes.get(node).and_then(|n| n.parent);
        }
        Handled::No
    }

    fn apply_focus(&mut self, root: NodeId, req: FocusReq) {
        match req {
            FocusReq::Node(n) => self.focused = Some(n),
            FocusReq::Clear => self.focused = None,
            FocusReq::Next => self.move_focus(root, 1),
            FocusReq::Prev => self.move_focus(root, -1),
        }
        if let Some(f) = self.focused {
            self.scroll_into_view(root, f);
        }
    }

    /// If `node` sits inside a scrollable ancestor and isn't fully visible, scroll that ancestor
    /// the minimum amount to bring it into view (vertical). Called on focus change so Tab-ing to
    /// a partially/below-the-fold item reveals it.
    fn scroll_into_view(&mut self, root: NodeId, node: NodeId) {
        // Nearest scrollable ANCESTOR (not the node itself).
        let mut cur = self.nodes.get(node).and_then(|n| n.parent);
        let container = loop {
            match cur {
                Some(c) if self.is_scrollable(c) => break c,
                Some(c) => cur = self.nodes.get(c).and_then(|n| n.parent),
                None => return,
            }
        };
        let Some((node_abs, node_size)) = abs_rect(self, root, node) else { return };
        let Some((cont_abs, cont_size)) = abs_rect(self, root, container) else { return };
        let inset = {
            let s = &self.nodes.get(container).unwrap().style;
            s.padding.plus(s.border.edges())
        };
        let band_top = (cont_abs.y + inset.top) as i32;
        let viewport = cont_size.h.saturating_sub(inset.top + inset.bottom) as i32;
        let band_bot = band_top + viewport;
        let (top, bot) = (node_abs.y as i32, node_abs.y as i32 + node_size.h as i32);
        let delta = if top < band_top {
            top - band_top // above the fold → scroll up
        } else if bot > band_bot {
            bot - band_bot // below the fold → scroll down
        } else {
            0
        };
        if delta != 0 {
            self.apply_scroll_y(container, delta);
        }
    }

    fn move_focus(&mut self, root: NodeId, dir: i32) {
        let start = self.focus_scope.unwrap_or(root);
        let mut order = Vec::new();
        self.collect_focusable(start, &mut order);
        if order.is_empty() {
            return;
        }
        let n = order.len() as i32;
        let idx = self
            .focused
            .and_then(|f| order.iter().position(|&x| x == f))
            .map(|i| i as i32);
        let next = match idx {
            Some(i) => order[(((i + dir) % n + n) % n) as usize],
            None => order[if dir > 0 { 0 } else { order.len() - 1 }],
        };
        self.focused = Some(next);
    }

    /// Pre-order (tree-order) collection of focusable nodes — the Tab order.
    fn collect_focusable(&self, node: NodeId, out: &mut Vec<NodeId>) {
        if let Some(n) = self.nodes.get(node) {
            if n.style.focusable {
                out.push(node);
            }
            for &c in &n.children {
                self.collect_focusable(c, out);
            }
        }
    }
}

// ── the compute() protocol ──────────────────────────────────────────────────

/// Available space on one axis: definite, or an intrinsic-sizing probe (used in L2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AvailableSpace {
    Definite(u16),
    MinContent,
    MaxContent,
}

impl AvailableSpace {
    fn definite(self) -> Option<u16> {
        match self {
            AvailableSpace::Definite(n) => Some(n),
            _ => None,
        }
    }
}

/// Available space on each axis for a node's content box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Constraints {
    pub available_w: AvailableSpace,
    pub available_h: AvailableSpace,
}

struct Output {
    size: Size,
}

/// Lay out the tree rooted at `root` into `available` cells. Fills every node's [`Layout`].
pub fn compute_layout(tree: &mut LayoutTree, root: NodeId, available: Size) {
    let c = Constraints {
        available_w: AvailableSpace::Definite(available.w),
        available_h: AvailableSpace::Definite(available.h),
    };

    compute(tree, root, c);
}

/// Resolve a node's size and place its children. Inline (width) is resolved first, then
/// the block algorithm runs (children stack), then block (height) — the universal order.
fn compute(tree: &mut LayoutTree, node: NodeId, c: Constraints) -> Output {
    {
        // Incremental short-circuit: a clean node re-measured with a constraint it already
        // computed reuses that result — skip the algorithm + child recursion (whole subtree).
        let n = tree.nodes.get(node).unwrap();
        if !n.dirty {
            if let Some(&(_, size)) = n.cache.iter().find(|(cc, _)| *cc == c) {
                return Output { size };
            }
        }
    }
    let style = tree.nodes.get(node).unwrap().style.clone();
    let pad_h = style.padding.horizontal();
    let pad_v = style.padding.vertical();

    let border_h = style.border.horizontal();
    let border_v = style.border.vertical();

    // 1. Decide the content-box space handed to the algorithm. A determinate size →
    //    `Definite(content)`. A content-driven size (auto/%-indefinite) → pass the
    //    incoming space THROUGH so an intrinsic probe (Min/MaxContent) reaches the
    //    algorithm instead of collapsing to 0. width-auto fills; height-auto hugs.
    let inline_avail = match style.width {
        Length::Cells(n) => AvailableSpace::Definite(n.saturating_sub(pad_h + border_h)),
        Length::Percent(p) => match c.available_w.definite() {
            Some(_) => {
                AvailableSpace::Definite(pct(p, c.available_w).saturating_sub(pad_h + border_h))
            }
            None => c.available_w, // %-of-indefinite → probe through
        },
        Length::Auto | Length::FitContent => match c.available_w {
            AvailableSpace::Definite(n) => {
                AvailableSpace::Definite(n.saturating_sub(pad_h + border_h))
            }
            probe => probe, // size to content
        },
    };
    let block_avail = match style.height {
        Length::Cells(n) => AvailableSpace::Definite(n.saturating_sub(pad_v + border_v)),
        Length::Percent(p) => match c.available_h.definite() {
            Some(_) => {
                AvailableSpace::Definite(pct(p, c.available_h).saturating_sub(pad_v + border_v))
            }
            None => c.available_h,
        },
        Length::Auto | Length::FitContent => c.available_h, // pass through; algorithm sizes to content
    };

    // 2. Run the node's algorithm over the content box → content size. Take the algorithm
    //    out of the node so the scope can borrow the tree mutably; put it back after.
    let mut kind = std::mem::replace(&mut tree.nodes.get_mut(node).unwrap().kind, NodeKind::Noop);
    // A scroll axis measures its content UNBOUNDED, so children take their natural size on
    // that axis and can exceed the (definite) box → a scroll range. A non-scroll axis still
    // constrains (e.g. width wraps text) — that's why scroll is opt-in per axis.
    let cc = Constraints {
        available_w: if style.overflow_x == Overflow::Scroll {
            AvailableSpace::MaxContent
        } else {
            inline_avail
        },
        available_h: if style.overflow_y == Overflow::Scroll {
            AvailableSpace::MaxContent
        } else {
            block_avail
        },
    };
    // Only pay for flattening when this node actually has fragment children.
    let flat = if tree.has_fragment_child(node) {
        Some(tree.flat_children(node))
    } else {
        None
    };
    let content = {
        let mut scope = LayoutScope {
            tree,
            node,
            inset: style.padding.plus(style.border.edges()),
            flat,
        };
        match &mut kind {
            NodeKind::Stack(a) => a.measure(&mut scope, cc),
            NodeKind::Flex(a) => a.measure(&mut scope, cc),
            NodeKind::Z(a) => a.measure(&mut scope, cc),
            NodeKind::Grid(a) => a.measure(&mut scope, cc),
            NodeKind::Text(a) => a.measure(&mut scope, cc),
            NodeKind::Custom(a) => a.measure(&mut scope, cc),
            // Never reached for fragments (flattened out of child lists), but be exhaustive.
            NodeKind::Noop | NodeKind::Fragment => Size::default(),
        }
    };
    tree.nodes.get_mut(node).unwrap().kind = kind;

    // 3. Finalize the border-box size. Determinate → use it; content-driven (auto /
    //    %-indefinite / probe) → the algorithm's intrinsic content + padding. The one
    //    asymmetry: width-auto FILLS a definite parent, height-auto HUGS content.
    let width = match style.width {
        Length::Cells(n) => n,
        Length::Percent(p) => match c.available_w.definite() {
            Some(_) => pct(p, c.available_w),
            None => content.w + pad_h + border_h,
        },
        Length::Auto => match c.available_w {
            AvailableSpace::Definite(n) => n,  // fill
            _ => content.w + pad_h + border_h, // probe → intrinsic
        },
        Length::FitContent => match c.available_w.definite() {
            Some(n) => (content.w + pad_h + border_h).min(n), // hug, capped at available
            None => content.w + pad_h + border_h,
        },
    };
    let width = clamp_dim(width, style.min_width, style.max_width, c.available_w);

    let height = match style.height {
        Length::Cells(n) => n,
        Length::Percent(p) => match c.available_h.definite() {
            Some(_) => pct(p, c.available_h),
            None => content.h + pad_v + border_v,
        },
        Length::Auto => content.h + pad_v + border_v, // hug (NOT fill — the CSS-correct asymmetry)
        Length::FitContent => match c.available_h.definite() {
            Some(n) => (content.h + pad_v + border_v).min(n),
            None => content.h + pad_v + border_v,
        },
    };
    let height = clamp_dim(height, style.min_height, style.max_height, c.available_h);

    let size = Size::new(width, height);
    // Natural content extent (children union + insets). When a fixed/clamped box is smaller
    // than this, the difference is the scroll range. Always ≥ size on each axis.
    let content_extent = Size::new(
        (content.w + pad_h + border_h).max(width),
        (content.h + pad_v + border_v).max(height),
    );
    let n = tree.nodes.get_mut(node).unwrap();
    n.layout.size = size;
    n.layout.content = content_extent;
    n.dirty = false;
    // Cache this (constraint → size). Keep the last few (covers Min/Max/Definite probes).
    if n.cache.len() >= 4 {
        n.cache.remove(0);
    }
    n.cache.push((c, size));
    Output { size }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BorderKind {
    #[default]
    Light, // 25% Opacity Block (░)  / Thin Line (─)
    Medium, // 50% Opacity Block (▒)  / Normal line
    Heavy,  // 75% Opacity Block (▓)  / Thick Line (━)
    Full,   // 100% Solid Block (█)   / Full fallback
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderStyle {
    Plain(BorderKind), // Standard Unicode characters (allows Light vs Heavy)
    Ascii,
    Double,
    Rounded,
    Filled(BorderKind),
}

impl Default for BorderStyle {
    fn default() -> Self {
        Self::Plain(BorderKind::Light)
    }
}

/// The focus overlay ring: a 1-cell outline drawn just OUTSIDE the focused node's box
/// (CSS `outline`, not `border`) — purely a render concern, never affects layout.
#[derive(Debug, Clone, Copy)]
pub struct FocusRing {
    pub style: BorderStyle,
    pub fg: Color,
}

impl Default for FocusRing {
    fn default() -> Self {
        Self {
            style: BorderStyle::Rounded,
            fg: Color::Ansi(4), // blue accent
        }
    }
}

/// One border side or corner: a glyph with a thickness and its own colors. `width == 0`
/// means the side is absent — no `Option` needed. `Default`/`CurrentFg`/`CurrentBg` colors
/// resolve against the node's cascade at paint time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BorderSide {
    pub ch: char,
    pub width: u16,
    pub fg: Color,
    pub bg: Color,
}

impl BorderSide {
    /// A side glyph at `width`, colors inheriting the node (`Default`).
    pub const fn glyph(ch: char, width: u16) -> Self {
        Self {
            ch,
            width,
            fg: Color::Default,
            bg: Color::Default,
        }
    }
    /// Present (drawn) iff it has thickness.
    pub fn present(self) -> bool {
        self.width > 0
    }
}

/// A node's border: per-side + per-corner glyphs, thickness, and colors in ONE struct.
/// Layout reads only thickness (`horizontal`/`vertical`/`edges`); the renderer reads the
/// glyphs + colors. No separate paint blob, no `Option` (absent = `width 0`). Fields are
/// public — set an individual side's color directly (e.g. `border.t.fg = …`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Border {
    pub t: BorderSide,
    pub r: BorderSide,
    pub b: BorderSide,
    pub l: BorderSide,
    pub tl: BorderSide,
    pub tr: BorderSide,
    pub br: BorderSide,
    pub bl: BorderSide,
}

/// Glyph set for a [`BorderStyle`] (no widths/colors — those are applied per side).
struct Glyphs {
    t: char,
    r: char,
    b: char,
    l: char,
    tl: char,
    tr: char,
    br: char,
    bl: char,
}

impl Border {
    /// Uniform border: every side shares one style + width.
    pub fn new(style: BorderStyle, width: u16) -> Self {
        Self::sized(style, width, width)
    }

    /// Border with independent horizontal (`x` = left/right column count) and vertical
    /// (`y` = top/bottom row count) thickness. Terminal cells are ~2× taller than wide, so
    /// `sized(style, 2, 1)` reads as a roughly even ring for thick/filled styles.
    pub fn sized(style: BorderStyle, x: u16, y: u16) -> Self {
        let g = Self::glyphs(style);
        let corner = x.max(y).max(1); // corners just need to be present; block uses x×y
        Self {
            t: BorderSide::glyph(g.t, y),
            b: BorderSide::glyph(g.b, y),
            l: BorderSide::glyph(g.l, x),
            r: BorderSide::glyph(g.r, x),
            tl: BorderSide::glyph(g.tl, corner),
            tr: BorderSide::glyph(g.tr, corner),
            br: BorderSide::glyph(g.br, corner),
            bl: BorderSide::glyph(g.bl, corner),
        }
    }

    /// Total horizontal thickness (left + right). Corners follow their adjacent sides.
    pub fn horizontal(&self) -> u16 {
        self.l.width + self.r.width
    }
    /// Total vertical thickness (top + bottom).
    pub fn vertical(&self) -> u16 {
        self.t.width + self.b.width
    }
    /// Thickness as `Edges` (for the content inset).
    pub fn edges(&self) -> Edges {
        Edges {
            top: self.t.width,
            right: self.r.width,
            bottom: self.b.width,
            left: self.l.width,
        }
    }

    fn sides_mut(&mut self) -> [&mut BorderSide; 8] {
        [
            &mut self.t,
            &mut self.r,
            &mut self.b,
            &mut self.l,
            &mut self.tl,
            &mut self.tr,
            &mut self.br,
            &mut self.bl,
        ]
    }

    /// Builder: set foreground on ALL sides (per-side via direct field access).
    pub fn fg(mut self, fg: Color) -> Self {
        for s in self.sides_mut() {
            s.fg = fg;
        }
        self
    }
    /// Builder: set background on ALL sides.
    pub fn bg(mut self, bg: Color) -> Self {
        for s in self.sides_mut() {
            s.bg = bg;
        }
        self
    }

    /// Glyphs for a border style.
    fn glyphs(style: BorderStyle) -> Glyphs {
        let row = |t, r, b, l, tl, tr, br, bl| Glyphs {
            t,
            r,
            b,
            l,
            tl,
            tr,
            br,
            bl,
        };
        match style {
            BorderStyle::Ascii => row('-', '|', '-', '|', '+', '+', '+', '+'),
            BorderStyle::Double => row('═', '║', '═', '║', '╔', '╗', '╝', '╚'),
            BorderStyle::Rounded => row('─', '│', '─', '│', '╭', '╮', '╯', '╰'),
            BorderStyle::Filled(kind) => {
                let c = match kind {
                    BorderKind::Light => '░',
                    BorderKind::Medium => '▒',
                    BorderKind::Heavy => '▓',
                    BorderKind::Full => '█',
                };
                row(c, c, c, c, c, c, c, c)
            }
            BorderStyle::Plain(BorderKind::Light) | BorderStyle::Plain(BorderKind::Medium) => {
                row('─', '│', '─', '│', '┌', '┐', '┘', '└')
            }
            BorderStyle::Plain(BorderKind::Heavy) | BorderStyle::Plain(BorderKind::Full) => {
                row('━', '┃', '━', '┃', '┏', '┓', '┛', '┗')
            }
        }
    }
}

// ── tree rendering ───────────────────────────────────────────────────────────

/// Walk the laid-out tree and paint it into `buf`. Resolves the color cascade top-down,
/// seeded with the terminal default. Call after [`compute_layout`].
pub fn render_tree(tree: &LayoutTree, root: NodeId, buf: &mut Buffer) {
    let screen = Rect::new(Point::new(0, 0), buf.size());
    render_node(
        tree,
        root,
        Point::new(0, 0),
        screen,
        tree.root_fg,
        tree.root_bg,
        buf,
    );

    // Focus ring as a GLOBAL last pass (above everything, clipped only to the screen) — an
    // overlay/outline that spills outside the node's box, so it isn't clipped by the parent's
    // tight default-clip the way an in-walk draw would be.
    if let (Some(node), true, Some(ring)) = (tree.focused, tree.focus_visible, tree.focus_ring) {
        if let Some((abs, size)) = abs_rect(tree, root, node) {
            // Resolve the node's colors so a CurrentFg/Default ring inherits the cascade.
            let fg = ring_fg(tree, root, node);
            draw_focus_ring(buf, abs, size, &ring, screen, fg);
        }
    }
}

/// Absolute top-left + size of `node` within `root`'s render, accumulating ancestor
/// locations and (clamped) scroll offsets — mirrors the render walk.
fn abs_rect(tree: &LayoutTree, root: NodeId, node: NodeId) -> Option<(Point, Size)> {
    // chain root → … → node
    let mut chain = vec![node];
    let mut cur = node;
    while cur != root {
        cur = tree.nodes.get(cur)?.parent?;
        chain.push(cur);
    }
    chain.reverse();
    let mut origin = Point::new(0, 0);
    for (i, &n) in chain.iter().enumerate() {
        let l = tree.nodes.get(n)?.layout;
        let abs = Point::new(origin.x + l.location.x, origin.y + l.location.y);
        if i + 1 == chain.len() {
            return Some((abs, l.size));
        }
        let s = tree.nodes.get(n)?.scroll;
        let sx = s.x.min(l.content.w.saturating_sub(l.size.w));
        let sy = s.y.min(l.content.h.saturating_sub(l.size.h));
        origin = Point::new(abs.x.saturating_sub(sx), abs.y.saturating_sub(sy));
    }
    None
}

/// The resolved foreground color at `node` (walking the cascade from `root`), so a default
/// focus ring picks up inherited color.
fn ring_fg(tree: &LayoutTree, root: NodeId, node: NodeId) -> Color {
    let mut chain = vec![node];
    let mut cur = node;
    while cur != root {
        match tree.nodes.get(cur).and_then(|n| n.parent) {
            Some(p) => {
                cur = p;
                chain.push(p);
            }
            None => break,
        }
    }
    chain.reverse();
    let (mut fg, mut bg) = (Color::Default, Color::Default);
    for &n in &chain {
        let st = &tree.nodes.get(n).unwrap().style;
        fg = st.fg.resolve_fg(fg, bg);
        bg = st.bg.resolve_bg(fg, bg);
    }
    fg
}

/// Paint `node` (and its subtree). `clip` bounds what may be drawn; `in_fg`/`in_bg` are the
/// inherited colors. A clip/scroll node shrinks `clip` to its box and slides its children by
/// the (clamped) scroll offset.
fn render_node(
    tree: &LayoutTree,
    node: NodeId,
    origin: Point,
    clip: Rect,
    in_fg: Color,
    in_bg: Color,
    buf: &mut Buffer,
) {
    // A Fragment is transparent: no box, no clip/offset — render its (flattened) children at
    // the SAME origin + clip. (Only reached when a fragment is the render root; as a child it
    // was already flattened away by the parent.)
    if matches!(tree.nodes.get(node).unwrap().kind, NodeKind::Fragment) {
        for child in tree.flat_children(node) {
            render_node(tree, child, origin, clip, in_fg, in_bg, buf);
        }
        return;
    }

    let l = tree.layout(node);
    let abs = Point::new(origin.x + l.location.x, origin.y + l.location.y);
    let style = &tree.nodes.get(node).unwrap().style;

    // Resolve this node's colors. fg resolves against the inherited pair; bg then resolves
    // against the node's OWN fg (so `bg: CurrentFg` = this element's color, like CSS).
    let fg = style.fg.resolve_fg(in_fg, in_bg);
    let bg = style.bg.resolve_bg(fg, in_bg);

    // This node's clip: shrink to its box on each axis that clips/scrolls (a Visible axis
    // keeps the inherited bound). Build per-axis so one axis can clip while the other spills.
    let (cx0, cx1) = if style.overflow_x.clips() {
        (abs.x.max(clip.origin.x), (abs.x + l.size.w).min(clip.right()))
    } else {
        (clip.origin.x, clip.right())
    };
    let (cy0, cy1) = if style.overflow_y.clips() {
        (abs.y.max(clip.origin.y), (abs.y + l.size.h).min(clip.bottom()))
    } else {
        (clip.origin.y, clip.bottom())
    };
    let node_clip = if cx1 <= cx0 || cy1 <= cy0 {
        Rect::default()
    } else {
        Rect::new(Point::new(cx0, cy0), Size::new(cx1 - cx0, cy1 - cy0))
    };

    // Background: fill the node's whole rect when it has a concrete bg (drawn first, so the
    // border and content paint over it).
    if bg != Color::Default {
        fill_rect(
            buf,
            abs,
            l.size,
            Style {
                fg,
                bg,
                ..Default::default()
            },
            node_clip,
        );
    }

    // Border: paint the ring (clipped to the node's box).
    let border = style.border;
    if border != Border::default() {
        draw_border(buf, abs, l.size, &border, fg, bg, node_clip);
    }

    // Children clip to the CONTENT box (inside padding + border) so content (e.g. a scroll/
    // lazy list's rows) can't overdraw the node's own border/padding.
    let inset = style.padding.plus(style.border.edges());
    let content_box = Rect::new(
        Point::new(abs.x + inset.left, abs.y + inset.top),
        Size::new(
            l.size.w.saturating_sub(inset.left + inset.right),
            l.size.h.saturating_sub(inset.top + inset.bottom),
        ),
    );
    let content_clip = node_clip.intersect(content_box);

    // Scroll = origin shift (not a layout change): clamp to the range, slide children up/left.
    let scroll = tree.scroll_of(node);
    let sx = scroll.x.min(l.content.w.saturating_sub(l.size.w));
    let sy = scroll.y.min(l.content.h.saturating_sub(l.size.h));
    // saturating: a container scrolled past its own screen origin can't go negative in u16;
    // the clip hides the off-top/left content anyway. (Full negative offsets = future i32 walk.)
    let child_origin = Point::new(abs.x.saturating_sub(sx), abs.y.saturating_sub(sy));

    match &tree.nodes.get(node).unwrap().kind {
        NodeKind::Text(tn) => crate::render::render(
            tree.text_layout(node).unwrap(),
            &tn.measured,
            buf,
            content_box.origin, // start INSIDE the border/padding (not the box corner)
            content_clip,
            Point::new(0, 0),
            tn.line_height,
            tn.style.align,
            content_box.size.w, // fill the content width (align/justify reference)
            fg,
            bg,
        ),
        NodeKind::Noop => {}
        // Containers recurse with the content clip + scroll-shifted origin. Flatten so a
        // fragment child's rows render as direct children of this container.
        _ => {
            for child in tree.flat_children(node) {
                render_node(tree, child, child_origin, content_clip, fg, bg, buf)
            }
        }
    }

    // Overlay scrollbar (auto-hide): a thumb floating over the right edge when scrolled.
    if tree.scrollbars_active {
        draw_scrollbar(tree, node, abs, l.size, node_clip, buf);
    }
    // Focus ring is NOT drawn here — it's a global last pass in `render_tree` (clipped only to
    // the screen) so it can spill outside the node without being cut by the parent's clip.
}

/// Draw macOS-style overlay scrollbar thumbs — a vertical bar on the right edge (lazy stack or
/// `overflow_y: Scroll`) and/or a horizontal bar on the bottom (`overflow_x: Scroll`). Floats
/// over content; reserves no space.
fn draw_scrollbar(tree: &LayoutTree, node: NodeId, at: Point, size: Size, clip: Rect, buf: &mut Buffer) {
    let n = tree.nodes.get(node).unwrap();
    let v = matches!(&n.kind, NodeKind::Stack(s) if s.is_lazy()) || n.style.overflow_y == Overflow::Scroll;
    let h = n.style.overflow_x == Overflow::Scroll;
    if v {
        draw_bar(tree, node, at, size, clip, buf, false);
    }
    if h {
        draw_bar(tree, node, at, size, clip, buf, true);
    }
}

/// Draw one overlay scrollbar thumb. `horizontal` picks the axis: the thumb runs along the main
/// axis on the far edge (right column for vertical, bottom row for horizontal). Block = solid;
/// Smooth = 1/8-cell using fill-from-near blocks (`▁..█` / `▏..█`), with the far cap drawn in
/// REVERSE video so its empty part uses the terminal's real background.
fn draw_bar(
    tree: &LayoutTree,
    node: NodeId,
    at: Point,
    size: Size,
    clip: Rect,
    buf: &mut Buffer,
    horizontal: bool,
) {
    const VERT: [&str; 9] = [" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"]; // fill from bottom
    const HORIZ: [&str; 9] = [" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█"]; // fill from left

    let n = tree.nodes.get(node).unwrap();
    let inset = n.style.border.edges();
    // Main-axis viewport (inside the border) + total content extent.
    let (viewport, total) = if horizontal {
        (size.w.saturating_sub(inset.left + inset.right), n.layout.content.w)
    } else {
        // Vertical: a lazy stack reports its scrollable total via `lazy_total`.
        (size.h.saturating_sub(inset.top + inset.bottom), n.lazy_total.unwrap_or(n.layout.content.h))
    };
    if viewport == 0 || total <= viewport {
        return; // nothing to scroll → no bar
    }
    let scroll = if horizontal { n.scroll.x } else { n.scroll.y }.min(total - viewport) as u32;
    let sb = tree.scrollbar;
    let glyphs = if horizontal { &HORIZ } else { &VERT };

    // Map a main-axis index `i` (0..viewport) to the cell — fixed cross position on the far edge.
    let cell = |i: u16| -> (u16, u16) {
        if horizontal {
            (at.x + inset.left + i, at.y + size.h.saturating_sub(1 + inset.bottom))
        } else {
            (at.x + size.w.saturating_sub(1 + inset.right), at.y + inset.top + i)
        }
    };

    let vp = viewport as u32;
    let tot = total as u32;
    let min_len = sb.min_len.max(1) as u32;
    let mut gbuf = [0u8; 4];
    let glyph = sb.glyph.encode_utf8(&mut gbuf);
    let style = Style { fg: sb.fg, ..Default::default() };

    // Optional track behind the whole extent.
    if let Some(tg) = sb.track {
        let mut tbuf = [0u8; 4];
        let tg = tg.encode_utf8(&mut tbuf);
        let tstyle = Style { fg: sb.track_fg, ..Default::default() };
        for i in 0..viewport {
            let (x, y) = cell(i);
            if clip.contains(x, y) {
                buf.set_grapheme(x, y, tg, 1, tstyle);
            }
        }
    }

    match sb.thumb {
        ThumbStyle::Block => {
            let thumb_len = ((vp * vp / tot).max(min_len)).min(vp) as u16;
            let track = viewport - thumb_len; // travel room
            let thumb_start = ((scroll * track as u32) / (tot - vp)) as u16;
            for i in 0..thumb_len {
                let (x, y) = cell(thumb_start + i);
                if clip.contains(x, y) {
                    buf.set_grapheme(x, y, glyph, 1, style);
                }
            }
        }
        ThumbStyle::Smooth => {
            let vp8 = vp * 8;
            let tot8 = tot * 8;
            let len8 = ((vp8 * vp8 / tot8).max(min_len * 8)).min(vp8);
            let track8 = vp8 - len8;
            let start8 = if tot8 > vp8 { (scroll * 8) * track8 / (tot8 - vp8) } else { 0 };
            let end8 = start8 + len8;
            let rev = Style { fg: sb.fg, attrs: Attrs::REVERSE, ..Default::default() };
            for i in 0..vp {
                let c0 = i * 8;
                let ov_lo = start8.max(c0);
                let ov_hi = end8.min(c0 + 8);
                if ov_lo >= ov_hi {
                    continue;
                }
                let (x, y) = cell(i as u16);
                if !clip.contains(x, y) {
                    continue;
                }
                let lo = (ov_lo - c0) as usize; // gap eighths at the NEAR edge (top/left)
                let hi = (ov_hi - c0) as usize;
                // VERT fills from the FAR edge (bottom), HORIZ from the NEAR edge (left) — there's
                // no full eighth-block family the other way, so the cap that needs the opposite
                // fill is drawn in REVERSE (terminal swaps fg/bg → blends against the real bg).
                if lo == 0 && hi == 8 {
                    buf.set_grapheme(x, y, glyph, 1, style); // full thumb cell
                } else if horizontal {
                    if lo > 0 {
                        // Far (right) cap: fill the right `8-lo` → reversed left-block of `lo`.
                        buf.set_grapheme(x, y, glyphs[lo], 1, rev);
                    } else {
                        // Near (left) cap: fill the left `hi` eighths.
                        buf.set_grapheme(x, y, glyphs[hi], 1, style);
                    }
                } else if lo > 0 {
                    // Near (top) cap: thumb fills the bottom `8-lo` eighths.
                    buf.set_grapheme(x, y, glyphs[8 - lo], 1, style);
                } else {
                    // Far (bottom) cap: fill the top `hi` → reversed lower-block of `8-hi`.
                    buf.set_grapheme(x, y, glyphs[8 - hi], 1, rev);
                }
            }
        }
    }
}

/// Paint a 1-cell ring just outside `[at, at+size)` — the focus outline. Overlay, drawn last.
/// `fg` is the resolved ring color (Default rings inherit the node's cascaded fg).
fn draw_focus_ring(buf: &mut Buffer, at: Point, size: Size, ring: &FocusRing, clip: Rect, fg: Color) {
    if size.w == 0 || size.h == 0 {
        return;
    }
    let g = Border::glyphs(ring.style);
    let style = Style {
        fg: ring.fg.resolve_fg(fg, Color::Default),
        ..Default::default()
    };
    let x0 = at.x.saturating_sub(1);
    let y0 = at.y.saturating_sub(1);
    let x1 = at.x + size.w; // ring column just right of the box
    let y1 = at.y + size.h; // ring row just below the box
    // At a screen edge the ring clamps onto the node's own cells — don't overwrite content
    // there (the outline just won't show on that side).
    let inside = move |x: u16, y: u16| {
        x >= at.x && x < at.x + size.w && y >= at.y && y < at.y + size.h
    };
    let mut put = |x: u16, y: u16, ch: char| {
        if clip.contains(x, y) && !inside(x, y) {
            let mut tmp = [0u8; 4];
            buf.set_grapheme(x, y, ch.encode_utf8(&mut tmp), 1, style);
        }
    };
    put(x0, y0, g.tl);
    put(x1, y0, g.tr);
    put(x0, y1, g.bl);
    put(x1, y1, g.br);
    for x in (x0 + 1)..x1 {
        put(x, y0, g.t);
        put(x, y1, g.b);
    }
    for y in (y0 + 1)..y1 {
        put(x0, y, g.l);
        put(x1, y, g.r);
    }
}

/// Fill the rect `[at, at+size)` with blank cells of `style` (background paint), clipped.
fn fill_rect(buf: &mut Buffer, at: Point, size: Size, style: Style, clip: Rect) {
    for y in at.y..at.y + size.h {
        for x in at.x..at.x + size.w {
            if clip.contains(x, y) {
                buf.set_grapheme(x, y, " ", 1, style);
            }
        }
    }
}

/// Paint the border bands (sides + corners) around `[at, at+size)`. Each side has its own
/// thickness (cells) and colors; thickness 0 = absent. Corners occupy the adjacent sides'
/// `width × height` block.
fn draw_border(
    buf: &mut Buffer,
    at: Point,
    size: Size,
    border: &Border,
    node_fg: Color,
    node_bg: Color,
    clip: Rect,
) {
    if size.w == 0 || size.h == 0 {
        return;
    }
    // Exclusive box edges, then clamp each band to the box so thick borders can't overrun.
    let (x0, y0) = (at.x, at.y);
    let (x1, y1) = (at.x + size.w, at.y + size.h);
    let tw = border.t.width.min(size.h);
    let bw = border.b.width.min(size.h - tw);
    let lw = border.l.width.min(size.w);
    let rw = border.r.width.min(size.w - lw);

    let mut block = |bx0: u16, bx1: u16, by0: u16, by1: u16, side: BorderSide| {
        if !side.present() {
            return;
        }
        let style = Style {
            fg: side.fg.resolve_fg(node_fg, node_bg),
            bg: side.bg.resolve_bg(node_fg, node_bg),
            ..Default::default()
        };
        let mut tmp = [0u8; 4];
        let g = side.ch.encode_utf8(&mut tmp);
        for y in by0..by1 {
            for x in bx0..bx1 {
                if clip.contains(x, y) {
                    buf.set_grapheme(x, y, g, 1, style);
                }
            }
        }
    };

    // corners (width × height blocks)
    block(x0, x0 + lw, y0, y0 + tw, border.tl);
    block(x1 - rw, x1, y0, y0 + tw, border.tr);
    block(x0, x0 + lw, y1 - bw, y1, border.bl);
    block(x1 - rw, x1, y1 - bw, y1, border.br);
    // edges (between the corner blocks)
    block(x0 + lw, x1 - rw, y0, y0 + tw, border.t); // top
    block(x0 + lw, x1 - rw, y1 - bw, y1, border.b); // bottom
    block(x0, x0 + lw, y0 + tw, y1 - bw, border.l); // left
    block(x1 - rw, x1, y0 + tw, y1 - bw, border.r); // right
}

/// Resolve a percentage against a definite basis; indefinite → 0 (the %-fallback rule).
fn pct(p: f32, avail: AvailableSpace) -> u16 {
    match avail.definite() {
        Some(n) => (p.clamp(0.0, 1.0) * n as f32).round() as u16,
        None => 0,
    }
}

/// Resolve an optional length, or `default` if `None`/`Auto`/indefinite-percent.
fn resolve_opt(len: Option<Length>, avail: AvailableSpace, default: u16) -> u16 {
    match len {
        Some(Length::Cells(n)) => n,
        Some(Length::Percent(p)) => pct(p, avail),
        _ => default, // None or Auto
    }
}

/// Clamp `val` to `[min_width.., ..max_width]`; min wins if they conflict (CSS rule).
fn clamp_dim(val: u16, min: Option<Length>, max: Option<Length>, avail: AvailableSpace) -> u16 {
    let lo = resolve_opt(min, avail, 0);
    let hi = resolve_opt(max, avail, u16::MAX);
    val.min(hi).max(lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(style: LayoutStyle) -> (LayoutTree, NodeId) {
        let mut t = LayoutTree::new();
        let n = t.new_vstack(style);
        (t, n)
    }

    #[test]
    fn text_leaf_wraps_and_sizes() {
        use crate::config::RenderConfig;
        use crate::measure::measure;
        use crate::source::StaticText;

        let mut t = LayoutTree::new();
        let m = measure(&StaticText::new("hello world"), &RenderConfig::default());
        let txt = t.new_text(
            LayoutStyle {
                width: Length::Cells(7),
                height: Length::Auto,
                ..Default::default()
            },
            TextNode {
                measured: m,
                style: TextStyle::default(),
                line_height: 1,
            },
        );
        compute_layout(&mut t, txt, Size::new(20, 20));

        assert_eq!(t.layout(txt).size, Size::new(7, 2)); // wraps "hello"/"world" → 2 rows
        assert!(t.text_layout(txt).is_some()); // LineLayout stashed for render
    }

    #[test]
    fn fixed_leaf_size() {
        let (mut t, n) = block(LayoutStyle {
            width: Length::Cells(10),
            height: Length::Cells(3),
            ..Default::default()
        });
        compute_layout(&mut t, n, Size::new(100, 100));
        assert_eq!(t.layout(n).size, Size::new(10, 3));
    }

    #[test]
    fn auto_width_fills_auto_height_sums() {
        let mut t = LayoutTree::new();
        let a = t.new_node(
            LayoutStyle {
                width: Length::Cells(4),
                height: Length::Cells(2),
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        let b = t.new_node(
            LayoutStyle {
                width: Length::Cells(6),
                height: Length::Cells(3),
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        let root = t.new_vstack(LayoutStyle::default()); // auto/auto
        t.add_child(root, a);
        t.add_child(root, b);
        compute_layout(&mut t, root, Size::new(20, 20));

        assert_eq!(t.layout(root).size, Size::new(20, 5)); // width fills 20, height = 2+3
        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(0, 2)); // stacked below a
    }

    #[test]
    fn padding_offsets_children_and_grows_box() {
        let mut t = LayoutTree::new();
        let child = t.new_node(
            LayoutStyle {
                width: Length::Cells(4),
                height: Length::Cells(2),
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        let root = t.new_node(
            LayoutStyle {
                padding: Edges::all(1),
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        t.add_child(root, child);
        compute_layout(&mut t, root, Size::new(20, 20));

        assert_eq!(t.layout(child).location, Point::new(1, 1)); // inside padding
        assert_eq!(t.layout(root).size.h, 4); // content 2 + padding 1+1
    }

    #[test]
    fn stack_gap_spaces_children() {
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(2),
            ..Default::default()
        });
        let b = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(2),
            ..Default::default()
        });
        let root = t.new_node(
            LayoutStyle::default(),
            NodeKind::Stack(StackLayout::vertical().gap(1)),
        );
        t.add_child(root, a);
        t.add_child(root, b);
        compute_layout(&mut t, root, Size::new(10, 10));

        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(0, 3)); // a(2) + gap(1)
        assert_eq!(t.layout(root).size.h, 5); // 2 + 1 + 2
    }

    // text-leaf builder for flex tests
    fn text_leaf(t: &mut LayoutTree, s: &str, style: LayoutStyle) -> NodeId {
        use crate::config::RenderConfig;
        use crate::measure::measure;
        use crate::source::StaticText;
        let m = measure(&StaticText::new(s), &RenderConfig::default());
        t.new_text(
            style,
            TextNode {
                measured: m,
                style: TextStyle::default(),
                line_height: 1,
            },
        )
    }

    #[test]
    fn color_inherits_to_text() {
        let mut t = LayoutTree::new();
        let txt = text_leaf(&mut t, "hi", LayoutStyle::default());
        let root = t.new_vstack(LayoutStyle {
            fg: Color::Ansi(1),
            ..Default::default()
        });
        t.add_child(root, txt);
        compute_layout(&mut t, root, Size::new(10, 10));

        let mut buf = Buffer::new(10, 10);
        render_tree(&t, root, &mut buf);
        // Plain text (run fg = Default) inherits the container's red.
        assert_eq!(buf.get(0, 0).unwrap().style.fg, Color::Ansi(1));
    }

    #[test]
    fn current_fg_paints_bg() {
        // bg = CurrentFg → background painted with the inherited foreground.
        let mut t = LayoutTree::new();
        let n = t.new_node(
            LayoutStyle {
                width: Length::Cells(4),
                height: Length::Cells(3),
                fg: Color::Ansi(2),
                bg: Color::CurrentFg,
                ..Default::default()
            }
            .with_border(Border::new(BorderStyle::Ascii, 1)),
            NodeKind::Stack(StackLayout::vertical()),
        );
        compute_layout(&mut t, n, Size::new(10, 10));
        let mut buf = Buffer::new(10, 10);
        render_tree(&t, n, &mut buf);
        let corner = buf.get(0, 0).unwrap();
        assert_eq!(corner.style.fg, Color::Ansi(2));
        assert_eq!(corner.style.bg, Color::Ansi(2)); // bg took the fg
    }

    #[test]
    fn focus_scrolls_into_view() {
        // 3-tall scroll container over 6 focusable rows. Tab-ing to the 4th row (content y=3,
        // below the fold) scrolls the container down to reveal it.
        let mut t = LayoutTree::new();
        let cont = t.new_node(
            LayoutStyle {
                width: Length::Cells(5),
                height: Length::Cells(3),
                overflow_y: Overflow::Scroll,
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        for i in 0..6 {
            let c = text_leaf(
                &mut t,
                &i.to_string(),
                LayoutStyle { focusable: true, width: Length::Cells(1), height: Length::Cells(1), ..Default::default() },
            );
            t.add_child(cont, c);
        }
        compute_layout(&mut t, cont, Size::new(20, 20));
        assert_eq!(t.scroll_of(cont).y, 0);

        for _ in 0..4 {
            t.dispatch(
                cont,
                crate::events::Event::Key(crate::events::KeyEvent {
                    code: crate::events::KeyCode::Tab,
                    mods: crate::events::Mods::empty(),
                }),
            );
        }
        // Row 3 (bottom = 4) past the 3-tall viewport → scrolled by 1.
        assert_eq!(t.scroll_of(cont).y, 1);
    }

    #[test]
    fn horizontal_scrollbar_on_bottom() {
        // A 5-wide box with `overflow_x: Scroll` over a 10-wide child → a horizontal thumb on
        // the bottom row.
        let mut t = LayoutTree::new();
        let child = t.new_node(
            LayoutStyle { width: Length::Cells(10), height: Length::Cells(1), ..Default::default() },
            NodeKind::Noop,
        );
        let boxn = t.new_node(
            LayoutStyle {
                width: Length::Cells(5),
                height: Length::Cells(3),
                overflow_x: Overflow::Scroll,
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::horizontal()),
        );
        t.add_child(boxn, child);
        compute_layout(&mut t, boxn, Size::new(20, 20));
        t.set_scrollbars_active(true);
        let mut buf = Buffer::new(20, 20);
        render_tree(&t, boxn, &mut buf);

        // Thumb (█) on the bottom row (y = height-1 = 2), within the box width.
        let has = (0..5).any(|x| buf.get(x, 2).unwrap().symbol.as_str() == "█");
        assert!(has, "horizontal scrollbar thumb not drawn on the bottom row");
    }

    #[test]
    fn content_clips_inside_border() {
        // 4-tall bordered box → content rows 1..3 (2 rows). A 5-line text must clip to the
        // content area, NOT overdraw the bottom border row.
        let mut t = LayoutTree::new();
        let txt = text_leaf(&mut t, "a\nb\nc\nd\ne", LayoutStyle::default());
        let boxn = t.new_node(
            LayoutStyle {
                width: Length::Cells(5),
                height: Length::Cells(4),
                ..Default::default()
            }
            .with_border(Border::new(BorderStyle::Ascii, 1)),
            NodeKind::Stack(StackLayout::vertical()),
        );
        t.add_child(boxn, txt);
        compute_layout(&mut t, boxn, Size::new(10, 10));
        let mut buf = Buffer::new(10, 10);
        render_tree(&t, boxn, &mut buf);

        assert_eq!(buf.get(1, 1).unwrap().symbol.as_str(), "a"); // content
        assert_eq!(buf.get(1, 2).unwrap().symbol.as_str(), "b");
        assert_eq!(buf.get(1, 3).unwrap().symbol.as_str(), "-"); // bottom border intact (not 'c')
    }

    #[test]
    fn border_renders_box() {
        let mut t = LayoutTree::new();
        let n = t.new_node(
            LayoutStyle {
                width: Length::Cells(4),
                height: Length::Cells(3),
                ..Default::default()
            }
            .with_border(Border::new(BorderStyle::Ascii, 1)),
            NodeKind::Stack(StackLayout::vertical()),
        );
        compute_layout(&mut t, n, Size::new(10, 10));
        let mut buf = Buffer::new(10, 10);
        render_tree(&t, n, &mut buf);

        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "+"); // tl corner
        assert_eq!(buf.get(3, 0).unwrap().symbol.as_str(), "+"); // tr corner
        assert_eq!(buf.get(1, 0).unwrap().symbol.as_str(), "-"); // top edge
        assert_eq!(buf.get(0, 1).unwrap().symbol.as_str(), "|"); // left edge
        assert_eq!(buf.get(3, 2).unwrap().symbol.as_str(), "+"); // br corner
    }

    #[test]
    fn grid_places_fixed_and_fr_tracks() {
        let mut t = LayoutTree::new();
        let a = text_leaf(&mut t, "a", LayoutStyle::default());
        let b = text_leaf(&mut t, "b", LayoutStyle::default());
        let c = text_leaf(&mut t, "c", LayoutStyle::default());
        let grid = t.new_grid(
            LayoutStyle {
                width: Length::Cells(10),
                ..Default::default()
            },
            GridLayout::columns(vec![Track::Fixed(3), Track::Fr(1)]),
        );
        for ch in [a, b, c] {
            t.add_child(grid, ch);
        }
        compute_layout(&mut t, grid, Size::new(20, 20));

        // col0 = 3 (fixed), col1 = 7 (fr fills 10-3). Row-major: a(0,0) b(col1=3,0) c(0,row1=1).
        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(3, 0));
        assert_eq!(t.layout(c).location, Point::new(0, 1));
    }

    #[test]
    fn grid_col_span() {
        let mut t = LayoutTree::new();
        let a = text_leaf(
            &mut t,
            "a",
            LayoutStyle {
                col_span: 2,
                ..Default::default()
            },
        );
        let b = text_leaf(&mut t, "b", LayoutStyle::default());
        let c = text_leaf(&mut t, "c", LayoutStyle::default());
        let grid = t.new_grid(
            LayoutStyle {
                width: Length::Cells(9),
                ..Default::default()
            },
            GridLayout::columns(Track::repeat(3, Track::Fixed(3))),
        );
        for ch in [a, b, c] {
            t.add_child(grid, ch);
        }
        compute_layout(&mut t, grid, Size::new(20, 20));

        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(a).size.w, 6); // spans cols 0+1 (3+3)
        assert_eq!(t.layout(b).location, Point::new(6, 0)); // col 2
        assert_eq!(t.layout(c).location, Point::new(0, 1)); // wrapped to row 1
    }

    #[test]
    fn grid_explicit_placement() {
        let mut t = LayoutTree::new();
        let pinned = text_leaf(
            &mut t,
            "p",
            LayoutStyle {
                grid_col: Some(1),
                grid_row: Some(1),
                ..Default::default()
            },
        );
        let flow = text_leaf(&mut t, "f", LayoutStyle::default());
        let grid = t.new_grid(
            LayoutStyle {
                width: Length::Cells(4),
                ..Default::default()
            },
            GridLayout::columns(vec![Track::Fixed(2), Track::Fixed(2)]),
        );
        t.add_child(grid, pinned);
        t.add_child(grid, flow);
        compute_layout(&mut t, grid, Size::new(20, 20));

        assert_eq!(t.layout(pinned).location, Point::new(2, 1)); // pinned to cell (1,1)
        assert_eq!(t.layout(flow).location, Point::new(0, 0)); // auto-flows past it
    }

    #[test]
    fn grid_repeat_and_minmax() {
        let mut t = LayoutTree::new();
        let a = text_leaf(&mut t, "x", LayoutStyle::default());
        let grid = t.new_grid(
            LayoutStyle::default(), // Auto width → hugs the tracks
            GridLayout::columns(vec![Track::MinMax(4, 8)]),
        );
        t.add_child(grid, a);
        compute_layout(&mut t, grid, Size::new(20, 20));

        // content "x" = 1, clamped up to the minmax min → track width 4.
        assert_eq!(t.layout(a).size.w, 4);
    }

    #[test]
    fn intrinsic_cache_skips_clean_child_under_dirty_parent() {
        use std::cell::Cell;
        use std::rc::Rc;

        // Counting leaf layout (no children).
        struct Counter(Rc<Cell<u32>>);
        impl LayoutAlgorithm for Counter {
            fn measure(&mut self, _scope: &mut LayoutScope, _c: Constraints) -> Size {
                self.0.set(self.0.get() + 1);
                Size::new(2, 1)
            }
        }

        let mut t = LayoutTree::new();
        let counts = Rc::new(Cell::new(0));
        let child = t.new_node(
            LayoutStyle::default(),
            NodeKind::Custom(Box::new(Counter(counts.clone()))),
        );
        let flex = t.new_node(
            LayoutStyle {
                width: Length::Cells(10),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row()),
        );
        t.add_child(flex, child);

        compute_layout(&mut t, flex, Size::new(20, 20));
        let n = counts.get(); // flex probed the child (Min/Max + Definite) → cached

        // Dirty only the PARENT (child stays clean). It re-probes the child, but every probe
        // constraint is cached → the child is NOT re-measured.
        t.mark_dirty(flex);
        compute_layout(&mut t, flex, Size::new(20, 20));
        assert_eq!(counts.get(), n);
    }

    #[test]
    fn focus_change_is_paint_only() {
        use crate::events::{Event, KeyCode, KeyEvent, Mods};
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, a);
        assert!(t.take_layout_dirty()); // building marked it
        compute_layout(&mut t, root, Size::new(10, 10));

        // Keyboard focus → no layout change → paint-only.
        t.dispatch(
            root,
            Event::Key(KeyEvent {
                code: KeyCode::Tab,
                mods: Mods::empty(),
            }),
        );
        assert!(!t.take_layout_dirty());

        // A content change DOES need re-layout.
        t.mark_dirty(a);
        assert!(t.take_layout_dirty());
    }

    #[test]
    fn incremental_layout_caches_and_invalidates() {
        use crate::geom::Point;
        use std::cell::Cell;
        use std::rc::Rc;

        // Custom layout that counts how often it's measured.
        struct Counter(Rc<Cell<u32>>);
        impl LayoutAlgorithm for Counter {
            fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
                self.0.set(self.0.get() + 1);
                let mut h = 0;
                for i in 0..scope.child_count() {
                    let ch = scope.child_id(i);
                    let s = scope.measure_child(ch, c);
                    scope.place_child(ch, Point::new(0, h));
                    h += s.h;
                }
                Size::new(1, h)
            }
        }

        let mut t = LayoutTree::new();
        let counts = Rc::new(Cell::new(0));
        let leaf = t.new_vstack(LayoutStyle {
            width: Length::Cells(1),
            height: Length::Cells(1),
            ..Default::default()
        });
        let root = t.new_node(
            LayoutStyle {
                width: Length::Cells(1),
                ..Default::default()
            },
            NodeKind::Custom(Box::new(Counter(counts.clone()))),
        );
        t.add_child(root, leaf);

        compute_layout(&mut t, root, Size::new(5, 5));
        let n = counts.get();
        assert!(n >= 1);

        // Nothing changed → identical re-layout short-circuits (no re-measure).
        compute_layout(&mut t, root, Size::new(5, 5));
        assert_eq!(counts.get(), n);

        // Dirtying a node invalidates its path → re-measures.
        t.mark_dirty(leaf);
        compute_layout(&mut t, root, Size::new(5, 5));
        assert_eq!(counts.get(), n + 1);
    }

    #[test]
    fn zstack_overlaps_and_sizes() {
        let mut t = LayoutTree::new();
        let big = t.new_vstack(LayoutStyle {
            width: Length::Cells(6),
            height: Length::Cells(4),
            ..Default::default()
        });
        let small = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(2),
            ..Default::default()
        });
        let z = t.new_node(
            LayoutStyle {
                width: Length::FitContent,
                height: Length::FitContent,
                ..Default::default()
            },
            NodeKind::Z(ZStack::new()),
        );
        t.add_child(z, big);
        t.add_child(z, small);
        compute_layout(&mut t, z, Size::new(20, 20));

        assert_eq!(t.layout(z).size, Size::new(6, 4)); // union = per-axis max
        assert_eq!(t.layout(big).location, Point::new(0, 0));
        assert_eq!(t.layout(small).location, Point::new(0, 0)); // both at Start
    }

    #[test]
    fn flex_grow_rounds_exactly() {
        // 3 items, basis 1 each, grow 1 each, in a 10-wide row. free = 7, not divisible by
        // 3. Truncation would give 3+3+3 = 9 (a cell lost); largest-remainder fills to 10.
        let mut t = LayoutTree::new();
        let g = LayoutStyle {
            grow: 1,
            ..Default::default()
        };
        let a = text_leaf(&mut t, "x", g.clone());
        let b = text_leaf(&mut t, "x", g.clone());
        let c = text_leaf(&mut t, "x", g);
        let row = t.new_node(
            LayoutStyle {
                width: Length::Cells(10),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row()),
        );
        for ch in [a, b, c] {
            t.add_child(row, ch);
        }
        compute_layout(&mut t, row, Size::new(20, 20));

        let total = t.layout(a).size.w + t.layout(b).size.w + t.layout(c).size.w;
        assert_eq!(total, 10); // exact — no truncated cell lost
        assert_eq!(t.layout(a).size.w, 4); // first item takes the extra cell
        assert_eq!(t.layout(b).location, Point::new(4, 0));
        assert_eq!(t.layout(c).location, Point::new(7, 0));
    }

    #[test]
    fn flex_percent_basis() {
        let mut t = LayoutTree::new();
        let a = text_leaf(
            &mut t,
            "x",
            LayoutStyle {
                basis: Some(Length::Percent(0.5)),
                ..Default::default()
            },
        );
        let row = t.new_node(
            LayoutStyle {
                width: Length::Cells(10),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row()),
        );
        t.add_child(row, a);
        compute_layout(&mut t, row, Size::new(20, 20));
        assert_eq!(t.layout(a).size.w, 5); // basis = 50% of 10
    }

    #[test]
    fn flex_shrink_respects_min_width() {
        // Two basis-8 items in a 10-wide row, both shrink. `a` has min_width 6, so it freezes
        // there and `b` absorbs the rest → a=6, b=4 (clamp-redistribute).
        let mut t = LayoutTree::new();
        let a = text_leaf(
            &mut t,
            "aaaaaaaa",
            LayoutStyle {
                shrink: 1,
                min_width: Some(Length::Cells(6)),
                ..Default::default()
            },
        );
        let b = text_leaf(
            &mut t,
            "bbbbbbbb",
            LayoutStyle {
                shrink: 1,
                ..Default::default()
            },
        );
        let row = t.new_node(
            LayoutStyle {
                width: Length::Cells(10),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row()),
        );
        t.add_child(row, a);
        t.add_child(row, b);
        compute_layout(&mut t, row, Size::new(40, 40));

        assert_eq!(t.layout(a).size.w, 6); // frozen at min
        assert_eq!(t.layout(b).location, Point::new(6, 0)); // b sits right after a
        assert_eq!(t.layout(b).size.w, 4); // absorbed the remaining shrink
    }

    #[test]
    fn border_multi_cell_thickness() {
        let mut t = LayoutTree::new();
        let n = t.new_node(
            LayoutStyle {
                width: Length::Cells(8),
                height: Length::Cells(6),
                ..Default::default()
            }
            .with_border(Border::new(BorderStyle::Ascii, 2)),
            NodeKind::Stack(StackLayout::vertical()),
        );
        compute_layout(&mut t, n, Size::new(20, 20));
        let mut buf = Buffer::new(20, 20);
        render_tree(&t, n, &mut buf);

        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "+"); // tl block
        assert_eq!(buf.get(1, 1).unwrap().symbol.as_str(), "+"); // tl block interior (2×2)
        assert_eq!(buf.get(2, 0).unwrap().symbol.as_str(), "-"); // top edge after corner
        assert_eq!(buf.get(0, 2).unwrap().symbol.as_str(), "|"); // left edge below corner
    }

    #[test]
    fn focus_ring_overlays_without_layout_shift() {
        let mut t = LayoutTree::new();
        let inner = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(1),
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle {
            padding: Edges::all(2), // room around inner for the outline
            ..Default::default()
        });
        t.add_child(root, inner);
        t.focus(inner);
        t.set_focus_visible(true); // ring shows for keyboard focus
        compute_layout(&mut t, root, Size::new(12, 12));

        let before = t.layout(inner);
        let mut buf = Buffer::new(12, 12);
        render_tree(&t, root, &mut buf);

        // inner abs = (2,2), size 2×1 → ring corners at (1,1)/(4,1)/(1,3)/(4,3), edges between.
        assert_eq!(buf.get(1, 1).unwrap().symbol.as_str(), "╭");
        assert_eq!(buf.get(4, 1).unwrap().symbol.as_str(), "╮");
        assert_eq!(buf.get(2, 1).unwrap().symbol.as_str(), "─"); // top edge
        assert_eq!(buf.get(1, 2).unwrap().symbol.as_str(), "│"); // left edge
        // Layout is unchanged — the ring is pure overlay.
        assert_eq!(t.layout(inner), before);
        assert_eq!(t.layout(inner).size, Size::new(2, 1));
    }

    #[test]
    fn handler_drives_signal_and_effect() {
        // The reactive bridge: a handler captures a Signal and `set`s it; an effect tracking
        // that signal re-runs — this is the "event → state → redraw" loop the driver uses.
        use crate::events::{Event, Handled, KeyCode, KeyEvent, Mods};
        use crate::reactive::{create_effect, create_signal};
        use std::cell::Cell;
        use std::rc::Rc;

        let count = create_signal(0);
        let rendered = Rc::new(Cell::new(-1));
        let r = rendered.clone();
        create_effect(move || r.set(count.get())); // stands in for "re-render"
        assert_eq!(rendered.get(), 0);

        let mut t = LayoutTree::new();
        let btn = t.new_vstack(LayoutStyle {
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, btn);
        t.set_handler(
            btn,
            Box::new(move |ev, _ctx| match ev {
                Event::Key(k) if k.code == KeyCode::Enter => {
                    count.update(|c| *c += 1);
                    Handled::Yes
                }
                _ => Handled::No,
            }),
        );
        t.focus(btn);
        t.dispatch(
            root,
            Event::Key(KeyEvent {
                code: KeyCode::Enter,
                mods: Mods::empty(),
            }),
        );

        assert_eq!(count.get(), 1); // handler ran
        assert_eq!(rendered.get(), 1); // effect re-ran via the signal → "redraw"
    }

    #[test]
    fn focus_ring_only_for_keyboard() {
        use crate::events::{Event, KeyCode, KeyEvent, Mods, MouseButton, MouseEvent, MouseKind};
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(2),
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle {
            padding: Edges::all(1),
            ..Default::default()
        });
        t.add_child(root, a);
        compute_layout(&mut t, root, Size::new(12, 12));

        // Mouse click focuses `a` but the ring stays hidden (a abs (1,1) → ring corner (0,0)).
        t.dispatch(
            root,
            Event::Mouse(MouseEvent {
                kind: MouseKind::Down(MouseButton::Left),
                x: 1,
                y: 1,
                mods: Mods::empty(),
            }),
        );
        assert_eq!(t.focused(), Some(a));
        let mut buf = Buffer::new(12, 12);
        render_tree(&t, root, &mut buf);
        assert_ne!(buf.get(0, 0).unwrap().symbol.as_str(), "╭"); // no ring on mouse focus

        // Tab → keyboard focus → ring appears.
        t.dispatch(
            root,
            Event::Key(KeyEvent {
                code: KeyCode::Tab,
                mods: Mods::empty(),
            }),
        );
        let mut buf2 = Buffer::new(12, 12);
        render_tree(&t, root, &mut buf2);
        assert_eq!(buf2.get(0, 0).unwrap().symbol.as_str(), "╭"); // ring shows
    }

    #[test]
    fn focus_tab_cycles() {
        use crate::events::{Event, KeyCode, KeyEvent, Mods};
        let mut t = LayoutTree::new();
        let mk = |t: &mut LayoutTree| {
            t.new_vstack(LayoutStyle {
                focusable: true,
                ..Default::default()
            })
        };
        let a = mk(&mut t);
        let b = mk(&mut t);
        let c = mk(&mut t);
        let root = t.new_vstack(LayoutStyle::default());
        for x in [a, b, c] {
            t.add_child(root, x);
        }
        let tab = || {
            Event::Key(KeyEvent {
                code: KeyCode::Tab,
                mods: Mods::empty(),
            })
        };
        t.dispatch(root, tab());
        assert_eq!(t.focused(), Some(a)); // None → first
        t.dispatch(root, tab());
        assert_eq!(t.focused(), Some(b));
        t.dispatch(root, tab());
        assert_eq!(t.focused(), Some(c));
        t.dispatch(root, tab());
        assert_eq!(t.focused(), Some(a)); // wraps
    }

    #[test]
    fn key_bubbles_to_ancestor_handler() {
        use crate::events::{Event, Handled, KeyCode, KeyEvent, Mods};
        use std::cell::Cell;
        use std::rc::Rc;
        let mut t = LayoutTree::new();
        let child = t.new_vstack(LayoutStyle {
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, child);

        let hits = Rc::new(Cell::new(0));
        let h = hits.clone();
        t.set_handler(
            root,
            Box::new(move |ev, _ctx| match ev {
                Event::Key(_) => {
                    h.set(h.get() + 1);
                    Handled::Yes
                }
                _ => Handled::No,
            }),
        );
        t.focus(child); // child has no handler → key bubbles to root
        let r = t.dispatch(
            root,
            Event::Key(KeyEvent {
                code: KeyCode::Char('x'),
                mods: Mods::empty(),
            }),
        );
        assert_eq!(r, Handled::Yes);
        assert_eq!(hits.get(), 1);
    }

    #[test]
    fn click_outside_blurs() {
        use crate::events::{Event, Mods, MouseButton, MouseEvent, MouseKind};
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(2),
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle {
            width: Length::Cells(10),
            height: Length::Cells(10),
            ..Default::default()
        });
        t.add_child(root, a);
        compute_layout(&mut t, root, Size::new(10, 10));
        let down = |x, y| {
            Event::Mouse(MouseEvent {
                kind: MouseKind::Down(MouseButton::Left),
                x,
                y,
                mods: Mods::empty(),
            })
        };
        t.dispatch(root, down(0, 0)); // on `a`
        assert_eq!(t.focused(), Some(a));
        t.dispatch(root, down(5, 5)); // empty (non-focusable) → blur
        assert_eq!(t.focused(), None);
    }

    #[test]
    fn redraw_only_on_visible_change() {
        use crate::events::{Event, KeyCode, KeyEvent, Mods};
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, a);
        let key = |c| {
            Event::Key(KeyEvent {
                code: c,
                mods: Mods::empty(),
            })
        };
        t.dispatch(root, key(KeyCode::Char('x'))); // nothing focused, no handler → no-op
        assert!(!t.take_redraw());
        t.dispatch(root, key(KeyCode::Tab)); // focus changes
        assert!(t.take_redraw());
    }

    #[test]
    fn handler_can_quit() {
        use crate::events::{Event, Handled, KeyCode, KeyEvent, Mods};
        let mut t = LayoutTree::new();
        let n = t.new_vstack(LayoutStyle {
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, n);
        t.set_handler(
            n,
            Box::new(|_ev, ctx| {
                ctx.quit();
                Handled::Yes
            }),
        );
        t.focus(n);
        assert!(!t.should_quit());
        t.dispatch(
            root,
            Event::Key(KeyEvent {
                code: KeyCode::Char('q'),
                mods: Mods::empty(),
            }),
        );
        assert!(t.should_quit());
    }

    #[test]
    fn mouse_hit_test_and_focus() {
        use crate::events::{Event, Mods, MouseButton, MouseEvent, MouseKind};
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(2),
            focusable: true,
            ..Default::default()
        });
        let b = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(2),
            focusable: true,
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, a);
        t.add_child(root, b);
        compute_layout(&mut t, root, Size::new(10, 10));

        // vstack: a at rows 0..2, b at rows 2..4.
        assert_eq!(t.hit_test(root, 1, 0), Some(a));
        assert_eq!(t.hit_test(root, 1, 3), Some(b));

        t.dispatch(
            root,
            Event::Mouse(MouseEvent {
                kind: MouseKind::Down(MouseButton::Left),
                x: 1,
                y: 3,
                mods: Mods::empty(),
            }),
        );
        assert_eq!(t.focused(), Some(b)); // press focuses the hit node
    }

    #[test]
    fn lazy_vstack_builds_only_window() {
        use crate::config::RenderConfig;
        use crate::measure::measure;
        use crate::source::StaticText;
        use std::cell::Cell;
        use std::rc::Rc;

        let mut t = LayoutTree::new();
        let builds = Rc::new(Cell::new(0usize));
        let counter = builds.clone();
        let build = move |i: usize, tree: &mut LayoutTree| {
            counter.set(counter.get() + 1);
            let m = measure(&StaticText::new(&i.to_string()), &RenderConfig::default());
            tree.new_text(
                LayoutStyle::default(),
                TextNode {
                    measured: m,
                    style: TextStyle::default(),
                    line_height: 1,
                },
            )
        };
        let stack = t.new_node(
            LayoutStyle {
                height: Length::Cells(3), // 3-row viewport over 1000 lines
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical().lazy(1000, 1, build)),
        );
        t.set_scroll(stack, Point::new(0, 10)); // scrolled to line 10
        compute_layout(&mut t, stack, Size::new(20, 10));
        let mut buf = Buffer::new(20, 10);
        render_tree(&t, stack, &mut buf);

        // Window shows lines 10, 11, 12 (each "1x").
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "1");
        assert_eq!(buf.get(1, 0).unwrap().symbol.as_str(), "0"); // "10"
        assert_eq!(buf.get(1, 1).unwrap().symbol.as_str(), "1"); // "11"
        assert_eq!(buf.get(1, 2).unwrap().symbol.as_str(), "2"); // "12"
        // Virtualized: only ~window+overscan built, NOT all 1000.
        assert!(builds.get() < 20, "built {} of 1000", builds.get());
    }

    #[test]
    fn overflow_clips_content() {
        let mut t = LayoutTree::new();
        let txt = text_leaf(&mut t, "a\nb\nc\nd", LayoutStyle::default());
        let boxn = t.new_vstack(LayoutStyle {
            width: Length::Cells(1),
            height: Length::Cells(2), // box shorter than the 4-line content
            ..Default::default()      // overflow defaults to Clip
        });
        t.add_child(boxn, txt);
        compute_layout(&mut t, boxn, Size::new(10, 10));
        let mut buf = Buffer::new(10, 10);
        render_tree(&t, boxn, &mut buf);

        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "a");
        assert_eq!(buf.get(0, 1).unwrap().symbol.as_str(), "b");
        assert_ne!(buf.get(0, 2).unwrap().symbol.as_str(), "c"); // 'c' clipped away
    }

    #[test]
    fn scroll_offsets_content() {
        let mut t = LayoutTree::new();
        let txt = text_leaf(&mut t, "a\nb\nc\nd", LayoutStyle::default());
        let boxn = t.new_node(
            LayoutStyle {
                width: Length::Cells(1),
                height: Length::Cells(2),
                overflow_y: Overflow::Scroll,
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        t.add_child(boxn, txt);
        // Wrap so the scroll box sits at y=2 (saturating origin shift needs abs ≥ scroll).
        let root = t.new_vstack(LayoutStyle {
            padding: Edges::xy(0, 2),
            ..Default::default()
        });
        t.add_child(root, boxn);
        t.set_scroll(boxn, Point::new(0, 1)); // scroll down one line
        compute_layout(&mut t, root, Size::new(10, 10));
        let mut buf = Buffer::new(10, 10);
        render_tree(&t, root, &mut buf);

        // Box window = rows 2..4; scrolled by 1 → shows lines b, c (a scrolled off the top).
        assert_eq!(buf.get(0, 2).unwrap().symbol.as_str(), "b");
        assert_eq!(buf.get(0, 3).unwrap().symbol.as_str(), "c");
    }

    #[test]
    fn scroll_offsets_horizontally() {
        let mut t = LayoutTree::new();
        let txt = text_leaf(&mut t, "abcdef", LayoutStyle::default());
        let boxn = t.new_node(
            LayoutStyle {
                width: Length::Cells(2),
                overflow_x: Overflow::Scroll, // measure width unbounded → 6-wide content
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        t.add_child(boxn, txt);
        let root = t.new_vstack(LayoutStyle {
            padding: Edges::xy(2, 0), // push box to x=2 so the origin shift stays non-negative
            ..Default::default()
        });
        t.add_child(root, boxn);
        t.set_scroll(boxn, Point::new(1, 0)); // scroll right one column
        compute_layout(&mut t, root, Size::new(20, 10));
        let mut buf = Buffer::new(20, 10);
        render_tree(&t, root, &mut buf);

        // Box window = cols 2..4; scrolled by 1 → shows b, c (a scrolled off the left).
        assert_eq!(buf.get(2, 0).unwrap().symbol.as_str(), "b");
        assert_eq!(buf.get(3, 0).unwrap().symbol.as_str(), "c");
    }

    #[test]
    fn bg_fills_rect() {
        let mut t = LayoutTree::new();
        let n = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(2),
            bg: Color::Ansi(4),
            ..Default::default()
        });
        compute_layout(&mut t, n, Size::new(10, 10));
        let mut buf = Buffer::new(10, 10);
        render_tree(&t, n, &mut buf);

        assert_eq!(buf.get(0, 0).unwrap().style.bg, Color::Ansi(4));
        assert_eq!(buf.get(2, 1).unwrap().style.bg, Color::Ansi(4)); // whole rect filled
    }

    #[test]
    fn flex_shrink_shrinks_overflow() {
        let mut t = LayoutTree::new();
        let sh = LayoutStyle {
            shrink: 1,
            ..Default::default()
        };
        let a = text_leaf(&mut t, "hello", sh.clone()); // basis 5
        let b = text_leaf(&mut t, "hello", sh); // basis 5
        let row = t.new_node(
            LayoutStyle {
                width: Length::Cells(8),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row()),
        );
        t.add_child(row, a);
        t.add_child(row, b);
        compute_layout(&mut t, row, Size::new(20, 20));

        // Σ basis 10 > 8 → overflow 2, cut 1 each → each 4. b sits at x=4 (not 5).
        assert_eq!(t.layout(b).location, Point::new(4, 0));
    }

    #[test]
    fn flex_column_uses_vertical_gap() {
        // gap_y on a column = the MAIN-axis (vertical) gap. The old `gap.w`-always code
        // would read the horizontal component (0) and produce no spacing.
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(1),
            ..Default::default()
        });
        let b = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(1),
            ..Default::default()
        });
        let col = t.new_node(
            LayoutStyle::default(),
            NodeKind::Flex(FlexLayout::column().gap_y(2)),
        );
        t.add_child(col, a);
        t.add_child(col, b);
        compute_layout(&mut t, col, Size::new(20, 20));

        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(0, 3)); // a(1) + gap(2)
    }

    #[test]
    fn flex_wrap_breaks_lines() {
        let mut t = LayoutTree::new();
        let a = text_leaf(&mut t, "xyz", LayoutStyle::default()); // 3 wide
        let b = text_leaf(&mut t, "xyz", LayoutStyle::default());
        let c = text_leaf(&mut t, "xyz", LayoutStyle::default());
        let row = t.new_node(
            LayoutStyle {
                width: Length::Cells(6),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row().wrap(true)),
        );
        for ch in [a, b, c] {
            t.add_child(row, ch);
        }
        compute_layout(&mut t, row, Size::new(20, 20));

        // 6 wide fits two 3-wide items per line → c wraps to the second row.
        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(3, 0));
        assert_eq!(t.layout(c).location, Point::new(0, 1));
    }

    #[test]
    fn flex_main_align_end() {
        let mut t = LayoutTree::new();
        let a = text_leaf(&mut t, "abcd", LayoutStyle::default()); // 4 wide
        let row = t.new_node(
            LayoutStyle {
                width: Length::Cells(10),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row().main_align(Distribute::End)),
        );
        t.add_child(row, a);
        compute_layout(&mut t, row, Size::new(20, 20));

        // leftover 6 pushed before the item → x=6.
        assert_eq!(t.layout(a).location, Point::new(6, 0));
    }

    #[test]
    fn flex_cross_align_center() {
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(4),
            ..Default::default()
        });
        let b = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(2),
            ..Default::default()
        });
        let row = t.new_node(
            LayoutStyle::default(),
            NodeKind::Flex(FlexLayout::row().cross_align(Align::Center)),
        );
        t.add_child(row, a);
        t.add_child(row, b);
        compute_layout(&mut t, row, Size::new(20, 20));

        // line cross = 4 (tallest). b (h=2) centers → y = (4-2)/2 = 1.
        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(3, 1));
    }

    #[test]
    fn fit_content_hugs_not_fills() {
        let mut t = LayoutTree::new();
        let child = t.new_vstack(LayoutStyle {
            width: Length::Cells(2),
            height: Length::Cells(1),
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle {
            width: Length::FitContent,
            ..Default::default()
        });
        t.add_child(root, child);
        compute_layout(&mut t, root, Size::new(20, 20));

        // FitContent hugs the 2-wide child instead of filling the 20 available.
        assert_eq!(t.layout(root).size.w, 2);
    }

    #[test]
    fn flex_row_min_max_content_width() {
        use crate::config::RenderConfig;
        use crate::measure::measure;
        use crate::source::StaticText;

        let mut t = LayoutTree::new();
        let mk = |t: &mut LayoutTree, s: &str| {
            let m = measure(&StaticText::new(s), &RenderConfig::default());
            t.new_text(
                LayoutStyle::default(),
                TextNode {
                    measured: m,
                    style: TextStyle::default(),
                    line_height: 1,
                },
            )
        };
        let a = mk(&mut t, "hi"); // min 2, max 2
        let b = mk(&mut t, "hello world"); // min 5 (longest word), max 11
        let row = t.new_node(LayoutStyle::default(), NodeKind::Flex(FlexLayout::row()));
        t.add_child(row, a);
        t.add_child(row, b);

        let min = compute(
            &mut t,
            row,
            Constraints {
                available_w: AvailableSpace::MinContent,
                available_h: AvailableSpace::MaxContent,
            },
        );
        assert_eq!(min.size.w, 7); // Σ min = 2 + 5

        let max = compute(
            &mut t,
            row,
            Constraints {
                available_w: AvailableSpace::MaxContent,
                available_h: AvailableSpace::MaxContent,
            },
        );
        assert_eq!(max.size.w, 13); // Σ max = 2 + 11
    }

    #[test]
    fn vstack_min_max_content_width() {
        use crate::config::RenderConfig;
        use crate::measure::measure;
        use crate::source::StaticText;

        let mut t = LayoutTree::new();
        let m = measure(&StaticText::new("hello world"), &RenderConfig::default());
        let txt = t.new_text(
            LayoutStyle::default(),
            TextNode {
                measured: m,
                style: TextStyle::default(),
                line_height: 1,
            },
        );
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, txt);

        // min-content width = widest unbreakable run = "hello"/"world" = 5
        let min = compute(
            &mut t,
            root,
            Constraints {
                available_w: AvailableSpace::MinContent,
                available_h: AvailableSpace::MaxContent,
            },
        );
        assert_eq!(min.size.w, 5);

        // max-content width = no wrap = "hello world" = 11
        let max = compute(
            &mut t,
            root,
            Constraints {
                available_w: AvailableSpace::MaxContent,
                available_h: AvailableSpace::MaxContent,
            },
        );
        assert_eq!(max.size.w, 11);
    }

    #[test]
    fn vstack_sums_height_maxes_width() {
        // Asymmetric children: width != height so a main/cross swap would fail.
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(2),
            ..Default::default()
        });
        let b = t.new_vstack(LayoutStyle {
            width: Length::Cells(5),
            height: Length::Cells(4),
            ..Default::default()
        });
        let root = t.new_vstack(LayoutStyle::default());
        t.add_child(root, a);
        t.add_child(root, b);
        compute_layout(&mut t, root, Size::new(20, 20));

        // Main axis (height) = sum 2+4; a main/cross swap would give 3+5=8 instead.
        // (Width is Auto → fills the 20 available, so the cross-max isn't visible here.)
        assert_eq!(t.layout(root).size.h, 6);
        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(0, 2)); // stacked below a
    }

    #[test]
    fn hstack_lays_children_side_by_side() {
        // fixed-size leaves = empty stacks with explicit sizes
        let mut t = LayoutTree::new();
        let a = t.new_vstack(LayoutStyle {
            width: Length::Cells(3),
            height: Length::Cells(2),
            ..Default::default()
        });
        let b = t.new_vstack(LayoutStyle {
            width: Length::Cells(4),
            height: Length::Cells(2),
            ..Default::default()
        });
        let row = t.new_hstack(LayoutStyle::default());
        t.add_child(row, a);
        t.add_child(row, b);
        compute_layout(&mut t, row, Size::new(20, 20));

        assert_eq!(t.layout(a).location, Point::new(0, 0));
        assert_eq!(t.layout(b).location, Point::new(3, 0)); // beside a (a is 3 wide)
        assert_eq!(t.layout(row).size.h, 2); // cross axis = tallest child
    }

    #[test]
    fn min_max_width_clamp() {
        let (mut t, big) = block(LayoutStyle {
            width: Length::Cells(20),
            max_width: Some(Length::Cells(10)),
            height: Length::Cells(1),
            ..Default::default()
        });
        compute_layout(&mut t, big, Size::new(100, 100));
        assert_eq!(t.layout(big).size.w, 10); // 20 clamped down to max 10

        let (mut t, small) = block(LayoutStyle {
            width: Length::Cells(3),
            min_width: Some(Length::Cells(8)),
            height: Length::Cells(1),
            ..Default::default()
        });
        compute_layout(&mut t, small, Size::new(100, 100));
        assert_eq!(t.layout(small).size.w, 8); // 3 clamped up to min 8
    }

    #[test]
    fn percent_of_definite() {
        let (mut t, n) = block(LayoutStyle {
            width: Length::Percent(0.5),
            height: Length::Cells(2),
            ..Default::default()
        });
        compute_layout(&mut t, n, Size::new(40, 10));
        assert_eq!(t.layout(n).size.w, 20); // 50% of 40
    }

    #[test]
    fn render_tree_paints_text_at_padding_offset() {
        use crate::config::RenderConfig;
        use crate::measure::measure;
        use crate::source::StaticText;

        let mut t = LayoutTree::new();
        let m = measure(&StaticText::new("hi"), &RenderConfig::default());
        let txt = t.new_text(
            LayoutStyle {
                width: Length::Cells(2),
                height: Length::Cells(1),
                ..Default::default()
            },
            TextNode {
                measured: m,
                style: TextStyle::default(),
                line_height: 1,
            },
        );
        let root = t.new_node(
            LayoutStyle {
                padding: Edges::all(1),
                ..Default::default()
            },
            NodeKind::Stack(StackLayout::vertical()),
        );
        t.add_child(root, txt);
        compute_layout(&mut t, root, Size::new(6, 4));

        let mut buf = Buffer::new(6, 4);
        render_tree(&t, root, &mut buf);

        // padding pushes the text node to (1,1)
        assert_eq!(buf.get(1, 1).unwrap().symbol.as_str(), "h");
        assert_eq!(buf.get(2, 1).unwrap().symbol.as_str(), "i");
    }

    #[test]
    fn flex_grow_distributes_free_space() {
        let mut t = LayoutTree::new();
        let leaf = |t: &mut LayoutTree| {
            t.new_node(
                // Auto-width, grow 1, 1 tall
                LayoutStyle {
                    height: Length::Cells(1),
                    grow: 1,
                    ..Default::default()
                },
                NodeKind::Stack(StackLayout::vertical()),
            )
        };
        let a = leaf(&mut t);
        let b = leaf(&mut t);
        let row = t.new_node(
            LayoutStyle {
                width: Length::Cells(20),
                ..Default::default()
            },
            NodeKind::Flex(FlexLayout::row()),
        );
        t.add_child(row, a);
        t.add_child(row, b);
        compute_layout(&mut t, row, Size::new(40, 10));

        assert_eq!(t.layout(a).size.w, 10); // 20 free split 1:1
        assert_eq!(t.layout(b).size.w, 10);
        assert_eq!(t.layout(b).location.x, 10); // b after a
    }
}
