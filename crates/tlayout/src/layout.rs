//! The layout engine — a CSS-style `compute()` protocol over a flat node tree.
//!
//! L1: block (vertical-stack) layout with the box model. The text engine plugs in
//! later as a `NodeKind::Text` measure-leaf; flex/grid are further algorithms over the
//! same `compute()` contract.

use smallvec::{SmallVec, smallvec};

use crate::cell::Buffer;
use crate::geom::{Point, Rect, Size};
use crate::measure::Measured;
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
}

/// The box-model + sizing inputs for a node.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LayoutStyle {
    pub width: Length,
    pub height: Length,
    pub padding: Edges,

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
}

/// A pluggable layout algorithm — Compose `MeasurePolicy` / SwiftUI `Layout`. Built-ins
/// are concrete types (static dispatch); user layouts go through `NodeKind::Custom` (dyn).
/// Coordinates passed to the scope are CONTENT-box relative (padding is added on place).
pub trait LayoutAlgorithm {
    /// Measure + place children via `scope`; return this node's CONTENT size.
    fn measure(&self, scope: &mut LayoutScope, c: Constraints) -> Size;
}

/// Mediates child measurement + placement for a [`LayoutAlgorithm`] (Compose Measurables /
/// SwiftUI Subviews). Placement is CONTENT-box relative — the scope adds the node's padding.
pub struct LayoutScope<'a> {
    tree: &'a mut LayoutTree,
    node: NodeId,
    padding: Edges,
}

impl LayoutScope<'_> {
    /// Number of children.
    pub fn child_count(&self) -> usize {
        self.tree.nodes[self.node].children.len()
    }

    /// The id of child `i` (a `Copy`, so no borrow is held across `measure_child`).
    pub fn child_id(&self, i: usize) -> NodeId {
        self.tree.nodes[self.node].children[i]
    }

    /// A node's box-model style (for flex-grow etc).
    pub fn child_style(&self, child: NodeId) -> &LayoutStyle {
        &self.tree.nodes[child].style
    }

    /// Measure `child` under `c`; returns its border-box size.
    pub fn measure_child(&mut self, child: NodeId, c: Constraints) -> Size {
        compute(self.tree, child, c).size
    }

    /// Place `child` at content-relative `at` (the node's padding is added).
    pub fn place_child(&mut self, child: NodeId, at: Point) {
        self.tree.layouts[child].location =
            Point::new(self.padding.left + at.x, self.padding.top + at.y);
    }

    /// Stash a leaf's wrapped text for render (used by `TextNode`).
    pub fn stash_text(&mut self, ll: LineLayout) {
        self.tree.text_layouts[self.node] = Some(ll);
    }
}

/// What kind of box a node is — each variant holds a [`LayoutAlgorithm`].
pub enum NodeKind {
    Noop,
    Stack(StackLayout),
    Flex(FlexLayout),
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
#[derive(Debug, Clone, Copy)]
pub struct StackLayout {
    pub axis: Axis,
    /// Spacing between adjacent children along the main axis (not before/after).
    pub gap: u16,
}

impl StackLayout {
    pub fn vertical() -> Self {
        Self {
            axis: Axis::Vertical,
            gap: 0,
        }
    }
    pub fn horizontal() -> Self {
        Self {
            axis: Axis::Horizontal,
            gap: 0,
        }
    }
    /// Builder: set the inter-child gap.
    pub fn gap(mut self, gap: u16) -> Self {
        self.gap = gap;
        self
    }
}

impl LayoutAlgorithm for StackLayout {
    fn measure(&self, scope: &mut LayoutScope, c: Constraints) -> Size {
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
    pub fn gap(mut self, gap: u16) -> Self {
        self.gap = Size::new(gap, gap);
        self
    }
    pub fn gap_main(mut self, gap: u16) -> Self {
        self.gap = Size::new(gap, 0);
        self
    }
    pub fn gap_cross(mut self, gap: u16) -> Self {
        self.gap = Size::new(0, gap);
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
    fn measure(&self, scope: &mut LayoutScope, c: Constraints) -> Size {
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
            basis[i] = main_of(scope.measure_child(child, with_main(basis_mode)));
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
                        self.gap.w + basis[i]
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
                cross_cursor += self.gap.h; // gap between wrapped lines (cross axis)
            }
            let items: Vec<usize> = line.collect();
            let count = items.len();
            let gaps = self.gap.w * (count.saturating_sub(1) as u16);
            let line_basis: u16 = items.iter().map(|&i| basis[i]).sum();

            // Resolve each item's main size. Definite container: grow if slack, shrink if
            // overflow (single-pass, floor 0 — iterative clamp-redistribute is a TODO).
            // Probe/indefinite: keep basis.
            match main_avail {
                Some(cap) if line_basis + gaps <= cap => {
                    let free = cap - line_basis - gaps;
                    let tg: u32 = items.iter().map(|&i| grow[i]).sum();
                    for &i in &items {
                        let extra = if tg > 0 {
                            (free as u32 * grow[i] / tg) as u16
                        } else {
                            0
                        };
                        resolved[i] = basis[i] + extra;
                    }
                }
                Some(cap) => {
                    let overflow = (line_basis + gaps) - cap;
                    // CSS scaled shrink factor: weight = shrink × basis.
                    let tw: u32 = items.iter().map(|&i| shrink[i] * basis[i] as u32).sum();
                    for &i in &items {
                        let w = shrink[i] * basis[i] as u32;
                        let cut = if tw > 0 {
                            (overflow as u32 * w / tw) as u16
                        } else {
                            0
                        };
                        resolved[i] = basis[i].saturating_sub(cut);
                    }
                }
                None => {
                    for &i in &items {
                        resolved[i] = basis[i];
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
                    pos += self.gap.w + spacing;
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

/// A text measure-leaf: wraps `measured` to the content width via the text engine.
#[derive(Clone)]
pub struct TextNode {
    pub measured: Measured,
    pub style: TextStyle,
    pub line_height: u16,
}

impl LayoutAlgorithm for TextNode {
    fn measure(&self, scope: &mut LayoutScope, c: Constraints) -> Size {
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
}

/// The computed result for a node, filled by [`compute_layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Layout {
    /// Top-left, relative to the parent's content box.
    pub location: Point,
    /// Border-box size.
    pub size: Size,
}

pub type NodeId = usize;

/// A flat arena of nodes + their computed layouts (index-addressed, cache-friendly).
#[derive(Default)]
pub struct LayoutTree {
    nodes: Vec<Node>,
    layouts: Vec<Layout>,
    /// Per-node wrapped text (filled for `Text` nodes during layout; consumed by render).
    text_layouts: Vec<Option<LineLayout>>,
}

impl LayoutTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_node(&mut self, style: LayoutStyle, kind: NodeKind) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node {
            style,
            kind,
            children: Vec::new(),
        });
        self.layouts.push(Layout::default());
        self.text_layouts.push(None);
        id
    }

    /// Convenience: a vertical stack (VStack / Column).
    pub fn new_vstack(&mut self, style: LayoutStyle) -> NodeId {
        self.new_node(style, NodeKind::Stack(StackLayout::vertical()))
    }

    /// Convenience: a horizontal stack (HStack / Row).
    pub fn new_hstack(&mut self, style: LayoutStyle) -> NodeId {
        self.new_node(style, NodeKind::Stack(StackLayout::horizontal()))
    }

    /// Convenience: a text leaf node.
    pub fn new_text(&mut self, style: LayoutStyle, text: TextNode) -> NodeId {
        self.new_node(style, NodeKind::Text(text))
    }

    pub fn add_child(&mut self, parent: NodeId, child: NodeId) {
        self.nodes[parent].children.push(child);
    }

    /// The computed layout of `node` (valid after [`compute_layout`]).
    pub fn layout(&self, node: NodeId) -> Layout {
        self.layouts[node]
    }

    /// The wrapped text of a `Text` node (valid after [`compute_layout`]).
    pub fn text_layout(&self, node: NodeId) -> Option<&LineLayout> {
        self.text_layouts[node].as_ref()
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
#[derive(Debug, Clone, Copy)]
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
    let style = tree.nodes[node].style.clone();
    let pad_h = style.padding.horizontal();
    let pad_v = style.padding.vertical();

    // 1. Decide the content-box space handed to the algorithm. A determinate size →
    //    `Definite(content)`. A content-driven size (auto/%-indefinite) → pass the
    //    incoming space THROUGH so an intrinsic probe (Min/MaxContent) reaches the
    //    algorithm instead of collapsing to 0. width-auto fills; height-auto hugs.
    let inline_avail = match style.width {
        Length::Cells(n) => AvailableSpace::Definite(n.saturating_sub(pad_h)),
        Length::Percent(p) => match c.available_w.definite() {
            Some(_) => AvailableSpace::Definite(pct(p, c.available_w).saturating_sub(pad_h)),
            None => c.available_w, // %-of-indefinite → probe through
        },
        Length::Auto | Length::FitContent => match c.available_w {
            AvailableSpace::Definite(n) => AvailableSpace::Definite(n.saturating_sub(pad_h)),
            probe => probe, // size to content
        },
    };
    let block_avail = match style.height {
        Length::Cells(n) => AvailableSpace::Definite(n.saturating_sub(pad_v)),
        Length::Percent(p) => match c.available_h.definite() {
            Some(_) => AvailableSpace::Definite(pct(p, c.available_h).saturating_sub(pad_v)),
            None => c.available_h,
        },
        Length::Auto | Length::FitContent => c.available_h, // pass through; algorithm sizes to content
    };

    // 2. Run the node's algorithm over the content box → content size. Take the algorithm
    //    out of the node so the scope can borrow the tree mutably; put it back after.
    let kind = std::mem::replace(&mut tree.nodes[node].kind, NodeKind::Noop);
    let cc = Constraints {
        available_w: inline_avail,
        available_h: block_avail,
    };
    let content = {
        let mut scope = LayoutScope {
            tree,
            node,
            padding: style.padding,
        };
        match &kind {
            NodeKind::Stack(a) => a.measure(&mut scope, cc),
            NodeKind::Flex(a) => a.measure(&mut scope, cc),
            NodeKind::Text(a) => a.measure(&mut scope, cc),
            NodeKind::Custom(a) => a.measure(&mut scope, cc),
            NodeKind::Noop => Size::default(),
        }
    };
    tree.nodes[node].kind = kind;

    // 3. Finalize the border-box size. Determinate → use it; content-driven (auto /
    //    %-indefinite / probe) → the algorithm's intrinsic content + padding. The one
    //    asymmetry: width-auto FILLS a definite parent, height-auto HUGS content.
    let width = match style.width {
        Length::Cells(n) => n,
        Length::Percent(p) => match c.available_w.definite() {
            Some(_) => pct(p, c.available_w),
            None => content.w + pad_h,
        },
        Length::Auto => match c.available_w {
            AvailableSpace::Definite(n) => n, // fill
            _ => content.w + pad_h,           // probe → intrinsic
        },
        Length::FitContent => match c.available_w.definite() {
            Some(n) => (content.w + pad_h).min(n), // hug, capped at available
            None => content.w + pad_h,
        },
    };
    let width = clamp_dim(width, style.min_width, style.max_width, c.available_w);

    let height = match style.height {
        Length::Cells(n) => n,
        Length::Percent(p) => match c.available_h.definite() {
            Some(_) => pct(p, c.available_h),
            None => content.h + pad_v,
        },
        Length::Auto => content.h + pad_v, // hug (NOT fill — the CSS-correct asymmetry)
        Length::FitContent => match c.available_h.definite() {
            Some(n) => (content.h + pad_v).min(n),
            None => content.h + pad_v,
        },
    };
    let height = clamp_dim(height, style.min_height, style.max_height, c.available_h);

    let size = Size::new(width, height);
    tree.layouts[node].size = size;
    Output { size }
}

// ── tree rendering ───────────────────────────────────────────────────────────

/// Walk the laid-out tree and paint every `Text` node into `buf` at its absolute
/// position. Call after [`compute_layout`].
pub fn render_tree(tree: &LayoutTree, root: NodeId, buf: &mut Buffer) {
    render_node(tree, root, Point::new(0, 0), buf);
}

/// Paint `node` (and its subtree) at parent-origin `origin`.
fn render_node(tree: &LayoutTree, node: NodeId, origin: Point, buf: &mut Buffer) {
    let loc = tree.layout(node).location;
    let abs = Point::new(origin.x + loc.x, origin.y + loc.y);

    match &tree.nodes[node].kind {
        NodeKind::Text(tn) => {
            let ll = tree.text_layout(node).unwrap();
            let clip = Rect::new(Point::new(0, 0), buf.size());
            crate::render::render(
                ll,
                &tn.measured,
                buf,
                abs,
                clip,
                Point::new(0, 0),
                tn.line_height,
            )
        }
        // Containers (Block / Custom) just recurse into their children.
        _ => {
            for &child in &tree.nodes[node].children {
                render_node(tree, child, abs, buf)
            }
        }
    }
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
