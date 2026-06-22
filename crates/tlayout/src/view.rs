//! Declarative view builder — the UI-author-facing layer (SwiftUI / Floem style): compose
//! `View`s with modifier chains, bind reactive state with `dyn_text`. A view builds into the
//! layout tree ONCE; dynamic bindings install [`reactive`](crate::reactive) effects that patch
//! their own node when a signal changes (fine-grained — no whole-tree rebuild).

use std::cell::Cell;
use std::rc::Rc;

use crate::cell::Buffer;
use crate::config::RenderConfig;
use crate::events::{Event, EventCtx, EventHandler, Handled, KeyCode, MouseKind};
use crate::geom::Size;
use crate::layout::{
    Border, BorderStyle, Edges, FlexLayout, GridLayout, LayoutAlgorithm, LayoutStyle, LayoutTree,
    Length, NodeId, NodeKind, StackLayout, TextNode, ZStack, compute_layout, render_tree,
};
use crate::measure::measure;
use crate::source::StaticText;
use crate::style::Color;
use crate::text_style::TextStyle;

/// A deferred tree mutation produced by a reactive effect.
type Patch = Box<dyn FnOnce(&mut LayoutTree)>;

/// Shared context handed to reactive binders. Effects must NOT borrow the tree directly
/// (they may fire while `dispatch` already holds the borrow → reentrancy). Instead they push
/// a [`Patch`] + set dirty; `App` drains the queue while it owns the borrow.
#[derive(Clone)]
pub struct ViewCx {
    tree: Rc<std::cell::RefCell<LayoutTree>>,
    dirty: Rc<Cell<bool>>,
    pending: Rc<std::cell::RefCell<Vec<Patch>>>,
}

/// A binder installs a node's reactive effects AFTER the build borrow is released.
type Binder = Box<dyn FnOnce(NodeId, &ViewCx)>;

/// A param that's either a static value or a reactive closure (Leptos `MaybeSignal`). Modifiers
/// accept `impl Into<Reactive<T>>` so any prop can be a value OR a signal-reading closure —
/// `.width(Cells(5))` or `.width(rx(move || Cells(w.get())))`. The closure form installs an
/// effect that patches just that prop when its signals change.
pub enum Reactive<T> {
    Static(T),
    Dyn(Rc<dyn Fn() -> T>),
}

impl<T> From<T> for Reactive<T> {
    fn from(v: T) -> Self {
        Reactive::Static(v)
    }
}

/// Wrap a closure as a reactive param: `.width(rx(move || Cells(w.get())))`.
pub fn rx<T>(f: impl Fn() -> T + 'static) -> Reactive<T> {
    Reactive::Dyn(Rc::new(f))
}

impl<'a> From<&'a str> for Reactive<String> {
    fn from(s: &'a str) -> Self {
        Reactive::Static(s.to_string())
    }
}

enum ViewKind {
    Text(String),
    DynText(Rc<dyn Fn() -> String>),
    /// Any layout algorithm — built-in (Stack/Flex/Grid/Z) OR a user `Custom` layout. The
    /// view layer doesn't restrict which `LayoutAlgorithm` a container uses.
    Container(NodeKind),
}

/// A declarative UI node. Build with the free functions ([`text`], [`vstack`], …) and refine
/// with modifier methods ([`View::padding`], [`View::on_key`], …).
pub struct View {
    kind: ViewKind,
    style: LayoutStyle,
    text_align: crate::text_style::Align,
    handlers: Vec<EventHandler>,
    children: Vec<View>,
    binders: Vec<Binder>,
}

impl View {
    fn new(kind: ViewKind) -> Self {
        Self {
            kind,
            style: LayoutStyle::default(),
            text_align: crate::text_style::Align::Start,
            handlers: Vec::new(),
            children: Vec::new(),
            binders: Vec::new(),
        }
    }

    /// Text alignment within the box (Start/Center/End/Justify). No-op on non-text views.
    pub fn align(mut self, a: crate::text_style::Align) -> Self {
        self.text_align = a;
        self
    }

    /// Apply a [`Reactive`] param to a style field: static → set now; closure → install an
    /// effect that patches just that field when its signals change.
    fn reactive_style<T: 'static>(
        mut self,
        r: Reactive<T>,
        apply: impl Fn(&mut LayoutStyle, T) + 'static,
    ) -> Self {
        match r {
            Reactive::Static(v) => apply(&mut self.style, v),
            Reactive::Dyn(f) => {
                let apply = Rc::new(apply);
                self.binders.push(Box::new(move |node, cx| {
                    let pending = cx.pending.clone();
                    let dirty = cx.dirty.clone();
                    let apply = apply.clone();
                    crate::reactive::create_effect(move || {
                        let v = f(); // tracks signals
                        let apply = apply.clone();
                        pending
                            .borrow_mut()
                            .push(Box::new(move |t: &mut LayoutTree| {
                                let mut st = t.style_of(node);
                                apply(&mut st, v);
                                t.set_style(node, st);
                            }));
                        dirty.set(true);
                    });
                }));
            }
        }
        self
    }

    // ── modifiers (chainable) ── (each reactive param: value OR `rx(closure)`)
    pub fn padding(self, e: impl Into<Reactive<Edges>>) -> Self {
        self.reactive_style(e.into(), |st, v| st.padding = v)
    }
    pub fn width(self, w: impl Into<Reactive<Length>>) -> Self {
        self.reactive_style(w.into(), |st, v| st.width = v)
    }
    pub fn height(self, h: impl Into<Reactive<Length>>) -> Self {
        self.reactive_style(h.into(), |st, v| st.height = v)
    }
    /// Foreground (text/`CurrentColor`) color. Reactive: value or `rx(closure)`.
    pub fn fg(self, c: impl Into<Reactive<Color>>) -> Self {
        self.reactive_style(c.into(), |st, v| st.fg = v)
    }
    /// Background color. Reactive: value or `rx(closure)`.
    pub fn bg(self, c: impl Into<Reactive<Color>>) -> Self {
        self.reactive_style(c.into(), |st, v| st.bg = v)
    }
    /// Mark focusable (static). Reactive toggling: [`focusable_when`](Self::focusable_when).
    pub fn focusable(mut self) -> Self {
        self.style.focusable = true;
        self
    }
    /// Reactive focusability: value or `rx(closure)` (e.g. a row focusable only while enabled).
    pub fn focusable_when(self, on: impl Into<Reactive<bool>>) -> Self {
        self.reactive_style(on.into(), |st, v| st.focusable = v)
    }
    /// Border — reactive: value or `rx(closure)` (e.g. a highlight border on focus/hover).
    pub fn border(self, b: impl Into<Reactive<Border>>) -> Self {
        self.reactive_style(b.into(), |st, v| st.border = v)
    }
    pub fn style(mut self, s: LayoutStyle) -> Self {
        self.style = s;
        self
    }

    /// Main-axis scroll padding (lazy stack only): leading space before the first row and
    /// trailing space after the last, so content doesn't butt against the viewport edges.
    /// No-op on a non-lazy-stack view.
    pub fn scroll_padding(mut self, start: u16, end: u16) -> Self {
        if let ViewKind::Container(NodeKind::Stack(s)) = &mut self.kind {
            s.set_scroll_padding(start, end);
        }
        self
    }

    /// Bind a [`ScrollState`] to this (scrollable) node so it can be driven/saved.
    pub fn scroll_state(mut self, state: ScrollState) -> Self {
        self.binders.push(Box::new(move |node, cx| {
            state.bind(cx.clone(), node);
        }));
        self
    }

    /// Reactive style: re-applies `f()` to this node whenever the signals it reads change
    /// (re-lays-out). For focus/hover-driven styling, conditional borders, etc.
    pub fn dyn_style(mut self, f: impl Fn() -> LayoutStyle + 'static) -> Self {
        self.binders.push(Box::new(move |node, cx| {
            let pending = cx.pending.clone();
            let dirty = cx.dirty.clone();
            crate::reactive::create_effect(move || {
                let st = f(); // tracks signals
                pending
                    .borrow_mut()
                    .push(Box::new(move |t: &mut LayoutTree| t.set_style(node, st)));
                dirty.set(true);
            });
        }));
        self
    }
    /// Attach a raw event handler (multiple may be stacked; all run, OR-ing `Handled`).
    pub fn on_event(mut self, h: impl FnMut(&Event, &mut EventCtx) -> Handled + 'static) -> Self {
        self.handlers.push(Box::new(h));
        self
    }

    /// Hover callback: `f(true, ctx)` when the pointer enters this node, `f(false, ctx)` when
    /// it leaves (driven by the engine's synthetic Enter/Exit).
    pub fn on_hover(mut self, mut f: impl FnMut(bool, &mut EventCtx) + 'static) -> Self {
        self.handlers.push(Box::new(move |ev, ctx| {
            if let Event::Mouse(m) = ev {
                match m.kind {
                    MouseKind::Enter => {
                        f(true, ctx);
                        return Handled::Yes;
                    }
                    MouseKind::Exit => {
                        f(false, ctx);
                        return Handled::Yes;
                    }
                    _ => {}
                }
            }
            Handled::No
        }));
        self
    }

    /// Build this view (and its subtree) into `tree`. Reactive binders are pushed to `out`
    /// to run AFTER the build borrow is released (so their effects can patch the tree).
    fn build(self, tree: &mut LayoutTree, out: &mut Vec<Box<dyn FnOnce(&ViewCx)>>) -> NodeId {
        let node = match self.kind {
            ViewKind::Text(s) => tree.new_text(self.style, text_node(&s, self.text_align)),
            // Placeholder text; the binder's effect fills the real content on install (and
            // `set_text` preserves this initial alignment across updates).
            ViewKind::DynText(_) => tree.new_text(self.style, text_node("", self.text_align)),
            ViewKind::Container(kind) => {
                let n = tree.new_node(self.style, kind);
                for child in self.children {
                    let c = child.build(tree, out);
                    tree.add_child(n, c);
                }
                n
            }
        };
        if !self.handlers.is_empty() {
            let mut hs = self.handlers;
            tree.set_handler(
                node,
                Box::new(move |ev, ctx| {
                    let mut out = Handled::No;
                    for h in hs.iter_mut() {
                        if h(ev, ctx) == Handled::Yes {
                            out = Handled::Yes;
                        }
                    }
                    out
                }),
            );
        }
        for binder in self.binders {
            out.push(Box::new(move |cx: &ViewCx| binder(node, cx)));
        }
        node
    }
}

fn text_node(s: &str, align: crate::text_style::Align) -> TextNode {
    TextNode {
        measured: measure(&StaticText::new(s), &RenderConfig::default()),
        style: TextStyle { align, ..TextStyle::default() },
        line_height: 1,
    }
}

// ── builders ──

/// Text — static (`text("hi")`) or reactive (`text(rx(move || count.get().to_string()))`,
/// the unified replacement for `dyn_text`).
pub fn text(s: impl Into<Reactive<String>>) -> View {
    match s.into() {
        Reactive::Static(s) => View::new(ViewKind::Text(s)),
        Reactive::Dyn(f) => dyn_text(move || f()),
    }
}

/// Reactive text: re-measures + patches its node whenever the signals `f` reads change.
pub fn dyn_text(f: impl Fn() -> String + 'static) -> View {
    let f = Rc::new(f);
    let mut v = View::new(ViewKind::DynText(f.clone()));
    v.binders.push(Box::new(move |node, cx| {
        let pending = cx.pending.clone();
        let dirty = cx.dirty.clone();
        let f = f.clone();
        crate::reactive::create_effect(move || {
            // Align is preserved by `set_text` from the node's initial build, so default here.
            let tn = text_node(&f(), crate::text_style::Align::Start); // tracks signals
            // Enqueue — do NOT touch the tree now (dispatch may hold its borrow).
            pending
                .borrow_mut()
                .push(Box::new(move |t| t.set_text(node, tn)));
            dirty.set(true);
        });
    }));
    v
}

/// A container around ANY layout algorithm — the general escape hatch. `kind` can be a
/// built-in (`NodeKind::Stack/Flex/Grid/Z`) or a user `NodeKind::Custom(Box<dyn …>)`.
pub fn container(kind: NodeKind, children: Vec<View>) -> View {
    let mut v = View::new(ViewKind::Container(kind));
    v.children = children;
    v
}

/// A container driven by a user-defined [`LayoutAlgorithm`].
pub fn custom(algo: impl LayoutAlgorithm + 'static, children: Vec<View>) -> View {
    container(NodeKind::Custom(Box::new(algo)), children)
}

/// A reactive region: its children are rebuilt whenever a signal read by `f` changes. The
/// previous build's effects are disposed (reactive scope teardown) before the new one. The
/// region is a vstack; wrap it / set width via the returned `View`'s modifiers.
pub fn dyn_children(f: impl Fn() -> Vec<View> + 'static) -> View {
    use crate::reactive::{Scope, create_child_scope, create_effect};
    let f = Rc::new(f);
    let mut v = View::new(ViewKind::Container(NodeKind::Fragment));
    v.binders.push(Box::new(move |container, cx| {
        let cx_outer = cx.clone();
        let f = f.clone();
        let holder: Rc<std::cell::RefCell<Option<Scope>>> = Rc::new(std::cell::RefCell::new(None));
        create_effect(move || {
            let views = f(); // tracks the signals f reads
            let cx_patch = cx_outer.clone();
            let holder = holder.clone();
            // Defer the tree mutation (dispatch/effect may hold the tree borrow).
            cx_outer
                .pending
                .borrow_mut()
                .push(Box::new(move |tree: &mut LayoutTree| {
                    if let Some(old) = holder.borrow_mut().take() {
                        old.dispose(); // free the previous build's effects
                    }
                    tree.clear_children_of(container);
                    let scope = create_child_scope();
                    scope.run(|| {
                        let mut binders: Vec<Box<dyn FnOnce(&ViewCx)>> = Vec::new();
                        for view in views {
                            let node = view.build(tree, &mut binders);
                            tree.add_child(container, node);
                        }
                        for b in binders {
                            b(&cx_patch); // installs the new rows' effects in `scope`
                        }
                    });
                    *holder.borrow_mut() = Some(scope);
                }));
            cx_outer.dirty.set(true);
        });
    }));
    v
}

/// Keyed list: reconciles by `key` across updates — rows whose key persists are REUSED (their
/// nodes + effects + per-row state kept), removed keys are disposed, new keys built, and the
/// children reordered to match. Cheaper than `dyn_children` (which rebuilds all) and preserves
/// row state. `T: Clone`, key `K: Eq+Hash+Clone`.
pub fn for_each<T, K>(
    items: impl Fn() -> Vec<T> + 'static,
    key: impl Fn(&T) -> K + 'static,
    build: impl Fn(&T) -> View + 'static,
) -> View
where
    T: 'static,
    K: std::hash::Hash + Eq + Clone + 'static,
{
    use crate::reactive::{Scope, create_child_scope, create_effect};
    let items = Rc::new(items);
    let key = Rc::new(key);
    let build = Rc::new(build);
    let mut v = View::new(ViewKind::Container(NodeKind::Fragment));
    v.binders.push(Box::new(move |container, cx| {
        let cx_outer = cx.clone();
        let (items, key, build) = (items.clone(), key.clone(), build.clone());
        // Persistent reconciliation state: ordered (key, node, scope) of the live rows.
        let state: Rc<std::cell::RefCell<Vec<(K, NodeId, Scope)>>> =
            Rc::new(std::cell::RefCell::new(Vec::new()));
        create_effect(move || {
            let data = items(); // tracks signals read by the items closure
            let cx_patch = cx_outer.clone();
            let state = state.clone();
            let (key, build) = (key.clone(), build.clone());
            cx_outer
                .pending
                .borrow_mut()
                .push(Box::new(move |tree: &mut LayoutTree| {
                    // O(N) reconcile: index the old rows by key for O(1) reuse lookup.
                    let mut old: std::collections::HashMap<K, (NodeId, Scope)> = state
                        .borrow_mut()
                        .drain(..)
                        .map(|(k, n, s)| (k, (n, s)))
                        .collect();
                    let mut new_state: Vec<(K, NodeId, Scope)> = Vec::with_capacity(data.len());
                    let mut order: Vec<NodeId> = Vec::with_capacity(data.len());
                    for item in &data {
                        let k = key(item);
                        if let Some((node, scope)) = old.remove(&k) {
                            order.push(node); // reuse
                            new_state.push((k, node, scope));
                        } else {
                            let scope = create_child_scope();
                            let node = scope.run(|| {
                                let mut binders: Vec<Box<dyn FnOnce(&ViewCx)>> = Vec::new();
                                let n = build(item).build(tree, &mut binders);
                                for b in binders {
                                    b(&cx_patch);
                                }
                                n
                            });
                            order.push(node);
                            new_state.push((k, node, scope));
                        }
                    }
                    // Leftover keys were removed from the list → dispose + free.
                    for (_, (node, scope)) in old {
                        scope.dispose();
                        tree.remove_subtree(node);
                    }
                    tree.set_children(container, &order);
                    *state.borrow_mut() = new_state;
                }));
            cx_outer.dirty.set(true);
        });
    }));
    v
}

/// A handle to a scroll container's scroll position — store/restore it, or drive it
/// (`scroll_to_item`, `scroll_by`). Bind to a container via [`View::scroll_state`]. Cloneable;
/// the position lives on the node (survives view rebuilds).
#[derive(Clone, Default)]
pub struct ScrollState {
    inner: Rc<std::cell::RefCell<Option<(ViewCx, NodeId)>>>,
}

impl ScrollState {
    pub fn new() -> Self {
        Self::default()
    }
    fn bind(&self, cx: ViewCx, node: NodeId) {
        *self.inner.borrow_mut() = Some((cx, node));
    }
    /// Enqueue a scroll mutation (deferred so it's safe from event handlers, which run while
    /// the tree is borrowed; applied at the next render).
    fn enqueue(&self, f: impl FnOnce(&mut LayoutTree, NodeId) + 'static) {
        if let Some((cx, n)) = &*self.inner.borrow() {
            let n = *n;
            cx.pending
                .borrow_mut()
                .push(Box::new(move |t: &mut LayoutTree| f(t, n)));
            cx.dirty.set(true);
        }
    }
    /// Scroll so item `i` is at the top (lazy lists).
    pub fn scroll_to_item(&self, i: usize) {
        self.enqueue(move |t, n| t.scroll_to_item(n, i));
    }
    /// Scroll by `dy` rows (positive = down).
    pub fn scroll_by(&self, dy: i32) {
        self.enqueue(move |t, n| t.scroll_by(n, dy));
    }
    /// Restore a saved scroll offset.
    pub fn set_offset(&self, p: crate::geom::Point) {
        self.enqueue(move |t, n| t.set_scroll(n, p));
    }
    /// Current scroll offset (for saving). Read outside an event handler / after a render
    /// (it borrows the tree immutably).
    pub fn offset(&self) -> crate::geom::Point {
        match &*self.inner.borrow() {
            Some((cx, n)) => cx.tree.borrow().scroll_of(*n),
            None => crate::geom::Point::default(),
        }
    }
}

/// A VIRTUALIZED vertical list (SwiftUI `LazyVStack`): only the rows in the scroll viewport
/// (+ overscan) are ever built. `count` total rows, `est` estimated row height (seeds the
/// scroll range), `build(i)` builds row `i`'s `View` on demand. Each visible row gets its own
/// reactive scope, disposed when it scrolls out (recycled). Give it a definite height (it IS
/// the viewport); set scroll via `tree.set_scroll`.
pub fn lazy_vstack(
    count: impl Into<Reactive<usize>>,
    est: u16,
    build: impl Fn(usize) -> View + 'static,
) -> View {
    use crate::reactive::create_child_scope;
    let count = count.into();
    // Seed the lazy stack with the current count; a reactive count re-patches it below.
    let initial = match &count {
        Reactive::Static(c) => *c,
        Reactive::Dyn(f) => f(),
    };
    let build = Rc::new(build);
    // The lazy build closure runs during layout (no cx there) — stash cx via a binder.
    let cx_cell: Rc<std::cell::RefCell<Option<ViewCx>>> = Rc::new(std::cell::RefCell::new(None));
    let cx_for_build = cx_cell.clone();

    let raw_build = move |i: usize, tree: &mut LayoutTree| -> NodeId {
        let cx = cx_for_build.borrow().clone();
        let scope = create_child_scope();
        let node = scope.run(|| {
            let mut binders: Vec<Box<dyn FnOnce(&ViewCx)>> = Vec::new();
            let n = build(i).build(tree, &mut binders);
            if let Some(cx) = &cx {
                for b in binders {
                    b(cx); // installs the row's effects in THIS row's scope
                }
            }
            n
        });
        tree.set_row_scope(node, scope); // auto-disposed when the row is recycled
        node
    };

    let mut v = View::new(ViewKind::Container(NodeKind::Stack(
        StackLayout::vertical().lazy(initial, est, raw_build),
    )));
    v.binders.push(Box::new(move |_node, cx| {
        *cx_cell.borrow_mut() = Some(cx.clone())
    }));
    // Reactive count: patch the lazy stack's row count when its signals change.
    if let Reactive::Dyn(f) = count {
        v.binders.push(Box::new(move |node, cx| {
            let pending = cx.pending.clone();
            let dirty = cx.dirty.clone();
            let f = f.clone();
            crate::reactive::create_effect(move || {
                let c = f(); // tracks signals
                pending
                    .borrow_mut()
                    .push(Box::new(move |t: &mut LayoutTree| t.set_lazy_count(node, c)));
                dirty.set(true);
            });
        }));
    }
    v
}

/// Conditional view: shows `then()` when `cond()` is true, nothing otherwise. Reactive.
pub fn dyn_if(cond: impl Fn() -> bool + 'static, then: impl Fn() -> View + 'static) -> View {
    dyn_children(move || if cond() { vec![then()] } else { Vec::new() })
}

/// If/else view: `then()` when `cond()` is true, else `els()`. Reactive — only the active
/// branch is built; switching disposes the old branch's effects.
pub fn dyn_if_else(
    cond: impl Fn() -> bool + 'static,
    then: impl Fn() -> View + 'static,
    els: impl Fn() -> View + 'static,
) -> View {
    dyn_children(move || vec![if cond() { then() } else { els() }])
}

/// Vertical stack (configure via the generic [`stack`] for gap etc.).
pub fn vstack(children: Vec<View>) -> View {
    stack(StackLayout::vertical(), children)
}

/// Horizontal stack.
pub fn hstack(children: Vec<View>) -> View {
    stack(StackLayout::horizontal(), children)
}

/// Stack with an explicit (e.g. gapped/lazy) [`StackLayout`].
pub fn stack(layout: StackLayout, children: Vec<View>) -> View {
    container(NodeKind::Stack(layout), children)
}

/// Overlap stack (ZStack).
pub fn zstack(children: Vec<View>) -> View {
    container(NodeKind::Z(ZStack::new()), children)
}

/// Flexbox with the given [`FlexLayout`] (e.g. `FlexLayout::row().gap(2).wrap(true)`).
pub fn flex(layout: FlexLayout, children: Vec<View>) -> View {
    container(NodeKind::Flex(layout), children)
}

/// Grid with the given [`GridLayout`].
pub fn grid(layout: GridLayout, children: Vec<View>) -> View {
    container(NodeKind::Grid(layout), children)
}

/// A focusable bordered button that fires `on_click` on Enter (keyboard) or mouse Down.
pub fn button(label: impl Into<String>, mut on_click: impl FnMut(&mut EventCtx) + 'static) -> View {
    use crate::events::MouseKind;
    let label: String = label.into();
    vstack(vec![text(label).width(Length::FitContent)])
        .width(Length::FitContent)
        .padding(Edges::xy(1, 0))
        .focusable()
        .border(Border::new(BorderStyle::default(), 1))
        .on_event(move |ev, ctx| match ev {
            Event::Key(k) if k.code == KeyCode::Enter => {
                on_click(ctx);
                Handled::Yes
            }
            Event::Mouse(m) if matches!(m.kind, MouseKind::Down(_)) => {
                on_click(ctx);
                Handled::Yes
            }
            _ => Handled::No,
        })
}

/// A checkbox bound to a `Signal<bool>`: shows `[x]`/`[ ]` + `label`, toggles on Enter/click.
pub fn checkbox(checked: crate::reactive::Signal<bool>, label: impl Into<String>) -> View {
    use crate::events::MouseKind;
    let label = label.into();
    hstack(vec![
        dyn_text(move || {
            if checked.get() {
                "[x]".into()
            } else {
                "[ ]".into()
            }
        }),
        text(format!(" {label}")).width(Length::FitContent),
    ])
    .width(Length::FitContent)
    .focusable()
    .on_event(move |ev, _ctx| match ev {
        Event::Key(k) if k.code == KeyCode::Enter => {
            checked.update(|c| *c = !*c);
            Handled::Yes
        }
        Event::Mouse(m) if matches!(m.kind, MouseKind::Down(_)) => {
            checked.update(|c| *c = !*c);
            Handled::Yes
        }
        _ => Handled::No,
    })
}

/// A running application: owns the view tree (shared with reactive effects) + a dirty flag.
pub struct App {
    cx: ViewCx,
    root: NodeId,
    /// Last rendered available size — a change forces a re-layout.
    last_size: Cell<Size>,
}

impl App {
    /// Build `view` into a fresh tree and install its reactive bindings.
    pub fn new(view: View) -> Self {
        let tree = Rc::new(std::cell::RefCell::new(LayoutTree::new()));
        let dirty = Rc::new(Cell::new(true));
        let mut binders: Vec<Box<dyn FnOnce(&ViewCx)>> = Vec::new();
        let root = view.build(&mut tree.borrow_mut(), &mut binders);
        let cx = ViewCx {
            tree,
            dirty,
            pending: Rc::new(std::cell::RefCell::new(Vec::new())),
        };
        for b in binders {
            b(&cx); // installs effects (initial run ENQUEUES patches) — no tree borrow held
        }
        App {
            cx,
            root,
            last_size: Cell::new(Size::default()),
        }
    }

    /// Apply queued reactive patches (called before layout). Loops because a rebuild can
    /// install nested effects whose initial run enqueues more patches (e.g. dyn_text inside a
    /// freshly built list row). Bounded to avoid a pathological cycle.
    fn drain_patches(&self) {
        for _ in 0..64 {
            let patches = std::mem::take(&mut *self.cx.pending.borrow_mut());
            if patches.is_empty() {
                return;
            }
            let mut tree = self.cx.tree.borrow_mut();
            for p in patches {
                p(&mut tree);
            }
        }
    }

    pub fn root(&self) -> NodeId {
        self.root
    }
    pub fn is_dirty(&self) -> bool {
        self.cx.dirty.get()
    }
    pub fn clear_dirty(&self) {
        self.cx.dirty.set(false);
    }

    /// Dispatch an input event. Marks dirty only if something visible changed — either a
    /// handler's signal fired an effect (sets dirty directly), or focus/hover/ring changed
    /// (reported by `take_redraw`). No redraw on no-op input.
    pub fn dispatch(&self, ev: Event) -> Handled {
        let mut tree = self.cx.tree.borrow_mut();
        let r = tree.dispatch(self.root, ev);
        if tree.take_redraw() {
            self.cx.dirty.set(true);
        }
        r
    }

    /// Whether a handler requested quit (via `EventCtx::quit`).
    pub fn should_quit(&self) -> bool {
        self.cx.tree.borrow().should_quit()
    }

    /// Set the overlay scrollbar appearance (glyph, thumb mode, colors).
    pub fn set_scrollbar_style(&self, style: crate::layout::ScrollbarStyle) {
        self.cx.tree.borrow_mut().set_scrollbar_style(style);
    }

    /// Seed the render cascade with the terminal's actual fg/bg (e.g. queried via `termbg`), so
    /// `CurrentFg`/`CurrentBg` and alpha blending resolve against the real colors.
    pub fn set_root_colors(&self, fg: crate::style::Color, bg: crate::style::Color) {
        self.cx.tree.borrow_mut().set_root_colors(fg, bg);
        self.cx.dirty.set(true);
    }

    /// Are overlay scrollbars currently shown?
    pub fn scrollbars_active(&self) -> bool {
        self.cx.tree.borrow().scrollbars_active()
    }

    /// Hide overlay scrollbars (driver calls this after an idle timeout) + request a redraw.
    pub fn hide_scrollbars(&self) {
        self.cx.tree.borrow_mut().set_scrollbars_active(false);
        self.cx.dirty.set(true);
    }

    /// Paint into `buf`. Re-lays-out only when needed: a layout change (`mark_dirty`) or a
    /// resize. A paint-only change (focus/hover/ring) skips `compute_layout` and just repaints
    /// (the cell-diff keeps that cheap). Clears dirty.
    pub fn render(&self, available: Size, buf: &mut Buffer) {
        self.drain_patches(); // apply reactive updates (may mark layout dirty) before laying out
        let resized = self.last_size.get() != available;
        self.last_size.set(available);
        let mut tree = self.cx.tree.borrow_mut();
        if tree.take_layout_dirty() || resized {
            compute_layout(&mut tree, self.root, available);
        }
        render_tree(&tree, self.root, buf);
        drop(tree);
        self.clear_dirty();
    }

    /// The laid-out root size (after a `render`). Useful to size the buffer.
    pub fn root_size(&self) -> Size {
        self.cx.tree.borrow().layout(self.root).size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::events::{KeyCode, KeyEvent, Mods};
    use crate::reactive::create_signal;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn dyn_text_reacts_to_signal() {
        let s = create_signal(7);
        let app = App::new(dyn_text(move || format!("{s}", s = s.get())));

        let mut buf = Buffer::new(10, 3);
        app.render(Size::new(10, 3), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "7");
        assert!(!app.is_dirty()); // render cleared the flag

        s.set(9); // effect fires → patches just this node + marks dirty
        assert!(app.is_dirty());

        let mut buf2 = Buffer::new(10, 3);
        app.render(Size::new(10, 3), &mut buf2);
        assert_eq!(buf2.get(0, 0).unwrap().symbol.as_str(), "9");
    }

    #[test]
    fn dyn_if_toggles() {
        let show = create_signal(true);
        let app = App::new(vstack(vec![dyn_if(
            move || show.get(),
            || text("ON").width(Length::Cells(2)).height(Length::Cells(1)),
        )]));

        let mut buf = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "O"); // shown

        show.set(false);
        let mut buf2 = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut buf2);
        assert_ne!(buf2.get(0, 0).unwrap().symbol.as_str(), "O"); // gone
    }

    #[test]
    fn checkbox_toggles() {
        let checked = create_signal(false);
        let app = App::new(checkbox(checked, "agree"));

        let mut buf = Buffer::new(20, 2);
        app.render(Size::new(20, 2), &mut buf);
        assert_eq!(buf.get(1, 0).unwrap().symbol.as_str(), " "); // [ ]

        // Click it (mouse → no focus ring to obscure the glyph).
        use crate::events::{MouseButton, MouseEvent, MouseKind};
        app.dispatch(Event::Mouse(MouseEvent {
            kind: MouseKind::Down(MouseButton::Left),
            x: 1,
            y: 0,
            mods: Mods::empty(),
        }));
        let mut buf2 = Buffer::new(20, 2);
        app.render(Size::new(20, 2), &mut buf2);
        assert_eq!(buf2.get(1, 0).unwrap().symbol.as_str(), "x"); // [x]
        assert!(checked.get());
    }

    #[test]
    fn reactive_width_param() {
        let w = create_signal(2u16);
        let app = App::new(
            text("x")
                .width(rx(move || Length::Cells(w.get())))
                .height(Length::Cells(1)),
        );
        let mut buf = Buffer::new(10, 2);
        app.render(Size::new(10, 2), &mut buf);
        assert_eq!(app.root_size().w, 2);

        w.set(6);
        let mut buf2 = Buffer::new(10, 2);
        app.render(Size::new(10, 2), &mut buf2);
        assert_eq!(app.root_size().w, 6); // reactive width re-applied
    }

    #[test]
    fn reactive_text_param() {
        // text(rx(...)) is the unified reactive form (replaces dyn_text).
        let n = create_signal(7);
        let app = App::new(text(rx(move || n.get().to_string())));
        let mut buf = Buffer::new(5, 2);
        app.render(Size::new(5, 2), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "7");
        n.set(9);
        let mut buf2 = Buffer::new(5, 2);
        app.render(Size::new(5, 2), &mut buf2);
        assert_eq!(buf2.get(0, 0).unwrap().symbol.as_str(), "9");
    }

    #[test]
    fn dyn_style_relayouts() {
        let w = create_signal(2u16);
        let app = App::new(text("x").dyn_style(move || LayoutStyle {
            width: Length::Cells(w.get()),
            height: Length::Cells(1),
            ..Default::default()
        }));

        let mut buf = Buffer::new(10, 2);
        app.render(Size::new(10, 2), &mut buf);
        assert_eq!(app.root_size().w, 2);

        w.set(5);
        let mut buf2 = Buffer::new(10, 2);
        app.render(Size::new(10, 2), &mut buf2);
        assert_eq!(app.root_size().w, 5); // dyn_style re-applied → re-laid-out
    }

    #[test]
    fn for_each_reuses_by_key() {
        let items = create_signal(vec![1, 2, 3]);
        let builds = Rc::new(Cell::new(0));
        let b = builds.clone();
        let app = App::new(vstack(vec![for_each(
            move || items.get(),
            |n: &i32| *n, // key = value
            move |n: &i32| {
                b.set(b.get() + 1);
                text(format!("{n}"))
                    .width(Length::Cells(1))
                    .height(Length::Cells(1))
            },
        )]));

        let mut buf = Buffer::new(3, 5);
        app.render(Size::new(3, 5), &mut buf);
        assert_eq!(builds.get(), 3); // 3 rows built

        items.set(vec![1, 3, 4]); // drop 2, keep 1&3, add 4
        let mut buf2 = Buffer::new(3, 5);
        app.render(Size::new(3, 5), &mut buf2);
        assert_eq!(builds.get(), 4); // only key 4 newly built (1,3 reused)
        assert_eq!(buf2.get(0, 0).unwrap().symbol.as_str(), "1");
        assert_eq!(buf2.get(0, 1).unwrap().symbol.as_str(), "3");
        assert_eq!(buf2.get(0, 2).unwrap().symbol.as_str(), "4");
    }

    #[test]
    fn lazy_vstack_virtualizes() {
        let builds = Rc::new(Cell::new(0));
        let b = builds.clone();
        let app = App::new(lazy_vstack(1000, 1, move |i| {
            b.set(b.get() + 1);
            text(format!("{i}"))
                .width(Length::Cells(2))
                .height(Length::Cells(1))
        }));
        let mut buf = Buffer::new(5, 3); // 3-row viewport over 1000 rows
        app.render(Size::new(5, 3), &mut buf);

        assert!(builds.get() < 20, "built {} of 1000", builds.get()); // virtualized
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "0");
        assert_eq!(buf.get(0, 1).unwrap().symbol.as_str(), "1");
        assert_eq!(buf.get(0, 2).unwrap().symbol.as_str(), "2");
    }

    #[test]
    fn lazy_scroll_padding_insets_first_row() {
        // Leading pad of 2 → at scroll 0, row "0" sits at y=2, rows 0/1 below it.
        let app = App::new(
            lazy_vstack(1000, 1, |i| {
                text(format!("{i}"))
                    .width(Length::Cells(2))
                    .height(Length::Cells(1))
            })
            .scroll_padding(2, 0),
        );
        let mut buf = Buffer::new(5, 5);
        app.render(Size::new(5, 5), &mut buf);
        assert_ne!(buf.get(0, 0).unwrap().symbol.as_str(), "0"); // pad, no row here
        assert_ne!(buf.get(0, 1).unwrap().symbol.as_str(), "0"); // pad
        assert_eq!(buf.get(0, 2).unwrap().symbol.as_str(), "0"); // first row inset by pad
        assert_eq!(buf.get(0, 3).unwrap().symbol.as_str(), "1");
    }

    #[test]
    fn lazy_reactive_count() {
        // A reactive `count` re-virtualizes when its signal changes: row 4 only appears once
        // the count grows past it.
        let n = create_signal(3usize);
        let app = App::new(lazy_vstack(rx(move || n.get()), 1, |i| {
            text(format!("{i}"))
                .width(Length::Cells(1))
                .height(Length::Cells(1))
        }));
        let mut buf = Buffer::new(3, 10);
        app.render(Size::new(3, 10), &mut buf);
        assert_eq!(buf.get(0, 2).unwrap().symbol.as_str(), "2");
        assert_ne!(buf.get(0, 4).unwrap().symbol.as_str(), "4"); // only 3 rows yet

        n.set(8);
        let mut buf2 = Buffer::new(3, 10);
        app.render(Size::new(3, 10), &mut buf2);
        assert_eq!(buf2.get(0, 4).unwrap().symbol.as_str(), "4"); // count grew → row 4 exists
    }

    #[test]
    fn keyboard_scrolls_focused_list() {
        use crate::events::{KeyCode, KeyEvent};
        let app = App::new(
            lazy_vstack(1000, 1, |i| {
                text(format!("{i}"))
                    .width(Length::Cells(2))
                    .height(Length::Cells(1))
            })
            .focusable(), // the list container itself takes focus (persists across recycling)
        );
        let mut b = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut b); // lay out first
        assert_eq!(b.get(0, 0).unwrap().symbol.as_str(), "0");

        // Unfocused → keys are NOT consumed (no hijack), so the list stays put.
        app.dispatch(Event::Key(KeyEvent { code: KeyCode::Down, mods: Mods::empty() }));
        let mut b0 = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut b0);
        assert_eq!(b0.get(0, 0).unwrap().symbol.as_str(), "0"); // unchanged

        // Tab focuses the list; now arrows scroll it.
        app.dispatch(Event::Key(KeyEvent { code: KeyCode::Tab, mods: Mods::empty() }));
        app.dispatch(Event::Key(KeyEvent { code: KeyCode::Down, mods: Mods::empty() }));
        app.dispatch(Event::Key(KeyEvent { code: KeyCode::Down, mods: Mods::empty() }));
        let mut b2 = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut b2);
        assert_eq!(b2.get(0, 0).unwrap().symbol.as_str(), "2"); // scrolled down 2 rows

        // PageDown = one viewport (3) further → row 5 at top.
        app.dispatch(Event::Key(KeyEvent { code: KeyCode::PageDown, mods: Mods::empty() }));
        let mut b3 = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut b3);
        assert_eq!(b3.get(0, 0).unwrap().symbol.as_str(), "5");
    }

    #[test]
    fn keyboard_scroll_survives_focused_row_recycle() {
        use crate::events::{KeyCode, KeyEvent};
        // Rows themselves are focusable. Focus row 0, then keyboard-scroll: row 0 recycles out,
        // and focus must redirect to the list so scrolling keeps working.
        let app = App::new(lazy_vstack(1000, 1, |i| {
            text(format!("{i}"))
                .width(Length::Cells(2))
                .height(Length::Cells(1))
                .focusable()
        }));
        let mut b = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut b);
        app.dispatch(Event::Key(KeyEvent { code: KeyCode::Tab, mods: Mods::empty() })); // focus row 0
        for _ in 0..5 {
            app.dispatch(Event::Key(KeyEvent { code: KeyCode::Down, mods: Mods::empty() }));
            let mut bx = Buffer::new(5, 3);
            app.render(Size::new(5, 3), &mut bx); // recycle between presses (row 0 frees)
        }
        let mut b2 = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut b2);
        assert_eq!(b2.get(0, 0).unwrap().symbol.as_str(), "5"); // kept scrolling past the recycle
    }

    #[test]
    fn scroll_reuses_rows_no_rebuild_storm() {
        use crate::events::{KeyCode, KeyEvent};
        let builds = Rc::new(Cell::new(0));
        let b = builds.clone();
        let app = App::new(
            lazy_vstack(1000, 1, move |i| {
                b.set(b.get() + 1);
                text(format!("{i}"))
                    .width(Length::Cells(2))
                    .height(Length::Cells(1))
            })
            .focusable(),
        );
        let mut buf = Buffer::new(5, 4);
        app.render(Size::new(5, 4), &mut buf);
        let after_first = builds.get(); // ~viewport+overscan
        app.dispatch(Event::Key(KeyEvent { code: KeyCode::Tab, mods: Mods::empty() }));
        for _ in 0..10 {
            app.dispatch(Event::Key(KeyEvent { code: KeyCode::Down, mods: Mods::empty() }));
            app.render(Size::new(5, 4), &mut buf);
        }
        // 10 single-row scrolls → ≈10 NEW rows built (reuse holds), NOT 10×window rebuilds.
        let new_builds = builds.get() - after_first;
        assert!(new_builds <= 14, "rebuild storm: {new_builds} new builds over 10 scrolls");
    }

    #[test]
    fn scrollbar_renders_when_active() {
        use crate::events::{MouseEvent, MouseKind};
        let app = App::new(lazy_vstack(100, 1, |i| {
            text(format!("{i}"))
                .width(Length::Cells(1))
                .height(Length::Cells(1))
        }));
        let mut buf0 = Buffer::new(5, 4);
        app.render(Size::new(5, 4), &mut buf0); // lay out first so hit-test works
        app.dispatch(Event::Mouse(MouseEvent {
            kind: MouseKind::ScrollDown,
            x: 0,
            y: 0,
            mods: Mods::empty(),
        }));
        let mut buf = Buffer::new(5, 4);
        app.render(Size::new(5, 4), &mut buf);
        // Overlay thumb on the right column (x=4).
        let has_thumb = (0..4).any(|y| buf.get(4, y).unwrap().symbol.as_str() == "█");
        assert!(has_thumb, "scrollbar thumb not drawn");
    }

    #[test]
    fn scrollbar_custom_glyph_and_smooth() {
        use crate::events::{MouseEvent, MouseKind};
        use crate::layout::{ScrollbarStyle, ThumbStyle};
        let scroll = ScrollState::new();
        let app = App::new(
            lazy_vstack(1000, 1, |i| {
                text(format!("{i}"))
                    .width(Length::Cells(1))
                    .height(Length::Cells(1))
            })
            .scroll_state(scroll.clone()),
        );
        let mut b0 = Buffer::new(5, 4);
        app.render(Size::new(5, 4), &mut b0); // lay out first
        // Custom thumb glyph (Block mode).
        app.set_scrollbar_style(ScrollbarStyle {
            glyph: '┃',
            ..Default::default()
        });
        app.dispatch(Event::Mouse(MouseEvent {
            kind: MouseKind::ScrollDown,
            x: 0,
            y: 0,
            mods: Mods::empty(),
        }));
        let mut b = Buffer::new(5, 4);
        app.render(Size::new(5, 4), &mut b);
        let col_has = |buf: &Buffer, g: &str| (0..4).any(|y| buf.get(4, y).unwrap().symbol.as_str() == g);
        assert!(col_has(&b, "┃"), "custom glyph thumb not drawn");

        // Smooth mode: thumb drawn with block-element glyphs (full or partial eighths).
        app.set_scrollbar_style(ScrollbarStyle {
            thumb: ThumbStyle::Smooth,
            ..Default::default()
        });
        scroll.scroll_to_item(300); // move well into the list so a cap is off-boundary
        let mut bs = Buffer::new(5, 4);
        app.render(Size::new(5, 4), &mut bs);
        let blocks = ["█", "▁", "▂", "▃", "▄", "▅", "▆", "▇"];
        assert!(
            (0..4).any(|y| blocks.contains(&bs.get(4, y).unwrap().symbol.as_str())),
            "smooth thumb drew no block glyph"
        );
    }

    #[test]
    fn scroll_state_scroll_to_item() {
        let scroll = ScrollState::new();
        let app = App::new(
            lazy_vstack(1000, 1, |i| {
                text(format!("{i}"))
                    .width(Length::Cells(3))
                    .height(Length::Cells(1))
            })
            .scroll_state(scroll.clone()),
        );
        let mut buf = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "0");

        scroll.scroll_to_item(50);
        let mut buf2 = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut buf2);
        assert_eq!(buf2.get(0, 0).unwrap().symbol.as_str(), "5"); // "50" at top
        assert_eq!(buf2.get(1, 0).unwrap().symbol.as_str(), "0");
    }

    #[test]
    fn wheel_scrolls_lazy_list() {
        use crate::events::{MouseEvent, MouseKind};
        let app = App::new(lazy_vstack(1000, 1, |i| {
            text(format!("{i}"))
                .width(Length::Cells(3))
                .height(Length::Cells(1))
        }));
        let mut buf = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "0"); // top row = 0

        // One wheel notch down = 3 rows.
        app.dispatch(Event::Mouse(MouseEvent {
            kind: MouseKind::ScrollDown,
            x: 0,
            y: 0,
            mods: Mods::empty(),
        }));
        let mut buf2 = Buffer::new(5, 3);
        app.render(Size::new(5, 3), &mut buf2);
        assert_eq!(buf2.get(0, 0).unwrap().symbol.as_str(), "3"); // scrolled to row 3
    }

    #[test]
    fn for_each_splices_into_flex_row() {
        // The for_each fragment is transparent: its rows become direct flex items, laid out
        // HORIZONTALLY (not stacked inside a wrapper).
        let n = create_signal(3i32);
        let app = App::new(flex(
            FlexLayout::row(),
            vec![for_each(
                move || (0..n.get()).collect::<Vec<i32>>(),
                |k: &i32| *k,
                |k: &i32| {
                    text(format!("{k}"))
                        .width(Length::Cells(1))
                        .height(Length::Cells(1))
                },
            )],
        ));
        let mut buf = Buffer::new(6, 2);
        app.render(Size::new(6, 2), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "0");
        assert_eq!(buf.get(1, 0).unwrap().symbol.as_str(), "1"); // side by side, not stacked
        assert_eq!(buf.get(2, 0).unwrap().symbol.as_str(), "2");
    }

    #[test]
    fn dyn_if_else_switches() {
        let on = create_signal(true);
        let app = App::new(vstack(vec![dyn_if_else(
            move || on.get(),
            || text("Y").width(Length::Cells(1)).height(Length::Cells(1)),
            || text("N").width(Length::Cells(1)).height(Length::Cells(1)),
        )]));
        let mut buf = Buffer::new(3, 2);
        app.render(Size::new(3, 2), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "Y");

        on.set(false);
        let mut buf2 = Buffer::new(3, 2);
        app.render(Size::new(3, 2), &mut buf2);
        assert_eq!(buf2.get(0, 0).unwrap().symbol.as_str(), "N"); // else branch
    }

    #[test]
    fn dyn_children_list_grows() {
        let count = create_signal(2i32);
        let app = App::new(vstack(vec![dyn_children(move || {
            (0..count.get())
                .map(|i| {
                    text(format!("{i}"))
                        .width(Length::Cells(1))
                        .height(Length::Cells(1))
                })
                .collect()
        })]));

        let mut buf = Buffer::new(5, 5);
        app.render(Size::new(5, 5), &mut buf);
        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "0");
        assert_eq!(buf.get(0, 1).unwrap().symbol.as_str(), "1");
        assert_ne!(buf.get(0, 2).unwrap().symbol.as_str(), "2"); // only 2 rows

        count.set(3);
        let mut buf2 = Buffer::new(5, 5);
        app.render(Size::new(5, 5), &mut buf2);
        assert_eq!(buf2.get(0, 2).unwrap().symbol.as_str(), "2"); // third row appeared
    }

    #[test]
    fn hover_enter_exit() {
        use crate::events::{MouseEvent, MouseKind};

        let inside = Rc::new(Cell::new(false));
        let s = inside.clone();
        let app = App::new(
            text("x")
                .width(Length::Cells(1))
                .height(Length::Cells(1))
                .on_hover(move |entered, _| s.set(entered)),
        );
        let mut buf = Buffer::new(5, 5);
        app.render(Size::new(5, 5), &mut buf);

        let moved = |x, y| {
            Event::Mouse(MouseEvent {
                kind: MouseKind::Moved,
                x,
                y,
                mods: Mods::empty(),
            })
        };
        app.dispatch(moved(0, 0)); // onto the node → Enter
        assert!(inside.get());
        app.dispatch(moved(4, 4)); // off the node → Exit
        assert!(!inside.get());
    }

    #[test]
    fn custom_layout_via_view() {
        use crate::geom::Point;
        use crate::layout::{Constraints, LayoutAlgorithm, LayoutScope};

        // A user layout: place child i at (i, i).
        struct Diagonal;
        impl LayoutAlgorithm for Diagonal {
            fn measure(&mut self, scope: &mut LayoutScope, c: Constraints) -> Size {
                let mut bound = Size::default();
                for i in 0..scope.child_count() {
                    let child = scope.child_id(i);
                    let s = scope.measure_child(child, c);
                    scope.place_child(child, Point::new(i as u16, i as u16));
                    bound.w = bound.w.max(i as u16 + s.w);
                    bound.h = bound.h.max(i as u16 + s.h);
                }
                bound
            }
        }

        let app = App::new(custom(
            Diagonal,
            vec![
                text("a").width(Length::Cells(1)),
                text("b").width(Length::Cells(1)),
            ],
        ));
        let mut buf = Buffer::new(10, 10);
        app.render(Size::new(10, 10), &mut buf);

        assert_eq!(buf.get(0, 0).unwrap().symbol.as_str(), "a"); // child 0 at (0,0)
        assert_eq!(buf.get(1, 1).unwrap().symbol.as_str(), "b"); // child 1 at (1,1)
    }

    #[test]
    fn button_click_runs_handler() {
        let clicks = Rc::new(Cell::new(0));
        let c = clicks.clone();
        let app = App::new(button("OK", move |_ctx| c.set(c.get() + 1)));

        // Tab focuses the (only) focusable node — the button — then Enter fires it.
        app.dispatch(Event::Key(KeyEvent {
            code: KeyCode::Tab,
            mods: Mods::empty(),
        }));
        app.dispatch(Event::Key(KeyEvent {
            code: KeyCode::Enter,
            mods: Mods::empty(),
        }));
        assert_eq!(clicks.get(), 1);
    }
}
