//! Input events — crossterm-agnostic. The live backend translates `crossterm` events
//! into these (see `live`); the core engine never sees a terminal library.

use crate::geom::Size;
use crate::layout::NodeId;

use bitflags::bitflags;

bitflags! {
    /// Modifier keys held during an event.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Mods: u8 {
        const CTRL  = 1 << 0;
        const ALT   = 1 << 1;
        const SHIFT = 1 << 2;
    }
}

/// A logical key press (terminal-decoded; no scancodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyCode {
    Char(char),
    Enter,
    Esc,
    Tab,
    BackTab,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    F(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyEvent {
    pub code: KeyCode,
    pub mods: Mods,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseKind {
    Down(MouseButton),
    Up(MouseButton),
    Drag(MouseButton),
    Moved,
    ScrollUp,
    ScrollDown,
    /// Synthetic (engine-generated): pointer entered this node's region. Does NOT bubble.
    Enter,
    /// Synthetic: pointer left this node's region. Does NOT bubble.
    Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MouseEvent {
    pub kind: MouseKind,
    pub x: u16,
    pub y: u16,
    pub mods: Mods,
}

/// A decoded input event delivered to the engine via `LayoutTree::dispatch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Key(KeyEvent),
    Mouse(MouseEvent),
    Resize(Size),
    Paste(String),
    FocusGained,
    FocusLost,
}

/// Whether a handler consumed the event (stops bubbling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handled {
    Yes,
    No,
}

/// Side-channel a handler uses to ask the engine to do something after dispatch
/// (move focus, mark the tree dirty). Keeps handlers from needing `&mut LayoutTree`.
#[derive(Default)]
pub struct EventCtx {
    pub(crate) focus: Option<FocusReq>,
    pub(crate) dirty: bool,
    pub(crate) quit: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum FocusReq {
    Node(NodeId),
    Next,
    Prev,
    Clear,
}

impl EventCtx {
    /// Request focus move to a specific node.
    pub fn focus(&mut self, node: NodeId) {
        self.focus = Some(FocusReq::Node(node));
    }
    /// Request focus to the next / previous focusable node (tree order).
    pub fn focus_next(&mut self) {
        self.focus = Some(FocusReq::Next);
    }
    pub fn focus_prev(&mut self) {
        self.focus = Some(FocusReq::Prev);
    }
    /// Drop focus entirely.
    pub fn blur(&mut self) {
        self.focus = Some(FocusReq::Clear);
    }
    /// Mark that state changed and a re-layout/redraw is needed.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }
    /// Request the application to quit (the live run loop exits).
    pub fn quit(&mut self) {
        self.quit = true;
    }
}

/// A per-node event handler (closure that may poke external state / signals).
pub type EventHandler = Box<dyn FnMut(&Event, &mut EventCtx) -> Handled>;
