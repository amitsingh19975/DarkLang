//! Live terminal backend (feature `live`): the ONLY place that touches `crossterm`. It
//! translates crossterm input into the core [`Event`](crate::events::Event) type and owns
//! the raw-mode / alternate-screen / mouse-capture lifecycle. The engine core never sees
//! a terminal library — keeping layers 0–6 pure.

use std::io::{self, Write};
use std::time::Duration;

use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, KeyCode as XKey, KeyEventKind,
    KeyModifiers as XMods, MouseButton as XBtn, MouseEventKind as XMouse,
};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use crossterm::{execute, terminal};

use crate::events::{Event, KeyCode, KeyEvent, Mods, MouseButton, MouseEvent, MouseKind};
use crate::geom::Size;
use crate::style::Color;

/// Query the terminal's background/foreground via `termbg`, returned as our [`Color`]s. The
/// background comes straight from the OSC color query; `termbg` only reports background, so the
/// foreground is derived from the reported light/dark theme. Either channel falls back to
/// [`Color::Default`] (the terminal's own) when the query fails — piped output, no answer, etc.
///
/// Call BEFORE entering the alternate screen / raw mode (it does its own stdin/stdout dance).
pub fn query_term_colors() -> (Color, Color) {
    let timeout = Duration::from_millis(100);
    let scale = |c: u16| (c >> 8) as u8; // termbg reports 16-bit channels
    let bg = termbg::rgb(timeout)
        .map(|c| Color::rgb(scale(c.r), scale(c.g), scale(c.b)))
        .unwrap_or(Color::Default);
    let fg = match termbg::theme(timeout) {
        Ok(termbg::Theme::Dark) => Color::rgb(0xd0, 0xd0, 0xd0),
        Ok(termbg::Theme::Light) => Color::rgb(0x20, 0x20, 0x20),
        Err(_) => Color::Default,
    };
    (fg, bg)
}

/// Translate a crossterm event into a core [`Event`]. `None` for events the engine ignores
/// (key releases, unmapped keys).
pub fn from_crossterm(ev: event::Event) -> Option<Event> {
    Some(match ev {
        event::Event::Key(k) => {
            if k.kind == KeyEventKind::Release {
                return None; // engine is press-driven
            }
            Event::Key(KeyEvent {
                code: key_code(k.code)?,
                mods: mods(k.modifiers),
            })
        }
        event::Event::Mouse(m) => Event::Mouse(MouseEvent {
            kind: mouse_kind(m.kind)?,
            x: m.column,
            y: m.row,
            mods: mods(m.modifiers),
        }),
        event::Event::Resize(w, h) => Event::Resize(Size::new(w, h)),
        event::Event::Paste(s) => Event::Paste(s),
        event::Event::FocusGained => Event::FocusGained,
        event::Event::FocusLost => Event::FocusLost,
    })
}

fn key_code(c: XKey) -> Option<KeyCode> {
    Some(match c {
        XKey::Char(c) => KeyCode::Char(c),
        XKey::Enter => KeyCode::Enter,
        XKey::Esc => KeyCode::Esc,
        XKey::Tab => KeyCode::Tab,
        XKey::BackTab => KeyCode::BackTab,
        XKey::Backspace => KeyCode::Backspace,
        XKey::Delete => KeyCode::Delete,
        XKey::Left => KeyCode::Left,
        XKey::Right => KeyCode::Right,
        XKey::Up => KeyCode::Up,
        XKey::Down => KeyCode::Down,
        XKey::Home => KeyCode::Home,
        XKey::End => KeyCode::End,
        XKey::PageUp => KeyCode::PageUp,
        XKey::PageDown => KeyCode::PageDown,
        XKey::F(n) => KeyCode::F(n),
        _ => return None,
    })
}

fn mods(m: XMods) -> Mods {
    let mut out = Mods::empty();
    out.set(Mods::CTRL, m.contains(XMods::CONTROL));
    out.set(Mods::ALT, m.contains(XMods::ALT));
    out.set(Mods::SHIFT, m.contains(XMods::SHIFT));
    out
}

fn mouse_kind(k: XMouse) -> Option<MouseKind> {
    let btn = |b: XBtn| match b {
        XBtn::Left => MouseButton::Left,
        XBtn::Right => MouseButton::Right,
        XBtn::Middle => MouseButton::Middle,
    };
    Some(match k {
        XMouse::Down(b) => MouseKind::Down(btn(b)),
        XMouse::Up(b) => MouseKind::Up(btn(b)),
        XMouse::Drag(b) => MouseKind::Drag(btn(b)),
        XMouse::Moved => MouseKind::Moved,
        XMouse::ScrollUp => MouseKind::ScrollUp,
        XMouse::ScrollDown => MouseKind::ScrollDown,
        _ => return None,
    })
}

/// RAII guard for the live terminal: enters raw mode + alternate screen + mouse capture on
/// construction, restores everything on drop (even on panic).
pub struct Terminal {
    out: io::Stdout,
    /// Whether the kitty keyboard protocol was enabled (terminal reports key Press/Repeat/Release
    /// separately) — lets the run loop drive its OWN smooth key-repeat (no OS repeat delay).
    pub enhanced: bool,
}

impl Terminal {
    pub fn enter() -> io::Result<Self> {
        use crossterm::cursor::Hide;
        use crossterm::event::{KeyboardEnhancementFlags, PushKeyboardEnhancementFlags};
        enable_raw_mode()?;
        let mut out = io::stdout();
        // Hide the cursor — it otherwise flickers as it jumps around during painting.
        execute!(out, EnterAlternateScreen, EnableMouseCapture, Hide)?;
        // Opt into key event-types (Press/Repeat/Release) when the terminal supports it, so the
        // loop can implement app-driven held-key repeat instead of the laggy OS one.
        let enhanced = crossterm::terminal::supports_keyboard_enhancement().unwrap_or(false);
        if enhanced {
            let _ = execute!(
                out,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::REPORT_EVENT_TYPES)
            );
        }
        Ok(Self { out, enhanced })
    }

    /// Current terminal size in cells.
    pub fn size() -> io::Result<Size> {
        let (w, h) = terminal::size()?;
        Ok(Size::new(w, h))
    }

    /// Block up to `timeout` for the next core event (`None` on timeout / ignored input).
    pub fn read_event(&self, timeout: Duration) -> io::Result<Option<Event>> {
        if event::poll(timeout)? {
            Ok(from_crossterm(event::read()?))
        } else {
            Ok(None)
        }
    }

    /// Block up to `timeout` for the next RAW crossterm event (so the loop can inspect key
    /// event-types for held-key tracking). `None` on timeout.
    pub fn read_raw(&self, timeout: Duration) -> io::Result<Option<event::Event>> {
        if event::poll(timeout)? {
            Ok(Some(event::read()?))
        } else {
            Ok(None)
        }
    }

    /// Clear the whole screen (used on resize, before a full repaint).
    pub fn clear(&mut self) -> io::Result<()> {
        execute!(
            self.out,
            crossterm::terminal::Clear(crossterm::terminal::ClearType::All)
        )
    }

    /// Frame seam — DIFF render: emit ANSI ONLY for cells that differ from `prev`. Each run
    /// of changed cells gets one cursor move; style changes are coalesced. Minimal writes →
    /// no flicker. Skips wide-char continuation cells (covered by their lead glyph).
    pub fn present_diff(
        &mut self,
        prev: &crate::cell::Buffer,
        cur: &crate::cell::Buffer,
    ) -> io::Result<()> {
        use crate::style::Style;
        let size = cur.size();
        let mut out = String::new();
        let mut at: Option<(u16, u16)> = None; // where the cursor sits after the last write
        let mut style: Option<Style> = None;

        for y in 0..size.h {
            for x in 0..size.w {
                let cell = match cur.get(x, y) {
                    Some(c) => c,
                    None => continue,
                };
                if cell.is_continuation() {
                    continue; // painted as part of the preceding wide glyph
                }
                if prev.get(x, y) == Some(cell) {
                    continue; // unchanged
                }
                if at != Some((x, y)) {
                    out.push_str(&format!("\x1b[{};{}H", y + 1, x + 1)); // 1-based MoveTo
                }
                if style.as_ref() != Some(&cell.style) {
                    out.push_str(&crate::backend::sgr(&cell.style));
                    style = Some(cell.style);
                }
                // A blank cell has an EMPTY symbol — emit a space so it actually overwrites
                // whatever was there (else the old glyph, e.g. a moved focus ring, persists).
                out.push_str(if cell.symbol.is_empty() {
                    " "
                } else {
                    cell.symbol.as_str()
                });
                at = Some((x + cell.width.max(1) as u16, y));
            }
        }
        if !out.is_empty() {
            out.push_str(&crate::backend::sgr_reset());
            // Synchronized output (DEC mode 2026): the terminal buffers the whole frame and
            // swaps it atomically → no tearing / partial-frame flicker mid-animation. Terminals
            // that don't support it ignore the bracket sequences.
            self.out.write_all(b"\x1b[?2026h")?; // begin synchronized update
            self.out.write_all(out.as_bytes())?;
            self.out.write_all(b"\x1b[?2026l")?; // end synchronized update
            self.out.flush()?;
        }
        Ok(())
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        use crossterm::cursor::Show;
        use crossterm::event::PopKeyboardEnhancementFlags;
        if self.enhanced {
            let _ = execute!(self.out, PopKeyboardEnhancementFlags);
        }
        let _ = execute!(self.out, Show, LeaveAlternateScreen, DisableMouseCapture);
        let _ = disable_raw_mode();
    }
}

/// The interactive run loop: enter the terminal, then `read_event → dispatch → render-if-dirty
/// → present` until `quit(&ev)` returns true. Re-renders on resize. The terminal is restored
/// on return (or panic) via [`Terminal`]'s `Drop`.
pub fn run(
    app: &crate::view::App,
    quit: impl Fn(&Event) -> bool,
) -> io::Result<()> {
    use crate::cell::Buffer;
    use crate::events::{Handled, KeyCode};
    use crossterm::event::KeyEventKind;
    use std::collections::HashMap;
    use std::time::Instant;

    // Seed the cascade with the real terminal colors (before raw mode / alt screen).
    let (fg, bg) = query_term_colors();
    app.set_root_colors(fg, bg);

    let mut term = Terminal::enter()?;
    let mut last = Size::new(0, 0);
    // Previous frame, for diffing. Starts blank → first frame paints only non-blank cells.
    let mut prev = Buffer::new(1, 1);
    let mut scrolled_at: Option<Instant> = None; // for overlay-scrollbar auto-hide
    let hide_after = Duration::from_millis(1200);
    // App-driven key-repeat (only when the kitty protocol gives us Release events): keys held
    // down (→ their modifiers) + when we last auto-fired, so a held arrow scrolls smoothly with
    // no OS repeat delay.
    let mut held: HashMap<KeyCode, Mods> = HashMap::new();
    let mut last_repeat = Instant::now();
    let mut last_frame = Instant::now(); // for animation dt
    let repeat_every = Duration::from_millis(30);
    let is_repeatable = |c: KeyCode| {
        matches!(
            c,
            KeyCode::Up | KeyCode::Down | KeyCode::Left | KeyCode::Right | KeyCode::PageUp | KeyCode::PageDown
        )
    };
    loop {
        // Advance animations by the real frame dt; signal writes mark the app dirty → repaint.
        // While animating we keep ticking every ~16ms (the poll below never blocks long).
        let now = Instant::now();
        let dt = (now - last_frame).as_secs_f32();
        last_frame = now;
        crate::anim::tick(dt);

        let size = Terminal::size()?;
        let resized = size != last;
        if resized {
            // Clear + reset the diff baseline so the next frame fully repaints.
            term.clear()?;
            prev = Buffer::new(size.w.max(1), size.h.max(1));
            last = size;
        }
        if app.is_dirty() || resized {
            let mut cur = Buffer::new(size.w.max(1), size.h.max(1));
            app.render(size, &mut cur);
            term.present_diff(&prev, &cur)?;
            prev = cur;
        }
        // Read one raw event so we can see key event-types (Press/Repeat/Release). A short poll
        // keeps the loop ticking so app-driven repeat fires while a key is held.
        if let Some(raw) = term.read_raw(Duration::from_millis(16))? {
            match raw {
                crossterm::event::Event::Key(k) => {
                    let code = key_code(k.code);
                    let release = k.kind == KeyEventKind::Release;
                    if let Some(code) = code {
                        if term.enhanced && is_repeatable(code) {
                            // App-driven repeat: scroll once now; only TRACK as held if it actually
                            // scrolled (else a key pressed while focus is non-scrollable would
                            // auto-fire no-ops forever). Repeat events ignored — we drive the rate.
                            if release {
                                held.remove(&code);
                            } else if k.kind == KeyEventKind::Press {
                                let m = mods(k.modifiers);
                                if app.dispatch(Event::Key(KeyEvent { code, mods: m })) == Handled::Yes {
                                    held.insert(code, m);
                                    last_repeat = Instant::now();
                                    if app.scrollbars_active() {
                                        scrolled_at = Some(Instant::now());
                                    }
                                }
                            }
                        } else if !release {
                            // Normal key (or no enhancement) → dispatch press/repeat as-is.
                            let ev = Event::Key(KeyEvent { code, mods: mods(k.modifiers) });
                            if quit(&ev) {
                                break;
                            }
                            app.dispatch(ev);
                            if app.should_quit() {
                                break;
                            }
                        }
                    }
                }
                other => {
                    if let Some(ev) = from_crossterm(other) {
                        let is_scroll = matches!(
                            &ev,
                            Event::Mouse(m) if matches!(m.kind, MouseKind::ScrollUp | MouseKind::ScrollDown)
                        );
                        if quit(&ev) {
                            break;
                        }
                        app.dispatch(ev);
                        if app.should_quit() {
                            break;
                        }
                        if is_scroll || app.scrollbars_active() {
                            scrolled_at = Some(Instant::now());
                        }
                    }
                }
            }
        }
        // App-driven key-repeat: while any repeatable key is held, fire it on our own cadence
        // (no OS initial delay → smooth held-key scrolling).
        if !held.is_empty() && last_repeat.elapsed() >= repeat_every {
            for (&code, &m) in &held {
                app.dispatch(Event::Key(KeyEvent { code, mods: m }));
            }
            last_repeat = Instant::now();
            if app.scrollbars_active() {
                scrolled_at = Some(Instant::now());
            }
        }
        // Auto-hide overlay scrollbars after an idle period (macOS style).
        if let Some(t) = scrolled_at {
            if t.elapsed() >= hide_after && app.scrollbars_active() {
                app.hide_scrollbars(); // marks dirty → next iteration repaints without the bar
                scrolled_at = None;
            }
        }
    }
    Ok(())
}
