//! The debugger itself: the stepping logic the VM asks (`check`) and the terminal interface a stop shows (`stop`).

use std::{
    collections::HashSet,
    io::{self, Write},
    sync::{Arc, Mutex},
};

use crossterm::{
    cursor::{Hide, Show},
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use dark_lang_dil::{
    parser::ir::ids::OpId,
    vm::{
        Value, Vm,
        debug::{Control, Debugger as VmDebugger, FrameView, Line, Stop, StepEvent},
    },
};

use crate::{
    screen::{Screen, Style},
    view::View,
};

/// When the VM stops next.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Before every op.
    Step,
    /// Before the next op at this call depth or less (steps over calls).
    Next(usize),
    /// Before the next op in a caller of this depth.
    Finish(usize),
    /// At breakpoints only.
    Run,
}

struct State {
    mode: Mode,
    breaks: HashSet<OpId>,
    function_breaks: HashSet<String>,
    view: View,
    /// The frame whose code is shown (0 is the innermost).
    frame: usize,
    /// The line of the code pane the cursor is on, and the first line shown.
    cursor: usize,
    scroll: usize,
    message: String,
}

struct Shared {
    state: Mutex<State>,
}

/// The debugger: attach it to a [`Vm`] and the VM stops before its first op. Dropping it gives the terminal back and detaches.
pub struct Debugger {
    vm: Vm,
    _shared: Arc<Shared>,
}

impl Debugger {
    /// Takes the terminal (raw mode, alternate screen) and installs the debugger in `vm`. A debugged VM never enters native code (a JIT's entries
    /// are ignored), so everything steps.
    pub fn attach(vm: &Vm) -> Result<Debugger, String> {
        terminal::enable_raw_mode().map_err(|e| format!("the terminal: {e}"))?;
        execute!(io::stdout(), EnterAlternateScreen, Hide).map_err(|e| format!("the terminal: {e}"))?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                mode: Mode::Step,
                breaks: HashSet::new(),
                function_breaks: HashSet::new(),
                view: View::Ir,
                frame: 0,
                cursor: 0,
                scroll: 0,
                message: "s step  n next  f finish  c continue  b breakpoint  u/d frame  v view  q quit".into(),
            }),
        });
        vm.set_debugger(Some(Arc::new(Hook(shared.clone()))));
        Ok(Debugger { vm: vm.clone(), _shared: shared })
    }

    /// Stops at the first op of the function `name` whenever it is called (even while continuing).
    pub fn break_at_function(&self, name: &str) {
        self._shared.state.lock().expect("not poisoned").function_breaks.insert(name.to_owned());
    }
}

impl Drop for Debugger {
    fn drop(&mut self) {
        self.vm.set_debugger(None);
        let _ = execute!(io::stdout(), Show, LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
    }
}

struct Hook(Arc<Shared>);

impl VmDebugger for Hook {
    fn check(&self, event: &StepEvent<'_>) -> bool {
        let state = self.0.state.lock().expect("not poisoned");
        match state.mode {
            Mode::Step => true,
            Mode::Next(depth) => event.depth <= depth,
            Mode::Finish(depth) => event.depth < depth,
            Mode::Run => state.breaks.contains(&event.op) || (event.block == 0 && event.pc == 0 && state.function_breaks.contains(event.function)),
        }
    }

    fn stop(&self, stop: &Stop) -> Control {
        let mut state = self.0.state.lock().expect("not poisoned");
        state.frame = 0;
        let lines = stop.frames[0].unit.listing(stop.frames[0].func);
        state.cursor = current_line(&lines, stop.frames[0].op);
        state.scroll = 0;
        loop {
            if let Err(e) = draw(&mut state, stop) {
                return Control::Abort(format!("the terminal: {e}"));
            }
            let event = match event::read() {
                Ok(e) => e,
                Err(e) => return Control::Abort(format!("the terminal: {e}")),
            };
            let Event::Key(key) = event else { continue };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let depth = stop.frames.len();
            let frame = &stop.frames[state.frame.min(depth - 1)];
            let lines = frame.unit.listing(frame.func);
            match key.code {
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return Control::Abort("stopped by the debugger".into()),
                KeyCode::Char('q') => return Control::Abort("stopped by the debugger".into()),
                KeyCode::Char('s') => {
                    state.mode = Mode::Step;
                    return Control::Resume;
                }
                KeyCode::Char('n') => {
                    state.mode = Mode::Next(depth);
                    return Control::Resume;
                }
                KeyCode::Char('f') => {
                    state.mode = Mode::Finish(depth);
                    return Control::Resume;
                }
                KeyCode::Char('c') => {
                    state.mode = Mode::Run;
                    return Control::Resume;
                }
                KeyCode::Char('v') => state.view = state.view.next(),
                KeyCode::Char('b') => {
                    if let Some(op) = lines.get(state.cursor).and_then(|l| l.op) {
                        if !state.breaks.remove(&op) {
                            state.breaks.insert(op);
                        }
                    }
                }
                KeyCode::Char('u') | KeyCode::Char('d') => {
                    let up = key.code == KeyCode::Char('u');
                    let at = if up { (state.frame + 1).min(depth - 1) } else { state.frame.saturating_sub(1) };
                    state.frame = at;
                    let frame = &stop.frames[at];
                    state.cursor = current_line(&frame.unit.listing(frame.func), frame.op);
                    state.scroll = 0;
                }
                KeyCode::Up => state.cursor = state.cursor.saturating_sub(1),
                KeyCode::Down => state.cursor = (state.cursor + 1).min(lines.len().saturating_sub(1)),
                KeyCode::PageUp => state.cursor = state.cursor.saturating_sub(15),
                KeyCode::PageDown => state.cursor = (state.cursor + 15).min(lines.len().saturating_sub(1)),
                KeyCode::Home => state.cursor = 0,
                _ => {}
            }
        }
    }
}

fn current_line(lines: &[Line], op: OpId) -> usize {
    lines.iter().position(|l| l.op == Some(op)).unwrap_or(0)
}

fn draw(state: &mut State, stop: &Stop) -> io::Result<()> {
    let (w, h) = terminal::size()?;
    let (w, h) = (w as usize, h as usize);
    let mut screen = Screen::new(w, h);
    if w < 40 || h < 8 {
        screen.put(0, 0, w, "terminal too small", Style::PLAIN);
        return screen.draw(&mut io::stdout());
    }
    let frame = &stop.frames[state.frame.min(stop.frames.len() - 1)];
    let title = format!(" dark debugger | view: {} | {} | frame {}/{} ", state.view.name(), frame.function, state.frame, stop.frames.len() - 1);
    screen.put(0, 0, w, &format!("{title:<w$}"), Style::TITLE);

    let body = h - 2;
    let left = w * 3 / 5;
    let right = w - left - 1;
    let lines = frame.unit.listing(frame.func);

    // the code pane
    if state.cursor < state.scroll {
        state.scroll = state.cursor;
    }
    if state.cursor >= state.scroll + body {
        state.scroll = state.cursor + 1 - body;
    }
    let (show_ir, note) = match state.view {
        View::Ir => (true, None),
        View::Source => (false, Some("no source mapping for this program yet (ops carry no source location): switch view with v")),
        // source and IR are shown together only when there is a source; until then it is the IR alone
        View::Both => (true, None),
    };
    if show_ir {
        for (row, (i, line)) in lines.iter().enumerate().skip(state.scroll).take(body).enumerate().map(|(r, x)| (r, x)) {
            let y = 1 + row;
            let is_current = line.op == Some(frame.op);
            let marker = match (is_current, state.frame) {
                (true, 0) => '▶',
                (true, _) => '↳',
                _ => ' ',
            };
            let text = format!("{}{} {}", if line.op.is_some_and(|op| state.breaks.contains(&op)) { '●' } else { ' ' }, marker, line.text);
            let style = if line.op.is_none() { Style::BLOCK } else { Style::PLAIN };
            screen.put(0, y, left, &text, style);
            if is_current {
                screen.paint(0, y, left, Style::CURRENT);
            } else if i == state.cursor {
                screen.paint(0, y, left, Style::CURSOR);
            }
            if line.op.is_some_and(|op| state.breaks.contains(&op)) {
                screen.put(0, y, 1, "●", if is_current { Style::CURRENT } else { Style::BREAK });
            }
        }
    } else if let Some(note) = note {
        screen.put(1, 2, left, note, Style::DIM);
    }

    // the right side: values on top, the call stack below
    for y in 1..=body {
        screen.put(left, y, 1, "│", Style::DIM);
    }
    let x = left + 1;
    let split = 1 + body * 2 / 3;
    screen.put(x, 1, right, "values", Style::TITLE);
    let used: Vec<_> = frame
        .unit
        .module()
        .op(frame.op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    let mut y = 2;
    for (&value, shown) in used.iter().filter_map(|v| frame.values.iter().find(|(id, _)| id == v).map(|(id, val)| (id, val))) {
        if y >= split {
            break;
        }
        screen.put(x, y, right, &format!("{} = {}", frame.unit.value_name(value), show_value(shown)), Style::HINT);
        y += 1;
    }
    for (value, shown) in &frame.values {
        if y >= split {
            break;
        }
        if used.contains(value) {
            continue;
        }
        screen.put(x, y, right, &format!("{} = {}", frame.unit.value_name(*value), show_value(shown)), Style::PLAIN);
        y += 1;
    }
    screen.put(x, split, right, "call stack", Style::TITLE);
    for (i, f) in stop.frames.iter().enumerate().take(body.saturating_sub(split - 1).saturating_sub(1)) {
        let text = format!("#{i} {}", f.function);
        screen.put(x, split + 1 + i, right, &text, if i == state.frame { Style::CURRENT } else { Style::PLAIN });
    }

    screen.put(0, h - 1, w, &state.message, Style::DIM);
    let _ = frame_note(&screen);
    let mut out = io::stdout();
    screen.draw(&mut out)?;
    out.flush()
}

fn frame_note(_: &Screen) {}

fn show_value(v: &Value) -> String {
    format!("{v:?}")
}

#[allow(dead_code)]
fn unused(_: &FrameView) {}
