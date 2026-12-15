//! The terminal interface: panes for the code, values, watches/breakpoints, call stack, threads, and a console with a prompt. Mouse and keyboard.

use std::{
    io::{self, Write},
    sync::Arc,
    time::Duration,
};

use crossterm::{
    cursor::{Hide, MoveTo, Show},
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        Event, KeyCode, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags, MouseButton,
        MouseEventKind, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
    },
    execute, queue,
    terminal::{self, EndSynchronizedUpdate, EnterAlternateScreen, LeaveAlternateScreen},
};

use crate::{
    command::{self, format_value},
    editor::Editor,
    engine::{Engine, Kind, Status},
    memory,
    screen::{Rect, Screen, Style},
    view::View,
};

#[derive(Clone, Copy, PartialEq)]
enum InputMode {
    /// Typed characters go to the prompt.
    Command,
    /// Single keys step and move (`Esc` to get here).
    Normal,
}

#[derive(Clone, Copy)]
enum Hit {
    Gutter(usize),
    Code(usize),
    Frame(usize),
    Thread(u64),
    CodeTab(View),
    BottomTab(usize),
    /// A row of the heap tab: the address and size of the block, to look at its bytes.
    HeapBlock(usize, usize),
    WatchTab(usize),
    Prompt,
}

struct Ui {
    mode: InputMode,
    ed: Editor,
    history: Vec<String>,
    hist_pos: Option<usize>,
    last_command: String,
    cursor: usize,
    scroll: usize,
    console_back: usize,
    values_scroll: usize,
    bottom_tab: usize,
    watch_tab: usize,
    hits: Vec<(Rect, Hit)>,
    regions: Regions,
    shown: Option<(u64, String, usize, usize)>,
    version: u64,
    /// What the terminal shows now (the screen is drawn as a difference from it).
    front: Vec<(char, crate::screen::Style)>,
    /// Cached CST-based syntax highlight spans per line for the currently displayed `.dk` file.
    highlight_cache: Option<(String, Vec<Vec<(usize, usize, crate::pretty::HighlightKind)>>)>,
}

#[derive(Default)]
struct Regions {
    code: Rect,
    console: Rect,
    values: Rect,
}

struct Restore(std::cell::Cell<bool>);

impl Drop for Restore {
    fn drop(&mut self) {
        if self.0.get() {
            let _ = execute!(io::stdout(), PopKeyboardEnhancementFlags);
        }
        let _ = execute!(
            io::stdout(),
            DisableBracketedPaste,
            DisableMouseCapture,
            Show,
            LeaveAlternateScreen
        );
        let _ = terminal::disable_raw_mode();
    }
}

/// Runs the interface until the user quits (or the program ended and the user closed it).
pub fn run(engine: Arc<Engine>) -> io::Result<()> {
    terminal::enable_raw_mode()?;
    execute!(
        io::stdout(),
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste,
        Hide
    )?;
    let restore = Restore(std::cell::Cell::new(false));
    let mut asked_keyboard = false;
    let mut ui = Ui {
        mode: InputMode::Command,
        ed: Editor::default(),
        history: Vec::new(),
        hist_pos: None,
        last_command: String::new(),
        cursor: 0,
        scroll: 0,
        console_back: 0,
        values_scroll: 0,
        bottom_tab: 0,
        watch_tab: 0,
        hits: Vec::new(),
        regions: Regions::default(),
        shown: None,
        version: 0,
        front: Vec::new(),
        highlight_cache: None,
    };
    let mut dirty = true;
    let mut diff_running = false;
    let diff_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    loop {
        // terminals that speak the kitty keyboard protocol report Cmd/Option/Ctrl combinations exactly; asking can take a moment (a terminal that does
        // not answer is waited for), so it is done after the first screen is up, not before
        if !asked_keyboard && ui.version != 0 {
            asked_keyboard = true;
            if likely_kitty_protocol() && terminal::supports_keyboard_enhancement().unwrap_or(false)
            {
                let _ = execute!(
                    io::stdout(),
                    PushKeyboardEnhancementFlags(
                        KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
                    )
                );
                restore.0.set(true);
            }
        }
        // a `diff` the console asked for runs on its own thread (it takes seconds and must not hold the screen)
        let request = engine.lock().diff_request.clone().filter(|_| !diff_running);
        if let Some((ulps, ignore)) = request {
            diff_running = true;
            let (engine, finished) = (engine.clone(), diff_done.clone());
            std::thread::spawn(move || {
                let differ = engine.lock().differ.clone();
                let outcome = match differ {
                    Some(d) => d.diff(ulps, &ignore),
                    None => Err("no differ".into()),
                };
                engine.with(|inner| {
                    inner.diff_request = None;
                    crate::command::apply_diff(inner, outcome);
                });
                finished.store(true, std::sync::atomic::Ordering::SeqCst);
            });
        }
        // a `call` the console asked for: the program is stopped, the function runs on a thread of its own that the debugger never stops
        let call = engine.lock().call_request.take();
        if let Some((function, args)) = call {
            crate::engine::spawn_call(engine.clone(), function, args);
        }
        if diff_done.swap(false, std::sync::atomic::Ordering::SeqCst) {
            diff_running = false;
        }
        {
            let inner = engine.lock();
            if inner.quit {
                return Ok(());
            }
            if inner.version != ui.version || dirty {
                ui.version = inner.version;
                drop(inner);
                draw(&engine, &mut ui)?;
                dirty = false;
            }
        }
        if !event::poll(Duration::from_millis(40))? {
            continue;
        }
        dirty = true;
        match event::read()? {
            Event::Key(key) if key.kind != KeyEventKind::Release => {
                if handle_key(&engine, &mut ui, key.code, key.modifiers) {
                    return Ok(());
                }
            }
            Event::Mouse(m) => handle_mouse(&engine, &mut ui, m),
            Event::Resize(..) => ui.front.clear(),
            Event::Paste(text) => {
                ui.mode = InputMode::Command;
                ui.ed.insert_str(text.lines().next().unwrap_or(""));
            }
            _ => {}
        }
    }
}

/// Whether the terminal is one that speaks the kitty keyboard protocol. Asking one that does not waits for an answer that never comes and eats the
/// keys typed meanwhile, so only the known ones are asked (`DARK_DBG_KITTY=1` forces it, `=0` forbids it).
fn likely_kitty_protocol() -> bool {
    match std::env::var("DARK_DBG_KITTY").as_deref() {
        Ok("1") => return true,
        Ok("0") => return false,
        _ => {}
    }
    let program = std::env::var("TERM_PROGRAM")
        .unwrap_or_default()
        .to_lowercase();
    let term = std::env::var("TERM").unwrap_or_default().to_lowercase();
    ["kitty", "wezterm", "ghostty", "iterm", "alacritty", "foot"]
        .iter()
        .any(|t| program.contains(t) || term.contains(t))
}

fn exited(engine: &Engine) -> bool {
    engine.lock().exited.is_some()
}

/// Returns true to close the interface.
fn handle_key(engine: &Engine, ui: &mut Ui, code: KeyCode, mods: KeyModifiers) -> bool {
    let ctrl = mods.contains(KeyModifiers::CONTROL);
    // keys that work in both modes
    match code {
        KeyCode::F(5) => {
            engine.exec("continue");
            return false;
        }
        KeyCode::F(10) => {
            engine.exec("next");
            return false;
        }
        KeyCode::F(11) => {
            engine.exec(if mods.contains(KeyModifiers::SHIFT) {
                "finish"
            } else {
                "step"
            });
            return false;
        }
        KeyCode::F(9) => {
            toggle_breakpoint(engine, ui.cursor);
            return false;
        }
        KeyCode::Char('c') if ctrl => {
            if exited(engine) {
                return true;
            }
            engine.with(|i| i.interrupt());
            return false;
        }
        KeyCode::Char('d') if ctrl && ui.ed.is_empty() => {
            engine.quit();
            return true;
        }
        KeyCode::PageUp => {
            ui.cursor = ui.cursor.saturating_sub(15);
            return false;
        }
        KeyCode::PageDown => {
            ui.cursor += 15;
            return false;
        }
        _ => {}
    }
    if exited(engine)
        && matches!(code, KeyCode::Char('q') | KeyCode::Enter | KeyCode::Esc)
        && ui.ed.is_empty()
    {
        return true;
    }
    if ui.mode == InputMode::Normal {
        match code {
            KeyCode::Char('i') | KeyCode::Esc | KeyCode::Enter => ui.mode = InputMode::Command,
            KeyCode::Char('s') => engine.exec("step"),
            KeyCode::Char('n') => engine.exec("next"),
            KeyCode::Char('f') => engine.exec("finish"),
            KeyCode::Char('c') => engine.exec("continue"),
            KeyCode::Char('b') => toggle_breakpoint(engine, ui.cursor),
            KeyCode::Char('v') => engine.with(|i| {
                let n = i.native.as_ref().map(|n| n.stages().len()).unwrap_or(0);
                i.view = i.view.next(n);
            }),
            KeyCode::Char('u') => engine.exec("up"),
            KeyCode::Char('d') => engine.exec("down"),
            KeyCode::Char('j') | KeyCode::Down => ui.cursor += 1,
            KeyCode::Char('k') | KeyCode::Up => ui.cursor = ui.cursor.saturating_sub(1),
            KeyCode::Char('g') | KeyCode::Home => ui.cursor = 0,
            KeyCode::Char('q') => {
                engine.quit();
                return true;
            }
            KeyCode::Tab => ui.bottom_tab = (ui.bottom_tab + 1) % 3,
            _ => {}
        }
        return false;
    }
    let word = mods.contains(KeyModifiers::ALT) || ctrl;
    let select = mods.contains(KeyModifiers::SHIFT);
    let cmd = mods.contains(KeyModifiers::SUPER);
    match code {
        KeyCode::Esc => ui.mode = InputMode::Normal,
        KeyCode::Enter => {
            let text = ui.ed.text();
            let line = if text.trim().is_empty() {
                ui.last_command.clone()
            } else {
                text.trim().to_owned()
            };
            ui.ed.clear();
            ui.hist_pos = None;
            if !line.is_empty() {
                if ui.history.last() != Some(&line) {
                    ui.history.push(line.clone());
                }
                ui.last_command = line.clone();
                ui.console_back = 0;
                engine.exec(&line);
            }
        }
        KeyCode::Backspace if cmd => ui.ed.kill_to_start(),
        KeyCode::Backspace => ui.ed.backspace(word),
        KeyCode::Delete => ui.ed.delete(word),
        KeyCode::Left if cmd => ui.ed.home(select),
        KeyCode::Right if cmd => ui.ed.end(select),
        KeyCode::Left => ui.ed.left(word, select),
        KeyCode::Right => ui.ed.right(word, select),
        KeyCode::Home => ui.ed.home(select),
        KeyCode::End => ui.ed.end(select),
        // emacs keys, which terminals also send for Cmd/Option combinations
        KeyCode::Char('a') if ctrl => ui.ed.home(false),
        KeyCode::Char('e') if ctrl => ui.ed.end(false),
        KeyCode::Char('b') if ctrl => ui.ed.left(false, false),
        KeyCode::Char('f') if ctrl => ui.ed.right(false, false),
        KeyCode::Char('h') if ctrl => ui.ed.backspace(false),
        KeyCode::Char('d') if ctrl => ui.ed.delete(false),
        KeyCode::Char('u') if ctrl => ui.ed.kill_to_start(),
        KeyCode::Char('k') if ctrl => ui.ed.kill_to_end(),
        KeyCode::Char('w') if ctrl => ui.ed.backspace(true),
        KeyCode::Char('y') if ctrl => ui.ed.yank(),
        KeyCode::Char('a') if cmd => ui.ed.select_all(),
        // Option+b/f/d/Backspace as terminals send them (Meta)
        KeyCode::Char('b') if mods.contains(KeyModifiers::ALT) => ui.ed.left(true, false),
        KeyCode::Char('f') if mods.contains(KeyModifiers::ALT) => ui.ed.right(true, false),
        KeyCode::Char('d') if mods.contains(KeyModifiers::ALT) => ui.ed.delete(true),
        KeyCode::Up => {
            if ui.history.is_empty() {
                return false;
            }
            let pos = ui
                .hist_pos
                .map(|p| p.saturating_sub(1))
                .unwrap_or(ui.history.len() - 1);
            ui.hist_pos = Some(pos);
            let text = ui.history[pos].clone();
            ui.ed.set(&text);
        }
        KeyCode::Down => {
            if let Some(p) = ui.hist_pos {
                if p + 1 < ui.history.len() {
                    ui.hist_pos = Some(p + 1);
                    let text = ui.history[p + 1].clone();
                    ui.ed.set(&text);
                } else {
                    ui.hist_pos = None;
                    ui.ed.clear();
                }
            }
        }
        KeyCode::Tab => complete(engine, ui),
        KeyCode::Char(c) if !ctrl && !mods.contains(KeyModifiers::ALT) && !cmd => {
            ui.ed.insert_str(&c.to_string())
        }
        _ => {}
    }
    false
}

fn complete(engine: &Engine, ui: &mut Ui) {
    let head = ui.ed.before_cursor();
    let word_start = head
        .rfind(|c: char| c.is_whitespace() || "(*+-/&|^<>=!,".contains(c))
        .map(|i| i + 1)
        .unwrap_or(0);
    let word = head[word_start..].to_owned();
    let options: Vec<String> = if let Some(name) = word.strip_prefix('%') {
        let inner = engine.lock();
        match inner
            .selected_stop()
            .and_then(|s| s.frames.get(inner.frame).cloned())
        {
            Some(f) => f
                .values
                .iter()
                .map(|(v, _)| f.unit.value_name(*v))
                .filter(|n| n.starts_with(&format!("%{name}")))
                .collect(),
            None => Vec::new(),
        }
    } else if word_start == 0 {
        command::complete(&word)
            .into_iter()
            .map(str::to_owned)
            .collect()
    } else {
        Vec::new()
    };
    match options.len() {
        0 => {}
        1 => ui.ed.insert_str(&format!("{} ", &options[0][word.len()..])),
        _ => {
            let common = options.iter().skip(1).fold(options[0].clone(), |a, b| {
                a.chars()
                    .zip(b.chars())
                    .take_while(|(x, y)| x == y)
                    .map(|(x, _)| x)
                    .collect::<String>()
            });
            ui.ed.insert_str(&common[word.len()..]);
            engine.with(|i| i.say(options.join("  ")));
        }
    }
}

fn toggle_breakpoint(engine: &Engine, line: usize) {
    engine.with(|inner| {
        let Some(stop) = inner.selected_stop() else { return };
        let Some(frame) = stop.frames.get(inner.frame) else { return };
        let listing = frame.unit.listing(frame.func);
        // In source view on a front-end (`.dk`) program, toggle a source-line breakpoint directly.
        if inner.view == View::Source && !inner.source_is_ir {
            let file = frame
                .unit
                .source_file_and_line(frame.op)
                .map(|(f, _)| f)
                .unwrap_or_else(|| frame.unit.name().to_owned());
            if let Some(i) = inner.breaks.iter().position(|b| {
                matches!(
                    &b.target,
                    crate::engine::Target::SourceLine { file: bf, line: bl }
                        if *bl == line && crate::engine::file_matches(&file, bf)
                )
            }) {
                let id = inner.breaks.remove(i).id;
                inner.say(format!("breakpoint {id} deleted"));
            } else {
                let id = inner.new_id();
                inner.breaks.push(crate::engine::Breakpoint {
                    id,
                    target: crate::engine::Target::SourceLine {
                        file: file.clone(),
                        line,
                    },
                    enabled: true,
                    temp: false,
                    cond: None,
                    hits: 0,
                    ignore: 0,
                });
                inner.say(format!("breakpoint {id} at {file}:{}", line + 1));
            }
            return;
        }
        // in the source view the line is a line of the source: the first op written on it
        let line = if inner.view == View::Source {
            match listing.iter().position(|l| l.op.is_some() && l.source == Some(line)) {
                Some(i) => i,
                None => {
                    inner.err(format!("no op was written on line {}", line + 1));
                    return;
                }
            }
        } else {
            line
        };
        let Some(op) = listing.get(line).and_then(|l| l.op) else {
            if !matches!(inner.view, View::Native(_)) {
                inner.err(format!("line {line} is not an op (breakpoints go on ops)"));
            }
            return;
        };
        if let Some(i) = inner.breaks.iter().position(|b| matches!(&b.target, crate::engine::Target::Op { op: o, function, .. } if *o == op && *function == frame.function)) {
            let id = inner.breaks.remove(i).id;
            inner.say(format!("breakpoint {id} deleted"));
        } else {
            let id = inner.new_id();
            inner.breaks.push(crate::engine::Breakpoint {
                id,
                target: crate::engine::Target::Op { function: frame.function.clone(), op, line },
                enabled: true,
                temp: false,
                cond: None,
                hits: 0,
                ignore: 0,
            });
            inner.say(format!("breakpoint {id} at line {line} of @{}", frame.function));
        }
    });
}

fn handle_mouse(engine: &Engine, ui: &mut Ui, m: event::MouseEvent) {
    let (x, y) = (m.column as usize, m.row as usize);
    match m.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            let hit = ui
                .hits
                .iter()
                .rev()
                .find(|(r, _)| r.contains(x, y))
                .map(|(_, h)| *h);
            match hit {
                Some(Hit::Gutter(line)) => {
                    ui.cursor = line;
                    toggle_breakpoint(engine, line);
                }
                Some(Hit::Code(line)) => ui.cursor = line,
                Some(Hit::Frame(i)) => engine.exec(&format!("frame {i}")),
                Some(Hit::Thread(id)) => {
                    let number = engine.lock().threads.get(&id).map(|t| t.number);
                    if let Some(n) = number {
                        engine.exec(&format!("thread {n}"));
                    }
                }
                Some(Hit::CodeTab(v)) => engine.with(|i| i.view = v),
                Some(Hit::BottomTab(t)) => ui.bottom_tab = t,
                Some(Hit::HeapBlock(address, size)) => {
                    engine.with(|i| i.memory = Some((address, size)));
                    ui.bottom_tab = 1;
                }
                Some(Hit::WatchTab(t)) => ui.watch_tab = t,
                Some(Hit::Prompt) => {
                    let col = x.saturating_sub(if ui.mode == InputMode::Command { 6 } else { 9 });
                    let len = ui.ed.len();
                    ui.ed.set(&ui.ed.text());
                    for _ in 0..len.saturating_sub(col) {
                        ui.ed.left(false, false);
                    }
                    ui.mode = InputMode::Command;
                }
                None => {}
            }
        }
        MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
            let up = m.kind == MouseEventKind::ScrollUp;
            let step = 3;
            if ui.regions.code.contains(x, y) {
                ui.scroll = if up {
                    ui.scroll.saturating_sub(step)
                } else {
                    ui.scroll + step
                };
                ui.cursor = ui
                    .cursor
                    .clamp(ui.scroll, ui.scroll + ui.regions.code.h.saturating_sub(1));
            } else if ui.regions.console.contains(x, y) {
                ui.console_back = if up {
                    ui.console_back + step
                } else {
                    ui.console_back.saturating_sub(step)
                };
            } else if ui.regions.values.contains(x, y) {
                ui.values_scroll = if up {
                    ui.values_scroll.saturating_sub(step)
                } else {
                    ui.values_scroll + step
                };
            }
        }
        _ => {}
    }
}

fn kind_style(k: Kind) -> Style {
    match k {
        Kind::Input => Style::INPUT,
        Kind::Output => Style::PLAIN,
        Kind::Error => Style::ERROR,
        Kind::Event => Style::CHANGED,
    }
}

fn draw(engine: &Engine, ui: &mut Ui) -> io::Result<()> {
    let (w, h) = terminal::size()?;
    let (w, h) = (w as usize, h as usize);
    let mut screen = Screen::new(w, h);
    ui.hits.clear();
    if w < 50 || h < 14 {
        screen.put(0, 0, w, "terminal too small (50x14 at least)", Style::PLAIN);
        screen.draw(&mut io::stdout(), &mut ui.front)?;
        return io::stdout().flush();
    }
    let mut inner = engine.lock();
    if let Some(t) = inner.want_tab.take() {
        ui.bottom_tab = t;
    }
    // while the program runs the screen keeps the last stop (dimmed), not a blank
    let live = inner.selected_stop();
    let running = live.is_none() && inner.exited.is_none();
    let stop = live.or_else(|| inner.last_stop.clone());
    let frame_index = stop
        .as_ref()
        .map(|s| inner.frame.min(s.frames.len() - 1))
        .unwrap_or(0);

    // status bar
    let status = match (&inner.exited, &stop) {
        (Some(how), _) => format!(" program exited: {how}  (q to close) "),
        (None, _) if running => " running... (Ctrl-C to interrupt) ".to_owned(),
        (None, Some(stop)) => {
            let t = inner.threads.get(&stop.thread);
            let reason = match t.map(|t| &t.status) {
                Some(Status::Stopped { reason, .. }) => reason.clone(),
                _ => String::new(),
            };
            format!(
                " thread {} {} stopped: {reason} | frame {}/{} @{} ",
                t.map(|t| t.number).unwrap_or(0),
                t.map(|t| t.name.as_str()).unwrap_or(""),
                frame_index,
                stop.frames.len() - 1,
                stop.frames[frame_index].function
            )
        }
        _ => " running... (Ctrl-C to interrupt) ".to_owned(),
    };
    screen.put(
        0,
        0,
        w,
        &format!("{:<w$}", format!("dark-dbg{status}"), w = w),
        Style::BAR,
    );
    let mode = if ui.mode == InputMode::Normal {
        "NORMAL"
    } else {
        "F5 cont  F10 next  F11 step  F9 break"
    };
    let mw = mode.chars().count();
    screen.put(w.saturating_sub(mw + 1), 0, mw, mode, Style::BAR);

    // layout
    let body_h = h - 2;
    let wide = w >= 90;
    let right_w = if wide { (w * 38 / 100).max(36) } else { 0 };
    let left_w = w - right_w;
    let code_h = (body_h * 58 / 100).max(6);
    let code_r = Rect {
        x: 0,
        y: 1,
        w: left_w,
        h: code_h,
    };
    let bottom_r = Rect {
        x: 0,
        y: 1 + code_h,
        w: left_w,
        h: body_h - code_h,
    };

    // code pane
    let view = inner.view;
    let native_names = inner
        .native
        .as_ref()
        .map(|n| n.stages())
        .unwrap_or_default();
    let mut views = vec![View::Ir, View::Source, View::Both];
    views.extend((0..native_names.len()).map(View::Native));
    let label = |v: &View| -> String {
        match v {
            View::Ir => "ir".into(),
            View::Source => "source".into(),
            View::Both => "source+ir".into(),
            View::Native(i) => native_names[*i].clone(),
        }
    };
    let code_in = screen.frame(code_r, "", true);
    let tab_rects = screen.tabs(
        code_r,
        &views
            .iter()
            .map(label)
            .collect::<Vec<_>>()
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        views.iter().position(|v| *v == view).unwrap_or(0),
    );
    for (r, v) in tab_rects.iter().zip(views.iter().copied()) {
        ui.hits.push((*r, Hit::CodeTab(v)));
    }
    // source and IR together split the pane (source above); when the program is IR, the IR is the source and there is one pane
    let split = matches!(view, View::Both) && !inner.source_is_ir;
    let src_h = if split { code_in.h / 2 } else { 0 };
    let pane = Rect {
        x: code_in.x,
        y: code_in.y + src_h,
        w: code_in.w,
        h: code_in.h - src_h,
    };
    ui.regions.code = pane;
    match &stop {
        None => screen.put(
            code_in.x + 1,
            code_in.y + 1,
            code_in.w,
            if inner.exited.is_some() {
                "the program has exited"
            } else {
                "the program is running"
            },
            Style::DIM,
        ),
        Some(stop) => {
            let frame = &stop.frames[frame_index];
            let native_view = matches!(view, View::Native(_));
            let source_view = matches!(view, View::Source);
            let ir = frame.unit.listing(frame.func);
            // the line of the source the current op was written on
            let cur_src = ir
                .iter()
                .find(|l| l.op == Some(frame.op))
                .and_then(|l| l.source);
            // the lines of the source that have a breakpoint
            let bp_ops: Vec<_> = inner
                .breaks
                .iter()
                .filter(|b| b.enabled)
                .filter_map(|b| match &b.target {
                    crate::engine::Target::Op { op, function, .. }
                        if *function == frame.function =>
                    {
                        Some(*op)
                    }
                    _ => None,
                })
                .collect();
            let cur_src_file = frame
                .unit
                .source_file_and_line(frame.op)
                .map(|(f, _)| f)
                .unwrap_or_else(|| frame.unit.name().to_owned());
            if !inner.source_is_ir && (source_view || split) {
                let short_file = cur_src_file
                    .rsplit(['/', '\\'])
                    .next()
                    .unwrap_or(&cur_src_file);
                let header = match cur_src {
                    Some(line) => format!(" {short_file}:{} ", line + 1),
                    None => format!(" {short_file} "),
                };
                if code_r.w > header.len() + 6 {
                    let hx = code_r.x + code_r.w - header.len() - 2;
                    screen.put(hx, code_r.y, header.len(), &header, Style::DIM);
                }
            }
            let dark_locals = if !inner.source_is_ir && (source_view || split) {
                crate::pretty::frame_locals(frame, true)
            } else {
                Vec::new()
            };
            if !inner.source_is_ir && (source_view || split) {
                let needs_rehighlight = ui
                    .highlight_cache
                    .as_ref()
                    .is_none_or(|(f, _)| f != &cur_src_file);
                if needs_rehighlight {
                    let src_text = frame
                        .unit
                        .source_text_for_op(frame.func, frame.op)
                        .map(|(_, t)| t)
                        .unwrap_or_else(|| frame.unit.source_text().to_owned());
                    let spans = crate::pretty::highlight_lines(&src_text);
                    ui.highlight_cache = Some((cur_src_file.clone(), spans));
                }
            }
            let mut bp_source: Vec<usize> = ir
                .iter()
                .filter(|l| l.op.is_some_and(|o| bp_ops.contains(&o)))
                .filter_map(|l| l.source)
                .collect();
            for b in &inner.breaks {
                if b.enabled
                    && let crate::engine::Target::SourceLine { file, line } = &b.target
                    && crate::engine::file_matches(&cur_src_file, file)
                    && !bp_source.contains(line)
                {
                    bp_source.push(*line);
                }
            }
            let source_lines = |frame_unit: &dark_lang_dil::vm::debug::DebugUnit| -> Vec<dark_lang_dil::vm::debug::Line> {
                let text = frame_unit
                    .source_text_for_op(frame.func, frame.op)
                    .map(|(_, t)| t)
                    .unwrap_or_else(|| frame_unit.source_text().to_owned());
                text.lines()
                    .enumerate()
                    .map(|(i, t)| dark_lang_dil::vm::debug::Line {
                        block: dark_lang_dil::parser::ir::ids::BlockId::INVALID,
                        op: None,
                        text: t.to_owned(),
                        body: false,
                        source: Some(i),
                    })
                    .collect()
            };
            let listing = match view {
                View::Native(i) => {
                    let code = match inner
                        .native
                        .as_ref()
                        .map(|n| n.function(i, &frame.function))
                    {
                        Some(Ok(c)) => c,
                        Some(Err(why)) => crate::NativeCode {
                            text: format!("({why})"),
                            lines: Vec::new(),
                        },
                        None => crate::NativeCode {
                            text: String::new(),
                            lines: Vec::new(),
                        },
                    };
                    code.text
                        .lines()
                        .enumerate()
                        .map(|(n, t)| dark_lang_dil::vm::debug::Line {
                            block: dark_lang_dil::parser::ir::ids::BlockId::INVALID,
                            op: None,
                            text: t.to_owned(),
                            body: false,
                            source: code.lines.get(n).copied().flatten(),
                        })
                        .collect()
                }
                View::Source => source_lines(&frame.unit),
                _ => ir.clone(),
            };
            // in a native stage, the lines that come from the source line of the current op (else the nearest line that comes from one)
            let exact =
                native_view && cur_src.is_some() && listing.iter().any(|l| l.source == cur_src);
            let nearest: Option<usize> = match cur_src {
                Some(want) if native_view && !exact =>
                // on a tie the later line: a constant folded away is used by the op after it
                {
                    listing
                        .iter()
                        .enumerate()
                        .filter_map(|(i, l)| {
                            l.source
                                .map(|s| (s.abs_diff(want), usize::from(s < want), i))
                        })
                        .min()
                        .map(|(_, _, i)| i)
                }
                _ => None,
            };
            let current = if native_view {
                listing
                    .iter()
                    .position(|l| exact && l.source == cur_src)
                    .or(nearest)
                    .unwrap_or(0)
            } else if source_view {
                cur_src.unwrap_or(0)
            } else {
                listing
                    .iter()
                    .position(|l| l.op == Some(frame.op))
                    .unwrap_or(0)
            };
            let key = (
                stop.thread,
                format!("{:?}{:?}", frame.op, view),
                stop.frames.len(),
                frame_index,
            );
            if ui.shown.as_ref() != Some(&key) {
                ui.shown = Some(key.clone());
                ui.cursor = current;
                ui.scroll = current.saturating_sub(pane.h / 2);
            }
            if let Some(line) = inner.want_line.take() {
                ui.cursor = line.min(listing.len().saturating_sub(1));
                ui.scroll = ui.cursor.saturating_sub(pane.h / 2);
            }
            ui.cursor = ui.cursor.min(listing.len().saturating_sub(1));
            if ui.cursor < ui.scroll {
                ui.scroll = ui.cursor;
            }
            if ui.cursor >= ui.scroll + pane.h {
                ui.scroll = ui.cursor + 1 - pane.h;
            }
            ui.scroll = ui.scroll.min(listing.len().saturating_sub(1));

            // the source above the IR (split view): it follows the current op, no cursor
            if split {
                let lines = source_lines(&frame.unit);
                let top = cur_src
                    .unwrap_or(0)
                    .saturating_sub(src_h / 2)
                    .min(lines.len().saturating_sub(src_h.max(1)));
                for (row, (i, line)) in lines
                    .iter()
                    .enumerate()
                    .skip(top)
                    .take(src_h.saturating_sub(1))
                    .enumerate()
                {
                    let y = code_in.y + row;
                    let here = Some(i) == cur_src;
                    let bp = bp_source.contains(&i);
                    let gutter = format!(
                        "{:>4} {} {} ",
                        i + 1,
                        if bp { '●' } else { ' ' },
                        if here { '▶' } else { ' ' },
                    );
                    screen.put(code_in.x, y, 9.min(code_in.w), &gutter, Style::DIM);
                    let line_spans: &[(usize, usize, crate::pretty::HighlightKind)] = ui
                        .highlight_cache
                        .as_ref()
                        .and_then(|(_, v)| v.get(i))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let overlay = if here {
                        crate::pretty::inline_values_for_line(&line.text, line_spans, &dark_locals)
                    } else {
                        None
                    };
                    draw_dark_source_line(
                        &mut screen,
                        code_in.x + 9,
                        y,
                        code_in.w.saturating_sub(9),
                        &line.text,
                        line_spans,
                        here,
                        false,
                        running,
                        overlay.as_deref(),
                    );
                    if bp {
                        screen.put(code_in.x + 5, y, 1, "●", Style::BREAK);
                    }
                }
                screen.put(
                    code_in.x,
                    code_in.y + src_h - 1,
                    code_in.w,
                    &"─".repeat(code_in.w),
                    Style::DIM,
                );
            }

            for (row, (i, line)) in listing
                .iter()
                .enumerate()
                .skip(ui.scroll)
                .take(pane.h)
                .enumerate()
            {
                let y = pane.y + row;
                let is_current = if source_view {
                    Some(i) == cur_src
                } else if native_view {
                    (exact && line.source == cur_src) || nearest == Some(i)
                } else {
                    line.op.is_some() && line.op == Some(frame.op)
                };
                let bp = if source_view {
                    bp_source.contains(&i)
                } else {
                    line.op.is_some_and(|op| bp_ops.contains(&op))
                };
                let marker = if is_current {
                    if frame_index == 0 { '▶' } else { '↳' }
                } else {
                    ' '
                };
                // a native stage numbers its lines with the source line they come from (blank when they come from none)
                let number = if native_view {
                    line.source.map(|l| (l + 1).to_string()).unwrap_or_default()
                } else if source_view {
                    (i + 1).to_string()
                } else {
                    i.to_string()
                };
                if source_view && !inner.source_is_ir {
                    let gutter = format!(
                        "{number:>4} {} {marker} ",
                        if bp { '●' } else { ' ' },
                    );
                    screen.put(pane.x, y, 9.min(pane.w), &gutter, Style::DIM);
                    let line_spans: &[(usize, usize, crate::pretty::HighlightKind)] = ui
                        .highlight_cache
                        .as_ref()
                        .and_then(|(_, v)| v.get(i))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let overlay = if is_current {
                        crate::pretty::inline_values_for_line(&line.text, line_spans, &dark_locals)
                    } else {
                        None
                    };
                    draw_dark_source_line(
                        &mut screen,
                        pane.x + 9,
                        y,
                        pane.w.saturating_sub(9),
                        &line.text,
                        line_spans,
                        is_current,
                        i == ui.cursor,
                        running,
                        overlay.as_deref(),
                    );
                    if bp {
                        screen.put(pane.x + 5, y, 1, "●", Style::BREAK);
                    }
                } else {
                    let text = format!(
                        "{number:>4} {} {marker} {}",
                        if bp { '●' } else { ' ' },
                        line.text
                    );
                    let style = if line.op.is_none() && !native_view && !source_view {
                        Style::BLOCK
                    } else {
                        Style::PLAIN
                    };
                    screen.put(pane.x, y, pane.w, &text, style);
                    if i == ui.cursor {
                        screen.paint(pane.x, y, pane.w, Style::CURSOR);
                    }
                    if is_current {
                        screen.paint(
                            pane.x + 7,
                            y,
                            pane.w.saturating_sub(7),
                            if running { Style::DIM } else { Style::CURRENT },
                        );
                    }
                    if bp {
                        screen.put(pane.x + 5, y, 1, "●", Style::BREAK);
                    }
                }
                ui.hits.push((
                    Rect {
                        x: pane.x,
                        y,
                        w: 7,
                        h: 1,
                    },
                    Hit::Gutter(i),
                ));
                ui.hits.push((
                    Rect {
                        x: pane.x + 7,
                        y,
                        w: pane.w.saturating_sub(7),
                        h: 1,
                    },
                    Hit::Code(i),
                ));
            }
            if native_view {
                let note = match (cur_src, exact, nearest) {
                    (None, ..) => " this op has no place in the source ".to_owned(),
                    (Some(l), true, _) => format!(" source line {}: highlighted ", l + 1),
                    (Some(l), false, Some(i)) => format!(
                        " no code of this stage is from source line {} (an optimizer removed or moved it); the nearest is shown (line {}) ",
                        l + 1,
                        listing[i].source.map_or(0, |s| s + 1)
                    ),
                    (Some(l), false, None) => {
                        format!(" nothing in this stage maps to source line {} ", l + 1)
                    }
                };
                screen.put(
                    code_r.x + 2,
                    code_r.y + code_r.h - 1,
                    code_r.w.saturating_sub(4),
                    &note,
                    Style::DIM,
                );
            }
            if matches!(view, View::Both) && inner.source_is_ir {
                screen.put(
                    code_r.x + 2,
                    code_r.y + code_r.h - 1,
                    code_r.w.saturating_sub(4),
                    " the program is IR: source and IR are the same, showing the IR ",
                    Style::DIM,
                );
            }
        }
    }

    // bottom: console / memory
    let b_in = screen.frame(bottom_r, "", false);
    let tabs = screen.tabs(bottom_r, &["console", "memory", "heap"], ui.bottom_tab);
    for (i, r) in tabs.iter().enumerate() {
        ui.hits.push((*r, Hit::BottomTab(i)));
    }
    ui.regions.console = b_in;
    if ui.bottom_tab == 0 {
        let total = inner.console.len();
        ui.console_back = ui.console_back.min(total.saturating_sub(b_in.h));
        let end = total - ui.console_back;
        let start = end.saturating_sub(b_in.h);
        for (row, (text, kind)) in inner.console[start..end].iter().enumerate() {
            screen.put(b_in.x, b_in.y + row, b_in.w, text, kind_style(*kind));
        }
        if ui.console_back > 0 {
            screen.put(
                b_in.x + b_in.w.saturating_sub(12),
                b_in.y,
                12,
                &format!("↑{} older", ui.console_back),
                Style::DIM,
            );
        }
    } else if ui.bottom_tab == 2 {
        match &inner.vm {
            None => screen.put(b_in.x + 1, b_in.y, b_in.w, "no VM to ask", Style::DIM),
            Some(vm) => {
                let (head, rows) = memory::heap_rows(vm, b_in.h.saturating_sub(2));
                screen.put(b_in.x, b_in.y, b_in.w, &head, Style::PLAIN);
                for (row, (text, (address, size))) in rows.iter().enumerate() {
                    let at = Rect {
                        x: b_in.x,
                        y: b_in.y + 1 + row,
                        w: b_in.w,
                        h: 1,
                    };
                    screen.put(at.x, at.y, at.w, text, Style::PLAIN);
                    ui.hits.push((at, Hit::HeapBlock(*address, *size)));
                }
                let hint = if rows.is_empty() {
                    "no live blocks"
                } else {
                    "click a block to look at its bytes (the biggest are listed first)"
                };
                screen.put(
                    b_in.x,
                    b_in.y + b_in.h.saturating_sub(1),
                    b_in.w,
                    hint,
                    Style::DIM,
                );
            }
        }
    } else {
        match inner.memory {
            None => screen.put(
                b_in.x + 1,
                b_in.y,
                b_in.w,
                "use x/16xb ADDRESS to look at memory (the address can be an expression: x/8xw %p)",
                Style::DIM,
            ),
            Some((addr, len)) => match memory::read(addr, len.min(b_in.h * 16)) {
                Ok(bytes) => {
                    for (row, line) in memory::hexdump(addr, &bytes)
                        .iter()
                        .enumerate()
                        .take(b_in.h)
                    {
                        screen.put(b_in.x, b_in.y + row, b_in.w, line, Style::PLAIN);
                    }
                }
                Err(e) => screen.put(b_in.x + 1, b_in.y, b_in.w, &e, Style::ERROR),
            },
        }
    }

    // the right column
    if wide {
        let rx = left_w;
        let values_h = (body_h * 34 / 100).max(5);
        let watch_h = (body_h * 22 / 100).max(5);
        let stack_h = (body_h * 22 / 100).max(4);
        let threads_h = body_h.saturating_sub(values_h + watch_h + stack_h).max(3);
        let values_r = Rect {
            x: rx,
            y: 1,
            w: right_w,
            h: values_h,
        };
        let watch_r = Rect {
            x: rx,
            y: 1 + values_h,
            w: right_w,
            h: watch_h,
        };
        let stack_r = Rect {
            x: rx,
            y: 1 + values_h + watch_h,
            w: right_w,
            h: stack_h,
        };
        let threads_r = Rect {
            x: rx,
            y: 1 + values_h + watch_h + stack_h,
            w: right_w,
            h: threads_h,
        };

        let v_title = if inner.source_is_ir { "values" } else { "locals" };
        let v_in = screen.frame(values_r, v_title, false);
        ui.regions.values = v_in;
        if let Some(stop) = &stop {
            let frame = &stop.frames[frame_index];
            let operands: Vec<_> = frame
                .unit
                .module()
                .op(frame.op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let previous = inner.previous_stop();
            let prev_frame = previous
                .as_ref()
                .and_then(|p| p.frames.get(frame_index))
                .filter(|p| p.function == frame.function);
            let entries = crate::pretty::frame_locals(frame, !inner.source_is_ir);
            let prev_entries = prev_frame.map(|pf| crate::pretty::frame_locals(pf, !inner.source_is_ir));
            ui.values_scroll = ui
                .values_scroll
                .min(entries.len().saturating_sub(v_in.h));
            for (row, entry) in entries
                .iter()
                .skip(ui.values_scroll)
                .take(v_in.h)
                .enumerate()
            {
                let changed = prev_entries.as_ref().is_some_and(|pe| {
                    pe.iter()
                        .find(|p| p.id == entry.id)
                        .is_some_and(|p| p.value != entry.value)
                });
                let used = operands.contains(&entry.id);
                let text = format!(
                    "{}{} : {} = {}",
                    if used { '▸' } else { ' ' },
                    entry.name,
                    entry.ty_str,
                    entry.formatted
                );
                screen.put(
                    v_in.x,
                    v_in.y + row,
                    v_in.w,
                    &text,
                    if changed {
                        Style::CHANGED
                    } else if used {
                        Style::GOOD
                    } else {
                        Style::PLAIN
                    },
                );
            }
        }

        let w_in = screen.frame(watch_r, "", false);
        let tabs = screen.tabs(watch_r, &["watch", "breakpoints"], ui.watch_tab);
        for (i, r) in tabs.iter().enumerate() {
            ui.hits.push((*r, Hit::WatchTab(i)));
        }
        let mut rows: Vec<(String, Style)> = Vec::new();
        if ui.watch_tab == 0 {
            for wch in &inner.watches {
                rows.push((
                    format!(
                        "w{} {} = {}",
                        wch.id,
                        wch.expr,
                        wch.last
                            .as_ref()
                            .map(|v| format_value(v, None))
                            .unwrap_or("?".into())
                    ),
                    Style::CHANGED,
                ));
            }
            for d in &inner.displays {
                let v = inner
                    .eval(&d.expr)
                    .map(|v| format_value(&v, d.format))
                    .unwrap_or_else(|e| format!("<{e}>"));
                rows.push((format!("{}: {} = {v}", d.id, d.expr), Style::PLAIN));
            }
            if rows.is_empty() {
                rows.push(("watch EXPR  /  display EXPR".into(), Style::DIM));
            }
        } else {
            for b in &inner.breaks {
                let at = match &b.target {
                    crate::engine::Target::Function(f) => format!("@{f}"),
                    crate::engine::Target::Op { function, line, .. } => {
                        format!("@{function}:{line}")
                    }
                    crate::engine::Target::SourceLine { file, line } => {
                        let short = file.rsplit('/').next().unwrap_or(file);
                        format!("{short}:{}", line + 1)
                    }
                };
                rows.push((
                    format!(
                        "{}{} {at}{} ({})",
                        if b.enabled { '●' } else { '○' },
                        b.id,
                        b.cond
                            .as_ref()
                            .map(|c| format!(" if {c}"))
                            .unwrap_or_default(),
                        b.hits
                    ),
                    if b.enabled { Style::BREAK } else { Style::DIM },
                ));
            }
            if rows.is_empty() {
                rows.push(("no breakpoints".into(), Style::DIM));
            }
        }
        for (row, (text, style)) in rows.iter().take(w_in.h).enumerate() {
            screen.put(w_in.x, w_in.y + row, w_in.w, text, *style);
        }

        let s_in = screen.frame(stack_r, "call stack", false);
        if let Some(stop) = &stop {
            for (i, f) in stop.frames.iter().enumerate().take(s_in.h) {
                let y = s_in.y + i;
                let fn_label = if inner.source_is_ir {
                    format!("#{i} @{}", f.function)
                } else {
                    format!("#{i} {}", crate::engine::demangle_function(&f.function))
                };
                screen.put(
                    s_in.x,
                    y,
                    s_in.w,
                    &fn_label,
                    if i == frame_index {
                        Style::CURRENT
                    } else {
                        Style::PLAIN
                    },
                );
                ui.hits.push((
                    Rect {
                        x: s_in.x,
                        y,
                        w: s_in.w,
                        h: 1,
                    },
                    Hit::Frame(i),
                ));
            }
        }

        let t_in = screen.frame(threads_r, "threads", false);
        let mut ordered: Vec<_> = inner.threads.iter().collect();
        ordered.sort_by_key(|(_, t)| t.number);
        for (row, (id, t)) in ordered.into_iter().enumerate().take(t_in.h) {
            let y = t_in.y + row;
            let state = match &t.status {
                Status::Running => "running".to_owned(),
                Status::Stopped { stop, .. } => format!("@{}", stop.frames[0].function),
            };
            let text = format!(
                "{}{} {} {state}",
                if Some(*id) == inner.selected {
                    '*'
                } else {
                    ' '
                },
                t.number,
                if t.name.is_empty() { "-" } else { &t.name }
            );
            let style = if Some(*id) == inner.selected {
                Style::CURRENT
            } else if matches!(t.status, Status::Running) {
                Style::GOOD
            } else {
                Style::PLAIN
            };
            screen.put(t_in.x, y, t_in.w, &text, style);
            ui.hits.push((
                Rect {
                    x: t_in.x,
                    y,
                    w: t_in.w,
                    h: 1,
                },
                Hit::Thread(*id),
            ));
        }
    }

    // the prompt
    let prompt = if ui.mode == InputMode::Command {
        "(dbg) "
    } else {
        "[normal] "
    };
    screen.put(
        0,
        h - 1,
        w,
        &format!("{prompt}{}", ui.ed.text()),
        Style::INPUT,
    );
    let plen = prompt.chars().count();
    if let Some((a, b)) = ui.ed.selection() {
        screen.paint(plen + a, h - 1, b - a, Style::CURSOR);
    }
    ui.hits.push((
        Rect {
            x: plen,
            y: h - 1,
            w: w.saturating_sub(plen),
            h: 1,
        },
        Hit::Prompt,
    ));
    let cursor_x = (plen + ui.ed.cursor).min(w - 1);
    drop(inner);

    let mut out = io::stdout();
    screen.draw(&mut out, &mut ui.front)?;
    // the cursor is shown only at the end, at the prompt, inside the same synchronized update
    if ui.mode == InputMode::Command {
        queue!(out, MoveTo(cursor_x as u16, (h - 1) as u16), Show)?;
    }
    queue!(out, EndSynchronizedUpdate)?;
    out.flush()
}

#[allow(clippy::too_many_arguments)]
fn draw_dark_source_line(
    screen: &mut Screen,
    x: usize,
    y: usize,
    w: usize,
    text: &str,
    spans: &[(usize, usize, crate::pretty::HighlightKind)],
    is_current: bool,
    is_cursor: bool,
    running: bool,
    overlay: Option<&str>,
) {
    if w == 0 {
        return;
    }
    if is_current {
        let style = if running { Style::DIM } else { Style::CURRENT };
        screen.put(x, y, w, text, style);
        let col = text.chars().count();
        if let Some(ov) = overlay
            && col < w
        {
            screen.put(x + col, y, w - col, ov, Style::INLINE_VAL);
        }
        return;
    }

    let bg = if is_cursor {
        Style::CURSOR.bg
    } else {
        Style::PLAIN.bg
    };
    let mut plain = Style::PLAIN;
    plain.bg = bg;
    if is_cursor {
        screen.paint(x, y, w, Style::CURSOR);
    }
    let mut col = 0usize;
    let mut pos = 0usize;
    let len = text.len();
    for &(s, e, kind) in spans {
        let s = s.min(len);
        let e = e.min(len);
        if s >= e || e <= pos {
            continue;
        }
        let s = s.max(pos);
        if s > pos && col < w {
            let gap = &text[pos..s];
            screen.put(x + col, y, w - col, gap, plain);
            col += gap.chars().count();
        }
        if col >= w {
            break;
        }
        let slice = &text[s..e];
        let mut style = match kind {
            crate::pretty::HighlightKind::Plain => Style::PLAIN,
            crate::pretty::HighlightKind::Keyword => Style::SYN_KEYWORD,
            crate::pretty::HighlightKind::Type => Style::SYN_TYPE,
            crate::pretty::HighlightKind::String => Style::SYN_STRING,
            crate::pretty::HighlightKind::Number => Style::SYN_NUMBER,
            crate::pretty::HighlightKind::Comment => Style::DIM,
            crate::pretty::HighlightKind::Attr => Style::SYN_ATTR,
        };
        style.bg = bg;
        screen.put(x + col, y, w - col, slice, style);
        col += slice.chars().count();
        pos = e;
    }
    if pos < len && col < w {
        screen.put(x + col, y, w - col, &text[pos..], plain);
    }
}
