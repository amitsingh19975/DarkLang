//! The debugger without a screen: threads, breakpoints, watchpoints, stepping, and the console. The interpreting threads call [`VmDebugger::check`] and
//! [`VmDebugger::stop`]; the user interface reads and changes the state through [`Engine::lock`] and [`Engine::exec`].
//!
//! Stops are all-stop, as in gdb: when a thread stops, every other thread stops at its next op until the stopped one resumes.

use std::{
    collections::BTreeMap,
    sync::{Arc, Condvar, Mutex, MutexGuard},
};

use dark_lang_dil::{
    parser::ir::ids::OpId,
    vm::{
        Value,
        debug::{Control, Debugger as VmDebugger, Edit, StepEvent, Stop},
    },
};

use crate::expr::{self, Scope};

/// When a thread stops next.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    /// Before every op.
    Step,
    /// Before the next op on a different source line (into calls).
    StepLine {
        from_line: Option<usize>,
        from_depth: usize,
        /// When true, skips entering deeper `std/` frames (e.g. operators/core helpers).
        skip_stdlib: bool,
    },
    /// Before the next op at this call depth or less (over calls).
    Next(usize),
    /// Before the next op on a different source line at this call depth or less (over calls).
    NextLine {
        depth: usize,
        from_line: Option<usize>,
    },
    /// Before the next op in a caller of this depth.
    Finish(usize),
    /// Before the next op that is further on in the function than `(block, pc)` (so a loop's backward branch does not stop it), or the first one
    /// after the function returns to its caller of this depth (`until`).
    Until {
        depth: usize,
        block: usize,
        pc: usize,
    },
    /// Only at breakpoints and watchpoints.
    Run,
}

pub enum Target {
    Function(String),
    Op {
        function: String,
        op: OpId,
        line: usize,
    },
    /// A 0-based line in a front-end source file (`.dk`), matched by exact path or file-name suffix.
    SourceLine {
        file: String,
        line: usize,
    },
}

/// True if `mangled` (e.g. `foo$6064` or `push$1572$19`) matches user-written `want` (`foo` or `foo$6064`).
pub fn function_matches(mangled: &str, want: &str) -> bool {
    if mangled == want {
        return true;
    }
    mangled
        .strip_prefix(want)
        .is_some_and(|rest| rest.starts_with('$'))
}

/// True if a full file path `actual` matches a user-written breakpoint file pattern `want`
/// (exact match, or trailing path component match like `"main.dk"` matching `"/a/b/main.dk"`).
pub fn file_matches(actual: &str, want: &str) -> bool {
    if actual == want {
        return true;
    }
    actual
        .strip_suffix(want)
        .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('/') || prefix.ends_with('\\'))
}

/// Demangles a front-end symbol name (`main$6066` -> `main`) for human-friendly display.
pub fn demangle_function(name: &str) -> &str {
    name.split('$').next().filter(|s| !s.is_empty()).unwrap_or(name)
}

/// True if `path` points to a Dark standard library module (`std/...` or `.../stdlib/std/...`).
pub fn is_stdlib_file(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    norm.starts_with("std/")
        || norm.starts_with("core/")
        || norm.contains("/stdlib/std/")
        || norm.contains("/std/core/")
}

pub struct Breakpoint {
    pub id: usize,
    pub target: Target,
    pub enabled: bool,
    pub temp: bool,
    pub cond: Option<String>,
    pub hits: u32,
    /// Hits to let go by before stopping (`ignore N COUNT`).
    pub ignore: u32,
}

pub struct Watch {
    pub id: usize,
    pub expr: String,
    /// The function whose values the expression reads (empty: it reads only memory, so it is checked everywhere).
    pub function: String,
    /// The call depth of the frame the expression belongs to (0: it reads only memory, so it is checked everywhere).
    pub depth: usize,
    pub last: Option<Value>,
    pub hits: u32,
    /// A range of memory watched as bytes: the address and what it held last (`watch range ADDR LEN`).
    pub range: Option<(usize, Vec<u8>)>,
}

pub struct Display {
    pub id: usize,
    pub expr: String,
    pub format: Option<char>,
}

pub enum Status {
    Running,
    Stopped {
        stop: Arc<Stop>,
        reason: String,
        previous: Option<Arc<Stop>>,
    },
}

pub struct ThreadInfo {
    pub number: usize,
    pub name: String,
    pub status: Status,
    pub mode: Mode,
    resume: Option<(Vec<Edit>, Mode)>,
    pub reason: Option<String>,
    /// The resume count when this thread was asked to join a stop (a resume since then means there is nothing to join).
    join_epoch: u64,
    last: Option<Arc<Stop>>,
    /// Most recent front-end `(file, line)` observed on this thread, so `Target::SourceLine` fires once per line entry.
    last_src_loc: Option<(String, usize)>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Input,
    Output,
    Error,
    Event,
}

pub struct Inner {
    pub threads: BTreeMap<u64, ThreadInfo>,
    /// The VM that runs the program, for what only it knows (`info heap`).
    pub vm: Option<dark_lang_dil::vm::Vm>,
    /// The thread everything is stopped for.
    pub stopped: Option<u64>,
    pub breaks: Vec<Breakpoint>,
    pub watches: Vec<Watch>,
    pub displays: Vec<Display>,
    next_id: usize,
    pub history: Vec<Value>,
    /// The thread and frame the user looks at.
    pub selected: Option<u64>,
    pub frame: usize,
    pub exited: Option<String>,
    pub quit: bool,
    pub console: Vec<(String, Kind)>,
    /// Changes whenever something the screen shows changed.
    pub version: u64,
    /// The memory the Memory tab shows: address and length.
    pub memory: Option<(usize, usize)>,
    /// What the code pane shows (set by the `view` command).
    pub view: crate::view::View,
    /// The stages of native code to look at, if the program has a JIT.
    pub native: Option<Arc<dyn crate::view::NativeViews>>,
    /// The program is IR text (a `.dil` file): its source and its IR are the same thing.
    pub source_is_ir: bool,
    /// Compares the VM and the JIT (`diff`), if the program can be.
    pub differ: Option<Arc<dyn crate::view::Differ>>,
    /// Calls a function of the program (`call`).
    pub caller: Option<Arc<dyn crate::view::Caller>>,
    /// A `call` the console asked for and the interface has not started yet.
    pub call_request: Option<(String, Vec<Value>)>,
    /// Threads that run for the console (a `call`): the debugger never stops them.
    pub silent: std::collections::HashSet<u64>,
    /// A `diff` the console asked for (ulps) and the interface has not started yet.
    pub diff_request: Option<(u64, Vec<String>)>,
    /// The program has been resumed at least once (what `diff` counts occurrences from).
    pub started: bool,
    /// Asks the interface to show a bottom tab (0 console, 1 memory).
    pub want_tab: Option<usize>,
    /// A line number of the code pane to scroll to.
    pub want_line: Option<usize>,
    /// How many times the program has stopped for the user.
    pub stops: u64,
    edits: Vec<(u64, Edit)>,
    /// How many times the program has been resumed.
    epoch: u64,
    /// The last stop that was shown (kept on screen while the program runs).
    pub last_stop: Option<Arc<Stop>>,
    first: bool,
}

impl Inner {
    pub fn say(&mut self, text: impl Into<String>) {
        for line in text.into().lines() {
            self.console.push((line.to_owned(), Kind::Output));
        }
        self.version += 1;
    }

    pub fn err(&mut self, text: impl Into<String>) {
        self.console.push((text.into(), Kind::Error));
        self.version += 1;
    }

    pub fn event(&mut self, text: impl Into<String>) {
        self.console.push((text.into(), Kind::Event));
        self.version += 1;
    }

    pub fn new_id(&mut self) -> usize {
        self.next_id += 1;
        self.next_id
    }

    /// The stop of the selected thread.
    pub fn selected_stop(&self) -> Option<Arc<Stop>> {
        match &self.threads.get(&self.selected?)?.status {
            Status::Stopped { stop, .. } => Some(stop.clone()),
            Status::Running => None,
        }
    }

    pub fn previous_stop(&self) -> Option<Arc<Stop>> {
        match &self.threads.get(&self.selected?)?.status {
            Status::Stopped { previous, .. } => previous.clone(),
            Status::Running => None,
        }
    }

    /// Goes on: the selected thread runs in `mode` (a step, a next, a finish, or free), every other thread runs free. Edits made while stopped are
    /// applied to the frames they were made in.
    pub fn resume(&mut self, mode: Mode) -> Result<(), String> {
        if self.exited.is_some() {
            return Err("the program has exited".into());
        }
        if self.stopped.is_none() {
            return Err("the program is running".into());
        }
        let is_stopped = |inner: &Inner, t: u64| {
            inner
                .threads
                .get(&t)
                .is_some_and(|t| matches!(t.status, Status::Stopped { .. }))
        };
        let chosen = match self.selected.filter(|t| is_stopped(self, *t)) {
            Some(t) => t,
            // the selected thread runs (in native code, say): everything can still go on, but it cannot be stepped
            None if mode == Mode::Run => self
                .stopped
                .filter(|t| is_stopped(self, *t))
                .ok_or("the program is running")?,
            None => {
                let number = self
                    .selected
                    .and_then(|t| self.threads.get(&t))
                    .map(|t| t.number);
                return Err(match number {
                    Some(n) => format!(
                        "thread {n} is running and cannot be stepped (select a stopped thread with `thread N`)"
                    ),
                    None => "no thread is selected".to_owned(),
                });
            }
        };
        let mut edits: std::collections::HashMap<u64, Vec<Edit>> = std::collections::HashMap::new();
        for (thread, edit) in std::mem::take(&mut self.edits) {
            edits.entry(thread).or_default().push(edit);
        }
        self.epoch += 1;
        self.started = true;
        self.stopped = None;
        for (id, t) in self.threads.iter_mut() {
            if matches!(t.status, Status::Stopped { .. }) {
                t.resume = Some((
                    edits.remove(id).unwrap_or_default(),
                    if *id == chosen { mode } else { Mode::Run },
                ));
            }
        }
        self.version += 1;
        Ok(())
    }

    /// A value of the selected frame changes when the program goes on.
    pub fn queue_edit(&mut self, edit: Edit) {
        // the screen shows the new value at once
        if let Some(stop) = self.selected_stop() {
            let mut stop = (*stop).clone();
            if let Some(frame) = stop.frames.get_mut(edit.frame) {
                if let Some(slot) = frame.values.iter_mut().find(|(v, _)| *v == edit.value) {
                    slot.1 = edit.to.clone();
                }
            }
            if let Some(Status::Stopped { stop: shown, .. }) = self
                .selected
                .and_then(|t| self.threads.get_mut(&t))
                .map(|t| &mut t.status)
            {
                *shown = Arc::new(stop);
            }
        }
        if let Some(thread) = self.selected {
            self.edits.push((thread, edit));
        }
        self.version += 1;
    }

    /// Asks every thread to stop at its next op.
    pub fn interrupt(&mut self) {
        for t in self.threads.values_mut() {
            if matches!(t.status, Status::Running) {
                t.mode = Mode::Step;
            }
        }
        self.version += 1;
    }

    pub fn scope_value(&self, name: &str) -> Option<Value> {
        let stop = self.selected_stop()?;
        let frame = stop.frames.get(self.frame)?;
        if !self.source_is_ir {
            if let Some((val, _)) = crate::pretty::lookup_dark(frame, name) {
                return Some(val);
            }
        }
        frame.named(name).cloned()
    }

    /// Evaluates an expression in the selected frame.
    pub fn eval(&self, text: &str) -> Result<Value, String> {
        let lookup = |n: &str| self.scope_value(n);
        expr::eval(
            text,
            &Scope {
                lookup: &lookup,
                history: &self.history,
            },
        )
    }
}

pub struct Engine {
    inner: Mutex<Inner>,
    cv: Condvar,
}

impl Engine {
    pub fn new() -> Engine {
        Engine {
            inner: Mutex::new(Inner {
                threads: BTreeMap::new(),
                vm: None,
                stopped: None,
                breaks: Vec::new(),
                watches: Vec::new(),
                displays: Vec::new(),
                next_id: 0,
                history: Vec::new(),
                selected: None,
                frame: 0,
                exited: None,
                quit: false,
                console: vec![("dark-dbg: type `help` for the commands".into(), Kind::Event)],
                version: 1,
                memory: None,
                view: crate::view::View::Ir,
                native: None,
                source_is_ir: true,
                differ: None,
                caller: None,
                call_request: None,
                silent: Default::default(),
                diff_request: None,
                started: false,
                want_tab: None,
                want_line: None,
                stops: 0,
                edits: Vec::new(),
                epoch: 0,
                last_stop: None,
                first: true,
            }),
            cv: Condvar::new(),
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().expect("not poisoned")
    }

    /// Runs a console command.
    pub fn exec(&self, line: &str) {
        let mut inner = self.lock();
        inner.console.push((format!("(dbg) {line}"), Kind::Input));
        crate::command::execute(&mut inner, line);
        inner.version += 1;
        drop(inner);
        self.cv.notify_all();
    }

    /// Runs `f` on the state and wakes the stopped threads.
    pub fn with(&self, f: impl FnOnce(&mut Inner)) {
        let mut inner = self.lock();
        f(&mut inner);
        inner.version += 1;
        drop(inner);
        self.cv.notify_all();
    }

    pub fn program_exited(&self, how: String) {
        self.with(|i| {
            i.exited = Some(how.clone());
            i.event(format!("program exited: {how}"));
        });
    }

    pub fn quit(&self) {
        self.with(|i| i.quit = true);
    }
}

fn register(inner: &mut Inner, me: u64) {
    if inner.threads.contains_key(&me) {
        return;
    }
    let number = inner.threads.len() + 1;
    let name = std::thread::current().name().unwrap_or("").to_owned();
    // the first thread stops at its first op; threads that start later run until something stops them, unless a thread is being stepped: the threads a loop
    // starts while the user steps into it stop at their first op too, so they can be looked at (the stepped thread waits for them in the loop)
    let stepping = inner
        .threads
        .values()
        .any(|t| matches!(t.status, Status::Running) && !matches!(t.mode, Mode::Run));
    let mode = if inner.first || stepping { Mode::Step } else { Mode::Run };
    inner.first = false;
    inner.threads.insert(
        me,
        ThreadInfo {
            number,
            name,
            status: Status::Running,
            mode,
            resume: None,
            reason: None,
            join_epoch: 0,
            last: None,
            last_src_loc: None,
        },
    );
    inner.event(format!("thread {number} started"));
}

pub struct Hook(pub Arc<Engine>);

impl VmDebugger for Hook {
    fn check(&self, event: &StepEvent<'_>) -> bool {
        let mut inner = self.0.lock();
        if inner.quit {
            return true;
        }
        let me = event.thread;
        if inner.silent.contains(&me) {
            return false;
        }
        register(&mut inner, me);
        if inner.stopped.is_some_and(|owner| owner != me) {
            let epoch = inner.epoch;
            inner.threads.get_mut(&me).expect("registered").join_epoch = epoch;
            return true;
        }
        let mut reason: Option<String> = None;

        // watchpoints: a changed value stops before the op after the change
        let mut i = 0;
        while i < inner.watches.len() {
            let w = &inner.watches[i];
            // a watch on the values of a frame ends with the frame
            if w.depth > 0 && event.depth < w.depth {
                let gone = inner.watches.remove(i);
                inner.event(format!(
                    "watchpoint {} deleted: the frame of `{}` returned",
                    gone.id, gone.expr
                ));
                continue;
            }
            let skip = w.depth > 0 && (w.function != event.function || w.depth != event.depth);
            i += 1;
            if skip {
                continue;
            }
            let i = i - 1;
            if let Some((addr, last)) = inner.watches[i].range.clone() {
                if let Ok(now) = crate::memory::read(addr, last.len()) {
                    if now != last {
                        let w = &mut inner.watches[i];
                        w.hits += 1;
                        let show = |b: &[u8]| {
                            b.iter()
                                .take(16)
                                .map(|x| format!("{x:02x}"))
                                .collect::<Vec<_>>()
                                .join(" ")
                                + if b.len() > 16 { " ..." } else { "" }
                        };
                        let first = now.iter().zip(&last).position(|(a, b)| a != b).unwrap_or(0);
                        reason = Some(format!(
                            "watchpoint {}: {} changed (first byte {:#x}): {}  ->  {}",
                            w.id,
                            w.expr,
                            addr + first,
                            show(&last),
                            show(&now)
                        ));
                        w.range = Some((addr, now));
                    }
                }
                continue;
            }
            let w = &inner.watches[i];
            let now = {
                let lookup = |n: &str| event.regs.named(n);
                expr::eval(
                    &w.expr,
                    &Scope {
                        lookup: &lookup,
                        history: &inner.history,
                    },
                )
                .ok()
            };
            let w = &mut inner.watches[i];
            if w.last.is_none() {
                w.last = now.clone();
            } else if now != w.last && now.is_some() {
                let old = w.last.replace(now.clone().expect("checked"));
                w.hits += 1;
                reason = Some(format!(
                    "watchpoint {}: {}  old = {}  new = {}",
                    w.id,
                    w.expr,
                    old.map(|v| crate::command::format_value(&v, None))
                        .unwrap_or_default(),
                    crate::command::format_value(&now.expect("checked"), None)
                ));
            }
        }

        // programmatic `breakpoint()` (`llvm.intr.debugtrap`)
        if reason.is_none()
            && event
                .unit
                .module()
                .get_string(event.unit.module().op(event.op).name)
                == "llvm.intr.debugtrap"
        {
            reason = Some(format!("breakpoint (debugtrap) in @{}", event.function));
        }

        // breakpoints
        let cur_src_loc = event.unit.source_file_and_line(event.op);
        let entered_new_src_line = cur_src_loc.is_some()
            && cur_src_loc != inner.threads[&me].last_src_loc;
        if let Some(t) = inner.threads.get_mut(&me) {
            t.last_src_loc = cur_src_loc.clone();
        }
        if reason.is_none() {
            let mut hit = None;
            for (i, b) in inner.breaks.iter().enumerate() {
                if !b.enabled {
                    continue;
                }
                let here = match &b.target {
                    Target::Function(f) => {
                        event.block == 0 && event.pc == 0 && function_matches(event.function, f)
                    }
                    Target::Op { function, op, .. } => {
                        *op == event.op && function == event.function
                    }
                    Target::SourceLine { file, line } => {
                        entered_new_src_line
                            && cur_src_loc
                                .as_ref()
                                .is_some_and(|(cf, cl)| *cl == *line && file_matches(cf, file))
                    }
                };
                if here {
                    hit = Some(i);
                    break;
                }
            }
            if let Some(i) = hit {
                let cond = inner.breaks[i].cond.clone();
                // a condition that cannot be evaluated stops the program, and says why
                let (ok, problem) = match cond {
                    None => (true, None),
                    Some(c) => {
                        let lookup = |n: &str| event.regs.named(n);
                        match expr::eval(
                            &c,
                            &Scope {
                                lookup: &lookup,
                                history: &inner.history,
                            },
                        )
                        .and_then(|v| expr::truthy(&v))
                        {
                            Ok(t) => (t, None),
                            Err(e) => (true, Some(e)),
                        }
                    }
                };
                if ok && inner.breaks[i].ignore > 0 {
                    // a hit that is let go by
                    inner.breaks[i].ignore -= 1;
                } else if ok {
                    let b = &mut inner.breaks[i];
                    b.hits += 1;
                    reason = Some(match problem {
                        None => format!("breakpoint {} in @{}", b.id, event.function),
                        Some(e) => format!(
                            "breakpoint {} in @{}: the condition failed: {e}",
                            b.id, event.function
                        ),
                    });
                    if b.temp {
                        inner.breaks.remove(i);
                    }
                }
            }
        }

        if reason.is_none() {
            let mode = inner.threads[&me].mode;
            let cur_line = cur_src_loc.as_ref().map(|(_, l)| *l);
            let stop = match mode {
                Mode::Step => true,
                Mode::StepLine {
                    from_line,
                    from_depth,
                    skip_stdlib,
                } => {
                    let in_stdlib = skip_stdlib
                        && cur_src_loc
                            .as_ref()
                            .is_some_and(|(f, _)| is_stdlib_file(f));
                    if in_stdlib && event.depth > from_depth {
                        false
                    } else {
                        event.depth != from_depth
                            || (cur_line.is_some() && cur_line != from_line)
                    }
                }
                Mode::Next(depth) => event.depth <= depth,
                Mode::NextLine { depth, from_line } => {
                    event.depth < depth
                        || (event.depth == depth && cur_line.is_some() && cur_line != from_line)
                }
                Mode::Until { depth, block, pc } => {
                    event.depth < depth
                        || (event.depth == depth && (event.block, event.pc) > (block, pc))
                }
                Mode::Finish(depth) => event.depth < depth,
                Mode::Run => false,
            };
            if stop {
                reason = Some(
                    if matches!(mode, Mode::Step | Mode::StepLine { .. })
                        && inner.threads[&me].reason.is_none()
                    {
                        "step".into()
                    } else {
                        "stepped".into()
                    },
                );
            }
        }
        match reason {
            Some(r) => {
                inner.threads.get_mut(&me).expect("registered").reason = Some(r);
                true
            }
            None => false,
        }
    }

    fn fault(&self, stop: &Stop, message: &str) {
        // the stop is the usual one, with the failure as its reason; the error goes on when the user lets the program go
        {
            let mut g = self.0.lock();
            register(&mut g, stop.thread);
            if let Some(t) = g.threads.get_mut(&stop.thread) {
                t.reason = Some(format!("error: {}", message.lines().next().unwrap_or("")));
            }
        }
        let _ = self.stop(stop);
    }

    fn fault_report(
        &self,
        stop: &Stop,
        message: &str,
        report: Option<&dark_lang_dil::vm::panic::PanicReport>,
    ) {
        let Some(report) = report else {
            return self.fault(stop, message);
        };
        // a panic: the report (the message and the source it marks) goes to the console, and the stop says so
        {
            let mut g = self.0.lock();
            g.say(report.render());
            register(&mut g, stop.thread);
            if let Some(t) = g.threads.get_mut(&stop.thread) {
                t.reason = Some(format!("panic: {}", message.lines().next().unwrap_or("")));
            }
        }
        let _ = self.stop(stop);
    }

    fn stop(&self, stop: &Stop) -> Control {
        let me = stop.thread;
        let engine = &self.0;
        let mut g = engine.lock();
        register(&mut g, me);
        let is_owner = match g.stopped {
            None => {
                g.stopped = Some(me);
                true
            }
            Some(owner) => owner == me,
        };
        // asked to join a stop that has been resumed since: nothing to wait for
        if !is_owner && g.threads[&me].join_epoch != g.epoch {
            return if g.quit {
                Control::Abort("stopped by the debugger".into())
            } else {
                Control::Resume(Vec::new())
            };
        }
        let reason = g
            .threads
            .get_mut(&me)
            .and_then(|t| t.reason.take())
            .unwrap_or_else(|| {
                if is_owner {
                    "paused".into()
                } else {
                    "stopped with the others".into()
                }
            });
        let shown = Arc::new(stop.clone());
        let t = g.threads.get_mut(&me).expect("registered");
        if t.name.is_empty() {
            t.name = stop.thread_name.clone().unwrap_or_default();
        }
        let previous = t.last.replace(shown.clone());
        t.status = Status::Stopped {
            stop: shown.clone(),
            reason: reason.clone(),
            previous,
        };
        t.resume = None;
        let number = t.number;
        if is_owner {
            g.selected = Some(me);
            g.frame = 0;
            g.stops += 1;
            g.last_stop = Some(shown);
            g.event(format!("thread {number}: {reason}"));
            g.want_line = None;
        }
        g.version += 1;
        engine.cv.notify_all();
        loop {
            if g.quit {
                return Control::Abort("stopped by the debugger".into());
            }
            if let Some((edits, mode)) = g.threads.get_mut(&me).and_then(|t| t.resume.take()) {
                let t = g.threads.get_mut(&me).expect("registered");
                t.mode = mode;
                t.status = Status::Running;
                g.version += 1;
                engine.cv.notify_all();
                return Control::Resume(edits);
            }
            g = engine.cv.wait(g).expect("not poisoned");
        }
    }
}

/// Runs `function(args)` of the program on a thread of its own and writes the result to the console. The debugger never stops that thread, so the
/// call completes while the program stays stopped.
pub(crate) fn spawn_call(engine: Arc<Engine>, function: String, args: Vec<Value>) {
    std::thread::spawn(move || {
        let me = dark_lang_dil::vm::debug::thread_key();
        let caller = engine.lock().caller.clone();
        engine.with(|inner| {
            inner.silent.insert(me);
        });
        let result = match caller {
            Some(c) => c.call(&function, &args),
            None => Err("this session cannot call functions".into()),
        };
        engine.with(|inner| {
            inner.silent.remove(&me);
            match result {
                Ok(value) => {
                    inner.history.push(value.clone());
                    let n = inner.history.len();
                    inner.say(format!(
                        "${n} = {}   (from {function})",
                        crate::command::format_value(&value, None)
                    ));
                }
                Err(e) => inner.err(format!("call {function}: {e}")),
            }
        });
    });
}
