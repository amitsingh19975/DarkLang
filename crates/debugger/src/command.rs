//! The console: gdb-like commands. Each takes the engine state and writes its answer to the console.

use dark_lang_dil::vm::{Value, debug::Edit};

use crate::{
    engine::{Breakpoint, Display, Inner, Mode, Status, Target, Watch},
    expr::{self, Scope},
    memory,
    view::View,
};

/// The commands, with their shortest forms.
pub const COMMANDS: &[(&str, &str, &str)] = &[
    (
        "break",
        "b",
        "break [FUNCTION | LINE] [if COND]   stop at a function, a line of the code pane, or here",
    ),
    (
        "tbreak",
        "tb",
        "tbreak ...   a breakpoint that is deleted when hit",
    ),
    (
        "delete",
        "d",
        "delete [N | display N]   remove breakpoints/watchpoints (all when no number)",
    ),
    ("disable", "dis", "disable N"),
    ("enable", "en", "enable N"),
    (
        "ignore",
        "ig",
        "ignore N COUNT   let the next COUNT hits of breakpoint N go by",
    ),
    (
        "diff",
        "df",
        "diff [ulps N] [ignore a,b]   run the program in the VM and in the JIT and set a breakpoint where they first differ (ignore: values not compared)",
    ),
    (
        "watch",
        "w",
        "watch EXPR | watch range ADDR LEN   stop when the value of EXPR changes (%x, %a + %b, *(i32*)%p), or when any byte of a range of memory does",
    ),
    (
        "display",
        "disp",
        "display[/F] EXPR   show EXPR in the watch pane at every stop",
    ),
    ("undisplay", "undisp", "undisplay N"),
    (
        "continue",
        "c",
        "continue   run until a breakpoint or watchpoint",
    ),
    ("step", "s", "step [all]   run one source line (skips stdlib; 'step all' enters stdlib)"),
    ("stepi", "si", "stepi  run one IR op, into calls"),
    ("next", "n", "next   run one source line (or one op in IR view), over calls"),
    ("nexti", "ni", "nexti  run one IR op, over calls"),
    (
        "finish",
        "fin",
        "finish   run until the current function returns",
    ),
    (
        "until",
        "u",
        "until [LINE]   run until a line of the function further on (without LINE: until the loop is left, like next but never going back)",
    ),
    (
        "advance",
        "adv",
        "advance LINE   run until that line of the code pane",
    ),
    (
        "call",
        "ca",
        "call FUNCTION(ARGS)   call a function of the program now (on a thread of its own; the program stays stopped)",
    ),
    (
        "interrupt",
        "int",
        "interrupt   stop every thread at its next op (also Ctrl-C)",
    ),
    (
        "backtrace",
        "bt",
        "backtrace   the call stack of the selected thread",
    ),
    ("frame", "f", "frame [N]   select a frame"),
    ("up", "up", "up   the caller's frame"),
    ("down", "dn", "down   the callee's frame"),
    (
        "thread",
        "t",
        "thread [N] | thread apply all|N... COMMAND   select a thread, or run a command for each thread",
    ),
    (
        "info",
        "i",
        "info break|threads|locals|frame|watch|display|heap [blocks [N] | bad]",
    ),
    ("print", "p", "print[/F] EXPR   evaluate (F: x d u o t c f)"),
    (
        "output",
        "out",
        "output EXPR   like print without the history",
    ),
    ("ptype", "pt", "ptype %x   the IR type of a value"),
    (
        "x",
        "x",
        "x/NFU ADDR   examine memory (N count, F x d u o t c f s, U b h w g)",
    ),
    (
        "set",
        "set",
        "set var %x = EXPR | set *(T*)ADDR = EXPR | set view ...",
    ),
    (
        "view",
        "v",
        "view ir|source|both|STAGE   (STAGE: mlir, llvm-ir, optimized, asm... when the program has a JIT)",
    ),
    (
        "disassemble",
        "dis",
        "disassemble   the IR of the selected function",
    ),
    ("list", "l", "list [LINE]   scroll the code pane"),
    ("help", "h", "help"),
    ("quit", "q", "quit   stop the program and leave"),
];

pub fn execute(inner: &mut Inner, line: &str) {
    let line = line.trim();
    if line.is_empty() {
        return;
    }
    let (head, rest) = line
        .split_once(char::is_whitespace)
        .map(|(a, b)| (a, b.trim()))
        .unwrap_or((line, ""));
    let (word, fmt) = head
        .split_once('/')
        .map(|(a, b)| (a, Some(b)))
        .unwrap_or((head, None));
    let Some(name) = resolve(word) else {
        inner.err(format!("unknown command `{word}` (try `help`)"));
        return;
    };
    let result = run(inner, name, fmt, rest);
    if let Err(e) = result {
        inner.err(e);
    }
}

fn resolve(word: &str) -> Option<&'static str> {
    if let Some(&(name, ..)) = COMMANDS
        .iter()
        .find(|(name, alias, _)| *name == word || *alias == word)
    {
        return Some(name);
    }
    let mut candidates = COMMANDS.iter().filter(|(name, ..)| name.starts_with(word));
    match (candidates.next(), candidates.next()) {
        (Some(&(name, ..)), None) => Some(name),
        _ => None,
    }
}

/// The commands that start with `prefix` (for completion).
pub fn complete(prefix: &str) -> Vec<&'static str> {
    COMMANDS
        .iter()
        .filter(|(name, ..)| name.starts_with(prefix))
        .map(|(n, ..)| *n)
        .collect()
}

fn run(inner: &mut Inner, name: &str, fmt: Option<&str>, rest: &str) -> Result<(), String> {
    match name {
        "help" => {
            for (_, _, help) in COMMANDS {
                inner.say(format!("  {help}"));
            }
            inner.say("keys: F5 continue  F10 next  F11 step  F9 breakpoint on the cursor line  Ctrl-C interrupt  Esc normal mode (s n f c b v j k)  mouse: click gutter = breakpoint");
        }
        "quit" => inner.quit = true,
        "continue" => inner.resume(Mode::Run)?,
        "step" => {
            if !inner.source_is_ir && inner.view == crate::view::View::Source {
                let stop = need_stop(inner)?;
                let f = &stop.frames[inner.frame.min(stop.frames.len() - 1)];
                let from_line = f.unit.source_line(f.op);
                let from_depth = stop.frames.len() - inner.frame.min(stop.frames.len() - 1);
                let skip_stdlib = !rest.trim().eq_ignore_ascii_case("all");
                inner.resume(Mode::StepLine {
                    from_line,
                    from_depth,
                    skip_stdlib,
                })?
            } else {
                inner.resume(Mode::Step)?
            }
        }
        "stepi" => inner.resume(Mode::Step)?,
        "next" => {
            let depth = depth(inner)?;
            if !inner.source_is_ir && inner.view == crate::view::View::Source {
                let stop = need_stop(inner)?;
                let f = &stop.frames[inner.frame.min(stop.frames.len() - 1)];
                let from_line = f.unit.source_line(f.op);
                inner.resume(Mode::NextLine { depth, from_line })?
            } else {
                inner.resume(Mode::Next(depth))?
            }
        }
        "nexti" => {
            let depth = depth(inner)?;
            inner.resume(Mode::Next(depth))?
        }
        "finish" => {
            let depth = depth(inner)?;
            if depth == 1 {
                return Err(
                    "finish is not meaningful in the outermost frame (nothing is running above it)"
                        .into(),
                );
            }
            inner.resume(Mode::Finish(depth))?
        }
        "interrupt" => inner.interrupt(),
        "until" | "advance" => {
            if rest.is_empty() && name == "advance" {
                return Err("advance LINE".into());
            }
            if rest.is_empty() {
                // the position of the current op in its function, in the order the VM runs blocks and ops
                let stop = need_stop(inner)?;
                let frame = &stop.frames[inner.frame.min(stop.frames.len() - 1)];
                let (mut block, mut pc) = (0usize, 0usize);
                let mut blocks = 0usize;
                for line in frame.unit.listing(frame.func) {
                    if line.body {
                        continue;
                    }
                    if line.op.is_none() {
                        blocks += 1;
                        block = blocks - 1;
                        pc = 0;
                        continue;
                    }
                    if line.op == Some(frame.op) {
                        break;
                    }
                    pc += 1;
                }
                let depth = stop.frames.len() - inner.frame.min(stop.frames.len() - 1);
                inner.resume(Mode::Until { depth, block, pc })?;
            } else {
                // a temporary breakpoint at the line, then go
                let line: usize = rest.parse().map_err(|_| "a line number of the code pane")?;
                let stop = need_stop(inner)?;
                let f = &stop.frames[inner.frame.min(stop.frames.len() - 1)];
                let listing = f.unit.listing(f.func);
                let op = listing
                    .get(line)
                    .and_then(|l| l.op)
                    .ok_or("that line is not an op")?;
                let id = inner.new_id();
                inner.breaks.push(Breakpoint {
                    id,
                    target: Target::Op {
                        function: f.function.clone(),
                        op,
                        line,
                    },
                    enabled: true,
                    temp: true,
                    cond: None,
                    hits: 0,
                    ignore: 0,
                });
                inner.resume(Mode::Run)?;
            }
        }
        "call" => {
            if inner.caller.is_none() {
                return Err("this session cannot call functions".into());
            }
            if inner.call_request.is_some() {
                return Err("a call is already running".into());
            }
            let text = rest.trim();
            let (function, arg_text) = match text.split_once('(') {
                Some((f, a)) => (f.trim(), a.trim_end().trim_end_matches(')')),
                None => text
                    .split_once(char::is_whitespace)
                    .map(|(f, a)| (f, a.trim()))
                    .unwrap_or((text, "")),
            };
            if function.is_empty() {
                return Err("call FUNCTION(ARGS)".into());
            }
            // the arguments are expressions separated by commas that are not inside parentheses
            let (mut parts, mut depth, mut current) = (Vec::new(), 0i32, String::new());
            for c in arg_text.chars() {
                match c {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    ',' if depth == 0 => {
                        parts.push(std::mem::take(&mut current));
                        continue;
                    }
                    _ => {}
                }
                current.push(c);
            }
            if !current.trim().is_empty() || !parts.is_empty() {
                parts.push(current);
            }
            let mut values = Vec::new();
            for p in &parts {
                values.push(inner.eval(p.trim())?);
            }
            let shown: Vec<String> = values.iter().map(|v| format_value(v, None)).collect();
            inner.say(format!("calling {function}({})...", shown.join(", ")));
            inner.call_request = Some((function.trim_start_matches('@').to_owned(), values));
        }
        "ignore" => {
            let (n, count) = rest
                .split_once(char::is_whitespace)
                .ok_or("ignore N COUNT")?;
            let (n, count): (usize, u32) = (
                n.parse().map_err(|_| "a breakpoint number")?,
                count.trim().parse().map_err(|_| "a count")?,
            );
            let b = inner
                .breaks
                .iter_mut()
                .find(|b| b.id == n)
                .ok_or("no such breakpoint")?;
            b.ignore = count;
            inner.say(format!(
                "breakpoint {n} will let the next {count} hits go by"
            ));
        }
        "diff" => {
            if inner.differ.is_none() {
                return Err("this program cannot be compared: there is no JIT to compare with (dark-dbg with the `jit` feature)".into());
            }
            let (mut ulps, mut ignore) = (0u64, Vec::new());
            let mut words = rest.split_whitespace();
            while let Some(word) = words.next() {
                match word {
                    "ulps" => {
                        ulps = words
                            .next()
                            .and_then(|n| n.parse().ok())
                            .ok_or("diff [ulps N] [ignore a,b]")?
                    }
                    "ignore" => ignore.extend(
                        words
                            .next()
                            .ok_or("diff [ulps N] [ignore a,b]")?
                            .split(',')
                            .map(|n| n.trim_start_matches('%').to_owned()),
                    ),
                    n if n.parse::<u64>().is_ok() => ulps = n.parse().unwrap_or(0),
                    _ => return Err("diff [ulps N] [ignore a,b]".into()),
                }
            }
            if inner.diff_request.is_some() {
                return Err("a diff is already running".into());
            }
            inner.diff_request = Some((ulps, ignore));
            inner.say("comparing the VM and the JIT: the program runs twice, apart from this session; the result comes in a moment");
            if inner.started {
                inner.say("note: this program has already run: the breakpoint counts the occurrences from the start, so it is exact only if the value was not computed yet");
            }
        }
        "backtrace" => {
            let stop = need_stop(inner)?;
            // a recursion is one line until something changes (the frame numbers still count every frame, and the selected one is always shown)
            let mut hidden = 0;
            for (i, f) in stop.frames.iter().enumerate() {
                let same = i > 0
                    && i != inner.frame
                    && stop.frames[i - 1].function == f.function
                    && stop.frames[i - 1].op == f.op
                    && stop.frames[i - 1].func == f.func;
                if same {
                    hidden += 1;
                    continue;
                }
                if hidden > 0 {
                    inner.say(format!(
                        "      ... {hidden} more frame{} like it",
                        if hidden == 1 { "" } else { "s" }
                    ));
                    hidden = 0;
                }
                // the front end's source when the op has a place there (its file, line and the line), else the IR op
                let op = match f.unit.located(f.func, f.op) {
                    Some(p) if p.file != f.unit.name() => {
                        format!("{}:{}:{}  {}", p.file, p.line + 1, p.col + 1, p.text.trim())
                    }
                    _ => op_text(f.unit.clone(), f.op),
                };
                inner.say(format!(
                    "{}#{i}  @{}  {op}",
                    if i == inner.frame { "*" } else { " " },
                    f.function
                ));
            }
            if hidden > 0 {
                inner.say(format!(
                    "      ... {hidden} more frame{} like it",
                    if hidden == 1 { "" } else { "s" }
                ));
            }
        }
        "frame" | "up" | "down" => {
            let stop = need_stop(inner)?;
            let last = stop.frames.len() - 1;
            inner.frame = match name {
                "up" => (inner.frame + 1).min(last),
                "down" => inner.frame.saturating_sub(1),
                _ if rest.is_empty() => inner.frame,
                _ => rest
                    .parse::<usize>()
                    .map_err(|_| "a frame number")?
                    .min(last),
            };
            inner.want_line = None;
            let f = &stop.frames[inner.frame];
            inner.say(format!(
                "#{}  @{}  {}",
                inner.frame,
                f.function,
                op_text(f.unit.clone(), f.op)
            ));
        }
        "thread" if rest.starts_with("apply") => {
            // `thread apply all CMD` / `thread apply 1 3 CMD`: the command runs with each of those threads selected
            let words: Vec<&str> = rest["apply".len()..].split_whitespace().collect();
            let numbers: Vec<usize> = words.iter().map_while(|w| w.parse().ok()).collect();
            let (which, command_at) = if words.first() == Some(&"all") {
                (None, 1)
            } else {
                (Some(numbers.clone()), numbers.len())
            };
            if words.len() <= command_at {
                return Err("thread apply all|N... COMMAND".into());
            }
            let command = words[command_at..].join(" ");
            let before = (inner.selected, inner.frame);
            let mut ordered: Vec<(usize, u64)> = inner
                .threads
                .iter()
                .map(|(id, t)| (t.number, *id))
                .collect();
            ordered.sort();
            for (number, id) in ordered {
                if which.as_ref().is_some_and(|w| !w.contains(&number)) {
                    continue;
                }
                inner.selected = Some(id);
                inner.frame = 0;
                inner.say(format!("thread {number}:"));
                execute(inner, &command);
            }
            inner.selected = before.0;
            inner.frame = before.1;
        }
        "thread" => {
            if rest.is_empty() {
                let current = inner
                    .selected
                    .and_then(|t| inner.threads.get(&t))
                    .map(|t| t.number);
                inner.say(format!(
                    "current thread: {}",
                    current.map(|n| n.to_string()).unwrap_or("none".into())
                ));
            } else {
                let n: usize = rest.parse().map_err(|_| "a thread number")?;
                let id = inner
                    .threads
                    .iter()
                    .find(|(_, t)| t.number == n)
                    .map(|(id, _)| *id)
                    .ok_or("no such thread")?;
                inner.selected = Some(id);
                inner.frame = 0;
                inner.want_line = None;
                inner.say(format!("thread {n} selected"));
            }
        }
        "info" => info(inner, rest)?,
        "print" | "output" => {
            let trimmed = rest.trim();
            let (value, text) = if fmt.is_none()
                && !inner.source_is_ir
                && !trimmed.is_empty()
                && trimmed
                    .strip_prefix('%')
                    .unwrap_or(trimmed)
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '_')
                && let Some(stop) = inner.selected_stop()
                && let Some(frame) = stop.frames.get(inner.frame)
                && let Some((v, ty)) = crate::pretty::lookup_dark(frame, trimmed)
            {
                let text = crate::pretty::format_typed(
                    frame.unit.module(),
                    frame.unit.ctx(),
                    ty,
                    &v,
                    0,
                );
                (v, text)
            } else {
                let value = inner.eval(rest)?;
                let text = format_value(&value, fmt.and_then(|f| f.chars().last()));
                (value, text)
            };
            if name == "print" {
                inner.history.push(value);
                let n = inner.history.len();
                inner.say(format!("${n} = {text}"));
            } else {
                inner.say(text);
            }
        }
        "ptype" => {
            let stop = need_stop(inner)?;
            let frame = &stop.frames[inner.frame];
            let id = rest.trim_start_matches('%');
            let (v, _) = frame
                .values
                .iter()
                .find(|(v, _)| frame.unit.value_name(*v) == format!("%{id}"))
                .ok_or("no such value")?;
            inner.say(frame.unit.value_type(*v));
        }
        "x" => examine(inner, fmt.unwrap_or(""), rest)?,
        "set" => set(inner, rest)?,
        "view" => set_view(inner, rest)?,
        "disassemble" => {
            let stop = need_stop(inner)?;
            let f = &stop.frames[inner.frame];
            for (i, l) in f.unit.listing(f.func).iter().enumerate() {
                inner.say(format!(
                    "{} {i:>3}  {}",
                    if l.op == Some(f.op) { "=>" } else { "  " },
                    l.text
                ));
            }
        }
        "list" => {
            inner.want_line = Some(if rest.is_empty() {
                0
            } else {
                rest.parse().map_err(|_| "a line number")?
            });
        }
        "break" | "tbreak" => {
            let (spec, cond) = match rest.split_once(" if ") {
                Some((a, b)) => (a.trim(), Some(b.trim().to_owned())),
                None => (rest, None),
            };
            let target = if spec.is_empty() {
                let stop = need_stop(inner)?;
                let f = &stop.frames[inner.frame];
                let line = f
                    .unit
                    .listing(f.func)
                    .iter()
                    .position(|l| l.op == Some(f.op))
                    .unwrap_or(0);
                Target::Op {
                    function: f.function.clone(),
                    op: f.op,
                    line,
                }
            } else if let Some((file_part, line_part)) = spec.rsplit_once(':')
                && let Ok(line_1based) = line_part.parse::<usize>()
                && line_1based > 0
            {
                Target::SourceLine {
                    file: file_part.trim().to_owned(),
                    line: line_1based - 1,
                }
            } else if let Ok(line) = spec.parse::<usize>() {
                let stop = need_stop(inner)?;
                let f = &stop.frames[inner.frame];
                if !inner.source_is_ir && inner.view == crate::view::View::Source {
                    if line == 0 {
                        return Err("source lines are 1-based".into());
                    }
                    let file = f
                        .unit
                        .source_file_and_line(f.op)
                        .map(|(file, _)| file)
                        .unwrap_or_else(|| f.unit.name().to_owned());
                    Target::SourceLine {
                        file,
                        line: line - 1,
                    }
                } else {
                    let listing = f.unit.listing(f.func);
                    let op = listing
                        .get(line)
                        .and_then(|l| l.op)
                        .ok_or("that line is not an op")?;
                    Target::Op {
                        function: f.function.clone(),
                        op,
                        line,
                    }
                }
            } else {
                Target::Function(spec.trim_start_matches('@').to_owned())
            };
            let id = inner.new_id();
            let what = match &target {
                Target::Function(f) => format!("function @{f}"),
                Target::Op { function, line, .. } => format!("line {line} of @{function}"),
                Target::SourceLine { file, line } => format!("{file}:{}", line + 1),
            };
            inner.breaks.push(Breakpoint {
                id,
                target,
                enabled: true,
                temp: name == "tbreak",
                cond,
                hits: 0,
                ignore: 0,
            });
            inner.say(format!("breakpoint {id} at {what}"));
        }
        "delete" => {
            if let Some(n) = rest.strip_prefix("display") {
                let n: usize = n.trim().parse().map_err(|_| "a display number")?;
                inner.displays.retain(|d| d.id != n);
            } else if rest.is_empty() {
                inner.breaks.clear();
                inner.watches.clear();
                inner.say("all breakpoints and watchpoints deleted");
            } else {
                let n: usize = rest.parse().map_err(|_| "a number")?;
                let before = inner.breaks.len() + inner.watches.len();
                inner.breaks.retain(|b| b.id != n);
                inner.watches.retain(|w| w.id != n);
                if inner.breaks.len() + inner.watches.len() == before {
                    return Err(format!("no breakpoint {n}"));
                }
            }
        }
        "enable" | "disable" => {
            let n: usize = rest.parse().map_err(|_| "a breakpoint number")?;
            let b = inner
                .breaks
                .iter_mut()
                .find(|b| b.id == n)
                .ok_or("no such breakpoint")?;
            b.enabled = name == "enable";
        }
        "watch" => {
            if rest.is_empty() {
                return Err("watch what? (an expression such as %x or *(i32*)%p)".into());
            }
            if let Some(range) = rest.strip_prefix("range ") {
                let (addr_text, len_text) = range
                    .trim()
                    .rsplit_once(char::is_whitespace)
                    .ok_or("watch range ADDR LEN")?;
                let addr = match inner.eval(addr_text.trim())? {
                    Value::Int(a) => a as u64 as usize,
                    _ => return Err("an address is an integer".into()),
                };
                let len: usize = len_text.trim().parse().map_err(|_| "a length in bytes")?;
                if len == 0 || len > 4096 {
                    return Err("a range of 1 to 4096 bytes".into());
                }
                let bytes = memory::read(addr, len)?;
                let id = inner.new_id();
                inner.watches.push(Watch {
                    id,
                    expr: format!("{len} bytes at {addr:#x}"),
                    function: String::new(),
                    depth: 0,
                    last: None,
                    hits: 0,
                    range: Some((addr, bytes)),
                });
                inner.say(format!("watchpoint {id}: {len} bytes at {addr:#x}"));
                return Ok(());
            }
            let (function, depth) = if rest.contains('%') {
                let stop = need_stop(inner)?;
                (
                    stop.frames[inner.frame].function.clone(),
                    stop.frames.len() - inner.frame,
                )
            } else {
                (String::new(), 0)
            };
            let last = inner.eval(rest).ok();
            let id = inner.new_id();
            inner.watches.push(Watch {
                id,
                expr: rest.to_owned(),
                function,
                depth,
                last,
                hits: 0,
                range: None,
            });
            inner.say(format!("watchpoint {id}: {rest}"));
        }
        "display" => {
            let id = inner.new_id();
            inner.displays.push(Display {
                id,
                expr: rest.to_owned(),
                format: fmt.and_then(|f| f.chars().last()),
            });
            inner.say(format!("display {id}: {rest}"));
        }
        "undisplay" => {
            let n: usize = rest.parse().map_err(|_| "a display number")?;
            inner.displays.retain(|d| d.id != n);
        }
        _ => return Err(format!("`{name}` is not implemented")),
    }
    Ok(())
}

fn depth(inner: &Inner) -> Result<usize, String> {
    if let Some(stop) = inner.selected_stop() {
        return Ok(stop.frames.len());
    }
    if inner.exited.is_some() {
        return Err("the program has exited".into());
    }
    let number = inner
        .selected
        .and_then(|t| inner.threads.get(&t))
        .map(|t| t.number);
    Err(match number {
        Some(n) => format!(
            "thread {n} is running and cannot be stepped (select a stopped thread with `thread N`)"
        ),
        None => "the program is running".to_owned(),
    })
}

fn need_stop(inner: &Inner) -> Result<std::sync::Arc<dark_lang_dil::vm::debug::Stop>, String> {
    inner
        .selected_stop()
        .ok_or_else(|| "the program is not stopped (no frame to look at)".to_owned())
}

pub fn op_text(
    unit: dark_lang_dil::vm::debug::DebugUnit,
    op: dark_lang_dil::parser::ir::ids::OpId,
) -> String {
    let mut text = String::new();
    let _ = dark_lang_dil::parser::ir::dumper::Writer::new(&mut text).write_op(
        unit.ctx(),
        unit.module(),
        op,
    );
    text
}

/// `info heap`: the counters; `info heap blocks [N]`: the live blocks, the biggest first, with the place that made them; `info heap bad`: the frees that
/// made no sense. What the heap knows: every block the program allocates through its functions (a debug build; not a `--release` one).
fn info_heap(inner: &mut Inner, args: &[&str]) -> Result<(), String> {
    use dark_lang_dil::vm::heap::{BadKind, describe_site};
    let vm = inner.vm.clone().ok_or("the debugger has no VM to ask")?;
    let report = vm.leak_report();
    let plural = |n: usize, one: &str| format!("{n} {one}{}", if n == 1 { "" } else { "s" });
    match args.first().copied() {
        None => {
            let s = report.stats;
            inner.say(format!(
                "{} made, {} freed; {} live ({}); peak {}; {}",
                plural(s.allocations as usize, "block"),
                s.frees,
                plural(s.live_blocks, "block"),
                plural(s.live_bytes, "byte"),
                plural(s.peak_bytes, "byte"),
                plural(report.bad.len(), "bad free")
            ));
            if s.allocations == 0 && s.frees == 0 {
                inner.say("(nothing is known yet: no block was allocated, or the heap keeps no account: --accounting full)");
            }
        }
        Some("blocks" | "block" | "live") => {
            let limit = args
                .get(1)
                .map(|n| n.parse::<usize>().map_err(|_| "a number of blocks"))
                .transpose()?
                .unwrap_or(20);
            if report.leaks.is_empty() && report.counted.is_none() {
                inner.say("no live blocks");
            }
            for leak in report.leaks.iter().take(limit) {
                inner.say(format!(
                    "  {:#x}  {:>8} bytes  {}{}",
                    leak.address,
                    leak.size,
                    describe_site(&leak.site),
                    leak.thread
                        .as_ref()
                        .map(|t| format!("  [{t}]"))
                        .unwrap_or_default()
                ));
            }
            if report.leaks.len() > limit {
                inner.say(format!("  ... and {} more", report.leaks.len() - limit));
            }
        }
        Some("bad") => {
            if report.bad.is_empty() {
                inner.say("no bad frees");
            }
            for bad in &report.bad {
                let what = match bad.kind {
                    BadKind::DoubleFree => "freed twice",
                    BadKind::InteriorFree => "free of the inside of a block",
                    BadKind::UnknownFree => "free of what nobody made",
                    BadKind::UnknownRealloc => "realloc of what nobody made",
                };
                inner.say(format!(
                    "  {:#x}  {what}  {}",
                    bad.address,
                    describe_site(&bad.site)
                ));
            }
        }
        Some(other) => return Err(format!("info heap what? `{other}` (blocks [N], bad)")),
    }
    Ok(())
}

fn info(inner: &mut Inner, what: &str) -> Result<(), String> {
    match what.split_whitespace().next().unwrap_or("") {
        "break" | "breakpoints" | "b" => {
            if inner.breaks.is_empty() && inner.watches.is_empty() {
                inner.say("no breakpoints or watchpoints");
            }
            let mut lines = Vec::new();
            for b in &inner.breaks {
                let at = match &b.target {
                    Target::Function(f) => format!("@{f}"),
                    Target::Op { function, line, .. } => format!("@{function} line {line}"),
                    Target::SourceLine { file, line } => format!("{file}:{}", line + 1),
                };
                lines.push(format!(
                    "{:>3}  {}  {}{}  {at}{}  hits {}",
                    b.id,
                    if b.enabled { "y" } else { "n" },
                    if b.temp { "temp " } else { "" },
                    "break",
                    b.cond
                        .as_ref()
                        .map(|c| format!("  if {c}"))
                        .unwrap_or_default(),
                    b.hits
                ));
            }
            for w in &inner.watches {
                lines.push(format!(
                    "{:>3}  y  watch  {}  hits {}",
                    w.id, w.expr, w.hits
                ));
            }
            for l in lines {
                inner.say(l);
            }
        }
        "threads" | "thread" => {
            let mut lines = Vec::new();
            let mut ordered: Vec<_> = inner.threads.iter().collect();
            ordered.sort_by_key(|(_, t)| t.number);
            for (id, t) in ordered {
                let state = match &t.status {
                    Status::Running => "running".to_owned(),
                    Status::Stopped { stop, reason, .. } => {
                        format!("stopped in @{} ({reason})", stop.frames[0].function)
                    }
                };
                lines.push(format!(
                    "{} {:>2}  {:<12} {state}",
                    if Some(*id) == inner.selected {
                        "*"
                    } else {
                        " "
                    },
                    t.number,
                    t.name
                ));
            }
            for l in lines {
                inner.say(l);
            }
        }
        "locals" | "args" | "regs" | "registers" => {
            let stop = need_stop(inner)?;
            let f = &stop.frames[inner.frame];
            let entries = crate::pretty::frame_locals(f, !inner.source_is_ir);
            for entry in entries {
                inner.say(format!("{} : {} = {}", entry.name, entry.ty_str, entry.formatted));
            }
        }
        "frame" => {
            let stop = need_stop(inner)?;
            let f = &stop.frames[inner.frame];
            inner.say(format!(
                "frame {} in @{}, block {}, op {}",
                inner.frame,
                f.function,
                format!("{:?}", f.block),
                op_text(f.unit.clone(), f.op)
            ));
        }
        // the parts of the source the op at the frame is tagged with (`~table`): the names a panic or a refused access marks
        "captures" | "parts" => {
            let stop = need_stop(inner)?;
            let f = &stop.frames[inner.frame];
            let module = f.unit.module();
            let Some(table) = module.captures_of(module.op(f.op).loc) else {
                inner.say("the op is not tagged with a capture table (`~table`)");
                return Ok(());
            };
            inner.say(format!("~{}", module.get_ident(table.name)));
            for (name, loc) in &table.entries {
                let place = f.unit.resolve_capture(*loc);
                match place {
                    Some(p) => {
                        let text: String = p.text.chars().skip(p.col).take(p.len).collect();
                        inner.say(format!("  {:<10} {}:{}:{}  {}", module.get_ident(*name), p.file, p.line + 1, p.col + 1, text));
                    }
                    None => inner.say(format!("  {:<10} (the source is not available)", module.get_ident(*name))),
                }
            }
        }
        "watch" | "watchpoints" => {
            let lines: Vec<String> = inner
                .watches
                .iter()
                .map(|w| {
                    format!(
                        "{:>3}  {}  = {}",
                        w.id,
                        w.expr,
                        w.last
                            .as_ref()
                            .map(|v| format_value(v, None))
                            .unwrap_or("?".into())
                    )
                })
                .collect();
            for l in lines {
                inner.say(l);
            }
        }
        "display" => {
            let lines: Vec<String> = inner
                .displays
                .iter()
                .map(|d| format!("{:>3}  {}", d.id, d.expr))
                .collect();
            for l in lines {
                inner.say(l);
            }
        }
        "heap" | "memory" | "mem" => info_heap(
            inner,
            what.split_whitespace()
                .skip(1)
                .collect::<Vec<_>>()
                .as_slice(),
        )?,
        other => {
            return Err(format!(
                "info what? `{other}` (break threads locals frame watch display heap)"
            ));
        }
    }
    Ok(())
}

fn set_view(inner: &mut Inner, what: &str) -> Result<(), String> {
    let stages = inner
        .native
        .as_ref()
        .map(|n| n.stages())
        .unwrap_or_default();
    inner.view = match what {
        "ir" => View::Ir,
        "source" => View::Source,
        "both" | "mixed" => View::Both,
        other => match stages.iter().position(|s| s == other) {
            Some(i) => View::Native(i),
            None => {
                let mut names = vec!["ir".to_owned(), "source".into(), "both".into()];
                names.extend(stages);
                return Err(format!("view {}", names.join("|")));
            }
        },
    };
    Ok(())
}

fn set(inner: &mut Inner, rest: &str) -> Result<(), String> {
    if let Some(v) = rest.strip_prefix("view ") {
        return set_view(inner, v.trim());
    }
    let body = rest.strip_prefix("var ").unwrap_or(rest);
    let (target, value) = body.split_once('=').ok_or("set TARGET = EXPR")?;
    let (target, value) = (target.trim(), value.trim());
    let new = inner.eval(value)?;
    let lookup = |n: &str| inner.scope_value(n);
    let scope = Scope {
        lookup: &lookup,
        history: &inner.history,
    };
    if let Some((ty, addr)) = expr::parse_place(target, &scope)? {
        memory::write(addr, &ty.to_bytes(&new)?)?;
        inner.say(format!("{:#x} = {}", addr, format_value(&new, None)));
        return Ok(());
    }
    let name = target
        .strip_prefix('%')
        .ok_or("the target is %name or *(T*)ADDR")?;
    let stop = need_stop(inner)?;
    let frame = &stop.frames[inner.frame];
    let (id, _) = frame
        .values
        .iter()
        .find(|(v, _)| frame.unit.value_name(*v) == format!("%{name}"))
        .ok_or("no such value in this frame")?;
    // an integer keeps its kind: a float assigned to an integer value is truncated
    let to = match (&new, frame.named(name)) {
        (Value::Float(f), Some(Value::Int(_))) => Value::Int(*f as i64),
        (Value::Int(i), Some(Value::Float(_))) => Value::Float(*i as f64),
        _ => new,
    };
    let text = format_value(&to, None);
    inner.queue_edit(Edit {
        frame: inner.frame,
        value: *id,
        to,
    });
    inner.say(format!("%{name} = {text}"));
    Ok(())
}

fn examine(inner: &mut Inner, spec: &str, rest: &str) -> Result<(), String> {
    let digits: String = spec.chars().take_while(|c| c.is_ascii_digit()).collect();
    let count: usize = if digits.is_empty() {
        1
    } else {
        digits.parse().map_err(|_| "a count")?
    };
    let mut format = 'x';
    let mut unit = 'w';
    for c in spec[digits.len()..].chars() {
        match c {
            'b' | 'h' | 'w' | 'g' => unit = c,
            other => format = other,
        }
    }
    let addr = match inner.eval(rest)? {
        Value::Int(a) => a as u64 as usize,
        _ => return Err("an address is an integer".into()),
    };
    if format == 's' {
        let bytes = memory::read(addr, 256.min(4096))?;
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        inner.say(format!(
            "{addr:#x}: {:?}",
            String::from_utf8_lossy(&bytes[..end])
        ));
        return Ok(());
    }
    if format == 'c' {
        unit = 'b';
    }
    if format == 'f' && unit != 'w' {
        unit = 'g';
    }
    let size = match unit {
        'b' => 1,
        'h' => 2,
        'w' => 4,
        _ => 8,
    };
    let bytes = memory::read(addr, count * size)?;
    inner.memory = Some((addr, (count * size).max(64)));
    inner.want_tab = Some(1);
    let per_line = 16 / size;
    for (row, chunk) in bytes.chunks(per_line * size).enumerate() {
        let cells: Vec<String> = chunk
            .chunks(size)
            .map(|b| {
                let mut w = [0u8; 8];
                w[..b.len()].copy_from_slice(b);
                let n = u64::from_le_bytes(w);
                match format {
                    'd' => (sign_extend(n, size)).to_string(),
                    'u' => n.to_string(),
                    'o' => format!("{n:#o}"),
                    't' => format!("{n:0width$b}", width = size * 8),
                    'c' => format!("{:?}", n as u8 as char),
                    'f' if size == 4 => f32::from_bits(n as u32).to_string(),
                    'f' => f64::from_bits(n).to_string(),
                    _ => format!("{n:#0width$x}", width = size * 2 + 2),
                }
            })
            .collect();
        inner.say(format!(
            "{:#x}: {}",
            addr + row * per_line * size,
            cells.join("  ")
        ));
    }
    Ok(())
}

fn sign_extend(n: u64, size: usize) -> i64 {
    let bits = size * 8;
    if bits >= 64 {
        n as i64
    } else {
        ((n << (64 - bits)) as i64) >> (64 - bits)
    }
}

/// A value as text; `f` is a print format (`x d u o t c f`).
pub fn format_value(v: &Value, f: Option<char>) -> String {
    match (v, f) {
        (Value::Int(n), Some('x')) => format!("{:#x}", *n as u64),
        (Value::Int(n), Some('o')) => format!("{:#o}", *n as u64),
        (Value::Int(n), Some('t')) => format!("{:#b}", *n as u64),
        (Value::Int(n), Some('u')) => (*n as u64).to_string(),
        (Value::Int(n), Some('c')) => format!("{n} {:?}", *n as u8 as char),
        (Value::Int(n), Some('f')) => f64::from_bits(*n as u64).to_string(),
        (Value::Int(n), _) if n.unsigned_abs() >= 0x10000 => format!("{n} ({:#x})", *n as u64),
        (Value::Int(n), _) => n.to_string(),
        (Value::Float(x), _) => format!("{x}"),
        (other, _) => format!("{other:?}"),
    }
}

/// What the `diff` found: printed, and a breakpoint on the op that computes the value where the two runs first differ, to stop there.
pub fn apply_diff(inner: &mut Inner, outcome: Result<crate::view::DiffOutcome, String>) {
    let outcome = match outcome {
        Ok(o) => o,
        Err(e) => return inner.err(format!("diff: {e}")),
    };
    for line in &outcome.lines {
        inner.say(line.clone());
    }
    let Some(site) = outcome.site else { return };
    let Some(stop) = inner.selected_stop().or_else(|| inner.last_stop.clone()) else {
        return inner.err("cannot set the breakpoint: the program has not stopped yet (stop it with Ctrl-C and run diff again)");
    };
    let unit = &stop.frames[0].unit;
    let found = unit
        .function_op(&site.function)
        .and_then(|f| unit.value_def(f, &site.value).map(|op| (f, op)));
    let Some((func, op)) = found else {
        return inner.err(format!(
            "the value %{} of @{} is not in the code the VM runs (a pass removed it)",
            site.value, site.function
        ));
    };
    let line = unit
        .listing(func)
        .iter()
        .position(|l| l.op == Some(op))
        .unwrap_or(0);
    let id = inner.new_id();
    inner.breaks.push(Breakpoint {
        id,
        target: Target::Op {
            function: site.function.clone(),
            op,
            line,
        },
        enabled: true,
        temp: false,
        cond: None,
        hits: 0,
        ignore: site.nth.saturating_sub(1),
    });
    inner.say(format!("breakpoint {id}: stops where @{} computes %{} for the {}{} time (line {line}); continue to get there, then step once to see the value", site.function, site.value, site.nth, match site.nth { 1 => "st", 2 => "nd", 3 => "rd", _ => "th" }));
}
