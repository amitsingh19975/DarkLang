//! Terminal rendering for [`Thread`]/[`StackTrace`]. See `docs/stacktrace.md`.
//!
//! Deliberately calm: no boxes or spine. One aligned line per frame
//! (`n  function  · file:line`); the innermost/notable frames expand with an
//! indented source snippet, a caret, and their values.

use termcolor::WriteColor;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::{
    Frame, FrameKind, FrameOrder, StackTrace, StackTraceOptions, Thread, ThreadInfo, ThreadRole,
};
use crate::annotated_string::AnnotatedString;
use crate::config::{CharacterSet, RendererConfig};
use crate::renderer::style::{Color, Style};
use crate::renderer::terminal::{Terminal, layer};

const INDENT: usize = 2;

/// Render a single thread's stack trace to `w`.
pub fn write_thread<W: WriteColor>(
    w: &mut W,
    thread: &Thread,
    opts: &StackTraceOptions,
    config: &RendererConfig,
) -> std::io::Result<()> {
    let mut term = Terminal::with_config(config);
    {
        let mut r = Renderer::new(&mut term, *opts);
        r.thread(thread);
    }
    term.flush(w)
}

/// Render a multi-thread dump (crashed threads first by default).
pub fn write_dump<W: WriteColor>(
    w: &mut W,
    threads: &[Thread],
    opts: &StackTraceOptions,
    config: &RendererConfig,
) -> std::io::Result<()> {
    let mut order: Vec<&Thread> = threads.iter().collect();
    order.sort_by_key(|t| match t.info.role {
        ThreadRole::Crashed => 0,
        ThreadRole::Current => 1,
        ThreadRole::Normal => 2,
    });

    let mut term = Terminal::with_config(config);
    {
        let mut r = Renderer::new(&mut term, *opts);
        let crashed = threads
            .iter()
            .filter(|t| t.info.role == ThreadRole::Crashed)
            .count();
        if crashed > 0 {
            r.line(
                0,
                &format!("{crashed} of {} threads crashed", threads.len()),
                r.dim(),
            );
        } else {
            r.line(0, &format!("{} threads", threads.len()), r.dim());
        }
        for thread in order {
            r.blank();
            r.thread(thread);
        }
    }
    term.flush(w)
}

/// Convenience: render a thread to a plain (uncoloured) string.
pub fn thread_to_string(
    thread: &Thread,
    opts: &StackTraceOptions,
    config: &RendererConfig,
) -> String {
    let mut buf = termcolor::Buffer::no_color();
    write_thread(&mut buf, thread, opts, config).expect("in-memory render");
    String::from_utf8(buf.into_inner()).expect("utf-8")
}

struct Renderer<'a> {
    term: &'a mut Terminal,
    opts: StackTraceOptions,
    row: usize,
}

impl<'a> Renderer<'a> {
    fn new(term: &'a mut Terminal, opts: StackTraceOptions) -> Self {
        Self { term, opts, row: 0 }
    }

    fn cols(&self) -> usize {
        self.term.cols()
    }
    fn dim(&self) -> Style {
        Style::default().with_dimmed(true)
    }
    fn ascii(&self) -> bool {
        self.term.character_set() == CharacterSet::Ascii
    }
    /// Separator dot (`·` / ASCII `-`).
    fn dot(&self) -> char {
        if self.ascii() { '-' } else { '·' }
    }
    /// Ellipsis (`…` / `...`).
    fn ell(&self) -> &'static str {
        if self.ascii() { "..." } else { "…" }
    }

    fn put(&mut self, col: usize, ch: char, style: Style) {
        self.term.put(col, self.row, ch, layer::MESSAGE, style);
    }
    fn text(&mut self, col: usize, s: &str, style: Style) -> usize {
        self.term.put_str(col, self.row, s, layer::MESSAGE, style)
    }
    /// Draw text on its own row and advance.
    fn line(&mut self, col: usize, s: &str, style: Style) {
        self.text(col, s, style);
        self.row += 1;
    }
    fn annotated(&mut self, mut col: usize, s: &AnnotatedString, base: Style) -> usize {
        for seg in s {
            let style = self
                .term
                .theme
                .resolve(seg.annotation)
                .unwrap_or_else(|| base.clone());
            col = self
                .term
                .put_str(col, self.row, seg.text, layer::MESSAGE, style);
        }
        col
    }
    fn blank(&mut self) {
        self.row += 1;
    }

    // ── One thread (+ its cause chain) ───────────────────────────────────
    fn thread(&mut self, thread: &Thread) {
        let crashed = matches!(thread.info.role, ThreadRole::Crashed | ThreadRole::Current);
        // message · thread line
        if !thread.trace.message.is_empty() {
            let base = if crashed {
                Style::default().with_fg(Some(Color::Red)).with_bold(true)
            } else {
                Style::default().with_bold(true)
            };
            self.annotated(0, &thread.trace.message, base);
            self.row += 1;
        }
        self.thread_line(&thread.info, crashed);
        self.blank();
        self.frames(&thread.trace.frames);
        if let Some(cause) = &thread.trace.cause {
            self.cause_chain(cause);
        }
    }

    fn thread_line(&mut self, info: &ThreadInfo, crashed: bool) {
        let style = if crashed {
            Style::default().with_fg(Some(Color::Red))
        } else {
            self.dim()
        };
        let mut label = String::from("thread");
        if let Some(name) = &info.name {
            label.push_str(&format!(" \"{name}\""));
        }
        if let Some(id) = info.id {
            label.push_str(&format!(" #{id}"));
        }
        let mut col = self.text(0, &label, style.clone());
        if let Some(state) = &info.state {
            let sep = format!(" {} ", self.dot());
            col = self.text(col, &sep, self.dim());
            self.annotated(col, state, style);
        }
        self.row += 1;
    }

    fn cause_chain(&mut self, trace: &StackTrace) {
        self.blank();
        let col = self.text(0, "caused by: ", self.dim());
        let base = Style::default().with_fg(Some(Color::Red)).with_bold(true);
        self.annotated(col, &trace.message, base);
        self.row += 1;
        self.blank();
        self.frames(&trace.frames);
        if let Some(cause) = &trace.cause {
            self.cause_chain(cause);
        }
    }

    // ── Frames ───────────────────────────────────────────────────────────
    fn frames(&mut self, frames: &[Frame]) {
        let shown = |f: &Frame| self.opts.full || f.kind != FrameKind::Hidden;
        let num_w = count_digits(frames.len().saturating_sub(1)).max(1);
        let fn_w = frames
            .iter()
            .filter(|f| shown(f))
            .map(|f| UnicodeWidthStr::width(f.function.to_plain_string().as_str()))
            .max()
            .unwrap_or(0);
        let func_col = INDENT + num_w + 2;
        let sep_col = func_col + fn_w + 2; // "  · "
        let detail_col = func_col + 2;

        let ordered: Vec<(usize, &Frame)> = match self.opts.order {
            FrameOrder::InnermostFirst => frames.iter().enumerate().collect(),
            FrameOrder::OutermostFirst => frames.iter().enumerate().rev().collect(),
        };

        let mut i = 0;
        while i < ordered.len() {
            let (no, frame) = ordered[i];
            if frame.kind == FrameKind::Hidden && !self.opts.full {
                let start = i;
                while i < ordered.len() && ordered[i].1.kind == FrameKind::Hidden {
                    i += 1;
                }
                self.collapse(&ordered[start..i]);
                continue;
            }
            let rich = self.opts.verbose || frame.expand || no == 0 || frame.note.is_some();
            self.frame_line(no, frame, num_w, sep_col, rich);
            if rich {
                self.frame_detail(frame, detail_col);
            }
            i += 1;
        }
    }

    fn frame_line(&mut self, no: usize, frame: &Frame, num_w: usize, sep_col: usize, rich: bool) {
        self.text(INDENT, &format!("{no:>num_w$}"), self.dim());
        let fn_style = if rich {
            Style::default().with_bold(true)
        } else {
            Style::default()
        };
        self.annotated(INDENT + num_w + 2, &frame.function, fn_style);
        if let Some(loc) = &frame.location {
            let loc_text = format!("{}:{}:{}", loc.filename.as_str(), loc.line, loc.col());
            let sep = format!("{} ", self.dot());
            let col = self.text(sep_col, &sep, self.dim());
            self.text(col, &loc_text, self.dim());
        }
        self.row += 1;
    }

    fn frame_detail(&mut self, frame: &Frame, detail: usize) {
        if let Some(snippet) = &frame.snippet {
            let plain = snippet.to_plain_string();
            let avail = self.cols().saturating_sub(detail).max(8);

            // Region of interest (the call site), in display columns.
            let roi = frame.call_span.map(|c| {
                let start = UnicodeWidthStr::width(plain.get(..c.start()).unwrap_or(""));
                let width =
                    UnicodeWidthStr::width(plain.get(c.start()..c.end()).unwrap_or("")).max(1);
                (start, width)
            });

            // Window the snippet around the ROI when it overflows the row; the
            // caret is shifted into windowed coordinates (with `…` prefix).
            const CTX: usize = 8;
            let (caret_start, caret_max) = if UnicodeWidthStr::width(plain.as_str()) <= avail {
                self.annotated(detail, snippet, Style::default());
                (roi.map(|(s, _)| s), avail)
            } else {
                let roi_start = roi.map(|(s, _)| s).unwrap_or(0);
                let win_start = roi_start.saturating_sub(CTX);
                let windowed = crate::renderer::render::window_line(&plain, win_start, avail);
                self.text(detail, &windowed, Style::default());
                let shift = if win_start > 0 { 1 } else { 0 }; // leading `…`
                (roi.map(|(s, _)| (s - win_start) + shift), avail)
            };
            self.row += 1;

            // Caret row (+ note).
            if let (Some(start), Some((_, roi_w))) = (caret_start, roi) {
                let visible = roi_w.min(caret_max.saturating_sub(start)).max(1);
                let caret = Style::default().with_fg(Some(Color::Red));
                for k in 0..visible {
                    self.put(detail + start + k, '^', caret.clone());
                }
                if let Some(note) = &frame.note {
                    self.annotated(detail + start + visible + 1, note, self.dim());
                }
                self.row += 1;
            } else if let Some(note) = &frame.note {
                self.annotated(detail, note, self.dim());
                self.row += 1;
            }
        } else if let Some(note) = &frame.note {
            self.annotated(detail, note, self.dim());
            self.row += 1;
        }

        if !frame.vars.is_empty() {
            self.frame_vars(frame, detail);
        }
    }

    /// Values: inline when they fit on one line, otherwise an aligned table.
    fn frame_vars(&mut self, frame: &Frame, detail: usize) {
        let inline: usize = frame
            .vars
            .iter()
            .map(|v| {
                UnicodeWidthStr::width(v.name.to_plain_string().as_str())
                    + 3
                    + UnicodeWidthStr::width(v.value.to_plain_string().as_str())
                    + 3
            })
            .sum();
        if frame.vars.len() <= 3 && detail + inline < self.cols() {
            let mut col = detail;
            for (i, v) in frame.vars.iter().enumerate() {
                if i > 0 {
                    col = self.text(col, "   ", Style::default());
                }
                col = self.annotated(col, &v.name, self.dim());
                col = self.text(col, " = ", self.dim());
                col = self.annotated(col, &v.value, Style::default());
            }
            self.row += 1;
        } else {
            let name_w = frame
                .vars
                .iter()
                .map(|v| UnicodeWidthStr::width(v.name.to_plain_string().as_str()))
                .max()
                .unwrap_or(0);
            let ell = self.ell();
            for v in &frame.vars {
                let name = v.name.to_plain_string();
                self.text(detail, &format!("{name:<name_w$}"), self.dim());
                let col = self.text(detail + name_w, " = ", self.dim());
                let vplain = v.value.to_plain_string();
                let ty_w =
                    v.ty.as_ref()
                        .map(|t| UnicodeWidthStr::width(t.to_plain_string().as_str()) + 2)
                        .unwrap_or(0);
                let avail = self.cols().saturating_sub(col + ty_w + 1);
                if UnicodeWidthStr::width(vplain.as_str()) > avail {
                    // Long value: truncate; drop the type to keep the row on one line.
                    let t = truncate_display(&vplain, self.cols().saturating_sub(col + 1), ell);
                    self.text(col, &t, Style::default());
                } else {
                    let mut col = self.annotated(col, &v.value, Style::default());
                    if let Some(ty) = &v.ty {
                        col = self.text(col, "  ", Style::default());
                        self.annotated(col, ty, self.dim());
                    }
                }
                self.row += 1;
            }
        }
    }

    fn collapse(&mut self, run: &[(usize, &Frame)]) {
        let reason = run
            .iter()
            .rev()
            .find_map(|(_, f)| f.note.as_ref().map(|n| n.to_plain_string()))
            .unwrap_or_default();
        let ell = self.ell();
        let label = if reason.is_empty() {
            format!("{ell} {} frames hidden", run.len())
        } else {
            format!("{ell} {} frames hidden ({reason})", run.len())
        };
        self.line(INDENT, &label, self.dim());
    }
}

/// Truncate `s` to `max` display columns, appending `ell` if cut.
fn truncate_display(s: &str, max: usize, ell: &str) -> String {
    if UnicodeWidthStr::width(s) <= max {
        return s.to_string();
    }
    let budget = max.saturating_sub(UnicodeWidthStr::width(ell));
    let mut out = String::new();
    let mut width = 0;
    for g in s.graphemes(true) {
        let gw = UnicodeWidthStr::width(g).max(1);
        if width + gw > budget {
            break;
        }
        out.push_str(g);
        width += gw;
    }
    out.push_str(ell);
    out
}

fn count_digits(mut n: usize) -> usize {
    let mut d = 1;
    while n >= 10 {
        n /= 10;
        d += 1;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::thread_to_string;
    use crate::config::RendererConfig;
    use crate::location::Location;
    use crate::span::Span;
    use crate::stacktrace::{Frame, FrameVar, StackTrace, StackTraceOptions, Thread, ThreadInfo};

    #[test]
    fn renders_message_adaptive_frames_and_collapse() {
        let trace = StackTrace::new("boom")
            .frame(
                Frame::new("inner")
                    .at(Location::plain("a.dl", 1, 0, "", 0))
                    .snippet("call(x)")
                    .call_span(Span::from_size(0, 4))
                    .var(FrameVar::new("a", "1")),
            )
            .frame(Frame::new("hidden1").hidden())
            .frame(Frame::new("hidden2").hidden())
            .frame(Frame::new("outer").at(Location::plain("b.dl", 2, 0, "", 0)));
        let thread = Thread::new(ThreadInfo::named("main").id(1), trace);

        let out = thread_to_string(
            &thread,
            &StackTraceOptions::default(),
            &RendererConfig::default(),
        );
        assert!(out.contains("boom"), "{out}");
        assert!(out.contains("0  inner"), "frame 0:\n{out}");
        assert!(out.contains("a = 1"), "inline value:\n{out}");
        assert!(out.contains("2 frames hidden"), "collapse:\n{out}");
        assert!(out.contains("3  outer"), "compact frame:\n{out}");
        assert!(
            !out.contains('╭') && !out.contains('▸'),
            "no spine/heavy glyphs:\n{out}"
        );
    }

    #[test]
    fn full_option_expands_hidden_frames() {
        let trace = StackTrace::new("x")
            .frame(Frame::new("top").at(Location::plain("a.dl", 1, 0, "", 0)))
            .frame(Frame::new("noise").hidden());
        let opts = StackTraceOptions {
            full: true,
            ..StackTraceOptions::default()
        };
        let out = thread_to_string(
            &Thread::new(ThreadInfo::new(), trace),
            &opts,
            &RendererConfig::default(),
        );
        assert!(out.contains("noise"), "hidden shown with --full:\n{out}");
        assert!(!out.contains("frames hidden"), "{out}");
    }

    #[test]
    fn long_snippet_windows_around_the_call_site() {
        let long = format!("call({}, target_fn, {})", "a".repeat(60), "b".repeat(60));
        let at = long.find("target_fn").unwrap();
        let trace = StackTrace::new("x").frame(
            Frame::new("f")
                .at(Location::plain("a.dl", 1, 0, "", 0))
                .snippet(long)
                .call_span(Span::from_size(at, "target_fn".len())),
        );
        let out = thread_to_string(
            &Thread::new(ThreadInfo::new(), trace),
            &StackTraceOptions::default(),
            &RendererConfig::default(),
        );
        assert!(out.contains('…'), "long snippet must be windowed:\n{out}");
        assert!(out.contains("target_fn"), "call site kept in view:\n{out}");
        assert!(out.contains('^'), "caret drawn:\n{out}");
    }

    #[test]
    fn cause_chain_renders_a_caused_by_header() {
        let trace = StackTrace::new("outer failure")
            .frame(Frame::new("f").at(Location::plain("a.dl", 1, 0, "", 0)))
            .caused_by(
                StackTrace::new("root failure")
                    .frame(Frame::new("g").at(Location::plain("b.dl", 2, 0, "", 0))),
            );
        let out = thread_to_string(
            &Thread::new(ThreadInfo::new(), trace),
            &StackTraceOptions::default(),
            &RendererConfig::default(),
        );
        assert!(out.contains("caused by: root failure"), "{out}");
    }
}
