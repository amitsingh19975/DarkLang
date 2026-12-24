use fs2::FileExt;
use std::{
    io::{IsTerminal, Write},
    sync::{
        Arc, OnceLock, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};
use termcolor::{StandardStream, StandardStreamLock, WriteColor};

use crate::{
    basic::Diagnostic,
    config::RendererConfig,
    renderer::{render::render_diagnostic, terminal::Terminal},
};

pub trait Consumer: Send + Sync + 'static {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()>;
    fn flush(&self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Debug)]
pub enum Fd {
    Stream(StandardStream),
    File(std::fs::File),
}

pub enum LockedFd<'a> {
    Stream(StandardStreamLock<'a>),
    File(FileLock<'a>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorChoice {
    /// Try very hard to emit colors. This includes emitting ANSI colors
    /// on Windows if the console API is unavailable.
    Always,
    /// AlwaysAnsi is like Always, except it never tries to use anything other
    /// than emitting ANSI color codes.
    AlwaysAnsi,
    /// Try to use colors, but don't force the issue. If the console isn't
    /// available on Windows, or if TERM=dumb, or if `NO_COLOR` is defined, for
    /// example, then don't use colors.
    Auto,
    /// Never emit colors.
    Never,
}

impl From<ColorChoice> for termcolor::ColorChoice {
    fn from(value: ColorChoice) -> Self {
        match value {
            ColorChoice::Always => termcolor::ColorChoice::Always,
            ColorChoice::AlwaysAnsi => termcolor::ColorChoice::AlwaysAnsi,
            ColorChoice::Auto => termcolor::ColorChoice::Auto,
            ColorChoice::Never => termcolor::ColorChoice::Never,
        }
    }
}

#[derive(Debug)]
pub struct StreamConsumerInner(Fd);

impl StreamConsumerInner {
    pub fn new(fd: Fd) -> Self {
        Self(fd)
    }

    pub fn from_file(s: std::fs::File) -> Self {
        Self::new(Fd::File(s))
    }

    pub fn lock(&mut self) -> std::io::Result<LockedFd<'_>> {
        Ok(match &mut self.0 {
            Fd::Stream(s) => LockedFd::Stream(s.lock()),
            Fd::File(f) => LockedFd::File(FileLock::new_exclusive(f)?),
        })
    }
}

unsafe impl Send for StreamConsumerInner {}

impl Write for StreamConsumerInner {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match &mut self.0 {
            Fd::Stream(w) => w.write(buf),
            Fd::File(w) => w.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match &mut self.0 {
            Fd::Stream(w) => w.flush(),
            Fd::File(w) => w.flush(),
        }
    }
}

impl<'a> Write for LockedFd<'a> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            LockedFd::Stream(w) => w.write(buf),
            LockedFd::File(w) => w.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            LockedFd::Stream(w) => w.flush(),
            LockedFd::File(w) => w.flush(),
        }
    }
}

impl<'a> WriteColor for LockedFd<'a> {
    fn supports_color(&self) -> bool {
        match self {
            LockedFd::Stream(s) => s.supports_color(),
            LockedFd::File(_) => false,
        }
    }

    fn set_color(&mut self, spec: &termcolor::ColorSpec) -> std::io::Result<()> {
        match self {
            LockedFd::Stream(s) => s.set_color(spec),
            LockedFd::File(_) => Ok(()),
        }
    }

    fn reset(&mut self) -> std::io::Result<()> {
        match self {
            LockedFd::Stream(s) => s.reset(),
            LockedFd::File(_) => Ok(()),
        }
    }
}

pub struct FileLock<'a> {
    file: &'a mut std::fs::File,
}

impl<'a> FileLock<'a> {
    fn new_exclusive(file: &'a mut std::fs::File) -> std::io::Result<Self> {
        file.lock_exclusive()?;
        Ok(Self { file })
    }

}

impl<'a> Drop for FileLock<'a> {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

impl<'a> Write for FileLock<'a> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.file.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

impl<'a> std::fmt::Write for FileLock<'a> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        <Self as Write>::write(self, s.as_bytes())
            .map_err(|_| std::fmt::Error)
            .map(|_| ())
    }
}

#[derive(Debug)]
pub struct StreamConsumer {
    inner: RwLock<StreamConsumerInner>,
    config: RendererConfig,
}

impl StreamConsumer {
    pub fn new(fd: Fd) -> Self {
        Self::with_config(fd, RendererConfig::default())
    }

    pub fn with_config(fd: Fd, config: RendererConfig) -> Self {
        Self {
            inner: RwLock::new(StreamConsumerInner::new(fd)),
            config: config.normalized(),
        }
    }

    pub fn from_file(file: std::fs::File) -> Self {
        Self::new(Fd::File(file))
    }

    pub fn stdout(mut choice: ColorChoice) -> Arc<dyn Consumer> {
        static INSTANCE: OnceLock<Arc<StreamConsumer>> = OnceLock::new();
        if choice == ColorChoice::Auto && !std::io::stdout().is_terminal() {
            choice = ColorChoice::Never;
        }
        INSTANCE
            .get_or_init(|| {
                Arc::new(StreamConsumer::new(Fd::Stream(StandardStream::stdout(
                    choice.into(),
                ))))
            })
            .clone()
    }

    pub fn stdout_with_config(choice: ColorChoice, config: RendererConfig) -> Arc<dyn Consumer> {
        Arc::new(StreamConsumer::with_config(
            Fd::Stream(StandardStream::stdout(choice.into())),
            config,
        ))
    }

    pub fn stderr(mut choice: ColorChoice) -> Arc<dyn Consumer> {
        static INSTANCE: OnceLock<Arc<StreamConsumer>> = OnceLock::new();
        if choice == ColorChoice::Auto && !std::io::stderr().is_terminal() {
            choice = ColorChoice::Never;
        }
        INSTANCE
            .get_or_init(|| {
                Arc::new(StreamConsumer::new(Fd::Stream(StandardStream::stderr(
                    choice.into(),
                ))))
            })
            .clone()
    }

    pub fn stderr_with_config(choice: ColorChoice, config: RendererConfig) -> Arc<dyn Consumer> {
        Arc::new(StreamConsumer::with_config(
            Fd::Stream(StandardStream::stderr(choice.into())),
            config,
        ))
    }
}

impl Consumer for StreamConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        let mut inner = self.inner.write().expect("Unable to lock the stream");
        let mut guard = inner.lock()?;
        let mut term = Terminal::with_config(&self.config);
        render_diagnostic(&mut term, d)?;
        term.flush(&mut guard)?;
        guard.reset()?;
        writeln!(guard)
    }

    fn flush(&self) -> std::io::Result<()> {
        let mut inner = self.inner.write().expect("Unable to lock the stream");
        inner.flush()
    }
}

/// Captures all diagnostics rendered as plain text (no color).
/// Use in tests: `consumer.take()` → collected output.
pub struct StringConsumer {
    buf: std::sync::Mutex<Vec<u8>>,
    config: RendererConfig,
    /// Keep the ANSI colors in what is taken, for text that goes on to a terminal.
    color: bool,
}

impl StringConsumer {
    pub fn new() -> Arc<Self> {
        Self::with_config(RendererConfig::default())
    }

    pub fn with_config(config: RendererConfig) -> Arc<Self> {
        Arc::new(Self {
            buf: std::sync::Mutex::new(Vec::new()),
            config: config.normalized(),
            color: false,
        })
    }

    /// A capture whose text is going to be printed on stderr: colored when stderr is a terminal (and `NO_COLOR` is not
    /// set), plain otherwise, so a program run under a pipe or a test sees no escape codes.
    pub fn for_stderr() -> Arc<Self> {
        let color = std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none();
        Arc::new(Self {
            buf: std::sync::Mutex::new(Vec::new()),
            config: RendererConfig::default().normalized(),
            color,
        })
    }

    /// Drain accumulated output as a UTF-8 string.
    pub fn take(&self) -> String {
        let bytes = std::mem::take(&mut *self.buf.lock().expect("lock"));
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Peek without draining.
    pub fn snapshot(&self) -> String {
        String::from_utf8_lossy(&self.buf.lock().expect("lock")).into_owned()
    }
}

impl Consumer for StringConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        let mut term = Terminal::with_config(&self.config);
        render_diagnostic(&mut term, d)?;
        // plain text, or ANSI colors when the capture is for a terminal
        let mut buf_writer = if self.color { termcolor::Buffer::ansi() } else { termcolor::Buffer::no_color() };
        term.flush(&mut buf_writer)?;
        let mut guard = self.buf.lock().expect("lock");
        guard.extend_from_slice(buf_writer.as_slice());
        guard.push(b'\n');
        Ok(())
    }
}

pub struct ErrorTrackingConsumer {
    consumer: Arc<dyn Consumer>,
    seen_error: AtomicBool,
    /// What is held back until [`ErrorTrackingConsumer::release`], while holding.
    held: std::sync::Mutex<Option<Vec<Diagnostic>>>,
}

impl ErrorTrackingConsumer {
    pub fn new(consumer: Arc<dyn Consumer>) -> Self {
        Self {
            consumer,
            seen_error: AtomicBool::new(false),
            held: Default::default(),
        }
    }

    /// Holds what comes from now on, for [`ErrorTrackingConsumer::release`] to pass on in source order: what is reported by
    /// tasks that wait on one another arrives in an order that depends on the number of threads.
    pub fn hold(&self) {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default();
    }

    /// Passes on what was held, ordered by file and place; two at one place stay as they came.
    pub fn release(&self) {
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(mut held) = held else { return };
        held.sort_by(|a, b| a.position().cmp(&b.position()));
        for d in held {
            // as when nothing is held: a consumer that cannot write has nowhere to say so
            let _ = self.consumer.consume(d);
        }
    }

    pub fn seen_error(&self) -> bool {
        self.seen_error.load(Ordering::Relaxed)
    }

    pub fn reset(&mut self) {
        self.seen_error.store(false, Ordering::Relaxed);
    }
}

impl Consumer for ErrorTrackingConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        if d.is_error() {
            self.seen_error.store(true, Ordering::Relaxed);
        }
        if let Some(held) = self.held.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            held.push(d);
            return Ok(());
        }
        self.consumer.consume(d)
    }

    fn flush(&self) -> std::io::Result<()> {
        self.consumer.flush()
    }
}
