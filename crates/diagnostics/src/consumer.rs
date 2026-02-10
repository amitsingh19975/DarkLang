use fs2::FileExt;
use std::{
    io::{IsTerminal, Write},
    sync::{Arc, Mutex, OnceLock},
};
use termcolor::{StandardStream, StandardStreamLock, WriteColor};

use crate::{
    basic::Diagnostic,
    renderer::{render::render_diagnostic, terminal::Terminal},
};

pub trait Consumer: Send {
    fn consume(&mut self, d: Diagnostic) -> std::io::Result<()>;
    fn flush(&mut self) -> std::io::Result<()> {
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
pub struct StreamConsumer(Fd);

impl StreamConsumer {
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

    pub fn stdout(mut choice: ColorChoice) -> Arc<Mutex<dyn Consumer>> {
        static INSTANCE: OnceLock<Arc<Mutex<StreamConsumer>>> = OnceLock::new();
        if choice == ColorChoice::Auto && !std::io::stdout().is_terminal() {
            choice = ColorChoice::Never;
        }
        INSTANCE
            .get_or_init(|| {
                Arc::new(Mutex::new(StreamConsumer::new(Fd::Stream(
                    StandardStream::stdout(choice.into()),
                ))))
            })
            .clone()
    }

    pub fn stderr(mut choice: ColorChoice) -> Arc<Mutex<dyn Consumer>> {
        static INSTANCE: OnceLock<Arc<Mutex<StreamConsumer>>> = OnceLock::new();
        if choice == ColorChoice::Auto && !std::io::stderr().is_terminal() {
            choice = ColorChoice::Never;
        }
        INSTANCE
            .get_or_init(|| {
                Arc::new(Mutex::new(StreamConsumer::new(Fd::Stream(
                    StandardStream::stderr(choice.into()),
                ))))
            })
            .clone()
    }
}

unsafe impl Send for StreamConsumer {}

impl Write for StreamConsumer {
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

    fn new_shared(file: &'a mut std::fs::File) -> std::io::Result<Self> {
        file.lock_shared()?;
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

impl Consumer for StreamConsumer {
    fn consume(&mut self, d: Diagnostic) -> std::io::Result<()> {
        let mut guard = self.lock().expect("Unable to lock the stream");
        let mut term = Terminal::new();
        render_diagnostic(&mut term, d)?;
        term.flush(&mut guard)?;
        writeln!(guard)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        <Self as Write>::flush(self)
    }
}
