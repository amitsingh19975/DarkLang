//! The stdlib's tests run in a process of their own: `dark` started again with [`TEST_WORKER_ARG`]. It compiles the tests, loads them into one VM
//! and runs them, telling what happens back over a pipe as [`TestReport`]s.
//!
//! Where there is `fork`, the worker forks its VM for each test. It has one thread, so a child has everything the worker had: a lock or a library is
//! never left to a thread that the fork didn't copy (Apple's libraries refuse to run in the child of a process with more).
//!
//! Where there isn't, the worker runs the tests itself. When one takes the worker down, or runs past its limit and the worker is stopped, another
//! worker carries on from the next test. That contains a crash and an endless loop, but tests of one worker see each other's globals.

use std::io::{Read, Write};
use std::path::Path;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use crate::TestEntry;
use crate::compile::{SLOW_TEST_LIMIT, TEST_LIMIT};

/// The first argument of `dark` when it is started as the test worker.
pub const TEST_WORKER_ARG: &str = "--internal-vm-test-worker";

/// One thing that happened while testing.
pub(crate) enum TestReport {
    /// The compiler entered a pipeline phase.
    Phase(i64, String),
    /// Every test found, before the first one runs.
    Ready(Vec<TestEntry>),
    Starting(usize),
    Skipped(usize),
    /// A test ended: whether it passed, how long it ran in nanoseconds, and why it failed.
    Finished(usize, bool, u64, Option<String>),
    /// The run ended with this status (`0` = ok).
    Done(i32),
}

fn put_number(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_text(out: &mut Vec<u8>, text: &str) {
    put_number(out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
}

fn put_optional(out: &mut Vec<u8>, text: Option<&str>) {
    out.push(u8::from(text.is_some()));
    if let Some(text) = text {
        put_text(out, text);
    }
}

fn byte(from: &mut impl Read) -> Option<u8> {
    let mut one = [0];
    from.read_exact(&mut one).ok()?;
    Some(one[0])
}

fn number(from: &mut impl Read) -> Option<u64> {
    let mut eight = [0; 8];
    from.read_exact(&mut eight).ok()?;
    Some(u64::from_le_bytes(eight))
}

fn text(from: &mut impl Read) -> Option<String> {
    let length = number(from)?;
    let mut bytes = Vec::new();
    from.take(length).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 == length).then(|| String::from_utf8_lossy(&bytes).into_owned())
}

fn optional(from: &mut impl Read) -> Option<Option<String>> {
    Some(if byte(from)? == 0 { None } else { Some(text(from)?) })
}

impl TestReport {
    fn write(&self, to: &mut impl Write) -> std::io::Result<()> {
        let mut out = Vec::new();
        match self {
            TestReport::Phase(phase, label) => {
                out.push(0);
                put_number(&mut out, *phase as u64);
                put_text(&mut out, label);
            }
            TestReport::Ready(tests) => {
                out.push(1);
                put_number(&mut out, tests.len() as u64);
                for test in tests {
                    put_text(&mut out, &test.name);
                    put_text(&mut out, &test.module);
                    out.push(u8::from(test.slow));
                    put_optional(&mut out, test.ignore.as_deref());
                    put_optional(&mut out, test.panics.as_deref());
                }
            }
            TestReport::Starting(index) => {
                out.push(2);
                put_number(&mut out, *index as u64);
            }
            TestReport::Skipped(index) => {
                out.push(3);
                put_number(&mut out, *index as u64);
            }
            TestReport::Finished(index, passed, nanos, why) => {
                out.push(4);
                put_number(&mut out, *index as u64);
                out.push(u8::from(*passed));
                put_number(&mut out, *nanos);
                put_optional(&mut out, why.as_deref());
            }
            TestReport::Done(status) => {
                out.push(5);
                put_number(&mut out, *status as u64);
            }
        }
        to.write_all(&out)?;
        to.flush()
    }

    /// The next report; `None` at the end of the stream, or when it was cut short.
    fn read(from: &mut impl Read) -> Option<TestReport> {
        Some(match byte(from)? {
            0 => TestReport::Phase(number(from)? as i64, text(from)?),
            1 => {
                let mut tests = Vec::new();
                for _ in 0..number(from)? {
                    tests.push(TestEntry {
                        name: text(from)?,
                        module: text(from)?,
                        slow: byte(from)? != 0,
                        ignore: optional(from)?,
                        panics: optional(from)?,
                        detail: None,
                    });
                }
                TestReport::Ready(tests)
            }
            2 => TestReport::Starting(number(from)? as usize),
            3 => TestReport::Skipped(number(from)? as usize),
            4 => TestReport::Finished(number(from)? as usize, byte(from)? != 0, number(from)?, optional(from)?),
            5 => TestReport::Done(number(from)? as i32),
            _ => return None,
        })
    }
}

/// What to test.
pub(crate) struct TestRequest<'a> {
    pub std_root: &'a Path,
    pub target: &'a Path,
    pub filter: Option<&'a str>,
    pub skip_slow: bool,
    /// Tests before this one (by its place in [`TestReport::Ready`]) were run by an earlier worker.
    pub from: usize,
}

/// A worker's process, as the supervisor needs it.
trait Worker {
    fn stop(&mut self);
    /// Waits for it to end and says how it did.
    fn ended(&mut self) -> String;
}

impl Worker for std::process::Child {
    fn stop(&mut self) {
        let _ = self.kill();
    }

    fn ended(&mut self) -> String {
        self.wait().map_or_else(|e| format!("lost: {e}"), |status| status.to_string())
    }
}

type Started = (std::io::PipeReader, Box<dyn Worker>);

/// Starts a worker for `request`. Its end of the pipe is its standard input, which every platform hands to a new process; standard output and
/// error stay the tests' own.
fn start(request: &TestRequest, from: usize) -> Result<Started, String> {
    let cannot = |e: std::io::Error| format!("cannot start the test worker: {e}");
    let (reports, to_worker) = std::io::pipe().map_err(cannot)?;
    let mut command = std::process::Command::new(std::env::current_exe().map_err(cannot)?);
    command.arg(TEST_WORKER_ARG).arg(request.std_root).arg(request.target).arg(if request.skip_slow { "1" } else { "0" }).arg(from.to_string());
    command.args(request.filter).stdin(to_worker);
    let worker = command.spawn().map_err(cannot)?;
    drop(command); // it holds the other end: the stream ends when the worker does
    Ok((reports, Box::new(worker)))
}

/// Runs the tests of `request` in workers, handing each report to `told`. The last one is always [`TestReport::Done`].
pub(crate) fn run(request: &TestRequest, told: &mut dyn FnMut(TestReport)) {
    // with `fork` the worker stops a slow test itself
    let limits = (!cfg!(unix)).then_some((TEST_LIMIT, SLOW_TEST_LIMIT));
    supervise(&mut |from| start(request, from), limits, told);
}

/// Follows workers until the tests are done: after one that ended in the middle of a test, another is started for the tests after it. `limits`
/// (a test's, and a slow test's) are for a test that the worker can't stop itself.
fn supervise(
    start: &mut dyn FnMut(usize) -> Result<Started, String>,
    limits: Option<(Duration, Duration)>,
    told: &mut dyn FnMut(TestReport),
) {
    let (mut from, mut failed, mut slow) = (0, false, Vec::new());
    loop {
        let (mut reports, mut worker) = match start(from) {
            Ok(started) => started,
            Err(why) => {
                eprintln!("error: {why}");
                return told(TestReport::Done(1));
            }
        };
        let (send, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            while let Some(report) = TestReport::read(&mut reports) {
                if send.send(report).is_err() {
                    break;
                }
            }
        });
        // the test that is running, since when, and for how long it may
        let mut running: Option<(usize, Instant, Option<Duration>)> = None;
        let stopped = loop {
            let next = match running {
                Some((_, since, Some(limit))) => received.recv_timeout(limit.saturating_sub(since.elapsed())),
                _ => received.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            let report = match next {
                Ok(report) => report,
                Err(RecvTimeoutError::Disconnected) => break None,
                Err(RecvTimeoutError::Timeout) => {
                    worker.stop();
                    break running.and_then(|(_, _, limit)| limit);
                }
            };
            match report {
                // a later worker compiles again and finds the same tests: that was said already
                TestReport::Phase(..) | TestReport::Ready(_) if from > 0 => continue,
                TestReport::Ready(ref tests) => slow = tests.iter().map(|test| test.slow).collect(),
                TestReport::Starting(index) => {
                    let limit = limits.map(|(test, slow_test)| if slow.get(index) == Some(&true) { slow_test } else { test });
                    running = Some((index, Instant::now(), limit));
                }
                TestReport::Finished(_, passed, ..) => {
                    failed |= !passed;
                    running = None;
                }
                TestReport::Done(status) => {
                    worker.ended();
                    return told(TestReport::Done(if failed { 1 } else { status }));
                }
                _ => {}
            }
            told(report);
        };
        let ended = worker.ended();
        let Some((index, since, _)) = running else {
            eprintln!("error: the test worker stopped before the tests did ({ended})");
            return told(TestReport::Done(1));
        };
        let why = match stopped {
            Some(limit) => format!("the test was stopped after {} s", limit.as_secs()),
            None => format!("the test took its process down ({ended})"),
        };
        told(TestReport::Finished(index, false, since.elapsed().as_nanos().min(u64::MAX as u128) as u64, Some(why)));
        (from, failed) = (index + 1, true);
    }
}

/// The worker's side: `words` are what follows [`TEST_WORKER_ARG`]. Call it before anything in the process has started a thread.
pub fn run_test_worker(words: &[String]) {
    let [std_root, target, skip_slow, from, filter @ ..] = words else {
        eprintln!("error: the test worker is started by `dark test`");
        return;
    };
    // what would run in parallel while compiling runs on this thread instead
    #[cfg(unix)]
    dark_lang_dil::vm::fork::stay_single_threaded();
    // the parent left its pipe as standard input
    #[cfg(unix)]
    let pipe = std::os::fd::AsFd::as_fd(&std::io::stdin()).try_clone_to_owned();
    #[cfg(windows)]
    let pipe = std::os::windows::io::AsHandle::as_handle(&std::io::stdin()).try_clone_to_owned();
    let mut reports = match pipe {
        Ok(pipe) => std::fs::File::from(pipe),
        Err(e) => return eprintln!("error: the test worker has no pipe to report to: {e}"),
    };
    let request = TestRequest {
        std_root: Path::new(std_root),
        target: Path::new(target),
        filter: filter.first().map(String::as_str),
        skip_slow: skip_slow == "1",
        from: from.parse().unwrap_or(0),
    };
    crate::compile::run_stdlib_tests(&request, &mut |report| {
        // the parent is gone: there is nobody to test for
        if report.write(&mut reports).is_err() {
            std::process::exit(1);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_read_back_as_written_and_a_cut_stream_ends() {
        let entry = TestEntry {
            name: "a test".to_owned(),
            module: "std.x".to_owned(),
            slow: true,
            ignore: None,
            panics: Some("boom".to_owned()),
            detail: None,
        };
        let mut bytes = Vec::new();
        for report in [TestReport::Ready(vec![entry]), TestReport::Finished(7, false, 42, Some("why".to_owned())), TestReport::Done(1)] {
            report.write(&mut bytes).expect("written");
        }
        let mut from = bytes.as_slice();
        let Some(TestReport::Ready(tests)) = TestReport::read(&mut from) else { panic!("ready") };
        assert_eq!((tests[0].name.as_str(), tests[0].slow, tests[0].panics.as_deref()), ("a test", true, Some("boom")));
        assert!(matches!(TestReport::read(&mut from), Some(TestReport::Finished(7, false, 42, Some(why))) if why == "why"));
        assert!(matches!(TestReport::read(&mut from), Some(TestReport::Done(1))));
        assert!(TestReport::read(&mut from).is_none());
        assert!(TestReport::read(&mut &bytes[..5]).is_none());
    }

    /// A worker that writes `reports` and then either ends or hangs until it is stopped.
    struct Fake(Option<std::io::PipeWriter>);

    impl Worker for Fake {
        fn stop(&mut self) {
            self.0 = None;
        }

        fn ended(&mut self) -> String {
            "gone".to_owned()
        }
    }

    fn fake(reports: &[TestReport], hangs: bool) -> Result<Started, String> {
        let (from, mut to) = std::io::pipe().expect("a pipe");
        for report in reports {
            report.write(&mut to).expect("written");
        }
        Ok((from, Box::new(Fake(hangs.then_some(to)))))
    }

    #[test]
    fn a_new_worker_carries_on_after_a_test_that_crashed_or_hung() {
        let tests = |n: usize| {
            (0..n)
                .map(|i| TestEntry { name: format!("t{i}"), module: "std".to_owned(), slow: false, ignore: None, panics: None, detail: None })
                .collect()
        };
        let mut asked = Vec::new();
        let mut start = |from: usize| {
            asked.push(from);
            let ready = TestReport::Ready(tests(3));
            match from {
                0 => fake(&[ready, TestReport::Starting(0)], false),                        // dies in the first test
                1 => fake(&[ready, TestReport::Starting(1)], true),                         // hangs in the second
                _ => fake(&[ready, TestReport::Starting(2), TestReport::Finished(2, true, 1, None), TestReport::Done(0)], false),
            }
        };
        let mut told = Vec::new();
        supervise(&mut start, Some((Duration::from_millis(100), Duration::from_secs(5))), &mut |report| {
            told.push(match report {
                TestReport::Ready(tests) => format!("ready {}", tests.len()),
                TestReport::Starting(i) => format!("start {i}"),
                TestReport::Finished(i, passed, _, why) => format!("end {i} {passed} {}", why.unwrap_or_default()),
                TestReport::Done(status) => format!("done {status}"),
                _ => "other".to_owned(),
            });
        });
        assert_eq!(asked, [0, 1, 2]);
        assert_eq!(
            told,
            [
                "ready 3",
                "start 0",
                "end 0 false the test took its process down (gone)",
                "start 1",
                "end 1 false the test was stopped after 0 s",
                "start 2",
                "end 2 true ",
                "done 1",
            ]
        );
    }
}
