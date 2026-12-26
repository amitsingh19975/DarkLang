//! A call run in a fork of this process: it starts from the VM as it is now, sharing its memory until it writes, and whatever it does (writes to
//! globals, a crash, an endless loop) stays in the child. Unix only.
//!
//! The child has the calling thread and no other. A lock another thread held stays held in it, and Apple's libraries refuse to run in the child of
//! a process that had more threads than one: fork from a process kept to one thread (see [`stay_single_threaded`]).

use std::io::Write as _;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::time::{Duration, Instant};

use super::Vm;

/// How a forked call ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForkedOutcome {
    /// It ran to its end: what [`Vm::call`] gave, without the value.
    Finished(Result<(), String>),
    /// The process was killed by this signal.
    Signal(i32),
    /// The process ended with this status without saying how the call went.
    Exit(i32),
    /// It ran longer than its limit and was killed.
    TimedOut,
}

/// Keeps this process to one thread where it would start a pool for parallel work: the calling thread does that work itself. Call it before the
/// pool is first used.
pub fn stay_single_threaded() {
    // an error says the pool is there already, which only a caller that used it can be told
    let started = rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build_global();
    debug_assert!(started.is_ok(), "the pool was already started");
}

/// A call running in a child process. Dropping it kills the child.
pub struct ForkedCall {
    pid: libc::pid_t,
    /// Where the child says how the call went.
    pipe: OwnedFd,
    started: Instant,
    limit: Duration,
    reaped: bool,
}

/// What is written out before a fork, so that the child doesn't write it a second time, and by the child before it ends.
fn flush_output() {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: a null stream flushes every output stream of the C library
    unsafe { libc::fflush(std::ptr::null_mut()) };
}

fn pipe() -> std::io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0; 2];
    // SAFETY: `fds` has room for the two descriptors, which are owned from here on
    unsafe {
        if libc::pipe(fds.as_mut_ptr()) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let ends = (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]));
        for fd in fds {
            libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        libc::fcntl(fds[0], libc::F_SETFL, libc::O_NONBLOCK);
        Ok(ends)
    }
}

impl Vm {
    /// Calls the function `name`, which takes nothing, in a fork of this process, for at most `limit` (see [`ForkedCall::wait`]).
    pub fn fork_call(&self, name: &str, limit: Duration) -> Result<ForkedCall, String> {
        let (read, write) = pipe().map_err(|e| format!("no pipe for the forked call: {e}"))?;
        flush_output();
        let started = Instant::now();
        // SAFETY: the child runs the call and ends with `_exit`; see the module's note on locks
        match unsafe { libc::fork() } {
            -1 => Err(format!("cannot fork: {}", std::io::Error::last_os_error())),
            0 => {
                drop(read);
                self.run_forked(name, limit, write)
            }
            pid => Ok(ForkedCall { pid, pipe: read, started, limit, reaped: false }),
        }
    }

    /// The child's side of [`Vm::fork_call`].
    fn run_forked(&self, name: &str, limit: Duration, write: OwnedFd) -> ! {
        // the child ends itself if the parent is gone before it can
        let seconds = limit.as_secs().saturating_add(5).min(u64::from(u32::MAX)) as u32;
        // SAFETY: no handler is set, so the signal ends the process
        unsafe { libc::alarm(seconds) };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // the threads of the parent's pool are not in this process: parallel loops need a pool of its own
            match rayon::ThreadPoolBuilder::new().build() {
                Ok(pool) => pool.install(|| self.call(name, &[]).map(|_| ())),
                Err(e) => Err(format!("no threads for the forked call: {e}")),
            }
        }))
        .unwrap_or_else(|_| Err("the VM panicked".to_owned()));
        flush_output();
        let mut said = vec![u8::from(result.is_ok())];
        if let Err(message) = &result {
            said.extend_from_slice(message.as_bytes());
        }
        let mut pipe = std::fs::File::from(write);
        let _ = pipe.write_all(&said);
        // SAFETY: ends the child without running destructors, which would write to the memory shared with the parent
        unsafe { libc::_exit(0) }
    }
}

impl ForkedCall {
    /// Waits for the child, killing it when its limit is over. Returns how the call ended and how long the child lived.
    pub fn wait(mut self) -> (ForkedOutcome, Duration) {
        let mut said = Vec::new();
        loop {
            let open = self.drain(&mut said);
            let mut status = 0;
            // SAFETY: `pid` is our child, not yet reaped
            let reaped = unsafe { libc::waitpid(self.pid, &mut status, libc::WNOHANG) };
            if reaped != 0 {
                self.reaped = true;
                self.drain(&mut said);
                let lived = self.started.elapsed();
                let outcome = match said.split_first() {
                    _ if reaped < 0 => ForkedOutcome::Finished(Err("the forked call was lost".to_owned())),
                    Some((&ok, message)) if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0 => {
                        ForkedOutcome::Finished(if ok == 1 { Ok(()) } else { Err(String::from_utf8_lossy(message).into_owned()) })
                    }
                    // the alarm of a child that outlived its limit
                    _ if libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGALRM && lived >= self.limit => ForkedOutcome::TimedOut,
                    _ if libc::WIFSIGNALED(status) => ForkedOutcome::Signal(libc::WTERMSIG(status)),
                    _ => ForkedOutcome::Exit(libc::WEXITSTATUS(status)),
                };
                return (outcome, lived);
            }
            let lived = self.started.elapsed();
            if lived >= self.limit {
                return (ForkedOutcome::TimedOut, lived); // the drop kills it
            }
            let slice = (self.limit - lived).min(Duration::from_millis(5)).as_millis().max(1) as libc::c_int;
            if open {
                let mut fd = libc::pollfd { fd: self.pipe.as_raw_fd(), events: libc::POLLIN, revents: 0 };
                // SAFETY: one descriptor
                unsafe { libc::poll(&mut fd, 1, slice) };
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    /// Reads what the child has said so far (a long message doesn't fit the pipe at once). Returns whether more can come.
    fn drain(&self, said: &mut Vec<u8>) -> bool {
        let mut chunk = [0u8; 4096];
        loop {
            // SAFETY: reads at most the length of `chunk` into it
            let n = unsafe { libc::read(self.pipe.as_raw_fd(), chunk.as_mut_ptr().cast(), chunk.len()) };
            match n {
                0 => return false,
                n if n > 0 => said.extend_from_slice(&chunk[..n as usize]),
                _ => return true,
            }
        }
    }
}

impl Drop for ForkedCall {
    fn drop(&mut self) {
        if !self.reaped {
            let mut status = 0;
            // SAFETY: `pid` is our child, not yet reaped
            unsafe {
                libc::kill(self.pid, libc::SIGKILL);
                libc::waitpid(self.pid, &mut status, 0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROGRAM: &str = r#"
llvm.mlir.global private @count(dense<0> : tensor<1xi64>) : !llvm.array<1 x i64>
func.func private @raise(i32) -> i32 attributes {lib = "c", cc = "c"}
func.func private @exit(i32) attributes {lib = "c", cc = "c"}
func.func @fine() {
    func.return
}
// traps when a call before it left the global written
func.func @bump() {
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    %at = llvm.mlir.addressof @count : !llvm.ptr
    %v = llvm.load %at : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %v, %zero : i64
    cf.assert %fresh, "the global was written before"
    llvm.store %one, %at : i64, !llvm.ptr
    func.return
}
func.func @fails() {
    %no = arith.constant false
    cf.assert %no, "boom"
    func.return
}
func.func @killed() {
    %signal = arith.constant 15 : i32
    %r = func.call @raise(%signal) : (i32) -> i32
    func.return
}
func.func @exits() {
    %code = arith.constant 3 : i32
    func.call @exit(%code) : (i32) -> ()
    func.return
}
func.func @spins() {
    cf.br ^loop
^loop:
    cf.br ^loop
}
func.func @parallel() {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %n = arith.constant 1000 : index
    scf.parallel (%i) = (%zero) to (%n) step (%one) {
        scf.reduce()
    }
    func.return
}
"#;

    fn loaded() -> Vm {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(PROGRAM).expect("loads");
        vm
    }

    fn forked(vm: &Vm, name: &str, limit: Duration) -> ForkedOutcome {
        vm.fork_call(name, limit).expect("forks").wait().0
    }

    const LIMIT: Duration = Duration::from_secs(20);

    #[test]
    fn a_forked_call_says_how_it_ended() {
        let vm = loaded();
        assert_eq!(forked(&vm, "fine", LIMIT), ForkedOutcome::Finished(Ok(())));
        for (name, words) in [("fails", "boom"), ("exits", "exited with code 3")] {
            match forked(&vm, name, LIMIT) {
                ForkedOutcome::Finished(Err(message)) => assert!(message.contains(words), "{name}: {message}"),
                other => panic!("{name}: {other:?}"),
            }
        }
    }

    #[test]
    fn a_crash_or_an_endless_loop_stays_in_the_child() {
        let vm = loaded();
        assert_eq!(forked(&vm, "killed", LIMIT), ForkedOutcome::Signal(libc::SIGTERM));
        let limit = Duration::from_millis(200);
        let (outcome, lived) = vm.fork_call("spins", limit).expect("forks").wait();
        assert_eq!(outcome, ForkedOutcome::TimedOut);
        assert!(lived >= limit);
        assert_eq!(forked(&vm, "fine", LIMIT), ForkedOutcome::Finished(Ok(())));
    }

    #[test]
    fn each_forked_call_starts_from_the_same_state() {
        let vm = loaded();
        for _ in 0..3 {
            assert_eq!(forked(&vm, "bump", LIMIT), ForkedOutcome::Finished(Ok(())));
        }
        // the parent's own write is what a child starts from
        vm.call("bump", &[]).expect("the first write");
        assert!(matches!(forked(&vm, "bump", LIMIT), ForkedOutcome::Finished(Err(_))));
    }

    #[test]
    fn a_parallel_loop_runs_in_a_child_of_a_process_whose_pool_has_started() {
        let vm = loaded();
        vm.call("parallel", &[]).expect("starts the pool");
        assert_eq!(forked(&vm, "parallel", LIMIT), ForkedOutcome::Finished(Ok(())));
    }
}
