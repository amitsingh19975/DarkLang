//! Termination isolation for VM and JIT execution (Layers 1, 2, and 3).
//!
//! - **Layers 1 & 2 (in-process)**: intercepts `exit`, `_exit`, `_Exit`, `quick_exit`, `ExitProcess`, and `abort` in
//!   both the VM interpreter and ORC JIT (`NativeGuard`), recording a structured [`Termination`] instead of terminating
//!   the host compiler, LSP, or test runner.
//! - **Layer 3 (subprocess)**: runs a module in a child worker process so that even raw kernel syscalls (`exit_group`
//!   in `asm.block`), hardware faults (`SIGSEGV` / `SIGILL` / `SIGBUS` / `SIGFPE`), or infinite loops cannot terminate
//!   or hang the host process.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use dark_lang_common::index::Index as _;

use crate::parser::ir::attr::AttrValue;
use crate::parser::ir::context::Context;
use crate::parser::ir::module::Module;

use super::{CallOutcome, Value, Vm, heap};

/// Terminating libc/OS functions intercepted by the VM and JIT so guest programs cannot terminate the host process.
pub const EXIT_NAMES: [&str; 6] = [
    "exit",
    "_exit",
    "_Exit",
    "quick_exit",
    "abort",
    "ExitProcess",
];

/// Whether `name` is an intercepted process-terminating function (`exit`, `_exit`, `_Exit`, `quick_exit`, `abort`, `ExitProcess`).
pub fn is_exit_function(name: &str) -> bool {
    EXIT_NAMES.contains(&name)
}

/// How a guest call terminated prematurely instead of returning normally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Termination {
    /// Guest called `exit(code)`, `_exit(code)`, `_Exit(code)`, `quick_exit(code)`, or `ExitProcess(code)`.
    Exit(i32),
    /// Guest called `abort()`.
    Abort,
}

thread_local! {
    /// Structured termination recorded by the most recent VM call on this thread (`exit`, `abort`, etc.).
    static LAST_TERMINATION: RefCell<Option<Termination>> = const { RefCell::new(None) };
}

/// Records the structured termination for the current VM call on this thread.
pub fn set_termination(term: Termination) {
    LAST_TERMINATION.with(|t| *t.borrow_mut() = Some(term));
}

/// Takes and clears the structured termination recorded on this thread, if any.
pub fn take_termination() -> Option<Termination> {
    LAST_TERMINATION.with(|t| t.borrow_mut().take())
}

/// Clears any pending structured termination on this thread.
pub fn clear_termination() {
    LAST_TERMINATION.with(|t| *t.borrow_mut() = None);
}

/// Stops native code that called an intercepted terminating function, trapping back to the active `NativeGuard`.
pub fn trap_termination(termination: Termination, message: String) -> ! {
    let fallback_code = match termination {
        Termination::Exit(code) => code,
        Termination::Abort => 134,
    };
    heap::trap_trapped(
        heap::Trapped {
            message,
            site: None,
            report: None,
            termination: Some(termination),
            stack: super::track::native_stack_of(128),
        },
        fallback_code,
    )
}

/// Native JIT shim for `exit`, `_exit`, `_Exit`, `quick_exit`, and `ExitProcess`.
pub unsafe extern "C" fn native_exit(code: i32) -> ! {
    trap_termination(Termination::Exit(code), format!("program exited with code {code}"))
}

/// Native JIT shim for `abort`.
pub unsafe extern "C" fn native_abort() -> ! {
    trap_termination(Termination::Abort, "program aborted".to_owned())
}

/// CLI flag recognized by worker executables (such as `dark`) to enter [`run_worker`].
pub const WORKER_ARG: &str = "--internal-vm-worker";

/// Magic sentinel delimiting guest `stdout` from the worker's framed response on `stdout`.
const RESPONSE_MAGIC: &[u8] = b"\x00DARK_VM_RES_V1\x00";

/// Outcome of an isolated subprocess VM run.
#[derive(Clone, Debug, PartialEq)]
pub enum IsolatedOutcome {
    /// Guest function returned normally.
    Return(Value),
    /// Guest terminated with an exit status (either intercepted `exit` or raw OS `_exit`/`exit_group`).
    Exit(i32),
    /// Guest terminated via `abort()` or `SIGABRT`.
    Abort,
    /// Guest process was killed by an OS signal (Unix signal number, e.g. `SIGSEGV`, `SIGILL`, `SIGBUS`, `SIGFPE`).
    Signal(i32),
    /// Guest exceeded its wall-clock timeout and was killed.
    Timeout,
    /// VM load, verification, runtime error, or panic.
    Error(String),
}

/// Result of an isolated subprocess VM run, including captured guest output.
#[derive(Clone, Debug, PartialEq)]
pub struct IsolatedRun {
    pub outcome: IsolatedOutcome,
    pub stdout: String,
    pub stderr: String,
}

/// Heuristic: whether DIL IR text contains constructs (`asm.block`, `llvm.inline_asm`, `cc = "naked"`,
/// `llvm.unreachable`) that may bypass in-process libc interception and warrant Layer 3 subprocess isolation.
pub fn needs_subprocess_text(ir_source: &str) -> bool {
    ir_source.contains("asm.block")
        || ir_source.contains("llvm.inline_asm")
        || ir_source.contains("cc = \"naked\"")
        || ir_source.contains("llvm.unreachable")
}

/// Heuristic: whether a parsed DIL [`Module`] contains constructs warranting Layer 3 subprocess isolation:
/// - `asm.block` that accesses memory or has side effects (register-pure ALU blocks stay in-process);
/// - `llvm.inline_asm`, `llvm.unreachable`, or `cc = "naked"`;
/// - external library declarations (`lib = "..."`) whose symbol is neither VM-intercepted (`malloc`/`exit`/...) nor
///   marked `noexit` or `pure`.
pub fn needs_subprocess_module(ctx: &Context, module: &Module) -> bool {
    let cc_key = module.attr_key("cc");
    let lib_key = module.attr_key("lib");
    let sym_key = module.attr_key("symbol");
    let noexit_key = module.attr_key("noexit");
    let pure_key = module.attr_key("pure");
    for op in module.ops.keys() {
        let data = module.op(op);
        let name = module.get_string(data.name);
        if name == "asm.block" {
            // Decide in O(1) from the `OpFlags` stamped onto `asm.block` at IR construction /
            // `PurityPass`: only register-pure blocks (PURE and no load/store/call/return/noreturn/
            // trap/indirect-branch flags) stay in-process.
            let flags = data.flags;
            if !flags.contains(crate::parser::ir::flags::OpFlags::PURE)
                || flags.intersects(crate::parser::passes::asm_to_llvm::ASM_SUBPROCESS_FLAGS)
            {
                return true;
            }
            continue;
        }
        if matches!(name, "llvm.inline_asm" | "llvm.unreachable") {
            return true;
        }
        if name == "func.func"
            && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs)
        {
            let mut has_lib = false;
            let mut has_noexit_or_pure = false;
            let mut symbol: Option<&str> = None;
            for &(k, v) in items.iter() {
                if k == cc_key
                    && matches!(
                        ctx.get_attr(v),
                        Some(AttrValue::Str(s, _)) if module.get_string(*s) == "naked"
                    )
                {
                    return true;
                }
                if k == lib_key {
                    has_lib = true;
                } else if k == noexit_key || k == pure_key {
                    has_noexit_or_pure = true;
                } else if k == sym_key
                    && let Some(AttrValue::Str(s, _)) = ctx.get_attr(v)
                {
                    symbol = Some(module.get_string(*s));
                }
            }
            if has_lib && !has_noexit_or_pure {
                let sym = symbol.unwrap_or_else(|| {
                    if data.sym_name.is_valid() {
                        module.get_ident(data.sym_name)
                    } else {
                        ""
                    }
                });
                if !heap::is_heap_function(sym) && !is_exit_function(sym) {
                    return true;
                }
            }
        }
    }
    false
}

/// Runs `entry(args)` of `ir_source` inside a child process launched from `worker_exe` with [`WORKER_ARG`].
pub fn run_isolated(
    worker_exe: &Path,
    ir_source: &str,
    entry: &str,
    args: &[Value],
    timeout: Option<Duration>,
) -> Result<IsolatedRun, String> {
    let mut cmd = Command::new(worker_exe);
    cmd.arg(WORKER_ARG);
    run_isolated_command(cmd, ir_source, entry, args, timeout)
}

/// Runs `entry(args)` of `ir_source` inside a child process configured by `cmd` (whose entry calls [`run_worker`]).
pub fn run_isolated_command(
    mut cmd: Command,
    ir_source: &str,
    entry: &str,
    args: &[Value],
    timeout: Option<Duration>,
) -> Result<IsolatedRun, String> {
    let payload = encode_request(entry, args, ir_source)?;
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn isolated VM worker: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        // Ignore broken pipe if child exited before reading everything.
        let _ = stdin.write_all(&payload);
    }

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let mut timed_out = false;
    let status = match timeout {
        None => child
            .wait()
            .map_err(|e| format!("failed waiting for isolated VM worker: {e}"))?,
        Some(limit) => {
            let start = Instant::now();
            let mut sleep_ms = 1u64;
            loop {
                match child
                    .try_wait()
                    .map_err(|e| format!("failed polling isolated VM worker: {e}"))?
                {
                    Some(status) => break status,
                    None if start.elapsed() >= limit => {
                        timed_out = true;
                        let _ = child.kill();
                        break child
                            .wait()
                            .map_err(|e| format!("failed reaping timed-out VM worker: {e}"))?;
                    }
                    None => {
                        std::thread::sleep(Duration::from_millis(sleep_ms));
                        sleep_ms = (sleep_ms * 2).min(10);
                    }
                }
            }
        }
    };

    let raw_out = out_reader.join().unwrap_or_default();
    let raw_err = err_reader.join().unwrap_or_default();
    let stderr = String::from_utf8_lossy(&raw_err).into_owned();

    if timed_out {
        return Ok(IsolatedRun {
            outcome: IsolatedOutcome::Timeout,
            stdout: String::from_utf8_lossy(&raw_out).into_owned(),
            stderr,
        });
    }

    if let Some(pos) = find_last_subslice(&raw_out, RESPONSE_MAGIC) {
        let guest_stdout = String::from_utf8_lossy(&raw_out[..pos]).into_owned();
        let frame = &raw_out[pos + RESPONSE_MAGIC.len()..];
        let outcome = decode_response(frame)?;
        return Ok(IsolatedRun {
            outcome,
            stdout: guest_stdout,
            stderr,
        });
    }

    // Worker terminated before writing a response frame (raw syscall exit, signal crash, or OS abort).
    let stdout = String::from_utf8_lossy(&raw_out).into_owned();
    let outcome = status_to_outcome(status);
    Ok(IsolatedRun {
        outcome,
        stdout,
        stderr,
    })
}

/// Worker-side entry point: reads one request from `stdin`, executes it on a fresh [`Vm`], and writes the framed
/// [`IsolatedOutcome`] to `stdout`.
pub fn run_worker() {
    run_worker_with(|_| {});
}

/// Like [`run_worker`], allowing the host binary to configure the worker's [`Vm`] (e.g. attach an `AsmJit`).
pub fn run_worker_with(configure: impl FnOnce(&Vm)) {
    let mut input = Vec::new();
    let outcome = match std::io::stdin().read_to_end(&mut input) {
        Err(e) => IsolatedOutcome::Error(format!("worker failed reading stdin: {e}")),
        Ok(_) => match decode_request(&input) {
            Err(e) => IsolatedOutcome::Error(e),
            Ok((entry, args, ir_source)) => {
                let vm = Vm::new();
                vm.set_leak_report(false);
                configure(&vm);
                match vm.add_source(&ir_source) {
                    Err(e) => IsolatedOutcome::Error(e),
                    Ok(_) => match vm.call_isolated(&entry, &args) {
                        CallOutcome::Return(v) => IsolatedOutcome::Return(v),
                        CallOutcome::Exit(code) => IsolatedOutcome::Exit(code),
                        CallOutcome::Abort => IsolatedOutcome::Abort,
                        CallOutcome::Error(e) => IsolatedOutcome::Error(e),
                    },
                }
            }
        },
    };
    let mut frame = Vec::new();
    frame.extend_from_slice(RESPONSE_MAGIC);
    encode_response(&outcome, &mut frame);
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(&frame);
    let _ = stdout.flush();
}

#[cfg(unix)]
fn status_to_outcome(status: std::process::ExitStatus) -> IsolatedOutcome {
    use std::os::unix::process::ExitStatusExt;
    if let Some(sig) = status.signal() {
        if sig == libc::SIGABRT {
            IsolatedOutcome::Abort
        } else {
            IsolatedOutcome::Signal(sig)
        }
    } else if let Some(code) = status.code() {
        IsolatedOutcome::Exit(code)
    } else {
        IsolatedOutcome::Error("isolated VM worker terminated with unknown status".into())
    }
}

#[cfg(not(unix))]
fn status_to_outcome(status: std::process::ExitStatus) -> IsolatedOutcome {
    if let Some(code) = status.code() {
        IsolatedOutcome::Exit(code)
    } else {
        IsolatedOutcome::Error("isolated VM worker terminated with unknown status".into())
    }
}

fn find_last_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .rposition(|w| w == needle)
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> Result<(), String> {
    let len = u32::try_from(bytes.len()).map_err(|_| "payload exceeds 4 GiB".to_owned())?;
    push_u32(buf, len);
    buf.extend_from_slice(bytes);
    Ok(())
}

fn read_u8(slice: &mut &[u8]) -> Result<u8, String> {
    let (&b, rest) = slice
        .split_first()
        .ok_or_else(|| "truncated isolated VM frame".to_owned())?;
    *slice = rest;
    Ok(b)
}

fn read_u32(slice: &mut &[u8]) -> Result<u32, String> {
    if slice.len() < 4 {
        return Err("truncated isolated VM frame".into());
    }
    let (head, rest) = slice.split_at(4);
    *slice = rest;
    Ok(u32::from_le_bytes(head.try_into().unwrap()))
}

fn read_i32(slice: &mut &[u8]) -> Result<i32, String> {
    read_u32(slice).map(|v| v as i32)
}

fn read_u64(slice: &mut &[u8]) -> Result<u64, String> {
    if slice.len() < 8 {
        return Err("truncated isolated VM frame".into());
    }
    let (head, rest) = slice.split_at(8);
    *slice = rest;
    Ok(u64::from_le_bytes(head.try_into().unwrap()))
}

fn read_string(slice: &mut &[u8]) -> Result<String, String> {
    let len = read_u32(slice)? as usize;
    if slice.len() < len {
        return Err("truncated isolated VM string".into());
    }
    let (head, rest) = slice.split_at(len);
    *slice = rest;
    String::from_utf8(head.to_vec()).map_err(|e| format!("invalid UTF-8 in isolated VM frame: {e}"))
}

fn encode_value(val: &Value, buf: &mut Vec<u8>) -> Result<(), String> {
    match val {
        Value::Int(i) => {
            buf.push(0);
            buf.extend_from_slice(&i.to_le_bytes());
        }
        Value::Float(f) => {
            buf.push(1);
            buf.extend_from_slice(&f.to_bits().to_le_bytes());
        }
        Value::Wide(w) => {
            buf.push(2);
            let hex = w.to_string_radix(16);
            push_bytes(buf, hex.as_bytes())?;
        }
        other => {
            return Err(format!(
                "isolated VM transport currently supports scalar values, got {other:?}"
            ));
        }
    }
    Ok(())
}

fn decode_value(slice: &mut &[u8]) -> Result<Value, String> {
    match read_u8(slice)? {
        0 => Ok(Value::Int(read_u64(slice)? as i64)),
        1 => Ok(Value::Float(f64::from_bits(read_u64(slice)?))),
        2 => {
            let hex = read_string(slice)?;
            let int = rug::Integer::from_str_radix(&hex, 16)
                .map_err(|e| format!("invalid wide integer in isolated VM frame: {e}"))?;
            Ok(Value::Wide(std::sync::Arc::new(int)))
        }
        tag => Err(format!("unknown isolated VM value tag {tag}")),
    }
}

fn encode_request(entry: &str, args: &[Value], ir_source: &str) -> Result<Vec<u8>, String> {
    let mut buf = Vec::with_capacity(ir_source.len() + entry.len() + 32);
    push_bytes(&mut buf, entry.as_bytes())?;
    let n = u32::try_from(args.len()).map_err(|_| "too many arguments".to_owned())?;
    push_u32(&mut buf, n);
    for arg in args {
        encode_value(arg, &mut buf)?;
    }
    push_bytes(&mut buf, ir_source.as_bytes())?;
    Ok(buf)
}

fn decode_request(mut slice: &[u8]) -> Result<(String, Vec<Value>, String), String> {
    let entry = read_string(&mut slice)?;
    let n = read_u32(&mut slice)? as usize;
    let mut args = Vec::with_capacity(n);
    for _ in 0..n {
        args.push(decode_value(&mut slice)?);
    }
    let ir_source = read_string(&mut slice)?;
    Ok((entry, args, ir_source))
}

fn encode_response(outcome: &IsolatedOutcome, buf: &mut Vec<u8>) {
    match outcome {
        IsolatedOutcome::Return(v) => {
            let mut val_buf = Vec::new();
            if encode_value(v, &mut val_buf).is_ok() {
                buf.push(0);
                buf.extend_from_slice(&val_buf);
            } else {
                buf.push(3);
                let msg = format!("{v:?}");
                let _ = push_bytes(buf, msg.as_bytes());
            }
        }
        IsolatedOutcome::Exit(code) => {
            buf.push(1);
            buf.extend_from_slice(&code.to_le_bytes());
        }
        IsolatedOutcome::Abort => {
            buf.push(2);
        }
        IsolatedOutcome::Error(msg) => {
            buf.push(3);
            let _ = push_bytes(buf, msg.as_bytes());
        }
        IsolatedOutcome::Signal(sig) => {
            buf.push(4);
            buf.extend_from_slice(&sig.to_le_bytes());
        }
        IsolatedOutcome::Timeout => {
            buf.push(5);
        }
    }
}

fn decode_response(mut slice: &[u8]) -> Result<IsolatedOutcome, String> {
    match read_u8(&mut slice)? {
        0 => Ok(IsolatedOutcome::Return(decode_value(&mut slice)?)),
        1 => Ok(IsolatedOutcome::Exit(read_i32(&mut slice)?)),
        2 => Ok(IsolatedOutcome::Abort),
        3 => Ok(IsolatedOutcome::Error(read_string(&mut slice)?)),
        4 => Ok(IsolatedOutcome::Signal(read_i32(&mut slice)?)),
        5 => Ok(IsolatedOutcome::Timeout),
        tag => Err(format!("unknown isolated VM response tag {tag}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_WORKER_ENV: &str = "DARK_VM_ISOLATE_TEST_WORKER";

    fn spawn_test_worker(ir: &str, entry: &str, args: &[Value], timeout: Option<Duration>) -> IsolatedRun {
        let exe = std::env::current_exe().expect("test executable");
        let mut cmd = Command::new(exe);
        cmd.arg("--exact")
            .arg("vm::isolate::tests::test_worker_entrypoint")
            .arg("--nocapture")
            .env(TEST_WORKER_ENV, "1");
        run_isolated_command(cmd, ir, entry, args, timeout).expect("isolated run")
    }

    #[test]
    fn test_worker_entrypoint() {
        if std::env::var_os(TEST_WORKER_ENV).is_none() {
            return;
        }
        run_worker_with(|vm| {
            // Host hooks that deliberately bypass Layer 1 to test Layer 3 OS-level crash/exit isolation.
            vm.add_host_function("raw_os_exit", |args| {
                let code = args.first().and_then(|v| v.int().ok()).unwrap_or(0) as i32;
                // SAFETY: intentionally terminates the isolated child worker process.
                unsafe { libc::_exit(code) }
            })
            .unwrap();
            #[cfg(unix)]
            vm.add_host_function("raw_os_sigsegv", |_| {
                // SAFETY: intentionally sends SIGSEGV with default handler to the isolated child worker process.
                unsafe {
                    libc::signal(libc::SIGSEGV, libc::SIG_DFL);
                    libc::raise(libc::SIGSEGV);
                }
                Ok(Value::Int(0))
            })
            .unwrap();
        });
    }

    #[test]
    fn layer3_isolates_return_exit_abort_raw_exit_crash_and_timeout() {
        // 1. Normal return
        let res = spawn_test_worker(
            "func.func @add(%a: i64, %b: i64) -> i64 {\n %r = arith.addi %a, %b : i64\n func.return %r : i64\n}",
            "add",
            &[Value::Int(20), Value::Int(22)],
            Some(Duration::from_secs(5)),
        );
        assert_eq!(res.outcome, IsolatedOutcome::Return(Value::Int(42)));

        // 2. Intercepted exit(7) & abort()
        let res = spawn_test_worker(
            "func.func private @exit(i32) attributes {lib = \"c\", cc = \"c\"}\n\
             func.func @go() {\n %c = arith.constant 7 : i32\n func.call @exit(%c) : (i32) -> ()\n func.return\n}",
            "go",
            &[],
            Some(Duration::from_secs(5)),
        );
        assert_eq!(res.outcome, IsolatedOutcome::Exit(7));

        let res = spawn_test_worker(
            "func.func private @abort() attributes {lib = \"c\", cc = \"c\"}\n\
             func.func @go() {\n func.call @abort() : () -> ()\n func.return\n}",
            "go",
            &[],
            Some(Duration::from_secs(5)),
        );
        assert_eq!(res.outcome, IsolatedOutcome::Abort);

        // 3. Raw OS _exit(99) (simulating an asm.block raw exit_group syscall)
        let res = spawn_test_worker(
            "func.func private @raw_os_exit(i32)\n\
             func.func @go() {\n %c = arith.constant 99 : i32\n func.call @raw_os_exit(%c) : (i32) -> ()\n func.return\n}",
            "go",
            &[],
            Some(Duration::from_secs(5)),
        );
        assert_eq!(res.outcome, IsolatedOutcome::Exit(99));

        // 4. Raw OS signal crash (SIGSEGV)
        #[cfg(unix)]
        {
            let res = spawn_test_worker(
                "func.func private @raw_os_sigsegv()\n\
                 func.func @go() {\n func.call @raw_os_sigsegv() : () -> ()\n func.return\n}",
                "go",
                &[],
                Some(Duration::from_secs(5)),
            );
            assert_eq!(res.outcome, IsolatedOutcome::Signal(libc::SIGSEGV));
        }

        // 5. Infinite loop timeout
        let res = spawn_test_worker(
            "func.func @spin() {\n cf.br ^loop\n^loop:\n cf.br ^loop\n}",
            "spin",
            &[],
            Some(Duration::from_millis(150)),
        );
        assert_eq!(res.outcome, IsolatedOutcome::Timeout);
    }

    #[test]
    fn noexit_and_pure_avoid_subprocess_and_roundtrip_in_dilm_interface() {
        use crate::parser::ir::dilm::{Bodies, DilmFile, Roots, write};
        use crate::testing::convert::run as parse;

        // 1. Subprocess heuristic on external declarations
        let p = parse("func.func private @ext(i32) -> i32 attributes {lib = \"foo\", cc = \"c\"}");
        assert!(needs_subprocess_module(&p.ctx, &p.module), "unmarked extern needs subprocess");

        let p = parse("func.func private @ext(i32) -> i32 attributes {lib = \"foo\", cc = \"c\", noexit}");
        assert!(!needs_subprocess_module(&p.ctx, &p.module), "noexit extern stays in-process");

        let p = parse("func.func private @ext(i32) -> i32 attributes {lib = \"m\", cc = \"c\", pure}");
        assert!(!needs_subprocess_module(&p.ctx, &p.module), "pure extern implies noexit and stays in-process");

        let p = parse("func.func private @exit(i32) attributes {lib = \"c\", cc = \"c\"}");
        assert!(!needs_subprocess_module(&p.ctx, &p.module), "intercepted exit stays in-process");

        // 2. `.dilm` interface & index preserve `noexit` (and `pure` implies `noexit`)
        let lib = parse(
            "func.func @plain() -> i32 {\n %c = arith.constant 1 : i32\n func.return %c : i32\n}\n\
             func.func @safe() -> i32 attributes {noexit} {\n %c = arith.constant 2 : i32\n func.return %c : i32\n}\n\
             func.func @calc() -> i32 attributes {pure} {\n %c = arith.constant 3 : i32\n func.return %c : i32\n}\n\
             func.func private @c_safe(i32) -> i32 attributes {lib = \"c\", cc = \"c\", noexit}",
        );
        let file = DilmFile::open(write(&lib.ctx, &lib.module).unwrap()).unwrap();
        assert!(!file.item("plain").unwrap().noexit);
        assert!(file.item("safe").unwrap().noexit);
        assert!(file.item("calc").unwrap().noexit);
        assert!(file.item("c_safe").unwrap().noexit);

        // Linking interfaces-only preserves `noexit` on the decoded declaration
        let mut main = parse("func.func @go() -> i32 {\n %c = arith.constant 0 : i32\n func.return %c : i32\n}");
        main.module.link_dilm_with(&main.ctx, &file, "lib", Roots::All, Bodies::None).unwrap();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&main.ctx, &main.module)
            .unwrap();
        assert!(text.contains("noexit"), "linked dilm interface must preserve noexit:\n{text}");
        assert!(!needs_subprocess_module(&main.ctx, &main.module), "linked noexit/pure interfaces stay in-process");

        // 3. Register-pure asm stays in-process; memory-accessing or effectful asm needs subprocess
        let p = parse(
            "func.func @pure_alu(%a: i64, %b: i64) -> i64 attributes {pure} {\n\
             %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) { adds x0, x0, x1 }\n\
             func.return %r : i64\n}",
        );
        assert!(!needs_subprocess_module(&p.ctx, &p.module), "register-pure asm stays in-process");

        let p = parse(
            "func.func @mem_load(%p: i64) -> i64 attributes {pure} {\n\
             %r = asm.block aarch64 ins(x1 = %p) outs(x0 : i64) { ldr x0, [x1] }\n\
             func.return %r : i64\n}",
        );
        assert!(needs_subprocess_module(&p.ctx, &p.module), "memory-reading asm needs subprocess");

        let p = parse(
            "func.func @trap() {\n asm.block aarch64 { svc #0 }\n func.return\n}",
        );
        assert!(needs_subprocess_module(&p.ctx, &p.module), "syscall asm needs subprocess");
    }
}
