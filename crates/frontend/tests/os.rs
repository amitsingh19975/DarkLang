//! Integration tests for `std.os.raw` (and the `std.os` OS abstraction stack).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_features::target::TargetSpec;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn check_with_target(target: Option<&str>, src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    if let Some(triple) = target {
        let spec: TargetSpec = triple.parse().expect("valid target triple");
        fe.set_target(spec);
    }
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file && matches!(ent.kind, EntityKind::Function(_))
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let _ = fe.run(&bodies);
    consumer.take()
}

fn run_main(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]);
    let diags = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("lower error: {e}\n{diags}")),
    };
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}

#[cfg(unix)]
#[test]
fn raw_os_pipe_write_writev_read_errno_and_file_roundtrip() {
    use std::os::unix::fs::PermissionsExt;

    let path = format!("/tmp/dark_os_raw_test_{}.tmp", std::process::id());
    let _ = std::fs::remove_file(&path);

    let src = format!(
        r#"
raw :: use std.os.raw

main :: fn() -> isize {{
    // 1. Pipe + write + writev (testing @repr(C) IoVec) + read + isatty + close
    fds := [0i32, 0i32]
    rc := unsafe {{ raw.pipe(fds.asPtr()) }}
    assert(rc == 0)
    rfd := fds[0]
    wfd := fds[1]
    assert(rfd >= 0 && wfd >= 0)
    assert(unsafe {{ raw.isatty(rfd) }} == 0)

    a := "hello, "
    b := "dark"
    c := "!"
    n0 := unsafe {{ raw.write(wfd, a.asBytes().asPtr(), a.len()) }}
    assert(n0 == 7)

    iovs := [
        raw.IoVec.{{ base = b.asBytes().asPtr(), len = b.len() }},
        raw.IoVec.{{ base = c.asBytes().asPtr(), len = c.len() }},
    ]
    n1 := unsafe {{ raw.writev(wfd, iovs.asPtr(), 2i32) }}
    assert(n1 == 5)

    buf := [0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8]
    got := unsafe {{ raw.read(rfd, buf.asPtr(), 16usize) }}
    assert(got == 12)
    assert(buf[0] == 104u8 && buf[7] == 100u8 && buf[11] == 33u8)

    assert(unsafe {{ raw.close(wfd) }} == 0)
    assert(unsafe {{ raw.close(rfd) }} == 0)

    // 2. errno / setErrno on invalid fd
    raw.setErrno(0i32)
    assert(raw.errno() == 0i32)
    bad := unsafe {{ raw.read(-1i32, buf.asPtr(), 4usize) }}
    assert(bad == -1)
    assert(raw.errno() == raw.EBADF)

    // 3. open + fcntl(F_GETFD) + pwrite + pread + lseek + ftruncate + fsync + close
    //    (verifies Apple arm64 non-variadic __open / __fcntl ABI with mode = 0o640 = 416)
    p := "{path}\0"
    flags: i32 = raw.O_CREAT | raw.O_RDWR | raw.O_TRUNC | raw.O_CLOEXEC
    fd := unsafe {{ raw.open(p.asBytes().asPtr(), flags, 416u32) }}
    assert(fd >= 0)

    fdFlags := unsafe {{ raw.fcntl(fd, raw.F_GETFD, 0isize) }}
    assert((fdFlags & raw.FD_CLOEXEC) != 0)

    msg := "abcdef"
    pw := unsafe {{ raw.pwrite(fd, msg.asBytes().asPtr(), msg.len(), 0i64) }}
    assert(pw == 6)

    assert(unsafe {{ raw.lseek(fd, 0i64, raw.SEEK_END) }} == 6i64)
    assert(unsafe {{ raw.ftruncate(fd, 4i64) }} == 0)
    assert(unsafe {{ raw.fsync(fd) }} == 0)

    rbuf := [0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8]
    pr := unsafe {{ raw.pread(fd, rbuf.asPtr(), 8usize, 0i64) }}
    assert(pr == 4)
    assert(rbuf[0] == 97u8 && rbuf[3] == 100u8)

    assert(unsafe {{ raw.close(fd) }} == 0)
    return got + pr + pw
}}
"#
    );

    let val = run_main(&src).unwrap_or_else(|e| panic!("raw_os roundtrip failed:\n{e}"));
    assert_eq!(val, Value::Int(12 + 4 + 6));

    // Verify file mode created via raw.open wasn't corrupted by arm64 variadic ABI (respecting umask)
    let meta = std::fs::metadata(&path).expect("created temp file should exist");
    let mode = meta.permissions().mode() & 0o777;
    assert!(
        (mode & 0o600) == 0o600 && (mode & 0o117) == 0,
        "unexpected file mode {mode:#o} (expected subset of 0o640 with owner rw)"
    );
    std::fs::remove_file(&path).expect("cleanup temp file");
}

#[test]
fn raw_os_requires_unsafe_for_ffi_calls() {
    let diags = check_with_target(
        Some("aarch64-apple-darwin"),
        r#"
raw :: use std.os.raw

bad :: fn() -> i32 {
    return raw.close(99i32)
}

okSafe :: fn() -> i32 {
    return raw.errno()
}
"#,
    );
    assert!(
        diags.contains("unsafe"),
        "expected unsafe diagnostic for calling raw.close without unsafe:\n{diags}"
    );
}

#[test]
fn raw_os_cross_target_branches_typecheck() {
    // Apple Darwin
    let d = check_with_target(
        Some("aarch64-apple-darwin"),
        r#"
raw :: use std.os.raw
check :: fn() -> i32 {
    assert(raw.O_CLOEXEC == 0x100_0000i32)
    assert(raw.AT_FDCWD == -2i32)
    assert(raw.EAGAIN == 35i32)
    return raw.errno()
}
"#,
    );
    assert!(d.is_empty(), "apple-darwin failed:\n{d}");

    // Linux x86_64
    let d = check_with_target(
        Some("x86_64-unknown-linux-gnu"),
        r#"
raw :: use std.os.raw
check :: fn() -> i32 {
    assert(raw.O_CLOEXEC == 0x8_0000i32)
    assert(raw.O_DIRECTORY == 0x1_0000i32)
    assert(raw.O_NOFOLLOW == 0x2_0000i32)
    assert(raw.AT_FDCWD == -100i32)
    assert(raw.EAGAIN == 11i32)
    return raw.errno()
}
"#,
    );
    assert!(d.is_empty(), "linux x86_64 failed:\n{d}");

    // Linux aarch64 (O_DIRECTORY and O_NOFOLLOW differ from x86_64)
    let d = check_with_target(
        Some("aarch64-unknown-linux-gnu"),
        r#"
raw :: use std.os.raw
check :: fn() -> i32 {
    assert(raw.O_DIRECTORY == 0x4000i32)
    assert(raw.O_NOFOLLOW == 0x8000i32)
    assert(raw.F_DUPFD_CLOEXEC == 1030i32)
    return raw.errno()
}
"#,
    );
    assert!(d.is_empty(), "linux aarch64 failed:\n{d}");

    // FreeBSD & OpenBSD
    for triple in ["x86_64-unknown-freebsd", "x86_64-unknown-openbsd"] {
        let d = check_with_target(
            Some(triple),
            r#"
raw :: use std.os.raw
check :: fn() -> i32 {
    assert(raw.O_CLOEXEC == 0x10_0000i32)
    assert(raw.EAGAIN == 35i32)
    return raw.errno()
}
"#,
        );
        assert!(d.is_empty(), "{triple} failed:\n{d}");
    }

    // Windows
    let d = check_with_target(
        Some("x86_64-pc-windows-msvc"),
        r#"
raw :: use std.os.raw
check :: fn() -> u32 {
    assert(raw.STD_OUTPUT_HANDLE == 0xFFFF_FFF5u32)
    assert(raw.FILE_TYPE_CHAR == 2u32)
    return unsafe { raw.GetLastError() }
}
"#,
    );
    assert!(d.is_empty(), "windows failed:\n{d}");
}

#[cfg(unix)]
#[test]
fn safe_os_pipe_file_dir_dup_seek_writev_and_linear_cleanup_end_to_end() {
    let base_dir = format!("/tmp/dark_safe_os_test_{}", std::process::id());
    let _ = std::fs::remove_dir_all(&base_dir);

    let src = format!(
        r#"
os :: use std.os
use std.core.mem.{{ UninitBuffer }}
use std.core.slice.{{ Slice }}
use std.core.result.{{ Result }}

/// Demonstrates zero-unsafe, zero-Ptr, zero-errno Dark OS code with `?` and linear `OwnedFd`!
runAll :: fn() -> Result(usize, os.OsError) {{
    // 1. Pipe with automatic FD_CLOEXEC + writeAll + writev + dup + read + ESPIPE error
    p := os.pipe()?
    r := p.0
    w := p.1
    defer r.closeIgnore()
    defer w.closeIgnore()

    assert(r.closeOnExec()?)
    assert(w.closeOnExec()?)
    assert(!r.isTerminal())

    // Pipes are not seekable -> structured OsErrorKind.notSeekable
    match r.seek(.start(0u64)) {{
        .ok(_) => assert(false),
        .err(e) => assert(e.kind() == .notSeekable && e.rawCode() != 0),
    }}

    w.writeAll("hi, ".asBytes())?
    parts := ["dark".asBytes(), "!".asBytes()]
    partsSl: Slice(Slice(u8)) = parts
    nv := w.writev(partsSl)?
    assert(nv == 5)

    // dup() atomically sets FD_CLOEXEC
    w2 := w.dup()?
    defer w2.closeIgnore()
    assert(w2.closeOnExec()?)
    w2.writeAll("?".asBytes())?
    w2.close()?
    w.close()?

    // Read directly into uninitialized stack buffer (zero pre-zeroing, returns exact initialized Slice(u8)!)
    buf := UninitBuffer(u8, 16).new()
    data := r.readUninit(buf.asUninit())?
    nRead := data.len()
    assert(nRead == 10)
    assert(data[0] == 104u8 && data[4] == 100u8 && data[9] == 63u8)
    // EOF once all writers are closed
    eof := r.readUninit(buf.asUninit())?
    assert(eof.len() == 0)
    r.close()?

    // 2. Directory + open + openAt (implicit View(BorrowedFd) coercion!) + pwrite/pread/seek/truncate/sync + rename + remove
    dirPath := "{base_dir}"
    os.createDir(dirPath)?

    dirFd := os.open(dirPath, os.OpenFlags.readOnly().withDirectory())?
    defer dirFd.closeIgnore()

    // openAt takes BorrowedFd; OwnedFd coerces implicitly via View(BorrowedFd)!
    f := os.openAt(dirFd, "hello.txt", os.OpenFlags.createReadWrite(), 416u32)?
    defer f.closeIgnore()
    assert(f.closeOnExec()?)

    // createNew fails with alreadyExists
    match os.openAt(dirFd, "hello.txt", os.OpenFlags.createNew()) {{
        .ok(dupF) => {{
            dupF.closeIgnore()
            assert(false)
        }},
        .err(e) => assert(e.kind() == .alreadyExists),
    }}

    pw := f.pwrite("abcdef".asBytes(), 0u64)?
    assert(pw == 6)
    endPos := f.seek(.end(0i64))?
    assert(endPos == 6u64)
    f.truncate(4u64)?
    f.sync()?

    rbuf := [0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8]
    rbufSl: Slice(u8) = rbuf
    pr := f.pread(inout rbufSl, 0u64)?
    assert(pr == 4)
    assert(rbufSl[0] == 97u8 && rbufSl[3] == 100u8)

    f.close()?
    dirFd.close()?

    os.rename("{base_dir}/hello.txt", "{base_dir}/moved.txt")?
    os.removeFile("{base_dir}/moved.txt")?
    os.removeDir(dirPath)?

    // 3. Path safety: interior NUL byte and empty path rejected before syscall
    match os.open("/tmp/bad\0path") {{
        .ok(badF) => {{ badF.closeIgnore(); assert(false) }},
        .err(e) => assert(e.kind() == .invalidInput && e.rawCode() == 0),
    }}
    match os.open("") {{
        .ok(badF) => {{ badF.closeIgnore(); assert(false) }},
        .err(e) => assert(e.kind() == .invalidInput && e.rawCode() == 0),
    }}
    match os.open("{base_dir}/missing.txt") {{
        .ok(badF) => {{ badF.closeIgnore(); assert(false) }},
        .err(e) => assert(e.kind() == .notFound),
    }}

    // 4. currentDir into UninitBuffer (zero #ir, zero pre-zeroing!)
    cwdBuf := UninitBuffer(u8, 1024).new()
    cwd := os.currentDir(cwdBuf.asUninit())?
    assert(cwd.len() > 0)

    return .ok(nRead + pr + pw)
}}

main :: fn() -> usize {{
    match runAll() {{
        .ok(v) => return v,
        .err(_) => return 0usize,
    }}
}}
"#
    );

    let val = run_main(&src).unwrap_or_else(|e| panic!("safe_os roundtrip failed:\n{e}"));
    assert_eq!(val, Value::Int(10 + 4 + 6));
    assert!(!std::path::Path::new(&base_dir).exists(), "temp dir should be cleaned up");
}

#[test]
fn safe_os_owned_fd_cannot_leak_or_double_close() {
    // 1. Forgetting to close OwnedFd is a compile error (`@drop(.explicit)`)
    let leak_diags = check_with_target(
        Some("aarch64-apple-darwin"),
        r#"
os :: use std.os
use std.core.result.{ Result }

leakFd :: fn() -> Result((), os.OsError) {
    f := os.open("/tmp/x")?
    _ = f.raw()
    return .ok(())
}
"#,
    );
    assert!(
        leak_diags.contains("close") || leak_diags.contains("explicit") || leak_diags.contains("E338"),
        "expected linear leak diagnostic for unclosed OwnedFd:\n{leak_diags}"
    );

    // 2. Missing `defer f.closeIgnore()` before `?` early-return is caught statically!
    let try_leak_diags = check_with_target(
        Some("aarch64-apple-darwin"),
        r#"
os :: use std.os
use std.core.result.{ Result }

leakOnTry :: fn() -> Result((), os.OsError) {
    f := os.open("/tmp/x")?
    f.sync()?
    f.close()?
    return .ok(())
}
"#,
    );
    assert!(
        try_leak_diags.contains("close") || try_leak_diags.contains("explicit") || try_leak_diags.contains("E338"),
        "expected linear leak diagnostic across `?` early return:\n{try_leak_diags}"
    );

    // 3. Double-closing OwnedFd is caught statically (use-after-move)!
    let double_close_diags = check_with_target(
        Some("aarch64-apple-darwin"),
        r#"
os :: use std.os
use std.core.result.{ Result }

doubleClose :: fn() -> Result((), os.OsError) {
    f := os.open("/tmp/x")?
    f.closeIgnore()
    f.closeIgnore()
    return .ok(())
}
"#,
    );
    assert!(
        !double_close_diags.is_empty(),
        "expected use-after-move diagnostic for double-closing OwnedFd"
    );
}

#[test]
fn safe_os_cross_target_branches_typecheck() {
    for triple in [
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-freebsd",
        "x86_64-unknown-openbsd",
    ] {
        let d = check_with_target(
            Some(triple),
            r#"
os :: use std.os
use std.core.result.{ Result }

check :: fn() -> Result(bool, os.OsError) {
    stdoutFd := os.BorrowedFd.stdout()
    _ = stdoutFd.isTerminal()
    p := os.pipe()?
    r := p.0
    w := p.1
    defer r.closeIgnore()
    defer w.closeIgnore()
    _ = os.OpenFlags.createWrite().toRawFlags()
    w.close()?
    r.close()?
    return .ok(true)
}
"#,
        );
        assert!(d.is_empty(), "std.os failed on {triple}:\n{d}");
    }

    let d = check_with_target(
        Some("x86_64-pc-windows-msvc"),
        r#"
os :: use std.os
use std.core.result.{ Result }

check :: fn() -> Result(bool, os.OsError) {
    stdoutFd := os.BorrowedFd.stdout()
    _ = stdoutFd.isTerminal()
    e := os.OsError.last()
    return .ok(e.kind() == .notFound)
}
"#,
    );
    assert!(d.is_empty(), "std.os failed on windows:\n{d}");
}
