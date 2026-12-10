//! Integration tests for `std.core.io` (freestanding buffered `Writer` & `Reader`) and `std.io`
//! (`File`, `fdWriter`, `fdReader`, `readToEnd`, `readFile`, `writeFile`, `IoError` + `From(OsError)`).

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

#[test]
fn core_io_buffered_writer_reader_lines_splat_counting_and_copy() {
    let src = r#"
cio :: use std.core.io
use std.core.mem.{ UninitBuffer }
use std.core.result.{ Result }
use std.core.slice.{ Slice }

runCore :: fn() -> Result(u64, cio.IoError) {
    // 1. Fixed uninitialized Writer + writeStr + writeByte + splatByte + noSpace overflow
    outBuf := UninitBuffer(u8, 12).new()
    w := cio.Writer.fixedUninit(outBuf.asUninit())
    w.writeStr("hi")?
    w.writeByte(58u8)?
    w.splatByte(45u8, 4usize)?
    w.writeStr("ok")?
    written := w.buffered()
    assert(written.len() == 9)
    assert(written[0] == 104u8 && written[2] == 58u8 && written[3] == 45u8 && written[8] == 107u8)

    // Exceeding fixed capacity returns IoErrorKind.noSpace cleanly
    match w.writeStr("12345") {
        .ok(_) => assert(false),
        .err(e) => assert(e.kind() == .noSpace),
    }

    // 2. Reader.fromStr + peekByte + readByte + readLine (CRLF & LF & trailing EOF)
    r := cio.Reader.fromStr("alpha\r\nbeta\ngamma")
    match r.peekByte()? {
        .some(b) => assert(b == 97u8),
        .none => assert(false),
    }
    lineBuf := UninitBuffer(u8, 32).new()
    match r.readLine(lineBuf.asUninit())? {
        .some(l1) => assert(l1.len() == 5 && l1[0] == 97u8 && l1[4] == 97u8),
        .none => assert(false),
    }
    match r.readLine(lineBuf.asUninit())? {
        .some(l2) => assert(l2.len() == 4 && l2[0] == 98u8 && l2[3] == 97u8),
        .none => assert(false),
    }
    match r.readLine(lineBuf.asUninit())? {
        .some(l3) => assert(l3.len() == 5 && l3[0] == 103u8 && l3[4] == 97u8),
        .none => assert(false),
    }
    match r.readLine(lineBuf.asUninit())? {
        .none => {},
        .some(_) => assert(false),
    }

    // 3. readExactUninit + unexpectedEof + skip (zero pre-zeroing!)
    r2 := cio.Reader.fromStr("abcdef")
    assert(r2.skip(2usize)? == 2usize)
    exactBuf := UninitBuffer(u8, 3).new()
    exactSl := r2.readExactUninit(exactBuf.asUninit())?
    assert(exactSl.len() == 3 && exactSl[0] == 99u8 && exactSl[2] == 101u8)
    match r2.readExactUninit(exactBuf.asUninit()) {
        .ok(_) => assert(false),
        .err(e) => assert(e.isEof()),
    }

    // 4. CountingWriter + io.copy (with a buffered CountingWriter!)
    counter := cio.CountingWriter.new()
    cBuf := UninitBuffer(u8, 4).new()
    cw := counter.writer(unsafe { cBuf.assumeInitSlice() })
    srcR := cio.Reader.fromStr("streaming copy test!")
    copied := cio.copy(inout srcR, inout cw)?
    cw.flush()?
    assert(copied == 20u64)
    assert(counter.count() == 20u64)

    return .ok(copied + written.len().to(u64))
}

main :: fn() -> u64 {
    match runCore() {
        .ok(v) => return v,
        .err(_) => return 0u64,
    }
}
"#;
    let val = run_main(src).unwrap_or_else(|e| panic!("core_io test failed:\n{e}"));
    assert_eq!(val, Value::Int(20 + 9));
}

#[cfg(unix)]
#[test]
fn std_io_file_buffered_writev_read_lines_copy_and_read_write_file_end_to_end() {
    let dir = format!("/tmp/dark_std_io_test_{}", std::process::id());
    let _ = std::fs::remove_dir_all(&dir);

    let src = format!(
        r#"
io :: use std.io
os :: use std.os
use std.core.mem.{{ UninitBuffer }}
use std.core.result.{{ Result }}
use std.vec.{{ Vec }}

runIo :: fn() -> Result(u64, io.IoError) {{
    os.createDir("{dir}")?

    // 1. Buffered File.create + tiny 4-byte buffer forcing vectored writev drains + flush + close
    fOut := io.File.create("{dir}/lines.txt")?
    defer fOut.closeIgnore()
    wBuf := UninitBuffer(u8, 4).new()
    w := fOut.writer(wBuf.asUninit())
    w.writeStr("one\n")?
    w.writeStr("two\r\n")?
    w.splatByte(122u8, 5usize)?
    w.writeByte(10u8)?
    w.flush()?
    fOut.sync()?
    fOut.close()?

    // 2. Buffered File.open + tiny 5-byte read buffer + readLine across refills
    fIn := io.File.open("{dir}/lines.txt")?
    defer fIn.closeIgnore()
    rBuf := UninitBuffer(u8, 5).new()
    r := fIn.reader(rBuf.asUninit())
    lineBuf := UninitBuffer(u8, 32).new()

    match r.readLine(lineBuf.asUninit())? {{
        .some(l) => assert(l.len() == 3 && l[0] == 111u8),
        .none => assert(false),
    }}
    match r.readLine(lineBuf.asUninit())? {{
        .some(l) => assert(l.len() == 3 && l[0] == 116u8),
        .none => assert(false),
    }}
    match r.readLine(lineBuf.asUninit())? {{
        .some(l) => assert(l.len() == 5 && l[0] == 122u8 && l[4] == 122u8),
        .none => assert(false),
    }}
    match r.readLine(lineBuf.asUninit())? {{
        .none => {{}},
        .some(_) => assert(false),
    }}
    fIn.close()?

    // 3. Streaming File -> File via io.copy
    srcFile := io.File.open("{dir}/lines.txt")?
    defer srcFile.closeIgnore()
    dstFile := io.File.create("{dir}/copied.txt")?
    defer dstFile.closeIgnore()
    copyRBuf := UninitBuffer(u8, 8).new()
    copyWBuf := UninitBuffer(u8, 8).new()
    cr := srcFile.reader(copyRBuf.asUninit())
    cw := dstFile.writer(copyWBuf.asUninit())
    copied := io.copy(inout cr, inout cw)?
    cw.flush()?
    dstFile.close()?
    srcFile.close()?
    assert(copied == 15u64)

    // 4. writeFile + readFile into Vec(u8)
    io.writeFile("{dir}/quick.txt", "dark-lang io!".asBytes())?
    contents := Vec(u8).new()
    nQuick := io.readFile("{dir}/quick.txt", inout contents)?
    assert(nQuick == 13usize && contents.len() == 13usize)
    assert(contents[0] == 100u8 && contents[12] == 33u8)

    // 5. Buffered fdWriter + fdReader over os.pipe() (testing OsError -> IoError `?` conversion!)
    pair := os.pipe()?
    pr := pair.0
    pw := pair.1
    defer pr.closeIgnore()
    defer pw.closeIgnore()
    pwBuf := UninitBuffer(u8, 4).new()
    pipeW := io.fdWriter(pw, pwBuf.asUninit())
    pipeW.writeStr("pipe-buffered-stream")?
    pipeW.flush()?
    pw.close()?

    prBuf := UninitBuffer(u8, 6).new()
    pipeR := io.fdReader(pr, prBuf.asUninit())
    pipeData := Vec(u8).new()
    nPipe := io.readToEnd(inout pipeR, inout pipeData)?
    assert(nPipe == 20usize && pipeData[0] == 112u8 && pipeData[19] == 109u8)
    pr.close()?

    // 6. Missing file converts OsError(notFound) -> IoError(notFound) with raw OS error code
    match io.File.open("{dir}/does_not_exist.txt") {{
        .ok(bad) => {{ bad.closeIgnore(); assert(false) }},
        .err(e) => assert(e.kind() == .notFound && e.rawCode() != 0),
    }}

    os.removeFile("{dir}/lines.txt")?
    os.removeFile("{dir}/copied.txt")?
    os.removeFile("{dir}/quick.txt")?
    os.removeDir("{dir}")?

    return .ok(copied + nQuick.to(u64) + nPipe.to(u64))
}}

main :: fn() -> u64 {{
    match runIo() {{
        .ok(v) => return v,
        .err(_) => return 0u64,
    }}
}}
"#
    );

    let val = run_main(&src).unwrap_or_else(|e| panic!("std_io roundtrip failed:\n{e}"));
    assert_eq!(val, Value::Int(15 + 13 + 20));
    assert!(!std::path::Path::new(&dir).exists(), "temp dir should be cleaned up");
}

#[test]
fn std_io_file_linear_drop_prevents_leak_and_double_close() {
    let leak = check_with_target(
        Some("aarch64-apple-darwin"),
        r#"
io :: use std.io
use std.core.result.{ Result }

badLeak :: fn() -> Result((), io.IoError) {
    f := io.File.open("/tmp/x")?
    f.sync()?
    return .ok(())
}
"#,
    );
    assert!(
        leak.contains("close") || leak.contains("explicit") || leak.contains("E338"),
        "expected linear leak diagnostic for unclosed File:\n{leak}"
    );

    let dbl = check_with_target(
        Some("aarch64-apple-darwin"),
        r#"
io :: use std.io
use std.core.result.{ Result }

badDouble :: fn() -> Result((), io.IoError) {
    f := io.File.open("/tmp/x")?
    f.closeIgnore()
    f.closeIgnore()
    return .ok(())
}
"#,
    );
    assert!(!dbl.is_empty(), "expected use-after-move diagnostic for double-closing File");
}

#[test]
fn std_io_cross_target_typecheck() {
    for triple in [
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-freebsd",
        "x86_64-unknown-openbsd",
        "x86_64-pc-windows-msvc",
    ] {
        let d = check_with_target(
            Some(triple),
            r#"
io :: use std.io
use std.core.mem.{ UninitBuffer }
use std.core.result.{ Result }

check :: fn() -> Result(usize, io.IoError) {
    buf := UninitBuffer(u8, 64).new()
    w := io.stdoutWriter(buf.asUninit())
    w.writeStr("ok")?
    w.flush()?
    return .ok(w.bufferedLen())
}
"#,
        );
        assert!(d.is_empty(), "std.io failed on {triple}:\n{d}");
    }
}
