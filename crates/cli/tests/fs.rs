//! Real OS filesystem integration tests for `std.fs` under both VM (`--no-jit`) and JIT (`--jit-eager`).

use std::process::Command;

fn run_dark(name: &str, source: &str, mode: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-{name}-{}-{mode}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let mut command = Command::new(env!("CARGO_BIN_EXE_dark"));
    command.arg(&file).args(["--lib-dir", lib, "--run", "main", mode]);
    let out = command.output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(
        out.status.success(),
        "{mode} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn fs_full_lifecycle_works() {
    let base = std::env::temp_dir().join(format!("dark-std-fs-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let base_str = base.to_string_lossy().replace('\\', "/");

    let src = format!(
        r#"
use std.io.{{ println }}
fs :: use std.fs

main :: fn() -> i64 {{
    root := "{base_str}"
    nested := "{base_str}/a/b/c"

    // 1. createDirAll & metadata / isDir / exists
    assert(fs.createDirAll(nested) is .ok(_))
    assert(fs.exists(nested))
    assert(fs.isDir(nested))
    assert(!fs.isFile(nested))

    // 2. write, append, readToString, read, metadata
    f1 := "{base_str}/a/b/c/hello.txt"
    assert(fs.write(f1, "hello ") is .ok(_))
    assert(fs.append(f1, "dark!") is .ok(_))
    assert(fs.isFile(f1))

    txt := match fs.readToString(f1) {{
        .ok(s) => s,
        .err(_) => return 10,
    }}
    assert(txt == "hello dark!")
    assert("hello dark!" == txt)
    assert(txt != "other")

    m1 := match fs.metadata(f1) {{
        .ok(m) => m,
        .err(_) => return 11,
    }}
    assert(m1.isFile())
    assert(m1.len() == 11u64)

    // 3. copy & permissions
    f2 := "{base_str}/a/b/c/copied.txt"
    copiedBytes := match fs.copy(f1, f2) {{
        .ok(n) => n,
        .err(_) => return 12,
    }}
    assert(copiedBytes == 11u64)
    txt2 := match fs.readToString(f2) {{
        .ok(s) => s,
        .err(_) => return 13,
    }}
    assert(txt2 == "hello dark!")
    assert(fs.setPermissions(f2, fs.Permissions.fromMode(0o644u32)) is .ok(_))
    m2 := match fs.metadata(f2) {{
        .ok(m) => m,
        .err(_) => return 14,
    }}
    assert(m2.permissions.mode == 0o644u32)

    // 4. File.pread / File.pwrite / File.metadata
    f3 := "{base_str}/a/b/c/pos.bin"
    assert(fs.write(f3, "0123456789") is .ok(_))
    fh := match fs.File.openWith(f3, fs.OpenFlags.readWrite()) {{
        .ok(f) => f,
        .err(_) => return 15,
    }}
    defer fh.closeIgnore()
    wn := match fh.pwrite("XY".asBytes(), 3u64) {{
        .ok(n) => n,
        .err(_) => return 15,
    }}
    assert(wn == 2usize)
    pbuf: [4]u8 = _
    got := match fh.pread(out pbuf, 2u64) {{
        .ok(sl) => sl,
        .err(_) => return 16,
    }}
    assert(got.len() == 4usize)
    assert(got[0] == b'2' && got[1] == b'X' && got[2] == b'Y' && got[3] == b'5')
    fm := match fh.metadata() {{
        .ok(m) => m,
        .err(_) => return 17,
    }}
    assert(fm.len() == 10u64)
    assert(fh.close() is .ok(_))

    // 5. symlink, symlinkMetadata, readLink, hardLink, canonicalize
    linkPath := "{base_str}/a/b/c/sym.txt"
    assert(fs.symlink(f1, linkPath) is .ok(_))
    assert(fs.isSymlink(linkPath))
    assert(fs.isFile(linkPath))
    targetStr := match fs.readLink(linkPath) {{
        .ok(s) => s,
        .err(_) => return 18,
    }}
    assert(targetStr == f1)

    hardPath := "{base_str}/a/b/c/hard.txt"
    assert(fs.hardLink(f1, hardPath) is .ok(_))
    assert(fs.isFile(hardPath))

    canon := match fs.canonicalize(linkPath) {{
        .ok(s) => s,
        .err(_) => return 19,
    }}
    assert(canon.len() > 0usize)

    // 6. readDir iterator (hello.txt, copied.txt, pos.bin, sym.txt, hard.txt = 5 entries)
    iter := match fs.readDir(nested) {{
        .ok(it) => it,
        .err(_) => return 20,
    }}
    count: i64 = 0
    symlinks: i64 = 0
    for entryRes in iter {{
        if entryRes is .ok(entry) {{
            count += 1
            if entry.fileType.isSymlink() {{
                symlinks += 1
            }}
        }} else {{
            return 21
        }}
    }}
    assert(count == 5)
    assert(symlinks == 1)

    // 7. rename & removeDirAll
    renamed := "{base_str}/a/b/c/renamed.txt"
    assert(fs.rename(hardPath, renamed) is .ok(_))
    assert(!fs.exists(hardPath) && fs.isFile(renamed))

    assert(fs.removeDirAll(root) is .ok(_))
    assert(!fs.exists(root))

    println("fs_ok")
    return 0
}}
"#
    );

    for mode in ["--no-jit", "--jit-eager"] {
        let out = run_dark("std-fs", &src, mode);
        assert_eq!(out.lines().next(), Some("fs_ok"), "unexpected output in {mode}: {out}");
    }
    let _ = std::fs::remove_dir_all(&base);
}
