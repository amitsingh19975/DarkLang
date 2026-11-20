//! An object file made here, linked by the system linker, run, and read by the tools that read DWARF.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::path::PathBuf;
use std::process::Command;

use dark_lang_native::debug::*;
use dark_lang_native::macho::{Object, Symbol};

/// `main` of a program that keeps 42 in a variable in its frame and returns it:
///
/// ```text
///  0 stp x29, x30, [sp, #-16]!
///  4 mov x29, sp
///  8 sub sp, sp, #16
/// 12 mov w8, #42
/// 16 stur w8, [x29, #-4]
/// 20 ldur w0, [x29, #-4]
/// 24 add sp, sp, #16
/// 28 ldp x29, x30, [sp], #16
/// 32 ret
/// ```
fn code() -> Vec<u8> {
    let words: [u32; 9] = [0xa9bf7bfd, 0x910003fd, 0xd10043ff, 0x52800548, 0xb81fc3a8, 0xb85fc3a0, 0x910043ff, 0xa8c17bfd, 0xd65f03c0];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn info() -> DebugInfo {
    let rows = [(0, 1), (12, 2), (16, 3), (20, 4), (24, 5)]
        .iter()
        .map(|&(offset, line)| LineRow { offset, file: 0, line, column: 1, is_stmt: true })
        .collect();
    DebugInfo {
        producer: "dark-lang-native".into(),
        comp_dir: "/tmp".into(),
        files: vec![File { directory: "/tmp".into(), name: "forty_two.dil".into() }],
        types: vec![DType::Base { name: "int".into(), bytes: 4, encoding: Encoding::Signed }],
        functions: vec![Function {
            name: "main".into(),
            offset: 0,
            size: 36,
            file: 0,
            line: 1,
            params: vec![],
            locals: vec![Variable { name: "x".into(), ty: TypeRef(0), location: Location::Frame(-4) }],
            lines: rows,
            external: true,
            returns: Some(TypeRef(0)),
        }],
        code_size: 36,
    }
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dark-native-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn object() -> Vec<u8> {
    Object {
        text: code(),
        symbols: vec![Symbol { name: "main".into(), offset: Some(0), external: true }],
        relocs: vec![],
        dwarf: Some(info().dwarf()),
    }
    .write()
}

#[test]
fn the_object_links_and_runs() {
    let d = dir("run");
    std::fs::write(d.join("t.o"), object()).unwrap();
    let linked = Command::new("cc").arg("-o").arg(d.join("t")).arg(d.join("t.o")).output().unwrap();
    assert!(linked.status.success(), "{}", String::from_utf8_lossy(&linked.stderr));
    let status = Command::new(d.join("t")).status().unwrap();
    assert_eq!(status.code(), Some(42));
}

#[test]
fn the_debug_information_is_well_formed() {
    let tool = "/opt/homebrew/opt/llvm/bin/llvm-dwarfdump";
    if !std::path::Path::new(tool).exists() {
        return;
    }
    let d = dir("dwarf");
    std::fs::write(d.join("t.o"), object()).unwrap();
    let verify = Command::new(tool).arg("--verify").arg(d.join("t.o")).output().unwrap();
    assert!(verify.status.success(), "{}{}", String::from_utf8_lossy(&verify.stdout), String::from_utf8_lossy(&verify.stderr));
    let dump = Command::new(tool).arg("--debug-line").arg("--debug-info").arg(d.join("t.o")).output().unwrap();
    let text = String::from_utf8_lossy(&dump.stdout);
    assert!(text.contains("forty_two.dil"), "{text}");
    assert!(text.contains("DW_AT_name\t(\"x\")") || text.contains("DW_AT_name (\"x\")"), "{text}");
    // line 4 is the instruction at offset 20
    assert!(text.contains("0x0000000000000014      4"), "{text}");
}

/// A debugger sets a breakpoint on a line of the source, stops there, and reads the variable in the frame: the line table and the location of the variable work
/// end to end.
#[test]
fn lldb_stops_on_a_line_and_reads_a_variable() {
    let lldb = "/opt/homebrew/opt/llvm/bin/lldb";
    let lldb = if std::path::Path::new(lldb).exists() { lldb } else { "/usr/bin/lldb" };
    if !std::path::Path::new(lldb).exists() {
        return;
    }
    let d = dir("lldb");
    std::fs::write(d.join("t.o"), object()).unwrap();
    assert!(Command::new("cc").arg("-o").arg(d.join("t")).arg(d.join("t.o")).status().unwrap().success());
    let out = Command::new(lldb)
        .args(["-b", "-o", "breakpoint set -f forty_two.dil -l 4", "-o", "run", "-o", "frame variable"])
        .arg(d.join("t"))
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("forty_two.dil:4"), "{text}");
    assert!(text.contains("(int) x = 42"), "{text}");
}
