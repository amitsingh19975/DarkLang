//! Writes the object of `tests/object.rs` to the path given: `cargo run -p dark-lang-native --example forty_two -- /tmp/t.o`.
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


fn main() {
    let path = std::env::args().nth(1).expect("a path");
    let object = Object { text: code(), symbols: vec![Symbol { name: "main".into(), offset: Some(0), external: true }], relocs: vec![], dwarf: Some(info().dwarf()) };
    std::fs::write(path, object.write()).unwrap();
}
