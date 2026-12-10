//! `dark FILE.dk --run --release`: the optimized program is read back from its text.

use std::process::Command;

#[test]
fn a_function_with_loops_is_inlined_more_than_once() {
    // each copy's block parameters need names of their own, or the text doesn't read back
    let dir = std::env::temp_dir().join(format!("dark-release-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("arrays.dk");
    let compare = "    if e == f || !(e == e) { return 1 }\n";
    std::fs::write(
        &file,
        format!(
            "main :: fn() -> i64 {{\n    e: FixedArray(u64, 8) = [1, 2, 3, 4, 5, 6, 7, 8]\n    \
             f: FixedArray(u64, 8) = [1, 2, 3, 4, 5, 6, 7, 9]\n{}    return 0\n}}\n",
            compare.repeat(3)
        ),
    )
    .unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--release"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_constant_of_one_repeated_byte_is_compiled() {
    // a string of one character is such a `dense<v>` splat, which only the zero one was compiled
    let dir = std::env::temp_dir().join(format!("dark-splat-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("splat.dil");
    std::fs::write(
        &file,
        "llvm.mlir.global private constant @s(dense<7> : tensor<3xi8>) : !llvm.array<3 x i8>\n\
         llvm.mlir.global private constant @w(dense<258> : tensor<2xi32>) : !llvm.array<2 x i32>\n\
         func.func @main() -> i64 {\n  \
           %p = llvm.mlir.addressof @s : !llvm.ptr\n  \
           %q = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8\n  \
           %a = llvm.load %q : !llvm.ptr -> i8\n  \
           %r = llvm.mlir.addressof @w : !llvm.ptr\n  \
           %t = llvm.getelementptr %r[1] : (!llvm.ptr) -> !llvm.ptr, i32\n  \
           %b = llvm.load %t : !llvm.ptr -> i32\n  \
           %x = arith.extsi %a : i8 to i64\n  \
           %y = arith.extsi %b : i32 to i64\n  \
           %z = arith.addi %x, %y : i64\n  \
           func.return %z : i64\n}\n",
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--run", "main", "--jit-eager"])
        .output()
        .unwrap();
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && said.contains("265"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}
