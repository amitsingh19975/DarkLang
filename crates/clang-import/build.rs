//! Compiles the C++ Clang AST/Preprocessor shim (`shim/clang_shim.cpp`) against the same
//! LLVM/Clang installation used by `crates/mlir` (`LLVM_SYS_221_PREFIX`, else `llvm-config` on `PATH`).

use std::path::Path;
use std::process::Command;

fn llvm_config(args: &[&str]) -> String {
    let program = match std::env::var("LLVM_SYS_221_PREFIX") {
        Ok(prefix) => format!("{prefix}/bin/llvm-config"),
        Err(_) => "llvm-config".to_owned(),
    };
    let output = Command::new(&program)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("cannot run `{program}`: {e} (set LLVM_SYS_221_PREFIX)"));
    assert!(
        output.status.success(),
        "`{program} {}` failed",
        args.join(" ")
    );
    String::from_utf8(output.stdout)
        .expect("utf8")
        .trim()
        .to_owned()
}

fn main() {
    println!("cargo:rerun-if-changed=shim/clang_shim.h");
    println!("cargo:rerun-if-changed=shim/clang_shim.cpp");
    println!("cargo:rerun-if-env-changed=LLVM_SYS_221_PREFIX");

    let includedir = llvm_config(&["--includedir"]);
    let libdir = llvm_config(&["--libdir"]);
    let bindir = llvm_config(&["--bindir"]);
    let version = llvm_config(&["--version"]);
    let major = version.split('.').next().unwrap_or("22");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("shim/clang_shim.cpp")
        .include("shim")
        .include(&includedir)
        .std("c++17")
        .flag_if_supported("-fno-exceptions")
        .flag_if_supported("-fno-rtti")
        .warnings(false);
    for flag in llvm_config(&["--cxxflags"]).split_whitespace() {
        if flag.starts_with("-D") {
            build.flag(flag);
        }
    }
    build.compile("dark_clang_shim");

    println!("cargo:rustc-link-search=native={libdir}");
    println!("cargo:rustc-link-lib=dylib=clang-cpp");
    println!("cargo:rustc-link-lib=dylib=LLVM");
    if cfg!(target_os = "macos") || cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{libdir}");
    }

    // Export Clang's resource directory (for builtin headers like `<stddef.h>`, `<stdint.h>`)
    // and the matching `clang` binary path (for compiling `static inline` C helper wrappers).
    let resource_dir = Path::new(&libdir).join("clang").join(major);
    if resource_dir.exists() {
        println!("cargo:rustc-env=DARK_CLANG_RESOURCE_DIR={}", resource_dir.display());
    } else {
        println!("cargo:rustc-env=DARK_CLANG_RESOURCE_DIR=");
    }
    let clang_bin = Path::new(&bindir).join("clang");
    if clang_bin.exists() {
        println!("cargo:rustc-env=DARK_CLANG_BIN={}", clang_bin.display());
    } else {
        println!("cargo:rustc-env=DARK_CLANG_BIN=clang");
    }
    let clangxx_bin = Path::new(&bindir).join("clang++");
    if clangxx_bin.exists() {
        println!("cargo:rustc-env=DARK_CLANGXX_BIN={}", clangxx_bin.display());
    } else {
        println!("cargo:rustc-env=DARK_CLANGXX_BIN=clang++");
    }
}
