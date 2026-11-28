//! Builds the C++ shim for the parts of ORC that LLVM's C API lacks (`shim/lljit.cpp`), with the `cc` crate: the compiler comes from `CXX`/`c++`
//! as for any build script, and the headers from the same LLVM that `llvm-sys` links (its `LLVM_SYS_221_PREFIX`, else `llvm-config` on `PATH`).
//! The shim is code linked into the program and must match that LLVM's headers, so it is compiled here and not shipped as a prebuilt file.

use std::process::Command;

fn llvm_config(args: &[&str]) -> String {
    // the same lookup llvm-sys does: the prefix variable, then PATH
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
    println!("cargo:rerun-if-changed=shim/lljit.cpp");
    println!("cargo:rerun-if-changed=shim/costs.cpp");
    println!("cargo:rerun-if-env-changed=LLVM_SYS_221_PREFIX");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("shim/lljit.cpp")
        .file("shim/costs.cpp")
        .include(llvm_config(&["--includedir"]))
        .std("c++17")
        .flag_if_supported("-fno-exceptions")
        .flag_if_supported("-fno-rtti")
        .warnings(false);
    // LLVM's own defines (for example `__STDC_CONSTANT_MACROS`)
    for flag in llvm_config(&["--cxxflags"]).split_whitespace() {
        if flag.starts_with("-D") {
            build.flag(flag);
        }
    }
    build.compile("dark_orc_shim");

    // The OpenMP runtime that the JIT's parallel loops call (`__kmpc_*`): the `libomp` that comes with this LLVM, found in its library directory and linked
    // into the program, so the JIT finds the symbols in the process like those of libc. Without one the loops stay ordinary loops (`dark_omp` is not set).
    println!("cargo:rustc-check-cfg=cfg(dark_omp)");
    let libdir = llvm_config(&["--libdir"]);
    let found = ["dylib", "so"]
        .iter()
        .map(|ext| std::path::Path::new(&libdir).join(format!("libomp.{ext}")))
        .find(|path| path.exists());
    if let Some(path) = found {
        println!("cargo:rustc-link-search=native={libdir}");
        println!("cargo:rustc-link-lib=dylib=omp");
        println!("cargo:rustc-cfg=dark_omp");
        // the JIT loads it by this path too (see `orc.rs`): on Linux the linker drops a library no Rust code calls
        println!("cargo:rustc-env=DARK_OMP_LIB={}", path.display());
    } else {
        println!("cargo:warning=no libomp in {libdir}: the JIT runs parallel loops as ordinary loops");
    }
}
