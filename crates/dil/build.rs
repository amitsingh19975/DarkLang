use std::process::Command;

// ── LLVM detection ────────────────────────────────────────────────────────────

fn llvm_config(args: &[&str]) -> String {
    let bin = std::env::var("LLVM_CONFIG").unwrap_or_else(|_| "llvm-config".into());
    let out = Command::new(&bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("cannot run `{bin}`: {e}"));
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

// ── Build shim ────────────────────────────────────────────────────────────────

fn compile_shim() {
    let include_dir = llvm_config(&["--includedir"]);
    let cxx_flags   = llvm_config(&["--cxxflags"]);

    let mut build = cc::Build::new();
    build.cpp(true)
         .std("c++17")
         .file("shim/shim.cpp")
         .include(&include_dir);

    for flag in cxx_flags.split_whitespace() {
        if flag.starts_with("-D")
        || flag == "-fno-rtti"
        || flag == "-fno-exceptions"
        || flag.starts_with("-std=c++") {
            build.flag(flag);
        }
    }
    build.compile("isa_mc_shim");
}

fn link_llvm() {
    let lib_dir = llvm_config(&["--libdir"]);
    println!("cargo:rustc-link-search=native={lib_dir}");

    let components = [
        "MC", "MCDisassembler", "MCParser", "Support", "TargetParser",
        // AArch64 / ARM64
        "AArch64", "AArch64AsmParser", "AArch64Desc", "AArch64Info", "AArch64Utils",
        // AMD GPU
        "AMDGPU", "AMDGPUAsmParser", "AMDGPUDesc", "AMDGPUInfo", "AMDGPUUtils",
        // ARM 32-bit
        "ARM", "ARMAsmParser", "ARMDesc", "ARMInfo", "ARMUtils",
        // AVR
        "AVR", "AVRAsmParser", "AVRDesc", "AVRInfo",
        // BPF
        "BPF", "BPFAsmParser", "BPFDesc", "BPFInfo",
        // Hexagon
        "Hexagon", "HexagonAsmParser", "HexagonDesc", "HexagonInfo",
        // Lanai
        "Lanai", "LanaiAsmParser", "LanaiDesc", "LanaiInfo",
        // LoongArch
        "LoongArch", "LoongArchAsmParser", "LoongArchDesc", "LoongArchInfo",
        // MIPS
        "Mips", "MipsAsmParser", "MipsDesc", "MipsInfo",
        // MSP430
        "MSP430", "MSP430AsmParser", "MSP430Desc", "MSP430Info",
        // NVPTX (no AsmParser)
        "NVPTX", "NVPTXDesc", "NVPTXInfo",
        // PowerPC
        "PowerPC", "PowerPCAsmParser", "PowerPCDesc", "PowerPCInfo",
        // RISC-V
        "RISCV", "RISCVAsmParser", "RISCVDesc", "RISCVInfo",
        // SPARC
        "Sparc", "SparcAsmParser", "SparcDesc", "SparcInfo",
        // SPIR-V (no AsmParser)
        "SPIRV", "SPIRVDesc", "SPIRVInfo",
        // SystemZ / s390x
        "SystemZ", "SystemZAsmParser", "SystemZDesc", "SystemZInfo",
        // VE (NEC SX-Aurora)
        "VE", "VEAsmParser", "VEDesc", "VEInfo",
        // WebAssembly
        "WebAssembly", "WebAssemblyAsmParser", "WebAssemblyDesc", "WebAssemblyInfo",
        // x86 / x86-64
        "X86", "X86AsmParser", "X86Desc", "X86Info",
        // XCore (no AsmParser)
        "XCore", "XCoreDesc", "XCoreInfo",
    ];
    let libs_str = llvm_config(
        &std::iter::once("--libs")
            .chain(components.iter().copied())
            .collect::<Vec<_>>(),
    );
    for token in libs_str.split_whitespace() {
        let lib = token.trim_start_matches("-l");
        if !lib.is_empty() && !lib.starts_with('-') {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
    let sys_libs = llvm_config(&["--system-libs"]);
    for token in sys_libs.split_whitespace() {
        let lib = token.trim_start_matches("-l");
        if !lib.is_empty() && !lib.starts_with('-') {
            println!("cargo:rustc-link-lib={lib}");
        }
    }

    let target = std::env::var("TARGET").unwrap();
    if target.contains("apple") {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
    }
}

// ── Entry point ───────────────────────────────────────────────────────────────

fn main() {
    println!("cargo:rerun-if-changed=shim/shim.h");
    println!("cargo:rerun-if-changed=shim/shim.cpp");
    println!("cargo:rerun-if-changed=build.rs");

    compile_shim();
    link_llvm();
}
