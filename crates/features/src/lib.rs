//! What the machine and the target are: architecture, operating system, ABI, CPU model, vector
//! extensions, CPU features, and the `cfg` predicates that ask about them.
//!
//! Two questions are kept apart throughout:
//!
//! - **the host**: the machine the compiler runs on (`CpuArch::current()`, `get_features()`,
//!   `get_cpu_version()`, `VecExt::detect_host()`). Detected at run time.
//! - **the target**: what the generated code is for ([`triple::TargetTriple`],
//!   [`target::TargetSpec`]). Equal to the host unless cross-compiling.
//!
//! | Module | Is |
//! |---|---|
//! | [`cpu`] | [`cpu::CpuArch`] (the architecture), [`cpu::CpuModel`] (a named microarchitecture, `apple-m4`), [`cpu::CpuVersion`] (the detected host version) |
//! | [`os`] | [`os::OperatingSystem`] and the host's [`os::OsInfo`] |
//! | [`abi`] | [`abi::Abi`], the calling-convention family |
//! | [`triple`] | [`triple::TargetTriple`]: arch, OS, environment (`gnu`, `msvc`, …); parse and print |
//! | [`target`] | [`target::TargetSpec`]: a triple plus CPU model plus vector extension |
//! | [`simd`] | [`simd::VecExt`] (SSE … AVX-512, NEON/SVE, RVV, wasm SIMD) and the lane constants of the host |
//! | [`features`] | [`features::CpuFeature`] and what the host CPU has |
//! | [`predicate`] | [`predicate::Predicate`]: the `cfg(…)` language, evaluated against a target |
//! | [`config`] | [`config::BuildConfig`], byte order |
//!
//! # Architectures and systems
//!
//! [`cpu::CpuArch`] has every architecture LLVM can generate code for: x86 (32 and 64), AArch64
//! (also big-endian `aarch64_be` and `arm64_32`), ARM (also `armeb`), RISC-V, MIPS, PowerPC, SPARC,
//! SystemZ, LoongArch, WebAssembly, AVR, MSP430, Hexagon, BPF, Lanai, XCore, VE, NVPTX, SPIR-V and
//! AMDGCN. Each has a pointer width (16 for AVR and MSP430), a byte order and an LLVM name
//! ([`cpu::CpuArch::llvm_name`]). The enum is appended to, never reordered: `target_id` is an ABI
//! with the runtime's target-info table.
//!
//! [`os::OperatingSystem`] covers the desktop and mobile systems (Linux, Windows, macOS, iOS, tvOS,
//! watchOS, visionOS, Android), the BSDs, Solaris, Illumos, Haiku, Redox, Fuchsia, Hermit, RTEMS,
//! UEFI, WASI, Emscripten and bare metal (`none`), plus the device pseudo-systems `cuda` and
//! `amdhsa`. A triple takes any of them (`nvptx64-nvidia-cuda`, `amdgcn-amd-amdhsa`,
//! `s390x-ibm-linux-gnu`).
//!
//! # A target from a string
//!
//! The form is `arch-vendor-os[-env][:cpu]`, or `native` / `native-vec` for the host (`-vec` also
//! asks the CPU which vector extensions it has):
//!
//! ```
//! use dark_lang_features::{cpu::{CpuArch, CpuModel}, simd::VecExt, target::TargetSpec};
//!
//! let t: TargetSpec = "aarch64-apple-darwin:apple-m4".parse().unwrap();
//! assert_eq!(t.arch(), CpuArch::AArch64);
//! assert_eq!(t.cpu, CpuModel::AppleM4);
//! assert_eq!(t.vec_ext, VecExt::Neon);         // the baseline of the architecture
//! assert_eq!(t.to_string(), "aarch64-apple-darwin:apple-m4");
//! assert_eq!(t.recommended_lanes(32), 4);      // f32 lanes per vector register
//! ```
//!
//! An unknown CPU name is kept (`CpuModel::Custom`) so a backend can still be given it; an unknown
//! architecture, OS or environment is a [`triple::ParseTargetError`] saying which.
//!
//! # A triple
//!
//! ```
//! use dark_lang_features::{cpu::CpuArch, os::OperatingSystem, triple::{TargetEnv, TargetTriple}};
//!
//! let t: TargetTriple = "x86_64-unknown-linux-gnu".parse().unwrap();
//! assert_eq!((t.arch, t.os, t.env), (CpuArch::X86_64, OperatingSystem::Linux, TargetEnv::Gnu));
//! assert_eq!(t.llvm_string(), "x86_64-unknown-linux-gnu");
//! assert!(t.is_64bit() && t.has_red_zone());
//!
//! // `new` picks the environment the OS implies
//! let win = TargetTriple::new(CpuArch::X86_64, OperatingSystem::Windows);
//! assert_eq!(win.env, TargetEnv::Msvc);
//! ```
//!
//! `Display` on a triple is the short `arch-os` form used in diagnostics and `cfg`;
//! [`triple::TargetTriple::llvm_string`] is the one a backend takes.
//!
//! # Vector extensions
//!
//! ```
//! use dark_lang_features::{cpu::CpuArch, simd::VecExt};
//!
//! assert_eq!(VecExt::baseline(CpuArch::X86_64), VecExt::Sse2);   // always there on x86-64
//! assert_eq!(VecExt::Avx2.lanes(32), 8);                         // 256 / 32
//! assert_eq!(VecExt::Sve2.lanes(32), 1);                         // scalable: no fixed width
//! assert!(VecExt::Avx2 > VecExt::Sse4_2);                        // ordered within a family
//! assert!(VecExt::Avx2.llvm_features().contains("+sse2"));       // cumulative feature strings
//! ```
//!
//! Comparing extensions of different families (`Neon > Avx`) compiles and means nothing.
//!
//! # `cfg` predicates
//!
//! A [`predicate::Predicate`] is one test (CPU, OS, feature, arch id, ABI, endianness, build
//! config, pointer size, CPU version, OS version, a user-defined flag) or `and` / `or` / `not` of
//! them; [`predicate::PredicateContext`] evaluates it. The context resolves arch, OS, ABI and
//! pointer size against the *target* triple it is given (`PredicateContext::for_target`), not the
//! host, so an arm64 host compiling for x86 sees an x86 `arch` test as true. CPU features and
//! versions are always the host's: they are facts about the machine doing the compiling.
//!
//! # Where this fits
//!
//! The IR's module carries a [`triple::TargetTriple`]. Machine code is not generated from
//! per-architecture tables here: instruction encodings come from the ISA blob (`dark-lang-isa`),
//! and this crate only says which target and CPU the blob is consulted for.

pub mod abi;
pub mod config;
pub mod cpu;
pub mod features;
pub mod os;
pub mod predicate;
pub mod simd;
pub mod target;
pub mod triple;

/// Calls `f` with `s` in lower case. Names here are short ASCII words, so this lowercases on the
/// stack: a lookup by name (a target query asks one per property) allocates nothing.
pub(crate) fn with_lower<R>(s: &str, f: impl FnOnce(&str) -> R) -> R {
    let mut buf = [0u8; 32];
    if s.len() <= buf.len() && s.is_ascii() {
        for (dst, src) in buf.iter_mut().zip(s.bytes()) {
            *dst = src.to_ascii_lowercase();
        }
        // ASCII in, ASCII out
        f(std::str::from_utf8(&buf[..s.len()]).unwrap_or(""))
    } else {
        f(&s.to_lowercase())
    }
}
