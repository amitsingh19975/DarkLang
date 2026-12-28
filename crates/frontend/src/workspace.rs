//! A workspace (frontend-arch.md section 12.11): one build's packages, the libraries every file gets without importing
//! them, and its trusted syntax list. The driver or the build program chooses them (frontend-syntax.md sections 14, 15
//! and 23); the compiler has none built in.
//!
//! There are two libraries, and three ways to build (Rust's `std`, `no_std` and `no_core`):
//!
//! - [`Workspace::std`]: `core` and `std`. The default.
//! - [`Workspace::core`]: `core` only. No stdlib (no allocator, strings, printing, ...), but the language's minimum is
//!   there: its forms (`if`, `for`, `match`), its types and their operators.
//! - [`Workspace::bare`]: neither. No forms and no types but the IR's; a program brings its own (`use.syntax`, `use`),
//!   which is how a `core` is written.

use dark_lang_adt::map::FastMap;
use dark_lang_features::{cpu::CpuArch, os::OperatingSystem, target::TargetSpec};

use crate::comptime::value::CtValue;
use crate::ids::{FileId, PackageId};

/// Active build profile (discriminants match `core.compiler.BuildMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum BuildMode {
    #[default]
    Debug = 0,
    Release = 1,
    Profile = 2,
    Test = 3,
}

/// Compiler optimization goal (discriminants match `core.compiler.OptLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum OptLevel {
    #[default]
    None = 0,
    Size = 1,
    Speed = 2,
}

/// Output artifact kind (discriminants match `core.compiler.OutputKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum OutputKind {
    #[default]
    Executable = 0,
    StaticLibrary = 1,
    SharedLibrary = 2,
}

/// Runtime reflection metadata level (discriminants match `core.compiler.InfoLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum InfoLevel {
    None = 0,
    Minimal = 1,
    #[default]
    Full = 2,
}

/// Capability flags granted to the current build unit (all enabled for the root workspace;
/// explicitly granted by root `build.dk` for external packages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildPermissions {
    pub fs_read: bool,
    pub fs_write: bool,
    pub net: bool,
    pub process: bool,
    pub native: bool,
    pub raw_flags: bool,
}

impl BuildPermissions {
    /// All capabilities enabled (default for the root workspace and stdlib).
    pub const fn all() -> Self {
        Self {
            fs_read: true,
            fs_write: true,
            net: true,
            process: true,
            native: true,
            raw_flags: true,
        }
    }

    /// No extra capabilities enabled (default for external packages unless granted by root `build.dk`).
    pub const fn none() -> Self {
        Self {
            fs_read: false,
            fs_write: false,
            net: false,
            process: false,
            native: false,
            raw_flags: false,
        }
    }
}

/// Which functions are proved (`verify` in `workspace.dk`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Verify {
    /// The functions that say something to prove: a `pre`, `post`, `invariant`, `decreases` or `increases`.
    #[default]
    Contracts,
    /// Every function outside `std` and `core`.
    All,
    Off,
}

/// Whether checks that cannot fail are deleted (`check-elim`, `doc/prover.md`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CheckElim {
    #[default]
    Off,
    On,
    /// Keep them, and panic naming the prover if one it would have deleted ever fails.
    Trap,
}

/// What is done about an `assert` of the program's that `check-elim` cannot show (`unproven` in `workspace.dk`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Unproven {
    #[default]
    Ignore,
    Warn,
    Error,
}

static UNPROVEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets what every build of this process does about one (`--unproven`).
pub fn set_unproven(mode: Unproven) {
    UNPROVEN.store(mode as u8, std::sync::atomic::Ordering::Relaxed);
}

fn unproven() -> Unproven {
    match UNPROVEN.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Unproven::Warn,
        2 => Unproven::Error,
        _ => Unproven::Ignore,
    }
}

static CHECK_ELIM: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Has every build of this process run `check-elim` (`--check-elim`).
pub fn enable_check_elim(trap: bool) {
    CHECK_ELIM.store(if trap { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// What `--check-elim` asked for, else what `DARK_CHECK_ELIM` (`on`, `trap`) does: how the test suite is run with it.
pub fn check_elim() -> CheckElim {
    match CHECK_ELIM.load(std::sync::atomic::Ordering::Relaxed) {
        1 => CheckElim::On,
        2 => CheckElim::Trap,
        _ => match std::env::var("DARK_CHECK_ELIM").as_deref() {
            Ok("on") => CheckElim::On,
            Ok("trap") => CheckElim::Trap,
            _ => CheckElim::Off,
        },
    }
}

static VERIFY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Has every build of this process prove what `mode` says (`--verify`).
pub fn set_verify(mode: Verify) {
    VERIFY.store(mode as u8, std::sync::atomic::Ordering::Relaxed);
}

fn verify() -> Verify {
    match VERIFY.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Verify::All,
        2 => Verify::Off,
        _ => Verify::Contracts,
    }
}

static VERIFY_REPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Has every build of this process report what its proofs took on trust (`--verify-report`).
pub fn enable_verify_report() {
    VERIFY_REPORT.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Target and build metadata exposed to user code via `core.build` (`@compiler(Target.*)`).
#[derive(Debug, Clone)]
pub struct BuildConfig {
    /// Target machine this compilation emits code for.
    pub target: TargetSpec,
    /// Host machine running the compiler and compile-time VM.
    pub host: TargetSpec,
    /// Active build profile.
    pub mode: BuildMode,
    /// Active optimization goal.
    pub opt: OptLevel,
    /// Output artifact kind.
    pub output: OutputKind,
    /// Emitted runtime reflection metadata level.
    pub info_level: InfoLevel,
    /// Whether link-time optimization is enabled.
    pub lto: bool,
    /// Whether hot-reload shared library mode is active.
    pub hot_reload: bool,
    /// Whether this build links the platform C library (`libc` / `libSystem` / UCRT).
    pub link_libc: bool,
    /// Whether runtime safety checks (`assert`, bounds checks, overflow checks) are enabled.
    pub safety_checks: bool,
    /// Whether `pre`, `post`, `invariant` and `decreases` are checked as the program runs (`contracts` in `workspace.dk`).
    /// Off, their conditions never run and nothing is assumed from them; whether they are proved is `verify`'s to say.
    pub contracts: bool,
    /// Which functions are proved.
    pub verify: Verify,
    /// Whether a function nothing calls is proved too (`verifyUnused` in `workspace.dk`).
    pub verify_unused: bool,
    /// Whether the proofs say what they took on trust (`--verify-report`).
    pub verify_report: bool,
    pub check_elim: CheckElim,
    /// Reporting one runs `check-elim`, whatever [`check_elim`](Self::check_elim) says.
    pub unproven: Unproven,
    /// Where proofs are remembered; `None` proves afresh.
    pub proof_cache: Option<std::path::PathBuf>,
    /// The fast-math flags the build allows float code to use (`core.build.info().fastMath`); none by default.
    pub fast_math: dark_lang_dil::parser::dialects::arith::fastmath::FastMath,
    /// Capabilities granted to this build unit (`core.compiler.info().permissions`).
    pub permissions: BuildPermissions,
    /// User-supplied compile-time constants (`core.build.define`).
    pub defines: FastMap<String, CtValue>,
}

impl BuildConfig {
    /// Whether overflow checks and the like stay in what is built: a debug or test build with its safety checks.
    pub fn keeps_debug_checks(&self) -> bool {
        matches!(self.mode, BuildMode::Debug | BuildMode::Test) && self.safety_checks
    }

    /// Default configuration targeting the current host machine in debug mode.
    pub fn host() -> Self {
        let host = TargetSpec::host(false);
        let link_libc = Self::default_link_libc(&host);
        BuildConfig {
            target: host.clone(),
            host,
            mode: BuildMode::Debug,
            opt: OptLevel::None,
            output: OutputKind::Executable,
            info_level: InfoLevel::Full,
            lto: false,
            hot_reload: false,
            link_libc,
            safety_checks: Self::default_safety_checks(BuildMode::Debug),
            contracts: true,
            verify: verify(),
            verify_unused: false,
            verify_report: VERIFY_REPORT.load(std::sync::atomic::Ordering::Relaxed),
            check_elim: check_elim(),
            unproven: unproven(),
            proof_cache: dark_lang_dil::parser::passes::proof_cache_dir(),
            fast_math: Default::default(),
            permissions: BuildPermissions::all(),
            defines: FastMap::default(),
        }
    }

    /// Default `safety_checks` setting for a [`BuildMode`] (`true` in debug/test, `false` in release/profile).
    pub fn default_safety_checks(mode: BuildMode) -> bool {
        matches!(mode, BuildMode::Debug | BuildMode::Test)
    }

    /// Whether `target` links the platform C library by default (hosted OS targets yes; freestanding/wasm/GPU no).
    pub fn default_link_libc(target: &TargetSpec) -> bool {
        if matches!(target.triple.arch, CpuArch::Wasm32 | CpuArch::Wasm64) {
            return false;
        }
        matches!(
            target.triple.os,
            OperatingSystem::Linux
                | OperatingSystem::Windows
                | OperatingSystem::MacOS
                | OperatingSystem::Darwin
                | OperatingSystem::IOS
                | OperatingSystem::TvOS
                | OperatingSystem::WatchOS
                | OperatingSystem::VisionOS
                | OperatingSystem::Android
                | OperatingSystem::FreeBSD
                | OperatingSystem::OpenBSD
                | OperatingSystem::NetBSD
                | OperatingSystem::DragonFly
                | OperatingSystem::Solaris
                | OperatingSystem::Illumos
                | OperatingSystem::Haiku
                | OperatingSystem::Redox
                | OperatingSystem::Fuchsia
        )
    }
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self::host()
    }
}

#[derive(Default)]
pub struct Workspace {
    pub packages: Vec<PackageId>,
    /// The language's minimum: its forms, its types and their operators. None in a bare build.
    pub core: Option<PackageId>,
    /// The standard library, built on `core`. None without a stdlib.
    pub std: Option<PackageId>,
    /// The trusted syntax list (section 23), in order: the forms their files export are active in every file with no
    /// import, and those files are parsed first. A trusted package sees only the ones listed before it (`std` sees
    /// `core`'s), so its own files import its own forms explicitly (`use.syntax .syntax`). Any other package's forms
    /// need `use.syntax`.
    pub trusted: Vec<PackageId>,
    /// Explicit syntax-form files registered via `addSyntax(path, prelude = ...)` as `(file, is_prelude)`.
    /// All entries parse first and block before other files; entries with `is_prelude == true` are
    /// automatically active globally (group 0) without requiring `use.syntax`.
    pub syntax_files: Vec<(FileId, bool)>,
    /// Optional explicit list of automatic prelude module paths (e.g. `["std.core.prelude", "std.prelude"]`,
    /// `["my_prelude"]`, or `[]` to disable all automatic preludes for user packages). When `None`, defaults to
    /// `std.core.prelude` and `std.prelude` when present.
    pub preludes: Option<Vec<String>>,
}

impl Workspace {
    /// Full standard library (`std`, including `std.core.*`), trusted: non-core `std` modules see `std.core`'s forms,
    /// and every other package sees `std`'s forms.
    pub fn std(std: PackageId) -> Self {
        Workspace {
            core: Some(std),
            std: Some(std),
            trusted: vec![std],
            ..Workspace::default()
        }
    }

    /// Core-only library (`std.core.*` without the rest of `std`), trusted.
    pub fn core(core: PackageId) -> Self {
        Workspace {
            core: Some(core),
            trusted: vec![core],
            ..Workspace::default()
        }
    }

    /// Neither library: nothing is in force without an import.
    pub fn bare() -> Self {
        Workspace::default()
    }
}
