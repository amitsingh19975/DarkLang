//! LLVM target registration.
//!
//! Call at least one `init_*` before [`super::mc::McContext::open`] for
//! the corresponding triple.  Each function is safe, idempotent, and
//! thread-safe — the underlying C call runs at most once per process.
//!
//! # Example
//! ```no_run
//! use dark_lang_dil::isa::{target, mc::McContext};
//!
//! target::init_aarch64();
//! let mc = McContext::open("aarch64-unknown-linux-gnu", "generic", "").unwrap();
//! ```

use std::fmt;
use std::sync::OnceLock;

unsafe extern "C" {
    fn isa_mc_init_aarch64();
    fn isa_mc_init_amdgpu();
    fn isa_mc_init_arm();
    fn isa_mc_init_avr();
    fn isa_mc_init_bpf();
    fn isa_mc_init_hexagon();
    fn isa_mc_init_lanai();
    fn isa_mc_init_loongarch();
    fn isa_mc_init_mips();
    fn isa_mc_init_msp430();
    fn isa_mc_init_nvptx();
    fn isa_mc_init_powerpc();
    fn isa_mc_init_riscv();
    fn isa_mc_init_sparc();
    fn isa_mc_init_spirv();
    fn isa_mc_init_systemz();
    fn isa_mc_init_ve();
    fn isa_mc_init_wasm();
    fn isa_mc_init_x86();
    fn isa_mc_init_xcore();
}

static AARCH64: OnceLock<()> = OnceLock::new();
static AMDGPU: OnceLock<()> = OnceLock::new();
static ARM: OnceLock<()> = OnceLock::new();
static AVR: OnceLock<()> = OnceLock::new();
static BPF: OnceLock<()> = OnceLock::new();
static HEXAGON: OnceLock<()> = OnceLock::new();
static LANAI: OnceLock<()> = OnceLock::new();
static LOONGARCH: OnceLock<()> = OnceLock::new();
static MIPS: OnceLock<()> = OnceLock::new();
static MSP430: OnceLock<()> = OnceLock::new();
static NVPTX: OnceLock<()> = OnceLock::new();
static POWERPC: OnceLock<()> = OnceLock::new();
static RISCV: OnceLock<()> = OnceLock::new();
static SPARC: OnceLock<()> = OnceLock::new();
static SPIRV: OnceLock<()> = OnceLock::new();
static SYSTEMZ: OnceLock<()> = OnceLock::new();
static VE: OnceLock<()> = OnceLock::new();
static WASM: OnceLock<()> = OnceLock::new();
static X86: OnceLock<()> = OnceLock::new();
static XCORE: OnceLock<()> = OnceLock::new();

/// AArch64 / ARM64.
pub fn init_aarch64() {
    AARCH64.get_or_init(|| unsafe { isa_mc_init_aarch64() });
}
/// AMD GPU (GCN / RDNA).
pub fn init_amdgpu() {
    AMDGPU.get_or_init(|| unsafe { isa_mc_init_amdgpu() });
}
/// ARM 32-bit (Thumb, Thumb-2, A32).
pub fn init_arm() {
    ARM.get_or_init(|| unsafe { isa_mc_init_arm() });
}
/// AVR 8-bit microcontrollers.
pub fn init_avr() {
    AVR.get_or_init(|| unsafe { isa_mc_init_avr() });
}
/// BPF / eBPF.
pub fn init_bpf() {
    BPF.get_or_init(|| unsafe { isa_mc_init_bpf() });
}
/// Qualcomm Hexagon DSP.
pub fn init_hexagon() {
    HEXAGON.get_or_init(|| unsafe { isa_mc_init_hexagon() });
}
/// Lanai (Google).
pub fn init_lanai() {
    LANAI.get_or_init(|| unsafe { isa_mc_init_lanai() });
}
/// LoongArch (32 and 64-bit).
pub fn init_loongarch() {
    LOONGARCH.get_or_init(|| unsafe { isa_mc_init_loongarch() });
}
/// MIPS (32 and 64-bit, LE and BE).
pub fn init_mips() {
    MIPS.get_or_init(|| unsafe { isa_mc_init_mips() });
}
/// MSP430 16-bit microcontrollers.
pub fn init_msp430() {
    MSP430.get_or_init(|| unsafe { isa_mc_init_msp430() });
}
/// NVIDIA PTX (no AsmParser).
pub fn init_nvptx() {
    NVPTX.get_or_init(|| unsafe { isa_mc_init_nvptx() });
}
/// PowerPC (32 and 64-bit, LE and BE).
pub fn init_powerpc() {
    POWERPC.get_or_init(|| unsafe { isa_mc_init_powerpc() });
}
/// RISC-V (RV32 and RV64).
pub fn init_riscv() {
    RISCV.get_or_init(|| unsafe { isa_mc_init_riscv() });
}
/// SPARC (32 and 64-bit).
pub fn init_sparc() {
    SPARC.get_or_init(|| unsafe { isa_mc_init_sparc() });
}
/// SPIR-V (no AsmParser).
pub fn init_spirv() {
    SPIRV.get_or_init(|| unsafe { isa_mc_init_spirv() });
}
/// IBM SystemZ / s390x.
pub fn init_systemz() {
    SYSTEMZ.get_or_init(|| unsafe { isa_mc_init_systemz() });
}
/// NEC SX-Aurora VE.
pub fn init_ve() {
    VE.get_or_init(|| unsafe { isa_mc_init_ve() });
}
/// WebAssembly (wasm32 / wasm64).
pub fn init_wasm() {
    WASM.get_or_init(|| unsafe { isa_mc_init_wasm() });
}
/// x86 and x86-64.
pub fn init_x86() {
    X86.get_or_init(|| unsafe { isa_mc_init_x86() });
}
/// XMOS XCore.
pub fn init_xcore() {
    XCORE.get_or_init(|| unsafe { isa_mc_init_xcore() });
}

//  MARK: Target enum

/// Every LLVM target supported by this build.
///
/// Implements [`AsRef<str>`] and [`fmt::Display`] as the canonical generic
/// triple, so it can be passed directly to [`super::mc::McContext::open`]:
///
/// ```no_run
/// use dark_lang_dil::isa::{target::Target, mc::McContext};
///
/// let mc = McContext::open(Target::AArch64, "generic", "").unwrap();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    AArch64,
    AmdGpu,
    Arm,
    Avr,
    Bpf,
    Hexagon,
    Lanai,
    LoongArch,
    Mips,
    Msp430,
    /// NVIDIA PTX — no AsmParser.
    Nvptx,
    PowerPc,
    Riscv,
    Sparc,
    /// SPIR-V — no AsmParser.
    SpirV,
    SystemZ,
    /// NEC SX-Aurora VE.
    Ve,
    Wasm,
    X86,
    XCore,
}

impl Target {
    /// Canonical generic triple for this target.
    pub fn as_triple(self) -> &'static str {
        match self {
            Self::AArch64 => "aarch64-unknown-unknown",
            Self::AmdGpu => "amdgcn-amd-amdhsa",
            Self::Arm => "arm-unknown-unknown",
            Self::Avr => "avr-unknown-unknown",
            Self::Bpf => "bpf-unknown-unknown",
            Self::Hexagon => "hexagon-unknown-unknown",
            Self::Lanai => "lanai-unknown-unknown",
            Self::LoongArch => "loongarch64-unknown-unknown",
            Self::Mips => "mips-unknown-unknown",
            Self::Msp430 => "msp430-unknown-unknown",
            Self::Nvptx => "nvptx64-nvidia-cuda",
            Self::PowerPc => "powerpc64-unknown-unknown",
            Self::Riscv => "riscv64-unknown-unknown",
            Self::Sparc => "sparc-unknown-unknown",
            Self::SpirV => "spirv64-unknown-unknown",
            Self::SystemZ => "s390x-unknown-unknown",
            Self::Ve => "ve-unknown-unknown",
            Self::Wasm => "wasm32-unknown-unknown",
            Self::X86 => "x86_64-unknown-unknown",
            Self::XCore => "xcore-unknown-unknown",
        }
    }

    /// Register this target with LLVM (idempotent, thread-safe).
    pub fn init(self) {
        match self {
            Self::AArch64 => init_aarch64(),
            Self::AmdGpu => init_amdgpu(),
            Self::Arm => init_arm(),
            Self::Avr => init_avr(),
            Self::Bpf => init_bpf(),
            Self::Hexagon => init_hexagon(),
            Self::Lanai => init_lanai(),
            Self::LoongArch => init_loongarch(),
            Self::Mips => init_mips(),
            Self::Msp430 => init_msp430(),
            Self::Nvptx => init_nvptx(),
            Self::PowerPc => init_powerpc(),
            Self::Riscv => init_riscv(),
            Self::Sparc => init_sparc(),
            Self::SpirV => init_spirv(),
            Self::SystemZ => init_systemz(),
            Self::Ve => init_ve(),
            Self::Wasm => init_wasm(),
            Self::X86 => init_x86(),
            Self::XCore => init_xcore(),
        }
    }

    /// All targets.
    pub const ALL: &'static [Self] = &[
        Self::AArch64,
        Self::AmdGpu,
        Self::Arm,
        Self::Avr,
        Self::Bpf,
        Self::Hexagon,
        Self::Lanai,
        Self::LoongArch,
        Self::Mips,
        Self::Msp430,
        Self::Nvptx,
        Self::PowerPc,
        Self::Riscv,
        Self::Sparc,
        Self::SpirV,
        Self::SystemZ,
        Self::Ve,
        Self::Wasm,
        Self::X86,
        Self::XCore,
    ];
}

impl AsRef<str> for Target {
    fn as_ref(&self) -> &str {
        self.as_triple()
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_triple())
    }
}

//  MARK: Bulk init

/// Register every supported target at once.
pub fn init_all() {
    init_aarch64();
    init_amdgpu();
    init_arm();
    init_avr();
    init_bpf();
    init_hexagon();
    init_lanai();
    init_loongarch();
    init_mips();
    init_msp430();
    init_nvptx();
    init_powerpc();
    init_riscv();
    init_sparc();
    init_spirv();
    init_systemz();
    init_ve();
    init_wasm();
    init_x86();
    init_xcore();
}
