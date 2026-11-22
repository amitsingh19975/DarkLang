//! Architecture tables for assembly bodies.
//!
//! Register names, symbolic immediates (condition codes, barriers, rounding modes) and shift
//! keywords come from the committed ISA blobs (`crates/isa/isa_gen/out`), so nothing here is
//! hand-maintained and no LLVM is involved. Architectures register lazily: a blob is
//! decompressed on first use, not when the context is created.

use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
};

use dark_lang_adt::radix_trie::RadixTrie;
use dark_lang_isa::{Isa, load_zlib};

use crate::parser::cst::asm::{AsmArch, AsmArchs, AsmWord};

macro_rules! blob {
    ($name:literal) => {
        &include_bytes!(concat!(
            "../../../../../isa/isa_gen/out/",
            $name,
            ".isa.blob.zz"
        ))[..]
    };
}

/// Friendly register class names for `ins(gp64 $a = %a)`, mapped to the blob's class names. A blob
/// class name (`GPR64`) is accepted as written too.
type ClassAliases = &'static [(&'static str, &'static str)];

const AARCH64_CLASSES: ClassAliases = &[
    ("gp32", "GPR32"),
    ("gp64", "GPR64"),
    ("fp8", "FPR8"),
    ("fp16", "FPR16"),
    ("fp32", "FPR32"),
    ("fp64", "FPR64"),
    ("fp128", "FPR128"),
];

const X86_CLASSES: ClassAliases = &[
    ("gp8", "GR8"),
    ("gp16", "GR16"),
    ("gp32", "GR32"),
    ("gp64", "GR64"),
    ("xmm", "VR128"),
    ("ymm", "VR256"),
    ("zmm", "VR512"),
];

const RISCV_CLASSES: ClassAliases = &[("gp64", "GPR"), ("fp32", "FPR32"), ("fp64", "FPR64")];

/// PTX registers come in a few widths whatever the type: `.s32`, `.u32`, `.f32` and `.b32` all
/// live in a 32-bit register. There are no 8-bit registers; bytes use the 16-bit class.
const PTX_CLASSES: ClassAliases = &[
    ("pred", "B1"),
    ("b8", "B16"),
    ("u8", "B16"),
    ("s8", "B16"),
    ("b16", "B16"),
    ("u16", "B16"),
    ("s16", "B16"),
    ("f16", "B16"),
    ("b32", "B32"),
    ("u32", "B32"),
    ("s32", "B32"),
    ("f32", "B32"),
    ("b64", "B64"),
    ("u64", "B64"),
    ("s64", "B64"),
    ("f64", "B64"),
    ("b128", "B128"),
];

const AMDGCN_CLASSES: ClassAliases = &[
    ("sgpr32", "SReg_32"),
    ("sgpr64", "SReg_64"),
    ("vgpr32", "VGPR_32"),
    ("vgpr64", "VReg_64"),
    ("agpr32", "AGPR_32"),
];

/// WebAssembly is a stack machine: operands come from the stack, and the text format names no
/// registers. The blob's `%i32.0`-style names belong to LLVM's register form, which is also accepted.
fn wasm_aliases(word: &str) -> bool {
    word.starts_with('$') || word.starts_with('%')
}

/// PTX registers are declared by the program (`.reg .f32 %f<10>`), so the blob's `%r0`... are only
/// what LLVM happens to name them: any `%name` is a register.
fn ptx_aliases(word: &str) -> bool {
    word.len() > 1 && word.starts_with('%')
}

/// `v0`, `s105`, `a255`, `ttmp3`, the ranges `v[0:3]`, and the named registers the blob keeps under
/// other spellings.
fn amdgcn_aliases(word: &str) -> bool {
    let digits = |rest: &str| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    if let Some(rest) = word.strip_prefix("ttmp") {
        return digits(rest) || rest.starts_with('[');
    }
    match word.as_bytes().first() {
        Some(b'v' | b's' | b'a') => {
            let rest = &word[1..];
            digits(rest) || (rest.starts_with('[') && rest.ends_with(']'))
        }
        _ => matches!(
            word,
            "vcc"
                | "vcc_lo"
                | "vcc_hi"
                | "exec"
                | "exec_lo"
                | "exec_hi"
                | "m0"
                | "scc"
                | "null"
                | "flat_scratch"
                | "flat_scratch_lo"
                | "flat_scratch_hi"
        ),
    }
}

const X86_PREFIXES: &[&str] = &[
    "lock", "rep", "repe", "repz", "repne", "repnz", "xacquire", "xrelease", "bnd", "notrack",
];

/// An architecture answered from an ISA blob.
pub struct IsaArch {
    name: &'static str,
    isa: Isa<'static>,
    /// Lowercased members of every symbolic value class except shifts: `eq`, `sy`, `rne`.
    symbols: HashSet<String>,
    /// `lsl`, `sxtw`, ...
    shifts: HashSet<String>,
    prefixes: &'static [&'static str],
    classes: ClassAliases,
    /// Register spellings the blob lacks (ABI names such as RISC-V `a0`).
    aliases: fn(&str) -> bool,
    /// SIMD radix tries built once on load for O(|prefix| + K) LSP completion.
    mnemonics_trie: RadixTrie<&'static str>,
    registers_trie: RadixTrie<&'static str>,
    shifts_trie: RadixTrie<String>,
    symbols_trie: RadixTrie<String>,
}

fn no_aliases(_: &str) -> bool {
    false
}

/// `lr`, `fp`, `xzr`, `wzr`: names the blob keeps under other spellings.
fn aarch64_aliases(word: &str) -> bool {
    matches!(word, "lr" | "fp" | "xzr" | "wzr" | "wsp")
}

/// MIPS ABI names the blob lacks (`sp`, `zero`, `ra` and `gp` it has): `v0-v1`, `a0-a3`, `t0-t9`,
/// `s0-s7`, `k0-k1`, `at`.
fn mips_aliases(word: &str) -> bool {
    let numbered = |prefix: &str, max: u32| {
        word.strip_prefix(prefix)
            .and_then(|n| n.parse::<u32>().ok())
            .is_some_and(|n| {
                n <= max && word.bytes().skip(prefix.len()).all(|b| b.is_ascii_digit())
            })
    };
    word == "at"
        || numbered("v", 1)
        || numbered("a", 3)
        || numbered("t", 9)
        || numbered("s", 7)
        || numbered("k", 1)
}

/// RISC-V ABI names: `zero ra sp gp tp fp`, `t0-t6`, `s0-s11`, `a0-a7`, and `ft`/`fs`/`fa`.
fn riscv_aliases(word: &str) -> bool {
    if matches!(word, "zero" | "ra" | "sp" | "gp" | "tp" | "fp") {
        return true;
    }
    let numbered = |prefix: &str, max: u32| {
        word.strip_prefix(prefix)
            .and_then(|n| n.parse::<u32>().ok())
            .is_some_and(|n| n <= max && !word.ends_with(|c: char| !c.is_ascii_digit()))
    };
    numbered("t", 6)
        || numbered("s", 11)
        || numbered("a", 7)
        || numbered("ft", 11)
        || numbered("fs", 11)
        || numbered("fa", 7)
}

impl IsaArch {
    fn load(
        name: &'static str,
        zz: &'static [u8],
        prefixes: &'static [&'static str],
        classes: ClassAliases,
        aliases: fn(&str) -> bool,
    ) -> Arc<dyn AsmArch> {
        let isa = load_zlib(zz).expect("the committed ISA blob is valid");
        let mut symbols = HashSet::new();
        let mut shifts = HashSet::new();
        for class in &isa.value_classes {
            let target = if matches!(class.name, "shiftkind" | "extendkind") {
                &mut shifts
            } else {
                &mut symbols
            };
            target.extend(class.values.iter().map(|v| v.to_ascii_lowercase()));
        }
        let mut mnemonics_trie = RadixTrie::new();
        for m in isa.mnemonics() {
            mnemonics_trie.insert_str(&m.to_ascii_lowercase(), m);
        }

        let mut seen_regs = HashSet::new();
        let mut registers_trie = RadixTrie::new();
        for r in isa.reg_classes.iter().flat_map(|c| c.regs.iter().copied()) {
            if seen_regs.insert(r) {
                registers_trie.insert_str(&r.to_ascii_lowercase(), r);
            }
        }
        let extra_aliases: &[&'static str] = match name {
            "aarch64" => &["lr", "fp", "xzr", "wzr", "wsp"],
            "riscv64" => &[
                "zero", "ra", "sp", "gp", "tp", "fp", "a0", "a1", "a2", "a3", "a4", "a5", "a6",
                "a7", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s0", "s1", "s2", "s3", "s4", "s5",
                "s6", "s7", "s8", "s9", "s10", "s11",
            ],
            _ => &[],
        };
        for &alias in extra_aliases {
            if seen_regs.insert(alias) {
                registers_trie.insert_str(alias, alias);
            }
        }

        let mut shifts_trie = RadixTrie::new();
        for s in &shifts {
            shifts_trie.insert_str(s, s.clone());
        }
        let mut symbols_trie = RadixTrie::new();
        for s in &symbols {
            symbols_trie.insert_str(s, s.clone());
        }

        Arc::new(Self {
            name,
            isa,
            symbols,
            shifts,
            prefixes,
            classes,
            aliases,
            mnemonics_trie,
            registers_trie,
            shifts_trie,
            symbols_trie,
        })
    }

    /// The blob behind this architecture, for verification passes.
    pub fn isa(&self) -> &Isa<'static> {
        &self.isa
    }

    /// The blob class name for a friendly class word (`gp64` -> `GPR64`), or the word itself
    /// when it already names a blob class.
    pub fn blob_class(&self, word: &str) -> Option<&str> {
        if let Some((_, class)) = self
            .classes
            .iter()
            .find(|(alias, _)| alias.eq_ignore_ascii_case(word))
        {
            return Some(class);
        }
        self.isa
            .reg_classes
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(word))
            .map(|c| c.name)
    }
}

impl IsaArch {
    /// The class words `ins(gp64 $a = %a)` accepts: the friendly ones, then the blob's own names.
    pub fn class_words(&self) -> Vec<&str> {
        let mut words: Vec<&str> = self.classes.iter().map(|(alias, _)| *alias).collect();
        words.extend(self.isa.reg_classes.iter().map(|c| c.name));
        words
    }

    /// The instruction prefixes of the architecture (`lock`, `rep` on x86-64).
    pub fn prefix_words(&self) -> &'static [&'static str] {
        self.prefixes
    }

    /// Returns up to `limit` mnemonics starting with `prefix` (case-insensitive) via SIMD
    /// `RadixTrie` prefix search.
    pub fn matching_mnemonics(&self, prefix: &str, limit: usize) -> Vec<&'static str> {
        trie_prefix_str_refs(&self.mnemonics_trie, prefix, limit)
    }

    /// Returns up to `limit` registers (including ABI aliases) starting with `prefix`
    /// (case-insensitive) via SIMD `RadixTrie` prefix search.
    pub fn matching_registers(&self, prefix: &str, limit: usize) -> Vec<&'static str> {
        trie_prefix_str_refs(&self.registers_trie, prefix, limit)
    }

    /// Returns up to `limit` shift/extend keywords starting with `prefix` (case-insensitive).
    pub fn matching_shifts(&self, prefix: &str, limit: usize) -> Vec<&str> {
        let lower = prefix.to_ascii_lowercase();
        self.shifts_trie
            .prefix_search_str(&lower, limit)
            .into_iter()
            .map(String::as_str)
            .collect()
    }

    /// Returns up to `limit` symbolic immediate keywords starting with `prefix` (case-insensitive).
    pub fn matching_symbols(&self, prefix: &str, limit: usize) -> Vec<&str> {
        let lower = prefix.to_ascii_lowercase();
        self.symbols_trie
            .prefix_search_str(&lower, limit)
            .into_iter()
            .map(String::as_str)
            .collect()
    }

    /// The registers of the blob, each once, for suggestions.
    pub fn register_names(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        self.isa
            .reg_classes
            .iter()
            .flat_map(|c| c.regs.iter().copied())
            .filter(|r| seen.insert(*r))
            .collect()
    }

    /// A register spelling the blob lacks but the architecture has (`lr`, `xzr`, RISC-V `a0`).
    pub fn is_alias(&self, word: &str) -> bool {
        (self.aliases)(&word.to_ascii_lowercase())
    }

    /// Whether `word` names a register of this architecture, by the blob or by an alias.
    pub fn is_register(&self, word: &str) -> bool {
        self.isa.is_valid_reg(word) || self.is_alias(word)
    }
}

fn trie_prefix_str_refs(
    trie: &RadixTrie<&'static str>,
    prefix: &str,
    limit: usize,
) -> Vec<&'static str> {
    let lower = prefix.to_ascii_lowercase();
    let window = limit.saturating_mul(4).max(limit);
    let mut out: Vec<&'static str> = trie
        .prefix_search_str(&lower, window)
        .into_iter()
        .copied()
        .collect();
    out.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    out.truncate(limit);
    out
}

impl AsmArch for IsaArch {
    fn name(&self) -> &str {
        self.name
    }

    fn isa_arch(&self) -> Option<&IsaArch> {
        Some(self)
    }

    fn classify(&self, word: &str) -> AsmWord {
        let lower = word.to_ascii_lowercase();
        if self.shifts.contains(&lower) {
            AsmWord::Shift
        } else if self.isa.is_valid_reg(word) || (self.aliases)(&lower) {
            AsmWord::Register
        } else if self.symbols.contains(&lower) {
            AsmWord::SymImm
        } else {
            AsmWord::Name
        }
    }

    fn is_prefix(&self, word: &str) -> bool {
        self.prefixes.iter().any(|p| p.eq_ignore_ascii_case(word))
    }

    fn is_reg_class(&self, word: &str) -> bool {
        self.blob_class(word).is_some()
    }
}

/// One shared instance per architecture for the whole process: the blobs are immutable data,
/// and decompressing and indexing one (x86_64 is ~300 KiB) must not happen once per `Context`.
macro_rules! shared_arch {
    ($archs:expr, $name:literal, $load:expr) => {{
        $archs.register_lazy($name, || {
            static ARCH: OnceLock<Arc<dyn AsmArch>> = OnceLock::new();
            ARCH.get_or_init(|| $load).clone()
        });
    }};
}

/// Register every architecture this build ships, lazily.
pub fn register_builtin(archs: &AsmArchs) {
    shared_arch!(
        archs,
        "aarch64",
        IsaArch::load(
            "aarch64",
            blob!("aarch64"),
            &[],
            AARCH64_CLASSES,
            aarch64_aliases
        )
    );
    shared_arch!(
        archs,
        "x86_64",
        IsaArch::load(
            "x86_64",
            blob!("x86_64"),
            X86_PREFIXES,
            X86_CLASSES,
            no_aliases
        )
    );
    shared_arch!(
        archs,
        "riscv64",
        IsaArch::load(
            "riscv64",
            blob!("riscv64"),
            &[],
            RISCV_CLASSES,
            riscv_aliases
        )
    );
    shared_arch!(
        archs,
        "mips",
        IsaArch::load("mips", blob!("mips"), &[], &[], mips_aliases)
    );
    shared_arch!(
        archs,
        "powerpc",
        IsaArch::load("powerpc", blob!("powerpc"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "sparc",
        IsaArch::load("sparc", blob!("sparc"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "systemz",
        IsaArch::load("systemz", blob!("systemz"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "avr",
        IsaArch::load("avr", blob!("avr"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "msp430",
        IsaArch::load("msp430", blob!("msp430"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "lanai",
        IsaArch::load("lanai", blob!("lanai"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "xcore",
        IsaArch::load("xcore", blob!("xcore"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "ve",
        IsaArch::load("ve", blob!("ve"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "loongarch",
        IsaArch::load("loongarch", blob!("loongarch"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "arm",
        IsaArch::load("arm", blob!("arm"), &[], &[], no_aliases)
    );
    shared_arch!(
        archs,
        "wasm",
        IsaArch::load("wasm", blob!("wasm"), &[], &[], wasm_aliases)
    );
    archs.register(Arc::new(super::spirv::SpirvArch));
    shared_arch!(
        archs,
        "ptx",
        IsaArch::load("ptx", blob!("ptx"), &[], PTX_CLASSES, ptx_aliases)
    );
    shared_arch!(
        archs,
        "amdgcn",
        IsaArch::load(
            "amdgcn",
            blob!("amdgcn"),
            &[],
            AMDGCN_CLASSES,
            amdgcn_aliases
        )
    );
}
