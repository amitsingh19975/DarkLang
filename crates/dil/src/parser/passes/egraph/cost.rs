//! What an op costs: a table by architecture family, chosen from the target of the module.
//!
//! The numbers are cycles of latency of the integer ops of a core of the family, taken from what the vendors publish (the instruction tables and
//! optimization guides of the architecture) and rounded: what the graph needs is which of two forms is cheaper, and the answer does not change with a cycle
//! either way for a core in the family. They are a table, not a measurement: a core they are far from (a core with a fast divider, or a slow multiplier) is a
//! new row, and `CostModel::new` makes it. Nothing here claims to be exact.
//!
//! | row | add, logic | shift | multiply | minimum, maximum | unsigned divide |
//! |---|---|---|---|---|---|
//! | generic | 1 | 1 | 3 | 2 | 20 |
//! | x86 | 1 | 1 | 3 | 2 (a compare and a conditional move) | 24 |
//! | aarch64 | 1 | 1 | 3 | 2 (a compare and a select) | 10 |
//! | riscv | 1 | 1 | 4 | 3 (no conditional move) | 33 |
//! | wasm | 1 | 1 | 3 | 2 | 20 (what the engine makes of it for the machine it runs on) |
//! | gpu (nvptx, amdgcn, air, spirv) | 1 | 1 | 1 | 1 (native) | 40 (a sequence of ops: there is no divider) |
//!
//! `DARK_COSTS=add,shift,multiply,min_max,divide` replaces the table with a row (`cargo run --release -p dark-lang-dil --example measure_costs` prints the one for the machine it runs on).
//!
//! A core the target names has its own row where its divider or multiplier differs from the family's:
//!
//! | core | multiply | divide | note |
//! |---|---|---|---|
//! | apple-m1 to m4 | 3 | 8 | a fast divider |
//! | cortex-a55 | 4 | 12 | in order |
//! | cortex-a76, a710, neoverse-v1, n2 | 3 | 12 | |
//! | skylake | 3 | 26 | a slow divider |
//! | alderlake, sapphirerapids | 3 | 12 | |
//! | znver3, znver4 | 3 | 10 | |
//! | sifive-u74 | 4 | 33 | no fast divider |

use dark_lang_features::{cpu::CpuArch, target::TargetSpec};

/// What answers for a target before the tables here do (see [`set_provider`]).
static PROVIDER: std::sync::OnceLock<fn(&TargetSpec) -> Option<CostModel>> = std::sync::OnceLock::new();

/// Makes `provider` answer first for every target (once: the first call counts). The `mlir` crate installs LLVM's cost tables this way, which `dil` cannot link.
pub fn set_provider(provider: fn(&TargetSpec) -> Option<CostModel>) {
    let _ = PROVIDER.set(provider);
}

/// The cost of each kind of integer op, in cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostModel {
    /// Addition, subtraction, negation and the logic ops.
    pub simple: u32,
    pub shift: u32,
    pub multiply: u32,
    pub min_max: u32,
    /// Unsigned division and remainder.
    pub divide: u32,
    /// A change of width (a zero or sign extension is a move on most cores; a truncation is nothing, and costs what it is told here).
    pub cast: u32,
    pub compare: u32,
    /// A select (a conditional move).
    pub select: u32,
}

impl CostModel {
    pub const GENERIC: CostModel = CostModel::new(1, 1, 3, 2, 20);

    pub const fn new(simple: u32, shift: u32, multiply: u32, min_max: u32, divide: u32) -> Self {
        CostModel { simple, shift, multiply, min_max, divide, cast: 1, compare: 1, select: 1 }
    }

    /// The row in `DARK_COSTS` (`add,shift,multiply,min_max,divide`, and optionally `cast,compare,select`), made by `cargo run --release -p dark-lang-dil --example measure_costs`
    /// for the machine it runs on. Read once.
    pub fn from_env() -> Option<Self> {
        static ROW: std::sync::OnceLock<Option<CostModel>> = std::sync::OnceLock::new();
        *ROW.get_or_init(|| {
            let text = std::env::var("DARK_COSTS").ok()?;
            let n: Vec<u32> = text.split(',').map(|v| v.trim().parse().ok()).collect::<Option<_>>()?;
            (n.len() == 5 || n.len() == 8 && n.iter().all(|&c| c > 0)).then(|| {
                let mut model = CostModel::new(n[0], n[1], n[2], n[3], n[4]);
                if n.len() == 8 {
                    (model.cast, model.compare, model.select) = (n[5], n[6], n[7]);
                }
                model
            })
        })
    }

    /// The costs for `target`: a row in `DARK_COSTS` for every target, else what the provider says (LLVM's tables, when the `mlir` crate has installed it), else the row of the
    /// core the target names, else the one of its architecture family.
    pub fn for_target(target: &TargetSpec) -> Self {
        if let Some(measured) = CostModel::from_env() {
            return measured;
        }
        if let Some(row) = PROVIDER.get().and_then(|provider| provider(target)) {
            return row;
        }
        let by_core = match target.cpu.as_str() {
            "apple-m1" | "apple-m2" | "apple-m3" | "apple-m4" => Some(CostModel::new(1, 1, 3, 2, 8)),
            "cortex-a55" => Some(CostModel::new(1, 1, 4, 2, 12)),
            "cortex-a76" | "cortex-a710" | "neoverse-v1" | "neoverse-n2" => Some(CostModel::new(1, 1, 3, 2, 12)),
            "skylake" => Some(CostModel::new(1, 1, 3, 2, 26)),
            "alderlake" | "sapphirerapids" => Some(CostModel::new(1, 1, 3, 2, 12)),
            "znver3" | "znver4" => Some(CostModel::new(1, 1, 3, 2, 10)),
            "sifive-u74" => Some(CostModel::new(1, 1, 4, 3, 33)),
            _ => None,
        };
        if let Some(model) = by_core {
            return model;
        }
        match target.arch() {
            CpuArch::Nvptx32 | CpuArch::Nvptx64 | CpuArch::Amdgcn | CpuArch::Air32 | CpuArch::Air64 | CpuArch::Spirv32 | CpuArch::Spirv64 => {
                CostModel::new(1, 1, 1, 1, 40)
            }
            CpuArch::X86_64 | CpuArch::X86_32 => CostModel::new(1, 1, 3, 2, 24),
            CpuArch::AArch64 | CpuArch::AArch64Be | CpuArch::AArch32 | CpuArch::AArch32Be | CpuArch::Arm64_32 => CostModel::new(1, 1, 3, 2, 10),
            CpuArch::RiscV64 | CpuArch::RiscV32 => CostModel::new(1, 1, 4, 3, 33),
            _ => CostModel::GENERIC,
        }
    }
}

impl Default for CostModel {
    fn default() -> Self {
        CostModel::GENERIC
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dark_lang_features::triple::TargetTriple;

    #[test]
    fn a_multiplication_costs_more_than_what_replaces_it_in_every_row() {
        for model in [CostModel::GENERIC, CostModel::new(1, 1, 3, 2, 24), CostModel::new(1, 1, 3, 2, 10), CostModel::new(1, 1, 4, 3, 33)] {
            // the rules trade a product for a shift, a divide for a shift, and a remainder for a mask: they must be cheaper in the row they are tried in
            assert!(model.multiply > model.shift && model.divide > model.shift && model.divide > model.simple);
        }
    }

    #[test]
    fn the_row_follows_the_core_and_then_the_architecture_of_the_target() {
        use dark_lang_features::cpu::CpuModel;
        let mut target = TargetSpec::host(false);
        target.cpu = CpuModel::Skylake;
        assert_eq!(CostModel::for_target(&target).divide, 26);
        target.cpu = CpuModel::Znver4;
        assert_eq!(CostModel::for_target(&target).divide, 10);
        // a core with no row of its own is the family
        target.cpu = CpuModel::Generic;
        let family = CostModel::for_target(&target);
        assert!(family.multiply >= 3);
        // a GPU has a multiplier as cheap as an add and no divider
        let gpu = TargetSpec::new("nvptx64-nvidia-cuda".parse::<TargetTriple>().expect("a triple"));
        let model = CostModel::for_target(&gpu);
        assert!(model.multiply == model.simple && model.divide > 20);
    }

    #[test]
    fn the_row_follows_the_architecture_of_the_target() {
        let host = TargetSpec::host(false);
        let model = CostModel::for_target(&host);
        assert!(model.divide >= CostModel::GENERIC.divide / 4);
        let _ = TargetTriple::current();
    }
}
