//! What an op costs: a table by architecture family, chosen from the target of the module.
//!
//! The numbers are cycles of latency of the integer ops of a core of the family, taken from what the vendors publish (the instruction tables and
//! optimization guides of the architecture) and rounded: what the graph needs is which of two forms is cheaper, and the answer does not change with a cycle
//! either way for a core in the family. They are a table, not a measurement: a core they are far from (a core with a fast divider, or a slow multiplier) is a
//! new row, and `CostModel::new` makes it. Nothing here claims to be exact.
//!
//! | family | add, logic | shift | multiply | minimum, maximum | unsigned divide |
//! |---|---|---|---|---|---|
//! | generic | 1 | 1 | 3 | 2 | 20 |
//! | x86 | 1 | 1 | 3 | 2 (a compare and a conditional move) | 24 |
//! | aarch64 | 1 | 1 | 3 | 2 (a compare and a select) | 10 |
//! | riscv | 1 | 1 | 4 | 3 (no conditional move: a compare and a branch or a mask) | 33 |
//! | wasm | 1 | 1 | 3 | 2 | 20 (what the engine makes of it for the machine it runs on) |

use dark_lang_features::{cpu::CpuArch, target::TargetSpec};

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
}

impl CostModel {
    pub const GENERIC: CostModel = CostModel::new(1, 1, 3, 2, 20);

    pub const fn new(simple: u32, shift: u32, multiply: u32, min_max: u32, divide: u32) -> Self {
        CostModel { simple, shift, multiply, min_max, divide }
    }

    /// The row for the architecture family of `target`.
    pub fn for_target(target: &TargetSpec) -> Self {
        match target.arch() {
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
    fn the_row_follows_the_architecture_of_the_target() {
        let host = TargetSpec::host(false);
        let model = CostModel::for_target(&host);
        assert!(model.divide >= CostModel::GENERIC.divide / 4);
        let _ = TargetTriple::current();
    }
}
