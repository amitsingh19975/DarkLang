//! `flatten-modules`: a `spirv.module` gives its functions, globals and constants to the module around it, as it does when the VM lowers it. It is a name for a wrapper and no
//! more, so the JIT, which builds the functions of the top level one at a time, runs it first and sees the functions of the module as functions of the program.

use crate::parser::rewrite::{GreedyConfig, PatternPass, PatternSet};

pub fn flatten_modules() -> PatternPass {
    let mut set = PatternSet::new();
    crate::parser::dialects::tables::module_patterns(&mut set);
    PatternPass::new("flatten-modules", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}
