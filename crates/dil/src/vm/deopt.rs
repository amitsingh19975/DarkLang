//! Deoptimization: native code that gives a call back to the interpreter from the middle of a function.
//!
//! The interpreter counts how many times each block of a function was entered. After [`CALLS`] calls, the blocks that were never entered although a block before
//! them was are *rare*, and a [`DeoptHook`] (the JIT) is told. It builds the function natively without them: where the code would go to a rare block it
//! instead calls a *resume entry* of the VM, which runs the function on from that block (the reverse of [`super::osr`]: the values the block needs, its
//! arguments and what it uses from before, are passed in, as OSR passes them out), and the native function returns what the interpreter returns. LLVM then
//! optimizes a function without the paths that never run.

use crate::parser::ir::{ids::{OpId, ValueId}, module::Module};

use super::{ffi::Signature, osr::OsrUnit};

/// The number of interpreted calls of a function after which its rare blocks are looked for.
pub const CALLS: u32 = 64;

/// A function whose calls never entered some blocks.
pub struct DeoptSite<'a> {
    pub unit: OsrUnit,
    pub function: &'a str,
    pub func: OpId,
    /// The calls it had when this was looked at.
    pub calls: u32,
    /// The positions of the blocks (in the function) that were never entered.
    pub rare: Vec<usize>,
    /// Makes the entry of the VM that runs the function on from the block at that position.
    pub resume: &'a dyn Fn(usize) -> Result<Resume, String>,
}

/// An entry of the VM that continues a function from a block, called with the boxed convention (`void(slots, result)`).
pub struct Resume {
    pub address: usize,
    /// What it takes: the block's arguments, then the values it uses from before; and what it returns (what the function returns).
    pub sig: Signature,
    pub inputs: Vec<ValueId>,
    pub header_args: usize,
}

pub trait DeoptHook: Send + Sync {
    fn rare_blocks(&self, site: &DeoptSite<'_>);
}

/// The positions of the blocks never entered that a block entered (or the first one) goes to, and that native code could leave to the interpreter.
pub(super) fn rare_blocks(code: &super::code::FuncCode, module: &Module, func: OpId) -> Vec<usize> {
    let Some(&region) = module.op(func).regions.first() else {
        return Vec::new();
    };
    let blocks = &module.region(region).blocks;
    let entered = |at: usize| {
        at == 0
            || code
                .entries
                .get(at)
                .is_some_and(|n| n.load(std::sync::atomic::Ordering::Relaxed) > 0)
    };
    let mut rare = Vec::new();
    for (j, &from) in blocks.iter().enumerate() {
        if !entered(j) {
            continue;
        }
        let tail = module.block(from).tail;
        if !tail.is_valid() {
            continue;
        }
        for succ in module.op(tail).successors.iter() {
            let Some(to) = blocks.iter().position(|b| *b == succ.block) else {
                continue;
            };
            if !entered(to) && !rare.contains(&to) && super::osr::plan(module, func, to).is_some() {
                rare.push(to);
            }
        }
    }
    rare.sort_unstable();
    rare
}
