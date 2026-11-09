//! On-stack replacement: a function that the VM interprets in a long loop moves into native code while it runs.
//!
//! Replacing the entry of a function (tiering) only helps the next call; a function called once that loops a million times would stay in the
//! interpreter. So the interpreter counts the backward branches of each activation; when a loop header has been entered often enough it asks an
//! [`OsrHook`] (the JIT) for native code that *continues the function from that header*: a function whose parameters are the values the loop
//! needs (the header's block arguments and every value the blocks reachable from the header use but do not define, [`plan`]) and which runs to the
//! end of the original function and returns its result. When there is one, the interpreter calls it with those values (memory is shared: the
//! allocas and the program's data are where they were) and returns what it returns.

use std::sync::Arc;

use super::{Unit, ffi::Signature};
use crate::parser::ir::{
    context::Context,
    ids::{BlockId, OpId, ValueId},
    module::Module,
};

/// What native code needs to continue a function from a loop header.
pub struct Plan {
    pub header: BlockId,
    /// The blocks reachable from the header, in the function's order (the header among them): what the native function contains.
    pub blocks: Vec<BlockId>,
    /// The native function's parameters: the header's block arguments first, then the other values the blocks use and do not define, in the order
    /// the function defines them. The same order on both sides is what makes the values go to the right parameters.
    pub inputs: Vec<ValueId>,
    /// How many of `inputs` are the header's block arguments.
    pub header_args: usize,
}

/// The plan for continuing `func` from its block number `header_index` (the position in the function's region), or `None` when that cannot be
/// done (an op with regions of its own, a value used that nothing defines).
pub fn plan(module: &Module, func: OpId, header_index: usize) -> Option<Plan> {
    let &region = module.op(func).regions.first()?;
    let all: Vec<BlockId> = module.region(region).blocks.to_vec();
    let header = *all.get(header_index)?;
    // where each value is defined, in function order
    let mut ordinal: std::collections::HashMap<ValueId, usize> = std::collections::HashMap::new();
    for &b in &all {
        for &a in &module.block(b).args {
            let n = ordinal.len();
            ordinal.insert(a, n);
        }
        for op in module.block_ops(b) {
            if !module.op(op).regions.is_empty() {
                return None;
            }
            for &(r, _) in module.op(op).results.iter() {
                let n = ordinal.len();
                ordinal.insert(r, n);
            }
        }
    }
    // the blocks reachable from the header
    let mut seen = std::collections::HashSet::new();
    let mut pending = vec![header];
    while let Some(b) = pending.pop() {
        if !seen.insert(b) {
            continue;
        }
        let tail = module.block(b).tail;
        if tail.is_valid() {
            for s in module.op(tail).successors.iter() {
                pending.push(s.block);
            }
        }
    }
    let blocks: Vec<BlockId> = all.iter().copied().filter(|b| seen.contains(b)).collect();
    // what they define, and what they use that is defined elsewhere
    let mut defined = std::collections::HashSet::new();
    for &b in &blocks {
        defined.extend(module.block(b).args.iter().copied());
        for op in module.block_ops(b) {
            defined.extend(module.op(op).results.iter().map(|&(r, _)| r));
        }
    }
    let mut live_in: Vec<ValueId> = Vec::new();
    for &b in &blocks {
        for op in module.block_ops(b) {
            let data = module.op(op);
            for u in data
                .operands
                .iter()
                .chain(data.successors.iter().flat_map(|s| s.args.iter()))
            {
                if !defined.contains(&u.value) && !live_in.contains(&u.value) {
                    live_in.push(u.value);
                }
            }
        }
    }
    for v in &live_in {
        ordinal.get(v)?;
    }
    live_in.sort_by_key(|v| ordinal[v]);
    let mut inputs: Vec<ValueId> = module.block(header).args.to_vec();
    let header_args = inputs.len();
    inputs.extend(live_in);
    Some(Plan {
        header,
        blocks,
        inputs,
        header_args,
    })
}

/// A compiled piece of IR, to build native code from (what the VM interprets, lowered).
#[derive(Clone)]
pub struct OsrUnit(pub(super) Arc<Unit>);

impl OsrUnit {
    pub fn ctx(&self) -> &Arc<Context> {
        &self.0.ctx
    }

    pub fn module(&self) -> &Module {
        &self.0.module
    }
}

/// A loop header that has been entered often.
pub struct OsrSite<'a> {
    pub unit: OsrUnit,
    /// The function, and the `func.func` op of it in `unit`.
    pub function: &'a str,
    pub func: OpId,
    /// The header: the position of the block in the function.
    pub header: usize,
    /// How many times the header has been entered from the end of the loop in this activation.
    pub count: u32,
}

/// Native code that continues a function from a loop header: its boxed entry and the C signature of it.
pub struct OsrEntry {
    pub address: usize,
    pub sig: Signature,
    /// The values the code takes, in order, when they are not the ones [`plan`] says for the module the VM runs (code made from an instrumented copy).
    pub inputs: Option<Vec<crate::parser::ir::ids::ValueId>>,
}

pub trait OsrHook: Send + Sync {
    /// How many entries of a loop header it takes to ask (and to ask again, every few hundred more, while the code is not there yet).
    fn threshold(&self) -> u32;
    /// Native code for this site if there is some; otherwise it may start making it (in the background) and say `None` until it is done. Called
    /// from the interpreting thread: it must not wait.
    fn back_edge(&self, site: &OsrSite<'_>) -> Option<OsrEntry>;
}
