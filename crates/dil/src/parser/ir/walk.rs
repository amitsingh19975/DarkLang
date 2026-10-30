//! Walking the ops under an op, in program order, on several threads.
//!
//! The module is a tree of intrusive lists, and walking one is a chase from op to op through
//! memory: for a big module that is the first cost of every pass that looks at all of it. The ops
//! directly under the root are cut into runs, each run is walked on its own thread, and the runs'
//! results are joined in order, so the output is what one thread walking in program order gives.

use rayon::prelude::*;

use crate::parser::ir::{ids::OpId, module::Module};

/// Fewer ops than this directly under the root are walked on the calling thread.
const PAR_MIN: usize = 4096;

/// Pushes the children of `op` (the ops of the blocks of its regions) on `stack` so that popping
/// gives them in program order.
fn push_children(module: &Module, op: OpId, stack: &mut Vec<OpId>) {
    let start = stack.len();
    for &region in &module.op(op).regions {
        for &block in &module.region(region).blocks {
            stack.extend(module.block_ops(block));
        }
    }
    stack[start..].reverse();
}

/// Walks `tops` and everything under each, each op before what is under it.
fn walk<A>(module: &Module, tops: &[OpId], acc: &mut A, visit: &impl Fn(&mut A, OpId)) {
    let mut stack: Vec<OpId> = tops.iter().rev().copied().collect();
    while let Some(op) = stack.pop() {
        visit(acc, op);
        push_children(module, op, &mut stack);
    }
}

/// `visit` called on every op under `root` in program order (`root` itself first, if
/// `include_root`), on accumulators made by `init`: one for each run the walk was cut into, in
/// order, so concatenating them is the result of one thread walking in program order. (The root,
/// if it is visited, has the first.)
pub fn fold<A: Send>(
    module: &Module,
    root: OpId,
    include_root: bool,
    init: impl Fn() -> A + Sync,
    visit: impl Fn(&mut A, OpId) + Sync,
) -> Vec<A> {
    let mut first = init();
    if include_root {
        visit(&mut first, root);
    }
    let mut direct = Vec::new();
    push_children(module, root, &mut direct);
    // `push_children` leaves them reversed for popping: program order again
    direct.reverse();

    if direct.len() < PAR_MIN {
        walk(module, &direct, &mut first, &visit);
        return vec![first];
    }
    let chunk = direct
        .len()
        .div_ceil(rayon::current_num_threads() * 4)
        .max(256);
    let mut parts: Vec<A> = direct
        .par_chunks(chunk)
        .map(|run| {
            let mut acc = init();
            walk(module, run, &mut acc, &visit);
            acc
        })
        .collect();
    parts.insert(0, first);
    parts
}

/// `visit` called on every op under `root` in program order (`root` itself first, if
/// `include_root`), each call pushing what it wants kept on the output.
pub fn collect<T: Send>(
    module: &Module,
    root: OpId,
    include_root: bool,
    visit: impl Fn(OpId, &mut Vec<T>) + Sync,
) -> Vec<T> {
    let parts = fold(module, root, include_root, Vec::new, |out, op| {
        visit(op, out)
    });
    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for part in parts {
        out.extend(part);
    }
    out
}

/// Every op under `root` (not `root`), in program order.
pub fn ops_under(module: &Module, root: OpId) -> Vec<OpId> {
    collect(module, root, false, |op, out| out.push(op))
}
