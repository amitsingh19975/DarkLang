//! `prove-lifetimes`: the `memref.alloc` and `memref.dealloc` whose ownership is proven and consumed, marked `untracked`, so that `track-allocations`
//! leaves them out: the ownership check already proved what the tracker would find out at run time.
//!
//! `ownership` (a part of the standard pipeline) has shown that every owner made in the module is consumed exactly once on every path: by a
//! `memref.dealloc`, by a call that takes it (`{own}`), by being returned (`{own}` result) or handed on. Such a block is not a leak, not a double free,
//! and not a use after free, whatever the program does next, and a record of it would only cost. Two cases, by how far the proof reaches:
//!
//! * **A closed module**: no `{unchecked}` op, no `{alias}` parameter, no `memref.leak`, `memref.realloc` or bridge to a raw `ptr`
//!   (`ptr.from_memref`, `ptr.to_memref`). Every `memref` buffer then comes from a `memref.alloc` of the module, and goes through the checked
//!   modes to a `memref.dealloc` of the module, whichever functions it passes through: *every* alloc and dealloc is marked. (Marking only one end of
//!   a block would report a free of a block nobody recorded, so the two ends go together.)
//! * **Otherwise**, one function at a time: an alloc whose only uses are a `memref.dealloc` (not `{unchecked}`), reads and writes of its elements,
//!   `memref.dim`, `memref.copy`, a `memref.cast` (followed), and lending it (`{borrow}`, `{mut}`, `{out}`) to a function of the module, is settled
//!   by this function alone, and it and its dealloc are marked. What is returned, given away or stored stays tracked, and so do the deallocs of
//!   parameters, in step with their allocations.
//!
//! Never marked: the blocks of raw `ptr` code (`malloc` and `free` called by hand: nothing says who owns them), and a buffer leaked on purpose
//! (`memref.leak`), which is what the report is for.

use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
    },
    rewrite::{GreedyConfig, PatternPass, PatternSet, Rewriter},
};

/// The attribute that says a block needs no record.
pub const UNTRACKED: &str = "untracked";

/// The function of the module that a call names, if any.
fn callee_op(rw: &Rewriter<'_, '_>, call: OpId) -> Option<OpId> {
    let AttrValue::SymbolRef(path, _) = rw.m().attr(call, "callee")? else { return None };
    let name = rw.module().get_ident(*path.last()?);
    let module = rw.module();
    module
        .block_ops(module.module_block())
        .find(|&f| module.get_string(module.op(f).name) == "func.func" && module.op(f).sym_name.is_valid() && module.get_ident(module.op(f).sym_name) == name)
}

/// The deallocs that end the life of `alloc`, when this function alone settles it; `None` when anything else happens to the buffer.
fn settled(rw: &Rewriter<'_, '_>, alloc: OpId) -> Option<Vec<OpId>> {
    let mut values: Vec<ValueId> = rw.results(alloc).to_vec();
    let mut deallocs = Vec::new();
    let mut at = 0;
    while at < values.len() {
        let v = values[at];
        at += 1;
        for user in rw.user_ops(v) {
            let operands: Vec<ValueId> = rw.module().op(user).operands.iter().map(|o| o.value).collect();
            let position = |i: usize| operands.get(i) == Some(&v);
            // the buffer must appear only where it is the memory (never as a value that is stored or passed on)
            let only_at = |allowed: &[usize]| operands.iter().enumerate().all(|(i, o)| *o != v || allowed.contains(&i));
            match rw.m().name(user) {
                "memref.dealloc" => {
                    if rw.m().attr(user, "unchecked").is_some() || !position(0) || !only_at(&[0]) {
                        return None;
                    }
                    deallocs.push(user);
                }
                "memref.cast" => {
                    if !only_at(&[0]) {
                        return None;
                    }
                    values.extend(rw.results(user));
                }
                "memref.load" | "memref.dim" => {
                    if !only_at(&[0]) {
                        return None;
                    }
                }
                "memref.store" => {
                    if !only_at(&[1]) {
                        return None;
                    }
                }
                "memref.copy" => {}
                "func.call" => {
                    if rw.m().attr(user, "unchecked").is_some() {
                        return None;
                    }
                    let callee = callee_op(rw, user)?;
                    let modes = super::ownership::parameter_modes(rw.module(), rw.ctx(), callee)?;
                    for (i, o) in operands.iter().enumerate() {
                        if *o == v && !matches!(modes.get(i), Some(Some("borrow" | "mut" | "out"))) {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    Some(deallocs)
}

/// Whether every `memref` of the module is accounted for by the ownership check (see the module's documentation).
fn closed(rw: &Rewriter<'_, '_>) -> bool {
    let module = rw.module();
    for (id, op) in module.ops.iter() {
        let name = module.get_string(op.name);
        if matches!(name, "memref.leak" | "memref.realloc" | "ptr.from_memref" | "ptr.to_memref") || rw.m().attr(id, "unchecked").is_some() {
            return false;
        }
        if name == "func.func" {
            let aliased = super::ownership::parameter_modes(module, rw.ctx(), id).is_some_and(|modes| modes.iter().any(|m| *m == Some("alias")));
            if aliased {
                return false;
            }
        }
    }
    true
}

pub fn prove_lifetimes() -> PatternPass {
    let mut set = PatternSet::new();
    // whether the whole module is closed: worked out once, when the first op is looked at
    let closed_module = std::sync::Arc::new(std::sync::OnceLock::<bool>::new());
    let mark = |rw: &mut Rewriter<'_, '_>, ops: &[OpId]| {
        let unit = rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        for &op in ops {
            rw.modify(op, |m| m.set_attr(UNTRACKED, unit));
        }
    };
    let whole = closed_module.clone();
    set.on("memref.alloc").named("prove-lifetime").run(move |rw, op| {
        if rw.m().attr(op, UNTRACKED).is_some() || rw.m().attr(op, "unchecked").is_some() {
            return None;
        }
        if *whole.get_or_init(|| closed(rw)) {
            mark(rw, &[op]);
            return Some(());
        }
        let deallocs = settled(rw, op)?;
        // freed on every path is `ownership`'s proof; with no dealloc at all the block would have been reported there
        if deallocs.is_empty() {
            return None;
        }
        mark(rw, &[&[op][..], &deallocs[..]].concat());
        Some(())
    });
    let whole = closed_module.clone();
    set.on("memref.dealloc").named("prove-lifetime-dealloc").run(move |rw, op| {
        if rw.m().attr(op, UNTRACKED).is_some() || rw.m().attr(op, "unchecked").is_some() || !*whole.get_or_init(|| closed(rw)) {
            return None;
        }
        mark(rw, &[op]);
        Some(())
    });
    PatternPass::new("prove-lifetimes", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}
