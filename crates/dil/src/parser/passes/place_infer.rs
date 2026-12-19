//! `explain-places`: what each function does to the regions of its parameters, worked out from the bodies (`doc/place-tree.md`,
//! section 4), and printed. It changes nothing and refuses nothing: it is how the inferred summary is compared with the marks
//! (`invalidates_views`, `stores_arguments`, `opens_region`) before anything is built on it.
//!
//! It starts from the fewest leaves: an implementation of `alloc` or `resize` of an allocator takes from its first argument, a
//! `@loans(end)` call ends it, `opens_region` divides it. Everything else is inferred.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    ir::{
        context::Context,
        ids::{OpId, ValueId},
        module::Module,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult},
    passes::{region_tree::Targets, threads::Threads},
};

const TAKE: u8 = 1;
const END: u8 = 2;
const DIVIDE: u8 = 4;

/// Bit `i`: parameter `i`.
type Params = u64;

struct Function {
    op: OpId,
    params: Vec<ValueId>,
    ops: Vec<OpId>,
    /// Which parameters each value is, or was taken out of.
    from: AHashMap<ValueId, Params>,
}

/// The values of `f` that are its parameters or were taken out of them: fields, what a handle or a closure's environment holds,
/// and what a local slot was given.
fn derive(module: &Module, f: &mut Function) {
    for (i, &p) in f.params.iter().enumerate().take(64) {
        f.from.insert(p, 1 << i);
    }
    let name = |op: OpId| module.get_string(module.op(op).name);
    loop {
        let mut changed = false;
        for &op in &f.ops {
            let d = module.op(op);
            let of = |v: ValueId| f.from.get(&v).copied().unwrap_or(0);
            let (into, bits): (Vec<ValueId>, Params) = match name(op) {
                "llvm.load" | "llvm.getelementptr" | "struct.extract" | "llvm.extractvalue" => {
                    (d.results.iter().map(|r| r.0).collect(), d.operands.first().map_or(0, |u| of(u.value)))
                }
                "struct.make" => (d.results.iter().map(|r| r.0).collect(), d.operands.iter().fold(0, |b, u| b | of(u.value))),
                // a slot holds what it was given: what is read back from it is that
                "llvm.store" => match d.operands.as_slice() {
                    [value, slot] => (vec![slot.value], of(value.value)),
                    _ => continue,
                },
                // the data or the vtable of a handle: a call given one value (and the context) that hands back a pointer to it
                "func.call" if d.operands.len() <= 2 => {
                    (d.results.iter().map(|r| r.0).collect(), d.operands.first().map_or(0, |u| of(u.value)))
                }
                _ => continue,
            };
            if bits == 0 {
                continue;
            }
            for v in into {
                let held = f.from.entry(v).or_default();
                changed |= *held | bits != *held;
                *held |= bits;
            }
        }
        if !changed {
            break;
        }
    }
}

/// What the name of a function (`resize$461$3`) is before its instance numbers.
fn base(module: &Module, f: OpId) -> &str {
    module.get_ident(module.op(f).sym_name).split('$').next().unwrap_or_default()
}

/// Each function's effects on its parameters, by `(function, parameter)`.
pub(crate) fn infer(module: &Module, ctx: &Context) -> AHashMap<OpId, AHashMap<usize, u8>> {
    let threads = Threads::new(module, ctx);
    let targets = Targets::new(module, ctx, &threads);
    let functions: Vec<Function> = threads
        .functions()
        .filter_map(|op| {
            let entry = module.op(op).regions.first().and_then(|&r| module.region(r).blocks.first().copied())?;
            let params = module.block(entry).args.to_vec();
            let mut f = Function { op, params, ops: ops_under(module, op), from: AHashMap::new() };
            derive(module, &mut f);
            Some(f)
        })
        .collect();
    // the leaves: `alloc` and `resize` of an allocator, and the thunks its vtable reaches them through
    let takes = |f: OpId| matches!(base(module, f), "alloc" | "resize");
    let mut leaves: AHashSet<OpId> = AHashSet::new();
    for entry in targets.implementations("Allocator") {
        if takes(entry) {
            leaves.insert(entry);
        }
        for op in ops_under(module, entry) {
            if module.get_string(module.op(op).name) == "func.call"
                && let Some(callee) = threads.named(op, "callee").filter(|&c| takes(c))
            {
                leaves.extend([entry, callee]);
            }
        }
    }
    let mut found: AHashMap<OpId, AHashMap<usize, u8>> = leaves.into_iter().map(|f| (f, AHashMap::from_iter([(0, TAKE)]))).collect();
    // round and round until nothing is added: an effect is only ever added, so it ends
    loop {
        let mut changed = false;
        for f in &functions {
            for &op in &f.ops {
                let d = module.op(op);
                let name = module.get_string(d.name);
                if !matches!(name, "func.call" | "func.call_indirect" | "dyn.call") {
                    continue;
                }
                let (called, skip) = targets.of(op);
                let mut effects: AHashMap<usize, u8> = AHashMap::new();
                let says = |t: OpId, word: &str| threads.says(t, word);
                if name == "dyn.call" && threads.attr(op, "loans").is_some_and(|a| targets.is_text(a, "end")) {
                    *effects.entry(0).or_default() |= END;
                }
                for &t in &called {
                    if says(t, "opens_region") {
                        *effects.entry(0).or_default() |= DIVIDE;
                    }
                    if threads.attr(t, "loans").is_some_and(|a| targets.is_text(a, "end")) {
                        *effects.entry(0).or_default() |= END;
                    }
                    for (&i, &e) in found.get(&t).into_iter().flatten() {
                        *effects.entry(i).or_default() |= e;
                    }
                }
                for (i, e) in effects {
                    // (a `dyn.call`'s vtable and an indirect call's callee stand before the parameters)
                    let Some(arg) = d.operands.get(if name == "dyn.call" && i == 0 { 0 } else { i + skip }) else { continue };
                    let bits = match f.from.get(&arg.value) {
                        Some(&bits) => bits,
                        None => continue,
                    };
                    for p in (0..f.params.len().min(64)).filter(|p| bits & (1 << p) != 0) {
                        let have = found.entry(f.op).or_default().entry(p).or_default();
                        changed |= *have | e != *have;
                        *have |= e;
                    }
                }
            }
        }
        if !changed {
            return found;
        }
    }
}

/// `explain-places` (see the module documentation).
#[derive(Default, Clone, Copy)]
pub struct ExplainPlacesPass;

impl Pass for ExplainPlacesPass {
    fn name(&self) -> &'static str {
        "explain-places"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let module = cx.module();
        if target != module.root {
            return Ok(());
        }
        let ctx = cx.ctx();
        let found = infer(module, ctx);
        let threads = Threads::new(module, ctx);
        for f in threads.functions() {
            let context = threads.context_position(f);
            let mut parts: Vec<(usize, u8)> = found.get(&f).into_iter().flatten().map(|(&p, &e)| (p, e)).collect();
            parts.sort_unstable();
            let inferred: Vec<String> = parts
                .iter()
                .map(|&(p, e)| {
                    let what: Vec<&str> =
                        [(TAKE, "take"), (END, "end"), (DIVIDE, "divide")].iter().filter(|x| e & x.0 != 0).map(|x| x.1).collect();
                    let param = if context == Some(p) { "context".to_owned() } else { p.to_string() };
                    format!("{}({param})", what.join("+"))
                })
                .collect();
            let marked: Vec<&str> =
                ["invalidates_views", "stores_arguments", "opens_region"].into_iter().filter(|w| threads.says(f, w)).collect();
            if !inferred.is_empty() || !marked.is_empty() {
                println!("places {} inferred=[{}] marked=[{}]", module.get_ident(module.op(f).sym_name), inferred.join(" "), marked.join(" "));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testing::convert::run;

    /// `@take` is an allocator's `alloc`; `@push` reaches it through a field of what it is given, and `@twice` through `@push`.
    #[test]
    fn what_takes_from_a_parameter_is_inferred_through_calls() {
        let c = run(
            "llvm.mlir.global private constant @table(0 : i64) {vtable_trait = \"Allocator\", relocs = [{offset = 0, symbol = @alloc, addend = 0}]} : i64
func.func private @alloc(%self: !llvm.ptr) {
  func.return
}
func.func private @push(%vec: !llvm.ptr, %x: i64) {
  %field = llvm.getelementptr %vec[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %a = llvm.load %field : !llvm.ptr -> !llvm.ptr
  func.call @alloc(%a) : (!llvm.ptr) -> ()
  func.return
}
func.func private @twice(%x: i64, %vec: !llvm.ptr) {
  func.call @push(%vec, %x) : (!llvm.ptr, i64) -> ()
  func.return
}
func.func private @reads(%vec: !llvm.ptr) {
  %a = llvm.load %vec : !llvm.ptr -> i64
  func.return
}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = super::infer(&c.module, &c.ctx);
        let mut takes: Vec<(String, usize)> = found
            .iter()
            .flat_map(|(&f, params)| {
                let name = c.module.get_ident(c.module.op(f).sym_name).to_owned();
                params.iter().filter(|(_, e)| **e & super::TAKE != 0).map(move |(&p, _)| (name.clone(), p))
            })
            .collect();
        takes.sort();
        assert_eq!(takes, [("alloc".to_owned(), 0), ("push".to_owned(), 0), ("twice".to_owned(), 1)]);
    }
}
