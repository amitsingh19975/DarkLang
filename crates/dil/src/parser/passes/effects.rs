//! `verify-effects`: the functions written `@semantics(no_unwind)` and `@semantics(no_alloc)` are held to it.
//!
//! * **`no_unwind`**: the body has no `cf.assert`, no `cf.panic`, no division (it traps on zero) and no indirect or `dyn` call, and calls only
//!   functions that cannot unwind.
//! * **`no_alloc`**: the body has no `memref.alloc` / `memref.realloc`, no indirect or `dyn` call, and calls only functions that do not allocate.
//!
//! What a function does is found bottom-up, as `purity` does for `pure`: a function with a body is judged by it; a function with none (an
//! `@import`) is taken to unwind and to allocate unless it is tagged (`no_unwind`, `no_alloc`; `allocates` says the second outright).
//! A tag is trusted for the callers of a function with no body, and checked against the body of one that has it.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::errors::diganostic_error::{NoAllocBroken, NoUnwindBroken};
use rayon::prelude::*;

use super::purity::{callee_name, has_semantics};
use crate::parser::{
    ir::{context::Context, ids::OpId, module::Module, walk::ops_under},
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
};

#[derive(Clone, Copy, Default)]
pub struct VerifyEffectsPass;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Effect2 {
    Unwind,
    Alloc,
    Free,
}

/// Whether `name` calls something that is not known until the program runs.
fn calls_unknown(name: &str) -> bool {
    matches!(
        name,
        "func.call_indirect" | "dyn.call" | "gen.call" | "coro.resume" | "async.call" | "async.runtime.resume"
            | "async.runtime.await_and_resume"
    )
}

/// Whether `op` itself (not what it calls) may unwind, allocate or free.
fn local(module: &Module, op: OpId, what: Effect2) -> bool {
    let name = module.get_string(module.op(op).name);
    if calls_unknown(name) {
        return true;
    }
    match (what, name) {
        (Effect2::Unwind, "cf.assert" | "cf.panic" | "contract.requires" | "contract.ensures") => true,
        (Effect2::Unwind, "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui") => true,
        (Effect2::Alloc, "memref.alloc" | "memref.realloc") => true,
        // what LLVM IR or assembly does is not known
        (
            Effect2::Free,
            "memref.dealloc" | "memref.realloc" | "gpu.dealloc" | "gpu.destroy_stream" | "llvm.call" | "llvm.invoke"
            | "llvm.inline_asm",
        ) => true,
        _ => false,
    }
}

/// The functions that may unwind (or allocate, or free): found by looking at every body and calling what is called.
fn may(module: &Module, ctx: &Context, what: Effect2) -> AHashSet<IdentifierId> {
    let func = module.intern_string("func.func");
    let (no_tag, yes_tag) = match what {
        Effect2::Unwind => ("no_unwind", ""),
        // a function with no body that promises not to allocate promises not to free either
        Effect2::Alloc | Effect2::Free => ("no_alloc", "allocates"),
    };
    let mut bodies: Vec<(OpId, IdentifierId)> = Vec::new();
    let mut may: AHashSet<IdentifierId> = AHashSet::new();
    for o in ops_under(module, module.root) {
        let d = module.op(o);
        if d.name != func || !d.sym_name.is_valid() {
            continue;
        }
        let tagged_no = has_semantics(module, ctx, o, no_tag);
        let has_body = d.regions.iter().any(|&r| !module.region(r).blocks.is_empty());
        // `no_alloc` on a body is checked against allocations only, so it says nothing about what the body frees
        if tagged_no && !(what == Effect2::Free && has_body) {
            continue;
        }
        if (!yes_tag.is_empty() && has_semantics(module, ctx, o, yes_tag)) || !has_body {
            may.insert(d.sym_name);
        } else {
            bodies.push((o, d.sym_name));
        }
    }
    // each body is looked at once: what it does itself, or else whom it calls
    let looked: Vec<(bool, Vec<IdentifierId>)> = bodies
        .par_iter()
        .map(|&(f, _)| {
            let mut callees = Vec::new();
            let does = ops_under(module, f).into_iter().any(|op| {
                if op == f {
                    return false;
                }
                if local(module, op, what) {
                    return true;
                }
                if module.get_string(module.op(op).name) == "func.call"
                    && let Some(callee) = callee_name(module, ctx, op)
                {
                    callees.push(callee);
                }
                false
            });
            callees.sort_unstable_by_key(|c| c.index());
            callees.dedup();
            (does, callees)
        })
        .collect();
    // then from the ones known to, up to their callers
    let mut callers: AHashMap<IdentifierId, Vec<IdentifierId>> = AHashMap::new();
    let mut found = Vec::new();
    for (&(_, name), (does, callees)) in bodies.iter().zip(&looked) {
        if *does {
            found.push(name);
            continue;
        }
        for &callee in callees {
            callers.entry(callee).or_default().push(name);
        }
    }
    found.extend(may.iter().copied());
    may.extend(found.iter().copied());
    while let Some(name) = found.pop() {
        for &caller in callers.get(&name).into_iter().flatten() {
            if may.insert(caller) {
                found.push(caller);
            }
        }
    }
    may
}

/// Whole-program set of functions that may unwind (including bodyless `@import` functions not tagged
/// `@semantics(no_unwind)`).
pub fn may_unwind_functions(module: &Module, ctx: &Context) -> AHashSet<IdentifierId> {
    may(module, ctx, Effect2::Unwind)
}

/// Whole-program set of functions that may free memory (including bodyless `@import` functions not
/// tagged `@semantics(no_alloc)`). Freeing is not allocating: a destructor only frees.
pub fn may_free_functions(module: &Module, ctx: &Context) -> AHashSet<IdentifierId> {
    may(module, ctx, Effect2::Free)
}

impl Pass for VerifyEffectsPass {
    fn name(&self) -> &'static str {
        "verify-effects"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx();
        let module = cx.module();
        let func = module.intern_string("func.func");
        // most programs tag nothing: one look at the functions
        let tagged: Vec<(OpId, bool, bool)> = ops_under(module, target)
            .into_iter()
            .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid() && !module.op(o).regions.is_empty())
            .map(|o| (o, has_semantics(module, ctx, o, "no_unwind"), has_semantics(module, ctx, o, "no_alloc")))
            .filter(|&(_, u, a)| u || a)
            .collect();
        if tagged.is_empty() {
            return Ok(());
        }
        let unwinds = tagged.iter().any(|t| t.1).then(|| may(module, ctx, Effect2::Unwind));
        let allocs = tagged.iter().any(|t| t.2).then(|| may(module, ctx, Effect2::Alloc));
        let mut found: Vec<(OpId, String, String, Effect2)> = Vec::new();
        let mut seen: AHashMap<(OpId, bool), ()> = AHashMap::new();
        for (f, no_unwind, no_alloc) in tagged {
            let fname = module.get_ident(module.op(f).sym_name).to_owned();
            for (wanted, what, set) in [(no_unwind, Effect2::Unwind, &unwinds), (no_alloc, Effect2::Alloc, &allocs)] {
                let Some(set) = set.as_ref().filter(|_| wanted) else { continue };
                let offender = ops_under(module, f).into_iter().find(|&op| {
                    op != f
                        && (local(module, op, what)
                            || (module.get_string(module.op(op).name) == "func.call"
                                && callee_name(module, ctx, op).is_some_and(|c| set.contains(&c))))
                });
                if let Some(op) = offender
                    && seen.insert((f, what == Effect2::Unwind), ()).is_none()
                {
                    let name = match callee_name(module, ctx, op).filter(|_| module.get_string(module.op(op).name) == "func.call") {
                        Some(c) => format!("call of @{}", module.get_ident(c)),
                        None => module.get_string(module.op(op).name).to_owned(),
                    };
                    found.push((op, fname.clone(), name, what));
                }
            }
        }
        let failed = !found.is_empty();
        for (op, f, name, what) in found {
            let at = format!("@{f}");
            match what {
                Effect2::Unwind => cx.diagnostics().error_at(op, NoUnwindBroken::diag(&at, &name)),
                Effect2::Alloc | Effect2::Free => cx.diagnostics().error_at(op, NoAllocBroken::diag(&at, &name)),
            }
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn check(src: &str) -> (String, bool) {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("verify-effects", &registry).expect("a known pass")).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        (capture.take(), ok)
    }

    const EXTERN: &str = "func.func private @ext(i32) -> i32\n";
    const SAFE_EXTERN: &str = "func.func private @ext(i32) -> i32 attributes {semantics = \"no_unwind,no_alloc\"}\n";

    #[test]
    fn a_no_unwind_function_may_not_trap_or_call_what_may() {
        let f = |decls: &str, body: &str| {
            format!("{decls}func.func @inner(%a: i32, %b: i32) -> i32 {{\n {body}\n}}\n\
                func.func @f(%a: i32, %b: i32) -> i32 attributes {{semantics = \"no_unwind\"}} {{\n %r = func.call @inner(%a, %b) : (i32, i32) -> i32\n func.return %r : i32\n}}")
        };
        let plain = "%s = arith.addi %a, %b : i32\n func.return %s : i32";
        let (report, ok) = check(&f("", plain));
        assert!(ok, "{report}");
        let (report, ok) = check(&f("", "%s = arith.divsi %a, %b : i32\n func.return %s : i32"));
        assert!(!ok && report.contains("E364") && report.contains("@inner"), "{report}");
        // an extern with no body is taken to unwind unless it says it does not
        let calls_ext = "%s = func.call @ext(%a) : (i32) -> i32\n func.return %s : i32";
        let (report, ok) = check(&f(EXTERN, calls_ext));
        assert!(!ok && report.contains("E364"), "{report}");
        let (report, ok) = check(&f(SAFE_EXTERN, calls_ext));
        assert!(ok, "{report}");
    }

    #[test]
    fn a_no_alloc_function_may_not_allocate_or_call_what_may() {
        let f = |decls: &str, body: &str| {
            format!("{decls}func.func @inner(%n: index) {{\n {body}\n func.return\n}}\n\
                func.func @f(%n: index) attributes {{semantics = \"no_alloc\"}} {{\n func.call @inner(%n) : (index) -> ()\n func.return\n}}")
        };
        let (report, ok) = check(&f("", "%c = arith.addi %n, %n : index"));
        assert!(ok, "{report}");
        let (report, ok) = check(&f("", "%m = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %m : memref<?xi32>"));
        assert!(!ok && report.contains("E365") && report.contains("@inner"), "{report}");
        // a tag on a function with no body is trusted by its callers
        let decls = "func.func private @ext(index) attributes {semantics = \"allocates\"}\n";
        let (report, ok) = check(&f(decls, "func.call @ext(%n) : (index) -> ()"));
        assert!(!ok && report.contains("E365"), "{report}");
    }
}
