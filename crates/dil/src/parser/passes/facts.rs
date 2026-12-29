//! `export-facts`: what the program's modes and purity tell a backend, written as hints on the IR.
//!
//! A backend that optimizes (MLIR, Cranelift) knows nothing of ownership, and what it would have to find out by analysis is
//! already known here. The hints are the ones LLVM calls by these names, and each leaves the mode it comes from in place:
//!
//! * **A parameter** that points at memory gets the hints of its mode: `own` is `noalias`; `borrow` is `readonly` and
//!   `nocapture`; `mut` is `noalias` and `nocapture`; `out` is `noalias`, `writeonly` and `nocapture`. A result that is `own`
//!   is `noalias` (a buffer nobody else holds).
//! * **A function** marked `pure` gets `memory = "none"` when it takes no address and `"read"` when it does: it writes nothing.
//! * **A load** from a buffer that is a `{borrow}` parameter (or a view of one) gets `readonly`: nobody writes it while the
//!   function runs, so the value may be loaded once and moved (Cranelift's `readonly` memory flag).
//!
//! `strip-ownership` (in `--lower`) turns the modes into the same parameter hints and removes them; this pass is for the
//! IR that goes to a backend as it is.

use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId},
        loc::TokenSpanIndex,
        module::Module,
        types::Type,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult},
    passes::{
        mem_opt::{Alias, Root, allocations, roots_of},
        ownership::{callees, function_hints, parameter_modes},
        purity::pure_functions,
    },
};

#[derive(Clone, Copy, Default)]
pub struct ExportFactsPass;

fn has_attr(module: &Module, ctx: &Context, op: OpId, key: &str) -> bool {
    crate::parser::rewrite::Matchers::new(module, ctx)
        .attr(op, key)
        .is_some()
}

fn points_at_memory(ctx: &Context, ty: crate::parser::ir::ids::TypeId) -> bool {
    matches!(
        ctx.get_type(ty.base()),
        Some(Type::Memref { .. } | Type::Unranked { .. } | Type::Ptr)
    )
}

/// `list` (a `arg_attrs` or `res_attrs`) with the precomputed sound hints `per_item` added, for
/// entries of `types` that point at memory. `None` when nothing is added.
fn with_hints(
    module: &Module,
    ctx: &Context,
    list: &AttrValue,
    types: &[crate::parser::ir::ids::TypeId],
    per_item: &[Vec<&'static str>],
) -> Option<AttrValue> {
    let AttrValue::List(items, span) = list else {
        return None;
    };
    let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    let mut changed = false;
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let AttrValue::Dict(entries, s) = item else {
            out.push(item.clone());
            continue;
        };
        let mut entries = entries.clone();
        if types.get(i).is_some_and(|t| points_at_memory(ctx, *t)) {
            for &hint in per_item.get(i).map_or(&[][..], |v| v.as_slice()) {
                let key = module.attr_key(hint);
                if !entries.iter().any(|(k, _)| *k == key) {
                    entries.push((key, unit));
                    changed = true;
                }
            }
        }
        out.push(AttrValue::Dict(entries, *s));
    }
    changed.then(|| AttrValue::List(out, *span))
}

impl Pass for ExportFactsPass {
    fn name(&self) -> &'static str {
        "export-facts"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (functions, modes, pure, effects, may_unwind, may_free) = {
            let module = cx.module();
            let func = module.intern_string("func.func");
            let functions: Vec<OpId> = ops_under(module, target)
                .into_iter()
                .filter(|&o| module.op(o).name == func)
                .collect();
            let modes: AHashMap<IdentifierId, Vec<Option<&'static str>>> =
                ops_under(module, module.root)
                    .into_iter()
                    .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
                    .filter_map(|o| Some((module.op(o).sym_name, parameter_modes(module, ctx, o)?)))
                    .collect();
            // each only reads the module, so they run side by side
            let ((pure, effects), (may_unwind, may_free)) = rayon::join(
                || {
                    rayon::join(
                        || pure_functions(module, ctx, module.root),
                        || super::purity::infer_effects(module, ctx, module.root),
                    )
                },
                || {
                    rayon::join(
                        || super::effects::may_unwind_functions(module, ctx),
                        || super::effects::may_free_functions(module, ctx),
                    )
                },
            );
            (functions, modes, pure, effects, may_unwind, may_free)
        };
        let mut ed = cx.edit()?;
        let (mut hinted, mut readonly) = (0u64, 0u64);
        let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        // the hints below change attributes, not which functions there are
        let by_symbol = callees(ed.module());
        for f in functions {
            let signature = {
                let m = crate::parser::rewrite::Matchers::new(ed.module(), ctx);
                match m.attr(f, "function_type") {
                    Some(AttrValue::Type(ty, _)) => match ctx.get_type(ty.base()) {
                        Some(Type::Func(sig)) => Some(sig.clone()),
                        _ => None,
                    },
                    _ => None,
                }
            };
            let Some(sig) = signature else { continue };
            // the hints of the modes (computed with the sound preconditions from `strip.rs`)
            let hints = function_hints(ed.module(), ctx, &by_symbol, f);
            for (key, types, per_item) in [
                ("arg_attrs", sig.inputs.to_vec(), &hints.params),
                ("res_attrs", sig.outputs.to_vec(), &hints.results),
            ] {
                let new = {
                    let m = crate::parser::rewrite::Matchers::new(ed.module(), ctx);
                    m.attr(f, key)
                        .and_then(|list| with_hints(ed.module(), ctx, list, &types, per_item))
                };
                if let Some(new) = new {
                    let id: AttrId = ctx.intern_attr(new);
                    ed.set_attr(ctx, f, key, id);
                    hinted += 1;
                }
            }
            // what a pure function does to memory
            let sym = ed.module().op(f).sym_name;
            if sym.is_valid() && pure.contains(&sym) && !has_attr(ed.module(), ctx, f, "memory") {
                fn type_contains_memory(ctx: &Context, ty: crate::parser::ir::ids::TypeId) -> bool {
                    match ctx.get_type(ty.base()) {
                        Some(Type::Memref { .. } | Type::Unranked { .. } | Type::Ptr) => true,
                        Some(Type::Struct { fields, .. }) => {
                            fields.iter().any(|fld| type_contains_memory(ctx, fld.ty))
                        }
                        Some(Type::Array { elem, .. }) => type_contains_memory(ctx, *elem),
                        _ => false,
                    }
                }
                let takes_address = sig
                    .inputs
                    .iter()
                    .chain(&sig.outputs)
                    .any(|t| type_contains_memory(ctx, *t));
                // `read` becomes LLVM's "reads argument memory only", which is wrong for a function that reads through a
                // pointer it took out of a struct (or anywhere else): nothing is said of that one
                let only_arguments = effects.get(&sym).is_some_and(|e| e.is_argmem_only() && !e.writes_argmem);
                if !takes_address || only_arguments {
                    let id = ed
                        .module()
                        .intern_string(if takes_address { "read" } else { "none" });
                    let value = ctx.intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
                    ed.set_attr(ctx, f, "memory", value);
                    hinted += 1;
                }
            } else if sym.is_valid()
                && !has_attr(ed.module(), ctx, f, "memory")
                && !has_attr(ed.module(), ctx, f, "argmem_effect")
                && let Some(&eff) = effects.get(&sym)
                && eff.is_argmem_only()
                && eff.writes_argmem
            {
                let label = if eff.reads_argmem { "readwrite" } else { "write" };
                let id = ed.module().intern_string(label);
                let value = ctx.intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
                ed.set_attr(ctx, f, "argmem_effect", value);
                hinted += 1;
            }
            // Propagate verified/declared `@semantics(no_unwind)` and `@semantics(no_alloc)` to LLVM
            // (`nounwind` on `@import` and bodies; `nofree` on functions that free nothing).
            if sym.is_valid() && !has_attr(ed.module(), ctx, f, "naked") {
                if !may_unwind.contains(&sym) && !has_attr(ed.module(), ctx, f, "nounwind") {
                    ed.set_attr(ctx, f, "nounwind", unit);
                    hinted += 1;
                }
                if !may_free.contains(&sym) && !has_attr(ed.module(), ctx, f, "nofree") {
                    ed.set_attr(ctx, f, "nofree", unit);
                    hinted += 1;
                }
            }
            // loads from what only the caller may write
            let Some(&region) = ed.module().op(f).regions.first() else {
                continue;
            };
            let roots = roots_of(&ed, ctx, f, region, &modes, &allocations(ed.module(), f));
            let loads: Vec<OpId> = ops_under(ed.module(), f)
                .into_iter()
                .filter(|&o| ed.module().get_string(ed.module().op(o).name) == "memref.load")
                .collect();
            for load in loads {
                let Some(first) = ed.module().op(load).operands.first().map(|u| u.value) else {
                    continue;
                };
                let alias = Alias {
                    module: ed.module(),
                    roots: &roots,
                };
                if roots.get(&alias.root(first)) == Some(&Root::Borrowed)
                    && !has_attr(ed.module(), ctx, load, "readonly")
                {
                    ed.set_attr(ctx, load, "readonly", unit);
                    readonly += 1;
                }
            }
        }
        drop(ed);
        cx.stat("hinted", hinted);
        cx.stat("readonly-loads", readonly);
        Ok(())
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

    fn exported(src: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(
            Pipeline::parse(
                "purity, export-facts, verify-structure, verify-types",
                &registry,
            )
            .unwrap(),
        );
        manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("{}", capture.take()));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        text
    }

    const SRC: &str = "func.func private @mk(index) -> memref<?xi32> attributes {res_attrs = [{own}]}\n\
        func.func @sum(%a: memref<?xi32> {borrow}, %i: index) -> i32 attributes {pure} {\n %v = memref.load %a[%i] : memref<?xi32>\n func.return %v : i32\n}\n\
        func.func @fill(%d: memref<?xi32> {mut}, %s: memref<?xi32> {borrow}, %i: index) {\n %v = memref.load %s[%i] : memref<?xi32>\n memref.store %v, %d[%i] : memref<?xi32>\n %w = memref.load %d[%i] : memref<?xi32>\n func.return\n}\n\
        func.func @twice(%x: i32) -> i32 attributes {pure} {\n %r = arith.addi %x, %x : i32\n func.return %r : i32\n}";

    #[test]
    fn a_mode_is_the_hints_a_backend_knows_and_stays() {
        let text = exported(SRC);
        assert!(
            text.contains("%a: memref<?xi32> {borrow, readonly, nocapture}"),
            "{text}"
        );
        assert!(
            text.contains("%d: memref<?xi32> {mut, noalias, nocapture}"),
            "{text}"
        );
        // a result that is owned is a buffer nobody else holds
        assert!(text.contains("res_attrs = [{own, noalias}]"), "{text}");
    }

    #[test]
    fn a_pure_function_says_what_it_does_to_memory() {
        let text = exported(SRC);
        assert!(
            text.contains("memory = \"read\"") && text.contains("memory = \"none\""),
            "{text}"
        );
        // one that is not declared pure says nothing
        let fill = text
            .split("func.func @fill")
            .nth(1)
            .unwrap_or("")
            .split("func.func")
            .next()
            .unwrap_or("");
        assert!(!fill.contains("memory"), "{text}");
        // the one that reads through a parameter reads; the one with no address touches nothing
        let sum = text.split("func.func @sum").nth(1).unwrap_or("");
        assert!(
            sum.split("func.func")
                .next()
                .unwrap_or("")
                .contains("memory = \"read\""),
            "{text}"
        );
        let twice = text.split("func.func @twice").nth(1).unwrap_or("");
        assert!(twice.contains("memory = \"none\""), "{text}");
    }

    #[test]
    fn only_a_load_from_a_borrowed_buffer_is_readonly() {
        let text = exported(SRC);
        assert!(
            text.contains("memref.load %s[%i] {readonly}")
                && text.contains("memref.load %a[%i] {readonly}"),
            "{text}"
        );
        // what the function may itself write is not
        assert!(
            text.contains("memref.load %d[%i] :")
                && !text.contains("memref.load %d[%i] {readonly}"),
            "{text}"
        );
    }

    /// What one function does is found in its callers, also round a cycle of them.
    #[test]
    fn what_a_callee_does_reaches_its_callers_round_a_cycle() {
        let text = exported(
            "func.func @a(%m: memref<?xi32> {own}) {\n func.call @b(%m) : (memref<?xi32>) -> ()\n func.return\n}\n\
            func.func @b(%m: memref<?xi32> {own}) {\n func.call @a(%m) : (memref<?xi32>) -> ()\n func.call @release(%m) : (memref<?xi32>) -> ()\n func.return\n}\n\
            func.func @release(%m: memref<?xi32> {own}) {\n memref.dealloc %m : memref<?xi32>\n func.return\n}\n\
            func.func @keeps(%x: i32) -> i32 {\n %r = func.call @keeps(%x) : (i32) -> i32\n func.return %r : i32\n}",
        );
        let header = |name: &str| text.lines().find(|l| l.contains("func.func") && l.contains(&format!("@{name}("))).expect("the function").to_owned();
        assert!(!header("a").contains("nofree") && !header("b").contains("nofree"), "{text}");
        assert!(header("keeps").contains("nofree"), "{text}");
    }

    /// A destructor allocates nothing and still frees: told `nofree`, LLVM may assume the memory lives on.
    #[test]
    fn what_frees_is_not_marked_nofree() {
        let text = exported(
            "func.func @release(%a: memref<?xi32> {own}) {\n memref.dealloc %a : memref<?xi32>\n func.return\n}\n\
            func.func @through(%a: memref<?xi32> {own}) {\n func.call @release(%a) : (memref<?xi32>) -> ()\n func.return\n}\n\
            func.func @keeps(%x: i32) -> i32 {\n func.return %x : i32\n}",
        );
        let header = |name: &str| text.lines().find(|l| l.contains(&format!("@{name}("))).expect("the function").to_owned();
        assert!(!header("release").contains("nofree"), "{text}");
        assert!(!header("through").contains("nofree"), "{text}");
        assert!(header("keeps").contains("nofree"), "{text}");
    }
}
