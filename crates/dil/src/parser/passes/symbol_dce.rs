//! `symbol-dce`: a private function nothing reaches is removed.
//!
//! A function is kept when it is not `private` (callers outside this module may exist), or when
//! something kept refers to it by name: a `func.call`, or any other symbol reference in an
//! attribute. What only dead functions refer to is dead too. Declarations (no body) are kept: they
//! stand for code outside, and the lowering of `memref` names `@malloc` and `@free` from them.
//!
//! After `inline` this removes the callees that were inlined everywhere they were called.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{attr::AttrValue, context::Context, ids::OpId, module::Module, walk::ops_under},
    pass::{Effect, Pass, PassCx, PassResult},
};

#[derive(Clone, Copy, Default)]
pub struct SymbolDcePass;

impl Pass for SymbolDcePass {
    fn name(&self) -> &'static str {
        "symbol-dce"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let dead = {
            let module = cx.module();
            // only a whole module knows who calls whom
            if target != module.root {
                return Ok(());
            }
            find_dead(module, ctx, target)
        };
        if dead.is_empty() {
            return Ok(());
        }
        let count = dead.len() as u64;
        let mut ed = cx.edit()?;
        for f in dead {
            if ed.module().ops.contains(f) {
                ed.erase_op(f);
            }
        }
        cx.stat("removed", count);
        Ok(())
    }
}

fn is_private(module: &Module, ctx: &Context, func: OpId) -> bool {
    let key = module.attr_key("sym_visibility");
    match ctx.get_attr(module.op(func).attrs) {
        Some(AttrValue::Dict(items, _)) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
            .is_some_and(
                |v| matches!(v, AttrValue::Str(s, _) if module.get_string(*s) == "private"),
            ),
        _ => false,
    }
}

/// The names `value` refers to as symbols.
fn symbols_in(ctx: &Context, value: &AttrValue, out: &mut Vec<IdentifierId>) {
    match value {
        AttrValue::SymbolRef(path, _) => out.extend(path.iter().copied()),
        AttrValue::List(items, _) => items.iter().for_each(|i| symbols_in(ctx, i, out)),
        AttrValue::Dict(items, _) => {
            for (_, v) in items {
                if let Some(inner) = ctx.get_attr(*v) {
                    symbols_in(ctx, inner, out);
                }
            }
        }
        AttrValue::Typed { value, .. } => {
            if let Some(inner) = ctx.get_attr(*value) {
                symbols_in(ctx, inner, out);
            }
        }
        _ => {}
    }
}

/// The symbols the attributes of `op` itself refer to.
fn refs_of(module: &Module, ctx: &Context, op: OpId, out: &mut Vec<IdentifierId>) {
    if let Some(attrs) = ctx.get_attr(module.op(op).attrs) {
        symbols_in(ctx, attrs, out);
    }
}

pub(crate) fn find_dead(module: &Module, ctx: &Context, root: OpId) -> Vec<OpId> {
    let func = module.intern_string("func.func");
    // most programs have no private function with a body: one look at the arena
    let any = module.ops.iter().any(|(id, op)| {
        op.name == func
            && !op.regions.is_empty()
            && op.parent.is_valid()
            && is_private(module, ctx, id)
    });
    if !any {
        return Vec::new();
    }
    let all = ops_under(module, root);
    let funcs: Vec<OpId> = all
        .iter()
        .copied()
        .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
        .collect();
    let by_name: AHashMap<IdentifierId, OpId> =
        funcs.iter().map(|&f| (module.op(f).sym_name, f)).collect();

    // what each function body refers to, and what is referred to from outside every function
    let mut inside: AHashMap<OpId, Vec<IdentifierId>> = AHashMap::new();
    let mut outside: Vec<IdentifierId> = Vec::new();
    let enclosing: AHashMap<OpId, OpId> = funcs
        .iter()
        .flat_map(|&f| ops_under(module, f).into_iter().map(move |o| (o, f)))
        .collect();
    for &op in &all {
        match enclosing.get(&op) {
            // the function's own attributes (its name, its type) do not use it
            Some(&f) if f == op => {}
            Some(&f) => refs_of(module, ctx, op, inside.entry(f).or_default()),
            None => refs_of(module, ctx, op, &mut outside),
        }
    }

    let mut live: AHashSet<OpId> = AHashSet::new();
    let mut work: Vec<OpId> = funcs
        .iter()
        .copied()
        .filter(|&f| !is_private(module, ctx, f))
        .collect();
    work.extend(outside.iter().filter_map(|n| by_name.get(n).copied()));
    while let Some(f) = work.pop() {
        if !live.insert(f) {
            continue;
        }
        if let Some(refs) = inside.get(&f) {
            work.extend(refs.iter().filter_map(|n| by_name.get(n).copied()));
        }
    }
    funcs
        .into_iter()
        .filter(|&f| !live.contains(&f) && !module.op(f).regions.is_empty())
        .collect()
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

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const CHECKED: &str = "symbol-dce, verify-structure, verify-types";
    const BODY: &str = "(%x: i32) -> i32 {\n func.return %x : i32\n}\n";

    #[test]
    fn a_private_function_nobody_calls_goes_and_a_public_one_stays() {
        let src = format!("func.func private @gone{BODY}func.func @kept{BODY}");
        let text = after(&src, CHECKED);
        assert!(!text.contains("@gone") && text.contains("@kept"), "{text}");
    }

    #[test]
    fn what_a_live_function_calls_stays_and_what_only_dead_ones_call_goes() {
        let src = format!(
            "func.func private @leaf{BODY}\
             func.func private @mid(%x: i32) -> i32 {{\n %y = func.call @leaf(%x) : (i32) -> i32\n func.return %y : i32\n}}\n\
             func.func private @dead_top(%x: i32) -> i32 {{\n %y = func.call @mid(%x) : (i32) -> i32\n func.return %y : i32\n}}\n\
             func.func private @island{BODY}\
             func.func @main(%x: i32) -> i32 {{\n %y = func.call @mid(%x) : (i32) -> i32\n func.return %y : i32\n}}"
        );
        let text = after(&src, CHECKED);
        assert!(
            text.contains("@leaf") && text.contains("@mid") && text.contains("@main"),
            "{text}"
        );
        assert!(
            !text.contains("@dead_top") && !text.contains("@island"),
            "{text}"
        );
    }

    #[test]
    fn a_declaration_stays_and_a_private_function_inlined_everywhere_goes() {
        let src = "func.func private @ext(i32) -> i32\n\
            func.func private @once(%x: i32) -> i32 {\n %y = arith.addi %x, %x : i32\n func.return %y : i32\n}\n\
            func.func @main(%x: i32) -> i32 {\n %y = func.call @once(%x) : (i32) -> i32\n func.return %y : i32\n}";
        let text = after(src, "inline, symbol-dce, verify-structure, verify-types");
        assert!(
            text.contains("@ext") && !text.contains("func.func private @once"),
            "{text}"
        );
        assert!(!text.contains("func.call"), "{text}");
    }
}
