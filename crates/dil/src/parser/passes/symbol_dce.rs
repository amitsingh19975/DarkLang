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
    ir::{attr::AttrValue, context::Context, ids::OpId, module::Module},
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

fn is_private_func(module: &Module, ctx: &Context, func: OpId) -> bool {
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

fn is_private_global(module: &Module, ctx: &Context, global: OpId) -> bool {
    let linkage_key = module.attr_key("linkage");
    let vis_key = module.attr_key("sym_visibility");
    match ctx.get_attr(module.op(global).attrs) {
        Some(AttrValue::Dict(items, _)) => items.iter().any(|&(k, v)| {
            if k == linkage_key {
                ctx.get_attr(v).is_some_and(|val| {
                    matches!(val, AttrValue::Str(s, _) if matches!(module.get_string(*s), "private" | "internal"))
                })
            } else if k == vis_key {
                ctx.get_attr(v).is_some_and(|val| {
                    matches!(val, AttrValue::Str(s, _) if module.get_string(*s) == "private")
                })
            } else {
                false
            }
        }),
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

/// The symbols the attributes of `op` itself refer to (skipping cached symbol-free `AttrId`s).
fn refs_of(
    module: &Module,
    ctx: &Context,
    op: OpId,
    no_sym_ref_attrs: &mut AHashSet<crate::parser::ir::ids::AttrId>,
    out: &mut Vec<IdentifierId>,
) {
    let aid = module.op(op).attrs;
    if !aid.is_valid() || no_sym_ref_attrs.contains(&aid) {
        return;
    }
    let before = out.len();
    if let Some(attrs) = ctx.get_attr(aid) {
        symbols_in(ctx, attrs, out);
    }
    if out.len() == before {
        no_sym_ref_attrs.insert(aid);
    }
}

pub(crate) fn find_dead(module: &Module, ctx: &Context, root: OpId) -> Vec<OpId> {
    use crate::parser::ir::dialect::op_id::{FuncOp, LlvmOp};
    // most programs have no private function with a body or private global: one look at the arena
    let any = module.ops.iter().any(|(id, op)| {
        op.parent.is_valid()
            && ((op.op_id == FuncOp::FUNC
                && !op.regions.is_empty()
                && is_private_func(module, ctx, id))
                || (op.op_id == LlvmOp::MLIR_GLOBAL && is_private_global(module, ctx, id)))
    });
    if !any {
        return Vec::new();
    }

    let mut funcs: Vec<OpId> = Vec::new();
    let mut globals: Vec<OpId> = Vec::new();
    let mut by_name: AHashMap<IdentifierId, OpId> = AHashMap::new();
    let mut inside: AHashMap<OpId, Vec<IdentifierId>> = AHashMap::new();
    let mut outside: Vec<IdentifierId> = Vec::new();
    let mut no_sym_ref_attrs: AHashSet<crate::parser::ir::ids::AttrId> = AHashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn walk(
        module: &Module,
        ctx: &Context,
        op: OpId,
        enclosing: Option<OpId>,
        funcs: &mut Vec<OpId>,
        globals: &mut Vec<OpId>,
        by_name: &mut AHashMap<IdentifierId, OpId>,
        inside: &mut AHashMap<OpId, Vec<IdentifierId>>,
        outside: &mut Vec<IdentifierId>,
        no_sym_ref_attrs: &mut AHashSet<crate::parser::ir::ids::AttrId>,
    ) {
        let data = module.op(op);
        let is_func = data.op_id == FuncOp::FUNC;
        let next_enclosing = if (is_func || data.op_id == LlvmOp::MLIR_GLOBAL) && data.sym_name.is_valid() {
            if is_func { &mut *funcs } else { &mut *globals }.push(op);
            by_name.insert(data.sym_name, op);
            // what its own attributes name (a function's `contract_pre`, a global's `relocs`) is used where it is
            refs_of(module, ctx, op, no_sym_ref_attrs, inside.entry(op).or_default());
            Some(op)
        } else {
            match enclosing {
                Some(owner) => {
                    refs_of(module, ctx, op, no_sym_ref_attrs, inside.entry(owner).or_default())
                }
                None => refs_of(module, ctx, op, no_sym_ref_attrs, outside),
            }
            enclosing
        };
        for &r in &data.regions {
            for &b in &module.region(r).blocks {
                for child in module.block_ops(b) {
                    walk(
                        module,
                        ctx,
                        child,
                        next_enclosing,
                        funcs,
                        globals,
                        by_name,
                        inside,
                        outside,
                        no_sym_ref_attrs,
                    );
                }
            }
        }
    }

    walk(
        module,
        ctx,
        root,
        None,
        &mut funcs,
        &mut globals,
        &mut by_name,
        &mut inside,
        &mut outside,
        &mut no_sym_ref_attrs,
    );

    let mut live: AHashSet<OpId> = AHashSet::new();
    let mut work: Vec<OpId> = funcs
        .iter()
        .copied()
        .filter(|&f| !is_private_func(module, ctx, f))
        .chain(
            globals
                .iter()
                .copied()
                .filter(|&g| !is_private_global(module, ctx, g)),
        )
        .collect();
    work.extend(outside.iter().filter_map(|n| by_name.get(n).copied()));
    while let Some(sym) = work.pop() {
        if !live.insert(sym) {
            continue;
        }
        if let Some(refs) = inside.get(&sym) {
            work.extend(refs.iter().filter_map(|n| by_name.get(n).copied()));
        }
    }
    funcs
        .into_iter()
        .filter(|&f| !live.contains(&f) && !module.op(f).regions.is_empty())
        .chain(globals.into_iter().filter(|&g| !live.contains(&g)))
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
    fn what_a_live_function_names_in_its_own_attributes_stays() {
        let src = format!(
            "func.func private @named{BODY}func.func private @by_the_dead{BODY}\
             func.func @main(%x: i32) -> i32 attributes {{other = @named}} {{\n func.return %x : i32\n}}\n\
             func.func private @dead(%x: i32) -> i32 attributes {{other = @by_the_dead}} {{\n func.return %x : i32\n}}"
        );
        let text = after(&src, CHECKED);
        assert!(text.contains("func.func private @named"), "{text}");
        assert!(!text.contains("@dead") && !text.contains("@by_the_dead"), "{text}");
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

    #[test]
    fn dead_private_global_and_its_only_relocated_function_go() {
        let src = "func.func private @only_from_dead_vt(%x: i64) -> i64 {\n func.return %x : i64\n}\n\
            func.func private @from_live_vt(%x: i64) -> i64 {\n func.return %x : i64\n}\n\
            llvm.mlir.global private constant @dead_vt(dense<[0, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi8>) {relocs = [{offset = 0 : i64, symbol = @only_from_dead_vt, addend = 0 : i64}]} : array<8xi8>\n\
            llvm.mlir.global private constant @live_vt(dense<[0, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi8>) {relocs = [{offset = 0 : i64, symbol = @from_live_vt, addend = 0 : i64}]} : array<8xi8>\n\
            func.func @main() -> !llvm.ptr {\n %p = llvm.mlir.addressof @live_vt : !llvm.ptr\n func.return %p : !llvm.ptr\n}";
        let text = after(src, CHECKED);
        assert!(text.contains("@live_vt") && text.contains("@from_live_vt"), "{text}");
        assert!(!text.contains("@dead_vt") && !text.contains("@only_from_dead_vt"), "{text}");
    }
}
