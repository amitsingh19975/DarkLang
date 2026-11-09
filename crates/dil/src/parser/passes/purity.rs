//! `pure` functions: calls to them can be dropped, shared, moved and need not end what is known.
//!
//! ```text
//! func.func @norm(%a: i32, %b: i32) -> i32 attributes {pure} { … }
//! func.func @get(%m: memref<4xi32> {borrow}, %i: index) -> i32 attributes {pure} { … load … }
//! ```
//!
//! `pure` is a promise about the body: it writes nothing but local buffers of its own, calls only
//! pure functions, does nothing else with an effect, and ends. It may read what it is given.
//! [`PurityVerifyPass`] (`verify-purity`) checks the promise of every function with a body, and a
//! declaration's is trusted. [`PurityPass`] (`purity`) then uses it:
//!
//! - a call to a pure function that is given no memref or pointer reads nothing but its operands,
//!   and is marked as a pure op, which every pass that moves, shares or drops pure ops then does;
//! - a call to a pure function whose result is unused is erased, whatever it is given.
//!
//! `licm` and `gvn` use the rest: a pure call that reads a buffer moves out of a loop that does
//! not write it, two equal pure calls with no write between are one, and a pure call does not end
//! what is known about memory.

use ahash::AHashSet;
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::errors::diganostic_error::PureFunctionEffect;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{OpId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
};

/// The names of the functions marked `pure`, declarations included.
pub(super) fn pure_functions(module: &Module, ctx: &Context, root: OpId) -> AHashSet<IdentifierId> {
    let func = module.intern_string("func.func");
    let key = module.attr_key("pure");
    ops_under(module, root)
        .into_iter()
        .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
        .filter(|&o| matches!(ctx.get_attr(module.op(o).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key)))
        .map(|o| module.op(o).sym_name)
        .collect()
}

/// The function a call names.
pub(super) fn callee_name(module: &Module, ctx: &Context, call: OpId) -> Option<IdentifierId> {
    let key = module.attr_key("callee");
    match ctx.get_attr(module.op(call).attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*v)? {
                AttrValue::SymbolRef(path, _) => path.last().copied(),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether a value is a memref or a pointer: something that points at memory.
pub(super) fn points_at_memory(module: &Module, ctx: &Context, v: ValueId) -> bool {
    matches!(
        ctx.get_type(module.value(v).ty.base()),
        Some(Type::Memref { .. } | Type::Unranked { .. } | Type::Ptr)
    )
}

#[derive(Clone, Copy, Default)]
pub struct PurityVerifyPass;

impl Pass for PurityVerifyPass {
    fn name(&self) -> &'static str {
        "verify-purity"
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
        let key = module.attr_key("pure");
        // most programs have no pure function: one look at the arena
        let any = module.ops.iter().any(|(id, op)| {
            !op.regions.is_empty()
                && matches!(ctx.get_attr(op.attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
                && module.get_string(op.name) == "func.func"
                && module.op(id).sym_name.is_valid()
        });
        if !any {
            return Ok(());
        }
        let pure = pure_functions(module, ctx, module.root);
        let mut found: Vec<(OpId, String, String)> = Vec::new();
        for f in ops_under(module, target) {
            if module.get_string(module.op(f).name) != "func.func"
                || !pure.contains(&module.op(f).sym_name)
                || module.op(f).regions.is_empty()
            {
                continue;
            }
            let fname = module.get_ident(module.op(f).sym_name).to_owned();
            for op in ops_under(module, f) {
                if op != f && !allowed(module, ctx, &pure, op) {
                    found.push((
                        op,
                        fname.clone(),
                        module.get_string(module.op(op).name).to_owned(),
                    ));
                }
            }
        }
        let failed = !found.is_empty();
        for (op, f, name) in found {
            cx.diagnostics()
                .error_at(op, PureFunctionEffect::diag(&format!("@{f}"), &name));
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

/// The memref an op acts on, through views, if it is made in the function.
fn is_local_buffer(module: &Module, mut v: ValueId) -> bool {
    loop {
        let ValueDef::OpResult { op } = module.value(v).def else {
            return false;
        };
        let data = module.op(op);
        match (module.get_string(data.name), data.operands.first()) {
            ("memref.alloc" | "memref.alloca", _) => return true,
            ("memref.cast" | "memref.subview", Some(src)) => v = src.value,
            _ => return false,
        }
    }
}

/// Whether a pure function may contain `op`.
fn allowed(module: &Module, ctx: &Context, pure: &AHashSet<IdentifierId>, op: OpId) -> bool {
    let data = module.op(op);
    let flags = data.flags;
    if flags.intersects(OpFlags::PURE | OpFlags::IS_CONST | OpFlags::TERMINATOR | OpFlags::BRANCH)
        || !data.regions.is_empty()
    {
        return true;
    }
    let first = data.operands.first().map(|u| u.value);
    match module.get_string(data.name) {
        "memref.load" | "memref.dim" | "memref.cast" | "memref.subview" | "memref.alloc"
        | "memref.alloca" => true,
        // what it writes must be its own
        "memref.dealloc" => first.is_some_and(|v| is_local_buffer(module, v)),
        "memref.store" => data
            .operands
            .get(1)
            .is_some_and(|u| is_local_buffer(module, u.value)),
        "memref.copy" => data
            .operands
            .get(1)
            .is_some_and(|u| is_local_buffer(module, u.value)),
        "func.call" => callee_name(module, ctx, op).is_some_and(|c| pure.contains(&c)),
        _ => false,
    }
}

#[derive(Clone, Copy, Default)]
pub struct PurityPass;

impl Pass for PurityPass {
    fn name(&self) -> &'static str {
        "purity"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let call = cx.module().intern_string("func.call");
        if !cx.module().ops.iter().any(|(_, op)| op.name == call) {
            return Ok(());
        }
        let (pure, calls) = {
            let module = cx.module();
            let pure = pure_functions(module, ctx, module.root);
            if pure.is_empty() {
                return Ok(());
            }
            let calls: Vec<OpId> = ops_under(module, target)
                .into_iter()
                .filter(|&o| {
                    module.op(o).name == call
                        && callee_name(module, ctx, o).is_some_and(|c| pure.contains(&c))
                })
                .collect();
            (pure, calls)
        };
        let _ = pure;
        if calls.is_empty() {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        let (mut marked, mut erased) = (0u64, 0u64);
        // a call whose result nothing uses; erasing one may free another, so from the last
        for &c in calls.iter().rev() {
            if !ed.module().ops.contains(c) {
                continue;
            }
            let unused = ed
                .module()
                .op(c)
                .results
                .iter()
                .all(|(r, _)| !ed.uses().has_uses(*r));
            if unused {
                ed.erase_op(c);
                erased += 1;
                continue;
            }
            let reads_memory = ed
                .module()
                .op(c)
                .operands
                .iter()
                .any(|u| points_at_memory(ed.module(), ctx, u.value));
            if !reads_memory && !ed.module().op(c).flags.contains(OpFlags::PURE) {
                let (module, _, _) = ed.parts();
                // a call is an observable effect; a call to a pure function is not
                let flags = &mut module.op_mut(c).flags;
                flags.remove(OpFlags::CALL);
                flags.insert(OpFlags::PURE);
                marked += 1;
            }
        }
        cx.stat("marked", marked);
        cx.stat("erased", erased);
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

    fn go(src: &str, passes: &str) -> (String, String, bool) {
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
        (text, capture.take(), ok)
    }

    const NORM: &str = "func.func @norm(%a: i32, %b: i32) -> i32 attributes {pure} {\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}\n";

    #[test]
    fn a_function_with_an_effect_is_not_pure() {
        let src = "func.func @bad(%m: memref<4xi32>, %x: i32, %i: index) attributes {pure} {\n memref.store %x, %m[%i] : memref<4xi32>\n func.return\n}\n\
            func.func private @io(i32)\nfunc.func @bad2(%x: i32) attributes {pure} {\n func.call @io(%x) : (i32) -> ()\n func.return\n}";
        let (_, report, ok) = go(src, "verify-purity");
        assert!(
            !ok && report.contains("E174") && report.matches("E174").count() == 2,
            "{report}"
        );
        // its own buffer and a call to a pure function are fine
        let src = format!(
            "{NORM}func.func @ok(%a: i32, %i: index) -> i32 attributes {{pure}} {{\n %t = memref.alloca() : memref<4xi32>\n memref.store %a, %t[%i] : memref<4xi32>\n \
            %v = memref.load %t[%i] : memref<4xi32>\n %n = func.call @norm(%v, %a) : (i32, i32) -> i32\n func.return %n : i32\n}}"
        );
        let (_, report, ok) = go(&src, "verify-purity");
        assert!(ok, "{report}");
    }

    #[test]
    fn an_unused_pure_call_goes_and_a_used_one_is_a_pure_op() {
        let src = format!(
            "{NORM}func.func @f(%a: i32, %b: i32) -> i32 {{\n %dead = func.call @norm(%a, %b) : (i32, i32) -> i32\n %live = func.call @norm(%b, %a) : (i32, i32) -> i32\n func.return %live : i32\n}}"
        );
        let (text, report, ok) = go(&src, "purity, verify-structure, verify-types");
        assert!(ok, "{report}");
        assert_eq!(text.matches("func.call @norm").count(), 1, "{text}");
    }

    #[test]
    fn a_pure_call_is_dropped_with_the_rest_by_simplify_and_shared_by_nothing_else_yet() {
        // marked pure, a call whose result is only used by a dead op goes with it
        let src = format!(
            "{NORM}func.func @f(%a: i32, %b: i32) -> i32 {{\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = arith.addi %x, %x : i32\n func.return %a : i32\n}}"
        );
        let (text, report, ok) = go(&src, "purity, simplify, verify-structure, verify-types");
        assert!(ok, "{report}");
        assert!(
            !text.contains("func.call @norm") && !text.contains("arith.addi %x"),
            "{text}"
        );
    }
}
