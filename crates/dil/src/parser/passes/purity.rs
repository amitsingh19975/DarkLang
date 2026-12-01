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
        loc::TokenSpanIndex,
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
                    let op_name = module.get_string(module.op(op).name);
                    let label = match op_name {
                        "asm.block" => {
                            super::asm_to_llvm::asm_block_header_impure_label(module, ctx, op)
                                .to_owned()
                        }
                        "asm.inst" => match super::asm_to_llvm::asm_inst_mnemonic(module, ctx, op) {
                            Some(m) => format!("asm.inst({m})"),
                            None => op_name.to_owned(),
                        },
                        _ => op_name.to_owned(),
                    };
                    found.push((op, fname.clone(), label));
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
    let name = module.get_string(data.name);
    match name {
        // Raw LLVM inline asm strings are opaque and cannot be ISA-verified.
        "llvm.inline_asm" => return false,
        // `asm.block` carries ISA-derived `OpFlags` stamped at IR construction (or by `PurityPass`).
        // If `PURE` is set, the whole block is verified pure in O(1). Otherwise, report the block
        // header if `volatile` / `clobbers(memory)` failed, or let the offending child op report
        // itself via its own `OpFlags::PURE`.
        "asm.block" => {
            if data.flags.contains(OpFlags::PURE) {
                return true;
            }
            return !super::asm_to_llvm::asm_block_header_flags(module, ctx, op)
                .intersects(super::asm_to_llvm::ASM_IMPURE_FLAGS);
        }
        "asm.label" | "asm.inst" | "asm.raw" | "asm.directive" => {
            return data.flags.contains(OpFlags::PURE);
        }
        _ => {}
    }
    let flags = data.flags;
    if flags.intersects(OpFlags::PURE | OpFlags::IS_CONST | OpFlags::TERMINATOR | OpFlags::BRANCH)
        || !data.regions.is_empty()
    {
        return true;
    }
    let first = data.operands.first().map(|u| u.value);
    match name {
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

/// Adds a unit attribute (`pure` or `readonly`) to `op`'s attribute dictionary if not already present.
fn add_unit_attr(module: &mut Module, ctx: &Context, op: OpId, key_name: &str) -> bool {
    let key = module.attr_key(key_name);
    let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    let mut entries = match ctx.get_attr(module.op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => {
            if items.iter().any(|(k, _)| *k == key) {
                return false;
            }
            items.clone()
        }
        _ => Vec::new(),
    };
    entries.push((key, unit));
    let dict = ctx.intern_attr(AttrValue::Dict(entries, TokenSpanIndex::INVALID));
    module.op_mut(op).attrs = dict;
    true
}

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
        let asm_block = cx.module().intern_string("asm.block");
        let has_calls = cx.module().ops.iter().any(|(_, op)| op.name == call);
        let has_asm = cx.module().ops.iter().any(|(_, op)| op.name == asm_block);
        if !has_calls && !has_asm {
            return Ok(());
        }
        let (calls, asm_blocks) = {
            let module = cx.module();
            let calls: Vec<OpId> = if has_calls {
                let pure = pure_functions(module, ctx, module.root);
                if pure.is_empty() {
                    Vec::new()
                } else {
                    ops_under(module, target)
                        .into_iter()
                        .filter(|&o| {
                            module.op(o).name == call
                                && callee_name(module, ctx, o).is_some_and(|c| pure.contains(&c))
                        })
                        .collect()
                }
            } else {
                Vec::new()
            };
            let asm_blocks: Vec<OpId> = if has_asm {
                ops_under(module, target)
                    .into_iter()
                    .filter(|&o| module.op(o).name == asm_block)
                    .collect()
            } else {
                Vec::new()
            };
            (calls, asm_blocks)
        };
        if calls.is_empty() && asm_blocks.is_empty() {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        let (mut marked, mut erased) = (0u64, 0u64);
        // Mark verified pure `asm.block` ops with `pure` (register-only) or `readonly` (loads only)
        // and refresh their ISA-derived `OpFlags` once so downstream passes (`asm_to_llvm`, `isolate`,
        // `verify-purity`, DCE) reuse them without re-checking the ISA tables.
        let pure_key = ed.module().attr_key("pure");
        let readonly_key = ed.module().attr_key("readonly");
        for &b in &asm_blocks {
            if !ed.module().ops.contains(b) {
                continue;
            }
            let (module, _, _) = ed.parts();
            let flags = super::asm_to_llvm::stamp_asm_block_flags(ctx, module, b);
            if flags.contains(OpFlags::PURE) {
                let already_tagged = matches!(
                    ctx.get_attr(module.op(b).attrs),
                    Some(AttrValue::Dict(items, _))
                        if items.iter().any(|(k, _)| *k == pure_key || *k == readonly_key)
                );
                if !already_tagged {
                    let attr = if flags.contains(OpFlags::MAY_LOAD) {
                        "readonly"
                    } else {
                        "pure"
                    };
                    if add_unit_attr(module, ctx, b, attr) {
                        marked += 1;
                    }
                }
            }
        }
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

    #[test]
    fn pure_asm_instructions_are_allowed_in_pure_functions() {
        let src = "\
func.func @aarch64_alu(%a: i64, %b: i64) -> i64 attributes {pure} {
  %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {
    adds x0, x0, x1
    mov x2, x0
    cmp x2, #0
    b.eq done
    add x0, x0, #1
  done:
    nop
  }
  func.return %r : i64
}
func.func @aarch64_load(%p: i64) -> i64 attributes {pure} {
  %r = asm.block aarch64 ins(x1 = %p) outs(x0 : i64) {
    ldr x0, [x1]
  }
  func.return %r : i64
}
func.func @x86_alu(%a: i64, %b: i64) -> i64 attributes {pure} {
  %r = asm.block x86_64 ins(gp64 $a = %a, gp64 $b = %b) outs(gp64 $a : i64) {
    add $a, $b
    mov rax, $a
    mov $a, rax
  }
  func.return %r : i64
}
func.func @x86_load(%p: i64) -> i64 attributes {pure} {
  %r = asm.block x86_64 ins(rdi = %p) outs(rax : i64) {
    mov rax, [rdi]
  }
  func.return %r : i64
}";
        let (_, report, ok) = go(src, "verify-purity");
        assert!(ok, "pure asm should verify cleanly:\n{report}");
    }

    #[test]
    fn mutating_or_effectful_asm_is_rejected_in_pure_functions() {
        let cases: &[(&str, &str)] = &[
            (
                "func.func @a_store(%v: i64, %p: i64) attributes {pure} {\n asm.block aarch64 ins(x0 = %v, x1 = %p) { str x0, [x1] }\n func.return\n}",
                "asm.inst(str)",
            ),
            (
                "func.func @x_store(%v: i64, %p: i64) attributes {pure} {\n asm.block x86_64 ins(rax = %v, rdi = %p) { mov [rdi], rax }\n func.return\n}",
                "asm.inst(mov)",
            ),
            (
                "func.func @x_add_store(%v: i64, %p: i64) attributes {pure} {\n asm.block x86_64 ins(rax = %v, rdi = %p) { add [rdi], rax }\n func.return\n}",
                "asm.inst(add)",
            ),
            (
                "func.func @a_svc() attributes {pure} {\n asm.block aarch64 { svc #0 }\n func.return\n}",
                "asm.inst(svc)",
            ),
            (
                "func.func @x_syscall() attributes {pure} {\n asm.block x86_64 { syscall }\n func.return\n}",
                "asm.inst(syscall)",
            ),
            (
                "func.func @a_ret() attributes {pure} {\n asm.block aarch64 pure { ret }\n func.return\n}",
                "asm.inst(ret)",
            ),
            (
                "func.func @a_trap() attributes {pure} {\n asm.block aarch64 { brk #0 }\n func.return\n}",
                "asm.inst(brk)",
            ),
            (
                "func.func @x_trap() attributes {pure} {\n asm.block x86_64 { ud2 }\n func.return\n}",
                "asm.inst(ud2)",
            ),
            (
                "func.func @a_ext_br() attributes {pure} {\n asm.block aarch64 { b outside }\n func.return\n}",
                "asm.inst(b)",
            ),
            (
                "func.func @a_sp(%a: i64) attributes {pure} {\n asm.block aarch64 ins(x0 = %a) { mov sp, x0 }\n func.return\n}",
                "asm.inst(mov)",
            ),
            (
                "func.func @a_volatile(%a: i64) -> i64 attributes {pure} {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) volatile { add x0, x0, #1 }\n func.return %r : i64\n}",
                "asm.block(volatile)",
            ),
            (
                "func.func @a_clobber_mem(%a: i64) -> i64 attributes {pure} {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) clobbers(memory) { add x0, x0, #1 }\n func.return %r : i64\n}",
                "asm.block(clobbers:memory)",
            ),
            (
                "func.func @a_raw() attributes {pure} {\n asm.block aarch64 { .inst 0xd503201f }\n func.return\n}",
                "asm.raw",
            ),
            (
                "func.func @a_barrier() attributes {pure} {\n asm.block aarch64 { dmb sy }\n func.return\n}",
                "asm.inst(dmb)",
            ),
        ];

        for &(src, expected) in cases {
            let (_, report, ok) = go(src, "verify-purity");
            assert!(
                !ok && report.contains("E174") && report.contains(expected),
                "expected E174 mentioning `{expected}` for:\n{src}\ngot:\n{report}"
            );
        }
    }

    #[test]
    fn asm_op_flags_are_stamped_once_and_purity_pass_marks_asm_blocks() {
        use crate::parser::ir::flags::OpFlags;

        let src = "\
func.func @alu(%a: i64, %b: i64) -> i64 {
  %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) { adds x0, x0, x1 }
  func.return %r : i64
}
func.func @load(%p: i64) -> i64 {
  %r = asm.block aarch64 ins(x1 = %p) outs(x0 : i64) { ldr x0, [x1] }
  func.return %r : i64
}
func.func @store(%v: i64, %p: i64) {
  asm.block aarch64 ins(x0 = %v, x1 = %p) { str x0, [x1] }
  func.return
}
func.func @term() {
  asm.block aarch64 { ret }
  func.return
}
func.func @trap() {
  asm.block aarch64 { svc #0 }
  func.return
}";
        // 1. Immediately after parsing (no passes run yet), every `asm.block` and `asm.inst`
        //    already carries its ISA-derived `OpFlags`.
        let c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let block_flags = |func_name: &str| -> OpFlags {
            let f = c
                .module
                .ops
                .keys()
                .find(|&o| {
                    c.module.get_string(c.module.op(o).name) == "func.func"
                        && c.module.get_ident(c.module.op(o).sym_name) == func_name
                })
                .expect("func");
            let b = crate::parser::ir::walk::ops_under(&c.module, f)
                .into_iter()
                .find(|&o| c.module.get_string(c.module.op(o).name) == "asm.block")
                .expect("asm.block");
            c.module.op(b).flags
        };

        let f_alu = block_flags("alu");
        assert!(f_alu.contains(OpFlags::PURE) && !f_alu.may_access_memory(), "{f_alu}");

        let f_load = block_flags("load");
        assert!(
            f_load.contains(OpFlags::PURE | OpFlags::MAY_LOAD) && !f_load.contains(OpFlags::MAY_STORE),
            "{f_load}"
        );

        let f_store = block_flags("store");
        assert!(
            !f_store.contains(OpFlags::PURE) && f_store.contains(OpFlags::MAY_STORE),
            "{f_store}"
        );

        let f_term = block_flags("term");
        assert!(
            !f_term.contains(OpFlags::PURE)
                && f_term.contains(OpFlags::RETURN | OpFlags::NORETURN),
            "{f_term}"
        );

        let f_trap = block_flags("trap");
        assert!(
            !f_trap.contains(OpFlags::PURE) && f_trap.contains(OpFlags::MAY_TRAP),
            "{f_trap}"
        );

        // 2. Running `purity` once marks register-pure `asm.block` with `pure` and read-only
        //    `asm.block` with `readonly` while leaving mutating/terminating blocks untagged.
        let (text, report, ok) = go(src, "purity, verify-structure, verify-types");
        assert!(ok, "{report}");
        assert!(text.contains("outs(x0 : i64) pure {"), "expected `pure` on alu block:\n{text}");
        assert!(text.contains("outs(x0 : i64) readonly {"), "expected `readonly` on load block:\n{text}");
        assert!(!text.contains("str x0, [x1]\n  } pure") && text.contains("ins(x0 = %v, x1 = %p) {\n"), "{text}");
    }
}
